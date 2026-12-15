"""DINOv3 for OLIVES: frozen features, fine-tuning on expert biomarker labels, and the downstream analysis.

Why fine-tune on biomarkers, not on progression
    Progression gives one label per eye (96 slopes): far too few to fine-tune a vision transformer.
    The biomarker table gives 16 expert yes/no labels on 9,408 B-scans (96 eyes x first and last visit
    x 49 B-scans), and those labels are known to explain the rate of change in this cohort. So the
    network learns what clinicians look for, and its features then go into the same mixed models.

Leakage rules (all enforced here)
    * Folds are by PATIENT (both eyes of a patient are always in the same fold), balanced by trial.
    * Early stopping uses an inner validation split of the TRAINING patients only.
    * Every eye's features come from the fold model that never saw that patient ("out-of-fold"), so the
      downstream mixed models never use features of a network trained on the same patient.

Strategies
    linear_probe  frozen backbone, logistic regression per biomarker on its features (minutes)
    last_blocks   train the last N transformer blocks + final norm + head
    lora          low-rank adapters on the attention projections + head (default; best value per hour)
    full          train everything (slowest, most memory)

Outputs (per run, in dinov3/results/<model>_<strategy>/; demo mode: results/demo/dinov3/)
    settings.json, history.csv, metrics_by_fold.csv, metrics_overall.csv, oof_predictions.csv,
    a features file in data/processed/, and a complete pipeline report (qc, longitudinal, strata, report.html)

Entry points: run_frozen, finetune, run_downstream, compare; command line: run_finetune.py
"""
from __future__ import annotations

import contextlib
import copy
import json
import math
import re
import shutil
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .columns import detect_columns, parse_paths
from .steps import s02_labels, s03_images, s04_embeddings
from .utils import ROOT, Ctx, log, read_json, require, set_seed, write_json

STRATEGIES = ("linear_probe", "last_blocks", "lora", "full")


@dataclass
class FTSettings:
    model: str = "dinov3_vitb16"      # any dinov3_* name from s04_embeddings.DINOV3_MODELS, or dinov3:<hf-id>
    strategy: str = "lora"            # linear_probe | last_blocks | lora | full
    epochs: int = 15
    batch_size: int = 32
    lr: float = 1e-4                  # backbone / adapter learning rate; the head uses 10x
    weight_decay: float = 0.05
    warmup_epochs: float = 1.0
    folds: int = 5
    image_size: int = 224             # multiple of 16 (DINOv3 patch size)
    last_n_blocks: int = 4            # for strategy last_blocks
    lora_r: int = 16                  # for strategy lora
    patience: int = 4                 # early stopping on inner-validation macro AUROC
    val_fraction: float = 0.15        # share of training patients used for early stopping
    feature_kind: str = "embedding"   # what goes into the mixed models: embedding | probs (16 biomarker probabilities)
    quick: bool = False               # plumbing test: 2 folds, 1 epoch, ~400 labelled B-scans
    device: str = "auto"              # auto | mps | cuda | cpu
    num_workers: int = 0              # keep 0 on macOS
    save_models: bool = False         # save the trainable weights of every fold model

    @classmethod
    def from_config(cls, cfg: dict, **overrides) -> "FTSettings":
        known = {f.name for f in fields(cls)}
        vals = {k: v for k, v in (cfg.get("finetune") or {}).items() if k in known}
        vals.update({k: v for k, v in overrides.items() if k in known and v is not None})
        s = cls(**vals)
        if s.strategy not in STRATEGIES:
            raise SystemExit(f"Unknown strategy '{s.strategy}'. Choose from {STRATEGIES}.")
        if s.feature_kind not in ("embedding", "probs"):
            raise SystemExit("feature_kind must be 'embedding' or 'probs'.")
        if s.quick:
            s.folds, s.epochs = 2, 1
        return s


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text.split("/")[-1]).strip("_").lower()


def run_name(s: FTSettings) -> str:
    return (f"{safe_name(s.model)}_{s.strategy}" + ("_probs" if s.feature_kind == "probs" else "")
            + ("_quick" if s.quick else ""))


def dinov3_home(ctx: Ctx) -> Path | None:
    """The separate DINOv3 project folder (config paths.dinov3, default dinov3/), or None in demo mode,
    where everything stays under the demo data/results folders (used by the tests)."""
    if ctx.mode == "demo" or not ctx.cfg.get("paths", {}).get("dinov3"):
        return None
    home = Path(ctx.cfg["paths"]["dinov3"])
    return home if home.is_absolute() else ROOT / home


def _dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def dinov3_root(ctx: Ctx) -> Path:
    """Where every DINOv3 run writes its results: dinov3/results/ (demo: results/demo/dinov3/)."""
    home = dinov3_home(ctx)
    return _dir(home / "results" if home else ctx.results / "dinov3")


def cache_dir(ctx: Ctx) -> Path:
    """Frozen-feature caches: dinov3/cache/ (demo: data/demo/interim/)."""
    home = dinov3_home(ctx)
    return _dir(home / "cache" if home else ctx.interim)


def features_path(ctx: Ctx, fname: str) -> str:
    """Per-visit features for the mixed models: dinov3/features/<fname> as an absolute path, which the
    pipeline steps accept as embeddings.features_file (ctx.processed / absolute path = absolute path)."""
    home = dinov3_home(ctx)
    return str(_dir(home / "features") / fname) if home else fname


# ------------------------------------------------------------------------------------------------
# Labels, images and patient-level folds (no torch needed)
# ------------------------------------------------------------------------------------------------
def load_biomarker_table(ctx: Ctx) -> tuple[pd.DataFrame, list[str]]:
    """One row per expert-labelled B-scan: path, patient, eye, visit, trial and the biomarker columns (0/1/NaN)."""
    folder = s02_labels.unzip_labels(ctx)
    _, bio_path = s02_labels.choose_tables(folder, ctx.cfg["labels"])
    if bio_path is None:
        raise SystemExit("No biomarker table (Biomarker_Clinical_Data_Images.csv) found in the labels archive.")
    bio = s02_labels.read_table(bio_path).reset_index(drop=True)
    m = detect_columns(bio, {})
    if not m["path"]:
        raise SystemExit(f"No image-path column found in {bio_path.name}.")
    names = s02_labels.biomarker_label_columns(bio, m)
    parsed = parse_paths(bio[m["path"]].astype(str))
    pid = bio[m["patient"]] if m["patient"] else parsed["folder"]
    eye = bio[m["eye"]] if m["eye"] else parsed["laterality"]
    out = pd.DataFrame({
        "rel_path": bio[m["path"]].astype(str).str.strip(),
        "patient_id": [s02_labels._id(x) for x in pid],
        "eye_uid": [f"{s02_labels._id(p)}_{s02_labels._id(e)}" for p, e in zip(pid, eye)],
        "visit_num": parsed["visit_num"].to_numpy(), "scan_idx": parsed["scan_idx"].to_numpy(),
        "trial": parsed["trial"].to_numpy(dtype=object),
    })
    out = pd.concat([out, bio[names].astype(float)], axis=1)
    log.info("Biomarker table: %d labelled B-scans, %d eyes, %d patients, %d biomarkers",
             len(out), out["eye_uid"].nunique(), out["patient_id"].nunique(), len(names))
    return out, names


def rebase_image_paths(ctx: Ctx, files: pd.Series) -> pd.Series:
    """image_index.csv stores absolute paths; if the project was moved or copied from another machine, point
    paths under .../data/interim/images/ at this checkout's data/interim/images/ (only when that file exists)."""
    here = ctx.interim / "images"
    marker = "/interim/images/"

    def fix(f):
        f = str(f)
        if Path(f).exists() or marker not in f:
            return f
        alt = here / f.split(marker, 1)[1]
        return str(alt) if alt.exists() else f

    out = files.map(fix)
    moved = int((out != files.astype(str)).sum())
    if moved:
        log.info("Re-rooted %d image paths in image_index.csv to %s", moved, here)
    return out


def load_pipeline_index(ctx: Ctx) -> pd.DataFrame:
    """The central B-scans the main pipeline embeds (data/interim/image_index.csv)."""
    path = ctx.interim / "image_index.csv"
    if not path.exists():
        raise SystemExit("data/interim/image_index.csv not found. Run the main pipeline first:\n"
                         "  ./scripts/run_mac.sh full   (or: python run_pipeline.py --mode full --steps download,labels,images)")
    idx = pd.read_csv(path)
    idx["file"] = rebase_image_paths(ctx, idx["file"])
    idx["patient_id"] = idx["patient_id"].map(s02_labels._id)
    idx["eye_uid"] = idx["eye_uid"].astype(str)
    return idx


def assign_folds(patients: pd.DataFrame, k: int, seed: int) -> dict[str, int]:
    """Patient -> fold, shuffled within each trial so every fold mixes both trials."""
    rng = np.random.default_rng(seed)
    first = patients.drop_duplicates("patient_id").sort_values(["trial", "patient_id"])
    folds, offset = {}, 0
    for _, g in first.groupby("trial", sort=True):
        ids = g["patient_id"].to_numpy(dtype=object)
        rng.shuffle(ids)
        for i, p in enumerate(ids):
            folds[str(p)] = (i + offset) % k
        offset += len(ids)
    return folds


def inner_split(patients: list[str], frac: float, seed: int) -> tuple[set, set]:
    """Training patients -> (train, early-stopping validation)."""
    ids = sorted(set(patients))
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n_val = max(1, int(round(frac * len(ids))))
    return set(ids[n_val:]), set(ids[:n_val])


def label_metrics(Y: np.ndarray, P: np.ndarray, names: list[str]) -> pd.DataFrame:
    """AUROC and average precision per biomarker (NaN labels ignored; skipped if one class is missing)."""
    rows = []
    for j, n in enumerate(names):
        m = ~np.isnan(Y[:, j]) & ~np.isnan(P[:, j])
        y, p = Y[m, j], P[m, j]
        ok = y.size > 0 and 0 < y.sum() < y.size
        rows.append({"biomarker": n, "n": int(m.sum()), "prevalence": float(y.mean()) if y.size else np.nan,
                     "auroc": float(roc_auc_score(y, p)) if ok else np.nan,
                     "ap": float(average_precision_score(y, p)) if ok else np.nan})
    return pd.DataFrame(rows)


def macro_auroc(Y: np.ndarray, P: np.ndarray, names: list[str]) -> float:
    a = label_metrics(Y, P, names)["auroc"]
    return float(a.mean()) if a.notna().any() else float("nan")


# ------------------------------------------------------------------------------------------------
# Model (torch / transformers / peft imported only here)
# ------------------------------------------------------------------------------------------------
def _repo(model: str) -> str:
    repo = s04_embeddings.dinov3_repo(model)
    if not repo:
        raise SystemExit(f"'{model}' is not a DINOv3 backbone. Use one of {list(s04_embeddings.DINOV3_MODELS)} "
                         "or dinov3:<hugging-face-id>.")
    return repo


def _block_list(module):
    torch = require("torch", "requirements-images.txt")
    lists = [(n, m) for n, m in module.named_modules() if isinstance(m, torch.nn.ModuleList) and len(m) > 1]
    if not lists:
        raise SystemExit("Could not find the transformer blocks in this model; use --strategy lora or full.")
    return max(lists, key=lambda t: len(t[1]))


def lora_targets(module) -> list[str]:
    """Names of the attention query/value projections (detected, so it works across model versions)."""
    torch = require("torch", "requirements-images.txt")
    leaves = {n.split(".")[-1] for n, m in module.named_modules() if isinstance(m, torch.nn.Linear)}
    for pair in (["q_proj", "v_proj"], ["query", "value"], ["qkv"]):
        if set(pair) <= leaves:
            return pair
    raise SystemExit(f"No attention projections for LoRA among {sorted(leaves)}; use --strategy last_blocks.")


def build_model(s: FTSettings, n_labels: int):
    """DINOv3 backbone (pooled CLS embedding) + dropout + linear head with one logit per biomarker."""
    torch = require("torch", "requirements-images.txt")
    backbone = s04_embeddings.load_hf_dinov3(_repo(s.model))
    hf = backbone.model

    class BiomarkerNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.drop = torch.nn.Dropout(0.1)
            self.head = torch.nn.Linear(backbone.dim, n_labels)

        def features(self, x):
            return self.backbone(x)

        def forward(self, x):
            return self.head(self.drop(self.features(x)))

    net = BiomarkerNet()
    for p in hf.parameters():
        p.requires_grad = False
    if s.strategy == "full":
        for p in hf.parameters():
            p.requires_grad = True
    elif s.strategy == "last_blocks":
        prefix, blocks = _block_list(hf)
        for b in blocks[-s.last_n_blocks:]:
            for p in b.parameters():
                p.requires_grad = True
        for n, p in hf.named_parameters():  # final norm after the blocks
            if not n.startswith(prefix + ".") and "norm" in n and "embed" not in n:
                p.requires_grad = True
    elif s.strategy == "lora":
        peft = require("peft", "requirements-images.txt")
        targets = lora_targets(hf)
        conf = peft.LoraConfig(r=s.lora_r, lora_alpha=2 * s.lora_r, lora_dropout=0.1, target_modules=targets, bias="none")
        peft.inject_adapter_in_model(conf, hf)  # adds trainable low-rank adapters in place
        for n, p in hf.named_parameters():
            p.requires_grad = "lora_" in n
    n_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in net.parameters())
    log.info("%s / %s: %.2fM of %.1fM parameters trainable", s.model, s.strategy, n_train / 1e6, n_all / 1e6)
    return net


_IMG_CACHE: dict[tuple[str, int], np.ndarray] = {}


def _cached_oct(path: str, size: int) -> np.ndarray:
    """load_oct with an in-memory uint8 cache: every B-scan is decoded once per run, not once per epoch
    (data loading runs in the main process on macOS, so decoding TIFFs every epoch would starve the GPU)."""
    key = (path, size)
    a = _IMG_CACHE.get(key)
    if a is None:
        a = (s04_embeddings.load_oct(path, size)[0] * 255).round().astype(np.uint8)
        _IMG_CACHE[key] = a
    return np.repeat(a[None].astype(np.float32) / 255.0, 3, axis=0)


def make_loader(files, Y, s: FTSettings, train: bool):
    """DataLoader of normalised 3-channel B-scans; light augmentation (crop/scale, flip, brightness) for training."""
    torch = require("torch", "requirements-images.txt")
    T = require("torchvision.transforms", "requirements-images.txt")
    mean = torch.tensor(s04_embeddings.IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(s04_embeddings.IMAGENET_STD).view(3, 1, 1)
    files = list(files)
    Y = np.zeros((len(files), 1), np.float32) if Y is None else np.asarray(Y, np.float32)
    size = s.image_size
    aug = T.Compose([T.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(0.9, 1.1), antialias=True),
                     T.RandomHorizontalFlip(), T.ColorJitter(brightness=0.2, contrast=0.2)]) if train else None

    load_size = int(size * 1.15) if train else size

    class OCTSet(torch.utils.data.Dataset):
        def __len__(self):
            return len(files)

        def __getitem__(self, i):
            x = torch.from_numpy(_cached_oct(files[i], load_size))
            if aug is not None:
                x = aug(x)
            return (x - mean) / std, torch.from_numpy(Y[i])

    bs = s.batch_size if train else 2 * s.batch_size
    return torch.utils.data.DataLoader(OCTSet(), batch_size=bs, shuffle=train, num_workers=s.num_workers,
                                       drop_last=train and len(files) > bs)


def predict(net, loader, device, features: bool = False):
    torch = require("torch", "requirements-images.txt")
    net.eval()
    probs, feats = [], []
    with torch.no_grad():
        for x, _ in loader:
            f = net.features(x.to(device))
            probs.append(torch.sigmoid(net.head(f)).float().cpu().numpy())
            if features:
                feats.append(f.float().cpu().numpy())
    P = np.concatenate(probs) if probs else np.zeros((0, 0))
    return (P, np.concatenate(feats)) if features else P


def train_fold(s: FTSettings, tr: pd.DataFrame, va: pd.DataFrame, names: list[str], device, fold: int):
    """Train one fold with masked, class-weighted BCE; keep the epoch with the best validation macro AUROC."""
    torch = require("torch", "requirements-images.txt")
    F = torch.nn.functional
    net = build_model(s, len(names)).to(device)
    dl_tr = make_loader(tr["file"], tr[names].to_numpy(), s, train=True)
    dl_va = make_loader(va["file"], None, s, train=False)
    Ytr, Yva = tr[names].to_numpy(dtype=float), va[names].to_numpy(dtype=float)
    pos = np.nansum(Ytr, 0)
    neg = np.sum(~np.isnan(Ytr), 0) - pos
    pos_weight = torch.tensor(np.clip(np.where(pos > 0, neg / np.maximum(pos, 1), 1.0), 1.0, 50.0),
                              dtype=torch.float32, device=device)
    head = list(net.head.parameters())
    body = [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith("head.")]
    groups = ([{"params": body, "lr": s.lr}] if body else []) + [{"params": head, "lr": 10 * s.lr}]
    opt = torch.optim.AdamW(groups, weight_decay=s.weight_decay)
    steps = max(1, s.epochs * len(dl_tr))
    warm = int(s.warmup_epochs * len(dl_tr))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: (i + 1) / max(1, warm) if i < warm else 0.5 * (1 + math.cos(math.pi * (i - warm) / max(1, steps - warm))))
    amp = device.type in ("cuda", "mps")  # bf16 autocast: ~1.5x faster on Apple GPUs, ~2x on NVIDIA
    best, best_state, best_ep, history = -1.0, None, -1, []
    for ep in range(s.epochs):
        net.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            with (torch.autocast(device.type, dtype=torch.bfloat16) if amp else contextlib.nullcontext()):
                logits = net(x).float()
            mask = ~torch.isnan(y)
            loss = F.binary_cross_entropy_with_logits(logits, torch.nan_to_num(y), pos_weight=pos_weight, reduction="none")
            loss = (loss * mask).sum() / mask.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(x)
            n += len(x)
        val = macro_auroc(Yva, predict(net, dl_va, device), names)
        history.append({"fold": fold, "epoch": ep + 1, "train_loss": tot / max(n, 1), "val_macro_auroc": val,
                        "seconds": round(time.time() - t0, 1)})
        log.info("fold %d epoch %d/%d: loss %.4f, validation macro AUROC %.3f (%.0f s)", fold, ep + 1, s.epochs,
                 tot / max(n, 1), val, time.time() - t0)
        score = -1.0 if np.isnan(val) else val
        if score > best:
            best, best_ep = score, ep
            best_state = {k: v.detach().cpu().clone() for k, v in net.named_parameters() if v.requires_grad}
        elif ep - best_ep >= s.patience:
            log.info("fold %d: early stop (best epoch %d)", fold, best_ep + 1)
            break
    if best_state is not None:
        net.load_state_dict(best_state, strict=False)
    return net, history


def _empty_cache(device):
    torch = require("torch", "requirements-images.txt")
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------
# Frozen features and the linear probe
# ------------------------------------------------------------------------------------------------
def frozen_features(ctx: Ctx, model: str, files: list[str], cache: str) -> np.ndarray:
    """Frozen DINOv3 embeddings of `files`, cached in data/interim/<cache> (reused when the file list matches)."""
    path = cache_dir(ctx) / cache
    if path.exists():
        z = np.load(path, allow_pickle=True)
        if list(z["files"]) == list(files) and str(z.get("backbone", "")) == model:
            log.info("Using cached frozen features %s", path.name)
            return z["X"]
    e = ctx.cfg["embeddings"]
    X = s04_embeddings.embed_images(list(files), model, int(e["image_size"]), int(e["batch_size"]), e.get("device", "auto"))
    np.savez_compressed(path, X=X, files=np.array(list(files), dtype=object), backbone=model)
    return X


def run_frozen(ctx: Ctx, model: str, downstream: bool = True) -> dict:
    """Frozen DINOv3 features for the pipeline's central B-scans, then the full analysis in dinov3/results/<model>_frozen."""
    idx = load_pipeline_index(ctx)
    name = safe_name(model)
    X = frozen_features(ctx, model, idx["file"].tolist(), f"image_embeddings_{name}.npz")
    fname = features_path(ctx, f"visit_embeddings_{name}_frozen.npz")
    s04_embeddings.save_visit_embeddings(ctx, idx, X, f"{model} (frozen)", fname)
    out = {"features_file": fname, "dim": int(X.shape[1])}
    if downstream:
        out["downstream"] = run_downstream(ctx, fname, dinov3_root(ctx) / f"{name}_frozen", f"{model} (frozen)")
    return out


def _linear_probe(ctx, s, bio, names, idx, folds):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    name = safe_name(s.model)
    Xb = frozen_features(ctx, s.model, bio["file"].tolist(), f"bio_embeddings_{name}.npz")
    Xi = frozen_features(ctx, s.model, idx["file"].tolist(), f"image_embeddings_{name}.npz")
    Y = bio[names].to_numpy(dtype=float)
    oof = np.full(Y.shape, np.nan)
    idx_probs = np.full((len(idx), len(names)), np.nan)
    for f in range(s.folds):
        te = bio["fold"].to_numpy() == f
        ti = idx["fold"].to_numpy() == f
        for j in range(len(names)):
            m = ~te & ~np.isnan(Y[:, j])
            if len(np.unique(Y[m, j])) < 2:
                # one class only in the training patients (serous PED: all positives in one fold). No model is
                # trained, so the metrics stay NaN for this fold; the downstream features get the training
                # prevalence (a constant), otherwise every eye of this fold would be dropped from the mixed models
                idx_probs[ti, j] = float(Y[m, j].mean()) if m.any() else 0.0
                continue
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced"))
            clf.fit(Xb[m], Y[m, j])
            oof[te, j] = clf.predict_proba(Xb[te])[:, 1]
            if ti.any():
                idx_probs[ti, j] = clf.predict_proba(Xi[ti])[:, 1]
        log.info("linear probe fold %d/%d done", f + 1, s.folds)
    return oof, idx_probs, Xi, []


def _cross_validate_torch(ctx, s, bio, names, idx, folds):
    device = s04_embeddings.pick_device(s.device)
    log.info("Fine-tuning %s (%s) on %s, %d folds x up to %d epochs", s.model, s.strategy, device, s.folds, s.epochs)
    seed = int(ctx.cfg["seed"])
    Y = bio[names].to_numpy(dtype=float)
    oof = np.full(Y.shape, np.nan)
    idx_probs, idx_feats, history = None, None, []
    out_dir = dinov3_root(ctx) / run_name(s)
    for f in range(s.folds):
        te = bio["fold"].to_numpy() == f
        train_pat = bio.loc[~te, "patient_id"].tolist()
        tr_p, va_p = inner_split(train_pat, s.val_fraction, seed + f)
        tr = bio[~te & bio["patient_id"].isin(tr_p)]
        va = bio[~te & bio["patient_id"].isin(va_p)]
        log.info("fold %d/%d: train %d B-scans (%d patients), validate %d, test %d", f + 1, s.folds, len(tr),
                 len(tr_p), len(va), int(te.sum()))
        net, h = train_fold(s, tr, va, names, device, f)
        history += h
        oof[te] = predict(net, make_loader(bio.loc[te, "file"], None, s, train=False), device)
        ti = idx["fold"].to_numpy() == f
        if ti.any():  # out-of-fold features for the pipeline's central B-scans of this fold's patients
            P, Fm = predict(net, make_loader(idx.loc[ti, "file"], None, s, train=False), device, features=True)
            if idx_feats is None:
                idx_feats = np.full((len(idx), Fm.shape[1]), np.nan, np.float32)
                idx_probs = np.full((len(idx), P.shape[1]), np.nan, np.float32)
            idx_feats[ti], idx_probs[ti] = Fm, P
        if s.save_models:
            torch = require("torch", "requirements-images.txt")
            torch.save({k: v.cpu() for k, v in net.named_parameters() if v.requires_grad}, out_dir / f"fold{f}_trainable.pt")
        del net
        _empty_cache(device)
    return oof, idx_probs, idx_feats, history


def finetune(ctx: Ctx, s: FTSettings, downstream: bool = True) -> dict:
    """Patient-level cross-validated fine-tuning on the biomarker labels, out-of-fold features, then the analysis."""
    set_seed(int(ctx.cfg["seed"]))
    out_dir = dinov3_root(ctx) / run_name(s)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(asdict(s), out_dir / "settings.json")
    bio, names = load_biomarker_table(ctx)
    idx = load_pipeline_index(ctx)
    if s.quick:  # small, still patient-grouped subset to test the plumbing end to end
        bio = bio.sample(frac=1, random_state=0).groupby("eye_uid").head(4).reset_index(drop=True)
    bio = bio.assign(file=s03_images.locate_images(ctx, bio["rel_path"]))
    missing = int(bio["file"].isna().sum())
    if missing:
        log.warning("%d labelled B-scans not found on disk and skipped", missing)
    bio = bio[bio["file"].notna()].reset_index(drop=True)
    pats = pd.concat([bio[["patient_id", "trial"]], idx[["patient_id", "trial"]].astype({"trial": object})])
    folds = assign_folds(pats, s.folds, int(ctx.cfg["seed"]))
    bio["fold"] = bio["patient_id"].map(folds)
    idx["fold"] = idx["patient_id"].map(folds)
    t0 = time.time()
    if s.strategy == "linear_probe":
        oof, idx_probs, idx_feats, history = _linear_probe(ctx, s, bio, names, idx, folds)
    else:
        oof, idx_probs, idx_feats, history = _cross_validate_torch(ctx, s, bio, names, idx, folds)
    minutes = (time.time() - t0) / 60

    Y = bio[names].to_numpy(dtype=float)
    by_fold = pd.concat([label_metrics(Y[bio["fold"] == f], oof[bio["fold"] == f], names).assign(fold=f)
                         for f in range(s.folds)])
    overall = label_metrics(Y, oof, names)
    by_fold.to_csv(out_dir / "metrics_by_fold.csv", index=False)
    overall.to_csv(out_dir / "metrics_overall.csv", index=False)
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    pred = bio[["rel_path", "patient_id", "eye_uid", "visit_num", "scan_idx", "trial", "fold"]].copy()
    for j, n in enumerate(names):
        pred[f"true__{n}"], pred[f"prob__{n}"] = Y[:, j], oof[:, j]
    pred.to_csv(out_dir / "oof_predictions.csv", index=False)

    X = idx_probs if s.feature_kind == "probs" else idx_feats
    ok = ~np.isnan(X).any(axis=1)
    fname = features_path(ctx, f"visit_embeddings_{run_name(s)}.npz")
    label = f"{s.model} {s.strategy} on biomarkers, out-of-fold {s.feature_kind}"
    s04_embeddings.save_visit_embeddings(ctx, idx[ok], X[ok], label, fname)
    summary = {"run": run_name(s), "minutes": round(minutes, 1), "macro_auroc": float(overall["auroc"].mean()),
               "macro_ap": float(overall["ap"].mean()), "n_bscans": int(len(bio)), "features_file": fname,
               "feature_dim": int(X.shape[1])}
    write_json(summary, out_dir / "finetune_summary.json")
    log.info("Out-of-fold macro AUROC %.3f over %d biomarkers (%.1f min)", summary["macro_auroc"], len(names), minutes)
    if downstream:
        summary["downstream"] = run_downstream(ctx, fname, out_dir, label)
    if s.strategy != "linear_probe" and idx_probs is not None:
        # the same fold models also give the other feature kind: analyse it too, in its own folder
        other = "embedding" if s.feature_kind == "probs" else "probs"
        so = copy.copy(s)
        so.feature_kind = other
        Xo = idx_probs if other == "probs" else idx_feats
        oko = ~np.isnan(Xo).any(axis=1)
        fo = features_path(ctx, f"visit_embeddings_{run_name(so)}.npz")
        lo = f"{s.model} {s.strategy} on biomarkers, out-of-fold {other}"
        s04_embeddings.save_visit_embeddings(ctx, idx[oko], Xo[oko], lo, fo)
        od = dinov3_root(ctx) / run_name(so)
        od.mkdir(parents=True, exist_ok=True)
        for f in ("settings.json", "metrics_by_fold.csv", "metrics_overall.csv", "history.csv", "oof_predictions.csv"):
            shutil.copy(out_dir / f, od / f)
        write_json({**summary, "run": run_name(so), "features_file": fo, "feature_dim": int(Xo.shape[1]),
                    "downstream": None}, od / "finetune_summary.json")
        if downstream:
            summary["downstream_" + other] = run_downstream(ctx, fo, od, lo)
    return summary


# ------------------------------------------------------------------------------------------------
# Downstream analysis and comparison
# ------------------------------------------------------------------------------------------------
def run_downstream(ctx: Ctx, features_fname: str, out_dir: Path, label: str) -> dict:
    """QC, longitudinal mixed models, stratification and report with another features file, in out_dir."""
    from .steps import s05_qc, s06_longitudinal, s07_stratify, s08_report

    cfg = copy.deepcopy(ctx.cfg)
    cfg.setdefault("embeddings", {})["features_file"] = features_fname
    sub = Ctx(cfg=cfg, mode="full", data=ctx.data, results=Path(out_dir))
    for p in (sub.results, sub.figures):
        p.mkdir(parents=True, exist_ok=True)
    for f in ("labels_report.json", "images_report.json"):
        if (ctx.results / f).exists():
            shutil.copy(ctx.results / f, sub.results / f)
    if not (sub.results / "labels_report.json").exists():
        raise SystemExit("results/labels_report.json not found: run the main pipeline (labels step) first.")
    z = np.load(ctx.processed / features_fname, allow_pickle=True)
    write_json({"backbone": label, "n_images": int(len(z["X"])), "dim": int(z["X"].shape[1]),
                "n_eye_visits": int(len(z["X"])), "features_file": features_fname}, sub.results / "embeddings_report.json")
    log.info("Downstream analysis with %s → %s", features_fname, sub.results)
    s05_qc.run(sub)
    s06_longitudinal.run(sub)
    s07_stratify.run(sub)
    s08_report.run(sub)
    return summarise(sub.results)


def summarise(results: Path) -> dict:
    """Key numbers of one analysis folder (same keys for every backbone)."""
    results = Path(results)
    qc = read_json(results / "qc_report.json") if (results / "qc_report.json").exists() else {}
    lon = read_json(results / "longitudinal.json") if (results / "longitudinal.json").exists() else {}
    st = read_json(results / "stratification.json") if (results / "stratification.json").exists() else {}
    emb = read_json(results / "embeddings_report.json") if (results / "embeddings_report.json").exists() else {}
    ft = read_json(results / "finetune_summary.json") if (results / "finetune_summary.json").exists() else {}
    chosen = next((r for r in st.get("selection", []) if r["k"] == st.get("chosen_k")), {})
    mae = lon.get("held_out", {}).get("mae", {})
    return {
        "features": emb.get("backbone", "?"), "dim": emb.get("dim"),
        "biomarker macro AUROC (OOF)": ft.get("macro_auroc"),
        "trial probe": qc.get("trial_probe_balanced_accuracy"),
        "slope": lon.get("population_slope", {}).get("estimate"),
        "LR p (M1 vs M0)": lon.get("model_comparison", {}).get("lr_p"),
        "MAE no change": mae.get("no change"), "MAE M0": mae.get("M0 clinical"), "MAE M1": mae.get("M1 clinical + features"),
        "k": st.get("chosen_k"), "silhouette": chosen.get("silhouette"), "bootstrap ARI": chosen.get("ari_stability"),
        "KW p": st.get("kruskal_wallis", {}).get("p"),
    }


def compare(ctx: Ctx) -> pd.DataFrame:
    """ResNet-50 main run vs every DINOv3 run under dinov3/results/, one row each; saved as comparison.csv/.md."""
    rows = []
    if (ctx.results / "longitudinal.json").exists():
        rows.append({"run": "main pipeline", **summarise(ctx.results)})
    root = dinov3_root(ctx)
    for d in sorted(p for p in root.iterdir() if p.is_dir() and (p / "longitudinal.json").exists()):
        rows.append({"run": d.name, **summarise(d)})
    table = pd.DataFrame(rows)
    if len(table):
        table.to_csv(root / "comparison.csv", index=False)
        (root / "comparison.md").write_text(table.round(4).to_markdown(index=False) if _has_tabulate()
                                            else table.round(4).to_string(index=False), encoding="utf-8")
    return table


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def load_history(ctx: Ctx, s: FTSettings) -> pd.DataFrame:
    p = dinov3_root(ctx) / run_name(s) / "history.csv"
    return pd.read_csv(p) if p.exists() and p.stat().st_size > 1 else pd.DataFrame()


def describe_run(ctx: Ctx, s: FTSettings) -> str:
    return json.dumps(asdict(s), indent=2)
