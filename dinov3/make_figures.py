#!/usr/bin/env python3
"""Showcase figures for the DINOv3 runs -> dinov3/figures/ (tracked in git, shown in dinov3/README.md).

Reads what run_finetune.py wrote to dinov3/results/ and dinov3/cache/, and makes:
  1 patch_pca.png          DINOv3 patch features of OCT B-scans, PCA -> RGB (no labels used at all)
  2 biomarker_auroc.png    out-of-fold AUROC per expert biomarker: ResNet-50 vs DINOv3 runs
  3 roc_curves.png         ROC curves of the most frequent biomarkers: ResNet-50 vs DINOv3 (frozen, LoRA)
  4 embedding_map.png      t-SNE of the 9,408 labelled B-scans: ResNet-50 vs DINOv3, by trial and by a biomarker
  5 retrieval.png          nearest B-scans of OTHER patients in DINOv3 space (only with --retrieval)
  6 progression.png  + robustness.png (trial-adjusted LR tests, dinov3/robustness.py)
          downstream mixed-model results per feature set (LR test p, held-out MAE, trial probe)
  7 training_curves.png    validation AUROC per epoch of the fine-tuned (LoRA) run, if present
plus summary.json with every number quoted in the README.

  python dinov3/make_figures.py [--model dinov3_vitb16] [--device auto]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

RES = ROOT / "results"                      # main ResNet-50 pipeline (shared)
INTERIM = ROOT / "data" / "interim"         # shared: central B-scan index + extracted images
HERE = ROOT / "dinov3"
DRES = HERE / "results"
CACHE = HERE / "cache"
OUT = HERE / "figures"
RETRIEVAL: dict = {}

# reference palette (dataviz skill): fixed slots, neutral grey for the baseline
GREY, BLUE, ORANGE, AQUA = "#8a8a8a", "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 150,
    "savefig.bbox": "tight",
})

def model_label(m: str) -> str:
    if m.startswith("resnet50"):
        return "ResNet-50 (ImageNet)"
    size = re.search(r"vit(s|b|l|h)16(plus)?", m)
    return f"DINOv3 ViT-{size.group(1).upper()}{'+' if size.group(2) else ''}/16" if size else m


def pretty(run: str) -> str:
    """Readable name of a run folder / feature set."""
    if run == "clinical_labels":
        return "Expert labels: 16 biomarkers + CST"
    m = model_label(run)
    if run.endswith("_linear_probe_probs") or run.endswith("_linear_probe"):
        return f"{m} → 16 predicted biomarkers (linear probe)"
    if run.endswith("_lora_probs"):
        return f"{m} LoRA → 16 predicted biomarkers"
    if run.endswith("_lora"):
        return f"{m} LoRA fine-tuned embeddings"
    if run.endswith("_frozen") or run == "resnet50":
        return f"{m} embeddings (frozen)"
    return run


def is_baseline(run: str) -> bool:
    return run.startswith("resnet50") or run == "clinical_labels"


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def short_bm(name: str) -> str:
    return (name.replace("Disruption of ", "").replace("Fully attached vitreous face", "Fully attached vitreous")
            .replace("Partially attached vitreous face", "Partially attached vitreous")
            .replace("Preretinal tissue/hemorrhage", "Preretinal tissue/haem.")
            .replace("Atrophy / thinning of retinal layers", "Atrophy/thinning"))


# ------------------------------------------------------------------------------------------------
def probe_runs() -> dict[str, Path]:
    """Biomarker-classification runs that exist: run name -> folder (with metrics_overall.csv).
    `*_lora_probs` is skipped: it is the same fine-tuned model as `*_lora` (only the saved features differ)."""
    runs = {}
    for d in sorted(DRES.glob("*")) if DRES.exists() else []:
        if (d / "metrics_overall.csv").exists() and not d.name.endswith(("_quick", "_lora_probs")):
            runs[d.name] = d
    return runs


def strategy_label(r: str) -> str:
    return model_label(r) + (", LoRA fine-tuned" if "_lora" in r else ", frozen + linear probe")


def fig_auroc(runs: dict[str, Path], summary: dict) -> tuple[str, str | None] | None:
    """ResNet-50 probe vs the best frozen DINOv3 probe vs the best LoRA run, on the biomarkers all can score."""
    if not runs:
        return None
    tabs = {r: pd.read_csv(d / "metrics_overall.csv").set_index("biomarker") for r, d in runs.items()}
    base = next((r for r in tabs if r.startswith("resnet")), None)
    probes = [r for r in tabs if not r.startswith("resnet") and "_lora" not in r]
    loras = [r for r in tabs if "_lora" in r]
    best_probe = max(probes, key=lambda r: tabs[r]["auroc"].mean())
    best_lora = max(loras, key=lambda r: tabs[r]["auroc"].mean()) if loras else None
    order = [r for r in (base, best_probe, best_lora) if r]
    colors = {base: GREY, best_probe: BLUE, best_lora: ORANGE}
    # biomarkers every shown run can score out-of-fold (serous PED: all positives in one patient fold)
    common = pd.concat([tabs[r]["auroc"] for r in order], axis=1).dropna().index
    top = order[-1]
    bms = tabs[top].loc[common].sort_values("auroc").index.tolist()
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(bms) + 1.6))
    h = 0.8 / len(order)
    y = np.arange(len(bms))
    for i, r in enumerate(order):
        vals = tabs[r].reindex(bms)["auroc"].to_numpy()
        ax.barh(y + (i - (len(order) - 1) / 2) * h, vals - 0.5, left=0.5, height=h * 0.9, color=colors[r],
                label=f"{strategy_label(r)}  (macro AUROC {np.mean(vals):.3f})")
    prev = tabs[top].reindex(bms)["prevalence"]
    ax.set_yticks(y, [f"{short_bm(b)}  ({100 * p:.1f}%)" if p < 0.01 else f"{short_bm(b)}  ({100 * p:.0f}%)"
                      for b, p in zip(bms, prev)])
    ax.axvline(0.5, color=TEXT2, lw=0.8)
    ax.set_xlim(0.3, 1.0)
    ax.set_xlabel("out-of-fold AUROC (5-fold CV by patient; 0.5 = chance)")
    ax.set_title(f"Detecting {len(bms)} expert-labelled OCT biomarkers on held-out patients")
    ax.grid(axis="y", visible=False)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="upper center", bbox_to_anchor=(0.4, -0.07), fontsize=8.5, ncol=1)
    fig.text(0.01, -0.1, "Share of B-scans with the biomarker in brackets; 9,408 B-scans, 96 eyes, 87 patients. "
             "Bars start at chance (0.5). VMT, RPE disruption and DRIL have ≤ 32 positive scans:\n"
             "their AUROCs are noisy. Serous PED is left out: all its positive scans come from patients in one fold, "
             "so a linear probe cannot be scored on it out-of-fold.", color=TEXT2, fontsize=8)
    save(fig, "biomarker_auroc.png")
    wide = pd.DataFrame({strategy_label(r): t["auroc"] for r, t in tabs.items()})
    wide.insert(0, "prevalence", tabs[top]["prevalence"])
    wide.round(4).to_csv(OUT / "biomarker_auroc.csv")
    summary["biomarker_auroc"] = {r: {"macro_common": float(t["auroc"].loc[common].mean()),
                                      "macro_ap_common": float(t["ap"].loc[common].mean()),
                                      "n_common": int(len(common)),
                                      "macro_all_scored": float(np.nanmean(t["auroc"])),
                                      "per_biomarker": t["auroc"].round(4).to_dict()} for r, t in tabs.items()}
    return best_probe, best_lora


def fig_roc(runs: dict[str, Path], best_probe: str, best_lora: str | None, summary: dict) -> None:
    base = next((r for r in runs if r.startswith("resnet")), None)
    pred_b = pd.read_csv(runs[best_probe] / "oof_predictions.csv")
    names = [c[len("true__"):] for c in pred_b.columns if c.startswith("true__")]
    prev = {n: pred_b[f"true__{n}"].mean() for n in names}
    show = sorted([n for n in names if 0.05 < prev[n] < 0.95], key=lambda n: -min(prev[n], 1 - prev[n]))[:4]
    series = [(base, GREY, "ResNet-50"), (best_probe, BLUE, "DINOv3 frozen"), (best_lora, ORANGE, "DINOv3 LoRA")]
    series = [(r, c, t, pd.read_csv(runs[r] / "oof_predictions.csv")) for r, c, t in series if r]
    fig, axes = plt.subplots(1, len(show), figsize=(3.3 * len(show), 3.4), sharey=True)
    for ax, n in zip(np.atleast_1d(axes), show):
        for r, c, t, pred in series:
            m = pred[f"true__{n}"].notna() & pred[f"prob__{n}"].notna()
            yy, pp = pred.loc[m, f"true__{n}"], pred.loc[m, f"prob__{n}"]
            fpr, tpr, _ = roc_curve(yy, pp)
            ax.plot(fpr, tpr, color=c, lw=2, label=f"{t}  {roc_auc_score(yy, pp):.2f}")
        ax.plot([0, 1], [0, 1], color=GRID, lw=1, ls="--")
        ax.set(title=f"{short_bm(n)}\n(prevalence {100 * prev[n]:.0f}%)", xlabel="false-positive rate")
        ax.title.set_fontsize(9.5)
        ax.legend(loc="lower right", fontsize=8, title="AUROC", title_fontsize=8)
        ax.set_aspect("equal")
    np.atleast_1d(axes)[0].set_ylabel("true-positive rate")
    fig.suptitle(f"ROC on held-out patients: ResNet-50 vs {model_label(best_probe)} frozen"
                 + (f" and {model_label(best_lora)} LoRA fine-tuned" if best_lora else ""),
                 fontsize=11, fontweight="bold", y=1.04)
    save(fig, "roc_curves.png")


# ------------------------------------------------------------------------------------------------
def load_bio_embeddings(name: str):
    p = CACHE / f"bio_embeddings_{name}.npz"
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=True)
    return z["X"], [str(f) for f in z["files"]]


def fig_embedding_map(model: str, runs: dict[str, Path], summary: dict) -> None:
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    pairs = [("resnet50", "ResNet-50 (ImageNet)"), (model, model_label(model))]
    loaded = [(n, t, load_bio_embeddings(n)) for n, t in pairs]
    loaded = [(n, t, e) for n, t, e in loaded if e is not None]
    run = next((d for r, d in runs.items() if r.startswith(model)), None)
    if len(loaded) < 2 or run is None:
        print("skip embedding_map (need bio embeddings of resnet50 and", model, ")")
        return
    pred = pd.read_csv(run / "oof_predictions.csv")
    file_of = dict(zip(pred["rel_path"], range(len(pred))))
    names = [c[len("true__"):] for c in pred.columns if c.startswith("true__")]
    # biomarker to colour by: the most balanced one
    bm = min(names, key=lambda n: abs(pred[f"true__{n}"].mean() - 0.5))
    rng = np.random.default_rng(0)
    n_all = len(loaded[0][2][1])
    sel = np.sort(rng.choice(n_all, size=min(4000, n_all), replace=False))
    fig, axes = plt.subplots(2, 2, figsize=(10, 9.4))
    knn = {}
    for row, (n, title, (X, files)) in enumerate(loaded):
        assert len(files) == len(pred), "embedding cache and predictions differ in length"
        y_trial = pred["trial"].to_numpy()
        y_bm = pred[f"true__{bm}"].to_numpy()
        groups = pred["patient_id"].astype(str).to_numpy()
        # patient-grouped kNN: how well do the raw features alone separate trial and the biomarker?
        clf = make_pipeline(StandardScaler(), KNeighborsClassifier(15, metric="cosine"))
        ok = ~np.isnan(y_bm)
        pb = cross_val_predict(clf, X[ok], y_bm[ok], groups=groups[ok], cv=GroupKFold(5), method="predict_proba")[:, 1]
        knn[title] = {"knn_auroc_" + bm: float(roc_auc_score(y_bm[ok], pb))}
        Z = PCA(50, random_state=0).fit_transform(StandardScaler().fit_transform(X[sel]))
        T = TSNE(2, perplexity=40, init="pca", random_state=0).fit_transform(Z)
        for col, (vals, labels, colors, ttl) in enumerate([
            (y_trial[sel], ["PRIME", "TREX_DME"], [ORANGE, BLUE], "coloured by trial"),
            (y_bm[sel], [0.0, 1.0], ["#c9c9c9", AQUA], f"coloured by '{short_bm(bm)}'"),
        ]):
            ax = axes[row, col]
            for lab, c in zip(labels, colors):
                m = vals == lab
                ax.scatter(T[m, 0], T[m, 1], s=4, c=c, alpha=0.65, lw=0,
                           label={0.0: "absent", 1.0: "present"}.get(lab, lab))
            ax.set_title(f"{title}: {ttl}", fontsize=10)
            ax.set_xticks([]), ax.set_yticks([])
            ax.grid(False)
            ax.legend(markerscale=4, loc="best", fontsize=8.5)
        axes[row, 1].text(0.02, 0.02, f"kNN AUROC (by patient) {knn[title]['knn_auroc_' + bm]:.2f}",
                          transform=axes[row, 1].transAxes, fontsize=9, color=TEXT)
    fig.suptitle("t-SNE of 4,000 labelled OCT B-scans: frozen features, no training", fontsize=12,
                 fontweight="bold", y=0.995)
    fig.tight_layout()
    save(fig, "embedding_map.png")
    summary["embedding_map"] = {"biomarker": bm, **knn}


def fig_retrieval(model: str, runs: dict[str, Path]) -> None:
    from PIL import Image

    e = load_bio_embeddings(model)
    run = next((d for r, d in runs.items() if r.startswith(model)), None)
    if e is None or run is None:
        return
    X, files = e
    pred = pd.read_csv(run / "oof_predictions.csv")
    names = [c[len("true__"):] for c in pred.columns if c.startswith("true__")]
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    rng = np.random.default_rng(3)
    # one query per trial, with and without fluid-like findings, central scans only
    central = pred["scan_idx"].between(20, 30).to_numpy()
    q_ids = []
    for trial in ("TREX_DME", "PRIME"):
        cand = np.flatnonzero(central & (pred["trial"] == trial).to_numpy())
        q_ids += list(rng.choice(cand, 2, replace=False))
    k = 4
    fig, axes = plt.subplots(len(q_ids), k + 1, figsize=(2.5 * (k + 1), 2.25 * len(q_ids)))
    pid = pred["patient_id"].astype(str).to_numpy()

    def present(i):
        on = [short_bm(n) for n in names if pred.loc[i, f"true__{n}"] == 1]
        return (on[0] + (f" +{len(on) - 1}" if len(on) > 1 else "")) if on else "no biomarker"

    agree = []
    for r, q in enumerate(q_ids):
        sims = Xn @ Xn[q]
        sims[pid == pid[q]] = -np.inf  # other patients only
        nn = np.argsort(-sims)[:k]
        yq = pred.loc[q, [f"true__{n}" for n in names]].to_numpy(float)
        for c, i in enumerate([q, *nn]):
            ax = axes[r, c]
            ax.imshow(Image.open(files[i]).convert("L"), cmap="gray", aspect="auto")
            ax.set_xticks([]), ax.set_yticks([])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(c == 0)
                s.set_color(BLUE), s.set_linewidth(2.5)
            if c == 0:
                ax.set_title(f"QUERY · {pred.loc[i, 'trial']}\n{present(i)}", fontsize=8, color=BLUE)
            else:
                yi = pred.loc[i, [f"true__{n}" for n in names]].to_numpy(float)
                m = ~np.isnan(yi) & ~np.isnan(yq)
                agree.append(float((yi[m] == yq[m]).mean()))
                ax.set_title(f"#{c} · cos {sims[i]:.2f} · {pred.loc[i, 'trial']}\n{present(i)}", fontsize=8)
    # reference: label agreement of random B-scan pairs from different patients
    Yall = pred[[f"true__{n}" for n in names]].to_numpy(float)
    a, b = rng.integers(0, len(pred), 20000), rng.integers(0, len(pred), 20000)
    keep = pid[a] != pid[b]
    mm = ~np.isnan(Yall[a[keep]]) & ~np.isnan(Yall[b[keep]])
    rand = float(((Yall[a[keep]] == Yall[b[keep]]) & mm).sum() / mm.sum())
    fig.suptitle(f"Nearest B-scans from OTHER patients in frozen {model_label(model)} space: the 16 expert labels "
                 f"agree {100 * np.mean(agree):.0f}% (random pairs: {100 * rand:.0f}%)",
                 fontsize=11, fontweight="bold", y=1.0)
    RETRIEVAL.update({"agreement_nn": float(np.mean(agree)), "agreement_random": rand})
    fig.tight_layout()
    save(fig, "retrieval.png")


# ------------------------------------------------------------------------------------------------
def fig_patch_pca(model: str, device: str) -> None:
    """DINO-style visualisation: PCA of patch tokens of several B-scans jointly, first 3 PCs -> RGB."""
    import torch
    from sklearn.decomposition import PCA

    from retprog.steps import s04_embeddings as s4

    from retprog import finetune as ft
    from retprog.utils import load_config, make_ctx

    idx = ft.load_pipeline_index(make_ctx(load_config(), "full"))
    rng = np.random.default_rng(7)
    picks = []
    for trial in sorted(idx["trial"].astype(str).unique()):
        d = idx[idx["trial"].astype(str) == trial]
        picks += list(d.iloc[rng.choice(len(d), 3, replace=False)]["file"])
    size = 448
    net = s4.load_hf_dinov3(s4.dinov3_repo(model)).eval()
    dev = s4.pick_device(device)
    net = net.to(dev)
    mean = torch.tensor(s4.IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(s4.IMAGENET_STD).view(1, 3, 1, 1)
    x = (torch.from_numpy(np.stack([s4.load_oct(f, size) for f in picks])) - mean) / std
    with torch.no_grad():
        m = net.model
        if hasattr(m, "forward_features") and hasattr(m, "num_prefix_tokens"):  # timm
            tok = m.forward_features(x.to(dev)).float().cpu().numpy()
            npre = m.num_prefix_tokens
        else:  # transformers
            tok = m(pixel_values=x.to(dev)).last_hidden_state.float().cpu().numpy()
            npre = 1 + getattr(m.config, "num_register_tokens", 0)
    g = size // 16
    P = tok[:, npre:, :]
    flat = P.reshape(-1, P.shape[-1])
    grey = x[:, 0].numpy() * std[0, 0, 0].item() + mean[0, 0, 0].item()           # back to [0, 1]
    bright = grey.reshape(len(picks), g, 16, g, 16).mean(axis=(2, 4)).reshape(-1)  # mean intensity per patch
    fg = bright > np.percentile(bright, 55)  # tissue (retina + choroid) vs dark vitreous / background
    pca3 = PCA(3, random_state=0).fit(flat[fg])
    rgb = pca3.transform(flat)
    lo, hi = np.percentile(rgb[fg], 1, axis=0), np.percentile(rgb[fg], 99, axis=0)
    rgb = np.clip((rgb - lo) / (hi - lo + 1e-9), 0, 1)
    rgb[~fg] = 0
    rgb = rgb.reshape(len(picks), g, g, 3)
    n = len(picks)
    fig, axes = plt.subplots(2, n, figsize=(2.3 * n, 4.9))
    tri = idx.set_index("file").loc[picks, "trial"].astype(str).to_numpy()
    for i in range(n):
        axes[0, i].imshow(x[i, 0].numpy() * std[0, 0, 0].item() + mean[0, 0, 0].item(), cmap="gray")
        axes[0, i].set_title(tri[i], fontsize=9)
        axes[1, i].imshow(rgb[i], interpolation="nearest")
        for a in axes[:, i]:
            a.set_xticks([]), a.set_yticks([])
            a.grid(False)
    axes[0, 0].set_ylabel("central OCT B-scan", fontsize=9)
    axes[1, 0].set_ylabel("DINOv3 patch PCA → RGB", fontsize=9)
    fig.suptitle(f"Frozen {model_label(model)}: patch features follow the retinal anatomy, "
                 "with no OCT training and no labels", fontsize=11, fontweight="bold")
    fig.text(0.5, -0.01, f"{g}×{g} patch tokens per scan; one PCA fitted jointly on all {n} scans, "
             "dark vitreous/background patches masked by brightness. Same colour = similar learned feature.",
             ha="center", color=TEXT2, fontsize=8)
    fig.tight_layout()
    save(fig, "patch_pca.png")


# ------------------------------------------------------------------------------------------------
def fig_progression(summary: dict) -> None:
    from retprog import finetune as ft

    rows = []
    for d in sorted(DRES.glob("*")) if DRES.exists() else []:
        if (d / "longitudinal.json").exists() and not d.name.endswith("_quick"):
            rows.append({"run": d.name, **ft.summarise(d)})
    if not rows:
        return
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "comparison.csv", index=False)
    summary["downstream"] = t.replace({np.nan: None}).to_dict(orient="records")
    order = sorted(t["run"], key=lambda x: (not x.startswith("resnet50"), "probs" in x, x))  # baseline first
    t = t.set_index("run").loc[order].reset_index()
    lab = [pretty(r) for r in t["run"]]
    color = [GREY if is_baseline(r) else (AQUA if "probs" in r else BLUE) for r in t["run"]]
    fig, axes = plt.subplots(1, 3, figsize=(15, 0.48 * len(t) + 2.2), sharey=True)
    y = np.arange(len(t))
    ax = axes[0]
    vals = -np.log10(t["LR p (M1 vs M0)"].astype(float))
    ax.barh(y, vals, color=color, height=0.6)
    ax.axvline(-np.log10(0.05), color="#ec4647", lw=1.2, ls="--")
    for yi, v, p in zip(y, vals, t["LR p (M1 vs M0)"]):
        ax.text(v, yi, f"  p={p:.3g}", va="center", fontsize=8, color=TEXT)
    ax.set(title="Do baseline image features explain\nthe rate of vision change? (LR test A)", xlabel="−log10 p\n(dashed: p = 0.05)")
    ax.set_yticks(y, lab, fontsize=8.5)
    ax = axes[1]
    ax.barh(y, t["MAE M1"].astype(float), color=color, height=0.6)
    r_nc, r_m0 = float(t["MAE no change"].iloc[0]), float(t["MAE M0"].iloc[0])
    ax.axvline(r_m0, color=TEXT2, lw=1, ls=":")
    ax.axvline(r_nc, color=TEXT2, lw=1, ls="--")
    for yi, v in zip(y, t["MAE M1"]):
        ax.text(v, yi, f" {v:.2f}", va="center", fontsize=8)
    lo = float(np.nanmin(t["MAE M1"])) - 0.6
    ax.set_xlim(lo, float(t["MAE no change"].iloc[0]) + 0.5)
    ax.set(title="Held-out patients: ΔBCVA error\n(MAE, letters; lower is better)",
           xlabel=f"MAE (letters)\ndotted: clinical only {r_m0:.2f} · dashed: no change {r_nc:.2f}")
    ax = axes[2]
    ax.barh(y, t["trial probe"].astype(float), color=color, height=0.6)
    for yi, v in zip(y, t["trial probe"]):
        ax.text(v, yi, f" {v:.2f}", va="center", fontsize=8)
    ax.set_xlim(0.4, 1.08)
    ax.axvline(0.5, color=TEXT2, lw=0.8)
    ax.set(title="Shortcut check: trial predictable\nfrom baseline features",
           xlabel="balanced accuracy\n(0.5 = no trial signal)")
    for a in axes:
        a.grid(axis="y", visible=False)
    axes[0].invert_yaxis()
    fig.suptitle("Downstream: longitudinal mixed models of ΔBCVA with each feature set (96 eyes, 1,497 follow-up visits)",
                 fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save(fig, "progression.png")


def fig_robustness(summary: dict) -> None:
    """Dot plot: LR-test p of every feature set under the four increasingly strict tests (robustness.py)."""
    p = DRES / "robustness.csv"
    if not p.exists():
        print("skip robustness (run dinov3/robustness.py first)")
        return
    t = pd.read_csv(p)
    t.round(5).to_csv(OUT / "robustness.csv", index=False)
    order = sorted(t["run"], key=lambda x: (x != "clinical_labels", not x.startswith("resnet50"), "probs" in x, x))
    t = t.set_index("run").loc[order].reset_index()
    summary["robustness"] = t.replace({np.nan: None}).to_dict(orient="records")
    tests = [("A_original_p", "A  original test\n(trial intercept only)"),
             ("B_trial_x_time_p", "B  + trial-specific slope\n(trial × time in M0 and M1)"),
             ("C_trial_centred_p", "C  B + features centred\nwithin trial"),
             ("D_trex_only_p", "D  within TREX-DME only\n(56 eyes)")]
    y = np.arange(len(t))
    color = [GREY if is_baseline(r) else (AQUA if "probs" in r else BLUE) for r in t["run"]]
    fig, axes = plt.subplots(1, 5, figsize=(17, 0.45 * len(t) + 2.0), sharey=True,
                             gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.25]})
    xmax = max(4.0, float(np.nanmax(-np.log10(t[[c for c, _ in tests]].to_numpy(float)))) + 0.6)
    for ax, (c, ttl) in zip(axes, tests):
        v = -np.log10(t[c].to_numpy(float))
        ax.hlines(y, 0, v, color=GRID, lw=2)
        ax.scatter(v, y, c=color, s=60, zorder=3, edgecolor="white", lw=1.5)
        ax.axvline(-np.log10(0.05), color="#ec4647", lw=1.1, ls="--")
        for yi, vi, pi in zip(y, v, t[c]):
            ax.text(vi + 0.15, yi, f"{pi:.2g}", va="center", fontsize=7.5, color=TEXT)
        ax.set_xlim(0, xmax)
        ax.set_title(ttl, fontsize=9.5)
        ax.set_xlabel("−log10 p  (dashed: p = 0.05)", fontsize=8.5)
        ax.grid(axis="y", visible=False)
    ax = axes[4]
    m0, m1 = t["MAE_M0_trialxtime"].to_numpy(float), t["MAE_M1_trialxtime"].to_numpy(float)
    ax.hlines(y, m0, m1, color=GRID, lw=2)
    ax.scatter(m0, y, color="white", edgecolor=GREY, s=50, zorder=3, lw=1.5, label="M0 clinical only")
    ax.scatter(m1, y, c=color, s=60, zorder=4, edgecolor="white", lw=1.5, label="M1 + features")
    for yi, a in zip(y, m1):
        ax.text(a, yi + 0.22, f"{a:.2f}", fontsize=7.5, ha="center", va="top", color=TEXT)
    lo_x = float(np.nanmin(np.r_[m0, m1]))
    hi_x = float(np.nanmax(np.r_[m0, m1]))
    ax.set_xlim(lo_x - 0.05, hi_x + 0.05)
    ax.set_title("Held-out patients: MAE (letters)\nboth models with trial × time", fontsize=9.5)
    ax.set_xlabel("MAE of ΔBCVA (lower is better)\n○ clinical only (M0)   ● + features (M1)", fontsize=8.5)
    ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [pretty(r) for r in t["run"]], fontsize=8.5)
    axes[0].invert_yaxis()
    fig.suptitle("Do baseline features explain the RATE of vision change beyond the trial? "
                 "(LR test, M1 vs M0, 10 df; mixed model, 96 eyes)", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save(fig, "robustness.png")


def fig_training(summary: dict) -> None:
    runs = [d for d in sorted(DRES.glob("*")) if (d / "history.csv").exists() and (d / "history.csv").stat().st_size > 5
            and not d.name.endswith("_quick")]
    if not runs:
        return
    h = pd.read_csv(runs[0] / "history.csv")
    if h.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    cols = [BLUE, ORANGE, AQUA, "#f2a600", "#ee7fac"]
    for f, d in h.groupby("fold"):
        axes[0].plot(d["epoch"], d["train_loss"], color=cols[int(f) % 5], lw=2, marker="o", ms=4, label=f"fold {f + 1}")
        axes[1].plot(d["epoch"], d["val_macro_auroc"], color=cols[int(f) % 5], lw=2, marker="o", ms=4)
    axes[0].set(title="Training loss (masked, class-weighted BCE)", xlabel="epoch")
    axes[1].set(title="Early-stopping validation macro AUROC\n(held-out TRAINING patients)", xlabel="epoch")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{pretty(runs[0].name)}: training curves", fontsize=11, fontweight="bold", y=1.03)
    fig.tight_layout()
    save(fig, "training_curves.png")
    summary["training"] = {"run": runs[0].name, "epochs_run": h.groupby("fold")["epoch"].max().to_dict(),
                           "seconds_per_epoch": float(h["seconds"].median())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="dinov3_vitb16", help="DINOv3 model for the patch/embedding/retrieval figures")
    ap.add_argument("--patch-model", default="dinov3_vitl16", help="DINOv3 model for the patch-PCA figure")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--skip-patch", action="store_true")
    ap.add_argument("--retrieval", action="store_true", help="also draw the (anecdotal) nearest-neighbour figure")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    summary: dict = {}
    runs = probe_runs()
    best = fig_auroc(runs, summary)
    if best:
        fig_roc(runs, *best, summary)
        summary["best_biomarker_runs"] = {"frozen_probe": best[0], "lora": best[1]}
    fig_embedding_map(a.model, runs, summary)
    if a.retrieval:  # off by default: on 4 queries it is anecdotal (see README: retrieval is a tie with ResNet-50)
        fig_retrieval(a.model, runs)
        summary["retrieval"] = RETRIEVAL
    if not a.skip_patch:
        fig_patch_pca(a.patch_model, a.device)
    fig_progression(summary)
    fig_robustness(summary)
    fig_training(summary)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print("wrote", OUT / "summary.json")


if __name__ == "__main__":
    main()
