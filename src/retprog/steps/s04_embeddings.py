"""Step 4 – deep-learning image embeddings, pooled per eye-visit.

Backbones
  resnet50       ImageNet ResNet-50 (timm, no login needed) – default, works everywhere
  dinov2_small   self-supervised DINOv2 ViT-S/14 (timm, no login needed)
  retfound_oct   RETFound OCT foundation model (gated on Hugging Face: accept the terms,
                 then `huggingface-cli login` or set HF_TOKEN). Weights are CC BY-NC 4.0.
  dinov3_vits16 / dinov3_vits16plus / dinov3_vitb16 / dinov3_vitl16 / dinov3_vith16plus / dinov3_vit7b16
                 Meta's DINOv3 self-supervised ViTs (Aug 2025) via Hugging Face transformers; gated:
                 accept the DINOv3 licence on the model page, then `huggingface-cli login`
  dinov3:<id>    any DINOv3 checkpoint by Hugging Face id or local folder (e.g. a fine-tuned model)
  timm:<name>    any timm model, e.g. timm:convnext_tiny

Runs on Apple Silicon GPUs (MPS), NVIDIA (CUDA) or CPU.
Output: data/processed/<embeddings.features_file> (default visit_embeddings.npz; X, eye_uid, visit_num, backbone)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..utils import Ctx, log, require, write_json

RETFOUND_REPO = "YukunZhou/RETFound_mae_natureOCT"
DINOV3_MODELS = {  # short name -> Hugging Face repo (all pretrained on LVD-1689M)
    "dinov3_vits16": "facebook/dinov3-vits16-pretrain-lvd1689m",          # 21M params
    "dinov3_vits16plus": "facebook/dinov3-vits16plus-pretrain-lvd1689m",  # 29M
    "dinov3_vitb16": "facebook/dinov3-vitb16-pretrain-lvd1689m",          # 86M
    "dinov3_vitl16": "facebook/dinov3-vitl16-pretrain-lvd1689m",          # 300M
    "dinov3_vith16plus": "facebook/dinov3-vith16plus-pretrain-lvd1689m",  # 840M
    "dinov3_vit7b16": "facebook/dinov3-vit7b16-pretrain-lvd1689m",        # 6.7B (inference only on a laptop)
}
# The same DINOv3 LVD-1689M weights, republished by timm on Hugging Face without the manual access gate.
# Used automatically when the official (gated) repo cannot be loaded, e.g. no `huggingface-cli login`.
DINOV3_TIMM = {
    "facebook/dinov3-vits16-pretrain-lvd1689m": "vit_small_patch16_dinov3.lvd1689m",
    "facebook/dinov3-vits16plus-pretrain-lvd1689m": "vit_small_plus_patch16_dinov3.lvd1689m",
    "facebook/dinov3-vitb16-pretrain-lvd1689m": "vit_base_patch16_dinov3.lvd1689m",
    "facebook/dinov3-vitl16-pretrain-lvd1689m": "vit_large_patch16_dinov3.lvd1689m",
    "facebook/dinov3-vith16plus-pretrain-lvd1689m": "vit_huge_plus_patch16_dinov3.lvd1689m",
    "facebook/dinov3-vit7b16-pretrain-lvd1689m": "vit_7b_patch16_dinov3.lvd1689m",
}
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def dinov3_repo(name: str) -> str | None:
    """Hugging Face id / local folder for a DINOv3 backbone name, or None if it is not a DINOv3 name."""
    if name in DINOV3_MODELS:
        return DINOV3_MODELS[name]
    if name.startswith("dinov3:"):
        return name.split(":", 1)[1]
    return None


def features_file(ecfg: dict) -> str:
    """Name of the per-visit embeddings file (lets several backbones coexist in data/processed/)."""
    return ecfg.get("features_file") or "visit_embeddings.npz"


def load_oct(path, image_size: int) -> np.ndarray:
    """Read one OCT B-scan as a 3 x H x W float array in [0, 1] (grey repeated on 3 channels)."""
    from PIL import Image

    im = Image.open(path)
    if im.mode in ("I", "I;16", "I;16B", "F"):  # 16-bit / float scans: rescale to 0-1 ourselves
        a = np.asarray(im, dtype=np.float32)
        a = (a - a.min()) / (np.ptp(a) + 1e-6)
        im = Image.fromarray((a * 255).astype(np.uint8))
    im = im.convert("L").resize((image_size, image_size), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32) / 255.0
    return np.repeat(a[None], 3, axis=0)


def load_hf_dinov3(repo: str):
    """A DINOv3 model, wrapped to return one pooled vector per image (CLS token after the final norm).

    Tries the official transformers checkpoint first (gated: needs an accepted licence + login); if that
    fails and timm hosts the same weights, loads timm's ungated copy instead. Set the environment variable
    DINOV3_SOURCE=timm to skip the official attempt, or DINOV3_SOURCE=hf to forbid the fallback.
    """
    import os

    source = os.environ.get("DINOV3_SOURCE", "auto").lower()
    if source == "timm" and repo in DINOV3_TIMM:
        return load_timm_dinov3(DINOV3_TIMM[repo])
    transformers = require("transformers", "requirements-images.txt")
    try:
        model = transformers.AutoModel.from_pretrained(repo)
    except OSError as exc:
        if repo in DINOV3_TIMM and source != "hf":
            log.warning("Official DINOv3 repo %s not accessible (%s); using timm's copy of the same weights: %s",
                        repo, str(exc).splitlines()[0][:120], DINOV3_TIMM[repo])
            return load_timm_dinov3(DINOV3_TIMM[repo])
        raise SystemExit(
            f"Could not load DINOv3 '{repo}' ({str(exc).splitlines()[0]}).\n"
            f"1) Open https://huggingface.co/{repo} and accept the DINOv3 licence\n"
            "2) Run: huggingface-cli login   (or set HF_TOKEN)\n"
            "3) DINOv3 needs transformers >= 4.56: ./scripts/setup_mac.sh --images") from exc
    return PooledHF(model)


def _pooled_hf_class():
    torch = require("torch", "requirements-images.txt")

    class _PooledHF(torch.nn.Module):
        """Wraps a transformers vision model: images -> pooled embedding (CLS token after the final norm)."""

        def __init__(self, model):
            super().__init__()
            self.model = model
            cfg = model.config
            self.dim = getattr(cfg, "hidden_size", None) or cfg.hidden_sizes[-1]

        def forward(self, x):
            out = self.model(pixel_values=x)
            pooled = getattr(out, "pooler_output", None)
            return pooled if pooled is not None else out.last_hidden_state[:, 0]

    return _PooledHF


def PooledHF(model):  # noqa: N802 - factory so torch is only imported when needed
    return _pooled_hf_class()(model)


def load_timm_dinov3(timm_name: str):
    """DINOv3 from timm (ungated mirror of Meta's weights), same interface as PooledHF: .model, .dim, CLS output."""
    timm = require("timm", "requirements-images.txt")
    torch = require("torch", "requirements-images.txt")
    try:
        model = timm.create_model(timm_name, pretrained=True, num_classes=0, dynamic_img_size=True)
    except Exception as exc:
        raise SystemExit(f"Could not load timm DINOv3 '{timm_name}' ({exc}). DINOv3 in timm needs timm >= 1.0.20.") from exc

    class _PooledTimm(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.model = m
            self.dim = m.num_features

        def forward(self, x):
            return self.model.forward_features(x)[:, 0]  # CLS token after the final norm (= HF pooler_output)

    log.info("Loaded DINOv3 from timm: %s (%d-d)", timm_name, model.num_features)
    return _PooledTimm(model)


def pick_device(pref: str = "auto"):
    torch = require("torch", "requirements-images.txt")
    if pref != "auto":
        return torch.device(pref)
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_backbone(name: str, image_size: int):
    timm = require("timm", "requirements-images.txt")
    torch = require("torch", "requirements-images.txt")
    if name == "resnet50":
        return timm.create_model("resnet50", pretrained=True, num_classes=0)
    if name == "dinov2_small":
        return timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0,
                                 img_size=image_size)
    if name == "retfound_oct":
        hub = require("huggingface_hub", "requirements-images.txt")
        try:
            files = hub.list_repo_files(RETFOUND_REPO)
            weight = next(f for f in files if f.endswith((".pth", ".pt", ".bin", ".safetensors")))
            path = hub.hf_hub_download(RETFOUND_REPO, weight)
        except Exception as exc:
            raise SystemExit(
                f"Could not download RETFound ({exc}).\n1) Open https://huggingface.co/{RETFOUND_REPO} and accept "
                "the access terms\n2) Run: huggingface-cli login   (or set HF_TOKEN)\n"
                "Or use embeddings.backbone: resnet50 / dinov2_small in config.yaml.") from exc
        model = timm.create_model("vit_large_patch16_224", pretrained=False, num_classes=0,
                                  global_pool="avg", fc_norm=False, img_size=image_size)
        if path.endswith(".safetensors"):
            from safetensors.torch import load_file
            state = load_file(path)
        else:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        state = {k.replace("module.", ""): v for k, v in state.items()
                 if not k.startswith(("decoder", "mask_token", "head"))}
        res = model.load_state_dict(state, strict=False)
        log.info("RETFound loaded (missing=%d, unexpected=%d keys)", len(res.missing_keys), len(res.unexpected_keys))
        return model
    if dinov3_repo(name):
        return load_hf_dinov3(dinov3_repo(name))
    if name.startswith("timm:"):
        return timm.create_model(name.split(":", 1)[1], pretrained=True, num_classes=0)
    raise SystemExit(f"Unknown backbone '{name}'")


def embed_images(files: list[str], backbone: str, image_size: int, batch_size: int, device_pref: str,
                 model=None) -> np.ndarray:
    """Pooled embedding of every image. Pass `model` to embed with an already loaded (e.g. fine-tuned) network."""
    torch = require("torch", "requirements-images.txt")

    device = pick_device(device_pref)
    log.info("Embedding %d images with %s on %s", len(files), backbone, device)
    model = (model if model is not None else load_backbone(backbone, image_size)).eval().to(device)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1).to(device)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1).to(device)
    feats = []
    try:
        from tqdm import tqdm
        batches = tqdm(range(0, len(files), batch_size), unit="batch")
    except ImportError:
        batches = range(0, len(files), batch_size)
    with torch.no_grad():
        for i in batches:
            x = torch.from_numpy(np.stack([load_oct(p, image_size) for p in files[i:i + batch_size]])).to(device)
            x = (x - mean) / std
            feats.append(model(x).float().cpu().numpy())
    return np.concatenate(feats, axis=0)


def save_visit_embeddings(ctx: Ctx, idx: pd.DataFrame, X: np.ndarray, label: str, fname: str) -> int:
    """Average image embeddings per eye-visit and write them in the format the analysis steps read."""
    df = pd.DataFrame(X)
    df["eye_uid"], df["visit_num"] = idx["eye_uid"].to_numpy(dtype=object), idx["visit_num"].to_numpy()
    pooled = df.groupby(["eye_uid", "visit_num"]).mean()
    np.savez_compressed(ctx.processed / fname, X=pooled.values.astype(np.float32),
                        eye_uid=np.array([str(k[0]) for k in pooled.index]),
                        visit_num=np.array([k[1] for k in pooled.index]), backbone=label)
    return len(pooled)


def run(ctx: Ctx) -> dict:
    ecfg = ctx.cfg["embeddings"]
    idx = pd.read_csv(ctx.interim / "image_index.csv")
    if idx.empty:
        raise SystemExit("No images to embed: step 'images' matched 0 label paths to image files. "
                         "See its warning above and docs/DATA.md (or set images.root in config.yaml).")
    X = embed_images(idx["file"].tolist(), ecfg["backbone"], int(ecfg["image_size"]), int(ecfg["batch_size"]),
                     ecfg.get("device", "auto"))
    fname = features_file(ecfg)
    np.savez_compressed(ctx.interim / fname.replace("visit_", "image_", 1), X=X, files=idx["file"].to_numpy(dtype=object))
    n = save_visit_embeddings(ctx, idx, X, ecfg["backbone"], fname)
    info = {"backbone": ecfg["backbone"], "n_images": int(len(X)), "dim": int(X.shape[1]), "n_eye_visits": n,
            "features_file": fname}
    write_json(info, ctx.results / "embeddings_report.json")
    log.info("Saved %d eye-visit embeddings of dimension %d to %s", n, X.shape[1], fname)
    return info
