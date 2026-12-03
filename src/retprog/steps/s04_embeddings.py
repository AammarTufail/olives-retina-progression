"""Step 4 – deep-learning image embeddings, pooled per eye-visit.

Backbones
  resnet50       ImageNet ResNet-50 (timm, no login needed) – default, works everywhere
  dinov2_small   self-supervised DINOv2 ViT-S/14 (timm, no login needed)
  retfound_oct   RETFound OCT foundation model (gated on Hugging Face: accept the terms,
                 then `huggingface-cli login` or set HF_TOKEN). Weights are CC BY-NC 4.0.
  timm:<name>    any timm model, e.g. timm:convnext_tiny

Runs on Apple Silicon GPUs (MPS), NVIDIA (CUDA) or CPU.
Output: data/processed/visit_embeddings.npz  (X, eye_uid, visit_num, backbone)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..utils import Ctx, log, require, write_json

RETFOUND_REPO = "YukunZhou/RETFound_mae_natureOCT"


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
    if name.startswith("timm:"):
        return timm.create_model(name.split(":", 1)[1], pretrained=True, num_classes=0)
    raise SystemExit(f"Unknown backbone '{name}'")


def embed_images(files: list[str], backbone: str, image_size: int, batch_size: int, device_pref: str) -> np.ndarray:
    torch = require("torch", "requirements-images.txt")
    from PIL import Image

    device = pick_device(device_pref)
    log.info("Embedding %d images with %s on %s", len(files), backbone, device)
    model = load_backbone(backbone, image_size).eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)

    def load(p):
        im = Image.open(p)
        if im.mode in ("I", "I;16", "I;16B", "F"):  # 16-bit / float scans: rescale to 0-1 ourselves
            a = np.asarray(im, dtype=np.float32)
            a = (a - a.min()) / (np.ptp(a) + 1e-6)
            im = Image.fromarray((a * 255).astype(np.uint8))
        im = im.convert("L").resize((image_size, image_size), Image.BILINEAR)
        a = np.asarray(im, dtype=np.float32) / 255.0
        return np.repeat(a[None], 3, axis=0)  # grey OCT -> 3 channels

    feats = []
    try:
        from tqdm import tqdm
        batches = tqdm(range(0, len(files), batch_size), unit="batch")
    except ImportError:
        batches = range(0, len(files), batch_size)
    with torch.no_grad():
        for i in batches:
            x = torch.from_numpy(np.stack([load(p) for p in files[i:i + batch_size]])).to(device)
            x = (x - mean) / std
            feats.append(model(x).float().cpu().numpy())
    return np.concatenate(feats, axis=0)


def run(ctx: Ctx) -> dict:
    ecfg = ctx.cfg["embeddings"]
    idx = pd.read_csv(ctx.interim / "image_index.csv")
    if idx.empty:
        raise SystemExit("No images to embed: step 'images' matched 0 label paths to image files. "
                         "See its warning above and docs/DATA.md (or set images.root in config.yaml).")
    X = embed_images(idx["file"].tolist(), ecfg["backbone"], int(ecfg["image_size"]), int(ecfg["batch_size"]),
                     ecfg.get("device", "auto"))
    np.savez_compressed(ctx.interim / "image_embeddings.npz", X=X, files=idx["file"].values)
    df = pd.DataFrame(X)
    df["eye_uid"], df["visit_num"] = idx["eye_uid"].values, idx["visit_num"].values
    pooled = df.groupby(["eye_uid", "visit_num"]).mean()
    np.savez_compressed(ctx.processed / "visit_embeddings.npz", X=pooled.values.astype(np.float32),
                        eye_uid=np.array([k[0] for k in pooled.index]),
                        visit_num=np.array([k[1] for k in pooled.index]), backbone=ecfg["backbone"])
    info = {"backbone": ecfg["backbone"], "n_images": int(len(X)), "dim": int(X.shape[1]),
            "n_eye_visits": int(len(pooled))}
    write_json(info, ctx.results / "embeddings_report.json")
    log.info("Saved %d eye-visit embeddings of dimension %d", len(pooled), X.shape[1])
    return info
