"""Step 3 – select a small, representative subset of OCT B-scans per eye-visit.

OLIVES has ~49 B-scans per volume and ~78k images in total (34 GB). For an
interview-sized project we keep the ``scans_per_visit`` most central B-scans of
each eye-visit and extract only those from OLIVES.zip (or link to an existing
unzipped folder set in ``images.root``).

Output: data/interim/image_index.csv  (eye_uid, visit_num, rel_path, file)
"""
from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from ..columns import suffix_key
from ..utils import ROOT, Ctx, log, write_json

IMG_EXT = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")


def select_scans(img: pd.DataFrame, k: int, modality: str = "oct") -> pd.DataFrame:
    """Keep the k B-scans closest to the volume centre for every eye-visit."""
    df = img.copy()
    is_fundus = df["rel_path"].str.lower().str.contains("fundus", regex=False) | df["scan_idx"].isna()
    df = df[is_fundus] if modality == "fundus" else df[~is_fundus]
    if df.empty:
        raise SystemExit(f"No '{modality}' images found in the labels. Try images.modality: oct")
    if modality == "fundus" or df["scan_idx"].isna().all():
        return df.groupby(["eye_uid", "visit_num"], group_keys=False).head(max(1, k))
    centre = df.groupby(["eye_uid", "visit_num"])["scan_idx"].transform("median")
    df["dist"] = (df["scan_idx"] - centre).abs()
    df = df.sort_values(["eye_uid", "visit_num", "dist"])
    return df.groupby(["eye_uid", "visit_num"], group_keys=False).head(k).drop(columns="dist")


def index_folder(root: Path) -> dict[str, Path]:
    idx = {}
    for p in root.rglob("*"):
        if p.suffix.lower() in IMG_EXT:
            idx[suffix_key(str(p))] = p
    return idx


def _extract_wanted(z: zipfile.ZipFile, wanted: set[str], out_dir: Path, found: dict[str, str]) -> int:
    """Extract the wanted images from a zip, descending into nested zips (OLIVES.zip holds
    TREX_DME.zip and Prime_FULL.zip). Nested archives are compressed, so random access is slow:
    members are read in on-disk order, which makes each nested archive a single forward pass.
    Returns the number of images seen in the archive."""
    n_images, todo = 0, []
    for info in z.infolist():
        if info.is_dir():
            continue
        name = info.filename.lower()
        if name.endswith(".zip"):
            log.info("Reading nested archive %s (%.1f GB; a few minutes) …", info.filename, info.file_size / 1e9)
            with z.open(info) as fh, zipfile.ZipFile(fh) as inner:
                n_images += _extract_wanted(inner, wanted, out_dir, found)
        elif name.endswith(IMG_EXT):
            n_images += 1
            key = suffix_key(info.filename)
            if key in wanted and key not in found:
                todo.append((info, key))
    todo.sort(key=lambda t: t[0].header_offset)
    for info, key in tqdm(todo, unit="img", desc="extracting", disable=not todo):
        target = out_dir / info.filename
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
        found[key] = str(target)
    return n_images


def locate_images(ctx: Ctx, rel_paths) -> list[str | None]:
    """Local file for every label path (None if not found).

    Uses images.root when set (an already unzipped copy); otherwise extracts what is missing from
    OLIVES.zip (descending into its nested zips) into data/interim/images/. Already extracted files
    are reused, so calling this again is instant.
    """
    rel_paths = list(rel_paths)
    root_cfg = ctx.cfg["images"].get("root")
    if root_cfg:  # images already unzipped by the user
        root = Path(root_cfg)
        root = root if root.is_absolute() else ROOT / root
        log.info("Indexing existing image folder %s …", root)
        idx = index_folder(root)
        return [str(idx[suffix_key(p)]) if suffix_key(p) in idx else None for p in rel_paths]
    out_dir = ctx.interim / "images"
    zpath = ctx.raw / ctx.cfg["zenodo"]["images_file"]
    wanted = {suffix_key(p) for p in rel_paths}
    found = {k: str(v) for k, v in index_folder(out_dir).items() if k in wanted} if out_dir.exists() else {}
    if len(found) < len(wanted):  # extract only what is not on disk yet
        if not zpath.exists():
            raise SystemExit(f"{zpath} not found. Run --mode full to download it, or set images.root in config.yaml.")
        with zipfile.ZipFile(zpath) as z:
            n_images = _extract_wanted(z, wanted, out_dir, found)
        log.info("Archive contains %d images; %d of the %d requested are now in %s",
                 n_images, len(found), len(wanted), out_dir)
    else:
        log.info("All %d requested images already extracted in %s", len(wanted), out_dir)
    return [found.get(suffix_key(p)) for p in rel_paths]


def run(ctx: Ctx) -> dict:
    img = pd.read_csv(ctx.processed / "images.csv")
    k = int(ctx.cfg["images"]["scans_per_visit"])
    sel = select_scans(img, k, ctx.cfg["images"].get("modality", "oct"))
    log.info("Selected %d images (%d per eye-visit) from %d labelled images", len(sel), k, len(img))
    files = locate_images(ctx, sel["rel_path"])
    sel = sel.assign(file=files)
    matched = sel["file"].notna()
    if matched.mean() < 0.5:
        log.warning("Only %.0f%% of label paths matched image files. Check the folder layout (see docs/DATA.md).",
                    100 * matched.mean())
    sel[matched].to_csv(ctx.interim / "image_index.csv", index=False)
    info = {"selected": int(len(sel)), "matched": int(matched.sum()), "match_rate": float(matched.mean()),
            "scans_per_visit": k}
    write_json(info, ctx.results / "images_report.json")
    log.info("Image subset ready: %d/%d matched", info["matched"], info["selected"])
    return info
