"""Synthetic OLIVES-like data for a no-download demo and for tests.

Creates a labels zip whose tables mimic the OLIVES layout (an image-path column,
Patient_ID, Eye_ID, BCVA, CST, binary biomarkers), plus fake image embeddings.
Three hidden phenotypes have different baseline features AND different rates of
BCVA change, so the pipeline has a real signal to recover.
"""
from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd

from .utils import Ctx, log

TRIALS = {"PRIME": ("PRIME", "ARM1"), "TREX_DME": ("TREX DME", "GILA")}


def generate(ctx: Ctx, n_patients: int = 60, seed: int = 42, dim: int = 64) -> None:
    rng = np.random.default_rng(seed)
    rows, bio_rows, emb_rows, emb_keys = [], [], [], []
    centres = rng.normal(0, 1, size=(3, dim)) * 1.6
    slopes = {0: -2.5, 1: 0.5, 2: 3.0}  # letters per year by phenotype
    for p in range(n_patients):
        trial = "PRIME" if p % 2 else "TREX_DME"
        tdir, arm = TRIALS[trial]
        pid = 100 + p
        eyes = ["OD", "OS"] if rng.random() < 0.35 else [rng.choice(["OD", "OS"])]
        for e_i, lat in enumerate(eyes):
            eye_id = pid * 10 + e_i
            ph = int(rng.integers(0, 3))
            weeks = sorted({0, *rng.choice(np.arange(4, 104, 4), size=int(rng.integers(3, 9)), replace=False)})
            base = float(np.clip(rng.normal(66 - 6 * ph, 9), 35, 90))
            cst0 = float(rng.normal(320 + 60 * ph, 40))
            eye_slope = slopes[ph] + rng.normal(0, 1.5) + (1.0 if trial == "PRIME" else 0)
            for w in weeks:
                t = w / 52
                bcva = float(np.clip(base + eye_slope * t + rng.normal(0, 3), 0, 100))
                cst = float(cst0 - 25 * t * (ph - 1) + rng.normal(0, 15))
                folder = f"{pid:04d}{lat}"
                for scan in range(20, 30):  # 10 central B-scans of a 49-scan volume
                    path = f"/{tdir}/{arm}/{folder}/W{w}/{lat}/{scan}.tif"
                    rows.append({"Path (Trial/Arm/Folder/Visit/Eye/Image Name)": path, "Scan (n/49)": scan,
                                 "BCVA": round(bcva), "CST": round(cst), "Eye_ID": eye_id, "Patient_ID": pid})
                    if scan == 25:
                        bio_rows.append({"Path (Trial/Arm/Folder/Visit/Eye/Image Name)": path,
                                         "Fluid (IRF)": int(rng.random() < 0.2 + 0.25 * ph),
                                         "DRT/ME": int(rng.random() < 0.15 + 0.2 * ph),
                                         "Disruption of EZ": int(rng.random() < 0.1 + 0.2 * ph),
                                         "Eye_ID": eye_id, "BCVA": round(bcva), "CST": round(cst), "Patient_ID": pid})
                vec = centres[ph] + rng.normal(0, 1, dim) + (0.35 if trial == "PRIME" else 0)  # mild site effect
                emb_rows.append(vec + rng.normal(0, 0.3, dim) * t)
                emb_keys.append((f"{pid}_{eye_id}", w))
    lab = pd.DataFrame(rows)
    bio = pd.DataFrame(bio_rows)
    zpath = ctx.raw / ctx.cfg["zenodo"]["labels_file"]
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        buf = io.BytesIO()
        lab.to_excel(buf, index=False)
        z.writestr("OLIVES_Dataset_Labels/ml_centric_labels/Clinical_Data_Images.xlsx", buf.getvalue())
        z.writestr("OLIVES_Dataset_Labels/ml_centric_labels/Biomarker_Clinical_Data_Images.csv", bio.to_csv(index=False))
    ctx.processed.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ctx.processed / "visit_embeddings.npz", X=np.array(emb_rows, dtype=np.float32),
                        eye_uid=np.array([k[0] for k in emb_keys]), visit_num=np.array([k[1] for k in emb_keys]),
                        backbone="synthetic")
    log.info("Synthetic demo data: %d image rows, %d eyes, labels zip at %s", len(lab),
             lab["Eye_ID"].nunique(), zpath)
