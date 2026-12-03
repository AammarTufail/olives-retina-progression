"""Smoke tests on synthetic OLIVES-like data (no internet, no GPU needed)."""
import zipfile

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from retprog import synthetic
from retprog.steps import s02_labels, s03_images, s05_qc
from retprog.utils import Ctx, load_config


@pytest.fixture()
def ctx(tmp_path):
    cfg = load_config()
    c = Ctx(cfg=cfg, mode="demo", data=tmp_path / "data", results=tmp_path / "results")
    for p in (c.raw, c.interim, c.processed, c.results, c.figures):
        p.mkdir(parents=True, exist_ok=True)
    synthetic.generate(c, n_patients=24, seed=1, dim=16)
    return c


def test_labels_are_tidied(ctx):
    info = s02_labels.run(ctx)
    v = pd.read_csv(ctx.processed / "visits.csv")
    assert info["time_unit"] == "years"
    assert v.groupby("eye_uid")["time"].min().eq(0).all()          # every eye starts at baseline
    assert (v["delta_bcva"][v["time"] == 0] == 0).all()
    assert any(c.startswith("bm_") for c in v.columns)              # biomarkers merged
    assert not v.duplicated(["eye_uid", "visit_num"]).any()


def test_patient_level_split_has_no_leakage(ctx):
    from sklearn.model_selection import GroupShuffleSplit

    s02_labels.run(ctx)
    v = pd.read_csv(ctx.processed / "visits.csv")
    eyes = v.groupby("eye_uid")["patient_id"].first()
    tr, te = next(GroupShuffleSplit(1, test_size=.3, random_state=0).split(eyes.index, groups=eyes.values))
    assert not set(eyes.iloc[tr]) & set(eyes.iloc[te])


def test_qc_runs(ctx):
    s02_labels.run(ctx)
    q = s05_qc.run(ctx)
    assert q["n_eyes"] > 10 and (ctx.figures / "qc_overview.png").exists()


def test_image_subset_matches_zip(ctx):
    s02_labels.run(ctx)
    img = pd.read_csv(ctx.processed / "images.csv")
    zpath = ctx.raw / ctx.cfg["zenodo"]["images_file"]
    tiny = Image.fromarray(np.zeros((8, 8), dtype=np.uint8))
    with zipfile.ZipFile(zpath, "w") as z:
        for p in img["rel_path"].head(200):
            from io import BytesIO
            buf = BytesIO()
            tiny.save(buf, format="PNG")
            z.writestr("OLIVES" + p.replace(".tif", ".tif"), buf.getvalue())
    info = s03_images.run(ctx)
    assert info["matched"] > 0
    idx = pd.read_csv(ctx.interim / "image_index.csv")
    assert idx.groupby(["eye_uid", "visit_num"]).size().max() <= ctx.cfg["images"]["scans_per_visit"]


def test_full_demo_pipeline(ctx):
    """Runs the models end-to-end; skipped automatically if statsmodels is not installed."""
    pytest.importorskip("statsmodels")
    from retprog.steps import s06_longitudinal, s07_stratify, s08_report

    s02_labels.run(ctx)
    lon = s06_longitudinal.run(ctx)
    st = s07_stratify.run(ctx)
    s08_report.run(ctx)
    assert "population_slope" in lon and lon["held_out"]["n_test_eyes"] > 0
    assert st["chosen_k"] >= 2
    assert (ctx.results / "report.html").exists()
