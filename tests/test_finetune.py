"""DINOv3 fine-tuning plumbing that needs no PyTorch: labels, patient folds, metrics, settings, downstream."""
import shutil

import numpy as np
import pandas as pd
import pytest

from retprog import finetune as ft
from retprog import synthetic
from retprog.steps import s02_labels, s04_embeddings
from retprog.utils import Ctx, load_config


@pytest.fixture()
def ctx(tmp_path):
    cfg = load_config()
    c = Ctx(cfg=cfg, mode="demo", data=tmp_path / "data", results=tmp_path / "results")
    for p in (c.raw, c.interim, c.processed, c.results, c.figures):
        p.mkdir(parents=True, exist_ok=True)
    synthetic.generate(c, n_patients=24, seed=1, dim=16)
    return c


def test_biomarker_table_matches_pipeline_ids(ctx):
    s02_labels.run(ctx)
    bio, names = ft.load_biomarker_table(ctx)
    assert names and set(names) <= set(bio.columns)
    visits = pd.read_csv(ctx.processed / "visits.csv")
    assert set(bio["eye_uid"]) <= set(visits["eye_uid"].astype(str))   # same eye ids as the pipeline
    assert bio[names].isin([0.0, 1.0]).all().all() or bio[names].isna().any().any()


def test_folds_are_by_patient_and_mix_trials():
    pats = pd.DataFrame({"patient_id": [str(i) for i in range(40)] * 2,
                         "trial": (["PRIME"] * 20 + ["TREX_DME"] * 20) * 2})
    folds = ft.assign_folds(pats, k=5, seed=0)
    assert set(folds) == set(pats["patient_id"])                       # every patient exactly one fold
    counts = pd.Series(folds).value_counts()
    assert counts.min() >= 7 and counts.max() <= 9                     # balanced
    per_fold = pats.drop_duplicates("patient_id").assign(f=lambda d: d["patient_id"].map(folds))
    assert (per_fold.groupby("f")["trial"].nunique() == 2).all()      # both trials in every fold


def test_inner_split_is_disjoint():
    tr, va = ft.inner_split([str(i) for i in range(20)] * 3, 0.15, seed=1)
    assert not tr & va and len(va) == 3 and len(tr) == 17


def test_label_metrics_handles_missing_and_single_class():
    Y = np.array([[0, 1, np.nan], [1, 1, 0], [0, 1, 1], [1, 1, np.nan]], float)
    P = np.array([[.1, .5, .2], [.9, .5, .1], [.2, .5, .8], [.8, .5, .3]])
    m = ft.label_metrics(Y, P, ["a", "b", "c"]).set_index("biomarker")
    assert m.loc["a", "auroc"] == 1.0
    assert np.isnan(m.loc["b", "auroc"])                               # only one class present
    assert m.loc["c", "n"] == 2 and m.loc["c", "auroc"] == 1.0


def test_settings_from_config_and_quick():
    cfg = load_config()
    s = ft.FTSettings.from_config(cfg, strategy="last_blocks", quick=True)
    assert s.strategy == "last_blocks" and s.folds == 2 and s.epochs == 1
    assert ft.run_name(s).endswith("_last_blocks_quick")
    with pytest.raises(SystemExit):
        ft.FTSettings.from_config(cfg, strategy="nonsense")


def test_dinov3_names_and_features_file():
    assert s04_embeddings.dinov3_repo("dinov3_vitb16") == "facebook/dinov3-vitb16-pretrain-lvd1689m"
    assert s04_embeddings.dinov3_repo("dinov3:/models/my_ft") == "/models/my_ft"
    assert s04_embeddings.dinov3_repo("resnet50") is None
    assert s04_embeddings.features_file({}) == "visit_embeddings.npz"
    assert s04_embeddings.features_file({"features_file": "x.npz"}) == "x.npz"


def test_downstream_with_another_features_file_and_compare(ctx):
    """The analysis runs on an alternative embeddings file in its own folder and lands in the comparison."""
    s02_labels.run(ctx)
    shutil.copy(ctx.processed / "visit_embeddings.npz", ctx.processed / "visit_embeddings_test.npz")
    out = ctx.results / "dinov3" / "test_frozen"
    summary = ft.run_downstream(ctx, "visit_embeddings_test.npz", out, "test features")
    assert (out / "report.html").exists() and (out / "longitudinal.json").exists()
    assert summary["features"] == "test features" and summary["k"] >= 2
    table = ft.compare(ctx)
    assert "test_frozen" in set(table["run"])
    assert (ctx.results / "dinov3" / "comparison.csv").exists()


def test_rebase_image_paths_from_another_machine(ctx):
    target = ctx.interim / "images" / "TREX DME" / "a.tif"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"x")
    files = pd.Series(["/Users/someone/else/project/data/interim/images/TREX DME/a.tif",   # moved: re-rooted
                       "/Users/someone/else/project/data/interim/images/missing.tif",     # not here: unchanged
                       str(target)])                                                       # already fine
    out = ft.rebase_image_paths(ctx, files)
    assert out[0] == str(target) and out[1] == files[1] and out[2] == str(target)


def test_run_name_marks_probability_features():
    cfg = load_config()
    s = ft.FTSettings.from_config(cfg, model="dinov3_vits16", strategy="linear_probe", feature_kind="probs")
    assert ft.run_name(s) == "dinov3_vits16_linear_probe_probs"
    assert s04_embeddings.DINOV3_TIMM[s04_embeddings.dinov3_repo("dinov3_vitb16")] == "vit_base_patch16_dinov3.lvd1689m"


def test_demo_mode_keeps_dinov3_outputs_in_demo_folders(ctx):
    assert ft.dinov3_root(ctx) == ctx.results / "dinov3"
    assert ft.cache_dir(ctx) == ctx.interim
    assert ft.features_path(ctx, "x.npz") == "x.npz"
