#!/usr/bin/env python3
"""Is the image signal about the eye, or about the trial? Stricter tests for every feature set.

The pipeline's M0 adjusts for trial (intercept) but not for a trial-specific SLOPE, while image features
predict the trial almost perfectly (trial probe ~0.94). So "M1 beats M0" could just mean "TREX-DME and
PRIME improve at different rates". This script re-tests each feature set four ways:

  A  original      M0: time + baseline + trial            vs M1: M0 + PC1-5 + time x PC1-5
  B  +trial x time both models also get trial x time (a separate average slope per trial)
  C  B + centred   as B, image features centred within each trial before PCA (no trial identity left)
  D  TREX-DME only within the larger trial (56 eyes, 47 patients), PCA fitted within it

and gives the held-out-patient MAE with trial x time in both models (same patient split as the pipeline).
Same mixed-model code (statsmodels, eye random intercept + slope, ML fits for LR tests) as step 6.

  python dinov3/robustness.py          -> dinov3/results/robustness.csv, dinov3/figures/robustness.png
"""
from __future__ import annotations

import copy
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.model_selection import GroupShuffleSplit  # noqa: E402

from retprog.features import baseline_matrix, fit_pcs, load_visits  # noqa: E402
from retprog.steps.s06_longitudinal import fit_lmm, predict_fixed  # noqa: E402
from retprog.utils import Ctx, load_config, log, make_ctx  # noqa: E402

HERE = ROOT / "dinov3"


def feature_sets(ctx: Ctx) -> list[tuple[str, str, str | None]]:
    """(run id, label, features file or None for the expert clinical labels)."""
    out = [("clinical_labels", "Expert biomarker labels + CST (clinical, not images)", None),
           ("resnet50", "ResNet-50 (ImageNet) embeddings", str(ctx.processed / "visit_embeddings.npz"))]
    for f in sorted((HERE / "features").glob("visit_embeddings_*.npz")):
        rid = f.stem.replace("visit_embeddings_", "")
        if rid.endswith("_quick"):
            continue
        out.append((rid, rid, str(f)))
    return out


def formula(pcs, with_feat: bool, trial_time: bool, multi: bool) -> str:
    rhs = ["time", "baseline_c"]
    if multi:
        rhs += ["C(trial)"] + (["C(trial):time"] if trial_time else [])
    if with_feat:
        rhs += pcs + [f"time:{p}" for p in pcs]
    return "delta_bcva ~ " + " + ".join(rhs)


def lr_test(fu: pd.DataFrame, X: pd.DataFrame, n_pcs: int, trial_time: bool, centre: bool) -> dict:
    eyes = fu["eye_uid"].unique()
    X = X.loc[X.index.intersection(eyes)]
    if centre:
        tr = fu.groupby("eye_uid")["trial"].first().loc[X.index]
        X = X - X.groupby(tr.values).transform("mean").values
    pcs_df, _ = fit_pcs(X, n_pcs)
    pcs = list(pcs_df.columns)
    d = fu.merge(pcs_df, left_on="eye_uid", right_index=True)
    multi = d["trial"].nunique() > 1
    m0, s0, _ = fit_lmm(d, formula(pcs, False, trial_time, multi), reml=False)
    m1, s1, _ = fit_lmm(d, formula(pcs, True, trial_time, multi), reml=False)
    if s0 != s1:
        m0, s0, _ = fit_lmm(d, formula(pcs, False, trial_time, multi), reml=False, structures=("random intercept",))
        m1, s1, _ = fit_lmm(d, formula(pcs, True, trial_time, multi), reml=False, structures=("random intercept",))
    lr = 2 * (m1.llf - m0.llf)
    k = len(m1.fe_params) - len(m0.fe_params)
    return {"lr": float(lr), "df": int(k), "p": float(stats.chi2.sf(max(lr, 0), k)), "aic_gain": float(m0.aic - m1.aic),
            "n_eyes": int(d["eye_uid"].nunique())}


def held_out(ctx: Ctx, v: pd.DataFrame, fu: pd.DataFrame, X: pd.DataFrame, n_pcs: int) -> dict:
    acfg, seed = ctx.cfg["analysis"], int(ctx.cfg["seed"])
    eyes = v.groupby("eye_uid")["patient_id"].first()
    gss = GroupShuffleSplit(n_splits=1, test_size=float(acfg["test_fraction"]), random_state=seed)
    tr_idx, te_idx = next(gss.split(eyes.index, groups=eyes.values))  # identical split to step 6
    tr_eyes, te_eyes = eyes.index[tr_idx], eyes.index[te_idx]
    pcs_tr, _ = fit_pcs(X, n_pcs, fit_index=tr_eyes)
    pcs = list(pcs_tr.columns)
    dd = fu.merge(pcs_tr, left_on="eye_uid", right_index=True)
    train, test = dd[dd["eye_uid"].isin(tr_eyes)], dd[dd["eye_uid"].isin(te_eyes)]
    y = test["delta_bcva"].to_numpy()
    out = {"no change": float(np.mean(np.abs(y)))}
    for name, feat in (("M0", False), ("M1", True)):
        r, _, _ = fit_lmm(train, formula(pcs, feat, True, True), reml=True)
        out[name] = float(np.mean(np.abs(y - predict_fixed(r, test))))
    return out


def main() -> None:
    base = make_ctx(load_config(), "full")
    n_pcs = int(base.cfg["analysis"]["n_pcs"])
    rows = []
    for rid, label, fpath in feature_sets(base):
        cfg = copy.deepcopy(base.cfg)
        if fpath:
            cfg["embeddings"]["features_file"] = fpath
        ctx = Ctx(cfg=cfg, mode="full" if fpath else "labels", data=base.data, results=base.results)
        v = load_visits(ctx)
        X, src = baseline_matrix(ctx, v)
        v = v[v["eye_uid"].isin(X.index)].copy()
        v["baseline_c"] = v["baseline_bcva"] - v.groupby("eye_uid")["baseline_bcva"].first().mean()
        fu = v[v["time"] > 0].copy()
        log.info("── %s: %s", rid, src)
        r = {"run": rid, "label": label, "features": src}
        tests = {"A_original": dict(trial_time=False, centre=False), "B_trial_x_time": dict(trial_time=True, centre=False),
                 "C_trial_centred": dict(trial_time=True, centre=True)}
        for name, kw in tests.items():
            t = lr_test(fu, X, n_pcs, **kw)
            r[f"{name}_p"], r[f"{name}_lr"], r[f"{name}_df"] = t["p"], t["lr"], t["df"]
        trex = fu[fu["trial"] == "TREX_DME"]
        t = lr_test(trex, X, n_pcs, trial_time=False, centre=False)
        r["D_trex_only_p"], r["D_trex_only_lr"], r["D_trex_only_eyes"] = t["p"], t["lr"], t["n_eyes"]
        ho = held_out(ctx, v, fu, X, n_pcs)
        r["MAE_no_change"], r["MAE_M0_trialxtime"], r["MAE_M1_trialxtime"] = ho["no change"], ho["M0"], ho["M1"]
        log.info("   p: A %.2g | B %.2g | C %.2g | D %.2g | held-out MAE M0 %.2f → M1 %.2f", r["A_original_p"],
                 r["B_trial_x_time_p"], r["C_trial_centred_p"], r["D_trex_only_p"], ho["M0"], ho["M1"])
        rows.append(r)
    t = pd.DataFrame(rows)
    (HERE / "results").mkdir(parents=True, exist_ok=True)
    t.to_csv(HERE / "results" / "robustness.csv", index=False)
    print(t[["run", "A_original_p", "B_trial_x_time_p", "C_trial_centred_p", "D_trex_only_p",
             "MAE_M0_trialxtime", "MAE_M1_trialxtime"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
