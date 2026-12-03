"""Step 6 – longitudinal models of visual acuity (BCVA) change.

Model (linear mixed-effects, statsmodels MixedLM)
    ΔBCVA_ij = β0 + β1·time_ij + β2·baselineBCVA_i + [trial] + Σ γk·PCk_i + Σ δk·(time × PCk_i)
               + b0_i + b1_i·time_ij + ε_ij
  i = eye, j = follow-up visit; (b0_i, b1_i) = eye-specific random intercept and slope.
  δk answers the key question: do baseline image features modify the rate of change?

We compare
  M0  time + baseline BCVA (+ trial)           – clinical baseline model
  M1  M0 + baseline feature PCs (+ time × PC)  – does imaging add information?
on the full data (likelihood-ratio test, AIC) and on HELD-OUT PATIENTS (MAE of ΔBCVA).
Optional: a Bayesian hierarchical version with PyMC (--bayes).
"""
from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GroupShuffleSplit

from .. import interactive as ix
from ..features import baseline_matrix, fit_pcs, load_visits
from ..utils import Ctx, log, pytensor_without_c, read_json, require, write_json


def interactive_longitudinal(ctx: Ctx, v, show, final, slopes, test, y, p1, unit: str, mae: float) -> None:
    """Hover any trajectory or point to see which eye/patient it is; legend entries toggle traces."""
    if not ix.HAVE_PLOTLY:
        return
    go = ix.go
    per = unit[:-1]
    fig = ix.make_subplots(rows=1, cols=3, horizontal_spacing=.07, subplot_titles=(
        f"ΔBCVA trajectories ({len(show)} eyes)", "Eye-specific rates of change", f"Held-out patients (MAE {mae:.1f})"))
    for i, e in enumerate(show):
        s = v[v["eye_uid"] == e]
        info = f"eye {e}<br>patient {s['patient_id'].iloc[0]} · {s['trial'].iloc[0]}"
        fig.add_trace(go.Scatter(x=s["time"], y=s["delta_bcva"], mode="lines+markers", line=dict(color="#adb5bd", width=1),
                                 marker=dict(size=4), opacity=.7, legendgroup="eyes", name="individual eyes",
                                 showlegend=i == 0, hovertemplate=f"{info}<br>t=%{{x:.2f}} {unit}<br>"
                                 "ΔBCVA %{y:.1f}<extra></extra>"), 1, 1)
    tt = np.linspace(0, v["time"].max(), 50)
    fig.add_trace(go.Scatter(x=tt, y=final.fe_params.get("Intercept", 0) + final.fe_params["time"] * tt, mode="lines",
                             line=dict(color="#e8590c", width=4), name="population mean (M1)",
                             hovertemplate=f"population mean<br>t=%{{x:.2f}} {unit}<br>ΔBCVA %{{y:.1f}}<extra></extra>"), 1, 1)
    fig.add_hline(y=0, line_width=1, line_color="black", row=1, col=1)

    fig.add_trace(go.Histogram(x=slopes["slope"], nbinsx=25, marker_color="#1c7ed6", showlegend=False,
                               hovertemplate=f"%{{x}} letters/{per}: %{{y}} eyes<extra></extra>"), 1, 2)
    fig.add_vline(x=0, line_width=1, line_color="black", row=1, col=2)

    hover = (test["eye_uid"].astype(str) + "<br>patient " + test["patient_id"].astype(str)
             + "<br>t=" + test["time"].round(2).astype(str) + f" {unit}").values
    fig.add_trace(go.Scatter(x=y, y=p1, mode="markers", marker=dict(color="#2b8a3e", size=7, opacity=.6),
                             name="held-out visits", text=hover,
                             hovertemplate="eye %{text}<br>observed %{x:.1f}<br>predicted %{y:.1f}<extra></extra>"), 1, 3)
    lim = [float(min(y.min(), p1.min())), float(max(y.max(), p1.max()))]
    fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(color="black", width=1, dash="dot"),
                             name="perfect prediction", hoverinfo="skip"), 1, 3)
    for col, (xt, yt) in enumerate([(f"time ({unit})", "ΔBCVA (letters)"), (f"letters per {per}", "eyes"),
                                    ("observed ΔBCVA", "predicted ΔBCVA (fixed effects)")], start=1):
        fig.update_xaxes(title_text=xt, row=1, col=col)
        fig.update_yaxes(title_text=yt, row=1, col=col)
    ix.save(ix.style(fig, 460), ctx.figures / "longitudinal.html")


def build_formula(pcs: list[str], multi_trial: bool, with_features: bool) -> str:
    rhs = ["time", "baseline_c"] + (["C(trial)"] if multi_trial else [])
    if with_features:
        rhs += pcs + [f"time:{p}" for p in pcs]
    return "delta_bcva ~ " + " + ".join(rhs)


STRUCTURES = {"random intercept + slope": "~time", "random intercept": None}
OPTIMIZERS = (["lbfgs"], ["bfgs"], ["powell"], ["nm"])


def fit_lmm(df: pd.DataFrame, formula: str, reml: bool = True, structures: tuple[str, ...] = tuple(STRUCTURES)):
    """Fit a MixedLM with eye-level random effects, keeping the first fit that converges cleanly.

    Tries each optimizer for the richest structure first, then a simpler one (random intercept only):
    a random-slope variance at the boundary is the usual reason statsmodels does not converge.
    A fit counts as clean when statsmodels reports convergence and raises no ConvergenceWarning.
    If nothing converges, the first successful fit is returned and the notes say so.
    Returns (result, structure, notes).
    """
    from statsmodels.tools.sm_exceptions import ConvergenceWarning

    smf = require("statsmodels.formula.api", "requirements.txt")
    first, tried = None, []
    for structure in structures:
        for method in OPTIMIZERS:
            label = f"{structure} / {method[0]}"
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    res = smf.mixedlm(formula, df, groups=df["eye_uid"], re_formula=STRUCTURES[structure]).fit(
                        reml=reml, method=method)
                except Exception as exc:  # singular fits happen with few visits per eye
                    tried.append(f"{label}: failed ({str(exc).splitlines()[0]})")
                    continue
            problems = sorted({str(w.message).splitlines()[0] for w in caught if issubclass(w.category, ConvergenceWarning)})
            if res.converged and not problems:
                notes = [f"not converged: {t}" for t in tried] + ([f"converged with {label}"] if tried else [])
                return res, structure, notes
            tried.append(f"{label}" + (f" ({problems[0]})" if problems else ""))
            first = first or (res, structure)
    if first is None:
        raise RuntimeError("MixedLM could not be fitted: " + "; ".join(tried))
    return first[0], first[1], [f"WARNING: no clean convergence; reporting {first[1]} / lbfgs"] + \
        [f"not converged: {t}" for t in tried]


def predict_fixed(res, newdf: pd.DataFrame) -> np.ndarray:
    """Population-level (fixed-effects) predictions for new eyes."""
    try:
        return np.asarray(res.predict(exog=newdf))
    except Exception:
        import patsy
        di = res.model.data.design_info
        X = patsy.build_design_matrices([di], newdf, return_type="dataframe")[0]
        return X.values @ res.fe_params[X.columns].values


def per_eye_slopes(res, pcs: pd.DataFrame, data: pd.DataFrame) -> pd.DataFrame:
    fe = res.fe_params
    rows = []
    meta = data.groupby("eye_uid").agg(patient_id=("patient_id", "first"), trial=("trial", "first"),
                                       n_followups=("time", "size"))
    for eye, re in res.random_effects.items():
        base = fe.get("time", 0.0) + sum(fe.get(f"time:{p}", 0.0) * pcs.loc[eye, p] for p in pcs.columns if eye in pcs.index)
        rows.append({"eye_uid": eye, "slope": float(base + re.get("time", 0.0)), "random_slope": float(re.get("time", 0.0))})
    return pd.DataFrame(rows).merge(meta, left_on="eye_uid", right_index=True, how="left")


def fe_table(res) -> list[dict]:
    ci = res.conf_int()
    out = []
    for name, est in res.fe_params.items():
        out.append({"term": name, "estimate": float(est), "se": float(res.bse_fe[name]),
                    "ci_low": float(ci.loc[name, 0]), "ci_high": float(ci.loc[name, 1]),
                    "p": float(res.pvalues[name])})
    return out


def bayesian(df: pd.DataFrame, pcs: list[str], seed: int, ctx: Ctx) -> dict:
    pytensor_without_c()
    pm = require("pymc", "requirements-bayes.txt")
    az = require("arviz", "requirements-bayes.txt")
    eyes = pd.Categorical(df["eye_uid"])
    idx, n_eye = eyes.codes, len(eyes.categories)
    X = df[pcs + ["baseline_c"]].values
    with pm.Model():
        mu_a = pm.Normal("mu_intercept", 0, 10)
        sd_a = pm.HalfNormal("sd_intercept", 10)
        mu_b = pm.Normal("mu_slope", 0, 10)
        sd_b = pm.HalfNormal("sd_slope", 10)
        za = pm.Normal("za", 0, 1, shape=n_eye)
        zb = pm.Normal("zb", 0, 1, shape=n_eye)
        beta = pm.Normal("beta", 0, 5, shape=X.shape[1])
        sigma = pm.HalfNormal("sigma", 10)
        mu = mu_a + sd_a * za[idx] + (mu_b + sd_b * zb[idx]) * df["time"].values + pm.math.dot(X, beta)
        pm.Normal("y", mu, sigma, observed=df["delta_bcva"].values)
        import importlib.util  # nutpie: fast NUTS that needs no C++ compiler (PyMC's default needs one)
        sampler = "nutpie" if importlib.util.find_spec("nutpie") else "pymc"
        idata = pm.sample(1000, tune=1000, chains=2, target_accept=0.9, random_seed=seed, progressbar=True,
                          nuts_sampler=sampler)
    summ = az.summary(idata, var_names=["mu_slope", "sd_slope", "beta", "sigma"])
    summ.to_csv(ctx.results / "bayes_summary.csv")
    return {"mu_slope_mean": float(summ.loc["mu_slope", "mean"]),
            "mu_slope_hdi": [float(summ.loc["mu_slope", "hdi_3%"]), float(summ.loc["mu_slope", "hdi_97%"])],
            "sd_slope_mean": float(summ.loc["sd_slope", "mean"]), "max_rhat": float(summ["r_hat"].max())}


def run(ctx: Ctx, bayes: bool = False) -> dict:
    acfg, seed = ctx.cfg["analysis"], int(ctx.cfg["seed"])
    unit = read_json(ctx.results / "labels_report.json").get("time_unit", "visits")
    v = load_visits(ctx)
    X, src = baseline_matrix(ctx, v)
    v = v[v["eye_uid"].isin(X.index)].copy()
    v["baseline_c"] = v["baseline_bcva"] - v.groupby("eye_uid")["baseline_bcva"].first().mean()
    fu = v[v["time"] > 0].copy()  # follow-up visits: ΔBCVA is defined relative to baseline
    if fu["eye_uid"].nunique() < 8:
        raise SystemExit("Too few eyes with follow-up visits for a longitudinal model.")
    multi = fu["trial"].nunique() > 1
    out: dict = {"feature_source": src, "time_unit": unit, "n_eyes": int(fu["eye_uid"].nunique()),
                 "n_followup_visits": int(len(fu)), "outcome": "ΔBCVA from baseline (ETDRS letters)"}

    # ---------- full-data models -------------------------------------------------------------
    pcs_all, pca = fit_pcs(X, int(acfg["n_pcs"]))
    pcs = list(pcs_all.columns)
    d = fu.merge(pcs_all, left_on="eye_uid", right_index=True)
    m0, s0, n0 = fit_lmm(d, build_formula(pcs, multi, False), reml=False)
    m1, s1, n1 = fit_lmm(d, build_formula(pcs, multi, True), reml=False)
    if s0 != s1:  # the LR test needs the same random-effects structure in both models
        simple = ("random intercept",)
        m0, s0, n0 = fit_lmm(d, build_formula(pcs, multi, False), reml=False, structures=simple)
        m1, s1, n1 = fit_lmm(d, build_formula(pcs, multi, True), reml=False, structures=simple)
    lr = 2 * (m1.llf - m0.llf)
    df_diff = len(m1.fe_params) - len(m0.fe_params)
    out["model_comparison"] = {"M0_aic": float(m0.aic), "M1_aic": float(m1.aic), "lr_stat": float(lr),
                               "df": int(df_diff), "lr_p": float(stats.chi2.sf(max(lr, 0), df_diff)),
                               "random_effects": {"M0": s0, "M1": s1}}
    final, sf, nf = fit_lmm(d, build_formula(pcs, multi, True), reml=True)
    out["final_model"] = {"structure": sf, "fixed_effects": fe_table(final), "notes": sorted(set(n0 + n1 + nf)),
                          "pca_variance_explained": float(pca.explained_variance_ratio_.sum())}
    try:
        out["final_model"]["random_slope_sd"] = float(np.sqrt(final.cov_re.loc["time", "time"]))
    except Exception:
        pass
    slopes = per_eye_slopes(final, pcs_all, d)
    slopes.to_csv(ctx.results / "per_eye_slopes.csv", index=False)
    t = next(r for r in out["final_model"]["fixed_effects"] if r["term"] == "time")
    out["population_slope"] = {k: t[k] for k in ("estimate", "ci_low", "ci_high", "p")}

    # ---------- held-out patients -----------------------------------------------------------
    eyes = v.groupby("eye_uid")["patient_id"].first()
    gss = GroupShuffleSplit(n_splits=1, test_size=float(acfg["test_fraction"]), random_state=seed)
    tr_idx, te_idx = next(gss.split(eyes.index, groups=eyes.values))
    tr_eyes, te_eyes = eyes.index[tr_idx], eyes.index[te_idx]
    pcs_tr, _ = fit_pcs(X, int(acfg["n_pcs"]), fit_index=tr_eyes)  # PCA fitted on training eyes only
    dd = fu.merge(pcs_tr, left_on="eye_uid", right_index=True)
    train, test = dd[dd["eye_uid"].isin(tr_eyes)], dd[dd["eye_uid"].isin(te_eyes)]
    test = test[test["trial"].isin(train["trial"].unique())]
    ev = {"n_train_eyes": int(train["eye_uid"].nunique()), "n_test_eyes": int(test["eye_uid"].nunique()),
          "n_test_patients": int(test["patient_id"].nunique())}
    preds = {"no change": np.zeros(len(test))}
    for name, feat in (("M0 clinical", False), ("M1 clinical + features", True)):
        r, _, _ = fit_lmm(train, build_formula(pcs, multi, feat), reml=True)
        preds[name] = predict_fixed(r, test)
    y = test["delta_bcva"].values
    ev["mae"] = {k: float(np.mean(np.abs(y - p))) for k, p in preds.items()}
    ev["rmse"] = {k: float(np.sqrt(np.mean((y - p) ** 2))) for k, p in preds.items()}
    out["held_out"] = ev

    # ---------- figures ----------------------------------------------------------------------
    rng = np.random.default_rng(seed)
    show = rng.choice(v["eye_uid"].unique(), size=min(60, v["eye_uid"].nunique()), replace=False)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for e in show:
        s = v[v["eye_uid"] == e]
        ax[0].plot(s["time"], s["delta_bcva"], color="#adb5bd", lw=.8, alpha=.7)
    tt = np.linspace(0, v["time"].max(), 50)
    ax[0].plot(tt, final.fe_params.get("Intercept", 0) + final.fe_params["time"] * tt, color="#e8590c", lw=3,
               label="population mean (M1)")
    ax[0].axhline(0, color="k", lw=.6)
    ax[0].set(title="ΔBCVA trajectories (60 eyes)", xlabel=f"time ({unit})", ylabel="ΔBCVA (letters)")
    ax[0].legend(frameon=False)
    ax[1].hist(slopes["slope"], bins=25, color="#1c7ed6", edgecolor="white")
    ax[1].axvline(0, color="k", lw=.6)
    ax[1].set(title="Eye-specific rates of change", xlabel=f"letters per {unit[:-1]}", ylabel="eyes")
    p1 = preds["M1 clinical + features"]
    ax[2].scatter(y, p1, s=12, alpha=.6, color="#2b8a3e")
    lim = [min(y.min(), p1.min()), max(y.max(), p1.max())]
    ax[2].plot(lim, lim, color="k", lw=.6)
    ax[2].set(title=f"Held-out patients (MAE {ev['mae']['M1 clinical + features']:.1f})",
              xlabel="observed ΔBCVA", ylabel="predicted ΔBCVA (fixed effects)")
    fig.tight_layout()
    fig.savefig(ctx.figures / "longitudinal.png", dpi=150)
    plt.close(fig)
    interactive_longitudinal(ctx, v, show, final, slopes, test, y, p1, unit, ev["mae"]["M1 clinical + features"])

    if bayes:
        log.info("Fitting Bayesian hierarchical model with PyMC (a few minutes)…")
        out["bayesian"] = bayesian(d, pcs, seed, ctx)

    write_json(out, ctx.results / "longitudinal.json")
    log.info("Population ΔBCVA slope: %.2f letters/%s (95%% CI %.2f to %.2f)", t["estimate"], unit[:-1],
             t["ci_low"], t["ci_high"])
    log.info("Held-out MAE – no change %.2f | M0 %.2f | M1 %.2f", ev["mae"]["no change"], ev["mae"]["M0 clinical"],
             ev["mae"]["M1 clinical + features"])
    return out
