"""Step 7 – data-driven patient stratification from BASELINE features.

1. Cluster eyes on baseline feature PCs (k-means; Gaussian mixture BIC as a check).
2. Choose k by silhouette, report bootstrap stability (adjusted Rand index).
3. Validate clinically: do strata differ in their LATER rate of BCVA change?
   (Kruskal–Wallis on eye-specific slopes + a mixed model with stratum × time.)
Outcomes are never used to build the strata, so the validation is not circular.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture

from .. import interactive as ix
from ..features import baseline_matrix, fit_pcs, load_visits
from ..utils import Ctx, log, read_json, write_json
from .s06_longitudinal import fit_lmm

PALETTE = ["#e8590c", "#1c7ed6", "#2b8a3e", "#ae3ec9", "#f59f00", "#495057"]


def _rgba(hex_color: str, a: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def interactive_strata(ctx: Ctx, pcs: pd.DataFrame, labels, best: int, tab: pd.DataFrame, vv: pd.DataFrame,
                       width: float, unit: str) -> None:
    """Strata share a legend group: clicking 'stratum s' hides it in the scatter and the ΔBCVA panel."""
    if not ix.HAVE_PLOTLY:
        return
    go = ix.go
    Z = pcs.values
    meta = vv.groupby("eye_uid").agg(patient_id=("patient_id", "first"), trial=("trial", "first"))
    fig = ix.make_subplots(rows=1, cols=3, horizontal_spacing=.07, subplot_titles=(
        f"Baseline strata (k={best})", "Choosing k", "Later ΔBCVA by baseline stratum"))
    for s in range(best):
        m = labels == s
        col = PALETTE[s % len(PALETTE)]
        eyes = pcs.index[m]
        info = [f"eye {e}<br>patient {meta.loc[e, 'patient_id']} · {meta.loc[e, 'trial']}" if e in meta.index
                else f"eye {e}" for e in eyes]
        fig.add_trace(go.Scatter(x=Z[m, 0], y=Z[m, 1] if Z.shape[1] > 1 else np.zeros(m.sum()), mode="markers",
                                 marker=dict(color=col, size=8, opacity=.8, line=dict(width=.5, color="white")),
                                 name=f"stratum {s} (n={m.sum()})", legendgroup=f"s{s}", text=info,
                                 hovertemplate="%{text}<br>PC1 %{x:.2f} · PC2 %{y:.2f}<extra>stratum " + str(s) + "</extra>"),
                      1, 1)
        g = vv[vv["stratum"] == s].assign(tb=lambda x: np.round(x["time"] / width) * width).groupby("tb")["delta_bcva"]
        mu, se, nn = g.mean(), g.sem(), g.size()
        keep = nn >= 3
        t, lo, hi = mu.index[keep], (mu - 1.96 * se)[keep], (mu + 1.96 * se)[keep]
        fig.add_trace(go.Scatter(x=np.r_[t, t[::-1]], y=np.r_[hi, lo[::-1]], fill="toself", fillcolor=_rgba(col, .15),
                                 line=dict(width=0), legendgroup=f"s{s}", showlegend=False, hoverinfo="skip"), 1, 3)
        fig.add_trace(go.Scatter(x=t, y=mu[keep], mode="lines+markers", line=dict(color=col, width=3),
                                 legendgroup=f"s{s}", showlegend=False, customdata=np.c_[lo, hi, nn[keep]],
                                 hovertemplate=f"stratum {s}<br>t≈%{{x}} {unit}<br>mean ΔBCVA %{{y:.1f}} "
                                 "(95% CI %{customdata[0]:.1f} to %{customdata[1]:.1f})<br>n=%{customdata[2]}<extra></extra>"),
                      1, 3)
    for key, name, col, sym in (("silhouette", "silhouette", "#e8590c", "circle"),
                                ("ari_stability", "bootstrap ARI", "#1c7ed6", "square")):
        fig.add_trace(go.Scatter(x=tab["k"], y=tab[key], mode="lines+markers", name=name,
                                 line=dict(color=col), marker=dict(symbol=sym, size=8),
                                 customdata=tab[["smallest_cluster", "gmm_bic"]].values,
                                 hovertemplate=f"k=%{{x}}<br>{name} %{{y:.2f}}<br>smallest cluster %{{customdata[0]}}"
                                 "<br>GMM BIC %{customdata[1]:.0f}<extra></extra>"), 1, 2)
    fig.add_vline(x=best, line_dash="dash", line_width=1, line_color="black", row=1, col=2)
    fig.add_hline(y=0, line_width=1, line_color="black", row=1, col=3)
    fig.update_yaxes(range=[0, 1.05], row=1, col=2)
    for c, (xt, yt) in enumerate([("PC1", "PC2"), ("k", "score"), (f"time ({unit})", "mean ΔBCVA ± 95% CI")], start=1):
        fig.update_xaxes(title_text=xt, row=1, col=c)
        fig.update_yaxes(title_text=yt, row=1, col=c)
    ix.save(ix.style(fig, 460), ctx.figures / "stratification.html")


def stability(Z: np.ndarray, k: int, n_boot: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    ref = KMeans(k, n_init=20, random_state=seed).fit(Z)
    scores = []
    for b in range(n_boot):
        idx = rng.choice(len(Z), size=len(Z), replace=True)
        km = KMeans(k, n_init=10, random_state=seed + b + 1).fit(Z[idx])
        scores.append(adjusted_rand_score(ref.labels_, km.predict(Z)))
    return float(np.mean(scores))


def run(ctx: Ctx) -> dict:
    acfg, seed = ctx.cfg["analysis"], int(ctx.cfg["seed"])
    unit = read_json(ctx.results / "labels_report.json").get("time_unit", "visits")
    v = load_visits(ctx)
    X, src = baseline_matrix(ctx, v)
    pcs, _ = fit_pcs(X, int(acfg["n_pcs"]))
    Z = pcs.values
    ks = [k for k in acfg["k_range"] if 2 <= k < len(Z)]
    rows = []
    for k in ks:
        km = KMeans(k, n_init=20, random_state=seed).fit(Z)
        gm = GaussianMixture(k, random_state=seed, n_init=3).fit(Z)
        rows.append({"k": k, "silhouette": float(silhouette_score(Z, km.labels_)), "gmm_bic": float(gm.bic(Z)),
                     "ari_stability": stability(Z, k, int(acfg["bootstrap"]), seed),
                     "smallest_cluster": int(np.bincount(km.labels_).min())})
    tab = pd.DataFrame(rows)
    # rule: clusters must be non-trivial and stable (ARI >= 0.75); among those take the
    # smallest k whose silhouette is within 0.03 of the best (parsimony beats tiny gains)
    ok = tab[tab["smallest_cluster"] >= max(3, int(0.05 * len(Z)))]
    ok = ok if len(ok) else tab
    stable = ok[ok["ari_stability"] >= 0.75]
    pool = stable if len(stable) else ok
    best = int(pool[pool["silhouette"] >= pool["silhouette"].max() - 0.03]["k"].min())
    labels = KMeans(best, n_init=50, random_state=seed).fit_predict(Z)
    strata = pd.DataFrame({"eye_uid": pcs.index, "stratum": labels}).set_index("eye_uid")
    strata.to_csv(ctx.results / "strata.csv")

    out = {"feature_source": src, "n_eyes": int(len(Z)), "selection": tab.to_dict("records"), "chosen_k": best,
           "sizes": {int(s): int(n) for s, n in strata["stratum"].value_counts().sort_index().items()}}

    # ---------- clinical validation -----------------------------------------------------------
    slopes_path = ctx.results / "per_eye_slopes.csv"
    if slopes_path.exists():
        sl = pd.read_csv(slopes_path).merge(strata, left_on="eye_uid", right_index=True)
        groups = [g["slope"].values for _, g in sl.groupby("stratum") if len(g) > 1]
        if len(groups) > 1:
            h, p = stats.kruskal(*groups)
            out["slope_by_stratum"] = {
                int(s): {"median": float(g["slope"].median()), "iqr": [float(g["slope"].quantile(.25)),
                                                                       float(g["slope"].quantile(.75))], "n": int(len(g))}
                for s, g in sl.groupby("stratum")}
            out["kruskal_wallis"] = {"H": float(h), "p": float(p)}
    try:
        d = v[v["time"] > 0].merge(strata, left_on="eye_uid", right_index=True)
        d["baseline_c"] = d["baseline_bcva"] - d["baseline_bcva"].mean()
        res, structure, notes = fit_lmm(d, "delta_bcva ~ time * C(stratum) + baseline_c", reml=True)
        inter = {k: {"estimate": float(res.fe_params[k]), "p": float(res.pvalues[k])}
                 for k in res.fe_params.index if k.startswith("time:")}
        out["stratum_x_time"] = inter
        out["stratum_x_time_model"] = {"structure": structure, "notes": notes}
        if notes:
            log.info("Stratum × time model: %s (%s)", structure, notes[-1])
    except Exception as exc:  # statsmodels missing or singular fit
        out["stratum_x_time_note"] = f"not fitted: {exc}"

    # ---------- figures ----------------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for s in range(best):
        m = labels == s
        ax[0].scatter(Z[m, 0], Z[m, 1] if Z.shape[1] > 1 else np.zeros(m.sum()), s=18, alpha=.75,
                      color=PALETTE[s % len(PALETTE)], label=f"stratum {s} (n={m.sum()})")
    ax[0].set(title=f"Baseline strata (k={best})", xlabel="PC1", ylabel="PC2")
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].plot(tab["k"], tab["silhouette"], "o-", color="#e8590c", label="silhouette")
    ax[1].plot(tab["k"], tab["ari_stability"], "s-", color="#1c7ed6", label="bootstrap ARI")
    ax[1].axvline(best, color="k", lw=.6, ls="--")
    ax[1].set(title="Choosing k", xlabel="k", ylim=(0, 1.05))
    ax[1].legend(frameon=False)
    vv = v.merge(strata, left_on="eye_uid", right_index=True)
    width = 0.25 if unit == "years" else 1.0  # bin follow-up times so each point averages several eyes
    for s in range(best):
        g = vv[vv["stratum"] == s].assign(tb=lambda x: np.round(x["time"] / width) * width).groupby("tb")["delta_bcva"]
        mu, se, nn = g.mean(), g.sem(), g.size()
        keep = nn >= 3
        ax[2].plot(mu.index[keep], mu[keep], color=PALETTE[s % len(PALETTE)], lw=2, label=f"stratum {s}")
        ax[2].fill_between(mu.index[keep], (mu - 1.96 * se)[keep], (mu + 1.96 * se)[keep],
                           color=PALETTE[s % len(PALETTE)], alpha=.15)
    ax[2].axhline(0, color="k", lw=.6)
    ax[2].set(title="Later ΔBCVA by baseline stratum", xlabel=f"time ({unit})", ylabel="mean ΔBCVA ± 95% CI")
    ax[2].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(ctx.figures / "stratification.png", dpi=150)
    plt.close(fig)
    interactive_strata(ctx, pcs, labels, best, tab, vv, width, unit)

    write_json(out, ctx.results / "stratification.json")
    best_row = tab[tab["k"] == best].iloc[0]
    log.info("Chose k=%d (silhouette %.2f, bootstrap ARI %.2f)", best, best_row["silhouette"], best_row["ari_stability"])
    if "kruskal_wallis" in out:
        log.info("Strata differ in later BCVA slope? Kruskal–Wallis p = %.3g", out["kruskal_wallis"]["p"])
    return out
