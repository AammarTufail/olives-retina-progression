"""Figures for presentation/index.html, built from the real OLIVES data and the saved results.

Run from the project root after the main notebook (or ./scripts/run_mac.sh full) and the Bayesian notebook:
    ~/miniforge3/envs/olives-retina/bin/python presentation/make_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from retprog.features import baseline_matrix, fit_pcs, load_visits  # noqa: E402
from retprog.utils import load_config, make_ctx  # noqa: E402

OUT = ROOT / "presentation" / "img"
OUT.mkdir(parents=True, exist_ok=True)
RES = ROOT / "results"

# ---- plate style: deep navy ground, light ink -------------------------------------------------
NAVY, INK, MUTED, GRID = "#0a2540", "#e6eef7", "#8aa4bf", "#1f3d60"
TRIAL = {"PRIME": "#8fd3ff", "TREX_DME": "#ff5c8a"}
TRIAL_NAME = {"PRIME": "PRIME (DR)", "TREX_DME": "TREX-DME (DME)"}
NOTE = "#ffd43b"
STRATA = ["#8fd3ff", "#ff5c8a", "#ffd43b", "#b197fc", "#ffffff"]
plt.rcParams.update({
    "figure.facecolor": NAVY, "axes.facecolor": NAVY, "savefig.facecolor": NAVY, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": .7, "axes.spines.top": False, "axes.spines.right": False,
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 12,
    "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 10,
    "legend.frameon": False, "legend.fontsize": 11,
})
HALO = [pe.withStroke(linewidth=3.5, foreground="black")]


def save(fig, name):
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


cfg = load_config(ROOT / "config.yaml")
ctx = make_ctx(cfg, "full")
visits = pd.read_csv(ctx.processed / "visits.csv")
index = pd.read_csv(ctx.interim / "image_index.csv")
lon = json.loads((RES / "longitudinal.json").read_text())
st = json.loads((RES / "stratification.json").read_text())

# ---- 1. annotated OCT: one eye at baseline and at its last visit --------------------------------
EYE = "201_1"
sub = index[index["eye_uid"] == EYE]
vis = visits[visits["eye_uid"] == EYE].set_index("visit_num")
v0, v1 = sub["visit_num"].min(), sub["visit_num"].max()


def bscan(v, k):
    r = sub[(sub["visit_num"] == v) & (sub["scan_idx"] == k)].iloc[0]
    return np.asarray(Image.open(r["file"]).convert("L"))


def note(ax, text, xy, xytext, ha="left"):
    ax.annotate(text, xy=xy, xytext=xytext, ha=ha, va="center", fontsize=12.5, color="white", fontweight="bold",
                path_effects=HALO, arrowprops=dict(arrowstyle="-|>", color=NOTE, lw=1.8, shrinkA=4, shrinkB=2))


fig, axes = plt.subplots(1, 2, figsize=(13, 6.6))
for ax, v in zip(axes, (v0, v1)):
    ax.imshow(bscan(v, 24), cmap="gray", vmin=0, vmax=255)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    r = vis.loc[v]
    ax.set_title(f"{'Baseline, visit' if v == v0 else 'Last visit,'} {v}   ·   BCVA {r.bcva:.0f} letters   ·   CST {r.cst:.0f} µm",
                 fontsize=13)
a = axes[0]
a.text(470, 40, "Vitreous", ha="right", color=MUTED, fontsize=12, path_effects=HALO)
note(a, "Intraretinal fluid (cysts)", (207, 127), (12, 36))
note(a, "Retinal surface (ILM)", (360, 176), (300, 108))
note(a, "Subretinal fluid", (285, 238), (150, 420))
note(a, "RPE: bright outer band", (452, 258), (300, 368))
a.text(14, 318, "Choroid", color=MUTED, fontsize=12, path_effects=HALO)
b = axes[1]
b.text(470, 40, "Vitreous", ha="right", color=MUTED, fontsize=12, path_effects=HALO)
note(b, "Foveal pit is back", (250, 212), (120, 92))
note(b, "Layers visible, fluid gone", (405, 224), (300, 150))
note(b, "RPE", (330, 253), (300, 400))
b.text(14, 318, "Choroid", color=MUTED, fontsize=12, path_effects=HALO)
fig.tight_layout(w_pad=1.5)
save(fig, "oct_annotated.png")

# ---- 2. the three central B-scans that are used per visit ---------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(13, 3.3))
for ax, k in zip(axes, (23, 24, 25)):
    ax.imshow(bscan(v0, k)[40:360], cmap="gray", vmin=0, vmax=255, aspect="auto")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_title(f"B-scan {k} of 49" + ("  (centre)" if k == 24 else ""), fontsize=12, color=NOTE if k == 24 else INK)
fig.tight_layout()
save(fig, "bscans_central.png")

# ---- 3. BCVA trajectories -----------------------------------------------------------------------
vv = visits.dropna(subset=["bcva"])
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharex=True)
for t, g in vv.groupby("trial"):
    for _, e in g.groupby("eye_uid"):
        axes[0].plot(e["time"], e["bcva"], color=TRIAL[t], lw=.9, alpha=.45)
        axes[1].plot(e["time"], e["delta_bcva"], color=TRIAL[t], lw=.9, alpha=.45)
    med = g.groupby("time")["delta_bcva"].median()
    axes[1].plot(med.index, med.values, color=TRIAL[t], lw=3.2, label=f"{TRIAL_NAME[t]} median", path_effects=HALO)
axes[0].set_title("BCVA at every visit, one line per eye")
axes[0].set_ylabel("BCVA (ETDRS letters)")
axes[1].set_title("ΔBCVA: change from the eye's own baseline")
axes[1].set_ylabel("ΔBCVA (letters)")
axes[1].axhline(0, color=INK, lw=.8)
for ax in axes:
    ax.set_xlabel("visit number (time since baseline)")
handles = [plt.Line2D([], [], color=TRIAL[t], lw=3) for t in TRIAL]
axes[0].legend(handles, [TRIAL_NAME[t] for t in TRIAL], loc="lower right")
fig.tight_layout()
save(fig, "trajectories.png")

# ---- 4. baseline biomarker prevalence -----------------------------------------------------------
NAMES = {"atrophy___thinning_of_retinal_layers": "Atrophy / thinning of layers", "disruption_of_ez": "EZ disruption",
         "dril": "DRIL", "ir_hemorrhages": "Intraretinal haemorrhages", "ir_hrf": "Hyperreflective foci (HRF)",
         "partially_attached_vitreous_face": "Vitreous face partly attached",
         "fully_attached_vitreous_face": "Vitreous face fully attached", "preretinal_tissue_hemorrhage": "Preretinal tissue / haemorrhage",
         "vitreous_debris": "Vitreous debris", "vmt": "Vitreomacular traction", "drt_me": "Diffuse thickening / macular oedema",
         "fluid__irf": "Intraretinal fluid (IRF)", "fluid__srf": "Subretinal fluid (SRF)", "disruption_of_rpe": "RPE disruption",
         "ped__serous": "Serous PED", "shrm": "Subretinal hyperreflective material"}
BM = [c for c in visits.columns if c.startswith("bm_")]
base = visits.sort_values("visit_num").groupby("eye_uid").first()
prev = base.groupby("trial")[BM].mean().T
prev = prev.loc[prev.mean(axis=1).sort_values().index]
fig, ax = plt.subplots(figsize=(11, 6.6))
y = np.arange(len(prev))
for i, t in enumerate(TRIAL):
    ax.barh(y + (i - .5) * .4, prev[t] * 100, height=.38, color=TRIAL[t], label=TRIAL_NAME[t])
ax.set_yticks(y, [NAMES.get(c[3:], c) for c in prev.index])
ax.set_xlabel("% of an eye's 49 B-scans showing the biomarker (mean over eyes)")
ax.set_title("What the experts saw at baseline")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right")
fig.tight_layout()
save(fig, "biomarkers.png")

# ---- 5. embeddings → PCA ------------------------------------------------------------------------
v_all = load_visits(ctx)
X, src = baseline_matrix(ctx, v_all)
meta = v_all.groupby("eye_uid").agg(trial=("trial", "first"), patient=("patient_id", "first"))
pcs, pca = fit_pcs(X, int(cfg["analysis"]["n_pcs"]))
evr = PCA(20, random_state=0).fit(StandardScaler().fit_transform(X.values)).explained_variance_ratio_
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1.15]})
axes[0].bar(np.arange(1, 21), evr * 100, color=[NOTE if i < 5 else GRID for i in range(20)])
axes[0].plot(np.arange(1, 21), np.cumsum(evr) * 100, color=INK, marker="o", ms=4, lw=1.5)
axes[0].text(5.6, np.cumsum(evr)[4] * 100, f"first 5 PCs keep {np.cumsum(evr)[4]:.0%}", va="center", fontsize=12, color=NOTE)
axes[0].set_title("2,048 numbers squeezed into 5 principal components")
axes[0].set_xlabel("principal component")
axes[0].set_ylabel("% of variance (bars) · cumulative (line)")
for t in TRIAL:
    m = meta.loc[pcs.index, "trial"] == t
    axes[1].scatter(pcs.loc[m, "pc1"], pcs.loc[m, "pc2"], s=46, color=TRIAL[t], alpha=.9, edgecolor=NAVY, lw=.6, label=TRIAL_NAME[t])
axes[1].set_title("Each dot is one eye at baseline")
axes[1].set_xlabel("PC1")
axes[1].set_ylabel("PC2")
axes[1].legend(loc="best")
fig.tight_layout()
save(fig, "pcs.png")

# ---- 6. QC ---------------------------------------------------------------------------------------
per_eye = visits.groupby(["trial", "eye_uid"]).size()
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
bins = np.arange(per_eye.min() - .5, per_eye.max() + 1.5)
axes[0].hist([per_eye.loc[t].values for t in TRIAL], bins=bins, stacked=True, color=[TRIAL[t] for t in TRIAL],
             label=[TRIAL_NAME[t] for t in TRIAL])
axes[0].set_title("Visits per eye")
axes[0].set_xlabel("number of visits")
axes[0].set_ylabel("eyes")
axes[0].legend()
for t in TRIAL:
    axes[1].hist(vv.loc[vv["trial"] == t, "bcva"], bins=30, alpha=.75, color=TRIAL[t], label=TRIAL_NAME[t])
axes[1].set_title("BCVA values, all visits")
axes[1].set_xlabel("BCVA (ETDRS letters)")
axes[1].set_ylabel("eye-visits")
fig.tight_layout()
save(fig, "qc.png")

# ---- 7. longitudinal mixed model -----------------------------------------------------------------
fe = pd.DataFrame(lon["final_model"]["fixed_effects"]).set_index("term")
slopes = pd.read_csv(RES / "per_eye_slopes.csv")
fu = v_all[v_all["time"] > 0]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for t, g in fu.groupby("trial"):
    for _, e in g.groupby("eye_uid"):
        axes[0].plot(e["time"], e["delta_bcva"], color=TRIAL[t], lw=.8, alpha=.3)
tt = np.linspace(0, fu["time"].max(), 50)
axes[0].plot(tt, fe.loc["Intercept", "estimate"] + fe.loc["time", "estimate"] * tt, color=NOTE, lw=4, path_effects=HALO,
             label=f"average trend: +{fe.loc['time', 'estimate']:.2f} letters / visit")
axes[0].axhline(0, color=INK, lw=.8)
axes[0].set_title("Every eye's ΔBCVA path and the fitted average")
axes[0].set_xlabel("visit number")
axes[0].set_ylabel("ΔBCVA (letters)")
axes[0].legend(loc="upper left")
for t in TRIAL:
    axes[1].hist(slopes.loc[slopes["trial"] == t, "slope"], bins=np.linspace(-1, 1.4, 30), alpha=.8, color=TRIAL[t], label=TRIAL_NAME[t])
axes[1].axvline(0, color=INK, lw=.8)
axes[1].axvline(fe.loc["time", "estimate"], color=NOTE, lw=2.5, ls="--")
axes[1].set_title("Each eye gets its own slope (random slope)")
axes[1].set_xlabel("letters gained per visit")
axes[1].set_ylabel("eyes")
axes[1].legend()
fig.tight_layout()
save(fig, "lmm.png")

LABEL = {"time": "time (average slope)", "baseline_c": "baseline BCVA", "C(trial)[T.TREX_DME]": "trial: TREX-DME vs PRIME"}
f = fe.drop(index="Intercept").iloc[::-1]
fig, ax = plt.subplots(figsize=(11, 5.6))
sig = (f["ci_low"] > 0) | (f["ci_high"] < 0)
ax.errorbar(f["estimate"], np.arange(len(f)), xerr=[f["estimate"] - f["ci_low"], f["ci_high"] - f["estimate"]], fmt="none",
            ecolor=MUTED, elinewidth=2, capsize=0)
ax.scatter(f["estimate"], np.arange(len(f)), s=70, color=np.where(sig, NOTE, INK), zorder=3)
ax.set_yticks(np.arange(len(f)), [LABEL.get(i, i.replace("time:", "time × ")) for i in f.index])
ax.axvline(0, color=INK, lw=.8)
ax.set_title("Fixed effects with 95% CI (yellow = CI excludes 0)")
ax.set_xlabel("effect on ΔBCVA (letters)")
ax.grid(axis="y", visible=False)
fig.tight_layout()
save(fig, "forest.png")

# ---- 8. stratification ---------------------------------------------------------------------------
strata = pd.read_csv(RES / "strata.csv").set_index("eye_uid")["stratum"]
tab = pd.DataFrame(st["selection"])
K = st["chosen_k"]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
for s in range(K):
    m = strata.reindex(pcs.index) == s
    axes[0].scatter(pcs.loc[m, "pc1"], pcs.loc[m, "pc2"], s=46, color=STRATA[s], edgecolor=NAVY, lw=.6, label=f"stratum {s} (n={m.sum()})")
axes[0].set_title(f"k-means strata on baseline PCs (k={K})")
axes[0].set_xlabel("PC1")
axes[0].set_ylabel("PC2")
axes[0].legend(fontsize=10)
axes[1].plot(tab["k"], tab["silhouette"], "o-", color=NOTE, lw=2, label="silhouette (separation)")
axes[1].plot(tab["k"], tab["ari_stability"], "s-", color="#8fd3ff", lw=2, label="bootstrap ARI (stability)")
axes[1].axhline(.75, color=INK, lw=1, ls=":")
axes[1].text(2.05, .78, "stability target 0.75", fontsize=10.5, color=INK)
axes[1].axvline(K, color=MUTED, ls="--")
axes[1].set_ylim(0, 1.02)
axes[1].set_xticks(tab["k"])
axes[1].set_title("Choosing k: no k reaches the target")
axes[1].set_xlabel("number of strata k")
axes[1].legend(fontsize=10, loc="lower right")
vs = v_all.merge(strata, left_on="eye_uid", right_index=True)
for s in range(K):
    g = vs[vs["stratum"] == s].groupby("time")["delta_bcva"]
    mu, se, n = g.mean(), g.sem(), g.size()
    k = n >= 3
    axes[2].plot(mu.index[k], mu[k], color=STRATA[s], lw=2.5, label=f"stratum {s}")
    axes[2].fill_between(mu.index[k], (mu - 1.96 * se)[k], (mu + 1.96 * se)[k], color=STRATA[s], alpha=.13)
axes[2].axhline(0, color=INK, lw=.8)
axes[2].set_title("Later ΔBCVA by stratum (mean ± 95% CI)")
axes[2].set_xlabel("visit number")
axes[2].set_ylabel("ΔBCVA (letters)")
fig.tight_layout()
save(fig, "strata.png")

# ---- 9. Bayesian: eye slopes and shrinkage --------------------------------------------------------
bfile = RES / "bayes" / "eye_slopes_posterior.csv"
if bfile.exists():
    es = pd.read_csv(bfile).sort_values("mean").reset_index(drop=True)
    bres = json.loads((RES / "bayes" / "bayes_results.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.6, 1]})
    for t in TRIAL:
        g = es[es["trial"] == t]
        axes[0].errorbar(g.index, g["mean"], yerr=[g["mean"] - g["ci_low"], g["ci_high"] - g["mean"]], fmt="o", ms=4,
                         color=TRIAL[t], ecolor=TRIAL[t], elinewidth=1, alpha=.85, label=TRIAL_NAME[t])
        axes[1].scatter(g["no-pooling slope"], g["mean"], s=36, color=TRIAL[t], alpha=.85, edgecolor=NAVY, lw=.5)
    axes[0].axhline(0, color=INK, lw=.8)
    axes[0].axhline(bres["beta_time"]["mean"], color=NOTE, lw=2, ls="--", label="population average")
    axes[0].set_title(f"96 eyes, each with its own slope and 94% credible interval")
    axes[0].set_xlabel("eyes, sorted by slope")
    axes[0].set_ylabel("letters per visit")
    axes[0].legend(loc="upper left")
    lim = [es[["no-pooling slope", "mean"]].min().min(), es[["no-pooling slope", "mean"]].max().max()]
    axes[1].plot(lim, lim, color=INK, ls=":", lw=1)
    axes[1].text(lim[1], lim[1], " no shrinkage", fontsize=10.5, va="bottom", ha="right", color=INK)
    axes[1].set_title("Shrinkage: noisy eyes pulled to the middle")
    axes[1].set_xlabel("separate regression per eye")
    axes[1].set_ylabel("hierarchical model")
    fig.tight_layout()
    save(fig, "bayes_slopes.png")
