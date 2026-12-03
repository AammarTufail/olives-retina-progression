"""Step 5 – data quality control.

Checks the things reviewers (and interviewers) ask about first: missingness,
visits per eye, implausible values, duplicates, and whether image embeddings
encode the trial/site more than the disease (a shortcut-learning red flag).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .. import interactive as ix
from ..features import baseline_matrix, load_visits
from ..utils import Ctx, log, read_json, write_json

TRIAL_COLORS = ["#e8590c", "#1c7ed6", "#2b8a3e", "#ae3ec9", "#f59f00", "#495057"]


def interactive_qc(ctx: Ctx, per_eye: pd.Series, v: pd.DataFrame) -> None:
    if not ix.HAVE_PLOTLY:
        return
    go = ix.go
    fig = ix.make_subplots(rows=1, cols=2, subplot_titles=("Visits per eye", "BCVA distribution (ETDRS letters)"))
    fig.add_trace(go.Histogram(x=per_eye.values, nbinsx=20, marker_color="#e8590c", name="eyes",
                               showlegend=False, hovertemplate="%{x} visits: %{y} eyes<extra></extra>"), 1, 1)
    for i, (trial, d) in enumerate(v.groupby("trial")):
        fig.add_trace(go.Histogram(x=d["bcva"], nbinsx=25, opacity=.6, name=str(trial),
                                   marker_color=TRIAL_COLORS[i % len(TRIAL_COLORS)],
                                   hovertemplate=f"{trial}<br>BCVA %{{x}}: %{{y}} visits<extra></extra>"), 1, 2)
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title_text="visits", row=1, col=1)
    fig.update_yaxes(title_text="eyes", row=1, col=1)
    fig.update_xaxes(title_text="BCVA", row=1, col=2)
    fig.update_yaxes(title_text="eye-visits", row=1, col=2)
    ix.save(ix.style(fig, 400), ctx.figures / "qc_overview.html")


def run(ctx: Ctx) -> dict:
    raw = pd.read_csv(ctx.processed / "visits.csv")
    v = load_visits(ctx)
    per_eye = v.groupby("eye_uid")["visit_num"].count()
    q = {
        "n_eye_visits": int(len(raw)), "n_eyes": int(raw["eye_uid"].nunique()),
        "n_patients": int(raw["patient_id"].nunique()),
        "missing_bcva_pct": float(100 * raw["bcva"].isna().mean()),
        "missing_cst_pct": float(100 * raw["cst"].isna().mean()) if "cst" in raw else None,
        "visits_per_eye": {"median": float(per_eye.median()), "min": int(per_eye.min()), "max": int(per_eye.max())},
        "eyes_with_single_visit": int((per_eye < 2).sum()),
        "bcva_out_of_range_0_100": int(((v["bcva"] < 0) | (v["bcva"] > 100)).sum()),
        "duplicate_eye_visits": int(raw.duplicated(["eye_uid", "visit_num"]).sum()),
        "two_eyes_per_patient": int((raw.groupby("patient_id")["eye_uid"].nunique() > 1).sum()),
        "time_unit": read_json(ctx.results / "labels_report.json").get("time_unit", "visits"),
    }
    big = v["bcva"].diff().abs().where(v["eye_uid"].eq(v["eye_uid"].shift()))
    q["visit_to_visit_jumps_over_15_letters"] = int((big > 15).sum())

    # --- shortcut check: can baseline features predict the trial (site/protocol)? -------------
    X, src = baseline_matrix(ctx, v)
    q["feature_source"] = src
    meta = v.groupby("eye_uid").first().loc[X.index]
    if meta["trial"].nunique() > 1 and len(X) >= 10:
        groups = meta["patient_id"].astype(str).to_numpy(dtype=object)
        n_splits = int(min(5, len(set(groups))))
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
        pred = cross_val_predict(clf, X.to_numpy(), meta["trial"].to_numpy(dtype=object), groups=groups, cv=GroupKFold(n_splits))
        acc = balanced_accuracy_score(meta["trial"].to_numpy(dtype=object), pred)
        q["trial_probe_balanced_accuracy"] = float(acc)
        q["trial_probe_note"] = ("Features strongly encode the trial/site; adjust for trial in models and "
                                 "interpret clusters with care." if acc > 0.8 else
                                 "Trial is only weakly encoded in the features.")

    # --- figures -------------------------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    per_eye.plot.hist(ax=ax[0], bins=20, color="#e8590c", edgecolor="white")
    ax[0].set(title="Visits per eye", xlabel="visits", ylabel="eyes")
    for trial, d in v.groupby("trial"):
        ax[1].hist(d["bcva"], bins=25, alpha=.6, label=trial)
    ax[1].set(title="BCVA distribution (ETDRS letters)", xlabel="BCVA")
    ax[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(ctx.figures / "qc_overview.png", dpi=150)
    plt.close(fig)
    interactive_qc(ctx, per_eye, v)

    write_json(q, ctx.results / "qc_report.json")
    log.info("QC: %d eyes, median %.0f visits/eye, %.1f%% missing BCVA", q["n_eyes"],
             q["visits_per_eye"]["median"], q["missing_bcva_pct"])
    if "trial_probe_balanced_accuracy" in q:
        log.info("QC: trial predictable from baseline features with balanced accuracy %.2f",
                 q["trial_probe_balanced_accuracy"])
    return q
