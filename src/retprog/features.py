"""Baseline feature construction shared by the modelling and stratification steps.

Each eye is described at its FIRST visit only (baseline), so later outcomes are never
used to build features – this avoids circular reasoning when we test whether the
features predict progression.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .utils import Ctx, log


def load_visits(ctx: Ctx) -> pd.DataFrame:
    v = pd.read_csv(ctx.processed / "visits.csv")
    return v.dropna(subset=["bcva"]).sort_values(["eye_uid", "visit_num"]).reset_index(drop=True)


def baseline_matrix(ctx: Ctx, visits: pd.DataFrame, use_images: bool | None = None) -> tuple[pd.DataFrame, str]:
    """Return a (n_eyes x n_features) matrix of baseline features and its source label.

    Image embeddings are used in full and demo mode; labels mode uses the clinical features even
    when embeddings from an earlier full run sit in the shared data/processed folder.
    """
    if use_images is None:
        use_images = ctx.mode != "labels"
    emb_path = ctx.processed / (ctx.cfg.get("embeddings", {}).get("features_file") or "visit_embeddings.npz")
    if use_images and emb_path.exists():
        z = np.load(emb_path, allow_pickle=True)
        E = pd.DataFrame(z["X"], index=pd.MultiIndex.from_arrays([z["eye_uid"].astype(str), z["visit_num"].astype(int)],
                                                                  names=["eye_uid", "visit_num"]))
        E = E.sort_index().groupby(level="eye_uid").head(1).droplevel("visit_num")  # first embedded visit
        E.columns = [f"e{i}" for i in range(E.shape[1])]
        src = f"image embeddings ({str(z['backbone'])}, {E.shape[1]}-d)"
        return E, src
    base = visits.sort_values("visit_num").groupby("eye_uid").head(1).set_index("eye_uid")
    cols = [c for c in base.columns if c.startswith("bm_")] + (["cst"] if base["cst"].notna().any() else [])
    if not cols:
        raise SystemExit("No baseline features available: need image embeddings, CST or biomarker columns.")
    X = base[cols].astype(float)
    X = X.fillna(X.median())
    X = X.loc[:, X.std() > 0]
    return X, f"baseline clinical features ({', '.join(X.columns[:6])}{'…' if X.shape[1] > 6 else ''})"


def fit_pcs(X: pd.DataFrame, n_pcs: int, fit_index=None) -> tuple[pd.DataFrame, PCA]:
    """Standardise + PCA, fitted on ``fit_index`` rows only (e.g. training eyes)."""
    fit = X.loc[fit_index] if fit_index is not None else X
    n = int(max(1, min(n_pcs, fit.shape[1], fit.shape[0] - 1)))
    scaler = StandardScaler().fit(fit.values)
    pca = PCA(n_components=n, random_state=0).fit(scaler.transform(fit.values))
    sd = pca.transform(scaler.transform(fit.values)).std(axis=0, ddof=1) + 1e-9  # unit-variance PCs
    pcs = pca.transform(scaler.transform(X.values)) / sd
    out = pd.DataFrame(pcs, index=X.index, columns=[f"pc{i + 1}" for i in range(n)])
    log.info("PCA on %s features: %d components explain %.0f%% of variance", X.shape[1], n,
             100 * pca.explained_variance_ratio_.sum())
    return out, pca
