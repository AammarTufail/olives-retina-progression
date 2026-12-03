"""Robust column detection and image-path parsing for the OLIVES label files.

The OLIVES label tables encode the trial, arm, patient folder, visit, eye and image
name inside a single path column, e.g.

    /TREX DME/GILA/0201GOD/V1/OD/12.tif

The exact column names have changed between releases, so we detect them flexibly
and let the user override everything from ``config.yaml``.
"""
from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd

CANDIDATES: dict[str, list[str]] = {
    "path": ["path(trial/arm/folder/visit/eye/imagename)", "path", "filepath", "file", "image"],
    "patient": ["patient_id", "patientid", "patient"],
    "eye": ["eye_id", "eyeid", "eye"],
    "bcva": ["bcva", "visualacuity", "va"],
    "cst": ["cst", "centralsubfieldthickness", "centralthickness"],
    "visit": ["visit", "week", "visitnumber"],
    "scan": ["scan(n/49)", "scan", "slice"],
}

VISIT_RE = re.compile(r"^(V|W|WK|WEEK|VISIT)[ _\-]?(\d+)$", re.IGNORECASE)
SCAN_RE = re.compile(r"(\d+)\.(tif|tiff|png|jpg|jpeg|bmp)$", re.IGNORECASE)
EYE_TOKENS = {"OD": "OD", "OS": "OS", "RE": "OD", "LE": "OS"}


def _norm(s: object) -> str:
    return re.sub(r"[^a-z0-9()/]", "", str(s).lower())


def detect_columns(df: pd.DataFrame, overrides: dict | None = None) -> dict[str, str | None]:
    """Return a mapping role -> column name (or None)."""
    overrides = overrides or {}
    cols = list(df.columns)
    normed = {c: _norm(c) for c in cols}
    found: dict[str, str | None] = {}
    used: set[str] = set()
    for role, cands in CANDIDATES.items():
        ov = overrides.get(f"{role}_column")
        if ov:
            if ov not in df.columns:
                raise KeyError(f"config labels.{role}_column = '{ov}' is not a column. Columns: {cols}")
            found[role] = ov
            used.add(ov)
            continue
        hit = None
        for cand in cands:  # exact (normalised) match first
            hit = next((c for c in cols if c not in used and normed[c] == _norm(cand)), None)
            if hit:
                break
        if not hit:  # then "starts with"
            for cand in cands:
                hit = next((c for c in cols if c not in used and normed[c].startswith(_norm(cand))), None)
                if hit:
                    break
        found[role] = hit
        if hit:
            used.add(hit)
    return found


def split_path(p: str) -> list[str]:
    return [t for t in re.split(r"[\\/]+", str(p).strip()) if t]


def parse_path(p: str) -> dict:
    """Extract trial, visit, eye laterality and scan index from an OLIVES-style path."""
    toks = split_path(p)
    out = {"trial": None, "visit_kind": None, "visit_num": np.nan, "laterality": None, "scan_idx": np.nan,
           "folder": None}
    for i, t in enumerate(toks):
        up = t.upper().replace(" ", "")
        if out["trial"] is None and ("TREX" in up or "PRIME" in up):
            out["trial"] = "TREX_DME" if "TREX" in up else "PRIME"
        m = VISIT_RE.match(t.strip())
        if m:
            out["visit_kind"] = m.group(1).upper()[0]  # V or W
            out["visit_num"] = int(m.group(2))
            if i > 0:
                out["folder"] = toks[i - 1]
        if up in EYE_TOKENS:
            out["laterality"] = EYE_TOKENS[up]
    if toks:
        m = SCAN_RE.search(toks[-1])
        if m:
            out["scan_idx"] = int(m.group(1))
    return out


def parse_paths(paths: Iterable[str]) -> pd.DataFrame:
    return pd.DataFrame([parse_path(p) for p in paths])


def suffix_key(p: str, n: int = 4) -> str:
    """Lower-case key of the last ``n`` path components (used to match zip members to labels)."""
    toks = split_path(p)
    return "/".join(t.lower().replace(" ", "") for t in toks[-n:])
