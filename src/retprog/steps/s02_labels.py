"""Step 2 – unzip and tidy the OLIVES clinical labels.

Outputs
  data/processed/images.csv   one row per labelled image (path, patient, eye, visit, BCVA, CST)
  data/processed/visits.csv   one row per eye-visit (the unit for longitudinal models)
  results/labels_report.json  which files/columns were used, counts and parse rates
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..columns import detect_columns, parse_paths
from ..utils import Ctx, log, write_json

TABLE_EXT = (".csv", ".xlsx", ".xls")


def _id(x) -> str:
    """Stable string id: 101.0 -> '101', ' 0201GOD ' -> '0201GOD'."""
    try:
        f = float(x)
        if f.is_integer():
            return str(int(f))
    except (TypeError, ValueError):
        pass
    return str(x).strip()


def unzip_labels(ctx: Ctx) -> Path:
    zpath = ctx.raw / ctx.cfg["zenodo"]["labels_file"]
    target = ctx.interim / "labels"
    if not zpath.exists():
        raise SystemExit(f"{zpath} not found. Run the download step first (or --mode demo).")
    if not target.exists() or not any(target.rglob("*")):
        log.info("Unzipping %s", zpath.name)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(target)
    return target


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        for enc in ("utf-8", "latin-1"):
            try:
                return pd.read_csv(path, encoding=enc, low_memory=False)
            except UnicodeDecodeError:
                continue
    return pd.read_excel(path)


def find_tables(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in TABLE_EXT and not p.name.startswith(("~", ".")))


def inspect(ctx: Ctx) -> None:
    """Print every label table with its columns and the auto-detected mapping."""
    folder = unzip_labels(ctx)
    for p in find_tables(folder):
        try:
            df = read_table(p)
        except Exception as exc:  # pragma: no cover
            print(f"\n== {p.relative_to(folder)}: could not read ({exc})")
            continue
        print(f"\n== {p.relative_to(folder)}  ({len(df):,} rows x {df.shape[1]} cols)")
        print("   columns:", list(df.columns))
        print("   detected:", {k: v for k, v in detect_columns(df, ctx.cfg["labels"]).items() if v})
        print(df.head(3).to_string(max_colwidth=60))


def _score(df: pd.DataFrame, cfg: dict) -> int:
    m = detect_columns(df, cfg)
    return (2 if m["path"] else 0) + (2 if m["bcva"] else 0) + (1 if m["patient"] else 0) + (1 if m["eye"] else 0) + (len(df) > 20000)


def choose_tables(folder: Path, cfg: dict) -> tuple[Path, Path | None]:
    tables = find_tables(folder)
    if not tables:
        raise SystemExit(f"No CSV/XLSX label tables found in {folder}")

    def by_name(name):
        hits = [p for p in tables if p.name == name]
        if not hits:
            raise SystemExit(f"labels file '{name}' not found. Available: {[p.name for p in tables]}")
        return hits[0]

    main = by_name(cfg["table_file"]) if cfg.get("table_file") else None
    bio = by_name(cfg["biomarker_file"]) if cfg.get("biomarker_file") else None
    if main is None:
        pref = [p for p in tables if "clinical_data_images" in p.name.lower() and "biomarker" not in p.name.lower()]
        if pref:
            main = pref[0]
        else:  # pick the table that looks most like an image-level clinical table
            scored = []
            for p in tables:
                try:
                    scored.append((_score(read_table(p), cfg), p))
                except Exception:
                    continue
            main = max(scored)[1]
    if bio is None:
        cands = [p for p in tables if "biomarker" in p.name.lower() and p != main]
        bio = cands[0] if cands else None
    return main, bio


def tidy_images(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    m = detect_columns(df, cfg)
    if not m["path"]:
        raise SystemExit("Could not find the image path column. Run --inspect and set labels.path_column in config.yaml.")
    if not m["bcva"]:
        raise SystemExit("Could not find the BCVA column. Run --inspect and set labels.bcva_column in config.yaml.")
    parsed = parse_paths(df[m["path"]].astype(str))
    out = pd.DataFrame({"rel_path": df[m["path"]].astype(str).str.strip().values})
    out = pd.concat([out, parsed.reset_index(drop=True)], axis=1)
    if m["visit"] and out["visit_num"].isna().mean() > 0.5:
        v = pd.to_numeric(df[m["visit"]].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
        out["visit_num"], out["visit_kind"] = v.values, "V"
    if out["visit_num"].isna().mean() > 0.5:
        raise SystemExit("Could not read the visit from the paths. Set labels.visit_column in config.yaml (see --inspect).")
    out["patient_id"] = [_id(x) for x in (df[m["patient"]].values if m["patient"] else out["folder"].values)]
    eye = df[m["eye"]].values if m["eye"] else out["laterality"].values
    out["eye_uid"] = [f"{p}_{_id(e)}" for p, e in zip(out["patient_id"], eye)]
    out["bcva"] = pd.to_numeric(df[m["bcva"]], errors="coerce").values
    out["cst"] = pd.to_numeric(df[m["cst"]], errors="coerce").values if m["cst"] else np.nan
    out["trial"] = out["trial"].fillna("UNKNOWN")
    out = out.dropna(subset=["visit_num"]).copy()
    out["visit_num"] = out["visit_num"].astype(int)
    info = {"columns_used": m, "rows": int(len(df)), "rows_parsed": int(len(out)),
            "visit_parse_rate": float(1 - parsed["visit_num"].isna().mean())}
    return out, info


def biomarker_label_columns(bio: pd.DataFrame, m: dict) -> list[str]:
    """The binary (0/1) expert biomarker columns of the biomarker table (path/ID/BCVA/CST excluded)."""
    known = {v for v in m.values() if v}
    return [c for c in bio.columns if c not in known and set(pd.unique(bio[c].dropna())) <= {0, 1, 0.0, 1.0}
            and bio[c].notna().mean() > 0.5]


def biomarker_features(bio: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per eye-visit prevalence of each binary biomarker (fraction of labelled B-scans)."""
    m = detect_columns(bio, {})
    if not m["path"]:
        return pd.DataFrame()
    parsed = parse_paths(bio[m["path"]].astype(str))
    bcols = biomarker_label_columns(bio, m)
    if not bcols:
        return pd.DataFrame()
    pid = bio[m["patient"]].values if m["patient"] else parsed["folder"].values
    eye = bio[m["eye"]].values if m["eye"] else parsed["laterality"].values
    feats = bio[bcols].astype(float).copy()
    feats.columns = ["bm_" + "".join(ch if ch.isalnum() else "_" for ch in c).strip("_").lower() for c in bcols]
    feats["eye_uid"] = [f"{_id(p)}_{_id(e)}" for p, e in zip(pid, eye)]
    feats["visit_num"] = parsed["visit_num"].values
    feats = feats.dropna(subset=["visit_num"])
    feats["visit_num"] = feats["visit_num"].astype(int)
    return feats.groupby(["eye_uid", "visit_num"], as_index=False).mean()


def make_visits(img: pd.DataFrame) -> pd.DataFrame:
    g = img.groupby(["eye_uid", "visit_num"], as_index=False).agg(
        patient_id=("patient_id", "first"), trial=("trial", "first"), visit_kind=("visit_kind", "first"),
        bcva=("bcva", "median"), cst=("cst", "median"), n_images=("rel_path", "size"))
    g = g.sort_values(["eye_uid", "visit_num"]).reset_index(drop=True)
    g["visit_index"] = g.groupby("eye_uid").cumcount()
    weeks = g["visit_kind"].eq("W").mean() > 0.5
    if weeks:  # time since baseline in years
        base = g.groupby("eye_uid")["visit_num"].transform("min")
        g["time"] = (g["visit_num"] - base) / 52.0
        g.attrs["time_unit"] = "years"
    else:
        g["time"] = g["visit_index"].astype(float)
        g.attrs["time_unit"] = "visits"
    g["baseline_bcva"] = g.groupby("eye_uid")["bcva"].transform("first")
    g["delta_bcva"] = g["bcva"] - g["baseline_bcva"]
    return g


def run(ctx: Ctx) -> dict:
    folder = unzip_labels(ctx)
    lcfg = ctx.cfg["labels"]
    main_path, bio_path = choose_tables(folder, lcfg)
    log.info("Main label table: %s", main_path.name)
    img, info = tidy_images(read_table(main_path), lcfg)
    visits = make_visits(img)
    time_unit = visits.attrs.get("time_unit", "visits")
    if bio_path is not None:
        log.info("Biomarker table:  %s", bio_path.name)
        bm = biomarker_features(read_table(bio_path), lcfg)
        if len(bm):
            visits = visits.merge(bm, on=["eye_uid", "visit_num"], how="left")
            info["biomarkers"] = [c for c in bm.columns if c.startswith("bm_")]
    img.to_csv(ctx.processed / "images.csv", index=False)
    visits.to_csv(ctx.processed / "visits.csv", index=False)
    info.update({"main_table": main_path.name, "biomarker_table": bio_path.name if bio_path else None,
                 "time_unit": time_unit, "n_images": int(len(img)), "n_eye_visits": int(len(visits)),
                 "n_eyes": int(visits["eye_uid"].nunique()), "n_patients": int(visits["patient_id"].nunique()),
                 "trials": visits.groupby("trial")["eye_uid"].nunique().to_dict()})
    write_json(info, ctx.results / "labels_report.json")
    log.info("Tidy data: %d images, %d eye-visits, %d eyes, %d patients (time unit: %s)",
             info["n_images"], info["n_eye_visits"], info["n_eyes"], info["n_patients"], time_unit)
    return info
