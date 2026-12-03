"""Shared helpers: configuration, paths, logging, seeds and JSON output."""
from __future__ import annotations

import json
import logging
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("retprog")


@dataclass
class Ctx:
    """Everything a pipeline step needs: config, mode and resolved folders."""
    cfg: dict
    mode: str  # demo | labels | full
    data: Path
    results: Path

    @property
    def raw(self) -> Path:
        return self.data / "raw"

    @property
    def interim(self) -> Path:
        return self.data / "interim"

    @property
    def processed(self) -> Path:
        return self.data / "processed"

    @property
    def figures(self) -> Path:
        return self.results / "figures"


def load_config(path: str | os.PathLike | None = None) -> dict:
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def make_ctx(cfg: dict, mode: str) -> Ctx:
    data = ROOT / cfg["paths"]["data"]
    results = ROOT / cfg["paths"]["results"]
    if mode == "demo":
        data, results = data / "demo", results / "demo"
    ctx = Ctx(cfg=cfg, mode=mode, data=data, results=results)
    for p in (ctx.raw, ctx.interim, ctx.processed, ctx.results, ctx.figures):
        p.mkdir(parents=True, exist_ok=True)
    return ctx


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def write_json(obj: dict, path: Path) -> None:
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return str(o)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=default), encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def pytensor_without_c() -> None:
    """Tell PyTensor (PyMC's backend) not to compile C code. Call before pymc/pytensor is imported.

    conda-forge's pymc installs its own clang++, which on macOS cannot find the system headers until the
    Xcode licence is accepted, so C compilation fails ("unistd.h not found"). nutpie samples through
    numba and needs no C compiler; the remaining PyTensor work (predictive draws, log-likelihood) runs
    fine in pure Python.
    """
    flags = os.environ.get("PYTENSOR_FLAGS", "")
    if "cxx=" not in flags:
        os.environ["PYTENSOR_FLAGS"] = ",".join(f for f in (flags, "cxx=") if f)


def require(module: str, extra: str):
    """Import an optional dependency or raise a friendly error."""
    import importlib

    try:
        return importlib.import_module(module)
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise SystemExit(
            f"\n[missing package] '{module}' is not installed.\n"
            f"Install it with:  pip install -r {extra}\n"
            f"(or re-run the setup script with the matching option)\n"
        ) from exc
