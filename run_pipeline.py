#!/usr/bin/env python3
"""One entry point for the whole project.

Examples
  python run_pipeline.py --mode demo            # synthetic data, no download, ~1 minute
  python run_pipeline.py --mode labels          # real OLIVES clinical labels (6 MB download)
  python run_pipeline.py --mode full            # + OCT images (34 GB) and deep-learning embeddings
  python run_pipeline.py --mode full --yes      # don't ask before the big download
  python run_pipeline.py --inspect              # show label tables, columns and detected mapping
  python run_pipeline.py --mode labels --steps longitudinal,stratify,report   # re-run some steps
  python run_pipeline.py --mode labels --bayes  # add the PyMC Bayesian model (requirements-bayes.txt)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from retprog.utils import load_config, log, make_ctx, set_seed  # noqa: E402

STEPS = {
    "demo": ["synthetic", "labels", "qc", "longitudinal", "stratify", "report"],
    "labels": ["download", "labels", "qc", "longitudinal", "stratify", "report"],
    "full": ["download", "labels", "images", "embeddings", "qc", "longitudinal", "stratify", "report"],
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=list(STEPS), default="demo")
    ap.add_argument("--steps", help="comma-separated subset of steps to run, e.g. qc,longitudinal")
    ap.add_argument("--config", default=None, help="path to an alternative config.yaml")
    ap.add_argument("--yes", action="store_true", help="answer yes to the large-download prompt")
    ap.add_argument("--bayes", action="store_true", help="also fit the Bayesian (PyMC) model")
    ap.add_argument("--inspect", action="store_true", help="print label tables and detected columns, then exit")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    ctx = make_ctx(cfg, args.mode)
    log.info("Mode: %s | data: %s | results: %s", args.mode, ctx.data, ctx.results)

    from retprog.steps import (s01_download, s02_labels, s03_images, s04_embeddings, s05_qc,
                               s06_longitudinal, s07_stratify, s08_report)
    from retprog import synthetic

    if args.inspect:
        if args.mode == "demo" and not (ctx.raw / cfg["zenodo"]["labels_file"]).exists():
            synthetic.generate(ctx, seed=int(cfg["seed"]))
        elif args.mode != "demo":
            s01_download.run(ctx, images=False)
        s02_labels.inspect(ctx)
        return 0

    actions = {
        "synthetic": lambda: synthetic.generate(ctx, seed=int(cfg["seed"])),
        "download": lambda: s01_download.run(ctx, images=args.mode == "full", yes=args.yes),
        "labels": lambda: s02_labels.run(ctx),
        "images": lambda: s03_images.run(ctx),
        "embeddings": lambda: s04_embeddings.run(ctx),
        "qc": lambda: s05_qc.run(ctx),
        "longitudinal": lambda: s06_longitudinal.run(ctx, bayes=args.bayes),
        "stratify": lambda: s07_stratify.run(ctx),
        "report": lambda: s08_report.run(ctx),
    }
    steps = STEPS[args.mode]
    if args.steps:
        wanted = [s.strip() for s in args.steps.split(",") if s.strip()]
        unknown = [s for s in wanted if s not in actions]
        if unknown:
            ap.error(f"unknown step(s) {unknown}; choose from {list(actions)}")
        steps = wanted
    t0 = time.time()
    for name in steps:
        log.info("──── step: %s ────", name)
        actions[name]()
    log.info("Finished in %.0f s. Open %s", time.time() - t0, ctx.results / "report.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
