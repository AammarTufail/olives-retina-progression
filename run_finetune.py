#!/usr/bin/env python3
"""DINOv3 on OLIVES: frozen features, fine-tuning on the expert biomarker labels, comparison with ResNet-50.

Runs on top of the main pipeline (needs `./scripts/run_mac.sh full` once: labels, images, results/).
Every run writes to its own folder under dinov3/results/ (caches in dinov3/cache/, features in dinov3/features/),
so the main ResNet-50 results stay untouched; the raw data in data/ is shared.

Examples
  python run_finetune.py frozen   --model dinov3_vitb16                  # frozen features + full analysis
  python run_finetune.py finetune --model dinov3_vitb16 --strategy lora  # 5-fold patient-level fine-tuning
  python run_finetune.py finetune --strategy linear_probe                # fast baseline (minutes)
  python run_finetune.py finetune --quick                                # 2 folds, 1 epoch: test the plumbing
  python run_finetune.py compare                                         # table: ResNet-50 vs DINOv3 runs
  python run_finetune.py all      --model dinov3_vitl16 --epochs 20      # frozen + fine-tune + compare

Defaults come from the `finetune:` block of config.yaml; command-line flags override them.
DINOv3 weights are gated: accept the licence on https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m
(and the other sizes you use), then run `huggingface-cli login`.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # CPU fallback for the few ops Apple's MPS lacks
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from retprog.utils import load_config, log, make_ctx, set_seed  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["frozen", "finetune", "compare", "all"])
    ap.add_argument("--model", help="dinov3_vits16 | dinov3_vitb16 | dinov3_vitl16 | dinov3_vith16plus | dinov3:<hf-id>")
    ap.add_argument("--strategy", choices=["linear_probe", "last_blocks", "lora", "full"])
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--folds", type=int)
    ap.add_argument("--image-size", type=int)
    ap.add_argument("--last-n-blocks", type=int)
    ap.add_argument("--lora-r", type=int)
    ap.add_argument("--patience", type=int)
    ap.add_argument("--feature-kind", choices=["embedding", "probs"])
    ap.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"])
    ap.add_argument("--quick", action="store_true", default=None, help="2 folds, 1 epoch, small subset")
    ap.add_argument("--save-models", action="store_true", default=None)
    ap.add_argument("--no-downstream", action="store_true", help="skip the mixed models / strata / report")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)

    from retprog import finetune as ft

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    ctx = make_ctx(cfg, "full")
    over = {k: v for k, v in vars(args).items() if k not in ("command", "no_downstream", "config")}
    s = ft.FTSettings.from_config(cfg, **over)
    log.info("Settings: %s", {k: v for k, v in vars(s).items()})
    t0 = time.time()
    if args.command in ("frozen", "all"):
        log.info("──── DINOv3 frozen features: %s ────", s.model)
        ft.run_frozen(ctx, s.model, downstream=not args.no_downstream)
    if args.command in ("finetune", "all"):
        log.info("──── DINOv3 fine-tuning: %s / %s ────", s.model, s.strategy)
        res = ft.finetune(ctx, s, downstream=not args.no_downstream)
        log.info("Biomarker macro AUROC (out-of-fold): %.3f", res["macro_auroc"])
    if args.command in ("compare", "all"):
        table = ft.compare(ctx)
        if len(table):
            print("\n" + table.round(3).to_string(index=False))
            log.info("Comparison saved to %s", ft.dinov3_root(ctx) / "comparison.csv")
        else:
            log.warning("Nothing to compare yet: run the main pipeline and a DINOv3 run first.")
    log.info("Done in %.1f min. Results: %s", (time.time() - t0) / 60, ft.dinov3_root(ctx))
    return 0


if __name__ == "__main__":
    sys.exit(main())
