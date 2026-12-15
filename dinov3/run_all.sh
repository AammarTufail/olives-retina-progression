#!/usr/bin/env bash
# Every DINOv3 run behind dinov3/README.md, locally on one Mac (Apple GPU via MPS); ~4-5 h on an M4 / 16 GB.
# Reads the shared data/ (raw OLIVES zips, labels, extracted B-scans) and writes only under dinov3/.
#
#   ./dinov3/run_all.sh            # everything
#   ./dinov3/run_all.sh fast       # frozen features + linear probes only (~45 min)
#
# Needs: ./scripts/setup_mac.sh --images  and the main pipeline once (./scripts/run_mac.sh full).
# DINOv3 weights: the official facebook/dinov3-* repos are gated; without a Hugging Face login the code
# loads timm's ungated copy of the same LVD-1689M weights (DINOV3_SOURCE=timm forces that directly).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/conda_common.sh
conda="$(find_conda)" || no_conda_help
prefix="$(env_prefix "$conda" "$(env_name)")"
[ -n "$prefix" ] || die "Conda env not found: run ./scripts/setup_mac.sh --images"
PY="$prefix/bin/python"
export PYTORCH_ENABLE_MPS_FALLBACK=1 DINOV3_SOURCE="${DINOV3_SOURCE:-auto}"
mkdir -p dinov3/logs
run() { local name="$1"; shift; say "$name"; "$PY" run_finetune.py "$@" 2>&1 | tee "dinov3/logs/$name.log"; }

# 1. Frozen DINOv3 embeddings of the 4,782 central B-scans -> same mixed models / strata as ResNet-50
for m in dinov3_vits16 dinov3_vitb16 dinov3_vitl16; do
  run "frozen_$m" frozen --model "$m"
done
# 2. Linear probes on the 16 expert biomarkers (5-fold CV by patient), predicted-biomarker features downstream
for m in resnet50 dinov3_vits16 dinov3_vitb16 dinov3_vitl16; do
  run "probe_$m" finetune --model "$m" --strategy linear_probe --feature-kind probs
done
# 3. LoRA fine-tuning (5 folds by patient, bf16 on MPS); both embedding and probability features downstream
if [ "${1:-}" != fast ]; then
  run "lora_dinov3_vits16" finetune --model dinov3_vits16 --strategy lora --epochs 10 --patience 3 --batch-size 32
fi
# 4. Comparison table, robustness of the LR test, figures for the README
run compare compare
say "Robustness"; "$PY" dinov3/robustness.py 2>&1 | tee dinov3/logs/robustness.log
say "Figures"; "$PY" dinov3/make_figures.py --model dinov3_vits16 2>&1 | tee dinov3/logs/figures.log
say "Workflow page"; "$PY" dinov3/make_workflow_html.py
say "Portable paths"; "$PY" dinov3/scrub_paths.py   # committed outputs carry no machine-specific paths
