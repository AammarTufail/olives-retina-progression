#!/usr/bin/env bash
# DINOv3 end to end (macOS or Linux), on top of the main ResNet-50 pipeline:
#   1. checks the conda env (PyTorch, transformers, peft) and the Hugging Face login (DINOv3 is gated)
#   2. runs the main pipeline first if it has not run yet (labels, central B-scans, ResNet-50 results)
#   3. frozen DINOv3 features   -> full analysis in results/dinov3/<model>_frozen/
#   4. fine-tuning on the 16 expert biomarker labels, 5-fold by patient, out-of-fold features
#                               -> full analysis in results/dinov3/<model>_<strategy>/
#   5. comparison table          -> results/dinov3/comparison.csv
#
#   ./scripts/run_dinov3.sh                                   # defaults from config.yaml (finetune: block)
#   ./scripts/run_dinov3.sh --quick                           # 2 folds, 1 epoch: check everything works (~10-20 min)
#   ./scripts/run_dinov3.sh --model dinov3_vitl16 --strategy lora --epochs 20
#   ./scripts/run_dinov3.sh finetune --strategy linear_probe  # one command only: frozen | finetune | compare | all
# Any other flags go to run_finetune.py (see: python run_finetune.py --help).
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=conda_common.sh
source scripts/conda_common.sh

cmd="all"
case "${1:-}" in frozen|finetune|compare|all) cmd="$1"; shift ;; esac

name="$(env_name)"
conda="$(find_conda)" || no_conda_help
prefix="$(env_prefix "$conda" "$name")"
[ -n "$prefix" ] || die "Conda environment '$name' not found. Run ./scripts/setup_mac.sh --images (or setup_linux.sh) first."
py="$prefix/bin/python"
export CONDA_PREFIX="$prefix" CONDA_DEFAULT_ENV="$name" PATH="$prefix/bin:$PATH" PYTORCH_ENABLE_MPS_FALLBACK=1

say "Checking packages in '$name'"
"$py" - <<'PY' || die "Missing packages. Run: ./scripts/setup_mac.sh --images   (adds PyTorch, transformers, peft)"
import importlib.util as u, sys
need = ["torch", "torchvision", "transformers", "peft", "huggingface_hub"]
miss = [m for m in need if u.find_spec(m) is None]
if miss:
    print("missing:", ", ".join(miss)); sys.exit(1)
import torch, transformers
from packaging.version import Version
dev = "Apple GPU (MPS)" if torch.backends.mps.is_available() else ("CUDA" if torch.cuda.is_available() else "CPU only")
print(f"torch {torch.__version__} ({dev}) · transformers {transformers.__version__}")
if Version(transformers.__version__) < Version("4.56"):
    print("transformers >= 4.56 is needed for DINOv3"); sys.exit(1)
PY

say "Checking Hugging Face access (DINOv3 weights are gated)"
if ! "$py" -c "from huggingface_hub import whoami; print('logged in as', whoami()['name'])" 2>/dev/null; then
  warn "Not logged in to Hugging Face. Accept the DINOv3 licence on the model page, e.g."
  warn "  https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m"
  warn "then run:  $prefix/bin/huggingface-cli login   (or export HF_TOKEN=...)"
  [ -n "${HF_TOKEN:-}" ] || die "No Hugging Face login or HF_TOKEN."
fi

if [ "$cmd" != "compare" ] && { [ ! -f results/labels_report.json ] || [ ! -f data/interim/image_index.csv ]; }; then
  say "Main pipeline has not run yet: running it first (asks before the 31.6 GB download)"
  "$py" run_pipeline.py --mode full
fi

say "DINOv3: $cmd $*"
"$py" run_finetune.py "$cmd" "$@"
say "Done. Open results/dinov3/<run>/report.html for each run; comparison in results/dinov3/comparison.csv"
