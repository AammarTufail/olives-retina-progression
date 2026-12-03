#!/usr/bin/env bash
# Run the pipeline in the project's conda environment on macOS.
#   ./scripts/run_mac.sh [demo|labels|full|inspect|test] [extra args for run_pipeline.py / pytest]
#   ./scripts/run_mac.sh demo
#   ./scripts/run_mac.sh labels --bayes
#   ./scripts/run_mac.sh full --yes
# Uses the environment named in .conda-env (written by setup), or $OLIVES_ENV if set.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=conda_common.sh
source scripts/conda_common.sh
conda_run mac "$@"
