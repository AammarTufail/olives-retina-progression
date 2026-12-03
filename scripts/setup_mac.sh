#!/usr/bin/env bash
# Set up the project in a conda environment on macOS (Apple Silicon or Intel).
#   ./scripts/setup_mac.sh                   core packages (demo + labels modes)
#   ./scripts/setup_mac.sh --images          + PyTorch/timm for image embeddings (Apple GPU via MPS)
#   ./scripts/setup_mac.sh --bayes           + PyMC/ArviZ for the Bayesian model (--bayes)
#   ./scripts/setup_mac.sh --all             images + Bayesian
# Options:
#   --name NAME        environment name (default: olives-retina; remembered in .conda-env)
#   --install-conda    install Miniforge into ~/miniforge3 if no conda is found
#   --recreate         delete and rebuild the environment from scratch
#   --pip-torch        install PyTorch/timm from pip wheels instead of conda-forge
# Re-running is safe: an existing environment is updated, not duplicated.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=conda_common.sh
source scripts/conda_common.sh
conda_setup mac "$@"
