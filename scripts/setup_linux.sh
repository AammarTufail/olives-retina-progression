#!/usr/bin/env bash
# Set up the project in a conda environment on Linux (Ubuntu, Debian, Fedora, HPC clusters).
#   ./scripts/setup_linux.sh                 core packages (demo + labels modes)
#   ./scripts/setup_linux.sh --images        + PyTorch/timm (CUDA build if an NVIDIA driver is found, else CPU)
#   ./scripts/setup_linux.sh --bayes         + PyMC/ArviZ for the Bayesian model (--bayes)
#   ./scripts/setup_linux.sh --all           images + Bayesian
# Options:
#   --name NAME        environment name (default: olives-retina; remembered in .conda-env)
#   --install-conda    install Miniforge into ~/miniforge3 if no conda is found
#   --recreate         delete and rebuild the environment from scratch
#   --pip-torch        install PyTorch/timm from pip wheels instead of conda-forge
# HPC: build on a GPU node, or on a login node with  CONDA_OVERRIDE_CUDA=12.4 ./scripts/setup_linux.sh --images
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=conda_common.sh
source scripts/conda_common.sh
conda_setup linux "$@"
