# shellcheck shell=bash
# Shared conda helpers for setup_*.sh and run_*.sh (macOS + Linux). Sourced, not run.
#
# Environment name, in order of priority:
#   --name NAME on the setup script  >  $OLIVES_ENV  >  the name saved in .conda-env  >  olives-retina

DEFAULT_ENV="olives-retina"
IMAGE_PKGS=(pytorch torchvision "timm>=0.9.12" "huggingface_hub>=0.20" "safetensors>=0.4" "transformers>=4.56" "peft>=0.13")
BAYES_PKGS=("pymc>=5.10" "arviz>=0.17" "nutpie>=0.13")

say()  { printf '\033[1m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[33m[warn]\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[31m[error]\033[0m %s\n' "$*" >&2; exit 1; }

env_name() {
  if [ -n "${OLIVES_ENV:-}" ]; then echo "$OLIVES_ENV"
  elif [ -s .conda-env ]; then head -n1 .conda-env | tr -d '[:space:]'
  else echo "$DEFAULT_ENV"; fi
}

# Path of a working conda executable (conda, or mamba/micromamba-compatible conda), or fail.
find_conda() {
  local c
  for c in "${CONDA_EXE:-}" \
           "$(command -v conda 2>/dev/null || true)" \
           "$HOME/miniforge3/bin/conda" "$HOME/mambaforge/bin/conda" \
           "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda" \
           "/opt/homebrew/Caskroom/miniforge/base/bin/conda" \
           "/usr/local/Caskroom/miniforge/base/bin/conda" \
           "/opt/miniforge3/bin/conda" "/opt/conda/bin/conda"; do
    if [ -n "$c" ] && [ -x "$c" ]; then echo "$c"; return 0; fi
  done
  return 1
}

# mamba solves faster when it is installed; otherwise conda (which uses the libmamba solver since 23.10).
find_installer() {
  local m
  m="$(command -v mamba 2>/dev/null || true)"
  [ -z "$m" ] && [ -x "$(dirname "$1")/mamba" ] && m="$(dirname "$1")/mamba"
  if [ -n "$m" ]; then echo "$m"; else echo "$1"; fi
}

# Prefix (folder) of a named env, empty if it does not exist.
env_prefix() {
  { "$1" env list 2>/dev/null || true; } | awk -v n="$2" '$1 == n { print $NF; exit }'
}

no_conda_help() {
  cat >&2 <<EOF

conda was not found. Install Miniforge (free, uses conda-forge by default):
  macOS:  brew install --cask miniforge        (or re-run this script with --install-conda)
  Linux:  re-run this script with --install-conda, or see https://github.com/conda-forge/miniforge
  HPC:    module load miniforge3   (or anaconda/miniconda, name depends on the cluster)
Then open a NEW terminal (or run: conda init "\$(basename "\$SHELL")") and re-run this script.
EOF
  exit 1
}

install_miniforge() {
  local os arch url tmp
  case "$(uname -s)" in Darwin) os=MacOSX ;; Linux) os=Linux ;; *) die "Unsupported OS for automatic install." ;; esac
  arch="$(uname -m)"
  url="https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-${os}-${arch}.sh"
  [ -e "$HOME/miniforge3" ] && die "$HOME/miniforge3 already exists but has no working conda. Remove it or install conda by hand."
  tmp="$(mktemp -t miniforge.XXXXXX).sh"
  say "Downloading Miniforge for ${os}-${arch}" >&2
  curl -fL --retry 3 -o "$tmp" "$url" || die "Download failed: $url"
  say "Installing Miniforge into $HOME/miniforge3 (no changes to your shell config)" >&2
  bash "$tmp" -b -p "$HOME/miniforge3" >&2 || die "Miniforge installer failed."
  rm -f "$tmp"
  echo "$HOME/miniforge3/bin/conda"
}

# conda_setup <platform: mac|linux> [args...]
conda_setup() {
  local platform="$1"; shift
  local name="" images=0 bayes=0 install_conda=0 recreate=0 pip_torch=0
  while [ $# -gt 0 ]; do
    case "$1" in
      --images) images=1 ;;
      --bayes) bayes=1 ;;
      --all) images=1; bayes=1 ;;
      --name) shift; name="${1:-}"; [ -n "$name" ] || die "--name needs a value" ;;
      --name=*) name="${1#--name=}" ;;
      --install-conda) install_conda=1 ;;
      --recreate) recreate=1 ;;
      --pip-torch) pip_torch=1; images=1 ;;
      -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
      *) die "Unknown option: $1 (use --help)" ;;
    esac
    shift
  done
  [ -n "$name" ] || name="$(env_name)"
  case "$name" in *[!A-Za-z0-9._-]*|"") die "Environment name may use letters, digits, . _ - only: '$name'" ;; esac

  local conda installer prefix py
  if ! conda="$(find_conda)"; then
    if [ "$install_conda" = 1 ]; then conda="$(install_miniforge)" || exit 1; else no_conda_help; fi
  fi
  installer="$(find_installer "$conda")"
  say "Using $("$conda" --version) at $conda  ($(uname -s) $(uname -m))"
  [ "$installer" != "$conda" ] && say "Solving with $(basename "$installer")"

  prefix="$(env_prefix "$conda" "$name")"
  if [ -n "$prefix" ] && [ "$recreate" = 1 ]; then
    say "Removing existing environment '$name'"
    "$conda" env remove -y -n "$name" || die "Could not remove '$name'."
    prefix=""
  fi
  if [ -n "$prefix" ]; then
    say "Updating environment '$name' from environment.yml"
    "$installer" env update -n "$name" -f environment.yml || die "conda env update failed (try --recreate)."
  else
    say "Creating environment '$name' from environment.yml (Python 3.11, conda-forge)"
    "$installer" env create -n "$name" -f environment.yml || die "conda env create failed."
  fi
  prefix="$(env_prefix "$conda" "$name")"
  [ -n "$prefix" ] || die "Environment '$name' was not created."
  py="$prefix/bin/python"
  # keep later installs into this env on the same platform (e.g. osx-arm64 despite a global osx-64 .condarc)
  [ -n "${CONDA_SUBDIR:-}" ] && "$conda" config --file "$prefix/.condarc" --set subdir "$CONDA_SUBDIR" >/dev/null 2>&1 || true

  if [ "$images" = 1 ]; then
    if [ "$pip_torch" = 1 ]; then
      say "Installing PyTorch + timm with pip inside '$name'"
      "$py" -m pip install -r requirements-images.txt || die "pip install of PyTorch failed."
    else
      if [ "$platform" = linux ] && ! command -v nvidia-smi >/dev/null 2>&1 && [ -z "${CONDA_OVERRIDE_CUDA:-}" ]; then
        warn "No NVIDIA driver found: conda will pick the CPU build of PyTorch."
        warn "On an HPC login node without a GPU, set e.g. CONDA_OVERRIDE_CUDA=12.4 to get the CUDA build."
      fi
      say "Installing PyTorch + timm from conda-forge into '$name'"
      if ! "$installer" install -y -n "$name" --override-channels -c conda-forge "${IMAGE_PKGS[@]}"; then
        warn "conda-forge install failed; falling back to pip wheels."
        "$py" -m pip install -r requirements-images.txt || die "pip install of PyTorch failed."
      fi
    fi
  fi
  if [ "$bayes" = 1 ]; then
    say "Installing PyMC + ArviZ into '$name'"
    "$installer" install -y -n "$name" --override-channels -c conda-forge "${BAYES_PKGS[@]}" || die "Installing PyMC failed."
  fi

  echo "$name" > .conda-env
  "$py" -m ipykernel install --user --name "$name" --display-name "Python ($name)" >/dev/null 2>&1 \
    && say "Jupyter kernel 'Python ($name)' registered for notebooks/walkthrough.ipynb" || true

  say "Checking the environment"
  "$py" - <<'PY' || die "Package check failed."
import sys, importlib.util as u
core = ["numpy", "pandas", "scipy", "statsmodels", "sklearn", "matplotlib", "yaml", "requests", "openpyxl", "PIL", "pytest"]
missing = [m for m in core if u.find_spec(m) is None]
print("Python", sys.version.split()[0], "at", sys.executable)
print("Core packages:", "OK" if not missing else "MISSING " + ", ".join(missing))
if u.find_spec("torch"):
    import torch
    gpu = "Apple GPU (MPS)" if torch.backends.mps.is_available() else (
          "CUDA: " + torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only")
    print("PyTorch", torch.__version__, "|", gpu, "| timm:", "yes" if u.find_spec("timm") else "no")
else:
    print("PyTorch: not installed (only needed for --mode full; re-run setup with --images)")
print("PyMC:", "yes" if u.find_spec("pymc") else "not installed (only needed for --bayes)")
sys.exit(1 if missing else 0)
PY

  echo
  say "Setup complete. Environment: $name  ($prefix)"
  echo "  ./scripts/run_${platform}.sh demo     # 1-minute test on synthetic data"
  echo "  ./scripts/run_${platform}.sh labels   # real OLIVES clinical data (6 MB)"
  echo "  ./scripts/run_${platform}.sh full     # + 34 GB of OCT images and embeddings"
  echo "  ./scripts/run_${platform}.sh test     # unit + smoke tests"
  echo "Working interactively instead:  conda activate $name && python run_pipeline.py --mode demo"
}

# conda_run <platform: mac|linux> [mode] [extra args...]
conda_run() {
  local platform="$1"; shift
  local mode="${1:-demo}"; [ $# -gt 0 ] && shift
  local name conda prefix py report
  name="$(env_name)"
  conda="$(find_conda)" || no_conda_help
  prefix="$(env_prefix "$conda" "$name")"
  [ -n "$prefix" ] || die "Conda environment '$name' not found. Run ./scripts/setup_${platform}.sh first."
  py="$prefix/bin/python"
  [ -x "$py" ] || die "No Python in $prefix. Re-run ./scripts/setup_${platform}.sh --recreate."

  # Lightweight activation: the env's tools first on PATH (keeps stdin, so download prompts work).
  export CONDA_PREFIX="$prefix" CONDA_DEFAULT_ENV="$name" PATH="$prefix/bin:$PATH"
  [ "$platform" = mac ] && export PYTORCH_ENABLE_MPS_FALLBACK=1   # CPU fallback for ops MPS lacks

  case "$mode" in
    test)    exec "$py" -m pytest -q "$@" ;;
    inspect) exec "$py" run_pipeline.py --mode labels --inspect "$@" ;;
    demo|labels|full)
      "$py" run_pipeline.py --mode "$mode" "$@"
      report="results/report.html"; [ "$mode" = demo ] && report="results/demo/report.html"
      if [ -f "$report" ]; then
        if [ "$platform" = mac ]; then open "$report" || true
        elif [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ] && command -v xdg-open >/dev/null 2>&1; then xdg-open "$report" >/dev/null 2>&1 || true
        else say "Report: $report"; fi
      fi ;;
    *) die "Unknown mode '$mode'. Use demo | labels | full | inspect | test." ;;
  esac
}
