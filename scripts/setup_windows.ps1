# Set up the project in a conda environment on Windows 10/11 (PowerShell).
#   .\scripts\setup_windows.ps1                 core packages (demo + labels modes)
#   .\scripts\setup_windows.ps1 -Images         + PyTorch/timm (CUDA build if an NVIDIA driver is found, else CPU)
#   .\scripts\setup_windows.ps1 -Bayes          + PyMC/ArviZ for the Bayesian model (--bayes)
#   .\scripts\setup_windows.ps1 -All            images + Bayesian
# Options:
#   -EnvName NAME     environment name (default: olives-retina; remembered in .conda-env)
#   -InstallConda     install Miniforge with winget if no conda is found
#   -Recreate         delete and rebuild the environment from scratch
#   -PipTorch         install PyTorch/timm from pip wheels instead of conda-forge
# Works from a normal PowerShell window; no 'conda init' needed. Re-running updates the env.
# If scripts are blocked:  Set-ExecutionPolicy -Scope CurrentUser RemoteSigned   (or use setup_windows.bat)
param([switch]$Images, [switch]$Bayes, [switch]$All, [string]$EnvName = "",
      [switch]$InstallConda, [switch]$Recreate, [switch]$PipTorch)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
. (Join-Path $PSScriptRoot "conda_common.ps1")

if ($All) { $Images = $true; $Bayes = $true }
if ($PipTorch) { $Images = $true }
$name = if ($EnvName) { $EnvName } else { Get-EnvName }
if ($name -notmatch '^[A-Za-z0-9._-]+$') { Die "Environment name may use letters, digits, . _ - only: '$name'" }

$conda = Find-Conda
if (-not $conda) { if ($InstallConda) { $conda = Install-Miniforge } else { Show-NoCondaHelp } }
$installer = Find-Installer $conda
Say "Using $(& $conda --version) at $conda"
if ($installer -ne $conda) { Say "Solving with mamba" }

$prefix = Get-EnvPrefix $conda $name
if ($prefix -and $Recreate) {
    Say "Removing existing environment '$name'"
    Invoke-Checked $conda @("env", "remove", "-y", "-n", $name) "Could not remove '$name'."
    $prefix = $null
}
if ($prefix) {
    Say "Updating environment '$name' from environment.yml"
    Invoke-Checked $installer @("env", "update", "-n", $name, "-f", "environment.yml") "conda env update failed (try -Recreate)."
} else {
    Say "Creating environment '$name' from environment.yml (Python 3.11, conda-forge)"
    Invoke-Checked $installer @("env", "create", "-n", $name, "-f", "environment.yml") "conda env create failed."
}
$prefix = Get-EnvPrefix $conda $name
if (-not $prefix) { Die "Environment '$name' was not created." }
Enable-CondaEnv $prefix $name
$py = Join-Path $prefix "python.exe"

if ($Images) {
    if ($PipTorch) {
        Say "Installing PyTorch + timm with pip inside '$name'"
        Invoke-Checked $py @("-m", "pip", "install", "-r", "requirements-images.txt") "pip install of PyTorch failed."
    } else {
        if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
            Warn "No NVIDIA driver found: conda will pick the CPU build of PyTorch."
        }
        Say "Installing PyTorch + timm from conda-forge into '$name'"
        & $installer install -y -n $name -c conda-forge @script:ImagePkgs
        if ($LASTEXITCODE -ne 0) {
            Warn "conda-forge install failed; falling back to pip wheels."
            Invoke-Checked $py @("-m", "pip", "install", "-r", "requirements-images.txt") "pip install of PyTorch failed."
        }
    }
}
if ($Bayes) {
    Say "Installing PyMC + ArviZ into '$name'"
    Invoke-Checked $installer (@("install", "-y", "-n", $name, "-c", "conda-forge") + $script:BayesPkgs) "Installing PyMC failed."
}

Set-Content -Path ".conda-env" -Value $name -Encoding ascii
$ErrorActionPreference = "Continue"
& $py -m ipykernel install --user --name $name --display-name "Python ($name)" *> $null
$kernelOk = ($LASTEXITCODE -eq 0)
$ErrorActionPreference = "Stop"
if ($kernelOk) { Say "Jupyter kernel 'Python ($name)' registered for notebooks\walkthrough.ipynb" }

Say "Checking the environment"
$check = @'
import sys, importlib.util as u
core = ["numpy", "pandas", "scipy", "statsmodels", "sklearn", "matplotlib", "yaml", "requests", "openpyxl", "PIL", "pytest"]
missing = [m for m in core if u.find_spec(m) is None]
print("Python", sys.version.split()[0], "at", sys.executable)
print("Core packages:", "OK" if not missing else "MISSING " + ", ".join(missing))
if u.find_spec("torch"):
    import torch
    gpu = ("CUDA: " + torch.cuda.get_device_name(0)) if torch.cuda.is_available() else "CPU only"
    print("PyTorch", torch.__version__, "|", gpu, "| timm:", "yes" if u.find_spec("timm") else "no")
else:
    print("PyTorch: not installed (only needed for full mode; re-run setup with -Images)")
print("PyMC:", "yes" if u.find_spec("pymc") else "not installed (only needed for --bayes)")
sys.exit(1 if missing else 0)
'@
$tmp = Join-Path $env:TEMP "olives_check.py"
Set-Content -Path $tmp -Value $check -Encoding utf8
Invoke-Checked $py @($tmp) "Package check failed."
Remove-Item $tmp -ErrorAction SilentlyContinue

Write-Host ""
Say "Setup complete. Environment: $name  ($prefix)"
Write-Host "  .\scripts\run_windows.ps1 demo     # 1-minute test on synthetic data"
Write-Host "  .\scripts\run_windows.ps1 labels   # real OLIVES clinical data (6 MB)"
Write-Host "  .\scripts\run_windows.ps1 full     # + 34 GB of OCT images and embeddings"
Write-Host "  .\scripts\run_windows.ps1 test     # unit + smoke tests"
Write-Host "Working interactively instead (Miniforge Prompt):  conda activate $name"
