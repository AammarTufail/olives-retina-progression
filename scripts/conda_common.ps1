# Shared conda helpers for setup_windows.ps1 and run_windows.ps1. Dot-sourced, not run.
#
# Environment name, in order of priority:
#   -EnvName NAME on the setup script  >  $env:OLIVES_ENV  >  the name saved in .conda-env  >  olives-retina

$script:DefaultEnv = "olives-retina"
$script:ImagePkgs = @("pytorch", "torchvision", "timm>=0.9.12", "huggingface_hub>=0.20", "safetensors>=0.4")
$script:BayesPkgs = @("pymc>=5.10", "arviz>=0.17")

function Say([string]$msg)  { Write-Host "==> $msg" -ForegroundColor Cyan }
function Warn([string]$msg) { Write-Host "[warn] $msg" -ForegroundColor Yellow }
function Die([string]$msg)  { Write-Host "[error] $msg" -ForegroundColor Red; exit 1 }

# Run a native command and stop on a non-zero exit code (PowerShell does not do this by itself).
function Invoke-Checked {
    param([string]$Exe, [string[]]$CmdArgs, [string]$OnError)
    & $Exe @CmdArgs
    if ($LASTEXITCODE -ne 0) { Die $OnError }
}

function Get-EnvName {
    if ($env:OLIVES_ENV) { return $env:OLIVES_ENV }
    if (Test-Path ".conda-env") {
        $n = (Get-Content ".conda-env" -TotalCount 1).Trim()
        if ($n) { return $n }
    }
    return $script:DefaultEnv
}

# Path of conda.exe / conda.bat, or $null.
function Find-Conda {
    $cands = @()
    if ($env:CONDA_EXE) { $cands += $env:CONDA_EXE }
    foreach ($n in "conda.exe", "conda.bat") {
        $c = Get-Command $n -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($c) { $cands += $c.Source }
    }
    foreach ($root in @($HOME, $env:LOCALAPPDATA, $env:ProgramData, "C:\")) {
        if (-not $root) { continue }
        foreach ($dist in "miniforge3", "mambaforge", "miniconda3", "anaconda3", "Miniforge3", "Miniconda3", "Anaconda3") {
            $cands += (Join-Path $root "$dist\Scripts\conda.exe")
            $cands += (Join-Path $root "$dist\condabin\conda.bat")
        }
    }
    foreach ($c in $cands) { if ($c -and (Test-Path $c)) { return $c } }
    return $null
}

# mamba solves faster when installed; otherwise conda (libmamba solver since conda 23.10).
function Find-Installer([string]$Conda) {
    $m = Get-Command "mamba.exe" -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($m) { return $m.Source }
    $sib = Join-Path (Split-Path $Conda) "mamba.exe"
    if (Test-Path $sib) { return $sib }
    return $Conda
}

# Folder of a named env, or $null. Handles paths with spaces and the "*" marker of the active env.
function Get-EnvPrefix([string]$Conda, [string]$Name) {
    # Windows PowerShell 5.1 turns native stderr into errors under "Stop"; relax it here.
    $ErrorActionPreference = "Continue"
    $lines = & $Conda env list 2>$null
    foreach ($line in $lines) {
        if ($line -match '^\s*#' -or -not $line.Trim()) { continue }
        if ($line -match '^(\S+)\s+\*?\s*(.+?)\s*$' -and $Matches[1] -eq $Name) { return $Matches[2] }
    }
    return $null
}

function Show-NoCondaHelp {
    Write-Host ""
    Write-Host "conda was not found. Install Miniforge (free, uses conda-forge by default):"
    Write-Host "  winget install --id CondaForge.Miniforge3 -e     (or re-run this script with -InstallConda)"
    Write-Host "  or the installer from https://github.com/conda-forge/miniforge"
    Write-Host "Anaconda or Miniconda also work. Then open a NEW PowerShell window and re-run this script."
    exit 1
}

function Install-Miniforge {
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        Die "winget is not available. Install Miniforge by hand from https://github.com/conda-forge/miniforge"
    }
    Say "Installing Miniforge with winget"
    & winget install --id CondaForge.Miniforge3 -e --accept-package-agreements --accept-source-agreements
    if ($LASTEXITCODE -ne 0) { Die "winget could not install Miniforge." }
    $c = Find-Conda
    if (-not $c) { Die "Miniforge installed but conda.exe was not found. Open a new PowerShell window and re-run." }
    return $c
}

# Lightweight activation: what 'conda activate' puts on PATH, so DLLs (MKL, PyTorch) load.
function Enable-CondaEnv([string]$Prefix, [string]$Name) {
    $parts = @($Prefix, "$Prefix\Library\mingw-w64\bin", "$Prefix\Library\usr\bin", "$Prefix\Library\bin", "$Prefix\Scripts", "$Prefix\bin")
    $env:PATH = ($parts -join ";") + ";" + $env:PATH
    $env:CONDA_PREFIX = $Prefix
    $env:CONDA_DEFAULT_ENV = $Name
}
