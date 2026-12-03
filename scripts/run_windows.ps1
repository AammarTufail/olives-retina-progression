# Run the pipeline in the project's conda environment on Windows.
#   .\scripts\run_windows.ps1 [demo|labels|full|inspect|test] [extra args for run_pipeline.py / pytest]
#   .\scripts\run_windows.ps1 demo
#   .\scripts\run_windows.ps1 labels --bayes
#   .\scripts\run_windows.ps1 full --yes
# Uses the environment named in .conda-env (written by setup), or $env:OLIVES_ENV if set.
param([string]$Mode = "demo", [Parameter(ValueFromRemainingArguments = $true)] [string[]]$Rest)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
. (Join-Path $PSScriptRoot "conda_common.ps1")
if (-not $Rest) { $Rest = @() }

$name = Get-EnvName
$conda = Find-Conda
if (-not $conda) { Show-NoCondaHelp }
$prefix = Get-EnvPrefix $conda $name
if (-not $prefix) { Die "Conda environment '$name' not found. Run .\scripts\setup_windows.ps1 first." }
$py = Join-Path $prefix "python.exe"
if (-not (Test-Path $py)) { Die "No Python in $prefix. Re-run .\scripts\setup_windows.ps1 -Recreate." }
Enable-CondaEnv $prefix $name
$env:PYTHONUTF8 = "1"            # avoid encoding errors in the Windows console
$env:KMP_DUPLICATE_LIB_OK = "TRUE"  # MKL + PyTorch OpenMP clash on some Windows installs

switch ($Mode) {
    "test"    { & $py -m pytest -q @Rest; exit $LASTEXITCODE }
    "inspect" { & $py run_pipeline.py --mode labels --inspect @Rest; exit $LASTEXITCODE }
    { $_ -in "demo", "labels", "full" } {
        & $py run_pipeline.py --mode $Mode @Rest
        $code = $LASTEXITCODE
        $report = if ($Mode -eq "demo") { "results\demo\report.html" } else { "results\report.html" }
        if ($code -eq 0 -and (Test-Path $report)) { Start-Process $report }
        exit $code
    }
    default { Die "Unknown mode '$Mode'. Use demo | labels | full | inspect | test." }
}
