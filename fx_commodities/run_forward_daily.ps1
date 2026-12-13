# Daily forward paper-trading run (G-014). Registered as the Windows task "hypipe-forward-paper".
# Paper only: no orders, no keys. Logs to reports/forward/run.log (appended).
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$env:PYTHONPATH = "."
$env:DATA_ROOT = "./data_root"
$env:REPORTS_DIR = "./reports"
$py = Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"
$logDir = Join-Path $repo "reports\forward"
New-Item -ItemType Directory -Force $logDir | Out-Null
$log = Join-Path $logDir "run.log"
"=== $(Get-Date -Format o) ===" | Out-File -Append -Encoding utf8 $log
& $py -W ignore -m fx_commodities.paper_forward evolve/grids/G-014.json 2>&1 | Out-File -Append -Encoding utf8 $log
"exit=$LASTEXITCODE" | Out-File -Append -Encoding utf8 $log
exit $LASTEXITCODE
