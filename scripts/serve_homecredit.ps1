# Run from PowerShell with .\scripts\serve_homecredit.ps1
param([int]$Port = 8010)
$ErrorActionPreference = "Stop"
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $env:PYTHONPATH = "src"
    $env:CRIP_DATA_SOURCE = "real"
    $env:CRIP_RAW_DIR = "data/processed/homecredit_demo"
    $env:CRIP_ARTIFACTS_DIR = "artifacts/homecredit"
    $env:CRIP_REPORTS_DIR = "reports/homecredit"
    $env:OMP_NUM_THREADS = "1"
    $env:OPENBLAS_NUM_THREADS = "1"
    $env:CRIP_N_JOBS = "1"
    if (!(Test-Path "$env:CRIP_REPORTS_DIR/dashboard_data.json")) {
        throw "Missing local Home Credit dashboard report."
    }
    & .\.venv\Scripts\python.exe -m crip serve --host 127.0.0.1 --port $Port
} finally {
    Pop-Location
}
