# From the ML_BIRD project root, run: .\analysis_v2\quickstart.ps1
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $repo
$python = Join-Path $repo ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "Missing $python. Activate/create the project's .venv first."
}
& $python -m pip install matplotlib
if ($LASTEXITCODE -ne 0) { throw "matplotlib installation failed" }
& $python analysis_v2\analyze_existing.py
if ($LASTEXITCODE -ne 0) { throw "V1 summary failed" }
& $python analysis_v2\plot_results.py
if ($LASTEXITCODE -ne 0) { throw "V1 plots failed" }
Write-Host "Done! Open analysis_v2\results\figures\"
