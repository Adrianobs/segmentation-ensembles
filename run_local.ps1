$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPy)) {
    throw "Ambiente virtual nao encontrado em '$VenvPy'. Execute primeiro: .\pipelines_segmentacao\setup_local.ps1"
}

Push-Location $RepoRoot
try {
    & $VenvPy @args
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
