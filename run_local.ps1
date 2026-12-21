$ErrorActionPreference = "Stop"

$RepoRoot = $PSScriptRoot
$VenvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPy)) {
    throw "Ambiente virtual nao encontrado em '$VenvPy'. Execute primeiro: .\setup_local.ps1"
}

Push-Location $RepoRoot
try {
    & $VenvPy @args
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
