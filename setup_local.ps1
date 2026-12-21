param(
    [string]$VenvDir = "$PSScriptRoot\.venv",
    [switch]$CpuOnly,
    [switch]$WithFoundationGit
)

$ErrorActionPreference = "Stop"

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " Setup Local Reprodutivel - Pipelines de Segmentacao" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# 1. Localizar Python 3.11 (ou instalar via winget em PC novo)
$PythonCmd = $null
$prevEAP = $ErrorActionPreference
$ErrorActionPreference = "Continue"
if (Get-Command py -ErrorAction SilentlyContinue) {
    $null = & py -3.11 --version 2>$null
    if ($LASTEXITCODE -eq 0) {
        $PythonCmd = @("py", "-3.11")
    }
}

if (-not $PythonCmd -and (Get-Command python -ErrorAction SilentlyContinue)) {
    $ver = & python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
    if ($LASTEXITCODE -eq 0 -and $ver -in @("3.10", "3.11", "3.12")) {
        $PythonCmd = @("python")
    }
}
$ErrorActionPreference = $prevEAP

if (-not $PythonCmd) {
    Write-Host "[INFO] Python 3.11 nao encontrado. Tentando instalar automaticamente via winget..." -ForegroundColor Yellow
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        winget install -e --id Python.Python.3.11 --scope user --accept-package-agreements --accept-source-agreements
        $PythonCmd = @("py", "-3.11")
    } else {
        throw "Python 3.11 nao encontrado e winget indisponivel. Instale Python 3.11 em https://www.python.org/downloads/"
    }
}

Write-Host "[1/5] Criando ambiente virtual em: $VenvDir" -ForegroundColor Green
if (-not (Test-Path "$VenvDir\Scripts\python.exe")) {
    if ($PythonCmd.Count -gt 1) {
        & $PythonCmd[0] $PythonCmd[1] -m venv $VenvDir
    } else {
        & $PythonCmd[0] -m venv $VenvDir
    }
}

$VenvPy = "$VenvDir\Scripts\python.exe"
& $VenvPy -m pip install --upgrade pip setuptools wheel

# 2. Detectar GPU NVIDIA (driver) e instalar PyTorch com CUDA 12.8 embutido
$HasNvidia = (-not $CpuOnly) -and ($null -ne (Get-Command nvidia-smi -ErrorAction SilentlyContinue))
if ($HasNvidia) {
    & nvidia-smi *> $null
    if ($LASTEXITCODE -ne 0) { $HasNvidia = $false }
}

if ($HasNvidia) {
    Write-Host "[2/5] GPU NVIDIA detectada! Instalando PyTorch 2.7.0 + CUDA 12.8 (DLLs embutidas)..." -ForegroundColor Green
    & $VenvPy -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
} else {
    Write-Host "[2/5] Modo CPU selecionado ou GPU NVIDIA nao detectada. Instalando PyTorch 2.7.0 (CPU)..." -ForegroundColor Yellow
    & $VenvPy -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cpu
}

# 3. Instalar dependencias cientificas e de visao computacional
$ReqFile = "$PSScriptRoot\requirements-local.txt"
Write-Host "[3/5] Instalando pacotes de $ReqFile..." -ForegroundColor Green
& $VenvPy -m pip install -r $ReqFile

# 4. (Opcional) Repositorios Git de Foundation Models
if ($WithFoundationGit) {
    Write-Host "[4/5] Instalando CONCH e Prov-GigaPath via Git..." -ForegroundColor Green
    & $VenvPy -m pip install "git+https://github.com/Mahmoodlab/CONCH.git@141cc09c7d4ff33d8eda562bd75169b457f71a62"
    & $VenvPy -m pip install "git+https://github.com/prov-gigapath/prov-gigapath.git@55431e04ff853a08f752a0ba42e6e9c48e60c776"
} else {
    Write-Host "[4/5] Pulando pacotes Git opcionais de Foundation Models (use -WithFoundationGit se precisar de CONCH/GigaPath)." -ForegroundColor DarkGray
}

# 5. Verificacao final do ambiente
Write-Host "[5/5] Validando instalacao..." -ForegroundColor Green
$VerifyCode = @'
import torch
import torchvision
import timm
import segmentation_models_pytorch as smp
import torch_uncertainty

gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
print(f"PyTorch: {torch.__version__} | CUDA disponivel: {torch.cuda.is_available()} | Dispositivo: {gpu_name}")
print(f"SMP: {smp.__version__} | timm: {timm.__version__}")
'@
& $VenvPy -c $VerifyCode

Write-Host ""
Write-Host "Ambiente configurado com sucesso!" -ForegroundColor Cyan
Write-Host "Para rodar localmente ( a partir da raiz do repositorio ):" -ForegroundColor Cyan
Write-Host "  .\pipelines_segmentacao\run_local.ps1 -m pipelines_segmentacao.src.main --task semantic" -ForegroundColor White
