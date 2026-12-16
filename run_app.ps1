# One-command launcher for Antigravity IDE / Windows PowerShell terminal
$ErrorActionPreference = "Stop"
$venvUvicorn = Join-Path $PSScriptRoot ".venv\Scripts\uvicorn.exe"
$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $venvPython)) {
    Write-Host "Virtual environment .venv belum ada. Membuat .venv dan menginstal dependensi..." -ForegroundColor Yellow
    python -m venv .venv
    & $venvPython -m pip install -r requirements.txt
}

if (-not (Test-Path (Join-Path $PSScriptRoot "models\svm_model.joblib"))) {
    Write-Host "Model SVM belum ditemukan. Menjalankan demo training lokal..." -ForegroundColor Yellow
    & $venvPython ml\train_local_demo.py --seed-demo
}

Write-Host "Menjalankan SVM AI Image Detector di http://127.0.0.1:8000 ..." -ForegroundColor Cyan
& $venvUvicorn app:app --host 127.0.0.1 --port 8000 --reload
