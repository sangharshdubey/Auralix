# Auralix — One-shot Windows Setup Script
# Run from repo root: powershell -ExecutionPolicy Bypass -File scripts/setup.ps1

$ErrorActionPreference = "Stop"

Write-Host "[1/5] Creating Python virtual environment (.venv)..." -ForegroundColor Cyan
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    python -m venv .venv
}

Write-Host "[2/5] Installing CUDA PyTorch (RTX 2050 / cu126) + pinned Demucs + API + dev deps..." -ForegroundColor Cyan
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install "torch==2.6.0+cu126" "torchaudio==2.6.0+cu126" --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -e ".[api,dev]"
.\.venv\Scripts\python.exe -m pip install "demucs==4.0.1"

Write-Host "[3/5] Downloading & verifying MIT KEMAR SOFA HRTF dataset..." -ForegroundColor Cyan
.\.venv\Scripts\python.exe scripts/download_hrtf.py

Write-Host "[4/5] Installing frontend npm dependencies..." -ForegroundColor Cyan
Push-Location web
npm install
New-Item -ItemType Directory -Force -Path public/mediapipe/wasm | Out-Null
Copy-Item node_modules/@mediapipe/tasks-vision/wasm/vision_wasm_* public/mediapipe/wasm/ -Force
Pop-Location

Write-Host "[5/5] Setup complete! Start both servers with: .\scripts\run_dev.ps1" -ForegroundColor Green
