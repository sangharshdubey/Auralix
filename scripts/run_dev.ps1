# Auralix — One-command Windows launcher (runs backend + frontend in one terminal)

$repoRoot = Split-Path -Parent $PSScriptRoot
$pythonExe = Join-Path $repoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $pythonExe)) {
    Write-Error "Virtual environment not found. Run .\scripts\setup.ps1 first."
    exit 1
}

Set-Location $repoRoot
& $pythonExe "scripts\start.py" @args
