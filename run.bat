@echo off
title Auralix — 3D Spatial Audio Engine
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] .venv not found. Run: powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
    pause
    exit /b 1
)

".venv\Scripts\python.exe" scripts\start.py %*
