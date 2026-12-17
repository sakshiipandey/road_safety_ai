# ROADGUARD AI (Version 1.0) — Local Launcher Script
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

$PythonExe = "python"
if (Test-Path "C:\Program Files\Python314\python.exe") {
    $PythonExe = "C:\Program Files\Python314\python.exe"
}

Write-Host "Starting ROADGUARD AI v1.0 Backend API on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
Start-Process -FilePath $PythonExe -ArgumentList "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000" -WorkingDirectory $PSScriptRoot

Write-Host "Starting ROADGUARD AI v1.0 Streamlit Command Center on http://localhost:8501 ..." -ForegroundColor Green
& $PythonExe -m streamlit run app.py
