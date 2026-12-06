@echo off
rem Origin: own (ArcHitecture)
rem Download ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF (IQ3_S, 2 shards) + mmproj, build the pack,
rem convert mmproj to Q8_0, generate the initial profile and config\architec.json.
rem Extra arguments are passed to tools\prepare_model.py.
setlocal EnableExtensions
cd /d "%~dp0"

set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"

if not exist "tools\prepare_model.py" (
  echo [download_model] ERROR: tools\prepare_model.py not found.
  exit /b 1
)
"%PY%" --version >nul 2>nul
if errorlevel 1 (
  echo [download_model] ERROR: Python 3.11+ not found. Run setup.bat, or: winget install Python.Python.3.12
  exit /b 1
)

echo [download_model] python: %PY%
"%PY%" tools\prepare_model.py %*
if errorlevel 1 (
  echo [download_model] ERROR: prepare_model.py failed.
  exit /b 1
)
echo [download_model] done. Next: start.bat
exit /b 0
