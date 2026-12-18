@echo off
rem Origin: own (ArcHitecture)
rem Download one of 6 models (ud-iq4-xs / iq3-s / gyro-m / qwen4-35b-a3b / qwen4-35b-a3b-iq4-xs / m5-nano) + mmproj (except text-only m5-nano), build the pack,
rem convert mmproj to Q8_0, generate the initial profile and config\architec.json.
rem With arguments: passed as-is to tools\prepare_model.py (e.g. --model gyro-m).
rem Without arguments: print the model catalog and ask which model to prepare (Enter = auto).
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
if not "%~1"=="" (
  "%PY%" tools\prepare_model.py %*
  goto :after
)

"%PY%" tools\prepare_model.py --list-models
echo.
echo Select a model:
echo   [1] ud-iq4-xs     (64 GB RAM / 32 GB VRAM, highest quality)
echo   [2] iq3-s         (64 GB RAM / 32 GB VRAM, fast)
echo   [3] gyro-m        (32 GB RAM / 32 GB VRAM, ArcHitecture-L)
echo   [4] qwen4-35b-a3b        (32 GB RAM / 10+ GB VRAM, ArcHitecture-F)
echo   [5] qwen4-35b-a3b-iq4-xs (32 GB UMA / Core Ultra 200V, ArcHitecture-Small)
echo   [6] m5-nano              (64 GB RAM [13-26 GB used] / 32 GB VRAM, ArcHitecture-M5, text-only, ~55.8 GiB)
echo                            License: Mistral 5 Ecosystem Open-Weight License (separate license if rev ^> $1B or MaaS)
echo   [A] auto [default]
set "MODEL_CHOICE=auto"
set "EXTRA_FLAGS="
set "ANSWER="
set /p "ANSWER=Choice [1/2/3/4/5/6/A, Enter = auto]: "
if "%ANSWER%"=="1" set "MODEL_CHOICE=ud-iq4-xs"
if "%ANSWER%"=="2" set "MODEL_CHOICE=iq3-s"
if "%ANSWER%"=="3" set "MODEL_CHOICE=gyro-m"
if "%ANSWER%"=="4" set "MODEL_CHOICE=qwen4-35b-a3b"
if "%ANSWER%"=="5" (
  set "MODEL_CHOICE=qwen4-35b-a3b-iq4-xs"
  set "EXTRA_FLAGS=--gpu-preset arc-140v-uma-32gb"
)
if "%ANSWER%"=="6" set "MODEL_CHOICE=m5-nano"
echo [download_model] model: %MODEL_CHOICE% %EXTRA_FLAGS%
"%PY%" tools\prepare_model.py --model %MODEL_CHOICE% %EXTRA_FLAGS%

:after
if errorlevel 1 (
  echo [download_model] ERROR: prepare_model.py failed.
  exit /b 1
)
echo [download_model] done. Next: start.bat
exit /b 0
