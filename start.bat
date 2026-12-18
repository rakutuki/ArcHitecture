@echo off
rem Origin: own (ArcHitecture)
rem Start the OpenAI-compatible server on :8080.
setlocal EnableExtensions
cd /d "%~dp0"

rem --- venv ---
if not exist ".venv\Scripts\python.exe" (
  echo [start] creating .venv ...
  python -m venv .venv
  if errorlevel 1 (
    echo [start] ERROR: could not create .venv. Install Python 3.11+: winget install Python.Python.3.12
    exit /b 1
  )
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 (
    echo [start] ERROR: pip install failed.
    exit /b 1
  )
)

rem --- prerequisites ---
if not exist "config\architec.json" (
  echo [start] config\architec.json not found. Run download_model.bat first.
  exit /b 1
)
set "HAVE_ENGINE=0"
for %%E in (architec.exe architec-q4.exe architec-ds4.exe architec-m5.exe) do (
  if exist "bin\%%E" set "HAVE_ENGINE=1"
  if exist "build\%%E" set "HAVE_ENGINE=1"
)
if "%HAVE_ENGINE%"=="0" (
  echo [start] No engine binary ^(architec.exe / architec-q4.exe / architec-ds4.exe / architec-m5.exe^) found in bin\ or build\. Run build.bat first, or use the prebuilt ZIP.
  exit /b 1
)

rem --- oneAPI runtime ---
set "SETVARS="
if defined ONEAPI_ROOT if exist "%ONEAPI_ROOT%\setvars.bat" set "SETVARS=%ONEAPI_ROOT%\setvars.bat"
if not defined SETVARS if exist "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" set "SETVARS=C:\Program Files (x86)\Intel\oneAPI\setvars.bat"
if not defined SETVARS if exist "C:\Program Files\Intel\oneAPI\setvars.bat" set "SETVARS=C:\Program Files\Intel\oneAPI\setvars.bat"
if defined SETVARS call "%SETVARS%" intel64 >nul

set "ZES_ENABLE_SYSMAN=1"

echo [start] http://127.0.0.1:8080/v1
".venv\Scripts\python.exe" own\serve\server.py --engine architec --config config\architec.json --port 8080
exit /b %errorlevel%
