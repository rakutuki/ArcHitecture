@echo off
rem Origin: own (ArcHitecture)
rem One-stop setup wizard: diagnose, venv, build (skipped if bin\architec.exe exists), model.
rem Flags: --check-only  --skip-build  --skip-model  --yes
setlocal EnableExtensions
cd /d "%~dp0"

set "CHECK_ONLY=0"
set "SKIP_BUILD=0"
set "SKIP_MODEL=0"
set "YES=0"
:parse
if "%~1"=="" goto parsed
if /i "%~1"=="--check-only" set "CHECK_ONLY=1"
if /i "%~1"=="--skip-build" set "SKIP_BUILD=1"
if /i "%~1"=="--skip-model" set "SKIP_MODEL=1"
if /i "%~1"=="--yes" set "YES=1"
shift
goto parse
:parsed

echo ===== ArcHitecture-core setup =====
echo.
echo [1/5] Environment check
ver
set "NEED_PY=0"
set "NEED_CMAKE=0"
set "NEED_NINJA=0"
set "NEED_ICX=0"
set "HAVE_BIN=0"
if exist "bin\architec.exe" set "HAVE_BIN=1"

echo CPU: %PROCESSOR_IDENTIFIER%

python -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3, 11) else 1)" >nul 2>nul
if errorlevel 1 (
  echo Python 3.11+ : MISSING
  set "NEED_PY=1"
) else (
  echo Python 3.11+ : OK
)

rem oneAPI is needed to build only
set "SETVARS="
if defined ONEAPI_ROOT if exist "%ONEAPI_ROOT%\setvars.bat" set "SETVARS=%ONEAPI_ROOT%\setvars.bat"
if not defined SETVARS if exist "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" set "SETVARS=C:\Program Files (x86)\Intel\oneAPI\setvars.bat"
if not defined SETVARS if exist "C:\Program Files\Intel\oneAPI\setvars.bat" set "SETVARS=C:\Program Files\Intel\oneAPI\setvars.bat"
if defined SETVARS call "%SETVARS%" intel64 >nul

where cmake >nul 2>nul
if errorlevel 1 (
  echo CMake        : MISSING
  set "NEED_CMAKE=1"
) else (
  echo CMake        : OK
)
where ninja >nul 2>nul
if errorlevel 1 (
  echo Ninja        : MISSING
  set "NEED_NINJA=1"
) else (
  echo Ninja        : OK
)
where icx >nul 2>nul
if errorlevel 1 (
  echo Intel icx    : MISSING
  set "NEED_ICX=1"
) else (
  echo Intel icx    : OK
)
if "%HAVE_BIN%"=="1" (
  echo bin\architec.exe : present ^(build is not required^)
) else (
  echo bin\architec.exe : not present
)

for /f %%F in ('powershell -NoProfile -Command "[math]::Floor((Get-PSDrive -Name (Get-Location).Drive.Name).Free/1GB)"') do set "FREE_GB=%%F"
echo Free disk    : %FREE_GB% GB ^(downloads ~85 GB + pack expansion ~52 GB; ~140 GB recommended^)
if defined FREE_GB if %FREE_GB% LSS 140 echo WARNING: less than 140 GB free ^(~140 GB recommended^).

if "%CHECK_ONLY%"=="1" (
  echo.
  echo Check only: no changes made.
  exit /b 0
)

rem --- install missing tools via winget ---
if "%NEED_PY%"=="1" call :winget "Python 3.12" Python.Python.3.12
if "%NEED_CMAKE%"=="1" if "%SKIP_BUILD%"=="0" if "%HAVE_BIN%"=="0" call :winget "CMake" Kitware.CMake
if "%NEED_NINJA%"=="1" if "%SKIP_BUILD%"=="0" if "%HAVE_BIN%"=="0" call :winget "Ninja" Ninja-build.Ninja
if "%NEED_ICX%"=="1" if "%SKIP_BUILD%"=="0" if "%HAVE_BIN%"=="0" echo Intel oneAPI 2026 ^(icx^) must be installed manually from the Intel developer site.

echo.
echo [2/5] Python venv
python -c "import sys" >nul 2>nul
if errorlevel 1 (
  echo ERROR: Python is not available. Install Python 3.11+ ^(winget install Python.Python.3.12^), reopen the terminal and rerun setup.bat.
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" python -m venv .venv
if errorlevel 1 (
  echo ERROR: venv creation failed.
  exit /b 1
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
  echo ERROR: pip install failed.
  exit /b 1
)

echo.
echo [3/5] Binary
if "%HAVE_BIN%"=="1" (
  echo bin\architec.exe found: build skipped.
) else if "%SKIP_BUILD%"=="1" (
  echo --skip-build: build skipped.
) else (
  call build.bat --no-test
  if errorlevel 1 (
    echo ERROR: build failed. Fix the messages above and rerun setup.bat.
    exit /b 1
  )
)

echo.
echo [4/5] Model
if "%SKIP_MODEL%"=="1" (
  echo --skip-model: model step skipped.
) else if exist "config\architec.json" (
  echo config\architec.json exists: model step skipped. Delete it to prepare again.
) else (
  if "%YES%"=="0" (
    set /p "ANS=Download a Qwen3.8-Flash-Next model pack now (UD-IQ4_XS / IQ3_S / Gyro-M, ~84-94 GB)? [y/N]: "
    if /i not "%ANS%"=="y" goto skipmodel
    call download_model.bat
  ) else (
    call download_model.bat --model auto
  )
  if errorlevel 1 (
    echo ERROR: model preparation failed.
    exit /b 1
  )
)
:skipmodel

echo.
echo [5/5] Summary
if exist "config\architec.json" (echo config\architec.json : OK) else (echo config\architec.json : missing - run download_model.bat)
if exist "bin\architec.exe" (echo engine             : bin\architec.exe) else if exist "build\architec.exe" (echo engine             : build\architec.exe) else (echo engine             : missing - run build.bat)
echo.
echo Next: start.bat   ^(API: http://127.0.0.1:8080/v1^)
exit /b 0

:winget
echo %~1 is missing. Install command: winget install %~2
if "%YES%"=="1" (
  winget install -e --id %~2
  exit /b 0
)
set /p "ANS=Install %~1 now? [y/N]: "
if /i "%ANS%"=="y" winget install -e --id %~2
exit /b 0
