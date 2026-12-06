@echo off
rem Origin: own (ArcHitecture)
rem Build ArcHitecture-core offline with Intel oneAPI icx + Ninja + CMake.
rem Usage: build.bat [--test | --no-test]
setlocal EnableExtensions
cd /d "%~dp0"

set "RUN_TEST=0"
set "ASK_TEST=1"
if /i "%~1"=="--test" set "RUN_TEST=1"
if /i "%~1"=="--no-test" set "ASK_TEST=0"

rem --- 1. locate oneAPI setvars.bat ---
set "SETVARS="
if defined ONEAPI_ROOT if exist "%ONEAPI_ROOT%\setvars.bat" set "SETVARS=%ONEAPI_ROOT%\setvars.bat"
if not defined SETVARS if exist "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" set "SETVARS=C:\Program Files (x86)\Intel\oneAPI\setvars.bat"
if not defined SETVARS if exist "C:\Program Files\Intel\oneAPI\setvars.bat" set "SETVARS=C:\Program Files\Intel\oneAPI\setvars.bat"
if defined SETVARS (
  echo [build] oneAPI: %SETVARS%
  call "%SETVARS%" intel64 >nul
) else (
  echo [build] oneAPI setvars.bat not found; relying on the current PATH.
)

rem --- 2. check tools ---
set "MISSING=0"
where icx >nul 2>nul
if errorlevel 1 (
  echo [build] ERROR: icx not found. Install Intel oneAPI 2026 ^(DPC++/C++ Compiler^) from the Intel developer site.
  set "MISSING=1"
)
where cmake >nul 2>nul
if errorlevel 1 (
  echo [build] ERROR: cmake not found. Install: winget install Kitware.CMake
  set "MISSING=1"
)
where ninja >nul 2>nul
if errorlevel 1 (
  echo [build] ERROR: ninja not found. Install: winget install Ninja-build.Ninja
  set "MISSING=1"
)
if "%MISSING%"=="1" exit /b 1

rem --- 3. configure and build ---
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icx
if errorlevel 1 (
  echo [build] ERROR: CMake configure failed.
  exit /b 1
)
cmake --build build --parallel
if errorlevel 1 (
  echo [build] ERROR: build failed.
  exit /b 1
)
echo [build] OK: build\architec.exe

rem --- 4. optional tests ---
if "%RUN_TEST%"=="0" if "%ASK_TEST%"=="1" (
  set /p "ANS=[build] Run ctest now? [y/N]: "
  if /i "%ANS%"=="y" set "RUN_TEST=1"
)
if "%RUN_TEST%"=="1" (
  ctest --test-dir build --output-on-failure
  if errorlevel 1 (
    echo [build] ERROR: tests failed.
    exit /b 1
  )
  echo [build] tests passed.
)
exit /b 0
