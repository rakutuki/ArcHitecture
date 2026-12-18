@echo off
rem Origin: own (ArcHitecture)
rem Build ArcHitecture-core offline with Intel oneAPI icx + Ninja + CMake.
rem Usage: build.bat [--preset generic-x86_64-v3 | --preset zen5-b70-native] [--test | --no-test]
rem   generic-x86_64-v3 (default): ArcHitecture-H, any x86-64-v3 CPU (AVX2/FMA/F16C) + Intel Arc Pro B70/B65 32 GB;
rem                                AVX-512 / AVX-VNNI kernels are selected at run time (CPUID/XCR0).
rem   zen5-b70-native:             AMD Zen 5 native (-march=native, AVX-512 everywhere) + Arc Pro B70.
setlocal EnableExtensions
cd /d "%~dp0"

set "RUN_TEST=0"
set "ASK_TEST=1"
set "CPU_TARGET=generic-x86_64-v3"
set "BUILD_DIR=build"
:parse_args
if "%~1"=="" goto args_done
if /i "%~1"=="--test" set "RUN_TEST=1"
if /i "%~1"=="--no-test" set "ASK_TEST=0"
if /i "%~1"=="--preset" (
  set "CPU_TARGET=%~2"
  shift
)
shift
goto parse_args
:args_done
if /i "%CPU_TARGET%"=="generic-x86_64-v3" set "BUILD_DIR=build"
if /i "%CPU_TARGET%"=="zen5-b70-native" set "BUILD_DIR=build-zen5"
if /i not "%CPU_TARGET%"=="generic-x86_64-v3" if /i not "%CPU_TARGET%"=="zen5-b70-native" (
  echo [build] ERROR: unknown --preset "%CPU_TARGET%" ^(use generic-x86_64-v3 or zen5-b70-native^).
  exit /b 1
)
echo [build] preset: %CPU_TARGET%  ^(build dir: %BUILD_DIR%^)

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
cmake -S . -B %BUILD_DIR% -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icx -DARCHI_CPU_TARGET=%CPU_TARGET%
if errorlevel 1 (
  echo [build] ERROR: CMake configure failed.
  exit /b 1
)
cmake --build %BUILD_DIR% --parallel
if errorlevel 1 (
  echo [build] ERROR: build failed.
  exit /b 1
)
echo [build] OK: %BUILD_DIR%\architec.exe ^(plus architec-q4.exe / architec-ds4.exe / architec-m5.exe / architec-launcher.exe^)

rem --- 4. optional tests ---
if "%RUN_TEST%"=="0" if "%ASK_TEST%"=="1" (
  set /p "ANS=[build] Run ctest now? [y/N]: "
  if /i "%ANS%"=="y" set "RUN_TEST=1"
)
if "%RUN_TEST%"=="1" (
  ctest --test-dir %BUILD_DIR% --output-on-failure
  if errorlevel 1 (
    echo [build] ERROR: tests failed.
    exit /b 1
  )
  echo [build] tests passed.
)
exit /b 0
