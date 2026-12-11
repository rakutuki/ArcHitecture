<!-- Origin: own (ArcHitecture) -->
# Build Guide

ArcHitecture-core is self-contained and dual-licensed (`LGPL-3.0-or-later AND MIT`, see `LICENSE`). It builds fully offline: no network access, `FetchContent` or `third_party/` is involved. Reference build: ~91.8 s for `architec.exe` (`generic-x86_64-v3`) on Windows 11 24H2 with an AMD Zen 5 16C/32T CPU, Intel oneAPI 2026 `icx` and Ninja.

## Prerequisites

- Windows 11 24H2
- Intel oneAPI 2026 (DPC++/C++ compiler `icx`). Download: Intel oneAPI Base Toolkit from the Intel developer site.
- CMake 3.24 or newer and Ninja: `winget install Kitware.CMake` and `winget install Ninja-build.Ninja`
- Python 3.11 or newer (serve layer, model tools, and audit scripts)

## One-step build

```bat
build.bat
build.bat --test
build.bat --preset zen5-b70-native
```

`build.bat` finds `setvars.bat` (`%ONEAPI_ROOT%`, then `C:\Program Files (x86)\Intel\oneAPI`, then `C:\Program Files\Intel\oneAPI`), checks `icx`, `cmake` and `ninja`, then configures and builds into `build\`. With `--test` it also runs `ctest`; with `--no-test` it skips the prompt and the tests (`setup.bat` uses this). It exits with code 1 and prints install hints if a tool is missing.

## ArcHitecture-H: CPU target presets

`ArcHitecture-H` is the generic build: any x86-64-v3 CPU (AVX2 + FMA + F16C: Intel Haswell and later, AMD Zen 1 and later, Intel Core Ultra) together with Intel Arc Pro B70 / B65 (32 GB) or — for `ArcHitecture-F` (`architec-q4.exe`) — 10–12 GB Xe2 GPUs (Arc B570 / B580). The CMake cache variable `ARCHI_CPU_TARGET` selects the CPU target:

| `ARCHI_CPU_TARGET` | Host flags | `build.bat` | Build dir |
|---|---|---|---|
| `generic-x86_64-v3` (default) | `-march=x86-64-v3` only (no `-march=native`, no `-mavx512*` outside the dedicated AVX-512 translation units) | `build.bat` or `build.bat --preset generic-x86_64-v3` | `build\` |
| `zen5-b70-native` | `-march=native` (AVX-512 everywhere) | `build.bat --preset zen5-b70-native` | `build-zen5\` |

The same two targets, each with and without tests, are in `CMakePresets.json` (`generic-x86_64-v3`, `generic-x86_64-v3-release`, `zen5-b70-native`, `zen5-b70-native-release`):

```bat
cmake --preset generic-x86_64-v3-release
cmake --build --preset generic-x86_64-v3-release
```

In the generic build, AVX-512 code lives only in dedicated translation units (`expert.cpp`, `iq_avx512.cpp`, `tq_avx512.cpp`, `pinned_copy_avx512.cpp`, `vision_kernels_avx512.cpp`) and is invoked only after a run-time CPUID/XCR0 check. `architec-vision` picks one of three tiers at start-up (`isa=avx512`, `avxvnni` or `avx2`). Set `ARCHI_FORCE_AVX2=1` to force AVX2 paths, or `ARCHI_NO_AVXVNNI=1` to drop AVX-VNNI. `python tools\audit_avx512_isa.py --build-dir build` verifies that no other object file (including `architec-q4` objects) contains any AVX-512 instruction.

### Intel Arc Pro B65 (32 GB)

The Arc Pro B65 (BMG-G31, 20 Xe2 cores) is supported by design: B70-specific fixed start-up answers are applied only to a device whose name matches B70, so B65 takes the dynamic-probe path and compute-unit auto-scaling (`--expert-cache auto`, `fill_rows`). `ARCHI_FORCE_GENERIC_GPU=1` exercises the same dynamic-probe path on a B70. **There is no B65 test hardware yet: community test reports are welcome.**

## Manual build

From a oneAPI-initialized shell (after `setvars.bat`):

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icx -DARCHI_CPU_TARGET=generic-x86_64-v3
cmake --build build --parallel
```

Outputs include:
- `architec.exe` (`architec-core-1.5.0`, ~28.52 MiB): `Qwen3.8-Flash-Next` (`UD-IQ4_XS` / `IQ3_S` / `Gyro-M`)
- `architec-q4.exe` (`architec-q4-1.5.0`, ~29.14 MiB): `Qwen4-35B-A3B` (`ArcHitecture-F` / `F-loop`, built when `ARCHI_BUILD_Q4=ON`)
- `architec-vision.exe` (`architec-vision-core-1.3.0`, ~298.0 KiB): pure-CPU Vision runner (0 GPU DLLs, 0 resident VRAM)
- `architec-launcher.exe` (`architec-launcher-1.3.0`, ~0.87 MiB): pure C++20 + Win32 GUI launcher (0 external/GPU DLLs)

CMake options: `ARCHI_CPU_TARGET` (`generic-x86_64-v3` default, or `zen5-b70-native`), `ARCHI_BUILD_Q4` (default ON), `ARCHI_BUILD_TESTS` (default ON), `ARCHI_BUILD_LAUNCHER` (default ON on Windows), `ARCHI_WERROR` (default OFF).

## Tests

```bat
ctest --test-dir build --output-on-failure
python -m pytest
```

The self-contained CTest suite has 43 tests covering `architec`, `architec-q4`, `architec-vision`, and `architec-launcher` (including `archi_zero_deps_test`, `archi_q4_core_test`, `archi_q4_lang_guard_test`, `archi_q4_mtp_test`, `archi_q4_batch_test`, `archi_q4_top_nsigma_test`, `archi_q4_cvec_test`, `archi_q4_loop_test`, and `archi_launcher_test`). On a non-GPU x86-64-v3 host, GPU parity subsections self-skip cleanly while CPU/protocol/oracle checks run in full.

## Audit

```bat
python tools\audit_zero_deps.py --binary build\architec.exe --binary build\architec-q4.exe --binary build\architec-vision.exe --binary build\architec-launcher.exe
python tools\audit_avx512_isa.py --build-dir build
```

`audit_zero_deps.py` verifies all 20 self-contained (`LGPL-3.0-or-later AND MIT`) and zero-external-dependency gates (sources, history, CMake, notices, Origin tags, and PE import tables of all four binaries). All gates must report `pass`.

## Release packaging

The packaging tool `tools\package_release.py` creates deterministic, checksummed release archives (`ArcHitecture-core-<ver>-src.zip` and `ArcHitecture-core-<ver>-win-x64-b70-b65-x86_64_v3.zip`, bundling `architec.exe`, `architec-q4.exe`, `architec-vision.exe`, `architec-launcher.exe`, CLI utilities, `own/serve/`, `tools/`, docs, and license notices) with `dll_count=0` and `gguf_count=0`:

```bat
python tools\package_release.py --build-dir build --out-dir dist --version v1.5.0
python tools\package_release.py --out-dir dist --verify
```

Do not put models (`*.gguf`), `data\`, `.venv\` or `config\architec.json` into the archive.

## Windows `icx` floating-point contract

- Verified builds preserve `ContractionOff` 13/275 and 92/92 valid SPIR-V device images for both `architec.exe` (`13,315,068 B`, byte-identical across releases) and `architec-q4.exe`. Keep the default flags of `CMakeLists.txt`; do not add fast-math, `-ffp-contract=fast`, or `#pragma clang fp contract(off)`.
- Use `icx` for both the C and C++ compilers and keep `CMAKE_BUILD_TYPE=Release`.
