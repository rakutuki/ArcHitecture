<!-- Origin: own (ArcHitecture) -->
<!-- SPDX-License-Identifier: MIT -->
# Build Guide

**English** | [日本語](BUILD.ja.md)

**ArcHitecture-core** is self-contained and dual-licensed (`LGPL-3.0-or-later AND MIT`, see [`LICENSE`](../LICENSE)). It builds fully offline: no network access, no `FetchContent`, no `third_party/`, and zero bundled external DLLs. Reference clean build: ~89.9 s for `architec.exe` (`generic-x86_64-v3`) on Windows 11 24H2 with an AMD Zen 5 16C/32T CPU, Intel oneAPI 2026 `icx`, and Ninja.

---

## 1. Prerequisites

- **OS**: Windows 11 24H2 (x64)
- **Compiler**: Intel oneAPI Base Toolkit 2026 (DPC++/C++ compiler `icx`) + Windows 10/11 SDK (`rc.exe` for the Win32 launcher icon resource)
- **Build tools**: CMake 3.24+ and Ninja (`winget install Kitware.CMake` and `winget install Ninja-build.Ninja`)
- **Python**: Python 3.11+ (serve layer, model tools, deterministic icon generator, and 20-gate audit scripts)

---

## 2. One-Step Build

```bat
build.bat
build.bat --test
build.bat --preset zen5-b70-native
```

`build.bat` locates `setvars.bat` (`%ONEAPI_ROOT%`, then `C:\Program Files (x86)\Intel\oneAPI`, then `C:\Program Files\Intel\oneAPI`), verifies `icx`, `cmake`, and `ninja`, and builds into `build\`. Pass `--test` to run CTest automatically or `--no-test` for non-interactive builds (`setup.bat` uses `--no-test`).

---

## 3. CPU Target Presets (`ArcHitecture-H` vs Zen 5 Native)

`ArcHitecture-H` (`generic-x86_64-v3`, default) produces a single portable binary suite that runs on any x86-64-v3 CPU (AVX2 + FMA + F16C: Intel Haswell+, AMD Zen 1+, Intel Core Ultra) and dispatches **AMD Zen 5 AVX-512 / VNNI / VBMI**, AVX-VNNI, or pure AVX2 at runtime via CPUID/XCR0.

| `ARCHI_CPU_TARGET` | Host Compiler Flags | `build.bat` Command | Build Directory |
|---|---|---|---|
| `generic-x86_64-v3` (default) | `-march=x86-64-v3` (no `-march=native`; AVX-512 isolated to dedicated TUs) | `build.bat` or `build.bat --preset generic-x86_64-v3` | `build\` |
| `zen5-b70-native` | `-march=native` (AVX-512 everywhere) | `build.bat --preset zen5-b70-native` | `build-zen5\` |

Equivalent CMake presets in `CMakePresets.json`:

```bat
cmake --preset generic-x86_64-v3-release
cmake --build --preset generic-x86_64-v3-release
```

In `generic-x86_64-v3`, AVX-512 instructions exist only inside dedicated translation units (`expert.cpp`, `iq_avx512.cpp`, `tq_avx512.cpp`, `pinned_copy_avx512.cpp`, `vision_kernels_avx512.cpp`). Verify zero leakage across all generic object files (including `architec-q4` objects):

```bat
python tools\audit_avx512_isa.py --build-dir build
```

Runtime override variables for testing: `ARCHI_FORCE_AVX2=1` (pure AVX2), `ARCHI_NO_AVXVNNI=1` (disable AVX-VNNI), `ARCHI_FORCE_GENERIC_GPU=1` (exercise the Arc Pro B65 dynamic-probe path on B70).

---

## 4. Manual CMake Build

From an Intel oneAPI-initialized shell (after `call "...\oneAPI\setvars.bat" intel64`):

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icx ^
  -DARCHI_CPU_TARGET=generic-x86_64-v3
cmake --build build --parallel
```

### Build Outputs

| Binary | Version | Approx. Size | Description |
|---|---|---:|---|
| `architec.exe` | `architec-core-1.5.0` | ~28.52 MiB | Mainline `Qwen3.8-Flash-Next` (`UD-IQ4_XS` / `IQ3_S` / `Gyro-M`), 0 bundled DLLs |
| `architec-q4.exe` | `architec-q4-1.5.0` | ~29.14 MiB | Dedicated `Qwen4-35B-A3B` (`ArcHitecture-F` / `F-loop`, built when `ARCHI_BUILD_Q4=ON`) |
| `architec-vision.exe` | `architec-vision-core-1.3.0` | ~298.0 KiB | Pure-CPU Vision runner (3-ISA dispatch, 0 GPU DLLs, 0 resident VRAM) |
| `architec-launcher.exe` | `architec-launcher-1.3.0` | ~0.92 MiB | Pure C++20 + Win32 GUI launcher with embedded multi-size app icon (0 external/GPU DLLs) |
| `architec-device.exe`, `architec-gguf.exe`, `architec-dequant.exe`, `architec-plan.exe` | — | ~74–871 KiB | Standalone CLI diagnostics and planning utilities |

### CMake Cache Options

| Option | Default | Description |
|---|---|---|
| `ARCHI_CPU_TARGET` | `generic-x86_64-v3` | Host ISA target (`generic-x86_64-v3` or `zen5-b70-native`) |
| `ARCHI_BUILD_Q4` | `ON` | Build `architec-q4.exe` and Q4 test suites |
| `ARCHI_BUILD_TESTS` | `ON` | Build all 43 CTest targets |
| `ARCHI_BUILD_LAUNCHER` | `ON` (Windows) | Build `architec-launcher.exe` with Win32 `.rc` icon resource |
| `ARCHI_WERROR` | `OFF` | Treat compiler warnings as errors |

---

## 5. Win32 Application Icon Resource (Zero-Dependency Reproducible Build)

`architec-launcher.exe` embeds a multi-size 32-bit RGBA Win32 icon (`16×16`, `32×32`, `48×48`, `256×256` PNG-in-ICO) via `own/launcher/architec_launcher.rc` and `own/launcher/architec_launcher.ico` (compiled by Windows SDK `rc.exe`).

The `.ico` file is generated deterministically from pure Python 3 standard library (`math`, `struct`, `zlib`) without Pillow or ImageMagick:

```bat
python tools\generate_launcher_icon.py --check
python tools\generate_launcher_icon.py
```

Vector masters are stored in `assets/icon_master.svg` and `assets/favicon.svg` (100% original MIT artwork).

---

## 6. Running Tests & Compliance Audits

Run all tests from a oneAPI-initialized (`setvars.bat`) shell:

```bat
ctest --test-dir build --output-on-failure
set ARCHI_FORCE_AVX2=1 && ctest --test-dir build --output-on-failure && set ARCHI_FORCE_AVX2=
python -m pytest
```

The self-contained suite covers **43 CTest targets** (including `archi_zero_deps_test`, `archi_q4_core_test`, `archi_q4_lang_guard_test`, `archi_q4_mtp_test`, `archi_q4_batch_test`, `archi_q4_top_nsigma_test`, `archi_q4_cvec_test`, `archi_q4_loop_test`, and `archi_launcher_test` with 663 assertions) plus **353+ Python tests**. On a non-GPU x86-64-v3 host, GPU-only subtests self-skip cleanly while all CPU/protocol/oracle checks run in full.

Run the 20-gate zero-external-dependency audit and ISA audit:

```bat
python tools\audit_zero_deps.py ^
  --binary build\architec.exe ^
  --binary build\architec-q4.exe ^
  --binary build\architec-vision.exe ^
  --binary build\architec-launcher.exe
python tools\audit_avx512_isa.py --build-dir build
```

---

## 7. Reproducible Release Packaging

```bat
python tools\package_release.py --build-dir build --out-dir dist --version v1.5.0
python tools\package_release.py --out-dir dist --verify
```

This creates deterministic, checksummed archives (`ArcHitecture-core-<ver>-src.zip`, `ArcHitecture-core-<ver>-win-x64-b70-b65-x86_64_v3.zip`, `release-manifest.json`, `SHA256SUMS.txt`) and enforces `dll_count=0`, `gguf_count=0`, and `safetensors_count=0`. Never place model weights (`*.gguf`, `*.safetensors`), `data\`, `.venv\`, or local `config\architec.json` into release archives.

---

## 8. Windows `icx` Floating-Point Contract

- Verified builds preserve **`ContractionOff 13/275`** and **`92/92`** valid SPIR-V device images for `architec.exe` (`13,315,068 B`, byte-identical across `v1.3.0` / `v1.4.0` / `v1.5.0`) and `96` images / `ContractionOff 13/275` (`+0`) for `architec-q4.exe`.
- Keep the default flags in `CMakeLists.txt`; do not introduce fast-math, `-ffp-contract=fast`, or `#pragma clang fp contract(off)`.
- Always use `icx` for both C and C++ compilers with `CMAKE_BUILD_TYPE=Release`.

See also: [GUI Guide](GUI.md) | [CLI Guide](CLI.md) | [Benchmarks](BENCHMARKS.md)
