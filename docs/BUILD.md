<!-- Origin: own (ArcHitecture) -->
# Build Guide

ArcHitecture-core is self-contained and dual-licensed (`LGPL-3.0-or-later AND MIT`, see `LICENSE`). It builds fully offline: no network access, `FetchContent` or `third_party/` is involved. Reference build: 93.47 s for `architec.exe` (`generic-x86_64-v3`) on Windows 11 24H2 with an AMD Zen 5 16C/32T CPU, Intel oneAPI 2026 `icx` and Ninja.

## Prerequisites

- Windows 11 24H2
- Intel oneAPI 2026 (DPC++/C++ compiler `icx`). Download: Intel oneAPI Base Toolkit from the Intel developer site.
- CMake 3.24 or newer and Ninja: `winget install Kitware.CMake` and `winget install Ninja-build.Ninja`
- Python 3.11 or newer (tests of the serve layer, audit script)

## One-step build

```bat
build.bat
build.bat --test
build.bat --preset zen5-b70-native
```

`build.bat` finds `setvars.bat` (`%ONEAPI_ROOT%`, then `C:\Program Files (x86)\Intel\oneAPI`, then `C:\Program Files\Intel\oneAPI`), checks `icx`, `cmake` and `ninja`, then configures and builds into `build\`. With `--test` it also runs `ctest`; with `--no-test` it skips the question and the tests (`setup.bat` uses this). It exits with code 1 and prints install hints if a tool is missing.

## ArcHitecture-H: CPU target presets

`ArcHitecture-H` is the generic build: any x86-64-v3 CPU (AVX2 + FMA + F16C: Intel Haswell and later, AMD Zen 1 and later, Intel Core Ultra) together with an Intel Arc Pro B70 or B65 (32 GB). The CMake cache variable `ARCHI_CPU_TARGET` selects the CPU target:

| `ARCHI_CPU_TARGET` | Host flags | `build.bat` | Build dir |
|---|---|---|---|
| `generic-x86_64-v3` (default) | `-march=x86-64-v3` only (no `-march=native`, no `-mavx512*` outside the dedicated AVX-512 translation units) | `build.bat` or `build.bat --preset generic-x86_64-v3` | `build\` |
| `zen5-b70-native` | `-march=native` (AVX-512 everywhere, as before) | `build.bat --preset zen5-b70-native` | `build-zen5\` |

The same two targets, each with and without tests, are in `CMakePresets.json` (`generic-x86_64-v3`, `generic-x86_64-v3-release`, `zen5-b70-native`, `zen5-b70-native-release`):

```bat
cmake --preset generic-x86_64-v3-release
cmake --build --preset generic-x86_64-v3-release
```

In the generic build the AVX-512 code lives in a few dedicated translation units (`expert.cpp`, `iq_avx512.cpp`, `tq_avx512.cpp`, `pinned_copy_avx512.cpp`, `vision_kernels_avx512.cpp`) and is only called after a run-time CPUID/XCR0 check. `architec-vision` picks one of three tiers at start-up (`isa=avx512`, `avxvnni` or `avx2`, shown on stderr). Set `ARCHI_FORCE_AVX2=1` (or the older `STRATA_FORCE_AVX2=1`) to force the AVX2 paths, `ARCHI_NO_AVXVNNI=1` (or `STRATA_NO_AVXVNNI=1`) to drop AVX-VNNI. `python tools\audit_avx512_isa.py --build-dir build` proves that no other object file contains an AVX-512 instruction.

### Intel Arc Pro B65 (32 GB)

The Arc Pro B65 (BMG-G31, 20 Xe2 cores) is supported by design: the B70-specific fixed start-up answers (work-group counts, row thresholds, probe skips) are applied only to a device whose name says B70, so a B65 runs the dynamic probes and the existing compute-unit auto-scaling (`--expert-cache auto`, `fill_rows`). `ARCHI_FORCE_GENERIC_GPU=1` makes a B70 take the same dynamic-probe path, which is how that path is tested without a B65. The engine logs `architec: startup policy: device=... profile=b70-fast|b65-compat|generic-probe cpu_isa=...` at start-up. **There is no B65 test hardware yet: community test reports are welcome.**

## Manual build

From a oneAPI-initialized shell (after `setvars.bat`):

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icx -DARCHI_CPU_TARGET=generic-x86_64-v3
cmake --build build --parallel
```

Outputs include `architec.exe` (`architec-core-1.1.0`), `architec-vision.exe` (`architec-vision-core-1.1.0`), and `architec-launcher.exe` (`architec-launcher-1.1.0`, pure C++20 + Win32 GUI launcher, zero external DLLs, compatible with `start.bat` / `START-HERE*.bat`). Expected sizes: ~28.50 MiB (`architec.exe`), ~297.0 KiB (`architec-vision.exe`), and ~0.769 MiB (`architec-launcher.exe`). `architec-vision.exe` alone builds in about 3.66 s.

CMake options: `ARCHI_CPU_TARGET` (`generic-x86_64-v3` default, or `zen5-b70-native`), `ARCHI_BUILD_TESTS` (default ON), `ARCHI_BUILD_LAUNCHER` (default ON on Windows), `ARCHI_WERROR` (default OFF).

## Tests

```bat
ctest --test-dir build --output-on-failure
```

The self-contained suite has 36 tests, all self-contained, and all must pass (for example `archi_zero_deps_test` 5,492/5,492, `archi_vision_test` 775/775, and `archi_launcher_test` 411/411 on Zen 5). GPU tests need the Arc Pro B70.

## Audit

```bat
python tools\audit_zero_deps.py --binary build\architec.exe --binary build\architec-vision.exe --binary build\architec-launcher.exe
```

The script checks the self-contained (dual-licensed, `LGPL-3.0-or-later AND MIT`) and zero-external-dependency gates (sources, history, CMake, notices, Origin tags, and the PE import tables of the given binaries). All gates must report `pass`. `--json-out <file>` writes a machine-readable report.

## Release packaging

1. Run the full build, the tests and the audit above on a clean checkout.
2. Create `dist\` with `bin\architec.exe`, `bin\architec-vision.exe`, `bin\architec-launcher.exe`, `config\architec.example.json`, `own\`, `tools\`, `requirements.txt`, the four `.bat` scripts, `LICENSE`, `COPYING`, `COPYING.LESSER`, `NOTICE`, `THIRD_PARTY_NOTICES.md`, `CHANGELOG.md` and `docs\`.
3. Zip `dist\`. A user who unpacks it runs `setup.bat` and `start.bat`; `setup.bat` skips the build because `bin\architec.exe` exists.

Do not put models (`*.gguf`), `data\`, `.venv\` or `config\architec.json` into the archive.

The packaging tool `tools\package_release.py` does steps 2 and 3 as a reproducible, checksummed build:

```bat
python tools\package_release.py --build-dir build --out-dir dist --version v1.1.0
python tools\package_release.py --out-dir dist --verify
```

The first command writes the source archive, the Windows bundle (`bin\` binaries, zero `.dll`), `SHA256SUMS.txt` and `release-manifest.json` into `dist\`. The second re-hashes everything in `dist\` and re-checks the zero-DLL rule. To make only the source archive, add `--src-only` and omit `--build-dir`.

## Windows `icx` floating-point contract

- The verified build reports `ContractionOff` 13/275 and 92/92 valid SPIR-V device images. Keep the default flags of `CMakeLists.txt`; do not add fast-math or `-ffp-contract=fast` options, because they change the floating-point behavior of the kernels.
- Use `icx` for both the C and C++ compilers, as in the commands above.
- Keep `CMAKE_BUILD_TYPE=Release`; other types are not verified.
