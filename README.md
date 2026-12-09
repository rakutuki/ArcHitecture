<!-- Origin: own (ArcHitecture) -->
<!-- SPDX-License-Identifier: LGPL-3.0-or-later AND MIT -->
# ArcHitecture-core

**English** | [日本語](README.ja.md)

![License: LGPL-3.0+ & MIT](https://img.shields.io/badge/license-LGPL--3.0%2B%20%26%20MIT-green)
![External libs: 0](https://img.shields.io/badge/external%20libraries-0-brightgreen)
![Bundled DLLs: 0](https://img.shields.io/badge/bundled%20DLLs-0-brightgreen)
![Hardware: Arc Pro B70/B65 + x86-64-v3/Zen 5](https://img.shields.io/badge/hardware-Intel%20Arc%20Pro%20B70%2FB65%20%2B%20x86--64--v3%2FZen%205-blue)

**ArcHitecture-core** is a standalone, self-contained LLM inference engine (dual-layer licensed: `LGPL-3.0-or-later` and `MIT`) for **Windows 11 24H2 + Intel Arc Pro B70 / B65 (32 GB, Xe2)** on **x86-64-v3 CPUs** (with automatic runtime dispatch for **AMD Zen 5 AVX-512 / VNNI / VBMI**, AVX-VNNI, and AVX2). It supports **64 GB RAM** (recommended, 252K context) and **32 GB RAM** (`ArcHitecture-L`, 128K default), and serves an OpenAI-compatible API on `:8080` (SSE streaming, Tool Calling, Vision).

## Highlights

- **Self-contained.** `LGPL-3.0-or-later` (with GPLv3 Section 7 additional permission) for the engine as a whole; `MIT` for standalone self-authored components (`architec-vision`, `architec-launcher`, `own/serve/`, `tools/`, `ACZ1` codec, CPU traits). 0 external library links, 0 `FetchContent`, 0 `third_party/`, 0 bundled external DLLs.
- **`architec.exe` (`architec-core-1.3.0`)**: ~28.52 MiB, offline clean build in ~91.8 s (`generic-x86_64-v3` default; Zen 5 AVX-512 dispatched at run time with 0% regression).
- **`architec-vision.exe` (`architec-vision-core-1.3.0`)**: ~298.0 KiB, pure-CPU with 3-ISA runtime dispatch (`avx512` / `avxvnni` / `avx2`) and 0 resident VRAM.
- **`architec-launcher.exe` (`architec-launcher-1.3.0`)**: ~0.78 MiB, pure C++20 + Win32 GUI launcher (0 external DLLs, 0 GPU DLLs, Dark/Light themes, environment diagnostics, in-app build, fully compatible with `.bat` scripts).
- **Verified model packs**: `UD-IQ4_XS` (64 GB recommended; -21% to -37% PPL vs `IQ3_S`, ~81.8 tok/s at 32K / ~76.8 tok/s at 252K), `IQ3_S` (~82-103 tok/s at 32K / ~77-80 tok/s at 252K), and `Gyro-M` (`TQ2_T` + Hadamard + 51B Engram `Q8_0` for 32 GB RAM `ArcHitecture-L`).
- **Optional runtime controls (default OFF, 0-ULP / 0 overhead when OFF)**: dynamic **Language Guard** (JIS X 0213:2004 preservation with automatic multilingual release) and **Runtime Control Vector** (41-layer orthogonal projection, continuous scale, bring-your-own GGUF — no `.gguf` files bundled).
- **Self-contained tests**: 36/36 CTest pass on non-AVX-512 x86-64-v3 (both AVX-VNNI and forced AVX2, 0 illegal instructions) plus full Desktop Zen 5 / B70 GPU parity & E2E suites.

## Quick Start (Windows)

Run the scripts from the repository root in this order, or launch **`architec-launcher.exe`** for a guided GUI setup and build:

```bat
setup.bat
build.bat
download_model.bat
start.bat
```

`download_model.bat` without arguments lists the three supported models and asks which one to prepare (Enter = `auto`: `gyro-m` at <= 40 GiB RAM, otherwise `ud-iq4-xs`). For scripted use pass the flags straight through: `download_model.bat --model {auto,ud-iq4-xs,iq3-s,gyro-m}` (default `iq3-s`) or `python tools\prepare_model.py --list-models`. The Vision `mmproj` is shared, so it is downloaded only once even if you prepare several models. See `docs/USAGE_AND_BENCHMARKS.md`.

`setup.bat` is a wizard that diagnoses the environment, creates `.venv`, and calls `build.bat` and `download_model.bat` for you. With a prebuilt binary ZIP (it contains `bin\architec.exe`, `bin\architec-vision.exe`, and `bin\architec-launcher.exe`), the build is skipped automatically:

```bat
setup.bat
start.bat
```

`setup.bat` flags: `--check-only` (diagnose only), `--skip-build`, `--skip-model`, `--yes` (no prompts). Once `start.bat` or `architec-launcher.exe` is running, the API is at `http://127.0.0.1:8080/v1`.

## ArcHitecture-H (generic x86-64-v3 + Arc Pro B70 / B65)

The default build (`generic-x86_64-v3`, `build.bat`) no longer assumes AVX-512: it runs on any x86-64-v3 CPU, for example an Intel Core Ultra without AVX-512, and selects AVX-512, AVX-VNNI or AVX2 kernels at run time (CPUID/XCR0). The Zen 5 native build stays available as `build.bat --preset zen5-b70-native`. The Intel Arc Pro B65 (32 GB) is supported by design through the dynamic-probe path and has not been tested on real hardware yet; test reports are welcome. See [docs/BUILD.md](docs/BUILD.md).

## ArcHitecture-L (32 GB RAM Low-DRAM Profile)

The same binary supports **32 GB system RAM** hosts (requiring **Windows page file >= 32 GB**, i.e., total commit limit >= 56 GiB) paired with Intel Arc Pro B70 / B65 (32 GB) and the **Gyro-M** pack (`TQ2_T` + Hadamard rotation + 51B Engram `Q8_0`, `experts.bin` 29.88 GiB):

- **Automatic detection**: When physical RAM is `<= 40 GiB` (`GlobalMemoryStatusEx`), the engine automatically activates `memory profile=low-ram-32g` (`pin_budget_gib=0.0`, `os_headroom_gib=6.5`, `trim_ws=true`; override via `ARCHI_LOW_RAM_PROFILE=0|1` or `ARCHI_ARENA_PIN_BUDGET_GIB`). The GUI launcher (`architec-launcher.exe`) defaults to **128K context** (`--max-context 131072`) and `--conversation-cache-mib 512`, and detects Gyro-M packs automatically.
- **Measured 32 GB balloon-simulated results (Gyro-M, 128K default vs 252K)**:
  - **128K default (all 3 tested variants PASS)**: Default `pin=0.0 GiB` (`pin0-c512`, `conv-cache=512 MiB`) achieved 4K decode floor **80.36 tok/s**, 83K decode floor **74.01 tok/s** (**90.5%** of the 64 GB baseline), 83K TTFT floor **40.97 s**, min free physical RAM **2.62 GiB**, virtual 32 GB commit **40.71 GiB**, WDDM shared GPU peak **2.12 GiB**, min free VRAM **980 MiB** (`18,966` cached expert slots), `smoke 5/5` in 5.67 s, and 0 emergency releases/crashes. (`pin=1.0 GiB` also passed at 2.00 GiB min free RAM and 70.57 tok/s.)
  - **252K context (configurable, experimental on 32 GB)**: Single 227K-token prompts completed at **69.97-71.63 tok/s** decode (`83.8-85.0 s` TTFT, 100% expert cache hit rate), with the RAM gate safely streaming 4.1 GiB conversation snapshots to disk; however, under `pin=1.0` physical RAM dropped to **1.29 GiB** (triggering balloon safety release at 125.2 s) with heavy paging (`6.52M` page faults). **Use 128K as the default on 32 GB RAM; 64 GB RAM is recommended for sustained 252K workloads.**

## Target Hardware & Requirements

| Item | Requirement |
|---|---|
| CPU | Any x86-64-v3 CPU (AVX2 + FMA + F16C) for the default `ArcHitecture-H` build; AMD Zen 5 with AVX-512 / VNNI / VBMI is automatically used at run time (or explicitly via `build.bat --preset zen5-b70-native`) |
| RAM | **64 GB** recommended (252K context, `UD-IQ4_XS` / `IQ3_S`; DDR5-5600 used for measurements); **32 GB** supported via `ArcHitecture-L` (`Gyro-M`, **Windows page file >= 32 GB** required, **128K default**) |
| GPU | Intel Arc Pro B70, 32 GB, Xe2 (measured); Intel Arc Pro B65, 32 GB: compatible by design, **community test reports welcome** |
| OS | Windows 11 24H2 |
| Toolchain (build only) | Intel oneAPI 2026 (`icx`), CMake, Ninja |
| Python | 3.11 or newer (serve layer and model tools) |

Other hardware is not a supported target.

## Architecture Overview

- `own/`: self-contained SYCL/Xe2 GPU kernels, x86-64-v3 / Zen 5 CPU kernels, HostArenaPager, low-RAM auto profile, ExpertCache, prefill/decode runtime, speculation, Language Guard, Runtime Control Vector, Win32 GUI launcher (`own/launcher/`), GGUF reader/dequant, and the Python `:8080` server (`own/serve/`).
- `include/archi/`: public `archi::` type and interface declarations.
- `engine/`: C++/SYCL translation units binding `archi::` interfaces to `own/`.
- `tests/`: self-contained host, CPU, launcher, and B70 GPU test suites.
- `tools/`: audit (`audit_zero_deps.py`, `audit_avx512_isa.py`), model preparation (`build_pack.py`, `prepare_model.py`), and release packaging scripts.
- `ACZ1` codec (`own/runtime/conv_disk_codec_b70.hpp`): in-tree conversation-folder codec (byte shuffle + LZ4-style block coder).
- `architec-vision`: pure-CPU vision runner; no GPU or SYCL imports.

## Verified Benchmarks

Measured on Windows 11 24H2, AMD Zen 5 (16C/32T), Intel Arc Pro B70 32 GB, 64 GB DDR5-5600, Intel oneAPI 2026 `icx` + Ninja (`generic-x86_64-v3` single binary).

**Binaries (v1.3.0; release-build verified)**

| Item | `architec.exe` | `architec-vision.exe` | `architec-launcher.exe` |
|---|---|---|---|
| Version | `architec-core-1.3.0` | `architec-vision-core-1.3.0` | `architec-launcher-1.3.0` |
| Size | ~28.52 MiB (29,903,360 B) | ~298.0 KiB (305,152 B) | ~0.777 MiB (814,592 B) |
| Clean build | ~91.77 s (offline) | ~3.7 s | ~5.3 s |
| Other | 92 SPIR-V images, 92/92 valid (`ContractionOff` 13/275), 0 bundled DLLs | 3-ISA runtime dispatch, startup 48.7 ms, idle Private RAM 7.3 MiB, 0 GPU DLLs | Pure C++20 + Win32, idle Private RAM ~2.7 MiB, 0 external/GPU DLLs |

**Text inference (64 GB RAM, `spec=4`, `kv=int8`, R3/R2 default OFF)**

| Metric | `UD-IQ4_XS` (32K / 252K) | `IQ3_S` (32K / 252K) |
|---|---|---|
| Cold prefill | 13.77 s / 86.48 s | 12.85 s / 83.19 s |
| Decode (floor / E2E) | 81.8 tok/s / 76.8 tok/s (live guard ~85-95 tok/s) | 82.3 tok/s / 77-80 tok/s (live guard ~103 tok/s) |
| Cached expert slots / VRAM free | 9,330 / ~1,101 MiB | 11,513-11,520 / ~1,030 MiB |
| Own-kernel GPU share (`R_all`) | 97.0% / 98.3% | 97.0% / 98.4% |

Other: warm startup about 4.2-4.7 s; peak Private RAM about 36.0-37.0 GiB.

Tests: 36/36 CTest pass on non-AVX-512 x86-64-v3 (AVX-VNNI and forced AVX2) and full Desktop Zen 5/B70 GPU suite (`archi_zero_deps_test` 5,492/5,492, `archi_cvec_test` 844/844, `archi_vision_test` 775/775, `archi_h_dispatch_test` 579/579, `archi_launcher_test` 475/475, `archi_core_test` 406/406, `archi_lang_guard_test` 138/138).

## License

Dual-layer license (see [License](LICENSE)):

- **Engine as a whole (`architec.exe`)**: `LGPL-3.0-or-later` with the GNU GPL version 3 Section 7 additional permission (linking with Intel oneAPI, Windows UCRT and MSVC runtime libraries). Texts: [LGPL-3.0](COPYING.LESSER), [GPL-3.0](COPYING).
- **Standalone self-authored components** (`architec-vision`, `architec-launcher`, `own/serve/`, `tools/`, the `ACZ1` codec, the CPU traits, the `.bat` launchers, the example config): `MIT` (`own/LICENSE`).

## Acknowledgments & Origin

ArcHitecture-core is built on the work of two upstream projects, and we thank their authors:

- **Strata** (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors)
- **XeStrata** (LGPL-3.0-or-later with GPLv3 Section 7 additional permission, Copyright (C) 2026 MistVVK and the XeStrata contributors), itself a port of Strata

It re-structures them for Windows 11 24H2 + Intel Arc Pro B70 / B65 (32 GB) and replaces most components with independent implementations, with 0 external library links and 0 bundled external DLLs. The only ggml-derived content is a set of specification-fixed constant tables and block layouts in `own/kernels/iq_ggml_grids_mit.hpp` (MIT, Copyright (c) 2023-2026 The ggml authors; no implementation logic). Full notices: [Notice](NOTICE), [Third-party notices](THIRD_PARTY_NOTICES.md).

## Documentation

- [日本語 README](README.ja.md)
- [Build guide](docs/BUILD.md)
- [Usage and benchmarks](docs/USAGE_AND_BENCHMARKS.md)
- [Changelog](CHANGELOG.md)
- [Notice](NOTICE)
- [LGPL-3.0](COPYING.LESSER)
- [GPL-3.0](COPYING)
- [Third-party notices](THIRD_PARTY_NOTICES.md)
- [License](LICENSE)

## 日本語概要 (Japanese Overview)

詳細版は [README.ja.md](README.ja.md) を参照してください。

**プロジェクト概要**: ArcHitecture-core は、Windows 11 24H2 ＋ Intel Arc Pro B70 / B65（32 GB、Xe2）向けに構築された自己完結型の LLM 推論エンジンです（二層ライセンス: `LGPL-3.0-or-later` と `MIT`）。OpenAI 互換 API（SSE ストリーミング、Tool Calling、Vision）を `:8080` で提供し、純 Win32 GUI ランチャー（`architec-launcher.exe`）・任意の Language Guard / Runtime Control Vector（双方既定 OFF）を備えています。

**対象ハードウェア**: 汎用 x86-64-v3 CPU（AMD Zen 5 は AVX-512 自動活用）、RAM 64 GB 推奨（**32 GB RAM ＋ ページファイル 32 GB 以上** 向けの `ArcHitecture-L` / `Gyro-M` 128K 既定プロファイルにも対応）、Intel Arc Pro B70（32 GB、Xe2；B65 互換設計）、Windows 11 24H2。ビルドには Intel oneAPI 2026、CMake、Ninja、実行には Python 3.11 以上が必要です。

**Windows 簡単セットアップ**:

1. `setup.bat` を実行（または `architec-launcher.exe` を起動）し、環境診断、`.venv` 作成、ビルド、モデル取得を行います。
2. 手動で進める場合は `build.bat`、`download_model.bat`、`start.bat` の順に実行します。
3. ビルド済みバイナリの ZIP を使う場合は `setup.bat`（または `download_model.bat`）のあと `start.bat` / `architec-launcher.exe` だけで起動できます。
4. 起動後は `http://127.0.0.1:8080/v1` に OpenAI 互換クライアントから接続します。

**由来とライセンス**: 本プロジェクトは **Strata**（MIT、Niko1221 and the Strata contributors）と、その移植である **XeStrata**（LGPL-3.0-or-later ＋ GPLv3 Section 7 追加許諾、MistVVK and the XeStrata contributors）を元に再構成し、大半のコンポーネントを自作に置き換えたものです。両プロジェクトの作者の皆様に敬意と感謝を表します。ライセンスは二層構成で、エンジン全体（`architec.exe`）は `LGPL-3.0-or-later`（GPLv3 Section 7 追加許諾つき）、独立して自作したコンポーネント（`architec-vision`、`architec-launcher`、`own/serve/`、`tools/` など）は `MIT` です。GGUF の復号に必要な仕様固定の定数表のみ ggml 由来（MIT）で `own/kernels/iq_ggml_grids_mit.hpp` に隔離しています。外部ライブラリのリンクは 0、`FetchContent` は 0、`third_party/` は無く、同梱する外部 DLL も 0 です。詳細は [LICENSE](LICENSE)、[NOTICE](NOTICE)、[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。
