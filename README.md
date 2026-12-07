<!-- Origin: own (ArcHitecture) -->
<!-- SPDX-License-Identifier: LGPL-3.0-or-later AND MIT -->
# ArcHitecture-core

**English** | [日本語](README.ja.md)

![License: LGPL-3.0+ & MIT](https://img.shields.io/badge/license-LGPL--3.0%2B%20%26%20MIT-green)
![External libs: 0](https://img.shields.io/badge/external%20libraries-0-brightgreen)
![Bundled DLLs: 0](https://img.shields.io/badge/bundled%20DLLs-0-brightgreen)
![Hardware: Arc Pro B70 + Zen 5](https://img.shields.io/badge/hardware-Intel%20Arc%20Pro%20B70%20%2B%20AMD%20Zen%205-blue)

**ArcHitecture-core** is a standalone, self-contained LLM inference engine (dual-layer licensed: `LGPL-3.0-or-later` and `MIT`) built for one target: **AMD Zen 5 (AVX-512 / VNNI / VBMI) + Intel Arc Pro B70 (32 GB, Xe2) on Windows 11 24H2**. It serves an OpenAI-compatible API on `:8080` (SSE streaming, Tool Calling, Vision).

## Highlights

- **Self-contained.** `LGPL-3.0-or-later` (with GPLv3 Section 7 additional permission) for the engine as a whole; `MIT` for standalone self-authored components. 0 external library links, 0 `FetchContent`, 0 `third_party/`, 0 bundled external DLLs.
- `architec.exe` is 28.41 MiB and builds offline in 89.05 s.
- `architec-vision.exe` is 278.0 KiB, pure-CPU, with 0 resident VRAM.
- 30/30 self-contained tests pass.
- About 82-103 tok/s decode at 32K context and 77-80 tok/s at 252K (measured, see below).

## Quick Start (Windows)

Run the scripts from the repository root in this order:

```bat
setup.bat
build.bat
download_model.bat
start.bat
```

`setup.bat` is a wizard that diagnoses the environment, creates `.venv`, and calls `build.bat` and `download_model.bat` for you. With a prebuilt binary ZIP (it contains `bin\architec.exe`), the build is skipped automatically:

```bat
setup.bat
start.bat
```

`setup.bat` flags: `--check-only` (diagnose only), `--skip-build`, `--skip-model`, `--yes` (no prompts). Once `start.bat` is running, the API is at `http://127.0.0.1:8080/v1`.

## ArcHitecture-H (generic x86-64-v3 + Arc Pro B70 / B65)

The default build (`generic-x86_64-v3`, `build.bat`) no longer assumes AVX-512: it runs on any x86-64-v3 CPU, for example an Intel Core Ultra without AVX-512, and selects AVX-512, AVX-VNNI or AVX2 kernels at run time (CPUID/XCR0). The Zen 5 build stays available as `build.bat --preset zen5-b70-native`. The Intel Arc Pro B65 (32 GB) is supported by design through the dynamic-probe path and has not been tested on real hardware yet; test reports are welcome. See [docs/BUILD.md](docs/BUILD.md).

## Target Hardware & Requirements

| Item | Requirement |
|---|---|
| CPU | Any x86-64-v3 CPU (AVX2 + FMA + F16C) for the generic `ArcHitecture-H` build; AMD Zen 5 with AVX-512 / VNNI / VBMI for the `zen5-b70-native` build (AVX-512 / AVX-VNNI paths are chosen at run time) |
| RAM | 64 GB (DDR5-5600 used for the measurements) |
| GPU | Intel Arc Pro B70, 32 GB, Xe2 (measured); Intel Arc Pro B65, 32 GB: compatible by design, **community test reports welcome** |
| OS | Windows 11 24H2 |
| Toolchain (build only) | Intel oneAPI 2026 (`icx`), CMake, Ninja |
| Python | 3.11 or newer (serve layer and model tools) |

Other hardware is not a supported target.

## Architecture Overview

- `own/`: self-contained SYCL/Xe2 GPU kernels, Zen 5 CPU kernels, HostArenaPager, ExpertCache, prefill/decode runtime, speculation, GGUF reader/dequant, and the Python `:8080` server (`own/serve/`).
- `include/archi/`: public `archi::` type and interface declarations.
- `engine/`: C++/SYCL translation units binding `archi::` interfaces to `own/`.
- `tests/`: self-contained host, CPU and B70 GPU test suites.
- `tools/`: audit and model preparation scripts.
- `ACZ1` codec (`own/runtime/conv_disk_codec_b70.hpp`): in-tree conversation-folder codec (byte shuffle + LZ4-style block coder).
- `architec-vision`: pure-CPU vision runner; no GPU or SYCL imports.

## Verified Benchmarks

Measured on Windows 11 24H2, AMD Zen 5 (16C/32T), Intel Arc Pro B70 32 GB, 64 GB DDR5-5600, Intel oneAPI 2026 `icx` + Ninja.

**Binaries**

| Item | `architec.exe` | `architec-vision.exe` |
|---|---|---|
| Version | `architec-core-1.0.0` | `architec-vision-core-1.0.0` |
| Size | 28.41 MiB (29,786,624 B) | 278.0 KiB (284,672 B) |
| Clean build | 89.05 s (offline) | 3.66 s |
| Other | 92 SPIR-V device images, 92/92 valid (`ContractionOff` 13/275) | startup 48.74 ms; idle Private RAM 7.3 MiB; after 5 images 295.2 MiB; encode 200.4 ms (256x256) / 875.5 ms (640x480) |

**Text inference** (Qwen3.8-Flash-Next IQ3_S, speculative window `spec=4`, `kv=int8`)

| Metric | 32K context | 252K context |
|---|---|---|
| Cold prefill | 12.85 s | 83.19 s |
| Decode | 82.3 tok/s (E2E); 102.8 tok/s (live server guard) | about 77-80 tok/s |
| Own-kernel GPU share (`R_all`) | 97.0% | 98.4% |

Other: warm startup about 4.2-4.3 s; about 1,030 MiB VRAM free (11,513-11,520 cached expert slots); peak Private RAM about 37.0 GiB.

Tests: 30/30 pass, including `archi_zero_deps_test` 5,492/5,492 and `archi_vision_test` 775/775.

## License

Dual-layer license (see [License](LICENSE)):

- **Engine as a whole (`architec.exe`)**: `LGPL-3.0-or-later` with the GNU GPL version 3 Section 7 additional permission (linking with Intel oneAPI, Windows UCRT and MSVC runtime libraries). Texts: [LGPL-3.0](COPYING.LESSER), [GPL-3.0](COPYING).
- **Standalone self-authored components** (`architec-vision`, `own/serve/`, `tools/`, the `ACZ1` codec, the Zen 5 CPU traits, the `.bat` launchers, the example config): `MIT` (`own/LICENSE`).

## Acknowledgments & Origin

ArcHitecture-core is built on the work of two upstream projects, and we thank their authors:

- **Strata** (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors)
- **XeStrata** (LGPL-3.0-or-later with GPLv3 Section 7 additional permission, Copyright (C) 2026 MistVVK and the XeStrata contributors), itself a port of Strata

It re-structures them for a single environment (AMD Zen 5 + Intel Arc Pro B70, Windows 11 24H2) and replaces most components with independent implementations, with 0 external library links and 0 bundled external DLLs. The only ggml-derived content is a set of specification-fixed constant tables and block layouts in `own/kernels/iq_ggml_grids_mit.hpp` (MIT, Copyright (c) 2023-2026 The ggml authors; no implementation logic). Full notices: [Notice](NOTICE), [Third-party notices](THIRD_PARTY_NOTICES.md).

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

**プロジェクト概要**: ArcHitecture-core は、単一の構成に特化した、自己完結型の LLM 推論エンジンです（二層ライセンス: `LGPL-3.0-or-later` と `MIT`）。OpenAI 互換 API（SSE ストリーミング、Tool Calling、Vision）を `:8080` で提供します。

**対象ハードウェア**: AMD Zen 5（AVX-512 / VNNI / VBMI）、RAM 64 GB、Intel Arc Pro B70（32 GB、Xe2）、Windows 11 24H2。ビルドには Intel oneAPI 2026、CMake、Ninja、実行には Python 3.11 以上が必要です。

**Windows バッチファイルによる簡単セットアップ**:

1. `setup.bat` を実行します。環境診断、`.venv` の作成、ビルド、モデル取得までを案内付きで行います。
2. 手動で進める場合は `build.bat`、`download_model.bat`、`start.bat` の順に実行します。
3. ビルド済みバイナリの ZIP を使う場合は `setup.bat`（または `download_model.bat`）のあと `start.bat` だけで起動できます。
4. 起動後は `http://127.0.0.1:8080/v1` に OpenAI 互換クライアントから接続します。

**由来とライセンス**: 本プロジェクトは **Strata**（MIT、Niko1221 and the Strata contributors）と、その移植である **XeStrata**（LGPL-3.0-or-later ＋ GPLv3 Section 7 追加許諾、MistVVK and the XeStrata contributors）を元に、AMD Zen 5 ＋ Intel Arc Pro B70 の単一環境向けに再構成し、大半のコンポーネントを自作に置き換えたものです。両プロジェクトの作者の皆様に敬意と感謝を表します。ライセンスは二層構成で、エンジン全体（`architec.exe`）は `LGPL-3.0-or-later`（GPLv3 Section 7 追加許諾つき）、独立して自作したコンポーネント（`architec-vision`、`own/serve/`、`tools/` など）は `MIT` です。GGUF の復号に必要な仕様固定の定数表のみ ggml 由来（MIT）で `own/kernels/iq_ggml_grids_mit.hpp` に隔離しています。外部ライブラリのリンクは 0、`FetchContent` は 0、`third_party/` は無く、同梱する外部 DLL も 0 です。詳細は [LICENSE](LICENSE)、[NOTICE](NOTICE)、[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。
