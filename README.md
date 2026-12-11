<!-- Origin: own (ArcHitecture) -->
<!-- SPDX-License-Identifier: LGPL-3.0-or-later AND MIT -->
<p align="left">
  <img src="assets/icon_master.svg" alt="ArcHitecture icon" width="76" height="76" align="left" hspace="14" />
</p>

# ArcHitecture-core

**English** | [日本語](README.ja.md)

![License: LGPL-3.0+ & MIT](https://img.shields.io/badge/license-LGPL--3.0%2B%20%26%20MIT-green)
![External libs: 0](https://img.shields.io/badge/external%20libraries-0-brightgreen)
![Bundled DLLs: 0](https://img.shields.io/badge/bundled%20DLLs-0-brightgreen)
![Hardware: Arc Pro B70/B65 + Arc B570/B580 (F) + x86-64-v3/Zen 5](https://img.shields.io/badge/hardware-Intel%20Arc%20Xe2%20%2B%20x86--64--v3%2FZen%205-blue)

**ArcHitecture-core v1.5.0** is a standalone, self-contained LLM inference engine suite (dual-layer licensed: `LGPL-3.0-or-later` and `MIT`) for **Windows 11 24H2 + Intel Arc Xe2 GPUs** on **x86-64-v3 CPUs** (with automatic runtime dispatch for **AMD Zen 5 AVX-512 / VNNI / VBMI**, AVX-VNNI, and AVX2). It provides:

- **Mainline & `ArcHitecture-H`** (`architec.exe`): `Qwen3.8-Flash-Next` (`UD-IQ4_XS` / `IQ3_S`) on **64 GB RAM + Intel Arc Pro B70 / B65 (32 GB)** at **252K context** (recommended default for Japanese purity `0/330` and 100% agent/tool contract).
- **`ArcHitecture-L`** (`architec.exe`): `Gyro-M` (`TQ2_T` + Hadamard) on **32 GB RAM** (page file >= 32 GB) + B70 / B65 (32 GB) at **128K default context**.
- **`ArcHitecture-F` & `ArcHitecture-F-loop`** (`architec-q4.exe`): dedicated **`Qwen4-35B-A3B`** (`UD-Q4_K_XL` + standalone `engram-Q8_0`) engine scaling from **32 GB RAM + 10 GB VRAM** (Intel Arc B570 simulated, **92.3–100.5 tok/s**) up to **Intel Arc Pro B70 32 GB** with **embedded `blk.40` MTP (+50.3%, 140.6 tok/s)**, **`--batch auto` 4-slot parallelism (up to 209.2 tok/s at 64K / 211.2 tok/s at 128K 3-slot)**, and optional **Adaptive Looped Core (`--loop-adapter`, `commit_p1` 1x KV cache, `Auto` Gear)** for deeper `high`-effort reasoning.

All engines share an OpenAI-compatible `:8080` API (SSE streaming, Tool Calling, Vision, strict `json_schema` structured outputs, `/v1/conversations`, `/v1/tokenize`, optional `ARCHI_API_KEY`) and a pure Win32 GUI launcher (`architec-launcher.exe`).

## Highlights

- **Self-contained.** `LGPL-3.0-or-later` (with GPLv3 Section 7 additional permission) for the engines (`architec.exe`, `architec-q4.exe`); `MIT` for standalone self-authored components (`architec-vision`, `architec-launcher`, `own/serve/`, `tools/`, `ACZ1` codec, CPU traits). 0 external library links, 0 `FetchContent`, 0 `third_party/`, 0 bundled external DLLs, 0 bundled `.gguf` weights.
- **`architec.exe` (`architec-core-1.5.0`)**: ~28.52 MiB, offline clean build in ~89.9 s (`generic-x86_64-v3` default; 0-line `engine/` change vs `v1.3.0`/`v1.4.0`, byte-identical SPIR-V `13,315,068 B`, `ContractionOff 13/275`).
- **`architec-q4.exe` (`architec-q4-1.5.0`)**: ~29.14 MiB, dedicated `Qwen4-35B-A3B` engine with isolated `engine_q4/` core, `x86-64-v3` Q4 CPU kernels, `D1-2` norm+RoPE fusion, zero-doorbell all-resident batch graphs (**209.2 tok/s** 64K 4-way / **211.2 tok/s** 128K 3-way), **Adaptive Looped Core (`F-loop`, `commit_p1` 1x KV cache, vectorized `Auto` Gear 102.2 tok/s / 4-way 138.6 tok/s, 0 B extra VRAM & 0-ULP when OFF)**, Stage 2d cold-JIT 4-way zero-crash defense, Intel Arc B / Arc Pro B (10–32 GB) VRAM-band presets, 64K/128K/252K context accommodation, embedded `blk.40 Q5_K` MTP, Qwen4 Language Guard, Top-$n\sigma$ sampling, and per-slot isolated Control Vector (`4..36`).
- **`architec-vision.exe` (`architec-vision-core-1.3.0`)**: ~298.0 KiB, pure-CPU with 3-ISA runtime dispatch (`avx512` / `avxvnni` / `avx2`) and 0 resident VRAM (supports both Qwen3.8 and Qwen4 Vision `mmproj`).
- **`architec-launcher.exe` (`architec-launcher-1.3.0`)**: ~0.92 MiB, pure C++20 + Win32 GUI launcher (0 external DLLs, 0 GPU DLLs, native multi-size icon, live metrics bar, URL copy, conversation management, 4-model onboarding with progress bar, pre-launch Control Vector GGUF dimension & layer validation, compatible with `.bat` scripts).
- **Verified model packs (4 models)**: `UD-IQ4_XS` (64 GB Qwen3.8), `IQ3_S` (64 GB Qwen3.8), `Gyro-M` (32 GB Qwen3.8 `ArcHitecture-L`), and `Qwen4-35B-A3B` (`UD-Q4_K_XL` + `engram-Q8_0`, 10–32 GB VRAM `ArcHitecture-F`).
- **Optional runtime controls (default OFF, 0-ULP / 0 overhead when OFF)**: dynamic **Language Guard** (`ARCHI_LANG_GUARD=0` Kill-Switch), **Top-$n\sigma$ sampling** (`ARCHI_TOP_NSIGMA`, Q4), and **Runtime Control Vector** (`ARCHI_CVEC_ENABLE=0` Kill-Switch, bring-your-own GGUF, multi-slot isolated on Q4).
- **Self-contained tests**: 43/43 CTest pass on non-AVX-512 x86-64-v3 (both AVX-VNNI and forced AVX2, 0 illegal instructions) plus full Desktop Zen 5 / B70 GPU parity & 353+ Python test suites.

## Quick Start (Windows)

Run the scripts from the repository root in this order, or launch **`architec-launcher.exe`** for a guided GUI setup and build:

```bat
setup.bat
build.bat
download_model.bat
start.bat
```

`download_model.bat` without arguments runs interactively, listing the four supported models and prompting which one to prepare (**Enter = `auto`**: `gyro-m` at <= 40 GiB RAM, otherwise `ud-iq4-xs`). When arguments are passed directly, `download_model.bat` forwards them straight to `tools\prepare_model.py` (whose own `--model` default when omitted is `iq3-s`): e.g. `download_model.bat --model {auto,ud-iq4-xs,iq3-s,gyro-m,qwen4-35b-a3b}` or `python tools\prepare_model.py --list-models`. See [docs/USAGE_AND_BENCHMARKS.md](docs/USAGE_AND_BENCHMARKS.md).

With a prebuilt binary ZIP (containing `bin\architec.exe`, `bin\architec-q4.exe`, `bin\architec-vision.exe`, and `bin\architec-launcher.exe`), the build is skipped automatically:

```bat
setup.bat
start.bat
```

`setup.bat` flags: `--check-only` (diagnose only), `--skip-build`, `--skip-model`, `--yes` (no prompts). Once `start.bat` or `architec-launcher.exe` is running, the API is at `http://127.0.0.1:8080/v1`.

## ArcHitecture-F (`Qwen4-35B-A3B`: 10 GB VRAM to 32 GB 4-Slot Parallel + MTP)

`ArcHitecture-F` introduces `architec-q4.exe` for `unsloth/Qwen4-35B-A3B-GGUF` (**`UD-Q4_K_XL` shard 1 + standalone `engram-Q8_0.gguf_file`**, `--ple-io direct`, 64K default context, `--kv int8`):

- **10 GB VRAM / 32 GB RAM (Intel Arc B570 simulated)**: `--vram-budget-mib 9728` runs 64K context at **92.31 tok/s** decode floor without MTP and **100.51 tok/s** with embedded MTP ON (`8.46 GiB` VRAM used, `2,457` expert slots, `smoke 5/5`, 0 OOM). Even under a 5 GB extreme budget, `plan_mtp_admission` automatically disables MTP safely (`4.05 GiB`, 0 OOM).
- **Embedded `blk.40 Q5_K` MTP on Arc Pro B70 (32 GB)**: **93.53 -> 140.57 tok/s (+50.29%)** across 4 genres (code **166.09 tok/s, +78.52%**, 8K long-context **181.82 tok/s, +84.65%**, English **127.47 tok/s, +37.61%**, Japanese **110.62 tok/s, +20.11%**; 58.50% acceptance; `+682 MiB` VRAM, leaving `7.56 GiB` free).
- **`--batch auto` 4-slot parallelism on Arc Pro B70 (32 GB)**: automatically admits **4 slots** while keeping all 10,240 experts resident (`3.77 GiB` VRAM headroom), scaling aggregate throughput from `C=1: 79.06` -> `C=2: 114.93 (1.45x)` -> `C=3: 171.50 (2.17x)` -> **`C=4: 183.89 tok/s (2.33x)`** with 0 errors and 0 cross-slot leakage. On 10 GB VRAM, `--batch auto` and `--batch 4` both fall back safely to 1 slot (`97.71 tok/s`).
- **Japanese stability & Runtime Controls**: Qwen4 Language Guard (`--lang-guard auto`) reduces 300-prompt Japanese contamination from **50.33% -> 1.33%** (effective cross-lingual **0/300**, `+0 MiB` VRAM, multilingual release **27/27**). For high-temperature thinking (`T=1.0`), adding **`--top-nsigma 1.2`** eliminates residual contamination (**0/25, 0.00%**) while improving speed (**+1.88%**) and MTP acceptance (**+1.05 pt**) with preserved creative diversity (`distinct-2 = 0.6739`). Control Vector (R2) supports full per-slot isolation under `--batch auto` (`off_exact 3/3`, `on_exact 3/3`, `cross_leak 0`; recommended Q4 layer range `4..36`).

## ArcHitecture-H & ArcHitecture-L

- **`ArcHitecture-H` (generic x86-64-v3 + Arc Pro B70 / B65)**: The default build (`generic-x86_64-v3`, `build.bat`) runs on any x86-64-v3 CPU and dispatches AVX-512 / AVX-VNNI / AVX2 at run time (CPUID/XCR0). `build.bat --preset zen5-b70-native` stays available. Intel Arc Pro B65 (32 GB) is supported by design through the dynamic-probe path; community hardware reports are welcome.
- **`ArcHitecture-L` (32 GB RAM Low-DRAM Profile)**: On hosts with `<= 40 GiB` physical RAM (requiring **Windows page file >= 32 GB**, commit limit >= 56 GiB), `architec.exe` activates `memory profile=low-ram-32g` (`pin_budget_gib=0.0`, `os_headroom_gib=6.5`, `trim_ws=true`) and `architec-launcher.exe` defaults to **128K context** (`Gyro-M` pack: 83K decode floor **74.01 tok/s** = 90.5% of 64 GB baseline, min free RAM `2.62 GiB`, `smoke 5/5`).

## Target Hardware & Requirements

| Item | Requirement |
|---|---|
| CPU | Any x86-64-v3 CPU (AVX2 + FMA + F16C) for the default `ArcHitecture-H` build; AMD Zen 5 AVX-512 / VNNI / VBMI automatically used at run time |
| RAM | **64 GB** recommended for Qwen3.8 252K (`UD-IQ4_XS` / `IQ3_S`); **32 GB** supported via `ArcHitecture-L` (`Gyro-M`, 128K, page file >= 32 GB) and `ArcHitecture-F` (`Qwen4-35B-A3B`, 64K) |
| GPU | Intel Arc Pro B70 32 GB Xe2 (measured); Intel Arc Pro B65 32 GB (compatible by design); `ArcHitecture-F` additionally targets **10–12 GB Xe2 GPUs** (Intel Arc B570 / B580 simulated via `--vram-budget-mib`) |
| OS | Windows 11 24H2 |
| Toolchain (build only) | Intel oneAPI 2026 (`icx`), CMake 3.24+, Ninja |
| Python | 3.11 or newer (serve layer and model tools) |

## Architecture Overview

- `own/`: self-contained SYCL/Xe2 GPU kernels, x86-64-v3 / Zen 5 CPU kernels, HostArenaPager, low-RAM auto profile, ExpertCache, prefill/decode runtime, speculation, Language Guard, Runtime Control Vector, Win32 GUI launcher (`own/launcher/`), GGUF reader/dequant, `ACZ1` codec, and Python `:8080` server (`own/serve/`).
- `include/archi/` & `engine/`: `Qwen3.8-Flash-Next` (`architec.exe`), Vision (`architec-vision.exe`), and GUI launcher (`architec-launcher.exe`) interfaces and translation units.
- `include_q4/`, `own/q4/`, `engine_q4/`: isolated `Qwen4-35B-A3B` (`architec-q4.exe`) overlay (0-line impact on `architec.exe`).
- `tests/`: self-contained host, CPU, launcher, Q4, and B70 GPU test suites.
- `tools/`: audit (`audit_zero_deps.py`, `audit_avx512_isa.py`), model preparation (`build_pack.py`, `prepare_model.py`), and release packaging (`package_release.py`).

## Verified Benchmarks

Measured on Windows 11 24H2, AMD Zen 5 (16C/32T), Intel Arc Pro B70 32 GB, 64 GB DDR5-5600, Intel oneAPI 2026 `icx` + Ninja (`generic-x86_64-v3` single binary).

**Binaries (v1.5.0; release-build verified)**

| Item | `architec.exe` | `architec-q4.exe` | `architec-vision.exe` | `architec-launcher.exe` |
|---|---|---|---|---|
| Version | `architec-core-1.5.0` | `architec-q4-1.5.0` | `architec-vision-core-1.3.0` | `architec-launcher-1.3.0` |
| Size | ~28.52 MiB | ~29.14 MiB | ~298.0 KiB | ~0.92 MiB |
| Highlights | 92 SPIR-V images (`13,315,068 B`, `ContractionOff 13/275`), 0 bundled DLLs | SPIR-V (`ContractionOff 13/275`), MTP + 4-slot parallel + Top-$n\sigma$ + Adaptive Looped (`F-loop`), 0 bundled DLLs | Pure CPU, 3-ISA dispatch, 0 GPU DLLs, 0 resident VRAM | Pure C++20 + Win32, 0 external/GPU DLLs, F-loop UI |

**Text inference summary**

| Model / Engine | Hardware / Mode | Context | Throughput (Measured) | VRAM Free / Used |
|---|---|---|---|---|
| `Qwen3.8 UD-IQ4_XS` (`architec.exe`) | 64 GB + B70 32 GB (`spec=4`) | 32K / 252K | **81.8 / 76.8 tok/s** (prefill 13.77 / 86.48 s) | ~1,101 MiB free (`9,330` slots) |
| `Qwen3.8 IQ3_S` (`architec.exe`) | 64 GB + B70 32 GB (`spec=4`) | 32K / 252K | **82.3 / 77–80 tok/s** (prefill 12.85 / 83.19 s) | ~1,030 MiB free (`11,513` slots) |
| `Qwen3.8 Gyro-M` (`architec.exe`) | 32 GB + B70 (`ArcHitecture-L`) | 128K (83K) | **74.01 tok/s** (4K: 80.36 tok/s) | 980 MiB free (`18,966` slots) |
| `Qwen4-35B-A3B UD-Q4_K_XL` (`architec-q4.exe`) | 64 GB + B70 32 GB (MTP ON, 1-slot) | 64K | **140.57 tok/s** (+50.3%; code 166.1 / 8K 181.8) | 7,737 MiB free (`10,240` slots) |
| `Qwen4-35B-A3B UD-Q4_K_XL` (`architec-q4.exe`, `F`) | 64 GB + B70 32 GB (`--batch auto`, 64K×4 / 128K×3) | 64K / 128K | **209.2 / 211.2 tok/s** aggregate (128K solo **103.8**) | 6,701 MiB free @ 128K (`10,240` slots) |
| `Qwen4-35B-A3B` Adaptive Looped (`architec-q4.exe`, `F-loop`) | 64 GB + B70 32 GB (`Auto`, MTP ON, solo / C=4) | 64K / 128K / 252K | **102.2 / 71.2 / 78.3 tok/s** (64K×4 **138.1 tok/s**) | 6,698 MiB @ 128K / 4,944 MiB @ 252K (`1×` KV) |
| `Qwen4-35B-A3B UD-Q4_K_XL` (`architec-q4.exe`) | 32 GB + **10 GB B570 simulated** (MTP ON) | 64K | **100.51 tok/s** (MTP OFF: 92.31 tok/s) | 8.46 GiB used (`2,457` slots) |

## License

Dual-layer license (see [License](LICENSE)):

- **Engines as a whole (`architec.exe`, `architec-q4.exe`)**: `LGPL-3.0-or-later` with the GNU GPL version 3 Section 7 additional permission (linking with Intel oneAPI, Windows UCRT and MSVC runtime libraries). Texts: [LGPL-3.0](COPYING.LESSER), [GPL-3.0](COPYING).
- **Standalone self-authored components** (`architec-vision`, `architec-launcher`, `own/serve/`, `tools/`, the `ACZ1` codec, the CPU traits, the `.bat` launchers, the example config): `MIT` (`own/LICENSE`).

## Acknowledgments & Origin

ArcHitecture-core is built on the work of two upstream projects, and we thank their authors:

- **Strata** (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors)
- **XeStrata** (LGPL-3.0-or-later with GPLv3 Section 7 additional permission, Copyright (C) 2026 MistVVK and the XeStrata contributors), itself a port of Strata

It re-structures them for Windows 11 24H2 + Intel Arc Xe2 GPUs and replaces most components with independent implementations, with 0 external library links and 0 bundled external DLLs. The only ggml-derived content is a set of specification-fixed constant tables and block layouts in `own/kernels/iq_ggml_grids_mit.hpp` (MIT, Copyright (c) 2023-2026 The ggml authors; no implementation logic). Full notices: [Notice](NOTICE), [Third-party notices](THIRD_PARTY_NOTICES.md).

## Documentation

| Topic | English | 日本語 |
|---|---|---|
| Overview | [README.md](README.md) | [README.ja.md](README.ja.md) |
| GUI Launcher Manual | [GUI Guide](docs/GUI.md) | [GUI 説明書](docs/GUI.ja.md) |
| CLI Guide & Command Reference | [CLI Guide](docs/CLI.md) | [CLI 説明書・コマンドリスト](docs/CLI.ja.md) |
| Build Guide | [Build Guide](docs/BUILD.md) | [ビルド手順](docs/BUILD.ja.md) |
| Verified Benchmarks | [Benchmarks](docs/BENCHMARKS.md) | [ベンチマーク結果](docs/BENCHMARKS.ja.md) |
| Quick Usage Summary | [Usage and benchmarks](docs/USAGE_AND_BENCHMARKS.md) | — |

- [Changelog](CHANGELOG.md)
- [Notice](NOTICE)
- [LGPL-3.0](COPYING.LESSER)
- [GPL-3.0](COPYING)
- [Third-party notices](THIRD_PARTY_NOTICES.md)
- [License](LICENSE)

## 日本語概要 (Japanese Overview)

詳細版は [README.ja.md](README.ja.md) を参照してください。

**プロジェクト概要**: ArcHitecture-core `v1.5.0` は、Windows 11 24H2 ＋ Intel Arc Xe2 GPU（Arc Pro B70 / B65 32 GB、および `ArcHitecture-F` では 10〜12 GB 級 Arc B570 / B580 模擬対応）向けに構築された自己完結型の LLM 推論エンジンスイートです（二層ライセンス: `LGPL-3.0-or-later` と `MIT`）。既存の `Qwen3.8-Flash-Next` 本線（`architec.exe`・252K・64 GB / 32 GB `ArcHitecture-L`）を無改変維持しつつ、専用派生エンジン **`architec-q4.exe`（`ArcHitecture-F` / `F-loop`：`Qwen4-35B-A3B`）** により、10 GB VRAM 省環境（**92.3〜100.5 tok/s**）・内蔵 MTP（**+50.3%, 140.6 tok/s**）・B70 64K 4 並列（**209.2 tok/s**）／128K 3 並列（**211.2 tok/s**）・**Adaptive Looped Core（`F-loop`、`commit_p1` 1×KV キャッシュ、`Auto` Gear 102.2 tok/s / 4 並列 138.1 tok/s）**・Language Guard・Top-$n\sigma$・Control Vector 並列分離・厳格 `json_schema`・`ARCHI_API_KEY`・`/v1/tokenize`・純 Win32 GUI ランチャーを一体提供します。
