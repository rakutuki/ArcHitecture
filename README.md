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
![Hardware: Intel Arc Xe2 + x86-64-v3/Zen 5](https://img.shields.io/badge/hardware-Intel%20Arc%20Xe2%20%2B%20x86--64--v3%2FZen%205-blue)

**ArcHitecture-core** (`v1.20.0`) is a self-contained local LLM inference suite (all 5 inference engines, 13 binaries) and native Windows GUI launcher built for **Windows 11 + Intel Arc Xe2 GPUs** (both discrete Arc B / Arc Pro B GPUs and Core Ultra 200V integrated UMA GPUs). It runs completely standalone with zero external libraries or bundled DLLs, serving an OpenAI-compatible local API (`http://127.0.0.1:8080/v1`) with streaming, `role: "developer"` support, Tool Calling (including `｜DSML｜` parallel tool calls), multimodal Vision, strict `json_schema` structured outputs, Japanese Language Guard v2, one-click offline self-calibrated Control Vectors across all 5 engines, unified 5-engine idle VRAM eviction protection (`EvictionGuard`), dynamic DXGI shared GPU cap detection with 4-layer UMA RAM safety guards, residency-aware 3-profile MTP adaptive window hysteresis, 258V 32 GB UMA dual-flagship operation (`S ⇄ MG`), **`ArcHitecture-X` Phase XT-11 (mathematically lossless `T > 0` `--dspark-draft-temp-scale auto` default ON, full native `Q4_K` kernel suite & opt-in calibration/quantization tools)**, 7 protected factory profiles + personal profiles, startup hardware diagnosis, and 6 canonical `config/*.example.json` templates.

## Key Features

- **Guided Windows GUI & CLI**: Double-click `architec-launcher.exe` to check your hardware, download verified models with a progress bar, manage conversations, and start or stop the server—or run everything via `.bat` scripts.
- **Scales from Integrated 32 GB UMA Laptops to 32 GB Discrete Arc Pro GPUs**: Runs 252K long-context `Qwen3.8-Flash-Next` on 32 GB Arc Pro GPUs, high-speed `Qwen4-35B-A3B` across 10–32 GB discrete Arc B / Pro B GPUs, and **`ArcHitecture-S`** natively on **Intel Core Ultra 200V (Arc 140V 32 GB UMA)** laptops with zero-copy Direct I/O.
- **Drop-In OpenAI-Compatible Server**: Works out of the box with coding agents, chat clients, and OpenAI SDKs (SSE streaming, Tool Calling, Vision image input with 0 VRAM overhead, `/v1/tokenize`, `/v1/conversations`, optional `ARCHI_API_KEY`).
- **100% Self-Contained & Portable**: Zero external library dependencies, zero bundled `.dll` or model weight files, and a single `x86-64-v3` binary suite that automatically uses AVX-512 (AMD Zen 5), AVX-VNNI, or AVX2 at run time.

## Choosing a Model Profile

Select the profile that matches your PC and workload (all models can be downloaded from the GUI launcher or `download_model.bat`; see [Verified Benchmarks](docs/BENCHMARKS.md) for full numbers):

| Profile | Model (`--model`) | Recommended PC (RAM / VRAM) | Best For, Reference Speed & Warm Boot |
|---|---|---|---|
| **`ArcHitecture-H`** | `Qwen3.8-Flash-Next` (`ud-iq4-xs`) | **64 GB RAM** / 32 GB VRAM | Best Japanese accuracy, reliable Tool Calling, and **252K** long context (`v1.18.0` adaptive short **84.1** / 32K **89.1** / 128K **78.3** / 252K **72.1 tok/s**, 4-prompt weighted **80.88 tok/s**, Warm Ready **4.4 s**) |
| **`ArcHitecture-N`** | `Qwen3.8-Flash-Next` (`iq3-s`, Normal) | **64 GB RAM** / 32 GB VRAM | High-speed quality-balanced standard (`GSQ-RCO-IQ3_S`, `11,643` slots, **252K** context, `v1.18.0` adaptive short **101.4 tok/s** / 32K **83.3 tok/s**, CPU wait **9.0%**) |
| **`ArcHitecture-L`** | `Qwen3.8 Gyro-M` (`gyro-m`) | **32 GB RAM** (page file ≥ 32 GB) / 32 GB VRAM | Running Qwen3.8 **128K** context on 32 GB RAM PCs (**74 tok/s**, Warm Ready **5.6 s**) |
| **`ArcHitecture-F`** | `Qwen4-35B-A3B` (`qwen4-35b-a3b`) | **32 GB+ RAM** / **10–32 GB VRAM** | Fastest single & parallel throughput (**142.1 tok/s** weighted solo, **209.2 tok/s** 4-way; **100.5 tok/s** on 10 GB sim, Warm Ready **3.8 s**) |
| **`ArcHitecture-F-loop`** | `Qwen4-35B-A3B` + Loop Adapter | **32 GB+ RAM** / **10–32 GB VRAM** | Deeper multi-pass reasoning for hard math & algorithms (**102.6 tok/s** solo, 1× KV memory, Warm Ready **3.8 s**) |
| **`ArcHitecture-S`** | `Qwen4-35B-A3B` (`qwen4-35b-a3b-iq4-xs`) | **32 GB UMA** (Core Ultra 200V / Arc 140V) | **258V Dual-Flagship #1 (Fast Text)**: zero-env 24 GB all-resident `exec_res_` **22.5 tok/s**, 4-layer guarded partial **17.5–18.5 tok/s**, PL2 peak **31.2 tok/s**, **32K / 64K**, `--ephemeral` |
| **`ArcHitecture-X`** | `DeepSeek-V4.1-Flash-1214` (748B, `architec-x-deepseek41`) | **64 GB RAM** / 32 GB VRAM / Dual-NVMe | Flagship 3-tier 748B MoE (**Phase XT-11**: lossless `auto` draft temp-scale default ON lifts `JA4 T=0.6` to **13.30 tok/s** [`+15.9%`], `eval_cpp` **11.25** [`+11.0%`], `eval_json` **14.68** [`+5.6%`], `TV=0.00193`, building on XT-10 Zero-VRAM-Steal DSpark `L1 3,113–3,123` slots + Full L2 `37.5 GiB`, pure-JA `T=0.0` **12.7–13.3 tok/s**, Thinking ON 512 tok **10.6 tok/s** `4/4` closed, `640/640` Greedy parity, built-in native `Q4_K` kernels, 8K Prefill **295.3 tok/s**, Tool **8/8**, JSON **6/6**, pure-CPU Vision **6/6** [`0 B` VRAM], `5120d` CVec, `role: "developer"`) |
| **`ArcHitecture-M5`** | `Mistral 5 Nano Preview` (`m5-nano`, `NemoChonk-Nano-95B-A7B-Preview` `MXFP4`) | **64 GB RAM** (~13–26 GB used; 35 GB+ free) / 32 GB VRAM / NVMe | Phase M5-XT high-efficiency 95B-A7B MoE (`ja_prose` **82.3 tok/s**, Creative `T=0.85` CVec v4 ON **74.1 tok/s**, 8-cond mean **66.0 tok/s**, `52/52` lossless Greedy, `w_bf16=0 B`, **0.26 s** instant TTFT, **15–16 s** Warm Boot, text-only) |
| **`ArcHitecture-MG`** | `Meta Muse Glimmer 1.5` (`30B` Dense + `ViT-G/14` Vision + `DFlash-2`) | **32 GB VRAM (B70)** / **32 GB UMA (258V Dual-Flagship #2)** | B70 `UD-Q4_K_XL`: W2 **169.0 tok/s** (`k15` **176.0**), Tool JSON **97.1**, 4K Prefill **1,175**, **11.04 GiB** free VRAM / **258V UMA `GSQ-RCO-IQ3_XXS`**: **11.79 GiB** WS (`-9.2 GiB`), W2 **17.8 tok/s**, 4K Prefill **51.8**, on-demand Vision (`0 B` VRAM after release) |

## Quick Start (Windows)

### Option A: Native GUI Launcher (Recommended)

Extract the prebuilt release ZIP and run **`bin\architec-launcher.exe`**. From the **Environment & Build** and **Main** tabs, select a model to download and click **Start Server** (`▶`). See the [GUI Guide](docs/GUI.md) for details.

### Option B: Batch Scripts (CLI)

With a **prebuilt binary ZIP** (no compiler needed):

```bat
setup.bat
start.bat
```

When **building from source** (requires Intel oneAPI 2026 `icx`, CMake 3.24+, and Ninja):

```bat
setup.bat
build.bat
download_model.bat
start.bat
```

Once running, connect any OpenAI-compatible client to **`http://127.0.0.1:8080/v1`**. For model flags, optional runtime controls (Language Guard, Top-$n\sigma$, Control Vector), and API examples, see the [CLI Guide](docs/CLI.md).

## System Requirements

| Component | Requirement |
|---|---|
| **OS** | Windows 11 24H2 (x64) |
| **GPU** | Intel Arc Xe2 GPU: **Arc Pro B70 / B65 (32 GB)** for all profiles; **10–24 GB Arc B-Series** (`ArcHitecture-F`); **Core Ultra 200V / Arc 140V 32 GB UMA** (`ArcHitecture-S`) |
| **CPU** | Any `x86-64-v3` CPU (`AVX2 + FMA + F16C`); AMD Zen 5 `AVX-512` and `AVX-VNNI` are dispatched automatically |
| **RAM** | **64 GB** recommended for 252K `ArcHitecture-H`; **32 GB** supported via `ArcHitecture-F` (64K), `ArcHitecture-S` (32 GB UMA, 32K / 64K), and `ArcHitecture-L` (128K, Windows page file ≥ 32 GB) |
| **Python / Build** | Python 3.11+ (Intel oneAPI 2026 `icx`, CMake 3.24+, and Ninja are required only when building from source) |

## Documentation

| Topic | English | 日本語 |
|---|---|---|
| Overview | [README.md](README.md) | [README.ja.md](README.ja.md) |
| GUI Launcher Manual | [GUI Guide](docs/GUI.md) | [GUI 説明書](docs/GUI.ja.md) |
| CLI Guide & Command Reference | [CLI Guide](docs/CLI.md) | [CLI 説明書・コマンドリスト](docs/CLI.ja.md) |
| Build Guide | [Build Guide](docs/BUILD.md) | [ビルド手順](docs/BUILD.ja.md) |
| Verified Benchmarks | [Benchmarks](docs/BENCHMARKS.md) | [ベンチマーク結果](docs/BENCHMARKS.ja.md) |
| Architecture & Technical Details | [Architecture](docs/ARCHITECTURE.md) | [アーキテクチャ・技術詳細](docs/ARCHITECTURE.ja.md) |
| AI Agent PC Optimization Runbook | [AI Agent Manual (EN)](docs/AI_AGENT_OPTIMIZATION_MANUAL_EN.md) | [AI エージェント向け PC 最適化マニュアル](docs/AI_AGENT_OPTIMIZATION_MANUAL_JA.md) |

## License & Acknowledgments

ArcHitecture-core uses a dual-layer license (see [LICENSE](LICENSE) and [CHANGELOG](CHANGELOG.md)):

- **Inference engines (`architec.exe`, `architec-q4.exe`)**: `LGPL-3.0-or-later` with the GNU GPLv3 Section 7 additional permission for linking with Intel oneAPI, Windows UCRT, and MSVC runtime libraries ([LGPL-3.0](COPYING.LESSER), [GPL-3.0](COPYING)).
- **Standalone self-authored components** (`architec-ds4.exe`, `architec-ds4-vision.exe`, `architec-m5.exe`, `architec-mg.exe`, `architec-vision.exe`, `architec-launcher.exe`, `own/serve/`, `tools/`, `assets/`, `.bat` scripts, example config): `MIT` ([own/LICENSE](own/LICENSE)).

We thank the authors of **Strata** (MIT, Copyright (c) 2026 Niko1221 and contributors) and **XeStrata** (LGPL-3.0-or-later + GPLv3 Sec. 7 permission, Copyright (C) 2026 MistVVK and contributors), on whose work ArcHitecture-core was restructured with independent Windows + Intel Arc Xe2 implementations, and **The ggml authors** for the MIT specification-fixed quantization constant tables isolated in `own/kernels/iq_ggml_grids_mit.hpp`. Full notices: [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
