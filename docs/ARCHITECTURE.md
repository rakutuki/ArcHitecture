<!-- Origin: own (ArcHitecture) -->
<!-- SPDX-License-Identifier: MIT -->
# ArcHitecture-core — Architecture & Technical Details (v1.19.0)

**English** | [日本語](ARCHITECTURE.ja.md)

This document describes the internal architecture, complete 13-binary composition, unified 5-engine `EvictionGuard`, Zero-Scratch On-the-Fly XMX Prefill, cycle-ratio multi-gear / 3-profile adaptive windowing, 258V 32 GB UMA dual-flagship (`S` + `MG`) memory & 4-layer RAM safety architecture, `ArcHitecture-X` Phase XT-10 (Zero-VRAM-Steal DSpark, Win32 Job Object Full-L2 guard, JA/RRF hybrid `STRP v1`, native inline thinking budget close), runtime controls, and repository layout of **ArcHitecture-core v1.19.0**. For everyday setup and usage, start from [README](../README.md).

## 1. Engine Suite & 13-Binary Composition

ArcHitecture-core is built completely offline with **0 external library links**, **0 `FetchContent` downloads**, **0 `third_party/` directories**, **0 bundled external DLLs**, **0 static `dxgi.lib` links** (dynamic loading only), and **0 bundled model weights** (`.gguf` / `.safetensors`).

| Binary | Embedded Version | Approx. Size | License | Role & Technical Summary |
|---|---|---:|---|---|
| `architec.exe` | `architec-core-1.14.0` | ~28.86 MiB | `LGPL-3.0-or-later` (+ GPLv3 Sec. 7) | Mainline `Qwen3.8-Flash-Next` engine (`ArcHitecture-H` / `N` / `L`). 92 SPIR-V images (`13,358,940 B`), `partial_resident_cold` MTP adaptive window hysteresis (`+33.60%` weighted), `EvictionGuard`, Control Vector v4. |
| `architec-q4.exe` | `architec-q4-1.12.0` | ~29.74 MiB | `LGPL-3.0-or-later` (+ GPLv3 Sec. 7) | Dedicated `Qwen4-35B-A3B` engine (`ArcHitecture-F`, `F-loop` & `S`). Isolated `engine_q4/` overlay (96 SPIR-V images, `13,458,524 B`), dynamic DXGI shared GPU cap detection + 4-layer UMA RAM safety guards + 3-profile adaptive window (`uma_all_resident` / `dgpu_all_resident` / `partial_resident_cold`), Direct-I/O `blk.40` MTP, 4-slot batching, Adaptive Looped Core, `EvictionGuard`. |
| `architec-ds4.exe` | `architec-ds4-1.19.0` | ~6.53 MiB | `MIT` | Standalone 3-tier `DeepSeek-V4.1-Flash-1214` (748B `UD-IQ1_S + MXFP8` Dual-NVMe) engine (`ArcHitecture-X`). 9 SPIR-V images (`3,729,400 B`, `435` entries, `CO=0`, `NC=0`, `0 B` `bmg` spill), Phase XT-10 Zero-VRAM-Steal DSpark (Pinned Host USM `3.26 GiB` + `~140 MiB` Active-Only DMA Staging, `L1 +464` slots), Win32 Job Object Full-L2 guard, zero-error FP32 `1-SG WG=16 RPerSg=2` & Fused Gate+Up+SwiGLU, 4-Gear cold-L1 recovery, zero-reprefill Inline Thinking Budget Close, `5120d` CVec, `EvictionGuard`. |
| `architec-m5.exe` | `architec-m5-1.17.0` | ~2.68 MiB | `MIT` | Standalone `Mistral 5 Nano Preview` (`95B-A7B MXFP4`, text-only) engine (`ArcHitecture-M5`). 6 SPIR-V images (`1,270,156 B`, `CO=0`, `0 B` spill), Phase M5-XT Zero-Weight-Scratch FP8 XMX Prefill (`w_bf16=0 B`), committed-only `dynamic_l1`, `1-SG WG=16 RPerSg=2` Verify, B70-calibrated 4-Gear hysteresis, Hybrid `blk.40` MTP-3, `3072d` ControlVector v4, `EvictionGuard`. |
| `architec-mg.exe` | `architec-mg-1.16.4` | ~4.17 MiB | `MIT` | Standalone `Meta Muse Glimmer 1.5` (`30B` Dense 52-layer + native BF16 `ViT-G/14` Vision + `DFlash-2`) engine (`ArcHitecture-MG`). 7/10 SPIR-V images (`2.41–2.81 MB`, `CO=0`, `0 B` spill), pure-MIT GSQ-RCO all 15 quant types, SLM codebook & zero-bank-conflict `KC=128 GRF-128` XMX, DFlash `Q6_K` XMX 4-Gear, 258V UMA partial `MapViewOfFile` (`-9.2 GiB`) & on-demand Vision (`0 B` VRAM after release), `6656d` Dual-Mode Zero-Regraph CVec, `EvictionGuard`. |
| `architec-vision.exe` | `architec-vision-core-1.3.0` | ~298.0 KiB | `MIT` | Pure-CPU multimodal Vision encoder (Qwen3.8 & Qwen4 `mmproj`) with 3-ISA runtime dispatch (`avx512` / `avxvnni` / `avx2`), 0 GPU DLLs, 0 resident VRAM. |
| `architec-ds4-vision.exe` | `architec-ds4-vision-1.12.0` | ~331.0 KiB | `MIT` | Pure-CPU `DeepSeek-ViT` multimodal image encoder for `ArcHitecture-X` (`Q8_0` weights × `FP32` activations, `0 B` resident VRAM). |
| `architec-ds4-quant.exe` | `architec-ds4-quant-1.12.0` | ~190 KiB | `MIT` | Pure-CPU quantization & pack utility for `ArcHitecture-X` (0 GPU DLLs). |
| `architec-launcher.exe` | `architec-launcher-1.3.0` | ~1.46 MiB | `MIT` | Pure C++20 + Win32 native GUI launcher (all 7 factory profiles `X/H/N/M5/L/S/MG`, 258V dual-flagship guidance & DXGI `Shared GPU Cap` telemetry, UMA `GSQ-RCO-IQ3_XXS` auto-priority, 5120d/6656d/3072d/2560d/2048d CVec calibration, 0 GPU DLLs). |
| `architec-device.exe`, `architec-gguf.exe`, `architec-dequant.exe`, `architec-plan.exe` | — | ~74–871 KiB | `LGPL-3.0+` / `MIT` | 4 standalone CLI utilities for SYCL/CPU capability probing, offline GGUF inspection, dequantization self-tests, and VRAM placement planning. |

### Host CPU Portability (`generic-x86_64-v3`)
The default build (`generic-x86_64-v3`) compiles generic translation units strictly for `x86-64-v3` (`AVX2 + FMA + F16C`) while isolating AVX-512 kernels into seven allow-listed translation units (`expert.cpp`, `iq_avx512.cpp`, `tq_avx512.cpp`, `pinned_copy_avx512.cpp`, `vision_kernels_avx512.cpp`, `ds4_iq1s_avx512.cpp`, `m5_mxfp4_avx512.cpp`). Runtime CPUID/XCR0 probing automatically selects **AMD Zen 5 AVX-512 / VNNI / VBMI**, **AVX-VNNI**, or **AVX2**, verified mechanically via `tools/audit_avx512_isa.py` (`0` AVX-512 instructions in generic objects) and `69/69 × 2` (default and `ARCHI_FORCE_AVX2=1`) CTest runs.

## 2. Profile & Engine Internals

### 2.1 `ArcHitecture-H` (Mainline `Qwen3.8-Flash-Next` on 64 GB RAM + 32 GB VRAM)
- Runs `UD-IQ4_XS` (4 shards + embedded 51B Engram `IQ4_NL`, `9,330–9,355` resident expert slots) or `IQ3_S` (`11,513` slots) up to **252K context** on 64 GB RAM + Intel Arc Pro B70 / B65 (32 GB).
- Combines custom SYCL/Xe2 GPU kernels (`R_all` own-kernel GPU share `97.0%` at 32K / `98.3%` at 252K), `HostArenaPager`, dynamic `ExpertCache`, **`partial_resident_cold` MTP adaptive window hysteresis** (`--mtp-adaptive-window auto`: suppresses wasteful cold-expert fetches on low-confidence drafts, lifting B70 weighted throughput from `60.54 → 80.88 tok/s [+33.60%]` and cutting CPU cold-wait occupancy from `49% → 30%`; exact 0-ULP parity when MTP is OFF), and `ACZ1`-compressed conversation KV checkpointing.

### 2.2 `ArcHitecture-L` (32 GB RAM Low-DRAM Profile)
- On hosts with `<= 40 GiB` physical RAM (requiring a **Windows page file >= 32 GB**, commit limit `>= 56 GiB`), `architec.exe` automatically activates `memory profile=low-ram-32g` (`pin_budget_gib=0.0`, `os_headroom_gib=6.5`, `trim_ws=true`) and `architec-launcher.exe` defaults to **128K context**.
- Paired with `Gyro-M` (`TQ2_T` + Hadamard + 51B Engram `Q8_0`), it keeps `18,966` expert slots in VRAM and achieves **74.01 tok/s** at 83K context (`90.5%` of the 64 GB baseline).

### 2.3 `ArcHitecture-F` (`Qwen4-35B-A3B` Dedicated Engine: 10 GB to 32 GB VRAM)
`architec-q4.exe` targets `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_XL` shard 1 + standalone `engram-Q8_0.gguf_file`, 40 layers = 30 GDN + 10 QSA, 256 experts / top-8, `--ple-io direct`, `--kv int8`):
- **Isolated overlay**: `engine_q4/core/{layer_q4,session_q4,native_head_q4}.cpp` decouples Qwen4 hot-path fusions (`D1-2` K/Q norm+RoPE fusion) with **0 lines modified** in mainline `engine/`.
- **Continuous VRAM budgeting (`--vram-budget-mib`)**: Scales cleanly from **10 GB VRAM / 32 GB RAM** (Arc B570 sim: **100.51 tok/s** with MTP ON, `2,457` slots) through **12–24 GB** presets in one binary.
- **Direct-I/O double-buffered `blk.40 Q5_K` MTP & `dgpu_all_resident` adaptive window**: Unbuffered double-buffered I/O shortens `blk.40` MTP loading from `0.42 s → 0.16–0.20 s`. When all `10,240` experts reside in discrete VRAM, **`dgpu_all_resident`** early-break hysteresis activates automatically by default, achieving **142.05 tok/s** weighted solo (**209.20 tok/s** 4-way at 64K; **211.22 tok/s** 3-way at 128K) on B70.

### 2.4 `ArcHitecture-F-loop` (Adaptive Looped Core on `architec-q4.exe`)
Activated when an optional `loop_sidecar.safetensors` adapter (`rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B`) is supplied via `--loop-adapter`:
- **3-segment recurrence & `commit_p1` 1× KV/GDN cache**: Splits the 40 layers into Prelude `L0..11`, recurrent Core `L12..27` (up to 3 passes), and Coda `L28..39`, committing Pass-1 (`pass=0`) anchor states for **`0 MiB`** extra KV growth from 32K to 128K/252K.
- **Dynamic `Auto` Gear & Control Vector `loop_pass == 0` guard**: 5 static SYCL subgraphs driven by L27 syndrome thresholds (`tau_p1=2.536153`, `tau_p2=2.607781`) deliver **102.22 tok/s** solo, **138.59 tok/s** 4-way, and **92.3%** completed-item accuracy on `high`-effort reasoning, applying Control Vector v4 strictly on `loop_pass == 0`.

### 2.5 `ArcHitecture-S` (`ArcHitecture-Small`: Core Ultra 200V / 32 GB UMA Dynamic DXGI All-Resident & 4-Layer RAM Safety Guards)
When `architec-q4.exe` detects an integrated GPU (e.g. Intel Core Ultra 7 258V / Arc 140V 32 GB UMA; `own/q4/runtime/q4_uma_policy_q4.hpp`, Kill-Switch `ARCHI_UMA_DISABLE=1`), it self-configures with zero manual environment variables:
- **Dynamic DXGI shared GPU cap probing (`static_dxgi == False`) & automatic `ARCHI_HC_Q8`**: Dynamically loads `dxgi.dll` via `LoadLibraryW` to probe Windows' shared GPU memory ceiling (`18 GB` default vs `24 GB` expanded cap) across both `LOCAL` and `NON_LOCAL` segments, while automatically enabling `ARCHI_HC_Q8` on UMA to reclaim **`0.62 GiB`** of BF16 HC projection memory into the expert cache.
- **24 GB expanded all-resident `exec_res_` & `uma_all_resident` adaptive window**: When strict free physical RAM headroom (`16.25 GiB + mtp_bind + 3,072 MiB`) is available right before cache allocation, all `10,240/10,240` experts load into `usm_host` slabs, L2 and async L1 hot-swap automatically turn off, and the zero-doorbell single SYCL graph `exec_res_[T]` launches with the **`uma_all_resident`** profile (**`22.50 tok/s`** on 258V, `+14.97%` vs `off`).
- **4-Layer UMA RAM Safety Guards (0 freezes / 0 virtual-memory exhaustion)**:
  1. **Layer 1 (Partial-resident fallback cap)**: Under segmented partial residency, expands `graph_reserve(W=4)` to `3,072 MiB` and caps allocations at the conservative `total_phys/2 + 1024 MiB` (`17,163 MiB`) limit instead of over-committing the 24 GB DXGI quota.
  2. **Layer 2 (Strict all-resident admission margin)**: Automatically falls back to safe partial residency when free RAM is below threshold (`7,025–7,413` slots, `17.47–18.48 tok/s` — `+114% to +126%` over `v1.17.0` default `8.17 tok/s`), logging the exact RAM headroom needed.
  3. **Layer 3 (3-stage runtime RAM guard)**: Hard startup guard (`avail_phys < 3.0 GiB`), pre-capture graph window shrink (`< 2.0 GiB` for new `T > 1` graphs), and mid-decode pressure release (`< 1.5 GiB` frees L2 immediately; `< 768 MiB` aborts cleanly with `finish="oom_guard"`). Verified continuously on 258V with minimum `avail_phys >= 3.11 GiB` and 0 freezes.
  4. **L1/L2/L3 zero-copy 1× hierarchy & frequency-calibrated `draft_vocab`**: `FILE_FLAG_NO_BUFFERING` Direct I/O slabs, non-WDDM L2 Victim/LRU, and 32K `draft_vocab` (`52.5 MiB`) keep WorkingSet bloat at `0.00 GiB`.

### 2.6 `ArcHitecture-M5` (`Mistral 5 Nano Preview`: `engine_m5/` & `own/m5/` / Phase M5-XT)
Standalone MIT engine (`architec-m5-1.17.0`) for `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF` (`MXFP4`, 40 layers, 512 experts, `3072d`, 32K recommended / 262K structural support, text-only):
- **Zero-Weight-Scratch On-the-Fly Per-Row FP8 XMX Prefill (`w_bf16 == 0 B`)**: Eliminates the legacy `4 MiB` BF16 weight scratch and strip-split launches via a fused `Fp8RowOnTheFlyXmxGemmKernel` (coalesced `uint4` loads, pure-ALU FP8→BF16 conversion, zero-bank-conflict `LDN=WN+8` SLM, ping-pong `slm_w` epilogue), yielding `+4.0% to +5.5%` prefill speedup, `kl16 = 0.000000` (exact Top-1 match), `L1 = 8,038` slots, and `+31 MiB` free VRAM.
- **Committed-Only `dynamic_l1` & `1-SG WG=16 RPerSg=2` Verify GEMV**: Updates dynamic routing statistics strictly from committed tokens and promotes 0-ULP-exact `Fp8RowGemvMultiRowKernel<NC, 2>` (`W=2..5`) as default.
- **B70-Calibrated 4-Gear Asymmetric Hysteresis (`--m5-gear-policy dynamic|legacy`)**: Uses cumulative survival probability $q_{\text{cum}}$ gating, high-cold MoE penalties (avoiding the `W=3 → W=4` cold cliff), and LOOK 5-gram cooldown overrides to reach **`66.00 tok/s`** 8-condition mean (`+11.80%` vs `legacy`, `1.96×` vs `OFF`), **`82.32 tok/s`** `ja_prose`, **`74.12 tok/s`** Creative `T=0.85` (CVec v4 ON), and **`52/52` (`100%`) 0-mismatch** Greedy parity.
- **Hybrid `blk.40` MTP-3 + zero-commit `ro_map` pack cache + `EvictionGuard`**: `14.9–16.4 s` warm boot, `90.0%` out-of-the-box L1 hit rate via Factory profile, and `--serve` startup graph prewarm (`0.26–0.30 s` initial TTFT).

### 2.7 `ArcHitecture-MG` (`Meta Muse Glimmer 1.5` 30B Dense: `engine_mg/` & `own/mg/` / Phase MG-6 & MG-6.1)
Standalone MIT engine (`architec-mg-1.16.4`) for `Meta Muse Glimmer 1.5` (30B Dense, 52 layers = 39 Local SWA `W=2048` + 13 Global NoPE, `6656d`, GQA `16:1`, native 50-layer BF16 `ViT-G/14` Vision, and 5-layer non-causal Block-Diffusion `DFlash-2`):
- **Pure-MIT GSQ-RCO All 15 Quant Types & Zero-Bank-Conflict `KC=128 GRF-128` XMX**: Supports all 15 quant types (`Q8_0, Q2_K, Q3_K, Q4_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, Q2_0`) via `MgCodebookTraits` (SLM codebook preload, register SWAR `bitselect`, 2-op `popcount` sign parity ALU) and zero-bank-conflict `KC=128 GRF-128` 3-tier XMX with `d_bf16_scratch_ == 0 B`, `0 B` `ocloc` register spill (`bmg/lnl`), and `-74.3%` smaller SPIR-V.
- **VNNI INT8 XMX & `DFlash-2` `K=15/M=16` 4-Gear (`Q6_K` XMX integrated)**: On B70 `UD-Q4_K_XL`, `2D M-Split Shared-B SGM=2 HALF128` delivers **`169.03 tok/s`** Pure Algorithm Code (`k15` `176.01`, `5.59×`), **`97.11 tok/s`** Tool JSON, **`1,175.35 tok/s`** 4K Prefill (`C=1024`), and **`11,303 MiB`** free VRAM. Integrating the 4 `Q6_K` tensors inside DFlash `Q4_K` into Zero-Scratch XMX lifts `GSQ-RCO-IQ3_XXS` to **`79.21 tok/s`** W2 (`+108.4%`) / **`44.67 tok/s`** W1 (`+100.5%`) on B70 and **`17.83 tok/s`** W2 (`+83.1%`) / **`51.80 tok/s`** 4K Prefill (`+142.1%`) on 258V PL1 17W.
- **258V 32 GB UMA Partial `MapViewOfFile` & On-Demand Vision**: On UMA hosts, releases the full-file mapping and partially remaps only the 64 KiB-aligned `token_embd` (`2.50 GiB`, DFlash mapped `0 B`), cutting WorkingSet to **`11.791 GiB` (`-9.2 GiB`)**. On-demand Vision (`--mmproj`) allocates GPU buffers only during image encoding and releases VRAM back to **`0 B`** immediately afterward, enabling **258V dual-flagship operation** alongside `ArcHitecture-S`.
- **`6656d` Dual-Mode Zero-Regraph Control Vector**: Dynamic switching across 4 profiles (`strict_guard` `additive_rms L20..42 s=0.35`, `standard`, `coding_agent`, `creative` `project_orth L08..46 s=1.00`) triggers **`0`** SYCL Command Graph recaptures.

### 2.8 `ArcHitecture-X` (`DeepSeek-V4.1-Flash-1214` 748B: `engine_ds4/` & `own/ds4/` / Phase XT-10)
Standalone MIT 3-tier engine (`architec-ds4-1.19.0`) for 748B MoE (`UD-IQ1_S` P320 + `MXFP8` + Engram + Compact DSpark on Dual-NVMe, 64 GB RAM + B70 32 GB):
- **Zero-VRAM-Steal DSpark (Active-Only VRAM DMA Staging) & Win32 Job Object Full-L2 Guard (XT-10A)**: Places the 3-layer DSpark Routed Experts (`3.26 GiB`) in 64 B-aligned Pinned Host USM and stages only the active Top-3 experts per layer into a `~140 MiB` VRAM buffer, reclaiming `3.13 GiB` VRAM into **`+464` target L1 slots** (`2,659 → 3,123`, `draft 13.23 ms/r`). Win32 `QueryInformationJobObject` + `GetProcessMemoryInfo` commit headroom probing automatically routes excess L2 slabs into `0 B`-commit `PAGE_READONLY` file mappings, letting **`37.50 GiB` Full L2 (`5,356` slots, `66.2%` L1+L2 residency) + `512 MiB` Engram** start cleanly even inside `50 GiB` Windows Job Objects (`>= 6.18 GiB` free physical RAM).
- **JA / RRF Hybrid `STRP v1` & Cold-L1 Recovery 4-Gear (XT-10B / XT-10C)**: Clean disjoint 24-prompt calibration (`tools/calibrate_ds4_ja_profile.py`) with optional Reciprocal Rank Fusion against `expert-profile-init.bin`, automatic profile discovery (`learned → ja-v1 → init`), Gear-1 accepted-path L1 promotion unlock (`demoted_l1_guard = (gear_ == 0u)`), and `Ds4TreeGearController` unobserved-gear staleness decay + periodic Gear `1 → 2` warm probing enable rapid recovery from initial cold-L1 spikes (`--gear1-minitree 1` preserved as opt-in Kill-Switch; default OFF per B70 empirical winner).
- **Zero-Error FP32 `1-SG WG=16 RPerSg=2` & Fused Gate+Up+SwiGLU (XT-10D)**: Builds on Zero-Scratch XMX Prefill (`-172 MiB`) with `Ds4VerifyFp32Sg16R2ZeroBarrierKernel` (`RPerSg=2`, halving X cache loads) and `Ds4FusedGateUpSwigluFp32Sg16ZeroBarrierKernel` (`M=2..8, N >= 1024`, exact P0-4 SwiGLU), achieving `0 B` register spill across all 878 `bmg` kernels and **`640/640` (100% exact)** Greedy parity.
- **Zero-Reprefill Native Inline Thinking Budget Close, `5120d` CVec & Pure-CPU Vision (XT-10E)**: Injects `think_close_ids` (`\n</think>\n\n`) inline inside the decode loop upon reaching the `<think>` budget (`4/4` closed & answered in Japanese at 512 tok), alongside Win32 GUI 5120d CVec self-calibration and `architec-ds4-vision.exe` (`0 B` VRAM).

## 3. Unified 5-Engine Safety, OpenAI API Contract & Optional Runtime Controls

### 3.1 Unified `EvictionGuard` Across All 5 Inference Engines
`own/runtime/eviction_guard_b70.hpp` is integrated uniformly across `architec.exe`, `architec-q4.exe`, `architec-ds4.exe`, `architec-m5.exe`, and `architec-mg.exe`:
- **Console QuickEdit prevention** (`disable_console_quick_edit()`) eliminates accidental stdout stalls.
- **Stage 1 clean WorkingSet trim** + `64 B` GPU touch buffer protects against Windows WDDM ~60 s idle VRAM eviction.
- **Trigger 2 lock-free 5 s dead-man watchdog (`0xE000004D`)** detects hangs and returns 100% of VRAM cleanly.

### 3.2 OpenAI-Compatible API Contract (`role: "developer"` Support)
`own/serve/` supports OpenAI's `role: "developer"` message role uniformly across all codecs (`DeepSeek-V4.1`, ChatML, Qwen3.8 / Qwen4, Mistral 5, and Muse Glimmer 1.5), mapping it cleanly to canonical system instructions for drop-in compatibility with modern coding agents and OpenAI SDKs.

### 3.3 Optional Runtime Controls (Zero Overhead & 0-ULP Parity When OFF)
- **Japanese Language Guard v2 (`--lang-guard auto|ja|ja-hard`, Kill-Switch `ARCHI_LANG_GUARD=0`)**: Protects JIS X 0213:2004, `0/30` false releases on topical mentions, Think-Lite `0.5x` inside `<think>`, and `27/27` foreign-language auto-release.
- **Top-$n\sigma$ Sampling (`--top-nsigma <n>` / `ARCHI_TOP_NSIGMA`, Q4)**: `0 B` extra VRAM, `1.2` recommended for high-temperature thinking.
- **Runtime Control Vector v2 / v4 (`--cvec-enabled on|off`, Kill-Switch `ARCHI_CVEC_ENABLE=0`)**: Supports Qwen3.8 (`2560d`), Qwen4 (`2048d`), `ArcHitecture-X` (`5120d`), `ArcHitecture-M5` (`3072d` v4 Rank-1..6 `branch_writes`), and `ArcHitecture-MG` (`6656d` Dual-Mode Zero-Regraph) with `0` SYCL Command Graph recaptures on dynamic scale updates.

## 4. Repository Structure

- `own/`: MIT self-authored SYCL/Xe2 GPU kernels, `x86-64-v3` / Zen 5 CPU kernels, `HostArenaPager`, `EvictionGuard` (`own/runtime/eviction_guard_b70.hpp`), `ExpertCache`, pure Win32 GUI launcher (`own/launcher/`), `:8080` OpenAI API server (`own/serve/`), and engine support layers (`own/q4/`, `own/ds4/`, `own/m5/`, `own/mg/`, `own/vision/`). Only `own/kernels/iq_ggml_grids_mit.hpp` holds ggml-derived specification-fixed quantization tables (MIT, pure data).
- `include/archi/` & `engine/`: Interfaces and translation units for mainline `architec.exe`, `architec-vision.exe`, and standalone CLI utilities.
- `include_q4/`, `engine_q4/`: Isolated `Qwen4-35B-A3B` (`architec-q4.exe`) overlay (see `docs/Q4_ISOLATION_INVENTORY.md`).
- `engine_ds4/`, `engine_m5/`, `include_mg/`, `engine_mg/`: Standalone MIT inference engines (`architec-ds4.exe`, `architec-m5.exe`, `architec-mg.exe`).
- `config/`: 6 canonical clean templates with zero local machine paths (`architec.example.json`, `architec-x.example.json`, `architec-m5.example.json`, `architec-mg.example.json`, `architec-258v-s-24gb.example.json`, `architec-258v-mg-iq3xxs.example.json`).
- `assets/`: Original MIT vector icon masters (`icon_master.svg`, `favicon.svg`) and `m5-expert-profile-factory.json`.
- `docs/`: Bilingual user, CLI, build, benchmark (`v1.19.0`), architecture, and AI-agent optimization guides.
- `tests/`: Self-contained C++/SYCL (`69` CTest targets) and Python (`574+` `pytest`) test suites.
- `tools/`: 20-gate compliance & ISA auditors (`audit_zero_deps.py`, `audit_avx512_isa.py`), model setup (`prepare_model.py`, `build_pack.py`), `ArcHitecture-X` JA/RRF `STRP v1` calibration (`calibrate_ds4_ja_profile.py`), Control Vector calibration & inspection (`calibrate_cvec.py`, `calibrate_mg_cvec.py`, `import_m5_cvec_recipe.py`, `import_mg_cvec_recipe.py`, `inspect_mg_gguf.py`), `draft_vocab` builder (`make_draft_vocab.py`), and reproducible packager (`package_release.py`).

See also: [README](../README.md) | [GUI Guide](GUI.md) | [CLI Guide](CLI.md) | [Build Guide](BUILD.md) | [Benchmarks](BENCHMARKS.md)
