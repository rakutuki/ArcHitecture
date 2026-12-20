<!-- Origin: own (ArcHitecture) -->
<!-- SPDX-License-Identifier: MIT -->
# ArcHitecture-core — Architecture & Technical Details

**English** | [日本語](ARCHITECTURE.ja.md)

This document describes the internal architecture, binary composition, hardware scaling mechanisms, runtime controls, and repository structure of **ArcHitecture-core v1.14.0**. For everyday setup and usage, start from the top-level [README](../README.md).

## 1. Engine Suite & Binary Composition

ArcHitecture-core is built completely offline with **0 external library links**, **0 `FetchContent` downloads**, **0 `third_party/` directories**, **0 bundled external DLLs**, and **0 bundled model weights** (`.gguf` / `.safetensors`).

| Binary | Embedded Version | Approx. Size | License | Role & Technical Summary |
|---|---|---:|---|---|
| `architec.exe` | `architec-core-1.14.0` | ~28.52 MiB | `LGPL-3.0-or-later` (+ GPLv3 Sec. 7) | Mainline `Qwen3.8-Flash-Next` engine (`UD-IQ4_XS` / `IQ3_S` / `Gyro-M`). 92 SPIR-V device images (`13,315,068 B`, `ContractionOff 13/275`), offline clean build in ~89.9 s. |
| `architec-q4.exe` | `architec-q4-1.12.0` | ~29.33 MiB | `LGPL-3.0-or-later` (+ GPLv3 Sec. 7) | Dedicated `Qwen4-35B-A3B` engine (`ArcHitecture-F`, `F-loop` & `S`). Isolated `engine_q4/` overlay (`96` SPIR-V images, `ContractionOff 13/275`), embedded MTP, 4-slot batching, Adaptive Looped Core, 3-tier UMA. |
| `architec-m5.exe` | `architec-m5-1.14.4` | ~2.1 MiB | `MIT` | Standalone `Mistral 5 Nano Preview` (`95B-A7B MXFP4`, text-only) engine. Isolated `engine_m5/` + `own/m5/` (`5` SPIR-V images, `ContractionOff=0`), Xe2 XMX DPAS, Doorbell SYCL Command Graph, zero-commit `ro_map` pack cache, `hc_head_read`-weighted 3-stream & On-Policy steered tap, Rank-1..6 `branch_writes` surgical (`B08..B36`) Control Vector v4 projection & 3-mode behavior profiles (`standard`/`creative`/`reasoning`). |
| `architec-vision.exe` | `architec-vision-core-1.3.0` | ~298.0 KiB | `MIT` | Pure-CPU multimodal Vision encoder with 3-ISA runtime dispatch (`avx512` / `avxvnni` / `avx2`), 0 GPU DLLs, and 0 resident VRAM (supports both Qwen3.8 and Qwen4 `mmproj`). |
| `architec-launcher.exe` | `architec-launcher-1.3.0` | ~0.92 MiB | `MIT` | Pure C++20 + Win32 native GUI launcher with embedded multi-size icon (`16/32/48/256 px`), live telemetry, 5-model onboarding, conversation manager, and pre-launch GGUF/adapter checks. |
| `architec-device.exe`, `architec-gguf.exe`, `architec-dequant.exe`, `architec-plan.exe` | — | ~74–871 KiB | `LGPL-3.0+` / `MIT` | Standalone CLI utilities for SYCL/CPU capability probing, offline GGUF inspection, dequantization self-tests, and VRAM placement planning. |

### Host CPU Portability (`generic-x86_64-v3`)
The default build (`generic-x86_64-v3`) compiles generic translation units strictly for `x86-64-v3` (`AVX2 + FMA + F16C`) while isolating AVX-512 kernels into five dedicated translation units (`expert.cpp`, `iq_avx512.cpp`, `tq_avx512.cpp`, `pinned_copy_avx512.cpp`, `vision_kernels_avx512.cpp`). At run time, CPUID/XCR0 probing automatically selects **AMD Zen 5 AVX-512 / VNNI / VBMI**, **AVX-VNNI**, or **AVX2**, verified mechanically via `tools/audit_avx512_isa.py` (`0` AVX-512 instructions in generic objects) and `44/44` CTest suites.

## 2. Profile & Engine Internals

### 2.1 `ArcHitecture-H` (Mainline `Qwen3.8-Flash-Next` on 64 GB RAM + 32 GB VRAM)
- Runs `UD-IQ4_XS` (4 shards + embedded 51B Engram `IQ4_NL`, `9,330` resident expert slots) or `IQ3_S` (`11,513` slots) up to **252K context** on 64 GB RAM + Intel Arc Pro B70 / B65 (32 GB).
- Combines custom SYCL/Xe2 GPU kernels (`R_all` own-kernel GPU share `97.0%` at 32K / `98.3%` at 252K), `HostArenaPager`, dynamic `ExpertCache`, speculative decoding (`spec=4`), and `ACZ1`-compressed conversation KV checkpointing.

### 2.2 `ArcHitecture-L` (32 GB RAM Low-DRAM Profile)
- On hosts with `<= 40 GiB` physical RAM (requiring a **Windows page file >= 32 GB**, commit limit `>= 56 GiB`), `architec.exe` automatically activates `memory profile=low-ram-32g` (`pin_budget_gib=0.0`, `os_headroom_gib=6.5`, `trim_ws=true`) and `architec-launcher.exe` defaults to **128K context**.
- Paired with the `Gyro-M` pack (`TQ2_T` + Hadamard + 51B Engram `Q8_0`), it keeps `18,966` expert slots in VRAM and achieves **74.01 tok/s** at 83K context (`90.5%` of the 64 GB baseline) with `2.62 GiB` minimum free physical RAM.

### 2.3 `ArcHitecture-F` (`Qwen4-35B-A3B` Dedicated Engine: 10 GB to 32 GB VRAM)
`architec-q4.exe` targets `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_XL` shard 1 + standalone `engram-Q8_0.gguf_file`, 40 layers = 30 GDN + 10 QSA, 256 experts / top-8, `--ple-io direct`, `--kv int8`):
- **Isolated overlay**: `engine_q4/core/{layer_q4,session_q4,native_head_q4}.cpp` decouples Qwen4 orchestration and hot-path fusions (`D1-2` K/Q norm+RoPE fusion) with **0 lines modified** in mainline `engine/`.
- **Continuous VRAM budgeting (`--vram-budget-mib`)**: Scales down to **10 GB VRAM / 32 GB RAM** (`--vram-budget-mib 9728`, Intel Arc B570 simulated: **100.51 tok/s** with MTP ON, `8.46 GiB` VRAM used, `2,457` expert slots, 0 OOM) and **12–24 GB** presets (`b580-12gb`, `pro-b50-16gb`, `pro-b60-24gb`). Under extreme low-VRAM budgets, `plan_mtp_admission` automatically disables MTP safely.
- **Embedded `blk.40 Q5_K` MTP**: Reads the MTP draft head directly from the main GGUF (`+682 MiB` VRAM, no extra download) with EMA-adaptive draft chains (`K=2..4`) and Suffix Drafter cooperation, delivering **+50.29%** overall decode speedup on B70 (**140.57 tok/s**; code **166.09 tok/s**, 8K **181.82 tok/s**).
- **Multi-slot parallelism (`--batch auto`)**: Zero-doorbell all-resident batch graphs admit **4 concurrent slots at 64K** (**209.20 tok/s** aggregate) and **3 slots at 128K** (**211.22 tok/s** aggregate) on B70 32 GB with all `10,240` experts resident, Startup cold-JIT MTP warmup, and non-crashing per-slot MTP fallback.

### 2.4 `ArcHitecture-F-loop` (Adaptive Looped Core on `architec-q4.exe`)
When an optional `loop_sidecar.safetensors` adapter (`rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B`) is supplied via `--loop-adapter`:
- **3-segment recurrence**: Splits the 40 layers into Prelude `L0..11`, recurrent Core `L12..27` (12 GDN + 4 QSA, up to 3 passes), and Coda `L28..39`, with load-time pre-folded 4-stream entry and cross-pass mixers (`L15, 19, 23, 27`), coalesced `uint32` BF16-pair `lowrank_delta`, and single-pass fused `rms_blend` epilogues.
- **`commit_p1` 1× KV/GDN cache**: Commits the Pass-1 (`pass=0`) anchor state so KV/GDN memory growth remains **1.00× (`0 MiB` extra KV growth from 32K to 128K/252K)**, leaving `6,698 MiB` free VRAM at 128K and `4,944 MiB` free at 252K on B70 32 GB.
- **Dynamic `Auto` Gear & MTP window equivalence**: Uses 5 static SYCL subgraphs driven by the L27 4-stream hyper-connection syndrome (`tau_p1=2.536153`, `tau_p2=2.607781`) to exit early on easy tokens while looping up to 3 passes on hard reasoning steps (**102.22 tok/s** solo, **138.59 tok/s** 4-way, **50.0%** `high`-effort reasoning accuracy / **92.3%** on completed items), with anchor GDN/QSA rollback keeping parallel MTP verification windows (`W=1..8`) mathematically equivalent to 1-token sequential decode.

### 2.5 `ArcHitecture-S` (`ArcHitecture-Small`: 3-Tier UMA Zero-Copy 1× Path for Core Ultra 200V / 32 GB UMA)
When `architec-q4.exe` detects an integrated GPU via `ext_oneapi_is_integrated_gpu` (`own/q4/runtime/q4_uma_policy_q4.hpp`, Kill-Switch `ARCHI_UMA_DISABLE=1`; 100% inactive on discrete GPUs), it activates a 3-tier zero-page-cache memory hierarchy tailored for 32 GB LPDDR5X UMA hosts (Intel Core Ultra 7 258V / Arc 140V 16 GB):
- **Empirical WDDM residency budget & automatic policy**: Caps GPU-resident `usm_host` allocation safely below the Windows WDDM combined USM ceiling (`total_phys/2 + 1024 MiB`, override `ARCHI_UMA_WDDM_CAP_MIB`) while preserving real-time OS `avail_phys >= 3.0 GiB`. Minimizes SYCL Graph windows (`--spec 4 --suffix-draft 0 --lookup-chain 0`), caps CPU workers (`--pool-workers 3`) to prevent GPU bandwidth starvation, and defaults to `--pcie-frac 1.00`.
- **L1 (`usm_host` Direct I/O 1× slab)**: Allocates 2 GiB-chunked 4 KiB-aligned `usm_host` slabs (`engine_q4/core/expert_cache_q4.cpp`) and loads `experts.bin` directly with 4-thread `FILE_FLAG_NO_BUFFERING` (`own/q4/memory/q4_uma_direct_loader.hpp`, `2,980–3,006 MB/s`, 0 OS file-cache duplication), disabling `trim_ws` on zero-copy slabs so Windows does not evict resident slabs to Standby.
- **L2 (bounded non-WDDM Victim/LRU RAM cache)**: Holds up to `2,048 MiB` of evicted L1 victims and recent cold misses inside ordinary process RAM (outside the WDDM GPU residency limit, dynamically shrunk to maintain `avail_phys >= 3.5 GiB`, override `ARCHI_UMA_L2_MIB`).
- **L3 (`OVERLAPPED` NVMe Direct I/O + zero-`MapViewOfFile` wrappers)**: Issues queue-depth parallel `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` reads with upfront batch validation and guaranteed `CancelIoEx` + `GetOverlappedResult` draining, wrapped via `UmaDirectPrefillSource` / `UmaDirectDecodeSource` so WorkingSet growth during inference stays at **`0.00 GiB`** without touching mainline `engine/`.
- **Frequency-calibrated `draft_vocab` (`tools/make_draft_vocab.py` + `--draft-vocab PATH|off`)**: Pure-stdlib GGUF GPT-2 byte-level BPE subset generator protecting 100% of special tokens, byte fragments, Japanese kana/punctuation (`5,684/5,684`), and JIS CP932 single kanji (`3,773/3,773`), shrinking the MTP draft head from `397.9 MiB` (`248K`) to `52.5 MiB` (`32K`, `7.58×`) with host-side `O(N)` bounds & duplicate validation before GPU `gather_rows` (0-ULP and 0 B overhead when OFF).

### 2.6 `ArcHitecture-M5` (`Mistral 5 Nano Preview`: `engine_m5/` & `own/m5/`)
Standalone MIT engine targeting `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF` (`MXFP4`, 40 layers, 512 routed experts, `3072d` hidden size, 32K context, text-only):
- **3-stream Wide Residual & 32-layer GDP 3-Householder**: Maintains 3 hyper-connection residual streams with 32 GDP layers applying 3-Householder orthogonal mixing.
- **8-layer DSA SLM Radix Top-2048 + 32-Head Split-K GQA**: Uses shared-local-memory Radix Top-2048 dynamic sparse attention selection paired with 32-head Split-K grouped-query attention.
- **Per-Row FP8→BF16 lossless Xe2 XMX DPAS**: Quantizes dense trunks to FP8 with per-row scaling, expanding losslessly to BF16 inside Intel Xe2 XMX DPAS systolic units.
- **Doorbell SYCL Command Graph**: Executes decode rounds through a single low-overhead graph doorbell submission (`ContractionOff == 0` across all 5 SPIR-V modules).
- **Zero-commit `ro_map` pack cache (`m5_v3_fastload.pack`) & 2-tier expert profile**: Memory-maps pre-packed expert blobs read-only with zero commit bloat (`14.9–16.4 s` warm boot; safe direct-load fallback when free disk is low) and loads Personal or bundled Factory (`assets/m5-expert-profile-factory.json`) routing profiles (`90.0%` L1 hit rate out of the box).

## 3. Optional Runtime Controls (Zero Overhead When OFF)

All optional runtime controls default to **OFF**, preserving exact **0-ULP** output parity and **0 B** extra resident VRAM when disabled:

- **Japanese Language Guard (`--lang-guard auto|ja`, Kill-Switch `ARCHI_LANG_GUARD=0`)**: Protects JIS X 0213:2004 characters, code blocks, and quotes while releasing automatically on foreign-language prompts (`27/27`). On `architec-q4.exe`, adds Layer 0 328-character Unicode radical folding (`own/serve/radical_fold.py`), Jinja reasoning separation, and 30.3 KiB host-mapped USM context-aware bare-ASCII soft bias (`+0 MiB` VRAM), cutting 300-prompt Japanese contamination from `50.33%` to `1.67%` (`0/300` pure cross-lingual on baseline).
- **Top-$n\sigma$ Sampling (`--top-nsigma <n>` / `ARCHI_TOP_NSIGMA`, Q4)**: Truncates tail candidates below $M' - n\sigma_{\text{raw}}$ using a 2-pass raw-logit population standard deviation kernel (`+0 B` VRAM, synchronized across MTP and multi-slot batching). Recommended at `1.2` for high-temperature thinking (`T=1.0`).
- **Runtime Control Vector (`--cvec-enabled on|off`, Kill-Switch `ARCHI_CVEC_ENABLE=0`)**: Orthogonal projection (`project`) or additive steering (`add`) with continuous per-request `cvec_scale` using user-supplied `.gguf` vectors (`[2560]` / layers `4..44` on Qwen3.8; `[2048]` / layers `4..36` on Qwen4, fully isolated per slot under `--batch auto`). Vectors can be self-calibrated from the single base model as Dual-Mode (Direct / Thinking) Rank-2 GGUFs (`direction.<L>` plus optional `direction2.<L>`, causal middle-layer window, per-mode benign-mean centering, Gram-Schmidt capability protection). Rank-2 steering runs as a single-pass fused SYCL orthogonal projection `h' = h - s1(h·u1)u1 - s2(h·u2)u2`; scales live in host-mapped USM at fixed addresses, so dynamic scale changes cause 0 SYCL Command Graph recaptures, and Rank-1 GGUFs remain `0-ULP` backward compatible.

## 4. Repository Structure

- `own/`: MIT self-authored SYCL/Xe2 GPU kernels, `x86-64-v3` / Zen 5 CPU kernels, `HostArenaPager`, low-RAM auto profile, `ExpertCache`, prefill/decode runtime, speculation, Language Guard, Control Vector, pure Win32 GUI launcher (`own/launcher/`), GGUF reader/dequant, `ACZ1` codec, and `:8080` OpenAI API server (`own/serve/`). Only `own/kernels/iq_ggml_grids_mit.hpp` holds ggml-derived specification-fixed quantization tables (MIT, pure data, zero implementation logic).
- `include/archi/` & `engine/`: Interfaces and translation units for `architec.exe`, `architec-vision.exe`, `architec-launcher.exe`, and standalone CLI utilities.
- `include_q4/`, `own/q4/`, `engine_q4/`: Isolated `Qwen4-35B-A3B` (`architec-q4.exe`) overlay (see `docs/Q4_ISOLATION_INVENTORY.md` in the source tree).
- `assets/`: Original MIT vector icon masters (`icon_master.svg`, `favicon.svg`).
- `docs/`: Bilingual user, CLI, build, benchmark, and architecture guides.
- `tests/`: Self-contained C++/SYCL (`44` CTest targets) and Python (`135+` `pytest`) test suites.
- `tools/`: Zero-dependency compliance & ISA auditors (`audit_zero_deps.py`, `audit_avx512_isa.py`), model pack builders (`build_pack.py`, `prepare_model.py`), frequency-calibrated `draft_vocab` builder (`make_draft_vocab.py`), deterministic `.ico` generator (`generate_launcher_icon.py`), and reproducible packager (`package_release.py`).

See also: [README](../README.md) | [GUI Guide](GUI.md) | [CLI Guide](CLI.md) | [Build Guide](BUILD.md) | [Benchmarks](BENCHMARKS.md)
