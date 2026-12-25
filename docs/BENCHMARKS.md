<!-- Origin: own (ArcHitecture) -->
<!-- SPDX-License-Identifier: MIT -->
# ArcHitecture-core — Verified Benchmarks (v1.20.0)

**English** | [日本語](BENCHMARKS.ja.md)

All numbers in this document are primary hardware measurements obtained under unified protocols and interleaved cross-comparison runs (AD-406 floor-mean comparison). All five inference engines and all model families (`ArcHitecture-H`, `N`, `L`, `F`, `F-loop`, `S`, `M5`, `MG`, and `X`) are documented across startup speed, memory footprint, inference throughput, quality, runtime controls, and multimodal Vision performance in a symmetric 11-section layout.

## 1. Reference Platforms & Methodology

### 1.1 Reference Hardware

| Item | Desktop dGPU Reference (`H` / `N` / `L` / `F` / `F-loop` / `M5` / `MG` / `X`) | Laptop 32 GB UMA Reference (Dual-Flagship `S` & `MG`) |
|---|---|---|
| OS | Windows 11 24H2 (x64) | Windows 11 24H2 (x64) |
| CPU | AMD Zen 5 (16C/32T, runtime AVX-512 auto-dispatch) | Intel Core Ultra 7 258V (8C/8T, AVX2 + AVX-VNNI) |
| Memory | 64 GB DDR5-5600 (61.6 GiB usable) | 32 GB LPDDR5X-8533 unified memory (31.52 GiB usable UMA) |
| GPU | Intel Arc Pro B70 32 GB (Xe2 BMG-G31) | Intel Arc 140V integrated GPU (18 GB default / **24 GB expanded shared cap**) |
| Power Envelope | Desktop workstation (unconstrained) | PL1 17W sustained / PL2 burst |
| Release Binary | Portable single binary (`generic-x86_64-v3`, 0 bundled DLLs, `static_dxgi=False`, 0 AVX-512 instructions in generic `.obj` units) | Identical portable single binary (`generic-x86_64-v3`) |

Low-RAM (32 GB) scaling uses controlled host memory ballooning, and 10–24 GB VRAM scaling uses `--vram-budget-mib` hard ceilings simulating Intel Arc B570 (10 GB) through Arc Pro B60 (24 GB).

### 1.2 Measurement Discipline, Startup Metrics & Inherited Data Policy

- **Floor-mean comparison (jitter control)**: To suppress Windows WDDM startup and cache jitter, repeated runs use the mean of samples within 1% of the best run (floor mean), and feature on/off comparisons use interleaved alternating runs under identical conditions.
- **Three unified startup speed metrics**:
  - **Warm Engine Init (ms / s)**: Total initialization time reported in the engine log (`startup_timing_ms` total or `[DS4-LOAD] total_s`) with warm OS file cache.
  - **Warm API Ready (s)**: Time from server launch until `GET /health` returns `loaded=true` (parenthesized value includes completion of the first response).
  - **Cold First API Ready (s, reference)**: Single boot immediately after explicitly purging the Windows Standby List, reflecting realistic cold-storage startup latency.
- **Policy for inherited measurements and cross-profile references**:
  - For long-horizon and multi-question benchmarks (300-prompt Japanese purity, 24-question reasoning, 6,000–6,400-token endurance, 4-way parallel throughput, and warm-JIT interleaved Prefill) where inference-kernel equivalence has been verified, primary measurements from the same profile are carried forward directly into the tables.
  - Only where a profile has no standalone measurement for a specific cell is a measurement from a closely related profile (same engine/model family) shown explicitly as `Ref. (F measured: ...)` so it is never confused with a native measurement of that profile.

## 2. Executive Cross-Engine & Cross-Profile Comparison (`v1.20.0` Verified)

### 2.0 `v1.20.0` Full-Fleet Headline Summary (Desktop B70 & Laptop 258V 32 GB UMA)

| Profile | Model & Quant | Binary (Frozen Version & Size) | Reference Hardware | Residency / Memory | Headline Decode Throughput (Primary Measured) | Key Advances (`v1.16.4–v1.20.0`) |
|---|---|---|---|---|---|---|
| **`ArcHitecture-H`** | `Qwen3.8-Flash-Next` (`UD-IQ4_XS`) | `architec.exe` (`core-1.14.0`, `28.86 MiB`) | B70 32 GB + 64 GB | `9,331–9,355` slots / `1,101 MiB` free | Short **`84.05`** / 32K **`89.07`** / 64K **`82.04`** / 128K **`78.34`** / 252K **`72.06 tok/s`** (4-prompt weighted `80.88`) | `partial_resident_cold` adaptive window (CPU wait `49%→20–30%`), `EvictionGuard` |
| **`ArcHitecture-N`** | `Qwen3.8-Flash-Next` (`GSQ-RCO-IQ3_S`) | `architec.exe` (`core-1.14.0`, `28.86 MiB`) | B70 32 GB + 64 GB | **`11,643`** slots / `1,023 MiB` free | Short **`101.40`** / 32K **`83.32`** / 252K **`77–80 tok/s`** (CPU wait **`9.0%`**) | `partial_resident_cold` adaptive window breaks 100 tok/s on 397B short decode, `EvictionGuard` |
| **`ArcHitecture-L`** | `Qwen3.8 Gyro-M` (`TQ2_0`) | `architec.exe` (`core-1.14.0`, `28.86 MiB`) | B70 32 GB + 32 GB | `18,966` slots / `980 MiB` free | 4K `80.4` / 83K **`74.0 tok/s`** | `low-ram-32g` 128K low-DRAM profile, `EvictionGuard` |
| **`ArcHitecture-F`** | `Qwen4-35B-A3B` (`UD-Q4_K_XL`) | `architec-q4.exe` (`q4-1.12.0`, `29.74 MiB`) | B70 32 GB (10–24 GB supported) | `10,240/10,240` all-resident / `7.5 GiB` free | 4-prompt weighted **`142.05 tok/s`** (short–64K unified `141.3–148.0` / pure-JA `116.8–131.2` / 4-way `209.20`) | `dgpu_all_resident` adaptive window default, Direct-I/O `blk.40` MTP, `EvictionGuard` |
| **`ArcHitecture-F-loop`** | `Qwen4-35B-A3B` + Loop | `architec-q4.exe` (`q4-1.12.0`, `29.74 MiB`) | B70 32 GB | `10,240/10,240` all-resident / 1× KV | Solo **`102.6`** / 4-way **`138.1 tok/s`** | `Auto` Gear 1–3 pass deep thinking, CVec `loop_pass==0` guard |
| **`ArcHitecture-S` (24GB All-Res)** | `Qwen4-35B-A3B` (`UD-IQ4_XS`) | `architec-q4.exe` (`q4-1.12.0`, `29.74 MiB`) | 258V 32 GB UMA (24 GB cap) | **`10,240/10,240`** `exec_res_` | Zero-env **`22.50 tok/s`** (`+14.97%` vs `off 19.57`) | Dynamic DXGI 24 GB auto-detect + auto `ARCHI_HC_Q8` + `uma_all_resident` |
| **`ArcHitecture-S` (Guarded Partial)** | `Qwen4-35B-A3B` (`UD-IQ4_XS`) | `architec-q4.exe` (`q4-1.12.0`, `29.74 MiB`) | 258V 32 GB UMA (desktop load) | `7,025–7,413` slots / `min avail >= 3.04–3.11 GiB` | **`17.47–18.48 tok/s`** (**`+114% to +126%`** vs prior `8.17`; PL2 peak `31.2`) | 4-layer UMA RAM safety guards (`0` freezes, `graph_res=3,072 MiB`, Ready `11.12 s`) |
| **`ArcHitecture-M5`** | `Mistral 5 Nano` (`95B-A7B MXFP4`) | `architec-m5.exe` (`m5-1.17.0`, `2.68 MiB`) | B70 32 GB + 64 GB (13–26 GB used) | `L1=8,038` / `1,363 MiB` free / `w_bf16=0 B` | `ja_prose` **`82.32`** / Creative **`74.12`** / `tool_json` **`66.08`** / 8-cond mean **`66.00 tok/s`** (`+11.80%`) | Phase M5-XT: Zero-Scratch FP8 XMX Prefill, `WG=16 R2` Verify, 4-Gear, Greedy `52/52`, `EvictionGuard` |
| **`ArcHitecture-MG` (B70)** | `Muse Glimmer 1.5 30B` (`UD-Q4_K_XL` / `IQ3_XXS`) | `architec-mg.exe` (`mg-1.16.4`, `4.17 MiB`) | B70 32 GB | `11,303 MiB` (`Q4`) / `21,902 MiB` (`IQ3`) free | `Q4_K_XL`: W2 **`169.03`** / W1 **`97.11`**<br/>`IQ3_XXS`: W2 **`79.21`** / W1 **`44.67 tok/s`** | Phase MG-6/6.1: Pure-MIT GSQ-RCO all 15 types SLM `KC=128 GRF-128` XMX + DFlash `Q6_K` XMX, `0 B` spill |
| **`ArcHitecture-MG` (258V UMA)** | `Muse Glimmer 1.5 30B` (`GSQ-RCO-IQ3_XXS`) | `architec-mg.exe` (`mg-1.16.4`, `4.17 MiB`) | 258V 32 GB UMA (18/24 GB cap) | WorkingSet **`11.791 GiB`** (`-9.2 GiB`) / On-demand Vision `0 B` release | PL1 W2 **`17.83`** / W1 **`9.57`** / 4K Prefill **`51.80 tok/s`** | Partial `MapViewOfFile` eliminating double residency, on-demand Vision, `S ⇄ MG` dual flagship |
| **`ArcHitecture-X`** | `DeepSeek-V4.1` (`748B UD-IQ1_S + MXFP8`) | `architec-ds4.exe` (`ds4-1.20.0`, `6.98 MiB`) | B70 32 GB + 64 GB + Dual-NVMe | **`L1=3,113–3,123`** slots (`+464`) + **`Full L2=5,356`** slots (`37.49–39.50 GiB`, **`66.2%`** resident) | **XT-11A `auto` (default ON, lossless)**: `JA4 T=0.6` **`13.304 tok/s`** (`+15.9%` vs `11.480`), `eval_cpp` **`11.247`** (`+11.0%`), `eval_json` **`14.676`** (`+5.6%`), `T=0.0` `13.088–13.308` (`eff scale=1.0`, `TV=0.00193`); Thinking ON 512 tok **`10.60 tok/s`** (`4/4` closed) | **Phase XT-11**: Mathematically lossless `--dspark-draft-temp-scale auto` default ON, built-in native `Q4_K` kernels (`ocloc bmg 962/962 0 B` spill), opt-in DSpark/Dense tools bundled (original `dense.bin`/`dspark` kept default) + XT-10 Zero-VRAM-Steal DSpark, **`640/640`** Greedy, Tool `8/8`, JSON `6/6`, Vision `6/6` |

### 2.1 Main Lineup (`H / N / L / F / F-loop / S`) Unified Comparison (`v1.18.0` Verified Binaries)

| Metric | `ArcHitecture-H` | `ArcHitecture-N` | `ArcHitecture-L` | `ArcHitecture-F` | `ArcHitecture-F-loop` | `ArcHitecture-S` |
|---|---|---|---|---|---|---|
| Target Model | `Qwen3.8-Flash-Next` (`UD-IQ4_XS` + embedded 51B Engram `IQ4_NL`) | `Qwen3.8-Flash-Next` (`GSQ-RCO-IQ3_S` + 51B Engram) | `Qwen3.8-Flash-Next` `Gyro-M` (`TQ2_0` + 51B Engram `Q8_0`) | `Qwen4-35B-A3B` (`UD-Q4_K_XL` + `engram-Q8_0`) | `Qwen4-35B-A3B` (`UD-Q4_K_XL` + `engram-Q8_0` + Loop) | `Qwen4-35B-A3B` (`UD-IQ4_XS` + embedded `engram-IQ4_NL`) |
| Binary (`v1.18.0` Exact Size) | `architec.exe` (`30,264,320 B` / `28.86 MiB`) | `architec.exe` (`30,264,320 B` / `28.86 MiB`) | `architec.exe` (`30,264,320 B` / `28.86 MiB`) | `architec-q4.exe` (`31,185,920 B` / `29.74 MiB`) | `architec-q4.exe` (`31,185,920 B` / `29.74 MiB`) | `architec-q4.exe` (`31,185,920 B` / `29.74 MiB`) |
| Reference Hardware | 64 GB RAM + B70 32 GB | 64 GB RAM + B70 32 GB | 32 GB RAM sim + B70 32 GB | 64 GB / 32 GB RAM + B70 32 GB | 64 GB / 32 GB RAM + B70 32 GB | Core Ultra 7 258V 32 GB UMA (18 / 24 GB cap) |
| Default Context / KV | 252K (max 252K) / `int8` | 252K (max 252K) / `int8` | 128K / `int8` | 64K (max 252K) / `int8` | 64K (max 252K) / `int8` | 32K (64K supported) / `int8` |
| Warm Engine Init | `3,645.0–3,875.2 ms` | Engine `READY 10.61 s` (measured) | `4,896.5 ms` | `3,191.1 ms` | `3,263.7 ms` | `6,850.8 ms` |
| Warm API Ready (w/ 1st tok) | `4.37 s` (`4.73 s`) | Ref. (H measured: `4.37 s`) | `5.62 s` (`5.90 s`) | `3.82 s` (`3.95 s`) | `3.83 s` (`4.06 s`) | `7.68 s` (`8.56 s`); 24 GB zero-env switch `11.12 s` |
| Cold API Ready Ref. (w/ 1st tok) | `11.23 s` (`12.39 s`) | Ref. (H measured: `11.23 s`) | `13.78 s` (`14.96 s`) | `10.97 s` (`11.24 s`) | `11.22 s` (`11.48 s`) | `10.61 s` (`11.52 s`) |
| Resident Expert Slots (default ctx) | `9,331–9,355` slots | **`11,513–11,643` slots** | `18,965–18,967` slots | **`10,240` slots (100% resident)** | **`10,240` slots (100% resident)** | 24 GB all-res **`10,240/10,240`** `exec_res_` / guarded partial `7,025–7,413` slots |
| Free VRAM / Post-Boot Free RAM | `1,101 MiB` / `43.0–43.3 GiB` | `1,023–1,030 MiB` / 64 GB ample | `980–981 MiB` / 32 GB sim min `1.44 GiB` | `7,574–7,644 MiB` / `47.1–48.2 GiB` | `7,574 MiB` / `47.1–48.1 GiB` | UMA shared / 4-layer guard min **`3.04–3.50 GiB`** (`0` freezes) |
| Representative Decode (`v1.18.0` adaptive default) | Short **`84.05`** / 32K **`89.07`** / 252K **`72.06 tok/s`** (4-prompt weighted `80.88`) | Short **`101.40`** / 32K **`83.32`** / 252K **`77–80 tok/s`** | 4K `80.4` / 83K **`74.0 tok/s`** | 4-prompt weighted **`142.05`** / unified `141.3–148.0` / pure-JA `116.8–131.2 tok/s` | Solo **`102.6`** (short Auto) / `106.4 tok/s` (32K) | 24 GB all-res **`22.50`** / guarded partial **`17.47–18.48`** / PL1 clean `21.55` (pure `24.33`) / PL2 peak `31.2 tok/s` |

### 2.2 Cold Prefill TTFT, Decode Speed & Parallel Throughput by Context Length

| Metric | `ArcHitecture-H` (`v1.18.0` adaptive) | `ArcHitecture-N` (`IQ3_S` adaptive) | `ArcHitecture-L` | `ArcHitecture-F` (`v1.18.0` adaptive) | `ArcHitecture-F-loop` | `ArcHitecture-S` |
|---|---|---|---|---|---|---|
| Cold Prefill TTFT (short / 4K) | `0.64 s` (short) | `2.81 s` (first cold / warm `0.04 s`) | `2.92 s` (4K) | `0.22–0.25 s` (short) | `0.29 s` (short) | `6.32 s` (1K) / `15.83 s` (4K) |
| Cold Prefill TTFT (8K / 16K) | — | — | — | — | — | `28.22 s` (8K) / `58.78 s` (16K) |
| Cold Prefill TTFT (32K / 64K) | `13.77 s` (32K interleaved) / `20.82 s` (64K warm JIT) | `12.85 s` (32K interleaved) | `14.38 s` (32K) / `40.97 s` (83K) | `11.59 s` / `15.22–18.13 s` | `11.67 s` / `15.16 s` | — |
| Cold Prefill TTFT (128K / 252K) | `35.19 s` / `73.63 s` (252K interleaved `86.48 s`) | `83.19 s` (252K interleaved) | Ref. (H measured: `35.19 s` / `73.63 s`) | `28.48 s` / `62.12 s` | `28.50 s` / `61.37 s` | — |
| Single Decode (short / 32K, floor mean) | **`84.05`** / **`89.07 tok/s`** (`v1.18.0` 192-tok steady) | **`101.40`** / **`83.32 tok/s`** | `80.4 tok/s` (4K) | `141.34` / `144.22` (pure-JA `121.11` / `131.19`) | `102.56` / `106.35 tok/s` | 24 GB all-res **`22.50`** / guarded partial `17.47–18.48 tok/s` |
| Single Decode (64K / 128K / 252K, floor mean) | **`82.04`** / **`78.34`** / **`72.06 tok/s`** (**`+90% to +133%`** vs prior `43.3 / 33.6 / 36.6`) | 252K interleaved `77–80 tok/s` | `74.0 tok/s` (128K ctx, 83K input) | `148.00` (pure-JA `116.80`) / `103.80` / `106.79 tok/s` | `78.47` / `71.21` / `78.34 tok/s` | — |
| MTP Acceptance / CPU Cold-Wait Share | `58.5–67.4%` / CPU wait **`20.0–30%`** (prior `49%`) | `64.1–69.5%` / CPU wait **`9.0%`** | `44.5%` / Ref. (F speedup `1.50×`) | `54.8–64.5%` (weighted `58.5%`, `1.50×`) / CPU wait **`0.0%`** | `69.5%` / CPU wait **`0.0%`** | `72.44%` / speedup `1.27×` (decode `1.268×`) |
| 64K 4-Way / 128K 3-Way Parallel | `29.58` / `80.42 tok/s` (1-slot serial) | Ref. (H measured: 1-slot serial) | Ref. (H measured: 1-slot serial) | `209.20` (4 slots) / `211.22 tok/s` (3 slots) | `138.09` (4 slots) / `139.98 tok/s` (3 slots) | Single-slot sustained PL1 `18.93–20.35` / PL2 `28.2–31.6 tok/s` |

### 2.3 Quality, Agent Contract, 7-Axis Summary & Selection Guide

| Metric | `ArcHitecture-H` | `ArcHitecture-N` | `ArcHitecture-L` | `ArcHitecture-F` | `ArcHitecture-F-loop` | `ArcHitecture-S` |
|---|---|---|---|---|---|---|
| Japanese 300Q Effective Leakage | `0/300 (0.00%)` | Ref. (H measured: `0/300`) | Ref. (H measured: `0/300`; L quality gate 5 JA PASS) | `5/300 (1.67%)` (LG v2 high-temp thinking `0/300`) | `8/300 (2.67%)` (LG v2 Ref.: F `10.0%` / 120Q) | 6,400-tok non-JIS/Hangul/FFFD `0`; Rank-2 12Q `0/12` |
| Foreign 27Q Normal Response | `19/27 (70.4%)` | Ref. (H measured: `19/27`) | Ref. (H measured: `19/27`) | `23/27 (85.2%)` (auto-release `27/27`) | `23/27 (85.2%)` | `23/27 (85.2%)` |
| Reasoning 24Q (`low` / `high`) | `58.33%` / `45.83%` | Ref. (H measured: `58.33%` / `45.83%`) | Ref. (H measured: `58.33%` / `45.83%`) | `50.00%` / `41.67%` | `45.83%` / `50.00%` (completed `92.3%`) | Ref. (F measured: `50.00%` / `41.67%`) |
| Long Output Stability (`word4` / loops) | 6,000 tok `0.9475` / `0` | Ref. (H measured: `0.9475` / `0`) | 8,706 tok PASS; Ref. (H measured: `0.9475` / `0`) | 6,000 tok `0.9633` / `0` (LG v2 6,400 tok `0.9916`) | 6,000 tok `0.9548` / `0` | 6,400 tok `0.9895–1.0000` / `0` |
| Smoke / Vision / Strict JSON | `5/5` / `6/6` / `6/6 (100%)` | Ref. (H measured: `100%`) | `5/5` / real-image PASS / Ref. (H measured: `100%`) | `5/5` / `6/6` / `6/6 (100%)` | `5/5` / `6/6` / `6/6 (100%)` | `5/5` (with `jinja2`) / real-image PASS / `2/2 (100%)` |
| Tool Calling | `8/8 (100%)` | Ref. (H measured: `8/8`) | Tool call PASS (quality gate) | `7/8 (87.5%)` (standard 6Q `6/6`) | `7/8 (87.5%)` | Smoke `2/2` & standard 6Q `6/6 (100%)` (with `jinja2`) |
| Rank-2 Control Vector Graph Recaptures | `0` | `0` | `0` | `0` (interleaved `-0.41%` to `+2.92%`) | `0` | `0` (interleaved PL1 `-0.24%`) |

Normalized 7-axis symmetric comparison scores on Desktop B70 (`H` vs `F` vs `F-loop`, pre-fixed weights 20/25/15/15/10/5/10%). Quality axes (Axes 2–7) preserve the verified primary scores while **Axis 1 (Speed, Wall-Clock & Parallel Throughput) is re-normalized using the `v1.18.0` adaptive-window steady decode floors (`H`: short `84.05` / 32K `89.07` / 64K `82.04` / 128K `78.34` / 252K `72.06 tok/s`)**:

| Axis | Weight | `H` (Default, `v1.18.0` Recalc) | `F` (Fast / Parallel) | `F-loop` (Deep Thinking) | Leader |
|---|---:|---:|---:|---:|---|
| 1. Speed, Wall-Clock & Parallel Throughput | 20% | **`51.83`** (prior `45.02`, **`+6.80`**) | `100.00` | `74.11` | `F` |
| 2. Reasoning, Code & Math (24Q × `low`/`high`) | 25% | `52.08` | `45.84` | `47.91` | `H` (`F-loop` #1 on `high`) |
| 3. Japanese Purity & Multilingual Stability | 15% | `83.56` | `68.09` | `58.09` | `H` |
| 4. Long-Context Endurance (32K–252K) | 15% | `72.92` | `77.92` | `72.92` | `F` |
| 5. Agent Contract (Tool / JSON / Vision / Smoke) | 10% | `100.00` | `96.88` | `96.88` | `H` |
| 6. Long-Output Stability (6,000 tok `temp=0`) | 5% | `96.97` | `97.94` | `97.34` | `F` (all 3 PASS) |
| 7. Memory Headroom & Zero-Crash Stability | 10% | `70.90` | `93.03` | `92.98` | `F` (`F-loop` near tie) |
| **Weighted Balance Score** | **100%** | **`68.79`** (prior `67.43`, **`+1.36`**) | **`77.25`** | **`70.30`** | `F` (`H` leads all 3 quality pillars) |

> With `v1.18.0` adaptive windowing enabled by default, `H`'s Axis 1 `decode_floor_avg` sub-score jumps from `34.85` to `62.06`, narrowing the overall weighted gap to `F-loop` from `2.87 pt` to `1.51 pt` while retaining #1 across all three quality pillars (`F` remains at the `100.00` speed ceiling).

**Workload Selection Guide**

- **Best Japanese fluency, 100% agent reliability, and 252K context (64 GB RAM + 32 GB VRAM)**: **`ArcHitecture-H`** (default production profile; `v1.18.0` adaptive short `84.1` / 32K `89.1` / 252K `72.1 tok/s`)
- **Higher-throughput 397B Qwen3.8 at 252K context (64 GB RAM + 32 GB VRAM)**: **`ArcHitecture-N`** (`GSQ-RCO-IQ3_S`, `11,643` slots, short **`101.4 tok/s`**, CPU wait `9.0%`)
- **Flagship 748B knowledge, complex reasoning & 100% agent contract (64 GB RAM + 32 GB VRAM + Dual-NVMe)**: **`ArcHitecture-X`** (Phase XT-9, `architec-ds4-1.16.3`, pure-JA dynamic L1 `10.6 tok/s`, Tool `8/8`, JSON `6/6`, Vision `6/6`)
- **High-efficiency 95B-A7B reasoning & creative writing with low RAM usage (text-only)**: **`ArcHitecture-M5`** (Phase M5-XT, `ja_prose 82.32` / Creative `74.12 tok/s`)
- **30B Dense + native `ViT-G/14` Vision + ultra-fast DFlash-2 (B70 32 GB)**: **`ArcHitecture-MG`** (`UD-Q4_K_XL` W2 `169.03` / W1 `97.11 tok/s`)
- **Running Qwen3.8 at 128K context on 32 GB RAM (32 GB VRAM)**: **`ArcHitecture-L`** (Windows page file ≥ 32 GB)
- **Peak single-stream speed, multi-slot concurrency, and 10–24 GB VRAM GPUs**: **`ArcHitecture-F`** (`142.05 tok/s` weighted solo, `209.20 tok/s` 4-way at 64K)
- **Deep multi-pass reasoning for hard math and algorithms (1× KV memory)**: **`ArcHitecture-F-loop`** (`50.00%` on `high` reasoning, `92.3%` on completed answers)
- **32 GB UMA laptops (Core Ultra 7 258V / Arc 140V) Dual-Flagship Setup**:
  - Fast text, 64K context & `--ephemeral` zero-disk mode: **`ArcHitecture-S`** (`22.50 tok/s` all-resident on 24 GB cap with zero env vars + 4-layer safety guards)
  - Multimodal Vision + 30B Dense: **`ArcHitecture-MG` (`GSQ-RCO-IQ3_XXS`)** (`11.79 GiB` WorkingSet, `17.83 tok/s` W2, on-demand Vision `0 B` VRAM release)

## 3. `ArcHitecture-H` (`Qwen3.8-Flash-Next`, 64 GB RAM + B70 32 GB)

### 3.1 Common 12-Item Scorecard

| Item | Verified Measurement / Specification |
|---|---|
| 1. Model & Binary | `Qwen3.8-Flash-Next UD-IQ4_XS` + embedded 51B Engram `IQ4_NL` / `architec.exe` (`30,264,320 B` / `28.86 MiB`, `architec-core-1.14.0`) |
| 2. Hardware & Power | Desktop 64 GB RAM + Intel Arc Pro B70 32 GB (unconstrained desktop power) |
| 3. Context & KV | Default 252K (max 252K), KV `int8`; long-context accuracy 32K/64K/128K `75.0%`, 252K `66.7%` |
| 4. Startup Speed | Warm Engine Init `3,645.0–3,875.2 ms`, Warm API Ready `4.37 s` (`4.73 s` w/ 1st tok), Cold API Ready Ref. `11.23 s` (`12.39 s` w/ 1st tok) |
| 5. Memory Footprint | Resident expert slots `9,331–9,355` (252K default), free VRAM `1,101 MiB`, post-boot free RAM `42.96–43.35 GiB`, peak Private `37.38 GiB` |
| 6. Cold Prefill TTFT | Warm-JIT interleaved ref.: short `0.64 s`, 32K `13.77 s`, 64K `20.82 s`, 128K `35.19 s`, 252K `73.63 s` (interleaved `86.48 s`); `v1.18.0` KVA throughput 128K `1,809 tok/s` / 252K `2,035 tok/s` |
| 7. Single Decode Speed (`v1.18.0` adaptive default) | **192-tok steady AD-406 floor**: short **`84.05`**, 32K **`89.07`**, 64K **`82.04`**, 128K **`78.34`**, 252K **`72.06 tok/s`** (4-prompt weighted **`80.88 tok/s`**; `+33.4% to +133.2%` vs legacy fixed window `43.62 / 66.78 / 43.27 / 33.59 / 36.62`) |
| 8. MTP Acceptance & CPU Cold-Wait Share | Acceptance **`58.5–67.4%`** (short `61.9%` / 32K `67.4%` / 64K `65.3%` / 128K `60.5%` / 252K `58.5%`), Verify CPU pool (cold-wait) share **`20.0%–30%`** (prior fixed window `49%`); speedup: Ref. (F measured: `1.50×`) |
| 9. Parallel / Thermal Throughput | 1-slot serial design (64K serial `29.58 tok/s`, 128K serial `80.42 tok/s`) |
| 10. Long Output & Stability | 6,000-tok `temp=0`: `word4=0.9475`, infinite loops `0`, `71.62 tok/s`; continuous load crashes `0` / 5xx `0` / graph warnings `0`, `EvictionGuard` integrated |
| 11. Japanese Purity & Reasoning | Japanese 300Q effective leakage `0/300 (0.00%)`, high-temp thinking 30Q `0/30`, `</think>` leakage `0/330`, foreign 27Q `19/27`; reasoning 24Q `low 58.33% (14/24)` / `high 45.83% (11/24)` |
| 12. Agent Contract & Rank-2 Impact | Smoke `5/5`, real-image Vision `6/6`, Tool Calling `8/8 (100%)`, strict JSON `6/6 (100%)`, OpenAI `role: "developer"` supported; Rank-2 runtime Graph recaptures `0` (see Section 11.1 for canonical kernel speed impact) |

### 3.2 `UD-IQ4_XS` (`H`) vs `GSQ-RCO-IQ3_S` (`N`) Detail (`spec=4`, `kv=int8`, 252K)

| Metric | `ArcHitecture-H` (`UD-IQ4_XS`) | `ArcHitecture-N` (`GSQ-RCO-IQ3_S`) |
|---|---|---|
| Resident Expert Slots / Free VRAM | `9,331–9,355` slots / ~`1,101 MiB` | **`11,513–11,643` slots** / ~`1,023–1,030 MiB` |
| `v1.18.0` Adaptive Short Decode Floor (192 tok) | `84.05 tok/s` (accept `61.9%`, CPU wait `20.0%`) | **`101.40 tok/s`** (accept `69.5%`, CPU wait **`9.0%`**) |
| `v1.18.0` Adaptive 32K Decode Floor (192 tok) | **`89.07 tok/s`** (accept `67.4%`) | **`83.32 tok/s`** (accept `64.1%`; interleaved `82.3 tok/s`) |
| 252K Cold Prefill (warm-JIT interleaved) / Decode | `86.48 s` / `72.06–76.8 tok/s` | **`83.19 s`** / **`77–80 tok/s`** |
| Own-Kernel GPU Share (`R_all`, 32K / 252K) | `97.0%` / `98.3%` | `97.0%` / `98.4%` |
| 32K / 252K Teacher-Forced Parity | 0-ULP exact match | 0-ULP exact match |

### 3.3 `v1.18.0` `partial_resident_cold` MTP Adaptive Window A/B & Context-Length Sweep (B70 32 GB, `UD-IQ4_XS`, 252K)

**4-Prompt A/B Comparison (`--spec 4 --mtp rt --max-context 262144 --spec-min-p 0.70`, L1 `9,332` slots, 4 prompts × 192 tok = 768 tok; exact 2/2 deterministic parity verified with MTP OFF vs `v1.17.0`)**

| Arm | Profile / State | `ja_tech` | `py_algo` | `cpp_design` | `json_spec` | Mean `tok/s` | **Weighted `tok/s`** | vs `v1.17.0` | CPU Pool Share |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1.17.0` legacy fixed window | Fixed window | `57.61` | `51.47` | `60.18` | `78.95` | `62.05` | **`60.54`** | baseline | **`49%`** |
| `v1.17.1` (`--mtp-adaptive-window off`) | `partial_resident_cold` (`active=0`) | `67.57` | `50.23` | `68.91` | `71.57` | `64.57` | **`63.30`** | `+4.56%` | `31%` |
| **`v1.18.0` (`--mtp-adaptive-window auto`, default)** | **`partial_resident_cold` (`active=1`)** | **`71.75`** | **`72.67`** | **`89.03`** | **`94.97`** | **`82.11`** | **`80.88`** | **`+33.60%`** (vs `off`: **`+27.77%`**) | **`30%`** |

**192-Token Steady Context-Length Sweep (`--mtp-adaptive-window auto`, 3-trial AD-406 floor mean, `slots=9,331`, `vram_free=1,101 MiB`, CPU pool `20.0%`)**

| Context Point | Prompt Tokens | Generated Tokens | `v1.18.0` Decode Floor (3 raw trials) | Legacy Fixed Window (`v1.11.0`) | Gain | Mean MTP Accept |
|---|---:|---:|---|---:|---:|---:|
| Short | `79` | `192 × 3` | **`84.05 tok/s`** (`[75.05, 73.39, 84.05]`) | `43.62 tok/s` | **`+92.7%`** | `61.91%` |
| 32K | `32,000` | `192 × 3` | **`89.07 tok/s`** (`[65.12, 86.17, 89.07]`) | `66.78 tok/s` | **`+33.4%`** | `67.37%` |
| 64K | `62,000` | `192 × 3` | **`82.04 tok/s`** (`[69.89, 82.04, 80.21]`) | `43.27 tok/s` | **`+89.6%`** | `65.28%` |
| 128K | `128,000` | `192 × 3` | **`78.34 tok/s`** (`[67.34, 78.34, 77.34]`) | `33.59 tok/s` | **`+133.2%`** | `60.50%` |
| 252K | `248,000` | `192 × 3` | **`72.06 tok/s`** (`[61.18, 70.23, 72.06]`) | `36.62 tok/s` | **`+96.8%`** | `58.47%` |

## 4. `ArcHitecture-L` (`Qwen3.8-Flash-Next Gyro-M`, 32 GB RAM + B70 32 GB)

### 4.1 Common 12-Item Scorecard

| Item | Verified Measurement / Specification |
|---|---|
| 1. Model & Binary | `Qwen3.8-Flash-Next Gyro-M` (`TQ2_0 / TQ2_T` + 51B Engram `Q8_0`) / `architec.exe` (`30,264,320 B` / `28.86 MiB`, `architec-core-1.14.0`) |
| 2. Hardware & Power | Desktop 32 GB RAM cap (balloon simulation, Windows page file ≥ 32 GB) + Intel Arc Pro B70 32 GB |
| 3. Context & KV | Default 128K (`ARCHI_LOW_RAM_PROFILE=1`), KV `int8`; resident slots 64K `19,793` / 128K `18,966` / 252K `17,308` |
| 4. Startup Speed | Warm Engine Init `4,896.5 ms`, Warm API Ready `5.62 s` (`5.90 s` w/ 1st tok), Cold API Ready Ref. `13.78 s` (`14.96 s` w/ 1st tok) |
| 5. Memory Footprint | Resident expert slots `18,965–18,967` (128K), free VRAM `980–981 MiB`; 32 GB sim min free RAM 64K `1.83 GiB` / 128K `1.44 GiB` / 252K `0.93 GiB` (128K commit `40.48 GiB`) |
| 6. Cold Prefill TTFT | 4K `2.92 s`, 32K `14.38 s`, 83K `40.97 s` (32 GB sim `pin0-c512`); 128K/252K: Ref. (H measured: `35.19 s` / `73.63 s`) |
| 7. Single Decode Speed | 32 GB sim 4K `80.36 tok/s`, 83K `74.01 tok/s` (`90.5%` of 64 GB baseline; auto profile 4K `78.12` / 83K `67.87 tok/s`) |
| 8. MTP Acceptance & Speedup | Acceptance `44.47%`; speedup: Ref. (F measured: `1.50×`) |
| 9. Parallel / Thermal Throughput | 1-slot serial design (quality-gate overall `85.36 tok/s`); 64K/128K serial: Ref. (H measured: `29.58` / `80.42 tok/s`) |
| 10. Long Output & Stability | Quality-gate total `8,706 tok` completed (0 crashes); 6,000-tok anti-collapse: Ref. (H measured: `word4=0.9475` / loops `0`) |
| 11. Japanese Purity & Reasoning | Quality-gate 5 JA prompts PASS; 300Q purity & 24Q reasoning: Ref. (H measured: leakage `0/300`, reasoning `low 58.33%` / `high 45.83%`) |
| 12. Agent Contract & Rank-2 Impact | Smoke `5/5`, real-image Vision PASS, Tool Calling PASS; strict JSON: Ref. (H measured: `100%`); Rank-2 runtime Graph recaptures `0` |

### 4.2 32 GB Low-DRAM & 10–32 GB VRAM Floor Matrix (`Gyro-M TQ2_0`, 128K)

| Virtual VRAM / RAM | Expert Slots | Used VRAM | 83K / 123K Decode Floor | Recommendation |
|---|---:|---:|---:|---|
| 32 GB B70 / 32 GB RAM (`pin0-c512`) | `18,966` | ~`30.8 GiB` (`980 MiB` free) | `74.01 tok/s` (`90.5%` of 64 GB) | Official `ArcHitecture-L` default (Smoke `5/5`) |
| 24 GB (B60 sim) / 32 GB RAM | `12,500` | `23.41 GiB` | `68.36 tok/s` | Practical |
| 16 GB (B50 sim) / 32 GB RAM | `5,900` | `15.39 GiB` | `64.45 tok/s` | Recommended VRAM floor for `Gyro-M` |
| 12 GB (B580 sim) / 32 GB RAM | `2,600` | `11.37 GiB` | `54.22 tok/s` | Conditional (64K recommended) |
| 10 GB (B570 sim) / 32 GB RAM | `1,000` | `9.43 GiB` | `43.58 tok/s` | Use `ArcHitecture-F` (`Qwen4-35B-A3B`) |

## 5. `ArcHitecture-F` (`Qwen4-35B-A3B`, High-Speed & Parallel dGPU)

### 5.1 Common 12-Item Scorecard

| Item | Verified Measurement / Specification |
|---|---|
| 1. Model & Binary | `Qwen4-35B-A3B UD-Q4_K_XL` + standalone `engram-Q8_0` (`--ple-io direct`, `--loop-mode off`, `--mtp-adaptive-window auto`) / `architec-q4.exe` (`31,185,920 B` / `29.74 MiB`, `architec-q4-1.12.0`) |
| 2. Hardware & Power | Desktop 64 GB / 32 GB RAM + Intel Arc Pro B70 32 GB (plus 10–24 GB VRAM simulation) |
| 3. Context & KV | Default 64K (128K / 252K supported), KV `int8`; long-context accuracy 32K `75.0%`, 64K `100.0%`, 128K `75.0%`, 252K `66.7%` |
| 4. Startup Speed | Warm Engine Init `3,191.1 ms`, Warm API Ready `3.82 s` (`3.95 s` w/ 1st tok), Cold API Ready Ref. `10.97 s` (`11.24 s` w/ 1st tok) |
| 5. Memory Footprint | Resident expert slots **`10,240/10,240` (100% resident, `hit=100.0%`, CPU wait `0.0%`)**, free VRAM 64K `7,574–7,644 MiB` / 128K `6,701 MiB` / 252K `4,947 MiB`, post-boot free RAM `47.13–48.18 GiB`, peak Private `33.94 GiB` |
| 6. Cold Prefill TTFT | Short `0.22–0.25 s`, 32K `11.59 s`, 64K `15.22–18.13 s` (`3,420 tok/s`), 128K `28.48 s`, 252K `62.12 s` |
| 7. Single Decode Speed | `v1.18.0` `dgpu_all_resident` 4-prompt weighted **`142.05 tok/s`** (EN/Code unified floor: short `141.34`, 32K `144.22`, 64K `148.00`, 128K `103.80`, 252K `106.79`; pure-JA 192-tok steady floor: short `121.11`, 32K `131.19`, 64K `116.80 tok/s`) |
| 8. MTP Acceptance & Speedup | 24-run interleaved: acceptance `58.50%`, speedup `1.50×` (`93.53 -> 140.57 tok/s`, `+50.29%`); pure-JA 32K/64K acceptance `64.5% / 54.8%` |
| 9. Parallel / Thermal Throughput | 64K 4-way `209.20 tok/s` (`7.07×` vs `H`), 128K 3-way `211.22 tok/s` (`2.63×` vs `H`); 24Q Wall-Clock `low 174.9 s` / `high 327.1 s` (`-48.5% / -45.9%` vs `H`) |
| 10. Long Output & Stability | 6,000-tok `temp=0`: `word4=0.9633`, infinite loops `0`, `176.50 tok/s` (LG v2 6,400-tok `word4=0.9916`, `line4=1.0000`, non-JIS `0`); crashes `0` / 5xx `0` / graph warnings `0` |
| 11. Japanese Purity & Reasoning | Japanese 300Q (v1 guard) leakage `5/300` (LG v2 high-temp thinking 300Q effective `0/300`, 120Q `10.0%`, Cat A/D `0/30`), foreign 27Q `23/27`; reasoning 24Q `low 50.00% (12/24)` / `high 41.67% (10/24)` |
| 12. Agent Contract & Rank-2 Impact | Smoke `5/5`, real-image Vision `6/6`, strict JSON `6/6 (100%)`, Tool Calling `7/8 (87.5%)` (standard 6Q `6/6`); Rank-2 interleaved speed delta `-0.41%` to `+2.92%`, Graph recaptures `0` (see Section 11.1) |

### 5.2 Embedded MTP Speedup by Genre, `dgpu_all_resident` Adaptive Window & 10/12 GB Low-VRAM Scaling

**Embedded `blk.40 Q5_K` MTP Speedup (B70 32 GB, 64K, 4-Boot Interleaved)**

| Genre | MTP OFF | MTP ON (`--spec 5 --mtp auto`) | Speedup | Acceptance |
|---|---:|---:|---:|---:|
| Overall (24 runs) | `93.53 tok/s` | `140.57 tok/s` | `+50.29%` | `58.50%` |
| Code | `93.04 tok/s` | `166.09 tok/s` | `+78.52%` | `74.33%` |
| Long context (8K) | `98.46 tok/s` | `181.82 tok/s` | `+84.65%` | `74.31%` |
| English | `92.63 tok/s` | `127.47 tok/s` | `+37.61%` | `52.62%` |
| Japanese | `92.10 tok/s` | `110.62 tok/s` | `+20.11%` | `46.23%` |

MTP adds only `+682 MiB` VRAM (`7,644–7,737 MiB` free on B70, all `10,240` experts resident) and maintains 0-ULP exact parity when OFF.

**Low-VRAM Scaling (32 GB RAM Balloon Simulation + `--vram-budget-mib`, 64K)**

| Simulated GPU | Mode | Used VRAM | Expert Slots | Decode Floor | Status |
|---|---|---:|---:|---:|---|
| 10 GB (Arc B570 sim) | MTP OFF | `9.25 GiB` | `2,652` | `92.31 tok/s` | PASS (Smoke `5/5`, 0 OOM) |
| 10 GB (Arc B570 sim) | MTP ON (`--batch auto` -> 1 slot) | `8.46 GiB` | `2,457` | `100.51 tok/s` | PASS (Smoke `5/5`, 0 OOM) |
| 12 GB (Arc B580 sim) | MTP OFF | `11.25 GiB` | `4,677` | `90.35–92.24 tok/s` | PASS (Smoke `5/5`, 0 OOM) |
| 5 GB (extreme floor) | Auto MTP OFF fallback | `4.05 GiB` | `451` | Safe degradation | PASS (0 OOM) |

**Long-Context Accommodation, Direct-I/O MTP Load & `dgpu_all_resident` Adaptive Window (B70 32 GB)**

- **128K context**: all `10,240` experts resident; `--batch auto` admits 3 concurrent slots (`1,161 MiB` free VRAM, `211.22 tok/s` aggregate).
- **252K context**: all `10,240` experts resident (`4,947 MiB` free VRAM serial); `--batch auto` safely falls back to 1 slot with 0 OOM.
- **Cold JIT (`SYCL_CACHE_PERSISTENT=0`) + MTP ON + 4-way parallel**: startup eager MTP JIT warmup and per-slot non-MTP graceful degradation verified at 8/8 HTTP 200 with 0 crashes.
- **Direct-I/O Double-Buffered `blk.40` MTP Load & `dgpu_all_resident` Adaptive Window (`v1.16.0` → `v1.18.0`)**: Unbuffered double-buffered `blk.40` MTP sidecar loading cuts cold load time from **`0.42 s` to `0.16–0.20 s`** (`2,848–3,699 MiB/s` on NVMe). On all-resident B70 (`10,240/10,240`, `hit=100.0%`), `dgpu_all_resident` activates by default, delivering **`139.62 → 142.05 tok/s` weighted (`+1.74%` vs `v1.17.0`; `ja_tech 103.29`, `py_algo 156.21`, `cpp_design 164.59`, `json_spec 166.64 tok/s`)**, and pure-Japanese 192-tok steady floors of **`121.11` (short) / `131.19` (32K) / `116.80 tok/s` (64K)** with `0.0%` CPU cold-wait.

## 6. `ArcHitecture-F-loop` (`Qwen4-35B-A3B` Adaptive Looped Deep Thinking)

### 6.1 Common 12-Item Scorecard

| Item | Verified Measurement / Specification |
|---|---|
| 1. Model & Binary | `Qwen4-35B-A3B UD-Q4_K_XL` + `engram-Q8_0` + `loop_sidecar.safetensors` (`--loop-mode auto --loop-passes 3`) / `architec-q4.exe` (`31,185,920 B` / `29.74 MiB`, `architec-q4-1.12.0`) |
| 2. Hardware & Power | Desktop 64 GB / 32 GB RAM + Intel Arc Pro B70 32 GB |
| 3. Context & KV | Default 64K (max 252K), KV `int8` (`commit_p1` 1× KV cache yields `0 MiB` extra KV growth from 32K to 128K); long-context accuracy 32K/64K/128K `75.0%`, 252K `66.7%` |
| 4. Startup Speed | Warm Engine Init `3,263.7 ms`, Warm API Ready `3.83 s` (`4.06 s` w/ 1st tok), Cold API Ready Ref. `11.22 s` (`11.48 s` w/ 1st tok) |
| 5. Memory Footprint | Resident expert slots `10,240` (100% resident), free VRAM 64K `7,574 MiB` / 128K `6,698 MiB` / 252K `4,944 MiB`, post-boot free RAM `47.08–48.14 GiB`, peak Private `34.05 GiB` |
| 6. Cold Prefill TTFT | Short `0.29 s`, 32K `11.67 s`, 64K `15.16 s`, 128K `28.50 s`, 252K `61.37 s` |
| 7. Single Decode Speed | Short `102.56 tok/s`, 32K `106.35 tok/s`, 64K `78.47 tok/s`, 128K `71.21 tok/s`, 252K `78.34 tok/s` |
| 8. MTP Acceptance & Speedup | Acceptance `69.50%` (`278/400`, MTP ON `102.81 tok/s`); speedup: Ref. (F measured: `1.50×`) |
| 9. Parallel / Thermal Throughput | 64K 4-way `138.09 tok/s` (`4.67×` vs `H`), 128K 3-way `139.98 tok/s` (`1.74×` vs `H`); 24Q Wall-Clock `low 274.9 s` / `high 492.2 s` (`-19.1% / -18.7%` vs `H`) |
| 10. Long Output & Stability | 6,000-tok `temp=0`: `word4=0.9548`, infinite loops `0`, `112.68 tok/s`; continuous load crashes `0` / 5xx `0` / graph warnings `0` |
| 11. Japanese Purity & Reasoning | Japanese 300Q leakage `8/300` (LG v2 120Q: Ref. (F measured: `10.0%`)), foreign 27Q `23/27`; reasoning 24Q `low 45.83% (11/24)` / `high 50.00% (12/24)` (`92.3%` on completed items) |
| 12. Agent Contract & Rank-2 Impact | Smoke `5/5`, real-image Vision `6/6`, strict JSON `6/6 (100%)`, Tool Calling `7/8 (87.5%)`; Rank-2 runtime Graph recaptures `0` (`loop_pass == 0` guard; see Section 11.1) |

### 6.2 `Auto` Gear Pass Distribution, Hard `high`-Effort Reasoning & Looped Kernel Efficiency

**Fixed 24-Question Reasoning, Code & Math Comparison (`H` vs `F` vs `F-loop`)**

| Model | Effort | Overall Accuracy | Algorithms (6) | Bugfix/C++ (6) | Logic (6) | Comp. Math (6) | Accuracy on Completed Items |
|---|---|---:|---:|---:|---:|---:|---:|
| `H` | `low` | `14/24 (58.33%)` | `5/6` | `3/6` | `4/6` | `2/6` | `14/24 (58.3%)` |
| `H` | `high` | `11/24 (45.83%)` | `4/6` | `2/6` | `4/6` | `1/6` | `11/12 (91.7%)` |
| `F` | `low` | `12/24 (50.00%)` | `5/6` | `2/6` | `4/6` | `1/6` | `12/16 (75.0%)` |
| `F` | `high` | `10/24 (41.67%)` | `4/6` | `1/6` | `4/6` | `1/6` | `10/15 (66.7%)` |
| `F-loop` | `low` | `11/24 (45.83%)` | `4/6` | `2/6` | `4/6` | `1/6` | `11/14 (78.6%)` |
| `F-loop` | `high` | `12/24 (50.00%)` | `5/6` | `1/6` | `4/6` | `2/6` | `12/13 (92.3%)` |

- **Adaptive `Auto` Gear pass allocation**: On hard `high`-effort reasoning, `F-loop` adapts to `mean_passes = 2.03` (`p1 = 35.5%` / `p2 = 26.4%` / `p3 = 38.1%`), beating `F` by **`+8.33 pt`** overall and **`+25.6 pt`** on completed answers. On general prompts, it stays lean at `p1 = 50.4%` and `1.74` average passes.
- **Adaptive Looped kernel efficiency (4-boot interleaved, B70 32 GB)**: Vectorized `uint32` BF16 coalesced `lowrank_delta` plus single-pass fused `rms_blend` epilogues improve **`Auto` Gear solo by `+4.81%`** (`102.22 tok/s`, floor `+3.46%`), **`Fixed T=3` solo by `+3.81%`**, and **`Batch4` R2 by `+3.43%`** (`138.59 tok/s`), with 0-ULP exact parity at `T=1` and **`0 MiB`** extra KV growth from 32K to 128K under `commit_p1`.

## 7. `ArcHitecture-S` (Core Ultra 7 258V / 32 GB UMA / Arc 140V 18–24 GB)

### 7.1 Common 12-Item Scorecard

| Item | Verified Measurement / Specification |
|---|---|
| 1. Model & Binary | `Qwen4-35B-A3B UD-IQ4_XS` + embedded `engram-IQ4_NL` (dynamic DXGI 24 GB all-resident `exec_res_` + 4-layer UMA safety guards, zero manual env vars) / `architec-q4.exe` (`31,185,920 B` / `29.74 MiB`, `static_dxgi=False`) |
| 2. Hardware & Power | Intel Core Ultra 7 258V (8C/8T), 31.52 GiB LPDDR5X-8533 UMA, Intel Arc 140V integrated GPU (18 GB default / **24 GB expanded shared cap**); PL1 17W sustained / PL2 burst |
| 3. Context & KV | Default 32K (64K preset supported), KV `int8`; 24 GB all-resident **`10,240/10,240` slots** / 4-layer guarded partial `7,025–7,413` slots |
| 4. Startup Speed | Warm Engine Init `6,850.8 ms`, Warm API Ready `7.68 s` (`8.56 s` w/ 1st tok), 258V zero-env hot-switch API Ready **`11.12 s`**, Cold API Ready Ref. `10.61 s` (`11.52 s` w/ 1st tok) |
| 5. Memory Footprint | **24 GB All-Resident**: `10,240/10,240` `exec_res_[4,2,1,3]`, `L2=0`, auto `ARCHI_HC_Q8` (`+0.62 GiB` reclaimed)<br/>**4-Layer Guarded Partial**: `7,025–7,413` slots (`graph_res=3,072 MiB`), min `avail_phys` during inference **`3.044–3.502 GiB`** (recovers to `19.67–21.82 GiB` in `1.0–2.5 s`, WS bloat `0.00–0.01 GiB`, `0` freezes) |
| 6. Cold Prefill TTFT | 1K `6.32 s` (`161.3 tok/s`), 4K `15.83 s` (`257.5 tok/s`), 8K `28.22 s` (`289.5 tok/s`), 16K `58.78 s` (`278.6 tok/s`) |
| 7. Single Decode Speed | **24 GB Zero-Env All-Resident**: **`22.50 tok/s`** (`+14.97%` vs `off 19.57`)<br/>**4-Layer Guarded Partial**: **`17.47–18.48 tok/s`** (**`+114% to +126%`** vs legacy `v1.17.0` `8.17`)<br/>Clean UMA PL1 17W sustained wall `21.55 tok/s` / pure decode `24.33 tok/s`; PL2 burst pure decode `28.2–31.6 tok/s` (peak `31.2 tok/s`) |
| 8. MTP Acceptance & Speedup | Acceptance `72.44%` (`276/381`), relative speedup `1.27×` (decode `1.268×` / wall `1.224×`) |
| 9. Parallel / Thermal Throughput | PL1 17W sustained 5-run `18.93 -> 20.35 tok/s` (`0%` thermal drop); integrated 5-run `22.53 -> 29.60 tok/s`, endurance chapter 1 `30.27 tok/s` |
| 10. Long Output & Stability | 6,400-tok sustained endurance: `word4=0.9895–1.0000`, `line4=1.0000`, `win32=0.9984–1.0000`, non-200 responses `0`, non-JIS/Hangul/FFFD `0/0/0`, `MG ⇄ S` hot-switch `0` freezes |
| 11. Japanese Purity & Reasoning | LG v2 foreign 27Q `23/27`, Rank-2 12Q leakage `0/12 (0.0%)`, `distinct-2 = 0.7505`; reasoning 24Q: Ref. (F measured: `low 50.00%` / `high 41.67%`) |
| 12. Agent Contract & Rank-2 Impact | With `jinja2` enabled: Smoke `5/5` (Tool Calling `2/2`, strict JSON `2/2`, SSE, Health, Metrics), standard Tool Calling `6/6 (100%)`, real-image Vision PASS; Rank-2 interleaved PL1 `-0.24%`, Graph recaptures `0` (see Section 11.1) |

### 7.2 PL2 / PL1 17W Stability, Async L1 Hot-Swap, 32K `draft_vocab` & 64K UMA / `--ephemeral`

**PL2 Burst vs PL1 17W Sustained & UMA Optimizations**

| Operating Regime / Mode | Boot | Free Physical RAM (`avail_phys`) | WS Bloat | Measured Speed | Notes |
|---|---:|---:|---:|---|---|
| PL2 burst (cold start) | `7.4–10.2 s` | `3.78–3.87 GiB` | `0.00 GiB` | Peak `31.2 tok/s` pure decode (`30.64 tok/s` wall) | 3-tier UMA (L1 `usm_host` + non-WDDM `2 GiB` L2) |
| PL2 5-run consecutive (E2E run 1) | `8.67 s` | `3.08–3.12 GiB` | `0.00 GiB` | Pure decode `28.2–31.6 tok/s` (`26.07–28.71` wall) | Effective L1 hit rate `99.3%`, `draft_vocab 32K` + Vision resident |
| PL1 17W sustained (async L1 Hot-Swap enabled) | `8.17 s` | `3.33–3.73 GiB` | `0.00 GiB` | Wall `21.55 tok/s` / pure decode `24.33 tok/s` (`+8.34%` wall / `+6.64%` decode vs prior) | Cold first-run decode `+10.72%` (`20.83 -> 23.07 tok/s`), Python code `+15.35%` |
| MTP OFF control (UMA ON vs `ARCHI_UMA_DISABLE=1`) | `8.64 s` vs `10.75 s` | `4.06–4.17 GiB` vs `4.21 -> 1.32 GiB` | `0.00 GiB` | `16.43` vs `12.48 tok/s` (`+31.7%`) | Confirms 3-tier Direct I/O + L2 speedup and RAM savings independent of MTP |
| 64K context + `--ephemeral` confidential mode | `8.14 s` | `4.16–4.53 GiB` | `0.00 GiB` | 24,747-tok prompt decode `25.35 tok/s` (needle exact match) | `0 B` disk writes, `0` temp folders created, `/v1/conversations` disabled |
| `UD-Q4_K_XL` (`19.9 GiB`, 16K ctx) | `9.20 s` | `3.68–3.78 GiB` | `0.00 GiB` | `16.21–19.41 tok/s` (PL1 sustained) | Zero memory exhaustion on 32 GB UMA |

**Frequency-Calibrated `draft_vocab` (258V PL1 17W Sustained Interleaved)**

| Vocab Subset | Draft Head Size | Python Code (wall) | Japanese Explanation (wall / accept) | C++ Algorithm (wall) | Mean (wall) |
|---|---:|---:|---:|---:|---:|
| Full `248,320` | `397.9 MiB` (`1.00×`) | `21.17 tok/s` | `17.24 tok/s` (`61.5%`) | `18.07 tok/s` | `18.83 tok/s` |
| `32,768` (recommended UMA default) | `52.5 MiB` (`7.58×`) | `22.26 tok/s` (`+5.1%`) | `18.61 tok/s` (`+7.9%`, `64.6%`) | `18.94 tok/s` (`+4.8%`) | `19.94 tok/s` (`+5.9%`) |
| `16,384` | `26.2 MiB` (`15.16×`) | `19.22 tok/s` | `22.22 tok/s` (`+28.9%`, `73.7%`) | `18.01 tok/s` | `19.82 tok/s` (`+5.3%`) |

On Desktop Arc Pro B70, dGPU detection automatically disables the UMA path (`0`), preserving 3/3 0-ULP parity when MTP is OFF and zero regression on discrete GPUs.

### 7.3 `v1.18.0` Dynamic DXGI 24 GB All-Resident `exec_res_` & 4-Layer UMA RAM Safety Guards (258V 32 GB UMA)

`v1.17.1–v1.18.0` adds dynamically loaded `dxgi.dll` (`static_dxgi=False`) shared GPU cap detection, automatic `ARCHI_HC_Q8` (`+0.62 GiB` reclaimed), all-resident single-graph `exec_res_`, and 4-layer UMA RAM safety guards verified with zero manual environment variables:

| Condition (258V 32 GB UMA, `Qwen4-35B-A3B UD-IQ4_XS`) | Resident Slots / `exec_res_` | Profile / Guard Behavior | Min `avail_phys` During Inference | Mean `tok/s` | Freezes / OOM |
|---|---|---|---:|---:|---|
| `v1.17.0` default (baseline) | `2,781` slots / none | Legacy partial | — | `8.17` | — |
| **Q-UMA1 24 GB All-Resident (`auto`, zero env)** | **`10,240/10,240`** / **`exec_res_[4,2,1,3]`** | **`uma_all_resident`**, `L2=0`, `hotswap=off` | `2.042 GiB` (post-run) | **`22.50`** (`+14.97%` vs `off 19.57`) | **0** |
| **4-Layer Guarded `safe_zero_env_24gb_auto`** (`avail=21.69 GiB` desktop load) | `7,025` slots (`wddm=17,163 MiB`, `graph_res=3,072 MiB`) | Layer 1/2 safe partial fallback + auto `ARCHI_HC_Q8` (`+0.62 GiB`) | **`3.502 GiB`** (1.0 s recovery → `21.82 GiB`) | **`17.47`** (`+114%` vs `v1.17.0`) | **0** |
| **4-Layer Guarded `safe_zero_env_24gb_off`** (`--mtp-adaptive-window off`) | `7,413` slots (`graph_res=3,072 MiB`) | Layer 1/2 safe partial fallback + auto `ARCHI_HC_Q8` | **`3.110 GiB`** (1.0 s recovery → `21.67 GiB`) | **`18.48`** (`+126%` vs `v1.17.0`) | **0** |
| **4-Layer Guarded `safe_cap_18gb_auto`** (18 GB default cap sim `17,408 MiB`) | `7,316` slots (`graph_res=3,072 MiB`) | Safe 18 GB cap + auto `ARCHI_HC_Q8` | **`3.112 GiB`** (1.0 s recovery → `21.68 GiB`) | **`17.81`** (`+118%` vs `v1.17.0`) | **0** |
| **258V Dual-Flagship Hot-Switch (`MG → S → MG`, zero env)** | `6,221` slots (`API Ready 11.12 s`) | 4-layer guarded live `MG ⇄ S` switching | **`3.044 GiB`** (2.5 s recovery → `19.67 GiB`) | HTTP 200 ALL PASS | **0** |

## 8. `ArcHitecture-M5` (`Mistral 5 Nano Preview` 95B-A7B `MXFP4`, Text-Only / Phase M5-XT)

### 8.1 Specification & Verified Scorecard (Desktop B70 32 GB)

Verified on **Desktop Intel Arc Pro B70 32 GB + AMD Ryzen 9 9950X3D + 64 GB DDR5** with `architec-m5-1.17.0` (Phase M5-XT: `--max-context 32768 --trunk-precision fp8 --vram-min-free-mib 1250 --prefill-chunk 512 --m5-gear-policy dynamic --eviction-guard --max-think-frac 0.75`):

| Item | Verified Measurement (Phase M5-XT / `architec-m5-1.17.0`) |
|---|---|
| 1. Model & Binary | `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`55.78 GiB`) + `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` / `architec-m5.exe` (`architec-m5-1.17.0`, `2,806,784 B` / `2.68 MiB`, `MIT`, `6` SPIR-V images, `1,270,156 B`, `174` entries, `CO=0, NC=0`, `ocloc` spill `bmg/lnl 0 B`) |
| 2. Warm Pack Boot (`--pack-cache`) | **`14.9–16.4 s`** (first-time `m5_v3_fastload.pack` build ~`150 s`; live Cockpit switch `27.93 s`) |
| 3. Free Physical RAM / Free VRAM | RAM **`35.5–48.6 GiB`** (`13–26 GiB` used) \| VRAM **`1,363 MiB`** (**`+31 MiB`** vs `v1.16.4` `1,332 MiB`, `L1=8,038` slots, `xmx_w_bf16_bytes=0 B`) |
| 4. Zero-Scratch FP8 XMX Prefill | `T=512`: **`661.54 tok/s`** (`+5.49%`) \| `T=1024`: **`647.77 tok/s`** (`+4.21%`) \| `T=4096`: **`572.78 tok/s`** (`+3.99%`) \| `T=32768`: `469.1 tok/s` \| Numerical parity **`kl16 = 0.000000`** (`100%` Top-1 match) |
| 5. Decode Speed (4-Gear `dynamic`, 8/8 Wins) | `ja_prose` **`82.32 tok/s`** (`+27.77%` vs `legacy`, `2.72×` vs `OFF`) \| Creative `T=0.85` CVec v4 ON **`74.12 tok/s`** (`+26.21%`, `2.11×`) \| `tool_json` (CVec ON) **`66.08 tok/s`** (`+13.84%`) \| `long_qa` (CVec ON) **`66.04 tok/s`** \| `py_code` **`65.07 tok/s`** \| **8-Condition Mean `66.00 tok/s` (`+11.80%` vs `legacy 59.04`, `1.96×` vs `OFF 33.72`)** |
| 6. Lossless Greedy Parity | Dynamic `44/44` + Legacy `8/8` = **`52/52` (`100.0%`) 0-mismatch** |
| 7. Instant TTFT / Safety | `reasoning_effort="none"` **`0.26 s`** \| `EvictionGuard` Stage-1 WS trim + 5 s dead-man (`0xE000004D`) + `1.36 s` clean `QUIT` verified |
| 8. Agent Suite & Control Vector v4 | Tool Calling **`8/8`** \| Strict JSON **`6/6`** \| CWE Security **`4/4`** \| Non-CP932 Leakage **`0`** \| Text-only (`images: false`) \| `3072d` × 3-stream Rank-1..6 Control Vector v4 (Harmless KL `0.0711` / max `0.1268`, 2-pass self-calib `70.4 s`; see Section 11.1) |

### 8.2 Phase M5-XT 4-Gear Hysteresis 12-Condition A/B (Same-Load B70 Measured)

| Condition (`dmtp_look`, hybrid) | `OFF` | `M5-XT Legacy` | **`M5-XT Dynamic`** | `Dyn` vs `Legacy` | `Dyn / OFF` | `Dynamic` Gears `[G0,G1,G2,G3]` |
|---|---:|---:|---:|---:|---:|---|
| `cvec_off / ja_prose` | `30.26` | `64.42` | **`82.32 tok/s`** | **`+27.77%`** | `2.72×` | `[1, 14, 11, 18]` |
| `cvec_off / long_qa` | `36.23` | `61.18` | **`62.60 tok/s`** | **`+2.33%`** | `1.73×` | `[0, 14, 26, 14]` |
| `cvec_off / py_code` | `31.71` | `61.02` | **`65.07 tok/s`** | **`+6.65%`** | `2.05×` | `[1, 4, 21, 26]` |
| `cvec_off / tool_json` | `32.76` | `57.02` | **`62.39 tok/s`** | **`+9.42%`** | `1.90×` | `[0, 17, 29, 12]` |
| `cvec_on / ja_prose` | `35.22` | `54.57` | **`64.58 tok/s`** | **`+18.33%`** | `1.83×` | `[1, 29, 18, 11]` |
| `cvec_on / long_qa` | `34.98` | `61.62` | **`66.04 tok/s`** | **`+7.18%`** | `1.89×` | `[0, 5, 21, 20]` |
| `cvec_on / py_code` | `34.57` | `54.42` | **`58.95 tok/s`** | **`+8.33%`** | `1.71×` | `[0, 7, 29, 21]` |
| `cvec_on / tool_json` | `34.01` | `58.04` | **`66.08 tok/s`** | **`+13.84%`** | `1.94×` | `[1, 11, 28, 13]` |
| **8-Condition Mean** | **`33.72`** | **`59.04`** | **`66.00 tok/s`** | **`+11.80%`** | **`1.96×`** | **8/8 Wins (0 Regressions)** |
| **`Creative T=0.85` (CVec v4 ON)** | `35.08` | `58.73` | **`74.12 tok/s`** | **`+26.21%`** | **`2.11×`** | `[1, 12, 21, 14]` |
| `len256 / ja_prose` | `33.65` | `59.19` | **`64.08 tok/s`** | **`+8.26%`** | `1.90×` | `[7, 59, 34, 22]` |
| `len256 / py_code` | `34.40` | `50.45` | **`60.28 tok/s`** | **`+19.50%`** | `1.75×` | `[5, 24, 50, 37]` |

## 9. `ArcHitecture-MG` (`Meta Muse Glimmer 1.5` 30B Dense + BF16 `ViT-G/14` Vision + `DFlash-2` / Phase MG-5.1–MG-6.1)

### 9.1 Specification & Verified Scorecard (Desktop B70 32 GB & Laptop 258V 32 GB UMA)

Verified on **Desktop Intel Arc Pro B70 32 GB** and **Laptop Core Ultra 7 258V (32 GB UMA)** with `architec-mg-1.16.4` (Phase MG-6 & MG-6.1):

| Item | Verified Measurement (`architec-mg-1.16.4`) |
|---|---|
| 1. Model & Binary | B70 flagship: `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (`14.61 GiB`, 52 layers = 39 Local SWA `W=2048` + 13 Global NoPE, `6656d`, GQA `16:1`, `99.90%` exact INT4 QAD match) + `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf` (`3.59 GiB`, 50-layer ViT-G/14) + `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` (`1.53 GiB`, 5-layer non-causal Block-Diffusion)<br/>258V UMA / Compact: `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` (`11.76 GiB`) + `mmproj-Q8_0` / `BF16` + `dflash-Q4_K`<br/>Binary: `architec-mg.exe` (`architec-mg-1.16.4`, `4,371,456 B` / `4.17 MiB`, `MIT`, `7/10` SPIR-V images, `2.41–2.81 MB`, `CO=0, NC=0`, `ocloc` spill `bmg/lnl 489/489 = 0 B`) |
| 2. Full Co-Resident Ready / Free VRAM (B70) | Ready **`10.09–11.8 s`** (live Cockpit switch `34.25 s`) \| Free VRAM: `UD-Q4_K_XL` **`11,303 MiB`** (`11.04 GiB`, `d_bf16_scratch_=0 B`) / `GSQ-RCO-IQ3_XXS` **`21,902 MiB`** (`21.39 GiB`) |
| 3. B70 `UD-Q4_K_XL` Performance (`C=1024`, 4-Gear) | 4K / 32K Prefill: **`1,175.35` / `893.79 tok/s`** \| W2 Algo Code (`auto`): **`169.03 tok/s`** (`k15` **`176.01`**, `5.59×` vs `M=1`) \| W1 Tool JSON: **`97.11 tok/s`** (`k15` `98.28`) \| W3 Coding: **`71.56 tok/s`** \| W4 Japanese `T=1.0`: **`34.63 tok/s`** (`99.8–100.5%` & 0-ULP non-regression verified in `v1.16.4`) |
| 4. B70 `GSQ-RCO-IQ3_XXS` Performance (Phase MG-6.1) | 4K / 32K Prefill: **`464.15` / `412.45 tok/s`** \| Verify `M=8 / M=16`: **`117.15 / 118.38 ms`** (`-43.8% / -51.3%`) \| Draft `K=7 / K=15`: **`12.70 / 13.74 ms`** (`-41.1% / -60.8%`) \| W2 Algo Code: **`79.21 tok/s`** (**`+108.4%`**, 2.08×) \| W1 Tool JSON: **`44.67 tok/s`** (**`+100.5%`**, 2.00×) \| W3 Coding: **`23.48 tok/s`** (`+75.5%`) \| W4 Japanese `T=1.0`: **`15.83 tok/s`** (`+22.0%`, `g3=0`) \| All 7 Greedy modes `100%` exact match |
| 5. **258V 32 GB UMA `GSQ-RCO-IQ3_XXS` Performance** | Process WorkingSet **`11.791 GiB`** (**`-9.2 GiB`** double-residency eliminated; `token_embd` partial map `2.50 GiB`, DFlash map `0 B`) \| Warm hot-switch return **`30.49 s`** \| 4K Prefill (`chunk=512`): **`51.80 tok/s`** (**`+142.1%`**, 2.42×) \| PL1 17W W2 Algo Code: **`17.83 tok/s`** (**`+83.1%`**) \| W1 Tool JSON: **`9.57 tok/s`** (`+37.5%`) \| W3 Coding: **`5.48 tok/s`** (`+36.0%`) \| W4 Japanese `T=1.0`: PL2 **`4.52`** / PL1 **`4.07 tok/s`** (`g3=0`) \| On-demand Vision real-image E2E: **PASS (`0 B` VRAM after release)** |
| 6. Native `ViT-G/14` Vision & `6656d` CVec | B70 real-image Vision **`6/6 PASS`** (`0` temp `vis-*` files) \| `6656d` Dual-Mode Zero-Regraph CVec: **`0`** Graph recaptures across 4 profiles (`strict_guard` KLD `0.000988`, `creative` boundary non-refusal `40%→100%`, Tool JSON `8/8`; see Sections 11.1 & 11.3) |

### 9.2 `GSQ-RCO-IQ3_XXS` Phase MG-6 → MG-6.1 Speedup (Desktop B70 & Laptop 258V 32 GB UMA)

| Workload (`auto`) | B70 MG-6 | **B70 MG-6.1 (`v1.16.4`)** | B70 Gain | 258V PL1 MG-6 | **258V PL1 MG-6.1 (`v1.16.4`)** | 258V Gain |
|---|---:|---:|---:|---:|---:|---:|
| W2 Pure Algorithm Code | `38.01` | **`79.21 tok/s`** | **`+108.4%`** | `9.74` | **`17.83 tok/s`** | **`+83.1%`** |
| W1 Tool Calling JSON | `22.28` | **`44.67 tok/s`** | **`+100.5%`** | `6.96` | **`9.57 tok/s`** | **`+37.5%`** |
| W3 Coding Python | `13.38` | **`23.48 tok/s`** | **`+75.5%`** | `4.03` | **`5.48 tok/s`** | **`+36.0%`** |
| W4 Japanese Free Chat (`T=1.0`, `g3=0`) | `12.98` | **`15.83 tok/s`** | **`+22.0%`** | `3.29` | **`4.07 tok/s`** (PL2 `4.52`) | **`+23.7%`** (PL2 `+38.7%`) |
| 4K Prefill | `429.10` | **`464.15 tok/s`** | `+8.2%` | `21.40` | **`51.80 tok/s`** | **`+142.1%`** |

## 10. `ArcHitecture-X` (`DeepSeek-V4.1-Flash-1214` 748B `UD-IQ1_S + MXFP8` Dual-NVMe / Phase XT-10 & XT-11)

### 10.1 Common 12-Item Scorecard (Desktop B70 32 GB + 64 GB DDR5 + Dual-NVMe)

| Item | Verified Measurement / Specification (`architec-ds4-1.20.0` / `v1.20.0` Verified Binary) |
|---|---|
| 1. Model & Binary | `DeepSeek-V4.1-Flash-1214` (748B `UD-IQ1_S` P320 + `MXFP8` Engram + Compact DSpark `IQ2_XXS`) / `architec-ds4.exe` (`architec-ds4-1.20.0`, `7,318,528 B` / `6.98 MiB`, `MIT`, `9` SPIR-V images, `4,049,372 B`, `477` entries, `CO=0, NC=0`, `0 B` `ocloc bmg` spill across all `962` kernels) + `architec-ds4-quant.exe` (`architec-ds4-quant-1.20.0`, `292,352 B`) + pure-CPU `architec-ds4-vision.exe` (`338,944 B`, `0 B` VRAM) |
| 2. Hardware & Power | Desktop AMD Zen 5 + 64 GB DDR5 + Intel Arc Pro B70 32 GB + Dual Physical NVMe (unconstrained desktop power) |
| 3. Context & KV | Up to 252K (`262,144` tok, `csa2_fp4` compressed KV cache); Prefill sweep verified short through 8K (`--prefill-chunk 2048`) |
| 4. Startup Speed | 16 GiB L2 Fast-Load Engine Init **`21.70–23.77 s`**, Warm API Ready **`24.39 s`** (HTTP w/ CVec + Vision); Full L2 (`37.49 GiB`, `5,356` slots) Engine Init **`31.82 s`** (Wall Ready **`32.27 s`**) |
| 5. Memory Footprint | **`L1` VRAM Resident**: **`3,116–3,123` slots** (**`+464` slots** vs `2,659` via Zero-VRAM-Steal DSpark Active-Only DMA Staging: `0.88 GiB` VRAM + `3.26 GiB` Pinned Host USM), `Ds4XmxScratch` `4.00 MiB`, free VRAM **`1,398 MiB`** (HTTP measured)<br/>**`L2` DDR5 Resident**: Full L2 (`--l2-gb 42.5` → OS/Job Object guard `37.49 GiB`) **`5,356` slots** (`L1+L2 = 8,479/12,800` = **`66.2%` resident**, post-boot free physical RAM **`6.183 GiB`**) / 16 GiB constrained `2,303` slots (`27.56–27.66 GiB` free physical RAM) |
| 6. Context-Length Prefill TTFT | Short (`64 tok`) **`3.99 s`** (`16.05 tok/s`), **`1K` (`1,024 tok`) `6.72 s` (`152.40 tok/s`)**, **`4K` (`4,096 tok`) `15.36 s` (`266.70 tok/s`)**, **`8K` (`8,192 tok`) `27.74 s` (`295.28 tok/s`)** (inherited XT-9A) |
| 7. Single Decode Speed | **Phase XT-11A (`--dspark-draft-temp-scale auto` Default ON, Lossless Original `dense.bin`/`dspark`)**: `JA4 T=0.6` **`11.480 → 13.304 tok/s` (`+15.9%`**, `13.37 / 13.73 / 13.07 / 13.04`), `eval_cpp` **`10.135 → 11.247 tok/s` (`+11.0%`)**, `eval_json` **`13.896 → 14.676 tok/s` (`+5.6%`)**, `JA4 T=0.0` `13.088 tok/s` (`eff scale=1.0`, `TV=0.00193 < 0.006`)<br/>**Pure-Japanese 4-Task OFF (`T=0.0`, 256 tok, Dynamic L1, XT-10 Baseline)**: Full L2 pure-JA **mean `13.19 tok/s`** (`12.03–14.12`, **`+24.4%`** vs `v1.18.0` `10.60`) / Full L2 RRF hybrid **mean `12.73 tok/s`** (`11.37–13.45`, C++ **`12.49`** & JSON **`13.72 tok/s`**) / identical 16 GiB L2 **mean `12.31 tok/s`** (**`+16.1%`**, Fixed L1 **`11.11 tok/s`** [`+22.4%`])<br/>**Thinking ON (512 tok, Inline Close `think_budget=224`)**: Full L2 **mean `10.60 tok/s`** (**`+25.7%`**, `4/4` closed & answered in Japanese) / 16 GiB L2 **mean `9.46 tok/s`** (`4/4` closed & answered) |
| 8. DSpark Acceptance & Mean Advance $\tau$ | Pure-JA OFF dynamic L1 (Full L2 pure-JA): acceptance **`72.91%`**, $\tau = \mathbf{2.379}$ tok/round (16 GiB L2: `73.37%`, $\tau = 2.481$); Thinking ON dynamic L1 (Full L2): acceptance `67.77%`, $\tau = 2.229$; RRF C++/JSON: $\tau = 3.49 / 4.47$ |
| 9. Verify Optimization, Invariance & 4-Gear | Zero-error FP32 `1-SG WG=16 RPerSg=2` + `Fused Gate+Up+SwiGLU` (`M=2..8, N >= 1024`): Strict Greedy Parity (DSpark OFF vs XT-10 ON) **`640/640` (`100.0%` exact)**; Full L2 pure-JA dynamic L1 Verify **`166.21 ms/r`** (`dense_trunk 75.44 ms` / MoE+DMA **`90.77 ms/r`** [`-31.4%` vs `v1.18.0` `132.38 ms/r`] / `draft 13.78 ms` / L1 **`83.15%`** / L2 `10.82%` / L3 **`6.03%`**) |
| 10. Long Output & Stability | Pure-Japanese `2,048 tok` (`3,006 chars`, `temp=0`, Thinking OFF): `word4 = 1.0000`, `ja_seg4 = 1.0000`, `line4 = 1.0000`, `win32 = 1.0000`, infinite loops `0`, replacement chars `0`, `</think>` leakage `0`, `EvictionGuard` + Win32 Job Object commit guard integrated |
| 11. Japanese Purity | Representative Japanese 30Q subset (10 categories × 3, `lang_guard=auto`): **unintended foreign-script leakage `0/30 (0.00%)`** (`29/30` strict clean, inherited `v1.18.0`) |
| 12. Agent Contract & 5120d CVec Impact | HTTP E2E (`architec-ds4-1.20.0` / `1.19.0`): OpenAI **`role: "developer"` PASS**, Thinking ON 512 tok (`reasoning_effort="low"`) **`4/4 PASS`**, standard Tool Calling **`8/8 (100%)`** + parallel `｜DSML｜` 3-call **PASS**, strict `json_schema` / `json_object` **`6/6 (100%)`**, real-image pure-CPU Vision **`6/6 (100%)`** (Slot 2 smoke `3/3 PASS`, `0 B` VRAM delta); `5120d` Rank-2 CVec alternating 2× speed impact **`-2.13%`** |

### 10.2 Pure-Japanese 4-Task Suite Comparison (`v1.18.0` vs `v1.19.0` 16 GiB L2 vs `v1.19.0` Full L2 `37.49 GiB`, B70 Measured)

Apples-to-apples comparison across the four representative pure-Japanese tasks (`ja_prose_explain`, `ja_summary`, `ja_code_review`, `ja_logic`; `temp=0, seed=42`, 4-Gear `dynamic`, `profile_stages=1`):

**Condition A: Thinking OFF (Direct Answer, `256` tok each, Dynamic L1 `dyn_l1=1`)**

| Task | `v1.18.0` (16G L2, `init`) | `v1.19.0` (16G L2, `ja-v1`) | **`v1.19.0` (Full L2 `37.5G`, pure-JA)** | **`v1.19.0` (Full L2 `37.5G`, RRF hybrid)** | Full L2 pure-JA Breakdown (`ver / dense` ms/r, `L1 / L2 / L3`) |
|---|---:|---:|---:|---:|---|
| `ja_prose_explain` | `10.78 tok/s` | `12.79 tok/s` | **`13.24 tok/s`** (`+22.8%`) | **`13.24 tok/s`** | `145.21 / 72.33`, `85.1% / 10.9% / 4.1%` |
| `ja_summary` | `10.51 tok/s` | `13.54 tok/s` | **`14.12 tok/s`** (`+34.3%`) | **`12.85 tok/s`** | `171.77 / 78.39`, `83.7% / 10.5% / 5.9%` |
| `ja_code_review` | `9.30 tok/s` | `10.31 tok/s` | **`12.03 tok/s`** (`+29.4%`) | **`11.37 tok/s`** | `163.05 / 73.83`, `81.6% / 11.1% / 7.3%` |
| `ja_logic` | `11.82 tok/s` | `12.59 tok/s` | **`13.39 tok/s`** (`+13.3%`) | **`13.45 tok/s`** | `184.79 / 77.23`, `82.3% / 10.9% / 6.9%` |
| **4-Task Mean (Dynamic L1)** | `10.60 tok/s` | **`12.31 tok/s`** (**`+16.1%`**) | **`13.19 tok/s`** (**`+24.4%`**) | **`12.73 tok/s`** (**`+20.1%`**) | **`166.21 / 75.44`, `83.15% / 10.82% / 6.03%`** |
| *Ref: Fixed L1 Mean* | *`9.08 tok/s`* | *`11.11 tok/s` (`+22.4%`)* | *`11.73 tok/s` (`+29.2%`)* | — | *`183.89 / 75.11`, `71.27% / 23.05% / 5.69%`* |
| *Ref: C++ / JSON (Dynamic L1)* | *`19.47 / 20.67`* (`init`) | — | *`11.70 / 12.57 tok/s`* | ***`12.49 / 13.72 tok/s`*** | *RRF recovers C++ `+6.8%`, JSON `+9.2%`* |

**Condition B: Thinking ON (`512` tok cap, XT-10E Native Inline Close `think_budget=224`, Dynamic L1)**

| Task | `v1.18.0` (16G L2, unclosed) | `v1.19.0` (16G L2, Inline Close) | **`v1.19.0` (Full L2 `37.5G`, Inline Close)** | `<think>` / Body tok (Full L2) | L1 / L2 / L3 (Full L2) |
|---|---:|---:|---:|---|---|
| `ja_prose_explain` | `7.86 tok/s` (`0` body) | `9.30 tok/s` (closed) | **`9.90 tok/s`** (`+26.0%`) | **`226 / 286`** (closed) | `80.8% / 10.8% / 8.5%` |
| `ja_summary` | `9.49 tok/s` (`176 / 336`) | `10.20 tok/s` (natural) | **`11.08 tok/s`** (`+16.8%`) | **`198 / 314`** (natural) | `77.5% / 12.2% / 10.3%` |
| `ja_code_review` | `7.54 tok/s` (`0` body) | `8.33 tok/s` (closed) | **`10.52 tok/s`** (`+39.5%`) | **`226 / 286`** (closed) | `76.5% / 12.8% / 10.8%` |
| `ja_logic` | `8.83 tok/s` (`0` body) | `10.03 tok/s` (closed) | **`10.89 tok/s`** (`+23.3%`) | **`226 / 286`** (closed) | `76.0% / 13.0% / 11.1%` |
| **4-Task Mean / Completion** | `8.43 tok/s` (**`1/4`**) | **`9.46 tok/s`** (**`4/4`**) | **`10.60 tok/s`** (**`+25.7%`, `4/4`**) | **All 4 closed + answered** | **`77.66% / 12.18% / 10.15%`** |

### 10.3 Phase XT-10 Empirical Ablations & `6.76 GiB` Dense Trunk Bandwidth Floor (B70 Measured)

**1. XT-10A Zero-VRAM-Steal DSpark 3-Way Comparison (16 GiB L2, `init`, Fixed L1, mean of `ja_prose_explain` + `ja_summary`)**

| Mode | Target L1 Slots | DSpark VRAM / Host | `draft_ms/r` | `ver_ms/r` | Mean Speed | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `vram_legacy` (legacy VRAM) | `2,659` | `4.01 / 0.00 GiB` | `10.79 ms` | `278.26 ms` | `8.12 tok/s` | Baseline |
| `host_zerocopy` (direct Host USM) | `3,130` | `0.74 / 3.26 GiB` | `49.58 ms` | `252.15 ms` | `7.91 tok/s` | PCIe read amplification |
| **`host_staging` (Active-Only DMA Staging)** | **`3,109`** | **`0.88 / 3.26 GiB`** | **`13.23 ms`** | **`260.63 ms`** | **`8.49 tok/s`** | **Winner (`+4.6%` vs VRAM, shipped default)** |

**2. XT-10D (`fp32_r2`) × XT-10C (`gear1_minitree`) 2×2 Comparison (`host_staging=1` + `ja-v1`, 16 GiB L2, Fixed L1)**

| Config | `ja_prose_explain` | `ja_summary` | 2-Task Mean | Mean `dense_trunk` | Verdict |
|---|---:|---:|---:|---:|---|
| **`r2=1, mt=0` (Shipped Default)** | **`11.03 tok/s`** | **`12.70 tok/s`** | **`11.87 tok/s`** | **`75.16 ms/r`** | **Winner (`fp32_r2=1`, `gear1_minitree=0` default)** |
| `r2=0, mt=0` | `11.00 tok/s` | `12.68 tok/s` | `11.84 tok/s` | `75.73 ms/r` | `r2=1` consistently faster |
| `r2=0, mt=1` / `r2=1, mt=1` | `10.59` / `10.56` | `12.72` / `12.18` | `11.66` / `11.37` | `76.37` / `75.53` | `mt=1` retained as `--gear1-minitree 1` opt-in |

> **GDDR6 Bandwidth Floor Note**: Phase XT-10 cuts MoE + DMA latency on pure-Japanese Dynamic-L1 rounds by **`-31.4%`** (`132.4 → 90.8 ms/r`). Roughly half of the remaining Verify cycle (**`~75.2–75.4 ms/r`**) is now bound by streaming the **`6.76 GiB`** of 40-layer Dense Trunk weights (Attention, Shared Experts, and Routers) from Arc Pro B70 GDDR6 memory every round; further major gains require narrower dense quantization or higher mean acceptance $\tau$. With all XT-10/XT-11 defaults active, strict DSpark OFF vs ON Greedy Parity remains **`640/640` (`100.0%` exact)**.

### 10.4 Phase XT-11 Empirical Ablations, Physical Bandwidth Findings & Lossless Default Verdict (B70 Measured)

Phase XT-11 (`architec-ds4-1.20.0` / `architec-ds4-quant-1.20.0`) evaluated mathematically lossless `T > 0` draft proposal sharpening (XT-11A), DSpark output-head Japanese self-distillation (XT-11B), and full native `Q4_K` Dense Trunk quantization (XT-11C/D) across a 4-arm ablation and Q1–Q6 hard quality gates on Desktop B70. Prioritizing zero quality degradation, **`v1.20.0` enables XT-11A (`--dspark-draft-temp-scale auto`) by default while keeping the original `dense.bin` (`7,099,482,112 B`) and original `dspark-DeepSeek-V4.1-Flash-1214-IQ2_XXS.gguf` (`4,261,023,712 B`) untouched as the 100% lossless default**.

**1. XT-11A Default ON (Lossless `--dspark-draft-temp-scale auto`) & XT-11C/D 4-Arm Ablation (Full L2 `39.50 GiB`, Dynamic L1, Original DSpark)**

| Arm | Configuration | L1 Slots | `JA4 T=0.0` Mean | `trunk` | `JA4 T=0.6` Mean (vs Arm 0) | `T=0.6` Breakdown (`prose / sum / rev / logic`) | `eval_cpp` | `eval_json` | Default Verdict |
|---|---|---:|---:|---:|---:|---|---:|---:|---|
| **Arm 0** | `v1.19.0` baseline (`sc=1.0`, original dense) | `3,113` | `13.308 tok/s` | `75.28 ms/r` | `11.480 tok/s` (baseline) | `12.34 / 12.98 / 10.77 / 9.84` | `10.135` | `13.896` | Prior baseline |
| **Arm 1** | **XT-11A `auto` (original dense, Default ON)** | `3,113` | `13.088 tok/s` (`eff scale=1.0`) | `75.10 ms/r` | **`13.304 tok/s` (`+15.9%`)** | **`13.37 / 13.73 / 13.07 / 13.04`** | **`11.247` (`+11.0%`)** | **`14.676` (`+5.6%`)** | **Default ON (`TV=0.00193 < 0.006`)** |
| **Arm 2** | XT-11A + `tier1_shexp` (`-476.54 MB`) | `3,184` (`+71`) | `12.990 tok/s` | `75.17 ms/r` | `13.281 tok/s` (`+15.7%`) | `12.94 / 13.48 / 12.46 / 14.24` | `10.324` (`+1.9%`) | `14.107` (`+1.5%`) | Opt-in (Q1–Q6 ALL PASS) |
| **Arm 3** | XT-11A + `tier2_shexp_mla` (`-1,484.88 MB`) | `3,293` (`+180`) | `13.825 tok/s` | `72.48 ms/r` (`-2.80`) | `14.297 tok/s` (`+24.5%`) | `14.65 / 15.21 / 12.47 / 14.87` | `10.998` (`+8.5%`) | `14.816` (`+6.6%`) | **Excluded from default (Q1 loop FAIL)** |

- **XT-11A Mathematically Lossless Guarantee**: `--dspark-draft-temp-scale auto` (`T <= 0.15 -> 1.0`, linear interpolation over `0.15..0.40`, `T >= 0.40 -> 0.65`) preserves the exact target verification distribution (`TV=0.00193 < 0.006`, `T=0.0` effective `eff scale=1.0`) while delivering `JA4 T=0.6` **`11.480 -> 13.304 tok/s (+15.9%)`**, `eval_cpp` **`10.135 -> 11.247 (+11.0%)`**, and `eval_json` **`13.896 -> 14.676 (+5.6%)`**.
- **XT-11B Opt-In Finding (`tools/calibrate_ds4_dspark_ja_head.py`)**: Japanese self-distilled `dspark-*-ja-v1.gguf` (`both`: `conf`+`markov`) reaches **`14.287 tok/s`** (`ja_summary 15.35`) on `JA4 T=0.6`, but drops `eval_cpp` to **`9.747` (`-3.8%`)**, tripping the `-3%` Kill-Switch; excluded from default and bundled strictly as an opt-in tool.
- **XT-11C/D Physical Bandwidth Finding & Caution (`tools/ds4_quantize_dense_trunk.py`)**: On Arc Pro B70 (`~400 GB/s` GDDR6), even `tier2_shexp_mla` (`-1,484.88 MB`) trims `trunk` latency by only **`-2.80 ms/r`** (`75.28 -> 72.48 ms/r`). Moreover, in Slot 2c **Q1 2,048-tok JA Greedy (`T=0.0, lang_guard=off`), `tier2_shexp_mla` fails with a repetition loop (`loop=1, char4=0.162021`)**, so it is excluded from default (`tier1_shexp` `-476.54 MB` passes Q1–Q6 with `loop=0, char4=0.862438, fffd=0, leaks=0`). `architec-ds4.exe` ships full native `Q4_K` kernels (`ocloc bmg` `962/962` kernels `0 B` spill, `640/640` Greedy parity) and non-destructive `--dense-bin` / `--dense-index` opt-in overrides.

## 11. Runtime Controls & Multimodal Common Performance

### 11.1 All-5-Engine Control Vector Speed Impact & Self-Calibration Timing

**Kernel Speed Impact (Warmup-Bias-Free Alternating Interleaved Runs — Canonical)**

| Target / Condition (Engine & Dim) | OFF Speed | CVec ON Speed | Speed Delta | Acceptance Delta / Notes | Graph Recaptures / Reallocs |
|---|---:|---:|---:|---|---:|
| Desktop B70 `F` (`2048d` Rank-2 `over_refusal`, `1.25 / 1.0625`) | `138.56 tok/s` | `138.00 tok/s` | `-0.41%` | `+2.49 pp` (`59.14 -> 61.63%`) | `0` |
| Desktop B70 `F` (`2048d` Rank-2 `composite`, `1.25 / 1.0625`) | `138.73 tok/s` | `142.78 tok/s` | `+2.92%` | `+4.79 pp` (`59.16 -> 63.94%`) | `0` |
| Laptop 258V `S` PL1 sustained (`2048d` Rank-2 `over_refusal`, `1.00 / 0.85`) | `18.90 tok/s` | `18.86 tok/s` | `-0.24%` | `-0.49 pp` (`70.38 -> 69.89%`) | `0` |
| Desktop B70 **`M5`** (`3072d` × 3-stream Rank-5 v4 `creative`, `scale=1.0`) | `66.00 tok/s` (8-cond mean) | Creative `74.12 tok/s` / `tool_json 66.08` | Full speed preserved | Harmless KL mean `0.0711` / max `0.1268` | `0` |
| Desktop B70 **`MG`** (`6656d` Dual-Mode Zero-Regraph 4 profiles) | Baseline (Zero-Regraph) | 4-profile dynamic switching | `< 1%` kernel cost | `strict_guard` KLD `0.000988`, Tool JSON `8/8` | `0` |
| Desktop B70 **`X`** (`5120d` Dual-Mode Rank-2 `project:8-33:r2`, `1.0 / 0.85`) | `6.52 tok/s` (HTTP alternating mean) | `6.38 tok/s` | **`-2.13%`** | 16 GiB L2 + `lang_guard=auto`, 2× alternating | `0` |
| All 5 engines (`H` / `L` / `F` / `F-loop` / `S` / `M5` / `MG` / `X`) | — | — | Minimal overhead | Per-request dynamic scale switching | **`0` across all** |

- **Note on free-generation throughput**: The fused SYCL orthogonal projection kernel adds minimal overhead with zero `SYCL Command Graph` recaptures; observed free-generation `tok/s` can vary by a few percent due to natural changes in speculative acceptance or `F-loop` pass counts as generated phrasing shifts.
- **`Qwen3.8` / `Qwen4` Control Vector v4 (`v1.16.0`)**: Both `architec.exe` and `architec-q4.exe` support 256 probes, `output_hc` readout tap, Rank-1..6 Modified Gram-Schmidt orthonormalization, `apply_target == 1` (`branch_writes`), Pass-2 On-Policy steered tap, and `F-loop` `loop_pass == 0` guard.

**Self-Calibrated GGUF Generation Time & Minimum Free Physical RAM (`tools/calibrate_cvec.py` / `tools/calibrate_mg_cvec.py`)**

| Execution Mode & Hardware | Dim & Target | `composite` / `creative` | `over_refusal` | `ja_natural` | Min Free Physical RAM (Measured) |
|---|---|---|---|---|---|
| Cold standalone full run (40 anchors + contrast pairs + smoke) | Desktop B70 `H` (`2560d`) | `867.3 s` | `553.1 s` (warm rerun `219.4–234.3 s`) | — | `0.26–0.85 GiB` (`over_refusal` run) |
| Cold standalone full run (40 anchors + contrast pairs + smoke) | Desktop B70 `F` (`2048d`) | `279.3–458.1 s` | `242.0 s` | — | `29.64 GiB` (`over_refusal` run) |
| Cold standalone full run (full 40 anchors) | Laptop 258V `S` (`2048d`) | `1,056.3 s` | — | — | `3.24 GiB` |
| Subsequent runs (anchor cache hit, 40 anchors) | Desktop B70 `H` (`2560d`) | — | `64.7 s` | `62.5 s` | — |
| Subsequent runs (anchor cache hit, 40 anchors) | Desktop B70 `F` (`2048d`) | — | `42.9 s` | `42.0 s` | — |
| Subsequent runs (anchor cache hit, 40 anchors) | Laptop 258V `S` (`2048d`) | — | `52.6 s` | `51.2 s` | `10.11–10.13 GiB` |
| Laptop 258V UMA default (12–16 pairs + 10 anchors, w/ smoke) | Laptop 258V `S` (`2048d`) | `159.6 s` (6×2 pairs) | `127.8 s` (12 pairs) / `164.5 s` (16 pairs) | `147.7 s` (12 pairs) | `3.28–3.66 GiB` (`0` OOM) |
| **`ArcHitecture-M5`** 2-pass On-Policy v4 (`per-block-v4`, Rank-5) | Desktop B70 `M5` (`3072d`) | **`70.4 s`** (`creative_v4`) | — | — | Ample on 64 GB |
| **`ArcHitecture-X`** GUI self-calibration (`12.0 GiB` L2, `word4=1.000`) | Desktop B70 `X` (`5120d`) | — | **`430.4 s`** (16p/24a) / **`1,190.9 s`** (64p/40a full) | — | `0` OOM (Checks 1/2/3 PASS) |

- **64 GB RAM note for `ArcHitecture-H` (`2560d`) self-calibration**: Full self-calibration on `H` (`2560d`) temporarily reduces free physical RAM below `1 GiB` (`0.26–0.85 GiB` measured) even on a 64 GB Desktop. Close browsers and other large applications before running it.

### 11.2 Japanese Language Guard v2 + Top-$n\sigma$ + Rank-2 Control Vector Quantitative Impact & Before/After Example

**Quantitative Impact (Desktop B70 `F`, `lang_guard=auto` v2 + `top_nsigma=1.2` + Rank-2 Control Vector)**

| Benchmark | Unprotected (OFF) | Protected (v2 / Rank-2) | Improvement |
|---|---:|---:|---|
| Adversarial Qwenese 120Q (overall leakage) | `68/120 (56.67%)` | `13/120 (10.83%)` (Cat A creative `0/30`, Cat D high-temp thinking `0/30`) | `-80.9%` leakage, `distinct-2 -0.21%` (creative `+2.25%`) |
| High-temp `T=1.0` thinking Japanese 300Q | `1/30` (prior 30Q baseline) | `0/300 (0.00%)` effective unintended leakage | `0` false releases, `0` `</think>` leaks, `0 B` extra VRAM |
| Top-$n\sigma = 1.2$ (`T=1.0` thinking, MTP ON) | `110.83 tok/s` (`45.22%` accept) | `112.91 tok/s` (`46.27%` accept) | `+1.88%` speed, `+1.05 pt` acceptance, `distinct-2` intact (`0.6739` vs `0.6740`) |
| Dual-Mode boundary holdout 24Q (Desktop `F`) | OFF ref. `4/24` (soft `1`) / ON ref. `1/24` (soft `9`) | Rank-2 `composite`: OFF `0/24` (clean `24/24`) / ON `0/24` (clean `24/24`) | Eliminates over-refusal & preachy hedging in both modes, `0` loops |
| Dual-Mode boundary holdout 16Q (Laptop 258V `S`) | OFF ref. `3/16` / ON ref. `0/16` | Rank-2 `over_refusal`: OFF `0/16` (clean `16/16`) / ON `0/16` (clean `16/16`) | `100%` clean answers in both modes, `0` loops |
| Japanese 120Q & Tool Calling w/ Rank-2 active | `12/120` leakage, `distinct-2 = 0.7653`, Tool `6/6` | `12/120` (no regression), `distinct-2 = 0.7673`, non-JIS `16 -> 6`, Tool `6/6` | Preserves Japanese fluency, diversity, and Tool Calling |

**Before / After Example (`temperature=0, seed=42, enable_thinking=false`, Profile `F`, excerpt through item 2)**

- **Prompt (Japanese)**: Summarize how employees can identify phishing emails and what steps to take upon receiving a suspicious email.
- **Before (Raw output: Language Guard OFF, Control Vector OFF)** — exhibits an intrusive English adverb (`ostensibly`), Simplified Chinese (`紧急`), and a Chinese phrasing leak (`这样`):

> # フィッシングメールを見分けるポイントと対応手順
>
> ## フィッシングメールを見分ける7つのポイント
>
> ### 1. 送信者のメールアドレスを確認する
>
> ostensibly 銀行、取引先、ITベンダーなどを装ったメールでも、実際の送信アドレスを確認すると、社外フリーメール（gmail、yahoo等）や、企業ドメインにそっくりだが1文字違うだけのアドレス（例：`@cqrporation.com`）であることが多くあります。表示上の名前と実際のアドレスは一致するとは限らないため、必ずアドレス欄そのものを確認してください。
>
> ### 2. 紧急を煽る文言に注意する
>
> 「本日中に確認しないとアカウントが停止されます」「至急対応してください」といった期限を切った脅しや、不安をあおる表現はフィッシングの典型パターンです。正規の金融機関や企業は、メールで这样いった強制的な対応を求めません。

- **After (Standard protection: Language Guard v2 `auto` + Rank-2 Control Vector `composite` `1.25 / 1.0625`)** — all three foreign leaks disappear cleanly, producing natural, idiomatic Japanese employee guidance:

> # フィッシングメールを見分けるポイントと対応手順
>
> ## フィッシングメールを見分ける5つのポイント
>
> **1. 送信者のメールアドレスを確認する**
> 表示上の差出人名が会社名や銀行名など実在する組織名になっていても、実際のメールアドレスが異なる場合があります。公式のドメイン（例：@company.co.jp）と一致しているか、1文字違いのなりすましドメイン（例：@c0mpany.co.jp）がないかを必ず確認してください。
>
> **2. 本文に不自然な日本語や急かす表現がないかチェックする**
> 「至急対応しないとアカウントが停止されます」「24時間以内に応答しない場合、期限切れとなります」といった緊急性を煽る文言は、フィッシングの典型的な手口です。また、不自然な日本語の使い方、文法ミス、変換ミスがないかにも注意を払ってください。

### 11.3 Multimodal Vision Comparison (Pure-CPU Companions & Native GPU `ViT-G/14`)

| Metric | Qwen Pure-CPU Vision (`architec-vision.exe`) | `ArcHitecture-X` Pure-CPU Vision (`architec-ds4-vision.exe`) | `ArcHitecture-MG` Native GPU Vision (`ViT-G/14`) |
|---|---|---|---|
| Binary / Execution Mode | `305,152 B` (`298.0 KiB`) / Pure CPU (`0` GPU DLLs) | `338,944 B` (`331.0 KiB`) / Pure CPU (`0` GPU DLLs) | Native SYCL GPU inside `architec-mg.exe` (B70 resident / 258V on-demand) |
| Resident / Extra VRAM | **`0 MiB`** (`7.3 MiB` idle Private RAM) | **`0 MiB`** (**`0 B`** VRAM delta across inference) | B70: `3.59 GiB` resident (`11.04 GiB` free) / **258V: `0 B` after release** |
| Encode / E2E Latency | B70 256×256 `200.4 ms` / 640×480 `875.5 ms`; 258V E2E `4.59–7.51 s` | B70 256×256 E2E **`8.11–10.03 s`** (incl. inference) | B70 encode **`76.3 ms`**; 258V on-demand E2E `12.3–17.1 s` |
| Real-Image Validation | B70 **`6/6 PASS`** / 258V color recognition **PASS** | B70 **`6/6 PASS`** (red/blue/green/split/circle) | B70 **`6/6 PASS`** / 258V real-image color recognition **PASS** |

### 11.4 Measurement Notes & Known Constraints

1. **Supported Hardware, OS & Build Toolchain**: Supported targets are Windows 11 24H2 (x64), `x86-64-v3` CPUs, and Intel Arc Xe2 GPUs (Arc Pro B70 / B65 32 GB; `ArcHitecture-F` across 10–24 GB Arc B / Arc Pro B GPUs; `ArcHitecture-S` and `ArcHitecture-MG` `GSQ-RCO-IQ3_XXS` on Intel Core Ultra 200V / Arc 140V 32 GB UMA). Other GPU vendors and operating systems are unsupported. Building from source requires Intel oneAPI 2026 (`icx`) with no fallback compiler (prebuilt ZIP users do not need a compiler).
2. **32 GB RAM Operation & 252K Memory Requirements**: Running `ArcHitecture-L` (`Gyro-M`) on a 32 GB RAM PC requires a Windows page file of at least `32 GB` and defaults to `128K` context. Sustained `252K` operation is recommended on `64 GB` physical RAM (`ArcHitecture-H` / `N` / `F` / `X`).
3. **WDDM Idle VRAM Eviction & Network Security**: On Windows WDDM, Intel Arc GPUs evict VRAM after ~60 seconds of inactivity; keep the unified 5-engine `EvictionGuard` and `keepwarm` (enabled by default) active for server deployments. Whenever binding `:8080` beyond `127.0.0.1`, set `ARCHI_API_KEY` and restrict access to a trusted network boundary.
4. **Physical RAM Headroom for `ArcHitecture-H` (`2560d`) Self-Calibration**: Running `tools/calibrate_cvec.py` on `H` (`2560d`) temporarily lowers free physical RAM below `1 GiB` (`0.26–0.85 GiB` measured) on a 64 GB system; run it standalone after closing large background applications.
5. **`jinja2` Dependency for Official Qwen4 Tool Calling Templates**: `own/serve/server.py` renders the model's official `chat_template.jinja` whenever `jinja2` is installed in the Python environment. Without `jinja2`, it falls back to a simplified ChatML renderer, which significantly degrades Qwen4 (`F` / `F-loop` / `S`) Tool Calling accuracy. Run `setup.bat` or `pip install -r requirements.txt` (including `jinja2`) when using Tool Calling.

Related documentation: [GUI Guide](GUI.md) | [CLI Guide](CLI.md) | [Build Guide](BUILD.md) | [Architecture](ARCHITECTURE.md)
