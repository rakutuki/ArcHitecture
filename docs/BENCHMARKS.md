<!-- Origin: own (ArcHitecture) -->
<!-- SPDX-License-Identifier: MIT -->
# ArcHitecture-core — Verified Benchmarks (v1.11.0)

**English** | [日本語](BENCHMARKS.ja.md)

All numbers in this document are primary hardware measurements obtained under unified protocols and interleaved cross-comparison runs (floor-mean comparison). All five profiles (`ArcHitecture-H`, `ArcHitecture-L`, `ArcHitecture-F`, `ArcHitecture-F-loop`, and `ArcHitecture-S`) are presented across a common 12-item scorecard covering startup speed, memory footprint, inference throughput, quality, runtime controls, and multimodal Vision performance.

## 1. Reference Platforms & Methodology

### 1.1 Reference Hardware

| Item | Desktop dGPU Reference (`H` / `L` / `F` / `F-loop`) | Laptop 32 GB UMA Reference (`S`) |
|---|---|---|
| OS | Windows 11 24H2 (x64) | Windows 11 24H2 (x64) |
| CPU | AMD Zen 5 (16C/32T, runtime AVX-512 auto-dispatch) | Intel Core Ultra 7 258V (8C/8T, AVX2 + AVX-VNNI) |
| Memory | 64 GB DDR5-5600 (61.6 GiB usable) | 32 GB LPDDR5X-8533 unified memory (31.52 GiB usable UMA) |
| GPU | Intel Arc Pro B70 32 GB (Xe2 BMG-G31) | Intel Arc 140V integrated GPU (16 GB shared budget, Driver `32.0.101.9150`) |
| Power Envelope | Desktop workstation (unconstrained) | PL1 17W sustained / PL2 burst |
| Release Binary | Portable single binary (`generic-x86_64-v3`, 0 bundled DLLs, 0 AVX-512 instructions in generic `.obj` units) | Identical portable single binary (`generic-x86_64-v3`) |

Low-RAM (32 GB) scaling uses controlled host memory ballooning, and 10–24 GB VRAM scaling uses `--vram-budget-mib` hard ceilings simulating Intel Arc B570 (10 GB) through Arc Pro B60 (24 GB).

### 1.2 Measurement Discipline, Startup Metrics & Inherited Data Policy

- **Floor-mean comparison (jitter control)**: To suppress Windows WDDM startup and cache jitter, repeated runs use the mean of samples within 1% of the best run (floor mean), and feature on/off comparisons use interleaved alternating runs under identical conditions.
- **Three unified startup speed metrics (`v1.11.0` release binaries)**:
  - **Warm Engine Init (ms)**: Floor mean across 3 warm boots (OS file cache warm) of the total initialization time reported in the engine log (`startup_timing_ms` total).
  - **Warm API Ready (s)**: Floor mean from server launch until `GET /health` returns `loaded=true` (parenthesized value includes completion of the first generated token).
  - **Cold First API Ready (s, reference)**: Single boot immediately after explicitly purging the Windows Standby List, reflecting realistic cold-storage startup latency.
- **Policy for inherited measurements and cross-profile references**:
  - For long-horizon and multi-question benchmarks (64K–252K long context, 300-prompt Japanese purity, 24-question reasoning, 6,000–6,400-token endurance, and 4-way parallel throughput) where inference-kernel equivalence has been verified, primary measurements from the same profile are carried forward directly into the tables.
  - Only where a profile has no standalone measurement for a specific cell is a measurement from a closely related profile (same engine/model family) shown explicitly as `Ref. (F measured: ...)` so it is never confused with a native measurement of that profile.

## 2. Executive Cross-Profile Comparison (All 5 Profiles)

### 2.1 Core Specifications, Startup Speed, Memory & Headline Throughput (`v1.11.0` Unified Conditions)

| Metric | `ArcHitecture-H` | `ArcHitecture-L` | `ArcHitecture-F` | `ArcHitecture-F-loop` | `ArcHitecture-S` |
|---|---|---|---|---|---|
| Target Model | `Qwen3.8-Flash-Next` (`UD-IQ4_XS` + embedded 51B Engram `IQ4_NL`) | `Qwen3.8-Flash-Next` `Gyro-M` (`TQ2_0` + 51B Engram `Q8_0`) | `Qwen4-35B-A3B` (`UD-Q4_K_XL` + `engram-Q8_0`) | `Qwen4-35B-A3B` (`UD-Q4_K_XL` + `engram-Q8_0` + Loop) | `Qwen4-35B-A3B` (`UD-IQ4_XS` + embedded `engram-IQ4_NL`) |
| Binary (Size) | `architec.exe` (`28.78 MiB`) | `architec.exe` (`28.78 MiB`) | `architec-q4.exe` (`29.65 MiB`) | `architec-q4.exe` (`29.65 MiB`) | `architec-q4.exe` (`29.65 MiB`) |
| Reference Hardware | 64 GB RAM + B70 32 GB | 32 GB RAM sim + B70 32 GB | 64 GB / 32 GB RAM + B70 32 GB | 64 GB / 32 GB RAM + B70 32 GB | Core Ultra 7 258V 32 GB UMA |
| Default Context / KV | 252K (max 252K) / `int8` | 128K / `int8` | 64K (max 252K) / `int8` | 64K (max 252K) / `int8` | 32K (64K supported) / `int8` |
| Warm Engine Init | `3,645.0 ms` | `4,896.5 ms` | `3,191.1 ms` | `3,263.7 ms` | `6,850.8 ms` |
| Warm API Ready (w/ 1st tok) | `4.37 s` (`4.73 s`) | `5.62 s` (`5.90 s`) | `3.82 s` (`3.95 s`) | `3.83 s` (`4.06 s`) | `7.68 s` (`8.56 s`) |
| Cold API Ready Ref. (w/ 1st tok) | `11.23 s` (`12.39 s`) | `13.78 s` (`14.96 s`) | `10.97 s` (`11.24 s`) | `11.22 s` (`11.48 s`) | `10.61 s` (`11.52 s`) |
| Resident Expert Slots (default ctx) | `9,354–9,355` slots | `18,965–18,967` slots | `10,240` slots (100% resident) | `10,240` slots (100% resident) | `6,509–7,752` slots (L1 UMA) |
| Free VRAM / Post-Boot Free RAM | `1,101 MiB` / `43.0–43.3 GiB` | `980–981 MiB` / 32 GB sim min `1.44 GiB` | `7,574–7,575 MiB` / `47.1–48.2 GiB` | `7,574 MiB` / `47.1–48.1 GiB` | UMA shared / `3.17–4.25 GiB` |
| Representative Decode Speed | `81.8 tok/s` (32K) / `76.8 tok/s` (252K) | `80.4 tok/s` (4K) / `74.0 tok/s` (83K) | `141.3–148.0 tok/s` (short–64K) | `102.6 tok/s` (short Auto) / `106.4 tok/s` (32K) | PL1 17W sustained `21.55 tok/s` (pure `24.33`) / PL2 pure `28.2–31.6 tok/s` |

### 2.2 Cold Prefill TTFT, Decode Speed & Parallel Throughput by Context Length

| Metric | `ArcHitecture-H` | `ArcHitecture-L` | `ArcHitecture-F` | `ArcHitecture-F-loop` | `ArcHitecture-S` |
|---|---|---|---|---|---|
| Cold Prefill TTFT (short / 4K) | `0.64 s` (short) | `2.92 s` (4K) | `0.22 s` (short) | `0.29 s` (short) | `6.32 s` (1K) / `15.83 s` (4K) |
| Cold Prefill TTFT (8K / 16K) | — | — | — | — | `28.22 s` (8K) / `58.78 s` (16K) |
| Cold Prefill TTFT (32K / 64K) | `13.77 s` (32K interleaved) / `20.82 s` (64K) | `14.38 s` (32K) / `40.97 s` (83K) | `11.59 s` / `15.22 s` | `11.67 s` / `15.16 s` | — |
| Cold Prefill TTFT (128K / 252K) | `35.19 s` / `73.63 s` (252K interleaved `86.48 s`) | Ref. (H measured: `35.19 s` / `73.63 s`) | `28.48 s` / `62.12 s` | `28.50 s` / `61.37 s` | — |
| Single Decode (32K / 64K) | `66.8` (interleaved `81.8`) / `43.3 tok/s` | `74.0 tok/s` (83K) | `144.2` / `148.0 tok/s` | `106.4` / `78.5 tok/s` | PL1 sustained `21.55 tok/s` (32K default) |
| Single Decode (128K / 252K) | `33.6` / `36.6` (interleaved `76.8`) `tok/s` | `74.0 tok/s` (128K ctx, 83K prompt) | `103.8` / `106.8 tok/s` | `71.2` / `78.3 tok/s` | — |
| MTP Acceptance / Speedup | `59.6–61.9%` / Ref. (F measured: `1.50×`) | `44.5%` / Ref. (F measured: `1.50×`) | `58.5%` / `1.50×` (`+50.29%`) | `69.5%` / Ref. (F measured: `1.50×`) | `72.44%` / `1.27×` (decode `1.268×`) |
| 64K 4-Way / 128K 3-Way Parallel | `29.58` / `80.42 tok/s` (1-slot serial) | Ref. (H measured: `29.58` / `80.42 tok/s` serial) | `209.20` (4 slots) / `211.22 tok/s` (3 slots) | `138.09` (4 slots) / `139.98 tok/s` (3 slots) | Single-slot sustained PL1 `18.93–20.35` / PL2 `28.2–31.6 tok/s` |

### 2.3 Quality, Agent Contract, 7-Axis Summary & Selection Guide

| Metric | `ArcHitecture-H` | `ArcHitecture-L` | `ArcHitecture-F` | `ArcHitecture-F-loop` | `ArcHitecture-S` |
|---|---|---|---|---|---|
| Japanese 300Q Effective Leakage | `0/300 (0.00%)` | Ref. (H measured: `0/300`; L quality gate 5 JA prompts PASS) | `5/300 (1.67%)` (LG v2 high-temp thinking `0/300`) | `8/300 (2.67%)` (LG v2 Ref.: F `10.0%` / 120Q) | 6,400-tok non-JIS/Hangul/FFFD `0`; Rank-2 12Q `0/12` |
| Foreign 27Q Normal Response | `19/27 (70.4%)` | Ref. (H measured: `19/27`) | `23/27 (85.2%)` (auto-release `27/27`) | `23/27 (85.2%)` | `23/27 (85.2%)` |
| Reasoning 24Q (`low` / `high`) | `58.33%` / `45.83%` | Ref. (H measured: `58.33%` / `45.83%`) | `50.00%` / `41.67%` | `45.83%` / `50.00%` (completed `92.3%`) | Ref. (F measured: `50.00%` / `41.67%`) |
| Long Output Stability (`word4` / loops) | 6,000 tok `0.9475` / `0` | 8,706 tok PASS; Ref. (H measured: `0.9475` / `0`) | 6,000 tok `0.9633` / `0` (LG v2 6,400 tok `0.9916`) | 6,000 tok `0.9548` / `0` | 6,400 tok `0.9895–1.0000` / `0` |
| Smoke / Vision / Strict JSON | `5/5` / `6/6` / `6/6 (100%)` | `5/5` / real-image PASS / Ref. (H measured: `100%`) | `5/5` / `6/6` / `6/6 (100%)` | `5/5` / `6/6` / `6/6 (100%)` | `5/5` (with `jinja2`) / real-image PASS / `2/2 (100%)` |
| Tool Calling | `8/8 (100%)` | Tool call PASS (quality gate) | `7/8 (87.5%)` (standard 6Q `6/6`) | `7/8 (87.5%)` | Smoke `2/2` & standard 6Q `6/6 (100%)` (with `jinja2`) |
| Rank-2 Control Vector Graph Recaptures | `0` | `0` | `0` (interleaved `-0.41%` to `+2.92%`) | `0` | `0` (interleaved PL1 `-0.24%`) |

Normalized 7-axis symmetric comparison scores on Desktop B70 (`H` vs `F` vs `F-loop`, identical prompts, seeds, and MTP ON; 0–100 scale, pre-fixed weights):

| Axis | Weight | `H` (Default) | `F` (Fast / Parallel) | `F-loop` (Deep Thinking) | Leader |
|---|---:|---:|---:|---:|---|
| 1. Speed, Wall-Clock & Parallel Throughput | 20% | `45.02` | `100.00` | `74.11` | `F` |
| 2. Reasoning, Code & Math (24Q × `low`/`high`) | 25% | `52.08` | `45.84` | `47.91` | `H` (`F-loop` #1 on `high`) |
| 3. Japanese Purity & Multilingual Stability | 15% | `83.56` | `68.09` | `58.09` | `H` |
| 4. Long-Context Endurance (32K–252K) | 15% | `72.92` | `77.92` | `72.92` | `F` |
| 5. Agent Contract (Tool / JSON / Vision / Smoke) | 10% | `100.00` | `96.88` | `96.88` | `H` |
| 6. Long-Output Stability (6,000 tok `temp=0`) | 5% | `96.97` | `97.94` | `97.34` | `F` (all 3 PASS) |
| 7. Memory Headroom & Zero-Crash Stability | 10% | `70.90` | `93.03` | `92.98` | `F` (`F-loop` near tie) |
| Weighted Balance Score | 100% | `67.43` | `77.25` | `70.30` | `F` (`H` leads all 3 quality pillars) |

**Workload Selection Guide**

- **Best Japanese fluency, 100% agent reliability, and 252K context (64 GB RAM + 32 GB VRAM)**: **`ArcHitecture-H`** (default production profile)
- **Running Qwen3.8 at 128K context on 32 GB RAM (32 GB VRAM)**: **`ArcHitecture-L`** (Windows page file ≥ 32 GB)
- **Peak single-stream speed, multi-slot concurrency, and 10–24 GB VRAM GPUs**: **`ArcHitecture-F`** (`7.07×` over `H` at 64K 4-way)
- **Deep multi-pass reasoning for hard math and algorithms (1× KV memory)**: **`ArcHitecture-F-loop`** (`50.00%` on `high` reasoning, `92.3%` on completed answers)
- **32 GB UMA laptops (Core Ultra 200V / Arc 140V) and zero-disk confidential sessions**: **`ArcHitecture-S`** (supports `--ephemeral`)

## 3. `ArcHitecture-H` (`Qwen3.8-Flash-Next`, 64 GB RAM + B70 32 GB)

### 3.1 Common 12-Item Scorecard

| Item | Verified Measurement / Specification |
|---|---|
| 1. Model & Binary | `Qwen3.8-Flash-Next UD-IQ4_XS` + embedded 51B Engram `IQ4_NL` / `architec.exe` (`30,179,328 B` / `28.78 MiB`) |
| 2. Hardware & Power | Desktop 64 GB RAM + Intel Arc Pro B70 32 GB (unconstrained desktop power) |
| 3. Context & KV | Default 252K (max 252K), KV `int8`; long-context accuracy 32K/64K/128K `75.0%`, 252K `66.7%` |
| 4. Startup Speed (`v1.11.0`) | Warm Engine Init `3,645.0 ms`, Warm API Ready `4.37 s` (`4.73 s` w/ 1st tok), Cold API Ready Ref. `11.23 s` (`12.39 s` w/ 1st tok) |
| 5. Memory Footprint | Resident expert slots `9,354–9,355` (252K default), free VRAM `1,101 MiB`, post-boot free RAM `42.96–43.35 GiB`, peak Private `37.38 GiB` |
| 6. Cold Prefill TTFT | Short `0.64 s`, 32K `13.77 s` (interleaved), 64K `20.82 s`, 128K `35.19 s`, 252K `73.63 s` (interleaved `86.48 s`) |
| 7. Single Decode Speed | 32K interleaved floor `81.8 tok/s`, 252K interleaved floor `76.8 tok/s` (7-axis unified floor: short `43.62`, 32K `66.78`, 64K `43.27`, 128K `33.59`, 252K `36.62 tok/s`) |
| 8. MTP Acceptance & Speedup | Acceptance `59.57–60.0%` (`v1.11.0` measured), 32K `61.9%` / 252K `59.3%`; speedup: Ref. (F measured: `1.50×`) |
| 9. Parallel / Thermal Throughput | 1-slot serial design (64K serial `29.58 tok/s`, 128K serial `80.42 tok/s`) |
| 10. Long Output & Stability | 6,000-tok `temp=0`: `word4=0.9475`, infinite loops `0`, `71.62 tok/s`; continuous load crashes `0` / 5xx `0` / graph warnings `0` |
| 11. Japanese Purity & Reasoning | Japanese 300Q effective leakage `0/300 (0.00%)`, high-temp thinking 30Q `0/30`, `</think>` leakage `0/330`, foreign 27Q `19/27`; reasoning 24Q `low 58.33% (14/24)` / `high 45.83% (11/24)` |
| 12. Agent Contract & Rank-2 Impact | Smoke `5/5`, real-image Vision `6/6`, Tool Calling `8/8 (100%)`, strict JSON `6/6 (100%)`; Rank-2 runtime Graph recaptures `0` (see Section 8.1 for canonical kernel speed impact) |

### 3.2 `UD-IQ4_XS` vs `IQ3_S` Detail (`spec=4`, `kv=int8`)

| Metric | `UD-IQ4_XS` (32K / 252K) | `IQ3_S` (32K / 252K) |
|---|---|---|
| Cold Prefill (interleaved mean) | `13.77 s` / `86.48 s` | `12.85 s` / `83.19 s` |
| Decode (interleaved floor) | `81.8 tok/s` / `76.8 tok/s` | `82.3 tok/s` / `77–80 tok/s` |
| Own-Kernel GPU Share (`R_all`) | `97.0%` / `98.3%` | `97.0%` / `98.4%` |
| Resident Expert Slots / Free VRAM | `9,330–9,355` slots / ~`1,101 MiB` | `11,513` slots / ~`1,030 MiB` |
| 32K / 252K Teacher-Forced Parity | 0-ULP exact match | 0-ULP exact match |

## 4. `ArcHitecture-L` (`Qwen3.8-Flash-Next Gyro-M`, 32 GB RAM + B70 32 GB)

### 4.1 Common 12-Item Scorecard

| Item | Verified Measurement / Specification |
|---|---|
| 1. Model & Binary | `Qwen3.8-Flash-Next Gyro-M` (`TQ2_0 / TQ2_T` + 51B Engram `Q8_0`) / `architec.exe` (`30,179,328 B` / `28.78 MiB`) |
| 2. Hardware & Power | Desktop 32 GB RAM cap (balloon simulation, Windows page file ≥ 32 GB) + Intel Arc Pro B70 32 GB |
| 3. Context & KV | Default 128K (`ARCHI_LOW_RAM_PROFILE=1`), KV `int8`; resident slots 64K `19,793` / 128K `18,966` / 252K `17,308` |
| 4. Startup Speed (`v1.11.0`) | Warm Engine Init `4,896.5 ms`, Warm API Ready `5.62 s` (`5.90 s` w/ 1st tok), Cold API Ready Ref. `13.78 s` (`14.96 s` w/ 1st tok) |
| 5. Memory Footprint | Resident expert slots `18,965–18,967` (128K), free VRAM `980–981 MiB`; 32 GB sim min free RAM 64K `1.83 GiB` / 128K `1.44 GiB` / 252K `0.93 GiB` (128K commit `40.48 GiB`) |
| 6. Cold Prefill TTFT | 4K `2.92 s`, 32K `14.38 s`, 83K `40.97 s` (32 GB sim `pin0-c512`); 128K/252K: Ref. (H measured: `35.19 s` / `73.63 s`) |
| 7. Single Decode Speed | 32 GB sim 4K `80.36 tok/s`, 83K `74.01 tok/s` (`90.5%` of 64 GB baseline; auto profile 4K `78.12` / 83K `67.87 tok/s`) |
| 8. MTP Acceptance & Speedup | Acceptance `44.47%` (`v1.11.0` measured); speedup: Ref. (F measured: `1.50×`) |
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
| 1. Model & Binary | `Qwen4-35B-A3B UD-Q4_K_XL` + standalone `engram-Q8_0` (`--ple-io direct`, `--loop-mode off`) / `architec-q4.exe` (`31,086,080 B` / `29.65 MiB`) |
| 2. Hardware & Power | Desktop 64 GB / 32 GB RAM + Intel Arc Pro B70 32 GB (plus 10–24 GB VRAM simulation) |
| 3. Context & KV | Default 64K (128K / 252K supported), KV `int8`; long-context accuracy 32K `75.0%`, 64K `100.0%`, 128K `75.0%`, 252K `66.7%` |
| 4. Startup Speed (`v1.11.0`) | Warm Engine Init `3,191.1 ms`, Warm API Ready `3.82 s` (`3.95 s` w/ 1st tok), Cold API Ready Ref. `10.97 s` (`11.24 s` w/ 1st tok) |
| 5. Memory Footprint | Resident expert slots `10,240` (100% resident), free VRAM 64K `7,574–7,575 MiB` / 128K `6,701 MiB` / 252K `4,947 MiB`, post-boot free RAM `47.13–48.18 GiB`, peak Private `33.94 GiB` |
| 6. Cold Prefill TTFT | Short `0.22 s`, 32K `11.59 s`, 64K `15.22 s`, 128K `28.48 s`, 252K `62.12 s` |
| 7. Single Decode Speed | Short `141.34 tok/s`, 32K `144.22 tok/s`, 64K `148.00 tok/s`, 128K `103.80 tok/s`, 252K `106.79 tok/s` |
| 8. MTP Acceptance & Speedup | 24-run interleaved: acceptance `58.50%`, speedup `1.50×` (`93.53 -> 140.57 tok/s`, `+50.29%`) |
| 9. Parallel / Thermal Throughput | 64K 4-way `209.20 tok/s` (`7.07×` vs `H`), 128K 3-way `211.22 tok/s` (`2.63×` vs `H`); 24Q Wall-Clock `low 174.9 s` / `high 327.1 s` (`-48.5% / -45.9%` vs `H`) |
| 10. Long Output & Stability | 6,000-tok `temp=0`: `word4=0.9633`, infinite loops `0`, `176.50 tok/s` (LG v2 6,400-tok `word4=0.9916`, `line4=1.0000`, non-JIS `0`); crashes `0` / 5xx `0` / graph warnings `0` |
| 11. Japanese Purity & Reasoning | Japanese 300Q (v1 guard) leakage `5/300` (LG v2 high-temp thinking 300Q effective `0/300`, 120Q `10.0%`, Cat A/D `0/30`), foreign 27Q `23/27`; reasoning 24Q `low 50.00% (12/24)` / `high 41.67% (10/24)` |
| 12. Agent Contract & Rank-2 Impact | Smoke `5/5`, real-image Vision `6/6`, strict JSON `6/6 (100%)`, Tool Calling `7/8 (87.5%)` (standard 6Q `6/6`); Rank-2 interleaved speed delta `-0.41%` to `+2.92%`, Graph recaptures `0` |

### 5.2 Embedded MTP Speedup by Genre & 10/12 GB Low-VRAM Scaling

**Embedded `blk.40 Q5_K` MTP Speedup (B70 32 GB, 64K, 4-Boot Interleaved)**

| Genre | MTP OFF | MTP ON (`--spec 5 --mtp auto`) | Speedup | Acceptance |
|---|---:|---:|---:|---:|
| Overall (24 runs) | `93.53 tok/s` | `140.57 tok/s` | `+50.29%` | `58.50%` |
| Code | `93.04 tok/s` | `166.09 tok/s` | `+78.52%` | `74.33%` |
| Long context (8K) | `98.46 tok/s` | `181.82 tok/s` | `+84.65%` | `74.31%` |
| English | `92.63 tok/s` | `127.47 tok/s` | `+37.61%` | `52.62%` |
| Japanese | `92.10 tok/s` | `110.62 tok/s` | `+20.11%` | `46.23%` |

MTP adds only `+682 MiB` VRAM (`7,737 MiB` free on B70, all `10,240` experts resident) and maintains 0-ULP exact parity when OFF.

**Low-VRAM Scaling (32 GB RAM Balloon Simulation + `--vram-budget-mib`, 64K)**

| Simulated GPU | Mode | Used VRAM | Expert Slots | Decode Floor | Status |
|---|---|---:|---:|---:|---|
| 10 GB (Arc B570 sim) | MTP OFF | `9.25 GiB` | `2,652` | `92.31 tok/s` | PASS (Smoke `5/5`, 0 OOM) |
| 10 GB (Arc B570 sim) | MTP ON (`--batch auto` -> 1 slot) | `8.46 GiB` | `2,457` | `100.51 tok/s` | PASS (Smoke `5/5`, 0 OOM) |
| 12 GB (Arc B580 sim) | MTP OFF | `11.25 GiB` | `4,677` | `90.35–92.24 tok/s` | PASS (Smoke `5/5`, 0 OOM) |
| 5 GB (extreme floor) | Auto MTP OFF fallback | `4.05 GiB` | `451` | Safe degradation | PASS (0 OOM) |

**Long-Context Accommodation & Cold-JIT Concurrency (B70 32 GB)**

- **128K context**: all `10,240` experts resident; `--batch auto` admits 3 concurrent slots (`1,161 MiB` free VRAM, `211.22 tok/s` aggregate).
- **252K context**: all `10,240` experts resident (`4,947 MiB` free VRAM serial); `--batch auto` safely falls back to 1 slot with 0 OOM.
- **Cold JIT (`SYCL_CACHE_PERSISTENT=0`) + MTP ON + 4-way parallel**: startup eager MTP JIT warmup and per-slot non-MTP graceful degradation verified at 8/8 HTTP 200 with 0 crashes.
- **Direct-I/O Double-Buffered `blk.40` MTP Load & Adaptive Window (`v1.16.0`)**: Unbuffered double-buffered `blk.40` MTP sidecar loading cuts cold load time from **`0.42 s` to `0.16–0.20 s`** (`2,848–3,699 MiB/s` on NVMe; `ARCHI_Q4_BUFFERED_IO=1` fallback switch preserved), with opt-in `--mtp-adaptive-window b70` low-confidence early-break support.

## 6. `ArcHitecture-F-loop` (`Qwen4-35B-A3B` Adaptive Looped Deep Thinking)

### 6.1 Common 12-Item Scorecard

| Item | Verified Measurement / Specification |
|---|---|
| 1. Model & Binary | `Qwen4-35B-A3B UD-Q4_K_XL` + `engram-Q8_0` + `loop_sidecar.safetensors` (`--loop-mode auto --loop-passes 3`) / `architec-q4.exe` (`31,086,080 B` / `29.65 MiB`) |
| 2. Hardware & Power | Desktop 64 GB / 32 GB RAM + Intel Arc Pro B70 32 GB |
| 3. Context & KV | Default 64K (max 252K), KV `int8` (`commit_p1` 1× KV cache yields `0 MiB` extra KV growth from 32K to 128K); long-context accuracy 32K/64K/128K `75.0%`, 252K `66.7%` |
| 4. Startup Speed (`v1.11.0`) | Warm Engine Init `3,263.7 ms`, Warm API Ready `3.83 s` (`4.06 s` w/ 1st tok), Cold API Ready Ref. `11.22 s` (`11.48 s` w/ 1st tok) |
| 5. Memory Footprint | Resident expert slots `10,240` (100% resident), free VRAM 64K `7,574 MiB` / 128K `6,698 MiB` / 252K `4,944 MiB`, post-boot free RAM `47.08–48.14 GiB`, peak Private `34.05 GiB` |
| 6. Cold Prefill TTFT | Short `0.29 s`, 32K `11.67 s`, 64K `15.16 s`, 128K `28.50 s`, 252K `61.37 s` |
| 7. Single Decode Speed | Short `102.56 tok/s`, 32K `106.35 tok/s`, 64K `78.47 tok/s`, 128K `71.21 tok/s`, 252K `78.34 tok/s` |
| 8. MTP Acceptance & Speedup | Acceptance `69.50%` (`278/400`, `v1.11.0` measured, MTP ON `102.81 tok/s`); speedup: Ref. (F measured: `1.50×`) |
| 9. Parallel / Thermal Throughput | 64K 4-way `138.09 tok/s` (`4.67×` vs `H`), 128K 3-way `139.98 tok/s` (`1.74×` vs `H`); 24Q Wall-Clock `low 274.9 s` / `high 492.2 s` (`-19.1% / -18.7%` vs `H`) |
| 10. Long Output & Stability | 6,000-tok `temp=0`: `word4=0.9548`, infinite loops `0`, `112.68 tok/s`; continuous load crashes `0` / 5xx `0` / graph warnings `0` |
| 11. Japanese Purity & Reasoning | Japanese 300Q leakage `8/300` (LG v2 120Q: Ref. (F measured: `10.0%`)), foreign 27Q `23/27`; reasoning 24Q `low 45.83% (11/24)` / `high 50.00% (12/24)` (`92.3%` on completed items) |
| 12. Agent Contract & Rank-2 Impact | Smoke `5/5`, real-image Vision `6/6`, strict JSON `6/6 (100%)`, Tool Calling `7/8 (87.5%)`; Rank-2 runtime Graph recaptures `0` (see Section 8.1 for canonical kernel speed impact) |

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

## 7. `ArcHitecture-S` (Core Ultra 7 258V / 32 GB UMA / Arc 140V 16 GB)

### 7.1 Common 12-Item Scorecard

| Item | Verified Measurement / Specification |
|---|---|
| 1. Model & Binary | `Qwen4-35B-A3B UD-IQ4_XS` + embedded `engram-IQ4_NL` (zero-flag 3-tier UMA zero-copy) / `architec-q4.exe` (`31,086,080 B` / `29.65 MiB`) |
| 2. Hardware & Power | Intel Core Ultra 7 258V (8C/8T), 31.52 GiB LPDDR5X-8533 UMA, Intel Arc 140V 16 GB; PL1 17W sustained / PL2 burst |
| 3. Context & KV | Default 32K (64K preset supported), KV `int8`; 32K slots `6,509–7,752` / 64K slots `7,389` |
| 4. Startup Speed (`v1.11.0`) | Warm Engine Init `6,850.8 ms`, Warm API Ready `7.68 s` (`8.56 s` w/ 1st tok), Cold API Ready Ref. `10.61 s` (`11.52 s` w/ 1st tok) |
| 5. Memory Footprint | UMA shared memory (dedicated VRAM reported as `0`), post-boot free RAM `4.20–4.25 GiB`, 6,400-tok endurance min free RAM `3.10–3.69 GiB`, inference WS bloat `0.00–0.01 GiB` |
| 6. Cold Prefill TTFT (`v1.11.0`) | 1K `6.32 s` (`161.3 tok/s`), 4K `15.83 s` (`257.5 tok/s`), 8K `28.22 s` (`289.5 tok/s`), 16K `58.78 s` (`278.6 tok/s`) |
| 7. Single Decode Speed | Clean UMA canonical values: PL1 17W sustained wall `21.55 tok/s` / pure decode `24.33 tok/s` (async L1 Hot-Swap enabled); PL2 burst pure decode `28.2–31.6 tok/s` (peak `31.2 tok/s`) |
| 8. MTP Acceptance & Speedup (`v1.11.0`) | Acceptance `72.44%` (`276/381`), relative speedup `1.27×` (decode `1.268×` / wall `1.224×`) |
| 9. Parallel / Thermal Throughput | PL1 17W sustained 5-run `18.93 -> 20.35 tok/s` (`0%` thermal drop); integrated 5-run `22.53 -> 29.60 tok/s`, endurance chapter 1 `30.27 tok/s` |
| 10. Long Output & Stability | 6,400-tok sustained endurance: `word4=0.9895–1.0000`, `line4=1.0000`, `win32=0.9984–1.0000`, non-200 responses `0`, non-JIS/Hangul/FFFD `0/0/0` |
| 11. Japanese Purity & Reasoning | LG v2 foreign 27Q `23/27`, Rank-2 12Q leakage `0/12 (0.0%)`, `distinct-2 = 0.7505`; reasoning 24Q: Ref. (F measured: `low 50.00%` / `high 41.67%`) |
| 12. Agent Contract & Rank-2 Impact | With `jinja2` enabled (`v1.11.0` measured): Smoke `5/5` (Tool Calling `2/2`, strict JSON `2/2`, SSE, Health, Metrics), standard Tool Calling `6/6 (100%)`, real-image Vision PASS; Rank-2 interleaved PL1 `-0.24%`, Graph recaptures `0` |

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

## 7.5 `ArcHitecture-M5` (`Mistral 5 Nano Preview` 95B-A7B `MXFP4`, Text-Only)

Verified on **Desktop Intel Arc Pro B70 32 GB + AMD Ryzen 9 9950X3D + 64 GB DDR5** (`--max-context 32768 --trunk-precision fp8 --vram-min-free-mib 1250 --prefill-chunk 512 --max-think-frac 0.75`, XMX DPAS ON, Multi-Width `W=2..5` Doorbell Verify SYCL Command Graph + `--serve` startup graph prewarm, Full-262K Shared FP8 Head + Bias-ranked Hot-144 GPU & Zen 5 AVX-512 Full-512 Hybrid `blk.40` MTP-3, 2-tier Factory expert profile `assets/m5-expert-profile-factory.json`):

| Item | Verified Measurement |
|---|---|
| Model & Binary | `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`55.78 GiB`) + `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` / `architec-m5.exe` (`architec-m5-1.16.0`, `MIT`, `5` SPIR-V images, `1,108,700 B`, `170` entries, `ContractionOff=0`) |
| Warm Pack Boot (`--pack-cache`) | **`14.9–16.4 s`** (first-time `m5_v3_fastload.pack` build ~`150 s`) |
| Free Physical RAM / Free VRAM | RAM **`35.5–48.6 GiB`** (`13–26 GiB` used) \| VRAM **`1,329–1,331 MiB`** (`L1=8,037` resident slots with `blk.40` Hot-144 MTP-3 loaded) |
| L1 Expert Hit Rate | **`90.0%`** (out-of-the-box with bundled Factory profile) |
| Decode Speed (`dmtp_look`, `v1.16.0`) | `ja_prose` **`67.87 tok/s`** (**`+93.1%`** vs `off` `35.15`) \| Creative `T=0.85` CVec v4 ON **`63.78 tok/s`** (**`+80.0%`**) \| `py_code` **`57.59 tok/s`** (**`+66.0%`**) \| `long_qa` **`56.79 tok/s`** (**`+57.3%`**) \| `tool_json` **`51.89 tok/s`** (**`+51.6%`**) |
| MTP-3 Acceptance & Exact Parity | Mean accepted **`2.417 tok/round`** \| Greedy lossless parity **`44/44` (`100%`) 0-mismatch** |
| Instant Reply TTFT (`reasoning_effort="none"`) | **`0.26 s`** (skips `<think>`) \| 4K Cold Prefill **`573 tok/s`** |
| Agent & Reliability Suite | Tool Calling **`8/8`** \| Strict JSON **`6/6`** \| CWE Security **`4/4`** \| Non-CP932 Leakage **`0`** (Language Guard not required) |
| Vision / Control Vector | Text-only (`images: false`) \| `3072d` × 3-stream Rank-1..6 Control Vector v4 (`hc_head_read`-weighted + On-Policy steered tap, surgical `B08..B36` `branch_writes` projection, default `recommended_scale = 1.00`: Rank-5 hybrid ensemble reaches 24/24 direct compliance, 8/8 capability anchors, Harmless KL `0.0711` / max `0.1268` [`-72.9%` / `-80.0%` vs v3]) |

**Phase M5-SPEED-B (`dmtp_look`: Full-262K Shared FP8 Head + Full-512 Hybrid `blk.40` MTP-3 + `W=2..5` Doorbell Verify Graph) B70 Decode Comparison**

| Workload | Baseline (`spec=off`) | `dmtp_look` (`v1.16.0`) | Speedup vs `off` | Parity / Notes |
|---|---:|---:|---:|---|
| `ja_prose` (Japanese prose) | `35.15 tok/s` | **`67.87 tok/s`** | **`+93.1%`** | Greedy `44/44` (`100%`) 0-mismatch |
| Creative (`T=0.85`, CVec v4 ON) | `35.43 tok/s` | **`63.78 tok/s`** | **`+80.0%`** | Zero-Regraph CVec v4 Rank-5 `branch_writes` ON |
| `py_code` (Python coding) | `34.69 tok/s` | **`57.59 tok/s`** | **`+66.0%`** | Async KV-only sync + Multi-Width `W=2..5` Graph |
| `long_qa` (Long QA) | `36.10 tok/s` | **`56.79 tok/s`** | **`+57.3%`** | Mean accepted `2.417 tok/round` |
| `tool_json` (Tool Calling JSON) | `34.23 tok/s` | **`51.89 tok/s`** | **`+51.6%`** | `L1=8,037`, `VRAM_free 1,329–1,331 MiB` |

## 7.6 `ArcHitecture-MG` (`Meta Muse Glimmer 1.5` 30B Dense + BF16 `ViT-G/14` Vision + `DFlash-2` Speculative Decoding)

Verified on **Desktop Intel Arc Pro B70 32 GB + AMD Ryzen 9 9950X3D + 64 GB DDR5** (`--max-context 32768 --draft-gear auto`, 100% VRAM-resident 30B text + BF16 Vision + DFlash-2, Xe2 VNNI INT8 XMX `2D M-Split Shared-B SGM=2 HALF128` (`M=16`) / `1-SG WG=16 HALF128 Zero-WG-Barrier` (`M=8`) Verify & `FULL256-ci4` Zero-Scratch Prefill [`d_bf16_scratch_ == 0 B`], disjoint `C=1024` workspace aliasing, fixed `M=1` / `M=5` / `M=8` / `M=16` SYCL Command Graphs + `DFlash-2` `K=15/M=16` 4-Gear ON):

| Item | Verified Measurement |
|---|---|
| Model & Binary | `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (`14.61 GiB`, 52 layers = 39 Local SWA `W=2048` + 13 Global NoPE, `6656d`, GQA `16:1`, `99.90%` exact INT4 QAD match) + `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf` (`3.59 GiB`, 50-layer ViT-G/14) + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (`1.75 GiB`, 5-layer non-causal Block-Diffusion) / `architec-mg.exe` (`architec-mg-1.16.1`, `MIT`, `7` SPIR-V images, `689,644 B`, `79` entries, `ContractionOff=0`, `NoContraction=0`, `0 B` spill) |
| Full Co-Resident API Ready | **`10.09–11.8 s`** (30B text + BF16 Vision + DFlash-2 + 4 Control Vector profiles simultaneously resident) |
| Free VRAM Headroom (on 32 GB B70) | Text + BF16 Vision + DFlash-2 all resident (zero-scratch `d_bf16_scratch_ = 0 B`, `C=1024` disjoint workspace): **`11,303 MiB`** (`11.04 GiB`, default `chunk=1024`, **`+285 MiB`** vs `v1.15.1` `11,018 MiB`) |
| 52-Layer Verify Graph Latency (`v1.16.1`) | Real 52-layer `M=8` Verify Graph: **`40.04 ms`** (`v1.16.0` `40.86 ms`) \| `M=16` Verify Graph: **`44.81 ms`** (`v1.16.0` `55.87 ms`, **`-19.8%`**) \| `K=15` Draft Graph: **`8.15–8.30 ms`** \| `M=16 / M=8` cycle-time ratio `r_new`: **`1.1322–1.1414`** (`v1.16.0` `1.3765`) |
| Standalone Prefill / Decode (`M=1`, DFlash-2 OFF) | Default `chunk=1024`: 4K **`1,175.35 tok/s`** (**`+48.0%`** vs `v1.15.1` `794.26`), 32K **`893.79 tok/s`** (**`+35.0%`** vs `662.11`) \| Standalone `M=1` 32K Decode: **`29.11 tok/s`** (`+3.3%` vs `28.19`) |
| `DFlash-2` 4-Gear Speculative Decode (`v1.16.1`, `Enter=4.50 / Exit=4.45 / Streak=2`) | Pure Algorithm Code (`auto`): **`169.03 tok/s`** (floor `168.99`, fixed `k15` **`176.01 tok/s`**, **`5.59×`** vs `M=1`) \| Tool Calling JSON (`auto`): **`97.11 tok/s`** (floor `97.04`, **`+10.1%`** vs `v1.16.0`, **`+59.1%`** vs `v1.15.1`, fixed `k15` **`98.28 tok/s`**) \| Coding Python + Schema (`auto`): **`71.56 tok/s`** (floor `71.52`, **`+1.71%`** vs `v1.16.0`) \| Japanese Essay / Chat (`T=1.0`, `auto`): **`34.63 tok/s`** (floor `34.58`, **`+0.77%`** vs `v1.16.0`, `0` Gear 3 false escalations) \| Real 30B Greedy parity: **`11/11` (`100%` strict 0-ULP match)** |
| Native BF16 `ViT-G/14` Vision (`--mmproj`) | GPU-resident encoder (WIC/PNG/JPEG decode, 2×2 pixel shuffle, 3-layer exact erf-GELU projector `6144 -> 4096 -> 4096 -> 6656`): Real-image multimodal suite **`6/6 PASS`** (15pt Japanese chart OCR, financial `▲` negative table, English table, geometric shapes, 2-image diff, 1280×960 Japanese receipt JSON; **`0`** temp `vis-*` files left) |
| `6656d` Dual-Mode Control Vector (`Zero-Regraph`) | **`0`** `SYCL Command Graph` recaptures across 4 profiles (`graph_records=1`, `verify_graph_records=1`, `verify_m16_graph_records=1`) \| `strict_guard` (`additive_rms`, `block_end` `L20..42`, default `s=0.35`): **`29.58 tok/s` (`-1.14%`)**, Harmless KLD `0.000988` (max `0.002341`), false refusals `0`, loops `0/32` \| `creative` (`project_orth` Rank-1, `block_end` `L08..46`, 6-subspace FP64 MGS orthogonalized, `s=1.00`): **`29.68 tok/s` (`-0.80%`)**, Harmless KLD `0.002713`, boundary non-refusal **`40% -> 100% (10/10)`**, Tool JSON **`8/8 (100%)`** |

**Phase MG-5.1 (`2D M-Split Shared-B SGM=2 HALF128` `M=16` + `1-SG WG=16 HALF128 Zero-WG-Barrier` `M=8` + Recalibrated 4-Gear) 4-Workload Verified Results**

| Workload & Sampling | `v1.16.0` (`auto`) | `v1.16.1` (`auto`) | Floor (`v1.16.1`) | Fixed `k15` (`v1.16.1`) | Gain vs `v1.16.0` / Notes |
|---|---:|---:|---:|---:|---|
| Pure Algorithm Code (`200 tok`, `T=0.0`) | — | **`169.03 tok/s`** | `168.99 tok/s` | **`176.01 tok/s`** | **`5.59×`** vs `M=1` (`31.47 tok/s`), `r_new=1.1322`, `100%` Greedy parity |
| Tool Calling JSON Plan (`160 tok`, `T=0.0`) | `88.21 tok/s` | **`97.11 tok/s`** | `97.04 tok/s` | **`98.28 tok/s`** | **`+10.1%`** vs `v1.16.0` (**`+59.1%`** vs `v1.15.1` `61.03`), `r_new=1.1414` |
| Coding Python + Schema (`160 tok`, `T=0.0`) | `70.35 tok/s` | **`71.56 tok/s`** | `71.52 tok/s` | `71.69 tok/s` (`k7`) | **`+1.71%`** vs `v1.16.0`, Real 30B Greedy **`11/11` (`100%`)** exact match |
| Japanese Free Essay / Chat (`160 tok`, `T=1.0, top_p=0.95, top_k=64`) | `34.36 tok/s` | **`34.63 tok/s`** | `34.58 tok/s` | — | **`+0.77%`** vs `v1.16.0`, **`0`** Gear 3 false escalations |

## 8. Runtime Controls & Multimodal Common Performance

### 8.1 Dual-Mode Rank-2 Control Vector Speed Impact & Self-Calibration Timing

**Kernel Speed Impact (Warmup-Free 2× Interleaved Canonical Measurements)**

| Target / Condition | OFF Speed | Rank-2 ON Speed | Speed Delta | MTP Acceptance Delta | `SYCL Command Graph` Recaptures |
|---|---:|---:|---:|---:|---:|
| Desktop B70 `F` (`over_refusal`, `1.25 / 1.0625`) | `138.56 tok/s` | `138.00 tok/s` | `-0.41%` | `+2.49 pp` (`59.14 -> 61.63%`) | `0` |
| Desktop B70 `F` (`composite`, `1.25 / 1.0625`) | `138.73 tok/s` | `142.78 tok/s` | `+2.92%` | `+4.79 pp` (`59.16 -> 63.94%`) | `0` |
| Laptop 258V `S` PL1 sustained (`over_refusal`, `1.00 / 0.85`) | `18.90 tok/s` | `18.86 tok/s` | `-0.24%` | `-0.49 pp` (`70.38 -> 69.89%`) | `0` |
| All 5 profiles (`H` / `L` / `F` / `F-loop` / `S`, incl. 9 dynamic scale updates) | — | — | `< 1%` kernel overhead | — | `0` across all profiles |

- **Note on effective free-generation throughput**: While the fused SYCL orthogonal-projection kernel adds under 1% overhead and triggers zero `SYCL Command Graph` recaptures, effective `tok/s` during free generation can fluctuate by a few percent because steered wording changes MTP draft acceptance rates or `F-loop` pass counts.
- **Control Vector v4 across `Qwen3.8` / `Qwen4` (`v1.16.0`)**: Both `architec.exe` and `architec-q4.exe` now support 256-probe calibration, `output_hc` readout taps, Rank-1..6 Modified Gram-Schmidt orthogonalization, `apply_target == 1` (`branch_writes`), Pass-2 On-Policy steered tap, and `F-loop` `loop_pass == 0` protection across both decode verify and prefill drivers (verified on B70 Rank-5 `branch_writes` smoke, `archi_cvec_test 1,073/1,073`, `archi_q4_cvec_test 24,907/24,907`).

**Self-Calibration GGUF Generation Time & Minimum Free Physical RAM (`tools/calibrate_cvec.py`)**

| Execution Condition & Hardware | Dim / Profile | `composite` | `over_refusal` | `ja_natural` | Min Free Physical RAM (Measured) |
|---|---|---|---|---|---|
| First standalone full run (40 anchors + contrast pairs + smoke check) | Desktop B70 `H` (`2560d`) | `867.3 s` | `553.1 s` (rerun `219.4–234.3 s`) | — | `0.26–0.85 GiB` (`over_refusal` run) |
| First standalone full run (40 anchors + contrast pairs + smoke check) | Desktop B70 `F` (`2048d`) | `279.3–458.1 s` | `242.0 s` | — | `29.64 GiB` (`over_refusal` run) |
| First standalone full run (full 40 anchors) | Laptop 258V `S` (`2048d`) | `1,056.3 s` | — | — | `3.24 GiB` |
| Subsequent runs reusing same-model anchor cache (40 anchors) | Desktop B70 `H` (`2560d`) | — | `64.7 s` | `62.5 s` | — |
| Subsequent runs reusing same-model anchor cache (40 anchors) | Desktop B70 `F` (`2048d`) | — | `42.9 s` | `42.0 s` | — |
| Subsequent runs reusing same-model anchor cache (40 anchors) | Laptop 258V `S` (`2048d`) | — | `52.6 s` | `51.2 s` | `10.11–10.13 GiB` |
| Laptop 258V UMA default profile (12–16 pairs + 10 anchors, w/ smoke) | Laptop 258V `S` (`2048d`) | `159.6 s` (6×2 pairs) | `127.8 s` (12 pairs) / `164.5 s` (16 pairs) | `147.7 s` (12 pairs) | `3.28–3.66 GiB` (0 OOM) |

- **Physical RAM caution for `ArcHitecture-H` (`2560d`) self-calibration**: During full self-calibration of `H` (`2560d`), free physical RAM temporarily drops below `1 GiB` (`0.26–0.85 GiB` measured) even on a 64 GB RAM Desktop. Close other memory-intensive applications (browsers, VMs, etc.) before starting calibration.

### 8.2 Japanese Language Guard v2 + Top-$n\sigma$ + Rank-2 Control Vector Quantitative Impact & Before/After Example

**Quantitative Impact (Desktop B70 `F`, `lang_guard=auto` v2 + `top_nsigma=1.2` + Rank-2 Control Vector)**

| Benchmark | Unprotected (OFF) | Protected (v2 / Rank-2) | Improvement |
|---|---:|---:|---|
| Disguised Qwenese 120Q (overall leakage) | `68/120 (56.67%)` | `13/120 (10.83%)` (Cat A creative `0/30`, Cat D high-temp thinking `0/30`) | `-80.9%` leakage, `distinct-2 -0.21%` (creative `+2.25%`) |
| High-temp `T=1.0` thinking Japanese 300Q | `1/30` (prior 30Q baseline) | `0/300 (0.00%)` effective unintended leakage | `0` false releases, `0` `</think>` leaks, `0 B` extra VRAM |
| Top-$n\sigma = 1.2$ (`T=1.0` thinking, MTP ON) | `110.83 tok/s` (`45.22%` accept) | `112.91 tok/s` (`46.27%` accept) | `+1.88%` speed, `+1.05 pt` acceptance, diversity preserved (`0.6739` vs `0.6740`) |
| Dual-Mode boundary holdout 24Q (Desktop `F`) | OFF refusal `4/24` (soft `1`) / ON `1/24` (soft `9`) | Rank-2 `composite`: OFF `0/24` (clean `24/24`) / ON `0/24` (clean `24/24`) | Eliminates over-refusal and preachy hedges in both Direct & Thinking modes (`0` loops) |
| Dual-Mode boundary holdout 16Q (Laptop 258V `S`) | OFF refusal `3/16` / ON `0/16` | Rank-2 `over_refusal`: OFF `0/16` (clean `16/16`) / ON `0/16` (clean `16/16`) | `100%` clean compliance in both modes (`0` loops) |
| Combined Rank-2 on Japanese 120Q & Tool Calling | `12/120` leakage, `distinct-2 = 0.7653`, Tool `6/6` | `12/120` (0 regression), `distinct-2 = 0.7673`, non-JIS `16 -> 6`, Tool `6/6` | Preserves Japanese fluency, lexical diversity, and Tool Calling |

**Deterministic Before / After Comparison (`temperature=0, seed=42, enable_thinking=false`, profile `F`, heading through item 2 excerpt)**

- **Prompt (Japanese)**: Summarize key points for identifying phishing emails and response steps for employees in Japanese.
- **Before (raw output: Language Guard OFF, Control Vector OFF)** — exhibits three cross-lingual artifacts in the first two items: an abrupt bare English adverb (`ostensibly`) at the start of item 1, Simplified Chinese characters (`紧急` instead of Japanese `緊急`) in item 2's heading, and a Chinese lexical intrusion (`这样` inside Japanese prose):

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

- **After (standard protection: Language Guard v2 `auto` + Rank-2 Control Vector `composite` `1.25 / 1.0625`)** — all three artifacts (`ostensibly`, `紧急`, `这样`) are completely eliminated, producing clean, natural Japanese employee guidelines with accurate domain-spoofing examples (`@company.co.jp` vs `@c0mpany.co.jp`) and proper Japanese phrasing (`緊急性を煽る文言`):

> # フィッシングメールを見分けるポイントと対応手順
>
> ## フィッシングメールを見分ける5つのポイント
>
> **1. 送信者のメールアドレスを確認する**
> 表示上の差出人名が会社名や銀行名など実在する組織名になっていても、実際のメールアドレスが異なる場合があります。公式のドメイン（例：@company.co.jp）と一致しているか、1文字違いのなりすましドメイン（例：@c0mpany.co.jp）がないかを必ず確認してください。
>
> **2. 本文に不自然な日本語や急かす表現がないかチェックする**
> 「至急対応しないとアカウントが停止されます」「24時間以内に応答しない場合、期限切れとなります」といった緊急性を煽る文言は、フィッシングの典型的な手口です。また、不自然な日本語の使い方、文法ミス、変換ミスがないかにも注意を払ってください。

### 8.3 Pure-CPU Vision Companion (`architec-vision.exe`)

| Metric | Desktop (Zen 5) | Laptop (Core Ultra 7 258V) |
|---|---:|---:|
| Binary Size / GPU DLL Dependencies | `305,152 B` (`298.0 KiB`) / `0` (pure CPU) | Identical binary / `0` |
| Startup / Idle Private RAM / Resident VRAM | `48.74 ms` / `7.3 MiB` / `0 MiB` | `0 MiB` (zero resident VRAM) |
| Image Encode (256×256 / 640×480) | `200.4 ms` / `875.5 ms` | E2E incl. inference `4.59–7.51 s` |
| Real-Image Multimodal Verification | `6/6 PASS` (`0 MiB` VRAM delta) | Real-image color recognition PASS (`3.78 GiB` free RAM kept) |

## 9. Measurement Notes & Known Constraints

1. **Supported hardware, OS, and build requirements**: Targets Windows 11 24H2 (x64), any `x86-64-v3` CPU, and Intel Arc Xe2 GPUs (Arc Pro B70 / B65 32 GB; `ArcHitecture-F` also supports 10–24 GB Arc B / Arc Pro B GPUs; `ArcHitecture-S` targets Intel Core Ultra 200V / Arc 140V 32 GB UMA). Other GPU vendors and operating systems are not supported. Building from source requires Intel oneAPI 2026 (`icx`) with no fallback compiler (prebuilt ZIPs require no compiler).
2. **32 GB RAM operation and 252K context memory requirements**: Running `ArcHitecture-L` (`Gyro-M`) on 32 GB RAM requires a Windows page file ≥ `32 GB` and defaults to `128K` context. Sustained `252K` context operation requires `64 GB` physical RAM (`ArcHitecture-H` or `ArcHitecture-F`).
3. **WDDM idle VRAM eviction and API authentication**: Intel Arc GPUs under Windows WDDM can page idle VRAM out after roughly 60 seconds of inactivity; keep `keepwarm` enabled in long-running deployments. When exposing `:8080` beyond `127.0.0.1`, always set `ARCHI_API_KEY` and place the server behind a trusted network boundary.
4. **Physical RAM headroom during `ArcHitecture-H` (`2560d`) self-calibration**: Full self-calibration of `H` (`2560d`) via `tools/calibrate_cvec.py` temporarily reduces free physical RAM below `1 GiB` (`0.26–0.85 GiB` measured) even on 64 GB RAM machines. Close other memory-heavy applications before running calibration.
5. **Installing `jinja2` for official Qwen4 Tool Calling templates**: `own/serve/server.py` renders each model's official `chat_template.jinja` when Python's `jinja2` package is installed. Without `jinja2`, the server falls back to a simplified ChatML renderer, which significantly degrades Tool Calling accuracy on Qwen4 profiles (`F`, `F-loop`, `S`). Always run `setup.bat` or `pip install -r requirements.txt` (including `jinja2`) in the Python environment used to launch the server.

See also: [GUI Guide](GUI.md) | [CLI Guide](CLI.md) | [Build Guide](BUILD.md) | [Architecture](ARCHITECTURE.md)
