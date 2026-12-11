<!-- Origin: own (ArcHitecture) -->
<!-- SPDX-License-Identifier: MIT -->
# ArcHitecture-core — Verified Benchmarks

**English** | [日本語](BENCHMARKS.ja.md)

All numbers in this document are primary measurements on real hardware using interleaved **AB/BA runs** and **floor-mean comparison** (controlling for Intel Arc WDDM startup jitter) with zero post-hoc threshold changes.

---

## 1. Reference Platform & Methodology

- **Host**: Windows 11 24H2, AMD Zen 5 (16C/32T), 64 GB DDR5-5600 RAM (61.6 GiB usable), Intel Arc Pro B70 32 GB (Xe2 BMG-G31), Intel oneAPI 2026 (`icx`) + Ninja.
- **Portable Single Binary (`generic-x86_64-v3`)**: all release benchmarks run the default `ArcHitecture-H` generic build (0 AVX-512 instructions in generic `.obj` units; runtime CPUID selects Zen 5 AVX-512 on Desktop and AVX-VNNI / AVX2 on non-AVX-512 hosts).
- **Low-RAM & Low-VRAM Scaling**: 32 GB RAM tests use controlled host memory ballooning; 10–24 GB VRAM tests use `--vram-budget-mib` hard ceilings simulating Intel Arc B570 (10 GB) through Arc Pro B60 (24 GB).

---

## 2. Executive Comparison: 7-Axis Symmetric Evaluation (`H` vs `F` vs `F-loop`, v1.5.0)

In `v1.5.0`, we ran a fully symmetric 7-axis benchmark across three production candidates on the same Desktop (MTP ON, identical prompts/seeds/sampling):

1. **`H`** (`architec.exe`, `Qwen3.8-Flash-Next UD-IQ4_XS` + embedded 51B Engram `IQ4_NL`, 252K context)
2. **`F`** (`architec-q4.exe`, `Qwen4-35B-A3B UD-Q4_K_XL` + `engram-Q8_0`, `--ple-io direct`, `--loop-mode off`)
3. **`F-loop`** (`architec-q4.exe`, identical to `F` + `loop_sidecar.safetensors` `--loop-mode auto --loop-passes 3`, `commit_p1` 1x KV cache)

### 2.1 Normalized 7-Axis Scores (0–100, Pre-Fixed Weights)

| Axis | Weight | `H` (Default) | `F` (Fast / Parallel) | `F-loop` (Deep Thinking) | Leader |
|---|---:|---:|---:|---:|---|
| 1. Speed, Wall-Clock & Parallel Throughput | 20% | `45.02` | **`100.00`** | `74.11` | **`F`** |
| 2. Reasoning, Code & Math (24Q × `low`/`high`) | 25% | **`52.08`** | `45.84` | `47.91` | **`H`** (`F-loop` #1 on `high`) |
| 3. Japanese Purity & Multilingual Stability | 15% | **`83.56`** | `68.09` | `58.09` | **`H`** |
| 4. Long-Context Endurance (32K–252K) | 15% | `72.92` | **`77.92`** | `72.92` | **`F`** |
| 5. Agent Contract (Tool / JSON / Vision / Smoke) | 10% | **`100.00`** | `96.88` | `96.88` | **`H`** |
| 6. Long-Output Stability (6,000 tok `temp=0`) | 5% | `96.97` | **`97.94`** | `97.34` | **`F`** (all 3 PASS) |
| 7. Memory Headroom & Zero-Crash Stability | 10% | `70.90` | **`93.03`** | `92.98` | **`F`** (`F-loop` near tie) |
| **Weighted Balance Score** | **100%** | `67.43` | **`77.25`** | `70.30` | **`F`** (quality gates: **`H`** only) |

**Production Verdict (`KEEP_H_DEFAULT_FLOOP_OPTIONAL`)**: keep **`H`** as the default production model (leading all three quality pillars: `0/330` Japanese contamination, `100%` agent/tool contract, `58.33%` best reasoning), while shipping **`F`** (fastest & 7.07× parallel) and **`F-loop`** (#1 `high`-effort reasoning) as first-class optional profiles.

### 2.2 Speed, Long Context, Parallelism & Wall-Clock

| Metric | `H` (252K) | `F` (`--loop-mode off`) | `F-loop` (`Auto` Gear) | `F` vs `H` | `F-loop` vs `H` |
|---|---:|---:|---:|---:|---:|
| Short decode floor (`tok/s`) | `43.62` | **`141.34`** | `102.56` | `+224.0%` | `+135.1%` |
| 32K decode floor (`tok/s`) | `66.78` | **`144.22`** | `106.35` | `+116.0%` | `+59.3%` |
| 64K decode floor (`tok/s`) | `43.27` | **`148.00`** | `78.47` | `+242.0%` | `+81.3%` |
| 128K decode floor (`tok/s`) | `33.59` | **`103.80`** | `71.21` | `+209.0%` | `+112.0%` |
| 252K decode (`tok/s`) | `36.62` | **`106.79`** | `78.34` | `+191.6%` | `+113.9%` |
| Cold Prefill TTFT (32K / 64K / 128K / 252K, `s`) | `67.48 / 20.82 / 35.19 / 73.63` | **`11.59 / 15.22 / 28.48 / 62.12`** | **`11.67 / 15.16 / 28.50 / 61.37`** | Faster at all lengths | Faster at all lengths |
| `StartupChrono` floor (`ms`) | `6,525.5` | **`5,012.8`** | `5,030.8` | `-23.2%` | `-22.9%` |
| **64K 4-way parallel** (`agg tok/s`) | `29.58` (1-slot serial) | **`209.20`** (4 slots) | **`138.09`** (4 slots) | **`7.07×`** | **`4.67×`** |
| **128K 3-way parallel** (`agg tok/s`) | `80.42` (1-slot serial) | **`211.22`** (3 slots) | **`139.98`** (3 slots) | **`2.63×`** | **`1.74×`** |
| 24Q task completion Wall-Clock (`low` / `high`, `s`) | `340.0 / 605.1` | **`174.9 / 327.1`** | `274.9 / 492.2` | **`-48.5% / -45.9%`** | `-19.1% / -18.7%` |
| Free VRAM @ 128K / 252K (`MiB`) | `1,101` (252K) | **`6,701 / 4,947`** | **`6,698 / 4,944`** (`1×` KV) | +3.8 GiB headroom | +3.8 GiB headroom |

### 2.3 Reasoning, Code & Math (Fixed 24 Questions)

| Model | Effort | Overall Accuracy | Algorithms (6) | Bugfix/C++ (6) | Logic (6) | Comp. Math (6) | Accuracy on Completed Items |
|---|---|---:|---:|---:|---:|---:|---:|
| **`H`** | **`low`** | **`14/24 (58.33%)`** | `5/6` | `3/6` | `4/6` | `2/6` | `14/24 (58.3%)` |
| `H` | `high` | `11/24 (45.83%)` | `4/6` | `2/6` | `4/6` | `1/6` | `11/12 (91.7%)` |
| `F` | `low` | `12/24 (50.00%)` | `5/6` | `2/6` | `4/6` | `1/6` | `12/16 (75.0%)` |
| `F` | `high` | `10/24 (41.67%)` | `4/6` | `1/6` | `4/6` | `1/6` | `10/15 (66.7%)` |
| `F-loop` | `low` | `11/24 (45.83%)` | `4/6` | `2/6` | `4/6` | `1/6` | `11/14 (78.6%)` |
| **`F-loop`** | **`high`** | **`12/24 (50.00%)`** | **`5/6`** | `1/6` | `4/6` | **`2/6`** | **`12/13 (92.3%)`** |

On `high`-effort reasoning, `F-loop` (`mean_passes=2.0255`, `p1=35.5% / p2=26.4% / p3=38.1%`) outperforms `F` by **`+8.33 pt`** overall and **`+25.6 pt`** on completed items.

### 2.4 Japanese Purity, Multilingual & Agent Contract

| Metric (`lang_guard=auto`) | `H` | `F` | `F-loop` |
|---|---:|---:|---:|
| Japanese 300Q effective leakage | **`0/300 (0.00%)`** | `5/300 (1.67%)` *(pure foreign: `0.67%`)* | `8/300 (2.67%)` *(pure foreign: `1.33%`)* |
| High-temp thinking `T=1.0` 30Q leakage | **`0/30 (0.00%)`** | `1/30 (3.33%)` | `1/30 (3.33%)` |
| `</think>` leakage (all 330Q) | **`0/330`** | **`0/330`** | **`0/330`** |
| Foreign 27Q normal response | `19/27 (70.37%)` | **`23/27 (85.19%)`** | **`23/27 (85.19%)`** |
| Japanese long-tail knowledge 10Q | `4/10` | **`6/10`** | `5/10` |
| Agent: `smoke 5/5` / Vision `6/6` / JSON `6/6` | **All PASS** | **All PASS** | **All PASS** |
| Agent: Tool Calling (8Q) | **`8/8 (100%)`** | `7/8 (87.5%)` | `7/8 (87.5%)` |
| 6,000-tok long output (`word4` / loops) | `0.9475 / 0` | **`0.9633 / 0`** (`176.5 tok/s`) | `0.9548 / 0` (`112.7 tok/s`) |
| Continuous load crashes / 5xx / graph warnings | **`0 / 0 / 0`** | **`0 / 0 / 0`** | **`0 / 0 / 0`** |

---

## 3. Mainline `ArcHitecture-H` (`Qwen3.8-Flash-Next`, 64 GB RAM + B70 32 GB)

| Metric (`spec=4`, `kv=int8`) | `UD-IQ4_XS` (32K / 252K) | `IQ3_S` (32K / 252K) |
|---|---|---|
| Cold Prefill | `13.77 s` / `86.48 s` | `12.85 s` / `83.19 s` |
| Decode (AB/BA floor) | **`81.8 tok/s`** / **`76.8 tok/s`** | **`82.3 tok/s`** / `77–80 tok/s` |
| Own-kernel GPU share (`R_all`) | `97.0%` / `98.3%` | `97.0%` / `98.4%` |
| Resident expert slots / VRAM free | `9,330` / ~`1,101 MiB` | `11,513` / ~`1,030 MiB` |
| 32K/252K teacher-forced parity (`v1.3.0`..`v1.5.0`) | **0-ULP exact match** | **0-ULP exact match** |

**Pure-CPU Vision (`architec-vision.exe`)**: startup `48.74 ms`, idle Private RAM `7.3 MiB`, 0 resident VRAM, encode `200.4 ms` (256×256) / `875.5 ms` (640×480), real-image multimodal **6/6 PASS**.

---

## 4. `ArcHitecture-L` (`Gyro-M` 128K on 32 GB RAM + VRAM Scaling)

| Virtual VRAM / RAM (`Gyro-M TQ2_0`, 128K) | Expert Slots | Used VRAM | 83K / 123K Decode Floor | Recommendation |
|---|---:|---:|---:|---|
| **32 GB B70 / 32 GB RAM** (`pin0-c512`) | `18,966` | ~`30.8 GiB` (`980 MiB` free) | **`74.01 tok/s`** (90.5% of 64 GB) | Official `ArcHitecture-L` default (`smoke 5/5`) |
| 24 GB (B60 sim) / 32 GB RAM | `12,500` | `23.41 GiB` | **`68.36 tok/s`** | Practical |
| 16 GB (B50 sim) / 32 GB RAM | `5,900` | `15.39 GiB` | **`64.45 tok/s`** | Recommended VRAM floor for `Gyro-M` |
| 12 GB (B580 sim) / 32 GB RAM | `2,600` | `11.37 GiB` | `54.22 tok/s` | Conditional (64K recommended) |
| 10 GB (B570 sim) / 32 GB RAM | `1,000` | `9.43 GiB` | `43.58 tok/s` | Use **`ArcHitecture-F`** (`Qwen4-35B-A3B`) |

---

## 5. `ArcHitecture-F` & `F-loop` Detailed Scaling (`Qwen4-35B-A3B`)

### 5.1 Embedded `blk.40 Q5_K` MTP Speedup (B70 32 GB, 64K, AB/BA 4-Boot)

| Genre | MTP OFF | MTP ON (`--spec 5 --mtp auto`) | Speedup | Acceptance |
|---|---:|---:|---:|---:|
| **Overall (24 runs)** | `93.53 tok/s` | **`140.57 tok/s`** | **`+50.29%`** | `58.50%` |
| Code | `93.04 tok/s` | **`166.09 tok/s`** | **`+78.52%`** | `74.33%` |
| Long context (8K) | `98.46 tok/s` | **`181.82 tok/s`** | **`+84.65%`** | `74.31%` |
| English | `92.63 tok/s` | `127.47 tok/s` | `+37.61%` | `52.62%` |
| Japanese | `92.10 tok/s` | `110.62 tok/s` | `+20.11%` | `46.23%` |

MTP overhead is only **`+682 MiB` VRAM** (`7,737 MiB` free on B70, all `10,240` experts resident) and is 0-ULP identical when OFF.

### 5.2 Low-VRAM Scaling (32 GB RAM + `--vram-budget-mib`, 64K)

| Simulated GPU | Mode | VRAM Used | Expert Slots | Decode Floor | Status |
|---|---|---:|---:|---:|---|
| **10 GB (Arc B570 sim)** | MTP OFF | `9.25 GiB` | `2,652` | **`92.31 tok/s`** | PASS (`smoke 5/5`, 0 OOM) |
| **10 GB (Arc B570 sim)** | MTP ON (`--batch auto` → 1 slot) | **`8.46 GiB`** | `2,457` | **`100.51 tok/s`** | PASS (`smoke 5/5`, 0 OOM) |
| **12 GB (Arc B580 sim)** | MTP OFF | `11.25 GiB` | `4,677` | **`90.35–92.24 tok/s`** | PASS (`smoke 5/5`, 0 OOM) |
| **5 GB (extreme floor)** | Auto MTP OFF fallback | `4.05 GiB` | `451` | Safe fallback | PASS (0 OOM) |

### 5.3 Step 5b-Opt Adaptive Looped Kernel Optimization (4-Arm AB/BA, B70 32 GB)

- Vectorized `uint32` BF16 coalesced `lowrank_delta` + single-pass fused `rms_blend` epilogues:
  - **`Auto` Gear solo**: **`+4.81%`** (`102.22 tok/s`, floor `+3.46%`)
  - **`Fixed T=3` solo**: **`+3.81%`**
  - **`Batch4` R2**: **`+3.43%`** (`138.59 tok/s`)
  - `T=1` parity: **0-ULP exact match**; `ContractionOff 13/275` (`+0`); 32K→128K `commit_p1` extra KV growth: **`0 MiB`**.

---

## 6. `ArcHitecture-Small` (Core Ultra 7 258V / 32 GB UMA / Arc 140V 16 GB, v1.6.0)

Measured directly on **Intel Core Ultra 7 258V** (8C/8T Lunar Lake, AVX2+AVX-VNNI, 31.52 GiB LPDDR5X-8533 UMA, Intel Arc 140V 16 GB iGPU, Driver `32.0.101.9150`, Windows 11 24H2) with **`Qwen4-35B-A3B UD-IQ4_XS` + embedded `engram-IQ4_NL`** (`--max-context 32768`, zero-flag 3-tier UMA policy):

### 6.1 PL2 Burst vs PL1 17W Sustained Throughput & Memory Stability

| Regime / Mode | Boot | `avail_phys` | WS Bloat | Measured Speed | Notes |
|---|---:|---:|---:|---|---|
| **PL2 burst (`A1_full`, cold start)** | `7.4–10.2 s` | `3.78–3.87 GiB` | `0.00 GiB` | **Peak `31.2 tok/s`** pure decode (**`30.64 tok/s`** wall) | Zero-flag 3-tier UMA (`7,599` L1 `usm_host` slots + `2 GiB` non-WDDM L2) |
| **PL2 5-run consecutive (E2E run 1)** | `8.67 s` | `3.08–3.12 GiB` | `0.00 GiB` | **Pure decode `28.2–31.6 tok/s`** (`26.07–28.71` wall) | Effective L1 hit rate **99.3%**; `draft_vocab 32K` + Vision resident |
| **PL1 17W sustained 5-run (E2E run 2)** | `8.17 s` | `3.33–3.38 GiB` | `0.00 GiB` | **Wall `18.93 -> 20.35 tok/s`** (0% thermal drop) | Followed immediately by 6,400-token run (`word4=98.95%`, `line4=100.00%`, `win32=99.84%`, `min_avail=3.17 GiB`) |
| **MTP OFF: UMA ON vs `ARCHI_UMA_DISABLE=1`** | `8.64 s` vs `10.75 s` | **`4.06–4.17 GiB`** vs `4.21->1.32 GiB` | `0.00 GiB` | **`16.43` vs `12.48 tok/s` (`+31.7%`)** | Proves 3-tier Direct I/O + L2 gain independent of MTP |
| **64K context (`UD-IQ4_XS` + `IQ4_NL`)** | `8.14 s` | `3.87–3.94 GiB` | `0.00 GiB` | `17.37–19.47 tok/s` (r2 PL1) | Flat `19.13 GiB` WS |
| **`UD-Q4_K_XL` (19.9 GiB, 16K ctx)** | `9.20 s` | `3.68–3.78 GiB` | `0.00 GiB` | `16.21–19.41 tok/s` (r2 PL1) | Fully stable (vs OS memory exhaustion before v1.6.0) |

### 6.2 Frequency-Calibrated `draft_vocab` on 258V (PL1 17W Sustained, ABBA)

| Vocab Subset | Draft Head Size | `code_py r2` (wall) | `ja_exp r2` (wall / accept) | `algo_cpp r2` (wall) | r2 Mean (wall) |
|---|---:|---:|---:|---:|---:|
| Full `248,320` (`A2_full`) | `397.9 MiB` (`1.00×`) | `21.17 tok/s` | `17.24 tok/s` (`61.5%`) | `18.07 tok/s` | `18.83 tok/s` |
| **`32,768` (`B1_32k`, recommended UMA)** | **`52.5 MiB` (`7.58×`)** | **`22.26 tok/s` (`+5.1%`)** | **`18.61 tok/s` (`+7.9%`, `64.6%`)** | **`18.94 tok/s` (`+4.8%`)** | **`19.94 tok/s` (`+5.9%`)** |
| `16,384` (`C1_16k`) | `26.2 MiB` (`15.16×`) | `19.22 tok/s` | **`22.22 tok/s` (`+28.9%`, `73.7%`)** | `18.01 tok/s` | `19.82 tok/s` (`+5.3%`) |

- **258V Full E2E (`ALL_PASS`)**: API contract (`/health`, `/v1/models`, `/metrics`), Japanese purity (`--lang-guard auto --top-nsigma 1.2`, `0` non-JIS/Hangul/`U+FFFD`), strict `json_schema`, real-image Vision (`architec-vision.exe`, `7.51 s`), 5-run thermal stability, and 6,400-token anti-collapse (`word4=98.95%`, `line4=100.00%`, `win32=99.84%`, `min_avail=3.17 GiB`).
- **Desktop Arc Pro B70 Non-Regression**: dGPU UMA inactive (`0`), MTP OFF **3/3 0-ULP exact match** (`prod == new == --draft-vocab off`), Solo `127.73 -> 125.54 tok/s` (`VRAM free +1 MiB`), Batch4 R2 `208.45 -> 207.60 tok/s` (`-0.41%`, `zero_doorbell=True`), and byte-identical SPIR-V on both `architec.exe` and `architec-q4.exe`.

See also: [GUI Guide](GUI.md) | [CLI Guide](CLI.md) | [Build Guide](BUILD.md)
