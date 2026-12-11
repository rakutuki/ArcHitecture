<!-- Origin: own (ArcHitecture) -->
# Usage and Benchmarks

> **Dedicated Guides (English / 日本語)**: [GUI Guide](GUI.md) ([日本語](GUI.ja.md)) · [CLI Guide](CLI.md) ([日本語](CLI.ja.md)) · [Build Guide](BUILD.md) ([日本語](BUILD.ja.md)) · [Benchmarks](BENCHMARKS.md) ([日本語](BENCHMARKS.ja.md))

## Target models

ArcHitecture-core `v1.5.0` supports four verified model packs across two engines (`architec.exe` for Qwen3.8-Flash-Next and `architec-q4.exe` for Qwen4-35B-A3B, including optional Adaptive Looped `F-loop` via `--loop-adapter`):

| Pack (`--model`) | Engine | Recommended RAM / VRAM / Context | Source / Structure | Notes |
|---|---|---|---|---|
| **`UD-IQ4_XS`** (`ud-iq4-xs`) | `architec.exe` | 64 GB / 32 GB / 252K | `unsloth/Qwen3.8-Flash-Next-GGUF` (4 shards ~87.2 GiB + embedded 51B Engram `IQ4_NL`) | Highest-quality Qwen3.8 (-21% to -37% PPL vs `IQ3_S`), `9,330` VRAM slots |
| **`IQ3_S`** (`iq3-s`, CLI default) | `architec.exe` | 64 GB / 32 GB / 252K | `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` (2 shards ~77.9 GiB) | Fast & compact Qwen3.8, `11,513-11,520` VRAM slots |
| **`Gyro-M`** (`gyro-m`, `ArcHitecture-L`) | `architec.exe` | **32 GB** / 32 GB / **128K** | `agentionai/Qwen3.8-Flash-Next-Gyro-GGUF` (1 GGUF `TQ2_T` + Hadamard + 51B Engram `Q8_0`, 85.6 GiB) | Requires Windows page file >= 32 GB, `18,966` VRAM slots |
| **`Qwen4-35B-A3B`** (`qwen4-35b-a3b`, `ArcHitecture-F`) | `architec-q4.exe` | **32 GB / 10–32 GB** / **64K** | `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_XL` shard 1 `23.02 GiB` + standalone `engram-Q8_0` `20.27 GiB`, `--ple-io direct`) | Runs on 10 GB VRAM (B570 simulated) up to B70 32 GB with MTP (+50.3%) & `--batch auto` 4-slot parallelism (2.33x) |

Vision uses `mmproj-Qwen3.8-Flash-Next-BF16.gguf` (shared by the 3 Qwen3.8 models) or `mmproj-BF16.gguf` (`mmproj-Qwen4-35B-A3B-Q8_0.gguf`, per-model folder for Qwen4), automatically converted to `Q8_0` for CPU Vision (`architec-vision.exe`).

## Get the model

```bat
download_model.bat                          :: interactive catalog (Enter = auto)
download_model.bat --model qwen4-35b-a3b    :: ArcHitecture-F (UD-Q4_K_XL + engram-Q8_0 + mmproj)
download_model.bat --model gyro-m           :: ArcHitecture-L (32 GB RAM)
python tools\prepare_model.py --list-models
```

`tools\prepare_model.py --model {auto,ud-iq4-xs,iq3-s,gyro-m,qwen4-35b-a3b}` downloads the required shards (resumable), builds the pack with `tools\build_pack.py`, converts `mmproj` to `Q8_0`, writes the initial expert profile, and generates `config\architec.json` (pass `--write-config-only --model <id>` to switch configs without re-downloading, or `--vram-budget-mib N` to cap Q4 VRAM usage).

## Start the server (GUI launcher or `.bat`)

### Option A: Pure Win32 GUI Launcher (`architec-launcher.exe`)

Run `bin\architec-launcher.exe` (or `build\architec-launcher.exe`). It provides:
- environment, RAM/commit-limit, and 4-model onboarding diagnostics with in-app download progress;
- in-app CMake/Ninja/oneAPI build (`architec`, `architec-q4`, `architec-vision`, `architec-launcher`);
- pack selection (`UD-IQ4_XS`, `GSQ-RCO-IQ3_S`, `Gyro-M-TQ2_0`, `Qwen4-35B-A3B UD-Q4_K_XL`, excluding `abl` variants) with automatic engine/layer sync, live metrics bar, one-click API URL copy, conversation snapshot list/delete UI, optional Language Guard / Control Vector controls (with pre-launch GGUF dimension `2048` vs `2560` & layer-bound checks), and graceful Named Event + Job Object shutdown.

### Option B: CLI / Batch (`start.bat`)

```bat
start.bat
```

`start.bat` sets `ZES_ENABLE_SYSMAN=1`, activates oneAPI if present, and runs:

```bat
python own\serve\server.py --engine architec --config config\architec.json --port 8080
```

Endpoints: `/v1/chat/completions`, `/v1/models`, `/v1/conversations`, `/v1/tokenize` (`/tokenize`), `/health`, `/metrics`.

### v1.3.0+ API & Serve features

- **Strict structured outputs (`response_format`)**: `POST /v1/chat/completions` accepts `{"type": "json_object"}` and `{"type": "json_schema", "json_schema": {...}}` with schema validation and automatic retry (`own/serve/structured_output.py`).
- **Optional API key protection**: set `ARCHI_API_KEY`, `--api-key`, or `config["api_key"]` to require `Authorization: Bearer <key>` or `X-API-Key: <key>` on API endpoints.
- **Token counting**: `POST /v1/tokenize` (alias `/tokenize`) returns token count and token IDs.
- **Conversation snapshots**: `GET /v1/conversations` (physical directory paths hidden) and `DELETE /v1/conversations/<id>`. `/metrics` reports `conversations`, `structured_outputs`, `uptime_s`, `batch_slots`, and `active_slots`.

## API examples

Chat completion (SSE streaming via `"stream": true`, Tool Calling via `"tools"`, Vision via `image_url` `data:` URLs):

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "architec-qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Hello"}],
  "max_tokens": 128
}'
```

High-temperature thinking on Qwen4 with Top-$n\sigma$ (`1.2` recommended with `--lang-guard auto`):

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "architec-qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "量子もつれを簡潔に説明してください。"}],
  "temperature": 1.0,
  "top_p": 0.95,
  "top_nsigma": 1.2,
  "reasoning_effort": "low",
  "max_tokens": 512
}'
```

## Optional runtime controls (default OFF)

All controls are **OFF by default** (0-ULP identical output, +0 B resident VRAM, 0 overhead when OFF) and report their state under `/metrics` -> `runtime_control`:

- **Language Guard** (`--lang-guard off|auto|ja`, Kill-Switch `ARCHI_LANG_GUARD=0`): protects JIS X 0213:2004, code blocks, quotes, and releases automatically on multilingual prompts. On `architec-q4.exe`, adds Layer 0 328-char radical folding, Jinja reasoning separation, and 30.3 KiB GPU context-aware bare-ASCII soft bias (`+0 MiB` VRAM, synchronized with MTP & multi-slot parallelism).
- **Top-$n\sigma$ sampling (`architec-q4.exe`)** (`--top-nsigma <n>` / `ARCHI_TOP_NSIGMA` / API `top_nsigma`, default `-1.0` OFF): truncates candidates below $M' - n\sigma_{\text{raw}}$ before Top-P/Min-P using raw-logit population std (`+0 B` resident VRAM, MTP & multi-slot synchronized). Recommended value for high-temperature thinking (`T=1.0`) with `--lang-guard auto` is **`1.2`**.
- **Runtime Control Vector (R2)** (`--cvec-enabled on|off`, Kill-Switch `ARCHI_CVEC_ENABLE=0`): orthogonal projection (`project`) or additive steering (`add`) with continuous per-request scale (`cvec_scale`). Bring your own `.gguf` (0 `.gguf` bundled): 1D `[2560]` / layers `4..44` for Qwen3.8 (`architec.exe`); 1D `[2048]` / recommended layers **`4..36`** for Qwen4-35B-A3B (`architec-q4.exe`), with full per-slot isolation under `--batch auto`.

## Environment variables

| Variable | Effect |
|---|---|
| `ZES_ENABLE_SYSMAN` | Set to `1` by `start.bat` (Level Zero system management) |
| `ARCHI_API_KEY` | Optional API key enabling Bearer / `X-API-Key` auth on `:8080` |
| `ARCHI_LANG_GUARD` | `0` hard-disables Language Guard (Kill-Switch) |
| `ARCHI_TOP_NSIGMA` | Default Top-$n\sigma$ threshold on `architec-q4.exe` (default `-1.0` OFF; `1.2` recommended for high-temp thinking) |
| `ARCHI_CVEC_ENABLE` | `0` hard-disables Runtime Control Vector loading and execution (Kill-Switch) |
| `ARCHI_VRAM_BUDGET_MIB` | Continuous VRAM cap in MiB for `architec-q4.exe` (e.g. `9728` for 10 GB B570) |
| `ARCHI_MTP_DISABLE` | `1` hard-disables embedded `blk.40` MTP on `architec-q4.exe` |
| `ARCHI_BATCH_DISABLE` | `1` hard-disables multi-slot batching on `architec-q4.exe` (forces 1-slot) |
| `ARCHI_FORCE_AVX2` | `1` forces pure AVX2 CPU paths (disables AVX-512 / AVX-VNNI dispatch) |
| `ARCHI_FORCE_GENERIC_GPU` | `1` forces generic dynamic-probe GPU startup path (Arc Pro B65 compatibility mode) |
| `ARCHI_LOW_RAM_PROFILE` | `1` forces `low-ram-32g`; `0` forces `standard` (unset = auto on `<= 40 GiB` physical RAM) |
| `ARCHI_ARENA_PIN_BUDGET_GIB` / `OS_HEADROOM_GIB` / `TRIM_WS` | Fine-tune host arena memory behavior |
| `ARCHI_VISION_TIMEOUT_S` / `SYNC_STARTUP` | Vision runner timeout (default 60 s) / synchronous startup |

## Verified Benchmarks

Reference platform: Windows 11 24H2, AMD Zen 5 16C/32T, Intel Arc Pro B70 32 GB, 64 GB DDR5-5600, Intel oneAPI 2026 (`generic-x86_64-v3`).

### 1. Qwen3.8-Flash-Next (`architec.exe`, 64 GB RAM, `spec=4`, `kv=int8`)

| Metric | `UD-IQ4_XS` (32K / 252K) | `IQ3_S` (32K / 252K) |
|---|---|---|
| Cold prefill | 13.77 s / 86.48 s | 12.85 s / 83.19 s |
| Decode (floor / E2E) | 81.8 tok/s / 76.8 tok/s | 82.3 tok/s / 77–80 tok/s |
| Own-kernel GPU share (`R_all`) | 97.0% / 98.3% | 97.0% / 98.4% |

Vision runner: startup 48.74 ms, idle Private RAM 7.3 MiB, encode 200.4 ms (256x256) / 875.5 ms (640x480).

### 2. ArcHitecture-L (`Gyro-M` 128K, 32 GB RAM balloon simulation + VRAM floor matrix)

| Virtual VRAM / RAM | Expert Slots | Used VRAM | 83K / 123K Decode Floor | Note |
|---|---|---|---|---|
| 32 GB B70 / 32 GB RAM (`pin0-c512`) | `18,966` | ~30.8 GiB (980 MiB free) | **74.01 tok/s** (83K, 90.5% of 64 GB) | Official `ArcHitecture-L` default (`smoke 5/5`) |
| 24 GB (B60 sim) / 32 GB RAM | `12,500` | `23.41 GiB` | **68.36 tok/s** | Practical |
| 16 GB (B50 sim) / 32 GB RAM | `5,900` | `15.39 GiB` | **64.45 tok/s** | Recommended VRAM floor for `Gyro-M` |
| 12 GB (B580 sim) / 32 GB RAM | `2,600` | `11.37 GiB` | 54.22 tok/s | Conditional (64K recommended) |
| 10 GB (B570 sim) / 32 GB RAM | `1,000` | `9.43 GiB` | 43.58 tok/s | Use **`ArcHitecture-F` (`Qwen4-35B-A3B`)** instead |

### 3. ArcHitecture-F (`Qwen4-35B-A3B` `UD-Q4_K_XL` + `engram-Q8_0`, `architec-q4.exe`, `--ple-io direct`, 64K, `--kv int8`)

**MTP speedup (AB/BA 4-boot, B70 32 GB, `--spec 4 --mtp off` vs `--spec 5 --mtp auto --suffix-draft 3 --lookup-chain 2`)**

| Category | MTP OFF | MTP ON (`blk.40 Q5_K`) | Speedup | Acceptance |
|---|---:|---:|---:|---:|
| **Overall (24 runs)** | `93.53 tok/s` | **`140.57 tok/s`** | **`+50.29%`** | `58.50%` |
| Code | `93.04 tok/s` | **`166.09 tok/s`** | **`+78.52%`** | `74.33%` |
| Long context (8K) | `98.46 tok/s` | **`181.82 tok/s`** | **`+84.65%`** | `74.31%` |
| English | `92.63 tok/s` | `127.47 tok/s` | `+37.61%` | `52.62%` |
| Japanese | `92.10 tok/s` | `110.62 tok/s` | `+20.11%` | `46.23%` |

MTP adds only `+682 MiB` VRAM (`7,737 MiB` free on B70, all `10,240` experts resident) and is 0-ULP identical when OFF.

**Multi-slot parallelism (`--batch auto`, B70 32 GB, 4 slots admitted, `3,856 MiB` free VRAM)**

| Concurrency | Aggregate Throughput | Scaling | Per-Slot Mean |
|---|---:|---:|---:|
| `C=1` | `79.06 tok/s` | `1.00x` | `85.39 tok/s` |
| `C=2` | `114.93 tok/s` | `1.45x` | `61.38 tok/s` |
| `C=3` | `171.50 tok/s` | `2.17x` | `62.19 tok/s` |
| **`C=4`** | **`183.89 tok/s`** | **`2.33x`** | `50.69 tok/s` |

20-request mixed stress + cancellation: `161.78 tok/s`, 0 errors, 0 MiB VRAM leak; 4-way mixed JA/EN/Code/JSON/Tool: 0 cross-slot leaks; 4-way JA 20 prompts: `0/20` contamination.

**Low-VRAM scaling (32 GB RAM balloon + `--vram-budget-mib`, 64K context)**

| Simulated GPU | Mode | VRAM Used | Expert Slots | Decode Throughput | Status |
|---|---|---:|---:|---:|---|
| **10 GB (B570 sim)** | MTP OFF | `9.25 GiB` | `2,652` | **92.31 tok/s** | PASS (`smoke 5/5`, 0 OOM) |
| **10 GB (B570 sim)** | MTP ON (`--batch auto` -> 1 slot) | **`8.46 GiB`** | `2,457` | **100.51 tok/s** (MTP 64.2%) | PASS (`smoke 5/5`, 0 OOM) |
| **12 GB (B580 sim)** | MTP OFF | `11.25 GiB` | `4,677` | **90.35–92.24 tok/s** | PASS (`smoke 5/5`, 0 OOM) |
| **5 GB (extreme test)** | Auto MTP OFF fallback | `4.05 GiB` | `451` | Safe fallback | PASS (0 OOM) |

**Language Guard, Top-$n\sigma$, and Control Vector (R2) on Q4**

- **Language Guard (`--lang-guard auto`, 300 JA prompts)**: contamination `50.33% -> 1.33%` (effective cross-lingual `0/300`), `</think>` leakage `0/1,200`, multilingual release `27/27`, `+0 MiB` VRAM.
- **Top-$n\sigma$ (`T=1.0` thinking, 30 prompts, MTP ON)**: `auto + top_nsigma=1.2` achieves **`0/25 (0.00%)`** contamination, **`+1.88%`** speed (`110.83 -> 112.91 tok/s`), **`+1.05 pt`** MTP acceptance (`45.22% -> 46.27%`), and preserved creative diversity (`distinct-2 = 0.6739` vs `0.6740`).
- **Control Vector (`4..36` recommended, 1D `[2048]`, `--batch auto` 4-slot)**: both `project` and `add` verified with `off_exact 3/3`, `on_exact 3/3`, `cross_leak 0`, `+0 MiB` VRAM, MTP ~60% / 141 tok/s; 2560-d or out-of-range (`41..44`) inputs cleanly rejected (`rc=2`).

## Known limitations

- Target hardware: x86-64-v3 CPU + Intel Arc Xe2 GPUs (Arc Pro B70 / B65 32 GB; `ArcHitecture-F` also targets 10–12 GB Arc B570 / B580; `ArcHitecture-Small` targets Intel Core Ultra 200V / Arc 140V 32 GB UMA) on Windows 11 24H2. Other GPU vendors and operating systems are not supported.
- 32 GB RAM (`ArcHitecture-L` `Gyro-M`) requires a Windows page file >= 32 GB and defaults to 128K context; sustained 252K context requires 64 GB RAM.
- A build needs Intel oneAPI 2026 (`icx`); there is no fallback compiler.
- Intel Arc GPUs on WDDM can page idle VRAM out after ~60 s; keep `keepwarm` enabled.
- When exposing `:8080` beyond `127.0.0.1`, always set `ARCHI_API_KEY` and place the server behind a trusted network boundary.
- **v1.4.0 Q4 Context Accommodation & Cold-JIT Hardening (Arc Pro B70 32 GB, `UD-Q4_K_XL + engram-Q8_0`)**:
  - **128K context (`--max-context 131072`)**: all 10,240 experts resident (`6,692 MiB` free serial, `161.9 tok/s`; `--batch auto` admits **3 concurrent slots** with `1,161 MiB` free).
  - **252K context (`--max-context 262144`)**: all 10,240 experts resident (`4,938 MiB` free serial, `160.9 tok/s`; `--batch auto` safely falls back to serial `0` batch slots with 0 OOM).
  - **Cold JIT (`SYCL_CACHE_PERSISTENT=0`) + MTP ON + `--batch auto` (4 slots)**: resolved in `v1.4.0` via startup eager MTP JIT warmup (`ARCHI_Q4_MTP_COLD_JIT_WARMUP`) and per-slot non-MTP graceful degradation (verified **8/8 HTTP 200 PASS**, 0 crashes).
  - **Intel Arc B / Arc Pro B VRAM-band presets**: run `python tools\prepare_model.py --list-gpu-presets` or `--gpu-preset {b570-10gb,b580-12gb,pro-b50-16gb,pro-b60-24gb,pro-b65-32gb,pro-b70-32gb}`.
- **v1.5.0 Adaptive Looped Qwen4 (`ArcHitecture-F-loop`) & 7-Axis Symmetric Comparison (`H` vs `F` vs `F-loop`, Arc Pro B70 32 GB)**:
  - **Enable `F-loop`**: download the optional Apache-2.0 adapter (`rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B`) via `python tools\prepare_model.py --model qwen4-35b-a3b --loop-adapter` (excluded from repo and release ZIPs, `safetensors_count=0`) and pass `--loop-adapter <path> --loop-mode auto --loop-passes 3` (Kill-Switches: `ARCHITEC_DISABLE_LOOP=1`, `ARCHITEC_DISABLE_LOOP_FUSION=1`, `ARCHITEC_DISABLE_LOOP_ADAPTIVE=1`).
  - **7-Axis Symmetric Measurements (B70 32 GB, MTP ON, 0 crashes / 0 5xx / 0 graph warnings across all 3 models)**:
    - **`H` (`Qwen3.8 UD-IQ4_XS`, 252K, recommended default)**: Japanese 300Q + `T=1.0` 30Q effective leakage **`0/330 (0.00%)`**, Tool Calling **`8/8 (100%)`**, structured outputs **`6/6`**, Vision **`6/6`**, `smoke 5/5 (6.18 s)`, best reasoning **`58.33%` (`14/24`, `low`)**, 6,000-tok long output `word4=0.9475 / loop=0`.
    - **`F` (`Qwen4-35B-A3B`, `--loop-mode off`, fastest / parallel leader)**: 64K 4-way **`209.20 tok/s` (`7.07x` vs `H`)**, 128K 3-way **`211.22 tok/s` (`2.63x`)**, 128K/252K solo **`103.80 / 106.79 tok/s`** (`6,701 / 4,947 MiB` VRAM free, `10,240` slots resident), Wall-Clock **`-48.5%`** vs `H`, 6,000-tok `176.50 tok/s` (`word4=0.9633 / loop=0`), Vision `6/6`, structured `6/6`, Tool `7/8`.
    - **`F-loop` (`Qwen4-35B-A3B`, `Auto` Gear, deep-thinking option)**: top `high`-effort reasoning **`50.00%` (`12/24`, `+8.33 pt` vs `F`; `12/13 = 92.3%` on completed answers)**, `commit_p1` 1x KV cache (`6,698 MiB` free @ 128K / `4,944 MiB` @ 252K, `0 MiB` KV growth), 64K 4-way **`138.09 tok/s` (`4.67x`)**, 128K 3-way **`139.98 tok/s` (`1.74x`)**, 6,000-tok `112.68 tok/s` (`word4=0.9548 / loop=0`), `smoke 5/5 (2.20 s)`, Vision `6/6`, structured `6/6`, Tool `7/8`.
- **v1.6.0 `ArcHitecture-Small` (Intel Core Ultra 7 258V / 32 GB UMA / Arc 140V 16 GB, `qwen4-35b-a3b-iq4-xs`, 32K ctx)**:
  - **Setup**: `python tools\prepare_model.py --gpu-preset arc-140v-uma-32gb` (auto-selects `qwen4-35b-a3b-iq4-xs` and generates `data/draft_vocab_ja_32768.bin`). Kill-Switch: `ARCHI_UMA_DISABLE=1`.
  - **Verified 258V Real-Hardware Measurements** (zero-flag 3-tier UMA zero-copy 1x, boot **`7.4–8.7 s`**, WS bloat **`0.00 GiB`**, `avail_phys` **`3.17–4.17 GiB`** flat):
    - **PL2 burst window**: peak **`31.2 tok/s`** pure decode (**`30.64 tok/s`** wall); 5-run consecutive pure decode **`28.2–31.6 tok/s`** (**`26.07–28.71 tok/s`** wall, effective L1 cache hit rate `99.3%`).
    - **PL1 17W sustained window**: 5-run consecutive **`18.93 -> 20.35 tok/s`** wall (0% thermal drop); `draft_vocab 32K` (`52.5 MiB`, `7.58x`) r2 average **`19.94 tok/s` (+5.9% vs `18.83` full vocab; Japanese `+7.9%`, acceptance `+3.1 pt`; `16K` Japanese `+28.9%`)**.
    - **MTP OFF comparison**: UMA ON **`16.43 tok/s`** (`avail 4.06–4.17 GiB`) vs `ARCHI_UMA_DISABLE=1` **`12.48 tok/s` (+31.7%, `avail` drained `4.21 -> 1.32 GiB`)**.
    - **Full E2E**: API contract, JA purity (`0` non-JIS/Hangul/`U+FFFD`), strict `json_schema`, real-image Vision (`7.51 s`), and 6,400-token sustained generation (`word4=98.95%`, `line4=100.00%`, `win32=99.84%`, `min_avail=3.17 GiB`) all PASS; Desktop B70 dGPU non-regression 0-ULP & `architec.exe` / `architec-q4.exe` SPIR-V byte-identical.
