<!-- Origin: own (ArcHitecture) -->
<!-- SPDX-License-Identifier: MIT -->
# ArcHitecture-core — CLI Guide & Command Reference (v1.20.0)

**English** | [日本語](CLI.ja.md)

This document lists all CLI entry points, batch scripts, canonical example configs (`config/*.example.json`), server options, all 5 inference engine flags (`architec.exe`, `architec-q4.exe`, `architec-ds4.exe`, `architec-m5.exe`, `architec-mg.exe`), Vision runners, GUI launcher, utility tools, HTTP API endpoints (including OpenAI `role: "developer"` and `ArcHitecture-X` inline thinking budget controls), and environment variables / Kill-Switches in **ArcHitecture-core v1.20.0**.


## 1. Root Batch Scripts & Canonical Example Configs (Windows)

Run from the repository or extracted binary bundle root:

| Command | Description & Flags |
|---|---|
| `setup.bat` | One-stop setup wizard (environment check, `.venv` creation, offline build if `bin\architec.exe` is absent, model setup). Flags: `--check-only`, `--skip-build`, `--skip-model`, `--yes` |
| `build.bat` | Offline build with Intel oneAPI `icx` + Ninja + CMake. Flags: `--preset generic-x86_64-v3` (default) \| `--preset zen5-b70-native`, `--test`, `--no-test` |
| `download_model.bat` | Guided model downloader / pack builder (wrapper around `tools\prepare_model.py`). Without arguments: prints catalog and prompts (Enter = `auto`). With arguments: passes flags directly to `tools\prepare_model.py` (e.g. `download_model.bat --model qwen4-35b-a3b`) |
| `start.bat` | Activates `.venv` & oneAPI, sets `ZES_ENABLE_SYSMAN=1`, and launches `own\serve\server.py --engine architec --config config\architec.json --port 8080` |

**Canonical example config templates (`config/*.example.json`, repository-relative paths)**:
- `config/architec.example.json`: Desktop B70 `ArcHitecture-H` / `N` (397B, `--mtp-adaptive-window auto`)
- `config/architec-x.example.json`: Desktop B70 `ArcHitecture-X` (DeepSeek-V4.1 748B Dual-NVMe, `--dspark-experts-tier auto`, `--dspark-tree-gear-policy dynamic`)
- `config/architec-m5.example.json`: Desktop B70 `ArcHitecture-M5` (Mistral 5 Nano 95B-A7B, `--m5-gear-policy dynamic`, `--eviction-guard`)
- `config/architec-mg.example.json`: Desktop B70 `ArcHitecture-MG` (Muse Glimmer 1.5 30B `UD-Q4_K_XL` + ViT-G/14 Vision + DFlash-2 `Q4_K`, `prefill_chunk=1024`)
- `config/architec-258v-s-24gb.example.json`: 258V 24 GB UMA `ArcHitecture-S` (`Qwen4-35B-A3B UD-IQ4_XS`, **`env: {}` zero manual env vars all-resident**)
- `config/architec-258v-mg-iq3xxs.example.json`: 258V 32 GB UMA `ArcHitecture-MG` (`GSQ-RCO-IQ3_XXS` + on-demand Vision + DFlash-2 `Q4_K`, `prefill_chunk=512`)


## 2. OpenAI-Compatible API Server (`own/serve/server.py`)

```bat
python own\serve\server.py --engine architec --config config\architec.json --port 8080
```

| Flag | Default / Values | Description |
|---|---|---|
| `--engine` | `architec` | Backend selector (dispatches uniformly across all 5 engines `architec.exe`, `architec-q4.exe`, `architec-ds4.exe`, `architec-m5.exe`, and `architec-mg.exe` via `config["exe"]` / `config["protocol"]`) |
| `--config <path>` | — | Path to server JSON config (e.g. `config\architec.json`) |
| `--host <ip>` | `127.0.0.1` | Bind IP address (`0.0.0.0` requires `ARCHI_API_KEY` on non-private networks) |
| `--port <port>` | `8080` | TCP listening port |
| `--api-key <key>` | *(off)* | Require `Authorization: Bearer <key>` or `X-API-Key: <key>` (or set `ARCHI_API_KEY`) |
| `--tokenizer <dir>` | *(from config)* | Tokenizer directory override (`ArcHitecture-MG` reads its embedded GGUF tokenizer automatically) |
| `--vision <path>` | *(from config)* | Override external Vision runner (`ArcHitecture-MG` manages native `--mmproj` internally) |
| `--keepwarm-s <sec>` | `25` | Idle keepwarm interval in seconds (prevents Windows WDDM ~60 s VRAM eviction; `0` default for `ArcHitecture-X`) |
| `--lang-guard` | `off` \| `auto` \| `ja` \| `ja-soft` \| `ja-hard` | Dynamic Japanese Language Guard v2 mode (default `off` on Qwen3.8 / X / M5 / MG; `prepare_model.py` enables `auto` + Think-Lite on Qwen4; use `ja-hard` for strict suppression) |
| `--lang-guard-think` | *(flag)* | Apply full-strength Language Guard inside `<think>` blocks (Qwen4 `auto` defaults to Think-Lite `0.5x`) |
| `--top-nsigma <val>` | `-1.0` (OFF) | Default Top-$n\sigma$ threshold on `architec-q4.exe` (`prepare_model.py` sets `1.2` on Qwen4; `ARCHI_TOP_NSIGMA=-1` disables) |
| `--default-reasoning-effort <lvl>` | `auto` \| `none` \| `low` \| `medium` \| `high` \| `max` | Default reasoning effort when omitted (`none` skips thinking on `ArcHitecture-M5` for ~`0.26 s` TTFT; `medium` default on `ArcHitecture-MG`) |
| `--max-think-frac <f>` | `0.75` (M5) | Cap `<think>` share of `max_tokens` (`architec-m5.exe` / server safeguard) |
| `--ephemeral` / `--no-ephemeral` | *(off)* | Zero-disk confidential mode (`0 B` disk writes + `SecureZeroMemory` scrub on exit) |
| `--cvec-enabled` | `off` \| `on` | Enable Runtime Control Vector steering (default `off`) |
| `--cvec-preset` | `auto` \| `off` | Auto-discover a matching `.gguf` (`2560d` / `2048d` / `5120d` / `3072d` / `6656d`) in `models\control_vectors\` and sync embedded recommended scale & layer bounds |
| `--cvec-path <gguf>` | — | Path to a user-supplied or self-calibrated Control Vector `.gguf` |
| `--cvec-scale <f>` / `--cvec-scale2 <f>` | `1.0` *(or embedded recommended)* | Default steering scale (per-request `cvec_scale` / `cvec_scale2` overrides dynamically; omitting `scale2` keeps linked mode) |
| `--cvec-mode` / `--cvec-dir` / `--cvec-layers <a-b>` | `project` / `per-layer` / embedded range | Explicit steering mode (`project` / `add`), direction, and layer range |
| `--conversation-save <dir>` | *(from config)* | Directory for persisted conversation KV snapshots (`ACZ1` compressed when `--conversation-save-compress` is set) |
| `--expert-profile <file>` / `--expert-profile-save <file>` | *(from config)* | Load/save learned MoE expert routing profile (`--expert-profile-save-every N`) |


## 3. Core Inference Engines (All 5 Engines)

### 3.1 Common Flags (`architec.exe` & `architec-q4.exe`)

| Category | Flag | Description |
|---|---|---|
| **Info / Mode** | `--version`, `--help`, `--serve` | Print version / help, or run in JSON-line IPC serve mode |
| **Model Files** | `--pack <dir>`, `--native <gguf>`, `--ple-gguf <gguf>`, `--mtp <dir\|auto\|off>` | Expert pack, native GGUF shard 1, PLE/Engram GGUF, and MTP draft head (`auto` reads embedded `blk.40 Q5_K` via Direct-I/O on `architec-q4.exe`) |
| **Context & KV** | `--max-context <N>`, `--kv <int8\|q4\|bf16>`, `--kv-grow`, `--no-kv-grow` | Max context length (`32768`, `65536`, `131072`, `262144`) and KV cache quantization |
| **VRAM & Cache** | `--expert-cache <auto\|N>`, `--expert-profile <file>`, `--expert-profile-save <file>`, `--pcie-frac <f>`, `--prefill <auto\|...>` | Resident expert slots (`auto` probes VRAM or dynamic DXGI shared cap), learned routing profile, PCIe split, and prefill strategy |
| **Speculation & Adaptive Window** | `--spec <N>`, `--spec-min-p <f>`, `--mtp-adaptive-window <auto\|on\|off\|b70>`, `--suffix-draft <N>`, `--lookup-chain <N>`, `--mtp-hnorm <pooled\|...>` | Speculative window size and **residency-aware 3-profile adaptive window hysteresis** (`auto` default selects `partial_resident_cold` on `H`, `dgpu_all_resident` on `F`, and `uma_all_resident` on 24 GB all-resident `S`; `off` disables) |
| **Sampling** | `--temperature <f>`, `--top-p <f>`, `--top-k <N>`, `--greedy`, `--seed <N>`, `--max-new <N>` | Direct CLI inference (`--tokens` / `--tokens-file`) sampling controls |
| **Conversation Cache** | `--conversation-cache-mib <M>`, `--conversation-cache-min-free-mib <M>`, `--conversation-save <dir>`, `--conversation-save-compress`, `--prompt-cache-tail`, `--prompt-cache-spread` | In-RAM & disk (`ACZ1`) conversation KV checkpointing |
| **Control Vector** | `--control-vector <gguf>`, `--control-vector-scaled <gguf:scale>`, `--control-vector-layer-range <A> <B>`, `--cvec-scale2 <f32>`, `--cvec-mode <project\|add>`, `--cvec-dir <per-layer\|shared\|single:L>`, `--cvec-tap-in <acvi>`, `--cvec-tap-out <acvt>` | Runtime Control Vector injection (v2 / v4 Rank-1..6 `branch_writes`, `0 B` VRAM when omitted) and batch prefill residual tapping |
| **Safety, Vision & Diagnostics** | `--eviction-guard` / `--no-eviction-guard`, `--vision`, `--stats`, `--stage-timing`, `--hw-bench`, `--kernel-bench`, `--no-capture` | Built-in idle VRAM eviction guard, multimodal input channel, and profiling flags |

### 3.2 `architec-q4.exe` Exclusive Flags (`ArcHitecture-F`, `ArcHitecture-F-loop` & `ArcHitecture-S`)

| Flag | Default / Values | Description |
|---|---|---|
| `--ple-io <direct\|mmap>` | `direct` | Unbuffered direct SSD I/O for standalone or embedded Engram PLE tables |
| `--vram-budget-mib <M>` | *(auto)* | Hard VRAM cap in MiB (e.g. `9728` for 10 GB Arc B570, `11776` for 12 GB Arc B580) |
| `--batch <auto\|0\|1..8>` | `auto` | Multi-slot parallel inference (`0` forces 1-slot serial; `auto` admits 4 slots @ 64K / 3 slots @ 128K on B70 32 GB) |
| `--batch-mtp` / `--no-batch-mtp` | enabled | Toggle embedded MTP inside multi-slot batch execution |
| `--draft-vocab <path\|off>` | *(off on dGPU; `32K` recommended on UMA)* | Frequency-calibrated MTP draft vocabulary subset (built by `tools/make_draft_vocab.py`) |
| `--top-nsigma <val>` | `-1.0` (OFF) | Top-$n\sigma$ truncation using raw-logit std (`1.2` recommended for `T=1.0` thinking with `--lang-guard auto`) |
| `--loop-adapter <path>` | *(none)* | Path to `loop_sidecar.safetensors` to enable `ArcHitecture-F-loop` |
| `--loop-mode <off\|auto\|fixed>`, `--loop-passes <1\|2\|3>`, `--loop-cache-mode <commit_p1\|isolated>`, `--loop-prefill <same\|off>`, `--loop-tau-p1 <f>`, `--loop-tau-p2 <f>`, `--loopcd-omega <f>`, `--loopcd-ref <first\|prev>` | `auto` / `3` / `commit_p1` / `same` | Adaptive Looped Core controls (`commit_p1` keeps extra KV growth at `0 MiB` at 128K/252K) |

### 3.3 `architec-mg.exe` Exclusive Flags (`ArcHitecture-MG`: `Meta Muse Glimmer 1.5` 30B Dense)

`architec-mg-1.16.4` automatically detects all 15 pure-MIT GSQ-RCO quant types (`UD-Q4_K_XL`, `GSQ-RCO-IQ3_XXS`, `IQ2_S`, `Q6_K`, `Q8_0`, etc.) and activates UMA partial `MapViewOfFile` (`11.79 GiB` WorkingSet) + on-demand Vision (`0 B` VRAM after release) on 258V 32 GB UMA hosts.

| Flag | Default / Values | Description |
|---|---|---|
| `--model <gguf>` | *(required)* | 30B Dense GGUF path (B70: `UD-Q4_K_XL.gguf`, 258V UMA: `GSQ-RCO-IQ3_XXS.gguf` recommended) |
| `--mmproj <gguf>` | *(optional)* | Native 50-layer `ViT-G/14` Vision projector GGUF (B70: `BF16` resident; 258V UMA: `Q8_0` on-demand load + `0 B` release) |
| `--dflash <gguf>` | *(optional)* | 5-layer non-causal Block-Diffusion `DFlash-2` drafter GGUF (e.g. `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` with `Q6_K` XMX) |
| `--draft-gear <auto\|off\|k4\|k7\|k15>` | `auto` | `DFlash-2` 4-Gear control (`auto` = cycle-ratio hysteresis, `off` = `M=1` solo, `k4`/`k7`/`k15` = fixed draft widths) |
| `--max-context <N>` | `32768` *(recommended `16384` on 18 GB UMA cap)* | Maximum context length (39 Local SWA `W=2048` + 13 Global NoPE) |
| `--prefill-chunk <N>` | `1024` (dGPU) / `512` (UMA auto) | Zero-Scratch XMX prefill chunk size (`128..1024`) |
| `--image-max-tokens <N>` | `4096` | Vision image token cap |
| `--control-vector <gguf>`, `--cvec-mode <additive_rms\|project_orth>`, `--cvec-scale <f>`, `--cvec-layers <A> <B>` | *(OFF)* | `6656d` Dual-Mode Zero-Regraph Control Vector (`0` SYCL Command Graph recaptures on live switches) |
| `--eviction-guard` / `--no-eviction-guard`, `--serve`, `--selftest`, `--version` | ON | Built-in idle VRAM eviction guard, JSON-line serve mode, and GPU self-test |


## 4. `ArcHitecture-X`, `ArcHitecture-M5`, Vision Runners & Standalone Utilities

| Executable | Key Flags | Purpose |
|---|---|---|
| `architec-ds4.exe` | `--serve`, `--pack-dir <dir>`, `--mirror-experts <file>`, `--engram-gguf <file>`, `--dspark-gguf <file>`, `--dspark-experts-tier <auto\|vram\|host>` (default `auto`), `--dspark-host-staging <0\|1>` (default `1`), `--dspark-tree-gear-policy <dynamic\|legacy>`, `--dspark-draft-temp-scale <auto\|float>` (default `auto`), `--dense-bin <path>`, `--dense-index <path>`, `--dump-dspark-calib <bin>`, `--ds4-verify-fp32-r2 <0\|1>` (default `1`), `--gear1-minitree <0\|1>` (default `0`), `--max-think-tokens <N>`, `--max-think-frac <f>`, `--think-start-id <id>`, `--think-end-id <id>`, `--think-close-ids <csv>`, `--l2-gb <G>`, `--vram-reserve-gb <G>`, `--max-ctx <N>`, `--no-l1-dynamic-promote`, `--control-vector-scaled <gguf:scale>`, `--eviction-guard`, `--selftest` | Standalone 3-tier **`ArcHitecture-X`** (`DeepSeek-V4.1-Flash-1214` 748B, `architec-ds4-1.20.0`) engine (Phase XT-11 mathematically lossless `--dspark-draft-temp-scale auto` [incl. IPC `SET_OPT draft_temp_scale=...`], native `Q4_K` kernels & non-destructive `--dense-bin`/`--dense-index` overrides, plus XT-10 Zero-VRAM-Steal DSpark Active-Only DMA Staging, Win32 Job Object Full-L2 guard, automatic `STRP v1` discovery `learned → ja-v1 → init`, zero-error FP32 `1-SG WG=16 RPerSg=2` & Fused Gate+Up+SwiGLU, 4-Gear cold-L1 recovery, zero-reprefill Inline Thinking Budget Close, `5120d` CVec, `EvictionGuard`) |
| `architec-ds4-vision.exe` | `--serve`, `--selftest`, `--mmproj <gguf>`, `--model <gguf>`, `--threads <N>` | Pure-CPU `DeepSeek-ViT` multimodal image encoder for `ArcHitecture-X` (`0 B` resident VRAM) |
| `architec-ds4-quant.exe` | `--help`, `--selftest`, `--src-type <Q6_K\|Q5_K\|Q8_0\|F32\|BF16>`, `--dst-type <Q4_K>`, `--calib-dspark-head` | Pure-CPU high-SNR `Q4_K` quantizer, DSpark output-head distillation solver, and pack helper for `ArcHitecture-X` (`architec-ds4-quant-1.20.0`, `0` GPU DLLs) |
| `architec-m5.exe` | `--serve`, `--model <gguf>`, `--max-context <N>` (`32768`), `--trunk-precision <fp8\|bf16>`, `--vram-min-free-mib <M>` (`1250`), `--prefill-chunk <N>` (`512`), `--m5-gear-policy <dynamic\|legacy>` (default `dynamic`), `--eviction-guard` / `--no-eviction-guard`, `--pack-cache <path>`, `--expert-profile <json>`, `--dump-expert-freq <json>`, `--max-think-frac <f>` (`0.75`), `--no-graph`, `--control-vector-scaled <gguf:scale>`, `--selftest` | Standalone MIT **`ArcHitecture-M5`** (`Mistral 5 Nano Preview` 95B-A7B `MXFP4`, text-only, `architec-m5-1.17.0`) engine (Phase M5-XT Zero-Weight-Scratch FP8 XMX Prefill, `WG=16 R2` Verify, 4-Gear hysteresis, Hybrid `blk.40` MTP-3, `EvictionGuard`) |
| `architec-vision.exe` | `--version`, `--selftest`, `--mmproj <gguf>`, `--model <gguf>`, `--max-tokens <N>`, `--threads <N>`, `--gpu` (optional) | Pure-CPU multimodal image encoder (Qwen3.8 & Qwen4, 3-ISA auto dispatch, `0` resident VRAM) |
| `architec-launcher.exe` | `--version`, `--selftest`, `--check-env`, `--headless-build`, `--headless-run`, `--gui-smoke-ms <ms>` | Pure Win32 GUI launcher (see [GUI Guide](GUI.md)) |
| `architec-device.exe`, `architec-gguf.exe`, `architec-dequant.exe`, `architec-plan.exe` | `--json`, `<file.gguf>`, `--vram`, `--max-context`, etc. | Standalone SYCL/CPU probing, offline GGUF inspection, dequant self-test, and VRAM placement planning utilities |


## 5. Python Management & Audit Tools (`tools/`)

```bat
python tools\prepare_model.py --list-models
python tools\prepare_model.py --list-gpu-presets
python tools\prepare_model.py --model qwen4-35b-a3b --gpu-preset pro-b70-32gb
python tools\prepare_model.py --gpu-preset arc-140v-uma-32gb
python tools\make_draft_vocab.py --gguf data\models\qwen4_35b_a3b_ud_iq4_xs\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --out data\draft_vocab_ja_32768.bin --size 32768
python tools\calibrate_cvec.py --engine bin\architec-q4.exe --pack models\packs\qwen4_35b_a3b_ud_iq4_xs --preset over_refusal --output models\control_vectors\qwen4-2048d-selfcalib-over_refusal.gguf
python tools\calibrate_mg_cvec.py --engine bin\architec-mg.exe --model data\models\muse-glimmer-1.5\Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf --out data\models\muse-glimmer-1.5\mg-6656d-selfcalib-over_refusal.gguf
```

| Script | Key Flags | Purpose |
|---|---|---|
| `tools/prepare_model.py` | `--model {auto,ud-iq4-xs,iq3-s,gyro-m,qwen4-35b-a3b,qwen4-35b-a3b-iq4-xs,m5-nano}`, `--list-models`, `--list-gpu-presets`, `--gpu-preset {b570-10gb,b580-12gb,pro-b50-16gb,pro-b60-24gb,pro-b65-32gb,pro-b70-32gb,arc-140v-uma-32gb}`, `--draft-vocab <path\|off>`, `--loop-adapter`, `--cvec-from <path>`, `--vram-budget-mib <N>`, `--write-config-only`, `--skip-download`, `--no-vision`, `--check-only` | Resumable model shard downloader, expert packer, `mmproj` converter, UMA `draft_vocab` builder, and `config\architec.json` writer |
| `tools/calibrate_ds4_ja_profile.py` | `--ds4-exe <exe>`, `--pack-dir <dir>`, `--out-profile <bin>`, `--base-profile <init.bin>`, `--blend-ja-weight <0.65>`, `--blend-k <600>`, `--blend-only <raw.bin>`, `--no-blend`, `--dry-run` | Clean disjoint 24-prompt Japanese + Practical `STRP v1` profile calibrator for `ArcHitecture-X` with RRF hybrid blending against `expert-profile-init.bin` (auto-discovered by `architec-ds4.exe` in order `learned → ja-v1 → init`) |
| `tools/calibrate_ds4_dspark_ja_head.py` / `tools/ds4_quantize_dense_trunk.py` | `--ds4-exe`, `--quant-exe`, `--mode {conf_only,markov_only,both}` / `--preset {tier1_shexp,tier2_shexp_mla}`, `--dry-run` | Experimental opt-in tools for `ArcHitecture-X`: DSpark output-head JA self-distillation GGUF patcher & selective Dense Trunk `Q4_K` quantizer (production default keeps original `dense.bin`/`dspark` untouched) |
| `tools/calibrate_cvec.py` | `--engine <exe>`, `--pack <dir>`, `--tokenizer <dir>`, `--model-family {auto,m5,ds4}`, `--preset {over_refusal,ja_natural,composite,creative_v4,custom}`, `--rank {auto,1..6}`, `--basis-mode`, `--apply-target`, `--pass2-on-policy` / `--no-pass2-on-policy`, `--output <gguf>` | Pure-stdlib single-model self-calibrated Control Vector generator (auto-routes Qwen3.8 `2560d`, Qwen4 `2048d`, DS4 `5120d`, and M5 `3072d` v4) |
| `tools/calibrate_mg_cvec.py` / `tools/import_mg_cvec_recipe.py` / `tools/inspect_mg_gguf.py` | `--engine <exe>`, `--model <gguf>`, `--out <gguf>`, `--seed-gguf <gguf>` | `ArcHitecture-MG` `6656d` Dual-Mode CVec self-calibration, recipe import, and MG GGUF QAT/quant lineage auditor |
| `tools/import_m5_cvec_recipe.py` | `--recipe <json>`, `--out <gguf>` | Lightweight public CVec v4 recipe conversion & orthogonal hybrid synthesis for `ArcHitecture-M5` |
| `tools/make_draft_vocab.py` / `tools/build_pack.py` | `--gguf`, `--out`, `--size 32768` / `--layers`, `--experts` | Frequency-calibrated `draft_vocab` generator (100% JIS CP932 protection) / MoE expert pack builder |
| `tools/audit_zero_deps.py` / `tools/audit_avx512_isa.py` / `tools/package_release.py` / `tools/generate_launcher_icon.py` | `--repo`, `--binary`, `--build-dir`, `--version`, `--verify` | 20-gate zero-dependency auditor (incl. PE imports & Git history), AVX-512 ISA auditor, reproducible release packager, and deterministic 4-size `.ico` builder |


## 6. HTTP API Endpoints (`:8080`)

| Method & Path | Purpose |
|---|---|
| `GET /health` | Readiness check (`{"loaded": true, "status": "ok"}`) |
| `GET /metrics` | Engine version, `expert_slots`, `vram_free_mib`, `batch_slots`, `active_slots`, `uptime_s`, `vision`, `runtime_control`, `conversations`, `structured_outputs`, `engine_failure` |
| `GET /v1/models` / `GET /v1/models/<id>` | OpenAI-compatible model listing & lookup (supports canonical `architec-*` and legacy `xe-strata-*` aliases) |
| `GET /v1/internal/cvec` / `POST /v1/internal/cvec` | Inspect or dynamically update runtime Control Vector state (`scale`, `scale2`) without restart |
| `POST /v1/chat/completions` | Chat completions: **OpenAI `role: "developer"`** (mapped cleanly to canonical system instructions across `DS4.1` / `ChatML` / `Qwen` / `M5` / `MG`), `stream: true` (SSE), `tools` (incl. parallel tool calls), `image_url` (`data:` Vision), `response_format` (`json_object` & strict `json_schema`), `top_nsigma`, `reasoning_effort` (`low`/`minimal` auto-engages native Inline Thinking Budget Close on `ArcHitecture-X`), `thinking_budget` / `reasoning_budget_tokens`, `cvec_scale` / `cvec_scale2` |
| `POST /v1/tokenize` (alias `/tokenize`) | Tokenize input text and return `{count, tokens}` |
| `GET /v1/conversations` / `DELETE /v1/conversations/<id>` | List or delete saved conversation snapshots (physical disk paths hidden) |

Example (`POST /v1/chat/completions` with OpenAI `role: "developer"` and strict `json_schema`):

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "architec-ud-iq4-xs",
  "messages": [
    {"role": "developer", "content": "Always reply concisely using the requested schema."},
    {"role": "user", "content": "Return the answer for 37*24."}
  ],
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "math_answer",
      "strict": true,
      "schema": {
        "type": "object",
        "properties": {"answer": {"type": "integer"}},
        "required": ["answer"],
        "additionalProperties": false
      }
    }
  },
  "temperature": 0.0,
  "max_tokens": 48
}'
```


## 7. Key Environment Variables & Kill-Switches

| Variable | Effect |
|---|---|
| `ZES_ENABLE_SYSMAN=1` | Enables Level Zero Sysman VRAM telemetry (required on Intel Arc) |
| `ARCHI_API_KEY=<secret>` | Enables Bearer / `X-API-Key` authentication on `:8080` |
| `ARCHI_MTP_ADAPTIVE_WINDOW=0\|auto\|on\|off\|b70` | Override or Kill-Switch (`0`) for the 3-profile MTP adaptive window hysteresis on `architec.exe` / `architec-q4.exe` |
| `ARCHI_HC_Q8=1\|0` | Enable/disable BF16 HC projection Q8 quantization on `architec-q4.exe` (auto `1` on UMA reclaiming `0.62 GiB`; explicit `0` disables) |
| `ARCHI_UMA_DISABLE=1` | Hard Kill-Switch disabling `ArcHitecture-S` iGPU UMA policy (including dynamic DXGI & 4-layer safety guards) |
| `ARCHI_UMA_WDDM_CAP_MIB=<M>` / `ARCHI_UMA_RESERVE_MIB=<M>` / `ARCHI_UMA_GRAPH_RESERVE_MIB=<M>` / `ARCHI_UMA_L2_MIB=<M>` | Override UMA WDDM cap, OS reserve, graph reserve (`3072 MiB` partial default), and L2 Victim/LRU RAM cache size |
| `ARCHI_MG_UMA_DISABLE=1` / `ARCHI_MG_MIXED_PAIR=0` | Disable UMA partial mmap in `architec-mg.exe` / Kill-Switch for mixed-pair `T=1` GEMV |
| `ARCHI_Q4_BUFFERED_IO=1` | Fallback switch disabling unbuffered Direct-I/O loading for `blk.40` MTP on `architec-q4.exe` |
| `ARCHI_LANG_GUARD=0` / `ARCHI_LANG_GUARD_V2_LEX=0` / `ARCHI_LANG_GUARD_THINK_LITE=0` | Kill-Switches for Language Guard v2, extended lexicon, and `<think>` Think-Lite |
| `ARCHI_TOP_NSIGMA=<f>` | Default Top-$n\sigma$ threshold on `architec-q4.exe` (`<= 0` acts as Kill-Switch; `1.2` default on Qwen4) |
| `ARCHI_EPHEMERAL=1` | Enables confidential zero-disk `--ephemeral` mode |
| `ARCHI_CVEC_ENABLE=0` | Hard Kill-Switch disabling Runtime Control Vector loading and execution |
| `ARCHI_VRAM_BUDGET_MIB=<M>` / `ARCHI_MTP_DISABLE=1` / `ARCHI_MTP_DRAFT_VOCAB=<path\|off>` / `ARCHI_BATCH_DISABLE=1` | `architec-q4.exe` continuous VRAM cap, MTP disable, `draft_vocab` override, and batch disable |
| `ARCHITEC_DISABLE_LOOP=1` / `ARCHITEC_DISABLE_LOOP_FUSION=1` / `ARCHITEC_DISABLE_LOOP_ADAPTIVE=1` | Kill-Switches for Adaptive Looped (`F-loop`) execution, fusion, and dynamic pass selection |
| `ARCHI_FORCE_AVX2=1` / `ARCHI_NO_AVXVNNI=1` / `ARCHI_FORCE_GENERIC_GPU=1` / `ARCHI_LOW_RAM_PROFILE=1\|0` | Force CPU ISA, Arc Pro B65 generic GPU compatibility mode, or `low-ram-32g` profile |
| `ARCHI_VISION_TIMEOUT_S=<sec>` | External Vision runner request timeout (default `60` s) |

See also: [GUI Guide](GUI.md) | [Build Guide](BUILD.md) | [Benchmarks](BENCHMARKS.md) | [Architecture](ARCHITECTURE.md)
