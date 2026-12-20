<!-- Origin: own (ArcHitecture) -->
<!-- SPDX-License-Identifier: MIT -->
# ArcHitecture-core — CLI Guide & Command Reference

**English** | [日本語](CLI.ja.md)

This document lists all CLI entry points, batch scripts, server options, engine flags (`architec.exe`, `architec-q4.exe`, `architec-ds4.exe`, `architec-m5.exe`, `architec-vision.exe`, `architec-launcher.exe`), utility tools, HTTP API endpoints, and environment variables in **ArcHitecture-core v1.14.0**.


## 1. Root Batch Scripts (Windows)

Run from the repository or extracted binary bundle root:

| Command | Description & Flags |
|---|---|
| `setup.bat` | One-stop setup wizard (environment check, `.venv` creation, offline build if `bin\architec.exe` is absent, model setup). Flags: `--check-only`, `--skip-build`, `--skip-model`, `--yes` |
| `build.bat` | Offline build with Intel oneAPI `icx` + Ninja + CMake. Flags: `--preset generic-x86_64-v3` (default) \| `--preset zen5-b70-native`, `--test`, `--no-test` |
| `download_model.bat` | Guided model downloader / pack builder (wrapper around `tools\prepare_model.py`). Without arguments: prints catalog and prompts (Enter = `auto`). With arguments: passes flags directly to `tools\prepare_model.py` (e.g. `download_model.bat --model qwen4-35b-a3b`) |
| `start.bat` | Activates `.venv` & oneAPI, sets `ZES_ENABLE_SYSMAN=1`, and launches `own\serve\server.py --engine architec --config config\architec.json --port 8080` |


## 2. OpenAI-Compatible API Server (`own/serve/server.py`)

```bat
python own\serve\server.py --engine architec --config config\architec.json --port 8080
```

| Flag | Default / Values | Description |
|---|---|---|
| `--engine` | `architec` | Backend identifier (`architec` works for both `architec.exe` and `architec-q4.exe` via `config["exe"]`) |
| `--config <path>` | — | Path to server JSON config (e.g. `config\architec.json`) |
| `--host <ip>` | `127.0.0.1` | Bind IP address (`0.0.0.0` requires setting `ARCHI_API_KEY` on non-private networks) |
| `--port <port>` | `8080` | TCP listening port |
| `--api-key <key>` | *(off)* | Require `Authorization: Bearer <key>` or `X-API-Key: <key>` (or set `ARCHI_API_KEY`) |
| `--tokenizer <dir>` | *(from config)* | Tokenizer directory override |
| `--vision <path>` | *(from config)* | Enable/override Vision runner config |
| `--keepwarm-s <sec>` | `25` | Idle keepwarm interval in seconds (prevents Windows WDDM ~60 s VRAM eviction) |
| `--lang-guard` | `off` \| `auto` \| `ja` \| `ja-soft` \| `ja-hard` | Dynamic Japanese Language Guard v2 mode (default `off` on Qwen3.8; `prepare_model.py` enables `auto` with `relax_consecutive_hits=0` and Think-Lite Guard on Qwen4; use `ja-hard` for strict suppression) |
| `--lang-guard-think` | *(flag)* | Apply full-strength Language Guard inside `<think>` blocks (default on Qwen4 `auto` uses Think-Lite `0.5x` static foreign bias with `ctx_bias` free) |
| `--top-nsigma <val>` | `-1.0` (OFF) | Default Top-$n\sigma$ sampling threshold on `architec-q4.exe` (`prepare_model.py` sets `1.2` by default on Qwen4; `ARCHI_TOP_NSIGMA=-1` overrides config) |
| `--default-reasoning-effort <lvl>` | `auto` \| `none` \| `low` \| `medium` \| `high` \| `max` | Default reasoning effort when omitted from request (on `ArcHitecture-M5`, `none` skips thinking for ~`0.26 s` instant TTFT) |
| `--max-think-frac <f>` | `0.75` (M5) | Cap `<think>` share of `max_tokens` (`architec-m5.exe` / server safeguard) |
| `--ephemeral` / `--no-ephemeral` | *(off)* | Zero-disk confidential mode (`0 B` logs/checkpoints/profiles on disk + `SecureZeroMemory` scrub on exit) |
| `--cvec-enabled` | `off` \| `on` | Enable Runtime Control Vector steering (default `off`) |
| `--cvec-preset` | `auto` \| `off` | Auto-discover a matching `2560d` or `2048d` `.gguf` in `models\control_vectors\` when enabled without `--cvec-path` (default `auto`). Self-calibrated GGUFs automatically apply embedded `controlvector.recommended_scale`, `recommended_scale2` / `scale2_ratio` (Rank-2) and effective layer bounds; legacy teacher GGUFs preserve `1.0` and `4..44` / `4..36` |
| `--cvec-path <gguf>` | — | Path to a user-supplied or `tools/calibrate_cvec.py`-generated Control Vector `.gguf` (auto-syncs embedded recommended scale & layer range unless explicitly overridden) |
| `--cvec-scale <f>` | `1.0` *(or embedded recommended scale)* | Default Control Vector steering scale (explicit value overrides GGUF metadata; per-request `cvec_scale` overrides dynamically). For Rank-2 GGUFs the second axis follows linked (`scale2 = scale * scale2_ratio`) unless `--cvec-scale2` is given |
| `--cvec-scale2 <f>` | linked (`scale * scale2_ratio`) | Independent Rank-2 second-axis scale (explicit value never double-scales; per-request `cvec_scale2` / `control_vector.scale2` overrides dynamically) |
| `--cvec-mode` | `project` \| `add` | Orthogonal projection (`project`, recommended) or additive (`add`) |
| `--cvec-dir` | `per-layer` \| `shared` | Per-layer direction (`per-layer`, recommended) or shared |
| `--cvec-layers <a-b>` | `4-44` / `4-36` *(or embedded range)* | Layer range (explicit value overrides GGUF metadata; legacy teacher defaults: `4-44` for Qwen3.8, `4-36` for Qwen4-35B-A3B) |
| `--conversation-save <dir>` | *(from config)* | Directory for persisted conversation KV snapshots (`ACZ1` compressed when `--conversation-save-compress` is set) |
| `--expert-profile <file>` / `--expert-profile-save <file>` | *(from config)* | Load/save learned MoE expert routing profile (`--expert-profile-save-every N`) |


## 3. Core Inference Engines (`architec.exe` & `architec-q4.exe`)

Both binaries share the core CLI contract; `architec-q4.exe` adds Qwen4-specific VRAM budgeting, `--ple-io`, multi-slot batching, Top-$n\sigma$, and Adaptive Looped (`F-loop`) options.

### 3.1 Common Flags (`architec.exe` & `architec-q4.exe`)

| Category | Flag | Description |
|---|---|---|
| **Info / Mode** | `--version`, `--help`, `--serve` | Print version / help, or run in JSON-line IPC serve mode (used by `server.py`) |
| **Model Files** | `--pack <dir>`, `--native <gguf>`, `--ple-gguf <gguf>`, `--mtp <dir\|auto\|off>` | Expert pack directory, native GGUF shard 1, PLE/Engram GGUF, and MTP draft head (`auto` uses embedded `blk.40 Q5_K` on `architec-q4.exe`) |
| **Context & KV** | `--max-context <N>`, `--kv <int8\|q4\|bf16>`, `--kv-grow`, `--no-kv-grow` | Max context length (e.g. `65536`, `131072`, `262144`) and KV cache quantization |
| **VRAM & Cache** | `--expert-cache <auto\|N>`, `--expert-profile <file>`, `--expert-profile-save <file>`, `--pcie-frac <f>`, `--prefill <auto\|...>` | Resident expert slot count (`auto` probes free VRAM), learned routing profile, PCIe split, and prefill strategy |
| **Speculation** | `--spec <N>`, `--spec-min-p <f>`, `--suffix-draft <N>`, `--lookup-chain <N>`, `--mtp-hnorm <pooled\|...>` | Speculative decoding window (`4` for Qwen3.8, `5` for Qwen4) and suffix/lookup drafting |
| **Sampling** | `--temperature <f>`, `--top-p <f>`, `--top-k <N>`, `--greedy`, `--seed <N>`, `--max-new <N>` | Sampling controls for direct CLI inference (`--tokens` / `--tokens-file`) |
| **Conversation Cache** | `--conversation-cache-mib <M>`, `--conversation-cache-min-free-mib <M>`, `--conversation-save <dir>`, `--conversation-save-compress`, `--prompt-cache-tail`, `--prompt-cache-spread` | In-RAM & disk (`ACZ1`) conversation KV checkpointing |
| **Control Vector** | `--control-vector <gguf>`, `--control-vector-scaled <gguf:scale>`, `--control-vector-layer-range <A> <B>`, `--cvec-scale2 <f32>`, `--cvec-mode <project\|add>`, `--cvec-dir <per-layer\|shared\|single:L>`, `--cvec-tap-in <acvi>`, `--cvec-tap-out <acvt>` | Runtime Control Vector injection (0 B VRAM when omitted; `--cvec-scale2` sets the Rank-2 second-axis scale, default `scale * scale2_ratio` for `project` and `0` for `add`) and batch prefill residual tapping for self-calibration (`--cvec-tap-in/out`; zero interference & 0 B SPIR-V diff on normal inference). Engine layer range expects two space-separated integers (e.g. `--control-vector-layer-range 4 36`) |
| **Vision** | `--vision` | Enable multimodal embedding input channel in `--serve` mode |
| **Diagnostics** | `--stats`, `--stage-timing`, `--hw-bench`, `--kernel-bench`, `--no-capture` | Performance / profiling diagnostics |

### 3.2 `architec-q4.exe` Exclusive Flags (`ArcHitecture-F`, `ArcHitecture-F-loop` & `ArcHitecture-S`)

| Flag | Default / Values | Description |
|---|---|---|
| `--ple-io <direct\|mmap>` | `direct` | Direct unbuffered SSD I/O for standalone or embedded Engram PLE tables (keeps working set compact) |
| `--vram-budget-mib <M>` | *(auto)* | Hard VRAM cap in MiB (e.g. `9728` for 10 GB Arc B570, `11776` for 12 GB Arc B580) |
| `--batch <auto\|0\|1..8>` | `auto` | Multi-slot parallel inference (`0` forces 1-slot serial; `auto` admits up to 4 slots @ 64K / 3 slots @ 128K on B70 32 GB and safely falls back to 1 slot on 10 GB) |
| `--batch-mtp` / `--no-batch-mtp` | enabled | Enable/disable speculative MTP inside multi-slot batch execution |
| `--draft-vocab <path\|off>` | *(off on dGPU; `32K` recommended on UMA)* | Optional frequency-calibrated MTP draft vocabulary subset (built by `tools/make_draft_vocab.py`; host-validated before GPU load; `off`/`none`/`0` forces full vocab with 0-ULP parity) |
| `--top-nsigma <val>` | `-1.0` (OFF) | Top-$n\sigma$ truncation using raw-logit std (`1.2` recommended for `T=1.0` thinking with `--lang-guard auto`) |
| `--loop-adapter <path>` | *(none)* | Path to `loop_sidecar.safetensors` (`rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B`) to enable `ArcHitecture-F-loop` |
| `--loop-mode <off\|auto\|fixed>` | `auto` *(effective `off` without `--loop-adapter`)* | Adaptive Looped execution mode (`auto` = 1–3 pass adaptive `Auto` Gear; `fixed` = fixed `--loop-passes`) |
| `--loop-passes <1\|2\|3>` | `3` | Maximum (in `auto`) or fixed recurrence depth |
| `--loop-cache-mode <commit_p1\|isolated>` | `commit_p1` | 1x KV cache policy (`commit_p1` commits Pass 1 KV state for 0 MiB extra KV growth at 128K/252K; `isolated` keeps diagnostic per-pass isolation) |
| `--loop-prefill <same\|off>` | `same` | Prefill pass depth policy (`same` applies the configured loop depth during prefill; `off` disables looping during prefill) |
| `--loop-tau-p1 <f>`, `--loop-tau-p2 <f>` | `2.536153` / `2.607781` (`[0, 4]`) | `Auto` Gear early-exit syndrome thresholds for Pass 1 / Pass 2 |
| `--loopcd-omega <f>`, `--loopcd-ref <first\|prev>` | `0.0` (OFF) / `first` | Optional `LoopCD-Hidden` contrastive decoding weight and reference pass |


## 4. Vision Runner & Standalone Utilities

| Executable | Key Flags | Purpose |
|---|---|---|
| `architec-vision.exe` | `--version`, `--selftest`, `--mmproj <gguf>`, `--model <gguf>`, `--max-tokens <N>`, `--threads <N>`, `--gpu` (optional) | Pure-CPU multimodal image encoder (3-ISA auto dispatch: `avx512`/`avxvnni`/`avx2`, 0 resident VRAM) |
| `architec-ds4.exe` | `--serve`, `--pack-dir <dir>`, `--mirror-experts <file>`, `--engram-gguf <file>`, `--dspark-gguf <file>`, `--l2-gb <G>`, `--vram-reserve-gb <G>`, `--max-context <N>`, `--selftest` | Standalone 3-tier `ArcHitecture-X` (`DeepSeek-V4.1-Flash-1214` 748B) inference engine (Dual-NVMe streaming, lossless DSpark drafting, built-in VRAM eviction guard) |
| `architec-ds4-vision.exe` | `--serve`, `--selftest`, `--mmproj <gguf>`, `--model <gguf>`, `--threads <N>` | Pure-CPU `DeepSeek-ViT` multimodal image encoder for `ArcHitecture-X` (`0 B` VRAM, `Q8_0` weights × `FP32` activations) |
| `architec-m5.exe` | `--serve`, `--model <gguf>`, `--max-context <N>` (`32768`), `--trunk-precision <fp8\|bf16>`, `--vram-min-free-mib <M>` (`1250`), `--prefill-chunk <N>` (`512`), `--pack-cache <path>`, `--expert-profile <json>`, `--dump-expert-freq <json>`, `--max-think-frac <f>` (`0.75`), `--no-graph`, `--control-vector-scaled <gguf:scale>`, `--selftest` | Standalone MIT **`ArcHitecture-M5`** (`Mistral 5 Nano Preview` 95B-A7B `MXFP4`, text-only) inference engine with Xe2 XMX DPAS, Doorbell SYCL Command Graph, zero-commit `ro_map` pack cache (`m5_v3_fastload.pack`), and 2-tier expert profile support (`assets/m5-expert-profile-factory.json`) |
| `architec-launcher.exe` | `--version`, `--selftest`, `--check-env`, `--headless-build`, `--headless-run`, `--gui-smoke-ms <ms>` | Pure Win32 GUI launcher (see [GUI Guide](GUI.md)) |
| `architec-device.exe` | `--json`, `--cpu`, `--selftest` | Probe SYCL/Level Zero GPUs, Xe2 capabilities, and CPU ISA features |
| `architec-gguf.exe` | `<file.gguf>` | Inspect GGUF metadata and tensor layouts offline |
| `architec-dequant.exe` | *(self-test)* | Run standalone CPU dequantization kernel verification |
| `architec-plan.exe` | `--vram`, `--max-context`, `--dense`, `--embd`, `--state`, `--pool`, `--workspace`, `--help` | Compute VRAM/expert-slot placement plans offline |


## 5. Python Management & Audit Tools (`tools/`)

```bat
python tools\prepare_model.py --list-models
python tools\prepare_model.py --list-gpu-presets
python tools\prepare_model.py --model qwen4-35b-a3b --gpu-preset pro-b70-32gb
python tools\prepare_model.py --model qwen4-35b-a3b --loop-adapter
python tools\prepare_model.py --gpu-preset arc-140v-uma-32gb
python tools\make_draft_vocab.py --gguf data\models\qwen4_35b_a3b_ud_iq4_xs\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --out data\draft_vocab_ja_32768.bin --size 32768
python tools\calibrate_cvec.py --engine build\architec-q4.exe --pack models\packs\qwen4_35b_a3b_ud_iq4_xs --preset over_refusal --output models\control_vectors\qwen4-2048d-selfcalib-over_refusal.gguf
python tools\prepare_model.py --write-config-only --model ud-iq4-xs
```

| Script | Key Flags | Purpose |
|---|---|---|
| `tools/prepare_model.py` | `--model {auto,ud-iq4-xs,iq3-s,gyro-m,qwen4-35b-a3b,qwen4-35b-a3b-iq4-xs,m5-nano}`, `--list-models`, `--list-gpu-presets`, `--gpu-preset {b570-10gb,b580-12gb,pro-b50-16gb,pro-b60-24gb,pro-b65-32gb,pro-b70-32gb,arc-140v-uma-32gb}` (aliases: `arc-140v`, `140v`, `258v`, `core-ultra-200v`, `uma-32gb`, `small`), `--draft-vocab <path\|off>`, `--loop-adapter`, `--cvec-from <path_or_https_url>`, `--vram-budget-mib <N>`, `--write-config-only`, `--skip-download`, `--no-vision`, `--check-only`, `--root <dir>`, `--hf-token <token>` | Download shards (resumable), pack experts (`m5-nano` uses direct `MXFP4` GGUF with SHA-256 verification), convert `mmproj` to `Q8_0`, auto-build `data/draft_vocab_ja_32768.bin` on UMA presets, optionally fetch the `F-loop` adapter, and write `config\architec.json` |
| `tools/calibrate_cvec.py` | `--engine <exe>`, `--pack <dir>`, `--tokenizer <dir>`, `--model-family {auto,m5}` (default `auto`), `--preset {over_refusal,ja_natural,composite,creative_v4,custom}`, `--legacy-over-refusal-pairs`, `--allow-experimental-preset`, `--pairs <jsonl>`, `--output <gguf>`, `--max-pairs <N>`, `--max-anchors <N>` (default `54`), `--probe-tokens <N>` (default `4`), `--tap-chunk-size <N>`, `--tap-chunk-tokens <T>`, `--smoke-max-new <N>` (default `32`), `--rank {auto,1..6}` (default `auto`), `--basis-mode {auto,per-block-v4,cross-layer-svd,per-layer}`, `--apply-target {auto,block_end,branch_writes}`, `--pass2-on-policy` / `--no-pass2-on-policy`, `--layer-window {auto,legacy,S:E}` (default `auto`), `--think-prefix {auto,none,<text>}` (default `auto`), `--recommended-scale <f>`, `--recommended-scale2..6 <f>`, `--scale2..6-ratio <f>`, `--extra-arg=<arg>`, `--summary-json <path>`, `--skip-smoke`, `-v/--verbose` | Zero-dependency (pure Python stdlib) single-model self-calibrated Control Vector generator. On non-M5 families (`Qwen3.8` / `Qwen4` / `DeepSeek-V4.1`), runs Dual-Mode (Direct + Thinking) Rank-2 calibration (`64` pairs + `40` anchors, causal window `[round(0.20 N), round(0.825 N)]`, `over_refusal` / `composite` `1.25 / 1.0625` ratio `0.85`, `ja_natural` `0.45 / 0.0`; direct `--preset creative_v4` requires `--allow-experimental-preset`). On `ArcHitecture-M5` (explicit `--model-family m5` or Tekken v15 tokenizer auto-detection), `--preset over_refusal` / `composite` automatically route to the v4 creative bundle (`48` pairs + `54` protection anchors), `per-block-v4` Rank-5 (`B08..B36`), `branch_writes`, and Pass-2 On-Policy steered tap (default ON for live non-UMA taps; disable with `--no-pass2-on-policy`; opt into legacy 64 pairs with `--legacy-over-refusal-pairs`; `--preset creative_v4` kept as alias), followed by 3-stage self-check + atomic `.part` commit |
| `tools/make_draft_vocab.py` | `--gguf <path>`, `--out <bin>`, `--size <N>` (default `32768`), `--profile {ja-code-en,ja-heavy,en-code}`, `--corpus <files...>`, `--stats-json <path>` | Pure-stdlib GGUF v2/v3 frequency-calibrated `draft_vocab` generator protecting 100% special tokens, byte fragments, Japanese kana, and JIS CP932 single kanji |
| `tools/build_pack.py` | `--layers <N>`, `--experts <N>` | Convert GGUF MoE expert tensors into `experts.bin` pack format |
| `tools/audit_zero_deps.py` | `--repo <dir>`, `--binary <exe>...`, `--json-out <file>`, `--archive-mode` | Run all 20 zero-external-dependency, license, origin-tag, PII, and PE-import gates |
| `tools/audit_avx512_isa.py` | `--build-dir <dir>` | Verify 0 AVX-512 instructions leak into generic `x86-64-v3` object files |
| `tools/package_release.py` | `--build-dir <dir>`, `--out-dir <dir>`, `--version <ver>`, `--target-arch <arch>`, `--verify` | Build and verify deterministic source + binary ZIPs (`dll=0, gguf=0, safetensors=0`) |
| `tools/generate_launcher_icon.py` | `--out <ico>`, `--check`, `--dump-png-dir <dir>` | Deterministically generate/verify the 4-size (`16/32/48/256 px`) Win32 `.ico` using stdlib only |

> **Note (`ArcHitecture-H` self-calibration RAM headroom)**: Full self-calibration of `Qwen3.8-Flash-Next` (`2560d`) via `tools/calibrate_cvec.py` can temporarily reduce free physical RAM below `1 GiB` (`0.26–0.85 GiB` measured) even on 64 GB RAM systems; close other memory-intensive applications before running it.


## 6. HTTP API Endpoints (`:8080`)

| Method & Path | Purpose |
|---|---|
| `GET /health` | Readiness check (`{"loaded": true, "status": "ok"}`) |
| `GET /metrics` | Engine version, `expert_slots`, `vram_free_mib`, `batch_slots`, `active_slots`, `uptime_s`, `vision`, `runtime_control`, `conversations`, `structured_outputs`, `engine_failure` |
| `GET /v1/models` / `GET /v1/models/<id>` | OpenAI-compatible model listing & lookup (supports canonical `architec-*` and legacy `xe-strata-*` aliases) |
| `GET /v1/internal/cvec` | Control Vector status (rank, effective scales, layer range, embedded metadata) |
| `POST /v1/internal/cvec` | Update runtime Control Vector state without restart (`scale`, `scale2`); a body with `scale` but no `scale2` returns the second axis to linked mode |
| `POST /v1/chat/completions` | Chat completions: `stream: true` (SSE), `tools` (Tool Calling), `image_url` (`data:` Vision), `response_format` (`json_object` & strict `json_schema`), `top_nsigma`, `reasoning_effort`, `cvec_scale`, `cvec_scale2` (or `control_vector.scale2`) |
| `POST /v1/tokenize` (alias `/tokenize`) | Tokenize input text and return `{count, tokens}` |
| `GET /v1/conversations` | List saved conversation snapshots (physical disk paths hidden) |
| `DELETE /v1/conversations/<id>` | Delete a saved conversation snapshot by ID |

Example (`POST /v1/chat/completions` with strict `json_schema`):

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "architec-ud-iq4-xs",
  "messages": [{"role": "user", "content": "Return the answer for 2+2."}],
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
| `ARCHI_LANG_GUARD=0` | Hard Kill-Switch disabling Language Guard |
| `ARCHI_LANG_GUARD_V2_LEX=0` | Kill-Switch disabling Language Guard v2 extended vocabulary lexicon (`ja_zh_variant`, `ja_zh_lex`, Hangul UTF-8 fragments, `space_en_func`) |
| `ARCHI_LANG_GUARD_THINK_LITE=0` | Kill-Switch disabling `<think>` Think-Lite (`0.5x`) Guard |
| `ARCHI_TOP_NSIGMA=<f>` | Default Top-$n\sigma$ threshold on `architec-q4.exe` (`<= 0` acts as Kill-Switch overriding config; `1.2` default on Qwen4) |
| `ARCHI_EPHEMERAL=1` | Enables confidential zero-disk `--ephemeral` mode |
| `ARCHI_CVEC_ENABLE=0` | Hard Kill-Switch disabling Runtime Control Vector loading and execution |
| `ARCHI_VRAM_BUDGET_MIB=<M>` | Continuous VRAM cap in MiB for `architec-q4.exe` |
| `ARCHI_MTP_DISABLE=1` | Hard-disables embedded `blk.40` MTP on `architec-q4.exe` |
| `ARCHI_MTP_DRAFT_VOCAB=<path\|off>` | Environment override for `--draft-vocab` (`off`/`none`/`0` disables; explicit invalid path errors safely) |
| `ARCHI_UMA_DISABLE=1` | Hard Kill-Switch disabling `ArcHitecture-S` iGPU UMA policy (reverts to standard dGPU path) |
| `ARCHI_UMA_WDDM_CAP_MIB=<M>` / `ARCHI_UMA_L2_MIB=<M>` | Override Windows WDDM GPU residency cap (`0` disables) / non-WDDM L2 Victim/LRU RAM cache size (default up to `2048 MiB`) |
| `ARCHI_BATCH_DISABLE=1` | Hard-disables multi-slot parallelism (forces 1-slot serial mode) |
| `ARCHITEC_DISABLE_LOOP=1` | Hard Kill-Switch disabling Adaptive Looped (`F-loop`) execution |
| `ARCHITEC_DISABLE_LOOP_FUSION=1` | Disables fused `rms_blend` epilogue (diagnostic fallback) |
| `ARCHITEC_DISABLE_LOOP_ADAPTIVE=1` | Disables `Auto` Gear dynamic pass selection |
| `ARCHI_FORCE_AVX2=1` / `ARCHI_NO_AVXVNNI=1` | Force pure AVX2 CPU kernels / disable AVX-VNNI |
| `ARCHI_FORCE_GENERIC_GPU=1` | Force generic dynamic-probe GPU path (Arc Pro B65 compatibility mode) |
| `ARCHI_LOW_RAM_PROFILE=1\|0` | Force `low-ram-32g` (`1`) or `standard` (`0`); unset = auto on `<= 40 GiB` RAM |
| `ARCHI_VISION_TIMEOUT_S=<sec>` | Vision runner request timeout (default `60` s) |

See also: [GUI Guide](GUI.md) | [Build Guide](BUILD.md) | [Benchmarks](BENCHMARKS.md)
