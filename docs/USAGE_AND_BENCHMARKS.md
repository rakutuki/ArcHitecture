<!-- Origin: own (ArcHitecture) -->
# Usage and Benchmarks

## Target models

ArcHitecture-core supports three verified model packs for Qwen3.8-Flash-Next:

| Pack | Recommended RAM / Context | Source / Structure | Notes |
|---|---|---|---|
| **`UD-IQ4_XS`** | 64 GB / 252K | 4-shard GGUF (~87.24 GiB) + embedded 51B Engram `IQ4_NL` | Highest quality (-21% to -37% PPL vs `IQ3_S`), `experts.bin` 56.24 GiB, 9,330 VRAM slots |
| **`IQ3_S`** (`download_model.bat` default) | 64 GB / 252K | `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` (2 shards: ~54.8 GB + ~28.8 GB) | Fast & compact, 11,513-11,520 VRAM slots |
| **`Gyro-M`** (`ArcHitecture-L`) | **32 GB** / **128K default** | Single GGUF (`TQ2_T` + Hadamard + embedded 51B Engram `Q8_0`, 85.65 GiB) | Requires Windows page file >= 32 GB, `experts.bin` 29.88 GiB, 18,966 VRAM slots |

Vision uses `mmproj-Qwen3.8-Flash-Next-BF16.gguf` (~907.5 MB), automatically converted to `Q8_0` for CPU Vision (`architec-vision.exe`). Make sure the disk has enough free space for the downloaded shards plus the generated pack before you start.

## Get the model

```bat
download_model.bat                      :: shows the model catalog, asks which model (Enter = auto)
download_model.bat --model gyro-m       :: scripted: arguments go straight to tools\prepare_model.py
python tools\prepare_model.py --list-models
```

`tools\prepare_model.py --model {auto,ud-iq4-xs,iq3-s,gyro-m}` (default `iq3-s`, so existing scripts behave as before) supports all three packs. `--list-models` prints RAM, context, shard count, download size, and the `auto` recommendation for the host (`<= 40 GiB` RAM -> `gyro-m`, otherwise `ud-iq4-xs`).

| `--model` | Source | Files | Pack / profile | Context | Notes |
|---|---|---|---|---|---|
| `ud-iq4-xs` | `unsloth/Qwen3.8-Flash-Next-GGUF` | 4 shards in `data\models\ud_iq4_xs\` (`--native` = shard 1, `--ple-gguf` = shard 4) | `data\packs\ud_iq4_xs`, `data\expert-profile-ud-iq4-xs.bin` | 262144 | 64 GB RAM, highest quality |
| `iq3-s` | `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` | 2 shards in `data\models\` | `data\packs\iq3_s`, `data\expert-profile.bin` | 262144 | 64 GB RAM, fast & compact |
| `gyro-m` | `agentionai/Qwen3.8-Flash-Next-Gyro-GGUF` | 1 GGUF in `data\models\gyro_m_tq2_0\` (`--native` = `--ple-gguf`) | `data\packs\gyro_m_tq2_0`, `data\expert-profile-gyro-m.bin` | 131072 | 32 GB RAM (`ArcHitecture-L`), `--conversation-cache-mib 512` |

The Vision `mmproj` (`data\models\mmproj-Qwen3.8-Flash-Next-BF16.gguf`, converted to `...-Q8_0.gguf`) is shared by all models and downloaded only once. Each model has its own `model_name` (`architec-ud-iq4-xs` / `architec-iq3-s` / `architec-gyro-m`), learned-profile file, and `conversation_save` folder.

The script runs with `.venv\Scripts\python.exe` (or the system `python` if there is no `.venv`) and:

1. downloads the model shards and the `mmproj` file (resumable);
2. generates the model pack in `data\packs\<pack>\` with `tools\build_pack.py` (1, 2, or 4 shards);
3. converts `mmproj` from BF16 to `Q8_0` for `architec-vision.exe`;
4. generates the initial expert profile;
5. writes `config\architec.json` (rerun with `--write-config-only --model <id>` to switch models without downloading).

Extra arguments are passed through to `prepare_model.py` (`download_model.bat --help` lists them).

## Start the server (GUI launcher or `.bat`)

### Option A: Pure Win32 GUI Launcher (`architec-launcher.exe`)

Run `bin\architec-launcher.exe` (or `build\architec-launcher.exe` after a local build). It provides:
- environment diagnostics (oneAPI / CMake / Ninja / Python `.venv` / RAM & commit-limit check);
- in-app build (`generic-x86_64-v3` or `zen5-b70-native`) if binaries are not yet built;
- standard pack selection (`UD-IQ4_XS（unsloth）` / `GSQ-RCO-IQ3_S（ISTA-DASLab）` / `Gyro-M-TQ2_0（agentionai）` auto-sync, excluding `abl` variants from UI choices), memory profile (`Auto` / `Standard 64 GB` / `ArcHitecture-L 32 GB`), Bind IP/Port, context length, optional Language Guard / Runtime Control Vector toggles (both default OFF), and live log viewer with automatic `keepwarm` filtering;
- graceful shutdown via Win32 Named Event + Job Object (0 orphan processes) and full compatibility with `start.bat` / `START-HERE*.bat`.

### Option B: CLI / Batch (`start.bat`)

```bat
start.bat
```

`start.bat` creates `.venv` and installs `requirements.txt` on first run, loads oneAPI `setvars.bat` if present, sets `ZES_ENABLE_SYSMAN=1`, and runs:

```bat
python own\serve\server.py --engine architec --config config\architec.json --port 8080
```

It stops with a hint if `config\architec.json` (run `download_model.bat`) or `bin\architec.exe` / `build\architec.exe` (run `build.bat`) is missing. Endpoints: `/v1/chat/completions`, `/v1/models`, `/health`, `/metrics`, `/v1/conversations`.

### v1.3.0 additions

- **Structured outputs**: `POST /v1/chat/completions` accepts the OpenAI `response_format` field (`{"type": "json_object"}` or `{"type": "json_schema", "json_schema": {...}}`).
- **Conversation snapshots**: `GET /v1/conversations` lists/inspects saved snapshots; `DELETE /v1/conversations/<id>` deletes one safely. `/metrics` additionally reports `conversations`, `structured_outputs`, and `uptime_s`.
- **GUI launcher**: the live metrics bar now shows the served model ID, live tok/s / TTFT, Vision readiness, and a conversation cache summary; a button copies the API URL (`http://127.0.0.1:8080/v1`) in one click; the Environment tab shows the 3-model onboarding status.

## API examples

Chat completion:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "Qwen3.8-Flash-Next-IQ3_S",
  "messages": [{"role": "user", "content": "Hello"}],
  "max_tokens": 128
}'
```

Streaming (SSE): add `"stream": true`; tokens arrive as `data:` events.

Tool Calling:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "Qwen3.8-Flash-Next-IQ3_S",
  "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
  "tools": [{"type": "function", "function": {"name": "get_weather",
    "description": "Get current weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
  "tool_choice": "auto"
}'
```

The reply carries `tool_calls` in the assistant message.

Vision (OpenAI `image_url` content part; `data:` URLs work):

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "Qwen3.8-Flash-Next-IQ3_S",
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "Describe this image."},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64>"}}]}]
}'
```

Vision needs the `vision` block in the config and `bin\architec-vision.exe`.

## Optional runtime controls (default OFF)

Both controls are **OFF by default** (0-ULP identical output, +0 B resident VRAM, and 0 overhead when OFF) and report their state under `/metrics` -> `runtime_control`:

- **Language Guard**: Dynamically suppresses stray non-JIS CJK/Hangul tokens during Japanese generation while preserving JIS X 0213:2004, code blocks, quotes, and automatically releasing on multilingual prompts. Controllable via GUI, CLI/config, or per-request API fields; hard-disabled via `ARCHI_LANG_GUARD=0`.
- **Runtime Control Vector**: Applies 41-layer orthogonal projection with continuous per-request scale (`cvec_scale` / `control_vector`). No `.gguf` control vectors are bundled — supply your own local `.gguf` via CLI/config/GUI; hard-disabled via `ARCHI_CVEC_ENABLE=0`.

## Configuration: `config/architec.example.json`

`download_model.bat` generates `config\architec.json` from this shape (the generated file is git-ignored). All paths are relative to the repository root.

| Key | Meaning |
|---|---|
| `exe` | Engine executable (`bin/architec.exe`, or `build/architec.exe` after a local build) |
| `cwd` | Working directory for the engine; relative paths resolve from here |
| `tokenizer` | Tokenizer/chat-template directory |
| `model_name` | Name returned by `/v1/models` |
| `host`, `port` | Listen address (default `127.0.0.1:8080`); `--port` overrides |
| `keepwarm` | `true` = request ping about every 25 s so the GPU does not idle out |
| `prevent_sleep` | Keep Windows awake while serving |
| `default_max_tokens` | Used when a request has no `max_tokens` |
| `reasoning_budget_tokens` | Thinking budget; 0 = unlimited |
| `ready_timeout_s` | Engine startup timeout |
| `log` | Engine log file |
| `args` | Engine CLI flags (written by `prepare_model.py`) |
| `env` | Environment variables for the engine and vision runner |
| `vision` | `exe`, `mmproj`, `model`, `threads`, `cache_max` of the pure-CPU vision runner |
| `expert_profile_save`, `expert_profile_save_every` | Save the learned expert profile |
| `conversation_save`, `conversation_save_compress` | Save conversations with the `ACZ1` codec |

JSON has no comments, so keys starting with `_comment` are ignored notes.

## Environment variables

| Variable | Effect |
|---|---|
| `ZES_ENABLE_SYSMAN` | Set to `1` by `start.bat` (Level Zero system management) |
| `ARCHI_VISION_TIMEOUT_S` | Vision encode timeout in seconds (default 60) |
| `ARCHI_PROMPT_CACHE_VERIFY` | `1` verifies the prompt cache |
| `ARCHI_VISION_SYNC_STARTUP` | `1` loads the vision runner synchronously at startup |
| `ONEAPI_ROOT` | Location of oneAPI used by `build.bat` and `start.bat` |
| `ARCHI_LANG_GUARD` | `0` hard-disables Language Guard (Kill-Switch) |
| `ARCHI_CVEC_ENABLE` | `0` hard-disables Runtime Control Vector loading and execution (Kill-Switch) |
| `ARCHI_FORCE_AVX2` | `1` forces pure AVX2 CPU paths (disables AVX-512 / AVX-VNNI dispatch for testing) |
| `ARCHI_FORCE_GENERIC_GPU` | `1` forces generic dynamic-probe GPU startup path (Arc Pro B65 compatibility mode) |
| `ARCHI_LOW_RAM_PROFILE` | `1` forces `low-ram-32g` (`pin_budget=0.0 GiB`, `os_headroom=6.5 GiB`, `trim_ws=true`); `0` forces `standard` (unset = auto on `<= 40 GiB` physical RAM) |
| `ARCHI_ARENA_PIN_BUDGET_GIB` | Overrides host arena pin budget in GiB (e.g. `1.0` to pin 1 GiB on low-RAM) |
| `ARCHI_ARENA_OS_HEADROOM_GIB` | Overrides OS headroom target in GiB |
| `ARCHI_ARENA_TRIM_WS` | `1` enables working-set trimming before async pin; `0` disables |

Environment variable names from earlier releases remain silently supported for backward compatibility; `ARCHI_*` always takes precedence.

## Reproducing the benchmarks

Reference platform: Windows 11 24H2, AMD Zen 5 16C/32T, Intel Arc Pro B70 32 GB, 64 GB DDR5-5600, Intel oneAPI 2026 (`generic-x86_64-v3` default preset).

1. Build with `build.bat --test` (expect 36/36 CTest passing on x86-64-v3 and ~28.50 MiB `architec.exe`, ~297.0 KiB `architec-vision.exe`, ~0.769 MiB `architec-launcher.exe`).
2. Run `download_model.bat`, then `start.bat` (or launch `architec-launcher.exe`); warm startup should be about 4.2-4.7 s.
3. Send a 32K-token and a 252K-token prompt with `spec=4`, `kv=int8`, and read the timings: cold prefill and decode throughput.
4. Close other GPU and memory-heavy applications first; the reference runs keep about 1,030-1,101 MiB of VRAM free and peak at about 36.0-37.0 GiB Private RAM.

Reference results (measured, `generic-x86_64-v3` single binary):

| Metric | `UD-IQ4_XS` (32K / 252K) | `IQ3_S` (32K / 252K) |
|---|---|---|
| Cold prefill | 13.77 s / 86.48 s | 12.85 s / 83.19 s |
| Decode | 81.8 tok/s / 76.8 tok/s (live guard ~85-95 tok/s) | 82.3 tok/s / 77-80 tok/s (live guard ~103 tok/s) |
| Own-kernel GPU share (`R_all`) | 97.0% / 98.3% | 97.0% / 98.4% |

Vision runner: startup 48.74 ms; idle Private RAM 7.3 MiB; 295.2 MiB after 5 images; encode 200.4 ms (256x256) and 875.5 ms (640x480).

Decode speed varies with the speculative acceptance rate, so repeat the run several times and compare medians.

## ArcHitecture-L (32 GB RAM Low-DRAM Profile)

`ArcHitecture-L` runs the same `generic-x86_64-v3` binary on **32 GB RAM** hosts with an Intel Arc Pro B70 / B65 (32 GB) GPU.

### Prerequisites & recommended pack

- **Windows page file**: Configure **>= 32 GB** (total commit limit `>= 56 GiB`). If commit limit is below 56 GiB, both `architec.exe` and `architec-launcher.exe` emit a pagefile warning.
- **Model pack (`Gyro-M`)**: Single GGUF (`Qwen3.8-Flash-Next-Gyro-M-TQ2_0.gguf`, 85.65 GiB, APR Trellis `TQ2_T (144)` + Hadamard rotation + 51B Engram `Q8_0`). Build the pack with `tools/build_pack.py` (supports `TQ2_T` + `prism.hadamard` -> `native_experts.txt` v5 + `hadamard.txt`, generating `experts.bin` 29.88 GiB and `dense.bin` 1.38 GiB).
- **Default settings**: When physical RAM `<= 40 GiB`, `architec.exe` activates `memory profile=low-ram-32g` (`pin_budget_gib=0.0`, `os_headroom_gib=6.5`, `trim_ws=true`), and `architec-launcher.exe` defaults to **`--max-context 131072` (128K)** and `--conversation-cache-mib 512`.

### Measured 32 GB balloon-simulated benchmarks (Gyro-M)

Measured on Windows 11 24H2 with a 29.58 GiB `VirtualLock`-pinned memory balloon simulating a 32 GB physical RAM ceiling (`lock_failures=0`), Intel Arc Pro B70 32 GB, `spec=4`, `kv=int8`, single-shot PDH WDDM shared GPU telemetry:

| Arm / Context | Config (`pin` / `conv-cache`) | Verdict | Emergency Release | Min Avail RAM | Virtual 32G Commit | WDDM Shared Peak | Expert Slots / Min VRAM | 4K Decode Floor | Long Decode Floor | Long TTFT Floor |
|---|---|---|---|---|---|---|---|---|---|---|
| **`128k-pin0-c512`** (v1.1.0 default) | `0.0 GiB` / `512 MiB` | **PASS** | `False` | **`2.623 GiB`** | `40.714 GiB` | **`2.118 GiB`** | `18,966` / `980 MiB` | **`80.36 tok/s`** | **`74.01 tok/s`** (83K, **90.5%**) | `40.97 s` |
| `128k-auto-c512` | `1.0 GiB` / `512 MiB` | **PASS** | `False` | `2.001 GiB` | `40.590 GiB` | `1.997 GiB` | `18,966` / `980 MiB` | `79.07 tok/s` | `70.57 tok/s` (83K, 86.3%) | `41.56 s` |
| `128k-auto-c1024` | `1.0 GiB` / `1024 MiB` | **PASS** | `False` | `2.104 GiB` | `40.632 GiB` | `2.120 GiB` | `18,966` / `980 MiB` | `75.91 tok/s` | `68.72 tok/s` (83K, 84.0%) | `41.91 s` |
| `252k-auto-c512` (experimental) | `1.0 GiB` / `512 MiB` | **LIMIT** | `True` (at 125.2 s) | `1.290 GiB` | `40.380 GiB` | n/a | `17,308` / `391 MiB` | `72.71 tok/s` | `69.97-71.63 tok/s` (227K x2) | `83.77-84.99 s` |

All three 128K arms passed `smoke 5/5` in `5.45-5.70 s` with 0 crashes and 0 legacy-prefixed engine log lines. Because `pin=0.0 GiB` achieved both the highest physical RAM headroom (`2.623 GiB`) and highest 83K decode throughput (`74.01 tok/s`, 90.5% of 64 GB baseline), `v1.1.0` sets `pin_budget_gib=0.0` as the `low-ram-32g` default. On 252K, single 227K-token turns succeeded (100% cache hit rate, RAM gate streamed 4.1 GiB conversation snapshots to disk), but physical RAM fell to `1.290 GiB` with `6.52M` page faults under `pin=1.0`; **128K is therefore the official default on 32 GB RAM, and 64 GB RAM is recommended for sustained 252K sessions**.

## Known limitations

- Target hardware: x86-64-v3 CPU + Intel Arc Pro B70 / B65 (32 GB) on Windows 11 24H2 (B65 is compatible by design; community hardware reports welcome). Other GPUs and operating systems are not supported.
- 32 GB RAM (`ArcHitecture-L`) requires a Windows page file >= 32 GB and recommends `Gyro-M` at 128K context; sustained 252K context requires 64 GB RAM.
- Verified model packs: Qwen3.8-Flash-Next `UD-IQ4_XS`, `IQ3_S`, and `Gyro-M` (`TQ2_T` + Hadamard).
- A build needs Intel oneAPI 2026; there is no fallback compiler.
- The Arc Pro B70 can move VRAM contents to system memory after about a minute idle; keep `keepwarm` on.
- The server is a local, single-user service: bind to `127.0.0.1` and do not expose it to a network without your own authentication layer.
