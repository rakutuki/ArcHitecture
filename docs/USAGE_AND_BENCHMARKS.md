<!-- Origin: own (ArcHitecture) -->
# Usage and Benchmarks

## Target model

Public model: `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`, quantization `IQ3_S`.

| File | Size |
|---|---|
| IQ3_S shard 1 | about 54.8 GB |
| IQ3_S shard 2 | about 28.8 GB |
| `mmproj-Qwen3.8-Flash-Next-BF16.gguf` | about 907.5 MB |

Make sure the disk has enough free space for both shards plus the generated pack before you start.

## Get the model

```bat
download_model.bat
```

It runs `tools\prepare_model.py` (with `.venv\Scripts\python.exe`, or the system `python` if there is no `.venv`) and:

1. downloads the two `IQ3_S` shards and the `mmproj` file into `data\models\`;
2. generates the model pack in `data\packs\iq3_s\`;
3. converts `mmproj` from BF16 to `Q8_0` for Zen 5 AVX-512 VNNI (Vision), written to `data\models\mmproj-Qwen3.8-Flash-Next-Q8_0.gguf`;
4. generates the initial expert profile at `data\expert-profile.bin`;
5. writes `config\architec.json`.

Extra arguments are passed through to `prepare_model.py` (`download_model.bat --help` lists them).

## Start the server

```bat
start.bat
```

`start.bat` creates `.venv` and installs `requirements.txt` on first run, loads oneAPI `setvars.bat` if present, sets `ZES_ENABLE_SYSMAN=1`, and runs:

```bat
python own\serve\server.py --engine architec --config config\architec.json --port 8080
```

It stops with a hint if `config\architec.json` (run `download_model.bat`) or `bin\architec.exe` / `build\architec.exe` (run `build.bat`) is missing. Endpoints: `/v1/chat/completions`, `/v1/models`, `/health`, `/metrics`.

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
| `STRATA_VISION_SYNC_STARTUP` | `1` loads the vision runner synchronously at startup |
| `ONEAPI_ROOT` | Location of oneAPI used by `build.bat` and `start.bat` |

## Reproducing the benchmarks

Reference platform: Windows 11 24H2, AMD Zen 5 16C/32T, Intel Arc Pro B70 32 GB, 64 GB DDR5-5600, Intel oneAPI 2026.

1. Build with `build.bat --test` (expect 30/30 tests passing and an `architec.exe` of 29,786,624 B).
2. Run `download_model.bat`, then `start.bat`; warm startup should be about 4.2-4.3 s.
3. Send a 32K-token and a 252K-token prompt with `spec=4`, `kv=int8`, and read the timings: cold prefill and decode throughput.
4. Close other GPU and memory-heavy applications first; the reference runs keep about 1,030 MiB of VRAM free and peak at about 37.0 GiB Private RAM.

Reference results (measured):

| Metric | 32K | 252K |
|---|---|---|
| Cold prefill | 12.85 s | 83.19 s |
| Decode | 82.3 tok/s (E2E), 102.8 tok/s (live server guard) | about 77-80 tok/s |
| Own-kernel GPU share (`R_all`) | 97.0% | 98.4% |

Vision runner: startup 48.74 ms; idle Private RAM 7.3 MiB; 295.2 MiB after 5 images; encode 200.4 ms (256x256) and 875.5 ms (640x480).

Decode speed varies with the speculative acceptance rate, so repeat the run several times and compare medians.

## Known limitations

- Single-target by design: only Zen 5 + Arc Pro B70 on Windows 11 is supported. Other CPUs, GPUs and operating systems are not tested and not a goal.
- One model family (Qwen3.8-Flash-Next, `IQ3_S`) is verified.
- A build needs Intel oneAPI 2026; there is no fallback compiler.
- The Arc Pro B70 can move VRAM contents to system memory after about a minute idle; keep `keepwarm` on.
- The server is a local, single-user service: bind to `127.0.0.1` and do not expose it to a network without your own authentication layer.
