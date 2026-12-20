<!-- Origin: own (ArcHitecture) -->
<!-- SPDX-License-Identifier: MIT -->
# ArcHitecture Launcher — GUI User Guide

**English** | [日本語](GUI.ja.md)

`architec-launcher.exe` is a standalone, pure C++20 + Win32 GUI launcher for **ArcHitecture-core** (`MIT` license, 0 external DLLs, 0 GPU DLLs, ~0.9 MiB). It coexists cleanly with `.bat` scripts (`setup.bat`, `build.bat`, `download_model.bat`, `start.bat`) and manages startup hardware diagnosis, 2-tier factory/personal profiles, `ArcHitecture-X` 4-tier Speed Mode & 4-step setup wizard, offline builds, model downloads, server lifecycle, runtime controls, live logs, and saved conversations from one native Windows window.

## 1. Launching the GUI

- **Prebuilt binary ZIP**: double-click `bin\architec-launcher.exe` (or run from repository root).
- **From source build**: double-click `build\architec-launcher.exe` after running `build.bat`.
- **Theme toggle**: click the top-right **Light / Dark** toggle button (`☀` / `☾`); Windows dark titlebar (`DWMWA_USE_IMMERSIVE_DARK_MODE`) follows automatically.
- **Configuration locking**: while the server is running, building, downloading a model, or running self-calibrated Control Vector generation, settings controls are locked automatically to prevent inconsistent state. Stop or cancel the active task to edit settings.

## 2. Tab-by-Tab Guide

The launcher window is organized into four tabs plus a persistent top status / live metrics bar.

### 2.1 Top Status Bar & Primary Controls

- **Status indicator**: displays `Stopped`, `Starting`, `Running` (with live VRAM free, expert slots, uptime, and engine version polled from `/health` and `/metrics`), `Building`, `Downloading`, or `Calibrating Control Vector`.
- **`Start Server` (`▶`)**: validates settings (port availability, model files, Control Vector GGUF dimension/layers, Adaptive Loop adapter if enabled), writes the active launch config, and starts `own/serve/server.py` + the selected engine (`architec.exe`, `architec-q4.exe`, `architec-ds4.exe`, or `architec-m5.exe`) inside a Windows Job Object. On `ArcHitecture-M5`, the first launch with `--pack-cache` generates `m5_v3_fastload.pack` (~`150 s`, status displays first-time pack creation), while subsequent warm boots complete in ~`15–16 s`; the launcher automatically extends the startup readiness timeout so first-time generation does not time out.
- **`Stop` (`■`)**: performs graceful shutdown via Named Event (`ARCHI_SHUTDOWN_EVENT`) so learned expert profiles and conversation caches flush cleanly, then cleans up the Job Object.
- **`Copy API URL`**: copies `http://<bind-ip>:<port>/v1` directly to the Windows clipboard for OpenAI-compatible clients.

### 2.2 `Main` Tab (`メイン`)

1. **Startup Hardware Diagnosis Banner**:
   - Uses pure Win32 and dynamically loaded DXGI (0 GPU DLL PE imports) plus `IOCTL_STORAGE_GET_DEVICE_NUMBER` / `IOCTL_STORAGE_QUERY_PROPERTY` to inspect CPU ISA, dedicated VRAM vs iGPU UMA, physical RAM & OS commit limit, and physical NVMe/SATA/USB storage layout, writing `logs/hardware-diagnosis.json`.
   - Displays an overspec warning banner and launch confirmation dialog if the selected profile exceeds host RAM/VRAM, uses a slow SATA/USB drive, or places the `ArcHitecture-X` mirror on another partition of the same physical SSD.
2. **2-Tier Profile & Basic Settings**:
   - **Factory Profiles (`X / H / N / M5 / L / S`, read-only protected)**: expands recommended defaults for `ArcHitecture-X` (DeepSeek-V4.1 748B), `ArcHitecture-H` (Qwen3.8 `UD-IQ4_XS`), `ArcHitecture-N` (Qwen3.8 `GSQ-RCO-IQ3_S`), `ArcHitecture-M5` (`Mistral 5 Nano Preview` 95B-A7B `MXFP4`, text-only), `ArcHitecture-L` (Qwen3.8 `Gyro-M TQ2_0` 32 GB), or `ArcHitecture-S` (Qwen4-35B-A3B UMA).
   - **Personal Profiles (`config/profiles/<name>.json`)**: save new personal profiles, overwrite the selected personal profile, or delete personal profiles while factory presets and `prod-architec-*.json` remain strictly protected.
   - **`ArcHitecture-X` 4-Step Setup Assistant & 4-Tier Speed Mode**: click **`X 4-Step Setup Guide`** for traffic-light verification (primary NVMe pack, separate physical NVMe mirror + byte parity, DSpark/Tokenizer/Vision, RAM/pagefile). Select `Lossless (Top-6)` (default), `Smart Hybrid`, `Turbo 20+ (Top-5)`, or `Max Speed (Top-4)`.
   - **Model (`モデル`)**: choose among all detected model packs. Selecting a model automatically synchronizes the matching engine (`architec.exe` / `architec-q4.exe` / `architec-ds4.exe` / `architec-m5.exe`), Vision runner (disabled / text-only for `ArcHitecture-M5`), default context length, `keepwarm` (`0` for `ArcHitecture-X`), and Control Vector dimension/layers (`2560d` / `4..44` for `H` & `L`; `2048d` / `4..36` for `F` / `F-loop` / `S`; `5120d` / `4..36` for `X`; `3072d` / `1..39` Rank-1..4, `recommended_scale=1.25` for `M5`, default strictly OFF).
   - **Bind IP / Port / Context Length / Memory Profile**: configure network binding, context length, and `Auto` / `Standard (64 GB)` / `ArcHitecture-L (32 GB)`.
   - **Default Temperature, Reasoning Effort & Budget**: configure `default_temperature` (auto or `0.0..2.0`) and `reasoning_budget_tokens` (`0: Unlimited`, `1024..16384`, or `Thinking OFF [enable_thinking=false]`). On `ArcHitecture-M5`, select **Reasoning Effort**: `auto` (default `high`), `none` (instant reply ~`0.26 s`, skips `<think>`), `low`, `high`, or `max`.
3. **Quick Runtime Controls (`ランタイム制御`)**:
   - **Japanese Language Guard (`日本語出力ガード`)**: quick ON/OFF toggle (default OFF on Qwen3.8; `prepare_model.py` enables `auto` + `top_nsigma=1.2` on Qwen4, and toggling ON for Qwen4 in the GUI automatically synchronizes `top_nsigma=1.2` and `relax_consecutive_hits=0`; 0-ULP / 0 overhead when OFF). On `ArcHitecture-M5`, the toggle is disabled (`N/A — M5 native`) because Mistral 5 Nano Preview natively produces `0` non-CP932 leakage without a guard. Mode details (`auto` recommended vs `ja` / `ja-hard`) are configured in the `Advanced` tab.
3. **Real-Time Log (`リアルタイムログ`)**:
   - Streams `server.py` and engine output in real time.
   - **Exclude `keepwarm` logs**: filters periodic 25 s keepwarm probes and shows the suppressed line count.
   - **Auto-scroll / Save Log / Clear**: export diagnostic logs to a `.txt` file at any time.

### 2.3 `Advanced` Tab (`詳細設定`)

1. **Model Directory & Config Profile (`モデル格納フォルダ・設定プロファイル管理`)**:
   - Change the default model root directory, browse for a single pack directory, open an existing `.json` config, save user settings, or `Save As...` to manage multiple named profiles.
2. **Japanese Language Guard Details (`日本語出力ガード詳細`)**:
   - `auto` (recommended): Language Guard v2 soft-penalty mode (`-5.0`) that suppresses camouflaged cross-lingual leakage on Japanese prompts (including Think-Lite `0.5x` inside `<think>` and `0/30` false releases on topical mentions) while automatically releasing on explicit foreign-language / translation requests (`27/27` verified) and preserving linguistic examples.
   - `ja` / `ja-hard`: always enforces Japanese suppression (`ja-hard` applies strict `-100.0` non-JIS / Hangul / foreign-script penalties).
   - **Confidential Ephemeral Mode (`--ephemeral`)**: optional zero-disk mode (`0 B` written for logs, checkpoints, and profiles, with volatile memory scrubbed on exit).
3. **Control Vector Steering (`Control Vector ステアリング`, default OFF, offline self-calibration)**:
   - Zero `.gguf` files are bundled with ArcHitecture-core; use either a bring-your-own `.gguf` or **built-in one-click single-model self-calibration** (100% offline, zero external derivative models or extra Python packages).
   - **Smart prompt when missing (Flow 1)**: if Control Vector is enabled and no matching `.gguf` exists when you click **`Start Server`**, a confirmation dialog offers to generate one offline from the current model, automatically bind its recommended scale and layer range, and proceed straight to server startup.
   - **Advanced tab generation panel (Flow 2)**: choose a preset (`Standard (over-refusal suppression)` [`s1=1.25 / s2=1.06`, ratio `0.85`], `Japanese naturalness` [`0.45`], `Composite` [`s1=1.25 / s2=1.06`, ratio `0.85`], or `Custom (.jsonl)...`) and click **`⚙ Generate from Current Model`** (switches to **`■ Cancel Generation`** while running) with live progress bar and `[calib ...]` log streaming. Reasoning-capable models are calibrated in two phases (`Phase 1/2: Direct Mode Tap...` → `Phase 2/2: Thinking Mode Tap...` → `Calibrating Rank-2 Subspace...`) into a Rank-2 GGUF; on `ArcHitecture-M5` (dGPU), selecting the default `over_refusal` (or `composite`) preset requires no extra UI option and automatically invokes the v4 pipeline (`per-block-v4`, `--rank auto` [Rank-5], `48` creative pairs [`24` for `composite`] + `54` protection anchors, `branch_writes`, and `--pass2-on-policy`), streaming monotonic progress (`0% → 100%`) across `Phase 1/2` → `Phase 2/2` → `Pass-1` → `Pass-2: On-Policy Steered Tap...` → `Calibrating Per-Block Hybrid QR v4...` → `Screening branch_writes profiles...` → `Done`. The scale stays a single input field; when a multi-rank GGUF is selected the linked effective values are shown live, e.g. `Rank-2 Dual-Mode (L8..33, s1=1.25 / s2=1.06)`. Generated vectors are written to `models\control_vectors\<family>-selfcalib-<preset>.gguf` so existing teacher `.gguf` files are never overwritten and remain selectable side-by-side.
   - **UMA / dGPU auto-tuning & safety locks**: on detected iGPU UMA hosts (Core Ultra 200V / Intel Arc 140V, etc.), the launcher automatically applies the bounded-memory profile (`--probe-tokens 1 --max-anchors 10 --expert-cache 1024 --tap-chunk-tokens 560 --smoke-max-new 16`, with `12` / `12` / `6` pairs (`+ 10` anchors) for `over_refusal` / `ja_natural` / `composite`, and `--no-pass2-on-policy` single-pass protection on M5 UMA) so each tap run finishes within `<= 90 s` (two-phase preset total `<= 180 s`) while keeping `avail_phys >= 3.00 GiB`; discrete GPUs (Arc Pro B70, etc.) run full `64 pairs + 40 anchors` on non-M5 models and `48 pairs + 54 anchors + Pass-2 On-Policy` on M5 `over_refusal`. Calibration refuses to start while a server is running or the target port is occupied, and cancellation/failure terminates the entire Job Object process tree and deletes any leftover `.part` file immediately.
   - **Simple mode & automatic GGUF metadata sync (all profiles incl. `M5`)**: inspects GGUF headers in `models\control_vectors\` and auto-selects matching `2560d` (`ArcHitecture-H` / `L`), `2048d` (`ArcHitecture-F` / `F-loop` / `S`), `5120d` (`ArcHitecture-X`), or `3072d` (`ArcHitecture-M5`, Rank-1..6 surgical `B08..B36` via `calibrate_cvec.py --model-family m5 --preset over_refusal` [auto-routed to v4 `per-block-v4` + `Pass-2 On-Policy` + Rank-5 + `branch_writes`; `--preset creative_v4` kept as backward-compatible alias] and `tools/import_m5_cvec_recipe.py`, default `recommended_scale=1.00`, paired with M5 3-mode behavior profiles `standard`/`creative`/`reasoning`) vectors. Self-calibrated GGUFs automatically supply their embedded `controlvector.recommended_scale` and effective layer range, and users can adjust `scale` directly even in Simple mode (explicit manual values always take precedence; legacy teacher GGUFs without metadata preserve `scale=1.0` and `4..44` / `4..36` with 100% backward compatibility).
   - **Custom GGUF mode & pre-launch validation**: browsing a custom `.gguf` auto-syncs any embedded recommended scale/layers while allowing manual overrides (`scale`, `project`/`add`, `per-layer`/`shared`). Pre-launch header validation checks vector dimension (`2560` / `2048`) and layer bounds (`1..47` / `1..39`).
4. **Adaptive Looped Core (`Adaptive Looped`, Qwen4 only, default OFF)**:
   - Enable when using `Qwen4-35B-A3B` (`architec-q4.exe`) with an optional `loop_sidecar.safetensors` adapter (`rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B`).
   - Select the adapter path and loop mode:
     - `auto` (recommended): adaptive 1–3 pass `Auto` Gear with `commit_p1` 1x KV cache reuse.
     - `fixed (T=3)` / `fixed (T=2)`: fixed recurrence depth.
   - Pre-launch check verifies the adapter file exists and matches Qwen4 before launching.

### 2.4 `Environment & Build` Tab (`環境・ビルド`)

1. **Environment Diagnostics (`環境診断`)**:
   - Shows resolved paths for `architec.exe`, `architec-q4.exe`, `architec-vision.exe`, Python `.venv`, active config, physical RAM, commit limit, CPU ISA, display adapter / iGPU UMA detection (`EnumDisplayDevicesW` via `user32.lib` only, **0 GPU DLL dependencies**), and administrator privilege status.
   - On Core Ultra 200V / Intel Arc 140V / 130V UMA systems, automatically highlights the `arc-140v-uma-32gb` (`ArcHitecture-Small`) preset recommending `qwen4-35b-a3b-iq4-xs` (`32K` context).
   - **`Rescan` (`↻`)** refreshes detection; **`Restart as Admin` (`🛡`)** elevates if needed.
2. **Guided 6-Model Onboarding (`モデル選択導入`)**:
   - Select any of the six supported models (`ud-iq4-xs`, `iq3-s`, `gyro-m`, `qwen4-35b-a3b`, `qwen4-35b-a3b-iq4-xs`, `m5-nano`) and click **`Start Model Setup`** to run `tools/prepare_model.py` with a live progress bar. (`m5-nano` downloads `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` directly with SHA-256 verification and is text-only / `images: false`.)
   - Click **`Cancel`** to safely interrupt a download or conversion (downloads are resumable).
3. **Offline Build (`ツールチェーン診断・オフラインビルド`)**:
   - Verifies Intel oneAPI `icx`, `cmake`, and `ninja`.
   - Select preset (`generic-x86_64-v3` default, or `zen5-b70-native`), optionally check **`Auto-start server after build`**, and click **`Run Offline Build` (`⚙`)**.

### 2.5 `Conversations` Tab (`会話`)

- Queries `GET /v1/conversations` on the running server (physical disk paths remain hidden).
- Click **`Refresh` (`↻`)** to list saved conversation snapshots (ID, size, timestamp) and **`Delete Selected`** (with confirmation prompt) to call `DELETE /v1/conversations/<id>`.

## 3. Launcher Command-Line Flags (Automation & Diagnostics)

`architec-launcher.exe` also supports headless CLI flags for scripting and self-tests:

| Flag | Description |
|---|---|
| `--version` | Print launcher version (`architec-launcher-1.3.0`) and exit |
| `--selftest` | Run built-in launcher unit/config self-check and exit (`0` = PASS) |
| `--check-env` | Print environment & path diagnostics in console/JSON and exit |
| `--root <dir>` | Override repository / deployment root directory |
| `--config <path>` | Load a specific JSON config file on startup |
| `--headless-build --preset <name> [--build-dir <dir>]` | Run offline build headlessly without opening GUI |
| `--headless-run [--ready-timeout-s N] [--hold-ms N]` | Start server headlessly, wait for `/health`, optionally hold and exit cleanly |
| `--gui-smoke-ms <ms>` | Launch GUI window, auto-close after `<ms>` ms (UI smoke test) |
| `--pack`, `--engine`, `--host`, `--port`, `--max-context`, `--memory-profile` | Override launch parameters from CLI |
| `--lang-guard`, `--cvec-on`, `--cvec-simple`, `--cvec-path`, `--cvec-scale` | Override runtime controls from CLI |

## 4. Troubleshooting

- **Port already in use**: the launcher checks TCP port availability before starting and displays a warning if another process occupies `:8080`. Change the port or stop the other server.
- **32 GB RAM warning (`Page file < 32 GB`)**: when running `ArcHitecture-L` (`Gyro-M`), raise the Windows page file to at least `32 GB` (commit limit `>= 56 GiB`) or switch to `ArcHitecture-F` (`Qwen4-35B-A3B`).
- **Control Vector rejected**: verify the GGUF vector dimension matches the selected model (`2560` for Qwen3.8, `2048` for Qwen4, `5120` for `ArcHitecture-X` DeepSeek-V4.1, `3072` for `ArcHitecture-M5` Mistral 5 Nano) and layer range is within `1..47` (Qwen3.8) or `1..39` (Qwen4 / DeepSeek-V4.1 / Mistral 5 Nano).
- **Toolchain missing in `Environment & Build`**: install Intel oneAPI Base Toolkit 2026 (`icx`), CMake 3.24+, and Ninja, or use the prebuilt binary ZIP (no build required).

See also: [CLI Guide](CLI.md) | [Build Guide](BUILD.md) | [Benchmarks](BENCHMARKS.md)
