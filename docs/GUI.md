<!-- Origin: own (ArcHitecture) -->
<!-- SPDX-License-Identifier: MIT -->
# ArcHitecture Launcher — GUI User Guide (v1.18.0)

**English** | [日本語](GUI.ja.md)

`architec-launcher.exe` is a standalone, pure C++20 + Win32 GUI launcher for **ArcHitecture-core v1.18.0** (`MIT` license, 0 external DLLs, 0 GPU DLLs, `static_dxgi == False`, ~1.46 MiB). It coexists cleanly with `.bat` scripts (`setup.bat`, `build.bat`, `download_model.bat`, `start.bat`) and manages startup hardware diagnosis (including DXGI `Shared GPU Cap` telemetry and 258V 32 GB UMA dual-flagship guidance), 2-tier profile management (7 protected factory profiles + personal profiles), `ArcHitecture-X` 4-tier Speed Mode & 4-step setup wizard, `ArcHitecture-MG` 4-mode behavior profiles & UMA `GSQ-RCO-IQ3_XXS` auto-priority, offline builds, model downloads, server lifecycle, runtime controls, one-click Control Vector calibration across all engines, live logs, and saved conversations from one native Windows window.

## 1. Launching the GUI

- **Prebuilt binary ZIP**: double-click `bin\architec-launcher.exe` (or `ArcHitecture-Launcher.exe`).
- **From source build**: double-click `build\architec-launcher.exe` after running `build.bat`.
- **Theme toggle**: click the top-right **Light / Dark** toggle button (`☀` / `☾`); Windows dark titlebar (`DWMWA_USE_IMMERSIVE_DARK_MODE`) follows automatically.
- **Configuration locking**: while the server is running, building, downloading a model, or calibrating a Control Vector, settings controls lock automatically to prevent inconsistent state.

## 2. Tab-by-Tab Guide

The launcher window consists of a persistent top status / live metrics bar and four tabs (**Main**, **Advanced**, **Environment & Build**, and **Conversations**).

### 2.1 Top Status Bar & Primary Controls

- **Status indicator**: displays `Stopped`, `Starting`, `Running` (live VRAM free, expert slots, uptime, and engine version from `/health` & `/metrics`), `Building`, `Downloading`, or `Calibrating Control Vector`.
- **`Start Server` (`▶`)**: validates port availability, model assets, Control Vector dimension/layers, and Adaptive Loop adapter, then launches `own/serve/server.py` + the selected engine (`architec.exe`, `architec-q4.exe`, `architec-ds4.exe`, `architec-m5.exe`, or `architec-mg.exe`) inside a Windows Job Object. Switching away from `H` to `X` / `M5` / `MG` automatically strips all `H`-specific conversation-cache/CLI flags and restores target-engine defaults cleanly. On `ArcHitecture-M5`, first-time `--pack-cache` creation (~`150 s`; subsequent warm boots `15–16 s`) automatically extends the readiness timeout.
- **`Stop` (`■`)**: performs graceful shutdown via Named Event (`ARCHI_SHUTDOWN_EVENT`) so learned expert profiles and conversation caches flush cleanly before tearing down the Job Object tree.
- **`Copy API URL`**: copies `http://<bind-ip>:<port>/v1` to the clipboard in one click.

### 2.2 `Main` Tab (`メイン`)

1. **Startup Hardware Diagnosis Banner & 258V Dual-Flagship Guidance**:
   - Uses pure Win32, dynamically loaded DXGI (`LoadLibraryW("dxgi.dll")`, 0 GPU DLL PE imports), and `IOCTL_STORAGE_GET_DEVICE_NUMBER` / `IOCTL_STORAGE_QUERY_PROPERTY` to inspect CPU ISA, dedicated VRAM vs iGPU UMA, **DXGI `Shared GPU Cap`** (e.g. `24.0 GiB (All-Resident Ready)` vs `15.8 GiB (Default 50%)`), physical RAM & OS commit limit, and physical NVMe/SATA/USB storage layout, exporting `logs/hardware-diagnosis.json`.
   - **32 GB UMA (Core Ultra 7 258V / Arc 140V) Dual-Flagship Guide**: on 24 GB-expanded UMA systems, automatically recommends pairing **`S`** (fast all-resident text via `exec_res_`, `22.5 tok/s`) with **`MG`** (`GSQ-RCO-IQ3_XXS` multimodal Vision + 30B Dense, `17.8 tok/s`). On default 18 GB shared caps (`< 22.0 GiB`), displays non-blocking guidance when oversized MG weights or all-resident targets are selected.
   - Displays overspec warnings and launch confirmation dialogs for insufficient RAM/VRAM, slow SATA/USB drives, or same-disk `ArcHitecture-X` mirrors.
2. **2-Tier Profile & Basic Settings**:
   - **7 Protected Factory Profiles (`X / H / N / M5 / L / S / MG`, read-only)**:
     - **`X`**: `ArcHitecture-X` (DeepSeek-V4.1 748B / Dual-NVMe / 64GB+32GB)
     - **`H`**: `ArcHitecture-H` (Qwen3.8 `UD-IQ4_XS` High-Accuracy / 64GB+32GB)
     - **`N`**: `ArcHitecture-N` (Qwen3.8 `GSQ-RCO-IQ3_S` Standard / 64GB+32GB)
     - **`M5`**: `ArcHitecture-M5` (Mistral 5 Nano `MXFP4` / Low-RAM 13–26GB / 64GB+32GB)
     - **`L`**: `ArcHitecture-L` (Qwen3.8 `Gyro-M TQ2_0` / 32GB RAM)
     - **`S`**: `ArcHitecture-S` (Qwen4-35B-A3B Low-VRAM / iGPU UMA)
     - **`MG`**: **`ArcHitecture-MG` (Muse Glimmer 1.5 30B + ViT-G/14 / 32GB VRAM & UMA)** — automatically prioritizes `GSQ-RCO-IQ3_XXS` on 32 GB UMA hosts, sets safe default context length to **`16384`** under `< 22.0 GiB` shared cap (18 GB default) and **`32768`** under `>= 22.0 GiB` (24 GB expanded) or dGPU, and aligns the cold-path DFlash fallback to `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`.
   - **Personal Profiles (`config/profiles/<name>.json`)**: save, overwrite, or delete custom profiles while factory presets and `prod-architec-*.json` remain strictly protected (all `*.example.json` templates rank below active user configs).
   - **`ArcHitecture-X` 4-Step Setup Assistant & 4-Tier Speed Mode**: traffic-light validation for primary NVMe pack, separate physical NVMe mirror + byte parity, DSpark/Tokenizer/Vision, and RAM/pagefile; selectable `Lossless (Top-6)` (default), `Smart Hybrid`, `Turbo 20+ (Top-5)`, or `Max Speed (Top-4)`.
   - **Automatic Model Companion Sync**: switching models synchronizes the matching engine (all 5 engines), Vision runner (native `--mmproj` on `MG`, text-only on `M5`), context length, `keepwarm`, and Control Vector specification (`H/L: 2560d`, `F/F-loop/S: 2048d`, `X: 5120d`, `M5: 3072d` v4, `MG: 6656d` Dual-Mode).
   - **Default Temperature, Reasoning Effort & Behavior Profiles**: exposes 3-mode behavior profiles (`standard` / `creative` / `reasoning`) + Reasoning Effort (`none` ~`0.26 s` instant to `max`) on `M5`, and 4-mode behavior profiles (`strict_guard` / `standard` / `coding_agent` / `creative`) on `MG`.
3. **Quick Runtime Controls & Real-Time Log**:
   - **Japanese Language Guard**: one-click toggle (syncs `top_nsigma=1.2` & `relax_consecutive_hits=0` on Qwen4; default OFF on `M5`, `MG`, and `X`).
   - **Real-Time Log**: streams server/engine logs with `Exclude keepwarm logs`, `Auto-scroll`, `Save Log`, and `Clear`.

### 2.3 `Advanced` Tab (`詳細設定`)

1. **Model Directory & Config Profile**: configure default model root, browse single pack folders, open/save JSON profiles.
2. **Japanese Language Guard Details & Confidential Ephemeral Mode (`--ephemeral`)**: configure `auto` (Language Guard v2 recommended, `0/30` false releases, Think-Lite `0.5x`, `27/27` foreign auto-release), `ja`, or `ja-hard`, plus zero-disk `--ephemeral` execution.
3. **Control Vector Steering (default OFF, all-engine one-click self-calibration)**:
   - Zero `.gguf` files are bundled; use bring-your-own vectors or **built-in offline one-click self-calibration**.
   - **Automatic family routing across all 5 engines**:
     - `Qwen3.8` (`2560d`) & `Qwen4` (`2048d`): Dual-Mode Rank-2 calibration (`calibrate_cvec.py`).
     - **`ArcHitecture-X` (`5120d` `mHC`)**: automatically passes `--model-family ds4`, `--no-l1-dynamic-promote`, and `--no-dspark` for one-click 64-pair / 40-anchor E2E calibration on B70.
     - **`ArcHitecture-M5` (`3072d` v4)**: selecting `over_refusal` / `composite` automatically invokes `per-block-v4` Rank-5 (`B08..B36` `branch_writes`) + Pass-2 On-Policy steered tap with monotonic `0% → 100%` progress.
     - **`ArcHitecture-MG` (`6656d` Dual-Mode)**: routes automatically to `tools/calibrate_mg_cvec.py` and auto-syncs embedded `cvec.*` metadata (`mode`, `preset`, `layer_start/end`, `recommended_scale`).
   - **UMA / dGPU auto-tuning & safety locks**: automatically applies bounded-memory profiles (`avail_phys >= 3.00 GiB`) on iGPU UMA hosts and blocks double launches while a server or port is active.
4. **Adaptive Looped Core (Qwen4 only, default OFF)**: `loop_sidecar.safetensors` selection, `auto` / `fixed (T=3/2)` mode, and pre-launch validation.

### 2.4 `Environment & Build` Tab (`環境・ビルド`)

1. **Environment Diagnostics**: displays resolved paths for all 5 inference engines + Vision runners, `.venv`, active config, RAM/commit limits, CPU ISA, DXGI `Shared GPU Cap` & iGPU UMA status (0 GPU DLL dependencies), and elevation state. On Core Ultra 200V (Arc 140V 32 GB UMA), highlights the dual-flagship `S` (`arc-140v-uma-32gb`) + `MG` (`IQ3_XXS`) setup.
2. **Guided Model Onboarding (`tools/prepare_model.py`)**: resumable downloads with progress bar, expert packing, `mmproj` conversion, and config generation.
3. **Offline Build**: verifies Intel oneAPI `icx`, `cmake`, and `ninja`, and runs `generic-x86_64-v3` (default) or `zen5-b70-native` builds offline.

### 2.5 `Conversations` Tab (`会話`)

- Queries `GET /v1/conversations` (physical paths hidden), refreshes saved sessions, and deletes selected sessions via `DELETE /v1/conversations/<id>` with confirmation.

## 3. Launcher Command-Line Flags (Automation & Diagnostics)

| Flag | Description |
|---|---|
| `--version` | Print launcher version (`architec-launcher-1.3.0`) and exit |
| `--selftest` | Run built-in launcher unit/config self-check (`0` = PASS) |
| `--check-env` | Print environment & path diagnostics and exit |
| `--root <dir>` / `--config <path>` | Override deployment root or initial JSON config file |
| `--headless-build --preset <name> [--build-dir <dir>]` | Run offline build headlessly without opening GUI |
| `--headless-run [--ready-timeout-s N] [--hold-ms N]` | Start server headlessly, wait for `/health`, hold, and exit cleanly |
| `--gui-smoke-ms <ms>` | Launch GUI window and auto-close after `<ms>` ms (UI smoke test) |
| `--pack`, `--engine`, `--host`, `--port`, `--max-context`, `--memory-profile`, `--lang-guard`, `--cvec-*` | Override launch parameters and runtime controls from CLI |

## 4. Troubleshooting

- **Port already in use**: another process occupies `:8080`; stop the other server or pick another port.
- **`Shared GPU Cap: 15.8 GiB (Default 50%)` on 258V / 32 GB UMA**: both `ArcHitecture-S` (4-layer RAM safety guarded partial residency) and `ArcHitecture-MG` (`GSQ-RCO-IQ3_XXS`, default `16K`) work safely on the default 18 GB cap. Expanding the shared GPU memory cap to **24 GB** in Intel Graphics Software automatically unlocks `S` all-resident (`exec_res_`) and `MG` `32K` with zero manual environment variables.
- **32 GB RAM warning (`Page file < 32 GB`)**: raise the Windows page file to `>= 32 GB` for `ArcHitecture-L` (`Gyro-M`), or use `ArcHitecture-F` / `S` / `MG`.
- **Control Vector rejected**: confirm GGUF vector dimension (`2560` Qwen3.8, `2048` Qwen4, `5120` `X`, `3072` `M5`, `6656` `MG`) and layer bounds match the selected model.

See also: [CLI Guide](CLI.md) | [Build Guide](BUILD.md) | [Benchmarks](BENCHMARKS.md) | [Architecture](ARCHITECTURE.md)
