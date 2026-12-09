<!-- Origin: own (ArcHitecture) -->
# Changelog

All notable changes to ArcHitecture-core are recorded here. The format follows Keep a Changelog; versions follow Semantic Versioning.

## [1.3.0] - 2026-12-09

Feature release: 3-model onboarding (`BL-06`), structured outputs and conversation management in `own/serve/`, and a richer GUI launcher. No SPIR-V kernel changes; existing configs, packs, and clients keep working.

### Added
- **3-model onboarding in `download_model.bat` / `tools/prepare_model.py`**: `--model {auto,ud-iq4-xs,iq3-s,gyro-m}` (aliases such as `ud_iq4_xs`, `ud4xs`, `gsq-rco-iq3-s`, `gyro_m_tq2_0` accepted; default stays `iq3-s` for backward compatibility) and `--list-models` (RAM, context, shard count, download size, and the `auto` recommendation for this host). `auto` picks `gyro-m` at <= 40 GiB RAM, otherwise `ud-iq4-xs`.
  - `ud-iq4-xs`: 4 shards from `unsloth/Qwen3.8-Flash-Next-GGUF` into `data/models/ud_iq4_xs/`, pack `data/packs/ud_iq4_xs`, `--max-context 262144`.
  - `iq3-s`: unchanged layout (`data/models/`, `data/packs/iq3_s`).
  - `gyro-m`: single GGUF from `agentionai/Qwen3.8-Flash-Next-Gyro-GGUF` into `data/models/gyro_m_tq2_0/`, pack `data/packs/gyro_m_tq2_0`, `--max-context 131072`, `--conversation-cache-mib 512`.
  - The Vision `mmproj` is shared in `data/models/`, so it is downloaded and converted once for all models. `download_model.bat` without arguments shows the catalog and an interactive prompt (Enter = `auto`); with arguments it forwards them unchanged.
- **OpenAI `response_format`** (`json_object` / `json_schema`) support in `own/serve/`.
- **Conversation snapshot management** in `own/serve/`: `GET /v1/conversations` (inspection) and `DELETE /v1/conversations/<id>` (safe deletion); `/metrics` now reports `conversations`, `structured_outputs`, and `uptime_s`.
- **GUI launcher**: expanded live metrics bar (served model ID, live tok/s / TTFT, Vision readiness, conversation cache summary), a one-click API URL copy button, and 3-model onboarding status in the Environment tab.

### Changed
- Bumped version references to `1.3.0`.

### Tests
- Added `tests/test_release_tools.py` coverage for model-id normalization, `auto` resolution, per-model `paths` / `status` / `space_report` / `make_config`, `--list-models`, `--write-config-only --model ...`, and 1/2/4-shard `build_pack`.

## [1.2.0] - 2026-12-09

Independent-branding canonicalization release updating `architec.exe` (`architec-core-1.2.0`), `architec-vision.exe` (`architec-vision-core-1.2.0`), and `architec-launcher.exe` (`architec-launcher-1.2.0`). No SPIR-V kernel changes; existing configs, packs, and clients keep working through silent backward-compatibility paths.

### Changed
- **`ARCHI_*` environment variables are canonical** (`own/serve/env_util.py`, `own/serve/{control_vector,lang_guard,server}.py`, launcher, `config/architec.example.json`, `tools/prepare_model.py`, docs): `ARCHI_*` takes precedence over the legacy names, which remain a silent fallback when the canonical name is unset (e.g. `ARCHI_CVEC_ENABLE`, `ARCHI_VISION_SYNC_STARTUP`, `ARCHI_SKIP_DEVICE_TUNE`, `ARCHI_ARENA_NO_REGISTER`).
- **`own/serve/` naming**: `ArchitecEngine` (legacy `StrataEngine` kept as an alias), `--engine architec` as the default (the previous value stays accepted), request fields `architec_prefix` / `architec_checkpoint` (the previous field names remain accepted; canonical fields win when both are present), `[architec]` log prefixes only.
- **Served model names are `architec-*`** (e.g. `architec-iq3-s`, `architec-ud-iq4-xs`, `architec-gyro-m`). `GET /v1/models` advertises only canonical ids; `GET /v1/models/<id>` and `POST /v1/chat/completions` silently accept the previous `xe-strata-*` ids, and responses always report the canonical name. The GUI launcher upgrades auto-generated legacy model names on pack switch.
- **Internal `ARCHI_*` build macros** and **`# architec` pack headers** (`native_experts.txt`, `hadamard.txt`) emitted by `tools/build_pack.py`; the reader remains backward compatible with previously built packs.
- Bumped binary version strings to `architec-core-1.2.0`, `architec-vision-core-1.2.0`, and `architec-launcher-1.2.0`.

### Tests
- Added canonical/legacy precedence tests for the kill-switch, request fields, engine alias, model-id aliases, and launcher model-name upgrade.

## [1.1.1] - 2026-12-09

Lightweight maintenance release updating `architec.exe` (`architec-core-1.1.1`), `architec-vision.exe` (`architec-vision-core-1.1.1`), and `architec-launcher.exe` (`architec-launcher-1.1.1`) with zero SPIR-V kernel changes (byte-identical SPIR-V images, `ContractionOff 13/275`) and full backward compatibility.

### Fixed / Improved
- **Standalone PLE GGUF auto-detection** (`own/runtime/startup_init_driver_b70.hpp`, `own/weights/gguf_reader_b70.hpp`): Automatically recognizes standalone single-tensor PLE GGUF files (`n_tensors == 1` containing only `per_layer_token_embd.weight`, even without `general.architecture == "strata-ple"`) as `ple_only = true` so they are not erroneously appended to `native_dense_gguf`. Existing 4-shard `UD-IQ4_XS`, `IQ3_S`, `Gyro-M`, and `strata-ple` behavior is completely unchanged.
- **GUI launcher profile discovery priority** (`own/launcher/launcher_config.hpp`): Evaluates `prod-architec-v*` profiles in semantic/numeric descending order (`v111+` ranked above `m33..m69`, while preserving `architec-user.json` top priority and keeping legacy `prod-architec-v110.json` below `prod-architec-m33a.json` to prevent migration regressions).
- **Standalone `own/serve/` shared-prefix / teacher-forcing (`strata_prefix` -> `pin=N`)** (`own/serve/{bpe_tokenizer,chat_codec,engine_ipc,server}.py`): Opt-in `strata_prefix` support (`{"messages": K}`, `{"message": I, "chars": N}`, `{"tokens": N}`) with literal protection for user-supplied control/think tags and `[architec]` logging, enabling 0-ULP teacher-forcing directly on `own/serve/` without external serve dependencies. Default inference paths (`strata_prefix` absent) are untouched.

### Changed
- Bumped binary version strings to `architec-core-1.1.1`, `architec-vision-core-1.1.1`, and `architec-launcher-1.1.1`.

## [1.1.0] - 2026-12-08

Major feature and hardware-reach release unifying `architec.exe` (`architec-core-1.1.0`), `architec-vision.exe` (`architec-vision-core-1.1.0`), and `architec-launcher.exe` (`architec-launcher-1.1.0`) under a single `generic-x86_64-v3` binary with zero external dependencies and zero bundled DLLs.

### Added
- **ArcHitecture-H (generic x86-64-v3 + Arc Pro B70 / B65 compatibility)**:
  - Default `generic-x86_64-v3` CMake preset (`CMakePresets.json`) with runtime CPUID/XCR0 dispatch for AVX-512, AVX-VNNI, and AVX2 across both `architec.exe` (separated AVX-512 NT copy TU) and `architec-vision.exe` (3-ISA TU separation). `zen5-b70-native` preset remains available.
  - Dynamic GPU probe path (`ARCHI_FORCE_GENERIC_GPU=1`) and Intel Arc Pro B65 (32 GB) compatibility design.
  - Static ISA audit tool `tools/audit_avx512_isa.py` and dispatch unit suite `tests/archi_h_dispatch_test.cpp`.
- **ArcHitecture-L (32 GB RAM Low-DRAM Profile & `Gyro-M` pack)**:
  - Automatic low-RAM detection (`own/memory/low_ram_profile_b70.hpp`, `ullTotalPhys <= 40 GiB`) activating `memory profile=low-ram-32g` (`pin_budget_gib=0.0`, `os_headroom_gib=6.5`, `trim_ws=true`; overridable via `ARCHI_LOW_RAM_PROFILE` / `STRATA_ARENA_PIN_BUDGET_GIB`) plus Windows commit-limit (`< 56 GiB`) pagefile warning.
  - Full `tools/build_pack.py` integration for APR Trellis `TQ2_T (144)` + `prism.hadamard` (`native_experts.txt` v5 + `hadamard.txt`) supporting the `Gyro-M` pack (128K default verified PASS on 32 GB balloon simulation at up to 74.01 tok/s 83K decode floor, 90.5% of 64 GB baseline).
- **Pure Win32 GUI Launcher (`architec-launcher.exe`, MIT)**:
  - Native C++20 + Win32 GUI launcher (0 external DLLs, 0 GPU DLLs, Dark/Light themes, 3-tab UI) with environment & RAM/commit diagnostics, in-app CMake/Ninja/oneAPI build, standard pack auto-sync (`UD-IQ4_XS（unsloth）` / `GSQ-RCO-IQ3_S（ISTA-DASLab）` / `Gyro-M-TQ2_0（agentionai）`, excluding `abl` variants from UI choices), memory profile selector, live log viewer with automatic `keepwarm` filtering, and graceful Named Event + Job Object shutdown; fully compatible with `.bat` scripts.
- **`UD-IQ4_XS` 4-shard pack support**:
  - N-shard `tools/build_pack.py` support and automatic 4-shard `--ple-gguf` sync for Qwen3.8-Flash-Next `UD-IQ4_XS` + embedded 51B Engram `IQ4_NL` (-21% to -37% PPL vs `IQ3_S`).
- **Optional Runtime Controls (both default OFF, 0-ULP / +0 B VRAM / 0 overhead when OFF)**:
  - Unified 64 B host-mapped USM runtime control contract (`own/runtime/runtime_control_b70.hpp`) and `/metrics` `runtime_control` telemetry.
  - **Language Guard** (`own/runtime/lang_guard_b70.hpp`, `own/serve/lang_guard.py`, Kill-Switch `ARCHI_LANG_GUARD=0`): dynamic soft logit bias preserving JIS X 0213:2004, code blocks, quotes, and automatic multilingual release.
  - **Runtime Control Vector** (`own/kernels/cvec_b70.hpp`, `own/serve/control_vector.py`, Kill-Switch `STRATA_CVEC_ENABLE=0` / `ARCHI_CVEC_ENABLE=0`): 41-layer zero-barrier `apply_2560_sg32` orthogonal projection with continuous per-request scale (bring-your-own GGUF; 0 `.gguf` files bundled).

### Changed
- Unified engine and serve log prefixes from `strata:` to `architec:` / `[architec]` while preserving `STRATA_*` environment variable compatibility.
- Unified binary version strings to `architec-core-1.1.0`, `architec-vision-core-1.1.0`, and `architec-launcher-1.1.0`.
- Updated `README.md`, `README.ja.md`, `docs/BUILD.md`, and `docs/USAGE_AND_BENCHMARKS.md` to reflect `v1.1.0` capabilities, hardware matrix, and benchmarks.

## [1.0.0] - 2026-12-06

First public release: a standalone, self-contained LLM inference engine for AMD Zen 5 + Intel Arc Pro B70 on Windows 11, re-structured from Strata (MIT) and XeStrata (LGPL-3.0-or-later) with most components replaced by independent implementations.

### Highlights
- **Dual-layer license.** `LGPL-3.0-or-later` with the GNU GPL version 3 Section 7 additional permission for the repository as a whole and `architec.exe`; `MIT` for the independently authored components (`architec-vision`, `own/serve/`, `tools/`, the `ACZ1` codec, the Zen 5 CPU traits, `.bat` launchers). Attribution to Strata, XeStrata and the ggml specification tables is in `NOTICE` and `THIRD_PARTY_NOTICES.md`.
- **Zero external dependencies.** 0 external library links, 0 `FetchContent`, 0 `third_party/`, 0 bundled external DLLs in `architec.exe` and `architec-vision.exe`.
- `architec.exe` (`architec-core-1.0.0`): 28.41 MiB (29,786,624 B). Offline clean build in 89.05 s. 92 SPIR-V device images, all 92/92 valid (`ContractionOff` 13/275).
- `architec-vision.exe` (`architec-vision-core-1.0.0`): 278.0 KiB (284,672 B), pure-CPU (0 GPU/SYCL imports, 0 resident VRAM). Clean build in 3.66 s, startup 48.74 ms.
- Self-contained test suite: 30/30 tests pass (including `archi_zero_deps_test` 5,492/5,492 and `archi_vision_test` 775/775 on Zen 5).
- Measured text inference (Qwen3.8-Flash-Next IQ3_S, Intel Arc Pro B70 32 GB, 64 GB DDR5-5600): cold prefill 12.85 s (32K) / 83.19 s (252K); decode about 82-103 tok/s (32K) and 77-80 tok/s (252K); warm startup about 4.2-4.3 s.

### Added
- Windows one-stop scripts: `setup.bat`, `build.bat`, `download_model.bat`, `start.bat`.
- `config/architec.example.json`, `requirements.txt`.
- License files: `LICENSE` (two-layer summary), `COPYING.LESSER`, `COPYING`, `NOTICE`, `own/LICENSE` (MIT), `THIRD_PARTY_NOTICES.md`.
- Documentation: `docs/BUILD.md`, `docs/USAGE_AND_BENCHMARKS.md`.
- OpenAI-compatible `:8080` server with SSE streaming, Tool Calling and Vision input.
- `ACZ1` conversation-folder codec, `architec-vision` pure-CPU vision runner.

### Notes
- Single-target by design: Zen 5 (AVX-512 / VNNI / VBMI), Intel Arc Pro B70 (Xe2), Windows 11 24H2.
