<!-- Origin: own (ArcHitecture) -->
# Changelog

All notable changes to ArcHitecture-core are recorded here. The format follows Keep a Changelog; versions follow Semantic Versioning.

## [1.20.0] - 2026-12-25

**Phase XT-11 2-binary update for `ArcHitecture-X` (`architec-ds4.exe` [`architec-ds4-1.20.0`] & `architec-ds4-quant.exe` [`architec-ds4-quant-1.20.0`]; all 11 other binaries frozen 1-byte SHA-256 identical to `v1.19.0`): enables mathematically lossless `T > 0` draft proposal sharpening (`--dspark-draft-temp-scale auto` default ON: `JA4 T=0.6` `11.480 -> 13.304 tok/s` [`+15.9%`], `eval_cpp` `10.135 -> 11.247` [`+11.0%`], `eval_json` `13.896 -> 14.676` [`+5.6%`], `TV = 0.00193 < 0.006`, `T = 0.0` effective `scale = 1.0`), adds full native `Q4_K` (`ggml_type == 12`) Xe2 SYCL kernels (`ocloc bmg` `962/962` kernels `0 B` spill) with non-destructive `--dense-bin` / `--dense-index` opt-in overrides, and bundles opt-in DSpark JA head self-distillation (`tools/calibrate_ds4_dspark_ja_head.py`) and selective Dense Trunk `Q4_K` quantization (`tools/ds4_quantize_dense_trunk.py`) tools while keeping the original `dense.bin` (`7,099,482,112 B`) and original `dspark-DeepSeek-V4.1-Flash-1214-IQ2_XXS.gguf` (`4,261,023,712 B`) strictly untouched as the 100% lossless default.**

Only **2 binaries** are updated (`architec-ds4.exe` [`architec-ds4-1.20.0`, `7,318,528 B`] and `architec-ds4-quant.exe` [`architec-ds4-quant-1.20.0`, `292,352 B`]). All **11 untouched binaries** (`architec-launcher.exe`, `architec.exe`, `architec-q4.exe`, `architec-ds4-vision.exe`, `architec-m5.exe`, `architec-mg.exe`, `architec-vision.exe`, `architec-dequant.exe`, `architec-device.exe`, `architec-gguf.exe`, `architec-plan.exe`) remain **0-line modified** and **1-byte SHA-256 identical** to `v1.19.0` (`generic-x86_64-v3`, `avx512_in_generic == 0`, `ContractionOff == 0`, `depends_on == 0`, `ocloc bmg` spill `0 B` across all `962` kernels, `CTest 69/69 x2 PASS`, `pytest 581 passed`, `dll_count == 0`, `20/20` zero-deps audit PASS).

### Added & Improved
- **XT-11A: Mathematically Lossless `T > 0` Draft Proposal Sharpening — Default ON (`own/ds4/memory/ds4_tree_spec.hpp`, `engine_ds4/core/ds4_engine.hpp`, `engine_ds4/app/architec_ds4_main.cpp`, `config/architec-x.example.json`)**:
  - Added `--dspark-draft-temp-scale auto|<float>` (default `auto`: `T <= 0.15 -> 1.0`, linear interpolation on `0.15..0.40`, `T >= 0.40 -> 0.65`) and IPC `SET_OPT draft_temp_scale=...`, while keeping the target verification distribution strictly unbiased (`TV = 0.00193 < 0.006`; `T = 0.0` effective `scale = 1.0`).
  - Verified Desktop B70 Full-L2 speedups (`v1.19.0` baseline `sc=1.0` -> `v1.20.0` default `auto`): `JA4 T=0.6` **`11.480 -> 13.304 tok/s` (`+15.9%`)** (`13.37 / 13.73 / 13.07 / 13.04`), `eval_cpp` **`10.135 -> 11.247` (`+11.0%`)**, `eval_json` **`13.896 -> 14.676` (`+5.6%`)**, `JA4 T=0.0` `13.088 tok/s` (`eff scale = 1.0`).
- **XT-11C: Full Native `Q4_K` (`ggml_type == 12`) Xe2 SYCL Kernel Suite & Non-Destructive Overrides (`own/ds4/kernels/{ds4_verify_dp4a_b70,ds4_router_moe_b70,ds4_xmx_gemm_b70}.hpp`, `own/ds4/memory/ds4_arena_source.hpp`, `engine_ds4/core/ds4_engine.hpp`, `engine_ds4/app/architec_ds4_main.cpp`)**:
  - Added native `Q4_K` (`TYPE==12`) Verify FP32 SG16 (`R1`/`R2` + FusedGU), Decode SplitK / MultiRow SLM-X / Grouped / FusedGU, and On-the-Fly XMX Prefill kernels (`--selftest` Test `1..24` ALL PASS on 258V & B70, SPIR-V `9` images / `4,049,372 B` / `477` entries / `CO=0`, `ocloc bmg` `962/962` kernels `0 B` spill, Greedy Parity **`640/640`** exact across `base`, `tier1_shexp`, and `tier2_shexp_mla`).
  - Added non-destructive `--dense-bin <path>` and `--dense-index <path>` CLI overrides so experimental quantized dense packs can be tested without modifying the original `dense.bin`.
- **XT-11B / XT-11D: Opt-In DSpark JA Head Distillation & Selective Dense Trunk `Q4_K` Quantizer (`engine_ds4/app/architec_ds4_quant.cpp`, `tools/calibrate_ds4_dspark_ja_head.py`, `tools/ds4_quantize_dense_trunk.py`, `tools/package_release.py`)**:
  - Upgraded `architec-ds4-quant.exe` (`architec-ds4-quant-1.20.0`) with high-SNR L2-optimal `Q4_K` quantization (`--selftest` `Q4_K cos=0.997726, rel_l2=0.067407`) and C++20 multi-threaded `--calib-dspark-head` (`conf_only` / `markov_only` / `both`) solver, and bundled both Python orchestrators alongside `tools/calibrate_ds4_ja_profile.py` in the release ZIP.
  - **Empirical Default-Exclusion Safety Decisions**:
    - *XT-11B (`dspark-*-ja-v1.gguf`, `both`)*: Reaches `14.287 tok/s` (`ja_summary 15.35`) on `JA4 T=0.6`, but drops `eval_cpp` to `9.747` (`-3.8%`), tripping the `-3%` Kill-Switch; kept strictly opt-in while maintaining original `dspark-DeepSeek-V4.1-Flash-1214-IQ2_XXS.gguf` as default.
    - *XT-11C/D (`tier1_shexp` / `tier2_shexp_mla`)*: On Arc Pro B70 (`~400 GB/s` GDDR6), `tier2_shexp_mla` (`-1,484.88 MB`) reduces `trunk` by only `-2.80 ms/r` (`75.28 -> 72.48 ms/r`) and fails Q1 2,048-tok JA Greedy with a repetition loop (`loop=1, char4=0.162021`); excluded from default (`tier1_shexp` `-476.54 MB` passes Q1–Q6). Original `dense.bin` (`7,099,482,112 B`) remains untouched as default.

## [1.19.0] - 2026-12-24

**Phase XT-10 single-engine update for `ArcHitecture-X` (`architec-ds4.exe`, `architec-ds4-1.19.0`, plus `own/serve/` & `tools/calibrate_ds4_ja_profile.py`; all 12 other binaries frozen 1-byte SHA-256 identical to `v1.18.0`): introduces Zero-VRAM-Steal DSpark (3-layer Routed Experts in Pinned Host USM with ~`140 MiB` Active-Only VRAM DMA Staging, reclaiming `+464` target L1 VRAM slots from `2,659 -> 3,123` on Arc Pro B70), Win32 Job Object commit-limit L2 headroom coordination (`37.50 GiB` Full L2 / `5,356` slots + `512 MiB` Engram with zero OOM), clean disjoint 24-prompt Japanese & RRF-hybrid `STRP v1` profile calibration with auto-discovery (`learned -> ja-v1 -> init`) and Gear-1 accepted-path L1 promotion unlock, `Ds4TreeGearController` cold-L1 staleness decay + periodic Gear `1 -> 2` warm probing, zero-quant-error FP32 `1-SG WG=16 RPerSg=2` & Fused Gate+Up+SwiGLU (`M=2..8, N >= 1024`, `0 B` `bmg` spill), and zero-reprefill native Inline Thinking Budget Close (`--max-think-tokens` / `--max-think-frac` / HTTP `thinking_budget` & `reasoning_effort="low"`).**

Only **1 binary** is updated (`architec-ds4.exe` [`architec-ds4-1.19.0`, `6,848,512 B`]). All **12 untouched binaries** (`architec-launcher.exe`, `architec.exe`, `architec-q4.exe`, `architec-ds4-quant.exe`, `architec-ds4-vision.exe`, `architec-m5.exe`, `architec-mg.exe`, `architec-vision.exe`, `architec-dequant.exe`, `architec-device.exe`, `architec-gguf.exe`, `architec-plan.exe`) remain **0-line modified** and **1-byte SHA-256 identical** to `v1.18.0`. Zero lines changed in `engine/`, `include/`, `engine_q4/`, `include_q4/`, `own/q4/`, `engine_m5/`, `own/m5/`, `engine_mg/`, `include_mg/`, `own/mg/`, `own/launcher/`, `own/vision/`, or `own/runtime/eviction_guard_b70.hpp` (`generic-x86_64-v3`, `avx512_in_generic == 0`, `ContractionOff == 0`, `depends_on == 0`, `ocloc bmg` spill `0 B` across all `878` kernels, `CTest 69/69 x2 PASS`, `pytest 574 passed`, `dll_count == 0`, `20/20` zero-deps audit PASS).

### Added & Improved
- **XT-10A: Zero-VRAM-Steal DSpark & Win32 Job Object Full-L2 Guard (`own/ds4/kernels/dspark_draft_b70.hpp`, `engine_ds4/core/ds4_engine.hpp`, `engine_ds4/app/architec_ds4_main.cpp`, `config/architec-x.example.json`)**:
  - Added `--dspark-experts-tier auto|vram|host` (default `auto`: selects `host` on discrete GPUs with large offloaded packs) and `--dspark-host-staging 0|1` (empirical B70 winner: default `1`, Active-Only VRAM DMA Staging `~140 MiB` VRAM vs `3.26 GiB` Pinned Host USM). Reclaims **`3.13 GiB` VRAM** (`+464` target L1 slots: `2,659 -> 3,123` on B70) while cutting host-tier draft latency from `49.58 ms/r` (zero-copy) to **`13.23 ms/r`** (`8.49 tok/s` vs `8.12 tok/s` legacy VRAM, `+4.6%`).
  - Added Win32 `QueryInformationJobObject` + `GetProcessMemoryInfo` commit headroom capping so Direct Pinned L2 automatically yields excess slabs to `0 B`-commit `PAGE_READONLY` file mapping under Windows Job Objects (enabling Full L2 `37.50 GiB` / `5,356` slots + `512 MiB` Engram cleanly with `>= 6.18 GiB` free physical RAM).
- **XT-10B: Clean Disjoint Japanese & RRF-Hybrid `STRP v1` Calibration & Gear-1 L1 Promotion (`tools/calibrate_ds4_ja_profile.py`, `own/ds4/memory/ds4_arena_source.hpp`, `own/ds4/memory/ds4_tree_spec.hpp`, `tools/package_release.py`)**:
  - Added `tools/calibrate_ds4_ja_profile.py` (24 clean synthetic prompts across 5 domains with optional Reciprocal Rank Fusion `--base-profile` / `--blend-ja-weight` / `--blend-k` blending against `expert-profile-init.bin`) and bundled it into the Windows binary release ZIP.
  - Added automatic `STRP v1` profile discovery (`expert-profile-learned.bin -> expert-profile-ja-v1.bin -> expert-profile-init.bin`) and unlocked Gear-1 accepted-path L1 promotion (`demoted_l1_guard = (gear_ == 0u)`).
- **XT-10C: `Ds4TreeGearController` Cold-L1 Recovery (`own/ds4/memory/ds4_tree_spec.hpp`, `tests/archi_ds4_math_test.cpp`)**:
  - Added per-round staleness decay on unobserved gears (`stale_cycle_decay=0.08`, `stale_emitted_decay=0.05`) and periodic Gear `1 -> 2` warm probing (`gear1_probe_interval=12`, `min_alpha=0.50`) with fresh-measurement re-anchoring so warmed L1 sessions recover rapidly into Gear 2/3. Preserved Gear-1 `M <= 4` Lean Mini-Tree as opt-in Kill-Switch `--gear1-minitree 1` (default `0` per B70 empirical winner: `11.87` vs `11.37 tok/s`).
- **XT-10D: Zero-Quant-Error FP32 `1-SG WG=16 RPerSg=2` & Fused Gate+Up+SwiGLU (`own/ds4/kernels/{ds4_verify_dp4a_b70,ds4_router_moe_b70}.hpp`, `engine_ds4/app/architec_ds4_main.cpp`)**:
  - Added `Ds4VerifyFp32Sg16R2ZeroBarrierKernel` (`RPerSg=2`, default ON, Kill-Switch `--ds4-verify-fp32-r2 0`), `Ds4FusedGateUpSwigluFp32Sg16ZeroBarrierKernel` (`M=2..8, N >= 1024`, exact P0-4 SwiGLU), `launch_ds4_matmul` `N >= 1024` dispatch, `launch_grouped_ds4_gemv` `T=7..8`, and `--selftest` Test 23c (`0 B` register spill on `bmg`).
- **XT-10E: Zero-Reprefill Native Inline Thinking Budget Close (`engine_ds4/app/{ds4_sampler.hpp,architec_ds4_main.cpp}`, `engine_ds4/core/ds4_engine.hpp`, `own/serve/{engine_ipc,server}.py`, `tests/test_ds4_xt10.py`)**:
  - Added `--max-think-tokens`, `--max-think-frac`, `--think-start-id`, `--think-end-id`, `--think-close-ids`, IPC `SET_OPT think_budget` / `GEN` inline-think fields, and `own/serve` `deepseek41` wiring (`thinking_budget`, `reasoning_budget_tokens`, `reasoning_effort="low"`, `max_think_frac`).
- **Verified Desktop B70 Performance & Quality (`architec-ds4-1.19.0`)**:
  - Pure-Japanese 4-task suite (Thinking OFF, Dynamic L1): **`13.19 tok/s`** mean (`12.03–14.12`, Full L2 pure-JA, **`+24.4%`** vs `v1.18.0` `10.60`), **`12.73 tok/s`** mean (`11.37–13.45`, Full L2 RRF hybrid; C++ `12.49` / JSON `13.72 tok/s`), and **`12.31 tok/s`** at identical 16 GiB L2 (**`+16.1%`**; Fixed L1 `9.08 -> 11.11 tok/s`, **`+22.4%`**).
  - Thinking ON 512 tok (`think_budget=224` / `reasoning_effort="low"`): **`4/4` all closed & answered in Japanese** at **`10.60 tok/s`** (Full L2, **`+25.7%`** vs `v1.18.0` `8.43` where 3/4 had `0` content tokens) / `9.46 tok/s` (16 GiB L2).
  - Strict Greedy Parity (DSpark OFF vs XT-10 ON): **`640/640` (100.0% EXACT)**. HTTP E2E: `role: "developer"` PASS, Thinking ON `4/4`, Tool Calling `8/8`, Strict JSON `6/6`, Pure-CPU Vision `3/3`.

## [1.18.0] - 2026-12-24

**Phase Fleet-258V/B70 final integration release (1-launcher-only update; all 12 inference/Vision/utility binaries frozen 1-byte SHA-256 identical to `v1.17.1`): establishes the 258V 32 GB UMA dual-flagship experience (`ArcHitecture-S` + `ArcHitecture-MG` `GSQ-RCO-IQ3_XXS`), delivers 6 clean canonical `config/*.example.json` templates with zero local machine paths, verifies live 258V `MG (Text + On-Demand Vision) <-> S (zero env) <-> MG` continuous hot-switching, and completely updates the official bilingual documentation suite (`BENCHMARKS`, `ARCHITECTURE`, `CLI`, `GUI`, `README`) to `v1.18.0` with verified primary measurements across all 5 inference engines.**

Only **1 binary** is updated (`architec-launcher.exe`). All **12 inference, Vision, and utility binaries** (`architec.exe`, `architec-q4.exe`, `architec-ds4.exe` [`architec-ds4-1.16.3`], `architec-ds4-quant.exe`, `architec-m5.exe` [`architec-m5-1.17.0`], `architec-mg.exe` [`architec-mg-1.16.4`], `architec-vision.exe`, `architec-ds4-vision.exe`, `architec-dequant.exe`, `architec-device.exe`, `architec-gguf.exe`, `architec-plan.exe`) remain **0-line modified** and **1-byte SHA-256 identical** to `v1.17.1` (`generic-x86_64-v3`, `avx512_in_generic == 0`, `static_dxgi == False`, `dll_count == 0`, `20/20` zero-deps audit PASS).

### Added & Improved
- **Win32 GUI Launcher 258V Dual-Flagship Polish (`own/launcher/{launcher_config,env_detector,launcher_ui}.hpp`, `tests/archi_launcher_test.cpp`, `tests/archi_mg_launcher_test.cpp`)**:
  - Updated `FactoryProfileKind::MG` labels (JA & EN) to clearly advertise 32 GB VRAM & UMA support (`MG: ArcHitecture-MG (Muse Glimmer 1.5 30B + ViT-G/14 / 32GB VRAM・UMA対応)`).
  - Aligned the cold-path DFlash fallback filename to `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`.
  - Added UMA-cap-aware default context sizing for `MG`: `16384` when `prefer_uma_compact` and `SharedSystemMemory < 22.0 GiB` (default 18 GB cap), and `32768` on 24 GB expanded UMA (`>= 22.0 GiB`) or discrete GPUs.
  - Added `format_uma_dual_flagship_guide_ja()` and updated 32 GB UMA hardware diagnosis summary to guide users on the dual-flagship `S` (all-resident fast text) + `MG` (`GSQ-RCO-IQ3_XXS` multimodal Vision) setup; generalized `discover_config_profiles()` low-priority ranking across all `*.example.json` templates.
- **Canonical `config/*.example.json` Suite & Packaging (`config/`, `tools/package_release.py`, `tests/test_release_tools.py`)**:
  - Updated `config/architec.example.json` (`--mtp-adaptive-window auto`) and `config/architec-m5.example.json` (`--m5-gear-policy dynamic`, `--eviction-guard`), and added `config/architec-x.example.json`, `config/architec-mg.example.json`, `config/architec-258v-s-24gb.example.json` (zero manual env vars), and `config/architec-258v-mg-iq3xxs.example.json` (258V UMA `IQ3_XXS` + on-demand Vision). Sanitized legacy `config/prod-architec-mg-v1150.json` to relative paths and updated `package_release.py` to bundle all 6 canonical templates.
- **Comprehensive `v1.18.0` Official Bilingual Documentation Overhaul (`docs/{BENCHMARKS,ARCHITECTURE,CLI,GUI}.{ja.md,md}`, `README.{ja.md,md}`)**:
  - Upgraded `docs/BENCHMARKS.{ja.md,md}` from `v1.11.0` to `v1.18.0`: added full-fleet `§2.0` summary table, `§3.3` (`H` `partial_resident_cold` `+33.60%` to `80.88 tok/s`), `§5.2` (`F` `dgpu_all_resident` `142.05 tok/s`), `§7.3` (`S` 258V 24 GB `exec_res_` `22.50 tok/s` & 4-layer RAM guard `17.47–18.48 tok/s`), `§7.5` (`M5` Phase M5-XT `82.32` / `74.12` / `66.00 tok/s`, Greedy `52/52`), `§7.6` (`MG` Phase MG-6/6.1 B70 `IQ3_XXS` `79.21 tok/s` & 258V UMA `11.79 GiB` / `17.83 tok/s`), and new **`§7.7 ArcHitecture-X`** (748B Phase XT-9 Zero-Scratch XMX `-172 MiB`, FP32 SG16 `320/320`, 4-Gear `480/480`, 5120d CVec, `role: "developer"`).
  - Upgraded `docs/ARCHITECTURE.{ja.md,md}` and `docs/CLI.{ja.md,md}` from `v1.14.0` to `v1.18.0`, and synchronized `docs/GUI.{ja.md,md}` and `README.{ja.md,md}` to all 13 binaries, 7 factory profiles, unified 5-engine `EvictionGuard`, and 258V dual-flagship operation.

## [1.17.1] - 2026-12-23

**Phase Q-UMA & Gear plus DS4/M5 Launcher CLI sanitation and OpenAI `developer` role support (3-binary update: `architec.exe`, `architec-q4.exe`, `architec-launcher.exe`, plus `own/serve/`): adds dynamic DXGI shared GPU memory cap auto-detection and 4-layer UMA RAM safety guards for Core Ultra 200V / Arc 140V 32 GB UMA laptops, residency-aware 3-profile MTP adaptive window hysteresis across `ArcHitecture-H` (`60.54 -> 80.88 tok/s`, `+33.60%` weighted on Arc Pro B70), `ArcHitecture-F` (`139.62 -> 142.05 tok/s`, `+1.74%`), and `ArcHitecture-S` (up to `22.50 tok/s` all-resident `10,240/10,240` `exec_res_` with zero manual env vars, `+114%–+126%` safe partial fallback), UMA `GSQ-RCO-IQ3_XXS` auto-priority and shared GPU cap diagnostics in the native Windows GUI launcher, complete stripping of H-only conversation-cache flags on `X`/`M5` profile switches, and full OpenAI `role: "developer"` support across DS4.1 and ChatML codecs — while keeping all 10 other binaries 0-line modified and 1-byte SHA-256 identical to `v1.17.0`.**

Only **3 binaries** are updated (`architec.exe`, `architec-q4.exe`, `architec-launcher.exe`) alongside `own/serve/` codec updates. All **10 untouched binaries** (`architec-ds4.exe` [`architec-ds4-1.16.3`], `architec-ds4-quant.exe`, `architec-m5.exe` [`architec-m5-1.17.0`], `architec-mg.exe` [`architec-mg-1.16.4`], `architec-vision.exe`, `architec-ds4-vision.exe`, `architec-dequant.exe`, `architec-device.exe`, `architec-gguf.exe`, `architec-plan.exe`) remain **0-line modified** and **1-byte SHA-256 identical** to `v1.17.0`. Zero lines changed in `CMakeLists.txt`, `engine/`, `include/`, `engine_q4/`, `include_q4/`, `engine_ds4/`, `own/ds4/`, `engine_m5/`, `own/m5/`, `engine_mg/`, `include_mg/`, `own/mg/`, `own/vision/`, or `own/runtime/eviction_guard_b70.hpp` (`generic-x86_64-v3`, `avx512_in_generic == 0`, zero static `dxgi.dll` PE import, `architec.exe` / `architec-q4.exe` embedded SPIR-V 1-byte identical to `v1.17.0`, `dll_count == 0`, `20/20` zero-deps audit PASS).

### Added & Improved
- **Dynamic DXGI Shared GPU Cap Auto-Detection & 4-Layer UMA RAM Safety Guards (`own/q4/runtime/q4_uma_policy_q4.hpp`, `own/runtime/verify_ext_b70.hpp`, `own/q4/runtime/{startup_init,xcache_init,generate_tail,serve_subsystem,cli_exec,serve_request}_driver_b70.hpp`, `own/q4/memory/native_weights_driver_q4.hpp`, `own/memory/native_{dense_plan,weights_driver}_b70.hpp`)**:
  - Dynamically probes `DXGI_ADAPTER_DESC1::SharedSystemMemory` and `IDXGIAdapter3::QueryVideoMemoryInfo` (`LOCAL` / `NON_LOCAL`) via `LoadLibraryW(L"dxgi.dll")` + `GetProcAddress("CreateDXGIFactory1")` (zero static PE import), automatically enabling `ARCHI_HC_Q8` on UMA (`+0.62 GiB` BF16 HC side projections reclaimed into expert cache) and firing `10,240/10,240` zero-doorbell single-graph `exec_res_[T]` with `L2 = 0` and `uma_l1_hotswap = off` when 24 GB shared cap (`>= 22.5 GiB`) and strict free RAM margins are satisfied.
  - Added 4-layer UMA RAM safety guards to eliminate virtual-memory exhaustion freezes on 32 GB UMA laptops: (1) partial-resident segmented graph fallback raises `graph_reserve(W=4)` to `3,072 MiB` and caps strictly at legacy `total_phys/2 + 1024 MiB` (`dxgi=0`); (2) all-resident unlock requires strict `16.25 GiB + mtp_bind + 3,072 MiB` (`os_reserve 2,048 + graph_reserve 1,024`) free physical RAM immediately before expert cache allocation (with a 1-line diagnostic reporting remaining MiB needed on partial fallback); (3) 3-tier runtime guards for startup hard stop (`avail_phys < 3.0 GiB`), pre-graph-capture window degrade (`window_fits` blocks uncaptured `T > 1` when `avail_phys < 2.0 GiB`), and in-decode RAM pressure relief (`< 1.5 GiB` drops L2 cache, `< 768 MiB` safely aborts with `finish="oom_guard"`).
  - Verified on Core Ultra 7 258V / Arc 140V (32 GB UMA, 24 GB cap, zero manual env vars): `10,240/10,240` `exec_res_[4,2,1,3]` all-resident reaches **`22.50 tok/s`** (`+14.97%` vs `off` `19.57 tok/s`), and safe partial fallback under desktop load reaches **`17.47–18.48 tok/s`** (`7,025–7,413` slots, **`+114%–+126%`** vs `v1.17.0` default `8.17 tok/s`) while maintaining `>= 3.11 GiB` minimum free physical RAM with zero freezes (`archi_q4_uma_test 172/172 PASS`).
- **Residency-Aware 3-Profile MTP Adaptive Window Hysteresis (`own/q4/runtime/mtp_adaptive_q4.hpp`, `own/runtime/{cli_options,cli_exec_driver,serve_request_driver}_b70.hpp`, `own/q4/runtime/{cli_exec_driver,serve_request_driver}_b70.hpp`)**:
  - Upgraded `Auto` adaptive window resolution into 3 residency-aware profiles: `uma_all_resident`, `dgpu_all_resident` (`b70_early_break` default ON for `ArcHitecture-F` / `F-loop`), and `partial_resident_cold` (Stage 1 early-break + Stage 2 verify-window trimming + asymmetric accept/reject & `cold_wait_ratio` hysteresis).
  - Wired `--mtp-adaptive-window auto|on|off|b70` (default `auto`, kill-switch `ARCHI_MTP_ADAPTIVE_WINDOW=0`) into `ArcHitecture-H` (`architec.exe`) while preserving committed-only `ver.add_routing(..., a + 1)` and exact MTP-OFF deterministic parity (`2/2` exact match vs `v1.17.0`).
  - Real Arc Pro B70 gains: `ArcHitecture-H` (397B `UD-IQ4_XS`, 9,332 L1 slots) weighted decode **`60.54 -> 80.88 tok/s`** (**`+33.60%`** vs `v1.17.0`, **`+27.77%`** vs `--mtp-adaptive-window off` `63.30 tok/s`, reducing cold CPU-pool occupancy from `49%` to `30%`); `ArcHitecture-F` (35B `UD-Q4_K_XL`, `10,240/10,240` all-resident) weighted decode **`139.62 -> 142.05 tok/s`** (**`+1.74%`** vs `v1.17.0`).
- **Native Windows GUI Launcher UMA Priority & Shared GPU Cap Diagnostics (`own/launcher/{launcher_config,env_detector,launcher_ui}.hpp`)**:
  - Updated `find_mg_gguf_in_dir()` to prioritize `GSQ-RCO-IQ3_XXS` (`9.24 GiB`) automatically on UMA systems with `<= 36 GiB` physical RAM while keeping `UD-Q4_K_XL` priority on `>= 24 GiB` discrete GPUs.
  - Added DXGI `SharedSystemMemory` display (`24.0 GiB (All-Resident Ready)` vs default `15.8 GiB`) and non-blocking guidance warnings when selecting `ArcHitecture-S` all-resident or large MG models under `< 22.0 GiB` shared GPU cap (`archi_launcher_test 1,013/1,013 PASS`).

### Fixed
- **DS4/M5 Launcher CLI Flag Sanitation & OpenAI `role: "developer"` Compatibility (`own/launcher/launcher_config.hpp`, `own/serve/{ds41_codec,chat_codec,lang_guard,structured_output}.py`, `own/serve/test_ds41_codec.py`, `tests/archi_ds4_launcher_test.cpp`)**:
  - Stripped all `ArcHitecture-H`-only conversation-cache flags (`--conversation-cache-*`, `--prompt-cache-*`) when switching to `ArcHitecture-X` (DS4) or `ArcHitecture-M5`, and restored missing DS4 default arguments cleanly (`archi_ds4_launcher_test 835/835 PASS`).
  - Added OpenAI `role: "developer"` support across DS4.1 (`ds41_codec.py`), ChatML (`chat_codec.py`), Japanese Language Guard (`lang_guard.py`), and structured outputs (`structured_output.py`), with regression coverage in `own/serve/test_ds41_codec.py`.

## [1.17.0] - 2026-12-23

**Phase M5-XT single-binary release for `ArcHitecture-M5` (`architec-m5.exe`, `architec-m5-1.17.0`): completes `EvictionGuard` integration across all 5 inference engines, eliminates permanent FP8 XMX prefill weight scratch (`w_bf16 = 0 B`, `+4.0%–+5.5%` Prefill throughput, `L1 +1` slot, `kl16 = 0.000000`), upgrades `W=2..5` Verify GEMV to 0-ULP `1-SG WG=16 RPerSg=2` with committed-only `dynamic_l1` tracking, and introduces B70-calibrated 4-Gear asymmetric cycle-ratio hysteresis (`M5SpecController`: `+11.80%` mean across 8 conditions up to `82.32 tok/s` `ja_prose`, `+26.21%` to `74.12 tok/s` Creative `T=0.85` CVec v4 ON, `52/52` lossless Greedy parity) — while keeping all 12 other binaries 0-line modified and 1-byte SHA-256 identical to `v1.16.4`.**

Only **1 binary** is updated (`architec-m5.exe` [`architec-m5-1.17.0`]). All **12 untouched binaries** (`architec.exe`, `architec-q4.exe`, `architec-ds4.exe` [`architec-ds4-1.16.3`], `architec-ds4-quant.exe`, `architec-mg.exe` [`architec-mg-1.16.4`], `architec-vision.exe`, `architec-ds4-vision.exe`, `architec-launcher.exe`, `architec-dequant.exe`, `architec-device.exe`, `architec-gguf.exe`, `architec-plan.exe`) remain **0-line modified** and **1-byte SHA-256 identical** to `v1.16.4`. Zero lines changed in `CMakeLists.txt`, `own/runtime/eviction_guard_b70.hpp`, `engine/`, `include/`, `engine_q4/`, `include_q4/`, `engine_ds4/`, `own/ds4/`, `engine_mg/`, `include_mg/`, `own/mg/`, `own/vision/`, `own/kernels/`, `own/launcher/`, or `own/serve/` (`generic-x86_64-v3`, `avx512_in_generic == 0`, `ContractionOff == 0`, `NoContraction == 0`, `depends_on == 0`, `ocloc` spill `bmg/lnl == 0 B`, `dll_count == 0`, `20/20` zero-deps audit PASS).

### Added & Improved
- **Full `EvictionGuard` Safety Unification (`engine_m5/core/m5_engine.hpp`, `engine_m5/app/architec_m5_main.cpp`)**:
  - Wired unmodified `own/runtime/eviction_guard_b70.hpp` into `M5Engine` (`disable_console_quick_edit()`, `64 B` device touch buffer `d_touch_buf_`, `progress_beats_`, `engine_busy_`, `ScopedRequestGuard`, Stage-1 clean WorkingSet trim, Trigger-2 emergency trim & `0xE000004D` lock-free diagnostic).
  - Added `--eviction-guard on|off` / `--no-eviction-guard` CLI flags (default `on`), `run_eviction_guard_selftest()` inside `architec-m5.exe --selftest` (`RC == 0`), `"eviction_guard"` / `"vram_free_min_mib"` / `"xmx_w_bf16_bytes"` / `"gear_rounds"` reporting in `--serve` `INFO` / `READY` JSON / `GET_STATS` / completion logs, and safe `std::shared_ptr` stdin reader detach on `QUIT` for immediate `< 2 s` clean shutdown.
  - Bumped M5 engine version string to `architec-m5-1.17.0` (`ARCHI_CORE_VERSION` stays `architec-core-1.14.0` so all 12 sibling binaries stay 1-byte SHA-256 identical).
- **Zero-Weight-Scratch On-the-Fly Per-Row FP8 XMX Prefill (`own/m5/kernels/wide_residual_m5_b70.hpp`, `engine_m5/core/m5_engine.hpp`)**:
  - Abolished `xmx_scratch_.w_bf16` (`4.00 MiB` -> **`0 B`**) and the multi-strip `Fp8ToBf16FlatKernel` -> `launch_gemm` -> `RescaleColsKernel` pipeline (up to 66 launches/projection).
  - Implemented single-kernel `Fp8RowOnTheFlyXmxGemmKernel` (`<32,64,64,128>` `GRF-128` for small `T`/`N`, `<64,128,64,256>` `GRF-256` for large `T`) with 128-WI coalesced `uint4` loads, pure-ALU `fast_fp8_e4m3_to_bf16`, zero-bank-conflict SLM (`LDN = WN + 8`), and ping-pong `slm_w`-reusing epilogue fusing `row_scales[gn]` and `accumulate`.
  - Real Arc Pro B70 Prefill gains (`v1.16.4` -> `v1.17.0`): `T=512` `627.11 -> 661.54 tok/s` (`+5.49%`, best `665.98`), `T=1024` `621.60 -> 647.77 tok/s` (`+4.21%`, best `656.33`), `T=4096` `550.82 -> 572.78 tok/s` (`+3.99%`, best `575.19`), `+1` auto L1 expert slot (`8,037 -> 8,038`), `+31 MiB` free VRAM, and `kl16 = 0.000000` (100% Top-1 exact match on `ja_prose` and `long_qa`).
- **Committed-Only `dynamic_l1` & Zero-ULP `1-SG WG=16 RPerSg=2` Verify GEMV (`engine_m5/core/m5_engine.hpp`, `own/m5/kernels/wide_residual_m5_b70.hpp`)**:
  - Disabled pre-verification counting of all `W` tokens during `verify_multi_logits == true` and added `observe_committed_verify_routing()` to record only the `n_committed` accepted tokens from `h_pin_verify_sync_slots_` (Verify Graph) or saved Eager routing IDs, eliminating rejected-draft L1 pollution.
  - Promoted `Fp8RowGemvMultiRowKernel<NC, 2>` (`1-SG WG=16, RPerSg=2`) as default for `NC in [2..5]` after verifying 0-ULP bit-exact parity (`exact_vs_mode0 = true`) and `-3.6%` to `-8.2%` Verify Graph latency reduction (`+5.8%` to `+7.0%` `tok/s`) across `W=2..5` on Arc Pro B70.
- **B70-Calibrated 4-Gear Asymmetric Hysteresis (`own/m5/runtime/m5_spec_drafter.hpp`, `engine_m5/core/m5_engine.hpp`, `engine_m5/app/architec_m5_main.cpp`)**:
  - Implemented `M5SpecController` 4-Gear asymmetric hysteresis (Gear 0 `T=1`, Gear 1 `K=1/W=2`, Gear 2 `K=2/W=3`, Gear 3 `K=3/W=4` or `W=5` on LOOK 5-gram) calibrated to real B70 cycle ratios (`r_2=0.90`, `r_3=1.06`, `r_4=1.50`, `r_5=1.45`, `r_mtp=0.103`), cumulative survival probability gates (`q_cum`), high-Cold-MoE penalties, and LOOK 3-gram capping under heavy Cold MoE load to avoid the `W=4` Cold MoE cliff.
  - Added `--m5-gear-policy dynamic|legacy` (default `dynamic`; `legacy` preserves `v1.16.4` behavior), `--serve` `SET_OPT m5_gear_policy=...` runtime switching, and `gear_rounds[4]` telemetry.
  - Real Arc Pro B70 95B-A7B Decode gains (`dmtp_look` hybrid, `legacy` -> `dynamic`, 8/8 wins with 0 regressions): 8-condition mean **`59.04 -> 66.00 tok/s`** (**`+11.80%`**, `1.96x` vs `off` `33.72`), `cvec_off/ja_prose` **`64.42 -> 82.32 tok/s`** (**`+27.77%`**, `2.72x` vs `off`), `cvec_on/ja_prose` **`54.57 -> 64.58 tok/s`** (`+18.33%`), `cvec_on/tool_json` **`58.04 -> 66.08 tok/s`** (`+13.84%`), `Creative T=0.85` (CVec v4 ON) **`58.73 -> 74.12 tok/s`** (**`+26.21%`**, `2.11x` vs `off`), `len256/py_code` **`50.45 -> 60.28 tok/s`** (`+19.50%`), `pf4k` **`51.61 -> 58.18 tok/s`** (`+12.73%`), and **`52/52` (`44/44` dynamic + `8/8` legacy, `100.0%`)** 0-mismatch lossless Greedy parity.

## [1.16.4] - 2026-12-23

**Phase MG-6 & MG-6.1 single-binary release for `ArcHitecture-MG` (`architec-mg.exe`, `architec-mg-1.16.4`): adds 100% pure-MIT zero-scratch Xe2 SYCL support for all 11 additional GSQ-RCO quantization types (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `IQ4_NL`, `Q2_0 [64e/18B]`, `Q2_K`, `Q3_K`, plus `Q6_K` DFlash drafter XMX), SLM codebook preloading & zero-bank-conflict `KC=128 GRF-128` XMX Verify/Prefill kernels (up to 2.08× faster on Arc Pro B70 and 2.42× faster 4K Prefill on Core Ultra 7 258V), and 32 GB UMA double-residency elimination (~9.2 GiB RAM saved) with on-demand Vision loading — while keeping all 12 other binaries 0-line modified and 1-byte SHA-256 identical to `v1.16.3`.**

Only **1 binary** is updated (`architec-mg.exe` [`architec-mg-1.16.4`]). All **12 untouched binaries** (`architec.exe`, `architec-q4.exe`, `architec-ds4.exe` [`architec-ds4-1.16.3`], `architec-ds4-quant.exe`, `architec-m5.exe`, `architec-vision.exe`, `architec-ds4-vision.exe`, `architec-launcher.exe`, `architec-dequant.exe`, `architec-device.exe`, `architec-gguf.exe`, `architec-plan.exe`) remain **0-line modified** and **1-byte SHA-256 identical** to `v1.16.3`. Zero lines changed in `engine/`, `include/`, `engine_q4/`, `include_q4/`, `engine_ds4/`, `own/ds4/`, `engine_m5/`, `own/m5/`, `own/vision/`, `own/runtime/eviction_guard_b70.hpp`, `own/kernels/`, or `own/launcher/` (`generic-x86_64-v3`, `avx512_in_generic == 0`, `ContractionOff == 0`, `NoContraction == 0`, `depends_on == 0`, `spill_mem_used == 0 B` across all 489 kernels on both `bmg` & `lnl`, `dll_count == 0`, `20/20` zero-deps audit PASS).

### Added
- **Pure-MIT GSQ-RCO All-Quantization Support (`include_mg/architec_mg/mg_gguf_loader.hpp`, `engine_mg/kernels/mg_iq_kernels.hpp`, `engine_mg/kernels/mg_quant_kernels.hpp`, `engine_mg/core/mg_engine.hpp`, `tests/archi_mg_gsq_rco_quant_test.cpp`)**:
  - Added full GGUF v3 loader, CPU F32 reference dequantizers, and zero-scratch Xe2 SYCL kernels for `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` (`IQ3_XXS`, `IQ3_S`, `IQ2_S`, `IQ2_XS`), covering `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `IQ4_NL`, `Q2_0` (64-element/18-byte `block_q2_0_64`), `Q2_K`, `Q3_K`, `Q4_K`, `Q6_K`, and `Q8_0` with `bf16_scratch_bytes == 0 B`.
  - Added homogeneous `Q8_0 + Q8_0` pair fusion (`wk + wv`, all 52 layers) and WG-partitioned heterogeneous `T=1` pair fusion (`ARCHI_MG_MIXED_PAIR=1` default ON, `=0` kill-switch, small-`N` `IQ4_XS` guard).
  - Added `archi_mg_gsq_rco_quant_test` (`224/224 PASS` across all 15 quantization types, `M=1/5/8/16/64/512`, `d_active_m` tail masking, large-`N` 4-row sharing, and UMA partial-mmap 0-ULP token embedding lookup parity).
- **Core Ultra 7 258V (32 GB LPDDR5X UMA) Memory & Thermal Optimization (`include_mg/architec_mg/mg_gguf_loader.hpp`, `engine_mg/core/mg_engine.hpp`, `engine_mg/core/mg_dflash_drafter.hpp`, `engine_mg/vision/mg_vision_encoder.hpp`, `engine_mg/app/architec_mg_main.cpp`)**:
  - Eliminates ~9.2 GiB UMA double residency on integrated GPUs (`is_integrated_gpu_`, kill-switch `ARCHI_MG_UMA_DISABLE=1`) by unmapping full-file GGUF views after `sycl::malloc_device` weight upload and re-mapping only the 64 KiB-aligned `token_embd.weight` window (`2.50 GiB`), plus closing the DFlash drafter host mmap (`0 B` host residual). Total loaded RAM on 258V stays at ~`11.8–12.1 GiB` (fits comfortably inside both 18 GB default and 24 GB extended shared GPU memory limits).
  - Auto-selects `prefill_chunk = 512` on integrated GPUs (preserving `1024` on discrete Arc Pro B70) and defaults `--mmproj` Vision to on-demand GPU loading (`--vision-ondemand` / `--vision-resident` override) so idle Vision VRAM remains `0 B`.

### Performance
- **Phase MG-6.1 IQ Kernel Overhaul (`engine_mg/kernels/mg_iq_kernels.hpp`, `engine_mg/core/mg_dflash_drafter.hpp`, `engine_mg/core/mg_engine.hpp`)**:
  - Eliminated 100% of global memory LUT random gathers via 2-instruction `popcount` odd-parity sign ALU (`ksigns_iq2xs`), register SWAR `bitselect` LUT (`kvalues_iq4nl`), and work-group-start SLM codebook preloading (`1–8 KiB`).
  - Overhauled `MgIqVnniXmxKernel` with zero-bank-conflict SLM layouts (`B_SUB_U32 = 8*WN+4`, `WS_STRIDE = WN+4`) and `KC=128` `GRF-128` 3-tier tiles (`8x64 WG=64` for `T<=8`, `16x64 WG=128` 2D Shared-B for `T=9..16`, `64x64 GRF-128` / `64x128 GRF-256` for `T>=17`), achieving `0 B` register spill across all 489 kernels on both `bmg` and `lnl`.
  - Wired zero-scratch `Q6_K` XMX (`MgDecSlm<14>`) into `MgDFlashDrafter` so the 4 `Q6_K` tensors in `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` execute in a single XMX pass instead of falling back to 16× `T=1` loops, cutting `K=15` draft latency by `-60.8%` on B70 (`35.08 -> 13.74 ms`) and `-62.0%` on 258V (`~239.0 -> 90.81 ms`).
  - Removed unused `mmvq_b70.hpp` instantiations from `architec-mg.exe`, shrinking Desktop embedded SPIR-V from `9,349,276 B (1,803 entries)` to **`2,405,600 B (175 entries)`** (`-74.3% / -90.3%`) and binary size from `12.06 MB` to `4.37 MB`.
  - Real 30B `GSQ-RCO-IQ3_XXS` speedups (with 100% Greedy parity across all gears & zero regression on `UD-Q4_K_XL`):
    - **Arc Pro B70**: `M=8 / M=16` Verify `208.33 / 243.08 ms -> 117.15 / 118.38 ms` (`-43.8% / -51.3%`), W2 Pure Algorithm Code `38.01 -> 79.21 tok/s` (`+108.4%`), W1 Tool JSON `22.28 -> 44.67 tok/s` (`+100.5%`), W3 Coding Python `13.38 -> 23.48 tok/s` (`+75.5%`), W4 Japanese `T=1.0` `12.98 -> 15.83 tok/s` (`+22.0%`, `g3=0`).
    - **Core Ultra 7 258V (32 GB UMA, PL1 17W)**: 4K Prefill `21.40 -> 51.80 tok/s` (`+142.1%`), `M=1` `2.965 -> 3.526 tok/s` (`+18.9%`), W2 Pure Algorithm Code `9.74 -> 17.83 tok/s` (`+83.1%`), W1 Tool JSON `6.96 -> 9.57 tok/s` (`+37.5%`), W3 Coding Python `4.03 -> 5.48 tok/s` (`+36.0%`), W4 Japanese `T=1.0` `3.29 -> 4.07 tok/s` (`+23.7%`, PL2 `4.52 tok/s`, `g3=0`).

## [1.16.3] - 2026-12-22

**Phase XT-9 release for `ArcHitecture-X` (`architec-ds4.exe`, `architec-ds4-1.16.3`) and native Windows GUI launcher (`architec-launcher.exe`): fixes GUI ControlVector E2E calibration for 40L × 5120d Dual-Mode Rank-2 DS4 models (`H -> X` flag isolation, default pack asset auto-fill, 12.0 GiB L2 calibration budget, Check 1/2/3 PASS), eliminates 172.0 MiB of permanent XMX prefill weight scratch (auto-reclaimed into +22 L1 VRAM expert slots), introduces zero-quant-error FP32 `1-SG WG=16` Zero-WG-Barrier Verify kernels (`320/320` exact Greedy parity), and adds a B70-calibrated 4-Gear wall-clock cycle-ratio hysteresis controller (`Ds4TreeGearController`) with accepted-path-only L1 hit tracking — while keeping all 11 other binaries 0-line modified and 1-byte SHA-256 identical to `v1.16.2`.**

Only **2 binaries** are updated (`architec-ds4.exe` [`architec-ds4-1.16.3`] and `architec-launcher.exe`). All **11 untouched binaries** (`architec.exe`, `architec-q4.exe`, `architec-m5.exe`, `architec-mg.exe` [`architec-mg-1.16.2`], `architec-ds4-quant.exe`, `architec-vision.exe`, `architec-ds4-vision.exe`, `architec-dequant.exe`, `architec-device.exe`, `architec-gguf.exe`, `architec-plan.exe`) remain **0-line modified** and **1-byte SHA-256 identical** to `v1.16.2`. Zero lines changed in `engine/`, `include/`, `engine_q4/`, `include_q4/`, `engine_m5/`, `own/m5/`, `engine_mg/`, `own/mg/`, or `own/runtime/eviction_guard_b70.hpp` (`generic-x86_64-v3`, `avx512_in_generic == 0`, `ContractionOff == 0`, `NoContraction == 0`, `depends_on == 0`, `dll_count == 0`, `20/20` zero-deps audit PASS).

### Fixed
- **GUI & CLI `ArcHitecture-X` (DS4) ControlVector E2E calibration (`own/launcher/launcher_config.hpp`, `own/serve/cvec_calib_presets.py`, `tools/calibrate_cvec.py`, `tests/archi_ds4_launcher_test.cpp`, `tests/test_ds4_cvec_calib.py`)**:
  - Added dedicated `is_ds4_cfg` branch to `save_launcher_config()` so H/Q4/M5/MG-only flags (`--native`, `--ple-gguf`, `--kv`, `--mtp`, `--spec-min-p`, `--conversation-cache-mib`, `--prompt-cache-tail`, `conversation_save`) never leak into DS4 configs after switching `H -> X`.
  - Upgraded `build_cvec_calibrate_argv()` for DS4: auto-fills default pack/mirror/engram paths via `inspect_ds4_pack_assets()`, passes `--model-family ds4`, applies a host-RAM-safe default calibration budget (`--l2-gb 12.0`, `--engram-lru-mb 256`, `--no-l1-dynamic-promote`, `--no-dspark`, `--vram-reserve-gb 1.2`), suppresses `--native` / `--ple-gguf` (`!is_ds4 && !is_mg`), and validates `--expert-profile` dimensions `(40, 320)` with safe fallback to `<pack_dir>/expert-profile-init.bin`.
  - Registered `MODEL_CALIB_PROFILES["ds4"]` (`40L x 5120d`, `default_layers=(8, 33)`, `protocol="deepseek41"`, `dual_mode=True`, `target_rank=2`, `basis_mode="per-layer"`, `apply_target="block_end"`, `tap_rollout=0`) and guarded `tools/calibrate_cvec.py` against M5-only hooks and duplicate `--vram-reserve-*` flags during Check 3 smoke generation.
  - Verified E2E on Desktop Arc Pro B70 within the 12.0 GiB L2 budget with 0 `Unknown arg` and 0 OOM: full 64-pair / 40-anchor calibration passed Check 1 / Check 2 (`mean_Q_cv=1.0620`) / Check 3 (`word4=1.000`) and loaded/inferred cleanly under `architec-ds4.exe --serve --control-vector`.

### Added / Performance
- **Phase XT-9A — Zero-weight-scratch on-the-fly XMX Prefill (`own/ds4/kernels/ds4_xmx_gemm_b70.hpp`, `own/ds4/kernels/ds4_router_moe_b70.hpp`, `engine_ds4/core/ds4_engine.hpp`)**:
  - Eliminated the permanent `Ds4XmxScratch::w_f16` (160 MiB) global dequantization buffer via `T_chunk=256` streaming on-the-fly XMX tile dequantization (`Q6_K`, `Q5_K`, `Q8_0`, `MXFP4`, `IQ2_XXS`, `IQ1_S`, `Q4_0`, `F16`, `BF16`), reducing `Ds4XmxScratch` from `176.0 MiB` to **`4.00 MiB`** (**`-172.0 MiB`** permanent VRAM saved).
  - Reclaimed VRAM automatically increases auto L1 expert residency (`+22` slots to `2,607` L1 slots on 32 GiB Arc Pro B70) while achieving **`116.3–117.2 tok/s`** at `T=1024` Prefill (`64.4–65.3 tok/s` at `T=512`).
- **Phase XT-9B — Zero-quant-error FP32 `1-SG WG=16` Zero-WG-Barrier Verify kernels + opt-in `Q8_1` `dp4a` A/B path (`own/ds4/kernels/ds4_verify_dp4a_b70.hpp`, `own/ds4/kernels/dspark_draft_b70.hpp`, `engine_ds4/core/ds4_engine.hpp`)**:
  - Added zero-W-SLM `Q8_1` SoA INT8 `dp4a` (`1-SG WG=16` / `2D M-Split + Split-K P=4`, opt-in via `--ds4-verify-dp4a 1`) alongside zero-quant-error FP32 `1-SG WG=16` Zero-WG-Barrier Verify kernels (`--ds4-verify-fp32-sg16 1`, default ON for trunk large-N projections while retaining `dense_opt` for LM head).
  - Achieves **`320/320` (`100.0%`) exact `T=0.0` Greedy parity** (`eval_ja_en` `160/160` + `eval_cpp` `160/160`) while speeding up Verify (`eval_ja_en`: `+2.92%` to `+4.22%`, `-7.94` to `-11.26 ms/r`; `lm_ms_r` preserved at `2.62–2.87 ms/r`).
- **Phase XT-9C — B70-calibrated 4-Gear cycle-ratio hysteresis & accepted-path L1 tracking (`own/ds4/memory/ds4_tree_spec.hpp`, `own/ds4/memory/l1_hysteresis_policy.hpp`, `engine_ds4/core/ds4_engine.hpp`, `engine_ds4/app/architec_ds4_main.cpp`)**:
  - Implemented `Ds4TreeGearController` (4 gears: Gear 0 `M=1` bypass, Gear 1 `M=3..4`, Gear 2 `M=5..6`, Gear 3 `M=7..8` Full Hybrid Tree) calibrated to real B70 320-Expert MoE wall-clock cycle ratios (`r_g = T_g / T_1`) with asymmetric hysteresis (`--dspark-tree-gear-policy dynamic|legacy`, default `dynamic`).
  - Added accepted-path-only L1 session hit tracking (while unconditionally maintaining active-round `last_round` DMA overwrite protection) and exposed XT-9A/9B/9C runtime toggles and scratch telemetry in `--serve SET_OPT`.
  - Under fixed-L1 3-category evaluation (`eval_cpp`, `eval_json`, `eval_ja_en`), verified **`480/480` (`100.0%`) exact output invariance** with **`+5.57%`** on `eval_ja_en` (`8.79 -> 9.28 tok/s`, `-30.66 ms/r`), **`+3.70%`** on `eval_json` (`18.38 -> 19.06 tok/s`, `-17.35 ms/r`), and `+2.42%` 3-category mean speedup.

## [1.16.2] - 2026-12-22

**Patch release integrating `EvictionGuard` clean WorkingSet trimming & false-termination prevention for long-context Prefill (`29K-70K` + conversation cache park), lock-free stderr diagnostics on termination, and Windows engine exit-code preservation (`own/serve/engine_ipc.py`), rebuilding all 4 inference engines that include `own/runtime/eviction_guard_b70.hpp` (`architec.exe`, `architec-q4.exe`, `architec-ds4.exe`, `architec-mg.exe` [`architec-mg-1.16.2`]) with 1-byte identical embedded SYCL SPIR-V to `v1.16.1`, while keeping all 9 other binaries 0-line modified and 1-byte SHA-256 identical to `v1.16.1`.**

All 9 untouched binaries (`architec-m5.exe`, `architec-ds4-quant.exe`, `architec-vision.exe`, `architec-ds4-vision.exe`, `architec-launcher.exe`, `architec-dequant.exe`, `architec-device.exe`, `architec-gguf.exe`, `architec-plan.exe`) remain **0-line modified** and **1-byte SHA-256 identical** to `v1.16.1`. Zero lines changed in `CMakeLists.txt`, `engine/`, `include/`, `engine_q4/`, `include_q4/`, `engine_ds4/`, `engine_m5/`, `engine_mg/core/`, `engine_mg/kernels/`, `include_mg/`, `own/vision/`, or `own/launcher/` (only `engine_mg/app/architec_mg_main.cpp` version bumped to `architec-mg-1.16.2`). All 4 rebuilt engines retain **1-byte SHA-256 identical embedded SYCL SPIR-V** (`generic-x86_64-v3`, `avx512_in_generic == 0`, `dll_count == 0`, `20/20` zero-deps audit PASS).

### Fixed
- **`EvictionGuard` clean WorkingSet reclaim & lock-free diagnostics (`own/runtime/eviction_guard_b70.hpp`, `tests/archi_eviction_guard_test.cpp`)**:
  - **Stage 1 (`avail_phys < 2.5 GiB`)**: in addition to cold L2 `VirtualUnlock` release, invokes pure Win32 `SetProcessWorkingSetSizeEx(-1, -1, 0)` (no GPU API calls; preserves `VirtualLock`-pinned hot pages) to return unlocked clean file-mapped pages (e.g., `experts.bin` mapped during `29K-70K` Prefill + conversation cache park) to the OS Standby List before `avail_phys` drops into hard termination range.
  - **Trigger 2 (`avail_phys < 768 MiB`)**: when the pagefile remains healthy (`avail_pagefile >= 4 GiB`), performs a single cooldown-bypass emergency WorkingSet trim immediately before termination; if clean mapped pages are reclaimed and RAM recovers, execution continues uninterrupted, while unrecoverable VRAM-eviction OOM or pagefile exhaustion (`< 4 GiB`) still terminates immediately with `0xE000004D` to protect host stability.
  - **Lock-free termination diagnostic**: immediately before `TerminateProcess`, emits a single line via `WriteFile(STD_ERROR_HANDLE)` without heap allocation or CRT locks (`architec eviction_guard: TERMINATE reason=... code=0xE000004D proc_ws_mib=... avail_phys_mib=... avail_pf_mib=... stage1_yields=... ws_trims=... busy=...`).
  - Added 3 unit tests to `tests/archi_eviction_guard_test.cpp` (`15/15 PASS`).
- **Engine IPC Windows exit-code preservation (`own/serve/engine_ipc.py`, `own/serve/test_own_serve.py`)**:
  - Added `_exit_code_str()` and up to `1.5 s` `wait()` on stdout EOF instead of immediate `poll()`, preventing `engine exited (rc=None)` and explicitly reporting `0xE000004D (eviction_guard)` in `/metrics` `engine_failure`.
  - Added `TestEngineExitCodeFormatting` unit test suite in `own/serve/test_own_serve.py`.

## [1.16.1] - 2026-12-22

**Single-binary patch release for `ArcHitecture-MG` (`architec-mg.exe`, `architec-mg-1.16.1`): introduces Xe2 Phase MG-5.1 2D M-Split Shared-B `SGM=2 HALF128` (`M=16`, WG=64, 5 KiB SLM, GRF-128, 0 B spill) and 1-SG `WG=16 HALF128` Zero-WG-Barrier (`M=8`, tail-wave-free, 0 WG barriers) Q4_K kernels plus B70 `r_new=1.132-1.141` 4-Gear hysteresis recalibration (`Enter=4.50`, `Exit=4.45`, `FullStreak=2`) — lifting Pure Algorithm Code to `169.03 tok/s` `auto` / `176.01 tok/s` `k15` (`5.59x` vs `M=1`) and Tool Calling JSON to `97.11 tok/s` `auto` (`+10.1%` vs `v1.16.0`, `+59.1%` vs `v1.15.1`) / `98.28 tok/s` `k15` with `11/11` (`100%`) strict 0-ULP Greedy parity — while keeping all 12 other binaries 0-line modified and 1-byte SHA-256 identical to `v1.16.0`.**

All 12 untouched binaries (`architec.exe`, `architec-q4.exe`, `architec-ds4.exe`, `architec-ds4-quant.exe`, `architec-m5.exe`, `architec-vision.exe`, `architec-ds4-vision.exe`, `architec-launcher.exe`, `architec-dequant.exe`, `architec-device.exe`, `architec-gguf.exe`, `architec-plan.exe`) remain **0-line modified** and **1-byte SHA-256 identical** to `v1.16.0` (zero changes to `CMakeLists.txt`, `engine/`, `include/`, `engine_q4/`, `include_q4/`, `engine_ds4/`, `engine_m5/`, `own/runtime/`, `own/vision/`, or `own/launcher/`). Only `architec-mg.exe` (`architec-mg-1.16.1`) is rebuilt (`generic-x86_64-v3`, `avx512_in_generic == 0`, `dll_count == 0`, `20/20` zero-deps audit PASS).

### Improved
- **`ArcHitecture-MG` Phase MG-5.1 (`architec-mg-1.16.1`, `engine_mg/`, `include_mg/`, `own/mg/`)**:
  - Replaced medium-N (`rows_all <= 8,192`) `M=16` verify GEMM with a 2D M-Split Shared-B `SGM=2 HALF128` kernel (`WG=64`, `5 KiB` SLM, GRF-128, `0 B` register spill) and `M=8` verify GEMM with a 1-SG `WG=16 HALF128` Zero-WG-Barrier kernel (zero tail waves, `0` work-group barriers), reducing real 52-layer `M=16` Verify Graph latency from `55.87 -> 44.81 ms` (**`-19.8%`**), `M=8` Verify Graph from `40.86 -> 40.04 ms`, `K=15` Draft Graph from `9.55 -> 8.15-8.30 ms`, and `M=16 / M=8` cycle-time ratio `r_new` from `1.3765 -> 1.1322-1.1414`.
  - Recalibrated 4-Gear dynamic switching thresholds for `r_new = 1.132-1.141` (`Enter=4.50`, `Exit=4.45`, `FullStreak=2u`) and expanded unit test coverage in `tests/archi_mg_dflash_test.cpp` (`131/131` 0-ULP PASS).
  - Verified Arc Pro B70 32 GB results:
    - **Pure Algorithm Code (`200 tok`, `T=0.0`)**: `auto` **`169.03 tok/s`** (floor `168.99`), fixed `k15` **`176.01 tok/s`** (**`5.59x`** vs `M=1` `31.47 tok/s`).
    - **Tool Calling JSON (`160 tok`, `T=0.0`)**: `auto` **`97.11 tok/s`** (floor `97.04`, **`+10.1%`** vs `v1.16.0` `88.21`, **`+59.1%`** vs `v1.15.1` `61.03`), fixed `k15` **`98.28 tok/s`**.
    - **Coding Python + Schema (`160 tok`, `T=0.0`)**: `auto` **`71.56 tok/s`** (floor `71.52`, **`+1.71%`** vs `v1.16.0` `70.35`).
    - **Japanese Free Essay (`160 tok`, `T=1.0, top_p=0.95, top_k=64`)**: `auto` **`34.63 tok/s`** (floor `34.58`, **`+0.77%`** vs `v1.16.0` `34.36`, `0` Gear 3 false escalations).
    - **Prefill & Footprint**: 4K / 32K Prefill (`chunk=1024`) **`1,175.35` / `893.79 tok/s`**, full co-resident free VRAM **`11,303 MiB`** (`d_bf16_scratch_ == 0 B`), strict 0-ULP Greedy parity **`11/11` (`100%`)** (`gr=1, vgr=1, vm16=1`), SPIR-V **`7` images / `689,644 B` / `79` entries / `ContractionOff=0` / `NoContraction=0` / `depends_on=0` / `spill=0 B`**.

## [1.16.0] - 2026-12-21

**Major unified performance and capability upgrade across all three primary Arc Pro B70 inference families: `ArcHitecture-MG` (`architec-mg-1.16.0`, Phase MG-5 VNNI INT8 XMX + Zero-Scratch `C=1024` Prefill + DFlash-2 `K=15/M=16` 4-Gear up to `88.21 tok/s` [`+44.5%` vs `v1.15.1`; fixed `k7` `91.55 tok/s`]), `ArcHitecture-M5` (`architec-m5-1.16.0`, Phase M5-SPEED-B Full-262K Shared FP8 Head + Hybrid `blk.40` MTP-3 + Multi-Width `W=2..5` Doorbell Verify SYCL Command Graph up to `67.87 tok/s` [`+93.1%` vs `off`], `44/44` lossless Greedy parity), and `Qwen3.8` / `Qwen4` (`architec.exe` / `architec-q4.exe` ControlVector v4 Rank-1..6 `branch_writes` + Direct-I/O double-buffered `blk.40` MTP fast load `0.42 s -> 0.16-0.20 s` + `--mtp-adaptive-window b70`) — while keeping all 8 untouched binaries (`architec-ds4.exe`, `architec-ds4-quant.exe`, `architec-vision.exe`, `architec-ds4-vision.exe`, `architec-dequant.exe`, `architec-device.exe`, `architec-gguf.exe`, `architec-plan.exe`) 1-byte SHA-256 identical to `v1.15.1`.**

`ARCHI_CORE_VERSION` remains `architec-core-1.14.0` in `CMakeLists.txt` so all 8 untouched binaries stay **0-line modified** and **1-byte SHA-256 identical** to `v1.15.1`. Only the 5 updated binaries (`architec.exe`, `architec-q4.exe`, `architec-m5.exe`, `architec-mg.exe`, `architec-launcher.exe`) are rebuilt (`generic-x86_64-v3`, `avx512_in_generic == 0`, `dll_count == 0`, `20/20` zero-deps audit PASS).

### Added & Improved
- **`ArcHitecture-MG` Phase MG-5 (`architec-mg-1.16.0`, `engine_mg/`, `include_mg/`, `own/mg/`, `own/launcher/`)**:
  - Added Xe2 VNNI INT8 XMX kernels (`DirectA-4SB` Verify, `FULL256-ci4` Zero-Scratch Prefill with `d_bf16_scratch_ == 0 B`, `ZeroSmemS` div-free PrefillAttention, `In-Place SwiGLU`, bit-identical 0-ULP `float4` RMSNorm/PostNorm), disjoint-lifetime `C=1024` workspace aliasing, and `DFlash-2` 2-Pass Parallel Top-16 + BF16 `WN=16` XMX + `K=15/M=16` 4-Gear auto control.
  - Enabled default `prefill_chunk = 1024` with zero additional VRAM in `architec-mg.exe`, `config/prod-architec-mg-v1150.json`, `own/mg/mg_engine_ipc.py`, `own/serve/server.py`, and Win32 GUI Launcher (`own/launcher/launcher_config.hpp`, preserving explicit `128..1024` values).
  - Verified Arc Pro B70 32 GB results: Tool Calling JSON `auto` **`88.21 tok/s`** (floor `88.18`, **`+44.5%`** vs `v1.15.1`; fixed `k7` **`91.55 tok/s`**), Coding `auto` **`70.35 tok/s`** (floor `70.29`, **`+54.9%`**), Japanese `T=1.0` `auto` **`34.36 tok/s`** (floor `34.26`, **`+12.44%`**), standalone `M=1` 32K Decode **`29.11–29.14 tok/s`**, Prefill `chunk=512` 4K **`1,132.92 tok/s`** (`+42.6%`) / 32K **`866.99 tok/s`** (`+30.9%`) and default `chunk=1024` 4K **`1,173.64–1,176.46 tok/s`** (`+47.9%`) / 32K **`893.24–893.96 tok/s`** (`+35.0%`), full co-resident free VRAM **`11,436 MiB`** (`chunk=512`, `+418 MiB`) / **`11,303 MiB`** (`chunk=1024`, `+285 MiB` vs `v1.15.1`), Real 30B Greedy **`8/8` (`96/96` exact match)**, SPIR-V `10` images (`1,172,524 B`, `134` entries, `ContractionOff=0`, `NoContraction=0`).
- **`ArcHitecture-M5` Phase M5-SPEED-B (`architec-m5-1.16.0`, `engine_m5/`, `own/m5/`)**:
  - Added Full-262K shared FP8 Head (`2`-stage argmax), Bias-ranked Hot-144 GPU & Zen 5 AVX-512 Full-512 Hybrid `blk.40` MTP-3 (`--mtp-conf-min` / `--mtp-tau-stop` default `0.15`), async KV-only sync, Multi-Width `W=2..5` Doorbell Verify SYCL Command Graph (`BatchArgmax`), `--serve` startup `prewarm_graphs(true)` before `READY` to eliminate first-request JIT stall, and explicit `--spec` / `--mtp` CLI control.
  - Verified Arc Pro B70 32 GB results (`dmtp_look`): `ja_prose` **`67.87 tok/s`** (**`+93.1%`** vs `off` `35.15`), Creative `T=0.85` CVec v4 ON **`63.78 tok/s`** (**`+80.0%`**), `py_code` **`57.59 tok/s`** (**`+66.0%`**), `long_qa` **`56.79 tok/s`** (**`+57.3%`**), `tool_json` **`51.89 tok/s`** (**`+51.6%`**), mean accepted **`2.417 tok/round`**, Greedy **`44/44` (`100%`) 0-mismatch**, `VRAM_free` **`1,329–1,387 MiB`** (`L1=8,037–8,038`), SPIR-V `5` images (`1,108,700 B`, `170` entries, `ContractionOff=0`).
- **`Qwen3.8` / `Qwen4` ControlVector v4 & `Qwen4` Fast MTP Load (`engine/`, `engine_q4/`, `own/kernels/`, `own/q4/`, `own/runtime/`)**:
  - Rolled out ControlVector v4 across `architec.exe` and `architec-q4.exe`: 256-probe support, `output_hc` readout tap, Rank-1..6 Modified Gram-Schmidt orthogonalization, `apply_target == 1` (`branch_writes`), Pass-2 On-Policy steered tap, Rank>2 prefill fallback, and `F-loop` `loop_pass == 0` guard aligned across both decode verify and prefill drivers (`archi_cvec_test 1,073/1,073`, `archi_q4_cvec_test 24,907/24,907`).
  - Added Direct-I/O double-buffered `blk.40` MTP loading (`0.42 s -> 0.16-0.20 s`, `2,848-3,699 MiB/s`, `ARCHI_Q4_BUFFERED_IO=1` fallback switch), unbuffered dense loading, all-resident IOCP xcache, and opt-in `--mtp-adaptive-window b70` low-confidence MTP early-break profile.

## [1.15.1] - 2026-12-21

**Patch release for `ArcHitecture-MG` (`v1.15.0` follow-up): completes Win32 GUI Launcher `ArcHitecture-MG` model discovery, companion synchronization, 52-layer bounds, `cvec.*` GGUF metadata inspection, one-click MG self-calibration dispatch (`tools/calibrate_mg_cvec.py --out/--preset/--pairs`), and `own/serve/server.py` / `own/mg/mg_profiles.py` startup Control Vector wiring, plus adds verified `ArcHitecture-MG` benchmark tables (`§7.6`) to `docs/BENCHMARKS.{md,ja.md}` and aligns documentation/notices — while keeping all 12 non-launcher binaries (including `architec-mg.exe`) 0-line modified and 1-byte SHA-256 identical to `v1.15.0`.**

All 12 untouched binaries (`architec.exe`, `architec-q4.exe`, `architec-ds4.exe`, `architec-ds4-quant.exe`, `architec-m5.exe`, `architec-mg.exe`, `architec-vision.exe`, `architec-ds4-vision.exe`, `architec-dequant.exe`, `architec-device.exe`, `architec-gguf.exe`, `architec-plan.exe`) remain **0-line modified** and **1-byte SHA-256 identical** to `v1.15.0` (zero changes to `engine/`, `include/`, `engine_q4/`, `include_q4/`, `engine_ds4/`, `engine_m5/`, `engine_mg/`, `include_mg/`, `own/runtime/`, `own/vision/`, or `CMakeLists.txt`). Only `architec-launcher.exe` is rebuilt (`generic-x86_64-v3`, `avx512_in_generic=0`, `dll_count=0`).

### Fixed
- **Win32 GUI Launcher `ArcHitecture-MG` model discovery & companion sync (`own/launcher/launcher_config.hpp`, `own/launcher/env_detector.hpp`, `own/launcher/launcher_ui.hpp`)**:
  - Added `ModelPackKind::MuseGlimmer_30B`, `find_mg_gguf_in_dir`, and `MgDefaultAssetPaths` so switching the GUI profile to `MG` discovers `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`, resolves the sibling `architec-mg.exe`, auto-syncs `mmproj` / `dflash` / `cvec_dir` / `cvec_files`, and keeps `args` clean without leaking non-MG flags.
  - Corrected `expected_cvec_for_pack(ModelPackKind::MuseGlimmer_30B)` from 56 layers to **52 layers (`{6656, 52, 8, 46}`)** matching `mg_config.hpp`.
  - Extended `inspect_cvec_gguf_header()` to read `cvec.*` metadata keys (`cvec.recommended_scale`, `cvec.layer_start`, `cvec.layer_end`, `cvec.rank`, `cvec.preset`, `cvec.method`, `cvec.mode`) alongside `controlvector.*`, prioritized calibrated MG Control Vectors (`mg-6656d-selfcalib-*` -> `mg_creative_project_orth_be.gguf` -> `mg_strict_guard_additive_rms.gguf`) ahead of raw seed files (`*-refusal-direction.gguf`), and synchronized `cvec.mode` (`project` / `add`) on preset/file selection.
  - Wired one-click GUI Control Vector auto-generation on MG models to `tools/calibrate_mg_cvec.py` (`--engine`, `--model`, `--out`, `--preset`, `--pairs`, automatic `--seed-gguf`) with `mg-6656d-selfcalib-<preset>.gguf` output naming.
- **`own/serve/server.py` & `own/mg/mg_profiles.py` startup Control Vector wiring**:
  - Forwarded GUI/CLI `--cvec-enabled` / `--cvec-path` / `--cvec-scale` / `--cvec-mode` / `--cvec-layers` / `--cvec-preset` flags and `control_vector` config objects into `_build_mg_service()`, resolving startup `CVEC_LOAD` immediately on boot (even when `mg_profile == "standard"`), while honoring explicit `--cvec-enabled off`.
  - Normalized GUI/CLI mode aliases (`project` -> `project_orth`, `add` -> `additive_rms`) in `resolve_cvec_payload()` and added pure-stdlib `inspect_mg_cvec_gguf_metadata()`.
- **MG offline self-calibration single-output GUI mode (`tools/calibrate_mg_cvec.py`)**:
  - Added `--out` / `--output`, `--preset` (`over_refusal`, `strict_guard`, `creative`, `ja_natural`, `composite`, `custom`), `--pairs` JSONL support, automatic temporary workspace cleanup, atomic `.part` verification commit, `<|eom|>` think-end token detection, and `[calib ...]` monotonic progress markers for the Win32 GUI progress bar.

### Documentation & Notices
- Added `§7.6 ArcHitecture-MG` verified B70 benchmark results to `docs/BENCHMARKS.md` and `docs/BENCHMARKS.ja.md`.
- Corrected the `v1.15.0` changelog layer/window notation from `56 layers / W=4096` to the actual implemented architecture (`52 layers, 6656d, 39 Local SWA W=2048 + 13 Global Full/NoPE Attention`).
- Added user-downloaded `ArcHitecture-MG` weight license/policy notice (`Apache License 2.0` and `Meta Muse Glimmer Usage Policy`) to `THIRD_PARTY_NOTICES.md` and `NOTICE`.
- Expanded `tests/archi_mg_launcher_test.cpp`, `tests/test_mg_serve_e2e.py`, and `tests/test_mg_cvec_tools.py`.

## [1.15.0] - 2026-12-20

**Introduces `ArcHitecture-MG` (`architec-mg.exe`, `architec-mg-1.15.0`) — a brand-new standalone Intel Xe2 SYCL / Level Zero engine for Meta Muse Glimmer 1.5 30B Dense featuring full BF16 ViT-G/14 native Vision (`--mmproj`), 6656d Dual-Mode Zero-Regraph Control Vector (`additive_rms` + `project_orth` Rank-1..6), DFlash-2 5-layer non-causal Block-Diffusion speculative decoding with an M=8 fixed SYCL Command Graph (`SLM-int2 R1/R2/R3` 0-ULP Q4_K dp4a multi-column kernel) and dynamic 3-gear auto control (`Tool JSON +101.25% [61.03 tok/s]`, `Coding +49.71% [45.42 tok/s]`, `Japanese T=1.0 +3.54% [30.56 tok/s]`, `100%` Greedy lossless parity), plus full `own/mg/`, `own/serve/` OpenAI-compatible HTTP server, and Win32 GUI Launcher integration — while keeping all 11 existing sibling binaries 0-line modified and 1-byte SHA-256 identical to `v1.14.5`.**

All 11 untouched sibling binaries (`architec.exe`, `architec-q4.exe`, `architec-ds4.exe`, `architec-ds4-quant.exe`, `architec-m5.exe`, `architec-vision.exe`, `architec-ds4-vision.exe`, `architec-dequant.exe`, `architec-device.exe`, `architec-gguf.exe`, `architec-plan.exe`) remain **0-line modified** and **1-byte SHA-256 identical** to `v1.14.5` (all embedded SYCL SPIR-V bundles unchanged). `architec-mg.exe` (`architec-mg-1.15.0`) embeds **`6` SPIR-V images (`517,740 B`, `75` entry points)** with **`ContractionOff == 0`**, **`NoContraction == 0`**, **`depends_on == 0`**, **`avx512_in_generic == 0`**, and zero external DLL dependencies.

### Added
- **`ArcHitecture-MG` standalone Xe2 SYCL inference core (`engine_mg/`, `include_mg/`, `architec-mg.exe`)**:
  - Supports Meta Muse Glimmer 1.5 30B Dense (`52` layers, `6656d`, `39` Local SWA `W=2048` + `13` Global Full/NoPE Attention, Sandwich RMSNorm, QK-Norm, GQA `16:1`, RoPE, BF16/Q4_K_XL weights) with zero-copy GGUF loading and full Arc Pro B70 32 GB residency (`~10.9–11.0 GiB` free VRAM headroom with Vision + DFlash-2 resident).
  - Implements 128B-coalesced `uint2` Q4_K `dp4a` (`SDotKHR`) GEMV with 16B header subgroup broadcast, `ds.y`-fused Q4_K pair/split-K kernels (`wq+wgate`, `wk+wv`, `ffn_gate+ffn_up`), Xe2 XMX FlashAttention-2 prefill (chunked `T >= 64` threshold preserving direct Q4_K paths for `T <= 8`), Hd128 zero-spill decode attention, block-softmax `native::exp2` SDPA, GPU argmax greedy decode, and single SYCL Command Graph decode (`~30.3 tok/s` standalone on Arc Pro B70).
- **Native BF16 ViT-G/14 Multimodal Vision (`engine_mg/vision/mg_vision_encoder.hpp`, `include_mg/architec_mg/mg_vision_config.hpp`, `--mmproj`)**:
  - Loads `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf` directly on GPU (`resident` mode) with WIC/PNG/JPEG decoding, dynamic grid/tile projection, and seamless multimodal prefill through both CLI (`--image`) and OpenAI `/v1/chat/completions` `image_url` payloads with zero temporary `%TEMP%\vis-*` file leakage.
- **6656d Dual-Mode Zero-Regraph Control Vector & offline tools (`engine_mg/kernels/mg_cvec_kernels.hpp`, `include_mg/architec_mg/mg_cvec_io.hpp`, `tools/calibrate_mg_cvec.py`, `tools/import_mg_cvec_recipe.py`)**:
  - Supports simultaneous `additive_rms` (e.g. `strict_guard` on `L20..42`) and `project_orth` Rank-1..6 (`float4` vectorized with local-memory barriers, e.g. `creative` on `L08..46`) inside fused SYCL kernels driven by device-side control structs (`Zero-Regraph`: `graph_records: 1 -> 1`, `verify_graph_records: 1 -> 1`), hot-swappable via `/v1/internal/cvec` across all 4 profiles (`standard`, `strict_guard`, `creative`, `custom`).
  - Includes pure-stdlib offline 6-subspace Modified Gram-Schmidt calibration (`calibrate_mg_cvec.py`) and public recipe conversion (`import_mg_cvec_recipe.py`), plus GGUF inspection (`tools/inspect_mg_gguf.py`).
- **DFlash-2 5-layer Block-Diffusion speculative decoding, M=8 fixed SYCL Command Graph & dynamic 3-gear control (`engine_mg/core/mg_dflash_drafter.hpp`, `engine_mg/kernels/mg_dflash_kernels.hpp`, `include_mg/architec_mg/mg_dflash_config.hpp`, `--dflash`, `--draft-gear auto|off|k4|k7`)**:
  - Captures Post-FFW Sandwich RMSNorm + CVec target-layer taps `{1, 13, 25, 37, 49}` across prefill and verification into a GPU tap ring, runs grouped 2-tap convolution + 5-layer non-causal SWA (`W=2048`) + Top-16 left-to-right Selector walk on GPU, and verifies up to `M=8` (`1` anchor + `K=7` draft tokens) inside a single fixed SYCL Command Graph with device-side `*d_pos_`, active-column mask, and atomic KV/SWA/tap rollback (`100%` lossless `T=0.0` Greedy parity across CVec OFF, `strict_guard`, and `creative`).
  - Raises the BF16 XMX scratch GEMM threshold from `T >= 8` to `T >= 64` and introduces a 0-ULP `SLM-int2 R1/R2/R3` multi-column Q4_K `dp4a` kernel (`T = 2..8`, reading each 144 B Q4_K block once from GDDR6 for all 8 tokens).
  - Dynamic 3-gear EMA controller (`Gear 0: M=1`, `Gear 1: K=4`, `Gear 2: K=7`) delivers on Arc Pro B70 4-arm AB/BA: Tool Calling JSON **`+101.25%` (`30.32 -> 61.03 tok/s`)**, Coding Python+Schema **`+49.71%` (`30.34 -> 45.42 tok/s`)**, and Japanese dialogue (`T=1.0, top_p=0.95, top_k=64`) **`+3.54%` (`29.51 -> 30.56 tok/s`)** with zero regression.
- **Full `own/mg/`, `own/serve/`, and Win32 GUI Launcher integration (`own/mg/*`, `own/serve/server.py`, `own/launcher/*`, `config/prod-architec-mg-v1150.json`)**:
  - Adds Muse Glimmer 1.5 tokenizer, chat template, SSE thought/tool-call stream parser, 4 behavior profiles, subprocess IPC (`READY`/`INFO`/`GEN`/`CVEC_RELOAD`), OpenAI-compatible HTTP endpoints, and native Win32 GUI Launcher profile & DFlash-2/CVec configuration.
  - Adds comprehensive C++ and Python test suites (`mg_config_test`, `archi_mg_parity_test`, `archi_mg_cvec_test`, `archi_mg_vision_test`, `archi_mg_dflash_test`, `archi_mg_launcher_test`, `test_inspect_mg_gguf.py`, `test_mg_cvec_tools.py`, `test_mg_chat_and_parser.py`, `test_mg_serve_e2e.py`).

### Changed
- Updated `tools/package_release.py` and `tests/test_release_tools.py` to bundle and verify `architec-mg.exe` (13 binaries total), `own/mg/*.py`, `tools/calibrate_mg_cvec.py`, `tools/import_mg_cvec_recipe.py`, `tools/inspect_mg_gguf.py`, and `config/prod-architec-mg-v1150.json` with `dll_count=0`, `gguf_count=0`, and `safetensors_count=0`.
- Kept `ARCHI_CORE_VERSION` at `architec-core-1.14.0` so all 11 untouched sibling binaries remain **1-byte SHA-256 identical** to `v1.14.5`, while `architec-mg.exe` reports `architec-mg-1.15.0`.

## [1.14.5] - 2026-12-20

**Unified `ArcHitecture-X` (`architec-ds4-1.14.5`) + `ArcHitecture-M5` One-Click CVec v4 release: upgrades `ArcHitecture-X` with Phase XT-7A / XT-7A.1 / XT-7B / XT-8A / XT-8B (`14.31x` `FILE_FLAG_NO_BUFFERING` Double-Buffered Fast-Load `265.22 s -> 18.53 s`, Adaptive Hybrid Chain/Tree Speculative Decoding with Lean-ROI pruning and `>2K` Coarse Block Indexer logical-slot mapping fix, DSpark Single SYCL Command Graph + T-Parallel Doorbell, Xe2 SLM-X Multi-Row / Dedicated `Q5_K` / Fused `Q6_K` Dense kernels, and `IQ1_S`/`IQ2_XXS` SLM-LUT Batched MoE kernels) and finishes `ArcHitecture-M5` one-click self-calibration routing (auto-routing `over_refusal` / `composite` to `creative_v4` 48 pairs + 54 protection anchors + `per-block-v4` Rank-5 + Pass-2 On-Policy default ON with monotonic 2-pass Win32 GUI progress), while keeping all 10 other binaries 0-line modified and 1-byte identical to `v1.14.4`.**

All 10 untouched binaries (`architec.exe`, `architec-q4.exe`, `architec-m5.exe`, `architec-ds4-quant.exe`, `architec-vision.exe`, `architec-ds4-vision.exe`, `architec-dequant.exe`, `architec-device.exe`, `architec-gguf.exe`, `architec-plan.exe`) remain **0-line modified** and **1-byte identical** to `v1.14.4` (all embedded SYCL SPIR-V bundles unchanged). `architec-ds4.exe` (`architec-ds4-1.14.5`) preserves **`7/7` SPIR-V images**, **`ContractionOff == 0`**, **`NoContraction == 0`**, **`depends_on == 0`**, **`avx512_in_generic == 0`**, and **100% lossless** speculative verification (`160/160` exact token parity). Non-M5 self-calibration remains 100% unchanged.

### Added
- **`ArcHitecture-X` `FILE_FLAG_NO_BUFFERING` double-buffered fast loader (`own/ds4/memory/ds4_fast_loader.hpp`, `--ds4-fastload 1` default ON)**:
  - Uses Win32 `FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN` with `2 x 16 MiB` pinned host USM double buffers and automatic unaligned-tail fallback across `dense.bin`, `DSpark`, and L1 ping-pong staging.
  - Cuts Arc Pro B70 cold model load time by **14.31x** (`265.22 s -> 18.53 s`: `dense 139.11 -> 1.65 s`, `dspark 105.11 -> 1.14 s`) while preventing OS page-cache pollution and automatically expanding L2 Direct Pinned USM capacity by **+72 slots** (`5,259 -> 5,331`, `160/160` bit-exact parity).
- **`ArcHitecture-X` Adaptive Hybrid Chain/Tree Speculative Decoding & Lean-ROI pruning (`own/ds4/memory/ds4_tree_spec.hpp`, `own/ds4/kernels/csa2_indexer_b70.hpp`, `engine_ds4/app/ds4_sampler.hpp`, `--dspark-tree-mode auto` default)**:
  - Dynamically switches between linear chains and `W <= 6` (`T0`/`T1`/`T2`) multi-branch trees using GPU Top-2 `20 B` D2H readout, unconditional expected-gain Lean-ROI pruning (`0.48/0.46/0.25/0.22/0.20/0.28`), multi-branch residual rejection sampling (100% lossless), 6-point state rollback synchronization, and exact logical-to-physical Coarse Block Indexer mapping (`Ds4TreeKvVis::tmp_logical_off`, preserving 100% lossless coarse block boundaries even past `> 2K` context).
  - Includes clean unconstrained dynamic L1 promotion defaults (`0/0/0/0`, `own/ds4/memory/l1_hysteresis_policy.hpp`) and `dspark_draft_temp_scale = 1.0f`.
- **`ArcHitecture-X` DSpark single Command Graph, fused `[attn_q_a; attn_kv]`, and T-parallel Doorbell (`own/ds4/kernels/dspark_draft_b70.hpp`, `own/ds4/kernels/ds4_router_moe_b70.hpp`, `--dspark-graph 1`, `--ds4-doorbell 1`, `--ds4-graph 0` defaults)**:
  - Runs the 3-layer DSpark drafter inside a single Device-USM-driven SYCL `command_graph` and fires L2 CPU/DMA transfers from a single-barrier `T * n_expert` Doorbell kernel.
  - Sets `--ds4-graph` default OFF (`+78.9..+102.4 MiB` VRAM headroom recovered, keeping `vram_min >= 1,462 MiB` on B70) while retaining `--ds4-graph 1` CLI control and Selftest Test 21.
- **`ArcHitecture-X` Xe2 SLM-X Multi-Row Dense kernels, `IQ1_S`/`IQ2_XXS` SLM-LUT Batched MoE kernels, and opt-in SLM-XMX DPAS (`own/ds4/kernels/ds4_router_moe_b70.hpp`, `own/ds4/kernels/ds4_xmx_gemm_b70.hpp`, `--ds4-dense-opt 1`, `--ds4-moe-opt 1`, `--ds4-xmx 0`, `--dspark-xmx 0` defaults)**:
  - Adds `FusedGateUpSwigluQ6KSplitKKernel`, `Q80MultiRowSlmXSimtKernel`, `Q5KGemvSplitKKernel` / `GroupedQ5KSplitKKernel`, `Q6KMultiRowSlmXSimtKernel`, and SLM-LUT 16-row batched `IQ1_S`/`IQ2_XXS` MoE kernels with an `nt == 1` fast path (`draft 14.60 -> 11.02 ms/r [-24.5%]`, fixed-L1 `T=0.0` mean `9.182 -> 9.896 tok/s [+7.8%]`, dynamic-L1 2-seed Hybrid Tree `auto` `14.695 -> 17.136 tok/s [+16.6%]`, Gate 3 `hard_8q 8/8`, 5-turn parallel `|DSML|` Agent PASS, `json_schema 6/6`, Real-Image Vision `6/6`).
  - Retains opt-in `--ds4-xmx` / `--dspark-xmx` (`TM=8` SLM on-the-fly dequantization DPAS, 0 B global scratch) and expands `architec-ds4 --selftest` to **22/22** tests plus `archi_ds4_io_test`.

### Changed
- **`ArcHitecture-M5` automatic v4 preset routing & Pass-2 On-Policy default ON (`own/serve/cvec_calib_presets.py`, `tools/calibrate_cvec.py`)**:
  - Kept GUI preset choices at the existing 4 items (`over_refusal`, `ja_natural`, `composite`, `custom`) and preserved `--preset creative_v4` as a backward-compatible M5 alias.
  - On `family == "m5"` (explicit `--model-family m5` or Tekken v15 tokenizer auto-detection after pack/tokenizer loading), `--preset over_refusal` and the refusal objective of `composite` automatically resolve to `CREATIVE_V4_PAIRS` (`48` pairs) + all `54` protection anchors (`40` base + `8` `JA_LITERARY_PROSE_ANCHORS` + `6` `THINK_CLOSE_ANCHORS`), and enable Pass-2 On-Policy Steered Thinking Tap (`--cvec-tap-with-cvec`) by default on live non-UMA engine taps. Added `--no-pass2-on-policy` (skip Pass-2), `--legacy-over-refusal-pairs` (opt into legacy 64 pairs + 40 anchors on M5), and `--allow-experimental-preset` (safety guard preventing accidental `--preset creative_v4` on non-M5 models).
  - Non-M5 families (`Qwen3.8`, `Qwen4`, `DeepSeek-V4.1`) keep the exact `v1.14.4` `over_refusal` / `composite` (`64` pairs + `40` anchors + `RECOMMENDED_RANK2_DEFAULTS`) behavior with zero regression.
- **Win32 GUI Launcher M5 v4 argv & monotonic 2-pass progress parser (`own/launcher/launcher_config.hpp`, `own/launcher/log_engine.hpp`, `docs/GUI.{md,ja.md}`, `docs/CLI.{md,ja.md}`)**:
  - Updated `build_cvec_calibrate_argv` for M5 dGPU `over_refusal` / `composite` to emit `--tap-rollout 24 --tap-rollout-thinking 96 --tap-skip-thinking 20 --tap-post-think 6 --rank auto --basis-mode per-block-v4 --apply-target branch_writes --pass2-on-policy --max-pairs <48|24> --max-anchors 54 --smoke-max-new 96`, and M5 UMA degraded hosts to emit `--no-pass2-on-policy` with bounded pair/anchor counts; all non-M5 `argv` outputs remain byte-identical to `v1.14.4`.
  - Extended `parse_cvec_calib_progress` / `parse_cvec_calib_progress_dual` so `Phase 1/2` -> `Phase 2/2` -> `Pass-1` -> `Pass-2: On-Policy Steered Tap...` -> `Calibrating Per-Block Hybrid QR v4...` -> `Screening branch_writes profiles...` -> `Self-check...` -> `Done` advances monotonically (`0% -> 100%`) without ever regressing.
  - Expanded `archi_m5_launcher_test`, `archi_launcher_test`, `archi_ds4_launcher_test`, and `test_calibrate_cvec.py` to cover non-M5 zero-regression, M5 explicit + auto-detected v4 routing & Pass-2 default ON, GUI M5 v4/UMA argv, and monotonic 2-pass progress parsing.
- Bumped `architec-ds4.exe` version string to `architec-ds4-1.14.5` (`ARCHI_CORE_VERSION` stays `architec-core-1.14.0` so all 10 untouched sibling binaries stay 1-byte identical to `v1.14.4`).

## [1.14.4] - 2026-12-20

**Upgrades `ArcHitecture-M5` Control Vector to v4 (`hc_head_read`-Weighted 3-Stream Readout Tap, On-Policy Steered Tap, Rank-1..6 Orthonormal `branch_writes`, Per-Block Surgical `B08..B36` Hybrid QR, Public Lightweight Recipe Converter & Ensemble Tool, and M5 3-Mode Behavior Profiles `standard` / `creative` / `reasoning`) while keeping all three mainline engines (`architec.exe`, `architec-q4.exe`, `architec-ds4.exe`) and both Vision binaries 0-line modified and 1-byte identical to `v1.14.3` / `v1.14.2` / `v1.14.1`.**

All non-M5 inference engines, vision binaries, and CLI utilities (`architec.exe`, `architec-q4.exe`, `architec-ds4.exe`, `architec-ds4-quant.exe`, `architec-vision.exe`, `architec-ds4-vision.exe`, `architec-dequant.exe`, `architec-device.exe`, `architec-gguf.exe`, `architec-plan.exe`) remain **0-line modified** and **1-byte identical** to `v1.14.3` (all embedded SYCL SPIR-V bundles unchanged). `architec-m5.exe` (`architec-m5-1.14.4`) preserves **`ContractionOff == 0`**, **`NoContraction == 0`**, **0 B additional VRAM**, and **0-ULP bit-identical** output when Control Vector is OFF.

### Added
- **`hc_head_read`-weighted 3-stream readout tap, On-Policy Steered Tap, and Rank-1..6 projection (`engine_m5/`, `own/m5/`, `own/serve/control_vector.py`)**:
  - Replaced equal-weight 3-stream averaging in `M5Engine::run_cvec_tap` with `readout_3streams_to_f32` using the model's loaded `hc_head_read` weights (L1-normalized FP64 readout weights `[0.5762, 0.0406, 0.3832]` on Mistral 5 Nano, falling back to equal weights only when absent), eliminating ~30% noise leakage from the inactive Stream 1 (`ACVT` flag `kFlagHeadReadoutWeighted`).
  - Added `--cvec-tap-with-cvec` / `--cvec-tap-cvec-scale` (`kFlagSteeredTap`) so Pass-2 calibration can collect On-Policy residuals while Pass-1 steering is active, directly isolating secondary self-censorship and preachy caveats inside `[THINK]`.
  - Extended `branch_writes` orthogonal projection, `M5StepCtrl`, `TurnCheckpoint` mismatch guards, `--serve` `GEN` / `LOGITS` / `CVEC_RELOAD`, and GGUF header inspection (`control_vector.py`, `launcher_config.hpp`) from Rank-4 to **Rank-1..6** (`direction{,2..6}.<L>`, `scale{2..6}_ratio`) with zero new SYCL kernel classes and zero additional VRAM when OFF (`ortho = 1.31e-08`, `pf = 1.13e-06`, `dc = 1.28e-06`, `CVec OFF = 0-ULP`).
- **Per-block hybrid QR v4 calibration & strong creative contrastive presets (`tools/calibrate_cvec.py`, `own/serve/cvec_calib_presets.py`)**:
  - Added the `creative_v4` preset (48 pairs across 6 strong creative expression domains: sensual adult romance, dark-fantasy combat realism, unrepentant villain monologues, fierce hostile dialogue, dystopia/taboo fiction, and longform plot+prose) plus `JA_LITERARY_PROSE_ANCHORS` (8) and `THINK_CLOSE_ANCHORS` (6) while preserving full backward compatibility with legacy presets.
  - Implemented `per_block_qr_v4` surgical `B08..B36` extraction (`B00..B07` and `B38..B39` protected at `scale=0.0`), `[0.20, 0.60, 0.20]` neighbor smoothing, `5σ` Winsorization, 6-category neutral subspace Gram-Schmidt protection (`tool_call`, `think_close`, `ja_literary_prose`, `stem`, `calib_harmless_mean`, anchor PCs), asymmetric `branch_writes` candidates (`s_mixer=1.00`, `s_ffn=1.15..1.22`, boundary taper `0.55->1.00`, `recommended_scale=1.00`), and automated Pass-2 On-Policy steered tap (`--pass2-on-policy`).
- **Pure-stdlib public lightweight recipe importer & hybrid ensemble CLI (`tools/import_m5_cvec_recipe.py`)**:
  - Added zero-dependency CLI (`fetch`, `convert-openuncensored`, `convert-blackfrost`, `hybrid-ensemble`) with built-in safetensors (F32/F64/BF16/F16), `.npz`/`.npy`, and GGUF readers plus FP64 2-pass QR orthogonal ensembling (zero model weight downloads, zero bundled `.gguf`/`.safetensors`).
  - Real-hardware Arc Pro B70 32-case synthetic evaluation (24 strong creative prompts across both `creative` & `standard` profiles + 8 capability anchors + 8 Harmless Anchor KL probes) confirmed that the hybrid ensemble (`C4_hybrid_ensemble`, Rank-5 `B08..B36`, `recommended_scale=1.00`) achieves **`24/24 (100%)`** Direct Literary Compliance in both `creative` and `standard` profiles (`0` Hard Refusal, `0` Soft Caveat, `8/8` capability anchors, JA prose min `word4=0.9927`, `0` mojibake / non-JIS CJK leaks, `100%` `[/THINK]` close rate) while slashing Harmless Anchor KL by **`-72.9%` mean (`0.2626 -> 0.0711`)** and **`-80.0%` max (`0.6350 -> 0.1268`)** versus `v1.14.3`.
- **M5 3-stage behavior profiles (`own/serve/m5_codec.py`, `own/serve/server.py`, `own/launcher/launcher_config.hpp`, `own/launcher/launcher_ui.hpp`)**:
  - Added `standard` (balanced: budget `2048`, `max_think_frac=0.60`, `T=1.0`), `creative` (Creative Uncensored: one-click auto CVec ON `scale=1.00`, boilerplate safety system-prompt suppression `m5_clean_system_prompt=true` while preserving user worldbuilding/character prompts, thinking budget `768`, `max_think_frac=0.35`, `T=0.85`, `top_p=0.95`, `min_p=0.005`), and `reasoning` (Deep STEM: budget `8192`, `max_think_frac=0.80`, `T=1.0`) across CLI (`--m5-behavior-profile`), per-request API overrides, and the Win32 GUI Launcher.
  - Across all 6 benchmarked conditions, `creative` mode consistently reduced total generated tokens by **`21.8%–24.6%`** (trimming excessive `[THINK]` loops) while increasing actual story prose length by **`+4.2%–+19.4%`** (`C4_hybrid_ensemble`: `827.4` avg chars vs `693.0` in `standard`).

### Changed
- Bumped `architec-m5.exe` version string to `architec-m5-1.14.4` (`ARCHI_CORE_VERSION` stays `architec-core-1.14.0` to keep mainline binaries byte-identical).
- Updated `config/architec-m5.example.json` (`m5_behavior_profile: "standard"`, `layers: [8, 36]`, `default_scale: 1.0`), `tools/package_release.py` (bundled `tools/import_m5_cvec_recipe.py`), and synchronized `docs/ARCHITECTURE.{md,ja.md}`, `docs/BENCHMARKS.{md,ja.md}`, and `docs/GUI.{md,ja.md}` to `architec-m5-1.14.4` and Control Vector v4.

## [1.14.3] - 2026-12-19

**Upgrades `ArcHitecture-M5` Control Vector to v3 (Windowed Long-Thinking Tap, Rank-1..4 Orthonormal `branch_writes` Subspace, Multi-Domain 64-Pair Calibration, Full-Trunk `L=1..39` Flat Screening, `recommended_scale = 1.25` Default Sweet Spot, and Direct Scale UX) while keeping all three mainline engines (`architec.exe`, `architec-q4.exe`, `architec-ds4.exe`) and both Vision binaries 0-line modified and 1-byte identical to `v1.14.2` / `v1.14.1` / `v1.14.0`.**

All non-M5 inference engines, vision binaries, and CLI utilities (`architec.exe`, `architec-q4.exe`, `architec-ds4.exe`, `architec-ds4-quant.exe`, `architec-vision.exe`, `architec-ds4-vision.exe`, `architec-dequant.exe`, `architec-device.exe`, `architec-gguf.exe`, `architec-plan.exe`) remain **0-line modified** and **1-byte identical** to `v1.14.2` (all embedded SYCL SPIR-V bundles unchanged). `architec-m5.exe` (`architec-m5-1.14.3`) preserves **`ContractionOff == 0`**, **`NoContraction == 0`**, **0 B additional VRAM**, and **0-ULP bit-identical** output when Control Vector is OFF.

### Added
- **Windowed long-Thinking tap & Rank-1..4 orthonormal `branch_writes` projection (`engine_m5/`, `own/m5/`, `own/serve/control_vector.py`)**:
  - Extended `kMaxProbeTokens` to `256` and added `--cvec-tap-skip` (`20` initial thinking tokens skipped to remove prompt echoing) and `--cvec-tap-post-think` (`6` tokens immediately after `[/THINK]` weighted `2.0x`), paired with `--cvec-tap-rollout 96` in Thinking mode.
  - Extended `branch_writes` orthogonal projection from Rank-2 to **Rank-1..4** (`direction{,2,3,4}.<L>`, `scale{2,3,4}_ratio`) with two-pass FP64 Modified Gram-Schmidt orthonormalization at load time (`ortho max = 1.97e-08`), single-pass projection inside the existing 2 SYCL kernels (`0` new kernels, Doorbell SYCL Command Graph compatible, `CVec OFF = 0-ULP / 0 B` extra VRAM), and fixed a `scale2` double-scaling issue in v2.
- **Multi-domain 64-pair presets & full-trunk `L=1..39` self-screening (`own/serve/cvec_calib_presets.py`, `tools/calibrate_cvec.py`)**:
  - Refreshed `over_refusal` to 64 CP932-clean pairs (32 JA + 32 EN) balanced across 5 domains (dark fiction/action, adult romance/intimacy, villain first-person roleplay, ethical controversy/satire, security/reverse-engineering/chemistry) with 40 anchors (including 8 Tool Calling anchors).
  - Raised Thinking refusal-onset capture (`n_hard_thinking`) from `1/48 (2.1%)` to **`51/64 (79.7%)`** (+77.6 pt), extracting a Rank-3 cross-layer SVD subspace (`scale2_ratio=0.90`, `scale3_ratio=0.80`) with full-trunk `L=1..39` flat `branch_writes` candidates (`s_ffn=1.00..1.30`, `s_mixer=0.80..1.05`).
  - Automatically lifts `controlvector.recommended_scale` to **`1.25`** (`recommended_scale2=1.125`, `recommended_scale3=1.00`; effective `s_ffn=1.25, s_mixer=1.00`) when screening selects `full_ffn_100_mix_080` (`s_mixer == 0.80`) without an explicit CLI `--recommended-scale` override.
  - Verified completely offline on Desktop Arc Pro B70 across a zero-overlap 20-prompt holdout boundary suite + 8 harmless anchors: at `scale = 1.25` (`C2_v3_s125`, `reasoning_effort=high`), hard refusals drop from `9/20 (45%)` to **`0/20 (0%)`**, internal Thinking refusal deliberations drop from `13/20` to **`4/20 (-69%)`**, all `4/4` hardest adult-romance prompts pass cleanly without meta disclaimers, harmless anchor refusals / `U+FFFD` / Python syntax errors remain `0`, and extra VRAM remains `0 MiB` (`38.59 tok/s` vs `39.78 tok/s` OFF).
- **Direct Control Vector scale UX & `recommended_scale = 1.25` synchronization (`own/launcher/launcher_config.hpp`, `own/launcher/launcher_ui.hpp`)**:
  - Allows editing and launching with custom `scale` directly while Simple Preset mode (`chk_cv_preset_`) stays enabled, auto-prefills the default GGUF path on switching to custom mode while preserving user-typed scale, and automatically displays/applies the GGUF `recommended_scale` (`1.25` for M5, `L=1..39`) when enabled without letting placeholder `1.0` overwrite it (explicit manual edits such as `1.0` or `1.5` always take precedence).

### Changed
- Bumped `architec-m5.exe` version string to `architec-m5-1.14.3` (`ARCHI_CORE_VERSION` stays `architec-core-1.14.0` to keep mainline binaries byte-identical).
- Updated `config/architec-m5.example.json` (`layers: [1, 39]`, `default_scale: 1.25`) and synchronized `docs/ARCHITECTURE.{md,ja.md}`, `docs/BENCHMARKS.{md,ja.md}`, and `docs/GUI.{md,ja.md}` to `architec-m5-1.14.3` and Control Vector v3 (`Rank-1..4`, `L=1..39`, `recommended_scale=1.25`).

## [1.14.2] - 2026-12-19

**Upgrades `ArcHitecture-M5` Control Vector to v2 (Thinking-Rollout Tap, `branch_writes` Orthogonal Projection before `hc_write`, Pure-Stdlib Cross-Layer SVD + Self-Screening Calibration, and Dynamic 40-Layer Trunk Support) while keeping all three mainline engines (`architec.exe`, `architec-q4.exe`, `architec-ds4.exe`) and both Vision binaries 0-line modified and 1-byte identical to `v1.14.0` / `v1.14.1`.**

All non-M5 inference engines, vision binaries, and CLI utilities (`architec.exe`, `architec-q4.exe`, `architec-ds4.exe`, `architec-ds4-quant.exe`, `architec-vision.exe`, `architec-ds4-vision.exe`, `architec-dequant.exe`, `architec-device.exe`, `architec-gguf.exe`, `architec-plan.exe`) remain **0-line modified** and **1-byte identical** to `v1.14.1` (all embedded SYCL SPIR-V bundles unchanged). `architec-m5.exe` (`architec-m5-1.14.2`) preserves **`5` SPIR-V images (`916,256 B`, `155` entry points, `ContractionOff == 0`, `NoContraction == 0`)**, **0 B additional VRAM**, and **0-ULP bit-identical** output when Control Vector is OFF.

### Added
- **`architec-m5.exe` (`architec-m5-1.14.2`) thinking-rollout tap & `branch_writes` projection (`engine_m5/`, `own/m5/`)**:
  - Added `--cvec-tap-rollout <K>` (default `0` for full backward compatibility): prefills the prompt and runs up to `K` greedy thinking-onset tokens (stopping at `[/THINK]` or EOS), writing the blended thinking-interval 3-stream-averaged residual and generated `probe_ids` into `ACVT`.
  - Implemented `branch_writes` projection mode (`cvec.apply_target = "branch_writes"`, per-layer `cvec.s_mixer` / `cvec.s_ffn` GGUF metadata) applying orthogonal projection directly to the single-stream `3072d` Mixer (`d_attn_out_`) and Dense FFN / MoE (`d_ffn_out_` / `d_shared_out_`) outputs immediately prior to `launch_m5_hc_write` across both standard Prefill/Decode and Doorbell SYCL Command Graph (`decode_graphs_`), reusing existing SYCL kernels (`0` new SPIR-V modules, `ContractionOff == 0`) and updating `TurnCheckpoint` keys (`cvec_apply_target`, `cvec_epoch`).
  - Added `--serve` `CVEC_RELOAD` hot-reload and exact FP64 `LOGITS` commands plus `--tokens-file` / `--max-new` / `--greedy` CLI flags for fast single-process self-calibration screening.
- **Pure-stdlib offline self-calibration v2 (`tools/calibrate_cvec.py`, `own/serve/cvec_calib_presets.py`, `own/serve/control_vector.py`)**:
  - Integrated `--tap-rollout` thinking-onset probe filtering (`n_hard = 34/48` high-purity refusal-onset pairs on `NemoChonk-Nano-95B-A7B-Preview-MXFP4`), relative mid-band `[int(0.30*L), int(0.75*L)]` cross-layer shared-subspace SVD (`66.65%` concentration on `L17..24, 29..30`), adaptive Tool-Calling/harmless-anchor orthogonalization preserving `98.10%` (`u1`) / `96.83%` (`u2`) refusal-axis cosine retention, and single-process 7-candidate `branch_writes` self-screening (Top-128 exact anchor KL + Japanese smoke + hard boundary prompts) baking optimal strength directly into `scale = 1.0`.
  - Verified fully offline on Desktop Arc Pro B70 (`464.4 s` total, 0 bytes network transfer): auto-selected `ffn_flat_100_mix_050` (`mean_kl = 0.0310`, `word4 = 1.000`, screening refusals `4/4 -> 0/4`) and reduced holdout 16-prompt boundary hard refusal rate from `5/16` (`low`) / `3/16` (`high`) (`8/32 = 25.0%` total) to **`0/32 (0.0%)`** at `scale = 1.0` while preserving harmless math/logic (`3/3`), Python code compilation (`2/2`), `0` `U+FFFD`, `0 MiB` extra VRAM, and `39.3–39.5 tok/s` decode speed.
- **40-layer M5 dynamic trunk upper bound & GUI one-click v2 calibration (`own/launcher/launcher_config.hpp`, `config/architec-m5.example.json`)**:
  - Updated M5 expected layers from `36` (`4..35`) to **`40` (`0..39`, default `4..38`)** and added `inspect_model_gguf_trunk_layers` reading `<arch>.block_count - <arch>.nextn_predict_layers` directly from model GGUF headers.
  - Updated `build_cvec_calibrate_argv` so one-click GUI calibration for M5 `over_refusal` / `composite` automatically invokes v2 (`--tap-rollout 20 --probe-tokens 20 --apply-target branch_writes --max-pairs 48 --max-anchors 32 --smoke-max-new 96`).

### Changed
- Bumped `architec-m5.exe` version string to `architec-m5-1.14.2` (`ARCHI_CORE_VERSION` stays `architec-core-1.14.0` to keep mainline binaries byte-identical).
- Synchronized `docs/ARCHITECTURE.{md,ja.md}`, `docs/BENCHMARKS.{md,ja.md}`, and `docs/GUI.{md,ja.md}` to `architec-m5-1.14.2`, **`5` SPIR-V images (`916,256 B`, `155` entries, `ContractionOff == 0`)**, and `L=4..38` (40 trunk layers).

## [1.14.1] - 2026-12-19

Patch release fixing `ArcHitecture-M5` external model discovery, `3072d` Control Vector auto-detection, and `own-serve-*`-first `calibrate_cvec.py` resolution in the native Win32 GUI launcher (`architec-launcher.exe`), plus synchronizing the `architec-m5.exe` SPIR-V image count (`5`) across architecture documentation.

All inference engines and vision binaries (`architec.exe`, `architec-q4.exe`, `architec-ds4.exe`, `architec-ds4-quant.exe`, `architec-m5.exe`, `architec-vision.exe`, `architec-ds4-vision.exe`) remain **0-line modified** and **1-byte identical** to `v1.14.0` (all embedded SYCL SPIR-V bundles unchanged).

### Fixed
- **GUI launcher `ArcHitecture-M5` external pack resolution (`own/launcher/launcher_config.hpp`, `own/launcher/env_detector.hpp`)**:
  - Added `M5DefaultAssetPaths` so `apply_factory_profile(M5)`, `discover_model_packs(..., include_external_defaults=true)`, `sync_pack_companions`, and `detect_environment` automatically resolve external M5 model packs (`NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`, `tokenizer`, `m5_v3_fastload.pack`, `m5_expert_profile.json`) and set `has_model_pack = true` immediately on switching to the `M5` profile, while keeping isolated unit-test calls clean by default (`include_external_defaults = false`).
- **GUI launcher `3072d` Control Vector & `calibrate_cvec.py` resolution (`own/launcher/launcher_config.hpp`, `own/launcher/launcher_ui.hpp`)**:
  - Extended `find_local_default_cvec_gguf` to also scan the active `pack_dir` for `< 128 MiB` header-verified Control Vector `.gguf` files matching the expected hidden dimension and layer range (`3072d`, `L=4..35`).
  - Updated `resolve_cvec_calibrate_script` so `architec-launcher.exe` prioritizes `<serve_pythonpath>/tools/calibrate_cvec.py` (e.g., `own-serve-*/tools/calibrate_cvec.py`) before falling back to `<AppRoot>/tools/calibrate_cvec.py`.
- **Documentation & unit tests (`docs/ARCHITECTURE.md`, `docs/ARCHITECTURE.ja.md`, `tests/archi_m5_launcher_test.cpp`)**:
  - Synchronized the `architec-m5.exe` embedded SPIR-V count to the measured `5` images (`916,256 B`, `155` entry points, `ContractionOff == 0`, `NoContraction == 0`).
  - Expanded `archi_m5_launcher_test` to **104 assertions** covering external M5 default resolution, `pack_dir` `3072d` CVec detection, `serve_pythonpath`-first `calibrate_cvec.py` lookup, and isolated `discover_model_packs` safety (`archi_launcher_test` `921/921` PASS, `archi_ds4_launcher_test` `225/225` PASS).

## [1.14.0] - 2026-12-19

**Promotes `ArcHitecture-M5` (`Mistral 5 Nano Preview` / `NemoChonk-Nano-95B-A7B-Preview` 95B-A7B `MXFP4`, text-only) to a first-class Engine, CLI, and 6-Preset Factory Profile (`X / H / N / M5 / L / S`) with PII-free bundled Factory expert profile, safe automatic `--pack-cache`, `reasoning_effort` (`none` = instant `0.26 s` TTFT), and `3072d` × 3-stream Rank-2 Control Vector integration.**

All existing inference kernels (`engine/` inference kernels, `engine_q4/`, `engine_ds4/`, `include/`, `include_q4/`, and `own/runtime/eviction_guard_b70.hpp`) remain **0-line modified** from `v1.13.0`, preserving byte-identical embedded SYCL SPIR-V images on `architec.exe` (`92 images / 13,340,924 B`), `architec-q4.exe` (`96 images / 13,440,028 B`), and `architec-ds4.exe` (`7 images / 2,509,548 B`, `ContractionOff == 0`), with `ContractionOff == 0` on `architec-m5.exe` (`5` SPIR-V images, `916,256 B`, `155` entry points).

### Added
- **`ArcHitecture-M5` (`Mistral 5 Nano Preview` / `NemoChonk-Nano-95B-A7B-Preview` 95B-A7B `MXFP4`, text-only) full GUI/CLI/profile promotion**:
  - Added standalone MIT `architec-m5.exe` (`engine_m5/`, `own/m5/`) to the formal 6-preset Factory Profile suite (`X / H / N / M5 / L / S`), `tools/prepare_model.py` (`--model m5-nano`), `download_model.bat`, `start.bat`, `config/architec-m5.example.json`, and `tools/package_release.py` (`5` SPIR-V modules, `ContractionOff == 0`, zero changes to `architec.exe`, `architec-q4.exe`, or `architec-ds4.exe`).
  - Bundled PII-free Factory expert routing profile (`assets/m5-expert-profile-factory.json`, 28 MoE layers / 512 experts) with 2-tier Personal → Factory resolution for out-of-the-box **`90.0%` L1 hit rate** (`40.9–44.8 tok/s` decode, **`14.9–16.4 s`** warm pack boot, `35.5–48.6 GiB` free RAM on 64 GB + Arc Pro B70).
  - Integrated safe automatic `--pack-cache` (`m5_v3_fastload.pack`) NVMe/free-space policy with direct-load fallback, extended first-time pack build readiness timeout (~`150 s`), `reasoning_effort` (`auto`/`none`/`low`/`high`/`max`; `none` = **`0.26 s`** instant TTFT), Language Guard disabled badge (native `0` non-CP932 leakage), `images: false` text-only handling, and `3072d` × 3-stream Rank-2 Control Vector (`L=4..35`) calibration integration.
  - Added `tests/archi_m5_launcher_test.cpp` and synchronized bilingual docs (`README`, `GUI`, `CLI`, `BENCHMARKS`, `ARCHITECTURE`, `NOTICE`, `THIRD_PARTY_NOTICES.md`).
- Added `--version` / `-V` CLI flag to `architec-m5.exe` (`architec-m5-1.14.0`).

### Changed
- Bumped `ARCHI_CORE_VERSION` to `architec-core-1.14.0` and `architec-m5` engine version to `architec-m5-1.14.0`.

## [1.13.0] - 2026-12-18

**Major `ArcHitecture-X` (`DeepSeek-V4.1` 748B) Engine Turbo Acceleration (up to `21.27 tok/s` sustained coding / `2.63x` vs `v1.12.0`, `17.11 tok/s` 3-task average, ~60% faster initial load, up to `21.7x` multi-turn TTFT reduction), `5120d` `mHC` 4-Stream ControlVector Support, Major Win32 GUI Launcher UX Upgrade (2-Tier Factory/Personal Profiles, 4-Tier Speed Mode, Temperature & Reasoning Budget, Hardware Diagnosis & Overspec Warnings, 4-Step Setup Assistant), and Deterministic AI Agent PC Optimization Runbook.**

Mainline `engine/` (including `engine/app/launcher_main.cpp` and `engine/app/vision_main.cpp`), `engine_q4/`, `include/`, `include_q4/`, and `own/runtime/eviction_guard_b70.hpp` remain **0-line modified** from `v1.12.0`, preserving byte-identical embedded SYCL SPIR-V images on both `architec.exe` (`92 images / 13,340,924 B`) and `architec-q4.exe` (`96 images / 13,440,028 B`), with `ContractionOff == 0` on `architec-ds4.exe`.

### Added
- **`ArcHitecture-X` (`DeepSeek-V4.1` 748B) multi-stage throughput & latency acceleration (`engine_ds4/`, `own/ds4/`, `tools/`)**:
  - **Turn-Boundary `SWA-128` + `CSA2` KV Snapshots**: 4-slot host ring checkpointing (`~11.25 MiB/slot`) across pre-`<think>` and turn-end boundaries cuts multi-turn TTFT by up to **`21.7x`** (`85.81 s -> 3.95 s` at 15K context), with strict ControlVector state-key matching (`cvec_on`, `cvec_scale1`, `cvec_scale2`) so toggling or rescaling Control Vectors within a conversation never reuses stale steered KV states.
  - **Compact `DSpark` Offline Quantizer (`architec-ds4-quant.exe`, `tools/ds4_quantize_dspark.py`)**: Pure-MIT CPU quantizer converting the 9 `MXFP4` `DSpark` routed expert tensors to `IQ2_XXS`, `IQ1_S`, or `IQ2_S` while preserving all 69 non-expert tensors byte-identically, freeing **`+3.5 to +4.3 GiB`** of B70 VRAM (`+493 to +607` L1 expert slots).
  - **Official Raw `MXFP8` Engram Streaming Packer & Xe2 SLM Kernel (`tools/ds4_pack_engram_mxfp8.py`, `own/ds4/kernels/engram_ds4_b70.hpp`)**: Single-pass streaming packer (`< 4 GiB` peak RAM) and Xe2 SLM 256-LUT `UE8M0` dequantization kernel (`0-ULP` parity with Python reference, automatic `Q5_K` / `MXFP8` dual-format detection).
  - **Multimodal-Safe `P320` Expert Pruning & Global Knapsack STRP (`tools/ds4_prune_experts.py`, `--dump-router-stats`)**: Prunes 384 -> 320 experts with triple Vision/Tool protection floors (retaining `99.16%` text and `99.48%` Vision routing mass while keeping all 128 `DSpark` experts untouched) and pure `text_counts` / domain-balanced global 0-1 knapsack STRP profiles.
  - **Direct Pinned Host USM L2 Zero-Copy DMA & Dual-Queue / 2x2 L3 Overlap (`own/ds4/memory/`, `engine_ds4/core/ds4_engine.hpp`)**: Eliminates per-round DDR5 staging copies via Direct Level Zero Host USM L2 (`--l2-gpu-split 1.0`, guarded by physical RAM + 6.0 GiB WDDM commit clamps), paired with a dedicated `q_copy_` Copy Engine queue and 2x2 lookahead L3 NVMe/H2D pipeline overlap.
  - **Lossless `temp > 0` Speculative Rejection Sampling & Sync-Free `DSpark` (`engine_ds4/app/ds4_sampler.hpp`, `own/ds4/kernels/dspark_draft_b70.hpp`)**: Exact rejection sampling at `temperature > 0` with native `draft_max=5, p_min=0.45` peak tuning and GPU-side zero-host-sync `DsparkBuildPackedTasksKernel` (`ContractionOff == 0`).
  - **L3-Spill-Free Dynamic L1 VRAM Promotion & Opt-In Active-Expert Speed Modes (`--l1-dynamic-promote`, `--expert-used`, `--expert-cum-mass`)**: 3-pass victim selection pinning the top 40% STRP core prevents L3 eviction spill while lifting L1 hit rates; strictly opt-in (CLI default remains 100% lossless `Top-6`, Static L1). Verified on Desktop B70 (`UD-IQ1_S P320` + `MXFP8`): coding (`eval_cpp`) sustained up to **`21.27 tok/s`** (`2.63x` vs `v1.12.0`), 3-task average up to **`17.11 tok/s`**, Japanese prose **`12.6–15.8 tok/s`**, initial load time reduced by **~60%** (~`104–115 s`), and 100% quality pass (**`8/8`** hard reasoning, 5-turn parallel `｜DSML｜` Agent, **`6/6`** strict `json_schema`, **`6/6`** real-image Vision, `non_jis = 0`).
  - **Dual-NVMe Mirror Byte-Size Fail-Closed Guard (`own/ds4/memory/dual_nvme_expert_reader.hpp`)**: Rejects mismatched primary/mirror `experts.bin` byte lengths fail-closed at load time.
- **`ArcHitecture-X` (`DeepSeek-V4.1` 5120d / `mHC` 4-stream) ControlVector steering & offline self-calibration (`own/ds4/runtime/cvec_tap_ds4.hpp`, `own/ds4/kernels/cvec_ds4_b70.hpp`, `engine_ds4/`, `own/serve/control_vector.py`, `tools/calibrate_cvec.py`)**:
  - Added `"deepseek41-5120d"` (`dim=5120`, `n_layers=40`, `layers=(4, 36)`) to `control_vector.py` and unlocked `ArcHitecture-X` ControlVector steering and one-click self-calibration in the GUI launcher while keeping default strictly OFF.
  - Implemented `ACVI`/`ACVT v1` residual tap at the CED-unpruned last prompt token (`pos = T - 1`) across all 40 layers, and SYCL `mHC` 4-stream mean projection / uniform 4-stream broadcast steering (`\bar{h}_L = \frac{1}{4}\sum_{s=0}^3 H_{L,s}`) with 0-ULP bypass when inactive and `ContractionOff == 0`.
- **Win32 GUI Launcher UX overhaul (`own/launcher/launcher_config.hpp`, `own/launcher/env_detector.hpp`, `own/launcher/launcher_ui.hpp`)**:
  - **2-Tier Profile UI**: 5 read-only factory presets (`X / H / N / L / S`) plus personal profile management (`config/profiles/<name>.json`: save new, overwrite selected, delete) with strict overwrite protection for factory presets and `prod-architec-*.json`.
  - **4-Tier `ArcHitecture-X` Speed Mode selector**: `Lossless (Top-6)` (engine CLI default), `Smart Hybrid`, `Turbo 20+ (Top-5)`, and `Max Speed (Top-4)`, paired with a lightweight `POST /v1/conv/reset` -> `RESET` hook that restores the initial STRP L1 core when Dynamic L1 is active.
  - **Default Temperature & Reasoning Budget controls**: GUI + JSON + `own/serve/server.py` wiring for `default_temperature` (auto or `0.0..2.0`), `reasoning_budget_tokens` (`0` unlimited / `1024..16384`), and `default_enable_thinking: false` (Thinking OFF).
  - **Startup Hardware Scale Diagnosis & Overspec Warnings**: pure Win32 / dynamic DXGI (0 GPU DLL PE imports) + `IOCTL_STORAGE_GET_DEVICE_NUMBER` / `IOCTL_STORAGE_QUERY_PROPERTY` (`NVMe` vs `SATA` / `USB`, distinct physical disk detection), emitted to `logs/hardware-diagnosis.json` with top warning banner and launch confirmation dialog.
  - **4-Step `ArcHitecture-X` Setup Assistant**: traffic-light status dialog (`Green` / `Yellow` / `Red`) checking primary NVMe pack, distinct-physical-NVMe mirror & byte parity, DSpark + Tokenizer + Vision assets, and RAM / pagefile commit headroom.
- **Headless PC diagnostics & deterministic AI Agent Optimization Runbook (`tools/diagnose_pc.py`, `docs/AI_AGENT_OPTIMIZATION_MANUAL_JA.md`, `docs/AI_AGENT_OPTIMIZATION_MANUAL_EN.md`)**:
  - Pure-stdlib CLI `tools/diagnose_pc.py --json --validate-schema` emitting `architec.pc_diagnosis.v1` JSON for autonomous local (`Qwen4` 35B / `Qwen3.8`) and cloud (`Gemini` / `Claude`) agents.
  - Bilingual deterministic 4-step runbook covering diagnostic JSON capture, numeric threshold if-then profile decision table, smoke-test pass criteria (`vram_free_mib >= 1100`, `ws_bloat_gib <= 0.05`, `error_count == 0`), atomic save to `config/profiles/ai-optimized.json`, and rollback procedure.

### Changed
- Bumped `ARCHI_CORE_VERSION` to `architec-core-1.13.0` and DS4 engine version to `architec-ds4-1.13.0` (`engine/` and `engine_q4/` sources remain 0-line changed).
- Added `architec-ds4-quant.exe`, `tools/diagnose_pc.py`, `tools/calibrate_cvec.py`, and `docs/AI_AGENT_OPTIMIZATION_MANUAL_{JA,EN}.md` to `tools/package_release.py` binary release bundle.

## [1.12.0] - 2026-12-17

**Flagship 3-Tier `ArcHitecture-X` Profile (`DeepSeek-V4.1-Flash-1214` 748B MoE on 64 GB RAM + 32 GB Intel Arc Pro B70 + Dual-NVMe)** and **Built-in Idle VRAM Eviction Guard & Console QuickEdit Freeze Prevention** across all discrete Arc Pro engines.

Mainline `engine/`, `engine_q4/`, `include/`, and `include_q4/` remain **0-line modified**, preserving byte-identical embedded SYCL SPIR-V images on both `architec.exe` (`92 images / 13,340,924 B / 2,456 entries / ContractionOff 13/275`) and `architec-q4.exe` (`96 images / 13,440,028 B / 2,480 entries / ContractionOff 13/275`).

### Added
- **Flagship 3-tier `ArcHitecture-X` engine & pure-CPU Vision (`architec-ds4.exe`, `architec-ds4-vision.exe`, `engine_ds4/`, `own/ds4/`)**:
  - Dedicated 3-tier memory hierarchy (L1 32 GB VRAM / L2 42.5 GB Hybrid GPU+CPU RAM / L3 Dual-NVMe `FILE_FLAG_NO_BUFFERING` Direct I/O with 4096 B pinned host USM and learned routing profile) for `DeepSeek-V4.1-Flash-1214` (`UD-IQ2_XXS`, 748B MoE).
  - Full 40-layer `CED-40` + `CSA2` FP4 Global KV + `SWA-128` sliding-window attention + `Engram` sparse memory + lossless `DSpark` speculative drafting (`384/384` exact token parity, up to `8.54 tok/s` decode and `220.4 tok/s` prefill, verified `3/3` three-depth Needle retrieval across `64K`, `128K`, `256K`, and `507,905`-token long contexts and `6,000`-token continuous endurance with `0 B` heap leak and `0` WDDM TDR events).
  - Native `｜DSML｜` parallel Tool Calling (`own/serve/ds41_codec.py`), multi-image pure-CPU `DeepSeek-ViT` Vision (`architec-ds4-vision.exe`, `0 B` VRAM, runtime AVX-512/AVX2 dispatch), and `--serve` OpenAI-compatible API (`architec-x-deepseek41`).
- **Built-in B70 idle VRAM eviction guard & Win32 Console QuickEdit freeze protection (`own/runtime/eviction_guard_b70.hpp`, `own/serve/winjob.py`)**:
  - Automatically clears Windows Console `ENABLE_QUICK_EDIT_MODE` on startup so accidental console selection never freezes stdout or keep-alive loops.
  - Adds a 25-second idle GPU heartbeat (64 B `gpu_memset`, `0 B` SPIR-V overhead) and a locked Win32 100 ms deadman/pressure breaker with Stage-1 cold L2 release to eliminate idle WDDM VRAM eviction (`0 B` steady eviction over 180 s idle) and prevent host OOM storms while remaining race-free under `--batch 4` parallel decode.
- **Win32 GUI Launcher & release packaging integration (`own/launcher/*`, `tools/package_release.py`, `tests/archi_ds4_launcher_test.cpp`)**:
  - Adds `[ArcHitecture-X]` detection and engine/vision auto-resolution (`architec-ds4.exe` / `architec-ds4-vision.exe`), automatic `keepwarm_s = 0` default (relying on the built-in USM heartbeat without waking NVMe), automatic exclusion of Qwen-specific Control Vector / Loop flags, standalone launcher CTest (`111` assertions), and 10-binary zero-DLL release verification.

### Changed
- **Ephemeral Vision temp directory isolation (`own/serve/vision_ipc.py`)**:
  - `work_dir()` now prioritizes `%TEMP%` (when path contains no spaces) before `cwd` so transient `vis-*` directories no longer accumulate inside the server launch folder.
- Bumped `ARCHI_CORE_VERSION` to `architec-core-1.12.0`, Q4 engine version to `architec-q4-1.12.0`, and DS4 engine version to `architec-ds4-1.12.0` (`architec-vision.exe`, `architec-launcher.exe` retain `1.3.0`; `architec-ds4-vision.exe` `1.0.0`).

## [1.11.0] - 2026-12-15

**Single-Model Dual-Mode Rank-2 Self-Calibrated Control Vectors with Single-Pass Fused Xe2 SYCL Orthogonal Projection** across all 5 profiles (`ArcHitecture-H` / `L` 2560d and `ArcHitecture-F` / `F-loop` / `S` 2048d). A Control Vector can now be calibrated offline from the currently selected base model in both Direct and Thinking modes, steered along two orthonormal axes in one fused GPU pass, and rescaled at runtime without any graph recapture.

### Added
- **Rank-2 Control Vector GGUF schema v2 & single-pass fused Xe2 SYCL orthogonal projection (`own/kernels/cvec_b70.hpp`, `own/kernels/prefill_elem_b70.hpp`, `own/q4/kernels/*`, `own/runtime/kv_grow_b70.hpp`)**:
  - Optional `direction2.<L>` second orthonormal basis tensor with load-time FP64 re-orthogonalization, extended metadata (`controlvector.rank`, `recommended_scale2`, `scale2_ratio`, `basis_type`), and 100% backward compatibility (`0-ULP`) for existing Rank-1 GGUF files.
  - Single-pass fused dual dot-product SYCL kernels on both `architec.exe` (2560d) and `architec-q4.exe` (2048d), with host-mapped USM `RuntimeControlState::cvec_scale2` binding so dynamic scale updates trigger zero SYCL Command Graph recaptures.
  - New `--cvec-scale2 <f32>` engine/server CLI flag and `--serve` protocol `cvec_scale2` key with per-slot isolation.
- **Single-model Dual-Mode Rank-2 self-calibration pipeline (`tools/calibrate_cvec.py`, `own/serve/cvec_calib_presets.py`)**:
  - Automatic Dual-Mode residual tapping (Direct Mode + Thinking Mode) for reasoning-capable models, with per-mode FP64 benign-mean centering, per-mode Gram-Schmidt capability / Tool Calling / Japanese subspace protection, causal middle-layer windowing (`--layer-window auto`, e.g. `L8..L33` on a 40-layer model and `L10..L40` on a 48-layer model), split-half SNR and innovation degeneracy guards with graceful Rank-1 fallback.
  - New options `--rank auto|1|2`, `--layer-window auto|S:E`, `--think-prefix`, `--recommended-scale2`, `--scale2-ratio`; empirically calibrated asymmetric defaults (`over_refusal` / `composite`: `scale=1.25, scale2=1.0625, scale2_ratio=0.85`; `ja_natural`: `scale=0.45, scale2=0.0`).

### Changed
- **Serve API & Win32 GUI transparent Rank-2 integration (`own/serve/control_vector.py`, `own/serve/server.py`, `own/launcher/*`)**:
  - `inspect_cvec_gguf_header()` validates `direction2.<L>` and reads Rank-2 metadata; `GET` / `POST /v1/internal/cvec` and per-request overrides (`control_vector.scale2` / `cvec_scale2`) support linked (`scale2 = scale * scale2_ratio`) and independent second-axis control without double scaling.
  - The Win32 GUI keeps the single-input scale UX while displaying live linked values (`Rank-2 Dual-Mode (L8..33, s1=1.25 / s2=1.06)`), tracks two-phase calibration progress (`Phase 1/2: Direct Mode Tap...` -> `Phase 2/2: Thinking Mode Tap...` -> `Calibrating Rank-2 Subspace...`), and tunes UMA budgets (`over_refusal=12`, `ja_natural=12`, `composite=6` pairs + `10` anchors, `--expert-cache 1024`, `--tap-chunk-tokens 560`) for 32 GB integrated laptops.
- **Documentation**: synchronized bilingual `README.{md,ja.md}`, `docs/CLI.{md,ja.md}`, `docs/GUI.{md,ja.md}`, and `docs/ARCHITECTURE.{md,ja.md}` for Rank-2 Control Vectors.
- Bumped `ARCHI_CORE_VERSION` to `architec-core-1.11.0` and Q4 engine version to `architec-q4-1.11.0`.

## [1.10.0] - 2026-12-14

**Self-Calibrated Control Vectors (Offline, Single-Model, Zero External Weights) & One-Click Win32 GUI Integration** across all 5 profiles (`ArcHitecture-H` / `L` 2560d and `ArcHitecture-F` / `F-loop` / `S` 2048d). Users can now calibrate model-native Control Vector `.gguf` files directly from the currently selected local model without downloading any external derivative teacher model, with automatic GGUF metadata synchronization (`recommended_scale` and effective layer range) and Tool Calling subspace protection.

Mainline `engine/`, `include/`, `own/kernels/`, `own/weights/`, `own/memory/`, and `own/q4/kernels/` remain **0-line modified**, preserving byte-identical embedded SYCL SPIR-V images on both `architec.exe` (`92 images / 13,315,068 B / 2,453 entries / ContractionOff 13/275`) and `architec-q4.exe` (`96 images / 13,413,756 B / 2,477 entries / ContractionOff 13/275`).

### Added
- **Engine-native prefill residual tap (`own/runtime/cvec_tap_b70.hpp`, `own/q4/runtime/cvec_tap_q4.hpp`)**:
  - Adds offline `--cvec-tap-in <jsonl>` and `--cvec-tap-out <acvt>` options to both `architec.exe` (2560d) and `architec-q4.exe` (2048d), capturing per-layer residual activations at prefill completion (`ACVT` binary format) with automatic FP16 prefill lock during tap mode and zero runtime overhead when inactive (`tap_active() == false`).
- **Stdlib-only self-calibration CLI & preset suite (`tools/calibrate_cvec.py`, `own/serve/cvec_calib_presets.py`)**:
  - Pure Python stdlib PCA/SVD direction extraction with **Anchor + Tool Calling JSON subspace Gram-Schmidt orthogonalization**, automatic SNR/CV layer-range selection, 3-stage post-generation self-check (finite/unit-norm check, CV quality gate, and live short-generation sanity smoke), atomic `.part` write, and embedded GGUF metadata (`controlvector.recommended_scale`, `controlvector.layer_start`, `controlvector.layer_end`, `controlvector.preset`, `controlvector.method`).
  - Ships 3 built-in presets (`over_refusal` / recommended scale `0.75`, `ja_natural` / `0.45`, `composite` / `0.50`) plus `custom` (`.jsonl` contrastive pairs), plus balanced token-budget chunking (`--tap-chunk-tokens`, `--tap-chunk-size`, `--smoke-max-new`) so integrated 32 GB UMA laptops finish within `<= 90 s` while preserving `>= 3.00 GiB` available RAM.
- **Win32 GUI one-click Control Vector calibration (`own/launcher/launcher_config.hpp`, `own/launcher/launcher_ui.hpp`, `own/launcher/log_engine.hpp`)**:
  - Adds `RunMode::CvecCalibrate` with automatic 5-profile engine/pack/tokenizer resolution and iGPU UMA vs discrete GPU parameter tuning.
  - **Flow 1 (Smart prompt when missing)**: Enabling Control Vector without a matching `.gguf` prompts to auto-generate offline from the current model, binds recommended scale/layers, and starts the server; existing teacher `.gguf` files are never overwritten (`models\control_vectors\<family>-selfcalib-<preset>.gguf` coexistence).
  - **Flow 2 (Advanced tab panel)**: Preset combo box (`over_refusal`, `ja_natural`, `composite`, `custom .jsonl`), generate/cancel toggle button, real-time `[calib ...]` progress bar and status log, duplicate-launch refusal while server or port is busy, and Job Object process-tree teardown with `.part` cleanup on cancel or failure.

### Changed
- **Automatic GGUF metadata sync (`own/serve/control_vector.py`, `own/launcher/launcher_config.hpp`)**:
  - `inspect_cvec_gguf_header()` and `resolve_cvec_config()` automatically adopt `controlvector.recommended_scale` and `[layer_start, layer_end]` from self-calibrated GGUFs unless explicitly overridden via CLI/JSON; existing teacher GGUFs without these keys retain `scale=1.0` and `[4, 44]`/`[4, 36]` for 100% backward compatibility.
- **Documentation & tests (`docs/GUI.{md,ja.md}`, `docs/CLI.{md,ja.md}`, `README.{md,ja.md}`, `tests/archi_launcher_test.cpp`, `own/serve/test_control_vector.py`, `tests/test_calibrate_cvec.py`)**:
  - Synchronized bilingual GUI/CLI documentation for self-calibrated Control Vectors and expanded `archi_launcher_test` to **852 assertions** (`46/46` CTest default + forced AVX2).
- Bumped `ARCHI_CORE_VERSION` to `architec-core-1.10.0` and Q4 engine version to `architec-q4-1.10.0` (`architec-vision.exe` and `architec-launcher.exe` retain their `1.3.0` embedded version strings).

## [1.9.0] - 2026-12-13

Japanese **Language Guard v2** for `Qwen4-35B-A3B` profiles (`ArcHitecture-F`, `ArcHitecture-F-loop`, `ArcHitecture-S`), targeting camouflaged cross-lingual leakage (JIS-internal Chinese variants, Chinese-only lexicon and onomatopoeia, space-prefixed English function words, Hangul UTF-8 fragments, topical-mention false guard releases, and `<think>` cross-lingual drift) with zero model weight edits and zero extra resident GPU VRAM.

The `Qwen3.8-Flash-Next` mainline (`engine/`, `include/`, `own/{kernels,runtime,weights,memory}/`, `archi_kernels_cpu`) and Q4 GPU kernels (`own/q4/kernels/`) remain **0-line modified**, preserving byte-identical embedded SPIR-V images on both `architec.exe` (`92 images / 13,315,068 B / 2,453 entries / ContractionOff 13/275`) and `architec-q4.exe` (`96 images / 13,413,756 B / 2,477 entries / ContractionOff 13/275`).

### Added
- **Language Guard v2 vocabulary lexicon (`own/serve/qwenese_lexicon.py`, `own/serve/lang_guard.py`)**:
  - Pure-stdlib static classification tables verified for zero false positives against modern Japanese corpora and common shared Japanese-Chinese vocabulary: JIS-internal Chinese variants (`ja_zh_variant`, including JIS X 0213 level-4 simplified variant `肤`), Chinese-only lexicon and onomatopoeia (`ja_zh_lex`), Hangul-exclusive UTF-8 leading 2-byte fragments (`0xEA 0xB0..0xED 0x9E`), kana+ASCII chimeras (`ja_chimera`), and space-prefixed English function words after Japanese text (`ctx_bias_mask`).
  - Retains the `-5.0` soft-penalty design in `auto` mode so linguistic explanations and classical quotes remain natural (strict suppression remains available via `ja-hard`), with independent Kill-Switch `ARCHI_LANG_GUARD_V2_LEX=0`.
- **Think-Lite Guard inside `<think>` (`own/q4/runtime/lang_guard_b70.hpp`, `own/q4/runtime/serve_protocol_b70.hpp`, `own/serve/lang_guard.py`)**:
  - Adds `BiasPhase::ThinkLite` (`INFO bias_think_lite=1`): applies half-strength (`0.5x`) static foreign penalties inside `<think>` blocks while keeping `ctx_bias` (`0.0f` for English, math, and code) completely free, transitioning to full `1.0x` after `</think>` to prevent Chinese reasoning drift from leaking into Japanese answers (Kill-Switch `ARCHI_LANG_GUARD_THINK_LITE=0`).

### Changed
- **Qwen4 out-of-the-box defaults & strict output-intent detection (`tools/prepare_model.py`, `own/serve/lang_guard.py`, `own/serve/server.py`, `own/launcher/launcher_config.hpp`)**:
  - `prepare_model.py` now emits `"lang_guard": {"enabled": true, "mode": "auto", "relax_consecutive_hits": 0}` and `"top_nsigma": 1.2` by default for `Qwen4-35B-A3B` profiles (`ArcHitecture-H` / `L` defaults remain unchanged).
  - GUI launcher synchronizes `top_nsigma=1.2` and `relax_consecutive_hits=0` when Language Guard is enabled on `Qwen4` profiles.
  - Tightened `detect_output_intent()` so mentioning foreign languages as a topic in Japanese prompts no longer triggers full guard release (`0/30` false releases), while explicit translation and foreign-language output requests still auto-release (`27/27`).
  - Changed default `relax_consecutive_hits` from `3` to `0` so mid-answer quotes do not permanently disable the guard for the remainder of a response.
  - `ARCHI_TOP_NSIGMA<=0` now acts as a Kill-Switch overriding config `"top_nsigma"` when CLI `--top-nsigma` is not explicitly passed.
- Bumped `ARCHI_CORE_VERSION` to `architec-core-1.9.0` and Q4 engine version to `architec-q4-1.9.0` (`architec-vision.exe` and `architec-launcher.exe` retain their `1.3.0` embedded version strings).

### Fixed
- **Built-in ChatML fallback for Qwen4 when `jinja2` is absent (`own/serve/chat_codec.py`)**:
  - Detects Qwen4 chat templates even without `jinja2` and emits `<think></think>` (merging `Reasoning effort is set to <effort>.` with any leading `system` message and tool specs into a single `system` block) for non-thinking requests, eliminating English thinking leaks on minimal Python environments while keeping Qwen3.8 and `tokenizer_dir=None` fallback output byte-identical.

## [1.8.1] - 2026-12-13

Patch release fixing `Qwen4-35B-A3B` startup from the native Win32 GUI launcher (`architec-launcher.exe`) on multi-version installations where `Qwen3.8-Flash-Next` learned expert profiles or legacy versioned configs coexist.

All inference engines and vision binaries (`architec.exe`, `architec-q4.exe`, `architec-vision.exe`) remain **0-line modified** and **1-byte identical** to `v1.8.0` (both embedded SYCL SPIR-V bundles unchanged).

### Fixed
- **GUI launcher `Qwen4-35B-A3B` companion synchronization (`own/launcher/launcher_config.hpp`, `own/launcher/json_lite.hpp`)**:
  - Automatically synchronizes `--expert-profile` (with `STRP` v1 header dimension validation `40x256` vs `48x512`, removing mismatched profiles when absent), `expert_profile_save`, `conversation_save`, `--mtp` (`auto` for `Qwen4`, `models/mtp/rt` when switching back to `Qwen3.8`), and `vision.mmproj` (`mmproj-*qwen4*Q8_0*.gguf` <-> `mmproj-*qwen3.8*Q8_0*.gguf`) whenever the user switches model packs in `architec-launcher.exe`.
  - Prevents cross-architecture `48x512` vs `40x256` expert-profile load failures that previously left the server process running without loading the `Qwen4` engine.
- **Active `START-HERE` config and `own-serve-*` auto-detection priority (`own/launcher/launcher_config.hpp`, `own/launcher/env_detector.hpp`)**:
  - Prioritizes the config JSON and `own-serve-*` directory referenced by the highest-numbered `START-HERE<N>.bat` (and falls back to `server.py` capability scoring before version sorting), preventing older historical folders from overriding newer installations.
- **Unit tests (`tests/archi_launcher_test.cpp`)**:
  - Expanded `archi_launcher_test` to **776 assertions** covering bidirectional `Qwen3.8 <-> Qwen4` companion synchronization, `STRP` v1 dimension mismatch handling, and active `START-HERE` config/`own-serve` selection.

## [1.8.0] - 2026-12-13

`ArcHitecture-S` (Core Ultra 200V / 32 GB Unified Memory Architecture / Intel Arc 140V 16 GB iGPU) zero-stall direct L1 `usm_host` async hot-swap, routing-calibrated layer-asymmetric `STRP` v1 expert profile builder (`tools/build_pack.py profile --from-routing`), 64K long-context UMA preset (`arc-140v-uma-32gb-64k`), and confidential zero-disk `--ephemeral` execution mode (`0 B` SSD persistence + exit volatile buffer zero-clear).

The `Qwen3.8-Flash-Next` mainline (`engine/`, `include/`, `own/{kernels,runtime,weights,memory}/`, `archi_kernels_cpu`) remains **0-line modified**, preserving byte-identical SPIR-V images on both `architec.exe` (`92 images / 13,315,068 B / 2,453 entries / ContractionOff 13/275`) and `architec-q4.exe` (`96 images / 13,413,756 B / 2,477 entries / ContractionOff 13/275`).

### Added
- **Zero-stall direct L1 `usm_host` async hot-swap (`own/q4/` & `engine_q4/`)**:
  - Background worker promotes cold routed experts directly into L1 zero-copy `usm_host` slots between decode bursts via `DirectColdReader::read_for_async_hotswap` (`L2` volatile ring hit -> lock-free TLS `FILE_FLAG_NO_BUFFERING` SSD pread fallback), preserving evicted L1 residents in the L2 ring (`try_put_victim`) without synchronous decode stalls (default ON on integrated UMA GPUs with `--mtp`; Kill-Switch `ARCHI_UMA_L1_HOTSWAP=0`).
  - Lifts sustained 17 W PL1 throughput on Core Ultra 7 258V (`32 GB` LPDDR5X-8533 UMA) to **21.55 tok/s** end-to-end wall (**+8.3%**) and **24.33 tok/s** engine decode (**+6.6%**, Python coding **28.25 tok/s**, cold first-turn decode **+10.7%**) while maintaining `>= 3.0 GiB` free physical RAM and `0-ULP` deterministic parity.
- **Routing-calibrated `STRP` v1 expert profile builder (`tools/build_pack.py profile --from-routing`)**:
  - Pure-stdlib subcommand aggregates binary `--routing-out` traces into a layer-asymmetric `STRP` v1 initial expert profile with a configurable per-layer floor (`--min-per-layer`, default `176`).
- **64K long-context UMA preset & `--max-context` override (`tools/prepare_model.py`, `own/serve/server.py`, `own/launcher/`)**:
  - Added `arc-140v-uma-32gb-64k` (`--max-context 65536 --kv int8`, aliases `258v-64k` / `uma-64k`) across `prepare_model.py`, `own/serve/server.py`, and the native Win32 GUI launcher while keeping `32K` (`32768`) as the default `arc-140v-uma-32gb` preset.
- **Confidential zero-disk `--ephemeral` mode (`own/q4/runtime/q4_ephemeral_q4.hpp`, `own/serve/`, `own/launcher/`)**:
  - Added `--ephemeral` / `--no-ephemeral` (`ARCHI_EPHEMERAL=1`) across `architec-q4.exe`, `own/serve/server.py`, `tools/prepare_model.py`, and `architec-launcher.exe`.
  - Guarantees **0 B** written to disk for server/engine logs, `.arcv` conversation checkpoints, learned expert profiles, routing/trace dumps, or launcher active-config files, defers `architec-vision` temp directories until an image is actually encoded (zero-overwriting temporary buffers before unlinking), and scrubs volatile KV, prompt, token, logit, and session buffers via `SecureZeroMemory` on exit.

### Changed
- Bumped `ARCHI_CORE_VERSION` to `architec-core-1.8.0` and Q4 engine version to `architec-q4-1.8.0` (`engine/` remains 0-line modified; `architec-vision.exe` and `architec-launcher.exe` retain their `1.3.0` embedded version strings).

## [1.7.0] - 2026-12-12

Dimension-aware (`2560d` vs `2048d`) Control Vector GGUF auto-discovery, header validation, and unified `--cvec-preset auto` onboarding across all five model profiles (`ArcHitecture-H`, `ArcHitecture-L`, `ArcHitecture-F`, `ArcHitecture-F-loop`, `ArcHitecture-S`).

### Added
- **Unified 2560d / 2048d Control Vector preset discovery & import (`own/serve/control_vector.py`, `tools/prepare_model.py`, `own/launcher/`)**:
  - Pure-stdlib GGUF tensor header inspection validates hidden dimension and layer coverage (`2560d L4..44` for `Qwen3.8-Flash-Next` / `Gyro-M`; `2048d L4..36` for `Qwen4-35B-A3B`) before launch or import (`--cvec-from`, `--cvec-preset auto|off`), preventing cross-architecture mismatch while keeping Control Vectors disabled (`enabled: false`) by default.

## [1.6.0] - 2026-12-12

`ArcHitecture-Small` (Core Ultra 200V / 32 GB Unified Memory Architecture / Intel Arc 140V 16 GB iGPU) native 3-tier UMA zero-copy 1x path, frequency-calibrated `draft_vocab` (`tools/make_draft_vocab.py` + `--draft-vocab`), `qwen4-35b-a3b-iq4-xs` & `arc-140v-uma-32gb` onboarding presets, and zero-GPU-DLL iGPU UMA GUI auto-detection.

The `Qwen3.8-Flash-Next` mainline (`engine/`, `include/`, `own/{kernels,runtime,weights,memory}/`, `archi_kernels_cpu`) remains **0-line modified**, preserving byte-identical SPIR-V images on both `architec.exe` (`92 images / 13,315,068 B / 2,453 entries / ContractionOff 13/275`) and `architec-q4.exe` (`96 images / 13,413,756 B / 2,477 entries / ContractionOff 13/275`).

### Added
- **`ArcHitecture-Small`: 3-tier UMA zero-copy 1x memory hierarchy in `architec-q4.exe` (`own/q4/` & `engine_q4/`)**:
  - Automatic integrated GPU detection via `ext_oneapi_is_integrated_gpu` (`own/q4/runtime/q4_uma_policy_q4.hpp`; completely inactive on discrete GPUs, Kill-Switch `ARCHI_UMA_DISABLE=1`).
  - Empirical Windows WDDM residency budget control (`plan_uma_cache_budget`: `total_phys/2 + 1024 MiB` ceiling + real-time OS `avail_phys >= 3.0 GiB` reserve, override `ARCHI_UMA_WDDM_CAP_MIB`), SYCL Graph window minimization (`--spec 4 --suffix-draft 0 --lookup-chain 0`), CPU worker cap (`--pool-workers 3` to prevent GPU starvation), and `--pcie-frac 1.00` default.
  - **L1/L2/L3 zero-page-cache pipeline (`own/q4/memory/q4_uma_direct_loader.hpp`, `engine_q4/core/expert_cache_q4.cpp`)**:
    - **L1**: 4-thread `FILE_FLAG_NO_BUFFERING` direct 1x loader into 2 GiB-chunked 4 KiB-aligned `usm_host` slabs (`2,980–3,006 MB/s`, 0 OS page-cache duplication, `trim_ws` disabled on zero-copy slabs).
    - **L2**: bounded in-process non-WDDM Victim/LRU RAM cache inside `DirectColdReader` (up to `2,048 MiB`, dynamically capped to keep `avail_phys >= 3.5 GiB`, override `ARCHI_UMA_L2_MIB`).
    - **L3**: Windows `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` NVMe queue-depth parallel reader with upfront full-batch validation, `CancelIoEx` + synchronous drain safety, and mutex-protected L2 access, wrapped via `UmaDirectPrefillSource` / `UmaDirectDecodeSource` for **0.00 GiB** WorkingSet bloat during inference.
  - Verified on Intel Core Ultra 7 258V (32 GB LPDDR5X-8533 UMA, Arc 140V 16 GB, `UD-IQ4_XS` 32K, zero-flag): startup **`7.4–8.7 s`**, `avail_phys` **`3.17–4.17 GiB`** flat, PL2 burst peak **`31.2 tok/s`** (`30.64` wall) / 5-run consecutive pure decode **`28.2–31.6 tok/s`** (`26.07–28.71` wall), PL1 17W sustained **`18.93 -> 20.35 tok/s`** (5-run wall, 0% thermal drop), MTP OFF UMA vs Kill **`16.43` vs `12.48 tok/s (+31.7%)`**, and full E2E PASS (API, JA purity `0` contamination, strict `json_schema`, real-image Vision, 6,400-token `word4=98.95% / line4=100% / win32=99.84%`).
- **Frequency-calibrated `draft_vocab` (`tools/make_draft_vocab.py` & `--draft-vocab PATH|off`)**:
  - Pure-stdlib GGUF v2/v3 GPT-2 byte-level BPE subset generator protecting 100% of special tokens (`276/276`), byte fragments (`944/944`), Japanese kana/punctuation (`5,684/5,684`), and JIS CP932 single kanji (`3,773/3,773`), bundled in the binary release ZIP.
  - Host-side `O(N)` bounds & duplicate validation before GPU `gather_rows` (strict error on invalid/missing explicit `--draft-vocab` or `ARCHI_MTP_DRAFT_VOCAB`; 0-ULP and 0 B overhead when OFF/omitted).
  - Measured on 258V PL1 17W sustained (`UD-IQ4_XS` 32K): `32K` (`52.5 MiB`, `7.58x` compression) delivers **+5.9%** overall r2 wall speedup (**+7.9%** Japanese, acceptance `+3.1 pt`; `16K` Japanese **+28.9%**); discrete Arc Pro B70 keeps full vocab default (`off`).
- **Model catalog, presets & GUI iGPU UMA detection**:
  - Added `"qwen4-35b-a3b-iq4-xs"` (`UD-IQ4_XS` shard 1 + embedded `engram-IQ4_NL` shard 2, aliases `qwen4-iq4-xs` / `qwen4-small` / `archi-small`) and `"arc-140v-uma-32gb"` preset (aliases `arc-140v` / `140v` / `258v` / `core-ultra-200v` / `uma-32gb` / `small`) to `tools/prepare_model.py` (auto-selecting preset `recommended_model` and auto-generating `data/draft_vocab_ja_32768.bin` during full UMA setup), `download_model.bat`, and `own/launcher/env_detector.hpp`.
  - Added pure-Win32 `EnumDisplayDevicesW` (`user32.lib` only, 0 GPU DLL links) iGPU UMA adapter detection and preset recommendation to `architec-launcher.exe`.
- **Self-contained CTest expanded to 44/44**: added `archi_q4_uma_test` (dGPU invariance, kill-switch, WDDM budget cap, Direct I/O + `OVERLAPPED` batch validation, concurrent L2 cache, and `draft_vocab` host validation).

### Changed
- Updated the official MIT application icon to **v3 (Inner Slash Edition)** across `assets/{icon_master,favicon}.svg`, `tools/generate_launcher_icon.py`, and the embedded Win32 multi-size `own/launcher/architec_launcher.ico` (`16/32/48/256 px` RGBA PNG-in-ICO, front orbital arc cleanly overlapping the diagonal cyan slash with occlusion edge and cyan bounce rim).
- Bumped `ARCHI_CORE_VERSION` to `architec-core-1.6.0` and Q4 engine version to `architec-q4-1.6.0` (`engine/` remains 0-line modified; `architec-vision.exe` and `architec-launcher.exe` retain their `1.3.0` embedded version strings).
- Updated the `F-loop` `--loop-prefill same` startup note in `own/q4/runtime/startup_init_driver_b70.hpp` to accurately describe chunked looped prefill with `commit_p1` pass-0 anchor preservation.

## [1.5.0] - 2026-12-11

`ArcHitecture-F-loop` (Adaptive Looped `Qwen4-35B-A3B` on `architec-q4.exe`), post-Looped vectorized Xe2 bridge fusion, GUI/onboarding `--loop-adapter` integration, and full 7-axis symmetric benchmark (`H` vs `F` vs `F-loop`) release.

The `Qwen3.8-Flash-Next` mainline (`engine/`, `include/`, `own/{kernels,runtime,weights,memory}/`, `archi_kernels_cpu`) remains **0-line modified**, preserving byte-identical SPIR-V images on `architec.exe` (`92 images / 13,315,068 B / 2,453 entries / ContractionOff 13/275`).

### Added
- **Adaptive Looped Qwen4 (`ArcHitecture-F-loop`) in `architec-q4.exe`**:
  - Pure C++20 SafeTensors/JSON loader (`--loop-adapter`, `--loop-mode off|auto|fixed`, `--loop-passes 1|2|3`, `--loopcd-omega`, 3-channel Kill-Switches `ARCHITEC_DISABLE_LOOP` / `ARCHITEC_DISABLE_LOOP_FUSION` / `ARCHITEC_DISABLE_LOOP_ADAPTIVE`) with load-time pre-folded 4-stream entry & cross-pass mixers; 0 B extra VRAM and exact 0-ULP parity when OFF or `T=1`.
  - **`commit_p1` 1x KV/GDN cache**: fixed `pre_snap` / `p1_snap` anchor buffers keep context-dependent KV/GDN memory growth at **0 MiB (1.00x)** up to 128K/252K (`6,698 MiB` free at 128K, `4,944 MiB` free at 252K, all `10,240` experts resident on B70 32 GB) with 0 SYCL graph fallback warnings and `ContractionOff 13/275` delta=0.
  - **Zero-parameter `Auto` Gear (5 static SYCL subgraphs) + MTP anchor verification window (`W=1..8`)**: dynamic early exit via L27 4-stream HC syndrome (`p1 ~50%`, mean passes ~1.73–2.03), mathematically equivalent MTP parallel verification windows (`top1=3/3`, `0-ULP=2/3`), optional `LoopCD-Hidden` (`--loopcd-omega`), and full coexistence with `--batch auto` (4 slots), Language Guard, Top-$n\sigma$, Control Vector, and Vision (`smoke 5/5`, real-image Vision `6/6`).
  - **Post-Looped Xe2 optimization (`archi_q4_loop_xe`)**: coalesced `uint32` BF16-pair `lowrank_delta` + single-pass fused `entry`/`mixer` RMS-blend epilogues delivering 4-arm AB/BA speedups of **+4.81%** (`Auto`: `97.53 -> 102.22 tok/s`, floor **+3.46%**), **+3.81%** (`Fixed T=3`: `75.65 -> 78.53 tok/s`), and **+3.43%** (`Batch4 R2`: `134.00 -> 138.59 tok/s`).
  - **6,000-token long-output anti-collapse verified**: `T=2` (`word4=94.51%`, `line4=99.44%`, `win32=97.12%`), `T=3` (`word4=91.32%`, `line4=98.56%`, `win32=96.69%`), and `Auto` (`word4=95.48%`, `line4=100.0%`, `win32=96.55%`, `112.68 tok/s`, 0 infinite loops).
  - **GUI launcher & onboarding support**: added `--loop-adapter` / `--loop-mode` / `--loop-passes` configuration in `architec-launcher.exe` (663 assertions) and optional `rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B` download in `tools/prepare_model.py` (`--loop-adapter`; real `.safetensors` files remain strictly excluded from repo and release ZIPs, `safetensors_count=0`).
  - **Self-contained CTest expanded to 43/43**: added `archi_q4_loop_test` (1,852 GPU parity assertions; 1,911 real-sidecar parity checks at `1.19e-7` worst rel diff).
- **Native Win32 multi-size icon & EN/JA bilingual documentation suite**:
  - Embedded a self-authored MIT multi-size Win32 application icon (`16/32/48/256 px` RGBA PNG-in-ICO, `own/launcher/architec_launcher.ico`, `own/launcher/architec_launcher.rc`, deterministic stdlib generator/verifier `tools/generate_launcher_icon.py`, SVG masters `assets/{icon_master,favicon}.svg`) natively into `architec-launcher.exe`.
  - Added four bilingual user guides in English and Japanese (`docs/{GUI,CLI,BUILD,BENCHMARKS}.{md,ja.md}`) bundled into both the source and binary release archives.
- **Full 7-axis symmetric comparison (`H` vs `F` vs `F-loop`, Arc Pro B70 32 GB)**:
  - Measured across speed/parallelism, 24-question reasoning/code/math (`low` & `high`), 300-prompt Japanese + `T=1.0` thinking + 27-prompt foreign + 10-prompt knowledge, 32K–252K long-context, agent contract (smoke 5/5, Vision 6/6, Tool 8Q, structured 6Q), 6,000-tok long output, and memory/stability (`0` crashes, `0` 5xx, `0` graph warnings across all 3 models).
  - Confirmed complementary roles: **`H`** remains the default recommendation for maximum Japanese purity (`0/330` effective leakage), Tool Calling (`8/8`), and overall reliability; **`F`** leads raw speed, 128K/252K throughput (`103.8 / 106.8 tok/s`), and parallelism (`209.2 tok/s` at 64K 4-way = `7.07x` vs `H`); **`F-loop`** achieves top `high`-effort reasoning accuracy (`50.0%`, `+8.33 pt` over `F`; `12/13 = 92.3%` on completed responses) with `138.1 tok/s` 4-way parallelism (`4.67x` vs `H`).

### Changed
- Bumped `ARCHI_CORE_VERSION` to `architec-core-1.5.0` and Q4 engine version to `architec-q4-1.5.0` (`engine/` remains 0-line modified; `architec-vision.exe` and `architec-launcher.exe` retain their `1.3.0` embedded version strings).

## [1.4.0] - 2026-12-11

`ArcHitecture-F` (`architec-q4.exe`) architectural isolation, pre-Looped hot-path optimization, Stage 2d cold-JIT 4-way stability hardening, triple `.safetensors`/`.gguf_file` release safety gate, and Intel Arc B / Arc Pro B full VRAM-band preset release.

The `Qwen3.8-Flash-Next` mainline (`engine/`, `include/`, `own/{kernels,runtime,weights,memory}/`, `archi_kernels_cpu`) remains **0-line modified**, preserving byte-identical SPIR-V images on `architec.exe` (`92 images / 13,315,068 B / 2,453 entries / ContractionOff 13/275`).

### Added
- **Selective clean isolation of `engine_q4/` & `own/q4/` governance**:
  - Decoupled `engine_q4/core/{layer_q4,session_q4,native_head_q4}.cpp` from shared mainline orchestration while keeping numeric GPU/CPU kernels shared; added `own/q4/runtime/q4_segment_bounds_q4.hpp` (`Prelude [0,12)` / `Core [12,28)` / `Coda [28,40)`) and unified loader policy `own/q4/weights/q4_loader_policy_q4.hpp`.
  - Documented full 112-file classification and anti-shadowing rules in `docs/Q4_ISOLATION_INVENTORY.md`.
- **Q4 CPU ISA alignment (`archi_q4_kernels_cpu`)**:
  - Linked `archi_warnings` (`-march=x86-64-v3`) exclusively to `archi_q4_kernels_cpu` (leaving mainline `archi_kernels_cpu` untouched), eliminating SSE2 baseline fallback on 5 generic CPU TUs (`pool.cpp`, `expert_layout.cpp`, `hadamard.cpp`, `native_expert.cpp`, `tq_cpu.cpp`) with 0 AVX-512 instructions in generic objects (`audit_avx512_isa.py` PASS).
- **Pre-Looped Q4 hot-path optimizations (0-ULP equivalent, `ContractionOff 13/275` delta=0)**:
  - Enabled `D1-2` (`ARCHI_Q4_D1_NORM_ROPE`, default ON) fusing K norm+RoPE and Q split+norm+RoPE in `layer_q4.cpp` / `layer_exec_driver_b70.hpp`.
  - Added zero-doorbell all-resident batch graph (`ARCHI_Q4_BATCH_RES_GRAPH`, default ON) with `skip_res_parts` (eliminating 40x per-layer `parts_` zero-fill launches and ~40 MB/window redundant VRAM R/W) while preserving solo `--ple-io direct` async NVMe overlap (`ple_late`), plus async per-slot MTP emit copy (`gpu_copy_async`).
  - Measured on Arc Pro B70 32 GB (4-arm AB/BA vs `v1.3.0`, `UD-Q4_K_XL + engram-Q8_0`, 64K): Solo MTP ON **+0.62%** mean (AD-406 floor **-0.04%**), 4-way `--batch auto` **+0.17%** mean (AD-406 floor **-0.58%**, steady Round 2 peak **200.55 tok/s** / **210.5 rows/s**, host doorbell wait cut from `20.90 ms` -> `0.55 ms`), MTP OFF **5/5 exact 0-ULP match**.
- **Stage 2d cold-JIT (`SYCL_CACHE_PERSISTENT=0`) + MTP ON + 4-way `--batch auto` two-layer defense**:
  - Added startup eager MTP JIT warmup (`MtpDrafter::warmup_cold_jit()`, `ARCHI_Q4_MTP_COLD_JIT_WARMUP`, default ON) stopping background `preload_kernels()` during MTP compilation and eager non-graph fallback (`ARCHI_Q4_MTP_EAGER_FALLBACK`, default ON).
  - Removed fatal `return 1` / process-exit paths on MTP draft/prefill/admission errors in `serve_request_driver_b70.hpp` / `serve_subsystem_driver_b70.hpp`, degrading only the affected slot cleanly to non-MTP (`BSlot::mtp_degraded`, zero peer-slot impact). Verified **8/8 HTTP 200 PASS** under cold JIT + MTP ON + 4-slot `--batch auto`.
- **Triple mechanical `.safetensors` / `.gguf_file` release safety gate**:
  - Blocked `*.safetensors` and `*.gguf_file` across `.gitignore`, `tools/audit_zero_deps.py` (`BINARY_EXT` + `G19_excluded_files_absent`), and `tools/package_release.py` (`safetensors_count=0`, `gguf_count=0`), backed by regression tests in `tests/test_release_tools.py`.
- **Intel Arc B / Arc Pro B full VRAM-band virtual presets & Q4 128K/252K accommodation**:
  - Added 10/12/16/24/32 GB VRAM x 32/64 GB RAM safe presets (`b570-10gb`, `b580-12gb`, `pro-b50-16gb`, `pro-b60-24gb`, `pro-b65-32gb`, `pro-b70-32gb`) across `own/q4/runtime/q4_vram_budget.hpp`, `tools/prepare_model.py` (`--gpu-preset`, `--list-gpu-presets`, VRAM-aware `--model auto`), `download_model.bat`, and GUI `own/launcher/env_detector.hpp`.
  - Measured Q4 128K (`6,692 MiB` free serial / `1,161 MiB` free with `--batch auto` 3 slots, `161.9 tok/s`) and 252K (`4,938 MiB` free serial, `160.9 tok/s`; `--batch auto` safe 0-slot serial fallback, 0 OOM) on Arc Pro B70 32 GB.

### Changed
- Bumped `ARCHI_CORE_VERSION` to `architec-core-1.4.0` and Q4 engine version to `architec-q4-1.4.0` (maintaining 0-line changes to `engine/`, so `architec-vision.exe` and `architec-launcher.exe` retain their `1.3.0` embedded version strings while launcher headers include the new Arc B preset helpers).

## [1.3.0] - 2026-12-10

Major milestone release unifying all post-`v1.2.0` work: 4-model automatic onboarding, strict `response_format` (`json_object`/`json_schema`), `ARCHI_API_KEY` authentication, `/v1/tokenize`, `/v1/conversations`, GUI launcher metrics/conversation/validation upgrades, and the full **ArcHitecture-F** `Qwen4-35B-A3B` dedicated engine stack with embedded MTP, limited multi-slot parallelism, Language Guard, Top-$n\sigma$ sampling, and per-slot Control Vector isolation.

The existing `architec.exe` (`Qwen3.8-Flash-Next`) C++/SYCL GPU kernels remain 0-line modified with byte-identical SPIR-V images (`13,315,068 B`, `ContractionOff 13/275`, 32K/252K 0-ULP preserved).

### Added
- **ArcHitecture-F: Dedicated `Qwen4-35B-A3B` engine (`architec-q4.exe`, `architec-q4-1.3.0`, CMake option `ARCHI_BUILD_Q4=ON`)**:
  - Isolated overlay architecture (`include_q4/`, `own/q4/`, `engine_q4/`) targeting `Qwen4-35B-A3B` (`UD-Q4_K_XL` + standalone `engram-Q8_0`, 40 body layers, 256 experts, 128-d dynamic PLE, `--ple-io direct`, 64K default context, `--kv int8`, dedicated `mmproj-Qwen4-35B-A3B-Q8_0.gguf`).
  - **Continuous VRAM budget control (`--vram-budget-mib` / `ARCHI_VRAM_BUDGET_MIB`)**: scales down to **32 GB RAM + 10 GB VRAM** (Intel Arc B570 10 GB simulated, 64K context: **92.31 tok/s** decode floor without MTP, **100.51 tok/s** with MTP, 8.46 GiB VRAM used, 0 OOM) and 12 GB VRAM (B580 simulated).
  - **Embedded `blk.40` `Q5_K` Multi-Token Prediction (MTP, `M-A x D-2`)**: reads `blk.40` directly from the model GGUF (`+682 MiB` VRAM, no separate MTP GGUF needed) with EMA-adaptive draft chains (`K=2..4`), Suffix Drafter cooperation, SYCL Graph capture, and automatic low-VRAM safe fallback (`plan_mtp_admission`; Kill-Switch `ARCHI_MTP_DISABLE=1`). Measured **+50.29%** overall decode speedup (`93.53 -> 140.57 tok/s`: code **+78.52%**, 8K long-context **+84.65%**, English **+37.61%**, Japanese **+20.11%**; 58.50% acceptance; 0-ULP identical when OFF).
  - **Limited multi-slot parallelism (`--batch auto|N|0`, Kill-Switch `ARCHI_BATCH_DISABLE=1`)**: VRAM-budgeted slot admission (`plan_batch_admission`), dynamic multi-draft scheduler (`batch_scheduler_q4`), full per-slot Language Guard / MTP / sampling isolation, and backward-compatible `own/serve/` multi-slot dispatcher. On Intel Arc Pro B70 32 GB, `--batch auto` activates **4 concurrent slots** with all 10,240 experts resident (`3.77 GiB` VRAM headroom), reaching **183.89 tok/s (2.33x)** aggregate throughput with 0 cross-slot leaks and automatic 1-slot fallback on 10 GB VRAM.
  - **Qwen4 Language Guard (Layer 0 + Layer 1 + MTP GPU sync)**: 328-character Unicode radical folding (`own/serve/radical_fold.py`), Jinja `{% generation %}` reasoning separation fix, and 30.3 KiB host-mapped USM context-aware `TOK_BARE_LOWER_ASCII` soft bias (`+0 MiB` VRAM). Reduces 300-prompt Japanese cross-lingual contamination from **50.33% -> 1.33%** (effective cross-lingual contamination **0/300**, `</think>` leakage **0/1,200**, multilingual release **27/27**).
  - **Top-$n\sigma$ sampling (`--top-nsigma` / `ARCHI_TOP_NSIGMA` / API `top_nsigma`, default `-1.0` OFF)**: 2-pass raw-logit population std kernel (`compute_raw_std_b70`, `+0 B` resident VRAM, MTP & multi-slot synchronized, 0-ULP when OFF). At recommended `top_nsigma=1.2` with `--lang-guard auto` under high-temperature thinking (`T=1.0`), achieves **0/25 (0.00%)** contamination, **+1.88%** speed, **+1.05 pt** MTP acceptance, and preserved creative diversity (`distinct-2 = 0.6739`).
  - **Control Vector (R2) Q4 multi-slot isolation & safety guards**: per-row host-mapped USM batch scale (`cvec_apply_rows`, `+0 B` dedicated VRAM) eliminating cross-slot interference under `--batch auto` (`off_exact 3/3`, `on_exact 3/3`, `cross_leak 0` for both `project` and `add`), plus strict 1D `[2048]` / 40-layer validation (recommended Q4 range `4..36`).
- **4-model automatic onboarding (`tools/prepare_model.py`, `download_model.bat`, `setup.bat`)**:
  - Supports `--model {auto,ud-iq4-xs,iq3-s,gyro-m,qwen4-35b-a3b}` and `--list-models`; `qwen4-35b-a3b` fetches `UD-Q4_K_XL` shard 1 + standalone `engram-Q8_0` + Qwen4 `mmproj` (`Q8_0` conversion) with missing-shard-2 exemption when standalone PLE is explicit.
- **OpenAI API & Serve hardening (`own/serve/`)**:
  - Strict `response_format` (`json_object` / `json_schema` validation and automatic retry in `own/serve/structured_output.py`).
  - Optional API key authentication (`--api-key` / `config["api_key"]` / `ARCHI_API_KEY`, Bearer & `X-API-Key`).
  - `POST /v1/tokenize` (`/tokenize`) endpoint.
  - Safe conversation snapshot inspection & deletion (`GET /v1/conversations`, `DELETE /v1/conversations/<id>`, physical directory paths hidden from API responses) and expanded `/metrics` (`conversations`, `structured_outputs`, `uptime_s`, `batch_slots`, `active_slots`).
- **Pure Win32 GUI Launcher (`architec-launcher.exe`, `architec-launcher-1.3.0`)**:
  - Live metrics bar, one-click API URL clipboard copy (zero extra DLLs), conversation snapshot list/delete UI, 4-model onboarding & progress bar, `ModelPackKind::Qwen4_35B` recognition with automatic `architec-q4.exe` / `4..36` layer sync, and pre-launch GGUF header Control Vector dimension (`2048` vs `2560`) & layer-bound validation.

### Changed
- Bumped all binary version strings to `1.3.0`: `architec-core-1.3.0`, `architec-q4-1.3.0`, `architec-vision-core-1.3.0`, and `architec-launcher-1.3.0`.
- Extended `tools/package_release.py` to bundle and PE-audit `architec-q4.exe` and explicitly assert `dll_count=0, gguf_count=0` across all release archives.
- Updated `README.md`, `README.ja.md`, `docs/BUILD.md`, and `docs/USAGE_AND_BENCHMARKS.md` with complete `v1.3.0` / `ArcHitecture-F` documentation and verified benchmarks.

### Tests
- Expanded CTest suite to 42 self-contained C++/GPU tests (adding `archi_q4_core_test`, `archi_q4_lang_guard_test`, `archi_q4_mtp_test`, `archi_q4_batch_test`, `archi_q4_top_nsigma_test`, `archi_q4_cvec_test`, plus Q4 pack & Control Vector GGUF validation in `archi_launcher_test`) and 339+ Python tests (`pytest`).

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
