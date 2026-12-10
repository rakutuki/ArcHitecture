<!-- Origin: own (ArcHitecture) -->
# ArcHitecture-F (`architec-q4`) Isolation & Shadowing Inventory

This inventory classifies every file in `own/q4/` (plus `include_q4/` and `engine_q4/`) against the unmodified Qwen3.8 mainline (`engine/`, `include/`, `own/`).
It establishes the Wave 5a governance rule (P2-1): **do not add new same-name shadowing headers under `own/q4/`**; place new Q4-specific code in `*_q4.hpp` or `engine_q4/`.

## Summary

| Category | Count | Role & Maintenance Policy |
|---|---:|---|
| **1. Q4-exclusive (`*_q4.*`)** | **13** | Dedicated Q4 modules (embedded `blk.40` MTP, standalone PLE, VRAM budget, batch scheduler, state slot keys, loader policy). Primary extension point. |
| **2. True Q4-specific logic** | **31** | Shadows `own/` because of Q4-specific runtime/kernel features (Language Guard, Top-n-sigma, CVec batch isolation, embedded MTP, Stage 2d fallback, multi-draft batch). Keep diff minimal; migrate new features into `*_q4.hpp` or `engine_q4/`. |
| **3. Geometry / include-only shadow** | **68** | Differs from `own/` only in include paths, header comments, or Qwen4 geometry constants (`N=2048, HC=4, E=256, K=8, L=40`). Do not add behavioral logic here. |
| **Total `own/q4/`** | **112** | Mainline `engine/`, `include/`, `own/{kernels,runtime,weights,memory}/` remain 0-line modified. |

## Anti-Shadowing Governance Rule (Wave 5a+)

1. **Mainline immutability**: `engine/`, `include/`, `own/{kernels,runtime,weights,memory}/`, and `archi_kernels_cpu` are never modified for Q4 changes (`architec.exe` SPIR-V byte-identical invariant).
2. **No new same-name shadows**: Never copy another file from `own/` into `own/q4/` with the same filename. Place new Q4 modules under `own/q4/{runtime,weights,memory,kernels}/*_q4.hpp` or `engine_q4/{core,kernels}/*_q4.cpp`.
3. **Explicit ISA / FP properties**: Any `.cpp` added under `engine_q4/kernels/` must set explicit per-TU ISA / `/fp:precise` properties in `CMakeLists.txt` and synchronize `tools/audit_avx512_isa.py` if AVX-512 is used.

## Category 1: Q4-Exclusive Files (`own/q4/`) — 13

| File (`own/q4/...`) | Lines |
|---|---:|
| `kernels/ngram_ple_q4.hpp` | 816 |
| `memory/native_dense_loader_q4.hpp` | 75 |
| `memory/native_weights_driver_q4.hpp` | 504 |
| `runtime/batch_scheduler_q4.hpp` | 114 |
| `runtime/mtp_adaptive_q4.hpp` | 145 |
| `runtime/ngram_table_q4.cpp` | 60 |
| `runtime/q4_vram_budget.hpp` | 228 |
| `runtime/state_slot_key_q4.hpp` | 88 |
| `weights/b70_pack_format_q4.hpp` | 32 |
| `weights/gguf_reader_q4.hpp` | 70 |
| `weights/gguf_split_q4.hpp` | 109 |
| `weights/model_layout_q4.hpp` | 248 |
| `weights/mtp_gguf_q4.hpp` | 427 |

## Category 2: True Q4-Specific Logic Shadows (`own/q4/`) — 31

| File (`own/q4/...`) | Lines | Changed Code Lines vs `own/` | Structural Diff Lines (excl. geometry) |
|---|---:|---:|---:|
| `kernels/bf16_gemv_b70.hpp` | 540 | 11 | 7 |
| `kernels/cpu/cpu_common_b70.hpp` | 299 | 22 | 16 |
| `kernels/cvec_b70.hpp` | 396 | 24 | 20 |
| `kernels/fused_gr_ops_b70.hpp` | 221 | 12 | 8 |
| `kernels/hc_down_q8.hpp` | 240 | 14 | 14 |
| `kernels/hc_up_q8.hpp` | 357 | 23 | 21 |
| `kernels/head_embed_ple_b70.hpp` | 740 | 10 | 8 |
| `kernels/mmvq_b70.hpp` | 890 | 10 | 8 |
| `kernels/prefill_dequant.hpp` | 577 | 14 | 14 |
| `kernels/prefill_elem_b70.hpp` | 491 | 29 | 21 |
| `kernels/prefill_moe_ops_b70.hpp` | 387 | 38 | 8 |
| `kernels/s2_expert_grouped_b70.hpp` | 453 | 15 | 9 |
| `kernels/sampler_b70.hpp` | 880 | 260 | 260 |
| `kernels/xe_orch_cvec_b70.hpp` | 97 | 9 | 9 |
| `kernels/xe_orch_gr_b70.hpp` | 415 | 10 | 8 |
| `kernels/xe_orch_native_flash_attn_b70.hpp` | 51 | 8 | 8 |
| `kernels/xe_orch_sampler_b70.hpp` | 187 | 43 | 43 |
| `runtime/cli_options_b70.hpp` | 1152 | 57 | 53 |
| `runtime/generate_helpers_b70.hpp` | 682 | 62 | 56 |
| `runtime/lang_guard_b70.hpp` | 608 | 127 | 127 |
| `runtime/layer_exec_driver_b70.hpp` | 952 | 10 | 8 |
| `runtime/mtp_exec_driver_b70.hpp` | 1784 | 259 | 251 |
| `runtime/prefill_driver_b70.hpp` | 3312 | 64 | 58 |
| `runtime/prefill_planner_b70.hpp` | 861 | 14 | 14 |
| `runtime/runtime_control_b70.hpp` | 113 | 15 | 15 |
| `runtime/serve_protocol_b70.hpp` | 486 | 21 | 21 |
| `runtime/serve_request_driver_b70.hpp` | 3005 | 188 | 188 |
| `runtime/serve_subsystem_driver_b70.hpp` | 3024 | 210 | 210 |
| `runtime/startup_init_driver_b70.hpp` | 2496 | 182 | 182 |
| `runtime/verify_window_driver_b70.hpp` | 2905 | 51 | 43 |
| `runtime/xcache_init_driver_b70.hpp` | 1443 | 26 | 26 |

## Category 3: Geometry / Include-Only Shadows (`own/q4/`) — 68

| File (`own/q4/...`) | Lines | Changed Code Lines vs `own/` | Classification Basis |
|---|---:|---:|---|
| `kernels/cpu/canon_expert_b70.hpp` | 724 | 0 | include/header comment only |
| `kernels/cpu/gguf_cpu_traits_b70.hpp` | 871 | 0 | include/header comment only |
| `kernels/cpu/iq_avx2_b70.hpp` | 701 | 0 | include/header comment only |
| `kernels/cpu/iq_avx2_rows_b70.hpp` | 765 | 0 | include/header comment only |
| `kernels/cpu/iq_avx512_b70.hpp` | 300 | 0 | include/header comment only |
| `kernels/cpu/kq_avx2_b70.hpp` | 60 | 0 | include/header comment only |
| `kernels/cpu/native_expert_b70.hpp` | 386 | 0 | include/header comment only |
| `kernels/cpu/q2_avx2_b70.hpp` | 403 | 0 | include/header comment only |
| `kernels/cpu/q2_expert_b70.hpp` | 584 | 0 | include/header comment only |
| `kernels/cpu/tq_avx2_b70.hpp` | 118 | 0 | include/header comment only |
| `kernels/cpu/tq_avx512_b70.hpp` | 125 | 0 | include/header comment only |
| `kernels/cpu/tq_cpu_b70.hpp` | 287 | 0 | include/header comment only |
| `kernels/cpu/tq_states_b70.hpp` | 93 | 0 | include/header comment only |
| `kernels/decode_ops_b70.hpp` | 673 | 0 | include/header comment only |
| `kernels/expert_own_b70.hpp` | 138 | 0 | include/header comment only |
| `kernels/hc_compare_b70.hpp` | 58 | 0 | include/header comment only |
| `kernels/hc_expand_mix.hpp` | 358 | 6 | geometry + minor wiring (6 norm lines) |
| `kernels/hc_mix_silu.hpp` | 138 | 4 | geometry + minor wiring (2 norm lines) |
| `kernels/hc_write_norm.hpp` | 214 | 5 | geometry + minor wiring (3 norm lines) |
| `kernels/iq_dequant_b70.hpp` | 544 | 0 | include/header comment only |
| `kernels/iq_dot_b70.hpp` | 980 | 0 | include/header comment only |
| `kernels/iq_expert_default_b70.hpp` | 364 | 0 | include/header comment only |
| `kernels/iq_mmvq_b70.hpp` | 97 | 0 | include/header comment only |
| `kernels/ple_b70.hpp` | 386 | 4 | geometry + minor wiring (2 norm lines) |
| `kernels/ple_postops_single_b70.hpp` | 127 | 2 | geometry constants only |
| `kernels/prefill_group_b70.hpp` | 134 | 7 | geometry + minor wiring (5 norm lines) |
| `kernels/prefill_prep_b70.hpp` | 242 | 12 | geometry + minor wiring (4 norm lines) |
| `kernels/qsa_core_b70.hpp` | 674 | 4 | geometry + minor wiring (4 norm lines) |
| `kernels/qsa_decode_attn_b70.hpp` | 395 | 9 | geometry + minor wiring (3 norm lines) |
| `kernels/router_ext_b70.hpp` | 200 | 28 | geometry constants only |
| `kernels/router_prior_top10.hpp` | 207 | 7 | geometry + minor wiring (3 norm lines) |
| `kernels/router_top10.hpp` | 207 | 8 | geometry + minor wiring (2 norm lines) |
| `kernels/xe_orch_bf16_gemv_b70.hpp` | 163 | 0 | include/header comment only |
| `kernels/xe_orch_elementwise_b70.hpp` | 129 | 0 | include/header comment only |
| `kernels/xe_orch_iq_b70.hpp` | 269 | 0 | include/header comment only |
| `kernels/xe_orch_iq_gemm_f16_b70.hpp` | 89 | 0 | include/header comment only |
| `kernels/xe_orch_iq_mmq_b70.hpp` | 141 | 0 | include/header comment only |
| `kernels/xe_orch_native_mmvq_b70.hpp` | 167 | 0 | include/header comment only |
| `kernels/xe_orch_native_moe_b70.hpp` | 90 | 0 | include/header comment only |
| `kernels/xe_orch_native_ple_postops_b70.hpp` | 89 | 2 | geometry constants only |
| `kernels/xe_orch_ple_b70.hpp` | 42 | 0 | include/header comment only |
| `kernels/xe_orch_prefill_kernels_b70.hpp` | 192 | 8 | geometry + minor wiring (4 norm lines) |
| `kernels/xe_orch_qsa_b70.hpp` | 205 | 0 | include/header comment only |
| `kernels/xe_orch_qsa_decode_attn_b70.hpp` | 150 | 4 | geometry + minor wiring (2 norm lines) |
| `kernels/xe_orch_router_b70.hpp` | 155 | 16 | geometry constants only |
| `kernels/xe_orch_s2_expert_b70.hpp` | 101 | 0 | include/header comment only |
| `kernels/xe_orch_shared_expert_b70.hpp` | 225 | 0 | include/header comment only |
| `kernels/xe_orch_verify_b70.hpp` | 515 | 0 | include/header comment only |
| `kernels/xe_orch_xmx_b70.hpp` | 148 | 0 | include/header comment only |
| `runtime/b70_startup_policy.hpp` | 305 | 2 | geometry + minor wiring (2 norm lines) |
| `runtime/cli_exec_driver_b70.hpp` | 1187 | 0 | include/header comment only |
| `runtime/device_runtime_ext_b70.hpp` | 721 | 0 | include/header comment only |
| `runtime/expert_dispatch_planner_b70.hpp` | 1428 | 4 | geometry constants only |
| `runtime/generate_m19_b70.hpp` | 124 | 0 | include/header comment only |
| `runtime/generate_ops_m20_b70.hpp` | 28 | 0 | include/header comment only |
| `runtime/generate_tail_driver_b70.hpp` | 1157 | 3 | geometry + minor wiring (1 norm lines) |
| `runtime/generate_umbrella_b70.hpp` | 89 | 0 | include/header comment only |
| `runtime/hcw_sycl_b70.hpp` | 132 | 0 | include/header comment only |
| `runtime/mtp_driver_b70.hpp` | 509 | 0 | include/header comment only |
| `runtime/prefill_dispatch_b70.hpp` | 254 | 0 | include/header comment only |
| `runtime/prefill_gemm_driver_b70.hpp` | 97 | 0 | include/header comment only |
| `runtime/prefill_m17_b70.hpp` | 47 | 0 | include/header comment only |
| `runtime/prefill_m19_b70.hpp` | 118 | 4 | geometry + minor wiring (4 norm lines) |
| `runtime/prefill_m20_b70.hpp` | 110 | 0 | include/header comment only |
| `runtime/prefill_shim_m20_b70.hpp` | 56 | 2 | geometry + minor wiring (2 norm lines) |
| `runtime/serve_session_io_b70.hpp` | 319 | 0 | include/header comment only |
| `runtime/sycl_device_backend_b70.hpp` | 307 | 0 | include/header comment only |
| `runtime/verify_m20_b70.hpp` | 53 | 0 | include/header comment only |
