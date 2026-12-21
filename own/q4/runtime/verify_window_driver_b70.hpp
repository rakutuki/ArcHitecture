// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/runtime/verify_window_driver_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/verify_window_driver_b70.hpp - ArcHitecture M7-8 (Track B2): the host orchestration of the verify window
// (Verifier::init, record_window - the graph recording of one window -, the capture / commit-graph / run / batch-slot /
// pipelined-window drivers), moved unchanged out of src/core/verify.cpp.  Header only, C++20, no strata/ or sycl/ include:
// `Bind` carries the verifier's own fields and member functions (references / forwarders made inside the member
// function) and `O` the engine's types, constants and calls (forwarded by name; t_ = type, c_ = constant, f_ = call).
// Zero overhead: one instantiation per function, every forward inlined.
#pragma once

#include <algorithm>
#include "../../runtime/env_b70.hpp"
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include <immintrin.h>

#include "b70_startup_policy.hpp"
#include "q4_uma_policy_q4.hpp"
#include "mtp_adaptive_q4.hpp"   // Wave 6.5 Step C: unique active MoE expert telemetry for EVICT
#include "state_slot_key_q4.hpp"   // Wave 4a: (layer, pass_slot) keys for the per-layer GDN / QSA state offsets
#include "../../runtime/verify_driver_b70.hpp"
#include "../../runtime/verify_planner_b70.hpp"
#include "../weights/loop_sidecar_q4.hpp"   // Wave 5b: LoopMode / LoopCdRef (pure C++, no sycl)

namespace archi_own::verify_window_driver_b70 {
namespace vp = archi_own::verify_planner_b70;
namespace vd = archi_own::verify_driver_b70;

// Stage 5B hotfix (Fix 3): Q4 verify-window branch_writes + F-loop NO-GO 8 + Wave 3c row_scales helpers.
inline bool cvec_q4_pass_allowed(bool covers, bool loop_on, int loop_pass, int64_t layer, int core_begin, int core_end) {
    return covers && !(loop_on && loop_pass > 0 && layer >= core_begin && layer < core_end);
}

inline bool cvec_q4_block_end_applied(bool covers, int apply_target, bool loop_on, int loop_pass,
                                      int64_t layer, int core_begin, int core_end) {
    return apply_target == 0 && cvec_q4_pass_allowed(covers, loop_on, loop_pass, layer, core_begin, core_end);
}

inline const float* cvec_q4_row_scales_slice(bool batch_rec, const float* batch_cvec_scales, int tb) {
    return (batch_rec && batch_cvec_scales != nullptr) ? (batch_cvec_scales + tb) : nullptr;
}

template <class CvecApplyBranchFn>
inline bool cvec_q4_apply_branch_if_needed(bool covers, int apply_target, bool loop_on, int loop_pass,
                                           int64_t layer, int core_begin, int core_end,
                                           bool batch_rec, const float* batch_cvec_scales, int tb,
                                           float* bo, int n, int64_t N, void* cs, CvecApplyBranchFn&& fn) {
    if (apply_target == 1 && cvec_q4_pass_allowed(covers, loop_on, loop_pass, layer, core_begin, core_end)) {
        const float* rsc = cvec_q4_row_scales_slice(batch_rec, batch_cvec_scales, tb);
        fn(bo, layer, n, N, rsc, cs);
        return true;
    }
    return false;
}
namespace ss4 = archi_own::state_slot_q4;

/// Wave 4a, looped-pass readiness: the GDN recurrent state, the verify snapshots and the QSA idx_tail save / restore are addressed by
/// a (layer, pass_slot) key.  The window runs one pass, pass_slot = 0 always, so a slot index is the plain per-kind ordinal (the loops
/// below counted the same) and there is no extra VRAM.  The layout is the Q4 body's (every 4th layer QSA); `layout_matches` checks it
/// against the engine's own `is_qsa_layer`, and a model that differs keeps the counting loops.
template <class IsQsa>
inline bool slot_layout_matches(int64_t n_layers, IsQsa&& is_qsa) {
    const ss4::LayerSlotLayout sl = ss4::LayerSlotLayout::q4_default((int32_t) n_layers, 1);
    for (int64_t l = 0; l < n_layers; ++l)
        if (sl.is_qsa_layer((int32_t) l) != is_qsa(l)) return false;
    return true;
}

// Origin: own (ArcHitecture) - M9-1: opt-in switches of this file (default off: unset, empty or "0" = off), each read once per process.
// With all of them unset the verify window is the AD-431 (archi/m8-1) path, bit for bit.
inline bool m9_env_flag_default_on(const char* name) {
    const char* v = archi::env::get(name);
    return v == nullptr || v[0] == '\0' || std::strtol(v, nullptr, 10) != 0;
}
inline bool m9_gdn_qkv_z_pair() { static const bool f = m9_env_flag_default_on("ARCHI_M9_GDN_QKV_Z_PAIR"); return f; }   // D2: qkv and z projections in one launch
// Phase 14 D6 (cached, default on unless "0"): ARCHI_M14_MMVQ_PAIR - the QSA layers' K and V in one pair2 launch where their
// types differ; ARCHI_M14_HOOKS - the verify window's closing sync of the copy stream is skipped when nothing was queued on it
inline bool m14_flag_default_on(const char* name) { const char* v = archi::env::get(name); return v == nullptr || std::strcmp(v, "0") != 0; }
inline bool m14_mmvq_pair() { static const bool f = m14_flag_default_on("ARCHI_M14_MMVQ_PAIR"); return f; }
inline bool m14_hooks() { static const bool f = m14_flag_default_on("ARCHI_M14_HOOKS"); return f; }

// Which copy streams have work queued since their last sync: the only producer is Verifier::fetch_dma (the PCIe share's DMA
// and the host function that raises flag B), which marks the stream; run_verify syncs it only when it was marked.
inline std::mutex& m14_copy_mu() { static std::mutex m; return m; }
inline std::set<const void*>& m14_copy_marked() { static std::set<const void*> s; return s; }
inline void m14_copy_mark(const void* stream) { std::lock_guard<std::mutex> g(m14_copy_mu()); m14_copy_marked().insert(stream); }
inline bool m14_copy_take(const void* stream) {   // true: work was queued (cleared; the caller syncs)
    std::lock_guard<std::mutex> g(m14_copy_mu());
    return m14_copy_marked().erase(stream) != 0;
}
inline bool m9_skip_hit_parts() { static const bool f = m9_env_flag_default_on("ARCHI_M9_SKIP_HIT_PARTS"); return f; }   // D3: hit rows not written / not read

inline double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

#define VWD_USE_OPS(O) \
    using KvHostPools = typename O::t_KvHostPools; \
    using WeightKind = typename O::t_WeightKind; \
    using MoEBuffers = typename O::t_MoEBuffers; \
    using NativeExpertLayout = typename O::t_NativeExpertLayout; \
    using BlockBuffers = typename O::t_BlockBuffers; \
    using SamplerParams = typename O::t_SamplerParams; \
    [[maybe_unused]] static constexpr auto kv_hybrid_k_half = O::f_ex_kv_hybrid_k_half; \
    [[maybe_unused]] static constexpr auto kv_hybrid_v_half = O::f_ex_kv_hybrid_v_half; \
    [[maybe_unused]] static constexpr auto native_expert_layout = O::f_ex_native_expert_layout; \
    [[maybe_unused]] static constexpr auto fused_gr_supported = O::f_ex_fused_gr_supported; \
    [[maybe_unused]] static constexpr auto lm_head = O::f_ex_lm_head; \
    [[maybe_unused]] static constexpr auto moe_route = O::f_ex_moe_route; \
    [[maybe_unused]] static constexpr auto moe_finish = O::f_ex_moe_finish; \
    [[maybe_unused]] static constexpr auto sample_greedy_nonfinite = O::f_ex_sample_greedy_nonfinite; \
    [[maybe_unused]] static constexpr auto logits_nonfinite_rows = O::f_ex_logits_nonfinite_rows; \
    using WeightTable = typename O::t_WeightTable; \
    using WeightRef = typename O::t_WeightRef; \
    using ModelGeometry = typename O::t_ModelGeometry; \
    using SessionState = typename O::t_SessionState; \
    using VerifyHits = typename O::t_VerifyHits; \
    using NativeHead = typename O::t_NativeHead; \
    using PoolMultiFn = typename O::t_PoolMultiFn; \
    using LayerView = typename O::t_LayerView; \
    using OnDevice = typename O::t_OnDevice; \
    using QsaState = typename O::t_QsaState; \
    using WaitTarget = typename O::t_WaitTarget; \
    using StageCtx = typename O::t_StageCtx; \
    using Clock = std::chrono::steady_clock; \
    using Verifier = typename O::t_Verifier; \
    using NativeEmbed = typename O::t_NativeEmbed; \
    using QsaShapes = typename O::t_QsaShapes; \
    using QsaIndexerLayers = typename O::t_QsaIndexerLayers; \
    using QsaIndexerBuffers = typename O::t_QsaIndexerBuffers; \
    using GrShapes = typename O::t_GrShapes; \
    using FusedGrArgs = typename O::t_FusedGrArgs; \
    using PleOut = typename O::t_PleOut; \
    using PleWeights = typename O::t_PleWeights; \
    using NativeSharedWeights = typename O::t_NativeSharedWeights; \
    using QsaAttnPools = typename O::t_QsaAttnPools; \
    using GraphScope = typename O::t_GraphScope; \
    [[maybe_unused]] static constexpr auto layer_verify_compatible = O::f_c_layer_verify_compatible; \
    [[maybe_unused]] static constexpr auto EPS = O::c_EPS; \
    [[maybe_unused]] static constexpr auto NG_HC_DIM = O::c_NG_HC_DIM; \
    [[maybe_unused]] static constexpr auto NG_HIST = O::c_NG_HIST; \
    [[maybe_unused]] static constexpr auto PLE_N_HEADS = O::c_PLE_N_HEADS; \
    [[maybe_unused]] static constexpr auto kFusedGrMaxT = O::c_kFusedGrMaxT; \
    [[maybe_unused]] static constexpr auto kStepCount = O::c_kStepCount; \
    [[maybe_unused]] static constexpr auto kVerifyMaxT = O::c_kVerifyMaxT; \
    [[maybe_unused]] static constexpr auto kStepPos = O::c_kStepPos; \
    [[maybe_unused]] static constexpr auto ms_since = O::f_c_ms_since; \
    [[maybe_unused]] static constexpr auto skip_empty_pcie_env = O::f_c_skip_empty_pcie_env; \
    [[maybe_unused]] static constexpr auto m6_wait_fuse_env = O::f_c_m6_wait_fuse_env; \
    [[maybe_unused]] static constexpr auto route_resident_cfg = O::f_c_route_resident_cfg; \
    [[maybe_unused]] static constexpr auto one_token_self_commit = O::f_c_one_token_self_commit; \
    [[maybe_unused]] static constexpr auto head_mix_multi_enabled = O::f_c_head_mix_multi_enabled; \
    [[maybe_unused]] static constexpr auto no_batch_kv = O::f_c_no_batch_kv; \
    [[maybe_unused]] static constexpr auto mapped = O::f_c_mapped; \
    [[maybe_unused]] static constexpr auto shapes_of = O::f_c_shapes_of; \
    [[maybe_unused]] static constexpr auto verify_geometry = O::f_c_verify_geometry; \
    [[maybe_unused]] static constexpr auto wait_ops = O::f_c_wait_ops; \
    [[maybe_unused]] static constexpr auto to_state = O::f_c_to_state; \
    [[maybe_unused]] static constexpr auto stage_ops = O::f_c_stage_ops; \
    [[maybe_unused]] static constexpr auto need = O::f_c_need; \
    [[maybe_unused]] static constexpr auto native_of = O::f_c_native_of; \
    [[maybe_unused]] static constexpr auto current_device = O::f_c_current_device; \
    [[maybe_unused]] static constexpr auto is_qsa_layer = O::f_c_is_qsa_layer; \
    [[maybe_unused]] static constexpr auto native_embed = O::f_c_native_embed; \
    [[maybe_unused]] static constexpr auto qsa_attn_pools = O::f_c_qsa_attn_pools; \
    [[maybe_unused]] static constexpr auto qsa_kv_resolve = O::f_c_qsa_kv_resolve; \
    [[maybe_unused]] static constexpr auto rope_scaling = O::f_c_rope_scaling; \
    [[maybe_unused]] static constexpr auto progress_at = O::f_c_progress_at; \
    [[maybe_unused]] static constexpr auto progress_tick = O::f_c_progress_tick; \
    [[maybe_unused]] static constexpr auto progress_beat = O::f_c_progress_beat; \
    [[maybe_unused]] static constexpr auto bf16_gemv_fp32_mmvf = O::f_kn_bf16_gemv_fp32_mmvf; \
    [[maybe_unused]] static constexpr auto bf16_gemv_fp32_mmvf_multi = O::f_kn_bf16_gemv_fp32_mmvf_multi; \
    [[maybe_unused]] static constexpr auto bf16_gemv_fp32_mmvf_multi_aux = O::f_kn_bf16_gemv_fp32_mmvf_multi_aux; \
    [[maybe_unused]] static constexpr auto broadcast_streams = O::f_kn_broadcast_streams; \
    [[maybe_unused]] static constexpr auto copy_from_mapped = O::f_kn_copy_from_mapped; \
    [[maybe_unused]] static constexpr auto copy_i32_from_mapped = O::f_kn_copy_i32_from_mapped; \
    [[maybe_unused]] static constexpr auto copy_i32_from_mapped_unless = O::f_kn_copy_i32_from_mapped_unless; \
    [[maybe_unused]] static constexpr auto copy_indexed = O::f_kn_copy_indexed; \
    [[maybe_unused]] static constexpr auto copy_or_zero_from_mapped = O::f_kn_copy_or_zero_from_mapped; \
    [[maybe_unused]] static constexpr auto copy_rows_from_mapped = O::f_kn_copy_rows_from_mapped; \
    [[maybe_unused]] static constexpr auto cvec = O::f_kn_cvec; \
    [[maybe_unused]] static constexpr auto cvec_apply = O::f_kn_cvec_apply; \
    [[maybe_unused]] static constexpr auto cvec_apply_rows = O::f_kn_cvec_apply_rows; \
    [[maybe_unused]] static constexpr auto cvec_apply_branch = O::f_kn_cvec_apply_branch; \
    [[maybe_unused]] static constexpr auto doorbell_publish = O::f_kn_doorbell_publish; \
    [[maybe_unused]] static constexpr auto embedding_gather_dev = O::f_kn_embedding_gather_dev; \
    [[maybe_unused]] static constexpr auto f32_to_bf16_bulk = O::f_kn_f32_to_bf16_bulk; \
    [[maybe_unused]] static constexpr auto fetch_blobs = O::f_kn_fetch_blobs; \
    [[maybe_unused]] static constexpr auto fused_gr_q8_fuse = O::f_kn_fused_gr_q8_fuse; \
    [[maybe_unused]] static constexpr auto fused_gr_read_multi = O::f_kn_fused_gr_read_multi; \
    [[maybe_unused]] static constexpr auto fwht256_inplace_cuda = O::f_kn_fwht256_inplace_cuda; \
    [[maybe_unused]] static constexpr auto gdn_ab_multi = O::f_kn_gdn_ab_multi; \
    [[maybe_unused]] static constexpr auto gdn_commit_layers = O::f_kn_gdn_commit_layers; \
    [[maybe_unused]] static constexpr auto gdn_conv_commit = O::f_kn_gdn_conv_commit; \
    [[maybe_unused]] static constexpr auto gdn_conv_l2_multi = O::f_kn_gdn_conv_l2_multi; \
    [[maybe_unused]] static constexpr auto gdn_step_norm_multi = O::f_kn_gdn_step_norm_multi; \
    [[maybe_unused]] static constexpr auto gpu_stamp = O::f_kn_gpu_stamp; \
    [[maybe_unused]] static constexpr auto gr_write = O::f_kn_gr_write; \
    [[maybe_unused]] static constexpr auto gr_write_multi = O::f_kn_gr_write_multi; \
    [[maybe_unused]] static constexpr auto hadamard_rows = O::f_kn_hadamard_rows; \
    [[maybe_unused]] static constexpr auto kv_append_q4_step = O::f_kn_kv_append_q4_step; \
    [[maybe_unused]] static constexpr auto kv_append_q4_steps = O::f_kn_kv_append_q4_steps; \
    [[maybe_unused]] static constexpr auto kv_append_q8_step = O::f_kn_kv_append_q8_step; \
    [[maybe_unused]] static constexpr auto kv_append_q8_steps = O::f_kn_kv_append_q8_steps; \
    [[maybe_unused]] static constexpr auto kv_append_step = O::f_kn_kv_append_step; \
    [[maybe_unused]] static constexpr auto moe_grouped_s2 = O::f_kn_moe_grouped_s2; \
    [[maybe_unused]] static constexpr auto moe_hit_add = O::f_kn_moe_hit_add; \
    [[maybe_unused]] static constexpr auto native_expert_grouped = O::f_kn_native_expert_grouped; \
    [[maybe_unused]] static constexpr auto native_mmvq = O::f_kn_native_mmvq; \
    [[maybe_unused]] static constexpr auto native_mmvq_pair = O::f_kn_native_mmvq_pair;     [[maybe_unused]] static constexpr auto native_mmvq_pair2 = O::f_kn_native_mmvq_pair2; \
    [[maybe_unused]] static constexpr auto native_moe_combine_enabled = O::f_kn_native_moe_combine_enabled; \
    [[maybe_unused]] static constexpr auto native_moe_combine_multi = O::f_kn_native_moe_combine_multi; \
    [[maybe_unused]] static constexpr auto native_moe_combine_multi_hits = O::f_kn_native_moe_combine_multi_hits; \
    [[maybe_unused]] static constexpr auto native_moe_fuse_hits = O::f_kn_native_moe_fuse_hits; \
    [[maybe_unused]] static constexpr auto native_norm_rope_usable = O::f_kn_native_norm_rope_usable; \
    [[maybe_unused]] static constexpr auto native_ple_postops_batch_snap = O::f_kn_native_ple_postops_batch_snap; \
    [[maybe_unused]] static constexpr auto native_qsa_enabled = O::f_kn_native_qsa_enabled; \
    [[maybe_unused]] static constexpr auto native_qsa_gate_apply = O::f_kn_native_qsa_gate_apply; \
    [[maybe_unused]] static constexpr auto native_qsa_indexer_append = O::f_kn_native_qsa_indexer_append; \
    [[maybe_unused]] static constexpr auto native_qsa_indexer_append_steps = O::f_kn_native_qsa_indexer_append_steps; \
    [[maybe_unused]] static constexpr auto native_qsa_indexer_append_steps_layers = O::f_kn_native_qsa_indexer_append_steps_layers; \
    [[maybe_unused]] static constexpr auto native_qsa_rms_norm_rope = O::f_kn_native_qsa_rms_norm_rope; \
    [[maybe_unused]] static constexpr auto native_qsa_rms_norm_weighted = O::f_kn_native_qsa_rms_norm_weighted; \
    [[maybe_unused]] static constexpr auto native_quantize_q8_1 = O::f_kn_native_quantize_q8_1; \
    [[maybe_unused]] static constexpr auto native_rope_apply = O::f_kn_native_rope_apply; \
    [[maybe_unused]] static constexpr auto native_rope_enabled = O::f_kn_native_rope_enabled; \
    [[maybe_unused]] static constexpr auto native_route_resident = O::f_kn_native_route_resident; \
    [[maybe_unused]] static constexpr auto native_router_enabled = O::f_kn_native_router_enabled; \
    [[maybe_unused]] static constexpr auto native_router_top10_multi = O::f_kn_native_router_top10_multi; \
    [[maybe_unused]] static constexpr auto native_router_top10_prior_publish = O::f_kn_native_router_top10_prior_publish; \
    [[maybe_unused]] static constexpr auto native_router_top10_prior_publish2 = O::f_kn_native_router_top10_prior_publish2; \
    [[maybe_unused]] static constexpr auto native_router_top10_publish = O::f_kn_native_router_top10_publish; \
    [[maybe_unused]] static constexpr auto ngram_rows = O::f_kn_ngram_rows; \
    [[maybe_unused]] static constexpr auto ple_block = O::f_kn_ple_block; \
    [[maybe_unused]] static constexpr auto ple_block_scratch_bytes = O::f_kn_ple_block_scratch_bytes; \
    [[maybe_unused]] static constexpr auto ple_history_advance = O::f_kn_ple_history_advance; \
    [[maybe_unused]] static constexpr auto ple_native_bf16 = O::f_kn_ple_native_bf16; \
    [[maybe_unused]] static constexpr auto ple_native_postops_enabled = O::f_kn_ple_native_postops_enabled; \
    [[maybe_unused]] static constexpr auto qsa_block_scores = O::f_kn_qsa_block_scores; \
    [[maybe_unused]] static constexpr auto qsa_block_scores_rows = O::f_kn_qsa_block_scores_rows; \
    [[maybe_unused]] static constexpr auto qsa_block_topk = O::f_kn_qsa_block_topk; \
    [[maybe_unused]] static constexpr auto qsa_decode_attn_batch = O::f_kn_qsa_decode_attn_batch; \
    [[maybe_unused]] static constexpr auto qsa_gate_apply_f32 = O::f_kn_qsa_gate_apply_f32; \
    [[maybe_unused]] static constexpr auto quantize_q8_0_scaled = O::f_kn_quantize_q8_0_scaled; \
    [[maybe_unused]] static constexpr auto quantize_q8_1_rows = O::f_kn_quantize_q8_1_rows; \
    [[maybe_unused]] static constexpr auto rebase_ptrs = O::f_kn_rebase_ptrs; \
    [[maybe_unused]] static constexpr auto resident_plan = O::f_kn_resident_plan; \
    [[maybe_unused]] static constexpr auto rms_norm_weighted = O::f_kn_rms_norm_weighted; \
    [[maybe_unused]] static constexpr auto rope_neox_apply = O::f_kn_rope_neox_apply; \
    [[maybe_unused]] static constexpr auto route_prior_top10 = O::f_kn_route_prior_top10; \
    [[maybe_unused]] static constexpr auto sample_tokens = O::f_kn_sample_tokens; \
    [[maybe_unused]] static constexpr auto shared_expert_multi = O::f_kn_shared_expert_multi; \
    [[maybe_unused]] static constexpr auto shared_expert_native_bf16 = O::f_kn_shared_expert_native_bf16; \
    [[maybe_unused]] static constexpr auto wait_and_copy_i32_from_mapped = O::f_kn_wait_and_copy_i32_from_mapped;     [[maybe_unused]] static constexpr auto wait_and_copy_i32_from_mapped_unless = O::f_kn_wait_and_copy_i32_from_mapped_unless; \
    [[maybe_unused]] static constexpr auto wait_and_copy_rows_from_mapped = O::f_kn_wait_and_copy_rows_from_mapped; \
    [[maybe_unused]] static constexpr auto wait_flag_ge = O::f_kn_wait_flag_ge; \
    [[maybe_unused]] static constexpr auto wait_flag_ge_or = O::f_kn_wait_flag_ge_or; \
    (void) 0
#define VWD_DBG(...) do { if (O::g_dbg) { std::fprintf(stderr, "verify dbg: " __VA_ARGS__); std::fflush(stderr); } } while (0)
// ---- Wave 5b P2/P4: the Adaptive Looped Core's buffers (allocated only by a full-model single-GPU stage while the loop is on)
// Everything below is one device arena plus two host-mapped syndrome words; the disabled path never reaches it (0 B).
template <class O, class LS, class GEO, class SS>
inline bool loop_alloc(LS& L, const GEO& g, SS& ss, int max_t, std::string& err) {
    namespace q4l = archi_own::q4_loop;
    static constexpr auto gpu_alloc_device = O::f_gpu_alloc_device;
    static constexpr auto gpu_memset = O::f_gpu_memset;
    static constexpr auto mapped = O::f_c_mapped;
    static constexpr auto is_qsa_layer = O::f_c_is_qsa_layer;
    static constexpr auto shapes_of = O::f_c_shapes_of;
    const auto& cfg = O::f_kn_loop_runtime_config();
    const auto& W = O::f_kn_loop_runtime_weights();
    if (!W.loaded() || max_t < 1) { err = "verify loop: no sidecar weights loaded"; return false; }
    // the loop is built for Qwen4's 40 = 10 x (3 GDN + QSA) topology with the Core at 12..27: refuse any other geometry up front
    if (g.n_layers != 40 || g.hc != 4 || g.n_embd != 2048 || LS::kCoreEnd > g.n_layers) { err = "verify loop: the model is not the 40-layer hc4 Qwen4 the loop sidecar targets"; return false; }
    int n_gdn = 0, n_qsa = 0;
    for (int l = LS::kCoreBegin; l < LS::kCoreEnd; ++l) (is_qsa_layer(g, l) ? n_qsa : n_gdn)++;
    if (n_qsa != LS::kMixers || n_gdn != 12) { err = "verify loop: the Core segment is not 12 GDN + 4 QSA layers"; return false; }
    for (int m = 0; m < W.n_mixers; ++m) {
        const int ml = W.mixer_layers[m];
        if (ml < LS::kCoreBegin || ml >= LS::kCoreEnd || !is_qsa_layer(g, ml)) { err = "verify loop: a mixer layer is not a Core QSA layer"; return false; }
    }
    const auto sh = shapes_of(g);
    if (g.idx_key_dim != 128 || sh.idx_block < 2 || (sh.idx_block - 1) * g.idx_key_dim > 3 * 128) { err = "verify loop: unexpected indexer geometry"; return false; }
    const uint64_t MT = (uint64_t) max_t, C = (uint64_t) g.ssm_conv_channels, HV = (uint64_t) g.ssm_v_heads, ID = (uint64_t) g.idx_key_dim;
    const uint64_t KVW = (uint64_t) g.n_head_kv * (uint64_t) g.head_dim;
    const uint64_t TS = (uint64_t) (sh.idx_block - 1) * ID;
    L.gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size + (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    int64_t gi0 = -1, qi0 = -1, gi = 0, qi = 0;
    for (int l = 0; l < g.n_layers; ++l) {
        if (is_qsa_layer(g, l)) { if (l >= LS::kCoreBegin && qi0 < 0) qi0 = qi; ++qi; }
        else { if (l >= LS::kCoreBegin && gi0 < 0) gi0 = gi; ++gi; }
    }
    L.core_gdn0 = gi0; L.n_core_gdn = n_gdn; L.core_qsa0 = qi0;
    const bool snap = O::f_c_one_token_self_commit();   // the W == 1 self-commit path advances the state in place: its pre-token copy
    uint64_t total = 0;
    auto sz = [&](uint64_t bytes) { const uint64_t a = (bytes + 255) & ~uint64_t(255); const uint64_t o = total; total += a; return o; };
    const uint64_t row = MT * 8192 * 4;
    const uint64_t o_sp = sz(row), o_s0 = sz(row), o_sv = sz(row), o_pn = sz(row), o_oa = sz(row);
    const uint64_t o_pre = snap ? sz((uint64_t) n_gdn * L.gdn_floats * 4) : 0;
    const uint64_t o_k = sz((uint64_t) LS::kMixers * MT * KVW * 4), o_v = sz((uint64_t) LS::kMixers * MT * KVW * 4);
    const uint64_t o_qkv = sz(MT * C * 4), o_h = sz(MT * C * 4), o_gt = sz(MT * HV * 4), o_bt = sz(MT * HV * 4), o_ir = sz(MT * ID * 4);
    const uint64_t nw = (uint64_t) LS::kMixers * LS::kSpans;
    const uint64_t o_wt = sz(nw * TS * 4), o_wb = sz(nw * 4), o_wp = sz(nw * LS::kWinBlocks * ID * 4), o_wh = sz(nw * LS::kWinBlocks * ID * 2);
    const uint64_t o_tt = sz(TS * 4), o_tb = sz(4), o_tp = sz((uint64_t) LS::kTokBlocks * ID * 4), o_th = sz((uint64_t) LS::kTokBlocks * ID * 2);
    const uint64_t syn_n = (MT + 3) & ~uint64_t(3);
    const uint64_t o_s1 = sz(syn_n * 4), o_s2 = sz(syn_n * 4);
    void* arena = nullptr;
    if (!gpu_alloc_device(&arena, (size_t) total)) { err = "verify loop: the device buffers (" + std::to_string(total >> 20) + " MiB) do not fit"; return false; }
    gpu_memset(arena, 0, (size_t) total);
    auto* b = static_cast<uint8_t*>(arena);
    L.arena = arena; L.arena_bytes = total;
    L.S_prelude = (float*) (b + o_sp); L.S_0 = (float*) (b + o_s0); L.S_prev = (float*) (b + o_sv); L.S_penult = (float*) (b + o_pn); L.out_adapt = (float*) (b + o_oa);
    L.pre_snap_gdn = snap ? (float*) (b + o_pre) : nullptr;
    L.p1_snap_k = (float*) (b + o_k); L.p1_snap_v = (float*) (b + o_v);
    L.qkv_loop = (float*) (b + o_qkv); L.h_loop = (float*) (b + o_h); L.gate_loop = (float*) (b + o_gt); L.beta_loop = (float*) (b + o_bt); L.idx_raw_loop = (float*) (b + o_ir);
    L.idx_win_tail = (float*) (b + o_wt); L.idx_win_bpos = (int32_t*) (b + o_wb); L.idx_win_pooled = (float*) (b + o_wp); L.idx_win_pooled_bf16 = (uint16_t*) (b + o_wh);
    L.idx_tok_tail = (float*) (b + o_tt); L.idx_tok_bpos = (int32_t*) (b + o_tb); L.idx_tok_pooled = (float*) (b + o_tp); L.idx_tok_pooled_bf16 = (uint16_t*) (b + o_th);
    L.syn1_dev = (float*) (b + o_s1); L.syn2_dev = (float*) (b + o_s2);
    if (!mapped((size_t) syn_n * 4, (void**) &L.h_syn1, (void**) &L.m_syn1) || !mapped((size_t) syn_n * 4, (void**) &L.h_syn2, (void**) &L.m_syn2)) {
        err = "verify loop: the syndrome staging allocation failed";
        return false;
    }
    std::string serr;
    if (!O::f_kn_loop_bridge_scratch_alloc((int) MT, std::max(W.entry_rank, W.mixer_rank), L.sc, serr)) { err = "verify loop: " + serr; return false; }
    L.auto_mode = cfg.effective_mode() == q4l::LoopMode::Auto;
    L.passes = cfg.effective_passes();
    L.tau1 = cfg.tau_p1; L.tau2 = cfg.tau_p2; L.cd_omega = cfg.cd_omega;
    L.cd_prev = cfg.cd_ref == q4l::LoopCdRef::Prev; L.cd_rms_match = cfg.cd_rms_match; L.cd_per_stream = cfg.cd_per_stream;
    for (int sg = 0; sg < LS::kSegs; ++sg) L.lay[sg] = L.layers_of(sg, (int) g.n_layers);
    L.on = true;
    std::fprintf(stderr, "architec verify loop: %s, up to %d passes, %.2f MiB of loop buffers + %.2f MiB bridge scratch%s\n", L.auto_mode ? "auto" : "fixed",
                 L.passes, (double) total / 1048576.0, (double) L.sc.arena_bytes / 1048576.0, snap ? "" : " (no one-token self-commit: no pre-token GDN copy)");
    return true;
}

// ---- Verifier::init
template <class O, class Bind>
inline bool init_verifier(Bind& vwb, const typename O::t_WeightTable& wt, const typename O::t_ModelGeometry& g, typename O::t_SessionState& ss, const typename O::t_VerifyHits& hits, const typename O::t_NativeHead* head, int max_t, std::string& err) {
    VWD_USE_OPS(O);
    auto& R_ = vwb.R_;
    auto& always_publish_ = vwb.always_publish_;
    auto& arena_ = vwb.arena_;
    auto& attn32_ = vwb.attn32_;
    auto& attn_ = vwb.attn_;
    auto& attn_scratch_ = vwb.attn_scratch_;
    auto& attn_scratch_floats_ = vwb.attn_scratch_floats_;
    auto& beta_L_ = vwb.beta_L_;
    auto& bo_ = vwb.bo_;
    auto& cap_ = vwb.cap_;
    auto& commit_ = vwb.commit_;
    auto& commit_done_ = vwb.commit_done_;
    auto& copy_ = vwb.copy_;
    auto& cs_ = vwb.cs_;
    auto& device_ = vwb.device_;
    auto& device_plan_ = vwb.device_plan_;
    auto& df_branch_ = vwb.df_branch_;
    auto& df_side_ = vwb.df_side_;
    auto& emb_ = vwb.emb_;
    auto& ext_stream_ = vwb.ext_stream_;
    auto& fetch_branch_ = vwb.fetch_branch_;
    auto& fetch_side_ = vwb.fetch_side_;
    auto& g_ = vwb.g_;
    auto& gate_L_ = vwb.gate_L_;
    auto& h_L_ = vwb.h_L_;
    auto& h_commit_ = vwb.h_commit_;
    auto& h_flagA_ = vwb.h_flagA_;
    auto& h_flagB_ = vwb.h_flagB_;
    auto& h_flag_ = vwb.h_flag_;
    auto& h_ids_ = vwb.h_ids_;
    auto& h_nf_ = vwb.h_nf_;
    auto& h_out_ = vwb.h_out_;
    auto& h_plan_ = vwb.h_plan_;
    auto& h_ple_ = vwb.h_ple_;
    auto& h_pos_ = vwb.h_pos_;
    auto& h_route_ = vwb.h_route_;
    auto& h_seq_ = vwb.h_seq_;
    auto& h_step_ = vwb.h_step_;
    auto& h_tok_ = vwb.h_tok_;
    auto& h_w_ = vwb.h_w_;
    auto& h_x_ = vwb.h_x_;
    auto& h_ymiss_ = vwb.h_ymiss_;
    auto& had_sh_ = vwb.had_sh_;
    auto& had_sx_ = vwb.had_sx_;
    auto& hand_in_ = vwb.hand_in_;
    auto& hand_out_ = vwb.hand_out_;
    auto& head_ = vwb.head_;
    auto& head_inj_ = vwb.head_inj_;
    auto& head_logits_ = vwb.head_logits_;
    auto& head_mixed_ = vwb.head_mixed_;
    auto& hist_snap_ = vwb.hist_snap_;
    auto& hit_count_ = vwb.hit_count_;
    auto& hit_dst_ = vwb.hit_dst_;
    auto& hit_out_ = vwb.hit_out_;
    auto& hit_scratch_ = vwb.hit_scratch_;
    auto& hit_slot_ = vwb.hit_slot_;
    auto& hit_xq_ = vwb.hit_xq_;
    auto& hit_xs_ = vwb.hit_xs_;
    auto& hits_ = vwb.hits_;
    auto& ids_ = vwb.ids_;
    auto& idx_raw_L_ = vwb.idx_raw_L_;
    auto& inj2_ = vwb.inj2_;
    auto& inj_ = vwb.inj_;
    auto& kProfPer = vwb.kProfPer;
    auto& kStagingBlobs = vwb.kStagingBlobs;
    auto& kcur_ = vwb.kcur_;
    auto& lb_ = vwb.lb_;
    auto& le_ = vwb.le_;
    auto& lo_ = vwb.lo_;
    auto& logits_ = vwb.logits_;
    auto& m_commit_ = vwb.m_commit_;
    auto& m_flagA_ = vwb.m_flagA_;
    auto& m_flagB_ = vwb.m_flagB_;
    auto& m_flag_ = vwb.m_flag_;
    auto& m_ids_ = vwb.m_ids_;
    auto& m_nf_ = vwb.m_nf_;
    auto& m_out_ = vwb.m_out_;
    auto& m_plan_ = vwb.m_plan_;
    auto& m_ple_ = vwb.m_ple_;
    auto& m_pos_ = vwb.m_pos_;
    auto& m_route_ = vwb.m_route_;
    auto& m_seq_ = vwb.m_seq_;
    auto& m_step_ = vwb.m_step_;
    auto& m_tok_ = vwb.m_tok_;
    auto& m_w_ = vwb.m_w_;
    auto& m_x_ = vwb.m_x_;
    auto& m_ymiss_ = vwb.m_ymiss_;
    auto& max_blocks_ = vwb.max_blocks_;
    auto& max_t_ = vwb.max_t_;
    auto& mixed_ = vwb.mixed_;
    auto& n_vocab_ = vwb.n_vocab_;
    auto& nat_xq_ = vwb.nat_xq_;
    auto& nat_xr_ = vwb.nat_xr_;
    auto& one_ = vwb.one_;
    auto& parts_ = vwb.parts_;
    auto& plan_ = vwb.plan_;
    auto& plan_i32_ = vwb.plan_i32_;
    auto& ple_ = vwb.ple_;
    auto& ple_key_ = vwb.ple_key_;
    auto& ple_val_ = vwb.ple_val_;
    auto& pos_ = vwb.pos_;
    auto& prof_ = vwb.prof_;
    auto& prof_h_ = vwb.prof_h_;
    auto& prof_on_ = vwb.prof_on_;
    auto& qcur_ = vwb.qcur_;
    auto& qfull_ = vwb.qfull_;
    auto& qidx_ = vwb.qidx_;
    auto& qkv_L_ = vwb.qkv_L_;
    auto& res_graph_ = vwb.res_graph_;
    auto& rfuse_ctr_ = vwb.rfuse_ctr_;
    auto& rr_stats_ = vwb.rr_stats_;
    auto& rs_ = vwb.rs_;
    auto& sampling_ = vwb.sampling_;
    auto& scores_ = vwb.scores_;
    auto& segmented_ = vwb.segmented_;
    auto& sel_ = vwb.sel_;
    auto& sh_bf16_ = vwb.sh_bf16_;
    auto& sh_g_ = vwb.sh_g_;
    auto& sh_gate_ = vwb.sh_gate_;
    auto& sh_up_ = vwb.sh_up_;
    auto& shared_ = vwb.shared_;
    auto& sink_ = vwb.sink_;
    auto& skip_ = vwb.skip_;
    auto& slot_off_d_ = vwb.slot_off_d_;
    auto& ss_ = vwb.ss_;
    auto& staging_ = vwb.staging_;
    auto& step_ = vwb.step_;
    auto& tail_snap_ = vwb.tail_snap_;
    auto& tok_ = vwb.tok_;
    auto& vcur_ = vwb.vcur_;
    auto& w_ = vwb.w_;
    auto& wt_ = vwb.wt_;
    auto& xn_ = vwb.xn_;
    auto& xq_ = vwb.xq_;
    auto& y_ = vwb.y_;
    auto& y_dummy_ = vwb.y_dummy_;
    auto& z_ = vwb.z_;
    auto& tune_device = vwb.tune_device;
    static constexpr auto core_current_device = O::f_core_current_device;
    static constexpr auto gpu_alloc_device = O::f_gpu_alloc_device;
    static constexpr auto gpu_copy = O::f_gpu_copy;
    static constexpr auto gpu_device_name = O::f_gpu_device_name;
    static constexpr auto gpu_event_create = O::f_gpu_event_create;
    static constexpr auto gpu_memset = O::f_gpu_memset;
    static constexpr auto gpu_stream_create = O::f_gpu_stream_create;
    static constexpr auto k_NG_HC_DIM = O::c_k_NG_HC_DIM;
    static constexpr auto k_NG_HIST = O::c_k_NG_HIST;
    using k_QsaShapes = typename O::t_k_QsaShapes;
    static constexpr auto k_doorbell_visible = O::f_k_doorbell_visible;
    static constexpr auto k_fused_gr_supported = O::f_k_fused_gr_supported;
    static constexpr auto k_gpu_stamp_available = O::f_k_gpu_stamp_available;
    static constexpr auto k_graph_branch_pays = O::f_k_graph_branch_pays;
    static constexpr auto k_hadamard_device_signs = O::f_k_hadamard_device_signs;
    static constexpr auto k_kNonfiniteBlocks = O::c_k_kNonfiniteBlocks;
    static constexpr auto k_kStepCount = O::c_k_kStepCount;
    static constexpr auto k_kTopkMaxCells = O::c_k_kTopkMaxCells;
    static constexpr auto k_kVerifyMaxT = O::c_k_kVerifyMaxT;
    static constexpr auto k_moe_hit_grouped_scratch_bytes = O::f_k_moe_hit_grouped_scratch_bytes;
    static constexpr auto k_native_expert_scratch_bytes = O::f_k_native_expert_scratch_bytes;
    static constexpr auto k_native_q8_1_bytes = O::f_k_native_q8_1_bytes;
    static constexpr auto k_qsa_decode_attn_scratch_floats = O::f_k_qsa_decode_attn_scratch_floats;
    static constexpr auto k_qsa_selection_width = O::f_k_qsa_selection_width;
    static constexpr auto kcpu_MAXT = O::c_kcpu_MAXT;
    static constexpr auto kcpu_expert_layout = O::f_kcpu_expert_layout;
    static constexpr auto kcpu_hadamard_signs = O::f_kcpu_hadamard_signs;
    O::f_register_diag(vwb.self);
    
    device_ = current_device();   // a layer split's stage on another GPU: init runs on it (OnDevice)
    rr_stats_ = route_resident_cfg().stats_on(device_);   // ARCHI_ROUTE_RESIDENT: this GPU's counters, outside graph capture
    wt_ = &wt;
    g_ = &g;
    ss_ = &ss;
    hits_ = hits;
    head_ = head;
    max_t_ = max_t;
    sampling_.greedy = true;      // a fresh verifier samples greedily until set_sampling says otherwise
    sampling_.temperature = 0.0f;
    if (!vd::init_check_window(max_t, k_kVerifyMaxT, kcpu_MAXT, err)) return false;
    if (!vd::init_check_expert_tier(hits.d_res != nullptr && hits.cache_base != nullptr && hits.blob > 0, err)) return false;
    std::string why;
    if (!layer_verify_compatible(why)) {
        err = "verify: " + why + " (the verify window reproduces the default native decode path)";
        return false;
    }
    if (!k_fused_gr_supported(g.n_embd, g.hc, g.hc_lr) || ss.k != 8 || g.ssm_state_size != 128 ||
        g.ssm_d_conv != 4) {
        err = "verify: geometry differs from the artifact's";
        return false;
    }
    if (!vd::init_check_stage(lb_, le_, g.n_layers, hand_in_ != nullptr, hand_out_ != nullptr, err)) return false;
    const WeightRef* wo = wt.find("output.weight");
    if (wo == nullptr) { err = "verify: output.weight is missing"; return false; }
    n_vocab_ = wo->ne1;

    const k_QsaShapes s = shapes_of(g);
    cap_ = k_qsa_selection_width(k_kTopkMaxCells, s);
    max_blocks_ = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    attn_scratch_floats_ = (int64_t) k_qsa_decode_attn_scratch_floats(cap_, s);

    // ---- the mapped staging and the device arena: own/'s layout, the same sequence counted, then carved
    // APR: the rotated copy of the expert input (nat_xr_, T x N floats) only where a layer's gate/up is
    // Hadamard-folded; its one reader is that layer's had_gu branch of the expert input in pre()
    bool had_gu_any = false;
    {
        const auto& lay = kcpu_expert_layout();
        for (size_t l = 0; lay.native && l < lay.fmt.size(); ++l) had_gu_any = had_gu_any || lay.fmt[l].had_gu;
    }
    const vp::VerifyGeometry vg = verify_geometry(g, n_vocab_);
    const uint64_t T = (uint64_t) max_t, K = (uint64_t) ss.k;
    vp::VerifyArenaParams ap;
    ap.k = ss.k; ap.n_vocab = n_vocab_; ap.qsa_max_cells = ss.qsa_states[ss.qsa_primary()].max_cells;
    ap.idx_block = s.idx_block; ap.cap = cap_; ap.max_blocks = max_blocks_; ap.attn_scratch_floats = attn_scratch_floats_;
    ap.xq_bytes = k_native_q8_1_bytes(
        (int) std::max<uint64_t>(std::max<uint64_t>((uint64_t) g.n_embd, (uint64_t) g.ssm_value_dim),
                                 (uint64_t) g.n_head * (uint64_t) g.head_dim), (int) T);
    ap.moe_hit_scratch_bytes = k_moe_hit_grouped_scratch_bytes((int64_t) (T * K), g.n_embd, g.n_ff);
    ap.nat_expert_scratch_bytes = k_native_expert_scratch_bytes((int64_t) (T * K), g.n_ff);
    ap.max_blob = kcpu_expert_layout().max_blob; ap.had_gu_any = had_gu_any;
    ap.k_step_count = k_kStepCount; ap.verify_max_t = k_kVerifyMaxT;
    ap.nonfinite_blocks = k_kNonfiniteBlocks; ap.ng_hist = k_NG_HIST;
    ap.ng_hc_dim = k_NG_HC_DIM; ap.staging_blobs = kStagingBlobs; ap.n_prof_per = kProfPer;
    const vp::VerifyArenaLayout lay = vp::compute_verify_arena_layout(vg, max_t, head != nullptr, ss.ple.ready(), ap);
    plan_i32_ = lay.plan_i32;

    // ---- mapped staging
    bool ok = mapped(lay.tok_bytes, (void**) &h_tok_, (void**) &m_tok_) &&
              mapped(lay.step_bytes, (void**) &h_step_, (void**) &m_step_) &&
              mapped(lay.pos_bytes, (void**) &h_pos_, (void**) &m_pos_) &&
              mapped(lay.commit_bytes, (void**) &h_commit_, (void**) &m_commit_) &&
              mapped(lay.ple_bytes, (void**) &h_ple_, (void**) &m_ple_) &&
              mapped(lay.out_bytes, (void**) &h_out_, (void**) &m_out_) &&
              mapped(lay.nf_bytes, (void**) &h_nf_, (void**) &m_nf_) &&
              mapped(lay.x_bytes, (void**) &h_x_, (void**) &m_x_) &&
              mapped(lay.ids_bytes, (void**) &h_ids_, (void**) &m_ids_) &&
              mapped(lay.route_bytes, (void**) &h_route_, (void**) &m_route_) &&
              mapped(lay.w_bytes, (void**) &h_w_, (void**) &m_w_) &&
              mapped(lay.seq_bytes, (void**) &h_seq_, (void**) &m_seq_) &&
              mapped(lay.flag_bytes, (void**) &h_flag_, (void**) &m_flag_) &&
              mapped(lay.flagA_bytes, (void**) &h_flagA_, (void**) &m_flagA_) &&
              mapped(lay.flagB_bytes, (void**) &h_flagB_, (void**) &m_flagB_) &&
              mapped(lay.ymiss_bytes, (void**) &h_ymiss_, (void**) &m_ymiss_);
    if (!ok) { err = "verify: mapped staging allocation failed"; return false; }
    // the GPU plan: counts(4) | start(cap+1) | dst(cap) | tok(cap) | pad | ptr(cap u64) | ptr2(cap u64) | start2(cap+1)
    if (!mapped(lay.plan_bytes, (void**) &h_plan_, (void**) &m_plan_)) {
        err = "verify: mapped plan allocation failed";
        return false;
    }
    {
        vp::PlanSlotView pv;
        vp::init_plan_slot_view(pv, h_plan_, lay.plan_cap);
        sink_.counts = pv.counts; sink_.start = pv.start; sink_.dst = pv.dst; sink_.tok = pv.tok;
        sink_.ptr = pv.ptr; sink_.ptr2 = pv.ptr2; sink_.start2 = pv.start2; sink_.cap = pv.cap;
        sink_.publish = vwb.publish_plan_fp;
        sink_.fetch = vwb.fetch_dma_fp;
        sink_.ctx = vwb.self;
    }
    if (!gpu_alloc_device(&arena_, lay.arena_bytes)) {
        err = "verify: the device arena (" + std::to_string(lay.arena_bytes >> 20) + " MiB) does not fit";
        return false;
    }
    gpu_memset(arena_, 0, lay.arena_bytes);
    prof_on_ = archi::env::get("ARCHI_VERIFY_PROFILE") != nullptr;
    // The stamps are recorded in the window graph, so they need a clock a kernel reads: without one the profile is off
    // rather than the capture failing.  Level Zero native commands and profiling tags cannot be recorded in a graph.
    if (prof_on_ && !k_gpu_stamp_available()) {
        std::fprintf(stderr, "architec verify: ARCHI_VERIFY_PROFILE needs a device-scope clock (ext_oneapi_clock_device), "
                             "which this device does not have; the stage profile is off\n");
        prof_on_ = false;
    }
    if (prof_on_) {
        if (!gpu_alloc_device((void**) &prof_, lay.prof_bytes)) { prof_on_ = false; prof_ = nullptr; }
        else { gpu_memset(prof_, 0, lay.prof_bytes); prof_h_.assign(lay.prof_elems, 0); }
    }
    {
        vp::VerifyArenaPtrs q;
        vp::bind_verify_arena_ptrs(arena_, lay, q);
        tok_ = q.tok; step_ = q.step; pos_ = q.pos; commit_ = q.commit; ple_ = q.ple; emb_ = q.emb; R_ = q.R;
        mixed_ = q.mixed; bo_ = q.bo; inj_ = q.inj; inj2_ = q.inj2; lo_ = q.lo; rs_ = q.rs; xn_ = q.xn; xq_ = q.xq;
        qkv_L_ = q.qkv_L; h_L_ = q.h_L; gate_L_ = q.gate_L; beta_L_ = q.beta_L; z_ = q.z; y_ = q.y; y_dummy_ = q.y_dummy;
        qfull_ = q.qfull; qcur_ = q.qcur; kcur_ = q.kcur; vcur_ = q.vcur; idx_raw_L_ = q.idx_raw_L; qidx_ = q.qidx;
        scores_ = q.scores; sel_ = q.sel; attn_ = q.attn; attn32_ = q.attn32; attn_scratch_ = q.attn_scratch;
        tail_snap_ = q.tail_snap; logits_ = q.logits; w_ = q.w; ids_ = q.ids; shared_ = q.shared; parts_ = q.parts;
        hit_out_ = q.hit_out; hit_slot_ = q.hit_slot; hit_dst_ = q.hit_dst; hit_count_ = q.hit_count; plan_ = q.plan;
        staging_ = q.staging; hit_xq_ = q.hit_xq; hit_xs_ = q.hit_xs; nat_xq_ = q.nat_xq; nat_xr_ = q.nat_xr;
        hit_scratch_ = q.hit_scratch; head_mixed_ = q.head_mixed; head_inj_ = q.head_inj; sh_bf16_ = q.sh_bf16;
        sh_gate_ = q.sh_gate; sh_up_ = q.sh_up; sh_g_ = q.sh_g; head_logits_ = q.head_logits; one_ = q.one;
        hist_snap_ = q.hist_snap; ple_key_ = q.ple_key; ple_val_ = q.ple_val;
    }
    {
        const int32_t one = 1;
        if (!gpu_copy(one_, &one, sizeof one)) { err = "verify: the arena could not be set"; return false; }
    }
    try {   // APR (prism.hadamard, hadamard.txt): the sign vectors on this device, before any graph is recorded
        had_sx_ = k_hadamard_device_signs(kcpu_hadamard_signs((int) g.n_embd), (int) g.n_embd);
        had_sh_ = k_hadamard_device_signs(kcpu_hadamard_signs((int) g.n_ff), (int) g.n_ff);
    } catch (const std::exception& e) {
        err = std::string("verify: ") + e.what();
        return false;
    }
    sink_.staging = (unsigned long long) staging_;
    sink_.staging_cap = kStagingBlobs;
    // ARCHI_COPY_PRIO=1: the copy stream at high priority (upstream 728097fb6, opt-in)
    static const bool copy_prio = vd::env_flag(archi::env::get("ARCHI_COPY_PRIO"), false);
    copy_ = gpu_stream_create(copy_prio);
    if (copy_ == nullptr) {
        err = "verify: copy stream create failed";
        return false;
    }
    if (ext_stream_ != nullptr) cs_ = ext_stream_;   // set_stream (pipelined windows): the stage's shared stream
    else cs_ = gpu_stream_create();
    if (!cs_) {
        err = "verify: stream create failed";
        return false;
    }
    try {   // before any graph is recorded
        tune_device(g, cs_);
    } catch (const std::exception& e) {
        err = std::string("verify: ") + e.what();
        return false;
    }
    {   // the mixer's side branches (upstream 2e4ddf6e) where they pay on this device: measured once (the RTX 4070
        // +0.7%; the B70 lost 4%, its graphs' forks and joins cost more than the overlap gave).  ARCHI_DF_BRANCH=0|1
        // fixes the choice.
        const char* v = archi::env::get("ARCHI_DF_BRANCH");
        for (int i = 0; i < 2; ++i)
            if (!df_side_[i]) df_side_[i] = gpu_stream_create();
        if (!df_side_[0] || !df_side_[1]) df_branch_ = false;
        else if (v != nullptr) df_branch_ = vd::env_flag(v, false);
        else if (const auto pol = archi_own::b70_startup::graph_branch_policy(
                     gpu_device_name(core_current_device()), false)) {
            df_branch_ = *pol;   // the Arc Pro B70: 223.5 us in a row, 243.8 branched, at every logged start
            std::fprintf(stderr, "architec: b70_startup_policy: graph side branches: not used [bench skipped]\n");
        } else {
            try {
                df_branch_ = k_graph_branch_pays(cs_, df_side_[0], df_side_[1]);
            } catch (const std::exception&) {
                df_branch_ = false;   // a device that cannot record such a graph keeps one queue
            }
        }
        // the PCIe share's fetch on a side branch of the window graph, beside the VRAM hits (post()): the fetch waits
        // on the link, the hits on the GPU, so side by side the hits' time hides under the fetch.  Where the graph's
        // branches pay (df_branch_) unless ARCHI_FETCH_BRANCH=0|1 fixes it.
        if (!fetch_side_) fetch_side_ = gpu_stream_create();
        fetch_branch_ = fetch_side_ != nullptr && vd::env_flag(archi::env::get("ARCHI_FETCH_BRANCH"), df_branch_);
    }
    if (!gpu_event_create(&commit_done_)) {
        err = "verify: event create failed";
        return false;
    }
    {
        const char* v = archi::env::get("ARCHI_VERIFY_SEGMENTED");
        const bool is_igpu = O::f_c_device_is_integrated(device_);
        segmented_ = archi_own::q4_uma::resolve_uma_segmented_default(is_igpu, v, k_doorbell_visible(cs_));
        if (segmented_) {
            if (v == nullptr && archi_own::q4_uma::uma_active(is_igpu)) {
                std::fprintf(stderr, "architec verify: uma_policy: segmented=1 (default on iGPU doorbell path; "
                                     "all-resident zero-doorbell single graph used when every expert fits)\n");
            } else {
                std::fprintf(stderr, "architec verify: the GPU's running kernels do not see the host's writes: each window "
                                     "runs as segments the host launches (slower)\n");
            }
        }
    }
    // E-6: a layer whose routed experts are all resident is planned on the device (ARCHI_VERIFY_DEVICE_PLAN=1: on;
    // exact, but neutral on RIBPC 1-2 GPUs: off by default)
    // (not with set_always_publish: the device table may lag the host's while windows are in flight)
    device_plan_ = !always_publish_ && vd::env_flag(archi::env::get("ARCHI_VERIFY_DEVICE_PLAN"), false);
    res_graph_ = !always_publish_ && hits.h_res != nullptr && hits.d_res != nullptr &&
                 vd::env_flag(archi::env::get("ARCHI_VERIFY_RESIDENT_GRAPH"), true);
    {   // ARCHI_ROUTE_FUSE=2: the counter of the one-work-group-a-token launch, allocated here (never inside a recording)
        const char* rf = archi::env::get("ARCHI_ROUTE_FUSE");
        if (rf != nullptr && std::strtol(rf, nullptr, 10) == 2 &&
            !(gpu_alloc_device((void**) &rfuse_ctr_, 64) && gpu_memset(rfuse_ctr_, 0, 64)))
            rfuse_ctr_ = nullptr;   // falls back to the one-launch v1
    }
    if (device_plan_ || res_graph_) {
        bool ok2 = gpu_alloc_device((void**) &skip_, 64) && gpu_memset(skip_, 0, 64);
        if (ok2 && hits.slot_off != nullptr && hits.n_slots > 0) {
            ok2 = gpu_alloc_device((void**) &slot_off_d_, (size_t) hits.n_slots * sizeof(unsigned long long)) &&
                  gpu_copy(slot_off_d_, hits.slot_off, (size_t) hits.n_slots * sizeof(unsigned long long));
        }
        if (!ok2) { device_plan_ = false; res_graph_ = false; }
    }
    {   // Wave 5b: the Adaptive Looped Core's buffers: only a full-model single-GPU stage, never the segmented / pipelined forms (0 B otherwise)
        auto& L = vwb.self->loop();
        L = {};
        if (O::f_kn_loop_runtime_active() && lb_ == 0 && le_ == g.n_layers && !segmented_ && !always_publish_) {
            if (!loop_alloc<O>(L, g, ss, max_t, err)) return false;
        } else if (O::f_kn_loop_runtime_active()) {
            std::fprintf(stderr, "architec verify loop: this verifier (stage %lld..%lld%s%s) runs the stock path\n", (long long) lb_, (long long) le_,
                         segmented_ ? ", segmented" : "", always_publish_ ? ", pipelined" : "");
        }
    }
    std::fprintf(stderr, "architec verify: window up to %d tokens, %.1f MiB of device buffers\n", max_t,
                 (double) lay.arena_bytes / 1048576.0);
    return true;
}

// ---- Verifier::record_window
template <class O, class Bind>
inline bool record_window(Bind& vwb, int T, typename O::t_gpu_Stream cs, std::string& err, const float* batch_cvec_scales = nullptr) {
    VWD_USE_OPS(O);
    auto& R_ = vwb.R_;
    auto& always_publish_ = vwb.always_publish_;
    auto& attn32_ = vwb.attn32_;
    auto& attn_ = vwb.attn_;
    auto& attn_scratch_ = vwb.attn_scratch_;
    auto& attn_scratch_floats_ = vwb.attn_scratch_floats_;
    auto& batch_rec_ = vwb.batch_rec_;
    auto& beta_L_ = vwb.beta_L_;
    auto& bo_ = vwb.bo_;
    auto& brow_ = vwb.brow_;
    auto& cap_ = vwb.cap_;
    auto& device_plan_ = vwb.device_plan_;
    auto& df_branch_ = vwb.df_branch_;
    auto& df_side_ = vwb.df_side_;
    auto& emb_ = vwb.emb_;
    auto& fetch_branch_ = vwb.fetch_branch_;
    auto& fetch_side_ = vwb.fetch_side_;
    auto& g_ = vwb.g_;
    auto& gate_L_ = vwb.gate_L_;
    auto& groups_ = vwb.groups_;
    auto& h_L_ = vwb.h_L_;
    auto& had_sh_ = vwb.had_sh_;
    auto& had_sx_ = vwb.had_sx_;
    auto& hand_in_ = vwb.hand_in_;
    auto& hand_out_ = vwb.hand_out_;
    auto& head_ = vwb.head_;
    auto& head_logits_ = vwb.head_logits_;
    auto& head_mixed_ = vwb.head_mixed_;
    auto& hist_snap_ = vwb.hist_snap_;
    auto& hit_out_ = vwb.hit_out_;
    auto& hit_scratch_ = vwb.hit_scratch_;
    auto& hit_xq_ = vwb.hit_xq_;
    auto& hit_xs_ = vwb.hit_xs_;
    auto& hits_ = vwb.hits_;
    auto& ids_ = vwb.ids_;
    auto& idx_raw_L_ = vwb.idx_raw_L_;
    auto& inj2_ = vwb.inj2_;
    auto& inj_ = vwb.inj_;
    auto& kPcieGroupRows = vwb.kPcieGroupRows;
    auto& kProfPer = vwb.kProfPer;
    auto& kStagingBlobs = vwb.kStagingBlobs;
    auto& kcur_ = vwb.kcur_;
    auto& lb_ = vwb.lb_;
    auto& le_ = vwb.le_;
    auto& lo_ = vwb.lo_;
    auto& logits_ = vwb.logits_;
    auto& m_flagA_ = vwb.m_flagA_;
    auto& m_flagB_ = vwb.m_flagB_;
    auto& m_flag_ = vwb.m_flag_;
    auto& m_ids_ = vwb.m_ids_;
    auto& m_nf_ = vwb.m_nf_;
    auto& m_out_ = vwb.m_out_;
    auto& m_plan_ = vwb.m_plan_;
    auto& m_ple_ = vwb.m_ple_;
    auto& m_pos_ = vwb.m_pos_;
    auto& m_route_ = vwb.m_route_;
    auto& m_seq_ = vwb.m_seq_;
    auto& m_step_ = vwb.m_step_;
    auto& m_tok_ = vwb.m_tok_;
    auto& m_w_ = vwb.m_w_;
    auto& m_x_ = vwb.m_x_;
    auto& m_ymiss_ = vwb.m_ymiss_;
    auto& max_blocks_ = vwb.max_blocks_;
    auto& max_t_ = vwb.max_t_;
    auto& mixed_ = vwb.mixed_;
    auto& n_vocab_ = vwb.n_vocab_;
    auto& nat_xq_ = vwb.nat_xq_;
    auto& nat_xr_ = vwb.nat_xr_;
    auto& one_ = vwb.one_;
    auto& parts_ = vwb.parts_;
    auto& plan_ = vwb.plan_;
    auto& plan_i32_ = vwb.plan_i32_;
    auto& ple_ = vwb.ple_;
    auto& ple_key_ = vwb.ple_key_;
    auto& ple_val_ = vwb.ple_val_;
    auto& pos_ = vwb.pos_;
    auto& prof_ = vwb.prof_;
    auto& prof_on_ = vwb.prof_on_;
    auto& qcur_ = vwb.qcur_;
    auto& qfull_ = vwb.qfull_;
    auto& qidx_ = vwb.qidx_;
    auto& qkv_L_ = vwb.qkv_L_;
    auto& recording_nopcie_ = vwb.recording_nopcie_;
    auto& recording_res_ = vwb.recording_res_;
    auto& rfuse_ctr_ = vwb.rfuse_ctr_;
    auto& route_rec_ = vwb.route_rec_;
    auto& row_base_ = vwb.row_base_;
    auto& rr_stats_ = vwb.rr_stats_;
    auto& rs_ = vwb.rs_;
    auto& scores_ = vwb.scores_;
    auto& seg_out_ = vwb.seg_out_;
    auto& segmented_ = vwb.segmented_;
    auto& sel_ = vwb.sel_;
    auto& sh_bf16_ = vwb.sh_bf16_;
    auto& sh_g_ = vwb.sh_g_;
    auto& sh_gate_ = vwb.sh_gate_;
    auto& sh_up_ = vwb.sh_up_;
    auto& shared_ = vwb.shared_;
    auto& sink_ = vwb.sink_;
    auto& skip_ = vwb.skip_;
    auto& slot_off_d_ = vwb.slot_off_d_;
    auto& slots_ = vwb.slots_;
    auto& split_ = vwb.split_;
    auto& ss_ = vwb.ss_;
    auto& staging_ = vwb.staging_;
    auto& step_ = vwb.step_;
    auto& tail_snap_ = vwb.tail_snap_;
    auto& tail_snap_b_ = vwb.tail_snap_b_;
    auto& tok_ = vwb.tok_;
    auto& vcur_ = vwb.vcur_;
    auto& w_ = vwb.w_;
    auto& wt_ = vwb.wt_;
    auto& xn_ = vwb.xn_;
    auto& xq_ = vwb.xq_;
    auto& y_ = vwb.y_;
    auto& z_ = vwb.z_;
    auto& handoff_floats = vwb.handoff_floats;
    auto& nan_guard_on = vwb.nan_guard_on;
    auto& ple_stage = vwb.ple_stage;
    using gpu_Graph = typename O::t_gpu_Graph;
    using gpu_Stream = typename O::t_gpu_Stream;
    static constexpr auto gpu_begin_capture = O::f_gpu_begin_capture;
    static constexpr auto gpu_copy2d_async = O::f_gpu_copy2d_async;
    static constexpr auto gpu_end_capture = O::f_gpu_end_capture;
    static constexpr auto gpu_last_error = O::f_gpu_last_error;
    static constexpr auto gpu_stream_fork = O::f_gpu_stream_fork;
    static constexpr auto gpu_stream_join = O::f_gpu_stream_join;
    static constexpr auto k_logits_nonfinite_rows = O::f_k_logits_nonfinite_rows;
    static constexpr auto k_sample_greedy_nonfinite = O::f_k_sample_greedy_nonfinite;
    static constexpr auto kcpu_expert_layout = O::f_kcpu_expert_layout;
    const ModelGeometry& g = *g_;
    const WeightTable& wt = *wt_;
    SessionState& ss = *ss_;
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, C = g.ssm_conv_channels, ZV = g.ssm_value_dim;
    const int64_t HV = g.ssm_v_heads, HK = g.ssm_k_heads, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const int64_t IQ = g.idx_q_heads, ID = g.idx_key_dim, NE = g.n_expert, MT = max_t_;
    const QsaShapes s = shapes_of(g);
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    // ---- Wave 5b: the Adaptive Looped Core (Core L12..27 run several times).  While L.on is false none of this is reached: the window is
    // recorded exactly as before (same nodes, same rings).  `loop_pass` is the Core pass pre() is recording (0 = the anchor pass whose
    // state is what the caches keep, Spec 4.1); `pend_ovr` >= 0 overrides the first layer's pending-write flag after a flush / bridge.
    auto& L = vwb.self->loop();
    const bool loop_on = L.on;
    const int loop_seg = loop_on ? L.rec_seg : 0;
    const bool seg_first = !loop_on || loop_seg == L.kWhole || loop_seg == L.kP0;
    const bool seg_head = !loop_on || loop_seg == L.kWhole || loop_seg == L.kCodaFast || loop_seg == L.kCodaCommit;
    int loop_pass = 0;
    int pend_ovr = -1;
    uint32_t n_done[2] = {0, 0};   // post()s recorded per group: a layer that runs again rings again (ring = instance number, = the old (l - lb) * G + grp + 1 off the loop)
    static constexpr auto lp_entry = O::f_kn_loop_entry_q4;
    static constexpr auto lp_mixer = O::f_kn_loop_mixer_q4;
    static constexpr auto lp_syndrome = O::f_kn_loop_hc_syndrome_l27_q4;
    static constexpr auto lp_select = O::f_kn_loop_select_adapt_rows_q4;
    static constexpr auto lp_cd = O::f_kn_loop_cd_hidden_q4;
    static constexpr auto lp_conv = O::f_kn_loop_gdn_conv_l2_anchor_q4;
    static constexpr auto lp_step = O::f_kn_loop_gdn_step_norm_anchor_q4;
    static constexpr auto lp_idx_snap = O::f_kn_loop_qsa_idx_snap_q4;
    static constexpr auto lp_idx_restore = O::f_kn_loop_qsa_idx_restore_q4;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    const int64_t TS = (s.idx_block - 1) * ID;
    const bool ple_on = ss.ple.ready() && ple_stage();
    auto Rt = [&](int t) { return R_ + (size_t) t * HC * N; };
    const int G = (split_ && T >= 2 && !batch_rec_ && !loop_on) ? 2 : 1;   // a batch window is one group; the loop runs one group (its bridges act on all rows)
    // ARCHI_DF_BRANCH: mixer work that reads only the layer's input on a side branch of the graph.  fork(i): side i
    // after everything on cs so far; join(i): cs after everything on side i - a branch never races with what came
    // before its fork or after its join.  Not in a split or batch window, nor under the profiler (its stamps are on cs).
    const bool br = df_branch_ && G == 1 && !batch_rec_ && !prof_on_;
    auto fork = [&](int i) { return gpu_stream_fork(cs, df_side_[i]); };
    auto join = [&](int i) { return gpu_stream_join(cs, df_side_[i]); };
    // see Verifier::commit; not in a pipelined window (always_publish_), which a misprediction rolls back
    const bool self_commit = T == 1 && !batch_rec_ && !always_publish_ && one_token_self_commit();
    // the one-token self-commit advances the state in place during pass 0: the extra passes run from the pre-token copy taken before the Core
    const bool snap_gdn = loop_on && self_commit && L.pre_snap_gdn != nullptr;
    static const bool dec_batch = [] { const char* v = archi::env::get("ARCHI_DEC_BATCH"); return v == nullptr || std::atoi(v) != 0; }();
    auto stamp = [&](int64_t l, int i, int grp) { if (prof_on_ && grp == 0) gpu_stamp(prof_, (int) (l * kProfPer + i), cs); };
    const int tb_[2] = {0, (T + 1) / 2}, te_[2] = {G == 2 ? (T + 1) / 2 : T, T};
    bool gate_later_[2] = {false, false};   // the group's shared rows still to be scaled by the combine (pre -> post)
    if (!batch_rec_) groups_[T] = G;
    const int64_t nQall = g.n_qsa_layers();
    // a batch window: row t is slot t, whose state lives in its own session (upstream PR #559)
    auto slot_ss = [&](int t) -> SessionState& { return batch_rec_ ? *slots_[(size_t) brow_[t]] : ss; };

    // ---- the window's inputs, from mapped staging
    if (seg_first) {   // the later sub-graphs of an Auto window read the device copies the first one made
    copy_i32_from_mapped(tok_, m_tok_, T, cs);
    copy_i32_from_mapped(step_, m_step_, (int64_t) T * kStepCount, cs);
    copy_i32_from_mapped(pos_, m_pos_, (int64_t) MT * (NH + NKV + IQ), cs);
    }
    // per-ROW positions of the K rows [t][NKV] and the indexer query rows [t][IQ] (for batched RoPE)
    const int32_t* pos_k = pos_ + MT * NH;
    const int32_t* pos_i = pos_ + MT * (NH + NKV);
    // The window's PLE rows: read from the table by the host after the launch, while the GPU runs layer 0, and
    // copied in at layer 1 after the GPU's wait for layer 0's flag (upstream a36be1db reads them at layer 0's ring):
    // the reads no longer hold the window's launch back (0.35 ms a window on the RTX 4070).  Not where the host
    // raises no flag for layer 0 before layer 1: the resident graph, a batch window, a stage that starts after layer 0.
    const bool ple_late = ple_on && !recording_res_ && !batch_rec_ && lb_ == 0;
    if (seg_first && ple_on && !ple_late) copy_from_mapped(ple_, m_ple_, (int64_t) T * N, cs);

    // ---- the embeddings, broadcast to the hc streams - or, in a later stage of a layer split, the previous stage's
    // residual, pending write and inject (see set_stage)
    const int64_t HB = handoff_floats(g);
    const int hrow0 = batch_rec_ ? row_base_ : 0;   // a slot group's own hand-off rows (batch_launch)
    if (!seg_first) {
        // an Auto sub-graph after the first: R_ and the staging are already in place
    } else if (lb_ > 0) {
        for (int t = 0; t < T; ++t) {
            const float* hin = hand_in_ + (size_t) (hrow0 + t) * HB;
            copy_from_mapped(Rt(t), hin, HC * N, cs);
            copy_from_mapped(bo_ + (size_t) t * N, hin + HC * N, N, cs);
            copy_from_mapped(inj2_ + (size_t) t * HC, hin + HC * N + N, HC, cs);
        }
    } else if (const NativeEmbed* ne = native_embed()) {       // plan v0.3 P6: the GGUF-form table
        ne->gather_dev(tok_, T, emb_, cs);
        broadcast_streams(emb_, R_, N, (int) HC, T, cs);
    } else {
        const WeightRef* w = wt.find("token_embd.weight");
        if (w == nullptr || w->codebook_iq4nl || (w->code_bits != 2 && w->code_bits != 4 && w->code_bits != 8)) {
            err = "verify: token_embd.weight is missing or not an S2/S4/S8 tensor";
            return false;
        }
        const auto* codes = (const uint8_t*) w->data;
        const auto* scales = (const float*) (codes + w->codes_bytes);
        const auto* offsets = w->has_offset ? (const float*) (codes + w->codes_bytes + w->scales_bytes) : nullptr;
        const uint64_t row_codes = (uint64_t) (w->ne0 / (8 / w->code_bits));
        const uint64_t row_groups = (uint64_t) (w->ne0 / w->group_elems);
        embedding_gather_dev(codes, scales, offsets, tok_, T, w->ne0, w->code_bits, w->code_bias, w->group_elems,
                             row_codes, row_groups, emb_, cs);
        broadcast_streams(emb_, R_, N, (int) HC, T, cs);
    }

    // per-layer state indices (GDN and QSA layers are numbered separately)
    std::vector<int64_t> gdn_idx((size_t) g.n_layers, -1), qsa_idx((size_t) g.n_layers, -1);
    {
        const ss4::LayerSlotLayout slots = ss4::LayerSlotLayout::q4_default((int32_t) g.n_layers, 1);
        if (slot_layout_matches(g.n_layers, [&](int64_t l) { return (bool) is_qsa_layer(g, l); })) {
            for (int64_t l = 0; l < g.n_layers; ++l) {   // pass_slot = 0: the slot index is the ordinal
                const ss4::StateSlotKey key{(int32_t) l, 0};
                if (slots.is_qsa_layer(key.layer)) qsa_idx[(size_t) l] = slots.qsa_slot_index(key);
                else gdn_idx[(size_t) l] = slots.gdn_slot_index(key);
            }
        } else {
            int64_t qi = 0, gi = 0;
            for (int64_t l = 0; l < g.n_layers; ++l) {
                if (is_qsa_layer(g, l)) qsa_idx[(size_t) l] = qi++;
                else gdn_idx[(size_t) l] = gi++;
            }
        }
    }

    // ---------------------------------------------------------------- pre(l, group): up to the ring
    auto pre = [&](int64_t l, int grp) -> bool {
        const int tb = tb_[grp], te = te_[grp], n = te - tb;
        stamp(l, 0, grp);
        const LayerView v(wt, l);
        const char* pfx[2] = {"hc_attn_", "hc_ffn_"};
        const WeightRef *wn[2], *wd[2], *wu[2], *wi[2];
        for (int h = 0; h < 2; ++h) {
            wn[h] = need(v, (std::string(pfx[h]) + "norm.weight").c_str(), err);
            wd[h] = need(v, (std::string(pfx[h]) + "down.weight").c_str(), err);
            wu[h] = need(v, (std::string(pfx[h]) + "up.weight").c_str(), err);
            wi[h] = need(v, (std::string(pfx[h]) + "inject.weight").c_str(), err);
            if (!wn[h] || !wd[h] || !wu[h] || !wi[h]) return false;
        }
        // the previous layer's FFN write, folded into this layer's first read (a control vector after it has
        // already applied it)
        const bool prev_cvec_applied = l > 0 && cvec_q4_block_end_applied(
            cvec().covers(l - 1), cvec().apply_target, loop_on, loop_pass, l - 1, L.kCoreBegin, L.kCoreEnd);
        bool pending = l > 0 && !prev_cvec_applied;
        if (pend_ovr >= 0) pending = pend_ovr != 0;   // Wave 5b: after a flush / bridge R_ is materialized
        if (l == 1 && ple_on) {
            if (ple_late && grp == 0) {
                wait_flag_ge(m_flag_, 1, cs);
                copy_from_mapped(ple_, m_ple_, (int64_t) T * N, cs);
            }
            float* normalized = (float*) ((uint8_t*) ss.ple.scratch + ple_block_scratch_bytes());
            // the window's residual writes in one launch (each row its own R, block output and injection)
            if (dec_batch) gr_write_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, gs, Rt(tb), n, cs);
            // The key and value projections depend only on each row's n-gram embedding: the group's rows go through
            // the multi-row forms of the same kernels, the weights read once, each row's arithmetic the single-row
            // call's (upstream d92c9feb).  The history-dependent rest stays row by row.  ARCHI_PLE_BATCH=0: row by row.
            static const bool ple_batch = [] {
                const char* v = archi::env::get("ARCHI_PLE_BATCH");
                return v == nullptr || std::strtol(v, nullptr, 10) != 0;
            }();
            PleWeights pw = ss.ple.w;
            const bool nkey = pw.key_native_data != nullptr && pw.key_bf16 == nullptr;
            const bool batched = ple_batch && n > 1 && (pw.key_bf16 != nullptr || nkey) && ple_native_bf16();
            if (batched) {
                try {
                    if (pw.key_bf16 != nullptr) {
                        bf16_gemv_fp32_mmvf_multi(ple_ + tb * N, N, pw.key_bf16, ple_key_ + (size_t) tb * NG_HC_DIM,
                                                  NG_HC_DIM, N, NG_HC_DIM, n, cs);
                    } else {
                        native_quantize_q8_1(ple_ + tb * N, xq_, (int) N, n, cs);
                        native_mmvq(pw.key_native_type, pw.key_native_data, xq_, ple_key_ + (size_t) tb * NG_HC_DIM,
                                    (int) N, NG_HC_DIM, n, cs);
                    }
                    bf16_gemv_fp32_mmvf_multi(ple_ + tb * N, N, pw.value_bf16, ple_val_ + tb * N, N, N, N, n, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE batch: ") + e.what();
                    return false;
                }
            }
            // with the batched projections and the native post-ops, the rows' post-ops in one pass that also writes
            // the commit's history snapshots: native_ple_postops_batch's arithmetic is the rows' calls with the history
            // advanced after each (upstream 2e4ddf6e's ARCHI_DF_PLE).  Scratch: the group's expert rows (parts_,
            // hit_out_, combined by now) and lo_ (the next read rewrites it).  ARCHI_DF_PLE=0: row by row.
            static const bool df_ple = [] {
                const char* e = archi::env::get("ARCHI_DF_PLE");
                return e == nullptr || std::strtol(e, nullptr, 10) != 0;
            }();
            const bool ple_pass = df_ple && batched && dec_batch && !batch_rec_ && ple_native_postops_enabled();
            if (ple_pass) {
                try {
                    native_ple_postops_batch_snap(ple_key_ + (size_t) tb * NG_HC_DIM, Rt(tb), ple_val_ + tb * N,
                                                  ss.ple.hist, ss.ple.w, parts_ + (size_t) tb * K * N,
                                                  hit_out_ + (size_t) tb * K * N, lo_ + (size_t) tb * g.hc_lr, n,
                                                  hist_snap_ + (size_t) tb * HS, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE (window): ") + e.what();
                    return false;
                }
            }
            for (int t = tb; t < te && !ple_pass; ++t) {
                if (batched) {
                    pw.pre_key = ple_key_ + (size_t) t * NG_HC_DIM;
                    pw.pre_value = ple_val_ + t * N;
                }
                if (!dec_batch) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                PleOut po;
                po.normalized = normalized;
                po.result = Rt(t);
                float* hist = batch_rec_ ? slot_ss(t).ple_hist : ss.ple.hist;   // the row's own history
                try {
                    ple_block(ple_ + t * N, Rt(t), hist, pw, po, ss.ple.scratch, cs);
                    ple_history_advance(hist, normalized, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE: ") + e.what();
                    return false;
                }
                copy_from_mapped(hist_snap_ + (size_t) t * HS, hist, HS, cs);
            }
            pending = false;
        }
        auto gr_read_group = [&](int half, bool apply, float* inj_prev, float* inj_out) {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = tb; t < te; ++t) {
                FusedGrArgs& a = fa[t - tb];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = apply;
                a.bo_prev = bo_ + t * N; a.inj_prev = inj_prev + t * HC;
                a.w_norm = (const float*) wn[half]->data; a.w_down = (const uint16_t*) wd[half]->data;
                a.w_up = (const uint16_t*) wu[half]->data; a.w_inject = (const uint16_t*) wi[half]->data;
                if (wd[half]->hc_q8 != nullptr && wu[half]->hc_q8 != nullptr) {   // ARCHI_HC_Q8
                    a.q8_down = (const uint8_t*) wd[half]->hc_q8; a.q8_up = (const uint8_t*) wu[half]->hc_q8;
                    // the first half's mixed as q8_1 too, for the GDN / QSA projections (no quantize launch)
                    if (half == 0 && fused_gr_q8_fuse()) a.q8_mixed = xq_ + (size_t) (t - tb) * (N / 32) * 36;
                }
                a.eps = EPS; a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC;
                a.inject_out = inj_out + t * HC; a.mixed = mixed_ + t * N;
            }
            fused_gr_read_multi(fa, n, xn_ + (size_t) tb * HC * N, cs, (prof_on_ && grp == 0) ? prof_ : nullptr,
                                (int) (l * kProfPer + (half == 0 ? 27 : 30)));
        };
        gr_read_group(0, pending, inj2_, inj_);
        // the read wrote mixed's q8_1 into xq_ itself (ARCHI_HC_Q8's 32-column up)
        const bool mixed_q8 = wd[0]->hc_q8 != nullptr && wu[0]->hc_q8 != nullptr && fused_gr_q8_fuse();
        stamp(l, 1, grp);
        float* xm = mixed_ + tb * N;
        try {
            if (!is_qsa_layer(g, l)) {
                // ======================= GDN =======================
                const WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                                *wout = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                                *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                                *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                                *wsa = need(v, "ssm_a", err);
                if (!wqkv || !wg || !wout || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
                if (!native_of(wqkv, v.name("attn_qkv.weight"), err) || !native_of(wg, v.name("attn_gate.weight"), err) ||
                    !native_of(wout, v.name("ssm_out.weight"), err))
                    return false;
                const int64_t gi = gdn_idx[(size_t) l];
                float* state = ss.gdn_state + (size_t) (gi - ss.gdn_ord0) * gdn_floats;
                float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                // Wave 5b: an extra Core pass (lp) computes its projections into the loop scratch and never touches the anchor rows the
                // commit reads (qkv_L_ / h_L_ / gate_L_ / beta_L_) nor, off the self-commit path, the state
                const bool lp = loop_on && loop_pass >= 1 && l >= L.kCoreBegin && l < L.kCoreEnd;
                float* qkv = lp ? L.qkv_loop : qkv_L_ + (size_t) gi * MT * C;
                float* hb = lp ? L.h_loop : h_L_ + (size_t) gi * MT * C;
                float* gate = lp ? L.gate_loop : gate_L_ + (size_t) gi * MT * HV;
                float* beta = lp ? L.beta_loop : beta_L_ + (size_t) gi * MT * HV;
                // the anchor state a pass reads: the live state, or the pre-token copy when pass 0 already advanced it in place
                auto lp_state = [&](SessionState& sx) -> const float* {
                    return snap_gdn ? (const float*) (L.pre_snap_gdn + (size_t) (gi - L.core_gdn0) * L.gdn_floats)
                                    : (const float*) (sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats);
                };
                auto lp_spans = [&](auto&& fn) {   // a slot's rows are contiguous; outside a batch the window is one span
                    for (int t = tb; t < te;) {
                        const int first = t;
                        if (batch_rec_) { while (t < te && brow_[t] == brow_[first]) ++t; } else t = te;
                        fn(first, t - first);
                    }
                };
                if (!mixed_q8) native_quantize_q8_1(xm, xq_, (int) N, n, cs);
                if (br) {   // a/b and z beside q/k/v and the conv: they read only this layer's input (xm, xq_)
                    if (!fork(0)) { err = std::string("verify branch: ") + gpu_last_error(); return false; }
                    gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                 (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                 (int) HV, n, df_side_[0]);
                    if (!fork(1)) { err = std::string("verify branch: ") + gpu_last_error(); return false; }
                    native_mmvq(wg->native_type, wg->native_data, xq_, z_ + (size_t) tb * ZV, (int) N, (int) ZV, n,
                                df_side_[1]);
                }
                // M9-1 D2 (ARCHI_M9_GDN_QKV_Z_PAIR=1, not with the side branch): the qkv and z projections over the same q8_1 activations in one
                // launch (every output the two calls' bits); false = nothing launched, the two calls run as before
                const bool z_paired = !br && m9_gdn_qkv_z_pair() &&
                                      native_mmvq_pair2(wqkv->native_type, wqkv->native_data, (int) C, wg->native_type, wg->native_data, (int) ZV,
                                                        xq_, qkv + (size_t) tb * C, z_ + (size_t) tb * ZV, (int) N, n, cs);
                if (!z_paired)
                native_mmvq(wqkv->native_type, wqkv->native_data, xq_, qkv + (size_t) tb * C, (int) N, (int) C, n, cs);
                stamp(l, 2, grp);
                if (lp) {   // the extra pass's conv: three history taps + the pass-0 rows before the token, this pass's own tap
                    lp_spans([&](int first, int cnt) {
                        const float* cx = lp_state(slot_ss(first)) + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                        lp_conv(cx, qkv_L_ + (size_t) gi * MT * C + (size_t) first * C, qkv + (size_t) first * C, (const float*) wc->data,
                                hb + (size_t) first * C, (int) C, (int) (2 * HK), EPS, cnt, cs);
                    });
                } else if (batch_rec_) {   // each slot's rows from its own conv history (--batch-mtp: a slot's rows are contiguous)
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        const float* cx = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats +
                                          (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                        gdn_conv_l2_multi(cx, qkv + (size_t) first * C, (const float*) wc->data, hb + (size_t) first * C,
                                          (int) C, (int) (2 * HK), EPS, t - first, cs, 0);
                    }
                } else
                // a one-token window keeps its token: it advances the conv history and the state itself (commit)
                gdn_conv_l2_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, cs, tb,
                                  self_commit);
                stamp(l, 3, grp);
                if (br) {   // gate, beta and z, before the recurrence reads them
                    if (!join(0) || !join(1)) { err = std::string("verify branch: ") + gpu_last_error(); return false; }
                } else {
                    gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                 (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                 (int) HV, n, cs);
                    stamp(l, 4, grp);
                    if (!z_paired)   // M9-1 D2: z came with qkv
                    native_mmvq(wg->native_type, wg->native_data, xq_, z_ + (size_t) tb * ZV, (int) N, (int) ZV, n, cs);
                    stamp(l, 5, grp);
                }
                // the output norm also writes ssm_out's q8_1 input (the same bytes, a launch fewer; upstream
                // 22abb92d, 0a22c467 for the batch's rows).  ARCHI_QFUSE=0: a quantize launch of its own.
                static const bool qfuse = [] {
                    const char* e = archi::env::get("ARCHI_QFUSE");
                    return e == nullptr || std::strtol(e, nullptr, 10) != 0;
                }();
                // the recurrence from the untouched state over tokens [0, te); outputs only for this group's
                if (lp) {   // the extra pass's recurrence over the anchor state (read only: the pass-0 rows advance a register copy)
                    lp_spans([&](int first, int cnt) {
                        lp_step(lp_state(slot_ss(first)), h_L_ + (size_t) gi * MT * C + (size_t) first * C, gate_L_ + (size_t) gi * MT * HV + (size_t) first * HV,
                                beta_L_ + (size_t) gi * MT * HV + (size_t) first * HV, hb + (size_t) first * C, gate + (size_t) first * HV,
                                beta + (size_t) first * HV, z_ + (size_t) first * ZV, (const float*) wnm->data, EPS, y_ + (size_t) first * ZV,
                                (int) HK, (int) HV, (int) C, cnt, qfuse ? (uint8_t*) (xq_ + (size_t) (first - tb) * (ZV / 32) * 36) : nullptr, cs);
                    });
                } else if (batch_rec_) {   // each slot's recurrence over its own rows, from its own state
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        float* stx = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats;
                        gdn_step_norm_multi(stx, hb + (size_t) first * C, (int) C, gate + (size_t) first * HV,
                                            beta + (size_t) first * HV, z_ + (size_t) first * ZV,
                                            (const float*) wnm->data, EPS, y_ + (size_t) first * ZV, (int) HK, (int) HV,
                                            t - first, nullptr, cs, 0,
                                            qfuse ? (void*) (xq_ + (size_t) (first - tb) * (ZV / 32) * 36) : nullptr);
                    }
                } else
                gdn_step_norm_multi(state, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS, y_, (int) HK,
                                    (int) HV, te, self_commit ? one_ : nullptr, cs, tb, qfuse ? (void*) xq_ : nullptr);
                stamp(l, 6, grp);
                if (!qfuse) native_quantize_q8_1(y_ + (size_t) tb * ZV, xq_, (int) ZV, n, cs);
                native_mmvq(wout->native_type, wout->native_data, xq_, bo_ + tb * N, (int) ZV, (int) N, n, cs);
            } else {
                // ======================= QSA =======================
                const int64_t qi = qsa_idx[(size_t) l];
                const QsaState& st = ss.qsa_states[qi];
                const WeightRef *wik = need(v, "indexer.k_proj.weight", err), *wq = need(v, "attn_q.weight", err),
                                *wk = need(v, "attn_k.weight", err), *wv = need(v, "attn_v.weight", err),
                                *wo = need(v, "attn_output.weight", err), *wiq = need(v, "indexer.q_proj.weight", err),
                                *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                                *wiqn = need(v, "indexer.q_norm.weight", err), *wikn = need(v, "indexer.k_norm.weight", err);
                if (!wik || !wq || !wk || !wv || !wo || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
                if (!native_of(wq, v.name("attn_q.weight"), err) || !native_of(wk, v.name("attn_k.weight"), err) ||
                    !native_of(wv, v.name("attn_v.weight"), err) || !native_of(wo, v.name("attn_output.weight"), err))
                    return false;
                auto norm_rope_on = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos,
                                        gpu_Stream on) {
                    if (native_qsa_enabled() && native_rope_enabled() && native_norm_rope_usable(cols, (int) s.n_rot)) {
                        native_qsa_rms_norm_rope(data, cols, (const float*) norm->data, data, rows, cols, (int) s.n_rot, EPS,
                                                 rope_scaling(), pos, on);
                        return;
                    }
                    if (native_qsa_enabled()) native_qsa_rms_norm_weighted(data, (const float*) norm->data, data, cols, rows, EPS, on);
                    else rms_norm_weighted(data, (const float*) norm->data, rows, cols, EPS, on);
                    if (native_rope_enabled()) native_rope_apply(data, data, rows, cols, (int) s.n_rot, rope_scaling(), pos, on);
                    else rope_neox_apply(data, data, rows, cols, (int) s.n_rot, st.cos_tab, st.sin_tab, pos, on);
                };
                auto norm_rope = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos) {
                    norm_rope_on(data, norm, rows, cols, pos, cs);
                };
                // Wave 5b: a Core QSA layer's extra pass (lp) works token by token against the pass-0 anchor cache; pass 0 saves what it needs
                const bool core_q = loop_on && qi >= L.core_qsa0 && qi < L.core_qsa0 + L.kMixers && l >= L.kCoreBegin && l < L.kCoreEnd;
                const int core_qi = (int) (qi - L.core_qsa0);
                const bool lp = core_q && loop_pass >= 1;
                float* idx_raw = lp ? L.idx_raw_loop : idx_raw_L_ + (size_t) qi * MT * ID;
                // the per-token GEMVs / norms / RoPEs / copies of this layer as one launch over the
                // window's rows each - row-wise identical arithmetic (ARCHI_DEC_BATCH=0: token by token)
                // a Q4_0 K/V takes the batched rows too: they rotate the query as the per-token path does (upstream
                // 2e4ddf6e's ARCHI_DF_QB_Q4; =0: Q4_0 token by token)
                static const bool qb_q4 = [] {
                    const char* e = archi::env::get("ARCHI_DF_QB_Q4");
                    return e == nullptr || std::strtol(e, nullptr, 10) != 0;
                }();
                const bool qb = dec_batch && n > 1 && native_qsa_enabled() && native_rope_enabled() && (!st.kv_q4 || qb_q4);
                if (!mixed_q8) native_quantize_q8_1(xm, xq_, (int) N, n, cs);
                // the query side on branches (upstream 2e4ddf6e): q with its split, norm, RoPE and rotation on side 0, the
                // indexer query on side 1, beside the K/V side; side 1 joins before the block scores, side 0 before
                // attention (xq_ and mixed_ are not rewritten before then)
                const bool qbr = br && qb;
                // q out of the q|gate rows, normed and rotated: one launch where the fused kernel applies, else the
                // split copy and norm_rope (the batched rows only: native QSA and native RoPE are on)
                auto q_split_norm_rope = [&](gpu_Stream on) -> bool {
                    if (native_norm_rope_usable((int) HD, (int) s.n_rot)) {
                        native_qsa_rms_norm_rope(qfull_ + tb * NH * 2 * HD, (int) (2 * HD), (const float*) wqn->data,
                                                 qcur_ + tb * NH * HD, (int) (n * NH), (int) HD, (int) s.n_rot, EPS,
                                                 rope_scaling(), pos_ + tb * NH, on);
                        return true;
                    }
                    if (!gpu_copy2d_async(qcur_ + tb * NH * HD, (size_t) HD * 4, qfull_ + tb * NH * 2 * HD,
                                                   (size_t) HD * 2 * 4, (size_t) HD * 4, (size_t) (n * NH), on)) {
                        err = std::string("verify: the q/gate split failed: ") + gpu_last_error();
                        return false;
                    }
                    norm_rope_on(qcur_ + tb * NH * HD, wqn, (int) (n * NH), (int) HD, pos_ + tb * NH, on);
                    return true;
                };
                if (qbr) {
                    if (!fork(0)) { err = std::string("verify branch: ") + gpu_last_error(); return false; }
                    native_mmvq(wq->native_type, wq->native_data, xq_, qfull_ + tb * NH * 2 * HD, (int) N,
                                (int) (NH * 2 * HD), n, df_side_[0]);
                    if (!q_split_norm_rope(df_side_[0])) return false;
                    if (st.kv_rot) fwht256_inplace_cuda(qcur_ + tb * NH * HD, (int64_t) n * NH, df_side_[0]);
                    if (!fork(1)) { err = std::string("verify branch: ") + gpu_last_error(); return false; }
                    bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID, IQ * ID,
                                              N, IQ * ID, n, df_side_[1]);
                    norm_rope_on(qidx_ + tb * IQ * ID, wiqn, (int) (n * IQ), (int) ID, pos_i + tb * IQ, df_side_[1]);
                }
                if (qb) bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wik->data, idx_raw + tb * ID, ID, N, ID, n, cs);
                else for (int t = tb; t < te; ++t)
                    bf16_gemv_fp32_mmvf(mixed_ + t * N, (const uint16_t*) wik->data, idx_raw + t * ID, (int) N, (int) ID, cs);
                stamp(l, 7, grp);
                // K and V in one launch where the pair's layout applies (each row's bits unchanged; the GDN layers' qkv
                // and gate are of different types in the packs, so they stay two launches)
                // Phase 14 D6 (ARCHI_M14_MMVQ_PAIR): a K/V pair of different types goes through pair2 (every output the two
                // calls' bits; false = nothing launched)
                const bool kv_paired = wk->native_type == wv->native_type
                    ? native_mmvq_pair(wk->native_type, wk->native_data, wv->native_data, xq_, kcur_ + tb * NKV * HD,
                                       vcur_ + tb * NKV * HD, (int) N, (int) (NKV * HD), n, cs)
                    : m14_mmvq_pair() &&
                      native_mmvq_pair2(wk->native_type, wk->native_data, (int) (NKV * HD), wv->native_type, wv->native_data,
                                        (int) (NKV * HD), xq_, kcur_ + tb * NKV * HD, vcur_ + tb * NKV * HD, (int) N, n, cs);
                if (!kv_paired) {
                    native_mmvq(wk->native_type, wk->native_data, xq_, kcur_ + tb * NKV * HD, (int) N, (int) (NKV * HD), n, cs);
                    native_mmvq(wv->native_type, wv->native_data, xq_, vcur_ + tb * NKV * HD, (int) N, (int) (NKV * HD), n, cs);
                }
                if (qb) norm_rope(kcur_ + tb * NKV * HD, wkn, (int) (n * NKV), (int) HD, pos_k + tb * NKV);
                else for (int t = tb; t < te; ++t) norm_rope(kcur_ + t * NKV * HD, wkn, (int) NKV, (int) HD, pos_ + t * NH);
                if (st.kv_rot) {   // K and V rotated before they are stored (kv_q4.hpp)
                    fwht256_inplace_cuda(kcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                    fwht256_inplace_cuda(vcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                } else if (st.kv_hybrid) {   // K8V4: only V is rotated
                    fwht256_inplace_cuda(vcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                }
                stamp(l, 8, grp);
                if (core_q && !lp) {   // pass 0: the anchor K / V rows of the window and each slot's pre-window indexer rows, before they are appended
                    copy_from_mapped(L.p1_snap_k + ((size_t) core_qi * MT + tb) * NKV * HD, kcur_ + tb * NKV * HD, (int64_t) n * NKV * HD, cs);
                    copy_from_mapped(L.p1_snap_v + ((size_t) core_qi * MT + tb) * NKV * HD, vcur_ + tb * NKV * HD, (int64_t) n * NKV * HD, cs);
                    int span = 0;
                    for (int t = tb; t < te; ++span) {
                        const int first = t;
                        if (batch_rec_) { while (t < te && brow_[t] == brow_[first]) ++t; } else t = te;
                        const QsaState& sw = slot_ss(first).qsa_states[qi];
                        const size_t wi = (size_t) core_qi * L.kSpans + (size_t) span;
                        lp_idx_snap(sw.idx_tail, sw.idx_block_pos, sw.idx_pooled, sw.idx_pooled_bf16, step_ + (size_t) first * kStepCount + kStepPos,
                                    L.kWinBlocks, (int) ID, (int) s.idx_block, (int) (sw.max_cells / s.idx_block + 1), L.idx_win_tail + wi * TS,
                                    L.idx_win_bpos + wi, L.idx_win_pooled + wi * L.kWinBlocks * ID, L.idx_win_pooled_bf16 + wi * L.kWinBlocks * ID, cs);
                    }
                }
                if (lp) {   // the extra pass never rewrites the anchor snapshots the commit restores from
                } else
                if (batch_rec_) {   // every slot's indexer tail before its first row, restored by its commit
                    for (int t = tb; t < te; ++t)
                        if (t == tb || brow_[t] != brow_[t - 1])
                            copy_from_mapped(tail_snap_b_ + ((size_t) brow_[t] * nQall + qi) * TS,
                                             slot_ss(t).qsa_states[qi].idx_tail, TS, cs);
                } else
                if (grp == 0) copy_from_mapped(tail_snap_ + (size_t) qi * TS, st.idx_tail, TS, cs);
                // the window's cells in one launch per pool (a batch's rows each have their own K/V: one per row)
                if (!lp) {   // an extra pass appends nothing here: its cells go in token by token below
                const bool kv_steps = dec_batch && !no_batch_kv() && !batch_rec_;
                if (kv_steps) {
                    const int32_t* step_b = step_ + (ptrdiff_t) tb * kStepCount;
                    const float* kc_b = kcur_ + tb * NKV * HD;
                    const float* vc_b = vcur_ + tb * NKV * HD;
                    if (st.kv_hybrid) {   // K8V4: the used pool for both halves (layer.cpp)
                        const KvHostPools hk = kv_hybrid_k_half(st.host), hv = kv_hybrid_v_half(st.host);
                        const bool mirror = st.host.present();   // streamed: the host copy too
                        kv_append_q8_steps(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_b,
                                           (int) kStepCount, kc_b, kc_b, (int) (NKV * HD), n, s, cs,
                                           mirror ? &hk : nullptr);
                        kv_append_q4_steps(st.v_q4, st.v_q4, st.page_table, step_b, (int) kStepCount, n, vc_b, vc_b,
                                           s, cs, mirror ? &hv : nullptr);
                    } else if (st.kv_q4)
                        kv_append_q4_steps(st.k_q4, st.v_q4, st.page_table, step_b, (int) kStepCount, n, kc_b, vc_b, s,
                                           cs, &st.host);
                    else if (st.kv_int8)
                        kv_append_q8_steps(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_b,
                                           (int) kStepCount, kc_b, vc_b, (int) (NKV * HD), n, s, cs, &st.host);
                    else
                        for (int t = tb; t < te; ++t)
                            kv_append_step(st.k_pool, st.v_pool, st.page_table, step_ + (ptrdiff_t) t * kStepCount,
                                           kcur_ + t * NKV * HD, vcur_ + t * NKV * HD, s, cs, &st.host);
                } else
                for (int t = tb; t < te; ++t) {
                    const QsaState& st = slot_ss(t).qsa_states[qi];   // the row's own K/V (ss's outside a batch)
                    const int32_t* step_t = step_ + t * kStepCount;
                    if (st.kv_hybrid) {   // K8V4: the used pool for both halves (layer.cpp)
                        const KvHostPools hk = kv_hybrid_k_half(st.host), hv = kv_hybrid_v_half(st.host);
                        const bool mirror = st.host.present();   // streamed: the host copy too
                        kv_append_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_t,
                                          kcur_ + t * NKV * HD, kcur_ + t * NKV * HD, s, cs, mirror ? &hk : nullptr);
                        kv_append_q4_step(st.v_q4, st.v_q4, st.page_table, step_t, vcur_ + t * NKV * HD,
                                          vcur_ + t * NKV * HD, s, cs, mirror ? &hv : nullptr);
                    } else if (st.kv_q4)
                        kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, step_t, kcur_ + t * NKV * HD,
                                          vcur_ + t * NKV * HD, s, cs, &st.host);
                    else if (st.kv_int8)
                        kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_t,
                                          kcur_ + t * NKV * HD, vcur_ + t * NKV * HD, s, cs, &st.host);
                    else
                        kv_append_step(st.k_pool, st.v_pool, st.page_table, step_t, kcur_ + t * NKV * HD,
                                       vcur_ + t * NKV * HD, s, cs, &st.host);
                }
                if (kv_steps) {
                    const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos, st.idx_pooled_bf16};
                    native_qsa_indexer_append_steps(idx_raw + tb * ID, step_ + (ptrdiff_t) tb * kStepCount + kStepPos,
                                                    (int) kStepCount, n, 0, (const float*) wikn->data, EPS, ib, s,
                                                    st.max_cells, rope_scaling(), cs);
                } else
                for (int t = tb; t < te; ++t) {
                    const QsaState& sx = slot_ss(t).qsa_states[qi];
                    const QsaIndexerBuffers ib{sx.idx_tail, sx.idx_dead, sx.idx_pooled, sx.idx_block_pos, sx.idx_pooled_bf16};
                    native_qsa_indexer_append(idx_raw + t * ID, step_ + t * kStepCount + kStepPos, 0,
                                              (const float*) wikn->data, EPS, ib, s, sx.max_cells,
                                              rope_scaling(), cs);
                }
                }
                stamp(l, 9, grp);
                if (!qbr)
                native_mmvq(wq->native_type, wq->native_data, xq_, qfull_ + tb * NH * 2 * HD, (int) N, (int) (NH * 2 * HD),
                            n, cs);
                if (qbr) {
                    // the query side runs on the branches
                } else if (qb) {
                    if (!q_split_norm_rope(cs)) return false;
                    if (st.kv_rot) fwht256_inplace_cuda(qcur_ + tb * NH * HD, (int64_t) n * NH, cs);   // <Hq, Hk> = <q, k>
                    bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID, IQ * ID,
                                              N, IQ * ID, n, cs);
                    norm_rope(qidx_ + tb * IQ * ID, wiqn, (int) (n * IQ), (int) ID, pos_i + tb * IQ);
                } else {
                for (int t = tb; t < te; ++t) {
                    float* qc = qcur_ + t * NH * HD;
                    if (!gpu_copy2d_async(qc, (size_t) HD * 4, qfull_ + t * NH * 2 * HD, (size_t) HD * 2 * 4, (size_t) HD * 4, (size_t) NH, cs)) {
                        err = std::string("verify: the q/gate split failed: ") + gpu_last_error();
                        return false;
                    }
                    norm_rope(qc, wqn, (int) NH, (int) HD, pos_ + t * NH);
                    if (st.kv_rot) fwht256_inplace_cuda(qc, NH, cs);   // <Hq, Hk> = <q, k>
                }
                for (int t = tb; t < te; ++t) {
                    float* qx = qidx_ + t * IQ * ID;
                    bf16_gemv_fp32_mmvf(mixed_ + t * N, (const uint16_t*) wiq->data, qx, (int) N, (int) (IQ * ID), cs);
                    norm_rope(qx, wiqn, (int) IQ, (int) ID, pos_ + t * NH);
                }
                }
                stamp(l, 10, grp);
                if (lp) {
                    // ---- extra pass, token t at a time (Spec 4.3): every position before t holds the anchor, position t this pass's cell, so the
                    // attention is the sequential decode's.  The indexer starts from the pre-window state and re-advances with the anchor rows.
                    if (qbr && (!join(1) || !join(0))) { err = std::string("verify branch: ") + gpu_last_error(); return false; }
                    auto kv_put = [&](const QsaState& sq, const int32_t* step_t, const float* kp, const float* vp) {
                        if (sq.kv_hybrid) {   // K8V4: the used pool for both halves (layer.cpp)
                            const KvHostPools hk = kv_hybrid_k_half(sq.host), hv = kv_hybrid_v_half(sq.host);
                            const bool mirror = sq.host.present();
                            kv_append_q8_step(sq.k_q, sq.k_q, sq.k_scale, sq.k_scale, sq.page_table, step_t, kp, kp, s, cs, mirror ? &hk : nullptr);
                            kv_append_q4_step(sq.v_q4, sq.v_q4, sq.page_table, step_t, vp, vp, s, cs, mirror ? &hv : nullptr);
                        } else if (sq.kv_q4)
                            kv_append_q4_step(sq.k_q4, sq.v_q4, sq.page_table, step_t, kp, vp, s, cs, &sq.host);
                        else if (sq.kv_int8)
                            kv_append_q8_step(sq.k_q, sq.v_q, sq.k_scale, sq.v_scale, sq.page_table, step_t, kp, vp, s, cs, &sq.host);
                        else
                            kv_append_step(sq.k_pool, sq.v_pool, sq.page_table, step_t, kp, vp, s, cs, &sq.host);
                    };
                    int span = 0;
                    for (int t = tb; t < te; ++span) {
                        const int first = t;
                        if (batch_rec_) { while (t < te && brow_[t] == brow_[first]) ++t; } else t = te;
                        const QsaState& sx = slot_ss(first).qsa_states[qi];
                        const int rows_max = (int) (sx.max_cells / s.idx_block + 1);
                        const size_t wi = (size_t) core_qi * L.kSpans + (size_t) span;
                        lp_idx_restore(sx.idx_tail, sx.idx_block_pos, sx.idx_pooled, sx.idx_pooled_bf16, step_ + (size_t) first * kStepCount + kStepPos,
                                       L.kWinBlocks, (int) ID, (int) s.idx_block, rows_max, L.idx_win_tail + wi * TS, L.idx_win_bpos + wi,
                                       L.idx_win_pooled + wi * L.kWinBlocks * ID, L.idx_win_pooled_bf16 + wi * L.kWinBlocks * ID, cs);
                        const QsaIndexerBuffers ib{sx.idx_tail, sx.idx_dead, sx.idx_pooled, sx.idx_block_pos, sx.idx_pooled_bf16};
                        for (int tk = first; tk < t; ++tk) {
                            const int32_t* step_t = step_ + (size_t) tk * kStepCount;
                            lp_idx_snap(sx.idx_tail, sx.idx_block_pos, sx.idx_pooled, sx.idx_pooled_bf16, step_t + kStepPos, L.kTokBlocks, (int) ID,
                                        (int) s.idx_block, rows_max, L.idx_tok_tail, L.idx_tok_bpos, L.idx_tok_pooled, L.idx_tok_pooled_bf16, cs);
                            kv_put(sx, step_t, kcur_ + (size_t) tk * NKV * HD, vcur_ + (size_t) tk * NKV * HD);
                            native_qsa_indexer_append(L.idx_raw_loop + (size_t) tk * ID, step_t + kStepPos, 0, (const float*) wikn->data, EPS, ib, s,
                                                      sx.max_cells, rope_scaling(), cs);
                            qsa_block_scores(sx.idx_pooled, sx.idx_dead, qidx_ + (size_t) tk * IQ * ID, step_t, 1, max_blocks_, s,
                                             scores_ + (size_t) tk * max_blocks_, cs, -1, sx.idx_pooled_bf16);
                            qsa_block_topk(scores_ + (size_t) tk * max_blocks_, step_t, 1, max_blocks_, cap_, s, sel_ + (size_t) tk * cap_, cs);
                            qsa_kv_resolve(sx, *g_, sel_ + (size_t) tk * cap_, step_t, 1, cap_, cs);
                            const QsaAttnPools px = qsa_attn_pools(sx);
                            qsa_decode_attn_batch(qcur_ + (size_t) tk * NH * HD, px, sel_ + (size_t) tk * cap_, step_t, cap_, s,
                                                  attn_scratch_ + (size_t) tk * attn_scratch_floats_, attn_ + tk * NH * HD, 1, cs);
                            lp_idx_restore(sx.idx_tail, sx.idx_block_pos, sx.idx_pooled, sx.idx_pooled_bf16, step_t + kStepPos, L.kTokBlocks, (int) ID,
                                           (int) s.idx_block, rows_max, L.idx_tok_tail, L.idx_tok_bpos, L.idx_tok_pooled, L.idx_tok_pooled_bf16, cs);
                            kv_put(sx, step_t, L.p1_snap_k + ((size_t) core_qi * MT + tk) * NKV * HD, L.p1_snap_v + ((size_t) core_qi * MT + tk) * NKV * HD);
                            native_qsa_indexer_append(idx_raw_L_ + ((size_t) qi * MT + tk) * ID, step_t + kStepPos, 0, (const float*) wikn->data, EPS, ib, s,
                                                      sx.max_cells, rope_scaling(), cs);
                        }
                    }
                } else if (batch_rec_) {   // each row selects and attends over its own slot's K/V
                    for (int t = tb; t < te; ++t) {
                        const QsaState& sx = slot_ss(t).qsa_states[qi];
                        const int32_t* step_t = step_ + (size_t) t * kStepCount;
                        qsa_block_scores(sx.idx_pooled, sx.idx_dead, qidx_ + (size_t) t * IQ * ID, step_t, 1,
                                         max_blocks_, s, scores_ + (size_t) t * max_blocks_, cs, -1, sx.idx_pooled_bf16);
                        qsa_block_topk(scores_ + (size_t) t * max_blocks_, step_t, 1, max_blocks_, cap_, s,
                                       sel_ + (size_t) t * cap_, cs);
                        qsa_kv_resolve(sx, *g_, sel_ + (size_t) t * cap_, step_t, 1, cap_, cs);
                        const QsaAttnPools px = qsa_attn_pools(sx);
                        qsa_decode_attn_batch(qcur_ + (size_t) t * NH * HD, px, sel_ + (size_t) t * cap_, step_t,
                                              cap_, s, attn_scratch_ + (size_t) t * attn_scratch_floats_,
                                              attn_ + t * NH * HD, 1, cs);
                    }
                } else {
                if (qbr && !join(1)) { err = std::string("verify branch: ") + gpu_last_error(); return false; }
                // the window's rows read each block's key once (upstream 5b6c9398's ARCHI_QSA_ROWS; the same bits).
                // ARCHI_QSA_ROWS=0: a sub-group per row and block, as before
                static const bool qsa_rows = [] {
                    const char* v = archi::env::get("ARCHI_QSA_ROWS");
                    return v == nullptr || std::strtol(v, nullptr, 10) != 0;
                }();
                const float* q_win = qidx_ + (ptrdiff_t) tb * IQ * ID;
                const int32_t* st_win = step_ + (ptrdiff_t) tb * kStepCount;
                float* sc_win = scores_ + (size_t) tb * max_blocks_;
                if (qsa_rows && n > 1)
                    qsa_block_scores_rows(st.idx_pooled, st.idx_dead, q_win, st_win, n, max_blocks_, s, sc_win, cs,
                                          st.idx_pooled_bf16);
                else
                    qsa_block_scores(st.idx_pooled, st.idx_dead, q_win, st_win, n, max_blocks_, s, sc_win, cs, -1, st.idx_pooled_bf16);
                qsa_block_topk(scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n, max_blocks_, cap_, s,
                               sel_ + (size_t) tb * cap_, cs);
                stamp(l, 11, grp);
                // KV streaming: the n selections' blocks resident (device-side, inside the graph)
                qsa_kv_resolve(st, *g_, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount, n, cap_, cs);
                stamp(l, 12, grp);
                const QsaAttnPools pools = qsa_attn_pools(st);
                if (qbr && !join(0)) { err = std::string("verify branch: ") + gpu_last_error(); return false; }
                qsa_decode_attn_batch(qcur_ + tb * NH * HD, pools, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount, cap_,
                                      s, attn_scratch_ + (size_t) tb * attn_scratch_floats_, attn_ + tb * NH * HD, n, cs);
                }
                stamp(l, 13, grp);
                if (st.kv_rot || st.kv_hybrid) fwht256_inplace_cuda(attn_ + tb * NH * HD, (int64_t) n * NH, cs);   // back: H^-1 = H
                if (qb) native_qsa_gate_apply(attn_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, attn32_ + tb * NH * HD,
                                              (int) (n * NH), (int) HD, cs);
                else
                for (int t = tb; t < te; ++t) {
                    if (native_qsa_enabled())
                        native_qsa_gate_apply(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, attn32_ + t * NH * HD,
                                              (int) NH, (int) HD, cs);
                    else
                        qsa_gate_apply_f32(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, s, attn32_ + t * NH * HD, cs);
                }
                stamp(l, 14, grp);
                native_quantize_q8_1(attn32_ + tb * NH * HD, xq_, (int) (NH * HD), n, cs);
                native_mmvq(wo->native_type, wo->native_data, xq_, bo_ + tb * N, (int) (NH * HD), (int) N, n, cs);
            }
            cvec_q4_apply_branch_if_needed(
                cvec().covers(l), cvec().apply_target, loop_on, loop_pass, l, L.kCoreBegin, L.kCoreEnd,
                batch_rec_, batch_cvec_scales, tb, bo_ + tb * N, n, N, cs, cvec_apply_branch);
        } catch (const std::exception& e) {
            err = "verify layer " + std::to_string(l) + ": " + e.what();
            return false;
        }
        stamp(l, 16, grp);
        gr_read_group(1, true, inj_, inj2_);
        stamp(l, 32, grp);   // hc-read1's down+up done, before the router (profile split of "hc-read1+router")
        // the window's rows routed in 2 launches (one router GEMV reading the weight once, one
        // top-10) instead of 2 per token; every row's arithmetic is the single-token call's (ARCHI_DEC_BATCH=0: old)
        const WeightRef* w_router = v.get("ffn_gate_inp.weight");
        // ARCHI_LFUSE_GATE=0: the shared expert's scalar gate in a launch of its own, and its sigmoid scale too
        static const bool lfuse_gate = [] {
            const char* e = archi::env::get("ARCHI_LFUSE_GATE");
            return e == nullptr || std::strtol(e, nullptr, 10) != 0;
        }();
        bool g_ready = false;   // the shared expert's raw gates came with the router's launch
        bool qdedup = false;    // the experts' q8_1 image of the input was made before the shared expert
        // ARCHI_ROUTE_PRIOR=lambda (upstream 2de9ae06, opt-in, changes the output): the top-10 picked again with a
        // logit bonus for the resident experts; the weights stay the router's (router.cpp)
        static const float route_prior = [] { const char* v = archi::env::get("ARCHI_ROUTE_PRIOR"); return v ? (float) std::strtod(v, nullptr) : 0.0f; }();
        // the top-10 and the doorbell in one launch where nothing changes the routing between them (48 nodes fewer a
        // window; the plan's kernel runs after the doorbell, which the host does not read).  ARCHI_ROUTER_PUBLISH=0: apart
        static const bool router_publish = [] { const char* v = archi::env::get("ARCHI_ROUTER_PUBLISH"); return v == nullptr || *v != '0'; }();
        // ARCHI_ROUTE_FUSE=1: with ROUTE_PRIOR the first top-10, route_prior_top10 and the doorbell as one launch (default off)
        static const int route_fuse_v = [] { const char* v = archi::env::get("ARCHI_ROUTE_FUSE"); return v != nullptr ? (int) std::strtol(v, nullptr, 10) : 0; }();
        static const bool route_fuse = route_fuse_v != 0;   // 2: one work-group a token (v2), else v1's single work-group
        bool published = false, route_fused = false;
        if (dec_batch && n > 1 && w_router != nullptr && native_router_enabled() && NE == 256 && K == 8) {
            try {
                // the shared expert's scalar gate as one more work-group of the router's launch (upstream b08cf3e1)
                const WeightRef* w_sg = v.get("ffn_gate_inp_shexp.weight");
                if (lfuse_gate && w_sg != nullptr && w_sg->kind == WeightKind::Bf16InF32 && shared_expert_native_bf16())
                    g_ready = bf16_gemv_fp32_mmvf_multi_aux(mixed_ + tb * N, N, (const uint16_t*) w_router->data,
                                                            logits_ + tb * NE, NE, N, NE, n, (const uint16_t*) w_sg->data,
                                                            sh_g_ + tb, 1, cs);
                if (!g_ready)
                    bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) w_router->data, logits_ + tb * NE, NE,
                                              N, NE, n, cs);
                stamp(l, 33, grp);   // router GEMV done (profile split of "router+top10")
                if (route_fuse && route_prior > 0.0f && hits_.d_res != nullptr && !recording_res_ && !device_plan_ &&
                    route_resident_cfg().margin <= 0.0f) {
                    if (route_fuse_v == 2 && rfuse_ctr_ != nullptr)
                        native_router_top10_prior_publish2(logits_ + tb * NE, hits_.d_res + l * g.n_expert, route_prior,
                                                           ids_ + tb * K, w_ + tb * K, n, xm, (int64_t) n * N, m_x_ + tb * N,
                                                           m_ids_ + tb * K, m_w_ + tb * K, m_seq_, rfuse_ctr_, cs);
                    else
                        native_router_top10_prior_publish(logits_ + tb * NE, hits_.d_res + l * g.n_expert, route_prior,
                                                          ids_ + tb * K, w_ + tb * K, n, xm, (int64_t) n * N, m_x_ + tb * N,
                                                          m_ids_ + tb * K, m_w_ + tb * K, m_seq_, cs);
                    published = true;
                    route_fused = true;
                } else if (router_publish && !recording_res_ && route_prior <= 0.0f && route_resident_cfg().margin <= 0.0f) {
                    native_router_top10_publish(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, xm, (int64_t) n * N,
                                                m_x_ + tb * N, m_ids_ + tb * K, m_w_ + tb * K, m_seq_, cs);
                    published = true;
                } else {
                    // ARCHI_ROUTE_TOP10_SKIP (M2-1: default 1; "0" = off): this first top-10 is overwritten in full by route_prior_top10 just
                    // below (same guard: !route_fused && route_prior > 0 && NE == 256 && K == 8 && d_res), so it is not run
                    static const bool top10_skip = [] { const char* v = archi::env::get("ARCHI_ROUTE_TOP10_SKIP"); return v == nullptr || v[0] == 0 || v[0] != '0'; }();
                    if (!(top10_skip && route_prior > 0.0f && hits_.d_res != nullptr))
                        native_router_top10_multi(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, cs);
                }
                stamp(l, 34, grp);   // top-10 (+ doorbell publish) done
            } catch (const std::exception& e) { err = "verify router: " + std::string(e.what()); return false; }
        } else
        for (int t = tb; t < te; ++t) {
            MoEBuffers mb = ss.moe;
            mb.logits = logits_ + t * NE; mb.ids = ids_ + t * K; mb.weights = w_ + t * K;
            if (!moe_route(wt, g, l, K, mb, mixed_ + t * N, cs, err, nullptr)) return false;
        }
        if (!route_fused && route_prior > 0.0f && NE == 256 && K == 8 && hits_.d_res != nullptr) {
            try {
                route_prior_top10(logits_ + tb * NE, hits_.d_res + l * g.n_expert, route_prior, ids_ + tb * K, w_ + tb * K, n, cs);
            } catch (const std::exception& e) { err = "verify route-prior: " + std::string(e.what()); return false; }
        }
        if (route_resident_cfg().margin > 0.0f && NE == 256 && K == 8 && hits_.d_res != nullptr) {
            // ARCHI_ROUTE_RESIDENT: after the router, before the plan/doorbell read ids_/w_ (opt-in, changes the output)
            try {
                native_route_resident(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, hits_.d_res + l * g.n_expert, n,
                                      route_resident_cfg().margin, route_resident_cfg().lo, route_resident_cfg().hi,
                                      rr_stats_ != nullptr ? rr_stats_ + (n <= 8 ? 4 : 0) : nullptr, cs);
            } catch (const std::exception& e) { err = "verify route-resident: " + std::string(e.what()); return false; }
        }
        if (device_plan_ || recording_res_)   // E-6: every routed expert resident: this group's plan without the host
            resident_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                          hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                          plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, skip_ + grp,
                          (uint32_t) (grp + 1 + G * (int) n_done[grp]), cs);
        if (!recording_res_ && !published)   // the resident graph asks the host nothing
            doorbell_publish(xm, ids_ + tb * K, w_ + tb * K, (int64_t) n * N, (int64_t) n * K, m_x_ + tb * N,
                             m_ids_ + tb * K, m_w_ + tb * K, m_seq_, cs);
        if (route_rec_ && !batch_rec_)   // add_routing's ids: every layer's, also where the host is not asked
            copy_i32_from_mapped(m_route_ + ((size_t) l * (size_t) MT + (size_t) tb) * (size_t) K, ids_ + tb * K,
                                 (int64_t) n * K, cs);
        stamp(l, 17, grp);
        {
            const WeightRef *wgi = need(v, "ffn_gate_inp_shexp.weight", err), *wsg = need(v, "ffn_gate_shexp.weight", err),
                            *wsu = need(v, "ffn_up_shexp.weight", err), *wsd = need(v, "ffn_down_shexp.weight", err);
            if (!wgi || !wsg || !wsu || !wsd) return false;
            if (!native_of(wsg, v.name("ffn_gate_shexp.weight"), err) || !native_of(wsu, v.name("ffn_up_shexp.weight"), err) ||
                !native_of(wsd, v.name("ffn_down_shexp.weight"), err))
                return false;
            NativeSharedWeights nsw;
            nsw.gate_type = wsg->native_type; nsw.gate_data = wsg->native_data;
            nsw.up_type = wsu->native_type; nsw.up_data = wsu->native_data;
            nsw.down_type = wsd->native_type; nsw.down_data = wsd->native_data;
            nsw.q8_1 = xq_;
            // the experts' q8_1 image of the input first: the shared expert's gate and up read it instead of quantizing
            // the same rows again (the same bytes), and the BF16 copy only for a gate that reads it (upstream
            // be7889ed).  ARCHI_VERIFY_QDEDUP=0: as before.
            static const bool qdedup_on = [] {
                const char* e = archi::env::get("ARCHI_VERIFY_QDEDUP");
                return e == nullptr || std::strtol(e, nullptr, 10) != 0;
            }();
            qdedup = qdedup_on && kcpu_expert_layout().native;
            if (qdedup) quantize_q8_1_rows(xm, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
            if (!(qdedup && shared_expert_native_bf16())) {
                if (dec_batch) f32_to_bf16_bulk(mixed_ + tb * N, sh_bf16_ + tb * N, (int64_t) n * N, cs);   // contiguous rows
                else for (int t = tb; t < te; ++t) f32_to_bf16_bulk(mixed_ + t * N, sh_bf16_ + t * N, N, cs);
            }
            try {
                // the window's combine scales the shared rows itself (upstream b08cf3e1; the same bits, a launch fewer)
                gate_later_[grp] = shared_expert_multi(n, xm, sh_bf16_ + tb * N, nsw, (const uint16_t*) wgi->data,
                                                       sh_gate_ + (size_t) tb * g.n_ff, sh_up_ + (size_t) tb * g.n_ff,
                                                       sh_g_ + tb, shared_ + tb * N, N, g.n_ff, cs,
                                                       lfuse_gate && dec_batch && n > 1 && native_moe_combine_enabled(),
                                                       g_ready, qdedup ? (const void*) (nat_xq_ + (size_t) tb * (N / 32) * 36)
                                                                       : nullptr);
            } catch (const std::exception& e) {
                err = std::string("verify shared expert: ") + e.what();
                return false;
            }
        }
        if (kcpu_expert_layout().native) {
            // APR: Hadamard-folded gate/up take H (s * x); xm itself stays as it is (the shared expert above and the
            // doorbell copy for the CPU pool, which rotates its own in native_quant_act).  The q8_1 image qdedup wrote
            // for the shared expert is of the unrotated input, so a folded layer rewrites it from the rotated rows
            // (the same stream, after the shared expert has read it).
            const auto& f = kcpu_expert_layout().fmt[(size_t) l];
            if (f.had_gu) {
                hadamard_rows(xm, nat_xr_ + (size_t) tb * N, n, N, f.had_block, had_sx_, cs);
                quantize_q8_1_rows(nat_xr_ + (size_t) tb * N, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
            } else if (!qdedup) {
                quantize_q8_1_rows(xm, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
            }
        } else
            quantize_q8_0_scaled(xm, hit_xq_ + (size_t) tb * (N / 32) * 34, hit_xs_ + (size_t) tb * (N / 32), (int64_t) n * N, cs);
        stamp(l, 18, grp);
        return true;
    };

    // ---------------------------------------------------------------- post(l, group): experts, combine
    auto post = [&](int64_t l, int grp) -> bool {
        const int tb = tb_[grp], te = te_[grp], n = te - tb;
        const uint32_t ring = (uint32_t) (grp + 1 + G * (int) n_done[grp]);   // = (l - lb_) * G + grp + 1 off the loop
        ++n_done[grp];
        const int64_t cap = (int64_t) n * K, capx = (int64_t) max_t_ * K;
        int32_t* pl = plan_ + (size_t) grp * (size_t) (plan_i32_ + 16);
        if (recording_res_) {
            // the plan resident_plan built in pre(l)
        } else if (segmented_) {     // the host launched this segment after the plan was published
            if (device_plan_)
                copy_i32_from_mapped_unless(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, skip_ + grp, ring,
                                            cs);
            else
                copy_i32_from_mapped(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs);
        } else if (device_plan_) {   // E-6: skipped when the device planned this group (all its experts resident)
            if (m6_wait_fuse_env() & 1) {   // M9-1 D3: the wait and the plan copy, both skipped on *skip == ring, in one launch
                wait_and_copy_i32_from_mapped_unless(m_flagA_, ring, skip_ + grp, pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs);
            } else {
                wait_flag_ge_or(m_flagA_, ring, skip_ + grp, cs);
                copy_i32_from_mapped_unless(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, skip_ + grp, ring, cs);
            }
        } else if (m6_wait_fuse_env() & 1) {   // M6-W1: the wait and the plan copy in one launch
            wait_and_copy_i32_from_mapped(m_flagA_, ring, pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs);
        } else {
            wait_flag_ge(m_flagA_, ring, cs);                  // the pool published this group's GPU plan
            copy_i32_from_mapped(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs);
        }
        stamp(l, 19, grp);
        const int32_t* p_counts = pl;
        const int32_t* p_start = pl + 4;
        const int32_t* p_dst = p_start + capx + 1;
        const int32_t* p_tok = p_dst + capx;
        const int64_t ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        const unsigned long long* p_ptr = (const unsigned long long*) (pl + ptr_off);
        const unsigned long long* p_ptr2 = p_ptr + capx;
        const int32_t* p_start2 = pl + ptr_off + 4 * capx;
        float* hit_out = hit_out_ + (size_t) tb * K * N;
        const auto& lay = kcpu_expert_layout();
        // plan v0.3 P6: the VRAM groups now; the PCIe groups once the copy engine has landed them in staging
        // grid_groups: the VRAM call a row per possible group, the PCIe call kPcieGroupRows (it rarely has any group,
        // and its rows stride over the ones it has)
        auto grouped = [&](const unsigned long long* gp, const int32_t* gs, const int32_t* gn, int64_t grid_groups) {
            if (lay.native) {
                // the layer's GGUF formats (i-quant gate/up, Q2_0 / IQ4_NL down)
                const auto& f = lay.fmt[(size_t) l];
                NativeExpertLayout L = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff, f.up_type);
                if (f.had_d) { L.had_block = f.had_block; L.d_signs = had_sh_; }   // APR: h is rotated in there
                native_expert_grouped(L, gp, gs, gn, p_dst, p_tok, cap, cap,
                                      nat_xq_ + (size_t) tb * (N / 32) * 36, hit_scratch_, hit_out, cs, grid_groups);
            } else {
                moe_grouped_s2(gp, gs, gn, p_dst, p_tok, cap, cap, hit_xq_ + (size_t) tb * (N / 32) * 34,
                               hit_xs_ + (size_t) tb * (N / 32), hit_scratch_, hit_out, cs);
            }
        };
        // the PCIe share: its flag, and in the kernel mode the copy into staging.  On a side branch beside the VRAM
        // hits (fetch_branch_: the fetch waits on the link, the hits on the GPU; the fetch kernel leaves the hits their
        // work-groups), else on cs after them.
        auto pcie_share = [&](gpu_Stream on) {
            if (segmented_) {}                                   // landed before the host launched this segment
            else if (device_plan_) wait_flag_ge_or(m_flagB_, ring, skip_ + grp, on);
            else wait_flag_ge(m_flagB_, ring, on);                 // the PCIe share is in staging (DMA) or mapped
            if (sink_.pcie_mode == 2) {                            // stage it with a copy kernel, then point at staging
                const int64_t per = G == 2 ? kStagingBlobs / 2 : kStagingBlobs;
                uint8_t* stage = staging_ + (size_t) (grp * per) * lay.max_blob;
                fetch_blobs(p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), (int) per, on);
                rebase_ptrs((unsigned long long*) p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), on);
            }
        };
        const bool skip_pcie = recording_nopcie_;   // M6-W1: pcie_num == 0, the PCIe share is empty
        const bool fb = fetch_branch_ && !recording_res_ && !skip_pcie;
        if (fb) {
            if (!gpu_stream_fork(cs, fetch_side_)) { err = std::string("verify fetch branch: ") + gpu_last_error(); return false; }
            pcie_share(fetch_side_);
        }
        grouped(p_ptr, p_start, p_counts, cap);
        stamp(l, 20, grp);
        // the combine's form (pure queries, hoisted above the CPU rows' copy for M9-1 D3: the same values as where they were)
        const bool multi_combine = dec_batch && n > 1 && native_moe_combine_enabled();
        const bool fold_hits = multi_combine && native_moe_fuse_hits();   // the hit rows added inside the combine
        // M9-1 D3 (ARCHI_M9_SKIP_HIT_PARTS=1): with the combine folding the hits and the wait+row copy as one launch, the hit rows' parts are
        // neither written (no zeros) by the copy nor read by the combine (it takes them from the hit table alone).
        // Wave 5a (Opt A-3): on the all-resident graph (recording_res_), every routed expert is a VRAM hit (zero CPU/PCIe rows),
        // so when fold_hits && m9_skip_hit_parts() is active we can skip the 40x per-layer parts_ zero-fill launch AND skip reading
        // parts_ inside combine_multi_hits (0-ULP equivalent, saves ~40 MB/window of wasted VRAM R/W bandwidth).
        const bool skip_res_parts = recording_res_ && fold_hits && m9_skip_hit_parts();
        const bool skip_hit_parts = skip_res_parts ||
                                    (m9_skip_hit_parts() && fold_hits && !recording_res_ && !device_plan_ && !segmented_ && dec_batch &&
                                     (m6_wait_fuse_env() & 2) != 0);
        if (recording_res_) {   // no PCIe share and no CPU share: the CPU's rows are zeros
            if (!skip_res_parts)
                copy_or_zero_from_mapped(parts_ + (size_t) tb * K * N, m_ymiss_ + (size_t) tb * K * N, (long long) n * K * N,
                                         skip_ + grp, ring, cs);
        } else {
            if (fb) {
                if (!gpu_stream_join(cs, fetch_side_)) { err = std::string("verify fetch branch: ") + gpu_last_error(); return false; }
            } else if (!skip_pcie) {
                pcie_share(cs);
            }
            if (!skip_pcie) {
                stamp(l, 21, grp);
                grouped(p_ptr2, p_start2, p_counts + 2, kPcieGroupRows);
                stamp(l, 22, grp);
            }
            if (device_plan_) {   // no CPU share when the device planned the group: its rows are zeros
                if (!segmented_) wait_flag_ge_or(m_flag_, ring, skip_ + grp, cs);
                copy_or_zero_from_mapped(parts_ + (size_t) tb * K * N, m_ymiss_ + (size_t) tb * K * N, (long long) n * K * N,
                                         skip_ + grp, ring, cs);
            } else {
                if (!segmented_ && dec_batch && (m6_wait_fuse_env() & 2) != 0) {   // M6-W1: wait for the CPU's share + row copy, one launch
                    wait_and_copy_rows_from_mapped(m_flag_, ring, parts_ + (size_t) tb * K * N, m_ymiss_ + (size_t) tb * K * N,
                                                   (int64_t) n * K, N, p_dst, p_counts + 1, cs, skip_hit_parts);
                } else {
                    if (!segmented_) wait_flag_ge(m_flag_, ring, cs);   // the CPU's share is in the mapped rows
                    stamp(l, 23, grp);
                    if (dec_batch)   // only the CPU rows cross PCIe (p_dst[0, counts[1]) = the GPU's own rows)
                        copy_rows_from_mapped(parts_ + (size_t) tb * K * N, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                              p_dst, p_counts + 1, cs);
                    else
                        copy_from_mapped(parts_ + (size_t) tb * K * N, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K * N, cs);
                }
            }
        }
        if (!fold_hits) moe_hit_add(parts_ + (size_t) tb * K * N, hit_out, p_dst, p_counts + 1, cap, N, cs);
        if (multi_combine) {   // one launch for the window's rows
            try {
                if (fold_hits)
                    native_moe_combine_multi_hits(parts_ + (size_t) tb * K * N, hit_out, p_dst, p_counts + 1, w_ + tb * K,
                                                  shared_ + tb * N, bo_ + tb * N, N, K, n, cs,
                                                  gate_later_[grp] ? sh_g_ + tb : nullptr, skip_hit_parts);
                else
                    native_moe_combine_multi(parts_ + (size_t) tb * K * N, w_ + tb * K, shared_ + tb * N, bo_ + tb * N, N,
                                             K, n, cs, gate_later_[grp] ? sh_g_ + tb : nullptr);
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
        } else
        for (int t = tb; t < te; ++t) {
            MoEBuffers mb = ss.moe;
            mb.weights = w_ + t * K; mb.shared = shared_ + t * N;
            if (!moe_combine_parts(g, l, K, mb, parts_ + (size_t) t * K * N, bo_ + t * N, cs, err)) return false;
        }
        stamp(l, 24, grp);
        // Post-v1.15.1 Stage 5B (NO-GO 8 guard + Fix 3 branch_writes + Wave 3c row_scales).
        const auto& cv = cvec();
        const bool cvec_this_pass = cvec_q4_pass_allowed(cv.covers(l), loop_on, loop_pass, l, L.kCoreBegin, L.kCoreEnd);
        const bool is_bw = (cv.apply_target == 1);
        const bool steer_be = cvec_this_pass && !is_bw;
        cvec_q4_apply_branch_if_needed(
            cv.covers(l), cv.apply_target, loop_on, loop_pass, l, L.kCoreBegin, L.kCoreEnd,
            batch_rec_, batch_cvec_scales, tb, bo_ + tb * N, n, N, cs, cvec_apply_branch);
        if (l == g.n_layers - 1) {
            if (dec_batch) gr_write_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, gs, Rt(tb), n, cs);
            else for (int t = tb; t < te; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
            if (steer_be) {
                if (batch_rec_ && batch_cvec_scales != nullptr) cvec_apply_rows(Rt(tb), l, n, HC * N, nullptr, 0, nullptr, 0, false, batch_cvec_scales + tb, cs);
                else cvec_apply(Rt(tb), l, n, HC * N, nullptr, 0, nullptr, 0, false, cs);
            }
        } else if (steer_be) {
            if (batch_rec_ && batch_cvec_scales != nullptr) cvec_apply_rows(Rt(tb), l, n, HC * N, bo_ + tb * N, N, inj2_ + tb * HC, HC, true, batch_cvec_scales + tb, cs);
            else cvec_apply(Rt(tb), l, n, HC * N, bo_ + tb * N, N, inj2_ + tb * HC, HC, true, cs);
        }
        return true;
    };

    // segmented: a graph ends where the host must answer a ring (before each group's experts)
    auto cut = [&]() -> bool {
        if (!segmented_ || recording_res_) return true;
        gpu_Graph* e = nullptr;
        if (!gpu_end_capture(cs, &e)) {
            err = std::string("verify: segment capture: ") + gpu_last_error();
            return false;
        }
        seg_out_->push_back(e);
        if (!gpu_begin_capture(cs)) { err = "verify: begin capture failed"; return false; }
        return true;
    };
    if (!loop_on) {
    for (int grp = 0; grp < G; ++grp)
        if (!pre(lb_, grp)) return false;
    for (int64_t l = lb_; l < le_; ++l)
        for (int grp = 0; grp < G; ++grp) {
            if (!cut() || !post(l, grp)) return false;
            if (l + 1 < le_ && !pre(l + 1, grp)) return false;
        }
    } else {
        // ================= Wave 5b: Prelude (1x) | Core (L12..27, `passes` x) | Coda (1x), Spec 2 / 4 =================
        const auto& LW = O::f_kn_loop_runtime_weights();
        const int64_t row_f = (int64_t) T * HC * N;   // the window's residual rows, T * 8192 floats
        const int core_b = L.kCoreBegin, core_e = L.kCoreEnd;
        // the deferred hyper-connection write of layer l_done, materialized into R_ (a control vector's post() already did it in place)
        auto flush_hc = [&](int64_t l_done) {
            if (cvec_q4_block_end_applied(cvec().covers(l_done), cvec().apply_target, loop_on, loop_pass, l_done, core_b, core_e)) return;
            if (dec_batch) gr_write_multi(Rt(0), bo_, inj2_, gs, Rt(0), T, cs);
            else for (int t = 0; t < T; ++t) gr_write(Rt(t), bo_ + (size_t) t * N, inj2_ + (size_t) t * HC, gs, Rt(t), cs);
        };
        auto run_span = [&](int64_t l0, int64_t l1, int pass, int pend) -> bool {
            loop_pass = pass;
            pend_ovr = pend;
            if (!pre(l0, 0)) return false;
            pend_ovr = -1;
            for (int64_t l = l0; l < l1; ++l) {
                if (!post(l, 0)) return false;
                if (l + 1 < l1 && !pre(l + 1, 0)) return false;
            }
            return true;
        };
        auto copy_rows = [&](float* dst, const float* src) { copy_from_mapped(dst, src, row_f, cs); };
        // extra Core pass p >= 1: the entry blends S_prelude with the previous pass's exit, the mixers fold it in again before L15 / 19 / 23 / 27.
        // loop_mixer_q4 may run in place (out == R_ == x): x is read only by the work-item that writes the same element, after the row reductions.
        auto core_extra_pass = [&](int p) -> bool {
            lp_entry(L.S_prelude, L.S_prev, LW, p - 1, R_, L.sc, T, cs);
            int s0 = core_b;
            for (int l = core_b; l < core_e; ++l) {
                const int ms = LW.find_mixer(l);
                if (ms < 0) continue;
                if (l > s0) {
                    if (!run_span(s0, l, p, 0)) return false;
                    flush_hc(l - 1);
                }
                lp_mixer(R_, L.S_prev, LW, ms, p - 1, R_, L.sc, T, cs);
                s0 = l;
            }
            if (!run_span(s0, core_e, p, 0)) return false;
            flush_hc(core_e - 1);
            return true;
        };
        const int seg = loop_seg;
        if (seg == L.kWhole || seg == L.kP0) {
            if (!run_span(0, core_b, 0, -1)) return false;
            flush_hc(core_b - 1);
            copy_rows(L.S_prelude, R_);
            if (snap_gdn)   // the 12 Core GDN states (and conv histories), one contiguous copy, before pass 0 advances them
                copy_from_mapped(L.pre_snap_gdn, ss.gdn_state + (size_t) (L.core_gdn0 - ss.gdn_ord0) * L.gdn_floats, (int64_t) L.n_core_gdn * (int64_t) L.gdn_floats, cs);
            if (!run_span(core_b, core_e, 0, 0)) return false;
            flush_hc(core_e - 1);
            copy_rows(L.S_0, R_);
            copy_rows(L.S_prev, R_);
            if (seg == L.kP0) {
                copy_rows(L.out_adapt, R_);
                if (L.cd_prev && L.cd_omega != 0.0f) copy_rows(L.S_penult, R_);
                lp_syndrome(L.S_0, L.syn1_dev, T, cs);
                copy_from_mapped(L.m_syn1, L.syn1_dev, (T + 3) & ~3, cs);
                return true;
            }
            for (int p = 1; p < L.passes; ++p) {
                if (!core_extra_pass(p)) return false;
                copy_rows(L.S_penult, L.S_prev);
                copy_rows(L.S_prev, R_);
            }
            if (L.cd_omega != 0.0f) lp_cd(R_, L.cd_prev ? L.S_penult : L.S_0, L.cd_omega, L.cd_rms_match, L.cd_per_stream, T, cs);
            if (!run_span(core_e, g.n_layers, 0, 0)) return false;
        } else if (seg == L.kP1 || seg == L.kP2) {
            const int p = seg == L.kP1 ? 1 : 2;
            if (!core_extra_pass(p)) return false;
            if (p == 1) {
                lp_syndrome(R_, L.syn2_dev, T, cs);
                // at the most two passes every row that did not exit at 1 takes this exit (tau2 = +inf); else the calibrated tau2
                const float tau2 = L.passes <= 2 ? std::numeric_limits<float>::infinity() : L.tau2;
                lp_select(L.out_adapt, R_, L.syn1_dev, L.syn2_dev, L.tau1, tau2, 1, T, cs);
                copy_rows(L.S_penult, L.S_prev);   // the exit before the pass-1 exit: S_0
                copy_rows(L.S_prev, R_);
                copy_from_mapped(L.m_syn2, L.syn2_dev, (T + 3) & ~3, cs);
            } else {
                lp_select(L.out_adapt, R_, L.syn1_dev, L.syn2_dev, L.tau1, L.tau2, 2, T, cs);
                if (L.cd_prev && L.cd_omega != 0.0f) lp_select(L.S_penult, L.S_prev, L.syn1_dev, L.syn2_dev, L.tau1, L.tau2, 2, T, cs);   // the rows of pass 2: their penultimate exit is pass 1's
                copy_rows(L.S_prev, R_);
            }
            return true;
        } else {   // the Coda sub-graphs
            if (seg == L.kCodaCommit) {
                copy_rows(R_, L.out_adapt);
                if (L.cd_omega != 0.0f) lp_cd(R_, L.cd_prev ? L.S_penult : L.S_0, L.cd_omega, L.cd_rms_match, L.cd_per_stream, T, cs);
            }
            if (!run_span(core_e, g.n_layers, 0, 0)) return false;   // coda fast: R_ still holds S_0 (nothing ran after pass 0)
        }
    }
    if (le_ < g.n_layers) {   // a layer split's earlier stage: hand the residual on, no head
        for (int t = 0; t < T; ++t) {
            float* hout = hand_out_ + (size_t) (hrow0 + t) * HB;
            copy_from_mapped(hout, Rt(t), HC * N, cs);
            copy_from_mapped(hout + HC * N, bo_ + (size_t) t * N, N, cs);
            copy_from_mapped(hout + HC * N + N, inj2_ + (size_t) t * HC, HC, cs);
        }
        return true;
    }

    if (!seg_head) return true;   // Wave 5b: an Auto Core sub-graph ends at the Core exit
    // ---- the head, T columns, and the argmax of each
    stamp(g.n_layers, 0, 0);
    {
        const WeightRef *hn = wt.find("output_hc_norm.weight"), *hd = wt.find("output_hc_down.weight"),
                        *hu = wt.find("output_hc_up.weight");
        if (!hn || !hd || !hu) { err = "verify: an output_hc_* weight is missing"; return false; }
        // ARCHI_HC_Q8=1: the final mixer's Q8_0 projections are read in this form only
        const bool mix_q8 = hd->hc_q8 != nullptr && hu->hc_q8 != nullptr;
        const bool mix_multi = (head_mix_multi_enabled() || mix_q8) && head_ != nullptr && head_->loaded() &&
                               fused_gr_supported(g.n_embd, g.hc, g.hc_lr);
        if (mix_multi) {
            // the final mixer, the window's tokens in one read (no pending write: the last layer's was done above)
            if (hn->kind != WeightKind::F32 || hd->kind != WeightKind::Bf16InF32 || hu->kind != WeightKind::Bf16InF32) {
                err = "verify: the output_hc_* weights have the wrong engine forms";
                return false;
            }
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = Rt(t); fa[t].R_out = Rt(t); fa[t].apply = false;
                fa[t].w_norm = (const float*) hn->data; fa[t].w_down = (const uint16_t*) hd->data;
                fa[t].w_up = (const uint16_t*) hu->data; fa[t].eps = EPS;
                if (mix_q8) { fa[t].q8_down = (const uint8_t*) hd->hc_q8; fa[t].q8_up = (const uint8_t*) hu->hc_q8; }
                fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC; fa[t].mixed = head_mixed_ + t * N;
            }
            try {
                fused_gr_read_multi(fa, T, xn_, cs);
            } catch (const std::exception& e) {
                err = std::string("verify head mixer: ") + e.what();
                return false;
            }
        }
        for (int t = 0; t < T && !mix_multi; ++t) {
            BlockBuffers bb = ss.block;
            bb.R = Rt(t);
            bb.mixed = head_mixed_ + t * N;
            if (head_ != nullptr && head_->loaded()) {
                if (!lm_head_mix(wt, g, bb, cs, err)) return false;
            } else if (!lm_head(wt, g, bb, head_logits_ + (size_t) t * n_vocab_, cs, err)) {
                return false;
            }
        }
        if (head_ != nullptr && head_->loaded()) {
            try {
                native_quantize_q8_1(head_mixed_, xq_, (int) N, T, cs);
                native_mmvq(head_->type(), head_->weights(), xq_, head_logits_, (int) N, (int) n_vocab_, T, cs);
            } catch (const std::exception& e) {
                err = std::string("verify head: ") + e.what();
                return false;
            }
        }
        // Greedy, the default, is recorded here as before (no extra launch or sync per window). A request that
        // samples or penalizes is sampled again host-side after the replay (run()) with its own parameters and a
        // fresh draw counter: a captured sampler would bake them in and replay the same draws forever.
        SamplerParams sp;
        sp.greedy = true;
        sp.temperature = 0.0f;
        // ArcHitecture M5-3: the pick and (below) the non-finite flags in one pass (own/, the same tokens and flags)
        if (nan_guard_on() && k_sample_greedy_nonfinite(head_logits_, T, (int) n_vocab_, m_out_, m_nf_, cs)) {
        } else {
            sample_tokens(head_logits_, T, (int) n_vocab_, nullptr, 0, sp, m_out_, cs);
            // #879: whether each row's logits are all finite, beside the pick (read after the window's own sync)
            if (nan_guard_on()) k_logits_nonfinite_rows(head_logits_, T, (int) n_vocab_, m_nf_, cs);
        }
    }
    stamp(g.n_layers, 1, 0);
    return true;
}

// ---- Verifier::capture_impl
template <class O, class Bind>
inline bool capture_impl(Bind& vwb, int T, std::string& err, bool nopcie) {
    VWD_USE_OPS(O);
    auto& cs_ = vwb.cs_;
    auto& exec_ = vwb.exec_;
    auto& exec_nopcie_ = vwb.exec_nopcie_;
    auto& graph_free0_ = vwb.graph_free0_;
    auto& recording_nopcie_ = vwb.recording_nopcie_;
    auto& seg_out_ = vwb.seg_out_;
    auto& segmented_ = vwb.segmented_;
    auto& segs_ = vwb.segs_;
    auto& record_window = vwb.record_window;
    using gpu_Graph = typename O::t_gpu_Graph;
    static constexpr auto gpu_abandon_capture = O::f_gpu_abandon_capture;
    static constexpr auto gpu_begin_capture = O::f_gpu_begin_capture;
    static constexpr auto gpu_end_capture = O::f_gpu_end_capture;
    static constexpr auto gpu_graph_destroy = O::f_gpu_graph_destroy;
    static constexpr auto gpu_graph_nodes = O::f_gpu_graph_nodes;
    static constexpr auto gpu_last_error = O::f_gpu_last_error;
    static constexpr auto gpu_mem_info = O::f_gpu_mem_info;
    static constexpr auto gpu_stream_sync = O::f_gpu_stream_sync;
    if (nopcie ? exec_nopcie_[T] != nullptr : (exec_[T] != nullptr || !segs_[T].empty())) return true;
    typename O::t_GraphScope wt_scope("verify", T, 0, O::f_ver_caps());   // P6-2: off = nothing
    size_t free0 = 0;
    {   // said before the capture: a process that exits inside it leaves this line as the trace (upstream 0f931943)
        size_t total_b = 0;
        if (gpu_mem_info(&free0, &total_b))
            std::fprintf(stderr, "architec verify: capturing the %d-token window (%zu MiB of VRAM free)\n", T, free0 >> 20);
    }
    if (!gpu_begin_capture(cs_)) {
        err = "verify: begin capture failed";
        return wt_scope.done(false);
    }
    std::string rerr;
    bool ok = false;
    seg_out_ = &segs_[T];
    recording_nopcie_ = nopcie;
    try {
        ok = record_window(T, cs_, rerr);
    } catch (const std::exception& e) {
        rerr = std::string("verify: window capture: ") + e.what();
    }
    recording_nopcie_ = false;
    seg_out_ = nullptr;
    if (!ok) {
        gpu_abandon_capture(cs_);
        for (auto* e : segs_[T]) gpu_graph_destroy(e);
        segs_[T].clear();
        err = rerr;
        O::f_wintrace_event("verify capture_failed idx=%d reason=record (%s); segments dropped", T, rerr.c_str());
        return wt_scope.done(false);
    }
    gpu_Graph* last = nullptr;
    if (!gpu_end_capture(cs_, &last)) {
        err = std::string("verify: end capture: ") + gpu_last_error();
        return wt_scope.done(false);
    }
    gpu_Graph*& slot = nopcie ? exec_nopcie_[T] : exec_[T];
    if (segmented_) segs_[T].push_back(last);
    else slot = last;
    if (archi::env::get("ARCHI_VERIFY_NODES") != nullptr)   // what the window graph holds (SYCL names no kernels)
        std::fprintf(stderr, "architec verify: the %d-token window graph has %zu nodes%s\n", T,
                     gpu_graph_nodes(segmented_ ? segs_[T].back() : slot), nopcie ? " (no PCIe path)" : "");
    const bool synced = gpu_stream_sync(cs_);
    std::fprintf(stderr, "architec verify: captured the %d-token window (sync %s)\n", T,
                 synced ? "ok" : gpu_last_error());
    graph_free0_ = free0;   // what the graph takes shows at its first run, measured once run() has the window's tokens
    return wt_scope.done(true);
}

// ---- Verifier::capture_res
template <class O, class Bind>
inline bool capture_res(Bind& vwb, int T, std::string& err) {
    VWD_USE_OPS(O);
    auto& cs_ = vwb.cs_;
    auto& exec_res_ = vwb.exec_res_;
    auto& recording_res_ = vwb.recording_res_;
    auto& record_window = vwb.record_window;
    static constexpr auto gpu_abandon_capture = O::f_gpu_abandon_capture;
    static constexpr auto gpu_begin_capture = O::f_gpu_begin_capture;
    static constexpr auto gpu_end_capture = O::f_gpu_end_capture;
    static constexpr auto gpu_last_error = O::f_gpu_last_error;
    static constexpr auto gpu_stream_sync = O::f_gpu_stream_sync;
    if (exec_res_[T] != nullptr) return true;
    typename O::t_GraphScope wt_scope("verify_res", T, 0, O::f_ver_caps());   // P6-2
    if (!gpu_begin_capture(cs_)) {
        err = "verify: begin capture failed";
        return wt_scope.done(false);
    }
    std::string rerr;
    bool ok = false;
    recording_res_ = true;
    try {
        ok = record_window(T, cs_, rerr);
    } catch (const std::exception& e) {
        rerr = std::string("verify: window capture: ") + e.what();
    }
    recording_res_ = false;
    if (!ok) {
        gpu_abandon_capture(cs_);
        err = rerr;
        return wt_scope.done(false);
    }
    if (!gpu_end_capture(cs_, &exec_res_[T])) {
        err = std::string("verify: end capture: ") + gpu_last_error();
        return wt_scope.done(false);
    }
    const bool synced = gpu_stream_sync(cs_);
    std::fprintf(stderr, "architec verify: captured the %d-token window with every expert resident (sync %s)\n", T,
                 synced ? "ok" : gpu_last_error());
    return wt_scope.done(true);
}

// ---- Wave 5b P4: the Adaptive Looped Core's Auto gear.  A window is four static sub-graphs (P0 = Prelude + Core pass 0 + syndrome, P1 / P2 =
// one extra Core pass each, then the Coda in a "fast" form that skips the extra passes or a "commit" form that takes out_adapt) separated only by
// the 4 * rows byte syndrome reads; T = 1 rows never run P1 / P2.  Each sub-graph is recorded by record_window with LoopState::rec_seg set.
template <class O, class Bind>
inline bool loop_capture_seg(Bind& vwb, int T, int seg, int variant, std::string& err) {
    VWD_USE_OPS(O);
    auto& cs_ = vwb.cs_;
    auto& recording_res_ = vwb.recording_res_;
    auto& recording_nopcie_ = vwb.recording_nopcie_;
    auto& record_window = vwb.record_window;
    auto& L = vwb.self->loop();
    static constexpr auto gpu_abandon_capture = O::f_gpu_abandon_capture;
    static constexpr auto gpu_begin_capture = O::f_gpu_begin_capture;
    static constexpr auto gpu_end_capture = O::f_gpu_end_capture;
    static constexpr auto gpu_last_error = O::f_gpu_last_error;
    static constexpr auto gpu_stream_sync = O::f_gpu_stream_sync;
    if (L.g[variant][seg][T] != nullptr) return true;
    if (!gpu_begin_capture(cs_)) { err = "verify loop: begin capture failed"; return false; }
    std::string rerr;
    bool ok = false;
    recording_res_ = variant == 1;
    recording_nopcie_ = variant == 2;
    L.rec_seg = seg;
    try { ok = record_window(T, cs_, rerr); } catch (const std::exception& e) { rerr = std::string("verify loop: capture: ") + e.what(); }
    L.rec_seg = 0;
    recording_res_ = false;
    recording_nopcie_ = false;
    if (!ok) { gpu_abandon_capture(cs_); err = rerr; return false; }
    if (!gpu_end_capture(cs_, &L.g[variant][seg][T])) { err = std::string("verify loop: end capture: ") + gpu_last_error(); return false; }
    const bool synced = gpu_stream_sync(cs_);
    std::fprintf(stderr, "architec verify loop: captured sub-graph %d of the %d-token window%s (sync %s)\n", seg, T,
                 variant == 1 ? " [all-resident]" : variant == 2 ? " [no PCIe]" : "", synced ? "ok" : gpu_last_error());
    return true;
}

/// The batch window's sub-graphs of one row layout, recorded once per layout (and again when the all-resident state changed).
template <class O, class Bind>
inline bool loop_ensure_batch_segs(Bind& vwb, const int* rows, int S, int hbase, bool want_res, std::string& err) {
    VWD_USE_OPS(O);
    auto& batch_rec_ = vwb.batch_rec_;
    auto& brow_ = vwb.brow_;
    auto& cs_ = vwb.cs_;
    auto& recording_res_ = vwb.recording_res_;
    auto& row_base_ = vwb.row_base_;
    auto& batch_key = vwb.batch_key;
    auto& record_window = vwb.record_window;
    auto& L = vwb.self->loop();
    static constexpr auto gpu_abandon_capture = O::f_gpu_abandon_capture;
    static constexpr auto gpu_begin_capture = O::f_gpu_begin_capture;
    static constexpr auto gpu_end_capture = O::f_gpu_end_capture;
    static constexpr auto gpu_graph_destroy = O::f_gpu_graph_destroy;
    static constexpr auto gpu_last_error = O::f_gpu_last_error;
    static constexpr auto gpu_stream_sync = O::f_gpu_stream_sync;
    const auto key = batch_key(rows, S, hbase);
    auto it = L.bm_res.find(key);
    if (it != L.bm_res.end() && it->second == want_res && L.bm[L.kP0].count(key) != 0 && L.bm[L.kP0][key] != nullptr) return true;
    (void) gpu_stream_sync(cs_);
    for (int sg = L.kP0; sg <= L.kCodaCommit; ++sg) {   // a stale form (residency changed): rebuild
        auto f = L.bm[sg].find(key);
        if (f != L.bm[sg].end() && f->second != nullptr) { gpu_graph_destroy(f->second); f->second = nullptr; }
    }
    for (int sg = L.kP0; sg <= L.kCodaCommit; ++sg) {
        if (!gpu_begin_capture(cs_)) { err = "verify loop: begin batch capture failed"; return false; }
        batch_rec_ = true;
        recording_res_ = want_res;
        row_base_ = hbase;
        for (int t = 0; t < S; ++t) brow_[t] = rows[t];
        L.rec_seg = sg;
        std::string rerr;
        bool ok = false;
        try { ok = record_window(S, cs_, rerr); } catch (const std::exception& e) { rerr = std::string("verify loop: batch capture: ") + e.what(); }
        L.rec_seg = 0;
        recording_res_ = false;
        batch_rec_ = false;
        row_base_ = 0;
        if (!ok) { gpu_abandon_capture(cs_); err = rerr; return false; }
        if (!gpu_end_capture(cs_, &L.bm[sg][key])) { err = std::string("verify loop: end batch capture: ") + gpu_last_error(); return false; }
    }
    L.bm_res[key] = want_res;
    const bool synced = gpu_stream_sync(cs_);
    std::fprintf(stderr, "architec verify loop: captured the batch sub-graphs over slots %s%s (sync %s)\n", vd::format_row_list(rows, S).c_str(),
                 want_res ? " [all-resident, zero-doorbell]" : "", synced ? "ok" : gpu_last_error());
    return true;
}

/// Runs one Auto window on its captured sub-graphs (solo: graph(seg) = L.g[variant][seg][rows]; batch: L.bm[seg][key]).  The host's only
/// decisions are the syndrome words: P0 -> (all rows exit) coda-fast | P1 -> (all rows done by pass 2, or the pass cap) coda-commit |
/// P2 -> coda-commit.  Without the all-resident graph each sub-graph's layers are served through the doorbells as in the stock loop
/// (its rings count from 1: the doorbells are reset between sub-graphs, after the stream drained).  `after_first` runs right after the
/// P0 launch (the PLE rows' late read).  final_sync = false leaves the Coda running (the batch's commit graph is queued behind it).
template <class O, class Bind, class GetGraph, class AfterFirst>
inline bool loop_auto_exec(Bind& vwb, int rows, bool res, bool final_sync, GetGraph&& graph, AfterFirst&& after_first,
                           typename O::t_PoolMultiFn pool, void* user, std::string& err) {
    VWD_USE_OPS(O);
    auto& copy_ = vwb.copy_;
    auto& cs_ = vwb.cs_;
    auto& cur_layer_ = vwb.cur_layer_;
    auto& h_flagA_ = vwb.h_flagA_;
    auto& h_flagB_ = vwb.h_flagB_;
    auto& h_flag_ = vwb.h_flag_;
    auto& h_ids_ = vwb.h_ids_;
    auto& h_seq_ = vwb.h_seq_;
    auto& h_x_ = vwb.h_x_;
    auto& h_ymiss_ = vwb.h_ymiss_;
    auto& ms_pool = vwb.ms_pool;
    auto& ms_wait = vwb.ms_wait;
    auto& sink_ = vwb.sink_;
    auto& ss_ = vwb.ss_;
    auto& set_plan_slot = vwb.set_plan_slot;
    auto& L = vwb.self->loop();
    static constexpr auto gpu_graph_launch = O::f_gpu_graph_launch;
    static constexpr auto gpu_last_error = O::f_gpu_last_error;
    static constexpr auto gpu_stream_idle = O::f_gpu_stream_idle;
    static constexpr auto gpu_stream_sync = O::f_gpu_stream_sync;
    volatile uint32_t* const seq = h_seq_;
    WaitTarget wtgt;
    wtgt.stream = cs_;
    const vd::WaitOps wops = wait_ops(wtgt);
    auto launch = [&](int seg) -> bool {
        if (!res) vd::reset_doorbells(h_seq_, h_flag_, h_flagA_, h_flagB_);   // the GPU is idle here: every sub-graph's rings count from 1
        if (!gpu_graph_launch(graph(seg), cs_)) { err = std::string("verify loop: launch: ") + gpu_last_error(); return false; }
        (void) gpu_stream_idle(cs_);
        return true;
    };
    // serve the sub-graph's doorbells (none for the all-resident form), then drain the stream
    auto finish = [&](int seg, bool sync) -> bool {
        if (!res) {
            const std::vector<int>& lay = L.lay[seg];
            for (size_t k = 0; k < lay.size(); ++k) {
                const int64_t l = lay[k];
                const uint32_t want = (uint32_t) (k + 1);
                const Clock::time_point a = Clock::now();
                progress_at("verify loop: waiting for the GPU to reach layer", l);
                if (!vd::spin_wait_layer(seq, want, l, "verify", a, wops, err)) return false;
                const Clock::time_point b = Clock::now();
                cur_layer_ = want - 1;
                set_plan_slot(0);
                if (pool != nullptr) pool(user, h_x_, h_ids_, rows, ss_->k, h_ymiss_, l);
                progress_tick();
                vd::release_layer(sink_.counts, sink_.start, sink_.start2, h_flagA_, h_flagB_, h_flag_, want);
                ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
                ms_pool += ms_since(b);
            }
            sync = true;
        }
        if (sync) {
            if (!gpu_stream_sync(cs_)) { err = std::string("verify loop: ") + gpu_last_error(); return false; }
            if (!res && (!m14_hooks() || m14_copy_take((const void*) copy_))) gpu_stream_sync(copy_);   // no host function may raise flag B in the next sub-graph
        }
        return true;
    };
    auto syn_of = [&](const float* h, int t) { return ((const volatile float*) h)[t]; };
    if (!launch(L.kP0)) return false;
    if (!after_first()) return false;
    if (!finish(L.kP0, true)) return false;
    int n1 = 0;
    for (int t = 0; t < rows; ++t) n1 += syn_of(L.h_syn1, t) <= L.tau1 ? 1 : 0;
    if (n1 == rows) {   // every row exits after one pass: the Coda straight from S_0 (R_ is still S_0, the state already the anchor)
        if (!launch(L.kCodaFast) || !finish(L.kCodaFast, final_sync)) return false;
        O::f_kn_loop_runtime_record_stats(rows, 0, 0);
        return true;
    }
    if (!launch(L.kP1) || !finish(L.kP1, true)) return false;
    int n2 = 0;   // rows that exit after two passes
    for (int t = 0; t < rows; ++t) n2 += (!(syn_of(L.h_syn1, t) <= L.tau1) && syn_of(L.h_syn2, t) <= L.tau2) ? 1 : 0;
    if (L.passes <= 2 || n1 + n2 == rows) {
        if (!launch(L.kCodaCommit) || !finish(L.kCodaCommit, final_sync)) return false;
        O::f_kn_loop_runtime_record_stats(n1, rows - n1, 0);   // at the cap every row that did not exit at 1 took the pass-1 exit
        return true;
    }
    if (!launch(L.kP2) || !finish(L.kP2, false)) return false;
    if (!launch(L.kCodaCommit) || !finish(L.kCodaCommit, final_sync)) return false;
    O::f_kn_loop_runtime_record_stats(n1, n2, rows - n1 - n2);
    return true;
}

// ---- Verifier::capture_commit
template <class O, class Bind>
inline bool capture_commit(Bind& vwb, std::string& err) {
    VWD_USE_OPS(O);
    auto& beta_L_ = vwb.beta_L_;
    auto& commit_ = vwb.commit_;
    auto& commit_exec_ = vwb.commit_exec_;
    auto& cs_ = vwb.cs_;
    auto& g_ = vwb.g_;
    auto& gate_L_ = vwb.gate_L_;
    auto& h_L_ = vwb.h_L_;
    auto& hist_snap_ = vwb.hist_snap_;
    auto& idx_raw_L_ = vwb.idx_raw_L_;
    auto& lb_ = vwb.lb_;
    auto& le_ = vwb.le_;
    auto& m_commit_ = vwb.m_commit_;
    auto& max_t_ = vwb.max_t_;
    auto& qkv_L_ = vwb.qkv_L_;
    auto& ss_ = vwb.ss_;
    auto& tail_snap_ = vwb.tail_snap_;
    auto& wt_ = vwb.wt_;
    auto& y_dummy_ = vwb.y_dummy_;
    auto& z_ = vwb.z_;
    auto& ple_stage = vwb.ple_stage;
    static constexpr auto gpu_abandon_capture = O::f_gpu_abandon_capture;
    static constexpr auto gpu_begin_capture = O::f_gpu_begin_capture;
    static constexpr auto gpu_end_capture = O::f_gpu_end_capture;
    static constexpr auto gpu_last_error = O::f_gpu_last_error;
    if (commit_exec_ != nullptr) return true;
    typename O::t_GraphScope wt_scope("verify_commit", 0, 0, O::f_ver_caps());   // P6-2
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ID = g.idx_key_dim, MT = max_t_;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    if (!gpu_begin_capture(cs_)) {
        err = "verify: begin commit capture failed";
        return false;
    }
    bool ok = true;
    try {
        copy_i32_from_mapped(commit_, m_commit_, 2 + MT, cs_);
        int64_t qsa_index = 0, gdn_index = 0;
        {   // the first state ordinals of this stage: the layers before it, by (layer, pass_slot = 0) key
            const ss4::LayerSlotLayout slots = ss4::LayerSlotLayout::q4_default((int32_t) g.n_layers, 1);
            const bool slot_ok = slot_layout_matches(g.n_layers, [&](int64_t l) { return (bool) is_qsa_layer(g, l); });
            for (int64_t l = 0; l < lb_; ++l) {
                const ss4::StateSlotKey key{(int32_t) l, 0};
                ((slot_ok ? slots.is_qsa_layer(key.layer) : (bool) is_qsa_layer(g, l)) ? qsa_index : gdn_index) += 1;
            }
        }
        // ARCHI_COMMIT_BATCH (default on; =0 keeps the per-layer loop, upstream 6f3e3810): every GDN layer's conv
        // history and state in two launches, and every QSA layer's tail restore and indexer append in one, instead of
        // two or three per layer.  The same arithmetic per layer, bitwise.  The commit runs between a window and the
        // draft round.
        static const bool commit_batch = [] {
            const char* e = archi::env::get("ARCHI_COMMIT_BATCH");
            return e == nullptr || std::strtol(e, nullptr, 10) != 0;
        }();
        bool gdn_batched = false, qsa_batched = false;
        if (commit_batch) {
            int64_t n_gdn = 0;
            for (int64_t l = lb_; l < le_ && ok; ++l)   // the per-layer loop's check of each layer's ssm_norm.weight
                if (!is_qsa_layer(g, l)) {
                    ++n_gdn;
                    ok = need(LayerView(*wt_, l), "ssm_norm.weight", err) != nullptr;
                }
            if (ok && n_gdn > 0)
                gdn_batched = gdn_commit_layers(
                    ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats, (int64_t) gdn_floats,
                    (int64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size, qkv_L_ + (size_t) gdn_index * MT * C,
                    MT * C, h_L_ + (size_t) gdn_index * MT * C, MT * C, gate_L_ + (size_t) gdn_index * MT * HV,
                    beta_L_ + (size_t) gdn_index * MT * HV, MT * HV, (int) C, (int) g.ssm_k_heads, (int) HV, (int) MT,
                    (int) n_gdn, commit_, cs_);
        }
        if (commit_batch && ok && !no_batch_kv()) {
            QsaIndexerLayers il;
            int nq = 0;
            int64_t mc = -1;
            bool fits = true;
            for (int64_t l = lb_, qi = qsa_index; l < le_ && fits; ++l) {
                if (!is_qsa_layer(g, l)) continue;
                const WeightRef* wikn = need(LayerView(*wt_, l), "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; break; }
                const QsaState& st = ss.qsa_states[qi];
                if (nq >= QsaIndexerLayers::kMax || (mc >= 0 && st.max_cells != mc)) { fits = false; break; }
                mc = st.max_cells;
                il.gamma[nq] = (const float*) wikn->data;
                il.tail_src[nq] = tail_snap_ + (size_t) qi * TS;
                il.tail[nq] = st.idx_tail;
                il.dead[nq] = st.idx_dead;
                il.pooled[nq] = st.idx_pooled;
                il.pooled_bf16[nq] = st.idx_pooled_bf16;
                il.block_pos[nq] = st.idx_block_pos;
                ++nq;
                ++qi;
            }
            if (ok && fits && nq > 0) {
                native_qsa_indexer_append_steps_layers(idx_raw_L_ + (size_t) qsa_index * MT * ID, MT * ID, commit_ + 2, 1,
                                                       (int) MT, 0, EPS, il, nq, s, mc, rope_scaling(), cs_);
                qsa_batched = true;
            }
        }
        for (int64_t l = lb_; l < le_ && ok; ++l) {
            const LayerView v(*wt_, l);
            if (is_qsa_layer(g, l) ? qsa_batched : gdn_batched) {
                ++(is_qsa_layer(g, l) ? qsa_index : gdn_index);
            } else if (!is_qsa_layer(g, l)) {
                const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                if (!wnm) { ok = false; break; }
                float* state = ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats;
                float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                const float* qkv = qkv_L_ + (size_t) gdn_index * MT * C;
                gdn_conv_commit(conv, qkv, (int) C, commit_, cs_);
                gdn_step_norm_multi(state, h_L_ + (size_t) gdn_index * MT * C, (int) C, gate_L_ + (size_t) gdn_index * MT * HV,
                                    beta_L_ + (size_t) gdn_index * MT * HV, z_, (const float*) wnm->data, EPS, y_dummy_,
                                    (int) g.ssm_k_heads, (int) HV, (int) MT, commit_, cs_,
                                    (int) MT);   // the state only: no token's output is read (upstream 22abb92d)
                ++gdn_index;
            } else {
                const QsaState& st = ss.qsa_states[qsa_index];
                const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; break; }
                copy_from_mapped(st.idx_tail, tail_snap_ + (size_t) qsa_index * TS, TS, cs_);
                const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos, st.idx_pooled_bf16};
                if (!no_batch_kv())
                    native_qsa_indexer_append_steps(idx_raw_L_ + (size_t) qsa_index * MT * ID, commit_ + 2, 1, (int) MT,
                                                    0, (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                    rope_scaling(), cs_);
                else
                for (int64_t t = 0; t < MT; ++t)
                    native_qsa_indexer_append(idx_raw_L_ + (size_t) (qsa_index * MT + t) * ID, commit_ + 2 + t, 0,
                                              (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                              rope_scaling(), cs_);
                ++qsa_index;
            }
        }
        if (ok && ss.ple.ready() && ple_stage()) copy_indexed(ss.ple.hist, hist_snap_, HS, commit_ + 1, HS, cs_);
    } catch (const std::exception& e) {
        err = std::string("verify commit: ") + e.what();
        ok = false;
    }
    if (!ok) {
        gpu_abandon_capture(cs_);
        return wt_scope.done(false);
    }
    if (!gpu_end_capture(cs_, &commit_exec_)) {
        err = std::string("verify: commit capture: ") + gpu_last_error();
        return wt_scope.done(false);
    }
    return wt_scope.done(true);
}

// ---- Verifier::run
template <class O, class Bind>
inline bool run_verify(Bind& vwb, int T, const int32_t* tokens, int64_t pos0, typename O::t_PoolMultiFn pool, void* user, int32_t* out, std::string& err) {
    VWD_USE_OPS(O);
    auto& captured_last_ = vwb.captured_last_;
    auto& copy_ = vwb.copy_;
    auto& cs_ = vwb.cs_;
    auto& cur_layer_ = vwb.cur_layer_;
    auto& device_ = vwb.device_;
    auto& exec_ = vwb.exec_;
    auto& exec_nopcie_ = vwb.exec_nopcie_;
    auto& exec_res_ = vwb.exec_res_;
    auto& g_ = vwb.g_;
    auto& graph_bytes_max_ = vwb.graph_bytes_max_;
    auto& graph_free0_ = vwb.graph_free0_;
    auto& groups_ = vwb.groups_;
    auto& h_flagA_ = vwb.h_flagA_;
    auto& h_flagB_ = vwb.h_flagB_;
    auto& h_flag_ = vwb.h_flag_;
    auto& h_ids_ = vwb.h_ids_;
    auto& h_out_ = vwb.h_out_;
    auto& h_ple_ = vwb.h_ple_;
    auto& h_pos_ = vwb.h_pos_;
    auto& h_seq_ = vwb.h_seq_;
    auto& h_step_ = vwb.h_step_;
    auto& h_tok_ = vwb.h_tok_;
    auto& h_x_ = vwb.h_x_;
    auto& h_ymiss_ = vwb.h_ymiss_;
    auto& hand_out_ = vwb.hand_out_;
    auto& head_logits_ = vwb.head_logits_;
    auto& head_sampling_ = vwb.head_sampling_;
    auto& hist_d_ = vwb.hist_d_;
    auto& hist_len_ = vwb.hist_len_;
    auto& last_batch_ = vwb.last_batch_;
    auto& last_pos0_ = vwb.last_pos0_;
    auto& last_t_ = vwb.last_t_;
    auto& last_tokens_ = vwb.last_tokens_;
    auto& lb_ = vwb.lb_;
    auto& le_ = vwb.le_;
    auto& m_out_ = vwb.m_out_;
    auto& max_t_ = vwb.max_t_;
    auto& ms_host = vwb.ms_host;
    auto& ms_pool = vwb.ms_pool;
    auto& ms_wait = vwb.ms_wait;
    auto& n_vocab_ = vwb.n_vocab_;
    auto& next_ = vwb.next_;
    auto& no_pcie_ = vwb.no_pcie_;
    auto& prof_ = vwb.prof_;
    auto& prof_h_ = vwb.prof_h_;
    auto& prof_on_ = vwb.prof_on_;
    auto& res_graph_ = vwb.res_graph_;
    auto& sampling_ = vwb.sampling_;
    auto& segmented_ = vwb.segmented_;
    auto& segs_ = vwb.segs_;
    auto& sink_ = vwb.sink_;
    auto& ss_ = vwb.ss_;
    auto& windows = vwb.windows;
    auto& accumulate_profile = vwb.accumulate_profile;
    auto& all_resident = vwb.all_resident;
    auto& capture = vwb.capture;
    auto& capture_commit = vwb.capture_commit;
    auto& capture_nopcie = vwb.capture_nopcie;
    auto& capture_res = vwb.capture_res;
    auto& note_nonfinite = vwb.note_nonfinite;
    auto& ple_stage = vwb.ple_stage;
    auto& set_plan_slot = vwb.set_plan_slot;
    static constexpr auto gpu_copy = O::f_gpu_copy;
    static constexpr auto gpu_graph_launch = O::f_gpu_graph_launch;
    static constexpr auto gpu_last_error = O::f_gpu_last_error;
    static constexpr auto gpu_mem_info = O::f_gpu_mem_info;
    static constexpr auto gpu_stream_idle = O::f_gpu_stream_idle;
    static constexpr auto gpu_stream_sync = O::f_gpu_stream_sync;
    const OnDevice on_device(device_);
    last_batch_ = false;
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    if (pos0 + T > ss.qsa_states[ss.qsa_primary()].max_cells) {
        err = "verify: the window runs past the context";
        return false;
    }
    // Wave 5a: when PLE (--ple-io direct) is active on solo decode, the standard graph overlaps PLE NVMe reads behind GPU work
    // (ple_late=true), which outperformed the resident graph on B70 by ~2.2% (AD-406 floor).  Preserve ple_late on solo while
    // keeping zero-doorbell all-resident graphs active on multi-slot batch windows (where ple_late is not used).
    // Wave 6 (UMA): on integrated GPUs, zero-doorbell all-resident single graph beats 40x segmented host syncs by ~2x
    // while NVMe --ple-io direct takes only 0.07-0.36 ms, so prefer solo_res_with_ple on UMA unless explicitly overridden.
    const bool solo_res_with_ple = archi_own::q4_uma::prefer_solo_res_graph_with_ple(
        O::f_c_device_is_integrated(device_), archi::env::get("ARCHI_Q4_SOLO_RES_GRAPH_WITH_PLE"));
    const bool solo_ple_overlap = ss.ple.ready() && ple_stage() && lb_ == 0 && !solo_res_with_ple;
    const bool res = res_graph_ && all_resident() && !solo_ple_overlap;
    const bool use_nopcie = !res && !segmented_ && no_pcie_ && skip_empty_pcie_env();   // M6-W1
    auto& L = vwb.self->loop();
    const bool auto_run = L.on && L.auto_mode;   // Wave 5b: the Adaptive Looped Core's sub-graphs (its Fixed form is the stock graph slot, recorded as the whole loop)
    const int lvar = res ? 1 : use_nopcie ? 2 : 0;
    captured_last_ = auto_run ? L.g[lvar][L.kP0][T] == nullptr
                              : res ? exec_res_[T] == nullptr : use_nopcie ? exec_nopcie_[T] == nullptr : exec_[T] == nullptr && segs_[T].empty();
    bool cap_ok = true;
    if (auto_run) {
        for (int sg = L.kP0; sg <= L.kCodaCommit && cap_ok; ++sg) cap_ok = loop_capture_seg<O>(vwb, T, sg, lvar, err);
    } else {
        cap_ok = res ? capture_res(T, err) : use_nopcie ? capture_nopcie(T, err) : capture(T, err);
    }
    if (!cap_ok || !capture_commit(err)) return false;
    if (use_nopcie) {
        static bool said = false;
        if (!said) { said = true; std::fprintf(stderr, "architec verify: M6 skip-empty-pcie ON (pcie_num=0)\n"); }
    }
    VWD_DBG("captured; staging\n");
    const Clock::time_point t0 = Clock::now();
    const QsaShapes s = shapes_of(g);
    StageCtx sc{&s, &ss, vwb.self};
    const vp::StageKernelOps sops = stage_ops(sc);
    const vp::VerifyGeometry vg = verify_geometry(g, n_vocab_);
    for (int t = 0; t < T; ++t) vp::pack_window_row(vg, max_t_, kStepCount, t, pos0 + t, tokens[t], h_tok_, h_step_, h_pos_, sops);
    const bool do_ple = ss.ple.ready() && ple_stage();
    const bool ple_late = do_ple && !res && lb_ == 0;   // read after the launch below (record_window's ple_late)
    uint32_t ple_rows[kVerifyMaxT * PLE_N_HEADS];
    if (do_ple) {
        int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            ngram_rows(&tokens[t], prev, 1, ss.ple.consts, ple_rows + (size_t) t * PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tokens[t];
            ss.ple.table->prefetch_rows(ple_rows + (size_t) t * PLE_N_HEADS);   // the rows the drafter did not read ahead
        }
        if (!ple_late && !ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) return false;
    }
    vd::reset_doorbells(h_seq_, h_flag_, h_flagA_, h_flagB_);
    last_t_ = T;
    last_pos0_ = pos0;
    for (int t = 0; t < T; ++t) last_tokens_[t] = tokens[t];
    ms_host += ms_since(t0);
    VWD_DBG("staged; launching\n");
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    if (auto_run) {
        auto after_first = [&]() -> bool {
            if (!ple_late) return true;   // the PLE rows' late read, while the GPU runs layer 0 (as below)
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) {
                vd::abort_window(sink_.counts, sink_.start, sink_.start2, h_flagA_, h_flagB_, h_flag_);
                gpu_stream_sync(cs_);
                gpu_stream_sync(copy_);
                return false;
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            ms_host += ms_since(tp);
            return true;
        };
        if (!loop_auto_exec<O>(vwb, T, res, true, [&](int sg) { return L.g[lvar][sg][T]; }, after_first, pool, user, err)) return false;
    } else {
    const bool le = gpu_graph_launch(res ? exec_res_[T] : segmented_ ? segs_[T][0] : use_nopcie ? exec_nopcie_[T] : exec_[T], cs_);
    if (!le) { err = std::string("verify: launch: ") + gpu_last_error(); return false; }
    (void) gpu_stream_idle(cs_);
    VWD_DBG("launched\n");
    volatile uint32_t* const seq = h_seq_;
    WaitTarget wtgt;
    wtgt.stream = cs_;
    const vd::WaitOps wops = wait_ops(wtgt);
    if (ple_late) {   // while the GPU runs layer 0 up to its experts; layer 1 waits for layer 0's flag
        const Clock::time_point tp = Clock::now();
        if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) {
            // the window is running: an empty plan and every flag raised let it finish before the error returns
            vd::abort_window(sink_.counts, sink_.start, sink_.start2, h_flagA_, h_flagB_, h_flag_);
            gpu_stream_sync(cs_);
            gpu_stream_sync(copy_);
            return false;
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        ms_host += ms_since(tp);
    }
    const int gtb[2] = {0, (T + 1) / 2}, gte[2] = {G == 2 ? (T + 1) / 2 : T, T};
    // Wave 5b: with the Fixed loop on, the window's doorbell instances are the loop's layer sequence (Prelude, Core x passes, Coda)
    const std::vector<int>& lay_whole = L.lay[L.kWhole];
    const int64_t n_inst = L.on ? (int64_t) lay_whole.size() : (le_ - lb_);
    for (int64_t k = 0; !res && k < n_inst * G; ++k) {   // the resident graph rings nothing
        const int64_t l = L.on ? (int64_t) lay_whole[(size_t) (k / G)] : lb_ + k / G;
        const int grp = (int) (k % G);
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        progress_at("verify window: waiting for the GPU to reach layer", l);
        if (segmented_ && !gpu_stream_sync(cs_)) {   // the segment that rings `want` has run
            err = std::string("verify: segment ") + std::to_string(k) + ": " + gpu_last_error();
            return false;
        }
        if (!vd::spin_wait_layer(seq, want, l, "verify", a, wops, err)) return false;
        const Clock::time_point b = Clock::now();
        VWD_DBG("layer %lld rang\n", (long long) l);
        cur_layer_ = want - 1;
        set_plan_slot(grp);
        const int tb = gtb[grp], n = gte[grp] - gtb[grp];
        progress_at("verify window: the CPU experts of layer", l);
        if (pool != nullptr)
            pool(user, h_x_ + (size_t) tb * g.n_embd, h_ids_ + (size_t) tb * ss.k, n, ss.k,
                 h_ymiss_ + (size_t) tb * ss.k * g.n_embd, l);
        VWD_DBG("layer %lld served\n", (long long) l);
        progress_tick();
        vd::release_layer(sink_.counts, sink_.start, sink_.start2, h_flagA_, h_flagB_, h_flag_, want);
        if (segmented_) {   // the PCIe share's copies too, then the next segment
            // Wave 6 Stage S1-2: when DirectColdReader raised h_flagB_ directly in host-USM without queueing
            // any copy-stream DMA, skip the redundant per-layer gpu_stream_sync(copy_) (saves 40 syncs/window).
            if (*(volatile uint32_t*) h_flagB_ < want) {
                if (!gpu_stream_sync(copy_) || *(volatile uint32_t*) h_flagB_ < want) {
                    err = "verify: the PCIe share of layer " + std::to_string(l) + " did not land";
                    return false;
                }
            } else {
                std::atomic_thread_fence(std::memory_order_acquire);
            }
            if (!gpu_graph_launch(segs_[T][(size_t) k + 1], cs_)) {
                err = std::string("verify: launch segment: ") + gpu_last_error();
                return false;
            }
        }
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += ms_since(b);
    }
    }
    if (L.on && !L.auto_mode) O::f_kn_loop_runtime_record_stats(0, L.passes == 2 ? T : 0, L.passes == 3 ? T : 0);   // Fixed: every row ran `passes` passes
    progress_at("verify window: waiting for the GPU to finish the window (flags A/B/M raised)", (int64_t) T);
    const bool se = gpu_stream_sync(cs_);
    if (!se) { err = std::string("verify: ") + gpu_last_error(); return false; }
    if (!res && T >= 2 && h_ids_ != nullptr && ss.k > 0) {
        archi_own::mtp_adaptive_q4::set_last_verify_unique_experts(
            archi_own::mtp_adaptive_q4::count_unique_routed_experts(h_ids_, T, (int) ss.k));
    }
    progress_at("verify window: waiting for the expert copies", (int64_t) T);
    // Phase 14 D6 (ARCHI_M14_HOOKS): a window whose copy stream never got a DMA (the all-resident / --pcie-frac 0 case) has
    // nothing to wait for there; the sync stays whenever fetch_dma queued anything since the last one
    if (!m14_hooks() || m14_copy_take((const void*) copy_))
        gpu_stream_sync(copy_);   // no host function of this window may raise flag B in the next one
    if (prof_on_ && G == 1) {       // the window's GPU stage stamps
        gpu_copy(prof_h_.data(), prof_, prof_h_.size() * 8);
        accumulate_profile(prof_h_.data());
    }
    // ---- a sampled or penalized request: the head's sampling again, host-side so its parameters are this call's
    // own (a captured kernel would replay the same draws forever).  Row t's draw is Philox(seed, pos0 + t): tied to
    // the POSITION it samples, not to how the text was cut into windows, so a seed replays the same text whatever
    // the drafts were. Exact: a rejected row's draw is discarded, and no kept decision depends on a reused draw.
    if (le_ < g.n_layers) {   // a layer split's earlier stage: the hand-off is written (synced above)
        ++windows;
        if (next_ == nullptr) return true;
        next_->rows(hand_out_, 0, T);
        return next_->run(T, tokens, pos0, pool, out, err);
    }
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    const bool ctx_on = sampling_.ctx_bias_mask != nullptr && sampling_.ctx_bias_scale != 0.0f && sampling_.ctx_prev_ja_mask != 0u;
    const bool bias_on = (sampling_.logit_bias != nullptr && sampling_.bias_scale != 0.0f) || ctx_on;
    if (head_sampling_ && (sampled || hist_d_ != nullptr || bias_on)) {
        SamplerParams sp = sampling_;
        sp.counter = (uint64_t) pos0;
        sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);
        if (!gpu_stream_sync(cs_)) {   // m_out_ is the mapped h_out_: synced, it is readable
            err = "verify: the head sampling failed";
            return false;
        }
    }
    for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    note_nonfinite(T, nullptr);
    if (static const bool dbg = archi::env::get("ARCHI_DBG_NAN") != nullptr; dbg) {   // debug: the first non-finite head
        static bool reported = false;
        if (!reported) {
            std::vector<float> h((size_t) T * (size_t) n_vocab_);
            gpu_copy(h.data(), head_logits_, h.size() * 4);
            vd::report_first_nonfinite(h.data(), T, n_vocab_, pos0, out, reported);
        }
    }
    VWD_DBG("window done\n");
    if (graph_free0_ > 0) {
        size_t free1 = 0, total_b = 0;
        if (gpu_mem_info(&free1, &total_b) && free1 < graph_free0_)
            graph_bytes_max_ = std::max(graph_bytes_max_, graph_free0_ - free1);
        O::f_wintrace_event("verify first_run idx=%d free_before_capture_mib=%zu free_after_first_run_mib=%zu "
                                      "graph_bytes_mib=%zu graph_bytes_max_mib=%zu",
                                      (int) last_t_, graph_free0_ >> 20, free1 >> 20,
                                      free1 < graph_free0_ ? (graph_free0_ - free1) >> 20 : (size_t) 0, graph_bytes_max_ >> 20);
        graph_free0_ = 0;
    }
    ++windows;
    progress_at("decode");
    progress_beat();
    return true;
}

// ---- Verifier::init_slots
template <class O, class Bind>
inline bool init_slots(Bind& vwb, const std::vector<typename O::t_SessionState*>& slots, std::string& err) {
    VWD_USE_OPS(O);
    auto& arena_b_ = vwb.arena_b_;
    auto& commitb_ = vwb.commitb_;
    auto& device_ = vwb.device_;
    auto& g_ = vwb.g_;
    auto& h_commitb_ = vwb.h_commitb_;
    auto& m_commitb_ = vwb.m_commitb_;
    auto& max_t_ = vwb.max_t_;
    auto& sampling_ = vwb.sampling_;
    auto& segmented_ = vwb.segmented_;
    auto& slot_sp_ = vwb.slot_sp_;
    auto& slots_ = vwb.slots_;
    auto& ss_ = vwb.ss_;
    auto& tail_snap_b_ = vwb.tail_snap_b_;
    static constexpr auto gpu_alloc_device = O::f_gpu_alloc_device;
    using k_QsaShapes = typename O::t_k_QsaShapes;
    const OnDevice on_device(device_);
    if (!vd::init_slots_check(slots, g_ != nullptr && ss_ != nullptr, segmented_, ss_ != nullptr ? ss_->max_cells : 0, err))
        return false;
    const k_QsaShapes s = shapes_of(*g_);
    const int64_t S = (int64_t) slots.size(), CB = 2 + max_t_;
    const int64_t TS = (s.idx_block - 1) * g_->idx_key_dim, nQ = g_->n_qsa_layers();
    if (!mapped((size_t) (S * CB * 4 + 16), (void**) &h_commitb_, (void**) &m_commitb_)) {
        err = "verify: the batch commit staging failed";
        return false;
    }
    const uint64_t a = ((uint64_t) S * CB * 4 + 255) & ~255ull;
    if (!gpu_alloc_device(&arena_b_, a + (uint64_t) S * std::max<int64_t>(nQ, 1) * TS * 4)) {
        err = "verify: the batch buffers do not fit";
        return false;
    }
    commitb_ = (int32_t*) arena_b_;
    tail_snap_b_ = reinterpret_cast<float*>(static_cast<uint8_t*>(arena_b_) + a);
    slots_ = slots;
    slot_sp_.assign(slots.size(), sampling_);   // greedy until set_slot_sampling
    std::fprintf(stderr, "architec verify: batch windows of up to %lld sequences\n", (long long) S);
    return true;
}

// Wave 5a: zero-doorbell all-resident batch graph (ARCHI_Q4_BATCH_RES_GRAPH=0 disables; default ON)
inline bool batch_res_graph_on() {
    static const bool on = [] {
        const char* e = archi::env::get("ARCHI_Q4_BATCH_RES_GRAPH");
        return e == nullptr || std::strtol(e, nullptr, 10) != 0;
    }();
    return on;
}

// ---- Verifier::capture_batch
template <class O, class Bind>
inline bool capture_batch(Bind& vwb, const int* rows, int S, int hbase, std::string& err,
                          std::map<std::vector<int>, bool>* exec_bm_is_res = nullptr) {
    VWD_USE_OPS(O);
    auto& batch_rec_ = vwb.batch_rec_;
    auto& brow_ = vwb.brow_;
    auto& cs_ = vwb.cs_;
    auto& exec_bm_ = vwb.exec_bm_;
    auto& recording_res_ = vwb.recording_res_;
    auto& res_graph_ = vwb.res_graph_;
    auto& row_base_ = vwb.row_base_;
    auto& all_resident = vwb.all_resident;
    auto& batch_key = vwb.batch_key;
    auto& record_window = vwb.record_window;
    using gpu_Graph = typename O::t_gpu_Graph;
    static constexpr auto gpu_abandon_capture = O::f_gpu_abandon_capture;
    static constexpr auto gpu_begin_capture = O::f_gpu_begin_capture;
    static constexpr auto gpu_end_capture = O::f_gpu_end_capture;
    static constexpr auto gpu_graph_destroy = O::f_gpu_graph_destroy;
    static constexpr auto gpu_last_error = O::f_gpu_last_error;
    static constexpr auto gpu_stream_sync = O::f_gpu_stream_sync;
    const auto key = batch_key(rows, S, hbase);
    const bool want_res = (exec_bm_is_res != nullptr) && res_graph_ && all_resident() && batch_res_graph_on();
    gpu_Graph*& ex = exec_bm_[key];
    if (ex != nullptr) {
        if (exec_bm_is_res == nullptr) return true;
        auto it = exec_bm_is_res->find(key);
        if (it != exec_bm_is_res->end() && it->second == want_res) return true;
        // Residency changed since capture: safely rebuild the batch graph for the current mode.
        (void) gpu_stream_sync(cs_);
        gpu_graph_destroy(ex);
        ex = nullptr;
    }
    if (!gpu_begin_capture(cs_)) { err = "verify: begin batch capture failed"; return false; }
    batch_rec_ = true;
    recording_res_ = want_res;
    row_base_ = hbase;
    for (int t = 0; t < S; ++t) brow_[t] = rows[t];
    std::string rerr;
    bool ok = false;
    try {
        ok = record_window(S, cs_, rerr);
    } catch (const std::exception& e) {
        rerr = std::string("verify: batch capture: ") + e.what();
    }
    recording_res_ = false;
    batch_rec_ = false;
    row_base_ = 0;
    if (!ok) {
        gpu_abandon_capture(cs_);
        err = rerr;
        return false;
    }
    if (!gpu_end_capture(cs_, &ex)) {
        err = std::string("verify: end batch capture: ") + gpu_last_error();
        return false;
    }
    if (exec_bm_is_res != nullptr) (*exec_bm_is_res)[key] = want_res;
    const bool synced = gpu_stream_sync(cs_);
    std::fprintf(stderr, "architec verify: captured the batch window over slots %s%s (sync %s)\n",
                 vd::format_row_list(rows, S).c_str(),
                 want_res ? " [all-resident, zero-doorbell]" : "",
                 synced ? "ok" : gpu_last_error());
    return true;
}

// ---- Verifier::capture_commit_batch
template <class O, class Bind>
inline bool capture_commit_batch(Bind& vwb, const int* rows, int S, int hbase, std::string& err) {
    VWD_USE_OPS(O);
    auto& beta_L_ = vwb.beta_L_;
    auto& commit_bm_ = vwb.commit_bm_;
    auto& commitb_ = vwb.commitb_;
    auto& cs_ = vwb.cs_;
    auto& g_ = vwb.g_;
    auto& gate_L_ = vwb.gate_L_;
    auto& h_L_ = vwb.h_L_;
    auto& hist_snap_ = vwb.hist_snap_;
    auto& idx_raw_L_ = vwb.idx_raw_L_;
    auto& lb_ = vwb.lb_;
    auto& le_ = vwb.le_;
    auto& m_commitb_ = vwb.m_commitb_;
    auto& max_t_ = vwb.max_t_;
    auto& qkv_L_ = vwb.qkv_L_;
    auto& slots_ = vwb.slots_;
    auto& ss_ = vwb.ss_;
    auto& tail_snap_b_ = vwb.tail_snap_b_;
    auto& wt_ = vwb.wt_;
    auto& y_dummy_ = vwb.y_dummy_;
    auto& z_ = vwb.z_;
    auto& batch_key = vwb.batch_key;
    auto& ple_stage = vwb.ple_stage;
    using gpu_Graph = typename O::t_gpu_Graph;
    static constexpr auto gpu_abandon_capture = O::f_gpu_abandon_capture;
    static constexpr auto gpu_begin_capture = O::f_gpu_begin_capture;
    static constexpr auto gpu_end_capture = O::f_gpu_end_capture;
    static constexpr auto gpu_last_error = O::f_gpu_last_error;
    gpu_Graph*& cex = commit_bm_[batch_key(rows, S, hbase)];
    if (cex != nullptr) return true;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ZV = g.ssm_value_dim, ID = g.idx_key_dim, MT = max_t_;
    const int64_t CB = 2 + MT, nQ = g.n_qsa_layers();
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    if (!gpu_begin_capture(cs_)) { err = "verify: begin batch commit capture failed"; return false; }
    bool ok = true;
    try {
        for (int t = 0; t < S; ++t)
            if (t == 0 || rows[t] != rows[t - 1])
                copy_i32_from_mapped(commitb_ + (size_t) rows[t] * CB, m_commitb_ + (size_t) rows[t] * CB, CB, cs_);
        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        for (int64_t l = lb_; l < le_ && ok; ++l) {
            const LayerView v(*wt_, l);
            if (!is_qsa_layer(g, l)) {
                const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                if (!wnm) { ok = false; break; }
                vd::for_each_row_group(rows, S, [&](int first, int t) {
                    SessionState& sx = *slots_[(size_t) rows[first]];
                    const int32_t* keep = commitb_ + (size_t) rows[first] * CB;
                    float* state = sx.gdn_state + (size_t) (gdn_index - sx.gdn_ord0) * gdn_floats;
                    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                    gdn_conv_commit(conv, qkv_L_ + (size_t) gdn_index * MT * C + (size_t) first * C, (int) C, keep, cs_);
                    gdn_step_norm_multi(state, h_L_ + (size_t) gdn_index * MT * C + (size_t) first * C, (int) C,
                                        gate_L_ + (size_t) gdn_index * MT * HV + (size_t) first * HV,
                                        beta_L_ + (size_t) gdn_index * MT * HV + (size_t) first * HV,
                                        z_ + (size_t) first * ZV, (const float*) wnm->data, EPS,
                                        y_dummy_ + (size_t) first * ZV, (int) g.ssm_k_heads, (int) HV, t - first, keep,
                                        cs_, t - first > 1 ? t - first : 0);   // a 1-row group: the plain batch commit
                });
                ++gdn_index;
            } else {
                const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; break; }
                vd::for_each_row_group(rows, S, [&](int first, int t) {
                    const QsaState& st = slots_[(size_t) rows[first]]->qsa_states[qsa_index];
                    copy_from_mapped(st.idx_tail, tail_snap_b_ + ((size_t) rows[first] * nQ + qsa_index) * TS, TS, cs_);
                    const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos, st.idx_pooled_bf16};
                    for (int u = first; u < t; ++u)
                        native_qsa_indexer_append(idx_raw_L_ + (size_t) (qsa_index * MT + u) * ID,
                                                  commitb_ + (size_t) rows[first] * CB + 2 + (u - first), 0,
                                                  (const float*) wikn->data, EPS, ib, s, st.max_cells, rope_scaling(), cs_);
                });
                ++qsa_index;
            }
        }
        if (ok && ss_->ple.ready() && ple_stage())
            vd::for_each_row_group(rows, S, [&](int first, int) {
                copy_indexed(slots_[(size_t) rows[first]]->ple_hist, hist_snap_ + (size_t) first * HS, HS,
                             commitb_ + (size_t) rows[first] * CB + 1, HS, cs_);
            });
    } catch (const std::exception& e) {
        err = std::string("verify batch commit: ") + e.what();
        ok = false;
    }
    if (!ok) {
        gpu_abandon_capture(cs_);
        return false;
    }
    if (!gpu_end_capture(cs_, &cex)) {
        err = std::string("verify: batch commit capture: ") + gpu_last_error();
        return false;
    }
    return true;
}

// ---- Verifier::run_slot_rows
template <class O, class Bind>
inline bool run_slot_rows(Bind& vwb, const int* rows, int S, const int32_t* tokens, const int64_t* pos, typename O::t_PoolMultiFn pool, void* user, int32_t* out, std::string& err,
                          const std::map<std::vector<int>, bool>* exec_bm_is_res = nullptr) {
    VWD_USE_OPS(O);
    auto& copy_ = vwb.copy_;
    auto& cs_ = vwb.cs_;
    auto& cur_layer_ = vwb.cur_layer_;
    auto& device_ = vwb.device_;
    auto& exec_bm_ = vwb.exec_bm_;
    auto& g_ = vwb.g_;
    auto& h_flagA_ = vwb.h_flagA_;
    auto& h_flagB_ = vwb.h_flagB_;
    auto& h_flag_ = vwb.h_flag_;
    auto& h_ids_ = vwb.h_ids_;
    auto& h_out_ = vwb.h_out_;
    auto& h_seq_ = vwb.h_seq_;
    auto& h_x_ = vwb.h_x_;
    auto& h_ymiss_ = vwb.h_ymiss_;
    auto& hand_out_ = vwb.hand_out_;
    auto& last_pos_b_ = vwb.last_pos_b_;
    auto& lb_ = vwb.lb_;
    auto& le_ = vwb.le_;
    auto& ms_pool = vwb.ms_pool;
    auto& ms_wait = vwb.ms_wait;
    auto& next_ = vwb.next_;
    auto& sink_ = vwb.sink_;
    auto& ss_ = vwb.ss_;
    auto& windows = vwb.windows;
    auto& batch_key = vwb.batch_key;
    auto& note_nonfinite = vwb.note_nonfinite;
    auto& sample_rows = vwb.sample_rows;
    auto& set_plan_slot = vwb.set_plan_slot;
    auto& stage_batch = vwb.stage_batch;
    static constexpr auto gpu_graph_launch = O::f_gpu_graph_launch;
    static constexpr auto gpu_last_error = O::f_gpu_last_error;
    static constexpr auto gpu_stream_idle = O::f_gpu_stream_idle;
    static constexpr auto gpu_stream_sync = O::f_gpu_stream_sync;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    if (!stage_batch(rows, S, 0, tokens, pos, err)) return false;
    const auto key = batch_key(rows, S, 0);
    bool res = false;
    if (exec_bm_is_res != nullptr) {
        auto it = exec_bm_is_res->find(key);
        if (it != exec_bm_is_res->end()) res = it->second;
    }
    auto& L = vwb.self->loop();
    if (L.on && L.auto_mode) {   // Wave 5b: the Adaptive Looped Core's sub-graphs over this row layout
        auto& res_graph_ = vwb.res_graph_;
        auto& all_resident = vwb.all_resident;
        const bool want_res = res_graph_ && all_resident() && batch_res_graph_on();
        if (!loop_ensure_batch_segs<O>(vwb, rows, S, 0, want_res, err)) return false;
        auto& bmap = L.bm;
        if (!loop_auto_exec<O>(vwb, S, want_res, true, [&](int sg) { return bmap[sg][key]; }, [] { return true; }, pool, user, err)) return false;
        res = want_res;
    } else {
    if (!gpu_graph_launch(exec_bm_[key], cs_)) {
        err = std::string("verify: batch launch: ") + gpu_last_error();
        return false;
    }
    (void) gpu_stream_idle(cs_);
    volatile uint32_t* const seq = h_seq_;
    WaitTarget wtgt;
    wtgt.stream = cs_;
    const vd::WaitOps wops = wait_ops(wtgt);
    const int64_t n_inst = L.on ? (int64_t) L.lay[L.kWhole].size() : (le_ - lb_);
    for (int64_t k = 0; !res && k < n_inst; ++k) {
        const int64_t l = L.on ? (int64_t) L.lay[L.kWhole][(size_t) k] : lb_ + k;
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        progress_at("verify batch: waiting for the GPU to reach layer", l);
        if (!vd::spin_wait_layer(seq, want, l, "verify batch", a, wops, err)) return false;
        const Clock::time_point b = Clock::now();
        cur_layer_ = want - 1;
        set_plan_slot(0);
        progress_at("verify batch: the CPU experts of layer", l);
        if (pool != nullptr) pool(user, h_x_, h_ids_, S, ss_->k, h_ymiss_, l);
        progress_tick();
        vd::release_layer(sink_.counts, sink_.start, sink_.start2, h_flagA_, h_flagB_, h_flag_, want);
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += ms_since(b);
    }
    if (L.on) O::f_kn_loop_runtime_record_stats(0, L.passes == 2 ? S : 0, L.passes == 3 ? S : 0);
    }
    if (!gpu_stream_sync(cs_)) { err = std::string("verify batch: ") + gpu_last_error(); return false; }
    if (!res || !m14_hooks() || m14_copy_take((const void*) copy_))
        gpu_stream_sync(copy_);   // no host function of this window may raise flag B in the next one
    ++windows;
    if (le_ < g.n_layers) {   // a layer split's earlier stage: the rows go on to the next stage, as in run()
        if (next_ == nullptr) return true;
        next_->rows(hand_out_, 0, S);
        return next_->run_slot_rows(rows, S, tokens, pos, pool, out, err);
    }
    if (!sample_rows(S, err)) return false;
    for (int t = 0; t < S; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    note_nonfinite(S, last_pos_b_);
    progress_at("decode");
    progress_beat();
    return true;
}

// ---- Verifier::batch_launch
template <class O, class Bind>
inline bool batch_launch(Bind& vwb, int base, int S, const int32_t* tokens, const int64_t* pos, std::string& err,
                         const std::map<std::vector<int>, bool>* exec_bm_is_res = nullptr) {
    VWD_USE_OPS(O);
    auto& b_k_ = vwb.b_k_;
    auto& b_last_ = vwb.b_last_;
    auto& b_running_ = vwb.b_running_;
    auto& b_steps_ = vwb.b_steps_;
    auto& commit_bm_ = vwb.commit_bm_;
    auto& cs_ = vwb.cs_;
    auto& device_ = vwb.device_;
    auto& exec_bm_ = vwb.exec_bm_;
    auto& lb_ = vwb.lb_;
    auto& le_ = vwb.le_;
    auto& slots_ = vwb.slots_;
    auto& batch_key = vwb.batch_key;
    auto& ple_stage = vwb.ple_stage;
    auto& stage_batch = vwb.stage_batch;
    static constexpr auto gpu_graph_launch = O::f_gpu_graph_launch;
    static constexpr auto gpu_last_error = O::f_gpu_last_error;
    static constexpr auto gpu_stream_idle = O::f_gpu_stream_idle;
    const OnDevice on_device(device_);
    if (b_running_) { err = "verify: batch_launch while this stage is busy"; return false; }
    int rows[8] = {};
    vd::fill_slot_rows(rows, S, base);
    if (!stage_batch(rows, S, base, tokens, pos, err)) return false;
    const auto key = batch_key(rows, S, base);
    bool res = false;
    if (exec_bm_is_res != nullptr) {
        auto it = exec_bm_is_res->find(key);
        if (it != exec_bm_is_res->end()) res = it->second;
    }
    // Wave 5b: the Auto gear decides between sub-graphs on the host (the syndrome words), so it runs inside the launch when the window needs no
    // doorbells; a window that does (some experts not resident) runs the Fixed whole-loop graph at the pass cap instead (batch_poll serves its rings)
    auto& L = vwb.self->loop();
    if (L.on && L.auto_mode && res) {
        auto& bmap = L.bm;
        if (!loop_ensure_batch_segs<O>(vwb, rows, S, base, true, err)) return false;
        if (!loop_auto_exec<O>(vwb, S, true, false, [&](int sg) { return bmap[sg][key]; }, [] { return true; }, nullptr, nullptr, err)) return false;
        if (!gpu_graph_launch(commit_bm_[key], cs_)) { err = std::string("verify: batch launch: ") + gpu_last_error(); return false; }
        (void) gpu_stream_idle(cs_);
        if (ple_stage()) vd::advance_slot_ple_prev(slots_, rows, S, tokens);
        b_running_ = true;
        b_k_ = 0;
        b_steps_ = 0;
        b_last_ = Clock::now();
        return true;
    }
    // the commit right behind the window: every row of a batch window is kept
    if (!gpu_graph_launch(exec_bm_[key], cs_) ||
        !gpu_graph_launch(commit_bm_[key], cs_)) {
        err = std::string("verify: batch launch: ") + gpu_last_error();
        return false;
    }
    if (L.on) O::f_kn_loop_runtime_record_stats(0, L.passes == 2 ? S : 0, L.passes == 3 ? S : 0);
    (void) gpu_stream_idle(cs_);
    if (ple_stage()) vd::advance_slot_ple_prev(slots_, rows, S, tokens);   // the host's side of the commit (the hash's last two tokens)
    b_running_ = true;
    b_k_ = 0;
    b_steps_ = res ? 0 : (L.on ? (int64_t) L.lay[L.kWhole].size() : (le_ - lb_));
    b_last_ = Clock::now();
    return true;
}

// ---- Verifier::batch_poll
template <class O, class Bind>
inline int batch_poll(Bind& vwb, typename O::t_PoolMultiFn pool, void* user, std::string& err) {
    VWD_USE_OPS(O);
    auto& b_k_ = vwb.b_k_;
    auto& b_last_ = vwb.b_last_;
    auto& b_out_ = vwb.b_out_;
    auto& b_running_ = vwb.b_running_;
    auto& b_steps_ = vwb.b_steps_;
    auto& copy_ = vwb.copy_;
    auto& cs_ = vwb.cs_;
    auto& cur_layer_ = vwb.cur_layer_;
    auto& device_ = vwb.device_;
    auto& h_flagA_ = vwb.h_flagA_;
    auto& h_flagB_ = vwb.h_flagB_;
    auto& h_flag_ = vwb.h_flag_;
    auto& h_ids_ = vwb.h_ids_;
    auto& h_out_ = vwb.h_out_;
    auto& h_seq_ = vwb.h_seq_;
    auto& h_x_ = vwb.h_x_;
    auto& h_ymiss_ = vwb.h_ymiss_;
    auto& hand_out_ = vwb.hand_out_;
    auto& last_pos_b_ = vwb.last_pos_b_;
    auto& last_t_ = vwb.last_t_;
    auto& lb_ = vwb.lb_;
    auto& ms_pool = vwb.ms_pool;
    auto& next_ = vwb.next_;
    auto& row_base_ = vwb.row_base_;
    auto& sink_ = vwb.sink_;
    auto& ss_ = vwb.ss_;
    auto& windows = vwb.windows;
    auto& last_stage = vwb.last_stage;
    auto& note_nonfinite = vwb.note_nonfinite;
    auto& sample_rows = vwb.sample_rows;
    auto& set_plan_slot = vwb.set_plan_slot;
    using gpu_Status = typename O::t_gpu_Status;
    static constexpr auto gpu_last_error = O::f_gpu_last_error;
    static constexpr auto gpu_stream_status = O::f_gpu_stream_status;
    if (!b_running_) return 1;
    auto& L = vwb.self->loop();
    const OnDevice on_device(device_);
    volatile uint32_t* const seq = h_seq_;
    WaitTarget wtgt;
    wtgt.stream = cs_;
    const vd::WaitOps wops = wait_ops(wtgt);
    const int S = last_t_;
    while (b_k_ < b_steps_) {
        const uint32_t want = (uint32_t) (b_k_ + 1);
        if (*seq < want) {
            const int64_t lyr = L.on ? (int64_t) L.lay[L.kWhole][(size_t) b_k_] : lb_ + b_k_;
            const int r = vd::poll_layer_batch(seq, want, lyr, Clock::now(), b_last_, wops, err);
            if (r < 0) b_running_ = false;
            return r;
        }
        const Clock::time_point b = Clock::now();
        cur_layer_ = want - 1;
        set_plan_slot(0);
        if (pool != nullptr) pool(user, h_x_, h_ids_, S, ss_->k, h_ymiss_, L.on ? (int64_t) L.lay[L.kWhole][(size_t) b_k_] : lb_ + b_k_);
        progress_tick();
        vd::release_layer(sink_.counts, sink_.start, sink_.start2, h_flagA_, h_flagB_, h_flag_, want);
        ms_pool += ms_since(b);
        b_last_ = Clock::now();
        ++b_k_;
    }
    gpu_Status st = gpu_stream_status(cs_);
    if (st == gpu_Status::Done) st = gpu_stream_status(copy_);   // (copy_: no host function of this
    const int tail = vd::poll_batch_tail(to_state(st), Clock::now(), b_last_, gpu_last_error(), err);   // window may raise flag B in the next)
    if (tail < 0) { b_running_ = false; return -1; }
    if (tail == 0) return 0;
    if (last_stage()) {
        if (!sample_rows(S, err)) { b_running_ = false; return -1; }
        for (int t = 0; t < S; ++t) b_out_[t] = ((volatile int32_t*) h_out_)[t];
        note_nonfinite(S, last_pos_b_);
    } else if (next_ != nullptr) {   // the next stage's rows of this group
        next_->rows(hand_out_, row_base_, S);
    }
    ++windows;
    b_running_ = false;
    progress_beat();
    return 1;
}

// ---- Verifier::pl_stage
template <class O, class Bind>
inline bool pl_stage(Bind& vwb, int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2], std::string& err) {
    VWD_USE_OPS(O);
    auto& g_ = vwb.g_;
    auto& h_ple_ = vwb.h_ple_;
    auto& h_pos_ = vwb.h_pos_;
    auto& h_step_ = vwb.h_step_;
    auto& h_tok_ = vwb.h_tok_;
    auto& last_pos0_ = vwb.last_pos0_;
    auto& last_t_ = vwb.last_t_;
    auto& last_tokens_ = vwb.last_tokens_;
    auto& max_t_ = vwb.max_t_;
    auto& n_vocab_ = vwb.n_vocab_;
    auto& pl_prev_ = vwb.pl_prev_;
    auto& ss_ = vwb.ss_;
    auto& ple_stage = vwb.ple_stage;
    static constexpr auto k_PLE_N_HEADS = O::c_k_PLE_N_HEADS;
    using k_QsaShapes = typename O::t_k_QsaShapes;
    static constexpr auto k_kStepCount = O::c_k_kStepCount;
    const k_QsaShapes s = shapes_of(*g_);
    StageCtx sc{&s, ss_, vwb.self};
    vp::PlStageParams pp;
    pp.max_t = max_t_;
    pp.k_step_count = k_kStepCount;
    pp.ple_active = ss_->ple.ready() && ple_stage();
    pp.ple_n_heads = k_PLE_N_HEADS;
    vp::PlStageBuffers pb;
    pb.h_tok = h_tok_; pb.h_step = h_step_; pb.h_pos = h_pos_; pb.h_ple = h_ple_; pb.last_tokens = last_tokens_;
    if (!vp::build_pl_stage_entries(verify_geometry(*g_, n_vocab_), pp, T, tokens, pos0, ple_prev, pb, stage_ops(sc),
                                    pl_prev_, err)) return false;
    last_t_ = T;
    last_pos0_ = pos0;
    return true;
}

// ---- Verifier::pl_launch
template <class O, class Bind>
inline bool pl_launch(Bind& vwb, int T, const int32_t* tokens, int64_t pos0, std::string& err) {
    VWD_USE_OPS(O);
    if (vwb.self->loop().on) {   // Wave 5b: a pipelined window cannot hold the loop (its windows are chained on the device with no host decision point)
        err = "verify: pipelined windows (--pipeline-windows) are not available while the adaptive loop is on";
        return false;
    }
    auto& commit_exec_ = vwb.commit_exec_;
    auto& commit_live_ = vwb.commit_live_;
    auto& cs_ = vwb.cs_;
    auto& device_ = vwb.device_;
    auto& ev_commit_ = vwb.ev_commit_;
    auto& ev_done_ = vwb.ev_done_;
    auto& exec_ = vwb.exec_;
    auto& fl_T_ = vwb.fl_T_;
    auto& fl_active_ = vwb.fl_active_;
    auto& fl_flush_ms_ = vwb.fl_flush_ms_;
    auto& fl_k_ = vwb.fl_k_;
    auto& fl_launch_ms_ = vwb.fl_launch_ms_;
    auto& fl_prof_ = vwb.fl_prof_;
    auto& fl_since_ms_ = vwb.fl_since_ms_;
    auto& fl_total_ = vwb.fl_total_;
    auto& groups_ = vwb.groups_;
    auto& h_flagA_ = vwb.h_flagA_;
    auto& h_flagB_ = vwb.h_flagB_;
    auto& h_flag_ = vwb.h_flag_;
    auto& h_seq_ = vwb.h_seq_;
    auto& last_batch_ = vwb.last_batch_;
    auto& last_pos0_ = vwb.last_pos0_;
    auto& last_t_ = vwb.last_t_;
    auto& last_tokens_ = vwb.last_tokens_;
    auto& lb_ = vwb.lb_;
    auto& le_ = vwb.le_;
    auto& max_t_ = vwb.max_t_;
    auto& ms_host = vwb.ms_host;
    auto& pl_prestaged_ = vwb.pl_prestaged_;
    auto& pl_prev_ = vwb.pl_prev_;
    auto& prof_ = vwb.prof_;
    auto& prof_h_ = vwb.prof_h_;
    auto& prof_on_ = vwb.prof_on_;
    auto& prof_pin_ = vwb.prof_pin_;
    auto& ss_ = vwb.ss_;
    auto& pl_stage = vwb.pl_stage;
    auto& ple_stage = vwb.ple_stage;
    static constexpr auto gpu_copy_async = O::f_gpu_copy_async;
    static constexpr auto gpu_event_record = O::f_gpu_event_record;
    static constexpr auto gpu_graph_launch = O::f_gpu_graph_launch;
    static constexpr auto gpu_last_error = O::f_gpu_last_error;
    static constexpr auto gpu_stream_idle = O::f_gpu_stream_idle;
    const OnDevice on_device(device_);
    if (fl_active_) { err = "verify: a window is already in flight on this verifier"; return false; }
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    SessionState& ss = *ss_;
    if (pos0 + T > ss.qsa_states[ss.qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    if (exec_[T] == nullptr || commit_exec_ == nullptr || ev_done_ == nullptr) {
        err = "verify: pipelined window not prepared (capture_all)";
        return false;
    }
    const Clock::time_point t0 = Clock::now();
    last_batch_ = false;
    const bool staged = vd::prestaged_matches(pl_prestaged_, last_t_, T, last_pos0_, pos0, last_tokens_, tokens,
                                              ss.ple.ready() && ple_stage(), pl_prev_, ss.ple_prev);
    pl_prestaged_ = false;
    if (!staged && !pl_stage(T, tokens, pos0, ss.ple_prev, err)) return false;
    // the previous commit's words (h_commit_) are rewritten by this window's: wait for that graph here, before this
    // window is launched, never in pl_commit_async behind it (on the B70 that wait did not return while the window
    // waited for this thread)
    if (commit_live_) {
        WaitTarget ct;
        ct.event = ev_commit_;
        if (!vd::spin_event_done(wait_ops(ct), "verify: the previous commit: ", err)) return false;
        commit_live_ = false;
    }
    vd::reset_doorbells(h_seq_, h_flag_, h_flagA_, h_flagB_, false);   // the fence below orders them
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    fl_T_ = T;
    fl_k_ = 0;
    fl_total_ = (le_ - lb_) * G;
    fl_prof_ = prof_on_ && G == 1 && prof_pin_ != nullptr;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    ms_host += ms_since(t0);
    if (!gpu_graph_launch(exec_[T], cs_)) {
        err = std::string("verify: launch: ") + gpu_last_error();
        return false;
    }
    if (fl_prof_) gpu_copy_async(prof_pin_, prof_, prof_h_.size() * 8, cs_);
    if (!gpu_event_record(ev_done_, cs_)) { err = "verify: event record failed"; return false; }
    (void) gpu_stream_idle(cs_);
    fl_active_ = true;
    fl_since_ms_ = fl_flush_ms_ = fl_launch_ms_ = now_ms();
    return true;
}

// ---- Verifier::service
template <class O, class Bind>
inline int service(Bind& vwb, typename O::t_PoolMultiFn pool, void* user, std::string& err) {
    VWD_USE_OPS(O);
    auto& cur_layer_ = vwb.cur_layer_;
    auto& device_ = vwb.device_;
    auto& ev_done_ = vwb.ev_done_;
    auto& fl_T_ = vwb.fl_T_;
    auto& fl_active_ = vwb.fl_active_;
    auto& fl_flush_ms_ = vwb.fl_flush_ms_;
    auto& fl_k_ = vwb.fl_k_;
    auto& fl_since_ms_ = vwb.fl_since_ms_;
    auto& fl_total_ = vwb.fl_total_;
    auto& g_ = vwb.g_;
    auto& groups_ = vwb.groups_;
    auto& h_flagA_ = vwb.h_flagA_;
    auto& h_flagB_ = vwb.h_flagB_;
    auto& h_flag_ = vwb.h_flag_;
    auto& h_ids_ = vwb.h_ids_;
    auto& h_seq_ = vwb.h_seq_;
    auto& h_x_ = vwb.h_x_;
    auto& h_ymiss_ = vwb.h_ymiss_;
    auto& lb_ = vwb.lb_;
    auto& ms_pool = vwb.ms_pool;
    auto& ms_wait = vwb.ms_wait;
    auto& sink_ = vwb.sink_;
    auto& ss_ = vwb.ss_;
    auto& set_plan_slot = vwb.set_plan_slot;
    if (!fl_active_ || fl_k_ >= fl_total_) return 1;
    // Nothing rang yet and neither the dead-graph check nor the timeout below is due: return before the device switch
    // (upstream 6b392641).  The pipelined loop asks both stages' windows this millions of times a second while they
    // wait on their doorbells; upstream's host stalled inside one of those device switches with both stages waiting
    // on it.  The same answer as the loop below gives.  (A pipelined window always rings: always_publish_ keeps the
    // zero-doorbell graph off, see init.)
    if (*(volatile uint32_t*) h_seq_ < (uint32_t) (fl_k_ + 1)) {
        const double now = now_ms();
        if (now - fl_flush_ms_ <= 2.0 && now - fl_since_ms_ <= 20000.0) return 0;
    }
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    WaitTarget wtgt;
    wtgt.event = ev_done_;
    const vd::WaitOps wops = wait_ops(wtgt);
    const int T = fl_T_;
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    const int gtb[2] = {0, (T + 1) / 2}, gte[2] = {G == 2 ? (T + 1) / 2 : T, T};
    while (fl_k_ < fl_total_) {
        const int64_t l = lb_ + fl_k_ / G;
        const uint32_t want = (uint32_t) (fl_k_ + 1);
        if (*(volatile uint32_t*) h_seq_ < want)
            return vd::poll_layer_ms(h_seq_, want, l, now_ms(), fl_flush_ms_, fl_since_ms_, wops, err);
        const Clock::time_point b = Clock::now();
        ms_wait += now_ms() - fl_since_ms_;
        const int grp = (int) (fl_k_ % G);
        cur_layer_ = want - 1;
        set_plan_slot(grp);
        const int tb = gtb[grp], n = gte[grp] - gtb[grp];
        progress_at("verify window (pipelined): the CPU experts of layer", l);
        if (pool != nullptr)
            pool(user, h_x_ + (size_t) tb * g.n_embd, h_ids_ + (size_t) tb * ss.k, n, ss.k,
                 h_ymiss_ + (size_t) tb * ss.k * g.n_embd, l);
        progress_tick();
        vd::release_layer(sink_.counts, sink_.start, sink_.start2, h_flagA_, h_flagB_, h_flag_, want);
        ++fl_k_;
        ms_pool += ms_since(b);
        fl_since_ms_ = fl_flush_ms_ = now_ms();
    }
    return 1;
}

// ---- Verifier::pl_finish
template <class O, class Bind>
inline bool pl_finish(Bind& vwb, int32_t* out, std::string& err) {
    VWD_USE_OPS(O);
    auto& cs_ = vwb.cs_;
    auto& device_ = vwb.device_;
    auto& fl_T_ = vwb.fl_T_;
    auto& fl_active_ = vwb.fl_active_;
    auto& fl_prof_ = vwb.fl_prof_;
    auto& g_ = vwb.g_;
    auto& h_out_ = vwb.h_out_;
    auto& hand_out_ = vwb.hand_out_;
    auto& head_logits_ = vwb.head_logits_;
    auto& head_sampling_ = vwb.head_sampling_;
    auto& hist_d_ = vwb.hist_d_;
    auto& hist_len_ = vwb.hist_len_;
    auto& last_pos0_ = vwb.last_pos0_;
    auto& le_ = vwb.le_;
    auto& m_out_ = vwb.m_out_;
    auto& n_vocab_ = vwb.n_vocab_;
    auto& next_ = vwb.next_;
    auto& prof_pin_ = vwb.prof_pin_;
    auto& sampling_ = vwb.sampling_;
    auto& windows = vwb.windows;
    auto& accumulate_profile = vwb.accumulate_profile;
    auto& note_nonfinite = vwb.note_nonfinite;
    static constexpr auto gpu_stream_sync = O::f_gpu_stream_sync;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    fl_active_ = false;
    if (fl_prof_) accumulate_profile(prof_pin_);
    ++windows;
    const int T = fl_T_;
    if (le_ < g.n_layers) {   // an earlier stage: the hand-off is written
        // the caller launches the next stage's window of this parity only after it has finished the one before,
        // which read its rows
        if (next_ != nullptr) next_->rows(hand_out_, 0, T);
        return true;
    }
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    const bool ctx_on = sampling_.ctx_bias_mask != nullptr && sampling_.ctx_bias_scale != 0.0f && sampling_.ctx_prev_ja_mask != 0u;
    const bool bias_on = (sampling_.logit_bias != nullptr && sampling_.bias_scale != 0.0f) || ctx_on;
    if (head_sampling_ && (sampled || hist_d_ != nullptr || bias_on)) {   // run()'s host-side sampling, Philox(seed, pos0 + t)
        SamplerParams sp = sampling_;
        sp.counter = (uint64_t) last_pos0_;
        sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);
        if (!gpu_stream_sync(cs_)) {
            err = "verify: the head sampling failed";
            return false;
        }
    }
    if (out != nullptr)
        for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    note_nonfinite(T, nullptr);
    progress_beat();
    return true;
}

// ---- Verifier::pl_commit_async
template <class O, class Bind>
inline bool pl_commit_async(Bind& vwb, int n_keep, std::string& err) {
    VWD_USE_OPS(O);
    auto& commit_exec_ = vwb.commit_exec_;
    auto& commit_live_ = vwb.commit_live_;
    auto& cs_ = vwb.cs_;
    auto& device_ = vwb.device_;
    auto& ev_commit_ = vwb.ev_commit_;
    auto& h_commit_ = vwb.h_commit_;
    auto& last_pos0_ = vwb.last_pos0_;
    auto& last_t_ = vwb.last_t_;
    auto& last_tokens_ = vwb.last_tokens_;
    auto& max_t_ = vwb.max_t_;
    auto& ms_commit = vwb.ms_commit;
    auto& ss_ = vwb.ss_;
    auto& ple_stage = vwb.ple_stage;
    static constexpr auto gpu_event_record = O::f_gpu_event_record;
    static constexpr auto gpu_graph_launch = O::f_gpu_graph_launch;
    static constexpr auto gpu_last_error = O::f_gpu_last_error;
    const OnDevice on_device(device_);
    if (n_keep < 1 || n_keep > last_t_) { err = "verify: commit count out of range"; return false; }
    if (commit_exec_ == nullptr || ev_commit_ == nullptr) { err = "verify: pipelined commit not prepared"; return false; }
    const Clock::time_point t0 = Clock::now();
    if (commit_live_) {   // a replay (pl_launch waited for the one before): its graph reads the words below
        WaitTarget ct;
        ct.event = ev_commit_;
        if (!vd::spin_event_done(wait_ops(ct), "verify: the commit before: ", err)) return false;
    }
    bool no_graph = false;   // (a pipelined window never self-commits: always_publish_; the builder fences)
    if (!vp::build_commit_entries(n_keep, last_t_, last_pos0_, max_t_, false, true, false, h_commit_, no_graph, err)) return false;
    if (!gpu_graph_launch(commit_exec_, cs_)) {
        err = std::string("verify: commit launch: ") + gpu_last_error();
        return false;
    }
    if (!gpu_event_record(ev_commit_, cs_)) { err = "verify: event record failed"; return false; }
    commit_live_ = true;
    if (ple_stage()) vp::advance_ple_prev(ss_->ple_prev, last_tokens_, n_keep);
    ms_commit += ms_since(t0);
    return true;
}

#undef VWD_DBG
#undef VWD_USE_OPS

}  // namespace archi_own::verify_window_driver_b70
