// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
//
// engine_q4/core/layer_q4.cpp - Wave 5a: dedicated Q4 (Qwen4-35B-A3B) layer orchestration facade.
// Decoupled from engine/core/layer.cpp (which stays 0-line modified for architec.exe SPIR-V invariance).
// Enables D1-2 (native_qsa_rms_norm_rope fusion in QSA single-token path) via LeOps without touching mainline files.

#include "archi/core/layer.hpp"
#include "runtime/core_adapters_m19_b70.hpp"
#include "runtime/generate_m17_b70.hpp"
#include "runtime/layer_layout_b70.hpp"
#include "runtime/layer_driver_b70.hpp"
#include "runtime/layer_exec_driver_b70.hpp"
#include "runtime/mls_ext_b70.hpp"
#include "archi/kernels/mrope.hpp"
#include "archi/core/native_dense.hpp"
#include "archi/core/native_head.hpp"
#include "archi/kernels/bf16_bits.hpp"
#include "archi/kernels/bf16_gemv.hpp"
#include "archi/kernels/elementwise.hpp"
#include "archi/kernels/gdn.hpp"
#include "archi/kernels/qsa.hpp"
#include "archi/kernels/kv_q4.hpp"
#include "archi/kernels/kv_q8.hpp"
#include "archi/kernels/quantize_act.hpp"
#include "archi/kernels/rope.hpp"
#include "archi/kernels/router_top10.hpp"
#include "archi/kernels/s2_gemv_q8.hpp"
#include "archi/kernels/s_gemv.hpp"
#include "archi/kernels/shared_expert.hpp"
#include "archi/kernels/native_mmvq.hpp"
#include "archi/kernels/native_moe.hpp"
#include "archi/kernels/native_gdn.hpp"
#include "archi/kernels/native_gdn_preprocess.hpp"
#include "archi/kernels/native_router.hpp"
#include "archi/kernels/native_qsa.hpp"
#include "archi/kernels/native_qsa_indexer.hpp"
#include "archi/kernels/native_rope.hpp"
#include "archi/kernels/native_flash_attn.hpp"
#include "archi/kernels/fused_gr.hpp"
#include "archi/kernels/cvec.hpp"
#include "archi/kernels/qsa_decode_attn.hpp"
#include "archi/kernels/fused_gdn.hpp"
#include "archi/kernels/qsa_select.hpp"
#include "archi/core/gpu.hpp"
#include <string>
#include <utility>

namespace archi::core {
namespace {
namespace ll = archi_own::layer_layout_b70;
namespace ld = archi_own::layer_driver_b70;
namespace led = archi_own::layer_exec_driver_b70;
namespace mls = archi_own::mls_ext_b70;

mls::LayerRuntimeFlags g_flags;
ld::StageTimer g_st;

ld::ElasticPoolRegistry& elastic_registry() {
    static auto* reg = new ld::ElasticPoolRegistry();
    return *reg;
}

inline ll::LayerGeometry to_ll_geom(const ModelGeometry& g) { return mls::to_ll_geom<ll::LayerGeometry>(g); }
inline ll::QsaLayoutShapes to_ll_qsa_shapes(const archi::kernels::QsaShapes& s) { return mls::to_ll_qsa_shapes<ll::QsaLayoutShapes>(s); }
inline archi::kernels::QsaShapes from_ll_qsa_shapes(const ll::QsaLayoutShapes& s) {
    return mls::from_ll_qsa_shapes<archi::kernels::QsaShapes>(s, [] { return archi::kernels::qsa_real_shapes(); });
}
inline archi::kernels::QsaShapes qsa_shapes(const ModelGeometry& g) {
    return mls::shapes_of(g, [] { return archi::kernels::qsa_real_shapes(); });
}

struct LayerTraits {
    static constexpr auto k_topk_max_cells = archi::kernels::kTopkMaxCells;
    static constexpr auto k_kv_q8_group = archi::kernels::KV_Q8_GROUP;
    static uint64_t q8k_bytes(int64_t n) { return mls::q8k_bytes_for(n, led::Q8K_ELEMS_PER_BLOCK, led::Q8K_BYTES_PER_BLOCK); }
    static uint64_t gr_workspace_bytes(int64_t n_embd, int64_t hc, int64_t hc_lr) {
        return static_cast<uint64_t>(archi::kernels::gr_workspace_bytes(archi::kernels::GrShapes{n_embd, hc, hc_lr}));
    }
    static archi::kernels::QsaShapes qsa_real_shapes() { return archi::kernels::qsa_real_shapes(); }
    ARCHI_FWD_EACH(, archi::kernels, shared_expert_scratch_bytes, qsa_selection_width,
                   qsa_decode_attn_scratch_floats, kv_stream_map_bytes, kv_q4_bytes_per_head,
                   kv_q4_bytes_per_cell, kv_q8_bytes_per_cell, qsa_step_bytes)
    ARCHI_FWD(vmm_granularity, archi::core::vmm_granularity)
    ARCHI_FWD_EACH(gpu_, archi::gpu, memset, device_sync, last_error)
    ARCHI_FWD_EACH(, archi::gpu, event_create, event_record, event_elapsed_ms, alloc_host, device_pointer)
    static void free_host(void* p) { archi::gpu::free(p); }
};

inline ll::BufferKernelOps make_ll_buf_ops() { return mls::build_ll_buf_ops<ll::BufferKernelOps, LayerTraits>(); }
inline ll::QsaKernelOps make_ll_qsa_ops() { return mls::build_ll_qsa_ops<ll::QsaKernelOps, ll::QsaLayoutShapes, archi::kernels::QsaShapes, LayerTraits>(); }
inline ld::ElasticVmmOps<archi::core::VmmChunk> make_vmm_ops() { return mls::build_vmm_ops<ld::ElasticVmmOps<archi::core::VmmChunk>, archi::core::VmmRange, archi::core::VmmChunk, LayerTraits>(); }
inline ld::StageTimerOps make_stage_timer_ops() { return mls::build_stage_timer_ops<ld::StageTimerOps, archi::gpu::Event, LayerTraits>(); }
inline ld::DoorbellAllocOps make_doorbell_ops() { return mls::build_doorbell_ops<ld::DoorbellAllocOps, LayerTraits>(); }
inline ld::QsaKvRuntimeConfig current_kv_runtime_cfg() { return g_flags.current_kv_runtime_cfg<ld::QsaKvRuntimeConfig>(elastic_registry()); }
void st_begin(int64_t layer, int slot, void* stream) { g_st.mark_begin(layer, slot, stream, make_stage_timer_ops()); }
void st_end(int64_t layer, int slot, void* stream) { g_st.mark_end(layer, slot, stream, make_stage_timer_ops()); }

struct LeOps {
    using WeightRef = archi::core::WeightRef; using WeightTable = archi::core::WeightTable; using ModelGeometry = archi::core::ModelGeometry; using GdnBuffers = archi::core::GdnBuffers;
    using QsaState = archi::core::QsaState; using QsaBuffers = archi::core::QsaBuffers; using MoEBuffers = archi::core::MoEBuffers; using BlockBuffers = archi::core::BlockBuffers;
    using Doorbell = archi::core::Doorbell; using PleRun = archi::core::PleRun; using WeightKind = archi::core::WeightKind; using LayerView = archi::core::LayerView;
    using NativeEmbed = archi::core::NativeEmbed; using SForm = archi::kernels::SForm; using GdnShapes = archi::kernels::GdnShapes; using QsaShapes = archi::kernels::QsaShapes;
    using QsaIndexerBuffers = archi::kernels::QsaIndexerBuffers; using KvHostPools = archi::kernels::KvHostPools; using QsaAttnPools = archi::kernels::QsaAttnPools;
    using NativeSharedWeights = archi::kernels::NativeSharedWeights; using GrShapes = archi::kernels::GrShapes; using FusedGrArgs = archi::kernels::FusedGrArgs;
    using PleOut = archi::kernels::PleOut; using KvStreamMap = archi::kernels::KvStreamMap; using gpu_Stream = archi::gpu::Stream; using k_Codebook = archi::kernels::Codebook;
    static constexpr auto k_KV_Q8_GROUP = archi::kernels::KV_Q8_GROUP; static constexpr auto k_NG_HC_DIM = archi::kernels::NG_HC_DIM;
    static constexpr auto k_NG_N_EMBD = archi::kernels::NG_N_EMBD; static constexpr auto k_PLE_N_HEADS = archi::kernels::PLE_N_HEADS;
    static constexpr auto k_kKvCtlInts = archi::kernels::kKvCtlInts; static constexpr auto k_kStepCount = archi::kernels::kStepCount;
    static constexpr auto k_kStepPos = archi::kernels::kStepPos; static constexpr auto k_kTopkMaxCells = archi::kernels::kTopkMaxCells;
    static inline auto& g_fast_attn = g_flags.fast_attn; static inline auto& g_fast_select = g_flags.fast_select;
    static inline auto& g_fused_gdn = g_flags.fused_gdn; static inline auto& g_fused_gr = g_flags.fused_gr;
    static inline auto& g_kv_host_bytes = g_flags.kv_host_bytes; static inline auto& g_publish_kernel = g_flags.publish_kernel;
    static inline auto& g_shared_early = g_flags.shared_early; static inline auto& native_bf16_projections = g_flags.native_bf16_projections;
    static inline auto& native_flash_attn_short = g_flags.native_flash_attn_short;
    ARCHI_FWD_EACH(core_, archi::core, hc_bf16_view, is_qsa_layer, native_embed, qsa_attn_pools, qsa_kv_format, qsa_kv_resolve)
    ARCHI_FWD_EACH(, archi::core, current_kv_runtime_cfg, elastic_registry, from_ll_qsa_shapes, make_ll_qsa_ops, make_vmm_ops, qsa_shapes, st_begin, st_end, to_ll_geom, to_ll_qsa_shapes)
    ARCHI_FWD_EACH(gpu_, archi::gpu, alloc_host, copy, copy2d_async, copy_async, device_pointer, device_sync, memset_async)
    ARCHI_FWD_EACH(k_, archi::kernels, bf16_gemv, bf16_gemv_fp32_mmvf, bf16_gemv_split, build_rope_table, copy_i32_from_mapped, cvec, cvec_apply, doorbell_publish, doorbell_ring, embedding_gather, f32_to_bf16_bulk, fused_gdn_ab)
    ARCHI_FWD_EACH(k_, archi::kernels, cvec_apply_branch)
    ARCHI_FWD_EACH(k_, archi::kernels, fused_gdn_conv_l2, fused_gdn_step_norm, fused_gr_read, fused_gr_supported, fwht256_inplace_cuda, gdn_beta_gate, gdn_conv_step, gdn_gate, gdn_l2_norm, gdn_out_norm, gdn_step, gr_read)
    ARCHI_FWD_EACH(k_, archi::kernels, gr_write, indexer_key_append, kv_append_q4_step, kv_append_q8_step, kv_append_step, kv_block_bytes, kv_gather_q4_step, kv_gather_q8_step, kv_gather_step, kv_hybrid_k_half, kv_hybrid_v_half, kv_q4_bytes_per_head)
    ARCHI_FWD_EACH(k_, archi::kernels, kv_ring_table, kv_stream_reset, moe_combine, native_flash_attn_short_step, native_gdn_beta_gate, native_gdn_conv_silu, native_gdn_enabled, native_gdn_gate, native_gdn_l2_norm, native_gdn_out_norm, native_gdn_step, native_mmvq)
    ARCHI_FWD_EACH(k_, archi::kernels, native_moe_combine, native_moe_combine_enabled, native_qsa_enabled, native_qsa_gate_apply, native_qsa_indexer_append, native_qsa_indexer_enabled, native_qsa_rms_norm_weighted, native_quantize_q8_1, native_rope_apply, native_rope_enabled, native_router_enabled, native_router_top10)
    ARCHI_FWD_EACH(k_, archi::kernels, native_norm_rope_usable, native_qsa_rms_norm_rope)
    ARCHI_FWD_EACH(k_, archi::kernels, ngram_rows, ple_block, ple_block_scratch_bytes, ple_history_advance, qsa_attend_step, qsa_block_scores, qsa_block_topk, qsa_decode_attn_step, qsa_gate_apply_f32, qsa_index_step, qsa_real_shapes, qsa_selection_width)
    ARCHI_FWD_EACH(k_, archi::kernels, qsa_step_bytes, qsa_step_fill, quantize_q8_0, quantize_q8_K, rms_norm_weighted, rope_neox_apply, rope_scaling, rope_table_set, router_top10, s2_gemv_q8, s_gemv_q8_0_split, s_gemv_q8k_split)
    ARCHI_FWD_EACH(k_, archi::kernels, scale_inplace, shared_expert, silu_inplace, topk_512_step)
};

}

void layer_set_native_bf16(bool enabled) { g_flags.set_native_bf16(enabled); }
void layer_set_native_flash_attn_short(bool enabled) { g_flags.set_native_flash_attn_short(enabled); }
void qsa_set_kv_int8(bool enabled) { g_flags.set_kv_int8(enabled); }
void qsa_set_kv_int8_rotate(bool enabled) { g_flags.set_kv_int8_rotate(enabled); }
bool qsa_kv_int8() { return g_flags.kv_int8; }
void qsa_set_kv_q4(bool enabled) { g_flags.set_kv_q4(enabled); }
bool qsa_kv_q4() { return g_flags.kv_q4; }
void qsa_set_kv_hybrid(bool enabled) { g_flags.set_kv_hybrid(enabled); }
bool qsa_kv_hybrid() { return g_flags.kv_hybrid; }
void qsa_set_kv_resident(int64_t cells) { g_flags.set_kv_resident(cells); }
int64_t qsa_kv_resident() { return g_flags.kv_resident; }
int64_t qsa_kv_resident_min() { return mls::LayerRuntimeFlags::kv_resident_min(); }
uint64_t qsa_kv_host_bytes() { return g_flags.kv_host_bytes; }
void layer_set_publish_kernel(bool enabled) { g_flags.set_publish_kernel(enabled); }
void layer_set_fused_gdn(bool enabled) { g_flags.set_fused_gdn(enabled); }
void layer_set_fast_select(bool enabled) { g_flags.set_fast_select(enabled); }
void layer_set_fast_attn(bool enabled) { g_flags.set_fast_attn(enabled); }
void layer_set_fused_gr(bool enabled) { g_flags.set_fused_gr(enabled); }
bool layer_fused_gr() { return g_flags.fused_gr; }
void layer_set_shared_early(bool enabled) { g_flags.set_shared_early(enabled); }
bool layer_shared_early() { return g_flags.shared_early; }
uint64_t dump_stride_floats(const ModelGeometry& g) { return ld::dump_stride_floats(to_ll_geom(g)); }

uint64_t gdn_buffers_bytes(const ModelGeometry& g) { return ll::compute_gdn_buffers_layout(to_ll_geom(g), make_ll_buf_ops()).total_bytes; }
uint64_t gdn_buffers_init(const ModelGeometry& g, void* base, GdnBuffers& b) { return ld::bind_gdn_buffers(to_ll_geom(g), base, b, make_ll_buf_ops()); }
void gdn_buffers_zero_state(const GdnBuffers& b, const ModelGeometry& g, void* stream) {
    mls::gdn_buffers_zero_state(b, g, stream, [](void* d, int v, size_t n, void* s) { archi::gpu::memset_async(d, v, n, s); });
}
bool gdn_layer(const WeightTable& tables, const ModelGeometry& g, int64_t layer, const GdnBuffers& b, const float* mixed, float* out, void* stream, std::string& err) { return led::gdn_layer<LeOps>(tables, g, layer, b, mixed, out, stream, err); }

uint64_t moe_buffers_bytes(const ModelGeometry& g, int64_t k) { return ll::compute_moe_buffers_layout(to_ll_geom(g), k, make_ll_buf_ops()).total_bytes; }
uint64_t moe_buffers_init(const ModelGeometry& g, int64_t k, void* base, MoEBuffers& b) { return ld::bind_moe_buffers(to_ll_geom(g), k, base, b, make_ll_buf_ops()); }
bool moe_route(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b, const float* x, void* stream, std::string& err, const Doorbell* db) { return led::moe_route<LeOps>(tables, g, layer, k, b, x, stream, err, db); }
bool moe_shared(const WeightTable& tables, const ModelGeometry& g, int64_t layer, const MoEBuffers& b, const float* x, void* stream, std::string& err) { return led::moe_shared<LeOps>(tables, g, layer, b, x, stream, err); }
bool moe_combine_parts(const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b, const float* parts, float* out, void* stream, std::string& err) { return led::moe_combine_parts<LeOps>(g, layer, k, b, parts, out, stream, err); }
bool moe_finish(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b, const float* x, const float* parts, float* out, void* stream, std::string& err) { return led::moe_finish<LeOps>(tables, g, layer, k, b, x, parts, out, stream, err); }
bool moe_layer(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b, const float* x, const float* parts, float* out, void* stream, std::string& err, const Doorbell* db) { return led::moe_layer<LeOps>(tables, g, layer, k, b, x, parts, out, stream, err, db); }
bool layer_verify_compatible(std::string& why) { return led::layer_verify_compatible<LeOps>(why); }

void qsa_set_kv_elastic(bool enabled, int64_t init_cells) { mls::set_kv_elastic(elastic_registry(), enabled, init_cells, archi::core::vmm_available()); }
bool qsa_kv_elastic() { return elastic_registry().enabled; }
int64_t qsa_kv_elastic_cells() { return ld::elastic_registry_cells(elastic_registry(), make_vmm_ops()); }
int64_t qsa_kv_elastic_need(int64_t cells) { return ld::elastic_registry_need(elastic_registry(), cells, make_vmm_ops()); }
bool qsa_kv_elastic_grow(int64_t cells, const std::function<VmmChunk()>& take) { return ld::elastic_registry_grow(elastic_registry(), cells, take, make_vmm_ops()); }
int64_t qsa_kv_elastic_shrink(int64_t cells, const std::function<void(VmmChunk)>& give) { return ld::elastic_registry_shrink(elastic_registry(), cells, give, make_vmm_ops()); }
uint64_t qsa_kv_elastic_mapped_bytes() { return ld::elastic_registry_mapped_bytes(elastic_registry(), make_vmm_ops()); }
uint64_t qsa_kv_elastic_full_bytes() { return ld::elastic_registry_full_bytes(elastic_registry(), make_vmm_ops()); }
uint64_t qsa_state_bytes(const ModelGeometry& g, int64_t max_cells, bool with_rope, int64_t ring_cells) {
    return ld::qsa_state_bytes_host(to_ll_geom(g), max_cells, with_rope, ring_cells, to_ll_qsa_shapes(archi::kernels::qsa_real_shapes()), current_kv_runtime_cfg(), make_ll_qsa_ops());
}
uint64_t qsa_state_init(const ModelGeometry& g, int64_t max_cells, void* base, QsaState& st, const QsaState* share_rope, int64_t ring_cells, bool sync) { return led::qsa_state_init<LeOps>(g, max_cells, base, st, share_rope, ring_cells, sync); }
void qsa_state_zero(const QsaState& st, const ModelGeometry& g, void* stream) { return led::qsa_state_zero<LeOps>(st, g, stream); }
archi::kernels::QsaAttnPools qsa_attn_pools(const QsaState& st) { return ld::bind_qsa_attn_pools<QsaState, archi::kernels::QsaAttnPools>(st); }
void qsa_kv_resolve(const QsaState& st, const ModelGeometry& g, const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, void* stream) {
    mls::qsa_kv_resolve(st, g, ids, steps, n_q, cap, stream, qsa_attn_pools, qsa_kv_format, qsa_shapes,
                        [](auto&&... a) { archi::kernels::kv_stream_resolve(std::forward<decltype(a)>(a)...); });
}
uint64_t qsa_buffers_bytes(const ModelGeometry& g, int64_t max_cells) { return ll::compute_qsa_buffers_layout(to_ll_geom(g), max_cells, to_ll_qsa_shapes(archi::kernels::qsa_real_shapes()), make_ll_qsa_ops()).alloc_bytes; }
uint64_t qsa_buffers_init(const ModelGeometry& g, int64_t max_cells, void* base, QsaBuffers& b) { return ld::bind_qsa_buffers(to_ll_geom(g), max_cells, base, b, to_ll_qsa_shapes(archi::kernels::qsa_real_shapes()), make_ll_qsa_ops()); }

bool stage_timing_enable() { return g_st.enable(make_stage_timer_ops()); }
void stage_timing_name(int slot, const char* name) { g_st.set_name(slot, name); }
void stage_mark_begin(int64_t layer, int slot, void* stream) { st_begin(layer, slot, stream); }
void stage_mark_end(int64_t layer, int slot, void* stream) { st_end(layer, slot, stream); }
void stage_timing_report(int64_t n_layers) { g_st.report(n_layers, make_stage_timer_ops()); }

bool qsa_layer(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t pos, int32_t pos_base, const QsaState& st, const QsaBuffers& b, const float* x, float* out, void* stream, std::string& err, float* dump) { return led::qsa_layer<LeOps>(tables, g, layer, pos, pos_base, st, b, x, out, stream, err, dump); }

uint64_t doorbell_init(const ModelGeometry& g, int64_t k, Doorbell& db) { return ld::doorbell_init_host(g.n_embd, k, db, make_doorbell_ops()); }
void doorbell_free(Doorbell& db) { ld::doorbell_free_host(db, make_doorbell_ops()); }
void doorbell_reset(const Doorbell& db) { ld::doorbell_reset_host(db); }

bool embed_row(const WeightTable& tables, const ModelGeometry& g, int64_t token, float* out_dev, void* stream, std::string& err) { return led::embed_row<LeOps>(tables, g, token, out_dev, stream, err); }
bool lm_head_mix(const WeightTable& tables, const ModelGeometry& g, const BlockBuffers& bb, void* stream, std::string& err) { return led::lm_head_mix<LeOps>(tables, g, bb, stream, err); }
bool lm_head(const WeightTable& tables, const ModelGeometry& g, const BlockBuffers& bb, float* logits, void* stream, std::string& err) { return led::lm_head<LeOps>(tables, g, bb, logits, stream, err); }

uint64_t block_buffers_bytes(const ModelGeometry& g) { return ll::compute_block_buffers_layout(to_ll_geom(g), make_ll_buf_ops()).alloc_bytes; }
uint64_t block_buffers_init(const ModelGeometry& g, void* base, BlockBuffers& b) {
    const archi::kernels::GrShapes s{g.n_embd, g.hc, g.hc_lr};
    return ld::bind_block_buffers(to_ll_geom(g), base, b, make_ll_buf_ops(),
                                  [&](void* ws_ptr, archi::kernels::GrWorkspace& gr) { archi::kernels::gr_workspace_init(s, ws_ptr, gr); });
}
bool block_layer_pre(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t pos, int32_t pos_base, const GdnBuffers& gb, const QsaState& qst, const QsaBuffers& qb, const MoEBuffers& mb, int64_t k, const BlockBuffers& bb, void* stream, std::string& err, const Doorbell* db, const PleRun* ple, int half, int stage_prefix) { return led::block_layer_pre<LeOps>(tables, g, layer, pos, pos_base, gb, qst, qb, mb, k, bb, stream, err, db, ple, half, stage_prefix); }
bool ple_issue_token(const PleRun& p, std::string& err) { return led::ple_issue_token<LeOps>(p, err); }
bool ple_finish_token(const PleRun& p, void* stream, std::string& err) { return led::ple_finish_token<LeOps>(p, stream, err); }
bool ple_stage_token(const PleRun& p, void* stream, std::string& err) { return led::ple_stage_token<LeOps>(p, stream, err); }
uint64_t ple_run_scratch_bytes() { return led::ple_run_scratch_bytes<LeOps>(); }
bool block_layer_post(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& mb, const BlockBuffers& bb, const float* parts, void* stream, std::string& err) { return led::block_layer_post<LeOps>(tables, g, layer, k, mb, bb, parts, stream, err); }
bool block_layer(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t pos, int32_t pos_base, const GdnBuffers& gb, const QsaState& qst, const QsaBuffers& qb, const MoEBuffers& mb, int64_t k, const BlockBuffers& bb, const float* parts, void* stream, std::string& err, const Doorbell* db, const PleRun* ple) { return led::block_layer<LeOps>(tables, g, layer, pos, pos_base, gb, qst, qb, mb, k, bb, parts, stream, err, db, ple); }

}
