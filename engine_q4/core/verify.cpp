// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
//
// Q4 derivative of engine/core/verify.cpp (Wave 3c Track A): identical except for the per-slot Language Guard / penalty state
// (init_slots, ~Verifier, set_slot_*, sample_rows) declared in include_q4/archi/core/verify.hpp.  engine/core/verify.cpp is untouched.

#include "archi/core/verify.hpp"
#include "runtime/env_b70.hpp"

#include <algorithm>
#include <cmath>
#include <atomic>
#include <cstring>
#include <new>

#include "archi/core/native_head.hpp"
#include "archi/core/on_device.hpp"
#include "archi/core/runtime.hpp"
#include "runtime/verify_m20_b70.hpp"
#include "archi/kernels/iq_kernels.hpp"
#include "archi/kernels/cpu/expert_layout.hpp"
#include "archi/kernels/cpu/hadamard.hpp"
#include "archi/kernels/bf16_gemv.hpp"
#include "archi/kernels/native_router.hpp"
#include "archi/kernels/native_moe.hpp"
#include "archi/kernels/cpu/expert.hpp"
#include "archi/kernels/elementwise.hpp"
#include "archi/kernels/fused_gr.hpp"
#include "archi/kernels/cvec.hpp"
#include "archi/kernels/gr.hpp"
#include "archi/kernels/kv_q4.hpp"
#include "archi/kernels/kv_q8.hpp"
#include "archi/kernels/native_mmvq.hpp"
#include "archi/kernels/native_qsa.hpp"
#include "archi/kernels/native_qsa_indexer.hpp"
#include "archi/kernels/native_rope.hpp"
#include "archi/kernels/ngram.hpp"
#include "archi/kernels/ple.hpp"
#include "archi/kernels/native_ple_postops.hpp"
#include "archi/kernels/qsa.hpp"
#include "archi/kernels/qsa_decode_attn.hpp"
#include "archi/kernels/qsa_select.hpp"
#include "archi/kernels/quantize_act.hpp"
#include "archi/kernels/rope.hpp"
#include "archi/kernels/s2_expert_grouped.hpp"
#include "archi/kernels/sampler.hpp"
#include "archi/core/progress.hpp"
#include "archi/core/wintrace.hpp"
#include "archi/kernels/shared_expert.hpp"
#include "archi/kernels/verify_kernels.hpp"
#include "archi/kernels/loop_bridge_q4.hpp"

namespace vp = archi_own::verify_planner_b70;
namespace vd = archi_own::verify_driver_b70;
namespace ve = archi_own::verify_ext_b70;
namespace vl = archi_own::verify_lifecycle_b70;
namespace v8 = archi_own::verify_m18_b70;
namespace v19 = archi_own::verify_m19_b70;
namespace v20 = archi_own::verify_m20_b70;

namespace archi::core {
namespace {

constexpr float EPS = 1e-6f;
using Clock = v19::Clock;
double ms_since(Clock::time_point t) { return v19::ms_since(t); }
const bool g_dbg = archi::env::get("ARCHI_VERIFY_DEBUG") != nullptr;
ARCHI_ENV_CACHED(bool, skip_empty_pcie_env, vp::parse_skip_empty_pcie_env, "ARCHI_VERIFY_SKIP_EMPTY_PCIE")
ARCHI_ENV_CACHED(int, m6_wait_fuse_env, vp::parse_m6_wait_fuse_env, "ARCHI_M6_WAIT_FUSE")
ARCHI_ENV_CACHED(bool, one_token_self_commit, vp::parse_one_token_self_commit_env, "ARCHI_ONE_TOKEN_COMMIT")
ARCHI_ENV_CACHED(bool, head_mix_multi_enabled, vp::parse_head_mix_multi_env, "ARCHI_HEAD_MIX_MULTI")
ARCHI_ENV_CACHED(bool, no_batch_kv, vp::parse_no_batch_kv_env, "ARCHI_NO_BATCH_KV_STEP")

struct GpuApi {
    ARCHI_FWD_EACH(, archi::gpu, alloc_device, alloc_host, device_pointer, free, copy, graph_launch,
                   stream_sync, event_record, last_error, stream_destroy, graph_destroy, event_destroy)
    ARCHI_FWD_EACH(, archi::gpu, event_create, memset, device_sync)
};
using GpuCommonOps = v19::VerifyGpuOpsBase<GpuApi, OnDevice, archi::gpu::Stream, archi::gpu::Event, archi::gpu::Graph>;
using RouteResidentOps = v19::RouteResidentOpsT<GpuCommonOps>;
using VerOps = v20::OwnerOpsT<GpuCommonOps, Verifier>;
using CVerOps = v20::OwnerOpsT<GpuCommonOps, const Verifier>;

struct RouteResidentCfg : vp::RouteResidentConfig {
    std::mutex mu;
    std::map<int, unsigned long long*> blocks;
    unsigned long long* stats_on(int dev);
};
RouteResidentCfg& route_resident_cfg() {
    static RouteResidentCfg c;
    static const bool parsed = [] { static_cast<vp::RouteResidentConfig&>(c) = vp::parse_route_resident_env(); return true; }();
    (void) parsed;
    return c;
}
unsigned long long* RouteResidentCfg::stats_on(int dev) {
    return ve::route_resident_stats_on(
        *this, dev, [] { ve::route_resident_dump_stats(route_resident_cfg(), RouteResidentOps{}); }, RouteResidentOps{});
}

bool mapped(size_t bytes, void** h, void** d) { return v8::mapped_zeroed(bytes, h, d, GpuCommonOps{}); }
archi::kernels::QsaShapes shapes_of(const ModelGeometry& g) {
    archi::kernels::QsaShapes s = archi::kernels::qsa_real_shapes();
    v8::apply_qsa_geometry(s, g);
    return s;
}
vp::VerifyGeometry verify_geometry(const ModelGeometry& g, int64_t n_vocab) { return v8::geometry_of<vp::VerifyGeometry>(g, n_vocab); }
vd::StreamState to_state(archi::gpu::Status st) { return v8::map_status<vd::StreamState>(st, archi::gpu::Status::Done, archi::gpu::Status::Failed); }
ve::PollState to_poll(archi::gpu::Status st) { return v8::map_status<ve::PollState>(st, archi::gpu::Status::Done, archi::gpu::Status::Failed); }

using WaitTarget = v19::WaitTargetT<archi::gpu::Stream, archi::gpu::Event>;
vd::WaitOps wait_ops(WaitTarget& t) {
    vd::WaitOps o;
    o.state = [](void* c) {
        const auto* w = static_cast<const WaitTarget*>(c);
        return to_state(w->event != nullptr ? archi::gpu::event_status(w->event) : archi::gpu::stream_status(w->stream));
    };
    o.last_error = [](void*) { return archi::gpu::last_error(); };
    o.ctx = &t;
    return o;
}

using StageCtx = v19::StageCtxT<archi::kernels::QsaShapes, SessionState, Verifier>;
vp::StageKernelOps stage_ops(StageCtx& c) {
    vp::StageKernelOps o;
    o.qsa_step_fill = [](int32_t* dst, int64_t pos, void* x) {
        archi::kernels::qsa_step_fill(dst, pos, *static_cast<StageCtx*>(x)->shapes);
    };
    o.ngram_rows = [](const int32_t* tokens, const int32_t* prev, int n, uint32_t* out, void* x) {
        archi::kernels::ngram_rows(tokens, prev, n, static_cast<StageCtx*>(x)->ss->ple.consts, out);
    };
    o.ple_gather_batch = [](const uint32_t* rows, size_t n, float* dst, std::string& err, void* x) {
        return static_cast<StageCtx*>(x)->ss->ple.table->gather_batch(rows, n, dst, err);
    };
    o.ctx = &c;
    return o;
}

const WeightRef* need(const LayerView& v, const char* suffix, std::string& err) { return v8::need_weight(v, suffix, err); }
bool native_of(const WeightRef* w, const std::string& name, std::string& err) { return v8::native_ok(w, name, err); }

std::atomic<const Verifier*> g_diag_verifier{nullptr};
void diag_active_verifier(std::FILE* f) { v20::cg::with_ptr(g_diag_verifier.load(), [f](const Verifier* v) { v->diag(f); }); }

ARCHI_ENV_CACHED_REF(vp::NanInjectConfig, nan_inject_cfg, vp::parse_nan_inject_list, "ARCHI_NAN_INJECT")
std::atomic<long long> g_nf_windows{0};
bool g_commit_async = false;

}

namespace vwo {
using namespace archi::kernels;
struct Ops {
    static inline const bool& g_dbg = ::archi::core::g_dbg;
    ARCHI_VWO_F(core_current_device, archi::core::current_device)
    ARCHI_VWO_T(gpu_Graph, archi::gpu::Graph)
    ARCHI_VWO_T(gpu_Status, archi::gpu::Status)
    ARCHI_VWO_T(gpu_Stream, archi::gpu::Stream)
    ARCHI_FE_EACH(ARCHI_VWO_FS, gpu_, archi::gpu, abandon_capture, alloc_device, begin_capture, copy, copy2d_async, copy_async)
    ARCHI_FE_EACH(ARCHI_VWO_FS, gpu_, archi::gpu, device_name, end_capture, event_create, event_record, graph_destroy, graph_launch)
    ARCHI_FE_EACH(ARCHI_VWO_FS, gpu_, archi::gpu, graph_nodes, last_error, mem_info, memset, stream_create, stream_fork)
    ARCHI_FE_EACH(ARCHI_VWO_FS, gpu_, archi::gpu, stream_idle, stream_join, stream_status, stream_sync)
    ARCHI_VWO_C(k_NG_HC_DIM, archi::kernels::NG_HC_DIM)
    ARCHI_VWO_C(k_NG_HIST, archi::kernels::NG_HIST)
    ARCHI_VWO_C(k_PLE_N_HEADS, archi::kernels::PLE_N_HEADS)
    ARCHI_VWO_T(k_QsaShapes, archi::kernels::QsaShapes)
    ARCHI_FE_EACH(ARCHI_VWO_FS, k_, archi::kernels, doorbell_visible, fused_gr_supported, gpu_stamp_available, graph_branch_pays, hadamard_device_signs)
    ARCHI_VWO_C(k_kNonfiniteBlocks, archi::kernels::kNonfiniteBlocks)
    ARCHI_VWO_C(k_kStepCount, archi::kernels::kStepCount)
    ARCHI_VWO_C(k_kTopkMaxCells, archi::kernels::kTopkMaxCells)
    ARCHI_VWO_C(k_kVerifyMaxT, archi::kernels::kVerifyMaxT)
    ARCHI_FE_EACH(ARCHI_VWO_FS, k_, archi::kernels, logits_nonfinite_rows, moe_hit_grouped_scratch_bytes, native_expert_scratch_bytes, native_q8_1_bytes, qsa_decode_attn_scratch_floats, qsa_selection_width)
    ARCHI_FE_EACH(ARCHI_VWO_FS, k_, archi::kernels, sample_greedy_nonfinite)
    ARCHI_VWO_C(kcpu_MAXT, archi::kernels::cpu::MAXT)
    ARCHI_FE_EACH(ARCHI_VWO_FS, kcpu_, archi::kernels::cpu, expert_layout, hadamard_signs)
    static auto* f_ver_caps() { return &archi::core::wintrace::g_ver_caps; }
    static void f_register_diag(const archi::core::Verifier* v) { g_diag_verifier.store(v); archi::core::diag_verify_fn().store(&diag_active_verifier); }
    ARCHI_VWO_T(WeightTable, archi::core::WeightTable) ARCHI_VWO_T(WeightRef, archi::core::WeightRef) ARCHI_VWO_T(ModelGeometry, archi::core::ModelGeometry)
    ARCHI_VWO_T(SessionState, archi::core::SessionState) ARCHI_VWO_T(VerifyHits, archi::core::VerifyHits) ARCHI_VWO_T(NativeHead, archi::core::NativeHead)
    ARCHI_VWO_T(PoolMultiFn, archi::core::PoolMultiFn) ARCHI_VWO_T(LayerView, archi::core::LayerView) ARCHI_VWO_T(OnDevice, archi::core::OnDevice)
    ARCHI_VWO_T(QsaState, archi::core::QsaState) ARCHI_VWO_T(WaitTarget, archi::core::WaitTarget) ARCHI_VWO_T(StageCtx, archi::core::StageCtx)
    ARCHI_VWO_T(Clock, archi::core::Clock) ARCHI_VWO_T(Verifier, archi::core::Verifier) ARCHI_VWO_T(QsaShapes, archi::kernels::QsaShapes)
    ARCHI_VWO_T(QsaIndexerLayers, archi::kernels::QsaIndexerLayers) ARCHI_VWO_T(QsaIndexerBuffers, archi::kernels::QsaIndexerBuffers)
    ARCHI_VWO_T(GrShapes, archi::kernels::GrShapes) ARCHI_VWO_T(FusedGrArgs, archi::kernels::FusedGrArgs) ARCHI_VWO_T(PleOut, archi::kernels::PleOut)
    ARCHI_VWO_T(PleWeights, archi::kernels::PleWeights) ARCHI_VWO_T(NativeSharedWeights, archi::kernels::NativeSharedWeights)
    ARCHI_VWO_T(QsaAttnPools, archi::kernels::QsaAttnPools) ARCHI_VWO_T(GraphScope, archi::core::wintrace::GraphScope)
    ARCHI_VWO_C(EPS, archi::core::EPS) ARCHI_VWO_C(NG_HC_DIM, archi::kernels::NG_HC_DIM) ARCHI_VWO_C(NG_HIST, archi::kernels::NG_HIST)
    ARCHI_VWO_C(PLE_N_HEADS, archi::kernels::PLE_N_HEADS) ARCHI_VWO_C(kFusedGrMaxT, archi::kernels::kFusedGrMaxT)
    ARCHI_VWO_C(kStepCount, archi::kernels::kStepCount) ARCHI_VWO_C(kVerifyMaxT, archi::kernels::kVerifyMaxT) ARCHI_VWO_C(kStepPos, archi::kernels::kStepPos)
    ARCHI_FE_EACH(ARCHI_VWO_FS, c_, archi::core, ms_since, skip_empty_pcie_env, m6_wait_fuse_env, route_resident_cfg, one_token_self_commit, head_mix_multi_enabled)
    ARCHI_FE_EACH(ARCHI_VWO_FS, c_, archi::core, no_batch_kv, mapped, shapes_of, verify_geometry, wait_ops, to_state)
    ARCHI_FE_EACH(ARCHI_VWO_FS, c_, archi::core, stage_ops, need, native_of, current_device, is_qsa_layer, native_embed)
    static bool f_c_device_is_integrated(int dev) { return archi::core::device_info(dev).integrated; }
    ARCHI_FE_EACH(ARCHI_VWO_FS, c_, archi::core, qsa_attn_pools, qsa_kv_resolve)
    ARCHI_VWO_F(c_rope_scaling, archi::kernels::rope_scaling)
    ARCHI_VWO_T(NativeEmbed, archi::core::NativeEmbed)
    ARCHI_FE_EACH(ARCHI_VWO_FS, c_, archi::core, progress_at, progress_tick, progress_beat, layer_verify_compatible)
    ARCHI_VWO_F(wintrace_event, archi::core::wintrace::event)
    ARCHI_VWO_T(KvHostPools, archi::kernels::KvHostPools) ARCHI_VWO_T(WeightKind, archi::core::WeightKind) ARCHI_VWO_T(MoEBuffers, archi::core::MoEBuffers)
    ARCHI_VWO_T(NativeExpertLayout, archi::kernels::NativeExpertLayout) ARCHI_VWO_T(BlockBuffers, archi::core::BlockBuffers) ARCHI_VWO_T(SamplerParams, archi::kernels::SamplerParams)
    ARCHI_FE_EACH(ARCHI_VWO_FS, ex_, archi::kernels, kv_hybrid_k_half, kv_hybrid_v_half, native_expert_layout, fused_gr_supported)
    ARCHI_FE_EACH(ARCHI_VWO_FS, ex_, archi::core, lm_head, moe_route, moe_finish)
    ARCHI_FE_EACH(ARCHI_VWO_FS, ex_, archi::kernels, sample_greedy_nonfinite, logits_nonfinite_rows)
    ARCHI_FE_EACH(ARCHI_VWO_FS, kn_, archi::kernels, bf16_gemv_fp32_mmvf, bf16_gemv_fp32_mmvf_multi, bf16_gemv_fp32_mmvf_multi_aux, broadcast_streams, copy_from_mapped, copy_i32_from_mapped)
    ARCHI_FE_EACH(ARCHI_VWO_FS, kn_, archi::kernels, copy_i32_from_mapped_unless, copy_indexed, copy_or_zero_from_mapped, copy_rows_from_mapped, cvec, cvec_apply, cvec_apply_rows)
    ARCHI_FE_EACH(ARCHI_VWO_FS, kn_, archi::kernels, doorbell_publish, embedding_gather_dev, f32_to_bf16_bulk, fetch_blobs, fused_gr_q8_fuse, fused_gr_read_multi)
    ARCHI_FE_EACH(ARCHI_VWO_FS, kn_, archi::kernels, fwht256_inplace_cuda, gdn_ab_multi, gdn_commit_layers, gdn_conv_commit, gdn_conv_l2_multi, gdn_step_norm_multi)
    ARCHI_FE_EACH(ARCHI_VWO_FS, kn_, archi::kernels, gpu_stamp, gr_write, gr_write_multi, hadamard_rows, kv_append_q4_step, kv_append_q4_steps)
    ARCHI_FE_EACH(ARCHI_VWO_FS, kn_, archi::kernels, kv_append_q8_step, kv_append_q8_steps, kv_append_step, moe_grouped_s2, moe_hit_add, native_expert_grouped)
    ARCHI_FE_EACH(ARCHI_VWO_FS, kn_, archi::kernels, native_mmvq, native_mmvq_pair, native_mmvq_pair2, native_moe_combine_enabled, native_moe_combine_multi, native_moe_combine_multi_hits)
    ARCHI_FE_EACH(ARCHI_VWO_FS, kn_, archi::kernels, native_moe_fuse_hits, native_norm_rope_usable, native_ple_postops_batch_snap, native_qsa_enabled, native_qsa_gate_apply, native_qsa_indexer_append)
    ARCHI_FE_EACH(ARCHI_VWO_FS, kn_, archi::kernels, native_qsa_indexer_append_steps, native_qsa_indexer_append_steps_layers, native_qsa_rms_norm_rope, native_qsa_rms_norm_weighted, native_quantize_q8_1, native_rope_apply)
    ARCHI_FE_EACH(ARCHI_VWO_FS, kn_, archi::kernels, native_rope_enabled, native_route_resident, native_router_enabled, native_router_top10_multi, native_router_top10_prior_publish, native_router_top10_prior_publish2)
    ARCHI_FE_EACH(ARCHI_VWO_FS, kn_, archi::kernels, native_router_top10_publish, ngram_rows, ple_block, ple_block_scratch_bytes, ple_history_advance, ple_native_bf16)
    ARCHI_FE_EACH(ARCHI_VWO_FS, kn_, archi::kernels, ple_native_postops_enabled, qsa_block_scores, qsa_block_scores_rows, qsa_block_topk, qsa_decode_attn_batch, qsa_gate_apply_f32)
    ARCHI_FE_EACH(ARCHI_VWO_FS, kn_, archi::kernels, quantize_q8_0_scaled, quantize_q8_1_rows, rebase_ptrs, resident_plan, rms_norm_weighted, rope_neox_apply)
    ARCHI_FE_EACH(ARCHI_VWO_FS, kn_, archi::kernels, route_prior_top10, sample_tokens, shared_expert_multi, shared_expert_native_bf16, wait_and_copy_i32_from_mapped, wait_and_copy_i32_from_mapped_unless)
    ARCHI_FE_EACH(ARCHI_VWO_FS, kn_, archi::kernels, wait_and_copy_rows_from_mapped, wait_flag_ge, wait_flag_ge_or)
    // Wave 5b P2/P4: the Adaptive Looped Core's bridge kernels, the QSA indexer snapshot and the process-wide loop registry
    ARCHI_FE_EACH(ARCHI_VWO_FS, kn_, archi::kernels, loop_entry_q4, loop_mixer_q4, loop_hc_syndrome_l27_q4, loop_select_adapt_rows_q4, loop_cd_hidden_q4, loop_gdn_conv_l2_anchor_q4)
    ARCHI_FE_EACH(ARCHI_VWO_FS, kn_, archi::kernels, loop_gdn_step_norm_anchor_q4, loop_qsa_idx_snap_q4, loop_qsa_idx_restore_q4, loop_runtime_active, loop_runtime_config, loop_runtime_weights)
    ARCHI_FE_EACH(ARCHI_VWO_FS, kn_, archi::kernels, loop_runtime_record_stats, loop_bridge_scratch_alloc, loop_bridge_scratch_free)
};
#undef ARCHI_VWO_T
#undef ARCHI_VWO_C
#undef ARCHI_VWO_F
#undef ARCHI_VWO_FS
}

void Verifier::diag(std::FILE* f) const {
    v19::write_verifier_diag(f, progress().where.load(), last_t_, last_pos0_, cur_layer_, h_seq_, h_flag_, h_flagA_, h_flagB_);
}

Verifier::~Verifier() {
    const Verifier* self = this;
    g_diag_verifier.compare_exchange_strong(self, nullptr);
    void* hosts[] = {h_tok_, h_step_, h_pos_, h_commit_, h_ple_, h_out_, h_x_, h_ids_, h_w_, h_seq_, h_flag_, h_ymiss_,
                     h_flagA_, h_plan_, h_flagB_, h_nf_, h_route_};
    const ve::ReleaseBundle<archi::gpu::Graph, archi::gpu::Stream, archi::gpu::Event> b{
        cs_, ext_stream_, df_side_, sizeof(df_side_) / sizeof(df_side_[0]), fetch_side_, copy_,
        exec_, exec_res_, exec_nopcie_, sizeof(exec_) / sizeof(exec_[0]),
        segs_, sizeof(segs_) / sizeof(segs_[0]), commit_exec_, exec_bm_, commit_bm_,
        ev_done_, ev_commit_, commit_done_, arena_b_, h_commitb_, logit_bias_device_, prof_pin_, arena_,
        hosts, sizeof(hosts) / sizeof(hosts[0])};
    ve::release_verifier_resources(b, GpuCommonOps{});   // syncs and destroys the streams first
    if (uma_host_staging_ != nullptr) {
        const OnDevice on_device(device_);
        archi::gpu::free(uma_host_staging_);
        uma_host_staging_ = nullptr;
    }
    uma_cold_reader_.close();
    loop_free();   // Wave 5b: the loop sub-graphs and buffers (nothing while the loop was off)
    exec_bm_is_res_.clear();
    free_slot_guard_state();
}

void Verifier::loop_free() {
    LoopState& L = loop_;
    if (!L.on && L.arena == nullptr && L.h_syn1 == nullptr) return;
    const OnDevice on_device(device_);
    for (auto& ph : L.g)
        for (auto& sg : ph)
            for (auto*& e : sg)
                if (e != nullptr) { archi::gpu::graph_destroy(e); e = nullptr; }
    for (auto& m : L.bm) {
        for (auto& kv : m) if (kv.second != nullptr) archi::gpu::graph_destroy(kv.second);
        m.clear();
    }
    L.bm_res.clear();
    archi::kernels::loop_bridge_scratch_free(L.sc);
    if (L.h_syn1 != nullptr) archi::gpu::free(L.h_syn1);
    if (L.h_syn2 != nullptr) archi::gpu::free(L.h_syn2);
    if (L.arena != nullptr) archi::gpu::free(L.arena);
    L = LoopState{};
}

// ---- Wave 3c: per-slot Language Guard / penalty state ----

void Verifier::free_slot_guard_state() {
    if (slot_rt_ctl_h_.empty() && slot_logit_bias_dev_.empty() && slot_recent_dev_.empty() && h_batch_cvec_scale_ == nullptr) return;
    const OnDevice on_device(device_);
    for (float*& p : slot_logit_bias_dev_) if (p != nullptr) { archi::gpu::free(p); p = nullptr; }
    for (int32_t*& p : slot_recent_dev_) if (p != nullptr) { archi::gpu::free(p); p = nullptr; }
    for (uint32_t*& p : slot_ctx_mask_h_) if (p != nullptr) { archi::gpu::free(p); p = nullptr; }
    for (auto*& p : slot_rt_ctl_h_) if (p != nullptr) { archi::gpu::free(p); p = nullptr; }
    if (h_batch_cvec_scale_ != nullptr) { archi::gpu::free(h_batch_cvec_scale_); h_batch_cvec_scale_ = nullptr; m_batch_cvec_scale_ = nullptr; }
    slot_logit_bias_dev_.clear();
    slot_recent_dev_.clear();
    slot_recent_n_.clear();
    slot_ctx_mask_h_.clear();
    slot_ctx_mask_m_.clear();
    slot_rt_ctl_h_.clear();
    slot_rt_ctl_m_.clear();
    slot_has_bias_.clear();
    slot_has_ctx_bias_.clear();
    slot_cvec_scale_.clear();
}

bool Verifier::alloc_slot_guard_state() {
    free_slot_guard_state();
    const size_t n = slots_.size();
    const OnDevice on_device(device_);
    slot_logit_bias_dev_.assign(n, nullptr);
    slot_recent_dev_.assign(n, nullptr);
    slot_recent_n_.assign(n, 0);
    slot_ctx_mask_h_.assign(n, nullptr);
    slot_ctx_mask_m_.assign(n, nullptr);
    slot_rt_ctl_h_.assign(n, nullptr);
    slot_rt_ctl_m_.assign(n, nullptr);
    slot_has_bias_.assign(n, false);
    slot_has_ctx_bias_.assign(n, false);
    slot_cvec_scale_.assign(n, 0.0f);
    // the 64-byte control block of every slot is allocated up front (its address is bound into the slot's drafter graphs
    // and must not move); the bias vector, mask and recent-token buffers wait for the first request that needs them
    for (size_t i = 0; i < n; ++i) {
        void* hp = nullptr;
        void* mp = nullptr;
        if (!archi::gpu::alloc_host(&hp, sizeof(archi_own::rt_ctl::RuntimeControlState)) || !archi::gpu::device_pointer(&mp, hp)) {
            if (hp != nullptr) archi::gpu::free(hp);
            free_slot_guard_state();
            return false;
        }
        slot_rt_ctl_h_[i] = new (hp) archi_own::rt_ctl::RuntimeControlState{};
        slot_rt_ctl_m_[i] = static_cast<archi_own::rt_ctl::RuntimeControlState*>(mp);
    }
    // Wave 3c + R2: allocate the fixed-address per-row cvec scale table (host-mapped USM, 0 B dedicated VRAM)
    // ONLY when a control vector is loaded, before any batch graph is captured.
    if (archi::kernels::cvec().loaded() && max_t_ > 0) {
        void* hp = nullptr;
        void* mp = nullptr;
        const size_t bytes = static_cast<size_t>(max_t_) * sizeof(float);
        if (!archi::gpu::alloc_host(&hp, bytes) || !archi::gpu::device_pointer(&mp, hp)) {
            if (hp != nullptr) archi::gpu::free(hp);
            free_slot_guard_state();
            return false;
        }
        h_batch_cvec_scale_ = static_cast<float*>(hp);
        m_batch_cvec_scale_ = static_cast<float*>(mp);
        for (int t = 0; t < max_t_; ++t) h_batch_cvec_scale_[t] = 0.0f;
    }
    return true;
}

bool Verifier::set_slot_lang_guard(int slot, const float* host_bias, bool has_bias, const uint32_t* host_ctx_words,
                                   size_t ctx_word_count, bool has_ctx_bias, float bias_scale, float ctx_bias_scale,
                                   std::string& err) {
    if (!in_slots(slot)) { err = "verify: set_slot_lang_guard: no such slot"; return false; }
    const size_t s = static_cast<size_t>(slot);
    const OnDevice on_device(device_);
    if (has_bias) {
        if (host_bias == nullptr) { err = "verify: set_slot_lang_guard: the bias vector is missing"; return false; }
        const size_t bytes = static_cast<size_t>(n_vocab_) * sizeof(float);
        if (slot_logit_bias_dev_[s] == nullptr && !archi::gpu::alloc_device(&slot_logit_bias_dev_[s], bytes)) {
            slot_logit_bias_dev_[s] = nullptr;
            err = "verify: set_slot_lang_guard: the slot's bias vector does not fit";
            return false;
        }
        if (!archi::gpu::copy(slot_logit_bias_dev_[s], host_bias, bytes)) {
            err = "verify: set_slot_lang_guard: the bias upload failed";
            return false;
        }
    }
    const size_t words = static_cast<size_t>((n_vocab_ + 31) / 32);
    if (has_ctx_bias) {
        if (host_ctx_words == nullptr || ctx_word_count == 0) { err = "verify: set_slot_lang_guard: the context mask is missing"; return false; }
        if (slot_ctx_mask_h_[s] == nullptr) {
            void* hp = nullptr;
            void* mp = nullptr;
            if (!archi::gpu::alloc_host(&hp, words * sizeof(uint32_t)) || !archi::gpu::device_pointer(&mp, hp)) {
                if (hp != nullptr) archi::gpu::free(hp);
                err = "verify: set_slot_lang_guard: the slot's context mask allocation failed";
                return false;
            }
            slot_ctx_mask_h_[s] = static_cast<uint32_t*>(hp);
            slot_ctx_mask_m_[s] = static_cast<uint32_t*>(mp);
        }
        std::memset(slot_ctx_mask_h_[s], 0, words * sizeof(uint32_t));
        std::memcpy(slot_ctx_mask_h_[s], host_ctx_words, std::min(ctx_word_count, words) * sizeof(uint32_t));
    }
    slot_has_bias_[s] = has_bias;
    slot_has_ctx_bias_[s] = has_ctx_bias;
    set_slot_rt_scales(slot, has_bias ? bias_scale : 0.0f, has_ctx_bias ? ctx_bias_scale : 0.0f);
    return true;
}

void Verifier::set_slot_rt_scales(int slot, float bias_scale, float ctx_bias_scale) {
    if (!in_slots(slot)) return;
    archi_own::rt_ctl::RuntimeControlState* h = slot_rt_ctl_h_[static_cast<size_t>(slot)];
    const bool bias = slot_has_bias_[static_cast<size_t>(slot)];
    const bool ctx = slot_has_ctx_bias_[static_cast<size_t>(slot)];
    h->bias_scale = bias ? bias_scale : 0.0f;
    h->ctx_bias_scale = ctx ? ctx_bias_scale : 0.0f;
    h->flags = (bias && bias_scale != 0.0f ? archi_own::rt_ctl::kFlagBiasActive : 0u) |
               (ctx && ctx_bias_scale != 0.0f ? archi_own::rt_ctl::kFlagCtxBiasActive : 0u);
    ++h->generation;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

void Verifier::set_slot_cvec_scale(int slot, float scale) {
    if (!in_slots(slot)) return;
    const size_t s = static_cast<size_t>(slot);
    const float clean = std::isfinite(scale) ? scale : 0.0f;
    slot_cvec_scale_[s] = clean;
    archi_own::rt_ctl::set_cvec_scale(slot_rt_ctl_h_[s], clean, archi::kernels::cvec().mode == 1);
}

void Verifier::clear_slot_lang_guard(int slot) {
    if (!in_slots(slot)) return;
    const size_t s = static_cast<size_t>(slot);
    slot_has_bias_[s] = false;
    slot_has_ctx_bias_[s] = false;
    slot_recent_n_[s] = 0;
    archi_own::rt_ctl::RuntimeControlState* h = slot_rt_ctl_h_[s];
    h->bias_scale = 0.0f;
    h->ctx_bias_scale = 0.0f;
    h->flags &= ~(archi_own::rt_ctl::kFlagBiasActive | archi_own::rt_ctl::kFlagCtxBiasActive);
    ++h->generation;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

bool Verifier::set_slot_recent(int slot, const int32_t* recent_ids, int count, std::string& err) {
    if (!in_slots(slot)) { err = "verify: set_slot_recent: no such slot"; return false; }
    const size_t s = static_cast<size_t>(slot);
    if (recent_ids == nullptr || count <= 0) { slot_recent_n_[s] = 0; return true; }
    const int n = std::min(count, kSlotRecentCap);
    const int32_t* tail = recent_ids + (count - n);   // the newest n
    const OnDevice on_device(device_);
    if (slot_recent_dev_[s] == nullptr &&
        !archi::gpu::alloc_device(&slot_recent_dev_[s], static_cast<size_t>(kSlotRecentCap) * sizeof(int32_t))) {
        slot_recent_dev_[s] = nullptr;
        err = "verify: set_slot_recent: the slot's history buffer does not fit";
        return false;
    }
    if (!archi::gpu::copy(slot_recent_dev_[s], tail, static_cast<size_t>(n) * sizeof(int32_t))) {
        err = "verify: set_slot_recent: the history upload failed";
        return false;
    }
    slot_recent_n_[s] = n;
    return true;
}

void Verifier::tune_device(const ModelGeometry& g, void* stream) {
    v19::run_tune_device(
        g, static_cast<int64_t>(archi::kernels::NG_HC_DIM), stream,
        [](int c, int kh, int vh, void* st) { archi::kernels::gdn_step_tune(c, kh, vh, st); },
        [](void* st) { archi::kernels::fetch_blobs_tune(st); },
        [](int64_t ne, int64_t no, void* st) { archi::kernels::bf16_gemv_fp32_mmvf_multi_tune(ne, no, st); });
}

bool Verifier::set_logit_bias(const std::vector<float>& bias, std::string& err) {
    struct Ops : VerOps {
        using VerOps::VerOps;
        using VerOps::on_device;
        OnDevice on_device() const { return OnDevice(s->device_); }
        bool next_set_logit_bias(const std::vector<float>& b, std::string& e) const { return s->next_->set_logit_bias(b, e); }
        bool is_last_stage() const { return s->le_ >= s->g_->n_layers; }
        std::vector<float>& host_bias() const { return s->logit_bias_host_; }
        void set_sampling_bias(const float* p) const { s->sampling_.logit_bias = p; }
    };
    return vl::set_logit_bias_run(bias, n_vocab_, next_ != nullptr, logit_bias_device_, err, Ops{this});
}

bool Verifier::init(const WeightTable& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits,
                    const NativeHead* head, int max_t, std::string& err) {
    VW_BIND(vwb); return archi_own::verify_window_driver_b70::init_verifier<vwo::Ops>(vwb, wt, g, ss, hits, head, max_t, err);
}
const float* Verifier::final_R(int t) const { return R_ + static_cast<size_t>(t) * static_cast<size_t>(g_->hc * g_->n_embd); }
bool Verifier::record_window(int T, archi::gpu::Stream cs, std::string& err) {
    VW_BIND(vwb); return archi_own::verify_window_driver_b70::record_window<vwo::Ops>(vwb, T, cs, err, m_batch_cvec_scale_);
}

std::string Verifier::profile_report() {
    vp::VerifyProfileAcc acc;
    v8::load_prof(acc, prof_sum_, prof_windows_);
    std::string out = acc.format_profile_report(prof_on_, true);
    v20::cg::on_nonempty(out, [this] { v8::clear_prof(prof_sum_, prof_windows_); });
    return out;
}

bool Verifier::window_fits(int T) const {
    return ve::window_fits_check(
        T, max_t_, graph_bytes_max_,
        [this](int t) { return exec_[t] != nullptr || !segs_[t].empty() || exec_res_[t] != nullptr || exec_nopcie_[t] != nullptr; },
        [](size_t* f, size_t* t) { return archi::gpu::mem_info(f, t); });
}

bool Verifier::capture(int T, std::string& err) { return capture_impl(T, err, false); }
bool Verifier::capture_nopcie(int T, std::string& err) { return capture_impl(T, err, true); }
bool Verifier::capture_impl(int T, std::string& err, bool nopcie) { VW_BIND(vwb); return archi_own::verify_window_driver_b70::capture_impl<vwo::Ops>(vwb, T, err, nopcie); }
bool Verifier::all_resident() const { return ve::all_resident_check(hits_.h_res, lb_, le_, g_->n_expert); }
bool Verifier::capture_res(int T, std::string& err) { VW_BIND(vwb); return archi_own::verify_window_driver_b70::capture_res<vwo::Ops>(vwb, T, err); }
bool Verifier::capture_commit(std::string& err) { VW_BIND(vwb); return archi_own::verify_window_driver_b70::capture_commit<vwo::Ops>(vwb, err); }
bool Verifier::run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out, std::string& err) {
    VW_BIND(vwb); return archi_own::verify_window_driver_b70::run_verify<vwo::Ops>(vwb, T, tokens, pos0, pool, user, out, err);
}
void Verifier::add_routing(float* usage, int64_t n_expert, int rows) const {
    vp::add_routing_counts(h_route_, route_rec_, lb_, le_, max_t_, ss_->k, last_t_, usage, n_expert, rows);
}

void Verifier::accumulate_profile(const unsigned long long* stamps) {
    vp::VerifyProfileAcc acc;
    v8::load_prof(acc, prof_sum_, prof_windows_);
    acc.accumulate_profile(stamps, g_->n_layers, lb_, le_,
                           [](int64_t l, void* c) { return is_qsa_layer(*static_cast<const ModelGeometry*>(c), l); },
                           const_cast<ModelGeometry*>(g_));
    v8::store_prof(acc, prof_sum_, prof_windows_);
}

void Verifier::set_plan_slot(int grp) {
    vp::PlanSlotView v;
    v.cap = sink_.cap;
    vp::set_plan_slot_entry(v, h_plan_, plan_i32_, reinterpret_cast<uint64_t>(staging_), kStagingBlobs,
                            archi::kernels::cpu::expert_layout().max_blob, grp, groups_[last_t_], last_batch_);
    v8::copy_plan_view(sink_, v);
}

void Verifier::raise_flag(uint32_t* flag, uint32_t value) { vd::raise_flag(flag, value); }

void Verifier::set_uma_cold_source(const std::string& file_path, const uint8_t* arena_base, uint64_t arena_bytes) {
    if (file_path.empty() || arena_base == nullptr || arena_bytes == 0) return;
    if (!archi_own::q4_uma::uma_direct_cold_enabled(archi::core::device_info(device_).integrated)) return;
    if (all_resident()) return;   // all experts already resident in zero-copy slab; cold reader unnecessary
    std::string cerr;
    if (!uma_cold_reader_.open(file_path, cerr)) {
        std::fprintf(stderr, "architec verify: uma_cold_reader unavailable (%s); using default arena\n", cerr.c_str());
        return;
    }
    const size_t sb = (size_t) kStagingBlobs * (size_t) archi::kernels::cpu::expert_layout().max_blob;
    const OnDevice on_device(device_);
    void* hp = archi::gpu::alloc_host(sb);
    if (hp == nullptr) {
        uma_cold_reader_.close();
        return;
    }
    std::memset(hp, 0, sb);
    if (uma_host_staging_ != nullptr) archi::gpu::free(uma_host_staging_);
    uma_host_staging_ = static_cast<uint8_t*>(hp);
    staging_ = uma_host_staging_;
    sink_.staging = reinterpret_cast<unsigned long long>(uma_host_staging_);
    sink_.pcie_mode = 0;   // Wave 6 Stage S1-2: route cold misses through Verifier::fetch_dma -> DirectColdReader into usm_host staging
    uma_arena_base_ = arena_base;
    uma_arena_bytes_ = arena_bytes;
    // Wave 6 Stage S1-2: size bounded non-WDDM L2 LRU/Victim RAM cache dynamically while keeping >= 3.5 GiB OS
    // physical RAM free (capped at 2048 MiB default; override with ARCHI_UMA_L2_MIB=0..4096).
    size_t l2_mib = 0;
    if (const char* l2e = archi::env::get("ARCHI_UMA_L2_MIB"); l2e != nullptr && l2e[0] != '\0') {
        const long long v = std::strtoll(l2e, nullptr, 10);
        l2_mib = v > 0 ? (size_t) std::min<long long>(v, 8192) : 0;
    } else {
        const auto osm = archi_own::q4_uma::query_os_memory();
        constexpr uint64_t kFloorBytes = 3584ull << 20;   // keep >= 3.5 GiB physical RAM untouched for OS + graphs
        if (osm.valid && osm.avail_phys_bytes > kFloorBytes) {
            const uint64_t avail_above = (osm.avail_phys_bytes - kFloorBytes) >> 20;
            l2_mib = (size_t) std::min<uint64_t>(avail_above, 2048ull);
        }
    }
    if (l2_mib > 0) uma_cold_reader_.enable_l2_cache(l2_mib << 20);
    std::fprintf(stderr, "architec verify: uma_policy: direct cold reader ON (%.1f MiB usm_host staging, L2=%zu MiB non-WDDM LRU/Victim, 0 OS cache, 0 DMA)\n",
                 (double) sb / 1048576.0, l2_mib);
}

void Verifier::fetch_dma(void* ctx, const uint8_t* const* src, int n, size_t bytes) {
    auto* v = static_cast<Verifier*>(ctx);
    // Wave 6 Stage S1-2: on UMA partial residency, read cold experts directly from NVMe via FILE_FLAG_NO_BUFFERING
    // into host-USM staging without touching MapViewOfFile (0 WorkingSet bloat) and without copy-queue DMA.
    if (v->uma_host_staging_ != nullptr && v->uma_cold_reader_.is_open() && v->uma_arena_base_ != nullptr) {
        const uint32_t want = v->cur_layer_ + 1;
        if (n <= 0) { Verifier::raise_flag(v->h_flagB_, want); return; }
        uint8_t* const dst = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(v->sink_.staging));
        const uintptr_t base = reinterpret_cast<uintptr_t>(v->uma_arena_base_);
        bool all_direct = (n <= 32);
        uint64_t offs[32]{};
        size_t szs[32]{};
        uint8_t* dsts[32]{};
        for (int i = 0; all_direct && i < n; ++i) {
            const uintptr_t p = reinterpret_cast<uintptr_t>(src[i]);
            if (p < base || (uint64_t) (p - base) > v->uma_arena_bytes_ ||
                (uint64_t) bytes > v->uma_arena_bytes_ - (uint64_t) (p - base)) {
                all_direct = false;
                break;
            }
            offs[i] = (uint64_t) (p - base);
            szs[i] = bytes;
            dsts[i] = dst + (size_t) i * bytes;
        }
        if (all_direct && v->uma_cold_reader_.read_batch(offs, szs, dsts, n)) {
            std::atomic_thread_fence(std::memory_order_seq_cst);
            Verifier::raise_flag(v->h_flagB_, want);
            return;
        }
    }
    struct Ops {
        void raise_flag(uint32_t* f, uint32_t val) const { Verifier::raise_flag(f, val); }
        void m14_copy_mark(const void* s) const { archi_own::verify_window_driver_b70::m14_copy_mark(s); }
        void copy_async(uint8_t* dst, const uint8_t* s, size_t nb, archi::gpu::Stream st) const { archi::gpu::copy_async(dst, s, nb, st); }
        void launch_host_raise(archi::gpu::Stream st, Verifier::FlagSet* set) const {
            archi::gpu::launch_host(st, [set] { Verifier::raise_flag(set->flag, set->value); });
        }
    };
    ve::fetch_dma_run(v->cur_layer_, v->h_flagB_, reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(v->sink_.staging)), v->copy_,
                      v->flag_sets_, sizeof(v->flag_sets_) / sizeof(v->flag_sets_[0]), src, n, bytes, Ops{});
}

void Verifier::publish_plan(void* ctx) {
    auto* v = static_cast<Verifier*>(ctx);
    ve::publish_plan_flag(v->h_flagA_, v->cur_layer_);
}

bool Verifier::read_logits(int rows, float* host, std::string& err) const {
    return v19::run_read_logits(
        le_, g_->n_layers, next_ != nullptr, head_logits_, rows, n_vocab_, host, err,
        [](void* d, const void* s, size_t nb) { return archi::gpu::copy(d, s, nb); },
        [this](int r, float* h, std::string& e) { return next_->read_logits(r, h, e); });
}

bool Verifier::wait_commit(std::string& err) {
    return v19::run_wait_commit<OnDevice>(
        commit_pending_, device_, commit_done_, next_ != nullptr, err,
        [](const archi::gpu::Event* e) { return archi::gpu::event_sync(e); },
        [] { return archi::gpu::last_error(); },
        [this](std::string& e) { return next_->wait_commit(e); });
}

bool Verifier::init_slots(const std::vector<SessionState*>& slots, std::string& err) {
    VW_BIND(vwb);
    if (!archi_own::verify_window_driver_b70::init_slots<vwo::Ops>(vwb, slots, err)) return false;
    if (!alloc_slot_guard_state()) {   // Wave 3c: the slots' control blocks (64 B each, host-mapped)
        err = "verify: the per-slot guard state does not fit";
        return false;
    }
    return true;
}
bool Verifier::capture_batch(const int* rows, int S, int hbase, std::string& err) { VW_BIND(vwb); return archi_own::verify_window_driver_b70::capture_batch<vwo::Ops>(vwb, rows, S, hbase, err, &exec_bm_is_res_); }
bool Verifier::capture_commit_batch(const int* rows, int S, int hbase, std::string& err) { VW_BIND(vwb); return archi_own::verify_window_driver_b70::capture_commit_batch<vwo::Ops>(vwb, rows, S, hbase, err); }
bool Verifier::run_slots(int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool, void* user, int32_t* out, std::string& err) {
    int rows[8] = {};
    vd::fill_slot_rows(rows, S, 0);
    return run_slot_rows(rows, S, tokens, pos, pool, user, out, err);
}

bool Verifier::stage_batch(const int* rows, int S, int hbase, const int32_t* tokens, const int64_t* pos, std::string& err) {
    using namespace archi::kernels;
    vp::StageBatchValidation val;
    val.max_t = max_t_;
    val.verify_max_t = kVerifyMaxT;
    val.is_split_stage = next_ != nullptr || lb_ > 0;
    val.n_slots = static_cast<int>(slots_.size());
    val.slot_max_cells_fn = [](int slot, void* c) -> int64_t { return static_cast<const Verifier*>(c)->slots_[static_cast<size_t>(slot)]->max_cells; };
    val.ctx = this;
    if (h_batch_cvec_scale_ != nullptr) {
        for (int t = 0; t < S && t < max_t_; ++t) {
            h_batch_cvec_scale_[t] = in_slots(rows[t]) ? slot_cvec_scale_[static_cast<size_t>(rows[t])] : 0.0f;
        }
        for (int t = S; t < max_t_; ++t) h_batch_cvec_scale_[t] = 0.0f;
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    const QsaShapes s = shapes_of(*g_);
    StageCtx sc{&s, ss_, this};
    return v19::run_stage_batch(
        val, verify_geometry(*g_, n_vocab_),
        v8::make_stage_params<vp::StageBatchParams>(max_t_, kStepCount, ss_->ple.ready() && ple_stage(), PLE_N_HEADS),
        v8::make_stage_buffers<vp::StageBatchBuffers>(h_tok_, h_step_, h_pos_, h_ple_, h_commitb_, h_seq_, h_flag_,
                                                      h_flagA_, h_flagB_, last_tokens_, last_pos_b_, last_rows_),
        rows, S, hbase, tokens, pos, exec_bm_, commit_bm_, bm_used_, bm_tick_, batch_graph_limit_,
        last_t_, row_base_, last_batch_, ms_host, err,
        [this](const int* r, int n, int hb) { return batch_key(r, n, hb); },
        [this] { return archi::gpu::stream_sync(cs_); },
        [](archi::gpu::Graph* e) { archi::gpu::graph_destroy(e); },
        [](size_t layouts, size_t limit) {
            archi::core::wintrace::event(
                "verify_batch evict_lru layouts=%zu limit=%zu (the layout's graphs are rebuilt on its next use)",
                layouts, limit);
        },
        [this](const int* r, int n, int hb, std::string& e) { return capture_batch(r, n, hb, e); },
        [this](const int* r, int n, int hb, std::string& e) { return capture_commit_batch(r, n, hb, e); },
        [&sc] {
            vp::StageKernelOps sops = stage_ops(sc);
            sops.slot_ple_prev = [](int slot, int32_t out[2], void* c) {
                const SessionState& sx = *static_cast<StageCtx*>(c)->self->slots_[static_cast<size_t>(slot)];
                out[0] = sx.ple_prev[0];
                out[1] = sx.ple_prev[1];
            };
            return sops;
        });
}

bool Verifier::run_slot_rows(const int* rows, int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool, void* user, int32_t* out, std::string& err) {
    VW_BIND(vwb); return archi_own::verify_window_driver_b70::run_slot_rows<vwo::Ops>(vwb, rows, S, tokens, pos, pool, user, out, err, &exec_bm_is_res_);
}
bool Verifier::commit_slots(std::string& err) {
    std::vector<int> keep(slots_.size(), 0);
    v20::cg::tally_rows(keep, last_rows_, last_t_);
    return commit_slot_prefixes(keep.data(), err);
}

bool Verifier::commit_slot_prefixes(const int* keep, std::string& err) {
    vl::SlotCommitCtx ctx{device_, last_t_, max_t_, row_base_, last_batch_, ple_stage(), next_ != nullptr,
                          last_rows_, last_pos_b_, last_tokens_, h_commitb_, cs_, ms_commit};
    struct Ops : VerOps {
        using VerOps::VerOps;
        bool build_slot_commit_entries(const int* kp, const int* lr, const int64_t* lp, int S, int mt, bool lb, void*, std::string& e) const {
            return vp::build_commit_entries(kp, lr, lp, S, mt, lb, s->h_commitb_, e);
        }
        void* lookup_commit_graph(const int* lr, int S, int rb) const { return s->commit_bm_[s->batch_key(lr, S, rb)]; }
        void advance_slot_ple_prev(const int* lr, int S, const int* kp, const int32_t* lt) const { vd::advance_slot_ple_prev_groups(s->slots_, lr, S, kp, lt); }
        bool next_commit_slot_prefixes(const int* kp, std::string& e) const { return s->next_->commit_slot_prefixes(kp, e); }
    };
    const bool ok = vl::commit_slot_prefixes_run(ctx, keep, err, Ops{this});
    ms_commit = ctx.ms_commit;
    return ok;
}

bool Verifier::batch_launch(int base, int S, const int32_t* tokens, const int64_t* pos, std::string& err) { VW_BIND(vwb); return archi_own::verify_window_driver_b70::batch_launch<vwo::Ops>(vwb, base, S, tokens, pos, err, &exec_bm_is_res_); }
int Verifier::batch_poll(PoolMultiFn pool, void* user, std::string& err) { VW_BIND(vwb); return archi_own::verify_window_driver_b70::batch_poll<vwo::Ops>(vwb, pool, user, err); }

// Wave 3c: a row is resampled when its slot is stochastic OR has a live bias / context bias / penalty; anything else keeps the
// graph's greedy argmax already in m_out_[t] (no extra kernel).  Every input is the SLOT's own (never a shared one).
bool Verifier::sample_rows(int S, std::string& err) {
    bool any = false;
    for (int t = 0; t < S; ++t) {
        const int slot = last_rows_[t];
        if (slot < 0 || static_cast<size_t>(slot) >= slot_sp_.size()) continue;
        const size_t s = static_cast<size_t>(slot);
        archi::kernels::SamplerParams sp = slot_sp_[s];
        const archi_own::rt_ctl::RuntimeControlState* ctl = in_slots(slot) ? slot_rt_ctl_h_[s] : nullptr;
        const bool bias_on = in_slots(slot) && slot_has_bias_[s] && slot_logit_bias_dev_[s] != nullptr && ctl != nullptr &&
                             ctl->bias_scale != 0.0f;
        const bool ctx_on = in_slots(slot) && slot_has_ctx_bias_[s] && slot_ctx_mask_m_[s] != nullptr && ctl != nullptr &&
                            ctl->ctx_bias_scale != 0.0f;
        const bool pen_on = sp.penalty_last_n > 0 &&
                            (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f) &&
                            in_slots(slot) && slot_recent_n_[s] > 0 && slot_recent_dev_[s] != nullptr;
        const bool stoch = !sp.greedy && sp.temperature > 0.0f;
        if (!(stoch || bias_on || ctx_on || pen_on)) continue;
        sp.counter = static_cast<uint64_t>(last_pos_b_[t]);
        if (!stoch) {   // a guarded / penalized greedy slot: sample_tokens takes the biased, penalized argmax
            sp.greedy = true;
            sp.temperature = 0.0f;
        }
        sp.logit_bias = bias_on ? slot_logit_bias_dev_[s] : nullptr;
        sp.bias_scale = bias_on ? ctl->bias_scale : 0.0f;
        sp.ctx_bias_mask = ctx_on ? slot_ctx_mask_m_[s] : nullptr;
        sp.ctx_bias_scale = ctx_on ? ctl->ctx_bias_scale : 0.0f;
        uint32_t prev_ja = 0u;   // row t follows last_tokens_[t]: does that token end in Japanese?
        if (ctx_on && ends_ja_mask_h_ != nullptr) {
            const int32_t pt = last_tokens_[t];
            if (pt >= 0 && pt < n_vocab_ && ((ends_ja_mask_h_[pt >> 5] >> (pt & 31)) & 1u)) prev_ja = 1u;
        }
        sp.ctx_prev_ja_mask = prev_ja;
        const int32_t* rec = pen_on ? slot_recent_dev_[s] : nullptr;
        const int n_rec = pen_on ? slot_recent_n_[s] : 0;
        if (pen_on) sp.penalty_last_n = std::min(sp.penalty_last_n, n_rec);
        else sp.penalty_last_n = 0;
        archi::kernels::sample_tokens(head_logits_ + static_cast<size_t>(t) * static_cast<size_t>(n_vocab_), 1,
                                      static_cast<int>(n_vocab_), rec, n_rec, sp, m_out_ + t, cs_);
        any = true;
    }
    if (any && !archi::gpu::stream_sync(cs_)) {
        err = "verify batch: the row sampling failed";
        return false;
    }
    return true;
}

bool Verifier::nan_guard_on() { static const bool on = vp::parse_nan_guard_env(archi::env::get("ARCHI_NAN_GUARD")); return on; }

void Verifier::note_nonfinite(int T, const int64_t* pos_b) {
    v19::run_note_nonfinite(h_nf_, T, archi::kernels::kVerifyMaxT, archi::kernels::kNonfiniteBlocks,
                            nan_guard_on(), last_stage(), pos_b, last_pos0_, nan_inject_cfg(), g_nf_windows,
                            nf_row_, nf_pos_, nf_mask_);
}

bool Verifier::copy_logits(int t, float* host) const {
    struct Ops : CVerOps {
        using CVerOps::CVerOps;
        bool has_next() const { return s->next_ != nullptr; }
        bool next_copy_logits(int row, float* dst) const { return s->next_->copy_logits(row, dst); }
    };
    return vl::copy_logits_run(t, n_vocab_, head_logits_, host, Ops{this});
}

bool Verifier::window_logprobs(const int32_t* targets, int T, int64_t pos0, int32_t extra_id, std::FILE* out, std::string& err) {
    static const int topk = vp::parse_logpos_topk_env(archi::env::get("ARCHI_LOGPOS_TOPK"));
    struct Ops : VerOps {
        using VerOps::VerOps;
        bool has_next() const { return s->next_ != nullptr; }
        bool next_window_logprobs(const int32_t* tg, int t, int64_t p0, int32_t ex, std::FILE* f, std::string& e) const {
            return s->next_->window_logprobs(tg, t, p0, ex, f, e);
        }
        bool compute_window_logprobs(const float* l, int64_t nv, const int32_t* tg, int t, int64_t p0, int32_t ex, int tk, std::FILE* f) const {
            return vp::compute_window_logprobs(l, nv, tg, t, p0, ex, tk, f);
        }
    };
    return vl::window_logprobs_run(n_vocab_, head_logits_, targets, T, pos0, extra_id, topk, out, err, Ops{this});
}

void Verifier::set_commit_async(bool on) {
    g_commit_async = on && archi::env::get("ARCHI_COMMIT_SYNC") == nullptr;
    vl::phase14_hooks().enable_async_commit = on;
}

bool Verifier::commit(int n_keep, std::string& err) {
    vl::CommitCtx ctx{device_, last_t_, last_pos0_, max_t_, last_batch_, always_publish_,
                      one_token_self_commit(), ple_stage(), next_ != nullptr, commit_pending_,
                      h_commit_, commit_exec_, cs_, commit_done_, ss_->ple_prev, last_tokens_, ms_commit};
    struct Ops : VerOps {
        using VerOps::VerOps;
        bool build_commit_entries(int nk, int lt, int64_t lp0, int mt, bool lb, bool ap, bool otsc, void*, bool& sc, std::string& e) const {
            return vp::build_commit_entries(nk, lt, lp0, mt, lb, ap, otsc, s->h_commit_, sc, e);
        }
        void advance_ple_prev(int32_t* pp, const int32_t* lt, int nk) const { vp::advance_ple_prev(pp, lt, nk); }
        bool next_commit(int nk, std::string& e) const { return s->next_->commit(nk, e); }
    };
    const bool ok = vl::commit_window(ctx, n_keep, v19::resolve_commit_async_flag(g_commit_async, archi::env::get("ARCHI_COMMIT_SYNC") != nullptr), err, Ops{this});
    commit_pending_ = ctx.commit_pending;
    ms_commit = ctx.ms_commit;
    return ok;
}

void Verifier::diag_pipelined(std::FILE* f, const char* name) const {
    v19::write_pipelined_diag(f, name, fl_active_, last_t_, last_pos0_, fl_k_, fl_total_,
                              h_seq_, h_flag_, h_flagA_, h_flagB_, commit_live_);
}

bool Verifier::capture_all(std::string& err) {
    struct Ops : VerOps {
        using VerOps::VerOps;
        bool capture(int T, std::string& e) const { return s->capture(T, e); }
        bool capture_commit(std::string& e) const { return s->capture_commit(e); }
    };
    return ve::capture_all_run(device_, g_ != nullptr, segmented_, always_publish_, max_t_,
                               prof_on_, prof_h_.size(), ev_done_, ev_commit_, prof_pin_, err, Ops{this});
}

bool Verifier::pl_stage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2], std::string& err) { VW_BIND(vwb); return archi_own::verify_window_driver_b70::pl_stage<vwo::Ops>(vwb, T, tokens, pos0, ple_prev, err); }
bool Verifier::prestage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2], std::string& err) {
    return v19::run_prestage(fl_active_, T, max_t_, pl_prestaged_, ms_host, err,
                             [&] { return pl_stage(T, tokens, pos0, ple_prev, err); });
}
bool Verifier::pl_launch(int T, const int32_t* tokens, int64_t pos0, std::string& err) { VW_BIND(vwb); return archi_own::verify_window_driver_b70::pl_launch<vwo::Ops>(vwb, T, tokens, pos0, err); }
int Verifier::service(PoolMultiFn pool, void* user, std::string& err) { VW_BIND(vwb); return archi_own::verify_window_driver_b70::service<vwo::Ops>(vwb, pool, user, err); }

bool Verifier::done(std::string& err) {
    struct Ops : VerOps {
        using VerOps::VerOps;
        ve::PollState event_status() const { return to_poll(archi::gpu::event_status(s->ev_done_)); }
        ve::PollState copy_stream_status() const { return to_poll(archi::gpu::stream_status(s->copy_)); }
        double clock_ms() const { return v19::now_ms(); }
    };
    return ve::pipelined_done_run(fl_active_, fl_k_, fl_total_, device_, fl_since_ms_, err, Ops{this});
}

bool Verifier::pl_finish(int32_t* out, std::string& err) { VW_BIND(vwb); return archi_own::verify_window_driver_b70::pl_finish<vwo::Ops>(vwb, out, err); }
bool Verifier::pl_commit_async(int n_keep, std::string& err) { VW_BIND(vwb); return archi_own::verify_window_driver_b70::pl_commit_async<vwo::Ops>(vwb, n_keep, err); }

void Verifier::absorb_stats(Verifier& o) {
    v19::run_absorb_stats(ms_wait, ms_pool, ms_host, ms_commit, windows, prof_sum_, prof_windows_,
                          o.ms_wait, o.ms_pool, o.ms_host, o.ms_commit, o.windows, o.prof_sum_, o.prof_windows_);
}
void Verifier::accept_rows(const float* from, int row0, int n) { ve::accept_handoff_rows(const_cast<float*>(hand_in_), from, row0, n, handoff_floats(*g_)); }

using StageFwd = ve::InProcessStageFwd<Verifier>;
void InProcessStage::rows(const float* hand_out, int row0, int n) { StageFwd::rows(next_, hand_out, row0, n); }
bool InProcessStage::run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, int32_t* out, std::string& err) { return StageFwd::run(next_, user_, T, tokens, pos0, pool, out, err); }
bool InProcessStage::run_slot_rows(const int* rows, int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool, int32_t* out, std::string& err) { return StageFwd::run_slot_rows(next_, user_, rows, S, tokens, pos, pool, out, err); }
bool InProcessStage::commit(int n_keep, std::string& err) { return StageFwd::commit(next_, n_keep, err); }
bool InProcessStage::commit_slot_prefixes(const int* keep, std::string& err) { return StageFwd::commit_slot_prefixes(next_, keep, err); }
bool InProcessStage::wait_commit(std::string& err) { return StageFwd::wait_commit(next_, err); }
void InProcessStage::set_sampling(const archi::kernels::SamplerParams& sp) { StageFwd::set_sampling(next_, sp); }
void InProcessStage::set_slot_sampling(int slot, const archi::kernels::SamplerParams& sp) { StageFwd::set_slot_sampling(next_, slot, sp); }
void InProcessStage::set_head_sampling(bool on) { StageFwd::set_head_sampling(next_, on); }
bool InProcessStage::set_logit_bias(const std::vector<float>& bias, std::string& err) { return StageFwd::set_logit_bias(next_, bias, err); }
void InProcessStage::set_history(const int32_t* history, int history_len) { StageFwd::set_history(next_, history, history_len); }
bool InProcessStage::read_logits(int rows, float* host, std::string& err) const { return StageFwd::read_logits(next_, rows, host, err); }
bool InProcessStage::copy_logits(int t, float* host) const { return StageFwd::copy_logits(next_, t, host); }
int InProcessStage::nonfinite_row() const { return StageFwd::nonfinite_row(next_); }
int64_t InProcessStage::nonfinite_pos() const { return StageFwd::nonfinite_pos(next_); }
bool InProcessStage::nonfinite_in(int t) const { return StageFwd::nonfinite_in(next_, t); }
bool InProcessStage::window_logprobs(const int32_t* targets, int T, int64_t pos0, int32_t extra_id, std::FILE* out, std::string& err) { return StageFwd::window_logprobs(next_, targets, T, pos0, extra_id, out, err); }
const float* InProcessStage::final_R_all() const { return StageFwd::final_R_all(next_); }

}
