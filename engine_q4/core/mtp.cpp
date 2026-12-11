// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
//
// Q4 derivative of engine/core/mtp.cpp (Wave 4a Package B2): the Ops table gains the native expert kernels and the ctx samplers,
// the Self / Shared field lists the embedded-blk.40 and Language Guard state.

#include "archi/core/mtp.hpp"
#include "archi/core/coupled_draft.hpp"
#include "archi/core/on_device.hpp"
#include "archi/core/progress.hpp"
#include "archi/core/wintrace.hpp"

#include "archi/core/native_head.hpp"
#include "archi/platform/memory.hpp"
#include "runtime/core_adapters_m19_b70.hpp"
#include "runtime/core_adapters_m20_b70.hpp"
#include "runtime/mls_ext_b70.hpp"
#include "runtime/mtp_exec_driver_b70.hpp"
#include "archi/kernels/bf16_gemv.hpp"
#include "archi/kernels/cpu/expert.hpp"
#include "archi/kernels/elementwise.hpp"
#include "archi/kernels/fused_gr.hpp"
#include "archi/kernels/gr.hpp"
#include "archi/kernels/kv_q4.hpp"
#include "archi/kernels/kv_q8.hpp"
#include "archi/kernels/iq_kernels.hpp"
#include "archi/kernels/native_moe.hpp"
#include "archi/kernels/native_mmvq.hpp"
#include "archi/core/runtime.hpp"
#include "archi/kernels/native_qsa.hpp"
#include "archi/kernels/native_rope.hpp"
#include "archi/kernels/native_router.hpp"
#include "archi/kernels/ngram.hpp"
#include "archi/kernels/qsa.hpp"
#include "archi/kernels/qsa_decode_attn.hpp"
#include "archi/kernels/quantize_act.hpp"
#include "archi/kernels/rope.hpp"
#include "archi/kernels/router_top10.hpp"
#include "archi/kernels/s2_expert_grouped.hpp"
#include "archi/kernels/sampler.hpp"
#include "archi/kernels/shared_expert.hpp"
#include "archi/kernels/verify_kernels.hpp"

#include <utility>

namespace archi::core {
namespace {
namespace mx = archi_own::mtp_exec_b70;
namespace mls = archi_own::mls_ext_b70;

archi::kernels::QsaShapes shapes_of(const ModelGeometry& g) {
    return mls::shapes_of(g, [] { return archi::kernels::qsa_real_shapes(); });
}

ARCHI_DEFINE_GPU_XFER_API(LoaderGpuApi, archi::gpu);
using LoaderGpu = archi_own::core_adapters_m19_b70::GpuTransferMixin<LoaderGpuApi, archi::gpu::Event>;

struct Ops {
    using ModelGeometry = archi::core::ModelGeometry; using SessionState = archi::core::SessionState;
    using WeightTable = archi::core::WeightTable; using NativeHead = archi::core::NativeHead;
    using QsaState = archi::core::QsaState; using OnDevice = archi::core::OnDevice;
    using GraphScope = archi::core::wintrace::GraphScope; using Stream = archi::gpu::Stream;
    using Graph = archi::gpu::Graph; using Event = archi::gpu::Event; using Status = archi::gpu::Status;
    using SamplerParams = archi::kernels::SamplerParams; using GrWorkspace = archi::kernels::GrWorkspace;
    using GrShapes = archi::kernels::GrShapes; using FusedGrArgs = archi::kernels::FusedGrArgs;
    using QsaShapes = archi::kernels::QsaShapes; using QsaAttnPools = archi::kernels::QsaAttnPools;
    using MappedCopy = archi::kernels::MappedCopy; using NativeSharedWeights = archi::kernels::NativeSharedWeights;
    using SForm = archi::kernels::SForm; using LoaderGpu = archi::core::LoaderGpu;
    using NativeExpertLayout = archi::kernels::NativeExpertLayout;
    static constexpr size_t kBlob = archi::kernels::cpu::BLOB;
    static constexpr int kFusedGrMaxT = archi::kernels::kFusedGrMaxT, kCoupledHistCap = archi::core::kCoupledHistCap,
                         kVerifyMaxT = archi::kernels::kVerifyMaxT, PLE_N_HEADS = archi::kernels::PLE_N_HEADS,
                         kNativeQ8Rows = archi::kernels::kNativeQ8Rows;
    static QsaShapes shapes_of(const ModelGeometry& g) { return archi::core::shapes_of(g); }
    static auto* mtp_caps() { return &archi::core::wintrace::g_mtp_caps; }
    static void* compute_ptr() { return &Runtime::get().compute(); }
    static void compute_wait() { Runtime::get().compute().wait(); }
    static void compute_finish() { Runtime::get().finish(Runtime::get().compute()); }
    static void stop_preload() { Runtime::get().stop_preload(); }
    ARCHI_FWD_EACH(, archi::platform, advise_willneed)
    ARCHI_FWD_EACH(, archi::gpu, abandon_capture, alloc_device, alloc_host, begin_capture, copy, copy2d_async, copy_async,
        device_pointer, device_sync, end_capture, event_create, event_destroy)
    ARCHI_FWD_EACH(, archi::gpu, event_record, event_status, event_sync, free, graph_destroy, graph_launch, last_error,
        mem_info, memset, stream_create, stream_destroy, stream_fork)
    ARCHI_FWD_EACH(, archi::gpu, stream_idle, stream_join, stream_status, stream_sync)
    ARCHI_FWD_EACH(, archi::kernels, add_streams_broadcast, bf16_gemv_fp32_mmvf, bf16_gemv_fp32_mmvf_multi,
        copy_from_mapped, copy_from_mapped_multi, copy_i32_from_mapped, copy_row_to_first, coupled_draft_sample,
        coupled_draft_scratch_bytes, coupled_draft_stage, embedding_gather_dev, f32_to_bf16_bulk)
    ARCHI_FWD_EACH(, archi::kernels, force_token, fused_gr_read_multi, fused_gr_supported, fwht256_inplace_cuda,
        gather_rows, gpu_stamp, gpu_stamp_available, gr_read, gr_workspace_bytes, gr_workspace_init, gr_write_multi,
        kv_append_q4_step)
    ARCHI_FWD_EACH(, archi::kernels, kv_append_q4_steps, kv_append_q8_step, kv_append_q8_steps, kv_append_step,
        kv_ring_restore, map_ids, moe_combine, moe_group_resident, moe_grouped_s2, moe_hit_grouped_scratch_bytes,
        mtp_select, native_mmvq)
    ARCHI_FWD_EACH(, archi::kernels, native_moe_combine, native_moe_combine_enabled, native_moe_combine_multi,
        native_norm_rope_usable, native_q8_0_rows_ok, native_q8_0_to_rows, native_q8_1_bytes, native_qsa_gate_apply,
        native_qsa_rms_norm_grouped, native_qsa_rms_norm_rope, native_qsa_rms_norm_weighted, native_quantize_q8_1)
    ARCHI_FWD_EACH(, archi::kernels, native_rope_apply, native_rope_enabled, native_router_enabled, native_router_top10,
        native_router_top10_multi, ngram_rows, qsa_decode_attn_batch, qsa_decode_attn_scratch_floats, qsa_real_shapes,
        quantize_q8_0_scaled, rope_neox_apply, rope_scaling)
    ARCHI_FWD_EACH(, archi::kernels, router_top10, row_top_prob, sample_tokens, shared_expert, shared_expert_scratch_bytes,
        window_ids, native_mmvq_pair2, shared_expert_multi, shared_expert_native_bf16, sample_greedy_prob_map,
        sample_greedy_prob_map_biased, native_mmvq_supported)
    ARCHI_FWD_EACH(, archi::kernels, native_expert_grouped, native_expert_scratch_bytes, native_expert_layout, native_expert_supported,
        sample_greedy_prob_map_biased_ctx, coupled_draft_sample_ctx, quantize_q8_1_rows)
    ARCHI_FWD_EACH(, archi::core, coupled_draft_cell, coupled_draft_env, coupled_hist_base, coupled_hist_len,
        current_device, native_embed, progress_at, qsa_attn_pools, qsa_kv_format, qsa_kv_hybrid, qsa_kv_int8,
        qsa_set_kv_hybrid)
    ARCHI_FWD_EACH(, archi::core, qsa_set_kv_int8, qsa_state_bytes, qsa_state_init, qsa_state_zero)
};

#define MTP_FIELDS(F) \
    F(ms_draft, ms_draft) F(ms_prefill, ms_prefill) F(rounds, rounds) F(device, device_) F(g, g_) \
    F(ss, ss_) F(wt, wt_) F(head, head_) F(window_R, window_R_) F(max_t, max_t_) \
    F(max_drafts, max_drafts_) F(hnorm_stream, hnorm_stream_) F(top2, top2_) F(dvocab_host, dvocab_host_) F(lg_host, lg_host_) \
    F(n_vocab, n_vocab_) F(vram, vram_) F(cs, cs_) F(side, side_) F(prefill_exec, prefill_exec_) \
    F(prefill_dev_exec, prefill_dev_exec_) F(step_exec, step_exec_) F(round_exec, round_exec_) F(round_exec_c, round_exec_c_) F(step_exec_c, step_exec_c_) \
    F(round_exec_b, round_exec_b_) F(step_exec_b, step_exec_b_) F(bias_dev, bias_dev_) F(bias_dev_captured, bias_dev_captured_) \
    F(h_bias_scale, h_bias_scale_) F(m_bias_scale, m_bias_scale_) F(bias_rec, bias_rec_) \
    F(coupled_ok, coupled_ok_) F(coupled_active, coupled_active_) F(coupled_rec, coupled_rec_) F(coupled_j, coupled_j_) F(h_cparams, h_cparams_) \
    F(m_cparams, m_cparams_) F(cparams, cparams_) F(h_chist, h_chist_) F(m_chist, m_chist_) F(cring, cring_) \
    F(dinv, dinv_) F(cscratch, cscratch_) F(force_on, force_on_) F(chain_live, chain_live_) F(src_R, src_R_) \
    F(h_force, h_force_) F(m_force, m_force_) F(ev_chain, ev_chain_) F(ev_step, ev_step_) F(steps_seen, steps_seen_) \
    F(chain_n, chain_n_) F(chain_early, chain_early_) F(chain_tok, chain_tok_) F(chain_prob, chain_prob_) F(pf_dev, pf_dev_) \
    F(pf_cap, pf_cap_) F(pf_host, pf_host_) F(pf_host_cap, pf_host_cap_) F(pf_ev, pf_ev_) F(tensors, tensors_) \
    F(dense, dense_) F(owns_weights, owns_weights_) F(staging_slab, staging_slab_) F(staging_slab_bytes, staging_slab_bytes_) F(staging_events, staging_events_) \
    F(staging_event_count, staging_event_count_) F(owns_draft_head, owns_draft_head_) F(experts, experts_) F(state_arena, state_arena_) F(st, st_) \
    F(arena, arena_) F(h_tok, h_tok_) F(m_tok, m_tok_) F(h_step, h_step_) F(m_step, m_step_) \
    F(h_pos, h_pos_) F(m_pos, m_pos_) F(h_row, h_row_) F(m_row, m_row_) F(h_out, h_out_) \
    F(m_out, m_out_) F(h_prob, h_prob_) F(m_prob, m_prob_) F(dhead, dhead_) F(dvocab, dvocab_) \
    F(n_dvocab, n_dvocab_) F(rt_dir, rt_dir_) F(window, window_) F(prompt_len, prompt_len_) F(probs, probs_) \
    F(tok, tok_) F(step, step_) F(pos, pos_) F(row, row_) F(ident, ident_) \
    F(Rin, Rin_) F(R, R_) F(emb, emb_) F(en, en_) F(e2, e2_) \
    F(hn, hn_) F(h2, h2_) F(mixed, mixed_) F(inj, inj_) F(inj2, inj2_) \
    F(lo, lo_) F(rs, rs_) F(bo, bo_) F(xn, xn_) F(xq, xq_) \
    F(qfull, qfull_) F(qcur, qcur_) F(kcur, kcur_) F(vcur, vcur_) F(attn, attn_) \
    F(attn32, attn32_) F(attn_scratch, attn_scratch_) F(logits, logits_) F(w, w_) F(shared, shared_) \
    F(parts, parts_) F(y, y_) F(sample, sample_) F(own_gr, own_gr_) F(ids, ids_) \
    F(hit_slot, hit_slot_) F(hit_dst, hit_dst_) F(hit_count, hit_count_) F(out_ids, out_ids_) F(hit_xq, hit_xq_) \
    F(grp_ptr, grp_ptr_) F(grp_start, grp_start_) F(grp_counts, grp_counts_) F(hit_xs, hit_xs_) F(hit_scratch, hit_scratch_) \
    F(sh_scratch, sh_scratch_) F(x_bf16, x_bf16_) F(head_logits, head_logits_) F(dummy_inj, dummy_inj_) F(cap, cap_) \
    F(attn_scratch_floats, attn_scratch_floats_) \
    F(embedded_gguf, embedded_gguf_) F(native_experts, native_experts_) F(native_layout, native_layout_) F(nat_xq, nat_xq_) \
    F(nat_scratch, nat_scratch_) F(ctx_mask_dev, ctx_mask_dev_) F(ctx_mask_captured, ctx_mask_captured_) F(h_ctx_scale, h_ctx_scale_) \
    F(m_ctx_scale, m_ctx_scale_) F(ends_ja_mask_dev, ends_ja_mask_dev_) F(ends_ja_captured, ends_ja_captured_) \
    F(ctx_row_is_step0, ctx_row_is_step0_)
#define MTP_FIELD(n, m) .n = m,
#define MTP_SELF(S) mx::Self<Ops, decltype(tensors_)> S{MTP_FIELDS(MTP_FIELD)}
#define MTP_SHARED(V, p) mx::Shared<Ops, decltype(tensors_)> V = (p) != nullptr ? mx::Shared<Ops, decltype(tensors_)>{ \
        (p)->device_, (p)->g_, (p)->dense_, (p)->experts_, &(p)->tensors_, &(p)->rt_dir_, (p)->head_, (p)->n_vocab_, \
        (p)->dhead_, (p)->dvocab_, &(p)->dvocab_host_, (p)->n_dvocab_, (p)->embedded_gguf_, (p)->native_experts_, \
        (p)->native_layout_} : mx::Shared<Ops, decltype(tensors_)>{}
}

MtpDrafter::~MtpDrafter() { MTP_SELF(self); mls::mtp_destroy<Ops>(self); }
const float* MtpDrafter::f32(const char* name) const { return mx::tensor_f32(tensors_, dense_, name); }
const uint16_t* MtpDrafter::bf16(const char* name) const { return mx::tensor_bf16(tensors_, dense_, name); }
int MtpDrafter::q8_type(const char* name) const { return mx::tensor_q8_type<Ops>(tensors_, name); }
const void* MtpDrafter::q8(const char* name) const { return mx::tensor_q8(tensors_, dense_, name); }
bool MtpDrafter::top2_env() { return mx::top2_env(); }
void MtpDrafter::record_top2(int j) { MTP_SELF(self); mx::record_top2(self, j); }
bool MtpDrafter::setup_coupled(std::string& err) { MTP_SELF(self); return mx::setup_coupled(self, err); }
void MtpDrafter::set_draft_sampling(const archi::kernels::SamplerParams& sp) { MTP_SELF(self); mls::mtp_set_draft_sampling<Ops>(self, sp); }
void MtpDrafter::set_draft_bias(const float* d_bias, const float* h_scale, const float* m_scale) { MTP_SELF(self); mls::mtp_set_draft_bias<Ops>(self, d_bias, h_scale, m_scale); }
void MtpDrafter::set_draft_ctx_bias(const uint32_t* d_ctx_mask, const float* h_ctx_scale, const float* m_ctx_scale, const uint32_t* d_ends_ja_mask) { MTP_SELF(self); mx::set_draft_ctx_bias<Ops>(self, d_ctx_mask, h_ctx_scale, m_ctx_scale, d_ends_ja_mask); }
void MtpDrafter::set_draft_history(const int32_t* tail, int64_t n_tail, int32_t next) { MTP_SELF(self); mls::mtp_set_draft_history<Ops>(self, tail, n_tail, next); }

bool MtpDrafter::load(const std::string& rt_dir, const ModelGeometry& g, SessionState& ss, int max_t, std::string& err, int64_t window, const MtpDrafter* shared) {
    MTP_SELF(self); MTP_SHARED(sh, shared);
    return mls::mtp_clear_staging_guard(self, [&] { return mx::load(self, rt_dir, g, ss, max_t, err, window, shared != nullptr ? &sh : nullptr); });
}

uint64_t MtpDrafter::bind_bytes(uint64_t head_row_bytes, int64_t n_vocab) const {
    return mx::bind_bytes<Ops>(rt_dir_, max_t_, head_logits_ != nullptr, dhead_ != nullptr, owns_draft_head_, cparams_ != nullptr, head_row_bytes, n_vocab);
}

bool MtpDrafter::bind(const WeightTable& wt, const NativeHead* head, const float* window_R, std::string& err, const MtpDrafter* shared) {
    MTP_SELF(self); MTP_SHARED(sh, shared);
    return mx::bind(self, wt, head, window_R, err, shared != nullptr ? &sh : nullptr);
}

bool MtpDrafter::record_forward(int T, int step_row0, archi::gpu::Stream cs, std::string& err, bool rest_only) { MTP_SELF(self); return mx::record_forward(self, T, step_row0, cs, err, rest_only); }
bool MtpDrafter::capture_prefill(int T, std::string& err) { MTP_SELF(self); return mx::capture_prefill(self, T, err); }
bool MtpDrafter::capture_prefill_dev(int T, std::string& err) { MTP_SELF(self); return mx::capture_prefill_dev(self, T, err); }
bool MtpDrafter::capture_round(int T, bool coupled, std::string& err) { MTP_SELF(self); return mx::capture_round(self, T, coupled, err); }
bool MtpDrafter::capture_step(int j, bool coupled, std::string& err) { MTP_SELF(self); return mx::capture_step(self, j, coupled, err); }
void MtpDrafter::kv_restore(int64_t upto) { MTP_SELF(self); mx::kv_restore(self, upto); }
bool MtpDrafter::idle(std::string& err) { MTP_SELF(self); return mx::idle(self, err); }
bool MtpDrafter::prepare_prefill(std::string& err) { MTP_SELF(self); return mx::prepare_prefill(self, err); }
bool MtpDrafter::warmup_cold_jit(std::string& err) { MTP_SELF(self); return mx::warmup_cold_jit(self, err); }
bool MtpDrafter::prefill(const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err, bool sync) { MTP_SELF(self); return mx::prefill(self, R_rows, next_tokens, n, cell0, err, sync); }
bool MtpDrafter::draft(int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err, float* probs, const More& more, int* n_drafts) { MTP_SELF(self); return mx::draft(self, T, tokens, p, a, drafts, err, probs, more, n_drafts); }
bool MtpDrafter::stage_source_R(int T, std::string& err) { MTP_SELF(self); return mx::stage_source_R(self, T, err); }
bool MtpDrafter::prepare_chain(std::string& err) { MTP_SELF(self); return mx::prepare_chain(self, err); }
bool MtpDrafter::chain_launch(int T, const int32_t* tokens, int64_t p, int a, const int32_t* force, int n_force, int n_out, int n_early, std::string& err) { MTP_SELF(self); return mx::chain_launch(self, T, tokens, p, a, force, n_force, n_out, n_early, err); }
int MtpDrafter::chain_outputs_ready(std::string& err) { MTP_SELF(self); return mx::chain_outputs_ready(self, err); }
int MtpDrafter::chain_poll(std::string& err) { MTP_SELF(self); return mx::chain_poll(self, err); }
bool MtpDrafter::draft_first(int T, const float* R_row, int32_t token, int64_t cell, int32_t* drafts, std::string& err, float* probs, const More& more, int* n_drafts) { MTP_SELF(self); return mx::draft_first(self, T, R_row, token, cell, drafts, err, probs, more, n_drafts); }
void MtpDrafter::set_draft_vocab_override(const std::string& path) { mx::cli_draft_vocab_override() = path; }

}
