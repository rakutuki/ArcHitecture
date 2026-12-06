// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/runtime/verify_m18_b70.hpp - ArcHitecture Phase 18 Wave 2 (Track H1): the generic host plumbing that was left in
// src/core/verify.cpp - profile-accumulator copies, StageBatch marshalling, geometry copy, weight lookup and the
// mapped-buffer allocation.  Everything is a template over the caller's types (zero strata/, zero SYCL).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace archi_own::verify_m18_b70 {

// ---- VerifyProfileAcc <-> Verifier::prof_sum_ (double[2][P]) ----------------------------------------------------
template <class Acc, size_t P>
void load_prof(Acc& acc, const double (&sum)[2][P], int64_t windows) {
    for (int k = 0; k < 2; ++k)
        for (size_t i = 0; i < P; ++i) acc.prof_sum[k][i] = sum[k][i];
    acc.prof_windows = windows;
}
template <class Acc, size_t P>
void store_prof(const Acc& acc, double (&sum)[2][P], int64_t& windows) {
    for (int k = 0; k < 2; ++k)
        for (size_t i = 0; i < P; ++i) sum[k][i] = acc.prof_sum[k][i];
    windows = acc.prof_windows;
}
template <size_t P>
void clear_prof(double (&sum)[2][P], int64_t& windows) {
    for (auto& r : sum) for (double& d : r) d = 0;
    windows = 0;
}
// Verifier::absorb_stats: move `o`'s profile sums into `a`.
template <size_t P>
void absorb_prof(double (&a)[2][P], int64_t& aw, double (&o)[2][P], int64_t& ow) {
    for (int k = 0; k < 2; ++k)
        for (size_t i = 0; i < P; ++i) { a[k][i] += o[k][i]; o[k][i] = 0; }
    aw += ow;
    ow = 0;
}

// ---- ModelGeometry -> VerifyGeometry ------------------------------------------------------------------------------
template <class V, class G>
V geometry_of(const G& g, int64_t n_vocab) {
    V v;
    v.n_embd = g.n_embd; v.hc = g.hc; v.hc_lr = g.hc_lr; v.ssm_conv_channels = g.ssm_conv_channels;
    v.ssm_value_dim = g.ssm_value_dim; v.ssm_v_heads = g.ssm_v_heads; v.n_head = g.n_head; v.head_dim = g.head_dim;
    v.n_head_kv = g.n_head_kv; v.idx_q_heads = g.idx_q_heads; v.idx_key_dim = g.idx_key_dim;
    v.n_gdn_layers = g.n_gdn_layers(); v.n_qsa_layers = g.n_qsa_layers(); v.n_layers = g.n_layers;
    v.n_expert = g.n_expert; v.n_ff = g.n_ff; v.n_vocab = n_vocab;
    return v;
}

// ---- QsaShapes override from the geometry -------------------------------------------------------------------------
template <class S, class G>
void apply_qsa_geometry(S& s, const G& g) {
    s.n_head = g.n_head;
    s.n_head_kv = g.n_head_kv;
    s.head_dim = g.head_dim;
    s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
}

// ---- StageBatchParams / StageBatchBuffers marshalling ------------------------------------------------------------
template <class P>
P make_stage_params(int max_t, int64_t k_step_count, bool ple_active, int64_t ple_n_heads) {
    P p;
    p.max_t = max_t;
    p.k_step_count = k_step_count;
    p.ple_active = ple_active;
    p.ple_n_heads = ple_n_heads;
    return p;
}
template <class B, class Tok, class Step, class Pos, class Ple, class Cb, class Seq, class Fl, class FlA, class FlB,
          class LTok, class LPos, class LRows>
B make_stage_buffers(Tok h_tok, Step h_step, Pos h_pos, Ple h_ple, Cb h_commitb, Seq h_seq, Fl h_flag, FlA h_flagA,
                     FlB h_flagB, LTok last_tokens, LPos last_pos_b, LRows last_rows) {
    B b;
    b.h_tok = h_tok; b.h_step = h_step; b.h_pos = h_pos; b.h_ple = h_ple; b.h_commitb = h_commitb;
    b.h_seq = h_seq; b.h_flag = h_flag; b.h_flagA = h_flagA; b.h_flagB = h_flagB;
    b.last_tokens = last_tokens; b.last_pos_b = last_pos_b; b.last_rows = last_rows;
    return b;
}

// ---- PlanSlotView -> the plan sink ---------------------------------------------------------------------------------
template <class Sink, class View>
void copy_plan_view(Sink& sink, const View& v) {
    sink.counts = v.counts; sink.start = v.start; sink.dst = v.dst; sink.tok = v.tok;
    sink.ptr = v.ptr; sink.ptr2 = v.ptr2; sink.start2 = v.start2;
    sink.staging = v.staging; sink.staging_cap = v.staging_cap;
}

// ---- weight lookup -------------------------------------------------------------------------------------------------
template <class LayerViewT>
auto need_weight(const LayerViewT& v, const char* suffix, std::string& err) -> decltype(v.get(suffix)) {
    auto r = v.get(suffix);
    if (r == nullptr && err.empty()) err = v.name(suffix) + " is missing";
    return r;
}
template <class WeightRefT>
bool native_ok(const WeightRefT* w, const std::string& name, std::string& err) {
    if (w == nullptr) return false;
    if (w->native_data == nullptr) {
        err = "verify: " + name + " is not served natively (run with --native)";
        return false;
    }
    return true;
}

// ---- zeroed host-mapped buffer (ops: alloc_host(void**,size_t), device_pointer(void**,void*)) ------------------
template <class Ops>
bool mapped_zeroed(size_t bytes, void** h, void** d, const Ops& ops) {
    if (!ops.alloc_host(h, bytes)) return false;
    std::memset(*h, 0, bytes);
    return ops.device_pointer(d, *h);
}

// ---- Status -> state enums (any enum with Done / Failed / Pending) --------------------------------------------
template <class To, class From>
To map_status(From st, From done, From failed) {
    return st == done ? To::Done : st == failed ? To::Failed : To::Pending;
}

}  // namespace archi_own::verify_m18_b70

// ---- the member / method binding tables the window driver reaches through VW_BIND (names only; expanded in verify.cpp) ----
#define VW_FIELDS(X) \
    X(R_) X(always_publish_) X(arena_) X(arena_b_) X(attn32_) X(attn_) X(attn_scratch_) \
    X(attn_scratch_floats_) X(b_k_) X(b_last_) X(b_out_) X(b_running_) X(b_steps_) X(batch_rec_) \
    X(beta_L_) X(bo_) X(brow_) X(cap_) X(captured_last_) X(commit_) X(commit_bm_) \
    X(commit_done_) X(commit_exec_) X(commit_live_) X(commitb_) X(copy_) X(cs_) X(cur_layer_) \
    X(device_) X(device_plan_) X(df_branch_) X(df_side_) X(emb_) X(ev_commit_) X(ev_done_) \
    X(exec_) X(exec_bm_) X(exec_nopcie_) X(exec_res_) X(ext_stream_) X(fetch_branch_) X(fetch_side_) \
    X(fl_T_) X(fl_active_) X(fl_flush_ms_) X(fl_k_) X(fl_launch_ms_) X(fl_prof_) X(fl_since_ms_) \
    X(fl_total_) X(g_) X(gate_L_) X(graph_bytes_max_) X(graph_free0_) X(groups_) X(h_L_) \
    X(h_commit_) X(h_commitb_) X(h_flagA_) X(h_flagB_) X(h_flag_) X(h_ids_) X(h_nf_) \
    X(h_out_) X(h_plan_) X(h_ple_) X(h_pos_) X(h_route_) X(h_seq_) X(h_step_) \
    X(h_tok_) X(h_w_) X(h_x_) X(h_ymiss_) X(had_sh_) X(had_sx_) X(hand_in_) \
    X(hand_out_) X(head_) X(head_inj_) X(head_logits_) X(head_mixed_) X(head_sampling_) X(hist_d_) \
    X(hist_len_) X(hist_snap_) X(hit_count_) X(hit_dst_) X(hit_out_) X(hit_scratch_) X(hit_slot_) \
    X(hit_xq_) X(hit_xs_) X(hits_) X(ids_) X(idx_raw_L_) X(inj2_) X(inj_) \
    X(kPcieGroupRows) X(kProfPer) X(kStagingBlobs) X(kcur_) X(last_batch_) X(last_pos0_) X(last_pos_b_) \
    X(last_t_) X(last_tokens_) X(lb_) X(le_) X(lo_) X(logits_) X(m_commit_) \
    X(m_commitb_) X(m_flagA_) X(m_flagB_) X(m_flag_) X(m_ids_) X(m_nf_) X(m_out_) \
    X(m_plan_) X(m_ple_) X(m_pos_) X(m_route_) X(m_seq_) X(m_step_) X(m_tok_) \
    X(m_w_) X(m_x_) X(m_ymiss_) X(max_blocks_) X(max_t_) X(mixed_) X(ms_commit) \
    X(ms_host) X(ms_pool) X(ms_wait) X(n_vocab_) X(nat_xq_) X(nat_xr_) X(next_) \
    X(no_pcie_) X(one_) X(parts_) X(pl_prestaged_) X(pl_prev_) X(plan_) X(plan_i32_) \
    X(ple_) X(ple_key_) X(ple_val_) X(pos_) X(prof_) X(prof_h_) X(prof_on_) \
    X(prof_pin_) X(qcur_) X(qfull_) X(qidx_) X(qkv_L_) X(recording_nopcie_) X(recording_res_) \
    X(res_graph_) X(rfuse_ctr_) X(route_rec_) X(row_base_) X(rr_stats_) X(rs_) X(sampling_) \
    X(scores_) X(seg_out_) X(segmented_) X(segs_) X(sel_) X(sh_bf16_) X(sh_g_) \
    X(sh_gate_) X(sh_up_) X(shared_) X(sink_) X(skip_) X(slot_off_d_) X(slot_sp_) \
    X(slots_) X(split_) X(ss_) X(staging_) X(step_) X(tail_snap_) X(tail_snap_b_) \
    X(tok_) X(vcur_) X(w_) X(windows) X(wt_) X(xn_) X(xq_) \
    X(y_) X(y_dummy_) X(z_)
#define VW_METHODS(X) \
    X(accumulate_profile) X(all_resident) X(batch_key) X(capture) X(capture_commit) X(capture_nopcie) X(capture_res) \
    X(handoff_floats) X(last_stage) X(nan_guard_on) X(note_nonfinite) X(pl_stage) X(ple_stage) X(record_window) \
    X(sample_rows) X(set_plan_slot) X(stage_batch) X(tune_device)
#define VW_B_F(n) decltype((n)) n;
#define VW_B_FI(n) n,
#define VW_B_M(n) auto vwm_##n = [this](auto&&... a) -> decltype(auto) { return n(std::forward<decltype(a)>(a)...); };
#define VW_B_MF(n) decltype(vwm_##n)& n;
#define VW_B_MI(n) vwm_##n,
#define VW_BIND(b) \
    VW_METHODS(VW_B_M) \
    auto vwf_publish = &Verifier::publish_plan; auto vwf_fetch = &Verifier::fetch_dma; \
    struct { Verifier* self; decltype(vwf_publish)& publish_plan_fp; decltype(vwf_fetch)& fetch_dma_fp; \
             VW_FIELDS(VW_B_F) VW_METHODS(VW_B_MF) } b{this, vwf_publish, vwf_fetch, VW_FIELDS(VW_B_FI) VW_METHODS(VW_B_MI)}
