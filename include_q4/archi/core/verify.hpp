// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdio>

#include "runtime/verify_helpers_b70.hpp"
#include "runtime/runtime_control_b70.hpp"   // Wave 3c: RuntimeControlState (per-slot Language Guard scales)
#include "archi/core/expert_source.hpp"
#include "archi/core/layer.hpp"
#include "archi/core/session.hpp"
#include "archi/kernels/sampler.hpp"
#include "archi/kernels/loop_bridge_q4.hpp"
#include "memory/q4_uma_direct_loader.hpp"

#include "archi/core/gpu.hpp"

#include <cstdint>
#include <chrono>
#include <map>
#include <string>
#include <vector>

namespace archi::core {

class NativeHead;

using PoolMultiFn = void (*)(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                             int64_t layer);

struct VerifyHits {
    const int32_t* d_res = nullptr;
    const uint8_t* cache_base = nullptr;
    const uint64_t* slot_off = nullptr;
    int64_t n_slots = 0;
    int64_t blob = 0;
    const int32_t* h_res = nullptr;

};

class Verifier;

class StageLink {
public:
    virtual ~StageLink() = default;

    virtual void rows(const float* hand_out, int row0, int n) = 0;

    virtual bool run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, int32_t* out, std::string& err) = 0;
    virtual bool run_slot_rows(const int* rows, int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool,
                               int32_t* out, std::string& err) = 0;
    virtual bool commit(int n_keep, std::string& err) = 0;
    virtual bool commit_slot_prefixes(const int* keep, std::string& err) = 0;
    virtual bool wait_commit(std::string& err) = 0;
    virtual void set_sampling(const archi::kernels::SamplerParams& sp) = 0;
    virtual void set_slot_sampling(int slot, const archi::kernels::SamplerParams& sp) = 0;
    virtual void set_head_sampling(bool on) = 0;
    virtual bool set_logit_bias(const std::vector<float>& bias, std::string& err) = 0;

    virtual void set_history(const int32_t* history, int history_len) = 0;
    virtual bool read_logits(int rows, float* host, std::string& err) const = 0;
    virtual bool copy_logits(int t, float* host) const = 0;

    virtual int nonfinite_row() const = 0;
    virtual int64_t nonfinite_pos() const = 0;
    virtual bool nonfinite_in(int t) const = 0;

    virtual bool window_logprobs(const int32_t* targets, int T, int64_t pos0, int32_t extra_id, std::FILE* out,
                                 std::string& err) = 0;

    virtual const float* final_R_all() const = 0;
};

class InProcessStage final : public StageLink {
public:
    void bind(Verifier* next, void* pool_user) { next_ = next; user_ = pool_user; }
    void rows(const float* hand_out, int row0, int n) override;
    bool run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, int32_t* out, std::string& err) override;
    bool run_slot_rows(const int* rows, int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool,
                       int32_t* out, std::string& err) override;
    bool commit(int n_keep, std::string& err) override;
    bool commit_slot_prefixes(const int* keep, std::string& err) override;
    bool wait_commit(std::string& err) override;
    void set_sampling(const archi::kernels::SamplerParams& sp) override;
    void set_slot_sampling(int slot, const archi::kernels::SamplerParams& sp) override;
    void set_head_sampling(bool on) override;
    bool set_logit_bias(const std::vector<float>& bias, std::string& err) override;
    void set_history(const int32_t* history, int history_len) override;
    bool read_logits(int rows, float* host, std::string& err) const override;
    bool copy_logits(int t, float* host) const override;
    int nonfinite_row() const override;
    int64_t nonfinite_pos() const override;
    bool nonfinite_in(int t) const override;
    bool window_logprobs(const int32_t* targets, int T, int64_t pos0, int32_t extra_id, std::FILE* out,
                         std::string& err) override;
    const float* final_R_all() const override;

private:
    Verifier* next_ = nullptr;
    void* user_ = nullptr;
};

/// Wave 5b P2/P4: everything the Adaptive Looped Core adds to a Verifier.  Default state = off: no pointer set, 0 B allocated, and
/// record_window / the run drivers take their stock paths (0-ULP).  Filled by init_verifier only for a full-model single-GPU stage while
/// archi::kernels::loop_runtime_active().  A plain struct behind Verifier::loop() so the window driver (which only sees the VW_BIND
/// fields of the mainline binder) reaches it through `vwb.self`.
struct LoopState {
    static constexpr int kSegs = 6;               ///< 0 = the whole window as one graph (Fixed), 1..5 = the Auto sub-graphs
    static constexpr int kPhases = 3;             ///< graph variants: 0 = standard (doorbells), 1 = all-resident, 2 = no PCIe
    static constexpr int kCoreBegin = 12, kCoreEnd = 28;   ///< Core segment of Qwen4 (Prelude 0..11, Coda 28..39)
    static constexpr int kMixers = 4;             ///< QSA layers 15, 19, 23, 27
    static constexpr int kSpans = 8;              ///< slot runs of a window
    static constexpr int kWinBlocks = 4;          ///< idx rows a window can touch (kLoopMaxSnapBlocks)
    static constexpr int kTokBlocks = 2;          ///< idx rows one token can touch (its block and the spare)
    enum Seg { kWhole = 0, kP0 = 1, kP1 = 2, kP2 = 3, kCodaFast = 4, kCodaCommit = 5 };

    bool on = false;
    bool auto_mode = false;                       ///< Auto gear (4 sub-graphs, host decisions); else Fixed (one static graph)
    int passes = 1;                               ///< Fixed: the exact pass count; Auto: the most passes
    float tau1 = 0.0f, tau2 = 0.0f, cd_omega = 0.0f;
    bool cd_prev = false, cd_rms_match = true, cd_per_stream = true;
    int rec_seg = 0;                              ///< the Seg record_window is recording right now

    void* arena = nullptr;                        ///< the one device arena of all the buffers below
    uint64_t arena_bytes = 0;
    float *S_prelude = nullptr, *S_0 = nullptr, *S_prev = nullptr, *S_penult = nullptr, *out_adapt = nullptr;   ///< [max_t][8192]
    float* pre_snap_gdn = nullptr;                ///< [12 Core GDN layers][gdn_floats]: the state before the token (W == 1 self-commit only)
    float *p1_snap_k = nullptr, *p1_snap_v = nullptr;   ///< [4 Core QSA][max_t][NKV*HD]: the pass-0 anchor cells
    float *qkv_loop = nullptr, *h_loop = nullptr, *gate_loop = nullptr, *beta_loop = nullptr, *idx_raw_loop = nullptr;
    float *idx_win_tail = nullptr, *idx_win_pooled = nullptr, *idx_tok_tail = nullptr, *idx_tok_pooled = nullptr;
    int32_t *idx_win_bpos = nullptr, *idx_tok_bpos = nullptr;
    uint16_t *idx_win_pooled_bf16 = nullptr, *idx_tok_pooled_bf16 = nullptr;
    float *syn1_dev = nullptr, *syn2_dev = nullptr;
    float *h_syn1 = nullptr, *m_syn1 = nullptr, *h_syn2 = nullptr, *m_syn2 = nullptr;   ///< host-mapped 4 * max_t bytes each
    archi::kernels::LoopBridgeScratch sc;
    int64_t core_gdn0 = 0, n_core_gdn = 0, core_qsa0 = 0;   ///< Core GDN ordinals (9..20) and the first Core QSA ordinal (3)
    uint64_t gdn_floats = 0;

    archi::gpu::Graph* g[kPhases][kSegs][9] = {};          ///< Auto sub-graphs (seg 1..5); the Fixed graph is exec_ / exec_res_ / exec_nopcie_
    std::map<std::vector<int>, archi::gpu::Graph*> bm[kSegs];   ///< batch sub-graphs, same key as exec_bm_ (seg 1..5)
    std::map<std::vector<int>, bool> bm_res;      ///< true when bm[..][key] was recorded all-resident (zero-doorbell)
    std::vector<int> lay[kSegs];                  ///< layers_of(seg), filled once at allocation: the host's doorbell instances per segment

    /// The layers a segment runs, instance by instance, in graph order (the host's ring k = index + 1 per group).
    std::vector<int> layers_of(int seg, int n_layers) const {
        std::vector<int> v;
        auto add = [&](int a, int b) { for (int l = a; l < b; ++l) v.push_back(l); };
        if (seg == kWhole) {
            add(0, kCoreEnd);
            for (int p = 1; p < passes; ++p) add(kCoreBegin, kCoreEnd);
            add(kCoreEnd, n_layers);
        } else if (seg == kP0) add(0, kCoreEnd);
        else if (seg == kP1 || seg == kP2) add(kCoreBegin, kCoreEnd);
        else add(kCoreEnd, n_layers);
        return v;
    }
};

class Verifier {
public:
    Verifier() = default;
    ~Verifier();
    LoopState& loop() { return loop_; }
    const LoopState& loop() const { return loop_; }
    bool loop_on() const { return loop_.on; }
    void loop_free();
    Verifier(const Verifier&) = delete;
    Verifier& operator=(const Verifier&) = delete;

    void diag(std::FILE* f) const;

    static void tune_device(const ModelGeometry& g, void* stream);

    bool init(const WeightTable& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits,
              const NativeHead* head, int max_t, std::string& err);

    bool run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out, std::string& err);

    bool captured_last() const { return captured_last_; }

    bool window_fits(int T) const;

    bool read_logits(int rows, float* host, std::string& err) const;

    void set_sampling(const archi::kernels::SamplerParams& sp) {
        sampling_ = sp;
        sampling_.logit_bias = logit_bias_host_.empty() ? nullptr : logit_bias_device_;
        archi::runtime::verify_forward_next(next_, [&](auto& n) { n.set_sampling(sp); });
    }

    bool set_logit_bias(const std::vector<float>& bias, std::string& err);

    const float* logit_bias_device() const { return logit_bias_host_.empty() ? nullptr : logit_bias_device_; }

    void set_bias_scale(float s) {
        sampling_.bias_scale = s;
        archi::runtime::verify_forward_next(next_, [&](auto& n) { n.set_sampling(sampling_); });
    }

    // Wave 3b-2 (Q4 overlay): context-dependent soft penalty hooks (row-conditional via prev_ja_mask bit per window row).
    // The StageLink interface only carries set_sampling, so the whole sampling_ (ctx fields included) is forwarded, as set_bias_scale does.
    void set_ctx_bias(const uint32_t* mask, float scale, uint32_t prev_ja_mask) {
        sampling_.ctx_bias_mask = mask;
        sampling_.ctx_bias_scale = scale;
        sampling_.ctx_prev_ja_mask = prev_ja_mask;
        archi::runtime::verify_forward_next(next_, [&](auto& n) { n.set_sampling(sampling_); });
    }
    void set_ctx_prev_ja_mask(uint32_t prev_ja_mask) {
        sampling_.ctx_prev_ja_mask = prev_ja_mask;
        archi::runtime::verify_forward_next(next_, [&](auto& n) { n.set_sampling(sampling_); });
    }
    void set_ctx_bias_scale(float scale) {
        sampling_.ctx_bias_scale = scale;
        archi::runtime::verify_forward_next(next_, [&](auto& n) { n.set_sampling(sampling_); });
    }

    void set_history(const int32_t* history, int history_len) {
        hist_d_ = history;
        hist_len_ = history_len;
        archi::runtime::verify_forward_next(next_, [&](auto& n) { n.set_history(history, history_len); });
    }

    void set_head_sampling(bool on) {
        head_sampling_ = on;
        archi::runtime::verify_forward_next(next_, [&](auto& n) { n.set_head_sampling(on); });
    }

    void set_stage(int64_t layer_begin, int64_t layer_end, const float* handoff_in, float* handoff_out) {
        lb_ = layer_begin; le_ = layer_end; hand_in_ = handoff_in; hand_out_ = handoff_out;
    }

    void set_next(Verifier* next, void* next_user) {
        local_next_.bind(next, next_user);
        next_ = next != nullptr ? &local_next_ : nullptr;
    }

    static int64_t handoff_floats(const ModelGeometry& g) { return (int64_t) g.hc * g.n_embd + g.n_embd + g.hc; }

    void accept_rows(const float* from, int row0, int n);

    bool commit(int n_keep, std::string& err);

    void add_routing(float* usage, int64_t n_expert, int rows) const;

    void set_route_record(bool on) { route_rec_ = on; }

    static void set_commit_async(bool on);

    bool wait_commit(std::string& err);

    void set_stream(archi::gpu::Stream s) { ext_stream_ = s; }

    void set_always_publish(bool on) { always_publish_ = on; }
    archi::gpu::Stream stream() const { return cs_; }
    int device() const { return device_; }

    bool capture_all(std::string& err);
    bool pl_launch(int T, const int32_t* tokens, int64_t pos0, std::string& err);

    bool prestage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2], std::string& err);

    int service(PoolMultiFn pool, void* user, std::string& err);
    bool in_flight() const { return fl_active_; }

    bool done(std::string& err);

    bool pl_finish(int32_t* out, std::string& err);

    bool pl_commit_async(int n_keep, std::string& err);

    void absorb_stats(Verifier& o);

    void diag_pipelined(std::FILE* f, const char* name) const;

    bool init_slots(const std::vector<SessionState*>& slots, std::string& err);
    int n_slots() const { return (int) slots_.size(); }

    bool run_slots(int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool, void* user, int32_t* out,
                   std::string& err);

    bool run_slot_rows(const int* rows, int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool, void* user,
                       int32_t* out, std::string& err);

    bool commit_slots(std::string& err);

    bool commit_slot_prefixes(const int* keep, std::string& err);

    void set_batch_graph_limit(size_t n) { batch_graph_limit_ = n; }

    bool batch_launch(int base, int S, const int32_t* tokens, const int64_t* pos, std::string& err);

    int batch_poll(PoolMultiFn pool, void* user, std::string& err);
    bool batch_busy() const { return b_running_; }
    const int32_t* batch_out() const { return b_out_; }
    bool last_stage() const { return g_ != nullptr && le_ == g_->n_layers; }

    void set_slot_sampling(int slot, const archi::kernels::SamplerParams& sp) {
        archi::runtime::verify_assign_slot(slot_sp_, slot, sp);
        archi::runtime::verify_forward_next(next_, [&](auto& n) { n.set_slot_sampling(slot, sp); });
    }

    // ---- Wave 3c (Track A): per-slot Language Guard / penalties for --batch windows (Q4 overlay) ----
    // A window row of slot b is resampled (sample_rows) with b's own bias vector, context mask, scales and recent-token
    // history; a row that needs none of them keeps the graph's greedy argmax (no extra kernel).  Nothing here is shared
    // between slots, so one slot's guard can never leak into another's rows.

    /// The ends-in-Japanese id bitset (host-readable, n_vocab bits; shared and read-only): row t's "previous token ends in
    /// Japanese" decision for the context bias is read from it with last_tokens_[t].  null: no context bias.
    void set_ends_ja_host_mask(const uint32_t* h_mask) { ends_ja_mask_h_ = h_mask; }
    /// Arms slot's guard: `host_bias` (n_vocab floats, when has_bias) is uploaded to the slot's own device vector (allocated
    /// on first use); `host_ctx_words` (ctx_word_count words, when has_ctx_bias) is copied to the slot's own host-mapped mask.
    /// The scales are what sample_rows applies until set_slot_rt_scales changes them.
    bool set_slot_lang_guard(int slot, const float* host_bias, bool has_bias, const uint32_t* host_ctx_words,
                             size_t ctx_word_count, bool has_ctx_bias, float bias_scale, float ctx_bias_scale,
                             std::string& err);
    /// The current scales of slot's guard (written through host-mapped memory: the slot's drafter graphs see them too).
    void set_slot_rt_scales(int slot, float bias_scale, float ctx_bias_scale);
    /// Wave 3c + R2: per-slot Control Vector scale (written to host-mapped USM; isolated across parallel batch slots).
    void set_slot_cvec_scale(int slot, float scale);
    /// Rank-2: per-slot first/second axis scales (the single-scale overload forwards (scale, scale)).
    void set_slot_cvec_scales(int slot, float scale1, float scale2);
    /// Disarms slot's guard (flags and scales zero; the buffers stay for the next request).
    void clear_slot_lang_guard(int slot);
    /// Slot's last tokens (oldest first, at most 256 kept) for its repetition / frequency / presence penalties; count 0 clears.
    bool set_slot_recent(int slot, const int32_t* recent_ids, int count, std::string& err);

    /// What slot's own drafter binds (MtpDrafter::set_draft_bias / set_draft_ctx_bias); null where the slot has none.
    const float* slot_logit_bias_dev(int slot) const { return in_slots(slot) && slot_has_bias_[(size_t) slot] ? slot_logit_bias_dev_[(size_t) slot] : nullptr; }
    const float* slot_bias_scale_host(int slot) const { return in_slots(slot) && slot_rt_ctl_h_[(size_t) slot] ? &slot_rt_ctl_h_[(size_t) slot]->bias_scale : nullptr; }
    const float* slot_bias_scale_mapped(int slot) const { return in_slots(slot) && slot_rt_ctl_m_[(size_t) slot] ? &slot_rt_ctl_m_[(size_t) slot]->bias_scale : nullptr; }
    const uint32_t* slot_ctx_mask_mapped(int slot) const { return in_slots(slot) && slot_has_ctx_bias_[(size_t) slot] ? slot_ctx_mask_m_[(size_t) slot] : nullptr; }
    const float* slot_ctx_scale_host(int slot) const { return in_slots(slot) && slot_rt_ctl_h_[(size_t) slot] ? &slot_rt_ctl_h_[(size_t) slot]->ctx_bias_scale : nullptr; }
    const float* slot_ctx_scale_mapped(int slot) const { return in_slots(slot) && slot_rt_ctl_m_[(size_t) slot] ? &slot_rt_ctl_m_[(size_t) slot]->ctx_bias_scale : nullptr; }

    bool copy_logits(int t, float* host) const;
    int64_t vocab() const { return n_vocab_; }

    int nonfinite_row() const { return next_ != nullptr && !last_stage() ? next_->nonfinite_row() : nf_row_; }
    int64_t nonfinite_pos() const { return next_ != nullptr && !last_stage() ? next_->nonfinite_pos() : nf_pos_; }

    bool nonfinite_in(int t) const {
        return (next_ != nullptr && !last_stage()) ? next_->nonfinite_in(t)
                                                   : archi::runtime::verify_mask_bit(nf_mask_, t);
    }
    static bool nan_guard_on();

    bool window_logprobs(const int32_t* targets, int T, int64_t pos0, int32_t extra_id, std::FILE* out,
                         std::string& err);

    const float* final_R(int t) const;
    const float* final_R_all() const { return next_ ? next_->final_R_all() : R_; }

    GpuPlanSink* plan_sink() { return &sink_; }

    void set_split(bool on) { split_ = on; }

    void set_pcie_mode(int mode) { sink_.pcie_mode = mode; }
    /// Wave 6 Stage S1-2: on partial UMA residency, read cold experts directly into a host-USM staging slab via
    /// FILE_FLAG_NO_BUFFERING (zero OS page-cache / WorkingSet bloat, zero copy-queue DMA). No-op on discrete GPUs.
    void set_uma_cold_source(const std::string& file_path, const uint8_t* arena_base, uint64_t arena_bytes, bool vision_enabled = false);
    bool uma_cold_reader_active() const { return uma_host_staging_ != nullptr && uma_cold_reader_.is_open(); }
    archi_own::q4_uma_io::DirectColdReader& uma_cold_reader() { return uma_cold_reader_; }

    bool fetch_branch() const { return fetch_branch_; }

    double ms_wait = 0, ms_pool = 0, ms_host = 0, ms_commit = 0;
    int64_t windows = 0;

    std::string profile_report();

    void set_no_pcie(bool v) { no_pcie_ = v; }

private:
    LoopState loop_;
    bool capture(int T, std::string& err);

    bool capture_nopcie(int T, std::string& err);
    bool capture_impl(int T, std::string& err, bool nopcie);
    archi::kernels::SamplerParams sampling_ = [] {
        archi::kernels::SamplerParams s;
        s.greedy = true;
        s.temperature = 0.0f;
        return s;
    }();
    const int32_t* hist_d_ = nullptr;
    int hist_len_ = 0;
    bool head_sampling_ = true;
    std::vector<float> logit_bias_host_;
    float* logit_bias_device_ = nullptr;
    int device_ = -1;
    unsigned long long* rr_stats_ = nullptr;
    bool device_plan_ = false;
    uint32_t* rfuse_ctr_ = nullptr;
    uint32_t* skip_ = nullptr;
    unsigned long long* slot_off_d_ = nullptr;

    std::vector<SessionState*> slots_;
    bool batch_rec_ = false;
    int brow_[8] = {};
    bool last_batch_ = false;

    std::map<std::vector<int>, archi::gpu::Graph*> exec_bm_, commit_bm_;
    std::map<std::vector<int>, bool> exec_bm_is_res_;   ///< Wave 5a: true when exec_bm_[key] was captured zero-doorbell (all-resident)
    std::map<std::vector<int>, uint64_t> bm_used_;
    uint64_t bm_tick_ = 0;
    size_t batch_graph_limit_ = 0;
    int last_rows_[8] = {};
    static std::vector<int> batch_key(const int* rows, int S, int hbase) {
        return archi::runtime::verify_batch_key(rows, S, hbase);
    }
    int row_base_ = 0;

    bool b_running_ = false;
    int64_t b_k_ = 0, b_steps_ = 0;
    std::chrono::steady_clock::time_point b_last_;
    int32_t b_out_[8] = {};

    bool stage_batch(const int* rows, int S, int hbase, const int32_t* tokens, const int64_t* pos, std::string& err);
    std::vector<archi::kernels::SamplerParams> slot_sp_;
    int32_t* h_commitb_ = nullptr; int32_t* m_commitb_ = nullptr;
    int32_t* commitb_ = nullptr;
    float* tail_snap_b_ = nullptr;
    void* arena_b_ = nullptr;
    int64_t last_pos_b_[8] = {};
    bool capture_batch(const int* rows, int S, int hbase, std::string& err);
    bool capture_commit_batch(const int* rows, int S, int hbase, std::string& err);
    bool sample_rows(int S, std::string& err);

    // Wave 3c: the per-slot guard state (sized to slots_ by init_slots, released by ~Verifier / the next init_slots)
    bool in_slots(int slot) const { return slot >= 0 && (size_t) slot < slot_rt_ctl_h_.size(); }
    bool alloc_slot_guard_state();
    void free_slot_guard_state();
    std::vector<float*> slot_logit_bias_dev_;     ///< device, n_vocab floats, allocated on a request's first bias
    std::vector<bool> slot_has_bias_;
    std::vector<bool> slot_has_ctx_bias_;
    std::vector<archi_own::rt_ctl::RuntimeControlState*> slot_rt_ctl_h_, slot_rt_ctl_m_;   ///< 64 B host-mapped USM each
    std::vector<uint32_t*> slot_ctx_mask_h_, slot_ctx_mask_m_;                              ///< ceil(n_vocab / 32) words, host-mapped USM
    std::vector<int32_t*> slot_recent_dev_;       ///< device, kSlotRecentCap ints, allocated when penalties are first used
    std::vector<int> slot_recent_n_;
    std::vector<float> slot_cvec_scale_;          ///< per-slot R2 scale (0 = off) for batch isolation
    float* h_batch_cvec_scale_ = nullptr;         ///< host-mapped USM [max_t_] per-row scales (allocated only when cvec loaded)
    float* m_batch_cvec_scale_ = nullptr;
    const uint32_t* ends_ja_mask_h_ = nullptr;
    static constexpr int kSlotRecentCap = 256;

    bool res_graph_ = false;
    bool recording_res_ = false;
    archi::gpu::Graph* exec_res_[9] = {};
    bool no_pcie_ = false;
    bool recording_nopcie_ = false;
    archi::gpu::Graph* exec_nopcie_[9] = {};
    bool all_resident() const;
    bool capture_res(int T, std::string& err);
    int64_t lb_ = 0, le_ = -1;
    const float* hand_in_ = nullptr;
    float* hand_out_ = nullptr;
    StageLink* next_ = nullptr;
    InProcessStage local_next_;
    bool ple_stage() const { return lb_ <= 1 && 1 < le_; }
    bool capture_commit(std::string& err);
    bool record_window(int T, archi::gpu::Stream cs, std::string& err);
    static constexpr int kProfPer = 36;

    bool prof_on_ = false;
    void accumulate_profile(const unsigned long long* stamps);

    archi::gpu::Stream ext_stream_ = nullptr;
    bool always_publish_ = false;
    bool pl_stage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2], std::string& err);
    archi::gpu::Event *ev_done_ = nullptr, *ev_commit_ = nullptr;
    unsigned long long* prof_pin_ = nullptr;
    bool fl_active_ = false, fl_prof_ = false, commit_live_ = false, pl_prestaged_ = false;
    int fl_T_ = 0;
    int64_t fl_k_ = 0, fl_total_ = 0;
    double fl_since_ms_ = 0, fl_flush_ms_ = 0, fl_launch_ms_ = 0;
    int32_t pl_prev_[2] = {-1, -1};
    unsigned long long* prof_ = nullptr;
    std::vector<unsigned long long> prof_h_;
    double prof_sum_[2][kProfPer] = {};
    int64_t prof_windows_ = 0;

    const WeightTable* wt_ = nullptr;
    const ModelGeometry* g_ = nullptr;
    SessionState* ss_ = nullptr;
    VerifyHits hits_;
    const NativeHead* head_ = nullptr;
    int max_t_ = 0;
    int last_t_ = 0;
    int64_t last_pos0_ = 0;
    int32_t last_tokens_[8] = {};
    int64_t n_vocab_ = 0;
    archi::gpu::Stream cs_ = nullptr;
    archi::gpu::Stream df_side_[2] = {};
    bool df_branch_ = false;
    archi::gpu::Stream fetch_side_ = nullptr;
    bool fetch_branch_ = false;
    archi::gpu::Graph* exec_[9] = {};
    bool captured_last_ = false;
    size_t graph_bytes_max_ = 0;
    size_t graph_free0_ = 0;
    archi::gpu::Graph* commit_exec_ = nullptr;

    bool segmented_ = false;
    std::vector<archi::gpu::Graph*> segs_[9];
    std::vector<archi::gpu::Graph*>* seg_out_ = nullptr;

    int32_t* h_tok_ = nullptr;   int32_t* m_tok_ = nullptr;
    int32_t* h_step_ = nullptr;  int32_t* m_step_ = nullptr;
    int32_t* h_pos_ = nullptr;   int32_t* m_pos_ = nullptr;
    int32_t* h_commit_ = nullptr; int32_t* m_commit_ = nullptr;
    float* h_ple_ = nullptr;     float* m_ple_ = nullptr;
    int32_t* h_out_ = nullptr;   int32_t* m_out_ = nullptr;
    uint32_t* h_nf_ = nullptr;   uint32_t* m_nf_ = nullptr;
    int nf_row_ = -1;
    int64_t nf_pos_ = -1;
    uint32_t nf_mask_ = 0;
    void note_nonfinite(int T, const int64_t* pos_b);
    float* h_x_ = nullptr;       float* m_x_ = nullptr;
    int32_t* h_ids_ = nullptr;   int32_t* m_ids_ = nullptr;
    int32_t* h_route_ = nullptr; int32_t* m_route_ = nullptr;
    bool route_rec_ = false;
    float* h_w_ = nullptr;       float* m_w_ = nullptr;
    uint32_t* h_seq_ = nullptr;  uint32_t* m_seq_ = nullptr;
    uint32_t* h_flag_ = nullptr; uint32_t* m_flag_ = nullptr;
    uint32_t* h_flagA_ = nullptr; uint32_t* m_flagA_ = nullptr;
    uint32_t* h_flagB_ = nullptr; uint32_t* m_flagB_ = nullptr;
    archi::gpu::Event* commit_done_ = nullptr;
    bool commit_pending_ = false;
    archi::gpu::Stream copy_ = nullptr;
    struct FlagSet { uint32_t* flag; uint32_t value; };
    FlagSet flag_sets_[2 * 64 * 2] = {};
    static void fetch_dma(void* ctx, const uint8_t* const* src, int n, size_t bytes);
    static void raise_flag(uint32_t* flag, uint32_t value);
    int32_t* h_plan_ = nullptr;  int32_t* m_plan_ = nullptr;
    int64_t plan_i32_ = 0;
    GpuPlanSink sink_;
    uint32_t cur_layer_ = 0;
    static void publish_plan(void* ctx);
    void set_plan_slot(int grp);
    bool split_ = false;
    int groups_[9] = {};
    float* h_ymiss_ = nullptr;   float* m_ymiss_ = nullptr;

    void* arena_ = nullptr;
    int32_t *tok_ = nullptr, *step_ = nullptr, *pos_ = nullptr, *commit_ = nullptr;
    float *ple_ = nullptr, *emb_ = nullptr, *R_ = nullptr, *mixed_ = nullptr, *bo_ = nullptr;
    float *inj_ = nullptr, *inj2_ = nullptr, *lo_ = nullptr, *rs_ = nullptr, *xn_ = nullptr;
    uint8_t* xq_ = nullptr;
    float *qkv_L_ = nullptr, *h_L_ = nullptr, *gate_L_ = nullptr, *beta_L_ = nullptr;
    float *z_ = nullptr, *y_ = nullptr, *y_dummy_ = nullptr;
    float *qfull_ = nullptr, *qcur_ = nullptr, *kcur_ = nullptr, *vcur_ = nullptr, *idx_raw_L_ = nullptr;
    float *qidx_ = nullptr, *scores_ = nullptr, *attn_ = nullptr, *attn32_ = nullptr, *attn_scratch_ = nullptr;
    float* tail_snap_ = nullptr;
    int32_t* sel_ = nullptr;
    float *logits_ = nullptr, *w_ = nullptr, *shared_ = nullptr, *parts_ = nullptr, *hit_out_ = nullptr;
    int32_t *ids_ = nullptr, *hit_slot_ = nullptr, *hit_dst_ = nullptr, *hit_count_ = nullptr;
    int32_t* plan_ = nullptr;
    uint8_t* staging_ = nullptr;
    uint8_t* uma_host_staging_ = nullptr;
    archi_own::q4_uma_io::DirectColdReader uma_cold_reader_;
    const uint8_t* uma_arena_base_ = nullptr;
    uint64_t uma_arena_bytes_ = 0;
    static constexpr int64_t kStagingBlobs = 16;
    static constexpr int64_t kPcieGroupRows = 4;
    uint8_t* hit_xq_ = nullptr;
    uint8_t* nat_xq_ = nullptr;
    float* nat_xr_ = nullptr;

    const float* had_sx_ = nullptr;
    const float* had_sh_ = nullptr;
    float* hit_xs_ = nullptr;
    void* hit_scratch_ = nullptr;
    float *head_mixed_ = nullptr, *head_inj_ = nullptr, *head_logits_ = nullptr;
    int32_t* one_ = nullptr;
    float* ple_key_ = nullptr;
    float* ple_val_ = nullptr;
    uint16_t* sh_bf16_ = nullptr;
    float *sh_gate_ = nullptr, *sh_up_ = nullptr, *sh_g_ = nullptr;
    float* hist_snap_ = nullptr;
    int64_t cap_ = 0, max_blocks_ = 0, attn_scratch_floats_ = 0;
};

}
