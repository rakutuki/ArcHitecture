// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
//
// Q4 derivative of include/archi/core/mtp.hpp (Wave 4a Package B2).  Every public method of the original is kept; added: the
// embedded blk.40 (Q5_K, native experts) state, `set_draft_ctx_bias` (MTP x Language Guard) and `embedded_gguf()`.

#pragma once

#include "archi/core/layer.hpp"
#include "archi/core/session.hpp"
#include "archi/kernels/gr.hpp"
#include "archi/kernels/iq_kernels.hpp"
#include "archi/kernels/sampler.hpp"

#include "archi/core/gpu.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace archi::core {

class NativeHead;

class MtpDrafter {
public:
    MtpDrafter() = default;
    ~MtpDrafter();
    MtpDrafter(const MtpDrafter&) = delete;
    MtpDrafter& operator=(const MtpDrafter&) = delete;

    bool load(const std::string& rt_dir, const ModelGeometry& g, SessionState& ss, int max_t, std::string& err,
              int64_t window = 32768, const MtpDrafter* shared = nullptr);

    void set_staging_view(const void* borrowed_slab, size_t borrowed_slab_bytes, const uint64_t* borrowed_events,
                          size_t borrowed_event_count) {
        staging_slab_ = const_cast<void*>(borrowed_slab);
        staging_slab_bytes_ = borrowed_slab_bytes;
        staging_events_ = borrowed_events;
        staging_event_count_ = borrowed_event_count;
    }

    void set_prompt_len(int64_t n) { prompt_len_ = n; }

    void set_max_drafts(int k) { max_drafts_ = k; }
    int max_t() const { return max_t_; }

    void set_hnorm_per_stream(bool on) { hnorm_stream_ = on; }
    static void set_draft_vocab_override(const std::string& path);
    bool hnorm_per_stream() const { return hnorm_stream_; }

    static bool top2_env();
    int32_t top2(int j) const { return j >= 0 && j < (int) top2_.size() ? top2_[(size_t) j] : -1; }
    uint64_t vram_bytes() const { return vram_; }

    const QsaState& kv_state() const { return st_; }

    void kv_restore(int64_t upto);

    uint64_t bind_bytes(uint64_t head_row_bytes, int64_t n_vocab) const;

    bool bind(const WeightTable& wt, const NativeHead* head, const float* window_R, std::string& err,
              const MtpDrafter* shared = nullptr);

    bool prefill(const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err,
                 bool sync = true);

    bool prepare_prefill(std::string& err);
    /// Wave 5a (P0-3): warm up MTP kernels eagerly before graph finalization to avoid cold-JIT IGC contention.
    bool warmup_cold_jit(std::string& err);
    archi::gpu::Stream stream() const { return cs_; }

    using More = std::function<bool(int n, const float* probs)>;

    bool draft(int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err,
               float* probs = nullptr, const More& more = {}, int* n_drafts = nullptr);

    bool draft_first(int T, const float* R_row, int32_t token, int64_t cell, int32_t* drafts, std::string& err,
                     float* probs = nullptr, const More& more = {}, int* n_drafts = nullptr);

    void set_draft_sampling(const archi::kernels::SamplerParams& sp);

    void set_draft_bias(const float* d_bias, const float* h_scale, const float* m_scale);

    /// MTP x Language Guard: the context-bias mask (device-readable bitset of the penalized ids), the scale as the host reads it
    /// and as the graphs read it (mapped), and the bitset of JA-ending ids that decides "the previous token ends in Japanese" on
    /// the device.  All null: off.
    void set_draft_ctx_bias(const uint32_t* d_ctx_mask, const float* h_ctx_scale, const float* m_ctx_scale,
                            const uint32_t* d_ends_ja_mask);
    /// True when the draft layer was read from the body GGUF's own blk.40 (Q5_K, native experts).
    bool embedded_gguf() const { return embedded_gguf_; }

    void set_draft_history(const int32_t* tail, int64_t n_tail, int32_t next);
    bool coupled() const { return coupled_active_; }

    void set_force_capture(bool on) { force_on_ = on; }

    void set_source_R(const float* rows) { src_R_ = rows; }

    bool prepare_chain(std::string& err);

    bool chain_launch(int T, const int32_t* tokens, int64_t p, int a, const int32_t* force, int n_force, int n_out,
                      int n_early, std::string& err);

    int chain_poll(std::string& err);

    int chain_outputs_ready(std::string& err);
    bool chain_live() const { return chain_live_; }
    const int32_t* chain_tok() const { return chain_tok_; }
    const float* chain_prob() const { return chain_prob_; }

    double ms_draft = 0, ms_prefill = 0;
    int64_t rounds = 0;

    const float* tensor_f32(const char* name) const { return f32(name); }
    const uint16_t* tensor_bf16(const char* name) const { return bf16(name); }
    const void* tensor_q8(const char* name) const { return q8(name); }
    int tensor_q8_type(const char* name) const { return q8_type(name); }
    QsaState& kv_state_rw() { return st_; }
    int64_t first_needed() const { return (window_ > 0 && prompt_len_ > 0) ? prompt_len_ - window_ - 64 : 0; }
    int device() const { return device_; }
    bool idle(std::string& err);

private:
    bool record_forward(int T, int step_row0, archi::gpu::Stream cs, std::string& err, bool rest_only = false);
    bool capture_prefill(int T, std::string& err);
    bool capture_prefill_dev(int T, std::string& err);
    bool capture_round(int T, bool coupled, std::string& err);
    bool capture_step(int j, bool coupled, std::string& err);
    archi::gpu::Graph* step_exec_[9] = {};

    bool setup_coupled(std::string& err);
    archi::gpu::Graph* round_exec_c_[9] = {};
    archi::gpu::Graph* step_exec_c_[9] = {};
    archi::gpu::Graph* round_exec_b_[9] = {};
    archi::gpu::Graph* step_exec_b_[9] = {};
    const float* bias_dev_ = nullptr;
    const float* bias_dev_captured_ = nullptr;
    const float* h_bias_scale_ = nullptr;
    const float* m_bias_scale_ = nullptr;
    bool bias_rec_ = false;
    bool coupled_ok_ = false, coupled_active_ = false;
    bool coupled_rec_ = false;
    int coupled_j_ = 0;
    archi::kernels::SamplerParams *h_cparams_ = nullptr, *m_cparams_ = nullptr, *cparams_ = nullptr;
    int32_t *h_chist_ = nullptr, *m_chist_ = nullptr, *cring_ = nullptr, *dinv_ = nullptr;
    void* cscratch_ = nullptr;
    const float* f32(const char* name) const;
    const uint16_t* bf16(const char* name) const;
    const void* q8(const char* name) const;
    int q8_type(const char* name) const;

    const ModelGeometry* g_ = nullptr;
    SessionState* ss_ = nullptr;
    const WeightTable* wt_ = nullptr;
    const NativeHead* head_ = nullptr;
    const float* window_R_ = nullptr;
    int max_t_ = 0;
    int device_ = -1;
    int max_drafts_ = 1 << 30;
    bool hnorm_stream_ = false;
    void record_top2(int j);
    std::vector<int32_t> top2_, dvocab_host_;
    std::vector<float> lg_host_;
    int64_t n_vocab_ = 0;
    uint64_t vram_ = 0;
    archi::gpu::Stream cs_ = nullptr;
    archi::gpu::Stream side_ = nullptr;
    archi::gpu::Graph* prefill_exec_[9] = {};
    archi::gpu::Graph* prefill_dev_exec_[9] = {};

    bool stage_source_R(int T, std::string& err);
    bool force_on_ = false, chain_live_ = false;
    const float* src_R_ = nullptr;
    int32_t *h_force_ = nullptr, *m_force_ = nullptr;
    archi::gpu::Event* ev_chain_ = nullptr;
    archi::gpu::Event* ev_step_[8] = {};
    int steps_seen_ = 0, chain_n_ = 0, chain_early_ = 0;
    int32_t chain_tok_[8] = {};
    float chain_prob_[8] = {};
    int32_t* pf_dev_ = nullptr;
    int64_t pf_cap_ = 0;

    int32_t* pf_host_ = nullptr;
    int64_t pf_host_cap_ = 0;
    archi::gpu::Event* pf_ev_ = nullptr;
    archi::gpu::Graph* round_exec_[9] = {};

    struct Tensor {
        std::string name, kind;
        int64_t rows = 0, cols = 0;
        uint64_t off = 0, bytes = 0;
        bool q8_rows = false;
        int ggml_type = 8;   ///< the quantized kinds' GGML type: 8 Q8_0, 13 Q5_K (embedded blk.40)
    };
    std::vector<Tensor> tensors_;
    uint8_t* dense_ = nullptr;

    bool owns_weights_ = true;
    void* staging_slab_ = nullptr;
    size_t staging_slab_bytes_ = 0;
    const uint64_t* staging_events_ = nullptr;
    size_t staging_event_count_ = 0;
    bool owns_draft_head_ = true;
    uint8_t* experts_ = nullptr;
    void* state_arena_ = nullptr;
    QsaState st_;
    void* arena_ = nullptr;

    int32_t *h_tok_ = nullptr, *m_tok_ = nullptr, *h_step_ = nullptr, *m_step_ = nullptr;
    int32_t *h_pos_ = nullptr, *m_pos_ = nullptr, *h_row_ = nullptr, *m_row_ = nullptr;
    int32_t *h_out_ = nullptr, *m_out_ = nullptr;
    float *h_prob_ = nullptr, *m_prob_ = nullptr;

    uint8_t* dhead_ = nullptr;
    int32_t* dvocab_ = nullptr;
    int64_t n_dvocab_ = 0;
    std::string rt_dir_;
    int64_t window_ = 0;
    int64_t prompt_len_ = 0;
    float* probs_ = nullptr;

    int32_t *tok_ = nullptr, *step_ = nullptr, *pos_ = nullptr, *row_ = nullptr, *ident_ = nullptr;
    float *Rin_ = nullptr, *R_ = nullptr, *emb_ = nullptr, *en_ = nullptr, *e2_ = nullptr, *hn_ = nullptr, *h2_ = nullptr;
    float *mixed_ = nullptr, *inj_ = nullptr, *inj2_ = nullptr, *lo_ = nullptr, *rs_ = nullptr, *bo_ = nullptr;
    float* xn_ = nullptr;
    uint8_t* xq_ = nullptr;
    float *qfull_ = nullptr, *qcur_ = nullptr, *kcur_ = nullptr, *vcur_ = nullptr, *attn_ = nullptr, *attn32_ = nullptr;
    float* attn_scratch_ = nullptr;
    float *logits_ = nullptr, *w_ = nullptr, *shared_ = nullptr, *parts_ = nullptr, *y_ = nullptr, *sample_ = nullptr;

    archi::kernels::GrWorkspace own_gr_;
    int32_t *ids_ = nullptr, *hit_slot_ = nullptr, *hit_dst_ = nullptr, *hit_count_ = nullptr, *out_ids_ = nullptr;
    uint8_t* hit_xq_ = nullptr;
    unsigned long long* grp_ptr_ = nullptr;
    int32_t *grp_start_ = nullptr, *grp_counts_ = nullptr;
    float* hit_xs_ = nullptr;
    void* hit_scratch_ = nullptr;
    float* sh_scratch_ = nullptr;
    uint16_t* x_bf16_ = nullptr;
    float* head_logits_ = nullptr;
    float* dummy_inj_ = nullptr;
    int64_t cap_ = 0, attn_scratch_floats_ = 0;

    // ---- Wave 4a (Package B): embedded blk.40 and the MTP x Language Guard sync ----
    bool embedded_gguf_ = false;
    bool native_experts_ = false;                      ///< experts_ holds native [gate|up|down] blobs (Q5_K), not the S2 form
    archi::kernels::NativeExpertLayout native_layout_{};
    uint8_t* nat_xq_ = nullptr;                        ///< q8_1 image of the experts' input (carved from arena_)
    void* nat_scratch_ = nullptr;                      ///< native_expert_grouped's scratch (carved from arena_)
    const uint32_t* ctx_mask_dev_ = nullptr;
    const uint32_t* ctx_mask_captured_ = nullptr;
    const float* h_ctx_scale_ = nullptr;
    const float* m_ctx_scale_ = nullptr;
    const uint32_t* ends_ja_mask_dev_ = nullptr;
    const uint32_t* ends_ja_captured_ = nullptr;
    bool ctx_row_is_step0_ = false;                    ///< recording the round graph: the row before the draft is tok_[row_[0]]
};

}
