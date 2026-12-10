// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/kernels/xe_orch_sampler_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// own/kernels/xe_orch_sampler_b70.hpp - ArcHitecture Phase 18 Batch 2D: the host-side orchestration of the Xe sampler entry points
// (greedy / split / single-launch dispatch, the split-list scratch, the coupled-draft stage and sample), free of any engine header.
// Pure MIT, header only (SYCL 2020).  `P` is the engine's SamplerParams: a layout twin of own::sampler_b70::Params (the shim checks it).
#pragma once

#include <sycl/sycl.hpp>
#include "../../runtime/env_b70.hpp"

#include "../../kernels/xe_shim_helpers_b70.hpp"
#include "../../kernels/xe_device_helpers_b70.hpp"
#include "../../kernels/m52_m53_flags_b70.hpp"
#include "head_embed_ple_b70.hpp"
#include "sampler_b70.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace own::xe_orch::sampler {

namespace os = ::own::sampler_b70;
namespace sh = ::own::xe_shim;

template <class P>
inline os::Params to_own(const P& p) {
    static_assert(sizeof(P) == sizeof(os::Params), "sampler Params layout twin");
    os::Params r;
    std::memcpy(&r, &p, sizeof(r));
    return r;
}

struct SplitScratch {
    std::mutex mu;
    void* p = nullptr;
    size_t bytes = 0;
    std::vector<void*> retired;
};
inline void* split_scratch(sycl::queue& q, size_t bytes) {
    static SplitScratch sc;
    std::lock_guard<std::mutex> lock(sc.mu);
    if (sc.bytes < bytes) {
        void* p = sycl::malloc_device(bytes, q);
        if (p == nullptr) return nullptr;
        if (sc.p) sc.retired.push_back(sc.p);
        sc.p = p;
        sc.bytes = bytes;
    }
    return sc.p;
}

inline bool gumbel_env() {
    static const bool on = [] {
        const char* e = archi::env::get("ARCHI_SPEC_GUMBEL");
        return e != nullptr && *e != '\0' && std::strcmp(e, "0") != 0;
    }();
    return on;
}

template <class P>
inline void sample_tokens(sycl::queue& q, void* st, const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                          const P& p_in, int* out) {
    P p = p_in;
    p.gumbel = p_in.gumbel || gumbel_env();
    if (n_tokens <= 0 || n_vocab <= 0) return;
    if (p.penalty_last_n > 0 && (history == nullptr || history_len <= 0))
        throw sh::DeviceError("sample_tokens: penalty_last_n " + std::to_string(p.penalty_last_n) + " needs a history (len " +
                              std::to_string(history_len) + ")");
    const bool greedy = p.greedy || p.temperature <= 0.0f;
    if (greedy && ::own::flags::head_embed_own_on(1)) {
        ::own::head_embed_ple_b70::GreedyParams gp;
        gp.penalty_last_n = p.penalty_last_n;
        gp.penalty_repeat = p.penalty_repeat;
        gp.penalty_freq = p.penalty_freq;
        gp.penalty_present = p.penalty_present;
        gp.logit_bias = p.logit_bias;
        gp.bias_scale = p.bias_scale;
        gp.ctx_bias_mask = p.ctx_bias_mask;
        gp.ctx_bias_scale = p.ctx_bias_scale;
        gp.ctx_prev_ja_mask = p.ctx_prev_ja_mask;
        const bool hist = history != nullptr && history_len > 0 && p.penalty_last_n > 0;
        sh::finish_if_sync(st, ::own::head_embed_ple_b70::sample_greedy_b70(q, logits, n_tokens, n_vocab, hist ? history : nullptr,
                                                                             hist ? history_len : 0, gp, out));
        return;
    }
    const size_t words = (history != nullptr && history_len > 0 && p.penalty_last_n > 0) ? (size_t) ((n_vocab + 31) / 32) : 1;
    const os::Params pp = to_own(p);
    static const bool old_sampler = archi::env::get("ARCHI_OLD_SAMPLER") != nullptr;
    int k = (pp.top_k > 0 && pp.top_k < os::kKMax) ? pp.top_k : os::kKMax;
    if (k > n_vocab) k = n_vocab;
    const int nb = (n_vocab + os::kSplitBl - 1) / os::kSplitBl;
    // Top-n-sigma (greedy never gets here with it: nothing below changes for greedy or top_nsigma <= 0).  The row sigmas live in
    // the tail of the split scratch (no extra resident allocation).
    const bool use_nsigma = !greedy && pp.top_nsigma > 0.0f;
    const size_t nsigma_bytes = use_nsigma ? (size_t) n_tokens * sizeof(float) : 0;
    if (!greedy && !old_sampler && nb * k <= os::kSplitMax) {
        const size_t lists = (size_t) n_tokens * nb * k;
        if (void* scratch = split_scratch(q, lists * 8 + nsigma_bytes)) {
            float* d_raw_std = use_nsigma ? reinterpret_cast<float*>(static_cast<char*>(scratch) + lists * 8) : nullptr;
            if (use_nsigma) os::compute_raw_std_b70(q, ::own::xe_dev::has_fp64(q), logits, n_tokens, n_vocab, d_raw_std);
            sh::finish_if_sync(st, os::split_sample(q, ::own::xe_dev::has_fp64(q), logits, n_tokens, n_vocab, history, history_len,
                                                    pp, k, nb, scratch, out, d_raw_std));
            return;
        }
    }
    float* d_raw_std = nullptr;
    if (use_nsigma) {
        void* scratch = split_scratch(q, nsigma_bytes);
        if (scratch == nullptr) throw sh::DeviceError("sample_tokens: top_nsigma scratch allocation failed");
        d_raw_std = static_cast<float*>(scratch);
        os::compute_raw_std_b70(q, ::own::xe_dev::has_fp64(q), logits, n_tokens, n_vocab, d_raw_std);
    }
    sh::finish_if_sync(st, os::sample_launch_dispatch(q, ::own::xe_dev::work_group_upto_1024(q), ::own::xe_dev::has_fp64(q), logits,
                                                      n_tokens, n_vocab, history, history_len, pp, greedy, words, out, d_raw_std));
}

inline void sample_greedy_prob_map(sycl::queue& q, void* st, const float* logits, int n_rows, int n_vocab, const int32_t* sub_to_id,
                                   int32_t* ids_out, float* probs_out) {
    if (n_rows <= 0 || n_vocab <= 0) return;
    // row_top_prob's work-group (its sums are ordered by it): 1024 / 512 / 256
    const int wg = ::own::xe_dev::work_group_upto_1024(q);
    sh::finish_if_sync(
        st, wg == 1024  ? os::sample_greedy_prob_map_b70<1024>(q, logits, n_rows, n_vocab, sub_to_id, ids_out, probs_out)
            : wg == 512 ? os::sample_greedy_prob_map_b70<512>(q, logits, n_rows, n_vocab, sub_to_id, ids_out, probs_out)
                        : os::sample_greedy_prob_map_b70<256>(q, logits, n_rows, n_vocab, sub_to_id, ids_out, probs_out));
}

inline void sample_greedy_prob_map_biased(sycl::queue& q, void* st, const float* logits, int n_rows, int n_vocab,
                                          const int32_t* sub_to_id, const float* logit_bias, const float* bias_scale_ptr,
                                          int32_t* ids_out, float* probs_out) {
    if (n_rows <= 0 || n_vocab <= 0) return;
    const int wg = ::own::xe_dev::work_group_upto_1024(q);
    sh::finish_if_sync(
        st, wg == 1024  ? os::sample_greedy_prob_map_biased_b70<1024>(q, logits, n_rows, n_vocab, sub_to_id, logit_bias, bias_scale_ptr, ids_out, probs_out)
            : wg == 512 ? os::sample_greedy_prob_map_biased_b70<512>(q, logits, n_rows, n_vocab, sub_to_id, logit_bias, bias_scale_ptr, ids_out, probs_out)
                        : os::sample_greedy_prob_map_biased_b70<256>(q, logits, n_rows, n_vocab, sub_to_id, logit_bias, bias_scale_ptr, ids_out, probs_out));
}

inline void sample_greedy_prob_map_biased_ctx(sycl::queue& q, void* st, const float* logits, int n_rows, int n_vocab,
                                              const int32_t* sub_to_id, const float* logit_bias, const float* bias_scale_ptr,
                                              const uint32_t* ctx_bias_mask, const float* ctx_bias_scale_ptr,
                                              const uint32_t* ends_ja_mask, const int32_t* prev_tok_dev,
                                              const int32_t* prev_row_idx_dev, int id_vocab, int32_t* ids_out, float* probs_out) {
    if (n_rows <= 0 || n_vocab <= 0) return;
    const int wg = ::own::xe_dev::work_group_upto_1024(q);
#define OWN_CTX_ARGS q, logits, n_rows, n_vocab, sub_to_id, logit_bias, bias_scale_ptr, ctx_bias_mask, ctx_bias_scale_ptr, \
                     ends_ja_mask, prev_tok_dev, prev_row_idx_dev, id_vocab, ids_out, probs_out
    sh::finish_if_sync(st, wg == 1024  ? os::sample_greedy_prob_map_biased_ctx_b70<1024>(OWN_CTX_ARGS)
                           : wg == 512 ? os::sample_greedy_prob_map_biased_ctx_b70<512>(OWN_CTX_ARGS)
                                       : os::sample_greedy_prob_map_biased_ctx_b70<256>(OWN_CTX_ARGS));
#undef OWN_CTX_ARGS
}

inline size_t coupled_draft_scratch_bytes(int nv) { return os::coupled_draft_scratch_bytes(nv); }

template <class P>
inline void coupled_draft_stage(sycl::queue& q, const P* mapped_params, const int32_t* mapped_hist, P* params, int32_t* ring, int cap) {
    os::coupled_draft_stage(q, reinterpret_cast<const os::Params*>(mapped_params), mapped_hist, reinterpret_cast<os::Params*>(params),
                            ring, cap, gumbel_env());
}

template <class P>
inline void coupled_draft_sample(sycl::queue& q, float* logits, int nv, const int32_t* sub_to_id, const int32_t* id_to_sub, int id_vocab,
                                 const P* params, int32_t* ring, int cap, int j, const int32_t* step_rec, void* scratch,
                                 int32_t* out_id, float* out_prob) {
    os::coupled_draft_sample(q, ::own::xe_dev::has_fp64(q), logits, nv, sub_to_id, id_to_sub, id_vocab,
                             reinterpret_cast<const os::Params*>(params), ring, cap, j, step_rec, scratch, out_id, out_prob);
}

template <class P>
inline void coupled_draft_sample_ctx(sycl::queue& q, float* logits, int nv, const int32_t* sub_to_id, const int32_t* id_to_sub, int id_vocab,
                                     const P* params, int32_t* ring, int cap, int j, const int32_t* step_rec, void* scratch,
                                     const uint32_t* ends_ja_mask, const int32_t* prev_tok_dev, const int32_t* prev_row_idx_dev,
                                     int32_t* out_id, float* out_prob) {
    os::coupled_draft_sample_ctx(q, ::own::xe_dev::has_fp64(q), logits, nv, sub_to_id, id_to_sub, id_vocab,
                                 reinterpret_cast<const os::Params*>(params), ring, cap, j, step_rec, scratch,
                                 ends_ja_mask, prev_tok_dev, prev_row_idx_dev, out_id, out_prob);
}

}  // namespace own::xe_orch::sampler
