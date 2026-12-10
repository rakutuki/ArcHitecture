// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
#pragma once

#include <sycl/sycl.hpp>
#include "runtime/env_b70.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>

namespace own::m13_sampler {

inline bool own_on() {
    static const bool enabled = [] {
        const char* env = archi::env::get("ARCHI_M13_SAMPLER_OWN");
        return env == nullptr || env[0] != '0';
    }();
    return enabled;
}

}  // namespace own::m13_sampler

namespace own::sampler_b70 {

inline constexpr int kWarp = 32;
inline constexpr int kKMax = 64;
inline constexpr int kSplitBl = 4096;
inline constexpr int kSplitT = 256;
inline constexpr int kSplitMax = 4096;

struct Params {
    int top_k = 20;
    float top_p = 0.95f;
    float min_p = 0.0f;
    float temperature = 1.0f;
    int min_keep = 1;
    int penalty_last_n = 0;
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
    uint64_t seed = 0;
    uint64_t counter = 0;
    bool greedy = false;
    const float* logit_bias = nullptr;
    bool gumbel = false;
    float bias_scale = 1.0f;
    const uint32_t* ctx_bias_mask = nullptr;   // Wave 3b-2: host-mapped USM bitset [ceil(n_vocab/32)] of context-penalized ids
    float           ctx_bias_scale = 0.0f;     // penalty added to masked ids (0.0f = off)
    uint32_t        ctx_prev_ja_mask = 0u;     // bit r set: window row r follows a JA-ending token
    float           top_nsigma = -1.0f;        // Top-n-sigma: keep logits >= max' - n * sigma_raw (<= 0: off)
};

// Row-conditional context bias (soft TOK_BARE_LOWER_ASCII penalty).  Added BEFORE penalties / top-k / top-p / temperature.
inline float ctx_bias_for_row(const Params& pp, int row_t, int v) {
    if (pp.ctx_bias_mask == nullptr || pp.ctx_bias_scale == 0.0f) return 0.0f;
    if (row_t < 0 || row_t >= 32 || ((pp.ctx_prev_ja_mask >> row_t) & 1u) == 0u) return 0.0f;
    return ((pp.ctx_bias_mask[v >> 5] >> (v & 31)) & 1u) ? pp.ctx_bias_scale : 0.0f;
}

inline uint64_t coupled_draft_counter(int64_t cell) {
    return (uint64_t) (cell + 1);
}

inline int coupled_hist_len(int penalty_last_n, int cap) {
    if (penalty_last_n <= 0 || cap <= 0) return 0;
    return penalty_last_n < cap ? penalty_last_n : cap;
}

inline int coupled_hist_start(int cap, int j, int h) {
    return cap + j - h;
}

inline void philox4x32_round(uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3, uint32_t k0, uint32_t k1) {
    const uint32_t hi0 = sycl::mul_hi(0x9E3779B9u, c0);
    const uint32_t hi1 = sycl::mul_hi(0xBB67AE85u, c2);
    const uint32_t lo0 = 0x9E3779B9u * c0;
    const uint32_t lo1 = 0xBB67AE85u * c2;
    const uint32_t n0 = hi1 ^ c1 ^ k0;
    const uint32_t n1 = lo1;
    const uint32_t n2 = hi0 ^ c3 ^ k1;
    const uint32_t n3 = lo0;
    c0 = n0;
    c1 = n1;
    c2 = n2;
    c3 = n3;
}

inline float philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t) counter, c1 = (uint32_t) (counter >> 32);
    uint32_t c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
    for (int i = 0; i < 10; ++i) philox4x32_round(c0, c1, c2, c3, (uint32_t) i, 0u);
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);
}

template <typename D>
inline D gumbel_exp(uint64_t seed, uint64_t counter, uint32_t token) {
    uint64_t z = seed ^ (counter * 0x9E3779B97F4A7C15ull) ^ ((uint64_t) token * 0xD1B54A32D192ED03ull);
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    if constexpr (sizeof(D) == 8) {
        const D u = ((D) (z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        return -sycl::log(u);
    } else {
        const D u = ((D) (uint32_t) (z >> 40) + 0.5f) * (1.0f / 16777216.0f);
        return -sycl::log(u);
    }
}

inline int history_count(const int* h, int n, int v) {
    int c = 0;
    for (int i = 0; i < n; ++i) if (h[i] == v) ++c;
    return c;
}

inline float apply_penalties(float logit, int count, const Params& p) {
    if (count <= 0) return logit;
    if (logit <= 0.0f) logit *= p.penalty_repeat;
    else               logit /= p.penalty_repeat;
    logit -= (float) count * p.penalty_freq + (count > 0 ? 1.0f : 0.0f) * p.penalty_present;
    return logit;
}

inline void argmax_step(const sycl::sub_group& sg, float& bv, int& best) {
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = sycl::permute_group_by_xor(sg, bv, off);
        const int oi = sycl::permute_group_by_xor(sg, best, off);
        if (ov > bv || (ov == bv && oi < best)) {
            bv = ov;
            best = oi;
        }
    }
}

struct Window {
    const int* hrow = nullptr;
    int hlen = 0;
    bool use_bits = false;
};

template <int THREADS>
inline Window load_window(const sycl::nd_item<1>& it, const int* history, int history_len, int last_n, int n_vocab,
                          int t, unsigned* bits) {
    Window w;
    w.hrow = history ? history + (size_t) t * history_len : nullptr;
    if (w.hrow) {
        w.hlen = last_n < history_len ? last_n : history_len;
        if (w.hlen < 0) w.hlen = 0;
        w.hrow += history_len - w.hlen;
    }
    const int bits_words = (n_vocab + 31) / 32;
    w.use_bits = w.hrow != nullptr && w.hlen > 0 && bits_words > 0;
    if (w.use_bits) {
        const int tid = (int) it.get_local_id(0);
        for (int i = tid; i < bits_words; i += THREADS) bits[i] = 0u;
        sycl::group_barrier(it.get_group());
        for (int i = tid; i < w.hlen; i += THREADS) {
            const int v = w.hrow[i];
            if (v >= 0 && v < n_vocab) {
                sycl::atomic_ref<unsigned, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>(bits[v >> 5]).fetch_or(1u << (v & 31));
            }
        }
        sycl::group_barrier(it.get_group());
    }
    return w;
}

inline int hit_count(const Window& w, const unsigned* bits, int v) {
    if (!w.use_bits || !(bits[v >> 5] & (1u << (v & 31)))) return 0;
    return history_count(w.hrow, w.hlen, v);
}

template <int THREADS, class Score>
inline void block_argmax(const sycl::nd_item<1>& it, int n_vocab, float* sv, int* si, Score score, float& wv, int& wi) {
    const sycl::sub_group sg = it.get_sub_group();
    const int tid = (int) it.get_local_id(0);
    float bv = -std::numeric_limits<float>::infinity();
    int best = n_vocab;
    for (int v = tid; v < n_vocab; v += THREADS) {
        float s;
        if (!score(v, s)) continue;
        if (s > bv) {
            bv = s;
            best = v;
        }
    }
    argmax_step(sg, bv, best);
    constexpr int NW = THREADS / kWarp;
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = best;
    }
    sycl::group_barrier(it.get_group());
    wv = -std::numeric_limits<float>::infinity();
    wi = n_vocab;
    if (warp == 0) {
        wv = lane < NW ? sv[lane] : -std::numeric_limits<float>::infinity();
        wi = lane < NW ? si[lane] : n_vocab;
        argmax_step(sg, wv, wi);
    }
}

template <typename D>
inline int pick_from_list(const int* sel_ids, const float* sel_logit, int k, const Params& pp, int t,
                          float* probability = nullptr, const int32_t* sub_to_id = nullptr, float raw_std = 0.0f) {
    const float inv_t = pp.temperature > 0.0f ? 1.0f / pp.temperature : 0.0f;
    // Top-n-sigma (before Top-P / Min-P / temperature): M' = the top logit AFTER the Language Guard / ctx bias / penalties,
    // sigma_raw = the std of the raw logits (before them).  Shrinking k keeps min_keep from reviving a cut token.
    if (pp.top_nsigma > 0.0f && raw_std > 0.0f && sycl::isfinite(sel_logit[0])) {
        const float nsig_thresh = sel_logit[0] - pp.top_nsigma * raw_std;
        int new_k = 1;
        while (new_k < k && sel_logit[new_k] >= nsig_thresh) ++new_k;
        k = new_k;
    }
    int n_keep = k;
    float mx = sel_logit[0];
    for (int i = 1; i < k; ++i) mx = sycl::fmax(mx, sel_logit[i]);
    if (pp.top_p < 1.0f) {
        D sum = 0;
        for (int i = 0; i < k; ++i) sum += sycl::exp((D) sel_logit[i] - (D) mx);
        D cum = 0;
        int cut = k;
        for (int i = 0; i < k; ++i) {
            cum += sycl::exp((D) sel_logit[i] - (D) mx) / sum;
            if (cum >= (D) pp.top_p) {
                cut = i + 1;
                break;
            }
        }
        if (cut < pp.min_keep) cut = pp.min_keep < k ? pp.min_keep : k;
        n_keep = cut;
    }
    if (pp.min_p > 0.0f) {
        const float thresh = sel_logit[0] + sycl::log(pp.min_p);
        for (int i = 0; i < n_keep; ++i)
            if (sel_logit[i] < thresh) {
                n_keep = i;
                break;
            }
    }
    auto scaled = [&](int i) { return sel_logit[i] * inv_t; };
    float smx = scaled(0);
    for (int i = 1; i < n_keep; ++i) smx = sycl::fmax(smx, scaled(i));
    D sum = 0;
    for (int i = 0; i < n_keep; ++i) sum += sycl::exp((D) scaled(i) - (D) smx);
    int selected = n_keep - 1;
    int pick = sel_ids[selected];
    if (pp.gumbel) {
        D best = -1;
        for (int i = 0; i < n_keep; ++i) {
            const int id = sub_to_id != nullptr ? sub_to_id[sel_ids[i]] : sel_ids[i];
            const D r = sycl::exp((D) scaled(i) - (D) smx) / sum /
                        gumbel_exp<D>(pp.seed, pp.counter + (uint64_t) t, (uint32_t) id);
            if (r > best) {
                best = r;
                pick = sel_ids[i];
                selected = i;
            }
        }
    } else {
        const float u = philox_uniform(pp.seed, pp.counter + (uint64_t) t);
        D cum = 0;
        for (int i = 0; i < n_keep; ++i) {
            cum += sycl::exp((D) scaled(i) - (D) smx) / sum;
            if ((D) u < cum) {
                pick = sel_ids[i];
                selected = i;
                break;
            }
        }
    }
    if (probability) *probability = (float) (sycl::exp((D) scaled(selected) - (D) smx) / sum);
    return pick;
}

inline void group_argmax_local(const sycl::nd_item<2>& it, const float* val, const uint8_t* taken, int n, float* sv,
                               int* si, float& wv, int& wi) {
    const sycl::sub_group sg = it.get_sub_group();
    const int tid = (int) it.get_local_id(1);
    float bv = -std::numeric_limits<float>::infinity();
    int best = n;
    for (int c = tid; c < n; c += kSplitT) {
        if (taken[c]) continue;
        const float x = val[c];
        if (x > bv) {
            bv = x;
            best = c;
        }
    }
    argmax_step(sg, bv, best);
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = best;
    }
    sycl::group_barrier(it.get_group());
    wv = -std::numeric_limits<float>::infinity();
    wi = n;
    if (warp == 0) {
        constexpr int nw = kSplitT / kWarp;
        wv = lane < nw ? sv[lane] : -std::numeric_limits<float>::infinity();
        wi = lane < nw ? si[lane] : n;
        argmax_step(sg, wv, wi);
    }
}

// ---- Top-n-sigma (spec §7): sigma of the RAW logits ------------------------------------------------------------------
// Pure CPU references (also the tests' oracle).  Population std (divide by the finite count) of the finite logits, two-pass
// (mean first, then the squared deviations) in double; -inf / +inf / NaN entries are skipped.  Fewer than two finite
// values: 0 (the cut then does nothing).
inline float compute_raw_logit_std_cpu(const float* logits, int n_vocab) {
    double sum = 0.0;
    long long valid = 0;
    for (int i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        if (std::isfinite(v)) { sum += (double) v; ++valid; }
    }
    if (valid <= 1) return 0.0f;
    const double mean = sum / (double) valid;
    double var = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        if (std::isfinite(v)) { const double d = (double) v - mean; var += d * d; }
    }
    return (float) std::sqrt(var / (double) valid);
}

// New k after the n-sigma cut of a descending list: the leading logits >= sorted[0] - top_nsigma * raw_std (at least 1).  The
// same float arithmetic as pick_from_list.  top_nsigma <= 0, raw_std <= 0 or a non-finite top logit: k unchanged.
inline int apply_top_nsigma_cutoff_sorted_cpu(const float* sorted_logits, int k, float top_nsigma, float raw_std) {
    if (k <= 0) return k;
    if (top_nsigma > 0.0f && raw_std > 0.0f && std::isfinite(sorted_logits[0])) {
        const float thresh = sorted_logits[0] - top_nsigma * raw_std;
        int new_k = 1;
        while (new_k < k && sorted_logits[new_k] >= thresh) ++new_k;
        return new_k;
    }
    return k;
}

// One work-group per row, `WG` (<= 1024, a multiple of 32) work-items.  D: the accumulation type (double where the device
// has FP64, else float; either way two passes, the second after the mean is subtracted).  `guard` != nullptr: the guarded
// (graph-captured) form - the kernel reads guard->top_nsigma at run time and writes 0 when it is <= 0.
template <typename D>
inline sycl::event raw_std_launch_b70(sycl::queue& q, const float* logits, int n_tokens, int n_vocab, float* d_raw_std,
                                      const Params* guard) {
    const size_t m = q.get_device().get_info<sycl::info::device::max_work_group_size>();
    const int wg = m >= 1024 ? 1024 : m >= 512 ? 512 : 256;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<D, 1> s_acc(sycl::range<1>(kWarp), h);
        sycl::local_accessor<int, 1> s_cnt(sycl::range<1>(kWarp), h);
        sycl::local_accessor<D, 1> s_mean(sycl::range<1>(1), h);
        sycl::local_accessor<int, 1> s_valid(sycl::range<1>(1), h);
        h.parallel_for(sycl::nd_range<1>((size_t) n_tokens * wg, (size_t) wg),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
#pragma clang fp reciprocal(off)
            const sycl::sub_group sg = it.get_sub_group();
            const int t = (int) it.get_group(0), tid = (int) it.get_local_id(0);
            const int nthr = (int) it.get_local_range(0);
            const int nw = nthr / kWarp;
            const int warp = tid >> 5, lane = tid & 31;
            if (guard != nullptr && !(guard->top_nsigma > 0.0f)) {
                if (tid == 0) d_raw_std[t] = 0.0f;
                return;
            }
            const float* l = logits + (size_t) t * n_vocab;
            // pass 1: finite sum and count
            D sum = 0;
            int cnt = 0;
            for (int i = tid; i < n_vocab; i += nthr) {
                const float v = l[i];
                if (sycl::isfinite(v)) { sum += (D) v; ++cnt; }
            }
            for (int off = 16; off > 0; off >>= 1) {
                sum += sycl::permute_group_by_xor(sg, sum, off);
                cnt += sycl::permute_group_by_xor(sg, cnt, off);
            }
            if (lane == 0) { s_acc[warp] = sum; s_cnt[warp] = cnt; }
            sycl::group_barrier(it.get_group());
            if (tid == 0) {
                D tot = 0;
                int n = 0;
                for (int w = 0; w < nw; ++w) { tot += s_acc[w]; n += s_cnt[w]; }
                s_valid[0] = n;
                s_mean[0] = n > 1 ? tot / (D) n : (D) 0;
            }
            sycl::group_barrier(it.get_group());
            const int valid = s_valid[0];
            if (valid <= 1) {
                if (tid == 0) d_raw_std[t] = 0.0f;
                return;
            }
            const D mean = s_mean[0];
            // pass 2: squared deviations from the mean
            D var_sum = 0;
            for (int i = tid; i < n_vocab; i += nthr) {
                const float v = l[i];
                if (sycl::isfinite(v)) { const D d = (D) v - mean; var_sum += d * d; }
            }
            for (int off = 16; off > 0; off >>= 1) var_sum += sycl::permute_group_by_xor(sg, var_sum, off);
            sycl::group_barrier(it.get_group());   // s_acc is reused
            if (lane == 0) s_acc[warp] = var_sum;
            sycl::group_barrier(it.get_group());
            if (tid == 0) {
                D tot = 0;
                for (int w = 0; w < nw; ++w) tot += s_acc[w];
                d_raw_std[t] = (float) sycl::sqrt(tot / (D) valid);
            }
        });
    });
}

inline sycl::event compute_raw_std_b70(sycl::queue& q, bool has_fp64, const float* logits, int n_tokens, int n_vocab,
                                       float* d_raw_std) {
    return has_fp64 ? raw_std_launch_b70<double>(q, logits, n_tokens, n_vocab, d_raw_std, nullptr)
                    : raw_std_launch_b70<float>(q, logits, n_tokens, n_vocab, d_raw_std, nullptr);
}
inline sycl::event compute_raw_std_b70(sycl::queue& q, const float* logits, int n_tokens, int n_vocab, float* d_raw_std) {
    return compute_raw_std_b70(q, q.get_device().has(sycl::aspect::fp64), logits, n_tokens, n_vocab, d_raw_std);
}
inline sycl::event compute_raw_std_guarded_b70(sycl::queue& q, bool has_fp64, const float* logits, int n_vocab,
                                               const Params* params, float* d_raw_std) {
    return has_fp64 ? raw_std_launch_b70<double>(q, logits, 1, n_vocab, d_raw_std, params)
                    : raw_std_launch_b70<float>(q, logits, 1, n_vocab, d_raw_std, params);
}
inline sycl::event compute_raw_std_guarded_b70(sycl::queue& q, const float* logits, int n_vocab, const Params* params,
                                               float* d_raw_std) {
    return compute_raw_std_guarded_b70(q, q.get_device().has(sycl::aspect::fp64), logits, n_vocab, params, d_raw_std);
}

template <int THREADS, typename D>
inline sycl::event sample_launch(sycl::queue& q, const float* logits, int n_tokens, int n_vocab, const int* history,
                                 int history_len, Params pp, bool greedy, size_t words, int* out,
                                 const float* d_raw_std = nullptr) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<unsigned, 1> bits(sycl::range<1>(words), h);
        sycl::local_accessor<float, 1> sv(sycl::range<1>(THREADS / kWarp), h);
        sycl::local_accessor<int, 1> si(sycl::range<1>(THREADS / kWarp), h);
        sycl::local_accessor<int, 1> sel_ids(sycl::range<1>(kKMax), h);
        sycl::local_accessor<float, 1> sel_logit(sycl::range<1>(kKMax), h);
        h.parallel_for(sycl::nd_range<1>((size_t) n_tokens * THREADS, THREADS),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
            const int t = (int) it.get_group(0);
            const int tid = (int) it.get_local_id(0);
            const float* l = logits + (size_t) t * n_vocab;
            unsigned* b = &bits[0];
            const Window w = load_window<THREADS>(it, history, history_len, pp.penalty_last_n, n_vocab, t, b);

            if (greedy) {
                float wv;
                int wi;
                block_argmax<THREADS>(it, n_vocab, &sv[0], &si[0], [&](int v, float& s) {
                    const float raw = ((pp.logit_bias && pp.bias_scale != 0.0f) ? l[v] + pp.logit_bias[v] * pp.bias_scale : l[v]) +
                                      ctx_bias_for_row(pp, t, v);
                    s = apply_penalties(raw, hit_count(w, b, v), pp);
                    return true;
                }, wv, wi);
                if (tid == 0) out[t] = (wi < n_vocab) ? wi : 0;
                return;
            }

            int k = (pp.top_k > 0 && pp.top_k < kKMax) ? pp.top_k : kKMax;
            if (k > n_vocab) k = n_vocab;

            for (int i = 0; i < k; ++i) {
                float wv;
                int wi;
                block_argmax<THREADS>(it, n_vocab, &sv[0], &si[0], [&](int v, float& s) {
                    for (int j = 0; j < i; ++j) if (sel_ids[j] == v) return false;
                    const float raw = ((pp.logit_bias && pp.bias_scale != 0.0f) ? l[v] + pp.logit_bias[v] * pp.bias_scale : l[v]) +
                                      ctx_bias_for_row(pp, t, v);
                    s = apply_penalties(raw, hit_count(w, b, v), pp);
                    return true;
                }, wv, wi);
                if (tid == 0) {
                    sel_ids[i] = (wi < n_vocab) ? wi : 0;
                    sel_logit[i] = wv;
                }
                sycl::group_barrier(it.get_group());
            }

            const float rstd = d_raw_std ? d_raw_std[t] : 0.0f;
            const int pick = pick_from_list<D>(&sel_ids[0], &sel_logit[0], k, pp, t, nullptr, nullptr, rstd);
            if (tid == 0) out[t] = pick;
        });
    });
}

inline sycl::event sample_launch_dispatch(sycl::queue& q, int wg, bool has_fp64, const float* logits, int n_tokens,
                                          int n_vocab, const int* history, int history_len, Params pp, bool greedy,
                                          size_t words, int* out, const float* d_raw_std = nullptr) {
    if (has_fp64) {
        if (wg == 1024)
            return sample_launch<1024, double>(q, logits, n_tokens, n_vocab, history, history_len, pp, greedy, words, out, d_raw_std);
        if (wg == 512)
            return sample_launch<512, double>(q, logits, n_tokens, n_vocab, history, history_len, pp, greedy, words, out, d_raw_std);
        return sample_launch<256, double>(q, logits, n_tokens, n_vocab, history, history_len, pp, greedy, words, out, d_raw_std);
    }
    if (wg == 1024)
        return sample_launch<1024, float>(q, logits, n_tokens, n_vocab, history, history_len, pp, greedy, words, out, d_raw_std);
    if (wg == 512)
        return sample_launch<512, float>(q, logits, n_tokens, n_vocab, history, history_len, pp, greedy, words, out, d_raw_std);
    return sample_launch<256, float>(q, logits, n_tokens, n_vocab, history, history_len, pp, greedy, words, out, d_raw_std);
}

inline sycl::event split_stage1(sycl::queue& q, const float* logits, int n_tokens, int n_vocab, const int* history,
                                int history_len, Params pp, int k, int nb, float* lv, int* li) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sc(sycl::range<1>(kSplitBl), h);
        sycl::local_accessor<uint8_t, 1> taken(sycl::range<1>(kSplitBl), h);
        sycl::local_accessor<unsigned, 1> bits(sycl::range<1>(kSplitBl / 32), h);
        sycl::local_accessor<float, 1> sv(sycl::range<1>(kSplitT / kWarp), h);
        sycl::local_accessor<int, 1> si(sycl::range<1>(kSplitT / kWarp + 1), h);
        h.parallel_for(sycl::nd_range<2>({(size_t) n_tokens, (size_t) nb * kSplitT}, {1, (size_t) kSplitT}),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kWarp)]] {
            const int t = (int) it.get_group(0), j = (int) it.get_group(1), tid = (int) it.get_local_id(1);
            const int base = j * kSplitBl, n = sycl::min(kSplitBl, n_vocab - base);
            const float* l = logits + (size_t) t * n_vocab;
            const int* hrow = history ? history + (size_t) t * history_len : nullptr;
            int hlen = 0;
            if (hrow) {
                hlen = pp.penalty_last_n < history_len ? pp.penalty_last_n : history_len;
                if (hlen < 0) hlen = 0;
                hrow += history_len - hlen;
            }
            const bool use_bits = hrow != nullptr && hlen > 0;
            if (use_bits) {
                for (int i = tid; i < kSplitBl / 32; i += kSplitT) bits[i] = 0u;
                sycl::group_barrier(it.get_group());
                for (int i = tid; i < hlen; i += kSplitT) {
                    const int v = hrow[i] - base;
                    if (v >= 0 && v < n)
                        sycl::atomic_ref<unsigned, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>(bits[v >> 5]).fetch_or(1u << (v & 31));
                }
                sycl::group_barrier(it.get_group());
            }
            for (int c = tid; c < n; c += kSplitT) {
                const int cnt = use_bits && (bits[c >> 5] & (1u << (c & 31))) ? history_count(hrow, hlen, base + c) : 0;
                const float raw = ((pp.logit_bias && pp.bias_scale != 0.0f)
                                       ? l[base + c] + pp.logit_bias[base + c] * pp.bias_scale
                                       : l[base + c]) + ctx_bias_for_row(pp, t, base + c);
                sc[c] = apply_penalties(raw, cnt, pp);
                taken[c] = 0;
            }
            sycl::group_barrier(it.get_group());
            float* ov = lv + ((size_t) t * nb + j) * k;
            int* oi = li + ((size_t) t * nb + j) * k;
            for (int i = 0; i < k; ++i) {
                float wv;
                int wi;
                group_argmax_local(it, &sc[0], &taken[0], n, &sv[0], &si[0], wv, wi);
                if (tid == 0) {
                    ov[i] = wv;
                    oi[i] = wi < n ? base + wi : n_vocab;
                    if (wi < n) taken[wi] = 1;
                    si[kSplitT / kWarp] = wi < n;
                }
                sycl::group_barrier(it.get_group());
                if (!si[kSplitT / kWarp]) {
                    for (int r = i + 1 + tid; r < k; r += kSplitT) {
                        ov[r] = -std::numeric_limits<float>::infinity();
                        oi[r] = n_vocab;
                    }
                    break;
                }
            }
        });
    });
}

template <typename D>
inline sycl::event split_stage2(sycl::queue& q, int n_tokens, int n_vocab, Params pp, int k, int nb, const float* lv,
                                const int* li, int* out, const Params* device_params = nullptr,
                                const int32_t* step_rec = nullptr, const int32_t* sub_to_id = nullptr,
                                int32_t* ring_out = nullptr, float* probability = nullptr, const float* d_raw_std = nullptr) {
    const int m = nb * k;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> cv(sycl::range<1>((size_t) m), h);
        sycl::local_accessor<int, 1> ci(sycl::range<1>((size_t) m), h);
        sycl::local_accessor<uint8_t, 1> taken(sycl::range<1>((size_t) m), h);
        sycl::local_accessor<float, 1> sv(sycl::range<1>(kSplitT / kWarp), h);
        sycl::local_accessor<int, 1> si(sycl::range<1>(kSplitT / kWarp), h);
        sycl::local_accessor<int, 1> sel_ids(sycl::range<1>(kKMax), h);
        sycl::local_accessor<float, 1> sel_logit(sycl::range<1>(kKMax), h);
        h.parallel_for(sycl::nd_range<2>({(size_t) n_tokens, (size_t) kSplitT}, {1, (size_t) kSplitT}),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kWarp)]] {
            const int t = (int) it.get_group(0), tid = (int) it.get_local_id(1);
            for (int c = tid; c < m; c += kSplitT) {
                const int id = li[(size_t) t * m + c];
                cv[c] = id < n_vocab ? lv[(size_t) t * m + c] : -std::numeric_limits<float>::infinity();
                ci[c] = id;
                taken[c] = 0;
            }
            sycl::group_barrier(it.get_group());
            for (int i = 0; i < k; ++i) {
                float wv;
                int wi;
                group_argmax_local(it, &cv[0], &taken[0], m, &sv[0], &si[0], wv, wi);
                if (tid == 0) {
                    sel_ids[i] = wi < m ? ci[wi] : 0;
                    sel_logit[i] = wv;
                    if (wi < m) taken[wi] = 1;
                }
                sycl::group_barrier(it.get_group());
            }
            Params chain = device_params ? *device_params : pp;
            int keep = device_params ? ((chain.top_k > 0 && chain.top_k < kKMax) ? chain.top_k : kKMax) : k;
            keep = sycl::min(keep, n_vocab);
            if (step_rec) chain.counter = coupled_draft_counter(step_rec[0]);
            float prob = 0;
            const float rstd = d_raw_std ? d_raw_std[t] : 0.0f;
            const int pick = pick_from_list<D>(&sel_ids[0], &sel_logit[0], keep, chain, t, &prob, sub_to_id, rstd);
            if (tid == 0) {
                const int id = sub_to_id ? sub_to_id[pick] : pick;
                out[t] = id;
                if (ring_out) *ring_out = id;
                if (probability) *probability = prob;
            }
        });
    });
}

inline sycl::event split_sample(sycl::queue& q, bool has_fp64, const float* logits, int n_tokens, int n_vocab,
                                const int* history, int history_len, Params pp, int k, int nb, void* scratch,
                                int* out, const float* d_raw_std = nullptr) {
    const size_t lists = (size_t) n_tokens * nb * k;
    auto* lv = static_cast<float*>(scratch);
    auto* li = reinterpret_cast<int*>(lv + lists);
    split_stage1(q, logits, n_tokens, n_vocab, history, history_len, pp, k, nb, lv, li);
    return has_fp64 ? split_stage2<double>(q, n_tokens, n_vocab, pp, k, nb, lv, li, out, nullptr, nullptr, nullptr, nullptr,
                                           nullptr, d_raw_std)
                    : split_stage2<float>(q, n_tokens, n_vocab, pp, k, nb, lv, li, out, nullptr, nullptr, nullptr, nullptr,
                                          nullptr, d_raw_std);
}

inline size_t coupled_draft_scratch_bytes(int nv) {
    if (nv <= 0) return 0;
    const size_t nb = ((size_t) nv + kSplitBl - 1) / kSplitBl;
    if (nb * kKMax > kSplitMax) return 0;
    return nb * kKMax * 8 + (size_t) nv * sizeof(int32_t) + sizeof(float);   // + d_raw_std (Top-n-sigma)
}

inline void coupled_draft_stage(sycl::queue& q, const Params* mapped_params, const int32_t* mapped_hist,
                                Params* params, int32_t* ring, int cap, bool gumbel) {
    q.single_task([=] {
        *params = *mapped_params;
        params->gumbel = gumbel;
    });
    q.parallel_for(sycl::range<1>((size_t) cap), [=](sycl::id<1> i) {
        ring[i] = mapped_hist[i];
    });
}

// Wave 4a (MTP x Language Guard): `ends_ja_mask` (a host-mapped USM bitset of the JA-ending ids) + `prev_tok_dev[*prev_row_idx_dev
// or 0]` make the "this row follows a JA-ending token" decision at run time (the token before draft step j is only known on the
// device).  With either of them null the static ctx_prev_ja_mask path (ctx_bias_for_row) runs, as before.
inline void coupled_draft_sample_ctx(sycl::queue& q, bool has_fp64, float* logits, int nv, const int32_t* sub_to_id,
                                     const int32_t* id_to_sub, int id_vocab, const Params* params, int32_t* ring, int cap,
                                     int j, const int32_t* step_rec, void* scratch, const uint32_t* ends_ja_mask,
                                     const int32_t* prev_tok_dev, const int32_t* prev_row_idx_dev, int32_t* out_id,
                                     float* out_prob) {
    const int nb = (nv + kSplitBl - 1) / kSplitBl;
    const int k = sycl::min(nv, kKMax);
    auto* lv = static_cast<float*>(scratch);
    auto* li = reinterpret_cast<int32_t*>(lv + (size_t) nb * kKMax);
    auto* counts = li + (size_t) nb * kKMax;
    auto* d_raw_std = reinterpret_cast<float*>(counts + nv);   // the scratch tail (coupled_draft_scratch_bytes: + sizeof(float))
    q.memset(counts, 0, (size_t) nv * sizeof(int32_t));
    q.parallel_for(sycl::range<1>((size_t) cap), [=](sycl::id<1> i) {
        const int h = coupled_hist_len(params->penalty_last_n, cap);
        if ((int) i[0] >= h) return;
        const int id = ring[coupled_hist_start(cap, j, h) + i[0]];
        if (id < 0 || id >= id_vocab) return;
        const int sub = id_to_sub ? id_to_sub[id] : id;
        if (sub >= 0 && sub < nv)
            sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(counts[sub]).fetch_add(1);
    });
    // Top-n-sigma: sigma of the RAW logits, read before the in-place bias / penalty write below.  The device-side guard on
    // params->top_nsigma (<= 0 writes 0) keeps the captured graph the same for ON and OFF.
    compute_raw_std_guarded_b70(q, has_fp64, logits, nv, params, d_raw_std);
    q.parallel_for(sycl::range<1>((size_t) nv), [=](sycl::id<1> i) {
        float raw = logits[i];
        const float bs = params->bias_scale;
        const int fid = sub_to_id ? sub_to_id[(int) i[0]] : (int) i[0];
        if (params->logit_bias && bs != 0.0f) {
            if (fid >= 0 && fid < id_vocab) raw += params->logit_bias[fid] * bs;
        }
        // Wave 4a MTP sync: draft step j is window row j; mask is indexed by the full-vocab id.
        if (fid >= 0 && fid < id_vocab) {
            if (ends_ja_mask != nullptr && prev_tok_dev != nullptr) {
                const float cbs = (params->ctx_bias_mask != nullptr) ? params->ctx_bias_scale : 0.0f;
                if (cbs != 0.0f) {
                    const int pidx = prev_row_idx_dev != nullptr ? *prev_row_idx_dev : 0;
                    const int prev = prev_tok_dev[pidx];
                    const bool prev_is_ja =
                        prev >= 0 && prev < id_vocab && ((ends_ja_mask[prev >> 5] >> (prev & 31)) & 1u) != 0u;
                    if (prev_is_ja && ((params->ctx_bias_mask[fid >> 5] >> (fid & 31)) & 1u)) raw += cbs;
                }
            } else {
                raw += ctx_bias_for_row(*params, j, fid);
            }
        }
        logits[i] = apply_penalties(raw, counts[i], *params);
    });
    Params unpenalized;
    split_stage1(q, logits, 1, nv, nullptr, 0, unpenalized, k, nb, lv, li);
    if (has_fp64) {
        split_stage2<double>(q, 1, nv, unpenalized, k, nb, lv, li, out_id, params, step_rec, sub_to_id, ring + cap + j,
                             out_prob, d_raw_std);
    } else {
        split_stage2<float>(q, 1, nv, unpenalized, k, nb, lv, li, out_id, params, step_rec, sub_to_id, ring + cap + j,
                            out_prob, d_raw_std);
    }
}

inline void coupled_draft_sample(sycl::queue& q, bool has_fp64, float* logits, int nv, const int32_t* sub_to_id,
                                 const int32_t* id_to_sub, int id_vocab, const Params* params, int32_t* ring, int cap,
                                 int j, const int32_t* step_rec, void* scratch, int32_t* out_id, float* out_prob) {
    coupled_draft_sample_ctx(q, has_fp64, logits, nv, sub_to_id, id_to_sub, id_vocab, params, ring, cap, j, step_rec, scratch,
                             nullptr, nullptr, nullptr, out_id, out_prob);
}

// Phase 14 D1: greedy argmax, the argmax token's softmax probability and the sub-vocabulary map in ONE launch (a work-group a
// row; two reads of the row, none of a launch between them).  The probability is row_top_prob's bits for the same WG: each
// work-item sums exp(l[i] - l[best]) over i = tid, tid + WG, ..., a sub-group xor-sum, then the WG / 32 sub-group sums added in
// order; p = 1 / total.  best is block_argmax's (ties: the lowest index, as the greedy sampler).  sub_to_id == nullptr: no map.
// Not wired by this file alone: the caller opts in (it replaces sample_tokens + row_top_prob + map_ids on the draft head).
template <int THREADS>
inline sycl::event sample_greedy_prob_map_b70(sycl::queue& q, const float* logits, int n_rows, int n_vocab,
                                              const int32_t* sub_to_id, int32_t* ids_out, float* probs_out) {
    static_assert(THREADS % kWarp == 0 && THREADS / kWarp <= kWarp, "work-group of 1..32 sub-groups");
    return q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> sv(sycl::range<1>(THREADS / kWarp), hd);
        sycl::local_accessor<int, 1> si(sycl::range<1>(THREADS / kWarp), hd);
        sycl::local_accessor<float, 1> part(sycl::range<1>(THREADS / kWarp), hd);
        sycl::local_accessor<int, 1> pick(sycl::range<1>(1), hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) n_rows * THREADS, THREADS),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int t = (int) it.get_group(0), tid = (int) it.get_local_id(0);
            const float* l = logits + (size_t) t * n_vocab;
            float wv;
            int wi;
            block_argmax<THREADS>(it, n_vocab, &sv[0], &si[0], [&](int v, float& s) { s = l[v]; return true; }, wv, wi);
            if (tid == 0) pick[0] = wi < n_vocab ? wi : 0;
            sycl::group_barrier(it.get_group());
            const int best = pick[0];
            const float m = l[best];
            float s = 0.0f;
            for (int i = tid; i < n_vocab; i += THREADS) s += sycl::exp(l[i] - m);
            for (int off = 16; off > 0; off >>= 1) s += sycl::permute_group_by_xor(sg, s, off);
            if ((tid & 31) == 0) part[tid >> 5] = s;
            sycl::group_barrier(it.get_group());
            if (tid == 0) {
                float tot = 0.0f;
                for (int w = 0; w < THREADS / kWarp; ++w) tot += part[w];
                probs_out[t] = 1.0f / tot;
                ids_out[t] = sub_to_id ? sub_to_id[best] : best;
            }
        });
    });
}

// Phase 26 (R3): biased variant of sample_greedy_prob_map_b70 for MTP draft graphs.
// Reads the 4-byte scalar *bias_scale_ptr from mapped USM at execution time (graph-capture invariant,
// no ContractionOff pragma, no h.depends_on). Maps sub-vocab index via sub_to_id when dhead is active.
template <int THREADS>
inline sycl::event sample_greedy_prob_map_biased_b70(sycl::queue& q, const float* logits, int n_rows, int n_vocab,
                                                     const int32_t* sub_to_id, const float* logit_bias,
                                                     const float* bias_scale_ptr, int32_t* ids_out, float* probs_out) {
    static_assert(THREADS % kWarp == 0 && THREADS / kWarp <= kWarp, "work-group of 1..32 sub-groups");
    return q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> sv(sycl::range<1>(THREADS / kWarp), hd);
        sycl::local_accessor<int, 1> si(sycl::range<1>(THREADS / kWarp), hd);
        sycl::local_accessor<float, 1> part(sycl::range<1>(THREADS / kWarp), hd);
        sycl::local_accessor<int, 1> pick(sycl::range<1>(1), hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) n_rows * THREADS, THREADS),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int t = (int) it.get_group(0), tid = (int) it.get_local_id(0);
            const float* l = logits + (size_t) t * n_vocab;
            const float bs = (logit_bias != nullptr && bias_scale_ptr != nullptr) ? *bias_scale_ptr : 0.0f;
            auto score = [&](int v) -> float {
                float x = l[v];
                if (bs != 0.0f) {
                    const int fid = sub_to_id ? sub_to_id[v] : v;
                    x += logit_bias[fid] * bs;
                }
                return x;
            };
            float wv;
            int wi;
            block_argmax<THREADS>(it, n_vocab, &sv[0], &si[0], [&](int v, float& s) { s = score(v); return true; }, wv, wi);
            if (tid == 0) pick[0] = wi < n_vocab ? wi : 0;
            sycl::group_barrier(it.get_group());
            const int best = pick[0];
            const float m = score(best);
            float s = 0.0f;
            for (int i = tid; i < n_vocab; i += THREADS) s += sycl::exp(score(i) - m);
            for (int off = 16; off > 0; off >>= 1) s += sycl::permute_group_by_xor(sg, s, off);
            if ((tid & 31) == 0) part[tid >> 5] = s;
            sycl::group_barrier(it.get_group());
            if (tid == 0) {
                float tot = 0.0f;
                for (int w = 0; w < THREADS / kWarp; ++w) tot += part[w];
                probs_out[t] = 1.0f / tot;
                ids_out[t] = sub_to_id ? sub_to_id[best] : best;
            }
        });
    });
}

// Wave 4a (MTP x Language Guard): the biased greedy draft sampler plus the context bias.  *bias_scale_ptr / *ctx_bias_scale_ptr are
// read from mapped USM at run time (graph-capture invariant).  The ctx bias `*ctx_bias_scale_ptr` is added to the ids of
// ctx_bias_mask when the token before this row (prev_tok_dev[*prev_row_idx_dev or 0]) is JA-ending (ends_ja_mask).  The argmax,
// the softmax probability and the id map are those of sample_greedy_prob_map_biased_b70.
template <int THREADS>
inline sycl::event sample_greedy_prob_map_biased_ctx_b70(
    sycl::queue& q, const float* logits, int n_rows, int n_vocab, const int32_t* sub_to_id, const float* logit_bias,
    const float* bias_scale_ptr, const uint32_t* ctx_bias_mask, const float* ctx_bias_scale_ptr, const uint32_t* ends_ja_mask,
    const int32_t* prev_tok_dev, const int32_t* prev_row_idx_dev, int id_vocab, int32_t* ids_out, float* probs_out) {
    static_assert(THREADS % kWarp == 0 && THREADS / kWarp <= kWarp, "work-group of 1..32 sub-groups");
    return q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> sv(sycl::range<1>(THREADS / kWarp), hd);
        sycl::local_accessor<int, 1> si(sycl::range<1>(THREADS / kWarp), hd);
        sycl::local_accessor<float, 1> part(sycl::range<1>(THREADS / kWarp), hd);
        sycl::local_accessor<int, 1> pick(sycl::range<1>(1), hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) n_rows * THREADS, THREADS),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int t = (int) it.get_group(0), tid = (int) it.get_local_id(0);
            const float* l = logits + (size_t) t * n_vocab;
            const float bs = (logit_bias != nullptr && bias_scale_ptr != nullptr) ? *bias_scale_ptr : 0.0f;
            const float cbs = (ctx_bias_mask != nullptr && ctx_bias_scale_ptr != nullptr && ends_ja_mask != nullptr &&
                               prev_tok_dev != nullptr) ? *ctx_bias_scale_ptr : 0.0f;
            bool prev_is_ja = false;
            if (cbs != 0.0f) {
                const int pidx = prev_row_idx_dev != nullptr ? *prev_row_idx_dev : 0;
                const int prev = prev_tok_dev[pidx];
                if (prev >= 0 && prev < id_vocab) prev_is_ja = ((ends_ja_mask[prev >> 5] >> (prev & 31)) & 1u) != 0u;
            }
            auto score = [&](int v) -> float {
                float x = l[v];
                const int fid = sub_to_id ? sub_to_id[v] : v;
                if (bs != 0.0f && fid >= 0 && fid < id_vocab) x += logit_bias[fid] * bs;
                if (prev_is_ja && fid >= 0 && fid < id_vocab && ((ctx_bias_mask[fid >> 5] >> (fid & 31)) & 1u)) x += cbs;
                return x;
            };
            float wv;
            int wi;
            block_argmax<THREADS>(it, n_vocab, &sv[0], &si[0], [&](int v, float& s) { s = score(v); return true; }, wv, wi);
            if (tid == 0) pick[0] = wi < n_vocab ? wi : 0;
            sycl::group_barrier(it.get_group());
            const int best = pick[0];
            const float m = score(best);
            float s = 0.0f;
            for (int i = tid; i < n_vocab; i += THREADS) s += sycl::exp(score(i) - m);
            for (int off = 16; off > 0; off >>= 1) s += sycl::permute_group_by_xor(sg, s, off);
            if ((tid & 31) == 0) part[tid >> 5] = s;
            sycl::group_barrier(it.get_group());
            if (tid == 0) {
                float tot = 0.0f;
                for (int w = 0; w < THREADS / kWarp; ++w) tot += part[w];
                probs_out[t] = 1.0f / tot;
                ids_out[t] = sub_to_id ? sub_to_id[best] : best;
            }
        });
    });
}

}  // namespace own::sampler_b70
