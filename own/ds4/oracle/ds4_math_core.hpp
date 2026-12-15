// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/ds4/oracle/ds4_math_core.hpp - Ground-truth CPU FP32 mathematical primitives for DeepSeek-V4.1-Flash-1214
// implementing all 9 official P0 mathematical specifications (Guide 04 §2 P0-1..P0-9).
//
// Shared by:
//   * archi_ds4_math_test (Gate DS2-0 Key 1: shrunk 6-pattern synthetic model vs independent Python/NumPy reference)
//   * architec-ds4-oracle (Gate DS2-0 Key 2/3 & .ds4gold golden tap extraction on real pack)
//
// Host-only, pure MIT, zero external dependencies, strict x86-64-v3 safe (AVX2 FMA micro-kernel when compiled with
// -march=x86-64-v3; zero AVX-512 instructions here).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <thread>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "../kernels/fp4_e2m1_common_b70.hpp"
#include "../kernels/cpu/ds4_iq1s_cpu.hpp"
#include "../../kernels/cpu/gguf_cpu_traits_b70.hpp"

namespace archi_own::ds4_math {

struct Ds4HyperParams {
    uint32_t n_layers = 40;
    uint32_t d_model = 5120;
    uint32_t hc_count = 4;
    uint32_t n_head = 64;
    uint32_t n_head_kv = 1;
    uint32_t d_kv = 512;
    uint32_t q_lora_rank = 1280;
    uint32_t output_group_count = 8;
    uint32_t output_lora_rank = 1024;
    uint32_t swa_window = 128;
    uint32_t rope_dim = 64;

    float rope_freq_base = 10000.0f;
    float compress_rope_freq_base = 160000.0f;
    float yarn_factor = 16.0f;
    float yarn_orig_ctx = 65536.0f;
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;

    uint32_t idx_head_count = 32;
    uint32_t idx_key_length = 128;
    uint32_t idx_top_k = 512;
    int32_t cand_source_layer = 20;
    uint32_t cand_top_k_blocks = 2048;
    uint32_t cand_block_size = 8;

    uint32_t n_expert = 384;
    uint32_t expert_used = 6;
    uint32_t d_ff = 2304;
    uint32_t vocab_size = 129280;
    uint32_t ple_dim = 256;
    uint32_t ple_heads_per_layer = 24;

    float rms_eps = 1e-20f;
    float hc_eps = 1e-6f;
    uint32_t sinkhorn_iters = 20;
    float expert_weights_scale = 1.5f;
    float swiglu_clamp = 10.0f;

    std::vector<int32_t> compress_ratios;     // length >= n_layers
    std::vector<int32_t> kv_source_layers;    // e.g. {2, 8, 14, 20}
    std::vector<int32_t> idx_source_layers;   // e.g. {2, 8, 14, 20, 24, 28, 32, 36}
    std::vector<int32_t> ple_layers;          // e.g. {1, 14}

    static Ds4HyperParams make_default_748b() {
        Ds4HyperParams hp{};
        hp.compress_ratios.assign(40, 1);
        hp.compress_ratios[0] = 0;
        hp.compress_ratios[1] = 0;
        for (int i = 2; i < 20; ++i) hp.compress_ratios[(size_t) i] = 2;
        for (int i = 20; i < 40; ++i) hp.compress_ratios[(size_t) i] = 1;
        hp.kv_source_layers = {2, 8, 14, 20};
        hp.idx_source_layers = {2, 8, 14, 20, 24, 28, 32, 36};
        hp.ple_layers = {1, 14};
        return hp;
    }

    int32_t compress_ratio(int32_t layer) const noexcept {
        if (layer < 0 || (size_t) layer >= compress_ratios.size()) return 0;
        return compress_ratios[(size_t) layer];
    }

    bool is_kv_source(int32_t layer) const noexcept {
        return std::find(kv_source_layers.begin(), kv_source_layers.end(), layer) != kv_source_layers.end();
    }

    bool is_idx_source(int32_t layer) const noexcept {
        return std::find(idx_source_layers.begin(), idx_source_layers.end(), layer) != idx_source_layers.end();
    }

    int32_t kv_source_for(int32_t layer) const noexcept {
        if (compress_ratio(layer) == 0) return -1;
        int32_t best = -1;
        for (int32_t s : kv_source_layers) {
            if (s <= layer) best = s;
        }
        return best;
    }

    int32_t idx_source_for(int32_t layer) const noexcept {
        if (compress_ratio(layer) == 0) return -1;
        int32_t best = -1;
        for (int32_t s : idx_source_layers) {
            if (s <= layer) best = s;
        }
        return best;
    }

    int32_t ple_slot_for(int32_t layer) const noexcept {
        for (size_t i = 0; i < ple_layers.size(); ++i) {
            if (ple_layers[i] == layer) return (int32_t) i;
        }
        return -1;
    }
};

// ---- Scalar / FP32-exact math primitives (P0-1 .. P0-9) -----------------------------------------------------------

inline float sigmoid_f32(float x) noexcept {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

/// RMSNorm without weight (used by mHC 20480d and Engram per-stream 5120d).
/// Accumulated in FP64 internally to avoid catastrophic cancellation with eps=1e-20.
inline void rms_norm_no_weight(const float* x, float* y, uint32_t n, float eps = 1e-20f) noexcept {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; ++i) ss += (double) x[i] * (double) x[i];
    const float inv = (float) (1.0 / std::sqrt(ss / (double) n + (double) eps));
    for (uint32_t i = 0; i < n; ++i) y[i] = x[i] * inv;
}

/// RMSNorm with F32 weight (eps=1e-20).
inline void rms_norm(const float* x, const float* w, float* y, uint32_t n, float eps = 1e-20f) noexcept {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; ++i) ss += (double) x[i] * (double) x[i];
    const float inv = (float) (1.0 / std::sqrt(ss / (double) n + (double) eps));
    for (uint32_t i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
}

/// P0-7: Build inverse frequency table for adjacent-pair RoPE (n_pairs = rope_dim / 2).
///   * use_yarn == false (r == 0: L00/L01): base = 10000, pure extrapolation.
///   * use_yarn == true  (r >  0: L02..39): base = 160000, YaRN frequency interpolation, amplitude mscale == 1.0 FIXED!
inline void rope_build_inv_freq(uint32_t rope_dim, float base, bool use_yarn, float factor, float orig_ctx,
                                float beta_fast, float beta_slow, std::vector<double>& inv_freq_out) {
    const uint32_t n_pairs = rope_dim / 2u;
    inv_freq_out.resize(n_pairs);
    constexpr double kTwoPi = 2.0 * 3.1415926535897932384626433832795;
    double corr_low = 0.0, corr_high = 0.0;
    if (use_yarn) {
        const double log_b = 2.0 * std::log((double) base);
        corr_low = std::floor((double) rope_dim * std::log((double) orig_ctx / ((double) beta_fast * kTwoPi)) / log_b);
        corr_high = std::ceil((double) rope_dim * std::log((double) orig_ctx / ((double) beta_slow * kTwoPi)) / log_b);
        if (corr_low < 0.0) corr_low = 0.0;
        if (corr_high > (double) (n_pairs - 1u)) corr_high = (double) (n_pairs - 1u);
    }
    for (uint32_t k = 0; k < n_pairs; ++k) {
        const double extrap = 1.0 / std::pow((double) base, (2.0 * (double) k) / (double) rope_dim);
        if (!use_yarn) {
            inv_freq_out[k] = extrap;
        } else {
            const double interp = extrap / (double) factor;
            const double denom = (corr_high - corr_low > 0.001) ? (corr_high - corr_low) : 0.001;
            double y = ((double) k - corr_low) / denom;
            if (y < 0.0) y = 0.0;
            if (y > 1.0) y = 1.0;
            const double ramp = 1.0 - y;  // 1 = extrap (low pair idx), 0 = interp (high pair idx)
            inv_freq_out[k] = interp * (1.0 - ramp) + extrap * ramp;
        }
    }
}

/// P0-7: Apply adjacent even/odd pair RoPE (or inverse De-RoPE when `inverse == true`) to the TAIL `rope_dim`
/// elements of `vec[0..dim-1]`.  Amplitude mscale is strictly 1.0 (no YaRN magnitude boost).
inline void rope_apply_tail(float* vec, uint32_t dim, uint32_t rope_dim, int64_t pos,
                            const std::vector<double>& inv_freq, bool inverse = false) noexcept {
    const uint32_t off = dim - rope_dim;
    const uint32_t n_pairs = rope_dim / 2u;
    for (uint32_t k = 0; k < n_pairs; ++k) {
        const double theta = (double) pos * inv_freq[k];
        const float c = (float) std::cos(theta);
        const float s = (float) (inverse ? -std::sin(theta) : std::sin(theta));
        const float x0 = vec[off + 2u * k];
        const float x1 = vec[off + 2u * k + 1u];
        vec[off + 2u * k] = x0 * c - x1 * s;
        vec[off + 2u * k + 1u] = x0 * s + x1 * c;
    }
}

/// P0-5: Single-Pass mHC parameter computation (20-iteration Sinkhorn-Knopp).
///   * fn_weight: [24, hc_count * d_model] row-major FP32 (24 rows of length d_out_hc).
///   * base:      [24] (pre[0..3], post[4..7], comb[8..23])
///   * scale:     [3]  (scale[0]=pre, scale[1]=post, scale[2]=comb)
struct MhcMix {
    float pre[4]{};
    float post[4]{};
    float comb[4][4]{};
};

inline void mhc_compute_mix(const float* h_4xD, uint32_t hc_count, uint32_t d_model,
                            const float* fn_weight, const float* base24, const float* scale3,
                            float rms_eps, float hc_eps, uint32_t sinkhorn_iters, MhcMix& out) noexcept {
    const uint32_t n = hc_count * d_model;
    double ss = 0.0;
    for (uint32_t i = 0; i < n; ++i) ss += (double) h_4xD[i] * (double) h_4xD[i];
    const float inv_rms = (float) (1.0 / std::sqrt(ss / (double) n + (double) rms_eps));

    const uint32_t n_out = hc_count + hc_count + hc_count * hc_count;  // 24 for hc=4
    float m[24]{};
    for (uint32_t r = 0; r < n_out; ++r) {
        const float* wr = fn_weight + (size_t) r * n;
        double acc = 0.0;
        for (uint32_t i = 0; i < n; ++i) acc += (double) h_4xD[i] * (double) wr[i];
        m[r] = (float) acc * inv_rms;
    }

    for (uint32_t c = 0; c < hc_count; ++c) {
        out.pre[c] = sigmoid_f32(m[c] * scale3[0] + base24[c]) + hc_eps;
        out.post[c] = 2.0f * sigmoid_f32(m[hc_count + c] * scale3[1] + base24[hc_count + c]);
    }

    // Iteration 0: row_softmax + hc_eps -> column normalize (/(col_sum + hc_eps))
    const uint32_t c_off = 2u * hc_count;
    for (uint32_t i = 0; i < hc_count; ++i) {
        float row_raw[4];
        float mx = -1e30f;
        for (uint32_t j = 0; j < hc_count; ++j) {
            const float v = m[c_off + i * hc_count + j] * scale3[2] + base24[c_off + i * hc_count + j];
            row_raw[j] = v;
            if (v > mx) mx = v;
        }
        float s = 0.0f;
        for (uint32_t j = 0; j < hc_count; ++j) {
            out.comb[i][j] = std::exp(row_raw[j] - mx);
            s += out.comb[i][j];
        }
        const float inv_s = 1.0f / s;
        for (uint32_t j = 0; j < hc_count; ++j) {
            out.comb[i][j] = out.comb[i][j] * inv_s + hc_eps;
        }
    }
    // Column normalize after iter 0 row_softmax
    for (uint32_t j = 0; j < hc_count; ++j) {
        float cs = hc_eps;
        for (uint32_t i = 0; i < hc_count; ++i) cs += out.comb[i][j];
        const float inv_cs = 1.0f / cs;
        for (uint32_t i = 0; i < hc_count; ++i) out.comb[i][j] *= inv_cs;
    }
    // Remaining (sinkhorn_iters - 1) = 19 iterations of (row normalize -> col normalize)
    for (uint32_t it = 1; it < sinkhorn_iters; ++it) {
        for (uint32_t i = 0; i < hc_count; ++i) {
            float rs = hc_eps;
            for (uint32_t j = 0; j < hc_count; ++j) rs += out.comb[i][j];
            const float inv_rs = 1.0f / rs;
            for (uint32_t j = 0; j < hc_count; ++j) out.comb[i][j] *= inv_rs;
        }
        for (uint32_t j = 0; j < hc_count; ++j) {
            float cs = hc_eps;
            for (uint32_t i = 0; i < hc_count; ++i) cs += out.comb[i][j];
            const float inv_cs = 1.0f / cs;
            for (uint32_t i = 0; i < hc_count; ++i) out.comb[i][j] *= inv_cs;
        }
    }
}

/// P0-5: Collapse 4-stream H [hc_count, d_model] into 1-stream [d_model] using lagged `pre_prev[hc_count]`.
inline void mhc_collapse(const float* h_4xD, const float* pre_prev, uint32_t hc_count, uint32_t d_model,
                         float* out_D) noexcept {
    for (uint32_t d = 0; d < d_model; ++d) {
        float acc = 0.0f;
        for (uint32_t c = 0; c < hc_count; ++c) acc += pre_prev[c] * h_4xD[(size_t) c * d_model + d];
        out_D[d] = acc;
    }
}

/// P0-5: In-place residual update (official model.py hc_post):
///   H_new[out_stream = i, d] = sum_{in_stream = j} comb[j][i] * H[j, d] + post[i] * sub_out[d].
/// Note: comb is [hc_in, hc_out]; sum is contracted over dim=0 (in_stream j), NOT dim=1!
inline void mhc_update_residual(float* h_4xD, const float* sub_out_D, const MhcMix& mix,
                                uint32_t hc_count, uint32_t d_model) noexcept {
    for (uint32_t d = 0; d < d_model; ++d) {
        float old_v[4];
        for (uint32_t j = 0; j < hc_count; ++j) old_v[j] = h_4xD[(size_t) j * d_model + d];
        const float sd = sub_out_D[d];
        for (uint32_t i = 0; i < hc_count; ++i) {
            float acc = mix.post[i] * sd;
            for (uint32_t j = 0; j < hc_count; ++j) acc += mix.comb[j][i] * old_v[j];
            h_4xD[(size_t) i * d_model + d] = acc;
        }
    }
}

/// P0-6: Apply Engram gating to 4-stream H [hc_count, d_model] from pre-projected `kv_all[(hc_count+1)*d_model]`
/// (first hc_count*d_model = key[hc_count, d_model], tail d_model = value[d_model]) and `engram_gate[hc_count, d_model]`.
inline void engram_gate_apply(float* h_4xD, const float* kv_all, const float* engram_gate,
                              uint32_t hc_count, uint32_t d_model, float rms_eps, bool is_dead) noexcept {
    if (is_dead) return;  // Image/DEAD token -> g_c = 0 (P0-6)
    const float* value = kv_all + (size_t) hc_count * d_model;
    const double inv_sqrt_d = 1.0 / std::sqrt((double) d_model);
    for (uint32_t c = 0; c < hc_count; ++c) {
        float* xc = h_4xD + (size_t) c * d_model;
        const float* kc = kv_all + (size_t) c * d_model;
        const float* gc = engram_gate + (size_t) c * d_model;
        double sx = 0.0, sk = 0.0;
        for (uint32_t d = 0; d < d_model; ++d) {
            sx += (double) xc[d] * (double) xc[d];
            sk += (double) kc[d] * (double) kc[d];
        }
        const double inv_rx = 1.0 / std::sqrt(sx / (double) d_model + (double) rms_eps);
        const double inv_rk = 1.0 / std::sqrt(sk / (double) d_model + (double) rms_eps);
        double dot = 0.0;
        for (uint32_t d = 0; d < d_model; ++d) {
            dot += ((double) xc[d] * inv_rx) * ((double) kc[d] * inv_rk) * (double) gc[d];
        }
        dot *= inv_sqrt_d;
        const float dot_f = (float) dot;
        const float ad = std::fabs(dot_f);
        const float sq = std::sqrt(ad > 1e-6f ? ad : 1e-6f);
        const float signed_sq = std::copysign(sq, dot_f);
        const float gate = sigmoid_f32(signed_sq);
        for (uint32_t d = 0; d < d_model; ++d) {
            xc[d] += gate * value[d];
        }
    }
}

/// P0-3: MoE Router `gating_func = 4` (sqrt(softplus(logits))) in pure FP32.
/// `bias` (exp_probs_b or exp_probs_b_vl) is used ONLY for Top-K selection (`scores + bias`).
/// Output weights use UNBIASED `scores`, normalized by `sum + 1e-20f`, then multiplied by `weights_scale` (1.5).
inline void router_sqrt_softplus_topk(const float* logits, const float* bias, uint32_t n_expert, uint32_t k,
                                      float weights_scale, int32_t* out_ids, float* out_weights,
                                      const int16_t* pinned_ids = nullptr) noexcept {
    std::vector<float> scores(n_expert);
    for (uint32_t e = 0; e < n_expert; ++e) {
        const float z = logits[e];
        // Numerically stable softplus(z) = max(z, 0) + log1p(exp(-|z|))
        const float sp = (z > 0.0f ? z : 0.0f) + std::log1p(std::exp(-std::fabs(z)));
        scores[e] = std::sqrt(sp > 0.0f ? sp : 0.0f);
    }

    if (pinned_ids != nullptr) {
        for (uint32_t i = 0; i < k; ++i) out_ids[i] = (int32_t) pinned_ids[i];
    } else {
        std::vector<std::pair<float, int32_t>> cand(n_expert);
        for (uint32_t e = 0; e < n_expert; ++e) {
            cand[e] = {scores[e] + (bias ? bias[e] : 0.0f), (int32_t) e};
        }
        std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                          [](const auto& a, const auto& b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
        for (uint32_t i = 0; i < k; ++i) out_ids[i] = cand[i].second;
    }

    float sum_s = 1e-20f;
    for (uint32_t i = 0; i < k; ++i) sum_s += scores[(size_t) out_ids[i]];
    const float inv_s = weights_scale / sum_s;
    for (uint32_t i = 0; i < k; ++i) out_weights[i] = scores[(size_t) out_ids[i]] * inv_s;
}

/// P0-1 & P0-8: Exact CPU reference Hierarchical Sparse Indexer selection for one query position `pos`.
///   * n_vis = (pos + 1) / compress_ratio  (NO SWA exclusion mask!)
///   * score(j) = sum_{h=0..H-1} max(0, dot(iq[h], ik[j])) * iw[h]   where iw = (h @ W_proj) / sqrt(H * D_idx)
///   * If `do_coarse && n_blocks > cand_top_k_blocks`: compute block max scores (block_size=8), add +1e30f Pin to
///     latest block `(n_vis - 1) / block_size`, keep top `cand_top_k_blocks` blocks into `out_cand_blocks`.
///   * Fine selection: evaluate either all `0..n_vis-1` or entries within `in_cand_blocks`, pick top `idx_top_k`.
inline void csa2_indexer_select_one(int32_t pos, int32_t compress_ratio, uint32_t idx_heads, uint32_t idx_k_dim,
                                    uint32_t top_k, uint32_t block_size, uint32_t top_k_blocks,
                                    bool do_coarse, const std::vector<int32_t>* reuse_cand_blocks,
                                    const float* iq_HxD, const float* iw_H,
                                    const float* ik_all,  // [n_total_entries, idx_k_dim]
                                    std::vector<int32_t>* out_cand_blocks,
                                    std::vector<int32_t>& out_selected) {
    out_selected.clear();
    if (out_cand_blocks) out_cand_blocks->clear();
    if (compress_ratio <= 0) return;
    const int32_t n_vis = (pos + 1) / compress_ratio;
    if (n_vis <= 0) return;

    auto score_entry = [&](int32_t j) noexcept -> float {
        const float* kj = ik_all + (size_t) j * idx_k_dim;
        float total = 0.0f;
        for (uint32_t h = 0; h < idx_heads; ++h) {
            const float* qh = iq_HxD + (size_t) h * idx_k_dim;
            float dot = 0.0f;
#if defined(__AVX2__)
            __m256 vsum = _mm256_setzero_ps();
            uint32_t d = 0;
            for (; d + 8u <= idx_k_dim; d += 8u) {
                vsum = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d), _mm256_loadu_ps(kj + d), vsum);
            }
            __m128 lo = _mm256_castps256_ps128(vsum);
            __m128 hi = _mm256_extractf128_ps(vsum, 1);
            __m128 s = _mm_add_ps(lo, hi);
            s = _mm_hadd_ps(s, s);
            s = _mm_hadd_ps(s, s);
            dot = _mm_cvtss_f32(s);
            for (; d < idx_k_dim; ++d) dot += qh[d] * kj[d];
#else
            for (uint32_t d = 0; d < idx_k_dim; ++d) dot += qh[d] * kj[d];
#endif
            if (dot > 0.0f) total += dot * iw_H[h];
        }
        return total;
    };

    const int32_t n_blocks = (n_vis + (int32_t) block_size - 1) / (int32_t) block_size;
    std::vector<std::pair<float, int32_t>> cand_scores;

    if (do_coarse && n_blocks > (int32_t) top_k_blocks) {
        std::vector<float> all_scores((size_t) n_vis);
        std::vector<std::pair<float, int32_t>> blk_scores((size_t) n_blocks);
        for (int32_t b = 0; b < n_blocks; ++b) {
            const int32_t j0 = b * (int32_t) block_size;
            const int32_t j1 = (std::min)(n_vis, j0 + (int32_t) block_size);
            float bmax = -1e30f;
            for (int32_t j = j0; j < j1; ++j) {
                const float sc = score_entry(j);
                all_scores[(size_t) j] = sc;
                if (sc > bmax) bmax = sc;
            }
            // P0-1: Latest block Pin (+1e30f) guarantees the partially filled trailing block survives coarse pruning.
            if (b == n_blocks - 1) bmax += 1e30f;
            blk_scores[(size_t) b] = {bmax, b};
        }
        std::partial_sort(blk_scores.begin(), blk_scores.begin() + top_k_blocks, blk_scores.end(),
                          [](const auto& a, const auto& b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
        std::vector<int32_t> kept_blocks(top_k_blocks);
        for (uint32_t i = 0; i < top_k_blocks; ++i) kept_blocks[i] = blk_scores[i].second;
        if (out_cand_blocks) *out_cand_blocks = kept_blocks;

        cand_scores.reserve((size_t) top_k_blocks * block_size);
        for (int32_t b : kept_blocks) {
            const int32_t j0 = b * (int32_t) block_size;
            const int32_t j1 = (std::min)(n_vis, j0 + (int32_t) block_size);
            for (int32_t j = j0; j < j1; ++j) cand_scores.emplace_back(all_scores[(size_t) j], j);
        }
    } else if (reuse_cand_blocks != nullptr && !reuse_cand_blocks->empty()) {
        cand_scores.reserve(reuse_cand_blocks->size() * block_size);
        for (int32_t b : *reuse_cand_blocks) {
            const int32_t j0 = b * (int32_t) block_size;
            const int32_t j1 = (std::min)(n_vis, j0 + (int32_t) block_size);
            for (int32_t j = j0; j < j1; ++j) cand_scores.emplace_back(score_entry(j), j);
        }
    } else {
        if (n_vis <= (int32_t) top_k) {
            // All visible entries fit without pruning -> keep all 0..n_vis-1 in ascending order.
            out_selected.resize((size_t) n_vis);
            std::iota(out_selected.begin(), out_selected.end(), 0);
            return;
        }
        cand_scores.resize((size_t) n_vis);
        for (int32_t j = 0; j < n_vis; ++j) cand_scores[(size_t) j] = {score_entry(j), j};
    }

    const size_t keep = (std::min)(cand_scores.size(), (size_t) top_k);
    if (cand_scores.size() > keep) {
        std::partial_sort(cand_scores.begin(), cand_scores.begin() + (ptrdiff_t) keep, cand_scores.end(),
                          [](const auto& a, const auto& b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
    }
    out_selected.resize(keep);
    for (size_t i = 0; i < keep; ++i) out_selected[i] = cand_scores[i].second;
}

/// P0-1, P0-7, P0-8: Exact CSA2 + SWA-128 Attention with attn_sinks and output De-RoPE for one query position `pos`.
///   * Concatenates SWA-128 window `[max(0, pos - swa + 1) .. pos]` and selected Global KV entries simultaneously.
///   * Initializes Online Softmax with `(m = attn_sinks[h], l = 1.0, o = 0)` -> exact sink & NaN-proof even with 0 KVs.
///   * Applies inverse RoPE (De-RoPE) to the tail `rope_dim` of each head's output `o[h, d_kv - rope_dim .. d_kv - 1]`.
inline void csa2_attention_one(int32_t pos, uint32_t n_head, uint32_t d_kv, uint32_t swa_window, uint32_t rope_dim,
                               const float* q_HxD, const float* swa_kv_TxD, const float* comp_kv_ExD,
                               const int32_t* selected_idx, size_t n_selected, const float* attn_sinks,
                               const std::vector<double>& inv_freq, float* out_HxD) noexcept {
    const float scale = 1.0f / std::sqrt((float) d_kv);
    const int32_t swa_start = (pos + 1 > (int32_t) swa_window) ? (pos + 1 - (int32_t) swa_window) : 0;
    const int32_t swa_end = pos + 1;

    auto dot_vec = [&](const float* a, const float* b) noexcept -> float {
#if defined(__AVX2__)
        __m256 vsum = _mm256_setzero_ps();
        uint32_t d = 0;
        for (; d + 8u <= d_kv; d += 8u) {
            vsum = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), vsum);
        }
        __m128 lo = _mm256_castps256_ps128(vsum);
        __m128 hi = _mm256_extractf128_ps(vsum, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        float acc = _mm_cvtss_f32(s);
        for (; d < d_kv; ++d) acc += a[d] * b[d];
        return acc;
#else
        float acc = 0.0f;
        for (uint32_t d = 0; d < d_kv; ++d) acc += a[d] * b[d];
        return acc;
#endif
    };

    auto update_online = [&](float logit, const float* v, float& m, float& l, float* o) noexcept {
        if (logit > m) {
            const float alpha = std::exp(m - logit);
            m = logit;
            l = l * alpha + 1.0f;
#if defined(__AVX2__)
            const __m256 va = _mm256_set1_ps(alpha);
            uint32_t d = 0;
            for (; d + 8u <= d_kv; d += 8u) {
                __m256 vo = _mm256_loadu_ps(o + d);
                __m256 vv = _mm256_loadu_ps(v + d);
                _mm256_storeu_ps(o + d, _mm256_fmadd_ps(vo, va, vv));
            }
            for (; d < d_kv; ++d) o[d] = o[d] * alpha + v[d];
#else
            for (uint32_t d = 0; d < d_kv; ++d) o[d] = o[d] * alpha + v[d];
#endif
        } else {
            const float beta = std::exp(logit - m);
            l += beta;
#if defined(__AVX2__)
            const __m256 vb = _mm256_set1_ps(beta);
            uint32_t d = 0;
            for (; d + 8u <= d_kv; d += 8u) {
                __m256 vo = _mm256_loadu_ps(o + d);
                __m256 vv = _mm256_loadu_ps(v + d);
                _mm256_storeu_ps(o + d, _mm256_fmadd_ps(vv, vb, vo));
            }
            for (; d < d_kv; ++d) o[d] += beta * v[d];
#else
            for (uint32_t d = 0; d < d_kv; ++d) o[d] += beta * v[d];
#endif
        }
    };

    for (uint32_t h = 0; h < n_head; ++h) {
        const float* qh = q_HxD + (size_t) h * d_kv;
        float* oh = out_HxD + (size_t) h * d_kv;
        std::memset(oh, 0, (size_t) d_kv * sizeof(float));
        // Exact Attention Sink initialization (P0-8): dummy logit = attn_sinks[h] with value = 0.
        float m = (attn_sinks != nullptr) ? attn_sinks[h] : -1e30f;
        float l = (attn_sinks != nullptr) ? 1.0f : 0.0f;

        for (int32_t s = swa_start; s < swa_end; ++s) {
            const float* kv = swa_kv_TxD + (size_t) s * d_kv;
            update_online(dot_vec(qh, kv) * scale, kv, m, l, oh);
        }
        if (comp_kv_ExD != nullptr && selected_idx != nullptr) {
            for (size_t i = 0; i < n_selected; ++i) {
                const float* kv = comp_kv_ExD + (size_t) selected_idx[i] * d_kv;
                update_online(dot_vec(qh, kv) * scale, kv, m, l, oh);
            }
        }
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        for (uint32_t d = 0; d < d_kv; ++d) oh[d] *= inv_l;

        // P0-7: Mandatory inverse RoPE (De-RoPE) on tail rope_dim [d_kv - rope_dim .. d_kv - 1] before wo_a!
        rope_apply_tail(oh, d_kv, rope_dim, (int64_t) pos, inv_freq, /*inverse=*/true);
    }
}

// ---- Multi-threaded AVX2 quantized-weight matrix multiply (Y[T, N] = X[T, K] @ W[N, K]^T) -------------------------

inline void dot_f32_row_batch(const float* w_row, const float* X, size_t T, uint32_t K, size_t x_stride,
                              float* Y_col, size_t y_stride) noexcept {
    size_t t = 0;
#if defined(__AVX2__)
    auto hsum256 = [](__m256 v) noexcept -> float {
        __m128 lo = _mm256_castps256_ps128(v);
        __m128 hi = _mm256_extractf128_ps(v, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        return _mm_cvtss_f32(s);
    };
    // 4-token register blocking shares each w_row load across 4 tokens (4x L1/L2 bandwidth efficiency).
    for (; t + 4u <= T; t += 4u) {
        const float* x0 = X + (t + 0u) * x_stride;
        const float* x1 = X + (t + 1u) * x_stride;
        const float* x2 = X + (t + 2u) * x_stride;
        const float* x3 = X + (t + 3u) * x_stride;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        uint32_t k = 0;
        for (; k + 8u <= K; k += 8u) {
            const __m256 wv = _mm256_loadu_ps(w_row + k);
            a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x0 + k), a0);
            a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x1 + k), a1);
            a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x2 + k), a2);
            a3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x3 + k), a3);
        }
        float r0 = hsum256(a0), r1 = hsum256(a1), r2 = hsum256(a2), r3 = hsum256(a3);
        for (; k < K; ++k) {
            const float wv = w_row[k];
            r0 += wv * x0[k];
            r1 += wv * x1[k];
            r2 += wv * x2[k];
            r3 += wv * x3[k];
        }
        Y_col[(t + 0u) * y_stride] = r0;
        Y_col[(t + 1u) * y_stride] = r1;
        Y_col[(t + 2u) * y_stride] = r2;
        Y_col[(t + 3u) * y_stride] = r3;
    }
    for (; t < T; ++t) {
        const float* xt = X + t * x_stride;
        __m256 s0 = _mm256_setzero_ps();
        __m256 s1 = _mm256_setzero_ps();
        uint32_t k = 0;
        for (; k + 16u <= K; k += 16u) {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(w_row + k + 0), _mm256_loadu_ps(xt + k + 0), s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(w_row + k + 8), _mm256_loadu_ps(xt + k + 8), s1);
        }
        s0 = _mm256_add_ps(s0, s1);
        for (; k + 8u <= K; k += 8u) {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(w_row + k), _mm256_loadu_ps(xt + k), s0);
        }
        float acc = hsum256(s0);
        for (; k < K; ++k) acc += w_row[k] * xt[k];
        Y_col[t * y_stride] = acc;
    }
#else
    for (; t < T; ++t) {
        const float* xt = X + t * x_stride;
        float acc = 0.0f;
        for (uint32_t k = 0; k < K; ++k) acc += w_row[k] * xt[k];
        Y_col[t * y_stride] = acc;
    }
#endif
}

/// Multi-threaded exact quantized weight matmul: Y[T, N] = X[T, K] @ dequant(W[N, K])^T.
/// Decodes each weight row once to FP32 and multiplies against all T tokens using 4x-unrolled AVX2 FMA.
inline void matmul_quant_f32(const uint8_t* w_raw, int32_t ggml_type, uint32_t N, uint32_t K,
                             const float* X, size_t T, size_t x_stride,
                             float* Y, size_t y_stride, int n_threads = 0) {
    const size_t rb = own::cpu::traits::row_size(ggml_type, (int64_t) K);
    const int hw = (int) (std::max)(1u, std::thread::hardware_concurrency());
    int nt = (n_threads > 0) ? n_threads : hw;
    if ((uint32_t) nt > N) nt = (int) N;
    if (nt <= 1 || (uint64_t) N * (uint64_t) K * (uint64_t) T < 262144ull) {
        std::vector<float> w_row(K);
        for (uint32_t r = 0; r < N; ++r) {
            const uint8_t* rp = w_raw + (size_t) r * rb;
            const float* wf = nullptr;
            if (ggml_type == own::cpu::traits::ty::F32) {
                wf = reinterpret_cast<const float*>(rp);
            } else {
                own::cpu::traits::to_float(ggml_type, rp, w_row.data(), (int64_t) K);
                wf = w_row.data();
            }
            dot_f32_row_batch(wf, X, T, K, x_stride, Y + r, y_stride);
        }
        return;
    }

    auto worker = [&](int tid) {
        const uint32_t r0 = (uint32_t) (((uint64_t) N * (uint64_t) tid) / (uint64_t) nt);
        const uint32_t r1 = (uint32_t) (((uint64_t) N * (uint64_t) (tid + 1)) / (uint64_t) nt);
        std::vector<float> w_row(K);
        for (uint32_t r = r0; r < r1; ++r) {
            const uint8_t* rp = w_raw + (size_t) r * rb;
            const float* wf = nullptr;
            if (ggml_type == own::cpu::traits::ty::F32) {
                wf = reinterpret_cast<const float*>(rp);
            } else {
                own::cpu::traits::to_float(ggml_type, rp, w_row.data(), (int64_t) K);
                wf = w_row.data();
            }
            dot_f32_row_batch(wf, X, T, K, x_stride, Y + r, y_stride);
        }
    };
    std::vector<std::thread> threads;
    threads.reserve((size_t) nt - 1u);
    for (int t = 1; t < nt; ++t) threads.emplace_back(worker, t);
    worker(0);
    for (auto& th : threads) th.join();
}

/// P0-9: 8-Group block-diagonal output LoRA projection `attn_output_a` (logical shape [group_in, rank, groups]):
///   For group g = 0..G-1:
///     oa[t, g*rank .. (g+1)*rank - 1] = o[t, g*group_in .. (g+1)*group_in - 1] @ wo_a[g*rank .. (g+1)*rank - 1]^T
inline void group_lora_output_a_f32(const uint8_t* wo_a_raw, int32_t ggml_type,
                                    uint32_t groups, uint32_t group_in, uint32_t rank,
                                    const float* o_TxAll, size_t T, float* oa_TxAll, int n_threads = 0) {
    const size_t rb = own::cpu::traits::row_size(ggml_type, (int64_t) group_in);
    const size_t o_stride = (size_t) groups * group_in;
    const size_t oa_stride = (size_t) groups * rank;
    for (uint32_t g = 0; g < groups; ++g) {
        const uint8_t* wg = wo_a_raw + (size_t) g * (size_t) rank * rb;
        matmul_quant_f32(wg, ggml_type, rank, group_in,
                         o_TxAll + (size_t) g * group_in, T, o_stride,
                         oa_TxAll + (size_t) g * rank, oa_stride, n_threads);
    }
}

/// Multi-threaded expert batch execution for a single routed expert `e` over an arbitrary token index list `tok_list`.
/// Uses exact dequantized FP32 weights + P0-4 asymmetric SwiGLU clamp, accumulating weighted output into `ffn_out`.
inline void expert_eval_token_list_f32(const uint8_t* expert_blob, int32_t gu_type, int32_t d_type,
                                       uint32_t d_model, uint32_t d_ff, float swiglu_clamp,
                                       const float* h_TxD,
                                       const std::vector<std::pair<int32_t, float>>& tok_weights,
                                       float* ffn_out_TxD, int n_threads = 0) {
    if (tok_weights.empty()) return;
    const size_t nt_tok = tok_weights.size();
    const size_t gu_rb = own::cpu::traits::row_size(gu_type, (int64_t) d_model);
    const uint8_t* w_gate = expert_blob;
    const uint8_t* w_up = expert_blob + (size_t) d_ff * gu_rb;
    const uint8_t* w_down = w_up + (size_t) d_ff * gu_rb;

    // Gather input vectors for this expert's active tokens into contiguous X[nt_tok, d_model].
    std::vector<float> X(nt_tok * d_model);
    for (size_t i = 0; i < nt_tok; ++i) {
        std::memcpy(X.data() + i * d_model, h_TxD + (size_t) tok_weights[i].first * d_model, d_model * sizeof(float));
    }

    std::vector<float> gate(nt_tok * d_ff);
    std::vector<float> up(nt_tok * d_ff);
    matmul_quant_f32(w_gate, gu_type, d_ff, d_model, X.data(), nt_tok, d_model, gate.data(), d_ff, n_threads);
    matmul_quant_f32(w_up, gu_type, d_ff, d_model, X.data(), nt_tok, d_model, up.data(), d_ff, n_threads);

    // P0-4: asymmetric SwiGLU clamp (gate <= +10, up in [-10, +10])
    for (size_t i = 0; i < nt_tok * d_ff; ++i) {
        gate[i] = ds4_cpu::ds4_swiglu_asym(gate[i], up[i], swiglu_clamp);
    }

    std::vector<float> out(nt_tok * d_model);
    matmul_quant_f32(w_down, d_type, d_model, d_ff, gate.data(), nt_tok, d_ff, out.data(), d_model, n_threads);

    for (size_t i = 0; i < nt_tok; ++i) {
        const float w = tok_weights[i].second;
        float* dst = ffn_out_TxD + (size_t) tok_weights[i].first * d_model;
        const float* src = out.data() + i * d_model;
        for (uint32_t d = 0; d < d_model; ++d) dst[d] += w * src[d];
    }
}

}  // namespace archi_own::ds4_math
