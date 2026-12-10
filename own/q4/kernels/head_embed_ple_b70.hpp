// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/head_embed_ple_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/head_embed_ple_b70.hpp - ArcHitecture M5 Track B: the head / embedding / PLE glue kernels for the Arc Pro B70
// (Xe2).  Header only (SYCL 2020).  Every kernel computes each output element with the same expression, in the same
// order, as the engine's kernel, so the results are the same bits (the engine builds with -ffp-contract=off).  This
// header does NOT use `#pragma clang fp contract(off)`: in an Intel IGC SPIR-V device image one ContractionOff also
// disables FMA contraction in the `OpenCL.std pow` expansion of the other kernels in that image (see
// qsa_ops_b70.hpp).  Each kernel here that divides says `#pragma clang fp reciprocal(off)`, so a fast-math build of
// this header cannot turn x / y into x * (1 / y).
//
//   engine kernel (src/kernels/xe, src/prefill)            own kernel
//   sampler.cpp   sample_launch (greedy branch)            sample_greedy_b70
//   verify_kernels.cpp  logits_nonfinite_rows              logits_nonfinite_rows_b70
//   (both of the above in one pass over the logits)        sample_greedy_and_nonfinite_b70
//   iq_kernels.cpp  iq_embed_rows (+ dq_iq4_xs ...)        iq_embed_rows_b70
//   verify_kernels.cpp  broadcast_streams                  broadcast_streams_b70
//   prefill/kernels.cpp  gr_broadcast                      gr_broadcast_b70
//   native_ple_postops.cpp  native_ple_postops_batch_snap  ple_postops_batch_snap_b70 (+ ple_postops_batch_b70)
//   prefill/kernels.cpp  to_bf16, to_f16 (kPfPle's casts)   to_bf16_b70, to_f16_b70
//   gr.cpp  gr_write_multi (native_gr_post_multi, gr_write) gr_write_multi_b70
//   elementwise.cpp  copy_from_mapped                      copy_from_mapped_b70
//   verify_kernels.cpp  copy_indexed                       copy_indexed_b70
//
// What changes is the shape of the work:
//   sample_greedy     the argmax is a total order (larger value, then smaller index; NaN never a candidate), so any
//                     partition of the row gives the engine's token: 16-byte logits loads, a work-group of up to 1024
//                     (the engine's), sub-groups of 16, the work-group winner by the first work-item.  The fused kernel
//                     also writes the engine's 16 non-finite flags a row from the values it has already loaded.
//   nonfinite         the engine's grid (a row x 16 slices, work-group 256), 16-byte loads where the slices are aligned
//   embed / copies    16-byte loads and stores where the arguments are aligned, the element form otherwise
//   PLE               the engine's reductions are block-size dependent (a 32-lane sub-group xor tree, then the warp sums),
//                     so the three RMS norms and the gate keep the engine's launch shape term for term; the gated
//                     product is four-wide; the history snapshot is one work-item a (token, channel), so a token's
//                     9 x 8192 snapshot is written contiguously.
// Every launch takes the previous launch's event as a dependency, so the kernels are correct on an out-of-order queue too.
// None of the kernels reads a value measured on one card.
#pragma once

#include "ngram_ple_q4.hpp"   // B1: the Q4 PLE / n-gram geometry (own/q4/kernels/ngram_ple_q4.hpp)

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "../../kernels/b70_float_bits.hpp"

namespace own::head_embed_ple_b70 {

constexpr int kNonfiniteBlocks = 16;   // the engine's engine kNonfiniteBlocks (flags a row)
constexpr int kN = 2048;               // the model width
constexpr int kH = 4;                  // residual streams
constexpr int kD = kN * kH;            // 8192
constexpr int kHistory = 9;            // the PLE conv's history rows a channel
constexpr float kRmsEps = 1e-6f;       // NG_RMS_EPS

// the embedding's table types (ggml type ids)
constexpr int kTypeQ8_0 = 8;
constexpr int kTypeIQ4_NL = 20;
constexpr int kTypeIQ4_XS = 23;
constexpr int kTypeBF16 = 30;

using f32x4 = float __attribute__((ext_vector_type(4)));
using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
using u32x2 = uint32_t __attribute__((ext_vector_type(2)));

// The sampler's penalties and bias for the greedy pick (the engine's SamplerParams fields the greedy branch reads).
struct GreedyParams {
    int penalty_last_n = 0;            // 0: no penalties; else the tail window of `history` that is counted
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
    const float* logit_bias = nullptr; // device array [n_vocab], added before the penalties
    float bias_scale = 1.0f;           // runtime scalar multiplier (0.0f disables bias without realloc)
    const uint32_t* ctx_bias_mask = nullptr;   // Wave 3b-2: bitset [ceil(n_vocab/32)] of context-penalized ids
    float           ctx_bias_scale = 0.0f;     // 0.0f = off
    uint32_t        ctx_prev_ja_mask = 0u;     // bit r: row r follows a JA-ending token
};

namespace detail {

inline bool aligned(const void* p, size_t a) { return reinterpret_cast<uintptr_t>(p) % a == 0; }
inline size_t round_up(size_t n, size_t m) { return (n + m - 1) / m * m; }

// the largest of 1024, 512 and 256 work-items the device takes (the engine's xe::work_group_upto_1024)
inline int wg_upto_1024(const sycl::queue& q) {
    const size_t m = q.get_device().get_info<sycl::info::device::max_work_group_size>();
    return m >= 1024 ? 1024 : m >= 512 ? 512 : 256;
}

inline bool nonfinite_bits(float f) {   // on the bits: a fast-math build cannot fold it away
    return (sycl::bit_cast<uint32_t>(f) & 0x7f800000u) == 0x7f800000u;
}

inline float warp_sum(const sycl::sub_group& sg, float x) {   // the engine's 32-lane xor tree
    for (int offset = 16; offset; offset >>= 1) x += sycl::permute_group_by_xor(sg, x, offset);
    return x;
}

inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + sycl::exp(-x));
}
inline float silu_f(float x) {
    return x / (1.0f + sycl::exp(-x));
}
inline float scale_zero_bias(float x, float scale) { return sycl::fma(scale, x, 0.0f); }   // ggml SCALE's zero bias

// the engine's bf / bf_lo (no NaN handling in bf: prefill/kernels.cpp's) and hf
inline uint16_t bf(float f) {
    uint32_t u = sycl::bit_cast<uint32_t>(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
inline uint16_t bf_lo(float f, uint16_t hi) { return bf(f - sycl::bit_cast<float>((uint32_t) hi << 16)); }
inline uint16_t hf(float f) { return archi::kernels::f16_from_f32(f); }

// the engine's penalty arithmetic (sampler.cpp: history_count, apply_penalties)
inline int history_count(const int* h, int n, int v) {
    int c = 0;
    for (int i = 0; i < n; ++i) if (h[i] == v) ++c;
    return c;
}
inline float apply_penalties(float logit, int count, const GreedyParams& p) {
#pragma clang fp reciprocal(off)
    if (count <= 0) return logit;
    if (logit <= 0.0f) logit *= p.penalty_repeat;
    else               logit /= p.penalty_repeat;
    logit -= (float) count * p.penalty_freq + (count > 0 ? 1.0f : 0.0f) * p.penalty_present;
    return logit;
}

}  // namespace detail

// ------------------------------------------------------------------------------------------------ the greedy pick
namespace detail {

// One work-group a token.  NF: also the engine's non-finite flags (flags[t * 16 + b], b = slice of the row).
// vec: n_vocab % 4 == 0, the logits 16-byte aligned (and, with NF, per_block % 4 == 0): float4 loads.
template <int WG, bool NF>
inline sycl::event greedy_launch(sycl::queue& q, const float* logits, int n_tokens, int n_vocab, const int* history,
                                 int history_len, GreedyParams p, size_t words, int* out, uint32_t* flags, bool vec) {
    constexpr int NSG = WG / 16;
    const int per_block = (n_vocab + kNonfiniteBlocks - 1) / kNonfiniteBlocks;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<unsigned, 1> bits(sycl::range<1>(words), h);
        sycl::local_accessor<float, 1> sv(sycl::range<1>(NSG), h);
        sycl::local_accessor<int, 1> si(sycl::range<1>(NSG), h);
        h.parallel_for(sycl::nd_range<1>((size_t) n_tokens * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
#pragma clang fp reciprocal(off)
            const sycl::sub_group sg = it.get_sub_group();
            const int t = (int) it.get_group(0);
            const int tid = (int) it.get_local_id(0);
            const float* l = logits + (size_t) t * n_vocab;
            unsigned* b = &bits[0];

            // the penalty window: the TAIL of the row's history, its membership bitmap in local memory
            const int* hrow = nullptr;
            int hlen = 0;
            if (history) {
                hrow = history + (size_t) t * history_len;
                hlen = p.penalty_last_n < history_len ? p.penalty_last_n : history_len;
                if (hlen < 0) hlen = 0;
                hrow += history_len - hlen;
            }
            const int bits_words = (n_vocab + 31) / 32;
            const bool use_bits = hrow != nullptr && hlen > 0 && bits_words > 0;
            if (use_bits) {
                for (int i = tid; i < bits_words; i += WG) b[i] = 0u;
                sycl::group_barrier(it.get_group());
                for (int i = tid; i < hlen; i += WG) {
                    const int v = hrow[i];
                    if (v >= 0 && v < n_vocab)   // an id outside the vocabulary is never a candidate
                        sycl::atomic_ref<unsigned, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>(b[v >> 5]).fetch_or(1u << (v & 31));
                }
                sycl::group_barrier(it.get_group());
            }

            float bv = -std::numeric_limits<float>::infinity();
            int best = n_vocab;   // "no candidate": loses every comparison to a real one
            unsigned nf = 0;
            // the engine's score(v): the logit plus the bias, the penalties; a candidate wins only with a strictly larger
            // value (NaN never), each lane scanning its indices in increasing order
            const bool ctx_row = p.ctx_bias_mask != nullptr && p.ctx_bias_scale != 0.0f && t >= 0 && t < 32 &&
                                 ((p.ctx_prev_ja_mask >> t) & 1u) != 0u;
            auto take = [&](int v, float raw) {
                float x = (p.logit_bias && p.bias_scale != 0.0f) ? raw + p.logit_bias[v] * p.bias_scale : raw;
                if (ctx_row && ((p.ctx_bias_mask[v >> 5] >> (v & 31)) & 1u)) x += p.ctx_bias_scale;
                int cnt = 0;
                if (use_bits && (b[v >> 5] & (1u << (v & 31)))) cnt = history_count(hrow, hlen, v);
                const float s = apply_penalties(x, cnt, p);
                if (s > bv) { bv = s; best = v; }
            };
            if (vec) {
                const f32x4* l4 = reinterpret_cast<const f32x4*>(l);
                for (int v4 = tid; v4 < n_vocab / 4; v4 += WG) {
                    const f32x4 x = l4[v4];
                    if constexpr (NF) {
                        const unsigned bad = (unsigned) ((int) nonfinite_bits(x[0]) | (int) nonfinite_bits(x[1]) |
                                                         (int) nonfinite_bits(x[2]) | (int) nonfinite_bits(x[3]));
                        nf |= bad << ((4 * v4) / per_block);   // per_block % 4 == 0: the four share a slice
                    }
                    take(4 * v4 + 0, x[0]);
                    take(4 * v4 + 1, x[1]);
                    take(4 * v4 + 2, x[2]);
                    take(4 * v4 + 3, x[3]);
                }
            } else {
                for (int v = tid; v < n_vocab; v += WG) {
                    const float x = l[v];
                    if constexpr (NF) nf |= (unsigned) nonfinite_bits(x) << (v / per_block);
                    take(v, x);
                }
            }
            // the sub-group's winner, the work-group's by the first work-item (the order is total: any tree gives the
            // engine's token)
            for (int off = 8; off > 0; off >>= 1) {
                const float ov = sycl::permute_group_by_xor(sg, bv, off);
                const int oi = sycl::permute_group_by_xor(sg, best, off);
                if (ov > bv || (ov == bv && oi < best)) { bv = ov; best = oi; }
            }
            if (sg.get_local_linear_id() == 0) {
                sv[sg.get_group_linear_id()] = bv;
                si[sg.get_group_linear_id()] = best;
            }
            if constexpr (NF) {
                nf = sycl::reduce_over_group(it.get_group(), nf, sycl::bit_or<unsigned>());
                if (tid < kNonfiniteBlocks) flags[(size_t) t * kNonfiniteBlocks + tid] = (nf >> tid) & 1u;
            }
            sycl::group_barrier(it.get_group());
            if (tid == 0) {
                float wv = sv[0];
                int wi = si[0];
                for (int i = 1; i < NSG; ++i)
                    if (sv[i] > wv || (sv[i] == wv && si[i] < wi)) { wv = sv[i]; wi = si[i]; }
                // a row of -inf (or NaN) leaves wi == n_vocab, and the engine answers 0
                out[t] = (wi < n_vocab) ? wi : 0;
            }
        });
    });
}

template <bool NF>
inline sycl::event greedy_dispatch(sycl::queue& q, const float* logits, int n_tokens, int n_vocab, const int* history,
                                   int history_len, const GreedyParams& p, int* out, uint32_t* flags) {
    if (n_tokens <= 0 || n_vocab <= 0) return q.ext_oneapi_submit_barrier();
    if (p.penalty_last_n > 0 && (history == nullptr || history_len <= 0))
        throw std::invalid_argument("sample_greedy_b70: penalty_last_n " + std::to_string(p.penalty_last_n) +
                                    " needs a history (len " + std::to_string(history_len) + ")");
    const size_t words = (history != nullptr && history_len > 0 && p.penalty_last_n > 0) ? (size_t) ((n_vocab + 31) / 32) : 1;
    const int per_block = (n_vocab + kNonfiniteBlocks - 1) / kNonfiniteBlocks;
    const bool vec = n_vocab % 4 == 0 && aligned(logits, 16) && (!NF || per_block % 4 == 0);
    const int wg = wg_upto_1024(q);
    return wg == 1024 ? greedy_launch<1024, NF>(q, logits, n_tokens, n_vocab, history, history_len, p, words, out, flags, vec)
           : wg == 512 ? greedy_launch<512, NF>(q, logits, n_tokens, n_vocab, history, history_len, p, words, out, flags, vec)
                       : greedy_launch<256, NF>(q, logits, n_tokens, n_vocab, history, history_len, p, words, out, flags, vec);
}

}  // namespace detail

// out[t] = the greedy token of row t of logits (n_tokens x n_vocab): the largest of logit + bias after the penalties, the
// lowest index among equals, NaN and -inf never taken (a row with none: 0).  history: n_tokens x history_len ints (unused
// slots -1), only the last penalty_last_n counted; nullptr, 0 when no penalties apply.
inline sycl::event sample_greedy_b70(sycl::queue& q, const float* logits, int n_tokens, int n_vocab, const int* history,
                                     int history_len, const GreedyParams& p, int* out) {
    return detail::greedy_dispatch<false>(q, logits, n_tokens, n_vocab, history, history_len, p, out, nullptr);
}

// flags[row * 16 + b] = 1 when slice b of row `row` (n floats a row, slice b = [b * per_block, +per_block), per_block =
// ceil(n / 16)) holds a NaN or an infinity, else 0; every word is written.
inline sycl::event logits_nonfinite_rows_b70(sycl::queue& q, const float* logits, int n_rows, int n, uint32_t* flags) {
    if (n_rows <= 0 || n <= 0) return q.ext_oneapi_submit_barrier();
    constexpr int WG = 256;
    const int per_block = (n + kNonfiniteBlocks - 1) / kNonfiniteBlocks;
    const bool vec = n % 4 == 0 && per_block % 4 == 0 && detail::aligned(logits, 16);
    return q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) n_rows, (size_t) kNonfiniteBlocks * WG), sycl::range<2>(1, WG)),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            const int row = (int) it.get_group(0), b = (int) it.get_group(1);
            const int lid = (int) it.get_local_id(1);
            const float* l = logits + (size_t) row * (size_t) n;
            const int lo = b * per_block, hi = sycl::min(n, lo + per_block);
            bool bad = false;
            if (vec) {
                for (int v = lo + 4 * lid; v < hi; v += 4 * WG) {
                    const u32x4 x = *reinterpret_cast<const u32x4*>(l + v);
                    for (int k = 0; k < 4; ++k) bad |= (x[k] & 0x7f800000u) == 0x7f800000u;
                }
            } else {
                for (int v = lo + lid; v < hi; v += WG) bad |= detail::nonfinite_bits(l[v]);
            }
            bad = sycl::any_of_group(it.get_group(), bad);
            if (lid == 0) flags[row * kNonfiniteBlocks + b] = bad ? 1u : 0u;
        });
}

// both in one pass over the logits (n_vocab floats a row): out[t] as sample_greedy_b70, flags as logits_nonfinite_rows_b70
// with n = n_vocab.
inline sycl::event sample_greedy_and_nonfinite_b70(sycl::queue& q, const float* logits, int n_tokens, int n_vocab,
                                                   const int* history, int history_len, const GreedyParams& p, int* out,
                                                   uint32_t* flags) {
    return detail::greedy_dispatch<true>(q, logits, n_tokens, n_vocab, history, history_len, p, out, flags);
}

// ------------------------------------------------------------------------------------------------ embedding rows
namespace detail {

static const int8_t kIq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};   // kvalues_iq4nl

inline float f16_at(const uint8_t* p) { return archi::kernels::f32_from_f16((uint16_t) (p[0] | (p[1] << 8))); }

inline void st4(float* y, const float* v, bool vec) {
    if (vec) *reinterpret_cast<f32x4*>(y) = f32x4{v[0], v[1], v[2], v[3]};
    else for (int j = 0; j < 4; ++j) y[j] = v[j];
}

// One work-item's values of superblock b (256 values) of an embedding row: the engine's dq_*(row, b, ToGlobal{y}, tid).
template <int TY>
inline void embed_one(const uint8_t* row, int64_t b, int tid, float* y, bool vec) {
    if constexpr (TY == kTypeIQ4_XS) {   // dq_iq4_xs: block_iq4_xs {half d; uint16 scales_h; uint8 scales_l[4]; uint8 qs[128]}
        const uint8_t* x = row + (size_t) b * 136;
        const int il = tid % 4, ib = tid / 4;
        const uint32_t scales_h = (uint32_t) x[2] | ((uint32_t) x[3] << 8);
        const uint8_t* q4 = x + 8 + 16 * ib + 4 * il;
        const int ls = (int) (((x[4 + ib / 2] >> 4 * (ib % 2)) & 0xf) | (((scales_h >> 2 * ib) & 3) << 4));   // 6 bits
        const float d = f16_at(x) * (float) (ls - 32);   // the engine's (float) x->d * (ls - 32)
        float lo[4], hi[4];
        for (int j = 0; j < 4; ++j) {
            lo[j] = d * (float) kIq4nl[q4[j] & 0xf];
            hi[j] = d * (float) kIq4nl[q4[j] >> 4];
        }
        st4(y + 32 * ib + 4 * il, lo, vec);
        st4(y + 32 * ib + 4 * il + 16, hi, vec);
    } else if constexpr (TY == kTypeIQ4_NL) {   // dq_iq4_nl: block_iq4_nl {half d; uint8 qs[16]}, eight a superblock
        const int il = tid % 4, ib = tid / 4;
        const uint8_t* x = row + (size_t) (b * 8 + ib) * 18;
        const float d = f16_at(x);
        float lo[4], hi[4];
        for (int j = 0; j < 4; ++j) {
            const uint8_t q = x[2 + 4 * il + j];
            lo[j] = d * (float) kIq4nl[q & 0xf];
            hi[j] = d * (float) kIq4nl[q >> 4];
        }
        st4(y + 32 * ib + 4 * il, lo, vec);
        st4(y + 32 * ib + 4 * il + 16, hi, vec);
    } else if constexpr (TY == kTypeQ8_0) {   // dq_q8_0: block_q8_0 {half d; int8 qs[32]}, eight a superblock
        const int ib = tid % 8, il = tid / 8;
        const uint8_t* x = row + (size_t) (b * 8 + ib) * 34;
        const float d = f16_at(x);
        float v[8];
        for (int j = 0; j < 8; ++j) v[j] = (float) (int8_t) x[2 + 8 * il + j] * d;
        st4(y + 32 * ib + 8 * il, v, vec);
        st4(y + 32 * ib + 8 * il + 4, v + 4, vec);
    } else {   // dq_bf16: 8 values a work-item, widened exactly
        const uint16_t* x = reinterpret_cast<const uint16_t*>(row) + b * 256 + (int64_t) tid * 8;
        float v[8];
        for (int j = 0; j < 8; ++j) v[j] = sycl::bit_cast<float>((uint32_t) x[j] << 16);
        st4(y + tid * 8, v, vec);
        st4(y + tid * 8 + 4, v + 4, vec);
    }
}

template <int TY>
inline sycl::event embed_launch(sycl::queue& q, const uint8_t* tab, size_t row_bytes, const int32_t* tokens, int64_t n_tok,
                                int64_t n_embd, float* out, bool vec) {
    const int64_t nb = n_embd / 256;
    const uint64_t total = (uint64_t) n_tok * nb * 32;
    return q.parallel_for(sycl::nd_range<1>(round_up((size_t) total, 256), 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const uint64_t g = it.get_global_linear_id();
        if (g >= total) return;
        const int64_t tok = (int64_t) (g / ((uint64_t) nb * 32)), rem = (int64_t) (g % ((uint64_t) nb * 32));
        const int64_t b = rem / 32;
        const int tid = (int) (rem % 32);
        const uint8_t* row = tab + (size_t) tokens[tok] * row_bytes;
        embed_one<TY>(row, b, tid, out + (size_t) tok * n_embd + b * 256, vec);
    });
}

}  // namespace detail

// out[tok * n_embd + i] = value i of row tokens[tok] of the table (rows row_bytes apart), dequantized to FP32 as the engine's
// iq_embed_rows does.  Types: IQ4_XS (23), IQ4_NL (20), Q8_0 (8), BF16 (30); n_embd % 256 == 0.  Any other type the engine's
// iq_embed_rows takes (the other i-quants, the K-quants, Q4_0/Q4_1/Q5_0/Q5_1, the trellis types) throws: the engine's kernel
// stays for it.
inline sycl::event iq_embed_rows_b70(sycl::queue& q, int type, const void* table, size_t row_bytes, const int32_t* tokens,
                                     int64_t n_tok, int64_t n_embd, float* out) {
    if (n_tok <= 0) return q.ext_oneapi_submit_barrier();
    if (n_embd % 256 != 0) throw std::invalid_argument("iq_embed_rows_b70: n_embd must be a multiple of 256");
    const auto* tab = static_cast<const uint8_t*>(table);
    const bool vec = detail::aligned(out, 16);
    switch (type) {
        case kTypeIQ4_XS: return detail::embed_launch<kTypeIQ4_XS>(q, tab, row_bytes, tokens, n_tok, n_embd, out, vec);
        case kTypeIQ4_NL: return detail::embed_launch<kTypeIQ4_NL>(q, tab, row_bytes, tokens, n_tok, n_embd, out, vec);
        case kTypeQ8_0: return detail::embed_launch<kTypeQ8_0>(q, tab, row_bytes, tokens, n_tok, n_embd, out, vec);
        case kTypeBF16: return detail::embed_launch<kTypeBF16>(q, tab, row_bytes, tokens, n_tok, n_embd, out, vec);
        default: throw std::invalid_argument("iq_embed_rows_b70: type " + std::to_string(type) + " is not supported here");
    }
}

// R[t * n_embd * hc + i] = x[t * n_embd + i % n_embd] for i < n_embd * hc (the hc residual streams all start as the embedding).
inline sycl::event broadcast_streams_b70(sycl::queue& q, const float* x, float* R, int64_t n_embd, int hc, int64_t n_tok) {
    if (n_tok <= 0 || n_embd <= 0 || hc <= 0) return q.ext_oneapi_submit_barrier();
    const int64_t hc_dim = n_embd * hc;
    const bool vec = n_embd % 4 == 0 && detail::aligned(x, 16) && detail::aligned(R, 16);
    const uint64_t total = vec ? (uint64_t) n_tok * (hc_dim / 4) : (uint64_t) n_tok * hc_dim;
    return q.parallel_for(sycl::nd_range<1>(detail::round_up((size_t) total, 256), 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const uint64_t g = it.get_global_linear_id();
        if (g >= total) return;
        if (vec) {
            const int64_t per_t = hc_dim / 4;
            const int64_t t = (int64_t) g / per_t, i = ((int64_t) g % per_t) * 4;
            *reinterpret_cast<f32x4*>(R + t * hc_dim + i) = *reinterpret_cast<const f32x4*>(x + t * n_embd + i % n_embd);
        } else {
            const int64_t t = (int64_t) g / hc_dim, i = (int64_t) g % hc_dim;
            R[t * hc_dim + i] = x[t * n_embd + i % n_embd];
        }
    });
}

// the prefill's gr_broadcast: T rows of the model width (2048) into T x 4 streams of it
inline sycl::event gr_broadcast_b70(sycl::queue& q, const float* e, float* R, int64_t T) {
    return broadcast_streams_b70(q, e, R, kN, kH, T);
}

// ------------------------------------------------------------------------------------------------ the PLE block
namespace detail {

// weighted_rms_norm with the gamma row repeating every H rows (one token's H groups): the engine's rms_rep_launch.  `input`
// and `output` may be the same array (each row is read whole before its first write).
template <int BlockSize>
inline sycl::event rms_rep_launch(sycl::queue& q, sycl::event dep, const float* input, const float* gamma, float* output, int rows) {
    (void) dep;   // the queue is in-order (and a graph node cannot depend on an outside event)
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sums(sycl::range<1>(32), h);
        h.parallel_for(sycl::nd_range<1>((size_t) rows * BlockSize, BlockSize), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int tid = (int) it.get_local_id(0);
            const size_t row_offset = it.get_group(0) * (size_t) kN;
            const float* in = input + row_offset;
            float* o = output + row_offset;
            const float* ga = gamma + (it.get_group(0) % kH) * (size_t) kN;
            float partial = 0.0f;
            for (int col = tid; col < kN; col += BlockSize) {
                const float value = in[col];
                partial += value * value;
            }
            partial = warp_sum(sg, partial);
            const int lane = tid % 32;
            if (lane == 0) sums[tid / 32] = partial;
            sycl::group_barrier(it.get_group());
            partial = 0.0f;
            if (lane < BlockSize / 32) partial = sums[lane];
            partial = warp_sum(sg, partial);
            const float mean = partial / kN;
            const float scale = sycl::rsqrt(mean + kRmsEps);
            for (int col = tid; col < kN; col += BlockSize) o[col] = scale * in[col] * ga[col];
        });
    });
}
inline sycl::event rms_rep(sycl::queue& q, sycl::event dep, const float* input, const float* gamma, float* output, int rows) {
    const int wg = wg_upto_1024(q);
    if (wg == 1024) return rms_rep_launch<1024>(q, dep, input, gamma, output, rows);
    if (wg == 512) return rms_rep_launch<512>(q, dep, input, gamma, output, rows);
    return rms_rep_launch<256>(q, dep, input, gamma, output, rows);
}

// g[row] = sigmoid(sign(s) * sqrt(max(|s|, 1e-6))) with s = scale * sum_d key[row][d] * query[row][d] (512 work-items a row, eight
// partial lanes each, the products materialized: never a dot fma)
inline sycl::event ple_gate(sycl::queue& q, sycl::event dep, const float* key, const float* query, float* g, int rows, float scale) {
    (void) dep;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> partials(sycl::range<1>(32), h);
        h.parallel_for(sycl::nd_range<1>((size_t) rows * 512, 512), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int tid = (int) it.get_local_id(0);
            const size_t row = it.get_group(0);
            float sums[8] = {};
            for (int j = 0; j < 8; ++j) {
                const int d = tid + j * 512;
                const float p = d < kN ? key[row * kN + d] * query[row * kN + d] : 0.0f;
                sums[j] += p;
            }
            float sum = 0;
            for (int j = 0; j < 8; ++j) sum += sums[j];
            sum = warp_sum(sg, sum);
            const int lane = tid % 32;
            if (!lane) partials[tid / 32] = sum;
            sycl::group_barrier(it.get_group());
            sum = lane < 16 ? partials[lane] : 0.0f;
            sum = warp_sum(sg, sum);
            if (tid == 0) {
                const float s = sycl::fma(scale, sum, 0.0f);   // ggml SCALE's zero bias
                const float mag = sycl::sqrt(sycl::fmax(sycl::fabs(s), 1e-6f));
                const float sign = float((s > 0.0f) - (s < 0.0f));
                g[row] = 1.0f / (1.0f + sycl::exp(-(sign * mag)));
            }
        });
    });
}

}  // namespace detail

// The prompt path's PLE block after the key and value projections, for T tokens at once, with the history snapshot after each
// token when `snap` is not null.  Element for element the engine's native_ple_postops_batch_snap:
//   key     T x 8192  the projected keys; normalized in place (weights norm_key)
//   hidden  T x 8192  becomes the result: hidden + (gated + silu(conv))
//   value   T x 2048
//   history 9 rows a channel (history[c * 9 + r], c < 8192): advanced past the T tokens
//   norm_key, norm_query, norm_conv  8192 floats (a gamma row of 2048 a stream); conv1d_f16  4 FP16 taps a channel (k + 4 c)
//   query_norm (T x 8192: the normalized hidden, then the normalized gated values), gated (T x 8192), gate_out (T x 4)  scratch
//   snap    T x 9 x 8192, snap[t * 9 * 8192 + c * 9 + r] = the history after token t's advance
// The kernels run in order (each takes the previous one's event); the returned event is the last.
inline sycl::event ple_postops_batch_snap_b70(sycl::queue& q, float* key, float* hidden, const float* value, float* history,
                                              const float* norm_key, const float* norm_query, const float* norm_conv,
                                              const uint16_t* conv1d_f16, float* query_norm, float* gated, float* gate_out,
                                              int T, float* snap) {
    if (T <= 0 || !key || !hidden || !value || !history || !norm_key || !norm_query || !norm_conv || !conv1d_f16 ||
        !query_norm || !gated || !gate_out)
        throw std::invalid_argument("ple_postops_batch_snap_b70: null input or empty batch");
    const int rows = T * kH;
    const size_t total = (size_t) T * kD;
    sycl::event ev;   // an empty (complete) event: the first kernel waits for nothing
    ev = detail::rms_rep(q, ev, key, norm_key, key, rows);
    ev = detail::rms_rep(q, ev, hidden, norm_query, query_norm, rows);
    ev = detail::ple_gate(q, ev, key, query_norm, gate_out, rows, 1.0f / std::sqrt(float(kN)));

    // gated[t * D + d] = value[t * N + d % N] * gate[t * H + d / N]   (the four of a float4 share the gate and the value row)
    {
        const bool vec = detail::aligned(gated, 16) && detail::aligned(value, 16);
        const size_t items = vec ? total / 4 : total;
        ev = q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(detail::round_up(items, 256), 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const size_t g = it.get_global_linear_id();
                if (g >= items) return;
                if (vec) {
                    const size_t i = g * 4, t = i / kD, d = i % kD;
                    const float gt = gate_out[t * kH + d / kN];
                    const f32x4 v = *reinterpret_cast<const f32x4*>(value + t * kN + d % kN);
                    *reinterpret_cast<f32x4*>(gated + i) = f32x4{v[0] * gt, v[1] * gt, v[2] * gt, v[3] * gt};
                } else {
                    const size_t t = g / kD, d = g % kD;
                    gated[g] = value[t * kN + d % kN] * gate_out[t * kH + d / kN];
                }
            });
        });
    }
    ev = detail::rms_rep(q, ev, gated, norm_conv, query_norm, rows);

    // the dilated conv (taps 9, 6, 3 tokens back and this one; a tap before the chunk reads the history), the silu and the
    // residual: hidden = hidden + (gated + silu(sum)), sum = ((x0 w0 + x1 w1) + x2 w2) + x3 w3 with the products rounded
    ev = q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(detail::round_up(total, 256), 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t i = it.get_global_linear_id();
            if (i >= total) return;
            const int t = int(i / kD), c = int(i % kD);
            float sum = 0;
            for (int k = 0; k < 4; ++k) {
                const int p = t - 9 + 3 * k;
                const float x = p >= 0 ? query_norm[size_t(p) * kD + c] : history[size_t(c) * kHistory + (9 + p)];
                const float term = x * archi::kernels::f32_from_f16(conv1d_f16[c * 4 + k]);
                sum = k == 0 ? term : sum + term;
            }
            hidden[i] = hidden[i] + (gated[i] + detail::silu_f(sum));
        });
    });

    // the history after each token (pure copies: what T advances leave): one work-item a (token, channel), its 9 rows contiguous
    if (snap != nullptr)
        ev = q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(detail::round_up(total, 256), 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const size_t i = it.get_global_linear_id();
                if (i >= total) return;
                const int t = int(i / kD), c = int(i % kD);
                float* o = snap + size_t(t) * kHistory * kD + size_t(c) * kHistory;
                for (int r = 0; r < kHistory; ++r) {
                    const int p = r + t + 1 - kHistory;   // after t + 1 advances row r holds token p, or an older row
                    o[r] = p >= 0 ? query_norm[size_t(p) * kD + c] : history[size_t(c) * kHistory + (r + t + 1)];
                }
            });
        });

    // the history after the chunk: the last nine normalized rows (older ones from the history when T < 9)
    ev = q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(detail::round_up((size_t) kD, 256), 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int c = (int) it.get_global_linear_id();
            if (c >= kD) return;
            float hv[kHistory];
            for (int r = 0; r < kHistory; ++r) {
                const int p = T - kHistory + r;
                hv[r] = p >= 0 ? query_norm[size_t(p) * kD + c] : history[size_t(c) * kHistory + (T + r)];
            }
            for (int r = 0; r < kHistory; ++r) history[size_t(c) * kHistory + r] = hv[r];
        });
    });
    return ev;
}

// native_ple_postops_batch: the same without the snapshots
inline sycl::event ple_postops_batch_b70(sycl::queue& q, float* key, float* hidden, const float* value, float* history,
                                         const float* norm_key, const float* norm_query, const float* norm_conv,
                                         const uint16_t* conv1d_f16, float* query_norm, float* gated, float* gate_out, int T) {
    return ple_postops_batch_snap_b70(q, key, hidden, value, history, norm_key, norm_query, norm_conv, conv1d_f16, query_norm,
                                      gated, gate_out, T, nullptr);
}

// the prefill PLE's casts (kPfPle: the embedding rows to the projections' BF16 / FP16 operands), the engine's to_bf16 / to_f16:
// y[i] = bf(x[i]) and, with ylo, ylo[i] = bf_lo(x[i], y[i]);  y[i] = hf(x[i])
inline sycl::event to_bf16_b70(sycl::queue& q, const float* x, uint16_t* y, int64_t n, uint16_t* ylo = nullptr) {
    if (n <= 0) return q.ext_oneapi_submit_barrier();
    const bool vec = detail::aligned(x, 16) && detail::aligned(y, 8) && (ylo == nullptr || detail::aligned(ylo, 8));
    const uint64_t items = vec ? (uint64_t) (n / 4) + (uint64_t) (n % 4) : (uint64_t) n;
    return q.parallel_for(sycl::nd_range<1>(detail::round_up((size_t) items, 256), 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const uint64_t g = it.get_global_linear_id();
        if (g >= items) return;
        const int64_t n4 = vec ? n / 4 : 0;
        if (vec && (int64_t) g < n4) {
            const f32x4 v = *reinterpret_cast<const f32x4*>(x + g * 4);
            uint16_t h[4], lo[4];
            for (int k = 0; k < 4; ++k) { h[k] = detail::bf(v[k]); lo[k] = detail::bf_lo(v[k], h[k]); }
            *reinterpret_cast<u32x2*>(y + g * 4) = u32x2{(uint32_t) h[0] | (uint32_t) h[1] << 16, (uint32_t) h[2] | (uint32_t) h[3] << 16};
            if (ylo) *reinterpret_cast<u32x2*>(ylo + g * 4) = u32x2{(uint32_t) lo[0] | (uint32_t) lo[1] << 16, (uint32_t) lo[2] | (uint32_t) lo[3] << 16};
        } else {
            const int64_t i = vec ? n4 * 4 + ((int64_t) g - n4) : (int64_t) g;
            const uint16_t h = detail::bf(x[i]);
            y[i] = h;
            if (ylo) ylo[i] = detail::bf_lo(x[i], h);
        }
    });
}
inline sycl::event to_f16_b70(sycl::queue& q, const float* x, uint16_t* y, int64_t n) {
    if (n <= 0) return q.ext_oneapi_submit_barrier();
    const bool vec = detail::aligned(x, 16) && detail::aligned(y, 8);
    const uint64_t items = vec ? (uint64_t) (n / 4) + (uint64_t) (n % 4) : (uint64_t) n;
    return q.parallel_for(sycl::nd_range<1>(detail::round_up((size_t) items, 256), 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const uint64_t g = it.get_global_linear_id();
        if (g >= items) return;
        const int64_t n4 = vec ? n / 4 : 0;
        if (vec && (int64_t) g < n4) {
            const f32x4 v = *reinterpret_cast<const f32x4*>(x + g * 4);
            uint16_t h[4];
            for (int k = 0; k < 4; ++k) h[k] = detail::hf(v[k]);
            *reinterpret_cast<u32x2*>(y + g * 4) = u32x2{(uint32_t) h[0] | (uint32_t) h[1] << 16, (uint32_t) h[2] | (uint32_t) h[3] << 16};
        } else {
            const int64_t i = vec ? n4 * 4 + ((int64_t) g - n4) : (int64_t) g;
            y[i] = detail::hf(x[i]);
        }
    });
}

// ------------------------------------------------------------------------------------------------ the gated residual write
// R_out[t * hc * n_embd + i] = R[...] + block_out[t * n_embd + d] * w[t][c]  (c = i / n_embd, d = i % n_embd), n_tok tokens,
// inject T x hc.  R_out may be R.
//   native_mmvf (the engine's native_gr_post_multi, and gr_write on a native_mmvf build):
//       w = scale_zero_bias(sigmoid(scale_zero_bias(inject, 1 / hc)), 2)  and the sum a fma(block_out, w, R)
//   else (the engine's gr_write, per token):  w = 2 * sigmoid(inject / hc)  and the product and the sum rounded apart
inline sycl::event gr_write_multi_b70(sycl::queue& q, const float* R, const float* block_out, const float* inject,
                                      int n_embd, int hc, float* R_out, int n_tok, bool native_mmvf = true) {
    if (n_tok <= 0 || n_embd <= 0 || hc <= 0) return q.ext_oneapi_submit_barrier();
    const size_t hc_dim = (size_t) n_embd * hc;
    const float scale = 1.0f / float(hc);
    const bool vec = n_embd % 4 == 0 && detail::aligned(R, 16) && detail::aligned(block_out, 16) && detail::aligned(R_out, 16);
    const size_t items = vec ? (size_t) n_tok * (hc_dim / 4) : (size_t) n_tok * hc_dim;
    return q.parallel_for(sycl::nd_range<1>(detail::round_up(items, 256), 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const size_t g = it.get_global_linear_id();
        if (g >= items) return;
        const size_t per_t = vec ? hc_dim / 4 : hc_dim;
        const size_t t = g / per_t, i = (g % per_t) * (vec ? 4 : 1);
        const int c = int(i / n_embd), d = int(i % n_embd);
        float w;
        if (native_mmvf) w = detail::scale_zero_bias(detail::sigmoid_f(detail::scale_zero_bias(inject[t * hc + c], scale)), 2.0f);
        else w = 2.0f * detail::sigmoid_f(inject[t * hc + c] / (float) hc);
        if (vec) {
            const f32x4 r = *reinterpret_cast<const f32x4*>(R + t * hc_dim + i);
            const f32x4 b = *reinterpret_cast<const f32x4*>(block_out + t * n_embd + d);
            f32x4 o;
            for (int k = 0; k < 4; ++k) o[k] = native_mmvf ? sycl::fma(b[k], w, r[k]) : r[k] + b[k] * w;
            *reinterpret_cast<f32x4*>(R_out + t * hc_dim + i) = o;
        } else {
            const float b = block_out[t * n_embd + d];
            R_out[t * hc_dim + i] = native_mmvf ? sycl::fma(b, w, R[t * hc_dim + i]) : R[t * hc_dim + i] + b * w;
        }
    });
}

// ------------------------------------------------------------------------------------------------ copies
// dst[0, n) = src[0, n); src is host-mapped (volatile reads, the values cross PCIe when the kernel runs).  The engine's grid
// (at most 64 work-groups of 256, strided) with 16-byte accesses; where n % 4 != 0 or a pointer is not 16-byte aligned (the
// engine throws) the element form.
inline sycl::event copy_from_mapped_b70(sycl::queue& q, float* dst, const float* src, int64_t n) {
    if (n <= 0) return q.ext_oneapi_submit_barrier();
    constexpr int WG = 256;
    if (n % 4 != 0 || !detail::aligned(dst, 16) || !detail::aligned(src, 16)) {
        const size_t groups = (size_t) std::min<int64_t>((n + WG - 1) / WG, 64);
        return q.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int64_t step = (int64_t) it.get_global_range(0);
            for (int64_t i = (int64_t) it.get_global_id(0); i < n; i += step) dst[i] = reinterpret_cast<const volatile float*>(src)[i];
        });
    }
    const int64_t n4 = n / 4;
    const size_t groups = (size_t) std::min<int64_t>((n4 + WG - 1) / WG, 64);
    return q.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const int64_t step = (int64_t) it.get_global_range(0);
        for (int64_t i = (int64_t) it.get_global_id(0); i < n4; i += step)
            reinterpret_cast<f32x4*>(dst)[i] = reinterpret_cast<const volatile f32x4*>(src)[i];
    });
}

// if (*index >= 0) dst[i] = src[*index * stride + i] for i < n; *index is read on the device when the kernel runs (graph
// capturable).  16-byte accesses when stride % 4 == 0 and dst, src are 16-byte aligned (the n % 4 last values one by one).
inline sycl::event copy_indexed_b70(sycl::queue& q, float* dst, const float* src, int64_t stride, const int32_t* index, int64_t n) {
    if (n <= 0) return q.ext_oneapi_submit_barrier();
    const bool vec = stride % 4 == 0 && detail::aligned(dst, 16) && detail::aligned(src, 16);
    const int64_t n4 = vec ? n / 4 : 0;
    const uint64_t items = (uint64_t) n4 + (uint64_t) (n - n4 * 4);
    return q.parallel_for(sycl::nd_range<1>(detail::round_up((size_t) items, 256), 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const uint64_t g = it.get_global_linear_id();
        if (g >= items) return;
        const int idx = *index;
        if (idx < 0) return;
        const float* s = src + (size_t) idx * stride;
        if ((int64_t) g < n4) {
            reinterpret_cast<f32x4*>(dst)[g] = reinterpret_cast<const f32x4*>(s)[g];
        } else {
            const int64_t i = (int64_t) g - n4 + n4 * 4;
            dst[i] = s[i];
        }
    });
}

}  // namespace own::head_embed_ple_b70
