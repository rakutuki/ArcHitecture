// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/decode_gdn_b70.hpp - ArcHitecture M5-2: the decode / verify-window GDN kernels for the Arc Pro B70 (Xe2).
// Header only (SYCL 2020).  Every kernel computes each output element with the same expression, in the same order, as
// the engine's kernel in src/kernels/xe/verify_kernels.cpp (gdn_ab_multi, gdn_step_split + gdn_out_norm_split,
// gdn_state_commit, gdn_conv_l2_multi, gdn_conv_commit_layers), so the results are the same bits (the engine builds those
// kernels with -ffp-contract=off; the kernels here say `#pragma clang fp contract(off)` themselves, and write every fused
// multiply-add out).  What changes is the shape of the launch:
//   gdn_ab_multi      2 * h_v work-groups of 32 (a row each) instead of (2 * h_v + 7) / 8 groups of 256: 96 groups
//                     instead of 12 for h_v = 48.  The 32 lanes' partial sums meet in the engine's butterfly order
//                     (the XOR-16 step through a 32-float local array, then XOR 8, 4, 2, 1 inside a sub-group).
//   gdn_step          sub-group 16, a work-group = 4 row groups x 16 columns: h_v * 8 work-groups (2x the engine's),
//                     32 state floats a work-item.  q and k of a token are read straight from memory (all 16 lanes of
//                     a sub-group read one address: one cache line, no copy through local memory), and two local
//                     arrays (kv, o) make it 2 barriers a token instead of 5.
//   gdn_state_commit  the same shape, 1 barrier a token (the kv sums alternate between two local arrays).
//   gdn_out_norm      sub-group 16 holds the 32 columns of the engine's sub-group as two values a lane (c and c + 16):
//                     the engine's XOR-16 step is the sum of a lane's two values, the rest stays inside the sub-group.
//   gdn_conv_l2       the same two-values-a-lane layout; one barrier, as the engine's.
// None of the kernels reads a value measured on one card: sizes follow from the arguments and the head width.
// Callers validate the arguments as the engine's wrappers do (C % 128 == 0, h_v % h_k == 0, 1 <= T <= kMaxT, ...).
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace own::decode_gdn_b70 {

constexpr int kS = 128;                 // a GDN head's width (state size)
constexpr int kSg = 16;                 // the sub-group size of every kernel here
constexpr int kMaxT = 8;                // the verify window's most tokens (strata::kernels::kVerifyMaxT)
constexpr int kGsCols = 16;             // state columns of a step work-group (one per lane)
constexpr int kRg = 4;                  // row groups of a step work-group (one sub-group each)
constexpr int kRpg = kS / kRg;          // state rows a work-item holds: 32
constexpr int kStepWg = kGsCols * kRg;  // 64
constexpr int kPairWg = 64;             // norm and conv work-groups: 4 sub-groups x (16 lanes x 2 values) = 128 columns

namespace detail {

inline float sg_sum16(const sycl::sub_group& sg, float v) {
    for (int o = 8; o > 0; o >>= 1) v += sycl::permute_group_by_xor(sg, v, o);
    return v;
}

constexpr float kHalfMax = 65504.0f;
inline float q8_1_finite(const float v) { return sycl::fabs(v) > kHalfMax ? sycl::copysign(kHalfMax, v) : v; }
inline int8_t q8_1_quant(const float xi, const float d, const float amax) {
    if (amax == 0.0f) return 0;
    const float q = sycl::round(xi / d);
    return (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}

// Sum of two squares rounded separately before adding (matches legacy SIMD32 XOR-16 where each lane squared its own value).
inline float pair_sq_sum(float a, float b) {
#pragma clang fp contract(off)
    const float aa = a * a, bb = b * b;
    return aa + bb;
}

inline float sg_sum32(const sycl::sub_group& sg, float v) {
    for (int o = 16; o > 0; o >>= 1) v += sycl::permute_group_by_xor(sg, v, o);
    return v;
}
inline void q8_1_store32(const sycl::sub_group& sg, const float xi, uint8_t* block, const int lane) {
#pragma clang fp contract(off)
    float amax = sycl::fabs(xi), sum = xi;
    for (int o = 16; o > 0; o >>= 1) {
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, o));
        sum += sycl::permute_group_by_xor(sg, sum, o);
    }
    const float d = q8_1_finite(amax / 127.0f);
    block[4 + lane] = (uint8_t) q8_1_quant(xi, d, amax);
    if (lane == 0) *reinterpret_cast<sycl::half2*>(block) = sycl::half2(sycl::half(d), sycl::half(q8_1_finite(sum)));
}

// The q8_1 block (36 bytes: half2 {d, sum}, 32 int8) of 32 values held as a lane's a (value `lane`) and b (value
// `lane + 16`) by a 16-lane sub-group: the engine's XOR-16-first butterfly is the first step's a-with-b.
inline void q8_1_store_pair(const sycl::sub_group& sg, const float a, const float b, uint8_t* block, const int lane) {
#pragma clang fp contract(off)
    float amax = sycl::fmax(sycl::fabs(a), sycl::fabs(b)), sum = a + b;
    for (int o = 8; o > 0; o >>= 1) {
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, o));
        sum += sycl::permute_group_by_xor(sg, sum, o);
    }
    const float d = q8_1_finite(amax / 127.0f);
    block[4 + lane] = (uint8_t) q8_1_quant(a, d, amax);
    block[4 + lane + 16] = (uint8_t) q8_1_quant(b, d, amax);
    if (lane == 0) *reinterpret_cast<sycl::half2*>(block) = sycl::half2(sycl::half(d), sycl::half(q8_1_finite(sum)));
}

// gdn_ab_multi for at most MAX_T tokens; EXACT: exactly MAX_T (the token loop fixed at compile time).
template <int MAX_T, bool EXACT>
sycl::event gdn_ab_launch(sycl::queue& q, const float* x, const uint16_t* w_alpha, const uint16_t* w_beta,
                          const float* dt, const float* ssm_a, float* gate, float* beta, int n, int h_v, int T_arg) {
    return q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>((size_t) MAX_T * 32), hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) 2 * h_v * 32, 32), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
#pragma clang fp contract(off)
            const int T = EXACT ? MAX_T : T_arg;
            const int row = (int) it.get_group(0);   // one work-group a row: alpha rows first, then beta rows
            const int tid = (int) it.get_local_id(0);   // 0..31: the engine's lane of the row's sub-group
            const bool is_beta = row >= h_v;
            const int r = is_beta ? row - h_v : row;
            const uint32_t* w = reinterpret_cast<const uint32_t*>((is_beta ? w_beta : w_alpha) + (size_t) r * n);
            auto lo = [](uint32_t u) { return sycl::bit_cast<float>(u << 16); };
            auto hi = [](uint32_t u) { return sycl::bit_cast<float>(u & 0xffff0000u); };
            float acc[MAX_T];
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
            for (int j = tid; j < n / 8; j += 32) {
                const uint32_t* wj = w + (size_t) j * 4;
                const uint32_t u0 = wj[0], u1 = wj[1], u2 = wj[2], u3 = wj[3];
                const float w0 = lo(u0), w1 = hi(u0), w2 = lo(u1), w3 = hi(u1);
                const float w4 = lo(u2), w5 = hi(u2), w6 = lo(u3), w7 = hi(u3);
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (!EXACT && t >= T) break;
                    const float* xa = x + (size_t) t * n + j * 8;
                    float a = acc[t];
                    a = sycl::fma(w0, xa[0], a); a = sycl::fma(w1, xa[1], a);
                    a = sycl::fma(w2, xa[2], a); a = sycl::fma(w3, xa[3], a);
                    a = sycl::fma(w4, xa[4], a); a = sycl::fma(w5, xa[5], a);
                    a = sycl::fma(w6, xa[6], a); a = sycl::fma(w7, xa[7], a);
                    acc[t] = a;
                }
            }
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (!EXACT && t >= T) break;
                smem[t * 32 + tid] = acc[t];
            }
            sycl::group_barrier(it.get_group());
            if (tid >= 16) return;   // the first sub-group finishes the sums
            const sycl::sub_group sg = it.get_sub_group();
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (!EXACT && t >= T) break;
                // the engine's XOR-16 step: lane l holds acc[l] + acc[l + 16]; then XOR 8, 4, 2, 1
                const float a = sg_sum16(sg, smem[t * 32 + tid] + smem[t * 32 + tid + 16]);
                if (tid != 0) continue;
                if (is_beta) {
                    beta[(size_t) t * h_v + r] = 1.0f / (1.0f + sycl::exp(-a));
                } else {
                    const float v = a + dt[r];
                    const float sp = v > 20.0f ? v : sycl::log1p(sycl::exp(v));
                    gate[(size_t) t * h_v + r] = sp * ssm_a[r];
                }
            }
        });
    });
}

// One channel of the conv: the window [h0, h1, h2, x_0 .. x_t] of token t, its last four entries, then SiLU.
// v1, v2, x are returned for the commit's history write.
inline float conv_channel(const float* history, const float* qkv, const float* conv_w, int C, int t, int c, float& v1,
                          float& v2, float& x) {
    float win[3];
    for (int j = 0; j < 3; ++j) {
        const int src = t + j;   // index into [hist(3) | x...]
        win[j] = src < 3 ? history[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
    }
    const float v0 = win[0];
    v1 = win[1];
    v2 = win[2];
    x = qkv[(size_t) t * C + c];
    const float sum = v0 * conv_w[c * 4] + v1 * conv_w[c * 4 + 1] + v2 * conv_w[c * 4 + 2] + x * conv_w[c * 4 + 3];
    return sum / (1.0f + sycl::exp(-sum));
}

}  // namespace detail

// gate / beta of the verify window's tokens: x [n_tok][n_embd] against the alpha and beta bf16 rows [h_v][n_embd].
inline sycl::event gdn_ab_multi_b70(sycl::queue& q, const float* x, const uint16_t* w_alpha, const uint16_t* w_beta,
                                    const float* dt, const float* ssm_a, float* gate, float* beta, int n_embd, int h_v,
                                    int n_tok) {
    switch (n_tok) {
        case 1: return detail::gdn_ab_launch<1, true>(q, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
        case 2: return detail::gdn_ab_launch<2, true>(q, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
        case 3: return detail::gdn_ab_launch<3, true>(q, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
        case 4: return detail::gdn_ab_launch<4, true>(q, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
        case 5: return detail::gdn_ab_launch<5, true>(q, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
        case 6: return detail::gdn_ab_launch<6, true>(q, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
        default: return detail::gdn_ab_launch<kMaxT, false>(q, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
    }
}

// The recurrence: state [S rows][h_v][S cols] per layer; the unnormalized output (sum of the 4 row groups' o, times
// rsqrt(S)) goes to y [T][h_v * S] for t >= t_out_begin (gdn_out_norm_b70 closes it).  hbuf row t: q | k | v at
// ht[0..qk) | ht[qk..2qk) | ht[2qk..), qk = S * h_k.
inline sycl::event gdn_step_b70(sycl::queue& q, float* state, const float* hbuf, int C, const float* gate, const float* beta,
                                float* y, int h_k, int h_v, int T, const int32_t* n_keep, int t_out_begin) {
    return q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> red_kv(sycl::range<1>((size_t) kRg * kGsCols), hd),
            red_o(sycl::range<1>((size_t) kRg * kGsCols), hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) h_v * (kS / kGsCols) * kStepWg, (size_t) kStepWg),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int grp = (int) it.get_group(0), head = grp / (kS / kGsCols), c0 = (grp % (kS / kGsCols)) * kGsCols;
            const int tid = (int) it.get_local_id(0), lc = tid % kGsCols, rg = tid / kGsCols, col = c0 + lc;   // rg = the sub-group
            const int qh = head % h_k;
            const int qk = kS * h_k;
            const int value_dim = kS * h_v;
            const int n = n_keep ? *n_keep : T;
            float s[kRpg];
            float* base = state + ((size_t) (rg * kRpg) * h_v + head) * kS + col;
            const size_t row_stride = (size_t) h_v * kS;
#pragma unroll
            for (int r = 0; r < kRpg; ++r) s[r] = base[r * row_stride];
            for (int t = 0; t < n; ++t) {
                const float* ht = hbuf + (size_t) t * C;
                const float* kp = ht + qk + qh * kS + rg * kRpg;   // the same address in all 16 lanes
                const float* qp = ht + qh * kS + rg * kRpg;
                const float g = sycl::exp(gate[(size_t) t * h_v + head]);
                float kv = 0.0f;
#pragma unroll
                for (int r = 0; r < kRpg; ++r) kv = sycl::fma(s[r], kp[r], kv);
                red_kv[rg * kGsCols + lc] = kv;
                sycl::group_barrier(it.get_group());
                const float kv_col = red_kv[lc] + red_kv[kGsCols + lc] + red_kv[2 * kGsCols + lc] + red_kv[3 * kGsCols + lc];
                const float delta = (ht[2 * qk + head * kS + col] - g * kv_col) * beta[(size_t) t * h_v + head];
                float o = 0.0f;
#pragma unroll
                for (int r = 0; r < kRpg; ++r) {
                    s[r] = sycl::fma(g, s[r], kp[r] * delta);
                    o = sycl::fma(s[r], qp[r], o);
                }
                red_o[rg * kGsCols + lc] = o;
                sycl::group_barrier(it.get_group());
                if (rg == 0 && t >= t_out_begin)
                    y[(size_t) t * value_dim + (size_t) (head * kS + col)] =
                        (red_o[lc] + red_o[kGsCols + lc] + red_o[2 * kGsCols + lc] + red_o[3 * kGsCols + lc]) *
                        sycl::rsqrt((float) kS);
            }
            if (n_keep != nullptr && n > 0)
#pragma unroll
                for (int r = 0; r < kRpg; ++r) base[r * row_stride] = s[r];
        });
    });
}

// y = oc * rsqrt(mean(oc^2) + eps) * gamma * gate(z), a head and a token a work-group; Q8: also the q8_1 image of y
// ((t - t_out_begin) * value_dim + head * S + col) / 32 blocks of 36 bytes).  silu: the gate is z * sigmoid(z)
// (gdn_silu_gate() of the engine), else sigmoid(z).
template <bool Q8>
sycl::event gdn_out_norm_b70(sycl::queue& q, float* y, const float* z, const float* gamma, float eps, int h_v, int T,
                             const int32_t* n_keep, int t_out_begin, uint8_t* y_q8_1, bool silu, bool store_y = true) {
    // Phase 14 D6: store_y = false (Q8 only) leaves y unwritten once its q8_1 image holds `out` - for a caller that never reads
    // y again (the verify window's qfuse path); the default keeps y written, as m52_decode_parity compares it
    const int rows = T - t_out_begin;
    if (rows <= 0) return q.ext_oneapi_submit_barrier();
    return q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> wsum(sycl::range<1>(kS / 32), hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) h_v * rows * kS, kS),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int grp = (int) it.get_group(0), head = grp % h_v, t = grp / h_v + t_out_begin;
            const int col = (int) it.get_local_id(0);
            const int n = n_keep ? *n_keep : T;
            if (t >= n) return;
            const int value_dim = kS * h_v;
            const size_t at = (size_t) t * value_dim + (size_t) (head * kS + col);
            const float oc = y[at];
            const float sq_part = detail::sg_sum32(sg, oc * oc);
            if ((col & 31) == 0) wsum[col >> 5] = sq_part;
            sycl::group_barrier(it.get_group());
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = sycl::rsqrt(ss / (float) kS + eps);
            const float zz = z[at];
            const float gz = 1.0f / (1.0f + sycl::exp(-zz));
            const float out = oc * scale * gamma[col] * (silu ? zz * gz : gz);
            if (!Q8 || store_y) y[at] = out;
            if constexpr (Q8)
                detail::q8_1_store32(sg, out,
                                     y_q8_1 + ((size_t) (t - t_out_begin) * value_dim + (size_t) (head * kS + col)) / 32 * 36,
                                     col & 31);
        });
    });
}

// gdn_step_split + gdn_out_norm_split in one call: the window's form 1.  y_q8_1 != nullptr: the q8_1 image as well.
inline sycl::event gdn_step_norm_multi_b70(sycl::queue& q, float* state, const float* hbuf, int C, const float* gate,
                                           const float* beta, const float* z, const float* gamma, float eps, float* y,
                                           int h_k, int h_v, int T, const int32_t* n_keep, int t_out_begin,
                                           uint8_t* y_q8_1, bool silu_gate, bool store_y = true) {
    gdn_step_b70(q, state, hbuf, C, gate, beta, y, h_k, h_v, T, n_keep, t_out_begin);
    if (y_q8_1 != nullptr) return gdn_out_norm_b70<true>(q, y, z, gamma, eps, h_v, T, n_keep, t_out_begin, y_q8_1, silu_gate, store_y);
    return gdn_out_norm_b70<false>(q, y, z, gamma, eps, h_v, T, n_keep, t_out_begin, nullptr, silu_gate);
}

// The commit's state only (no outputs), `n_layers` layers in one launch: layer z's state at state0 + z * state_stride, its
// rows at hbuf0 + z * h_stride, gate | beta at + z * gb_stride.  One barrier a token: the kv sums alternate between two
// halves of the local array, so a work-item running ahead never overwrites a sum a slower one still reads.
inline sycl::event gdn_state_commit_b70(sycl::queue& q, float* state0, const float* hbuf0, int C, const float* gate0,
                                        const float* beta0, int h_k, int h_v, const int32_t* n_keep, int n_layers = 1,
                                        int64_t state_stride = 0, int64_t h_stride = 0, int64_t gb_stride = 0) {
    return q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> red(sycl::range<1>((size_t) 2 * kRg * kGsCols), hd);
        const int per_layer = h_v * (kS / kGsCols);
        hd.parallel_for(sycl::nd_range<1>((size_t) n_layers * per_layer * kStepWg, (size_t) kStepWg),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int n = *n_keep;
            if (n <= 0) return;   // the whole launch
            const int z = (int) it.get_group(0) / per_layer;
            float* state = state0 + (size_t) z * (size_t) state_stride;
            const float* hbuf = hbuf0 + (size_t) z * (size_t) h_stride;
            const float* gate = gate0 + (size_t) z * (size_t) gb_stride;
            const float* beta = beta0 + (size_t) z * (size_t) gb_stride;
            const int grp = (int) it.get_group(0) % per_layer, head = grp / (kS / kGsCols), c0 = (grp % (kS / kGsCols)) * kGsCols;
            const int tid = (int) it.get_local_id(0), lc = tid % kGsCols, rg = tid / kGsCols, col = c0 + lc;
            const int qh = head % h_k;
            const int qk = kS * h_k;
            float s[kRpg];
            float* base = state + ((size_t) (rg * kRpg) * h_v + head) * kS + col;
            const size_t row_stride = (size_t) h_v * kS;
#pragma unroll
            for (int r = 0; r < kRpg; ++r) s[r] = base[r * row_stride];
            for (int t = 0; t < n; ++t) {
                const float* ht = hbuf + (size_t) t * C;
                const float* kp = ht + qk + qh * kS + rg * kRpg;   // the same address in all 16 lanes
                float* rd = &red[0] + (t & 1) * (kRg * kGsCols);
                const float g = sycl::exp(gate[(size_t) t * h_v + head]);
                float kv = 0.0f;
#pragma unroll
                for (int r = 0; r < kRpg; ++r) kv = sycl::fma(s[r], kp[r], kv);
                rd[rg * kGsCols + lc] = kv;
                sycl::group_barrier(it.get_group());
                const float kv_col = rd[lc] + rd[kGsCols + lc] + rd[2 * kGsCols + lc] + rd[3 * kGsCols + lc];
                const float delta = (ht[2 * qk + head * kS + col] - g * kv_col) * beta[(size_t) t * h_v + head];
#pragma unroll
                for (int r = 0; r < kRpg; ++r) s[r] = sycl::fma(g, s[r], kp[r] * delta);
            }
#pragma unroll
            for (int r = 0; r < kRpg; ++r) base[r * row_stride] = s[r];
        });
    });
}

// The conv of the window's tokens t_begin .. t_begin + n_tok - 1 (SiLU of the 4-tap window) and, for the q / k heads
// (the first qk_heads groups of 128 channels), the L2 norm of a head.  commit: n_tok == 1, t_begin == 0, and the history
// keeps [h1, h2, x].  A work-group is 128 channels: sub-group j has channels 32 j + lane and 32 j + lane + 16, the
// engine's 32-lane sub-group j.
inline sycl::event gdn_conv_l2_multi_b70(sycl::queue& q, const float* history, const float* qkv, const float* conv_w,
                                         float* h, int channels, int qk_heads, float eps, int n_tok, int t_begin,
                                         bool commit) {
    float* hist_out = commit ? const_cast<float*>(history) : nullptr;
    const int C = channels;
    return q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> part(sycl::range<1>(kS / 32), hd);
        hd.parallel_for(sycl::nd_range<2>({(size_t) n_tok, (size_t) C}, {1, (size_t) kS}),
                        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int t = t_begin + (int) it.get_group(0);
            const int c = (int) it.get_global_id(1), lid = (int) it.get_local_id(1), grp = (int) it.get_group(1);
            float v1, v2, x;
            float y = detail::conv_channel(history, qkv, conv_w, C, t, c, v1, v2, x);
            if (grp < qk_heads) {
                const float sq = detail::sg_sum32(sg, y * y);
                if ((lid & 31) == 0) part[lid >> 5] = sq;
                sycl::group_barrier(it.get_group());
                const float ss = part[0] + part[1] + part[2] + part[3];
                y *= sycl::rsqrt(ss + eps);
            }
            h[(size_t) t * C + c] = y;
            if (hist_out != nullptr) {
                float* ho = hist_out + (size_t) c * 3;
                ho[0] = v1;
                ho[1] = v2;
                ho[2] = x;
            }
        });
    });
}

// gdn_conv_commit for `n_layers` layers in one launch: the history keeps the last three of [hist(3) | x_0 .. x_{n-1}].
inline sycl::event gdn_conv_commit_layers_b70(sycl::queue& q, float* hist0, int64_t hist_stride, const float* qkv0,
                                              int64_t qkv_stride, int channels, int n_layers, const int32_t* n_keep) {
    const int C = channels;
    constexpr int kWg = 256;
    const size_t cols = (size_t) ((C + kWg - 1) / kWg) * kWg;
    return q.parallel_for(sycl::nd_range<2>({(size_t) n_layers, cols}, {1, (size_t) kWg}),
                          [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
        const int c = (int) it.get_global_id(1);
        if (c >= C) return;
        const int n = *n_keep;
        if (n <= 0) return;
        float* history = hist0 + (size_t) it.get_group(0) * (size_t) hist_stride;
        const float* qkv = qkv0 + (size_t) it.get_group(0) * (size_t) qkv_stride;
        float seq[3];
        for (int j = 0; j < 3; ++j) {
            const int src = n + j;   // the last three of [hist(3) | x_0..x_{n-1}]
            seq[j] = src < 3 ? history[(size_t) c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
        }
        history[(size_t) c * 3] = seq[0];
        history[(size_t) c * 3 + 1] = seq[1];
        history[(size_t) c * 3 + 2] = seq[2];
    });
}

}  // namespace own::decode_gdn_b70
