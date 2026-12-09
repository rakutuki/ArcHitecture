// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/decode_ops_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/decode_ops_b70.hpp - ArcHitecture M5-2: the decode / verify-window glue kernels for the Arc Pro B70
// (Xe2): the q8_1 quantizers, the MoE combine, the shared expert's row scales, the bf16 conversion, the resident-expert
// plan, the doorbell and the copies from host-mapped memory.  Header only (SYCL 2020).  Every kernel computes each output
// element with the same expression, in the same order, as the engine's kernel (src/kernels/xe: native_mmvq.cpp,
// iq_kernels.cpp, native_moe.cpp, shared_expert.cpp, elementwise.cpp, verify_kernels.cpp), so the results are the same
// bits (the engine builds those with -ffp-contract=off; the kernels here say `#pragma clang fp contract(off)` themselves).
// What changes is the shape of the work:
//   q8_1 quantizers   a sub-group of 16 takes the 32 values of a block as two a lane (v and v + 16): the engine's
//                     XOR-16-first butterfly over 32 lanes is the lane's own two values, then XOR 8, 4, 2, 1; no local
//                     memory, no barrier.  quantize_q8_1_rows on whole 256s: a sub-group a 256-value group, two
//                     8-value runs a lane (float4 loads), the engine's (a + b) + (c + d) sum tree per 32 values.
//   moe_combine       four columns a work-item (16-byte vectors); the hit table of a token is a bit mask reduced over the
//                     work-group, not a table of the whole window in local memory.
//   row scales        float4, one gate load a work-item.
//   doorbell_publish  the payload goes to the mapped buffer in 16-byte stores where it is aligned.
//   mapped copies     16-byte volatile reads, as the engine's, two in flight a work-item.
// None of the kernels reads a value measured on one card; vector paths are taken from the alignment of the arguments and
// have a scalar fallback.  A q8_1 block is 36 bytes: half2 {d, sum} then 32 int8 (the engine's block_q8_1 / Q81Block); the
// output pointers are 4-byte aligned.
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "../../kernels/b70_float_bits.hpp"
#include "router_prior_top10.hpp"   // M9: route_prior_publish_b70 runs its per-token body

namespace own::decode_ops_b70 {

constexpr int kWg = 256;   // the work-group of the streaming kernels: 16 sub-groups of 16
constexpr int kQ8Block = 32;
constexpr size_t kQ8Bytes = 36;

using f32x4 = float __attribute__((ext_vector_type(4)));
using i32x4 = int32_t __attribute__((ext_vector_type(4)));

namespace detail {

inline bool aligned(const void* p, std::uintptr_t a) { return (reinterpret_cast<std::uintptr_t>(p) & (a - 1)) == 0; }
inline size_t round_up(size_t v, size_t m) { return (v + m - 1) / m * m; }

constexpr float kHalfMax = 65504.0f;
inline float q8_1_finite(const float v) { return sycl::fabs(v) > kHalfMax ? sycl::copysign(kHalfMax, v) : v; }
inline int8_t q8_1_quant(const float xi, const float d, const float amax) {
    if (amax == 0.0f) return 0;
    const float q = sycl::round(xi / d);
    return (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}

// A 16-lane sub-group's lane holds values `lane` (a) and `lane + 16` (b) of one 32-value block.  Returns the block's amax
// and sum on every lane: the engine's warp_max / warp_sum (XOR 16, 8, 4, 2, 1) with the first step the lane's own pair.
inline void block_amax_sum(const sycl::sub_group& sg, const float a, const float b, float& amax, float& sum) {
#pragma clang fp contract(off)
    amax = sycl::fmax(sycl::fabs(a), sycl::fabs(b));
    sum = a + b;
    for (int o = 8; o > 0; o >>= 1) {
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, o));
        sum += sycl::permute_group_by_xor(sg, sum, o);
    }
}

// native_quantize_q8_1's block: scale amax / 127 kept finite, values round(x / d).
inline void q8_1_store_pair(const sycl::sub_group& sg, const float a, const float b, uint8_t* block, const int lane) {
#pragma clang fp contract(off)
    float amax, sum;
    block_amax_sum(sg, a, b, amax, sum);
    const float d = q8_1_finite(amax / 127.0f);
    block[4 + lane] = (uint8_t) q8_1_quant(a, d, amax);
    block[4 + lane + 16] = (uint8_t) q8_1_quant(b, d, amax);
    if (lane == 0) *reinterpret_cast<sycl::half2*>(block) = sycl::half2(sycl::half(d), sycl::half(q8_1_finite(sum)));
}

// launch_quantize_q8_1_canon's block: canon_math.hpp's scale.
inline void q8_1_store_pair_canon(const sycl::sub_group& sg, const float a, const float b, uint8_t* block, const int lane) {
#pragma clang fp contract(off)
    float amax, sum;
    block_amax_sum(sg, a, b, amax, sum);
    const float d = archi::kernels::canon::q8_scale(amax);
    const float id = archi::kernels::canon::q8_inv(d);
    block[4 + lane] = (uint8_t) archi::kernels::canon::q8_value(a, id);
    block[4 + lane + 16] = (uint8_t) archi::kernels::canon::q8_value(b, id);
    if (lane == 0) *reinterpret_cast<sycl::half2*>(block) = sycl::half2(sycl::half(d), sycl::half(q8_1_finite(sum)));
}

// 8 consecutive floats; V: p is 16-byte aligned.
template <bool V>
inline void load8(const float* p, float (&v)[8]) {
    if constexpr (V) {
        const f32x4 a = *reinterpret_cast<const f32x4*>(p), b = *reinterpret_cast<const f32x4*>(p + 4);
        for (int i = 0; i < 4; ++i) { v[i] = a[i]; v[4 + i] = b[i]; }
    } else {
        for (int i = 0; i < 8; ++i) v[i] = p[i];
    }
}
inline uint32_t pack4(const int8_t* q) {
    return (uint32_t) (uint8_t) q[0] | (uint32_t) (uint8_t) q[1] << 8 | (uint32_t) (uint8_t) q[2] << 16 |
           (uint32_t) (uint8_t) q[3] << 24;
}

// quantize_q8_1_rows' whole-256s kernel: a sub-group a group of 256 values, lane l holding the 8-value runs
// [8 l, 8 l + 8) (blocks 0..3 of the group: 4 lanes a block) and [128 + 8 l, 128 + 8 l + 8) (blocks 4..7).
template <bool V>
sycl::event quantize_256(sycl::queue& q, const float* x, uint8_t* y, size_t n_groups) {
    return q.parallel_for(sycl::nd_range<1>(round_up(n_groups * 16, kWg), kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const size_t G = it.get_global_linear_id() / 16;   // uniform over the sub-group
        if (G >= n_groups) return;
        const int lane = (int) sg.get_local_linear_id();
        const float* xg = x + G * 256;
        float v0[8], v1[8];
        load8<V>(xg + 8 * lane, v0);
        load8<V>(xg + 128 + 8 * lane, v1);
        float a = 0.0f, s0 = 0.0f, s1 = 0.0f;   // the engine's: a = max(0, |v|...), sum = 0 + v0 + v1 + ... in order
        for (int j = 0; j < 8; ++j) {
            a = sycl::fmax(a, sycl::fabs(v0[j]));
            s0 += v0[j];
        }
        for (int j = 0; j < 8; ++j) {
            a = sycl::fmax(a, sycl::fabs(v1[j]));
            s1 += v1[j];
        }
        const float amax = sycl::reduce_over_group(sg, a, sycl::maximum<float>());   // all 256 values
        s0 += sycl::permute_group_by_xor(sg, s0, 1);   // 4 lanes a block: (a + b) + (c + d), the engine's
        s0 += sycl::permute_group_by_xor(sg, s0, 2);
        s1 += sycl::permute_group_by_xor(sg, s1, 1);
        s1 += sycl::permute_group_by_xor(sg, s1, 2);
        const float d = archi::kernels::canon::q8_scale(amax), id = archi::kernels::canon::q8_inv(d);
        int8_t q0[8], q1[8];
        for (int j = 0; j < 8; ++j) {
            q0[j] = archi::kernels::canon::q8_value(v0[j], id);
            q1[j] = archi::kernels::canon::q8_value(v1[j], id);
        }
        const size_t ib0 = G * 8 + (size_t) (lane / 4), ib1 = ib0 + 4;
        const int o = 8 * (lane % 4);
        uint32_t* p0 = reinterpret_cast<uint32_t*>(y + ib0 * kQ8Bytes + 4 + o);
        uint32_t* p1 = reinterpret_cast<uint32_t*>(y + ib1 * kQ8Bytes + 4 + o);
        p0[0] = pack4(q0);
        p0[1] = pack4(q0 + 4);
        p1[0] = pack4(q1);
        p1[1] = pack4(q1 + 4);
        if (o == 0) {
            *reinterpret_cast<sycl::half2*>(y + ib0 * kQ8Bytes) = sycl::half2(sycl::half(d), sycl::half(q8_1_finite(s0)));
            *reinterpret_cast<sycl::half2*>(y + ib1 * kQ8Bytes) = sycl::half2(sycl::half(d), sycl::half(q8_1_finite(s1)));
        }
    });
}

template <int V>
inline void ld(const float* p, float (&o)[V]) {
    if constexpr (V == 4) {
        const f32x4 v = *reinterpret_cast<const f32x4*>(p);
        for (int i = 0; i < 4; ++i) o[i] = v[i];
    } else {
        o[0] = p[0];
    }
}
template <int V>
inline void st(float* p, const float (&o)[V]) {
    if constexpr (V == 4) {
        f32x4 v;
        for (int i = 0; i < 4; ++i) v[i] = o[i];
        *reinterpret_cast<f32x4*>(p) = v;
    } else {
        p[0] = o[0];
    }
}

// the MoE combine: V columns a work-item; hits: the CPU's rows are added to their part first (moe_hit_add)
// With HITS the work-group is 128 (8 sub-groups): n_embd 2560 at V = 4 is 5 work-groups a token, 30 for 6 tokens, more of
// the device than 3 of 256; the hit mask is made by each sub-group alone (no work-group barrier).
template <int V, bool HITS>
sycl::event moe_combine_launch(sycl::queue& q, const float* parts, const float* hits, const int32_t* dst, const int32_t* count,
                               const float* weights, const float* shared, float* output, int64_t n_embd, int64_t k,
                               int n_tok, const float* shared_gate, bool skip_hit_parts = false) {
    constexpr int WG = HITS ? 64 : kWg;
    const size_t cols = round_up((size_t) ((n_embd + V - 1) / V), WG);
    return q.parallel_for(sycl::nd_range<2>({(size_t) n_tok, cols}, {1, (size_t) WG}), [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
        const int64_t tk = (int64_t) it.get_group(0);
        uint32_t mask = 0;   // bit e: the part of expert e of this token has a hit row
        if constexpr (HITS) {
            const sycl::sub_group sg = it.get_sub_group();
            const int n_hit = *count, lo = (int) (tk * k), lid = (int) sg.get_local_linear_id();
            for (int i = lid; i < n_hit; i += 16) {
                const int dd = dst[i];
                if (dd >= lo && dd < lo + (int) k) mask |= 1u << (dd - lo);
            }
            mask = sycl::reduce_over_group(sg, mask, sycl::bit_or<uint32_t>());
        }
        const int64_t col = (int64_t) it.get_global_id(1) * V;
        if (col >= n_embd) return;
        const float* p = parts + tk * k * n_embd;
        const float* hp = hits ? hits + tk * k * n_embd : nullptr;
        const float* w = weights + tk * k;
        float sum[V], a[V], h[V];
        for (int expert = 0; expert < (int) k; ++expert) {
            const int64_t o = int64_t(expert) * n_embd + col;
            if constexpr (HITS) {
                const bool hit = (mask >> expert) & 1u;
                if (hit && skip_hit_parts) {   // M9: the part row of a hit entry was never written (it is 0): 0 + hit, no load of p
                    ld<V>(hp + o, h);
                    for (int i = 0; i < V; ++i) a[i] = 0.0f + h[i];
                } else {
                    ld<V>(p + o, a);
                    if (hit) {   // moe_hit_add's sum, then its product
                        ld<V>(hp + o, h);
                        for (int i = 0; i < V; ++i) a[i] = a[i] + h[i];
                    }
                }
            } else {
                ld<V>(p + o, a);
            }
            const float we = w[expert];
            if (expert == 0) {
                for (int i = 0; i < V; ++i) sum[i] = a[i] * we;
            } else {
                for (int i = 0; i < V; ++i) sum[i] += a[i] * we;
            }
        }
        if (shared) {
            float sv[V];
            ld<V>(shared + tk * n_embd + col, sv);
            if (shared_gate) {   // match legacy FDiv (sv / (1 + exp(-g))) bit-for-bit (forbid AllowRecip hoist on V=4)
#pragma clang fp reciprocal(off)
                const float denom = 1.0f + sycl::exp(-shared_gate[tk]);
                for (int i = 0; i < V; ++i) sv[i] = sv[i] / denom;
            }
            for (int i = 0; i < V; ++i) sum[i] += sv[i];
        }
        st<V>(output + tk * n_embd + col, sum);
    });
}

inline uint32_t bump_host(uint32_t* p) {
    volatile uint32_t* v = p;
    const uint32_t n = *v + 1u;
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
    *v = n;
    return n;
}

}  // namespace detail

// ---------------------------------------------------------------------------------------------------- q8_1 quantizers

// native_quantize_q8_1_rows: `rows` columns of n_in floats (n_in % 32 == 0) to q8_1 blocks, 36 bytes a 32 values.
inline sycl::event native_quantize_q8_1_rows_b70(sycl::queue& q, const float* x, void* x_q8_1, int n_in, int64_t rows) {
    if (n_in <= 0 || n_in % kQ8Block != 0 || rows < 1) throw std::invalid_argument("native_quantize_q8_1_rows_b70: bad shape");
    const size_t n_blocks = (size_t) n_in * (size_t) rows / kQ8Block;
    uint8_t* y = static_cast<uint8_t*>(x_q8_1);
    return q.parallel_for(sycl::nd_range<1>(detail::round_up(n_blocks * 16, kWg), kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const size_t b = it.get_global_linear_id() / 16;   // a block a sub-group
        if (b >= n_blocks) return;
        const int lane = (int) sg.get_local_linear_id();
        detail::q8_1_store_pair(sg, x[b * 32 + lane], x[b * 32 + lane + 16], y + b * kQ8Bytes, lane);
    });
}

// native_swiglu_q8_1: silu(gate) * up of n_in * ncols values, quantized.  Contraction off: the SwiGLU product must not
// fuse into the sub-group sum's first add.
inline sycl::event native_swiglu_q8_1_b70(sycl::queue& q, const float* gate, const float* up, void* x_q8_1, int n_in, int ncols) {
    if (n_in <= 0 || n_in % kQ8Block != 0 || ncols < 1) throw std::invalid_argument("native_swiglu_q8_1_b70: bad shape");
    const size_t n_blocks = (size_t) n_in * (size_t) ncols / kQ8Block;
    uint8_t* y = static_cast<uint8_t*>(x_q8_1);
    return q.parallel_for(sycl::nd_range<1>(detail::round_up(n_blocks * 16, kWg), kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
#pragma clang fp contract(off)
        const sycl::sub_group sg = it.get_sub_group();
        const size_t b = it.get_global_linear_id() / 16;
        if (b >= n_blocks) return;
        const int lane = (int) sg.get_local_linear_id();
        const size_t i0 = b * 32 + lane, i1 = i0 + 16;
        const float g0 = gate[i0], g1 = gate[i1];
        const float x0 = g0 / (1.0f + sycl::exp(-g0)) * up[i0];   // native_swiglu's expression
        const float x1 = g1 / (1.0f + sycl::exp(-g1)) * up[i1];
        detail::q8_1_store_pair(sg, x0, x1, y + b * kQ8Bytes, lane);
    });
}

// quantize_q8_1_rows (the experts' activations, canon_math.hpp's scale): one scale for each 256 values where the rows are
// whole 256s, else one for each 32.
inline sycl::event quantize_q8_1_rows_b70(sycl::queue& q, const float* x, int64_t n_rows, int64_t n_cols, void* y) {
    const int64_t n = n_rows * n_cols;
    if (n <= 0) return q.ext_oneapi_submit_barrier();
    if (n_cols % 32 != 0) throw std::invalid_argument("quantize_q8_1_rows_b70: n_cols must be a multiple of 32");
    uint8_t* Y = static_cast<uint8_t*>(y);
    if (n_cols % 256 == 0) {
        const size_t n_groups = (size_t) (n / 256);
        return detail::aligned(x, 16) ? detail::quantize_256<true>(q, x, Y, n_groups) : detail::quantize_256<false>(q, x, Y, n_groups);
    }
    const size_t n_blocks = (size_t) (n / 32);
    return q.parallel_for(sycl::nd_range<1>(detail::round_up(n_blocks * 16, kWg), kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const size_t b = it.get_global_linear_id() / 16;
        if (b >= n_blocks) return;
        const int lane = (int) sg.get_local_linear_id();
        detail::q8_1_store_pair_canon(sg, x[b * 32 + lane], x[b * 32 + lane + 16], Y + b * kQ8Bytes, lane);
    });
}

// ---------------------------------------------------------------------------------------------------- MoE combine

// out = parts[0] * w[0] + parts[1] * w[1] + ... (+ shared (* sigmoid(shared_gate[t]))), a token a group row; parts is
// [n_tok][k][n_embd].  Hits: parts of the entries listed in dst[0, *count) (entry = token * k + expert) get hits added first.
inline sycl::event moe_combine_multi_b70(sycl::queue& q, const float* parts, const float* weights, const float* shared,
                                         float* output, int64_t n_embd, int64_t k, int n_tok, const float* shared_gate) {
    if (n_embd <= 0 || k < 1 || k > 15 || n_tok < 1 || (shared_gate && !shared))
        throw std::invalid_argument("moe_combine_multi_b70: bad arguments");
    const bool vec = n_embd % 4 == 0 && detail::aligned(parts, 16) && detail::aligned(output, 16) && (!shared || detail::aligned(shared, 16));
    return vec ? detail::moe_combine_launch<4, false>(q, parts, nullptr, nullptr, nullptr, weights, shared, output, n_embd, k, n_tok, shared_gate)
               : detail::moe_combine_launch<1, false>(q, parts, nullptr, nullptr, nullptr, weights, shared, output, n_embd, k, n_tok, shared_gate);
}

inline sycl::event moe_combine_multi_hits_b70(sycl::queue& q, const float* parts, const float* hits, const int32_t* dst,
                                              const int32_t* count, const float* weights, const float* shared, float* output,
                                              int64_t n_embd, int64_t k, int n_tok, const float* shared_gate,
                                              bool skip_hit_parts = false) {
    if (n_embd <= 0 || k < 1 || k > 15 || n_tok < 1 || (shared_gate && !shared) || !hits || !dst || !count)
        throw std::invalid_argument("moe_combine_multi_hits_b70: bad arguments");
    const bool vec = n_embd % 4 == 0 && detail::aligned(parts, 16) && detail::aligned(hits, 16) && detail::aligned(output, 16) &&
                     (!shared || detail::aligned(shared, 16));
    return vec ? detail::moe_combine_launch<4, true>(q, parts, hits, dst, count, weights, shared, output, n_embd, k, n_tok, shared_gate, skip_hit_parts)
               : detail::moe_combine_launch<1, true>(q, parts, hits, dst, count, weights, shared, output, n_embd, k, n_tok, shared_gate, skip_hit_parts);
}

// ---------------------------------------------------------------------------------------------------- row scales, bf16

// out[t][:] *= g[t]
inline sycl::event scale_rows_b70(sycl::queue& q, float* out, const float* g, int n, int n_tok) {
    if (n % 4 == 0 && detail::aligned(out, 16)) {
        const int n4 = n / 4;
        auto* out4 = reinterpret_cast<f32x4*>(out);
        return q.parallel_for(sycl::nd_range<2>({(size_t) n_tok, detail::round_up((size_t) n4, kWg)}, {1, (size_t) kWg}),
                              [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t i = it.get_global_id(1);
            if (i >= (size_t) n4) return;
            out4[it.get_group(0) * (size_t) n4 + i] *= g[it.get_group(0)];
        });
    }
    return q.parallel_for(sycl::nd_range<2>({(size_t) n_tok, detail::round_up((size_t) n, kWg)}, {1, (size_t) kWg}),
                          [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
        const size_t i = it.get_global_id(1);
        if (i >= (size_t) n) return;
        out[it.get_group(0) * (size_t) n + i] *= g[it.get_group(0)];
    });
}

// out[t][:] *= 1 / (1 + exp(-g[t]))   (the raw gate's sigmoid and the row scale in one launch)
inline sycl::event sigmoid_scale_rows_b70(sycl::queue& q, float* out, const float* g, int n, int n_tok) {
    if (n % 4 == 0 && detail::aligned(out, 16)) {
        const int n4 = n / 4;
        auto* out4 = reinterpret_cast<f32x4*>(out);
        return q.parallel_for(sycl::nd_range<2>({(size_t) n_tok, detail::round_up((size_t) n4, kWg)}, {1, (size_t) kWg}),
                              [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t i = it.get_global_id(1);
            if (i >= (size_t) n4) return;
            const float gt = 1.0f / (1.0f + sycl::exp(-g[it.get_group(0)]));
            out4[it.get_group(0) * (size_t) n4 + i] *= gt;
        });
    }
    return q.parallel_for(sycl::nd_range<2>({(size_t) n_tok, detail::round_up((size_t) n, kWg)}, {1, (size_t) kWg}),
                          [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
        const size_t i = it.get_global_id(1);
        if (i >= (size_t) n) return;
        const float gt = 1.0f / (1.0f + sycl::exp(-g[it.get_group(0)]));
        out[it.get_group(0) * (size_t) n + i] *= gt;
    });
}

// y[i] = bf16(x[i]) (round to nearest even, a NaN quieted): four values a work-item where x is 16-byte and y 8-byte aligned
inline sycl::event f32_to_bf16_bulk_b70(sycl::queue& q, const float* x, uint16_t* y, int64_t n) {
    if (n <= 0) return q.ext_oneapi_submit_barrier();
    if (detail::aligned(x, 16) && detail::aligned(y, 8)) {
        const int64_t n4 = n / 4;
        return q.parallel_for(sycl::nd_range<1>(detail::round_up((size_t) (n4 + 3), kWg), kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int64_t i = (int64_t) it.get_global_linear_id();
            if (i < n4) {
                const f32x4 v = reinterpret_cast<const f32x4*>(x)[i];
                const uint64_t lo = (uint64_t) archi::kernels::bf16_from_f32(v[0]) | (uint64_t) archi::kernels::bf16_from_f32(v[1]) << 16;
                const uint64_t hi = (uint64_t) archi::kernels::bf16_from_f32(v[2]) | (uint64_t) archi::kernels::bf16_from_f32(v[3]) << 16;
                reinterpret_cast<uint64_t*>(y)[i] = lo | hi << 32;
            } else if (i - n4 < n - n4 * 4) {   // the last n % 4 values
                const int64_t j = n4 * 4 + (i - n4);
                y[j] = archi::kernels::bf16_from_f32(x[j]);
            }
        });
    }
    return q.parallel_for(sycl::nd_range<1>(detail::round_up((size_t) n, kWg), kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const int64_t i = (int64_t) it.get_global_linear_id();
        if (i < n) y[i] = archi::kernels::bf16_from_f32(x[i]);
    });
}

// ---------------------------------------------------------------------------------------------------- resident plan

// The plan of the resident experts of one layer: groups in order of first occurrence, entries in a group in index order
// (one work-item an entry, n <= 128).  pl: counts[4] | start[capx + 1] | dst[capx] | tok[capx] | (aligned to 8) ptr[capx] ...
inline sycl::event resident_plan_b70(sycl::queue& q, const int32_t* ids, int n, int k, const int32_t* res, int n_expert,
                                     const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* pl,
                                     long long capx, uint32_t* skip, uint32_t ring) {
    constexpr int WG = 128;
    if (n > WG) throw std::invalid_argument("resident_plan_b70: more entries than a work-group");
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int32_t, 1> s_ids(sycl::range<1>(WG), h);
        sycl::local_accessor<int32_t, 1> s_excl(sycl::range<1>(WG), h);
        h.parallel_for(sycl::nd_range<1>(WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto grp = it.get_group();
            const int t = (int) it.get_local_id(0);
            bool bad = false;
            if (t < n) {
                const int32_t ex = ids[t];
                s_ids[t] = ex;
                bad = ex < 0 || ex >= n_expert || res[ex] < 0;
            }
            sycl::group_barrier(grp);
            if (sycl::any_of_group(grp, bad)) {
                if (t == 0) *skip = 0;
                return;
            }
            // an entry's leader L (its expert's first index) and, for a leader, its entry count; then one scan of
            // (entries << 16 | 1) over the leaders numbers the groups and gives their starts
            int L = t, cnt = 0, pos = 0;
            if (t < n) {
                const int32_t mine = s_ids[t];
                for (int j = 0; j < t; ++j)
                    if (s_ids[j] == mine) { L = j; break; }
                for (int j = 0; j < n; ++j) {
                    if (s_ids[j] != mine) continue;
                    if (L == t) ++cnt;
                    if (j < t) ++pos;
                }
            }
            const int pack = L == t && t < n ? (cnt << 16) | 1 : 0;
            const int excl = sycl::exclusive_scan_over_group(grp, pack, sycl::plus<int>());
            s_excl[t] = excl;
            const int total = sycl::reduce_over_group(grp, pack, sycl::plus<int>());
            sycl::group_barrier(grp);
            int32_t* counts = pl;
            int32_t* start = pl + 4;
            int32_t* dst = start + capx + 1;
            int32_t* tok = dst + capx;
            const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
            unsigned long long* ptr = reinterpret_cast<unsigned long long*>(pl + ptr_off);
            int32_t* start2 = pl + ptr_off + 4 * capx;
            if (t < n) {
                const int le = s_excl[L];
                const int g = le & 0xffff, gstart = le >> 16;
                dst[gstart + pos] = t;
                tok[gstart + pos] = t / k;
                if (L == t) {
                    const int32_t slot = res[s_ids[t]];
                    ptr[g] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
                    start[g] = gstart;
                }
            }
            sycl::group_barrier(grp);
            if (t != 0) return;
            const int groups = total & 0xffff;
            start[groups] = n;
            start2[0] = n;
            counts[0] = groups;
            counts[1] = n;
            counts[2] = 0;
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
            *skip = ring;
        });
    });
}

// ---------------------------------------------------------------------------------------------------- doorbell, mapped copies

// The routing payload and its ring in one kernel: copy, system fence, then the increment the host polls.  The work-group is
// the device's largest of 256 / 512 / 1024 (as the engine's).  x -> x_out goes in 16-byte stores where n % 4 == 0 and both
// are 16-byte aligned (a quarter of the PCIe write transactions), else 4 bytes.
inline sycl::event doorbell_publish_b70(sycl::queue& q, const float* x, const int32_t* ids, const float* weights, int64_t n,
                                        int64_t k, float* x_out, int32_t* ids_out, float* weights_out, uint32_t* d_seq) {
    if (k > 1024) throw std::invalid_argument("doorbell_publish_b70: k too large");
    const int ni = (int) n, ki = (int) k;
    const size_t m = q.get_device().get_info<sycl::info::device::max_work_group_size>();
    const int wg = m >= 1024 ? 1024 : m >= 512 ? 512 : 256;
    const bool vec = ni % 4 == 0 && detail::aligned(x, 16) && detail::aligned(x_out, 16);
    return q.parallel_for(sycl::nd_range<1>((size_t) wg, (size_t) wg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const int t = (int) it.get_local_id(0);
        if (vec) {
            const int n4 = ni / 4;
            for (int i = t; i < n4; i += wg) reinterpret_cast<f32x4*>(x_out)[i] = reinterpret_cast<const f32x4*>(x)[i];
        } else {
            for (int i = t; i < ni; i += wg) x_out[i] = x[i];
        }
        for (int i = t; i < ki; i += wg) { ids_out[i] = ids[i]; weights_out[i] = weights[i]; }
        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
        sycl::group_barrier(it.get_group());
        if (t == 0) {
            sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
            detail::bump_host(d_seq);
        }
    });
}

// dst = src, or +0.0 where *skip == value; src is host-mapped (volatile 16-byte reads).  n % 4 == 0, both 16-byte aligned.
// `skip` is read once a work-group (by each item it crossed PCIe for each).
inline sycl::event copy_or_zero_from_mapped_b70(sycl::queue& q, float* dst, const float* src, long long n, const uint32_t* skip,
                                                uint32_t value) {
    if (n <= 0) return q.ext_oneapi_submit_barrier();
    if (n % 4 != 0 || !detail::aligned(dst, 16) || !detail::aligned(src, 16))
        throw std::invalid_argument("copy_or_zero_from_mapped_b70: n % 4 == 0 and 16-byte aligned pointers required");
    const long long n4 = n / 4;
    const size_t groups = (size_t) std::min<long long>((n4 + 2 * kWg - 1) / (2 * kWg), 64);   // two vectors an item
    return q.parallel_for(sycl::nd_range<1>(std::max<size_t>(groups, 1) * kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        uint32_t flag = 0;
        if (it.get_local_id(0) == 0) flag = *reinterpret_cast<const volatile uint32_t*>(skip);
        const bool zero = sycl::group_broadcast(it.get_group(), flag) == value;
        const long long step = (long long) it.get_global_range(0);
        f32x4* d = reinterpret_cast<f32x4*>(dst);
        const volatile f32x4* s = reinterpret_cast<const volatile f32x4*>(src);
        for (long long i = (long long) it.get_global_id(0); i < n4; i += 2 * step) {
            const bool two = i + step < n4;
            f32x4 a = f32x4(0.0f), b = f32x4(0.0f);
            if (!zero) {   // both reads in flight before the stores
                a = s[i];
                if (two) b = s[i + step];
            }
            d[i] = a;
            if (two) d[i + step] = b;
        }
    });
}

// the CPU rows of a verify window, +0.0 for the rows the GPU plan computes itself (hit_rows[0, *count))
inline sycl::event copy_rows_from_mapped_b70(sycl::queue& q, float* dst, const float* src, int64_t rows, int64_t width,
                                             const int32_t* hit_rows, const int32_t* count) {
    if (rows <= 0) return q.ext_oneapi_submit_barrier();
    if ((width & 3) != 0 || !detail::aligned(dst, 16) || !detail::aligned(src, 16))
        throw std::invalid_argument("copy_rows_from_mapped_b70: width must be a multiple of 4 and both pointers 16-byte aligned");
    const int64_t w4 = width / 4;
    constexpr int WG = 128;
    return q.parallel_for(sycl::nd_range<1>((size_t) rows * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const int64_t row = (int64_t) it.get_group(0);
        const int c = *count;
        bool h = false;
        for (int i = (int) it.get_local_id(0); i < c; i += WG) h |= hit_rows[i] == row;
        const bool hit = sycl::any_of_group(it.get_group(), h);
        f32x4* d = reinterpret_cast<f32x4*>(dst + row * width);
        const volatile f32x4* sr = reinterpret_cast<const volatile f32x4*>(src + row * width);
        for (int64_t i = (int64_t) it.get_local_id(0); i < w4; i += WG) d[i] = hit ? f32x4(0.0f) : sr[i];
    });
}

// dst[0, n) = src[0, n) (host-mapped, volatile reads): 16-byte reads where both are aligned, the last n % 4 one by one
inline sycl::event copy_i32_from_mapped_b70(sycl::queue& q, int32_t* dst, const int32_t* src, int64_t n) {
    if (n <= 0) return q.ext_oneapi_submit_barrier();
    if (!detail::aligned(dst, 16) || !detail::aligned(src, 16)) {
        return q.parallel_for(sycl::nd_range<1>(detail::round_up((size_t) n, kWg), kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int64_t i = (int64_t) it.get_global_linear_id();
            if (i < n) dst[i] = reinterpret_cast<const volatile int32_t*>(src)[i];
        });
    }
    const int64_t n4 = n / 4;
    const size_t groups = (size_t) std::clamp<int64_t>((n4 + kWg - 1) / kWg, 1, 64);
    return q.parallel_for(sycl::nd_range<1>(groups * kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const int64_t step = (int64_t) it.get_global_range(0), g = (int64_t) it.get_global_id(0);
        for (int64_t i = g; i < n4; i += step)
            reinterpret_cast<i32x4*>(dst)[i] = reinterpret_cast<const volatile i32x4*>(src)[i];
        if (g < n - n4 * 4) dst[n4 * 4 + g] = reinterpret_cast<const volatile int32_t*>(src)[n4 * 4 + g];
    });
}

// ---- M6-W1: the host-flag wait fused into the mapped copy that follows it (one launch, not two).
// Integer / bit-copy only: no fp contraction pragma here (AD-416), and no depends_on (graph capture).
namespace detail {
// item 0 of the group spins on the host-mapped flag until *flag >= value, then the group is released by a barrier
inline void wait_flag_ge_group(const sycl::nd_item<1>& it, const uint32_t* flag, uint32_t value) {
    if (it.get_local_id(0) == 0) {
        while (true) {
            const uint32_t cur = *reinterpret_cast<const volatile uint32_t*>(flag);
            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
            if (cur >= value) break;
        }
    }
    sycl::group_barrier(it.get_group());
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);   // every lane, before its mapped reads
}
}  // namespace detail

// wait_flag_ge(flag, value) + copy_i32_from_mapped(dst, src, n) in one work-group; the wait happens also when n <= 0
inline sycl::event wait_and_copy_i32_from_mapped_b70(sycl::queue& q, const uint32_t* flag, uint32_t value, int32_t* dst,
                                                     const int32_t* src, int64_t n) {
    constexpr int WG = 256;
    const bool vec = detail::aligned(dst, 16) && detail::aligned(src, 16);
    return q.parallel_for(sycl::nd_range<1>(WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        detail::wait_flag_ge_group(it, flag, value);
        if (n <= 0) return;
        const int64_t t = (int64_t) it.get_local_id(0);
        int64_t done = 0;
        if (vec) {
            const int64_t n4 = n / 4;
            for (int64_t i = t; i < n4; i += WG)
                reinterpret_cast<i32x4*>(dst)[i] = reinterpret_cast<const volatile i32x4*>(src)[i];
            done = n4 * 4;
        }
        for (int64_t i = done + t; i < n; i += WG)
            dst[i] = reinterpret_cast<const volatile int32_t*>(src)[i];
    });
}

// wait_flag_ge(flag, value) + copy_rows_from_mapped(...): every group waits (the flag is a host-mapped read), then copies its row
inline sycl::event wait_and_copy_rows_from_mapped_b70(sycl::queue& q, const uint32_t* flag, uint32_t value, float* dst,
                                                      const float* src, int64_t rows, int64_t width, const int32_t* hit_rows,
                                                      const int32_t* count, bool skip_hit_zero = false) {
    constexpr int WG = 128;
    if (rows <= 0) {
        return q.single_task([=] {
            while (true) {
                const uint32_t cur = *reinterpret_cast<const volatile uint32_t*>(flag);
                sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                if (cur >= value) break;
            }
        });
    }
    if ((width & 3) != 0 || !detail::aligned(dst, 16) || !detail::aligned(src, 16))
        throw std::invalid_argument("wait_and_copy_rows_from_mapped_b70: width must be a multiple of 4 and both pointers 16-byte aligned");
    const int64_t w4 = width / 4;
    return q.parallel_for(sycl::nd_range<1>((size_t) rows * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        detail::wait_flag_ge_group(it, flag, value);
        const int64_t row = (int64_t) it.get_group(0);
        const int c = *count;
        if (skip_hit_zero && c == rows) return;   // M9: every row is a GPU hit, nothing to write (uniform in the group)
        bool h = false;
        for (int i = (int) it.get_local_id(0); i < c; i += WG) h |= hit_rows[i] == row;
        const bool hit = sycl::any_of_group(it.get_group(), h);
        if (skip_hit_zero && hit) return;         // M9: the consumer reads the hit rows' parts from hits_ only
        f32x4* d = reinterpret_cast<f32x4*>(dst + row * width);
        const volatile f32x4* sr = reinterpret_cast<const volatile f32x4*>(src + row * width);
        for (int64_t i = (int64_t) it.get_local_id(0); i < w4; i += WG) d[i] = hit ? f32x4(0.0f) : sr[i];
    });
}

// M9: wait_flag_ge_or(flag, value, skip) + copy_i32_from_mapped_unless(dst, src, n, skip, value) in one launch.  Item 0 reads *skip
// once: if it is `value` the whole group returns at once (dst untouched, the flag is not waited for); else *flag >= value is
// waited for, then dst[0, n) = src[0, n) with 16-byte volatile reads where both are aligned.  Integer copies only.
inline sycl::event wait_and_copy_i32_from_mapped_unless_b70(sycl::queue& q, const uint32_t* flag, uint32_t value,
                                                            const uint32_t* skip, int32_t* dst, const int32_t* src, int64_t n) {
    constexpr int WG = 256;
    const bool vec = detail::aligned(dst, 16) && detail::aligned(src, 16);
    return q.parallel_for(sycl::nd_range<1>(WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        int skipped = 0;
        if (it.get_local_id(0) == 0) skipped = *reinterpret_cast<const volatile uint32_t*>(skip) == value ? 1 : 0;
        if (sycl::group_broadcast(it.get_group(), skipped) != 0) return;
        detail::wait_flag_ge_group(it, flag, value);
        if (n <= 0) return;
        const int64_t t = (int64_t) it.get_local_id(0);
        int64_t done = 0;
        if (vec) {
            const int64_t n4 = n / 4;
            for (int64_t i = t; i < n4; i += WG)
                reinterpret_cast<i32x4*>(dst)[i] = reinterpret_cast<const volatile i32x4*>(src)[i];
            done = n4 * 4;
        }
        for (int64_t i = done + t; i < n; i += WG) dst[i] = reinterpret_cast<const volatile int32_t*>(src)[i];
    });
}


}  // namespace own::decode_ops_b70
