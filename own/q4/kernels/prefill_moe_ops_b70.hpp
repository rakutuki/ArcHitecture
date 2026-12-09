// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/prefill_moe_ops_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/prefill_moe_ops_b70.hpp - ArcHitecture M5-1: the prefill MoE glue kernels and the GDN conv / gates for
// the Arc Pro B70 (Xe2).  Header only (SYCL 2020).  Every kernel computes each output element with the same
// expression, in the same order, as the engine's kernel in src/prefill/kernels.cpp (moe_combine, gather_rows16,
// gather_rows, scatter_rows, swiglu_interleaved, swiglu_pair, Gdn::gates, Gdn::conv), so the results are the same bits;
// what changes is the memory traffic:
//   moe_combine        slot / w / denom(sg) of a token once per work-group (L1 broadcast), float4 rows
//   gather / scatter   one index load per row, 16-byte vectors
//   swiglu_*           (g, u) as one float2, four elements per work-item in the pair form
//   gdn_conv           the q/k heads' conv outputs stay in registers for the L2 norm: one global write, no read back
// None of the kernels reads a value measured on one card: sizes follow from the arguments; the work-group is 256 (the
// conv: S = 128 as the engine's), sub-group 16 / 32 as the engine's reductions need.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "../../kernels/b70_float_bits.hpp"

namespace own::prefill_moe_ops_b70 {

constexpr int kWg = 256;
constexpr int kS = 128;          // a GDN head's width
constexpr int kConvTile = 64;    // tokens per conv work-group (the engine's CONV_TILE)
constexpr int kSub = 32;         // tokens per register tile of the fused conv

inline float sigm(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }
inline uint16_t hf_sat(float f) {
    return archi::kernels::f16_from_f32(sycl::isnan(f) ? f : sycl::fmin(sycl::fmax(f, -65504.0f), 65504.0f));
}
inline float warp_sum(const sycl::sub_group& sg, float v) {
    for (int o = 16; o > 0; o >>= 1) v += sycl::permute_group_by_xor(sg, v, o);
    return v;
}
inline bool aligned(const void* p, size_t a) { return (reinterpret_cast<uintptr_t>(p) & (a - 1)) == 0; }
inline size_t round_up(size_t n, size_t m) { return (n + m - 1) / m * m; }

// ------------------------------------------------------------------------------------------------------- moe_combine
// bo[t, :] = sum_k w[t, k] * Dm[slot[t, k], :]  (fma chain k = 0..7 from 0)  +  shared[t, :] * sigmoid(sg[t])
inline void moe_combine_b70(sycl::queue& q, const float* Dm, const int32_t* slot, const float* w, const float* shared,
                            const float* sg, float* bo, int64_t T, int64_t N = 2048) {
    if (T <= 0) return;
    const bool vec = N % 4 == 0 && aligned(Dm, 16) && aligned(shared, 16) && aligned(bo, 16);
    const int64_t N4 = N / 4;
    // 1 WG (256 work-items) per token, no SLM, no group_barrier: slot[t*8..+7], w[t*8..+7], sg[t] hit L1 broadcast.
    q.parallel_for(sycl::nd_range<1>((size_t) T * (size_t) kWg, (size_t) kWg), [=](sycl::nd_item<1> it) {
        const int64_t t = (int64_t) it.get_group(0);
        const int lid = (int) it.get_local_id(0);
        // Legacy moe_combine computes `s + shared[i] * (1 / (1 + exp(-sg[t])))`, which LLVM folds into
        // `s + shared[i] / (1 + exp(-sg[t]))` (direct FDiv + FAdd, no reciprocal-mul/FMA rounding shift).
        // Hoist `denom` once per token while keeping exact `a + shared / denom` arithmetic for 0-ULP parity.
        const float denom = 1.0f + sycl::exp(-sg[t]);
        int64_t row[8];
        float wk[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            row[k] = (int64_t) slot[t * 8 + k] * N;
            wk[k] = w[t * 8 + k];
        }
        if (vec) {
            const sycl::float4* D4 = reinterpret_cast<const sycl::float4*>(Dm);
            const sycl::float4* sh4 = reinterpret_cast<const sycl::float4*>(shared);
            sycl::float4* bo4 = reinterpret_cast<sycl::float4*>(bo);
            for (int64_t d4 = lid; d4 < N4; d4 += kWg) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const sycl::float4 v = D4[row[k] / 4 + d4];
                    a0 = sycl::fma(wk[k], v.x(), a0);
                    a1 = sycl::fma(wk[k], v.y(), a1);
                    a2 = sycl::fma(wk[k], v.z(), a2);
                    a3 = sycl::fma(wk[k], v.w(), a3);
                }
                const sycl::float4 s = sh4[t * N4 + d4];
                bo4[t * N4 + d4] = sycl::float4(a0 + s.x() / denom, a1 + s.y() / denom,
                                                a2 + s.z() / denom, a3 + s.w() / denom);
            }
        } else {
            for (int64_t d = lid; d < N; d += kWg) {
                float a = 0.0f;
                for (int k = 0; k < 8; ++k) a = sycl::fma(wk[k], Dm[row[k] + d], a);
                bo[t * N + d] = a + shared[t * N + d] / denom;
            }
        }
    });
}

// ------------------------------------------------------------------------------------------------------ gather/scatter
// dst[r, :] = x[src[r], :] for n rows of `width` 16-bit values
inline void gather_rows16_b70(sycl::queue& q, const uint16_t* x16, const int32_t* src, uint16_t* dst16, int64_t n,
                              int64_t width) {
    if (n <= 0) return;
    const bool vec = width % 8 == 0 && aligned(x16, 16) && aligned(dst16, 16);
    const int64_t per = width / 8;
    q.parallel_for(sycl::nd_range<1>((size_t) n * kWg, kWg), [=](sycl::nd_item<1> it) {
        const int64_t r = (int64_t) it.get_group(0);
        const int lid = (int) it.get_local_id(0);
        const int64_t s = src[r];
        if (vec) {
            const sycl::uint4* x = reinterpret_cast<const sycl::uint4*>(x16);
            sycl::uint4* d = reinterpret_cast<sycl::uint4*>(dst16);
            for (int64_t j = lid; j < per; j += kWg) d[r * per + j] = x[s * per + j];
        } else {
            for (int64_t j = lid; j < width; j += kWg) dst16[r * width + j] = x16[s * width + j];
        }
    });
}

// dst[r, :] = x[src[r], :] for n rows of `width` floats
inline void gather_rows_b70(sycl::queue& q, const float* x, const int32_t* src, float* dst, int64_t n, int64_t width) {
    if (n <= 0) return;
    const bool vec = width % 4 == 0 && aligned(x, 16) && aligned(dst, 16);
    const int64_t w4 = width / 4;
    q.parallel_for(sycl::nd_range<1>((size_t) n * kWg, kWg), [=](sycl::nd_item<1> it) {
        const int64_t r = (int64_t) it.get_group(0);
        const int lid = (int) it.get_local_id(0);
        const int64_t s = src[r];
        if (vec) {
            const sycl::float4* x4 = reinterpret_cast<const sycl::float4*>(x);
            sycl::float4* d4 = reinterpret_cast<sycl::float4*>(dst);
            for (int64_t j = lid; j < w4; j += kWg) d4[r * w4 + j] = x4[s * w4 + j];
        } else {
            for (int64_t j = lid; j < width; j += kWg) dst[r * width + j] = x[s * width + j];
        }
    });
}

// dst[dst_row[r], :] = src[r, :] for n rows of `width` floats
inline void scatter_rows_b70(sycl::queue& q, const float* src, const int32_t* dst_row, float* dst, int64_t n,
                             int64_t width) {
    if (n <= 0) return;
    const bool vec = width % 4 == 0 && aligned(src, 16) && aligned(dst, 16);
    const int64_t w4 = width / 4;
    q.parallel_for(sycl::nd_range<1>((size_t) n * kWg, kWg), [=](sycl::nd_item<1> it) {
        const int64_t r = (int64_t) it.get_group(0);
        const int lid = (int) it.get_local_id(0);
        const int64_t d = dst_row[r];
        if (vec) {
            const sycl::float4* s4 = reinterpret_cast<const sycl::float4*>(src);
            sycl::float4* d4 = reinterpret_cast<sycl::float4*>(dst);
            for (int64_t j = lid; j < w4; j += kWg) d4[d * w4 + j] = s4[r * w4 + j];
        } else {
            for (int64_t j = lid; j < width; j += kWg) dst[d * width + j] = src[r * width + j];
        }
    });
}

// ----------------------------------------------------------------------------------------------------------- SwiGLU
// h16[r, k] = f16sat(silu(gu[r, 2k]) * gu[r, 2k + 1]) for n rows of 512 (the (g, u) pair is 8 contiguous bytes)
inline void swiglu_interleaved_b70(sycl::queue& q, const float* gu, uint16_t* h16, int64_t n_rows) {
    if (n_rows <= 0) return;
    const int64_t n = n_rows * 512;
    const bool vec = aligned(gu, 8);
    q.parallel_for(sycl::nd_range<1>(round_up((size_t) n, kWg), kWg), [=](sycl::nd_item<1> it) {
        const int64_t i = (int64_t) it.get_global_id(0);
        if (i >= n) return;
        float g, u;
        if (vec) {
            const sycl::float2 p = reinterpret_cast<const sycl::float2*>(gu)[i];
            g = p.x();
            u = p.y();
        } else {
            g = gu[2 * i];
            u = gu[2 * i + 1];
        }
        h16[i] = hf_sat(g / (1.0f + sycl::exp(-g)) * u);
    });
}

// h16[i] = f16sat(silu(g[i]) * u[i]) for i < n * width
inline void swiglu_pair_b70(sycl::queue& q, const float* g, const float* u, uint16_t* h16, int64_t n, int64_t width) {
    if (n <= 0) return;
    const int64_t total = n * width;
    const bool vec = width % 4 == 0 && aligned(g, 16) && aligned(u, 16) && aligned(h16, 8);
    if (vec) {
        const int64_t n4 = total / 4;
        q.parallel_for(sycl::nd_range<1>(round_up((size_t) n4, kWg), kWg), [=](sycl::nd_item<1> it) {
            const int64_t i = (int64_t) it.get_global_id(0);
            if (i >= n4) return;
            const sycl::float4 a = reinterpret_cast<const sycl::float4*>(g)[i];
            const sycl::float4 b = reinterpret_cast<const sycl::float4*>(u)[i];
            const uint64_t r0 = hf_sat(a.x() / (1.0f + sycl::exp(-a.x())) * b.x());
            const uint64_t r1 = hf_sat(a.y() / (1.0f + sycl::exp(-a.y())) * b.y());
            const uint64_t r2 = hf_sat(a.z() / (1.0f + sycl::exp(-a.z())) * b.z());
            const uint64_t r3 = hf_sat(a.w() / (1.0f + sycl::exp(-a.w())) * b.w());
            reinterpret_cast<uint64_t*>(h16)[i] = r0 | (r1 << 16) | (r2 << 32) | (r3 << 48);
        });
    } else {
        q.parallel_for(sycl::nd_range<1>(round_up((size_t) total, kWg), kWg), [=](sycl::nd_item<1> it) {
            const int64_t i = (int64_t) it.get_global_id(0);
            if (i >= total) return;
            const float a = g[i];
            h16[i] = hf_sat(a / (1.0f + sycl::exp(-a)) * u[i]);
        });
    }
}

// ------------------------------------------------------------------------------------------------------------- GDN
inline void gdn_gates_b70(sycl::queue& q, const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta,
                          int64_t T, int64_t HV = 32) {
    if (T <= 0) return;
    if (HV == 32) {
        // 4 tokens x 32 heads = 128 work-items/WG (8 sub-groups of 16): no 64-bit division
        const size_t groups = (size_t) ((T + 3) / 4);
        q.parallel_for(sycl::nd_range<1>(groups * 128, 128), [=](sycl::nd_item<1> it) {
            const int lid = (int) it.get_local_id(0);
            const int h = lid % 32;
            const int64_t t = (int64_t) it.get_group(0) * 4 + (int64_t) (lid / 32);
            if (t >= T) return;
            const int64_t i = t * 32 + h;
            const float v = ab[t * 64 + h] + dt[h];
            gate[i] = (v > 20.0f ? v : sycl::log1p(sycl::exp(v))) * ssm_a[h];
            beta[i] = sigm(ab[t * 64 + 32 + h]);
        });
        return;
    }
    const int64_t n = T * HV;
    q.parallel_for(sycl::nd_range<1>(round_up((size_t) n, kWg), kWg), [=](sycl::nd_item<1> it) {
        const int64_t i = (int64_t) it.get_global_id(0);
        if (i >= n) return;
        const int64_t t = i / HV, h = i % HV;
        const float v = ab[t * 2 * HV + h] + dt[h];
        gate[i] = (v > 20.0f ? v : sycl::log1p(sycl::exp(v))) * ssm_a[h];
        beta[i] = sigm(ab[t * 2 * HV + HV + h]);
    });
}

// The 4-tap causal conv + SiLU over the chunk (hist [C][3] in, the chunk's last three inputs out), then the L2 norm of
// the q and k heads of every token.  `serial` (ARCHI_GDN_CONV_SERIAL) and `fused` (ARCHI_GDN_CONVL2) are the engine's
// switches; all four paths are the engine's arithmetic.
template <int HK, int HV>
inline void gdn_conv_b70(sycl::queue& q, float* hist, const float* qkv, const float* w, float* h, int64_t T, float eps,
                         bool serial, bool fused) {
    constexpr int C = 2 * HK * kS + HV * kS;
    if (T <= 0) return;
    // the L2 norm of the 2 HK q/k heads per token (the engine's separate norm kernel)
    auto norm_pass = [&]() {
        q.submit([&](sycl::handler& hd) {
            sycl::local_accessor<float, 1> part(sycl::range<1>(4), hd);
            hd.parallel_for(sycl::nd_range<2>({(size_t) T, (size_t) 2 * HK * kS}, {1, (size_t) kS}),
                            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
                const sycl::sub_group sg = it.get_sub_group();
                const int64_t t = (int64_t) it.get_group(0);
                const int head = (int) it.get_group(1), tid = (int) it.get_local_id(1);
                float* x = h + t * C + (int64_t) head * kS;
                const float v = x[tid];
                const float sq = warp_sum(sg, v * v);
                if ((tid & 31) == 0) part[tid >> 5] = sq;
                sycl::group_barrier(it.get_group());
                const float ss = part[0] + part[1] + part[2] + part[3];
                x[tid] = v * sycl::rsqrt(ss + eps);
            });
        });
    };
    // history <- the last three inputs of the chunk (after the conv kernels, which read the old history)
    auto hist_pass = [&]() {
        q.parallel_for(sycl::nd_range<1>(round_up((size_t) C, kWg), kWg), [=](sycl::nd_item<1> it) {
            const int c = (int) it.get_global_id(0);
            if (c >= C) return;
            float v[3];
            for (int k = 0; k < 3; ++k) {
                const int64_t t = T - 3 + k;
                v[k] = t >= 0 ? qkv[t * C + c] : hist[c * 3 + (int) (t + 3)];
            }
            float* hc = hist + (size_t) c * 3;
            hc[0] = v[0];
            hc[1] = v[1];
            hc[2] = v[2];
        });
    };

    if (serial || T <= kConvTile) {
        // one work-item per channel walks the chunk
        q.parallel_for(sycl::nd_range<1>(round_up((size_t) C, kWg), kWg), [=](sycl::nd_item<1> it) {
            const int c = (int) it.get_global_id(0);
            if (c >= C) return;
            float v0 = hist[(ptrdiff_t) c * 3], v1 = hist[(ptrdiff_t) c * 3 + 1], v2 = hist[(ptrdiff_t) c * 3 + 2];
            const float w0 = w[(ptrdiff_t) c * 4], w1 = w[(ptrdiff_t) c * 4 + 1], w2 = w[(ptrdiff_t) c * 4 + 2],
                        w3 = w[(ptrdiff_t) c * 4 + 3];
            for (int64_t t = 0; t < T; ++t) {
                const float x = qkv[t * C + c];
                const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
                h[t * C + c] = s / (1.0f + sycl::exp(-s));
                v0 = v1; v1 = v2; v2 = x;
            }
            hist[(ptrdiff_t) c * 3] = v0; hist[(ptrdiff_t) c * 3 + 1] = v1; hist[(ptrdiff_t) c * 3 + 2] = v2;
        });
        norm_pass();
        return;
    }

    const size_t tiles = (size_t) ((T + kConvTile - 1) / kConvTile);
    if (fused) {
        // a work-group is one head's S channels of one tile.  v channels: the conv value is stored once.  q/k channels:
        // 32 tokens at a time the conv values wait in registers, the sub-group sums of their squares go to SLM
        // (part[token * 4 + sub-group], one slot per token of the tile, so one barrier per sub-tile and no reuse), and the
        // normalised value is stored once - the engine's order of sums: four partials added left to right, then
        // v * rsqrt(ss + eps) on the stored (FP32) conv value.
        q.submit([&](sycl::handler& hd) {
            sycl::local_accessor<float, 1> part(sycl::range<1>((size_t) 4 * kConvTile), hd);
            hd.parallel_for(sycl::nd_range<2>({tiles, (size_t) C}, {1, (size_t) kS}),
                            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
                const sycl::sub_group sg = it.get_sub_group();
                const int c = (int) it.get_global_id(1), tid = (int) it.get_local_id(1);
                const int64_t t0 = (int64_t) it.get_group(0) * kConvTile;
                const int64_t t1 = t0 + kConvTile < T ? t0 + kConvTile : T;
                auto input = [&](int64_t t) -> float { return t >= 0 ? qkv[t * C + c] : hist[c * 3 + (int) (t + 3)]; };
                float v0 = input(t0 - 3), v1 = input(t0 - 2), v2 = input(t0 - 1);
                const float* wc = w + (size_t) c * 4;
                const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
                if ((int) it.get_group(1) >= 2 * HK) {   // the v channels: no norm (the whole group)
                    for (int64_t t = t0; t < t1; ++t) {
                        const float x = qkv[t * C + c];
                        const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
                        h[t * C + c] = s / (1.0f + sycl::exp(-s));
                        v0 = v1; v1 = v2; v2 = x;
                    }
                    return;
                }
                for (int64_t ts = t0; ts < t1; ts += kSub) {   // uniform over the group
                    const int n = (int) (t1 - ts < kSub ? t1 - ts : kSub);
                    float buf[kSub];
#pragma unroll
                    for (int k = 0; k < kSub; ++k) {
                        if (k < n) {
                            const float x = qkv[(ts + k) * C + c];
                            const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
                            buf[k] = s / (1.0f + sycl::exp(-s));
                            v0 = v1; v1 = v2; v2 = x;
                        } else {
                            buf[k] = 0.0f;
                        }
                    }
                    const int64_t base = ts - t0;
#pragma unroll
                    for (int k = 0; k < kSub; ++k) {
                        if (k < n) {
                            const float sq = warp_sum(sg, buf[k] * buf[k]);
                            if ((tid & 31) == 0) part[(base + k) * 4 + (tid >> 5)] = sq;
                        }
                    }
                    sycl::group_barrier(it.get_group());
#pragma unroll
                    for (int k = 0; k < kSub; ++k) {
                        if (k < n) {
                            const int64_t o = (base + k) * 4;
                            const float ss = part[o] + part[o + 1] + part[o + 2] + part[o + 3];
                            h[(ts + k) * C + c] = buf[k] * sycl::rsqrt(ss + eps);
                        }
                    }
                }
            });
        });
        hist_pass();
        return;
    }

    // not fused: the conv per tile, the history, then the norm kernel
    q.parallel_for(sycl::nd_range<2>({tiles, round_up((size_t) C, kWg)}, {1, kWg}), [=](sycl::nd_item<2> it) {
        const int c = (int) it.get_global_id(1);
        if (c >= C) return;
        const int64_t t0 = (int64_t) it.get_group(0) * kConvTile;
        const int64_t t1 = t0 + kConvTile < T ? t0 + kConvTile : T;
        auto input = [&](int64_t t) -> float { return t >= 0 ? qkv[t * C + c] : hist[c * 3 + (int) (t + 3)]; };
        float v0 = input(t0 - 3), v1 = input(t0 - 2), v2 = input(t0 - 1);
        const float w0 = w[(ptrdiff_t) c * 4], w1 = w[(ptrdiff_t) c * 4 + 1], w2 = w[(ptrdiff_t) c * 4 + 2],
                    w3 = w[(ptrdiff_t) c * 4 + 3];
        for (int64_t t = t0; t < t1; ++t) {
            const float x = qkv[t * C + c];
            const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
            h[t * C + c] = s / (1.0f + sycl::exp(-s));
            v0 = v1; v1 = v2; v2 = x;
        }
    });
    hist_pass();
    norm_pass();
}

}  // namespace own::prefill_moe_ops_b70
