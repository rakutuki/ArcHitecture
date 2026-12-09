// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/fused_gr_ops_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/fused_gr_ops_b70.hpp - ArcHitecture Phase 16 Track K1: the remaining SYCL device kernels of
// src/kernels/xe/fused_gr.cpp: the Q8_0 quantizer of BF16 values (one sub-group a block) and the single-token BF16 gated
// residual read (two kernels: the down projection with the norm in local memory, then the up projection with the epilogue).
// Header only (SYCL 2020).  Work-group shapes and reduction orders are the engine's (and the CUDA kernels'): a warp is a
// sub-group of 32, the sums of squares reduce by sub-group and then over the eight partials in order, rsqrt is SYCL's, the
// explicit fma calls stay fused.  OWN=1 and the verbatim m16_legacy bodies (m16_xe_legacy_fused_gr.cpp) give the same bits
// (0-ULP).  Every function only submits and returns its event.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace own::fused_gr_ops_b70 {

// fused_gr.hpp's FusedGrArgs for the single-token BF16 read, without the engine's header
struct ReadArgs {
    const float* R = nullptr;          // (hc, n_embd), read by `down`; `up` updates it in place when apply
    float* R_out = nullptr;            // == R for the in-place update
    bool apply = false;                // fold the previous half's gr_write
    const float* bo_prev = nullptr;    // that half's block output, n_embd
    const float* inj_prev = nullptr;   // that half's injection, hc
    const float* w_norm = nullptr;     // (hc * n_embd) f32
    const uint16_t* w_down = nullptr;  // bf16 [hc_lr][hc*n_embd]
    const uint16_t* w_up = nullptr;    // bf16 [hc*n_embd][hc_lr]
    const uint16_t* w_inject = nullptr;// bf16 [hc][hc*n_embd], or null (the final mixer)
    float eps = 1e-6f;
    float* lo = nullptr;               // workspace, hc_lr floats
    float* rs = nullptr;               // workspace, hc floats
    float* inject_out = nullptr;       // hc floats (when w_inject)
    float* mixed = nullptr;            // n_embd
};

namespace detail {

constexpr int N = 2048;         // n_embd
constexpr int HC = 4;           // streams
constexpr int D = N * HC;       // 8192
constexpr int LR = 256;         // hc_lr
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int WARP = 32;
constexpr int DOWN_BLOCKS = LR / WARPS;          // 32 groups of 8 rows; one more for the inject rows
constexpr int UP_COLS = 32;                      // columns d per `up` group (x 4 streams = 128 rows)
constexpr int UP_BLOCKS = N / UP_COLS;           // 64
static_assert(N == 2048 && D == 8192 && LR == 256 && DOWN_BLOCKS == 32 && UP_BLOCKS == 64, "Qwen4-35B-A3B hc geometry");
static_assert(LR / 8 == WARP, "an up row is one 8-wide chunk a lane (the `lane < LR / 8 - 32` tail is empty)");

using float4 = sycl::float4;
using uint4 = sycl::uint4;

inline float warp_sum(const sycl::sub_group& sg, float v) {
    for (int o = 16; o > 0; o >>= 1) v += sycl::permute_group_by_xor(sg, v, o);
    return v;
}
inline float sigmoidf_(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }

// 8 bf16 packed in a uint4 against 8 floats.
inline float dot8(const uint4 w, const float* x) {
    float acc = 0.0f;
    const uint32_t v[4] = {w.x(), w.y(), w.z(), w.w()};
    for (int j = 0; j < 4; ++j) {
        acc = sycl::fma(sycl::bit_cast<float>(v[j] << 16), x[2 * j], acc);
        acc = sycl::fma(sycl::bit_cast<float>(v[j] & 0xffff0000u), x[2 * j + 1], acc);
    }
    return acc;
}
inline float4 load4(const float* p) { return *reinterpret_cast<const float4*>(p); }
inline uint4 load_u4(const uint16_t* p, size_t chunk) { return reinterpret_cast<const uint4*>(p)[chunk]; }

// Step 1: R' = R (+ the folded previous write), xn = R' * w_norm, per-stream sums of squares reduced by sub-group then over
// the eight partials in order, rs = rsqrt(ss/N + eps).
template <class XnStore, class RsStore>
inline void norm_step(const sycl::nd_item<1>& it, const ReadArgs& a, float* xn, const sycl::local_accessor<float, 1>& part,
                      const sycl::local_accessor<float, 1>& s_rs, XnStore, RsStore write_rs) {
    const sycl::sub_group sg = it.get_sub_group();
    const int t = (int) it.get_local_id(0), lane = (int) sg.get_local_linear_id(), warp = (int) sg.get_group_linear_id();
    float gw[HC];
    for (int c = 0; c < HC; ++c) gw[c] = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    float ss[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = t * 4; i < D; i += THREADS * 4) {
        const int c = i / N, d = i - c * N;
        float4 r = load4(a.R + i);
        if (a.apply) {
            const float4 b = load4(a.bo_prev + d);
            r.x() = sycl::fma(b.x(), gw[c], r.x()); r.y() = sycl::fma(b.y(), gw[c], r.y());
            r.z() = sycl::fma(b.z(), gw[c], r.z()); r.w() = sycl::fma(b.w(), gw[c], r.w());
        }
        const float4 g = load4(a.w_norm + i);
        const float sq = r.x() * r.x() + r.y() * r.y() + r.z() * r.z() + r.w() * r.w();
        for (int cc = 0; cc < HC; ++cc) if (cc == c) ss[cc] += sq;
        xn[i] = r.x() * g.x(); xn[i + 1] = r.y() * g.y(); xn[i + 2] = r.z() * g.z(); xn[i + 3] = r.w() * g.w();
    }
    for (int c = 0; c < HC; ++c) {
        const float v = warp_sum(sg, ss[c]);
        if (lane == 0) part[warp * HC + c] = v;
    }
    sycl::group_barrier(it.get_group());
    if (t < HC) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w * HC + t];
        s_rs[t] = sycl::rsqrt(s / (float) N + a.eps);
        write_rs(t, (float) s_rs[t]);
    }
    sycl::group_barrier(it.get_group());
    for (int i = t; i < D; i += THREADS) xn[i] *= s_rs[i / N];
}

}  // namespace detail

// one sub-group a Q8_0 block: lane i takes value i, the block's max |x| by a butterfly
inline sycl::event fused_gr_quantize_q8_0_b70(sycl::queue& q, const uint16_t* src, uint8_t* dst, int64_t nb) {
    constexpr int WARP = detail::WARP;
    return q.parallel_for(sycl::nd_range<1>((size_t) nb * WARP, WARP),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int64_t b = (int64_t) it.get_group(0);
        const int i = (int) sg.get_local_linear_id();
        const float x = sycl::bit_cast<float>((uint32_t) src[b * 32 + i] << 16);
        float amax = sycl::fabs(x);
        for (int o = 16; o > 0; o >>= 1) amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, o));
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        uint8_t* blk = dst + b * 34;
        blk[2 + i] = (uint8_t) (int8_t) sycl::round(x * id);
        if (i == 0) {
            const sycl::half h = (sycl::half) d;
            const uint16_t hb = sycl::bit_cast<uint16_t>(h);
            blk[0] = (uint8_t) (hb & 0xff);
            blk[1] = (uint8_t) (hb >> 8);
        }
    });
}

// the single-token BF16 read: the down projection (and the inject rows in one extra group), then the up projection with the
// gated epilogue; returns the up kernel's event
inline sycl::event fused_gr_read_b70(sycl::queue& q, const ReadArgs& a) {
    using namespace detail;
    const ReadArgs args = a;
    // the down projection (and the inject rows in one extra group), with the norm computed into local memory
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> xn(sycl::range<1>(D), h);
        sycl::local_accessor<float, 1> part(sycl::range<1>(WARPS * HC), h);
        sycl::local_accessor<float, 1> s_rs(sycl::range<1>(HC), h);
        h.parallel_for(sycl::nd_range<1>((size_t) (DOWN_BLOCKS + 1) * THREADS, THREADS), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id(), warp = (int) sg.get_group_linear_id();
            const bool first = it.get_group(0) == 0;
            float* xnp = &xn[0];
            norm_step(it, args, xnp, part, s_rs, 0, [&](int t, float v) { if (first) args.rs[t] = v; });
            sycl::group_barrier(it.get_group());
            // one sub-group per output row: 8192 bf16 = 1024 chunks of 8, 32 per lane
            const bool inject_block = (int) it.get_group(0) == DOWN_BLOCKS;
            const int row = inject_block ? warp : (int) it.get_group(0) * WARPS + warp;
            if (inject_block && (args.w_inject == nullptr || warp >= HC)) return;
            const uint16_t* wrow = (inject_block ? args.w_inject : args.w_down) + (size_t) row * D;
            float acc = 0.0f;
            for (int j = lane; j < D / 8; j += 32) {
                float xv[8];
                for (int e2 = 0; e2 < 8; ++e2) xv[e2] = xn[j * 8 + e2];
                acc += dot8(load_u4(wrow, (size_t) j), xv);
            }
            acc = warp_sum(sg, acc);
            if (lane != 0) return;
            if (inject_block) {
                args.inject_out[row] = acc;
            } else {
                const float x = acc / (float) HC;
                args.lo[row] = x / (1.0f + sycl::exp(-x));
            }
        });
    });
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> lo(sycl::range<1>(LR), h);
        sycl::local_accessor<float, 1> g(sycl::range<1>(HC * UP_COLS), h);
        h.parallel_for(sycl::nd_range<1>((size_t) UP_BLOCKS * THREADS, THREADS), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int t = (int) it.get_local_id(0), lane = (int) sg.get_local_linear_id(), warp = (int) sg.get_group_linear_id();
            const int d0 = (int) it.get_group(0) * UP_COLS;
            for (int k = t; k < LR; k += THREADS) lo[k] = args.lo[k];
            sycl::group_barrier(it.get_group());
            // 128 rows (4 streams x 32 columns), 16 per sub-group: 256 bf16 = 32 chunks of 8.
            for (int r = warp; r < HC * UP_COLS; r += WARPS) {
                const int c = r / UP_COLS, dd = r - c * UP_COLS, i = c * N + d0 + dd;
                const uint16_t* wrow = args.w_up + (size_t) i * LR;
                float xa[8];
                for (int e2 = 0; e2 < 8; ++e2) xa[e2] = lo[lane * 8 + e2];
                float acc = dot8(load_u4(wrow, (size_t) lane), xa);
                if (lane < LR / 8 - 32) {
                    for (int e2 = 0; e2 < 8; ++e2) xa[e2] = lo[(32 + lane) * 8 + e2];
                    acc += dot8(load_u4(wrow, (size_t) (32 + lane)), xa);
                }
                acc = warp_sum(sg, acc);
                if (lane == 0) {
                    float rv = args.R[i];
                    if (args.apply) {
                        rv = sycl::fma(args.bo_prev[d0 + dd], 2.0f * sigmoidf_(args.inj_prev[c] / (float) HC), rv);
                        args.R_out[i] = rv;                       // this group owns column d0+dd of every stream
                    }
                    const float x = rv * args.w_norm[i] * args.rs[c];
                    g[c * UP_COLS + dd] = x * sigmoidf_(acc);
                }
            }
            sycl::group_barrier(it.get_group());
            if (t < UP_COLS) {
                float s = 0.0f;
                for (int c = 0; c < HC; ++c) s += g[c * UP_COLS + t];
                args.mixed[d0 + t] = s / (float) HC;
            }
        });
    });
}

}  // namespace own::fused_gr_ops_b70
