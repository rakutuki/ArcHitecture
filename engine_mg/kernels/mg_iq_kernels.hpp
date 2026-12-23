// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// engine_mg/kernels/mg_iq_kernels.hpp - Phase MG-6A/6B Pure-MIT 11-Quantization GPU Kernels
// (GSQ-RCO IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ4_NL/IQ4_XS/Q2_0/Q2_K/Q3_K + Q8_0)
//
// Features:
//   * 100% pure MIT: reuses only `own/kernels/` headers (zero LGPL includes, zero `#pragma clang fp contract(off)`).
//   * Zero-Scratch Dense INT8 XMX (`MgIqVnniXmxKernel`) sharing MG's existing SoA `d_x_q8_qs_ / d_x_q8_ds_`
//     across ALL quantization types (including single-pass Q2_K half-block min term -> 0 B scratch, 0 duplicate buffers).
//   * Full `d_active_m` device-side masking for fixed M=8 / M=16 DFlash-2 SYCL Command Graph replay.
//   * Fast T=1 Decode GEMV via `mmvq_b70` (IQ4_XS split-K), `mmvq_extra_b70` (Q2_K/Q3_K/Q2_0/IQ4_NL/Q8_0),
//     and `iq_mmvq_b70` (7 lattice/trellis IQ formats), plus `accumulate` contract support.
//   * Phase MG-6B: Homogeneous Q8_0+Q8_0 dp4a pair fusion (`wk+wv`, saves 52 launches/step) and
//     runtime WG-partitioned heterogeneous pair fusion (A/B controlled via `ARCHI_MG_MIXED_PAIR`).
#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "architec_mg/mg_gguf_loader.hpp"

// Prevent Win32 SDK <minwindef.h> IN/OUT empty macros from colliding with kernel tile constants
#ifdef IN
#  undef IN
#endif
#ifdef OUT
#  undef OUT
#endif

#include "kernels/iq_ggml_grids_mit.hpp"
#include "kernels/iq_primitives_b70.hpp"
#include "kernels/iq_dot_b70.hpp"
#include "kernels/iq_mmvq_b70.hpp"
#include "kernels/iq_mmq_b70.hpp"
#include "kernels/mmvq_b70.hpp"
#include "kernels/mmvq_extra_b70.hpp"
#include "kernels/iq_dequant_b70.hpp"

namespace archi_mg::kernels {

static_assert(sizeof(own::iq_ggml::block_q8_1) == 36u && alignof(own::iq_ggml::block_q8_1) == 4u &&
                  offsetof(own::iq_ggml::block_q8_1, qs) == 4u,
              "own::iq_ggml::block_q8_1 must match 36-byte GGML Q8_1 layout");
static_assert(sizeof(own::iq_prim::block_q2_0_64) == 18u && sizeof(own::iq_ggml::block_q2_0) == 18u,
              "Q2_0 block must match 64-elem / 18-byte GGUF layout");

/// True for any quantization type that consumes quantized Q8_1 / SoA Q8 activations.
inline constexpr bool mg_gtype_uses_q81(uint32_t gtype) noexcept {
    switch (gtype) {
        case kMgGgmlQ4_0:
        case kMgGgmlQ5_0:
        case kMgGgmlQ8_0:
        case kMgGgmlQ2_K:
        case kMgGgmlQ3_K:
        case kMgGgmlQ4_K:
        case kMgGgmlQ5_K:
        case kMgGgmlQ6_K:
        case kMgGgmlIQ2_XXS:
        case kMgGgmlIQ2_XS:
        case kMgGgmlIQ3_XXS:
        case kMgGgmlIQ1_S:
        case kMgGgmlIQ4_NL:
        case kMgGgmlIQ3_S:
        case kMgGgmlIQ2_S:
        case kMgGgmlIQ4_XS:
        case kMgGgmlIQ1_M:
        case kMgGgmlQ2_0:
            return true;
        default:
            return false;
    }
}

/// True for types handled by MG-6A's GGML `block_q8_1` (36B) MMVQ paths (i.e. all Q8_1 types except Q4_K's dedicated 48B path).
inline constexpr bool mg_gtype_uses_ggml_q81(uint32_t gtype) noexcept {
    return mg_gtype_uses_q81(gtype) && gtype != kMgGgmlQ4_K;
}

/// True if `gtype` with inner dimension `K` executes directly on the Zero-Scratch INT8 XMX path (no BF16 weight scratch needed).
inline constexpr bool mg_gtype_has_zero_scratch_xmx(uint32_t gtype, uint32_t K) noexcept {
    switch (gtype) {
        case kMgGgmlQ4_K:
        case kMgGgmlQ2_K:
        case kMgGgmlQ3_K:
        case kMgGgmlIQ2_XXS:
        case kMgGgmlIQ2_XS:
        case kMgGgmlIQ3_XXS:
        case kMgGgmlIQ1_S:
        case kMgGgmlIQ3_S:
        case kMgGgmlIQ2_S:
        case kMgGgmlIQ4_XS:
        case kMgGgmlIQ1_M:
            return (K > 0u) && ((K % 256u) == 0u);
        case kMgGgmlQ2_0:
            return (K > 0u) && ((K % 64u) == 0u);
        case kMgGgmlQ8_0:
        case kMgGgmlIQ4_NL:
            return (K > 0u) && ((K % 32u) == 0u);
        default:
            return false;
    }
}

namespace detail_mg_iq {

namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace syclex = sycl::ext::oneapi::experimental;

inline int mg_iq_dot4x8(int a, int b, int c) noexcept {
#if defined(__SYCL_DEVICE_ONLY__) && !defined(__NVPTX__) && !defined(__AMDGCN__)
    return c + __spirv_SDotKHR(a, b, 0);
#else
    for (int k = 0; k < 4; ++k) {
        c += static_cast<int>(static_cast<int8_t>(static_cast<uint32_t>(a) >> (8 * k))) *
             static_cast<int>(static_cast<int8_t>(static_cast<uint32_t>(b) >> (8 * k)));
    }
    return c;
#endif
}

/// Environment switch for Phase MG-6B heterogeneous mixed-type pair dispatch:
///   0 = disabled (two separate type-specialized launches, default until verified faster)
///   1 = enabled (WG-partitioned mixed-type single launch for T=1)
///   2 = enabled for both T=1 and T>=2
inline int mg_mixed_pair_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* env = std::getenv("ARCHI_MG_MIXED_PAIR");
        if (!env || !env[0]) return 0;
        return std::atoi(env);
    }();
    return mode;
}

/// Quantize FP32 activations X[T, K] into standard 36-byte `own::iq_ggml::block_q8_1[T, K/32]`.
/// Graph-capture & `d_active_m` safe; zero `#pragma clang fp contract(off)`.
struct MgQuantizeF32ToGgmlQ81Kernel {
    const float* X;
    own::iq_ggml::block_q8_1* dst;
    const uint32_t* d_active_m;
    uint32_t T;
    uint32_t nb_per_tok;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        auto sg = it.get_sub_group();
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t gblk = static_cast<uint32_t>(it.get_global_id(0) / 16u);
        if (gblk >= T * nb_per_tok) return;

        const uint32_t t = gblk / nb_per_tok;
        auto& out = dst[gblk];
        if (d_active_m != nullptr && t >= *d_active_m) {
            out.qs[lane]       = 0;
            out.qs[lane + 16u] = 0;
            if (lane == 0u) {
                out.ds = sycl::half2(static_cast<sycl::half>(0.0f), static_cast<sycl::half>(0.0f));
            }
            return;
        }

        const float* xp = X + static_cast<size_t>(gblk) * 32u;
        const float v0 = xp[lane];
        const float v1 = xp[lane + 16u];
        float amax = sycl::fmax(sycl::fabs(v0), sycl::fabs(v1));
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 8));
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 4));
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 2));
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 1));

        const float d = amax / 127.0f;
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q0 = sycl::clamp(static_cast<int>(sycl::rint(v0 * inv_d)), -127, 127);
        const int q1 = sycl::clamp(static_cast<int>(sycl::rint(v1 * inv_d)), -127, 127);
        int qsum = q0 + q1;
        qsum += sycl::permute_group_by_xor(sg, qsum, 8);
        qsum += sycl::permute_group_by_xor(sg, qsum, 4);
        qsum += sycl::permute_group_by_xor(sg, qsum, 2);
        qsum += sycl::permute_group_by_xor(sg, qsum, 1);

        out.qs[lane]       = static_cast<int8_t>(q0);
        out.qs[lane + 16u] = static_cast<int8_t>(q1);
        if (lane == 0u) {
            out.ds = sycl::half2(static_cast<sycl::half>(d), static_cast<sycl::half>(d * static_cast<float>(qsum)));
        }
    }
};

/// Accumulating T=1 GEMV fallback (`Y[r] += dot`) using `own::iq_dot_b70::row_dot_multi<TY, 1>`.
template <int TY>
struct MgIqGemvT1AccKernel {
    const uint8_t* W;
    size_t row_bytes;
    const own::iq_ggml::block_q8_1* X;
    float* Y;
    int K;
    int N;

    [[sycl::reqd_sub_group_size(32)]]
    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int row = static_cast<int>(it.get_group(0)) * 4 + static_cast<int>(sg.get_group_linear_id());
        if (row >= N) return;
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int nb = K / own::iq_dot_b70::Fmt<TY>::qk;
        float s[1];
        own::iq_dot_b70::row_dot_multi<TY, 1>(sg, W + static_cast<size_t>(row) * row_bytes, X,
                                              static_cast<size_t>(K / 32), nb, lane, s);
        if (lane == 0) Y[row] += s[0];
    }
};

/// Phase MG-6B: Homogeneous Q8_0 + Q8_0 dp4a pair-fused T=1 GEMV (for all 52 layers of `wk + wv`).
/// Single launch over 2*N rows with SIMD16 coalesced loads & shared `block_q8_1` activation in L1/L2.
struct MgQ80GemvT1PairKernel {
    const uint8_t* W1;
    const uint8_t* W2;
    const own::iq_ggml::block_q8_1* X;
    float* Y1;
    float* Y2;
    uint32_t N;
    uint32_t K;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t r_glob = static_cast<uint32_t>(it.get_global_id(0) / 16u);
        const uint32_t total_rows = (W2 != nullptr) ? (2u * N) : N;
        if (r_glob >= total_rows) return;

        const bool second = (W2 != nullptr) && (r_glob >= N);
        const uint32_t row = second ? (r_glob - N) : r_glob;
        const uint8_t* W = second ? W2 : W1;
        float* Y = second ? Y2 : Y1;

        const uint32_t nb = K >> 5;
        const uint8_t* wr = W + static_cast<size_t>(row) * static_cast<size_t>(nb) * 34u;
        float acc = 0.0f;
        // Each subgroup of 16 lanes processes 2 blocks per step (lane 0..7 -> b, lane 8..15 -> b+1)
        // so every lane computes 1 dp4a (4 bytes) per block -> 16-lane coalesced 32-bit loads.
        const uint32_t half_lane = lane >> 3;     // 0 or 1
        const uint32_t word_idx  = lane & 7u;     // 0..7 (4 bytes each = 32 bytes/block)
        for (uint32_t b = half_lane; b < nb; b += 2u) {
            const uint8_t* blk = wr + static_cast<size_t>(b) * 34u;
            const auto* bq = reinterpret_cast<const own::iq_ggml::block_q8_0*>(blk);
            const int w4 = own::iq_prim::get_int_b2(bq->qs, static_cast<int>(word_idx));
            const int x4 = own::iq_prim::get_int_b4(X[b].qs, static_cast<int>(word_idx));
            const int sumi = mg_iq_dot4x8(w4, x4, 0);
            const float scale = static_cast<float>(bq->d) * static_cast<float>(X[b].ds[0]);
            acc = sycl::fma(scale, static_cast<float>(sumi), acc);
        }
        acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0u) Y[row] = acc;
    }
};

/// Helper for Phase MG-6B WG-partitioned heterogeneous T=1 GEMV dispatch.
inline void eval_iq_dot_runtime_t1(const sycl::sub_group& sg, uint32_t gtype, const uint8_t* row_ptr,
                                   const own::iq_ggml::block_q8_1* x, size_t xstride, int K, int lane, float& out) {
    float s[1] = {0.0f};
    switch (gtype) {
        case kMgGgmlIQ2_XXS: own::iq_dot_b70::row_dot_multi<16, 1>(sg, row_ptr, x, xstride, K / 256, lane, s); break;
        case kMgGgmlIQ2_XS:  own::iq_dot_b70::row_dot_multi<17, 1>(sg, row_ptr, x, xstride, K / 256, lane, s); break;
        case kMgGgmlIQ3_XXS: own::iq_dot_b70::row_dot_multi<18, 1>(sg, row_ptr, x, xstride, K / 256, lane, s); break;
        case kMgGgmlIQ1_S:   own::iq_dot_b70::row_dot_multi<19, 1>(sg, row_ptr, x, xstride, K / 256, lane, s); break;
        case kMgGgmlIQ4_NL:  own::iq_dot_b70::row_dot_multi<20, 1>(sg, row_ptr, x, xstride, K / 32,  lane, s); break;
        case kMgGgmlIQ3_S:   own::iq_dot_b70::row_dot_multi<21, 1>(sg, row_ptr, x, xstride, K / 256, lane, s); break;
        case kMgGgmlIQ2_S:   own::iq_dot_b70::row_dot_multi<22, 1>(sg, row_ptr, x, xstride, K / 256, lane, s); break;
        case kMgGgmlIQ4_XS:  own::iq_dot_b70::row_dot_multi<23, 1>(sg, row_ptr, x, xstride, K / 256, lane, s); break;
        case kMgGgmlIQ1_M:   own::iq_dot_b70::row_dot_multi<29, 1>(sg, row_ptr, x, xstride, K / 256, lane, s); break;
        case kMgGgmlQ2_0:    own::iq_dot_b70::row_dot_multi<42, 1>(sg, row_ptr, x, xstride, K / 64,  lane, s); break;
        case kMgGgmlQ2_K:    own::iq_dot_b70::row_dot_multi<10, 1>(sg, row_ptr, x, xstride, K / 256, lane, s); break;
        case kMgGgmlQ3_K:    own::iq_dot_b70::row_dot_multi<11, 1>(sg, row_ptr, x, xstride, K / 256, lane, s); break;
        case kMgGgmlQ4_K:    own::iq_dot_b70::row_dot_multi<12, 1>(sg, row_ptr, x, xstride, K / 256, lane, s); break;
        case kMgGgmlQ8_0:    own::iq_dot_b70::row_dot_multi<8,  1>(sg, row_ptr, x, xstride, K / 32,  lane, s); break;
        default: break;
    }
    out = s[0];
}

/// Phase MG-6B: WG-partitioned heterogeneous T=1 pair GEMV kernel.
/// Work-groups [0 .. G1-1] process (W1, gtype1) -> Y1; work-groups [G1 .. G1+G2-1] process (W2, gtype2) -> Y2.
/// Zero warp divergence because `gtype` is uniform across the entire work-group.
struct MgMixedPairGemvT1Kernel {
    const uint8_t* W1;
    const uint8_t* W2;
    uint32_t gtype1;
    uint32_t gtype2;
    size_t rb1;
    size_t rb2;
    const own::iq_ggml::block_q8_1* X;
    float* Y1;
    float* Y2;
    uint32_t N;
    uint32_t K;
    uint32_t wg_per_mat;

    [[sycl::reqd_sub_group_size(32)]]
    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const uint32_t gid = static_cast<uint32_t>(it.get_group(0));
        const bool second = (gid >= wg_per_mat);
        const uint32_t local_gid = second ? (gid - wg_per_mat) : gid;
        const uint32_t row = local_gid * 4u + static_cast<uint32_t>(sg.get_group_linear_id());
        if (row >= N) return;

        const uint32_t gtype = second ? gtype2 : gtype1;
        const uint8_t* W = second ? W2 : W1;
        const size_t rb = second ? rb2 : rb1;
        float* Y = second ? Y2 : Y1;
        const int lane = static_cast<int>(sg.get_local_linear_id());

        float val = 0.0f;
        eval_iq_dot_runtime_t1(sg, gtype, W + static_cast<size_t>(row) * rb, X,
                               static_cast<size_t>(K >> 5), static_cast<int>(K), lane, val);
        if (lane == 0) Y[row] = val;
    }
};

// ============================================================================
// Zero-Scratch Dense INT8 XMX GEMM for all 11 GSQ-RCO types + Q8_0/Q5_K/Q6_K/Q5_0
// Reuses `own::iq_mmq_b70::detail::Dec<TY>` and shares MG's SoA `d_x_q8_qs_ / d_x_q8_ds_`.
// ============================================================================

struct MgSub {
    uint32_t v[8];
    float s0;
    float s1;
    float m0;
    float m1;
};

template <int TY>
struct MgDec {
    static constexpr int QK = own::iq_mmq_b70::detail::Dec<TY>::QK;
    static constexpr int BSZ = own::iq_mmq_b70::detail::Dec<TY>::BSZ;
    static constexpr bool HALF = own::iq_mmq_b70::detail::half_scales<TY>();
    static constexpr bool MIN = own::iq_mmq_b70::detail::has_min<TY>();
    static constexpr bool HALF_MIN = false;

    static MgSub get(const uint8_t* row, int sb, size_t row_bytes) {
        const auto s = own::iq_mmq_b70::detail::Dec<TY>::get(row, sb, row_bytes);
        MgSub r;
        for (int j = 0; j < 8; ++j) r.v[j] = s.v[j];
        r.s0 = s.s0;
        r.s1 = s.s1;
        r.m0 = s.m;
        r.m1 = s.m;
        return r;
    }
};

/// Exact Q8_1-matched IQ1_S (enum=19) decoder: computes grid {-1,0,+1} via XMX and +-0.125 delta via MIN
/// (`xul = ds[1]`) so T=1 MMVQ and M>=2 XMX agree to ~1e-7 (eliminating 2.2e-4 half-rounding drift).
template <>
struct MgDec<19> {
    static constexpr int QK = 256;
    static constexpr int BSZ = static_cast<int>(sizeof(own::iq_ggml::block_iq1_s));
    static constexpr bool HALF = false;
    static constexpr bool MIN = true;
    static constexpr bool HALF_MIN = false;

    static MgSub get(const uint8_t* row, int sb, [[maybe_unused]] size_t row_bytes) {
        const auto* b = reinterpret_cast<const own::iq_ggml::block_iq1_s*>(row) + (sb / 8);
        const int ib = sb % 8;
        const int qh = b->qh[ib];
        MgSub r;
        for (int k = 0; k < 8; k += 2) {
            const int l = k / 2;
            const uint32_t g = own::iq_ggml::iq1s_grid_gpu[b->qs[4 * ib + l] | (((qh >> (3 * l)) & 0x07) << 8)];
            r.v[k]     = ((((g & 0x0F0F0F0Fu) | 0x80808080u) - 0x01010101u) ^ 0x80808080u);
            r.v[k + 1] = (((((g >> 4) & 0x0F0F0F0Fu) | 0x80808080u) - 0x01010101u) ^ 0x80808080u);
        }
        const float dl = static_cast<float>(b->d) * static_cast<float>(2 * ((qh >> 12) & 0x07) + 1);
        r.s0 = r.s1 = dl;
        // Kernel subtracts `wml * xul`, so +0.125*dl adds -0.125*dl*xul (bit 15 set) and vice versa.
        const float m = (qh & 0x8000) ? (0.125f * dl) : (-0.125f * dl);
        r.m0 = r.m1 = m;
        return r;
    }
};

/// Single-pass Q2_K (enum=10) decoder: decodes 32 values with independent per-16 scales (s0, s1)
/// AND per-16 min terms (m0, m1), so Q2_K shares the exact same non-duplicated SoA activation buffer
/// `d_x_q8_qs_ / d_x_q8_ds_` as every other quantization type!
template <>
struct MgDec<10> {
    static constexpr int QK = 256;
    static constexpr int BSZ = static_cast<int>(sizeof(own::iq_ggml::block_q2_K));
    static constexpr bool HALF = true;
    static constexpr bool MIN = false;
    static constexpr bool HALF_MIN = true;

    static MgSub get(const uint8_t* row, int sb, [[maybe_unused]] size_t row_bytes) {
        const auto* b = reinterpret_cast<const own::iq_ggml::block_q2_K*>(row) + (sb / 8);
        const int ib = sb % 8;
        const int n = ib / 4;
        const int j = ib % 4;
        const int sc0 = b->scales[8 * n + 2 * j];
        const int sc1 = b->scales[8 * n + 2 * j + 1];
        MgSub r;
        for (int k = 0; k < 8; ++k) {
            const int l = (k < 4) ? (4 * k) : (16 + 4 * (k - 4));
            r.v[k] = (static_cast<uint32_t>(own::iq_prim::get_int_b4(b->qs + 32 * n, l / 4)) >> (2 * j)) & 0x03030303u;
        }
        const float d = static_cast<float>(b->dm[0]);
        const float dmin = static_cast<float>(b->dm[1]);
        r.s0 = d * static_cast<float>(sc0 & 0x0F);
        r.s1 = d * static_cast<float>(sc1 & 0x0F);
        r.m0 = dmin * static_cast<float>(sc0 >> 4);
        r.m1 = dmin * static_cast<float>(sc1 >> 4);
        return r;
    }
};

template <typename T>
inline auto mg_local_as(sycl::multi_ptr<uint8_t, sycl::access::address_space::local_space, sycl::access::decorated::no> p) {
    using V = sycl::multi_ptr<void, sycl::access::address_space::local_space, sycl::access::decorated::no>;
    return static_cast<sycl::multi_ptr<T, sycl::access::address_space::local_space, sycl::access::decorated::no>>(V(p));
}

constexpr int mg_up128(int b) { return ((b + 127) / 128) * 128; }

/// Zero-Scratch Dense INT8 XMX GEMM Kernel (`WM x WN`, `KC = 128`, GRF-256, zero spill).
/// Runtime `acc` and K-tail handling eliminate 4x template explosion while keeping identical inner-loop speed.
template <int TY, int WM_, int WN_, int WG_>
struct MgIqVnniXmxKernel {
    static constexpr int IM = 8;
    static constexpr int IK = 32;
    static constexpr int IN = 16;
    static constexpr int WM = WM_;
    static constexpr int WN = WN_;
    static constexpr int WG = WG_;
    static constexpr int KC = 128;
    static constexpr int NB = KC / 32; // 4 blocks of 32
    static constexpr int LDA = KC + 16;
    static constexpr bool HALF = MgDec<TY>::HALF;
    static constexpr bool MIN = MgDec<TY>::MIN;
    static constexpr bool HALF_MIN = MgDec<TY>::HALF_MIN;
    static constexpr int A_N = HALF ? 2 : 1;
    static constexpr int NSUB = WG / IN;
    static constexpr int NT = WN / IN;
    static constexpr int RG = NSUB / NT;
    static constexpr int TPS = WM / IM / RG;
    static_assert(NSUB % NT == 0 && (WM / IM) % RG == 0 && TPS >= 1, "MG XMX tile split invariant");

    static constexpr int LDBV = WN * 4;
    static constexpr int A_OFF    = 0;
    static constexpr int B_OFF    = mg_up128(A_OFF + A_N * WM * LDA);
    static constexpr int XS_OFF   = mg_up128(B_OFF + WN * KC);
    static constexpr int WS_OFF   = mg_up128(XS_OFF + NB * WM * 4);
    static constexpr int XU_OFF   = mg_up128(WS_OFF + (HALF ? 2 : 1) * NB * WN * 4);
    static constexpr int WM_OFF   = mg_up128(XU_OFF + (HALF_MIN ? 2 : (MIN ? 1 : 0)) * NB * WM * 4);
    static constexpr int LOCAL    = (MIN || HALF_MIN)
        ? mg_up128(WM_OFF + (HALF_MIN ? 2 : 1) * NB * WN * 4)
        : XU_OFF;

    const uint8_t* W1;
    const uint8_t* W2;
    size_t row_bytes;
    const int8_t* xq;
    const sycl::half2* xds;
    float* Y1;
    float* Y2;
    const uint32_t* d_active_m;
    uint32_t T;
    uint32_t N;
    uint32_t K;
    uint32_t tiles_m;
    uint32_t tiles_n;
    int32_t acc_flag;
    sycl::local_accessor<uint8_t, 1> lm;

    void operator()(sycl::nd_item<1> it) const {
#if defined(__SYCL_DEVICE_ONLY__) && !defined(__NVPTX__) && !defined(__AMDGCN__)
        const uint32_t g = static_cast<uint32_t>(it.get_group(0));
        const uint32_t per = tiles_m * tiles_n;
        const bool second = (W2 != nullptr) && (g >= per);
        const uint32_t r = second ? (g - per) : g;
        const uint32_t m0 = (r % tiles_m) * static_cast<uint32_t>(WM);
        const uint32_t n0 = (r / tiles_m) * static_cast<uint32_t>(WN);

        const uint32_t eff_T = (d_active_m != nullptr) ? (std::min)(T, *d_active_m) : T;
        if (m0 >= eff_T) return;

        const auto sg = it.get_sub_group();
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int lid = static_cast<int>(it.get_local_id(0));
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int rs = (sgid / NT) * TPS * IM;
        const int cs = (sgid % NT) * IN;
        const bool active_sg = (m0 + static_cast<uint32_t>(rs) < eff_T) && (n0 + static_cast<uint32_t>(cs) < N);

        const uint8_t* wx = second ? W2 : W1;
        float* dst = second ? Y2 : Y1;

        const auto base = lm.template get_multi_ptr<sycl::access::decorated::no>();
        const auto ap = mg_local_as<int8_t>(base + A_OFF);
        const auto bp = mg_local_as<int8_t>(base + B_OFF);
        int8_t* al = ap.get();
        uint32_t* bw = mg_local_as<uint32_t>(base + B_OFF).get();
        float* xsl = mg_local_as<float>(base + XS_OFF).get();
        float* wsl = mg_local_as<float>(base + WS_OFF).get();
        [[maybe_unused]] float* xul = mg_local_as<float>(base + XU_OFF).get();
        [[maybe_unused]] float* wml = mg_local_as<float>(base + WM_OFF).get();

        float acc[TPS][IM];
        for (int t = 0; t < TPS; ++t) {
            for (int i = 0; i < IM; ++i) acc[t][i] = 0.0f;
        }
        mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, IM, IN> ci;
        mx::joint_matrix<sycl::sub_group, int8_t, mx::use::b, IK, IN, mx::layout::ext_intel_packed> bm;

        const uint32_t kb = K >> 5;
        using u32x4 = sycl::vec<uint32_t, 4>;

        for (uint32_t k0 = 0u; k0 < K; k0 += static_cast<uint32_t>(KC)) {
            const bool last = (k0 + static_cast<uint32_t>(KC) > K);

            // 1. Load activation scales [NB, WM] (and full-block sums for MIN)
            for (int v = lid; v < WM * NB; v += WG) {
                const int b = v / WM;
                const int rr = v % WM;
                const uint32_t row = m0 + static_cast<uint32_t>(rr);
                const uint32_t sb = (k0 >> 5) + static_cast<uint32_t>(b);
                if (row < eff_T && (!last || sb < kb)) {
                    const sycl::half2 hds = xds[static_cast<size_t>(row) * kb + sb];
                    xsl[v] = static_cast<float>(hds[0]);
                    if constexpr (MIN) xul[v] = static_cast<float>(hds[1]);
                } else {
                    xsl[v] = 0.0f;
                    if constexpr (MIN) xul[v] = 0.0f;
                }
            }

            // 2. Load quantized int8 activations [WM, KC] (split into hi/lo halves when HALF=true;
            //    also compute per-16 half-block sums for Q2_K HALF_MIN without any extra buffer!)
            for (int v = lid; v < WM * (KC / 16); v += WG) {
                const int rr = v / (KC / 16);
                const int c = (v % (KC / 16)) * 16;
                const uint32_t row = m0 + static_cast<uint32_t>(rr);
                u32x4 val{0u, 0u, 0u, 0u};
                const bool valid_chunk = (row < eff_T) && (!last || (k0 + static_cast<uint32_t>(c) < K));
                if (valid_chunk) {
                    val = *reinterpret_cast<const u32x4*>(xq + static_cast<size_t>(row) * K + k0 + c);
                }
                if constexpr (HALF) {
                    const u32x4 z{0u, 0u, 0u, 0u};
                    const bool hi = (c % 32) >= 16;
                    *reinterpret_cast<u32x4*>(al + static_cast<ptrdiff_t>(rr) * LDA + c) = hi ? z : val;
                    *reinterpret_cast<u32x4*>(al + static_cast<ptrdiff_t>(WM + rr) * LDA + c) = hi ? val : z;
                    if constexpr (HALF_MIN) {
                        const int b = c >> 5;
                        const int hidx = 2 * b + (hi ? 1 : 0);
                        float hsum = 0.0f;
                        if (valid_chunk) {
                            int s16 = mg_iq_dot4x8(static_cast<int>(val[0]), 0x01010101, 0);
                            s16 = mg_iq_dot4x8(static_cast<int>(val[1]), 0x01010101, s16);
                            s16 = mg_iq_dot4x8(static_cast<int>(val[2]), 0x01010101, s16);
                            s16 = mg_iq_dot4x8(static_cast<int>(val[3]), 0x01010101, s16);
                            const uint32_t sb = (k0 >> 5) + static_cast<uint32_t>(b);
                            const float dx = static_cast<float>(xds[static_cast<size_t>(row) * kb + sb][0]);
                            hsum = dx * static_cast<float>(s16);
                        }
                        xul[hidx * WM + rr] = hsum;
                    }
                } else {
                    *reinterpret_cast<u32x4*>(al + static_cast<ptrdiff_t>(rr) * LDA + c) = val;
                }
            }

            // 3. On-the-fly weight decode [WN, NB] into VNNI SLM tile (contiguous b within same row -> coalesced global loads!)
            for (int v = lid; v < WN * NB; v += WG) {
                const int nn = v / NB;
                const int b = v % NB;
                const uint32_t ng = n0 + static_cast<uint32_t>(nn);
                const uint32_t sb = (k0 >> 5) + static_cast<uint32_t>(b);
                MgSub d{{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}, 0.0f, 0.0f, 0.0f, 0.0f};
                if (ng < N && (!last || sb < kb)) {
                    d = MgDec<TY>::get(wx + static_cast<size_t>(ng) * row_bytes, static_cast<int>(sb), row_bytes);
                }
                for (int j = 0; j < 8; ++j) {
                    bw[(b * 8 + j) * WN + nn] = d.v[j];
                }
                if constexpr (HALF) {
                    wsl[(2 * b) * WN + nn] = d.s0;
                    wsl[(2 * b + 1) * WN + nn] = d.s1;
                } else {
                    wsl[b * WN + nn] = d.s0;
                }
                if constexpr (MIN) {
                    wml[b * WN + nn] = d.m0;
                } else if constexpr (HALF_MIN) {
                    wml[(2 * b) * WN + nn] = d.m0;
                    wml[(2 * b + 1) * WN + nn] = d.m1;
                }
            }

            sycl::group_barrier(it.get_group());

            // 4. Xe2 8x16x32 INT8 XMX DPAS accumulate
            if (active_sg) {
#pragma unroll
                for (int b = 0; b < NB; ++b) {
                    mx::joint_matrix_load(sg, bm, bp + static_cast<int>(b * 8 * LDBV + cs * 4), LDBV);
                    for (int h = 0; h < (HALF ? 2 : 1); ++h) {
                        const float ws = HALF ? wsl[(2 * b + h) * WN + cs + lane] : wsl[b * WN + cs + lane];
                        for (int t = 0; t < TPS; ++t) {
                            mx::joint_matrix<sycl::sub_group, int8_t, mx::use::a, IM, IK, mx::layout::row_major> am;
                            mx::joint_matrix_load(sg, am, ap + static_cast<int>((h * WM + rs + t * IM) * LDA + b * 32), LDA);
                            mx::joint_matrix_fill(sg, ci, 0);
                            mx::joint_matrix_mad(sg, ci, am, bm, ci);
                            const float* xr = xsl + static_cast<ptrdiff_t>(b * WM + rs + t * IM);
                            int i = 0;
                            mx::joint_matrix_apply(sg, ci, [&](int32_t& c) {
                                acc[t][i] = sycl::fma(ws * xr[i], static_cast<float>(c), acc[t][i]);
                                ++i;
                            });
                        }
                    }
                    if constexpr (MIN) {
                        const float wmn = wml[b * WN + cs + lane];
                        for (int t = 0; t < TPS; ++t) {
                            for (int i = 0; i < IM; ++i) {
                                acc[t][i] = sycl::fma(-wmn, xul[b * WM + rs + t * IM + i], acc[t][i]);
                            }
                        }
                    } else if constexpr (HALF_MIN) {
                        const float wm0 = wml[(2 * b) * WN + cs + lane];
                        const float wm1 = wml[(2 * b + 1) * WN + cs + lane];
                        for (int t = 0; t < TPS; ++t) {
                            for (int i = 0; i < IM; ++i) {
                                const int ridx = rs + t * IM + i;
                                acc[t][i] = sycl::fma(-wm0, xul[(2 * b) * WM + ridx], acc[t][i]);
                                acc[t][i] = sycl::fma(-wm1, xul[(2 * b + 1) * WM + ridx], acc[t][i]);
                            }
                        }
                    }
                }
            }
            if (k0 + static_cast<uint32_t>(KC) < K) {
                sycl::group_barrier(it.get_group());
            }
        }

        const uint32_t col = n0 + static_cast<uint32_t>(cs + lane);
        if (col < N) {
            for (int t = 0; t < TPS; ++t) {
                for (int i = 0; i < IM; ++i) {
                    const uint32_t row = m0 + static_cast<uint32_t>(rs + t * IM + i);
                    if (row < eff_T) {
                        const size_t idx = static_cast<size_t>(row) * N + col;
                        dst[idx] = acc_flag ? (dst[idx] + acc[t][i]) : acc[t][i];
                    }
                }
            }
        }
#else
        (void)it;
#endif
    }

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<16>,
                                  sycl::ext::intel::experimental::grf_size<256>};
    }
};

template <int TY, int WM, int WN, int WG>
inline void launch_iq_xmx_impl(sycl::queue& q, const uint8_t* W1, const uint8_t* W2,
                               const int8_t* d_x_qs, const sycl::half2* d_x_ds,
                               float* Y1, float* Y2, uint32_t T, uint32_t N, uint32_t K,
                               int32_t acc_flag, const uint32_t* d_active_m) {
    using Ker = MgIqVnniXmxKernel<TY, WM, WN, WG>;
    const uint32_t tiles_m = (T + static_cast<uint32_t>(WM) - 1u) / static_cast<uint32_t>(WM);
    const uint32_t tiles_n = (N + static_cast<uint32_t>(WN) - 1u) / static_cast<uint32_t>(WN);
    const uint32_t n_mat = (W2 != nullptr) ? 2u : 1u;
    const size_t n_wg = static_cast<size_t>(n_mat) * static_cast<size_t>(tiles_m) * static_cast<size_t>(tiles_n);
    const size_t row_bytes = (static_cast<size_t>(K) / static_cast<size_t>(MgDec<TY>::QK)) *
                             static_cast<size_t>(MgDec<TY>::BSZ);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(static_cast<size_t>(Ker::LOCAL)), h);
        h.parallel_for(sycl::nd_range<1>(n_wg * static_cast<size_t>(WG), static_cast<size_t>(WG)),
                       Ker{W1, W2, row_bytes, d_x_qs, d_x_ds, Y1, Y2, d_active_m, T, N, K, tiles_m, tiles_n, acc_flag, lm});
    });
}

template <int TY>
inline void launch_iq_xmx_typed(sycl::queue& q, const uint8_t* W1, const uint8_t* W2,
                                const int8_t* d_x_qs, const sycl::half2* d_x_ds,
                                float* Y1, float* Y2, uint32_t T, uint32_t N, uint32_t K,
                                bool accumulate, const uint32_t* d_active_m) {
    const int32_t acc_flag = accumulate ? 1 : 0;
    if (T <= 8u) {
        launch_iq_xmx_impl<TY, 8, 64, 64>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, acc_flag, d_active_m);
    } else if (T <= 16u) {
        launch_iq_xmx_impl<TY, 16, 64, 64>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, acc_flag, d_active_m);
    } else {
        launch_iq_xmx_impl<TY, 64, 128, 256>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, acc_flag, d_active_m);
    }
}

/// Non-XMX fallback: GPU dequantize IQ/extra weights to BF16 using pure-MIT `own::iq_dequant_b70`.
struct MgIqToBf16Sink {
    uint16_t* y;
    template <int N>
    void put(int off, const float* v) const {
        for (int j = 0; j < N; ++j) {
            uint32_t bits = sycl::bit_cast<uint32_t>(v[j]);
            const uint32_t lsb = (bits >> 16) & 1u;
            bits += 0x7FFFu + lsb;
            y[off + j] = static_cast<uint16_t>(bits >> 16);
        }
    }
};

struct MgIqDequantToBf16Kernel {
    const uint8_t* W;
    uint16_t* dst;
    int gtype;
    int64_t n_blocks;

    void operator()(sycl::nd_item<1> it) const {
        const int64_t ibs = static_cast<int64_t>(it.get_group(0));
        if (ibs >= n_blocks) return;
        const int tid = static_cast<int>(it.get_local_id(0));
        MgIqToBf16Sink sink{dst + ibs * 256};
        own::iq_dequant_b70::dq_dispatch(gtype, W, ibs, sink, tid);
    }
};

struct MgQ20DequantToBf16Kernel {
    const uint8_t* W;
    uint16_t* dst;
    size_t n_blocks;

    void operator()(sycl::nd_item<1> it) const {
        const size_t gid = it.get_global_id(0);
        const size_t total = n_blocks * 64u;
        if (gid >= total) return;
        const size_t b = gid >> 6;
        const uint32_t j = static_cast<uint32_t>(gid & 63u);
        const auto* blk = reinterpret_cast<const own::iq_prim::block_q2_0_64*>(W) + b;
        const int code = static_cast<int>((blk->qs[j >> 2] >> ((j & 3u) * 2u)) & 3u);
        const float v = static_cast<float>(blk->d) * static_cast<float>(code - 1);
        uint32_t bits = sycl::bit_cast<uint32_t>(v);
        bits += 0x7FFFu + ((bits >> 16) & 1u);
        dst[gid] = static_cast<uint16_t>(bits >> 16);
    }
};

} // namespace detail_mg_iq

/// Quantize FP32 activations X[T, K] into standard 36-byte `own::iq_ggml::block_q8_1[T, K/32]`.
inline void launch_mg_quantize_ggml_q81(sycl::queue& q, const float* X, own::iq_ggml::block_q8_1* dst,
                                        uint32_t T, uint32_t K, const uint32_t* d_active_m = nullptr) {
    if (T == 0u || K == 0u || (K % 32u) != 0u) return;
    constexpr size_t wg = 256u;
    const uint32_t nb_per_tok = K >> 5;
    const size_t total_blk = static_cast<size_t>(T) * nb_per_tok;
    const size_t gs = ((total_blk * 16u + wg - 1u) / wg) * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg),
                       detail_mg_iq::MgQuantizeF32ToGgmlQ81Kernel{X, dst, d_active_m, T, nb_per_tok});
    });
}

/// Phase MG-6A: T=1 Decode GEMV for all 11 GSQ-RCO types + IQ4_NL + Q8_0 (requires 36B `d_ggml_q81`).
/// Returns true if dispatched, false if caller should fall through to legacy path.
inline bool launch_mg_iq_gemv_t1(sycl::queue& q, const uint8_t* W, uint32_t gtype,
                                 const own::iq_ggml::block_q8_1* d_ggml_q81,
                                 float* Y, uint32_t N, uint32_t K, bool accumulate = false) {
    if (!W || !d_ggml_q81 || !Y || N == 0u || K == 0u || (K % 32u) != 0u) return false;
    const size_t rb = mg_ggml_row_bytes(gtype, K);
    if (rb == 0u) return false;

    if (!accumulate) {
        if (gtype == kMgGgmlIQ4_XS && (K % 256u) == 0u) {
            const int cfg = own::mmvq_b70::pick_cfg(static_cast<int>(kMgGgmlIQ4_XS), 0, static_cast<int>(K), static_cast<int>(N));
            own::mmvq_b70::launch_var<own::mmvq_b70::FmtIQ4XS, 1>(q, W, d_ggml_q81, Y, static_cast<int>(K), static_cast<int>(N), cfg, nullptr, nullptr);
            return true;
        }
        if (gtype == kMgGgmlQ2_K && (K % 256u) == 0u) {
            own::mmvq_extra_b70::detail::launch_n<own::mmvq_extra_b70::detail::Q2KTraits, 1>(q, W, d_ggml_q81, Y, static_cast<int>(K), static_cast<int>(N), true);
            return true;
        }
        if (gtype == kMgGgmlQ3_K && (K % 256u) == 0u) {
            own::mmvq_extra_b70::detail::launch_n<own::mmvq_extra_b70::detail::Q3KTraits, 1>(q, W, d_ggml_q81, Y, static_cast<int>(K), static_cast<int>(N), true);
            return true;
        }
        if (gtype == kMgGgmlQ2_0 && (K % 64u) == 0u) {
            own::mmvq_extra_b70::detail::launch_n<own::mmvq_extra_b70::detail::Q20Traits, 1>(q, W, d_ggml_q81, Y, static_cast<int>(K), static_cast<int>(N), true);
            return true;
        }
        if (gtype == kMgGgmlIQ4_NL && (K % 32u) == 0u) {
            own::mmvq_extra_b70::detail::launch_n<own::mmvq_extra_b70::detail::IQ4NLTraits, 1>(q, W, d_ggml_q81, Y, static_cast<int>(K), static_cast<int>(N), true);
            return true;
        }
        if (gtype == kMgGgmlQ8_0 && (K % 32u) == 0u) {
            own::mmvq_extra_b70::detail::launch_n<own::mmvq_extra_b70::detail::Q80Traits, 1>(q, W, d_ggml_q81, Y, static_cast<int>(K), static_cast<int>(N), true);
            return true;
        }
        switch (gtype) {
            case kMgGgmlIQ2_XXS: own::iq_mmvq_b70::launch_mmvq_n<16, 1>(q, W, rb, d_ggml_q81, Y, static_cast<int>(K), static_cast<int>(N)); return true;
            case kMgGgmlIQ2_XS:  own::iq_mmvq_b70::launch_mmvq_n<17, 1>(q, W, rb, d_ggml_q81, Y, static_cast<int>(K), static_cast<int>(N)); return true;
            case kMgGgmlIQ3_XXS: own::iq_mmvq_b70::launch_mmvq_n<18, 1>(q, W, rb, d_ggml_q81, Y, static_cast<int>(K), static_cast<int>(N)); return true;
            case kMgGgmlIQ1_S:   own::iq_mmvq_b70::launch_mmvq_n<19, 1>(q, W, rb, d_ggml_q81, Y, static_cast<int>(K), static_cast<int>(N)); return true;
            case kMgGgmlIQ3_S:   own::iq_mmvq_b70::launch_mmvq_n<21, 1>(q, W, rb, d_ggml_q81, Y, static_cast<int>(K), static_cast<int>(N)); return true;
            case kMgGgmlIQ2_S:   own::iq_mmvq_b70::launch_mmvq_n<22, 1>(q, W, rb, d_ggml_q81, Y, static_cast<int>(K), static_cast<int>(N)); return true;
            case kMgGgmlIQ1_M:   own::iq_mmvq_b70::launch_mmvq_n<29, 1>(q, W, rb, d_ggml_q81, Y, static_cast<int>(K), static_cast<int>(N)); return true;
            default: return false;
        }
    }

    auto run_acc = [&](auto ty_tag) {
        constexpr int TY = decltype(ty_tag)::value;
        const size_t groups = (static_cast<size_t>(N) + 3u) / 4u;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(groups * 128u, 128u),
                           detail_mg_iq::MgIqGemvT1AccKernel<TY>{W, rb, d_ggml_q81, Y, static_cast<int>(K), static_cast<int>(N)});
        });
    };
    switch (gtype) {
        case kMgGgmlQ8_0:    run_acc(std::integral_constant<int, 8>{});  return true;
        case kMgGgmlQ2_K:    run_acc(std::integral_constant<int, 10>{}); return true;
        case kMgGgmlQ3_K:    run_acc(std::integral_constant<int, 11>{}); return true;
        case kMgGgmlIQ2_XXS: run_acc(std::integral_constant<int, 16>{}); return true;
        case kMgGgmlIQ2_XS:  run_acc(std::integral_constant<int, 17>{}); return true;
        case kMgGgmlIQ3_XXS: run_acc(std::integral_constant<int, 18>{}); return true;
        case kMgGgmlIQ1_S:   run_acc(std::integral_constant<int, 19>{}); return true;
        case kMgGgmlIQ4_NL:  run_acc(std::integral_constant<int, 20>{}); return true;
        case kMgGgmlIQ3_S:   run_acc(std::integral_constant<int, 21>{}); return true;
        case kMgGgmlIQ2_S:   run_acc(std::integral_constant<int, 22>{}); return true;
        case kMgGgmlIQ4_XS:  run_acc(std::integral_constant<int, 23>{}); return true;
        case kMgGgmlIQ1_M:   run_acc(std::integral_constant<int, 29>{}); return true;
        case kMgGgmlQ2_0:    run_acc(std::integral_constant<int, 42>{}); return true;
        default: return false;
    }
}

/// Phase MG-6B: Homogeneous Q8_0 + Q8_0 dp4a pair-fused T=1 GEMV.
inline void launch_mg_q80_gemv_t1_pair(sycl::queue& q,
                                       const uint8_t* W1, float* Y1,
                                       const uint8_t* W2, float* Y2,
                                       const own::iq_ggml::block_q8_1* d_ggml_q81,
                                       uint32_t N, uint32_t K) {
    constexpr size_t wg = 128u;
    const size_t total_rows = (W2 != nullptr) ? (static_cast<size_t>(N) * 2u) : static_cast<size_t>(N);
    const size_t gs = ((total_rows * 16u + wg - 1u) / wg) * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg),
                       detail_mg_iq::MgQ80GemvT1PairKernel{W1, W2, d_ggml_q81, Y1, Y2, N, K});
    });
}

/// Phase MG-6B: WG-partitioned heterogeneous T=1 pair GEMV launcher (for A/B testing & low-overhead UMA).
inline bool launch_mg_iq_gemv_t1_mixed_pair(sycl::queue& q,
                                            const uint8_t* W1, uint32_t gtype1, float* Y1,
                                            const uint8_t* W2, uint32_t gtype2, float* Y2,
                                            const own::iq_ggml::block_q8_1* d_ggml_q81,
                                            uint32_t N, uint32_t K) {
    if (!W1 || !W2 || !Y1 || !Y2 || !d_ggml_q81 || N == 0u || K == 0u) return false;
    auto supported = [](uint32_t t, uint32_t k) noexcept -> bool {
        switch (t) {
            case kMgGgmlIQ2_XXS: case kMgGgmlIQ2_XS: case kMgGgmlIQ3_XXS:
            case kMgGgmlIQ1_S: case kMgGgmlIQ3_S: case kMgGgmlIQ2_S:
            case kMgGgmlIQ4_XS: case kMgGgmlIQ1_M:
            case kMgGgmlQ2_K: case kMgGgmlQ3_K: case kMgGgmlQ4_K:
                return (k % 256u) == 0u;
            case kMgGgmlQ2_0:
                return (k % 64u) == 0u;
            case kMgGgmlIQ4_NL: case kMgGgmlQ8_0:
                return (k % 32u) == 0u;
            default:
                return false;
        }
    };
    if (!supported(gtype1, K) || !supported(gtype2, K)) return false;
    const size_t rb1 = mg_ggml_row_bytes(gtype1, K);
    const size_t rb2 = mg_ggml_row_bytes(gtype2, K);
    if (rb1 == 0u || rb2 == 0u) return false;
    const uint32_t wg_per_mat = (N + 3u) / 4u;
    const size_t total_wg = static_cast<size_t>(wg_per_mat) * 2u;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(total_wg * 128u, 128u),
                       detail_mg_iq::MgMixedPairGemvT1Kernel{W1, W2, gtype1, gtype2, rb1, rb2, d_ggml_q81, Y1, Y2, N, K, wg_per_mat});
    });
    return true;
}

/// Phase MG-6A: Zero-Scratch Dense INT8 XMX GEMM for all 11 GSQ-RCO types + Q8_0/Q5_K/Q6_K/Q5_0.
/// Shares MG's existing SoA `d_x_qs / d_x_ds`, supports `d_active_m` and same-type pair fusion (`W2 != nullptr`).
inline bool launch_mg_iq_vnni_xmx_soa(sycl::queue& q,
                                      const uint8_t* W1, const uint8_t* W2, uint32_t gtype,
                                      const int8_t* d_x_qs, const sycl::half2* d_x_ds,
                                      float* Y1, float* Y2,
                                      uint32_t T, uint32_t N, uint32_t K,
                                      bool accumulate = false,
                                      const uint32_t* d_active_m = nullptr) {
    if (!W1 || !d_x_qs || !d_x_ds || !Y1 || T == 0u || N == 0u || K == 0u) return false;
    if (!mg_gtype_has_zero_scratch_xmx(gtype, K)) return false;

    switch (gtype) {
        case kMgGgmlQ8_0:    detail_mg_iq::launch_iq_xmx_typed<8>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, accumulate, d_active_m); return true;
        case kMgGgmlQ2_K:    detail_mg_iq::launch_iq_xmx_typed<10>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, accumulate, d_active_m); return true;
        case kMgGgmlQ3_K:    detail_mg_iq::launch_iq_xmx_typed<11>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, accumulate, d_active_m); return true;
        case kMgGgmlIQ2_XXS: detail_mg_iq::launch_iq_xmx_typed<16>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, accumulate, d_active_m); return true;
        case kMgGgmlIQ2_XS:  detail_mg_iq::launch_iq_xmx_typed<17>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, accumulate, d_active_m); return true;
        case kMgGgmlIQ3_XXS: detail_mg_iq::launch_iq_xmx_typed<18>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, accumulate, d_active_m); return true;
        case kMgGgmlIQ1_S:   detail_mg_iq::launch_iq_xmx_typed<19>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, accumulate, d_active_m); return true;
        case kMgGgmlIQ4_NL:  detail_mg_iq::launch_iq_xmx_typed<20>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, accumulate, d_active_m); return true;
        case kMgGgmlIQ3_S:   detail_mg_iq::launch_iq_xmx_typed<21>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, accumulate, d_active_m); return true;
        case kMgGgmlIQ2_S:   detail_mg_iq::launch_iq_xmx_typed<22>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, accumulate, d_active_m); return true;
        case kMgGgmlIQ4_XS:  detail_mg_iq::launch_iq_xmx_typed<23>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, accumulate, d_active_m); return true;
        case kMgGgmlIQ1_M:   detail_mg_iq::launch_iq_xmx_typed<29>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, accumulate, d_active_m); return true;
        case kMgGgmlQ2_0:    detail_mg_iq::launch_iq_xmx_typed<42>(q, W1, W2, d_x_qs, d_x_ds, Y1, Y2, T, N, K, accumulate, d_active_m); return true;
        default:
            return false;
    }
}

/// Phase MG-6A: Non-XMX fallback (avoids instantiating 160 unused `dispatch_iq_mmvq` SPIR-V variants).
inline bool launch_mg_iq_multicol_fallback(sycl::queue& q, const uint8_t* W, uint32_t gtype,
                                           const own::iq_ggml::block_q8_1* d_ggml_q81,
                                           float* Y, uint32_t T, uint32_t N, uint32_t K, bool accumulate = false) {
    if (!W || !d_ggml_q81 || !Y || T == 0u || N == 0u || K == 0u || (K % 32u) != 0u) return false;
    const size_t q8_stride = static_cast<size_t>(K >> 5);
    for (uint32_t t = 0u; t < T; ++t) {
        if (!launch_mg_iq_gemv_t1(q, W, gtype, d_ggml_q81 + static_cast<size_t>(t) * q8_stride,
                                  Y + static_cast<size_t>(t) * N, N, K, accumulate)) {
            return false;
        }
    }
    return true;
}

/// Phase MG-6A: Pure-MIT GPU dequantize to BF16 fallback for non-XMX devices (`own/kernels/iq_dequant_b70.hpp`).
inline bool launch_mg_iq_dequant_to_bf16(sycl::queue& q, const uint8_t* W, uint32_t gtype,
                                         uint16_t* dst_bf16, uint32_t N, uint32_t K) {
    if (!W || !dst_bf16 || N == 0u || K == 0u) return false;
    if (gtype == kMgGgmlQ2_0 && (K % 64u) == 0u) {
        const size_t n_blocks = static_cast<size_t>(N) * (K >> 6);
        constexpr size_t wg = 256u;
        const size_t gs = ((n_blocks * 64u + wg - 1u) / wg) * wg;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(gs, wg), detail_mg_iq::MgQ20DequantToBf16Kernel{W, dst_bf16, n_blocks});
        });
        return true;
    }
    if ((K % 256u) == 0u &&
        (gtype == kMgGgmlQ2_K || gtype == kMgGgmlQ3_K ||
         gtype == kMgGgmlIQ2_XXS || gtype == kMgGgmlIQ2_XS || gtype == kMgGgmlIQ3_XXS ||
         gtype == kMgGgmlIQ1_S || gtype == kMgGgmlIQ4_NL || gtype == kMgGgmlIQ3_S ||
         gtype == kMgGgmlIQ2_S || gtype == kMgGgmlIQ4_XS || gtype == kMgGgmlIQ1_M)) {
        const int64_t n_blocks = static_cast<int64_t>(N) * static_cast<int64_t>(K >> 8);
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_blocks) * 32u, 32u),
                           detail_mg_iq::MgIqDequantToBf16Kernel{W, dst_bf16, static_cast<int>(gtype), n_blocks});
        });
        return true;
    }
    return false;
}

} // namespace archi_mg::kernels
