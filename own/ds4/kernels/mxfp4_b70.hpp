// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/ds4/kernels/mxfp4_b70.hpp - Phase DS-3 (Gate DS3-0):
//   OCP Microscaling FP4 (GGML_TYPE_MXFP4 = 39, 32 elements / 17 bytes per block) CPU reference & Xe2 SYCL kernels.
//
// Verified line-by-line against official MIT ggml-org/llama.cpp:
//   * ggml/src/ggml-common.h  : struct block_mxfp4 { uint8_t e; uint8_t qs[16]; } (17 bytes, QK_MXFP4 = 32)
//   * ggml/src/ggml-common.h  : kvalues_mxfp4[16] = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12} (= 2 * E2M1)
//   * ggml/src/ggml-impl.h    : ggml_e8m0_to_fp32_half(e):
//                                 e < 2 -> bit_cast<float>(0x00200000u << e)   (2^-128, 2^-127)
//                                 e >= 2 -> bit_cast<float>((uint32_t)(e - 1) << 23) (2^(e-128))
//   * ggml/src/ggml-quants.c  : split-half nibble order (NOT interleaved!):
//                                 y[i*32 + j +  0] = kvalues_mxfp4[qs[j] & 0x0F] * d    (j = 0..15)
//                                 y[i*32 + j + 16] = kvalues_mxfp4[qs[j] >>   4] * d    (j = 0..15)
//
// Xe2 SYCL design:
//   * Shares `ds4_fp4::e2m1_lut_lane` / `e2m1_decode_sg16` SIMD16 register-shuffle decode (0 B SLM, 0 bank conflicts).
//   * 16 lanes read qs[0..15] coalesced (1 byte/lane) and decode elements [j] & [j+16] directly into registers.
//   * Zero `#pragma clang fp contract(off)` and zero `h.depends_on(ev)` (in-order queue).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "fp4_e2m1_common_b70.hpp"

#if defined(SYCL_LANGUAGE_VERSION)
#  include <sycl/sycl.hpp>
#endif

namespace archi_own::ds4_mxfp4 {

inline constexpr int32_t kGgmlTypeMxfp4 = 39;
inline constexpr uint32_t kQkMxfp4 = 32u;
inline constexpr uint32_t kBlockMxfp4Bytes = 17u;

#pragma pack(push, 1)
struct BlockMxfp4 {
    uint8_t e;                 // E8M0 shared exponent
    uint8_t qs[kQkMxfp4 / 2];  // 16 bytes: low nibble -> [j], high nibble -> [j + 16]
};
#pragma pack(pop)
static_assert(sizeof(BlockMxfp4) == kBlockMxfp4Bytes, "BlockMxfp4 must be exactly 17 bytes");

/// Doubled E2M1 integer codebook matching ggml `kvalues_mxfp4` (used with `e8m0_to_fp32_half`).
inline constexpr int8_t kValuesMxfp4[16] = {
    0,  1,  2,  3,  4,  6,  8,  12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

inline constexpr size_t mxfp4_row_bytes(size_t K) noexcept {
    return (K / kQkMxfp4) * kBlockMxfp4Bytes;
}

/// Exact bit-for-bit equivalent of ggml `ggml_e8m0_to_fp32_half(x)` (= 0.5 * 2^(x-127) = 2^(x-128)).
inline float e8m0_to_fp32_half(uint8_t x) noexcept {
    uint32_t bits = 0u;
    if (x < 2u) {
        bits = 0x00200000u << x;  // x=0 -> 2^-128, x=1 -> 2^-127
    } else {
        bits = ((uint32_t) (x - 1u)) << 23;  // 2^(x-128)
    }
    return archi_own::ds4_fp4::bit_u32_to_f32(bits);
}

/// CPU reference dequantization matching `dequantize_row_mxfp4` line-for-line.
inline void dequantize_row_mxfp4_cpu(const uint8_t* src, float* dst, uint32_t K) noexcept {
    const uint32_t nb = K / kQkMxfp4;
    for (uint32_t i = 0; i < nb; ++i) {
        const uint8_t* blk = src + (size_t) i * kBlockMxfp4Bytes;
        const float d = e8m0_to_fp32_half(blk[0]);
        const uint8_t* qs = blk + 1u;
        float* y = dst + (size_t) i * kQkMxfp4;
        for (uint32_t j = 0; j < 16u; ++j) {
            const uint8_t p = qs[j];
            y[j] = (float) kValuesMxfp4[p & 0x0Fu] * d;
            y[j + 16u] = (float) kValuesMxfp4[p >> 4] * d;
        }
    }
}

/// CPU reference quantization matching `quantize_row_mxfp4_ref` (for unit tests & synthetic GGUF generation).
inline uint8_t best_index_mxfp4_cpu(float val, float d) noexcept {
    int best_idx = 0;
    float best_err = 1e38f;
    for (int idx = 0; idx < 16; ++idx) {
        const float v = (float) kValuesMxfp4[idx] * d;
        const float err = std::fabs(val - v);
        if (err < best_err) {
            best_err = err;
            best_idx = idx;
        }
    }
    return (uint8_t) best_idx;
}

inline void quantize_row_mxfp4_cpu(const float* src, uint8_t* dst, uint32_t K) noexcept {
    const uint32_t nb = K / kQkMxfp4;
    for (uint32_t i = 0; i < nb; ++i) {
        const float* x = src + (size_t) i * kQkMxfp4;
        float amax = 0.0f;
        for (uint32_t j = 0; j < kQkMxfp4; ++j) {
            const float a = std::fabs(x[j]);
            if (a > amax) amax = a;
        }
        uint8_t e = 0u;
        if (amax > 0.0f) {
            int ei = (int) std::floor(std::log2(amax)) - 2 + 127;
            if (ei < 0) ei = 0;
            if (ei > 254) ei = 254;
            e = (uint8_t) ei;
        }
        const float d = e8m0_to_fp32_half(e);
        uint8_t* blk = dst + (size_t) i * kBlockMxfp4Bytes;
        blk[0] = e;
        uint8_t* qs = blk + 1u;
        for (uint32_t j = 0; j < 16u; ++j) {
            const uint8_t x0 = best_index_mxfp4_cpu(x[j], d);
            const uint8_t x1 = best_index_mxfp4_cpu(x[j + 16u], d);
            qs[j] = (uint8_t) (x0 | (x1 << 4));
        }
    }
}

/// CPU reference FP32-activation x MXFP4-weight GEMV: Y[T, N] = X[T, K] @ dequant(W[N, K])^T.
inline void mxfp4_gemv_cpu(const uint8_t* W, size_t row_bytes, const float* X, float* Y,
                           uint32_t T, uint32_t N, uint32_t K,
                           uint32_t x_stride, uint32_t y_stride, bool accumulate = false) noexcept {
    const uint32_t nb = K / kQkMxfp4;
    for (uint32_t r = 0; r < N; ++r) {
        const uint8_t* row = W + (size_t) r * row_bytes;
        for (uint32_t t = 0; t < T; ++t) {
            const float* xt = X + (size_t) t * x_stride;
            float acc = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + (size_t) b * kBlockMxfp4Bytes;
                const float d = e8m0_to_fp32_half(blk[0]);
                const uint8_t* qs = blk + 1u;
                const float* xb = xt + (size_t) b * kQkMxfp4;
                for (uint32_t j = 0; j < 16u; ++j) {
                    const uint8_t p = qs[j];
                    const float w0 = (float) kValuesMxfp4[p & 0x0Fu] * d;
                    const float w1 = (float) kValuesMxfp4[p >> 4] * d;
                    acc = std::fmaf(w0, xb[j], acc);
                    acc = std::fmaf(w1, xb[j + 16u], acc);
                }
            }
            float& dst = Y[(size_t) t * y_stride + r];
            dst = accumulate ? (dst + acc) : acc;
        }
    }
}

#if defined(SYCL_LANGUAGE_VERSION)

namespace detail_mxfp4_sycl {

/// Xe2 SIMD16 register-shuffle MXFP4 GEMV (0 B SLM, coalesced 16-byte qs reads, up to NC=8 tokens per weight load).
/// 1 subgroup (16 lanes) computes 1 output row `r` across `NC` tokens simultaneously.
template <int NC>
struct Mxfp4GemvF32Kernel {
    const uint8_t* W;      // [N, row_bytes] in GGML_TYPE_MXFP4 (39)
    size_t row_bytes;
    const float* X;        // [NC, K] with stride `x_stride`
    float* Y;              // [NC, N] with stride `y_stride`
    uint32_t N;
    uint32_t K;
    uint32_t x_stride;
    uint32_t y_stride;
    int32_t accumulate;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();  // 0..15
        const uint32_t r = (uint32_t) (it.get_global_id(0) / 16u);
        if (r >= N) return;

        // Shared SIMD16 register-shuffle E2M1 LUT (x2 -> exact kvalues_mxfp4 without SLM).
        const float lut2 = archi_own::ds4_fp4::e2m1_lut_lane(lane) * 2.0f;

        float acc[NC];
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

        const uint8_t* row = W + (size_t) r * row_bytes;
        const uint32_t nb = K / kQkMxfp4;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t) b * kBlockMxfp4Bytes;
            const float d = e8m0_to_fp32_half(blk[0]);
            const uint8_t packed = blk[1u + lane];
            const float w0 = archi_own::ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (packed & 0x0Fu)) * d;
            const float w1 = archi_own::ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (packed >> 4)) * d;
            const uint32_t k0 = b * kQkMxfp4 + lane;
            const uint32_t k1 = k0 + 16u;
            for (int c = 0; c < NC; ++c) {
                const float* xc = X + (size_t) c * x_stride;
                acc[c] = sycl::fma(w0, xc[k0], acc[c]);
                acc[c] = sycl::fma(w1, xc[k1], acc[c]);
            }
        }
        for (int c = 0; c < NC; ++c) {
            const float sum = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
            if (lane == 0u) {
                float& dst = Y[(size_t) c * y_stride + r];
                dst = accumulate ? (dst + sum) : sum;
            }
        }
    }
};

/// Xe2 SIMD16 flat MXFP4 -> FP16 dequantization kernel (for XMX GEMM or direct verification).
struct Mxfp4DequantF16Kernel {
    const uint8_t* src;
    sycl::half* dst;
    uint32_t n_blocks;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t b = (uint32_t) (it.get_global_id(0) / 16u);
        if (b >= n_blocks) return;

        const float lut2 = archi_own::ds4_fp4::e2m1_lut_lane(lane) * 2.0f;
        const uint8_t* blk = src + (size_t) b * kBlockMxfp4Bytes;
        const float d = e8m0_to_fp32_half(blk[0]);
        const uint8_t packed = blk[1u + lane];
        const float w0 = archi_own::ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (packed & 0x0Fu)) * d;
        const float w1 = archi_own::ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (packed >> 4)) * d;
        dst[(size_t) b * kQkMxfp4 + lane] = sycl::half(w0);
        dst[(size_t) b * kQkMxfp4 + 16u + lane] = sycl::half(w1);
    }
};

/// Xe2 SIMD16 flat MXFP4 -> FP32 dequantization kernel (for exact 0-ULP unit verification).
struct Mxfp4DequantF32Kernel {
    const uint8_t* src;
    float* dst;
    uint32_t n_blocks;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t b = (uint32_t) (it.get_global_id(0) / 16u);
        if (b >= n_blocks) return;

        const float lut2 = archi_own::ds4_fp4::e2m1_lut_lane(lane) * 2.0f;
        const uint8_t* blk = src + (size_t) b * kBlockMxfp4Bytes;
        const float d = e8m0_to_fp32_half(blk[0]);
        const uint8_t packed = blk[1u + lane];
        const float w0 = archi_own::ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (packed & 0x0Fu)) * d;
        const float w1 = archi_own::ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (packed >> 4)) * d;
        dst[(size_t) b * kQkMxfp4 + lane] = w0;
        dst[(size_t) b * kQkMxfp4 + 16u + lane] = w1;
    }
};

template <int NC>
inline void launch_mxfp4_gemv_n(sycl::queue& q, const uint8_t* W, size_t row_bytes,
                                const float* X, float* Y, uint32_t N, uint32_t K,
                                uint32_t x_stride, uint32_t y_stride, bool accumulate) {
    const size_t wg = 256;
    const size_t gs = ((size_t) N * 16u + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg),
                       Mxfp4GemvF32Kernel<NC>{W, row_bytes, X, Y, N, K, x_stride, y_stride, accumulate ? 1 : 0});
    });
}

}  // namespace detail_mxfp4_sycl

inline void launch_mxfp4_gemv(sycl::queue& q, const uint8_t* W, size_t row_bytes,
                              const float* X, float* Y, uint32_t T, uint32_t N, uint32_t K,
                              uint32_t x_stride, uint32_t y_stride, bool accumulate = false) {
    if (T == 0u || N == 0u || K == 0u) return;
    for (uint32_t t0 = 0; t0 < T;) {
        const uint32_t rem = T - t0;
        const uint32_t take = (rem >= 8u) ? 8u : rem;
        const float* xt = X + (size_t) t0 * x_stride;
        float* yt = Y + (size_t) t0 * y_stride;
        switch (take) {
            case 8: detail_mxfp4_sycl::launch_mxfp4_gemv_n<8>(q, W, row_bytes, xt, yt, N, K, x_stride, y_stride, accumulate); break;
            case 7: detail_mxfp4_sycl::launch_mxfp4_gemv_n<7>(q, W, row_bytes, xt, yt, N, K, x_stride, y_stride, accumulate); break;
            case 6: detail_mxfp4_sycl::launch_mxfp4_gemv_n<6>(q, W, row_bytes, xt, yt, N, K, x_stride, y_stride, accumulate); break;
            case 5: detail_mxfp4_sycl::launch_mxfp4_gemv_n<5>(q, W, row_bytes, xt, yt, N, K, x_stride, y_stride, accumulate); break;
            case 4: detail_mxfp4_sycl::launch_mxfp4_gemv_n<4>(q, W, row_bytes, xt, yt, N, K, x_stride, y_stride, accumulate); break;
            case 3: detail_mxfp4_sycl::launch_mxfp4_gemv_n<3>(q, W, row_bytes, xt, yt, N, K, x_stride, y_stride, accumulate); break;
            case 2: detail_mxfp4_sycl::launch_mxfp4_gemv_n<2>(q, W, row_bytes, xt, yt, N, K, x_stride, y_stride, accumulate); break;
            default: detail_mxfp4_sycl::launch_mxfp4_gemv_n<1>(q, W, row_bytes, xt, yt, N, K, x_stride, y_stride, accumulate); break;
        }
        t0 += take;
    }
}

inline void launch_mxfp4_dequant_f16(sycl::queue& q, const uint8_t* src, sycl::half* dst, size_t n_elems) {
    if (n_elems == 0u) return;
    const uint32_t nb = (uint32_t) (n_elems / kQkMxfp4);
    const size_t wg = 256;
    const size_t gs = ((size_t) nb * 16u + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg), detail_mxfp4_sycl::Mxfp4DequantF16Kernel{src, dst, nb});
    });
}

inline void launch_mxfp4_dequant_f32(sycl::queue& q, const uint8_t* src, float* dst, size_t n_elems) {
    if (n_elems == 0u) return;
    const uint32_t nb = (uint32_t) (n_elems / kQkMxfp4);
    const size_t wg = 256;
    const size_t gs = ((size_t) nb * 16u + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg), detail_mxfp4_sycl::Mxfp4DequantF32Kernel{src, dst, nb});
    });
}

#endif  // SYCL_LANGUAGE_VERSION

}  // namespace archi_own::ds4_mxfp4
