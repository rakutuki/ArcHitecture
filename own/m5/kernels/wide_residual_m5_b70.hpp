// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/m5/kernels/wide_residual_m5_b70.hpp - Xe2 SYCL & CPU reference kernels for Mistral 5 Nano (NemoChonk):
//   * 3-stream Wide Residual init, fused HC-read + RMSNorm, and HC-mix + HC-write
//   * BF16 / F16 / F32 linear projections (SIMD16, NC=1..8 multi-token tiling)
//   * Tanh-soft-clamped Squared-ReLU: (relu(limit * tanh(x / limit)))^2  (limit = 16.0f)
//   * Standard RMSNorm, LayerNorm (with weight + bias), and elementwise add
//
// Strict invariants:
//   * Zero `#pragma clang fp contract(off)` (ContractionOff == 0).
//   * In-order SYCL queue only (never uses `h.depends_on`).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "../memory/m5_gguf_loader.hpp"
#include "../../ds4/kernels/fp4_e2m1_common_b70.hpp"

#if defined(SYCL_LANGUAGE_VERSION)
#  include <sycl/sycl.hpp>
#  include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#  include "../../kernels/xmx_gemm_b70.hpp"
#endif

#ifndef ARCHI_DEVICE_NOT_INTEL
#  define ARCHI_DEVICE_NOT_INTEL 0
#endif

namespace archi_own::m5_sycl {

// ---- Exact CPU reference primitives (shared by unit tests & golden parity) ----

inline float clamped_squared_relu_f32(float x, float clamp_scale = 16.0f) noexcept {
    if (x <= 0.0f) return 0.0f;
    const float y = (clamp_scale > 0.0f) ? (clamp_scale * std::tanh(x / clamp_scale)) : x;
    return (y > 0.0f) ? (y * y) : 0.0f;
}

inline void m5_init_streams_cpu(const float* embd, float* streams, uint32_t T, uint32_t D) noexcept {
    for (uint32_t t = 0; t < T; ++t) {
        const float* src = embd + (size_t) t * D;
        float* dst = streams + (size_t) t * 3u * D;
        for (uint32_t s = 0; s < 3u; ++s) {
            std::memcpy(dst + (size_t) s * D, src, (size_t) D * sizeof(float));
        }
    }
}

inline void m5_hc_read_rmsnorm_cpu(const float* streams, const float* hc_read, const float* norm_w,
                                   float* out, uint32_t T, uint32_t D, float eps) noexcept {
    const float w0 = hc_read[0], w1 = hc_read[1], w2 = hc_read[2];
    for (uint32_t t = 0; t < T; ++t) {
        const float* s0 = streams + ((size_t) t * 3u + 0u) * D;
        const float* s1 = streams + ((size_t) t * 3u + 1u) * D;
        const float* s2 = streams + ((size_t) t * 3u + 2u) * D;
        float* y = out + (size_t) t * D;
        double sq = 0.0;
        for (uint32_t d = 0; d < D; ++d) {
            const float v = w0 * s0[d] + w1 * s1[d] + w2 * s2[d];
            y[d] = v;
            sq += (double) v * (double) v;
        }
        const float inv = 1.0f / std::sqrt((float) (sq / (double) D) + eps);
        for (uint32_t d = 0; d < D; ++d) {
            y[d] = y[d] * inv * norm_w[d];
        }
    }
}

inline void m5_hc_write_cpu(float* streams, const float* hc_mix, const float* hc_write,
                            const float* update, uint32_t T, uint32_t D) noexcept {
    // hc_mix is [3, 3] stored row-major (GGUF ne[0]=3, ne[1]=3 -> row s, col j at hc_mix[s*3 + j]).
    for (uint32_t t = 0; t < T; ++t) {
        float* s0 = streams + ((size_t) t * 3u + 0u) * D;
        float* s1 = streams + ((size_t) t * 3u + 1u) * D;
        float* s2 = streams + ((size_t) t * 3u + 2u) * D;
        const float* u = update + (size_t) t * D;
        for (uint32_t d = 0; d < D; ++d) {
            const float x0 = s0[d], x1 = s1[d], x2 = s2[d];
            const float ud = u[d];
            s0[d] = hc_mix[0] * x0 + hc_mix[1] * x1 + hc_mix[2] * x2 + hc_write[0] * ud;
            s1[d] = hc_mix[3] * x0 + hc_mix[4] * x1 + hc_mix[5] * x2 + hc_write[1] * ud;
            s2[d] = hc_mix[6] * x0 + hc_mix[7] * x1 + hc_mix[8] * x2 + hc_write[2] * ud;
        }
    }
}

inline void m5_rmsnorm_cpu(const float* x, const float* w, float* out, uint32_t T, uint32_t D, float eps) noexcept {
    for (uint32_t t = 0; t < T; ++t) {
        const float* xt = x + (size_t) t * D;
        float* yt = out + (size_t) t * D;
        double sq = 0.0;
        for (uint32_t d = 0; d < D; ++d) sq += (double) xt[d] * (double) xt[d];
        const float inv = 1.0f / std::sqrt((float) (sq / (double) D) + eps);
        for (uint32_t d = 0; d < D; ++d) yt[d] = xt[d] * inv * w[d];
    }
}

inline void m5_layernorm_cpu(const float* x, const float* w, const float* b, float* out,
                             uint32_t T, uint32_t D, float eps) noexcept {
    for (uint32_t t = 0; t < T; ++t) {
        const float* xt = x + (size_t) t * D;
        float* yt = out + (size_t) t * D;
        double mean = 0.0;
        for (uint32_t d = 0; d < D; ++d) mean += (double) xt[d];
        mean /= (double) D;
        double var = 0.0;
        for (uint32_t d = 0; d < D; ++d) {
            const double diff = (double) xt[d] - mean;
            var += diff * diff;
        }
        const float inv = 1.0f / std::sqrt((float) (var / (double) D) + eps);
        const float mf = (float) mean;
        for (uint32_t d = 0; d < D; ++d) {
            yt[d] = (xt[d] - mf) * inv * w[d] + (b ? b[d] : 0.0f);
        }
    }
}

inline void m5_linear_cpu(const uint8_t* W, uint32_t gtype, size_t row_bytes,
                          const float* X, float* Y, uint32_t T, uint32_t N, uint32_t K,
                          uint32_t x_stride, uint32_t y_stride, bool accumulate = false) noexcept {
    for (uint32_t t = 0; t < T; ++t) {
        const float* xt = X + (size_t) t * x_stride;
        float* yt = Y + (size_t) t * y_stride;
        for (uint32_t r = 0; r < N; ++r) {
            const uint8_t* row = W + (size_t) r * row_bytes;
            double acc = 0.0;
            if (gtype == m5_io::kGgmlTypeBf16) {
                const auto* wr = reinterpret_cast<const uint16_t*>(row);
                for (uint32_t k = 0; k < K; ++k) acc += (double) m5_io::bf16_to_f32(wr[k]) * (double) xt[k];
            } else if (gtype == m5_io::kGgmlTypeF16) {
                const auto* wr = reinterpret_cast<const uint16_t*>(row);
                for (uint32_t k = 0; k < K; ++k) acc += (double) m5_io::fp16_to_f32(wr[k]) * (double) xt[k];
            } else {
                const auto* wr = reinterpret_cast<const float*>(row);
                for (uint32_t k = 0; k < K; ++k) acc += (double) wr[k] * (double) xt[k];
            }
            yt[r] = accumulate ? (yt[r] + (float) acc) : (float) acc;
        }
    }
}

inline void m5_linear_fp8_row_cpu(const uint8_t* W_fp8, const float* row_scales,
                                  const float* X, float* Y, uint32_t T, uint32_t N, uint32_t K,
                                  uint32_t x_stride, uint32_t y_stride, bool accumulate = false) noexcept {
    for (uint32_t t = 0; t < T; ++t) {
        const float* xt = X + (size_t) t * x_stride;
        float* yt = Y + (size_t) t * y_stride;
        for (uint32_t r = 0; r < N; ++r) {
            const uint8_t* row = W_fp8 + (size_t) r * K;
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                acc += (double) archi_own::ds4_fp4::fp8_e4m3_to_f32(row[k]) * (double) xt[k];
            }
            const float val = (float) acc * row_scales[r];
            yt[r] = accumulate ? (yt[r] + val) : val;
        }
    }
}

#if defined(SYCL_LANGUAGE_VERSION)

namespace detail_m5_wr {

inline float dev_bf16_to_f32(uint16_t b) noexcept {
    return sycl::bit_cast<float>(((uint32_t) b) << 16);
}

inline float dev_f16_to_f32(uint16_t h) noexcept {
    return (float) sycl::bit_cast<sycl::half>(h);
}

inline uint16_t dev_f32_to_bf16_bits(float f) noexcept {
    const uint32_t bits = sycl::bit_cast<uint32_t>(f);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t) ((bits >> 16) | 0x0040u);
    }
    const uint32_t rb = 0x00007FFFu + ((bits >> 16) & 1u);
    return (uint16_t) ((bits + rb) >> 16);
}

inline sycl::ext::oneapi::bfloat16 dev_f32_to_bf16(float f) noexcept {
    return sycl::bit_cast<sycl::ext::oneapi::bfloat16>(dev_f32_to_bf16_bits(f));
}

inline float fast_fp8_e4m3_to_f32(uint32_t b) noexcept {
    const uint32_t ax = b & 0x7Fu;
    const uint32_t s = (b & 0x80u) << 24;
    const float norm_f = sycl::bit_cast<float>(s | ((ax + 960u) << 20));
    const float sub_f = (norm_f - sycl::bit_cast<float>(s | 0x3C000000u)) * 2.0f;
    const float v = ((b & 0x78u) == 0u) ? sub_f : norm_f;
    return (ax == 0x7Fu) ? 0.0f : v;
}

inline sycl::ext::oneapi::bfloat16 fast_fp8_e4m3_to_bf16(uint32_t b) noexcept {
    return sycl::bit_cast<sycl::ext::oneapi::bfloat16>(
        (uint16_t) (sycl::bit_cast<uint32_t>(fast_fp8_e4m3_to_f32(b)) >> 16));
}

inline uint16_t fast_fp8_e4m3_to_bf16_bits(uint32_t b) noexcept {
    return (uint16_t) (sycl::bit_cast<uint32_t>(fast_fp8_e4m3_to_f32(b)) >> 16);
}

inline bool m5_device_supports_bf16_xmx(const sycl::device& dev) noexcept {
#if ARCHI_DEVICE_NOT_INTEL
    (void) dev;
    return false;
#else
    if (const char* env = std::getenv("ARCHI_M5_DISABLE_XMX")) {
        if (env[0] == '1' && env[1] == '\0') return false;
    }
    try {
        if (!dev.is_gpu()) return false;
        const uint32_t vid = dev.get_info<sycl::info::device::vendor_id>();
        if (vid != 0x8086u) return false;
        const auto caps = dev.get_info<sycl::ext::oneapi::experimental::info::device::matrix_combinations>();
        for (const auto& c : caps) {
            const uint32_t em = c.max_msize ? (uint32_t) c.max_msize : (uint32_t) c.msize;
            const uint32_t en = c.max_nsize ? (uint32_t) c.max_nsize : (uint32_t) c.nsize;
            const uint32_t ek = c.max_ksize ? (uint32_t) c.max_ksize : (uint32_t) c.ksize;
            if (c.atype == sycl::ext::oneapi::experimental::matrix::matrix_type::bf16 &&
                c.btype == sycl::ext::oneapi::experimental::matrix::matrix_type::bf16 &&
                c.ctype == sycl::ext::oneapi::experimental::matrix::matrix_type::fp32 &&
                c.dtype == sycl::ext::oneapi::experimental::matrix::matrix_type::fp32 &&
                em >= 8u && en >= 16u && ek >= 16u) {
                return true;
            }
        }
    } catch (...) {
    }
    return false;
#endif
}

inline bool m5_device_supports_bf16_xmx_cached(const sycl::device& dev) noexcept {
    static sycl::device cached_dev;
    static bool cached_valid = false;
    static bool cached_res = false;
    if (!cached_valid || !(cached_dev == dev)) {
        cached_dev = dev;
        cached_res = m5_device_supports_bf16_xmx(dev);
        cached_valid = true;
    }
    return cached_res;
}

struct InitStreamsKernel {
    const float* embd;   // [T, D]
    float* streams;      // [T, 3, D]
    uint32_t T;
    uint32_t D;

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t gid = (uint32_t) it.get_global_id(0);
        const uint32_t total = T * D;
        if (gid >= total) return;
        const uint32_t t = gid / D;
        const uint32_t d = gid % D;
        const float v = embd[gid];
        float* dst = streams + (size_t) t * 3u * D + d;
        dst[0u] = v;
        dst[D] = v;
        dst[2u * D] = v;
    }
};

struct HcReadRmsNormKernel {
    const float* streams;   // [T, 3, D]
    const float* hc_read;   // [3]
    const float* norm_w;    // [D]
    float* out;             // [T, D]
    uint32_t T;
    uint32_t D;
    float eps;
    sycl::local_accessor<float, 1> smem;  // [16]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t t = (uint32_t) it.get_group(0);
        if (t >= T) return;
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);  // 256
        const float w0 = hc_read[0], w1 = hc_read[1], w2 = hc_read[2];
        const float* s0 = streams + ((size_t) t * 3u + 0u) * D;
        const float* s1 = streams + ((size_t) t * 3u + 1u) * D;
        const float* s2 = streams + ((size_t) t * 3u + 2u) * D;
        float* yt = out + (size_t) t * D;

        float sq = 0.0f;
        for (uint32_t d = lid; d < D; d += lsz) {
            const float v = sycl::fma(w2, s2[d], sycl::fma(w1, s1[d], w0 * s0[d]));
            yt[d] = v;
            sq = sycl::fma(v, v, sq);
        }
        auto sg = it.get_sub_group();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
        if (lane == 0u) smem[sg_id] = sq;
        sycl::group_barrier(it.get_group());
        if (lid == 0u) {
            float tot = 0.0f;
            const uint32_t nsg = lsz / 16u;
            for (uint32_t k = 0; k < nsg; ++k) tot += smem[k];
            smem[0] = sycl::rsqrt(tot / (float) D + eps);
        }
        sycl::group_barrier(it.get_group());
        const float inv = smem[0];
        for (uint32_t d = lid; d < D; d += lsz) {
            yt[d] = yt[d] * inv * norm_w[d];
        }
    }
};

struct HcWriteKernel {
    float* streams;          // [T, 3, D]
    const float* hc_mix;     // [9]
    const float* hc_write;   // [3]
    const float* update;     // [T, D]
    uint32_t T;
    uint32_t D;

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t gid = (uint32_t) it.get_global_id(0);
        if (gid >= T * D) return;
        const uint32_t t = gid / D;
        const uint32_t d = gid % D;
        float* base = streams + (size_t) t * 3u * D + d;
        const float x0 = base[0u];
        const float x1 = base[D];
        const float x2 = base[2u * D];
        const float u = update[gid];
        base[0u]     = hc_mix[0] * x0 + hc_mix[1] * x1 + hc_mix[2] * x2 + hc_write[0] * u;
        base[D]      = hc_mix[3] * x0 + hc_mix[4] * x1 + hc_mix[5] * x2 + hc_write[1] * u;
        base[2u * D] = hc_mix[6] * x0 + hc_mix[7] * x1 + hc_mix[8] * x2 + hc_write[2] * u;
    }
};

struct RmsNormKernel {
    const float* x;
    const float* w;
    float* out;
    uint32_t T;
    uint32_t D;
    float eps;
    sycl::local_accessor<float, 1> smem;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t t = (uint32_t) it.get_group(0);
        if (t >= T) return;
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);
        const float* xt = x + (size_t) t * D;
        float* yt = out + (size_t) t * D;
        float sq = 0.0f;
        for (uint32_t d = lid; d < D; d += lsz) {
            const float v = xt[d];
            sq = sycl::fma(v, v, sq);
        }
        auto sg = it.get_sub_group();
        sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
        if (sg.get_local_linear_id() == 0u) smem[sg.get_group_linear_id()] = sq;
        sycl::group_barrier(it.get_group());
        if (lid == 0u) {
            float tot = 0.0f;
            const uint32_t nsg = lsz / 16u;
            for (uint32_t k = 0; k < nsg; ++k) tot += smem[k];
            smem[0] = sycl::rsqrt(tot / (float) D + eps);
        }
        sycl::group_barrier(it.get_group());
        const float inv = smem[0];
        for (uint32_t d = lid; d < D; d += lsz) {
            yt[d] = xt[d] * inv * w[d];
        }
    }
};

struct LayerNormKernel {
    const float* x;
    const float* w;
    const float* b;
    float* out;
    uint32_t T;
    uint32_t D;
    float eps;
    uint32_t x_stride;
    uint32_t y_stride;
    sycl::local_accessor<float, 1> smem;  // [32]: [0..15] sum, [16..31] var

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t t = (uint32_t) it.get_group(0);
        if (t >= T) return;
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);
        const float* xt = x + (size_t) t * x_stride;
        float* yt = out + (size_t) t * y_stride;
        auto sg = it.get_sub_group();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t nsg = lsz / 16u;

        float sum = 0.0f;
        for (uint32_t d = lid; d < D; d += lsz) sum += xt[d];
        sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
        if (lane == 0u) smem[sg_id] = sum;
        sycl::group_barrier(it.get_group());
        if (lid == 0u) {
            float tot = 0.0f;
            for (uint32_t k = 0; k < nsg; ++k) tot += smem[k];
            smem[0] = tot / (float) D;
        }
        sycl::group_barrier(it.get_group());
        const float mean = smem[0];

        float var = 0.0f;
        for (uint32_t d = lid; d < D; d += lsz) {
            const float diff = xt[d] - mean;
            var = sycl::fma(diff, diff, var);
        }
        var = sycl::reduce_over_group(sg, var, sycl::plus<float>());
        if (lane == 0u) smem[16u + sg_id] = var;
        sycl::group_barrier(it.get_group());
        if (lid == 0u) {
            float tot = 0.0f;
            for (uint32_t k = 0; k < nsg; ++k) tot += smem[16u + k];
            smem[16u] = sycl::rsqrt(tot / (float) D + eps);
        }
        sycl::group_barrier(it.get_group());
        const float inv = smem[16u];
        for (uint32_t d = lid; d < D; d += lsz) {
            yt[d] = (xt[d] - mean) * inv * w[d] + (b ? b[d] : 0.0f);
        }
    }
};

struct ClampedSqReluKernel {
    float* x;
    uint32_t n;
    float clamp_scale;

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t i = (uint32_t) it.get_global_id(0);
        if (i >= n) return;
        const float v = x[i];
        if (v <= 0.0f) {
            x[i] = 0.0f;
        } else {
            const float y = (clamp_scale > 0.0f) ? (clamp_scale * sycl::tanh(v / clamp_scale)) : v;
            x[i] = (y > 0.0f) ? (y * y) : 0.0f;
        }
    }
};

struct AddKernel {
    float* dst;
    const float* src;
    uint32_t n;

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t i = (uint32_t) it.get_global_id(0);
        if (i < n) dst[i] += src[i];
    }
};

/// Xe2 SIMD16 BF16 GEMV (T == 1): zero SLM, zero barrier, L1-cached sycl::float4 X + coalesced sycl::uint2 W.
template <int RPerSg>
struct Bf16GemvT1FastKernel {
    const uint16_t* W;   // [N, K] BF16
    const float* X;      // [K]
    float* Y;            // [N]
    uint32_t N;
    uint32_t K;
    int32_t accumulate;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t r0 = (uint32_t) (it.get_global_id(0) / 16u) * (uint32_t) RPerSg;
        if (r0 >= N) return;

        const bool all_rows = (r0 + (uint32_t) RPerSg <= N);
        float acc[RPerSg];
        for (int dr = 0; dr < RPerSg; ++dr) acc[dr] = 0.0f;

        if ((K & 63u) == 0u && (((uintptr_t) X & 15u) == 0u) && all_rows) {
            const sycl::float4* x4 = reinterpret_cast<const sycl::float4*>(X);
            const sycl::uint2* wr0 = reinterpret_cast<const sycl::uint2*>(W + (size_t) r0 * K);
            const sycl::uint2* wr1 = (RPerSg > 1) ? reinterpret_cast<const sycl::uint2*>(W + (size_t) (r0 + 1u) * K) : nullptr;
            const uint32_t kq_end = K >> 2;  // 4 BF16 (8 B) + 1 float4 per step

            auto step_one = [&](uint32_t kq) {
                const sycl::float4 xv = x4[kq];
                const sycl::uint2 p0 = wr0[kq];
                const uint32_t a0 = p0.x(), b0 = p0.y();
                acc[0] = sycl::fma(dev_bf16_to_f32((uint16_t) (a0 & 0xFFFFu)), xv.x(), acc[0]);
                acc[0] = sycl::fma(dev_bf16_to_f32((uint16_t) (a0 >> 16)),      xv.y(), acc[0]);
                acc[0] = sycl::fma(dev_bf16_to_f32((uint16_t) (b0 & 0xFFFFu)), xv.z(), acc[0]);
                acc[0] = sycl::fma(dev_bf16_to_f32((uint16_t) (b0 >> 16)),      xv.w(), acc[0]);
                if constexpr (RPerSg > 1) {
                    const sycl::uint2 p1 = wr1[kq];
                    const uint32_t a1 = p1.x(), b1 = p1.y();
                    acc[1] = sycl::fma(dev_bf16_to_f32((uint16_t) (a1 & 0xFFFFu)), xv.x(), acc[1]);
                    acc[1] = sycl::fma(dev_bf16_to_f32((uint16_t) (a1 >> 16)),      xv.y(), acc[1]);
                    acc[1] = sycl::fma(dev_bf16_to_f32((uint16_t) (b1 & 0xFFFFu)), xv.z(), acc[1]);
                    acc[1] = sycl::fma(dev_bf16_to_f32((uint16_t) (b1 >> 16)),      xv.w(), acc[1]);
                }
            };

            uint32_t kq = lane;
            for (; kq + 16u < kq_end; kq += 32u) {
                step_one(kq);
                step_one(kq + 16u);
            }
            if (kq < kq_end) {
                step_one(kq);
            }
        } else {
            const uint32_t nr = all_rows ? (uint32_t) RPerSg : (N - r0);
            for (uint32_t k = lane; k < K; k += 16u) {
                const float xv = X[k];
                for (uint32_t dr = 0; dr < nr; ++dr) {
                    acc[dr] = sycl::fma(dev_bf16_to_f32(W[(size_t) (r0 + dr) * K + k]), xv, acc[dr]);
                }
            }
        }

        const uint32_t nr = all_rows ? (uint32_t) RPerSg : (N - r0);
        for (uint32_t dr = 0; dr < nr; ++dr) {
            const float s = sycl::reduce_over_group(sg, acc[dr], sycl::plus<float>());
            if (lane == 0u) Y[r0 + dr] = accumulate ? (Y[r0 + dr] + s) : s;
        }
    }
};

/// Xe2 SIMD16 BF16 GEMV: Y[NC, N] = X[NC, K] @ W[N, K]^T (coalesced uint32 2xBF16 loads when K is even).
template <int NC>
struct Bf16GemvKernel {
    const uint16_t* W;   // [N, K] BF16
    const float* X;      // [NC, K] stride x_stride
    float* Y;            // [NC, N] stride y_stride
    uint32_t N;
    uint32_t K;
    uint32_t x_stride;
    uint32_t y_stride;
    int32_t accumulate;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t r = (uint32_t) (it.get_global_id(0) / 16u);
        if (r >= N) return;

        float acc[NC];
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

        const uint16_t* row = W + (size_t) r * K;
        if ((K & 63u) == 0u && (((uintptr_t) row & 7u) == 0u) && (((uintptr_t) X & 15u) == 0u) && ((x_stride & 3u) == 0u)) {
            // Exact 0-ULP match with Bf16GemvT1FastKernel (4 BF16s = uint2 + float4 X per iter), 1x BF16 decode across NC!
            const sycl::uint2* row4 = reinterpret_cast<const sycl::uint2*>(row);
            const uint32_t kq_end = K >> 2;
            for (uint32_t kq = lane; kq < kq_end; kq += 16u) {
                const sycl::uint2 pv = row4[kq];
                const uint32_t a0 = pv.x(), b0 = pv.y();
                const float w0 = dev_bf16_to_f32((uint16_t) (a0 & 0xFFFFu));
                const float w1 = dev_bf16_to_f32((uint16_t) (a0 >> 16));
                const float w2 = dev_bf16_to_f32((uint16_t) (b0 & 0xFFFFu));
                const float w3 = dev_bf16_to_f32((uint16_t) (b0 >> 16));
                for (int c = 0; c < NC; ++c) {
                    const sycl::float4* x4 = reinterpret_cast<const sycl::float4*>(X + (size_t) c * x_stride);
                    const sycl::float4 xv = x4[kq];
                    float a = acc[c];
                    a = sycl::fma(w0, xv.x(), a);
                    a = sycl::fma(w1, xv.y(), a);
                    a = sycl::fma(w2, xv.z(), a);
                    a = sycl::fma(w3, xv.w(), a);
                    acc[c] = a;
                }
            }
        } else if ((K & 31u) == 0u) {
            const uint32_t* row2 = reinterpret_cast<const uint32_t*>(row);
            const uint32_t k_pairs = K >> 1;
            for (uint32_t kp = lane; kp < k_pairs; kp += 16u) {
                const uint32_t packed = row2[kp];
                const float w0 = dev_bf16_to_f32((uint16_t) (packed & 0xFFFFu));
                const float w1 = dev_bf16_to_f32((uint16_t) (packed >> 16));
                const uint32_t k0 = kp << 1;
                for (int c = 0; c < NC; ++c) {
                    const float* xc = X + (size_t) c * x_stride;
                    acc[c] = sycl::fma(w0, xc[k0], acc[c]);
                    acc[c] = sycl::fma(w1, xc[k0 + 1u], acc[c]);
                }
            }
        } else {
            for (uint32_t k = lane; k < K; k += 16u) {
                const float wv = dev_bf16_to_f32(row[k]);
                for (int c = 0; c < NC; ++c) {
                    acc[c] = sycl::fma(wv, X[(size_t) c * x_stride + k], acc[c]);
                }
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

template <int NC>
struct F32GemvKernel {
    const float* W;
    const float* X;
    float* Y;
    uint32_t N;
    uint32_t K;
    uint32_t x_stride;
    uint32_t y_stride;
    int32_t accumulate;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t r = (uint32_t) (it.get_global_id(0) / 16u);
        if (r >= N) return;
        float acc[NC];
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
        const float* row = W + (size_t) r * K;
        for (uint32_t k = lane; k < K; k += 16u) {
            const float wv = row[k];
            for (int c = 0; c < NC; ++c) {
                acc[c] = sycl::fma(wv, X[(size_t) c * x_stride + k], acc[c]);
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

template <int NC>
struct F16GemvKernel {
    const uint16_t* W;
    const float* X;
    float* Y;
    uint32_t N;
    uint32_t K;
    uint32_t x_stride;
    uint32_t y_stride;
    int32_t accumulate;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t r = (uint32_t) (it.get_global_id(0) / 16u);
        if (r >= N) return;
        float acc[NC];
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
        const uint16_t* row = W + (size_t) r * K;
        for (uint32_t k = lane; k < K; k += 16u) {
            const float wv = dev_f16_to_f32(row[k]);
            for (int c = 0; c < NC; ++c) {
                acc[c] = sycl::fma(wv, X[(size_t) c * x_stride + k], acc[c]);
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

/// Xe2 SIMD16 Per-Row Scaled FP8 E4M3FN GEMV (T == 1):
/// ZERO SLM LUT (eliminates 16-way bank conflicts), ZERO group_barrier, L1-cached float4 X, 2x unrolled uint32 W.
template <int RPerSg>
struct Fp8RowGemvT1FastKernel {
    const uint8_t* W;         // [N, K] FP8 E4M3FN
    const float* row_scales;  // [N] FP32
    const float* X;           // [K]
    float* Y;                 // [N]
    uint32_t N;
    uint32_t K;
    int32_t accumulate;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t r0 = (uint32_t) (it.get_global_id(0) / 16u) * (uint32_t) RPerSg;
        if (r0 >= N) return;

        const bool all_rows = (r0 + (uint32_t) RPerSg <= N);
        float acc[RPerSg];
        for (int dr = 0; dr < RPerSg; ++dr) acc[dr] = 0.0f;

        if ((K & 255u) == 0u && (((uintptr_t) X & 15u) == 0u) && (((uintptr_t) W & 15u) == 0u) && all_rows) {
            const sycl::float4* x4 = reinterpret_cast<const sycl::float4*>(X);
            const sycl::uint4* wv[RPerSg]{};
            for (int dr = 0; dr < RPerSg; ++dr) {
                wv[dr] = reinterpret_cast<const sycl::uint4*>(W + (size_t) (r0 + (uint32_t) dr) * K);
            }
            const uint32_t kv_end = K >> 4;  // 16 FP8 (16 B = uint4) + 4 float4 per lane per step
            auto accum_u32 = [](uint32_t p, const sycl::float4& xv, float& a) {
                a = sycl::fma(fast_fp8_e4m3_to_f32(p & 0xFFu),         xv.x(), a);
                a = sycl::fma(fast_fp8_e4m3_to_f32((p >> 8) & 0xFFu),  xv.y(), a);
                a = sycl::fma(fast_fp8_e4m3_to_f32((p >> 16) & 0xFFu), xv.z(), a);
                a = sycl::fma(fast_fp8_e4m3_to_f32(p >> 24),           xv.w(), a);
            };
            for (uint32_t kv = lane; kv < kv_end; kv += 16u) {
                const uint32_t xq0 = kv << 2;
                const sycl::float4 xv0 = x4[xq0 + 0u];
                const sycl::float4 xv1 = x4[xq0 + 1u];
                const sycl::float4 xv2 = x4[xq0 + 2u];
                const sycl::float4 xv3 = x4[xq0 + 3u];
                for (int dr = 0; dr < RPerSg; ++dr) {
                    const sycl::uint4 pv = wv[dr][kv];
                    accum_u32(pv.x(), xv0, acc[dr]);
                    accum_u32(pv.y(), xv1, acc[dr]);
                    accum_u32(pv.z(), xv2, acc[dr]);
                    accum_u32(pv.w(), xv3, acc[dr]);
                }
            }
        } else if ((K & 63u) == 0u && (((uintptr_t) X & 15u) == 0u) && all_rows) {
            const sycl::float4* x4 = reinterpret_cast<const sycl::float4*>(X);
            const uint32_t* wv[RPerSg]{};
            for (int dr = 0; dr < RPerSg; ++dr) {
                wv[dr] = reinterpret_cast<const uint32_t*>(W + (size_t) (r0 + (uint32_t) dr) * K);
            }
            const uint32_t kq_end = K >> 2;  // 4 FP8 (4 B) + 1 float4 per step

            auto step_one = [&](uint32_t kq) {
                const sycl::float4 xv = x4[kq];
                for (int dr = 0; dr < RPerSg; ++dr) {
                    const uint32_t p = wv[dr][kq];
                    acc[dr] = sycl::fma(fast_fp8_e4m3_to_f32(p & 0xFFu),         xv.x(), acc[dr]);
                    acc[dr] = sycl::fma(fast_fp8_e4m3_to_f32((p >> 8) & 0xFFu),  xv.y(), acc[dr]);
                    acc[dr] = sycl::fma(fast_fp8_e4m3_to_f32((p >> 16) & 0xFFu), xv.z(), acc[dr]);
                    acc[dr] = sycl::fma(fast_fp8_e4m3_to_f32(p >> 24),           xv.w(), acc[dr]);
                }
            };

            uint32_t kq = lane;
            for (; kq + 16u < kq_end; kq += 32u) {
                step_one(kq);
                step_one(kq + 16u);
            }
            if (kq < kq_end) {
                step_one(kq);
            }
        } else {
            const uint32_t nr = all_rows ? (uint32_t) RPerSg : (N - r0);
            for (uint32_t k = lane; k < K; k += 16u) {
                const float xv = X[k];
                for (uint32_t dr = 0; dr < nr; ++dr) {
                    acc[dr] = sycl::fma(fast_fp8_e4m3_to_f32(W[(size_t) (r0 + dr) * K + k]), xv, acc[dr]);
                }
            }
        }

        const uint32_t nr = all_rows ? (uint32_t) RPerSg : (N - r0);
        for (uint32_t dr = 0; dr < nr; ++dr) {
            const float s = sycl::reduce_over_group(sg, acc[dr], sycl::plus<float>()) * row_scales[r0 + dr];
            if (lane == 0u) Y[r0 + dr] = accumulate ? (Y[r0 + dr] + s) : s;
        }
    }
};

template <int NC>
struct Fp8RowGemvKernel {
    const uint8_t* W;         // [N, K] FP8 E4M3FN
    const float* row_scales;  // [N] FP32
    const float* X;           // [NC, K] stride x_stride
    float* Y;                 // [NC, N] stride y_stride
    uint32_t N;
    uint32_t K;
    uint32_t x_stride;
    uint32_t y_stride;
    int32_t accumulate;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t r = (uint32_t) (it.get_global_id(0) / 16u);
        if (r >= N) return;

        float acc[NC];
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

        const uint8_t* row = W + (size_t) r * K;
        if ((K & 255u) == 0u && (((uintptr_t) row & 15u) == 0u) && (((uintptr_t) X & 15u) == 0u) && ((x_stride & 3u) == 0u)) {
            const sycl::uint4* row16 = reinterpret_cast<const sycl::uint4*>(row);
            const uint32_t kv_end = K >> 4;
            for (uint32_t kv = lane; kv < kv_end; kv += 16u) {
                const sycl::uint4 pv = row16[kv];
                // Decode all 16 FP8 weights ONCE and reuse across all NC verify tokens (4-5x fewer ALU ops, 0-ULP identical!)
                const uint32_t p0 = pv.x(), p1 = pv.y(), p2 = pv.z(), p3 = pv.w();
                const float w00 = fast_fp8_e4m3_to_f32(p0 & 0xFFu);
                const float w01 = fast_fp8_e4m3_to_f32((p0 >> 8) & 0xFFu);
                const float w02 = fast_fp8_e4m3_to_f32((p0 >> 16) & 0xFFu);
                const float w03 = fast_fp8_e4m3_to_f32(p0 >> 24);
                const float w10 = fast_fp8_e4m3_to_f32(p1 & 0xFFu);
                const float w11 = fast_fp8_e4m3_to_f32((p1 >> 8) & 0xFFu);
                const float w12 = fast_fp8_e4m3_to_f32((p1 >> 16) & 0xFFu);
                const float w13 = fast_fp8_e4m3_to_f32(p1 >> 24);
                const float w20 = fast_fp8_e4m3_to_f32(p2 & 0xFFu);
                const float w21 = fast_fp8_e4m3_to_f32((p2 >> 8) & 0xFFu);
                const float w22 = fast_fp8_e4m3_to_f32((p2 >> 16) & 0xFFu);
                const float w23 = fast_fp8_e4m3_to_f32(p2 >> 24);
                const float w30 = fast_fp8_e4m3_to_f32(p3 & 0xFFu);
                const float w31 = fast_fp8_e4m3_to_f32((p3 >> 8) & 0xFFu);
                const float w32 = fast_fp8_e4m3_to_f32((p3 >> 16) & 0xFFu);
                const float w33 = fast_fp8_e4m3_to_f32(p3 >> 24);
                const uint32_t xq0 = kv << 2;
                for (int c = 0; c < NC; ++c) {
                    const sycl::float4* x4 = reinterpret_cast<const sycl::float4*>(X + (size_t) c * x_stride);
                    const sycl::float4 xv0 = x4[xq0 + 0u];
                    const sycl::float4 xv1 = x4[xq0 + 1u];
                    const sycl::float4 xv2 = x4[xq0 + 2u];
                    const sycl::float4 xv3 = x4[xq0 + 3u];
                    float a = acc[c];
                    a = sycl::fma(w00, xv0.x(), a); a = sycl::fma(w01, xv0.y(), a);
                    a = sycl::fma(w02, xv0.z(), a); a = sycl::fma(w03, xv0.w(), a);
                    a = sycl::fma(w10, xv1.x(), a); a = sycl::fma(w11, xv1.y(), a);
                    a = sycl::fma(w12, xv1.z(), a); a = sycl::fma(w13, xv1.w(), a);
                    a = sycl::fma(w20, xv2.x(), a); a = sycl::fma(w21, xv2.y(), a);
                    a = sycl::fma(w22, xv2.z(), a); a = sycl::fma(w23, xv2.w(), a);
                    a = sycl::fma(w30, xv3.x(), a); a = sycl::fma(w31, xv3.y(), a);
                    a = sycl::fma(w32, xv3.z(), a); a = sycl::fma(w33, xv3.w(), a);
                    acc[c] = a;
                }
            }
        } else if ((K & 63u) == 0u && (((uintptr_t) row & 3u) == 0u)) {
            const uint32_t* row4 = reinterpret_cast<const uint32_t*>(row);
            const uint32_t k_quads = K >> 2;
            for (uint32_t kq = lane; kq < k_quads; kq += 16u) {
                const uint32_t packed = row4[kq];
                const float w0 = fast_fp8_e4m3_to_f32(packed & 0xFFu);
                const float w1 = fast_fp8_e4m3_to_f32((packed >> 8) & 0xFFu);
                const float w2 = fast_fp8_e4m3_to_f32((packed >> 16) & 0xFFu);
                const float w3 = fast_fp8_e4m3_to_f32(packed >> 24);
                const uint32_t k0 = kq << 2;
                for (int c = 0; c < NC; ++c) {
                    const float* xc = X + (size_t) c * x_stride + k0;
                    acc[c] = sycl::fma(w0, xc[0], acc[c]);
                    acc[c] = sycl::fma(w1, xc[1], acc[c]);
                    acc[c] = sycl::fma(w2, xc[2], acc[c]);
                    acc[c] = sycl::fma(w3, xc[3], acc[c]);
                }
            }
        } else {
            for (uint32_t k = lane; k < K; k += 16u) {
                const float wv = fast_fp8_e4m3_to_f32(row[k]);
                for (int c = 0; c < NC; ++c) {
                    acc[c] = sycl::fma(wv, X[(size_t) c * x_stride + k], acc[c]);
                }
            }
        }
        const float rs = row_scales[r];
        for (int c = 0; c < NC; ++c) {
            const float sum = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>()) * rs;
            if (lane == 0u) {
                float& dst = Y[(size_t) c * y_stride + r];
                dst = accumulate ? (dst + sum) : sum;
            }
        }
    }
};

/// Phase M5-XT4: 2-row-per-subgroup Per-Row FP8 multi-token Verify GEMV (halves X float4 loads while
/// preserving bit-exact 0-ULP FP32 FMA order vs Fp8RowGemvKernel<NC> and keeping GRF footprint minimal).
template <int NC, int RPerSg>
struct Fp8RowGemvMultiRowKernel {
    const uint8_t* W;         // [N, K] FP8 E4M3FN
    const float* row_scales;  // [N] FP32
    const float* X;           // [NC, K] stride x_stride
    float* Y;                 // [NC, N] stride y_stride
    uint32_t N;
    uint32_t K;
    uint32_t x_stride;
    uint32_t y_stride;
    int32_t accumulate;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t r0 = (uint32_t) (it.get_global_id(0) / 16u) * (uint32_t) RPerSg;
        if (r0 >= N) return;

        const bool all_rows = (r0 + (uint32_t) RPerSg <= N);
        float acc[RPerSg][NC];
#pragma unroll
        for (int dr = 0; dr < RPerSg; ++dr)
#pragma unroll
            for (int c = 0; c < NC; ++c) acc[dr][c] = 0.0f;

        if ((K & 255u) == 0u && (((uintptr_t) W & 15u) == 0u) && (((uintptr_t) X & 15u) == 0u) &&
            ((x_stride & 3u) == 0u)) {
            const sycl::uint4* wv[RPerSg]{};
#pragma unroll
            for (int dr = 0; dr < RPerSg; ++dr) {
                const uint32_t rr = (r0 + (uint32_t) dr < N) ? (r0 + (uint32_t) dr) : r0;
                wv[dr] = reinterpret_cast<const sycl::uint4*>(W + (size_t) rr * K);
            }
            const uint32_t kv_end = K >> 4;
            for (uint32_t kv = lane; kv < kv_end; kv += 16u) {
                sycl::uint4 pv[RPerSg];
#pragma unroll
                for (int dr = 0; dr < RPerSg; ++dr) pv[dr] = wv[dr][kv];

                const uint32_t xq0 = kv << 2;
                auto step_u32 = [&](uint32_t q_idx, const uint32_t* p_rows) {
                    float w0[RPerSg], w1[RPerSg], w2[RPerSg], w3[RPerSg];
#pragma unroll
                    for (int dr = 0; dr < RPerSg; ++dr) {
                        const uint32_t p = p_rows[dr];
                        w0[dr] = fast_fp8_e4m3_to_f32(p & 0xFFu);
                        w1[dr] = fast_fp8_e4m3_to_f32((p >> 8) & 0xFFu);
                        w2[dr] = fast_fp8_e4m3_to_f32((p >> 16) & 0xFFu);
                        w3[dr] = fast_fp8_e4m3_to_f32(p >> 24);
                    }
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const sycl::float4* x4 = reinterpret_cast<const sycl::float4*>(X + (size_t) c * x_stride);
                        const sycl::float4 xv = x4[xq0 + q_idx];
#pragma unroll
                        for (int dr = 0; dr < RPerSg; ++dr) {
                            float a = acc[dr][c];
                            a = sycl::fma(w0[dr], xv.x(), a);
                            a = sycl::fma(w1[dr], xv.y(), a);
                            a = sycl::fma(w2[dr], xv.z(), a);
                            a = sycl::fma(w3[dr], xv.w(), a);
                            acc[dr][c] = a;
                        }
                    }
                };
                uint32_t p0[RPerSg], p1[RPerSg], p2[RPerSg], p3[RPerSg];
#pragma unroll
                for (int dr = 0; dr < RPerSg; ++dr) {
                    p0[dr] = pv[dr].x(); p1[dr] = pv[dr].y(); p2[dr] = pv[dr].z(); p3[dr] = pv[dr].w();
                }
                step_u32(0u, p0);
                step_u32(1u, p1);
                step_u32(2u, p2);
                step_u32(3u, p3);
            }
        } else if ((K & 63u) == 0u && (((uintptr_t) W & 3u) == 0u)) {
            const uint32_t* wv[RPerSg]{};
#pragma unroll
            for (int dr = 0; dr < RPerSg; ++dr) {
                const uint32_t rr = (r0 + (uint32_t) dr < N) ? (r0 + (uint32_t) dr) : r0;
                wv[dr] = reinterpret_cast<const uint32_t*>(W + (size_t) rr * K);
            }
            const uint32_t k_quads = K >> 2;
            for (uint32_t kq = lane; kq < k_quads; kq += 16u) {
                float w0[RPerSg], w1[RPerSg], w2[RPerSg], w3[RPerSg];
#pragma unroll
                for (int dr = 0; dr < RPerSg; ++dr) {
                    const uint32_t p = wv[dr][kq];
                    w0[dr] = fast_fp8_e4m3_to_f32(p & 0xFFu);
                    w1[dr] = fast_fp8_e4m3_to_f32((p >> 8) & 0xFFu);
                    w2[dr] = fast_fp8_e4m3_to_f32((p >> 16) & 0xFFu);
                    w3[dr] = fast_fp8_e4m3_to_f32(p >> 24);
                }
                const uint32_t k0 = kq << 2;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const float* xc = X + (size_t) c * x_stride + k0;
                    const float x0 = xc[0], x1 = xc[1], x2 = xc[2], x3 = xc[3];
#pragma unroll
                    for (int dr = 0; dr < RPerSg; ++dr) {
                        float a = acc[dr][c];
                        a = sycl::fma(w0[dr], x0, a);
                        a = sycl::fma(w1[dr], x1, a);
                        a = sycl::fma(w2[dr], x2, a);
                        a = sycl::fma(w3[dr], x3, a);
                        acc[dr][c] = a;
                    }
                }
            }
        } else {
            const uint32_t nr = all_rows ? (uint32_t) RPerSg : (N - r0);
            for (uint32_t k = lane; k < K; k += 16u) {
                for (int c = 0; c < NC; ++c) {
                    const float xv = X[(size_t) c * x_stride + k];
                    for (uint32_t dr = 0u; dr < nr; ++dr) {
                        acc[dr][c] = sycl::fma(fast_fp8_e4m3_to_f32(W[(size_t) (r0 + dr) * K + k]), xv, acc[dr][c]);
                    }
                }
            }
        }

        const uint32_t nr = all_rows ? (uint32_t) RPerSg : (N - r0);
        for (uint32_t dr = 0u; dr < nr; ++dr) {
            const uint32_t r = r0 + dr;
            const float rs = row_scales[r];
            for (int c = 0; c < NC; ++c) {
                const float sum = sycl::reduce_over_group(sg, acc[dr][c], sycl::plus<float>()) * rs;
                if (lane == 0u) {
                    float& dst = Y[(size_t) c * y_stride + r];
                    dst = accumulate ? (dst + sum) : sum;
                }
            }
        }
    }
};

inline int m5_verify_gemv_mode() noexcept {
    const char* v = archi::env::get("ARCHI_M5_VERIFY_GEMV_MODE");
    if (v != nullptr && v[0] >= '0' && v[0] <= '3') return (int) (v[0] - '0');
    return 0;  // 0: WG=256 R=1 (baseline), 1: WG=16 R=1, 2: WG=16 R=2, 3: WG=256 R=2
}

template <int NC>
inline void launch_fp8_row_n(sycl::queue& q, const uint8_t* W, const float* row_scales, const float* X, float* Y,
                             uint32_t N, uint32_t K, uint32_t xs, uint32_t ys, bool acc) {
    constexpr size_t wg = 256u;
    if constexpr (NC == 1) {
        if (N >= 4096u) {
            const size_t n_groups4 = ((size_t) N + 3u) / 4u;
            const size_t gs = (n_groups4 * 16u + wg - 1u) / wg * wg;
            q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(gs, wg),
                               Fp8RowGemvT1FastKernel<4>{W, row_scales, X, Y, N, K, acc ? 1 : 0});
            });
        } else if (N >= 1024u) {
            const size_t n_groups2 = ((size_t) N + 1u) / 2u;
            const size_t gs = (n_groups2 * 16u + wg - 1u) / wg * wg;
            q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(gs, wg),
                               Fp8RowGemvT1FastKernel<2>{W, row_scales, X, Y, N, K, acc ? 1 : 0});
            });
        } else {
            const size_t gs = ((size_t) N * 16u + wg - 1u) / wg * wg;
            q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(gs, wg),
                               Fp8RowGemvT1FastKernel<1>{W, row_scales, X, Y, N, K, acc ? 1 : 0});
            });
        }
        return;
    }
    if constexpr (NC >= 2 && NC <= 5) {
        const int mode = m5_verify_gemv_mode();
        if (mode == 1) {
            const size_t gs = (size_t) N * 16u;
            q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(gs, 16u),
                               Fp8RowGemvKernel<NC>{W, row_scales, X, Y, N, K, xs, ys, acc ? 1 : 0});
            });
            return;
        }
        if (mode == 2 && N >= 2u) {
            const size_t n_groups2 = ((size_t) N + 1u) / 2u;
            const size_t gs = n_groups2 * 16u;
            q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(gs, 16u),
                               Fp8RowGemvMultiRowKernel<NC, 2>{W, row_scales, X, Y, N, K, xs, ys, acc ? 1 : 0});
            });
            return;
        }
        if (mode == 3 && N >= 2u) {
            const size_t n_groups2 = ((size_t) N + 1u) / 2u;
            const size_t gs = (n_groups2 * 16u + wg - 1u) / wg * wg;
            q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(gs, wg),
                               Fp8RowGemvMultiRowKernel<NC, 2>{W, row_scales, X, Y, N, K, xs, ys, acc ? 1 : 0});
            });
            return;
        }
    }
    const size_t gs = ((size_t) N * 16u + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg),
                       Fp8RowGemvKernel<NC>{W, row_scales, X, Y, N, K, xs, ys, acc ? 1 : 0});
    });
}

template <int NC>
inline void launch_bf16_n(sycl::queue& q, const uint16_t* W, const float* X, float* Y,
                          uint32_t N, uint32_t K, uint32_t xs, uint32_t ys, bool acc) {
    constexpr size_t wg = 256u;
    if constexpr (NC == 1) {
        if (N <= 4096u) {
            const size_t gs = ((size_t) N * 16u + wg - 1u) / wg * wg;
            q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(gs, wg), Bf16GemvT1FastKernel<1>{W, X, Y, N, K, acc ? 1 : 0});
            });
        } else {
            const size_t n_groups2 = ((size_t) N + 1u) / 2u;
            const size_t gs = (n_groups2 * 16u + wg - 1u) / wg * wg;
            q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(gs, wg), Bf16GemvT1FastKernel<2>{W, X, Y, N, K, acc ? 1 : 0});
            });
        }
        return;
    }
    const size_t gs = ((size_t) N * 16u + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg), Bf16GemvKernel<NC>{W, X, Y, N, K, xs, ys, acc ? 1 : 0});
    });
}

template <int NC>
inline void launch_f32_n(sycl::queue& q, const float* W, const float* X, float* Y,
                         uint32_t N, uint32_t K, uint32_t xs, uint32_t ys, bool acc) {
    constexpr size_t wg = 256u;
    const size_t gs = ((size_t) N * 16u + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg), F32GemvKernel<NC>{W, X, Y, N, K, xs, ys, acc ? 1 : 0});
    });
}

template <int NC>
inline void launch_f16_n(sycl::queue& q, const uint16_t* W, const float* X, float* Y,
                         uint32_t N, uint32_t K, uint32_t xs, uint32_t ys, bool acc) {
    constexpr size_t wg = 256u;
    const size_t gs = ((size_t) N * 16u + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg), F16GemvKernel<NC>{W, X, Y, N, K, xs, ys, acc ? 1 : 0});
    });
}

/// Pure-SYCL Xe2 SLM 2D Tiled GEMM for Prefill (T >= 16): Y[T, N] = X[T, K] @ W[N, K]^T.
/// Zero external libraries, zero ContractionOff.
/// Tile: BM=64 (tokens), BN=64 (output rows), BK=32 (K); WG=16x16=256 threads; 4x4 register blocking per thread.
/// SLM: slm_x[64][33] + slm_w[64][33] = 16.9 KB (+1 stride avoids SLM bank conflicts).
/// WeightKind: 0 = Per-Row FP8 E4M3FN, 1 = BF16, 2 = F16, 3 = F32.
template <int WeightKind>
struct TiledGemmKernel {
    const void* W;
    const float* row_scales;  // used only when WeightKind == 0
    const float* X;
    float* Y;
    uint32_t T;
    uint32_t N;
    uint32_t K;
    uint32_t x_stride;
    uint32_t y_stride;
    int32_t accumulate;
    sycl::local_accessor<float, 1> slm_x;    // [64 * 33]
    sycl::local_accessor<float, 1> slm_w;    // [64 * 33]
    sycl::local_accessor<float, 1> fp8_lut;  // [256] (used when WeightKind == 0, 1 KB SLM)

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<2> it) const {
        constexpr uint32_t BM = 64u;
        constexpr uint32_t BN = 64u;
        constexpr uint32_t BK = 32u;
        constexpr uint32_t SLD = 33u;

        const uint32_t bm = (uint32_t) it.get_group(0) * BM;
        const uint32_t bn = (uint32_t) it.get_group(1) * BN;
        const uint32_t ty = (uint32_t) it.get_local_id(0);  // 0..15
        const uint32_t tx = (uint32_t) it.get_local_id(1);  // 0..15
        const uint32_t lid = ty * 16u + tx;                 // 0..255
        auto grp = it.get_group();

        if constexpr (WeightKind == 0) {
            fp8_lut[lid] = ds4_fp4::fp8_e4m3_to_f32((uint8_t) lid);
            sycl::group_barrier(grp);
        }

        float acc[4][4];
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

        // Cooperative load indices: 256 threads load 64x32 = 2048 floats (2 rows x 4 contiguous cols per thread).
        const uint32_t lr0 = lid >> 3;           // 0..31
        const uint32_t lc0 = (lid & 7u) << 2;    // 0, 4, 8, ..., 28

        for (uint32_t k0 = 0; k0 < K; k0 += BK) {
            // Load X tile [bm..bm+63, k0..k0+31]
            for (uint32_t half = 0u; half < 2u; ++half) {
                const uint32_t rr = lr0 + half * 32u;
                const uint32_t gt = bm + rr;
                float* dst_x = &slm_x[rr * SLD + lc0];
                if (gt < T) {
                    const float* gx = X + (size_t) gt * x_stride + k0 + lc0;
                    if (k0 + lc0 + 3u < K) {
                        dst_x[0] = gx[0]; dst_x[1] = gx[1]; dst_x[2] = gx[2]; dst_x[3] = gx[3];
                    } else {
                        for (uint32_t c = 0; c < 4u; ++c) dst_x[c] = (k0 + lc0 + c < K) ? gx[c] : 0.0f;
                    }
                } else {
                    dst_x[0] = 0.0f; dst_x[1] = 0.0f; dst_x[2] = 0.0f; dst_x[3] = 0.0f;
                }
            }

            // Load & dequantize W tile [bn..bn+63, k0..k0+31]
            for (uint32_t half = 0u; half < 2u; ++half) {
                const uint32_t rr = lr0 + half * 32u;
                const uint32_t gn = bn + rr;
                float* dst_w = &slm_w[rr * SLD + lc0];
                if (gn < N) {
                    if constexpr (WeightKind == 0) {
                        const uint8_t* gw = static_cast<const uint8_t*>(W) + (size_t) gn * K + k0 + lc0;
                        if (k0 + lc0 + 3u < K) {
                            const uint32_t p = *reinterpret_cast<const uint32_t*>(gw);
                            dst_w[0] = fp8_lut[p & 0xFFu];
                            dst_w[1] = fp8_lut[(p >> 8) & 0xFFu];
                            dst_w[2] = fp8_lut[(p >> 16) & 0xFFu];
                            dst_w[3] = fp8_lut[p >> 24];
                        } else {
                            for (uint32_t c = 0; c < 4u; ++c) {
                                dst_w[c] = (k0 + lc0 + c < K) ? fp8_lut[gw[c]] : 0.0f;
                            }
                        }
                    } else if constexpr (WeightKind == 1) {
                        const uint16_t* gw = static_cast<const uint16_t*>(W) + (size_t) gn * K + k0 + lc0;
                        for (uint32_t c = 0; c < 4u; ++c) {
                            dst_w[c] = (k0 + lc0 + c < K) ? dev_bf16_to_f32(gw[c]) : 0.0f;
                        }
                    } else if constexpr (WeightKind == 2) {
                        const uint16_t* gw = static_cast<const uint16_t*>(W) + (size_t) gn * K + k0 + lc0;
                        for (uint32_t c = 0; c < 4u; ++c) {
                            dst_w[c] = (k0 + lc0 + c < K) ? dev_f16_to_f32(gw[c]) : 0.0f;
                        }
                    } else {
                        const float* gw = static_cast<const float*>(W) + (size_t) gn * K + k0 + lc0;
                        for (uint32_t c = 0; c < 4u; ++c) {
                            dst_w[c] = (k0 + lc0 + c < K) ? gw[c] : 0.0f;
                        }
                    }
                } else {
                    dst_w[0] = 0.0f; dst_w[1] = 0.0f; dst_w[2] = 0.0f; dst_w[3] = 0.0f;
                }
            }

            sycl::group_barrier(grp);

            for (uint32_t k = 0; k < BK; ++k) {
                const float vx0 = slm_x[(ty + 0u) * SLD + k];
                const float vx1 = slm_x[(ty + 16u) * SLD + k];
                const float vx2 = slm_x[(ty + 32u) * SLD + k];
                const float vx3 = slm_x[(ty + 48u) * SLD + k];
                const float vw0 = slm_w[(tx + 0u) * SLD + k];
                const float vw1 = slm_w[(tx + 16u) * SLD + k];
                const float vw2 = slm_w[(tx + 32u) * SLD + k];
                const float vw3 = slm_w[(tx + 48u) * SLD + k];

                acc[0][0] = sycl::fma(vx0, vw0, acc[0][0]);
                acc[0][1] = sycl::fma(vx0, vw1, acc[0][1]);
                acc[0][2] = sycl::fma(vx0, vw2, acc[0][2]);
                acc[0][3] = sycl::fma(vx0, vw3, acc[0][3]);

                acc[1][0] = sycl::fma(vx1, vw0, acc[1][0]);
                acc[1][1] = sycl::fma(vx1, vw1, acc[1][1]);
                acc[1][2] = sycl::fma(vx1, vw2, acc[1][2]);
                acc[1][3] = sycl::fma(vx1, vw3, acc[1][3]);

                acc[2][0] = sycl::fma(vx2, vw0, acc[2][0]);
                acc[2][1] = sycl::fma(vx2, vw1, acc[2][1]);
                acc[2][2] = sycl::fma(vx2, vw2, acc[2][2]);
                acc[2][3] = sycl::fma(vx2, vw3, acc[2][3]);

                acc[3][0] = sycl::fma(vx3, vw0, acc[3][0]);
                acc[3][1] = sycl::fma(vx3, vw1, acc[3][1]);
                acc[3][2] = sycl::fma(vx3, vw2, acc[3][2]);
                acc[3][3] = sycl::fma(vx3, vw3, acc[3][3]);
            }

            sycl::group_barrier(grp);
        }

        float sc[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        if constexpr (WeightKind == 0) {
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint32_t gn = bn + tx + j * 16u;
                sc[j] = (gn < N) ? row_scales[gn] : 0.0f;
            }
        }
        for (uint32_t i = 0; i < 4u; ++i) {
            const uint32_t gt = bm + ty + i * 16u;
            if (gt >= T) continue;
            float* yr = Y + (size_t) gt * y_stride;
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint32_t gn = bn + tx + j * 16u;
                if (gn >= N) continue;
                const float val = (WeightKind == 0) ? (acc[i][j] * sc[j]) : acc[i][j];
                yr[gn] = accumulate ? (yr[gn] + val) : val;
            }
        }
    }
};

template <int WeightKind>
inline void launch_tiled_gemm(sycl::queue& q, const void* W, const float* row_scales,
                              const float* X, float* Y, uint32_t T, uint32_t N, uint32_t K,
                              uint32_t xs, uint32_t ys, bool acc) {
    const size_t gm = ((size_t) (T + 63u) / 64u) * 16u;
    const size_t gn = ((size_t) (N + 63u) / 64u) * 16u;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm_x(sycl::range<1>(64u * 33u), h);
        sycl::local_accessor<float, 1> slm_w(sycl::range<1>(64u * 33u), h);
        sycl::local_accessor<float, 1> fp8_lut(sycl::range<1>(WeightKind == 0 ? 256u : 1u), h);
        h.parallel_for(sycl::nd_range<2>({gm, gn}, {16u, 16u}),
                       TiledGemmKernel<WeightKind>{W, row_scales, X, Y, T, N, K, xs, ys, acc ? 1 : 0, slm_x, slm_w, fp8_lut});
    });
}

/// Pure-SYCL Xe2 XMX (joint_matrix DPAS 8x16x16 BF16->FP32) GEMM for Prefill (T >= 16):
///   Y[T, N] = (+=) X[T, K] @ W[N, K]^T
///   WeightKind == 0: Per-Row Scaled FP8 E4M3FN -> lossless BF16 via 512B SLM LUT, row_scales applied ONCE on store!
///   WeightKind == 1: BF16 weights directly loaded to SLM row-major [KC][LDN].
/// Follows all B70 Xe2 XMX rules: functor with grf_size<256> + sub_group_size<16>, straight-line XMX loop,
/// zero joint_matrix_prefetch, zero col_major joint_matrix_load_checked, zero ContractionOff.
template <int WeightKind, uint32_t WM, uint32_t WN>
struct XmxTrunkGemmKernel {
    static constexpr uint32_t KC = 64u;
    static constexpr uint32_t LDK = KC + 8u;   // 72 bf16 (144 B)
    static constexpr uint32_t LDN = WN + 8u;   // 136 bf16 (272 B)
    static constexpr int TM = 8, TN = 16, TK = 16;
    static constexpr int NSG_M = (WM == 128u) ? 4 : 4;
    static constexpr int NSG_N = 2;
    static constexpr int SGM = (WM == 128u) ? 4 : 2;
    static constexpr int SGN = 4;
    static constexpr uint32_t NSG = (uint32_t) (NSG_M * NSG_N);  // 8
    static constexpr uint32_t WG = NSG * 16u;                    // 128

    using bf16_t = sycl::ext::oneapi::bfloat16;

    const void* W;
    const float* row_scales;  // WeightKind == 0 only
    const float* X;
    float* Y;
    uint32_t T;
    uint32_t N;
    uint32_t K;
    uint32_t x_stride;
    uint32_t y_stride;
    int32_t accumulate;
    sycl::local_accessor<bf16_t, 1> slm_x;         // [WM * LDK]
    sycl::local_accessor<bf16_t, 1> slm_w;         // [KC * LDN]
    sycl::local_accessor<float, 1> slm_out;        // [NSG * 128]

    void operator()(sycl::nd_item<1> it) const {
#if ARCHI_DEVICE_NOT_INTEL
        (void) it;
#else
        namespace mx = sycl::ext::oneapi::experimental::matrix;
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();

        const uint32_t nN = (N + WN - 1u) / WN;
        const uint32_t g = (uint32_t) it.get_group(0);
        const uint32_t tm = g / nN;
        const uint32_t tn = g % nN;
        const uint32_t bm = tm * WM;
        const uint32_t bn = tn * WN;

        const uint32_t sg_m = sg_id / (uint32_t) NSG_N;
        const uint32_t sg_n = sg_id % (uint32_t) NSG_N;
        const uint32_t m_sg = sg_m * (uint32_t) (SGM * TM);
        const uint32_t n_sg = sg_n * (uint32_t) (SGN * TN);

        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> c[SGM][SGN];
        for (int i = 0; i < SGM; ++i)
            for (int j = 0; j < SGN; ++j)
                mx::joint_matrix_fill(sg, c[i][j], 0.0f);

        const auto p_slm_x = slm_x.template get_multi_ptr<sycl::access::decorated::no>();
        const auto p_slm_w = slm_w.template get_multi_ptr<sycl::access::decorated::no>();

        for (uint32_t k0 = 0u; k0 < K; k0 += KC) {
            // 1. Load & convert X[bm..bm+WM-1, k0..k0+63] -> slm_x[m * LDK + k] (16 lanes x float4 coalesced)
            const uint32_t k_off = k0 + lane * 4u;
            const bool k_vec_ok = (k_off + 3u < K);
            for (uint32_t m = sg_id; m < WM; m += NSG) {
                const uint32_t gt = bm + m;
                bf16_t* dst = &slm_x[(size_t) m * LDK + lane * 4u];
                if (gt < T && k_vec_ok) {
                    const float* gx = X + (size_t) gt * x_stride + k_off;
                    if ((((uintptr_t) gx) & 15u) == 0u) {
                        const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(gx);
                        dst[0] = dev_f32_to_bf16(xv.x());
                        dst[1] = dev_f32_to_bf16(xv.y());
                        dst[2] = dev_f32_to_bf16(xv.z());
                        dst[3] = dev_f32_to_bf16(xv.w());
                    } else {
                        dst[0] = dev_f32_to_bf16(gx[0]);
                        dst[1] = dev_f32_to_bf16(gx[1]);
                        dst[2] = dev_f32_to_bf16(gx[2]);
                        dst[3] = dev_f32_to_bf16(gx[3]);
                    }
                } else if (gt < T) {
                    const float* gx = X + (size_t) gt * x_stride + k_off;
                    for (uint32_t cc = 0u; cc < 4u; ++cc) {
                        dst[cc] = (k_off + cc < K) ? dev_f32_to_bf16(gx[cc]) : sycl::bit_cast<bf16_t>((uint16_t) 0u);
                    }
                } else {
                    const bf16_t z = sycl::bit_cast<bf16_t>((uint16_t) 0u);
                    dst[0] = z; dst[1] = z; dst[2] = z; dst[3] = z;
                }
            }

            // 2. Load & transpose W[bn..bn+WN-1, k0..k0+63] -> slm_w[k * LDN + n] (pure register ALU FP8->BF16!)
            for (uint32_t n = sg_id; n < WN; n += NSG) {
                const uint32_t gn = bn + n;
                const uint32_t kl = lane * 4u;
                if (gn < N) {
                    if constexpr (WeightKind == 0) {
                        const uint8_t* gw = static_cast<const uint8_t*>(W) + (size_t) gn * K + k_off;
                        if (k_vec_ok && (((uintptr_t) gw & 3u) == 0u)) {
                            const uint32_t p = *reinterpret_cast<const uint32_t*>(gw);
                            slm_w[(size_t) (kl + 0u) * LDN + n] = fast_fp8_e4m3_to_bf16(p & 0xFFu);
                            slm_w[(size_t) (kl + 1u) * LDN + n] = fast_fp8_e4m3_to_bf16((p >> 8) & 0xFFu);
                            slm_w[(size_t) (kl + 2u) * LDN + n] = fast_fp8_e4m3_to_bf16((p >> 16) & 0xFFu);
                            slm_w[(size_t) (kl + 3u) * LDN + n] = fast_fp8_e4m3_to_bf16(p >> 24);
                        } else {
                            for (uint32_t cc = 0u; cc < 4u; ++cc) {
                                slm_w[(size_t) (kl + cc) * LDN + n] =
                                    (k_off + cc < K) ? fast_fp8_e4m3_to_bf16(gw[cc])
                                                     : sycl::bit_cast<bf16_t>((uint16_t) 0u);
                            }
                        }
                    } else {
                        const uint16_t* gw = static_cast<const uint16_t*>(W) + (size_t) gn * K + k_off;
                        if (k_vec_ok && (((uintptr_t) gw & 7u) == 0u)) {
                            const sycl::uint2 p = *reinterpret_cast<const sycl::uint2*>(gw);
                            slm_w[(size_t) (kl + 0u) * LDN + n] = sycl::bit_cast<bf16_t>((uint16_t) (p.x() & 0xFFFFu));
                            slm_w[(size_t) (kl + 1u) * LDN + n] = sycl::bit_cast<bf16_t>((uint16_t) (p.x() >> 16));
                            slm_w[(size_t) (kl + 2u) * LDN + n] = sycl::bit_cast<bf16_t>((uint16_t) (p.y() & 0xFFFFu));
                            slm_w[(size_t) (kl + 3u) * LDN + n] = sycl::bit_cast<bf16_t>((uint16_t) (p.y() >> 16));
                        } else {
                            for (uint32_t cc = 0u; cc < 4u; ++cc) {
                                const uint16_t b = (k_off + cc < K) ? gw[cc] : (uint16_t) 0u;
                                slm_w[(size_t) (kl + cc) * LDN + n] = sycl::bit_cast<bf16_t>(b);
                            }
                        }
                    }
                } else {
                    const bf16_t z = sycl::bit_cast<bf16_t>((uint16_t) 0u);
                    slm_w[(size_t) (kl + 0u) * LDN + n] = z;
                    slm_w[(size_t) (kl + 1u) * LDN + n] = z;
                    slm_w[(size_t) (kl + 2u) * LDN + n] = z;
                    slm_w[(size_t) (kl + 3u) * LDN + n] = z;
                }
            }

            sycl::group_barrier(grp);

            // 3. Straight-line Xe2 XMX DPAS K-step (KC=64 -> 4 x 16)
            for (int kk = 0; kk < (int) KC; kk += TK) {
                mx::joint_matrix<sycl::sub_group, bf16_t, mx::use::a, TM, TK, mx::layout::row_major> a[SGM];
                mx::joint_matrix<sycl::sub_group, bf16_t, mx::use::b, TK, TN, mx::layout::row_major> b[SGN];
                for (int i = 0; i < SGM; ++i) {
                    const auto off_a = (std::ptrdiff_t) ((size_t) (m_sg + (uint32_t) i * (uint32_t) TM) * LDK + (size_t) kk);
                    mx::joint_matrix_load(sg, a[i], p_slm_x + off_a, LDK);
                }
                for (int j = 0; j < SGN; ++j) {
                    const auto off_b = (std::ptrdiff_t) ((size_t) kk * LDN + (size_t) (n_sg + (uint32_t) j * (uint32_t) TN));
                    mx::joint_matrix_load(sg, b[j], p_slm_w + off_b, LDN);
                }
                for (int i = 0; i < SGM; ++i)
                    for (int j = 0; j < SGN; ++j)
                        mx::joint_matrix_mad(sg, c[i][j], a[i], b[j], c[i][j]);
            }

            if (k0 + KC < K) sycl::group_barrier(grp);
        }

        // 4. Batched per-subgroup epilogue reusing slm_w (eliminates 32-barrier serial loop)
        sycl::group_barrier(grp);
        auto p_out_f = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
            reinterpret_cast<float*>(p_slm_w.get()));
        float* s_base = p_out_f.get();
        const uint32_t sg_stride = (uint32_t) SGM * 128u;
        for (int j = 0; j < SGN; ++j) {
            const uint32_t gn = bn + n_sg + (uint32_t) j * (uint32_t) TN + lane;
            const bool valid_n = (gn < N);
            const float sc = (WeightKind == 0 && valid_n) ? row_scales[gn] : 1.0f;
            const uint32_t off_sg = sg_id * sg_stride;
            for (int i = 0; i < SGM; ++i) {
                mx::joint_matrix_store(sg, c[i][j], p_out_f + (std::ptrdiff_t) (off_sg + (uint32_t) i * 128u),
                                       16, mx::layout::row_major);
            }
            sycl::group_barrier(sg);
            if (valid_n) {
                const float* s_tile = s_base + off_sg;
                for (int i = 0; i < SGM; ++i) {
                    const uint32_t gt0 = bm + m_sg + (uint32_t) i * (uint32_t) TM;
                    const float* s_sub = s_tile + (size_t) i * 128u;
                    for (uint32_t r = 0u; r < (uint32_t) TM; ++r) {
                        const uint32_t gt = gt0 + r;
                        if (gt < T) {
                            const float raw = s_sub[r * 16u + lane];
                            const float val = (WeightKind == 0) ? (raw * sc) : raw;
                            float* dst = Y + (size_t) gt * y_stride + gn;
                            *dst = accumulate ? (*dst + val) : val;
                        }
                    }
                }
            }
            if (j + 1 < SGN) sycl::group_barrier(sg);
        }
#endif
    }

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
};

template <int WeightKind, uint32_t WM, uint32_t WN>
inline void launch_xmx_trunk_gemm_t(sycl::queue& q, const void* W, const float* row_scales,
                                    const float* X, float* Y, uint32_t T, uint32_t N, uint32_t K,
                                    uint32_t xs, uint32_t ys, bool acc) {
    using Kn = XmxTrunkGemmKernel<WeightKind, WM, WN>;
    const size_t nM = ((size_t) T + WM - 1u) / WM;
    const size_t nN = ((size_t) N + WN - 1u) / WN;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<typename Kn::bf16_t, 1> slm_x(sycl::range<1>((size_t) WM * Kn::LDK), h);
        sycl::local_accessor<typename Kn::bf16_t, 1> slm_w(sycl::range<1>((size_t) Kn::KC * Kn::LDN), h);
        sycl::local_accessor<float, 1> slm_out(sycl::range<1>(1u), h);
        h.parallel_for(sycl::nd_range<1>(nM * nN * Kn::WG, Kn::WG),
                       Kn{W, row_scales, X, Y, T, N, K, xs, ys, acc ? 1 : 0, slm_x, slm_w, slm_out});
    });
}

/// Phase M5-XT2: Zero-Weight-Scratch On-the-Fly Per-Row FP8 E4M3FN -> BF16 Xe2 XMX Prefill GEMM.
/// Reads pre-converted X_bf16[T, K] directly from global/L2 (zero slm_x!), cooperatively loads FP8 W[N, K]
/// with coalesced uint4 (16 B) loads into bank-conflict-free slm_w[KC][WN+8], executes straight-line Xe2 DPAS,
/// and fuses row_scales[gn] + accumulate in a minimal-barrier ping-pong epilogue reusing slm_w (0 B extra scratch).
/// Zero `#pragma clang fp contract(off)`, zero `joint_matrix_prefetch`, zero col_major `joint_matrix_load_checked`.
template <uint32_t WM, uint32_t WN, uint32_t KC, int GRF_SIZE>
struct Fp8RowOnTheFlyXmxGemmKernel {
    static constexpr uint32_t LDN = WN + 8u;
    static constexpr int TM = 8, TN = 16, TK = 16;
    static constexpr int NSG_M = 4;
    static constexpr int NSG_N = 2;
    static constexpr int SGM = (int) (WM / (uint32_t) (NSG_M * TM));
    static constexpr int SGN = (int) (WN / (uint32_t) (NSG_N * TN));
    static constexpr uint32_t NSG = (uint32_t) (NSG_M * NSG_N);  // 8
    static constexpr uint32_t WG = NSG * 16u;                    // 128
    static constexpr size_t kSlmBf16s = (size_t) KC * LDN;

    using bf16_t = sycl::ext::oneapi::bfloat16;

    const uint8_t* W;          // [N, K] FP8 E4M3FN
    const float* row_scales;   // [N] FP32
    const uint16_t* X_bf16;    // [T, K] BF16 row-major
    float* Y;                  // [T, y_stride] FP32
    uint32_t T;
    uint32_t N;
    uint32_t K;
    uint32_t y_stride;
    uint32_t tiles_m;
    uint32_t tiles_n;
    int32_t accumulate;
    sycl::local_accessor<bf16_t, 1> slm_w;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF_SIZE>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    template <bool FULL_M, bool FULL_K>
    void run_tile(sycl::nd_item<1> it, uint32_t bm, uint32_t bn) const {
#if ARCHI_DEVICE_NOT_INTEL
        (void) it; (void) bm; (void) bn;
#else
        namespace mx = sycl::ext::oneapi::experimental::matrix;
        namespace ix = sycl::ext::intel::experimental::matrix;
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t lid = (uint32_t) it.get_local_linear_id();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();

        const uint32_t sg_m = sg_id / (uint32_t) NSG_N;
        const uint32_t sg_n = sg_id % (uint32_t) NSG_N;
        const uint32_t m_sg = sg_m * (uint32_t) (SGM * TM);
        const uint32_t n_sg = sg_n * (uint32_t) (SGN * TN);

        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> c[SGM][SGN];
#pragma unroll
        for (int i = 0; i < SGM; ++i)
#pragma unroll
            for (int j = 0; j < SGN; ++j)
                mx::joint_matrix_fill(sg, c[i][j], 0.0f);

        const auto p_slm_w = slm_w.template get_multi_ptr<sycl::access::decorated::no>();
        bf16_t* sw = p_slm_w.get();
        const auto p_x = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                  sycl::access::decorated::no>(
            reinterpret_cast<const bf16_t*>(X_bf16));
        const bf16_t z = sycl::bit_cast<bf16_t>((uint16_t) 0u);

        auto store_u32_col = [&](uint32_t p, uint32_t k_row, uint32_t n_col) {
            sw[(size_t) (k_row + 0u) * LDN + n_col] = fast_fp8_e4m3_to_bf16(p & 0xFFu);
            sw[(size_t) (k_row + 1u) * LDN + n_col] = fast_fp8_e4m3_to_bf16((p >> 8) & 0xFFu);
            sw[(size_t) (k_row + 2u) * LDN + n_col] = fast_fp8_e4m3_to_bf16((p >> 16) & 0xFFu);
            sw[(size_t) (k_row + 3u) * LDN + n_col] = fast_fp8_e4m3_to_bf16(p >> 24);
        };

        for (uint32_t k0 = 0u; k0 < K; k0 += KC) {
            // 1. Cooperative 128-WI coalesced uint4 FP8 load -> register ALU BF16 -> zero-bank-conflict SLM store
            if constexpr (WN == 128u) {
                const uint32_t n_loc = lid;
                const uint32_t gn = bn + n_loc;
                if (gn < N) {
                    const uint8_t* gw = W + (size_t) gn * K + k0;
                    if (k0 + KC <= K && ((((uintptr_t) gw) & 15u) == 0u)) {
                        const auto* g4 = reinterpret_cast<const sycl::uint4*>(gw);
#pragma unroll
                        for (uint32_t q = 0u; q < KC / 16u; ++q) {
                            const sycl::uint4 pv = g4[q];
                            const uint32_t kb = q * 16u;
                            store_u32_col(pv.x(), kb + 0u,  n_loc);
                            store_u32_col(pv.y(), kb + 4u,  n_loc);
                            store_u32_col(pv.z(), kb + 8u,  n_loc);
                            store_u32_col(pv.w(), kb + 12u, n_loc);
                        }
                    } else {
                        for (uint32_t dk = 0u; dk < KC; ++dk) {
                            sw[(size_t) dk * LDN + n_loc] =
                                (k0 + dk < K) ? fast_fp8_e4m3_to_bf16(gw[dk]) : z;
                        }
                    }
                } else {
#pragma unroll
                    for (uint32_t dk = 0u; dk < KC; ++dk) {
                        sw[(size_t) dk * LDN + n_loc] = z;
                    }
                }
            } else {
                // WN == 64: 2 halves of K (32 elems each) across 128 WI -> contiguous 16-lane n_loc stores
                const uint32_t n_loc = lid & 63u;
                const uint32_t half = lid >> 6;
                const uint32_t k_sub = half * (KC / 2u);
                const uint32_t gn = bn + n_loc;
                if (gn < N) {
                    const uint8_t* gw = W + (size_t) gn * K + k0 + k_sub;
                    if (k0 + k_sub + (KC / 2u) <= K && ((((uintptr_t) gw) & 15u) == 0u)) {
                        const auto* g4 = reinterpret_cast<const sycl::uint4*>(gw);
#pragma unroll
                        for (uint32_t q = 0u; q < (KC / 2u) / 16u; ++q) {
                            const sycl::uint4 pv = g4[q];
                            const uint32_t kb = k_sub + q * 16u;
                            store_u32_col(pv.x(), kb + 0u,  n_loc);
                            store_u32_col(pv.y(), kb + 4u,  n_loc);
                            store_u32_col(pv.z(), kb + 8u,  n_loc);
                            store_u32_col(pv.w(), kb + 12u, n_loc);
                        }
                    } else {
                        for (uint32_t dk = 0u; dk < KC / 2u; ++dk) {
                            sw[(size_t) (k_sub + dk) * LDN + n_loc] =
                                (k0 + k_sub + dk < K) ? fast_fp8_e4m3_to_bf16(gw[dk]) : z;
                        }
                    }
                } else {
#pragma unroll
                    for (uint32_t dk = 0u; dk < KC / 2u; ++dk) {
                        sw[(size_t) (k_sub + dk) * LDN + n_loc] = z;
                    }
                }
            }

            sycl::group_barrier(grp);

            // 2. Straight-line Xe2 XMX DPAS (X loaded directly from global/L2 X_bf16, B from slm_w)
#pragma unroll
            for (uint32_t kk = 0u; kk < KC; kk += (uint32_t) TK) {
                mx::joint_matrix<sycl::sub_group, bf16_t, mx::use::a, TM, TK, mx::layout::row_major> a[SGM];
                mx::joint_matrix<sycl::sub_group, bf16_t, mx::use::b, TK, TN, mx::layout::row_major> b[SGN];
#pragma unroll
                for (int i = 0; i < SGM; ++i) {
                    const uint32_t row_a = bm + m_sg + (uint32_t) i * (uint32_t) TM;
                    if constexpr (FULL_M && FULL_K) {
                        mx::joint_matrix_load(sg, a[i],
                                              p_x + (std::ptrdiff_t) ((size_t) row_a * K + (size_t) (k0 + kk)), K);
                    } else {
                        ix::joint_matrix_load_checked(sg, a[i], p_x, K, T, K,
                                                      (int64_t) row_a, (int64_t) (k0 + kk));
                    }
                }
#pragma unroll
                for (int j = 0; j < SGN; ++j) {
                    const auto off_b = (std::ptrdiff_t) ((size_t) kk * LDN + (size_t) (n_sg + (uint32_t) j * (uint32_t) TN));
                    mx::joint_matrix_load(sg, b[j], p_slm_w + off_b, LDN);
                }
#pragma unroll
                for (int i = 0; i < SGM; ++i)
#pragma unroll
                    for (int j = 0; j < SGN; ++j)
                        mx::joint_matrix_mad(sg, c[i][j], a[i], b[j], c[i][j]);
            }

            if (k0 + KC < K) sycl::group_barrier(grp);
        }

        // 3. Minimal-barrier ping-pong epilogue reusing slm_w (fused row_scales[gn] + accumulate, 0 B extra SLM)
        sycl::group_barrier(grp);
        auto p_out_f = sycl::address_space_cast<sycl::access::address_space::local_space,
                                                sycl::access::decorated::no>(
            reinterpret_cast<float*>(sw));
        float* s_base = p_out_f.get();
        static constexpr uint32_t kTilesPerSlice = (uint32_t) SGM;
        static constexpr uint32_t kSliceFloats = kTilesPerSlice * 128u;
        static constexpr bool kPingPong = ((size_t) NSG * 2u * kSliceFloats * sizeof(float) <= kSlmBf16s * sizeof(bf16_t));

#pragma unroll
        for (int j = 0; j < SGN; ++j) {
            const uint32_t gn = bn + n_sg + (uint32_t) j * (uint32_t) TN + lane;
            const bool valid_n = (gn < N);
            const float sc = valid_n ? row_scales[gn] : 1.0f;
            const uint32_t off_sg = kPingPong
                ? (sg_id * (2u * kSliceFloats) + (uint32_t) (j & 1) * kSliceFloats)
                : (sg_id * kSliceFloats);
#pragma unroll
            for (int i = 0; i < SGM; ++i) {
                mx::joint_matrix_store(sg, c[i][j], p_out_f + (std::ptrdiff_t) (off_sg + (uint32_t) i * 128u),
                                       16, mx::layout::row_major);
            }
            sycl::group_barrier(sg);
            if (valid_n) {
                const float* s_tile = s_base + off_sg;
#pragma unroll
                for (int i = 0; i < SGM; ++i) {
                    const uint32_t gt0 = bm + m_sg + (uint32_t) i * (uint32_t) TM;
                    const float* s_sub = s_tile + (size_t) i * 128u;
#pragma unroll
                    for (uint32_t r = 0u; r < (uint32_t) TM; ++r) {
                        const uint32_t gt = gt0 + r;
                        if (FULL_M || gt < T) {
                            const float val = s_sub[r * 16u + lane] * sc;
                            float* dst = Y + (size_t) gt * y_stride + gn;
                            *dst = accumulate ? (*dst + val) : val;
                        }
                    }
                }
            }
            if constexpr (!kPingPong) {
                if (j + 1 < SGN) sycl::group_barrier(sg);
            }
        }
#endif
    }

    void operator()(sycl::nd_item<1> it) const {
#if ARCHI_DEVICE_NOT_INTEL
        (void) it;
#else
        const uint32_t g = (uint32_t) it.get_group(0);
        const uint32_t tm = g % tiles_m;
        const uint32_t tn = g / tiles_m;
        const uint32_t bm = tm * WM;
        const uint32_t bn = tn * WN;
        if (bm >= T || bn >= N) return;
        const bool full_m = (bm + WM <= T);
        const bool full_k = ((K & 15u) == 0u);
        if (full_m && full_k) run_tile<true, true>(it, bm, bn);
        else                  run_tile<false, false>(it, bm, bn);
#endif
    }
};

template <uint32_t WM, uint32_t WN, uint32_t KC, int GRF_SIZE>
inline void submit_fp8_onthefly_xmx(sycl::queue& q, const uint8_t* W, const float* row_scales,
                                    const uint16_t* X_bf16, float* Y, uint32_t T, uint32_t N, uint32_t K,
                                    uint32_t ys, bool acc) {
    using Kn = Fp8RowOnTheFlyXmxGemmKernel<WM, WN, KC, GRF_SIZE>;
    const uint32_t tiles_m = (T + WM - 1u) / WM;
    const uint32_t tiles_n = (N + WN - 1u) / WN;
    const size_t total_wg = (size_t) tiles_m * tiles_n;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<typename Kn::bf16_t, 1> slm_w(sycl::range<1>(Kn::kSlmBf16s), h);
        h.parallel_for(sycl::nd_range<1>(total_wg * Kn::WG, Kn::WG),
                       Kn{W, row_scales, X_bf16, Y, T, N, K, ys, tiles_m, tiles_n, acc ? 1 : 0, slm_w});
    });
}

/// Pure-SYCL Xe2 SLM-XMX (TM=8, TN=16, TK=16 BF16->FP32 DPAS) small-batch kernel for speculative verify T in [2..15].
/// WG = 128 (8 SGs = 2 N-tiles x 4 K-splits), WM = 8, WN = 32, KC = 128 (~15.3 KB SLM, high occupancy).
/// WeightKind == 0: Per-Row Scaled FP8 E4M3FN -> pure-ALU BF16 (zero SLM LUT bank conflicts), scaled once on store.
/// WeightKind == 1: BF16 weights directly transposed into SLM. Zero ContractionOff.
template <int WeightKind>
struct M5SlmXmxSmallBatchKernel {
    static constexpr uint32_t WM = 8u;
    static constexpr uint32_t WN = 32u;
    static constexpr uint32_t KC = 128u;
    static constexpr uint32_t LDK = KC + 8u;   // 136 bf16
    static constexpr uint32_t LDN = WN + 4u;   // 36 bf16 (72 B, 0-way conflict)
    static constexpr uint32_t NSG = 8u;
    static constexpr uint32_t WG = 128u;
    static constexpr int TM = 8, TN = 16, TK = 16;

    using bf16_t = sycl::ext::oneapi::bfloat16;

    const void* W;
    const float* row_scales;  // WeightKind == 0 only
    const float* X;
    float* Y;
    uint32_t T;
    uint32_t N;
    uint32_t K;
    uint32_t x_stride;
    uint32_t y_stride;
    int32_t accumulate;
    sycl::local_accessor<bf16_t, 1> slm_x;    // [WM * LDK]
    sycl::local_accessor<bf16_t, 1> slm_w;    // [KC * LDN]
    sycl::local_accessor<float, 1> slm_out;   // [NSG * 128]

    void operator()(sycl::nd_item<1> it) const {
#if ARCHI_DEVICE_NOT_INTEL
        (void) it;
#else
        namespace mx = sycl::ext::oneapi::experimental::matrix;
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();

        const uint32_t nN = (N + WN - 1u) / WN;
        const uint32_t g = (uint32_t) it.get_group(0);
        const uint32_t bm = (g / nN) * WM;
        const uint32_t bn = (g % nN) * WN;
        if (bm >= T || bn >= N) return;

        const uint32_t n_tile = sg_id >> 2;        // 0 or 1
        const uint32_t k_part = sg_id & 3u;        // 0..3
        const uint32_t n_beg = n_tile * 16u;       // 0 or 16
        const uint32_t k_beg = k_part * 32u;       // 0, 32, 64, 96

        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> acc;
        mx::joint_matrix_fill(sg, acc, 0.0f);

        const auto p_slm_x = slm_x.template get_multi_ptr<sycl::access::decorated::no>();
        const auto p_slm_w = slm_w.template get_multi_ptr<sycl::access::decorated::no>();
        const bf16_t z_bf = sycl::bit_cast<bf16_t>((uint16_t) 0u);

        for (uint32_t k0 = 0u; k0 < K; k0 += KC) {
            const uint32_t kl = lane * 8u;
            const uint32_t k_off = k0 + kl;
            const bool k_vec8_ok = (k_off + 7u < K);

            // 1. Load X[bm..bm+7, k0..k0+127] -> slm_x[m * LDK + kl..kl+7] (1 SG per row, 16 lanes x 8 floats)
            {
                const uint32_t gt = bm + sg_id;
                bf16_t* dst = &slm_x[(size_t) sg_id * LDK + kl];
                if (gt < T && k_vec8_ok) {
                    const float* gx = X + (size_t) gt * x_stride + k_off;
                    if ((((uintptr_t) gx) & 15u) == 0u) {
                        const sycl::float4 x0 = reinterpret_cast<const sycl::float4*>(gx)[0];
                        const sycl::float4 x1 = reinterpret_cast<const sycl::float4*>(gx)[1];
                        dst[0] = dev_f32_to_bf16(x0.x());
                        dst[1] = dev_f32_to_bf16(x0.y());
                        dst[2] = dev_f32_to_bf16(x0.z());
                        dst[3] = dev_f32_to_bf16(x0.w());
                        dst[4] = dev_f32_to_bf16(x1.x());
                        dst[5] = dev_f32_to_bf16(x1.y());
                        dst[6] = dev_f32_to_bf16(x1.z());
                        dst[7] = dev_f32_to_bf16(x1.w());
                    } else {
                        for (uint32_t c = 0u; c < 8u; ++c) dst[c] = dev_f32_to_bf16(gx[c]);
                    }
                } else if (gt < T) {
                    const float* gx = X + (size_t) gt * x_stride + k_off;
                    for (uint32_t c = 0u; c < 8u; ++c) {
                        dst[c] = (k_off + c < K) ? dev_f32_to_bf16(gx[c]) : z_bf;
                    }
                } else {
                    for (uint32_t c = 0u; c < 8u; ++c) dst[c] = z_bf;
                }
            }

            // 2. Load & transpose W[bn..bn+31, k0..k0+127] -> slm_w[kl..kl+7, n]
            for (uint32_t n = sg_id; n < WN; n += NSG) {
                const uint32_t gn = bn + n;
                if (gn < N) {
                    if constexpr (WeightKind == 0) {
                        const uint8_t* gw = static_cast<const uint8_t*>(W) + (size_t) gn * K + k_off;
                        if (k_vec8_ok && (((uintptr_t) gw & 7u) == 0u)) {
                            const sycl::uint2 p = *reinterpret_cast<const sycl::uint2*>(gw);
                            const uint32_t p0 = p.x(), p1 = p.y();
                            slm_w[(size_t) (kl + 0u) * LDN + n] = fast_fp8_e4m3_to_bf16(p0 & 0xFFu);
                            slm_w[(size_t) (kl + 1u) * LDN + n] = fast_fp8_e4m3_to_bf16((p0 >> 8) & 0xFFu);
                            slm_w[(size_t) (kl + 2u) * LDN + n] = fast_fp8_e4m3_to_bf16((p0 >> 16) & 0xFFu);
                            slm_w[(size_t) (kl + 3u) * LDN + n] = fast_fp8_e4m3_to_bf16(p0 >> 24);
                            slm_w[(size_t) (kl + 4u) * LDN + n] = fast_fp8_e4m3_to_bf16(p1 & 0xFFu);
                            slm_w[(size_t) (kl + 5u) * LDN + n] = fast_fp8_e4m3_to_bf16((p1 >> 8) & 0xFFu);
                            slm_w[(size_t) (kl + 6u) * LDN + n] = fast_fp8_e4m3_to_bf16((p1 >> 16) & 0xFFu);
                            slm_w[(size_t) (kl + 7u) * LDN + n] = fast_fp8_e4m3_to_bf16(p1 >> 24);
                        } else {
                            for (uint32_t c = 0u; c < 8u; ++c) {
                                slm_w[(size_t) (kl + c) * LDN + n] =
                                    (k_off + c < K) ? fast_fp8_e4m3_to_bf16(gw[c]) : z_bf;
                            }
                        }
                    } else {
                        const uint16_t* gw = static_cast<const uint16_t*>(W) + (size_t) gn * K + k_off;
                        if (k_vec8_ok && (((uintptr_t) gw & 15u) == 0u)) {
                            const sycl::uint4 p = *reinterpret_cast<const sycl::uint4*>(gw);
                            slm_w[(size_t) (kl + 0u) * LDN + n] = sycl::bit_cast<bf16_t>((uint16_t) (p.x() & 0xFFFFu));
                            slm_w[(size_t) (kl + 1u) * LDN + n] = sycl::bit_cast<bf16_t>((uint16_t) (p.x() >> 16));
                            slm_w[(size_t) (kl + 2u) * LDN + n] = sycl::bit_cast<bf16_t>((uint16_t) (p.y() & 0xFFFFu));
                            slm_w[(size_t) (kl + 3u) * LDN + n] = sycl::bit_cast<bf16_t>((uint16_t) (p.y() >> 16));
                            slm_w[(size_t) (kl + 4u) * LDN + n] = sycl::bit_cast<bf16_t>((uint16_t) (p.z() & 0xFFFFu));
                            slm_w[(size_t) (kl + 5u) * LDN + n] = sycl::bit_cast<bf16_t>((uint16_t) (p.z() >> 16));
                            slm_w[(size_t) (kl + 6u) * LDN + n] = sycl::bit_cast<bf16_t>((uint16_t) (p.w() & 0xFFFFu));
                            slm_w[(size_t) (kl + 7u) * LDN + n] = sycl::bit_cast<bf16_t>((uint16_t) (p.w() >> 16));
                        } else {
                            for (uint32_t c = 0u; c < 8u; ++c) {
                                slm_w[(size_t) (kl + c) * LDN + n] =
                                    (k_off + c < K) ? sycl::bit_cast<bf16_t>(gw[c]) : z_bf;
                            }
                        }
                    }
                } else {
                    for (uint32_t c = 0u; c < 8u; ++c) slm_w[(size_t) (kl + c) * LDN + n] = z_bf;
                }
            }

            sycl::group_barrier(grp);

            // 3. Straight-line Xe2 XMX DPAS (2 x TK=16 per K-split SG)
            for (int kk = 0; kk < 32; kk += TK) {
                mx::joint_matrix<sycl::sub_group, bf16_t, mx::use::a, TM, TK, mx::layout::row_major> a;
                mx::joint_matrix<sycl::sub_group, bf16_t, mx::use::b, TK, TN, mx::layout::row_major> b;
                mx::joint_matrix_load(sg, a, p_slm_x + (std::ptrdiff_t) (k_beg + (uint32_t) kk), LDK);
                mx::joint_matrix_load(sg, b, p_slm_w + (std::ptrdiff_t) ((size_t) (k_beg + (uint32_t) kk) * LDN + n_beg), LDN);
                mx::joint_matrix_mad(sg, acc, a, b, acc);
            }

            if (k0 + KC < K) sycl::group_barrier(grp);
        }

        // 4. Reduce 4 K-splits through SLM and apply row_scale once
        const auto p_out = slm_out.template get_multi_ptr<sycl::access::decorated::no>() + (std::ptrdiff_t) (sg_id * 128u);
        mx::joint_matrix_store(sg, acc, p_out, 16, mx::layout::row_major);
        sycl::group_barrier(grp);

        if (k_part == 0u) {
            const uint32_t gn = bn + n_beg + lane;
            if (gn < N) {
                const uint32_t base_sg = n_tile * 4u;
                const float sc = (WeightKind == 0) ? row_scales[gn] : 1.0f;
                const uint32_t m_lim = (T - bm < WM) ? (T - bm) : WM;
                for (uint32_t m = 0u; m < m_lim; ++m) {
                    const size_t off = (size_t) m * 16u + lane;
                    const float sum =
                        slm_out[(size_t) (base_sg + 0u) * 128u + off] +
                        slm_out[(size_t) (base_sg + 1u) * 128u + off] +
                        slm_out[(size_t) (base_sg + 2u) * 128u + off] +
                        slm_out[(size_t) (base_sg + 3u) * 128u + off];
                    const float val = (WeightKind == 0) ? (sum * sc) : sum;
                    float* dst = Y + (size_t) (bm + m) * y_stride + gn;
                    *dst = accumulate ? (*dst + val) : val;
                }
            }
        }
#endif
    }

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
};

template <int WeightKind>
inline void launch_m5_slm_xmx_small_batch(sycl::queue& q, const void* W, const float* row_scales,
                                          const float* X, float* Y, uint32_t T, uint32_t N, uint32_t K,
                                          uint32_t xs, uint32_t ys, bool acc) {
    using Kn = M5SlmXmxSmallBatchKernel<WeightKind>;
    const size_t nM = ((size_t) T + Kn::WM - 1u) / Kn::WM;
    const size_t nN = ((size_t) N + Kn::WN - 1u) / Kn::WN;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<typename Kn::bf16_t, 1> slm_x(sycl::range<1>((size_t) Kn::WM * Kn::LDK), h);
        sycl::local_accessor<typename Kn::bf16_t, 1> slm_w(sycl::range<1>((size_t) Kn::KC * Kn::LDN), h);
        sycl::local_accessor<float, 1> slm_out(sycl::range<1>((size_t) Kn::NSG * 128u), h);
        h.parallel_for(sycl::nd_range<1>(nM * nN * Kn::WG, Kn::WG),
                       Kn{W, row_scales, X, Y, T, N, K, xs, ys, acc ? 1 : 0, slm_x, slm_w, slm_out});
    });
}

template <int WeightKind>
inline void launch_xmx_trunk_gemm(sycl::queue& q, const void* W, const float* row_scales,
                                  const float* X, float* Y, uint32_t T, uint32_t N, uint32_t K,
                                  uint32_t xs, uint32_t ys, bool acc) {
    if (T <= 64u) {
        launch_xmx_trunk_gemm_t<WeightKind, 64u, 128u>(q, W, row_scales, X, Y, T, N, K, xs, ys, acc);
    } else {
        launch_xmx_trunk_gemm_t<WeightKind, 128u, 128u>(q, W, row_scales, X, Y, T, N, K, xs, ys, acc);
    }
}

struct F32ToBf16FlatKernel {
    const float* src;
    uint16_t* dst;
    size_t n_elems;
    uint32_t K;
    uint32_t x_stride;

    void operator()(sycl::nd_item<1> it) const {
        const size_t gid = (size_t) it.get_global_id(0);
        if (x_stride == K && ((((uintptr_t) src) & 15u) == 0u)) {
            const size_t n4 = n_elems >> 2;
            if (gid >= n4) {
                if (gid == n4) {
                    for (size_t i = (n4 << 2); i < n_elems; ++i) {
                        dst[i] = dev_f32_to_bf16_bits(src[i]);
                    }
                }
                return;
            }
            const sycl::float4 v = reinterpret_cast<const sycl::float4*>(src)[gid];
            const uint32_t b0 = (uint32_t) dev_f32_to_bf16_bits(v.x());
            const uint32_t b1 = (uint32_t) dev_f32_to_bf16_bits(v.y());
            const uint32_t b2 = (uint32_t) dev_f32_to_bf16_bits(v.z());
            const uint32_t b3 = (uint32_t) dev_f32_to_bf16_bits(v.w());
            reinterpret_cast<sycl::uint2*>(dst)[gid] = sycl::uint2{b0 | (b1 << 16), b2 | (b3 << 16)};
        } else {
            const size_t base = gid << 2;
            for (size_t o = 0u; o < 4u; ++o) {
                const size_t idx = base + o;
                if (idx >= n_elems) return;
                const size_t r = idx / (size_t) K;
                const size_t c = idx % (size_t) K;
                dst[idx] = dev_f32_to_bf16_bits(src[r * (size_t) x_stride + c]);
            }
        }
    }
};

}  // namespace detail_m5_wr

struct M5XmxScratch {
    uint16_t* x_bf16 = nullptr;
    uint16_t* w_bf16 = nullptr;
    size_t max_x_elems = 0u;
    size_t max_w_elems = 0u;
};

inline void launch_m5_init_streams(sycl::queue& q, const float* embd, float* streams, uint32_t T, uint32_t D) {
    if (T == 0u || D == 0u) return;
    constexpr size_t wg = 256u;
    const size_t gs = ((size_t) T * D + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg), detail_m5_wr::InitStreamsKernel{embd, streams, T, D});
    });
}

inline void launch_m5_hc_read_rmsnorm(sycl::queue& q, const float* streams, const float* hc_read,
                                      const float* norm_w, float* out, uint32_t T, uint32_t D, float eps) {
    if (T == 0u || D == 0u) return;
    constexpr size_t wg = 256u;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(16u), h);
        h.parallel_for(sycl::nd_range<1>((size_t) T * wg, wg),
                       detail_m5_wr::HcReadRmsNormKernel{streams, hc_read, norm_w, out, T, D, eps, smem});
    });
}

inline void launch_m5_hc_write(sycl::queue& q, float* streams, const float* hc_mix,
                               const float* hc_write, const float* update, uint32_t T, uint32_t D) {
    if (T == 0u || D == 0u) return;
    constexpr size_t wg = 256u;
    const size_t gs = ((size_t) T * D + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg),
                       detail_m5_wr::HcWriteKernel{streams, hc_mix, hc_write, update, T, D});
    });
}

inline void launch_m5_rmsnorm(sycl::queue& q, const float* x, const float* w, float* out,
                              uint32_t T, uint32_t D, float eps) {
    if (T == 0u || D == 0u) return;
    constexpr size_t wg = 256u;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(16u), h);
        h.parallel_for(sycl::nd_range<1>((size_t) T * wg, wg),
                       detail_m5_wr::RmsNormKernel{x, w, out, T, D, eps, smem});
    });
}

inline void launch_m5_layernorm(sycl::queue& q, const float* x, const float* w, const float* b, float* out,
                                uint32_t T, uint32_t D, float eps,
                                uint32_t x_stride = 0u, uint32_t y_stride = 0u) {
    if (T == 0u || D == 0u) return;
    const uint32_t xs = (x_stride > 0u) ? x_stride : D;
    const uint32_t ys = (y_stride > 0u) ? y_stride : D;
    constexpr size_t wg = 256u;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(32u), h);
        h.parallel_for(sycl::nd_range<1>((size_t) T * wg, wg),
                       detail_m5_wr::LayerNormKernel{x, w, b, out, T, D, eps, xs, ys, smem});
    });
}

inline void launch_m5_clamped_sqrelu(sycl::queue& q, float* x, uint32_t n, float clamp_scale = 16.0f) {
    if (n == 0u) return;
    constexpr size_t wg = 256u;
    const size_t gs = ((size_t) n + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg), detail_m5_wr::ClampedSqReluKernel{x, n, clamp_scale});
    });
}

inline void launch_m5_add(sycl::queue& q, float* dst, const float* src, uint32_t n) {
    if (n == 0u) return;
    constexpr size_t wg = 256u;
    const size_t gs = ((size_t) n + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg), detail_m5_wr::AddKernel{dst, src, n});
    });
}

inline void launch_m5_linear(sycl::queue& q, const void* W, uint32_t gtype,
                             const float* X, float* Y, uint32_t T, uint32_t N, uint32_t K,
                             uint32_t x_stride, uint32_t y_stride, bool accumulate = false,
                             const float* row_scales = nullptr,
                             const M5XmxScratch* xmx_scratch = nullptr) {
    if (T == 0u || N == 0u || K == 0u) return;
    // Prefill fast path: Phase M5-XT2 Zero-Weight-Scratch On-the-Fly FP8 XMX (2 kernels max, w_bf16 = 0 B)
    // and direct 2D-block-load BF16 XMX -> fallback SLM XmxTrunkGemm -> TiledGemm
    if (T >= 16u && N >= 16u && K >= 16u) {
        const bool xmx_hw = detail_m5_wr::m5_device_supports_bf16_xmx_cached(q.get_device());
        const bool has_x_bf16 =
            xmx_hw && (xmx_scratch != nullptr) && (xmx_scratch->x_bf16 != nullptr) &&
            ((size_t) T * K <= xmx_scratch->max_x_elems);

        if (has_x_bf16 && gtype == m5_io::kM5DevTypeFp8Row && row_scales != nullptr) {
            constexpr size_t wg = 256u;
            const size_t x_elems = (size_t) T * K;
            const size_t gs_x = (((x_elems + 3u) >> 2) + 1u + wg - 1u) / wg * wg;
            q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(gs_x, wg),
                               detail_m5_wr::F32ToBf16FlatKernel{X, xmx_scratch->x_bf16, x_elems, K, x_stride});
            });
            const auto* wf8 = static_cast<const uint8_t*>(W);
            if (T < 48u || N < 96u) {
                detail_m5_wr::submit_fp8_onthefly_xmx<32u, 64u, 64u, 128>(
                    q, wf8, row_scales, xmx_scratch->x_bf16, Y, T, N, K, y_stride, accumulate);
            } else {
                detail_m5_wr::submit_fp8_onthefly_xmx<64u, 128u, 64u, 256>(
                    q, wf8, row_scales, xmx_scratch->x_bf16, Y, T, N, K, y_stride, accumulate);
            }
            return;
        }

        const bool fast_bf16_2d_elig =
            has_x_bf16 && (gtype == m5_io::kGgmlTypeBf16) && !accumulate && (K >= 32u) &&
            ((N & 15u) == 0u) && ((K & 31u) == 0u) && (x_stride == K) && ((y_stride & 15u) == 0u) &&
            ((((uintptr_t) Y) & 63u) == 0u) && ((((uintptr_t) xmx_scratch->x_bf16) & 63u) == 0u) &&
            ((((uintptr_t) W) & 63u) == 0u);
        if (fast_bf16_2d_elig) {
            constexpr size_t wg = 256u;
            const size_t x_elems = (size_t) T * K;
            const size_t gs_x = (((x_elems + 3u) >> 2) + 1u + wg - 1u) / wg * wg;
            q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(gs_x, wg),
                               detail_m5_wr::F32ToBf16FlatKernel{X, xmx_scratch->x_bf16, x_elems, K, x_stride});
            });
            own::xmx_gemm_b70::launch_gemm(q, /*is_bf16=*/true, xmx_scratch->x_bf16,
                                           static_cast<const uint16_t*>(W), Y,
                                           (int64_t) T, (int64_t) N, (int64_t) K, (int64_t) y_stride,
                                           /*accumulate=*/false, /*var=*/0, /*fill_many=*/4096, /*fill_few=*/1024);
            return;
        }

        const bool can_xmx = ((K & 15u) == 0u) &&
                             (gtype == m5_io::kM5DevTypeFp8Row || gtype == m5_io::kGgmlTypeBf16) &&
                             xmx_hw;
        if (can_xmx && gtype == m5_io::kM5DevTypeFp8Row && row_scales != nullptr) {
            detail_m5_wr::launch_xmx_trunk_gemm<0>(q, W, row_scales, X, Y, T, N, K, x_stride, y_stride, accumulate);
            return;
        }
        if (can_xmx && gtype == m5_io::kGgmlTypeBf16) {
            detail_m5_wr::launch_xmx_trunk_gemm<1>(q, W, nullptr, X, Y, T, N, K, x_stride, y_stride, accumulate);
            return;
        }
        if (gtype == m5_io::kM5DevTypeFp8Row && row_scales != nullptr) {
            detail_m5_wr::launch_tiled_gemm<0>(q, W, row_scales, X, Y, T, N, K, x_stride, y_stride, accumulate);
            return;
        } else if (gtype == m5_io::kGgmlTypeBf16) {
            detail_m5_wr::launch_tiled_gemm<1>(q, W, nullptr, X, Y, T, N, K, x_stride, y_stride, accumulate);
            return;
        } else if (gtype == m5_io::kGgmlTypeF16) {
            detail_m5_wr::launch_tiled_gemm<2>(q, W, nullptr, X, Y, T, N, K, x_stride, y_stride, accumulate);
            return;
        } else {
            detail_m5_wr::launch_tiled_gemm<3>(q, W, nullptr, X, Y, T, N, K, x_stride, y_stride, accumulate);
            return;
        }
    }
    static const int small_xmx_min_t = []() noexcept -> int {
        const char* v = archi::env::get("ARCHI_M5_SMALL_XMX");
        if (v != nullptr && (v[0] == '0' || v[0] == 'f' || v[0] == 'n')) return 99;
        if (v != nullptr && (v[0] == '1' || v[0] == 't' || v[0] == 'y')) return 4;
        return 8;  // Default: W in [2..7] uses FP32-exact uint4 coalesced Fp8RowGemvKernel<NC> (faster & lossless!)
    }();
    if (T >= (uint32_t) small_xmx_min_t && T < 16u && N >= 512u && K >= 512u && ((K & 15u) == 0u) &&
        gtype == m5_io::kM5DevTypeFp8Row && row_scales != nullptr &&
        detail_m5_wr::m5_device_supports_bf16_xmx_cached(q.get_device())) {
        detail_m5_wr::launch_m5_slm_xmx_small_batch<0>(q, W, row_scales, X, Y, T, N, K, x_stride, y_stride, accumulate);
        return;
    }
    for (uint32_t t0 = 0; t0 < T;) {
        const uint32_t take = (T - t0 >= 8u) ? 8u : (T - t0);
        const float* xt = X + (size_t) t0 * x_stride;
        float* yt = Y + (size_t) t0 * y_stride;
        if (gtype == m5_io::kM5DevTypeFp8Row && row_scales != nullptr) {
            const auto* wf8 = static_cast<const uint8_t*>(W);
            switch (take) {
                case 8: detail_m5_wr::launch_fp8_row_n<8>(q, wf8, row_scales, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 7: detail_m5_wr::launch_fp8_row_n<7>(q, wf8, row_scales, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 6: detail_m5_wr::launch_fp8_row_n<6>(q, wf8, row_scales, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 5: detail_m5_wr::launch_fp8_row_n<5>(q, wf8, row_scales, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 4: detail_m5_wr::launch_fp8_row_n<4>(q, wf8, row_scales, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 3: detail_m5_wr::launch_fp8_row_n<3>(q, wf8, row_scales, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 2: detail_m5_wr::launch_fp8_row_n<2>(q, wf8, row_scales, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                default: detail_m5_wr::launch_fp8_row_n<1>(q, wf8, row_scales, xt, yt, N, K, x_stride, y_stride, accumulate); break;
            }
        } else if (gtype == m5_io::kGgmlTypeBf16) {
            const auto* wb = static_cast<const uint16_t*>(W);
            switch (take) {
                case 8: detail_m5_wr::launch_bf16_n<8>(q, wb, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 7: detail_m5_wr::launch_bf16_n<7>(q, wb, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 6: detail_m5_wr::launch_bf16_n<6>(q, wb, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 5: detail_m5_wr::launch_bf16_n<5>(q, wb, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 4: detail_m5_wr::launch_bf16_n<4>(q, wb, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 3: detail_m5_wr::launch_bf16_n<3>(q, wb, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 2: detail_m5_wr::launch_bf16_n<2>(q, wb, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                default: detail_m5_wr::launch_bf16_n<1>(q, wb, xt, yt, N, K, x_stride, y_stride, accumulate); break;
            }
        } else if (gtype == m5_io::kGgmlTypeF16) {
            const auto* wh = static_cast<const uint16_t*>(W);
            switch (take) {
                case 8: detail_m5_wr::launch_f16_n<8>(q, wh, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 7: detail_m5_wr::launch_f16_n<7>(q, wh, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 6: detail_m5_wr::launch_f16_n<6>(q, wh, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 5: detail_m5_wr::launch_f16_n<5>(q, wh, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 4: detail_m5_wr::launch_f16_n<4>(q, wh, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 3: detail_m5_wr::launch_f16_n<3>(q, wh, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 2: detail_m5_wr::launch_f16_n<2>(q, wh, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                default: detail_m5_wr::launch_f16_n<1>(q, wh, xt, yt, N, K, x_stride, y_stride, accumulate); break;
            }
        } else {
            const auto* wf = static_cast<const float*>(W);
            switch (take) {
                case 8: detail_m5_wr::launch_f32_n<8>(q, wf, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 7: detail_m5_wr::launch_f32_n<7>(q, wf, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 6: detail_m5_wr::launch_f32_n<6>(q, wf, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 5: detail_m5_wr::launch_f32_n<5>(q, wf, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 4: detail_m5_wr::launch_f32_n<4>(q, wf, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 3: detail_m5_wr::launch_f32_n<3>(q, wf, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                case 2: detail_m5_wr::launch_f32_n<2>(q, wf, xt, yt, N, K, x_stride, y_stride, accumulate); break;
                default: detail_m5_wr::launch_f32_n<1>(q, wf, xt, yt, N, K, x_stride, y_stride, accumulate); break;
            }
        }
        t0 += take;
    }
}

#endif  // SYCL_LANGUAGE_VERSION

}  // namespace archi_own::m5_sycl
