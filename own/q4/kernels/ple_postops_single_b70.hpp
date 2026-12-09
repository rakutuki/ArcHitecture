// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/ple_postops_single_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/ple_postops_single_b70.hpp - ArcHitecture Phase 16 Track K1: the remaining SYCL device kernels of
// src/kernels/xe/native_ple_postops.cpp's single-token path: the per-group gate (SUM_ROWS with 512 work-items for a
// 2048-wide row), the gated value, and the dilated convolution with the residual.  Header only (SYCL 2020).
// The arithmetic is the pinned ggml-cuda operators': the materialized product rounding (never a dot fma), the fma with a
// zero addend (ggml SCALE's zero bias) stays an fma, expf and sqrtf are the precise ones.  OWN=1 and the verbatim
// m16_legacy bodies (m16_xe_legacy_native_ple_postops.cpp) give the same bits (0-ULP).  Every function only submits and
// returns its event.
#pragma once

#include "ngram_ple_q4.hpp"   // B1: the Q4 PLE / n-gram geometry (own/q4/kernels/ngram_ple_q4.hpp)

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace own::ple_postops_single_b70 {

namespace detail {

constexpr int N = 2048, H = 4, D = N * H, HISTORY = 9;
constexpr int WARP = 32;

inline float warp_sum(const sycl::sub_group& sg, float x) {
    for (int offset = 16; offset; offset >>= 1) x += sycl::permute_group_by_xor(sg, x, offset);
    return x;
}

inline float silu(float x) { return x / (1.0f + sycl::exp(-x)); }

// Exact fp16 bits -> f32 (no rounding, subnormals kept)
inline float f32_from_f16(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t ex = (h >> 10) & 0x1Fu, man = h & 0x3FFu;
    uint32_t out;
    if (ex == 0) {
        if (man == 0) {
            out = sign;
        } else {
            uint32_t m = man;
            int s = 0;
            while ((m & 0x400u) == 0) { m <<= 1; ++s; }
            out = sign | ((uint32_t) (113 - s) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (ex == 31) {
        out = sign | 0x7F800000u | (man << 13);
    } else {
        out = sign | ((ex - 15 + 127) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

}  // namespace detail

// SUM_ROWS with 512 work-items for a 2048-wide row (the original's 2560 used all eight partial lanes; here j >= 4 always hits d >= N and adds 0.0f): eight partial lanes per work-item and the materialized product
// rounding (never a dot fma), then the scaled signed square root and the sigmoid
inline sycl::event ple_gate_b70(sycl::queue& q, const float* key, const float* query, float* g, int rows, float scale) {
    using namespace detail;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> partials(sycl::range<1>(32), h);
        h.parallel_for(sycl::nd_range<1>((size_t) rows * 512, 512), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int tid = (int) it.get_local_id(0);
            const size_t row = it.get_group(0);
            float sums[8] = {};
            for (int j = 0; j < 8; ++j) {
                const int d = tid + j * 512;
                const float p = d < N ? key[row * N + d] * query[row * N + d] : 0.0f;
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

// gated[i] = value[i % N] * gate[i / N]
inline sycl::event ple_gated_value_b70(sycl::queue& q, const float* value, const float* gt, float* gated) {
    using namespace detail;
    return q.parallel_for(sycl::range<1>(D), [=](sycl::id<1> id) {
        const int i = int(id[0]);
        gated[i] = value[i % N] * gt[i / N];
    });
}

// the dilated convolution (history taps 0, 3, 6 and the normalized current value, fp16 weights), its SiLU and the residual
inline sycl::event ple_conv_residual_b70(sycl::queue& q, const float* normalized, const float* history,
                                         const uint16_t* weights, float* conv, float* result, const float* hidden,
                                         const float* gated) {
    using namespace detail;
    return q.parallel_for(sycl::range<1>(D), [=](sycl::id<1> id) {
        const int c = int(id[0]);
        float sum = 0;
        for (int k = 0; k < 4; ++k) {
            const float x = k == 3 ? normalized[c] : history[c * HISTORY + 3 * k];
            const float term = x * f32_from_f16(weights[c * 4 + k]);
            sum = k == 0 ? term : sum + term;
        }
        const float activation = silu(sum);
        conv[c] = activation;
        // an exact hidden/result alias is safe: each work-item owns one element
        result[c] = hidden[c] + (gated[c] + activation);
    });
}

}  // namespace own::ple_postops_single_b70
