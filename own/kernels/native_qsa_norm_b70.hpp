// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/native_qsa_norm_b70.hpp - ArcHitecture Phase 16 Track K3: the QSA RMS norm with a per-column weight (and its
// grouped-gamma and q8_1-output forms) of src/kernels/xe/native_qsa.cpp, and the sigmoid output gate's plain form, for the Arc Pro
// B70 (Xe2).  Header only (SYCL 2020), zero strata/* or src/* includes: the q8_1 finite-clamp / quantize helpers of
// src/kernels/xe/q8_1_finite.hpp (#606) are transcribed below, so the results are the engine's bits (0-ULP).
//
// Arithmetic of ggml-cuda's norm.cu / unary.cu at pinned llama.cpp 3cf03257 (MIT License, Copyright (c) 2023-2026 The ggml
// authors): CUDA's expf / rsqrtf under fast math are the precise exp and sycl::rsqrt here.  No `#pragma clang fp` (Track K3 rule).
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace own::native_qsa_norm_b70 {

constexpr int kWarp = 32;

// #606: the q8_1 block's scale and sum kept finite (largest finite half), the block's quantized value for a finite scale
constexpr float kHalfMax = 65504.0f;
inline float q8_1_finite(const float v) { return sycl::fabs(v) > kHalfMax ? sycl::copysign(kHalfMax, v) : v; }
inline int8_t q8_1_quant(const float xi, const float d, const float amax) {
    if (amax == 0.0f) return 0;
    const float q = sycl::round(xi / d);
    return (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}

inline float warp_sum(const sycl::sub_group& sg, float value) {
    for (int offset = 16; offset; offset >>= 1) value += sycl::permute_group_by_xor(sg, value, offset);
    return value;
}
inline float warp_max(const sycl::sub_group& sg, float value) {
    for (int offset = 16; offset; offset >>= 1) value = sycl::fmax(value, sycl::permute_group_by_xor(sg, value, offset));
    return value;
}

// native_mmvq's activation block: the scale and the sum as fp16, then the 32 values
struct Q81 { sycl::half2 ds; int8_t qs[32]; };
static_assert(sizeof(Q81) == 36, "a q8_1 block is 36 bytes");

// gamma: `groups` rows of n_cols, row r takes gamma row r % groups (1: one gamma for every row).  q8 (n_cols a multiple of 32):
// the output also as q8_1 blocks, each the 32 columns one sub-group writes in a pass, with native_quantize_q8_1's reductions
// over the stored values.  The caller's block size: 256, 512 or 1024 (the sums' order follows it).
template <int BlockSize>
sycl::event norm_b70(sycl::queue& q, const float* input, const float* gamma_all, float* output, int n_cols, int n_rows,
                     float epsilon, int groups = 1, void* q8 = nullptr) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sums(sycl::range<1>(32), h);
        h.parallel_for(sycl::nd_range<1>(std::size_t(n_rows) * BlockSize, BlockSize),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int tid = int(it.get_local_id(0));
            const std::size_t row_offset = it.get_group(0) * std::size_t(n_cols);
            const float* gamma = gamma_all + (it.get_group(0) % std::size_t(groups)) * std::size_t(n_cols);
            const float* in = input + row_offset;
            float* out = output + row_offset;
            float partial = 0.0f;
            for (std::size_t col = tid; col < std::size_t(n_cols); col += BlockSize) {
                const float x = in[col];
                partial += x * x;
            }
            partial = warp_sum(sg, partial);
            const int lane = tid % 32;
            if (lane == 0) sums[tid / 32] = partial;
            // all reads of the input for the reduction precede this barrier, so the operation may run in place
            sycl::group_barrier(it.get_group());
            partial = lane < BlockSize / 32 ? sums[lane] : 0.0f;
            partial = warp_sum(sg, partial);
            const float mean = partial / n_cols;
            const float scale = sycl::rsqrt(mean + epsilon);
            Q81* blocks = static_cast<Q81*>(q8);
            for (std::size_t col = tid; col < std::size_t(n_cols); col += BlockSize) {
                const float v = scale * in[col] * gamma[col];
                out[col] = v;
                if (blocks == nullptr) continue;
                const float amax = warp_max(sg, sycl::fabs(v));
                const float sum = warp_sum(sg, v);
                const float d = q8_1_finite(amax / 127.0f);
                const std::size_t i = row_offset + col;
                blocks[i / 32].qs[i % 32] = q8_1_quant(v, d, amax);
                if (lane == 0) blocks[i / 32].ds = sycl::half2(sycl::half(d), sycl::half(q8_1_finite(sum)));
            }
        });
    });
}

// The launcher's choice of block size (wg = 256 below 1024 columns, else the device's work-group up to 1024)
inline sycl::event norm_dispatch_b70(sycl::queue& q, int wg, const float* input, const float* gamma, float* output, int n_cols,
                                     int n_rows, float epsilon, int groups = 1, void* q8 = nullptr) {
    if (wg == 1024) return norm_b70<1024>(q, input, gamma, output, n_cols, n_rows, epsilon, groups, q8);
    if (wg == 512) return norm_b70<512>(q, input, gamma, output, n_cols, n_rows, epsilon, groups, q8);
    return norm_b70<256>(q, input, gamma, output, n_cols, n_rows, epsilon, groups, q8);
}

}  // namespace own::native_qsa_norm_b70
