// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/mmvq_aux_b70.hpp - ArcHitecture Phase 15 Track 2: the auxiliary kernels of the decode MMVQ file:
//   swiglu_f32_b70      out = gate / (1 + exp(-gate)) * up in FP32 (`out` may be `gate`)
//   q8_0_to_rows_b70    Q8_0 rows (GGUF blocks of 34 B) -> the kNativeQ8Rows layout (qs array, then d array), per row
//   q6_k_to_rows_b70    Q6_K rows (GGUF blocks of 210 B) -> the kNativeQ6KRows layout (ql, qh, scales, d arrays), per row
// Header only (SYCL 2020), self-contained.  The expressions are the legacy kernels' bit for bit: the SwiGLU has a division
// and a product and no add, so there is nothing for a floating-point contraction to fuse.
// No engine includes (only SYCL, the STL and m15_common_b70.hpp).
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

#include "kernels/m15_common_b70.hpp"

namespace own::mmvq_aux_b70 {

constexpr std::size_t kQ80Bytes = 34;    // sizeof(block_q8_0)
constexpr std::size_t kQ6KBytes = 210;   // sizeof(block_q6_K)

inline void swiglu_f32_b70(sycl::queue& q, const float* gate, const float* up, float* out, int64_t n_in, int64_t ncols) {
    q.parallel_for(sycl::range<1>((std::size_t) n_in * (std::size_t) ncols), [=](sycl::id<1> id) {
        const std::size_t i = id[0];
        const float g = gate[i];
        out[i] = g / (1.0f + sycl::exp(-g)) * up[i];
    });
}

/// n_in % 64 == 0 (an even number of 32-element blocks a row).  src == dst (in place) or two buffers: one work-group a row,
/// the row goes through local memory, then each byte is written to its place in the split arrays.
inline void q8_0_to_rows_b70(sycl::queue& q, const void* src, void* dst, int64_t n_in, int64_t n_out) {
    const int bpr = (int) (n_in / 32);
    const std::size_t row_bytes = std::size_t(bpr) * kQ80Bytes;
    const auto* s = static_cast<const uint8_t*>(src);
    auto* w = static_cast<uint8_t*>(dst);
    constexpr int WG = 256;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> row(sycl::range<1>(row_bytes), h);
        h.parallel_for(sycl::nd_range<1>(std::size_t(n_out) * WG, WG), [=](sycl::nd_item<1> it) {
            const uint8_t* rs = s + it.get_group(0) * row_bytes;
            uint8_t* r = w + it.get_group(0) * row_bytes;
            const int t = (int) it.get_local_id(0);
            for (std::size_t i = t; i < row_bytes; i += WG) row[i] = rs[i];
            sycl::group_barrier(it.get_group());
            for (std::size_t i = t; i < row_bytes; i += WG) {
                const std::size_t b = i / kQ80Bytes, o = i % kQ80Bytes;
                r[o < 2 ? std::size_t(bpr) * 32 + b * 2 + o : b * 32 + (o - 2)] = row[i];
            }
        });
    });
}

/// n_in % 512 == 0 (an even number of 256-element blocks a row).  As q8_0_to_rows_b70.
inline void q6_k_to_rows_b70(sycl::queue& q, const void* src, void* dst, int64_t n_in, int64_t n_out) {
    const int bpr = (int) (n_in / 256);
    const std::size_t row_bytes = std::size_t(bpr) * kQ6KBytes;
    const auto* s = static_cast<const uint8_t*>(src);
    auto* w = static_cast<uint8_t*>(dst);
    constexpr int WG = 256;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> row(sycl::range<1>(row_bytes), h);
        h.parallel_for(sycl::nd_range<1>(std::size_t(n_out) * WG, WG), [=](sycl::nd_item<1> it) {
            const uint8_t* rs = s + it.get_group(0) * row_bytes;
            uint8_t* r = w + it.get_group(0) * row_bytes;
            const int t = (int) it.get_local_id(0);
            for (std::size_t i = t; i < row_bytes; i += WG) row[i] = rs[i];
            sycl::group_barrier(it.get_group());
            for (std::size_t i = t; i < row_bytes; i += WG) {
                const std::size_t b = i / kQ6KBytes, o = i % kQ6KBytes;
                std::size_t to;
                if (o < 128) to = b * 128 + o;
                else if (o < 192) to = std::size_t(bpr) * 128 + b * 64 + (o - 128);
                else if (o < 208) to = std::size_t(bpr) * 192 + b * 16 + (o - 192);
                else to = std::size_t(bpr) * 208 + b * 2 + (o - 208);
                r[to] = row[i];
            }
        });
    });
}

}  // namespace own::mmvq_aux_b70
