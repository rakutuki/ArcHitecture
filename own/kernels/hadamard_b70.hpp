// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/hadamard_b70.hpp - ArcHitecture Phase 15 Track 1: APR's block Hadamard rotation of the rows of a matrix:
// y = H_block (signs * x) per block of each row, a work-group a block.  Each butterfly is the CPU's (hadamard.cpp: a + c,
// a - c in the same order, then the scale), so the rotated values are the same floats; a work-group smaller than the block's
// pairs (the device's limit) takes several pairs a work-item.
//
// `signs` is the caller's device vector of `width` signs (or nullptr for none): this header allocates nothing and waits for
// nothing (the host-side cache of device sign vectors stays in src/kernels/xe/iq_kernels.cpp, hadamard_device_signs).
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace own::hadamard_b70 {

/// Whether `block` is a valid Hadamard block for rows of `width` values (a power of two >= 2 dividing the width).
inline bool block_ok(int64_t width, int block) { return block >= 2 && (block & (block - 1)) == 0 && width % block == 0; }

template<typename T>
sycl::event launch_hadamard_rows(sycl::queue& q, const T* x, T* y, int64_t rows, int64_t width, int block,
                                 const float* signs) {
    if (!block_ok(width, block))
        throw std::invalid_argument("hadamard: block " + std::to_string(block) + " is not a power of two dividing the row width " +
                                    std::to_string(width));
    const size_t max_wg = q.get_device().get_info<sycl::info::device::max_work_group_size>();
    const size_t wg = std::min<size_t>((size_t) block / 2, max_wg);
    const size_t nb = (size_t) (width / block);
    const float scale = 1.0f / std::sqrt((float) block);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> buf(sycl::range<1>((size_t) block), h);
        // the rows on the fast dimension: a prompt chunk's T * K rows pass the 65535 a CUDA or HIP grid allows in y
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(nb, (size_t) rows * wg), sycl::range<2>(1, wg)),
                       [=](sycl::nd_item<2> it) {
            const int lid = (int) it.get_local_id(1), n = (int) wg;
            const int64_t col0 = (int64_t) it.get_group(0) * block;
            const int64_t base = (int64_t) it.get_group(1) * width + col0;
            for (int i = lid; i < block; i += n) {
                float v = (float) x[base + i];
                if (signs) v *= signs[col0 + i];
                buf[i] = v;
            }
            for (int len = 1; len < block; len <<= 1) {
                sycl::group_barrier(it.get_group());
                for (int p = lid; p < block / 2; p += n) {
                    const int i = (p / len) * 2 * len + p % len;
                    const float a = buf[i], c = buf[i + len];
                    buf[i] = a + c;
                    buf[i + len] = a - c;
                }
            }
            sycl::group_barrier(it.get_group());
            for (int i = lid; i < block; i += n) y[base + i] = (T) (buf[i] * scale);
        });
    });
}

}  // namespace own::hadamard_b70
