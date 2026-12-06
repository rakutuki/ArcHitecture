// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/copy2d_b70.hpp - 2D pitched device copy SYCL kernel (graph-capture compatible).
#pragma once

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

namespace archi_own::copy2d_b70 {

inline void launch_copy2d_async(sycl::queue& queue, void* dst, size_t dpitch,
                                const void* src, size_t spitch,
                                size_t width, size_t height) {
    if (width == 0 || height == 0) return;
    const bool words = (((uintptr_t) dst | (uintptr_t) src | dpitch | spitch | width) % 4) == 0;
    if (words) {
        const size_t w = width / 4, dp = dpitch / 4, sp = spitch / 4;
        auto* d = static_cast<uint32_t*>(dst);
        const auto* x = static_cast<const uint32_t*>(src);
        queue.parallel_for(sycl::range<2>(height, w),
                           [=](sycl::id<2> id) { d[id[0] * dp + id[1]] = x[id[0] * sp + id[1]]; });
    } else {
        auto* d = static_cast<uint8_t*>(dst);
        const auto* x = static_cast<const uint8_t*>(src);
        queue.parallel_for(sycl::range<2>(height, width),
                           [=](sycl::id<2> id) { d[id[0] * dpitch + id[1]] = x[id[0] * spitch + id[1]]; });
    }
}

}  // namespace archi_own::copy2d_b70
