// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/b70_planar_down.hpp - ArcHitecture M3-2: the down projection y = W x for one matrix in the .b70w planar-tiled
// layout (own/weights/b70_pack_format.hpp), x as q8_1 blocks.  Header only, SYCL 2020, sub-group 16.
//
// One sub-group takes one row tile (16 output rows, lane = row).  Per 32-column block it reads
//   - 16 fp16 scales: 32 B, lane l at [(rt * k_blks + kb) * 16 + l]
//   - 8 int32 weight words (4 int8 each): step st at [((rt * k_blks + kb) * 8 + st) * 16 + l], i.e. 64 B contiguous
//     across the sub-group for every step
// and the x block (the same for every lane), then sum += dw * dx * dot(w, x) with the integer dot in int32.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

#if defined(__SYCL_DEVICE_ONLY__)
extern SYCL_EXTERNAL int __spirv_SDotKHR(int, int, int);   // SPIR-V OpSDot, 4 x int8, format 0
#endif

namespace archi_own {

/// ggml's block_q8_1 as the activation quantizer writes it: ds = (d, s) in fp16, then 32 int8 (36 B = 9 int32 words)
struct B70Q81Block {
    sycl::half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(B70Q81Block) == 36, "q8_1 block is 36 bytes");

namespace b70 {
inline int dot4x8(int32_t a, int32_t b, int acc) {
#if defined(__SYCL_DEVICE_ONLY__)
    return acc + __spirv_SDotKHR(a, b, 0);
#else
    for (int i = 0; i < 4; ++i)
        acc += (int) (int8_t) ((uint32_t) a >> (8 * i)) * (int) (int8_t) ((uint32_t) b >> (8 * i));
    return acc;
#endif
}
}  // namespace b70

class b70_planar_down_kernel;

/// rows % 16 == 0, cols % 32 == 0.  scales_f16 / qs_i8 are the two planes of one matrix; x_q8_1 holds cols / 32 blocks.
inline sycl::event launch_b70_planar_down(sycl::queue& q, const uint16_t* scales_f16, const int8_t* qs_i8, const void* x_q8_1,
                                          float* out_f32, int rows, int cols) {
    constexpr size_t kWg = 128;   // 8 sub-groups
    const int row_tiles = rows / 16;
    const int k_blks = cols / 32;
    const size_t groups = ((size_t) row_tiles * 16 + kWg - 1) / kWg;
    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<b70_planar_down_kernel>(
            sycl::nd_range<1>(groups * kWg, kWg), [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const sycl::sub_group sg = item.get_sub_group();
                const int lane = (int) sg.get_local_linear_id();
                const int rt = (int) (item.get_global_linear_id() / 16);
                if (rt >= row_tiles) return;   // uniform per sub-group
                const B70Q81Block* x_blk = static_cast<const B70Q81Block*>(x_q8_1);
                const int32_t* w32 = reinterpret_cast<const int32_t*>(qs_i8);
                float sum = 0.0f;
                for (int kb = 0; kb < k_blks; ++kb) {
                    const size_t tile = (size_t) rt * (size_t) k_blks + (size_t) kb;
                    const float dw = (float) sycl::bit_cast<sycl::half>(scales_f16[tile * 16 + (size_t) lane]);
                    const float dx = (float) x_blk[kb].ds[0];
                    const int32_t* xw = reinterpret_cast<const int32_t*>(x_blk[kb].qs);
                    int acc = 0;
#pragma unroll
                    for (int st = 0; st < 8; ++st) {
                        const int32_t w4 = w32[(tile * 8 + (size_t) st) * 16 + (size_t) lane];
                        acc = b70::dot4x8(w4, xw[st], acc);
                    }
                    sum = sycl::fma(dw * dx, (float) acc, sum);
                }
                out_f32[(size_t) rt * 16 + (size_t) lane] = sum;
            });
    });
}

}  // namespace archi_own
