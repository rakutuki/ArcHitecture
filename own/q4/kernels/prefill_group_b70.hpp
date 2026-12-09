// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/prefill_group_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/prefill_group_b70.hpp - ArcHitecture M5-3b (Track B / B1): the prefill's MoE grouping on the GPU.
// The engine groups the (token, k) -> expert pairs on the host (a D2H of the ids, a counting loop, an H2D of slot / src):
//     for (i = 0; i < T*K; ++i) { e = ids[i]; p = fill[e]++; slot[i] = p; src[p] = i / K; }
// with fill[] the exclusive offsets of the experts' order.  These two kernels produce the same slot / src bits on the
// device, with integer arithmetic only (no float, so no fp-contract question), fully deterministic:
//   hist_and_scan_512_b70   pass 1: 256 work-groups of one 32-wide sub-group each count their contiguous chunk of ids
//                           per expert (local memory, lane-lockstep conflict resolution, no atomics); pass 1b: one
//                           work-item per expert turns the 256 block counts into exclusive block offsets and the total
//   scatter_slots_512_b70   256 work-groups walk the same chunks in the same order; a pair's slot = the expert's offset
//                           (given by the caller, in whatever expert order) + the expert's block offset + its rank in
//                           the block's order, which is the CPU loop's order
// The launches rely on an in-order queue (no explicit dependencies).
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace own::prefill_group_b70 {

constexpr int kExperts = 256;
constexpr int kBlocks = 256;
constexpr int kWarp = 32;

// workspace: blk_off [kBlocks x kExperts] int32 (256 KiB), then off_dev [kExperts], cnt_dev [kExperts]
constexpr size_t kBlkOffElems = (size_t) kBlocks * kExperts;
constexpr size_t kScratchBytes = (kBlkOffElems + kExperts + kExperts) * sizeof(int32_t);

// ids [N], N = T*K.  Out: blk_off [kBlocks x kExperts] (the exclusive offset of expert e at the start of block b),
// cnt_dev [kExperts] (the number of ids equal to e; ids outside 0..255 are not counted).
inline void hist_and_scan_512_b70(sycl::queue& q, const int32_t* ids, int64_t N, int32_t* blk_off, int32_t* cnt_dev) {
    if (N <= 0) {
        q.fill(cnt_dev, int32_t(0), (size_t) kExperts);
        return;
    }
    const int64_t chunk = (N + kBlocks - 1) / kBlocks;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> lcnt(sycl::range<1>(kExperts), h);
        h.parallel_for(sycl::nd_range<1>(kBlocks * kWarp, kWarp), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            sycl::sub_group sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id();
            const int b = (int) it.get_group(0);
            const int64_t start = (int64_t) b * chunk;
            const int64_t end = std::min<int64_t>(N, start + chunk);
            for (int e = lane; e < kExperts; e += kWarp) lcnt[e] = 0u;
            sycl::group_barrier(sg);
            for (int64_t base = start; base < end; base += kWarp) {
                const int64_t p = base + lane;
                const int e = (p < end) ? ids[p] : -1;
                int first_lane = -1, total = 0;
                for (int j = 0; j < kWarp; ++j) {
                    const int ej = sycl::select_from_group(sg, e, (uint32_t) j);
                    if (ej == e) {
                        if (first_lane < 0) first_lane = j;
                        ++total;
                    }
                }
                if (e >= 0 && e < kExperts && lane == first_lane) lcnt[e] += (uint32_t) total;
                sycl::group_barrier(sg);
            }
            for (int e = lane; e < kExperts; e += kWarp) blk_off[(size_t) b * kExperts + e] = (int32_t) lcnt[e];
        });
    });
    q.submit([&](sycl::handler& h) {
        static_assert(kExperts % kWarp == 0, "kExperts must be a multiple of kWarp");
        h.parallel_for(sycl::nd_range<1>((size_t) kExperts, kWarp), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int e = (int) it.get_global_id(0);
            int32_t sum = 0;
            for (int b = 0; b < kBlocks; ++b) {
                const int32_t c = blk_off[(size_t) b * kExperts + e];
                blk_off[(size_t) b * kExperts + e] = sum;
                sum += c;
            }
            cnt_dev[e] = sum;
        });
    });
}

// ids [T*K]; blk_off from hist_and_scan_512_b70; off_dev [kExperts] the experts' exclusive start slots (any order).
// Out: slot_dev [T*K] (the pair's slot), src_dev [T*K] (the token of the slot).
inline void scatter_slots_512_b70(sycl::queue& q, const int32_t* ids, int64_t T, int K, const int32_t* blk_off,
                                  const int32_t* off_dev, int32_t* slot_dev, int32_t* src_dev) {
    const int64_t N = T * (int64_t) K;
    if (N <= 0) return;
    const int64_t chunk = (N + kBlocks - 1) / kBlocks;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> cur(sycl::range<1>(kExperts), h);
        h.parallel_for(sycl::nd_range<1>(kBlocks * kWarp, kWarp), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            sycl::sub_group sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id();
            const int b = (int) it.get_group(0);
            const int64_t start = (int64_t) b * chunk;
            const int64_t end = std::min<int64_t>(N, start + chunk);
            for (int e = lane; e < kExperts; e += kWarp) cur[e] = (uint32_t) (off_dev[e] + blk_off[(size_t) b * kExperts + e]);
            sycl::group_barrier(sg);
            for (int64_t base = start; base < end; base += kWarp) {
                const int64_t p = base + lane;
                const int e = (p < end) ? ids[p] : -1;
                int first_lane = -1, rank = 0, total = 0;
                for (int j = 0; j < kWarp; ++j) {
                    const int ej = sycl::select_from_group(sg, e, (uint32_t) j);
                    if (ej == e) {
                        if (first_lane < 0) first_lane = j;
                        if (j < lane) ++rank;
                        ++total;
                    }
                }
                const bool ok = (e >= 0 && e < kExperts);
                const uint32_t base_slot = (ok && lane == first_lane) ? cur[e] : 0u;
                if (ok && lane == first_lane) cur[e] = base_slot + (uint32_t) total;
                const uint32_t chosen = sycl::select_from_group(sg, base_slot, (uint32_t) (first_lane >= 0 ? first_lane : 0));
                if (ok) {
                    const uint32_t slot = chosen + (uint32_t) rank;
                    slot_dev[p] = (int32_t) slot;
                    const int32_t tok = (p <= 0x7FFFFFFF)
                        ? (int32_t) (K == 8 ? (uint32_t) p >> 3 : (uint32_t) p / (uint32_t) K)
                        : (int32_t) (p / K);
                    src_dev[slot] = tok;
                }
                sycl::group_barrier(sg);
            }
        });
    });
}

}  // namespace own::prefill_group_b70
