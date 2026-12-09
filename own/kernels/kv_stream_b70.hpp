// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/kv_stream_b70.hpp - ArcHitecture Phase 12 Track C: KV streaming (host pools <-> a ring of VRAM slots, resolved
// on the device) for the Arc Pro B70 (Xe2).  Header only (SYCL 2020), free of the engine's headers.  Every kernel computes with the
// engine's expression in the engine's order (tests/legacy_xe/m12_xe_legacy.cpp keeps the old body), so the results are the same
// bits: the resolve kernel is one work-group of RT (1024 where the device takes it) with the CLOCK sweep and the
// block scan unchanged, the copy kernel is 96 groups of 128 moving 16-byte words.
// The resolve's miss order is the order of the work-items' atomic claims (not deterministic); the slot a victim gets depends
// only on the slot order, so the set of victims, the counters and the stamps are the same on every run.
// Not used here: any fp-contraction pragma (one ContractionOff in an IGC SPIR-V image changes the other kernels'
// FMA contraction) and any event-dependency call (the launches are in-order and captured).
#pragma once

#include <sycl/sycl.hpp>
#include "runtime/env_b70.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#ifndef OWN_M12_XE_OWN_SWITCH
#define OWN_M12_XE_OWN_SWITCH
namespace own::m12_xe {
// ARCHI_M12_XE_OWN (default 1 = the own/ kernels, 0 = the legacy bodies where the build carries them).  Read once: a
// decode window is recorded once, and a process sets the variable before its first launch.
inline bool own_on() {
    static const bool on = [] {
        const char* v = archi::env::get("ARCHI_M12_XE_OWN");
        return !(v != nullptr && v[0] == '0');
    }();
    return on;
}
}  // namespace own::m12_xe
#endif

namespace own::kv_stream_b70 {

inline constexpr int kWarp = 32;
inline constexpr int kCtlInts = 16;    // [0] epoch [1] hand [2] misses [3] overflow; u64 at [4] misses, [6] lookups, [8] calls
inline constexpr int kStepCount = 4;   // QsaStep::kStepCount
inline constexpr int kStepWidth = 3;   // QsaStep::kStepWidth
inline constexpr int kQ8Group = 64;    // KV_Q8_GROUP

enum Format : int { kF16 = 0, kInt8 = 1, kQ4 = 2, kHybrid = 3 };

// The residency map (the engine's KvStreamMap): device memory at fixed addresses.
struct Map {
    int32_t* page_table = nullptr;
    int32_t* slot_block = nullptr;
    int32_t* slot_stamp = nullptr;
    int32_t* slot_ref = nullptr;
    int32_t* ctl = nullptr;
    int32_t* miss_block = nullptr;
    int32_t* miss_slot = nullptr;
    int64_t n_blocks = 0;
    int64_t n_slots = 0;
};

// The host copy (KvHostPools) and the VRAM slot pools (QsaAttnPools): same fields.
struct Host {
    uint16_t* k_pool = nullptr;
    uint16_t* v_pool = nullptr;
    int8_t* k_q = nullptr;
    int8_t* v_q = nullptr;
    uint16_t* k_scale = nullptr;
    uint16_t* v_scale = nullptr;
    uint8_t* k_q4 = nullptr;
    uint8_t* v_q4 = nullptr;
};
struct Slots {
    const uint16_t* k_pool = nullptr;
    const uint16_t* v_pool = nullptr;
    const int8_t* k_q = nullptr;
    const int8_t* v_q = nullptr;
    const uint16_t* k_scale = nullptr;
    const uint16_t* v_scale = nullptr;
    const uint8_t* k_q4 = nullptr;
    const uint8_t* v_q4 = nullptr;
};
struct Shapes {   // the three QsaShapes fields a block's size depends on
    int64_t n_head_kv = 0, page_size = 0, head_dim = 0;
};

struct Counters {
    uint64_t misses = 0, lookups = 0, calls = 0;
    bool overflow = false;
};

namespace detail {

inline uint64_t q4_bytes_per_head(int head_dim) { return (uint64_t) (head_dim / 32) * 18; }   // block_q4_0 = 18 B

struct Runs {
    const uint8_t* src[4];
    uint8_t* dst[4];
    int len[4];
    int n;
};

inline Runs runs_of(const Slots& slots, const Host& host, int fmt, const Shapes& s) {
    const int rows = (int) (s.n_head_kv * s.page_size);
    Runs r{};
    if (fmt == kHybrid) {   // K8V4: int8 K codes, their scales, rotated q4_0 V
        const int codes = rows * (int) s.head_dim, scales = rows * (int) (s.head_dim / kQ8Group) * 2;
        const int v = rows * (int) q4_bytes_per_head((int) s.head_dim);
        r.src[0] = (const uint8_t*) host.k_q;     r.dst[0] = (uint8_t*) slots.k_q;     r.len[0] = codes;
        r.src[1] = (const uint8_t*) host.k_scale; r.dst[1] = (uint8_t*) slots.k_scale; r.len[1] = scales;
        r.src[2] = (const uint8_t*) host.v_q4;    r.dst[2] = (uint8_t*) slots.v_q4;    r.len[2] = v;
        r.n = 3;
    } else if (fmt == kQ4) {
        const int bytes = rows * (int) q4_bytes_per_head((int) s.head_dim);
        r.src[0] = (const uint8_t*) host.k_q4; r.dst[0] = (uint8_t*) slots.k_q4; r.len[0] = bytes;
        r.src[1] = (const uint8_t*) host.v_q4; r.dst[1] = (uint8_t*) slots.v_q4; r.len[1] = bytes;
        r.n = 2;
    } else if (fmt == kInt8) {
        const int codes = rows * (int) s.head_dim, scales = rows * (int) (s.head_dim / kQ8Group) * 2;
        r.src[0] = (const uint8_t*) host.k_q;     r.dst[0] = (uint8_t*) slots.k_q;     r.len[0] = codes;
        r.src[1] = (const uint8_t*) host.v_q;     r.dst[1] = (uint8_t*) slots.v_q;     r.len[1] = codes;
        r.src[2] = (const uint8_t*) host.k_scale; r.dst[2] = (uint8_t*) slots.k_scale; r.len[2] = scales;
        r.src[3] = (const uint8_t*) host.v_scale; r.dst[3] = (uint8_t*) slots.v_scale; r.len[3] = scales;
        r.n = 4;
    } else {
        const int bytes = rows * (int) s.head_dim * 2;
        r.src[0] = (const uint8_t*) host.k_pool; r.dst[0] = (uint8_t*) slots.k_pool; r.len[0] = bytes;
        r.src[1] = (const uint8_t*) host.v_pool; r.dst[1] = (uint8_t*) slots.v_pool; r.len[1] = bytes;
        r.n = 2;
    }
    return r;
}

template <class T>
using global_atomic = sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                       sycl::access::address_space::global_space>;
template <class T>
using local_atomic = sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                      sycl::access::address_space::local_space>;

// Exclusive work-group scan of one int per work-item; `total` is the group's sum.  NW sub-groups of kWarp (at most 32).
template <int NW>
inline int block_scan(const sycl::nd_item<1>& it, int v, const sycl::local_accessor<int, 1>& warp_sums, int& total) {
    const sycl::sub_group sg = it.get_sub_group();
    const int lane = (int) sg.get_local_linear_id(), w = (int) sg.get_group_linear_id();
    const int x = sycl::inclusive_scan_over_group(sg, v, sycl::plus<int>());
    if (lane == kWarp - 1) warp_sums[w] = x;
    sycl::group_barrier(it.get_group());
    if (w == 0) {
        const int y = sycl::inclusive_scan_over_group(sg, lane < NW ? (int) warp_sums[lane] : 0, sycl::plus<int>());
        if (lane < NW) warp_sums[lane] = y;
    }
    sycl::group_barrier(it.get_group());
    total = warp_sums[NW - 1];
    const int excl = x - v + (w > 0 ? (int) warp_sums[w - 1] : 0);
    sycl::group_barrier(it.get_group());
    return excl;
}

}  // namespace detail

/// The largest of 1024, 512 and 256 work-items that `q`'s device takes.
inline int work_group_upto_1024(const sycl::queue& q) {
    const size_t m = q.get_device().get_info<sycl::info::device::max_work_group_size>();
    return m >= 1024 ? 1024 : m >= 512 ? 512 : 256;
}

/// Every block evicted: page table all -1, slots free, counters zero.
inline sycl::event reset(sycl::queue& q, const Map& m) {
    const Map mm = m;
    const size_t total = 128 * 256;
    return q.parallel_for(sycl::nd_range<1>(total, 256), [=](sycl::nd_item<1> it) {
        const long long i0 = (long long) it.get_global_id(0), st = (long long) total;
        for (long long i = i0; i < mm.n_blocks; i += st) mm.page_table[i] = -1;
        for (long long i = i0; i < mm.n_slots; i += st) {
            mm.slot_block[i] = -1;
            mm.slot_stamp[i] = -1;
            mm.slot_ref[i] = 0;
        }
        if (i0 < kCtlInts) mm.ctl[i0] = 0;
    });
}

/// The resolve kernel: one work-group of RT work-items.
template <int RT>
inline void resolve_launch(sycl::queue& queue, const Map mm, const int32_t* ids, const int32_t* steps, int nq, int capi,
                           int page_size) {
    queue.submit([&](sycl::handler& hd) {
        sycl::local_accessor<int, 1> sh(sycl::range<1>(3), hd);          // s_nmiss, s_lookups, s_cut
        sycl::local_accessor<int, 1> warp_sums(sycl::range<1>(32), hd);
        hd.parallel_for(sycl::nd_range<1>(RT, RT), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
            const auto grp = it.get_group();
            const int tid = (int) it.get_local_id(0);
            detail::local_atomic<int> s_nmiss(sh[0]), s_lookups(sh[1]);
            const int epoch = mm.ctl[0] + 1;
            if (tid == 0) { sh[0] = 0; sh[1] = 0; }
            sycl::group_barrier(grp);
            int lookups = 0;
            for (int q = 0; q < nq; ++q) {
                const int width = steps[q * kStepCount + kStepWidth];
                const int32_t* qi = ids + (long long) q * capi;
                for (int i = tid; i < width; i += RT) {
                    const int b = qi[i] / page_size;
                    if (i > 0 && qi[i - 1] / page_size == b) continue;   // ids are ascending: one lookup per block
                    ++lookups;
                    const int sl = mm.page_table[b];
                    if (sl >= 0) {
                        mm.slot_stamp[sl] = epoch;
                        mm.slot_ref[sl] = 1;
                    } else if (sl == -1) {
                        int expected = -1;
                        if (detail::global_atomic<int32_t>(mm.page_table[b]).compare_exchange_strong(expected, -2))
                            mm.miss_block[s_nmiss.fetch_add(1)] = b;
                    }
                }
            }
            s_lookups.fetch_add(lookups);
            sycl::group_barrier(grp);
            const int need = sh[0], n = (int) mm.n_slots;
            int hand = mm.ctl[1], got = 0;
            for (int scanned = 0; got < need && scanned < 3 * n; scanned += RT) {
                const int j = (int) (((long long) hand + tid) % n);
                const bool mine = mm.slot_stamp[j] == epoch;
                const bool cand = !mine && (mm.slot_block[j] < 0 || mm.slot_ref[j] == 0);
                int total = 0;
                const int rank = detail::block_scan<RT / kWarp>(it, cand ? 1 : 0, warp_sums, total);
                const int want = need - got;
                if (tid == 0) sh[2] = RT;
                sycl::group_barrier(grp);
                if (cand && rank == want - 1) sh[2] = tid + 1;   // the hand stops just past the last slot taken
                sycl::group_barrier(grp);
                const int cut = sh[2];
                if (cand && rank < want) {
                    mm.miss_slot[got + rank] = j;
                    mm.slot_stamp[j] = epoch;   // taken: a sweep that wraps around must not take it twice
                } else if (tid < cut && !mine) {
                    mm.slot_ref[j] = 0;
                }
                got += total < want ? total : want;
                hand = (int) (((long long) hand + cut) % n);
                sycl::group_barrier(grp);
            }
            const int placed = got < need ? got : need;
            for (int k = tid; k < need; k += RT) {
                const int b = mm.miss_block[k];
                if (k >= placed) { mm.page_table[b] = -1; continue; }   // overflow: never happens with a legal n_slots
                const int sl = mm.miss_slot[k];
                const int old = mm.slot_block[sl];
                if (old >= 0) mm.page_table[old] = -1;
                mm.slot_block[sl] = b;
                mm.slot_stamp[sl] = epoch;
                mm.slot_ref[sl] = 1;
                mm.page_table[b] = sl;
            }
            if (tid == 0) {
                mm.ctl[0] = epoch;
                mm.ctl[1] = hand;
                mm.ctl[2] = placed;
                if (placed < need) mm.ctl[3] = 1;
                auto* c = reinterpret_cast<unsigned long long*>(mm.ctl + 4);
                c[0] += (unsigned long long) placed;
                c[1] += (unsigned long long) sh[1];
                c[2] += 1ull;
            }
        });
    });
}

/// Resolve (the work-group size `rt` is 1024, 512 or 256) and then copy the missed blocks from the host copy into their
/// slots; returns the copy's event.  The caller has checked the slot count (>= rt) and the scale run (a multiple of 16 B).
inline sycl::event resolve(sycl::queue& queue, int rt, const Map& m, const Slots& slots, const Host& host, int fmt,
                           const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, const Shapes& s) {
    const Map mm = m;
    const int nq = (int) n_q, capi = (int) cap, page_size = (int) s.page_size;
    if (rt == 1024) resolve_launch<1024>(queue, mm, ids, steps, nq, capi, page_size);
    else if (rt == 512) resolve_launch<512>(queue, mm, ids, steps, nq, capi, page_size);
    else resolve_launch<256>(queue, mm, ids, steps, nq, capi, page_size);
    const detail::Runs r = detail::runs_of(slots, host, fmt, s);
    return queue.parallel_for(sycl::nd_range<1>(96 * 128, 128), [=](sycl::nd_item<1> it) {
        const int need = mm.ctl[2];
        for (int k = (int) it.get_group(0); k < need; k += 96) {
            const long long b = mm.miss_block[k], sl = mm.miss_slot[k];
            for (int a = 0; a < r.n; ++a) {
                const auto* src = reinterpret_cast<const sycl::uint4*>(r.src[a] + b * r.len[a]);
                auto* dst = reinterpret_cast<sycl::uint4*>(r.dst[a] + sl * r.len[a]);
                for (int i = (int) it.get_local_id(0); i < r.len[a] / 16; i += 128) dst[i] = src[i];
            }
        }
    });
}

/// The static ring table `block -> block % n_slots`.
inline sycl::event ring_table(sycl::queue& q, int32_t* page_table, int64_t n_blocks, int64_t n_slots) {
    const size_t total = 64 * 256;
    return q.parallel_for(sycl::nd_range<1>(total, 256), [=](sycl::nd_item<1> it) {
        for (long long i = (long long) it.get_global_id(0); i < n_blocks; i += (long long) total)
            page_table[i] = (int32_t) (i % n_slots);
    });
}

/// Copy blocks [b0, b1) of the host copy into the ring `b % n_slots`; returns the last copy's event.
inline sycl::event ring_restore(sycl::queue& queue, const Slots& slots, const Host& host, int fmt, int64_t b0, int64_t b1,
                                int64_t n_slots, const Shapes& s) {
    const detail::Runs r = detail::runs_of(slots, host, fmt, s);
    sycl::event e;
    for (int64_t b = b0; b < b1;) {
        const int64_t sl = b % n_slots, run = std::min<int64_t>(b1 - b, n_slots - sl);   // up to the ring's end
        for (int a = 0; a < r.n; ++a)
            e = queue.memcpy(r.dst[a] + sl * r.len[a], r.src[a] + b * r.len[a], (size_t) (run * r.len[a]));
        b += run;
    }
    return e;
}

/// Copy the first `n_blocks` blocks of the host copy into a fully resident (identity-layout) pool.
inline void stage_from_host(sycl::queue& queue, const Slots& stage, const Host& host, int fmt, int64_t n_blocks,
                            const Shapes& s) {
    const detail::Runs r = detail::runs_of(stage, host, fmt, s);
    for (int a = 0; a < r.n; ++a) queue.memcpy(r.dst[a], r.src[a], (size_t) (n_blocks * r.len[a]));
}

/// Synchronous read of the counters.
inline Counters counters(sycl::queue& q, const Map& m) {
    int32_t c[kCtlInts] = {};
    Counters r;
    if (m.ctl == nullptr) return r;
    q.memcpy(c, m.ctl, sizeof(c)).wait();
    const unsigned long long* u = reinterpret_cast<const unsigned long long*>(c + 4);
    r.misses = u[0];
    r.lookups = u[1];
    r.calls = u[2];
    r.overflow = c[3] != 0;
    return r;
}

}  // namespace own::kv_stream_b70
