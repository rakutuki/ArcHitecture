// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/xe_orch_kv_stream_b70.hpp - ArcHitecture Phase 18 Batch 2E: the checks and the launches of the KV streaming between the host
// pools and the ring of VRAM slots (src/kernels/xe/kv_stream.cpp used to hold them).  The engine's structs are converted to
// own::kv_stream_b70's by the shim.  Pure MIT, header only.
#pragma once

#include "kv_stream_b70.hpp"
#include "xe_scratch_calc_b70.hpp"
#include "xe_shim_helpers_b70.hpp"

#include <cstdint>
#include <string>

namespace own::xe_orch::kv_stream {

namespace kv = ::own::kv_stream_b70;

/// The bytes of one KV block (all heads, one page) in format `fmt`.
inline uint64_t block_bytes(int64_t n_head_kv, int64_t page_size, int64_t head_dim, int fmt) {
    return ::own::xe_scratch_calc::kv_block_bytes(n_head_kv, page_size, head_dim, fmt);
}

inline void reset(sycl::queue& q, void* stream, const kv::Map& m) {
    ::own::xe_shim::finish_if_sync(stream, kv::reset(q, m));
}

/// Resolves the cells `ids` of n_q queries to slots, filling the misses from the host pools.
inline void resolve(sycl::queue& queue, void* stream, const kv::Map& m, const kv::Slots& slots, const kv::Host& host, int fmt,
                    const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, const kv::Shapes& s) {
    if (n_q <= 0) return;
    if (s.n_head_kv * s.page_size * (s.head_dim / kv::kQ8Group) * 2 % 16 != 0)
        throw ::own::xe_shim::DeviceError("kv_stream: a block's scale run must be a multiple of 16 bytes");
    // one sweep step looks at RT consecutive slots (hand + thread) % n_slots; with fewer slots than RT two work-items see the same slot
    // and may both take it for two misses (upstream f3925cf).  The engine never streams with fewer than qsa_kv_resident_min() /
    // page_size = 5,120 slots, so this is a guard, not a limit.
    const int rt = kv::work_group_upto_1024(queue);
    if (m.n_slots < rt)
        throw ::own::xe_shim::DeviceError("kv_stream: " + std::to_string(m.n_slots) + " slots is fewer than the resolve block (" +
                                          std::to_string(rt) + "): the clock sweep would take a slot twice");
    ::own::xe_shim::finish_if_sync(stream, kv::resolve(queue, rt, m, slots, host, fmt, ids, steps, n_q, cap, s));
}

inline void ring_table(sycl::queue& q, void* stream, int32_t* page_table, int64_t n_blocks, int64_t n_slots) {
    ::own::xe_shim::finish_if_sync(stream, kv::ring_table(q, page_table, n_blocks, n_slots));
}

/// Copies blocks [b0, b1) from the host pools into the ring's slots.
inline void ring_restore(sycl::queue& queue, void* stream, const kv::Slots& slots, const kv::Host& host, int fmt, int64_t b0,
                         int64_t b1, int64_t n_slots, const kv::Shapes& s) {
    kv::ring_restore(queue, slots, host, fmt, b0, b1, n_slots, s);
    if (stream == nullptr) queue.wait_and_throw();
}

/// Copies n_blocks blocks from the host pools into the staging slots.
inline void stage_from_host(sycl::queue& queue, void* stream, const kv::Slots& stage, const kv::Host& host, int fmt, int64_t n_blocks,
                            const kv::Shapes& s) {
    if (n_blocks <= 0) return;
    kv::stage_from_host(queue, stage, host, fmt, n_blocks, s);
    if (stream == nullptr) queue.wait_and_throw();
}

/// Phase 20 (Track 2 round 2): the counters of the map's control block as `Out` (misses, lookups, calls, overflow); zeros without a
/// control block.  `Run`: the engine runtime type (Run::get().compute() is the queue the counters are read on).
template <class Out, class Run>
inline Out counters(const kv::Map& m) {
    if (m.ctl == nullptr) return {};
    const auto c = kv::counters(Run::get().compute(), m);
    Out r;
    r.misses = c.misses;
    r.lookups = c.lookups;
    r.calls = c.calls;
    r.overflow = c.overflow;
    return r;
}

}  // namespace own::xe_orch::kv_stream
