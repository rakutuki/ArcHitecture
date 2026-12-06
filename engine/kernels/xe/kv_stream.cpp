// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/kv_stream.hpp"
#include "archi/kernels/kv_q4.hpp"
#include "archi/kernels/kv_q8.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_kv_stream_b70.hpp"
#include "kernels/xe_shim_tail_m20_b70.hpp"
namespace archi::kernels {
namespace {
namespace orch = ::own::xe_orch::kv_stream;
namespace own_kv = ::own::kv_stream_b70;
using RT = ::own::xe_orch::tail::Rt<core::Runtime>;
own_kv::Map to_map(const KvStreamMap& m) {
    return {m.page_table, m.slot_block, m.slot_stamp, m.slot_ref, m.ctl, m.miss_block, m.miss_slot, m.n_blocks, m.n_slots};
}
own_kv::Host to_host(const KvHostPools& h) { return {h.k_pool, h.v_pool, h.k_q, h.v_q, h.k_scale, h.v_scale, h.k_q4, h.v_q4}; }
own_kv::Slots to_slots(const QsaAttnPools& p) { return {p.k_pool, p.v_pool, p.k_q, p.v_q, p.k_scale, p.v_scale, p.k_q4, p.v_q4}; }
own_kv::Shapes to_shapes(const QsaShapes& s) { return {s.n_head_kv, s.page_size, s.head_dim}; }
static_assert(own_kv::kCtlInts == kKvCtlInts && own_kv::kStepCount == kStepCount && own_kv::kStepWidth == kStepWidth &&
              own_kv::kQ8Group == KV_Q8_GROUP && (int) own_kv::kF16 == (int) kKvF16 &&
              (int) own_kv::kInt8 == (int) kKvInt8 && (int) own_kv::kQ4 == (int) kKvQ4 &&
              (int) own_kv::kHybrid == (int) kKvHybrid, "own/kernels/kv_stream_b70.hpp constants drifted");
static_assert(::own::xe_scratch_calc::kKvQ8Group == KV_Q8_GROUP && (int) kKvF16 == 0 && (int) kKvInt8 == 1 &&
              (int) kKvQ4 == 2 && (int) kKvHybrid == 3, "own/kernels/xe_scratch_calc_b70.hpp kv constants");
}
uint64_t kv_block_bytes(const QsaShapes& s, int fmt) { return orch::block_bytes(s.n_head_kv, s.page_size, s.head_dim, fmt); }
void kv_stream_reset(const KvStreamMap& m, void* stream) { orch::reset(RT::q(stream), stream, to_map(m)); }
void kv_stream_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt, const int32_t* ids, const int32_t* steps,
                       int64_t n_q, int64_t cap, const QsaShapes& s, void* stream) {
    orch::resolve(RT::q(stream), stream, to_map(m), to_slots(slots), to_host(host), fmt, ids, steps, n_q, cap, to_shapes(s));
}
void kv_ring_table(int32_t* page_table, int64_t n_blocks, int64_t n_slots, void* stream) { orch::ring_table(RT::q(stream), stream, page_table, n_blocks, n_slots); }
void kv_ring_restore(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1, int64_t n_slots, const QsaShapes& s, void* stream) {
    orch::ring_restore(RT::q(stream), stream, to_slots(slots), to_host(host), fmt, b0, b1, n_slots, to_shapes(s));
}
void kv_stage_from_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t n_blocks, const QsaShapes& s, void* stream) {
    orch::stage_from_host(RT::q(stream), stream, to_slots(stage), to_host(host), fmt, n_blocks, to_shapes(s));
}
KvStreamCounters kv_stream_counters(const KvStreamMap& m) { return orch::counters<KvStreamCounters, core::Runtime>(to_map(m)); }
}
