// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
// own/runtime/conv_misc_m20_b70.hpp - ArcHitecture Phase 20 (Track 1 Batch 1C): the residual control flow and the
// type-conversion bridges of the conversation / core / spec / ngram / platform ABI adapters in src/, as pure templates
// over the callers' own types (zero strata/, zero SYCL, no other own/ include - usable from any TU via a relative path).
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>

namespace archi_own::conv_misc_m20_b70 {

// ---- conversation_*: guarded call chains ----------------------------------------------------------------------------
/// `ok` -> run `f` and report true; otherwise report false without running it (the "make X; if (!ok) return false; use X" shape).
template <class F>
inline bool then(bool ok, F&& f) {
    if (!ok) return false;
    f();
    return true;
}
/// Re-sync the pooled mirrors only when the session carries QSA states (pointer-like `qsa_states`).
template <class Q, class F>
inline void sync_if_states(const Q& qsa_states, F&& sync) {
    if (qsa_states) sync();
}
/// conversation_session_read_limits: read the descriptor, and on success hand it to `apply(limits, std::move(desc))`.
template <class Desc, class Limits, class Read, class Apply>
inline bool read_limits_into(Limits& limits, Read&& read, Apply&& apply) {
    Desc d;
    return then(read(d), [&] { apply(limits, std::move(d)); });
}
/// conversation_kv_source: build the descriptor, and on success store `make(desc)` into `source`.
template <class Desc, class Source, class Build, class Make>
inline bool kv_source_into(Source& source, Build&& build, Make&& make) {
    Desc d;
    return then(build(d), [&] { source = make(d); });
}
template <class C>
inline uint64_t deepest_bytes(const C* deepest) {
    return deepest ? static_cast<uint64_t>(deepest->bytes()) : 0;
}

// ---- conversation_memory ----------------------------------------------------------------------------------------------
template <class Out, class Source, class In>
inline Out reading_to(const In& r) {
    Out o;
    o.available = r.available;
    o.source = static_cast<Source>(static_cast<int>(r.source));
    o.limit = r.limit;
    o.current = r.current;
    o.credit = r.credit;
    o.mem_available = r.mem_available;
    return o;
}
template <class Out, class In, class Conv>
inline std::optional<Out> map_optional(const std::optional<In>& r, Conv&& conv) {
    if (!r) return {};
    return conv(*r);
}
template <class Opt>
inline std::optional<uint64_t> available_of(const Opt& r) {
    if (!r) return {};
    return r->available;
}

// ---- core: layout / graph / vmm ---------------------------------------------------------------------------------------
template <class Own, class G>
inline Own own_geometry(const G& g) {
    Own o;
    o.n_embd = g.n_embd; o.n_layers = g.n_layers; o.qsa_interval = g.qsa_interval;
    o.ssm_state_size = g.ssm_state_size; o.ssm_k_heads = g.ssm_k_heads; o.ssm_v_heads = g.ssm_v_heads;
    o.ssm_d_conv = g.ssm_d_conv; o.ssm_conv_channels = g.ssm_conv_channels; o.ssm_value_dim = g.ssm_value_dim;
    o.n_head = g.n_head; o.n_head_kv = g.n_head_kv; o.head_dim = g.head_dim;
    o.idx_q_heads = g.idx_q_heads; o.idx_key_dim = g.idx_key_dim; o.hc = g.hc; o.hc_lr = g.hc_lr;
    o.n_expert = g.n_expert; o.n_ff = g.n_ff;
    return o;
}
/// Move-assignment shell: run `f` (the field move) unless `self` is `o`.
template <class T, class F>
inline T& assign_unless_self(T& self, const T& o, F&& f) {
    if (&self != &o) f();
    return self;
}
/// The VMM ops over a forwarding Api (static vmem_* functions), with the chunk handle <-> segment pointer cast.
template <class Api, class Chunk, class Seg>
struct VmmOpsT {
    static Seg* seg(Chunk h) { return reinterpret_cast<Seg*>((uintptr_t) h); }
    static bool vmem_supported() { return Api::vmem_supported(); }
    static size_t vmem_granularity() { return Api::vmem_granularity(); }
    static void* vmem_reserve(size_t bytes) { return Api::vmem_reserve(bytes); }
    static void vmem_free(void* va, size_t bytes) { Api::vmem_free(va, bytes); }
    static Chunk vmem_new(size_t bytes) { return (Chunk) (uintptr_t) Api::vmem_new(bytes); }
    static bool vmem_attach(Chunk h, void* va, size_t bytes) { return Api::vmem_attach(seg(h), va, bytes); }
    static bool vmem_detach(void* va, size_t bytes) { return Api::vmem_detach(va, bytes); }
    static void vmem_delete(Chunk h) { Api::vmem_delete(seg(h)); }
};

// ---- spec / platform --------------------------------------------------------------------------------------------------
template <class Core, class M>
inline Core cost_core(const M& m) {
    Core c;
    c.dense_ms = m.dense_ms; c.dense_ratio = m.dense_ratio; c.cpu_all_miss_ms = m.cpu_all_miss_ms;
    c.hit_rate = m.hit_rate; c.distinct_ratio = m.distinct_ratio; c.extra_use_cost = m.extra_use_cost;
    c.sync_ms = m.sync_ms; c.mtp_draft_ms = m.mtp_draft_ms; c.lookup_draft_ms = m.lookup_draft_ms;
    return c;
}
/// Three-way enum bridge: `s == a` -> `ta`, `s == b` -> `tb`, anything else -> `none`.
template <class From, class To>
inline To map_source(From s, From a, To ta, From b, To tb, To none) {
    return s == a ? ta : s == b ? tb : none;
}
template <class Out, class In>
inline Out lock_result(const In& r) {
    Out o;
    o.ok = r.ok;
    o.locked_bytes = r.locked_bytes;
    o.note = r.note;
    return o;
}

}  // namespace archi_own::conv_misc_m20_b70
