// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)

#pragma once

// M7-9 B1b: the adapter half of src/core/expert_source.cpp as header-only, engine-free code - the tail-skip rank, the
// verify window's GPU plan, the split refinement, the CPU calibration, and the resident arena's pointer arithmetic.
// Every function is a move of the former body in that file; nothing here changes what is computed, in which order, or
// what is logged.  The engine's types (`D`: ExpertDispatch, `Env`: the kernels' constants and callbacks, `L`: the
// expert layout, `A`: the PinnedArena) are template arguments - nothing here includes the engine.
//
//   `Env` (static members): max_tok(), max_window_entries(), tail_skip_rank(), pcie_split_m(times, overlap, f, h),
//        trace(d, what, a)                                     (plan_multi_window)
//        is_native_pack(), layer_n_embd(l), native_act_bytes(), native_quant_act(l, x, out),
//        run_split_multi_native(d, l, jobs, k)                 (measure_cpu_expert_ms)

#include "expert_source_b70.hpp"
#include "runtime/env_b70.hpp"
#include "../runtime/expert_dispatch_planner_b70.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <type_traits>
#include <vector>

#if !defined(_WIN32)
#include <sys/mman.h>
#endif

namespace archi_own::expert_source_adapter_b70 {

namespace es = archi_own::expert_source_b70;
namespace edp = archi_own::expert_dispatch_b70;

// ---------------------------------------------------------------------------------------------------------------
// ARCHI_ROUTE_TAIL_SKIP
// ---------------------------------------------------------------------------------------------------------------

/// The rank from which a missed expert that every token of the window routes that low is skipped (upstream b4e3407b).
/// An explicit environment value is read once; the serve start-up (generate.cpp) sets the default where it applies.
inline std::atomic<int>& tail_skip_state() {
    static std::atomic<int> g{-1};   // -1: not resolved yet
    return g;
}
inline int tail_skip_rank() {
    auto& g = tail_skip_state();
    int r = g.load(std::memory_order_relaxed);
    if (r < 0) {
        r = edp::resolve_tail_skip_rank(archi::env::get("ARCHI_ROUTE_TAIL_SKIP"));
        g.store(r, std::memory_order_relaxed);
    }
    return r;
}
inline void set_tail_skip_rank(int r) {
    tail_skip_state().store(edp::sanitize_tail_skip_rank(r), std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------------------------------------------
// the split refinement and the CPU calibration
// ---------------------------------------------------------------------------------------------------------------

template <class D>
inline void refine_split(D& d, bool both, int experts, double ms) {
    es::SplitRefineState rs{d.split_refine.ms, d.split_refine.ms_model, d.split_refine.calls,
                            d.split_refine.experts, d.split_refine.updates};
    auto& t = *d.pcie_split;
    es::PcieSplitTimes et{t.c0, t.c, t.p0, t.p, t.q0, t.q, t.cb0, t.cb, t.pb0, t.pb, t.layer};
    es::refine_split(rs, et, both, experts, ms);
    d.split_refine = std::remove_reference_t<decltype(d.split_refine)>{rs.ms, rs.ms_model, rs.calls, rs.experts, rs.updates};
    t.c0 = et.c0;
    t.c = et.c;
    t.cb0 = et.cb0;
    t.cb = et.cb;
}

template <class T>
inline int pcie_split_m(const T& t, bool overlap, int f, int h) {
    const es::PcieSplitTimes et{t.c0, t.c, t.p0, t.p, t.q0, t.q, t.cb0, t.cb, t.pb0, t.pb, t.layer};
    return es::pcie_split_m(et, overlap, f, h);
}

template <class D, class Env>
inline bool measure_cpu_expert_ms(D& d, int64_t n_layers, double& c0, double& c, int64_t& layer, std::string& why) {
    edp::CpuCalOps ops;
    ops.ctx = &d;
    ops.is_native_pack = [](void*) { return Env::is_native_pack(); };
    ops.has_pool_and_source = [](void* cptr) {
        auto* dd = static_cast<D*>(cptr);
        return dd->pool != nullptr && dd->src != nullptr && dd->host_res != nullptr && dd->n_expert > 0;
    };
    ops.pinned = [](int64_t l, int64_t e, void* cptr) { return static_cast<D*>(cptr)->src->pinned(l, e); };
    ops.blob = [](int64_t l, int64_t e, void* cptr) { return static_cast<D*>(cptr)->src->blob(l, e); };
    ops.layer_n_embd = [](int64_t l, void*) { return Env::layer_n_embd(l); };
    ops.native_act_bytes = [](int64_t, void*) -> size_t { return Env::native_act_bytes(); };
    ops.native_quant_act = [](int64_t l, const float* x, uint8_t* act_out, void*) { Env::native_quant_act(l, x, act_out); };
    ops.run_split_multi_native = [](int64_t l, const edp::CpuCalJob* jobs, int k, void* cptr) {
        Env::run_split_multi_native(*static_cast<D*>(cptr), l, jobs, k);
    };
    edp::CpuCalStats st;
    if (!edp::run_cpu_expert_calibration(n_layers, d.n_expert, d.host_res, layer, ops, st)) {
        why = st.why;
        return false;
    }
    c0 = st.c0;
    c = st.c;
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// the verify window's GPU plan
// ---------------------------------------------------------------------------------------------------------------

/// The verify window's GPU plan: which entries the GPU computes (VRAM groups, then the PCIe share of the missed experts,
/// published before the CPU starts), which a helper GPU, which are skipped; the planning is own/
/// (edp::build_dispatch_multi_plan), the callbacks are `D`'s and `Env`'s.  Fills `kind` (n_tok * k entries), returns the
/// measured split's PCIe count for this layer (-1: no split).
template <class D, class Env>
inline int plan_multi_window(D& d, const int32_t* ids, int64_t n_tok, int64_t k, uint64_t layer_blob_bytes,
                             int32_t* kind) {
    // ARCHI_FREE_MISSES=1 (measuring only, the output is wrong; after nextsycl's NS_FREE_MISSES): a missed expert
    // is computed on the GPU from the slot of a resident expert of the layer instead of fetched or computed on the
    // CPU, so a run times the decode as if every expert were in VRAM - the bound the CPU / PCIe split works toward
    static const bool free_misses = [] {
        const char* v = archi::env::get("ARCHI_FREE_MISSES");
        return v != nullptr && std::strtol(v, nullptr, 10) != 0;
    }();
    // ARCHI_PCIE_MIN1 (opt-in, upstream ab6bce05): the share pcie_num/256 rounds to 0 at 1-2 misses a layer, so the
    // PCIe lane idles on the typical decode step; with two misses or more one goes over PCIe (the last in routing
    // order; only where its blob is pinned).  Not with the measured split.
    static const bool pcie_min1 = [] {
        const char* v = archi::env::get("ARCHI_PCIE_MIN1");
        return v != nullptr && std::strtol(v, nullptr, 10) != 0;
    }();
    edp::GpuPlanSink sink;
    if (d.plan != nullptr) {
        const auto& s = *d.plan;
        sink.cap = s.cap;
        sink.staging_cap = (int) s.staging_cap;
        sink.pcie_mode = s.pcie_mode;
        sink.staging = s.staging;
        sink.ptr = s.ptr;
        sink.start = s.start;
        sink.dst = s.dst;
        sink.tok = s.tok;
        sink.ptr2 = s.ptr2;
        sink.start2 = s.start2;
        sink.counts = s.counts;
        sink.ctx = s.ctx;
        sink.publish = s.publish;
        sink.fetch = s.fetch;
    }
    edp::DispatchMultiInput in;
    in.layer = d.layers;
    in.n_expert = d.n_expert;
    in.n_tok = n_tok;
    in.k = k;
    in.ids = ids;
    in.host_res = d.host_res;
    in.max_tok = Env::max_tok();
    in.max_window_entries = Env::max_window_entries();
    in.remote_count = d.remote_count;
    in.tail_skip_rank = Env::tail_skip_rank();
    in.free_misses = free_misses;
    in.pcie_num = d.pcie_num;
    in.pcie_overlap = d.pcie_overlap;
    in.has_pcie_split = d.pcie_split != nullptr;
    in.pcie_min1 = pcie_min1;
    in.cache_base = (uint64_t) (uintptr_t) d.cache_base;
    in.cache_slot_off = d.cache_slot_off;
    in.cache_blob = (uint64_t) d.cache_blob;
    in.layer_blob_bytes = layer_blob_bytes;
    in.plan = d.plan != nullptr ? &sink : nullptr;
    edp::DispatchMultiOps ops;
    ops.ctx = &d;
    // a helper GPU (RemoteExperts) holding the expert computes it in its own VRAM once begin() claims the row: like
    // the peer tier's, such an expert is no miss of this plan and never part of the PCIe share, which would read it
    // over the primary's link instead (2x RX 6900 XT, IQ3_S, --remote-expert-opt with the probed share 0.39: ~4
    // helper experts per layer-window moved to PCIe, 59 ms per window against 34 ms)
    ops.helper_holds = [](int64_t layer, int32_t e, void* c) {
        auto& dd = *static_cast<D*>(c);
        for (int r = 0; r < dd.remote_count; ++r)
            if (dd.remote[r]->holds(layer, e)) return true;
        return false;
    };
    // the layer's RAM can be read over PCIe (its first expert may be in VRAM, outside a RAM copy of the others)
    ops.pcie_layer = [](int64_t layer, void* c) { return static_cast<D*>(c)->src->pcie_layer(layer); };
    // from the times measured at start (pcie_split_m); else the share pcie_num/256
    ops.pcie_split_m = [](bool overlap, int f, int h, void* c) {
        return Env::pcie_split_m(*static_cast<D*>(c)->pcie_split, overlap, f, h);
    };
    // pinned() first: blob() is a file read with the GGUF in place (upstream cacffa9)
    ops.pinned = [](int64_t layer, int32_t e, void* c) { return static_cast<D*>(c)->src->pinned(layer, e); };
    ops.blob = [](int64_t layer, int32_t e, void* c) { return static_cast<D*>(c)->src->blob(layer, e); };
    ops.device_alias = [](int64_t layer, int32_t e, void* c) -> const void* {
        return static_cast<D*>(c)->src->device_alias(layer, e);
    };
    ops.trace = [](const char* what, long long a, void* c) { Env::trace(*static_cast<D*>(c), what, a); };
    static thread_local edp::DispatchMultiPlan plan;   // its vectors keep their capacity from window to window
    edp::build_dispatch_multi_plan(in, ops, plan);
    std::copy_n(plan.kind.begin(), (size_t) (n_tok * k), kind);
    d.tail_experts += plan.tail_experts_delta;   // ARCHI_ROUTE_TAIL_SKIP: experts neither copied nor computed
    d.pcie_experts += plan.pcie_experts_delta;
    return plan.split_m;
}

// ---------------------------------------------------------------------------------------------------------------
// the resident arena's pointer arithmetic (ArenaExpertSource)
// ---------------------------------------------------------------------------------------------------------------

/// References to ArenaExpertSource's private state (all bound by the owner; nothing is copied).
struct ArenaRefs {
    void*& map;
    uint64_t& map_bytes;
    void*& own_pager;
    void*& arena;
    const uint8_t*& base;
    int64_t& blobs;
    int64_t& n_expert;
    int64_t& reads;
    uint64_t& pinned_bytes;
    std::vector<const uint8_t*>& dev_slice;
    uint64_t& slice_bytes;
};

template <class R, class L, class O>
inline const uint8_t* arena_blob_ptr(const R& r, const L& lay, const O& o, int64_t layer, int64_t expert) {
    const uint64_t off = lay.blob_offset(layer, expert);
    return r.arena != nullptr ? o.arena_at(r.arena, off) : r.base + off;   // else ARCHI_ARENA_MMAP's map
}

template <class R, class L>
inline void arena_prefetch(const R& r, const L& lay, int64_t layer, int64_t expert) {
    if (r.own_pager != nullptr) {
        static_cast<const es::ArenaPagerBridge*>(r.own_pager)->prefetch_expert(layer, expert);
        return;
    }
#if !defined(_WIN32)
    if (r.map == nullptr || layer < 0 || expert < 0 || expert >= r.n_expert) return;
    const uint64_t off = lay.blob_offset(layer, expert) & ~(uint64_t) 4095;
    const uint64_t end = lay.blob_offset(layer, expert) + lay.blob_bytes(layer);
    madvise((uint8_t*) r.map + off, (size_t) (end - off), MADV_WILLNEED);
#else
    (void) lay; (void) layer; (void) expert;
#endif
}

/// Only the pages wholly inside the blob: a page shared with a neighbour the CPU may still read stays.  MADV_DONTNEED
/// unmaps them from this process; they stay in the page cache as clean, unmapped pages - the first the kernel takes
/// back under pressure, and a minor fault away when the CPU needs the expert again (an adaptive swap evicts it).
/// Dropping them from the cache too (POSIX_FADV_DONTNEED) made every eviction a re-read from the disk: ~200 major
/// faults a second in decode, +8 ms a window.  The memory the arena used to hold was never the cache itself but
/// ROCclr's pin-in-place locks on it (see main) - locked pages are the ones the kernel cannot take back.
template <class R, class L>
inline uint64_t arena_release(const R& r, const L& lay, int64_t layer, int64_t expert) {
#if !defined(_WIN32)
    if (r.map == nullptr || layer < 0 || expert < 0 || expert >= r.n_expert) return 0;
    const uint64_t off = (lay.blob_offset(layer, expert) + 4095) & ~(uint64_t) 4095;
    const uint64_t end = (lay.blob_offset(layer, expert) + lay.blob_bytes(layer)) & ~(uint64_t) 4095;
    if (end <= off) return 0;
    if (madvise((uint8_t*) r.map + off, (size_t) (end - off), MADV_DONTNEED) != 0) return 0;
    return end - off;
#else
    (void) r; (void) lay; (void) layer; (void) expert;
    return 0;
#endif
}

template <class R, class L>
inline bool arena_pinned(const R& r, const L& lay, int64_t layer, int64_t expert) {
    if (r.base == nullptr || layer < 0 || expert < 0 || expert >= r.n_expert) return false;
    return lay.blob_offset(layer, expert) + lay.blob_bytes(layer) <= r.pinned_bytes;
}

template <class R, class L>
inline const uint8_t* arena_device_alias(const R& r, const L& lay, int64_t layer, int64_t expert) {
    if (r.dev_slice.empty() || !arena_pinned(r, lay, layer, expert)) return nullptr;
    if (r.slice_bytes == 0) return r.dev_slice[0] + lay.blob_offset(layer, expert);
    // one registration slice per layer
    if ((size_t) layer >= r.dev_slice.size()) return nullptr;
    return r.dev_slice[(size_t) layer] + (uint64_t) expert * lay.blob_bytes(layer);
}

/// `blob` (counts the read) and `blob_at` (does not: safe from another thread) share the range checks.
template <class R, class L, class O>
inline const uint8_t* arena_blob(R& r, const L& lay, const O& o, int64_t layer, int64_t expert, bool count) {
    if (r.base == nullptr) return nullptr;
    if (layer < 0 || expert < 0 || expert >= r.n_expert) return nullptr;
    const int64_t idx = layer * r.n_expert + expert;
    if (idx < 0 || idx >= r.blobs) return nullptr;
    if (count) ++r.reads;
    // Pointer arithmetic into resident memory.  No fault, no copy, no mapping - which is the entire point of
    // this class over `FileExpertSource`.
    return arena_blob_ptr(r, lay, o, layer, expert);
}

/// `ArenaExpertSource::close`, less the owner's `inputs_`: the mapping, the own pager, the arena, the counters.
/// `o.delete_arena(void*)` frees the engine's PinnedArena.
template <class R, class O>
inline void arena_close(R& r, const O& o) {
#if !defined(_WIN32)
    if (r.map != nullptr) munmap(r.map, (size_t) r.map_bytes);
#endif
    if (r.own_pager != nullptr) {
        delete static_cast<es::ArenaPagerBridge*>(r.own_pager);
        r.own_pager = nullptr;
    }
    r.map = nullptr;
    r.map_bytes = 0;
    if (r.arena != nullptr) {
        o.delete_arena(r.arena);
        r.arena = nullptr;
    }
    r.base = nullptr;
    r.blobs = 0;
    r.n_expert = 0;
}

}  // namespace archi_own::expert_source_adapter_b70
