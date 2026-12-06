// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace archi_own::core_adapters_m19_b70 {

// ---- Shared GPU transfer mixin (deduplicates Ops in native_dense.cpp, native_head.cpp, etc.) ----
template <class GpuApi, class EventT>
struct GpuTransferMixin {
    using Event = EventT;
    static void* alloc_host(size_t n) { return GpuApi::alloc_host(n); }
    static bool alloc_host(void** p, size_t n) { return GpuApi::alloc_host(p, n); }
    static void free(void* p) { GpuApi::free(p); }
    static void free_device(void* p) { GpuApi::free(p); }
    static bool alloc_device(void** p, size_t n) { return GpuApi::alloc_device(p, n); }
    static bool copy(void* d, const void* s, size_t n) { return GpuApi::copy(d, s, n); }
    static const char* last_error() { return GpuApi::last_error(); }
    static bool mem_info(size_t* f, size_t* t) { return GpuApi::mem_info(f, t); }
    static bool device_pointer(void** d, const void* h) { return GpuApi::device_pointer(d, h); }
    static bool event_create(EventT** e) { return GpuApi::event_create(e); }
    static void event_destroy(EventT* e) { GpuApi::event_destroy(e); }
    static bool event_record(EventT* e) { return GpuApi::event_record(e, nullptr); }
    static bool event_sync(const EventT* e) { return GpuApi::event_sync(e); }
    static bool copy_async(void* d, const void* s, size_t n) { return GpuApi::copy_async(d, s, n, nullptr); }
    static bool copy_async_after(void* d, const void* s, size_t n, EventT* e) {
        return GpuApi::copy_async_after(d, s, n, nullptr, nullptr, e);
    }
    static bool stream_sync() { return GpuApi::stream_sync(nullptr); }
};

// ---- ExpertCache CacheMemOps factory (replaces 22 static op_* functions in expert_cache.cpp) ----
template <class CacheMemOpsT, class VmemSegT, class VmmRangeT, class VmmChunkT, class GpuApi, class DeviceApi>
inline CacheMemOpsT make_expert_cache_ops(std::unique_ptr<VmmRangeT>* vmm) {
    using VmmSlot = std::unique_ptr<VmmRangeT>;
    CacheMemOpsT o;
    o.mem_info = [](size_t* f, size_t* t, void*) { return GpuApi::mem_info(f, t); };
    o.alloc_device = [](size_t n, void*) { return GpuApi::alloc_device(n); };
    o.free_device = [](void* p, void*) { GpuApi::free(p); };
    o.memset_device = [](void* d, int v, size_t n, void*) { return GpuApi::memset(d, v, n); };
    o.copy_h2d = [](void* d, const void* s, size_t n, void*) { return GpuApi::copy(d, s, n); };
    o.copy_d2h = [](void* d, const void* s, size_t n, void*) { return GpuApi::copy(d, s, n); };
    o.copy_h2d_async = [](void* d, const void* s, size_t n, void* st, void*) { return GpuApi::copy_async(d, s, n, st); };
    o.stream_sync = [](void* st, void*) { return GpuApi::stream_sync(st); };
    o.device_sync = [](void*) { return GpuApi::device_sync(); };
    o.last_error = [](void*) { return GpuApi::last_error(); };
    o.max_alloc_bytes = [](void*) { return DeviceApi::max_alloc_bytes(); };
    o.vmm_available = [](void*) { return GpuApi::vmem_supported(); };
    o.vmm_granularity = [](void*) { return static_cast<uint64_t>(GpuApi::vmem_granularity()); };
    o.vmm_reserve = [](size_t n, void*) { return GpuApi::vmem_reserve(n); };
    o.vmm_release = [](void* va, size_t n, void*) { GpuApi::vmem_free(va, n); };
    o.vmm_map = [](void* va, size_t n, void*) -> void* { return GpuApi::vmem_map(va, n); };
    o.vmm_unmap = [](void* va, size_t n, void* seg, void*) {
        GpuApi::vmem_unmap(va, n, static_cast<VmemSegT*>(seg));
    };
    o.vmm_alloc_phys = [](size_t n, void*) -> void* { return GpuApi::vmem_new(n); };
    o.vmm_free_phys = [](void* c, void*) { GpuApi::vmem_delete(static_cast<VmemSegT*>(c)); };
    o.elastic_available = [](void*) { return DeviceApi::vmm_available(); };
    o.elastic_open = [](uint64_t want, uint8_t** base, void* ctx) {
        auto r = std::make_unique<VmmRangeT>();
        if (!r->reserve(want) || !r->map_range(0, r->chunks(), [] { return static_cast<VmmChunkT>(0); })) return false;
        *base = r->base();
        *static_cast<VmmSlot*>(ctx) = std::move(r);
        return true;
    };
    o.elastic_close = [](void* ctx) { static_cast<VmmSlot*>(ctx)->reset(); };
    o.elastic_active = [](void* ctx) { return static_cast<bool>(*static_cast<VmmSlot*>(ctx)); };
    o.ctx = vmm;
    return o;
}

// ---- WeightTable helpers (weights.cpp) ----
template <class WeightMemOpsT, class EventT, class GpuApi, class AdviseApi>
inline WeightMemOpsT make_weight_mem_ops() {
    WeightMemOpsT o;
    o.alloc_host = [](size_t n, void*) { return GpuApi::alloc_host(n); };
    o.free_host = [](void* p, void*) { GpuApi::free(p); };
    o.copy_h2d = [](void* d, const void* s, size_t n, void*) { return GpuApi::copy(d, s, n); };
    o.copy_h2d_async = [](void* d, const void* s, size_t n, void*) { return GpuApi::copy_async(d, s, n, nullptr); };
    o.event_create = [](void*) -> void* {
        EventT* e = nullptr;
        return GpuApi::event_create(&e) ? e : nullptr;
    };
    o.event_destroy = [](void* e, void*) { GpuApi::event_destroy(static_cast<EventT*>(e)); };
    o.event_record = [](void* e, void*) { return GpuApi::event_record(static_cast<EventT*>(e), nullptr); };
    o.event_sync = [](void* e, void*) { return GpuApi::event_sync(static_cast<EventT*>(e)); };
    o.stream_sync = [](void*) { return GpuApi::stream_sync(nullptr); };
    o.device_sync = [](void*) { return GpuApi::device_sync(); };
    o.last_error = [](void*) { return GpuApi::last_error(); };
    o.advise_willneed = [](int fd, uint64_t off, uint64_t bytes, void*) { AdviseApi::advise(fd, off, bytes); };
    return o;
}

template <class LoadOptionsT, class BorrowedViewT>
inline LoadOptionsT build_weight_load_options(const BorrowedViewT* staging, bool skip_final_device_sync) {
    LoadOptionsT lo{};
    lo.skip_final_device_sync = skip_final_device_sync;
    if (staging != nullptr) {
        lo.borrowed_slab = staging->slab;
        lo.borrowed_slab_bytes = staging->slab_bytes;
        lo.borrowed_events = staging->events;
        lo.borrowed_event_count = staging->event_count;
    }
    return lo;
}

template <class WeightRefT, class WeightKindT, class LoadReportT, class TableMapT, class EntryVecT, class LoadStatsT,
          class MakeRefFn>
inline void apply_weight_load_result(const LoadStatsT& st, const EntryVecT& entries, void* arena_base,
                                     TableMapT& table, LoadReportT& report, MakeRefFn&& make_ref) {
    if (!st.started) return;
    table.clear();
    const auto* base = static_cast<const uint8_t*>(arena_base);
    for (const auto& e : entries) table[e.name] = make_ref(e, base);
    report = LoadReportT{};
    report.tensors = st.tensors;
    report.re_rounded = st.re_rounded;
    report.bytes_saved = st.bytes_saved;
    report.arena_bytes = st.arena_bytes;
    report.read_ms = st.read_ms;
    report.upload_ms = st.upload_ms;
}

template <class TableMapT>
inline auto find_weight_ref(const TableMapT& table, const std::string& name)
    -> const typename TableMapT::mapped_type* {
    const auto it = table.find(name);
    return it == table.end() ? nullptr : &it->second;
}

// ---- NativeDense / NativeHead helpers ----
template <class ShardFileT, class GgufFileT>
inline ShardFileT build_shard_file(const GgufFileT& f) {
    const uint8_t* base = nullptr;
    if (!f.tensors().empty())
        base = f.tensor_data(f.tensors().front()) - f.data_start() - f.tensors().front().offset;
    return ShardFileT{f.path(), base, static_cast<size_t>(f.file_size())};
}

template <class Q6kFn, class Q8Fn>
inline void dispatch_native_post_op(void* dev, int ne0, int ne1, uint8_t post, uint8_t post_q6k, uint8_t post_q8,
                                    Q6kFn&& run_q6k, Q8Fn&& run_q8) {
    if (post == post_q6k) run_q6k(dev, ne0, ne1);
    else if (post == post_q8) run_q8(dev, ne0, ne1);
}

template <class FreeFn>
inline void destroy_native_dense(void* scratch, void* dense_arena, void* hc_q8_arena,
                                 const std::vector<void*>& loose, bool hc_side, void* (&hc_scratch)[4],
                                 FreeFn&& free_fn) {
    if (scratch) free_fn(scratch);
    if (dense_arena) free_fn(dense_arena);
    if (hc_q8_arena) free_fn(hc_q8_arena);
    for (void* p : loose) free_fn(p);
    if (hc_side) {
        for (void*& p : hc_scratch) {
            free_fn(p);
            p = nullptr;
        }
    }
}

template <class WeightRefT, class DequantFn>
inline const uint16_t* resolve_hc_bf16_view(const WeightRefT* w, int slot, void* stream,
                                            void* const (&hc_scratch)[4], DequantFn&& dequant_fn) {
    if (w->data != nullptr || w->hc_q8 == nullptr || slot < 0 || slot > 3 || hc_scratch[slot] == nullptr)
        return static_cast<const uint16_t*>(w->data);
    auto* dst = static_cast<uint16_t*>(hc_scratch[slot]);
    dequant_fn(static_cast<const uint8_t*>(w->hc_q8), dst, w->ne0, w->ne1, stream);
    return dst;
}

template <class FreeFn>
inline void destroy_native_head(void* scratch, void* weights, FreeFn&& free_fn) {
    if (scratch) free_fn(scratch);
    if (weights) free_fn(weights);
}

template <class FreeFn>
inline void destroy_native_embed(std::thread& copy_thread, const std::vector<void*>& copies, void* host,
                                 FreeFn&& free_fn) {
    if (copy_thread.joinable()) copy_thread.join();
    for (void* c : copies)
        if (c) free_fn(c);
    if (host) free_fn(host);
}

// ---- SessionAdapter helper ----
template <class SessionStateT, class TokenHitsT, class GeomT, class SelectFn, class QuantFn, class GroupedFn>
inline void launch_session_hit_stage(const SessionStateT& s, const TokenHitsT& th, const GeomT& g,
                                     int64_t layer, void* cs,
                                     SelectFn&& select_fn, QuantFn&& quant_fn, GroupedFn&& grouped_fn) {
    select_fn(s.moe.ids, th.d_res + layer * th.n_expert, static_cast<int>(s.k), static_cast<int>(th.n_expert),
              th.d_slot, th.d_dst, th.d_count, cs);
    quant_fn(s.block.mixed, th.x_q8, th.x_scale, g.n_embd, cs);
    grouped_fn(th.cache_base, th.d_slot, th.d_dst, th.d_count, s.k, th.blob, th.x_q8, th.scratch, th.hit_out,
               cs, th.x_scale);
}

// ---- CapturedGraph adapter helpers (graph.cpp) ----
template <class DstStatusT, class SrcStatusT>
inline DstStatusT map_event_status(SrcStatusT st, SrcStatusT done, SrcStatusT pending) noexcept {
    if (st == done) return DstStatusT::Done;
    if (st == pending) return DstStatusT::Pending;
    return DstStatusT::Failed;
}

template <class GraphT, class EventT, class GrEventStatusT, class GpuStatusT, class GpuApi>
struct CapturedGraphOpsT {
    static const char* last_error() { return GpuApi::last_error(); }
    static bool begin_capture(void* stream) { return GpuApi::begin_capture(stream); }
    static bool end_capture(void* stream, GraphT** out) { return GpuApi::end_capture(stream, out); }
    static void abandon_capture(void* stream) { GpuApi::abandon_capture(stream); }
    static size_t graph_nodes(const GraphT* g) { return GpuApi::graph_nodes(g); }
    static void graph_destroy(GraphT* g) { GpuApi::graph_destroy(g); }
    static bool graph_launch(const GraphT* g, void* stream) { return GpuApi::graph_launch(g, stream); }
    static bool event_create(EventT** e) { return GpuApi::event_create(e); }
    static void event_destroy(EventT* e) { GpuApi::event_destroy(e); }
    static bool event_record(EventT* e, void* stream) { return GpuApi::event_record(e, stream); }
    static GrEventStatusT event_status(const EventT* e) {
        return map_event_status<GrEventStatusT>(GpuApi::event_status(e), GpuStatusT::Done, GpuStatusT::Pending);
    }
};

} // namespace archi_own::core_adapters_m19_b70
