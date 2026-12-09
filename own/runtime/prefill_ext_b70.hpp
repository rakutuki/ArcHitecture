// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
#pragma once

#include <atomic>
#include "runtime/env_b70.hpp"
#include <chrono>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <future>
#include <initializer_list>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace archi_own::prefill_ext_b70 {

using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

template <class T, class BaseVec, class StreamT, class Ops>
class HostVecAdapter : public BaseVec {
public:
    HostVecAdapter() : BaseVec(Ops::host_ops()) {}
    void from_device(const T* src, StreamT s) {
        if (this->pinned()) Ops::copy_i32_from_mapped(this->data(), src, (int64_t) this->size(), s);
        else Ops::copy_async(this->data(), src, this->size() * sizeof(T), s);
    }
    void to_device(T* dst, StreamT s) {
        if (this->pinned()) Ops::copy_i32_from_mapped(dst, this->data(), (int64_t) this->size(), s);
        else Ops::copy_async(dst, this->data(), this->size() * sizeof(T), s);
    }
private:
    static_assert(sizeof(T) == 4, "copied as int32");
};

template <class EventT, size_t N, class EvOps>
struct EventSlotPool {
    using Pool = EventSlotPool;
    EventT* dma[N] = {};
    ~EventSlotPool() {
        for (EventT*& e : dma)
            if (e) EvOps::event_destroy(e);
    }
    static bool cb_create(void* c, uint32_t s) { return EvOps::event_create(&static_cast<EventSlotPool*>(c)->dma[s]); }
    static void cb_destroy(void* c, uint32_t s) {
        EventT*& e = static_cast<EventSlotPool*>(c)->dma[s];
        if (e) EvOps::event_destroy(e);
        e = nullptr;
    }
    static bool cb_sync(void* c, uint32_t s) { return EvOps::event_sync(static_cast<EventSlotPool*>(c)->dma[s]); }
    static bool cb_record(void* c, uint32_t s, void* st) { return EvOps::event_record(static_cast<EventSlotPool*>(c)->dma[s], st); }
};

template <class EventT, class EvOps>
struct StagerHostBase : EventSlotPool<EventT, 256, EvOps> {
    int device = 0;
    bool nt = true;
};

inline bool aux_stager_keep_affinity() {
    static const bool keep = [] {
        const char* v = archi::env::get("ARCHI_AUX_STAGER");
        return v != nullptr && std::strtol(v, nullptr, 10) == 0;
    }();
    return keep;
}

template <class StagerOpsT, class JobT, class HostT, class Ops, class HostAllocOpsT>
inline StagerOpsT make_stager_ops(HostT* h, HostAllocOpsT host_ops, bool sleep_wait) {
    StagerOpsT o;
    o.host = host_ops;
    o.ev.ctx = static_cast<typename HostT::Pool*>(h);
    o.ev.event_create = &HostT::Pool::cb_create;
    o.ev.event_destroy = &HostT::Pool::cb_destroy;
    o.ev.event_sync = &HostT::Pool::cb_sync;
    o.ev.event_record = &HostT::Pool::cb_record;
    o.copy_job = [](void* c, const JobT& jb, uint8_t* dst) -> bool {
        if (jb.from != nullptr) return Ops::copy_from_source(jb.from, jb.l, jb.e, dst);
        Ops::copy_to_pinned(dst, jb.src, jb.bytes, static_cast<HostT*>(c)->nt);
        return true;
    };
    o.copy_ctx = h;
    o.thread_run = [](void* c, void (*body)(void*), void* arg) {
        if (aux_stager_keep_affinity()) Ops::note_owned_thread();
        else Ops::pin_current_thread();
        const typename Ops::OnDevice on_device(static_cast<HostT*>(c)->device);
        body(arg);
    };
    o.thread_ctx = h;
    o.sleep_wait = sleep_wait;
    return o;
}

template <class DstJob, class SrcJob>
inline std::vector<DstJob> to_stager_jobs(std::vector<SrcJob>&& js) {
    std::vector<DstJob> r;
    r.reserve(js.size());
    for (const SrcJob& j : js) r.push_back({j.src, j.bytes, j.from, j.l, j.e});
    return r;
}

template <class SeqOpsT, class CtxT>
inline SeqOpsT make_seq_ops(CtxT* s) {
    SeqOpsT o;
    o.ctx = s;
    o.resident = [](void* c, int64_t l, int32_t e) -> bool {
        const auto* q = static_cast<const CtxT*>(c);
        return q->host_res && q->has_cache && q->host_res[(size_t) l * q->n_expert + e] >= 0;
    };
    o.transient = [](void* c, int64_t l, int32_t e) -> bool { return static_cast<CtxT*>(c)->src->transient(l, e); };
    o.blob = [](void* c, int64_t l, int32_t e) -> const uint8_t* { return static_cast<CtxT*>(c)->src->blob(l, e); };
    o.pinned = [](void* c, int64_t l, int32_t e) -> bool { return static_cast<CtxT*>(c)->src->pinned(l, e); };
    o.blob_bytes = [](void* c, int64_t l) -> uint64_t { return (uint64_t) static_cast<CtxT*>(c)->lay->blob_bytes(l); };
    o.source = s->src;
    return o;
}

template <class CopyEventOpsT, class PoolT, class Ops>
inline CopyEventOpsT make_upload_ops(PoolT* u) {
    CopyEventOpsT o;
    o.ctx = u;
    o.event_create = &PoolT::cb_create;
    o.event_destroy = &PoolT::cb_destroy;
    o.event_sync = &PoolT::cb_sync;
    o.event_record = &PoolT::cb_record;
    o.copy_h2d_async = [](void*, void* dst, const void* src, size_t bytes, void* st) -> bool {
        return Ops::copy_async(dst, src, bytes, st);
    };
    o.stream_sync = [](void*, void* st) -> bool { return Ops::stream_sync(st); };
    return o;
}

template <class HostOpsT, class UpOpsT, class... Uploads>
inline void bind_pinned_uploads(const HostOpsT& h, const UpOpsT& u, Uploads&... ups) {
    uint32_t idx = 0;
    ((ups.bind(h, u, idx++)), ...);
}

template <class AttnPoolsT, class HostPoolsT>
inline AttnPoolsT fill_attn_pools(const HostPoolsT& h, const int32_t* table) {
    AttnPoolsT p;
    p.k_pool = h.k_pool; p.v_pool = h.v_pool; p.k_q = h.k_q; p.v_q = h.v_q; p.k_scale = h.k_scale; p.v_scale = h.v_scale;
    p.k_q4 = h.k_q4; p.v_q4 = h.v_q4;
    p.page_table = table;
    return p;
}

template <class RemoteT, class StreamT, class CtxT, class Ops>
struct HelperShareBase {
    RemoteT* h = nullptr;
    int prim = -1, dev = -1;
    int64_t max_rows = 0;
    int64_t cap = 0;
    int32_t* tok_dev = nullptr;
    float* xg = nullptr;
    float* x_ex = nullptr;
    float* d_ex = nullptr;
    StreamT s = nullptr;
    std::unique_ptr<CtxT> ctx;
    float *x = nullptr, *gu = nullptr, *hh = nullptr, *d = nullptr;
    void *xq = nullptr, *xq2 = nullptr, *hq = nullptr;
    int32_t* meta = nullptr;
    const uint8_t** wtab = nullptr;
    int32_t* h_meta = nullptr;
    const uint8_t** h_wtab = nullptr;
    std::vector<int32_t> toks, tok_of;
    bool live = false;
    int64_t rows = 0;

    void release_helper() noexcept {
        try {
            if (dev >= 0) {
                const typename Ops::OnDevice on(dev);
                if (s != nullptr) Ops::stream_sync(s);
                ctx.reset();
                for (const void* p : {(const void*) x, (const void*) gu, (const void*) hh, (const void*) d,
                                      (const void*) xq, (const void*) xq2, (const void*) hq, (const void*) meta,
                                      (const void*) wtab, (const void*) h_meta, (const void*) h_wtab})
                    Ops::free(p);
                if (s != nullptr) Ops::stream_destroy(s);
            }
            if (prim >= 0) {
                const typename Ops::OnDevice on(prim);
                Ops::device_sync();
                Ops::free(tok_dev);
                Ops::free(xg);
            }
            for (float* p : {x_ex, d_ex}) {
                if (p == nullptr) continue;
                if (prim >= 0) Ops::host_unregister_on(prim, p);
                if (dev >= 0) Ops::host_unregister_on(dev, p);
                Ops::free_aligned(p);
            }
        } catch (const std::exception& e) {
            Ops::log_release_err(e.what());
        }
    }

    ~HelperShareBase() { release_helper(); }
};

template <class Plan>
inline std::string format_experts_path(const Plan& p, const char* mmq_path_str) {
    if (!p.any) return "FP16";
    std::string s = std::string("int8 (") + mmq_path_str + ")";
    if (p.int8_below != INT64_MAX) s += " below " + std::to_string(p.int8_below) + " rows an expert, FP16 above";
    bool lacks = false;
    for (const char c : p.layer) lacks = lacks || !c;
    if (lacks) s += ", FP16 in the layers of types it lacks";
    return s;
}

inline bool handoff_pipe_worker_enabled(int pieces) {
    static const bool v = [] {
        const char* e = archi::env::get("ARCHI_HANDOFF_PIPE_WORKER");
        return !e || std::strtol(e, nullptr, 10) != 0;
    }();
    return pieces > 0 && v;
}

template <class EventPtr, class SyncFn, class ErrFn>
inline bool sync_handoff_pieces(EventPtr const* landed, int pieces, SyncFn&& sync_fn, ErrFn&& last_err_fn,
                                std::string& err) {
    for (int i = 0; i < pieces; ++i)
        if (!sync_fn(landed[i])) {
            err = std::string("prefill: the layer split's hand-off: ") + last_err_fn();
            return false;
        }
    return true;
}

inline void in_process_drain(std::future<bool>& run_fut) {
    if (run_fut.valid()) run_fut.wait();
}

template <class WorkerT, class Fn>
inline bool in_process_start(bool use_worker, std::unique_ptr<WorkerT>& worker, std::future<bool>& run_fut, Fn&& fn) {
    if (use_worker) {
        if (!worker) worker = std::make_unique<WorkerT>();
        run_fut = worker->submit(std::packaged_task<bool()>(std::forward<Fn>(fn)));
    } else {
        run_fut = std::async(std::launch::async, std::forward<Fn>(fn));
    }
    return true;
}

inline bool in_process_wait(std::future<bool>& run_fut, const std::string& stored_err, std::string& err) {
    if (!run_fut.valid() || run_fut.get()) return true;
    err = stored_err;
    return false;
}

inline void hcw_engine_note(const char* what) {
    static std::atomic<bool> once{false};
    if (!once.exchange(true))
        std::fprintf(stderr, "architec: prefill hc write: a half-layer took the engine path (%s)\n", what);
}

// ---- kernel dispatch decision helpers (MoE, prep, GDN)

inline int& moe_own_override_slot() {
    static int ovr = -1;
    return ovr;
}
inline void set_moe_own_override(int mode) { moe_own_override_slot() = mode; }

inline bool moe_own_on(int bit = 31) {
    const int ovr = moe_own_override_slot();
    if (ovr >= 0) return ovr != 0;
    const char* v = archi::env::get("ARCHI_PREFILL_MOE_OWN");
    if (v != nullptr && v[0] != 0 && std::atoi(v) == 0) return false;
    const char* m = archi::env::get("ARCHI_PREFILL_MOE_MASK");
    const int mask = (m != nullptr && m[0] != 0) ? std::atoi(m) : 31;
    return (mask & bit) != 0;
}

inline bool prep_own_on(int bit) {
    const char* m52 = archi::env::get("ARCHI_M52_OWN");
    if (m52 != nullptr && m52[0] == '0') return false;
    const char* v = archi::env::get("ARCHI_PREFILL_PREP_OWN");
    if (v != nullptr && v[0] != 0 && std::atoi(v) == 0) return false;
    const char* m = archi::env::get("ARCHI_PREFILL_PREP_MASK");
    const int mask = (m != nullptr && m[0] != 0) ? std::atoi(m) : 31;
    return (mask & bit) != 0;
}

inline std::atomic<int>& gdn_own_force_slot() {
    static std::atomic<int> force{-1};
    return force;
}
inline void set_gdn_own_force(int mode) { gdn_own_force_slot().store(mode); }

inline int own_mode() {
    static const int env = [] {
        const char* v = archi::env::get("ARCHI_PREFILL_GDN_OWN");
        if (v == nullptr || v[0] == 0) return 2;
        const long m = std::strtol(v, nullptr, 10);
        return m <= 0 ? 0 : m == 2 ? 2 : 1;
    }();
    const int f = gdn_own_force_slot().load();
    return f >= 0 ? f : env;
}

inline void gdn_path_line(const char* path, const char* why) {
    static std::atomic<bool> done{false};
    if (done.exchange(true)) return;
    std::fprintf(stderr, "architec: gdn rec path: %s (%s)\n", path, why);
}

inline bool gdn_conv_serial() {
    static const bool serial = archi::env::get("ARCHI_GDN_CONV_SERIAL") != nullptr;
    return serial;
}

inline bool gdn_conv_own_fused() {
    static const bool fused = [] {
        const char* v = archi::env::get("ARCHI_GDN_CONVL2");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    return fused;
}

template <class EuSimdOkFn, class BuildableFn>
inline bool gdn_lane_ok(bool keep_legacy_fallback, EuSimdOkFn&& eu_simd_ge16, BuildableFn&& buildable) {
    const char* v = archi::env::get("ARCHI_GDN_REC_LANE");
    if (v != nullptr && v[0] == '0') return false;
    if (!eu_simd_ge16()) return false;
    if (buildable()) return true;
    if (!keep_legacy_fallback) {
        std::fprintf(stderr, "architec: the GPU does not build the DeltaNet recurrence with the large register file: the prompt "
                             "path has no work-group kernel (ARCHI_KEEP_LEGACY_FALLBACK=0)\n");
    }
    return false;
}

template <bool KeepLegacy, class Ops>
inline int gdn_recurrence_dispatch(bool lane_ok, bool has_y16, bool has_y, Ops&& ops) {
    if (!lane_ok) return -1;
    const int raw_mode = own_mode();
    const int mode = KeepLegacy ? raw_mode : (raw_mode == 1 ? 1 : 2);
    if (!KeepLegacy || mode != 0) {
        if (!has_y16) {
            if (ops.own_state_only()) {
                gdn_path_line(mode == 1 ? "own-fused" : "own-split", "own state-only kernel for y16 == nullptr");
                return 0;
            }
        } else if (mode == 1) {
            if (ops.own_fused()) {
                gdn_path_line("own-fused", "own one-launch recurrence + norm");
                return 0;
            }
        } else if (ops.own_rec()) {
            if (ops.own_norm()) {
                gdn_path_line("own-split", "own recurrence + own norm");
            } else if constexpr (KeepLegacy) {
                gdn_path_line("own-split", "own recurrence; norm: own returned false, the engine's norm");
                ops.legacy_norm();
            } else {
                return -2;
            }
            return 0;
        }
        if constexpr (KeepLegacy) {
            gdn_path_line("engine", "own returned false");
        } else {
            return -3;
        }
    } else if constexpr (KeepLegacy) {
        gdn_path_line("engine", gdn_own_force_slot().load() == 0 ? "forced off" : "ARCHI_PREFILL_GDN_OWN=0");
    }
    if constexpr (KeepLegacy) {
        ops.legacy_rec();
        if (has_y && has_y16) ops.legacy_norm();
    }
    return 0;
}

}  // namespace archi_own::prefill_ext_b70
