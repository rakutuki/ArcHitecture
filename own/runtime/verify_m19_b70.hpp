// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
#pragma once

#include "verify_driver_b70.hpp"
#include "verify_ext_b70.hpp"
#include "verify_lifecycle_b70.hpp"
#include "verify_m17_b70.hpp"
#include "verify_m18_b70.hpp"
#include "verify_planner_b70.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace archi_own::verify_m19_b70 {

namespace vp = archi_own::verify_planner_b70;
namespace vd = archi_own::verify_driver_b70;
namespace ve = archi_own::verify_ext_b70;
namespace vl = archi_own::verify_lifecycle_b70;
namespace vm = archi_own::verify_m17_b70;
namespace v8 = archi_own::verify_m18_b70;

using Clock = std::chrono::steady_clock;

inline double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

inline double now_ms() {
    return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count();
}

template <class StreamT, class EventT>
struct WaitTargetT {
    StreamT stream = nullptr;
    const EventT* event = nullptr;
};

template <class QsaShapesT, class SessionStateT, class VerifierT>
struct StageCtxT {
    const QsaShapesT* shapes;
    const SessionStateT* ss;
    const VerifierT* self;
};

template <class GpuApi, class OnDeviceT, class StreamT, class EventT, class GraphT>
struct VerifyGpuOpsBase {
    OnDeviceT on_device(int dev) const { return OnDeviceT(dev); }
    template <class T> bool alloc_device(T** p, size_t n) const { return GpuApi::alloc_device(p, n); }
    template <class T> bool alloc_host(T** p, size_t n) const { return GpuApi::alloc_host(p, n); }
    bool device_pointer(void** d, void* h) const { return GpuApi::device_pointer(d, h); }
    void free(void* p) const { GpuApi::free(p); }
    template <class T> bool copy_d2h(T* dst, const T* src, size_t n) const { return GpuApi::copy(dst, src, n); }
    template <class T> bool copy_h2d(T* dst, const T* src, size_t n) const { return GpuApi::copy(dst, src, n); }
    bool graph_launch(void* g, void* st) const {
        return GpuApi::graph_launch(static_cast<GraphT*>(g), static_cast<StreamT>(st));
    }
    bool stream_sync(void* st) const { return GpuApi::stream_sync(static_cast<StreamT>(st)); }
    bool event_record(void* ev, void* st) const {
        return GpuApi::event_record(static_cast<EventT*>(ev), static_cast<StreamT>(st));
    }
    std::string last_error() const { return GpuApi::last_error(); }
    void stream_destroy(StreamT s) const { GpuApi::stream_destroy(s); }
    void graph_destroy(GraphT* g) const { GpuApi::graph_destroy(g); }
    void event_destroy(EventT* e) const { GpuApi::event_destroy(e); }
    bool event_create(EventT** e) const { return GpuApi::event_create(e); }
    bool memset_zero(unsigned long long* p, size_t n) const { return GpuApi::memset(p, 0, n); }
    bool device_sync() const { return GpuApi::device_sync(); }
};

template <class BaseOps>
struct RouteResidentOpsT : BaseOps {
    std::string format_alloc_failed(int dev) const { return vp::format_route_resident_alloc_failed(dev); }
    std::string format_stats(const vp::RouteResidentConfig& c, int dev, size_t n_devs, const unsigned long long* h) const {
        return vp::format_route_resident_stats(c, dev, n_devs, h);
    }
};

template <class WaitTargetType, class EventStatusFn, class StreamStatusFn, class LastErrorFn>
inline vd::WaitOps make_wait_ops(WaitTargetType& t, EventStatusFn&& ev_st, StreamStatusFn&& st_st,
                                 LastErrorFn&& last_err) {
    (void) ev_st;
    (void) st_st;
    (void) last_err;
    vd::WaitOps o;
    o.ctx = &t;
    return o;
}

inline void write_verifier_diag(std::FILE* f, const char* where, int last_t, int64_t last_pos0, int cur_layer,
                                const uint32_t* h_seq, const uint32_t* h_flag, const uint32_t* h_flagA,
                                const uint32_t* h_flagB) {
    const bool current = where != nullptr && std::strncmp(where, "verify window", 13) == 0;
    std::fputs(vm::format_window_diag(current, last_t, static_cast<long long>(last_pos0),
                                      static_cast<unsigned>(cur_layer + 1),
                                      vm::read_flag(h_seq), vm::read_flag(h_flag),
                                      vm::read_flag(h_flagA), vm::read_flag(h_flagB)).c_str(), f);
}

inline void write_pipelined_diag(std::FILE* f, const char* name, bool fl_active, int last_t, int64_t last_pos0,
                                 int64_t fl_k, int64_t fl_total, const uint32_t* h_seq, const uint32_t* h_flag,
                                 const uint32_t* h_flagA, const uint32_t* h_flagB, bool commit_live) {
    std::fputs(vm::format_pipelined_diag(name, fl_active, last_t, static_cast<long long>(last_pos0),
                                         static_cast<long long>(fl_k), static_cast<long long>(fl_total),
                                         vm::read_flag(h_seq), vm::read_flag(h_flag),
                                         vm::read_flag(h_flagA), vm::read_flag(h_flagB),
                                         static_cast<int>(commit_live)).c_str(), f);
}

template <class GeomT, class GdnTuneFn, class FetchTuneFn, class Bf16TuneFn>
inline void run_tune_device(const GeomT& g, int64_t ng_hc_dim, void* stream,
                            GdnTuneFn&& gdn_tune, FetchTuneFn&& fetch_tune, Bf16TuneFn&& bf16_tune) {
    if (vm::gdn_tune_needed(g.ssm_v_heads, g.ssm_k_heads))
        gdn_tune(static_cast<int>(g.ssm_conv_channels), static_cast<int>(g.ssm_k_heads),
                 static_cast<int>(g.ssm_v_heads), stream);
    fetch_tune(stream);
    for (const int64_t n_out : vm::bf16_tune_widths(g.n_expert, g.idx_key_dim, g.idx_q_heads, ng_hc_dim, g.n_embd))
        bf16_tune(g.n_embd, n_out, stream);
}

template <class CopyFn, class NextReadFn>
inline bool run_read_logits(int64_t le, int64_t n_layers, bool has_next, const float* head_logits,
                            int rows, int64_t n_vocab, float* host, std::string& err,
                            CopyFn&& copy_fn, NextReadFn&& next_read_fn) {
    if (le < n_layers) return has_next && next_read_fn(rows, host, err);
    if (!copy_fn(host, head_logits, static_cast<size_t>(rows) * static_cast<size_t>(n_vocab) * 4)) {
        err = "verify: reading the head's logits back failed";
        return false;
    }
    return true;
}

template <class OnDeviceT, class EventT, class EventSyncFn, class LastErrorFn, class NextWaitFn>
inline bool run_wait_commit(bool& commit_pending, int device, const EventT* commit_done, bool has_next,
                            std::string& err, EventSyncFn&& event_sync_fn, LastErrorFn&& last_error_fn,
                            NextWaitFn&& next_wait_fn) {
    if (commit_pending) {
        const OnDeviceT on_device(device);
        commit_pending = false;
        if (!event_sync_fn(commit_done)) {
            err = std::string("verify: commit: ") + last_error_fn();
            return false;
        }
    }
    return !has_next || next_wait_fn(err);
}

template <class PlStageFn>
inline bool run_prestage(bool fl_active, int T, int max_t, bool& pl_prestaged, double& ms_host,
                         std::string& err, PlStageFn&& pl_stage_fn) {
    if (fl_active) {
        err = "verify: a window is in flight on this verifier";
        return false;
    }
    if (T < 1 || T > max_t) {
        err = "verify: window size out of range";
        return false;
    }
    const Clock::time_point t0 = Clock::now();
    if (!pl_stage_fn()) return false;
    pl_prestaged = true;
    ms_host += ms_since(t0);
    return true;
}

template <size_t P>
inline void run_absorb_stats(double& ms_wait, double& ms_pool, double& ms_host, double& ms_commit, int64_t& windows,
                             double (&prof_sum)[2][P], int64_t& prof_windows,
                             double& o_ms_wait, double& o_ms_pool, double& o_ms_host, double& o_ms_commit,
                             int64_t& o_windows, double (&o_prof_sum)[2][P], int64_t& o_prof_windows) {
    ms_wait += o_ms_wait;
    ms_pool += o_ms_pool;
    ms_host += o_ms_host;
    ms_commit += o_ms_commit;
    windows += o_windows;
    o_ms_wait = o_ms_pool = o_ms_host = o_ms_commit = 0;
    o_windows = 0;
    v8::absorb_prof(prof_sum, prof_windows, o_prof_sum, o_prof_windows);
}

inline void run_note_nonfinite(const uint32_t* h_nf, int T, int verify_max_t, int nonfinite_blocks,
                               bool guard_on, bool is_last_stage, const int64_t* pos_b, int64_t last_pos0,
                               const vp::NanInjectConfig& inject_cfg, std::atomic<long long>& nf_windows,
                               int& nf_row, int64_t& nf_pos, uint32_t& nf_mask) {
    const auto r = vp::evaluate_nonfinite(
        h_nf, T, verify_max_t, nonfinite_blocks, guard_on, is_last_stage, pos_b, last_pos0, inject_cfg, nf_windows);
    nf_row = r.nf_row;
    nf_pos = r.nf_pos;
    nf_mask = r.nf_mask;
    if (r.injected) std::fputs(vp::format_nonfinite_note(r).c_str(), stderr);
}

template <class StageBatchKeyFn, class StreamSyncFn, class GraphDestroyFn, class TraceFn,
          class CaptureBatchFn, class CaptureCommitFn, class StageOpsBuilderFn>
inline bool run_stage_batch(const vp::StageBatchValidation& val, const vp::VerifyGeometry& vg,
                            const vp::StageBatchParams& sp, vp::StageBatchBuffers sb,
                            const int* rows, int S, int hbase, const int32_t* tokens, const int64_t* pos,
                            auto& exec_bm, auto& commit_bm, auto& bm_used, uint64_t& bm_tick,
                            size_t batch_graph_limit, int& last_t, int& row_base, bool& last_batch,
                            double& ms_host, std::string& err,
                            StageBatchKeyFn&& batch_key_fn, StreamSyncFn&& stream_sync_fn,
                            GraphDestroyFn&& graph_destroy_fn, TraceFn&& trace_fn,
                            CaptureBatchFn&& capture_batch_fn, CaptureCommitFn&& capture_commit_fn,
                            StageOpsBuilderFn&& stage_ops_builder) {
    if (!vp::validate_stage_batch(val, rows, S, hbase, pos, err)) return false;
    const std::vector<int> key = batch_key_fn(rows, S, hbase);
    if (!vd::admit_batch_layout(exec_bm, commit_bm, bm_used, bm_tick, batch_graph_limit, key,
                                std::forward<StreamSyncFn>(stream_sync_fn),
                                std::forward<GraphDestroyFn>(graph_destroy_fn),
                                std::forward<TraceFn>(trace_fn))) {
        err = "verify: synchronizing before batch graph eviction failed";
        return false;
    }
    if (!capture_batch_fn(rows, S, hbase, err) || !capture_commit_fn(rows, S, hbase, err)) return false;
    const Clock::time_point t0 = Clock::now();
    vp::StageKernelOps sops = stage_ops_builder();
    if (!vp::stage_batch_entries(vg, sp, rows, S, tokens, pos, sb, sops, err)) return false;
    last_t = S;
    row_base = hbase;
    last_batch = true;
    ms_host += ms_since(t0);
    return true;
}

inline bool resolve_commit_async_flag(bool g_commit_async, bool commit_sync_env) {
    return vl::phase14_hooks_enabled()
               ? vl::resolve_commit_async(vl::phase14_hooks(), commit_sync_env)
               : g_commit_async;
}

} // namespace archi_own::verify_m19_b70
