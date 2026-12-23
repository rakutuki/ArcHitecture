// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/runtime/verify_ext_b70.hpp - Phase 16 Wave 2 Track H2-A2: Verifier host extensions.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace archi_own::verify_ext_b70 {

enum class PollState { Pending = 0, Done = 1, Failed = 2 };

// Residency-biased routing counter allocation and atexit reporting.
template <typename Cfg, typename Ops>
inline unsigned long long* route_resident_stats_on(Cfg& c, int dev, void (*on_exit)(), const Ops& ops) {
    if (c.margin <= 0.0f || dev < 0) return nullptr;
    std::lock_guard<std::mutex> lk(c.mu);
    const auto it = c.blocks.find(dev);
    if (it != c.blocks.end()) return it->second;
    unsigned long long* p = nullptr;
    {
        const auto on = ops.on_device(dev);
        if (!ops.alloc_device(&p, 8 * sizeof(unsigned long long)) ||
            !ops.memset_zero(p, 8 * sizeof(unsigned long long))) {
            if (p != nullptr) ops.free(p);
            p = nullptr;
            std::fputs(ops.format_alloc_failed(dev).c_str(), stderr);
        }
    }
    if (c.blocks.empty() && on_exit != nullptr) std::atexit(on_exit);
    c.blocks[dev] = p;
    return p;
}

template <typename Cfg, typename Ops>
inline void route_resident_dump_stats(Cfg& c, const Ops& ops) {
    for (const auto& kv : c.blocks) {
        if (kv.second == nullptr) continue;
        unsigned long long h[8] = {};
        const auto on = ops.on_device(kv.first);
        if (!ops.device_sync() || !ops.copy_d2h(h, kv.second, sizeof(h))) continue;
        std::fputs(ops.format_stats(c, kv.first, c.blocks.size(), h).c_str(), stderr);
    }
}

// Verifier teardown resource bundle and ordered release loop.
template <typename GraphT, typename StreamT, typename EventT>
struct ReleaseBundle {
    StreamT cs;
    StreamT ext_stream;
    const StreamT* df_side;
    size_t n_df_side;
    StreamT fetch_side;
    StreamT copy;
    GraphT* const* exec;
    GraphT* const* exec_res;
    GraphT* const* exec_nopcie;
    size_t n_exec;
    const std::vector<GraphT*>* segs;
    size_t n_segs;
    GraphT* commit_exec;
    const std::map<std::vector<int>, GraphT*>& exec_bm;
    const std::map<std::vector<int>, GraphT*>& commit_bm;
    EventT* ev_done;
    EventT* ev_commit;
    EventT* commit_done;
    void* arena_b;
    void* h_commitb;
    void* logit_bias_device;
    void* prof_pin;
    void* arena;
    void* const* hosts;
    size_t n_hosts;
};

template <typename GraphT, typename StreamT, typename EventT, typename Ops>
inline void release_verifier_resources(const ReleaseBundle<GraphT, StreamT, EventT>& b, const Ops& ops) {
    if (b.cs) ops.stream_sync(b.cs);
    for (size_t i = 0; i < b.n_exec; ++i)
        if (b.exec[i]) ops.graph_destroy(b.exec[i]);
    for (size_t i = 0; i < b.n_exec; ++i)
        if (b.exec_res[i]) ops.graph_destroy(b.exec_res[i]);
    for (size_t i = 0; i < b.n_exec; ++i)
        if (b.exec_nopcie[i]) ops.graph_destroy(b.exec_nopcie[i]);
    for (size_t i = 0; i < b.n_segs; ++i)
        for (auto* e : b.segs[i]) ops.graph_destroy(e);
    if (b.commit_exec) ops.graph_destroy(b.commit_exec);
    for (const auto& kv : b.exec_bm)
        if (kv.second) ops.graph_destroy(kv.second);
    for (const auto& kv : b.commit_bm)
        if (kv.second) ops.graph_destroy(kv.second);
    if (b.arena_b) ops.free(b.arena_b);
    if (b.h_commitb) ops.free(b.h_commitb);
    if (b.logit_bias_device) ops.free(b.logit_bias_device);
    if (b.cs && b.cs != b.ext_stream) ops.stream_destroy(b.cs);
    if (b.ev_done) ops.event_destroy(b.ev_done);
    if (b.ev_commit) ops.event_destroy(b.ev_commit);
    if (b.prof_pin) ops.free(b.prof_pin);
    for (size_t i = 0; i < b.n_df_side; ++i)
        if (b.df_side[i]) ops.stream_destroy(b.df_side[i]);
    if (b.fetch_side) ops.stream_destroy(b.fetch_side);
    if (b.copy) { ops.stream_sync(b.copy); ops.stream_destroy(b.copy); }
    if (b.commit_done) ops.event_destroy(b.commit_done);
    if (b.arena) ops.free(b.arena);
    for (size_t i = 0; i < b.n_hosts; ++i)
        if (b.hosts[i]) ops.free(b.hosts[i]);
}

// Pipelined window full capture setup.
template <typename EventT, typename Ops>
inline bool capture_all_run(int device, bool has_geom, bool segmented, bool always_publish, int max_t,
                            bool prof_on, size_t prof_count, EventT*& ev_done, EventT*& ev_commit,
                            unsigned long long*& prof_pin, std::string& err, const Ops& ops) {
    const auto on_device = ops.on_device(device);
    if (!has_geom) { err = "verify: capture_all before init"; return false; }
    if (segmented) { err = "verify: pipelined windows need a GPU whose running kernels see the host's writes"; return false; }
    if (!always_publish) { err = "verify: pipelined windows need set_always_publish before init"; return false; }
    for (int T = 1; T <= max_t; ++T)
        if (!ops.capture(T, err)) return false;
    if (!ops.capture_commit(err)) return false;
    if ((ev_done == nullptr && !ops.event_create(&ev_done)) ||
        (ev_commit == nullptr && !ops.event_create(&ev_commit))) {
        err = "verify: event create failed";
        return false;
    }
    if (prof_on && prof_pin == nullptr && !ops.alloc_host(&prof_pin, prof_count * 8))
        prof_pin = nullptr;
    return true;
}

// Pipelined window completion poll.
template <typename Ops>
inline bool pipelined_done_run(bool fl_active, int64_t fl_k, int64_t fl_total, int device,
                               double fl_since_ms, std::string& err, const Ops& ops) {
    if (!fl_active || fl_k < fl_total) return false;
    const auto on_device = ops.on_device(device);
    PollState st = ops.event_status();
    if (st == PollState::Pending) {
        if (ops.clock_ms() - fl_since_ms > 20000.0) err = "verify: the window never finished";
        return false;
    }
    if (st == PollState::Done) st = ops.copy_stream_status();
    if (st == PollState::Failed) err = std::string("verify: the window: ") + ops.last_error();
    return st == PollState::Done;
}

/// Phase Q-UMA1 (4-Layer Safety): Optional process-wide UMA RAM guard hook checked before capturing a new
/// SYCL Command Graph for window width `T > 1` (nullptr on discrete GPUs -> zero overhead / 100% invariant).
using UmaGraphCaptureGuardFn = bool (*)();

inline std::atomic<UmaGraphCaptureGuardFn>& uma_graph_capture_guard_slot() {
    static std::atomic<UmaGraphCaptureGuardFn> fn{nullptr};
    return fn;
}

inline void set_uma_graph_capture_guard(UmaGraphCaptureGuardFn fn) {
    uma_graph_capture_guard_slot().store(fn, std::memory_order_relaxed);
}

inline UmaGraphCaptureGuardFn get_uma_graph_capture_guard() {
    return uma_graph_capture_guard_slot().load(std::memory_order_relaxed);
}

// Window capture VRAM + UMA OS physical RAM headroom check.
template <typename HasCapturedFn, typename MemInfoFn>
inline bool window_fits_check(int T, int max_t, size_t graph_bytes_max, HasCapturedFn&& has_captured,
                              MemInfoFn&& mem_info) {
    if (T < 1 || T > max_t) return false;
    if (has_captured(T)) return true;
    // Phase Q-UMA1 Layer 3B: before capturing ANY new graph for T > 1 on UMA (even when graph_bytes_max == 0 on
    // the first capture), refuse if OS avail_phys < 2.0 GiB so callers degrade gracefully to smaller / captured T.
    if (T > 1) {
        if (const UmaGraphCaptureGuardFn guard = get_uma_graph_capture_guard(); guard != nullptr && !guard()) {
            return false;
        }
    }
    if (graph_bytes_max == 0) return true;
    size_t free_b = 0, total_b = 0;
    if (!mem_info(&free_b, &total_b)) return true;
    return free_b >= graph_bytes_max / 2 * 3 + ((size_t) 64 << 20);
}

// Residency table check for [lb, le).
inline bool all_resident_check(const int32_t* h_res, int64_t lb, int64_t le, int64_t n_expert) {
    for (int64_t i = lb * n_expert; i < le * n_expert; ++i)
        if (h_res[i] < 0) return false;
    return true;
}

// Layer-split hand-off row copy.
inline void accept_handoff_rows(float* hand_in, const float* from, int row0, int n, int64_t handoff_floats) {
    if (hand_in == from) return;
    const size_t hb = (size_t) handoff_floats;
    std::memcpy(hand_in + (size_t) row0 * hb, from + (size_t) row0 * hb, (size_t) n * hb * sizeof(float));
}

// PCIe DMA staging with Phase 14 D6 copy mark and flag_sets_ ring.
template <typename FlagSetT, typename StreamT, typename Ops>
inline void fetch_dma_run(uint32_t cur_layer, uint32_t* h_flagB, uint8_t* staging, StreamT copy_stream,
                          FlagSetT* flag_sets, size_t flag_sets_len, const uint8_t* const* src, int n, size_t bytes,
                          const Ops& ops) {
    const uint32_t want = cur_layer + 1;
    if (n <= 0) { ops.raise_flag(h_flagB, want); return; }
    ops.m14_copy_mark((const void*) copy_stream);
    for (int i = 0; i < n; ++i) ops.copy_async(staging + (size_t) i * bytes, src[i], bytes, copy_stream);
    FlagSetT& fs = flag_sets[cur_layer % flag_sets_len];
    fs.flag = h_flagB;
    fs.value = want;
    FlagSetT* set = &fs;
    ops.launch_host_raise(copy_stream, set);
}

// Plan publish fence + volatile doorbell flag write.
inline void publish_plan_flag(uint32_t* h_flagA, uint32_t cur_layer) {
    _mm_sfence();
    *(volatile uint32_t*) h_flagA = cur_layer + 1;
}

// In-process StageLink forwarding helpers.
template <typename NextT>
struct InProcessStageFwd {
    static void rows(NextT* next, const float* hand_out, int row0, int n) { next->accept_rows(hand_out, row0, n); }
    template <typename PoolFn>
    static bool run(NextT* next, void* user, int T, const int32_t* tokens, int64_t pos0, PoolFn pool, int32_t* out,
                    std::string& err) {
        return next->run(T, tokens, pos0, pool, user, out, err);
    }
    template <typename PoolFn>
    static bool run_slot_rows(NextT* next, void* user, const int* rows, int S, const int32_t* tokens,
                              const int64_t* pos, PoolFn pool, int32_t* out, std::string& err) {
        return next->run_slot_rows(rows, S, tokens, pos, pool, user, out, err);
    }
    static bool commit(NextT* next, int n_keep, std::string& err) { return next->commit(n_keep, err); }
    static bool commit_slot_prefixes(NextT* next, const int* keep, std::string& err) {
        return next->commit_slot_prefixes(keep, err);
    }
    static bool wait_commit(NextT* next, std::string& err) { return next->wait_commit(err); }
    template <typename SamplerT>
    static void set_sampling(NextT* next, const SamplerT& sp) { next->set_sampling(sp); }
    template <typename SamplerT>
    static void set_slot_sampling(NextT* next, int slot, const SamplerT& sp) { next->set_slot_sampling(slot, sp); }
    static void set_head_sampling(NextT* next, bool on) { next->set_head_sampling(on); }
    static bool set_logit_bias(NextT* next, const std::vector<float>& bias, std::string& err) {
        return next->set_logit_bias(bias, err);
    }
    static void set_history(NextT* next, const int32_t* history, int history_len) {
        next->set_history(history, history_len);
    }
    static bool read_logits(const NextT* next, int rows, float* host, std::string& err) {
        return next->read_logits(rows, host, err);
    }
    static bool copy_logits(const NextT* next, int t, float* host) { return next->copy_logits(t, host); }
    static int nonfinite_row(const NextT* next) { return next->nonfinite_row(); }
    static int64_t nonfinite_pos(const NextT* next) { return next->nonfinite_pos(); }
    static bool nonfinite_in(const NextT* next, int t) { return next->nonfinite_in(t); }
    static bool window_logprobs(NextT* next, const int32_t* targets, int T, int64_t pos0, int32_t extra_id,
                                std::FILE* out, std::string& err) {
        return next->window_logprobs(targets, T, pos0, extra_id, out, err);
    }
    static const float* final_R_all(const NextT* next) { return next->final_R_all(); }
};

}  // namespace archi_own::verify_ext_b70
