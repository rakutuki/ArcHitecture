// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/runtime/expert_dispatch_planner_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace archi_own::expert_dispatch_b70 {

// ============================================================================
// Section 1: Host Prefetch Queue, Decode Gate, Staging Slots & Router Lookahead
// ============================================================================

struct IoCounters {
    uint64_t cached_bytes = 0;
    uint64_t uncached_bytes = 0;
    uint64_t pread_bytes = 0;
    uint64_t pread_us = 0;
    uint64_t pread_n = 0;
    uint64_t pf_jobs = 0;
    uint64_t pf_demand = 0;
    uint64_t pf_read_blobs = 0;
    uint64_t pf_resident_skips = 0;
    uint64_t pf_dropped = 0;
    uint64_t pf_used = 0;
    uint64_t pf_unused = 0;
    uint64_t pf_bytes = 0;
    uint64_t pf_used_bytes = 0;
    uint64_t crit_us = 0;
    uint64_t crit_n = 0;
};

struct DecodeGateState {
    bool gate_on = false;
    bool gate_open = true;
    bool gate_useless = false;
    double gate_lo = 0.0;
    double gate_hi = 0.0;
    double gate_min_useful = 0.0;
    double gate_ewma = -1.0;
    double gate_ratio = 0.0;
    double gate_useful = 0.0;
    uint64_t gate_prev_c = 0;
    uint64_t gate_prev_u = 0;
    uint64_t gate_closed_w = 0;
    uint64_t gate_win = 0;
    uint64_t gate_prev_pf = 0;
    uint64_t gate_prev_used = 0;
    uint64_t gate_useless_since = 0;
    uint64_t gate_flips = 0;
};

struct GateOps {
    uint64_t (*expert_bytes)(void* ctx) = nullptr;
    uint64_t (*cache_room)(void* ctx) = nullptr;
    void* ctx = nullptr;
};

// Once a decode window: the share of the window's demand bytes the page cache held (an EWMA, reported only).
inline void gate_tick_step(DecodeGateState& s, uint64_t gate_c, uint64_t gate_u) {
    if (!s.gate_on) return;
    const uint64_t dc = gate_c - s.gate_prev_c;
    const uint64_t du = gate_u - s.gate_prev_u;
    s.gate_prev_c = gate_c;
    s.gate_prev_u = gate_u;
    if (!s.gate_open) ++s.gate_closed_w;
    if (dc + du < (64ull << 20)) return;   // too few bytes read this window to judge
    const double h = (double) dc / (double) (dc + du);
    s.gate_ewma = s.gate_ewma < 0.0 ? h : 0.8 * s.gate_ewma + 0.2 * h;
}

// Every 16 decode windows: the page cache's room for the experts, and whether the read-ahead pays (the share of its
// bytes a layer then used, 64 MB at least read ahead to judge). Closed for not paying, the gate opens again for a
// probe every 256 windows.
inline bool gate_capacity_calc(DecodeGateState& s,
                               uint64_t total_bytes,
                               uint64_t room_bytes,
                               uint64_t pf_bytes,
                               uint64_t pf_used_bytes) {
    if (!s.gate_on || (s.gate_win++ % 16) != 0) return s.gate_open;
    if (total_bytes == 0 || room_bytes == 0) return s.gate_open;   // unknown: the state stays
    s.gate_ratio = (double) room_bytes / (double) total_bytes;
    const uint64_t dpf = pf_bytes - s.gate_prev_pf;
    const uint64_t dused = pf_used_bytes - s.gate_prev_used;
    s.gate_prev_pf = pf_bytes;
    s.gate_prev_used = pf_used_bytes;
    if (dpf >= (64ull << 20)) s.gate_useful = (double) dused / (double) dpf;
    const bool open = s.gate_open;
    const bool room_ok = open ? s.gate_ratio >= s.gate_lo : s.gate_ratio > s.gate_hi;
    bool want = room_ok;
    if (room_ok && open && s.gate_win > 16 && (dpf < (128ull << 20) || s.gate_useful < s.gate_min_useful)) {
        want = false;
        s.gate_useless = true;
        s.gate_useless_since = s.gate_win;
    } else if (room_ok && !open && s.gate_useless) {
        want = s.gate_win - s.gate_useless_since >= 256;   // the probe
        if (want) s.gate_useless = false;
    }
    if (!room_ok) s.gate_useless = false;
    if (want != open) {
        s.gate_open = want;
        ++s.gate_flips;
    }
    return s.gate_open;
}

inline bool gate_capacity_step(DecodeGateState& s,
                               GateOps ops,
                               uint64_t pf_bytes,
                               uint64_t pf_used_bytes) {
    if (!s.gate_on || (s.gate_win++ % 16) != 0) return s.gate_open;
    const uint64_t total = ops.expert_bytes ? ops.expert_bytes(ops.ctx) : 0;
    const uint64_t room = ops.cache_room ? ops.cache_room(ops.ctx) : 0;
    if (total == 0 || room == 0) return s.gate_open;
    s.gate_ratio = (double) room / (double) total;
    const uint64_t dpf = pf_bytes - s.gate_prev_pf;
    const uint64_t dused = pf_used_bytes - s.gate_prev_used;
    s.gate_prev_pf = pf_bytes;
    s.gate_prev_used = pf_used_bytes;
    if (dpf >= (64ull << 20)) s.gate_useful = (double) dused / (double) dpf;
    const bool open = s.gate_open;
    const bool room_ok = open ? s.gate_ratio >= s.gate_lo : s.gate_ratio > s.gate_hi;
    bool want = room_ok;
    if (room_ok && open && s.gate_win > 16 && (dpf < (128ull << 20) || s.gate_useful < s.gate_min_useful)) {
        want = false;
        s.gate_useless = true;
        s.gate_useless_since = s.gate_win;
    } else if (room_ok && !open && s.gate_useless) {
        want = s.gate_win - s.gate_useless_since >= 256;
        if (want) s.gate_useless = false;
    }
    if (!room_ok) s.gate_useless = false;
    if (want != open) {
        s.gate_open = want;
        ++s.gate_flips;
    }
    return s.gate_open;
}

struct IoPrefetchEntry {
    int32_t layer = 0;
    int32_t expert = 0;
    bool ahead = false;
};

struct IoPrefetchQueue {
    static constexpr size_t kMaxDepth = 512;
    static constexpr int32_t kIoAhead = 1 << 30;

    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::pair<int32_t, int32_t>> q;
    bool quit = false;
    std::atomic<uint64_t> dropped{0};

    void enqueue(int64_t layer, int64_t expert, bool ahead) {
        {
            std::lock_guard<std::mutex> lk(mu);
            if (q.size() >= kMaxDepth) {   // the predictions run ahead of the reads: the oldest are the stalest
                q.pop_front();
                dropped.fetch_add(1, std::memory_order_relaxed);
            }
            q.emplace_back((int32_t) layer, (int32_t) expert | (ahead ? kIoAhead : 0));
        }
        cv.notify_one();
    }

    bool pop_newest(IoPrefetchEntry& out) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return quit || !q.empty(); });
        if (quit) return false;
        out.layer = q.back().first;   // the newest first: it is the layer that comes next
        out.expert = q.back().second & ~kIoAhead;
        out.ahead = (q.back().second & kIoAhead) != 0;
        q.pop_back();
        return true;
    }

    void request_stop() {
        {
            std::lock_guard<std::mutex> lk(mu);
            quit = true;
            q.clear();
        }
        cv.notify_all();
    }

    void reset() {
        std::lock_guard<std::mutex> lk(mu);
        q.clear();
        quit = false;
    }
};

struct StageSlotState {
    static constexpr uint64_t kStageSeq = 256;
    static constexpr size_t kWarnBlobCount = 512;

    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::unique_ptr<uint8_t[]>> buf;
    std::vector<int64_t> key;
    std::vector<uint64_t> epoch_of;
    std::vector<uint64_t> used;
    std::vector<uint8_t> busy;
    std::vector<uint8_t> pf;
    std::unordered_map<int64_t, size_t> slot_of;

    uint64_t stage_blob = 0;
    uint64_t epoch = 0;
    uint64_t seq = 0;
    uint64_t stage_age = 2;
    int64_t n_expert = 0;
    std::vector<uint64_t> layer_blob_bytes;
    bool grew = false;
    bool io_pf = false;

    std::atomic<uint64_t> io_pf_used{0};
    std::atomic<uint64_t> io_pf_used_bytes{0};
    std::atomic<uint64_t> io_pf_unused{0};
    std::atomic<uint64_t> file_us{0};
    std::atomic<uint64_t> file_read_bytes{0};
    std::atomic<uint64_t> file_blob_bytes{0};
    std::atomic<uint64_t> io_crit_us{0};
    std::atomic<uint64_t> io_crit_n{0};
};

struct StageFillOps {
    bool (*copy_from_files)(int64_t layer, int64_t expert, uint8_t* dst, void* ctx) = nullptr;
    void (*log_stderr)(const char* msg, void* ctx) = nullptr;
    void* ctx = nullptr;
};

// Finds or reserves the buffer of `key` (`st.mu` held): true when the blob is already there (or being filled by
// another thread - the caller then waits), false when the caller must fill buffer `v`.
inline bool claim_stage_slot(StageSlotState& st,
                             int64_t key,
                             size_t& v,
                             bool& fill,
                             bool ahead = false,
                             void (*log_stderr)(const char* msg, void* ctx) = nullptr,
                             void* log_ctx = nullptr) {
    const uint64_t seq = ++st.seq;
    auto it = st.slot_of.find(key);
    fill = false;
    if (it != st.slot_of.end()) {
        v = it->second;
        st.epoch_of[v] = st.epoch;
        st.used[v] = seq;
        if (!ahead && st.pf[v]) {   // a layer asked for what was read ahead
            st.pf[v] = 0;
            st.io_pf_used.fetch_add(1, std::memory_order_relaxed);
            if (st.n_expert > 0 && !st.layer_blob_bytes.empty()) {
                st.io_pf_used_bytes.fetch_add(st.layer_blob_bytes[(size_t) (key / st.n_expert)],
                                              std::memory_order_relaxed);
            }
        }
        return true;
    }
    v = st.buf.size();
    uint64_t oldest = std::numeric_limits<uint64_t>::max();
    for (size_t i = 0; i < st.buf.size(); ++i) {
        if (!st.busy[i] &&
            (st.epoch_of[i] + st.stage_age <= st.epoch || st.used[i] + StageSlotState::kStageSeq <= seq) &&
            st.used[i] < oldest) {
            oldest = st.used[i];
            v = i;
        }
    }
    if (v == st.buf.size()) {
        if (st.stage_blob == 0) return false;
        st.buf.emplace_back(new (std::nothrow) uint8_t[(size_t) st.stage_blob]);
        if (!st.buf.back()) {
            st.buf.pop_back();
            return false;
        }
        st.key.push_back(-1);
        st.epoch_of.push_back(0);
        st.used.push_back(0);
        st.busy.push_back(0);
        st.pf.push_back(0);
        if (st.buf.size() == StageSlotState::kWarnBlobCount && !st.grew) {
            st.grew = true;
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "FileExpertSource: %zu blobs assembled from the GGUF are in use at once (%.2f GiB)\n",
                          st.buf.size(), (double) st.buf.size() * (double) st.stage_blob / 1073741824.0);
            if (log_stderr != nullptr) {
                log_stderr(msg, log_ctx);
            } else {
                std::fprintf(stderr, "%s", msg);
            }
        }
    } else {
        st.slot_of.erase(st.key[v]);
        if (st.pf[v]) {
            st.pf[v] = 0;
            st.io_pf_unused.fetch_add(1, std::memory_order_relaxed);   // never asked for
        }
    }
    st.key[v] = key;
    st.epoch_of[v] = st.epoch;
    st.used[v] = seq;
    st.busy[v] = 1;
    st.slot_of[key] = v;
    fill = true;
    return false;
}

inline void publish_stage_slot(StageSlotState& st, size_t v, int64_t layer, bool ok, double us) {
    st.file_us.fetch_add((uint64_t) us, std::memory_order_relaxed);
    if (ok && layer >= 0 && (size_t) layer < st.layer_blob_bytes.size()) {
        const uint64_t bytes = st.layer_blob_bytes[(size_t) layer];
        st.file_read_bytes.fetch_add(bytes, std::memory_order_relaxed);
        st.file_blob_bytes.fetch_add(bytes, std::memory_order_relaxed);
    }
    {
        std::lock_guard<std::mutex> lk(st.mu);
        st.busy[v] = 0;
        if (!ok) {
            st.slot_of.erase(st.key[v]);
            st.key[v] = -1;
            st.pf[v] = 0;
        }
    }
    st.cv.notify_all();
}

inline const uint8_t* lookup_staged_blob(StageSlotState& st,
                                         int64_t layer,
                                         int64_t expert,
                                         StageFillOps ops) {
    const int64_t key = layer * st.n_expert + expert;
    size_t v = 0;
    bool fill = false;
    uint8_t* dst = nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    auto crit = [&] {
        if (!st.io_pf) return;
        st.io_crit_us.fetch_add(
            (uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
            std::memory_order_relaxed);
        st.io_crit_n.fetch_add(1, std::memory_order_relaxed);
    };
    {
        std::unique_lock<std::mutex> lk(st.mu);
        const bool have = claim_stage_slot(st, key, v, fill, /*ahead=*/false, ops.log_stderr, ops.ctx);
        if (!have && !fill) return nullptr;
        dst = st.buf[v].get();
        if (have) {
            // another thread (a prefetch, a read ahead, the adaptive tier) is filling it: wait for that
            st.cv.wait(lk, [&] { return !st.busy[v] || st.key[v] != key; });
            if (st.key[v] != key) return nullptr;   // its fill failed
            lk.unlock();
            crit();
            return dst;
        }
    }
    const auto fill_t0 = std::chrono::steady_clock::now();
    const bool ok = ops.copy_from_files ? ops.copy_from_files(layer, expert, dst, ops.ctx) : false;
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - fill_t0).count();
    publish_stage_slot(st, v, layer, ok, us);
    crit();
    return ok ? dst : nullptr;
}

struct RouterLookaheadOps {
    bool (*cpu_avx2_ok)(void* ctx) = nullptr;
    void (*bf16_rows_dot_multi)(const uint16_t* router_bf16,
                                int n_expert,
                                int n_embd,
                                const float* x,
                                int n_tok,
                                float* logits_out,
                                void* ctx) = nullptr;
    bool (*source_warms)(void* ctx) = nullptr;
    bool (*read_ahead_open)(void* ctx) = nullptr;
    void (*warm)(int64_t layer, const int64_t* experts, int64_t n, void* ctx) = nullptr;
    void* ctx = nullptr;
};

class RouterLookaheadCore {
public:
    RouterLookaheadCore() = default;
    ~RouterLookaheadCore() { stop(); }

    RouterLookaheadCore(const RouterLookaheadCore&) = delete;
    RouterLookaheadCore& operator=(const RouterLookaheadCore&) = delete;

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = false;
            pending_ = false;
            busy_ = false;
        }
    }

    bool start(std::vector<std::vector<uint16_t>> routers,
               int64_t n_embd,
               int64_t n_expert,
               int k,
               RouterLookaheadOps ops,
               std::string& err,
               int depth = 1) {
        stop();
        if (!ops.source_warms || !ops.source_warms(ops.ctx)) {
            err = "RouterLookahead: the expert source does not warm";
            return false;
        }
        if (!ops.cpu_avx2_ok || !ops.cpu_avx2_ok(ops.ctx)) {
            err = "RouterLookahead: the router needs AVX2";
            return false;
        }
        if (n_embd % 8 != 0) {
            err = "RouterLookahead: n_embd is not a multiple of 8";
            return false;
        }
        for (const auto& r : routers) {
            if (r.size() != (size_t) (n_embd * n_expert)) {
                err = "RouterLookahead: a router of another shape";
                return false;
            }
        }
        routers_ = std::move(routers);
        n_embd_ = n_embd;
        n_expert_ = n_expert;
        k_ = k < 1 ? 1 : k > (int) n_expert ? (int) n_expert : k;
        depth_ = depth < 1 ? 1 : depth;
        ops_ = ops;
        x_.assign((size_t) (8 * n_embd), 0.f);
        thread_ = std::thread([this] { run(); });
        return true;
    }

    void submit(int64_t layer, const float* x, int64_t n_tok, const int32_t* host_res) {
        if (layer + 1 >= (int64_t) routers_.size() || n_tok <= 0 || x == nullptr) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (busy_ || pending_) {
                skipped_.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            n_tok_ = std::min<int64_t>(n_tok, 8);
            std::memcpy(x_.data(), x, (size_t) (n_tok_ * n_embd_) * sizeof(float));
            layer_ = layer + 1;
            host_res_ = host_res;
            pending_ = true;
        }
        cv_.notify_one();
    }

    static void select_topk_unique_misses(const float* logits,
                                          int64_t nt,
                                          int64_t n_expert,
                                          int k,
                                          int64_t layer,
                                          const int32_t* host_res,
                                          std::vector<int32_t>& order,
                                          std::vector<int64_t>& want) {
        want.clear();
        if ((int64_t) order.size() != n_expert) order.resize((size_t) n_expert);
        for (int64_t t = 0; t < nt; ++t) {
            const float* lt = logits + (size_t) (t * n_expert);
            for (int64_t e = 0; e < n_expert; ++e) order[(size_t) e] = (int32_t) e;
            std::partial_sort(order.begin(), order.begin() + k, order.end(),
                              [&](int32_t a, int32_t b) { return lt[(size_t) a] > lt[(size_t) b]; });
            for (int j = 0; j < k; ++j) {
                const int64_t e = order[(size_t) j];
                if (host_res != nullptr && host_res[(size_t) (layer * n_expert + e)] >= 0) continue;   // on the GPU
                if (std::find(want.begin(), want.end(), e) == want.end()) want.push_back(e);
            }
        }
    }

    void set_depth(int depth) { depth_ = depth < 1 ? 1 : depth; }
    int depth() const { return depth_; }

    int64_t skipped() const { return skipped_.load(std::memory_order_relaxed); }
    int64_t predicted() const { return predicted_.load(std::memory_order_relaxed); }
    uint64_t busy_us() const { return busy_us_.load(std::memory_order_relaxed); }

private:
    void run() {
        std::vector<float> logits((size_t) (8 * n_expert_));
        std::vector<int32_t> order((size_t) n_expert_);
        std::vector<int64_t> want;
        for (;;) {
            int64_t layer = 0;
            int64_t nt = 0;
            const int32_t* host_res = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return quit_ || pending_; });
                if (quit_) return;
                pending_ = false;
                busy_ = true;
                layer = layer_;
                nt = n_tok_;
                host_res = host_res_;
            }
            const auto t0 = std::chrono::steady_clock::now();
            const int64_t layer0 = layer;
            const int depth = (ops_.read_ahead_open && ops_.read_ahead_open(ops_.ctx)) ? depth_ : 1;   // the decode gate closed: the next layer only
            for (int dj = 0; dj < depth && layer0 + dj < (int64_t) routers_.size(); ++dj) {
                layer = layer0 + dj;
                if (ops_.bf16_rows_dot_multi) {
                    ops_.bf16_rows_dot_multi(routers_[(size_t) layer].data(), (int) n_expert_, (int) n_embd_,
                                             x_.data(), (int) nt, logits.data(), ops_.ctx);
                }
                select_topk_unique_misses(logits.data(), nt, n_expert_, k_, layer, host_res, order, want);
                if (ops_.warm) ops_.warm(layer, want.data(), (int64_t) want.size(), ops_.ctx);
                predicted_.fetch_add((int64_t) want.size(), std::memory_order_relaxed);
            }
            busy_us_.fetch_add(
                (uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> lk(mu_);
                busy_ = false;
            }
        }
    }

    std::vector<std::vector<uint16_t>> routers_;
    int64_t n_embd_ = 0;
    int64_t n_expert_ = 0;
    int k_ = 1;
    int depth_ = 1;
    RouterLookaheadOps ops_{};

    std::vector<float> x_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::thread thread_;
    bool quit_ = false;
    bool pending_ = false;
    bool busy_ = false;
    int64_t layer_ = 0;
    int64_t n_tok_ = 0;
    const int32_t* host_res_ = nullptr;

    std::atomic<int64_t> skipped_{0};
    std::atomic<int64_t> predicted_{0};
    std::atomic<uint64_t> busy_us_{0};
};

// ============================================================================
// Section 2: Multi-Token Expert Dispatch Planner & CPU Calibration
// ============================================================================

struct GpuPlanSink {
    int64_t cap = 0;
    int staging_cap = 0;
    int pcie_mode = 0;
    unsigned long long staging = 0;
    unsigned long long* ptr = nullptr;
    int32_t* start = nullptr;
    int32_t* dst = nullptr;
    int32_t* tok = nullptr;
    unsigned long long* ptr2 = nullptr;
    int32_t* start2 = nullptr;
    int32_t* counts = nullptr;
    void* ctx = nullptr;
    void (*publish)(void* ctx) = nullptr;
    void (*fetch)(void* ctx, const uint8_t* const* dma_src, int n_fetches, size_t blob_bytes) = nullptr;
};

struct DispatchMultiInput {
    bool failed = false;
    int64_t layer = 0;
    int64_t n_expert = 0;
    int64_t n_tok = 0;
    int64_t k = 0;
    const int32_t* ids = nullptr;
    const int32_t* host_res = nullptr;

    int64_t max_tok = 64;
    int64_t max_window_entries = 1024;

    int remote_count = 0;
    int tail_skip_rank = 0;
    bool free_misses = false;
    int pcie_num = 0;
    bool pcie_overlap = false;
    bool has_pcie_split = false;
    bool pcie_min1 = false;
    bool pcie_layer_ok = false;

    uint64_t cache_base = 0;
    const uint64_t* cache_slot_off = nullptr;
    uint64_t cache_blob = 0;
    uint64_t layer_blob_bytes = 0;

    GpuPlanSink* plan = nullptr;
};

struct DispatchMultiOps {
    bool (*helper_holds)(int64_t layer, int32_t expert, void* ctx) = nullptr;
    bool (*pcie_layer)(int64_t layer, void* ctx) = nullptr;
    int (*pcie_split_m)(bool overlap, int f, int h, void* ctx) = nullptr;
    bool (*pinned)(int64_t layer, int32_t expert, void* ctx) = nullptr;
    const uint8_t* (*blob)(int64_t layer, int32_t expert, void* ctx) = nullptr;
    const void* (*device_alias)(int64_t layer, int32_t expert, void* ctx) = nullptr;
    void (*trace)(const char* what, long long a, void* ctx) = nullptr;
    void* ctx = nullptr;
};

struct DispatchMultiPlan {
    bool failed = false;
    const char* fail = nullptr;
    int64_t fail_layer = 0;

    bool used_gpu_plan = false;
    int split_m = -1;
    int nd = 0;
    int nmiss = 0;
    int m = 0;
    int groups = 0;
    int entries = 0;
    int fetches = 0;
    int64_t tail_experts_delta = 0;
    int64_t pcie_experts_delta = 0;

    std::vector<int32_t> kind;       // per entry: -1 CPU, 0 VRAM, 1 PCIe, 2 a helper GPU, -2 skipped
    std::vector<uint8_t> skip_d;     // scratch (kept between calls: the planner runs once per layer of a window)
    std::vector<int> minr;
    std::vector<int64_t> distinct;
    std::vector<int64_t> first_of;
    const uint8_t* dma_src[64] = {};
    int64_t pcie_i0[64] = {};
};

inline int sanitize_tail_skip_rank(int r) {
    return (r > 0 && r < 8) ? r : 0;
}

inline int resolve_tail_skip_rank(const char* env_val) {
    const int r = env_val != nullptr ? (int) std::strtol(env_val, nullptr, 10) : 0;
    return sanitize_tail_skip_rank(r);
}

inline int resolve_cold_overlap_mode(const char* env_val, bool linux_file_defaults) {
    const int cold_env = (env_val == nullptr || env_val[0] == '\0')
                             ? -1
                             : (std::strtol(env_val, nullptr, 10) == 4 ? 4 : 0);
    return cold_env >= 0 ? cold_env : (linux_file_defaults ? 4 : 0);
}

inline void build_dispatch_multi_plan(const DispatchMultiInput& in,
                                      DispatchMultiOps ops,
                                      DispatchMultiPlan& out) {
    out.failed = false;
    out.fail = nullptr;
    out.fail_layer = 0;
    out.used_gpu_plan = false;
    out.split_m = -1;
    out.nd = 0;
    out.nmiss = 0;
    out.m = 0;
    out.groups = 0;
    out.entries = 0;
    out.fetches = 0;
    out.tail_experts_delta = 0;
    out.pcie_experts_delta = 0;

    if (in.failed) return;
    if (in.n_tok < 1 || in.n_tok > in.max_tok) {
        out.failed = true;
        out.fail = "a verify window has more tokens than the multi-token expert kernel takes";
        out.fail_layer = in.layer;
        return;
    }
    if (in.k < 1 || in.k > in.max_window_entries / in.n_tok) {
        out.failed = true;
        out.fail = "a verify window routes more entries than the expert pool's window tables hold";
        out.fail_layer = in.layer;
        return;
    }

    const int64_t n = in.n_tok * in.k;
    const size_t kind_sz = (size_t) std::max<int64_t>(n, in.max_window_entries);
    out.kind.assign(kind_sz, -1);

    if (in.plan != nullptr && in.host_res != nullptr && n <= in.max_window_entries && n <= in.plan->cap) {
        out.used_gpu_plan = true;
        out.distinct.resize((size_t) n);
        out.first_of.resize((size_t) n);
        int nd = 0;
        int nmiss = 0;

        auto helper_holds = [&](int32_t e) -> bool {
            return ops.helper_holds != nullptr && ops.helper_holds(in.layer, e, ops.ctx);
        };

        for (int64_t i = 0; i < n; ++i) {
            out.first_of[(size_t) i] = i;
            for (int64_t j = 0; j < i; ++j) {
                if (in.ids[j] == in.ids[i]) {
                    out.first_of[(size_t) i] = out.first_of[(size_t) j];
                    break;
                }
            }
            if (out.first_of[(size_t) i] == i) {
                out.distinct[(size_t) nd++] = i;
                const int32_t e = in.ids[i];
                if (e >= 0 && e < in.n_expert &&
                    in.host_res[(size_t) in.layer * (size_t) in.n_expert + (size_t) e] < 0 &&
                    !helper_holds(e)) {
                    ++nmiss;
                }
            }
        }

        const int tail_rank = sanitize_tail_skip_rank(in.tail_skip_rank);
        std::vector<uint8_t>& skip_d = out.skip_d;
        skip_d.assign((size_t) nd, 0);
        if (tail_rank > 0 && tail_rank < in.k && in.remote_count == 0) {
            std::vector<int>& minr = out.minr;
            minr.assign((size_t) nd, 99);
            for (int64_t i = 0; i < n; ++i) {
                int q = 0;
                while (q < nd && out.distinct[(size_t) q] != out.first_of[(size_t) i]) ++q;
                if (q < nd) minr[(size_t) q] = std::min(minr[(size_t) q], (int) (i % in.k));
            }
            for (int q = 0; q < nd; ++q) {
                const int32_t e = in.ids[out.distinct[(size_t) q]];
                if (e < 0 || e >= in.n_expert || minr[(size_t) q] < tail_rank) continue;
                if (in.host_res[(size_t) in.layer * (size_t) in.n_expert + (size_t) e] >= 0) continue;   // resident
                skip_d[(size_t) q] = 1;
                --nmiss;
                ++out.tail_experts_delta;
            }
        }

        int32_t standin = -1;
        if (in.free_misses && in.remote_count == 0) {
            for (int32_t e = 0; e < in.n_expert && standin < 0; ++e) {
                standin = in.host_res[(size_t) in.layer * (size_t) in.n_expert + (size_t) e];
            }
            if (standin >= 0) nmiss = 0;
        }

        const bool pcie_ok = in.pcie_num > 0 && (ops.pcie_layer ? ops.pcie_layer(in.layer, ops.ctx) : in.pcie_layer_ok);
        int m = !pcie_ok ? 0
                : (in.has_pcie_split && ops.pcie_split_m != nullptr)
                      ? ops.pcie_split_m(in.pcie_overlap, nmiss, std::max(0, nd - nmiss), ops.ctx)
                      : (nmiss * in.pcie_num) >> 8;
        if (in.pcie_min1 && pcie_ok && !in.has_pcie_split && m < 1 && nmiss >= 2) m = 1;
        if (pcie_ok && in.has_pcie_split) out.split_m = m;

        int miss_rank = 0;
        int groups = 0;
        int entries = 0;
        int fetches = 0;
        GpuPlanSink& P = *in.plan;

        for (int q = 0; q < nd; ++q) {
            const int64_t i0 = out.distinct[(size_t) q];
            const int32_t e = in.ids[i0];
            if (skip_d[(size_t) q]) {   // ARCHI_ROUTE_TAIL_SKIP: neither copied nor computed
                for (int64_t i = i0; i < n; ++i) {
                    if (out.first_of[(size_t) i] == i0) out.kind[(size_t) i] = -2;
                }
                continue;
            }
            int kd = -1;
            unsigned long long ptr = 0;
            if (e >= 0 && e < in.n_expert) {
                int32_t slot = in.host_res[(size_t) in.layer * (size_t) in.n_expert + (size_t) e];
                if (slot < 0) slot = standin;   // ARCHI_FREE_MISSES
                if (slot >= 0) {
                    kd = 0;
                    ptr = (unsigned long long) (in.cache_base + (in.cache_slot_off
                                                                    ? (size_t) in.cache_slot_off[slot]
                                                                    : (size_t) slot * (size_t) in.cache_blob));
                } else if (helper_holds(e)) {
                    // left to the helper: kind -1 until RemoteExperts::begin() claims the row
                } else {
                    if (miss_rank >= nmiss - m && fetches < P.staging_cap && fetches < 64) {
                        // pinned() first: blob() may be a file read otherwise
                        const uint8_t* src = (ops.pinned && ops.blob && ops.pinned(in.layer, e, ops.ctx))
                                                 ? ops.blob(in.layer, e, ops.ctx)
                                                 : nullptr;
                        if (src != nullptr) {
                            kd = 1;
                            out.dma_src[fetches] = src;
                            out.pcie_i0[fetches] = i0;
                            ++fetches;
                        }
                    }
                    ++miss_rank;
                }
            }
            for (int64_t i = i0; i < n; ++i) {
                if (out.first_of[(size_t) i] == i0) {
                    out.kind[(size_t) i] = (kd != 0 && tail_rank > 0 && in.remote_count == 0 && i % in.k >= tail_rank)
                                               ? -2
                                               : kd;   // a tail entry of a missed expert
                }
            }
            if (kd != 0) continue;   // the VRAM groups first; the PCIe groups below
            P.ptr[groups] = ptr;
            P.start[groups] = entries;
            for (int64_t i = i0; i < n; ++i) {
                if (out.first_of[(size_t) i] == i0) {
                    P.dst[entries] = (int32_t) i;
                    P.tok[entries] = (int32_t) (i / in.k);
                    ++entries;
                }
            }
            ++groups;
        }
        P.start[groups] = entries;

        const uint64_t bb = in.layer_blob_bytes;
        for (int q = 0; q < fetches; ++q) {   // the PCIe groups: staging slot q, entries after the VRAM ones
            const int64_t i0 = out.pcie_i0[q];
            P.ptr2[q] = P.pcie_mode != 0
                            ? (unsigned long long) (ops.device_alias ? ops.device_alias(in.layer, in.ids[i0], ops.ctx) : nullptr)
                            : P.staging + (unsigned long long) q * (unsigned long long) bb;
            P.start2[q] = entries;
            for (int64_t i = i0; i < n; ++i) {
                if (out.first_of[(size_t) i] == i0 && out.kind[(size_t) i] == 1) {
                    P.dst[entries] = (int32_t) i;
                    P.tok[entries] = (int32_t) (i / in.k);
                    ++entries;
                }
            }
            ++out.pcie_experts_delta;
        }
        P.start2[fetches] = entries;
        P.counts[0] = groups;
        P.counts[1] = entries;
        P.counts[2] = fetches;

        out.nd = nd;
        out.nmiss = nmiss;
        out.m = m;
        out.groups = groups;
        out.entries = entries;
        out.fetches = fetches;

        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (ops.trace) ops.trace("publish", fetches, ops.ctx);
        if (P.publish) P.publish(P.ctx);
        if (ops.trace) ops.trace("fetch", fetches, ops.ctx);
        if (P.fetch) P.fetch(P.ctx, out.dma_src, P.pcie_mode != 0 ? 0 : fetches, (size_t) bb);
    } else {
        for (int64_t i = 0; i < n; ++i) {
            const int32_t e = in.ids[i];
            out.kind[(size_t) i] =
                (e >= 0 && e < in.n_expert && in.host_res != nullptr &&
                 in.host_res[(size_t) in.layer * (size_t) in.n_expert + (size_t) e] >= 0)
                    ? 0
                    : -1;
        }
    }
}

inline DispatchMultiPlan build_dispatch_multi_plan(const DispatchMultiInput& in,
                                                   DispatchMultiOps ops = {}) {
    DispatchMultiPlan out;
    build_dispatch_multi_plan(in, ops, out);
    return out;
}

struct CpuCalJob {
    const uint8_t* blob = nullptr;
    int32_t nt = 1;
    const uint8_t* nact = nullptr;
    float* out = nullptr;
};

struct CpuCalOps {
    bool (*is_native_pack)(void* ctx) = nullptr;
    bool (*has_pool_and_source)(void* ctx) = nullptr;
    bool (*pinned)(int64_t layer, int64_t expert, void* ctx) = nullptr;
    const uint8_t* (*blob)(int64_t layer, int64_t expert, void* ctx) = nullptr;
    int64_t (*layer_n_embd)(int64_t layer, void* ctx) = nullptr;
    size_t (*native_act_bytes)(int64_t layer, void* ctx) = nullptr;
    void (*native_quant_act)(int64_t layer, const float* x, uint8_t* act_out, void* ctx) = nullptr;
    void (*run_split_multi_native)(int64_t layer, const CpuCalJob* jobs, int k, void* ctx) = nullptr;
    void* ctx = nullptr;
};

struct CpuCalStats {
    double c0 = 0.0;
    double c = 0.0;
    double ms_1 = 0.0;
    double ms_8 = 0.0;
    int64_t layer = -1;
    std::string why;
};

// The CPU side's calibration calls: up to 8 experts a call, taken in turn from 64 of one layer that are in RAM
// (pinned: blob() reads no file) and not in VRAM, one token each, in the layer's native format. 64 experts are past
// any CPU cache, so the calls read memory as a decode does. `layer` < 0 picks the first such layer.
inline bool run_cpu_expert_calibration(int64_t n_layers,
                                       int64_t n_expert,
                                       const int32_t* host_res,
                                       int64_t& layer,
                                       CpuCalOps ops,
                                       CpuCalStats& stats) {
    constexpr int kCall = 8;
    constexpr int kRing = 64;

    stats = CpuCalStats{};
    if (!ops.is_native_pack || !ops.is_native_pack(ops.ctx)) {
        stats.why = "not a native pack";
        return false;
    }
    if ((ops.has_pool_and_source && !ops.has_pool_and_source(ops.ctx)) ||
        host_res == nullptr || !ops.pinned || !ops.blob || !ops.run_split_multi_native) {
        stats.why = "no CPU pool or residency table";
        return false;
    }

    const uint8_t* ring[kRing] = {};
    const int64_t l0 = layer >= 0 ? layer : 0;
    const int64_t l1 = layer >= 0 ? layer + 1 : n_layers;
    layer = -1;
    for (int64_t l = l0; l < l1 && layer < 0; ++l) {
        int n = 0;
        for (int64_t e = 0; e < n_expert && n < kRing; ++e) {
            if (host_res[(size_t) l * (size_t) n_expert + (size_t) e] < 0 && ops.pinned(l, e, ops.ctx)) {
                const uint8_t* b = ops.blob(l, e, ops.ctx);
                if (b != nullptr) ring[n++] = b;
            }
        }
        if (n == kRing) layer = l;
    }
    if (layer < 0) {
        stats.why = "no layer has 64 experts in RAM outside VRAM";
        return false;
    }

    const int64_t H = ops.layer_n_embd ? ops.layer_n_embd(layer, ops.ctx) : 0;
    std::vector<float> x((size_t) H, 0.0f);
    std::vector<float> out((size_t) kCall * (size_t) H, 0.0f);
    for (int64_t i = 0; i < H; ++i) x[(size_t) i] = 0.01f * (float) ((i * 37) % 101 - 50);

    const size_t act_sz = ops.native_act_bytes ? ops.native_act_bytes(layer, ops.ctx) : 0;
    std::vector<uint8_t> act_bytes(act_sz);
    if (ops.native_quant_act) ops.native_quant_act(layer, x.data(), act_bytes.data(), ops.ctx);

    CpuCalJob jobs[kCall];
    for (int j = 0; j < kCall; ++j) {
        jobs[j] = CpuCalJob{};
        jobs[j].nt = 1;
        jobs[j].nact = act_bytes.data();
        jobs[j].out = out.data() + (size_t) j * (size_t) H;
    }

    int cursor = 0;
    auto next = [&](int k) {
        for (int j = 0; j < k; ++j) {
            jobs[j].blob = ring[cursor];
            cursor = (cursor + 1) % kRing;
        }
    };

    const auto now = [] { return std::chrono::steady_clock::now(); };
    double ms[2] = {1e30, 1e30};
    for (int round = 0; round < 3; ++round) {
        for (const auto t0 = now(); now() - t0 < std::chrono::milliseconds(100);) {
            next(kCall);
            ops.run_split_multi_native(layer, jobs, kCall, ops.ctx);
        }
        double one[2][32];
        for (int rep = 0; rep < 32; ++rep) {
            for (int w = 0; w < 2; ++w) {
                const int k = w == 0 ? 1 : kCall;
                next(k);
                const auto t0 = now();
                ops.run_split_multi_native(layer, jobs, k, ops.ctx);
                one[w][rep] = std::chrono::duration<double, std::milli>(now() - t0).count();
            }
        }
        for (int w = 0; w < 2; ++w) {
            std::nth_element(one[w], one[w] + 16, one[w] + 32);
            ms[w] = std::min(ms[w], one[w][16]);
        }
    }

    stats.ms_1 = ms[0];
    stats.ms_8 = ms[1];
    stats.c = (ms[1] - ms[0]) / (kCall - 1);
    stats.c0 = std::max(0.0, ms[0] - stats.c);
    stats.layer = layer;
    if (!(stats.c > 0.0)) {
        stats.why = "the CPU times did not grow with the experts";
        return false;
    }
    return true;
}

// ============================================================================
// M7-7 B3a: the pool's dispatch (decode token, verify window) and the GPU hit run
// ============================================================================
//
// The orchestration of `expert_pool_dispatch`, `expert_pool_dispatch_multi` and `expert_hit_run` (src/core/
// expert_source.cpp): the activation quantization trigger, the miss collection, the job arrays, the GPU hit / admit /
// fill sequence.  `D` is the engine's ExpertDispatch (duck-typed: its public fields, and the source / cache / pool /
// remote objects it points to); `Ops` carries the few engine calls that are not on `D` (the quantizers, the layout's
// constants, the GPU kernels, the per-thread scratch).  A move of the former bodies: nothing here changes what is
// computed.

/// The verify window's per-entry tables (`kind`, ...) hold this many entries.
constexpr int64_t kMaxWindowEntries = 128;

/// `Ops` for `pool_dispatch_single`:
///   int64_t H(); bool native(); void quant_act(const float*, int n, ActQ&); std::string& remote_error();
template <class D, class Ops>
inline void pool_dispatch_single(D& d, const float* x_f, const int32_t* ids, int64_t n_embd, int64_t k, float* out,
                                 Ops& ops) {
    if (d.failed) return;   // a previous layer already failed; do not make it worse

    // Clause 3: the blob's internal offsets are compile-time constants, so a mismatched geometry does not
    // produce a wrong answer - it produces a walk off the end of the blob into the next expert's bytes, which
    // is finite and plausible.  Refuse, name the number, and let the driver report it.
    if (n_embd != ops.H()) {
        d.failed = true;
        d.fail = "the expert kernel is compiled for a 2048-wide activation";
        d.fail_layer = d.layers;
        return;
    }
    if (ops.native()) {
        // plan v0.3 P6: a native pack runs its experts in verify windows only (the driver guarantees it)
        d.failed = true;
        d.fail = "the single-token expert path does not take a native (IQ) pack";
        d.fail_layer = d.layers;
        return;
    }
    if (k > (int64_t) d.jobs.size()) d.jobs.resize((size_t) k);

    d.src->begin_layer(d.layers, ids, k);

    // Clause 1: rebuilt from `x_f` on EVERY call.  `x_f` is mapped pinned memory whose address never changes,
    // so anything cached against it would be layer 0's activation reused 48 times.
    ops.quant_act(x_f, (int) ops.H(), d.act);

    // ---- R4.2c: THE POOL'S HALF OF THE SPLIT.  **IT DOES NOT DECIDE ANYTHING - `Launch` ALREADY DID.**
    // The decision has to be made on THIS layer's ids, and `Launch` is the only callback that runs before the pool
    // while the ids are known.  `expert_hit_run` decides, and this consumes `d.is_hit`.
    // `njobs` indexes the JOB ARRAY and `i` indexes the OUTPUT - they are the same only when nothing is a hit.
    const bool graph_hits = d.host_res != nullptr;
    const bool use_hits = graph_hits || (d.hits_ready() && d.decided);
    int64_t njobs = 0;

    if (d.remote_count > 0) {
        int32_t kind[32];
        if (k > 32) {
            d.failed = true; d.fail = "remote experts: routing width exceeds 32"; return;
        }
        for (int64_t i = 0; i < k; ++i)
            kind[i] = use_hits && ids[i] >= 0 && ids[i] < d.n_expert && (graph_hits
                ? d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) ids[i]] >= 0
                : d.is_hit[(size_t) i] != 0) ? 0 : -1;
        std::string& remote_error = ops.remote_error();
        for (int r = 0; r < d.remote_count; ++r)
            if (!d.remote[r]->begin(d.layers, x_f, ids, 1, k, kind, d.host_res, remote_error)) {
                d.failed = true; d.fail = remote_error.c_str(); d.fail_layer = d.layers; return;
            }
    }

    for (int64_t i = 0; i < k; ++i) {
        const int64_t e = ids[i];
        if (e < 0 || e >= d.n_expert) {
            d.failed = true;
            d.fail = "a routed expert id is out of range";
            d.fail_layer = d.layers;
            d.fail_expert = e;
            return;
        }
        const uint8_t* b = d.src->blob(d.layers, e);
        if (b == nullptr) {
            // The one failure the loop cannot see.  Leaving `out` at its previous contents would feed the NEXT
            // layer a stale expert vector, which `moe_combine` would weight and add - the token would still be
            // finite and would still be wrong, 48 layers deep.
            d.failed = true;
            d.fail = "the expert source could not produce a blob";
            d.fail_layer = d.layers;
            d.fail_expert = e;
            ++d.missing;
            return;
        }
        // A hit's row was zeroed by `Launch` and belongs to the GPU; the pool must not touch it.
        if (use_hits && (graph_hits ? d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0
                                    : d.is_hit[(size_t) i] != 0)) {
            if (graph_hits) ++d.cache_hits;
            // The GPU owns this row and `hit_out` is zeroed, so the CPU's contribution is zero - but
            // `y_miss` is a REUSED pinned buffer, so the row must be written, not merely skipped.
            std::memset(out + (size_t) i * (size_t) n_embd, 0, (size_t) n_embd * sizeof(float));
            continue;
        }
        if (graph_hits) ++d.cache_refused;   // token graph: a miss (nothing is admitted during a token)

        bool remote_owns = false;
        for (int r = 0; r < d.remote_count; ++r) remote_owns |= d.remote[r]->owns(i);
        if (remote_owns) {
            std::memset(out + (size_t) i * (size_t) n_embd, 0, (size_t) n_embd * sizeof(float));
            continue;
        }

        // `njobs` indexes the JOB ARRAY and `i` indexes the OUTPUT - using one for the other is how a hit's row
        // would get two experts summed into it.
        auto& j = d.jobs[(size_t) njobs++];
        j.blob = b;
        j.act = &d.act;             // SHARED across the batch: one conversion serves all ten experts
        j.out = out + (size_t) i * (size_t) n_embd;
        j.weight = 1.0f;            // clause 2: a diagnostic field, NOT the router weight
        j.slot = (int) i;
    }

    // Plan v0.3 P4: rows of every expert across all threads (bitwise the same as `run`).
    if (d.split_rows) d.pool->run_split(d.jobs.data(), (int) njobs);
    else d.pool->run(d.jobs.data(), (int) njobs);
    if (d.remote_count > 0) {
        std::string& remote_error = ops.remote_error();
        for (int r = 0; r < d.remote_count; ++r)
            if (!d.remote[r]->finish(out, remote_error)) {
                d.failed = true; d.fail = remote_error.c_str(); d.fail_layer = d.layers; return;
            }
    }
    ++d.layers;
    d.experts += k;
}

/// `Ops` for `pool_dispatch_multi`:
///   using DecodeScope (RAII: the file tier's decode gate); int64_t max_tok(); int64_t H(); bool native();
///   int64_t width(layer) (the activation width of the layer); uint64_t blob_bytes(layer); const Fmt& fmt_of(layer);
///   void quant_act(const float*, int n, ActQ&); void quant_native(layer, const float*, uint8_t* bytes);
///   void run_native(D&, layer, int njobs); int cold_env() (-1 unset, 0, 4); bool dec_batch(); bool device_plan();
///   int plan(D&, ids, n_tok, k, blob_bytes, int32_t* kind); void refine(D&, bool both, int experts, double ms);
///   void trace(D&, const char*, long long); std::vector<int64_t>& miss_scratch(); std::string& remote_error();
template <class D, class Ops>
inline void pool_dispatch_multi(D& d, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                                Ops& ops) {
    if (d.failed) return;
    const int64_t MAXT = ops.max_tok();
    if (n_tok < 1 || n_tok > MAXT) {
        d.failed = true;
        d.fail = "a verify window has more tokens than the multi-token expert kernel takes";
        d.fail_layer = d.layers;
        return;
    }
    if (k < 1 || k > kMaxWindowEntries / n_tok) {
        d.failed = true;
        d.fail = "a verify window routes more entries than the expert pool's window tables hold";
        d.fail_layer = d.layers;
        return;
    }
    if (d.lookahead) d.lookahead->submit(d.layers, x_f, n_tok, d.host_res);
    if ((int64_t) d.act_multi.size() < n_tok) d.act_multi.resize((size_t) MAXT);
    const bool native = ops.native();
    // the activation width: a native layer's own (models other than Qwen3.8), else the S2 kernels' compiled H
    const int64_t W = ops.width(d.layers);
    if (native && d.nact_multi.size() < (size_t) MAXT) d.nact_multi.resize((size_t) MAXT);
    if (d.job_of.size() != (size_t) d.n_expert) d.job_of.assign((size_t) d.n_expert, (int16_t) -1);
    if (d.jobs_multi.size() < (size_t) (n_tok * k)) d.jobs_multi.resize((size_t) (MAXT * k));
    auto pt = [&](const char* what, long long a = -1) { ops.trace(d, what, a); };
    const auto c0 = std::chrono::steady_clock::now();
    pt("begin");
    typename Ops::DecodeScope decode_scope;   // the file tier's decode gate: this thread reads for the decode
    // zero-copy (upstream 149, ARCHI_COLD_OVERLAP=4): unset, on where the source's Linux file-tier defaults apply
    const int cold_env = ops.cold_env();
    d.cold_mode = cold_env >= 0 ? cold_env : (d.src->linux_file_defaults() ? 4 : 0);
    d.src->begin_layer(d.layers, ids, n_tok * k);
    pt("begun");
    if (!d.usage.empty() && !d.usage_by_window)
        for (int64_t i = 0; i < n_tok * k; ++i)
            if (ids[i] >= 0 && ids[i] < d.n_expert) d.usage[(size_t) d.layers * (size_t) d.n_expert + (size_t) ids[i]] += 1.0f;
    // ---- plan v0.3 P6: the GPU's share, decided and published FIRST so the GPU starts while the CPU works.
    // Distinct experts in routing order; resident ones and the last pcie_num/256 of the missed ones go to the GPU.
    const int64_t n = n_tok * k;
    int32_t kind[kMaxWindowEntries];       // per entry: -1 CPU, 0 VRAM, 1 PCIe, 2 a helper GPU, -2 skipped
    std::fill_n(kind, kMaxWindowEntries, -1);
    const int split_m = ops.plan(d, ids, n_tok, k, ops.blob_bytes(d.layers), kind);   // -1: no measured split
    if (d.remote_count > 0) {
        std::string& remote_error = ops.remote_error();
        for (int r = 0; r < d.remote_count; ++r) {
            if (!d.remote[r]->begin(d.layers, x_f, ids, n_tok, k, kind, d.host_res, remote_error)) {
                d.failed = true; d.fail = remote_error.c_str(); d.fail_layer = d.layers; return;
            }
            for (int64_t i = 0; i < n; ++i) if (d.remote[r]->owns(i)) kind[i] = 2;
        }
    }
    // the verify window's copy_rows_from_mapped zeroes the rows the GPU computed itself (ARCHI_DEC_BATCH, the
    // default); ARCHI_VERIFY_DEVICE_PLAN's copy_or_zero_from_mapped copies every row, so there the host still zeroes
    // them.  A layer with no row for the CPU quantizes no activation and fetches nothing (upstream a36be1db)
    const bool gpu_zeroes_hits =
        d.plan != nullptr && n <= kMaxWindowEntries && n <= d.plan->cap && ops.dec_batch() && !ops.device_plan();
    const bool any_cpu = std::any_of(kind, kind + n, [](int32_t v) { return v == -1; });   // -2: skipped, no work
    const auto c1 = std::chrono::steady_clock::now();
    if (!any_cpu) {
    } else if (native) {
        for (int64_t t = 0; t < n_tok; ++t)
            ops.quant_native(d.layers, x_f + (size_t) t * W, d.nact_multi[(size_t) t].bytes);
    } else {
        for (int64_t t = 0; t < n_tok; ++t) ops.quant_act(x_f + (size_t) t * W, (int) W, d.act_multi[(size_t) t]);
    }
    const auto c2 = std::chrono::steady_clock::now();
    if (any_cpu) {   // the experts the CPU computes, fetched together (the GGUF in place reads them on several threads)
        std::vector<int64_t>& miss = ops.miss_scratch();
        miss.clear();
        for (int64_t i = 0; i < n_tok * k; ++i)
            if (kind[i] == -1 && ids[i] >= 0 && ids[i] < d.n_expert &&
                std::find(miss.begin(), miss.end(), (int64_t) ids[i]) == miss.end())
                miss.push_back(ids[i]);
        if (d.cold_mode == 4 && native) (void) d.src->prefetch_begin(d.layers, miss.data(), (int64_t) miss.size());
        else d.src->prefetch(d.layers, miss.data(), (int64_t) miss.size());
    }
    if (d.cold_mode == 4 && d.zc_fmt.size() < d.jobs_multi.size()) d.zc_fmt.resize(d.jobs_multi.size());   // jobs keep pointers
    int njobs = 0;
    for (int64_t t = 0; t < n_tok; ++t)
        for (int64_t j = 0; j < k; ++j) {
            const int64_t i = t * k + j;
            const int64_t e = ids[i];
            float* row = out + (size_t) i * W;
            if (e < 0 || e >= d.n_expert) {
                d.failed = true;
                d.fail = "a routed expert id is out of range";
                d.fail_layer = d.layers;
                d.fail_expert = e;
                return;
            }
            if (kind[i] == -2) {            // ARCHI_ROUTE_TAIL_SKIP: a skipped tail expert contributes zero
                std::memset(row, 0, (size_t) ops.H() * sizeof(float));
                ++d.tail_skipped;
                continue;
            }
            if (kind[i] >= 0) {             // CUDA0, PCIe, or a remote result staged into this row below
                if (kind[i] == 0) ++d.cache_hits;
                else ++d.offload_entries;                       // #588: PCIe or another GPU
                if (!(gpu_zeroes_hits && kind[i] <= 1)) std::memset(row, 0, (size_t) W * sizeof(float));
                continue;
            }
            ++d.cache_refused;
            int16_t& jo = d.job_of[(size_t) e];
            if (jo < 0) {
                const uint8_t* zp[3] = {nullptr, nullptr, nullptr};
                const bool zc = d.cold_mode == 4 && native && d.src->zc_roles(d.layers, e, zp);
                const uint8_t* b = zc ? zp[0] : d.src->blob(d.layers, e);
                if (b == nullptr) {
                    d.failed = true;
                    d.fail = "the expert source could not produce a blob";
                    d.fail_layer = d.layers;
                    d.fail_expert = e;
                    ++d.missing;
                    return;
                }
                jo = (int16_t) njobs++;
                auto& nj = d.jobs_multi[(size_t) jo];
                nj.blob = b;
                nj.nt = 0;
                nj.fmt = nullptr;
                if (zc) {   // the gate rows are the blob; up and down at their distance in the mapping
                    auto& f = d.zc_fmt[(size_t) jo];
                    f = ops.fmt_of(d.layers);
                    f.up_off = (size_t) ((uintptr_t) zp[1] - (uintptr_t) zp[0]);     // modular: the tensors' order
                    f.down_off = (size_t) ((uintptr_t) zp[2] - (uintptr_t) zp[0]);   // in the file does not matter
                    nj.fmt = &f;
                    ++d.cold_zc;
                }
            }
            auto& jb = d.jobs_multi[(size_t) jo];
            jb.act[jb.nt] = native ? nullptr : &d.act_multi[(size_t) t];
            jb.nact[jb.nt] = native ? d.nact_multi[(size_t) t].bytes : nullptr;
            jb.out[jb.nt] = row;
            ++jb.nt;
            ++d.multi_entries;
        }
    const auto c3 = std::chrono::steady_clock::now();
    pt("run", njobs);
    if (njobs > 0) {
        if (native) ops.run_native(d, d.layers, njobs);
        else d.pool->run_split_multi(d.jobs_multi.data(), njobs);
    }
    if (d.remote_count > 0) {
        std::string& remote_error = ops.remote_error();
        for (int r = 0; r < d.remote_count; ++r)
            if (!d.remote[r]->finish(out, remote_error)) {
                d.failed = true; d.fail = remote_error.c_str(); d.fail_layer = d.layers; return;
            }
    }
    const auto c4 = std::chrono::steady_clock::now();
    pt("ran");
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    d.ms_plan += ms(c0, c1);
    d.ms_actq += ms(c1, c2);
    d.ms_jobs += ms(c2, c3);
    d.ms_run += ms(c3, c4);
    if (split_m >= 0 && njobs > 0 && d.remote_count == 0) ops.refine(d, split_m > 0, njobs, ms(c3, c4));
    for (int64_t i = 0; i < n_tok * k; ++i) {
        const int64_t e = ids[i];
        if (e >= 0 && e < d.n_expert) d.job_of[(size_t) e] = -1;
    }
    d.multi_misses += njobs;
    ++d.layers;
    d.experts += n_tok * k;
}

/// `Ops` for `hit_run`:
///   static constexpr int32_t kNotResident; Stream stream(void*); uint64_t blob_bytes(layer);
///   bool stage_hits(D&, Stream, size_t list_bytes) (zero `hit_out`, copy the slot and destination lists);
///   void launch_hits(D&, Stream) (the scaled quantizer, then the hit kernel); void record_hit_done(D&, Stream);
///   void poke(D&); bool hit_done_ready(D&); void combine(D&, Stream).
template <class D, class Ops>
inline void hit_run(D& d, void* stream, bool launch, const int32_t* ids, int64_t k, Ops& ops) {
    if (d.failed) return;
    auto cs = ops.stream(stream);

    if (launch) {
        d.decided = false;
        d.hit_pending = false;
        if (!d.hits_ready() || ids == nullptr || k <= 0) return;
        if ((int64_t) d.is_hit.size() < k) d.is_hit.resize((size_t) k);

        // ================================ THE DECISION, ONCE, ON THIS LAYER'S IDS ================================
        // Every routed expert is asked of the cache.  Resident -> the GPU computes it.  Not resident -> it is
        // admitted and filled if there is room (which makes it a hit on THIS call, because the fill and the
        // kernel are on one stream in that order), and otherwise it stays a miss for the CPU.
        d.n_hits = 0;
        for (int64_t i = 0; i < k; ++i) {
            const int64_t e = ids[i];
            d.is_hit[(size_t) i] = 0;
            if (e < 0 || e >= d.n_expert) continue;   // out of range: the pool refuses it, with a message
            int32_t slot = d.cache->slot_of(d.layers, e);
            if (slot == Ops::kNotResident) {
                const int32_t cand = d.cache->admit(d.layers, e);
                if (cand == Ops::kNotResident) {
                    ++d.cache_refused;
                    continue;
                }
                // `blob` is asked ONLY for an expert about to be filled, so the source's read counter stays a
                // count of distinct experts moved rather than of looks.
                const uint8_t* b = d.src->blob(d.layers, e);
                std::string ferr;
                if (b == nullptr || !d.cache->fill_slot(cand, b, cs, ferr, (int64_t) ops.blob_bytes(d.layers))) {
                    d.failed = true;
                    d.fail = "the expert cache could not fill a slot";
                    d.fail_layer = d.layers;
                    d.fail_expert = e;
                    return;
                }
                ++d.cache_admitted;
                slot = cand;
            } else {
                ++d.cache_hits;
            }
            d.is_hit[(size_t) i] = 1;
            d.h_slot[(size_t) d.n_hits] = slot;
            d.h_dst[(size_t) d.n_hits] = (int32_t) i;
            ++d.n_hits;
        }
        d.decided = true;
        if (d.n_hits <= 0) return;   // nothing resident yet: no GPU work, and nothing for `Combine` to add

        // `hit_out` is ZEROED rather than overwritten: the kernel writes only the rows this layer's hits own, so a
        // row that was a hit last layer and a miss this one would still hold last layer's expert and `add_inplace`
        // would sum it in.  Finite, plausible, wrong.
        if (!ops.stage_hits(d, cs, (size_t) d.n_hits * sizeof(int32_t))) {
            d.hit_fail = "the hit list could not be staged";
            d.failed = true;
            d.fail = d.hit_fail;
            return;
        }
        // The activation is quantized HERE rather than reused from `s.moe.x_q8_0`, which `post[l-1]` wrote from the
        // PREVIOUS layer's `mixed` - a stale activation produces a perfectly finite expert for the wrong input.
        // **R4.2h: THE SCALED QUANTIZER, SO A HIT REPRODUCES A MISS.**  The CPU pool quantizes this same activation
        // with `act_quant_q8_1` and multiplies by the fp32 `ActQ::scale`; the fp16-`d` quantizer measured 80 of 80
        // chunks differing by up to 4.761e-04 relative, so the scales are required here rather than optional.
        if (d.x_q8_0_hit_scale == nullptr) {
            d.failed = true;
            d.fail = "the hit path has no fp32 activation scales (R4.2h)";
            return;
        }
        ops.launch_hits(d, cs);
        d.hit_pending = true;
        if (d.hit_done != nullptr) ops.record_hit_done(d, cs);
        // The A/B arm: ONE driver entry here, and nothing else changes.  If the work was waiting for the host
        // to enter the driver, this is what lets it start while the pool runs.
        if (d.hit_poke && d.hit_done != nullptr) ops.poke(d);
        return;
    }

    // Combine: `parts += hit_out`, stream-ordered after the misses were copied into `parts`.
    if (!d.hit_pending) return;
    d.hit_pending = false;
    // Did the GPU get the hit work done while the CPU was in the pool?  This query is itself a driver entry, so it is
    // the LAST chance to observe a late start: a NOT-READY here means the work had not finished by the time the pool
    // returned, and with no poke in front of it that can only be because it began after.
    if (d.hit_done != nullptr) {
        if (ops.hit_done_ready(d)) ++d.hit_ready;
        else ++d.hit_late;
    }
    ops.combine(d, cs);
}

}  // namespace archi_own::expert_dispatch_b70
