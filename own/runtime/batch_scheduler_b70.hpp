// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/batch_scheduler_b70.hpp - ArcHitecture M7-4 (B3): the prompt path's slot loan, the VRAM command's resize
// plan, and the --batch slot scheduler, taken out of src/program/generate.cpp.  Header only, C++20, no GPU, no strata/
// include.
//
//   * lend_*            how many cache slots a chunk of c tokens borrows (lend_slots_for / lend_bytes_for), which chunk
//                       --prefill auto takes (auto_slots / plan_lend), and whether a chunk above 8192 fits the host's RAM
//                       (plan_big_chunk).  The integer formulas are the original's, expression for expression.
//   * relend_plan       the prompt path's loan after the cache was resized
//   * plan_vram / evict_above / plan_regrow   the VRAM command's resize decision, the experts a shrink evicts, and the
//                       order a grow puts them back
//   * BatchRowPicker    which slots a batch window carries, with the --batch-mtp rotation (the old `static next_slot`)
//   * decide_keep / finish_reason             what a window keeps of a slot's proposal, and why a slot's reply ends
//   * StagePoller       one host thread per stage that polls its window (--batch-cpu-split)
//   * PipeScheduler     the --batch-groups pipeline: PGroup, the turn's poll / hand-on / start rules (pump)
//
// Every engine effect goes through a table of function pointers + one `void* ctx`, copied by value.  No mutable static
// state; the one `static size_t` the original kept inside batch_step is BatchRowPicker's member.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace archi_own::batch_sched_b70 {

// ---- the prompt path's loan ---------------------------------------------------------------------------------------------

/// The slots a prompt path needing `need` bytes of buffers borrows from a cache of `slots` slots and `bytes` bytes.
/// `slot_offsets` null: equal slots of `blob` bytes (the byte count rounded up); else sized slots: slots are taken from
/// the end until they hold `need`.
inline int64_t lend_slots_for(uint64_t need, int64_t blob, int64_t slots, int64_t bytes, const uint64_t* slot_offsets) {
    int64_t k = (int64_t) ((need + (uint64_t) blob - 1) / (uint64_t) blob);
    if (slot_offsets != nullptr) {
        k = 0;
        while (k < slots && (uint64_t) (bytes - (int64_t) slot_offsets[slots - k]) < need) ++k;
    }
    return k;
}

/// The bytes the slots from `first` to the end hold.
inline uint64_t lend_bytes_for(int64_t first, int64_t blob, int64_t slots, int64_t bytes, const uint64_t* slot_offsets) {
    return slot_offsets != nullptr ? (uint64_t) (bytes - (int64_t) slot_offsets[first]) : (uint64_t) (slots - first) * (uint64_t) blob;
}

/// A chunk that borrows `k` slots fits a cache of `slots` when 128 stay; with `pct` >= 0 also when the loan is at most
/// that share of them.
inline bool lend_fits(int64_t k, int64_t slots, int64_t pct) {
    return k + 128 <= slots && (pct < 0 || k * 100 <= pct * slots);
}

/// The loan percentage: STRATA_PREFILL_LEND_PCT when given (`env_pct`, null: not set), else 90 when the copies are DMA
/// from pinned RAM (pinned share >= 0.9), 85 when host copies are the limit.
inline int64_t lend_pct(const char* env_pct, double pinned_share) {
    return env_pct ? (int64_t) std::strtol(env_pct, nullptr, 10) : (int64_t) (pinned_share >= 0.9 ? 90 : 85);
}

/// The engine's side of the loan rules.
struct LendOps {
    void* ctx = nullptr;
    int64_t (*lend_slots)(void* ctx, int64_t chunk) = nullptr;               ///< the main cache's loan for a chunk
    int64_t (*main_slots)(void* ctx) = nullptr;                              ///< the main cache's slot count
    bool (*stages_fit)(void* ctx, int64_t chunk, int64_t pct) = nullptr;     ///< every later stage lends the chunk (pct < 0: no share cap)
    void (*set_group_cap)(void* ctx, bool cap) = nullptr;
    void (*set_ring_override)(void* ctx, int ring) = nullptr;
    bool (*big_chunk_fits)(void* ctx, int64_t chunk) = nullptr;              ///< RAM allows a chunk above 8192
};

/// --prefill auto: the slots a chunk of c tokens borrows, 0 when it does not fit.  The tiers: the default ring, the
/// 96-slot ring, then both again with the int8 products' group scratch sized for one group's rows.
inline int64_t auto_slots(const LendOps& ops, int64_t pct, int64_t c) {
    for (const bool cap : {false, true}) {
        ops.set_group_cap(ops.ctx, cap);
        ops.set_ring_override(ops.ctx, 0);
        if (const int64_t k = ops.lend_slots(ops.ctx, c); lend_fits(k, ops.main_slots(ops.ctx), pct) && ops.stages_fit(ops.ctx, c, pct))
            return k;
        ops.set_ring_override(ops.ctx, 96);
        if (const int64_t k = ops.lend_slots(ops.ctx, c); lend_fits(k, ops.main_slots(ops.ctx), pct) && ops.stages_fit(ops.ctx, c, pct))
            return k;
    }
    ops.set_ring_override(ops.ctx, 0);
    ops.set_group_cap(ops.ctx, false);
    return (int64_t) 0;
}

struct PlanLendConfig {
    bool prefill_auto = false;
    int64_t max_context = 0;
    int64_t auto_max = 32768;   ///< STRATA_PREFILL_AUTO_MAX
    int64_t pct = 85;           ///< lend_pct()
};

/// The prompt path's chunk and the slots it borrows for its buffers: the requested chunk halved until it fits, or with
/// --prefill auto the largest of the auto chunks whose buffers take at most `pct` % of the slots.  `chunk` is set to
/// the chunk chosen; 0 = none fits.
inline int64_t plan_lend(const LendOps& ops, const PlanLendConfig& cfg, int64_t& chunk) {
    static constexpr int64_t kAutoChunks[] = {32768, 16384, 8192, 6144, 4096, 3072, 2048, 1024, 512, 256};
    if (cfg.prefill_auto) {
        for (const int64_t c : kAutoChunks) {
            if (c > cfg.auto_max || (c > 8192 && c > cfg.max_context)) continue;
            if (c > 8192 && !ops.big_chunk_fits(ops.ctx, c)) continue;
            if (const int64_t k = auto_slots(ops, cfg.pct, c); k > 0) { chunk = c; return k; }
        }
        return 0;
    }
    for (int64_t c = chunk; c >= 256; c /= 2) {
        const int64_t k = ops.lend_slots(ops.ctx, c);
        if (lend_fits(k, ops.main_slots(ops.ctx), -1) && ops.stages_fit(ops.ctx, c, -1)) { chunk = c; return k; }
    }
    return 0;
}

struct BigChunkInput {
    bool force = false;              ///< STRATA_BIG_CHUNK=1
    bool arena_source = false;       ///< the experts are in the arena (it holds them all already): nothing to check
    bool have_memory = false;        ///< the host's available memory was read
    uint64_t available = 0;
    int64_t lend_c = 0, lend_8192 = 0;   ///< the loan of the chunk, and of 8192
    uint64_t max_blob = 0, total = 0, cached = 0;
    bool resident_mode = false;      ///< --resident-experts / --resident-gib
    bool complement_ready = false;
    uint64_t resident_bytes = 0;
};

struct BigChunkResult {
    bool fits = true;
    uint64_t extra = 0, pin = 0;   ///< the extra RAM of the bigger loan, and the resident copy to come (for the log line)
};

/// #2090: a chunk above 8192 lends about twice the slots, each read from the RAM side during the read: it is taken only
/// when the available RAM covers the extra loan, the resident copy to come, and 6 GiB.
inline BigChunkResult plan_big_chunk(const BigChunkInput& in) {
    BigChunkResult r;
    if (in.force || in.arena_source || !in.have_memory || in.available == 0) return r;
    r.extra = (uint64_t) std::max<int64_t>(0, in.lend_c - in.lend_8192) * in.max_blob;
    if (in.resident_mode) {
        r.pin = (in.total > in.cached ? in.total - in.cached : 0) + (uint64_t) std::max<int64_t>(0, in.lend_8192) * in.max_blob;
        if (in.complement_ready) r.pin = r.pin > in.resident_bytes ? r.pin - in.resident_bytes : 0;
    }
    r.fits = in.available >= r.pin + r.extra + (6ull << 30);
    return r;
}

struct RelendPlan {
    int64_t chunk = 0;
    int32_t lend_first = 0;
};

/// The prompt path's loan after the cache was resized: the chunk halved (to a multiple of 256, at least 256) until its
/// loan leaves 128 of the `live` slots, and the first slot of the loan.
inline RelendPlan relend_plan(int64_t chunk_full, int64_t live, int64_t (*lend_slots)(void* ctx, int64_t chunk), void* ctx) {
    auto fits = [&](int64_t c) { const int64_t k = lend_slots(ctx, c); return k > 0 && k + 128 <= live; };
    int64_t c = chunk_full;
    while (c > 256 && !fits(c)) c = std::max<int64_t>(256, c / 2 / 256 * 256);
    RelendPlan p;
    p.chunk = c;
    p.lend_first = (int32_t) std::max<int64_t>(0, live - lend_slots(ctx, c));
    return p;
}

// ---- the VRAM command ---------------------------------------------------------------------------------------------------

enum class VramAction { None, Shrink, Grow };

struct VramPlan {
    VramAction action = VramAction::None;
    int64_t target = 0;   ///< Shrink: the bytes the cache keeps; Grow: the bytes it maps
    int64_t floor_b = 0;
    std::string note;
};

/// What stays at least: the prompt path's smallest loan (256 tokens) and the 128 slots it must leave.
inline int64_t vram_floor_slots(int64_t full_slots, bool lend_active, int64_t lend_slots_256) {
    return std::min<int64_t>(full_slots, 128 + (lend_active ? lend_slots_256 : 0));
}

/// Shrinks until `want_free` bytes are free (never below `floor_b`, the bytes of the floor slots), or grows back towards
/// the full size when more is free.
inline VramPlan plan_vram(int64_t free_b, int64_t want_free, int64_t mapped, int64_t full_bytes, int64_t floor_b) {
    VramPlan p;
    p.floor_b = floor_b;
    if (free_b < want_free) {
        int64_t keep = mapped - (want_free - free_b);
        if (keep < floor_b) {
            keep = floor_b;
            p.note = " (the cache keeps its smallest size: the prompt path's buffers)";
        }
        p.action = VramAction::Shrink;
        p.target = keep;
    } else if (mapped < full_bytes) {
        p.action = VramAction::Grow;
        p.target = mapped + (free_b - want_free);
    }
    return p;
}

/// After a shrink: every resident expert whose slot is at or beyond `live` becomes a CPU miss; (index, slot) is kept.
inline void evict_above(std::vector<int32_t>& host_res, int64_t live, std::vector<std::pair<int32_t, int32_t>>& evicted) {
    for (size_t i = 0; i < host_res.size(); ++i)
        if (host_res[i] >= live) {
            evicted.emplace_back((int32_t) i, host_res[i]);
            host_res[i] = -1;   // strata::core::kNotResident
        }
}

/// The expert a regrown slot takes: the evicted one, or - when the adaptive tier brought it back already - the layer's
/// most-routed missing expert (first of equals).  -1: none.
inline int64_t regrow_pick(const std::vector<int32_t>& host_res, const std::vector<float>& usage, int64_t n_expert, int64_t i) {
    const int64_t layer = i / n_expert;
    int64_t pick = i;
    if (host_res[(size_t) i] >= 0) {
        pick = -1;
        float best = -1.0f;
        for (int64_t ex = 0; ex < n_expert; ++ex) {
            const size_t j = (size_t) (layer * n_expert + ex);
            if (host_res[j] >= 0) continue;
            const float u = usage.empty() ? 0.0f : usage[j];
            if (u > best) { best = u; pick = (int64_t) j; }
        }
    }
    return pick;
}

struct RegrowOps {
    void* ctx = nullptr;
    /// Queues the slot's refill with the expert at residency index `pick`; false: failed (the caller reports).
    bool (*fill)(void* ctx, int64_t layer, int64_t pick, int32_t slot) = nullptr;
};

/// A grow put `live` slots back: each evicted (index, slot) below it is refilled in order (slots still beyond `live` stay
/// evicted).  False when a refill failed (`evicted` is then unchanged).
inline bool plan_regrow(const RegrowOps& ops, std::vector<int32_t>& host_res, const std::vector<float>& usage,
                        int64_t n_expert, int64_t live, std::vector<std::pair<int32_t, int32_t>>& evicted) {
    std::vector<std::pair<int32_t, int32_t>> keep_out;
    for (const auto& [i, slot] : evicted) {
        if (slot >= live) { keep_out.emplace_back(i, slot); continue; }
        const int64_t pick = regrow_pick(host_res, usage, n_expert, i);
        if (pick < 0) continue;
        if (!ops.fill(ops.ctx, i / n_expert, pick, slot)) return false;
        host_res[(size_t) pick] = slot;
    }
    evicted.swap(keep_out);
    return true;
}

// ---- the batch windows ---------------------------------------------------------------------------------------------------

struct RowSelect {
    int S = 0;           ///< rows in the window
    int A = 0;           ///< active slots in it
    bool ok = true;      ///< false: --batch-mtp and a live slot has no draft
};

/// Chooses the slots of one batch window: --batch-mtp gives each slot two rows (its token and its proposal) and rotates
/// the slots when more are active than a window holds.  `Slots` is a vector of slot-likes with active, x, p, draft_ready
/// and draft[0].  rows/tok/pos hold `max_rows`; first/active hold the window's slots.
class BatchRowPicker {
public:
    template <class Slots>
    RowSelect select(const Slots& bs, bool mtp, int max_rows, int* rows, int32_t* tok, int64_t* pos, int* first, int* active) {
        RowSelect r;
        const int per = mtp ? 2 : 1;
        for (size_t offset = 0; offset < bs.size() && r.S + per <= max_rows; ++offset) {
            const int b = mtp ? (int) ((next_slot_ + offset) % bs.size()) : (int) offset;
            if (!bs[(size_t) b].active) continue;
            first[r.A] = r.S;
            active[r.A++] = b;
            rows[r.S] = b;
            tok[r.S] = bs[(size_t) b].x;
            pos[r.S] = bs[(size_t) b].p;
            ++r.S;
            if (mtp) {
                if (!bs[(size_t) b].draft_ready) { r.ok = false; return r; }
                rows[r.S] = b;
                tok[r.S] = bs[(size_t) b].draft[0];
                pos[r.S] = bs[(size_t) b].p + 1;
                ++r.S;
            }
        }
        if (mtp && r.A > 0) next_slot_ = ((size_t) active[r.A - 1] + 1) % bs.size();
        return r;
    }
    size_t next_slot() const { return next_slot_; }

private:
    size_t next_slot_ = 0;
};

/// --batch-mtp: a proposal is kept (2 rows) when the target picked it and there is room to emit both tokens; else 1.
inline int decide_keep(bool mtp, int32_t picked, int32_t proposal, bool eos, bool stop, int64_t produced, int64_t max_new,
                       int64_t p, int64_t max_context) {
    return mtp && picked == proposal && !eos && !stop && produced + 2 <= max_new && p + 3 <= max_context ? 2 : 1;
}

/// Why a slot's reply ends after a token, or null when it goes on (a pipelined group's slot).
inline const char* finish_reason(bool eos, bool stop, int64_t produced, int64_t max_new, int64_t p, int64_t max_context) {
    return eos ? "stop" : stop ? "cancel" : produced >= max_new ? "length" : p + 2 > max_context ? "length" : nullptr;
}

// ---- --batch-cpu-split: a host thread per stage ----------------------------------------------------------------------------

/// One stage's thread: after trigger() it calls `poll` (0 = still running) every 20 us until it answers, then publishes
/// the answer in `result` (0 running, 1 done, -1 failed, 2 idle).  The destructor ends and joins the thread.
class StagePoller {
public:
    using PollFn = int (*)(void* ctx, std::string& err);
    StagePoller() = default;
    StagePoller(const StagePoller&) = delete;
    StagePoller& operator=(const StagePoller&) = delete;
    ~StagePoller() { stop(); }

    void start(PollFn fn, void* ctx) {
        th_ = std::thread([this, fn, ctx] {
            for (;;) {
                {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait(lk, [this] { return go_ || quit_; });
                    if (quit_) return;
                    go_ = false;
                }
                int rr;
                while ((rr = fn(ctx, err_)) == 0) std::this_thread::sleep_for(std::chrono::microseconds(20));
                result.store(rr);
            }
        });
    }
    void trigger() {
        result.store(0);
        { std::lock_guard<std::mutex> lk(mu_); go_ = true; }
        cv_.notify_one();
    }
    void stop() {
        { std::lock_guard<std::mutex> lk(mu_); quit_ = true; }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
    }
    const std::string& error() const { return err_; }

    std::atomic<int> result{2};   // 0 running, 1 done, -1 failed, 2 idle

private:
    std::thread th_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool go_ = false, quit_ = false;
    std::string err_;
};

// ---- --batch-groups: the pipelined slot groups --------------------------------------------------------------------------

constexpr int kPipeMaxRows = 8;   // a group's window rows at most: strata::kernels::kVerifyMaxT (generate.cpp static_asserts it)

struct PGroup {
    bool inflight = false;
    int stage = 0;                  ///< the stage it runs on or waits for
    int32_t tok[kPipeMaxRows] = {};
    int64_t pos[kPipeMaxRows] = {};
    int64_t since = 0;              ///< the turn it started waiting (the longest waiting goes first)
    int S = 0;                      ///< slots in its window: up to its last active one (idle ones cost rows)
};

struct PipeOps {
    void* ctx = nullptr;
    /// Every turn, first: `any_inflight` (the host starts its timing when it is idle and no window has run).
    void (*turn_begin)(void* ctx, bool any_inflight) = nullptr;
    /// Stage k's window: 0 still running, 1 done, -1 failed (err filled).
    int (*poll)(void* ctx, int k, std::string& err) = nullptr;
    /// The last stage finished group gi: the host emits the tokens of its `S` slots and ends their replies.
    void (*group_done)(void* ctx, int gi, int S) = nullptr;
    bool (*slot_active)(void* ctx, int b) = nullptr;   ///< batch slot b is active
    /// A group is about to start on stage 0: fill G.tok / G.pos from its slots (idle ones pad), clear the failure flag and land
    /// the pending swaps.
    void (*group_prepare)(void* ctx, int gi, PGroup& G) = nullptr;
    bool (*launch)(void* ctx, int k, int gi, const PGroup& G, std::string& err) = nullptr;   ///< false: failed (err filled)
    void (*launched)(void* ctx, int k) = nullptr;       ///< wake stage k's thread (--batch-cpu-split)
    void (*report_error)(void* ctx, const std::string& message) = nullptr;   ///< writes the ERR line
    bool (*pool_failed)(void* ctx, std::string& message) = nullptr;           ///< a stage's expert pool failed
    void (*turn_end)(void* ctx, bool no_inflight) = nullptr;                  ///< last: the host's all-idle timing line
};

/// The turn rules of the pipeline: serve every running stage, hand finished groups on, start what can start (the longest
/// waiting group on stages > 0, round-robin on stage 0).
class PipeScheduler {
public:
    PipeScheduler() = default;
    PipeScheduler(int n_pipe, int groups, int group_size, const PipeOps& ops) { configure(n_pipe, groups, group_size, ops); }

    void configure(int n_pipe, int groups, int group_size, const PipeOps& ops) {
        n_pipe_ = n_pipe;
        gs_ = group_size;
        ops_ = ops;   // by value
        pg_.assign((size_t) std::max(groups, 0), PGroup{});
        stage_group_.assign((size_t) std::max(n_pipe, 0), -1);
        tick_ = 0;
        rr_ = 0;
    }

    bool inflight() const {
        for (const PGroup& x : pg_) if (x.inflight) return true;
        return false;
    }
    int groups() const { return (int) pg_.size(); }
    int group_size() const { return gs_; }
    int64_t tick() const { return tick_; }

    bool group_active(int gi) const {
        for (int t = 0; t < gs_; ++t) if (ops_.slot_active(ops_.ctx, gi * gs_ + t)) return true;
        return false;
    }

    /// One turn.  False: the engine ends (the ERR line has been written through ops).
    bool pump(bool may_start) {
        ++tick_;
        if (ops_.turn_begin != nullptr) ops_.turn_begin(ops_.ctx, inflight());
        std::string err;
        for (int k = 0; k < n_pipe_; ++k) {
            const int gi = stage_group_[(size_t) k];
            if (gi < 0) continue;
            const int r = ops_.poll(ops_.ctx, k, err);
            if (r < 0) { ops_.report_error(ops_.ctx, err); return false; }
            if (r == 0) continue;
            stage_group_[(size_t) k] = -1;
            PGroup& G = pg_[(size_t) gi];
            if (k + 1 < n_pipe_) { G.stage = k + 1; G.since = tick_; continue; }
            ops_.group_done(ops_.ctx, gi, G.S);   // the last stage: the group's picks
            G.inflight = false;
        }
        // start waiting groups on free stages, the longest waiting first; a new step on stage 0 round-robin
        for (int k = n_pipe_ - 1; k >= 0; --k) {
            if (stage_group_[(size_t) k] >= 0) continue;
            int pick = -1;
            if (k > 0) {
                for (int gi = 0; gi < (int) pg_.size(); ++gi)
                    if (pg_[(size_t) gi].inflight && pg_[(size_t) gi].stage == k &&
                        (pick < 0 || pg_[(size_t) gi].since < pg_[(size_t) pick].since))
                        pick = gi;
                if (pick < 0) continue;
            } else {
                if (!may_start) continue;
                for (int j = 0; j < (int) pg_.size() && pick < 0; ++j) {
                    const int gi = (int) ((rr_ + j) % (int64_t) pg_.size());
                    if (!pg_[(size_t) gi].inflight && group_active(gi)) pick = gi;
                }
                if (pick < 0) continue;
                rr_ = pick + 1;
                PGroup& G = pg_[(size_t) pick];
                G.S = 0;
                for (int t = 0; t < gs_; ++t) if (ops_.slot_active(ops_.ctx, pick * gs_ + t)) G.S = t + 1;
                ops_.group_prepare(ops_.ctx, pick, G);
                G.inflight = true;
                G.stage = 0;
            }
            PGroup& G = pg_[(size_t) pick];
            if (!ops_.launch(ops_.ctx, k, pick, G, err)) { ops_.report_error(ops_.ctx, err); return false; }
            stage_group_[(size_t) k] = pick;
            if (ops_.launched != nullptr) ops_.launched(ops_.ctx, k);
        }
        std::string fail;
        if (ops_.pool_failed != nullptr && ops_.pool_failed(ops_.ctx, fail)) { ops_.report_error(ops_.ctx, fail); return false; }
        if (ops_.turn_end != nullptr) ops_.turn_end(ops_.ctx, !inflight());
        return true;
    }

    /// Finishes every group in flight (a request reads its prompt through every stage).  False: a turn failed.
    bool drain() {
        while (inflight())
            if (!pump(false)) return false;
        return true;
    }

private:
    int n_pipe_ = 0, gs_ = 1;
    PipeOps ops_;
    std::vector<PGroup> pg_;
    std::vector<int> stage_group_;
    int64_t tick_ = 0, rr_ = 0;
};

}  // namespace archi_own::batch_sched_b70
