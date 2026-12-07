// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/verify_driver_b70.hpp - the host side of a verify window (Phase 7-6, Track B3): the doorbell / flag
// protocol between the host and the captured window graph, the spin and poll waits that notice a dead graph, the
// per-layer "serve" tail every window loop ends with, the batch-graph LRU, and the init / batch-slot / pipelined-window
// host decisions (checks, env policy, row groups, the batch tail poll).  Header-only, no strata includes: the
// GPU stream / event calls come in through `WaitOps` (a value-copied function pointer + `void* ctx`).
#pragma once

#include "verify_planner_b70.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <immintrin.h>

namespace archi_own::verify_driver_b70 {

using Clock = std::chrono::steady_clock;

enum class StreamState { Pending, Done, Failed };

// The queue (a stream, or an event recorded behind the window) a wait asks whether the graph is still alive.
struct WaitOps {
    StreamState (*state)(void* ctx) = nullptr;
    const char* (*last_error)(void* ctx) = nullptr;
    void* ctx = nullptr;

    StreamState query() const { return state(ctx); }
    const char* error() const { return last_error != nullptr ? last_error(ctx) : ""; }
};

// -----------------------------------------------------------------------------
// 1. The doorbell and flag words (mapped host memory the graph's kernels poll)
// -----------------------------------------------------------------------------

// Flag B only rises: a host function of an earlier layer may run after a later layer already raised it directly.
inline void raise_flag(uint32_t* flag, uint32_t value) {
    uint32_t cur = __atomic_load_n(flag, __ATOMIC_SEQ_CST);
    while (cur < value && !__atomic_compare_exchange_n(flag, &cur, value, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {}
}

// A new window starts from zero.  `fence`: false where the caller orders the stores with its own later fence.
inline void reset_doorbells(uint32_t* seq, uint32_t* flag, uint32_t* flagA, uint32_t* flagB, bool fence = true) {
    *static_cast<volatile uint32_t*>(seq) = 0;
    *static_cast<volatile uint32_t*>(flag) = 0;
    *static_cast<volatile uint32_t*>(flagA) = 0;
    *static_cast<volatile uint32_t*>(flagB) = 0;
    if (fence) std::atomic_thread_fence(std::memory_order_seq_cst);
}

// The plan the GPU reads when the pool published none: no groups, no entries.
inline void write_empty_plan(int32_t* counts, int32_t* start, int32_t* start2) {
    counts[0] = 0;
    counts[1] = 0;
    counts[2] = 0;
    start[0] = 0;
    start2[0] = 0;
}

// The tail of every layer's service, after the pool ran: make the pool's writes visible, publish an empty plan if it
// published none, and raise the served flag the graph waits on.
inline void release_layer(int32_t* counts, int32_t* start, int32_t* start2, uint32_t* flagA, uint32_t* flagB,
                          uint32_t* flag, uint32_t want) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    _mm_sfence();
    if (*static_cast<volatile uint32_t*>(flagA) != want) {   // the pool did not publish a plan: an empty one
        write_empty_plan(counts, start, start2);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        *static_cast<volatile uint32_t*>(flagA) = want;
        raise_flag(flagB, want);
    }
    *static_cast<volatile uint32_t*>(flag) = want;
}

// The window is running but the host cannot serve it (a PLE gather failed): an empty plan and every flag raised let it
// finish before the error returns.
inline void abort_window(int32_t* counts, int32_t* start, int32_t* start2, uint32_t* flagA, uint32_t* flagB,
                         uint32_t* flag) {
    write_empty_plan(counts, start, start2);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    *static_cast<volatile uint32_t*>(flagA) = UINT32_MAX;
    raise_flag(flagB, UINT32_MAX);
    *static_cast<volatile uint32_t*>(flag) = UINT32_MAX;
}

// -----------------------------------------------------------------------------
// 2. Waits that notice a dead graph
// -----------------------------------------------------------------------------

inline std::string layer_msg(const char* prefix, int64_t layer, const char* tail) {
    return std::string(prefix) + ": layer " + std::to_string(layer) + tail;
}

// run() / run_slot_rows(): spin until the GPU rang `want`.  `a` is when the wait began; every 1024 spins, at most every
// 2 ms, the queue is asked whether the graph died or finished without ringing.  `prefix`: "verify" or "verify batch".
inline bool spin_wait_layer(volatile uint32_t* seq, uint32_t want, int64_t layer, const char* prefix,
                            Clock::time_point a, const WaitOps& ops, std::string& err) {
    auto last_flush = a;
    uint32_t spins = 0;
    while (*seq < want) {
        _mm_pause();
        if ((++spins & 1023u) != 0) continue;
        const auto now = Clock::now();
        if (now - last_flush > std::chrono::microseconds(2000)) {
            last_flush = now;
            const StreamState st = ops.query();
            if (st == StreamState::Failed) {
                err = layer_msg(prefix, layer, "") + ": " + ops.error();
                return false;
            }
            if (st == StreamState::Done && *seq < want) {
                err = layer_msg(prefix, layer, " never rang (graph finished)");
                return false;
            }
        }
        if (now - a > std::chrono::seconds(20)) {
            err = std::string(prefix) + ": timed out at layer " + std::to_string(layer);
            return false;
        }
    }
    return true;
}

// Pipelined service(): the doorbell has not rung (the caller saw *seq < want).  The dead-graph check runs if it is due.
// 0 = keep waiting, -1 = error in `err`.
inline int poll_layer_ms(volatile uint32_t* seq, uint32_t want, int64_t layer, double now_ms, double& flush_ms,
                         double since_ms, const WaitOps& ops, std::string& err) {
    if (now_ms - flush_ms > 2.0) {   // notice a dead graph, as run() does
        flush_ms = now_ms;
        const StreamState st = ops.query();
        if (st == StreamState::Failed) {
            err = layer_msg("verify", layer, "") + ": " + ops.error();
            return -1;
        }
        if (st == StreamState::Done && *seq < want) {
            err = layer_msg("verify", layer, " never rang (graph finished)");
            return -1;
        }
    }
    if (now_ms - since_ms > 20000.0) {
        err = "verify: timed out at layer " + std::to_string(layer);
        return -1;
    }
    return 0;
}

// batch_poll(): the doorbell has not rung (the caller saw *seq < want); the dead-graph check and the timeout run only
// after 2 ms without progress.  0 = keep waiting, -1 = error in `err`.
inline int poll_layer_batch(volatile uint32_t* seq, uint32_t want, int64_t layer, Clock::time_point now,
                            Clock::time_point last_progress, const WaitOps& ops, std::string& err) {
    if (now - last_progress > std::chrono::milliseconds(2)) {
        const StreamState st = ops.query();
        if (st == StreamState::Failed) {
            err = layer_msg("verify batch", layer, "") + ": " + ops.error();
            return -1;
        }
        if (st == StreamState::Done && *seq < want) {
            err = layer_msg("verify batch", layer, " never rang (graph finished)");
            return -1;
        }
        if (now - last_progress > std::chrono::seconds(20)) {
            err = "verify batch: timed out at layer " + std::to_string(layer);
            return -1;
        }
    }
    return 0;
}

// The previous commit's graph must have run before its words (h_commit_) are rewritten: spin on its event.
inline bool spin_event_done(const WaitOps& ops, const char* failed_prefix, std::string& err) {
    StreamState st;
    while ((st = ops.query()) == StreamState::Pending) _mm_pause();
    if (st == StreamState::Failed) {
        err = std::string(failed_prefix) + ops.error();
        return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// 3. Batch-graph LRU (--batch-mtp with a graph limit)
// -----------------------------------------------------------------------------

// The captured layout used least recently (an unrecorded layout counts as never used).
template <class Map, class UsedMap>
inline typename Map::iterator lru_oldest(Map& layouts, const UsedMap& used) {
    auto old = layouts.begin();
    uint64_t oldest = UINT64_MAX;
    for (auto it = layouts.begin(); it != layouts.end(); ++it) {
        const auto u = used.find(it->first);
        const uint64_t stamp = u == used.end() ? 0 : u->second;
        if (stamp < oldest) { oldest = stamp; old = it; }
    }
    return old;
}

// -----------------------------------------------------------------------------
// 4. Verifier::init - the checks and the env policy
// -----------------------------------------------------------------------------

inline bool init_check_window(int max_t, int verify_max_t, int cpu_max_t, std::string& err) {
    if (max_t < 2 || max_t > verify_max_t || max_t > cpu_max_t) {
        err = "verify: the window must hold 2.." + std::to_string(verify_max_t) + " tokens";
        return false;
    }
    return true;
}

inline bool init_check_expert_tier(bool has_tier, std::string& err) {
    if (has_tier) return true;
    err = "verify: needs the profile-filled VRAM expert tier (--expert-profile and --expert-cache); with "
          "--expert-cache auto, no VRAM was left for it - the 'no VRAM is left for the expert cache' line above "
          "says how much is short and what makes room (a smaller --max-context, --kv q4_0, setup --draft-vocab en, "
          "images on the CPU)";
    return false;
}

// `le` < 0 means "to the last layer"; a stage after the first needs the previous stage's hand-off, one before the last
// needs a buffer to hand off into.
inline bool init_check_stage(int64_t lb, int64_t& le, int64_t n_layers, bool has_in, bool has_out, std::string& err) {
    if (le < 0) le = n_layers;
    if (lb < 0 || lb >= le || le > n_layers || (lb > 0 && !has_in) || (le < n_layers && !has_out)) {
        err = "verify: the stage's layer range or its hand-off buffers are wrong";
        return false;
    }
    return true;
}

// An env switch: `unset` when the variable is absent, else its integer value != 0.
inline bool env_flag(const char* v, bool unset) { return v != nullptr ? std::strtol(v, nullptr, 10) != 0 : unset; }

// -----------------------------------------------------------------------------
// 5. Batch slots (--batch-mtp)
// -----------------------------------------------------------------------------

template <class Slots>
inline bool init_slots_check(const Slots& slots, bool inited, bool segmented, int64_t max_cells, std::string& err) {
    if (!inited) { err = "verify: init_slots before init"; return false; }
    if (segmented) { err = "verify: batch windows need a GPU whose running kernels see the host's writes"; return false; }
    if (slots.empty()) {
        err = "verify: init_slots needs at least one session";
        return false;
    }
    for (const auto* x : slots)
        if (x == nullptr || x->max_cells != max_cells) {
            err = "verify: a slot's session is not carved like the verifier's own (context)";
            return false;
        }
    return true;
}

// rows[t] = base + t (at most the 8 rows a batch window holds)
inline void fill_slot_rows(int* rows, int S, int base) {
    for (int t = 0; t < S && t < 8; ++t) rows[t] = base + t;
}

inline std::string format_row_list(const int* rows, int S) {
    std::string list;
    for (int t = 0; t < S; ++t) list += (t ? "," : "") + std::to_string(rows[t]);
    return list;
}

// f(first, end) for each run of consecutive rows that belong to one slot
template <class F>
inline void for_each_row_group(const int* rows, int S, F&& f) {
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && rows[t] == rows[first]) ++t;
        f(first, t);
    }
}

// batch_launch(): the commit follows the window at once, every row kept: each row's slot takes its token into the hash
template <class Slots>
inline void advance_slot_ple_prev(Slots& slots, const int* rows, int S, const int32_t* tokens) {
    for (int t = 0; t < S; ++t) {
        auto& sx = *slots[(size_t) rows[t]];
        sx.ple_prev[0] = sx.ple_prev[1];
        sx.ple_prev[1] = tokens[t];
    }
}

// commit_slot_prefixes(): each slot takes the first keep[slot] tokens of its group of rows into the hash
template <class Slots>
inline void advance_slot_ple_prev_groups(Slots& slots, const int* rows, int S, const int* keep, const int32_t* tokens) {
    for_each_row_group(rows, S, [&](int first, int) {
        auto& sx = *slots[(size_t) rows[first]];
        for (int u = first; u < first + keep[rows[first]]; ++u) {
            sx.ple_prev[0] = sx.ple_prev[1];
            sx.ple_prev[1] = tokens[u];
        }
    });
}

// --batch-mtp with a graph limit: bring `key`'s layout in, evicting the least recently used one when the limit is
// reached.  `sync()` must drain the queue first (false: the caller reports it); `destroy(graph)` frees a graph;
// `note(layouts, limit)` says an eviction happened.  limit == 0 keeps every layout.
template <class Map, class UsedMap, class SyncFn, class DestroyFn, class NoteFn>
inline bool admit_batch_layout(Map& exec, Map& commit, UsedMap& used, uint64_t& tick, size_t limit,
                               const typename Map::key_type& key, SyncFn&& sync, DestroyFn&& destroy, NoteFn&& note) {
    if (limit == 0) return true;
    if (exec.find(key) == exec.end() && exec.size() >= limit) {
        if (!sync()) return false;
        auto old = lru_oldest(exec, used);
        const typename Map::key_type old_key = old->first;
        note(exec.size(), limit);
        if (old->second) destroy(old->second);
        exec.erase(old);
        used.erase(old_key);
        const auto commit_old = commit.find(old_key);
        if (commit_old != commit.end()) {
            if (commit_old->second) destroy(commit_old->second);
            commit.erase(commit_old);
        }
    }
    used[key] = ++tick;
    return true;
}

// batch_poll(), every layer served: 1 = the window and its copies finished, 0 = still running, -1 = failed or stuck
// for 20 s (`err` set).
inline int poll_batch_tail(StreamState st, Clock::time_point now, Clock::time_point last_progress,
                           const char* last_error, std::string& err) {
    if (st == StreamState::Failed) {
        err = std::string("verify batch: the window's commit: ") + last_error;
        return -1;
    }
    if (st != StreamState::Pending) return 1;
    if (now - last_progress > std::chrono::seconds(20)) {
        err = "verify batch: the window's commit did not finish";
        return -1;
    }
    return 0;
}

// -----------------------------------------------------------------------------
// 6. Pipelined windows / debug
// -----------------------------------------------------------------------------

// pl_launch(): the window prestage() staged is this one (same size, position, tokens, and PLE hash state)
inline bool prestaged_matches(bool prestaged, int last_t, int T, int64_t last_pos0, int64_t pos0,
                              const int32_t* last_tokens, const int32_t* tokens, bool ple_active,
                              const int32_t pl_prev[2], const int32_t ss_prev[2]) {
    bool staged = prestaged && last_t == T && last_pos0 == pos0;
    for (int t = 0; staged && t < T; ++t) staged = last_tokens[t] == tokens[t];
    if (staged && ple_active) staged = pl_prev[0] == ss_prev[0] && pl_prev[1] == ss_prev[1];
    return staged;
}

// STRATA_DBG_NAN: the first window whose head has a non-finite logit says where (`reported`: said once)
inline void report_first_nonfinite(const float* logits, int T, int64_t n_vocab, int64_t pos0, const int32_t* out,
                                   bool& reported) {
    for (int t = 0; t < T && !reported; ++t) {
        int64_t bad = 0;
        for (int64_t v = 0; v < n_vocab; ++v) bad += !std::isfinite(logits[(size_t) t * n_vocab + v]);
        if (bad) {
            reported = true;
            std::fprintf(stderr, "architec dbg: verify window at position %lld, row %d: %lld of %lld logits non-finite "
                                 "(token out %d)\n", (long long) pos0, t, (long long) bad, (long long) n_vocab, out[t]);
        }
    }
}

}  // namespace archi_own::verify_driver_b70
