// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
#pragma once

#include <chrono>
#include "runtime/env_b70.hpp"
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace archi_own::verify_lifecycle_b70 {

inline constexpr std::size_t kRouteResidentStatCounters = 8;

// Lightweight metadata struct preparing Phase 14 decode structural optimization hooks (zero runtime overhead).
struct Phase14DecodeHooks {
    bool enable_graph_batch_cache = true;
    bool enable_async_commit = false;
    int max_window_t = 0;
};

constexpr bool resolve_commit_async(const Phase14DecodeHooks& hooks, bool sync_override) noexcept {
    return hooks.enable_async_commit && !sync_override;
}

constexpr bool window_within_phase14_cap(const Phase14DecodeHooks& hooks, int t) noexcept {
    return t >= 1 && (hooks.max_window_t <= 0 || t <= hooks.max_window_t);
}

// Phase 14 D6 (ARCHI_M14_HOOKS, cached, default on unless "0"): whether the engine routes its decode-structure choices
// through Phase14DecodeHooks.  Off: the legacy bare flags decide (identical behaviour either way).
inline bool phase14_hooks_enabled() {
    static const bool on = [] {
        const char* v = archi::env::get("ARCHI_M14_HOOKS");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
}

// The process-wide hooks the Verifier reads (verify.hpp is outside this phase's file set, so the state lives here rather
// than in a member): Verifier::set_commit_async stores into enable_async_commit; Verifier::commit resolves it.
inline Phase14DecodeHooks& phase14_hooks() {
    static Phase14DecodeHooks hooks;
    return hooks;
}

namespace detail {

struct NoopScopeGuard {};

template <class Ops>
auto make_device_guard(const Ops& ops, int dev) {
    if constexpr (requires { ops.on_device(dev); }) {
        return ops.on_device(dev);
    } else {
        return NoopScopeGuard{};
    }
}

template <class Ops>
auto make_device_guard(const Ops& ops) {
    if constexpr (requires { ops.on_device(); }) {
        return ops.on_device();
    } else {
        return NoopScopeGuard{};
    }
}

inline double ms_since(std::chrono::steady_clock::time_point t0) noexcept {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

inline std::string to_error_string(const char* s) {
    return s != nullptr ? std::string(s) : std::string();
}

inline std::string to_error_string(const std::string& s) {
    return s;
}

}  // namespace detail

// Per-GPU residency-biased routing statistics state (allocated once per device outside graph capture).
struct RouteResidentState {
    float margin = 0.0f;
    int rank_lo = 6;
    int rank_hi = 9;
    std::mutex mu;
    std::map<int, unsigned long long*> blocks;
    bool atexit_registered = false;
};

inline std::string format_route_resident_stats(
    const unsigned long long totals[kRouteResidentStatCounters],
    float margin,
    int rank_lo,
    int rank_hi) {
    char buf[256];
    const double pct = totals[0] > 0
        ? (100.0 * static_cast<double>(totals[1]) / static_cast<double>(totals[0]))
        : 0.0;
    std::snprintf(
        buf, sizeof(buf),
        "route_resident (margin=%.3f ranks=%d-%d): calls=%llu swaps=%llu (%.2f%%) "
        "extra=[%llu,%llu,%llu,%llu,%llu,%llu]\n",
        static_cast<double>(margin), rank_lo, rank_hi,
        totals[0], totals[1], pct,
        totals[2], totals[3], totals[4], totals[5], totals[6], totals[7]);
    return std::string(buf);
}

// Ops requirements for route_resident_stats_on:
//   - bool alloc_device(unsigned long long** ptr, std::size_t bytes) const
//   - bool memset_zero(unsigned long long* ptr, std::size_t bytes) const
//   - void free_device(unsigned long long* ptr) const
// Optional Ops hooks:
//   - auto on_device(int dev) const
//   - std::string / const char* last_error() const
//   - void log_error(const std::string& msg) const
//   - void register_atexit() const
template <class Ops>
unsigned long long* route_resident_stats_on(RouteResidentState& st, int dev, const Ops& ops) {
    if (st.margin <= 0.0f || dev < 0) return nullptr;
    std::lock_guard<std::mutex> lk(st.mu);
    const auto it = st.blocks.find(dev);
    if (it != st.blocks.end()) return it->second;

    unsigned long long* p = nullptr;
    constexpr std::size_t kBytes = kRouteResidentStatCounters * sizeof(unsigned long long);
    {
        [[maybe_unused]] auto on_dev = detail::make_device_guard(ops, dev);
        if (!ops.alloc_device(&p, kBytes) || !ops.memset_zero(p, kBytes)) {
            if (p != nullptr) {
                ops.free_device(p);
                p = nullptr;
            }
            std::string msg = "route_resident: counter allocation failed on device " + std::to_string(dev);
            if constexpr (requires { ops.last_error(); }) {
                const std::string detail_err = detail::to_error_string(ops.last_error());
                if (!detail_err.empty()) {
                    msg += ": ";
                    msg += detail_err;
                }
            }
            msg += " (running without stats)\n";
            if constexpr (requires { ops.log_error(msg); }) {
                ops.log_error(msg);
            } else {
                std::fputs(msg.c_str(), stderr);
            }
        }
    }
    st.blocks[dev] = p;
    if (p != nullptr && !st.atexit_registered) {
        st.atexit_registered = true;
        if constexpr (requires { ops.register_atexit(); }) {
            ops.register_atexit();
        }
    }
    return p;
}

// Ops requirements for flush_route_resident_stats:
//   - bool copy_d2h(void* dst, const void* src, std::size_t bytes) const
// Optional Ops hooks:
//   - auto on_device(int dev) const
//   - void free_device(unsigned long long* ptr) const   (used if free_blocks == true)
//   - std::string format_stats(const unsigned long long totals[8], float margin, int rank_lo, int rank_hi) const
//   - void log_stats(const std::string& line) const
template <class Ops>
bool flush_route_resident_stats(
    RouteResidentState& st,
    const Ops& ops,
    std::FILE* out = stderr,
    bool free_blocks = false,
    unsigned long long* totals_out = nullptr) {
    std::lock_guard<std::mutex> lk(st.mu);
    unsigned long long totals[kRouteResidentStatCounters] = {};
    bool any_read = false;

    for (auto& [dev, ptr] : st.blocks) {
        if (ptr == nullptr) continue;
        [[maybe_unused]] auto on_dev = detail::make_device_guard(ops, dev);
        unsigned long long local[kRouteResidentStatCounters] = {};
        if (ops.copy_d2h(local, ptr, sizeof(local))) {
            for (std::size_t i = 0; i < kRouteResidentStatCounters; ++i) {
                totals[i] += local[i];
            }
            any_read = true;
        }
        if (free_blocks) {
            if constexpr (requires { ops.free_device(ptr); }) {
                ops.free_device(ptr);
            }
            ptr = nullptr;
        }
    }
    if (free_blocks) {
        st.blocks.clear();
    }
    if (totals_out != nullptr) {
        for (std::size_t i = 0; i < kRouteResidentStatCounters; ++i) {
            totals_out[i] = totals[i];
        }
    }
    if (!any_read) return false;

    bool any_nonzero = false;
    for (std::size_t i = 0; i < kRouteResidentStatCounters; ++i) {
        if (totals[i] != 0) {
            any_nonzero = true;
            break;
        }
    }
    if (!any_nonzero) return false;

    const std::string line = [&] {
        if constexpr (requires { ops.format_stats(totals, st.margin, st.rank_lo, st.rank_hi); }) {
            return ops.format_stats(totals, st.margin, st.rank_lo, st.rank_hi);
        } else {
            return format_route_resident_stats(totals, st.margin, st.rank_lo, st.rank_hi);
        }
    }();

    if constexpr (requires { ops.log_stats(line); }) {
        ops.log_stats(line);
    } else if (out != nullptr) {
        std::fputs(line.c_str(), out);
        std::fflush(out);
    }
    return true;
}

// Host context for single-stream verify window commit (matches Verifier::commit state).
struct CommitCtx {
    int device = 0;
    int last_t = 0;
    std::int64_t last_pos0 = 0;
    int max_t = 0;
    bool last_batch = false;
    bool always_publish = false;
    bool one_token_self_commit = false;
    bool ple_stage = false;
    bool has_next = false;
    bool commit_pending = false;
    void* h_commit = nullptr;
    void* commit_exec = nullptr;
    void* cs = nullptr;
    void* commit_done = nullptr;
    std::int32_t* ple_prev = nullptr;
    const std::int32_t* last_tokens = nullptr;
    double ms_commit = 0.0;
};

// Exact Verifier::commit control flow:
//   build_commit_entries -> self_committed fast path -> graph_launch -> sync vs async event_record
//   -> ple_prev advance -> ms_commit timing -> next stage recursion.
//
// Ops requirements:
//   - bool build_commit_entries(int n_keep, int last_t, int64_t last_pos0, int max_t, bool last_batch,
//                               bool always_publish, bool one_token_self_commit, void* h_commit,
//                               bool& self_committed, std::string& err) const
//   - bool graph_launch(void* exec, void* cs) const
//   - bool stream_sync(void* cs) const
//   - bool event_record(void* ev, void* cs) const
//   - std::string / const char* last_error() const
// Optional Ops hooks:
//   - auto on_device(int dev) const
//   - void advance_ple_prev(int32_t* ple_prev, const int32_t* last_tokens, int n_keep) const
//   - bool next_commit(int n_keep, std::string& err) const
template <class Ops>
bool commit_window(CommitCtx& ctx, int n_keep, bool g_commit_async, std::string& err, const Ops& ops) {
    [[maybe_unused]] auto on_dev = detail::make_device_guard(ops, ctx.device);
    const auto t0 = std::chrono::steady_clock::now();
    bool self_committed = false;
    if (!ops.build_commit_entries(
            n_keep, ctx.last_t, ctx.last_pos0, ctx.max_t, ctx.last_batch,
            ctx.always_publish, ctx.one_token_self_commit, ctx.h_commit,
            self_committed, err)) {
        return false;
    }

    auto finish_stage = [&]() -> bool {
        if (ctx.ple_stage) {
            if constexpr (requires { ops.advance_ple_prev(ctx.ple_prev, ctx.last_tokens, n_keep); }) {
                ops.advance_ple_prev(ctx.ple_prev, ctx.last_tokens, n_keep);
            }
        }
        ctx.ms_commit += detail::ms_since(t0);
        if (!ctx.has_next) return true;
        if constexpr (requires { ops.next_commit(n_keep, err); }) {
            return ops.next_commit(n_keep, err);
        } else {
            err = "verify: commit: next stage handler missing";
            return false;
        }
    };

    if (self_committed) {
        return finish_stage();
    }

    if (!ops.graph_launch(ctx.commit_exec, ctx.cs)) {
        err = std::string("verify: commit launch: ") + detail::to_error_string(ops.last_error());
        return false;
    }
    if (!g_commit_async) {
        if (!ops.stream_sync(ctx.cs)) {
            err = std::string("verify: commit: ") + detail::to_error_string(ops.last_error());
            return false;
        }
    } else {
        if (!ops.event_record(ctx.commit_done, ctx.cs)) {
            err = std::string("verify: commit event: ") + detail::to_error_string(ops.last_error());
            return false;
        }
        ctx.commit_pending = true;
    }
    return finish_stage();
}

// Host context for batched slot prefix commit (matches Verifier::commit_slot_prefixes state).
struct SlotCommitCtx {
    int device = 0;
    int last_t = 0;
    int max_t = 0;
    int row_base = 0;
    bool last_batch = false;
    bool ple_stage = false;
    bool has_next = false;
    const int* last_rows = nullptr;
    const std::int64_t* last_pos_b = nullptr;
    const std::int32_t* last_tokens = nullptr;
    void* h_commitb = nullptr;
    void* cs = nullptr;
    double ms_commit = 0.0;
};

// Exact Verifier::commit_slot_prefixes control flow.
//
// Ops requirements:
//   - bool build_slot_commit_entries(const int* keep, const int* last_rows, const int64_t* last_pos_b,
//                                    int S, int max_t, bool last_batch, void* h_commitb, std::string& err) const
//   - void* lookup_commit_graph(const int* last_rows, int S, int row_base) const
//   - bool graph_launch(void* exec, void* cs) const
//   - bool stream_sync(void* cs) const
//   - std::string / const char* last_error() const
// Optional Ops hooks:
//   - auto on_device(int dev) const
//   - void advance_slot_ple_prev(const int* last_rows, int S, const int* keep, const int32_t* last_tokens) const
//   - bool next_commit_slot_prefixes(const int* keep, std::string& err) const
template <class Ops>
bool commit_slot_prefixes_run(SlotCommitCtx& ctx, const int* keep, std::string& err, const Ops& ops) {
    [[maybe_unused]] auto on_dev = detail::make_device_guard(ops, ctx.device);
    const int S = ctx.last_t;
    const auto t0 = std::chrono::steady_clock::now();
    if (!ops.build_slot_commit_entries(
            keep, ctx.last_rows, ctx.last_pos_b, S, ctx.max_t, ctx.last_batch, ctx.h_commitb, err)) {
        return false;
    }
    void* commit_exec = ops.lookup_commit_graph(ctx.last_rows, S, ctx.row_base);
    if (!ops.graph_launch(commit_exec, ctx.cs) || !ops.stream_sync(ctx.cs)) {
        err = std::string("verify: batch commit: ") + detail::to_error_string(ops.last_error());
        return false;
    }
    if (ctx.ple_stage) {
        if constexpr (requires { ops.advance_slot_ple_prev(ctx.last_rows, S, keep, ctx.last_tokens); }) {
            ops.advance_slot_ple_prev(ctx.last_rows, S, keep, ctx.last_tokens);
        }
    }
    ctx.ms_commit += detail::ms_since(t0);
    if (!ctx.has_next) return true;
    if constexpr (requires { ops.next_commit_slot_prefixes(keep, err); }) {
        return ops.next_commit_slot_prefixes(keep, err);
    } else {
        err = "verify: batch commit: next stage handler missing";
        return false;
    }
}

// Exact Verifier::sample_rows control flow.
//
// Ops requirements:
//   - bool slot_is_stochastic(int slot) const
//   - void sample_row(int slot, float* row_logits, int n_vocab, uint64_t counter, int32_t* out_tok, void* cs) const
//   - bool stream_sync(void* cs) const
template <class Ops>
bool sample_rows_run(
    int S,
    std::int64_t n_vocab,
    const int* last_rows,
    const std::int64_t* last_pos_b,
    float* head_logits,
    std::int32_t* m_out,
    void* cs,
    std::string& err,
    const Ops& ops) {
    bool any = false;
    for (int t = 0; t < S; ++t) {
        const int slot = last_rows[t];
        if (!ops.slot_is_stochastic(slot)) continue;
        const std::uint64_t counter = static_cast<std::uint64_t>(last_pos_b[t]);
        float* row_logits = head_logits + static_cast<std::size_t>(t) * static_cast<std::size_t>(n_vocab);
        ops.sample_row(slot, row_logits, static_cast<int>(n_vocab), counter, m_out + t, cs);
        any = true;
    }
    if (any && !ops.stream_sync(cs)) {
        err = "verify batch: the row sampling failed";
        return false;
    }
    return true;
}

// Exact Verifier::set_logit_bias control flow.
//
// Ops requirements:
//   - bool alloc_device(float** ptr, std::size_t bytes) const
//   - bool copy_h2d(float* dst, const float* src, std::size_t bytes) const
// Optional Ops hooks:
//   - auto on_device() const
//   - bool next_set_logit_bias(const std::vector<float>& bias, std::string& err) const
//   - bool is_last_stage() const                 (defaults to !has_next if omitted)
//   - std::vector<float>& host_bias() const      (caches host copy to skip redundant uploads)
//   - void set_sampling_bias(const float* ptr) const
template <class Ops>
bool set_logit_bias_run(
    const std::vector<float>& bias,
    std::int64_t n_vocab,
    bool has_next,
    float*& d_bias,
    std::string& err,
    const Ops& ops) {
    if (has_next) {
        if constexpr (requires { ops.next_set_logit_bias(bias, err); }) {
            if (!ops.next_set_logit_bias(bias, err)) return false;
        } else {
            err = "logit_bias: next stage handler missing";
            return false;
        }
    }
    if constexpr (requires { ops.is_last_stage(); }) {
        if (!ops.is_last_stage()) return true;
    } else {
        if (has_next) return true;
    }

    [[maybe_unused]] auto on_dev = detail::make_device_guard(ops);
    if (!bias.empty() && (n_vocab <= 0 || bias.size() != static_cast<std::size_t>(n_vocab))) {
        err = "logit_bias vocabulary size mismatch";
        return false;
    }

    bool needs_upload = !bias.empty();
    if constexpr (requires { ops.host_bias(); }) {
        needs_upload = !bias.empty() && (d_bias == nullptr || bias != ops.host_bias());
    }
    if (needs_upload) {
        const std::size_t bytes = bias.size() * sizeof(float);
        if ((d_bias == nullptr && !ops.alloc_device(&d_bias, bytes)) ||
            !ops.copy_h2d(d_bias, bias.data(), bytes)) {
            err = "cannot upload logit_bias";
            return false;
        }
    }
    if constexpr (requires { ops.host_bias(); }) {
        ops.host_bias() = bias;
    }
    if constexpr (requires { ops.set_sampling_bias(static_cast<const float*>(nullptr)); }) {
        ops.set_sampling_bias(bias.empty() ? nullptr : d_bias);
    }
    return true;
}

// Exact Verifier::window_logprobs control flow.
//
// Ops requirements:
//   - bool copy_d2h(float* dst, const float* src, std::size_t bytes) const
//   - bool compute_window_logprobs(const float* logits, int64_t n_vocab, const int32_t* targets,
//                                  int T, int64_t pos0, int32_t extra_id, int topk, std::FILE* out) const
// Optional Ops hooks:
//   - bool has_next() const
//   - bool next_window_logprobs(const int32_t* targets, int T, int64_t pos0, int32_t extra_id,
//                               std::FILE* out, std::string& err) const
template <class Ops>
bool window_logprobs_run(
    std::int64_t n_vocab,
    const float* head_logits,
    const std::int32_t* targets,
    int T,
    std::int64_t pos0,
    std::int32_t extra_id,
    int topk,
    std::FILE* out,
    std::string& err,
    const Ops& ops) {
    if constexpr (requires { ops.has_next(); ops.next_window_logprobs(targets, T, pos0, extra_id, out, err); }) {
        if (ops.has_next()) {
            return ops.next_window_logprobs(targets, T, pos0, extra_id, out, err);
        }
    }
    if (head_logits == nullptr || n_vocab <= 0 || T <= 0 || targets == nullptr || out == nullptr) {
        err = "window_logprobs: no head logits for this window";
        return false;
    }
    std::vector<float> h(static_cast<std::size_t>(T) * static_cast<std::size_t>(n_vocab));
    if (!ops.copy_d2h(h.data(), head_logits, h.size() * sizeof(float))) {
        err = "window_logprobs: the head logits copy failed";
        return false;
    }
    return ops.compute_window_logprobs(h.data(), n_vocab, targets, T, pos0, extra_id, topk, out);
}

// Exact Verifier::copy_logits control flow.
//
// Ops requirements:
//   - bool copy_d2h(float* dst, const float* src, std::size_t bytes) const
// Optional Ops hooks:
//   - bool has_next() const
//   - bool next_copy_logits(int t, float* host) const
template <class Ops>
bool copy_logits_run(int t, std::int64_t n_vocab, const float* head_logits, float* host, const Ops& ops) {
    if constexpr (requires { ops.has_next(); ops.next_copy_logits(t, host); }) {
        if (ops.has_next()) {
            return ops.next_copy_logits(t, host);
        }
    }
    if (head_logits == nullptr || host == nullptr || t < 0 || n_vocab <= 0) return false;
    const float* src = head_logits + static_cast<std::size_t>(t) * static_cast<std::size_t>(n_vocab);
    return ops.copy_d2h(host, src, static_cast<std::size_t>(n_vocab) * sizeof(float));
}

}  // namespace archi_own::verify_lifecycle_b70
