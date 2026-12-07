// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/adapt_tier_b70.hpp - ArcHitecture M7-4 (B3): the adaptive expert tier's host logic, taken out of
// src/program/generate.cpp.  Header only, C++20, no GPU, no strata/ include.
//
// What lives here:
//   * auto_adapt_period / seed_usage_from_prompt  the period decision and the prompt-routing seed (pure arithmetic)
//   * plan_pcie_move / pcie_split_row             the PCIe share's "does the arena move to host USM" arithmetic
//   * choose_swaps                                the candidate / victim / gain rule shared by the blocking tier
//                                                 (adapt()), the asynchronous tier's step 1 (a_pick) and the solo loop
//   * AdaptTierController                         the --adapt-async state machine (Idle -> Pick -> CopyBack -> SwapIn ->
//                                                 RamFence -> Commit), its gap / fence flags and counters.  Everything the
//                                                 engine does (a copy on a stream, an event, a table upload, the job
//                                                 thread) goes through AdaptTierOps: function pointers + one `void* ctx`,
//                                                 copied by value (never a pointer to a stack temporary).
//
// The integer and floating point arithmetic is the original's, statement for statement (the sorts keep their
// comparators, the rounding keeps std::lround); only where each piece lives changed.  No mutable static state.
#pragma once

#include "runtime/serve_loop_b70.hpp"   // adapt_round_due (own, MIT)

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace archi_own::adapt_tier_b70 {

// ---- the period ----------------------------------------------------------------------------------------------------------

inline constexpr int64_t kAdaptDecideAt = 32;     ///< tokens of output after which the period is chosen, once
inline constexpr double kAdaptPoolShare = 0.3;    ///< the CPU pool's share of the verify windows from which a round runs every window

struct PeriodDecision {
    int64_t next = 0;
    double share = 0.0;
};

/// The decision without the line: `period` stays unless the pool took kAdaptPoolShare or more of the windows (and the
/// experts are not read from the files), when it drops to at most 4 tokens.
inline PeriodDecision decide_adapt_period(double ms_wait, double ms_pool, double ms_host, double ms_commit, int64_t period,
                                          bool from_files) {
    const double all = ms_wait + ms_pool + ms_host + ms_commit;
    PeriodDecision d;
    d.share = all > 0.0 ? ms_pool / all : 0.0;
    d.next = d.share >= kAdaptPoolShare && !from_files ? std::min<int64_t>(period, 4) : period;
    return d;
}

/// decide_adapt_period and the one stderr line the engine always printed.
inline int64_t auto_adapt_period(double ms_wait, double ms_pool, double ms_host, double ms_commit, int64_t period,
                                 bool from_files, const char* who) {
    const PeriodDecision d = decide_adapt_period(ms_wait, ms_pool, ms_host, ms_commit, period, from_files);
    std::fprintf(stderr, "architec %s: adaptive tier every %lld tokens: the CPU pool took %.0f%% of the verify windows "
                         "(a round every window from %.0f%%%s; --adapt-every sets it)\n",
                 who, (long long) d.next, 100.0 * d.share, 100.0 * kAdaptPoolShare,
                 from_files ? ", not while the experts are read from the files" : "");
    return d.next;
}

/// After a prompt, the usage counts start from its routing: an expert the prompt routed with probability p holds
/// p * period / (1 - decay) rows at the tier's steady state.  `enabled` is STRATA_USAGE_SEED != 0 (the host reads it).
inline void seed_usage_from_prompt(bool enabled, std::vector<float>& usage, const std::vector<int64_t>& routed,
                                   int64_t routed_k, std::vector<int64_t>& seen, int64_t n_expert, int64_t period,
                                   double decay) {
    if (!enabled || usage.empty() || routed.empty() || routed_k <= 0 || usage.size() != routed.size() || n_expert <= 0 ||
        period <= 0)
        return;
    if (seen.size() != routed.size()) seen.assign(routed.size(), 0);
    const double rows = (double) period / std::max(1e-3, 1.0 - decay);
    for (size_t l0 = 0; l0 + (size_t) n_expert <= routed.size(); l0 += (size_t) n_expert) {
        int64_t total = 0;
        for (size_t i = l0; i < l0 + (size_t) n_expert; ++i) total += routed[i] - seen[i];
        if (total <= 0) continue;   // not a MoE layer, or nothing new
        for (size_t i = l0; i < l0 + (size_t) n_expert; ++i)
            usage[i] += (float) ((double) (routed[i] - seen[i]) * (double) routed_k / (double) total * rows);
    }
    seen = routed;
}

// ---- the PCIe share ------------------------------------------------------------------------------------------------------

/// strata::core::pcie_split_m(times, overlap, f, h): of f missed experts with h VRAM hits, the number read over PCIe.
struct PcieSplitOps {
    void* ctx = nullptr;
    int (*split_m)(void* ctx, int f, int h) = nullptr;
};

/// A row of the split table: of f = 1..16 missed experts with as many VRAM hits, the number read over PCIe, as " a b c".
inline std::string pcie_split_row(const PcieSplitOps& ops) {
    std::string row;
    for (int f = 1; f <= 16; ++f) row += " " + std::to_string(ops.split_m(ops.ctx, f, f));
    return row;
}

struct PcieMovePlan {
    bool valid = false;   ///< false: the prompt routed nothing (the caller returns false)
    double rows = 0.0;    ///< a layer's routings in a window
    double f = 0.0;       ///< of them, the missed experts
    int fi = 0, hi = 0;   ///< their rounded counts (misses, hits)
    int m = 0;            ///< the number read over PCIe; 0: the CPU takes every missed expert
};

/// pcie_move_if_pays' arithmetic: the share of the prompt's routings the cache does not hold (host_res < 0), over a
/// window of `prior_tokens * routed_k` routings.
inline PcieMovePlan plan_pcie_move(const std::vector<int64_t>& routed, int64_t routed_k, const std::vector<int32_t>& host_res,
                                   double prior_tokens, const PcieSplitOps& ops) {
    PcieMovePlan p;
    int64_t total = 0, missed = 0;
    for (size_t i = 0; i < routed.size() && i < host_res.size(); ++i) {
        total += routed[i];
        if (host_res[i] < 0) missed += routed[i];
    }
    if (total <= 0) return p;
    p.valid = true;
    p.rows = prior_tokens * (double) routed_k;
    p.f = p.rows * (double) missed / (double) total;
    p.fi = (int) std::lround(p.f);
    p.hi = (int) std::lround(p.rows - p.f);
    p.m = p.fi > 0 ? ops.split_m(ops.ctx, p.fi, p.hi) : 0;
    return p;
}

// ---- the choice ------------------------------------------------------------------------------------------------------------

struct Swap {
    float gain;
    int32_t layer, in, out;
};

struct SwapRules {
    int64_t n_layers = 0, n_expert = 0;
    float min_gain = 1.5f;
    /// An extra filter on a candidate (a missed expert the helper holds is not brought in); null: every candidate is.
    bool (*candidate_ok)(void* ctx, int64_t layer, int32_t expert) = nullptr;
    void* ctx = nullptr;
};

/// Per layer: the missed experts (usage >= 2) most used first against the resident ones least used first; a pair swaps
/// while the candidate beats the victim by `min_gain`.  All layers' pairs, the largest gain first.  `usage` and `res` are
/// [n_layers * n_expert]; res < 0 = not resident.
inline std::vector<Swap> choose_swaps(const float* usage, const int32_t* res, const SwapRules& rules) {
    std::vector<Swap> swaps;
    std::vector<std::pair<float, int32_t>> cand, vict;
    for (int64_t l = 0; l < rules.n_layers; ++l) {
        cand.clear();
        vict.clear();
        const float* u = usage + l * rules.n_expert;
        const int32_t* r = res + l * rules.n_expert;
        for (int32_t e = 0; e < (int32_t) rules.n_expert; ++e) {
            if (r[e] < 0) {
                if (u[e] >= 2.0f && (rules.candidate_ok == nullptr || rules.candidate_ok(rules.ctx, l, e)))
                    cand.emplace_back(u[e], e);
            } else {
                vict.emplace_back(u[e], e);
            }
        }
        if (cand.empty() || vict.empty()) continue;
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        const size_t nc = std::min(cand.size(), vict.size());
        std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(),
                          [](auto& a, auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < nc; ++i) {
            if (cand[i].first < vict[i].first + rules.min_gain) break;
            swaps.push_back({cand[i].first - vict[i].first, (int32_t) l, cand[i].second, vict[i].second});
        }
    }
    std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
    return swaps;
}

// ---- the asynchronous tier -------------------------------------------------------------------------------------------------

enum class AState { Idle, Pick, CopyBack, SwapIn, RamFence, Commit };

/// What the job thread runs next (one at a time).
enum class Job { None, Pick, Choose, StageIn, CopyIn, CommitCopies };

struct ASwap {
    int32_t layer, in, out, slot;
    int home;
    int64_t j;            ///< the swap's exchange buffer (its copy back) and bounce buffer (cap + j)
    bool exchange;
    const uint8_t* from;
};

struct AdaptTierConfig {
    int64_t n_layers = 0, n_expert = 0;
    float min_gain = 1.5f;
    float decay = 0.7f;
    int64_t every = 4;        ///< --adapt-every: a round every this many windows
    int64_t cap = 96;         ///< the swaps of one round at most
    bool arena = false;       ///< every expert is in the arena already: no exchange, no RAM move
    bool inline_pick = false; ///< the arena chooses in the tick that starts the round (STRATA_ADAPT_PICK_INLINE)
    bool wait_async = false;  ///< the tick waits for the batch's copies (STRATA_ADAPT_ASYNC_WAIT)
    size_t batch = 0;         ///< copies per tick in the arena mode, 0 = all (STRATA_ADAPT_ASYNC_BATCH)
    size_t homes = 1;         ///< CUDA0's cache and one per layer-split stage
};

/// The engine's side.  Every member takes `ctx`; the table is copied into the controller.  Hooks that report failure
/// have logged it already: the controller only raises its error flag.
struct AdaptTierOps {
    void* ctx = nullptr;
    // the host-owned tables the rounds read and write (the controller never owns them)
    std::vector<float>* usage = nullptr;       ///< the routing counts
    std::vector<int32_t>* host_res = nullptr;  ///< the residency table
    std::vector<double>* heat = nullptr;       ///< --expert-profile-save's running sum; null / empty: off
    // the job thread: job_post runs AdaptTierController::run_job() on it, once, and returns at once
    void (*job_post)(void* ctx) = nullptr;
    bool (*job_idle)(void* ctx) = nullptr;
    void (*job_wait)(void* ctx) = nullptr;
    int (*home_of_layer)(void* ctx, int32_t layer) = nullptr;                   ///< the card whose cache owns the layer
    bool (*has_resident)(void* ctx, int32_t layer, int32_t expert) = nullptr;   ///< the RAM copy holds it (not the arena)
    bool (*copy_back)(void* ctx, const ASwap& w) = nullptr;                     ///< D2H of w's slot into its exchange buffer
    bool (*mark_home)(void* ctx, int home) = nullptr;                           ///< an event after the copies queued on `home`
    const uint8_t* (*source_blob)(void* ctx, const ASwap& w) = nullptr;         ///< where `in` is copied from; null: failed
    bool (*copy_in)(void* ctx, const ASwap& w, const uint8_t* from) = nullptr;  ///< H2D into w's slot
    int (*home_event)(void* ctx, int home, bool wait) = nullptr;                ///< 1 done, 0 pending, -1 failed
    bool (*stage_exchange)(void* ctx, const ASwap& w) = nullptr;
    void (*prefetch)(void* ctx, int32_t layer, int32_t expert) = nullptr;
    void (*release)(void* ctx, int32_t layer, int32_t expert) = nullptr;
    void (*res_upload)(void* ctx) = nullptr;                                    ///< the device copies of the residency table
    void (*commit_copies)(void* ctx) = nullptr;                                 ///< step 3's RAM moves (on the job thread)
    bool (*exchange_rotation)(void* ctx) = nullptr;                             ///< no bytes move: the flip is all there is
    void (*commit_flip)(void* ctx) = nullptr;                                   ///< step 4
};

class AdaptTierController {
public:
    using Clock = std::chrono::steady_clock;

    AdaptTierController() = default;
    AdaptTierController(const AdaptTierConfig& cfg, const AdaptTierOps& ops) { configure(cfg, ops); }
    AdaptTierController(const AdaptTierController&) = delete;
    AdaptTierController& operator=(const AdaptTierController&) = delete;
    /// The job thread and the cards' copies end before the engine's `ctx` is destroyed: declare the controller AFTER
    /// what its ops point at, so it is destroyed first.
    ~AdaptTierController() { shutdown(); }

    void configure(const AdaptTierConfig& cfg, const AdaptTierOps& ops) {
        shutdown();
        cfg_ = cfg;
        ops_ = ops;   // by value
        const size_t h = std::max<size_t>(1, cfg.homes);
        used_.assign(h, 0);
        back_due_.assign(h, 0);
        in_due_.assign(h, 0);
        ram_due_.assign(h, 0);
        gap_seq_.assign(h, 0);
        ram_mark_.assign(h, 0);
        state_ = AState::Idle;
        swaps_.clear();
        err_.store(false);
        enabled_ = ops.job_post != nullptr;
    }

    bool enabled() const { return enabled_; }
    AState state() const { return state_; }
    const std::vector<ASwap>& swaps() const { return swaps_; }
    int64_t rounds() const { return rounds_; }
    int64_t swapped() const { return swapped_; }
    double ms() const { return ms_; }
    double pick_ms() const { return pick_ms_; }
    bool failed() const { return err_.load(); }
    void set_error() { err_.store(true); }
    bool res_dirty() const { return res_dirty_; }

    /// --pipeline-windows 2: whether stage `st` has no window in flight.  Set by that loop alone; unset, nothing is in
    /// flight at a tick.  The loop's lambda must outlive its use here (clear it with clear_pipelined()).
    void set_pipelined(std::function<bool(int)> idle) { pl_idle_ = std::move(idle); }
    void clear_pipelined() { pl_idle_ = nullptr; }
    bool pipelined() const { return (bool) pl_idle_; }

    /// What the job thread calls (once per job_post).
    void run_job() {
        switch (job_) {
        case Job::Pick: pick(); break;
        case Job::Choose: choose(); break;
        case Job::StageIn: stage_in(); break;
        case Job::CopyIn: copy_in_batch(); break;
        case Job::CommitCopies: if (ops_.commit_copies != nullptr) ops_.commit_copies(ops_.ctx); break;
        case Job::None: break;
        }
    }

    /// Between windows: `drain` finishes the round in flight and starts none; `count` false (the pipelined loop between
    /// verdicts) moves it on without counting a window.  False when a copy failed.
    bool tick(bool drain, bool count = true) {
        if (!enabled_) return true;
        if (!drain && count) ++win_;   // one tick per window
        const bool pl = (bool) pl_idle_;
        if (pl)
            for (int st = 0; st < (int) used_.size(); ++st) gap(st);
        for (;;) {
            if (err_.load()) return false;
            switch (state_) {
            case AState::Idle:
                if (!archi_own::serve_loop_b70::adapt_round_due(drain, win_, last_, cfg_.every)) return true;
                last_ = win_;
                ++rounds_;
                t0_ = Clock::now();
                a_usage_ = *ops_.usage;
                a_res_ = *ops_.host_res;
                // #477: the routing counted, as the blocking tier counts it (--expert-profile-save; else heat is empty)
                if (ops_.heat != nullptr)
                    for (size_t i = 0; i < ops_.heat->size(); ++i) (*ops_.heat)[i] += (double) (*ops_.usage)[i];
                for (float& v : *ops_.usage) v *= cfg_.decay;
                if (cfg_.inline_pick && !pl) {   // the arena: choose here (no copy back to wait for), then on to step 2
                    const Clock::time_point tp0 = Clock::now();
                    pick();
                    pick_ms_ += std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
                    std::fill(used_.begin(), used_.end(), (uint8_t) 0);
                    state_ = AState::CopyBack;
                    continue;
                }
                if (pl) {
                    post(Job::Pick);
                    state_ = AState::Pick;
                } else {
                    post(Job::Choose);
                    state_ = AState::CopyBack;
                }
                return true;
            case AState::Pick:   // (pipelined) step 1: the copies back wait for the choice, then for their card's gap
                if (!ops_.job_idle(ops_.ctx)) {
                    if (!drain) return true;
                    ops_.job_wait(ops_.ctx);
                }
                picked();
                continue;
            case AState::CopyBack: {   // step 2: the evicted experts leave the GPU's plan
                if (due(back_due_)) return true;   // (pipelined) a card not seen idle since the choice
                if (!ready(drain)) return true;
                if (err_.load()) return false;
                std::vector<int32_t>& host_res = *ops_.host_res;
                size_t k = 0;
                for (size_t i = 0; i < swaps_.size(); ++i) {
                    const ASwap w = swaps_[i];
                    const size_t out = (size_t) w.layer * (size_t) cfg_.n_expert + (size_t) w.out;
                    if (host_res[out] != w.slot) continue;   // the table moved since the snapshot: not this one
                    if (w.exchange && !ops_.stage_exchange(ops_.ctx, w)) {
                        std::fprintf(stderr, "architec serve: adaptive tier: stage_exchange refused layer %d in %d out %d\n",
                                     (int) w.layer, (int) w.in, (int) w.out);
                        return false;
                    }
                    host_res[out] = kNotResident;   // the CPU computes it from the next window on
                    ops_.prefetch(ops_.ctx, w.layer, w.out);
                    swaps_[k++] = w;
                }
                swaps_.resize(k);
                if (swaps_.empty()) {   // nothing to move (converged, or the table moved): the round ends here
                    ms_ += std::chrono::duration<double, std::milli>(Clock::now() - t0_).count();
                    state_ = AState::Idle;
                    continue;
                }
                std::fill(used_.begin(), used_.end(), (uint8_t) 0);
                if (pl) {   // the copies in at each card's next gap: after this step, so fenced
                    res_dirty_ = true;
                    for (const ASwap& w : swaps_) in_due_[(size_t) w.home] = 1;
                    post(Job::StageIn);
                } else {
                    ops_.res_upload(ops_.ctx);
                    lo_ = hi_ = bi_ = 0;
                    post_batch();
                }
                state_ = AState::SwapIn;
                if (!drain) return true;
                continue;
            }
            case AState::SwapIn:   // step 3: the new experts are in their slots
                if (due(in_due_)) return true;   // (pipelined) a card not seen idle since step 2
                if (!ready(drain || cfg_.wait_async)) return true;
                if (err_.load()) return false;
                for (size_t i = pl ? 0 : lo_; i < (pl ? swaps_.size() : hi_); ++i) {   // (the batch just landed)
                    const ASwap& w = swaps_[i];
                    (*ops_.host_res)[(size_t) w.layer * (size_t) cfg_.n_expert + (size_t) w.in] = w.slot;
                    ops_.release(ops_.ctx, w.layer, w.in);
                }
                if (pl) res_dirty_ = true;
                else ops_.res_upload(ops_.ctx);
                swapped_ += pl ? (int64_t) swaps_.size() : (int64_t) (hi_ - lo_);
                if (!pl && bi_ < swaps_.size()) {   // the arena's cap: the next batch goes now
                    std::fill(used_.begin(), used_.end(), (uint8_t) 0);
                    post_batch();
                    if (!drain) return true;
                    continue;
                }
                if (pl)   // the RAM moves wait for a gap after this step on every card whose layers exchanged
                    for (const ASwap& w : swaps_)
                        if (w.exchange) {
                            ram_due_[(size_t) w.home] = 1;
                            ram_mark_[(size_t) w.home] = gap_seq_[(size_t) w.home];
                        }
                state_ = AState::RamFence;
                continue;
            case AState::RamFence:   // step 3's RAM moves, once no window may still read the places they fill
                if (cfg_.arena) {   // no RAM copy to move
                    state_ = AState::Commit;
                    continue;
                }
                if (pl)
                    for (size_t hi = 0; hi < used_.size(); ++hi)
                        if (ram_due_[hi] && gap_seq_[hi] <= ram_mark_[hi]) return true;
                std::fill(ram_due_.begin(), ram_due_.end(), (uint8_t) 0);
                state_ = AState::Commit;
                if (ops_.exchange_rotation != nullptr && ops_.exchange_rotation(ops_.ctx)) continue;   // the flip is all there is
                post(Job::CommitCopies);
                if (!drain) return true;
                continue;
            case AState::Commit:   // step 4
                if (!ready(drain)) return true;
                if (err_.load()) return false;
                if (!cfg_.arena) ops_.commit_flip(ops_.ctx);
                ms_ += std::chrono::duration<double, std::milli>(Clock::now() - t0_).count();
                swaps_.clear();
                state_ = AState::Idle;
                continue;   // a round due now starts at this same boundary
            }
        }
    }

    /// --pipeline-windows 2: stage `st` has no window in flight - the copies due on its card are queued now, and the
    /// steps taken before are fenced for it.  On the loop's thread.
    void gap(int st) {
        if (!pl_idle_ || st < 0 || st >= (int) used_.size() || !pl_idle_(st)) return;
        ++gap_seq_[(size_t) st];
        if (back_due_[(size_t) st]) {
            back_due_[(size_t) st] = 0;
            back(st);
        }
        if (in_due_[(size_t) st] && ops_.job_idle(ops_.ctx)) {   // once the job has read the sources
            in_due_[(size_t) st] = 0;
            copy_in_home(st);
        }
    }

    /// --pipeline-windows 2: the loop has drained: what waits for a gap goes now, and the round in flight goes on
    /// unfenced from the next tick.  `upload` is res_upload when the table is dirty.
    void settle_pipelined() {
        if (!enabled_ || !pl_idle_) return;
        ops_.job_wait(ops_.ctx);
        bool idle = true;
        for (int st = 0; st < (int) used_.size(); ++st) idle = idle && pl_idle_(st);
        if (idle) {
            if (state_ == AState::Pick) picked();
            for (int st = 0; st < (int) used_.size(); ++st) gap(st);
            if (res_dirty_) ops_.res_upload(ops_.ctx);
        } else {   // the loop did not drain (a window failed): the round cannot go on, the next tick says so
            std::fprintf(stderr, "architec serve: adaptive tier: a window is still in flight after the pipelined loop\n");
            err_.store(true);
        }
        pl_idle_ = nullptr;
        res_dirty_ = false;
    }

    /// A failed round still has copies in flight: the engine calls this after a failed drain tick, then syncs the device.
    void fail_and_wait() {
        err_.store(true);
        if (enabled_ && ops_.job_wait != nullptr) ops_.job_wait(ops_.ctx);
    }

    /// Ends the job and waits for the cards' events, leaving the controller idle.  Idempotent.
    void shutdown() {
        if (!enabled_) return;
        if (ops_.job_wait != nullptr) ops_.job_wait(ops_.ctx);   // the job thread no longer touches this object or ctx
        if (state_ != AState::Idle && ops_.home_event != nullptr)   // a round was in flight: its copies land first
            for (size_t h = 0; h < used_.size(); ++h)
                if (used_[h]) (void) ops_.home_event(ops_.ctx, (int) h, true);
        std::fill(used_.begin(), used_.end(), (uint8_t) 0);
        state_ = AState::Idle;
        pl_idle_ = nullptr;
        enabled_ = false;
    }

private:
    static constexpr int32_t kNotResident = -1;   // strata::core::kNotResident

    void post(Job j) {
        job_ = j;
        ops_.job_post(ops_.ctx);
    }
    static bool due(const std::vector<uint8_t>& v) {
        return std::any_of(v.begin(), v.end(), [](uint8_t b) { return b != 0; });
    }
    void mark(int home) {   // an event after the copies just queued on `home`
        if (!ops_.mark_home(ops_.ctx, home)) err_.store(true);
        used_[(size_t) home] = 1;
    }

    /// step 1's choice (host work), over the snapshots a_usage_ / a_res_
    void pick() {
        SwapRules rules;
        rules.n_layers = cfg_.n_layers;
        rules.n_expert = cfg_.n_expert;
        rules.min_gain = cfg_.min_gain;
        const std::vector<Swap> all = choose_swaps(a_usage_.data(), a_res_.data(), rules);
        swaps_.clear();
        for (const Swap& c : all) {
            if ((int64_t) swaps_.size() >= cfg_.cap) break;
            const int32_t slot = a_res_[(size_t) c.layer * (size_t) cfg_.n_expert + (size_t) c.out];
            if (slot < 0) continue;
            // an exchange: `in` from the RAM copy, `out` held by its slot alone takes its place there; otherwise `out`
            // is in the copy already (the lend region) or `in` is not (a RAM budget)
            const bool x = !cfg_.arena && ops_.has_resident(ops_.ctx, c.layer, c.in) &&
                           !ops_.has_resident(ops_.ctx, c.layer, c.out);
            swaps_.push_back({c.layer, c.in, c.out, slot, ops_.home_of_layer(ops_.ctx, c.layer), (int64_t) swaps_.size(), x,
                              nullptr});
        }
    }
    void back(int hi) {   // step 1's copies back (D2H) from home hi's cache, then its event
        bool any = false;
        for (const ASwap& w : swaps_) {
            if (w.home != hi || !w.exchange) continue;
            if (!ops_.copy_back(ops_.ctx, w)) err_.store(true);
            any = true;
        }
        if (any) mark(hi);
    }
    const uint8_t* from(const ASwap& w) {
        const uint8_t* b = ops_.source_blob(ops_.ctx, w);
        if (b == nullptr) err_.store(true);
        return b;
    }
    void in_one(const ASwap& w, const uint8_t* b) {
        if (!ops_.copy_in(ops_.ctx, w, b)) err_.store(true);
    }
    void choose() {   // step 1 on the job thread (the serial loop)
        pick();
        std::fill(used_.begin(), used_.end(), (uint8_t) 0);
        for (size_t hi = 0; hi < used_.size(); ++hi) back((int) hi);
    }
    void copy_in_batch() {   // step 2 on the job thread (the serial loop): each source read, then copied in
        std::vector<uint8_t> used(used_.size(), 0);
        for (size_t i = lo_; i < hi_; ++i) {   // (the batch: all the round's swaps unless the arena caps it)
            const ASwap& w = swaps_[i];
            if (const uint8_t* b = from(w)) {
                in_one(w, b);
                used[(size_t) w.home] = 1;
            }
        }
        for (size_t hi = 0; hi < used_.size(); ++hi)
            if (used[hi]) mark((int) hi);
    }
    void post_batch() {   // step 2: the next batch of copies in to the job thread
        lo_ = bi_;
        hi_ = cfg_.batch > 0 ? std::min(swaps_.size(), bi_ + cfg_.batch) : swaps_.size();
        bi_ = hi_;
        post(Job::CopyIn);
    }
    void stage_in() {   // step 2's host part on the job thread (the pipelined loop: copy_in_home queues the copies)
        for (ASwap& w : swaps_) w.from = from(w);
    }
    void copy_in_home(int hi) {   // step 2's copies in to home hi (the pipelined loop, at its gap)
        bool any = false;
        for (const ASwap& w : swaps_)
            if (w.home == hi && w.from != nullptr) {
                in_one(w, w.from);
                any = true;
            }
        if (any) mark(hi);
    }
    bool ready(bool wait) {   // the job and its copies are done
        if (wait) ops_.job_wait(ops_.ctx);
        else if (!ops_.job_idle(ops_.ctx)) return false;
        for (size_t h = 0; h < used_.size(); ++h)
            if (used_[h]) {
                const int r = ops_.home_event(ops_.ctx, (int) h, wait);
                if (wait) { if (r < 0) err_.store(true); }
                else if (r <= 0) return false;
            }
        return true;
    }
    void picked() {   // (pipelined) step 1's choice is made: each card's copies back at its next gap
        std::fill(used_.begin(), used_.end(), (uint8_t) 0);
        for (const ASwap& w : swaps_)
            if (w.exchange) back_due_[(size_t) w.home] = 1;
        state_ = AState::CopyBack;
        for (int st = 0; st < (int) used_.size(); ++st) gap(st);
    }

    AdaptTierConfig cfg_;
    AdaptTierOps ops_;   // a copy: the table never points at a temporary
    bool enabled_ = false;
    AState state_ = AState::Idle;
    Job job_ = Job::None;
    std::vector<ASwap> swaps_;
    std::vector<float> a_usage_;
    std::vector<int32_t> a_res_;
    int64_t win_ = 0, last_ = 0, rounds_ = 0, swapped_ = 0;
    double ms_ = 0.0;
    Clock::time_point t0_{};
    std::atomic<bool> err_{false};
    double pick_ms_ = 0.0;
    size_t lo_ = 0, hi_ = 0, bi_ = 0;
    std::function<bool(int)> pl_idle_;
    std::vector<uint8_t> used_, back_due_, in_due_, ram_due_;
    std::vector<uint64_t> gap_seq_, ram_mark_;
    bool res_dirty_ = false;
};

}  // namespace archi_own::adapt_tier_b70
