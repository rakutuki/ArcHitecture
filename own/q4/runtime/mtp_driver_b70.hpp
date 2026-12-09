// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/runtime/mtp_driver_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/mtp_driver_b70.hpp - ArcHitecture M7-6 (B4a): the host orchestration of the MTP drafter
// (src/core/mtp.cpp) as MIT code.  Header only, C++20, no strata/ include.  Everything that touches the GPU (graph
// launches, streams, events, kernels) arrives through an `Ops` object the engine file defines over its own members;
// nothing here knows a stream, a graph, a kernel or the engine's tensors.
//
//   1. env switches, draft-step host timing, the GPU stage profile's accumulator
//   2. host file helpers (64-bit seek/tell, the guard, the dense blob's size and reads), the dense tensor table
//   3. the buffer bump allocator, the windowing plan, the draft-head / coupled-sampler host tables
//   4. staging: the step / position records of a round, a prefill group, a pipelined chain
//   5. the draft chain's control flow (`run_draft_chain`) and the prefill group loops
//   6. the pipelined chain's state machine (`launch_chain`, `chain_outputs_ready`, `chain_poll`)
#pragma once

#include <algorithm>
#include "../../runtime/env_b70.hpp"
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
#  include <immintrin.h>
#endif

namespace archi_own::mtp_driver_b70 {

using Clock = std::chrono::steady_clock;
inline double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
inline double ms_since(Clock::time_point t) { return ms_between(t, Clock::now()); }

/// What a stream or an event reports (the engine's Status, without its type).
enum class State { Pending, Done, Failed };

inline void cpu_relax() {
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

// ---- 1. env switches, timing, the stage profile -----------------------------------------------------------------

inline bool env_nonzero(const char* name) {   // set and a nonzero number
    const char* v = archi::env::get(name);
    return v != nullptr && std::strtol(v, nullptr, 10) != 0;
}
inline bool env_not_zero(const char* name) {   // unset, or a nonzero number
    const char* v = archi::env::get(name);
    return v == nullptr || std::strtol(v, nullptr, 10) != 0;
}
inline bool env_flag_or(const char* name, bool dflt) {   // a number when set, else `dflt`
    const char* v = archi::env::get(name);
    return v != nullptr ? std::strtol(v, nullptr, 10) != 0 : dflt;
}
inline bool env_first_is(const char* name, char c) {   // set and starting with `c`
    const char* v = archi::env::get(name);
    return v != nullptr && v[0] == c;
}
inline bool env_set_not_zero(const char* name) {   // set, nonempty, not starting with 0
    const char* v = archi::env::get(name);
    return v != nullptr && *v != '\0' && *v != '0';
}

/// Phase 14 D1 (ARCHI_M14_MTP_OPT, cached, default on unless "0"): the MTP draft's structural trims (the shared expert
/// on one queue, no stream_idle probe after each launch, the final sync skipped where nothing can still be in flight).
inline bool m14_mtp_opt() {
    static const bool on = [] {
        const char* v = archi::env::get("ARCHI_M14_MTP_OPT");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
}

/// P3-1 (ARCHI_DRAFT_STEP_TIMING=1): the host time of the draft call, split.  Summed over rounds, reported every 64.
struct DraftStepStats {
    long long rounds = 0, steps = 0;
    double stage = 0, round = 0, step = 0, sync = 0, total = 0, round_max = 0, step_max = 0;
    double r_launch = 0, r_ple = 0, s_launch = 0, s_ple = 0;   // host time of graph_launch and idle + prefetch_ple
};

/// One finished round: the final sync's and the call's time; every 64th round prints and clears.
inline void finish_round_stats(DraftStepStats& s, Clock::time_point sync_start, Clock::time_point call_start) {
    s.sync += ms_since(sync_start);
    s.total += ms_since(call_start);
    ++s.rounds;
    if (s.rounds % 64 != 0) return;
    const double r = (double) s.rounds;
    std::fprintf(stderr, "architec draft steps: %lld rounds, per round: staging %.3f ms, round graph %.3f ms (max %.3f), "
                         "%.2f further steps x %.3f ms (max %.3f), final sync %.3f ms, call %.3f ms\n",
                 s.rounds, s.stage / r, s.round / r, s.round_max, s.steps / r,
                 s.steps ? s.step / (double) s.steps : 0.0, s.step_max, s.sync / r, s.total / r);
    const double sn = s.steps ? (double) s.steps : 1.0;
    std::fprintf(stderr, "architec draft host split: %lld rounds, round: launch %.3f ms, idle+ple %.3f ms; step: launch %.3f ms, "
                         "idle+ple %.3f ms\n", s.rounds, s.r_launch / r, s.r_ple / r, s.s_launch / sn, s.s_ple / sn);
    s = DraftStepStats{};
}

/// P3-2 (ARCHI_DRAFT_PROFILE=1): device-clock stamps on the drafter's stream inside the round and step graphs.
/// `kDpN` slots a graph (round at 0, step j at (1 + j) * kDpN); read back at the end of draft().
inline constexpr int kDpN = 16, kDpSec = 15, kDpGraphs = 10;
inline constexpr const char* kDpNames[kDpSec] = {"-", "copy-in", "front", "q", "attn", "o-proj", "mlp-hc", "router",
                                                 "experts", "combine", "mixer", "head", "argmax", "prob/map", "select"};
struct DpSum {
    long long n = 0;
    double d[kDpSec] = {};
};
inline void dp_accumulate(const unsigned long long* st, DpSum& a) {
    for (int i = 1; i < kDpSec; ++i) a.d[i] += st[i] >= st[i - 1] ? (double) (st[i] - st[i - 1]) : 0.0;
    ++a.n;
}
inline void dp_report(DpSum& a, int k) {   // k: 0 round, 1 step
    if (a.n == 0) return;
    std::fprintf(stderr, "architec draft GPU stages, %s (M ticks, mean over %lld %s):", k == 0 ? "round" : "step", a.n,
                 k == 0 ? "rounds" : "steps");
    double tot = 0;
    for (int i = 1; i < kDpSec; ++i) { tot += a.d[i]; std::fprintf(stderr, " %s %.3f |", kDpNames[i], a.d[i] / 1e6 / (double) a.n); }
    std::fprintf(stderr, " total %.3f\n", tot / 1e6 / (double) a.n);
    a = DpSum{};
}
/// The stamps of one round (`h`, kDpGraphs * kDpN of them) into the two accumulators; every 64 rounds report.
inline void dp_record_round(const unsigned long long* h, int n_drafts, DpSum* sums) {
    dp_accumulate(h, sums[0]);
    for (int j = 1; j < n_drafts; ++j) dp_accumulate(h + (1 + j) * kDpN, sums[1]);
    if (sums[0].n % 64 == 0) { dp_report(sums[0], 0); dp_report(sums[1], 1); }
}

// ---- 2. host files and the dense tensor table -------------------------------------------------------------------

// 64-bit seek/tell on a `FILE*`: `fseek`/`ftell` take a 32-bit `long` on Windows and would wrap past 2 GiB.
inline int file_seek64(std::FILE* f, uint64_t off, int whence) {
#if defined(_WIN32)
    return _fseeki64(f, (long long) off, whence);
#else
    return fseeko(f, (off_t) off, whence);
#endif
}
inline long long file_tell64(std::FILE* f) {
#if defined(_WIN32)
    return (long long) _ftelli64(f);
#else
    return (long long) ftello(f);
#endif
}
/// A `FILE*` has no destructor and the loaders return early: the guard closes it on every path.
struct FileGuard {
    std::FILE* f;
    ~FileGuard() { if (f != nullptr) std::fclose(f); }
};
/// The size of an open file, the position left at its start.  False: unreadable.
inline bool file_size64(std::FILE* f, uint64_t& bytes) {
    const long long n = file_seek64(f, 0, SEEK_END) == 0 ? file_tell64(f) : -1;
    if (n < 0 || file_seek64(f, 0, SEEK_SET) != 0) return false;
    bytes = (uint64_t) n;
    return true;
}
/// A whole file into `out` in one large fread.  `advise(fd, bytes)` (optional) is told the read is coming.
inline bool read_file(const std::string& path, std::vector<uint8_t>& out, void (*advise)(int fd, uint64_t bytes) = nullptr) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    FileGuard guard{f};
    uint64_t n = 0;
    if (!file_size64(f, n)) return false;
    if (advise != nullptr) {
#if defined(_WIN32)
        (void) advise;
#else
        advise(fileno(f), n);
#endif
    }
    out.resize((size_t) n);
    return n == 0 || std::fread(out.data(), 1, (size_t) n, f) == (size_t) n;
}

/// The first tensor of `name` and `kind` ("f32", "bf16", "q8_0") of a table whose entries carry `name` and `kind`.
template <class Vec>
const typename Vec::value_type* find_tensor(const Vec& tensors, const char* name, const char* kind) {
    for (const auto& t : tensors)
        if (t.name == name && t.kind == kind) return &t;
    return nullptr;
}

/// The Q8_0 matrices the native MMVQ reads, each rewritten at load into the rows layout (each row's values, then its
/// scales: every load 32-bit aligned) - 2560 x 10240 read at 176 us a call against 34 in the rows layout (B70,
/// 2026-10-24).  `rows_ok(cols)`: the layout supports that width; `rewrite(tensor)`: the engine's device rewrite.
inline constexpr const char* kRowsNames[] = {"fc_embedding.weight", "fc_hidden.weight", "self_attn.k_proj.weight",
                                             "self_attn.v_proj.weight", "self_attn.q_proj.weight",
                                             "self_attn.o_proj.weight", "mlp.shared_expert.gate_proj.weight",
                                             "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight"};
template <class Vec, class RowsOk, class Rewrite>
void rewrite_rows_tensors(Vec& tensors, RowsOk rows_ok, Rewrite rewrite) {
    for (auto& t : tensors) {
        if (t.kind != "q8_0" || t.cols > INT_MAX || t.rows > INT_MAX || !rows_ok((int) t.cols)) continue;
        bool wanted = false;
        for (const char* n : kRowsNames) wanted = wanted || t.name == n;
        if (!wanted) continue;
        rewrite(t);
        t.q8_rows = true;
    }
}
/// What `load` requires of the dense blob (all q8_0): the layer's nine matrices are the same list.
inline constexpr const char* kRequiredQ8[] = {"fc_embedding.weight", "fc_hidden.weight", "self_attn.q_proj.weight",
                                              "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
                                              "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight",
                                              "mlp.shared_expert.down_proj.weight"};

// ---- 3. buffers, windowing, the draft head's host tables --------------------------------------------------------

/// Carves a device arena: 256-byte aligned takes; run once with a null base to count, once with the arena to place.
struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <typename T> T* take(uint64_t n) {
        T* p = base ? reinterpret_cast<T*>(base + used) : nullptr;
        used += (n * sizeof(T) + 255) & ~255ull;
        return p;
    }
};

/// KV streaming: the drafter only reads its last `window` cells, so with a window shorter than the context its K/V is
/// a ring of the window (plus the cells a round writes ahead of its queries); otherwise ring -1 (whole in VRAM).
/// `cap` is the cells one attention call spans, a multiple of 64.
struct Windowing {
    int64_t ring = -1, window = 0, cap = 0;
};
inline Windowing plan_windowing(int64_t window, int64_t max_cells, int max_t) {
    Windowing w;
    const bool ringed = window > 0 && window < max_cells;
    w.ring = ringed ? window + 4 * (int64_t) max_t + 64 : -1;
    w.window = ringed ? window : 0;
    w.cap = (((w.window > 0 ? w.window : max_cells) + 63) / 64) * 64;
    return w;
}

/// The identity table row t, cell i -> i, for `T` rows of `cap` cells.
inline std::vector<int32_t> identity_table(uint64_t T, int64_t cap) {
    std::vector<int32_t> id((size_t) (T * (uint64_t) cap));
    for (uint64_t t = 0; t < T; ++t)
        for (int64_t i = 0; i < cap; ++i) id[(size_t) (t * (uint64_t) cap + (uint64_t) i)] = (int32_t) i;
    return id;
}

/// rt/draft_vocab.bin is `n * 4` bytes (token ids): its row count, 0 when absent or not a whole number of ids.
inline int64_t draft_vocab_rows(uint64_t file_bytes) { return file_bytes >= 4 && file_bytes % 4 == 0 ? (int64_t) (file_bytes / 4) : 0; }
/// The VRAM the draft head's token subset takes: its rows of `head_row_bytes` plus the ids; 0 without the file.
inline uint64_t draft_vocab_bytes(const std::string& path, uint64_t head_row_bytes) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return 0;
    std::fseek(f, 0, SEEK_END);
    const long size = std::ftell(f);
    std::fclose(f);
    return size >= 4 && size % 4 == 0 ? (uint64_t) (size / 4) * head_row_bytes + (uint64_t) size : 0;
}

/// Coupled draft sampling: token id -> its index in the draft head's subset (-1: not in it), for the penalties.
inline std::vector<int32_t> build_inverse_map(const std::vector<int32_t>& subset, int64_t n_vocab) {
    std::vector<int32_t> inv((size_t) n_vocab, -1);
    for (size_t i = 0; i < subset.size(); ++i)
        if (subset[i] >= 0 && subset[i] < n_vocab && inv[(size_t) subset[i]] < 0) inv[(size_t) subset[i]] = (int32_t) i;
    return inv;
}

/// ARCHI_MTP_TOP2: the index of the runner-up of `logits[0, nv)`, -1 when there is none.
inline int64_t runner_up(const float* logits, int64_t nv) {
    int64_t b1 = -1, b2 = -1;
    for (int64_t i = 0; i < nv; ++i) {
        const float v = logits[(size_t) i];
        if (b1 < 0 || v > logits[(size_t) b1]) { b2 = b1; b1 = i; }
        else if (b2 < 0 || v > logits[(size_t) b2]) b2 = i;
    }
    return b2;
}

// ---- 4. staging -------------------------------------------------------------------------------------------------

/// One cell's step record (cell, cell + 1, (cell + 1) / 4, cell + 1).
inline void fill_step_record(int32_t* s, int64_t cell) {
    s[0] = (int32_t) cell;
    s[1] = (int32_t) (cell + 1);
    s[2] = (int32_t) ((cell + 1) / 4);
    s[3] = (int32_t) (cell + 1);
}
/// Row `row` of the staged step records and the rope positions (every head at `cell`).
inline void put_step_row(int32_t* h_step, int32_t* h_pos, int64_t n_head, int row, int64_t cell) {
    fill_step_record(h_step + (size_t) row * 4, cell);
    for (int64_t h = 0; h < n_head; ++h) h_pos[(size_t) row * (size_t) n_head + (size_t) h] = (int32_t) cell;
}

/// A round's rows: the T catch-up cells p + t (step rows 0..T-1), then draft 0's cell in step row 2 * max_t - 1 and
/// draft j's in row max_t + j - 1.  `cell_of(j)`: draft j's cell (p + a + j; the coupled sampler may differ).
template <class CellFn>
void stage_round_rows(int32_t* h_tok, int32_t* h_step, int32_t* h_pos, int64_t n_head, const int32_t* tokens, int T, int n_steps,
                      int max_t, CellFn cell_of, int64_t p) {
    for (int t = 0; t < T; ++t) {
        h_tok[t] = tokens[t];
        put_step_row(h_step, h_pos, n_head, t, p + t);
    }
    put_step_row(h_step, h_pos, n_head, 2 * max_t - 1, cell_of(0));
    for (int j = 1; j < n_steps; ++j) put_step_row(h_step, h_pos, n_head, max_t + j - 1, cell_of(j));
}

/// A prompt's `n` rows' records, in the order the device upload takes them: n tokens, n step records, n position rows.
inline int64_t prefill_record_ints(int64_t n, int64_t n_head) { return n * (1 + 4 + n_head); }
inline void build_prefill_records(int32_t* tk, int64_t n, int64_t n_head, int64_t cell0, const int32_t* next_tokens) {
    int32_t* stp = tk + n;
    int32_t* ps = stp + 4 * n;
    for (int64_t i = 0; i < n; ++i) {
        tk[i] = next_tokens[i];
        fill_step_record(stp + i * 4, cell0 + i);
        for (int64_t h = 0; h < n_head; ++h) ps[i * n_head + h] = (int32_t) (cell0 + i);
    }
}

// ---- 5. the draft chain and the prefill loops -------------------------------------------------------------------

/// One draft() call after its rows are staged.  `Ops` (the engine's side):
///   bool launch_round(); bool launch_step(int j); void idle(); State stream_state(); bool sync();
///   void prefetch(int32_t tok); void progress(); void record_top2(int j); void after_sync(int n_drafts);
///   const char* last_error();
struct DraftRun {
    volatile int32_t* h_out = nullptr;   ///< the mapped drafts (written last, after their probability), -1 until written
    volatile float* h_prob = nullptr;
    const int32_t* tokens = nullptr;
    int max_steps = 0, max_t = 0, a = 0;
    int32_t* drafts = nullptr;
    float* probs = nullptr;              ///< the caller's probabilities (null: none kept)
    float* pr = nullptr;                 ///< where the chain keeps them for `more` (the caller's, or its own scratch)
    bool timing = false, top2 = false;
    /// Phase 14 D1: the caller proves nothing the host or the next stage reads can still be written by the chain's last
    /// graph once its last mapped token is visible (the last kernel is mtp_select; no side branch, no forcing/coupled
    /// kernel, no stage profile): the closing stream sync is skipped.  Default false = the original sync.
    bool skip_final_sync = false;
};

/// The round, then steps while the window's rule (`more`) wants another draft; each draft is read once its token
/// reaches the mapped row, not after a stream sync, so the next step starts sooner.  `n_out`: the drafts made.
template <class Ops, class More>
bool run_draft_chain(Ops& o, const DraftRun& r, const More& more, DraftStepStats& dss, Clock::time_point t0,
                     std::string& err, int& n_out) {
    // Phase 14 D1: no stream_idle probe right after a launch (a L0 query that costs host time before the GPU starts); the
    // watchdog in wait_step polls the stream every 4096 spins instead of every 1024
    const bool opt = m14_mtp_opt();
    const uint32_t watch_mask = opt ? 4095u : 1023u;
    auto wait_step = [&](int j) {
        uint32_t spins = 0;
        while (r.h_out[j] < 0) {
            cpu_relax();
            if ((++spins & watch_mask) != 0) continue;
            const State st = o.stream_state();
            if (st == State::Failed) { err = std::string("mtp draft: ") + o.last_error(); return false; }
            if (st == State::Done) break;
        }
        return true;
    };
    const bool dst = r.timing;
    const Clock::time_point tl0 = Clock::now();
    if (dst) dss.stage += ms_between(t0, tl0);
    if (!o.launch_round()) { err = std::string("mtp draft: ") + o.last_error(); return false; }
    const Clock::time_point tl1 = Clock::now();
    if (!opt) o.idle();
    o.prefetch(r.tokens[r.a]);
    if (dst) { dss.r_launch += ms_between(tl0, tl1); dss.r_ple += ms_since(tl1); }
    o.progress();   // upstream #2065: a stall here read as the verify window before it
    if (!wait_step(0)) return false;
    if (dst) { const double d = ms_since(tl0); dss.round += d; dss.round_max = std::max(dss.round_max, d); }
    r.drafts[0] = r.h_out[0];
    if (r.top2) { o.sync(); o.record_top2(0); }
    r.pr[0] = r.h_prob[0];
    int n = 1;
    // the chain continues while the window's rule wants another draft after the ones made
    for (int j = 1; j < r.max_steps && (!more || more(j, r.pr)); ++j) {
        const Clock::time_point tlj = Clock::now();
        if (!o.launch_step(j)) { err = std::string("mtp draft step: ") + o.last_error(); return false; }
        const Clock::time_point tlj1 = Clock::now();
        if (!opt) o.idle();
        o.prefetch(r.drafts[j - 1]);
        if (dst) { dss.s_launch += ms_between(tlj, tlj1); dss.s_ple += ms_since(tlj1); }
        if (!wait_step(j)) return false;
        if (dst) { const double d = ms_since(tlj); dss.step += d; dss.step_max = std::max(dss.step_max, d); ++dss.steps; }
        r.drafts[j] = r.h_out[j];
        if (r.top2) { o.sync(); o.record_top2(j); }
        r.pr[j] = r.h_prob[j];
        ++n;
    }
    o.prefetch(r.drafts[n - 1]);
    const Clock::time_point ts0 = Clock::now();
    if (!(opt && r.skip_final_sync && !r.top2 && !dst) && !o.sync()) { err = std::string("mtp draft: ") + o.last_error(); return false; }
    o.after_sync(n);
    if (dst) finish_round_stats(dss, ts0, t0);
    for (int j = n; j < r.max_t - 1; ++j) { r.drafts[j] = 0; if (r.probs) r.probs[j] = 0.0f; }
    n_out = n;
    return true;
}

/// Prefill, E-4: every group's records are already on the device; each group is device copies and a graph on the one
/// stream.  `Ops`: bool capture_dev(int T, std::string& err); bool launch_dev(int64_t c, int T) (the copies and the
/// graph; false: the engine's error in `last_error()`); const char* last_error().
template <class Ops>
bool prefill_groups_dev(Ops& o, int64_t n, int64_t cell0, int max_t, int64_t skip_below, std::string& err) {
    for (int64_t c = 0; c < n; c += max_t) {
        const int T = (int) std::min<int64_t>(max_t, n - c);
        if (cell0 + c + T <= skip_below) continue;   // cells the window can never reach again need no K/V
        if (!o.capture_dev(T, err)) return false;
        if (!o.launch_dev(c, T)) { err = std::string("mtp prefill: ") + o.last_error(); return false; }
    }
    return true;
}

/// Prefill, the per-group loop: a group of <= max_t rows staged in mapped memory and synced before the next.
/// `Ops`: bool capture(int T, std::string& err); bool launch_sync(int64_t c, int T); const char* last_error().
template <class Ops>
bool prefill_groups_staged(Ops& o, int32_t* h_tok, int32_t* h_step, int32_t* h_pos, int64_t n_head, const int32_t* next_tokens,
                           int64_t n, int64_t cell0, int max_t, int64_t skip_below, std::string& err) {
    for (int64_t c = 0; c < n; c += max_t) {
        const int T = (int) std::min<int64_t>(max_t, n - c);
        if (cell0 + c + T <= skip_below) continue;
        if (!o.capture(T, err)) return false;
        for (int t = 0; t < T; ++t) {
            h_tok[t] = next_tokens[c + t];
            put_step_row(h_step, h_pos, n_head, t, cell0 + c + t);
        }
        if (!o.launch_sync(c, T)) { err = std::string("mtp prefill: ") + o.last_error(); return false; }
    }
    return true;
}

// ---- 6. the pipelined chain -------------------------------------------------------------------------------------

/// chain_launch's argument rules (n_force <= 16 forced tokens, outputs up to max_t - 1).
inline bool chain_args_ok(int T, int a, int n_out, int n_force, int max_t) {
    return !(T < 1 || T > max_t || a < 0 || a >= T || n_out < 1 || n_out > max_t - 1 || n_force < 0 || n_force > n_out ||
             n_force > 16);
}
/// The forced tokens' mapped record: the first n_force given, the rest -1 (the step's own pick).
inline void stage_forced(int32_t* h_force, const int32_t* force, int n_force) {
    for (int j = 0; j < 16; ++j) h_force[j] = j < n_force ? force[j] : -1;
}

/// The round and its steps back to back, no host wait, an event after each of the first `n_early` outputs and one at
/// the end.  `Ops`: bool launch_round(int T); bool launch_step(int j); bool record_step_event(int j);
/// bool record_chain_event(); const char* last_error().  `early` gets the clamped event count.
template <class Ops>
bool launch_chain(Ops& o, int T, int n_out, int n_early, int& early, std::string& err) {
    early = std::max(0, std::min(n_early, n_out));
    bool ok = o.launch_round(T);
    if (ok && early >= 1) ok = o.record_step_event(0);
    for (int j = 1; ok && j < n_out; ++j) {
        ok = o.launch_step(j);
        if (ok && j < early) ok = o.record_step_event(j);
    }
    if (!ok || !o.record_chain_event()) {
        err = std::string("mtp chain: ") + o.last_error();
        return false;
    }
    return true;
}

/// The chain's host-side state, as views of the drafter's members.
struct ChainRefs {
    bool& live;
    int &n, &early, &seen;
    int32_t* tok;   ///< 8 entries
    float* prob;
};

/// How many of the first `early` outputs have landed in tok/prob (all once the chain is done); -1: an error.
/// `Ops`: State step_state(int j); const char* last_error().
template <class Ops>
int chain_outputs_ready(const ChainRefs& c, Ops& o, const volatile int32_t* h_out, const volatile float* h_prob, std::string& err) {
    if (!c.live) return c.n;
    while (c.seen < c.early) {
        const State st = o.step_state(c.seen);
        if (st == State::Failed) { err = std::string("mtp chain: ") + o.last_error(); return -1; }
        if (st == State::Pending) break;
        c.tok[c.seen] = h_out[c.seen];
        c.prob[c.seen] = h_prob[c.seen];
        ++c.seen;
    }
    return c.seen;
}

/// 1: every output is in tok/prob; 0: still running; -1: an error.  `Ops`: State chain_state(); const char* last_error().
template <class Ops>
int chain_poll(const ChainRefs& c, Ops& o, const volatile int32_t* h_out, const volatile float* h_prob, std::string& err) {
    if (!c.live) return 1;
    const State st = o.chain_state();
    if (st == State::Failed) { err = std::string("mtp chain: ") + o.last_error(); return -1; }
    if (st == State::Pending) return 0;
    c.live = false;
    for (int j = 0; j < c.n; ++j) { c.tok[j] = h_out[j]; c.prob[j] = h_prob[j]; }
    for (int j = c.n; j < 8; ++j) { c.tok[j] = 0; c.prob[j] = 0.0f; }
    return 1;
}

}  // namespace archi_own::mtp_driver_b70
