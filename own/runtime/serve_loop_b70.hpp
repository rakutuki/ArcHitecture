// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/serve_loop_b70.hpp - ArcHitecture M7-3 (Track C): the host control plane of `strata generate --serve`,
// split out of src/program/generate.cpp.  Header only, C++20, standard library plus runtime/serve_protocol_b70.hpp; no
// GPU, no strata/ header, no <windows.h> (the Windows descriptor read uses <io.h>).  Every callback is a function pointer
// plus a `void* ctx`: nothing here allocates a std::function.
//
//   * StdinCommandQueue   the detached stdin reader (read(2) on the descriptor, not std::cin) with a complete shared_ptr
//                         closure, '\r' stripping on every line, the STOP flag, the line queue and the mid-prefill
//                         BSTOP / BYIELD look-ahead.  The reader function can be replaced, so a test feeds it a script.
//   * ShortReadCost      which way a short part of a prompt is read (verify windows or the batched path).
//   * PromptCutPlanner   when a prompt's chunk boundary takes a periodic or a tail checkpoint, and which checkpoint
//                         leaves when there are too many (LRU / --prompt-cache-spread; the victim rules are injected).
//   * JobThread          the --adapt-async background worker, AdaptPhase / adapt_round_due its round state.
//   * adapt_* knobs      ARCHI_ADAPT_NOWAIT / ARCHI_ADAPT_LAG / ARCHI_ADAPT_CUT.
//   * BusyScope          the watchdog's "a request is running" guard.
//   * ServeLoopDriver    the head of the command loop: which line is read, when the slots decode instead, BSTOP, BYIELD,
//                         BGEN -> GEN, QUIT and VRAM; what is left (SAVE, RESTORE, GEN, GENI) is handed back.
//
// The behaviour is that of generate.cpp's original inline code, line for line; only where each piece lives changed.
#pragma once

#include "runtime/serve_protocol_b70.hpp"
#include "runtime/env_b70.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

namespace archi_own::serve_loop_b70 {

// ---- stdin -----------------------------------------------------------------------------------------------------------

/// The server's lines, read on their own thread so a STOP reaches a request that is still running (the client went away,
/// or pressed Esc): the flag is checked between prompt chunks and between verify windows.
///
/// The reader is detached and may sit in read(2) past QUIT (the server writes more, or closes stdin, while main returns
/// and the process exits), so everything it touches is in the shared State it owns a reference to - never the queue
/// object, main's locals or the host's ops (a line or EOF after QUIT locked a destroyed mutex, upstream 6339e861).  The
/// one thing the caller must keep alive is whatever its own `read_ctx` / `init_ctx` point at.
class StdinCommandQueue {
public:
    /// read(2)-like: bytes read, 0 at EOF, < 0 on error (errno EINTR is retried).
    using ReadFn = std::ptrdiff_t (*)(void* ctx, char* buf, std::size_t n);
    /// Runs first on the reader thread (the host names and pins it).
    using ThreadInitFn = void (*)(void* ctx);

    struct Config {
        ReadFn read_fn = nullptr;           ///< nullptr: read(2) / _read on descriptor 0
        void* read_ctx = nullptr;
        ThreadInitFn thread_init = nullptr;
        void* init_ctx = nullptr;
    };

    /// descriptor 0: read(2), not std::cin (glibc's exit() flushes every stdio stream and waits for stdin's lock, which
    /// getline holds while it waits for input - an engine ending on an error would hang in exit() on Linux).
    static std::ptrdiff_t read_fd0(void*, char* buf, std::size_t n) {
#if defined(_WIN32)
        return (std::ptrdiff_t) _read(0, buf, (unsigned) n);
#else
        return (std::ptrdiff_t) ::read(0, buf, n);
#endif
    }

    StdinCommandQueue() : st_(std::make_shared<State>()) {}

    /// Starts the detached reader.  Call once.
    void start(const Config& cfg) {
        std::thread([st = st_, cfg] { reader_main(st, cfg); }).detach();
    }

    std::atomic<bool>& stop_flag() { return st_->stop_req; }
    bool stop_requested() const { return st_->stop_req.load(); }
    void clear_stop() { st_->stop_req.store(false); }

    /// Blocks for the next line; false at EOF with nothing left.
    bool next_line(std::string& out) {
        std::unique_lock<std::mutex> lk(st_->mu);
        st_->cv.wait(lk, [&] { return !st_->lines.empty() || st_->eof; });
        if (st_->lines.empty()) return false;
        out = std::move(st_->lines.front());
        st_->lines.pop_front();
        return true;
    }

    /// The next line when one waits.
    bool try_pop(std::string& out) {
        std::lock_guard<std::mutex> lk(st_->mu);
        if (st_->lines.empty()) return false;
        out = std::move(st_->lines.front());
        st_->lines.pop_front();
        return true;
    }

    std::size_t pending() const {
        std::lock_guard<std::mutex> lk(st_->mu);
        return st_->lines.size();
    }

    using SlotFn = void (*)(void* ctx, int slot);

    /// Between two chunks of a prompt: a BSTOP <slot> that came meanwhile ends its slot at its next window (`on_bstop`),
    /// a BYIELD <slot> is for this read (`on_byield`; with several, the callback sees each in order).  Both lines leave
    /// the queue; every other line stays where it is.  The callbacks run under the queue's lock, as the original loop's
    /// body did.
    void drain_prompt_controls(SlotFn on_bstop, SlotFn on_byield, void* ctx) {
        std::lock_guard<std::mutex> lk(st_->mu);
        for (auto it = st_->lines.begin(); it != st_->lines.end();) {
            if (it->rfind("BSTOP ", 0) == 0) {
                const int b = (int) std::strtol(it->c_str() + 6, nullptr, 10);
                if (on_bstop != nullptr) on_bstop(ctx, b);
                it = st_->lines.erase(it);
            } else if (it->rfind("BYIELD ", 0) == 0) {
                const int ys = (int) std::strtol(it->c_str() + 7, nullptr, 10);
                if (on_byield != nullptr) on_byield(ctx, ys);
                it = st_->lines.erase(it);
            } else {
                ++it;
            }
        }
    }

private:
    struct State {
        std::atomic<bool> stop_req{false};
        mutable std::mutex mu;
        std::condition_variable cv;
        std::deque<std::string> lines;
        bool eof = false;
    };

    static void reader_main(const std::shared_ptr<State>& st, Config cfg) {
        if (cfg.thread_init != nullptr) cfg.thread_init(cfg.init_ctx);
        const ReadFn rd = cfg.read_fn != nullptr ? cfg.read_fn : &read_fd0;
        std::string l, buf;
        char chunk[4096];
        auto getline_fd = [&](std::string& out) -> bool {
            for (;;) {
                const std::size_t nlpos = buf.find('\n');
                if (nlpos != std::string::npos) {
                    out.assign(buf, 0, nlpos);
                    buf.erase(0, nlpos + 1);
                    return true;
                }
                const std::ptrdiff_t n = rd(cfg.read_ctx, chunk, sizeof chunk);
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) {
                    if (buf.empty()) return false;
                    out.swap(buf);
                    buf.clear();
                    return true;
                }
                buf.append(chunk, (std::size_t) n);
            }
        };
        while (getline_fd(l)) {
            serve_proto::strip_cr(l);
            if (l == "STOP") { st->stop_req.store(true); continue; }
            std::lock_guard<std::mutex> lk(st->mu);
            st->lines.push_back(l);
            st->cv.notify_one();
        }
        std::lock_guard<std::mutex> lk(st->mu);
        st->eof = true;
        st->cv.notify_one();
    }

    std::shared_ptr<State> st_;
};

// ---- --serve's short reads ---------------------------------------------------------------------------------------------

/// A short text part of a prompt (a chat's new message) goes through the verify windows when that costs less than the
/// batched prompt path.  A window token costs its share of a decode window, and every row of a window calls its own
/// experts, so it costs more where more of them miss VRAM; the batched path costs a fixed part (the slots it borrows and
/// refills, a run over the layers) and a little per token.  Measured 2026-10-10 (IQ3_XXS, 1K context): a window token
/// 6.5 ms on the B70 and 12.5 ms on the RTX 4070 and the RX 9060 XT, the batched path 135-150 ms + 3.5-5 ms a token on
/// all three, so the windows pay up to ~50 tokens on the B70 and ~20 on the other two.  No constant fits every card: the
/// serve loop measures both paths as it reads and picks the cheaper one per part.
struct ShortReadCost {
    // Both paths' costs grow with where the read starts (the attention over the context before it), so a reading is
    // kept with its position and a prediction uses only those within a factor of 2 of it: on the RTX 4070 at 64K a
    // 20-token batched read took 357 ms against 240 ms through the windows, where at 1K it was the faster one.
    struct Win { double ms_tok; int64_t pos; };
    struct Bat { int64_t tokens; double ms; int64_t pos; };
    std::vector<Win> win_ms_tok;                          ///< the last window reads, ms a token
    std::vector<Bat> batched;                             ///< the last batched reads (ms with lend and refill)
    bool win_seen = false, batched_seen = false;          ///< each path's first read (JIT, first uploads) is left out
    int64_t said = -1;                                    ///< the limit last written to the log
    static constexpr std::size_t kKeep = 32;
    static constexpr int64_t kMaxShort = 1024;            ///< longer reads say nothing about the fixed part
    static constexpr int64_t kMaxWindows = 256;           ///< the windows never take a longer part
    static constexpr int kTrust = 3;                      ///< reads of each path before they decide
    static constexpr double kExploreMs = 100;             ///< a part the windows would take this long is tried batched
    /// ... while the read starts this early: at 64K a batched try of 20-27 tokens took 470-505 ms against 300 ms
    /// through the windows on the RTX 4070 (2026-10-11), and each try is a request that waits longer
    static constexpr int64_t kExploreUpTo = 16384;

    /// Two positions within a factor of 2 of each other (was `near`, a macro of windows.h's 16-bit pointer qualifiers).
    static bool close_pos(int64_t a, int64_t b) { return a <= 2 * std::max<int64_t>(b, 1) && b <= 2 * std::max<int64_t>(a, 1); }
    void add_windows(int64_t tokens, double ms, int64_t pos) {
        if (tokens <= 0) return;
        if (!win_seen) { win_seen = true; return; }
        win_ms_tok.push_back({ms / (double) tokens, pos});
        if (win_ms_tok.size() > kKeep) win_ms_tok.erase(win_ms_tok.begin());
    }
    void add_batched(int64_t tokens, double ms, int64_t pos) {
        if (tokens <= 0 || tokens > kMaxShort) return;
        if (!batched_seen) { batched_seen = true; return; }
        batched.push_back({tokens, ms, pos});
        if (batched.size() > kKeep) batched.erase(batched.begin());
    }
    /// a window token's ms near `pos`: the median of the recent reads there (-1 before kTrust of them)
    double window_ms(int64_t pos) const {
        std::vector<double> v;
        for (const Win& w : win_ms_tok)
            if (close_pos(w.pos, pos)) v.push_back(w.ms_tok);
        if ((int) v.size() < kTrust) return -1;
        std::nth_element(v.begin(), v.begin() + (long) v.size() / 2, v.end());
        return v[v.size() / 2];
    }
    int batched_near(int64_t pos) const {
        return (int) std::count_if(batched.begin(), batched.end(), [&](const Bat& x) { return close_pos(x.pos, pos); });
    }
    /// the batched path's ms for `tokens` near `pos`: a least-squares line through the recent reads there (flat with
    /// one length only)
    double batched_ms(int64_t tokens, int64_t pos) const {
        double n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (const Bat& x : batched) {
            if (!close_pos(x.pos, pos)) continue;
            const double k = (double) x.tokens;
            n += 1; sx += k; sy += x.ms; sxx += k * k; sxy += k * x.ms;
        }
        if (n == 0) return 0.0;
        const double den = n * sxx - sx * sx;
        double slope = den > 1e-9 ? (n * sxy - sx * sy) / den : 0.0;
        slope = std::max(slope, 0.0);
        const double fixed = std::max((sy - slope * sx) / n, 0.0);
        return fixed + slope * (double) tokens;
    }
    /// whether `tokens` fresh text tokens from `pos` go through the windows; `limit` is --short-read (or its default)
    bool windows(int64_t tokens, int64_t limit, bool given, int64_t pos) const {
        const double w = window_ms(pos);
        if (given || w < 0) return tokens <= limit;
        if (tokens > kMaxWindows) return false;
        if (batched_near(pos) < kTrust)
            return pos <= kExploreUpTo && w * (double) tokens >= kExploreMs ? false : tokens <= limit;
        return w * (double) tokens <= batched_ms(tokens, pos);
    }
    /// the longest part the windows take now near `pos` (for the log), or -1 before both paths are measured there
    int64_t limit_now(int64_t pos) const {
        const double w = window_ms(pos);
        if (w < 0 || batched_near(pos) < kTrust) return -1;
        int64_t k = 0;
        while (k < kMaxWindows && w * (double) (k + 1) <= batched_ms(k + 1, pos)) ++k;
        return k;
    }
};

// ---- prompt cuts and checkpoints -----------------------------------------------------------------------------------------

/// What the conversation cache knows of one checkpoint when a victim is chosen.
struct CheckpointMeta {
    int64_t len = 0;       ///< the tokens it covers
    uint64_t used = 0;     ///< its LRU stamp
    bool pinned = false;   ///< pin=N: never the victim
};

/// The two victim rules (include/strata/program/conv_cache.hpp), injected so this header does not include it.
struct VictimRules {
    /// --prompt-cache-spread: the victim leaves the smallest gap for its distance from the newest
    std::size_t (*spread)(const int64_t* lens, const uint64_t* stamps, std::size_t n, int64_t cap, const bool* tail,
                          const bool* pinned) = nullptr;
    /// the pinned root, then least recently used
    std::size_t (*lru)(const uint64_t* stamps, std::size_t n, int64_t cap, const bool* tail, const bool* pinned) = nullptr;
};

struct PromptCutPlanner {
    /// A periodic checkpoint is due at a chunk boundary `done` (--prompt-cache-every tokens from where the request
    /// resumed: `next_check`).
    static bool periodic_due(int64_t every, int64_t done, int64_t next_check) { return every > 0 && done >= next_check; }

    /// The one extra near-tail checkpoint (--prompt-cache-tail), kept in the prefill's own chunk geometry: it serves a
    /// branch whose shared prefix ends before the final cached state.  `chunk_tokens` is this chunk's real size (--prefill
    /// auto chunks differ from --prefill-chunk).
    static bool tail_due(bool tail_opt, int64_t prompt_cache, int64_t every, bool multi_gpu, bool tail_saved,
                         int64_t total, int64_t done, int64_t short_read, int64_t chunk_tokens) {
        return tail_opt && prompt_cache > 0 && every > 0 && !multi_gpu && !tail_saved &&
               total - done > std::max<int64_t>(1, short_read) && total - done <= chunk_tokens;
    }

    /// A checkpoint of `L` tokens may start a request of `n` tokens (the last token is always the first window).
    static bool prefix_len_ok(int64_t L, int64_t n) { return !(L < 1 || L > n - 1); }

    /// `pre[0, L)` equals `ids[0, L)` (the ids are wider than the checkpoint's int32).
    template <class Pre, class Ids>
    static bool prefix_equal(const Pre& pre, const Ids& ids, int64_t L) {
        for (int64_t i = 0; i < L; ++i)
            if ((int32_t) ids[(std::size_t) i] != (int32_t) pre[(std::size_t) i]) return false;
        return true;
    }

    /// Which of `n` checkpoints leaves when more than `cap` are kept.  `tail_len`: the length of the one tail
    /// checkpoint alive (-1: none); the tail leaves before a periodic one.  The pin=N prefix is never the victim (the
    /// flags exist only when one is pinned: nothing changes without).  `spread` selects --prompt-cache-spread.
    static std::size_t pick_victim(const CheckpointMeta* metas, std::size_t n, int64_t cap, int64_t tail_len, bool spread,
                                   const VictimRules& rules) {
        std::vector<uint64_t> stamps(n);
        std::unique_ptr<bool[]> tail_flags = std::make_unique<bool[]>(n);
        bool any_pin = false;
        for (std::size_t i = 0; i < n; ++i) {
            stamps[i] = metas[i].used;
            tail_flags[i] = tail_len >= 0 && metas[i].len == tail_len;
            any_pin = any_pin || metas[i].pinned;
        }
        std::unique_ptr<bool[]> pin_flags;
        if (any_pin) {
            pin_flags = std::make_unique<bool[]>(n);
            for (std::size_t i = 0; i < n; ++i) pin_flags[i] = metas[i].pinned;
        }
        std::vector<int64_t> lens(n);
        for (std::size_t i = 0; i < n; ++i) lens[i] = metas[i].len;
        return spread ? rules.spread(lens.data(), stamps.data(), n, cap, tail_flags.get(), pin_flags.get())
                      : rules.lru(stamps.data(), n, cap, tail_flags.get(), pin_flags.get());
    }
};

// ---- --adapt-async ---------------------------------------------------------------------------------------------------------

/// #463's A/B: ARCHI_ADAPT_NOWAIT=1 lets a verify window start before the adaptive tier's copies have landed (0.1.37)
inline bool adapt_nowait() {
    static const bool v = [] { const char* e = archi::env::get("ARCHI_ADAPT_NOWAIT"); return e && e[0] == '1'; }();
    return v;
}

/// #463 without the stall (upstream d69424c9, #764): a verify window takes the adaptive tier's previous swaps only once
/// they are this many windows old, and then waits for their copies (which have landed by then).  Default 2;
/// ARCHI_ADAPT_LAG=1 is #463's (the very next window waits for the copies).  The batch paths are not lagged.
inline int adapt_lag() {
    static const int v = [] {
        const char* e = archi::env::get("ARCHI_ADAPT_LAG");
        return e ? std::max(1, (int) std::strtol(e, nullptr, 10)) : 2;
    }();
    return v;
}

/// A window that may start before the adaptive tier's swaps reach the device's residency table (ARCHI_ADAPT_NOWAIT=1,
/// ARCHI_ADAPT_LAG > 1) plans every layer on the host: the device-side plan and the resident graph read that table and
/// would take an expert the host already evicted as resident.
inline bool adapt_device_table_lags() { return adapt_nowait() || adapt_lag() > 1; }

/// Whether a decode window ends at the adaptive tier's next position (#152).  A swap moves experts between the CPU and
/// the GPU, and the window is cut there so every row sees the same residency whatever the window size - needed only
/// where the two sides round differently.  ARCHI_ADAPT_CUT=0|1 forces it; otherwise `layout_cuts` (the expert layout's
/// answer: true when any layer's two sides round differently and it is not a trellis layer) decides, once.
inline bool adapt_cuts_windows(bool (*layout_cuts)(void* ctx), void* ctx) {
    static const bool v = [&] {
        const char* e = archi::env::get("ARCHI_ADAPT_CUT");
        if (e && *e) return e[0] != '0';
        return layout_cuts != nullptr ? layout_cuts(ctx) : true;
    }();
    return v;
}

/// The asynchronous tier's round, one step at a time: 1 choose (Pick), 2 the evicted experts leave the plan and the new
/// ones are copied in (CopyBack, SwapIn), 3 the RAM moves behind a fence (RamFence), 4 the flip (Commit).
enum class AdaptPhase { Idle, Pick, CopyBack, SwapIn, RamFence, Commit };

/// Whether a round starts now: `windows_seen` ticks since the process began, `last_round` the tick the last one started.
inline bool adapt_round_due(bool drain, int64_t windows_seen, int64_t last_round, int64_t every) {
    return !(drain || windows_seen - last_round < every);
}

/// --adapt-async: one background job at a time (the asynchronous adaptive tier's copies and memcpys).  `post` hands it
/// over, `idle` says whether it has finished; the owner never posts while a job runs.  The posted callable must outlive
/// the job (the owner keeps it in a local that lives as long as the thread).
class JobThread {
public:
    using JobFn = void (*)(void* ctx);
    /// Runs first on the job thread: ARCHI_ADAPT_JOB_CPU (`env_cpu`, -1 when unset; `env_given` says it was set) - the
    /// host pins the thread (off the host's core and the pool's), or with no variable lets --aux-cpus place it.
    using InitFn = void (*)(void* ctx, int env_cpu, bool env_given);

    explicit JobThread(InitFn init = nullptr, void* init_ctx = nullptr)
        : init_(init), init_ctx_(init_ctx), th_([this] { loop(); }) {}
    ~JobThread() {
        { std::lock_guard<std::mutex> lk(mu_); quit_ = true; }
        cv_.notify_one();
        th_.join();
    }
    JobThread(const JobThread&) = delete;
    JobThread& operator=(const JobThread&) = delete;

    void post(JobFn fn, void* ctx) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            job_ = fn;
            job_ctx_ = ctx;
            has_ = true;
            done_.store(false, std::memory_order_release);
        }
        cv_.notify_one();
    }
    /// `f` is called as f() on the job thread; it is not copied.
    template <class F>
    void post(F& f) {
        post([](void* c) { (*static_cast<F*>(c))(); }, static_cast<void*>(&f));
    }
    template <class F>
    void post(F&&) = delete;   // a temporary would be gone before the job runs

    bool idle() const { return done_.load(std::memory_order_acquire); }
    void wait() const { while (!idle()) std::this_thread::yield(); }

private:
    void loop() {
        if (init_ != nullptr) {
            const char* c = archi::env::get("ARCHI_ADAPT_JOB_CPU");
            init_(init_ctx_, c != nullptr ? (int) std::strtol(c, nullptr, 10) : -1, c != nullptr);
        }
        for (;;) {
            JobFn f = nullptr;
            void* fc = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return has_ || quit_; });
                if (!has_) return;
                f = job_;
                fc = job_ctx_;
                has_ = false;
            }
            f(fc);
            done_.store(true, std::memory_order_release);
        }
    }
    std::mutex mu_;
    std::condition_variable cv_;
    JobFn job_ = nullptr;
    void* job_ctx_ = nullptr;
    InitFn init_ = nullptr;
    void* init_ctx_ = nullptr;
    bool has_ = false, quit_ = false;
    std::atomic<bool> done_{true};
    std::thread th_;   // last: started once the members above exist
};

// ---- the request guard -------------------------------------------------------------------------------------------------

/// The watchdog watches a request from the moment it is read until its iteration ends, whichever way it ends.
class BusyScope {
public:
    struct Hooks {
        void (*enter)(void* ctx) = nullptr;
        void (*leave)(void* ctx) = nullptr;
        void* ctx = nullptr;
        /// M7-4 (A4): optional; called with busy=true after `enter` and busy=false after `leave` (same ctx).  The engine
        /// pauses the background host pin while a request runs and resumes it when the request ends.
        void (*on_busy_change)(void* ctx, bool busy) = nullptr;
    };
    explicit BusyScope(const Hooks& h) : h_(h) {
        if (h_.enter != nullptr) h_.enter(h_.ctx);
        if (h_.on_busy_change != nullptr) h_.on_busy_change(h_.ctx, true);
    }
    ~BusyScope() {
        if (h_.leave != nullptr) h_.leave(h_.ctx);
        if (h_.on_busy_change != nullptr) h_.on_busy_change(h_.ctx, false);
    }
    BusyScope(const BusyScope&) = delete;
    BusyScope& operator=(const BusyScope&) = delete;
private:
    Hooks h_;
};

// ---- the command loop's head ---------------------------------------------------------------------------------------------

/// What the engine does for the loop; every member is a function pointer taking `ctx`.  Hooks the engine has nothing
/// for may stay null (the driver then takes the "nothing to do" answer given at each).
struct ServeLoopOps {
    void* ctx = nullptr;
    /// --batch slots decoding, or a pipelined round in flight: they step while no line waits.  null: false.
    bool (*work_pending)(void* ctx) = nullptr;
    /// One step of that work (and the stages' short sleep); false: the engine ends (exit code 1).
    bool (*pump)(void* ctx) = nullptr;
    /// A request line is about to start while work was pending (the pipelined groups finish first); false: end.
    bool (*drain_for_request)(void* ctx) = nullptr;
    /// BSTOP <slot>: ends that slot at its next batch window (the host checks the range).
    void (*bstop)(void* ctx, int slot) = nullptr;
    /// A command may touch the expert cache: the adaptive tier's round in flight lands first; false: ERR + end.
    bool (*adapt_drain)(void* ctx) = nullptr;
    /// Forgets the slot the last BGEN admitted (every line starts without one).
    void (*admit_reset)(void* ctx) = nullptr;
    /// BGEN / BGENI: whether `slot` is a free batch slot.  null: no.
    bool (*slot_free)(void* ctx, long slot) = nullptr;
    /// BGEN / BGENI accepted: remember the slot and its max_new.
    void (*admit)(void* ctx, int slot, long long max_new) = nullptr;
    /// The --batch value, for the BGEN refusal's text.
    int (*batch_option)(void* ctx) = nullptr;
    /// Between requests (not at QUIT when `quit`): the periodic expert-profile save and the saved conversations' expiry.
    void (*maintenance)(void* ctx, bool quit) = nullptr;
    /// Whether batch slots are decoding (VRAM refuses then).
    bool (*batch_decoding)(void* ctx) = nullptr;
    /// VRAM [reserve_mib]: `err` stays empty when it was done.
    void (*vram)(void* ctx, const std::string& line, std::string& err) = nullptr;
};

enum class LoopStep {
    Continue,   ///< the line was handled (or there was none yet): read the next
    Quit,       ///< QUIT, or stdin ended: leave the loop and clean up
    Fail,       ///< the engine ends with exit code 1 (the reply line, if any, is written)
    Dispatch,   ///< a request is left for the caller: SAVE, RESTORE, GEN or GENI (or a line that is none of them)
};

/// Reads one line of the serve loop and handles what is not a request.  The sequence, and the replies' flush points, are
/// the original loop head's.  After Dispatch `line` holds the line the caller continues with (a BGEN rewritten as GEN 1)
/// and `cmd` is its classification.
class ServeLoopDriver {
public:
    ServeLoopDriver(StdinCommandQueue& q, const ServeLoopOps& ops) : q_(q), ops_(ops) {}

    LoopStep step(std::string& line, serve_proto::ServeCommand& cmd) {
        using serve_proto::CommandKind;
        const bool pending = ops_.work_pending != nullptr && ops_.work_pending(ops_.ctx);
        if (pending) {   // the slots decode while no line waits
            if (!q_.try_pop(line)) {
                if (ops_.pump != nullptr && !ops_.pump(ops_.ctx)) return LoopStep::Fail;
                return LoopStep::Continue;
            }
            // a request reads its prompt through every stage: the groups in flight finish first
            if (line.rfind("BSTOP ", 0) != 0 && ops_.drain_for_request != nullptr && !ops_.drain_for_request(ops_.ctx))
                return LoopStep::Fail;
        } else if (!q_.next_line(line)) {
            return LoopStep::Quit;
        }
        cmd = serve_proto::parse_serve_command(line);
        // --batch: BSTOP <slot> ends that slot at its next batch window; BGEN <slot> <max_new> ... reads the request's
        // prompt and first token as a GEN 1, then continues it in that slot
        if (cmd.kind == CommandKind::BStop) {
            if (ops_.bstop != nullptr) ops_.bstop(ops_.ctx, (int) cmd.slot);
            return LoopStep::Continue;
        }
        if (cmd.kind == CommandKind::BYield) return LoopStep::Continue;   // for a prompt read that has ended meanwhile
        // a command may touch the expert cache (a request lends slots, a K/V growth moves them, a session restore
        // quiesces it): a round of the asynchronous tier that the batch windows left in flight lands first
        if (ops_.adapt_drain != nullptr && !ops_.adapt_drain(ops_.ctx)) {
            std::fputs(serve_proto::format_err("an adaptive refill failed").c_str(), stdout);
            return LoopStep::Fail;
        }
        if (ops_.admit_reset != nullptr) ops_.admit_reset(ops_.ctx);
        if (cmd.kind == CommandKind::BGen || cmd.kind == CommandKind::BGenI) {
            const bool bimg = cmd.kind == CommandKind::BGenI;
            const bool free_slot = ops_.slot_free != nullptr && ops_.slot_free(ops_.ctx, cmd.slot);
            if (!free_slot || cmd.max_new < 1 || !cmd.syntax_ok) {
                const int nb = ops_.batch_option != nullptr ? ops_.batch_option(ops_.ctx) : 0;
                char buf[160];
                std::snprintf(buf, sizeof buf, "ERR BGEN: no such free slot (--batch %d) or a bad max_new\n", nb);
                std::fputs(buf, stdout);
                std::fflush(stdout);
                return LoopStep::Continue;
            }
            if (ops_.admit != nullptr) ops_.admit(ops_.ctx, (int) cmd.slot, cmd.max_new);
            line = serve_proto::bgen_to_gen_line(bimg, line, cmd.rest_pos);
            cmd = serve_proto::parse_serve_command(line);
        }
        // #477 and --conversation-save: before the next request (at QUIT: after the loop)
        if (ops_.maintenance != nullptr) ops_.maintenance(ops_.ctx, cmd.kind == CommandKind::Quit);
        if (cmd.kind == CommandKind::Quit) return LoopStep::Quit;
        if (cmd.kind == CommandKind::Vram) {   // #533: between requests, not a request
            std::string verr;
            if (ops_.batch_decoding != nullptr && ops_.batch_decoding(ops_.ctx))
                verr = "VRAM: not while batch slots are decoding";
            else if (ops_.vram != nullptr)
                ops_.vram(ops_.ctx, line, verr);
            if (!verr.empty()) std::fputs(serve_proto::format_err(verr).c_str(), stdout);
            std::fflush(stdout);
            return LoopStep::Continue;
        }
        return LoopStep::Dispatch;
    }

private:
    StdinCommandQueue& q_;
    ServeLoopOps ops_;
};

}  // namespace archi_own::serve_loop_b70
