// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/ple_reader_b70.hpp - ArcHitecture M7-4 (B1): the n-gram table read straight from the SSD, header-only.
//
// The table is never held in RAM: every row comes from an unbuffered 4 KiB read (direct_file_b70.hpp).  A token
// needs 16 rows on 16 different pages, so the API is split: `issue` as soon as the token id is known, `collect`
// before the rows are read.  Pages are deduplicated within a ticket, sorted by offset (page offsets in one ticket are
// unique, so the order is the same whichever sort runs), and kept at most `max_inflight` deep.  An 8-way
// set-associative row cache keeps the rows already fetched.
//
// THREADING: with `io_thread` one worker thread owns every file call: it submits queued jobs and reaps completions, so
// `issue` only builds jobs and wakes it.  `mu_` guards everything except `file_`, which only the worker touches (plus
// `wake`, which is thread-safe).  Without `io_thread` the caller does all of it.
//
//  * `Stats` is the reader's statistics record (fields as ReaderStatsB70 below) and `Comp` the file's completion
//    record; the engine passes its own public types so nothing is copied out.
//  * The worker thread calls `pin_thread_fn` (if set) first thing, handed in by value.
#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "direct_file_b70.hpp"

namespace archi_own::ple_reader_b70 {

inline constexpr uint32_t kRowBytes = 90;   // an IQ4_NL row; `open` takes the table's own size
inline constexpr uint32_t kPage = 4096;

/// The q-quantile (0..1) of `v` by nth_element on a copy; 0 for an empty record.
inline double percentile_of(const std::vector<float>& read_us, double q) {
    if (read_us.empty()) return 0.0;
    std::vector<float> v(read_us);
    const size_t k = (std::min)(v.size() - 1, (size_t) (q * (double) (v.size() - 1) + 0.5));
    std::nth_element(v.begin(), v.begin() + (ptrdiff_t) k, v.end());
    return v[k];
}

struct CompletionB70 {
    uint64_t tag = 0;
    uint32_t bytes = 0;
    bool ok = false;
};

struct ReaderStatsB70 {
    uint64_t requests = 0;
    uint64_t cache_hits = 0;
    uint64_t dedup_rows = 0;
    uint64_t reads = 0;
    uint64_t bytes = 0;
    double wait_us = 0;
    double submit_us = 0;
    double read_us_sum = 0;
    uint64_t late_injected = 0;
    uint64_t keepalive_reads = 0;
    double keepalive_us_max = 0;
    std::vector<float> read_us;
    double percentile(double q) const { return percentile_of(read_us, q); }
};

template <class Stats, class Comp>
class PleReaderCoreT {
public:
    using PinFn = void (*)();
    using File = archi_own::direct_file_b70::DirectFileCoreT<Comp>;

    explicit PleReaderCoreT(PinFn pin_thread_fn = nullptr) : pin_(pin_thread_fn), file_(pin_thread_fn) {}
    PleReaderCoreT(const PleReaderCoreT&) = delete;
    PleReaderCoreT& operator=(const PleReaderCoreT&) = delete;
    ~PleReaderCoreT() { close(); }

    bool open(const std::string& path, uint64_t table_offset, uint64_t n_rows, uint32_t max_inflight,
              uint64_t cache_rows, std::string& err, bool io_thread = true, uint32_t row_bytes = kRowBytes) {
        close();
        if (max_inflight == 0 || max_inflight > 1024) { err = "PleReader: max_inflight must be 1..1024"; return false; }
        if (row_bytes == 0 || row_bytes > kPage) { err = "PleReader: row_bytes must be 1..4096"; return false; }
        if (!file_.open(path, err)) return false;
        row_bytes_ = row_bytes;
        if (table_offset + n_rows * (uint64_t) row_bytes > file_.size()) {
            err = "PleReader: the table extends past the end of " + path;
            close();
            return false;
        }
        table_offset_ = table_offset;
        n_rows_ = n_rows;
        max_inflight_ = max_inflight;
        slab_ = (uint8_t*) File::alloc_aligned((size_t) max_inflight * 2 * kPage);
        if (slab_ == nullptr) { err = "PleReader: cannot allocate read buffers"; close(); return false; }
        inflight_.assign(max_inflight, Job{});
        free_slots_.clear();
        for (uint32_t s = max_inflight; s-- > 0;) free_slots_.push_back(s);
        cache_.init(cache_rows, row_bytes);
        error_.clear();
        keep_us_ = 0;
        last_issue_us_ = last_read_us_ = 0;
        rng_ = 0x9E3779B97F4A7C15ull ^ (uint64_t) archi_own::direct_file_b70::now_us();
        if (rng_ == 0) rng_ = 1;
        reset_stats();
        stop_ = false;
        threaded_ = io_thread;
        if (io_thread) {
            const PinFn pin = pin_;
            try {
                worker_ = std::thread([this, pin] {
                    if (pin != nullptr) pin();
                    worker_loop();
                });
            } catch (const std::exception& e) {
                err = std::string("PleReader: cannot create I/O worker: ") + e.what();
                close();
                return false;
            } catch (...) {
                err = "PleReader: cannot create I/O worker";
                close();
                return false;
            }
        }
        return true;
    }

    void close() {
        if (worker_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
                queue_.clear();   // unsubmitted work is dropped; in-flight reads still drain
            }
            cv_work_.notify_all();
            file_.wake();
            worker_.join();
        }
        // Outstanding reads must finish before their buffers are released (caller-thread mode, or a worker that
        // stopped on an error).
        if (file_.is_open()) {
            while (free_slots_.size() < max_inflight_) {
                Comp c[64];
                const int n = file_.wait(c, 64, -1);
                if (n == 0) break;
                for (int i = 0; i < n; ++i)
                    if (c[i].tag != File::kWakeTag) free_slots_.push_back((uint32_t) c[i].tag);
            }
        }
        file_.close();
        File::free_aligned(slab_);
        slab_ = nullptr;
        queue_.clear();
        tickets_.clear();
        delayed_.clear();
        inflight_.clear();
        free_slots_.clear();
        cache_.init(0);
        threaded_ = false;
        stop_ = false;
        keep_us_ = 0;
        last_issue_us_ = last_read_us_ = 0;
    }

    bool is_open() const { return file_.is_open(); }
    uint32_t row_bytes() const { return row_bytes_; }

    /// Start fetching `n` rows; row i's raw bytes land at `out_raw + row_bytes * i`.  Returns the ticket id.
    uint32_t issue(const uint32_t* rows, size_t n, uint8_t* out_raw) {
        std::unique_lock<std::mutex> lk(mu_, std::defer_lock);
        if (threaded_) lk.lock();
        const uint32_t id = next_ticket_++;
        if (next_ticket_ == 0) next_ticket_ = 1;
        const double now = archi_own::direct_file_b70::now_us();
        const bool rearm = keep_us_ > 0 && (last_issue_us_ <= 0 || now - last_issue_us_ > keep_window_us_);
        last_issue_us_ = now;
        TicketState& ts = tickets_[id];
        std::unordered_map<uint64_t, size_t> by_page;   // aligned offset -> index in `jobs`
        std::vector<Job> jobs;
        for (size_t i = 0; i < n; ++i) {
            const uint32_t rb = row_bytes_;
            uint8_t* dst = out_raw + i * rb;
            ++stats_.requests;
            if (rows[i] >= n_rows_) {
                std::memset(dst, 0, rb);
                continue;
            }
            if (const uint8_t* hit = cache_.find(rows[i])) {
                std::memcpy(dst, hit, rb);
                ++stats_.cache_hits;
                continue;
            }
            const uint64_t at = table_offset_ + (uint64_t) rows[i] * rb;
            const uint64_t first = at / kPage * kPage;
            const uint32_t length = (uint32_t) ((at + rb - 1) / kPage * kPage - first + kPage);
            auto f = by_page.find(first);
            if (f != by_page.end()) {
                Job& j = jobs[f->second];
                j.length = (std::max)(j.length, length);
                j.uses.push_back(Use{rows[i], (uint32_t) (at - first), dst});
                ++stats_.dedup_rows;
                continue;
            }
            by_page.emplace(first, jobs.size());
            Job j;
            j.offset = first;
            j.length = length;
            j.ticket = id;
            j.uses.push_back(Use{rows[i], (uint32_t) (at - first), dst});
            jobs.push_back(std::move(j));
        }
        // Sorted by offset: prefill chunks then read the SSD in near-sequential order.  (Offsets are unique per
        // ticket: one job a page.)
        std::sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) { return a.offset < b.offset; });
        ts.pending = (uint32_t) jobs.size();
        const bool has_jobs = ts.pending > 0;
        for (Job& j : jobs) queue_.push_back(std::move(j));
        if (threaded_) {
            lk.unlock();
            if (has_jobs) {
                cv_work_.notify_one();
                file_.wake();   // in case the worker is blocked in the port
            } else if (rearm) {
                cv_work_.notify_one();   // the keep-alive had lapsed: start it again
            }
        } else if (!pump() && error_.empty()) {
            error_ = "PleReader: submit failed";
        }
        return id;
    }

    /// Block until every row of ticket `id` is in `out_raw`.  False on an I/O error (message in `err`).
    bool collect(uint32_t id, std::string& err) {
        const double start = archi_own::direct_file_b70::now_us();
        if (threaded_) {
            std::unique_lock<std::mutex> lk(mu_);
            auto it = tickets_.find(id);
            if (it == tickets_.end()) { err = "PleReader: unknown ticket"; return false; }
            cv_done_.wait(lk, [&] {
                const auto current = tickets_.find(id);
                return current == tickets_.end() || current->second.pending == 0;
            });
            it = tickets_.find(id);
            if (it == tickets_.end()) { err = "PleReader: unknown ticket"; return false; }
            if (!error_.empty()) { err = error_; return false; }
            stats_.wait_us += archi_own::direct_file_b70::now_us() - start;
            tickets_.erase(it);
            return true;
        }
        auto it = tickets_.find(id);
        if (it == tickets_.end()) { err = "PleReader: unknown ticket"; return false; }
        while (it->second.pending > 0) {
            const bool drained = drain(-1);
            if (!drained && error_.empty()) error_ = "PleReader: read failed";
            it = tickets_.find(id);
            if (it == tickets_.end()) { err = "PleReader: unknown ticket"; return false; }
        }
        if (!error_.empty()) { err = error_; return false; }
        stats_.wait_us += archi_own::direct_file_b70::now_us() - start;
        tickets_.erase(it);
        return true;
    }

    void set_keepalive(double period_ms, double window_s) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            keep_us_ = threaded_ && period_ms > 0 ? period_ms * 1000.0 : 0.0;
            keep_window_us_ = window_s > 0 ? window_s * 1e6 : 0.0;
        }
        cv_work_.notify_all();
    }

    void set_injected_delay_us(double delay_us) {
        std::lock_guard<std::mutex> lk(mu_);
        delay_us_ = delay_us < 0 ? 0 : delay_us;
    }

    const Stats& stats() const { return stats_; }
    Stats snapshot() const {
        std::unique_lock<std::mutex> lk(mu_, std::defer_lock);
        if (threaded_) lk.lock();
        return stats_;
    }
    void reset_stats() {
        std::unique_lock<std::mutex> lk(mu_, std::defer_lock);
        if (threaded_) lk.lock();   // the worker may be counting a keep-alive read
        stats_ = Stats{};
        ring_pos_ = 0;
    }
    uint64_t cache_capacity() const { return cache_.sets * kWays; }
    uint64_t cache_size() const { return cache_.used; }

private:
    static constexpr size_t kLatencyRing = 65536;
    static constexpr uint32_t kWays = 8;
    static constexpr uint32_t kEmpty = 0xFFFFFFFFu;

    /// Set-associative row cache: 8 ways per set, round-robin replacement inside a set. Bounded by construction.
    struct RowCache {
        uint64_t sets = 0;
        uint32_t rb = kRowBytes;     // bytes per row
        std::vector<uint32_t> keys;  // sets * kWays
        std::vector<uint8_t> data;   // sets * kWays * rb
        std::vector<uint8_t> next;   // per-set replacement pointer
        uint64_t used = 0;

        void init(uint64_t rows, uint32_t row_bytes = kRowBytes) {
            sets = rows / kWays;
            rb = row_bytes;
            keys.assign(sets * kWays, kEmpty);
            data.assign(sets * kWays * rb, 0);
            next.assign(sets, 0);
            used = 0;
        }
        static uint64_t mix(uint32_t r) {
            uint64_t x = r * 0x9E3779B97F4A7C15ull;
            return x ^ (x >> 29);
        }
        const uint8_t* find(uint32_t row) const {
            if (sets == 0) return nullptr;
            const uint64_t s = mix(row) % sets;
            for (uint32_t w = 0; w < kWays; ++w)
                if (keys[s * kWays + w] == row) return &data[(s * kWays + w) * rb];
            return nullptr;
        }
        void insert(uint32_t row, const uint8_t* bytes) {
            if (sets == 0 || find(row) != nullptr) return;
            const uint64_t s = mix(row) % sets;
            uint32_t w = next[s];
            next[s] = (uint8_t) ((w + 1) % kWays);
            if (keys[s * kWays + w] == kEmpty) ++used;
            keys[s * kWays + w] = row;
            std::memcpy(&data[(s * kWays + w) * rb], bytes, rb);
        }
    };

    struct Use {
        uint32_t row;
        uint32_t in_page;   // byte offset of the row inside the read buffer
        uint8_t* dst;
    };

    struct Job {
        uint64_t offset = 0;   // aligned file offset
        uint32_t length = 0;   // kPage or 2 * kPage (a row that straddles a page boundary)
        uint32_t ticket = 0;
        std::vector<Use> uses;
        double issued_us = 0;
        bool keepalive = false;   // no rows and no ticket: it only keeps the SSD awake (`set_keepalive`)
    };

    struct TicketState {
        uint32_t pending = 0;   // jobs not yet completed
    };

    static double now_us() { return archi_own::direct_file_b70::now_us(); }

    uint8_t* slot_buf(uint32_t s) { return slab_ + (size_t) s * 2 * kPage; }
    bool busy() const { return free_slots_.size() < max_inflight_ || !delayed_.empty(); }

    void cancel_queued() {
        for (const Job& job : queue_) {
            auto it = tickets_.find(job.ticket);
            if (it != tickets_.end() && it->second.pending > 0) --it->second.pending;
        }
        queue_.clear();
    }

    void record_latency(double us) {
        stats_.read_us_sum += us;
        if (stats_.read_us.size() < kLatencyRing) stats_.read_us.push_back((float) us);
        else stats_.read_us[ring_pos_++ % kLatencyRing] = (float) us;
    }

    bool pump() {
        while (!queue_.empty() && !free_slots_.empty()) {
            const uint32_t s = free_slots_.back();
            free_slots_.pop_back();
            inflight_[s] = std::move(queue_.front());
            queue_.pop_front();
            Job& j = inflight_[s];
            j.issued_us = now_us();
            std::string kerr;   // a keep-alive read that cannot go out must not fail the reader
            if (!file_.submit(j.offset, slot_buf(s), j.length, s, j.keepalive ? kerr : error_)) {
                if (j.keepalive) {   // no more of them: the SSD may sleep as before
                    keep_us_ = 0;
                    j.keepalive = false;
                    free_slots_.push_back(s);
                    continue;
                }
                j.uses.clear();
                auto it = tickets_.find(j.ticket);
                if (it != tickets_.end() && it->second.pending > 0) --it->second.pending;
                free_slots_.push_back(s);
                cancel_queued();
                return false;
            }
            last_read_us_ = j.issued_us;
            if (!j.keepalive) {   // a keep-alive read counts when it completes (`finish`)
                stats_.submit_us += now_us() - j.issued_us;
                ++stats_.reads;
            }
        }
        return true;
    }

    /// When the next keep-alive read is due, or < 0 when none is: it is off, the reader failed, or no rows were asked
    /// for within the window (then the SSD may sleep; the next `issue` re-arms it).
    double keepalive_due(double now) const {
        if (keep_us_ <= 0 || !error_.empty() || last_issue_us_ <= 0 || now - last_issue_us_ > keep_window_us_) return -1;
        return last_read_us_ + keep_us_;
    }

    /// One page of the table, a different one each time, so the SSD really reads (not its controller's buffer).
    void queue_keepalive() {
        rng_ ^= rng_ << 13;
        rng_ ^= rng_ >> 7;
        rng_ ^= rng_ << 17;
        const uint64_t first = table_offset_ / kPage, end = (table_offset_ + n_rows_ * (uint64_t) row_bytes_) / kPage;
        Job j;
        j.offset = (first + (end > first ? rng_ % (end - first) : 0)) * kPage;
        j.length = kPage;
        j.keepalive = true;
        queue_.push_back(std::move(j));
    }

    bool finish(const Comp& c) {
        const uint32_t s = (uint32_t) c.tag;
        if (s >= inflight_.size()) {
            error_ = "PleReader: invalid table-read completion";
            cancel_queued();
            return false;
        }
        Job& j = inflight_[s];
        if (j.keepalive) {   // no rows: it counts once it is done, with how long it took;
            if (c.ok) {      // a failed one turns the keep-alive off, not the reader
                ++stats_.keepalive_reads;
                stats_.keepalive_us_max = (std::max)(stats_.keepalive_us_max, now_us() - j.issued_us);
            } else {
                keep_us_ = 0;
            }
            j.keepalive = false;
            free_slots_.push_back(s);
            return error_.empty() ? pump() : true;
        }
        if (!c.ok) {
            error_ = "PleReader: a table read failed";
            cancel_queued();
            j.uses.clear();
            auto it = tickets_.find(j.ticket);
            if (it != tickets_.end() && it->second.pending > 0) --it->second.pending;
            free_slots_.push_back(s);
            return false;
        }
        record_latency(now_us() - j.issued_us);
        stats_.bytes += c.bytes;
        const uint8_t* buf = slot_buf(s);
        for (const Use& u : j.uses) {
            if (u.in_page + row_bytes_ > c.bytes) {
                error_ = "PleReader: short read inside the table";
                cancel_queued();
                j.uses.clear();
                auto it = tickets_.find(j.ticket);
                if (it != tickets_.end() && it->second.pending > 0) --it->second.pending;
                free_slots_.push_back(s);
                return false;
            }
        }
        for (const Use& u : j.uses) {
            std::memcpy(u.dst, buf + u.in_page, row_bytes_);
            cache_.insert(u.row, buf + u.in_page);
        }
        auto it = tickets_.find(j.ticket);
        if (it != tickets_.end() && it->second.pending > 0) --it->second.pending;
        j.uses.clear();
        free_slots_.push_back(s);
        return error_.empty() ? pump() : true;
    }

    /// Completions (or wake packets) just returned by `file_.wait`, applying fault injection.
    bool process(const Comp* got, int n) {
        bool ok = true;
        for (int i = 0; i < n; ++i) {
            if (got[i].tag == File::kWakeTag) continue;
            if (got[i].tag >= inflight_.size()) {
                error_ = "PleReader: invalid table-read completion";
                cancel_queued();
                ok = false;
                continue;
            }
            if (delay_us_ > 0 && now_us() - inflight_[(uint32_t) got[i].tag].issued_us < delay_us_) {
                delayed_.push_back(got[i]);
                ++stats_.late_injected;
                continue;
            }
            if (!finish(got[i])) ok = false;   // drain the rest of this batch so no completed slot is stranded
        }
        return ok;
    }

    bool release_delayed() {
        const double now = now_us();
        for (size_t i = 0; i < delayed_.size();) {
            if (now - inflight_[(uint32_t) delayed_[i].tag].issued_us >= delay_us_) {
                const Comp c = delayed_[i];
                delayed_.erase(delayed_.begin() + (ptrdiff_t) i);
                if (!finish(c)) return false;
            } else {
                ++i;
            }
        }
        return true;
    }

    /// Caller-thread mode: process whatever has completed; blocks up to `timeout_ms` for the first completion.
    bool drain(int timeout_ms) {
        Comp got[64];
        if (!delayed_.empty()) {
            if (!release_delayed()) return false;
            timeout_ms = 0;   // keep polling the held completions
        }
        const int n = file_.wait(got, 64, timeout_ms);
        return process(got, n);
    }

    void worker_loop() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            // Idle: wait for work. While rows are being asked for, the wait ends in time for a keep-alive read.
            while (!(stop_ || !queue_.empty() || busy())) {
                const double now = now_us();
                const double due = keepalive_due(now);
                if (due < 0) cv_work_.wait(lk);
                else if (now >= due) queue_keepalive();
                else cv_work_.wait_for(lk, std::chrono::microseconds((std::max<int64_t>)(1000, (int64_t) (due - now))));
            }
            if (stop_ && !busy()) break;
            if (error_.empty() && !pump() && error_.empty()) error_ = "PleReader: submit failed";
            if (!delayed_.empty() && !release_delayed() && error_.empty()) error_ = "PleReader: read failed";
            if (!error_.empty()) {
                cv_done_.notify_all();
                if (!busy()) { cv_work_.wait(lk, [&] { return stop_; }); break; }
            }
            if (!busy()) { cv_done_.notify_all(); continue; }
            // Block in the port WITHOUT the lock, so `issue` can queue work; `issue` wakes us with a packet.
            const int timeout = delayed_.empty() ? -1 : 0;
            lk.unlock();
            Comp got[64];
            const int n = file_.wait(got, 64, timeout);
            lk.lock();
            if (!process(got, n) && error_.empty()) error_ = "PleReader: read failed";
            cv_done_.notify_all();
        }
    }

    [[maybe_unused]] PinFn pin_ = nullptr;
    File file_;
    uint64_t table_offset_ = 0;
    uint64_t n_rows_ = 0;
    uint32_t row_bytes_ = kRowBytes;
    uint32_t max_inflight_ = 0;
    uint8_t* slab_ = nullptr;   // max_inflight slots of 2 pages
    std::vector<uint32_t> free_slots_;
    std::vector<Job> inflight_;   // indexed by slot
    std::vector<Comp> delayed_;   // completed but held back by fault injection
    std::deque<Job> queue_;       // not yet submitted
    std::unordered_map<uint32_t, TicketState> tickets_;
    uint32_t next_ticket_ = 1;
    RowCache cache_;
    Stats stats_;
    size_t ring_pos_ = 0;
    double delay_us_ = 0;
    std::string error_;
    // the keep-alive (`set_keepalive`), steady-clock microseconds; `keep_us_` 0 = off
    double keep_us_ = 0;
    double keep_window_us_ = 0;
    double last_issue_us_ = 0;   // the last `issue`
    double last_read_us_ = 0;    // the last read that went out, rows or keep-alive
    uint64_t rng_ = 0x9E3779B97F4A7C15ull;

    bool threaded_ = false;
    bool stop_ = false;
    mutable std::mutex mu_;
    std::condition_variable cv_work_;   // worker: there is something to submit
    std::condition_variable cv_done_;   // collectors: a ticket may have completed
    std::thread worker_;
};

/// The reader with this header's own record types (no engine types involved).
using PleReaderCore = PleReaderCoreT<ReaderStatsB70, CompletionB70>;

}  // namespace archi_own::ple_reader_b70
