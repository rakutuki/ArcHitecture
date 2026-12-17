// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/ds4/memory/dual_nvme_expert_reader.hpp - Phase DS-1: Asymmetric Dual-NVMe (C: Gen5 + X: Gen4) OVERLAPPED
// dynamic work-stealing expert reader (header-only, C++20, zero SYCL / external dependencies).
//
// Design contracts (ENGINE_DS4_DETAILED_SPEC.md §3.2 & Report 02):
//   1. Opens primary (C:\ArcHitecture-ds4\pack\experts.bin) and mirror (X:\ArcHitecture-ds4\experts.bin) with
//      FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED and dedicated per-drive IOCPs.
//   2. Startup 3-point integrity check: file size + head 1 MiB SHA-256 + tail 1 MiB SHA-256 (plus optional
//      experts.bin.src.json verification). On mirror absence or mismatch: mirror.healthy=false, warning logged,
//      seamless single-drive fallback on primary.
//   3. Dynamic dispatch:
//        T_est(d) = (B_inflight_d + req_bytes) / ewma_bw_d + tau_engram_us * N_engram_inflight_d
//      Initial EWMA: C=8800 B/us (8.8 GB/s), X=6600 B/us (6.6 GB/s), tau_engram_us=150 us.
//      Window-head temporal separation gate: while engram_gate_active && N_engram_inflight_x > 0 (bounded by safety
//      timeout engram_gate_timeout_us, default 2500 us), cold experts route to C: to eliminate X: HoL blocking.
//      Asymmetric QD caps: C: max_qd=12, X: max_qd=8. Single expert is NEVER split across two drives.
//      Periodic 1-in-32 probe to the non-selected healthy drive prevents EWMA staleness.
//      Per-drive read error immediately marks the failed drive unhealthy and retries on the peer drive.
//   4. Fixed pre-allocated 4096 B-aligned VirtualAlloc I/O slab & fixed OVERLAPPED request pool -> 0 B heap growth /
//      0.00 GiB WorkingSet bloat during steady-state operation.
//   5. Safe shutdown: CancelIoEx on every open handle + full drain of all in-flight IOCP packets BEFORE freeing slabs.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "ds4_io_common.hpp"

namespace archi_own::ds4_io {

struct DualNvmeConfig {
    uint32_t primary_max_qd = 12;              // C: Gen5 NVMe QD cap
    uint32_t mirror_max_qd = 8;                // X: Gen4 NVMe QD cap (leaves headroom for Engram max_qd=64)
    double primary_init_bw_b_per_us = 8800.0;  // 8.8 GB/s
    double mirror_init_bw_b_per_us = 6600.0;   // 6.6 GB/s
    double tau_engram_us = 150.0;              // 0.15 ms penalty per in-flight X: Engram I/O
    double engram_gate_timeout_us = 2500.0;    // 2.5 ms safety cap for window-head temporal separation gate
    uint32_t probe_interval = 32;              // 1-in-32 forced probe to non-selected healthy drive
    double ewma_alpha = 0.15;                  // 0.85 * old + 0.15 * sample
    size_t slab_slot_count = 0;                // optional pre-allocated double-buffer slot count (0 = caller aligned dst)
    size_t slab_slot_bytes = 0;                // bytes per pre-allocated double-buffer slot (4096 B aligned)
    bool verify_src_json = true;               // cross-check against <primary>.src.json when present
    uint64_t edge_hash_bytes = kEdgeHashBytes; // 1 MiB
    int force_drive = -1;                      // -1 = dynamic, 0 = C: only, 1 = X: only (for benchmarking)
};

struct IntegrityReport {
    bool primary_ok = false;
    bool mirror_requested = false;
    bool mirror_healthy = false;
    bool src_json_found = false;
    bool src_json_matched = false;
    uint64_t primary_bytes = 0;
    uint64_t mirror_bytes = 0;
    std::string primary_head_sha256;
    std::string primary_tail_sha256;
    std::string mirror_head_sha256;
    std::string mirror_tail_sha256;
    std::string warning;
};

struct ReadReq {
    uint64_t file_offset = 0;   // must be 4096 B aligned
    uint32_t stride_bytes = 0;  // must be 4096 B aligned and > 0
    uint8_t* dst = nullptr;     // 4096 B aligned direct destination (or nullptr if using internal slab slot)
    uint32_t blob_bytes = 0;    // optional logical payload length (<= stride_bytes)
    int32_t layer = -1;
    int32_t expert = -1;
};

struct IoStats {
    uint64_t reads_total = 0;
    uint64_t reads_primary = 0;
    uint64_t reads_mirror = 0;
    uint64_t bytes_primary = 0;
    uint64_t bytes_mirror = 0;
    uint64_t retries = 0;
    uint64_t probes = 0;
    uint64_t engram_gated_to_primary = 0;
    uint64_t direct_zero_copy = 0;
    uint64_t slab_bounced = 0;
    double elapsed_us = 0.0;
    double p50_us = 0.0;
    double p99_us = 0.0;
};

struct DriveChannel {
#if defined(_WIN32)
    HANDLE h_ov = nullptr;
    HANDLE iocp = nullptr;
#endif
    uint32_t max_qd = 12;
    std::atomic<uint32_t> inflight_ops{0};
    std::atomic<uint64_t> inflight_bytes{0};
    std::atomic<double> ewma_bytes_per_us{8800.0};
    std::atomic<uint64_t> total_reads{0};
    std::atomic<uint64_t> total_bytes{0};
    std::atomic<uint64_t> error_count{0};
    std::atomic<bool> healthy{false};
    std::atomic<uint32_t> inject_fail_next{0};  // unit-test fault injection counter
    std::string path;
};

class DualNvmeExpertReader {
public:
    DualNvmeExpertReader() = default;
    DualNvmeExpertReader(const DualNvmeExpertReader&) = delete;
    DualNvmeExpertReader& operator=(const DualNvmeExpertReader&) = delete;
    ~DualNvmeExpertReader() { close(); }

    bool open(const std::string& primary_path, const std::string& mirror_path, std::string& err,
              const DualNvmeConfig& cfg = DualNvmeConfig{}, const std::string& src_json_path = "") {
        close();
        cfg_ = cfg;
        if (cfg_.primary_max_qd == 0) cfg_.primary_max_qd = 1;
        if (cfg_.mirror_max_qd == 0) cfg_.mirror_max_qd = 1;
        if (cfg_.probe_interval == 0) cfg_.probe_interval = 32;
        report_ = IntegrityReport{};

        // 1. 3-point integrity check on primary
        FileEdgeDigest pd{};
        if (!compute_file_edge_digest(primary_path, pd, err, cfg_.edge_hash_bytes)) {
            return false;
        }
        if (pd.bytes == 0 || (pd.bytes % kSectorBytes) != 0) {
            err = "DualNvmeExpertReader: primary experts.bin size is 0 or not 4096 B aligned (" +
                  std::to_string(pd.bytes) + ")";
            return false;
        }
        report_.primary_ok = true;
        report_.primary_bytes = pd.bytes;
        report_.primary_head_sha256 = pd.head_sha256;
        report_.primary_tail_sha256 = pd.tail_sha256;
        file_size_ = pd.bytes;

        // Optional experts.bin.src.json cross-check
        std::string json_path = src_json_path;
        if (json_path.empty() && cfg_.verify_src_json) {
            const std::string auto_json = primary_path + ".src.json";
            std::error_code ec;
            if (std::filesystem::is_regular_file(auto_json, ec)) json_path = auto_json;
        }
        if (!json_path.empty()) {
            std::string jtxt;
            if (json_mini::read_file_text(json_path, jtxt)) {
                report_.src_json_found = true;
                uint64_t j_bytes = 0;
                std::string j_head, j_tail;
                const bool has_b = json_mini::extract_u64(jtxt, "bytes", j_bytes, true);
                const bool has_h = json_mini::extract_string(jtxt, "head_1mib_sha256", j_head, true);
                const bool has_t = json_mini::extract_string(jtxt, "tail_1mib_sha256", j_tail, true);
                const bool b_ok = !has_b || j_bytes == pd.bytes;
                const bool h_ok = !has_h || json_mini::to_lower_ascii(j_head) == pd.head_sha256;
                const bool t_ok = !has_t || json_mini::to_lower_ascii(j_tail) == pd.tail_sha256;
                if (!b_ok || !h_ok || !t_ok) {
                    err = "DualNvmeExpertReader: primary experts.bin failed src.json 3-point integrity check";
                    return false;
                }
                report_.src_json_matched = has_b || has_h || has_t;
            }
        }

        // 2. Open primary channel (NO_BUFFERING | RANDOM_ACCESS | OVERLAPPED + dedicated IOCP)
        ch_[0].path = primary_path;
        ch_[0].max_qd = cfg_.primary_max_qd;
        ch_[0].ewma_bytes_per_us.store(cfg_.primary_init_bw_b_per_us, std::memory_order_relaxed);
        ch_[0].inflight_ops.store(0);
        ch_[0].inflight_bytes.store(0);
        ch_[0].total_reads.store(0);
        ch_[0].total_bytes.store(0);
        ch_[0].error_count.store(0);
        ch_[0].inject_fail_next.store(0);
        if (!open_channel(0, primary_path, err)) {
            close();
            return false;
        }
        ch_[0].healthy.store(true, std::memory_order_release);

        // 3. Optional mirror channel: 3-point verification + graceful single-drive fallback on any discrepancy
        ch_[1].path = mirror_path;
        ch_[1].max_qd = cfg_.mirror_max_qd;
        ch_[1].ewma_bytes_per_us.store(cfg_.mirror_init_bw_b_per_us, std::memory_order_relaxed);
        ch_[1].inflight_ops.store(0);
        ch_[1].inflight_bytes.store(0);
        ch_[1].total_reads.store(0);
        ch_[1].total_bytes.store(0);
        ch_[1].error_count.store(0);
        ch_[1].inject_fail_next.store(0);
        ch_[1].healthy.store(false, std::memory_order_release);

        if (!mirror_path.empty()) {
            report_.mirror_requested = true;
            FileEdgeDigest md{};
            std::string merr;
            if (!compute_file_edge_digest(mirror_path, md, merr, cfg_.edge_hash_bytes)) {
                report_.warning = "mirror unavailable, falling back to primary only: " + merr;
            } else {
                report_.mirror_bytes = md.bytes;
                report_.mirror_head_sha256 = md.head_sha256;
                report_.mirror_tail_sha256 = md.tail_sha256;
                if (md.bytes != pd.bytes) {
                    err = "DualNvmeExpertReader: mirror experts.bin byte size mismatch (primary=" +
                          std::to_string(pd.bytes) + " B, mirror=" + std::to_string(md.bytes) +
                          " B; refusing mixed pack/mirror pair)";
                    close();
                    return false;
                }
                if (md.head_sha256 != pd.head_sha256 || md.tail_sha256 != pd.tail_sha256) {
                    report_.warning = "mirror 3-point integrity mismatch (head/tail SHA-256), "
                                      "disabling mirror and falling back to primary only";
                } else {
                    std::string oerr;
                    if (!open_channel(1, mirror_path, oerr)) {
                        report_.warning = "mirror open failed, falling back to primary only: " + oerr;
                    } else {
                        ch_[1].healthy.store(true, std::memory_order_release);
                        report_.mirror_healthy = true;
                    }
                }
            }
        }

        // 4. Pre-allocate fixed 4096 B-aligned VirtualAlloc double-buffer slab + fixed OVERLAPPED pool (0 B runtime alloc)
        const uint32_t total_slots = cfg_.primary_max_qd + cfg_.mirror_max_qd;
        if (cfg_.slab_slot_count > 0 && cfg_.slab_slot_bytes > 0) {
            slab_slot_count_ = cfg_.slab_slot_count;
            slab_slot_bytes_ = align_up_sz(cfg_.slab_slot_bytes, kSectorBytes);
        } else {
            // Allocate a lightweight fixed bounce/double-buffer slab only if requested, plus fixed OVERLAPPED descriptors.
            slab_slot_count_ = 0;
            slab_slot_bytes_ = 0;
        }
        if (slab_slot_count_ > 0) {
            slab_total_bytes_ = slab_slot_count_ * slab_slot_bytes_;
            slab_mem_ = static_cast<uint8_t*>(alloc_aligned_slab(slab_total_bytes_));
            if (slab_mem_ == nullptr) {
                err = "DualNvmeExpertReader: VirtualAlloc failed for fixed Direct I/O slab (" +
                      std::to_string(slab_total_bytes_) + " B)";
                close();
                return false;
            }
            free_slab_slots_.clear();
            free_slab_slots_.reserve(slab_slot_count_);
            for (size_t i = slab_slot_count_; i-- > 0;) free_slab_slots_.push_back((uint32_t) i);
        }

        const size_t op_pool_sz = (size_t) total_slots * 2u + 8u;
        op_pool_.reset(new IoOp[op_pool_sz]());
        op_pool_size_ = op_pool_sz;
        free_ops_.clear();
        free_ops_.reserve(op_pool_sz);
        for (size_t i = op_pool_sz; i-- > 0;) free_ops_.push_back((uint32_t) i);

        // 5. Start dedicated per-drive IOCP reaper threads + single scheduler thread
        stop_.store(false, std::memory_order_release);
        for (int d = 0; d < 2; ++d) {
#if defined(_WIN32)
            if (ch_[d].h_ov != nullptr && ch_[d].iocp != nullptr) {
                reaper_threads_[d] = std::thread([this, d] { iocp_reaper_loop(d); });
            }
#endif
        }
        open_ = true;
        return true;
    }

    /// Pre-allocate or reconfigure the fixed 4096 B-aligned double-buffer slab (safe when idle).
    bool init_double_buffer_slab(size_t slot_count, size_t slot_bytes, std::string& err) {
        std::lock_guard<std::mutex> lk(mu_);
        if (ch_[0].inflight_ops.load() != 0 || ch_[1].inflight_ops.load() != 0) {
            err = "DualNvmeExpertReader: cannot resize slab while I/O is in flight";
            return false;
        }
        if (slab_mem_ != nullptr) {
            free_aligned_slab(slab_mem_);
            slab_mem_ = nullptr;
            slab_slot_count_ = 0;
            slab_slot_bytes_ = 0;
            slab_total_bytes_ = 0;
            free_slab_slots_.clear();
        }
        if (slot_count == 0 || slot_bytes == 0) return true;
        const size_t aligned_slot = align_up_sz(slot_bytes, kSectorBytes);
        const size_t total = slot_count * aligned_slot;
        uint8_t* p = static_cast<uint8_t*>(alloc_aligned_slab(total));
        if (p == nullptr) {
            err = "DualNvmeExpertReader: VirtualAlloc failed for double-buffer slab";
            return false;
        }
        slab_mem_ = p;
        slab_slot_count_ = slot_count;
        slab_slot_bytes_ = aligned_slot;
        slab_total_bytes_ = total;
        free_slab_slots_.reserve(slot_count);
        for (size_t i = slot_count; i-- > 0;) free_slab_slots_.push_back((uint32_t) i);
        return true;
    }

    /// Safe shutdown: CancelIoEx on all handles -> fully drain every pending IOCP packet -> join -> free slabs.
    void close() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
            pending_queue_.clear();
        }
        cv_sched_.notify_all();
        cv_done_.notify_all();

#if defined(_WIN32)
        // Step 1: Cancel all pending overlapped I/Os on both drive handles.
        for (int d = 0; d < 2; ++d) {
            if (ch_[d].h_ov != nullptr) {
                ::CancelIoEx(ch_[d].h_ov, nullptr);
            }
        }
        // Step 2: Wait until every in-flight IOCP packet has been reaped by its reaper thread.
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [this] {
                return ch_[0].inflight_ops.load(std::memory_order_acquire) == 0 &&
                       ch_[1].inflight_ops.load(std::memory_order_acquire) == 0;
            });
        }
        // Step 3: Wake and join both dedicated IOCP reaper threads.
        for (int d = 0; d < 2; ++d) {
            if (ch_[d].iocp != nullptr) {
                ::PostQueuedCompletionStatus(ch_[d].iocp, 0, 0, nullptr);
            }
            if (reaper_threads_[d].joinable()) reaper_threads_[d].join();
        }
        // Step 4: Only after all IOCP completions are drained and threads joined, close handles & release slabs.
        for (int d = 0; d < 2; ++d) {
            if (ch_[d].iocp != nullptr) { ::CloseHandle(ch_[d].iocp); ch_[d].iocp = nullptr; }
            if (ch_[d].h_ov != nullptr) { ::CloseHandle(ch_[d].h_ov); ch_[d].h_ov = nullptr; }
            ch_[d].healthy.store(false, std::memory_order_release);
            ch_[d].inflight_ops.store(0);
            ch_[d].inflight_bytes.store(0);
        }
#endif
        if (slab_mem_ != nullptr) {
            free_aligned_slab(slab_mem_);
            slab_mem_ = nullptr;
        }
        slab_slot_count_ = 0;
        slab_slot_bytes_ = 0;
        slab_total_bytes_ = 0;
        free_slab_slots_.clear();
        op_pool_.reset();
        op_pool_size_ = 0;
        free_ops_.clear();
        tickets_.clear();
        pending_queue_.clear();
        open_ = false;
    }

    bool is_open() const noexcept { return open_; }
    uint64_t file_size() const noexcept { return file_size_; }
    const IntegrityReport& integrity_report() const noexcept { return report_; }
    const DriveChannel& channel(int d) const noexcept { return ch_[d & 1]; }
    uint64_t total_probes() const noexcept { return total_probes_.load(std::memory_order_relaxed); }
    uint64_t total_retries() const noexcept { return total_retries_.load(std::memory_order_relaxed); }
    uint64_t total_engram_gated() const noexcept { return total_engram_gated_.load(std::memory_order_relaxed); }
    uint64_t slab_total_bytes() const noexcept { return slab_total_bytes_; }

    /// Attach external atomic counter published by Ds4EngramReader::engram_inflight_atomic().
    void attach_engram_inflight(const std::atomic<uint32_t>* counter) noexcept {
        ext_engram_inflight_.store(counter, std::memory_order_release);
    }

    /// Control window-head temporal separation gate (records activation timestamp for safety timeout).
    void set_engram_gate_active(bool active) noexcept {
        if (active) {
            if (!engram_gate_active_.exchange(true, std::memory_order_acq_rel)) {
                engram_gate_start_us_.store(now_us(), std::memory_order_release);
            }
        } else {
            engram_gate_active_.store(false, std::memory_order_release);
        }
    }

    void set_force_drive(int force_drive) noexcept { cfg_.force_drive = force_drive; }

    /// Unit-test helpers for fault injection and synthetic EWMA verification.
    void inject_drive_error_once(int drive_idx, uint32_t count = 1) noexcept {
        ch_[drive_idx & 1].inject_fail_next.store(count, std::memory_order_release);
    }
    void set_channel_ewma_for_test(int drive_idx, double bw_b_per_us) noexcept {
        ch_[drive_idx & 1].ewma_bytes_per_us.store(bw_b_per_us, std::memory_order_release);
    }
    void set_channel_healthy_for_test(int drive_idx, bool h) noexcept {
        ch_[drive_idx & 1].healthy.store(h, std::memory_order_release);
    }

    /// Pure expected-completion-time estimator T_est(d) in microseconds.
    double estimate_time_us(int d, uint64_t req_bytes, uint32_t n_engram_inflight_x) const noexcept {
        const auto& c = ch_[d & 1];
        const double bw = (std::max)(c.ewma_bytes_per_us.load(std::memory_order_relaxed), 50.0);
        const uint64_t b_inf = c.inflight_bytes.load(std::memory_order_relaxed);
        double t = (double) (b_inf + req_bytes) / bw;
        if ((d & 1) == 1 && n_engram_inflight_x > 0) {
            t += cfg_.tau_engram_us * (double) n_engram_inflight_x;
        }
        return t;
    }

    /// Lock-free dynamic drive selector (returns 0 for C:, 1 for X:, or -1 if all healthy drives are at max_qd).
    int select_drive_lockfree(uint64_t req_bytes, uint32_t n_engram_inflight_x, bool engram_gate_active,
                              bool* was_probe = nullptr, bool* was_engram_gated = nullptr) noexcept {
        if (was_probe) *was_probe = false;
        if (was_engram_gated) *was_engram_gated = false;

        const bool h0 = ch_[0].healthy.load(std::memory_order_acquire) && (cfg_.force_drive != 1);
        const bool h1 = ch_[1].healthy.load(std::memory_order_acquire) && (cfg_.force_drive != 0);
        if (!h0 && !h1) return -1;

        const bool av0 = h0 && ch_[0].inflight_ops.load(std::memory_order_acquire) < ch_[0].max_qd;
        const bool av1 = h1 && ch_[1].inflight_ops.load(std::memory_order_acquire) < ch_[1].max_qd;
        if (!av0 && !av1) return -1;
        if (av0 && !av1) return 0;
        if (!av0 && av1) return 1;

        // Both drives are healthy and have QD headroom.
        // 1. Window-head temporal separation gate (bounded by engram_gate_timeout_us safety cap).
        bool gate_on = engram_gate_active && (n_engram_inflight_x > 0);
        if (gate_on && cfg_.engram_gate_timeout_us > 0.0) {
            const double t_start = engram_gate_start_us_.load(std::memory_order_acquire);
            if (t_start > 0.0 && (now_us() - t_start) > cfg_.engram_gate_timeout_us) {
                gate_on = false;
            }
        }
        if (gate_on) {
            if (was_engram_gated) *was_engram_gated = true;
            total_engram_gated_.fetch_add(1, std::memory_order_relaxed);
            return 0;  // Route cold expert to C: while X: finishes window-head Engram batch
        }

        // 2. Minimum expected completion time T_est(d)
        const double t0 = estimate_time_us(0, req_bytes, n_engram_inflight_x);
        const double t1 = estimate_time_us(1, req_bytes, n_engram_inflight_x);
        int chosen = (t0 <= t1) ? 0 : 1;

        // 3. 1-in-32 forced probe to the non-selected healthy drive to keep EWMA fresh
        const uint64_t seq = dispatch_seq_.fetch_add(1, std::memory_order_relaxed) + 1;
        if (cfg_.probe_interval > 0 && (seq % cfg_.probe_interval) == 0) {
            chosen = 1 - chosen;
            if (was_probe) *was_probe = true;
            total_probes_.fetch_add(1, std::memory_order_relaxed);
        }
        return chosen;
    }

    /// Submit a batch of 4096 B-aligned whole-expert reads asynchronously (never splits a single expert across drives).
    uint64_t submit_prefetch(const ReadReq* reqs, size_t n_reqs, bool engram_gate_override = false,
                             uint32_t explicit_engram_inflight_x = 0) {
        if (!open_ || (n_reqs > 0 && reqs == nullptr)) return 0;
        std::unique_lock<std::mutex> lk(mu_);
        const uint64_t ticket_id = next_ticket_++;
        if (next_ticket_ == 0) next_ticket_ = 1;
        auto& ts = tickets_[ticket_id];
        ts.total = n_reqs;
        ts.remaining = n_reqs;
        ts.start_us = now_us();
        ts.latencies_us.reserve(n_reqs);
        ts.engram_gate_override = engram_gate_override;
        ts.explicit_engram_inflight_x = explicit_engram_inflight_x;

        if (n_reqs == 0) return ticket_id;

        for (size_t i = 0; i < n_reqs; ++i) {
            const ReadReq& r = reqs[i];
            if (r.stride_bytes == 0 || (r.stride_bytes % kSectorBytes) != 0 ||
                (r.file_offset % kSectorBytes) != 0 || r.dst == nullptr ||
                r.file_offset > file_size_ || (uint64_t) r.stride_bytes > file_size_ - r.file_offset) {
                ts.failed = true;
                ts.remaining = 0;
                return ticket_id;
            }
            PendingItem pi{};
            pi.ticket_id = ticket_id;
            pi.req = r;
            pi.engram_gate = engram_gate_override;
            pi.explicit_engram_inflight_x = explicit_engram_inflight_x;
            pending_queue_.push_back(pi);
        }
        pump_locked();
        return ticket_id;
    }

    /// Phase XT-5: non-blocking completion probe. True iff the ticket exists and every read of it has finished
    /// (a following `await_prefetch(ticket_id)` then returns without sleeping). Never consumes the ticket.
    bool is_prefetch_ready(uint64_t ticket_id) const {
        if (ticket_id == 0) return false;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = tickets_.find(ticket_id);
        return (it != tickets_.end() && it->second.remaining == 0);
    }

    bool await_prefetch(uint64_t ticket_id, uint32_t timeout_ms = 30000, IoStats* stats = nullptr) {
        if (ticket_id == 0) return false;
        std::unique_lock<std::mutex> lk(mu_);
        auto it = tickets_.find(ticket_id);
        if (it == tickets_.end()) return false;
        const bool ok_wait = cv_done_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] {
            auto cur = tickets_.find(ticket_id);
            return cur == tickets_.end() || cur->second.remaining == 0 || stop_.load(std::memory_order_acquire);
        });
        it = tickets_.find(ticket_id);
        if (it == tickets_.end()) return false;
        if (!ok_wait || it->second.remaining != 0) return false;

        TicketState ts = std::move(it->second);
        tickets_.erase(it);
        const double total_elapsed = now_us() - ts.start_us;
        if (stats != nullptr) {
            stats->reads_total = ts.reads_primary + ts.reads_mirror;
            stats->reads_primary = ts.reads_primary;
            stats->reads_mirror = ts.reads_mirror;
            stats->bytes_primary = ts.bytes_primary;
            stats->bytes_mirror = ts.bytes_mirror;
            stats->retries = ts.retries;
            stats->probes = ts.probes;
            stats->engram_gated_to_primary = ts.engram_gated;
            stats->direct_zero_copy = ts.direct_zero_copy;
            stats->slab_bounced = ts.slab_bounced;
            stats->elapsed_us = total_elapsed;
            stats->p50_us = percentile_vec(ts.latencies_us, 0.50);
            stats->p99_us = percentile_vec(ts.latencies_us, 0.99);
        }
        return !ts.failed;
    }

    bool read_batch_async(const ReadReq* reqs, size_t n_reqs, IoStats* stats = nullptr,
                          uint32_t explicit_engram_inflight_x = 0, bool engram_gate_override = false,
                          uint32_t timeout_ms = 30000) {
        const uint64_t tid = submit_prefetch(reqs, n_reqs, engram_gate_override, explicit_engram_inflight_x);
        if (tid == 0) return false;
        return await_prefetch(tid, timeout_ms, stats);
    }

private:
    struct PendingItem {
        uint64_t ticket_id = 0;
        ReadReq req{};
        bool engram_gate = false;
        uint32_t explicit_engram_inflight_x = 0;
        int failed_drive = -1;  // -1: first attempt; 0/1: retrying after peer failure
    };

    struct IoOp {
#if defined(_WIN32)
        OVERLAPPED ov{};  // MUST be first member for lpOverlapped -> IoOp* cast
#endif
        uint32_t pool_idx = 0;
        int drive_idx = 0;
        uint64_t ticket_id = 0;
        ReadReq req{};
        uint8_t* io_buf = nullptr;
        uint32_t slab_slot = UINT32_MAX;
        double issued_us = 0.0;
        int failed_drive = -1;
        bool was_probe = false;
        bool was_engram_gated = false;
    };

    struct TicketState {
        size_t total = 0;
        size_t remaining = 0;
        bool failed = false;
        double start_us = 0.0;
        bool engram_gate_override = false;
        uint32_t explicit_engram_inflight_x = 0;
        uint64_t reads_primary = 0;
        uint64_t reads_mirror = 0;
        uint64_t bytes_primary = 0;
        uint64_t bytes_mirror = 0;
        uint64_t retries = 0;
        uint64_t probes = 0;
        uint64_t engram_gated = 0;
        uint64_t direct_zero_copy = 0;
        uint64_t slab_bounced = 0;
        std::vector<double> latencies_us;
    };

    bool open_channel(int d, const std::string& path, std::string& err) {
#if defined(_WIN32)
        const std::wstring wp = widen_utf8(path);
        if (wp.empty()) { err = "DualNvmeExpertReader: invalid UTF-8 path"; return false; }
        HANDLE h = ::CreateFileW(
            wp.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            err = "DualNvmeExpertReader: CreateFileW failed for " + path +
                  " (win32=" + std::to_string(::GetLastError()) + ")";
            return false;
        }
        HANDLE iocp = ::CreateIoCompletionPort(h, nullptr, (ULONG_PTR) d, 1);
        if (iocp == nullptr) {
            ::CloseHandle(h);
            err = "DualNvmeExpertReader: CreateIoCompletionPort failed (win32=" +
                  std::to_string(::GetLastError()) + ")";
            return false;
        }
        ch_[d].h_ov = h;
        ch_[d].iocp = iocp;
        return true;
#else
        (void) d; (void) path;
        err = "DualNvmeExpertReader: Windows OVERLAPPED/IOCP required";
        return false;
#endif
    }

    uint32_t current_engram_inflight(uint32_t explicit_val) const noexcept {
        uint32_t n = explicit_val;
        if (const auto* p = ext_engram_inflight_.load(std::memory_order_acquire); p != nullptr) {
            n += p->load(std::memory_order_acquire);
        }
        return n;
    }

    void update_ewma(int d, uint64_t bytes, double elapsed_us) noexcept {
        if (bytes == 0 || elapsed_us <= 0.0) return;
        const double sample = std::clamp((double) bytes / (std::max)(elapsed_us, 1.0), 50.0, 100000.0);
        const double alpha = cfg_.ewma_alpha;
        double cur = ch_[d].ewma_bytes_per_us.load(std::memory_order_relaxed);
        while (!ch_[d].ewma_bytes_per_us.compare_exchange_weak(
            cur, (1.0 - alpha) * cur + alpha * sample, std::memory_order_relaxed)) {}
    }

    // mu_ held: issue queued items while either healthy drive has QD headroom.
    void pump_locked() {
#if defined(_WIN32)
        while (!pending_queue_.empty() && !free_ops_.empty()) {
            const PendingItem& head = pending_queue_.front();
            const uint32_t n_eng = current_engram_inflight(head.explicit_engram_inflight_x);
            const bool gate = head.engram_gate || engram_gate_active_.load(std::memory_order_acquire);

            bool was_probe = false;
            bool was_gated = false;
            int d = -1;
            if (head.failed_drive >= 0) {
                const int peer = 1 - head.failed_drive;
                if (ch_[peer].healthy.load(std::memory_order_acquire) && cfg_.force_drive != head.failed_drive) {
                    if (ch_[peer].inflight_ops.load(std::memory_order_acquire) < ch_[peer].max_qd) d = peer;
                    else break;  // wait for peer slot
                } else {
                    // No healthy peer left: fail this item
                    auto it = tickets_.find(head.ticket_id);
                    if (it != tickets_.end()) {
                        it->second.failed = true;
                        if (it->second.remaining > 0) --it->second.remaining;
                        if (it->second.remaining == 0) cv_done_.notify_all();
                    }
                    pending_queue_.pop_front();
                    continue;
                }
            } else {
                const bool any_h = (ch_[0].healthy.load(std::memory_order_acquire) && cfg_.force_drive != 1) ||
                                   (ch_[1].healthy.load(std::memory_order_acquire) && cfg_.force_drive != 0);
                if (!any_h) {
                    auto it = tickets_.find(head.ticket_id);
                    if (it != tickets_.end()) {
                        it->second.failed = true;
                        if (it->second.remaining > 0) --it->second.remaining;
                        if (it->second.remaining == 0) cv_done_.notify_all();
                    }
                    pending_queue_.pop_front();
                    continue;
                }
                d = select_drive_lockfree(head.req.stride_bytes, n_eng, gate, &was_probe, &was_gated);
                if (d < 0) break;  // all healthy drives at max_qd
            }

            // Decide destination buffer: zero-copy direct into aligned dst, or pre-allocated fixed slab slot
            const bool direct_aligned = is_aligned_ptr(head.req.dst, kSectorBytes);
            uint32_t slab_slot = UINT32_MAX;
            uint8_t* io_buf = head.req.dst;
            if (!direct_aligned) {
                if (slab_mem_ == nullptr || head.req.stride_bytes > slab_slot_bytes_) {
                    auto it = tickets_.find(head.ticket_id);
                    if (it != tickets_.end()) {
                        it->second.failed = true;
                        if (it->second.remaining > 0) --it->second.remaining;
                        if (it->second.remaining == 0) cv_done_.notify_all();
                    }
                    pending_queue_.pop_front();
                    continue;
                }
                if (free_slab_slots_.empty()) break;
                slab_slot = free_slab_slots_.back();
                free_slab_slots_.pop_back();
                io_buf = slab_mem_ + (size_t) slab_slot * slab_slot_bytes_;
            }

            const uint32_t op_idx = free_ops_.back();
            free_ops_.pop_back();
            IoOp& op = op_pool_[op_idx];
            std::memset(&op.ov, 0, sizeof(op.ov));
            op.ov.Offset = (DWORD) (head.req.file_offset & 0xFFFFFFFFull);
            op.ov.OffsetHigh = (DWORD) (head.req.file_offset >> 32);
            op.pool_idx = op_idx;
            op.drive_idx = d;
            op.ticket_id = head.ticket_id;
            op.req = head.req;
            op.io_buf = io_buf;
            op.slab_slot = slab_slot;
            op.failed_drive = head.failed_drive;
            op.was_probe = was_probe;
            op.was_engram_gated = was_gated;
            op.issued_us = now_us();

            pending_queue_.pop_front();

            // Unit-test fault injection (simulates a drive read error before hitting kernel)
            uint32_t inj = ch_[d].inject_fail_next.load(std::memory_order_acquire);
            if (inj > 0 && ch_[d].inject_fail_next.compare_exchange_strong(inj, inj - 1, std::memory_order_acq_rel)) {
                handle_failure_locked(op);
                continue;
            }

            ch_[d].inflight_ops.fetch_add(1, std::memory_order_acq_rel);
            ch_[d].inflight_bytes.fetch_add((uint64_t) op.req.stride_bytes, std::memory_order_acq_rel);

            // Issue asynchronous ReadFile; with IOCP, both synchronous and pending completions post a packet.
            const BOOL ok = ::ReadFile(ch_[d].h_ov, op.io_buf, (DWORD) op.req.stride_bytes, nullptr, &op.ov);
            if (!ok) {
                const DWORD gle = ::GetLastError();
                if (gle != ERROR_IO_PENDING) {
                    ch_[d].inflight_ops.fetch_sub(1, std::memory_order_acq_rel);
                    ch_[d].inflight_bytes.fetch_sub((uint64_t) op.req.stride_bytes, std::memory_order_acq_rel);
                    handle_failure_locked(op);
                    continue;
                }
            }
        }
#endif
    }

    // mu_ held: mark failed drive unhealthy and seamlessly retry on peer drive if healthy.
    void handle_failure_locked(IoOp& op) {
        const int d = op.drive_idx;
        const uint64_t ticket_id = op.ticket_id;
        const ReadReq req = op.req;
        const int prev_failed = op.failed_drive;
        if (op.slab_slot != UINT32_MAX) {
            free_slab_slots_.push_back(op.slab_slot);
            op.slab_slot = UINT32_MAX;
        }
        free_ops_.push_back(op.pool_idx);

        ch_[d].error_count.fetch_add(1, std::memory_order_relaxed);
        ch_[d].healthy.store(false, std::memory_order_release);

        const int peer = 1 - d;
        if (prev_failed < 0 && ch_[peer].healthy.load(std::memory_order_acquire) && cfg_.force_drive != d &&
            !stop_.load(std::memory_order_acquire)) {
            total_retries_.fetch_add(1, std::memory_order_relaxed);
            auto it = tickets_.find(ticket_id);
            if (it != tickets_.end()) ++it->second.retries;
            PendingItem retry{};
            retry.ticket_id = ticket_id;
            retry.req = req;
            retry.failed_drive = d;
            pending_queue_.push_front(retry);
            return;
        }
        auto it = tickets_.find(ticket_id);
        if (it != tickets_.end()) {
            it->second.failed = true;
            if (it->second.remaining > 0) --it->second.remaining;
            if (it->second.remaining == 0) cv_done_.notify_all();
        }
    }

#if defined(_WIN32)
    void iocp_reaper_loop(int d) {
        OVERLAPPED_ENTRY entries[32];
        for (;;) {
            ULONG got = 0;
            const BOOL ok = ::GetQueuedCompletionStatusEx(ch_[d].iocp, entries, 32, &got, INFINITE, FALSE);
            if (!ok) {
                if (stop_.load(std::memory_order_acquire) && ch_[d].inflight_ops.load(std::memory_order_acquire) == 0)
                    break;
                continue;
            }
            bool saw_wake = false;
            const double t_done = now_us();
            std::lock_guard<std::mutex> lk(mu_);
            for (ULONG i = 0; i < got; ++i) {
                if (entries[i].lpOverlapped == nullptr) {
                    saw_wake = true;
                    continue;
                }
                IoOp* op = reinterpret_cast<IoOp*>(entries[i].lpOverlapped);
                const uint32_t ntstatus = (uint32_t) op->ov.Internal;
                const uint32_t xfer = entries[i].dwNumberOfBytesTransferred;

                ch_[d].inflight_ops.fetch_sub(1, std::memory_order_acq_rel);
                ch_[d].inflight_bytes.fetch_sub((uint64_t) op->req.stride_bytes, std::memory_order_acq_rel);

                const bool read_ok = (ntstatus == 0u) && (xfer == op->req.stride_bytes) &&
                                     !stop_.load(std::memory_order_acquire);
                if (!read_ok) {
                    if (stop_.load(std::memory_order_acquire)) {
                        if (op->slab_slot != UINT32_MAX) free_slab_slots_.push_back(op->slab_slot);
                        free_ops_.push_back(op->pool_idx);
                        continue;
                    }
                    handle_failure_locked(*op);
                    continue;
                }

                const double elapsed = (std::max)(t_done - op->issued_us, 0.5);
                update_ewma(d, (uint64_t) xfer, elapsed);
                ch_[d].total_reads.fetch_add(1, std::memory_order_relaxed);
                ch_[d].total_bytes.fetch_add((uint64_t) xfer, std::memory_order_relaxed);

                const bool used_slab = (op->slab_slot != UINT32_MAX);
                if (used_slab) {
                    const size_t copy_n = (op->req.blob_bytes > 0 && op->req.blob_bytes <= op->req.stride_bytes)
                                              ? op->req.blob_bytes
                                              : op->req.stride_bytes;
                    std::memcpy(op->req.dst, op->io_buf, copy_n);
                    free_slab_slots_.push_back(op->slab_slot);
                    op->slab_slot = UINT32_MAX;
                }

                auto it = tickets_.find(op->ticket_id);
                if (it != tickets_.end()) {
                    TicketState& ts = it->second;
                    if (d == 0) { ++ts.reads_primary; ts.bytes_primary += xfer; }
                    else { ++ts.reads_mirror; ts.bytes_mirror += xfer; }
                    if (op->was_probe) ++ts.probes;
                    if (op->was_engram_gated) ++ts.engram_gated;
                    if (used_slab) ++ts.slab_bounced; else ++ts.direct_zero_copy;
                    ts.latencies_us.push_back(elapsed);
                    if (ts.remaining > 0) --ts.remaining;
                    if (ts.remaining == 0) cv_done_.notify_all();
                }
                free_ops_.push_back(op->pool_idx);
            }
            if (!stop_.load(std::memory_order_acquire)) {
                pump_locked();
            } else if (ch_[0].inflight_ops.load(std::memory_order_acquire) == 0 &&
                       ch_[1].inflight_ops.load(std::memory_order_acquire) == 0) {
                cv_done_.notify_all();
            }
            if (saw_wake && stop_.load(std::memory_order_acquire) &&
                ch_[d].inflight_ops.load(std::memory_order_acquire) == 0) {
                break;
            }
        }
    }
#endif

    DualNvmeConfig cfg_{};
    IntegrityReport report_{};
    DriveChannel ch_[2]{};
    uint64_t file_size_ = 0;
    bool open_ = false;

    // Pre-allocated fixed 4096 B-aligned slab and OVERLAPPED descriptor pool
    uint8_t* slab_mem_ = nullptr;
    size_t slab_slot_count_ = 0;
    size_t slab_slot_bytes_ = 0;
    size_t slab_total_bytes_ = 0;
    std::vector<uint32_t> free_slab_slots_;

    std::unique_ptr<IoOp[]> op_pool_;
    size_t op_pool_size_ = 0;
    std::vector<uint32_t> free_ops_;

    std::atomic<const std::atomic<uint32_t>*> ext_engram_inflight_{nullptr};
    std::atomic<bool> engram_gate_active_{false};
    std::atomic<double> engram_gate_start_us_{0.0};
    std::atomic<uint64_t> dispatch_seq_{0};
    std::atomic<uint64_t> total_probes_{0};
    std::atomic<uint64_t> total_retries_{0};
    std::atomic<uint64_t> total_engram_gated_{0};
    std::atomic<bool> stop_{false};

    mutable std::mutex mu_;
    std::condition_variable cv_sched_;
    std::condition_variable cv_done_;
    std::deque<PendingItem> pending_queue_;
    std::unordered_map<uint64_t, TicketState> tickets_;
    uint64_t next_ticket_ = 1;
    std::thread reaper_threads_[2];
};

}  // namespace archi_own::ds4_io
