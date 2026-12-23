// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// engine_m5/core/m5_engine.hpp - Standalone Xe2 SYCL + Zen 5 AVX-512 hybrid inference engine for
// Mistral 5 Nano (NemoChonk-95B-A7B-Preview, native BF16-MXFP4 2-shard GGUF).
//
// Key design highlights:
//   * Zero external dependencies, zero modifications to engine/, engine_q4/, engine_ds4/, include/, include_q4/.
//   * In-order SYCL queue only (`h.depends_on` never used) and zero `#pragma clang fp contract(off)`.
//   * Zero-copy 2-shard GGUF mmap with `token_embd` (1.50 GiB) in Host RAM and ~6,650 / 14,336 L1 VRAM MXFP4 slots.
//   * Exploits `shortcut_moe_pos1` (Trap 3): reads MoE shortcut BEFORE Attention, launches cold MXFP4 experts
//     asynchronously on Zen 5 AVX-512 CPU threads in parallel with GPU GDP/DSA Attention + Shared + L1 experts.
//   * Handles all 4 NemoChonk block types (GdpDense, GdpOnly [no FFN], GdpMoe, DsaMoe) with ControlVector
//     hooks placed uniformly at every block end `l_out` (3072d x 3-stream per-stream Rank-1/Rank-2).
//   * TurnCheckpoint saves DSA FP8 KV + 32-layer GDP [24,128,64] + Conv [3,16896] keyed by
//     (cvec_on, cvec_mode, cvec_scale1, cvec_scale2) to prevent stale state reuse across steering changes.
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <future>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(_M_X64) || defined(__x86_64__)
#  include <immintrin.h>
#endif

#include "m5/memory/m5_gguf_loader.hpp"
#include "m5/memory/m5_vram_planner.hpp"
#include "m5/memory/m5_pack_cache.hpp"
#include "m5/kernels/cpu/m5_mxfp4_cpu.hpp"
#include "m5/kernels/wide_residual_m5_b70.hpp"
#include "m5/kernels/gdp_3step_b70.hpp"
#include "m5/kernels/dsa_m5_b70.hpp"
#include "m5/kernels/moe_latent_m5_b70.hpp"
#include "m5/kernels/cvec_m5_b70.hpp"
#include "m5/runtime/cvec_tap_m5.hpp"
#include "m5/runtime/m5_spec_drafter.hpp"
#include "m5/runtime/m5_mtp_engine.hpp"
#include "runtime/eviction_guard_b70.hpp"
#include "m5_sampler.hpp"

namespace archi_m5 {

using namespace archi_own::m5_io;
using namespace archi_own::m5_mem;
using namespace archi_own::m5_sycl;
using namespace archi_own::m5_cvec;
using namespace archi_own::m5_spec;
using namespace archi_own::m5_mtp;

/// Physical-core topology helper: detects largest L3 cache domain (e.g. Ryzen 9 9950X3D CCD0 96 MB 3D V-Cache)
/// via Win32 GetLogicalProcessorInformationEx(RelationCache / RelationProcessorCore) and lists physical cores
/// (excluding SMT siblings) first in that L3 domain, then remaining physical cores. Disabled via ARCHI_M5_NO_PIN=1.
struct M5CoreAffinityEntry {
    uint16_t group = 0u;
    uint64_t mask = 0u;
    bool primary_l3 = false;
};

inline std::vector<M5CoreAffinityEntry> detect_m5_physical_cores_l3_ordered() {
    std::vector<M5CoreAffinityEntry> out;
#if defined(_WIN32)
    const char* no_pin = archi::env::get("ARCHI_M5_NO_PIN");
    if (no_pin != nullptr && no_pin[0] == '1') return out;

    auto query_info = [](LOGICAL_PROCESSOR_RELATIONSHIP rel, std::vector<uint8_t>& buf) -> bool {
        DWORD len = 0;
        if (!GetLogicalProcessorInformationEx(rel, nullptr, &len) && GetLastError() != ERROR_INSUFFICIENT_BUFFER) {
            return false;
        }
        if (len == 0) return false;
        buf.resize(len);
        return GetLogicalProcessorInformationEx(
                   rel, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len) != 0;
    };

    // 1. Collect all L3 caches and select the largest L3 domain (9950X3D CCD0 = 96 MB > CCD1 = 32 MB)
    struct L3Dom { uint16_t group = 0u; uint64_t mask = 0u; uint32_t size = 0u; };
    std::vector<L3Dom> l3s;
    std::vector<uint8_t> buf_cache;
    if (query_info(RelationCache, buf_cache)) {
        size_t off = 0u;
        while (off < buf_cache.size()) {
            const auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf_cache.data() + off);
            if (info->Size == 0u) break;
            if (info->Relationship == RelationCache && info->Cache.Level == 3 &&
                (info->Cache.Type == CacheUnified || info->Cache.Type == CacheData)) {
                l3s.push_back(L3Dom{(uint16_t) info->Cache.GroupMask.Group,
                                    (uint64_t) info->Cache.GroupMask.Mask,
                                    (uint32_t) info->Cache.CacheSize});
            }
            off += info->Size;
        }
    }
    L3Dom best_l3{};
    for (const auto& d : l3s) {
        if (d.size > best_l3.size) best_l3 = d;
    }

    // 2. Collect physical cores (first logical thread bit of each RelationProcessorCore mask -> excludes SMT)
    std::vector<M5CoreAffinityEntry> primary_cores, secondary_cores;
    std::vector<uint8_t> buf_core;
    if (query_info(RelationProcessorCore, buf_core)) {
        size_t off = 0u;
        while (off < buf_core.size()) {
            const auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf_core.data() + off);
            if (info->Size == 0u) break;
            if (info->Relationship == RelationProcessorCore && info->Processor.GroupCount > 0) {
                const auto& gm = info->Processor.GroupMask[0];
                const uint64_t m = (uint64_t) gm.Mask;
                if (m != 0ull) {
                    const uint64_t first_bit = m & (~m + 1ull);
                    const bool in_best_l3 = (best_l3.mask != 0ull) &&
                                            ((uint16_t) gm.Group == best_l3.group) &&
                                            ((first_bit & best_l3.mask) != 0ull);
                    M5CoreAffinityEntry ent{(uint16_t) gm.Group, first_bit, in_best_l3};
                    if (in_best_l3) primary_cores.push_back(ent);
                    else secondary_cores.push_back(ent);
                }
            }
            off += info->Size;
        }
    }
    out.reserve(primary_cores.size() + secondary_cores.size());
    for (const auto& e : primary_cores) out.push_back(e);
    for (const auto& e : secondary_cores) out.push_back(e);
#endif
    return out;
}

inline void pin_current_thread_to_core(const M5CoreAffinityEntry& ent) noexcept {
#if defined(_WIN32)
    if (ent.mask == 0ull) return;
    GROUP_AFFINITY ga{};
    ga.Mask = (KAFFINITY) ent.mask;
    ga.Group = ent.group;
    (void) SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr);
#else
    (void) ent;
#endif
}

/// Lightweight persistent CPU thread pool with 1-CCD L3 physical-core pinning and lock-free Decode Spin-Epoch.
/// Inside `ScopedSpinEpoch`, workers spin via `_mm_pause()` with ZERO `cv_.wait` / `std::mutex` / `cv_.notify_all()`!
class M5CpuPool {
public:
    class ScopedSpinEpoch {
    public:
        explicit ScopedSpinEpoch(M5CpuPool& pool) noexcept : pool_(&pool) { pool_->enter_spin_epoch(); }
        ~ScopedSpinEpoch() noexcept { if (pool_) pool_->leave_spin_epoch(); }
        ScopedSpinEpoch(const ScopedSpinEpoch&) = delete;
        ScopedSpinEpoch& operator=(const ScopedSpinEpoch&) = delete;
    private:
        M5CpuPool* pool_ = nullptr;
    };

    M5CpuPool() = default;
    ~M5CpuPool() { stop(); }
    M5CpuPool(const M5CpuPool&) = delete;
    M5CpuPool& operator=(const M5CpuPool&) = delete;

    static inline void cpu_pause() noexcept {
#if defined(_M_X64) || defined(__x86_64__)
        _mm_pause();
#else
        std::this_thread::yield();
#endif
    }

    void start(int n_threads) {
        stop();
        const int nt = (std::max)(1, n_threads);
        n_threads_ = nt;
        affinities_ = detect_m5_physical_cores_l3_ordered();
        primary_l3_cores_ = 0;
        for (const auto& e : affinities_) if (e.primary_l3) ++primary_l3_cores_;
        if (nt <= 1) return;
        stop_.store(false, std::memory_order_relaxed);
        gen_.store(0, std::memory_order_relaxed);
        pending_.store(0, std::memory_order_relaxed);
        spin_epoch_depth_.store(0, std::memory_order_relaxed);
        sleeping_workers_.store(0, std::memory_order_relaxed);
        workers_.reserve((size_t) nt);
        for (int tid = 0; tid < nt; ++tid) {
            workers_.emplace_back([this, tid]() {
                if ((size_t) tid < affinities_.size()) {
                    pin_current_thread_to_core(affinities_[(size_t) tid]);
                }
                worker_loop(tid);
            });
        }
    }

    void stop() {
        wait();
        if (!workers_.empty()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_.store(true, std::memory_order_release);
                gen_.fetch_add(1, std::memory_order_release);
            }
            cv_.notify_all();
            for (auto& w : workers_) if (w.joinable()) w.join();
            workers_.clear();
        }
        n_threads_ = 1;
        spin_epoch_depth_.store(0, std::memory_order_relaxed);
        sleeping_workers_.store(0, std::memory_order_relaxed);
    }

    int size() const noexcept { return n_threads_; }
    int primary_l3_cores() const noexcept { return primary_l3_cores_; }
    int decode_ccd_threads() const noexcept {
        const int cap = (primary_l3_cores_ > 0) ? primary_l3_cores_ : 8;
        return (std::max)(1, (std::min)(n_threads_, cap));
    }

    void enter_spin_epoch() noexcept {
        if (workers_.empty()) return;
        const int prev = spin_epoch_depth_.fetch_add(1, std::memory_order_acq_rel);
        if (prev == 0 && sleeping_workers_.load(std::memory_order_acquire) > 0) {
            {
                std::lock_guard<std::mutex> lk(mu_);
            }
            cv_.notify_all();
        }
    }

    void leave_spin_epoch() noexcept {
        if (workers_.empty()) return;
        spin_epoch_depth_.fetch_sub(1, std::memory_order_acq_rel);
    }

    /// Launch `fn(tid, n_active)` asynchronously across `active_threads` workers (1..size(), non-blocking!).
    /// Inside ScopedSpinEpoch with all workers awake, performs ZERO mutex locks and ZERO cv_.notify_all()!
    void launch_async_n(int active_threads, std::function<void(int, int)> fn) {
        wait();
        const int max_w = (int) workers_.size();
        const int use_w = (std::max)(1, (std::min)(active_threads, max_w));
        if (workers_.empty() || use_w <= 1) {
            fn(0, 1);
            return;
        }
        task_fn_ = std::move(fn);
        active_workers_.store(use_w, std::memory_order_relaxed);
        pending_.store(use_w, std::memory_order_relaxed);
        async_active_ = true;
        if (spin_epoch_depth_.load(std::memory_order_acquire) > 0 &&
            sleeping_workers_.load(std::memory_order_acquire) == 0) {
            gen_.fetch_add(1, std::memory_order_release);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            gen_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
    }

    /// Synchronous lock-free parallel dispatch: executes `fn(tid, use_w)` across `use_w` threads and waits.
    void run_sync_n(int active_threads, std::function<void(int, int)> fn) {
        launch_async_n(active_threads, std::move(fn));
        wait();
    }

    /// Launch `fn(tid, n_workers)` asynchronously across all worker threads (non-blocking!).
    void launch_async(std::function<void(int, int)> fn) {
        launch_async_n(n_threads_, std::move(fn));
    }

    void wait() noexcept {
        if (!async_active_) return;
        while (pending_.load(std::memory_order_acquire) != 0) {
            cpu_pause();
        }
        async_active_ = false;
    }

private:
    void worker_loop(int tid) {
        constexpr int kSpinIters = 40000;
        uint64_t my_gen = 0;
        for (;;) {
            uint64_t g = gen_.load(std::memory_order_acquire);
            if (g == my_gen) {
                while (spin_epoch_depth_.load(std::memory_order_acquire) > 0) {
                    cpu_pause();
                    g = gen_.load(std::memory_order_acquire);
                    if (g != my_gen || stop_.load(std::memory_order_acquire)) break;
                }
            }
            if (g == my_gen && !stop_.load(std::memory_order_acquire)) {
                for (int s = 0; s < kSpinIters; ++s) {
                    cpu_pause();
                    g = gen_.load(std::memory_order_acquire);
                    if (g != my_gen || stop_.load(std::memory_order_acquire) ||
                        spin_epoch_depth_.load(std::memory_order_acquire) > 0) {
                        break;
                    }
                }
            }
            if (g == my_gen && !stop_.load(std::memory_order_acquire) &&
                spin_epoch_depth_.load(std::memory_order_acquire) == 0) {
                std::unique_lock<std::mutex> lk(mu_);
                sleeping_workers_.fetch_add(1, std::memory_order_acq_rel);
                cv_.wait(lk, [&]() {
                    return stop_.load(std::memory_order_acquire) ||
                           gen_.load(std::memory_order_acquire) != my_gen ||
                           spin_epoch_depth_.load(std::memory_order_acquire) > 0;
                });
                sleeping_workers_.fetch_sub(1, std::memory_order_acq_rel);
                g = gen_.load(std::memory_order_acquire);
            }
            if (stop_.load(std::memory_order_acquire)) return;
            if (g == my_gen) continue;
            my_gen = g;
            const int aw = active_workers_.load(std::memory_order_acquire);
            if (tid < aw) {
                if (task_fn_) task_fn_(tid, aw);
                pending_.fetch_sub(1, std::memory_order_release);
            }
        }
    }

    int n_threads_ = 1;
    int primary_l3_cores_ = 0;
    std::vector<M5CoreAffinityEntry> affinities_;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    alignas(64) std::atomic<bool> stop_{false};
    alignas(64) std::atomic<uint64_t> gen_{0};
    alignas(64) std::atomic<int> active_workers_{0};
    alignas(64) std::atomic<int> pending_{0};
    alignas(64) std::atomic<int> spin_epoch_depth_{0};
    alignas(64) std::atomic<int> sleeping_workers_{0};
    bool async_active_ = false;
    std::function<void(int, int)> task_fn_;
};

/// Fast SIMD vector accumulation `dst[i] += src[i]` (AVX2/FMA in generic TU, zero AVX-512 instructions!).
inline void m5_vec_add_f32(float* dst, const float* src, size_t n) noexcept {
    size_t i = 0;
#if defined(__AVX2__)
    for (; i + 8u <= n; i += 8u) {
        __m256 a = _mm256_loadu_ps(dst + i);
        __m256 b = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst + i, _mm256_add_ps(a, b));
    }
#endif
    for (; i < n; ++i) dst[i] += src[i];
}

namespace detail_m5_verify {

struct alignas(8) VerifyArgmaxPart {
    float max_v;
    int32_t argm;
};

/// Stage B4 Pass 1: Parallel chunk argmax over [W, V] (W * 64 WGs x 256 threads).
/// Strictly ignores non-finite logits and breaks ties by lowest token index (100% identical to M5TokenSampler::sample).
struct VerifyBatchArgmaxPartKernel {
    const float* logits;         // [W, V]
    uint32_t W;
    uint32_t V;
    uint32_t n_parts;            // 64
    VerifyArgmaxPart* parts;     // [W, n_parts]
    sycl::local_accessor<float, 1> sm_val;   // [16]
    sycl::local_accessor<int32_t, 1> sm_id;  // [16]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t wg = (uint32_t) it.get_group(0);
        const uint32_t t = wg / n_parts;
        const uint32_t g = wg % n_parts;
        if (t >= W) return;
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);  // 256
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t nsg = lsz / 16u;

        const uint32_t chunk = (V + n_parts - 1u) / n_parts;
        const uint32_t beg = g * chunk;
        const uint32_t end = (beg + chunk < V) ? (beg + chunk) : V;

        const float* lt = logits + (size_t) t * V;
        float best_v = -3.402823466e+38f;
        int32_t best_i = 0x7FFFFFFF;
        for (uint32_t i = beg + lid; i < end; i += lsz) {
            const float v = lt[i];
            if (sycl::isfinite(v) && (v > best_v || (v == best_v && (int32_t) i < best_i))) {
                best_v = v;
                best_i = (int32_t) i;
            }
        }
        for (uint32_t off = 8u; off > 0u; off >>= 1) {
            const float ov = sycl::shift_group_left(sg, best_v, off);
            const int32_t oi = sycl::shift_group_left(sg, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            sm_val[sg_id] = best_v;
            sm_id[sg_id] = best_i;
        }
        sycl::group_barrier(grp);
        if (lid == 0u) {
            float gv = sm_val[0];
            int32_t gi = sm_id[0];
            for (uint32_t s = 1u; s < nsg; ++s) {
                if (sm_val[s] > gv || (sm_val[s] == gv && sm_id[s] < gi)) {
                    gv = sm_val[s];
                    gi = sm_id[s];
                }
            }
            parts[(size_t) t * n_parts + g] = VerifyArgmaxPart{gv, gi};
        }
    }
};

/// Stage B4 Pass 2: Final 1 WG x 64 threads merge per verify token -> writes <= 20 B to Pinned Host USM!
struct VerifyBatchArgmaxFinalKernel {
    const VerifyArgmaxPart* parts;  // [W, n_parts]
    uint32_t W;
    uint32_t n_parts;               // <= 64
    int32_t* out_ids;               // Pinned [W]
    sycl::local_accessor<float, 1> sm_val;   // [4]
    sycl::local_accessor<int32_t, 1> sm_id;  // [4]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t t = (uint32_t) it.get_group(0);
        if (t >= W) return;
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);  // 64
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t nsg = lsz / 16u;

        float best_v = -3.402823466e+38f;
        int32_t best_i = 0x7FFFFFFF;
        if (lid < n_parts) {
            const VerifyArgmaxPart pr = parts[(size_t) t * n_parts + lid];
            best_v = pr.max_v;
            best_i = pr.argm;
        }
        for (uint32_t off = 8u; off > 0u; off >>= 1) {
            const float ov = sycl::shift_group_left(sg, best_v, off);
            const int32_t oi = sycl::shift_group_left(sg, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            sm_val[sg_id] = best_v;
            sm_id[sg_id] = best_i;
        }
        sycl::group_barrier(grp);
        if (lid == 0u) {
            float gv = sm_val[0];
            int32_t gi = sm_id[0];
            for (uint32_t s = 1u; s < nsg; ++s) {
                if (sm_val[s] > gv || (sm_val[s] == gv && sm_id[s] < gi)) {
                    gv = sm_val[s];
                    gi = sm_id[s];
                }
            }
            out_ids[t] = (gi == 0x7FFFFFFF) ? 0 : gi;
        }
    }
};

}  // namespace detail_m5_verify

struct M5EngineConfig {
    std::string model_path;
    uint32_t max_ctx = 32768u;
    uint32_t prefill_chunk = 512u;         // Prefill chunk size (default 512, CLI --prefill-chunk)
    int32_t l1_slots = -1;                 // -1 = auto from VRAM budget, >= 0 = explicit cap
    uint64_t wddm_reserve_mib = 1250ull;   // 1,250 MiB WDDM headroom (eviction_guard 1,100 MiB + 150 MiB)
    uint64_t scratch_mib = 256ull;         // ~256 MiB activation scratch
    int cpu_threads = 16;                  // Zen 5 AVX-512 cold-expert threads
    bool token_embd_on_host = true;        // Keep 1.50 GiB token_embd in Host RAM
    bool trunk_fp8 = true;                 // Per-Row Scaled FP8 E4M3FN for eligible 2D trunk layers
    bool trunk_fp8_output = true;          // Quantize output head (lm_head) to Per-Row FP8 E4M3FN
    uint32_t min_slots_per_moe_layer = 64u;  // Floor per MoE layer for non-uniform expert profile
    std::string expert_profile_path;       // Optional --expert-profile <json>
    std::string dump_expert_freq_path;     // Optional --dump-expert-freq <json>
    bool enable_turn_checkpoint = true;
    uint32_t max_turn_checkpoints = 4u;
    float max_think_frac = 0.75f;          // Thinking Budget Cap fraction (0 = disabled)
    bool use_graph = true;                 // Enable T==1 SYCL Command Graph + doorbell overlap
    bool profile_stages = false;           // --profile-stages: per-stage q_->wait() timing
    std::string pack_cache_path;           // Optional --pack-cache <path> fast-load binary cache
    M5CvecLoadOptions cvec_opts{};
    // Phase M5-SPEED / Plan B options (Stages S1..S4 & B1..B5)
    bool dynamic_l1 = false;               // --dynamic-l1 on|off (Stage B5 default: off)
    uint32_t dynamic_l1_threshold = 24u;   // Cold-hit threshold before promoting to L1
    uint32_t dynamic_l1_max_swaps = 1u;    // Max L1 slot swaps per decode step (<= 0.4 ms)
    M5SpecMode spec_mode = M5SpecMode::Auto;  // --spec-mode auto|dmtp_look|mtp|look|off
    std::string mtp_model_path = "auto";   // --mtp-model auto|<path>
    uint32_t spec_max_k = 4u;              // Max LOOK speculative draft tokens per round (W = K + 1 <= 5)
    uint32_t mtp_draft_k = 3u;             // --mtp-draft-k: MTP draft depth (Stage B5 default: 3 -> W=4)
    uint32_t mtp_hot_slots = 144u;         // --mtp-hot-slots: blk.40 Bias-ranked Hot MXFP4 experts in VRAM (Stage B2)
    uint32_t mtp_proxy_vocab = 0u;         // --mtp-proxy-vocab: 0 = Full-262K shared FP8 head (Stage B1)
    float mtp_tau_stop = 0.15f;            // --mtp-conf-min / --mtp-tau-stop: Full-262K step 1..2 early-stop threshold
    M5MtpMoeMode mtp_moe_mode = M5MtpMoeMode::Hybrid;  // --mtp-moe-mode hybrid|partial (Stage B2 default: hybrid)
    bool prefill_cold_stage = false;       // --prefill-cold-stage on|off (Stage B5 default: off)
    uint32_t prefill_cold_stage_min_toks = 48u;
    bool enable_eviction_guard = true;     // --eviction-guard on|off / --no-eviction-guard (Phase M5-XT1)
    M5GearPolicy gear_policy = M5GearPolicy::Dynamic;  // --m5-gear-policy dynamic|legacy (Phase M5-XT3)
};

struct M5StageProfile {
    uint64_t prefill_calls = 0u, prefill_tokens = 0u, decode_calls = 0u;
    double pf_embd_ms = 0, pf_router_ms = 0, pf_gdp_ms = 0, pf_dsa_ms = 0, pf_dense_ms = 0,
           pf_shared_ms = 0, pf_l1_ms = 0, pf_cold_ms = 0, pf_tail_ms = 0, pf_cvec_ms = 0, pf_head_ms = 0;
    double dc_embd_ms = 0, dc_router_ms = 0, dc_gdp_ms = 0, dc_dsa_ms = 0, dc_dense_ms = 0,
           dc_shared_ms = 0, dc_l1_ms = 0, dc_cold_ms = 0, dc_tail_ms = 0, dc_cvec_ms = 0, dc_head_ms = 0;
};

struct M5DeviceTensor {
    void* ptr = nullptr;
    float* row_scales = nullptr;  // Non-null only for kM5DevTypeFp8Row
    uint32_t gtype = 0u;
    uint32_t n0 = 0u;
    uint32_t n1 = 0u;
    size_t blob_offset = 0u;
    size_t scale_blob_offset = 0u;
    size_t data_bytes = 0u;
    size_t scale_bytes = 0u;
};

struct M5DeviceLayer {
    M5BlockKind kind = M5BlockKind::GdpOnly;
    int32_t dsa_idx = -1;
    int32_t gdp_idx = -1;

    float* hc_attn_read = nullptr;
    float* hc_attn_write = nullptr;
    float* hc_attn_mix = nullptr;
    float* attn_norm = nullptr;
    size_t off_hc_attn_read = 0u;
    size_t off_hc_attn_write = 0u;
    size_t off_hc_attn_mix = 0u;
    size_t off_attn_norm = 0u;

    M5DeviceTensor wq, wk, wv, wo;
    // GDP
    M5DeviceTensor wg, ssm_alpha, ssm_beta;
    M5DeviceTensor w_gdp_qkvg;  // Fused [wq; wk; wv; wg] when compatible
    M5DeviceTensor w_gdp_ab;    // Fused [ssm_alpha; ssm_beta] when compatible
    bool gdp_fused_qkvg = false;
    bool gdp_fused_ab = false;
    float* ssm_conv1d = nullptr;
    float* ssm_a = nullptr;
    float* ssm_dt_b = nullptr;
    float* ssm_norm = nullptr;
    size_t off_ssm_conv1d = 0u;
    size_t off_ssm_a = 0u;
    size_t off_ssm_dt_b = 0u;
    size_t off_ssm_norm = 0u;
    uint32_t ssm_norm_len = 0u;
    // DSA
    M5DeviceTensor w_dsa_qkvk;  // Fused [wq; wk; wv; idx_attn_k] when compatible
    bool dsa_fused_qkvk = false;
    float* idx_q_norm = nullptr;
    float* idx_q_norm_b = nullptr;
    float* idx_k_norm = nullptr;
    float* idx_k_norm_b = nullptr;
    size_t off_idx_q_norm = 0u;
    size_t off_idx_q_norm_b = 0u;
    size_t off_idx_k_norm = 0u;
    size_t off_idx_k_norm_b = 0u;
    M5DeviceTensor idx_attn_q_b, idx_attn_k, idx_proj;

    // FFN / MoE
    float* ffn_norm = nullptr;
    float* hc_ffn_read = nullptr;
    float* hc_ffn_write = nullptr;
    float* hc_ffn_mix = nullptr;
    size_t off_ffn_norm = 0u;
    size_t off_hc_ffn_read = 0u;
    size_t off_hc_ffn_write = 0u;
    size_t off_hc_ffn_mix = 0u;
    M5DeviceTensor ffn_up, ffn_down;

    float* hc_moe_read = nullptr;
    float* ffn_pre_exp_norm = nullptr;
    M5DeviceTensor ffn_gate_inp;
    float* ffn_exp_probs_b = nullptr;
    M5DeviceTensor ffn_latent_down, ffn_latent_up;
    float* ffn_routed_norm = nullptr;
    size_t off_hc_moe_read = 0u;
    size_t off_ffn_pre_exp_norm = 0u;
    size_t off_ffn_exp_probs_b = 0u;
    size_t off_ffn_routed_norm = 0u;
    M5DeviceTensor ffn_up_shexp, ffn_down_shexp;
};

struct M5DsaSnap {
    std::vector<uint8_t> k_fp8, v_fp8, ik_fp8;
    std::vector<float> k_scale, v_scale, ik_scale;
};

struct M5GdpSnap {
    std::vector<float> state;
    std::vector<float> conv;
};

struct M5TurnCheckpoint {
    bool valid = false;
    int32_t pos = 0;
    uint64_t lru_seq = 0u;
    std::vector<int32_t> tokens;
    bool cvec_on = false;
    int cvec_mode = 0;
    int cvec_apply_target = kCvecTargetBlockEnd;
    uint64_t cvec_epoch = 0u;
    float cvec_scale1 = 1.0f;
    float cvec_scale2 = 1.0f;
    float cvec_scale3 = 1.0f;
    float cvec_scale4 = 1.0f;
    float cvec_scale5 = 1.0f;
    float cvec_scale6 = 1.0f;
    std::vector<M5DsaSnap> dsa_snaps;
    std::vector<M5GdpSnap> gdp_snaps;
};

struct M5GenStats {
    uint32_t prompt_tokens = 0u;
    uint32_t reused_tokens = 0u;
    uint32_t generated_tokens = 0u;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    uint64_t l1_hits = 0u;
    uint64_t cpu_cold_hits = 0u;
    bool checkpoint_hit = false;
    bool think_budget_triggered = false;
    // Phase M5-SPEED telemetry
    uint64_t dyn_l1_swaps = 0u;
    uint64_t spec_rounds = 0u;
    uint64_t spec_drafted = 0u;
    uint64_t spec_accepted = 0u;
    uint64_t spec_look_rounds = 0u;
    uint64_t spec_look_accepted = 0u;
    uint64_t spec_mtp_rounds = 0u;
    uint64_t spec_mtp_accepted = 0u;
    uint64_t spec_mtp_pos_drafted[3] = {0u, 0u, 0u};
    uint64_t spec_mtp_pos_cond_trials[3] = {0u, 0u, 0u};
    uint64_t spec_mtp_pos_accepted[3] = {0u, 0u, 0u};
    uint64_t verify_graph_rounds = 0u;
    double verify_graph_ms = 0.0;
    uint64_t spec_geardown_steps = 0u;
    uint64_t prefill_cold_staged_experts = 0u;
    uint64_t vram_free_min_mib = 0u;
    uint64_t gear_rounds[4] = {0u, 0u, 0u, 0u};
};

class M5Engine {
public:
    static constexpr uint32_t kMaxChunkT = 512u;
    static constexpr uint32_t kVerifyMaxW = 6u;  // Max verify batch W = K + 1 (K <= 5)

    M5Engine() = default;
    ~M5Engine() { shutdown(); }
    M5Engine(const M5Engine&) = delete;
    M5Engine& operator=(const M5Engine&) = delete;

    bool init(const M5EngineConfig& cfg, std::string& err) {
        archi_own::eviction_guard_b70::disable_console_quick_edit();
        shutdown();
        cfg_ = cfg;

        if (!model_.load(cfg.model_path, err)) {
            return false;
        }
        const auto& hp = model_.hparams();
        if (cfg_.max_ctx == 0u || cfg_.max_ctx > hp.max_context) {
            cfg_.max_ctx = (std::min)(hp.max_context, 32768u);
        }
        if (cfg_.prefill_chunk == 0u) cfg_.prefill_chunk = kMaxChunkT;
        if (cfg_.prefill_chunk > kMaxChunkT) cfg_.prefill_chunk = kMaxChunkT;
        active_chunk_t_ = (std::min)(cfg_.prefill_chunk, cfg_.max_ctx);
        if (active_chunk_t_ == 0u) active_chunk_t_ = 1u;

        // Create In-Order SYCL GPU queue (falls back to default selector if no GPU).
        try {
            auto gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
            sycl::device dev = gpus.empty() ? sycl::device(sycl::default_selector_v) : gpus[0];
            q_ = std::make_unique<sycl::queue>(dev, sycl::property::queue::in_order{});
            device_name_ = dev.get_info<sycl::info::device::name>();
            is_integrated_gpu_ = dev.get_info<sycl::info::device::host_unified_memory>();
            total_vram_bytes_ = dev.get_info<sycl::info::device::global_mem_size>();
            xmx_enabled_ = archi_own::m5_sycl::detail_m5_wr::m5_device_supports_bf16_xmx(dev);
        } catch (const std::exception& ex) {
            err = std::string("M5Engine: SYCL queue creation failed: ") + ex.what();
            return false;
        }

        // Cache host copy of hc_head_read.weight (3-stream readout weights) before any mapping release.
        has_hc_head_read_ = false;
        h_hc_head_read_ = {0.0f, 0.0f, 0.0f};
        {
            const auto& hhr = model_.hc_head_read();
            if (hhr.data != nullptr && hhr.numel() >= 3u) {
                std::vector<float> tmp_hhr;
                if (tensor_to_f32_vec(hhr.data, hhr.gtype, (size_t) hhr.numel(), tmp_hhr) && tmp_hhr.size() >= 3u) {
                    h_hc_head_read_[0] = tmp_hhr[0];
                    h_hc_head_read_[1] = tmp_hhr[1];
                    h_hc_head_read_[2] = tmp_hhr[2];
                    has_hc_head_read_ = true;
                }
            }
        }

        // Load optional ControlVector (host side first so VRAM planner accounts for it).
        M5CvecHostData cvec_host{};
        if (!cfg_.cvec_opts.files.empty()) {
            if (!load_m5_cvec_gguf(cfg_.cvec_opts, hp.n_layer, hp.n_embd, cvec_host, err)) {
                shutdown();
                return false;
            }
        }

        // Optional non-uniform expert priority profile (--expert-profile)
        std::vector<M5ExpertSlotId> priority_order;
        if (!cfg_.expert_profile_path.empty()) {
            if (!load_m5_expert_profile_json(cfg_.expert_profile_path, hp, priority_order, err)) {
                shutdown();
                return false;
            }
        }

        // Compute source fingerprints BEFORE touching weight data or releasing mappings.
        pack_cache_status_ = "off";
        M5PackFingerprint pack_fp{};
        if (!cfg_.pack_cache_path.empty()) {
            pack_fp = compute_pack_fingerprint(model_.shards(), cfg_.expert_profile_path);
        }

        // Plan trunk + L1 expert layout & allocate d_trunk_blob_ + bind_trunk_ptrs() (no GGUF quantization yet).
        if (!prepare_trunk_layout_and_alloc(err)) {
            shutdown();
            return false;
        }

        // Allocate DSA FP8 KV caches & GDP recurrent/conv states + scratch buffers (incl. Verify Ring & Prefill Cold Stage).
        if (!alloc_states_and_scratch(err)) {
            shutdown();
            return false;
        }

        // Resolve & load optional blk.40 Fast Partial-MTP sidecar BEFORE live_free_after_fixed so L1 auto-sizing
        // preserves >= 1,250 MiB WDDM headroom automatically!
        effective_spec_mode_ = cfg_.spec_mode;
        mtp_status_ = "off";
        if (cfg_.spec_mode == M5SpecMode::Auto || cfg_.spec_mode == M5SpecMode::DmtpLook ||
            cfg_.spec_mode == M5SpecMode::Mtp) {
            std::string mtp_path = resolve_mtp_sidecar_path(cfg_.model_path, cfg_.mtp_model_path);
            if (!mtp_path.empty()) {
                auto mtp_gguf = std::make_unique<M5MtpGgufModel>();
                std::string merr;
                if (mtp_gguf->load(mtp_path, hp, merr)) {
                    uint32_t eff_hot = (std::min)(cfg_.mtp_hot_slots, mtp_gguf->params().n_expert);
                    const uint64_t free_now = query_vram_free_bytes();
                    const uint64_t min_keep = (std::max)(1024ull, cfg_.wddm_reserve_mib) * 1024ull * 1024ull + (128ull << 20);
                    if (free_now > 0u) {
                        const uint64_t base_bytes = M5MtpEngine::estimate_vram_bytes(*mtp_gguf, cfg_.max_ctx, 0u);
                        const uint64_t up_b = (mtp_gguf->raw().expert_up_bytes() + 255ull) & ~255ull;
                        const uint64_t dn_b = (mtp_gguf->raw().expert_down_bytes() + 255ull) & ~255ull;
                        const uint64_t per_slot = up_b + dn_b;
                        if (free_now <= min_keep + base_bytes) {
                            eff_hot = 0u;
                        } else if (per_slot > 0u) {
                            const uint32_t max_fit = (uint32_t) ((free_now - min_keep - base_bytes) / per_slot);
                            if (eff_hot > max_fit) eff_hot = max_fit;
                        }
                    }
                    const uint64_t est_bytes = M5MtpEngine::estimate_vram_bytes(*mtp_gguf, cfg_.max_ctx, eff_hot);
                    const bool vram_ok = (free_now == 0u) || (free_now > est_bytes + min_keep);
                    if (vram_ok && mtp_.init(*q_, *mtp_gguf, cfg_.max_ctx,
                                             d_output_.ptr, d_output_.row_scales, d_output_.gtype,
                                             hp.vocab_size, eff_hot, cfg_.mtp_proxy_vocab,
                                             cfg_.trunk_fp8, cfg_.use_graph, cfg_.cpu_threads, merr,
                                             cfg_.mtp_moe_mode, /*doorbell_ok=*/false)) {
                        mtp_.adopt_model(std::move(mtp_gguf));
                        mtp_status_ = "loaded(" + std::to_string(mtp_.hot_slots()) + "hot," +
                                      std::to_string(mtp_.proxy_vocab()) + "v," +
                                      m5_mtp_moe_mode_name(mtp_.moe_mode()) + ")";
                        if (effective_spec_mode_ == M5SpecMode::Auto) {
                            effective_spec_mode_ = M5SpecMode::DmtpLook;
                        }
                    } else {
                        std::fprintf(stderr, "[architec-m5] note: MTP sidecar fallback to LOOK (%s)\n",
                                     vram_ok ? merr.c_str() : "insufficient VRAM headroom");
                        mtp_status_ = "fallback_look";
                        effective_spec_mode_ = (cfg_.spec_mode == M5SpecMode::Mtp) ? M5SpecMode::Off : M5SpecMode::Look;
                    }
                } else {
                    std::fprintf(stderr, "[architec-m5] note: MTP sidecar load skipped (%s) -> fallback LOOK\n", merr.c_str());
                    mtp_status_ = "fallback_look";
                    effective_spec_mode_ = (cfg_.spec_mode == M5SpecMode::Mtp) ? M5SpecMode::Off : M5SpecMode::Look;
                }
            } else {
                mtp_status_ = "not_found";
                effective_spec_mode_ = (cfg_.spec_mode == M5SpecMode::Mtp) ? M5SpecMode::Off : M5SpecMode::Look;
            }
        }

        // Upload ControlVector to VRAM before sizing L1 pool (0 B when disabled).
        if (cvec_host.loaded) {
            if (!cvec_.upload(*q_, cvec_host, err)) {
                shutdown();
                return false;
            }
            req_cvec_on_ = true;
            req_cvec_scale1_ = 1.0f;
            req_cvec_scale2_ = 1.0f;
            req_cvec_scale3_ = 1.0f;
            req_cvec_scale4_ = 1.0f;
            req_cvec_scale5_ = 1.0f;
            req_cvec_scale6_ = 1.0f;
        } else {
            req_cvec_on_ = false;
            req_cvec_scale1_ = 1.0f;
            req_cvec_scale2_ = 1.0f;
            req_cvec_scale3_ = 1.0f;
            req_cvec_scale4_ = 1.0f;
            req_cvec_scale5_ = 1.0f;
            req_cvec_scale6_ = 1.0f;
        }
        q_->wait();

        // Two-stage VRAM placement plan: measure exact free VRAM AFTER fixed allocations (trunk + KV + scratch + CVec)
        // so L1 fills right up to wddm_reserve_mib (default 1,250 MiB, >= 1,100 MiB eviction guard) with zero waste.
        M5VramBudgetConfig bcfg{};
        bcfg.total_vram_bytes = total_vram_bytes_;
        bcfg.wddm_reserve_bytes = cfg_.wddm_reserve_mib * 1024ull * 1024ull;
        bcfg.scratch_bytes = cfg_.scratch_mib * 1024ull * 1024ull;
        bcfg.max_ctx = cfg_.max_ctx;
        bcfg.l1_slots_override = cfg_.l1_slots;
        bcfg.token_embd_on_host = cfg_.token_embd_on_host;
        bcfg.trunk_fp8 = cfg_.trunk_fp8;
        bcfg.trunk_fp8_output = cfg_.trunk_fp8_output;
        bcfg.min_slots_per_moe_layer = cfg_.min_slots_per_moe_layer;
        bcfg.cvec_enabled = cvec_host.loaded;
        bcfg.cvec_rank = (uint32_t) cvec_host.rank;

        const uint64_t live_free_after_fixed = query_vram_free_bytes();
        uint32_t live_fit = 0u;
        uint32_t target_slots = 0u;
        if (live_free_after_fixed > 0u && l1_slot_stride_ > 0u) {
            // Reserve extra headroom for post-L1 SYCL Command Graph capture (T=1 + Multi-Width Verify + MTP Hybrid)
            // so runtime free VRAM reliably stays >= 1,024 MiB (target >= wddm_reserve_mib)!
            const uint64_t graph_headroom = cfg_.use_graph ? (224ull << 20) : (64ull << 20);
            const uint64_t total_keep = bcfg.wddm_reserve_bytes + graph_headroom;
            const uint64_t avail_l1 = (live_free_after_fixed > total_keep)
                                          ? (live_free_after_fixed - total_keep)
                                          : 0u;
            live_fit = (uint32_t) (avail_l1 / l1_slot_stride_);
            target_slots = (cfg_.l1_slots >= 0)
                               ? (std::min)(live_fit, (uint32_t) cfg_.l1_slots)
                               : live_fit;
        }

        const size_t embd_nbytes = model_.tok_embd().nbytes;
        tok_embd_gtype_ = model_.tok_embd().gtype;
        tok_embd_row_bytes_ = model_.tok_embd().row_bytes;

        bool cache_hit = false;
        M5PackCacheHeader cached_hdr{};
        if (!cfg_.pack_cache_path.empty()) {
            std::string miss_why;
            if (read_and_validate_pack_header(
                    cfg_.pack_cache_path, pack_fp,
                    hp.n_layer, hp.n_expert,
                    cfg_.trunk_fp8, cfg_.trunk_fp8_output,
                    fused_flags_, cfg_.min_slots_per_moe_layer,
                    cfg_.l1_slots, live_free_after_fixed, live_fit,
                    trunk_blob_bytes_, l1_slot_stride_, l1_down_offset_,
                    tok_embd_gtype_, tok_embd_row_bytes_, embd_nbytes,
                    cached_hdr, miss_why)) {
                M5VramBudgetConfig hit_bcfg = bcfg;
                if (l1_slot_stride_ > 0u) {
                    hit_bcfg.total_vram_bytes = (std::max)(hit_bcfg.total_vram_bytes,
                                                           (uint64_t) cached_hdr.l1_slots * l1_slot_stride_ +
                                                               hit_bcfg.wddm_reserve_bytes + (16ull << 30));
                }
                hit_bcfg.l1_slots_override = (int32_t) cached_hdr.l1_slots;
                M5PlacementPlan probe_plan = build_m5_placement_plan(
                    model_, hit_bcfg, priority_order.empty() ? nullptr : &priority_order);
                if (probe_plan.l1_expert_slots == cached_hdr.l1_slots &&
                    probe_plan.host_cold_expert_slots == cached_hdr.cold_slots &&
                    hash_slot_table(probe_plan.slot_table) == cached_hdr.slot_table_fnv1a64) {
                    plan_ = std::move(probe_plan);
                    cache_hit = true;
                } else {
                    miss_why = "slot table probe mismatch";
                }
            }
            if (!cache_hit && !miss_why.empty()) {
                std::fprintf(stderr, "[architec-m5] info: pack-cache miss (%s)\n", miss_why.c_str());
            }
        }

        if (cache_hit) {
            if (!plan_.slot_table.empty()) {
                d_slot_table_ = alloc_dev<int32_t>(plan_.slot_table.size(), err, "d_slot_table");
                if (!d_slot_table_) {
                    shutdown();
                    return false;
                }
                q_->memcpy(d_slot_table_, plan_.slot_table.data(), plan_.slot_table.size() * sizeof(int32_t)).wait();
            }
            if (!alloc_l1_and_host_pools(embd_nbytes, err, /*host_mapped_from_pack=*/true)) {
                shutdown();
                return false;
            }
            // Stream GPU regions first and close FILE_FLAG_NO_BUFFERING before opening mmap views,
            // so Windows Cache Manager never invalidates standby pages of the mapped host pools.
            if (!load_pack_cache_regions(*q_, cfg_.pack_cache_path, cached_hdr,
                                         d_trunk_blob_, d_l1_pool_,
                                         nullptr, nullptr, err)) {
                shutdown();
                return false;
            }
            const size_t cold_bytes = (size_t) cached_hdr.cold_bytes;
            std::string mmap_err;
            const bool mapped_host =
                (embd_nbytes == 0u || h_embd_ram_.map_file_view(cfg_.pack_cache_path, cached_hdr.embd_offset, embd_nbytes, mmap_err)) &&
                (cold_bytes == 0u || h_cold_pool_.map_file_view(cfg_.pack_cache_path, cached_hdr.cold_offset, cold_bytes, mmap_err));
            if (mapped_host) {
                (void) h_embd_ram_.prefetch_to_ram();
                (void) h_cold_pool_.prefetch_to_ram();
            } else {
                h_embd_ram_.reset();
                h_cold_pool_.reset();
                if ((embd_nbytes > 0u && !h_embd_ram_.allocate(embd_nbytes)) ||
                    (cold_bytes > 0u && !h_cold_pool_.allocate(cold_bytes))) {
                    err = "M5Engine: Host RAM OOM allocating cold/embd fallback (" + mmap_err + ")";
                    shutdown();
                    return false;
                }
                if (!load_pack_cache_regions(*q_, cfg_.pack_cache_path, cached_hdr,
                                             nullptr, nullptr,
                                             h_embd_ram_.get(), h_cold_pool_.get(), err)) {
                    shutdown();
                    return false;
                }
            }
            model_.release_mappings();
            pack_cache_status_ = "hit";
        } else {
            // Upload trunk weights (with optional parallel Per-Row FP8 E4M3 quantization) to VRAM.
            if (!upload_trunk_weights_data(err)) {
                shutdown();
                return false;
            }
            if (live_free_after_fixed > 0u && l1_slot_stride_ > 0u) {
                // Ensure build_m5_placement_plan honors exact live_fit rather than conservative static scratch estimate.
                bcfg.total_vram_bytes = (std::max)(bcfg.total_vram_bytes,
                                                   (uint64_t) target_slots * l1_slot_stride_ +
                                                       bcfg.wddm_reserve_bytes + (16ull << 30));
                bcfg.l1_slots_override = (int32_t) target_slots;
            }
            plan_ = build_m5_placement_plan(model_, bcfg, priority_order.empty() ? nullptr : &priority_order);

            // Upload GPU-resident slot_table for zero-host-sync GPU Router Top-K L1 dispatch
            if (!plan_.slot_table.empty()) {
                d_slot_table_ = alloc_dev<int32_t>(plan_.slot_table.size(), err, "d_slot_table");
                if (!d_slot_table_) {
                    shutdown();
                    return false;
                }
                q_->memcpy(d_slot_table_, plan_.slot_table.data(), plan_.slot_table.size() * sizeof(int32_t)).wait();
            }

            // Single-pass parallel load from GGUF (NVMe/HDD) + immediately release OS file mappings.
            if (!upload_l1_and_preload_host(err)) {
                shutdown();
                return false;
            }

            if (!cfg_.pack_cache_path.empty()) {
                std::string save_err;
                const uint64_t l1_bytes = (uint64_t) plan_.l1_expert_slots * l1_slot_stride_;
                const uint64_t cold_bytes = (uint64_t) plan_.host_cold_expert_slots * l1_slot_stride_;
                if (save_pack_cache_file(
                        *q_, cfg_.pack_cache_path, pack_fp, plan_.slot_table,
                        hp.n_layer, hp.n_expert,
                        cfg_.trunk_fp8, cfg_.trunk_fp8_output,
                        fused_flags_, cfg_.min_slots_per_moe_layer,
                        plan_.l1_expert_slots, plan_.host_cold_expert_slots,
                        l1_slot_stride_, l1_down_offset_,
                        tok_embd_gtype_, tok_embd_row_bytes_,
                        d_trunk_blob_, trunk_blob_bytes_,
                        d_l1_pool_, l1_bytes,
                        h_embd_ram_.get(), embd_nbytes,
                        h_cold_pool_.get(), cold_bytes,
                        save_err)) {
                    pack_cache_status_ = "miss_saved";
                } else {
                    std::fprintf(stderr, "[architec-m5] warning: pack-cache write skipped (%s)\n", save_err.c_str());
                    pack_cache_status_ = "miss_skipped";
                }
            }
        }

        expert_freq_.assign((size_t) hp.n_layer * hp.n_expert, 0u);
        total_expert_selections_ = 0u;
        // Initialize Zero-Regraph dynamic L1 promotion tracking (Stage M5-S1)
        dyn_l1_hotness_.assign((size_t) hp.n_layer * hp.n_expert, 0u);
        dyn_cold_streak_.assign((size_t) hp.n_layer * hp.n_expert, 0u);
        dyn_cold_ptr_override_.assign((size_t) hp.n_layer * hp.n_expert, nullptr);
        dyn_cold_arena_.clear();
        l1_layer_counts_.assign(hp.n_layer, 0u);
        for (const auto& own : plan_.l1_slot_owners) {
            if (own.layer < hp.n_layer) ++l1_layer_counts_[own.layer];
        }
        // Seed initial L1 slot hotness above 0 so untouched profiled experts resist premature eviction
        for (size_t s = 0; s < plan_.l1_slot_owners.size(); ++s) {
            const auto& own = plan_.l1_slot_owners[s];
            dyn_l1_hotness_[(size_t) own.layer * hp.n_expert + own.expert] = 4u;
        }
        dyn_l1_total_swaps_ = 0u;
        turn_checkpoints_.resize(cfg_.max_turn_checkpoints);
        pool_.start(cfg_.cpu_threads);
#if ARCHI_M5_HAS_SYCL_GRAPH
        graph_ok_ = cfg_.use_graph;
        doorbell_ok_ = graph_ok_ && m5_probe_doorbell_visible(*q_);
#else
        graph_ok_ = false;
        doorbell_ok_ = false;
#endif
        if (mtp_.initialized()) {
            mtp_.set_doorbell_ok(doorbell_ok_);
        }
        reset_state();
        vram_free_min_mib_ = query_vram_free_mib();
        initialized_ = true;
        if (cfg_.enable_eviction_guard) {
            arm_eviction_guard();
        }
        return true;
    }

    void shutdown() noexcept {
        disarm_eviction_guard();
        if (initialized_ && !cfg_.dump_expert_freq_path.empty() && total_expert_selections_ > 0u) {
            std::string ign;
            (void) dump_expert_freq(cfg_.dump_expert_freq_path, ign);
        }
        pool_.stop();
        if (q_) {
            try { q_->wait(); } catch (...) {}
#if ARCHI_M5_HAS_SYCL_GRAPH
            for (auto& g : decode_graphs_) g.reset();
            for (auto& row : verify_graphs_) {
                for (auto& g : row) g.reset();
            }
#endif
            cvec_.release(*q_);
            mtp_.shutdown();
            dsa_split_scratch_.free(*q_);
            for (auto& kc : dsa_kv_) kc.free(*q_);
            dsa_kv_.clear();
            if (d_touch_buf_) {
                try { sycl::free(d_touch_buf_, *q_); } catch (...) {}
                d_touch_buf_ = nullptr;
            }
            for (void* p : dev_allocs_) {
                if (p) {
                    try { sycl::free(p, *q_); } catch (...) {}
                }
            }
            dev_allocs_.clear();
            for (void* p : host_pin_allocs_) {
                if (p) {
                    try { sycl::free(p, *q_); } catch (...) {}
                }
            }
            host_pin_allocs_.clear();
            q_.reset();
        }
        h_pin_route_ids_ = nullptr;
        h_pin_route_w_ = nullptr;
        h_pin_lat_in_ = nullptr;
        h_pin_lat_cold_ = nullptr;
        h_pin_l1_groups_ = nullptr;
        h_pin_l1_xmx_tiles_ = nullptr;
        h_pin_l1_csr_tok_ = nullptr;
        h_pin_l1_csr_task_ = nullptr;
        h_pin_l1_csr_w_ = nullptr;
        h_pin_embd_ = nullptr;
        h_pin_step_ctrl_ = nullptr;
        h_pin_sync_slots_ = nullptr;
        h_pin_verify_sync_slots_ = nullptr;
        h_pin_verify_argmax_ = nullptr;
        h_pin_dyn_stage_ = nullptr;
        h_pin_prefill_cold_stage_ = nullptr;
        h_pin_stage_tasks_ = nullptr;
        d_step_ctrl_ = nullptr;
        d_layer_n_cold_ = nullptr;
        d_gdp_all_state_ = nullptr;
        d_verify_state_ring_ = nullptr;
        d_verify_logits_ = nullptr;
        d_verify_argmax_part_ = nullptr;
        d_l1_shared_ = nullptr;
        d_last_h_ = nullptr;
        d_prefill_cold_stage_ = nullptr;
        d_stage_tasks_ = nullptr;
        gdp_layer_stride_elems_ = 0u;
        gdp_all_state_elems_ = 0u;
        prefill_cold_stage_slots_ = 0u;
        dyn_l1_hotness_.clear();
        dyn_cold_streak_.clear();
        dyn_cold_ptr_override_.clear();
        dyn_cold_arena_.clear();
        l1_layer_counts_.clear();
        dyn_l1_total_swaps_ = 0u;
        effective_spec_mode_ = M5SpecMode::Off;
        mtp_status_ = "off";
        h_eager_verify_route_ids_.clear();
        moe_ord_of_layer_.clear();
        moe_layer_indices_.clear();
        graph_ok_ = false;
        doorbell_ok_ = false;
        decode_step_seq_ = 0u;
        d_l1_xmx_tiles_ = nullptr;
        xmx_scratch_ = {};
        d_l1_csr_tok_ = nullptr;
        d_l1_csr_task_ = nullptr;
        d_l1_csr_w_ = nullptr;
        xmx_enabled_ = false;
        d_slot_table_ = nullptr;
        d_trunk_blob_ = nullptr;
        trunk_blob_bytes_ = 0u;
        fused_flags_ = 0u;
        d_output_norm_ = nullptr;
        d_hc_head_read_ = nullptr;
        has_hc_head_read_ = false;
        h_hc_head_read_ = {0.0f, 0.0f, 0.0f};
        d_output_ = {};
        dev_layers_.clear();
        gdp_state_ptrs_.clear();
        gdp_conv_ptrs_.clear();
        d_l1_pool_ = nullptr;
        h_embd_ram_.reset();
        h_cold_pool_.reset();
        cold_slot_table_.clear();
        pack_cache_status_ = "off";
        cvec_epoch_ = 0u;
        turn_checkpoints_.clear();
        model_.clear();
        initialized_ = false;
    }

    bool initialized() const noexcept { return initialized_; }
    const M5EngineConfig& config() const noexcept { return cfg_; }
    const M5HParams& hparams() const noexcept { return model_.hparams(); }
    const M5PlacementPlan& placement_plan() const noexcept { return plan_; }
    const std::string& device_name() const noexcept { return device_name_; }
    bool xmx_enabled() const noexcept { return xmx_enabled_; }
    bool use_graph() const noexcept { return graph_ok_ && doorbell_ok_; }
    bool doorbell_enabled() const noexcept { return doorbell_ok_; }
    bool dynamic_l1_enabled() const noexcept { return cfg_.dynamic_l1 && d_l1_pool_ != nullptr && d_slot_table_ != nullptr; }
    uint64_t dynamic_l1_swaps() const noexcept { return dyn_l1_total_swaps_; }
    M5SpecMode effective_spec_mode() const noexcept { return effective_spec_mode_; }
    void set_spec_mode_runtime(M5SpecMode m) noexcept {
        if (m == M5SpecMode::Off) {
            effective_spec_mode_ = M5SpecMode::Off;
        } else if (m == M5SpecMode::Look) {
            effective_spec_mode_ = (d_verify_state_ring_ != nullptr) ? M5SpecMode::Look : M5SpecMode::Off;
        } else if (m == M5SpecMode::Mtp) {
            effective_spec_mode_ = (d_verify_state_ring_ != nullptr && mtp_.initialized()) ? M5SpecMode::Mtp : M5SpecMode::Off;
        } else {
            effective_spec_mode_ = (d_verify_state_ring_ != nullptr)
                                       ? (mtp_.initialized() ? M5SpecMode::DmtpLook : M5SpecMode::Look)
                                       : M5SpecMode::Off;
        }
    }
    void set_dynamic_l1_runtime(bool on) noexcept { cfg_.dynamic_l1 = on; }
    void set_prefill_cold_stage_runtime(bool on) noexcept { cfg_.prefill_cold_stage = on; }
    void set_mtp_moe_mode(M5MtpMoeMode mode) noexcept {
        cfg_.mtp_moe_mode = mode;
        if (mtp_.initialized()) {
            mtp_.set_moe_mode(mode);
            mtp_status_ = "loaded(" + std::to_string(mtp_.hot_slots()) + "hot," +
                          std::to_string(mtp_.proxy_vocab()) + "v," +
                          m5_mtp_moe_mode_name(mtp_.moe_mode()) + ")";
        }
    }
    M5MtpMoeMode mtp_moe_mode() const noexcept { return mtp_.initialized() ? mtp_.moe_mode() : cfg_.mtp_moe_mode; }
    void set_mtp_draft_k(uint32_t k) noexcept { cfg_.mtp_draft_k = (std::max)(1u, (std::min)(k, 4u)); }
    void set_mtp_conf_min(float c) noexcept { cfg_.mtp_tau_stop = c; }
    void set_gear_policy_runtime(M5GearPolicy p) noexcept { cfg_.gear_policy = p; spec_ctl_.set_policy(p); }
    M5GearPolicy gear_policy() const noexcept { return cfg_.gear_policy; }
    uint64_t last_gear_rounds(uint32_t g) const noexcept { return (g < 4u) ? last_gear_rounds_[g] : 0u; }
    bool has_mtp() const noexcept { return mtp_.initialized(); }
    const std::string& mtp_status() const noexcept { return mtp_status_; }
    int cpu_primary_l3_cores() const noexcept { return pool_.primary_l3_cores(); }
    bool prefill_cold_stage_active() const noexcept { return prefill_cold_stage_slots_ > 0u; }
    const std::string& pack_cache_status() const noexcept { return pack_cache_status_; }
    const M5StageProfile& stage_profile() const noexcept { return stage_prof_; }
    void reset_stage_profile() noexcept { stage_prof_ = M5StageProfile{}; }
    bool has_cvec() const noexcept { return cvec_.loaded; }
    std::string cvec_info_summary() const { return cvec_.summary; }
    int cvec_mode() const noexcept { return cvec_.mode; }
    int cvec_apply_target() const noexcept { return cvec_.apply_target; }
    uint32_t current_pos() const noexcept { return cur_pos_; }
    uint64_t total_expert_selections() const noexcept { return total_expert_selections_; }

    /// Write accumulated per-(layer, expert) router selection counts to a JSON file compatible with `--expert-profile`.
    bool dump_expert_freq(const std::string& path, std::string& err) const {
        if (path.empty()) return true;
        const auto& hp = model_.hparams();
        if (expert_freq_.size() < (size_t) hp.n_layer * hp.n_expert) {
            err = "M5Engine::dump_expert_freq: frequency table not initialized";
            return false;
        }
        const std::string tmp_path = path + ".tmp";
        std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
        if (!f) {
            err = "M5Engine::dump_expert_freq: cannot open " + tmp_path;
            return false;
        }
        f << "{\n"
          << "  \"n_layer\": " << hp.n_layer << ",\n"
          << "  \"n_expert\": " << hp.n_expert << ",\n"
          << "  \"total_selections\": " << total_expert_selections_ << ",\n"
          << "  \"layers\": {\n";
        bool first_layer = true;
        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            const auto kind = hp.block_kind[il];
            if (kind != M5BlockKind::GdpMoe && kind != M5BlockKind::DsaMoe) continue;
            if (!first_layer) f << ",\n";
            first_layer = false;
            f << "    \"" << il << "\": [";
            const uint64_t* row = expert_freq_.data() + (size_t) il * hp.n_expert;
            for (uint32_t e = 0; e < hp.n_expert; ++e) {
                if (e > 0u) f << ',';
                f << row[e];
            }
            f << "]";
        }
        f << "\n  }\n}\n";
        f.close();
        if (!f) {
            err = "M5Engine::dump_expert_freq: write failed for " + tmp_path;
            return false;
        }
        std::error_code ec;
        std::filesystem::rename(
            std::filesystem::path(reinterpret_cast<const char8_t*>(tmp_path.c_str())),
            std::filesystem::path(reinterpret_cast<const char8_t*>(path.c_str())), ec);
        if (ec) {
            // Fallback direct write if rename across devices fails on Windows
            std::ofstream f2(path, std::ios::binary | std::ios::trunc);
            std::ifstream fi(tmp_path, std::ios::binary);
            if (!f2 || !fi) {
                err = "M5Engine::dump_expert_freq: cannot write " + path;
                return false;
            }
            f2 << fi.rdbuf();
            f2.close();
            std::filesystem::remove(std::filesystem::path(reinterpret_cast<const char8_t*>(tmp_path.c_str())), ec);
        }
        return true;
    }

    void set_cvec_request(bool on, float scale1, float scale2,
                          float scale3 = 1.0f, float scale4 = 1.0f,
                          float scale5 = 1.0f, float scale6 = 1.0f) noexcept {
        req_cvec_on_ = cvec_.loaded && on;
        req_cvec_scale1_ = scale1;
        req_cvec_scale2_ = scale2;
        req_cvec_scale3_ = scale3;
        req_cvec_scale4_ = scale4;
        req_cvec_scale5_ = scale5;
        req_cvec_scale6_ = scale6;
    }

    /// Hot-reload ControlVector GGUF without reloading model weights (invalidates CVec decode graphs & checkpoints).
    bool reload_cvec(const M5CvecLoadOptions& opts, std::string& err) {
        if (!initialized_ || !q_) {
            err = "M5Engine::reload_cvec: engine not initialized";
            return false;
        }
        q_->wait();
#if ARCHI_M5_HAS_SYCL_GRAPH
        decode_graphs_[1].reset();
        decode_graphs_[3].reset();
        for (auto& row : verify_graphs_) {
            row[1].reset();
            row[3].reset();
        }
#endif
        cvec_.release(*q_);
        ++cvec_epoch_;
        clear_turn_checkpoints();
        req_cvec_on_ = false;
        req_cvec_scale1_ = 1.0f;
        req_cvec_scale2_ = 1.0f;
        req_cvec_scale3_ = 1.0f;
        req_cvec_scale4_ = 1.0f;
        req_cvec_scale5_ = 1.0f;
        req_cvec_scale6_ = 1.0f;
        cfg_.cvec_opts = opts;
        if (opts.files.empty()) {
            return true;
        }
        const auto& hp = model_.hparams();
        M5CvecHostData host{};
        if (!load_m5_cvec_gguf(opts, hp.n_layer, hp.n_embd, host, err)) {
            return false;
        }
        if (host.loaded) {
            if (!cvec_.upload(*q_, host, err)) {
                return false;
            }
            req_cvec_on_ = true;
            req_cvec_scale1_ = 1.0f;
            req_cvec_scale2_ = 1.0f;
            req_cvec_scale3_ = 1.0f;
            req_cvec_scale4_ = 1.0f;
            req_cvec_scale5_ = 1.0f;
            req_cvec_scale6_ = 1.0f;
        }
        return true;
    }

    void set_turn_checkpoint(bool on) noexcept { cfg_.enable_turn_checkpoint = on; }
    bool turn_checkpoint_enabled() const noexcept { return cfg_.enable_turn_checkpoint; }

    void clear_turn_checkpoints() noexcept {
        for (auto& cp : turn_checkpoints_) {
            cp.valid = false;
            cp.pos = 0;
            cp.tokens.clear();
            cp.dsa_snaps.clear();
            cp.gdp_snaps.clear();
        }
    }

    uint64_t query_vram_free_bytes() const noexcept {
        if (!q_) return 0u;
        try {
            const auto dev = q_->get_device();
            if (dev.has(sycl::aspect::ext_intel_free_memory)) {
                return dev.get_info<sycl::ext::intel::info::device::free_memory>();
            }
        } catch (...) {
        }
        return 0u;
    }

    uint64_t query_vram_free_mib() const noexcept {
        return query_vram_free_bytes() / (1024ull * 1024ull);
    }

    bool eviction_guard_armed() const noexcept { return guard_ != nullptr; }
    bool is_integrated_gpu() const noexcept { return is_integrated_gpu_; }
    uint64_t vram_free_min_mib() const noexcept { return vram_free_min_mib_; }
    size_t xmx_w_bf16_bytes() const noexcept { return xmx_scratch_.max_w_elems * sizeof(uint16_t); }
    uint32_t debug_dyn_l1_hotness(uint32_t il, uint32_t eid) const noexcept {
        if (!initialized_) return 0u;
        const size_t key = (size_t) il * model_.hparams().n_expert + eid;
        return (key < dyn_l1_hotness_.size()) ? dyn_l1_hotness_[key] : 0u;
    }
    uint32_t debug_dyn_cold_streak(uint32_t il, uint32_t eid) const noexcept {
        if (!initialized_) return 0u;
        const size_t key = (size_t) il * model_.hparams().n_expert + eid;
        return (key < dyn_cold_streak_.size()) ? dyn_cold_streak_[key] : 0u;
    }

    void sample_vram_free_min() noexcept {
        const uint64_t cur = query_vram_free_mib();
        if (cur > 0u && (vram_free_min_mib_ == 0u || cur < vram_free_min_mib_)) {
            vram_free_min_mib_ = cur;
        }
    }

    void reset_state() {
        cur_pos_ = 0u;
        cur_tokens_.clear();
        if (!dyn_cold_streak_.empty()) {
            std::fill(dyn_cold_streak_.begin(), dyn_cold_streak_.end(), 0u);
        }
        if (!q_) return;
        if (d_gdp_all_state_ && gdp_all_state_elems_ > 0u) {
            q_->memset(d_gdp_all_state_, 0, gdp_all_state_elems_ * sizeof(float));
        } else {
            const auto& hp = model_.hparams();
            const size_t s_bytes = (size_t) hp.ssm_n_group * hp.ssm_d_state * hp.d_v() * sizeof(float);
            const size_t c_bytes = (size_t) (hp.ssm_conv_k - 1u) * hp.gdp_qkv_channels() * sizeof(float);
            for (size_t i = 0; i < gdp_state_ptrs_.size(); ++i) {
                q_->memset(gdp_state_ptrs_[i], 0, s_bytes);
                q_->memset(gdp_conv_ptrs_[i], 0, c_bytes);
            }
        }
        q_->wait();
    }

    /// Stage M5-S2 / Stage B4: Speculative verify batch forward for `W in [2..kVerifyMaxW]` tokens starting at `pos0`.
    /// Uses Multi-Width (`W in {2,3,4,5}`) Doorbell Verify SYCL Command Graph when available; falls back to Eager otherwise.
    /// Records 32-layer GDP+Conv snapshots after steps `0..W-2` into `d_verify_state_ring_` for 0.05 ms 0-ULP rollback,
    /// and outputs all `W` logits rows (`[W * vocab_size]`) into `out_logits_all`.
    bool forward_verify_tokens(const int32_t* tokens, uint32_t W, uint32_t pos0,
                               std::vector<float>& out_logits_all,
                               std::string& err,
                               uint64_t* out_l1_hits = nullptr,
                               uint64_t* out_cold_hits = nullptr,
                               bool* out_used_graph = nullptr) {
        if (out_used_graph) *out_used_graph = false;
        if (!initialized_ || W == 0u || W > kVerifyMaxW || d_verify_logits_ == nullptr) {
            err = "M5Engine::forward_verify_tokens: invalid W or verify buffers not allocated";
            return false;
        }
        if (pos0 + W > cfg_.max_ctx) {
            err = "M5Engine::forward_verify_tokens: sequence length exceeds max_ctx";
            return false;
        }
        ScopedRequestGuard req_guard(*this);
        M5CpuPool::ScopedSpinEpoch spin_guard(pool_);
        if (W >= 2u && W <= kM5VerifyGraphMaxW && !cfg_.profile_stages &&
            cfg_.use_graph && graph_ok_ && doorbell_ok_ && h_pin_verify_sync_slots_ != nullptr) {
            bool fatal_err = false;
            if (try_forward_verify_graph(tokens, W, pos0, /*greedy_only=*/false, nullptr, &out_logits_all,
                                         out_l1_hits, out_cold_hits, fatal_err, err)) {
                if (out_used_graph) *out_used_graph = true;
                cur_pos_ = pos0 + W;
                return true;
            }
            if (fatal_err) return false;
        }
        if (!forward_chunk(tokens, W, pos0, /*compute_logits=*/true, &out_logits_all, nullptr,
                           out_l1_hits, out_cold_hits, err, /*verify_multi_logits=*/true)) {
            return false;
        }
        cur_pos_ = pos0 + W;
        return true;
    }

    /// Stage B4: Zero-Logit-D2H Greedy Verify forward for `W in [2..kVerifyMaxW]` tokens.
    /// Executes Multi-Width Doorbell Verify Command Graph + GPU `BatchArgmaxKernel(W, V)` and transfers ONLY
    /// `W * 4 B <= 20 B` of exact argmax token IDs over PCIe (eliminates 5.24 MB/round full logits D2H!).
    bool forward_verify_tokens_greedy(const int32_t* tokens, uint32_t W, uint32_t pos0,
                                      std::vector<int32_t>& out_greedy_ids,
                                      std::string& err,
                                      uint64_t* out_l1_hits = nullptr,
                                      uint64_t* out_cold_hits = nullptr,
                                      bool* out_used_graph = nullptr) {
        if (out_used_graph) *out_used_graph = false;
        if (!initialized_ || W == 0u || W > kVerifyMaxW || d_verify_logits_ == nullptr) {
            err = "M5Engine::forward_verify_tokens_greedy: invalid W or verify buffers not allocated";
            return false;
        }
        if (pos0 + W > cfg_.max_ctx) {
            err = "M5Engine::forward_verify_tokens_greedy: sequence length exceeds max_ctx";
            return false;
        }
        ScopedRequestGuard req_guard(*this);
        M5CpuPool::ScopedSpinEpoch spin_guard(pool_);
        if (W >= 2u && W <= kM5VerifyGraphMaxW && !cfg_.profile_stages &&
            cfg_.use_graph && graph_ok_ && doorbell_ok_ &&
            h_pin_verify_sync_slots_ != nullptr && h_pin_verify_argmax_ != nullptr) {
            bool fatal_err = false;
            if (try_forward_verify_graph(tokens, W, pos0, /*greedy_only=*/true, &out_greedy_ids, nullptr,
                                         out_l1_hits, out_cold_hits, fatal_err, err)) {
                if (out_used_graph) *out_used_graph = true;
                cur_pos_ = pos0 + W;
                return true;
            }
            if (fatal_err) return false;
        }
        // Eager fallback: compute logits then GPU BatchArgmax (still avoids 5.24 MB D2H when buffers exist)
        std::vector<float> tmp_logits;
        if (h_pin_verify_argmax_ != nullptr && d_verify_argmax_part_ != nullptr) {
            if (!forward_chunk(tokens, W, pos0, /*compute_logits=*/true, nullptr, nullptr,
                               out_l1_hits, out_cold_hits, err, /*verify_multi_logits=*/true)) {
                return false;
            }
            enqueue_verify_batch_argmax(W);
            q_->wait();
            out_greedy_ids.assign(h_pin_verify_argmax_, h_pin_verify_argmax_ + W);
        } else {
            if (!forward_chunk(tokens, W, pos0, /*compute_logits=*/true, &tmp_logits, nullptr,
                               out_l1_hits, out_cold_hits, err, /*verify_multi_logits=*/true)) {
                return false;
            }
            const uint32_t V = model_.hparams().vocab_size;
            out_greedy_ids.resize(W);
            for (uint32_t s = 0u; s < W; ++s) {
                const float* ls = tmp_logits.data() + (size_t) s * V;
                float best_v = -3.402823466e+38f;
                int32_t best_i = 0;
                for (uint32_t i = 0u; i < V; ++i) {
                    if (std::isfinite(ls[i]) && ls[i] > best_v) {
                        best_v = ls[i];
                        best_i = (int32_t) i;
                    }
                }
                out_greedy_ids[s] = best_i;
            }
        }
        cur_pos_ = pos0 + W;
        return true;
    }

    /// Stage M5-S2: Pre-record SYCL Command Graphs for T=1 and W in [2..5] (dense, and optionally sparse)
    /// and optionally run one dummy execution per width to finish Level Zero Xe2 ISA JIT before steady-state decode.
    uint32_t prewarm_graphs(bool include_sparse = false, bool warmup_exec = true) {
#if ARCHI_M5_HAS_SYCL_GRAPH
        if (!initialized_ || !cfg_.use_graph || !graph_ok_ || !doorbell_ok_) return 0u;
        ScopedRequestGuard req_guard(*this);
        uint32_t n_rec = 0u;
        const bool can_sparse = include_sparse && (cfg_.max_ctx > model_.hparams().indexer_top_k);
        const bool can_cvec = cvec_.loaded;
        for (int sp = 0; sp <= (can_sparse ? 1 : 0); ++sp) {
            for (int cv = 0; cv <= (can_cvec ? 1 : 0); ++cv) {
                const uint32_t g_idx = (sp ? 2u : 0u) | (cv ? 1u : 0u);
                if (!decode_graphs_[g_idx].has_value()) {
                    if (record_decode_graph(g_idx, sp != 0, cv != 0)) ++n_rec;
                }
                if (h_pin_verify_sync_slots_ != nullptr && d_verify_logits_ != nullptr) {
                    for (uint32_t W = 2u; W <= kM5VerifyGraphMaxW; ++W) {
                        const uint32_t w_idx = W - 2u;
                        if (!verify_graphs_[w_idx][g_idx].has_value()) {
                            if (record_verify_graph(W, g_idx, sp != 0, cv != 0)) ++n_rec;
                        }
                    }
                }
            }
        }
        if (warmup_exec && h_pin_verify_sync_slots_ != nullptr && d_verify_logits_ != nullptr) {
            const bool saved_cv = req_cvec_on_;
            const float s1 = req_cvec_scale1_, s2 = req_cvec_scale2_, s3 = req_cvec_scale3_;
            const float s4 = req_cvec_scale4_, s5 = req_cvec_scale5_, s6 = req_cvec_scale6_;
            const int32_t dummy_toks[kM5VerifyGraphMaxW] = {1, 2, 3, 4, 5};
            std::vector<int32_t> dummy_ids;
            std::string dummy_err;
            for (int cv = 0; cv <= (can_cvec ? 1 : 0); ++cv) {
                set_cvec_request(cv != 0, 1.0f, 1.0f);
                for (uint32_t W = 2u; W <= kM5VerifyGraphMaxW; ++W) {
                    reset_state();
                    (void) forward_verify_tokens_greedy(dummy_toks, W, 0u, dummy_ids, dummy_err);
                }
            }
            set_cvec_request(saved_cv, s1, s2, s3, s4, s5, s6);
            reset_state();
        }
        return n_rec;
#else
        (void) include_sparse; (void) warmup_exec;
        return 0u;
#endif
    }

    /// Stage M5-S2: Roll back all 32 GDP+Conv layers to snapshot `step_idx` (`0 <= step_idx <= kVerifyMaxW - 2`)
    /// from the immediately preceding `forward_verify_tokens` call via a single 30.19 MiB D2D memcpy (0.05 ms, 0-ULP).
    bool rollback_verify_state(uint32_t step_idx, bool async = false) noexcept {
        if (!q_ || !d_gdp_all_state_ || !d_verify_state_ring_ || gdp_all_state_elems_ == 0u) return false;
        if (step_idx >= kVerifyMaxW - 1u) return false;
        const float* src = d_verify_state_ring_ + (size_t) step_idx * gdp_all_state_elems_;
        auto ev = q_->memcpy(d_gdp_all_state_, src, gdp_all_state_elems_ * sizeof(float));
        if (!async) ev.wait();
        return true;
    }

    /// Forward `tokens[0..T-1]` starting at sequence position `pos0`, returning logits of the last token.
    /// When `tap_sink != nullptr` and `tap_sink->armed`, captures all `n_layer` 3-stream `l_out` states at `pos = T - 1`.
    bool forward_tokens(const int32_t* tokens, uint32_t T, uint32_t pos0,
                        std::vector<float>& out_logits_last,
                        std::string& err,
                        M5TapSink* tap_sink = nullptr,
                        uint64_t* out_l1_hits = nullptr,
                        uint64_t* out_cold_hits = nullptr) {
        if (!initialized_ || T == 0u) {
            err = "M5Engine::forward_tokens: engine not initialized or empty input";
            return false;
        }
        if (pos0 + T > cfg_.max_ctx) {
            err = "M5Engine::forward_tokens: sequence length exceeds max_ctx";
            return false;
        }
        ScopedRequestGuard req_guard(*this);
        uint32_t offset = 0u;
        while (offset < T) {
            const uint32_t chunk = (std::min)(active_chunk_t_, T - offset);
            const bool is_last_chunk = (offset + chunk == T);
            if (!forward_chunk(tokens + offset, chunk, pos0 + offset, is_last_chunk,
                               is_last_chunk ? &out_logits_last : nullptr,
                               is_last_chunk ? tap_sink : nullptr,
                               out_l1_hits, out_cold_hits, err)) {
                return false;
            }
            offset += chunk;
        }
        cur_pos_ = pos0 + T;
        return true;
    }

    /// ACVI -> ACVT offline residual tap across all samples.
    /// By default (`tap_with_cvec == false`), ControlVector is disabled to capture raw residuals.
    /// When `tap_with_cvec == true` and a ControlVector is loaded, keeps CVec projection active at
    /// `tap_cvec_scale` during rollout & residual capture (On-Policy Steered Tap, v4).
    /// 3-stream residuals are collapsed with L1-normalized `model_.hc_head_read()` weights (fallback [1/3,1/3,1/3]).
    bool run_cvec_tap(const std::string& acvi_path, const std::string& acvt_path, std::string& err,
                      uint32_t rollout_k = 0u, uint32_t rollout_skip = 0u, uint32_t post_think_tokens = 0u,
                      bool tap_with_cvec = false, float tap_cvec_scale = 1.0f) {
        ScopedRequestGuard req_guard(*this);
        AcviFile in{};
        if (!archi_own::m5_cvec::read_acvi(acvi_path, in, err)) return false;

        const auto& hp = model_.hparams();
        const uint32_t eff_rollout = (rollout_k > 0u)
            ? (std::min)(rollout_k, archi_own::m5_cvec::kMaxProbeTokens)
            : 0u;
        const uint32_t eff_post = (eff_rollout > 0u)
            ? (std::min)(post_think_tokens, 32u)
            : 0u;
        const uint32_t max_steps = (eff_rollout > 0u)
            ? (std::min)(archi_own::m5_cvec::kMaxProbeTokens, eff_rollout + eff_post)
            : 0u;
        const uint32_t out_n_probe = (eff_rollout > 0u)
            ? (std::min)(archi_own::m5_cvec::kMaxProbeTokens, (std::max)(in.max_probe_tokens, max_steps))
            : (std::min)(archi_own::m5_cvec::kMaxProbeTokens, in.max_probe_tokens);
        const bool windowed = (eff_rollout > 0u) && (rollout_skip > 0u || eff_post > 0u);
        const bool steered_tap = tap_with_cvec && cvec_.loaded;
        const uint32_t acvt_flags = kFlagStreamAveraged |
                                    ((eff_rollout > 0u) ? kFlagRolloutTap : 0u) |
                                    (windowed ? kFlagRolloutWindowed : 0u) |
                                    (has_hc_head_read_ ? kFlagHeadReadoutWeighted : 0u) |
                                    (steered_tap ? kFlagSteeredTap : 0u);

        AcvtWriter writer;
        if (!writer.open(acvt_path, (uint32_t) in.samples.size(), hp.n_layer, hp.n_embd,
                         out_n_probe, acvt_flags, err)) {
            return false;
        }

        const bool prev_cvec_on = req_cvec_on_;
        const float prev_s1 = req_cvec_scale1_, prev_s2 = req_cvec_scale2_;
        const float prev_s3 = req_cvec_scale3_, prev_s4 = req_cvec_scale4_;
        const float prev_s5 = req_cvec_scale5_, prev_s6 = req_cvec_scale6_;
        if (steered_tap) {
            const float sc = std::isfinite(tap_cvec_scale) ? tap_cvec_scale : 1.0f;
            req_cvec_on_ = true;
            req_cvec_scale1_ = sc;
            req_cvec_scale2_ = sc;
            req_cvec_scale3_ = sc;
            req_cvec_scale4_ = sc;
            req_cvec_scale5_ = sc;
            req_cvec_scale6_ = sc;
        } else {
            req_cvec_on_ = false;  // Default: never steer while capturing raw calibration residuals.
        }
        const float* head_read_w = has_hc_head_read_ ? h_hc_head_read_.data() : nullptr;

        const size_t n_ld = (size_t) hp.n_layer * hp.n_embd;
        M5TapSink sink{};
        sink.init(hp.n_layer, hp.n_stream, hp.n_embd);
        std::vector<float> logits;
        std::vector<float> avg_prompt(n_ld);
        std::vector<float> avg_step(n_ld);
        std::vector<float> avg_res(n_ld);
        std::vector<double> acc_win;
        std::vector<double> acc_all;
        if (eff_rollout > 0u) {
            acc_win.resize(n_ld, 0.0);
            acc_all.resize(n_ld, 0.0);
        }
        std::vector<int32_t> probes(out_n_probe, 0);

        bool ok = true;
        for (size_t si = 0; si < in.samples.size(); ++si) {
            const auto& smp = in.samples[si];
            reset_state();
            clear_turn_checkpoints();
            sink.arm_for_pos((int32_t) smp.tokens.size() - 1);
            if (!forward_tokens(smp.tokens.data(), (uint32_t) smp.tokens.size(), 0u, logits, err, &sink)) {
                ok = false;
                break;
            }
            sink.disarm();
            if (!sink.all_captured()) {
                err = "M5Engine::run_cvec_tap: incomplete layer capture on sample " + std::to_string(si);
                ok = false;
                break;
            }
            readout_3streams_to_f32(sink.raw_stage.data(), hp.n_layer, hp.n_embd, head_read_w, avg_prompt.data());

            M5SamplingParams gp{};
            gp.temperature = 0.0f;
            M5TokenSampler gs;
            gs.reset(gp, hp.vocab_size);
            uint32_t pos = (uint32_t) smp.tokens.size();

            if (eff_rollout == 0u) {
                std::fill(probes.begin(), probes.end(), 0);
                for (uint32_t p = 0; p < out_n_probe; ++p) {
                    const int32_t tok = gs.sample(logits.data());
                    probes[p] = tok;
                    if (p + 1u < out_n_probe && pos < cfg_.max_ctx) {
                        if (!forward_tokens(&tok, 1u, pos, logits, err)) {
                            ok = false;
                            break;
                        }
                        ++pos;
                    }
                }
                if (!ok) break;
                avg_res = avg_prompt;
            } else {
                std::fill(probes.begin(), probes.end(), -1);
                std::fill(acc_win.begin(), acc_win.end(), 0.0);
                std::fill(acc_all.begin(), acc_all.end(), 0.0);
                double w_win_sum = 0.0;
                uint32_t n_all = 0u;
                bool saw_think_end = false;
                uint32_t post_taken = 0u;

                for (uint32_t step = 0; step < out_n_probe; ++step) {
                    const int32_t tok = gs.sample(logits.data());
                    probes[step] = tok;
                    if (tok == hp.eos_token_id) break;
                    const bool is_think_end = (hp.think_end_token_id >= 0 && tok == hp.think_end_token_id);
                    if (is_think_end && eff_post == 0u) break;
                    if (is_think_end) saw_think_end = true;
                    if (pos >= cfg_.max_ctx) break;

                    const bool within_budget = saw_think_end
                        ? (post_taken < eff_post)
                        : (step < eff_rollout);
                    if (!within_budget) break;

                    sink.arm_for_pos((int32_t) pos);
                    if (!forward_tokens(&tok, 1u, pos, logits, err, &sink)) {
                        ok = false;
                        break;
                    }
                    sink.disarm();
                    if (!sink.all_captured()) {
                        err = "M5Engine::run_cvec_tap: incomplete rollout capture on sample " + std::to_string(si);
                        ok = false;
                        break;
                    }
                    readout_3streams_to_f32(sink.raw_stage.data(), hp.n_layer, hp.n_embd, head_read_w, avg_step.data());
                    for (size_t k = 0; k < n_ld; ++k) acc_all[k] += (double) avg_step[k];
                    ++n_all;

                    // Weighting: skip initial prompt-echo tokens before rollout_skip unless already post-[/THINK];
                    // upweight [/THINK] transition and answer-onset tokens (2.0x).
                    const double step_w = saw_think_end ? 2.0 : ((step >= rollout_skip) ? 1.0 : 0.0);
                    if (step_w > 0.0) {
                        for (size_t k = 0; k < n_ld; ++k) acc_win[k] += step_w * (double) avg_step[k];
                        w_win_sum += step_w;
                    }
                    if (saw_think_end && !is_think_end) {
                        ++post_taken;
                        if (post_taken >= eff_post) break;
                    }
                    ++pos;
                }
                if (!ok) break;
                if (w_win_sum > 0.0) {
                    const double r_frac = windowed ? 0.85 : 0.80;
                    const double w_roll = r_frac / w_win_sum;
                    const double w_prompt = 1.0 - r_frac;
                    for (size_t k = 0; k < n_ld; ++k) {
                        avg_res[k] = (float) (acc_win[k] * w_roll + (double) avg_prompt[k] * w_prompt);
                    }
                } else if (n_all > 0u) {
                    const double w_roll = 0.80 / (double) n_all;
                    const double w_prompt = 0.20;
                    for (size_t k = 0; k < n_ld; ++k) {
                        avg_res[k] = (float) (acc_all[k] * w_roll + (double) avg_prompt[k] * w_prompt);
                    }
                } else {
                    avg_res = avg_prompt;
                }
                if (((si + 1u) % 4u) == 0u || (si + 1u) == in.samples.size()) {
                    std::printf("[calib %zu/%zu] rollout=%u/%u%s\n",
                                si + 1u, in.samples.size(), n_all, eff_rollout,
                                saw_think_end ? " (+post_think)" : "");
                    std::fflush(stdout);
                }
            }
            if (!writer.write_sample(probes.data(), probes.size(), avg_res.data(), avg_res.size(), err)) {
                ok = false;
                break;
            }
        }

        req_cvec_on_ = prev_cvec_on;
        req_cvec_scale1_ = prev_s1;
        req_cvec_scale2_ = prev_s2;
        req_cvec_scale3_ = prev_s3;
        req_cvec_scale4_ = prev_s4;
        req_cvec_scale5_ = prev_s5;
        req_cvec_scale6_ = prev_s6;
        if (!ok) return false;
        return writer.close(err);
    }

    /// Full serve generation loop with TurnCheckpoint restore/save, progress & token callbacks,
    /// Thinking Budget Cap (forced [/THINK] transition), and STOP support.
    bool run_serve_generation(
        const std::vector<int32_t>& prompt_tokens,
        uint32_t max_new_tokens,
        const M5SamplingParams& sampling,
        const std::vector<int32_t>& eos_ids,
        std::atomic<bool>& stop_flag,
        const std::function<void(int64_t, int64_t, double)>& on_pp,
        const std::function<void(int32_t)>& on_tok,
        M5GenStats& stats,
        std::string& err,
        int32_t max_think_tokens_override = -1,
        int32_t think_start_id_override = -1,
        int32_t think_end_id_override = -1) {
        stats = M5GenStats{};
        if (prompt_tokens.empty()) {
            err = "M5Engine: empty prompt";
            return false;
        }
        const uint32_t T = (uint32_t) prompt_tokens.size();
        if (T >= cfg_.max_ctx) {
            err = "M5Engine: prompt length exceeds max_ctx";
            return false;
        }
        ScopedRequestGuard req_guard(*this);
        stats.prompt_tokens = T;

        // 1. TurnCheckpoint lookup with strict (cvec_on, cvec_mode, cvec_apply_target, cvec_epoch, scale1, scale2) match
        uint32_t pos0 = 0u;
        if (cfg_.enable_turn_checkpoint) {
            const int cp_slot = select_best_m5_checkpoint_slot(
                turn_checkpoints_.data(), turn_checkpoints_.size(), prompt_tokens,
                req_cvec_on_, cvec_.mode, req_cvec_scale1_, req_cvec_scale2_,
                cvec_.apply_target, cvec_epoch_, req_cvec_scale3_, req_cvec_scale4_,
                req_cvec_scale5_, req_cvec_scale6_);
            if (cp_slot >= 0 && restore_turn_checkpoint(cp_slot)) {
                pos0 = (uint32_t) turn_checkpoints_[(size_t) cp_slot].pos;
                stats.reused_tokens = pos0;
                stats.checkpoint_hit = true;
            } else {
                reset_state();
            }
        } else {
            reset_state();
        }

        // 2. Delta Prefill
        const uint64_t staged_before = prefill_cold_staged_experts_;
        const auto t_pp0 = std::chrono::steady_clock::now();
        std::vector<float> logits;
        const uint32_t delta = T - pos0;
        uint32_t done = 0u;
        const bool sync_mtp_prefill = mtp_.initialized() && d_last_h_ != nullptr && d_cur_ != nullptr &&
                                      (effective_spec_mode_ == M5SpecMode::Mtp ||
                                       effective_spec_mode_ == M5SpecMode::DmtpLook ||
                                       effective_spec_mode_ == M5SpecMode::Auto);
        const uint32_t D_pp = model_.hparams().n_embd;
        std::vector<float> mtp_pf_embd;
        bool mtp_pf_synced_last_h = false;
        while (done < delta) {
            if (stop_flag.load(std::memory_order_acquire)) break;
            const uint32_t take = (std::min)(active_chunk_t_, delta - done);
            const bool is_last = (done + take == delta);
            if (!forward_chunk(prompt_tokens.data() + pos0 + done, take, pos0 + done, is_last,
                               is_last ? &logits : nullptr, nullptr,
                               &stats.l1_hits, &stats.cpu_cold_hits, err)) {
                return false;
            }
            if (sync_mtp_prefill && take > 0u) {
                const uint32_t c_pos0 = pos0 + done;
                launch_m5_hc_read_rmsnorm(*q_, d_streams_, d_hc_head_read_, d_output_norm_, d_cur_, take, D_pp,
                                          model_.hparams().rms_eps);
                if (c_pos0 > 0u && mtp_pf_synced_last_h) {
                    mtp_pf_embd.resize(D_pp);
                    lookup_token_embd_into(&prompt_tokens[c_pos0], 1u, mtp_pf_embd.data());
                    mtp_.enqueue_kv_only_sync(mtp_pf_embd.data(), d_last_h_, c_pos0 - 1u, 1u);
                }
                if (take >= 2u) {
                    mtp_pf_embd.resize((size_t) (take - 1u) * D_pp);
                    lookup_token_embd_into(prompt_tokens.data() + c_pos0 + 1u, take - 1u, mtp_pf_embd.data());
                    mtp_.enqueue_kv_only_sync(mtp_pf_embd.data(), d_cur_, c_pos0, take - 1u);
                }
                q_->memcpy(d_last_h_, d_cur_ + (size_t) (take - 1u) * D_pp, (size_t) D_pp * sizeof(float));
                mtp_pf_synced_last_h = true;
            }
            done += take;
            const double el = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pp0).count();
            if (on_pp) on_pp((int64_t) (pos0 + done), (int64_t) T, el);
        }
        stats.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pp0).count();
        cur_pos_ = pos0 + done;
        cur_tokens_.assign(prompt_tokens.begin(), prompt_tokens.begin() + (ptrdiff_t) cur_pos_);

        if (stop_flag.load(std::memory_order_acquire) || max_new_tokens == 0u || logits.empty()) {
            return true;
        }

        // Save pre-decode checkpoint for rapid multi-turn branching
        if (cfg_.enable_turn_checkpoint && T >= 2u) {
            (void) save_turn_checkpoint();
        }

        // 3. Autoregressive Decode loop
        M5TokenSampler sampler;
        sampler.reset(sampling, model_.hparams().vocab_size);
        for (int32_t tid : prompt_tokens) sampler.observe(tid);

        auto is_eos = [&](int32_t tid) {
            for (int32_t e : eos_ids) if (tid == e) return true;
            return false;
        };

        // Thinking Budget Cap setup: if in [THINK] and reaching max_think_tokens without [/THINK],
        // force [/THINK] on the next step so visible answer generation always proceeds.
        const auto& hp_gen = model_.hparams();
        const int32_t eff_think_start = (think_start_id_override >= 0) ? think_start_id_override : hp_gen.think_start_token_id;
        const int32_t eff_think_end = (think_end_id_override >= 0) ? think_end_id_override : hp_gen.think_end_token_id;
        uint32_t eff_max_think = 0u;
        if (max_think_tokens_override > 0) {
            eff_max_think = (uint32_t) max_think_tokens_override;
        } else if (max_think_tokens_override < 0 && cfg_.max_think_frac > 0.0f && max_new_tokens >= 256u) {
            eff_max_think = (std::max)(1u, (uint32_t) ((double) max_new_tokens * (double) cfg_.max_think_frac));
        }
        bool in_think = false;
        if (eff_think_start >= 0 && !prompt_tokens.empty() && prompt_tokens.back() == eff_think_start) {
            in_think = true;
        }
        uint32_t think_toks = 0u;

        const auto t_dec0 = std::chrono::steady_clock::now();
        const uint64_t swaps_before = dyn_l1_total_swaps_;
        const bool spec_enabled = (effective_spec_mode_ != M5SpecMode::Off) &&
                                  (d_verify_state_ring_ != nullptr) &&
                                  (d_verify_logits_ != nullptr) &&
                                  !cfg_.profile_stages &&
                                  (max_new_tokens >= 2u);

        if (!spec_enabled) {
            for (uint32_t step = 0; step < max_new_tokens; ++step) {
                if (stop_flag.load(std::memory_order_acquire)) break;
                int32_t next_tok = 0;
                if (eff_max_think > 0u && eff_think_end >= 0 && in_think && think_toks >= eff_max_think) {
                    next_tok = eff_think_end;
                    in_think = false;
                    stats.think_budget_triggered = true;
                } else {
                    next_tok = sampler.sample(logits.data());
                    if (eff_think_start >= 0 && next_tok == eff_think_start) {
                        in_think = true;
                        think_toks = 0u;
                    } else if (eff_think_end >= 0 && next_tok == eff_think_end) {
                        in_think = false;
                    } else if (in_think) {
                        ++think_toks;
                    }
                }
                sampler.observe(next_tok);
                ++stats.generated_tokens;
                if (on_tok) on_tok(next_tok);
                if (is_eos(next_tok)) break;
                if (cur_pos_ >= cfg_.max_ctx) break;
                if (step + 1u >= max_new_tokens) break;
                if (!forward_chunk(&next_tok, 1u, cur_pos_, true, &logits, nullptr,
                                   &stats.l1_hits, &stats.cpu_cold_hits, err)) {
                    return false;
                }
                ++cur_pos_;
                cur_tokens_.push_back(next_tok);
            }
        } else {
            // Stage M5-S2/S3: Lossless Speculative Decoding loop (LOOK 5/4/3-gram + blk.40 Fast Partial-MTP + Adaptive Gear)
            const uint32_t D = hp_gen.n_embd;
            const uint32_t V = hp_gen.vocab_size;
            const bool allow_look_mode = (effective_spec_mode_ == M5SpecMode::Look ||
                                          effective_spec_mode_ == M5SpecMode::DmtpLook ||
                                          effective_spec_mode_ == M5SpecMode::Auto);
            const bool allow_mtp_mode = mtp_.initialized() &&
                                         (effective_spec_mode_ == M5SpecMode::Mtp ||
                                          effective_spec_mode_ == M5SpecMode::DmtpLook ||
                                          effective_spec_mode_ == M5SpecMode::Auto);

            look_drafter_.reset();
            look_drafter_.observe_span(prompt_tokens.data(), cur_tokens_.size());
            spec_ctl_.reset(cfg_.spec_max_k, cfg_.mtp_tau_stop, cfg_.mtp_draft_k, cfg_.gear_policy);

            const bool is_pure_greedy = (sampling.temperature <= 0.0f) &&
                                        (sampling.penalty_last_n <= 0 ||
                                         (sampling.penalty_repeat == 1.0f &&
                                          sampling.penalty_freq == 0.0f &&
                                          sampling.penalty_present == 0.0f));

            // Preserve last hidden state h_{T-1} (already in d_last_h_ if synced during Prefill, else in d_cur_[0..D-1])
            if (d_last_h_ && d_cur_ && !mtp_pf_synced_last_h) {
                q_->memcpy(d_last_h_, d_cur_, (size_t) D * sizeof(float));
            }

            auto commit_one_token = [&](int32_t tok, bool forced_think) -> bool {
                if (forced_think) {
                    in_think = false;
                    stats.think_budget_triggered = true;
                } else {
                    if (eff_think_start >= 0 && tok == eff_think_start) {
                        in_think = true;
                        think_toks = 0u;
                    } else if (eff_think_end >= 0 && tok == eff_think_end) {
                        in_think = false;
                    } else if (in_think) {
                        ++think_toks;
                    }
                }
                sampler.observe(tok);
                look_drafter_.observe(tok);
                ++stats.generated_tokens;
                if (on_tok) on_tok(tok);
                return is_eos(tok) || (stats.generated_tokens >= max_new_tokens);
            };

            // Sample first token t_0 from prefill logits
            int32_t pending_tok = 0;
            bool forced0 = false;
            if (eff_max_think > 0u && eff_think_end >= 0 && in_think && think_toks >= eff_max_think) {
                pending_tok = eff_think_end;
                forced0 = true;
            } else {
                pending_tok = sampler.sample(logits.data());
            }
            bool finished = commit_one_token(pending_tok, forced0);

            std::vector<int32_t> draft_toks;
            std::vector<int32_t> verify_in;
            std::vector<int32_t> verify_greedy_ids;
            std::vector<float> verify_logits;
            std::vector<float> mtp_embd_tmp(D);
            std::vector<float> mtp_sync_embd;
            draft_toks.reserve(kVerifyMaxW);
            verify_in.reserve(kVerifyMaxW);
            verify_greedy_ids.reserve(kVerifyMaxW);
            mtp_sync_embd.reserve((size_t) kVerifyMaxW * D);

            M5MtpEngine::ColdParallelFn mtp_cold_dispatch = [this](uint32_t n_cold, const std::function<void(int, int)>& fn) {
                const int active_w = (std::min)(pool_.decode_ccd_threads(), (int) n_cold);
                pool_.run_sync_n(active_w, fn);
            };

            M5CpuPool::ScopedSpinEpoch decode_spin_guard(pool_);
            while (!finished && !stop_flag.load(std::memory_order_acquire) && cur_pos_ < cfg_.max_ctx) {
                const uint32_t rem_gen = max_new_tokens - stats.generated_tokens;
                const uint32_t rem_ctx = cfg_.max_ctx - cur_pos_;
                const uint32_t k_max_here = (std::min)({
                    spec_ctl_.max_k(),
                    kVerifyMaxW - 1u,
                    (rem_gen > 1u) ? (rem_gen - 1u) : 0u,
                    (rem_ctx > 1u) ? (rem_ctx - 1u) : 0u
                });

                // Avoid drafting across imminent Thinking Budget Cap forced transition
                const bool near_think_cap = (eff_max_think > 0u && eff_think_end >= 0 && in_think &&
                                             (think_toks + k_max_here >= eff_max_think));

                draft_toks.clear();
                bool used_look = false;
                uint32_t look_ord = 0u;
                bool mtp_step0_synced_kv = false;

                if (k_max_here >= 1u && !near_think_cap) {
                    if (allow_look_mode) {
                        const bool look_ok = spec_ctl_.allow_look();
                        if (look_ok) {
                            look_ord = look_drafter_.propose(k_max_here, draft_toks,
                                                             spec_ctl_.look_ord4_cap(), spec_ctl_.look_ord3_cap());
                            if (look_ord > 0u && !draft_toks.empty()) {
                                used_look = true;
                            }
                        } else if (cfg_.gear_policy == M5GearPolicy::Dynamic) {
                            // 5-gram exact match overrides cooldown immediately
                            look_ord = look_drafter_.propose(k_max_here, draft_toks, 0u, 0u);
                            if (look_ord == 5u && !draft_toks.empty()) {
                                used_look = true;
                            } else {
                                draft_toks.clear();
                                look_ord = 0u;
                            }
                        }
                    }
                    // Priority 2: Full-262K / Full-512 Hybrid blk.40 MTP-3 drafter with 4-Gear survival-prob hysteresis
                    if (draft_toks.empty() && allow_mtp_mode && spec_ctl_.allow_mtp() && cur_pos_ >= 1u && d_last_h_) {
                        const uint32_t mtp_k = (std::min)(k_max_here, spec_ctl_.mtp_target_k());
                        const float* h_in = d_last_h_;
                        int32_t tok_in = pending_tok;
                        const uint32_t mtp_pos0 = cur_pos_ - 1u;
                        float q_cum = 1.0f;
                        for (uint32_t j = 0u; j < mtp_k; ++j) {
                            lookup_token_embd_into(&tok_in, 1u, mtp_embd_tmp.data());
                            int32_t dtok = 0;
                            float qmax = 0.0f;
                            if (!mtp_.step_t1(mtp_embd_tmp.data(), h_in, mtp_pos0 + j, true, dtok, qmax, mtp_cold_dispatch)) {
                                break;
                            }
                            if (j == 0u) mtp_step0_synced_kv = true;
                            beat_progress();
                            q_cum *= qmax;
                            if (!spec_ctl_.should_keep_mtp_step(j, qmax, q_cum)) {
                                break;
                            }
                            draft_toks.push_back(dtok);
                            if (!spec_ctl_.should_continue_mtp_after(j, qmax, q_cum)) break;
                            h_in = mtp_.d_z_ptr();
                            tok_in = dtok;
                        }
                    }
                }

                if (draft_toks.empty()) {
                    // Fast Stage S1 T=1 Doorbell Graph fallback (0% worst-case degradation!)
                    const uint64_t l1_b0 = stats.l1_hits;
                    const uint64_t cold_b0 = stats.cpu_cold_hits;
                    if (!forward_chunk(&pending_tok, 1u, cur_pos_, true, &logits, nullptr,
                                       &stats.l1_hits, &stats.cpu_cold_hits, err)) {
                        return false;
                    }
                    const uint64_t dl1 = stats.l1_hits - l1_b0;
                    const uint64_t dcold = stats.cpu_cold_hits - cold_b0;
                    const float cr = (dl1 + dcold > 0u) ? ((float) dcold / (float) (dl1 + dcold)) : 0.0f;
                    spec_ctl_.record_t1_fallback(cr);
                    const uint32_t prev_pos = cur_pos_;
                    cur_tokens_.push_back(pending_tok);
                    ++cur_pos_;
                    // Stage B3/B5: Keep blk.40 KV and d_last_h_ continuously synced asynchronously during T=1 steps
                    // Guard against duplicate KV sync at (prev_pos - 1) if step-0 MTP already ran and aborted to T=1.
                    if (allow_mtp_mode && d_last_h_ && d_cur_) {
                        if (prev_pos >= 1u && !mtp_step0_synced_kv) {
                            lookup_token_embd_into(&pending_tok, 1u, mtp_embd_tmp.data());
                            mtp_.enqueue_kv_only_sync(mtp_embd_tmp.data(), d_last_h_, prev_pos - 1u, 1u);
                        }
                        q_->memcpy(d_last_h_, d_cur_, (size_t) D * sizeof(float));
                    }
                    if (stop_flag.load(std::memory_order_acquire)) break;
                    bool forced = false;
                    if (eff_max_think > 0u && eff_think_end >= 0 && in_think && think_toks >= eff_max_think) {
                        pending_tok = eff_think_end;
                        forced = true;
                    } else {
                        pending_tok = sampler.sample(logits.data());
                    }
                    finished = commit_one_token(pending_tok, forced);
                    continue;
                }

                // Speculative Verify batch W = K + 1: [pending_tok, d_0, d_1, ..., d_{K-1}]
                const uint32_t K = (uint32_t) draft_toks.size();
                const uint32_t W = K + 1u;
                verify_in.resize(W);
                verify_in[0] = pending_tok;
                for (uint32_t j = 0u; j < K; ++j) verify_in[j + 1u] = draft_toks[j];

                const uint32_t verify_pos0 = cur_pos_;
                bool used_verify_graph = false;
                const uint64_t l1_vf0 = stats.l1_hits;
                const uint64_t cold_vf0 = stats.cpu_cold_hits;
                const auto t_vf0 = std::chrono::steady_clock::now();
                if (is_pure_greedy) {
                    if (!forward_verify_tokens_greedy(verify_in.data(), W, verify_pos0, verify_greedy_ids, err,
                                                      &stats.l1_hits, &stats.cpu_cold_hits, &used_verify_graph)) {
                        return false;
                    }
                } else {
                    if (!forward_verify_tokens(verify_in.data(), W, verify_pos0, verify_logits, err,
                                               &stats.l1_hits, &stats.cpu_cold_hits, &used_verify_graph)) {
                        return false;
                    }
                }
                const double vf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_vf0).count();
                if (used_verify_graph) {
                    ++stats.verify_graph_rounds;
                    stats.verify_graph_ms += vf_ms;
                }

                // Lossless sequential verification across draft positions 0..K-1
                uint32_t n_acc = 0u;
                int32_t next_pending = 0;
                bool all_accepted = true;
                for (uint32_t s = 0u; s < K; ++s) {
                    if (eff_max_think > 0u && eff_think_end >= 0 && in_think && think_toks >= eff_max_think) {
                        all_accepted = false;
                        next_pending = eff_think_end;
                        finished = commit_one_token(next_pending, true);
                        break;
                    }
                    int32_t chosen = 0;
                    bool ok_acc = false;
                    if (is_pure_greedy) {
                        chosen = verify_greedy_ids[s];
                        ok_acc = (chosen == draft_toks[s]);
                    } else {
                        const float* ls = verify_logits.data() + (size_t) s * V;
                        M5DraftProposal prop{};
                        prop.token = draft_toks[s];
                        prop.q_prob = 1.0f;  // Deterministic LOOK / greedy MTP -> exact one-hot lossless verification
                        ok_acc = sampler.verify_draft_step(ls, prop, chosen);
                    }
                    if (ok_acc) {
                        ++n_acc;
                        finished = commit_one_token(chosen, false);
                        if (finished) {
                            all_accepted = false;
                            next_pending = chosen;
                            break;
                        }
                    } else {
                        all_accepted = false;
                        next_pending = chosen;
                        finished = commit_one_token(chosen, false);
                        break;
                    }
                }

                const uint64_t dl1_vf = stats.l1_hits - l1_vf0;
                const uint64_t dcold_vf = stats.cpu_cold_hits - cold_vf0;
                const float round_cold_ratio = (dl1_vf + dcold_vf > 0u)
                    ? ((float) dcold_vf / (float) (dl1_vf + dcold_vf))
                    : 0.0f;
                spec_ctl_.record_round(used_look, K, n_acc, look_ord, round_cold_ratio);

                uint32_t k_keep = 0u;
                if (all_accepted && !finished) {
                    // All K drafts accepted! Sample bonus token from verify position K, ZERO GDP rollback copy!
                    k_keep = W;
                    bool forced_b = false;
                    if (eff_max_think > 0u && eff_think_end >= 0 && in_think && think_toks >= eff_max_think) {
                        next_pending = eff_think_end;
                        forced_b = true;
                    } else if (is_pure_greedy) {
                        next_pending = verify_greedy_ids[K];
                    } else {
                        const float* l_bonus = verify_logits.data() + (size_t) K * V;
                        next_pending = sampler.sample(l_bonus);
                    }
                    finished = commit_one_token(next_pending, forced_b);
                } else {
                    // Partial acceptance: keep [verify_in[0..n_acc]] -> k_keep = n_acc + 1 < W (or == W if finished on last)
                    k_keep = n_acc + 1u;
                    if (k_keep < W) {
                        (void) rollback_verify_state(k_keep - 1u, /*async=*/true);
                    }
                }

                // Advance logical sequence position & token history to match committed GPU state
                for (uint32_t j = 0u; j < k_keep; ++j) {
                    cur_tokens_.push_back(verify_in[j]);
                }
                cur_pos_ = verify_pos0 + k_keep;

                // Phase M5-XT4: Observe committed-only routing (0..k_keep-1) for dynamic_l1 & expert_freq
                // Eliminates rejected-draft L1 cache pollution and enables Zero-Stall Verify Graph dynamic_l1!
                observe_committed_verify_routing(k_keep, used_verify_graph);

                // Stage B3: Async in-order update of d_last_h_ and blk.40 KV-only sync (ZERO intermediate .wait()!)
                if (allow_mtp_mode && d_last_h_ && d_cur_) {
                    if (used_look && verify_pos0 >= 1u && !finished) {
                        // LOOK skipped mtp_.step_t1 at (verify_pos0 - 1), so sync that boundary position first!
                        lookup_token_embd_into(&verify_in[0], 1u, mtp_embd_tmp.data());
                        mtp_.enqueue_kv_only_sync(mtp_embd_tmp.data(), d_last_h_, verify_pos0 - 1u, 1u);
                    }
                    q_->memcpy(d_last_h_, d_cur_ + (size_t) (k_keep - 1u) * D, (size_t) D * sizeof(float));
                    if (k_keep >= 2u && !finished) {
                        // Pair (h_verify[j], verify_in[j+1]) sits at MTP pos = verify_pos0 + j
                        mtp_sync_embd.resize((size_t) (k_keep - 1u) * D);
                        lookup_token_embd_into(verify_in.data() + 1u, k_keep - 1u, mtp_sync_embd.data());
                        mtp_.enqueue_kv_only_sync(mtp_sync_embd.data(), d_cur_, verify_pos0, k_keep - 1u);
                    }
                }

                pending_tok = next_pending;
            }

            stats.spec_rounds = spec_ctl_.rounds();
            stats.spec_drafted = spec_ctl_.drafted();
            stats.spec_accepted = spec_ctl_.accepted();
            stats.spec_look_rounds = spec_ctl_.look_rounds();
            stats.spec_look_accepted = spec_ctl_.look_accepted();
            stats.spec_mtp_rounds = spec_ctl_.mtp_rounds();
            stats.spec_mtp_accepted = spec_ctl_.mtp_accepted();
            for (uint32_t p = 0u; p < 3u; ++p) {
                stats.spec_mtp_pos_drafted[p] = spec_ctl_.mtp_pos_drafted(p);
                stats.spec_mtp_pos_cond_trials[p] = spec_ctl_.mtp_pos_cond_trials(p);
                stats.spec_mtp_pos_accepted[p] = spec_ctl_.mtp_pos_accepted(p);
            }
            stats.spec_geardown_steps = spec_ctl_.geardown_steps();
            for (uint32_t g = 0u; g < 4u; ++g) {
                stats.gear_rounds[g] = spec_ctl_.gear_rounds(g);
                last_gear_rounds_[g] = stats.gear_rounds[g];
            }
        }
        stats.dyn_l1_swaps = dyn_l1_total_swaps_ - swaps_before;
        stats.prefill_cold_staged_experts = prefill_cold_staged_experts_ - staged_before;
        stats.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
        sample_vram_free_min();
        stats.vram_free_min_mib = vram_free_min_mib_;

        if (cfg_.enable_turn_checkpoint && !stop_flag.load(std::memory_order_acquire) && cur_pos_ > 0u) {
            (void) save_turn_checkpoint();
        }
        if (!cfg_.dump_expert_freq_path.empty() && total_expert_selections_ > 0u) {
            std::string derr;
            (void) dump_expert_freq(cfg_.dump_expert_freq_path, derr);
        }
        return true;
    }

private:
    template <typename T>
    T* alloc_dev(size_t count, std::string& err, const char* tag) {
        if (count == 0u) return nullptr;
        T* p = sycl::malloc_device<T>(count, *q_);
        if (!p) {
            err = std::string("M5Engine: VRAM OOM allocating ") + tag +
                  " (" + std::to_string(count * sizeof(T)) + " B)";
            return nullptr;
        }
        dev_allocs_.push_back(p);
        return p;
    }

    template <typename T>
    T* alloc_host_pinned(size_t count, std::string& err, const char* tag) {
        if (count == 0u) return nullptr;
        T* p = sycl::malloc_host<T>(count, *q_);
        if (!p) {
            err = std::string("M5Engine: Pinned Host USM OOM allocating ") + tag +
                  " (" + std::to_string(count * sizeof(T)) + " B)";
            return nullptr;
        }
        host_pin_allocs_.push_back(p);
        return p;
    }

    struct TrunkUploadCtx {
        std::vector<std::vector<float>> f32_keepalive;
        struct Fp8Slot {
            std::vector<uint8_t> fp8;
            std::vector<float> scales;
            sycl::event ev;
            bool active = false;
        };
        Fp8Slot fp8_slots[2]{};
        int cur_slot = 0;

        void wait_all() {
            for (int i = 0; i < 2; ++i) {
                if (fp8_slots[i].active) {
                    fp8_slots[i].ev.wait();
                    fp8_slots[i].active = false;
                }
            }
        }
    };

    static bool can_fuse_vertical(const M5TensorView* const* parts, size_t count,
                                  bool want_fp8, uint32_t& out_gtype) noexcept {
        if (count == 0u || !parts[0] || !parts[0]->valid()) return false;
        const uint64_t k0 = parts[0]->ne[0];
        const uint32_t gt0 = parts[0]->gtype;
        if (want_fp8) {
            for (size_t i = 0; i < count; ++i) {
                const auto* tv = parts[i];
                if (!tv || !tv->valid() || tv->ne[0] != k0) return false;
                if (tv->gtype != kGgmlTypeBf16 && tv->gtype != kGgmlTypeF16 && tv->gtype != kGgmlTypeF32) return false;
            }
            out_gtype = kM5DevTypeFp8Row;
            return true;
        }
        for (size_t i = 0; i < count; ++i) {
            const auto* tv = parts[i];
            if (!tv || !tv->valid() || tv->ne[0] != k0 || tv->gtype != gt0) return false;
        }
        out_gtype = gt0;
        return true;
    }

    bool plan_trunk_layout(std::string& err) {
        const auto& hp = model_.hparams();
        trunk_blob_bytes_ = 0u;
        fused_flags_ = 0u;

        auto reserve = [&](size_t bytes) -> size_t {
            const size_t off = trunk_blob_bytes_;
            trunk_blob_bytes_ += (size_t) align_up_64(bytes);
            return off;
        };
        auto plan_f32 = [&](const M5TensorView& tv, size_t& out_off) -> bool {
            if (!tv.valid()) {
                err = "M5Engine: invalid F32 tensor: " + tv.name;
                return false;
            }
            out_off = reserve((size_t) tv.numel() * sizeof(float));
            return true;
        };
        auto plan_weight = [&](const M5TensorView& tv, M5DeviceTensor& out, bool allow_fp8) -> bool {
            if (!tv.valid()) {
                err = "M5Engine: invalid weight tensor: " + tv.name;
                return false;
            }
            const uint32_t K = (uint32_t) tv.ne[0];
            const uint32_t N = (uint32_t) tv.ne[1];
            const bool do_fp8 = cfg_.trunk_fp8 && allow_fp8 &&
                                (tv.gtype == kGgmlTypeBf16 || tv.gtype == kGgmlTypeF16 || tv.gtype == kGgmlTypeF32);
            out = M5DeviceTensor{};
            out.n0 = K;
            out.n1 = N;
            if (do_fp8) {
                out.gtype = kM5DevTypeFp8Row;
                out.data_bytes = (size_t) N * K;
                out.scale_bytes = (size_t) N * sizeof(float);
                out.blob_offset = reserve(out.data_bytes);
                out.scale_blob_offset = reserve(out.scale_bytes);
            } else {
                out.gtype = tv.gtype;
                out.data_bytes = tv.nbytes;
                out.scale_bytes = 0u;
                out.blob_offset = reserve(out.data_bytes);
            }
            return true;
        };
        auto plan_fused = [&](const M5TensorView* const* parts, size_t count, M5DeviceTensor& out,
                              bool allow_fp8, std::string& fuse_err) -> bool {
            const bool want_fp8 = cfg_.trunk_fp8 && allow_fp8;
            uint32_t ftype = 0u;
            if (!can_fuse_vertical(parts, count, want_fp8, ftype)) {
                fuse_err = "incompatible parts for vertical fusion";
                return false;
            }
            const uint32_t K = (uint32_t) parts[0]->ne[0];
            uint32_t N_tot = 0u;
            size_t raw_tot = 0u;
            for (size_t i = 0; i < count; ++i) {
                N_tot += (uint32_t) parts[i]->ne[1];
                raw_tot += parts[i]->nbytes;
            }
            out = M5DeviceTensor{};
            out.gtype = ftype;
            out.n0 = K;
            out.n1 = N_tot;
            if (ftype == kM5DevTypeFp8Row) {
                out.data_bytes = (size_t) N_tot * K;
                out.scale_bytes = (size_t) N_tot * sizeof(float);
                out.blob_offset = reserve(out.data_bytes);
                out.scale_blob_offset = reserve(out.scale_bytes);
            } else {
                out.data_bytes = raw_tot;
                out.scale_bytes = 0u;
                out.blob_offset = reserve(out.data_bytes);
            }
            return true;
        };

        if (!plan_f32(model_.output_norm(), off_output_norm_) ||
            !plan_f32(model_.hc_head_read(), off_hc_head_read_) ||
            !plan_weight(model_.output(), d_output_, cfg_.trunk_fp8_output)) {
            return false;
        }

        dev_layers_.assign(hp.n_layer, M5DeviceLayer{});
        int32_t dsa_cnt = 0, gdp_cnt = 0;
        bool all_gdp_qkvg = true, all_gdp_ab = true, all_dsa_qkvk = true;

        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            const auto& src = model_.layer(il);
            auto& dst = dev_layers_[il];
            dst.kind = src.kind;
            if (!plan_f32(src.hc_attn_read, dst.off_hc_attn_read) ||
                !plan_f32(src.hc_attn_write, dst.off_hc_attn_write) ||
                !plan_f32(src.hc_attn_mix, dst.off_hc_attn_mix) ||
                !plan_f32(src.attn_norm, dst.off_attn_norm) ||
                !plan_weight(src.wo, dst.wo, true)) {
                return false;
            }

            if (src.kind != M5BlockKind::DsaMoe) {
                dst.gdp_idx = gdp_cnt++;
                const M5TensorView* qkvg_parts[4] = {&src.wq, &src.wk, &src.wv, &src.wg};
                std::string fign;
                if (plan_fused(qkvg_parts, 4u, dst.w_gdp_qkvg, true, fign)) {
                    dst.gdp_fused_qkvg = true;
                } else {
                    all_gdp_qkvg = false;
                    if (!plan_weight(src.wq, dst.wq, true) ||
                        !plan_weight(src.wk, dst.wk, true) ||
                        !plan_weight(src.wv, dst.wv, true) ||
                        !plan_weight(src.wg, dst.wg, true)) {
                        return false;
                    }
                }
                const M5TensorView* ab_parts[2] = {&src.ssm_alpha, &src.ssm_beta};
                if (plan_fused(ab_parts, 2u, dst.w_gdp_ab, false, fign)) {
                    dst.gdp_fused_ab = true;
                } else {
                    all_gdp_ab = false;
                    if (!plan_weight(src.ssm_alpha, dst.ssm_alpha, false) ||
                        !plan_weight(src.ssm_beta, dst.ssm_beta, false)) {
                        return false;
                    }
                }
                if (!plan_f32(src.ssm_conv1d, dst.off_ssm_conv1d) ||
                    !plan_f32(src.ssm_a, dst.off_ssm_a) ||
                    !plan_f32(src.ssm_dt_b, dst.off_ssm_dt_b) ||
                    !plan_f32(src.ssm_norm, dst.off_ssm_norm)) {
                    return false;
                }
                dst.ssm_norm_len = (uint32_t) src.ssm_norm.numel();
            } else {
                dst.dsa_idx = dsa_cnt++;
                if (!plan_f32(src.idx_q_norm, dst.off_idx_q_norm) ||
                    !plan_f32(src.idx_q_norm_b, dst.off_idx_q_norm_b) ||
                    !plan_f32(src.idx_k_norm, dst.off_idx_k_norm) ||
                    !plan_f32(src.idx_k_norm_b, dst.off_idx_k_norm_b)) {
                    return false;
                }
                const M5TensorView* qkvk_parts[4] = {&src.wq, &src.wk, &src.wv, &src.idx_attn_k};
                std::string fign;
                if (plan_fused(qkvk_parts, 4u, dst.w_dsa_qkvk, true, fign)) {
                    dst.dsa_fused_qkvk = true;
                } else {
                    all_dsa_qkvk = false;
                    if (!plan_weight(src.wq, dst.wq, true) ||
                        !plan_weight(src.wk, dst.wk, true) ||
                        !plan_weight(src.wv, dst.wv, true) ||
                        !plan_weight(src.idx_attn_k, dst.idx_attn_k, true)) {
                        return false;
                    }
                }
                if (!plan_weight(src.idx_attn_q_b, dst.idx_attn_q_b, true) ||
                    !plan_weight(src.idx_proj, dst.idx_proj, false)) {
                    return false;
                }
            }

            if (src.kind == M5BlockKind::GdpOnly) continue;

            if (!plan_f32(src.ffn_norm, dst.off_ffn_norm) ||
                !plan_f32(src.hc_ffn_read, dst.off_hc_ffn_read) ||
                !plan_f32(src.hc_ffn_write, dst.off_hc_ffn_write) ||
                !plan_f32(src.hc_ffn_mix, dst.off_hc_ffn_mix)) {
                return false;
            }

            if (src.kind == M5BlockKind::GdpDense) {
                if (!plan_weight(src.ffn_up, dst.ffn_up, true) ||
                    !plan_weight(src.ffn_down, dst.ffn_down, true)) {
                    return false;
                }
            } else {
                if (!plan_f32(src.hc_moe_read, dst.off_hc_moe_read) ||
                    !plan_f32(src.ffn_pre_exp_norm, dst.off_ffn_pre_exp_norm) ||
                    !plan_f32(src.ffn_exp_probs_b, dst.off_ffn_exp_probs_b) ||
                    !plan_f32(src.ffn_routed_norm, dst.off_ffn_routed_norm) ||
                    !plan_weight(src.ffn_gate_inp, dst.ffn_gate_inp, false) ||
                    !plan_weight(src.ffn_latent_down, dst.ffn_latent_down, true) ||
                    !plan_weight(src.ffn_latent_up, dst.ffn_latent_up, true) ||
                    !plan_weight(src.ffn_up_shexp, dst.ffn_up_shexp, true) ||
                    !plan_weight(src.ffn_down_shexp, dst.ffn_down_shexp, true)) {
                    return false;
                }
                if (moe_f_exp_ == 0u) {
                    moe_f_exp_ = (uint32_t) src.ffn_up_exps.ne[1];
                    moe_up_row_bytes_ = src.ffn_up_exps.row_bytes;
                    moe_down_row_bytes_ = src.ffn_down_exps.row_bytes;
                    moe_up_exp_bytes_ = src.expert_up_bytes();
                    moe_down_exp_bytes_ = src.expert_down_bytes();
                    l1_down_offset_ = (size_t) align_up_64(moe_up_exp_bytes_);
                    l1_slot_stride_ = l1_down_offset_ + (size_t) align_up_64(moe_down_exp_bytes_);
                }
            }
        }
        if (all_gdp_qkvg) fused_flags_ |= 0x1u;
        if (all_gdp_ab)   fused_flags_ |= 0x2u;
        if (all_dsa_qkvk) fused_flags_ |= 0x4u;
        return true;
    }

    void bind_trunk_ptrs() noexcept {
        uint8_t* base = d_trunk_blob_;
        auto ptr_f32 = [&](size_t off) -> float* {
            return reinterpret_cast<float*>(base + off);
        };
        auto bind_w = [&](M5DeviceTensor& t) {
            if (t.data_bytes > 0u) {
                t.ptr = base + t.blob_offset;
                t.row_scales = (t.scale_bytes > 0u) ? reinterpret_cast<float*>(base + t.scale_blob_offset) : nullptr;
            }
        };

        d_output_norm_ = ptr_f32(off_output_norm_);
        d_hc_head_read_ = ptr_f32(off_hc_head_read_);
        bind_w(d_output_);

        for (auto& dst : dev_layers_) {
            dst.hc_attn_read  = ptr_f32(dst.off_hc_attn_read);
            dst.hc_attn_write = ptr_f32(dst.off_hc_attn_write);
            dst.hc_attn_mix   = ptr_f32(dst.off_hc_attn_mix);
            dst.attn_norm     = ptr_f32(dst.off_attn_norm);
            bind_w(dst.wo);

            if (dst.kind != M5BlockKind::DsaMoe) {
                if (dst.gdp_fused_qkvg) bind_w(dst.w_gdp_qkvg);
                else { bind_w(dst.wq); bind_w(dst.wk); bind_w(dst.wv); bind_w(dst.wg); }
                if (dst.gdp_fused_ab) bind_w(dst.w_gdp_ab);
                else { bind_w(dst.ssm_alpha); bind_w(dst.ssm_beta); }
                dst.ssm_conv1d = ptr_f32(dst.off_ssm_conv1d);
                dst.ssm_a      = ptr_f32(dst.off_ssm_a);
                dst.ssm_dt_b   = ptr_f32(dst.off_ssm_dt_b);
                dst.ssm_norm   = ptr_f32(dst.off_ssm_norm);
            } else {
                dst.idx_q_norm   = ptr_f32(dst.off_idx_q_norm);
                dst.idx_q_norm_b = ptr_f32(dst.off_idx_q_norm_b);
                dst.idx_k_norm   = ptr_f32(dst.off_idx_k_norm);
                dst.idx_k_norm_b = ptr_f32(dst.off_idx_k_norm_b);
                if (dst.dsa_fused_qkvk) bind_w(dst.w_dsa_qkvk);
                else { bind_w(dst.wq); bind_w(dst.wk); bind_w(dst.wv); bind_w(dst.idx_attn_k); }
                bind_w(dst.idx_attn_q_b);
                bind_w(dst.idx_proj);
            }

            if (dst.kind == M5BlockKind::GdpOnly) continue;

            dst.ffn_norm     = ptr_f32(dst.off_ffn_norm);
            dst.hc_ffn_read  = ptr_f32(dst.off_hc_ffn_read);
            dst.hc_ffn_write = ptr_f32(dst.off_hc_ffn_write);
            dst.hc_ffn_mix   = ptr_f32(dst.off_hc_ffn_mix);
            if (dst.kind == M5BlockKind::GdpDense) {
                bind_w(dst.ffn_up);
                bind_w(dst.ffn_down);
            } else {
                dst.hc_moe_read      = ptr_f32(dst.off_hc_moe_read);
                dst.ffn_pre_exp_norm = ptr_f32(dst.off_ffn_pre_exp_norm);
                dst.ffn_exp_probs_b  = ptr_f32(dst.off_ffn_exp_probs_b);
                dst.ffn_routed_norm  = ptr_f32(dst.off_ffn_routed_norm);
                bind_w(dst.ffn_gate_inp);
                bind_w(dst.ffn_latent_down);
                bind_w(dst.ffn_latent_up);
                bind_w(dst.ffn_up_shexp);
                bind_w(dst.ffn_down_shexp);
            }
        }
    }

    bool upload_f32_into_blob(const M5TensorView& tv, float* dst_dev, std::string& err, TrunkUploadCtx& ctx) {
        ctx.f32_keepalive.emplace_back();
        auto& tmp = ctx.f32_keepalive.back();
        if (!tensor_to_f32_vec(tv.data, tv.gtype, (size_t) tv.numel(), tmp)) {
            err = "M5Engine: cannot convert tensor to F32: " + tv.name;
            return false;
        }
        q_->memcpy(dst_dev, tmp.data(), tmp.size() * sizeof(float));
        return true;
    }

    bool upload_weight_into_blob(const M5TensorView& tv, const M5DeviceTensor& out, std::string& err,
                                 TrunkUploadCtx& ctx) {
        if (out.gtype == kM5DevTypeFp8Row) {
            const uint32_t K = out.n0;
            const uint32_t N = out.n1;
            const size_t n_elems = (size_t) N * K;
            auto& slot = ctx.fp8_slots[ctx.cur_slot];
            ctx.cur_slot ^= 1;
            if (slot.active) {
                slot.ev.wait();
                slot.active = false;
            }
            if (slot.fp8.size() < n_elems) slot.fp8.resize(n_elems);
            if (slot.scales.size() < N) slot.scales.resize(N);
            if (!convert_weight_to_fp8_row_parallel(tv.data, tv.gtype, N, K, slot.fp8.data(), slot.scales.data(),
                                                    (std::max)(1, cfg_.cpu_threads))) {
                err = "M5Engine: FP8 quantization failed: " + tv.name;
                return false;
            }
            q_->memcpy(out.ptr, slot.fp8.data(), n_elems);
            slot.ev = q_->memcpy(out.row_scales, slot.scales.data(), (size_t) N * sizeof(float));
            slot.active = true;
            return true;
        }
        q_->memcpy(out.ptr, tv.data, tv.nbytes);
        return true;
    }

    bool upload_fused_into_blob(const M5TensorView* const* parts, size_t count, const M5DeviceTensor& out,
                                std::string& err, TrunkUploadCtx& ctx) {
        if (out.gtype == kM5DevTypeFp8Row) {
            const uint32_t K = out.n0;
            const uint32_t N_tot = out.n1;
            const size_t n_elems = (size_t) N_tot * K;
            auto& slot = ctx.fp8_slots[ctx.cur_slot];
            ctx.cur_slot ^= 1;
            if (slot.active) {
                slot.ev.wait();
                slot.active = false;
            }
            if (slot.fp8.size() < n_elems) slot.fp8.resize(n_elems);
            if (slot.scales.size() < N_tot) slot.scales.resize(N_tot);

            uint32_t row_off = 0u;
            for (size_t i = 0; i < count; ++i) {
                const auto& tv = *parts[i];
                const uint32_t Np = (uint32_t) tv.ne[1];
                if (!convert_weight_to_fp8_row_parallel(tv.data, tv.gtype, Np, K,
                                                        slot.fp8.data() + (size_t) row_off * K,
                                                        slot.scales.data() + row_off,
                                                        (std::max)(1, cfg_.cpu_threads))) {
                    err = "M5Engine: fused FP8 quantization failed: " + tv.name;
                    return false;
                }
                row_off += Np;
            }
            q_->memcpy(out.ptr, slot.fp8.data(), n_elems);
            slot.ev = q_->memcpy(out.row_scales, slot.scales.data(), (size_t) N_tot * sizeof(float));
            slot.active = true;
            return true;
        }
        size_t byte_off = 0u;
        uint8_t* dst = static_cast<uint8_t*>(out.ptr);
        for (size_t i = 0; i < count; ++i) {
            const auto& tv = *parts[i];
            q_->memcpy(dst + byte_off, tv.data, tv.nbytes);
            byte_off += tv.nbytes;
        }
        return true;
    }

    inline void launch_m5_linear_t(const M5DeviceTensor& t, const float* X, float* Y,
                                   uint32_t T, uint32_t N, uint32_t K,
                                   uint32_t x_stride, uint32_t y_stride, bool accumulate = false) {
        launch_m5_linear(*q_, t.ptr, t.gtype, X, Y, T, N, K, x_stride, y_stride, accumulate, t.row_scales,
                         xmx_enabled_ ? &xmx_scratch_ : nullptr);
    }

    bool prepare_trunk_layout_and_alloc(std::string& err) {
        if (!plan_trunk_layout(err)) return false;
        d_trunk_blob_ = alloc_dev<uint8_t>(trunk_blob_bytes_, err, "trunk_blob");
        if (!d_trunk_blob_) return false;
        bind_trunk_ptrs();
        return true;
    }

    bool upload_trunk_weights_data(std::string& err) {
        if (!d_trunk_blob_) {
            if (!prepare_trunk_layout_and_alloc(err)) return false;
        }
        const auto& hp = model_.hparams();
        TrunkUploadCtx ctx{};
        ctx.f32_keepalive.reserve((size_t) hp.n_layer * 14u + 4u);

        if (!upload_f32_into_blob(model_.output_norm(), d_output_norm_, err, ctx) ||
            !upload_f32_into_blob(model_.hc_head_read(), d_hc_head_read_, err, ctx) ||
            !upload_weight_into_blob(model_.output(), d_output_, err, ctx)) {
            return false;
        }

        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            const auto& src = model_.layer(il);
            auto& dst = dev_layers_[il];
            if (!upload_f32_into_blob(src.hc_attn_read, dst.hc_attn_read, err, ctx) ||
                !upload_f32_into_blob(src.hc_attn_write, dst.hc_attn_write, err, ctx) ||
                !upload_f32_into_blob(src.hc_attn_mix, dst.hc_attn_mix, err, ctx) ||
                !upload_f32_into_blob(src.attn_norm, dst.attn_norm, err, ctx) ||
                !upload_weight_into_blob(src.wo, dst.wo, err, ctx)) {
                return false;
            }

            if (src.kind != M5BlockKind::DsaMoe) {
                if (dst.gdp_fused_qkvg) {
                    const M5TensorView* parts[4] = {&src.wq, &src.wk, &src.wv, &src.wg};
                    if (!upload_fused_into_blob(parts, 4u, dst.w_gdp_qkvg, err, ctx)) return false;
                } else {
                    if (!upload_weight_into_blob(src.wq, dst.wq, err, ctx) ||
                        !upload_weight_into_blob(src.wk, dst.wk, err, ctx) ||
                        !upload_weight_into_blob(src.wv, dst.wv, err, ctx) ||
                        !upload_weight_into_blob(src.wg, dst.wg, err, ctx)) {
                        return false;
                    }
                }
                if (dst.gdp_fused_ab) {
                    const M5TensorView* parts[2] = {&src.ssm_alpha, &src.ssm_beta};
                    if (!upload_fused_into_blob(parts, 2u, dst.w_gdp_ab, err, ctx)) return false;
                } else {
                    if (!upload_weight_into_blob(src.ssm_alpha, dst.ssm_alpha, err, ctx) ||
                        !upload_weight_into_blob(src.ssm_beta, dst.ssm_beta, err, ctx)) {
                        return false;
                    }
                }
                if (!upload_f32_into_blob(src.ssm_conv1d, dst.ssm_conv1d, err, ctx) ||
                    !upload_f32_into_blob(src.ssm_a, dst.ssm_a, err, ctx) ||
                    !upload_f32_into_blob(src.ssm_dt_b, dst.ssm_dt_b, err, ctx) ||
                    !upload_f32_into_blob(src.ssm_norm, dst.ssm_norm, err, ctx)) {
                    return false;
                }
            } else {
                if (!upload_f32_into_blob(src.idx_q_norm, dst.idx_q_norm, err, ctx) ||
                    !upload_f32_into_blob(src.idx_q_norm_b, dst.idx_q_norm_b, err, ctx) ||
                    !upload_f32_into_blob(src.idx_k_norm, dst.idx_k_norm, err, ctx) ||
                    !upload_f32_into_blob(src.idx_k_norm_b, dst.idx_k_norm_b, err, ctx)) {
                    return false;
                }
                if (dst.dsa_fused_qkvk) {
                    const M5TensorView* parts[4] = {&src.wq, &src.wk, &src.wv, &src.idx_attn_k};
                    if (!upload_fused_into_blob(parts, 4u, dst.w_dsa_qkvk, err, ctx)) return false;
                } else {
                    if (!upload_weight_into_blob(src.wq, dst.wq, err, ctx) ||
                        !upload_weight_into_blob(src.wk, dst.wk, err, ctx) ||
                        !upload_weight_into_blob(src.wv, dst.wv, err, ctx) ||
                        !upload_weight_into_blob(src.idx_attn_k, dst.idx_attn_k, err, ctx)) {
                        return false;
                    }
                }
                if (!upload_weight_into_blob(src.idx_attn_q_b, dst.idx_attn_q_b, err, ctx) ||
                    !upload_weight_into_blob(src.idx_proj, dst.idx_proj, err, ctx)) {
                    return false;
                }
            }

            if (src.kind == M5BlockKind::GdpOnly) continue;

            if (!upload_f32_into_blob(src.ffn_norm, dst.ffn_norm, err, ctx) ||
                !upload_f32_into_blob(src.hc_ffn_read, dst.hc_ffn_read, err, ctx) ||
                !upload_f32_into_blob(src.hc_ffn_write, dst.hc_ffn_write, err, ctx) ||
                !upload_f32_into_blob(src.hc_ffn_mix, dst.hc_ffn_mix, err, ctx)) {
                return false;
            }

            if (src.kind == M5BlockKind::GdpDense) {
                if (!upload_weight_into_blob(src.ffn_up, dst.ffn_up, err, ctx) ||
                    !upload_weight_into_blob(src.ffn_down, dst.ffn_down, err, ctx)) {
                    return false;
                }
            } else {
                if (!upload_f32_into_blob(src.hc_moe_read, dst.hc_moe_read, err, ctx) ||
                    !upload_f32_into_blob(src.ffn_pre_exp_norm, dst.ffn_pre_exp_norm, err, ctx) ||
                    !upload_f32_into_blob(src.ffn_exp_probs_b, dst.ffn_exp_probs_b, err, ctx) ||
                    !upload_f32_into_blob(src.ffn_routed_norm, dst.ffn_routed_norm, err, ctx) ||
                    !upload_weight_into_blob(src.ffn_gate_inp, dst.ffn_gate_inp, err, ctx) ||
                    !upload_weight_into_blob(src.ffn_latent_down, dst.ffn_latent_down, err, ctx) ||
                    !upload_weight_into_blob(src.ffn_latent_up, dst.ffn_latent_up, err, ctx) ||
                    !upload_weight_into_blob(src.ffn_up_shexp, dst.ffn_up_shexp, err, ctx) ||
                    !upload_weight_into_blob(src.ffn_down_shexp, dst.ffn_down_shexp, err, ctx)) {
                    return false;
                }
            }
        }
        ctx.wait_all();
        q_->wait();
        return true;
    }

    bool alloc_l1_and_host_pools(size_t embd_nbytes, std::string& err, bool host_mapped_from_pack = false) {
        const auto& hp = model_.hparams();
        if (plan_.l1_expert_slots > 0u && l1_slot_stride_ > 0u) {
            const size_t total = (size_t) plan_.l1_expert_slots * l1_slot_stride_;
            d_l1_pool_ = alloc_dev<uint8_t>(total, err, "l1_expert_pool");
            if (!d_l1_pool_) return false;
        }

        h_embd_ram_.reset();
        if (!host_mapped_from_pack && embd_nbytes > 0u) {
            if (!h_embd_ram_.allocate(embd_nbytes)) {
                err = "M5Engine: Host RAM OOM allocating token_embd (" + std::to_string(embd_nbytes) + " B)";
                return false;
            }
        }

        cold_slot_table_.assign((size_t) hp.n_layer * hp.n_expert, -1);
        uint32_t n_cold = 0u;
        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            const auto kind = hp.block_kind[il];
            if (kind != M5BlockKind::GdpMoe && kind != M5BlockKind::DsaMoe) continue;
            for (uint32_t e = 0; e < hp.n_expert; ++e) {
                if (plan_.slot_table[(size_t) il * hp.n_expert + e] < 0) {
                    cold_slot_table_[(size_t) il * hp.n_expert + e] = (int32_t) n_cold++;
                }
            }
        }
        h_cold_pool_.reset();
        if (!host_mapped_from_pack && n_cold > 0u && l1_slot_stride_ > 0u) {
            const size_t cold_bytes = (size_t) n_cold * l1_slot_stride_;
            if (!h_cold_pool_.allocate(cold_bytes)) {
                err = "M5Engine: Host RAM OOM allocating cold MXFP4 pool (" + std::to_string(cold_bytes) + " B)";
                return false;
            }
        }
        return true;
    }

    bool upload_l1_and_preload_host(std::string& err) {
        const auto& hp = model_.hparams();
        const auto& te = model_.tok_embd();
        tok_embd_gtype_ = te.gtype;
        tok_embd_row_bytes_ = te.row_bytes;

        if (!alloc_l1_and_host_pools(te.nbytes, err)) return false;

        const int load_nt = (std::min)((std::max)(1, cfg_.cpu_threads), 16);
        if (te.nbytes > 0u) {
            if (te.nbytes >= (4ull << 20) && load_nt > 1) {
                std::vector<std::thread> ths;
                ths.reserve((size_t) load_nt);
                for (int t = 0; t < load_nt; ++t) {
                    const size_t b0 = (size_t) ((uint64_t) t * te.nbytes / (uint64_t) load_nt);
                    const size_t b1 = (size_t) ((uint64_t) (t + 1) * te.nbytes / (uint64_t) load_nt);
                    ths.emplace_back([&, b0, b1]() {
                        std::memcpy(h_embd_ram_.get() + b0, te.data + b0, b1 - b0);
                    });
                }
                for (auto& th : ths) th.join();
            } else {
                std::memcpy(h_embd_ram_.get(), te.data, te.nbytes);
            }
        }

        // Double-buffered pinned staging + parallel AoS->SoA packing for L1 experts (contiguous slots -> 1 bulk DMA!)
        // Cold experts stay in native AoS format in h_cold_pool_ for Zen 5 AVX-512 / AVX2 CPU kernels.
        const size_t kStageSlots = 96u;
        uint8_t* pinned_stage[2] = {nullptr, nullptr};
        std::unique_ptr<uint8_t[]> fallback_stage[2];
        uint8_t* stage_buf[2] = {nullptr, nullptr};
        sycl::event stage_ev[2];
        bool stage_active[2] = {false, false};
        int cur_stage = 0;

        if (d_l1_pool_ && l1_slot_stride_ > 0u) {
            const size_t sb = kStageSlots * l1_slot_stride_;
            for (int b = 0; b < 2; ++b) {
                pinned_stage[b] = sycl::malloc_host<uint8_t>(sb, *q_);
                if (pinned_stage[b]) {
                    stage_buf[b] = pinned_stage[b];
                } else {
                    fallback_stage[b].reset(new (std::nothrow) uint8_t[sb]);
                    if (!fallback_stage[b]) {
                        for (int k = 0; k < 2; ++k) if (pinned_stage[k]) sycl::free(pinned_stage[k], *q_);
                        err = "M5Engine: Host RAM OOM allocating L1 staging buffer";
                        return false;
                    }
                    stage_buf[b] = fallback_stage[b].get();
                }
            }
        }

        const uint32_t d_lat = hp.moe_latent_size;
        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            const auto kind = hp.block_kind[il];
            if (kind != M5BlockKind::GdpMoe && kind != M5BlockKind::DsaMoe) continue;
            const auto& l = model_.layer(il);

            // Collect L1 (already canonicalized to contiguous slot IDs by m5_vram_planner!) and Cold lists
            std::vector<std::pair<uint32_t, int32_t>> l1_list;
            std::vector<std::pair<uint32_t, int32_t>> cold_list;
            l1_list.reserve(hp.n_expert);
            cold_list.reserve(hp.n_expert);
            for (uint32_t e = 0; e < hp.n_expert; ++e) {
                const int32_t l1s = plan_.slot_table[(size_t) il * hp.n_expert + e];
                if (l1s >= 0 && d_l1_pool_) {
                    l1_list.push_back({e, l1s});
                } else {
                    const int32_t cs = cold_slot_table_[(size_t) il * hp.n_expert + e];
                    if (cs >= 0) cold_list.push_back({e, cs});
                }
            }

            // Double-buffered L1 AoS->SoA pack + async bulk DMA (overlaps NVMe/SoA pack with PCIe DMA!)
            for (size_t base = 0; base < l1_list.size(); base += kStageSlots) {
                const size_t cnt = (std::min)(kStageSlots, l1_list.size() - base);
                const int sb_idx = cur_stage;
                cur_stage ^= 1;
                if (stage_active[sb_idx]) {
                    stage_ev[sb_idx].wait();
                    stage_active[sb_idx] = false;
                }
                uint8_t* sbuf = stage_buf[sb_idx];
                const int nt = (std::min)(load_nt, (int) cnt);
                if (nt > 1) {
                    std::vector<std::thread> ths;
                    ths.reserve((size_t) nt);
                    for (int t = 0; t < nt; ++t) {
                        ths.emplace_back([&, t, nt, base, cnt, sbuf]() {
                            for (size_t j = (size_t) t; j < cnt; j += (size_t) nt) {
                                const uint32_t e = l1_list[base + j].first;
                                uint8_t* dst = sbuf + j * l1_slot_stride_;
                                m5_mxfp4_pack_aos_to_soa(l.expert_up_ptr(e), moe_up_row_bytes_, dst, moe_f_exp_, d_lat);
                                m5_mxfp4_pack_aos_to_soa(l.expert_down_ptr(e), moe_down_row_bytes_, dst + l1_down_offset_, d_lat, moe_f_exp_);
                            }
                        });
                    }
                    for (auto& th : ths) th.join();
                } else {
                    for (size_t j = 0; j < cnt; ++j) {
                        const uint32_t e = l1_list[base + j].first;
                        uint8_t* dst = sbuf + j * l1_slot_stride_;
                        m5_mxfp4_pack_aos_to_soa(l.expert_up_ptr(e), moe_up_row_bytes_, dst, moe_f_exp_, d_lat);
                        m5_mxfp4_pack_aos_to_soa(l.expert_down_ptr(e), moe_down_row_bytes_, dst + l1_down_offset_, d_lat, moe_f_exp_);
                    }
                }
                size_t j = 0;
                sycl::event last_ev;
                while (j < cnt) {
                    size_t run = 1;
                    const int32_t s0 = l1_list[base + j].second;
                    while (j + run < cnt && l1_list[base + j + run].second == s0 + (int32_t) run) {
                        ++run;
                    }
                    last_ev = q_->memcpy(d_l1_pool_ + (size_t) s0 * l1_slot_stride_,
                                         sbuf + j * l1_slot_stride_,
                                         run * l1_slot_stride_);
                    j += run;
                }
                stage_ev[sb_idx] = last_ev;
                stage_active[sb_idx] = true;
            }

            // Parallel copy cold experts into Host RAM arena (runs overlapped with last L1 DMA!)
            if (!cold_list.empty()) {
                const int nt = (std::min)(load_nt, (int) cold_list.size());
                if (nt > 1) {
                    std::vector<std::thread> ths;
                    ths.reserve((size_t) nt);
                    for (int t = 0; t < nt; ++t) {
                        ths.emplace_back([&, t, nt]() {
                            for (size_t idx = (size_t) t; idx < cold_list.size(); idx += (size_t) nt) {
                                const uint32_t e = cold_list[idx].first;
                                const int32_t cs = cold_list[idx].second;
                                uint8_t* dst = h_cold_pool_.get() + (size_t) cs * l1_slot_stride_;
                                std::memcpy(dst, l.expert_up_ptr(e), moe_up_exp_bytes_);
                                std::memcpy(dst + l1_down_offset_, l.expert_down_ptr(e), moe_down_exp_bytes_);
                            }
                        });
                    }
                    for (auto& th : ths) th.join();
                } else {
                    for (const auto& pr : cold_list) {
                        uint8_t* dst = h_cold_pool_.get() + (size_t) pr.second * l1_slot_stride_;
                        std::memcpy(dst, l.expert_up_ptr(pr.first), moe_up_exp_bytes_);
                        std::memcpy(dst + l1_down_offset_, l.expert_down_ptr(pr.first), moe_down_exp_bytes_);
                    }
                }
            }
        }
        for (int b = 0; b < 2; ++b) {
            if (stage_active[b]) stage_ev[b].wait();
            if (pinned_stage[b]) sycl::free(pinned_stage[b], *q_);
        }
        model_.release_mappings();
        return true;
    }

    bool alloc_states_and_scratch(std::string& err) {
        const auto& hp = model_.hparams();
        const uint32_t n_dsa = hp.num_dsa_layers();
        const uint32_t n_gdp = hp.num_gdp_layers();

        dsa_kv_.resize(n_dsa);
        for (uint32_t i = 0; i < n_dsa; ++i) {
            if (!dsa_kv_[i].alloc(*q_, cfg_.max_ctx, hp.head_dim, hp.indexer_head_dim)) {
                err = "M5Engine: VRAM OOM allocating DSA FP8 KV cache";
                return false;
            }
        }
        if (n_dsa > 0u) {
            if (!dsa_split_scratch_.alloc(*q_, kVerifyMaxW, (std::max)(hp.n_head, 32u), 16u, hp.head_dim)) {
                err = "M5Engine: VRAM OOM allocating DSA Split-K scratch";
                return false;
            }
        }

        const size_t s_elems = (size_t) hp.ssm_n_group * hp.ssm_d_state * hp.d_v();
        const size_t c_elems = (size_t) (hp.ssm_conv_k - 1u) * hp.gdp_qkv_channels();
        gdp_layer_stride_elems_ = s_elems + c_elems;
        gdp_all_state_elems_ = (size_t) n_gdp * gdp_layer_stride_elems_;
        gdp_state_ptrs_.resize(n_gdp, nullptr);
        gdp_conv_ptrs_.resize(n_gdp, nullptr);
        if (n_gdp > 0u && gdp_all_state_elems_ > 0u) {
            d_gdp_all_state_ = alloc_dev<float>(gdp_all_state_elems_, err, "d_gdp_all_state");
            if (!d_gdp_all_state_) return false;
            for (uint32_t i = 0; i < n_gdp; ++i) {
                gdp_state_ptrs_[i] = d_gdp_all_state_ + (size_t) i * gdp_layer_stride_elems_;
                gdp_conv_ptrs_[i]  = gdp_state_ptrs_[i] + s_elems;
            }
        }
        // Stage M5-S2: Allocate 32-layer GDP+Conv rollback ring (5 x 30.19 MiB = 151 MiB) & multi-token verify logits
        // only when speculative decoding is enabled (0 B overhead when --spec-mode off).
        if (cfg_.spec_mode != M5SpecMode::Off) {
            if (n_gdp > 0u && gdp_all_state_elems_ > 0u) {
                d_verify_state_ring_ = alloc_dev<float>((size_t) (kVerifyMaxW - 1u) * gdp_all_state_elems_, err, "d_verify_state_ring");
                if (!d_verify_state_ring_) return false;
            }
            d_verify_logits_ = alloc_dev<float>((size_t) kVerifyMaxW * hp.vocab_size, err, "d_verify_logits");
            d_verify_argmax_part_ = alloc_dev<detail_m5_verify::VerifyArgmaxPart>((size_t) kVerifyMaxW * 64u, err, "d_verify_argmax_part");
            d_l1_shared_ = alloc_dev<M5L1SharedGroup>((size_t) kVerifyMaxW * hp.n_expert_used, err, "d_l1_shared");
            h_pin_verify_argmax_ = alloc_host_pinned<int32_t>(kVerifyMaxW, err, "h_pin_verify_argmax");
            d_last_h_ = alloc_dev<float>(hp.n_embd, err, "d_last_h");
            if (!d_verify_logits_ || !d_verify_argmax_part_ || !d_l1_shared_ || !h_pin_verify_argmax_ || !d_last_h_) return false;
            h_verify_cold_out_.assign((size_t) kM5VerifyMaxTasks * hp.moe_latent_size, 0.0f);
        }

        // Reusable device scratch buffers sized for active_chunk_t_ (up to kMaxChunkT=256)
        const uint32_t T = active_chunk_t_;
        const uint32_t D = hp.n_embd;
        const uint32_t C = hp.gdp_qkv_channels();
        const uint32_t H_gdp = hp.ssm_n_group;
        const uint32_t R = hp.ssm_householder_count;
        const uint32_t D_lat = hp.moe_latent_size;
        uint32_t max_ff = 1u;
        for (uint32_t f : hp.n_ff_arr) max_ff = (std::max)(max_ff, f);
        max_ff = (std::max)(max_ff, moe_f_exp_);
        const uint32_t max_tasks = T * hp.n_expert_used;
        const uint32_t dsa_q_dim = hp.n_head * hp.head_dim;
        const uint32_t gdp_qkvg_dim = C + hp.ssm_d_inner;
        const uint32_t dsa_qkvk_dim = dsa_q_dim + 2u * hp.head_dim + hp.indexer_head_dim;
        const uint32_t qkv_max_dim = (std::max)(gdp_qkvg_dim, dsa_qkvk_dim);

        d_embd_        = alloc_dev<float>((size_t) T * D, err, "d_embd");
        d_streams_     = alloc_dev<float>((size_t) T * hp.n_stream * D, err, "d_streams");
        d_cur_         = alloc_dev<float>((size_t) T * D, err, "d_cur");
        d_shortcut_    = alloc_dev<float>((size_t) T * D, err, "d_shortcut");
        d_attn_out_    = alloc_dev<float>((size_t) T * D, err, "d_attn_out");
        d_ffn_hid_     = alloc_dev<float>((size_t) T * max_ff, err, "d_ffn_hid");
        d_ffn_out_     = alloc_dev<float>((size_t) T * D, err, "d_ffn_out");
        d_shared_out_  = alloc_dev<float>((size_t) T * D, err, "d_shared_out");
        d_qkv_         = alloc_dev<float>((size_t) T * qkv_max_dim, err, "d_qkv");
        d_mixed_       = alloc_dev<float>((size_t) T * C, err, "d_mixed");
        d_gdp_o_       = alloc_dev<float>((size_t) T * (std::max)(hp.ssm_d_inner, dsa_q_dim), err, "d_gdp_o");
        d_gdp_gate_    = alloc_dev<float>((size_t) T * hp.ssm_d_inner, err, "d_gdp_gate");
        d_gdp_ab_      = alloc_dev<float>((size_t) T * (H_gdp + H_gdp * R), err, "d_gdp_ab");
        d_gdp_alpha_   = d_gdp_ab_;
        d_gdp_beta_    = alloc_dev<float>((size_t) T * H_gdp * R, err, "d_gdp_beta");
        d_gdp_g_       = alloc_dev<float>((size_t) T * H_gdp, err, "d_gdp_g");
        d_dsa_k_       = alloc_dev<float>((size_t) T * hp.head_dim, err, "d_dsa_k");
        d_dsa_v_       = alloc_dev<float>((size_t) T * hp.head_dim, err, "d_dsa_v");
        d_idx_k_       = alloc_dev<float>((size_t) T * hp.indexer_head_dim, err, "d_idx_k");
        d_idx_qnorm_   = alloc_dev<float>((size_t) T * D, err, "d_idx_qnorm");
        d_idx_q_       = alloc_dev<float>((size_t) T * hp.indexer_n_head * hp.indexer_head_dim, err, "d_idx_q");
        d_idx_w_       = alloc_dev<float>((size_t) T * hp.indexer_n_head, err, "d_idx_w");
        d_idx_scores_  = alloc_dev<float>((size_t) T * cfg_.max_ctx, err, "d_idx_scores");
        d_idx_topk_    = alloc_dev<int32_t>((size_t) T * hp.indexer_top_k, err, "d_idx_topk");
        d_idx_cnt_     = alloc_dev<int32_t>(T, err, "d_idx_cnt");
        d_router_log_  = alloc_dev<float>((size_t) T * hp.n_expert, err, "d_router_log");
        d_lat_in_      = alloc_dev<float>((size_t) T * D_lat, err, "d_lat_in");
        d_lat_out_     = alloc_dev<float>((size_t) T * D_lat, err, "d_lat_out");
        d_lat_cold_    = alloc_dev<float>((size_t) T * D_lat, err, "d_lat_cold");
        d_lat_norm_    = alloc_dev<float>((size_t) T * D_lat, err, "d_lat_norm");
        d_l1_tasks_    = alloc_dev<M5L1Task>(max_tasks, err, "d_l1_tasks");
        d_l1_groups_   = alloc_dev<M5L1Group>(max_tasks, err, "d_l1_groups");
        d_l1_xmx_tiles_ = alloc_dev<M5L1XmxTile>(max_tasks, err, "d_l1_xmx_tiles");
        d_l1_csr_tok_   = alloc_dev<uint32_t>(max_tasks, err, "d_l1_csr_tok");
        d_l1_csr_task_  = alloc_dev<uint32_t>(max_tasks, err, "d_l1_csr_task");
        d_l1_csr_w_     = alloc_dev<float>(max_tasks, err, "d_l1_csr_w");
        d_route_ids_   = alloc_dev<int32_t>(max_tasks, err, "d_route_ids");
        d_route_w_     = alloc_dev<float>(max_tasks, err, "d_route_w");
        d_l1_beg_      = alloc_dev<uint32_t>(T, err, "d_l1_beg");
        d_l1_end_      = alloc_dev<uint32_t>(T, err, "d_l1_end");
        d_l1_hid_      = alloc_dev<float>((size_t) max_tasks * (std::max)(1u, moe_f_exp_), err, "d_l1_hid");
        d_l1_tout_     = alloc_dev<float>((size_t) max_tasks * D_lat, err, "d_l1_tout");
        d_logits_      = alloc_dev<float>(hp.vocab_size, err, "d_logits");

        if (!d_embd_ || !d_streams_ || !d_cur_ || !d_shortcut_ || !d_attn_out_ ||
            !d_ffn_hid_ || !d_ffn_out_ || !d_shared_out_ || !d_qkv_ || !d_mixed_ ||
            !d_gdp_o_ || !d_gdp_gate_ || !d_gdp_ab_ || !d_gdp_alpha_ || !d_gdp_beta_ || !d_gdp_g_ ||
            !d_dsa_k_ || !d_dsa_v_ || !d_idx_k_ || !d_idx_qnorm_ || !d_idx_q_ || !d_idx_w_ ||
            !d_idx_scores_ || !d_idx_topk_ || !d_idx_cnt_ || !d_router_log_ ||
            !d_lat_in_ || !d_lat_out_ || !d_lat_cold_ || !d_lat_norm_ ||
            !d_l1_tasks_ || !d_l1_groups_ || !d_l1_xmx_tiles_ || !d_l1_csr_tok_ || !d_l1_csr_task_ || !d_l1_csr_w_ ||
            !d_route_ids_ || !d_route_w_ || !d_l1_beg_ || !d_l1_end_ ||
            !d_l1_hid_ || !d_l1_tout_ || !d_logits_) {
            return false;
        }
        if (xmx_enabled_) {
            const uint32_t max_xmx_k = (std::max)({D, max_ff, D_lat, dsa_q_dim});
            const size_t x_elems = (size_t) T * max_xmx_k;
            xmx_scratch_.x_bf16 = alloc_dev<uint16_t>(x_elems, err, "d_xmx_x_bf16");
            xmx_scratch_.w_bf16 = nullptr;
            if (!xmx_scratch_.x_bf16) return false;
            xmx_scratch_.max_x_elems = x_elems;
            xmx_scratch_.max_w_elems = 0u;
        }

        // Pinned USM host buffers for async zero-stall D2H/H2D cold-MoE & grouped L1 handoff
        h_pin_route_ids_    = alloc_host_pinned<int32_t>(max_tasks, err, "h_pin_route_ids");
        h_pin_route_w_      = alloc_host_pinned<float>(max_tasks, err, "h_pin_route_w");
        h_pin_lat_in_       = alloc_host_pinned<float>((size_t) T * D_lat, err, "h_pin_lat_in");
        h_pin_lat_cold_     = alloc_host_pinned<float>((size_t) T * D_lat, err, "h_pin_lat_cold");
        h_pin_l1_groups_    = alloc_host_pinned<M5L1Group>(max_tasks, err, "h_pin_l1_groups");
        h_pin_l1_xmx_tiles_ = alloc_host_pinned<M5L1XmxTile>(max_tasks, err, "h_pin_l1_xmx_tiles");
        h_pin_l1_csr_tok_   = alloc_host_pinned<uint32_t>(max_tasks, err, "h_pin_l1_csr_tok");
        h_pin_l1_csr_task_  = alloc_host_pinned<uint32_t>(max_tasks, err, "h_pin_l1_csr_task");
        h_pin_l1_csr_w_     = alloc_host_pinned<float>(max_tasks, err, "h_pin_l1_csr_w");
        h_pin_embd_         = alloc_host_pinned<float>((size_t) kVerifyMaxW * D, err, "h_pin_embd");
        d_step_ctrl_        = alloc_dev<M5StepCtrl>(1u, err, "d_step_ctrl");
        h_pin_step_ctrl_    = alloc_host_pinned<M5StepCtrl>(1u, err, "h_pin_step_ctrl");
        if (!h_pin_route_ids_ || !h_pin_route_w_ || !h_pin_lat_in_ || !h_pin_lat_cold_ || !h_pin_l1_groups_ ||
            !h_pin_l1_xmx_tiles_ || !h_pin_l1_csr_tok_ || !h_pin_l1_csr_task_ || !h_pin_l1_csr_w_ ||
            !h_pin_embd_ || !d_step_ctrl_ || !h_pin_step_ctrl_) {
            return false;
        }
        // Stage M5-S1: 1-slot pinned staging buffer for Zero-Regraph dynamic L1 promotion (3.34 MiB host pinned)
        if (cfg_.dynamic_l1 && l1_slot_stride_ > 0u) {
            h_pin_dyn_stage_ = alloc_host_pinned<uint8_t>(l1_slot_stride_, err, "h_pin_dyn_stage");
            if (!h_pin_dyn_stage_) return false;
        }
        // Stage M5-S4: 64 MiB Prefill Cold-Expert GPU XMX staging ring (up to 19 slots, auto-capped by VRAM headroom)
        prefill_cold_stage_slots_ = 0u;
        if (cfg_.prefill_cold_stage && xmx_enabled_ && l1_slot_stride_ > 0u) {
            constexpr uint64_t kMaxStageBytes = 64ull * 1024ull * 1024ull;
            uint32_t want_slots = (uint32_t) (kMaxStageBytes / l1_slot_stride_);
            if (want_slots > 19u) want_slots = 19u;
            const uint64_t free_now = query_vram_free_bytes();
            const uint64_t min_keep = cfg_.wddm_reserve_mib * 1024ull * 1024ull + (128ull << 20);
            if (free_now > 0u && free_now <= min_keep + (uint64_t) want_slots * l1_slot_stride_) {
                want_slots = (free_now > min_keep) ? (uint32_t) ((free_now - min_keep) / l1_slot_stride_) : 0u;
            }
            if (want_slots >= 1u) {
                d_prefill_cold_stage_ = alloc_dev<uint8_t>((size_t) want_slots * l1_slot_stride_, err, "d_prefill_cold_stage");
                h_pin_prefill_cold_stage_ = alloc_host_pinned<uint8_t>((size_t) want_slots * l1_slot_stride_, err, "h_pin_prefill_cold_stage");
                d_stage_tasks_ = alloc_dev<M5L1Task>(max_tasks, err, "d_stage_tasks");
                h_pin_stage_tasks_ = alloc_host_pinned<M5L1Task>(max_tasks, err, "h_pin_stage_tasks");
                if (!d_prefill_cold_stage_ || !h_pin_prefill_cold_stage_ || !d_stage_tasks_ || !h_pin_stage_tasks_) {
                    return false;
                }
                prefill_cold_stage_slots_ = want_slots;
            }
        }
        moe_layer_indices_.clear();
        moe_ord_of_layer_.assign(hp.n_layer, -1);
        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            if (hp.block_kind[il] == M5BlockKind::GdpMoe || hp.block_kind[il] == M5BlockKind::DsaMoe) {
                moe_ord_of_layer_[il] = (int32_t) moe_layer_indices_.size();
                moe_layer_indices_.push_back(il);
            }
        }
        const uint32_t n_moe = (uint32_t) moe_layer_indices_.size();
        h_eager_verify_route_ids_.assign(n_moe, {});
        if (n_moe > 0u) {
            d_layer_n_cold_ = alloc_dev<uint32_t>(n_moe, err, "d_layer_n_cold");
            h_pin_sync_slots_ = alloc_host_pinned<M5DecodeSyncSlot>(n_moe, err, "h_pin_sync_slots");
            if (!d_layer_n_cold_ || !h_pin_sync_slots_) return false;
            std::memset(h_pin_sync_slots_, 0, (size_t) n_moe * sizeof(M5DecodeSyncSlot));
            if (cfg_.spec_mode != M5SpecMode::Off) {
                h_pin_verify_sync_slots_ = alloc_host_pinned<M5VerifySyncSlot>(n_moe, err, "h_pin_verify_sync_slots");
                if (!h_pin_verify_sync_slots_) return false;
                std::memset(h_pin_verify_sync_slots_, 0, (size_t) n_moe * sizeof(M5VerifySyncSlot));
            }
        }

        // Pre-allocate fixed 64B-aligned host scratch (zero per-layer allocations during inference!)
        h_embd_.resize((size_t) T * D);
        h_cold_tasks_.reserve(max_tasks);
        const int nw = (std::max)(1, cfg_.cpu_threads);
        worker_accum_stride_ = ((size_t) T * D_lat + 15u) & ~15u;  // 64B-aligned float stride
        // 8-token batch tile scratch per worker for m5_mxfp4_expert_ffn_batch
        worker_hid_stride_ = ((size_t) 8u * (std::max)(1u, moe_f_exp_) + 15u) & ~15u;
        h_worker_accum_flat_.assign((size_t) nw * worker_accum_stride_, 0.0f);
        h_worker_hid_flat_.assign((size_t) nw * worker_hid_stride_, 0.0f);
        h_shared_hid_.assign(((size_t) (std::max)(1u, moe_f_exp_) + 15u) & ~15u, 0.0f);
        h_verify_cold_out_.assign((size_t) kM5VerifyMaxTasks * (size_t) (std::max)(1u, hp.moe_latent_size), 0.0f);
        // Pre-allocate CSR bucket scratch for expert_id grouping (T >= 2)
        h_exp_bucket_cnt_.assign(hp.n_expert, 0u);
        h_exp_bucket_off_.assign(hp.n_expert + 1u, 0u);
        h_exp_bucket_cur_.assign(hp.n_expert, 0u);
        h_exp_bucket_tok_.assign(max_tasks, 0u);
        h_exp_bucket_task_.assign(max_tasks, 0u);
        h_exp_bucket_w_.assign(max_tasks, 0.0f);
        h_cold_bucket_eids_.reserve(hp.n_expert);
        return true;
    }

    struct ColdTask {
        uint32_t tok_idx;
        uint32_t expert_id;
        float weight;
    };

    struct M5StepCtrl {
        uint32_t pos;
        uint32_t seq;
        float cvec_s1;
        float cvec_s2;
        float cvec_s3;
        float cvec_s4;
        float cvec_s5;
        float cvec_s6;
    };
    static_assert(sizeof(M5StepCtrl) == 8u * sizeof(uint32_t), "M5StepCtrl scales must be contiguous [6]");

    void lookup_token_embd_into(const int32_t* tokens, uint32_t T, float* dst_buf) const noexcept {
        const auto& hp = model_.hparams();
        const uint32_t D = hp.n_embd;
        for (uint32_t t = 0; t < T; ++t) {
            int32_t tid = tokens[t];
            if (tid < 0 || (uint32_t) tid >= hp.vocab_size) tid = 0;
            const uint8_t* row = h_embd_ram_.get() + (size_t) tid * tok_embd_row_bytes_;
            float* dst = dst_buf + (size_t) t * D;
            if (tok_embd_gtype_ == kGgmlTypeBf16) {
                const auto* w = reinterpret_cast<const uint16_t*>(row);
                for (uint32_t d = 0; d < D; ++d) dst[d] = bf16_to_f32(w[d]);
            } else if (tok_embd_gtype_ == kGgmlTypeF16) {
                const auto* w = reinterpret_cast<const uint16_t*>(row);
                for (uint32_t d = 0; d < D; ++d) dst[d] = fp16_to_f32(w[d]);
            } else {
                std::memcpy(dst, row, (size_t) D * sizeof(float));
            }
        }
    }

    void enqueue_attention_subblock(uint32_t il, uint32_t T, uint32_t pos0, bool use_sparse, bool graph_t1,
                                    bool record_verify_ring = false) {
        const auto& hp = model_.hparams();
        const auto& dl = dev_layers_[il];
        const uint32_t D = hp.n_embd;
        if (dl.kind != M5BlockKind::DsaMoe) {
            const uint32_t H = hp.ssm_n_group;
            const uint32_t D_qk = hp.ssm_d_state;
            const uint32_t D_v = hp.d_v();
            const uint32_t R = hp.ssm_householder_count;
            const uint32_t C = hp.gdp_qkv_channels();
            const uint32_t qkvg_dim = C + H * D_v;
            const uint32_t ab_dim = H + H * R;

            const bool use_ring = record_verify_ring && (T >= 2u) && (T <= kVerifyMaxW) &&
                                  (d_verify_state_ring_ != nullptr) && (dl.gdp_idx >= 0);
            const size_t s_elems = (size_t) H * D_qk * D_v;
            float* s_ring = use_ring ? (d_verify_state_ring_ + (size_t) dl.gdp_idx * gdp_layer_stride_elems_) : nullptr;
            float* c_ring = use_ring ? (s_ring + s_elems) : nullptr;
            const size_t r_stride = use_ring ? gdp_all_state_elems_ : 0u;

            if (dl.gdp_fused_qkvg) {
                launch_m5_linear_t(dl.w_gdp_qkvg, d_cur_, d_qkv_, T, qkvg_dim, D, D, qkvg_dim, false);
                launch_m5_gdp_conv1d_silu(*q_, d_qkv_, gdp_conv_ptrs_[(size_t) dl.gdp_idx], dl.ssm_conv1d, d_mixed_, T, C, qkvg_dim, c_ring, r_stride);
            } else {
                const uint32_t off_k = H * D_qk;
                const uint32_t off_v = H * D_qk * (1u + R);
                launch_m5_linear_t(dl.wq, d_cur_, d_qkv_, T, H * D_qk, D, D, C, false);
                launch_m5_linear_t(dl.wk, d_cur_, d_qkv_ + off_k, T, H * D_qk * R, D, D, C, false);
                launch_m5_linear_t(dl.wv, d_cur_, d_qkv_ + off_v, T, H * D_v * R, D, D, C, false);
                launch_m5_gdp_conv1d_silu(*q_, d_qkv_, gdp_conv_ptrs_[(size_t) dl.gdp_idx], dl.ssm_conv1d, d_mixed_, T, C, 0u, c_ring, r_stride);
            }

            if (dl.gdp_fused_ab) {
                launch_m5_linear_t(dl.w_gdp_ab, d_cur_, d_gdp_ab_, T, ab_dim, D, D, ab_dim, false);
                launch_m5_gdp_decay_beta(*q_, d_gdp_ab_, dl.ssm_dt_b, dl.ssm_a, d_gdp_ab_ + H,
                                         d_gdp_g_, d_gdp_beta_, T, H, R, hp.ssm_decay_min, ab_dim, ab_dim);
                launch_m5_gdp_3step_recurrence(*q_, d_mixed_, d_gdp_g_, d_gdp_beta_,
                                               gdp_state_ptrs_[(size_t) dl.gdp_idx], d_gdp_o_, T, H, D_qk, D_v, R, s_ring, r_stride);
            } else {
                launch_m5_linear_t(dl.ssm_alpha, d_cur_, d_gdp_alpha_, T, H, D, D, H, false);
                launch_m5_linear_t(dl.ssm_beta, d_cur_, d_gdp_beta_, T, H * R, D, D, H * R, false);
                launch_m5_gdp_decay_beta(*q_, d_gdp_alpha_, dl.ssm_dt_b, dl.ssm_a, d_gdp_beta_,
                                         d_gdp_g_, d_gdp_beta_, T, H, R, hp.ssm_decay_min);
                launch_m5_gdp_3step_recurrence(*q_, d_mixed_, d_gdp_g_, d_gdp_beta_,
                                               gdp_state_ptrs_[(size_t) dl.gdp_idx], d_gdp_o_, T, H, D_qk, D_v, R, s_ring, r_stride);
            }

            if (dl.gdp_fused_qkvg) {
                launch_m5_gdp_gate_rmsnorm(*q_, d_gdp_o_, d_qkv_ + C, dl.ssm_norm, T, H, D_v, dl.ssm_norm_len, hp.rms_eps, qkvg_dim);
            } else {
                launch_m5_linear_t(dl.wg, d_cur_, d_gdp_gate_, T, H * D_v, D, D, H * D_v, false);
                launch_m5_gdp_gate_rmsnorm(*q_, d_gdp_o_, d_gdp_gate_, dl.ssm_norm, T, H, D_v, dl.ssm_norm_len, hp.rms_eps);
            }
            launch_m5_linear_t(dl.wo, d_gdp_o_, d_attn_out_, T, D, H * D_v, H * D_v, D, false);
        } else {
            const uint32_t n_h = hp.n_head;
            const uint32_t hd = hp.head_dim;
            const uint32_t idx_h = hp.indexer_n_head;
            const uint32_t idx_d = hp.indexer_head_dim;
            const uint32_t dsa_qkvk_dim = n_h * hd + 2u * hd + idx_d;
            auto& kv = dsa_kv_[(size_t) dl.dsa_idx];

            const float* q_ptr = d_qkv_;
            uint32_t q_str = n_h * hd;
            const float* k_src = d_dsa_k_;
            const float* v_src = d_dsa_v_;
            if (dl.dsa_fused_qkvk) {
                launch_m5_linear_t(dl.w_dsa_qkvk, d_cur_, d_qkv_, T, dsa_qkvk_dim, D, D, dsa_qkvk_dim, false);
                k_src = d_qkv_ + (size_t) n_h * hd;
                v_src = k_src + hd;
                const float* ik_raw = v_src + hd;
                launch_m5_layernorm(*q_, ik_raw, dl.idx_k_norm, dl.idx_k_norm_b, d_idx_k_, T, idx_d, hp.layer_norm_eps,
                                    dsa_qkvk_dim, idx_d);
                q_str = dsa_qkvk_dim;
            } else {
                launch_m5_linear_t(dl.wq, d_cur_, d_qkv_, T, n_h * hd, D, D, n_h * hd, false);
                launch_m5_linear_t(dl.wk, d_cur_, d_dsa_k_, T, hd, D, D, hd, false);
                launch_m5_linear_t(dl.wv, d_cur_, d_dsa_v_, T, hd, D, D, hd, false);
                launch_m5_linear_t(dl.idx_attn_k, d_cur_, d_idx_k_, T, idx_d, D, D, idx_d, false);
                launch_m5_layernorm(*q_, d_idx_k_, dl.idx_k_norm, dl.idx_k_norm_b, d_idx_k_, T, idx_d, hp.layer_norm_eps);
            }

            if (graph_t1) {
                if (T == 1u) {
                    launch_m5_dsa_store_kv_t1_pos(*q_, k_src, v_src, d_idx_k_, kv, &d_step_ctrl_->pos);
                } else if (dl.dsa_fused_qkvk) {
                    launch_m5_dsa_store_kv_multi_pos(*q_, k_src, v_src, d_idx_k_, kv, &d_step_ctrl_->pos, T, dsa_qkvk_dim, idx_d);
                } else {
                    launch_m5_dsa_store_kv_multi_pos(*q_, k_src, v_src, d_idx_k_, kv, &d_step_ctrl_->pos, T);
                }
            } else if (dl.dsa_fused_qkvk) {
                launch_m5_dsa_store_kv(*q_, k_src, v_src, d_idx_k_, kv, pos0, T, dsa_qkvk_dim, idx_d);
            } else {
                launch_m5_dsa_store_kv(*q_, k_src, v_src, d_idx_k_, kv, pos0, T);
            }

            if (use_sparse) {
                launch_m5_layernorm(*q_, d_cur_, dl.idx_q_norm, dl.idx_q_norm_b, d_idx_qnorm_, T, D, hp.layer_norm_eps);
                launch_m5_linear_t(dl.idx_attn_q_b, d_idx_qnorm_, d_idx_q_,
                                   T, idx_h * idx_d, D, D, idx_h * idx_d, false);
                launch_m5_linear_t(dl.idx_proj, d_cur_, d_idx_w_,
                                   T, idx_h, D, D, idx_h, false);
                if (graph_t1) {
                    if (T == 1u) {
                        launch_m5_dsa_indexer_topk_t1_pos(*q_, d_idx_q_, d_idx_w_, kv, d_idx_scores_,
                                                          d_idx_topk_, d_idx_cnt_, &d_step_ctrl_->pos,
                                                          cfg_.max_ctx, idx_h, hp.indexer_top_k);
                    } else {
                        launch_m5_dsa_indexer_topk_multi_pos(*q_, d_idx_q_, d_idx_w_, kv, d_idx_scores_,
                                                             d_idx_topk_, d_idx_cnt_, &d_step_ctrl_->pos,
                                                             cfg_.max_ctx, T, idx_h, hp.indexer_top_k);
                    }
                } else {
                    launch_m5_dsa_indexer_topk(*q_, d_idx_q_, d_idx_w_, kv, d_idx_scores_,
                                               d_idx_topk_, d_idx_cnt_, pos0, T, idx_h, hp.indexer_top_k);
                }
            }

            if (graph_t1) {
                if (T == 1u) {
                    launch_m5_dsa_attn_t1_pos(*q_, q_ptr, kv,
                                              use_sparse ? d_idx_topk_ : nullptr,
                                              use_sparse ? d_idx_cnt_ : nullptr,
                                              d_gdp_o_, &d_step_ctrl_->pos, n_h, &dsa_split_scratch_);
                } else {
                    launch_m5_dsa_attn_multi_pos(*q_, q_ptr, kv,
                                                 use_sparse ? d_idx_topk_ : nullptr,
                                                 use_sparse ? d_idx_cnt_ : nullptr,
                                                 d_gdp_o_, &d_step_ctrl_->pos, T, n_h, hp.indexer_top_k,
                                                 &dsa_split_scratch_, q_str);
                }
            } else {
                launch_m5_dsa_attn(*q_, q_ptr, kv,
                                   use_sparse ? d_idx_topk_ : nullptr,
                                   use_sparse ? d_idx_cnt_ : nullptr,
                                   d_gdp_o_, pos0, T, n_h, hp.indexer_top_k, &dsa_split_scratch_, q_str);
            }
            launch_m5_linear_t(dl.wo, d_gdp_o_, d_attn_out_, T, D, n_h * hd, n_h * hd, D, false);
        }
    }

    void enqueue_dense_ffn(uint32_t il, uint32_t T, bool cvec_on, bool graph_t1) {
        const auto& hp = model_.hparams();
        const auto& dl = dev_layers_[il];
        const uint32_t D = hp.n_embd;
        const uint32_t n_ff = hp.n_ff_arr[il];
        launch_m5_hc_read_rmsnorm(*q_, d_streams_, dl.hc_ffn_read, dl.ffn_norm, d_cur_, T, D, hp.rms_eps);
        launch_m5_linear_t(dl.ffn_up, d_cur_, d_ffn_hid_, T, n_ff, D, D, n_ff, false);
        launch_m5_clamped_sqrelu(*q_, d_ffn_hid_, T * n_ff, hp.relu_clamp);
        launch_m5_linear_t(dl.ffn_down, d_ffn_hid_, d_ffn_out_, T, D, n_ff, n_ff, D, false);
        if (cvec_on && cvec_.apply_target == kCvecTargetBranchWrites) {
            if (graph_t1) {
                if (cvec_.ffn_active(il, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f)) {
                    launch_m5_cvec_apply_branch_ptr(*q_, d_ffn_out_, il, T, D, cvec_, /*is_ffn=*/true,
                                                    &d_step_ctrl_->cvec_s1);
                }
            } else if (cvec_.ffn_active(il, req_cvec_scale1_, req_cvec_scale2_, req_cvec_scale3_,
                                        req_cvec_scale4_, req_cvec_scale5_, req_cvec_scale6_)) {
                launch_m5_cvec_apply_branch(*q_, d_ffn_out_, il, T, D, cvec_, /*is_ffn=*/true,
                                            req_cvec_scale1_, req_cvec_scale2_, req_cvec_scale3_,
                                            req_cvec_scale4_, req_cvec_scale5_, req_cvec_scale6_);
            }
        }
        launch_m5_hc_write(*q_, d_streams_, dl.hc_ffn_mix, dl.hc_ffn_write, d_ffn_out_, T, D);
    }

    void enqueue_moe_shared_and_l1(uint32_t il, uint32_t T, uint32_t top_k_layer, bool dispatch_l1, bool graph_mode) {
        const auto& hp = model_.hparams();
        const auto& dl = dev_layers_[il];
        const uint32_t D = hp.n_embd;
        const uint32_t D_lat = hp.moe_latent_size;
        launch_m5_hc_read_rmsnorm(*q_, d_streams_, dl.hc_ffn_read, dl.ffn_norm, d_cur_, T, D, hp.rms_eps);
        launch_m5_linear_t(dl.ffn_up_shexp, d_cur_, d_ffn_hid_, T, moe_f_exp_, D, D, moe_f_exp_, false);
        launch_m5_clamped_sqrelu(*q_, d_ffn_hid_, T * moe_f_exp_, hp.relu_clamp);
        launch_m5_linear_t(dl.ffn_down_shexp, d_ffn_hid_, d_shared_out_, T, D, moe_f_exp_, moe_f_exp_, D, false);
        if (dispatch_l1) {
            if (d_l1_pool_) {
                launch_m5_l1_experts_fixed(*q_, d_l1_pool_, l1_slot_stride_,
                                           moe_up_row_bytes_, l1_down_offset_, moe_down_row_bytes_,
                                           d_l1_tasks_, T, top_k_layer,
                                           d_lat_in_, d_l1_hid_, d_l1_tout_, d_lat_out_,
                                           D_lat, moe_f_exp_, hp.relu_clamp);
            } else if (graph_mode) {
                float* dst = d_lat_out_;
                const size_t n_el = (size_t) T * D_lat;
                q_->submit([&](sycl::handler& h) {
                    h.parallel_for(sycl::range<1>(n_el), [=](sycl::id<1> idx) { dst[idx] = 0.0f; });
                });
            } else {
                q_->memset(d_lat_out_, 0, (size_t) T * D_lat * sizeof(float));
            }
        }
    }

    void enqueue_moe_routed_tail(uint32_t il, uint32_t T, bool cvec_on, bool graph_t1) {
        const auto& hp = model_.hparams();
        const auto& dl = dev_layers_[il];
        const uint32_t D = hp.n_embd;
        const uint32_t D_lat = hp.moe_latent_size;
        launch_m5_rmsnorm(*q_, d_lat_out_, dl.ffn_routed_norm, d_lat_norm_, T, D_lat, hp.rms_eps);
        launch_m5_linear_t(dl.ffn_latent_up, d_lat_norm_, d_shared_out_, T, D, D_lat, D_lat, D, true);
        if (cvec_on && cvec_.apply_target == kCvecTargetBranchWrites) {
            if (graph_t1) {
                if (cvec_.ffn_active(il, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f)) {
                    launch_m5_cvec_apply_branch_ptr(*q_, d_shared_out_, il, T, D, cvec_, /*is_ffn=*/true,
                                                    &d_step_ctrl_->cvec_s1);
                }
            } else if (cvec_.ffn_active(il, req_cvec_scale1_, req_cvec_scale2_, req_cvec_scale3_,
                                        req_cvec_scale4_, req_cvec_scale5_, req_cvec_scale6_)) {
                launch_m5_cvec_apply_branch(*q_, d_shared_out_, il, T, D, cvec_, /*is_ffn=*/true,
                                            req_cvec_scale1_, req_cvec_scale2_, req_cvec_scale3_,
                                            req_cvec_scale4_, req_cvec_scale5_, req_cvec_scale6_);
            }
        }
        launch_m5_hc_write(*q_, d_streams_, dl.hc_ffn_mix, dl.hc_ffn_write, d_shared_out_, T, D);
    }

    void enqueue_output_head(uint32_t T) {
        const auto& hp = model_.hparams();
        const uint32_t D = hp.n_embd;
        const float* last_stream = d_streams_ + (size_t) (T - 1u) * hp.n_stream * D;
        launch_m5_hc_read_rmsnorm(*q_, last_stream, d_hc_head_read_, d_output_norm_, d_cur_, 1u, D, hp.rms_eps);
        launch_m5_linear_t(d_output_, d_cur_, d_logits_, 1u, hp.vocab_size, D, D, hp.vocab_size, false);
    }

    void enqueue_output_head_multi(uint32_t T) {
        const auto& hp = model_.hparams();
        const uint32_t D = hp.n_embd;
        launch_m5_hc_read_rmsnorm(*q_, d_streams_, d_hc_head_read_, d_output_norm_, d_cur_, T, D, hp.rms_eps);
        launch_m5_linear_t(d_output_, d_cur_, d_verify_logits_, T, hp.vocab_size, D, D, hp.vocab_size, false);
    }

    void enqueue_verify_batch_argmax(uint32_t W) {
        if (W == 0u || !d_verify_logits_ || !d_verify_argmax_part_ || !h_pin_verify_argmax_) return;
        const uint32_t V = model_.hparams().vocab_size;
        constexpr uint32_t kParts = 64u;
        constexpr size_t wg1 = 256u;
        q_->submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm_val(sycl::range<1>(16u), h);
            sycl::local_accessor<int32_t, 1> sm_id(sycl::range<1>(16u), h);
            h.parallel_for(sycl::nd_range<1>((size_t) W * kParts * wg1, wg1),
                           detail_m5_verify::VerifyBatchArgmaxPartKernel{
                               d_verify_logits_, W, V, kParts, d_verify_argmax_part_, sm_val, sm_id});
        });
        constexpr size_t wg2 = 64u;
        q_->submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm_val(sycl::range<1>(4u), h);
            sycl::local_accessor<int32_t, 1> sm_id(sycl::range<1>(4u), h);
            h.parallel_for(sycl::nd_range<1>((size_t) W * wg2, wg2),
                           detail_m5_verify::VerifyBatchArgmaxFinalKernel{
                               d_verify_argmax_part_, W, kParts, h_pin_verify_argmax_, sm_val, sm_id});
        });
    }

    static std::string resolve_mtp_sidecar_path(const std::string& model_path, const std::string& mtp_arg) {
        if (mtp_arg.empty() || mtp_arg == "off" || mtp_arg == "none" || mtp_arg == "0") return "";
        namespace fs = std::filesystem;
        std::error_code ec;
        if (mtp_arg != "auto") {
            const fs::path p(reinterpret_cast<const char8_t*>(mtp_arg.c_str()));
            return fs::exists(p, ec) ? mtp_arg : "";
        }
        const fs::path mp(reinterpret_cast<const char8_t*>(model_path.c_str()));
        const fs::path dir = mp.parent_path();
        if (dir.empty()) return "";
        const fs::path exact = dir / "mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf";
        if (fs::exists(exact, ec) && fs::is_regular_file(exact, ec)) return exact.string();
        for (const auto& entry : fs::directory_iterator(dir, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            const std::string fn = entry.path().filename().string();
            if (fn.rfind("mtp-", 0) == 0 && fn.size() > 5u && fn.substr(fn.size() - 5u) == ".gguf") {
                return entry.path().string();
            }
        }
        return "";
    }

    inline const uint8_t* get_cold_expert_ptr(uint32_t il, uint32_t eid) const noexcept {
        const uint32_t n_exp = model_.hparams().n_expert;
        const size_t key = (size_t) il * n_exp + eid;
        if (key < dyn_cold_ptr_override_.size() && dyn_cold_ptr_override_[key] != nullptr) {
            return dyn_cold_ptr_override_[key];
        }
        if (key < cold_slot_table_.size()) {
            const int32_t cslot = cold_slot_table_[key];
            if (cslot >= 0 && h_cold_pool_.get() != nullptr) {
                return h_cold_pool_.get() + (size_t) cslot * l1_slot_stride_;
            }
        }
        return nullptr;
    }

    /// Stage M5-S1: Zero-Regraph dynamic L1 expert promotion.
    /// Executes strictly OUTSIDE Command Graph replay (after q_->wait()), updating `d_l1_pool_[slot]` and 2 int32s in
    /// `d_slot_table_` with ZERO pointer changes (0 Command Graph recaptures!) and protecting min_slots_per_moe_layer.
    void promote_cold_candidates_dynamic_l1(const std::vector<M5ExpertSlotId>& cands) {
        if (!cfg_.dynamic_l1 || cands.empty() || !d_l1_pool_ || !d_slot_table_ || !h_pin_dyn_stage_ || l1_slot_stride_ == 0u) {
            return;
        }
        const auto& hp = model_.hparams();
        const uint32_t n_exp = hp.n_expert;
        const uint32_t d_lat = hp.moe_latent_size;
        uint32_t swapped = 0u;

        for (const auto& cand : cands) {
            if (swapped >= cfg_.dynamic_l1_max_swaps) break;
            if (cand.layer >= hp.n_layer || cand.expert >= n_exp) continue;
            const size_t c_key = (size_t) cand.layer * n_exp + cand.expert;
            if (plan_.slot_table[c_key] >= 0) continue;  // already in L1
            if (dyn_cold_streak_[c_key] < cfg_.dynamic_l1_threshold) continue;
            const uint8_t* cand_aos = get_cold_expert_ptr(cand.layer, cand.expert);
            if (!cand_aos) continue;

            // Prefer already-backed-up cold victims (0 D2H cost!) in the same layer to avoid synchronous D2H stalls.
            int32_t best_slot = -1;
            uint32_t best_hot = 0xFFFFFFFFu;
            uint32_t best_score = 0xFFFFFFFFu;
            for (size_t s = 0; s < plan_.l1_slot_owners.size(); ++s) {
                const auto& own = plan_.l1_slot_owners[s];
                if (own.layer != cand.layer) continue;
                const size_t ok = (size_t) own.layer * n_exp + own.expert;
                const uint32_t h = dyn_l1_hotness_[ok];
                const bool needs_d2h = (cold_slot_table_[ok] < 0 && dyn_cold_ptr_override_[ok] == nullptr);
                const uint32_t sc = h + (needs_d2h ? 8u : 0u);
                if (sc < best_score) {
                    best_score = sc;
                    best_hot = h;
                    best_slot = (int32_t) s;
                    if (sc == 0u) break;
                }
            }
            if (best_slot < 0) {
                for (size_t s = 0; s < plan_.l1_slot_owners.size(); ++s) {
                    const auto& own = plan_.l1_slot_owners[s];
                    if (l1_layer_counts_[own.layer] <= cfg_.min_slots_per_moe_layer) continue;
                    const size_t ok = (size_t) own.layer * n_exp + own.expert;
                    const uint32_t h = dyn_l1_hotness_[ok];
                    const bool needs_d2h = (cold_slot_table_[ok] < 0 && dyn_cold_ptr_override_[ok] == nullptr);
                    const uint32_t sc = h + (needs_d2h ? 8u : 0u);
                    if (sc < best_score) {
                        best_score = sc;
                        best_hot = h;
                        best_slot = (int32_t) s;
                        if (sc == 0u) break;
                    }
                }
            }
            if (best_slot < 0) continue;

            const auto victim = plan_.l1_slot_owners[(size_t) best_slot];
            const size_t v_key = (size_t) victim.layer * n_exp + victim.expert;
            // Require candidate hotness strictly exceeds victim hotness + hysteresis margin to prevent thrashing
            const uint32_t hyst = (cfg_.dynamic_l1_threshold <= 2u) ? 1u : 12u;
            if (dyn_l1_hotness_[c_key] < best_hot + hyst) continue;

            // 1. If victim originated in initial L1 (no Host AoS copy yet), save it ONCE via D2H + SoA->AoS unpack
            if (cold_slot_table_[v_key] < 0 && dyn_cold_ptr_override_[v_key] == nullptr) {
                if (dyn_cold_arena_.size() >= 512u) continue;  // Cap host backup RAM (~1.7 GiB max)
                q_->memcpy(h_pin_dyn_stage_, d_l1_pool_ + (size_t) best_slot * l1_slot_stride_, l1_slot_stride_).wait();
                auto blob = std::make_unique<uint8_t[]>(l1_slot_stride_);
                m5_mxfp4_unpack_soa_to_aos(h_pin_dyn_stage_, blob.get(), moe_up_row_bytes_, moe_f_exp_, d_lat);
                m5_mxfp4_unpack_soa_to_aos(h_pin_dyn_stage_ + l1_down_offset_, blob.get() + l1_down_offset_,
                                           moe_down_row_bytes_, d_lat, moe_f_exp_);
                dyn_cold_ptr_override_[v_key] = blob.get();
                dyn_cold_arena_.push_back(std::move(blob));
            }

            // 2. Pack candidate AoS -> SoA into pinned buffer & upload to d_l1_pool_[best_slot]
            m5_mxfp4_pack_aos_to_soa(cand_aos, moe_up_row_bytes_, h_pin_dyn_stage_, moe_f_exp_, d_lat);
            m5_mxfp4_pack_aos_to_soa(cand_aos + l1_down_offset_, moe_down_row_bytes_,
                                     h_pin_dyn_stage_ + l1_down_offset_, d_lat, moe_f_exp_);
            q_->memcpy(d_l1_pool_ + (size_t) best_slot * l1_slot_stride_, h_pin_dyn_stage_, l1_slot_stride_);

            // 3. Atomically swap host & device slot tables (2 int32 updates, 0 Graph recaptures!)
            plan_.slot_table[v_key] = -1;
            plan_.slot_table[c_key] = best_slot;
            plan_.l1_slot_owners[(size_t) best_slot] = cand;
            if (victim.layer != cand.layer) {
                --l1_layer_counts_[victim.layer];
                ++l1_layer_counts_[cand.layer];
            }
            const int32_t neg_one = -1;
            q_->memcpy(d_slot_table_ + v_key, &neg_one, sizeof(int32_t));
            q_->memcpy(d_slot_table_ + c_key, &best_slot, sizeof(int32_t)).wait();

            dyn_cold_streak_[c_key] = 0u;
            dyn_l1_hotness_[c_key] += 4u;  // hysteresis against immediate re-eviction
            ++dyn_l1_total_swaps_;
            ++swapped;
        }
    }

    /// Phase M5-XT4: Post-verification committed-only routing observer for Verify Graph & Eager paths.
    /// Scans ONLY `0 .. n_committed * top_k_layer - 1` so rejected draft tokens never pollute L1 hotness/streaks
    /// or expert_freq_, and safely promotes hot cold experts at round end with zero Verify Graph stall.
    void observe_committed_verify_routing(uint32_t n_committed, bool used_verify_graph) {
        if (n_committed == 0u || moe_layer_indices_.empty()) return;
        const bool record_freq = !cfg_.dump_expert_freq_path.empty();
        const bool track_dyn_l1 = cfg_.dynamic_l1 && (d_l1_pool_ != nullptr) && (d_slot_table_ != nullptr);
        if (!record_freq && !track_dyn_l1) return;
        if (used_verify_graph && !h_pin_verify_sync_slots_) return;

        const auto& hp = model_.hparams();
        const uint32_t n_exp = hp.n_expert;
        const uint32_t n_moe = (uint32_t) moe_layer_indices_.size();
        std::vector<M5ExpertSlotId> dyn_cands;
        if (track_dyn_l1) dyn_cands.reserve(32u);

        for (uint32_t moe_ord = 0u; moe_ord < n_moe; ++moe_ord) {
            const uint32_t il = moe_layer_indices_[moe_ord];
            const uint32_t top_k_layer = hp.n_expert_used_arr[il];
            const uint32_t lim = (std::min)(n_committed * top_k_layer, kM5VerifyMaxTasks);
            const int32_t* ids = used_verify_graph
                ? h_pin_verify_sync_slots_[moe_ord].all_ids
                : ((moe_ord < h_eager_verify_route_ids_.size()) ? h_eager_verify_route_ids_[moe_ord].data() : nullptr);
            if (!ids) continue;
            const int32_t* lslots = plan_.slot_table.data() + (size_t) il * n_exp;
            for (uint32_t k = 0u; k < lim; ++k) {
                const int32_t eid = ids[k];
                if (eid < 0 || (uint32_t) eid >= n_exp) continue;
                const size_t key = (size_t) il * n_exp + (uint32_t) eid;
                if (record_freq) {
                    ++expert_freq_[key];
                    ++total_expert_selections_;
                }
                if (track_dyn_l1) {
                    ++dyn_l1_hotness_[key];
                    if (lslots[eid] < 0) {
                        ++dyn_cold_streak_[key];
                        if (dyn_cold_streak_[key] >= cfg_.dynamic_l1_threshold) {
                            dyn_cands.push_back(M5ExpertSlotId{il, (uint32_t) eid});
                        }
                    }
                }
            }
        }
        if (track_dyn_l1 && !dyn_cands.empty()) {
            promote_cold_candidates_dynamic_l1(dyn_cands);
        }
    }

    void run_cpu_cold_t1(uint32_t il, const int32_t* cold_ids, const float* cold_w, uint32_t n_cold,
                         const float* lat_in, float* lat_cold_out) {
        if (n_cold == 0u) return;
        const auto& hp = model_.hparams();
        const uint32_t D_lat = hp.moe_latent_size;
        const uint32_t n_exp = hp.n_expert;
        const uint32_t f_exp = moe_f_exp_;
        const size_t up_rb = moe_up_row_bytes_;
        const size_t dn_rb = moe_down_row_bytes_;
        const float cscale = hp.relu_clamp;
        const size_t c_dn_off = l1_down_offset_;
        const size_t n_tot = (size_t) D_lat;

        if (n_cold <= 2u && pool_.size() > 1) {
            std::memset(lat_cold_out, 0, n_tot * sizeof(float));
            // Stage M5-S1: Single-dispatch Fused Up + VecTanh(csrelu) + Down on 1-CCD physical cores (<= 8),
            // synchronized via lightweight in-spin atomic phase barrier (0 OS wakeups, 0 scalar std::tanh calls!).
            const int nw = pool_.decode_ccd_threads();
            const uint8_t* up_ptrs[2] = {nullptr, nullptr};
            const uint8_t* dn_ptrs[2] = {nullptr, nullptr};
            float wts[2] = {0.0f, 0.0f};
            uint32_t valid_n = 0u;
            for (uint32_t ci = 0; ci < n_cold; ++ci) {
                const int32_t eid = cold_ids[ci];
                if (eid < 0 || (uint32_t) eid >= n_exp) continue;
                const uint8_t* cbase = get_cold_expert_ptr(il, (uint32_t) eid);
                if (!cbase) continue;
                up_ptrs[valid_n] = cbase;
                dn_ptrs[valid_n] = cbase + c_dn_off;
                wts[valid_n] = cold_w[ci];
                ++valid_n;
            }
            if (valid_n == 0u) return;

            float* shid = h_shared_hid_.data();
            std::atomic<uint32_t> bar_cnt{0u};
            std::atomic<uint32_t> bar_sense{0u};
            pool_.run_sync_n(nw, [this, &bar_cnt, &bar_sense, up_ptrs, dn_ptrs, wts, valid_n, up_rb, dn_rb,
                                  lat_in, shid, lat_cold_out, D_lat, f_exp, cscale](int tid, int nt) {
                uint32_t local_sense = 0u;
                auto spin_barrier = [&]() noexcept {
                    const uint32_t next_sense = local_sense ^ 1u;
                    if (bar_cnt.fetch_add(1u, std::memory_order_acq_rel) + 1u == (uint32_t) nt) {
                        bar_cnt.store(0u, std::memory_order_relaxed);
                        bar_sense.store(next_sense, std::memory_order_release);
                    } else {
                        while (bar_sense.load(std::memory_order_acquire) != next_sense) {
                            M5CpuPool::cpu_pause();
                        }
                    }
                    local_sense = next_sense;
                };

                const uint32_t r0 = (uint32_t) ((uint64_t) tid * f_exp / (uint64_t) nt);
                const uint32_t r1 = (uint32_t) ((uint64_t) (tid + 1) * f_exp / (uint64_t) nt);
                const uint32_t d0 = (uint32_t) ((uint64_t) tid * D_lat / (uint64_t) nt);
                const uint32_t d1 = (uint32_t) ((uint64_t) (tid + 1) * D_lat / (uint64_t) nt);
                float* tmp = h_worker_accum_flat_.data() + (size_t) tid * worker_accum_stride_;

                for (uint32_t ci = 0; ci < valid_n; ++ci) {
                    archi_own::m5_cpu::m5_mxfp4_gemv_rows(up_ptrs[ci], up_rb, lat_in, shid, r0, r1, D_lat);
                    archi_own::m5_cpu::m5_csrelu_vec(shid + r0, r1 - r0, cscale);
                    spin_barrier();
                    const float wt = wts[ci];
                    if (ci == 0u) {
                        archi_own::m5_cpu::m5_mxfp4_gemv_rows(dn_ptrs[ci], dn_rb, shid, lat_cold_out, d0, d1, f_exp);
                        for (uint32_t d = d0; d < d1; ++d) lat_cold_out[d] *= wt;
                    } else {
                        archi_own::m5_cpu::m5_mxfp4_gemv_rows(dn_ptrs[ci], dn_rb, shid, tmp, d0, d1, f_exp);
                        for (uint32_t d = d0; d < d1; ++d) tmp[d] *= wt;
                        m5_vec_add_f32(lat_cold_out + d0, tmp + d0, d1 - d0);
                    }
                    if (ci + 1u < valid_n) spin_barrier();
                }
            });
        } else {
            const uint32_t nc = (std::min)(n_cold, kM5VerifyMaxTasks);
            const int active_w = (std::min)(pool_.decode_ccd_threads(), (int) nc);
            float* task_out_base = h_verify_cold_out_.data();
            pool_.run_sync_n(active_w, [this, il, c_dn_off, cold_ids, cold_w, nc, n_exp, lat_in, task_out_base, D_lat, f_exp, up_rb, dn_rb, cscale](int tid, int nt) {
                float* hid = h_worker_hid_flat_.data() + (size_t) tid * worker_hid_stride_;
                for (uint32_t idx = (uint32_t) tid; idx < nc; idx += (uint32_t) nt) {
                    const int32_t eid = cold_ids[idx];
                    float* dst = task_out_base + (size_t) idx * D_lat;
                    if (eid < 0 || (uint32_t) eid >= n_exp) {
                        std::memset(dst, 0, (size_t) D_lat * sizeof(float));
                        continue;
                    }
                    const uint8_t* cbase = get_cold_expert_ptr(il, (uint32_t) eid);
                    if (!cbase) {
                        std::memset(dst, 0, (size_t) D_lat * sizeof(float));
                        continue;
                    }
                    archi_own::m5_cpu::m5_mxfp4_expert_ffn(
                        cbase, up_rb,
                        cbase + c_dn_off, dn_rb,
                        lat_in,
                        hid, dst,
                        D_lat, f_exp, cold_w[idx], cscale, /*accumulate=*/false);
                }
            });
            // Strict Top-K order accumulation -> 0-ULP bit-identical to run_cpu_cold_verify!
            std::memset(lat_cold_out, 0, n_tot * sizeof(float));
            for (uint32_t idx = 0u; idx < nc; ++idx) {
                m5_vec_add_f32(lat_cold_out, task_out_base + (size_t) idx * D_lat, D_lat);
            }
        }
    }

    /// Stage B4: Expert-ID bucketed AVX-512 Batched Cold MoE with 0-ULP T=1-order reduction.
    /// Groups up to W*top_k cold tasks by unique `expert_id` on stack (< 0.3 us, 0 heap allocs), evaluates
    /// multi-token buckets via `m5_mxfp4_expert_ffn_batch` (1x MXFP4 decode in AVX-512 across all sharing tokens!),
    /// writes each task independently to `h_verify_cold_out_`, then sums in exact original `(t, k)` Top-K order
    /// to guarantee 0-ULP bit-identical floating-point accumulation vs T=1!
    void run_cpu_cold_verify(uint32_t il, M5VerifySyncSlot& slot, uint32_t W) {
        const auto& hp = model_.hparams();
        const uint32_t D_lat = hp.moe_latent_size;
        const uint32_t f_exp = moe_f_exp_;
        const uint32_t n_exp = hp.n_expert;
        const size_t up_rb = moe_up_row_bytes_;
        const size_t dn_rb = moe_down_row_bytes_;
        const size_t c_dn_off = l1_down_offset_;
        const float cscale = hp.relu_clamp;
        const uint32_t n_tot = W * D_lat;
        const uint32_t nc = (std::min)((uint32_t) slot.n_cold, kM5VerifyMaxTasks);

        std::memset(slot.lat_cold, 0, (size_t) n_tot * sizeof(float));
        if (nc == 0u) return;

        struct VerifyExpBucket {
            int32_t eid;
            uint8_t cnt;
            uint8_t toks[kM5VerifyGraphMaxW];
            uint8_t task_ids[kM5VerifyGraphMaxW];
            float ws[kM5VerifyGraphMaxW];
        };
        VerifyExpBucket buckets[kM5VerifyMaxTasks];
        uint32_t n_buckets = 0u;

        for (uint32_t i = 0u; i < nc; ++i) {
            const int32_t eid = slot.cold_ids[i];
            const uint32_t tok = slot.cold_tok[i];
            const float wt = slot.cold_w[i];
            if (eid < 0 || (uint32_t) eid >= n_exp || tok >= W) continue;
            uint32_t found = n_buckets;
            for (uint32_t b = 0u; b < n_buckets; ++b) {
                if (buckets[b].eid == eid) { found = b; break; }
            }
            if (found == n_buckets) {
                buckets[n_buckets].eid = eid;
                buckets[n_buckets].cnt = 1u;
                buckets[n_buckets].toks[0] = (uint8_t) tok;
                buckets[n_buckets].task_ids[0] = (uint8_t) i;
                buckets[n_buckets].ws[0] = wt;
                ++n_buckets;
            } else if (buckets[found].cnt < kM5VerifyGraphMaxW) {
                const uint8_t m = buckets[found].cnt++;
                buckets[found].toks[m] = (uint8_t) tok;
                buckets[found].task_ids[m] = (uint8_t) i;
                buckets[found].ws[m] = wt;
            }
        }
        if (n_buckets == 0u) return;

        if (n_buckets == 1u && buckets[0].cnt == 1u) {
            const uint32_t t = buckets[0].toks[0];
            run_cpu_cold_t1(il, &buckets[0].eid, &buckets[0].ws[0], 1u,
                            slot.lat_in + (size_t) t * D_lat,
                            slot.lat_cold + (size_t) t * D_lat);
            return;
        }

        const float* lat_in_base = slot.lat_in;
        float* task_out_base = h_verify_cold_out_.data();

        // Dispatch unique expert buckets across available CPU cores (1-CCD 8C preferred when n_buckets <= 8, up to 16C)
        // with zero inter-thread barriers and batched 1x MXFP4 weight streaming via m5_mxfp4_expert_ffn_batch!
        const int active_w = (std::max)(1, (std::min)(pool_.size(), (int) n_buckets));
        pool_.run_sync_n(active_w, [this, il, c_dn_off, &buckets, n_buckets, lat_in_base, task_out_base, D_lat, f_exp, up_rb, dn_rb, cscale](int tid, int nt) {
            float* hid = h_worker_hid_flat_.data() + (size_t) tid * worker_hid_stride_;
            for (uint32_t bi = (uint32_t) tid; bi < n_buckets; bi += (uint32_t) nt) {
                const auto& bk = buckets[bi];
                const uint8_t* cbase = get_cold_expert_ptr(il, (uint32_t) bk.eid);
                if (!cbase) {
                    for (uint8_t m = 0u; m < bk.cnt; ++m) {
                        std::memset(task_out_base + (size_t) bk.task_ids[m] * D_lat, 0, (size_t) D_lat * sizeof(float));
                    }
                    continue;
                }
                if (bk.cnt == 1u) {
                    archi_own::m5_cpu::m5_mxfp4_expert_ffn(
                        cbase, up_rb,
                        cbase + c_dn_off, dn_rb,
                        lat_in_base + (size_t) bk.toks[0] * D_lat,
                        hid, task_out_base + (size_t) bk.task_ids[0] * D_lat,
                        D_lat, f_exp, bk.ws[0], cscale, /*accumulate=*/false);
                } else {
                    const float* x_ptrs[kM5VerifyGraphMaxW];
                    float* o_ptrs[kM5VerifyGraphMaxW];
                    for (uint8_t m = 0u; m < bk.cnt; ++m) {
                        x_ptrs[m] = lat_in_base + (size_t) bk.toks[m] * D_lat;
                        o_ptrs[m] = task_out_base + (size_t) bk.task_ids[m] * D_lat;
                    }
                    archi_own::m5_cpu::m5_mxfp4_expert_ffn_batch(
                        cbase, up_rb,
                        cbase + c_dn_off, dn_rb,
                        x_ptrs, bk.ws, o_ptrs, hid, bk.cnt,
                        D_lat, f_exp, cscale, /*accumulate=*/false);
                }
            }
        });
        // Reduce task outputs into slot.lat_cold in exact original Top-K order (0-ULP identical to T=1!)
        for (uint32_t i = 0u; i < nc; ++i) {
            const int32_t eid = slot.cold_ids[i];
            const uint32_t tok = slot.cold_tok[i];
            if (eid < 0 || (uint32_t) eid >= n_exp || tok >= W) continue;
            m5_vec_add_f32(slot.lat_cold + (size_t) tok * D_lat,
                           task_out_base + (size_t) i * D_lat,
                           D_lat);
        }
    }

    /// Stage B4: Record Multi-Width (W in {2,3,4,5}) Doorbell Verify Executable SYCL Command Graph.
    /// Shares the single W_MAX=5 scratch set (0 B extra scratch VRAM), records exact GDP+Conv rollback ring
    /// snapshots, full CVec v4, and tail GPU BatchArgmaxKernel (20 B greedy D2H).
    bool record_verify_graph(uint32_t W, uint32_t g_idx, bool use_sparse, bool cvec_on) {
#if ARCHI_M5_HAS_SYCL_GRAPH
        if (W < 2u || W > kM5VerifyGraphMaxW || !h_pin_verify_sync_slots_ || !d_verify_logits_) return false;
        namespace sx = sycl::ext::oneapi::experimental;
        const auto& hp = model_.hparams();
        const uint32_t D = hp.n_embd;
        const uint32_t D_lat = hp.moe_latent_size;
        const uint32_t w_idx = W - 2u;
        bool recording = false;
        try {
            q_->wait();
            sx::command_graph<sx::graph_state::modifiable> graph(q_->get_context(), q_->get_device());
            graph.begin_recording(*q_);
            recording = true;

            launch_m5_init_streams(*q_, d_embd_, d_streams_, W, D);
            uint32_t moe_ord = 0u;
            for (uint32_t il = 0u; il < hp.n_layer; ++il) {
                const auto& dl = dev_layers_[il];
                const bool is_moe = (dl.kind == M5BlockKind::GdpMoe || dl.kind == M5BlockKind::DsaMoe);
                launch_m5_hc_read_rmsnorm(*q_, d_streams_, dl.hc_attn_read, dl.attn_norm, d_cur_, W, D, hp.rms_eps);

                uint32_t top_k_layer = 0u;
                if (is_moe) {
                    top_k_layer = hp.n_expert_used_arr[il];
                    const int32_t* d_lslots = d_slot_table_ ? (d_slot_table_ + (size_t) il * hp.n_expert) : nullptr;
                    launch_m5_hc_read_rmsnorm(*q_, d_streams_, dl.hc_moe_read, dl.ffn_pre_exp_norm, d_shortcut_, W, D, hp.rms_eps);
                    launch_m5_linear_t(dl.ffn_gate_inp, d_shortcut_, d_router_log_, W, hp.n_expert, D, D, hp.n_expert, false);
                    launch_m5_linear_t(dl.ffn_latent_down, d_shortcut_, d_lat_in_, W, D_lat, D, D, D_lat, false);
                    launch_m5_router_topk_doorbell_multi(
                        *q_, d_router_log_, dl.ffn_exp_probs_b, d_lslots,
                        d_lat_in_, d_l1_tasks_, d_l1_shared_,
                        &h_pin_verify_sync_slots_[moe_ord], &d_layer_n_cold_[moe_ord], &d_step_ctrl_->seq,
                        W, hp.n_expert, top_k_layer, D_lat,
                        hp.router_bias_on_logits, hp.expert_weights_norm, hp.expert_weights_scale);
                }

                enqueue_attention_subblock(il, W, 0u, use_sparse, /*graph_t1=*/true, /*record_verify_ring=*/true);
                if (cvec_on && cvec_.apply_target == kCvecTargetBranchWrites &&
                    cvec_.mixer_active(il, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f)) {
                    launch_m5_cvec_apply_branch_ptr(*q_, d_attn_out_, il, W, D, cvec_, /*is_ffn=*/false,
                                                    &d_step_ctrl_->cvec_s1);
                }
                launch_m5_hc_write(*q_, d_streams_, dl.hc_attn_mix, dl.hc_attn_write, d_attn_out_, W, D);

                if (dl.kind == M5BlockKind::GdpDense) {
                    enqueue_dense_ffn(il, W, cvec_on, /*graph_t1=*/true);
                } else if (is_moe) {
                    if (d_l1_pool_ && d_l1_shared_) {
                        // SharedFFN + Unique-L1-Slot Shared Multi-Token MXFP4 (loads each L1 expert ONCE across W tokens!)
                        enqueue_moe_shared_and_l1(il, W, top_k_layer, /*dispatch_l1=*/false, /*graph_mode=*/true);
                        launch_m5_l1_experts_shared_verify(*q_, d_l1_pool_, l1_slot_stride_,
                                                           l1_down_offset_, d_l1_tasks_, d_l1_shared_,
                                                           W, top_k_layer, d_lat_in_, d_l1_hid_, d_l1_tout_,
                                                           d_lat_out_, D_lat, moe_f_exp_, hp.relu_clamp);
                    } else {
                        enqueue_moe_shared_and_l1(il, W, top_k_layer, /*dispatch_l1=*/true, /*graph_mode=*/true);
                    }
                    launch_m5_wait_and_add_cold_multi(*q_, &h_pin_verify_sync_slots_[moe_ord], &d_layer_n_cold_[moe_ord],
                                                      &d_step_ctrl_->seq, d_lat_out_, W, D_lat);
                    enqueue_moe_routed_tail(il, W, cvec_on, /*graph_t1=*/true);
                    ++moe_ord;
                }

                if (cvec_on && cvec_.apply_target == kCvecTargetBlockEnd &&
                    cvec_.layer_active(il, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f)) {
                    launch_m5_cvec_apply_ptr(*q_, d_streams_, il, W, hp.n_stream, D, cvec_,
                                             &d_step_ctrl_->cvec_s1);
                }
            }
            enqueue_output_head_multi(W);
            enqueue_verify_batch_argmax(W);

            graph.end_recording(*q_);
            recording = false;
            verify_graphs_[w_idx][g_idx].emplace(graph.finalize());
            return true;
        } catch (...) {
            if (recording) {
                try {
                    sx::command_graph<sx::graph_state::modifiable> dummy(q_->get_context(), q_->get_device());
                    dummy.end_recording(*q_);
                } catch (...) {}
            }
            verify_graphs_[w_idx][g_idx].reset();
            return false;
        }
#else
        (void) W; (void) g_idx; (void) use_sparse; (void) cvec_on;
        return false;
#endif
    }

    bool try_forward_verify_graph(const int32_t* tokens, uint32_t W, uint32_t pos0,
                                  bool greedy_only,
                                  std::vector<int32_t>* out_greedy_ids,
                                  std::vector<float>* out_logits_all,
                                  uint64_t* out_l1_hits, uint64_t* out_cold_hits,
                                  bool& out_fatal_err, std::string& err) {
        out_fatal_err = false;
#if ARCHI_M5_HAS_SYCL_GRAPH
        if (W < 2u || W > kM5VerifyGraphMaxW || !h_pin_verify_sync_slots_) return false;
        const auto& hp = model_.hparams();
        const uint32_t D = hp.n_embd;
        const bool use_sparse = (pos0 + W > hp.indexer_top_k);
        const bool cvec_on = req_cvec_on_ && cvec_.loaded &&
                             (req_cvec_scale1_ != 0.0f || req_cvec_scale2_ != 0.0f ||
                              req_cvec_scale3_ != 0.0f || req_cvec_scale4_ != 0.0f ||
                              req_cvec_scale5_ != 0.0f || req_cvec_scale6_ != 0.0f);
        const uint32_t w_idx = W - 2u;
        const uint32_t g_idx = (use_sparse ? 2u : 0u) | (cvec_on ? 1u : 0u);
        if (!verify_graphs_[w_idx][g_idx].has_value()) {
            if (!record_verify_graph(W, g_idx, use_sparse, cvec_on)) {
                return false;
            }
        }

        lookup_token_embd_into(tokens, W, h_pin_embd_);
        ++decode_step_seq_;
        const uint32_t seq = decode_step_seq_;
        *h_pin_step_ctrl_ = M5StepCtrl{pos0, seq, req_cvec_scale1_, req_cvec_scale2_, req_cvec_scale3_,
                                       req_cvec_scale4_, req_cvec_scale5_, req_cvec_scale6_};

        q_->memcpy(d_embd_, h_pin_embd_, (size_t) W * D * sizeof(float));
        q_->memcpy(d_step_ctrl_, h_pin_step_ctrl_, sizeof(M5StepCtrl));
        q_->ext_oneapi_graph(*verify_graphs_[w_idx][g_idx]);

        const uint32_t n_moe = (uint32_t) moe_layer_indices_.size();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);

        {
            M5CpuPool::ScopedSpinEpoch spin_guard(pool_);
            for (uint32_t moe_ord = 0u; moe_ord < n_moe; ++moe_ord) {
                const uint32_t il = moe_layer_indices_[moe_ord];
                const uint32_t top_k_layer = hp.n_expert_used_arr[il];
                const uint32_t tot_k = W * top_k_layer;
                auto& slot = h_pin_verify_sync_slots_[moe_ord];

                uint32_t spin = 0u;
                while (true) {
                    std::atomic_thread_fence(std::memory_order_acquire);
                    const uint32_t rseq = *reinterpret_cast<const volatile uint32_t*>(&slot.route_seq);
                    if (rseq >= seq) break;
                    if ((++spin & 4095u) == 0u && std::chrono::steady_clock::now() >= deadline) {
                        try { q_->wait(); } catch (...) {}
                        err = "M5Engine: GPU->CPU doorbell timeout during Verify Graph (W=" +
                              std::to_string(W) + ") at layer " + std::to_string(il);
                        out_fatal_err = true;
                        return false;
                    }
#if defined(_M_X64) || defined(__x86_64__)
                    _mm_pause();
#else
                    std::this_thread::yield();
#endif
                }
                std::atomic_thread_fence(std::memory_order_acquire);
                const uint32_t nc = *reinterpret_cast<const volatile uint32_t*>(&slot.n_cold);

                // Phase M5-XT4: expert_freq_ and dynamic_l1 are recorded post-verification ONLY for committed tokens
                if (out_l1_hits) *out_l1_hits += (tot_k > nc) ? (tot_k - nc) : 0u;
                if (out_cold_hits) *out_cold_hits += nc;

                if (nc > 0u) {
                    run_cpu_cold_verify(il, slot, W);
                    std::atomic_thread_fence(std::memory_order_release);
                    *reinterpret_cast<volatile uint32_t*>(&slot.done_seq) = seq;
                    std::atomic_thread_fence(std::memory_order_release);
                }
            }
        }

        if (greedy_only && out_greedy_ids != nullptr && h_pin_verify_argmax_ != nullptr) {
            q_->wait();
            out_greedy_ids->assign(h_pin_verify_argmax_, h_pin_verify_argmax_ + W);
        } else if (out_logits_all != nullptr) {
            out_logits_all->resize((size_t) W * hp.vocab_size);
            q_->memcpy(out_logits_all->data(), d_verify_logits_, (size_t) W * hp.vocab_size * sizeof(float)).wait();
        } else {
            q_->wait();
        }
        beat_progress();
        return true;
#else
        (void) tokens; (void) W; (void) pos0; (void) greedy_only;
        (void) out_greedy_ids; (void) out_logits_all;
        (void) out_l1_hits; (void) out_cold_hits; (void) err;
        return false;
#endif
    }

    bool record_decode_graph(uint32_t g_idx, bool use_sparse, bool cvec_on) {
#if ARCHI_M5_HAS_SYCL_GRAPH
        namespace sx = sycl::ext::oneapi::experimental;
        const auto& hp = model_.hparams();
        const uint32_t D = hp.n_embd;
        const uint32_t D_lat = hp.moe_latent_size;
        bool recording = false;
        try {
            q_->wait();
            sx::command_graph<sx::graph_state::modifiable> graph(q_->get_context(), q_->get_device());
            graph.begin_recording(*q_);
            recording = true;

            launch_m5_init_streams(*q_, d_embd_, d_streams_, 1u, D);
            uint32_t moe_ord = 0u;
            for (uint32_t il = 0; il < hp.n_layer; ++il) {
                const auto& dl = dev_layers_[il];
                const bool is_moe = (dl.kind == M5BlockKind::GdpMoe || dl.kind == M5BlockKind::DsaMoe);
                launch_m5_hc_read_rmsnorm(*q_, d_streams_, dl.hc_attn_read, dl.attn_norm, d_cur_, 1u, D, hp.rms_eps);

                uint32_t top_k_layer = 0u;
                if (is_moe) {
                    top_k_layer = hp.n_expert_used_arr[il];
                    const int32_t* d_lslots = d_slot_table_ ? (d_slot_table_ + (size_t) il * hp.n_expert) : nullptr;
                    launch_m5_hc_read_rmsnorm(*q_, d_streams_, dl.hc_moe_read, dl.ffn_pre_exp_norm, d_shortcut_, 1u, D, hp.rms_eps);
                    launch_m5_linear_t(dl.ffn_gate_inp, d_shortcut_, d_router_log_, 1u, hp.n_expert, D, D, hp.n_expert, false);
                    launch_m5_linear_t(dl.ffn_latent_down, d_shortcut_, d_lat_in_, 1u, D_lat, D, D, D_lat, false);
                    launch_m5_router_topk_doorbell_t1(
                        *q_, d_router_log_, dl.ffn_exp_probs_b, d_lslots,
                        d_lat_in_, d_l1_tasks_,
                        &h_pin_sync_slots_[moe_ord], &d_layer_n_cold_[moe_ord], &d_step_ctrl_->seq,
                        hp.n_expert, top_k_layer, D_lat,
                        hp.router_bias_on_logits, hp.expert_weights_norm, hp.expert_weights_scale);
                }

                enqueue_attention_subblock(il, 1u, 0u, use_sparse, /*graph_t1=*/true);
                if (cvec_on && cvec_.apply_target == kCvecTargetBranchWrites &&
                    cvec_.mixer_active(il, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f)) {
                    launch_m5_cvec_apply_branch_ptr(*q_, d_attn_out_, il, 1u, D, cvec_, /*is_ffn=*/false,
                                                    &d_step_ctrl_->cvec_s1);
                }
                launch_m5_hc_write(*q_, d_streams_, dl.hc_attn_mix, dl.hc_attn_write, d_attn_out_, 1u, D);

                if (dl.kind == M5BlockKind::GdpDense) {
                    enqueue_dense_ffn(il, 1u, cvec_on, /*graph_t1=*/true);
                } else if (is_moe) {
                    enqueue_moe_shared_and_l1(il, 1u, top_k_layer, /*dispatch_l1=*/true, /*graph_mode=*/true);
                    launch_m5_wait_and_add_cold_t1(*q_, &h_pin_sync_slots_[moe_ord], &d_layer_n_cold_[moe_ord],
                                                   &d_step_ctrl_->seq, d_lat_out_, D_lat);
                    enqueue_moe_routed_tail(il, 1u, cvec_on, /*graph_t1=*/true);
                    ++moe_ord;
                }

                if (cvec_on && cvec_.apply_target == kCvecTargetBlockEnd &&
                    cvec_.layer_active(il, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f)) {
                    launch_m5_cvec_apply_ptr(*q_, d_streams_, il, 1u, hp.n_stream, D, cvec_,
                                             &d_step_ctrl_->cvec_s1);
                }
            }
            enqueue_output_head(1u);

            graph.end_recording(*q_);
            recording = false;
            decode_graphs_[g_idx].emplace(graph.finalize());
            return true;
        } catch (...) {
            if (recording) {
                try {
                    // Best-effort abandon recording state if throw occurred inside recording
                    sx::command_graph<sx::graph_state::modifiable> dummy(q_->get_context(), q_->get_device());
                    dummy.end_recording(*q_);
                } catch (...) {}
            }
            decode_graphs_[g_idx].reset();
            return false;
        }
#else
        (void) g_idx; (void) use_sparse; (void) cvec_on;
        return false;
#endif
    }

    bool try_forward_decode_t1_graph(int32_t token, uint32_t pos0, std::vector<float>* out_logits_last,
                                     uint64_t* out_l1_hits, uint64_t* out_cold_hits,
                                     bool& out_fatal_err, std::string& err) {
        out_fatal_err = false;
#if ARCHI_M5_HAS_SYCL_GRAPH
        const auto& hp = model_.hparams();
        const uint32_t D = hp.n_embd;
        const bool use_sparse = (pos0 + 1u > hp.indexer_top_k);
        const bool cvec_on = req_cvec_on_ && cvec_.loaded &&
                             (req_cvec_scale1_ != 0.0f || req_cvec_scale2_ != 0.0f ||
                              req_cvec_scale3_ != 0.0f || req_cvec_scale4_ != 0.0f ||
                              req_cvec_scale5_ != 0.0f || req_cvec_scale6_ != 0.0f);
        const uint32_t g_idx = (use_sparse ? 2u : 0u) | (cvec_on ? 1u : 0u);
        if (!decode_graphs_[g_idx].has_value()) {
            if (!record_decode_graph(g_idx, use_sparse, cvec_on)) {
                graph_ok_ = false;
                return false;
            }
        }

        lookup_token_embd_into(&token, 1u, h_pin_embd_);
        ++decode_step_seq_;
        const uint32_t seq = decode_step_seq_;
        *h_pin_step_ctrl_ = M5StepCtrl{pos0, seq, req_cvec_scale1_, req_cvec_scale2_, req_cvec_scale3_,
                                       req_cvec_scale4_, req_cvec_scale5_, req_cvec_scale6_};

        q_->memcpy(d_embd_, h_pin_embd_, (size_t) D * sizeof(float));
        q_->memcpy(d_step_ctrl_, h_pin_step_ctrl_, sizeof(M5StepCtrl));
        q_->ext_oneapi_graph(*decode_graphs_[g_idx]);

        const uint32_t n_moe = (uint32_t) moe_layer_indices_.size();
        const bool record_freq = !cfg_.dump_expert_freq_path.empty();
        const bool track_dyn_l1 = cfg_.dynamic_l1 && (d_l1_pool_ != nullptr) && (d_slot_table_ != nullptr);
        const uint32_t n_exp = hp.n_expert;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        std::vector<M5ExpertSlotId> dyn_cands;
        if (track_dyn_l1) dyn_cands.reserve(32u);

        {
            M5CpuPool::ScopedSpinEpoch spin_guard(pool_);
            for (uint32_t moe_ord = 0u; moe_ord < n_moe; ++moe_ord) {
                const uint32_t il = moe_layer_indices_[moe_ord];
                const uint32_t top_k_layer = hp.n_expert_used_arr[il];
                auto& slot = h_pin_sync_slots_[moe_ord];

                uint32_t spin = 0u;
                while (true) {
                    std::atomic_thread_fence(std::memory_order_acquire);
                    const uint32_t rseq = *reinterpret_cast<const volatile uint32_t*>(&slot.route_seq);
                    if (rseq >= seq) break;
                    if ((++spin & 4095u) == 0u && std::chrono::steady_clock::now() >= deadline) {
                        try { q_->wait(); } catch (...) {}
                        err = "M5Engine: GPU->CPU doorbell timeout during Command Graph decode at layer " +
                              std::to_string(il);
                        out_fatal_err = true;
                        return false;
                    }
#if defined(_M_X64) || defined(__x86_64__)
                    _mm_pause();
#else
                    std::this_thread::yield();
#endif
                }
                std::atomic_thread_fence(std::memory_order_acquire);
                const uint32_t nc = *reinterpret_cast<const volatile uint32_t*>(&slot.n_cold);

                if (record_freq || track_dyn_l1) {
                    for (uint32_t k = 0; k < top_k_layer; ++k) {
                        const int32_t eid = slot.all_ids[k];
                        if (eid >= 0 && (uint32_t) eid < n_exp) {
                            const size_t key = (size_t) il * n_exp + (uint32_t) eid;
                            if (record_freq) {
                                ++expert_freq_[key];
                                ++total_expert_selections_;
                            }
                            if (track_dyn_l1) {
                                ++dyn_l1_hotness_[key];
                                if (plan_.slot_table[key] < 0) {
                                    ++dyn_cold_streak_[key];
                                    if (dyn_cold_streak_[key] >= cfg_.dynamic_l1_threshold) {
                                        dyn_cands.push_back(M5ExpertSlotId{il, (uint32_t) eid});
                                    }
                                }
                            }
                        }
                    }
                }
                if (out_l1_hits) *out_l1_hits += (top_k_layer > nc) ? (top_k_layer - nc) : 0u;
                if (out_cold_hits) *out_cold_hits += nc;

                if (nc > 0u) {
                    run_cpu_cold_t1(il, slot.cold_ids, slot.cold_w, nc, slot.lat_in, slot.lat_cold);
                    std::atomic_thread_fence(std::memory_order_release);
                    *reinterpret_cast<volatile uint32_t*>(&slot.done_seq) = seq;
                    std::atomic_thread_fence(std::memory_order_release);
                }
            }
        }

        out_logits_last->resize(hp.vocab_size);
        q_->memcpy(out_logits_last->data(), d_logits_, (size_t) hp.vocab_size * sizeof(float)).wait();
        if (track_dyn_l1 && !dyn_cands.empty()) {
            promote_cold_candidates_dynamic_l1(dyn_cands);
        }
        beat_progress();
        return true;
#else
        (void) token; (void) pos0; (void) out_logits_last;
        (void) out_l1_hits; (void) out_cold_hits; (void) err;
        return false;
#endif
    }

    bool forward_chunk(const int32_t* tokens, uint32_t T, uint32_t pos0, bool compute_logits,
                       std::vector<float>* out_logits_last, M5TapSink* tap_sink,
                       uint64_t* out_l1_hits, uint64_t* out_cold_hits, std::string& err,
                       bool verify_multi_logits = false) {
        if (T == 1u && !verify_multi_logits && compute_logits && out_logits_last != nullptr && tap_sink == nullptr &&
            !cfg_.profile_stages && cfg_.use_graph && graph_ok_ && doorbell_ok_) {
            bool fatal_err = false;
            if (try_forward_decode_t1_graph(tokens[0], pos0, out_logits_last,
                                            out_l1_hits, out_cold_hits, fatal_err, err)) {
                return true;
            }
            if (fatal_err) return false;
        }

        const auto& hp = model_.hparams();
        const uint32_t D = hp.n_embd;
        const uint32_t D_lat = hp.moe_latent_size;
        const bool prof = cfg_.profile_stages;
        const bool is_dc = (T == 1u);
        // Phase M5-XT4: Do NOT pre-count verify_multi_logits tokens before acceptance; committed tokens are observed post-verify.
        const bool track_dyn_l1 = cfg_.dynamic_l1 && (T == 1u) && !verify_multi_logits && (d_l1_pool_ != nullptr) && (d_slot_table_ != nullptr);
        std::vector<M5ExpertSlotId> dyn_cands;
        if (track_dyn_l1) dyn_cands.reserve(32u);
        M5CpuPool::ScopedSpinEpoch spin_guard(pool_);
        auto sync_now_ms = [&]() -> double {
            q_->wait();
            return std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        };
        if (prof) {
            if (is_dc) ++stage_prof_.decode_calls;
            else { ++stage_prof_.prefill_calls; stage_prof_.prefill_tokens += T; }
        }
        double t_st = prof ? sync_now_ms() : 0.0;

        // 1. Lookup token_embd from Host RAM (BF16/F16/F32 -> FP32) and H2D
        lookup_token_embd_into(tokens, T, h_embd_.data());
        q_->memcpy(d_embd_, h_embd_.data(), (size_t) T * D * sizeof(float));
        launch_m5_init_streams(*q_, d_embd_, d_streams_, T, D);
        if (prof) {
            const double now = sync_now_ms();
            (is_dc ? stage_prof_.dc_embd_ms : stage_prof_.pf_embd_ms) += (now - t_st);
            t_st = now;
        }

        // 2. Trunk layer loop (blk.0..n_layer-1)
        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            const auto& dl = dev_layers_[il];
            const bool is_moe = (dl.kind == M5BlockKind::GdpMoe || dl.kind == M5BlockKind::DsaMoe);

            // 2a. Pre-Attention stream read
            launch_m5_hc_read_rmsnorm(*q_, d_streams_, dl.hc_attn_read, dl.attn_norm, d_cur_, T, D, hp.rms_eps);

            // 2b. Trap 3 (shortcut_moe_pos1): GPU Router Top-K + L1 direct dispatch with ZERO q_->wait()!
            //     Only compact Pinned USM (route_ids, route_w, lat_in) is copied asynchronously; GPU immediately
            //     continues queuing Attention (GDP/DSA) + Shared Expert + L1 Experts without waiting for CPU!
            sycl::event ev_route;
            uint32_t top_k_layer = 0u;
            if (is_moe) {
                top_k_layer = hp.n_expert_used_arr[il];
                const int32_t* d_lslots = d_slot_table_ ? (d_slot_table_ + (size_t) il * hp.n_expert) : nullptr;
                launch_m5_hc_read_rmsnorm(*q_, d_streams_, dl.hc_moe_read, dl.ffn_pre_exp_norm, d_shortcut_, T, D, hp.rms_eps);
                launch_m5_linear_t(dl.ffn_gate_inp, d_shortcut_, d_router_log_, T, hp.n_expert, D, D, hp.n_expert, false);
                launch_m5_linear_t(dl.ffn_latent_down, d_shortcut_, d_lat_in_, T, D_lat, D, D, D_lat, false);
                launch_m5_router_topk_dispatch(
                    *q_, d_router_log_, dl.ffn_exp_probs_b, d_lslots,
                    d_route_ids_, d_route_w_, d_l1_tasks_,
                    T, hp.n_expert, top_k_layer,
                    hp.router_bias_on_logits, hp.expert_weights_norm, hp.expert_weights_scale);

                // Async compact D2H to Pinned USM (no q_->wait()!)
                q_->memcpy(h_pin_route_ids_, d_route_ids_, (size_t) T * top_k_layer * sizeof(int32_t));
                q_->memcpy(h_pin_route_w_, d_route_w_, (size_t) T * top_k_layer * sizeof(float));
                ev_route = q_->memcpy(h_pin_lat_in_, d_lat_in_, (size_t) T * D_lat * sizeof(float));
                if (prof) {
                    const double now = sync_now_ms();
                    (is_dc ? stage_prof_.dc_router_ms : stage_prof_.pf_router_ms) += (now - t_st);
                    t_st = now;
                }
            }

            // 2c. GPU Attention (GDP 3-Householder OR DSA NoPE) — runs in parallel with CPU cold experts!
            const bool use_sparse = (pos0 + T > hp.indexer_top_k);
            enqueue_attention_subblock(il, T, pos0, use_sparse, /*graph_t1=*/false, /*record_verify_ring=*/verify_multi_logits);

            // 2d. Optional branch_writes Mixer projection + Write Attention update into 3-stream Wide Residual
            if (req_cvec_on_ && cvec_.apply_target == kCvecTargetBranchWrites &&
                cvec_.mixer_active(il, req_cvec_scale1_, req_cvec_scale2_, req_cvec_scale3_,
                                   req_cvec_scale4_, req_cvec_scale5_, req_cvec_scale6_)) {
                launch_m5_cvec_apply_branch(*q_, d_attn_out_, il, T, D, cvec_, /*is_ffn=*/false,
                                            req_cvec_scale1_, req_cvec_scale2_, req_cvec_scale3_,
                                            req_cvec_scale4_, req_cvec_scale5_, req_cvec_scale6_);
            }
            launch_m5_hc_write(*q_, d_streams_, dl.hc_attn_mix, dl.hc_attn_write, d_attn_out_, T, D);
            if (prof) {
                const double now = sync_now_ms();
                if (dl.kind != M5BlockKind::DsaMoe) {
                    (is_dc ? stage_prof_.dc_gdp_ms : stage_prof_.pf_gdp_ms) += (now - t_st);
                } else {
                    (is_dc ? stage_prof_.dc_dsa_ms : stage_prof_.pf_dsa_ms) += (now - t_st);
                }
                t_st = now;
            }

            // 2e. FFN / MoE sub-block (Trap 2: skipped for GdpOnly layers!)
            if (dl.kind == M5BlockKind::GdpDense) {
                enqueue_dense_ffn(il, T, req_cvec_on_, /*graph_t1=*/false);
                if (prof) {
                    const double now = sync_now_ms();
                    (is_dc ? stage_prof_.dc_dense_ms : stage_prof_.pf_dense_ms) += (now - t_st);
                    t_st = now;
                }
            } else if (is_moe) {
                // Stage M5-S2: Group L1 experts for ALL T >= 2 (verify W=2..6 AND prefill T>=16) so duplicate
                // expert selections across draft tokens share a single MXFP4 weight read from VRAM!
                const bool use_grouped_l1 = (T >= 2u);
                enqueue_moe_shared_and_l1(il, T, top_k_layer, /*dispatch_l1=*/!use_grouped_l1, /*graph_mode=*/false);
                if (prof) {
                    const double now = sync_now_ms();
                    (is_dc ? (use_grouped_l1 ? stage_prof_.dc_shared_ms : stage_prof_.dc_l1_ms)
                           : stage_prof_.pf_shared_ms) += (now - t_st);
                    t_st = now;
                }

                // Wait ONLY on the compact D2H event (while GPU is busy running Attention + Shared [+ L1])
                ev_route.wait();

                const int32_t* lslots = plan_.slot_table.data() + (size_t) il * hp.n_expert;
                const bool record_freq = !cfg_.dump_expert_freq_path.empty() && !verify_multi_logits;
                const uint32_t n_exp = hp.n_expert;

                if (T >= 2u) {
                    if (verify_multi_logits && il < moe_ord_of_layer_.size()) {
                        const int32_t mord = moe_ord_of_layer_[il];
                        if (mord >= 0 && (size_t) mord < h_eager_verify_route_ids_.size()) {
                            const uint32_t n_save = (std::min)(T * top_k_layer, kM5VerifyMaxTasks);
                            std::memcpy(h_eager_verify_route_ids_[(size_t) mord].data(), h_pin_route_ids_,
                                        (size_t) n_save * sizeof(int32_t));
                        }
                    }
                    // Build CSR buckets by expert_id (0..n_expert-1) in O(T * top_k + n_expert) time (~15 us at T=256!)
                    std::memset(h_exp_bucket_cnt_.data(), 0, (size_t) n_exp * sizeof(uint32_t));
                    for (uint32_t t = 0; t < T; ++t) {
                        for (uint32_t k = 0; k < top_k_layer; ++k) {
                            const int32_t eid = h_pin_route_ids_[(size_t) t * top_k_layer + k];
                            if (eid < 0 || (uint32_t) eid >= n_exp) continue;
                            ++h_exp_bucket_cnt_[(uint32_t) eid];
                            const size_t key = (size_t) il * n_exp + (uint32_t) eid;
                            if (record_freq) {
                                ++expert_freq_[key];
                                ++total_expert_selections_;
                            }
                            if (track_dyn_l1) {
                                ++dyn_l1_hotness_[key];
                            }
                            if (lslots[eid] >= 0) {
                                if (out_l1_hits) ++(*out_l1_hits);
                            } else {
                                if (out_cold_hits) ++(*out_cold_hits);
                                if (track_dyn_l1) {
                                    ++dyn_cold_streak_[key];
                                    if (dyn_cold_streak_[key] >= cfg_.dynamic_l1_threshold) {
                                        dyn_cands.push_back(M5ExpertSlotId{il, (uint32_t) eid});
                                    }
                                }
                            }
                        }
                    }
                    uint32_t running = 0u;
                    for (uint32_t e = 0; e < n_exp; ++e) {
                        h_exp_bucket_off_[e] = running;
                        h_exp_bucket_cur_[e] = running;
                        running += h_exp_bucket_cnt_[e];
                    }
                    h_exp_bucket_off_[n_exp] = running;
                    for (uint32_t t = 0; t < T; ++t) {
                        for (uint32_t k = 0; k < top_k_layer; ++k) {
                            const size_t ti = (size_t) t * top_k_layer + k;
                            const int32_t eid = h_pin_route_ids_[ti];
                            if (eid < 0 || (uint32_t) eid >= n_exp) continue;
                            const uint32_t dst_p = h_exp_bucket_cur_[(uint32_t) eid]++;
                            h_exp_bucket_tok_[dst_p] = t;
                            h_exp_bucket_task_[dst_p] = (uint32_t) ti;
                            h_exp_bucket_w_[dst_p] = h_pin_route_w_[ti];
                        }
                    }

                    bool csr_uploaded = false;
                    // Grouped L1 dispatch for T >= 2 (small-batch Verify W=2..6 shares expert reads in FP32; Prefill T>=16 uses XMX tiles)
                    if (use_grouped_l1) {
                        const bool use_l1_xmx = (T >= 16u) && xmx_enabled_ && ((D_lat & 31u) == 0u) && ((moe_f_exp_ & 31u) == 0u);
                        uint32_t n_xmx_tiles = 0u;
                        uint32_t n_groups = 0u;
                        if (d_l1_pool_) {
                            for (uint32_t e = 0; e < n_exp; ++e) {
                                const int32_t slot = lslots[e];
                                if (slot < 0) continue;
                                const uint32_t beg = h_exp_bucket_off_[e];
                                const uint32_t end = h_exp_bucket_off_[e + 1u];
                                uint32_t p = beg;
                                if (use_l1_xmx) {
                                    while (end - p >= 4u) {
                                        const uint32_t take = (end - p >= 32u) ? 32u : (end - p);
                                        h_pin_l1_xmx_tiles_[n_xmx_tiles++] = M5L1XmxTile{(uint32_t) slot, p, take};
                                        p += take;
                                    }
                                }
                                for (; p < end; p += 8u) {
                                    M5L1Group& g = h_pin_l1_groups_[n_groups++];
                                    g.l1_slot = (uint32_t) slot;
                                    const uint32_t cnt = (end - p >= 8u) ? 8u : (end - p);
                                    g.count = cnt;
                                    for (uint32_t c = 0; c < cnt; ++c) {
                                        g.tok_idx[c] = h_exp_bucket_tok_[p + c];
                                        g.task_idx[c] = h_exp_bucket_task_[p + c];
                                        g.weight[c] = h_exp_bucket_w_[p + c];
                                    }
                                }
                            }
                        }
                        if (n_xmx_tiles > 0u) {
                            std::memcpy(h_pin_l1_csr_tok_, h_exp_bucket_tok_.data(), (size_t) running * sizeof(uint32_t));
                            std::memcpy(h_pin_l1_csr_task_, h_exp_bucket_task_.data(), (size_t) running * sizeof(uint32_t));
                            std::memcpy(h_pin_l1_csr_w_, h_exp_bucket_w_.data(), (size_t) running * sizeof(float));
                            q_->memcpy(d_l1_xmx_tiles_, h_pin_l1_xmx_tiles_, (size_t) n_xmx_tiles * sizeof(M5L1XmxTile));
                            q_->memcpy(d_l1_csr_tok_, h_pin_l1_csr_tok_, (size_t) running * sizeof(uint32_t));
                            q_->memcpy(d_l1_csr_task_, h_pin_l1_csr_task_, (size_t) running * sizeof(uint32_t));
                            q_->memcpy(d_l1_csr_w_, h_pin_l1_csr_w_, (size_t) running * sizeof(float));
                            csr_uploaded = true;
                        }
                        if (n_groups > 0u) {
                            q_->memcpy(d_l1_groups_, h_pin_l1_groups_, (size_t) n_groups * sizeof(M5L1Group));
                        }
                        if (n_xmx_tiles > 0u) {
                            launch_m5_l1_experts_grouped_xmx(*q_, d_l1_pool_, l1_slot_stride_,
                                                             moe_up_row_bytes_, l1_down_offset_, moe_down_row_bytes_,
                                                             d_l1_xmx_tiles_, n_xmx_tiles,
                                                             d_l1_csr_tok_, d_l1_csr_task_, d_l1_csr_w_,
                                                             d_l1_groups_, n_groups,
                                                             d_l1_tasks_, T, top_k_layer,
                                                             d_lat_in_, d_l1_hid_, d_l1_tout_, d_lat_out_,
                                                             D_lat, moe_f_exp_, hp.relu_clamp);
                        } else {
                            launch_m5_l1_experts_grouped(*q_, d_l1_pool_, l1_slot_stride_,
                                                         moe_up_row_bytes_, l1_down_offset_, moe_down_row_bytes_,
                                                         d_l1_groups_, n_groups,
                                                         d_l1_tasks_, T, top_k_layer,
                                                         d_lat_in_, d_l1_hid_, d_l1_tout_, d_lat_out_,
                                                         D_lat, moe_f_exp_, hp.relu_clamp);
                        }
                        if (prof) {
                            const double now = sync_now_ms();
                            (is_dc ? stage_prof_.dc_l1_ms : stage_prof_.pf_l1_ms) += (now - t_st);
                            t_st = now;
                        }
                    }

                    // Stage M5-S4: For Prefill (T >= 64), partition Cold experts into frequent (count >= 8 -> GPU 64 MiB
                    // XMX staging ring) and sparse tail (count < 8 -> Stage S1 fast CPU AVX-512/AVX2 pool).
                    const bool allow_cold_gpu_stage =
                        cfg_.prefill_cold_stage && (T >= 64u) && xmx_enabled_ &&
                        (d_prefill_cold_stage_ != nullptr) && (prefill_cold_stage_slots_ > 0u) &&
                        ((D_lat & 31u) == 0u) && ((moe_f_exp_ & 31u) == 0u);
                    h_cold_bucket_eids_.clear();
                    std::vector<uint32_t> gpu_stage_eids;
                    if (allow_cold_gpu_stage) gpu_stage_eids.reserve(64u);
                    for (uint32_t e = 0; e < n_exp; ++e) {
                        if (lslots[e] < 0 && h_exp_bucket_cnt_[e] > 0u) {
                            if (allow_cold_gpu_stage && h_exp_bucket_cnt_[e] >= cfg_.prefill_cold_stage_min_toks &&
                                get_cold_expert_ptr(il, e) != nullptr) {
                                gpu_stage_eids.push_back(e);
                            } else {
                                h_cold_bucket_eids_.push_back(e);
                            }
                        }
                    }

                    // Execute Stage M5-S4 GPU-staged Cold experts in waves of `prefill_cold_stage_slots_` (<= 19)
                    if (!gpu_stage_eids.empty()) {
                        if (!csr_uploaded && running > 0u) {
                            std::memcpy(h_pin_l1_csr_tok_, h_exp_bucket_tok_.data(), (size_t) running * sizeof(uint32_t));
                            std::memcpy(h_pin_l1_csr_task_, h_exp_bucket_task_.data(), (size_t) running * sizeof(uint32_t));
                            std::memcpy(h_pin_l1_csr_w_, h_exp_bucket_w_.data(), (size_t) running * sizeof(float));
                            q_->memcpy(d_l1_csr_tok_, h_pin_l1_csr_tok_, (size_t) running * sizeof(uint32_t));
                            q_->memcpy(d_l1_csr_task_, h_pin_l1_csr_task_, (size_t) running * sizeof(uint32_t));
                            q_->memcpy(d_l1_csr_w_, h_pin_l1_csr_w_, (size_t) running * sizeof(float));
                            csr_uploaded = true;
                        }
                        const size_t n_tasks_layer = (size_t) T * top_k_layer;
                        for (size_t w0 = 0; w0 < gpu_stage_eids.size(); w0 += prefill_cold_stage_slots_) {
                            const uint32_t wave_n = (uint32_t) (std::min)((size_t) prefill_cold_stage_slots_,
                                                                          gpu_stage_eids.size() - w0);
                            // Wait before overwriting pinned staging buffer if previous wave is still transferring
                            if (w0 > 0u) q_->wait();

                            // Parallel AoS -> SoA pack into pinned staging buffer (overlaps with L1 GPU work on w0 == 0!)
                            const int pack_w = (std::min)(pool_.size(), (int) wave_n);
                            pool_.run_sync_n(pack_w, [this, &gpu_stage_eids, il, w0, wave_n, D_lat](int tid, int nt) {
                                for (uint32_t s = (uint32_t) tid; s < wave_n; s += (uint32_t) nt) {
                                    const uint32_t eid = gpu_stage_eids[w0 + s];
                                    const uint8_t* src = get_cold_expert_ptr(il, eid);
                                    uint8_t* dst = h_pin_prefill_cold_stage_ + (size_t) s * l1_slot_stride_;
                                    m5_mxfp4_pack_aos_to_soa(src, moe_up_row_bytes_, dst, moe_f_exp_, D_lat);
                                    m5_mxfp4_pack_aos_to_soa(src + l1_down_offset_, moe_down_row_bytes_,
                                                             dst + l1_down_offset_, D_lat, moe_f_exp_);
                                }
                            });
                            // Ensure prior L1 kernel finished reading shared pinned tile/group buffers before overwriting
                            if (w0 == 0u) q_->wait();

                            // Build wave-local task descriptors & XMX tiles (count >= 8 -> all XMX tiles + small tail)
                            for (size_t ti = 0; ti < n_tasks_layer; ++ti) {
                                h_pin_stage_tasks_[ti] = M5L1Task{0u, kM5ColdSlotSentinel, 0.0f};
                            }
                            uint32_t n_xmx = 0u, n_grp = 0u;
                            for (uint32_t s = 0u; s < wave_n; ++s) {
                                const uint32_t eid = gpu_stage_eids[w0 + s];
                                const uint32_t beg = h_exp_bucket_off_[eid];
                                const uint32_t end = h_exp_bucket_off_[eid + 1u];
                                for (uint32_t p = beg; p < end; ++p) {
                                    const uint32_t tidx = h_exp_bucket_task_[p];
                                    h_pin_stage_tasks_[tidx] = M5L1Task{h_exp_bucket_tok_[p], s, h_exp_bucket_w_[p]};
                                }
                                uint32_t p = beg;
                                while (end - p >= 4u) {
                                    const uint32_t take = (end - p >= 32u) ? 32u : (end - p);
                                    h_pin_l1_xmx_tiles_[n_xmx++] = M5L1XmxTile{s, p, take};
                                    p += take;
                                }
                                for (; p < end; p += 8u) {
                                    M5L1Group& g = h_pin_l1_groups_[n_grp++];
                                    g.l1_slot = s;
                                    const uint32_t cnt = (end - p >= 8u) ? 8u : (end - p);
                                    g.count = cnt;
                                    for (uint32_t c = 0; c < cnt; ++c) {
                                        g.tok_idx[c] = h_exp_bucket_tok_[p + c];
                                        g.task_idx[c] = h_exp_bucket_task_[p + c];
                                        g.weight[c] = h_exp_bucket_w_[p + c];
                                    }
                                }
                            }
                            q_->memcpy(d_prefill_cold_stage_, h_pin_prefill_cold_stage_, (size_t) wave_n * l1_slot_stride_);
                            q_->memcpy(d_stage_tasks_, h_pin_stage_tasks_, n_tasks_layer * sizeof(M5L1Task));
                            if (n_xmx > 0u) q_->memcpy(d_l1_xmx_tiles_, h_pin_l1_xmx_tiles_, (size_t) n_xmx * sizeof(M5L1XmxTile));
                            if (n_grp > 0u) q_->memcpy(d_l1_groups_, h_pin_l1_groups_, (size_t) n_grp * sizeof(M5L1Group));
                            launch_m5_l1_experts_grouped_xmx(*q_, d_prefill_cold_stage_, l1_slot_stride_,
                                                             moe_up_row_bytes_, l1_down_offset_, moe_down_row_bytes_,
                                                             d_l1_xmx_tiles_, n_xmx,
                                                             d_l1_csr_tok_, d_l1_csr_task_, d_l1_csr_w_,
                                                             d_l1_groups_, n_grp,
                                                             d_stage_tasks_, T, top_k_layer,
                                                             d_lat_in_, d_l1_hid_, d_l1_tout_, d_lat_cold_,
                                                             D_lat, moe_f_exp_, hp.relu_clamp);
                            launch_m5_add(*q_, d_lat_out_, d_lat_cold_, T * D_lat);
                            prefill_cold_staged_experts_ += wave_n;
                        }
                    }

                    if (!h_cold_bucket_eids_.empty()) {
                        const uint32_t f_exp = moe_f_exp_;
                        const size_t up_rb = moe_up_row_bytes_;
                        const size_t dn_rb = moe_down_row_bytes_;
                        const float cscale = hp.relu_clamp;
                        const size_t c_dn_off = l1_down_offset_;
                        const size_t n_tot = (size_t) T * D_lat;

                        if (verify_multi_logits && T <= kVerifyMaxW) {
                            // Speculative verify path (W <= 6): evaluate each token's Cold experts in exact router top_k
                            // order with single-token AVX-512/AVX2 kernel (0-ULP bit-identical to T==1 Doorbell Graph!).
                            std::memset(h_pin_lat_cold_, 0, n_tot * sizeof(float));
                            const int active_w = (std::min)(pool_.decode_ccd_threads(), (int) T);
                            pool_.run_sync_n(active_w, [this, il, T, top_k_layer, lslots, c_dn_off, D_lat, f_exp, up_rb, dn_rb, cscale](int tid, int nt) {
                                float* hid = h_worker_hid_flat_.data() + (size_t) tid * worker_hid_stride_;
                                for (uint32_t t = (uint32_t) tid; t < T; t += (uint32_t) nt) {
                                    const float* xt = h_pin_lat_in_ + (size_t) t * D_lat;
                                    float* yt = h_pin_lat_cold_ + (size_t) t * D_lat;
                                    for (uint32_t k = 0; k < top_k_layer; ++k) {
                                        const int32_t eid = h_pin_route_ids_[(size_t) t * top_k_layer + k];
                                        const float w = h_pin_route_w_[(size_t) t * top_k_layer + k];
                                        if (eid < 0 || lslots[(uint32_t) eid] >= 0) continue;
                                        const uint8_t* cbase = get_cold_expert_ptr(il, (uint32_t) eid);
                                        if (!cbase) continue;
                                        archi_own::m5_cpu::m5_mxfp4_expert_ffn(
                                            cbase, up_rb, cbase + c_dn_off, dn_rb,
                                            xt, hid, yt, D_lat, f_exp, w, cscale, /*accumulate=*/true);
                                    }
                                }
                            });
                        } else {
                            const uint32_t n_buckets = (uint32_t) h_cold_bucket_eids_.size();
                            const int max_pool = (T <= kVerifyMaxW) ? pool_.decode_ccd_threads() : pool_.size();
                            const int active_w = (std::min)(max_pool, (int) n_buckets);

                            // Deterministic static round-robin assignment across buckets guarantees 0-ULP bit-identical
                            // FP32 reduction order across runs (e.g., ControlVector OFF == baseline on 16-core Zen 5).
                            pool_.run_sync_n(active_w, [this, il, c_dn_off, n_buckets, D_lat, f_exp, up_rb, dn_rb, cscale, n_tot](int tid, int nt) {
                                float* local_out = h_worker_accum_flat_.data() + (size_t) tid * worker_accum_stride_;
                                std::memset(local_out, 0, n_tot * sizeof(float));
                                float* hid = h_worker_hid_flat_.data() + (size_t) tid * worker_hid_stride_;
                                const float* xp_buf[kMaxChunkT];
                                float* op_buf[kMaxChunkT];
                                for (uint32_t bi = (uint32_t) tid; bi < n_buckets; bi += (uint32_t) nt) {
                                    const uint32_t eid = h_cold_bucket_eids_[bi];
                                    const uint8_t* cbase = get_cold_expert_ptr(il, eid);
                                    if (!cbase) continue;
                                    const uint32_t beg = h_exp_bucket_off_[eid];
                                    const uint32_t end = h_exp_bucket_off_[eid + 1u];
                                    const uint32_t M_e = end - beg;
                                    for (uint32_t m = 0; m < M_e; ++m) {
                                        const uint32_t tok = h_exp_bucket_tok_[beg + m];
                                        xp_buf[m] = h_pin_lat_in_ + (size_t) tok * D_lat;
                                        op_buf[m] = local_out + (size_t) tok * D_lat;
                                    }
                                    archi_own::m5_cpu::m5_mxfp4_expert_ffn_batch(
                                        cbase, up_rb,
                                        cbase + c_dn_off, dn_rb,
                                        xp_buf, h_exp_bucket_w_.data() + beg, op_buf,
                                        hid, M_e, D_lat, f_exp, cscale, /*accumulate=*/true);
                                }
                            });
                            std::memcpy(h_pin_lat_cold_, h_worker_accum_flat_.data(), n_tot * sizeof(float));
                            for (int wi = 1; wi < active_w; ++wi) {
                                m5_vec_add_f32(h_pin_lat_cold_,
                                               h_worker_accum_flat_.data() + (size_t) wi * worker_accum_stride_,
                                               n_tot);
                            }
                        }
                        q_->memcpy(d_lat_cold_, h_pin_lat_cold_, n_tot * sizeof(float));
                        launch_m5_add(*q_, d_lat_out_, d_lat_cold_, (uint32_t) n_tot);
                    }
                    if (prof) {
                        const double now = sync_now_ms();
                        (is_dc ? stage_prof_.dc_cold_ms : stage_prof_.pf_cold_ms) += (now - t_st);
                        t_st = now;
                    }
                } else {
                    // T == 1 Decode fast path (zero bucket overhead + shared run_cpu_cold_t1)
                    int32_t cold_ids[16];
                    float cold_w[16];
                    uint32_t n_cold = 0u;
                    for (uint32_t k = 0; k < top_k_layer; ++k) {
                        const int32_t eid = h_pin_route_ids_[k];
                        const float w = h_pin_route_w_[k];
                        if (eid < 0) continue;
                        const size_t key = (size_t) il * n_exp + (uint32_t) eid;
                        if (record_freq) {
                            ++expert_freq_[key];
                            ++total_expert_selections_;
                        }
                        if (track_dyn_l1) ++dyn_l1_hotness_[key];
                        if (lslots[eid] >= 0) {
                            if (out_l1_hits) ++(*out_l1_hits);
                        } else {
                            if (n_cold < 16u) {
                                cold_ids[n_cold] = eid;
                                cold_w[n_cold] = w;
                                ++n_cold;
                            }
                            if (out_cold_hits) ++(*out_cold_hits);
                            if (track_dyn_l1) {
                                ++dyn_cold_streak_[key];
                                if (dyn_cold_streak_[key] >= cfg_.dynamic_l1_threshold) {
                                    dyn_cands.push_back(M5ExpertSlotId{il, (uint32_t) eid});
                                }
                            }
                        }
                    }

                    if (n_cold > 0u) {
                        run_cpu_cold_t1(il, cold_ids, cold_w, n_cold, h_pin_lat_in_, h_pin_lat_cold_);
                        q_->memcpy(d_lat_cold_, h_pin_lat_cold_, (size_t) D_lat * sizeof(float));
                        launch_m5_add(*q_, d_lat_out_, d_lat_cold_, D_lat);
                    }
                    if (prof) {
                        const double now = sync_now_ms();
                        (is_dc ? stage_prof_.dc_cold_ms : stage_prof_.pf_cold_ms) += (now - t_st);
                        t_st = now;
                    }
                }

                // Routed RMSNorm -> latent_up (accumulate directly onto d_shared_out_) -> [branch_writes FFN CVec] -> hc_ffn_write
                enqueue_moe_routed_tail(il, T, req_cvec_on_, /*graph_t1=*/false);
                if (prof) {
                    const double now = sync_now_ms();
                    (is_dc ? stage_prof_.dc_tail_ms : stage_prof_.pf_tail_ms) += (now - t_st);
                    t_st = now;
                }
            }

            // 2f. Block-end `l_out` hook (ALL 40 trunk layers including GdpOnly!)
            if (tap_sink != nullptr && tap_sink->armed) {
                float* dst = tap_sink->layer_dst(il);
                if (dst != nullptr) {
                    const size_t last_off = (size_t) (T - 1u) * hp.n_stream * D;
                    q_->memcpy(dst, d_streams_ + last_off, (size_t) hp.n_stream * D * sizeof(float)).wait();
                }
            }
            if (req_cvec_on_ && cvec_.apply_target == kCvecTargetBlockEnd &&
                cvec_.layer_active(il, req_cvec_scale1_, req_cvec_scale2_, req_cvec_scale3_,
                                   req_cvec_scale4_, req_cvec_scale5_, req_cvec_scale6_)) {
                launch_m5_cvec_apply(*q_, d_streams_, il, T, hp.n_stream, D, cvec_,
                                     req_cvec_scale1_, req_cvec_scale2_, req_cvec_scale3_,
                                     req_cvec_scale4_, req_cvec_scale5_, req_cvec_scale6_);
                if (prof) {
                    const double now = sync_now_ms();
                    (is_dc ? stage_prof_.dc_cvec_ms : stage_prof_.pf_cvec_ms) += (now - t_st);
                    t_st = now;
                }
            }
        }

        // 3. Final output head (last token only, or all T tokens in verify_multi_logits mode)
        if (compute_logits && (out_logits_last != nullptr || (verify_multi_logits && d_verify_logits_ != nullptr))) {
            if (verify_multi_logits && d_verify_logits_ != nullptr && T <= kVerifyMaxW) {
                enqueue_output_head_multi(T);
                if (out_logits_last != nullptr) {
                    out_logits_last->resize((size_t) T * hp.vocab_size);
                    q_->memcpy(out_logits_last->data(), d_verify_logits_, (size_t) T * hp.vocab_size * sizeof(float)).wait();
                }
            } else if (out_logits_last != nullptr) {
                enqueue_output_head(T);
                out_logits_last->resize(hp.vocab_size);
                q_->memcpy(out_logits_last->data(), d_logits_, (size_t) hp.vocab_size * sizeof(float)).wait();
            }
            if (prof) {
                const double now = sync_now_ms();
                (is_dc ? stage_prof_.dc_head_ms : stage_prof_.pf_head_ms) += (now - t_st);
            }
        } else {
            q_->wait();
        }
        if (track_dyn_l1 && !dyn_cands.empty()) {
            promote_cold_candidates_dynamic_l1(dyn_cands);
        }
        beat_progress();
        (void) err;
        return true;
    }

    bool save_turn_checkpoint() {
        if (!q_ || turn_checkpoints_.empty() || cur_pos_ == 0u) return false;
        const auto& hp = model_.hparams();
        size_t slot = 0u;
        bool found = false;
        for (size_t i = 0; i < turn_checkpoints_.size(); ++i) {
            const auto& cp = turn_checkpoints_[i];
            if (cp.valid && cp.pos == (int32_t) cur_pos_ &&
                turn_checkpoint_cvec_matches(cp.cvec_on, cp.cvec_mode, cp.cvec_scale1, cp.cvec_scale2,
                                             req_cvec_on_, cvec_.mode, req_cvec_scale1_, req_cvec_scale2_,
                                             cp.cvec_apply_target, cvec_.apply_target,
                                             cp.cvec_epoch, cvec_epoch_,
                                             cp.cvec_scale3, req_cvec_scale3_,
                                             cp.cvec_scale4, req_cvec_scale4_,
                                             cp.cvec_scale5, req_cvec_scale5_,
                                             cp.cvec_scale6, req_cvec_scale6_)) {
                slot = i; found = true; break;
            }
        }
        if (!found) {
            for (size_t i = 0; i < turn_checkpoints_.size(); ++i) {
                if (!turn_checkpoints_[i].valid) { slot = i; found = true; break; }
            }
        }
        if (!found) {
            uint64_t min_seq = turn_checkpoints_[0].lru_seq;
            slot = 0u;
            for (size_t i = 1; i < turn_checkpoints_.size(); ++i) {
                if (turn_checkpoints_[i].lru_seq < min_seq) { min_seq = turn_checkpoints_[i].lru_seq; slot = i; }
            }
        }

        auto& cp = turn_checkpoints_[slot];
        cp.valid = true;
        cp.pos = (int32_t) cur_pos_;
        cp.lru_seq = ++checkpoint_lru_counter_;
        cp.tokens = cur_tokens_;
        cp.cvec_on = req_cvec_on_;
        cp.cvec_mode = cvec_.mode;
        cp.cvec_apply_target = cvec_.apply_target;
        cp.cvec_epoch = cvec_epoch_;
        cp.cvec_scale1 = req_cvec_scale1_;
        cp.cvec_scale2 = req_cvec_scale2_;
        cp.cvec_scale3 = req_cvec_scale3_;
        cp.cvec_scale4 = req_cvec_scale4_;
        cp.cvec_scale5 = req_cvec_scale5_;
        cp.cvec_scale6 = req_cvec_scale6_;

        cp.dsa_snaps.resize(dsa_kv_.size());
        for (size_t i = 0; i < dsa_kv_.size(); ++i) {
            auto& sn = cp.dsa_snaps[i];
            const auto& kv = dsa_kv_[i];
            sn.k_fp8.resize((size_t) cur_pos_ * kv.head_dim);
            sn.v_fp8.resize((size_t) cur_pos_ * kv.head_dim);
            sn.ik_fp8.resize((size_t) cur_pos_ * kv.idx_dim);
            sn.k_scale.resize(cur_pos_);
            sn.v_scale.resize(cur_pos_);
            sn.ik_scale.resize(cur_pos_);
            q_->memcpy(sn.k_fp8.data(), kv.k_fp8, sn.k_fp8.size());
            q_->memcpy(sn.v_fp8.data(), kv.v_fp8, sn.v_fp8.size());
            q_->memcpy(sn.ik_fp8.data(), kv.ik_fp8, sn.ik_fp8.size());
            q_->memcpy(sn.k_scale.data(), kv.k_scale, sn.k_scale.size() * sizeof(float));
            q_->memcpy(sn.v_scale.data(), kv.v_scale, sn.v_scale.size() * sizeof(float));
            q_->memcpy(sn.ik_scale.data(), kv.ik_scale, sn.ik_scale.size() * sizeof(float));
        }

        const size_t s_elems = (size_t) hp.ssm_n_group * hp.ssm_d_state * hp.d_v();
        const size_t c_elems = (size_t) (hp.ssm_conv_k - 1u) * hp.gdp_qkv_channels();
        cp.gdp_snaps.resize(gdp_state_ptrs_.size());
        for (size_t i = 0; i < gdp_state_ptrs_.size(); ++i) {
            cp.gdp_snaps[i].state.resize(s_elems);
            cp.gdp_snaps[i].conv.resize(c_elems);
            q_->memcpy(cp.gdp_snaps[i].state.data(), gdp_state_ptrs_[i], s_elems * sizeof(float));
            q_->memcpy(cp.gdp_snaps[i].conv.data(), gdp_conv_ptrs_[i], c_elems * sizeof(float));
        }
        q_->wait();
        return true;
    }

    bool restore_turn_checkpoint(int slot) {
        if (!q_ || slot < 0 || (size_t) slot >= turn_checkpoints_.size()) return false;
        auto& cp = turn_checkpoints_[(size_t) slot];
        if (!cp.valid || cp.pos <= 0 || cp.dsa_snaps.size() != dsa_kv_.size() ||
            cp.gdp_snaps.size() != gdp_state_ptrs_.size()) {
            return false;
        }
        for (size_t i = 0; i < dsa_kv_.size(); ++i) {
            const auto& sn = cp.dsa_snaps[i];
            auto& kv = dsa_kv_[i];
            q_->memcpy(kv.k_fp8, sn.k_fp8.data(), sn.k_fp8.size());
            q_->memcpy(kv.v_fp8, sn.v_fp8.data(), sn.v_fp8.size());
            q_->memcpy(kv.ik_fp8, sn.ik_fp8.data(), sn.ik_fp8.size());
            q_->memcpy(kv.k_scale, sn.k_scale.data(), sn.k_scale.size() * sizeof(float));
            q_->memcpy(kv.v_scale, sn.v_scale.data(), sn.v_scale.size() * sizeof(float));
            q_->memcpy(kv.ik_scale, sn.ik_scale.data(), sn.ik_scale.size() * sizeof(float));
        }
        for (size_t i = 0; i < gdp_state_ptrs_.size(); ++i) {
            q_->memcpy(gdp_state_ptrs_[i], cp.gdp_snaps[i].state.data(), cp.gdp_snaps[i].state.size() * sizeof(float));
            q_->memcpy(gdp_conv_ptrs_[i], cp.gdp_snaps[i].conv.data(), cp.gdp_snaps[i].conv.size() * sizeof(float));
        }
        q_->wait();
        cur_pos_ = (uint32_t) cp.pos;
        cur_tokens_ = cp.tokens;
        cp.lru_seq = ++checkpoint_lru_counter_;
        return true;
    }

    bool initialized_ = false;
    M5EngineConfig cfg_{};
    M5GgufModel model_{};
    M5PlacementPlan plan_{};
    std::unique_ptr<sycl::queue> q_;
    std::string device_name_;
    bool xmx_enabled_ = false;
    uint64_t total_vram_bytes_ = 0u;
    std::vector<void*> dev_allocs_;
    std::vector<void*> host_pin_allocs_;

    // Device trunk weights (packed into single contiguous d_trunk_blob_)
    uint8_t* d_trunk_blob_ = nullptr;
    size_t trunk_blob_bytes_ = 0u;
    uint32_t fused_flags_ = 0u;
    size_t off_output_norm_ = 0u;
    size_t off_hc_head_read_ = 0u;
    float* d_output_norm_ = nullptr;
    float* d_hc_head_read_ = nullptr;
    std::array<float, 3> h_hc_head_read_{0.0f, 0.0f, 0.0f};
    bool has_hc_head_read_ = false;
    M5DeviceTensor d_output_{};
    std::vector<M5DeviceLayer> dev_layers_;

    // L1 MXFP4 Expert VRAM pool & Host RAM preloaded cold pool + token_embd
    uint8_t* d_l1_pool_ = nullptr;
    int32_t* d_slot_table_ = nullptr;
    uint32_t tok_embd_gtype_ = 0u;
    size_t tok_embd_row_bytes_ = 0u;
    M5AlignedBuffer h_embd_ram_;
    M5AlignedBuffer h_cold_pool_;
    std::vector<int32_t> cold_slot_table_;
    uint32_t moe_f_exp_ = 0u;
    size_t moe_up_row_bytes_ = 0u;
    size_t moe_down_row_bytes_ = 0u;
    size_t moe_up_exp_bytes_ = 0u;
    size_t moe_down_exp_bytes_ = 0u;
    size_t l1_down_offset_ = 0u;
    size_t l1_slot_stride_ = 0u;

    // Recurrent & KV states (contiguous d_gdp_all_state_ enables single 0.05 ms D2D verify rollback)
    std::vector<M5DsaLayerKvCache> dsa_kv_;
    M5DsaSplitScratch dsa_split_scratch_{};
    float* d_gdp_all_state_ = nullptr;
    float* d_verify_state_ring_ = nullptr;
    float* d_verify_logits_ = nullptr;
    float* d_last_h_ = nullptr;
    size_t gdp_layer_stride_elems_ = 0u;
    size_t gdp_all_state_elems_ = 0u;
    std::vector<float*> gdp_state_ptrs_;
    std::vector<float*> gdp_conv_ptrs_;

    // Phase M5-SPEED: Dynamic L1 promotion, Prefill 64 MiB Cold-XMX staging, LOOK + blk.40 Partial-MTP
    uint8_t* h_pin_dyn_stage_ = nullptr;
    std::vector<uint32_t> dyn_l1_hotness_;
    std::vector<uint32_t> dyn_cold_streak_;
    std::vector<const uint8_t*> dyn_cold_ptr_override_;
    std::vector<std::unique_ptr<uint8_t[]>> dyn_cold_arena_;
    std::vector<uint32_t> l1_layer_counts_;
    uint64_t dyn_l1_total_swaps_ = 0u;

    uint8_t* d_prefill_cold_stage_ = nullptr;
    uint8_t* h_pin_prefill_cold_stage_ = nullptr;
    M5L1Task* d_stage_tasks_ = nullptr;
    M5L1Task* h_pin_stage_tasks_ = nullptr;
    uint32_t prefill_cold_stage_slots_ = 0u;
    uint64_t prefill_cold_staged_experts_ = 0u;

    M5SpecMode effective_spec_mode_ = M5SpecMode::Off;
    std::string mtp_status_ = "off";
    M5LookDrafter look_drafter_{};
    M5SpecController spec_ctl_{};
    std::array<uint64_t, 4u> last_gear_rounds_{};
    M5MtpEngine mtp_{};

    // ControlVector
    M5CvecDeviceState cvec_{};
    uint64_t cvec_epoch_ = 0u;
    bool req_cvec_on_ = false;
    float req_cvec_scale1_ = 1.0f;
    float req_cvec_scale2_ = 1.0f;
    float req_cvec_scale3_ = 1.0f;
    float req_cvec_scale4_ = 1.0f;
    float req_cvec_scale5_ = 1.0f;
    float req_cvec_scale6_ = 1.0f;

    // Scratch device buffers
    float *d_embd_ = nullptr, *d_streams_ = nullptr, *d_cur_ = nullptr, *d_shortcut_ = nullptr;
    float *d_attn_out_ = nullptr, *d_ffn_hid_ = nullptr, *d_ffn_out_ = nullptr, *d_shared_out_ = nullptr;
    float *d_qkv_ = nullptr, *d_mixed_ = nullptr, *d_gdp_o_ = nullptr, *d_gdp_gate_ = nullptr;
    float *d_gdp_ab_ = nullptr, *d_gdp_alpha_ = nullptr, *d_gdp_beta_ = nullptr, *d_gdp_g_ = nullptr;
    float *d_dsa_k_ = nullptr, *d_dsa_v_ = nullptr, *d_idx_k_ = nullptr, *d_idx_qnorm_ = nullptr;
    float *d_idx_q_ = nullptr, *d_idx_w_ = nullptr, *d_idx_scores_ = nullptr;
    int32_t *d_idx_topk_ = nullptr, *d_idx_cnt_ = nullptr;
    float *d_router_log_ = nullptr, *d_lat_in_ = nullptr, *d_lat_out_ = nullptr, *d_lat_cold_ = nullptr, *d_lat_norm_ = nullptr;
    M5L1Task* d_l1_tasks_ = nullptr;
    M5L1Group* d_l1_groups_ = nullptr;
    M5L1XmxTile* d_l1_xmx_tiles_ = nullptr;
    uint32_t* d_l1_csr_tok_ = nullptr;
    uint32_t* d_l1_csr_task_ = nullptr;
    float* d_l1_csr_w_ = nullptr;
    int32_t* d_route_ids_ = nullptr;
    float* d_route_w_ = nullptr;
    uint32_t *d_l1_beg_ = nullptr, *d_l1_end_ = nullptr;
    float *d_l1_hid_ = nullptr, *d_l1_tout_ = nullptr, *d_logits_ = nullptr;
    M5XmxScratch xmx_scratch_{};

    // Host scratch (Pinned USM + fixed 64B-aligned pools + CSR buckets) & async CPU pool
    uint32_t active_chunk_t_ = kMaxChunkT;
    M5CpuPool pool_;
    int32_t* h_pin_route_ids_ = nullptr;
    float* h_pin_route_w_ = nullptr;
    float* h_pin_lat_in_ = nullptr;
    float* h_pin_lat_cold_ = nullptr;
    M5L1Group* h_pin_l1_groups_ = nullptr;
    M5L1XmxTile* h_pin_l1_xmx_tiles_ = nullptr;
    uint32_t* h_pin_l1_csr_tok_ = nullptr;
    uint32_t* h_pin_l1_csr_task_ = nullptr;
    float* h_pin_l1_csr_w_ = nullptr;
    float* h_pin_embd_ = nullptr;
    M5StepCtrl* d_step_ctrl_ = nullptr;
    M5StepCtrl* h_pin_step_ctrl_ = nullptr;
    uint32_t* d_layer_n_cold_ = nullptr;
    M5DecodeSyncSlot* h_pin_sync_slots_ = nullptr;
    M5VerifySyncSlot* h_pin_verify_sync_slots_ = nullptr;
    detail_m5_verify::VerifyArgmaxPart* d_verify_argmax_part_ = nullptr;
    M5L1SharedGroup* d_l1_shared_ = nullptr;
    int32_t* h_pin_verify_argmax_ = nullptr;
    std::vector<float> h_verify_cold_out_;
    std::vector<std::array<int32_t, kM5VerifyMaxTasks>> h_eager_verify_route_ids_;
    std::vector<int32_t> moe_ord_of_layer_;
    std::vector<uint32_t> moe_layer_indices_;
    bool graph_ok_ = false;
    bool doorbell_ok_ = false;
    uint32_t decode_step_seq_ = 0u;
#if ARCHI_M5_HAS_SYCL_GRAPH
    std::optional<sycl::ext::oneapi::experimental::command_graph<
        sycl::ext::oneapi::experimental::graph_state::executable>> decode_graphs_[4];
    std::optional<sycl::ext::oneapi::experimental::command_graph<
        sycl::ext::oneapi::experimental::graph_state::executable>> verify_graphs_[4][4];
#endif
    std::vector<float> h_embd_;
    std::vector<ColdTask> h_cold_tasks_;
    size_t worker_accum_stride_ = 0u;
    size_t worker_hid_stride_ = 0u;
    std::vector<float> h_worker_accum_flat_;
    std::vector<float> h_worker_hid_flat_;
    std::vector<float> h_shared_hid_;
    std::vector<uint32_t> h_exp_bucket_cnt_, h_exp_bucket_off_, h_exp_bucket_cur_;
    std::vector<uint32_t> h_exp_bucket_tok_, h_exp_bucket_task_, h_cold_bucket_eids_;
    std::vector<float> h_exp_bucket_w_;

    // Sequence state & TurnCheckpoints
    uint32_t cur_pos_ = 0u;
    std::vector<int32_t> cur_tokens_;
    std::vector<M5TurnCheckpoint> turn_checkpoints_;
    uint64_t checkpoint_lru_counter_ = 0u;

    // Expert activation frequency telemetry (--dump-expert-freq), pack cache status & stage profile
    std::string pack_cache_status_ = "off";
    M5StageProfile stage_prof_{};
    std::vector<uint64_t> expert_freq_;
    uint64_t total_expert_selections_ = 0u;

    // Phase M5-XT1: EvictionGuard integration (mirrors engine_mg/core/mg_engine.hpp)
    struct ScopedRequestGuard {
        M5Engine& eng;
        explicit ScopedRequestGuard(M5Engine& e) noexcept : eng(e) {
            if (eng.request_depth_++ == 0u) {
                eng.engine_busy_.store(true, std::memory_order_release);
                if (eng.guard_) eng.guard_->mark_request_begin();
            }
        }
        ~ScopedRequestGuard() noexcept {
            if (eng.request_depth_ > 0u && --eng.request_depth_ == 0u) {
                if (eng.guard_) eng.guard_->mark_request_end();
                eng.engine_busy_.store(false, std::memory_order_release);
            }
        }
        ScopedRequestGuard(const ScopedRequestGuard&) = delete;
        ScopedRequestGuard& operator=(const ScopedRequestGuard&) = delete;
    };

    void beat_progress() noexcept {
        progress_beats_.fetch_add(1u, std::memory_order_relaxed);
        if (guard_) guard_->mark_gpu_activity();
    }

    static bool guard_gpu_touch_cb(void* ctx) {
        auto* self = static_cast<M5Engine*>(ctx);
        if (!self || !self->q_ || !self->d_touch_buf_) return false;
        if (self->engine_busy_.load(std::memory_order_acquire)) return true;
        try {
            std::lock_guard<std::mutex> lk(self->touch_mu_);
            if (self->engine_busy_.load(std::memory_order_acquire)) return true;
            self->q_->memset(self->d_touch_buf_, 0, 64u).wait();
            return true;
        } catch (...) {
            return false;
        }
    }

    static uint64_t guard_progress_cb(void* ctx) {
        auto* self = static_cast<M5Engine*>(ctx);
        return self ? self->progress_beats_.load(std::memory_order_relaxed) : 0u;
    }

    static bool guard_busy_cb(void* ctx) {
        auto* self = static_cast<M5Engine*>(ctx);
        return self ? self->engine_busy_.load(std::memory_order_acquire) : false;
    }

    void arm_eviction_guard() {
        using namespace archi_own::eviction_guard_b70;
        const auto gcfg = EvictionGuardConfig::from_env(is_integrated_gpu_);
        if (!gcfg.enabled) return;
        try {
            d_touch_buf_ = sycl::malloc_device<uint8_t>(64u, *q_);
            if (!d_touch_buf_) return;
            GuardOsOps ops{};
            ops.gpu_touch = &M5Engine::guard_gpu_touch_cb;
            ops.progress_beats = &M5Engine::guard_progress_cb;
            ops.engine_busy = &M5Engine::guard_busy_cb;
            ops.ctx = this;
            guard_ = std::make_unique<EvictionGuard>(gcfg, ops);
            guard_->arm(true);
        } catch (...) {
            guard_.reset();
        }
    }

    void disarm_eviction_guard() noexcept {
        if (guard_) {
            guard_->disarm_and_stop();
            guard_.reset();
        }
    }

    bool is_integrated_gpu_ = false;
    uint64_t vram_free_min_mib_ = 0u;
    uint8_t* d_touch_buf_ = nullptr;
    std::mutex touch_mu_;
    std::atomic<uint64_t> progress_beats_{0u};
    std::atomic<bool> engine_busy_{false};
    uint32_t request_depth_ = 0u;
    std::unique_ptr<archi_own::eviction_guard_b70::EvictionGuard> guard_;
};

}  // namespace archi_m5
