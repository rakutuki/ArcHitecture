// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// engine_ds4/core/ds4_engine.hpp - Phase DS-2 Xe2 SYCL 40-layer CED + CSA2 engine for DeepSeek-V4.1-Flash-1214.
//
// Architecture highlights:
//   * 40-layer Coupled Encoder-Decoder (L00..L19 Encoder + L20..L39 Decoder, optional P0-9 L21..39 last-token pruning)
//   * CSA2 Global KV (890 B/tok FP4 E2M1 SoA across L02/08/14 2:1 + L20 1:1) + SWA-128 delayed-commit ring (cap 144)
//   * Hierarchical GPU-resident O(N) Radix Top-K Indexer (L20 coarse block-8 top-2048 + latest block +1e30f Pin)
//   * 1-sublayer lagged Single-Pass mHC (20-iter Sinkhorn, comb[j][i] dim=0 contraction, no hc_head)
//   * 48-head 2-layer Engram (L01 & L14 start, P0-2 fixed reader, window-head X: temporal separation gate)
//   * 3-tier MoE Expert pool:
//       L1: Hot VRAM slots (STRP v1 order)
//       L2: Semi-hot VirtualLock DDR5 slabs (Ds4ArenaSource) with Zen 5 AVX-512 pcie_split CPU co-execution
//       L3: Cold Dual-NVMe (C: Gen5 + X: Gen4) async Direct I/O with inter-layer prefetch
//   * Unmodified AD-492 ServeEvictionGuard<SyclDs4Ops, Ds4ArenaSource> integration
//   * Strict ContractionOff == 0, in-order SYCL queue (no h.depends_on), 0 external dependencies.
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#endif
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "kernels/cpu/gguf_cpu_traits_b70.hpp"
#include "ds4/kernels/cpu/ds4_iq1s_cpu.hpp"
#include "ds4/kernels/csa2_attn_b70.hpp"
#include "ds4/kernels/csa2_indexer_b70.hpp"
#include "ds4/kernels/csa2_kv_fp4_b70.hpp"
#include "ds4/kernels/ds4_router_moe_b70.hpp"
#include "ds4/kernels/dspark_draft_b70.hpp"
#include "ds4/kernels/engram_ds4_b70.hpp"
#include "ds4/kernels/fp4_e2m1_common_b70.hpp"
#include "ds4/kernels/mhc_sinkhorn_b70.hpp"
#include "ds4/kernels/cvec_ds4_b70.hpp"
#include "ds4/runtime/cvec_tap_ds4.hpp"
#include "ds4/memory/ds4_arena_source.hpp"
#include "ds4/memory/ds4_engram_reader.hpp"
#include "ds4/memory/ds4_fast_loader.hpp"
#include "ds4/memory/ds4_io_common.hpp"
#include "ds4/memory/l1_hysteresis_policy.hpp"
#include "ds4/memory/dual_nvme_expert_reader.hpp"
#include "ds4/oracle/ds4_gold_format.hpp"
#include "ds4/oracle/ds4_math_core.hpp"
#include "runtime/eviction_guard_b70.hpp"
#include "runtime/expert_profile_io.hpp"

namespace archi_ds4 {

using namespace archi_own::ds4_io;
using namespace archi_own::ds4_math;
using namespace archi_own::ds4_gold;
using namespace archi_own::ds4_sycl;

/// Lightweight persistent CPU thread pool with lock-free hybrid spin-wait for Zen 5 AVX-512 pcie_split co-execution.
class Ds4CpuPool {
public:
    Ds4CpuPool() = default;
    ~Ds4CpuPool() { stop(); }
    Ds4CpuPool(const Ds4CpuPool&) = delete;
    Ds4CpuPool& operator=(const Ds4CpuPool&) = delete;

    static inline void cpu_pause() noexcept {
#if defined(_M_X64) || defined(__x86_64__)
        _mm_pause();
#else
        std::this_thread::yield();
#endif
    }

    void start(int n_threads, bool single_ccd = false) {
        stop();
        single_ccd_ = single_ccd;
        int nt = (std::max)(1, n_threads);
#if defined(_WIN32)
        worker_affinity_mask_ = 0ull;
        if (single_ccd) {
            DWORD_PTR proc_mask = 0, sys_mask = 0;
            if (::GetProcessAffinityMask(::GetCurrentProcess(), &proc_mask, &sys_mask) && proc_mask != 0) {
                orig_proc_mask_ = (uint64_t) proc_mask;
                has_orig_proc_mask_ = true;
            }
            uint32_t ccd_cores = 0u;
            uint64_t ccd_mask = query_windows_single_ccd_mask(8u, &ccd_cores);
            if (ccd_mask != 0ull && proc_mask != 0) {
                ccd_mask &= (uint64_t) proc_mask;
            }
            if (ccd_mask == 0ull) {
                const uint32_t hw = (std::max)(1u, std::thread::hardware_concurrency());
                if (hw >= 16u) {
                    ccd_mask = 0x5555ull;  // 8 primary logical threads on cores 0..7 (SMT stride 2)
                    ccd_cores = 8u;
                } else {
                    const uint32_t lim = (std::min)(8u, hw);
                    ccd_mask = (lim >= 64u) ? ~0ull : ((1ull << lim) - 1ull);
                    ccd_cores = lim;
                }
                if (proc_mask != 0) ccd_mask &= (uint64_t) proc_mask;
            }
            if (ccd_mask != 0ull) {
                worker_affinity_mask_ = ccd_mask;
                // Count bits in final mask and cap pool threads to <= 8 (1 CCD physical cores).
                uint32_t bits = 0u;
                for (uint64_t m = ccd_mask; m != 0ull; m &= (m - 1ull)) ++bits;
                if (bits > 0u) nt = (std::min)(nt, (int) (std::min)(8u, bits));
                ::SetThreadAffinityMask(::GetCurrentThread(), (DWORD_PTR) ccd_mask);
            } else {
                nt = (std::min)(nt, 8);
            }
        } else if (has_orig_proc_mask_ && orig_proc_mask_ != 0ull) {
            ::SetThreadAffinityMask(::GetCurrentThread(), (DWORD_PTR) orig_proc_mask_);
        }
#endif
        n_threads_ = (std::max)(1, nt);
        if (n_threads_ <= 1) return;
        stop_.store(false, std::memory_order_relaxed);
        gen_.store(0, std::memory_order_relaxed);
        sleepers_.store(0, std::memory_order_relaxed);
        workers_.reserve((size_t) n_threads_ - 1u);
        for (int tid = 1; tid < n_threads_; ++tid) {
            workers_.emplace_back([this, tid]() { worker_loop(tid); });
        }
    }

    void stop() {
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
#if defined(_WIN32)
        if (single_ccd_ && has_orig_proc_mask_ && orig_proc_mask_ != 0ull) {
            ::SetThreadAffinityMask(::GetCurrentThread(), (DWORD_PTR) orig_proc_mask_);
        }
        worker_affinity_mask_ = 0ull;
#endif
        single_ccd_ = false;
        n_threads_ = 1;
    }

    int size() const noexcept { return n_threads_; }
    bool single_ccd() const noexcept { return single_ccd_; }
    uint64_t affinity_mask() const noexcept { return worker_affinity_mask_; }

    template <class Fn>
    void parallel_for_range(int total, Fn&& fn) {
        if (total <= 0) return;
        const int nt = (std::min)(n_threads_, total);
        if (nt <= 1 || workers_.empty()) {
            fn(0, total);
            return;
        }
        auto thunk = [](void* ctx, int tid, int n_act, int tot) {
            auto* f = static_cast<Fn*>(ctx);
            const int r0 = (tot * tid) / n_act;
            const int r1 = (tot * (tid + 1)) / n_act;
            (*f)(r0, r1);
        };
        task_fn_ = thunk;
        task_ctx_ = &fn;
        task_active_ = nt;
        task_total_ = total;
        // Wait for ALL workers (not just active subset) so every worker advances my_gen before next dispatch!
        pending_.store((int) workers_.size(), std::memory_order_relaxed);
        gen_.fetch_add(1, std::memory_order_seq_cst);
        if (sleepers_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
        thunk(&fn, 0, nt, total);
        while (pending_.load(std::memory_order_acquire) != 0) {
            cpu_pause();
        }
    }

private:
#if defined(_WIN32)
    static uint64_t query_windows_single_ccd_mask(uint32_t max_cores, uint32_t* out_cnt) noexcept {
        if (out_cnt) *out_cnt = 0u;
        uint64_t ccd0_mask = 0ull;
        DWORD len = 0;
        ::GetLogicalProcessorInformationEx(RelationCache, nullptr, &len);
        if (len > 0) {
            std::vector<uint8_t> buf(len);
            if (::GetLogicalProcessorInformationEx(
                    RelationCache, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len)) {
                DWORD off = 0;
                while (off < len) {
                    auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + off);
                    if (info->Size == 0) break;
                    if (info->Relationship == RelationCache && info->Cache.Level == 3 &&
                        info->Cache.GroupMask.Group == 0 && info->Cache.GroupMask.Mask != 0) {
                        const uint64_t m = (uint64_t) info->Cache.GroupMask.Mask;
                        if (ccd0_mask == 0ull || (m & (~m + 1ull)) < (ccd0_mask & (~ccd0_mask + 1ull))) {
                            ccd0_mask = m;
                        }
                    }
                    off += info->Size;
                }
            }
        }
        if (ccd0_mask == 0ull) return 0ull;
        std::vector<uint64_t> core_masks;
        len = 0;
        ::GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
        if (len > 0) {
            std::vector<uint8_t> buf(len);
            if (::GetLogicalProcessorInformationEx(
                    RelationProcessorCore, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len)) {
                DWORD off = 0;
                while (off < len) {
                    auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + off);
                    if (info->Size == 0) break;
                    if (info->Relationship == RelationProcessorCore && info->Processor.GroupCount > 0 &&
                        info->Processor.GroupMask[0].Group == 0) {
                        core_masks.push_back((uint64_t) info->Processor.GroupMask[0].Mask);
                    }
                    off += info->Size;
                }
            }
        }
        return archi_own::ds4_tree::select_single_ccd_physical_mask(
            ccd0_mask, core_masks.data(), core_masks.size(), max_cores, out_cnt);
    }
#endif

    void worker_loop(int tid) {
#if defined(_WIN32)
        if (single_ccd_ && worker_affinity_mask_ != 0ull) {
            ::SetThreadAffinityMask(::GetCurrentThread(), (DWORD_PTR) worker_affinity_mask_);
        }
#endif
        constexpr int kSpinIters = 60000;
        uint64_t my_gen = 0;
        for (;;) {
            uint64_t g = gen_.load(std::memory_order_acquire);
            if (g == my_gen) {
                for (int s = 0; s < kSpinIters; ++s) {
                    cpu_pause();
                    g = gen_.load(std::memory_order_acquire);
                    if (g != my_gen || stop_.load(std::memory_order_acquire)) break;
                }
            }
            if (g == my_gen && !stop_.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(mu_);
                sleepers_.fetch_add(1, std::memory_order_seq_cst);
                cv_.wait(lk, [&]() {
                    return stop_.load(std::memory_order_acquire) || gen_.load(std::memory_order_acquire) != my_gen;
                });
                sleepers_.fetch_sub(1, std::memory_order_seq_cst);
                g = gen_.load(std::memory_order_acquire);
            }
            if (stop_.load(std::memory_order_acquire)) return;
            my_gen = g;
            auto fn = task_fn_;
            void* ctx = task_ctx_;
            const int n_act = task_active_;
            const int tot = task_total_;
            if (tid < n_act && fn != nullptr) {
                fn(ctx, tid, n_act, tot);
            }
            pending_.fetch_sub(1, std::memory_order_release);
        }
    }

    int n_threads_ = 1;
    bool single_ccd_ = false;
    uint64_t worker_affinity_mask_ = 0ull;
    uint64_t orig_proc_mask_ = 0ull;
    bool has_orig_proc_mask_ = false;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    alignas(64) std::atomic<bool> stop_{false};
    alignas(64) std::atomic<uint64_t> gen_{0};
    alignas(64) std::atomic<int> sleepers_{0};
    alignas(64) std::atomic<int> pending_{0};
    void (*task_fn_)(void*, int, int, int) = nullptr;
    void* task_ctx_ = nullptr;
    int task_active_ = 0;
    int task_total_ = 0;
};

/// Static SYCL ops bridge for unmodified AD-492 ServeEvictionGuard<SyclDs4Ops, Ds4ArenaSource>.
struct SyclDs4Ops {
    static sycl::queue*& active_queue() noexcept {
        static sycl::queue* q = nullptr;
        return q;
    }
    static std::mutex& touch_mutex() noexcept {
        static std::mutex mu;
        return mu;
    }
    static Ds4Progress& progress() noexcept {
        static Ds4Progress p;
        return p;
    }
    static bool gpu_alloc_device(void** ptr, size_t bytes) noexcept {
        try {
            sycl::queue* q = active_queue();
            if (!q) return false;
            *ptr = sycl::malloc_device(bytes, *q);
            return *ptr != nullptr;
        } catch (...) {
            return false;
        }
    }
    static bool gpu_memset(void* ptr, int val, size_t bytes) noexcept {
        try {
            std::lock_guard<std::mutex> lk(touch_mutex());
            sycl::queue* q = active_queue();
            if (!q || !ptr) return false;
            q->memset(ptr, val, bytes).wait();
            return true;
        } catch (...) {
            return false;
        }
    }
    static void gpu_free(void* ptr) noexcept {
        try {
            sycl::queue* q = active_queue();
            if (q && ptr) sycl::free(ptr, *q);
        } catch (...) {
        }
    }
};

struct Ds4EngineConfig {
    std::string pack_dir;
    std::string dense_bin_path;       // Phase XT-11C: optional dense.bin override (empty = pack_dir/dense.bin)
    std::string dense_index_path;     // Phase XT-11C: optional index.txt override (empty = pack_dir/index.txt)
    std::string mirror_experts_path;
    std::string engram_gguf_path;
    std::string expert_profile_path;  // Optional STRP v1 learned profile override (empty = pack_dir/expert-profile-init.bin)
    std::string dspark_gguf_path;     // Optional DSpark (dflash) GGUF path (empty = DSpark disabled)
    std::string dump_dspark_calib_path; // Phase XT-11B: optional offline DSpark head calibration trace dump path (empty = OFF)
    int32_t l1_slots = -1;            // -1 = auto from VRAM free margin, 0 = none, >0 = explicit
    double l2_budget_gb = 47.0;       // Host DDR5 L2 budget in GiB (Direct Pinned USM + RO file-map fallback)
    double l2_pinned_budget_gb = -1.0; // Phase XT-4 Step 3: Direct Pinned Host USM L2 budget (-1 = auto, 0 = RO-map only)
    bool enable_l2_os_headroom_clamp = true; // Clamp L2 budget against live Win32 ullAvailPhys - headroom
    bool enable_dual_queue_dma = true;       // Phase XT-1: dedicated in-order Copy Engine queue q_copy_ + 4x VRAM stage
    bool enable_turn_checkpoint = true;      // Phase XT-1: Turn-Boundary SWA-128 + CSA2 KV snapshot (0 ms re-prefill)
    double vram_reserve_gb = 1.2;     // Discrete GPU VRAM safety reserve in GiB (keeps >= 1.1 GiB WDDM headroom on B70)
    uint64_t engram_lru_mb = 1024u;   // Host RAM LRU cache budget for Engram Q5_K rows (MiB)
    uint32_t max_ctx = 32768u;        // Maximum KV cache context tokens
    uint32_t prefill_chunk = 1024u;   // Max chunk tokens for XMX batch prefill
    uint32_t dspark_draft_max = 4u;   // Draft tokens per DSpark round (4 -> verify window W=5; max block_size=5 -> W=6)
    float dspark_p_min = 0.35f;       // DSpark confidence head early-truncation threshold (default 0.35; CLI overridable)
    float dspark_p_min_decay = 1.0f;  // per-slot threshold decay: thr_i = p_min * decay^i (1.0 = legacy constant threshold)
    bool dspark_draft_temp_scale_auto = true; // Phase XT-11A: auto T>0 lossless draft sharpening (T<=0.15->1.0, T>=0.40->0.65)
    float dspark_draft_temp_scale = 1.0f; // Phase XT-7A/XT-11A: fixed draft proposal temp multiplier when auto==false
    // Phase XT-7B: Adaptive Hybrid Chain/Tree Speculative Decoding (W <= 6, 100% lossless, 0 B extra VRAM)
    archi_own::ds4_tree::Ds4TreeMode dspark_tree_mode = archi_own::ds4_tree::Ds4TreeMode::Auto;
    archi_own::ds4_tree::Ds4TreeGearPolicy dspark_tree_gear_policy = archi_own::ds4_tree::Ds4TreeGearPolicy::Dynamic;
    archi_own::ds4_tree::Ds4TreeThresholds dspark_tree_thr{};
    int cpu_threads = 0;              // 0 = auto (hardware_concurrency / 2, capped at 16)
    bool cpu_single_ccd = false;      // Phase XT-8A: pin L2 CPU pool to single CCD (<= 8 physical cores on 9950X3D)
    bool enable_dspark_graph = true;  // Phase XT-8A: single SYCL command_graph for DSpark 3-layer backbone
    bool enable_ds4_graph = false;    // Phase XT-8B-4: default OFF (+78.9 MiB VRAM recovered; --ds4-graph 1 & Test 21 preserved)
    bool enable_ds4_doorbell = true;  // Phase XT-8A: Pinned USM GPU->CPU Doorbell + fused [Q_a; KV] (independent of Sub-Graph)
    bool enable_ds4_xmx = false;      // Phase XT-8B-1: SLM on-the-fly dequant -> Xe2 XMX DPAS (TM=8) for Target Trunk (T in 3..8; default OFF pending B70 gate)
    bool enable_dspark_xmx = false;   // Phase XT-8B-1: SLM on-the-fly dequant -> Xe2 XMX DPAS (TM=8) for DSpark 3-layer drafter
    bool enable_ds4_moe_opt = true;   // Phase XT-8B-2: SLM-LUT + Shared-X 16-row batched IQ1_S / IQ2_XXS MoE kernels
    bool enable_ds4_dense_opt = true; // Phase XT-8B-1/2: Xe2 SLM-X Multi-Row Q8_0/Q6_K/Q5_K + Dedicated Q5_K/GroupedQ5K/FusedQ6K
    bool enable_ds4_verify_dp4a = false; // Phase XT-9B opt-in A/B switch: Q8_1 SoA INT8 dp4a Verify (40L quant drift vs FP32 baseline -> opt-in)
    bool ds4_lmhead_fp32 = false;        // Phase XT-9B opt-in: force FP32 1-SG WG=16 on LM head (default false uses faster dense_opt SIMT)
    bool ds4_verify_fp32_sg16 = true;    // Phase XT-9B default winner: zero-quant-error FP32 1-SG WG=16 Zero-WG-Barrier (320/320 exact + faster verify)
    bool ds4_verify_fp32_r2 = true;      // Phase XT-10D empirical winner: 2-row-per-SG (RPerSg=2) FP32 SG16 halving X cache loads (Kill-Switch)
    bool enable_gear1_minitree = false;  // Phase XT-10C opt-in Kill-Switch (B70 empirical winner: false = +0.50 tok/s; --gear1-minitree 1 enables M<=4 Mini-Tree)
    // Phase XT-10A: Zero-VRAM-Steal DSpark (place 3-layer Routed Experts ~3.26 GiB in Pinned Host USM on discrete B70)
    archi_own::ds4_dspark::DsparkExpertsTier dspark_experts_tier = archi_own::ds4_dspark::DsparkExpertsTier::Auto;
    bool dspark_host_staging = true;     // Empirical B70 winner: Active-Only VRAM DMA Staging (~140 MiB VRAM, draft ~13 ms/r vs 49.6 ms/r zero-copy)
    // Phase XT-10E: Native inline thinking budget close (zero re-prefill, zero restart)
    int32_t max_think_tokens = 0;        // >0 forces inline </think> close once <think> tokens reach budget
    float max_think_frac = 0.0f;         // >0 computes budget = int(max_new * max_think_frac) when max_think_tokens == 0
    int32_t think_start_id = -1;         // <think> token ID (auto-detected via DeepSeek-V4.1 default or server bias_meta)
    int32_t think_end_id = -1;           // </think> token ID (auto-detected via DeepSeek-V4.1 default or server bias_meta)
    std::vector<int32_t> think_close_ids; // Optional inline close token sequence (e.g. "\n</think>\n\n"; fallback [think_end_id])
    bool enable_ds4_fastload = true;  // Phase XT-8B-3: FILE_FLAG_NO_BUFFERING double-buffered loader (0 OS page-cache pollution)
    bool enable_profile_stages = false;  // Phase XT-8B-2: 1-WI Pinned USM stage marker splitting prev_moe_gpu_ms vs dense_trunk_ms
    bool enable_pcie_split = true;    // Run L2 DDR5 experts on Zen 5 AVX-512 in parallel with L1 GPU during Decode/Verify
    double l2_gpu_split_ratio = 0.45; // Phase DS-3.6: deterministic top-ranked L2 fraction offloaded to B70 GPU (0-ULP lossless!)
    bool enable_xmx_prefill = true;   // Use row-scaled FP16 XMX joint_matrix for T >= 16 prefill GEMMs
    bool enable_ced_prune = true;     // Prune L21..39 on prompt prefix tokens outside trailing SWA-128 window (lossless!)
    bool disable_global_kv = false;   // Ablation switch (SWA-128 only)
    // Phase XT-6 Track 1 + XT-7A.1 (100% lossless): Dynamic L1 VRAM working-set promotion with fair hysteresis & cooldown
    bool enable_l1_dynamic_promote = false;
    uint32_t l1_promote_hits = 2u;            // Promote L2/L3 expert to L1 once session round-hits >= threshold
    bool l1_promote_from_l3 = true;           // Allow hot L3 NVMe experts to promote directly into L1
    uint32_t l1_promote_margin = 0u;          // Pass-3 only: cand_hits >= victim_hits + margin (0 = legacy strict >)
    uint32_t l1_max_promotes_per_round = 0u;  // Cap total L1 swaps across all layers per decode/verify round (0 = unlimited)
    uint32_t l1_max_promotes_per_layer = 0u;  // Cap L1 swaps per layer per round (0 = unlimited)
    uint32_t l1_promote_cooldown_rounds = 0u; // Protect newly promoted L1 slot from eviction for N rounds (0 = disabled)
    archi_own::ds4_cvec::Ds4CvecLoadOptions cvec_opts{};  // Optional 5120d Control Vector (default empty = OFF)
    // Phase XT-6 Track 4 (opt-in speed/quality Pareto, default OFF = exact lossless Top-6):
    uint32_t expert_used_override = 0u;      // 0 = model native (6); 4 or 5 = top-K cap with weight renorm
    float expert_cum_mass = 1.0f;            // < 1.0 (e.g. 0.88): adaptive cumulative mass cutoff
    uint32_t expert_adapt_start_layer = 0u;  // Layer index from which adaptive cum_mass applies (e.g. 20)
    uint32_t expert_min_used = 4u;           // Minimum experts kept under adaptive cum_mass
    bool verbose = true;
};

struct Ds4ParityOptions {
    bool pin_discrete = false;             // Mode 1: pin Router Top-6 & Indexer Top-K from .ds4gold
    const Ds4GoldFile* gold = nullptr;     // Reference golden file (required for pin_discrete or Tap/Overlap tracking)
    bool capture_taps = false;
    bool compute_all_eval_logits = true;
};

struct Ds4TapResult {
    uint32_t tap_id = 0;
    int32_t layer = -1;
    VecCompareMetrics metrics{};
    bool valid = false;
};

struct Ds4ParitySummary {
    bool ok = false;
    std::string probe_id;
    bool mode1_pinned = false;
    uint32_t n_tokens = 0;
    uint32_t n_eval = 0;
    double mean_kl16 = 0.0;
    double max_kl16 = 0.0;
    double top1_match_rate = 0.0;
    double ref_mean_nll = 0.0;
    double got_mean_nll = 0.0;
    double delta_nll = 0.0;
    double top512_overlap_mean = 1.0;
    double top512_overlap_min = 1.0;
    double router_match_rate = 1.0;
    double elapsed_s = 0.0;
    double prefill_tok_s = 0.0;
    std::array<Ds4TapResult, kNumTaps> taps{};
    VecCompareMetrics dspark_metrics{};
    std::vector<int32_t> eval_top1_ids;
};

struct Ds4BenchDecodeResult {
    uint32_t prompt_tokens = 0;
    uint32_t decode_steps = 0;
    bool dspark_enabled = false;
    uint32_t dspark_draft_max = 0;
    float dspark_p_min = 0.0f;
    float dspark_p_min_decay = 1.0f;
    float dspark_draft_temp_scale = 1.0f;
    std::string dspark_tree_mode = "auto";
    std::string dspark_tree_gear_policy = "dynamic";
    std::array<uint64_t, 4> tree_gear_rounds = {0, 0, 0, 0};
    uint64_t tree_t0_rounds = 0;
    uint64_t tree_t1_rounds = 0;
    uint64_t tree_t2_rounds = 0;
    uint64_t tree_second_branch_rescues = 0;
    uint64_t tree_total_nodes = 0;
    double prefill_ms = 0.0;
    double prefill_tok_s = 0.0;
    double decode_ms = 0.0;
    double decode_tok_s = 0.0;
    double decode_ms_per_tok = 0.0;
    uint64_t l1_hits = 0;
    uint64_t l2_hits = 0;
    uint64_t l3_hits = 0;
    uint64_t dspark_rounds = 0;
    uint64_t dspark_drafted = 0;
    uint64_t dspark_accepted = 0;
    double dspark_accept_rate = 0.0;
    double dspark_mean_tok_per_round = 1.0;
    double dspark_draft_ms = 0.0;
    double dspark_verify_ms = 0.0;
    double dspark_inject_ms = 0.0;
    double dspark_vram_gib = 0.0;
    double dspark_host_pinned_gib = 0.0;
    std::string dspark_experts_tier = "vram";
    bool dspark_host_staging = false;
    bool ds4_verify_fp32_r2_active = false;
    uint32_t think_budget_used = 0u;
    bool think_budget_triggered = false;
    double l1_vram_gib = 0.0;
    double l2_ram_gib = 0.0;
    double ws_start_gib = 0.0;
    double ws_end_gib = 0.0;
    double ws_bloat_gib = 0.0;
    double pagefile_delta_mib = 0.0;
    // Zero-overhead wall-clock phase breakdown at existing natural host sync points (sum ~= decode_ms - draft/inject)
    double prof_engram_ms = 0.0;
    double prof_gpu_layer_ms = 0.0;
    double prof_prev_moe_gpu_ms = 0.0;
    double prof_dense_trunk_ms = 0.0;
    double prof_l1_submit_ms = 0.0;
    double prof_l2_gpu_ms = 0.0;
    double prof_l2_cpu_ms = 0.0;
    double prof_l3_nvme_wait_ms = 0.0;
    double prof_l3_submit_ms = 0.0;
    double prof_lm_head_ms = 0.0;
    uint64_t moe_nt_hist[6] = {};
    // Phase XT-1 Dual-Queue H2D DMA telemetry
    bool dual_queue_dma = true;
    // Phase XT-8A/8B: Command Graph + Pinned USM Doorbell + 1-CCD + SLM-XMX + MoE-Opt + Fast-Load telemetry
    bool dspark_graph_active = false;
    bool ds4_graph_active = false;
    bool doorbell_active = false;
    bool ds4_xmx_active = false;
    bool dspark_xmx_active = false;
    bool ds4_moe_opt_active = false;
    bool ds4_dense_opt_active = false;
    bool ds4_fastload_active = false;
    bool profile_stages_active = false;
    bool cpu_single_ccd = false;
    uint32_t trunk_graph_count = 0;
    double load_total_s = 0.0;
    double load_dense_s = 0.0;
    double load_dspark_s = 0.0;
    double load_l2_s = 0.0;
    double load_l1_s = 0.0;
    double load_avail_ram_gib = 0.0;
    uint32_t l2_slots = 0;
    uint32_t l2_pinned_slots = 0;
    uint64_t dma_h2d_banks = 0;
    uint64_t dma_h2d_bytes = 0;
    uint64_t dma_h2d_overlapped_banks = 0;
    double dma_h2d_wait_ms = 0.0;
    double dma_h2d_overlap_pct = 0.0;
    // Phase XT-6 Track 1: Dynamic L1 promotion & long-horizon warmup-vs-steady telemetry
    uint64_t l1_promotions = 0;
    uint32_t first_128_steps = 0;
    double first_128_ms = 0.0;
    double first_128_tok_s = 0.0;
    double first_128_l1_pct = 0.0;
    uint32_t steady_tail_steps = 0;
    double steady_tail_ms = 0.0;
    double steady_tail_tok_s = 0.0;
    double steady_tail_l1_pct = 0.0;
    std::vector<int32_t> generated_tokens;
};

class Ds4Engine {
public:
    Ds4Engine() = default;
    ~Ds4Engine() { close(); }
    Ds4Engine(const Ds4Engine&) = delete;
    Ds4Engine& operator=(const Ds4Engine&) = delete;

    bool open(const Ds4EngineConfig& cfg, std::string& err) {
        const auto t_open0 = std::chrono::steady_clock::now();
        close();
        cfg_ = cfg;
        load_total_s_ = load_dense_s_ = load_dspark_s_ = load_l2_s_ = load_l1_s_ = 0.0;
        load_avail_ram_gib_ = load_avail_commit_gib_ = 0.0;
        load_l2_slots_ = load_l2_pinned_slots_ = load_l1_slots_ = 0u;
        if (cfg_.cpu_threads <= 0) {
            const int hw = (int) (std::max)(1u, std::thread::hardware_concurrency());
            cfg_.cpu_threads = (std::min)(16, (std::max)(1, hw / 2));
        }

        // 1. Select best SYCL GPU device (prefer Intel discrete B70 / Arc GPU, fallback to any GPU).
        try {
            sycl::device chosen = select_sycl_device();
            q_ = std::make_unique<sycl::queue>(chosen, sycl::property::queue::in_order{});
            q_copy_ = std::make_unique<sycl::queue>(q_->get_context(), chosen, sycl::property::queue::in_order{});
            device_name_ = chosen.get_info<sycl::info::device::name>();
            device_global_mem_ = chosen.get_info<sycl::info::device::global_mem_size>();
            is_integrated_gpu_ = is_device_integrated(chosen);
            if (cfg_.verbose) {
                std::fprintf(stderr, "[ds4-engine] SYCL device: %s (VRAM=%.2f GiB, UMA=%d, AVX512=%d, DualQ=%d)\n",
                             device_name_.c_str(), (double) device_global_mem_ / (1024.0 * 1024.0 * 1024.0),
                             is_integrated_gpu_ ? 1 : 0, archi_own::ds4_cpu::cpu_has_avx512_ds4() ? 1 : 0,
                             cfg_.enable_dual_queue_dma ? 1 : 0);
            }
        } catch (const std::exception& ex) {
            err = std::string("Ds4Engine: SYCL queue init failed: ") + ex.what();
            return false;
        }

        // 2. Parse pack metadata & model_config.json (honoring optional STRP v1 & Phase XT-11C --dense-index overrides).
        if (!Ds4ArenaSource::parse_pack_metadata(cfg_.pack_dir, meta_, err,
                                                 cfg_.expert_profile_path, cfg_.dense_index_path)) return false;
        parse_hparams(cfg_.pack_dir);

        // 3. Load dense.bin tensors (token_embd -> host RAM, all others -> B70 VRAM).
        const auto t_dense0 = std::chrono::steady_clock::now();
        if (!load_dense_weights(err)) {
            close();
            return false;
        }
        load_dense_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dense0).count();

        // 3b. Open optional DSpark (dflash) 3-layer drafter BEFORE computing L1 VRAM budget!
        const auto t_dsp0 = std::chrono::steady_clock::now();
        if (!cfg_.dspark_gguf_path.empty()) {
            const DevTensor* out_w = find_dense("output.weight");
            if (!out_w) {
                err = "Ds4Engine: missing output.weight required by DSpark drafter";
                close();
                return false;
            }
            const size_t out_rb = own::cpu::traits::row_size(out_w->ggml_type, (int64_t) hp_.d_model);
            // Phase XT-10A: Auto selects Host Pinned USM on discrete GPUs with large offloaded MoE packs (e.g. B70 32 GB),
            // reclaiming ~3.55 GiB VRAM for +460..520 target L1 slots. Small synthetic tests & UMA stay on VRAM.
            bool dspark_in_host = false;
            if (cfg_.dspark_experts_tier == archi_own::ds4_dspark::DsparkExpertsTier::Host) {
                dspark_in_host = true;
            } else if (cfg_.dspark_experts_tier == archi_own::ds4_dspark::DsparkExpertsTier::Auto) {
                dspark_in_host = (!is_integrated_gpu_) && (meta_.ranked.size() > 3500u);
            }
            if (!dspark_.open(q_.get(), cfg_.dspark_gguf_path,
                              token_embd_host_.data(), token_embd_type_, token_embd_row_bytes_,
                              out_w->ptr, out_w->ggml_type, out_rb, hp_.vocab_size, err,
                              cfg_.enable_ds4_fastload, dspark_in_host, cfg_.dspark_host_staging)) {
                close();
                return false;
            }
            dspark_.set_graph_enabled(cfg_.enable_dspark_graph);
            dspark_.set_xmx_enabled(cfg_.enable_dspark_xmx);
            dspark_.set_moe_opt_enabled(cfg_.enable_ds4_moe_opt);
            dspark_.set_dense_opt_enabled(cfg_.enable_ds4_dense_opt);
            dspark_.set_verify_dp4a_enabled(cfg_.enable_ds4_verify_dp4a && !cfg_.ds4_verify_fp32_sg16);
            dspark_.set_verify_fp32_sg16_enabled(cfg_.ds4_verify_fp32_sg16);
        }
        load_dspark_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dsp0).count();

        // 4. Allocate KV caches (4 CSA2 sources + 40 SWA rings) and device scratch buffers.
        if (!alloc_kv_and_scratch(err)) {
            close();
            return false;
        }

        // 5. Decide L1 VRAM slot count within safe VRAM headroom (accounting for dense + scratch + DSpark + reserve).
        uint32_t l1_n = compute_safe_l1_slots();

        // 6. Open 3-tier Ds4ArenaSource (L1 rank reservation + Direct Pinned Host USM / RO-map L2 + L3 Dual-NVMe).
        Ds4ArenaConfig acfg{};
        acfg.l1_slot_count = l1_n;
        uint64_t l1_est_vram_bytes = 0;
        for (uint32_t r = 0; r < l1_n && r < meta_.ranked.size(); ++r) {
            l1_est_vram_bytes += meta_.expert_stride(meta_.ranked[r].first);
        }
        uint64_t req_l2_bytes = (uint64_t) ((std::max)(0.0, cfg_.l2_budget_gb) * 1024.0 * 1024.0 * 1024.0);
        uint64_t req_pin_bytes = 0;
#if defined(_WIN32)
        if (cfg_.enable_l2_os_headroom_clamp && req_l2_bytes >= (512ull << 20)) {
            MEMORYSTATUSEX ms{};
            ms.dwLength = sizeof(ms);
            if (::GlobalMemoryStatusEx(&ms)) {
                const uint64_t eng_lru_b = cfg_.engram_gguf_path.empty()
                                               ? 0ull
                                               : ((std::max<uint64_t>)(64ull, cfg_.engram_lru_mb) << 20);
                const bool want_direct_pin =
                    (cfg_.l2_pinned_budget_gb > 0.0) || (!is_integrated_gpu_ && cfg_.l2_pinned_budget_gb < 0.0);
                // Phase XT-10A: When DSpark routed experts reside in Pinned Host USM (~3.55 GiB, already deducted
                // from live `ms.ullAvailPhys` / `ms.ullAvailPageFile`), enforce >= 6.0 GiB physical RAM safety
                // margin so 64 GB machines & 51.25 GiB autoslot Job Objects stay strictly OOM-free.
                const bool dspark_host_active = (dspark_.host_pinned_bytes() > 0ull);
                const double base_res_gb = dspark_host_active ? 6.0 : (want_direct_pin ? 3.5 : 2.8);
                const uint64_t os_reserve = eng_lru_b + (uint64_t) (base_res_gb * 1024.0 * 1024.0 * 1024.0);
                const uint64_t avail = (uint64_t) ms.ullAvailPhys;
                load_avail_ram_gib_ = (double) avail / (1024.0 * 1024.0 * 1024.0);
                load_avail_commit_gib_ = (double) ms.ullAvailPageFile / (1024.0 * 1024.0 * 1024.0);
                const uint64_t raw_cap = (avail > os_reserve) ? (avail - os_reserve) : 0ull;
                const uint64_t half_gib = 512ull << 20;
                const uint64_t safe_cap = (raw_cap / half_gib) * half_gib;
                if (req_l2_bytes > safe_cap) {
                    if (cfg_.verbose) {
                        std::fprintf(stderr,
                                     "[ds4-engine] L2 budget clamped by OS headroom: req=%.2f GiB -> safe=%.2f GiB "
                                     "(avail_phys=%.2f GiB, reserve=%.2f GiB, dspark_host=%.2f GiB)\n",
                                     (double) req_l2_bytes / (1024.0 * 1024.0 * 1024.0),
                                     (double) safe_cap / (1024.0 * 1024.0 * 1024.0),
                                     (double) avail / (1024.0 * 1024.0 * 1024.0),
                                     (double) os_reserve / (1024.0 * 1024.0 * 1024.0),
                                     (double) dspark_.host_pinned_bytes() / (1024.0 * 1024.0 * 1024.0));
                    }
                    req_l2_bytes = safe_cap;
                }
                // Phase XT-4 Step 3 + XT-10A: Safe Direct Pinned Host USM budget (guards AvailPhys, System AvailCommit,
                // AND Win32 Job Object Commit Limit such as 51.25 GiB autoslot wrappers, so upcoming L1 VRAM WDDM
                // commit mirror + Engram VirtualAlloc never OOM; remaining L2 uses 0 B-commit RO file-mapping!).
                if (want_direct_pin && req_l2_bytes > 0) {
                    const uint64_t pin_phys_res = eng_lru_b + (uint64_t) ((dspark_host_active ? 6.0 : 3.5) * 1024.0 * 1024.0 * 1024.0);
                    const uint64_t pin_phys_cap = (avail > pin_phys_res) ? ((avail - pin_phys_res) / half_gib) * half_gib : 0ull;
                    uint64_t avail_commit = (uint64_t) ms.ullAvailPageFile;
                    uint64_t job_commit_cap_raw = 0ull;
                    uint64_t cur_proc_commit = 0ull;
                    {
                        JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli{};
                        DWORD jlen = 0;
                        if (::QueryInformationJobObject(nullptr, JobObjectExtendedLimitInformation, &jeli,
                                                        sizeof(jeli), &jlen)) {
                            const DWORD fl = jeli.BasicLimitInformation.LimitFlags;
                            if ((fl & JOB_OBJECT_LIMIT_PROCESS_MEMORY) && jeli.ProcessMemoryLimit > 0) {
                                job_commit_cap_raw = (uint64_t) jeli.ProcessMemoryLimit;
                            }
                            if ((fl & JOB_OBJECT_LIMIT_JOB_MEMORY) && jeli.JobMemoryLimit > 0) {
                                const uint64_t jm = (uint64_t) jeli.JobMemoryLimit;
                                job_commit_cap_raw = (job_commit_cap_raw == 0ull) ? jm : (std::min)(job_commit_cap_raw, jm);
                            }
                        }
                        if (job_commit_cap_raw > 0ull) {
                            PROCESS_MEMORY_COUNTERS_EX pmc{};
                            pmc.cb = sizeof(pmc);
                            if (::GetProcessMemoryInfo(::GetCurrentProcess(),
                                                       reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc),
                                                       sizeof(pmc))) {
                                cur_proc_commit = (uint64_t) pmc.PrivateUsage;
                            }
                            // Reserve 1.5 GiB for sibling processes inside the same Job Object (e.g. Python server).
                            const uint64_t job_used = cur_proc_commit + (1536ull << 20);
                            const uint64_t avail_job_commit =
                                (job_commit_cap_raw > job_used) ? (job_commit_cap_raw - job_used) : 0ull;
                            avail_commit = (std::min)(avail_commit, avail_job_commit);
                        }
                    }
                    const uint64_t pin_commit_res = l1_est_vram_bytes + eng_lru_b + (uint64_t) (6.0 * 1024.0 * 1024.0 * 1024.0);
                    const uint64_t pin_commit_cap = (avail_commit > pin_commit_res)
                                                        ? ((avail_commit - pin_commit_res) / half_gib) * half_gib
                                                        : 0ull;
                    uint64_t want_pin = (cfg_.l2_pinned_budget_gb < 0.0)
                                            ? req_l2_bytes
                                            : (uint64_t) (cfg_.l2_pinned_budget_gb * 1024.0 * 1024.0 * 1024.0);
                    req_pin_bytes = (std::min)({want_pin, req_l2_bytes, pin_phys_cap, pin_commit_cap});
                    if (cfg_.verbose) {
                        std::fprintf(stderr,
                                     "[ds4-engine] L2 Direct Pinned USM budget: %.2f GiB "
                                     "(phys_cap=%.2f GiB, commit_cap=%.2f GiB, avail_commit=%.2f GiB, "
                                     "job_cap=%.2f GiB, proc_commit=%.2f GiB, l1_est=%.2f GiB)\n",
                                     (double) req_pin_bytes / (1024.0 * 1024.0 * 1024.0),
                                     (double) pin_phys_cap / (1024.0 * 1024.0 * 1024.0),
                                     (double) pin_commit_cap / (1024.0 * 1024.0 * 1024.0),
                                     (double) avail_commit / (1024.0 * 1024.0 * 1024.0),
                                     (double) job_commit_cap_raw / (1024.0 * 1024.0 * 1024.0),
                                     (double) cur_proc_commit / (1024.0 * 1024.0 * 1024.0),
                                     (double) l1_est_vram_bytes / (1024.0 * 1024.0 * 1024.0));
                    }
                }
            }
        } else if (((cfg_.l2_pinned_budget_gb > 0.0) || (!is_integrated_gpu_ && cfg_.l2_pinned_budget_gb < 0.0)) &&
                   req_l2_bytes > 0) {
            // Small synthetic test mode (req_l2_bytes < 512 MiB)
            req_pin_bytes = (cfg_.l2_pinned_budget_gb < 0.0)
                                ? req_l2_bytes
                                : (std::min)(req_l2_bytes, (uint64_t) (cfg_.l2_pinned_budget_gb * 1024.0 * 1024.0 * 1024.0));
        }
#endif
        acfg.l2_budget_bytes = req_l2_bytes;
        acfg.l2_slab_bytes = 128ull << 20;
        acfg.l2_load_workers = 4;
        acfg.try_virtual_lock = true;
        if (req_pin_bytes > 0 && q_ != nullptr) {
            acfg.l2_direct_pinned_budget_bytes = req_pin_bytes;
            acfg.pinned_alloc_user = this;
            acfg.pinned_alloc_fn = [](size_t bytes, void* user) -> void* {
                auto* self = static_cast<Ds4Engine*>(user);
                if (!self || !self->q_) return nullptr;
                std::lock_guard<std::mutex> lk(self->usm_alloc_mu_);
                try {
                    return sycl::aligned_alloc_host(4096u, bytes, *self->q_);
                } catch (...) {
                    return nullptr;
                }
            };
            acfg.pinned_free_fn = [](void* ptr, void* user) {
                auto* self = static_cast<Ds4Engine*>(user);
                if (!self || !self->q_ || !ptr) return;
                std::lock_guard<std::mutex> lk(self->usm_alloc_mu_);
                try {
                    sycl::free(ptr, *self->q_);
                } catch (...) {
                }
            };
        }
        const auto t_l20 = std::chrono::steady_clock::now();
        if (!arena_.open(cfg_.pack_dir, cfg_.mirror_experts_path, acfg, err, cfg_.expert_profile_path)) {
            close();
            return false;
        }
        load_l2_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_l20).count();
        build_l2_gpu_partition();

        // 7. Direct-load L1 hot experts into B70 VRAM slot pool.
        const auto t_l10 = std::chrono::steady_clock::now();
        if (l1_n > 0u) {
            if (!load_l1_vram_experts(l1_n, err)) {
                close();
                return false;
            }
        }
        load_l1_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_l10).count();
        build_layer_dense_cache();

        // 8. Open 48-head Engram Q5_K reader (P0-2 fixed) if provided.
        if (!cfg_.engram_gguf_path.empty()) {
            Ds4EngramConfig ecfg{};
            ecfg.lru_cache_max_bytes = (std::max<uint64_t>)(64ull, cfg_.engram_lru_mb) << 20;
            const std::string mc = (std::filesystem::path(cfg_.pack_dir) / "model_config.json").string();
            const std::string tm = (std::filesystem::path(cfg_.pack_dir) / "engram_token_map.bin").string();
            if (!Ds4EngramReader::load_metadata_from_pack(mc, tm, ecfg, err)) {
                close();
                return false;
            }
            if (!engram_reader_.open(cfg_.engram_gguf_path, ecfg, err)) {
                close();
                return false;
            }
            arena_.l3_reader().attach_engram_inflight(engram_reader_.engram_inflight_atomic());
            has_engram_ = true;
        }

        // 9. Arm unmodified AD-492 ServeEvictionGuard<SyclDs4Ops, Ds4ArenaSource>, persistent CPU pool & STRP counters.
        const size_t total_exp_slots = (size_t) meta_.n_layers * meta_.n_expert;
        router_counts_.assign(total_exp_slots, 0ull);
        router_text_counts_.assign(total_exp_slots, 0ull);
        router_text_wsum_.assign(total_exp_slots, 0.0);
        router_vis_counts_.assign(total_exp_slots, 0ull);
        router_vis_wsum_.assign(total_exp_slots, 0.0);
        router_text_tokens_ = 0ull;
        router_vis_tokens_ = 0ull;
        cpu_pool_.start(cfg_.cpu_threads, cfg_.cpu_single_ccd);
#if ARCHI_DS4_HAS_SYCL_GRAPH
        ds4_graph_ok_ = true;
        doorbell_ok_ = ds4_probe_doorbell_visible(*q_);
#else
        ds4_graph_ok_ = false;
        doorbell_ok_ = false;
#endif
        init_trunk_graph_slots();
        SyclDs4Ops::active_queue() = q_.get();
        SyclDs4Ops::progress().beats.store(0);
        SyclDs4Ops::progress().busy.store(false);
        eviction_guard_ = std::make_unique<Ds4ServeEvictionGuard<SyclDs4Ops>>(arena_, is_integrated_gpu_);

        if (!cfg_.cvec_opts.files.empty()) {
            archi_own::ds4_cvec::Ds4CvecHostData host_cvec;
            if (!archi_own::ds4_cvec::load_ds4_cvec_gguf(cfg_.cvec_opts, hp_.n_layers, hp_.d_model, host_cvec, err)) {
                close();
                return false;
            }
            if (!cvec_.upload(*q_, host_cvec, err)) {
                close();
                return false;
            }
            req_cvec_on_ = true;
            req_cvec_scale1_ = 1.0f;
            req_cvec_scale2_ = 1.0f;
            if (cfg_.verbose) {
                std::fprintf(stderr, "[ds4-engine] ControlVector loaded: %s (dim=%u, rank=%d)\n",
                             cvec_.summary.c_str(), hp_.d_model, cvec_.rank);
            }
        }

        const auto st = arena_.stats();
        load_total_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_open0).count();
        load_l2_slots_ = st.l2_experts;
        load_l2_pinned_slots_ = st.l2_direct_pinned_experts;
        load_l1_slots_ = st.l1_experts;
        if (cfg_.verbose) {
            const double other_s = (std::max)(0.0, load_total_s_ - (load_dense_s_ + load_dspark_s_ + load_l2_s_ + load_l1_s_));
            std::fprintf(stderr,
                         "[DS4-LOAD] fastload=%d total_s=%.2f (dense_s=%.2f dspark_s=%.2f l2_s=%.2f l1_s=%.2f other_s=%.2f) "
                         "avail_ram_gib=%.2f avail_commit_gib=%.2f l2_slots=%u l2_pinned_slots=%u l1_slots=%u "
                         "dspark_tier=%s dspark_vram_gib=%.2f dspark_host_gib=%.2f dspark_stage=%d profile=%s\n",
                         cfg_.enable_ds4_fastload ? 1 : 0, load_total_s_, load_dense_s_, load_dspark_s_,
                         load_l2_s_, load_l1_s_, other_s, load_avail_ram_gib_, load_avail_commit_gib_,
                         load_l2_slots_, load_l2_pinned_slots_, load_l1_slots_,
                         dspark_.experts_in_host() ? "host" : "vram",
                         (double) dspark_.vram_bytes() / (1024.0 * 1024.0 * 1024.0),
                         (double) dspark_.host_pinned_bytes() / (1024.0 * 1024.0 * 1024.0),
                         dspark_.host_dma_staging() ? 1 : 0,
                         meta_.loaded_profile_path.empty() ? "default" : meta_.loaded_profile_path.c_str());
            std::fprintf(stderr,
                         "[ds4-engine] READY: dense=%.2f GiB, scratch=%.2f GiB, dspark=%.2f GiB, "
                         "L1=%u (%.2f GiB), L2=%u (%.2f GiB; pin=%.2f GiB/%u; gpu=%u/cpu=%u), L3=%u (pinned4k=%zu), "
                         "guard=%d, mirror=%d, graph(dspark=%d,ds4=%d,doorbell=%d), "
                         "xt8b(ds4_xmx=%d,dspark_xmx=%d,moe_opt=%d,fastload=%d), cpu(nt=%d,ccd1=%d), profile=%s\n",
                         (double) dense_vram_bytes_ / (1024.0 * 1024.0 * 1024.0),
                         (double) scratch_vram_bytes_ / (1024.0 * 1024.0 * 1024.0),
                         (double) dspark_.vram_bytes() / (1024.0 * 1024.0 * 1024.0),
                         st.l1_experts, (double) l1_vram_bytes_ / (1024.0 * 1024.0 * 1024.0),
                         st.l2_experts, (double) st.l2_committed_bytes / (1024.0 * 1024.0 * 1024.0),
                         (double) st.l2_direct_pinned_bytes / (1024.0 * 1024.0 * 1024.0),
                         st.l2_direct_pinned_experts,
                         l2_gpu_assigned_count_, l2_cpu_assigned_count_,
                         st.l3_experts, l3_host_slabs_.size(),
                         eviction_guard_->active() ? 1 : 0,
                         arena_.l3_reader().integrity_report().mirror_healthy ? 1 : 0,
                         dspark_.graph_active() ? 1 : 0,
                         (cfg_.enable_ds4_graph && ds4_graph_ok_ && doorbell_ok_) ? 1 : 0,
                         (cfg_.enable_ds4_doorbell && doorbell_ok_) ? 1 : 0,
                         cfg_.enable_ds4_xmx ? 1 : 0,
                         cfg_.enable_dspark_xmx ? 1 : 0,
                         cfg_.enable_ds4_moe_opt ? 1 : 0,
                         cfg_.enable_ds4_fastload ? 1 : 0,
                         cpu_pool_.size(), cpu_pool_.single_ccd() ? 1 : 0,
                         meta_.loaded_profile_path.empty() ? "default" : meta_.loaded_profile_path.c_str());
        }

        if (!cfg_.dump_dspark_calib_path.empty()) {
            dspark_calib_file_.open(cfg_.dump_dspark_calib_path, std::ios::binary | std::ios::trunc);
            if (!dspark_calib_file_) {
                err = "Ds4Engine: cannot open --dump-dspark-calib output: " + cfg_.dump_dspark_calib_path;
                close();
                return false;
            }
            const char magic[4] = {'D', 'S', '4', 'C'};
            const uint32_t hdr[3] = {1u, hp_.d_model, 32u};
            dspark_calib_file_.write(magic, 4);
            dspark_calib_file_.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
            dspark_calib_file_.flush();
            dspark_calib_records_ = 0u;
            if (cfg_.verbose) {
                std::fprintf(stderr, "[ds4-engine] Phase XT-11B DSpark calib trace dump armed: %s (D=%u, topK=32)\n",
                             cfg_.dump_dspark_calib_path.c_str(), hp_.d_model);
            }
        }

        open_ = true;
        return true;
    }

    void close() {
        if (dspark_calib_file_.is_open()) {
            dspark_calib_file_.flush();
            dspark_calib_file_.close();
            if (cfg_.verbose) {
                std::fprintf(stderr, "[ds4-engine] Phase XT-11B DSpark calib trace closed (%llu records)\n",
                             (unsigned long long) dspark_calib_records_);
            }
        }
        open_ = false;
        cpu_pool_.stop();
        eviction_guard_.reset();
        SyclDs4Ops::active_queue() = nullptr;
        engram_reader_.close();
        has_engram_ = false;

        if (q_copy_) {
            try { q_copy_->wait(); } catch (...) {}
        }
        if (q_) {
            try { q_->wait(); } catch (...) {}
        }
        // Release all in-flight Direct Pinned L2View handles BEFORE closing arena_ (and while q_ is still alive!).
        for (auto& v : stage_l2_views_) v.clear();
        // Drain all Dual-NVMe OVERLAPPED I/O BEFORE sycl::free of 4K-aligned Pinned USM slabs!
        arena_.close();
        if (q_) {
            clear_trunk_graphs();
            dspark_.close();
            free_device_resources();
        }
        ds4_graph_ok_ = false;
        doorbell_ok_ = false;
        fused_qkv_dev_.clear();
        clear_turn_checkpoints();
        l2_gpu_mask_.clear();
        l2_gpu_assigned_count_ = 0;
        l2_cpu_assigned_count_ = 0;
        token_embd_host_.clear();
        dense_dev_.clear();
        layer_dense_.clear();
        t_output_norm_ = nullptr;
        t_output_weight_ = nullptr;
        l1_dev_ptrs_.clear();
        l1_slots_.clear();
        initial_l1_entries_.clear();
        l1_slot_of_exp_.clear();
        l1_class_slots_.clear();
        l1_class_hand_.clear();
        layer_size_class_.clear();
        exp_session_hits_.clear();
        l1_round_seq_ = 0u;
        round_l1_promotions_ = 0u;
        l1_promotions_ = 0u;
        l1_dirty_ = false;
        router_counts_.clear();
        router_text_counts_.clear();
        router_text_wsum_.clear();
        router_vis_counts_.clear();
        router_vis_wsum_.clear();
        router_text_tokens_ = 0ull;
        router_vis_tokens_ = 0ull;
        q_copy_.reset();
        q_.reset();
    }

    /// Phase XT-6 Track 4 helper: filter & renormalize Top-K router selections (opt-in; 0-cost passthrough when default).
    /// Returns total experts kept across all `tc` tokens. Removed slots are marked `eid = -1, w = 0.0f`.
    static uint32_t filter_and_renorm_router_topk(uint32_t layer, uint32_t tc, uint32_t native_k,
                                                  const int32_t* in_ids, const float* in_wts,
                                                  int32_t* out_ids, float* out_wts,
                                                  uint32_t expert_used_override, float expert_cum_mass,
                                                  uint32_t expert_adapt_start_layer, uint32_t expert_min_used) noexcept {
        uint32_t total_kept = 0u;
        const uint32_t k_cap = (expert_used_override > 0u && expert_used_override < native_k)
                                   ? expert_used_override
                                   : native_k;
        const bool do_adapt = (expert_cum_mass > 0.0f && expert_cum_mass < 1.0f && layer >= expert_adapt_start_layer);
        const uint32_t min_k = (std::min)(k_cap, (std::max)(1u, expert_min_used));
        for (uint32_t t = 0; t < tc; ++t) {
            const size_t base = (size_t) t * native_k;
            uint32_t ord[16];
            const uint32_t K = (native_k <= 16u) ? native_k : 16u;
            float w_all = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                ord[k] = k;
                const float w = in_wts[base + k];
                if (w > 0.0f) w_all += w;
            }
            for (uint32_t i = 1; i < K; ++i) {
                const uint32_t key = ord[i];
                const float kw = in_wts[base + key];
                uint32_t j = i;
                while (j > 0u && in_wts[base + ord[j - 1u]] < kw) {
                    ord[j] = ord[j - 1u];
                    --j;
                }
                ord[j] = key;
            }
            uint32_t keep = k_cap;
            if (do_adapt && w_all > 0.0f) {
                float cum = 0.0f;
                const float target = expert_cum_mass * w_all;
                keep = k_cap;
                for (uint32_t i = 0; i < k_cap; ++i) {
                    const float w = in_wts[base + ord[i]];
                    if (w > 0.0f) cum += w;
                    if (i + 1u >= min_k && cum >= target) {
                        keep = i + 1u;
                        break;
                    }
                }
            }
            float w_kept = 0.0f;
            for (uint32_t i = 0; i < keep; ++i) {
                const float w = in_wts[base + ord[i]];
                if (w > 0.0f) w_kept += w;
            }
            const float scale = (w_kept > 1e-20f && w_all > 0.0f) ? (w_all / w_kept) : 1.0f;
            for (uint32_t i = 0; i < K; ++i) {
                if (i < keep) {
                    const uint32_t src = ord[i];
                    out_ids[base + i] = in_ids[base + src];
                    out_wts[base + i] = in_wts[base + src] * scale;
                } else {
                    out_ids[base + i] = -1;
                    out_wts[base + i] = 0.0f;
                }
            }
            total_kept += keep;
        }
        return total_kept;
    }

    /// Runtime configuration update (for multi-arm single-process --serve benchmark sweeps; 0 reload cost).
    void set_runtime_turbo_options(bool enable_dyn_l1, uint32_t promote_hits, bool promote_l3,
                                   uint32_t expert_used_override, float expert_cum_mass,
                                   uint32_t expert_adapt_start_layer, uint32_t expert_min_used,
                                   uint32_t promote_margin = 0u, uint32_t max_promotes_per_round = 0u,
                                   uint32_t promote_cooldown_rounds = 0u,
                                   float draft_temp_scale = 1.0f,
                                   uint32_t max_promotes_per_layer = 0u) noexcept {
        cfg_.enable_l1_dynamic_promote = enable_dyn_l1;
        cfg_.l1_promote_hits = (std::max)(1u, promote_hits);
        cfg_.l1_promote_from_l3 = promote_l3;
        cfg_.l1_promote_margin = promote_margin;
        cfg_.l1_max_promotes_per_round = max_promotes_per_round;
        cfg_.l1_max_promotes_per_layer = max_promotes_per_layer;
        cfg_.l1_promote_cooldown_rounds = promote_cooldown_rounds;
        cfg_.dspark_draft_temp_scale = (std::isfinite(draft_temp_scale) && draft_temp_scale > 0.0f)
                                           ? draft_temp_scale
                                           : 1.0f;
        cfg_.expert_used_override = expert_used_override;
        cfg_.expert_cum_mass = expert_cum_mass;
        cfg_.expert_adapt_start_layer = expert_adapt_start_layer;
        cfg_.expert_min_used = (std::max)(1u, expert_min_used);
    }

    void set_dspark_draft_temp_scale(bool auto_mode, float fixed_scale) noexcept {
        cfg_.dspark_draft_temp_scale_auto = auto_mode;
        cfg_.dspark_draft_temp_scale = (std::isfinite(fixed_scale) && fixed_scale > 0.0f) ? fixed_scale : 1.0f;
    }

    void set_dspark_tree_mode(archi_own::ds4_tree::Ds4TreeMode mode) noexcept {
        cfg_.dspark_tree_mode = mode;
    }

    void set_dspark_tree_gear_policy(archi_own::ds4_tree::Ds4TreeGearPolicy policy) noexcept {
        cfg_.dspark_tree_gear_policy = policy;
    }

    void set_dspark_tree_thresholds(const archi_own::ds4_tree::Ds4TreeThresholds& thr) noexcept {
        cfg_.dspark_tree_thr = thr;
    }

    // Phase XT-8A runtime controls (zero-reload A/B sweeps inside --serve)
    void set_graph_options(bool dspark_graph, bool ds4_graph, bool ds4_doorbell = true) noexcept {
        cfg_.enable_dspark_graph = dspark_graph;
        const bool was_ds4_g = cfg_.enable_ds4_graph;
        cfg_.enable_ds4_graph = ds4_graph;
        cfg_.enable_ds4_doorbell = ds4_doorbell;
        dspark_.set_graph_enabled(dspark_graph);
        if (was_ds4_g && !ds4_graph && open_) {
            if (q_) { try { q_->wait(); } catch (...) {} }
            clear_trunk_graphs();
            init_trunk_graph_slots();
        }
    }
    void set_cpu_single_ccd(bool single_ccd) {
        if (cfg_.cpu_single_ccd == single_ccd && cpu_pool_.single_ccd() == single_ccd) return;
        cfg_.cpu_single_ccd = single_ccd;
        if (open_) {
            cpu_pool_.start(cfg_.cpu_threads, cfg_.cpu_single_ccd);
        }
    }
    void set_l2_gpu_split_ratio(double ratio) {
        const double clamped = (std::min)(1.0, (std::max)(0.0, ratio));
        if (std::fabs(cfg_.l2_gpu_split_ratio - clamped) < 1e-9) return;
        cfg_.l2_gpu_split_ratio = clamped;
        if (open_) {
            if (q_copy_) q_copy_->wait();
            if (q_) q_->wait();
            build_l2_gpu_partition();
        }
    }
    // Phase XT-8B runtime controls (zero-reload A/B sweeps inside --serve, invalidates graphs on toggle!)
    void set_xt8b_options(bool ds4_xmx, bool dspark_xmx, bool ds4_moe_opt, bool profile_stages,
                          bool ds4_dense_opt = true) noexcept {
        const bool ds4_changed = (cfg_.enable_ds4_xmx != ds4_xmx) || (cfg_.enable_ds4_dense_opt != ds4_dense_opt);
        cfg_.enable_ds4_xmx = ds4_xmx;
        cfg_.enable_dspark_xmx = dspark_xmx;
        cfg_.enable_ds4_moe_opt = ds4_moe_opt;
        cfg_.enable_ds4_dense_opt = ds4_dense_opt;
        cfg_.enable_profile_stages = profile_stages;
        dspark_.set_xmx_enabled(dspark_xmx);
        dspark_.set_moe_opt_enabled(ds4_moe_opt);
        dspark_.set_dense_opt_enabled(ds4_dense_opt);
        if (ds4_changed && open_) {
            if (q_) { try { q_->wait(); } catch (...) {} }
            clear_trunk_graphs();
            init_trunk_graph_slots();
        }
    }
    // Phase XT-9B runtime controls (zero-reload A/B sweeps inside --serve, invalidates graphs on toggle!)
    void set_xt9b_options(bool verify_dp4a, bool lmhead_fp32, bool verify_fp32_sg16) noexcept {
        const bool changed = (cfg_.enable_ds4_verify_dp4a != verify_dp4a) ||
                             (cfg_.ds4_lmhead_fp32 != lmhead_fp32) ||
                             (cfg_.ds4_verify_fp32_sg16 != verify_fp32_sg16);
        cfg_.enable_ds4_verify_dp4a = verify_dp4a;
        cfg_.ds4_lmhead_fp32 = lmhead_fp32;
        cfg_.ds4_verify_fp32_sg16 = verify_fp32_sg16;
        dspark_.set_verify_dp4a_enabled(verify_dp4a && !verify_fp32_sg16);
        dspark_.set_verify_fp32_sg16_enabled(verify_fp32_sg16);
        if (changed && open_) {
            if (q_) { try { q_->wait(); } catch (...) {} }
            clear_trunk_graphs();
            init_trunk_graph_slots();
        }
    }
    // Phase XT-10 runtime controls (RPerSg=2, Gear-1 Mini-Tree, inline think_budget)
    void set_xt10_options(bool verify_fp32_r2, bool gear1_minitree, int32_t max_think_tokens,
                          float max_think_frac, int32_t think_start_id, int32_t think_end_id,
                          const std::vector<int32_t>* think_close_ids = nullptr) {
        const bool changed = (cfg_.ds4_verify_fp32_r2 != verify_fp32_r2);
        cfg_.ds4_verify_fp32_r2 = verify_fp32_r2;
        cfg_.enable_gear1_minitree = gear1_minitree;
        cfg_.max_think_tokens = (std::max)(0, max_think_tokens);
        cfg_.max_think_frac = (std::isfinite(max_think_frac) && max_think_frac >= 0.0f && max_think_frac <= 1.0f)
                                  ? max_think_frac
                                  : 0.0f;
        if (think_start_id >= 0) cfg_.think_start_id = think_start_id;
        if (think_end_id >= 0) cfg_.think_end_id = think_end_id;
        if (think_close_ids != nullptr) cfg_.think_close_ids = *think_close_ids;
        if (changed && open_) {
            if (q_) { try { q_->wait(); } catch (...) {} }
            clear_trunk_graphs();
            init_trunk_graph_slots();
        }
    }
    void set_think_meta_defaults(int32_t think_start_id, int32_t think_end_id) noexcept {
        if (think_start_id >= 0 && cfg_.think_start_id < 0) cfg_.think_start_id = think_start_id;
        if (think_end_id >= 0 && cfg_.think_end_id < 0) cfg_.think_end_id = think_end_id;
    }
    bool ds4_verify_dp4a_active() const noexcept { return open_ && cfg_.enable_ds4_verify_dp4a; }
    bool ds4_lmhead_fp32_active() const noexcept { return open_ && cfg_.ds4_lmhead_fp32; }
    bool ds4_verify_fp32_sg16_active() const noexcept { return open_ && cfg_.ds4_verify_fp32_sg16; }
    bool ds4_verify_fp32_r2_active() const noexcept { return open_ && cfg_.ds4_verify_fp32_sg16 && cfg_.ds4_verify_fp32_r2; }
    uint64_t dspark_host_pinned_bytes() const noexcept { return dspark_.host_pinned_bytes(); }
    bool dspark_experts_in_host() const noexcept { return dspark_.experts_in_host(); }
    bool dspark_host_dma_staging() const noexcept { return dspark_.host_dma_staging(); }
    uint64_t xmx_scratch_bytes() const noexcept { return xmx_scratch_.bytes_allocated(); }
    bool ds4_xmx_active() const noexcept { return open_ && cfg_.enable_ds4_xmx; }
    bool dspark_xmx_active() const noexcept { return open_ && cfg_.enable_dspark_xmx; }
    bool ds4_moe_opt_active() const noexcept { return open_ && cfg_.enable_ds4_moe_opt; }
    bool ds4_dense_opt_active() const noexcept { return open_ && cfg_.enable_ds4_dense_opt; }
    bool ds4_fastload_active() const noexcept { return open_ && cfg_.enable_ds4_fastload; }
    bool profile_stages_active() const noexcept { return open_ && cfg_.enable_profile_stages; }
    double load_total_s() const noexcept { return load_total_s_; }
    double load_dense_s() const noexcept { return load_dense_s_; }
    double load_dspark_s() const noexcept { return load_dspark_s_; }
    double load_l2_s() const noexcept { return load_l2_s_; }
    double load_l1_s() const noexcept { return load_l1_s_; }
    double load_avail_ram_gib() const noexcept { return load_avail_ram_gib_; }
    uint32_t load_l2_slots() const noexcept { return load_l2_slots_; }
    uint32_t load_l2_pinned_slots() const noexcept { return load_l2_pinned_slots_; }

    bool dspark_graph_active() const noexcept { return dspark_.graph_active(); }
    bool ds4_graph_active() const noexcept { return open_ && cfg_.enable_ds4_graph && ds4_graph_ok_ && doorbell_ok_; }
    bool doorbell_active() const noexcept { return open_ && (cfg_.enable_ds4_doorbell || cfg_.enable_ds4_graph) && doorbell_ok_; }
    uint32_t trunk_graph_count() const noexcept { return trunk_graph_recorded_count_; }
    bool cpu_single_ccd_active() const noexcept { return cpu_pool_.single_ccd(); }
    int cpu_pool_size() const noexcept { return cpu_pool_.size(); }

    uint64_t l1_promotions() const noexcept { return l1_promotions_; }
    bool has_cvec() const noexcept { return cvec_.loaded; }
    std::string cvec_info_summary() const { return cvec_.loaded ? cvec_.summary : std::string("off"); }

    /// Set per-request 5120d Control Vector steering state (zero-cost when disabled or unloaded).
    void set_request_cvec(bool enabled, float scale1, bool has_scale2 = false, float scale2 = 1.0f) noexcept {
        if (!cvec_.loaded || !enabled) {
            req_cvec_on_ = false;
            req_cvec_scale1_ = 0.0f;
            req_cvec_scale2_ = 0.0f;
            return;
        }
        req_cvec_on_ = true;
        req_cvec_scale1_ = std::isfinite(scale1) ? scale1 : 1.0f;
        req_cvec_scale2_ = has_scale2 ? (std::isfinite(scale2) ? scale2 : req_cvec_scale1_) : req_cvec_scale1_;
    }

    /// Lightweight drift-prevention hook: restore any L1 slots displaced by dynamic L1 promotion
    /// back to their initial STRP core experts (called on conversation reset /v1/conv/reset).
    uint32_t restore_initial_l1_core() {
        if (!open_ || l1_slots_.empty() || initial_l1_entries_.empty() || (!l1_dirty_ && l1_promotions_ == 0u)) {
            reset_l1_session_counters(true);
            return 0u;
        }
        if (q_copy_) q_copy_->wait();
        if (q_) q_->wait();
        uint32_t restored = 0u;
        std::vector<uint8_t> tmp_buf;
        for (const auto& init : initial_l1_entries_) {
            if (init.sid >= l1_slots_.size()) continue;
            L1SlotMeta& sl = l1_slots_[init.sid];
            if (sl.layer == init.layer && sl.expert == init.expert) continue;

            // Demote the currently occupying promoted expert back to its permanent L2/L3 backing.
            if (sl.layer >= 0 && sl.expert >= 0) {
                const size_t old_ge = (size_t) sl.layer * meta_.n_expert + (size_t) sl.expert;
                if (old_ge < l1_dev_ptrs_.size()) l1_dev_ptrs_[old_ge] = nullptr;
                if (old_ge < l1_slot_of_exp_.size()) l1_slot_of_exp_[old_ge] = -1;
                arena_.dynamic_demote_from_l1(sl.layer, sl.expert);
            }

            // Copy initial STRP expert back into VRAM slot (prefer zero-disk L2 view, else Dual-NVMe).
            bool copied = false;
            const size_t blob_b = (size_t) meta_.layers[(size_t) init.layer].blob_bytes;
            if (auto view = arena_.acquire_l2_view(init.layer, init.expert)) {
                q_->memcpy(sl.dev_ptr, view.data(), blob_b).wait();
                copied = true;
            } else {
                if (tmp_buf.size() < init.stride_bytes) tmp_buf.resize(init.stride_bytes);
                if (arena_.read_expert_host(init.layer, init.expert, tmp_buf.data())) {
                    q_->memcpy(sl.dev_ptr, tmp_buf.data(), blob_b).wait();
                    copied = true;
                }
            }
            if (copied) {
                const size_t new_ge = (size_t) init.layer * meta_.n_expert + (size_t) init.expert;
                sl.layer = init.layer;
                sl.expert = init.expert;
                sl.last_round = 0u;
                sl.last_promoted_round = 0u;
                sl.session_hits = 0u;
                sl.pinned_core = init.pinned_core;
                if (new_ge < l1_dev_ptrs_.size()) l1_dev_ptrs_[new_ge] = sl.dev_ptr;
                if (new_ge < l1_slot_of_exp_.size()) l1_slot_of_exp_[new_ge] = (int32_t) init.sid;
                arena_.dynamic_promote_to_l1(init.layer, init.expert, init.sid);
                ++restored;
            }
        }
        q_->wait();
        reset_l1_session_counters(true);
        return restored;
    }

    /// Capture 40-layer x 5120d 4-stream-averaged residuals from ACVI prompts (pos = T - 1, CED pruning OFF)
    /// into an ACVT v1 file compatible with tools/calibrate_cvec.py.
    bool run_cvec_tap_batch(const std::string& acvi_path, const std::string& acvt_path, std::string& err) {
        if (!open_) { err = "Ds4Engine: not open"; return false; }
        archi_own::ds4_cvec::AcviFile acvi;
        if (!archi_own::ds4_cvec::read_acvi(acvi_path, acvi, err)) return false;

        uint32_t max_len = 0u;
        for (const auto& s : acvi.samples) max_len = (std::max)(max_len, (uint32_t) s.tokens.size());
        if (max_len + acvi.max_probe_tokens >= cfg_.max_ctx) {
            err = "Ds4Engine cvec-tap: sample length (" + std::to_string(max_len) + ") + probe (" +
                  std::to_string(acvi.max_probe_tokens) + ") exceeds --max-ctx " + std::to_string(cfg_.max_ctx);
            return false;
        }

        archi_own::ds4_cvec::AcvtWriter writer;
        const uint32_t n_samples = (uint32_t) acvi.samples.size();
        if (!writer.open(acvt_path, n_samples, hp_.n_layers, hp_.d_model, acvi.max_probe_tokens,
                         archi_own::ds4_cvec::kFlagStreamAveraged, err)) {
            return false;
        }

        archi_own::ds4_cvec::Ds4TapSink sink;
        sink.init(hp_.n_layers, hp_.hc_count, hp_.d_model);
        std::vector<float> avg((size_t) hp_.n_layers * hp_.d_model, 0.0f);
        std::vector<int32_t> probe_ids(acvi.max_probe_tokens, 0);
        const bool prev_cvec_on = req_cvec_on_;
        req_cvec_on_ = false;  // Never steer while tapping raw residuals.

        auto argmax_v = [&](const std::vector<float>& lg) -> int32_t {
            int32_t best = 0;
            float bv = lg[0];
            for (uint32_t v = 1u; v < hp_.vocab_size; ++v) {
                if (lg[v] > bv) { bv = lg[v]; best = (int32_t) v; }
            }
            return best;
        };

        const uint32_t chunk_max = (std::max)(1u, cfg_.prefill_chunk);
        const auto t_begin = std::chrono::steady_clock::now();
        eviction_guard_->request_begin();
        SyclDs4Ops::progress().busy.store(true);

        bool ok_all = true;
        for (uint32_t si = 0; si < n_samples; ++si) {
            reset_kv_state();
            clear_turn_checkpoints();
            const auto& toks = acvi.samples[si].tokens;
            const size_t T = toks.size();
            sink.arm_for_pos((int32_t) (T - 1u));
            ChunkHooks hk{};
            hk.tap_sink = &sink;

            std::vector<float> last_logits;
            size_t pos0 = 0u;
            while (pos0 < T) {
                const uint32_t tc = (uint32_t) (std::min<size_t>)(chunk_max, T - pos0);
                const bool is_last = (pos0 + tc == T);
                std::vector<int32_t> eval_local;
                if (is_last && acvi.max_probe_tokens > 0u) eval_local.push_back((int32_t) (tc - 1u));
                // in_pruned_prefix=false ensures CED L21..39 never prunes pos = T - 1.
                if (!forward_chunk(toks.data() + pos0, nullptr, tc, (int32_t) pos0,
                                   /*in_pruned_prefix=*/false, 0, eval_local, last_logits, &hk, err)) {
                    ok_all = false;
                    break;
                }
                pos0 += tc;
            }
            sink.disarm();
            if (!ok_all) break;
            if (!sink.all_captured()) {
                err = "Ds4Engine cvec-tap: not all 40 layers captured in sample " + std::to_string(si);
                ok_all = false;
                break;
            }
            archi_own::ds4_cvec::average_streams_to_f32(sink.raw_stage.data(), hp_.n_layers, hp_.hc_count,
                                                        hp_.d_model, avg.data());

            if (acvi.max_probe_tokens > 0u) {
                probe_ids[0] = argmax_v(last_logits);
                const std::vector<int32_t> single_eval{0};
                for (uint32_t p = 1u; p < acvi.max_probe_tokens; ++p) {
                    const int32_t prev_tok = probe_ids[p - 1u];
                    const int32_t pos = (int32_t) (T + (size_t) (p - 1u));
                    if (!forward_chunk(&prev_tok, nullptr, 1u, pos, false, 0, single_eval, last_logits, nullptr, err)) {
                        ok_all = false;
                        break;
                    }
                    probe_ids[p] = argmax_v(last_logits);
                }
                if (!ok_all) break;
            }

            if (!writer.write_sample(probe_ids.data(), probe_ids.size(), avg.data(), avg.size(), err)) {
                ok_all = false;
                break;
            }
            const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_begin).count();
            std::fprintf(stderr, "[calib %u/%u] tokens=%zu elapsed=%.1fs\n", si + 1u, n_samples, T, elapsed_s);
            std::fflush(stderr);
        }

        SyclDs4Ops::progress().busy.store(false);
        eviction_guard_->request_end();
        req_cvec_on_ = prev_cvec_on;
        if (!ok_all) return false;
        return writer.close(err);
    }

    /// Greedy token generation from prompt token IDs (used by tools/calibrate_cvec.py Check 3 smoke test).
    bool run_tokens_generate(const std::vector<int32_t>& prompt_tokens, uint32_t max_new,
                             std::vector<int32_t>& out_tokens, std::string& err) {
        out_tokens.clear();
        if (!open_) { err = "Ds4Engine: not open"; return false; }
        if (prompt_tokens.empty()) { err = "Ds4Engine: empty prompt"; return false; }
        reset_kv_state();
        clear_turn_checkpoints();
        eviction_guard_->request_begin();
        SyclDs4Ops::progress().busy.store(true);
        std::vector<float> last_logits;
        const bool ok_pf = prefill_prompt_for_decode(prompt_tokens, last_logits, false, err);
        if (!ok_pf) {
            SyclDs4Ops::progress().busy.store(false);
            eviction_guard_->request_end();
            return false;
        }
        auto argmax_v = [&](const std::vector<float>& lg) -> int32_t {
            int32_t best = 0;
            float bv = lg[0];
            for (uint32_t v = 1u; v < hp_.vocab_size; ++v) {
                if (lg[v] > bv) { bv = lg[v]; best = (int32_t) v; }
            }
            return best;
        };
        const uint32_t eff_max = (std::max)(1u, max_new);
        int32_t next_tok = argmax_v(last_logits);
        out_tokens.push_back(next_tok);
        const std::vector<int32_t> single_eval{0};
        for (uint32_t s = 1u; s < eff_max; ++s) {
            if (next_tok == 1 || next_tok == 128805) break;
            const int32_t pos = cur_seq_pos_;
            if (!forward_chunk(&next_tok, nullptr, 1u, pos, false, 0, single_eval, last_logits, nullptr, err)) {
                SyclDs4Ops::progress().busy.store(false);
                eviction_guard_->request_end();
                return false;
            }
            next_tok = argmax_v(last_logits);
            out_tokens.push_back(next_tok);
        }
        q_->wait();
        SyclDs4Ops::progress().busy.store(false);
        eviction_guard_->request_end();
        return true;
    }

    /// Decay/reset per-expert session hit counters between independent benchmark prompts while preserving warm L1.
    void reset_l1_session_counters(bool hard_zero = false) noexcept {
        if (hard_zero) {
            std::fill(exp_session_hits_.begin(), exp_session_hits_.end(), 0u);
            for (auto& sl : l1_slots_) {
                sl.session_hits = 0u;
                sl.last_promoted_round = 0u;
            }
            l1_dirty_ = false;
        } else {
            for (auto& h : exp_session_hits_) h >>= 1;
            for (auto& sl : l1_slots_) sl.session_hits >>= 1;
        }
        round_l1_promotions_ = 0u;
        l1_promotions_ = 0u;
    }

    const Ds4HyperParams& hparams() const noexcept { return hp_; }
    const Ds4EngineConfig& config() const noexcept { return cfg_; }
    const Ds4ArenaSource& arena() const noexcept { return arena_; }
    const std::string& device_name() const noexcept { return device_name_; }
    uint64_t dense_vram_bytes() const noexcept { return dense_vram_bytes_; }
    uint64_t l1_vram_bytes() const noexcept { return l1_vram_bytes_; }
    uint64_t scratch_vram_bytes() const noexcept { return scratch_vram_bytes_; }
    bool has_dspark() const noexcept { return dspark_.is_open(); }
    uint64_t dspark_vram_bytes() const noexcept { return dspark_.vram_bytes(); }

    int64_t query_vram_free_mib() const noexcept {
        if (!q_) return 0;
        try {
            const auto dev = q_->get_device();
            if (dev.has(sycl::aspect::ext_intel_free_memory)) {
                return (int64_t)(dev.get_info<sycl::ext::intel::info::device::free_memory>() / (1024ull * 1024ull));
            }
        } catch (...) {}
        return 0;
    }

    struct ServeGenResult {
        int64_t generated = 0;
        int64_t prompt_tokens = 0;
        int64_t reused_tokens = 0;
        bool checkpoint_hit = false;
        double prompt_ms = 0.0;
        double decode_ms = 0.0;
        std::string finish = "length"; // "stop" | "length"
        int64_t drafts_accepted = 0;
        int64_t drafts_offered = 0;
        int64_t l1_hits = 0;
        int64_t l2_hits = 0;
        int64_t l3_hits = 0;
        uint32_t dspark_rounds = 0;
        double dspark_draft_ms = 0.0;
        double dspark_verify_ms = 0.0;
        double dspark_inject_ms = 0.0;
        double prof_engram_ms = 0.0;
        double prof_gpu_layer_ms = 0.0;
        double prof_prev_moe_gpu_ms = 0.0;
        double prof_dense_trunk_ms = 0.0;
        double prof_l1_submit_ms = 0.0;
        double prof_l2_gpu_ms = 0.0;
        double prof_l2_cpu_ms = 0.0;
        double prof_l3_nvme_wait_ms = 0.0;
        double prof_l3_submit_ms = 0.0;
        double prof_lm_head_ms = 0.0;
        uint64_t moe_nt_hist[6] = {};
        uint64_t dma_h2d_banks = 0;
        uint64_t dma_h2d_bytes = 0;
        uint64_t dma_h2d_overlapped_banks = 0;
        double dma_h2d_wait_ms = 0.0;
        uint64_t l1_promotions = 0;
        uint32_t first_128_steps = 0;
        double first_128_tok_s = 0.0;
        double first_128_l1_pct = 0.0;
        uint32_t steady_tail_steps = 0;
        double steady_tail_tok_s = 0.0;
        double steady_tail_l1_pct = 0.0;
        // Phase XT-7B: Adaptive Hybrid Chain/Tree telemetry
        uint64_t tree_t0_rounds = 0;
        uint64_t tree_t1_rounds = 0;
        uint64_t tree_t2_rounds = 0;
        uint64_t tree_second_branch_rescues = 0;
        uint64_t tree_total_nodes = 0;
    };

    /// Clear all host-RAM Turn-Boundary SWA-128/CSA2 KV checkpoints (explicit reset / session change).
    void clear_turn_checkpoints() noexcept {
        for (auto& cp : turn_checkpoints_) {
            cp.valid = false;
            cp.pos = 0;
            cp.tokens.clear();
            cp.dead.clear();
            cp.swa_rings_host.clear();
            cp.csa2_snaps.clear();
            cp.dspark_swa_host.clear();
            cp.has_dspark_swa = false;
        }
    }

    uint32_t valid_turn_checkpoint_count() const noexcept {
        uint32_t c = 0u;
        for (const auto& cp : turn_checkpoints_) if (cp.valid) ++c;
        return c;
    }

    void set_turn_checkpoint(bool on) noexcept { cfg_.enable_turn_checkpoint = on; }
    bool turn_checkpoint_enabled() const noexcept { return cfg_.enable_turn_checkpoint; }
    void set_dual_queue_dma(bool on) noexcept { cfg_.enable_dual_queue_dma = on; }
    bool dual_queue_dma_enabled() const noexcept { return cfg_.enable_dual_queue_dma; }

    /// Resident `--serve` generation driver supporting multimodal `.sve` injection, sampling, Language Guard v2,
    /// asynchronous STOP cancellation, Phase XT-1 Turn-Boundary SWA-128 KV checkpoints, and lossless
    /// greedy + stochastic (temperature > 0) DSpark speculative rejection sampling.
    template <class Sampler, class OnPp, class OnToken>
    bool run_serve_generation(const std::vector<int32_t>& prompt_tokens,
                              const std::vector<float>* vl_embeddings,
                              int32_t image_token_id,
                              uint32_t max_new,
                              bool use_dspark_req,
                              const std::vector<int32_t>& eos_ids,
                              const std::atomic<bool>& stop_flag,
                              Sampler& sampler,
                              OnPp&& on_pp,
                              OnToken&& on_token,
                              ServeGenResult& out,
                              std::string& err,
                              int32_t req_max_think_tokens = 0,
                              int32_t req_think_start_id = -1,
                              int32_t req_think_end_id = -1,
                              const std::vector<int32_t>* req_think_close_ids = nullptr) {
        out = ServeGenResult{};
        if (!open_) { err = "Ds4Engine: not open"; return false; }
        if (prompt_tokens.empty()) { err = "Ds4Engine: empty prompt"; return false; }
        const size_t T = prompt_tokens.size();
        if (T >= (size_t) cfg_.max_ctx) {
            err = "Ds4Engine: prompt length exceeds max_ctx";
            return false;
        }
        out.prompt_tokens = (int64_t) T;

        // Validate and map multimodal .sve rows to image_token_id positions.
        const uint32_t D = hp_.d_model;
        const bool has_vl = (vl_embeddings != nullptr && !vl_embeddings->empty());
        std::vector<uint8_t> prompt_is_dead;
        std::vector<int32_t> prompt_vl_row;
        uint32_t vl_count = 0u;
        uint64_t vl_hash = 0ull;
        if (has_vl) {
            if ((vl_embeddings->size() % D) != 0u) {
                err = "Ds4Engine: vl_embeddings size not a multiple of d_model";
                return false;
            }
            const int32_t n_vl_rows = (int32_t)(vl_embeddings->size() / D);
            vl_count = (uint32_t) n_vl_rows;
            vl_hash = hash_f32_bytes(vl_embeddings->data(), vl_embeddings->size());
            prompt_is_dead.assign(T, 0u);
            prompt_vl_row.assign(T, -1);
            int32_t k_vl = 0;
            for (size_t i = 0; i < T; ++i) {
                if (prompt_tokens[i] == image_token_id) {
                    if (k_vl >= n_vl_rows) {
                        err = "Ds4Engine: more image placeholder tokens than .sve rows";
                        return false;
                    }
                    prompt_is_dead[i] = 1u;
                    prompt_vl_row[i] = k_vl++;
                }
            }
            if (k_vl != n_vl_rows) {
                err = "Ds4Engine: image placeholder count (" + std::to_string(k_vl) +
                      ") != .sve rows (" + std::to_string(n_vl_rows) + ")";
                return false;
            }
        }

        auto is_eos = [&](int32_t tok) -> bool {
            for (int32_t e : eos_ids) if (tok == e) return true;
            return false;
        };

        l1_hits_ = l2_hits_ = l3_hits_ = 0;
        const bool active_dspark = use_dspark_req && dspark_.is_open() && (cfg_.dspark_draft_max > 0u);

        struct BusyGuard {
            archi_own::eviction_guard_b70::ServeEvictionGuard<SyclDs4Ops, Ds4ArenaSource>* guard;
            explicit BusyGuard(decltype(guard) g) : guard(g) {
                if (guard) guard->request_begin();
                SyclDs4Ops::progress().busy.store(true, std::memory_order_release);
            }
            ~BusyGuard() {
                SyclDs4Ops::progress().busy.store(false, std::memory_order_release);
                if (guard) guard->request_end();
            }
        } busy_guard(eviction_guard_.get());

        // 1. Phase XT-1 Turn-Boundary SWA-128 + CSA2 KV Checkpoint lookup & O(1) restore.
        const auto t_p0 = std::chrono::steady_clock::now();
        size_t pos0 = 0u;
        int cp_slot = -1;
        if (cfg_.enable_turn_checkpoint) {
            cp_slot = find_best_turn_checkpoint(prompt_tokens, prompt_is_dead, has_vl, vl_count, vl_hash);
        }
        if (cp_slot >= 0) {
            if (!restore_turn_checkpoint(cp_slot, active_dspark)) {
                reset_kv_state();
                clear_turn_checkpoints();
                pos0 = 0u;
            } else {
                pos0 = (size_t) cur_seq_pos_;
                out.reused_tokens = (int64_t) pos0;
                out.checkpoint_hit = true;
            }
        } else {
            reset_kv_state();
            clear_turn_checkpoints();
            pos0 = 0u;
        }

        // 2. Chunked prompt Prefill (delta-only when checkpoint hit; with optional VL injection & CED tail pruning).
        const uint32_t chunk_max = (std::max)(1u, cfg_.prefill_chunk);
        const bool want_pre_think_cp = cfg_.enable_turn_checkpoint && (T >= 2u) && (pos0 < T - 1u);
        const size_t pre_think_pos = want_pre_think_cp ? (T - 1u) : 0u;
        const size_t rem_prompt = T - pos0;
        const size_t swa_keep_need = (size_t) hp_.swa_window + (want_pre_think_cp ? 1u : 0u);
        const bool do_prune = cfg_.enable_ced_prune && (rem_prompt > swa_keep_need);
        const size_t keep_start = do_prune ? (T - swa_keep_need) : pos0;
        const size_t dspark_min_pos = (T > (size_t) hp_.swa_window) ? (T - (size_t) hp_.swa_window) : 0u;
        std::vector<float> last_logits;
        std::vector<float> chunk_vl_emb;

        while (pos0 < T) {
            if (stop_flag.load(std::memory_order_acquire)) {
                out.finish = "stop";
                out.prompt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_p0).count();
                return true;
            }
            const bool in_pruned_prefix = do_prune && (pos0 < keep_start);
            size_t seg_end = in_pruned_prefix ? keep_start : T;
            if (want_pre_think_cp && pos0 < pre_think_pos && seg_end > pre_think_pos) {
                seg_end = pre_think_pos;
            }
            const uint32_t tc = (uint32_t)(std::min<size_t>)(chunk_max, seg_end - pos0);
            const bool is_last_chunk = (pos0 + tc == T);
            std::vector<int32_t> eval_local;
            if (is_last_chunk) eval_local.push_back((int32_t)(tc - 1u));
            const int32_t swa_min_dec = do_prune ? (int32_t) keep_start : 0;

            const uint8_t* chunk_dead = nullptr;
            const float* chunk_emb_ptr = nullptr;
            if (has_vl) {
                bool any_dead = false;
                for (uint32_t i = 0; i < tc; ++i) {
                    if (prompt_is_dead[pos0 + i] != 0u) { any_dead = true; break; }
                }
                if (any_dead) {
                    chunk_dead = prompt_is_dead.data() + pos0;
                    chunk_vl_emb.assign((size_t) tc * D, 0.0f);
                    for (uint32_t i = 0; i < tc; ++i) {
                        const int32_t row = prompt_vl_row[pos0 + i];
                        if (row >= 0) {
                            std::memcpy(chunk_vl_emb.data() + (size_t) i * D,
                                        vl_embeddings->data() + (size_t) row * D,
                                        (size_t) D * sizeof(float));
                        }
                    }
                    chunk_emb_ptr = chunk_vl_emb.data();
                }
            }

            if (!forward_chunk(prompt_tokens.data() + pos0, chunk_dead, tc, (int32_t) pos0,
                               in_pruned_prefix, swa_min_dec, eval_local, last_logits, nullptr, err,
                               chunk_emb_ptr)) {
                return false;
            }
            if (active_dspark && !in_pruned_prefix && last_dspark_feat_count_ > 0u &&
                (pos0 + tc > dspark_min_pos)) {
                if (!dspark_.inject_context(dev_dspark_feats_, last_dspark_feat_pos0_, last_dspark_feat_count_, err)) {
                    return false;
                }
            }
            pos0 += tc;
            if (want_pre_think_cp && pos0 == pre_think_pos) {
                (void) save_turn_checkpoint(has_vl, vl_count, vl_hash, active_dspark);
            }
            const double p_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_p0).count();
            on_pp((int64_t) pos0, (int64_t) T, p_ms);
        }
        q_->wait();
        out.prompt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_p0).count();

        if (max_new == 0u || stop_flag.load(std::memory_order_acquire)) {
            out.finish = "stop";
            return true;
        }

        // Track recent tokens for repetition/frequency/presence penalties (prompt tail + generated).
        std::vector<int32_t> recent_tokens;
        {
            const size_t keep_p = (std::min<size_t>)(T, 256u);
            recent_tokens.reserve(keep_p + max_new);
            recent_tokens.insert(recent_tokens.end(), prompt_tokens.end() - (ptrdiff_t) keep_p, prompt_tokens.end());
        }

        const auto t_d0 = std::chrono::steady_clock::now();
        int32_t next_tok = sampler.sample_one(last_logits.data(), recent_tokens);
        on_token(next_tok);
        sampler.on_committed_token(next_tok);
        recent_tokens.push_back(next_tok);
        out.generated = 1;

        if (is_eos(next_tok)) {
            out.finish = "stop";
            out.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_d0).count();
            out.l1_hits = (int64_t) l1_hits_;
            out.l2_hits = (int64_t) l2_hits_;
            out.l3_hits = (int64_t) l3_hits_;
            return true;
        }

        const uint32_t max_steps_ctx = (cfg_.max_ctx > (uint32_t) T) ? (cfg_.max_ctx - (uint32_t) T) : 1u;
        const uint32_t eff_max_new = (std::min)(max_new, max_steps_ctx);

        // Phase XT-10E: Native inline thinking budget close state (zero re-prefill, zero restart).
        int32_t eff_think_budget = (req_max_think_tokens > 0) ? req_max_think_tokens : cfg_.max_think_tokens;
        if (eff_think_budget <= 0 && cfg_.max_think_frac > 0.0f && eff_max_new >= 4u) {
            eff_think_budget = (std::max)(1, (int32_t) ((double) eff_max_new * (double) cfg_.max_think_frac));
        }
        const int32_t eff_think_start_id = (req_think_start_id >= 0) ? req_think_start_id : cfg_.think_start_id;
        const int32_t eff_think_end_id = (req_think_end_id >= 0) ? req_think_end_id : cfg_.think_end_id;
        std::vector<int32_t> eff_think_close_seq;
        if (req_think_close_ids != nullptr && !req_think_close_ids->empty()) {
            eff_think_close_seq = *req_think_close_ids;
        } else if (!cfg_.think_close_ids.empty()) {
            eff_think_close_seq = cfg_.think_close_ids;
        } else if (eff_think_end_id >= 0) {
            eff_think_close_seq.push_back(eff_think_end_id);
        }
        bool in_think = false;
        bool think_closed = false;
        int32_t think_tokens_emitted = 0;
        if (eff_think_budget > 0 && eff_think_end_id >= 0 && !eff_think_close_seq.empty()) {
            for (int32_t pt : prompt_tokens) {
                if (eff_think_start_id >= 0 && pt == eff_think_start_id) {
                    in_think = true;
                } else if (pt == eff_think_end_id) {
                    in_think = false;
                }
            }
            if (eff_think_start_id >= 0 && next_tok == eff_think_start_id) {
                in_think = true;
            } else if (next_tok == eff_think_end_id) {
                in_think = false;
                think_closed = true;
            } else if (in_think) {
                ++think_tokens_emitted;
            }
        }
        auto note_think_token = [&](int32_t tok) noexcept {
            if (eff_think_budget <= 0 || eff_think_end_id < 0 || think_closed) return;
            if (eff_think_start_id >= 0 && tok == eff_think_start_id) {
                in_think = true;
            } else if (tok == eff_think_end_id) {
                in_think = false;
                think_closed = true;
            } else if (in_think) {
                ++think_tokens_emitted;
            }
        };
        auto think_budget_reached = [&]() noexcept -> bool {
            return (eff_think_budget > 0 && in_think && !think_closed &&
                    !eff_think_close_seq.empty() && think_tokens_emitted >= eff_think_budget);
        };
        auto perform_inline_think_close = [&](int32_t& pending_tok, bool inject_dspark_ctx, bool& hit_end) -> bool {
            in_think = false;
            think_closed = true;
            const uint32_t rem_now = (eff_max_new > (uint32_t) out.generated)
                                         ? (eff_max_new - (uint32_t) out.generated)
                                         : 0u;
            if (rem_now == 0u || stop_flag.load(std::memory_order_acquire)) {
                hit_end = true;
                return true;
            }
            const size_t n_close = (std::min<size_t>)(eff_think_close_seq.size(), (size_t) rem_now);
            std::vector<int32_t> chunk_toks;
            chunk_toks.reserve(1u + n_close);
            chunk_toks.push_back(pending_tok);
            for (size_t ci = 0u; ci < n_close; ++ci) {
                const int32_t ct = eff_think_close_seq[ci];
                chunk_toks.push_back(ct);
                on_token(ct);
                sampler.on_committed_token(ct);
                recent_tokens.push_back(ct);
                ++out.generated;
            }
            if ((uint32_t) out.generated >= eff_max_new || stop_flag.load(std::memory_order_acquire)) {
                if (stop_flag.load(std::memory_order_acquire)) out.finish = "stop";
                hit_end = true;
                return true;
            }
            const int32_t pos_c0 = cur_seq_pos_;
            const uint32_t c_len = (uint32_t) chunk_toks.size();
            if ((uint32_t) pos_c0 + c_len > cfg_.max_ctx) {
                hit_end = true;
                return true;
            }
            std::vector<int32_t> eval_last{ (int32_t) (c_len - 1u) };
            std::vector<float> close_logits;
            if (!forward_chunk(chunk_toks.data(), nullptr, c_len, pos_c0, false, 0, eval_last, close_logits,
                               nullptr, err)) {
                return false;
            }
            if (inject_dspark_ctx && dspark_.is_open() && last_dspark_feat_count_ > 0u) {
                if (!dspark_.inject_context(dev_dspark_feats_, last_dspark_feat_pos0_, last_dspark_feat_count_, err)) {
                    return false;
                }
            }
            const int32_t body_tok = sampler.sample_one(close_logits.data(), recent_tokens);
            on_token(body_tok);
            sampler.on_committed_token(body_tok);
            recent_tokens.push_back(body_tok);
            ++out.generated;
            pending_tok = body_tok;
            if (is_eos(body_tok) || (uint32_t) out.generated >= eff_max_new ||
                stop_flag.load(std::memory_order_acquire)) {
                if (is_eos(body_tok) || stop_flag.load(std::memory_order_acquire)) out.finish = "stop";
                hit_end = true;
            }
            return true;
        };
        const uint64_t dec_l1_0 = l1_hits_, dec_l2_0 = l2_hits_, dec_l3_0 = l3_hits_;
        const uint64_t dec_l1_prom_0 = l1_promotions_;
        prof_engram_ms_ = prof_gpu_layer_ms_ = prof_prev_moe_gpu_ms_ = prof_dense_trunk_ms_ = 0.0;
        prof_l1_submit_ms_ = prof_l2_gpu_ms_ = 0.0;
        prof_l2_cpu_ms_ = prof_l3_nvme_wait_ms_ = prof_l3_submit_ms_ = prof_lm_head_ms_ = 0.0;
        prof_moe_nt_hist_.fill(0u);
        dma_h2d_banks_ = 0;
        dma_h2d_bytes_ = 0;
        dma_h2d_overlapped_banks_ = 0;
        dma_h2d_wait_ms_ = 0.0;
        struct ServeProfScope {
            bool& flag;
            explicit ServeProfScope(bool& f) : flag(f) { flag = true; }
            ~ServeProfScope() { flag = false; }
        } serve_prof_scope(prof_active_);
        bool snap_128_done = false;
        uint32_t snap_128_steps = 0u;
        double snap_128_ms = 0.0;
        uint64_t snap_128_l1 = 0u, snap_128_l2 = 0u, snap_128_l3 = 0u;
        auto maybe_snap_128 = [&]() {
            if (!snap_128_done && eff_max_new >= 256u && out.generated >= 129) {
                snap_128_done = true;
                snap_128_steps = (uint32_t) (out.generated - 1);
                snap_128_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_d0).count();
                snap_128_l1 = l1_hits_ - dec_l1_0;
                snap_128_l2 = l2_hits_ - dec_l2_0;
                snap_128_l3 = l3_hits_ - dec_l3_0;
            }
        };

        // Optional read-only 500-token telemetry to stderr when ARCHI_DS4_SERVE_TELEMETRY=1 (default OFF; 0 impact on math/stdout).
        const bool serve_tel = (std::getenv("ARCHI_DS4_SERVE_TELEMETRY") != nullptr &&
                                std::getenv("ARCHI_DS4_SERVE_TELEMETRY")[0] == '1');
        int64_t next_tel_gen = 500;
        int64_t prev_tel_acc = 0;
        int64_t prev_tel_off = 0;
        auto maybe_emit_tel = [&](bool force) {
            if (!serve_tel) return;
            if (!force && out.generated < next_tel_gen) return;
            while (next_tel_gen <= out.generated) next_tel_gen += 500;
            const auto ast = arena_.stats();
            const auto pm = archi_own::ds4_io::sample_process_mem();
            const int64_t d_acc = out.drafts_accepted - prev_tel_acc;
            const int64_t d_off = out.drafts_offered - prev_tel_off;
            prev_tel_acc = out.drafts_accepted;
            prev_tel_off = out.drafts_offered;
            const double alpha_tot = (out.drafts_offered > 0)
                                         ? ((double) out.drafts_accepted / (double) out.drafts_offered)
                                         : 0.0;
            const double alpha_seg = (d_off > 0) ? ((double) d_acc / (double) d_off) : 0.0;
            std::fprintf(stderr,
                         "[ds4-serve-telemetry] gen=%lld pos0=%d ws_gib=%.4f priv_gib=%.4f "
                         "l2_yielded=%llu l2_slabs_live=%u "
                         "dspark_acc=%lld dspark_off=%lld alpha_tot=%.4f delta_acc=%lld delta_off=%lld alpha_seg=%.4f "
                         "vram_free_mib=%.1f\n",
                         (long long) out.generated, (int) cur_seq_pos_,
                         (double) pm.working_set_bytes / (1024.0 * 1024.0 * 1024.0),
                         (double) pm.private_bytes / (1024.0 * 1024.0 * 1024.0),
                         (unsigned long long) ast.l2_yielded_bytes, (unsigned) ast.l2_slabs_live,
                         (long long) out.drafts_accepted, (long long) out.drafts_offered, alpha_tot,
                         (long long) d_acc, (long long) d_off, alpha_seg,
                         (double) query_vram_free_mib());
            std::fflush(stderr);
        };

        if (!active_dspark) {
            const std::vector<int32_t> single_eval{0};
            while ((uint32_t) out.generated < eff_max_new) {
                if (stop_flag.load(std::memory_order_acquire)) {
                    out.finish = "stop";
                    break;
                }
                if (think_budget_reached()) {
                    bool hit_end = false;
                    if (!perform_inline_think_close(next_tok, false, hit_end)) return false;
                    maybe_emit_tel(false);
                    if (hit_end) break;
                    continue;
                }
                const int32_t pos = cur_seq_pos_;
                if (!forward_chunk(&next_tok, nullptr, 1u, pos, false, 0, single_eval, last_logits, nullptr, err)) {
                    return false;
                }
                next_tok = sampler.sample_one(last_logits.data(), recent_tokens);
                on_token(next_tok);
                sampler.on_committed_token(next_tok);
                note_think_token(next_tok);
                recent_tokens.push_back(next_tok);
                ++out.generated;
                maybe_emit_tel(false);
                if (is_eos(next_tok)) {
                    out.finish = "stop";
                    break;
                }
            }
        } else {
            int32_t anchor_tok = next_tok;
            std::vector<int32_t> draft_toks;
            std::vector<float> draft_confs;
            std::vector<int32_t> eval_local;
            std::vector<float> win_logits;
            using DistT = typename Sampler::DistType;
            std::array<DistT, 8> node_draft_dists;
            std::vector<int32_t> draft_recent;
            DistT target_dist;
            const bool greedy_mode = sampler.is_greedy();
            const bool fast_greedy_tree = greedy_mode && !sampler.has_active_modifiers();

            const uint32_t dyn_gear_cap = (cfg_.dspark_draft_max >= 4u) ? 7u : cfg_.dspark_draft_max;
            archi_own::ds4_tree::Ds4TreeGearController::Config gear_cfg{};
            gear_cfg.max_draft_cap = dyn_gear_cap;
            gear_cfg.enable_gear1_minitree = cfg_.enable_gear1_minitree;
            archi_own::ds4_tree::Ds4TreeGearController gear_ctrl(gear_cfg);
            while ((uint32_t) out.generated < eff_max_new) {
                if (stop_flag.load(std::memory_order_acquire)) {
                    out.finish = "stop";
                    break;
                }
                if (think_budget_reached()) {
                    bool hit_end = false;
                    if (!perform_inline_think_close(anchor_tok, true, hit_end)) return false;
                    maybe_snap_128();
                    maybe_emit_tel(false);
                    if (hit_end) break;
                    continue;
                }
                const auto t_round0 = std::chrono::steady_clock::now();
                const uint32_t rem = eff_max_new - (uint32_t) out.generated;
                const int32_t pos0_cur = cur_seq_pos_;
                const bool ctx_ok_for_tree = ((uint32_t) pos0_cur + 8u <= cfg_.max_ctx);
                const bool use_dyn_gear = ctx_ok_for_tree &&
                    (cfg_.dspark_tree_mode == archi_own::ds4_tree::Ds4TreeMode::Auto) &&
                    (cfg_.dspark_tree_gear_policy == archi_own::ds4_tree::Ds4TreeGearPolicy::Dynamic);
                archi_own::ds4_tree::Ds4TreeGearDecision gear_dec{};
                uint32_t n_draft_req = (rem > 1u)
                                           ? (std::min)({cfg_.dspark_draft_max, dspark_.hparams().block_size, rem - 1u})
                                           : 0u;
                auto eff_tree_mode = ctx_ok_for_tree
                                         ? cfg_.dspark_tree_mode
                                         : archi_own::ds4_tree::Ds4TreeMode::Off;
                if (use_dyn_gear && rem > 1u) {
                    gear_dec = gear_ctrl.decide();
                    n_draft_req = gear_dec.bypass_dspark ? 0u : (std::min)(gear_dec.max_draft, rem - 1u);
                    eff_tree_mode = gear_dec.mode;
                }

                archi_own::ds4_dspark::DsparkSyclDrafter::DsparkTreeDraftResult tree_res{};
                tree_res.W = 1u;
                tree_res.win_toks[0] = anchor_tok;
                tree_res.node_confs[0] = 1.0f;
                tree_res.meta = archi_own::ds4_tree::make_linear_tree_meta(1u);
                tree_res.topology = archi_own::ds4_tree::Ds4TreeTopology::T0_Linear;

                if (n_draft_req > 0u) {
                    const auto td0 = std::chrono::steady_clock::now();
                    if (eff_tree_mode == archi_own::ds4_tree::Ds4TreeMode::Off) {
                        draft_toks.clear();
                        draft_confs.clear();
                        if (greedy_mode) {
                            if (!dspark_.draft_block(anchor_tok, pos0_cur, n_draft_req, cfg_.dspark_p_min,
                                                     draft_toks, draft_confs, err, nullptr, cfg_.dspark_p_min_decay)) {
                                return false;
                            }
                        } else {
                            draft_recent = recent_tokens;
                            const float t_target = sampler.temperature();
                            const float draft_scale = archi_own::ds4_tree::resolve_dspark_draft_temp_scale(
                                t_target, cfg_.dspark_draft_temp_scale_auto, cfg_.dspark_draft_temp_scale);
                            const float t_draft = (draft_scale != 1.0f)
                                                      ? (std::max)(0.05f, t_target * draft_scale)
                                                      : -1.0f;
                            auto sample_step = [&](uint32_t step_i, const float* raw_draft_logits, uint32_t /*v*/) -> int32_t {
                                DistT q_j;
                                sampler.compute_distribution(raw_draft_logits, draft_recent, q_j, t_draft);
                                const int32_t x_j = sampler.sample_from_dist(q_j);
                                draft_recent.push_back(x_j);
                                if (1u + step_i < 8u) node_draft_dists[1u + step_i] = std::move(q_j);
                                return x_j;
                            };
                            if (!dspark_.draft_block_stochastic(anchor_tok, pos0_cur, n_draft_req, cfg_.dspark_p_min,
                                                                sample_step, draft_toks, draft_confs, err,
                                                                cfg_.dspark_p_min_decay)) {
                                return false;
                            }
                        }
                        tree_res.W = 1u + (uint32_t) draft_toks.size();
                        for (uint32_t j = 0u; j < (uint32_t) draft_toks.size(); ++j) {
                            tree_res.win_toks[1u + j] = draft_toks[j];
                            tree_res.node_confs[1u + j] = draft_confs[j];
                        }
                        tree_res.meta = archi_own::ds4_tree::make_linear_tree_meta(tree_res.W);
                        tree_res.topology = archi_own::ds4_tree::Ds4TreeTopology::T0_Linear;
                    } else if (fast_greedy_tree) {
                        auto eff_thr = cfg_.dspark_tree_thr;
                        if (use_dyn_gear && gear_dec.lean_minitree) {
                            eff_thr.p_branch_min = (std::max)(eff_thr.p_branch_min, 0.22f);
                            eff_thr.top2_trigger_prob = (std::max)(eff_thr.top2_trigger_prob, 0.24f);
                        }
                        if (!dspark_.draft_tree(anchor_tok, pos0_cur, n_draft_req, cfg_.dspark_p_min,
                                                cfg_.dspark_p_min_decay, eff_tree_mode, eff_thr,
                                                tree_res, err)) {
                            return false;
                        }
                    } else {
                        // Phase XT-7B: Lossless Stochastic (or modifier-aware Greedy) Hybrid Chain/Tree drafting.
                        // Uses exact ancestor-path `recent_tokens` (never mixes sibling tokens!) and without-replacement Q^(2).
                        const float t_target = sampler.temperature();
                        const float draft_scale = archi_own::ds4_tree::resolve_dspark_draft_temp_scale(
                            t_target, cfg_.dspark_draft_temp_scale_auto, cfg_.dspark_draft_temp_scale);
                        const float t_draft = (!greedy_mode && draft_scale != 1.0f)
                                                  ? (std::max)(0.05f, t_target * draft_scale)
                                                  : -1.0f;
                        auto sample_node = [&](uint32_t parent_idx, uint32_t /*slot_s*/,
                                               const float* raw_draft_logits, uint32_t /*v*/,
                                               bool allow_branch, float top2_trig, float p_br_min,
                                               bool force_br, float conf_cur, float conf_lin_hi,
                                               uint32_t next_node_idx,
                                               int32_t& out_tok1, bool& out_spawn_2, int32_t& out_tok2) {
                            // Build exact ancestor path tokens for `parent_idx` (anchor_tok is already at recent_tokens.back()).
                            draft_recent = recent_tokens;
                            if (parent_idx > 0u) {
                                int32_t chain[8];
                                uint32_t clen = 0u;
                                int32_t cur = (int32_t) parent_idx;
                                while (cur > 0 && clen < 8u) {
                                    chain[clen++] = tree_res.win_toks[cur];
                                    cur = (int32_t) tree_res.meta.parent[cur];
                                }
                                for (uint32_t k = clen; k > 0u; --k) {
                                    draft_recent.push_back(chain[k - 1u]);
                                }
                            }
                            out_spawn_2 = false;
                            out_tok2 = 0;
                            if (greedy_mode) {
                                out_tok1 = sampler.sample_one(raw_draft_logits, draft_recent);
                                return;
                            }
                            DistT q1;
                            sampler.compute_distribution(raw_draft_logits, draft_recent, q1, t_draft);
                            out_tok1 = sampler.sample_from_dist(q1);
                            if (next_node_idx < 8u) node_draft_dists[next_node_idx] = q1;
                            if (allow_branch && next_node_idx + 1u < 8u) {
                                DistT q2;
                                double rem_top = 0.0;
                                const bool has_q2 = Sampler::build_without_replacement_dist(q1, out_tok1, q2, rem_top);
                                const bool want_br = force_br || (conf_cur < conf_lin_hi) || (rem_top >= (double) top2_trig);
                                if (has_q2 && want_br && (force_br || rem_top >= (double) p_br_min)) {
                                    out_tok2 = sampler.sample_from_dist(q2);
                                    node_draft_dists[next_node_idx + 1u] = std::move(q2);
                                    out_spawn_2 = true;
                                }
                            }
                        };
                        auto eff_thr_st = cfg_.dspark_tree_thr;
                        if (use_dyn_gear && gear_dec.lean_minitree) {
                            eff_thr_st.p_branch_min = (std::max)(eff_thr_st.p_branch_min, 0.22f);
                            eff_thr_st.top2_trigger_prob = (std::max)(eff_thr_st.top2_trigger_prob, 0.24f);
                        }
                        if (!dspark_.draft_tree_stochastic(anchor_tok, pos0_cur, n_draft_req, cfg_.dspark_p_min,
                                                           cfg_.dspark_p_min_decay, eff_tree_mode,
                                                           eff_thr_st, sample_node, tree_res, err)) {
                            return false;
                        }
                    }
                    out.dspark_draft_ms += std::chrono::duration<double, std::milli>(
                                               std::chrono::steady_clock::now() - td0)
                                               .count();
                }

                const uint32_t W = tree_res.W;
                const uint32_t m = (W > 0u) ? (W - 1u) : 0u;
                eval_local.resize(W);
                for (uint32_t j = 0u; j < W; ++j) eval_local[j] = (int32_t) j;

                const auto tv0 = std::chrono::steady_clock::now();
                begin_speculative_verify_l1_tracking(use_dyn_gear && W > 1u, W, use_dyn_gear && gear_dec.demoted_l1_guard);
                if (!forward_chunk(tree_res.win_toks, nullptr, W, pos0_cur, false, 0, eval_local, win_logits,
                                   nullptr, err, nullptr, &tree_res.meta)) {
                    end_speculative_verify_l1_tracking();
                    return false;
                }
                out.dspark_verify_ms += std::chrono::duration<double, std::milli>(
                                            std::chrono::steady_clock::now() - tv0)
                                            .count();

                uint32_t path[8] = {0u};
                uint32_t n_keep = 1u;
                uint32_t n_accept = 0u;
                int32_t bonus_tok = -1;
                bool hit_stop_or_eos = false;
                uint32_t u = 0u;

                while (true) {
                    uint32_t children[8];
                    uint32_t n_ch = 0u;
                    for (uint32_t c = u + 1u; c < W; ++c) {
                        if (tree_res.meta.parent[c] == (int8_t) u) {
                            children[n_ch++] = c;
                        }
                    }
                    const float* tgt_logits_u = win_logits.data() + (size_t) u * hp_.vocab_size;
                    if (n_ch == 0u) {
                        bonus_tok = sampler.sample_one(tgt_logits_u, recent_tokens);
                        on_token(bonus_tok);
                        sampler.on_committed_token(bonus_tok);
                        note_think_token(bonus_tok);
                        recent_tokens.push_back(bonus_tok);
                        ++out.generated;
                        if (is_eos(bonus_tok) || (uint32_t) out.generated >= eff_max_new ||
                            stop_flag.load(std::memory_order_acquire)) {
                            if (is_eos(bonus_tok) || stop_flag.load(std::memory_order_acquire)) out.finish = "stop";
                            hit_stop_or_eos = true;
                        }
                        break;
                    }

                    int hit_ci = -1;
                    int32_t chosen_tok = -1;
                    if (greedy_mode) {
                        chosen_tok = sampler.sample_one(tgt_logits_u, recent_tokens);
                        for (uint32_t ci = 0u; ci < n_ch; ++ci) {
                            if (tree_res.win_toks[children[ci]] == chosen_tok) {
                                hit_ci = (int) ci;
                                break;
                            }
                        }
                        if (dspark_calib_file_.is_open() && n_ch > 0u) {
                            const uint32_t c0 = children[0];
                            const uint32_t i_beg = dspark_.hparams().sample_from_anchor ? 0u : 1u;
                            const uint32_t depth_c0 = (uint32_t) tree_res.meta.pos_off[c0];
                            if (depth_c0 >= 1u) {
                                dump_dspark_calib_record(tree_res.win_toks[u], tree_res.win_toks[c0], chosen_tok,
                                                         (tree_res.win_toks[c0] == chosen_tok) ? 1u : 0u,
                                                         i_beg + depth_c0 - 1u, tree_res.node_confs[c0]);
                            }
                        }
                    } else {
                        sampler.compute_distribution(tgt_logits_u, recent_tokens, target_dist);
                        int32_t c_toks[8];
                        DistT c_dists[8];
                        for (uint32_t ci = 0u; ci < n_ch; ++ci) {
                            c_toks[ci] = tree_res.win_toks[children[ci]];
                            c_dists[ci] = node_draft_dists[children[ci]];
                        }
                        hit_ci = sampler.speculative_accept_or_resample_multi(target_dist, c_toks, c_dists, n_ch, chosen_tok);
                    }

                    on_token(chosen_tok);
                    sampler.on_committed_token(chosen_tok);
                    note_think_token(chosen_tok);
                    recent_tokens.push_back(chosen_tok);
                    ++out.generated;

                    // Phase XT-10E: Stop accepting further speculative drafts once think_budget is met.
                    if (think_budget_reached()) {
                        bonus_tok = chosen_tok;
                        if (is_eos(chosen_tok) || (uint32_t) out.generated >= eff_max_new ||
                            stop_flag.load(std::memory_order_acquire)) {
                            if (is_eos(chosen_tok) || stop_flag.load(std::memory_order_acquire)) out.finish = "stop";
                            hit_stop_or_eos = true;
                        }
                        break;
                    }

                    if (hit_ci >= 0) {
                        if (hit_ci > 0) ++out.tree_second_branch_rescues;
                        ++n_accept;
                        const uint32_t next_u = children[(uint32_t) hit_ci];
                        path[n_keep++] = next_u;
                        u = next_u;
                        if (is_eos(chosen_tok) || (uint32_t) out.generated >= eff_max_new ||
                            stop_flag.load(std::memory_order_acquire)) {
                            if (is_eos(chosen_tok) || stop_flag.load(std::memory_order_acquire)) out.finish = "stop";
                            hit_stop_or_eos = true;
                            bonus_tok = chosen_tok;
                            break;
                        }
                    } else {
                        bonus_tok = chosen_tok;
                        if (is_eos(chosen_tok) || (uint32_t) out.generated >= eff_max_new ||
                            stop_flag.load(std::memory_order_acquire)) {
                            if (is_eos(chosen_tok) || stop_flag.load(std::memory_order_acquire)) out.finish = "stop";
                            hit_stop_or_eos = true;
                        }
                        break;
                    }
                }

                commit_verified_prefix_tree(pos0_cur, path, n_keep, tree_res.meta);
                out.drafts_offered += (int64_t) m;
                out.drafts_accepted += (int64_t) n_accept;
                out.tree_total_nodes += (uint64_t) m;
                if (tree_res.topology == archi_own::ds4_tree::Ds4TreeTopology::T1_RootBranch) ++out.tree_t1_rounds;
                else if (tree_res.topology == archi_own::ds4_tree::Ds4TreeTopology::T2_Depth1Branch) ++out.tree_t2_rounds;
                else ++out.tree_t0_rounds;
                ++out.dspark_rounds;
                maybe_snap_128();
                maybe_emit_tel(false);

                if (hit_stop_or_eos || (uint32_t) out.generated >= eff_max_new) break;
                const auto ti0 = std::chrono::steady_clock::now();
                if (!dspark_.inject_context(dev_dspark_feats_, pos0_cur, n_keep, err)) {
                    return false;
                }
                out.dspark_inject_ms += std::chrono::duration<double, std::milli>(
                                            std::chrono::steady_clock::now() - ti0)
                                            .count();
                if (use_dyn_gear) {
                    const double round_ms = std::chrono::duration<double, std::milli>(
                                                std::chrono::steady_clock::now() - t_round0)
                                                .count();
                    gear_ctrl.observe_round(gear_dec.gear, m, n_accept, round_ms);
                }
                anchor_tok = bonus_tok;
            }
        }

        q_->wait();
        // Save turn-end committed KV checkpoint (covers drop_thinking=False / Tool Calling continuation turns!).
        if (cfg_.enable_turn_checkpoint && !stop_flag.load(std::memory_order_acquire) &&
            cur_seq_pos_ > (int32_t) pre_think_pos) {
            (void) save_turn_checkpoint(has_vl, vl_count, vl_hash, active_dspark);
        }
        maybe_emit_tel(true);
        out.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_d0).count();
        out.l1_hits = (int64_t) l1_hits_;
        out.l2_hits = (int64_t) l2_hits_;
        out.l3_hits = (int64_t) l3_hits_;
        out.l1_promotions = (l1_promotions_ >= dec_l1_prom_0) ? (l1_promotions_ - dec_l1_prom_0) : l1_promotions_;
        out.prof_engram_ms = prof_engram_ms_;
        out.prof_gpu_layer_ms = prof_gpu_layer_ms_;
        out.prof_prev_moe_gpu_ms = prof_prev_moe_gpu_ms_;
        out.prof_dense_trunk_ms = prof_dense_trunk_ms_;
        out.prof_l1_submit_ms = prof_l1_submit_ms_;
        out.prof_l2_gpu_ms = prof_l2_gpu_ms_;
        out.prof_l2_cpu_ms = prof_l2_cpu_ms_;
        out.prof_l3_nvme_wait_ms = prof_l3_nvme_wait_ms_;
        out.prof_l3_submit_ms = prof_l3_submit_ms_;
        out.prof_lm_head_ms = prof_lm_head_ms_;
        for (size_t i = 0; i < 6u; ++i) out.moe_nt_hist[i] = prof_moe_nt_hist_[i];
        out.dma_h2d_banks = dma_h2d_banks_;
        out.dma_h2d_bytes = dma_h2d_bytes_;
        out.dma_h2d_overlapped_banks = dma_h2d_overlapped_banks_;
        out.dma_h2d_wait_ms = dma_h2d_wait_ms_;
        if (snap_128_done && out.generated > (int64_t) (snap_128_steps + 1u)) {
            const uint32_t tot_timed = (uint32_t) (out.generated - 1);
            const uint64_t f_tot = snap_128_l1 + snap_128_l2 + snap_128_l3;
            out.first_128_steps = snap_128_steps;
            out.first_128_tok_s = (snap_128_ms > 0.0) ? ((double) snap_128_steps * 1000.0 / snap_128_ms) : 0.0;
            out.first_128_l1_pct = (f_tot > 0u) ? (100.0 * (double) snap_128_l1 / (double) f_tot) : 0.0;
            const uint32_t tail_steps = tot_timed - snap_128_steps;
            const double tail_ms = out.decode_ms - snap_128_ms;
            const uint64_t t_l1 = (l1_hits_ - dec_l1_0) - snap_128_l1;
            const uint64_t t_l2 = (l2_hits_ - dec_l2_0) - snap_128_l2;
            const uint64_t t_l3 = (l3_hits_ - dec_l3_0) - snap_128_l3;
            const uint64_t t_tot = t_l1 + t_l2 + t_l3;
            out.steady_tail_steps = tail_steps;
            out.steady_tail_tok_s = (tail_ms > 0.0) ? ((double) tail_steps * 1000.0 / tail_ms) : 0.0;
            out.steady_tail_l1_pct = (t_tot > 0u) ? (100.0 * (double) t_l1 / (double) t_tot) : 0.0;
        }
        return true;
    }

    void set_xmx_prefill(bool on) noexcept { cfg_.enable_xmx_prefill = on; }
    bool xmx_prefill() const noexcept { return cfg_.enable_xmx_prefill; }
    void set_ced_prune(bool on) noexcept { cfg_.enable_ced_prune = on; }
    bool ced_prune() const noexcept { return cfg_.enable_ced_prune; }

    void reset_kv_state() {
        end_speculative_verify_l1_tracking();
        l1_gear_demoted_ = false;
        cur_seq_pos_ = 0;
        last_dspark_feat_pos0_ = 0;
        last_dspark_feat_count_ = 0;
        token_history_.clear();
        dead_history_.clear();
        for (auto& kv : kv_caches_) {
            kv.n_entries = 0;
            kv.has_staged = false;
        }
        dspark_.reset();
    }

    void reset_router_counts() {
        std::fill(router_counts_.begin(), router_counts_.end(), 0ull);
        std::fill(router_text_counts_.begin(), router_text_counts_.end(), 0ull);
        std::fill(router_text_wsum_.begin(), router_text_wsum_.end(), 0.0);
        std::fill(router_vis_counts_.begin(), router_vis_counts_.end(), 0ull);
        std::fill(router_vis_wsum_.begin(), router_vis_wsum_.end(), 0.0);
        router_text_tokens_ = 0ull;
        router_vis_tokens_ = 0ull;
    }

    /// Save empirical per-layer text/vision router activation counts & weight sums to JSON (Phase XT-2 pruning).
    bool save_router_stats_json(const std::string& out_path, std::string& err) const {
        if (!open_) { err = "Ds4Engine: not open"; return false; }
        const std::filesystem::path dst(out_path);
        const std::filesystem::path tmp = dst.string() + ".tmp";
        std::error_code ec;
        if (dst.has_parent_path()) std::filesystem::create_directories(dst.parent_path(), ec);
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) { err = "Ds4Engine: cannot open router stats output " + tmp.string(); return false; }
        f << "{\n"
          << "  \"n_layers\": " << meta_.n_layers << ",\n"
          << "  \"n_expert\": " << meta_.n_expert << ",\n"
          << "  \"expert_used\": " << hp_.expert_used << ",\n"
          << "  \"text_tokens\": " << router_text_tokens_ << ",\n"
          << "  \"vis_tokens\": " << router_vis_tokens_ << ",\n"
          << "  \"layers\": [\n";
        char numbuf[64];
        for (uint32_t l = 0; l < meta_.n_layers; ++l) {
            const size_t base = (size_t) l * meta_.n_expert;
            f << "    {\"layer\": " << l << ", \"text_counts\": [";
            for (uint32_t e = 0; e < meta_.n_expert; ++e) {
                f << router_text_counts_[base + e] << (e + 1u < meta_.n_expert ? "," : "");
            }
            f << "], \"text_wsum\": [";
            for (uint32_t e = 0; e < meta_.n_expert; ++e) {
                std::snprintf(numbuf, sizeof(numbuf), "%.9g", router_text_wsum_[base + e]);
                f << numbuf << (e + 1u < meta_.n_expert ? "," : "");
            }
            f << "], \"vis_counts\": [";
            for (uint32_t e = 0; e < meta_.n_expert; ++e) {
                f << router_vis_counts_[base + e] << (e + 1u < meta_.n_expert ? "," : "");
            }
            f << "], \"vis_wsum\": [";
            for (uint32_t e = 0; e < meta_.n_expert; ++e) {
                std::snprintf(numbuf, sizeof(numbuf), "%.9g", router_vis_wsum_[base + e]);
                f << numbuf << (e + 1u < meta_.n_expert ? "," : "");
            }
            f << "]}" << (l + 1u < meta_.n_layers ? ",\n" : "\n");
        }
        f << "  ]\n}\n";
        f.close();
        if (!f) { err = "Ds4Engine: write failed for router stats " + tmp.string(); return false; }
        std::filesystem::rename(tmp, dst, ec);
        if (ec) {
            std::filesystem::remove(dst, ec);
            ec.clear();
            std::filesystem::rename(tmp, dst, ec);
            if (ec) { err = "Ds4Engine: rename failed for router stats " + dst.string(); return false; }
        }
        if (cfg_.verbose) {
            std::fprintf(stderr, "[ds4-engine] Saved router stats JSON -> %s (text_tok=%llu, vis_tok=%llu)\n",
                         out_path.c_str(), (unsigned long long) router_text_tokens_,
                         (unsigned long long) router_vis_tokens_);
        }
        return true;
    }

    /// Save empirical expert activation frequencies accumulated during inference as a `STRP v1` learned profile.
    bool save_learned_profile(const std::string& out_path, std::string& err) const {
        if (!open_) { err = "Ds4Engine: not open"; return false; }
        const size_t total = (size_t) meta_.n_layers * meta_.n_expert;
        std::vector<double> heat(total, 0.0);
        uint64_t sum_cnt = 0;
        for (size_t i = 0; i < total && i < router_counts_.size(); ++i) {
            heat[i] = (double) router_counts_[i];
            sum_cnt += router_counts_[i];
        }
        // Rank purely by empirical activation frequency (`resident` empty -> avoids pinning cold init experts in L1).
        const auto ranked = archi_own::expert_profile::rank_learned(
            (int64_t) meta_.n_layers, (int64_t) meta_.n_expert, {}, heat, meta_.ranked);
        if (!archi_own::expert_profile::write(out_path, (int64_t) meta_.n_layers, (int64_t) meta_.n_expert,
                                              ranked, err)) {
            return false;
        }
        if (cfg_.verbose) {
            uint64_t active_exp = 0;
            for (uint64_t c : router_counts_) if (c > 0) ++active_exp;
            std::fprintf(stderr, "[ds4-engine] Saved learned STRP v1 profile -> %s (samples=%llu, active=%llu/%zu)\n",
                         out_path.c_str(), (unsigned long long) sum_cnt, (unsigned long long) active_exp, total);
        }
        return true;
    }

    /// Run multi-sequence calibration (full 40 layers, CED prune OFF) and emit a learned STRP v1 profile.
    bool run_profile_calibration(const std::vector<std::vector<int32_t>>& seqs, uint32_t decode_steps_each,
                                 const std::string& save_path, std::string& err) {
        if (!open_) { err = "Ds4Engine: not open"; return false; }
        reset_router_counts();
        eviction_guard_->request_begin();
        SyclDs4Ops::progress().busy.store(true);
        const uint32_t chunk_max = (std::max)(1u, cfg_.prefill_chunk);
        const std::vector<int32_t> single_eval{0};
        for (const auto& seq : seqs) {
            if (seq.empty()) continue;
            reset_kv_state();
            const size_t T = seq.size();
            std::vector<float> last_logits;
            for (size_t pos0 = 0; pos0 < T; pos0 += chunk_max) {
                const uint32_t tc = (uint32_t) (std::min<size_t>)(chunk_max, T - pos0);
                std::vector<int32_t> ev;
                if (pos0 + tc == T && decode_steps_each > 0u) ev.push_back((int32_t) (tc - 1u));
                if (!forward_chunk(seq.data() + pos0, nullptr, tc, (int32_t) pos0,
                                   /*skip_ced_decoder=*/false, /*swa_min_pos_dec=*/0,
                                   ev, last_logits, nullptr, err)) {
                    SyclDs4Ops::progress().busy.store(false);
                    eviction_guard_->request_end();
                    return false;
                }
            }
            if (decode_steps_each > 0u && !last_logits.empty()) {
                auto argmax_tok = [&](const std::vector<float>& lg) -> int32_t {
                    int32_t best = 0;
                    float bv = lg[0];
                    for (uint32_t v = 1; v < hp_.vocab_size; ++v) {
                        if (lg[v] > bv) { bv = lg[v]; best = (int32_t) v; }
                    }
                    return best;
                };
                int32_t next_tok = argmax_tok(last_logits);
                for (uint32_t s = 1; s < decode_steps_each; ++s) {
                    if (!forward_chunk(&next_tok, nullptr, 1u, (int32_t) (T + s - 1u),
                                       false, 0, single_eval, last_logits, nullptr, err)) {
                        SyclDs4Ops::progress().busy.store(false);
                        eviction_guard_->request_end();
                        return false;
                    }
                    next_tok = argmax_tok(last_logits);
                }
            }
        }
        q_->wait();
        SyclDs4Ops::progress().busy.store(false);
        eviction_guard_->request_end();
        return save_learned_profile(save_path, err);
    }

    /// Run full prompt parity verification against a `.ds4gold` golden file (Mode 1 or Mode 2).
    bool run_parity_check(const Ds4GoldFile& gold, bool pin_discrete, Ds4ParitySummary& out, std::string& err) {
        if (!open_) { err = "Ds4Engine: not open"; return false; }
        reset_kv_state();
        out = Ds4ParitySummary{};
        out.probe_id = gold.probe_id;
        out.mode1_pinned = pin_discrete;
        out.n_tokens = (uint32_t) gold.tokens.size();
        out.n_eval = (uint32_t) gold.eval_positions.size();
        out.ref_mean_nll = gold.mean_nll;

        const size_t T = gold.tokens.size();
        const uint32_t D = hp_.d_model;
        const uint32_t HC = hp_.hc_count;
        const uint32_t D_hc = HC * D;
        const size_t n_tap = gold.tap_positions.size();

        // Map global positions -> tap slot & eval slot.
        std::unordered_map<int32_t, size_t> tap_pos_to_idx;
        for (size_t i = 0; i < n_tap; ++i) tap_pos_to_idx[gold.tap_positions[i]] = i;
        std::unordered_map<int32_t, size_t> eval_pos_to_idx;
        for (size_t i = 0; i < gold.eval_positions.size(); ++i) eval_pos_to_idx[gold.eval_positions[i]] = i;

        std::array<std::vector<float>, kNumTaps> got_taps;
        for (uint32_t ti = 0; ti < kNumTaps; ++ti) {
            const uint32_t dim = (ti == (uint32_t) kTap7_Final) ? D : D_hc;
            got_taps[ti].assign(n_tap * dim, 0.0f);
        }
        std::vector<float> got_dspark(n_tap * 3u * D, 0.0f);

        // Tracking accumulators across all chunks
        double kl_sum = 0.0, kl_max = 0.0;
        size_t top1_ok = 0;
        double got_nll_sum = 0.0;
        size_t nll_cnt = 0;
        out.eval_top1_ids.assign(gold.eval_positions.size(), -1);

        double overlap_sum = 0.0, overlap_min = 1.0;
        size_t overlap_cnt = 0;
        size_t router_match = 0, router_total = 0;

        eviction_guard_->request_begin();
        SyclDs4Ops::progress().busy.store(true);
        const auto t0 = std::chrono::steady_clock::now();

        const uint32_t chunk_max = (std::max)(1u, cfg_.prefill_chunk);
        std::vector<float> logits_host(hp_.vocab_size);

        for (size_t pos0 = 0; pos0 < T; pos0 += chunk_max) {
            const uint32_t tc = (uint32_t) (std::min<size_t>)(chunk_max, T - pos0);
            std::vector<int32_t> eval_local_pos;
            std::vector<size_t> eval_global_idx;
            for (uint32_t i = 0; i < tc; ++i) {
                auto it = eval_pos_to_idx.find((int32_t) (pos0 + i));
                if (it != eval_pos_to_idx.end()) {
                    eval_local_pos.push_back((int32_t) i);
                    eval_global_idx.push_back(it->second);
                }
            }

            ChunkHooks hooks{};
            hooks.gold = &gold;
            hooks.pin_discrete = pin_discrete;
            hooks.tap_pos_to_idx = &tap_pos_to_idx;
            hooks.got_taps = &got_taps;
            hooks.got_dspark = &got_dspark;
            hooks.overlap_sum = &overlap_sum;
            hooks.overlap_min = &overlap_min;
            hooks.overlap_cnt = &overlap_cnt;
            hooks.router_match = &router_match;
            hooks.router_total = &router_total;

            std::vector<float> chunk_eval_logits;
            if (!forward_chunk(gold.tokens.data() + pos0,
                               (gold.is_dead.size() == T) ? (gold.is_dead.data() + pos0) : nullptr,
                               tc, (int32_t) pos0, /*skip_ced_decoder=*/false, /*swa_min_pos_dec=*/0,
                               eval_local_pos, chunk_eval_logits, &hooks, err)) {
                SyclDs4Ops::progress().busy.store(false);
                eviction_guard_->request_end();
                return false;
            }

            for (size_t ei = 0; ei < eval_global_idx.size(); ++ei) {
                const size_t gidx = eval_global_idx[ei];
                const float* lg = chunk_eval_logits.data() + ei * hp_.vocab_size;
                double kl = 0.0, nll = 0.0;
                bool t1 = false;
                compute_kl16_one(gold.eval_logits[gidx], lg, hp_.vocab_size, kl, t1, nll);
                kl_sum += kl;
                if (kl > kl_max) kl_max = kl;
                if (t1) ++top1_ok;
                if (gold.eval_logits[gidx].target_token >= 0) {
                    got_nll_sum += nll;
                    ++nll_cnt;
                }
                // Record top-1 ID
                int32_t best = 0;
                float bv = lg[0];
                for (uint32_t v = 1; v < hp_.vocab_size; ++v) {
                    if (lg[v] > bv) { bv = lg[v]; best = (int32_t) v; }
                }
                out.eval_top1_ids[gidx] = best;
            }
        }

        q_->wait();
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        SyclDs4Ops::progress().busy.store(false);
        eviction_guard_->request_end();

        out.elapsed_s = dt;
        out.prefill_tok_s = (dt > 0.0) ? ((double) T / dt) : 0.0;
        out.mean_kl16 = (!gold.eval_positions.empty()) ? (kl_sum / (double) gold.eval_positions.size()) : 0.0;
        out.max_kl16 = kl_max;
        out.top1_match_rate = (!gold.eval_positions.empty()) ? ((double) top1_ok / (double) gold.eval_positions.size()) : 1.0;
        out.got_mean_nll = (nll_cnt > 0) ? (got_nll_sum / (double) nll_cnt) : 0.0;
        out.delta_nll = out.got_mean_nll - out.ref_mean_nll;
        out.top512_overlap_mean = (overlap_cnt > 0) ? (overlap_sum / (double) overlap_cnt) : 1.0;
        out.top512_overlap_min = (overlap_cnt > 0) ? overlap_min : 1.0;
        out.router_match_rate = (router_total > 0) ? ((double) router_match / (double) router_total) : 1.0;

        for (uint32_t ti = 0; ti < kNumTaps; ++ti) {
            out.taps[ti].tap_id = ti;
            out.taps[ti].layer = gold.taps[ti].layer;
            if (!gold.taps[ti].data.empty() && gold.taps[ti].data.size() == got_taps[ti].size()) {
                out.taps[ti].metrics = compare_f32_vectors(gold.taps[ti].data.data(), got_taps[ti].data(),
                                                           gold.taps[ti].data.size());
                out.taps[ti].valid = true;
            }
        }
        if (!gold.dspark_l37_39.empty() && gold.dspark_l37_39.size() == got_dspark.size()) {
            out.dspark_metrics = compare_f32_vectors(gold.dspark_l37_39.data(), got_dspark.data(),
                                                     gold.dspark_l37_39.size());
        }
        out.ok = true;
        return true;
    }

    /// Compare full-chunk Prefill vs prefix Prefill + sequential 1-token Decode over the last `tail_n` tokens (default 32).
    bool run_prefill_vs_decode_check(const std::vector<int32_t>& tokens, uint32_t tail_n,
                                     double& out_mean_kl16, double& out_max_kl16, double& out_top1_rate,
                                     std::string& err) {
        if (!open_) { err = "Ds4Engine: not open"; return false; }
        const size_t T = tokens.size();
        if (T <= tail_n) tail_n = (uint32_t) (T > 1 ? T - 1 : 1);
        const size_t split = T - tail_n;

        eviction_guard_->request_begin();
        SyclDs4Ops::progress().busy.store(true);

        // Pass 1: Full batch prefill, collect logits for positions [split .. T-1].
        reset_kv_state();
        std::vector<float> prefill_logits(tail_n * hp_.vocab_size);
        {
            const uint32_t chunk_max = (std::max)(1u, cfg_.prefill_chunk);
            for (size_t pos0 = 0; pos0 < T; pos0 += chunk_max) {
                const uint32_t tc = (uint32_t) (std::min<size_t>)(chunk_max, T - pos0);
                std::vector<int32_t> eval_local;
                std::vector<size_t> dst_slots;
                for (uint32_t i = 0; i < tc; ++i) {
                    if (pos0 + i >= split) {
                        eval_local.push_back((int32_t) i);
                        dst_slots.push_back((pos0 + i) - split);
                    }
                }
                std::vector<float> lg;
                if (!forward_chunk(tokens.data() + pos0, nullptr, tc, (int32_t) pos0, false, 0, eval_local, lg, nullptr, err)) {
                    SyclDs4Ops::progress().busy.store(false);
                    eviction_guard_->request_end();
                    return false;
                }
                for (size_t k = 0; k < dst_slots.size(); ++k) {
                    std::memcpy(prefill_logits.data() + dst_slots[k] * hp_.vocab_size,
                                lg.data() + k * hp_.vocab_size, hp_.vocab_size * sizeof(float));
                }
            }
        }

        // Pass 2: Prefill [0 .. split-1], then sequential 1-token Decode for [split .. T-1].
        reset_kv_state();
        {
            const uint32_t chunk_max = (std::max)(1u, cfg_.prefill_chunk);
            for (size_t pos0 = 0; pos0 < split; pos0 += chunk_max) {
                const uint32_t tc = (uint32_t) (std::min<size_t>)(chunk_max, split - pos0);
                std::vector<int32_t> empty_eval;
                std::vector<float> lg;
                if (!forward_chunk(tokens.data() + pos0, nullptr, tc, (int32_t) pos0, false, 0, empty_eval, lg, nullptr, err)) {
                    SyclDs4Ops::progress().busy.store(false);
                    eviction_guard_->request_end();
                    return false;
                }
            }
        }

        double kl_sum = 0.0, kl_max = 0.0;
        size_t t1_ok = 0;
        const std::vector<int32_t> single_eval{0};
        for (uint32_t i = 0; i < tail_n; ++i) {
            const size_t pos = split + i;
            std::vector<float> dec_lg;
            if (!forward_chunk(tokens.data() + pos, nullptr, 1u, (int32_t) pos, false, 0, single_eval, dec_lg, nullptr, err)) {
                SyclDs4Ops::progress().busy.store(false);
                eviction_guard_->request_end();
                return false;
            }
            // Build EvalLogitSummary from prefill_logits[i] and compute kl16 against dec_lg.
            const float* ref_lg = prefill_logits.data() + (size_t) i * hp_.vocab_size;
            EvalLogitSummary ref_sum{};
            ref_sum.pos = (int32_t) pos;
            ref_sum.target_token = -1;
            std::vector<std::pair<float, int32_t>> pairs(hp_.vocab_size);
            for (uint32_t v = 0; v < hp_.vocab_size; ++v) pairs[v] = {ref_lg[v], (int32_t) v};
            std::partial_sort(pairs.begin(), pairs.begin() + kTopLogitsK, pairs.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            for (uint32_t k = 0; k < kTopLogitsK; ++k) {
                ref_sum.top_ids[k] = pairs[k].second;
                ref_sum.top_vals[k] = pairs[k].first;
            }
            double kl = 0.0, dummy_nll = 0.0;
            bool t1 = false;
            compute_kl16_one(ref_sum, dec_lg.data(), hp_.vocab_size, kl, t1, dummy_nll);
            kl_sum += kl;
            if (kl > kl_max) kl_max = kl;
            if (t1) ++t1_ok;
        }

        SyclDs4Ops::progress().busy.store(false);
        eviction_guard_->request_end();
        out_mean_kl16 = kl_sum / (double) tail_n;
        out_max_kl16 = kl_max;
        out_top1_rate = (double) t1_ok / (double) tail_n;
        return true;
    }

    /// Decode benchmark supporting both DSpark OFF (exact sequential tc=1) and DSpark ON (lossless speculative window).
    bool run_bench_decode(const std::vector<int32_t>& prompt_tokens, uint32_t decode_steps,
                          Ds4BenchDecodeResult& out, std::string& err, bool use_dspark = false) {
        if (!open_) { err = "Ds4Engine: not open"; return false; }
        reset_kv_state();
        out = Ds4BenchDecodeResult{};
        out.prompt_tokens = (uint32_t) prompt_tokens.size();
        out.decode_steps = decode_steps;
        const bool active_dspark = use_dspark && dspark_.is_open() && (cfg_.dspark_draft_max > 0u);
        out.dspark_enabled = active_dspark;
        out.dspark_draft_max = active_dspark ? (std::min)(cfg_.dspark_draft_max, dspark_.hparams().block_size) : 0u;
        out.dspark_p_min = active_dspark ? cfg_.dspark_p_min : 0.0f;
        out.dspark_p_min_decay = active_dspark ? cfg_.dspark_p_min_decay : 1.0f;
        out.dspark_draft_temp_scale = active_dspark ? cfg_.dspark_draft_temp_scale : 1.0f;
        out.dspark_tree_mode = archi_own::ds4_tree::tree_mode_name(cfg_.dspark_tree_mode);
        out.dspark_tree_gear_policy = archi_own::ds4_tree::tree_gear_policy_name(cfg_.dspark_tree_gear_policy);
        out.dspark_vram_gib = (double) dspark_.vram_bytes() / (1024.0 * 1024.0 * 1024.0);
        out.l1_vram_gib = (double) l1_vram_bytes_ / (1024.0 * 1024.0 * 1024.0);
        out.l2_ram_gib = (double) arena_.stats().l2_committed_bytes / (1024.0 * 1024.0 * 1024.0);
        l1_hits_ = l2_hits_ = l3_hits_ = 0;

        eviction_guard_->request_begin();
        SyclDs4Ops::progress().busy.store(true);

        const auto pm0 = sample_process_mem();
        out.ws_start_gib = (double) pm0.working_set_bytes / (1024.0 * 1024.0 * 1024.0);
        const auto t_p0 = std::chrono::steady_clock::now();

        const size_t T = prompt_tokens.size();
        std::vector<float> last_logits;
        if (!prefill_prompt_for_decode(prompt_tokens, last_logits, active_dspark, err)) {
            SyclDs4Ops::progress().busy.store(false);
            eviction_guard_->request_end();
            return false;
        }
        q_->wait();
        const auto t_p1 = std::chrono::steady_clock::now();
        out.prefill_ms = std::chrono::duration<double, std::milli>(t_p1 - t_p0).count();
        out.prefill_tok_s = (out.prefill_ms > 0.0) ? ((double) T * 1000.0 / out.prefill_ms) : 0.0;

        auto argmax_ptr = [&](const float* lg) -> int32_t {
            int32_t best = 0;
            float bv = lg[0];
            for (uint32_t v = 1; v < hp_.vocab_size; ++v) {
                if (lg[v] > bv) { bv = lg[v]; best = (int32_t) v; }
            }
            return best;
        };

        int32_t next_tok = argmax_ptr(last_logits.data());
        out.generated_tokens.push_back(next_tok);

        // Reset hit counters & zero-overhead phase profiler to measure pure Decode distribution.
        if (cfg_.enable_l1_dynamic_promote) {
            reset_l1_session_counters(/*hard_zero=*/false);
        }
        l1_hits_ = l2_hits_ = l3_hits_ = 0;
        l1_promotions_ = 0;
        prof_engram_ms_ = prof_gpu_layer_ms_ = prof_prev_moe_gpu_ms_ = prof_dense_trunk_ms_ = 0.0;
        prof_l1_submit_ms_ = prof_l2_gpu_ms_ = 0.0;
        prof_l2_cpu_ms_ = prof_l3_nvme_wait_ms_ = prof_l3_submit_ms_ = prof_lm_head_ms_ = 0.0;
        prof_moe_nt_hist_.fill(0u);
        dma_h2d_banks_ = 0;
        dma_h2d_bytes_ = 0;
        dma_h2d_overlapped_banks_ = 0;
        dma_h2d_wait_ms_ = 0.0;
        struct ProfScope {
            bool& flag;
            explicit ProfScope(bool& f) : flag(f) { flag = true; }
            ~ProfScope() { flag = false; }
        } prof_scope(prof_active_);
        const auto pm_d0 = sample_process_mem();
        const auto t_d0 = std::chrono::steady_clock::now();

        bool snap_128_taken = false;
        uint32_t snap_128_steps = 0u;
        double snap_128_ms = 0.0;
        uint64_t snap_128_l1 = 0u, snap_128_l2 = 0u, snap_128_l3 = 0u;
        auto maybe_take_128_snap = [&]() {
            if (!snap_128_taken && decode_steps > 128u && out.generated_tokens.size() >= 129u) {
                snap_128_taken = true;
                snap_128_steps = (uint32_t) (out.generated_tokens.size() - 1u);
                snap_128_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_d0).count();
                snap_128_l1 = l1_hits_;
                snap_128_l2 = l2_hits_;
                snap_128_l3 = l3_hits_;
            }
        };

        // Phase XT-10E: Inline thinking budget close inside `run_bench_decode` (mirrors `--serve` zero-re-prefill close).
        int32_t b_think_budget = cfg_.max_think_tokens;
        if (b_think_budget <= 0 && cfg_.max_think_frac > 0.0f && decode_steps >= 4u) {
            b_think_budget = (std::max)(1, (int32_t) ((double) decode_steps * (double) cfg_.max_think_frac));
        }
        const int32_t b_think_start = cfg_.think_start_id;
        const int32_t b_think_end = cfg_.think_end_id;
        std::vector<int32_t> b_close_seq = cfg_.think_close_ids;
        if (b_close_seq.empty() && b_think_end >= 0) b_close_seq.push_back(b_think_end);
        bool b_in_think = false;
        bool b_think_closed = false;
        int32_t b_think_emitted = 0;
        if (b_think_budget > 0 && b_think_end >= 0 && !b_close_seq.empty()) {
            for (int32_t pt : prompt_tokens) {
                if (b_think_start >= 0 && pt == b_think_start) b_in_think = true;
                else if (pt == b_think_end) b_in_think = false;
            }
            if (b_think_start >= 0 && next_tok == b_think_start) b_in_think = true;
            else if (next_tok == b_think_end) { b_in_think = false; b_think_closed = true; }
            else if (b_in_think) ++b_think_emitted;
        }
        auto b_note_think = [&](int32_t tok) noexcept {
            if (b_think_budget <= 0 || b_think_end < 0 || b_think_closed) return;
            if (b_think_start >= 0 && tok == b_think_start) b_in_think = true;
            else if (tok == b_think_end) { b_in_think = false; b_think_closed = true; }
            else if (b_in_think) ++b_think_emitted;
        };
        auto b_think_reached = [&]() noexcept -> bool {
            return (b_think_budget > 0 && b_in_think && !b_think_closed &&
                    !b_close_seq.empty() && b_think_emitted >= b_think_budget);
        };
        auto b_do_inline_close = [&](int32_t& pending_tok, bool inject_dsp) -> bool {
            b_in_think = false;
            b_think_closed = true;
            out.think_budget_triggered = true;
            out.think_budget_used = (uint32_t) b_think_emitted;
            const size_t rem_now = (decode_steps > out.generated_tokens.size())
                                       ? (decode_steps - out.generated_tokens.size())
                                       : 0u;
            if (rem_now == 0u) return true;
            const size_t n_close = (std::min<size_t>)(b_close_seq.size(), rem_now);
            std::vector<int32_t> chunk_toks;
            chunk_toks.reserve(1u + n_close);
            chunk_toks.push_back(pending_tok);
            for (size_t ci = 0u; ci < n_close; ++ci) {
                chunk_toks.push_back(b_close_seq[ci]);
                out.generated_tokens.push_back(b_close_seq[ci]);
            }
            if (out.generated_tokens.size() >= decode_steps) return true;
            const int32_t pos_c0 = cur_seq_pos_;
            const uint32_t c_len = (uint32_t) chunk_toks.size();
            if ((uint32_t) pos_c0 + c_len > cfg_.max_ctx) return true;
            std::vector<int32_t> eval_last{ (int32_t) (c_len - 1u) };
            std::vector<float> close_logits;
            if (!forward_chunk(chunk_toks.data(), nullptr, c_len, pos_c0, false, 0, eval_last, close_logits,
                               nullptr, err)) {
                return false;
            }
            if (inject_dsp && dspark_.is_open() && last_dspark_feat_count_ > 0u) {
                if (!dspark_.inject_context(dev_dspark_feats_, last_dspark_feat_pos0_, last_dspark_feat_count_, err)) {
                    return false;
                }
            }
            pending_tok = argmax_ptr(close_logits.data());
            if (out.generated_tokens.size() < decode_steps) out.generated_tokens.push_back(pending_tok);
            ++out.dspark_rounds;
            return true;
        };

        if (!active_dspark) {
            const std::vector<int32_t> single_eval{0};
            while (out.generated_tokens.size() < decode_steps) {
                if (b_think_reached()) {
                    if (!b_do_inline_close(next_tok, false)) {
                        SyclDs4Ops::progress().busy.store(false);
                        eviction_guard_->request_end();
                        return false;
                    }
                    maybe_take_128_snap();
                    continue;
                }
                const int32_t pos = cur_seq_pos_;
                if (!forward_chunk(&next_tok, nullptr, 1u, pos, false, 0, single_eval, last_logits, nullptr, err)) {
                    SyclDs4Ops::progress().busy.store(false);
                    eviction_guard_->request_end();
                    return false;
                }
                next_tok = argmax_ptr(last_logits.data());
                out.generated_tokens.push_back(next_tok);
                b_note_think(next_tok);
                ++out.dspark_rounds;
                maybe_take_128_snap();
            }
        } else {
            int32_t anchor_tok = next_tok;
            std::vector<int32_t> eval_local;
            std::vector<float> win_logits;

            const uint32_t dyn_gear_cap = (cfg_.dspark_draft_max >= 4u) ? 7u : cfg_.dspark_draft_max;
            archi_own::ds4_tree::Ds4TreeGearController::Config gear_cfg{};
            gear_cfg.max_draft_cap = dyn_gear_cap;
            gear_cfg.enable_gear1_minitree = cfg_.enable_gear1_minitree;
            archi_own::ds4_tree::Ds4TreeGearController gear_ctrl(gear_cfg);
            while (out.generated_tokens.size() < decode_steps) {
                if (b_think_reached()) {
                    if (!b_do_inline_close(anchor_tok, true)) {
                        SyclDs4Ops::progress().busy.store(false);
                        eviction_guard_->request_end();
                        return false;
                    }
                    maybe_take_128_snap();
                    continue;
                }
                const auto t_round0 = std::chrono::steady_clock::now();
                const uint32_t rem = decode_steps - (uint32_t) out.generated_tokens.size();
                const int32_t pos0 = cur_seq_pos_;
                const bool ctx_ok = ((uint32_t) pos0 + 8u <= cfg_.max_ctx);
                const bool use_dyn_gear = ctx_ok &&
                    (cfg_.dspark_tree_mode == archi_own::ds4_tree::Ds4TreeMode::Auto) &&
                    (cfg_.dspark_tree_gear_policy == archi_own::ds4_tree::Ds4TreeGearPolicy::Dynamic);
                archi_own::ds4_tree::Ds4TreeGearDecision gear_dec{};
                uint32_t n_draft_req = (rem > 1u)
                                           ? (std::min)({cfg_.dspark_draft_max, dspark_.hparams().block_size, rem - 1u})
                                           : 0u;
                auto eff_tree_mode = ctx_ok ? cfg_.dspark_tree_mode : archi_own::ds4_tree::Ds4TreeMode::Off;
                if (use_dyn_gear && rem > 1u) {
                    gear_dec = gear_ctrl.decide();
                    n_draft_req = gear_dec.bypass_dspark ? 0u : (std::min)(gear_dec.max_draft, rem - 1u);
                    eff_tree_mode = gear_dec.mode;
                }
                archi_own::ds4_dspark::DsparkSyclDrafter::DsparkTreeDraftResult tree_res{};
                tree_res.W = 1u;
                tree_res.win_toks[0] = anchor_tok;
                tree_res.node_confs[0] = 1.0f;
                tree_res.meta = archi_own::ds4_tree::make_linear_tree_meta(1u);
                tree_res.topology = archi_own::ds4_tree::Ds4TreeTopology::T0_Linear;
                if (n_draft_req > 0u) {
                    const auto td0 = std::chrono::steady_clock::now();
                    auto eff_thr = cfg_.dspark_tree_thr;
                    if (use_dyn_gear && gear_dec.lean_minitree) {
                        eff_thr.p_branch_min = (std::max)(eff_thr.p_branch_min, 0.22f);
                        eff_thr.top2_trigger_prob = (std::max)(eff_thr.top2_trigger_prob, 0.24f);
                    }
                    if (!dspark_.draft_tree(anchor_tok, pos0, n_draft_req, cfg_.dspark_p_min,
                                            cfg_.dspark_p_min_decay, eff_tree_mode, eff_thr,
                                            tree_res, err)) {
                        SyclDs4Ops::progress().busy.store(false);
                        eviction_guard_->request_end();
                        return false;
                    }
                    out.dspark_draft_ms += std::chrono::duration<double, std::milli>(
                                               std::chrono::steady_clock::now() - td0)
                                               .count();
                }

                const uint32_t W = tree_res.W;
                const uint32_t m = (W > 0u) ? (W - 1u) : 0u;
                eval_local.resize(W);
                for (uint32_t j = 0u; j < W; ++j) eval_local[j] = (int32_t) j;

                begin_speculative_verify_l1_tracking(use_dyn_gear && W > 1u, W, use_dyn_gear && gear_dec.demoted_l1_guard);
                const auto tv0 = std::chrono::steady_clock::now();
                if (!forward_chunk(tree_res.win_toks, nullptr, W, pos0, false, 0, eval_local, win_logits,
                                   nullptr, err, nullptr, &tree_res.meta)) {
                    end_speculative_verify_l1_tracking();
                    SyclDs4Ops::progress().busy.store(false);
                    eviction_guard_->request_end();
                    return false;
                }
                out.dspark_verify_ms += std::chrono::duration<double, std::milli>(
                                            std::chrono::steady_clock::now() - tv0)
                                            .count();

                // Exact lossless Greedy tree verification over the draft tree.
                uint32_t path[8] = {0u};
                uint32_t n_keep = 1u;
                uint32_t n_accept = 0u;
                int32_t bonus_tok = -1;
                uint32_t u = 0u;
                while (true) {
                    uint32_t children[8];
                    uint32_t n_ch = 0u;
                    for (uint32_t c = u + 1u; c < W; ++c) {
                        if (tree_res.meta.parent[c] == (int8_t) u) children[n_ch++] = c;
                    }
                    const int32_t tgt = argmax_ptr(win_logits.data() + (size_t) u * hp_.vocab_size);
                    int hit_ci = -1;
                    for (uint32_t ci = 0u; ci < n_ch; ++ci) {
                        if (tree_res.win_toks[children[ci]] == tgt) { hit_ci = (int) ci; break; }
                    }
                    if (dspark_calib_file_.is_open() && n_ch > 0u) {
                        const uint32_t c0 = children[0];
                        const uint32_t i_beg = dspark_.hparams().sample_from_anchor ? 0u : 1u;
                        const uint32_t depth_c0 = (uint32_t) tree_res.meta.pos_off[c0];
                        if (depth_c0 >= 1u) {
                            dump_dspark_calib_record(tree_res.win_toks[u], tree_res.win_toks[c0], tgt,
                                                     (tree_res.win_toks[c0] == tgt) ? 1u : 0u,
                                                     i_beg + depth_c0 - 1u, tree_res.node_confs[c0]);
                        }
                    }
                    b_note_think(tgt);
                    if (b_think_reached()) {
                        bonus_tok = tgt;
                        if (out.generated_tokens.size() < decode_steps) out.generated_tokens.push_back(bonus_tok);
                        break;
                    }
                    if (hit_ci >= 0) {
                        if (hit_ci > 0) ++out.tree_second_branch_rescues;
                        ++n_accept;
                        const uint32_t next_u = children[(uint32_t) hit_ci];
                        path[n_keep++] = next_u;
                        u = next_u;
                        if (out.generated_tokens.size() < decode_steps) out.generated_tokens.push_back(tgt);
                        if (out.generated_tokens.size() >= decode_steps) { bonus_tok = tgt; break; }
                    } else {
                        bonus_tok = tgt;
                        if (out.generated_tokens.size() < decode_steps) out.generated_tokens.push_back(bonus_tok);
                        break;
                    }
                }

                // Exact state rollback + ascending in-place compaction & DSpark context inject.
                commit_verified_prefix_tree(pos0, path, n_keep, tree_res.meta);

                const auto ti0 = std::chrono::steady_clock::now();
                if (!dspark_.inject_context(dev_dspark_feats_, pos0, n_keep, err)) {
                    SyclDs4Ops::progress().busy.store(false);
                    eviction_guard_->request_end();
                    return false;
                }
                out.dspark_inject_ms += std::chrono::duration<double, std::milli>(
                                            std::chrono::steady_clock::now() - ti0)
                                            .count();

                ++out.dspark_rounds;
                out.dspark_drafted += m;
                out.dspark_accepted += n_accept;
                out.tree_total_nodes += m;
                if (tree_res.topology == archi_own::ds4_tree::Ds4TreeTopology::T1_RootBranch) ++out.tree_t1_rounds;
                else if (tree_res.topology == archi_own::ds4_tree::Ds4TreeTopology::T2_Depth1Branch) ++out.tree_t2_rounds;
                else ++out.tree_t0_rounds;
                if (use_dyn_gear) {
                    const double round_ms = std::chrono::duration<double, std::milli>(
                                                std::chrono::steady_clock::now() - t_round0)
                                                .count();
                    gear_ctrl.observe_round(gear_dec.gear, m, n_accept, round_ms);
                }
                anchor_tok = bonus_tok;
                maybe_take_128_snap();
            }
            for (uint8_t gi = 0u; gi < 4u; ++gi) out.tree_gear_rounds[gi] = gear_ctrl.gear_rounds(gi);
        }
        q_->wait();
        const auto t_d1 = std::chrono::steady_clock::now();
        const auto pm_d1 = sample_process_mem();

        SyclDs4Ops::progress().busy.store(false);
        eviction_guard_->request_end();

        const uint32_t timed_steps = (decode_steps > 1u) ? (decode_steps - 1u) : 1u;
        out.decode_ms = std::chrono::duration<double, std::milli>(t_d1 - t_d0).count();
        out.decode_tok_s = (out.decode_ms > 0.0) ? ((double) timed_steps * 1000.0 / out.decode_ms) : 0.0;
        out.decode_ms_per_tok = out.decode_ms / (double) timed_steps;
        out.l1_hits = l1_hits_;
        out.l2_hits = l2_hits_;
        out.l3_hits = l3_hits_;
        out.l1_promotions = l1_promotions_;
        if (snap_128_taken && snap_128_ms > 0.0) {
            out.first_128_steps = snap_128_steps;
            out.first_128_ms = snap_128_ms;
            out.first_128_tok_s = (double) snap_128_steps * 1000.0 / snap_128_ms;
            const uint64_t t1 = snap_128_l1 + snap_128_l2 + snap_128_l3;
            out.first_128_l1_pct = (t1 > 0u) ? (100.0 * (double) snap_128_l1 / (double) t1) : 0.0;
            if (timed_steps > snap_128_steps && out.decode_ms > snap_128_ms) {
                out.steady_tail_steps = timed_steps - snap_128_steps;
                out.steady_tail_ms = out.decode_ms - snap_128_ms;
                out.steady_tail_tok_s = (double) out.steady_tail_steps * 1000.0 / out.steady_tail_ms;
                const uint64_t dl1 = l1_hits_ - snap_128_l1;
                const uint64_t dl2 = l2_hits_ - snap_128_l2;
                const uint64_t dl3 = l3_hits_ - snap_128_l3;
                const uint64_t dtot = dl1 + dl2 + dl3;
                out.steady_tail_l1_pct = (dtot > 0u) ? (100.0 * (double) dl1 / (double) dtot) : 0.0;
            }
        }
        out.dspark_accept_rate = (out.dspark_drafted > 0u) ? ((double) out.dspark_accepted / (double) out.dspark_drafted) : 0.0;
        out.dspark_mean_tok_per_round = (out.dspark_rounds > 0u) ? ((double) timed_steps / (double) out.dspark_rounds) : 1.0;
        out.ws_start_gib = (double) pm_d0.working_set_bytes / (1024.0 * 1024.0 * 1024.0);
        out.ws_end_gib = (double) pm_d1.working_set_bytes / (1024.0 * 1024.0 * 1024.0);
        out.ws_bloat_gib = (pm_d1.working_set_bytes > pm_d0.working_set_bytes)
                               ? ((double) (pm_d1.working_set_bytes - pm_d0.working_set_bytes) / (1024.0 * 1024.0 * 1024.0))
                               : 0.0;
        out.pagefile_delta_mib = (pm_d1.private_bytes > pm_d0.private_bytes)
                                     ? ((double) (pm_d1.private_bytes - pm_d0.private_bytes) / (1024.0 * 1024.0))
                                     : 0.0;
        out.prof_engram_ms = prof_engram_ms_;
        out.prof_gpu_layer_ms = prof_gpu_layer_ms_;
        out.prof_prev_moe_gpu_ms = prof_prev_moe_gpu_ms_;
        out.prof_dense_trunk_ms = prof_dense_trunk_ms_;
        out.prof_l1_submit_ms = prof_l1_submit_ms_;
        out.prof_l2_gpu_ms = prof_l2_gpu_ms_;
        out.prof_l2_cpu_ms = prof_l2_cpu_ms_;
        out.prof_l3_nvme_wait_ms = prof_l3_nvme_wait_ms_;
        out.prof_l3_submit_ms = prof_l3_submit_ms_;
        out.prof_lm_head_ms = prof_lm_head_ms_;
        for (size_t i = 0; i < 6u; ++i) out.moe_nt_hist[i] = prof_moe_nt_hist_[i];
        out.dspark_host_pinned_gib = (double) dspark_.host_pinned_bytes() / (1024.0 * 1024.0 * 1024.0);
        out.dspark_experts_tier = dspark_.experts_in_host() ? "host" : "vram";
        out.dspark_host_staging = dspark_.host_dma_staging();
        out.ds4_verify_fp32_r2_active = ds4_verify_fp32_r2_active();
        out.dual_queue_dma = cfg_.enable_dual_queue_dma;
        out.dspark_graph_active = dspark_graph_active();
        out.ds4_graph_active = ds4_graph_active();
        out.doorbell_active = doorbell_active();
        out.ds4_xmx_active = ds4_xmx_active();
        out.dspark_xmx_active = dspark_xmx_active();
        out.ds4_moe_opt_active = ds4_moe_opt_active();
        out.ds4_dense_opt_active = ds4_dense_opt_active();
        out.ds4_fastload_active = ds4_fastload_active();
        out.profile_stages_active = profile_stages_active();
        out.cpu_single_ccd = cpu_single_ccd_active();
        out.trunk_graph_count = trunk_graph_count();
        out.load_total_s = load_total_s_;
        out.load_dense_s = load_dense_s_;
        out.load_dspark_s = load_dspark_s_;
        out.load_l2_s = load_l2_s_;
        out.load_l1_s = load_l1_s_;
        out.load_avail_ram_gib = load_avail_ram_gib_;
        out.l2_slots = load_l2_slots_;
        out.l2_pinned_slots = load_l2_pinned_slots_;
        out.dma_h2d_banks = dma_h2d_banks_;
        out.dma_h2d_bytes = dma_h2d_bytes_;
        out.dma_h2d_overlapped_banks = dma_h2d_overlapped_banks_;
        out.dma_h2d_wait_ms = dma_h2d_wait_ms_;
        out.dma_h2d_overlap_pct = (dma_h2d_banks_ > 0u)
                                      ? (100.0 * (double) dma_h2d_overlapped_banks_ / (double) dma_h2d_banks_)
                                      : 0.0;
        return true;
    }

    /// Verify 100.0% exact greedy token-ID equivalence between DSpark OFF and DSpark ON on the same prompt.
    /// Captures a TurnCheckpoint right after Prefill when dynamic L1 promotion is active so OFF and ON start from
    /// bit-identical Prefill KV states while exercising dynamic L1 promotions across completely different L1 layouts!
    bool run_verify_dspark_lossless(const std::vector<int32_t>& prompt_tokens, uint32_t decode_steps,
                                    Ds4BenchDecodeResult& off_res, Ds4BenchDecodeResult& on_res,
                                    int32_t& first_mismatch_idx, std::string& err) {
        first_mismatch_idx = -1;
        if (!dspark_.is_open()) {
            err = "Ds4Engine: DSpark drafter is not loaded (pass --dspark-gguf)";
            return false;
        }
        if (cfg_.enable_l1_dynamic_promote) {
            // Run a shared Prefill once, checkpoint KV + DSpark SWA, then verify OFF vs ON from identical KV state.
            reset_kv_state();
            std::vector<float> shared_logits;
            eviction_guard_->request_begin();
            SyclDs4Ops::progress().busy.store(true);
            const auto t_p0 = std::chrono::steady_clock::now();
            if (!prefill_prompt_for_decode(prompt_tokens, shared_logits, /*inject_dspark=*/true, err)) {
                SyclDs4Ops::progress().busy.store(false);
                eviction_guard_->request_end();
                return false;
            }
            q_->wait();
            const double p_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_p0).count();
            if (!save_turn_checkpoint(false, 0u, 0ull, /*save_dspark=*/true)) {
                SyclDs4Ops::progress().busy.store(false);
                eviction_guard_->request_end();
                err = "Ds4Engine: failed saving shared Prefill checkpoint for lossless verify";
                return false;
            }
            int cp_slot = -1;
            for (size_t i = 0; i < turn_checkpoints_.size(); ++i) {
                if (turn_checkpoints_[i].valid && turn_checkpoints_[i].pos == (int32_t) prompt_tokens.size()) {
                    cp_slot = (int) i;
                    break;
                }
            }
            SyclDs4Ops::progress().busy.store(false);
            eviction_guard_->request_end();

            if (!run_bench_decode_from_prefilled(prompt_tokens, shared_logits, p_ms, decode_steps, off_res, err, false)) {
                return false;
            }
            if (cp_slot < 0 || !restore_turn_checkpoint(cp_slot, /*restore_dspark=*/true)) {
                err = "Ds4Engine: failed restoring shared Prefill checkpoint for lossless verify";
                return false;
            }
            if (!run_bench_decode_from_prefilled(prompt_tokens, shared_logits, p_ms, decode_steps, on_res, err, true)) {
                return false;
            }
        } else {
            if (!run_bench_decode(prompt_tokens, decode_steps, off_res, err, /*use_dspark=*/false)) return false;
            if (!run_bench_decode(prompt_tokens, decode_steps, on_res, err, /*use_dspark=*/true)) return false;
        }
        const size_t n = (std::min)(off_res.generated_tokens.size(), on_res.generated_tokens.size());
        for (size_t i = 0; i < n; ++i) {
            if (off_res.generated_tokens[i] != on_res.generated_tokens[i]) {
                first_mismatch_idx = (int32_t) i;
                break;
            }
        }
        if (first_mismatch_idx < 0 && off_res.generated_tokens.size() != on_res.generated_tokens.size()) {
            first_mismatch_idx = (int32_t) n;
        }
        return true;
    }

    /// Decode loop starting from an already-prefilled KV state & last-token logits (used by lossless checkpoint verify).
    bool run_bench_decode_from_prefilled(const std::vector<int32_t>& prompt_tokens,
                                         const std::vector<float>& prefill_logits, double prefill_ms,
                                         uint32_t decode_steps, Ds4BenchDecodeResult& out, std::string& err,
                                         bool use_dspark) {
        out = Ds4BenchDecodeResult{};
        out.prompt_tokens = (uint32_t) prompt_tokens.size();
        out.decode_steps = decode_steps;
        out.prefill_ms = prefill_ms;
        out.prefill_tok_s = (prefill_ms > 0.0) ? ((double) prompt_tokens.size() * 1000.0 / prefill_ms) : 0.0;
        const bool active_dspark = use_dspark && dspark_.is_open() && (cfg_.dspark_draft_max > 0u);
        out.dspark_enabled = active_dspark;
        out.dspark_draft_max = active_dspark ? (std::min)(cfg_.dspark_draft_max, dspark_.hparams().block_size) : 0u;
        out.dspark_p_min = active_dspark ? cfg_.dspark_p_min : 0.0f;
        out.dspark_p_min_decay = active_dspark ? cfg_.dspark_p_min_decay : 1.0f;
        out.dspark_draft_temp_scale = active_dspark ? cfg_.dspark_draft_temp_scale : 1.0f;
        out.dspark_tree_mode = archi_own::ds4_tree::tree_mode_name(cfg_.dspark_tree_mode);
        out.dspark_tree_gear_policy = archi_own::ds4_tree::tree_gear_policy_name(cfg_.dspark_tree_gear_policy);
        out.dspark_vram_gib = (double) dspark_.vram_bytes() / (1024.0 * 1024.0 * 1024.0);
        out.l1_vram_gib = (double) l1_vram_bytes_ / (1024.0 * 1024.0 * 1024.0);
        out.l2_ram_gib = (double) arena_.stats().l2_committed_bytes / (1024.0 * 1024.0 * 1024.0);

        auto argmax_ptr = [&](const float* lg) -> int32_t {
            int32_t best = 0;
            float bv = lg[0];
            for (uint32_t v = 1; v < hp_.vocab_size; ++v) {
                if (lg[v] > bv) { bv = lg[v]; best = (int32_t) v; }
            }
            return best;
        };

        eviction_guard_->request_begin();
        SyclDs4Ops::progress().busy.store(true);
        int32_t next_tok = argmax_ptr(prefill_logits.data());
        out.generated_tokens.push_back(next_tok);
        l1_hits_ = l2_hits_ = l3_hits_ = 0;
        l1_promotions_ = 0;
        const size_t T = prompt_tokens.size();
        const auto t_d0 = std::chrono::steady_clock::now();
        std::vector<float> last_logits;
        if (!active_dspark) {
            const std::vector<int32_t> single_eval{0};
            for (uint32_t s = 1; s < decode_steps; ++s) {
                const int32_t pos = (int32_t) (T + s - 1u);
                if (!forward_chunk(&next_tok, nullptr, 1u, pos, false, 0, single_eval, last_logits, nullptr, err)) {
                    SyclDs4Ops::progress().busy.store(false);
                    eviction_guard_->request_end();
                    return false;
                }
                next_tok = argmax_ptr(last_logits.data());
                out.generated_tokens.push_back(next_tok);
                ++out.dspark_rounds;
            }
        } else {
            int32_t anchor_tok = next_tok;
            std::vector<int32_t> eval_local;
            std::vector<float> win_logits;
            const uint32_t dyn_gear_cap = (cfg_.dspark_draft_max >= 4u) ? 7u : cfg_.dspark_draft_max;
            archi_own::ds4_tree::Ds4TreeGearController::Config gear_cfg{};
            gear_cfg.max_draft_cap = dyn_gear_cap;
            gear_cfg.enable_gear1_minitree = cfg_.enable_gear1_minitree;
            archi_own::ds4_tree::Ds4TreeGearController gear_ctrl(gear_cfg);
            while (out.generated_tokens.size() < decode_steps) {
                const auto t_round0 = std::chrono::steady_clock::now();
                const uint32_t rem = decode_steps - (uint32_t) out.generated_tokens.size();
                const int32_t pos0 = cur_seq_pos_;
                const bool ctx_ok = ((uint32_t) pos0 + 8u <= cfg_.max_ctx);
                const bool use_dyn_gear = ctx_ok &&
                    (cfg_.dspark_tree_mode == archi_own::ds4_tree::Ds4TreeMode::Auto) &&
                    (cfg_.dspark_tree_gear_policy == archi_own::ds4_tree::Ds4TreeGearPolicy::Dynamic);
                archi_own::ds4_tree::Ds4TreeGearDecision gear_dec{};
                uint32_t n_draft_req = (rem > 1u)
                                           ? (std::min)({cfg_.dspark_draft_max, dspark_.hparams().block_size, rem - 1u})
                                           : 0u;
                auto eff_tree_mode = ctx_ok ? cfg_.dspark_tree_mode : archi_own::ds4_tree::Ds4TreeMode::Off;
                if (use_dyn_gear && rem > 1u) {
                    gear_dec = gear_ctrl.decide();
                    n_draft_req = gear_dec.bypass_dspark ? 0u : (std::min)(gear_dec.max_draft, rem - 1u);
                    eff_tree_mode = gear_dec.mode;
                }
                archi_own::ds4_dspark::DsparkSyclDrafter::DsparkTreeDraftResult tree_res{};
                tree_res.W = 1u;
                tree_res.win_toks[0] = anchor_tok;
                tree_res.node_confs[0] = 1.0f;
                tree_res.meta = archi_own::ds4_tree::make_linear_tree_meta(1u);
                tree_res.topology = archi_own::ds4_tree::Ds4TreeTopology::T0_Linear;
                if (n_draft_req > 0u) {
                    const auto td0 = std::chrono::steady_clock::now();
                    auto eff_thr = cfg_.dspark_tree_thr;
                    if (use_dyn_gear && gear_dec.lean_minitree) {
                        eff_thr.p_branch_min = (std::max)(eff_thr.p_branch_min, 0.22f);
                        eff_thr.top2_trigger_prob = (std::max)(eff_thr.top2_trigger_prob, 0.24f);
                    }
                    if (!dspark_.draft_tree(anchor_tok, pos0, n_draft_req, cfg_.dspark_p_min,
                                            cfg_.dspark_p_min_decay, eff_tree_mode, eff_thr,
                                            tree_res, err)) {
                        SyclDs4Ops::progress().busy.store(false);
                        eviction_guard_->request_end();
                        return false;
                    }
                    out.dspark_draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                }
                const uint32_t W = tree_res.W;
                const uint32_t m = (W > 0u) ? (W - 1u) : 0u;
                eval_local.resize(W);
                for (uint32_t j = 0u; j < W; ++j) eval_local[j] = (int32_t) j;
                begin_speculative_verify_l1_tracking(use_dyn_gear && W > 1u, W, use_dyn_gear && gear_dec.demoted_l1_guard);
                const auto tv0 = std::chrono::steady_clock::now();
                if (!forward_chunk(tree_res.win_toks, nullptr, W, pos0, false, 0, eval_local, win_logits,
                                   nullptr, err, nullptr, &tree_res.meta)) {
                    end_speculative_verify_l1_tracking();
                    SyclDs4Ops::progress().busy.store(false);
                    eviction_guard_->request_end();
                    return false;
                }
                out.dspark_verify_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
                uint32_t path[8] = {0u};
                uint32_t n_keep = 1u;
                uint32_t n_accept = 0u;
                int32_t bonus_tok = -1;
                uint32_t u = 0u;
                while (true) {
                    uint32_t children[8];
                    uint32_t n_ch = 0u;
                    for (uint32_t c = u + 1u; c < W; ++c) {
                        if (tree_res.meta.parent[c] == (int8_t) u) children[n_ch++] = c;
                    }
                    const int32_t tgt = argmax_ptr(win_logits.data() + (size_t) u * hp_.vocab_size);
                    int hit_ci = -1;
                    for (uint32_t ci = 0u; ci < n_ch; ++ci) {
                        if (tree_res.win_toks[children[ci]] == tgt) { hit_ci = (int) ci; break; }
                    }
                    if (dspark_calib_file_.is_open() && n_ch > 0u) {
                        const uint32_t c0 = children[0];
                        const uint32_t i_beg = dspark_.hparams().sample_from_anchor ? 0u : 1u;
                        const uint32_t depth_c0 = (uint32_t) tree_res.meta.pos_off[c0];
                        if (depth_c0 >= 1u) {
                            dump_dspark_calib_record(tree_res.win_toks[u], tree_res.win_toks[c0], tgt,
                                                     (tree_res.win_toks[c0] == tgt) ? 1u : 0u,
                                                     i_beg + depth_c0 - 1u, tree_res.node_confs[c0]);
                        }
                    }
                    if (hit_ci >= 0) {
                        if (hit_ci > 0) ++out.tree_second_branch_rescues;
                        ++n_accept;
                        const uint32_t next_u = children[(uint32_t) hit_ci];
                        path[n_keep++] = next_u;
                        u = next_u;
                        if (out.generated_tokens.size() < decode_steps) out.generated_tokens.push_back(tgt);
                        if (out.generated_tokens.size() >= decode_steps) { bonus_tok = tgt; break; }
                    } else {
                        bonus_tok = tgt;
                        if (out.generated_tokens.size() < decode_steps) out.generated_tokens.push_back(bonus_tok);
                        break;
                    }
                }
                commit_verified_prefix_tree(pos0, path, n_keep, tree_res.meta);
                const auto ti0 = std::chrono::steady_clock::now();
                if (!dspark_.inject_context(dev_dspark_feats_, pos0, n_keep, err)) {
                    SyclDs4Ops::progress().busy.store(false);
                    eviction_guard_->request_end();
                    return false;
                }
                out.dspark_inject_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
                ++out.dspark_rounds;
                out.dspark_drafted += m;
                out.dspark_accepted += n_accept;
                out.tree_total_nodes += m;
                if (tree_res.topology == archi_own::ds4_tree::Ds4TreeTopology::T1_RootBranch) ++out.tree_t1_rounds;
                else if (tree_res.topology == archi_own::ds4_tree::Ds4TreeTopology::T2_Depth1Branch) ++out.tree_t2_rounds;
                else ++out.tree_t0_rounds;
                if (use_dyn_gear) {
                    const double round_ms = std::chrono::duration<double, std::milli>(
                                                std::chrono::steady_clock::now() - t_round0)
                                                .count();
                    gear_ctrl.observe_round(gear_dec.gear, m, n_accept, round_ms);
                }
                anchor_tok = bonus_tok;
            }
            for (uint8_t gi = 0u; gi < 4u; ++gi) out.tree_gear_rounds[gi] = gear_ctrl.gear_rounds(gi);
        }
        q_->wait();
        const double d_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_d0).count();
        SyclDs4Ops::progress().busy.store(false);
        eviction_guard_->request_end();
        const uint32_t timed_steps = (decode_steps > 1u) ? (decode_steps - 1u) : 1u;
        out.decode_ms = d_ms;
        out.decode_tok_s = (d_ms > 0.0) ? ((double) timed_steps * 1000.0 / d_ms) : 0.0;
        out.decode_ms_per_tok = d_ms / (double) timed_steps;
        out.l1_hits = l1_hits_;
        out.l2_hits = l2_hits_;
        out.l3_hits = l3_hits_;
        out.l1_promotions = l1_promotions_;
        out.dspark_accept_rate = (out.dspark_drafted > 0u) ? ((double) out.dspark_accepted / (double) out.dspark_drafted) : 0.0;
        out.dspark_mean_tok_per_round = (out.dspark_rounds > 0u) ? ((double) timed_steps / (double) out.dspark_rounds) : 1.0;
        return true;
    }

    /// Standalone long-context chunk Prefill benchmark (measures TTFT & tok/s with CED L21..39 pruning).
    bool run_bench_prefill(const std::vector<int32_t>& prompt_tokens, double& out_prefill_ms,
                           double& out_prefill_tok_s, uint64_t& out_l1, uint64_t& out_l2, uint64_t& out_l3,
                           int32_t& out_first_tok, std::string& err) {
        if (!open_) { err = "Ds4Engine: not open"; return false; }
        reset_kv_state();
        l1_hits_ = l2_hits_ = l3_hits_ = 0;
        eviction_guard_->request_begin();
        SyclDs4Ops::progress().busy.store(true);

        const auto t0 = std::chrono::steady_clock::now();
        std::vector<float> last_logits;
        if (!prefill_prompt_for_decode(prompt_tokens, last_logits, false, err)) {
            SyclDs4Ops::progress().busy.store(false);
            eviction_guard_->request_end();
            return false;
        }
        q_->wait();
        const auto t1 = std::chrono::steady_clock::now();
        SyclDs4Ops::progress().busy.store(false);
        eviction_guard_->request_end();

        out_prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        out_prefill_tok_s = (out_prefill_ms > 0.0) ? ((double) prompt_tokens.size() * 1000.0 / out_prefill_ms) : 0.0;
        out_l1 = l1_hits_;
        out_l2 = l2_hits_;
        out_l3 = l3_hits_;
        int32_t best = 0;
        if (!last_logits.empty()) {
            float bv = last_logits[0];
            for (uint32_t v = 1; v < hp_.vocab_size; ++v) {
                if (last_logits[v] > bv) { bv = last_logits[v]; best = (int32_t) v; }
            }
        }
        out_first_tok = best;
        return true;
    }

private:
    struct DevTensor {
        uint8_t* ptr = nullptr;
        int32_t ggml_type = 0;
        uint64_t nbytes = 0;
        std::vector<uint64_t> dims;
    };

    struct ChunkHooks {
        const Ds4GoldFile* gold = nullptr;
        bool pin_discrete = false;
        const std::unordered_map<int32_t, size_t>* tap_pos_to_idx = nullptr;
        std::array<std::vector<float>, kNumTaps>* got_taps = nullptr;
        std::vector<float>* got_dspark = nullptr;
        double* overlap_sum = nullptr;
        double* overlap_min = nullptr;
        size_t* overlap_cnt = nullptr;
        size_t* router_match = nullptr;
        size_t* router_total = nullptr;
        archi_own::ds4_cvec::Ds4TapSink* tap_sink = nullptr;
    };

    static bool is_device_integrated(const sycl::device& d) {
        const std::string name = d.get_info<sycl::info::device::name>();
        if (name.find("B70") != std::string::npos || name.find("B65") != std::string::npos ||
            name.find("B580") != std::string::npos || name.find("B570") != std::string::npos ||
            name.find("A770") != std::string::npos || name.find("A750") != std::string::npos ||
            name.find("A380") != std::string::npos) {
            return false;
        }
        return d.has(sycl::aspect::usm_system_allocations);
    }

    static sycl::device select_sycl_device() {
        auto gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
        if (gpus.empty()) {
            return sycl::device(sycl::default_selector_v);
        }
        // Prefer discrete Intel GPU (Arc Pro B70 / BMG) over iGPU.
        for (const auto& d : gpus) {
            const std::string name = d.get_info<sycl::info::device::name>();
            const bool uma = is_device_integrated(d);
            if (!uma && (name.find("Intel") != std::string::npos || name.find("Arc") != std::string::npos)) {
                return d;
            }
        }
        return gpus[0];
    }

    void parse_hparams(const std::string& pack_dir) {
        hp_ = Ds4HyperParams::make_default_748b();
        hp_.n_layers = meta_.n_layers;
        hp_.n_expert = meta_.n_expert;
        const std::filesystem::path mc = std::filesystem::path(pack_dir) / "model_config.json";
        std::string jtxt;
        if (json_mini::read_file_text(mc.string(), jtxt)) {
            int64_t iv = 0;
            double dv = 0.0;
            if (json_mini::extract_i64(jtxt, "deepseek41.embedding_length", iv, true)) hp_.d_model = (uint32_t) iv;
            if (json_mini::extract_i64(jtxt, "deepseek41.hyper_connection.count", iv, true)) hp_.hc_count = (uint32_t) iv;
            if (json_mini::extract_i64(jtxt, "deepseek41.attention.head_count", iv, true)) hp_.n_head = (uint32_t) iv;
            if (json_mini::extract_i64(jtxt, "deepseek41.attention.key_length", iv, true)) hp_.d_kv = (uint32_t) iv;
            if (json_mini::extract_i64(jtxt, "deepseek41.attention.q_lora_rank", iv, true)) hp_.q_lora_rank = (uint32_t) iv;
            if (json_mini::extract_i64(jtxt, "deepseek41.attention.output_group_count", iv, true)) hp_.output_group_count = (uint32_t) iv;
            if (json_mini::extract_i64(jtxt, "deepseek41.attention.output_lora_rank", iv, true)) hp_.output_lora_rank = (uint32_t) iv;
            if (json_mini::extract_i64(jtxt, "deepseek41.attention.sliding_window", iv, true)) hp_.swa_window = (uint32_t) iv;
            if (json_mini::extract_i64(jtxt, "deepseek41.rope.dimension_count", iv, true)) hp_.rope_dim = (uint32_t) iv;
            if (json_mini::extract_i64(jtxt, "deepseek41.attention.indexer.head_count", iv, true)) hp_.idx_head_count = (uint32_t) iv;
            if (json_mini::extract_i64(jtxt, "deepseek41.attention.indexer.key_length", iv, true)) hp_.idx_key_length = (uint32_t) iv;
            if (json_mini::extract_i64(jtxt, "deepseek41.attention.indexer.top_k", iv, true)) hp_.idx_top_k = (uint32_t) iv;
            if (json_mini::extract_i64(jtxt, "deepseek41.attention.indexer.candidate_source_layer", iv, true)) hp_.cand_source_layer = (int32_t) iv;
            if (json_mini::extract_i64(jtxt, "deepseek41.attention.indexer.candidate_top_k_blocks", iv, true)) hp_.cand_top_k_blocks = (uint32_t) iv;
            if (json_mini::extract_i64(jtxt, "deepseek41.attention.indexer.candidate_block_size", iv, true)) hp_.cand_block_size = (uint32_t) iv;
            if (json_mini::extract_i64(jtxt, "deepseek41.expert_used_count", iv, true)) hp_.expert_used = (uint32_t) iv;
            if (json_mini::extract_i64(jtxt, "deepseek41.expert_feed_forward_length", iv, true)) hp_.d_ff = (uint32_t) iv;
            if (json_mini::extract_f64(jtxt, "deepseek41.rope.freq_base", dv, true)) hp_.rope_freq_base = (float) dv;
            if (json_mini::extract_f64(jtxt, "deepseek41.attention.compress_rope_freq_base", dv, true)) hp_.compress_rope_freq_base = (float) dv;
            if (json_mini::extract_f64(jtxt, "deepseek41.rope.scaling.factor", dv, true)) hp_.yarn_factor = (float) dv;
            if (json_mini::extract_f64(jtxt, "deepseek41.rope.scaling.original_context_length", dv, true)) hp_.yarn_orig_ctx = (float) dv;
            if (json_mini::extract_f64(jtxt, "deepseek41.rope.scaling.yarn_beta_fast", dv, true)) hp_.yarn_beta_fast = (float) dv;
            if (json_mini::extract_f64(jtxt, "deepseek41.rope.scaling.yarn_beta_slow", dv, true)) hp_.yarn_beta_slow = (float) dv;
            if (json_mini::extract_f64(jtxt, "deepseek41.attention.layer_norm_rms_epsilon", dv, true)) hp_.rms_eps = (float) dv;
            if (json_mini::extract_f64(jtxt, "deepseek41.hyper_connection.epsilon", dv, true)) hp_.hc_eps = (float) dv;
            if (json_mini::extract_i64(jtxt, "deepseek41.hyper_connection.sinkhorn_iterations", iv, true)) hp_.sinkhorn_iters = (uint32_t) iv;
            if (json_mini::extract_f64(jtxt, "deepseek41.expert_weights_scale", dv, true)) hp_.expert_weights_scale = (float) dv;
            std::vector<uint64_t> arr;
            if (json_mini::extract_u64_array(jtxt, "deepseek41.attention.compress_ratios", arr, true) && arr.size() >= hp_.n_layers) {
                hp_.compress_ratios.resize(hp_.n_layers);
                for (uint32_t i = 0; i < hp_.n_layers; ++i) hp_.compress_ratios[i] = (int32_t) arr[i];
            }
            if (json_mini::extract_u64_array(jtxt, "deepseek41.attention.kv_source_layers", arr, true))
                hp_.kv_source_layers.assign(arr.begin(), arr.end());
            if (json_mini::extract_u64_array(jtxt, "deepseek41.attention.indexer.source_layers", arr, true))
                hp_.idx_source_layers.assign(arr.begin(), arr.end());
            if (json_mini::extract_u64_array(jtxt, "deepseek41.ple.layers", arr, true))
                hp_.ple_layers.assign(arr.begin(), arr.end());
        }
        for (const auto& t : meta_.dense_tensors) {
            if (t.name == "token_embd.weight" && t.dims.size() >= 2) {
                hp_.vocab_size = (uint32_t) t.dims[1];
                break;
            }
        }
    }

    static bool is_f32_small_param(const std::string& name) {
        return name.find("norm.weight") != std::string::npos ||
               name.find("hc_attn_") != std::string::npos ||
               name.find("hc_ffn_") != std::string::npos ||
               name.find("attn_sinks.weight") != std::string::npos ||
               name.find("engram_gate.weight") != std::string::npos ||
               name.find("exp_probs_b") != std::string::npos;
    }

    bool load_dense_weights(std::string& err) {
        const std::string dense_path =
            cfg_.dense_bin_path.empty() ? (std::filesystem::path(cfg_.pack_dir) / "dense.bin").string()
                                        : cfg_.dense_bin_path;
        archi_own::ds4_io::Ds4FastFileReader fast_rd;
        archi_own::ds4_io::Ds4FastFileReader::DoubleBufH2D fast_db;
        bool fast_ok = false;
        std::ifstream f;
        if (cfg_.enable_ds4_fastload) {
            if (fast_rd.open(dense_path, true, err) && fast_db.alloc(q_.get())) {
                fast_ok = true;
            } else {
                fast_rd.close();
                err.clear();
            }
        }
        if (!fast_ok) {
            f.open(dense_path, std::ios::binary);
            if (!f) { err = "Ds4Engine: cannot open " + dense_path; return false; }
        }

        // Allocate dense pool in 256 MiB VRAM slabs (keeps single allocation small & driver-friendly).
        constexpr uint64_t kSlabCap = 256ull << 20;
        uint8_t* cur_slab = nullptr;
        uint64_t cur_off = 0, cur_cap = 0;

        auto alloc_in_pool = [&](uint64_t nb) -> uint8_t* {
            const uint64_t need = align_up_u64(nb, 256ull);
            if (!cur_slab || cur_off + need > cur_cap) {
                const uint64_t alloc_sz = (std::max)(kSlabCap, need);
                cur_slab = sycl::malloc_device<uint8_t>(alloc_sz, *q_);
                if (!cur_slab) return nullptr;
                dense_slabs_.push_back(cur_slab);
                dense_vram_bytes_ += alloc_sz;
                cur_off = 0;
                cur_cap = alloc_sz;
            }
            uint8_t* p = cur_slab + cur_off;
            cur_off += need;
            return p;
        };

        // Phase XT-8A: Vertically fuse [attn_q_a; attn_kv] contiguously in VRAM per layer (0 B extra VRAM!).
        std::unordered_map<std::string, const Ds4DenseTensorEntry*> dense_by_name;
        dense_by_name.reserve(meta_.dense_tensors.size());
        for (const auto& t : meta_.dense_tensors) dense_by_name[t.name] = &t;

        fused_qkv_dev_.assign(hp_.n_layers, DevTensor{});
        std::unordered_set<std::string> skip_dense;
        std::vector<uint8_t> host_buf;
        std::vector<float> f32_buf;
        for (uint32_t L = 0u; L < hp_.n_layers; ++L) {
            const std::string pfx = "blk." + std::to_string(L) + ".";
            const auto it_qa = dense_by_name.find(pfx + "attn_q_a.weight");
            const auto it_kv = dense_by_name.find(pfx + "attn_kv.weight");
            if (it_qa == dense_by_name.end() || it_kv == dense_by_name.end()) continue;
            const auto* tqa = it_qa->second;
            const auto* tkv = it_kv->second;
            const size_t rb = own::cpu::traits::row_size(tqa->ggml_type, (int64_t) hp_.d_model);
            if (tqa->ggml_type == tkv->ggml_type && rb > 0u &&
                tqa->nbytes == (uint64_t) hp_.q_lora_rank * rb &&
                tkv->nbytes == (uint64_t) hp_.d_kv * rb) {
                const uint64_t tot = tqa->nbytes + tkv->nbytes;
                uint8_t* ptr = alloc_in_pool(tot);
                if (!ptr) { err = "Ds4Engine: VRAM OOM allocating fused qkv L" + std::to_string(L); return false; }
                if (fast_ok) {
                    if (!fast_rd.stream_range_to_device(fast_db, tqa->offset, tqa->nbytes, ptr, err) ||
                        !fast_rd.stream_range_to_device(fast_db, tkv->offset, tkv->nbytes, ptr + tqa->nbytes, err)) {
                        return false;
                    }
                } else {
                    host_buf.resize((size_t) tot);
                    f.seekg((std::streamoff) tqa->offset, std::ios::beg);
                    if (!f.read(reinterpret_cast<char*>(host_buf.data()), (std::streamsize) tqa->nbytes)) {
                        err = "Ds4Engine: failed reading fused attn_q_a L" + std::to_string(L);
                        return false;
                    }
                    f.seekg((std::streamoff) tkv->offset, std::ios::beg);
                    if (!f.read(reinterpret_cast<char*>(host_buf.data() + tqa->nbytes), (std::streamsize) tkv->nbytes)) {
                        err = "Ds4Engine: failed reading fused attn_kv L" + std::to_string(L);
                        return false;
                    }
                    q_->memcpy(ptr, host_buf.data(), (size_t) tot).wait();
                }

                DevTensor dqa{};
                dqa.ptr = ptr;
                dqa.ggml_type = tqa->ggml_type;
                dqa.nbytes = tqa->nbytes;
                dqa.dims = tqa->dims;
                dense_dev_[tqa->name] = std::move(dqa);

                DevTensor dkv{};
                dkv.ptr = ptr + tqa->nbytes;
                dkv.ggml_type = tkv->ggml_type;
                dkv.nbytes = tkv->nbytes;
                dkv.dims = tkv->dims;
                dense_dev_[tkv->name] = std::move(dkv);

                DevTensor dfused{};
                dfused.ptr = ptr;
                dfused.ggml_type = tqa->ggml_type;
                dfused.nbytes = tot;
                dfused.dims = {hp_.d_model, (uint64_t) (hp_.q_lora_rank + hp_.d_kv)};
                fused_qkv_dev_[L] = std::move(dfused);

                skip_dense.insert(tqa->name);
                skip_dense.insert(tkv->name);
            }
        }

        // Phase XT-8B-3: Sort remaining dense tensors by ascending file offset for sequential NVMe NO_BUFFERING streaming!
        std::vector<const Ds4DenseTensorEntry*> rem_dense;
        rem_dense.reserve(meta_.dense_tensors.size());
        for (const auto& t : meta_.dense_tensors) {
            if (!skip_dense.count(t.name)) rem_dense.push_back(&t);
        }
        if (fast_ok) {
            std::sort(rem_dense.begin(), rem_dense.end(),
                      [](const Ds4DenseTensorEntry* a, const Ds4DenseTensorEntry* b) { return a->offset < b->offset; });
        }

        for (const Ds4DenseTensorEntry* tp : rem_dense) {
            const auto& t = *tp;
            if (t.name == "token_embd.weight") {
                token_embd_host_.resize((size_t) t.nbytes);
                if (fast_ok) {
                    if (!fast_rd.read_exact_range(t.offset, t.nbytes, token_embd_host_.data(), err)) return false;
                } else {
                    f.seekg((std::streamoff) t.offset, std::ios::beg);
                    if (!f.read(reinterpret_cast<char*>(token_embd_host_.data()), (std::streamsize) t.nbytes)) {
                        err = "Ds4Engine: failed reading token_embd.weight";
                        return false;
                    }
                }
                token_embd_type_ = t.ggml_type;
                token_embd_row_bytes_ = own::cpu::traits::row_size(t.ggml_type, (int64_t) hp_.d_model);
                continue;
            }
            DevTensor dt{};
            dt.dims = t.dims;
            const bool need_f32 = is_f32_small_param(t.name) && t.ggml_type != 0;
            if (fast_ok && !need_f32) {
                dt.ggml_type = t.ggml_type;
                dt.nbytes = t.nbytes;
                dt.ptr = alloc_in_pool(dt.nbytes);
                if (!dt.ptr) { err = "Ds4Engine: VRAM OOM allocating dense tensor " + t.name; return false; }
                if (!fast_rd.stream_range_to_device(fast_db, t.offset, dt.nbytes, dt.ptr, err)) return false;
            } else {
                host_buf.resize((size_t) t.nbytes);
                if (fast_ok) {
                    if (!fast_rd.read_exact_range(t.offset, t.nbytes, host_buf.data(), err)) return false;
                } else {
                    f.seekg((std::streamoff) t.offset, std::ios::beg);
                    if (!f.read(reinterpret_cast<char*>(host_buf.data()), (std::streamsize) t.nbytes)) {
                        err = "Ds4Engine: failed reading dense tensor " + t.name;
                        return false;
                    }
                }
                if (need_f32) {
                    uint64_t nel = 1;
                    for (uint64_t d : t.dims) nel *= d;
                    f32_buf.resize((size_t) nel);
                    own::cpu::traits::to_float(t.ggml_type, host_buf.data(), f32_buf.data(), (int64_t) nel);
                    dt.ggml_type = 0;
                    dt.nbytes = nel * sizeof(float);
                    dt.ptr = alloc_in_pool(dt.nbytes);
                    if (!dt.ptr) { err = "Ds4Engine: VRAM OOM allocating dense tensor " + t.name; return false; }
                    q_->memcpy(dt.ptr, f32_buf.data(), (size_t) dt.nbytes).wait();
                } else {
                    dt.ggml_type = t.ggml_type;
                    dt.nbytes = t.nbytes;
                    dt.ptr = alloc_in_pool(dt.nbytes);
                    if (!dt.ptr) { err = "Ds4Engine: VRAM OOM allocating dense tensor " + t.name; return false; }
                    q_->memcpy(dt.ptr, host_buf.data(), (size_t) dt.nbytes).wait();
                }
            }
            dense_dev_[t.name] = std::move(dt);
        }
        if (fast_ok) {
            fast_db.flush();
            q_->wait();
        }
        return true;
    }

    const DevTensor* find_dense(const std::string& name) const noexcept {
        auto it = dense_dev_.find(name);
        return (it != dense_dev_.end()) ? &it->second : nullptr;
    }

    bool alloc_kv_and_scratch(std::string& err) {
        const uint32_t D = hp_.d_model;
        const uint32_t HC = hp_.hc_count;
        const uint32_t C = (std::max)(1u, cfg_.prefill_chunk);

        // 1. Pre-build RoPE inv_freq tables in FP64 -> upload FP32 to GPU.
        std::vector<double> r0_d, comp_d;
        rope_build_inv_freq(hp_.rope_dim, hp_.rope_freq_base, false, 1.0f, hp_.yarn_orig_ctx, hp_.yarn_beta_fast, hp_.yarn_beta_slow, r0_d);
        rope_build_inv_freq(hp_.rope_dim, hp_.compress_rope_freq_base, true, hp_.yarn_factor, hp_.yarn_orig_ctx, hp_.yarn_beta_fast, hp_.yarn_beta_slow, comp_d);
        std::vector<float> r0_f(r0_d.begin(), r0_d.end()), comp_f(comp_d.begin(), comp_d.end());
        dev_inv_freq_r0_ = sycl::malloc_device<float>(r0_f.size(), *q_);
        dev_inv_freq_comp_ = sycl::malloc_device<float>(comp_f.size(), *q_);
        if (!dev_inv_freq_r0_ || !dev_inv_freq_comp_) { err = "VRAM OOM for RoPE tables"; return false; }
        q_->memcpy(dev_inv_freq_r0_, r0_f.data(), r0_f.size() * sizeof(float)).wait();
        q_->memcpy(dev_inv_freq_comp_, comp_f.data(), comp_f.size() * sizeof(float)).wait();

        // 2. CSA2 4 KV-source caches (890 B/tok) + 40 SWA-128 rings (11.8 MiB).
        kv_caches_.resize(hp_.kv_source_layers.size());
        for (size_t i = 0; i < hp_.kv_source_layers.size(); ++i) {
            const int32_t L = hp_.kv_source_layers[i];
            const int32_t r = hp_.compress_ratio(L);
            const uint32_t max_ent = (cfg_.max_ctx + (uint32_t) r - 1u) / (uint32_t) r + 2u;
            if (!kv_caches_[i].alloc(*q_, max_ent, r)) { err = "VRAM OOM for CSA2 KV cache"; return false; }
            scratch_vram_bytes_ += (uint64_t) max_ent * 356ull;
        }
        swa_rings_.resize(hp_.n_layers);
        for (uint32_t L = 0; L < hp_.n_layers; ++L) {
            if (!swa_rings_[L].alloc(*q_, kSwaRingCap)) { err = "VRAM OOM for SWA ring"; return false; }
            if (swa_rings_[L].cap < hp_.swa_window + 8u) {
                err = "Ds4Engine: SWA ring cap (" + std::to_string(swa_rings_[L].cap) +
                      ") < swa_window + 8 (" + std::to_string(hp_.swa_window + 8u) + ")";
                return false;
            }
            scratch_vram_bytes_ += (uint64_t) kSwaRingCap * 512ull * sizeof(float);
        }

        // 3. Working activation buffers (sized for max chunk C = prefill_chunk).
        auto alloc_f = [&](size_t n) -> float* {
            float* p = sycl::malloc_device<float>(n, *q_);
            if (p) scratch_vram_bytes_ += n * sizeof(float);
            return p;
        };
        auto alloc_i = [&](size_t n) -> int32_t* {
            int32_t* p = sycl::malloc_device<int32_t>(n, *q_);
            if (p) scratch_vram_bytes_ += n * sizeof(int32_t);
            return p;
        };

        dev_H_ = alloc_f((size_t) C * HC * D);
        dev_pre_prev_ = alloc_f((size_t) C * HC);
        dev_mix_pre_ = alloc_f((size_t) C * HC);
        dev_mix_post_ = alloc_f((size_t) C * HC);
        dev_mix_comb_ = alloc_f((size_t) C * HC * HC);
        dev_x_in_ = alloc_f((size_t) C * D);
        dev_h_norm_ = alloc_f((size_t) C * D);
        dev_sub_out_ = alloc_f((size_t) C * D);
        dev_qkv_tmp_ = alloc_f(8u * (size_t) (hp_.q_lora_rank + hp_.d_kv));
        dev_qa_norm_ = alloc_f((size_t) C * hp_.q_lora_rank);
        dev_swa_chunk_ = alloc_f((size_t) C * hp_.d_kv);
        dev_ckv_ = alloc_f((size_t) C * hp_.d_kv);
        dev_cgate_ = alloc_f((size_t) C * hp_.d_kv);
        dev_comp_latent_ = alloc_f((size_t) C * hp_.d_kv);
        dev_idx_k_tmp_ = alloc_f((size_t) C * hp_.idx_key_length);

        // Micro-chunked attention/output/engram buffers (micro_t = 64 -> keeps Q/O at 8 MiB each!)
        constexpr uint32_t kMicroT = 64u;
        const uint32_t q_full = hp_.n_head * hp_.d_kv;
        const uint32_t oa_dim = hp_.output_group_count * hp_.output_lora_rank;
        const uint32_t group_in = q_full / hp_.output_group_count;
        dev_q_micro_ = alloc_f((size_t) kMicroT * q_full);
        dev_o_micro_ = alloc_f((size_t) kMicroT * q_full);
        dev_oa_micro_ = alloc_f((size_t) kMicroT * oa_dim);
        dev_grp_in_ = alloc_f((size_t) kMicroT * group_in);
        dev_grp_out_ = alloc_f((size_t) kMicroT * hp_.output_lora_rank);

        // Engram buffers (micro_t = 64; sized for max(Q5_K 176 B, MXFP8 272 B aligned slot stride))
        const uint32_t ple_in = hp_.ple_heads_per_layer * hp_.ple_dim;
        dev_eng_raw_ = sycl::malloc_device<uint8_t>((size_t) kMicroT * hp_.ple_heads_per_layer * kDs4EngramMxfp8SlotStride, *q_);
        dev_eng_f32_ = alloc_f((size_t) kMicroT * ple_in);
        dev_eng_kv_ = alloc_f((size_t) kMicroT * (HC + 1u) * D);
        dev_is_dead_ = sycl::malloc_device<uint8_t>(C, *q_);

        // Indexer buffers (score_buf capped at 64 MiB = 16M floats -> dynamically sub-chunks for any ctx!)
        idx_score_cap_floats_ = 16u * 1024u * 1024u;
        dev_iq_ = alloc_f((size_t) kMicroT * hp_.idx_head_count * hp_.idx_key_length);
        dev_iw_ = alloc_f((size_t) C * hp_.idx_head_count);
        dev_idx_scores_ = alloc_f(idx_score_cap_floats_);
        dev_idx_blk_scores_ = alloc_f(idx_score_cap_floats_ / 4u);
        dev_idx_cand_scores_ = alloc_f((size_t) kMicroT * hp_.cand_top_k_blocks * hp_.cand_block_size);
        dev_idx_cand_ids_ = alloc_i((size_t) kMicroT * hp_.cand_top_k_blocks * hp_.cand_block_size);
        dev_cand_blocks_l20_ = alloc_i((size_t) C * hp_.cand_top_k_blocks);
        dev_cand_cnt_l20_ = alloc_i(C);
        dev_active_idx_ = alloc_i((size_t) C * hp_.idx_top_k);
        dev_active_cnt_ = alloc_i(C);

        // MoE buffers (sized for both layer-batched Decode/Verify and 1-H2D Prefill)
        dev_router_logits_ = alloc_f((size_t) C * hp_.n_expert);
        dev_router_ids_ = alloc_i((size_t) C * hp_.expert_used);
        dev_router_wts_ = alloc_f((size_t) C * hp_.expert_used);
        dev_pinned_router_ = sycl::malloc_device<int16_t>((size_t) C * hp_.expert_used, *q_);
        dev_exp_x_ = alloc_f((size_t) C * D);
        dev_exp_gate_ = alloc_f((size_t) C * hp_.d_ff);
        dev_exp_up_ = alloc_f((size_t) C * hp_.d_ff);
        dev_exp_out_ = alloc_f((size_t) C * D);
        dev_exp_tok_ids_ = alloc_i((size_t) C * hp_.expert_used);
        dev_exp_tok_wts_ = alloc_f((size_t) C * hp_.expert_used);
        dev_logits_out_ = alloc_f((size_t) kMicroT * hp_.vocab_size);

        // Layer-batched multi-expert buffers (Device + Host Pinned USM ring -> zero per-layer defensive q_->wait()!)
        dev_batched_act_ = alloc_f((size_t) kMaxBatchHits * hp_.d_ff);
        dev_batched_out_ = alloc_f((size_t) kMaxBatchHits * D);
        dev_slot_out_ = alloc_f(8u * (size_t) (std::max)(8u, hp_.expert_used) * D);
        dev_slot_wts_ = alloc_f(8u * (size_t) (std::max)(8u, hp_.expert_used));
        dev_task_ring_ = sycl::malloc_device<Ds4ExpertTaskDesc>((size_t) kTaskRingSlots * kMaxBatchTasks, *q_);
        scratch_vram_bytes_ += (uint64_t) kTaskRingSlots * kMaxBatchTasks * sizeof(Ds4ExpertTaskDesc);

        h_pin_logits_ = sycl::malloc_host<float>(8u * (size_t) hp_.vocab_size, *q_);
        h_pin_task_ring_ = sycl::malloc_host<Ds4ExpertTaskDesc>((size_t) kTaskRingSlots * kMaxBatchTasks, *q_);
        h_pin_rids_ = sycl::malloc_host<int32_t>((size_t) C * hp_.expert_used, *q_);
        h_pin_rwts_ = sycl::malloc_host<float>((size_t) C * hp_.expert_used, *q_);
        h_pin_decode_x_ = sycl::malloc_host<float>(8u * D, *q_);
        h_pin_cpu_acc_ = sycl::malloc_host<float>((size_t) kCpuAccRingSlots * 8u * D, *q_);
        h_pin_pre_tids_ = sycl::malloc_host<int32_t>((size_t) C * hp_.expert_used, *q_);
        h_pin_pre_twts_ = sycl::malloc_host<float>((size_t) C * hp_.expert_used, *q_);
        h_pin_pre_x_ = sycl::malloc_host<float>((size_t) C * D, *q_);
        h_pin_H_ = sycl::malloc_host<float>((size_t) C * HC * D, *q_);
        h_pin_pre_ = sycl::malloc_host<float>((size_t) C * HC, *q_);
        h_pin_is_dead_ = sycl::malloc_host<uint8_t>(C, *q_);
        h_pin_eng_raw_ = sycl::malloc_host<uint8_t>(2u * (size_t) kMicroT * hp_.ple_heads_per_layer * kDs4EngramMxfp8SlotStride, *q_);

        // Phase DS-3.6: Single-transaction contiguous D2H slab for Decode/Verify (rids + rwts + h_norm -> 1 D2H/layer!)
        d2h_off_rwts_ = align_up_sz(8u * (size_t) hp_.expert_used * sizeof(int32_t), 64u);
        d2h_off_hnorm_ = align_up_sz(d2h_off_rwts_ + 8u * (size_t) hp_.expert_used * sizeof(float), 64u);
        d2h_slab_bytes_ = d2h_off_hnorm_ + 8u * (size_t) D * sizeof(float);
        dev_d2h_slab_ = sycl::malloc_device<uint8_t>(d2h_slab_bytes_, *q_);
        scratch_vram_bytes_ += d2h_slab_bytes_;
        h_pin_d2h_slab_ = sycl::malloc_host<uint8_t>(d2h_slab_bytes_, *q_);
        // Phase XT-8A: Device USM indirect step control + Pinned Host USM per-layer Doorbell slots (~4.7 MiB host RAM).
        d_step_ctrl_ = sycl::malloc_device<archi_own::ds4_tree::Ds4StepCtrl>(1u, *q_);
        if (d_step_ctrl_) scratch_vram_bytes_ += sizeof(archi_own::ds4_tree::Ds4StepCtrl);
        h_pin_step_ctrl_ = sycl::malloc_host<archi_own::ds4_tree::Ds4StepCtrl>(1u, *q_);
        h_pin_sync_slots_ = sycl::malloc_host<archi_own::ds4_tree::Ds4DecodeSyncSlot>(hp_.n_layers, *q_);
        if (h_pin_sync_slots_) {
            std::memset(h_pin_sync_slots_, 0, (size_t) hp_.n_layers * sizeof(archi_own::ds4_tree::Ds4DecodeSyncSlot));
        }
        h_pin_stage_marker_ = sycl::malloc_host<uint32_t>(hp_.n_layers, *q_);
        if (h_pin_stage_marker_) {
            std::memset(h_pin_stage_marker_, 0, (size_t) hp_.n_layers * sizeof(uint32_t));
        }
        if (dev_d2h_slab_) {
            dev_d2h_rids_ = reinterpret_cast<int32_t*>(dev_d2h_slab_);
            dev_d2h_rwts_ = reinterpret_cast<float*>(dev_d2h_slab_ + d2h_off_rwts_);
            dev_d2h_hnorm_ = reinterpret_cast<float*>(dev_d2h_slab_ + d2h_off_hnorm_);
        }
        if (h_pin_d2h_slab_) {
            h_pin_d2h_rids_ = reinterpret_cast<int32_t*>(h_pin_d2h_slab_);
            h_pin_d2h_rwts_ = reinterpret_cast<float*>(h_pin_d2h_slab_ + d2h_off_rwts_);
            h_pin_d2h_hnorm_ = reinterpret_cast<float*>(h_pin_d2h_slab_ + d2h_off_hnorm_);
        }

        task_ring_cursor_ = 0u;
        cpu_acc_cursor_ = 0u;
        eng_ring_cursor_ = 0u;
        l3_bank_cursor_ = 0u;
        l2_pin_cursor_ = 0u;

        // L3/L2 GPU double-buffered staging slots (2 banks x 8 slots) + 4-bank x 8 4096B-aligned Pinned Host USM L3 slabs
        // + 3-bank x 8 4096B-aligned Pinned Host USM L2-GPU staging slabs for Dual-Queue Copy Engine H2D overlap.
        max_expert_stride_ = 4096u;
        for (const auto& lm : meta_.layers) max_expert_stride_ = (std::max)(max_expert_stride_, lm.stride_bytes);
        for (uint32_t sb = 0; sb < kDevStageBanks; ++sb) {
            dev_exp_stage_buf_[sb] = sycl::malloc_device<uint8_t>((size_t) kL3BankSlots * max_expert_stride_, *q_);
            if (dev_exp_stage_buf_[sb]) scratch_vram_bytes_ += (uint64_t) kL3BankSlots * max_expert_stride_;
        }
        dev_exp_stage_ = dev_exp_stage_buf_[0];
        dev_stage_cursor_ = 0u;
        l3_host_slabs_.resize((size_t) kL3HostBanks * kL3BankSlots, nullptr);
        for (uint32_t k = 0; k < kL3HostBanks * kL3BankSlots; ++k) {
            l3_host_slabs_[k] = static_cast<uint8_t*>(sycl::aligned_alloc_host(4096u, max_expert_stride_, *q_));
            if (!l3_host_slabs_[k]) {
                err = "sycl::aligned_alloc_host(4096) failed for L3 Pinned USM slab";
                return false;
            }
            if ((reinterpret_cast<uintptr_t>(l3_host_slabs_[k]) & 4095u) != 0u) {
                err = "L3 Pinned USM slab violates 4096 B Direct I/O alignment contract";
                return false;
            }
        }
        l2_pin_slabs_.resize((size_t) kL2PinBanks * kL3BankSlots, nullptr);
        for (uint32_t k = 0; k < kL2PinBanks * kL3BankSlots; ++k) {
            l2_pin_slabs_[k] = static_cast<uint8_t*>(sycl::aligned_alloc_host(4096u, max_expert_stride_, *q_));
            if (!l2_pin_slabs_[k]) {
                err = "sycl::aligned_alloc_host(4096) failed for L2-GPU Pinned USM slab";
                return false;
            }
            if ((reinterpret_cast<uintptr_t>(l2_pin_slabs_[k]) & 4095u) != 0u) {
                err = "L2-GPU Pinned USM slab violates 4096 B alignment contract";
                return false;
            }
        }

        // Speculative verify-window odd-token rollback buffers for ratio==2 KV source layers (L02/L08/L14).
        dev_win_ckv_ = alloc_f(kv_caches_.size() * kMaxWinRollback * hp_.d_kv);
        dev_win_cgate_ = alloc_f(kv_caches_.size() * kMaxWinRollback * hp_.d_kv);

        // Optional DSpark target-layer feature capture buffer (trailing <= 128 tokens x n_target_layers x D).
        if (dspark_.is_open()) {
            dspark_feat_slots_ = (uint32_t) dspark_.hparams().target_layers.size();
            dspark_feat_cap_ = (std::max<uint32_t>)(dspark_.hparams().swa_window, 128u);
            dev_dspark_feats_ = alloc_f((size_t) dspark_feat_cap_ * dspark_feat_slots_ * D);
            if (!dev_dspark_feats_) { err = "VRAM OOM for DSpark feature capture buffer"; return false; }
        }

        // Phase XT-9A: Zero-weight-scratch XMX prefill buffer (T_chunk=256 streaming: 256 * 8192 * 2 B = 4.0 MiB + 1 KiB).
        // Eliminates the legacy 160 MiB w_f16 + 16 MiB x_f16 allocation (-172.0 MiB scratch -> +21..22 L1 VRAM slots).
        const uint32_t xmx_max_t = (std::min<uint32_t>)(C, 256u);
        const size_t xmx_x_elems = (size_t) xmx_max_t * (std::max<uint32_t>)(8192u, hp_.d_model);
        if (!xmx_scratch_.alloc(*q_, xmx_x_elems, xmx_max_t)) {
            err = "VRAM OOM for XT-9A lightweight XMX scratch";
            return false;
        }
        scratch_vram_bytes_ += xmx_scratch_.bytes_allocated();

        bool stages_ok = true;
        for (uint32_t sb = 0; sb < kDevStageBanks; ++sb) {
            if (!dev_exp_stage_buf_[sb]) stages_ok = false;
        }
        if (!dev_H_ || !dev_q_micro_ || !dev_o_micro_ || !dev_idx_scores_ ||
            !stages_ok || !dev_logits_out_ ||
            !dev_win_ckv_ || !dev_win_cgate_ || !dev_batched_act_ || !dev_batched_out_ ||
            !dev_slot_out_ || !dev_slot_wts_ || !dev_task_ring_ || !h_pin_logits_ ||
            !h_pin_task_ring_ || !h_pin_rids_ || !h_pin_rwts_ || !h_pin_decode_x_ || !h_pin_cpu_acc_ ||
            !h_pin_pre_tids_ || !h_pin_pre_twts_ || !h_pin_pre_x_ || !h_pin_H_ || !h_pin_pre_ || !h_pin_is_dead_ ||
            !h_pin_eng_raw_ || !dev_d2h_slab_ || !h_pin_d2h_slab_) {
            err = "VRAM/Pinned-USM OOM allocating DS4 scratch buffers";
            return false;
        }
        return true;
    }

    uint32_t compute_safe_l1_slots() const noexcept {
        if (cfg_.l1_slots >= 0) {
            return (uint32_t) (std::min<size_t>)((size_t) cfg_.l1_slots, meta_.ranked.size());
        }
        // Keep safe VRAM reserve for WDDM / display / fragmentation headroom (accounts for DSpark VRAM when loaded).
        const uint64_t reserve = is_integrated_gpu_
                                     ? (8ull << 30)
                                     : (uint64_t) ((std::max)(0.5, cfg_.vram_reserve_gb) * 1024.0 * 1024.0 * 1024.0);
        const uint64_t used = dense_vram_bytes_ + scratch_vram_bytes_ + dspark_.vram_bytes() + reserve;
        if (device_global_mem_ <= used) return 0u;
        uint64_t budget = device_global_mem_ - used;
        uint32_t cnt = 0;
        for (size_t r = 0; r < meta_.ranked.size(); ++r) {
            const uint32_t sz = meta_.expert_stride(meta_.ranked[r].first);
            if ((uint64_t) sz > budget) break;
            budget -= sz;
            ++cnt;
        }
        return cnt;
    }

    bool load_l1_vram_experts(uint32_t l1_n, std::string& err) {
        const size_t total_exp = (size_t) meta_.n_layers * meta_.n_expert;
        l1_dev_ptrs_.assign(total_exp, nullptr);

        // Allocate L1 VRAM in 256 MiB slabs and fill via 4096B-aligned FILE_FLAG_NO_BUFFERING reads (0 page cache).
        constexpr uint64_t kL1SlabCap = 256ull << 20;
        uint8_t* cur_slab = nullptr;
        uint64_t cur_off = 0, cur_cap = 0;

        struct L1Item {
            int32_t layer;
            int32_t expert;
            uint64_t file_offset;
            uint32_t stride_bytes;
            uint8_t* dev_dst;
            uint32_t strp_rank;
        };
        std::vector<L1Item> items;
        items.reserve(l1_n);

        for (uint32_t r = 0; r < l1_n && r < meta_.ranked.size(); ++r) {
            const auto [l, e] = meta_.ranked[r];
            const uint32_t stride = meta_.expert_stride(l);
            if (!cur_slab || cur_off + stride > cur_cap) {
                const uint64_t sz = (std::max<uint64_t>)(kL1SlabCap, stride);
                cur_slab = sycl::malloc_device<uint8_t>(sz, *q_);
                if (!cur_slab) {
                    // Stop filling L1 cleanly if VRAM limit is reached earlier than predicted.
                    break;
                }
                l1_vram_slabs_.push_back(cur_slab);
                l1_vram_bytes_ += sz;
                cur_off = 0;
                cur_cap = sz;
            }
            uint8_t* dst = cur_slab + cur_off;
            cur_off += stride;
            l1_dev_ptrs_[(size_t) l * meta_.n_expert + (size_t) e] = dst;
            items.push_back(L1Item{l, e, meta_.expert_offset(l, e), stride, dst, r});
        }

        // Sort in ascending file offset for fast sequential NVMe streaming into VRAM.
        std::sort(items.begin(), items.end(),
                  [](const L1Item& a, const L1Item& b) { return a.file_offset < b.file_offset; });

        // Batch read experts via DualNvmeExpertReader and copy to VRAM (ping-pong double-buffered when fastload ON).
        const size_t total_slabs = l3_host_slabs_.size();
        const bool ping_pong = cfg_.enable_ds4_fastload && (total_slabs >= 2u);
        const size_t batch = ping_pong ? (total_slabs / 2u) : total_slabs;
        std::vector<ReadReq> reqs;
        reqs.reserve(batch);
        sycl::event bank_ev[2]{};
        bool bank_busy[2] = {false, false};
        int cur_bank = 0;
        for (size_t i = 0; i < items.size(); i += batch) {
            const size_t nb = (std::min)(batch, items.size() - i);
            const size_t slab_base = ping_pong ? ((size_t) cur_bank * batch) : 0u;
            if (ping_pong && bank_busy[cur_bank]) {
                bank_ev[cur_bank].wait();
                bank_busy[cur_bank] = false;
            }
            reqs.clear();
            for (size_t k = 0; k < nb; ++k) {
                const auto& it = items[i + k];
                ReadReq rq{};
                rq.file_offset = it.file_offset;
                rq.stride_bytes = it.stride_bytes;
                rq.blob_bytes = meta_.expert_blob(it.layer);
                rq.dst = l3_host_slabs_[slab_base + k];
                rq.layer = it.layer;
                rq.expert = it.expert;
                reqs.push_back(rq);
            }
            if (!arena_.l3_reader().read_batch_async(reqs.data(), reqs.size())) {
                err = "Ds4Engine: failed loading L1 VRAM experts from DualNvmeExpertReader";
                return false;
            }
            sycl::event last_ev{};
            for (size_t k = 0; k < nb; ++k) {
                last_ev = q_->memcpy(items[i + k].dev_dst, l3_host_slabs_[slab_base + k], items[i + k].stride_bytes);
            }
            if (ping_pong) {
                bank_ev[cur_bank] = last_ev;
                bank_busy[cur_bank] = true;
                cur_bank = 1 - cur_bank;
            } else {
                q_->wait();
            }
        }
        if (ping_pong) {
            for (int b = 0; b < 2; ++b) {
                if (bank_busy[b]) bank_ev[b].wait();
            }
        }

        // Phase XT-6 Track 1: Initialize stride_bytes size-class pools for O(1) dynamic L1 VRAM promotion.
        l1_slots_.clear();
        l1_slot_of_exp_.assign(total_exp, -1);
        exp_session_hits_.assign(total_exp, 0u);
        l1_class_slots_.clear();
        l1_class_hand_.clear();
        layer_size_class_.assign(meta_.n_layers, 0u);
        std::vector<uint32_t> unique_strides;
        for (uint32_t l = 0; l < meta_.n_layers; ++l) {
            const uint32_t sb = meta_.expert_stride((int32_t) l);
            uint32_t cls = (uint32_t) unique_strides.size();
            for (uint32_t c = 0; c < unique_strides.size(); ++c) {
                if (unique_strides[c] == sb) { cls = c; break; }
            }
            if (cls == unique_strides.size()) unique_strides.push_back(sb);
            layer_size_class_[l] = cls;
        }
        l1_class_slots_.resize(unique_strides.size());
        l1_class_hand_.assign(unique_strides.size(), 0u);
        l1_slots_.reserve(items.size());
        initial_l1_entries_.clear();
        initial_l1_entries_.reserve(items.size());
        const uint32_t pin_core_cutoff = (uint32_t) ((items.size() * 4u) / 10u);  // Protect top 40% universal STRP core
        for (const auto& it : items) {
            const uint32_t cls = layer_size_class_[(size_t) it.layer];
            const uint32_t sid = (uint32_t) l1_slots_.size();
            L1SlotMeta sm{};
            sm.dev_ptr = it.dev_dst;
            sm.stride_bytes = it.stride_bytes;
            sm.layer = it.layer;
            sm.expert = it.expert;
            sm.last_round = 0u;
            sm.session_hits = 0u;
            sm.size_class = cls;
            sm.pinned_core = (it.strp_rank < pin_core_cutoff);
            l1_slots_.push_back(sm);
            initial_l1_entries_.push_back(InitialL1Entry{sid, it.layer, it.expert, it.stride_bytes, sm.pinned_core});
            l1_class_slots_[cls].push_back(sid);
            l1_slot_of_exp_[(size_t) it.layer * meta_.n_expert + (size_t) it.expert] = (int32_t) sid;
        }
        return true;
    }

    /// Phase XT-6 Track 2: Cache direct DevTensor* pointers per layer to eliminate ~1,000 string/hash lookups/round.
    void build_layer_dense_cache() {
        layer_dense_.assign(hp_.n_layers, LayerDensePtrs{});
        for (uint32_t L = 0; L < hp_.n_layers; ++L) {
            const std::string pfx = "blk." + std::to_string(L) + ".";
            LayerDensePtrs& lp = layer_dense_[L];
            lp.hc_attn_fn = find_dense(pfx + "hc_attn_fn.weight");
            lp.hc_attn_base = find_dense(pfx + "hc_attn_base.weight");
            lp.hc_attn_scale = find_dense(pfx + "hc_attn_scale.weight");
            lp.attn_norm = find_dense(pfx + "attn_norm.weight");
            lp.attn_q_a = find_dense(pfx + "attn_q_a.weight");
            lp.attn_q_a_norm = find_dense(pfx + "attn_q_a_norm.weight");
            lp.attn_q_b = find_dense(pfx + "attn_q_b.weight");
            lp.attn_kv = find_dense(pfx + "attn_kv.weight");
            lp.attn_kv_a_norm = find_dense(pfx + "attn_kv_a_norm.weight");
            lp.attn_qkv_fused = (L < fused_qkv_dev_.size()) ? fused_qkv_dev_[L] : DevTensor{};
            lp.attn_compressor_kv = find_dense(pfx + "attn_compressor_kv.weight");
            lp.attn_compressor_gate = find_dense(pfx + "attn_compressor_gate.weight");
            lp.attn_compressor_norm = find_dense(pfx + "attn_compressor_norm.weight");
            lp.indexer_k_norm = find_dense(pfx + "indexer.k_norm.weight");
            lp.indexer_attn_k = find_dense(pfx + "indexer.attn_k.weight");
            lp.indexer_proj = find_dense(pfx + "indexer.proj.weight");
            lp.indexer_attn_q_b = find_dense(pfx + "indexer.attn_q_b.weight");
            lp.attn_sinks = find_dense(pfx + "attn_sinks.weight");
            lp.attn_output_a = find_dense(pfx + "attn_output_a.weight");
            lp.attn_output_b = find_dense(pfx + "attn_output_b.weight");
            lp.hc_ffn_fn = find_dense(pfx + "hc_ffn_fn.weight");
            lp.hc_ffn_base = find_dense(pfx + "hc_ffn_base.weight");
            lp.hc_ffn_scale = find_dense(pfx + "hc_ffn_scale.weight");
            lp.ffn_norm = find_dense(pfx + "ffn_norm.weight");
            lp.ffn_gate_shexp = find_dense(pfx + "ffn_gate_shexp.weight");
            lp.ffn_up_shexp = find_dense(pfx + "ffn_up_shexp.weight");
            lp.ffn_down_shexp = find_dense(pfx + "ffn_down_shexp.weight");
            lp.ffn_gate_inp = find_dense(pfx + "ffn_gate_inp.weight");
            lp.exp_probs_b = find_dense(pfx + "exp_probs_b.bias");
            lp.exp_probs_b_vl = find_dense(pfx + "exp_probs_b_vl.bias");
        }
        t_output_norm_ = find_dense("output_norm.weight");
        t_output_weight_ = find_dense("output.weight");
    }

    bool dense_mm_ptr(const DevTensor* dt, const float* X, float* Y, uint32_t T, uint32_t N, uint32_t K,
                      uint32_t x_stride, uint32_t y_stride, bool acc, bool allow_xmx, std::string& err,
                      const char* label = "dense") {
        if (!dt) { err = std::string("Ds4Engine: missing cached dense tensor ") + label; return false; }
        const size_t rb = own::cpu::traits::row_size(dt->ggml_type, (int64_t) K);
        const bool is_lm_head = (label != nullptr && std::strcmp(label, "output.weight") == 0);
        const bool use_fp32_sg = (cfg_.ds4_verify_fp32_sg16 && !is_lm_head) || (is_lm_head && cfg_.ds4_lmhead_fp32);
        const bool use_dp4a = cfg_.enable_ds4_verify_dp4a && !use_fp32_sg;
        launch_ds4_matmul(*q_, dt->ptr, rb, dt->ggml_type, X, Y, T, N, K, x_stride, y_stride, acc,
                          &xmx_scratch_, allow_xmx && cfg_.enable_xmx_prefill, cfg_.enable_ds4_xmx,
                          cfg_.enable_ds4_dense_opt, use_dp4a, use_fp32_sg, cfg_.ds4_verify_fp32_r2);
        return true;
    }

    /// Phase XT-6 Track 1 (v2) + XT-7A: L3-spill-preventing victim selector with hysteresis margin & cooldown.
    ///   Pass 1: Unreferenced (0-hit) slot that has live L2 RAM backing (0 L3 NVMe spill!).
    ///   Pass 2: Unreferenced (0-hit) non-core initial L1 slot (bottom 60% STRP; never referenced in this session).
    ///   Pass 3: LFU-LRU recycle strictly among L2-backed promoted slots (0 L3 NVMe spill; active original L1 is NEVER
    ///           evicted to L3 NVMe!).
    /// Enforces:
    ///   - `slot.last_round < l1_round_seq_` and `slot.layer != target_layer` (0 GPU data hazards)
    ///   - Cooldown protection: skips slots promoted within `cfg_.l1_promote_cooldown_rounds` rounds
    ///   - Margin hysteresis: requires `cand_hits >= victim_hits + cfg_.l1_promote_margin` (0 = legacy strict `>`)
    int32_t pick_l1_victim_slot(uint32_t target_layer, uint32_t candidate_hits) noexcept {
        using namespace archi_own::ds4_l1_policy;
        if (target_layer >= layer_size_class_.size()) return -1;
        const uint32_t cls = layer_size_class_[target_layer];
        if (cls >= l1_class_slots_.size() || l1_class_slots_[cls].empty()) return -1;
        const auto& pool = l1_class_slots_[cls];
        const size_t n = pool.size();
        size_t hand = l1_class_hand_[cls] % n;
        const uint32_t margin = cfg_.l1_promote_margin;
        const uint32_t cooldown = cfg_.l1_promote_cooldown_rounds;

        // Pass 1: 0-hit slot with live L2 backing (zero L3 penalty).
        if (clears_promote_margin(candidate_hits, 0u, margin, /*pass3_active_victim=*/false)) {
            for (size_t step = 0; step < n; ++step) {
                const size_t idx = (hand + step) % n;
                const uint32_t sid = pool[idx];
                const L1SlotMeta& sl = l1_slots_[sid];
                if (sl.session_hits == 0u && sl.last_round < l1_round_seq_ && sl.layer != (int32_t) target_layer &&
                    !is_slot_in_cooldown(l1_round_seq_, sl.last_promoted_round, cooldown) &&
                    arena_.has_live_l2_backing(sl.layer, sl.expert)) {
                    l1_class_hand_[cls] = (idx + 1u) % n;
                    return (int32_t) sid;
                }
            }
            // Pass 2: 0-hit non-pinned initial L1 slot (cold cross-domain STRP slot).
            for (size_t step = 0; step < n; ++step) {
                const size_t idx = (hand + step) % n;
                const uint32_t sid = pool[idx];
                const L1SlotMeta& sl = l1_slots_[sid];
                if (!sl.pinned_core && sl.session_hits == 0u && sl.last_round < l1_round_seq_ &&
                    !is_slot_in_cooldown(l1_round_seq_, sl.last_promoted_round, cooldown) &&
                    sl.layer != (int32_t) target_layer) {
                    l1_class_hand_[cls] = (idx + 1u) % n;
                    return (int32_t) sid;
                }
            }
        }
        // Pass 3: LFU-LRU strictly among L2-backed slots (zero L3 NVMe spill; active initial L1 is permanently safe!).
        int32_t best_sid = -1;
        uint32_t best_hits = UINT32_MAX;
        uint64_t best_round = UINT64_MAX;
        size_t best_idx = hand;
        for (size_t step = 0; step < n; ++step) {
            const size_t idx = (hand + step) % n;
            const uint32_t sid = pool[idx];
            const L1SlotMeta& sl = l1_slots_[sid];
            if (sl.last_round >= l1_round_seq_ || sl.layer == (int32_t) target_layer) continue;
            if (is_slot_in_cooldown(l1_round_seq_, sl.last_promoted_round, cooldown)) continue;
            if (!arena_.has_live_l2_backing(sl.layer, sl.expert)) continue;
            if (!clears_promote_margin(candidate_hits, sl.session_hits, margin, /*pass3_active_victim=*/true)) {
                continue;
            }
            if (best_sid < 0 || sl.session_hits < best_hits ||
                (sl.session_hits == best_hits && sl.last_round < best_round)) {
                best_sid = (int32_t) sid;
                best_hits = sl.session_hits;
                best_round = sl.last_round;
                best_idx = idx;
            }
        }
        if (best_sid >= 0) l1_class_hand_[cls] = (best_idx + 1u) % n;
        return best_sid;
    }

    void free_device_resources() {
        auto freep = [&](auto*& p) {
            if (p) { sycl::free(p, *q_); p = nullptr; }
        };
        for (uint8_t* p : dense_slabs_) sycl::free(p, *q_);
        dense_slabs_.clear();
        for (uint8_t* p : l1_vram_slabs_) sycl::free(p, *q_);
        l1_vram_slabs_.clear();
        for (auto& kv : kv_caches_) kv.free(*q_);
        kv_caches_.clear();
        for (auto& r : swa_rings_) r.free(*q_);
        swa_rings_.clear();
        xmx_scratch_.free(*q_);
        cvec_.release(*q_);

        freep(dev_inv_freq_r0_);
        freep(dev_inv_freq_comp_);
        freep(dev_H_);
        freep(dev_pre_prev_);
        freep(dev_mix_pre_);
        freep(dev_mix_post_);
        freep(dev_mix_comb_);
        freep(dev_x_in_);
        freep(dev_h_norm_);
        freep(dev_sub_out_);
        freep(dev_qkv_tmp_);
        freep(dev_qa_norm_);
        freep(dev_swa_chunk_);
        freep(dev_ckv_);
        freep(dev_cgate_);
        freep(dev_comp_latent_);
        freep(dev_idx_k_tmp_);
        freep(dev_q_micro_);
        freep(dev_o_micro_);
        freep(dev_oa_micro_);
        freep(dev_grp_in_);
        freep(dev_grp_out_);
        freep(dev_eng_raw_);
        freep(dev_eng_f32_);
        freep(dev_eng_kv_);
        freep(dev_is_dead_);
        freep(dev_iq_);
        freep(dev_iw_);
        freep(dev_idx_scores_);
        freep(dev_idx_blk_scores_);
        freep(dev_idx_cand_scores_);
        freep(dev_idx_cand_ids_);
        freep(dev_cand_blocks_l20_);
        freep(dev_cand_cnt_l20_);
        freep(dev_active_idx_);
        freep(dev_active_cnt_);
        freep(dev_router_logits_);
        freep(dev_router_ids_);
        freep(dev_router_wts_);
        freep(dev_pinned_router_);
        freep(dev_exp_x_);
        freep(dev_exp_gate_);
        freep(dev_exp_up_);
        freep(dev_exp_out_);
        freep(dev_exp_tok_ids_);
        freep(dev_exp_tok_wts_);
        freep(dev_logits_out_);
        for (uint32_t sb = 0; sb < kDevStageBanks; ++sb) {
            if (dev_exp_stage_buf_[sb]) { sycl::free(dev_exp_stage_buf_[sb], *q_); dev_exp_stage_buf_[sb] = nullptr; }
            stage_compute_done_ev_[sb] = sycl::event{};
            stage_copy_ev_[sb] = sycl::event{};
        }
        dev_exp_stage_ = nullptr;
        freep(dev_batched_act_);
        freep(dev_batched_out_);
        freep(dev_slot_out_);
        freep(dev_slot_wts_);
        freep(dev_task_ring_);
        freep(dev_win_ckv_);
        freep(dev_win_cgate_);
        freep(dev_dspark_feats_);
        freep(h_pin_logits_);
        freep(h_pin_task_ring_);
        freep(h_pin_rids_);
        freep(h_pin_rwts_);
        freep(h_pin_decode_x_);
        freep(h_pin_cpu_acc_);
        freep(h_pin_pre_tids_);
        freep(h_pin_pre_twts_);
        freep(h_pin_pre_x_);
        freep(h_pin_H_);
        freep(h_pin_pre_);
        freep(h_pin_is_dead_);
        freep(h_pin_eng_raw_);
        freep(dev_d2h_slab_);
        freep(h_pin_d2h_slab_);
        freep(d_step_ctrl_);
        freep(h_pin_step_ctrl_);
        freep(h_pin_sync_slots_);
        freep(h_pin_stage_marker_);
        dev_d2h_rids_ = nullptr;
        dev_d2h_rwts_ = nullptr;
        dev_d2h_hnorm_ = nullptr;
        h_pin_d2h_rids_ = nullptr;
        h_pin_d2h_rwts_ = nullptr;
        h_pin_d2h_hnorm_ = nullptr;
        for (uint8_t* p : l3_host_slabs_) {
            if (p) sycl::free(p, *q_);
        }
        l3_host_slabs_.clear();
        for (uint8_t* p : l2_pin_slabs_) {
            if (p) sycl::free(p, *q_);
        }
        l2_pin_slabs_.clear();
        for (auto& ev : task_ring_ev_) ev = sycl::event{};
        for (auto& ev : cpu_acc_ev_) ev = sycl::event{};
        for (auto& ev : eng_dma_ev_) ev = sycl::event{};
        for (auto& ev : l3_bank_dma_ev_) ev = sycl::event{};
        for (auto& ev : l2_pin_dma_ev_) ev = sycl::event{};
        embed_dma_ev_ = sycl::event{};
        pre_meta_ev_ = sycl::event{};
        pre_cpu_ev_ = sycl::event{};
        dspark_feat_cap_ = 0;
        dspark_feat_slots_ = 0;
        dense_vram_bytes_ = 0;
        l1_vram_bytes_ = 0;
        scratch_vram_bytes_ = 0;
    }

    /// Exact rollback after speculative verify window `W`: commits only the first `n_keep` (1 <= n_keep <= W)
    /// tokens, restoring cur_seq_pos_, history, CSA2 KV entry counts, and ratio==2 odd-token staging buffers!
    void commit_verified_prefix(int32_t pos0, uint32_t n_keep) {
        const int32_t new_pos = pos0 + (int32_t) n_keep;
        cur_seq_pos_ = new_pos;
        if (token_history_.size() > (size_t) new_pos) token_history_.resize((size_t) new_pos);
        if (dead_history_.size() > (size_t) new_pos) dead_history_.resize((size_t) new_pos);

        for (size_t slot = 0; slot < kv_caches_.size(); ++slot) {
            Csa2SourceKvCache& kv = kv_caches_[slot];
            const uint32_t r = (uint32_t) kv.ratio;
            kv.n_entries = (uint32_t) new_pos / r;
            if (r == 2u) {
                const bool want_staged = ((new_pos & 1) != 0);
                kv.has_staged = want_staged;
                if (want_staged && n_keep >= 1u && n_keep <= kMaxWinRollback) {
                    const uint32_t last_idx = n_keep - 1u;
                    const size_t off = (slot * kMaxWinRollback + (size_t) last_idx) * hp_.d_kv;
                    q_->memcpy(kv.stage_ckv, dev_win_ckv_ + off, hp_.d_kv * sizeof(float));
                    q_->memcpy(kv.stage_cgate, dev_win_cgate_ + off, hp_.d_kv * sizeof(float));
                }
            }
        }
    }

    /// Phase XT-7B: Exact tree-path rollback & ascending in-place compaction across all 6 synchronized engine states:
    ///   1. `token_history_` / `dead_history_` / `cur_seq_pos_`
    ///   2. All 40 `swa_rings_[L]` (single-launch ascending compaction, 0 B extra VRAM)
    ///   3. `dev_dspark_feats_` (L37..39 stream-mean features ascending compaction for DSpark context inject)
    ///   4. All 4 `kv_caches_[slot]` (`ratio == 1` L20 & `ratio == 2` L02/L08/L14 + odd-token staging)
    void commit_verified_prefix_tree(int32_t pos0, const uint32_t* path, uint32_t n_keep,
                                     const archi_own::ds4_tree::Ds4TreeMeta& tree) {
        commit_speculative_verify_l1_hits(path, n_keep);
        bool identity = (tree.is_tree == 0u);
        if (identity) {
            for (uint32_t d = 0u; d < n_keep; ++d) {
                if (path[d] != d) { identity = false; break; }
            }
        }
        if (identity) {
            commit_verified_prefix(pos0, n_keep);
            return;
        }

        const int32_t new_pos = pos0 + (int32_t) n_keep;
        cur_seq_pos_ = new_pos;
        // 1. Compact token_history_ & dead_history_ in ascending order (path[d] >= d guaranteed).
        for (uint32_t d = 0u; d < n_keep; ++d) {
            const uint32_t w = path[d];
            if (w != d) {
                if ((size_t) (pos0 + (int32_t) w) < token_history_.size()) {
                    token_history_[(size_t) (pos0 + (int32_t) d)] = token_history_[(size_t) (pos0 + (int32_t) w)];
                }
                if ((size_t) (pos0 + (int32_t) w) < dead_history_.size()) {
                    dead_history_[(size_t) (pos0 + (int32_t) d)] = dead_history_[(size_t) (pos0 + (int32_t) w)];
                }
            }
        }
        if (token_history_.size() > (size_t) new_pos) token_history_.resize((size_t) new_pos);
        if (dead_history_.size() > (size_t) new_pos) dead_history_.resize((size_t) new_pos);

        // 2. Single-launch ascending in-place compaction of all 40 SWA rings (0 B extra VRAM).
        launch_swa_ring_compact_tree(*q_, swa_rings_.data(), hp_.n_layers, path, n_keep, pos0);

        // 3. Ascending in-place compaction of DSpark target-layer features `dev_dspark_feats_`.
        if (dspark_.is_open() && dev_dspark_feats_ != nullptr && dspark_feat_slots_ > 0u) {
            const size_t row_elems = (size_t) dspark_feat_slots_ * hp_.d_model;
            for (uint32_t d = 1u; d < n_keep; ++d) {
                const uint32_t w = path[d];
                if (w != d) {
                    q_->memcpy(dev_dspark_feats_ + (size_t) d * row_elems,
                               dev_dspark_feats_ + (size_t) w * row_elems,
                               row_elems * sizeof(float));
                }
            }
        }

        // 4. Compact committed CSA2 Global KV + Indexer K entries & restore ratio==2 odd-token staging from path tail.
        auto copy_kv_entry = [&](Csa2SourceKvCache& kv, uint32_t src_ent, uint32_t dst_ent) {
            q_->memcpy(kv.fp4_kv_data + (size_t) dst_ent * 256u, kv.fp4_kv_data + (size_t) src_ent * 256u, 256u);
            q_->memcpy(kv.fp4_kv_scale + (size_t) dst_ent * 32u, kv.fp4_kv_scale + (size_t) src_ent * 32u, 32u);
            q_->memcpy(kv.idx_k_data + (size_t) dst_ent * 64u, kv.idx_k_data + (size_t) src_ent * 64u, 64u);
            q_->memcpy(kv.idx_k_scale + (size_t) dst_ent * 4u, kv.idx_k_scale + (size_t) src_ent * 4u, 4u);
        };
        for (size_t slot = 0u; slot < kv_caches_.size(); ++slot) {
            Csa2SourceKvCache& kv = kv_caches_[slot];
            const uint32_t r = (uint32_t) kv.ratio;
            const auto& plan = last_tree_kv_plans_[slot];
            const uint32_t base_ent = plan.vis.base_ent;
            if (r == 1u) {
                for (uint32_t d = 0u; d < n_keep; ++d) {
                    const uint32_t src_k = path[d];
                    if (src_k != d) {
                        copy_kv_entry(kv, base_ent + src_k, base_ent + d);
                    }
                }
            } else {
                uint32_t out_i = 0u;
                for (uint32_t d = 0u; d < n_keep; ++d) {
                    if (((pos0 + (int32_t) d) & 1) != 0) {
                        const int8_t target_u = (int8_t) path[d];
                        uint32_t found_k = out_i;
                        for (uint32_t k = 0u; k < plan.vis.n_tmp; ++k) {
                            if (plan.src1[k] == target_u) { found_k = k; break; }
                        }
                        if (found_k != out_i) {
                            copy_kv_entry(kv, base_ent + found_k, base_ent + out_i);
                        }
                        ++out_i;
                    }
                }
            }
            kv.n_entries = (uint32_t) new_pos / r;
            if (r == 2u) {
                const bool want_staged = ((new_pos & 1) != 0);
                kv.has_staged = want_staged;
                if (want_staged && n_keep >= 1u) {
                    const uint32_t last_node = path[n_keep - 1u];
                    if (last_node < kMaxWinRollback) {
                        const size_t off = (slot * kMaxWinRollback + (size_t) last_node) * hp_.d_kv;
                        q_->memcpy(kv.stage_ckv, dev_win_ckv_ + off, hp_.d_kv * sizeof(float));
                        q_->memcpy(kv.stage_cgate, dev_win_cgate_ + off, hp_.d_kv * sizeof(float));
                    }
                }
            }
        }
    }

    /// Chunked prompt Prefill for Decode/Prefill benchmarking with optional official CED L21..39 tail-128 pruning
    /// (aligned chunk boundary at `T - swa_window` -> zero overlapping device memcpy!) and optional DSpark context inject.
    bool prefill_prompt_for_decode(const std::vector<int32_t>& prompt_tokens, std::vector<float>& last_logits,
                                   bool inject_dspark, std::string& err) {
        const size_t T = prompt_tokens.size();
        const uint32_t chunk_max = (std::max)(1u, cfg_.prefill_chunk);
        const bool do_prune = cfg_.enable_ced_prune && (T > (size_t) hp_.swa_window);
        const size_t keep_start = do_prune ? (T - (size_t) hp_.swa_window) : 0u;
        const size_t dspark_min_pos = (T > (size_t) hp_.swa_window) ? (T - (size_t) hp_.swa_window) : 0u;

        size_t pos0 = 0u;
        while (pos0 < T) {
            const bool in_pruned_prefix = do_prune && (pos0 < keep_start);
            const size_t seg_end = in_pruned_prefix ? keep_start : T;
            const uint32_t tc = (uint32_t) (std::min<size_t>)(chunk_max, seg_end - pos0);
            const bool is_last_chunk = (pos0 + tc == T);
            std::vector<int32_t> eval_local;
            if (is_last_chunk) eval_local.push_back((int32_t) (tc - 1u));
            const int32_t swa_min_dec = do_prune ? (int32_t) keep_start : 0;

            if (!forward_chunk(prompt_tokens.data() + pos0, nullptr, tc, (int32_t) pos0,
                               /*skip_ced_decoder=*/in_pruned_prefix, swa_min_dec,
                               eval_local, last_logits, nullptr, err)) {
                return false;
            }
            if (inject_dspark && dspark_.is_open() && !in_pruned_prefix && last_dspark_feat_count_ > 0u &&
                (pos0 + tc > dspark_min_pos)) {
                if (!dspark_.inject_context(dev_dspark_feats_, last_dspark_feat_pos0_, last_dspark_feat_count_, err)) {
                    return false;
                }
            }
            pos0 += tc;
        }
        return true;
    }

    /// Helper: dense matmul `Y[T, N] = X[T, K] @ W^T` from VRAM-resident `DevTensor`.
    bool dense_mm(const std::string& name, const float* X, float* Y, uint32_t T, uint32_t N, uint32_t K,
                  uint32_t x_stride, uint32_t y_stride, bool acc, bool allow_xmx, std::string& err) {
        const DevTensor* dt = find_dense(name);
        if (!dt) { err = "Ds4Engine: missing dense tensor " + name; return false; }
        const size_t rb = own::cpu::traits::row_size(dt->ggml_type, (int64_t) K);
        const bool is_lm_head = (name == "output.weight");
        const bool use_fp32_sg = (cfg_.ds4_verify_fp32_sg16 && !is_lm_head) || (is_lm_head && cfg_.ds4_lmhead_fp32);
        const bool use_dp4a = cfg_.enable_ds4_verify_dp4a && !use_fp32_sg;
        launch_ds4_matmul(*q_, dt->ptr, rb, dt->ggml_type, X, Y, T, N, K, x_stride, y_stride, acc,
                          &xmx_scratch_, allow_xmx && cfg_.enable_xmx_prefill, cfg_.enable_ds4_xmx,
                          cfg_.enable_ds4_dense_opt, use_dp4a, use_fp32_sg, cfg_.ds4_verify_fp32_r2);
        return true;
    }

    int kv_slot_for(int32_t layer) const noexcept {
        int slot = -1;
        for (size_t i = 0; i < hp_.kv_source_layers.size(); ++i) {
            if (hp_.kv_source_layers[i] <= layer) slot = (int) i;
        }
        return slot;
    }

    /// Unified causal chunk forward pass for Prefill (tc <= 1024), Decode (tc == 1), and DSpark verify window (tc <= 6).
    /// When `custom_embd_chunk != nullptr`, tokens with `dead_history_[pos0 + t] != 0` inject precomputed vision
    /// embeddings `[tc, D]` directly into the 4-stream residual state (text-only path `custom_embd_chunk == nullptr`
    /// remains 100% bit-identical to Phase DS-3.6).
    bool forward_chunk(const int32_t* tokens, const uint8_t* is_dead_in, uint32_t tc, int32_t pos0,
                       bool skip_ced_decoder, int32_t swa_min_pos_dec, const std::vector<int32_t>& eval_local_pos,
                       std::vector<float>& eval_logits_out, ChunkHooks* hooks, std::string& err,
                       const float* custom_embd_chunk = nullptr,
                       const archi_own::ds4_tree::Ds4TreeMeta* tree_meta = nullptr) {
        const uint32_t D = hp_.d_model;
        const uint32_t HC = hp_.hc_count;
        const uint32_t D_hc = HC * D;
        constexpr uint32_t kMicroT = 64u;
        const bool tree_active = (tree_meta != nullptr && tree_meta->is_tree != 0u &&
                                  tc > 1u && tc <= kMaxWinRollback && tc <= archi_own::ds4_tree::kMaxTreeNodes);
        archi_own::ds4_tree::Ds4ExplicitPos win_explicit_pos{};
        if (tree_active) {
            win_explicit_pos.active = 1u;
            for (uint32_t w = 0u; w < tc; ++w) {
                win_explicit_pos.pos[w] = pos0 + (int32_t) tree_meta->pos_off[w];
            }
        }
        for (auto& pl : last_tree_kv_plans_) pl = archi_own::ds4_tree::Ds4TreeKvPlan{};

        if (tc <= 6u) {
            ++l1_round_seq_;
            round_l1_promotions_ = 0u;
        }
        last_dspark_feat_pos0_ = pos0;
        last_dspark_feat_count_ = 0u;

        // Append tokens to history (needed by Engram N-gram lookback across chunks/decode steps!).
        if ((int32_t) token_history_.size() != pos0) {
            err = "Ds4Engine: non-contiguous pos0 (" + std::to_string(pos0) + " vs " + std::to_string(token_history_.size()) + ")";
            return false;
        }
        // Compute tree ancestor-chain Engram rows BEFORE appending window tokens (guaranteed zero sibling leakage!).
        std::vector<uint32_t> precomputed_tree_engram;
        if (has_engram_ && tree_active) {
            precomputed_tree_engram.resize((size_t) tc * kDs4EngramHeads);
            const int32_t* h_tok = token_history_.empty() ? nullptr : token_history_.data();
            const uint8_t* h_dead = dead_history_.empty() ? nullptr : dead_history_.data();
            for (uint32_t w = 0u; w < tc; ++w) {
                int32_t prev3[3];
                uint8_t dead3[3];
                archi_own::ds4_tree::trace_ancestor_prev3(w, *tree_meta, tokens, is_dead_in,
                                                          h_tok, h_dead, pos0, prev3, dead3);
                const bool cur_dead = (is_dead_in != nullptr) && (is_dead_in[w] != 0u);
                engram_reader_.compute_row_ids_one(tokens[w], prev3,
                                                   precomputed_tree_engram.data() + (size_t) w * kDs4EngramHeads,
                                                   cur_dead, dead3);
            }
        }
        token_history_.insert(token_history_.end(), tokens, tokens + tc);
        if (is_dead_in != nullptr) dead_history_.insert(dead_history_.end(), is_dead_in, is_dead_in + tc);
        else dead_history_.insert(dead_history_.end(), tc, 0u);

        // Phase DS-3.6: Asynchronous window-head Engram prefetch (L01 overlaps L00; L14 overlaps L02..L13!)
        // RAII guard ensures any in-flight Engram ticket is safely collected and X: gate cleared on early return.
        struct EngramAsyncGuard {
            Ds4EngramReader& reader;
            DualNvmeExpertReader& l3;
            uint64_t ticket_l01 = 0u;
            uint64_t ticket_l14 = 0u;
            uint64_t ticket_pre = 0u;
            bool gate_active = false;
            ~EngramAsyncGuard() {
                if (ticket_l01 != 0u) { (void) reader.collect_rows(ticket_l01); ticket_l01 = 0u; }
                if (ticket_l14 != 0u) { (void) reader.collect_rows(ticket_l14); ticket_l14 = 0u; }
                if (ticket_pre != 0u) { (void) reader.collect_rows(ticket_pre); ticket_pre = 0u; }
                if (gate_active) { l3.set_engram_gate_active(false); gate_active = false; }
            }
        } eng_guard{engram_reader_, arena_.l3_reader()};

        std::vector<uint32_t> chunk_engram_rows;
        std::vector<uint32_t> eng_rows_l01;
        std::vector<uint32_t> eng_rows_l14;
        const uint32_t eng_row_stride = has_engram_ ? engram_reader_.gpu_slot_stride() : kDs4EngramDefaultRowBytes;
        const size_t eng_slot_stride = (size_t) kMicroT * hp_.ple_heads_per_layer * (size_t) eng_row_stride;
        bool win_eng_async_active = false;
        const auto t_eng0 = prof_active_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (has_engram_) {
            if (tree_active) {
                chunk_engram_rows = std::move(precomputed_tree_engram);
            } else {
                const size_t total_t = token_history_.size();
                const size_t win0 = (pos0 >= 4) ? (size_t) (pos0 - 4) : 0u;
                const size_t win_n = total_t - win0;
                std::vector<uint32_t> win_rows(win_n * kDs4EngramHeads);
                engram_reader_.compute_row_ids_batch(token_history_.data() + win0, win_n, nullptr, win_rows.data(),
                                                     dead_history_.data() + win0, nullptr);
                chunk_engram_rows.resize((size_t) tc * kDs4EngramHeads);
                const size_t skip = (size_t) pos0 - win0;
                std::memcpy(chunk_engram_rows.data(), win_rows.data() + skip * kDs4EngramHeads,
                            (size_t) tc * kDs4EngramHeads * sizeof(uint32_t));
            }
            if (tc <= 6u && eng_row_stride <= kDs4EngramMxfp8SlotStride) {
                const uint32_t n_h = hp_.ple_heads_per_layer;  // 24
                eng_rows_l01.resize((size_t) tc * n_h);
                eng_rows_l14.resize((size_t) tc * n_h);
                for (uint32_t i = 0; i < tc; ++i) {
                    std::memcpy(eng_rows_l01.data() + (size_t) i * n_h,
                                chunk_engram_rows.data() + (size_t) i * kDs4EngramHeads,
                                n_h * sizeof(uint32_t));
                    std::memcpy(eng_rows_l14.data() + (size_t) i * n_h,
                                chunk_engram_rows.data() + (size_t) i * kDs4EngramHeads + n_h,
                                n_h * sizeof(uint32_t));
                }
                // Issue L01 Engram rows asynchronously directly into Pinned USM slot 0 BEFORE L00 starts!
                eng_dma_ev_[0].wait();
                arena_.l3_reader().set_engram_gate_active(true);
                eng_guard.gate_active = true;
                eng_guard.ticket_l01 = engram_reader_.issue_rows_async(eng_rows_l01.data(), eng_rows_l01.size(),
                                                                       h_pin_eng_raw_, eng_row_stride);
                if (eng_guard.ticket_l01 == 0u) {
                    err = "Ds4Engine: window-head L01 async Engram issue failed";
                    return false;
                }
                win_eng_async_active = true;
            }
        }

        // Embed chunk tokens on host -> upload replicated 4-stream H [tc, 4, D] + pre_prev = [1, 0, 0, 0] via Pinned USM.
        {
            embed_dma_ev_.wait();
            std::vector<float> row_f32(D);
            std::memset(h_pin_pre_, 0, (size_t) tc * HC * sizeof(float));
            for (uint32_t t = 0; t < tc; ++t) {
                if (custom_embd_chunk != nullptr && dead_history_[(size_t) pos0 + t] != 0u) {
                    const float* vrow = custom_embd_chunk + (size_t) t * D;
                    for (uint32_t c = 0; c < HC; ++c) {
                        std::memcpy(h_pin_H_ + (size_t) t * D_hc + (size_t) c * D, vrow, D * sizeof(float));
                    }
                } else {
                    const int32_t tok = tokens[t];
                    if (tok < 0 || (uint32_t) tok >= hp_.vocab_size) { err = "token out of range"; return false; }
                    own::cpu::traits::to_float(token_embd_type_,
                                               token_embd_host_.data() + (size_t) tok * token_embd_row_bytes_,
                                               row_f32.data(), (int64_t) D);
                    for (uint32_t c = 0; c < HC; ++c) {
                        std::memcpy(h_pin_H_ + (size_t) t * D_hc + (size_t) c * D, row_f32.data(), D * sizeof(float));
                    }
                }
                h_pin_pre_[(size_t) t * HC + 0u] = 1.0f;
            }
            std::memcpy(h_pin_is_dead_, dead_history_.data() + pos0, tc);
            q_->memcpy(dev_H_, h_pin_H_, (size_t) tc * D_hc * sizeof(float));
            q_->memcpy(dev_pre_prev_, h_pin_pre_, (size_t) tc * HC * sizeof(float));
            embed_dma_ev_ = q_->memcpy(dev_is_dead_, h_pin_is_dead_, tc);
        }
        if (prof_active_) {
            prof_engram_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_eng0).count();
        }

        // Track whether L20 coarse candidate blocks are active for this chunk.
        bool cand_active_l20 = false;
        bool attn_norm_prefused = false;
        bool terminal_norm_prefused = false;
        uint32_t cur_tc = tc;
        int32_t cur_pos0 = pos0;

        // Phase XT-8A v2: Upload Device USM Ds4StepCtrl once per round for Doorbell and/or bounded Trunk Sub-Graph!
        const bool use_ds4_doorbell_chunk =
            (tc >= 1u && tc <= archi_own::ds4_tree::kDs4MaxDoorbellTc) && (hooks == nullptr) &&
            (cfg_.enable_ds4_doorbell || cfg_.enable_ds4_graph) && doorbell_ok_ &&
            (D <= archi_own::ds4_tree::kDs4MaxDoorbellD) &&
            (hp_.expert_used <= archi_own::ds4_tree::kDs4MaxDoorbellTopK) &&
            (d_step_ctrl_ != nullptr) && (h_pin_step_ctrl_ != nullptr) && (h_pin_sync_slots_ != nullptr);
        const bool use_ds4_graph_chunk =
            use_ds4_doorbell_chunk && cfg_.enable_ds4_graph && ds4_graph_ok_ && (HC == 4u) &&
            (tc == 5u || tc == 6u);
        uint32_t cur_step_seq = 0u;
        const bool need_h_x_round = cfg_.enable_pcie_split && (l2_cpu_assigned_count_ > 0u);
        if (use_ds4_doorbell_chunk) {
            step_ctrl_ev_.wait();
            if (decode_step_seq_ >= 0xFFFFFF00u) {
                q_->wait();
                std::memset(h_pin_sync_slots_, 0,
                            (size_t) hp_.n_layers * sizeof(archi_own::ds4_tree::Ds4DecodeSyncSlot));
                if (h_pin_stage_marker_) {
                    std::memset(h_pin_stage_marker_, 0, (size_t) hp_.n_layers * sizeof(uint32_t));
                }
                decode_step_seq_ = 0u;
            }
            cur_step_seq = ++decode_step_seq_;
            archi_own::ds4_tree::Ds4StepCtrl ctrl{};
            ctrl.pos0 = pos0;
            ctrl.step_seq = cur_step_seq;
            ctrl.swa_min_pos_dec = swa_min_pos_dec;
            ctrl.need_h_x = need_h_x_round ? 1u : 0u;
            ctrl.cvec_scale1 = req_cvec_scale1_;
            ctrl.cvec_scale2 = req_cvec_scale2_;
            ctrl.tree = tree_active ? *tree_meta : archi_own::ds4_tree::Ds4TreeMeta{};
            ctrl.epos = win_explicit_pos;
            *h_pin_step_ctrl_ = ctrl;
            step_ctrl_ev_ = q_->memcpy(d_step_ctrl_, h_pin_step_ctrl_, sizeof(archi_own::ds4_tree::Ds4StepCtrl));
        }

        const bool eval_is_identity = [&]() {
            if (eval_local_pos.empty() || eval_local_pos.size() > kMicroT) return false;
            for (size_t i = 0; i < eval_local_pos.size(); ++i) {
                if (eval_local_pos[i] != (int32_t) i) return false;
            }
            return true;
        }();
        auto is_dspark_target_layer = [&](uint32_t layer_id) -> bool {
            if (hooks && hooks->got_dspark && layer_id >= 37u && layer_id <= 39u) return true;
            if (dspark_.is_open() && dev_dspark_feats_ != nullptr) {
                for (uint32_t tl : dspark_.hparams().target_layers) {
                    if (tl == layer_id) return true;
                }
            }
            return false;
        };

        for (uint32_t L = 0; L < hp_.n_layers; ++L) {
            const auto t_lay0 = prof_active_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            bool stage_marker_armed = false;
            std::chrono::steady_clock::time_point t_moe_done{};
            bool t_moe_done_recorded = false;
            if (prof_active_ && cfg_.enable_profile_stages && use_ds4_doorbell_chunk && (cur_tc == tc) &&
                (cur_pos0 == pos0) && h_pin_stage_marker_ != nullptr && d_step_ctrl_ != nullptr) {
                launch_stage_marker(*q_, &h_pin_stage_marker_[L], &d_step_ctrl_->step_seq, cur_step_seq);
                stage_marker_armed = true;
            }
            SyclDs4Ops::progress().beats.fetch_add(1, std::memory_order_relaxed);
            const std::string pfx = "blk." + std::to_string(L) + ".";
            const int32_t ratio = hp_.compress_ratio((int32_t) L);
            const bool is_kv_src = hp_.is_kv_source((int32_t) L);
            const bool is_idx_src = hp_.is_idx_source((int32_t) L);
            const int32_t ple_slot = hp_.ple_slot_for((int32_t) L);
            const float* inv_freq = (ratio == 0) ? dev_inv_freq_r0_ : dev_inv_freq_comp_;
            const int kv_slot = kv_slot_for((int32_t) L);

            // Official CED L21..39 prefix pruning (matches llama.cpp deepseek41.cpp prune_layer_id = 20):
            // Once all Global KV source layers (L02, L08, L14, L20) and Engram layers (L01, L14) have completed,
            // prompt prefix chunks strictly earlier than (T - swa_window) skip Decoder layers L21..39 completely!
            if (skip_ced_decoder && L == (uint32_t) (hp_.cand_source_layer + 1)) {
                eval_logits_out.clear();
                cur_seq_pos_ = pos0 + (int32_t) tc;
                return true;
            }

            // ---- (A) Engram injection at L01 & L14 start (P0-6) with window-head X: temporal separation gate ----
            if (ple_slot >= 0 && has_engram_) {
                const uint32_t n_h = hp_.ple_heads_per_layer;  // 24
                const uint32_t ple_in = n_h * hp_.ple_dim;     // 6144
                const DevTensor* eng_gate = find_dense(pfx + "engram_gate.weight");
                if (!eng_gate) { err = "missing engram_gate.weight"; return false; }

                if (win_eng_async_active) {
                    // Phase DS-3.6: Collect already-in-flight async Engram read directly in Pinned USM (zero memcpy!)
                    const uint32_t eslot = (ple_slot == 0) ? 0u : 1u;
                    uint8_t* pin_dst = h_pin_eng_raw_ + (size_t) eslot * eng_slot_stride;
                    const auto t_ew0 = prof_active_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    if (ple_slot == 0) {
                        const bool ok_c = engram_reader_.collect_rows(eng_guard.ticket_l01);
                        eng_guard.ticket_l01 = 0u;
                        arena_.l3_reader().set_engram_gate_active(false);
                        eng_guard.gate_active = false;
                        if (!ok_c) {
                            err = "Ds4Engine: async L01 Engram collect failed";
                            return false;
                        }
                        // Immediately launch L14 Engram async prefetch into Pinned USM slot 1 (hidden under L02..L13!)
                        eng_dma_ev_[1].wait();
                        eng_guard.ticket_l14 = engram_reader_.issue_rows_async(
                            eng_rows_l14.data(), eng_rows_l14.size(), h_pin_eng_raw_ + eng_slot_stride, eng_row_stride);
                        if (eng_guard.ticket_l14 == 0u) {
                            err = "Ds4Engine: async L14 Engram issue failed";
                            return false;
                        }
                    } else {
                        const bool ok_c = engram_reader_.collect_rows(eng_guard.ticket_l14);
                        eng_guard.ticket_l14 = 0u;
                        if (!ok_c) {
                            err = "Ds4Engine: async L14 Engram collect failed";
                            return false;
                        }
                    }
                    if (prof_active_) {
                        prof_engram_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ew0).count();
                    }
                    eng_dma_ev_[eslot] = q_->memcpy(dev_eng_raw_, pin_dst, (size_t) cur_tc * n_h * eng_row_stride);
                    if (engram_reader_.is_mxfp8()) {
                        launch_engram_dequant_mxfp8(*q_, dev_eng_raw_, dev_eng_f32_, cur_tc * n_h, eng_row_stride);
                    } else {
                        launch_engram_dequant_q5k(*q_, dev_eng_raw_, dev_eng_f32_, cur_tc * n_h);
                    }
                    if (!dense_mm(pfx + "engram_kv.weight", dev_eng_f32_, dev_eng_kv_, cur_tc, (HC + 1u) * D, ple_in,
                                  ple_in, (HC + 1u) * D, false, /*allow_xmx=*/false, err)) {
                        return false;
                    }
                    launch_engram_gate_apply(*q_, dev_H_, dev_eng_kv_,
                                             reinterpret_cast<const float*>(eng_gate->ptr),
                                             dev_is_dead_, cur_tc, HC, D, hp_.rms_eps);
                } else {
                    // Prefill micro-chunk path: true async double-buffered Pinned USM pipeline (next fetch overlaps GPU!)
                    arena_.l3_reader().set_engram_gate_active(true);
                    eng_guard.gate_active = true;
                    std::vector<uint32_t> m_rows;
                    auto fill_m_rows = [&](uint32_t t0, uint32_t mc) {
                        m_rows.resize((size_t) mc * n_h);
                        for (uint32_t i = 0; i < mc; ++i) {
                            const uint32_t* src = chunk_engram_rows.data() +
                                                  (size_t) (t0 + i) * kDs4EngramHeads + (size_t) ple_slot * n_h;
                            std::memcpy(m_rows.data() + (size_t) i * n_h, src, n_h * sizeof(uint32_t));
                        }
                    };
                    uint32_t cur_eslot = eng_ring_cursor_ & 1u;
                    ++eng_ring_cursor_;
                    const uint32_t first_mc = (std::min)(kMicroT, cur_tc);
                    fill_m_rows(0u, first_mc);
                    eng_dma_ev_[cur_eslot].wait();
                    eng_guard.ticket_pre = engram_reader_.issue_rows_async(
                        m_rows.data(), m_rows.size(), h_pin_eng_raw_ + (size_t) cur_eslot * eng_slot_stride, eng_row_stride);
                    if (eng_guard.ticket_pre == 0u) {
                        err = "Ds4Engine: Prefill Engram async issue failed at L" + std::to_string(L);
                        return false;
                    }
                    for (uint32_t t0 = 0; t0 < cur_tc; t0 += kMicroT) {
                        const uint32_t mc = (std::min)(kMicroT, cur_tc - t0);
                        const bool ok_c = engram_reader_.collect_rows(eng_guard.ticket_pre);
                        eng_guard.ticket_pre = 0u;
                        if (!ok_c) {
                            err = "Ds4Engine: Engram fetch failed at L" + std::to_string(L);
                            return false;
                        }
                        uint8_t* pin_cur = h_pin_eng_raw_ + (size_t) cur_eslot * eng_slot_stride;
                        const uint32_t next_t0 = t0 + kMicroT;
                        uint32_t next_eslot = 0u;
                        if (next_t0 < cur_tc) {
                            const uint32_t next_mc = (std::min)(kMicroT, cur_tc - next_t0);
                            next_eslot = eng_ring_cursor_ & 1u;
                            ++eng_ring_cursor_;
                            fill_m_rows(next_t0, next_mc);
                            eng_dma_ev_[next_eslot].wait();
                            eng_guard.ticket_pre = engram_reader_.issue_rows_async(
                                m_rows.data(), m_rows.size(), h_pin_eng_raw_ + (size_t) next_eslot * eng_slot_stride, eng_row_stride);
                            if (eng_guard.ticket_pre == 0u) {
                                err = "Ds4Engine: Prefill Engram next async issue failed at L" + std::to_string(L);
                                return false;
                            }
                        }
                        eng_dma_ev_[cur_eslot] = q_->memcpy(dev_eng_raw_, pin_cur, (size_t) mc * n_h * eng_row_stride);
                        if (engram_reader_.is_mxfp8()) {
                            launch_engram_dequant_mxfp8(*q_, dev_eng_raw_, dev_eng_f32_, mc * n_h, eng_row_stride);
                        } else {
                            launch_engram_dequant_q5k(*q_, dev_eng_raw_, dev_eng_f32_, mc * n_h);
                        }
                        if (!dense_mm(pfx + "engram_kv.weight", dev_eng_f32_, dev_eng_kv_, mc, (HC + 1u) * D, ple_in,
                                      ple_in, (HC + 1u) * D, false, /*allow_xmx=*/false, err)) {
                            return false;
                        }
                        launch_engram_gate_apply(*q_, dev_H_ + (size_t) t0 * D_hc, dev_eng_kv_,
                                                 reinterpret_cast<const float*>(eng_gate->ptr),
                                                 dev_is_dead_ + t0, mc, HC, D, hp_.rms_eps);
                        cur_eslot = next_eslot;
                    }
                    arena_.l3_reader().set_engram_gate_active(false);
                    eng_guard.gate_active = false;
                }
            }

            // ---- (B) Attention sub-layer: lagged collapse + hc_attn_mix ----
            const LayerDensePtrs& lp = layer_dense_[L];
            const bool use_small_d2h = (cur_tc <= 6u);
            float* ffn_h_norm = use_small_d2h ? dev_d2h_hnorm_ : dev_h_norm_;
            const bool use_ds4_doorbell_layer =
                use_ds4_doorbell_chunk && (cur_tc == tc) && (cur_pos0 == pos0);
            const bool use_ds4_graph_layer =
                use_ds4_graph_chunk && ds4_graph_ok_ && (cur_tc == tc) && (cur_pos0 == pos0);
            const size_t n_route = (size_t) cur_tc * hp_.expert_used;
            const int32_t* h_rids_cur = nullptr;
            const float* h_rwts_cur = nullptr;
            const float* h_x_cur = nullptr;
            bool layer_trunk_done = false;
            bool pre_trunk_done = false;

            auto launch_shared_expert = [&]() -> bool {
                const DevTensor* sg = lp.ffn_gate_shexp;
                const DevTensor* su = lp.ffn_up_shexp;
                if (!sg || !su) { err = "missing shared expert gate/up"; return false; }
                bool fused_ok = false;
                if (cur_tc <= 8u && sg->ggml_type == su->ggml_type) {
                    const size_t rb_sh = own::cpu::traits::row_size(sg->ggml_type, (int64_t) D);
                    fused_ok = launch_fused_gate_up_swiglu(*q_, sg->ptr, su->ptr, rb_sh, sg->ggml_type,
                                                           ffn_h_norm, dev_exp_gate_, cur_tc, hp_.d_ff, D,
                                                           D, hp_.d_ff, hp_.swiglu_clamp, cfg_.enable_ds4_xmx,
                                                           cfg_.enable_ds4_dense_opt, &xmx_scratch_,
                                                           cfg_.enable_ds4_verify_dp4a, cfg_.ds4_verify_fp32_sg16);
                }
                if (!fused_ok) {
                    if (!dense_mm_ptr(sg, ffn_h_norm, dev_exp_gate_, cur_tc, hp_.d_ff, D,
                                      D, hp_.d_ff, false, /*allow_xmx=*/true, err, "ffn_gate_shexp") ||
                        !dense_mm_ptr(su, ffn_h_norm, dev_exp_up_, cur_tc, hp_.d_ff, D,
                                      D, hp_.d_ff, false, /*allow_xmx=*/true, err, "ffn_up_shexp")) return false;
                    launch_swiglu_asym(*q_, dev_exp_gate_, dev_exp_up_, dev_exp_gate_,
                                       (size_t) cur_tc * hp_.d_ff, hp_.swiglu_clamp);
                }
                if (!dense_mm_ptr(lp.ffn_down_shexp, dev_exp_gate_, dev_sub_out_, cur_tc, D, hp_.d_ff,
                                  hp_.d_ff, D, false, /*allow_xmx=*/true, err, "ffn_down_shexp")) return false;
                return true;
            };

            auto enqueue_pre_trunk_graph = [&](bool prefused_in) -> bool {
                if (dspark_.is_open() && dev_dspark_feats_ != nullptr) {
                    const auto& tlayers = dspark_.hparams().target_layers;
                    for (uint32_t s_idx = 0; s_idx < (uint32_t) tlayers.size(); ++s_idx) {
                        if (L == tlayers[s_idx]) {
                            launch_hc_stream_mean_slot(*q_, dev_H_, dev_dspark_feats_,
                                                       cur_tc, HC, D, dspark_feat_slots_, s_idx);
                            break;
                        }
                    }
                }
                const DevTensor* fn = lp.hc_attn_fn;
                const DevTensor* bs = lp.hc_attn_base;
                const DevTensor* sc = lp.hc_attn_scale;
                const DevTensor* an = lp.attn_norm;
                const DevTensor* qan = lp.attn_q_a_norm;
                const DevTensor* kvn = lp.attn_kv_a_norm;
                if (!fn || !bs || !sc || !an || !qan || !kvn) {
                    err = "missing attn mHC/norm tensors";
                    return false;
                }
                if (!prefused_in) {
                    launch_mhc_collapse_rms_norm(*q_, dev_H_, dev_pre_prev_,
                                                 reinterpret_cast<const float*>(an->ptr),
                                                 dev_h_norm_, dev_x_in_, cur_tc, D, hp_.rms_eps);
                }
                launch_mhc_compute_mix(*q_, dev_H_, reinterpret_cast<const float*>(fn->ptr),
                                       reinterpret_cast<const float*>(bs->ptr),
                                       reinterpret_cast<const float*>(sc->ptr),
                                       dev_mix_pre_, dev_mix_post_, dev_mix_comb_,
                                       cur_tc, D_hc, hp_.rms_eps, hp_.hc_eps, hp_.sinkhorn_iters);
                if (lp.attn_qkv_fused.ptr != nullptr && dev_qkv_tmp_ != nullptr) {
                    const uint32_t qkv_n = hp_.q_lora_rank + hp_.d_kv;
                    if (!dense_mm_ptr(&lp.attn_qkv_fused, dev_h_norm_, dev_qkv_tmp_, cur_tc, qkv_n, D,
                                      D, qkv_n, false, /*allow_xmx=*/false, err, "attn_qkv_fused")) return false;
                    launch_rms_norm_rows(*q_, dev_qkv_tmp_, reinterpret_cast<const float*>(qan->ptr),
                                         dev_qa_norm_, cur_tc, hp_.q_lora_rank, hp_.rms_eps, qkv_n);
                    launch_rms_norm_rows(*q_, dev_qkv_tmp_ + hp_.q_lora_rank,
                                         reinterpret_cast<const float*>(kvn->ptr),
                                         dev_swa_chunk_, cur_tc, hp_.d_kv, hp_.rms_eps, qkv_n);
                } else {
                    if (!dense_mm_ptr(lp.attn_q_a, dev_h_norm_, dev_qa_norm_, cur_tc, hp_.q_lora_rank, D,
                                      D, hp_.q_lora_rank, false, /*allow_xmx=*/false, err, "attn_q_a")) return false;
                    launch_rms_norm_rows(*q_, dev_qa_norm_, reinterpret_cast<const float*>(qan->ptr),
                                         dev_qa_norm_, cur_tc, hp_.q_lora_rank, hp_.rms_eps);
                    if (!dense_mm_ptr(lp.attn_kv, dev_h_norm_, dev_swa_chunk_, cur_tc, hp_.d_kv, D,
                                      D, hp_.d_kv, false, /*allow_xmx=*/false, err, "attn_kv")) return false;
                    launch_rms_norm_rows(*q_, dev_swa_chunk_, reinterpret_cast<const float*>(kvn->ptr),
                                         dev_swa_chunk_, cur_tc, hp_.d_kv, hp_.rms_eps);
                }
                launch_tail_rope(*q_, dev_swa_chunk_, inv_freq, cur_tc, 1u, hp_.d_kv, hp_.rope_dim,
                                 0, 1, /*inverse=*/false, {}, &d_step_ctrl_->pos0, &d_step_ctrl_->epos);
                return true;
            };

            auto enqueue_post_trunk_graph = [&](bool use_global_in, const Csa2SourceKvCache* gkv_in) -> bool {
                const DevTensor* w_sinks = lp.attn_sinks;
                const DevTensor* w_oa = lp.attn_output_a;
                const DevTensor* fn = lp.hc_ffn_fn;
                const DevTensor* bs = lp.hc_ffn_base;
                const DevTensor* sc = lp.hc_ffn_scale;
                const DevTensor* fnw = lp.ffn_norm;
                const DevTensor* b_txt = lp.exp_probs_b;
                const DevTensor* b_vl = lp.exp_probs_b_vl;
                if (!w_sinks || !w_oa || !fn || !bs || !sc || !fnw || !b_txt || !b_vl) {
                    err = "missing post-trunk tensors";
                    return false;
                }
                const uint32_t q_full = hp_.n_head * hp_.d_kv;
                const uint32_t oa_dim = hp_.output_group_count * hp_.output_lora_rank;
                const uint32_t group_in = q_full / hp_.output_group_count;
                const size_t rb_oa = own::cpu::traits::row_size(w_oa->ggml_type, (int64_t) group_in);

                if (!dense_mm_ptr(lp.attn_q_b, dev_qa_norm_, dev_q_micro_, cur_tc, q_full, hp_.q_lora_rank,
                                  hp_.q_lora_rank, q_full, false, /*allow_xmx=*/false, err, "attn_q_b")) return false;
                launch_tail_rope(*q_, dev_q_micro_, inv_freq, cur_tc, hp_.n_head, hp_.d_kv, hp_.rope_dim,
                                 0, 1, /*inverse=*/false, {}, &d_step_ctrl_->pos0, &d_step_ctrl_->epos);

                const int32_t* swa_min_ptr =
                    ((int32_t) L > hp_.cand_source_layer) ? &d_step_ctrl_->swa_min_pos_dec : nullptr;
                launch_csa2_gqa_attn_derope(*q_, dev_q_micro_, swa_rings_[L], dev_swa_chunk_, gkv_in,
                                            use_global_in ? dev_active_idx_ : nullptr,
                                            use_global_in ? dev_active_cnt_ : nullptr,
                                            reinterpret_cast<const float*>(w_sinks->ptr), inv_freq,
                                            dev_o_micro_, cur_tc, hp_.n_head, hp_.swa_window, hp_.idx_top_k,
                                            hp_.rope_dim, 0, use_global_in, /*block_uniform=*/false, 0, {},
                                            &d_step_ctrl_->pos0, swa_min_ptr, &d_step_ctrl_->tree);

                if (!launch_grouped_ds4_gemv(*q_, w_oa->ptr, rb_oa, w_oa->ggml_type,
                                             dev_o_micro_, dev_oa_micro_, cur_tc, hp_.output_group_count,
                                             hp_.output_lora_rank, group_in, q_full, oa_dim, cfg_.enable_ds4_xmx,
                                             cfg_.enable_ds4_dense_opt, &xmx_scratch_,
                                             cfg_.enable_ds4_verify_dp4a)) {
                    for (uint32_t g = 0; g < hp_.output_group_count; ++g) {
                        launch_pack_strided(*q_, dev_o_micro_, dev_grp_in_, cur_tc, group_in, q_full, g * group_in);
                        const uint8_t* wg = w_oa->ptr + (size_t) g * (size_t) hp_.output_lora_rank * rb_oa;
                        launch_ds4_matmul(*q_, wg, rb_oa, w_oa->ggml_type, dev_grp_in_, dev_grp_out_,
                                          cur_tc, hp_.output_lora_rank, group_in, group_in, hp_.output_lora_rank,
                                          false, &xmx_scratch_, false, cfg_.enable_ds4_xmx,
                                          cfg_.enable_ds4_dense_opt, cfg_.enable_ds4_verify_dp4a);
                        launch_unpack_strided(*q_, dev_grp_out_, dev_oa_micro_, cur_tc, hp_.output_lora_rank,
                                              oa_dim, g * hp_.output_lora_rank);
                    }
                }
                if (!dense_mm_ptr(lp.attn_output_b, dev_oa_micro_, dev_sub_out_, cur_tc, D, oa_dim,
                                  oa_dim, D, false, /*allow_xmx=*/false, err, "attn_output_b")) return false;
                launch_swa_ring_commit(*q_, dev_swa_chunk_, swa_rings_[L], cur_tc, 0, &d_step_ctrl_->pos0);

                launch_mhc_update_collapse_rms_norm(*q_, dev_H_, dev_sub_out_, dev_mix_post_, dev_mix_comb_,
                                                    dev_mix_pre_, dev_pre_prev_,
                                                    reinterpret_cast<const float*>(fnw->ptr),
                                                    ffn_h_norm, dev_x_in_, cur_tc, D, hp_.rms_eps);
                launch_mhc_compute_mix(*q_, dev_H_, reinterpret_cast<const float*>(fn->ptr),
                                       reinterpret_cast<const float*>(bs->ptr),
                                       reinterpret_cast<const float*>(sc->ptr),
                                       dev_mix_pre_, dev_mix_post_, dev_mix_comb_,
                                       cur_tc, D_hc, hp_.rms_eps, hp_.hc_eps, hp_.sinkhorn_iters);

                if (!dense_mm_ptr(lp.ffn_gate_inp, ffn_h_norm, dev_router_logits_, cur_tc, hp_.n_expert, D,
                                  D, hp_.n_expert, false, /*allow_xmx=*/false, err, "ffn_gate_inp")) return false;
                launch_router_sqrt_softplus_topk_doorbell(
                    *q_, dev_router_logits_,
                    reinterpret_cast<const float*>(b_txt->ptr),
                    reinterpret_cast<const float*>(b_vl->ptr),
                    dev_is_dead_, ffn_h_norm,
                    &h_pin_sync_slots_[L], &d_step_ctrl_->step_seq, &d_step_ctrl_->need_h_x,
                    cur_tc, hp_.n_expert, hp_.expert_used, D, hp_.expert_weights_scale);

                if (!launch_shared_expert()) return false;
                return true;
            };

            auto wait_layer_doorbell = [&]() -> bool {
                auto& slot = h_pin_sync_slots_[L];
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
                uint32_t spin = 0u;
                while (true) {
                    std::atomic_thread_fence(std::memory_order_acquire);
                    if (stage_marker_armed && !t_moe_done_recorded) {
                        const uint32_t mseq = *reinterpret_cast<const volatile uint32_t*>(&h_pin_stage_marker_[L]);
                        if (mseq >= cur_step_seq) {
                            t_moe_done = std::chrono::steady_clock::now();
                            t_moe_done_recorded = true;
                        }
                    }
                    const uint32_t rseq = *reinterpret_cast<const volatile uint32_t*>(&slot.route_seq);
                    if (rseq >= cur_step_seq) break;
                    if ((++spin & 4095u) == 0u && std::chrono::steady_clock::now() >= deadline) {
                        try { q_->wait(); } catch (...) {}
                        err = "Ds4Engine: GPU->CPU Doorbell timeout during Trunk Sub-Graph at L" + std::to_string(L);
                        return false;
                    }
                    Ds4CpuPool::cpu_pause();
                }
                std::atomic_thread_fence(std::memory_order_acquire);
                h_rids_cur = slot.rids;
                h_rwts_cur = slot.rwts;
                h_x_cur = need_h_x_round ? slot.h_norm : nullptr;
                return true;
            };

#if ARCHI_DS4_HAS_SYCL_GRAPH
            if (use_ds4_graph_layer && !is_kv_src && !is_idx_src) {
                const bool use_global_now =
                    (ratio > 0) && !cfg_.disable_global_kv && (kv_slot >= 0) &&
                    (kv_caches_[(size_t) kv_slot].n_entries > 0u);
                // Phase XT-8A v2: Bounded cache (max 2 slots/layer = tc 5 & 6, steady-state global KV only, <= 64 graphs total)
                // to keep Level Zero command-graph VRAM overhead <= ~90 MiB and VRAM free >= 1,350 MiB!
                const bool steady_global_ok = (ratio <= 0 || cfg_.disable_global_kv || kv_slot < 0) || use_global_now;
                if (steady_global_ok && (cur_tc >= 4u && cur_tc <= 8u)) {
                    const uint32_t slot_idx = (cur_tc >= 6u) ? 1u : 0u;
                    auto& entry = full_trunk_graphs_[L][slot_idx];
                    const bool pref_now = attn_norm_prefused;
                    const Csa2SourceKvCache* gkv_now = use_global_now ? &kv_caches_[(size_t) kv_slot] : nullptr;
                    const bool can_use_slot = !entry.graph.has_value() ||
                                              (entry.tc == cur_tc && entry.prefused == pref_now && entry.use_global == use_global_now);
                    if (can_use_slot) {
                        entry.tc = cur_tc;
                        if (run_or_record_trunk_graph(entry, pref_now, use_global_now, [&]() -> bool {
                                return enqueue_pre_trunk_graph(pref_now) &&
                                       enqueue_post_trunk_graph(use_global_now, gkv_now);
                            })) {
                            if (dspark_.is_open() && dev_dspark_feats_ != nullptr) {
                                for (uint32_t tl : dspark_.hparams().target_layers) {
                                    if (L == tl) {
                                        last_dspark_feat_pos0_ = cur_pos0;
                                        last_dspark_feat_count_ = cur_tc;
                                        break;
                                    }
                                }
                            }
                            attn_norm_prefused = false;
                            if (!wait_layer_doorbell()) return false;
                            layer_trunk_done = true;
                        } else {
                            ds4_graph_ok_ = false;
                        }
                    }
                }
            }
#endif

            if (!layer_trunk_done && !pre_trunk_done) {
            // Device-side DSpark target-layer 4-stream mean capture (zero host sync!)
            if (dspark_.is_open() && dev_dspark_feats_ != nullptr) {
                const auto& tlayers = dspark_.hparams().target_layers;
                for (uint32_t s_idx = 0; s_idx < (uint32_t) tlayers.size(); ++s_idx) {
                    if (L == tlayers[s_idx]) {
                        const uint32_t n_cap = (std::min)(cur_tc, dspark_feat_cap_);
                        const uint32_t t_off = cur_tc - n_cap;
                        launch_hc_stream_mean_slot(*q_, dev_H_ + (size_t) t_off * D_hc, dev_dspark_feats_,
                                                   n_cap, HC, D, dspark_feat_slots_, s_idx);
                        last_dspark_feat_pos0_ = cur_pos0 + (int32_t) t_off;
                        last_dspark_feat_count_ = n_cap;
                        break;
                    }
                }
            }
            // Record L37..39 stream-mean DSpark tap if hooks active.
            if (hooks && hooks->got_dspark && hooks->tap_pos_to_idx && L >= 37u && L <= 39u) {
                const uint32_t slot3 = L - 37u;
                std::vector<float> tmp_h(D_hc);
                const float inv_hc = 1.0f / (float) HC;
                for (uint32_t i = 0; i < cur_tc; ++i) {
                    auto it = hooks->tap_pos_to_idx->find(cur_pos0 + (int32_t) i);
                    if (it == hooks->tap_pos_to_idx->end()) continue;
                    q_->memcpy(tmp_h.data(), dev_H_ + (size_t) i * D_hc, D_hc * sizeof(float)).wait();
                    float* dst = hooks->got_dspark->data() + (it->second * 3u + slot3) * D;
                    for (uint32_t d = 0; d < D; ++d) {
                        float acc = 0.0f;
                        for (uint32_t c = 0; c < HC; ++c) acc += tmp_h[(size_t) c * D + d];
                        dst[d] = acc * inv_hc;
                    }
                }
            }

            {
                const DevTensor* fn = lp.hc_attn_fn;
                const DevTensor* bs = lp.hc_attn_base;
                const DevTensor* sc = lp.hc_attn_scale;
                const DevTensor* an = lp.attn_norm;
                if (!fn || !bs || !sc || !an) { err = "missing attn mHC/norm tensors"; return false; }
                if (!attn_norm_prefused) {
                    if (HC == 4u) {
                        launch_mhc_collapse_rms_norm(*q_, dev_H_, dev_pre_prev_,
                                                     reinterpret_cast<const float*>(an->ptr),
                                                     dev_h_norm_, dev_x_in_, cur_tc, D, hp_.rms_eps);
                    } else {
                        launch_mhc_collapse(*q_, dev_H_, dev_pre_prev_, dev_x_in_, cur_tc, HC, D);
                        launch_rms_norm_rows(*q_, dev_x_in_, reinterpret_cast<const float*>(an->ptr),
                                             dev_h_norm_, cur_tc, D, hp_.rms_eps);
                    }
                }
                attn_norm_prefused = false;
                launch_mhc_compute_mix(*q_, dev_H_, reinterpret_cast<const float*>(fn->ptr),
                                       reinterpret_cast<const float*>(bs->ptr),
                                       reinterpret_cast<const float*>(sc->ptr),
                                       dev_mix_pre_, dev_mix_post_, dev_mix_comb_,
                                       cur_tc, D_hc, hp_.rms_eps, hp_.hc_eps, hp_.sinkhorn_iters);
            }

            // Q_a -> Q_a_norm & SWA-128 KV -> kv_a_norm -> tail 64d RoPE
            {
                const DevTensor* qan = lp.attn_q_a_norm;
                const DevTensor* kvn = lp.attn_kv_a_norm;
                if (!qan) { err = "missing attn_q_a_norm"; return false; }
                if (!kvn) { err = "missing attn_kv_a_norm"; return false; }
                if ((cfg_.enable_ds4_graph || cfg_.enable_ds4_doorbell) && cur_tc <= 6u &&
                    lp.attn_qkv_fused.ptr != nullptr && dev_qkv_tmp_ != nullptr) {
                    const uint32_t qkv_n = hp_.q_lora_rank + hp_.d_kv;
                    if (!dense_mm_ptr(&lp.attn_qkv_fused, dev_h_norm_, dev_qkv_tmp_, cur_tc, qkv_n, D,
                                      D, qkv_n, false, /*allow_xmx=*/false, err, "attn_qkv_fused")) return false;
                    launch_rms_norm_rows(*q_, dev_qkv_tmp_, reinterpret_cast<const float*>(qan->ptr),
                                         dev_qa_norm_, cur_tc, hp_.q_lora_rank, hp_.rms_eps, qkv_n);
                    launch_rms_norm_rows(*q_, dev_qkv_tmp_ + hp_.q_lora_rank,
                                         reinterpret_cast<const float*>(kvn->ptr),
                                         dev_swa_chunk_, cur_tc, hp_.d_kv, hp_.rms_eps, qkv_n);
                } else {
                    if (!dense_mm_ptr(lp.attn_q_a, dev_h_norm_, dev_qa_norm_, cur_tc, hp_.q_lora_rank, D,
                                      D, hp_.q_lora_rank, false, /*allow_xmx=*/true, err, "attn_q_a")) return false;
                    launch_rms_norm_rows(*q_, dev_qa_norm_, reinterpret_cast<const float*>(qan->ptr),
                                         dev_qa_norm_, cur_tc, hp_.q_lora_rank, hp_.rms_eps);
                    if (!dense_mm_ptr(lp.attn_kv, dev_h_norm_, dev_swa_chunk_, cur_tc, hp_.d_kv, D,
                                      D, hp_.d_kv, false, /*allow_xmx=*/true, err, "attn_kv")) return false;
                    launch_rms_norm_rows(*q_, dev_swa_chunk_, reinterpret_cast<const float*>(kvn->ptr),
                                         dev_swa_chunk_, cur_tc, hp_.d_kv, hp_.rms_eps);
                }
                launch_tail_rope(*q_, dev_swa_chunk_, inv_freq, cur_tc, 1u, hp_.d_kv, hp_.rope_dim,
                                 cur_pos0, 1, /*inverse=*/false, win_explicit_pos);
            }
            }  // end if (!layer_trunk_done && !pre_trunk_done)

            // ---- (B1) Global KV & Indexer K update (KV source layers L02, L08, L14, L20) ----
            if (is_kv_src && kv_slot >= 0) {
                Csa2SourceKvCache& kv = kv_caches_[(size_t) kv_slot];
                const DevTensor* cnorm = lp.attn_compressor_norm;
                const DevTensor* ikn = lp.indexer_k_norm;
                if (!cnorm || !ikn) { err = "missing compressor/indexer k_norm"; return false; }

                if (!dense_mm_ptr(lp.attn_compressor_kv, dev_h_norm_, dev_ckv_, cur_tc, hp_.d_kv, D,
                                  D, hp_.d_kv, false, /*allow_xmx=*/false, err, "attn_compressor_kv")) return false;

                uint32_t n_new = 0;
                const uint32_t entry0 = kv.n_entries;
                archi_own::ds4_tree::Ds4ExplicitPos kv_rope_pos{};
                if (tree_active) {
                    const auto plan = archi_own::ds4_tree::build_tree_kv_plan(*tree_meta, cur_tc, cur_pos0, ratio);
                    last_tree_kv_plans_[(size_t) kv_slot] = plan;
                    if (ratio == 2) {
                        if (!dense_mm_ptr(lp.attn_compressor_gate, dev_h_norm_, dev_cgate_, cur_tc, hp_.d_kv, D,
                                          D, hp_.d_kv, false, /*allow_xmx=*/false, err, "attn_compressor_gate")) return false;
                        if (cur_tc <= kMaxWinRollback && dev_win_ckv_ != nullptr && dev_win_cgate_ != nullptr) {
                            const size_t dst_off = (size_t) kv_slot * kMaxWinRollback * hp_.d_kv;
                            q_->memcpy(dev_win_ckv_ + dst_off, dev_ckv_, (size_t) cur_tc * hp_.d_kv * sizeof(float));
                            q_->memcpy(dev_win_cgate_ + dst_off, dev_cgate_, (size_t) cur_tc * hp_.d_kv * sizeof(float));
                        }
                        n_new = plan.vis.n_tmp;
                        if (n_new > 0u) {
                            launch_compress_2to1_tree_norm(*q_, dev_ckv_, dev_cgate_, kv.stage_ckv, kv.stage_cgate,
                                                           reinterpret_cast<const float*>(cnorm->ptr),
                                                           dev_comp_latent_, plan, hp_.rms_eps);
                        }
                        // Note: kv.stage_ckv / kv.has_staged remain untouched until commit_verified_prefix_tree!
                    } else {
                        n_new = plan.vis.n_tmp;
                        launch_rms_norm_rows(*q_, dev_ckv_, reinterpret_cast<const float*>(cnorm->ptr),
                                             dev_comp_latent_, n_new, hp_.d_kv, hp_.rms_eps);
                    }
                    if (n_new > 0u) {
                        kv_rope_pos.active = 1u;
                        for (uint32_t k = 0u; k < n_new; ++k) kv_rope_pos.pos[k] = plan.rope_pos[k];
                    }
                } else if (ratio == 2) {
                    if (!dense_mm_ptr(lp.attn_compressor_gate, dev_h_norm_, dev_cgate_, cur_tc, hp_.d_kv, D,
                                      D, hp_.d_kv, false, /*allow_xmx=*/false, err, "attn_compressor_gate")) return false;
                    // Save uncompressed window vectors for exact odd-token rollback during speculative verify (including W==1 early-break!).
                    if (cur_tc >= 1u && cur_tc <= kMaxWinRollback && dev_win_ckv_ != nullptr && dev_win_cgate_ != nullptr) {
                        const size_t dst_off = (size_t) kv_slot * kMaxWinRollback * hp_.d_kv;
                        q_->memcpy(dev_win_ckv_ + dst_off, dev_ckv_, (size_t) cur_tc * hp_.d_kv * sizeof(float));
                        q_->memcpy(dev_win_cgate_ + dst_off, dev_cgate_, (size_t) cur_tc * hp_.d_kv * sizeof(float));
                    }
                    const uint32_t n_avail = (kv.has_staged ? 1u : 0u) + cur_tc;
                    n_new = n_avail / 2u;
                    const bool new_staged = (n_avail & 1u) != 0u;
                    if (n_new > 0u) {
                        launch_compress_2to1_norm(*q_, dev_ckv_, dev_cgate_, kv.stage_ckv, kv.stage_cgate,
                                                  reinterpret_cast<const float*>(cnorm->ptr),
                                                  dev_comp_latent_, n_new, kv.has_staged, hp_.rms_eps);
                    }
                    if (new_staged) {
                        q_->memcpy(kv.stage_ckv, dev_ckv_ + (size_t) (cur_tc - 1u) * hp_.d_kv, hp_.d_kv * sizeof(float));
                        q_->memcpy(kv.stage_cgate, dev_cgate_ + (size_t) (cur_tc - 1u) * hp_.d_kv, hp_.d_kv * sizeof(float));
                    }
                    kv.has_staged = new_staged;
                } else {
                    n_new = cur_tc;
                    launch_rms_norm_rows(*q_, dev_ckv_, reinterpret_cast<const float*>(cnorm->ptr),
                                         dev_comp_latent_, n_new, hp_.d_kv, hp_.rms_eps);
                }

                if (n_new > 0u) {
                    // P0-7: indexer_k branches BEFORE RoPE from comp_latent, then tail RoPE at entry*ratio, then FP4 E2M1+UE8M0!
                    if (!dense_mm_ptr(lp.indexer_attn_k, dev_comp_latent_, dev_idx_k_tmp_,
                                      n_new, hp_.idx_key_length, hp_.d_kv, hp_.d_kv, hp_.idx_key_length,
                                      false, /*allow_xmx=*/false, err, "indexer.attn_k")) return false;
                    launch_rms_norm_rows(*q_, dev_idx_k_tmp_, reinterpret_cast<const float*>(ikn->ptr),
                                         dev_idx_k_tmp_, n_new, hp_.idx_key_length, hp_.rms_eps);
                    launch_tail_rope(*q_, dev_idx_k_tmp_, inv_freq, n_new, 1u, hp_.idx_key_length, hp_.rope_dim,
                                     (int32_t) entry0 * ratio, ratio, /*inverse=*/false, kv_rope_pos);
                    launch_quant_indexer_k_fp4(*q_, dev_idx_k_tmp_, kv, entry0, n_new);

                    // Global KV: tail RoPE at entry*ratio, then FP4 E2M1+E4M3FN!
                    launch_tail_rope(*q_, dev_comp_latent_, inv_freq, n_new, 1u, hp_.d_kv, hp_.rope_dim,
                                     (int32_t) entry0 * ratio, ratio, /*inverse=*/false, kv_rope_pos);
                    launch_quant_compress_kv_fp4(*q_, dev_comp_latent_, kv, entry0, n_new);
                    kv.n_entries += n_new;
                }
            }

            // ---- (B2) Hierarchical Sparse Indexer (L02, L08, L14, L20, L24, L28, L32, L36) ----
            if (is_idx_src && kv_slot >= 0 && !cfg_.disable_global_kv) {
                const Csa2SourceKvCache& kv = kv_caches_[(size_t) kv_slot];
                const bool do_coarse = ((int32_t) L == hp_.cand_source_layer);
                const bool use_cand = (!do_coarse && (int32_t) L > hp_.cand_source_layer && cand_active_l20);

                // Mode 1: Inject exact oracle Indexer selection pins directly.
                if (hooks && hooks->pin_discrete && hooks->gold) {
                    const IndexerLayerPin* pin = nullptr;
                    for (const auto& ip : hooks->gold->indexer_pins) {
                        if (ip.layer == (int32_t) L) { pin = &ip; break; }
                    }
                    if (!pin) { err = "Mode 1 missing indexer pin for L" + std::to_string(L); return false; }
                    std::vector<int32_t> h_ids((size_t) cur_tc * hp_.idx_top_k, -1);
                    std::vector<int32_t> h_cnt(cur_tc, 0);
                    for (uint32_t i = 0; i < cur_tc; ++i) {
                        const size_t gp = (size_t) (cur_pos0 + (int32_t) i);
                        const uint32_t o0 = pin->offsets[gp];
                        const uint32_t o1 = pin->offsets[gp + 1u];
                        const uint32_t cnt = (std::min)(o1 - o0, hp_.idx_top_k);
                        h_cnt[i] = (int32_t) cnt;
                        if (cnt > 0u) std::memcpy(h_ids.data() + (size_t) i * hp_.idx_top_k,
                                                  pin->indices.data() + o0, cnt * sizeof(int32_t));
                    }
                    q_->memcpy(dev_active_idx_, h_ids.data(), h_ids.size() * sizeof(int32_t));
                    q_->memcpy(dev_active_cnt_, h_cnt.data(), h_cnt.size() * sizeof(int32_t));
                    q_->wait();  // ensure h_ids / h_cnt stay alive until DMA completes
                } else {
                    // Mode 2 (free-running): GPU-resident O(N) Radix Top-K Indexer!
                    const uint32_t iq_dim = hp_.idx_head_count * hp_.idx_key_length;
                    const float proj_scale = 1.0f / std::sqrt((float) iq_dim);
                    // indexer.proj is sensitive (32 rows): keep exact FP32 GEMV!
                    if (!dense_mm_ptr(lp.indexer_proj, dev_h_norm_, dev_iw_, cur_tc, hp_.idx_head_count, D,
                                      D, hp_.idx_head_count, false, /*allow_xmx=*/false, err, "indexer.proj")) return false;
                    launch_scale_inplace(*q_, dev_iw_, (size_t) cur_tc * hp_.idx_head_count, proj_scale);

                    const archi_own::ds4_tree::Ds4TreeKvVis cur_vis =
                        (tree_active && (size_t) kv_slot < last_tree_kv_plans_.size())
                            ? last_tree_kv_plans_[(size_t) kv_slot].vis
                            : archi_own::ds4_tree::Ds4TreeKvVis{};
                    const uint32_t max_n_vis = tree_active
                                                   ? (cur_vis.base_ent + cur_vis.n_tmp)
                                                   : (uint32_t) ((cur_pos0 + (int32_t) cur_tc) / ratio);
                    const uint32_t max_n_vis_logical = tree_active
                                                           ? archi_own::ds4_tree::tree_kv_max_logical_entries_chunk(cur_vis)
                                                           : max_n_vis;
                    const uint32_t max_n_blks = (max_n_vis_logical > 0u)
                                                    ? ((max_n_vis_logical + hp_.cand_block_size - 1u) / hp_.cand_block_size)
                                                    : 0u;
                    if (do_coarse) cand_active_l20 = (max_n_blks > hp_.cand_top_k_blocks);

                    // Compute micro-batch width so score buffer stays <= 64 MiB even at 256K context!
                    uint32_t idx_mt = kMicroT;
                    if (max_n_vis > 0u) {
                        const uint32_t fit = (uint32_t) (idx_score_cap_floats_ / (size_t) max_n_vis);
                        idx_mt = (std::max)(1u, (std::min)(idx_mt, fit));
                    }

                    for (uint32_t t0 = 0; t0 < cur_tc; t0 += idx_mt) {
                        const uint32_t mc = (std::min)(idx_mt, cur_tc - t0);
                        const int32_t m_pos0 = cur_pos0 + (int32_t) t0;
                        if (!dense_mm_ptr(lp.indexer_attn_q_b, dev_qa_norm_ + (size_t) t0 * hp_.q_lora_rank,
                                          dev_iq_, mc, iq_dim, hp_.q_lora_rank, hp_.q_lora_rank, iq_dim,
                                          false, /*allow_xmx=*/false, err, "indexer.attn_q_b")) return false;
                        launch_tail_rope(*q_, dev_iq_, inv_freq, mc, hp_.idx_head_count, hp_.idx_key_length, hp_.rope_dim,
                                         m_pos0, 1, /*inverse=*/false, win_explicit_pos);

                        if (max_n_vis == 0u) {
                            q_->memset(dev_active_cnt_ + t0, 0, mc * sizeof(int32_t));
                            continue;
                        }

                        if (do_coarse && cand_active_l20) {
                            launch_indexer_score_all(*q_, dev_iq_, dev_iw_ + (size_t) t0 * hp_.idx_head_count,
                                                     kv, dev_idx_scores_, mc, hp_.idx_head_count, max_n_vis, m_pos0, ratio, cur_vis);
                            launch_indexer_block_max(*q_, dev_idx_scores_, dev_idx_blk_scores_, mc, max_n_vis,
                                                     max_n_blks, hp_.cand_block_size, m_pos0, ratio, cur_vis);
                            // Step DS3-0: sort Coarse cand_blocks ascending in SLM so Fine/Reindex tie-breaks
                            // (especially ReLU 0.0f ties) deterministically match CPU partial_sort ascending ID order!
                            launch_radix_topk_gpu(*q_, dev_idx_blk_scores_, nullptr,
                                                  dev_cand_blocks_l20_ + (size_t) t0 * hp_.cand_top_k_blocks,
                                                  dev_cand_cnt_l20_ + t0, mc, max_n_blks, hp_.cand_top_k_blocks,
                                                  m_pos0, /*count_mode=*/2, ratio, hp_.cand_block_size, 0u,
                                                  /*sort_asc=*/true, cur_vis);
                            launch_indexer_gather_block_scores(*q_, dev_idx_scores_,
                                                               dev_cand_blocks_l20_ + (size_t) t0 * hp_.cand_top_k_blocks,
                                                               dev_idx_cand_scores_, dev_idx_cand_ids_,
                                                               mc, max_n_vis, hp_.cand_top_k_blocks, hp_.cand_block_size,
                                                               m_pos0, ratio, cur_vis);
                            const uint32_t max_cands = hp_.cand_top_k_blocks * hp_.cand_block_size;
                            launch_radix_topk_gpu(*q_, dev_idx_cand_scores_, dev_idx_cand_ids_,
                                                  dev_active_idx_ + (size_t) t0 * hp_.idx_top_k,
                                                  dev_active_cnt_ + t0, mc, max_cands, hp_.idx_top_k,
                                                  m_pos0, /*count_mode=*/0, ratio, hp_.cand_block_size, max_cands,
                                                  /*sort_asc=*/true);
                        } else if (use_cand) {
                            launch_indexer_score_candidates(*q_, dev_iq_, dev_iw_ + (size_t) t0 * hp_.idx_head_count,
                                                            kv, dev_cand_blocks_l20_ + (size_t) t0 * hp_.cand_top_k_blocks,
                                                            dev_idx_cand_scores_, dev_idx_cand_ids_,
                                                            mc, hp_.idx_head_count, hp_.cand_top_k_blocks,
                                                            hp_.cand_top_k_blocks, hp_.cand_block_size, m_pos0, ratio, cur_vis);
                            const uint32_t max_cands = hp_.cand_top_k_blocks * hp_.cand_block_size;
                            launch_radix_topk_gpu(*q_, dev_idx_cand_scores_, dev_idx_cand_ids_,
                                                  dev_active_idx_ + (size_t) t0 * hp_.idx_top_k,
                                                  dev_active_cnt_ + t0, mc, max_cands, hp_.idx_top_k,
                                                  m_pos0, /*count_mode=*/0, ratio, hp_.cand_block_size, max_cands,
                                                  /*sort_asc=*/true);
                        } else {
                            if (max_n_vis <= hp_.idx_top_k) {
                                // Fast path: all visible entries fit without scoring!
                                launch_radix_topk_gpu(*q_, dev_idx_scores_, nullptr,
                                                      dev_active_idx_ + (size_t) t0 * hp_.idx_top_k,
                                                      dev_active_cnt_ + t0, mc, max_n_vis, hp_.idx_top_k,
                                                      m_pos0, /*count_mode=*/1, ratio, hp_.cand_block_size, 0u,
                                                      /*sort_asc=*/false, cur_vis);
                            } else {
                                launch_indexer_score_all(*q_, dev_iq_, dev_iw_ + (size_t) t0 * hp_.idx_head_count,
                                                         kv, dev_idx_scores_, mc, hp_.idx_head_count, max_n_vis, m_pos0, ratio, cur_vis);
                                launch_radix_topk_gpu(*q_, dev_idx_scores_, nullptr,
                                                      dev_active_idx_ + (size_t) t0 * hp_.idx_top_k,
                                                      dev_active_cnt_ + t0, mc, max_n_vis, hp_.idx_top_k,
                                                      m_pos0, /*count_mode=*/1, ratio, hp_.cand_block_size, 0u,
                                                      /*sort_asc=*/true, cur_vis);
                            }
                        }
                    }

                    // Mode 2 overlap telemetry against .ds4gold indexer pins (for v2.1(b) gate >= 98.5%).
                    if (hooks && hooks->gold && hooks->overlap_sum) {
                        const IndexerLayerPin* pin = nullptr;
                        for (const auto& ip : hooks->gold->indexer_pins) {
                            if (ip.layer == (int32_t) L) { pin = &ip; break; }
                        }
                        if (pin) {
                            std::vector<int32_t> h_ids((size_t) cur_tc * hp_.idx_top_k);
                            std::vector<int32_t> h_cnt(cur_tc);
                            q_->memcpy(h_ids.data(), dev_active_idx_, h_ids.size() * sizeof(int32_t));
                            q_->memcpy(h_cnt.data(), dev_active_cnt_, h_cnt.size() * sizeof(int32_t));
                            q_->wait();
                            for (uint32_t i = 0; i < cur_tc; ++i) {
                                const size_t gp = (size_t) (cur_pos0 + (int32_t) i);
                                const uint32_t o0 = pin->offsets[gp], o1 = pin->offsets[gp + 1u];
                                const uint32_t ref_n = o1 - o0;
                                if (ref_n < hp_.idx_top_k) continue;  // only count pruned positions
                                std::unordered_set<int32_t> ref_set(pin->indices.begin() + o0, pin->indices.begin() + o1);
                                uint32_t hit = 0;
                                const int32_t gn = h_cnt[i];
                                for (int32_t k = 0; k < gn; ++k) {
                                    if (ref_set.count(h_ids[(size_t) i * hp_.idx_top_k + (size_t) k])) ++hit;
                                }
                                const double ov = (double) hit / (double) ref_n;
                                *hooks->overlap_sum += ov;
                                if (ov < *hooks->overlap_min) *hooks->overlap_min = ov;
                                ++(*hooks->overlap_cnt);
                            }
                        }
                    }
                }
            }

            // ---- (B3) Q_b + CSA2/SWA Attention + Fused De-RoPE + 8-Group Output LoRA (micro-chunked 64 tok) ----
            if (!layer_trunk_done) {
            {
                const DevTensor* w_sinks = lp.attn_sinks;
                const DevTensor* w_oa = lp.attn_output_a;
                if (!w_sinks || !w_oa) { err = "missing attn_sinks/output_a"; return false; }
                const uint32_t q_full = hp_.n_head * hp_.d_kv;
                const uint32_t oa_dim = hp_.output_group_count * hp_.output_lora_rank;
                const uint32_t group_in = q_full / hp_.output_group_count;
                const size_t rb_oa = own::cpu::traits::row_size(w_oa->ggml_type, (int64_t) group_in);
                const bool use_global = (ratio > 0) && !cfg_.disable_global_kv && (kv_slot >= 0) && (kv_caches_[(size_t) kv_slot].n_entries > 0u);
                const Csa2SourceKvCache* gkv = use_global ? &kv_caches_[(size_t) kv_slot] : nullptr;

                for (uint32_t t0 = 0; t0 < cur_tc; t0 += kMicroT) {
                    const uint32_t mc = (std::min)(kMicroT, cur_tc - t0);
                    const int32_t m_pos0 = cur_pos0 + (int32_t) t0;

                    if (!dense_mm_ptr(lp.attn_q_b, dev_qa_norm_ + (size_t) t0 * hp_.q_lora_rank,
                                      dev_q_micro_, mc, q_full, hp_.q_lora_rank, hp_.q_lora_rank, q_full,
                                      false, /*allow_xmx=*/true, err, "attn_q_b")) return false;
                    launch_tail_rope(*q_, dev_q_micro_, inv_freq, mc, hp_.n_head, hp_.d_kv, hp_.rope_dim,
                                     m_pos0, 1, /*inverse=*/false, win_explicit_pos);

                    const int32_t layer_swa_min = ((int32_t) L > hp_.cand_source_layer) ? swa_min_pos_dec : 0;
                    launch_csa2_gqa_attn_derope(*q_, dev_q_micro_, swa_rings_[L],
                                                dev_swa_chunk_ + (size_t) t0 * hp_.d_kv, gkv,
                                                use_global ? (dev_active_idx_ + (size_t) t0 * hp_.idx_top_k) : nullptr,
                                                use_global ? (dev_active_cnt_ + t0) : nullptr,
                                                reinterpret_cast<const float*>(w_sinks->ptr), inv_freq,
                                                dev_o_micro_, mc, hp_.n_head, hp_.swa_window, hp_.idx_top_k,
                                                hp_.rope_dim, m_pos0, use_global, /*block_uniform=*/false,
                                                layer_swa_min,
                                                tree_active ? *tree_meta : archi_own::ds4_tree::Ds4TreeMeta{});

                    // P0-9: 8-Group block-diagonal Output LoRA (`attn_output_a` -> `attn_output_b`)
                    // Fast path for T <= 6: single fused 2D grouped kernel (24 launches -> 1 launch/layer!).
                    if (!launch_grouped_ds4_gemv(*q_, w_oa->ptr, rb_oa, w_oa->ggml_type,
                                                 dev_o_micro_, dev_oa_micro_, mc, hp_.output_group_count,
                                                 hp_.output_lora_rank, group_in, q_full, oa_dim, cfg_.enable_ds4_xmx,
                                                 cfg_.enable_ds4_dense_opt, &xmx_scratch_,
                                                 cfg_.enable_ds4_verify_dp4a)) {
                        for (uint32_t g = 0; g < hp_.output_group_count; ++g) {
                            launch_pack_strided(*q_, dev_o_micro_, dev_grp_in_, mc, group_in, q_full, g * group_in);
                            const uint8_t* wg = w_oa->ptr + (size_t) g * (size_t) hp_.output_lora_rank * rb_oa;
                            launch_ds4_matmul(*q_, wg, rb_oa, w_oa->ggml_type, dev_grp_in_, dev_grp_out_,
                                              mc, hp_.output_lora_rank, group_in, group_in, hp_.output_lora_rank,
                                              false, &xmx_scratch_, cfg_.enable_xmx_prefill, cfg_.enable_ds4_xmx,
                                              cfg_.enable_ds4_dense_opt, cfg_.enable_ds4_verify_dp4a);
                            launch_unpack_strided(*q_, dev_grp_out_, dev_oa_micro_, mc, hp_.output_lora_rank,
                                                  oa_dim, g * hp_.output_lora_rank);
                        }
                    }
                    if (!dense_mm_ptr(lp.attn_output_b, dev_oa_micro_, dev_sub_out_ + (size_t) t0 * D,
                                      mc, D, oa_dim, oa_dim, D, false, /*allow_xmx=*/true, err, "attn_output_b")) return false;

                    // Commit this micro-chunk's SWA KV into the ring IMMEDIATELY so subsequent micro-chunks (t0 >= 64)
                    // within the same prefill chunk read freshly committed tokens instead of stale ring contents!
                    launch_swa_ring_commit(*q_, dev_swa_chunk_ + (size_t) t0 * hp_.d_kv, swa_rings_[L], mc, m_pos0);
                }
            }

            // ---- (C) FFN sub-layer: Phase DS-3.6 4-in-1 mHC boundary fusion + Shared Expert fusion + 1-D2H pack ----
            {
                const DevTensor* fn = lp.hc_ffn_fn;
                const DevTensor* bs = lp.hc_ffn_base;
                const DevTensor* sc = lp.hc_ffn_scale;
                const DevTensor* fnw = lp.ffn_norm;
                if (!fn || !bs || !sc || !fnw) { err = "missing ffn mHC/norm tensors"; return false; }
                if (HC == 4u) {
                    // 4-in-1 fused kernel: Attn residual update + pre_prev<-mix_pre + FFN collapse + ffn_norm!
                    launch_mhc_update_collapse_rms_norm(*q_, dev_H_, dev_sub_out_, dev_mix_post_, dev_mix_comb_,
                                                        dev_mix_pre_, dev_pre_prev_,
                                                        reinterpret_cast<const float*>(fnw->ptr),
                                                        ffn_h_norm, dev_x_in_, cur_tc, D, hp_.rms_eps);
                } else {
                    launch_mhc_update_residual(*q_, dev_H_, dev_sub_out_, dev_mix_post_, dev_mix_comb_, cur_tc, D);
                    q_->memcpy(dev_pre_prev_, dev_mix_pre_, (size_t) cur_tc * HC * sizeof(float));
                    launch_mhc_collapse(*q_, dev_H_, dev_pre_prev_, dev_x_in_, cur_tc, HC, D);
                    launch_rms_norm_rows(*q_, dev_x_in_, reinterpret_cast<const float*>(fnw->ptr),
                                         ffn_h_norm, cur_tc, D, hp_.rms_eps);
                }
                launch_mhc_compute_mix(*q_, dev_H_, reinterpret_cast<const float*>(fn->ptr),
                                       reinterpret_cast<const float*>(bs->ptr),
                                       reinterpret_cast<const float*>(sc->ptr),
                                       dev_mix_pre_, dev_mix_post_, dev_mix_comb_,
                                       cur_tc, D_hc, hp_.rms_eps, hp_.hc_eps, hp_.sinkhorn_iters);
            }

            // Phase XT-4 Step 3: For Decode/Verify (`use_small_d2h`, tc <= 6), launch Router + async D2H BEFORE
            // Shared Expert so CPU receives Router Top-6 and fires zero-copy L2-GPU H2D DMA on q_copy_ WHILE
            // GPU q_ is busy executing Shared Expert (+ L1)! Accumulation order on dev_sub_out_ remains 100%
            // identical (Shared overwrite -> L1 -> L2-GPU -> L3 -> L2-CPU -> bit-exact 0-ULP!).
            auto launch_router_topk = [&]() -> bool {
                const DevTensor* b_txt = lp.exp_probs_b;
                const DevTensor* b_vl = lp.exp_probs_b_vl;
                if (!b_txt || !b_vl) { err = "missing router bias"; return false; }
                if (!dense_mm_ptr(lp.ffn_gate_inp, ffn_h_norm, dev_router_logits_, cur_tc, hp_.n_expert, D,
                                  D, hp_.n_expert, false, /*allow_xmx=*/false, err, "ffn_gate_inp")) return false;
                const int16_t* pin_dev = nullptr;
                if (hooks && hooks->pin_discrete && hooks->gold) {
                    const size_t T_all = hooks->gold->tokens.size();
                    const int16_t* src = hooks->gold->router_top_ids.data() +
                                         ((size_t) L * T_all + (size_t) cur_pos0) * hp_.expert_used;
                    q_->memcpy(dev_pinned_router_, src, (size_t) cur_tc * hp_.expert_used * sizeof(int16_t));
                    pin_dev = dev_pinned_router_;
                }
                int32_t* out_rids = use_small_d2h ? dev_d2h_rids_ : dev_router_ids_;
                float* out_rwts = use_small_d2h ? dev_d2h_rwts_ : dev_router_wts_;
                const uint8_t* dead_ptr = (cur_tc == tc) ? dev_is_dead_ : (dev_is_dead_ + (cur_pos0 - pos0));
                launch_router_sqrt_softplus_topk(*q_, dev_router_logits_,
                                                 reinterpret_cast<const float*>(b_txt->ptr), pin_dev,
                                                 out_rids, out_rwts, cur_tc, hp_.n_expert,
                                                 hp_.expert_used, hp_.expert_weights_scale,
                                                 reinterpret_cast<const float*>(b_vl->ptr), dead_ptr);
                return true;
            };

            if (use_small_d2h) {
                if (use_ds4_doorbell_layer) {
                    const DevTensor* b_txt = lp.exp_probs_b;
                    const DevTensor* b_vl = lp.exp_probs_b_vl;
                    if (!b_txt || !b_vl) { err = "missing router bias"; return false; }
                    if (!dense_mm_ptr(lp.ffn_gate_inp, ffn_h_norm, dev_router_logits_, cur_tc, hp_.n_expert, D,
                                      D, hp_.n_expert, false, /*allow_xmx=*/false, err, "ffn_gate_inp")) return false;
                    launch_router_sqrt_softplus_topk_doorbell(
                        *q_, dev_router_logits_,
                        reinterpret_cast<const float*>(b_txt->ptr),
                        reinterpret_cast<const float*>(b_vl->ptr),
                        dev_is_dead_, ffn_h_norm,
                        &h_pin_sync_slots_[L], &d_step_ctrl_->step_seq, &d_step_ctrl_->need_h_x,
                        cur_tc, hp_.n_expert, hp_.expert_used, D, hp_.expert_weights_scale);
                    if (!launch_shared_expert()) return false;
                    if (!wait_layer_doorbell()) return false;
                } else {
                    // Phase XT-6 Track 2: Skip 120 KB/layer ffn_h_norm D2H when l2_gpu_split == 1.0 (l2_cpu_assigned == 0)!
                    const bool need_h_x = cfg_.enable_pcie_split && (l2_cpu_assigned_count_ > 0u);
                    if (!launch_router_topk()) return false;
                    const size_t xfer_bytes = need_h_x
                                                  ? (d2h_off_hnorm_ + (size_t) cur_tc * D * sizeof(float))
                                                  : (d2h_off_rwts_ + n_route * sizeof(float));
                    sycl::event router_d2h_ev = q_->memcpy(h_pin_d2h_slab_, dev_d2h_slab_, xfer_bytes);
                    if (!launch_shared_expert()) return false;
                    router_d2h_ev.wait();
                    h_rids_cur = h_pin_d2h_rids_;
                    h_rwts_cur = h_pin_d2h_rwts_;
                    h_x_cur = need_h_x ? h_pin_d2h_hnorm_ : nullptr;
                }
            } else {
                if (!launch_shared_expert()) return false;
                if (!launch_router_topk()) return false;
                q_->memcpy(h_pin_rids_, dev_router_ids_, n_route * sizeof(int32_t));
                q_->memcpy(h_pin_rwts_, dev_router_wts_, n_route * sizeof(float));
                q_->wait();
                h_rids_cur = h_pin_rids_;
                h_rwts_cur = h_pin_rwts_;
            }
            }  // end if (!layer_trunk_done)
            if (prof_active_) {
                const auto t_lay1 = std::chrono::steady_clock::now();
                const double lay_ms = std::chrono::duration<double, std::milli>(t_lay1 - t_lay0).count();
                prof_gpu_layer_ms_ += lay_ms;
                if (stage_marker_armed) {
                    if (t_moe_done_recorded) {
                        const double prev_ms = std::chrono::duration<double, std::milli>(t_moe_done - t_lay0).count();
                        const double trunk_ms = std::chrono::duration<double, std::milli>(t_lay1 - t_moe_done).count();
                        prof_prev_moe_gpu_ms_ += (prev_ms > 0.0) ? prev_ms : 0.0;
                        prof_dense_trunk_ms_ += (trunk_ms > 0.0) ? trunk_ms : 0.0;
                    } else {
                        prof_dense_trunk_ms_ += lay_ms;
                    }
                }
            }

            // Accumulate empirical expert routing frequencies (text vs vision separated by dead_history_).
            if (!router_counts_.empty()) {
                const size_t lbase = (size_t) L * meta_.n_expert;
                const uint32_t K = hp_.expert_used;
                for (uint32_t ti = 0; ti < cur_tc; ++ti) {
                    const size_t pos = (size_t) (cur_pos0 + (int32_t) ti);
                    const bool is_vis = (pos < dead_history_.size() && dead_history_[pos] != 0u);
                    if (L == 0u) {
                        if (is_vis) ++router_vis_tokens_;
                        else ++router_text_tokens_;
                    }
                    for (uint32_t ki = 0; ki < K; ++ki) {
                        const size_t ri = (size_t) ti * K + ki;
                        const int32_t eid = h_rids_cur[ri];
                        const float w = h_rwts_cur[ri];
                        if (eid >= 0 && (uint32_t) eid < meta_.n_expert) {
                            const size_t idx = lbase + (size_t) eid;
                            ++router_counts_[idx];
                            if (is_vis) {
                                ++router_vis_counts_[idx];
                                if (std::isfinite(w) && w > 0.0f) router_vis_wsum_[idx] += (double) w;
                            } else {
                                ++router_text_counts_[idx];
                                if (std::isfinite(w) && w > 0.0f) router_text_wsum_[idx] += (double) w;
                            }
                        }
                    }
                }
            }

            if (hooks && hooks->gold && hooks->router_match && !hooks->pin_discrete) {
                const size_t T_all = hooks->gold->tokens.size();
                for (uint32_t i = 0; i < cur_tc; ++i) {
                    const int16_t* refp = hooks->gold->router_top_ids.data() +
                                          ((size_t) L * T_all + (size_t) (cur_pos0 + (int32_t) i)) * hp_.expert_used;
                    for (uint32_t k = 0; k < hp_.expert_used; ++k) {
                        const int32_t eid = h_rids_cur[(size_t) i * hp_.expert_used + k];
                        bool found = false;
                        for (uint32_t rk = 0; rk < hp_.expert_used; ++rk) {
                            if (refp[rk] == (int16_t) eid) { found = true; break; }
                        }
                        if (found) ++(*hooks->router_match);
                        ++(*hooks->router_total);
                    }
                }
            }

            // Execute Routed Experts via 3-tier CED (L1 batched GPU / L2 hybrid B70+AVX-512 / L3 4K-Pinned Dual-NVMe).
            if (!run_moe_layer_3tier(L, cur_tc, h_rids_cur, h_rwts_cur, ffn_h_norm, h_x_cur, hooks != nullptr, err)) {
                return false;
            }

            // Phase DS-3.6: Fuse FFN mHC residual + pre_prev update with next layer's Attn collapse+norm (or L39 output_norm)!
            // Disable boundary fusion only on layers where 5120d Control Vector steering is active (0-ULP unchanged when OFF).
            const bool cvec_layer_on = req_cvec_on_ && cvec_.layer_active(L, req_cvec_scale1_, req_cvec_scale2_);
            const bool can_fuse_next_attn =
                (HC == 4u) && (L + 1u < hp_.n_layers) && (hooks == nullptr) && !cvec_layer_on &&
                !(skip_ced_decoder && L == (uint32_t) hp_.cand_source_layer) &&
                (hp_.ple_slot_for((int32_t) (L + 1u)) < 0) && !is_dspark_target_layer(L + 1u);
            const bool can_fuse_terminal =
                (HC == 4u) && (L + 1u == hp_.n_layers) && (hooks == nullptr) && !cvec_layer_on && eval_is_identity;
            if (can_fuse_next_attn) {
                const DevTensor* next_an = layer_dense_[L + 1u].attn_norm;
                if (!next_an) { err = "missing next layer attn_norm.weight"; return false; }
                launch_mhc_update_collapse_rms_norm(*q_, dev_H_, dev_sub_out_, dev_mix_post_, dev_mix_comb_,
                                                    dev_mix_pre_, dev_pre_prev_,
                                                    reinterpret_cast<const float*>(next_an->ptr),
                                                    dev_h_norm_, dev_x_in_, cur_tc, D, hp_.rms_eps);
                attn_norm_prefused = true;
            } else if (can_fuse_terminal) {
                const DevTensor* onw = t_output_norm_;
                if (!onw) { err = "missing output_norm.weight"; return false; }
                launch_mhc_update_collapse_rms_norm(*q_, dev_H_, dev_sub_out_, dev_mix_post_, dev_mix_comb_,
                                                    dev_mix_pre_, dev_pre_prev_,
                                                    reinterpret_cast<const float*>(onw->ptr),
                                                    dev_exp_x_, dev_x_in_, cur_tc, D, hp_.rms_eps);
                terminal_norm_prefused = true;
            } else if (HC == 4u) {
                launch_mhc_update_residual_and_pre(*q_, dev_H_, dev_sub_out_, dev_mix_post_, dev_mix_comb_,
                                                   dev_mix_pre_, dev_pre_prev_, cur_tc, D);
            } else {
                launch_mhc_update_residual(*q_, dev_H_, dev_sub_out_, dev_mix_post_, dev_mix_comb_, cur_tc, D);
                q_->memcpy(dev_pre_prev_, dev_mix_pre_, (size_t) cur_tc * HC * sizeof(float));
            }

            // DeepSeek-V4.1 5120d Control Vector steering (4-stream mean reference + uniform broadcast to all 4 streams)
            if (cvec_layer_on) {
                archi_own::ds4_sycl::launch_ds4_mhc4_cvec_apply(*q_, dev_H_, L, cur_tc, HC, D, cvec_,
                                                                req_cvec_scale1_, req_cvec_scale2_);
            }

            // ACVI->ACVT residual tap capture (last prompt token pos = T - 1, all 40 layers, CED unaffected)
            if (hooks && hooks->tap_sink && hooks->tap_sink->armed) {
                const int32_t tpos = hooks->tap_sink->target_pos;
                if (tpos >= cur_pos0 && tpos < cur_pos0 + (int32_t) cur_tc) {
                    const uint32_t local_t = (uint32_t) (tpos - cur_pos0);
                    float* dst = hooks->tap_sink->layer_dst(L);
                    if (dst != nullptr) {
                        q_->memcpy(dst, dev_H_ + (size_t) local_t * D_hc, D_hc * sizeof(float)).wait();
                    }
                }
            }

            // Capture Golden Taps 0..6 if hooks active
            if (hooks && hooks->got_taps && hooks->tap_pos_to_idx) {
                int tap_idx = -1;
                if (L == 0u) tap_idx = kTap0_L00;
                else if (L == 1u) tap_idx = kTap1_L01;
                else if (L == 2u) tap_idx = kTap2_L02;
                else if (L == 3u) tap_idx = kTap3_L03;
                else if (L == 14u) tap_idx = kTap4_L14;
                else if (L == (uint32_t) hp_.cand_source_layer) tap_idx = kTap5_L20;
                else if (L == 24u) tap_idx = kTap6_L24;
                if (tap_idx >= 0) {
                    for (uint32_t i = 0; i < cur_tc; ++i) {
                        auto it = hooks->tap_pos_to_idx->find(cur_pos0 + (int32_t) i);
                        if (it == hooks->tap_pos_to_idx->end()) continue;
                        q_->memcpy((*hooks->got_taps)[(size_t) tap_idx].data() + it->second * D_hc,
                                   dev_H_ + (size_t) i * D_hc, D_hc * sizeof(float)).wait();
                    }
                }
            }
        }

        // ---- (D) Terminal Collapse (P0-5: L39 ffn_mix.pre, NO hc_head!) -> output_norm -> output.weight ----
        const auto t_lm0 = prof_active_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (!terminal_norm_prefused) {
            launch_mhc_collapse(*q_, dev_H_, dev_pre_prev_, dev_x_in_, cur_tc, HC, D);
            if (hooks && hooks->got_taps && hooks->tap_pos_to_idx) {
                for (uint32_t i = 0; i < cur_tc; ++i) {
                    auto it = hooks->tap_pos_to_idx->find(cur_pos0 + (int32_t) i);
                    if (it == hooks->tap_pos_to_idx->end()) continue;
                    q_->memcpy((*hooks->got_taps)[(size_t) kTap7_Final].data() + it->second * D,
                               dev_x_in_ + (size_t) i * D, D * sizeof(float)).wait();
                }
            }
        }

        eval_logits_out.clear();
        if (!eval_local_pos.empty()) {
            const DevTensor* onw = find_dense("output_norm.weight");
            if (!onw) { err = "missing output_norm.weight"; return false; }
            const size_t n_ev = eval_local_pos.size();
            eval_logits_out.resize(n_ev * hp_.vocab_size);

            if (eval_is_identity) {
                const uint32_t mc = (uint32_t) n_ev;
                if (!terminal_norm_prefused) {
                    launch_rms_norm_rows(*q_, dev_x_in_, reinterpret_cast<const float*>(onw->ptr),
                                         dev_exp_x_, mc, D, hp_.rms_eps);
                }
                if (!dense_mm_ptr(t_output_weight_, dev_exp_x_, dev_logits_out_, mc, hp_.vocab_size, D,
                                  D, hp_.vocab_size, false, /*allow_xmx=*/false, err, "output.weight")) return false;
                const size_t lg_bytes = (size_t) mc * hp_.vocab_size * sizeof(float);
                if (mc <= 8u && h_pin_logits_ != nullptr) {
                    q_->memcpy(h_pin_logits_, dev_logits_out_, lg_bytes).wait();
                    std::memcpy(eval_logits_out.data(), h_pin_logits_, lg_bytes);
                } else {
                    q_->memcpy(eval_logits_out.data(), dev_logits_out_, lg_bytes).wait();
                }
            } else {
                std::vector<int32_t> local_idx(n_ev);
                for (size_t i = 0; i < n_ev; ++i) local_idx[i] = eval_local_pos[i];
                for (size_t e0 = 0; e0 < n_ev; e0 += kMicroT) {
                    const uint32_t mc = (uint32_t) (std::min<size_t>)(kMicroT, n_ev - e0);
                    pre_meta_ev_.wait();
                    std::memcpy(h_pin_pre_tids_, local_idx.data() + e0, mc * sizeof(int32_t));
                    pre_meta_ev_ = q_->memcpy(dev_exp_tok_ids_, h_pin_pre_tids_, mc * sizeof(int32_t));
                    launch_gather_rows(*q_, dev_x_in_, dev_exp_tok_ids_, dev_exp_x_, mc, D);
                    launch_rms_norm_rows(*q_, dev_exp_x_, reinterpret_cast<const float*>(onw->ptr),
                                         dev_exp_x_, mc, D, hp_.rms_eps);
                    if (!dense_mm("output.weight", dev_exp_x_, dev_logits_out_, mc, hp_.vocab_size, D,
                                  D, hp_.vocab_size, false, /*allow_xmx=*/false, err)) return false;
                    q_->memcpy(eval_logits_out.data() + e0 * hp_.vocab_size, dev_logits_out_,
                               (size_t) mc * hp_.vocab_size * sizeof(float)).wait();
                }
            }
        }
        if (prof_active_) {
            prof_lm_head_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lm0).count();
        }

        if (use_ds4_graph_chunk && eval_local_pos.empty()) {
            // Ensure all sub-graphs finished reading d_step_ctrl_ before a future chunk can overwrite it.
            q_->wait();
        }
        cur_seq_pos_ = pos0 + (int32_t) tc;
        return true;
    }

    /// Build deterministic per-expert L2 GPU/CPU static partition (invariant across tc=1 & tc<=6 -> 0-ULP lossless!).
    void build_l2_gpu_partition() {
        const size_t total = (size_t) meta_.n_layers * meta_.n_expert;
        l2_gpu_mask_.assign(total, 0u);
        l2_gpu_assigned_count_ = 0u;
        l2_cpu_assigned_count_ = 0u;
        std::vector<std::pair<int32_t, int32_t>> l2_ranked;
        l2_ranked.reserve(total);
        for (const auto& [l, e] : meta_.ranked) {
            if (arena_.locate_tier(l, e) == ExpertTier::L2) l2_ranked.emplace_back(l, e);
        }
        if (l2_ranked.empty()) return;
        const bool allow_gpu_split = !is_integrated_gpu_ && cfg_.l2_gpu_split_ratio > 0.0;
        const double ratio = allow_gpu_split ? (std::min)(1.0, (std::max)(0.0, cfg_.l2_gpu_split_ratio)) : 0.0;
        // Top-ranked L2 experts have highest hit rate & multi-token reuse (nt >= 2) -> best PCIe amortization on B70!
        const size_t n_gpu = (size_t) std::llround((double) l2_ranked.size() * ratio);
        for (size_t i = 0; i < n_gpu && i < l2_ranked.size(); ++i) {
            const auto [l, e] = l2_ranked[i];
            l2_gpu_mask_[(size_t) l * meta_.n_expert + (size_t) e] = 1u;
        }
        l2_gpu_assigned_count_ = (uint32_t) n_gpu;
        l2_cpu_assigned_count_ = (uint32_t) (l2_ranked.size() - n_gpu);
    }

    /// Parallel multi-threaded memcpy from RO-map L2 views into 4K-aligned Pinned USM staging slabs (DDR5 ~50+ GB/s).
    void parallel_copy_to_pinned(const uint8_t* const* srcs, uint8_t* const* dsts, size_t count, size_t nbytes) {
        if (count == 0u || nbytes == 0u) return;
        constexpr size_t kChunk = 65536u;  // 64 KiB parallel copy stripe
        const size_t chunks_per_item = (nbytes + kChunk - 1u) / kChunk;
        const size_t total_chunks = count * chunks_per_item;
        if (total_chunks <= 4u) {
            for (size_t i = 0; i < count; ++i) std::memcpy(dsts[i], srcs[i], nbytes);
            return;
        }
        cpu_pool_.parallel_for_range((int) total_chunks, [&](int c0, int c1) {
            for (int c = c0; c < c1; ++c) {
                const size_t idx = (size_t) c / chunks_per_item;
                const size_t blk = (size_t) c - idx * chunks_per_item;
                const size_t off = blk * kChunk;
                const size_t len = (std::min)(kChunk, nbytes - off);
                std::memcpy(dsts[idx] + off, srcs[idx] + off, len);
            }
        });
    }

    /// 3-tier CED Routed Expert execution (Phase DS-3.6: 4K-Pinned L3 DMA, Hybrid B70/Zen5 L2, Batched GPU L1/L2/L3).
    bool run_moe_layer_3tier(uint32_t L, uint32_t tc, const int32_t* h_rids,
                             const float* h_rwts, const float* dev_x_norm, const float* h_x_norm,
                             bool has_hooks, std::string& err) {
        const uint32_t D = hp_.d_model;
        const uint32_t d_ff = hp_.d_ff;
        const auto& lm = meta_.layers[L];
        const size_t gu_rb = own::cpu::traits::row_size(lm.gu_type, (int64_t) D);
        const size_t d_rb = own::cpu::traits::row_size(lm.d_type, (int64_t) d_ff);
        const size_t up_off = (size_t) d_ff * gu_rb;
        const size_t down_off = 2u * up_off;

        // ---- Fast path: Decode (tc == 1) & DSpark verify window (tc <= 6, max anchor + 5 drafts) ----
        // Strict deterministic reduction order:
        //   * Default (static L1): Shared -> L1 (asc) -> L2_GPU (asc) -> L3 (asc) -> L2_CPU (asc) (0-ULP OFF vs ON).
        //   * Track 1 (--l1-dynamic-promote 1): Tier-invariant ascending expert-ID slot reduction (0-ULP across ANY
        //     dynamic L1 promotion timing and OFF vs ON!).
        if (tc <= 6u) {
            int32_t filt_rids[64];
            float filt_rwts[64];
            const bool do_track4_filter =
                !has_hooks && ((cfg_.expert_used_override > 0u && cfg_.expert_used_override < hp_.expert_used) ||
                               (cfg_.expert_cum_mass > 0.0f && cfg_.expert_cum_mass < 1.0f));
            if (do_track4_filter && (size_t) tc * hp_.expert_used <= 64u) {
                filter_and_renorm_router_topk(L, tc, hp_.expert_used, h_rids, h_rwts, filt_rids, filt_rwts,
                                              cfg_.expert_used_override, cfg_.expert_cum_mass,
                                              cfg_.expert_adapt_start_layer, cfg_.expert_min_used);
                h_rids = filt_rids;
                h_rwts = filt_rwts;
            }

            struct SmallExpGroup {
                int32_t e = 0;
                uint8_t* l1_ptr = nullptr;
                int32_t tids[8]{};
                float twts[8]{};
                uint8_t slot_ks[8]{};
                uint32_t nt = 0;
            };
            const bool can_cpu_l2 = cfg_.enable_pcie_split && h_x_norm != nullptr &&
                                    archi_own::ds4_cpu::ds4_cpu_expert_type_supported(lm.gu_type) &&
                                    archi_own::ds4_cpu::ds4_cpu_expert_type_supported(lm.d_type);

            std::vector<SmallExpGroup> l1_groups;
            std::vector<SmallExpGroup> l2_gpu_groups;
            std::vector<SmallExpGroup> l2_cpu_groups;
            std::vector<SmallExpGroup> l3_groups;
            l1_groups.reserve((size_t) tc * hp_.expert_used);
            l2_gpu_groups.reserve((size_t) tc * hp_.expert_used);
            l2_cpu_groups.reserve((size_t) tc * hp_.expert_used);
            l3_groups.reserve((size_t) tc * hp_.expert_used);

            int16_t exp_bucket[512];  // 0=L1, 1=L2_GPU, 2=L2_CPU, 3=L3
            int16_t exp_slot[512];
            const uint32_t n_exp_cap = (hp_.n_expert <= 512u) ? hp_.n_expert : 512u;
            std::memset(exp_bucket, -1, n_exp_cap * sizeof(int16_t));

            // Precompute per-token ascending expert-ID rank for tier-invariant slot reduction (Track 1).
            Ds4TokKCounts tok_k_cnt{};
            int32_t tok_sorted_e[8][8]{};
            for (uint32_t t = 0; t < tc; ++t) {
                uint32_t cnt = 0u;
                for (uint32_t k = 0; k < hp_.expert_used; ++k) {
                    const int32_t e = h_rids[(size_t) t * hp_.expert_used + k];
                    if (e >= 0 && (uint32_t) e < n_exp_cap && cnt < 8u) {
                        tok_sorted_e[t][cnt++] = e;
                    }
                }
                for (uint32_t i = 1u; i < cnt; ++i) {
                    const int32_t key = tok_sorted_e[t][i];
                    uint32_t j = i;
                    while (j > 0u && tok_sorted_e[t][j - 1u] > key) {
                        tok_sorted_e[t][j] = tok_sorted_e[t][j - 1u];
                        --j;
                    }
                    tok_sorted_e[t][j] = key;
                }
                tok_k_cnt.n[t] = (uint8_t) cnt;
            }

            const bool record_accepted_only = defer_l1_hit_count_ && cfg_.enable_l1_dynamic_promote && (tc <= 8u) &&
                                              (pending_verify_rids_.size() >= (size_t) hp_.n_layers * 8u * 8u);
            for (uint32_t t = 0; t < tc; ++t) {
                for (uint32_t k = 0; k < hp_.expert_used; ++k) {
                    const int32_t e = h_rids[(size_t) t * hp_.expert_used + k];
                    const float w = h_rwts[(size_t) t * hp_.expert_used + k];
                    if (record_accepted_only && k < 8u) {
                        pending_verify_rids_[((size_t) L * 8u + (size_t) t) * 8u + (size_t) k] = e;
                    }
                    if (e < 0 || (uint32_t) e >= n_exp_cap) continue;
                    int16_t bkt = exp_bucket[e];
                    if (bkt < 0) {
                        const size_t ge_idx = (size_t) L * meta_.n_expert + (size_t) e;
                        uint8_t* l1p = (!l1_dev_ptrs_.empty()) ? l1_dev_ptrs_[ge_idx] : nullptr;
                        if (l1p != nullptr) {
                            bkt = 0;
                            exp_bucket[e] = 0;
                            exp_slot[e] = (int16_t) l1_groups.size();
                            SmallExpGroup g{};
                            g.e = e;
                            g.l1_ptr = l1p;
                            l1_groups.push_back(g);
                            if (cfg_.enable_l1_dynamic_promote && ge_idx < l1_slot_of_exp_.size()) {
                                const int32_t sid = l1_slot_of_exp_[ge_idx];
                                // CRITICAL: ALWAYS mark active-round protection (`last_round = l1_round_seq_`)
                                // even when hit-score counting is deferred to accepted-path commit, so Copy Engine
                                // dynamic promotion NEVER overwrites an L1 slot currently read by q_compute in this layer!
                                if (sid >= 0) {
                                    l1_slots_[(size_t) sid].last_round = l1_round_seq_;
                                    if (!record_accepted_only) {
                                        ++l1_slots_[(size_t) sid].session_hits;
                                    }
                                }
                                if (!record_accepted_only && ge_idx < exp_session_hits_.size()) {
                                    ++exp_session_hits_[ge_idx];
                                }
                            }
                        } else if (arena_.locate_tier((int32_t) L, e) == ExpertTier::L2) {
                            const bool to_gpu = !can_cpu_l2 ||
                                                (ge_idx < l2_gpu_mask_.size() && l2_gpu_mask_[ge_idx] != 0u);
                            if (to_gpu) {
                                bkt = 1;
                                exp_bucket[e] = 1;
                                exp_slot[e] = (int16_t) l2_gpu_groups.size();
                                SmallExpGroup g{};
                                g.e = e;
                                l2_gpu_groups.push_back(g);
                                if (cfg_.enable_l1_dynamic_promote && !record_accepted_only && ge_idx < exp_session_hits_.size()) {
                                    ++exp_session_hits_[ge_idx];
                                }
                            } else {
                                bkt = 2;
                                exp_bucket[e] = 2;
                                exp_slot[e] = (int16_t) l2_cpu_groups.size();
                                SmallExpGroup g{};
                                g.e = e;
                                l2_cpu_groups.push_back(g);
                            }
                        } else {
                            bkt = 3;
                            exp_bucket[e] = 3;
                            exp_slot[e] = (int16_t) l3_groups.size();
                            SmallExpGroup g{};
                            g.e = e;
                            l3_groups.push_back(g);
                            if (cfg_.enable_l1_dynamic_promote && !record_accepted_only && cfg_.l1_promote_from_l3 &&
                                ge_idx < exp_session_hits_.size()) {
                                ++exp_session_hits_[ge_idx];
                            }
                        }
                    }
                    SmallExpGroup& grp = (bkt == 0) ? l1_groups[(size_t) exp_slot[e]]
                                       : (bkt == 1) ? l2_gpu_groups[(size_t) exp_slot[e]]
                                       : (bkt == 2) ? l2_cpu_groups[(size_t) exp_slot[e]]
                                                    : l3_groups[(size_t) exp_slot[e]];
                    if (grp.nt < 8u) {
                        uint8_t sk = 0u;
                        for (uint32_t s = 0u; s < (uint32_t) tok_k_cnt.n[t]; ++s) {
                            if (tok_sorted_e[t][s] == e) { sk = (uint8_t) s; break; }
                        }
                        grp.tids[grp.nt] = (int32_t) t;
                        grp.twts[grp.nt] = w;
                        grp.slot_ks[grp.nt] = sk;
                        ++grp.nt;
                    }
                    if (bkt == 0) ++l1_hits_;
                    else if (bkt == 1 || bkt == 2) ++l2_hits_;
                    else ++l3_hits_;
                }
            }
            // Sort ALL tiers in ascending expert ID (= ascending LBA) order -> strict 0-ULP OFF vs ON determinism!
            auto by_exp_asc = [](const SmallExpGroup& a, const SmallExpGroup& b) { return a.e < b.e; };
            if (l1_groups.size() > 1u) std::sort(l1_groups.begin(), l1_groups.end(), by_exp_asc);
            if (l2_gpu_groups.size() > 1u) std::sort(l2_gpu_groups.begin(), l2_gpu_groups.end(), by_exp_asc);
            if (l2_cpu_groups.size() > 1u) std::sort(l2_cpu_groups.begin(), l2_cpu_groups.end(), by_exp_asc);
            if (l3_groups.size() > 1u) std::sort(l3_groups.begin(), l3_groups.end(), by_exp_asc);

            if (prof_active_) {
                auto rec_nt = [&](const std::vector<SmallExpGroup>& gs) {
                    for (const auto& g : gs) {
                        if (g.nt >= 1u) {
                            const size_t bi = (g.nt >= 6u) ? 5u : (size_t) (g.nt - 1u);
                            ++prof_moe_nt_hist_[bi];
                        }
                    }
                };
                rec_nt(l1_groups);
                rec_nt(l2_gpu_groups);
                rec_nt(l2_cpu_groups);
                rec_nt(l3_groups);
            }

            // Fallback per-expert helper (only used for non-standard types outside DS4's 7 quantized formats).
            auto run_gpu_small_fallback = [&](const uint8_t* dev_blob, const SmallExpGroup& g,
                                              sycl::event* out_last_ev) {
                const uint8_t* wg = dev_blob;
                const uint8_t* wu = dev_blob + up_off;
                const uint8_t* wd = dev_blob + down_off;
                if (g.nt == 1u) {
                    const uint32_t tid = (uint32_t) g.tids[0];
                    const float* xin = dev_x_norm + (size_t) tid * D;
                    launch_ds4_matmul(*q_, wg, gu_rb, lm.gu_type, xin, dev_exp_gate_, 1u, d_ff, D, D, d_ff, false, nullptr, false);
                    launch_ds4_matmul(*q_, wu, gu_rb, lm.gu_type, xin, dev_exp_up_, 1u, d_ff, D, D, d_ff, false, nullptr, false);
                    launch_swiglu_asym(*q_, dev_exp_gate_, dev_exp_up_, dev_exp_gate_, d_ff, hp_.swiglu_clamp);
                    launch_ds4_matmul(*q_, wd, d_rb, lm.d_type, dev_exp_gate_, dev_exp_out_, 1u, D, d_ff, d_ff, D, false, nullptr, false);
                    launch_add_inplace(*q_, dev_sub_out_ + (size_t) tid * D, dev_exp_out_, D, g.twts[0], out_last_ev);
                } else {
                    pre_meta_ev_.wait();
                    std::memcpy(h_pin_pre_tids_, g.tids, g.nt * sizeof(int32_t));
                    std::memcpy(h_pin_pre_twts_, g.twts, g.nt * sizeof(float));
                    q_->memcpy(dev_exp_tok_ids_, h_pin_pre_tids_, g.nt * sizeof(int32_t));
                    pre_meta_ev_ = q_->memcpy(dev_exp_tok_wts_, h_pin_pre_twts_, g.nt * sizeof(float));
                    launch_gather_rows(*q_, dev_x_norm, dev_exp_tok_ids_, dev_exp_x_, g.nt, D);
                    launch_ds4_matmul(*q_, wg, gu_rb, lm.gu_type, dev_exp_x_, dev_exp_gate_, g.nt, d_ff, D, D, d_ff, false, nullptr, false);
                    launch_ds4_matmul(*q_, wu, gu_rb, lm.gu_type, dev_exp_x_, dev_exp_up_, g.nt, d_ff, D, D, d_ff, false, nullptr, false);
                    launch_swiglu_asym(*q_, dev_exp_gate_, dev_exp_up_, dev_exp_gate_, (size_t) g.nt * d_ff, hp_.swiglu_clamp);
                    launch_ds4_matmul(*q_, wd, d_rb, lm.d_type, dev_exp_gate_, dev_exp_out_, g.nt, D, d_ff, d_ff, D, false, nullptr, false);
                    launch_scatter_add_weighted(*q_, dev_exp_out_, dev_exp_tok_ids_, dev_exp_tok_wts_, dev_sub_out_, g.nt, D, out_last_ev);
                }
            };

            const bool can_batch = ds4_batched_expert_types_supported(lm.gu_type, lm.d_type, D, d_ff);
            const uint32_t slot_max_k = (std::max)(8u, hp_.expert_used);
            const bool use_slot_reduce = cfg_.enable_l1_dynamic_promote && can_batch && l2_cpu_groups.empty() &&
                                         dev_slot_out_ != nullptr && dev_slot_wts_ != nullptr;
            auto launch_small_batch = [&](const SmallExpGroup* groups, const uint8_t* const* blobs, size_t n_grp,
                                          sycl::event* out_last_ev = nullptr) {
                if (n_grp == 0u) return;
                if (!can_batch) {
                    for (size_t i = 0; i < n_grp; ++i) {
                        run_gpu_small_fallback(blobs[i], groups[i], (i + 1u == n_grp) ? out_last_ev : nullptr);
                    }
                    return;
                }
                size_t pos = 0u;
                while (pos < n_grp) {
                    const uint32_t rslot = task_ring_cursor_ % kTaskRingSlots;
                    ++task_ring_cursor_;
                    task_ring_ev_[rslot].wait();
                    Ds4ExpertTaskDesc* h_dst = h_pin_task_ring_ + (size_t) rslot * kMaxBatchTasks;
                    Ds4ExpertTaskDesc* d_dst = dev_task_ring_ + (size_t) rslot * kMaxBatchTasks;
                    uint32_t n_tasks = 0u;
                    uint32_t hit_cursor = 0u;
                    uint32_t max_nt = 0u;
                    while (pos < n_grp && n_tasks < kMaxBatchTasks &&
                           hit_cursor + groups[pos].nt <= kMaxBatchHits) {
                        const auto& g = groups[pos];
                        Ds4ExpertTaskDesc& td = h_dst[n_tasks];
                        td.blob = blobs[pos];
                        td.nt = g.nt;
                        td.out_slot_base = hit_cursor;
                        for (uint32_t c = 0; c < g.nt; ++c) {
                            td.tids[c] = g.tids[c];
                            td.twts[c] = g.twts[c];
                            td.slot_k[c] = g.slot_ks[c];
                        }
                        if (g.nt > max_nt) max_nt = g.nt;
                        hit_cursor += g.nt;
                        ++n_tasks;
                        ++pos;
                    }
                    task_ring_ev_[rslot] = q_->memcpy(d_dst, h_dst, (size_t) n_tasks * sizeof(Ds4ExpertTaskDesc));
                    if (use_slot_reduce) {
                        launch_batched_experts_to_slots_f32(*q_, d_dst, n_tasks, max_nt, tc, slot_max_k, dev_x_norm,
                                                            dev_batched_act_, dev_batched_out_, dev_slot_out_,
                                                            dev_slot_wts_, D, d_ff, lm.gu_type, gu_rb, up_off,
                                                            lm.d_type, d_rb, down_off, hp_.swiglu_clamp,
                                                            (pos >= n_grp) ? out_last_ev : nullptr,
                                                            cfg_.enable_ds4_moe_opt);
                    } else {
                        launch_batched_experts_f32(*q_, d_dst, n_tasks, max_nt, tc, dev_x_norm,
                                                   dev_batched_act_, dev_batched_out_, dev_sub_out_,
                                                   D, d_ff, lm.gu_type, gu_rb, up_off, lm.d_type, d_rb, down_off,
                                                   hp_.swiglu_clamp, (pos >= n_grp) ? out_last_ev : nullptr,
                                                   cfg_.enable_ds4_moe_opt);
                    }
                }
            };

            const size_t bank_cap = (size_t) kL3BankSlots;
            const bool use_dual_q = cfg_.enable_dual_queue_dma && (q_copy_ != nullptr);
            sycl::queue* q_dma = use_dual_q ? q_copy_.get() : q_.get();

            // Phase XT-7A.1: Fair per-layer / rotating per-round promotion budget & priority ordering.
            const bool has_promote_cap =
                (cfg_.l1_max_promotes_per_round > 0u) || (cfg_.l1_max_promotes_per_layer > 0u);
            uint32_t layer_promote_budget = 0xFFFFFFFFu;
            uint32_t layer_l1_promotions = 0u;
            std::vector<int32_t> layer_promote_allow;
            if (cfg_.enable_l1_dynamic_promote && !l1_slots_.empty() && use_dual_q && has_promote_cap) {
                layer_promote_budget = archi_own::ds4_l1_policy::compute_layer_promote_budget(
                    L, hp_.n_layers, l1_round_seq_, round_l1_promotions_,
                    cfg_.l1_max_promotes_per_round, cfg_.l1_max_promotes_per_layer);
                const uint32_t eff_prom_hits = archi_own::ds4_l1_policy::effective_promote_hits(
                    cfg_.l1_promote_hits, l1_gear_demoted_);
                if (layer_promote_budget > 0u) {
                    std::vector<archi_own::ds4_l1_policy::PromoteCandidate> cands;
                    cands.reserve(l2_gpu_groups.size() + (cfg_.l1_promote_from_l3 ? l3_groups.size() : 0u));
                    for (const auto& g : l2_gpu_groups) {
                        const size_t ge = (size_t) L * meta_.n_expert + (size_t) g.e;
                        if (ge < exp_session_hits_.size() && exp_session_hits_[ge] >= eff_prom_hits &&
                            ge < l1_dev_ptrs_.size() && l1_dev_ptrs_[ge] == nullptr) {
                            cands.push_back({g.e, exp_session_hits_[ge], false});
                        }
                    }
                    if (cfg_.l1_promote_from_l3) {
                        for (const auto& g : l3_groups) {
                            const size_t ge = (size_t) L * meta_.n_expert + (size_t) g.e;
                            if (ge < exp_session_hits_.size() && exp_session_hits_[ge] >= eff_prom_hits &&
                                ge < l1_dev_ptrs_.size() && l1_dev_ptrs_[ge] == nullptr) {
                                cands.push_back({g.e, exp_session_hits_[ge], true});
                            }
                        }
                    }
                    layer_promote_allow = archi_own::ds4_l1_policy::select_top_candidates_for_layer(
                        std::move(cands), layer_promote_budget);
                }
            }

            // Phase XT-6 Track 1 + XT-7A.1: Zero-extra-PCIe dynamic L1 promotion target allocator (0 B D2H writeback!).
            auto try_promote_target_on_dma = [&](int32_t eid, bool from_l3) -> uint8_t* {
                if (!cfg_.enable_l1_dynamic_promote || l1_slots_.empty() || !use_dual_q) return nullptr;
                if (from_l3 && !cfg_.l1_promote_from_l3) return nullptr;
                if (has_promote_cap) {
                    if (layer_l1_promotions >= layer_promote_budget) return nullptr;
                    if (cfg_.l1_max_promotes_per_round > 0u &&
                        round_l1_promotions_ >= cfg_.l1_max_promotes_per_round) {
                        return nullptr;
                    }
                    if (std::find(layer_promote_allow.begin(), layer_promote_allow.end(), eid) ==
                        layer_promote_allow.end()) {
                        return nullptr;
                    }
                }
                const size_t ge = (size_t) L * meta_.n_expert + (size_t) eid;
                const uint32_t eff_prom_hits_dma = archi_own::ds4_l1_policy::effective_promote_hits(
                    cfg_.l1_promote_hits, l1_gear_demoted_);
                if (ge >= exp_session_hits_.size() || exp_session_hits_[ge] < eff_prom_hits_dma) return nullptr;
                if (ge >= l1_dev_ptrs_.size() || l1_dev_ptrs_[ge] != nullptr) return nullptr;
                const int32_t vsid = pick_l1_victim_slot(L, exp_session_hits_[ge]);
                if (vsid < 0) return nullptr;
                L1SlotMeta& vs = l1_slots_[(size_t) vsid];
                const size_t old_ge = (size_t) vs.layer * meta_.n_expert + (size_t) vs.expert;
                if (old_ge < l1_dev_ptrs_.size()) l1_dev_ptrs_[old_ge] = nullptr;
                if (old_ge < l1_slot_of_exp_.size()) l1_slot_of_exp_[old_ge] = -1;
                const ExpertTier bt = arena_.dynamic_demote_from_l1(vs.layer, vs.expert);
                if (bt == ExpertTier::L2 && cfg_.l2_gpu_split_ratio >= 1.0 && old_ge < l2_gpu_mask_.size()) {
                    l2_gpu_mask_[old_ge] = 1u;
                }
                vs.layer = (int32_t) L;
                vs.expert = eid;
                vs.last_round = l1_round_seq_;
                vs.last_promoted_round = l1_round_seq_;
                vs.session_hits = exp_session_hits_[ge];
                vs.pinned_core = false;
                l1_dev_ptrs_[ge] = vs.dev_ptr;
                l1_slot_of_exp_[ge] = vsid;
                arena_.dynamic_promote_to_l1((int32_t) L, eid, (uint32_t) vsid);
                l1_dirty_ = true;
                ++layer_l1_promotions;
                ++round_l1_promotions_;
                ++l1_promotions_;
                return vs.dev_ptr;
            };

            // Helper: wait for Copy Engine H2D completion on stage `s` (no h.depends_on -> Level Zero safe!).
            auto wait_stage_h2d_ready = [&](uint32_t s) {
                if (!use_dual_q) return;
                bool already_done = false;
                try {
                    already_done = (stage_copy_ev_[s].get_info<sycl::info::event::command_execution_status>() ==
                                    sycl::info::event_command_status::complete);
                } catch (...) {}
                if (already_done) {
                    if (prof_active_) ++dma_h2d_overlapped_banks_;
                } else {
                    const auto tw0 = prof_active_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    stage_copy_ev_[s].wait();
                    if (prof_active_) {
                        const double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
                        dma_h2d_wait_ms_ += wms;
                        if (wms < 0.05) ++dma_h2d_overlapped_banks_;
                    }
                }
            };

            // Helper: issue async H2D DMA from `host_ptrs[0..nb-1]` into next VRAM stage (or direct L1 slot override!).
            auto issue_h2d_bank = [&](const uint8_t* const* host_ptrs, size_t nb, sycl::event* host_pin_ev,
                                      uint32_t& out_stage, const uint8_t* out_stage_blobs[kL3BankSlots],
                                      std::vector<Ds4ArenaSource::L2View>* pin_views = nullptr,
                                      uint8_t* const* dst_overrides = nullptr) {
                out_stage = dev_stage_cursor_ % kDevStageBanks;
                ++dev_stage_cursor_;
                if (use_dual_q) {
                    stage_compute_done_ev_[out_stage].wait();
                }
                if (!stage_l2_views_[out_stage].empty()) {
                    stage_copy_ev_[out_stage].wait();
                    stage_l2_views_[out_stage].clear();
                }
                if (pin_views != nullptr && !pin_views->empty()) {
                    stage_l2_views_[out_stage] = std::move(*pin_views);
                }
                uint8_t* stage_base = dev_exp_stage_buf_[out_stage];
                sycl::event last_dma{};
                for (size_t k = 0; k < nb; ++k) {
                    uint8_t* dst = (dst_overrides != nullptr && dst_overrides[k] != nullptr)
                                       ? dst_overrides[k]
                                       : (stage_base + k * max_expert_stride_);
                    out_stage_blobs[k] = dst;
                    last_dma = q_dma->memcpy(dst, host_ptrs[k], lm.blob_bytes);
                }
                if (host_pin_ev != nullptr) *host_pin_ev = last_dma;
                stage_copy_ev_[out_stage] = last_dma;
                if (prof_active_) {
                    ++dma_h2d_banks_;
                    dma_h2d_bytes_ += (uint64_t) nb * (uint64_t) lm.blob_bytes;
                }
            };

            // Phase XT-4 Step 3: Zero-copy Direct Pinned Host USM L2-GPU bank issuer!
            // Experts resident in Direct Pinned USM skip `parallel_copy_to_pinned` completely (0 B CPU copy!)
            // and stream straight from L2 USM -> B70 VRAM stage via `q_copy_->memcpy`. RO-map or Stage-1
            // demoted experts transparently use a staging slot in `l2_pin_slabs_`.
            auto issue_l2_gpu_bank_zero_copy = [&](const std::vector<SmallExpGroup>& grps, size_t start_i, size_t nb,
                                                   uint32_t& out_stage,
                                                   const uint8_t* out_stage_blobs[kL3BankSlots]) -> bool {
                std::vector<Ds4ArenaSource::L2View> direct_views;
                std::vector<Ds4ArenaSource::L2View> ro_views;
                direct_views.reserve(nb);
                const uint8_t* hptrs[kL3BankSlots]{};
                const uint8_t* cp_srcs[kL3BankSlots]{};
                uint8_t* cp_dsts[kL3BankSlots]{};
                size_t n_cp = 0u;
                bool used_pbank = false;
                uint32_t pbank = 0u;
                size_t pbase = 0u;

                auto ensure_pbank = [&]() {
                    if (!used_pbank) {
                        pbank = l2_pin_cursor_ % kL2PinBanks;
                        ++l2_pin_cursor_;
                        l2_pin_dma_ev_[pbank].wait();
                        pbase = (size_t) pbank * bank_cap;
                        used_pbank = true;
                    }
                };

                for (size_t k = 0; k < nb; ++k) {
                    auto view = arena_.acquire_l2_view((int32_t) L, grps[start_i + k].e);
                    if (view && view.is_direct_pinned()) {
                        hptrs[k] = view.data();
                        direct_views.push_back(std::move(view));
                    } else if (view) {
                        ensure_pbank();
                        uint8_t* pin_dst = l2_pin_slabs_[pbase + k];
                        cp_srcs[n_cp] = view.data();
                        cp_dsts[n_cp] = pin_dst;
                        ++n_cp;
                        hptrs[k] = pin_dst;
                        ro_views.push_back(std::move(view));
                    } else {
                        ensure_pbank();
                        uint8_t* pin_dst = l2_pin_slabs_[pbase + k];
                        if (!arena_.read_expert_host((int32_t) L, grps[start_i + k].e, pin_dst)) {
                            err = "Ds4Engine: L2-GPU->L3 fallback failed";
                            return false;
                        }
                        hptrs[k] = pin_dst;
                    }
                }
                if (n_cp > 0u) {
                    parallel_copy_to_pinned(cp_srcs, cp_dsts, n_cp, lm.blob_bytes);
                    ro_views.clear();
                }
                uint8_t* dst_ovr[kL3BankSlots]{};
                if (cfg_.enable_l1_dynamic_promote) {
                    for (size_t k = 0; k < nb; ++k) {
                        dst_ovr[k] = try_promote_target_on_dma(grps[start_i + k].e, /*from_l3=*/false);
                    }
                }
                issue_h2d_bank(hptrs, nb, used_pbank ? &l2_pin_dma_ev_[pbank] : nullptr,
                               out_stage, out_stage_blobs, &direct_views,
                               cfg_.enable_l1_dynamic_promote ? dst_ovr : nullptr);
                return true;
            };

            auto submit_l2_gpu_groups = [&](const std::vector<SmallExpGroup>& grps) -> bool {
                if (grps.empty()) return true;
                struct PendingL2Bank {
                    size_t start_i = 0;
                    size_t nb = 0;
                    uint32_t stage = 0;
                    const uint8_t* blobs[kL3BankSlots]{};
                };
                constexpr size_t kLookahead = 2u;  // overlap up to 2 banks ahead on q_copy_ within 4 VRAM stages
                PendingL2Bank ring[kLookahead];
                size_t head = 0u, tail = 0u, next_i = 0u;
                auto push_next = [&]() -> bool {
                    if (next_i >= grps.size() || (tail - head) >= kLookahead) return true;
                    PendingL2Bank& b = ring[tail % kLookahead];
                    b.start_i = next_i;
                    b.nb = (std::min)(bank_cap, grps.size() - next_i);
                    if (!issue_l2_gpu_bank_zero_copy(grps, b.start_i, b.nb, b.stage, b.blobs)) return false;
                    next_i += b.nb;
                    ++tail;
                    return true;
                };
                while ((tail - head) < kLookahead && next_i < grps.size()) {
                    if (!push_next()) return false;
                }
                while (head < tail) {
                    const PendingL2Bank& cur = ring[head % kLookahead];
                    wait_stage_h2d_ready(cur.stage);
                    launch_small_batch(grps.data() + cur.start_i, cur.blobs, cur.nb, &stage_compute_done_ev_[cur.stage]);
                    ++head;
                    if (!push_next()) return false;
                }
                return true;
            };

            // 1. Submit Bank-0 L3 Dual-NVMe prefetch FIRST so NVMe latency overlaps Shared + L1 + L2-GPU + L2-CPU!
            const size_t first_l3_nb = (std::min)(l3_groups.size(), bank_cap);
            uint64_t l3_ticket = 0;
            uint32_t first_bank = 0u;
            std::vector<ReadReq> l3_reqs;
            auto submit_l3_bank = [&](size_t start_idx, size_t count, uint32_t& out_bank, uint64_t& out_ticket) -> bool {
                out_bank = l3_bank_cursor_ % kL3HostBanks;
                ++l3_bank_cursor_;
                l3_bank_dma_ev_[out_bank].wait();  // ensure prior layer's H2D from this Pinned bank finished
                l3_reqs.clear();
                l3_reqs.reserve(count);
                const size_t slab_base = (size_t) out_bank * bank_cap;
                for (size_t i = 0; i < count; ++i) {
                    const int32_t eid = l3_groups[start_idx + i].e;
                    ReadReq rq{};
                    rq.file_offset = meta_.expert_offset((int32_t) L, eid);
                    rq.stride_bytes = lm.stride_bytes;
                    rq.blob_bytes = lm.blob_bytes;
                    rq.dst = l3_host_slabs_[slab_base + i];
                    rq.layer = (int32_t) L;
                    rq.expert = eid;
                    l3_reqs.push_back(rq);
                }
                out_ticket = arena_.l3_reader().submit_prefetch(l3_reqs.data(), l3_reqs.size());
                return out_ticket != 0u;
            };

            // Phase XT-5: L3 NVMe ring (x2) + H2D stage ring (x2). Host Pinned banks in flight <= NVMe + stage lookahead.
            constexpr size_t kL3NvmeLookahead = 2u;
            constexpr size_t kL3StageLookahead = 2u;
            static_assert(kL3NvmeLookahead + kL3StageLookahead <= kL3HostBanks,
                          "L3 NVMe + H2D stage lookahead must fit in the Pinned host bank ring");
            struct L3NvmeEntry {
                size_t start_i = 0;
                size_t nb = 0;
                uint32_t host_bank = 0;
                uint64_t ticket = 0;
            };
            struct L3StageEntry {
                size_t start_i = 0;
                size_t nb = 0;
                uint32_t stage = 0;
                const uint8_t* blobs[kL3BankSlots]{};
            };
            L3NvmeEntry l3_nvme_ring[kL3NvmeLookahead];
            L3StageEntry l3_stage_ring[kL3StageLookahead];
            size_t l3_nvme_head = 0u, l3_nvme_tail = 0u, l3_next_i = 0u;
            size_t l3_stage_head = 0u, l3_stage_tail = 0u;

            // Submit the next un-submitted L3 bank to the dual-NVMe queue (no-op when ring full / nothing left).
            auto submit_next_l3_nvme = [&]() -> bool {
                if (l3_next_i >= l3_groups.size() || (l3_nvme_tail - l3_nvme_head) >= kL3NvmeLookahead) return true;
                L3NvmeEntry& e = l3_nvme_ring[l3_nvme_tail % kL3NvmeLookahead];
                e.start_i = l3_next_i;
                e.nb = (std::min)(bank_cap, l3_groups.size() - l3_next_i);
                if (!submit_l3_bank(e.start_i, e.nb, e.host_bank, e.ticket)) {
                    err = "Ds4Engine: L3 DualNvme submit_prefetch failed at L" + std::to_string(L);
                    return false;
                }
                l3_next_i += e.nb;
                ++l3_nvme_tail;
                return true;
            };
            // Error exit: reap every still-outstanding NVMe ticket so none leaks, then report failure.
            auto abort_l3 = [&]() -> bool {
                while (l3_nvme_head < l3_nvme_tail) {
                    (void) arena_.l3_reader().await_prefetch(l3_nvme_ring[l3_nvme_head % kL3NvmeLookahead].ticket);
                    ++l3_nvme_head;
                }
                return false;
            };
            if (use_dual_q) {
                // Banks 0 and 1 are fetched in parallel behind Shared + L1 + L2-GPU compute.
                while ((l3_nvme_tail - l3_nvme_head) < kL3NvmeLookahead && l3_next_i < l3_groups.size()) {
                    if (!submit_next_l3_nvme()) return abort_l3();
                }
            } else if (first_l3_nb > 0u) {
                if (!submit_l3_bank(0u, first_l3_nb, first_bank, l3_ticket)) {
                    err = "Ds4Engine: L3 DualNvme submit_prefetch failed at L" + std::to_string(L);
                    return false;
                }
            }

            // 2. Phase XT-4 Step 3 (CRITICAL OVERLAP): GPU `q_` is ALREADY executing Shared Expert right now!
            //    Immediately prime up to 2 L2-GPU zero-copy H2D DMA banks on `q_copy_` BEFORE launching L1 on `q_`,
            //    maximizing overlap of PCIe H2D DMA behind Shared Expert + L1 GPU compute + (split<1) L2-CPU!
            struct PrimedL2Bank {
                size_t start_i = 0;
                size_t nb = 0;
                uint32_t stage = 0;
                const uint8_t* blobs[kL3BankSlots]{};
            };
            constexpr size_t kL2PrimeCap = 2u;  // safe with kDevStageBanks == 4 (leaves 2 free stages for next bank + L3)
            PrimedL2Bank l2_ring[kL2PrimeCap];
            static_assert(kL2PrimeCap + kL3StageLookahead <= kDevStageBanks,
                          "L2 prime ring + L3 H2D stage ring must fit in the VRAM stage banks");
            size_t l2_head = 0u, l2_tail = 0u, l2_next_i = 0u;

            // Advance NVMe-complete L3 banks into q_copy_ H2D (stage ring). Never stalls q_ submission unless
            // `block_if_empty` and no L3 bank is staged yet (then it waits for the head NVMe ticket).
            auto try_advance_l3_pipeline = [&](bool block_if_empty) -> bool {
                if (!use_dual_q) return true;
                while (l3_nvme_head < l3_nvme_tail &&
                       ((l2_tail - l2_head) + (l3_stage_tail - l3_stage_head)) < (size_t) kDevStageBanks &&
                       (l3_stage_tail - l3_stage_head) < kL3StageLookahead) {
                    const L3NvmeEntry nv = l3_nvme_ring[l3_nvme_head % kL3NvmeLookahead];
                    if (!arena_.l3_reader().is_prefetch_ready(nv.ticket)) {
                        if (!(block_if_empty && l3_stage_head == l3_stage_tail)) break;
                    }
                    {
                        const auto t_nv0 = prof_active_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                        if (!arena_.l3_reader().await_prefetch(nv.ticket)) {
                            err = "Ds4Engine: L3 DualNvme await_prefetch failed at L" + std::to_string(L);
                            ++l3_nvme_head;
                            return abort_l3();
                        }
                        if (prof_active_) {
                            prof_l3_nvme_wait_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_nv0).count();
                        }
                    }
                    ++l3_nvme_head;
                    const uint8_t* hptrs[kL3BankSlots];
                    uint8_t* dst_ovr[kL3BankSlots]{};
                    for (size_t i = 0; i < nv.nb; ++i) {
                        hptrs[i] = l3_host_slabs_[(size_t) nv.host_bank * bank_cap + i];
                        if (cfg_.enable_l1_dynamic_promote && cfg_.l1_promote_from_l3) {
                            dst_ovr[i] = try_promote_target_on_dma(l3_groups[nv.start_i + i].e, /*from_l3=*/true);
                        }
                    }
                    L3StageEntry& se = l3_stage_ring[l3_stage_tail % kL3StageLookahead];
                    se.start_i = nv.start_i;
                    se.nb = nv.nb;
                    issue_h2d_bank(hptrs, nv.nb, &l3_bank_dma_ev_[nv.host_bank], se.stage, se.blobs, nullptr,
                                   (cfg_.enable_l1_dynamic_promote && cfg_.l1_promote_from_l3) ? dst_ovr : nullptr);
                    ++l3_stage_tail;
                    if (!submit_next_l3_nvme()) return abort_l3();  // refill NVMe queue after dma event is recorded
                }
                return true;
            };
            if (!l2_gpu_groups.empty() && use_dual_q) {
                const auto t_l2g0 = prof_active_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                while ((l2_tail - l2_head) < kL2PrimeCap && l2_next_i < l2_gpu_groups.size()) {
                    PrimedL2Bank& b = l2_ring[l2_tail % kL2PrimeCap];
                    b.start_i = l2_next_i;
                    b.nb = (std::min)(bank_cap, l2_gpu_groups.size() - l2_next_i);
                    if (!issue_l2_gpu_bank_zero_copy(l2_gpu_groups, b.start_i, b.nb, b.stage, b.blobs)) return abort_l3();
                    l2_next_i += b.nb;
                    ++l2_tail;
                }
                if (prof_active_) {
                    prof_l2_gpu_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_l2g0).count();
                }
            }

            // 3. Launch ALL L1 VRAM experts asynchronously in 1 batched 3-kernel submission on `q_`
            //    (strictly right after Shared Expert on in-order `q_`, while `q_copy_` streams L2-GPU Bank 0..1!).
            const auto t_l1s0 = prof_active_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (!l1_groups.empty()) {
                const uint8_t* l1_blobs[64];
                const size_t n1 = l1_groups.size();
                if (n1 <= 64u) {
                    for (size_t i = 0; i < n1; ++i) l1_blobs[i] = l1_groups[i].l1_ptr;
                    launch_small_batch(l1_groups.data(), l1_blobs, n1);
                } else {
                    std::vector<const uint8_t*> tmp_b(n1);
                    for (size_t i = 0; i < n1; ++i) tmp_b[i] = l1_groups[i].l1_ptr;
                    launch_small_batch(l1_groups.data(), tmp_b.data(), n1);
                }
            }
            if (prof_active_) {
                prof_l1_submit_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_l1s0).count();
            }

            if (!l2_gpu_groups.empty() && !use_dual_q) {
                const auto t_l2g0 = prof_active_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (!submit_l2_gpu_groups(l2_gpu_groups)) return false;
                if (prof_active_) {
                    prof_l2_gpu_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_l2g0).count();
                }
            }

            // 4. Simultaneously while GPU runs L1 + L2-GPU AND NVMe streams L3, run L2-CPU partition on Zen 5 AVX-512!
            const auto t_l2c0 = prof_active_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            bool has_cpu_acc = false;
            uint32_t cpu_acc_slot = 0u;
            std::vector<SmallExpGroup> l2_fallback_gpu;
            if (!l2_cpu_groups.empty()) {
                const size_t x_blk = D / 256u;
                const size_t g_blk = d_ff / 256u;
                if (l2_x_q8k_.size() < (size_t) tc * x_blk) l2_x_q8k_.resize((size_t) tc * x_blk);
                for (uint32_t t = 0; t < tc; ++t) {
                    own::cpu::traits::from_float(own::cpu::traits::ty::Q8_K,
                                                 h_x_norm + (size_t) t * D,
                                                 l2_x_q8k_.data() + (size_t) t * x_blk, (int64_t) D);
                }
                cpu_acc_slot = cpu_acc_cursor_ % kCpuAccRingSlots;
                ++cpu_acc_cursor_;
                cpu_acc_ev_[cpu_acc_slot].wait();
                float* cpu_acc_ptr = h_pin_cpu_acc_ + (size_t) cpu_acc_slot * 8u * D;
                std::memset(cpu_acc_ptr, 0, (size_t) tc * D * sizeof(float));

                struct L2BatchItem {
                    const SmallExpGroup* grp = nullptr;
                    const uint8_t* blob = nullptr;
                    uint32_t hit_base = 0;
                    int nt = 0;
                    const own::iq_ggml::block_q8_K* a0[8]{};
                    float* gp[8]{};
                    const own::iq_ggml::block_q8_K* a1[8]{};
                    float* op[8]{};
                };
                std::vector<Ds4ArenaSource::L2View> views;
                std::vector<L2BatchItem> items;
                views.reserve(l2_cpu_groups.size());
                items.reserve(l2_cpu_groups.size());
                uint32_t total_hits = 0u;
                for (const auto& grp : l2_cpu_groups) {
                    auto view = arena_.acquire_l2_view((int32_t) L, grp.e);
                    if (!view) {
                        l2_fallback_gpu.push_back(grp);
                        continue;
                    }
                    L2BatchItem it{};
                    it.grp = &grp;
                    it.blob = view.data();
                    it.hit_base = total_hits;
                    it.nt = (int) grp.nt;
                    total_hits += grp.nt;
                    views.push_back(std::move(view));
                    items.push_back(it);
                }
                if (!items.empty()) {
                    has_cpu_acc = true;
                    if (l2_g_buf_.size() < (size_t) total_hits * d_ff) l2_g_buf_.resize((size_t) total_hits * d_ff);
                    if (l2_o_buf_.size() < (size_t) total_hits * D) l2_o_buf_.resize((size_t) total_hits * D);
                    if (l2_g_q8k_.size() < (size_t) total_hits * g_blk) l2_g_q8k_.resize((size_t) total_hits * g_blk);
                    for (auto& it : items) {
                        for (int i = 0; i < it.nt; ++i) {
                            const size_t hidx = (size_t) it.hit_base + (size_t) i;
                            it.a0[i] = l2_x_q8k_.data() + (size_t) it.grp->tids[i] * x_blk;
                            it.gp[i] = l2_g_buf_.data() + hidx * d_ff;
                            it.a1[i] = l2_g_q8k_.data() + hidx * g_blk;
                            it.op[i] = l2_o_buf_.data() + hidx * D;
                        }
                    }
                    const int n_items = (int) items.size();
                    cpu_pool_.parallel_for_range(n_items * (int) d_ff, [&](int flat0, int flat1) {
                        int p = flat0;
                        while (p < flat1) {
                            const int j = p / (int) d_ff;
                            const int r0 = p - j * (int) d_ff;
                            const int rem = (int) d_ff - r0;
                            const int take = (std::min)(rem, flat1 - p);
                            const auto& it = items[(size_t) j];
                            archi_own::ds4_cpu::ds4_mixed_gu_rows(lm.gu_type, it.blob, it.blob + up_off, gu_rb, (int) D,
                                                                  it.a0, it.nt, it.gp, r0, r0 + take, hp_.swiglu_clamp);
                            p += take;
                        }
                    });
                    if (total_hits >= 4u) {
                        cpu_pool_.parallel_for_range((int) total_hits, [&](int h0, int h1) {
                            for (int h = h0; h < h1; ++h) {
                                own::cpu::traits::from_float(own::cpu::traits::ty::Q8_K,
                                                             l2_g_buf_.data() + (size_t) h * d_ff,
                                                             l2_g_q8k_.data() + (size_t) h * g_blk, (int64_t) d_ff);
                            }
                        });
                    } else {
                        for (uint32_t h = 0; h < total_hits; ++h) {
                            own::cpu::traits::from_float(own::cpu::traits::ty::Q8_K,
                                                         l2_g_buf_.data() + (size_t) h * d_ff,
                                                         l2_g_q8k_.data() + (size_t) h * g_blk, (int64_t) d_ff);
                        }
                    }
                    cpu_pool_.parallel_for_range(n_items * (int) D, [&](int flat0, int flat1) {
                        int p = flat0;
                        while (p < flat1) {
                            const int j = p / (int) D;
                            const int r0 = p - j * (int) D;
                            const int rem = (int) D - r0;
                            const int take = (std::min)(rem, flat1 - p);
                            const auto& it = items[(size_t) j];
                            archi_own::ds4_cpu::ds4_mixed_dot_rows(lm.d_type, it.blob + down_off, d_rb, (int) d_ff,
                                                                   it.a1, it.nt, it.op, r0, r0 + take);
                            p += take;
                        }
                    });
                    // Deterministic ascending expert-ID accumulation (bit-identical to per-expert loop!)
                    for (const auto& it : items) {
                        for (int i = 0; i < it.nt; ++i) {
                            const float wt = it.grp->twts[i];
                            float* dst_row = cpu_acc_ptr + (size_t) it.grp->tids[i] * D;
                            const float* src_row = it.op[i];
                            for (uint32_t d = 0; d < D; ++d) dst_row[d] += wt * src_row[d];
                        }
                    }
                }
            }
            if (prof_active_) {
                prof_l2_cpu_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_l2c0).count();
            }

            // 4.5 (Phase XT-5): Drain primed L2-GPU ring (Lookahead=2 zero-copy DMA on q_copy_). As soon as the LAST
            //     L2-GPU bank H2D has been issued, every q_ submission is followed by a NON-blocking
            //     `try_advance_l3_pipeline(false)` (NVMe-ready L3 banks -> q_copy_ H2D). After the loop (GPU is now
            //     computing the final L2-GPU banks) one blocking call guarantees L3 Bank 0 H2D is in flight.
            if (use_dual_q && l2_next_i >= l2_gpu_groups.size()) {
                // If L2-GPU had 0..1 bank (already all queued on q_copy_), chain any NVMe-ready L3 banks right behind!
                if (!try_advance_l3_pipeline(/*block_if_empty=*/false)) return false;
            }
            if (l2_head < l2_tail) {
                const auto t_l2g1 = prof_active_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                while (l2_head < l2_tail) {
                    const PrimedL2Bank& cur = l2_ring[l2_head % kL2PrimeCap];
                    wait_stage_h2d_ready(cur.stage);
                    launch_small_batch(l2_gpu_groups.data() + cur.start_i, cur.blobs, cur.nb,
                                       &stage_compute_done_ev_[cur.stage]);
                    ++l2_head;
                    if (l2_next_i < l2_gpu_groups.size()) {
                        PrimedL2Bank& nb = l2_ring[l2_tail % kL2PrimeCap];
                        nb.start_i = l2_next_i;
                        nb.nb = (std::min)(bank_cap, l2_gpu_groups.size() - l2_next_i);
                        if (!issue_l2_gpu_bank_zero_copy(l2_gpu_groups, nb.start_i, nb.nb, nb.stage, nb.blobs)) {
                            return abort_l3();
                        }
                        l2_next_i += nb.nb;
                        ++l2_tail;
                    }
                    if (l2_next_i >= l2_gpu_groups.size()) {
                        if (!try_advance_l3_pipeline(/*block_if_empty=*/false)) return false;
                    }
                }
                if (prof_active_) {
                    prof_l2_gpu_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_l2g1).count();
                }
                if (!try_advance_l3_pipeline(/*block_if_empty=*/true)) return false;
            } else if (use_dual_q) {
                if (!try_advance_l3_pipeline(/*block_if_empty=*/true)) return false;
            }

            // 5. L3 consumption.
            if (use_dual_q) {
                // Phase XT-5 pipeline: NVMe ring (x2) || q_copy_ H2D stage ring (x2) || q_ compute.
                // Bank order == l3_groups order (by_exp_asc), so the Shared -> L1 -> L2-GPU -> L3 -> L2-CPU
                // accumulation order is unchanged (bit-identical at temp=0).
                while (l3_stage_head < l3_stage_tail || l3_nvme_head < l3_nvme_tail || l3_next_i < l3_groups.size()) {
                    if (l3_stage_head == l3_stage_tail) {
                        if (l3_nvme_head == l3_nvme_tail && !submit_next_l3_nvme()) return abort_l3();
                        if (!try_advance_l3_pipeline(/*block_if_empty=*/true)) return false;
                        if (l3_stage_head == l3_stage_tail) {
                            err = "Ds4Engine: L3 pipeline stalled (no stage bank) at L" + std::to_string(L);
                            return abort_l3();
                        }
                    }
                    const L3StageEntry& cur = l3_stage_ring[l3_stage_head % kL3StageLookahead];
                    const auto t_l3s0 = prof_active_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    wait_stage_h2d_ready(cur.stage);
                    launch_small_batch(l3_groups.data() + cur.start_i, cur.blobs, cur.nb, &stage_compute_done_ev_[cur.stage]);
                    if (prof_active_) {
                        prof_l3_submit_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_l3s0).count();
                    }
                    ++l3_stage_head;
                    // GPU is now computing this bank: stream the next NVMe-ready banks into q_copy_ without stalling.
                    if (!try_advance_l3_pipeline(/*block_if_empty=*/false)) return false;
                }
            } else if (first_l3_nb > 0u) {
                // Legacy single-queue safe fallback (use_dual_q == false): NVMe(next) || H2D+compute on one queue.
                size_t done = 0u;
                size_t cur_nb = first_l3_nb;
                uint32_t cur_bank = first_bank;
                size_t next_done = done + cur_nb;
                size_t next_nb = 0u;
                uint32_t next_bank = 0u;
                uint64_t next_ticket = 0u;
                uint32_t cur_stage = 0u;
                const uint8_t* cur_blobs[kL3BankSlots];

                {
                    {
                        const auto t_nv0 = prof_active_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                        if (!arena_.l3_reader().await_prefetch(l3_ticket)) {
                            err = "Ds4Engine: L3 DualNvme await_prefetch failed at L" + std::to_string(L);
                            return false;
                        }
                        if (prof_active_) {
                            prof_l3_nvme_wait_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_nv0).count();
                        }
                    }
                    if (next_done < l3_groups.size()) {
                        next_nb = (std::min)(l3_groups.size() - next_done, bank_cap);
                        if (!submit_l3_bank(next_done, next_nb, next_bank, next_ticket)) {
                            err = "Ds4Engine: L3 DualNvme ring submit_prefetch failed at L" + std::to_string(L);
                            return false;
                        }
                    }
                    const uint8_t* cur_hptrs[kL3BankSlots];
                    for (size_t i = 0; i < cur_nb; ++i) {
                        cur_hptrs[i] = l3_host_slabs_[(size_t) cur_bank * bank_cap + i];
                    }
                    issue_h2d_bank(cur_hptrs, cur_nb, &l3_bank_dma_ev_[cur_bank], cur_stage, cur_blobs);
                }

                while (done < l3_groups.size()) {
                    const auto t_l3s0 = prof_active_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    wait_stage_h2d_ready(cur_stage);
                    launch_small_batch(l3_groups.data() + done, cur_blobs, cur_nb, &stage_compute_done_ev_[cur_stage]);
                    if (prof_active_) {
                        prof_l3_submit_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_l3s0).count();
                    }

                    if (next_nb == 0u) break;

                    const auto t_nv0 = prof_active_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    if (!arena_.l3_reader().await_prefetch(next_ticket)) {
                        err = "Ds4Engine: L3 DualNvme await_prefetch failed at L" + std::to_string(L);
                        return false;
                    }
                    if (prof_active_) {
                        prof_l3_nvme_wait_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_nv0).count();
                    }
                    const size_t after_done = next_done + next_nb;
                    size_t after_nb = 0u;
                    uint32_t after_bank = 0u;
                    uint64_t after_ticket = 0u;
                    if (after_done < l3_groups.size()) {
                        after_nb = (std::min)(l3_groups.size() - after_done, bank_cap);
                        if (!submit_l3_bank(after_done, after_nb, after_bank, after_ticket)) {
                            err = "Ds4Engine: L3 DualNvme ring submit_prefetch failed at L" + std::to_string(L);
                            return false;
                        }
                    }
                    uint32_t next_stage = 0u;
                    const uint8_t* next_blobs[kL3BankSlots];
                    const uint8_t* next_hptrs[kL3BankSlots];
                    for (size_t i = 0; i < next_nb; ++i) {
                        next_hptrs[i] = l3_host_slabs_[(size_t) next_bank * bank_cap + i];
                    }
                    issue_h2d_bank(next_hptrs, next_nb, &l3_bank_dma_ev_[next_bank], next_stage, next_blobs);

                    done = next_done;
                    cur_nb = next_nb;
                    cur_bank = next_bank;
                    cur_stage = next_stage;
                    for (size_t i = 0; i < cur_nb; ++i) cur_blobs[i] = next_blobs[i];
                    next_done = after_done;
                    next_nb = after_nb;
                    next_bank = after_bank;
                    next_ticket = after_ticket;
                }
            }

            // 6. Final deterministic reduction:
            //    * Track 1 (`use_slot_reduce`): tier-invariant ascending expert-ID reduction from dev_slot_out_.
            //    * Legacy (`!use_slot_reduce`): async Pinned USM merge of Zen 5 CPU L2 accumulation.
            if (use_slot_reduce) {
                launch_deterministic_slot_reduce(*q_, dev_slot_out_, dev_slot_wts_, dev_sub_out_,
                                                 tok_k_cnt, tc, slot_max_k, D);
            }
            if (has_cpu_acc) {
                const float* cpu_acc_ptr = h_pin_cpu_acc_ + (size_t) cpu_acc_slot * 8u * D;
                cpu_acc_ev_[cpu_acc_slot] = q_->memcpy(dev_exp_out_, cpu_acc_ptr, (size_t) tc * D * sizeof(float));
                launch_add_inplace(*q_, dev_sub_out_, dev_exp_out_, (size_t) tc * D, 1.0f);
            }
            if (!l2_fallback_gpu.empty()) {
                if (!submit_l2_gpu_groups(l2_fallback_gpu)) return false;
            }
            return true;
        }

        // ---- Prefill path (tc > 6): 1-H2D flattened metadata + L2 async 8-slot staging + small-nt AVX-512 + 4-bank L3 ----
        std::vector<int32_t> pre_filt_ids;
        std::vector<float> pre_filt_wts;
        if (!has_hooks && ((cfg_.expert_used_override > 0u && cfg_.expert_used_override < hp_.expert_used) ||
                           (cfg_.expert_cum_mass > 0.0f && cfg_.expert_cum_mass < 1.0f))) {
            pre_filt_ids.resize((size_t) tc * hp_.expert_used);
            pre_filt_wts.resize((size_t) tc * hp_.expert_used);
            filter_and_renorm_router_topk(L, tc, hp_.expert_used, h_rids, h_rwts, pre_filt_ids.data(),
                                          pre_filt_wts.data(), cfg_.expert_used_override, cfg_.expert_cum_mass,
                                          cfg_.expert_adapt_start_layer, cfg_.expert_min_used);
            h_rids = pre_filt_ids.data();
            h_rwts = pre_filt_wts.data();
        }
        std::vector<std::vector<int32_t>> exp_tids(hp_.n_expert);
        std::vector<std::vector<float>> exp_twts(hp_.n_expert);
        for (uint32_t i = 0; i < tc; ++i) {
            for (uint32_t k = 0; k < hp_.expert_used; ++k) {
                const int32_t e = h_rids[(size_t) i * hp_.expert_used + k];
                if (e < 0 || (uint32_t) e >= hp_.n_expert) continue;
                exp_tids[(size_t) e].push_back((int32_t) i);
                exp_twts[(size_t) e].push_back(h_rwts[(size_t) i * hp_.expert_used + k]);
            }
        }

        // Pack all active experts' (tids, twts) into ONE contiguous Pinned USM H2D transfer per layer!
        std::vector<uint32_t> exp_meta_off(hp_.n_expert, 0u);
        uint32_t total_meta = 0u;
        pre_meta_ev_.wait();
        for (uint32_t e = 0; e < hp_.n_expert; ++e) {
            const uint32_t nt = (uint32_t) exp_tids[e].size();
            if (nt == 0u) continue;
            exp_meta_off[e] = total_meta;
            std::memcpy(h_pin_pre_tids_ + total_meta, exp_tids[e].data(), nt * sizeof(int32_t));
            std::memcpy(h_pin_pre_twts_ + total_meta, exp_twts[e].data(), nt * sizeof(float));
            total_meta += nt;
        }
        if (total_meta > 0u) {
            q_->memcpy(dev_exp_tok_ids_, h_pin_pre_tids_, (size_t) total_meta * sizeof(int32_t));
            pre_meta_ev_ = q_->memcpy(dev_exp_tok_wts_, h_pin_pre_twts_, (size_t) total_meta * sizeof(float));
        }

        auto run_gpu_expert_batch = [&](const uint8_t* dev_blob, uint32_t e, sycl::event* out_last_ev = nullptr) {
            const uint32_t nt = (uint32_t) exp_tids[e].size();
            const uint32_t off = exp_meta_off[e];
            const int32_t* d_tids = dev_exp_tok_ids_ + off;
            const float* d_twts = dev_exp_tok_wts_ + off;
            launch_gather_rows(*q_, dev_h_norm_, d_tids, dev_exp_x_, nt, D);
            const uint8_t* wg = dev_blob;
            const uint8_t* wu = dev_blob + up_off;
            const uint8_t* wd = dev_blob + down_off;
            launch_ds4_matmul(*q_, wg, gu_rb, lm.gu_type, dev_exp_x_, dev_exp_gate_, nt, d_ff, D, D, d_ff,
                              false, &xmx_scratch_, cfg_.enable_xmx_prefill);
            launch_ds4_matmul(*q_, wu, gu_rb, lm.gu_type, dev_exp_x_, dev_exp_up_, nt, d_ff, D, D, d_ff,
                              false, &xmx_scratch_, cfg_.enable_xmx_prefill);
            launch_swiglu_asym(*q_, dev_exp_gate_, dev_exp_up_, dev_exp_gate_, (size_t) nt * d_ff, hp_.swiglu_clamp);
            launch_ds4_matmul(*q_, wd, d_rb, lm.d_type, dev_exp_gate_, dev_exp_out_, nt, D, d_ff, d_ff, D,
                              false, &xmx_scratch_, cfg_.enable_xmx_prefill);
            launch_scatter_add_weighted(*q_, dev_exp_out_, d_tids, d_twts, dev_sub_out_, nt, D, out_last_ev);
        };

        // 1. Partition active experts into L1 / L2(CPU small-nt vs GPU batched) / L3 upfront.
        const bool allow_pre_cpu_l2 = cfg_.enable_pcie_split && cfg_.enable_xmx_prefill && !has_hooks &&
                                      archi_own::ds4_cpu::ds4_cpu_expert_type_supported(lm.gu_type) &&
                                      archi_own::ds4_cpu::ds4_cpu_expert_type_supported(lm.d_type);
        std::vector<uint32_t> l1_exps, l2_cpu_exps, l2_gpu_exps, l3_exps;
        l1_exps.reserve(hp_.n_expert);
        l2_cpu_exps.reserve(hp_.n_expert);
        l2_gpu_exps.reserve(hp_.n_expert);
        l3_exps.reserve(hp_.n_expert);
        for (uint32_t e = 0; e < hp_.n_expert; ++e) {
            if (exp_tids[e].empty()) continue;
            uint8_t* l1p = (!l1_dev_ptrs_.empty()) ? l1_dev_ptrs_[(size_t) L * meta_.n_expert + e] : nullptr;
            if (l1p != nullptr) l1_exps.push_back(e);
            else if (arena_.locate_tier((int32_t) L, (int32_t) e) == ExpertTier::L2) {
                if (allow_pre_cpu_l2 && exp_tids[e].size() <= 6u) l2_cpu_exps.push_back(e);
                else l2_gpu_exps.push_back(e);
            } else {
                l3_exps.push_back(e);
            }
        }

        // If any small-nt L2 experts will run on Zen 5 AVX-512, pull h_norm ONCE before launching L1 GPU compute.
        if (!l2_cpu_exps.empty()) {
            pre_cpu_ev_.wait();
            q_->memcpy(h_pin_pre_x_, dev_h_norm_, (size_t) tc * D * sizeof(float)).wait();
        }

        // Start Bank-0 L3 Dual-NVMe prefetch immediately (overlaps with L1 GPU + L2 CPU + L2 GPU!).
        const size_t bank_cap = (size_t) kL3BankSlots;
        std::vector<ReadReq> reqs;
        auto submit_pre_l3_bank = [&](size_t start_idx, size_t count, uint32_t& out_bank, uint64_t& out_ticket) -> bool {
            out_bank = l3_bank_cursor_ % kL3HostBanks;
            ++l3_bank_cursor_;
            l3_bank_dma_ev_[out_bank].wait();
            reqs.clear();
            reqs.reserve(count);
            const size_t slab_base = (size_t) out_bank * bank_cap;
            for (size_t k = 0; k < count; ++k) {
                const uint32_t e = l3_exps[start_idx + k];
                ReadReq rq{};
                rq.file_offset = meta_.expert_offset((int32_t) L, (int32_t) e);
                rq.stride_bytes = lm.stride_bytes;
                rq.blob_bytes = lm.blob_bytes;
                rq.dst = l3_host_slabs_[slab_base + k];
                rq.layer = (int32_t) L;
                rq.expert = (int32_t) e;
                reqs.push_back(rq);
            }
            out_ticket = arena_.l3_reader().submit_prefetch(reqs.data(), reqs.size());
            return out_ticket != 0u;
        };

        const size_t first_nb = (std::min)(l3_exps.size(), bank_cap);
        uint32_t cur_bank = 0u;
        uint64_t cur_ticket = 0u;
        if (first_nb > 0u) {
            if (!submit_pre_l3_bank(0u, first_nb, cur_bank, cur_ticket)) {
                err = "Ds4Engine: Prefill L3 submit_prefetch failed at L" + std::to_string(L);
                return false;
            }
        }

        // Launch ALL L1 VRAM experts asynchronously on GPU!
        for (uint32_t e : l1_exps) {
            l1_hits_ += exp_tids[e].size();
            run_gpu_expert_batch(l1_dev_ptrs_[(size_t) L * meta_.n_expert + e], e);
        }

        // Concurrently with L1 GPU XMX compute & Bank-0 L3 NVMe reads, run small-nt L2 experts on Zen 5 AVX-512!
        std::vector<uint32_t> l2_demoted;
        if (!l2_cpu_exps.empty()) {
            const size_t x_blk = D / 256u;
            const size_t g_blk = d_ff / 256u;
            std::vector<uint8_t> tok_used(tc, 0u);
            for (uint32_t e : l2_cpu_exps) {
                for (int32_t tid : exp_tids[e]) tok_used[(size_t) tid] = 1u;
            }
            std::vector<own::iq_ggml::block_q8_K> x_q8k((size_t) tc * x_blk);
            for (uint32_t t = 0; t < tc; ++t) {
                if (!tok_used[t]) continue;
                own::cpu::traits::from_float(own::cpu::traits::ty::Q8_K,
                                             h_pin_pre_x_ + (size_t) t * D,
                                             x_q8k.data() + (size_t) t * x_blk, (int64_t) D);
            }
            // Reuse h_pin_pre_x_ as zero-initialized Pinned USM accumulator!
            std::memset(h_pin_pre_x_, 0, (size_t) tc * D * sizeof(float));
            std::vector<float> g_buf(8u * d_ff);
            std::vector<float> o_buf(8u * D);
            std::vector<own::iq_ggml::block_q8_K> g_q8k(8u * g_blk);
            bool any_cpu_done = false;
            for (uint32_t e : l2_cpu_exps) {
                auto view = arena_.acquire_l2_view((int32_t) L, (int32_t) e);
                if (!view) {
                    l2_demoted.push_back(e);
                    continue;
                }
                any_cpu_done = true;
                const int nt = (int) exp_tids[e].size();
                l2_hits_ += (uint64_t) nt;
                const uint8_t* blob = view.data();
                const own::iq_ggml::block_q8_K* a0[8];
                float* gp[8];
                for (int i = 0; i < nt; ++i) {
                    a0[i] = x_q8k.data() + (size_t) exp_tids[e][(size_t) i] * x_blk;
                    gp[i] = g_buf.data() + (size_t) i * d_ff;
                }
                cpu_pool_.parallel_for_range((int) d_ff, [&](int r0, int r1) {
                    archi_own::ds4_cpu::ds4_mixed_gu_rows(lm.gu_type, blob, blob + up_off, gu_rb, (int) D,
                                                          a0, nt, gp, r0, r1, hp_.swiglu_clamp);
                });
                const own::iq_ggml::block_q8_K* a1[8];
                float* op[8];
                for (int i = 0; i < nt; ++i) {
                    own::cpu::traits::from_float(own::cpu::traits::ty::Q8_K, gp[i],
                                                 g_q8k.data() + (size_t) i * g_blk, (int64_t) d_ff);
                    a1[i] = g_q8k.data() + (size_t) i * g_blk;
                    op[i] = o_buf.data() + (size_t) i * D;
                }
                cpu_pool_.parallel_for_range((int) D, [&](int r0, int r1) {
                    archi_own::ds4_cpu::ds4_mixed_dot_rows(lm.d_type, blob + down_off, d_rb, (int) d_ff,
                                                           a1, nt, op, r0, r1);
                });
                for (int i = 0; i < nt; ++i) {
                    const float wt = exp_twts[e][(size_t) i];
                    float* dst_row = h_pin_pre_x_ + (size_t) exp_tids[e][(size_t) i] * D;
                    const float* src_row = op[i];
                    for (uint32_t d = 0; d < D; ++d) dst_row[d] += wt * src_row[d];
                }
            }
            if (any_cpu_done) {
                pre_cpu_ev_ = q_->memcpy(dev_exp_out_, h_pin_pre_x_, (size_t) tc * D * sizeof(float));
                launch_add_inplace(*q_, dev_sub_out_, dev_exp_out_, (size_t) tc * D, 1.0f);
            }
        }

        // Prefill path keeps async fire-and-forget H2D on q_ (heavy XMX GEMMs hide H2D without host wait).
        // Sync any in-flight Copy Engine / Decode stage events before reusing dev_exp_stage_buf_.
        if (q_copy_) {
            for (uint32_t sb = 0; sb < kDevStageBanks; ++sb) {
                stage_copy_ev_[sb].wait();
                stage_l2_views_[sb].clear();
            }
        }
        const bool pre_dual_q = false;
        sycl::queue* q_pre_dma = q_.get();
        if (!l2_gpu_exps.empty()) {
            for (size_t bi = 0; bi < l2_gpu_exps.size(); bi += bank_cap) {
                const size_t nb = (std::min)(bank_cap, l2_gpu_exps.size() - bi);
                std::vector<Ds4ArenaSource::L2View> direct_views;
                std::vector<Ds4ArenaSource::L2View> ro_views;
                direct_views.reserve(nb);
                const uint8_t* hptrs[kL3BankSlots]{};
                const uint8_t* cp_srcs[kL3BankSlots]{};
                uint8_t* cp_dsts[kL3BankSlots]{};
                uint32_t active_exps[kL3BankSlots]{};
                size_t n_ok = 0u;
                size_t n_cp = 0u;
                bool used_pbank = false;
                uint32_t pbank = 0u;
                size_t pbase = 0u;
                for (size_t k = 0; k < nb; ++k) {
                    const uint32_t e = l2_gpu_exps[bi + k];
                    auto view = arena_.acquire_l2_view((int32_t) L, (int32_t) e);
                    if (!view) {
                        l2_demoted.push_back(e);
                        continue;
                    }
                    l2_hits_ += exp_tids[e].size();
                    active_exps[n_ok] = e;
                    if (view.is_direct_pinned()) {
                        hptrs[n_ok] = view.data();
                        direct_views.push_back(std::move(view));
                    } else {
                        if (!used_pbank) {
                            pbank = l2_pin_cursor_ % kL2PinBanks;
                            ++l2_pin_cursor_;
                            l2_pin_dma_ev_[pbank].wait();
                            pbase = (size_t) pbank * bank_cap;
                            used_pbank = true;
                        }
                        cp_srcs[n_cp] = view.data();
                        cp_dsts[n_cp] = l2_pin_slabs_[pbase + n_ok];
                        ++n_cp;
                        hptrs[n_ok] = l2_pin_slabs_[pbase + n_ok];
                        ro_views.push_back(std::move(view));
                    }
                    ++n_ok;
                }
                if (n_ok > 0u) {
                    if (n_cp > 0u) {
                        parallel_copy_to_pinned(cp_srcs, cp_dsts, n_cp, lm.blob_bytes);
                        ro_views.clear();
                    }
                    const uint32_t s = dev_stage_cursor_ % kDevStageBanks;
                    ++dev_stage_cursor_;
                    if (pre_dual_q) stage_compute_done_ev_[s].wait();
                    if (!stage_l2_views_[s].empty()) {
                        stage_copy_ev_[s].wait();
                        stage_l2_views_[s].clear();
                    }
                    if (!direct_views.empty()) stage_l2_views_[s] = std::move(direct_views);
                    uint8_t* sbase = dev_exp_stage_buf_[s];
                    sycl::event last_dma{};
                    for (size_t k = 0; k < n_ok; ++k) {
                        uint8_t* dst_stage = sbase + k * max_expert_stride_;
                        last_dma = q_pre_dma->memcpy(dst_stage, hptrs[k], lm.blob_bytes);
                    }
                    stage_copy_ev_[s] = last_dma;
                    if (used_pbank) l2_pin_dma_ev_[pbank] = last_dma;
                    if (pre_dual_q) last_dma.wait();
                    for (size_t k = 0; k < n_ok; ++k) {
                        uint8_t* dst_stage = sbase + k * max_expert_stride_;
                        run_gpu_expert_batch(dst_stage, active_exps[k], (k + 1u == n_ok) ? &stage_compute_done_ev_[s] : nullptr);
                    }
                }
            }
        }

        if (!l2_demoted.empty()) {
            l3_exps.insert(l3_exps.end(), l2_demoted.begin(), l2_demoted.end());
        }

        // 2. 4-bank ring-buffered L3 streaming + Dual-Queue double-buffered VRAM stage!
        if (first_nb > 0u || !l2_demoted.empty()) {
            size_t done = 0u;
            size_t cur_nb = first_nb;
            if (cur_nb == 0u) {
                cur_nb = (std::min)(l3_exps.size(), bank_cap);
                if (!submit_pre_l3_bank(0u, cur_nb, cur_bank, cur_ticket)) {
                    err = "Ds4Engine: Prefill L3 demoted submit_prefetch failed at L" + std::to_string(L);
                    return false;
                }
            }
            while (done < l3_exps.size()) {
                if (!arena_.l3_reader().await_prefetch(cur_ticket)) {
                    err = "Ds4Engine: Prefill L3 await_prefetch failed at L" + std::to_string(L);
                    return false;
                }
                const size_t next_done = done + cur_nb;
                size_t next_nb = 0u;
                uint32_t next_bank = 0u;
                uint64_t next_ticket = 0u;
                if (next_done < l3_exps.size()) {
                    next_nb = (std::min)(l3_exps.size() - next_done, bank_cap);
                    if (!submit_pre_l3_bank(next_done, next_nb, next_bank, next_ticket)) {
                        err = "Ds4Engine: Prefill L3 ring submit_prefetch failed at L" + std::to_string(L);
                        return false;
                    }
                }
                const uint32_t s = dev_stage_cursor_ % kDevStageBanks;
                ++dev_stage_cursor_;
                if (pre_dual_q) stage_compute_done_ev_[s].wait();
                if (!stage_l2_views_[s].empty()) {
                    stage_copy_ev_[s].wait();
                    stage_l2_views_[s].clear();
                }
                uint8_t* sbase = dev_exp_stage_buf_[s];
                sycl::event last_dma{};
                for (size_t k = 0; k < cur_nb; ++k) {
                    uint8_t* dst_stage = sbase + k * max_expert_stride_;
                    last_dma = q_pre_dma->memcpy(dst_stage, l3_host_slabs_[(size_t) cur_bank * bank_cap + k], lm.blob_bytes);
                }
                l3_bank_dma_ev_[cur_bank] = last_dma;
                if (pre_dual_q) last_dma.wait();
                for (size_t k = 0; k < cur_nb; ++k) {
                    const uint32_t e = l3_exps[done + k];
                    l3_hits_ += exp_tids[e].size();
                    uint8_t* dst_stage = sbase + k * max_expert_stride_;
                    run_gpu_expert_batch(dst_stage, e, (k + 1u == cur_nb) ? &stage_compute_done_ev_[s] : nullptr);
                }
                done = next_done;
                cur_nb = next_nb;
                cur_bank = next_bank;
                cur_ticket = next_ticket;
            }
        }
        return true;
    }

    static uint64_t hash_f32_bytes(const float* p, size_t n) noexcept {
        uint64_t h = 14695981039346656037ull;
        if (!p || n == 0u) return 0ull;
        const uint8_t* b = reinterpret_cast<const uint8_t*>(p);
        const size_t nb = n * sizeof(float);
        for (size_t i = 0; i < nb; ++i) {
            h ^= (uint64_t) b[i];
            h *= 1099511628211ull;
        }
        return h;
    }

    void invalidate_checkpoints_after(int32_t pos_limit) noexcept {
        for (auto& cp : turn_checkpoints_) {
            if (cp.valid && cp.pos > pos_limit) {
                cp.valid = false;
            }
        }
    }

    int find_best_turn_checkpoint(const std::vector<int32_t>& prompt_tokens,
                                  const std::vector<uint8_t>& prompt_dead,
                                  bool has_vl, uint32_t vl_count, uint64_t vl_hash) const noexcept {
        return archi_own::ds4_cvec::select_best_turn_checkpoint_slot(
            turn_checkpoints_.data(), turn_checkpoints_.size(),
            prompt_tokens, prompt_dead, has_vl, vl_count, vl_hash,
            req_cvec_on_, req_cvec_scale1_, req_cvec_scale2_);
    }

    bool save_turn_checkpoint(bool has_vl, uint32_t vl_count, uint64_t vl_hash, bool capture_dspark) {
        if (!open_ || !q_ || cur_seq_pos_ <= 0) return false;
        if ((int32_t) token_history_.size() != cur_seq_pos_ || (int32_t) dead_history_.size() != cur_seq_pos_) {
            return false;
        }
        q_->wait();

        // Pick slot: reuse same `pos` slot if present, else first invalid, else oldest LRU slot.
        size_t slot = 0u;
        bool picked = false;
        for (size_t i = 0; i < turn_checkpoints_.size(); ++i) {
            if (turn_checkpoints_[i].valid && turn_checkpoints_[i].pos == cur_seq_pos_ &&
                archi_own::ds4_cvec::turn_checkpoint_cvec_matches(
                    turn_checkpoints_[i].cvec_on, turn_checkpoints_[i].cvec_scale1, turn_checkpoints_[i].cvec_scale2,
                    req_cvec_on_, req_cvec_scale1_, req_cvec_scale2_)) {
                slot = i;
                picked = true;
                break;
            }
        }
        if (!picked) {
            for (size_t i = 0; i < turn_checkpoints_.size(); ++i) {
                if (!turn_checkpoints_[i].valid) { slot = i; picked = true; break; }
            }
        }
        if (!picked) {
            uint64_t min_seq = turn_checkpoints_[0].lru_seq;
            slot = 0u;
            for (size_t i = 1; i < turn_checkpoints_.size(); ++i) {
                if (turn_checkpoints_[i].lru_seq < min_seq) {
                    min_seq = turn_checkpoints_[i].lru_seq;
                    slot = i;
                }
            }
        }

        TurnCheckpoint& cp = turn_checkpoints_[slot];
        cp.valid = false;
        cp.pos = cur_seq_pos_;
        cp.tokens = token_history_;
        cp.dead = dead_history_;
        cp.has_vl = has_vl;
        cp.vl_token_count = vl_count;
        cp.vl_hash = vl_hash;
        cp.cvec_on = req_cvec_on_;
        cp.cvec_scale1 = req_cvec_on_ ? req_cvec_scale1_ : 0.0f;
        cp.cvec_scale2 = req_cvec_on_ ? req_cvec_scale2_ : 0.0f;

        // Snapshot all 40-layer SWA-128 rings (~11.25 MiB total) to host RAM.
        const size_t per_layer = (size_t) kSwaRingCap * hp_.d_kv;
        cp.swa_rings_host.resize(swa_rings_.size() * per_layer);
        for (size_t L = 0; L < swa_rings_.size(); ++L) {
            q_->memcpy(cp.swa_rings_host.data() + L * per_layer, swa_rings_[L].data, per_layer * sizeof(float));
        }

        // Snapshot CSA2 4-source entry counts + ratio==2 odd-token staging vectors (~12 KiB max).
        cp.csa2_snaps.resize(kv_caches_.size());
        for (size_t s = 0; s < kv_caches_.size(); ++s) {
            const Csa2SourceKvCache& kv = kv_caches_[s];
            auto& sn = cp.csa2_snaps[s];
            sn.n_entries = kv.n_entries;
            sn.has_staged = kv.has_staged;
            if (kv.ratio == 2 && kv.has_staged && kv.stage_ckv && kv.stage_cgate) {
                sn.stage_ckv.resize(hp_.d_kv);
                sn.stage_cgate.resize(hp_.d_kv);
                q_->memcpy(sn.stage_ckv.data(), kv.stage_ckv, (size_t) hp_.d_kv * sizeof(float));
                q_->memcpy(sn.stage_cgate.data(), kv.stage_cgate, (size_t) hp_.d_kv * sizeof(float));
            } else {
                sn.stage_ckv.clear();
                sn.stage_cgate.clear();
            }
        }
        q_->wait();

        cp.has_dspark_swa = false;
        cp.dspark_swa_host.clear();
        if (capture_dspark && dspark_.is_open()) {
            cp.has_dspark_swa = dspark_.save_swa_rings(cp.dspark_swa_host);
        }
        cp.lru_seq = ++turn_cp_seq_;
        cp.valid = true;
        return true;
    }

    bool restore_turn_checkpoint(int slot_idx, bool restore_dspark) {
        if (!open_ || !q_ || slot_idx < 0 || (size_t) slot_idx >= turn_checkpoints_.size()) return false;
        TurnCheckpoint& cp = turn_checkpoints_[(size_t) slot_idx];
        if (!cp.valid || cp.pos <= 0) return false;
        const size_t per_layer = (size_t) kSwaRingCap * hp_.d_kv;
        if (cp.swa_rings_host.size() != swa_rings_.size() * per_layer) return false;
        if (cp.csa2_snaps.size() != kv_caches_.size()) return false;

        q_->wait();
        cur_seq_pos_ = cp.pos;
        last_dspark_feat_pos0_ = cp.pos;
        last_dspark_feat_count_ = 0u;
        token_history_ = cp.tokens;
        dead_history_ = cp.dead;

        for (size_t L = 0; L < swa_rings_.size(); ++L) {
            q_->memcpy(swa_rings_[L].data, cp.swa_rings_host.data() + L * per_layer, per_layer * sizeof(float));
        }
        for (size_t s = 0; s < kv_caches_.size(); ++s) {
            Csa2SourceKvCache& kv = kv_caches_[s];
            const auto& sn = cp.csa2_snaps[s];
            kv.n_entries = sn.n_entries;
            kv.has_staged = sn.has_staged;
            if (kv.ratio == 2 && kv.has_staged && kv.stage_ckv && kv.stage_cgate &&
                sn.stage_ckv.size() == hp_.d_kv && sn.stage_cgate.size() == hp_.d_kv) {
                q_->memcpy(kv.stage_ckv, sn.stage_ckv.data(), (size_t) hp_.d_kv * sizeof(float));
                q_->memcpy(kv.stage_cgate, sn.stage_cgate.data(), (size_t) hp_.d_kv * sizeof(float));
            }
        }
        q_->wait();

        if (dspark_.is_open()) {
            if (restore_dspark && cp.has_dspark_swa) {
                (void) dspark_.restore_swa_rings(cp.dspark_swa_host);
            } else {
                dspark_.reset();
            }
        }
        // Any checkpoint beyond `cp.pos` will have its Global KV entries overwritten by upcoming delta tokens.
        invalidate_checkpoints_after(cp.pos);
        cp.lru_seq = ++turn_cp_seq_;
        return true;
    }

    static constexpr uint32_t kTurnCheckpointSlots = 4u;
    struct Csa2SlotSnap {
        uint32_t n_entries = 0;
        bool has_staged = false;
        std::vector<float> stage_ckv;
        std::vector<float> stage_cgate;
    };
    struct TurnCheckpoint {
        bool valid = false;
        int32_t pos = 0;
        std::vector<int32_t> tokens;
        std::vector<uint8_t> dead;
        bool has_vl = false;
        uint32_t vl_token_count = 0;
        uint64_t vl_hash = 0;
        bool cvec_on = false;
        float cvec_scale1 = 0.0f;
        float cvec_scale2 = 0.0f;
        std::vector<float> swa_rings_host;
        std::vector<Csa2SlotSnap> csa2_snaps;
        bool has_dspark_swa = false;
        std::vector<float> dspark_swa_host;
        uint64_t lru_seq = 0;
    };

    static constexpr uint32_t kL3BankSlots = 8u;
    static constexpr uint32_t kL3HostBanks = 4u;
    static constexpr uint32_t kL2PinBanks = 4u;
    static constexpr uint32_t kDevStageBanks = 4u;
    static constexpr uint32_t kMaxWinRollback = 8u;
    static constexpr uint32_t kTaskRingSlots = 64u;
    static constexpr uint32_t kMaxBatchTasks = 48u;
    static constexpr uint32_t kMaxBatchHits = 64u;
    static constexpr uint32_t kCpuAccRingSlots = 8u;

    Ds4EngineConfig cfg_{};
    Ds4PackMetadata meta_{};
    Ds4HyperParams hp_{};
    std::unique_ptr<sycl::queue> q_;
    std::unique_ptr<sycl::queue> q_copy_;
    std::string device_name_;
    uint64_t device_global_mem_ = 0;
    bool is_integrated_gpu_ = false;

    Ds4ArenaSource arena_;
    Ds4EngramReader engram_reader_;
    bool has_engram_ = false;
    archi_own::ds4_dspark::DsparkSyclDrafter dspark_;
    std::unique_ptr<Ds4ServeEvictionGuard<SyclDs4Ops>> eviction_guard_;

    std::vector<uint8_t> token_embd_host_;
    int32_t token_embd_type_ = 0;
    size_t token_embd_row_bytes_ = 0;

    struct LayerDensePtrs {
        const DevTensor* hc_attn_fn = nullptr;
        const DevTensor* hc_attn_base = nullptr;
        const DevTensor* hc_attn_scale = nullptr;
        const DevTensor* attn_norm = nullptr;
        const DevTensor* attn_q_a = nullptr;
        const DevTensor* attn_q_a_norm = nullptr;
        const DevTensor* attn_q_b = nullptr;
        const DevTensor* attn_kv = nullptr;
        const DevTensor* attn_kv_a_norm = nullptr;
        DevTensor attn_qkv_fused{};
        const DevTensor* attn_compressor_kv = nullptr;
        const DevTensor* attn_compressor_gate = nullptr;
        const DevTensor* attn_compressor_norm = nullptr;
        const DevTensor* indexer_k_norm = nullptr;
        const DevTensor* indexer_attn_k = nullptr;
        const DevTensor* indexer_proj = nullptr;
        const DevTensor* indexer_attn_q_b = nullptr;
        const DevTensor* attn_sinks = nullptr;
        const DevTensor* attn_output_a = nullptr;
        const DevTensor* attn_output_b = nullptr;
        const DevTensor* hc_ffn_fn = nullptr;
        const DevTensor* hc_ffn_base = nullptr;
        const DevTensor* hc_ffn_scale = nullptr;
        const DevTensor* ffn_norm = nullptr;
        const DevTensor* ffn_gate_shexp = nullptr;
        const DevTensor* ffn_up_shexp = nullptr;
        const DevTensor* ffn_down_shexp = nullptr;
        const DevTensor* ffn_gate_inp = nullptr;
        const DevTensor* exp_probs_b = nullptr;
        const DevTensor* exp_probs_b_vl = nullptr;
    };

    struct L1SlotMeta {
        uint8_t* dev_ptr = nullptr;
        uint32_t stride_bytes = 0;
        int32_t layer = -1;
        int32_t expert = -1;
        uint64_t last_round = 0;
        uint64_t last_promoted_round = 0;
        uint32_t session_hits = 0;
        uint32_t size_class = 0;
        bool pinned_core = false;
    };

    std::unordered_map<std::string, DevTensor> dense_dev_;
    std::vector<DevTensor> fused_qkv_dev_;
    std::vector<LayerDensePtrs> layer_dense_;
    const DevTensor* t_output_norm_ = nullptr;
    const DevTensor* t_output_weight_ = nullptr;
    std::vector<uint8_t*> dense_slabs_;
    std::vector<uint8_t*> l1_vram_slabs_;
    std::vector<uint8_t*> l1_dev_ptrs_;
    struct InitialL1Entry {
        uint32_t sid = 0;
        int32_t layer = -1;
        int32_t expert = -1;
        uint32_t stride_bytes = 0;
        bool pinned_core = false;
    };

    std::vector<L1SlotMeta> l1_slots_;
    std::vector<InitialL1Entry> initial_l1_entries_;
    archi_own::ds4_sycl::Ds4CvecDeviceState cvec_{};
    bool req_cvec_on_ = false;
    float req_cvec_scale1_ = 1.0f;
    float req_cvec_scale2_ = 1.0f;
    std::vector<int32_t> l1_slot_of_exp_;
    std::vector<std::vector<uint32_t>> l1_class_slots_;
    std::vector<size_t> l1_class_hand_;
    std::vector<uint32_t> layer_size_class_;
    std::vector<uint32_t> exp_session_hits_;
    bool defer_l1_hit_count_ = false;
    bool l1_gear_demoted_ = false;
    uint32_t pending_verify_tc_ = 0u;
    std::vector<int32_t> pending_verify_rids_;
    std::ofstream dspark_calib_file_;
    uint64_t dspark_calib_records_ = 0u;
    std::vector<uint16_t> dspark_calib_conf_buf_;

    void dump_dspark_calib_record(int32_t prev_tok, int32_t draft_tok, int32_t teacher_tok,
                                  uint8_t accepted, uint32_t slot_idx, float orig_conf) {
        if (!dspark_calib_file_.is_open()) return;
        int32_t topk_ids[32];
        float topk_logits[32];
        if (!dspark_.extract_calib_slot(slot_idx, teacher_tok, draft_tok, dspark_calib_conf_buf_, topk_ids, topk_logits)) {
            return;
        }
        if (dspark_calib_conf_buf_.size() != (size_t) hp_.d_model) return;
        const uint8_t meta_u8[2] = {accepted, (uint8_t) slot_idx};
        const uint16_t flags = 0u;
        dspark_calib_file_.write(reinterpret_cast<const char*>(&prev_tok), 4);
        dspark_calib_file_.write(reinterpret_cast<const char*>(&draft_tok), 4);
        dspark_calib_file_.write(reinterpret_cast<const char*>(&teacher_tok), 4);
        dspark_calib_file_.write(reinterpret_cast<const char*>(meta_u8), 2);
        dspark_calib_file_.write(reinterpret_cast<const char*>(&flags), 2);
        dspark_calib_file_.write(reinterpret_cast<const char*>(&orig_conf), 4);
        dspark_calib_file_.write(reinterpret_cast<const char*>(dspark_calib_conf_buf_.data()),
                                 (std::streamsize) (dspark_calib_conf_buf_.size() * sizeof(uint16_t)));
        dspark_calib_file_.write(reinterpret_cast<const char*>(topk_ids), sizeof(topk_ids));
        dspark_calib_file_.write(reinterpret_cast<const char*>(topk_logits), sizeof(topk_logits));
        ++dspark_calib_records_;
        if ((dspark_calib_records_ & 63u) == 0u) dspark_calib_file_.flush();
    }
    void begin_speculative_verify_l1_tracking(bool active, uint32_t tc, bool gear_demoted) {
        l1_gear_demoted_ = gear_demoted;
        if (!active || !cfg_.enable_l1_dynamic_promote || tc <= 1u || tc > 8u) {
            defer_l1_hit_count_ = false;
            pending_verify_tc_ = 0u;
            return;
        }
        const size_t need = (size_t) hp_.n_layers * 8u * 8u;
        if (pending_verify_rids_.size() < need) pending_verify_rids_.assign(need, -1);
        else std::fill(pending_verify_rids_.begin(), pending_verify_rids_.end(), -1);
        defer_l1_hit_count_ = true;
        pending_verify_tc_ = tc;
    }
    void end_speculative_verify_l1_tracking() noexcept {
        defer_l1_hit_count_ = false;
        pending_verify_tc_ = 0u;
    }
    void commit_speculative_verify_l1_hits(const uint32_t* path, uint32_t n_keep) {
        if (!defer_l1_hit_count_) return;
        const uint32_t tc = pending_verify_tc_;
        defer_l1_hit_count_ = false;
        pending_verify_tc_ = 0u;
        if (!cfg_.enable_l1_dynamic_promote || tc == 0u || n_keep == 0u || path == nullptr) return;
        const uint32_t n_exp_cap = (uint32_t) meta_.n_expert;
        const uint32_t k_lim = (hp_.expert_used < 8u) ? hp_.expert_used : 8u;
        std::vector<uint8_t> seen(n_exp_cap, 0u);
        for (uint32_t L = 0u; L < hp_.n_layers; ++L) {
            std::fill(seen.begin(), seen.end(), 0u);
            for (uint32_t d = 0u; d < n_keep; ++d) {
                const uint32_t t = path[d];
                if (t >= tc || t >= 8u) continue;
                const size_t base = ((size_t) L * 8u + (size_t) t) * 8u;
                for (uint32_t k = 0u; k < k_lim; ++k) {
                    const int32_t e = pending_verify_rids_[base + k];
                    if (e < 0 || (uint32_t) e >= n_exp_cap || seen[(size_t) e] != 0u) continue;
                    seen[(size_t) e] = 1u;
                    const size_t ge = (size_t) L * meta_.n_expert + (size_t) e;
                    if (ge >= exp_session_hits_.size()) continue;
                    const bool in_l1 = (ge < l1_dev_ptrs_.size() && l1_dev_ptrs_[ge] != nullptr);
                    if (in_l1) {
                        if (ge < l1_slot_of_exp_.size()) {
                            const int32_t sid = l1_slot_of_exp_[ge];
                            if (sid >= 0) {
                                l1_slots_[(size_t) sid].last_round = l1_round_seq_;
                                ++l1_slots_[(size_t) sid].session_hits;
                            }
                        }
                        ++exp_session_hits_[ge];
                    } else {
                        const ExpertTier tier = arena_.locate_tier((int32_t) L, e);
                        if (tier == ExpertTier::L2 || (tier == ExpertTier::L3 && cfg_.l1_promote_from_l3)) {
                            ++exp_session_hits_[ge];
                        }
                    }
                }
            }
        }
    }
    uint64_t l1_round_seq_ = 0;
    uint32_t round_l1_promotions_ = 0;
    uint64_t l1_promotions_ = 0;
    bool l1_dirty_ = false;
    std::vector<uint8_t*> l3_host_slabs_;
    std::vector<uint8_t*> l2_pin_slabs_;
    std::vector<uint8_t> l2_gpu_mask_;
    uint32_t l2_gpu_assigned_count_ = 0;
    uint32_t l2_cpu_assigned_count_ = 0;
    uint32_t max_expert_stride_ = 4096u;

    uint64_t dense_vram_bytes_ = 0;
    uint64_t l1_vram_bytes_ = 0;
    uint64_t scratch_vram_bytes_ = 0;

    std::vector<Csa2SourceKvCache> kv_caches_;
    std::vector<SwaRingBuffer> swa_rings_;
    Ds4XmxScratch xmx_scratch_{};

    float* dev_inv_freq_r0_ = nullptr;
    float* dev_inv_freq_comp_ = nullptr;
    float* dev_H_ = nullptr;
    float* dev_pre_prev_ = nullptr;
    float* dev_mix_pre_ = nullptr;
    float* dev_mix_post_ = nullptr;
    float* dev_mix_comb_ = nullptr;
    float* dev_x_in_ = nullptr;
    float* dev_h_norm_ = nullptr;
    float* dev_sub_out_ = nullptr;
    float* dev_qkv_tmp_ = nullptr;
    float* dev_qa_norm_ = nullptr;
    float* dev_swa_chunk_ = nullptr;
    float* dev_ckv_ = nullptr;
    float* dev_cgate_ = nullptr;
    float* dev_comp_latent_ = nullptr;
    float* dev_idx_k_tmp_ = nullptr;
    float* dev_q_micro_ = nullptr;
    float* dev_o_micro_ = nullptr;
    float* dev_oa_micro_ = nullptr;
    float* dev_grp_in_ = nullptr;
    float* dev_grp_out_ = nullptr;
    uint8_t* dev_eng_raw_ = nullptr;
    float* dev_eng_f32_ = nullptr;
    float* dev_eng_kv_ = nullptr;
    uint8_t* dev_is_dead_ = nullptr;
    float* dev_iq_ = nullptr;
    float* dev_iw_ = nullptr;
    float* dev_idx_scores_ = nullptr;
    float* dev_idx_blk_scores_ = nullptr;
    float* dev_idx_cand_scores_ = nullptr;
    int32_t* dev_idx_cand_ids_ = nullptr;
    int32_t* dev_cand_blocks_l20_ = nullptr;
    int32_t* dev_cand_cnt_l20_ = nullptr;
    int32_t* dev_active_idx_ = nullptr;
    int32_t* dev_active_cnt_ = nullptr;
    size_t idx_score_cap_floats_ = 0;
    float* dev_router_logits_ = nullptr;
    int32_t* dev_router_ids_ = nullptr;
    float* dev_router_wts_ = nullptr;
    int16_t* dev_pinned_router_ = nullptr;
    float* dev_exp_x_ = nullptr;
    float* dev_exp_gate_ = nullptr;
    float* dev_exp_up_ = nullptr;
    float* dev_exp_out_ = nullptr;
    int32_t* dev_exp_tok_ids_ = nullptr;
    float* dev_exp_tok_wts_ = nullptr;
    float* dev_logits_out_ = nullptr;
    uint8_t* dev_exp_stage_ = nullptr;
    std::array<uint8_t*, kDevStageBanks> dev_exp_stage_buf_{};
    std::array<sycl::event, kDevStageBanks> stage_compute_done_ev_{};
    std::array<sycl::event, kDevStageBanks> stage_copy_ev_{};
    std::array<std::vector<Ds4ArenaSource::L2View>, kDevStageBanks> stage_l2_views_{};
    std::mutex usm_alloc_mu_;
    uint32_t dev_stage_cursor_ = 0;
    float* dev_batched_act_ = nullptr;
    float* dev_batched_out_ = nullptr;
    float* dev_slot_out_ = nullptr;
    float* dev_slot_wts_ = nullptr;
    std::array<archi_own::ds4_tree::Ds4TreeKvPlan, 4> last_tree_kv_plans_{};
    Ds4ExpertTaskDesc* dev_task_ring_ = nullptr;
    float* dev_win_ckv_ = nullptr;
    float* dev_win_cgate_ = nullptr;
    float* dev_dspark_feats_ = nullptr;
    float* h_pin_logits_ = nullptr;
    Ds4ExpertTaskDesc* h_pin_task_ring_ = nullptr;
    int32_t* h_pin_rids_ = nullptr;
    float* h_pin_rwts_ = nullptr;
    float* h_pin_decode_x_ = nullptr;
    float* h_pin_cpu_acc_ = nullptr;
    int32_t* h_pin_pre_tids_ = nullptr;
    float* h_pin_pre_twts_ = nullptr;
    float* h_pin_pre_x_ = nullptr;
    float* h_pin_H_ = nullptr;
    float* h_pin_pre_ = nullptr;
    uint8_t* h_pin_is_dead_ = nullptr;
    uint8_t* h_pin_eng_raw_ = nullptr;
    uint8_t* dev_d2h_slab_ = nullptr;
    uint8_t* h_pin_d2h_slab_ = nullptr;
    archi_own::ds4_tree::Ds4StepCtrl* d_step_ctrl_ = nullptr;
    archi_own::ds4_tree::Ds4StepCtrl* h_pin_step_ctrl_ = nullptr;
    archi_own::ds4_tree::Ds4DecodeSyncSlot* h_pin_sync_slots_ = nullptr;
    uint32_t* h_pin_stage_marker_ = nullptr;
    sycl::event step_ctrl_ev_{};
    uint32_t decode_step_seq_ = 0u;
    bool ds4_graph_ok_ = false;
    bool doorbell_ok_ = false;
    uint32_t trunk_graph_recorded_count_ = 0u;
#if ARCHI_DS4_HAS_SYCL_GRAPH
    using ExecGraph = sycl::ext::oneapi::experimental::command_graph<
        sycl::ext::oneapi::experimental::graph_state::executable>;
    struct TrunkGraphSlot {
        std::optional<ExecGraph> graph;
        uint32_t tc = 0u;
        bool prefused = false;
        bool use_global = false;
    };
    // Bounded to max 2 slots/layer (cur_tc == 5 and 6) on the 32 non-KV/Idx layers -> <= 64 graphs total (~<= 90 MiB VRAM).
    std::vector<std::array<TrunkGraphSlot, 2>> full_trunk_graphs_;

    void init_trunk_graph_slots() {
        full_trunk_graphs_.clear();
        full_trunk_graphs_.resize(hp_.n_layers);
        trunk_graph_recorded_count_ = 0u;
    }

    void clear_trunk_graphs() {
        full_trunk_graphs_.clear();
        trunk_graph_recorded_count_ = 0u;
    }

    template <class RecordFn>
    bool run_or_record_trunk_graph(TrunkGraphSlot& slot, bool prefused, bool use_global, RecordFn&& record_fn) {
        namespace sx = sycl::ext::oneapi::experimental;
        if (!slot.graph.has_value()) {
            bool recording = false;
            try {
                q_->wait();
                sx::command_graph<sx::graph_state::modifiable> g(q_->get_context(), q_->get_device());
                g.begin_recording(*q_);
                recording = true;
                const bool ok = record_fn();
                g.end_recording(*q_);
                recording = false;
                if (!ok) {
                    slot.graph.reset();
                    return false;
                }
                slot.graph.emplace(g.finalize());
                slot.prefused = prefused;
                slot.use_global = use_global;
                ++trunk_graph_recorded_count_;
            } catch (...) {
                if (recording) {
                    try {
                        sx::command_graph<sx::graph_state::modifiable> dummy(q_->get_context(), q_->get_device());
                        dummy.end_recording(*q_);
                    } catch (...) {}
                }
                slot.graph.reset();
                return false;
            }
        }
        q_->ext_oneapi_graph(*slot.graph);
        return true;
    }
#else
    void init_trunk_graph_slots() { trunk_graph_recorded_count_ = 0u; }
    void clear_trunk_graphs() { trunk_graph_recorded_count_ = 0u; }
#endif
    int32_t* dev_d2h_rids_ = nullptr;
    float* dev_d2h_rwts_ = nullptr;
    float* dev_d2h_hnorm_ = nullptr;
    int32_t* h_pin_d2h_rids_ = nullptr;
    float* h_pin_d2h_rwts_ = nullptr;
    float* h_pin_d2h_hnorm_ = nullptr;
    size_t d2h_off_rwts_ = 0;
    size_t d2h_off_hnorm_ = 0;
    size_t d2h_slab_bytes_ = 0;
    std::array<sycl::event, kTaskRingSlots> task_ring_ev_{};
    std::array<sycl::event, kCpuAccRingSlots> cpu_acc_ev_{};
    std::array<sycl::event, 2> eng_dma_ev_{};
    std::array<sycl::event, kL3HostBanks> l3_bank_dma_ev_{};
    std::array<sycl::event, kL2PinBanks> l2_pin_dma_ev_{};
    sycl::event embed_dma_ev_{};
    sycl::event pre_meta_ev_{};
    sycl::event pre_cpu_ev_{};
    uint32_t task_ring_cursor_ = 0;
    uint32_t cpu_acc_cursor_ = 0;
    uint32_t eng_ring_cursor_ = 0;
    uint32_t l3_bank_cursor_ = 0;
    uint32_t l2_pin_cursor_ = 0;
    uint32_t dspark_feat_cap_ = 0;
    uint32_t dspark_feat_slots_ = 0;
    int32_t last_dspark_feat_pos0_ = 0;
    uint32_t last_dspark_feat_count_ = 0;

    Ds4CpuPool cpu_pool_;
    std::vector<float> h_decode_x_;
    std::vector<own::iq_ggml::block_q8_K> l2_x_q8k_;
    std::vector<float> l2_g_buf_;
    std::vector<float> l2_o_buf_;
    std::vector<own::iq_ggml::block_q8_K> l2_g_q8k_;
    std::vector<uint64_t> router_counts_;
    std::vector<uint64_t> router_text_counts_;
    std::vector<double> router_text_wsum_;
    std::vector<uint64_t> router_vis_counts_;
    std::vector<double> router_vis_wsum_;
    uint64_t router_text_tokens_ = 0;
    uint64_t router_vis_tokens_ = 0;
    bool prof_active_ = false;
    double prof_engram_ms_ = 0.0;
    double prof_gpu_layer_ms_ = 0.0;
    double prof_prev_moe_gpu_ms_ = 0.0;
    double prof_dense_trunk_ms_ = 0.0;
    double prof_l1_submit_ms_ = 0.0;
    double prof_l2_gpu_ms_ = 0.0;
    double prof_l2_cpu_ms_ = 0.0;
    double prof_l3_nvme_wait_ms_ = 0.0;
    double prof_l3_submit_ms_ = 0.0;
    double prof_lm_head_ms_ = 0.0;
    std::array<uint64_t, 6> prof_moe_nt_hist_{};
    double load_total_s_ = 0.0;
    double load_dense_s_ = 0.0;
    double load_dspark_s_ = 0.0;
    double load_l2_s_ = 0.0;
    double load_l1_s_ = 0.0;
    double load_avail_ram_gib_ = 0.0;
    double load_avail_commit_gib_ = 0.0;
    uint32_t load_l2_slots_ = 0u;
    uint32_t load_l2_pinned_slots_ = 0u;
    uint32_t load_l1_slots_ = 0u;
    uint64_t dma_h2d_banks_ = 0;
    uint64_t dma_h2d_bytes_ = 0;
    uint64_t dma_h2d_overlapped_banks_ = 0;
    double dma_h2d_wait_ms_ = 0.0;
    int32_t cur_seq_pos_ = 0;
    std::vector<int32_t> token_history_;
    std::vector<uint8_t> dead_history_;
    std::array<TurnCheckpoint, kTurnCheckpointSlots> turn_checkpoints_{};
    uint64_t turn_cp_seq_ = 0;
    uint64_t l1_hits_ = 0;
    uint64_t l2_hits_ = 0;
    uint64_t l3_hits_ = 0;
    bool open_ = false;
};

}  // namespace archi_ds4
