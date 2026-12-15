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
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <numeric>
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
#include "ds4/kernels/engram_ds4_b70.hpp"
#include "ds4/kernels/fp4_e2m1_common_b70.hpp"
#include "ds4/kernels/mhc_sinkhorn_b70.hpp"
#include "ds4/memory/ds4_arena_source.hpp"
#include "ds4/memory/ds4_engram_reader.hpp"
#include "ds4/memory/ds4_io_common.hpp"
#include "ds4/memory/dual_nvme_expert_reader.hpp"
#include "ds4/oracle/ds4_gold_format.hpp"
#include "ds4/oracle/ds4_math_core.hpp"
#include "runtime/eviction_guard_b70.hpp"

namespace archi_ds4 {

using namespace archi_own::ds4_io;
using namespace archi_own::ds4_math;
using namespace archi_own::ds4_gold;
using namespace archi_own::ds4_sycl;

/// Lightweight persistent CPU thread pool for zero-overhead Zen 5 AVX-512 pcie_split Decode co-execution.
class Ds4CpuPool {
public:
    Ds4CpuPool() = default;
    ~Ds4CpuPool() { stop(); }
    Ds4CpuPool(const Ds4CpuPool&) = delete;
    Ds4CpuPool& operator=(const Ds4CpuPool&) = delete;

    void start(int n_threads) {
        stop();
        const int nt = (std::max)(1, n_threads);
        n_threads_ = nt;
        if (nt <= 1) return;
        stop_ = false;
        gen_ = 0;
        workers_.reserve((size_t) nt - 1u);
        for (int tid = 1; tid < nt; ++tid) {
            workers_.emplace_back([this, tid]() { worker_loop(tid); });
        }
    }

    void stop() {
        if (!workers_.empty()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
                ++gen_;
            }
            cv_.notify_all();
            for (auto& w : workers_) if (w.joinable()) w.join();
            workers_.clear();
        }
        n_threads_ = 1;
    }

    int size() const noexcept { return n_threads_; }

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
        {
            std::lock_guard<std::mutex> lk(mu_);
            task_fn_ = thunk;
            task_ctx_ = &fn;
            task_active_ = nt;
            task_total_ = total;
            pending_.store(nt - 1, std::memory_order_relaxed);
            ++gen_;
        }
        cv_.notify_all();
        thunk(&fn, 0, nt, total);
        while (pending_.load(std::memory_order_acquire) != 0) {
            std::this_thread::yield();
        }
    }

private:
    void worker_loop(int tid) {
        uint64_t my_gen = 0;
        for (;;) {
            void (*fn)(void*, int, int, int) = nullptr;
            void* ctx = nullptr;
            int n_act = 0, tot = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return stop_ || gen_ != my_gen; });
                if (stop_) return;
                my_gen = gen_;
                fn = task_fn_;
                ctx = task_ctx_;
                n_act = task_active_;
                tot = task_total_;
            }
            if (tid < n_act && fn != nullptr) {
                fn(ctx, tid, n_act, tot);
                pending_.fetch_sub(1, std::memory_order_release);
            }
        }
    }

    int n_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stop_ = false;
    uint64_t gen_ = 0;
    void (*task_fn_)(void*, int, int, int) = nullptr;
    void* task_ctx_ = nullptr;
    int task_active_ = 0;
    int task_total_ = 0;
    std::atomic<int> pending_{0};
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
    std::string mirror_experts_path;
    std::string engram_gguf_path;
    int32_t l1_slots = -1;            // -1 = auto from VRAM free margin, 0 = none, >0 = explicit
    double l2_budget_gb = 32.0;       // Host DDR5 VirtualLock slab budget in GiB
    uint32_t max_ctx = 32768u;        // Maximum KV cache context tokens
    uint32_t prefill_chunk = 1024u;   // Max chunk tokens for XMX batch prefill
    int cpu_threads = 0;              // 0 = auto (hardware_concurrency / 2, capped at 16)
    bool enable_pcie_split = true;    // Run L2 DDR5 experts on Zen 5 AVX-512 in parallel with L1 GPU during Decode
    bool enable_xmx_prefill = true;   // Use row-scaled FP16 XMX joint_matrix for T >= 16 prefill GEMMs
    bool disable_global_kv = false;   // Ablation switch (SWA-128 only)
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
    double prefill_ms = 0.0;
    double prefill_tok_s = 0.0;
    double decode_ms = 0.0;
    double decode_tok_s = 0.0;
    double decode_ms_per_tok = 0.0;
    uint64_t l1_hits = 0;
    uint64_t l2_hits = 0;
    uint64_t l3_hits = 0;
    double ws_start_gib = 0.0;
    double ws_end_gib = 0.0;
    double ws_bloat_gib = 0.0;
    double pagefile_delta_mib = 0.0;
    std::vector<int32_t> generated_tokens;
};

class Ds4Engine {
public:
    Ds4Engine() = default;
    ~Ds4Engine() { close(); }
    Ds4Engine(const Ds4Engine&) = delete;
    Ds4Engine& operator=(const Ds4Engine&) = delete;

    bool open(const Ds4EngineConfig& cfg, std::string& err) {
        close();
        cfg_ = cfg;
        if (cfg_.cpu_threads <= 0) {
            const int hw = (int) (std::max)(1u, std::thread::hardware_concurrency());
            cfg_.cpu_threads = (std::min)(16, (std::max)(1, hw / 2));
        }

        // 1. Select best SYCL GPU device (prefer Intel discrete B70 / Arc GPU, fallback to any GPU).
        try {
            sycl::device chosen = select_sycl_device();
            q_ = std::make_unique<sycl::queue>(chosen, sycl::property::queue::in_order{});
            device_name_ = chosen.get_info<sycl::info::device::name>();
            device_global_mem_ = chosen.get_info<sycl::info::device::global_mem_size>();
            is_integrated_gpu_ = is_device_integrated(chosen);
            if (cfg_.verbose) {
                std::fprintf(stderr, "[ds4-engine] SYCL device: %s (VRAM=%.2f GiB, UMA=%d, AVX512=%d)\n",
                             device_name_.c_str(), (double) device_global_mem_ / (1024.0 * 1024.0 * 1024.0),
                             is_integrated_gpu_ ? 1 : 0, archi_own::ds4_cpu::cpu_has_avx512_ds4() ? 1 : 0);
            }
        } catch (const std::exception& ex) {
            err = std::string("Ds4Engine: SYCL queue init failed: ") + ex.what();
            return false;
        }

        // 2. Parse pack metadata & model_config.json.
        if (!Ds4ArenaSource::parse_pack_metadata(cfg_.pack_dir, meta_, err)) return false;
        parse_hparams(cfg_.pack_dir);

        // 3. Load dense.bin tensors (token_embd -> host RAM, all others -> B70 VRAM).
        if (!load_dense_weights(err)) {
            close();
            return false;
        }

        // 4. Allocate KV caches (4 CSA2 sources + 40 SWA rings) and device scratch buffers.
        if (!alloc_kv_and_scratch(err)) {
            close();
            return false;
        }

        // 5. Decide L1 VRAM slot count within safe VRAM headroom (>= 3.5 GiB reserved on B70).
        uint32_t l1_n = compute_safe_l1_slots();

        // 6. Open 3-tier Ds4ArenaSource (L1 rank reservation + L2 VirtualLock DDR5 slabs + L3 Dual-NVMe).
        Ds4ArenaConfig acfg{};
        acfg.l1_slot_count = l1_n;
        acfg.l2_budget_bytes = (uint64_t) ((std::max)(0.0, cfg_.l2_budget_gb) * 1024.0 * 1024.0 * 1024.0);
        acfg.l2_slab_bytes = 128ull << 20;
        acfg.l2_load_workers = 4;
        acfg.try_virtual_lock = true;
        if (!arena_.open(cfg_.pack_dir, cfg_.mirror_experts_path, acfg, err)) {
            close();
            return false;
        }

        // 7. Direct-load L1 hot experts into B70 VRAM slot pool.
        if (l1_n > 0u) {
            if (!load_l1_vram_experts(l1_n, err)) {
                close();
                return false;
            }
        }

        // 8. Open 48-head Engram Q5_K reader (P0-2 fixed) if provided.
        if (!cfg_.engram_gguf_path.empty()) {
            Ds4EngramConfig ecfg{};
            ecfg.lru_cache_max_bytes = 256ull << 20;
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

        // 9. Arm unmodified AD-492 ServeEvictionGuard<SyclDs4Ops, Ds4ArenaSource> & persistent CPU pool.
        cpu_pool_.start(cfg_.cpu_threads);
        SyclDs4Ops::active_queue() = q_.get();
        SyclDs4Ops::progress().beats.store(0);
        SyclDs4Ops::progress().busy.store(false);
        eviction_guard_ = std::make_unique<Ds4ServeEvictionGuard<SyclDs4Ops>>(arena_, is_integrated_gpu_);

        if (cfg_.verbose) {
            const auto st = arena_.stats();
            std::fprintf(stderr,
                         "[ds4-engine] READY: dense_vram=%.2f GiB, L1=%u (%.2f GiB), L2=%u (%.2f GiB), L3=%u, "
                         "guard=%d, mirror=%d\n",
                         (double) dense_vram_bytes_ / (1024.0 * 1024.0 * 1024.0),
                         st.l1_experts, (double) l1_vram_bytes_ / (1024.0 * 1024.0 * 1024.0),
                         st.l2_experts, (double) st.l2_committed_bytes / (1024.0 * 1024.0 * 1024.0),
                         st.l3_experts, eviction_guard_->active() ? 1 : 0,
                         arena_.l3_reader().integrity_report().mirror_healthy ? 1 : 0);
        }

        open_ = true;
        return true;
    }

    void close() {
        open_ = false;
        cpu_pool_.stop();
        eviction_guard_.reset();
        SyclDs4Ops::active_queue() = nullptr;
        engram_reader_.close();
        has_engram_ = false;

        if (q_) {
            try { q_->wait(); } catch (...) {}
            free_device_resources();
        }
        arena_.close();
        for (uint8_t* p : l3_host_slabs_) free_aligned_slab(p);
        l3_host_slabs_.clear();
        token_embd_host_.clear();
        dense_dev_.clear();
        l1_dev_ptrs_.clear();
        q_.reset();
    }

    const Ds4HyperParams& hparams() const noexcept { return hp_; }
    const Ds4ArenaSource& arena() const noexcept { return arena_; }
    const std::string& device_name() const noexcept { return device_name_; }
    uint64_t dense_vram_bytes() const noexcept { return dense_vram_bytes_; }
    uint64_t l1_vram_bytes() const noexcept { return l1_vram_bytes_; }
    uint64_t scratch_vram_bytes() const noexcept { return scratch_vram_bytes_; }

    void set_xmx_prefill(bool on) noexcept { cfg_.enable_xmx_prefill = on; }
    bool xmx_prefill() const noexcept { return cfg_.enable_xmx_prefill; }

    void reset_kv_state() {
        cur_seq_pos_ = 0;
        token_history_.clear();
        dead_history_.clear();
        for (auto& kv : kv_caches_) {
            kv.n_entries = 0;
            kv.has_staged = false;
        }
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
                               tc, (int32_t) pos0, /*prune_ced_last_tok=*/false,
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
                if (!forward_chunk(tokens.data() + pos0, nullptr, tc, (int32_t) pos0, false, eval_local, lg, nullptr, err)) {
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
                if (!forward_chunk(tokens.data() + pos0, nullptr, tc, (int32_t) pos0, false, empty_eval, lg, nullptr, err)) {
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
            if (!forward_chunk(tokens.data() + pos, nullptr, 1u, (int32_t) pos, false, single_eval, dec_lg, nullptr, err)) {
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

    /// Strict DSpark-OFF Decode benchmark (1024-tok XMX Prefill + N sequential greedy decode tokens + WS/swap check).
    bool run_bench_decode(const std::vector<int32_t>& prompt_tokens, uint32_t decode_steps,
                          Ds4BenchDecodeResult& out, std::string& err) {
        if (!open_) { err = "Ds4Engine: not open"; return false; }
        reset_kv_state();
        out = Ds4BenchDecodeResult{};
        out.prompt_tokens = (uint32_t) prompt_tokens.size();
        out.decode_steps = decode_steps;
        l1_hits_ = l2_hits_ = l3_hits_ = 0;

        eviction_guard_->request_begin();
        SyclDs4Ops::progress().busy.store(true);

        const auto pm0 = sample_process_mem();
        out.ws_start_gib = (double) pm0.working_set_bytes / (1024.0 * 1024.0 * 1024.0);
        const auto t_p0 = std::chrono::steady_clock::now();

        const size_t T = prompt_tokens.size();
        const uint32_t chunk_max = (std::max)(1u, cfg_.prefill_chunk);
        std::vector<float> last_logits;
        for (size_t pos0 = 0; pos0 < T; pos0 += chunk_max) {
            const uint32_t tc = (uint32_t) (std::min<size_t>)(chunk_max, T - pos0);
            const bool is_last_chunk = (pos0 + tc == T);
            std::vector<int32_t> eval_local;
            if (is_last_chunk) eval_local.push_back((int32_t) (tc - 1u));
            // Note: CED L21..39 pruning is safe on the last chunk when only the final token's logits are requested!
            if (!forward_chunk(prompt_tokens.data() + pos0, nullptr, tc, (int32_t) pos0,
                               /*prune_ced_last_tok=*/false, eval_local, last_logits, nullptr, err)) {
                SyclDs4Ops::progress().busy.store(false);
                eviction_guard_->request_end();
                return false;
            }
        }
        q_->wait();
        const auto t_p1 = std::chrono::steady_clock::now();
        out.prefill_ms = std::chrono::duration<double, std::milli>(t_p1 - t_p0).count();
        out.prefill_tok_s = (out.prefill_ms > 0.0) ? ((double) T * 1000.0 / out.prefill_ms) : 0.0;

        auto argmax_tok = [&](const std::vector<float>& lg) -> int32_t {
            int32_t best = 0;
            float bv = lg[0];
            for (uint32_t v = 1; v < hp_.vocab_size; ++v) {
                if (lg[v] > bv) { bv = lg[v]; best = (int32_t) v; }
            }
            return best;
        };

        int32_t next_tok = argmax_tok(last_logits);
        out.generated_tokens.push_back(next_tok);

        // Reset hit counters to measure pure Decode distribution.
        l1_hits_ = l2_hits_ = l3_hits_ = 0;
        const auto pm_d0 = sample_process_mem();
        const auto t_d0 = std::chrono::steady_clock::now();
        const std::vector<int32_t> single_eval{0};
        for (uint32_t s = 1; s < decode_steps; ++s) {
            const int32_t pos = (int32_t) (T + s - 1u);
            if (!forward_chunk(&next_tok, nullptr, 1u, pos, false, single_eval, last_logits, nullptr, err)) {
                SyclDs4Ops::progress().busy.store(false);
                eviction_guard_->request_end();
                return false;
            }
            next_tok = argmax_tok(last_logits);
            out.generated_tokens.push_back(next_tok);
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
        out.ws_start_gib = (double) pm_d0.working_set_bytes / (1024.0 * 1024.0 * 1024.0);
        out.ws_end_gib = (double) pm_d1.working_set_bytes / (1024.0 * 1024.0 * 1024.0);
        out.ws_bloat_gib = (pm_d1.working_set_bytes > pm_d0.working_set_bytes)
                               ? ((double) (pm_d1.working_set_bytes - pm_d0.working_set_bytes) / (1024.0 * 1024.0 * 1024.0))
                               : 0.0;
        out.pagefile_delta_mib = (pm_d1.private_bytes > pm_d0.private_bytes)
                                     ? ((double) (pm_d1.private_bytes - pm_d0.private_bytes) / (1024.0 * 1024.0))
                                     : 0.0;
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
        const std::string dense_path = (std::filesystem::path(cfg_.pack_dir) / "dense.bin").string();
        std::ifstream f(dense_path, std::ios::binary);
        if (!f) { err = "Ds4Engine: cannot open " + dense_path; return false; }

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

        std::vector<uint8_t> host_buf;
        std::vector<float> f32_buf;
        for (const auto& t : meta_.dense_tensors) {
            f.seekg((std::streamoff) t.offset, std::ios::beg);
            if (t.name == "token_embd.weight") {
                token_embd_host_.resize((size_t) t.nbytes);
                if (!f.read(reinterpret_cast<char*>(token_embd_host_.data()), (std::streamsize) t.nbytes)) {
                    err = "Ds4Engine: failed reading token_embd.weight";
                    return false;
                }
                token_embd_type_ = t.ggml_type;
                token_embd_row_bytes_ = own::cpu::traits::row_size(t.ggml_type, (int64_t) hp_.d_model);
                continue;
            }
            host_buf.resize((size_t) t.nbytes);
            if (!f.read(reinterpret_cast<char*>(host_buf.data()), (std::streamsize) t.nbytes)) {
                err = "Ds4Engine: failed reading dense tensor " + t.name;
                return false;
            }
            DevTensor dt{};
            dt.dims = t.dims;
            if (is_f32_small_param(t.name) && t.ggml_type != 0) {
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
            dense_dev_[t.name] = std::move(dt);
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

        // Engram buffers (micro_t = 64 -> 64 * 25600 * 4 B = 6.25 MiB)
        const uint32_t ple_in = hp_.ple_heads_per_layer * hp_.ple_dim;
        dev_eng_raw_ = sycl::malloc_device<uint8_t>((size_t) kMicroT * hp_.ple_heads_per_layer * 176u, *q_);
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

        // MoE buffers
        dev_router_logits_ = alloc_f((size_t) C * hp_.n_expert);
        dev_router_ids_ = alloc_i((size_t) C * hp_.expert_used);
        dev_router_wts_ = alloc_f((size_t) C * hp_.expert_used);
        dev_pinned_router_ = sycl::malloc_device<int16_t>((size_t) C * hp_.expert_used, *q_);
        dev_exp_x_ = alloc_f((size_t) C * D);
        dev_exp_gate_ = alloc_f((size_t) C * hp_.d_ff);
        dev_exp_up_ = alloc_f((size_t) C * hp_.d_ff);
        dev_exp_out_ = alloc_f((size_t) C * D);
        dev_exp_tok_ids_ = alloc_i(C);
        dev_exp_tok_wts_ = alloc_f(C);
        dev_logits_out_ = alloc_f((size_t) kMicroT * hp_.vocab_size);

        // L3/L2 GPU staging slots (6 concurrent experts for Decode / Prefill staging)
        max_expert_stride_ = 4096u;
        for (const auto& lm : meta_.layers) max_expert_stride_ = (std::max)(max_expert_stride_, lm.stride_bytes);
        dev_exp_stage_ = sycl::malloc_device<uint8_t>((size_t) hp_.expert_used * max_expert_stride_, *q_);
        scratch_vram_bytes_ += (uint64_t) hp_.expert_used * max_expert_stride_;
        l3_host_slabs_.resize(hp_.expert_used, nullptr);
        for (uint32_t k = 0; k < hp_.expert_used; ++k) {
            l3_host_slabs_[k] = static_cast<uint8_t*>(alloc_aligned_slab(max_expert_stride_));
            if (!l3_host_slabs_[k]) { err = "VirtualAlloc failed for L3 host staging slab"; return false; }
        }

        // XMX FP16 scratch (w_f16: 16384 * 5120 * 2 B = 160 MiB; x_f16: C * 8192 * 2 B = 16 MiB)
        const size_t xmx_w_elems = 16384ull * 5120ull;
        const size_t xmx_x_elems = (size_t) C * (std::max<uint32_t>)(8192u, hp_.d_model);
        if (!xmx_scratch_.alloc(*q_, xmx_w_elems, xmx_x_elems, C)) {
            err = "VRAM OOM for XMX FP16 scratch";
            return false;
        }
        scratch_vram_bytes_ += (xmx_w_elems + xmx_x_elems) * sizeof(sycl::half) + (size_t) C * sizeof(float);

        if (!dev_H_ || !dev_q_micro_ || !dev_o_micro_ || !dev_idx_scores_ || !dev_exp_stage_ || !dev_logits_out_) {
            err = "VRAM OOM allocating DS4 device scratch buffers";
            return false;
        }
        return true;
    }

    uint32_t compute_safe_l1_slots() const noexcept {
        if (cfg_.l1_slots >= 0) {
            return (uint32_t) (std::min<size_t>)((size_t) cfg_.l1_slots, meta_.ranked.size());
        }
        // Keep >= 4.0 GiB VRAM reserve for driver / display / fragmentation safety on B70 (32 GiB).
        const uint64_t reserve = is_integrated_gpu_ ? (8ull << 30) : (4ull << 30);
        const uint64_t used = dense_vram_bytes_ + scratch_vram_bytes_ + reserve;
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
            items.push_back(L1Item{l, e, meta_.expert_offset(l, e), stride, dst});
        }

        // Sort in ascending file offset for fast sequential NVMe streaming into VRAM.
        std::sort(items.begin(), items.end(),
                  [](const L1Item& a, const L1Item& b) { return a.file_offset < b.file_offset; });

        // Batch read 6 experts at a time via DualNvmeExpertReader and copy to VRAM.
        const size_t batch = l3_host_slabs_.size();
        std::vector<ReadReq> reqs;
        reqs.reserve(batch);
        for (size_t i = 0; i < items.size(); i += batch) {
            const size_t nb = (std::min)(batch, items.size() - i);
            reqs.clear();
            for (size_t k = 0; k < nb; ++k) {
                const auto& it = items[i + k];
                ReadReq rq{};
                rq.file_offset = it.file_offset;
                rq.stride_bytes = it.stride_bytes;
                rq.blob_bytes = meta_.expert_blob(it.layer);
                rq.dst = l3_host_slabs_[k];
                rq.layer = it.layer;
                rq.expert = it.expert;
                reqs.push_back(rq);
            }
            if (!arena_.l3_reader().read_batch_async(reqs.data(), reqs.size())) {
                err = "Ds4Engine: failed loading L1 VRAM experts from DualNvmeExpertReader";
                return false;
            }
            for (size_t k = 0; k < nb; ++k) {
                q_->memcpy(items[i + k].dev_dst, l3_host_slabs_[k], items[i + k].stride_bytes);
            }
            q_->wait();
        }
        return true;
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
        freep(dev_exp_stage_);
        dense_vram_bytes_ = 0;
        l1_vram_bytes_ = 0;
        scratch_vram_bytes_ = 0;
    }

    /// Helper: dense matmul `Y[T, N] = X[T, K] @ W^T` from VRAM-resident `DevTensor`.
    bool dense_mm(const std::string& name, const float* X, float* Y, uint32_t T, uint32_t N, uint32_t K,
                  uint32_t x_stride, uint32_t y_stride, bool acc, bool allow_xmx, std::string& err) {
        const DevTensor* dt = find_dense(name);
        if (!dt) { err = "Ds4Engine: missing dense tensor " + name; return false; }
        const size_t rb = own::cpu::traits::row_size(dt->ggml_type, (int64_t) K);
        launch_ds4_matmul(*q_, dt->ptr, rb, dt->ggml_type, X, Y, T, N, K, x_stride, y_stride, acc,
                          &xmx_scratch_, allow_xmx && cfg_.enable_xmx_prefill);
        return true;
    }

    int kv_slot_for(int32_t layer) const noexcept {
        int slot = -1;
        for (size_t i = 0; i < hp_.kv_source_layers.size(); ++i) {
            if (hp_.kv_source_layers[i] <= layer) slot = (int) i;
        }
        return slot;
    }

    /// Unified causal chunk forward pass for BOTH Prefill (tc <= 1024) and Decode (tc == 1).
    bool forward_chunk(const int32_t* tokens, const uint8_t* is_dead_in, uint32_t tc, int32_t pos0,
                       bool prune_ced_last_tok, const std::vector<int32_t>& eval_local_pos,
                       std::vector<float>& eval_logits_out, ChunkHooks* hooks, std::string& err) {
        const uint32_t D = hp_.d_model;
        const uint32_t HC = hp_.hc_count;
        const uint32_t D_hc = HC * D;
        constexpr uint32_t kMicroT = 64u;

        // Append tokens to history (needed by Engram N-gram lookback across chunks/decode steps!).
        if ((int32_t) token_history_.size() != pos0) {
            err = "Ds4Engine: non-contiguous pos0 (" + std::to_string(pos0) + " vs " + std::to_string(token_history_.size()) + ")";
            return false;
        }
        token_history_.insert(token_history_.end(), tokens, tokens + tc);
        if (is_dead_in != nullptr) dead_history_.insert(dead_history_.end(), is_dead_in, is_dead_in + tc);
        else dead_history_.insert(dead_history_.end(), tc, 0u);

        // Precompute 48-head Engram row IDs for this chunk at window start (uses history for lookback!).
        std::vector<uint32_t> chunk_engram_rows;
        if (has_engram_) {
            const size_t total_t = token_history_.size();
            std::vector<uint32_t> all_rows(total_t * kDs4EngramHeads);
            // Only need lookback up to max_ngram-1 (2) before pos0 -> slice window [win0 .. total_t).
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

        // Embed chunk tokens on host -> upload replicated 4-stream H [tc, 4, D] + pre_prev = [1, 0, 0, 0].
        {
            std::vector<float> h_host((size_t) tc * D_hc);
            std::vector<float> row_f32(D);
            std::vector<float> pre_host((size_t) tc * HC, 0.0f);
            for (uint32_t t = 0; t < tc; ++t) {
                const int32_t tok = tokens[t];
                if (tok < 0 || (uint32_t) tok >= hp_.vocab_size) { err = "token out of range"; return false; }
                own::cpu::traits::to_float(token_embd_type_,
                                           token_embd_host_.data() + (size_t) tok * token_embd_row_bytes_,
                                           row_f32.data(), (int64_t) D);
                for (uint32_t c = 0; c < HC; ++c) {
                    std::memcpy(h_host.data() + (size_t) t * D_hc + (size_t) c * D, row_f32.data(), D * sizeof(float));
                }
                pre_host[(size_t) t * HC + 0u] = 1.0f;
            }
            q_->memcpy(dev_H_, h_host.data(), h_host.size() * sizeof(float));
            q_->memcpy(dev_pre_prev_, pre_host.data(), pre_host.size() * sizeof(float));
            q_->memcpy(dev_is_dead_, dead_history_.data() + pos0, tc);
            q_->wait();  // ensure host vectors stay alive until DMA completes
        }

        // Track whether L20 coarse candidate blocks are active for this chunk.
        bool cand_active_l20 = false;
        uint32_t cur_tc = tc;
        int32_t cur_pos0 = pos0;

        for (uint32_t L = 0; L < hp_.n_layers; ++L) {
            SyclDs4Ops::progress().beats.fetch_add(1, std::memory_order_relaxed);
            const std::string pfx = "blk." + std::to_string(L) + ".";
            const int32_t ratio = hp_.compress_ratio((int32_t) L);
            const bool is_kv_src = hp_.is_kv_source((int32_t) L);
            const bool is_idx_src = hp_.is_idx_source((int32_t) L);
            const int32_t ple_slot = hp_.ple_slot_for((int32_t) L);
            const float* inv_freq = (ratio == 0) ? dev_inv_freq_r0_ : dev_inv_freq_comp_;
            const int kv_slot = kv_slot_for((int32_t) L);

            // Optional P0-9 CED L21..39 pruning (ONLY when explicitly enabled for prompt last-token generation, NEVER for KL parity!).
            if (prune_ced_last_tok && L == (uint32_t) (hp_.cand_source_layer + 1) && cur_tc > 1u) {
                const uint32_t last_i = cur_tc - 1u;
                q_->memcpy(dev_H_, dev_H_ + (size_t) last_i * D_hc, D_hc * sizeof(float));
                q_->memcpy(dev_pre_prev_, dev_pre_prev_ + (size_t) last_i * HC, HC * sizeof(float));
                q_->memcpy(dev_is_dead_, dev_is_dead_ + last_i, 1u);
                if (cand_active_l20) {
                    q_->memcpy(dev_cand_blocks_l20_, dev_cand_blocks_l20_ + (size_t) last_i * hp_.cand_top_k_blocks,
                               hp_.cand_top_k_blocks * sizeof(int32_t));
                    q_->memcpy(dev_cand_cnt_l20_, dev_cand_cnt_l20_ + last_i, sizeof(int32_t));
                }
                q_->memcpy(dev_active_idx_, dev_active_idx_ + (size_t) last_i * hp_.idx_top_k,
                           hp_.idx_top_k * sizeof(int32_t));
                q_->memcpy(dev_active_cnt_, dev_active_cnt_ + last_i, sizeof(int32_t));
                cur_pos0 += (int32_t) last_i;
                cur_tc = 1u;
            }

            // ---- (A) Engram injection at L01 & L14 start (P0-6) with window-head X: temporal separation gate ----
            if (ple_slot >= 0 && has_engram_) {
                const uint32_t n_h = hp_.ple_heads_per_layer;  // 24
                const uint32_t ple_in = n_h * hp_.ple_dim;     // 6144
                const uint32_t rb_eng = engram_reader_.config().row_bytes;
                const DevTensor* eng_gate = find_dense(pfx + "engram_gate.weight");
                if (!eng_gate) { err = "missing engram_gate.weight"; return false; }

                // Activate window-head temporal separation gate on DualNvmeExpertReader while fetching from X: Engram!
                arena_.l3_reader().set_engram_gate_active(true);
                std::vector<uint32_t> m_rows;
                std::vector<uint8_t> m_raw;
                for (uint32_t t0 = 0; t0 < cur_tc; t0 += kMicroT) {
                    const uint32_t mc = (std::min)(kMicroT, cur_tc - t0);
                    m_rows.resize((size_t) mc * n_h);
                    for (uint32_t i = 0; i < mc; ++i) {
                        const uint32_t* src = chunk_engram_rows.data() +
                                              (size_t) (t0 + i) * kDs4EngramHeads + (size_t) ple_slot * n_h;
                        std::memcpy(m_rows.data() + (size_t) i * n_h, src, n_h * sizeof(uint32_t));
                    }
                    m_raw.resize((size_t) mc * n_h * rb_eng);
                    if (!engram_reader_.fetch_rows_sync(m_rows.data(), m_rows.size(), m_raw.data())) {
                        arena_.l3_reader().set_engram_gate_active(false);
                        err = "Ds4Engine: Engram fetch failed at L" + std::to_string(L);
                        return false;
                    }
                    q_->memcpy(dev_eng_raw_, m_raw.data(), m_raw.size()).wait();  // prevent next micro-chunk overwrite during DMA
                    launch_engram_dequant_q5k(*q_, dev_eng_raw_, dev_eng_f32_, mc * n_h);
                    if (!dense_mm(pfx + "engram_kv.weight", dev_eng_f32_, dev_eng_kv_, mc, (HC + 1u) * D, ple_in,
                                  ple_in, (HC + 1u) * D, false, /*allow_xmx=*/true, err)) {
                        arena_.l3_reader().set_engram_gate_active(false);
                        return false;
                    }
                    launch_engram_gate_apply(*q_, dev_H_ + (size_t) t0 * D_hc, dev_eng_kv_,
                                             reinterpret_cast<const float*>(eng_gate->ptr),
                                             dev_is_dead_ + t0, mc, HC, D, hp_.rms_eps);
                }
                arena_.l3_reader().set_engram_gate_active(false);
            }

            // ---- (B) Attention sub-layer: lagged collapse + hc_attn_mix ----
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

            launch_mhc_collapse(*q_, dev_H_, dev_pre_prev_, dev_x_in_, cur_tc, HC, D);
            {
                const DevTensor* fn = find_dense(pfx + "hc_attn_fn.weight");
                const DevTensor* bs = find_dense(pfx + "hc_attn_base.weight");
                const DevTensor* sc = find_dense(pfx + "hc_attn_scale.weight");
                const DevTensor* an = find_dense(pfx + "attn_norm.weight");
                if (!fn || !bs || !sc || !an) { err = "missing attn mHC/norm tensors"; return false; }
                launch_mhc_compute_mix(*q_, dev_H_, reinterpret_cast<const float*>(fn->ptr),
                                       reinterpret_cast<const float*>(bs->ptr),
                                       reinterpret_cast<const float*>(sc->ptr),
                                       dev_mix_pre_, dev_mix_post_, dev_mix_comb_,
                                       cur_tc, D_hc, hp_.rms_eps, hp_.hc_eps, hp_.sinkhorn_iters);
                launch_rms_norm_rows(*q_, dev_x_in_, reinterpret_cast<const float*>(an->ptr),
                                     dev_h_norm_, cur_tc, D, hp_.rms_eps);
            }

            // Q_a -> Q_a_norm
            {
                const DevTensor* qan = find_dense(pfx + "attn_q_a_norm.weight");
                if (!qan) { err = "missing attn_q_a_norm"; return false; }
                if (!dense_mm(pfx + "attn_q_a.weight", dev_h_norm_, dev_qa_norm_, cur_tc, hp_.q_lora_rank, D,
                              D, hp_.q_lora_rank, false, /*allow_xmx=*/true, err)) return false;
                launch_rms_norm_rows(*q_, dev_qa_norm_, reinterpret_cast<const float*>(qan->ptr),
                                     dev_qa_norm_, cur_tc, hp_.q_lora_rank, hp_.rms_eps);
            }

            // SWA-128 KV: h_norm @ attn_kv^T -> rms_norm -> tail 64d RoPE (at cur_pos0 + t)
            {
                const DevTensor* kvn = find_dense(pfx + "attn_kv_a_norm.weight");
                if (!kvn) { err = "missing attn_kv_a_norm"; return false; }
                if (!dense_mm(pfx + "attn_kv.weight", dev_h_norm_, dev_swa_chunk_, cur_tc, hp_.d_kv, D,
                              D, hp_.d_kv, false, /*allow_xmx=*/true, err)) return false;
                launch_rms_norm_rows(*q_, dev_swa_chunk_, reinterpret_cast<const float*>(kvn->ptr),
                                     dev_swa_chunk_, cur_tc, hp_.d_kv, hp_.rms_eps);
                launch_tail_rope(*q_, dev_swa_chunk_, inv_freq, cur_tc, 1u, hp_.d_kv, hp_.rope_dim,
                                 cur_pos0, 1, /*inverse=*/false);
            }

            // ---- (B1) Global KV & Indexer K update (KV source layers L02, L08, L14, L20) ----
            if (is_kv_src && kv_slot >= 0) {
                Csa2SourceKvCache& kv = kv_caches_[(size_t) kv_slot];
                const DevTensor* cnorm = find_dense(pfx + "attn_compressor_norm.weight");
                const DevTensor* ikn = find_dense(pfx + "indexer.k_norm.weight");
                if (!cnorm || !ikn) { err = "missing compressor/indexer k_norm"; return false; }

                if (!dense_mm(pfx + "attn_compressor_kv.weight", dev_h_norm_, dev_ckv_, cur_tc, hp_.d_kv, D,
                              D, hp_.d_kv, false, /*allow_xmx=*/false, err)) return false;

                uint32_t n_new = 0;
                const uint32_t entry0 = kv.n_entries;
                if (ratio == 2) {
                    if (!dense_mm(pfx + "attn_compressor_gate.weight", dev_h_norm_, dev_cgate_, cur_tc, hp_.d_kv, D,
                                  D, hp_.d_kv, false, /*allow_xmx=*/false, err)) return false;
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
                    if (!dense_mm(pfx + "indexer.attn_k.weight", dev_comp_latent_, dev_idx_k_tmp_,
                                  n_new, hp_.idx_key_length, hp_.d_kv, hp_.d_kv, hp_.idx_key_length,
                                  false, /*allow_xmx=*/false, err)) return false;
                    launch_rms_norm_rows(*q_, dev_idx_k_tmp_, reinterpret_cast<const float*>(ikn->ptr),
                                         dev_idx_k_tmp_, n_new, hp_.idx_key_length, hp_.rms_eps);
                    launch_tail_rope(*q_, dev_idx_k_tmp_, inv_freq, n_new, 1u, hp_.idx_key_length, hp_.rope_dim,
                                     (int32_t) entry0 * ratio, ratio, /*inverse=*/false);
                    launch_quant_indexer_k_fp4(*q_, dev_idx_k_tmp_, kv, entry0, n_new);

                    // Global KV: tail RoPE at entry*ratio, then FP4 E2M1+E4M3FN!
                    launch_tail_rope(*q_, dev_comp_latent_, inv_freq, n_new, 1u, hp_.d_kv, hp_.rope_dim,
                                     (int32_t) entry0 * ratio, ratio, /*inverse=*/false);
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
                    if (!dense_mm(pfx + "indexer.proj.weight", dev_h_norm_, dev_iw_, cur_tc, hp_.idx_head_count, D,
                                  D, hp_.idx_head_count, false, /*allow_xmx=*/false, err)) return false;
                    launch_scale_inplace(*q_, dev_iw_, (size_t) cur_tc * hp_.idx_head_count, proj_scale);

                    const uint32_t max_n_vis = (uint32_t) ((cur_pos0 + (int32_t) cur_tc) / ratio);
                    const uint32_t max_n_blks = (max_n_vis > 0u) ? ((max_n_vis + hp_.cand_block_size - 1u) / hp_.cand_block_size) : 0u;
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
                        if (!dense_mm(pfx + "indexer.attn_q_b.weight", dev_qa_norm_ + (size_t) t0 * hp_.q_lora_rank,
                                      dev_iq_, mc, iq_dim, hp_.q_lora_rank, hp_.q_lora_rank, iq_dim,
                                      false, /*allow_xmx=*/false, err)) return false;
                        launch_tail_rope(*q_, dev_iq_, inv_freq, mc, hp_.idx_head_count, hp_.idx_key_length, hp_.rope_dim,
                                         m_pos0, 1, /*inverse=*/false);

                        if (max_n_vis == 0u) {
                            q_->memset(dev_active_cnt_ + t0, 0, mc * sizeof(int32_t));
                            continue;
                        }

                        if (do_coarse && cand_active_l20) {
                            launch_indexer_score_all(*q_, dev_iq_, dev_iw_ + (size_t) t0 * hp_.idx_head_count,
                                                     kv, dev_idx_scores_, mc, hp_.idx_head_count, max_n_vis, m_pos0, ratio);
                            launch_indexer_block_max(*q_, dev_idx_scores_, dev_idx_blk_scores_, mc, max_n_vis,
                                                     max_n_blks, hp_.cand_block_size, m_pos0, ratio);
                            launch_radix_topk_gpu(*q_, dev_idx_blk_scores_, nullptr,
                                                  dev_cand_blocks_l20_ + (size_t) t0 * hp_.cand_top_k_blocks,
                                                  dev_cand_cnt_l20_ + t0, mc, max_n_blks, hp_.cand_top_k_blocks,
                                                  m_pos0, /*count_mode=*/2, ratio, hp_.cand_block_size, 0u);
                            launch_indexer_gather_block_scores(*q_, dev_idx_scores_,
                                                               dev_cand_blocks_l20_ + (size_t) t0 * hp_.cand_top_k_blocks,
                                                               dev_idx_cand_scores_, dev_idx_cand_ids_,
                                                               mc, max_n_vis, hp_.cand_top_k_blocks, hp_.cand_block_size,
                                                               m_pos0, ratio);
                            const uint32_t max_cands = hp_.cand_top_k_blocks * hp_.cand_block_size;
                            launch_radix_topk_gpu(*q_, dev_idx_cand_scores_, dev_idx_cand_ids_,
                                                  dev_active_idx_ + (size_t) t0 * hp_.idx_top_k,
                                                  dev_active_cnt_ + t0, mc, max_cands, hp_.idx_top_k,
                                                  m_pos0, /*count_mode=*/0, ratio, hp_.cand_block_size, max_cands);
                        } else if (use_cand) {
                            launch_indexer_score_candidates(*q_, dev_iq_, dev_iw_ + (size_t) t0 * hp_.idx_head_count,
                                                            kv, dev_cand_blocks_l20_ + (size_t) t0 * hp_.cand_top_k_blocks,
                                                            dev_idx_cand_scores_, dev_idx_cand_ids_,
                                                            mc, hp_.idx_head_count, hp_.cand_top_k_blocks,
                                                            hp_.cand_top_k_blocks, hp_.cand_block_size, m_pos0, ratio);
                            const uint32_t max_cands = hp_.cand_top_k_blocks * hp_.cand_block_size;
                            launch_radix_topk_gpu(*q_, dev_idx_cand_scores_, dev_idx_cand_ids_,
                                                  dev_active_idx_ + (size_t) t0 * hp_.idx_top_k,
                                                  dev_active_cnt_ + t0, mc, max_cands, hp_.idx_top_k,
                                                  m_pos0, /*count_mode=*/0, ratio, hp_.cand_block_size, max_cands);
                        } else {
                            if (max_n_vis <= hp_.idx_top_k) {
                                // Fast path: all visible entries fit without scoring!
                                launch_radix_topk_gpu(*q_, dev_idx_scores_, nullptr,
                                                      dev_active_idx_ + (size_t) t0 * hp_.idx_top_k,
                                                      dev_active_cnt_ + t0, mc, max_n_vis, hp_.idx_top_k,
                                                      m_pos0, /*count_mode=*/1, ratio, hp_.cand_block_size, 0u);
                            } else {
                                launch_indexer_score_all(*q_, dev_iq_, dev_iw_ + (size_t) t0 * hp_.idx_head_count,
                                                         kv, dev_idx_scores_, mc, hp_.idx_head_count, max_n_vis, m_pos0, ratio);
                                launch_radix_topk_gpu(*q_, dev_idx_scores_, nullptr,
                                                      dev_active_idx_ + (size_t) t0 * hp_.idx_top_k,
                                                      dev_active_cnt_ + t0, mc, max_n_vis, hp_.idx_top_k,
                                                      m_pos0, /*count_mode=*/1, ratio, hp_.cand_block_size, 0u);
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
            {
                const DevTensor* w_sinks = find_dense(pfx + "attn_sinks.weight");
                const DevTensor* w_oa = find_dense(pfx + "attn_output_a.weight");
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

                    if (!dense_mm(pfx + "attn_q_b.weight", dev_qa_norm_ + (size_t) t0 * hp_.q_lora_rank,
                                  dev_q_micro_, mc, q_full, hp_.q_lora_rank, hp_.q_lora_rank, q_full,
                                  false, /*allow_xmx=*/true, err)) return false;
                    launch_tail_rope(*q_, dev_q_micro_, inv_freq, mc, hp_.n_head, hp_.d_kv, hp_.rope_dim,
                                     m_pos0, 1, /*inverse=*/false);

                    launch_csa2_gqa_attn_derope(*q_, dev_q_micro_, swa_rings_[L],
                                                dev_swa_chunk_ + (size_t) t0 * hp_.d_kv, gkv,
                                                use_global ? (dev_active_idx_ + (size_t) t0 * hp_.idx_top_k) : nullptr,
                                                use_global ? (dev_active_cnt_ + t0) : nullptr,
                                                reinterpret_cast<const float*>(w_sinks->ptr), inv_freq,
                                                dev_o_micro_, mc, hp_.n_head, hp_.swa_window, hp_.idx_top_k,
                                                hp_.rope_dim, m_pos0, use_global);

                    // P0-9: 8-Group block-diagonal Output LoRA (`attn_output_a` -> `attn_output_b`)
                    for (uint32_t g = 0; g < hp_.output_group_count; ++g) {
                        launch_pack_strided(*q_, dev_o_micro_, dev_grp_in_, mc, group_in, q_full, g * group_in);
                        const uint8_t* wg = w_oa->ptr + (size_t) g * (size_t) hp_.output_lora_rank * rb_oa;
                        launch_ds4_matmul(*q_, wg, rb_oa, w_oa->ggml_type, dev_grp_in_, dev_grp_out_,
                                          mc, hp_.output_lora_rank, group_in, group_in, hp_.output_lora_rank,
                                          false, &xmx_scratch_, cfg_.enable_xmx_prefill);
                        launch_unpack_strided(*q_, dev_grp_out_, dev_oa_micro_, mc, hp_.output_lora_rank,
                                              oa_dim, g * hp_.output_lora_rank);
                    }
                    if (!dense_mm(pfx + "attn_output_b.weight", dev_oa_micro_, dev_sub_out_ + (size_t) t0 * D,
                                  mc, D, oa_dim, oa_dim, D, false, /*allow_xmx=*/true, err)) return false;

                    // Commit this micro-chunk's SWA KV into the ring IMMEDIATELY so subsequent micro-chunks (t0 >= 64)
                    // within the same prefill chunk read freshly committed tokens instead of stale ring contents!
                    launch_swa_ring_commit(*q_, dev_swa_chunk_ + (size_t) t0 * hp_.d_kv, swa_rings_[L], mc, m_pos0);
                }
            }

            // Apply Attention mHC residual and advance lagged pre_prev <- attn_mix.pre (P0-5).
            launch_mhc_update_residual(*q_, dev_H_, dev_sub_out_, dev_mix_post_, dev_mix_comb_, cur_tc, D);
            q_->memcpy(dev_pre_prev_, dev_mix_pre_, (size_t) cur_tc * HC * sizeof(float));

            // ---- (C) FFN sub-layer (Shared Expert + 384-Expert Top-6 MoE) ----
            launch_mhc_collapse(*q_, dev_H_, dev_pre_prev_, dev_x_in_, cur_tc, HC, D);
            {
                const DevTensor* fn = find_dense(pfx + "hc_ffn_fn.weight");
                const DevTensor* bs = find_dense(pfx + "hc_ffn_base.weight");
                const DevTensor* sc = find_dense(pfx + "hc_ffn_scale.weight");
                const DevTensor* fnw = find_dense(pfx + "ffn_norm.weight");
                if (!fn || !bs || !sc || !fnw) { err = "missing ffn mHC/norm tensors"; return false; }
                launch_mhc_compute_mix(*q_, dev_H_, reinterpret_cast<const float*>(fn->ptr),
                                       reinterpret_cast<const float*>(bs->ptr),
                                       reinterpret_cast<const float*>(sc->ptr),
                                       dev_mix_pre_, dev_mix_post_, dev_mix_comb_,
                                       cur_tc, D_hc, hp_.rms_eps, hp_.hc_eps, hp_.sinkhorn_iters);
                launch_rms_norm_rows(*q_, dev_x_in_, reinterpret_cast<const float*>(fnw->ptr),
                                     dev_h_norm_, cur_tc, D, hp_.rms_eps);
            }

            // (C1) Shared Expert (P0-4 asymmetric SwiGLU) -> writes directly into dev_sub_out_
            if (!dense_mm(pfx + "ffn_gate_shexp.weight", dev_h_norm_, dev_exp_gate_, cur_tc, hp_.d_ff, D,
                          D, hp_.d_ff, false, /*allow_xmx=*/true, err) ||
                !dense_mm(pfx + "ffn_up_shexp.weight", dev_h_norm_, dev_exp_up_, cur_tc, hp_.d_ff, D,
                          D, hp_.d_ff, false, /*allow_xmx=*/true, err)) return false;
            launch_swiglu_asym(*q_, dev_exp_gate_, dev_exp_up_, dev_exp_gate_, (size_t) cur_tc * hp_.d_ff, hp_.swiglu_clamp);
            if (!dense_mm(pfx + "ffn_down_shexp.weight", dev_exp_gate_, dev_sub_out_, cur_tc, D, hp_.d_ff,
                          hp_.d_ff, D, false, /*allow_xmx=*/true, err)) return false;

            // (C2) Router (P0-3: pure FP32 GEMV + sqrt(softplus) Top-6 + unbiased weights * 1.5)
            {
                const DevTensor* b_txt = find_dense(pfx + "exp_probs_b.bias");
                const DevTensor* b_vl = find_dense(pfx + "exp_probs_b_vl.bias");
                if (!b_txt || !b_vl) { err = "missing router bias"; return false; }
                if (!dense_mm(pfx + "ffn_gate_inp.weight", dev_h_norm_, dev_router_logits_, cur_tc, hp_.n_expert, D,
                              D, hp_.n_expert, false, /*allow_xmx=*/false, err)) return false;
                const int16_t* pin_dev = nullptr;
                if (hooks && hooks->pin_discrete && hooks->gold) {
                    const size_t T_all = hooks->gold->tokens.size();
                    const int16_t* src = hooks->gold->router_top_ids.data() +
                                         ((size_t) L * T_all + (size_t) cur_pos0) * hp_.expert_used;
                    q_->memcpy(dev_pinned_router_, src, (size_t) cur_tc * hp_.expert_used * sizeof(int16_t));
                    pin_dev = dev_pinned_router_;
                }
                // Note: text tokens use exp_probs_b; VL/dead tokens (none in text probes) would use exp_probs_b_vl.
                launch_router_sqrt_softplus_topk(*q_, dev_router_logits_,
                                                 reinterpret_cast<const float*>(b_txt->ptr), pin_dev,
                                                 dev_router_ids_, dev_router_wts_, cur_tc, hp_.n_expert,
                                                 hp_.expert_used, hp_.expert_weights_scale);
            }

            // Pull router IDs & weights to host (plus h_norm for tc==1 pcie_split BEFORE L1 launch -> true GPU/CPU overlap!).
            std::vector<int32_t> h_rids((size_t) cur_tc * hp_.expert_used);
            std::vector<float> h_rwts((size_t) cur_tc * hp_.expert_used);
            q_->memcpy(h_rids.data(), dev_router_ids_, h_rids.size() * sizeof(int32_t));
            q_->memcpy(h_rwts.data(), dev_router_wts_, h_rwts.size() * sizeof(float));
            if (cur_tc == 1u && cfg_.enable_pcie_split) {
                h_decode_x_.resize(D);
                q_->memcpy(h_decode_x_.data(), dev_h_norm_, D * sizeof(float));
            }
            q_->wait();

            if (hooks && hooks->gold && hooks->router_match && !hooks->pin_discrete) {
                const size_t T_all = hooks->gold->tokens.size();
                for (uint32_t i = 0; i < cur_tc; ++i) {
                    const int16_t* refp = hooks->gold->router_top_ids.data() +
                                          ((size_t) L * T_all + (size_t) (cur_pos0 + (int32_t) i)) * hp_.expert_used;
                    for (uint32_t k = 0; k < hp_.expert_used; ++k) {
                        const int32_t eid = h_rids[(size_t) i * hp_.expert_used + k];
                        bool found = false;
                        for (uint32_t rk = 0; rk < hp_.expert_used; ++rk) {
                            if (refp[rk] == (int16_t) eid) { found = true; break; }
                        }
                        if (found) ++(*hooks->router_match);
                        ++(*hooks->router_total);
                    }
                }
            }

            // Execute Routed Experts via 3-tier CED (L1 VRAM / L2 DDR5 AVX-512 pcie_split / L3 Dual-NVMe).
            if (!run_moe_layer_3tier(L, cur_tc, h_rids, h_rwts, err)) return false;

            // Apply FFN mHC residual and advance lagged pre_prev <- ffn_mix.pre (P0-5).
            launch_mhc_update_residual(*q_, dev_H_, dev_sub_out_, dev_mix_post_, dev_mix_comb_, cur_tc, D);
            q_->memcpy(dev_pre_prev_, dev_mix_pre_, (size_t) cur_tc * HC * sizeof(float));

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
        launch_mhc_collapse(*q_, dev_H_, dev_pre_prev_, dev_x_in_, cur_tc, HC, D);
        if (hooks && hooks->got_taps && hooks->tap_pos_to_idx) {
            for (uint32_t i = 0; i < cur_tc; ++i) {
                auto it = hooks->tap_pos_to_idx->find(cur_pos0 + (int32_t) i);
                if (it == hooks->tap_pos_to_idx->end()) continue;
                q_->memcpy((*hooks->got_taps)[(size_t) kTap7_Final].data() + it->second * D,
                           dev_x_in_ + (size_t) i * D, D * sizeof(float)).wait();
            }
        }

        eval_logits_out.clear();
        if (!eval_local_pos.empty()) {
            const DevTensor* onw = find_dense("output_norm.weight");
            if (!onw) { err = "missing output_norm.weight"; return false; }
            const size_t n_ev = eval_local_pos.size();
            eval_logits_out.resize(n_ev * hp_.vocab_size);

            std::vector<int32_t> local_idx(n_ev);
            for (size_t i = 0; i < n_ev; ++i) {
                local_idx[i] = prune_ced_last_tok ? 0 : eval_local_pos[i];
            }
            for (size_t e0 = 0; e0 < n_ev; e0 += kMicroT) {
                const uint32_t mc = (uint32_t) (std::min<size_t>)(kMicroT, n_ev - e0);
                q_->memcpy(dev_exp_tok_ids_, local_idx.data() + e0, mc * sizeof(int32_t));
                launch_gather_rows(*q_, dev_x_in_, dev_exp_tok_ids_, dev_exp_x_, mc, D);
                launch_rms_norm_rows(*q_, dev_exp_x_, reinterpret_cast<const float*>(onw->ptr),
                                     dev_exp_x_, mc, D, hp_.rms_eps);
                // LM head (`output.weight` Q6_K): keep exact FP32 activation GEMV for ultra-clean KL parity!
                if (!dense_mm("output.weight", dev_exp_x_, dev_logits_out_, mc, hp_.vocab_size, D,
                              D, hp_.vocab_size, false, /*allow_xmx=*/false, err)) return false;
                q_->memcpy(eval_logits_out.data() + e0 * hp_.vocab_size, dev_logits_out_,
                           (size_t) mc * hp_.vocab_size * sizeof(float)).wait();
            }
        }

        cur_seq_pos_ = pos0 + (int32_t) tc;
        return true;
    }

    /// 3-tier CED Routed Expert execution (L1 VRAM / L2 DDR5 Zen 5 AVX-512 pcie_split / L3 Dual-NVMe).
    bool run_moe_layer_3tier(uint32_t L, uint32_t tc, const std::vector<int32_t>& h_rids,
                             const std::vector<float>& h_rwts, std::string& err) {
        const uint32_t D = hp_.d_model;
        const uint32_t d_ff = hp_.d_ff;
        const auto& lm = meta_.layers[L];
        const size_t gu_rb = own::cpu::traits::row_size(lm.gu_type, (int64_t) D);
        const size_t d_rb = own::cpu::traits::row_size(lm.d_type, (int64_t) d_ff);
        const size_t up_off = (size_t) d_ff * gu_rb;
        const size_t down_off = 2u * up_off;

        // ---- Fast path: Decode (tc == 1) with L1 GPU + L2 Zen 5 AVX-512 pcie_split + L3 Dual-NVMe overlap! ----
        if (tc == 1u) {
            struct SlotTask { int32_t e; float w; uint8_t* l1_ptr; };
            std::vector<SlotTask> l1_tasks;
            std::vector<std::pair<int32_t, float>> l2_tasks;
            std::vector<std::pair<int32_t, float>> l3_tasks;

            for (uint32_t k = 0; k < hp_.expert_used; ++k) {
                const int32_t e = h_rids[k];
                const float w = h_rwts[k];
                uint8_t* l1p = (!l1_dev_ptrs_.empty()) ? l1_dev_ptrs_[(size_t) L * meta_.n_expert + (size_t) e] : nullptr;
                if (l1p != nullptr) {
                    l1_tasks.push_back({e, w, l1p});
                    ++l1_hits_;
                } else if (arena_.locate_tier((int32_t) L, e) == ExpertTier::L2) {
                    l2_tasks.push_back({e, w});
                    ++l2_hits_;
                } else {
                    l3_tasks.push_back({e, w});
                    ++l3_hits_;
                }
            }

            // 1. Launch L1 VRAM experts asynchronously on GPU queue (non-blocking!).
            for (const auto& t : l1_tasks) {
                const uint8_t* wg = t.l1_ptr;
                const uint8_t* wu = wg + up_off;
                const uint8_t* wd = wg + down_off;
                launch_ds4_matmul(*q_, wg, gu_rb, lm.gu_type, dev_h_norm_, dev_exp_gate_, 1u, d_ff, D, D, d_ff, false, nullptr, false);
                launch_ds4_matmul(*q_, wu, gu_rb, lm.gu_type, dev_h_norm_, dev_exp_up_, 1u, d_ff, D, D, d_ff, false, nullptr, false);
                launch_swiglu_asym(*q_, dev_exp_gate_, dev_exp_up_, dev_exp_gate_, d_ff, hp_.swiglu_clamp);
                launch_ds4_matmul(*q_, wd, d_rb, lm.d_type, dev_exp_gate_, dev_exp_out_, 1u, D, d_ff, d_ff, D, false, nullptr, false);
                launch_add_inplace(*q_, dev_sub_out_, dev_exp_out_, D, t.w);
            }

            // 2. Simultaneously while GPU computes L1 experts, fetch L3 experts from Dual-NVMe (C: + X: parallel IOCP)!
            std::vector<ReadReq> l3_reqs;
            if (!l3_tasks.empty()) {
                l3_reqs.reserve(l3_tasks.size());
                for (size_t i = 0; i < l3_tasks.size(); ++i) {
                    ReadReq rq{};
                    rq.file_offset = meta_.expert_offset((int32_t) L, l3_tasks[i].first);
                    rq.stride_bytes = lm.stride_bytes;
                    rq.blob_bytes = lm.blob_bytes;
                    rq.dst = l3_host_slabs_[i];
                    rq.layer = (int32_t) L;
                    rq.expert = l3_tasks[i].first;
                    l3_reqs.push_back(rq);
                }
            }
            if (!l3_reqs.empty()) {
                if (!arena_.l3_reader().read_batch_async(l3_reqs.data(), l3_reqs.size())) {
                    err = "Ds4Engine: L3 DualNvme read failed at L" + std::to_string(L);
                    return false;
                }
            }

            // 3. Hybrid dispatch:
            //    * Pure IQ1_S L2 experts run on Zen 5 AVX-512 pcie_split in parallel with GPU (when enabled).
            //    * Non-IQ1_S L2 experts and ALL L3 experts stream over PCIe to B70 448 GB/s GPU staging (5x+ faster
            //      than scalar CPU dequant and 0 act-quant drift vs Prefill!).
            auto run_gpu_staged_slot = [&](size_t slot_idx, const uint8_t* host_blob, float w) {
                uint8_t* dst = dev_exp_stage_ + slot_idx * max_expert_stride_;
                q_->memcpy(dst, host_blob, lm.blob_bytes);
                launch_ds4_matmul(*q_, dst, gu_rb, lm.gu_type, dev_h_norm_, dev_exp_gate_, 1u, d_ff, D, D, d_ff, false, nullptr, false);
                launch_ds4_matmul(*q_, dst + up_off, gu_rb, lm.gu_type, dev_h_norm_, dev_exp_up_, 1u, d_ff, D, D, d_ff, false, nullptr, false);
                launch_swiglu_asym(*q_, dev_exp_gate_, dev_exp_up_, dev_exp_gate_, d_ff, hp_.swiglu_clamp);
                launch_ds4_matmul(*q_, dst + down_off, d_rb, lm.d_type, dev_exp_gate_, dev_exp_out_, 1u, D, d_ff, d_ff, D, false, nullptr, false);
                launch_add_inplace(*q_, dev_sub_out_, dev_exp_out_, D, w);
            };

            const bool use_cpu_iq1s = cfg_.enable_pcie_split && !l2_tasks.empty() &&
                                      (lm.gu_type == own::cpu::traits::ty::IQ1_S) &&
                                      (lm.d_type == own::cpu::traits::ty::IQ1_S);

            // Launch L3 experts on GPU staging immediately (non-blocking while CPU handles IQ1_S L2 if any).
            for (size_t i = 0; i < l3_tasks.size(); ++i) {
                run_gpu_staged_slot(i, l3_host_slabs_[i], l3_tasks[i].second);
            }

            if (use_cpu_iq1s) {
                const float* h_x = h_decode_x_.data();
                std::vector<own::iq_ggml::block_q8_K> x_q8k(D / 256u);
                own::cpu::traits::from_float(own::cpu::traits::ty::Q8_K, h_x, x_q8k.data(), (int64_t) D);
                std::vector<float> cpu_acc(D, 0.0f);
                std::vector<float> g(d_ff), o(D);
                std::vector<own::iq_ggml::block_q8_K> g_q8k(d_ff / 256u);
                for (const auto& t : l2_tasks) {
                    auto view = arena_.acquire_l2_view((int32_t) L, t.first);
                    const uint8_t* blob = view ? view.data() : nullptr;
                    if (!blob) {
                        if (!arena_.read_expert_host((int32_t) L, t.first, l3_host_slabs_[0])) {
                            err = "Ds4Engine: L2->L3 fallback failed"; return false;
                        }
                        blob = l3_host_slabs_[0];
                    }
                    const own::iq_ggml::block_q8_K* a0[1] = {x_q8k.data()};
                    float* g0[1] = {g.data()};
                    cpu_pool_.parallel_for_range((int) d_ff, [&](int r0, int r1) {
                        archi_own::ds4_cpu::ds4_iq1s_gu_rows(blob, blob + up_off, gu_rb, (int) D, a0, 1, g0,
                                                             r0, r1, hp_.swiglu_clamp);
                    });
                    own::cpu::traits::from_float(own::cpu::traits::ty::Q8_K, g.data(), g_q8k.data(), (int64_t) d_ff);
                    const own::iq_ggml::block_q8_K* a1[1] = {g_q8k.data()};
                    float* o1[1] = {o.data()};
                    cpu_pool_.parallel_for_range((int) D, [&](int r0, int r1) {
                        archi_own::ds4_cpu::ds4_iq1s_dot_rows(blob + down_off, d_rb, (int) d_ff, a1, 1, o1, r0, r1);
                    });
                    for (uint32_t d = 0; d < D; ++d) cpu_acc[d] += t.second * o[d];
                }
                q_->memcpy(dev_exp_out_, cpu_acc.data(), D * sizeof(float)).wait();  // ensure cpu_acc stays alive until DMA completes
                launch_add_inplace(*q_, dev_sub_out_, dev_exp_out_, D, 1.0f);
            } else {
                for (size_t i = 0; i < l2_tasks.size(); ++i) {
                    const size_t slot = (l3_tasks.size() + i) % hp_.expert_used;
                    if (auto view = arena_.acquire_l2_view((int32_t) L, l2_tasks[i].first)) {
                        run_gpu_staged_slot(slot, view.data(), l2_tasks[i].second);
                        q_->wait();  // ensure memcpy from L2View finishes before view release
                    } else {
                        if (!arena_.read_expert_host((int32_t) L, l2_tasks[i].first, l3_host_slabs_[0])) {
                            err = "Ds4Engine: L2->L3 fallback failed"; return false;
                        }
                        run_gpu_staged_slot(slot, l3_host_slabs_[0], l2_tasks[i].second);
                        q_->wait();
                    }
                }
            }
            if (!l3_tasks.empty()) {
                q_->wait();  // ensure L3 staging memcpy completes before next layer reuses l3_host_slabs_
            }
            return true;
        }

        // ---- Prefill path (tc > 1): group tokens by expert e in ascending expert (= LBA) order ----
        std::vector<std::vector<int32_t>> exp_tids(hp_.n_expert);
        std::vector<std::vector<float>> exp_twts(hp_.n_expert);
        for (uint32_t i = 0; i < tc; ++i) {
            for (uint32_t k = 0; k < hp_.expert_used; ++k) {
                const int32_t e = h_rids[(size_t) i * hp_.expert_used + k];
                exp_tids[(size_t) e].push_back((int32_t) i);
                exp_twts[(size_t) e].push_back(h_rwts[(size_t) i * hp_.expert_used + k]);
            }
        }

        auto run_gpu_expert_batch = [&](const uint8_t* dev_blob, const std::vector<int32_t>& tids,
                                        const std::vector<float>& twts) {
            const uint32_t nt = (uint32_t) tids.size();
            q_->memcpy(dev_exp_tok_ids_, tids.data(), nt * sizeof(int32_t));
            q_->memcpy(dev_exp_tok_wts_, twts.data(), nt * sizeof(float));
            launch_gather_rows(*q_, dev_h_norm_, dev_exp_tok_ids_, dev_exp_x_, nt, D);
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
            launch_scatter_add_weighted(*q_, dev_exp_out_, dev_exp_tok_ids_, dev_exp_tok_wts_, dev_sub_out_, nt, D);
        };

        // 1. Run all L1 & L2 experts first (zero NVMe wait), collect L3 cold experts for batched Dual-NVMe I/O!
        std::vector<uint32_t> l3_exps;
        for (uint32_t e = 0; e < hp_.n_expert; ++e) {
            if (exp_tids[e].empty()) continue;
            uint8_t* l1p = (!l1_dev_ptrs_.empty()) ? l1_dev_ptrs_[(size_t) L * meta_.n_expert + e] : nullptr;
            if (l1p != nullptr) {
                l1_hits_ += exp_tids[e].size();
                run_gpu_expert_batch(l1p, exp_tids[e], exp_twts[e]);
            } else if (auto view = arena_.acquire_l2_view((int32_t) L, (int32_t) e)) {
                l2_hits_ += exp_tids[e].size();
                q_->memcpy(dev_exp_stage_, view.data(), lm.blob_bytes);
                run_gpu_expert_batch(dev_exp_stage_, exp_tids[e], exp_twts[e]);
                q_->wait();  // ensure memcpy from L2View finishes before releasing view!
            } else {
                l3_exps.push_back(e);
            }
        }

        // 2. Stream L3 experts in batches of `l3_host_slabs_.size()` (6) in ascending LBA order via Dual-NVMe!
        const size_t bsz = l3_host_slabs_.size();
        std::vector<ReadReq> reqs;
        reqs.reserve(bsz);
        for (size_t i = 0; i < l3_exps.size(); i += bsz) {
            const size_t nb = (std::min)(bsz, l3_exps.size() - i);
            reqs.clear();
            for (size_t k = 0; k < nb; ++k) {
                const uint32_t e = l3_exps[i + k];
                ReadReq rq{};
                rq.file_offset = meta_.expert_offset((int32_t) L, (int32_t) e);
                rq.stride_bytes = lm.stride_bytes;
                rq.blob_bytes = lm.blob_bytes;
                rq.dst = l3_host_slabs_[k];
                rq.layer = (int32_t) L;
                rq.expert = (int32_t) e;
                reqs.push_back(rq);
            }
            if (!arena_.l3_reader().read_batch_async(reqs.data(), reqs.size())) {
                err = "Ds4Engine: L3 DualNvme batch read failed at L" + std::to_string(L);
                return false;
            }
            for (size_t k = 0; k < nb; ++k) {
                const uint32_t e = l3_exps[i + k];
                l3_hits_ += exp_tids[e].size();
                uint8_t* dst_stage = dev_exp_stage_ + k * max_expert_stride_;
                q_->memcpy(dst_stage, l3_host_slabs_[k], lm.blob_bytes);
                run_gpu_expert_batch(dst_stage, exp_tids[e], exp_twts[e]);
            }
            q_->wait();
        }
        q_->wait();  // ensure exp_tids / exp_twts stay alive until all L1/L2/L3 batches finish DMA
        return true;
    }

    Ds4EngineConfig cfg_{};
    Ds4PackMetadata meta_{};
    Ds4HyperParams hp_{};
    std::unique_ptr<sycl::queue> q_;
    std::string device_name_;
    uint64_t device_global_mem_ = 0;
    bool is_integrated_gpu_ = false;

    Ds4ArenaSource arena_;
    Ds4EngramReader engram_reader_;
    bool has_engram_ = false;
    std::unique_ptr<Ds4ServeEvictionGuard<SyclDs4Ops>> eviction_guard_;

    std::vector<uint8_t> token_embd_host_;
    int32_t token_embd_type_ = 0;
    size_t token_embd_row_bytes_ = 0;

    std::unordered_map<std::string, DevTensor> dense_dev_;
    std::vector<uint8_t*> dense_slabs_;
    std::vector<uint8_t*> l1_vram_slabs_;
    std::vector<uint8_t*> l1_dev_ptrs_;
    std::vector<uint8_t*> l3_host_slabs_;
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

    Ds4CpuPool cpu_pool_;
    std::vector<float> h_decode_x_;
    int32_t cur_seq_pos_ = 0;
    std::vector<int32_t> token_history_;
    std::vector<uint8_t> dead_history_;
    uint64_t l1_hits_ = 0;
    uint64_t l2_hits_ = 0;
    uint64_t l3_hits_ = 0;
    bool open_ = false;
};

}  // namespace archi_ds4
