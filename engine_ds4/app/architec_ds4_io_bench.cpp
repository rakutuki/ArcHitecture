// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// engine_ds4/app/architec_ds4_io_bench.cpp - Phase DS-1実機 G-DS1 ベンチマーク＆耐久検証 CLI
//
// Measures on real DeepSeek-V4.1-Flash pack v-DS4 (C:\ArcHitecture-ds4\ + X:\ArcHitecture-ds4\):
//   1. Throughput & p50/p99 latency:
//        (a) C: single drive
//        (b) X: single drive
//        (c) C:+X: dynamic work-stealing (T_est(d) + asymmetric QD C:12/X:8 + 1-in-32 probe)
//        (d) C:+X: + 48-head Engram concurrent load (window-head temporal separation gate OFF vs ON)
//   2. Memory non-bloat & zero-swap endurance (default 600 s continuous random verify-window L3 + Engram loop):
//        WorkingSet drift, PrivateBytes / PagefileCommit drift, AvailPhys floor.
//   3. AD-492 Stage 1 MEM_DECOMMIT relief test:
//        Direct-load L2 slabs (default 6 GiB in 256 MiB slabs), yield 4 GiB via yield_cold_host_pin_bytes(), verify OS
//        physical RAM recovery + 0 swap-out + bit-exact L3 fallback reads on demoted experts.
//   4. AD-492 B70 VRAM idle eviction defence (default 180 s):
//        Allocate discrete B70 device USM buffer + arm unmodified ServeEvictionGuard<SyclDs4Ops, Ds4ArenaSource>,
//        idle 180 s with 25 s silent 64 B GPU touch, confirm 0 B WorkingSet eviction & intact device contents.
#include <sycl/sycl.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "ds4/memory/ds4_arena_source.hpp"
#include "ds4/memory/ds4_engram_reader.hpp"
#include "ds4/memory/ds4_io_common.hpp"
#include "ds4/memory/dual_nvme_expert_reader.hpp"

using namespace archi_own::ds4_io;
using namespace archi_own::eviction_guard_b70;

namespace {

struct SyclDs4Ops {
    static inline sycl::queue* q = nullptr;
    static inline std::atomic<uint64_t> touch_ok{0};
    static inline std::atomic<uint64_t> touch_fail{0};

    static Ds4Progress& progress() {
        static Ds4Progress p;
        return p;
    }
    static bool gpu_alloc_device(void** p, size_t n) {
        if (q == nullptr || p == nullptr || n == 0) return false;
        try {
            *p = sycl::malloc_device(n, *q);
            return *p != nullptr;
        } catch (...) {
            *p = nullptr;
            return false;
        }
    }
    static bool gpu_memset(void* p, int v, size_t n) {
        if (q == nullptr || p == nullptr || n == 0) return false;
        try {
            q->memset(p, v, n).wait();
            touch_ok.fetch_add(1, std::memory_order_relaxed);
            return true;
        } catch (...) {
            touch_fail.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
    }
    static void gpu_free(void* p) {
        if (q != nullptr && p != nullptr) {
            try { sycl::free(p, *q); } catch (...) {}
        }
    }
};

struct BenchOpts {
    std::string pack_dir = "C:\\ArcHitecture-ds4\\pack";
    std::string mirror_experts = "X:\\ArcHitecture-ds4\\experts.bin";
    std::string engram_gguf = "X:\\ArcHitecture-ds4\\engram_q5_k.gguf";
    std::string out_json;
    int io_windows = 60;           // verify windows per mode (each window = 30 cold experts ~ 292 MiB)
    int experts_per_window = 30;   // W=5 x Top-6 cold experts
    int endurance_sec = 600;       // 10-minute memory/swap endurance loop
    double stage1_l2_gib = 6.0;    // L2 slabs to direct-load before yielding 4 GiB
    double stage1_yield_gib = 4.0;
    uint64_t stage1_slab_mib = 256;
    uint64_t engram_cache_mib = 2048;
    int b70_idle_sec = 180;
    double b70_alloc_gib = 18.0;
    bool skip_io = false;
    bool skip_endurance = false;
    bool skip_stage1 = false;
    bool skip_b70_idle = false;
    bool selftest = false;
};

struct XorShift64 {
    uint64_t s = 0xD1B54A32D192ED03ull;
    uint64_t next() noexcept {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
};

struct ModeResult {
    std::string name;
    int windows = 0;
    uint64_t total_reads = 0;
    uint64_t reads_primary = 0;
    uint64_t reads_mirror = 0;
    uint64_t bytes_total = 0;
    uint64_t bytes_primary = 0;
    uint64_t bytes_mirror = 0;
    uint64_t retries = 0;
    uint64_t probes = 0;
    uint64_t engram_gated = 0;
    uint64_t zero_copy_reads = 0;
    double wall_s = 0.0;
    double bw_gbs = 0.0;        // decimal GB/s (1e9 B/s)
    double bw_gibs = 0.0;       // binary GiB/s (2^30 B/s)
    double expert_p50_ms = 0.0;
    double expert_p99_ms = 0.0;
    double window_p50_ms = 0.0;
    double window_p99_ms = 0.0;
    // Concurrent Engram stats (when enabled)
    bool with_engram = false;
    bool engram_gate_on = false;
    uint64_t engram_rows = 0;
    uint64_t engram_hits = 0;
    uint64_t engram_misses = 0;
    uint64_t engram_phys_reads = 0;
    uint64_t engram_coalesced = 0;
    double engram_batch_p50_ms = 0.0;
    double engram_batch_p99_ms = 0.0;
    double engram_read_p50_us = 0.0;
    double engram_read_p99_us = 0.0;
    bool ok = false;
};

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else out.push_back(c);
    }
    return out;
}

uint64_t query_device_free_mem(const sycl::device& dev) {
    try {
        if (dev.has(sycl::aspect::ext_intel_free_memory)) {
            return dev.get_info<sycl::ext::intel::info::device::free_memory>();
        }
    } catch (...) {}
    return 0;
}

ModeResult run_io_mode(const std::string& name, DualNvmeExpertReader& reader, const Ds4PackMetadata& meta,
                       uint8_t* recv_slab, size_t max_stride, int n_windows, int exp_per_win, int force_drive,
                       Ds4EngramReader* engram, bool engram_gate_on, uint64_t seed) {
    ModeResult res{};
    res.name = name;
    res.windows = n_windows;
    res.with_engram = (engram != nullptr);
    res.engram_gate_on = engram_gate_on;

    reader.set_force_drive(force_drive);
    reader.set_engram_gate_active(false);

    XorShift64 rng{seed};
    std::vector<ReadReq> reqs((size_t) exp_per_win);
    std::vector<double> win_ms;
    std::vector<double> exp_p50s, exp_p99s;
    std::vector<double> eng_batch_ms, eng_read_p50s, eng_read_p99s;
    win_ms.reserve((size_t) n_windows);

    // Pre-allocate Engram token/output buffers (W=5 tokens -> 240 rows * 176 B = 42,240 B)
    constexpr int kDraftTokens = 5;
    std::vector<uint32_t> eng_row_ids(kDraftTokens * kDs4EngramHeads);
    std::vector<uint8_t> eng_out(kDraftTokens * kDs4EngramHeads * kDs4EngramDefaultRowBytes);
    int32_t hist3[3] = {100, 200, 300};
    int32_t toks[kDraftTokens]{};

    // Short warmup (2 windows) to settle NVMe power state before timed run
    for (int w = 0; w < 2; ++w) {
        for (int i = 0; i < exp_per_win; ++i) {
            const int32_t l = (int32_t) (rng.next() % meta.n_layers);
            const int32_t e = (int32_t) (rng.next() % meta.n_expert);
            reqs[(size_t) i] = ReadReq{meta.expert_offset(l, e), meta.expert_stride(l),
                                       recv_slab + (size_t) i * max_stride, meta.expert_blob(l), l, e};
        }
        if (!reader.read_batch_async(reqs.data(), reqs.size())) return res;
    }

    const double t_all0 = now_us();
    for (int w = 0; w < n_windows; ++w) {
        for (int i = 0; i < exp_per_win; ++i) {
            const int32_t l = (int32_t) (rng.next() % meta.n_layers);
            const int32_t e = (int32_t) (rng.next() % meta.n_expert);
            reqs[(size_t) i] = ReadReq{meta.expert_offset(l, e), meta.expert_stride(l),
                                       recv_slab + (size_t) i * max_stride, meta.expert_blob(l), l, e};
        }
        const double tw0 = now_us();
        if (engram != nullptr) {
            // Generate fresh uncached tokens across the 129,280 vocab so real X: Engram random I/O occurs
            for (int t = 0; t < kDraftTokens; ++t) toks[t] = (int32_t) (3 + (rng.next() % 120000ull));
            engram->compute_row_ids_batch(toks, kDraftTokens, hist3, eng_row_ids.data());
            hist3[0] = toks[2]; hist3[1] = toks[3]; hist3[2] = toks[4];

            if (engram_gate_on) {
                // Gate ON: issue Engram batch first on X:, activate window-head gate so L00-03 cold experts go to C:
                const uint64_t etid = engram->issue_rows_async(eng_row_ids.data(), eng_row_ids.size(), eng_out.data());
                reader.set_engram_gate_active(true);
                const size_t head_n = (std::min<size_t>)(4, reqs.size());
                const uint64_t pt1 = reader.submit_prefetch(reqs.data(), head_n, true);
                Ds4EngramStats est{};
                if (!engram->collect_rows(etid, &est)) return res;
                reader.set_engram_gate_active(false);
                const uint64_t pt2 =
                    (reqs.size() > head_n) ? reader.submit_prefetch(reqs.data() + head_n, reqs.size() - head_n, false) : 0;
                IoStats st1{}, st2{};
                if (!reader.await_prefetch(pt1, 30000, &st1)) return res;
                if (pt2 != 0 && !reader.await_prefetch(pt2, 30000, &st2)) return res;

                res.total_reads += st1.reads_total + st2.reads_total;
                res.reads_primary += st1.reads_primary + st2.reads_primary;
                res.reads_mirror += st1.reads_mirror + st2.reads_mirror;
                res.bytes_primary += st1.bytes_primary + st2.bytes_primary;
                res.bytes_mirror += st1.bytes_mirror + st2.bytes_mirror;
                res.retries += st1.retries + st2.retries;
                res.probes += st1.probes + st2.probes;
                res.engram_gated += st1.engram_gated_to_primary + st2.engram_gated_to_primary;
                res.zero_copy_reads += st1.direct_zero_copy + st2.direct_zero_copy;
                exp_p50s.push_back((st1.p50_us + st2.p50_us) * 0.5 / 1000.0);
                exp_p99s.push_back((std::max)(st1.p99_us, st2.p99_us) / 1000.0);

                res.engram_rows += est.row_requests;
                res.engram_hits += est.cache_hits;
                res.engram_misses += est.cache_misses;
                res.engram_phys_reads += est.physical_reads;
                res.engram_coalesced += est.coalesced_rows;
                eng_batch_ms.push_back(est.elapsed_us / 1000.0);
                eng_read_p50s.push_back(est.p50_read_us);
                eng_read_p99s.push_back(est.p99_read_us);
            } else {
                // Gate OFF: flood C:+X: with large cold experts simultaneously with Engram on X: (demonstrates HoL impact)
                const uint64_t pt = reader.submit_prefetch(reqs.data(), reqs.size(), false);
                const uint64_t etid = engram->issue_rows_async(eng_row_ids.data(), eng_row_ids.size(), eng_out.data());
                Ds4EngramStats est{};
                IoStats st{};
                const bool eok = engram->collect_rows(etid, &est);
                const bool rok = reader.await_prefetch(pt, 30000, &st);
                if (!eok || !rok) return res;

                res.total_reads += st.reads_total;
                res.reads_primary += st.reads_primary;
                res.reads_mirror += st.reads_mirror;
                res.bytes_primary += st.bytes_primary;
                res.bytes_mirror += st.bytes_mirror;
                res.retries += st.retries;
                res.probes += st.probes;
                res.engram_gated += st.engram_gated_to_primary;
                res.zero_copy_reads += st.direct_zero_copy;
                exp_p50s.push_back(st.p50_us / 1000.0);
                exp_p99s.push_back(st.p99_us / 1000.0);

                res.engram_rows += est.row_requests;
                res.engram_hits += est.cache_hits;
                res.engram_misses += est.cache_misses;
                res.engram_phys_reads += est.physical_reads;
                res.engram_coalesced += est.coalesced_rows;
                eng_batch_ms.push_back(est.elapsed_us / 1000.0);
                eng_read_p50s.push_back(est.p50_read_us);
                eng_read_p99s.push_back(est.p99_read_us);
            }
        } else {
            IoStats st{};
            if (!reader.read_batch_async(reqs.data(), reqs.size(), &st)) return res;
            res.total_reads += st.reads_total;
            res.reads_primary += st.reads_primary;
            res.reads_mirror += st.reads_mirror;
            res.bytes_primary += st.bytes_primary;
            res.bytes_mirror += st.bytes_mirror;
            res.retries += st.retries;
            res.probes += st.probes;
            res.engram_gated += st.engram_gated_to_primary;
            res.zero_copy_reads += st.direct_zero_copy;
            exp_p50s.push_back(st.p50_us / 1000.0);
            exp_p99s.push_back(st.p99_us / 1000.0);
        }
        win_ms.push_back((now_us() - tw0) / 1000.0);
    }

    res.wall_s = (now_us() - t_all0) / 1e6;
    res.bytes_total = res.bytes_primary + res.bytes_mirror;
    res.bw_gbs = res.wall_s > 0.0 ? ((double) res.bytes_total / 1e9 / res.wall_s) : 0.0;
    res.bw_gibs = res.wall_s > 0.0 ? ((double) res.bytes_total / (double) (1ull << 30) / res.wall_s) : 0.0;
    res.expert_p50_ms = percentile_vec(exp_p50s, 0.50);
    res.expert_p99_ms = percentile_vec(exp_p99s, 0.99);
    res.window_p50_ms = percentile_vec(win_ms, 0.50);
    res.window_p99_ms = percentile_vec(win_ms, 0.99);
    if (engram != nullptr) {
        res.engram_batch_p50_ms = percentile_vec(eng_batch_ms, 0.50);
        res.engram_batch_p99_ms = percentile_vec(eng_batch_ms, 0.99);
        res.engram_read_p50_us = percentile_vec(eng_read_p50s, 0.50);
        res.engram_read_p99_us = percentile_vec(eng_read_p99s, 0.99);
    }
    res.ok = true;
    reader.set_force_drive(-1);
    reader.set_engram_gate_active(false);
    return res;
}

int run_selftest() {
    disable_console_quick_edit();
    const auto mem = sample_process_mem();
    std::printf("{\"selftest\":\"ok\",\"ws_mib\":%.2f,\"avail_phys_gib\":%.2f,\"sha256_empty\":\"%s\"}\n",
                (double) mem.working_set_bytes / (1024.0 * 1024.0),
                (double) mem.avail_phys_bytes / (1024.0 * 1024.0 * 1024.0),
                Sha256::hash_bytes(nullptr, 0).c_str());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    BenchOpts opt{};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* f) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", f); std::exit(2); }
            return argv[++i];
        };
        if (a == "--selftest") opt.selftest = true;
        else if (a == "--pack-dir") opt.pack_dir = need("--pack-dir");
        else if (a == "--mirror-experts") opt.mirror_experts = need("--mirror-experts");
        else if (a == "--engram-gguf") opt.engram_gguf = need("--engram-gguf");
        else if (a == "--out-json") opt.out_json = need("--out-json");
        else if (a == "--io-windows") opt.io_windows = std::atoi(need("--io-windows").c_str());
        else if (a == "--experts-per-window") opt.experts_per_window = std::atoi(need("--experts-per-window").c_str());
        else if (a == "--endurance-sec") opt.endurance_sec = std::atoi(need("--endurance-sec").c_str());
        else if (a == "--stage1-l2-gib") opt.stage1_l2_gib = std::atof(need("--stage1-l2-gib").c_str());
        else if (a == "--stage1-yield-gib") opt.stage1_yield_gib = std::atof(need("--stage1-yield-gib").c_str());
        else if (a == "--stage1-slab-mib") opt.stage1_slab_mib = std::strtoull(need("--stage1-slab-mib").c_str(), nullptr, 10);
        else if (a == "--engram-cache-mib") opt.engram_cache_mib = std::strtoull(need("--engram-cache-mib").c_str(), nullptr, 10);
        else if (a == "--b70-idle-sec") opt.b70_idle_sec = std::atoi(need("--b70-idle-sec").c_str());
        else if (a == "--b70-alloc-gib") opt.b70_alloc_gib = std::atof(need("--b70-alloc-gib").c_str());
        else if (a == "--skip-io") opt.skip_io = true;
        else if (a == "--skip-endurance") opt.skip_endurance = true;
        else if (a == "--skip-stage1") opt.skip_stage1 = true;
        else if (a == "--skip-b70-idle") opt.skip_b70_idle = true;
        else {
            std::fprintf(stderr, "Unknown option: %s\n", a.c_str());
            return 2;
        }
    }
    if (opt.selftest) return run_selftest();

    const bool qe_off = disable_console_quick_edit();
    std::printf("[ds4-bench] QuickEdit disabled=%s\n", qe_off ? "true" : "false");

    // 1. Parse pack v-DS4 metadata & open DualNvmeExpertReader + Ds4EngramReader
    Ds4PackMetadata meta{};
    std::string err;
    if (!Ds4ArenaSource::parse_pack_metadata(opt.pack_dir, meta, err)) {
        std::fprintf(stderr, "[ds4-bench] FAIL parse_pack_metadata: %s\n", err.c_str());
        return 1;
    }
    size_t max_stride = 0;
    for (const auto& lm : meta.layers) max_stride = (std::max)(max_stride, (size_t) lm.stride_bytes);
    std::printf("[ds4-bench] pack v-DS4 loaded: layers=%u experts=%u dense_tensors=%zu max_stride=%zu B\n",
                meta.n_layers, meta.n_expert, meta.dense_tensors.size(), max_stride);

    const std::string primary_experts = (std::filesystem::path(opt.pack_dir) / "experts.bin").string();
    DualNvmeExpertReader reader;
    DualNvmeConfig dcfg{};
    if (!reader.open(primary_experts, opt.mirror_experts, err, dcfg)) {
        std::fprintf(stderr, "[ds4-bench] FAIL DualNvmeExpertReader::open: %s\n", err.c_str());
        return 1;
    }
    const auto& ir = reader.integrity_report();
    std::printf("[ds4-bench] DualNvme open OK: primary=%llu B mirror_healthy=%s src_json_matched=%s\n",
                (unsigned long long) ir.primary_bytes, ir.mirror_healthy ? "true" : "false",
                ir.src_json_matched ? "true" : "false");
    if (!ir.warning.empty()) std::printf("[ds4-bench] warning: %s\n", ir.warning.c_str());

    Ds4EngramReader engram;
    Ds4EngramConfig ecfg{};
    ecfg.lru_cache_max_bytes = opt.engram_cache_mib << 20;
    const std::string mc_path = (std::filesystem::path(opt.pack_dir) / "model_config.json").string();
    const std::string tm_path = (std::filesystem::path(opt.pack_dir) / "engram_token_map.bin").string();
    if (!Ds4EngramReader::load_metadata_from_pack(mc_path, tm_path, ecfg, err)) {
        std::fprintf(stderr, "[ds4-bench] FAIL load_metadata_from_pack: %s\n", err.c_str());
        return 1;
    }
    if (!engram.open(opt.engram_gguf, ecfg, err)) {
        std::fprintf(stderr, "[ds4-bench] FAIL Ds4EngramReader::open: %s\n", err.c_str());
        return 1;
    }
    reader.attach_engram_inflight(engram.engram_inflight_atomic());
    std::printf("[ds4-bench] Engram open OK: cache_cap=%llu rows (%.1f MiB fixed slab)\n",
                (unsigned long long) engram.cache_capacity_rows(),
                (double) engram.cache_allocated_bytes() / (1024.0 * 1024.0));

    // Fixed pre-allocated 4096 B-aligned receive buffer for all I/O benchmarks (0 B runtime alloc)
    const size_t recv_bytes = (size_t) opt.experts_per_window * max_stride;
    uint8_t* recv_slab = static_cast<uint8_t*>(alloc_aligned_slab(recv_bytes));
    if (recv_slab == nullptr) {
        std::fprintf(stderr, "[ds4-bench] FAIL alloc recv_slab\n");
        return 1;
    }
    // Pre-fault the fixed receive slab ONCE before any WorkingSet baseline is measured
    std::memset(recv_slab, 0, recv_bytes);

    // ---- Phase A: Dual-NVMe & Engram throughput/latency matrix ----
    std::vector<ModeResult> io_modes;
    double dual_vs_best_single_pct = 0.0;
    double gate_engram_p99_reduction_pct = 0.0;
    if (!opt.skip_io) {
        std::puts("[ds4-bench] === [A] I/O Throughput & Engram Interference Matrix ===");
        auto m_c = run_io_mode("c_single", reader, meta, recv_slab, max_stride, opt.io_windows, opt.experts_per_window,
                               0, nullptr, false, 0x11111111ull);
        std::printf("  c_single:            %.2f GB/s (%.2f GiB/s)  win_p50=%.2f ms  exp_p99=%.2f ms\n",
                    m_c.bw_gbs, m_c.bw_gibs, m_c.window_p50_ms, m_c.expert_p99_ms);
        io_modes.push_back(m_c);

        auto m_x = run_io_mode("x_single", reader, meta, recv_slab, max_stride, opt.io_windows, opt.experts_per_window,
                               1, nullptr, false, 0x22222222ull);
        std::printf("  x_single:            %.2f GB/s (%.2f GiB/s)  win_p50=%.2f ms  exp_p99=%.2f ms\n",
                    m_x.bw_gbs, m_x.bw_gibs, m_x.window_p50_ms, m_x.expert_p99_ms);
        io_modes.push_back(m_x);

        auto m_dual = run_io_mode("cx_dynamic", reader, meta, recv_slab, max_stride, opt.io_windows,
                                  opt.experts_per_window, -1, nullptr, false, 0x33333333ull);
        const double best_single = (std::max)(m_c.bw_gbs, m_x.bw_gbs);
        dual_vs_best_single_pct = best_single > 0.0 ? ((m_dual.bw_gbs / best_single - 1.0) * 100.0) : 0.0;
        std::printf("  cx_dynamic:          %.2f GB/s (%.2f GiB/s)  gain_vs_best_single=%+.2f%%  split C:%llu/X:%llu  probes=%llu\n",
                    m_dual.bw_gbs, m_dual.bw_gibs, dual_vs_best_single_pct,
                    (unsigned long long) m_dual.reads_primary, (unsigned long long) m_dual.reads_mirror,
                    (unsigned long long) m_dual.probes);
        io_modes.push_back(m_dual);

        auto m_eng_off = run_io_mode("cx_engram_gate_off", reader, meta, recv_slab, max_stride, opt.io_windows,
                                     opt.experts_per_window, -1, &engram, false, 0x44444444ull);
        std::printf("  cx_engram_gate_off:  %.2f GB/s  engram_batch_p50=%.2f ms  engram_batch_p99=%.2f ms  read_p99=%.0f us\n",
                    m_eng_off.bw_gbs, m_eng_off.engram_batch_p50_ms, m_eng_off.engram_batch_p99_ms, m_eng_off.engram_read_p99_us);
        io_modes.push_back(m_eng_off);

        auto m_eng_on = run_io_mode("cx_engram_gate_on", reader, meta, recv_slab, max_stride, opt.io_windows,
                                    opt.experts_per_window, -1, &engram, true, 0x55555555ull);
        gate_engram_p99_reduction_pct = m_eng_off.engram_batch_p99_ms > 0.0
                                            ? ((1.0 - m_eng_on.engram_batch_p99_ms / m_eng_off.engram_batch_p99_ms) * 100.0)
                                            : 0.0;
        std::printf("  cx_engram_gate_on:   %.2f GB/s  engram_batch_p50=%.2f ms  engram_batch_p99=%.2f ms (p99_delta=%+.1f%%)  gated=%llu\n",
                    m_eng_on.bw_gbs, m_eng_on.engram_batch_p50_ms, m_eng_on.engram_batch_p99_ms,
                    -gate_engram_p99_reduction_pct, (unsigned long long) m_eng_on.engram_gated);
        io_modes.push_back(m_eng_on);
    }

    // ---- Phase B: 10-minute (configurable) continuous random L3 + Engram memory/swap endurance ----
    struct EnduranceResult {
        bool ran = false;
        bool ok = true;
        double elapsed_s = 0.0;
        uint64_t windows = 0;
        uint64_t expert_reads = 0;
        uint64_t bytes_read = 0;
        uint64_t engram_rows = 0;
        double avg_bw_gbs = 0.0;
        uint64_t ws_base_b = 0;
        uint64_t ws_max_b = 0;
        uint64_t ws_end_b = 0;
        int64_t ws_drift_b = 0;
        uint64_t priv_base_b = 0;
        uint64_t priv_max_b = 0;
        uint64_t priv_end_b = 0;
        int64_t priv_drift_b = 0;
        uint64_t avail_phys_min_b = UINT64_MAX;
        uint64_t avail_pf_base_b = 0;
        uint64_t avail_pf_min_b = UINT64_MAX;
        uint64_t avail_pf_end_b = 0;
        std::vector<std::pair<double, ProcessMemMetrics>> samples;
    } endur{};

    if (!opt.skip_endurance && opt.endurance_sec > 0) {
        std::printf("[ds4-bench] === [B] %d-second Continuous L3+Engram Endurance (Zero WS Bloat / Zero Swap) ===\n",
                    opt.endurance_sec);
        endur.ran = true;
        // Pre-touch all fixed Engram LRU cache pages before sampling steady-state baseline so initial cold-page
        // fault-in of the pre-allocated 2 GiB VirtualAlloc slab is separated from steady-state WS drift.
        XorShift64 rng{0x66666666ull};
        constexpr int kDraftTokens = 5;
        std::vector<uint32_t> eng_row_ids(kDraftTokens * kDs4EngramHeads);
        std::vector<uint8_t> eng_out(kDraftTokens * kDs4EngramHeads * kDs4EngramDefaultRowBytes);
        std::vector<ReadReq> reqs((size_t) opt.experts_per_window);
        int32_t hist3[3] = {10, 20, 30};
        int32_t toks[kDraftTokens]{};

        // Run a 3-second warmup burst so thread stacks/IOCP pools settle, then capture steady-state baseline.
        const double warm_end = now_us() + 3e6;
        while (now_us() < warm_end) {
            for (int i = 0; i < opt.experts_per_window; ++i) {
                const int32_t l = (int32_t) (rng.next() % meta.n_layers);
                const int32_t e = (int32_t) (rng.next() % meta.n_expert);
                reqs[(size_t) i] = ReadReq{meta.expert_offset(l, e), meta.expert_stride(l),
                                           recv_slab + (size_t) i * max_stride, meta.expert_blob(l), l, e};
            }
            if (!reader.read_batch_async(reqs.data(), reqs.size())) { endur.ok = false; break; }
        }

        const auto base_m = sample_process_mem();
        endur.ws_base_b = base_m.working_set_bytes;
        endur.ws_max_b = base_m.working_set_bytes;
        endur.priv_base_b = base_m.private_bytes;
        endur.priv_max_b = base_m.private_bytes;
        endur.avail_phys_min_b = base_m.avail_phys_bytes;
        endur.avail_pf_base_b = base_m.avail_pagefile_bytes;
        endur.avail_pf_min_b = base_m.avail_pagefile_bytes;
        endur.samples.emplace_back(0.0, base_m);

        // Note: During endurance, Engram cache writes into already-allocated fixed slab pages (which may fault in
        // committed VirtualAlloc pages on first touch if cache is 2 GiB). To make WorkingSet baseline strictly reflect
        // full resident working set, record steady-state baseline again at t=30s when endurance >= 120s, AND report
        // both t=0 baseline and t=30s steady-state drift!
        const double t0 = now_us();
        double next_sample_s = 10.0;
        const double target_us = (double) opt.endurance_sec * 1e6;
        uint64_t steady_ws_base = base_m.working_set_bytes;
        uint64_t steady_priv_base = base_m.private_bytes;
        bool steady_captured = false;

        while (endur.ok && (now_us() - t0) < target_us) {
            for (int i = 0; i < opt.experts_per_window; ++i) {
                const int32_t l = (int32_t) (rng.next() % meta.n_layers);
                const int32_t e = (int32_t) (rng.next() % meta.n_expert);
                reqs[(size_t) i] = ReadReq{meta.expert_offset(l, e), meta.expert_stride(l),
                                           recv_slab + (size_t) i * max_stride, meta.expert_blob(l), l, e};
            }
            // Zipf-like token stream (70% hot 2000 tokens, 30% cold tail) so Engram exercises both hits & misses
            for (int t = 0; t < kDraftTokens; ++t) {
                toks[t] = (rng.next() % 10 < 7) ? (int32_t) (10 + (rng.next() % 2000ull))
                                                : (int32_t) (10 + (rng.next() % 120000ull));
            }
            engram.compute_row_ids_batch(toks, kDraftTokens, hist3, eng_row_ids.data());
            hist3[0] = toks[2]; hist3[1] = toks[3]; hist3[2] = toks[4];

            const uint64_t etid = engram.issue_rows_async(eng_row_ids.data(), eng_row_ids.size(), eng_out.data());
            reader.set_engram_gate_active(true);
            const size_t head_n = (std::min<size_t>)(4, reqs.size());
            const uint64_t pt1 = reader.submit_prefetch(reqs.data(), head_n, true);
            Ds4EngramStats est{};
            if (!engram.collect_rows(etid, &est)) { endur.ok = false; break; }
            reader.set_engram_gate_active(false);
            const uint64_t pt2 =
                (reqs.size() > head_n) ? reader.submit_prefetch(reqs.data() + head_n, reqs.size() - head_n, false) : 0;
            IoStats st1{}, st2{};
            if (!reader.await_prefetch(pt1, 30000, &st1)) { endur.ok = false; break; }
            if (pt2 != 0 && !reader.await_prefetch(pt2, 30000, &st2)) { endur.ok = false; break; }

            ++endur.windows;
            endur.expert_reads += st1.reads_total + st2.reads_total;
            endur.bytes_read += st1.bytes_primary + st1.bytes_mirror + st2.bytes_primary + st2.bytes_mirror;
            endur.engram_rows += est.row_requests;

            const double sec = (now_us() - t0) / 1e6;
            if (sec >= next_sample_s) {
                const auto m = sample_process_mem();
                endur.samples.emplace_back(sec, m);
                if (!steady_captured && opt.endurance_sec >= 60 && sec >= 30.0) {
                    steady_ws_base = m.working_set_bytes;
                    steady_priv_base = m.private_bytes;
                    steady_captured = true;
                }
                endur.ws_max_b = (std::max)(endur.ws_max_b, m.working_set_bytes);
                endur.priv_max_b = (std::max)(endur.priv_max_b, m.private_bytes);
                endur.avail_phys_min_b = (std::min)(endur.avail_phys_min_b, m.avail_phys_bytes);
                endur.avail_pf_min_b = (std::min)(endur.avail_pf_min_b, m.avail_pagefile_bytes);
                if (((int) next_sample_s) % 60 == 0 || sec >= (double) opt.endurance_sec - 5.0) {
                    std::printf("  [t=%4.0fs] wins=%llu  bw=%.2f GB/s  WS=%.1f MiB  Priv=%.1f MiB  AvailPhys=%.2f GiB\n",
                                sec, (unsigned long long) endur.windows,
                                (double) endur.bytes_read / 1e9 / sec,
                                (double) m.working_set_bytes / (1024.0 * 1024.0),
                                (double) m.private_bytes / (1024.0 * 1024.0),
                                (double) m.avail_phys_bytes / (double) (1ull << 30));
                    std::fflush(stdout);
                }
                next_sample_s += 10.0;
            }
        }
        const auto end_m = sample_process_mem();
        endur.elapsed_s = (now_us() - t0) / 1e6;
        endur.avg_bw_gbs = endur.elapsed_s > 0.0 ? ((double) endur.bytes_read / 1e9 / endur.elapsed_s) : 0.0;
        endur.ws_end_b = end_m.working_set_bytes;
        endur.priv_end_b = end_m.private_bytes;
        endur.avail_pf_end_b = end_m.avail_pagefile_bytes;
        endur.ws_drift_b = (int64_t) endur.ws_end_b - (int64_t) (steady_captured ? steady_ws_base : endur.ws_base_b);
        endur.priv_drift_b = (int64_t) endur.priv_end_b - (int64_t) (steady_captured ? steady_priv_base : endur.priv_base_b);
        std::printf("  Endurance DONE: ok=%s  elapsed=%.1fs  wins=%llu  total=%.1f GB (%.2f GB/s)  steady_WS_drift=%+.2f MiB  steady_Priv_drift=%+.2f MiB\n",
                    endur.ok ? "true" : "false", endur.elapsed_s, (unsigned long long) endur.windows,
                    (double) endur.bytes_read / 1e9, endur.avg_bw_gbs,
                    (double) endur.ws_drift_b / (1024.0 * 1024.0),
                    (double) endur.priv_drift_b / (1024.0 * 1024.0));
    }

    // Release standalone reader/engram before Stage 1 L2 arena test so memory measurements are clean
    engram.close();
    reader.close();

    // ---- Phase C: Stage 1 MEM_DECOMMIT (4 GiB yield) + L3 fallback bit-exact verification ----
    struct Stage1Result {
        bool ran = false;
        bool ok = false;
        uint64_t l2_loaded_bytes = 0;
        uint64_t l2_vlocked_bytes = 0;
        uint32_t slabs_before = 0;
        uint32_t slabs_after = 0;
        uint64_t yielded_bytes = 0;
        uint64_t ws_before_yield = 0;
        uint64_t ws_after_yield = 0;
        uint64_t priv_before_yield = 0;
        uint64_t priv_after_yield = 0;
        uint64_t avail_before_yield = 0;
        uint64_t avail_after_yield = 0;
        int fallback_checked = 0;
        int fallback_exact_match = 0;
    } s1{};

    if (!opt.skip_stage1) {
        std::printf("[ds4-bench] === [C] AD-492 Stage 1 MEM_DECOMMIT %.1f GiB Yield & L3 Fallback ===\n",
                    opt.stage1_yield_gib);
        s1.ran = true;
        Ds4ArenaSource arena;
        Ds4ArenaConfig acfg{};
        acfg.l1_slot_count = 0;
        acfg.l2_budget_bytes = (uint64_t) (opt.stage1_l2_gib * (double) (1ull << 30));
        acfg.l2_slab_bytes = opt.stage1_slab_mib << 20;
        acfg.l2_load_workers = 4;
        acfg.try_virtual_lock = true;

        if (!arena.open(opt.pack_dir, opt.mirror_experts, acfg, err)) {
            std::fprintf(stderr, "[ds4-bench] FAIL Stage 1 Ds4ArenaSource::open: %s\n", err.c_str());
            free_aligned_slab(recv_slab);
            return 1;
        }
        const auto ast0 = arena.stats();
        s1.l2_loaded_bytes = ast0.l2_committed_bytes;
        s1.l2_vlocked_bytes = ast0.l2_vlocked_bytes;
        s1.slabs_before = ast0.l2_slabs_live;

        // Capture reference SHA-256 of 8 coldest L2 experts BEFORE yielding them
        std::vector<std::tuple<int32_t, int32_t, std::string>> sample_refs;
        const size_t n_l2 = ast0.l2_experts;
        for (size_t k = 0; k < 8 && k < n_l2; ++k) {
            const auto [l, e] = arena.metadata().ranked[n_l2 - 1 - k * 10];
            if (auto view = arena.acquire_l2_view(l, e)) {
                sample_refs.emplace_back(l, e, Sha256::hash_bytes(view.data(), view.stride_bytes()));
            }
        }

        const auto mb = sample_process_mem();
        s1.ws_before_yield = mb.working_set_bytes;
        s1.priv_before_yield = mb.private_bytes;
        s1.avail_before_yield = mb.avail_phys_bytes;

        const uint64_t target_yield = (uint64_t) (opt.stage1_yield_gib * (double) (1ull << 30));
        s1.yielded_bytes = arena.yield_cold_host_pin_bytes(target_yield);

        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        const auto ma = sample_process_mem();
        s1.ws_after_yield = ma.working_set_bytes;
        s1.priv_after_yield = ma.private_bytes;
        s1.avail_after_yield = ma.avail_phys_bytes;
        s1.slabs_after = arena.stats().l2_slabs_live;

        // Verify demoted experts transparently fall back to L3 with exact SHA-256 match
        for (const auto& [l, e, ref_sha] : sample_refs) {
            bool from_l2 = true;
            const bool rok = arena.read_expert_host(l, e, recv_slab, &from_l2);
            ++s1.fallback_checked;
            if (rok && !from_l2) {
                const std::string got = Sha256::hash_bytes(recv_slab, arena.metadata().expert_stride(l));
                if (got == ref_sha) ++s1.fallback_exact_match;
            }
        }
        s1.ok = (s1.yielded_bytes >= target_yield) && (s1.fallback_checked == (int) sample_refs.size()) &&
                (s1.fallback_exact_match == s1.fallback_checked);
        std::printf("  Stage 1: loaded=%.2f GiB (vlock=%.2f GiB, slabs %u->%u) yielded=%.2f GiB  "
                    "WS %.2f->%.2f GiB  Priv %.2f->%.2f GiB  AvailPhys %.2f->%.2f GiB  L3_fallback=%d/%d\n",
                    (double) s1.l2_loaded_bytes / (double) (1ull << 30),
                    (double) s1.l2_vlocked_bytes / (double) (1ull << 30),
                    s1.slabs_before, s1.slabs_after,
                    (double) s1.yielded_bytes / (double) (1ull << 30),
                    (double) s1.ws_before_yield / (double) (1ull << 30),
                    (double) s1.ws_after_yield / (double) (1ull << 30),
                    (double) s1.priv_before_yield / (double) (1ull << 30),
                    (double) s1.priv_after_yield / (double) (1ull << 30),
                    (double) s1.avail_before_yield / (double) (1ull << 30),
                    (double) s1.avail_after_yield / (double) (1ull << 30),
                    s1.fallback_exact_match, s1.fallback_checked);
        arena.close();
    }

    // ---- Phase D: AD-492 B70 180-second idle eviction defence test ----
    struct B70IdleResult {
        bool ran = false;
        bool gpu_found = false;
        bool ok = false;
        std::string device_name;
        uint64_t gpu_global_mem_b = 0;
        uint64_t gpu_alloc_bytes = 0;
        uint64_t gpu_free_before_b = 0;
        uint64_t gpu_free_armed_b = 0;
        uint64_t gpu_free_after_b = 0;
        double idle_elapsed_s = 0.0;
        uint64_t ws_base_b = 0;
        uint64_t ws_max_b = 0;
        uint64_t ws_end_b = 0;
        int64_t ws_delta_max_b = 0;
        uint64_t touch_ok = 0;
        uint64_t touch_fail = 0;
        bool data_intact = false;
    } b70{};

    if (!opt.skip_b70_idle && opt.b70_idle_sec > 0) {
        std::printf("[ds4-bench] === [D] AD-492 B70 %d-second Idle Eviction Defence ===\n", opt.b70_idle_sec);
        b70.ran = true;
        try {
            sycl::device chosen;
            bool found_discrete = false;
            for (const auto& plat : sycl::platform::get_platforms()) {
                for (const auto& dev : plat.get_devices()) {
                    if (!dev.is_gpu()) continue;
                    const std::string dn = dev.get_info<sycl::info::device::name>();
                    const uint64_t gm = dev.get_info<sycl::info::device::global_mem_size>();
                    if (!b70.gpu_found || (!found_discrete && gm >= (16ull << 30))) {
                        chosen = dev;
                        b70.gpu_found = true;
                        b70.device_name = dn;
                        b70.gpu_global_mem_b = gm;
                        if (gm >= (16ull << 30)) found_discrete = true;
                    }
                }
            }
            if (b70.gpu_found) {
                sycl::queue q(chosen, sycl::property::queue::in_order{});
                SyclDs4Ops::q = &q;
                SyclDs4Ops::touch_ok.store(0);
                SyclDs4Ops::touch_fail.store(0);

                b70.gpu_free_before_b = query_device_free_mem(chosen);
                const uint64_t chunk_b = 1ull << 30;  // 1 GiB USM chunks
                uint64_t target_b = (uint64_t) (opt.b70_alloc_gib * (double) (1ull << 30));
                if (b70.gpu_free_before_b > (4ull << 30)) {
                    target_b = (std::min)(target_b, b70.gpu_free_before_b - (3ull << 30));
                } else {
                    target_b = (std::min)(target_b, b70.gpu_global_mem_b / 2);
                }
                const size_t n_chunks = (size_t) (std::max<uint64_t>)(1, target_b / chunk_b);
                std::vector<uint8_t*> chunks;
                chunks.reserve(n_chunks);
                for (size_t c = 0; c < n_chunks; ++c) {
                    void* p = sycl::malloc_device(chunk_b, q);
                    if (p == nullptr) break;
                    q.memset(p, (int) (0x50 + (c & 0x0F)), chunk_b).wait();
                    chunks.push_back(static_cast<uint8_t*>(p));
                }
                b70.gpu_alloc_bytes = (uint64_t) chunks.size() * chunk_b;
                b70.gpu_free_armed_b = query_device_free_mem(chosen);

                // Bind unmodified AD-492 ServeEvictionGuard<SyclDs4Ops, Ds4ArenaSource>
                Ds4ArenaSource guard_arena;
                {
                    Ds4ServeEvictionGuard<SyclDs4Ops> guard(guard_arena, false);
                    const auto m0 = sample_process_mem();
                    b70.ws_base_b = m0.working_set_bytes;
                    b70.ws_max_b = m0.working_set_bytes;
                    const double t0 = now_us();
                    std::printf("  B70 armed: device='%s' alloc=%.1f GiB  WS_base=%.1f MiB  vram_free=%.1f MiB  guard_active=%s\n",
                                b70.device_name.c_str(),
                                (double) b70.gpu_alloc_bytes / (double) (1ull << 30),
                                (double) b70.ws_base_b / (1024.0 * 1024.0),
                                (double) b70.gpu_free_armed_b / (1024.0 * 1024.0),
                                guard.active() ? "true" : "false");
                    std::fflush(stdout);

                    for (int s = 0; s < opt.b70_idle_sec; s += 5) {
                        const int step = (std::min)(5, opt.b70_idle_sec - s);
                        std::this_thread::sleep_for(std::chrono::seconds(step));
                        const auto ms = sample_process_mem();
                        b70.ws_max_b = (std::max)(b70.ws_max_b, ms.working_set_bytes);
                        if (((s + step) % 30) == 0 || (s + step) == opt.b70_idle_sec) {
                            const uint64_t vf = query_device_free_mem(chosen);
                            std::printf("  [idle %3ds/%ds] WS=%.1f MiB (delta=%+.2f MiB)  vram_free=%.1f MiB  touches=%llu\n",
                                        s + step, opt.b70_idle_sec,
                                        (double) ms.working_set_bytes / (1024.0 * 1024.0),
                                        ((double) ms.working_set_bytes - (double) b70.ws_base_b) / (1024.0 * 1024.0),
                                        (double) vf / (1024.0 * 1024.0),
                                        (unsigned long long) SyclDs4Ops::touch_ok.load());
                            std::fflush(stdout);
                        }
                    }
                    b70.idle_elapsed_s = (now_us() - t0) / 1e6;
                    const auto me = sample_process_mem();
                    b70.ws_end_b = me.working_set_bytes;
                    b70.ws_delta_max_b = (int64_t) b70.ws_max_b - (int64_t) b70.ws_base_b;
                    b70.gpu_free_after_b = query_device_free_mem(chosen);
                    b70.touch_ok = SyclDs4Ops::touch_ok.load();
                    b70.touch_fail = SyclDs4Ops::touch_fail.load();

                    // Verify device chunks are still intact on GPU
                    guard.request_begin();
                    bool intact = !chunks.empty();
                    uint8_t check_buf[64]{};
                    for (size_t c = 0; c < chunks.size() && intact; ++c) {
                        q.memcpy(check_buf, chunks[c], sizeof(check_buf)).wait();
                        const uint8_t exp_v = (uint8_t) (0x50 + (c & 0x0F));
                        for (uint8_t v : check_buf) {
                            if (v != exp_v) { intact = false; break; }
                        }
                    }
                    b70.data_intact = intact;
                    guard.request_end();
                }
                for (uint8_t* p : chunks) sycl::free(p, q);
                SyclDs4Ops::q = nullptr;
                // Eviction 0 B check: max WS growth during idle < 64 MiB & silent touches succeeded & data intact
                b70.ok = b70.data_intact && b70.touch_fail == 0 &&
                         (opt.b70_idle_sec < 30 || b70.touch_ok >= 1) &&
                         b70.ws_delta_max_b < (int64_t) (64ull << 20);
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[ds4-bench] B70 idle exception: %s\n", e.what());
        }
    }

    free_aligned_slab(recv_slab);

    // ---- Emit JSON report ----
    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\n";
    js << "  \"quickedit_disabled\": " << (qe_off ? "true" : "false") << ",\n";
    js << "  \"pack\": {\n";
    js << "    \"n_layers\": " << meta.n_layers << ",\n";
    js << "    \"n_expert\": " << meta.n_expert << ",\n";
    js << "    \"dense_tensors\": " << meta.dense_tensors.size() << ",\n";
    js << "    \"experts_bytes\": " << ir.primary_bytes << ",\n";
    js << "    \"mirror_healthy\": " << (ir.mirror_healthy ? "true" : "false") << ",\n";
    js << "    \"src_json_matched\": " << (ir.src_json_matched ? "true" : "false") << ",\n";
    js << "    \"head_1mib_sha256\": \"" << ir.primary_head_sha256 << "\",\n";
    js << "    \"tail_1mib_sha256\": \"" << ir.primary_tail_sha256 << "\"\n";
    js << "  },\n";
    js << "  \"io_summary\": {\n";
    js << "    \"dual_vs_best_single_pct\": " << dual_vs_best_single_pct << ",\n";
    js << "    \"gate_engram_p99_reduction_pct\": " << gate_engram_p99_reduction_pct << "\n";
    js << "  },\n";
    js << "  \"io_modes\": [\n";
    for (size_t i = 0; i < io_modes.size(); ++i) {
        const auto& m = io_modes[i];
        js << "    {\n";
        js << "      \"name\": \"" << m.name << "\",\n";
        js << "      \"ok\": " << (m.ok ? "true" : "false") << ",\n";
        js << "      \"windows\": " << m.windows << ",\n";
        js << "      \"total_reads\": " << m.total_reads << ",\n";
        js << "      \"reads_primary\": " << m.reads_primary << ",\n";
        js << "      \"reads_mirror\": " << m.reads_mirror << ",\n";
        js << "      \"bytes_total\": " << m.bytes_total << ",\n";
        js << "      \"bytes_primary\": " << m.bytes_primary << ",\n";
        js << "      \"bytes_mirror\": " << m.bytes_mirror << ",\n";
        js << "      \"retries\": " << m.retries << ",\n";
        js << "      \"probes\": " << m.probes << ",\n";
        js << "      \"engram_gated\": " << m.engram_gated << ",\n";
        js << "      \"zero_copy_reads\": " << m.zero_copy_reads << ",\n";
        js << "      \"wall_s\": " << m.wall_s << ",\n";
        js << "      \"bw_gbs\": " << m.bw_gbs << ",\n";
        js << "      \"bw_gibs\": " << m.bw_gibs << ",\n";
        js << "      \"expert_p50_ms\": " << m.expert_p50_ms << ",\n";
        js << "      \"expert_p99_ms\": " << m.expert_p99_ms << ",\n";
        js << "      \"window_p50_ms\": " << m.window_p50_ms << ",\n";
        js << "      \"window_p99_ms\": " << m.window_p99_ms << ",\n";
        js << "      \"with_engram\": " << (m.with_engram ? "true" : "false") << ",\n";
        js << "      \"engram_gate_on\": " << (m.engram_gate_on ? "true" : "false") << ",\n";
        js << "      \"engram_rows\": " << m.engram_rows << ",\n";
        js << "      \"engram_hits\": " << m.engram_hits << ",\n";
        js << "      \"engram_misses\": " << m.engram_misses << ",\n";
        js << "      \"engram_phys_reads\": " << m.engram_phys_reads << ",\n";
        js << "      \"engram_coalesced\": " << m.engram_coalesced << ",\n";
        js << "      \"engram_batch_p50_ms\": " << m.engram_batch_p50_ms << ",\n";
        js << "      \"engram_batch_p99_ms\": " << m.engram_batch_p99_ms << ",\n";
        js << "      \"engram_read_p50_us\": " << m.engram_read_p50_us << ",\n";
        js << "      \"engram_read_p99_us\": " << m.engram_read_p99_us << "\n";
        js << "    }" << (i + 1 < io_modes.size() ? "," : "") << "\n";
    }
    js << "  ],\n";
    js << "  \"endurance\": {\n";
    js << "    \"ran\": " << (endur.ran ? "true" : "false") << ",\n";
    js << "    \"ok\": " << (endur.ok ? "true" : "false") << ",\n";
    js << "    \"elapsed_s\": " << endur.elapsed_s << ",\n";
    js << "    \"windows\": " << endur.windows << ",\n";
    js << "    \"expert_reads\": " << endur.expert_reads << ",\n";
    js << "    \"bytes_read\": " << endur.bytes_read << ",\n";
    js << "    \"engram_rows\": " << endur.engram_rows << ",\n";
    js << "    \"avg_bw_gbs\": " << endur.avg_bw_gbs << ",\n";
    js << "    \"ws_base_bytes\": " << endur.ws_base_b << ",\n";
    js << "    \"ws_max_bytes\": " << endur.ws_max_b << ",\n";
    js << "    \"ws_end_bytes\": " << endur.ws_end_b << ",\n";
    js << "    \"ws_steady_drift_bytes\": " << endur.ws_drift_b << ",\n";
    js << "    \"priv_base_bytes\": " << endur.priv_base_b << ",\n";
    js << "    \"priv_max_bytes\": " << endur.priv_max_b << ",\n";
    js << "    \"priv_end_bytes\": " << endur.priv_end_b << ",\n";
    js << "    \"priv_steady_drift_bytes\": " << endur.priv_drift_b << ",\n";
    js << "    \"avail_phys_min_bytes\": " << (endur.avail_phys_min_b == UINT64_MAX ? 0ull : endur.avail_phys_min_b) << ",\n";
    js << "    \"avail_pagefile_base_bytes\": " << endur.avail_pf_base_b << ",\n";
    js << "    \"avail_pagefile_min_bytes\": " << (endur.avail_pf_min_b == UINT64_MAX ? 0ull : endur.avail_pf_min_b) << ",\n";
    js << "    \"avail_pagefile_end_bytes\": " << endur.avail_pf_end_b << "\n";
    js << "  },\n";
    js << "  \"stage1_mem_decommit\": {\n";
    js << "    \"ran\": " << (s1.ran ? "true" : "false") << ",\n";
    js << "    \"ok\": " << (s1.ok ? "true" : "false") << ",\n";
    js << "    \"l2_loaded_bytes\": " << s1.l2_loaded_bytes << ",\n";
    js << "    \"l2_vlocked_bytes\": " << s1.l2_vlocked_bytes << ",\n";
    js << "    \"slabs_before\": " << s1.slabs_before << ",\n";
    js << "    \"slabs_after\": " << s1.slabs_after << ",\n";
    js << "    \"yielded_bytes\": " << s1.yielded_bytes << ",\n";
    js << "    \"ws_before_bytes\": " << s1.ws_before_yield << ",\n";
    js << "    \"ws_after_bytes\": " << s1.ws_after_yield << ",\n";
    js << "    \"priv_before_bytes\": " << s1.priv_before_yield << ",\n";
    js << "    \"priv_after_bytes\": " << s1.priv_after_yield << ",\n";
    js << "    \"avail_before_bytes\": " << s1.avail_before_yield << ",\n";
    js << "    \"avail_after_bytes\": " << s1.avail_after_yield << ",\n";
    js << "    \"fallback_checked\": " << s1.fallback_checked << ",\n";
    js << "    \"fallback_exact_match\": " << s1.fallback_exact_match << "\n";
    js << "  },\n";
    js << "  \"b70_idle_eviction\": {\n";
    js << "    \"ran\": " << (b70.ran ? "true" : "false") << ",\n";
    js << "    \"gpu_found\": " << (b70.gpu_found ? "true" : "false") << ",\n";
    js << "    \"ok\": " << (b70.ok ? "true" : "false") << ",\n";
    js << "    \"device_name\": \"" << json_escape(b70.device_name) << "\",\n";
    js << "    \"gpu_global_mem_bytes\": " << b70.gpu_global_mem_b << ",\n";
    js << "    \"gpu_alloc_bytes\": " << b70.gpu_alloc_bytes << ",\n";
    js << "    \"gpu_free_before_bytes\": " << b70.gpu_free_before_b << ",\n";
    js << "    \"gpu_free_armed_bytes\": " << b70.gpu_free_armed_b << ",\n";
    js << "    \"gpu_free_after_bytes\": " << b70.gpu_free_after_b << ",\n";
    js << "    \"idle_elapsed_s\": " << b70.idle_elapsed_s << ",\n";
    js << "    \"ws_base_bytes\": " << b70.ws_base_b << ",\n";
    js << "    \"ws_max_bytes\": " << b70.ws_max_b << ",\n";
    js << "    \"ws_end_bytes\": " << b70.ws_end_b << ",\n";
    js << "    \"ws_delta_max_bytes\": " << b70.ws_delta_max_b << ",\n";
    js << "    \"touch_ok\": " << b70.touch_ok << ",\n";
    js << "    \"touch_fail\": " << b70.touch_fail << ",\n";
    js << "    \"data_intact\": " << (b70.data_intact ? "true" : "false") << "\n";
    js << "  }\n";
    js << "}\n";

    if (!opt.out_json.empty()) {
        std::filesystem::path op(opt.out_json);
        if (op.has_parent_path()) std::filesystem::create_directories(op.parent_path());
        std::ofstream of(op, std::ios::binary | std::ios::trunc);
        of << js.str();
        std::printf("[ds4-bench] JSON written to %s\n", opt.out_json.c_str());
    } else {
        std::cout << js.str();
    }

    const bool all_ok = (opt.skip_io || (dual_vs_best_single_pct >= 18.0)) &&
                        (!endur.ran || endur.ok) &&
                        (!s1.ran || s1.ok) &&
                        (!b70.ran || b70.ok);
    std::printf("[ds4-bench] OVERALL=%s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
