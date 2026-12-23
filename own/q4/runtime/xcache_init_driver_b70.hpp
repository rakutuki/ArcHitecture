// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/runtime/xcache_init_driver_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/xcache_init_driver_b70.hpp - ArcHitecture Phase 7-9 (Track B2): the expert cache half of the start-up (arena_pool .. tune_dev): the file source, the CPU pool, the slot plan, xcache_alloc/xcache_prefill, the hit path and the graphs.
// Header-only C++20, zero strata/ or sycl/.  The concrete types and functions come in through `O` (the Ops).
#pragma once

#include <algorithm>
#include "../../runtime/env_b70.hpp"
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../../runtime/conversation_memory_win.hpp"
#include "serve_protocol_b70.hpp"
#include "../../runtime/serve_loop_b70.hpp"
#include "cli_options_b70.hpp"
#include "../../runtime/adapt_tier_b70.hpp"
#include "../../runtime/batch_scheduler_b70.hpp"
#include "../../runtime/conv_checkpoint_b70.hpp"
#include "b70_startup_policy.hpp"
#include "../../memory/startup_prefetch_b70.hpp"
#include "../../memory/startup_staging_pool_b70.hpp"
#include "../../memory/same_view_prefetch_b70.hpp"
#include "../../memory/startup_prewarm_b70.hpp"
#include "../../runtime/watchdog_b70.hpp"
#include "../../runtime/cli_bench_diag_b70.hpp"
#include "../../runtime/layer_split_planner_b70.hpp"
#include "../../runtime/kv_grow_b70.hpp"
#include "../../runtime/cli_runner_b70.hpp"
#include "../../memory/expert_cache_planner.hpp"
#include "../../memory/expert_cache_loader_b70.hpp"
#include "../memory/q4_uma_direct_loader.hpp"
#include "q4_vram_budget.hpp"
#include "q4_uma_policy_q4.hpp"


namespace archi_own::xcache_init_driver_b70 {

template <class O, class V, class Tail>
inline int run_xcache_init(V&& init_vars, Tail&& tail_) {
    using core_ArenaExpertSource = typename O::core_ArenaExpertSource;
    using core_ExpertCache = typename O::core_ExpertCache;
    using core_ExpertSource = typename O::core_ExpertSource;
    using core_FileExpertSource = typename O::core_FileExpertSource;
    using core_HitFn = typename O::core_HitFn;
    using core_OnDevice = typename O::core_OnDevice;
    using core_PoolFn = typename O::core_PoolFn;
    using core_RemoteExperts = typename O::core_RemoteExperts;
    using core_RouterLookahead = typename O::core_RouterLookahead;
    using core_Runtime = typename O::core_Runtime;
    using core_SessionGraphs = typename O::core_SessionGraphs;
    using core_SessionState = typename O::core_SessionState;
    using core_Verifier = typename O::core_Verifier;
    using core_WeightKind = typename O::core_WeightKind;
    using core_WeightRef = typename O::core_WeightRef;
    using core_detail_HostMemory = typename O::core_detail_HostMemory;
    using gpu_Event = typename O::gpu_Event;
    using kernels_cpu_ExpertPool = typename O::kernels_cpu_ExpertPool;
    using prefill_Prefill = typename O::prefill_Prefill;
    using Drive = typename O::Drive;
    using GpuStage = typename O::GpuStage;
    namespace wd = archi_own::watchdog_b70;
    namespace cbd = archi_own::cli_bench_diag_b70;
    [[maybe_unused]] auto&& [startup_chrono, o, pcie_given, split_at, split_devs, split_same, multi_gpu, remote_dev, kPipeWindowMib, kPipeSnapMib, kWindowMib, kv_rot, rope_cfg, err, startup_prefetcher, native_pack, meta_prescan, start_free_b, defer_preload, start_preload, blas_bytes, native_embed, skip, arena, startup_pool, sview, pool_ev_u64, arena_src, same_view_pf, xcache_preloader, arena_early_opened, same_view_started, wt, native_dense, d_mrope, mrope_host, g, K, cvec_summary, cvec_digest, sbuf, ss, main_stream, main_cs, ckpt_staging, ckpt_stream, half_stride, half_dump_file, half_dump, half_stage, db, ple_table, d_parts, stages, last_st, batch_mtp, mtp, slot_mtp, draft_geometry, n_vocab, native_head, logits, d_logits, bslot_ss, batch_asked, drop_slots] = init_vars;
    // ---- the CPU expert pool
    //
    // R2.1: the experts are loaded into a RESIDENT ARENA by default.  The mmap path is kept behind
    // `--mmap-experts` because it is the A/B arm, not because it is competitive.
    //
    // The reasoning is the review's C1 and it is now measured on both sides.  `FileExpertSource` maps the 34 GB
    // file, and mapped file pages are the first thing the OS reclaims; the engine's rate then depends on whether
    // the standby list happens to hold `experts.bin`, which is why two consecutive runs of the SAME BINARY with
    // the SAME FLAGS measured 71.97 and 34.78 ms/token in the pool (7.54 vs 12.18 tok/s).  The arena is
    // anonymous memory the engine owns, and the pool runs at 19.41 ms/token - 1.79x better than the warm mmap
    // and 3.7x better than the cold one.
    //
    // IT IS NOT PINNED, and that is reported rather than hidden: `cudaHostRegister` on 31.64 GiB fails with
    // "out of memory" (you cannot pin 34 of 63 GB) and the arena falls back to 4 KB anonymous pages.  That is
    // fine for the CPU pool - which is all that exists today - and NOT fine for Phase 3, whose cache fills and
    // CPU/PCIe miss split need the GPU to DMA out of this arena.  Read `note()` when that lands.
    //
    // The earlier "the arena does not fit" conclusion was WRONG and is worth recording: the failure was a stale
    // CUDA error left set by the failed `cudaHostRegister` and read later by `gr_read`'s launch check.  See the
    // note in `pinned.cu`.
    core_FileExpertSource src;
    core_ExpertSource* srcp = nullptr;
    std::vector<uint8_t> fill_tmp;   // blob_to_copy's buffer for a transient source
    // Issue #10: less RAM available than the whole expert arena.  The arena then swaps while it loads, and on Level
    // Zero the PCIe share later moves it into host USM (make_kernel_readable): GPU driver memory that the OOM killer
    // cannot reclaim, so the GPU VM's rebind swapped it back in and the OOM killer emptied the host (#10, Case 1:
    // 33 GiB of IQ2_XS in 28 GiB free).  Such a start runs as --resident-experts would: the experts the GPU's cache
    // does not hold are copied into RAM as far as it has room, the rest read from the model files.  #11: the arena is
    // page-locked as well, so it also needs the resident copy's headroom beside it (resident_pin_fits).
    // ARCHI_ARENA_LOW_RAM=keep: the whole arena anyway (the warning below only).
    if (!o.mmap_experts && o.shared_expert_arena.empty() &&
        !(native_pack && !std::ifstream(o.pack + "/experts.bin", std::ios::binary) && o.native_preset.empty())) {
        const char* keep = archi::env::get("ARCHI_ARENA_LOW_RAM");
        // M3-1: the own pager maps experts.bin lazily (no anonymous copy), so the whole-arena RAM check does not apply
        bool own_pager_lazy = false;
#if defined(_WIN32)
        {
            const char* op = archi::env::get("ARCHI_ARENA_OWN_PAGER");
            own_pager_lazy = (op == nullptr || op[0] != '0') && std::ifstream(o.pack + "/experts.bin", std::ios::binary).good();
        }
#endif
        core_detail_HostMemory hm;
        const auto& lay = O::kernels_cpu_expert_layout();
        const uint64_t need = lay.total + lay.max_blob;
        std::string why;
        if (!own_pager_lazy && !(keep != nullptr && std::strcmp(keep, "keep") == 0) && O::core_detail_host_available_memory(hm) &&
            !O::core_detail_resident_pin_fits(need, 0, 8ull << 30, hm.available, why) &&
            hm.cgroup_limit >= need) {
            std::fprintf(stderr, "architec generate: the expert arena needs %.2f GiB of RAM and %.0f GiB beside it, but "
                                 "%.2f GiB is available: starting as with --resident-experts (the experts the GPU does "
                                 "not hold in RAM as far as it has room, the rest from the model files; "
                                 "ARCHI_ARENA_LOW_RAM=keep loads the whole arena anyway)\n",
                         (double) need / 1073741824.0, 8.0, (double) hm.available / 1073741824.0);
            o.mmap_experts = o.resident_pin = true;
            o.resident_gib = -1;
        }
    }
    if (o.mmap_experts) {
        // FileExpertSource maps the pack's experts.bin: a canonical pack has it; a native (IQ) pack has it when
        // built with `tools/iq_pack.py --experts-bin` (per-layer blob sizes, upstream de159b5).  The low-RAM mode:
        // the experts come from the file through the OS cache instead of a copy in RAM, for a PC whose GPU holds
        // most of them but whose RAM cannot hold them all.
        // Without experts.bin a native pack's experts are read from the model's GGUF files in place (--native;
        // upstream 3889344): each blob assembled from its gate, up and down slices when it is needed.
        if (native_pack && !std::ifstream(o.pack + "/experts.bin", std::ios::binary)) {
            if (o.native_preset.empty()) {
                std::fprintf(stderr, "architec generate: --mmap-experts on the native pack %s without experts.bin needs "
                                     "--native (the experts are read from the GGUF files)\n", o.pack.c_str());
                return 2;
            }
            src.set_gguf(o.native_preset);
        }
        if (!src.open(o.pack, g.n_layers, g.n_expert, err)) {
            std::fprintf(stderr, "architec generate: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "architec generate: experts via mmap (--mmap-experts: %s, through the OS file cache)\n",
                     src.gguf_mode() ? "the GGUF files in place" : "experts.bin");
        if (const char* v = archi::env::get("ARCHI_FETCH_THREADS")) {
            const long threads = std::strtol(v, nullptr, 10);
            if (threads > 0) src.set_fetch_threads((int) std::min<long>(threads, std::numeric_limits<int>::max()));
        }
        // Linux, the file tier's I/O path (upstream 149 and 0.2.1): by default for the GGUF read in place, and for an
        // experts.bin pack while the page cache has room for 55% of its experts - whole-blob preads, the predicted
        // experts of the next layers read ahead on I/O threads with the decode gate, and (the GGUF in place) the experts
        // the page cache holds computed from the mapping (zero-copy).  ARCHI_IO_PREFETCH=0, ARCHI_IO_PF_GATE=0 and
        // ARCHI_COLD_OVERLAP=0 turn them off, ARCHI_IO_PREFETCH=1 on where they are not the default.
        const char* io_pf_env = archi::env::get("ARCHI_IO_PREFETCH");
        const bool io_pf_default = (io_pf_env == nullptr || io_pf_env[0] == '\0') && src.linux_io_defaults();
        if (io_pf_default || (io_pf_env != nullptr && std::strtol(io_pf_env, nullptr, 10) != 0)) {
            const char* th = archi::env::get("ARCHI_IO_PF_THREADS");
            src.set_io_prefetch(true, th != nullptr ? (int) std::strtol(th, nullptr, 10) : 0);
            const char* cv = archi::env::get("ARCHI_COLD_OVERLAP");
            const bool zc = cv != nullptr && cv[0] != '\0' ? std::strtol(cv, nullptr, 10) == 4 : src.gguf_mode();
            if (src.io_prefetch())
                std::fprintf(stderr, "architec generate: file tier (Linux%s): %s, io prefetch with whole-blob preads on %s I/O "
                                     "threads, the decode's read-ahead %s; off: ARCHI_COLD_OVERLAP=0, "
                                     "ARCHI_IO_PREFETCH=0, ARCHI_IO_PF_GATE=0\n",
                             io_pf_default ? " defaults" : ", ARCHI_IO_PREFETCH=1",
                             src.gguf_mode() ? (zc ? "page-cached experts computed from the mapping (zero-copy)"
                                                   : "page-cached experts copied (ARCHI_COLD_OVERLAP=0)")
                                             : "experts.bin read from the mapping, its pages filled by the I/O threads",
                             th != nullptr ? th : "8",
                             src.gate_on() ? "only while the page cache has room for it and it pays" : "always (ARCHI_IO_PF_GATE=0)");
            else if (!io_pf_default)
                std::fprintf(stderr, "architec generate: ARCHI_IO_PREFETCH=1 is not available here (the Linux mapped file "
                                     "tier only); the file tier reads as before\n");
        } else if (const char* sv = archi::env::get("ARCHI_IO_STATS"); sv != nullptr && std::strtol(sv, nullptr, 10) != 0) {
            src.set_io_stats(true);
        }
        srcp = &src;
    } else {
        if (!arena_early_opened) {
            arena_src.set_gguf(o.native_preset);   // plan v0.3 P6: a native pack may take its experts from shard 1
            if (multi_gpu) O::core_arena_copy_devices(split_devs);   // their register_on (below) reads its pieces
            O::gpu_pin_reserve_take();   // the pinned buffers after the arena keep their room (gpu.hpp)
            const bool arena_ok = arena_src.open(o.pack, g.n_layers, g.n_expert, /*threads=*/6, err, o.shared_expert_arena);
            O::gpu_pin_reserve_release_soft();
            if (!arena_ok) {
                std::fprintf(stderr, "architec generate: %s\n", err.c_str());
                return 1;
            }
        }
        if (!arena_src.ram_warning().empty())   // #633: said before the load's numbers, which it explains
            std::fprintf(stderr, "architec generate: WARNING: %s\n", arena_src.ram_warning().c_str());
        std::fprintf(stderr, "architec generate: expert arena: %s\n", arena_src.note().c_str());
        std::fprintf(stderr, "architec generate: loaded %.2f GiB at %.2f GiB/s\n",
                     (double) O::kernels_cpu_expert_layout().total / (1024.0 * 1024 * 1024),
                     arena_src.load_gib_per_second());
        srcp = &arena_src;
    }
    // --batch-cpu-split (EXPERIMENTAL): the CPU workers in two pools on separate cores, N0 for stage 0 and N1 for
    // stage 1 (a layer split over two GPUs with --batch-groups; anything else keeps the one pool)
    const bool cpu_split = o.batch_cpu_split[0] > 0 && multi_gpu && split_devs.size() == 1 && o.batch_groups > 1 &&
                           o.batch > 0;
    if (o.batch_cpu_split[0] > 0 && !cpu_split)
        std::fprintf(stderr, "architec generate: --batch-cpu-split is off: it needs --batch with --batch-groups over a "
                             "layer split on two GPUs\n");
    const int pipe_n0 = cpu_split ? o.batch_cpu_split[0] : 0, pipe_n1 = cpu_split ? o.batch_cpu_split[1] : 0;
    {   // --aux-cpus / ARCHI_AUX_CPUS: read the CPUs this process may use now, before any thread is pinned; the plan
        // follows once the pool exists (it needs the workers' CPUs)
        std::string ac = o.aux_cpus;
        if (ac.empty())
            if (const char* e = archi::env::get("ARCHI_AUX_CPUS")) ac = e;
        std::string aerr;
        if (!O::aux_cpus_configure(ac, aerr)) {
            std::fprintf(stderr, "architec generate: ARCHI_AUX_CPUS: %s\n", aerr.c_str());
            return 2;
        }
    }
    kernels_cpu_ExpertPool pool(pipe_n0 > 0 ? pipe_n0 : o.pool_workers, /*pin=*/true,
                                          /*host_works=*/!o.no_host_worker, /*first_core=*/0, o.pool_tasks);
    std::fprintf(stderr, "architec generate: CPU pool tasks/phase: %d%s, participating threads: %d\n",
                 o.pool_tasks ? o.pool_tasks : 3 * (pool.workers() + (pool.host_works() ? 1 : 0)),
                 o.pool_tasks ? " (capped by rows)" : " (automatic)",
                 pool.workers() + (pool.host_works() ? 1 : 0));
    std::unique_ptr<kernels_cpu_ExpertPool> pool1;
    if (pipe_n1 > 0) {
        pool1 = std::make_unique<kernels_cpu_ExpertPool>(pipe_n1, true, !o.no_host_worker, pipe_n0,
                                                                   o.pool_tasks);
        std::fprintf(stderr, "architec generate: --batch-cpu-split (experimental): CPU experts in two pools, %d + %d "
                             "workers\n", pipe_n0, pipe_n1);
    }
    // ---- R4's slot storage.  Allocated AFTER the weights and the session, so `cudaMemGetInfo` inside `open`
    // sees the memory this process actually has left rather than the card's idle figure - and refuses with both
    // numbers if the slots do not fit, instead of handing back a cache smaller than it was asked for.
    O::mem_mark("the weights, the session and the drafter");
    startup_chrono.mark("arena_pool");
    core_ExpertCache xcache;
    // #533: --vram-elastic: the cache in physical segments (the VRAM command resizes it between requests).  Serve
    // mode, one GPU, no helper caches: anything else keeps the one allocation, said once.
    if (o.vram_elastic) {
        const char* why = !o.serve ? "it works between requests of --serve"
                        : multi_gpu ? "a layer split has a cache per GPU"
                        : std::any_of(o.expert_cache_remote.begin(), o.expert_cache_remote.end(),
                                      [](int n) { return n > 0; }) ? "the helper caches on other GPUs"
                        : o.resident_cpu_experts || o.resident_gib != 0 ? "the resident low-RAM mode"
                        : o.vram_segment_mib < 64 ? "--vram-segment-mib is below 64"
                        : !O::gpu_vmem_supported() ? "this GPU's runtime has no virtual memory" : nullptr;
        if (why != nullptr) {
            std::fprintf(stderr, "architec generate: --vram-elastic is off: %s\n", why);
            o.vram_elastic = false;
        } else {
            xcache.set_segment_bytes(o.vram_segment_mib << 20);
        }
    }
    std::vector<std::pair<int32_t, int32_t>> profile;
    if (!o.expert_profile.empty()) {
        int64_t pslots = 0;
        // M7-7: the profile the pre-scan thread parsed during the GPU init, when it was read with this geometry's counts
        meta_prescan.join();
        if (meta_prescan.profile_started && meta_prescan.profile_ok && g.n_layers == meta_prescan.prof_n_layers &&
            g.n_expert == meta_prescan.prof_n_expert) {
            profile = std::move(meta_prescan.profile);
            pslots = meta_prescan.profile_slots;
        } else if (!O::core_read_expert_profile(o.expert_profile, g.n_layers, g.n_expert, profile, pslots, err)) {
            std::fprintf(stderr, "architec generate: %s\n", err.c_str());
            return 1;
        }
        // An explicit number truncates the ranked list ("what would 2,000 slots give" without rebuilding the
        // file).  `--expert-cache 0` used to take the count the profile was built for; the profile now ranks
        // every pair (issue #46: a card that holds more than the old 8,000 used to stop there), so it means auto.
        if (o.expert_cache == 0) o.expert_cache = -1;
        std::fprintf(stderr, "architec generate: profile %s: %zu ranked pairs, built for %lld slots\n",
                     o.expert_profile.c_str(), profile.size(), (long long) pslots);
    }
    // #477: the whole ranking as loaded, the prior of --expert-profile-save's order (a layer split keeps only
    // CUDA0's pairs in `profile` below).  Empty without --expert-profile-save.
    std::vector<std::pair<int32_t, int32_t>> profile_loaded;
    std::vector<std::pair<int32_t, int32_t>> profile_all;   // a layer split: the whole ranking
    if (!o.expert_profile_save.empty()) profile_loaded = profile;
    // ---- layer split across GPUs: "auto" places the split points by a cost model of one decode window, measured on
    // the 5080 + 3090 rig (bench/results/2026-09-29-layer-split):
    //   - every layer costs its GPU a time inversely proportional to SMs x clock (0.33 ms on an RTX 5080, 0.50 on a
    //     3090: the per-layer round trip and kernels, not the bytes - both cards have ~950 GB/s);
    //   - an expert no cache holds costs ~190 ms per unit of routed mass: the CPU pool in decode and the PCIe stream
    //     in prompts (fitted: the sweep's best K, 26-28, is where one more layer on the faster card stops paying
    //     for the ~0.1% of the mass it pushes out of its cache);
    //   - which experts a cache holds: its layers' profiled pairs, hottest first, until its free VRAM (less the
    //     reserve, the prompt path's buffers and, on a later GPU, 1 GiB for its windows and the drafter) is used;
    //     the routed mass of rank r is taken as (r+1)^-1.2 (fits the sweep's hit rates: K=24/26/28 predicted
    //     99.53/99.34/99.15%, measured 99.5/99.4/99.0%).
    // Up to 3 GPUs every placement is tried; beyond, the layers are shared in proportion to speed.
    // ARCHI_SPLIT_MISS_MS tunes the miss cost (a slower CPU: higher).
    // A stage's prompt path borrows its buffers from the stage's expert cache, as one GPU's does; without a profile or
    // with --no-prefill-borrow it has buffers of its own: its chunk's buffers and the streamed ring, as
    // Prefill::bytes_needed counts them on that GPU.  (Upstream's 160 MiB + 680 KiB a token left the ring out: ~1 GiB
    // of IQ3_S blobs at 384 slots, and on the B70 with --layer-split 34 the cache left 12 MiB free and the first
    // verify window failed to launch.)
    auto gdn_snapshot_bytes = [&](const core_SessionState& s0) -> size_t {
        return (size_t) s0.gdn_alloc * ((size_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                        (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1)) * sizeof(float);
    };
    // `bind`: what binds on this GPU after its cache is sized (the drafters' heads and logits on the last stage)
    auto stage_room = [&](int dev, bool later, const core_SessionState& s, int64_t bind) -> int64_t {
        const core_OnDevice on(dev);
        size_t fb = 0, tb = 0;
        if (const bool e = O::gpu_mem_info(&fb, &tb); !e)
            std::fprintf(stderr, "architec generate: layer split: CUDA%d free memory: %s\n", dev < 0 ? 0 : dev,
                         O::gpu_last_error());
        const bool own = o.no_prefill_borrow || o.expert_profile.empty();
        const int64_t pf = o.prefill_chunk > 0 && own
                               ? (int64_t) prefill_Prefill::bytes_needed(g, s, o.prefill_chunk) : 0;
        const int64_t base_reserve =
            later && o.vram_reserve_later_mib >= 0 ? o.vram_reserve_later_mib : o.vram_reserve_mib;
        const int64_t reserve = ((base_reserve + (later ? kWindowMib : kPipeSnapMib) + kPipeWindowMib) << 20) + pf + bind;
        return std::max<int64_t>((int64_t) fb - reserve, 0);
    };
    for (size_t i = 0; i < split_at.size(); ++i)
        if (split_at[i] >= g.n_layers) {
            std::fprintf(stderr, "architec generate: --layer-split: layer %lld is past the last (%lld)\n",
                         (long long) split_at[i], (long long) (g.n_layers - 1));
            return 2;
        }
    // the stage that runs a layer (0: CUDA0's)
    auto stage_of = [&](int64_t l) -> int {
        int st = 0;
        while (st < (int) split_at.size() && l >= split_at[(size_t) st]) ++st;
        return st;
    };
    if (multi_gpu) {
        std::vector<std::pair<int32_t, int32_t>> mine;
        for (const auto& pr : profile) {
            const int st = stage_of(pr.first);
            (st == 0 ? mine : stages[(size_t) st - 1]->profile).push_back(pr);
        }
        profile_all = profile;   // the RAM tier ranks every stage's layers (pin_cache_complement)
        profile.swap(mine);
        for (size_t i = 0; i < stages.size(); ++i) {
            stages[i]->lb = split_at[i];
            stages[i]->le = i + 1 < stages.size() ? split_at[i + 1] : g.n_layers;
        }
    }
    // THE HEAD BEFORE THE CACHE: the native head and the logits are allocated above, before the expert arena (#620)
    const bool auto_cache = o.expert_cache < 0;
    bool reserve_adapted = false;   // #496: the auto sizing lowered the reserve so a small card's cache fits
    // ---- Wave 3b (Q4): the continuous VRAM budget (--vram-budget-mib > ARCHI_VRAM_BUDGET_MIB > unlimited) ----
    // One number decides how much of the device the auto expert cache and the pin plan may treat as theirs: every free-VRAM
    // reading below goes through `clamp_free_to_budget`, which hands them min(free, budget - fixed footprint).  The fixed
    // footprint is what the process took since it started (start_free_b - the reading): dense weights, KV, state, workspace.
    const int64_t budget_mib = archi_own::q4_vram::resolve_vram_budget_mib(o.vram_budget_mib, archi::env::get("ARCHI_VRAM_BUDGET_MIB"));
    const bool uma_mode = !multi_gpu && archi_own::q4_uma::uma_active(O::core_device_info(0).integrated);
    const bool uma_zc_slab = uma_mode && archi_own::q4_uma::uma_zerocopy_slab_enabled(O::core_device_info(0).integrated);
    const uint64_t uma_dev_max_alloc = uma_zc_slab ? O::core_device_info(0).total_bytes : 0;
    const int64_t uma_reserve_mib = archi_own::q4_uma::resolve_uma_reserve_mib();
    const int64_t uma_graph_res_mib = archi_own::q4_uma::estimate_uma_graph_reserve_mib(o.spec);
    const archi_own::q4_uma::UmaDxgiSharedCap uma_dxgi_cap =
        uma_mode ? archi_own::q4_uma::get_cached_dxgi_shared_cap() : archi_own::q4_uma::UmaDxgiSharedCap{};
    uint64_t uma_all_experts_bytes = 0;
    if (uma_zc_slab) {
        const auto& elay_u = O::kernels_cpu_expert_layout();
        for (int64_t l = 0; l < g.n_layers; ++l) {
            const uint64_t b = (uint64_t) ((elay_u.blob_bytes(l) + 255) / 256 * 256);
            uma_all_experts_bytes += b * (uint64_t) g.n_expert;
        }
    }
    const uint64_t uma_mtp_bind_bytes =
        (uma_zc_slab && !o.mtp.empty() && native_head.loaded())
            ? (uint64_t) mtp.bind_bytes(native_head.row_bytes(), n_vocab)
            : 0ull;
    archi_own::q4_vram::VramBudgetResult vb_last{};
    archi_own::q4_uma::UmaBudgetResult uma_vb_last{};
    bool uma_allres_logged = false;
    auto log_vram_budget = [&](const archi_own::q4_vram::VramBudgetResult& vb) {
        std::fprintf(stderr, "architec generate: vram_budget_mib=%lld fixed_used_mib=%llu effective_free_mib=%llu clamped=%d\n",
                     (long long) vb.budget_mib, (unsigned long long) (vb.fixed_used_bytes >> 20),
                     (unsigned long long) (vb.effective_free_bytes >> 20), vb.clamped ? 1 : 0);
    };
    auto clamp_free_to_budget = [&](size_t fb, bool log) -> size_t {
        size_t eff = fb;
        if (budget_mib > 0) {
            const auto vb = archi_own::q4_vram::apply_vram_budget((uint64_t) start_free_b, (uint64_t) fb, budget_mib);
            vb_last = vb;
            if (log) log_vram_budget(vb);
            eff = (size_t) vb.effective_free_bytes;
        }
        if (uma_mode) {
            const auto osm = archi_own::q4_uma::query_os_memory();
            const uint64_t vram_res_b = ((uint64_t) std::max(0, o.vram_reserve_mib) << 20);
            const int64_t uma_vis_res_mib = o.vision ? archi_own::q4_uma::kDefaultUmaVisionSidecarReserveMiB : 0;
            const auto ar_plan = archi_own::q4_uma::plan_uma_all_resident_reserves(
                uma_all_experts_bytes, uma_mtp_bind_bytes,
                (uint64_t) start_free_b, (uint64_t) fb, osm.avail_phys_bytes, osm.valid,
                budget_mib, uma_dev_max_alloc, osm.total_phys_bytes,
                uma_reserve_mib, uma_graph_res_mib, uma_vis_res_mib,
                uma_dxgi_cap.shared_system_bytes, uma_dxgi_cap.qvmi_budget_bytes);
            const int64_t eff_os_res_mib = ar_plan.eff_os_reserve_mib;
            const int64_t eff_graph_res_mib = ar_plan.eff_graph_reserve_mib;
            const auto ub = archi_own::q4_uma::plan_uma_cache_budget(
                (uint64_t) start_free_b, (uint64_t) fb, osm.avail_phys_bytes, osm.valid,
                budget_mib, vram_res_b, eff_os_res_mib, eff_graph_res_mib,
                uma_zc_slab, uma_dev_max_alloc, osm.total_phys_bytes,
                archi::env::get(archi_own::q4_uma::kUmaWddmCapMibEnv), uma_vis_res_mib,
                uma_dxgi_cap.shared_system_bytes, uma_dxgi_cap.qvmi_budget_bytes,
                /*allow_dxgi_extended_cap=*/ar_plan.eligible);
            uma_vb_last = ub;
            eff = (size_t) ub.effective_free_bytes;
            if (log) {
                std::fprintf(stderr,
                             "architec: uma_budget: zc_slab=%d sycl_free=%lluMiB dev_max=%lluMiB avail_phys=%lluMiB "
                             "os_reserve=%lldMiB graph_res=%lldMiB vision_res=%lldMiB wddm_total=%lldMiB(dxgi=%d) "
                             "wddm_cap=%lluMiB phys_cache_cap=%lluMiB effective_free=%lluMiB uma_clamped=%d all_res_ready=%d\n",
                             uma_zc_slab ? 1 : 0,
                             (unsigned long long) (ub.sycl_free_bytes >> 20),
                             (unsigned long long) (uma_dev_max_alloc >> 20),
                             (unsigned long long) (ub.avail_phys_bytes >> 20),
                             (long long) eff_os_res_mib, (long long) eff_graph_res_mib, (long long) uma_vis_res_mib,
                             (long long) ub.wddm_total_mib, ub.dxgi_cap_used ? 1 : 0,
                             (unsigned long long) (ub.wddm_cache_cap_bytes >> 20),
                             (unsigned long long) (ub.phys_cache_cap_bytes >> 20),
                             (unsigned long long) (ub.effective_free_bytes >> 20),
                             ub.uma_clamped ? 1 : 0, ar_plan.eligible ? 1 : 0);
                if (!uma_allres_logged && uma_zc_slab && uma_all_experts_bytes > 0) {
                    uma_allres_logged = true;
                    const int64_t total_exp = g.n_layers * g.n_expert;
                    if (ar_plan.eligible) {
                        std::fprintf(stderr,
                                     "architec: uma_all_resident: auto-enabled (dxgi_shared=%.2fGiB, wddm_total=%lldMiB, "
                                     "avail_phys=%.2fGiB -> %lld/%lld L1 all-resident exec_res_ ready, L2=0, hotswap=off)\n",
                                     uma_dxgi_cap.valid ? (double) uma_dxgi_cap.shared_system_bytes / 1073741824.0 : 0.0,
                                     (long long) ub.wddm_total_mib,
                                     (double) osm.avail_phys_bytes / 1073741824.0,
                                     (long long) total_exp, (long long) total_exp);
                    } else if (ar_plan.shared_cap_sufficient && !ar_plan.ram_sufficient) {
                        std::fprintf(stderr,
                                     "architec: uma_all_resident: partial fallback (dxgi_shared=%.2fGiB OK, "
                                     "avail_phys=%.2fGiB; free +%llu MiB more RAM to unlock %lld/%lld all-resident exec_res_)\n",
                                     uma_dxgi_cap.valid ? (double) uma_dxgi_cap.shared_system_bytes / 1073741824.0 : 0.0,
                                     (double) osm.avail_phys_bytes / 1073741824.0,
                                     (unsigned long long) ar_plan.missing_ram_mib,
                                     (long long) total_exp, (long long) total_exp);
                    } else if (!ar_plan.shared_cap_sufficient) {
                        std::fprintf(stderr,
                                     "architec: uma_all_resident: partial fallback (dxgi_shared=%.2fGiB / wddm_total=%lldMiB "
                                     "< 22.5 GiB all-resident threshold; raise Intel Graphics shared GPU cap to 24 GB "
                                     "and keep +%llu MiB free RAM to unlock %lld/%lld exec_res_)\n",
                                     uma_dxgi_cap.valid ? (double) uma_dxgi_cap.shared_system_bytes / 1073741824.0 : 0.0,
                                     (long long) ub.wddm_total_mib,
                                     (unsigned long long) ar_plan.missing_ram_mib,
                                     (long long) total_exp, (long long) total_exp);
                    }
                }
            }
        }
        return eff;
    };
    // The low-VRAM band (a budget of 10-12 GB: B570 / B580 / Pro B50 class): unless --vram-reserve-mib says otherwise the
    // reserve is the safe 512 MiB of the small-card path (the default 700 would eat ~100 of the ~2,500-3,400 slots a 10 GB
    // card can hold).  The kSmallReserveMib fallback below still applies when even that leaves too few slots.
    constexpr int kLowBandReserveMib = 512;
    if (auto_cache && archi_own::q4_vram::is_low_vram_band(budget_mib) && !o.vram_reserve_given &&
        o.vram_reserve_mib > kLowBandReserveMib) {
        std::fprintf(stderr, "architec generate: --vram-budget-mib %lld (low-VRAM band): the reserve is %d MiB instead of %d\n",
                     (long long) budget_mib, kLowBandReserveMib, o.vram_reserve_mib);
        o.vram_reserve_mib = kLowBandReserveMib;
    }
    // --pipeline-windows: what it allocates on CUDA0 after the cache (see kPipeWindowMib)
    const int64_t pipe_first = o.pipeline_windows <= 0 ? 0
        : (kPipeWindowMib << 20) + (o.pipeline_windows >= 2 ? 2 * (int64_t) gdn_snapshot_bytes(ss) : 0);
    if (pipe_first > 0)
        std::fprintf(stderr, "architec generate: --pipeline-windows %d: %lld MiB of CUDA0 kept out of the expert cache "
                             "(the second verifier%s)\n", o.pipeline_windows, (long long) (pipe_first >> 20),
                     o.pipeline_windows >= 2 ? ", the GDN snapshots" : "");
    if (o.expert_cache < 0) {
        size_t free_b = 0, total_b = 0;
        // The batched prompt path's chunk buffers are allocated later, so reserve room for them here.
        // (with borrowing - the default with a profile - the prompt path lends cache slots instead)
        const bool borrow = !o.no_prefill_borrow && !o.expert_profile.empty();
        // a layer split's first stage: its prompt path's buffers and ring, counted (see stage_room)
        const int64_t prefill_mib =
            (o.prefill_chunk > 0 && !borrow)
                ? (multi_gpu ? (int64_t) (prefill_Prefill::bytes_needed(g, ss, o.prefill_chunk) >> 20) + 1
                             : 160 + (o.prefill_chunk * 680) / 1024)
                : 0;
        const int64_t blob = (int64_t) O::kernels_cpu_expert_layout().max_blob;
        int64_t mtp_bind = 0, reserve = 0, slots = 0;
        auto size_cache = [&] {
            O::gpu_mem_info(&free_b, &total_b);
            free_b = clamp_free_to_budget(free_b, false);   // Q4: the VRAM budget
            free_b += (size_t) blas_bytes;   // the matrix library's VRAM is the reserve's (above)
            // --vram-free-mib: what was free at the start beyond it is not counted, so a start with a few MiB more
            // free gets the same cache
            if (o.vram_free_mib >= 0 && start_free_b > ((size_t) o.vram_free_mib << 20))
                free_b -= std::min(free_b, start_free_b - ((size_t) o.vram_free_mib << 20));
            // the draft layer's head and logits are allocated when it binds, after this: the CJK draft subset makes
            // them ~110-180 MiB larger, and out of the reserve they left 16 GB cards below the stall line (upstream
            // b981f63)
            mtp_bind = (!o.mtp.empty() && native_head.loaded())
                           ? (int64_t) mtp.bind_bytes(native_head.row_bytes(), n_vocab) : 0;
            if (stages.empty())   // (with a layer split the slot drafters bind on the last stage, sized from its VRAM)
                for (const auto& d : slot_mtp) mtp_bind += (int64_t) d->bind_bytes(native_head.row_bytes(), n_vocab);
            reserve = (((int64_t) o.vram_reserve_mib + prefill_mib) << 20) + mtp_bind + pipe_first;
            // Not rounded: free VRAM moves the cache by a slot or two between starts, and with it the last bits of
            // the output (the 2026-10-02-new-machine record), but rounding to 64 slots cost the RTX 4070 3-4% of its
            // decode.  Runs that must give the same tokens fix the size with --expert-cache N.
            slots = ((int64_t) free_b - reserve) / blob;
            if (!profile.empty()) slots = std::min<int64_t>(slots, (int64_t) profile.size());
        };
        size_cache();
        // #496 (below): the slots a working cache needs
        const int64_t min_slots = (o.prefill_chunk > 0 && borrow)
            ? ((int64_t) prefill_Prefill::bytes_needed(g, ss, 256) + blob - 1) / blob + 128 : 1;
        if (slots < min_slots && o.batch > 0) {   // --batch: slots given back until it has them (drop_slots)
            while (slots < min_slots && o.batch > 0) {
                drop_slots(o.batch - 1, "a working expert cache", false);
                size_cache();
            }
            if (o.batch > 0)
                std::fprintf(stderr, "architec generate: --batch %d: %d slots run - more leave the expert cache fewer "
                                     "than the %lld slots it needs (fewer requests at once: the config's "
                                     "\"parallel\", --batch)\n", batch_asked, o.batch, (long long) min_slots);
            else
                std::fprintf(stderr, "architec generate: --batch is off: two slots leave the expert cache fewer than the "
                                     "%lld slots it needs\n", (long long) min_slots);
        }
        o.expert_cache = (int) std::max<int64_t>(slots, 0);
        std::fprintf(stderr, "architec generate: expert cache auto: %.2f GiB free, %d MiB reserved (+%lld MiB for the "
                             "draft head; %lld MiB of it the matrix library's) -> %d slots\n",
                     (double) free_b / 1073741824.0, o.vram_reserve_mib, (long long) (mtp_bind >> 20),
                     (long long) (blas_bytes >> 20), o.expert_cache);
        if (budget_mib > 0) log_vram_budget(vb_last);
        // #496 (upstream e1ee248, 4731a9b): the verify window cannot start without a cache, and a cache too small to
        // lend the prompt path a 256-token chunk's buffers (plus the 128 slots a loan leaves; one slot without
        // --prefill) makes it allocate its own on top - more than the reserve.  When the default reserve leaves less
        // than that (a small card), the reserve shrinks to what leaves exactly that cache, down to kSmallReserveMib:
        // what is allocated after the cache - the prompt path's own part, the verify buffers, the draft head - comes
        // out of the reserve, so the cache gets no more than it needs, and the serve check says so plainly when it
        // ends LOW (`reserve_adapted`).  A reserve given on the command line is kept.  No slot at all: the start
        // stops, saying what is short and what makes room.  A card the default reserve leaves that much is sized as
        // before.
        constexpr int kSmallReserveMib = 300;
        if (o.expert_cache < min_slots && !o.vram_reserve_given && o.vram_reserve_mib > kSmallReserveMib) {
            // the largest reserve (in MiB) that still leaves min_slots
            const int64_t fit_mib = ((int64_t) free_b - mtp_bind - pipe_first - min_slots * blob) / (1 << 20) - prefill_mib;
            if (fit_mib >= kSmallReserveMib) {
                const int r = (int) std::min<int64_t>(fit_mib, o.vram_reserve_mib);
                int64_t s2 = ((int64_t) free_b - ((((int64_t) r + prefill_mib) << 20) + mtp_bind + pipe_first)) / blob;
                // not below the slots a working cache needs (s2 >= min_slots: r leaves them)
                s2 = std::max<int64_t>(min_slots, s2);
                if (!profile.empty()) s2 = std::min<int64_t>(s2, (int64_t) profile.size());
                std::fprintf(stderr, "architec generate: expert cache auto: the %d MiB reserve leaves too few slots on "
                                     "this card (a working cache needs %lld): a %d MiB reserve instead -> %lld slots\n",
                             o.vram_reserve_mib, (long long) min_slots, r, (long long) s2);
                o.vram_reserve_mib = r;
                o.expert_cache = (int) s2;
                reserve_adapted = true;
            }
        }
        if (o.expert_cache == 0) {
            // what is short, and what makes room: the numbers a small card picks from
            const int64_t at_reserve = o.vram_reserve_given ? o.vram_reserve_mib
                                                            : std::min(o.vram_reserve_mib, kSmallReserveMib);
            const int64_t need_b = (((int64_t) at_reserve + prefill_mib) << 20) + mtp_bind + pipe_first + min_slots * blob;
            const int64_t short_mib = std::max<int64_t>(1, (need_b - (int64_t) free_b + (1 << 20) - 1) >> 20);
            const int64_t session_mib = (int64_t) (O::core_session_bytes(g, o.max_context, K) >> 20);
            const std::string reserve_tip =
                o.vram_reserve_given && o.vram_reserve_mib > kSmallReserveMib
                    ? ", a smaller --vram-reserve-mib (" + std::to_string(o.vram_reserve_mib) + " now; " +
                          std::to_string(kSmallReserveMib) + " is enough on a small card)"
                    : std::string();
            std::fprintf(stderr, "architec generate: no VRAM is left for the expert cache: it needs at least %lld slots "
                                 "(%lld MiB), about %lld MiB more than this card has free. To make room: a smaller "
                                 "--max-context (the session, mostly its KV cache, takes %lld MiB at %lld tokens), "
                                 "--kv q4_0, the English draft subset (setup --draft-vocab en; the draft head takes "
                                 "%lld MiB now)%s, images on the CPU, or close other programs that use the GPU\n",
                         (long long) min_slots, (long long) ((min_slots * blob) >> 20), (long long) short_mib,
                         (long long) session_mib, (long long) o.max_context, (long long) (mtp_bind >> 20),
                         reserve_tip.c_str());
        }
    } else if (multi_gpu && o.expert_cache > 0 && o.no_prefill_borrow) {
        // a layer split's prompt path with buffers of its own (--no-prefill-borrow): an explicit cache size leaves
        // room for them and the reserve, or the first prompt fails with "device buffers ... do not fit"
        size_t free_b = 0, total_b = 0;
        O::gpu_mem_info(&free_b, &total_b);
        free_b = clamp_free_to_budget(free_b, true);   // Q4: the VRAM budget
        const int64_t prefill_mib = o.prefill_chunk > 0 ? 160 + (o.prefill_chunk * 680) / 1024 : 0;
        const int64_t reserve = (((int64_t) o.vram_reserve_mib + prefill_mib) << 20) + pipe_first;
        const int64_t fit = std::max<int64_t>(((int64_t) free_b - reserve) / (int64_t) O::kernels_cpu_expert_layout().max_blob, 0);
        if (o.expert_cache > fit) {
            std::fprintf(stderr, "architec generate: layer split: --expert-cache %d leaves no room for the prompt path's "
                                 "buffers (%lld MiB) on CUDA0: %lld slots\n", o.expert_cache, (long long) prefill_mib,
                         (long long) fit);
            o.expert_cache = (int) fit;
        }
    }
    // the speculative loop and the serve path read the residency table, which an empty cache does not have: say so now,
    // before a long prompt is read for nothing (an 8 GB card at a 262K context, its KV cache in VRAM: four minutes)
    if (o.spec > 0 && o.expert_cache == 0) {
        std::fprintf(stderr, "architec generate: --spec %d needs an expert cache, and this card has no VRAM left for one "
                             "(see above): stopping before the prompt\n", o.spec);
        return 2;
    }
    // plan v0.3 P6: a native pack's blobs differ per layer, so the same VRAM holds more experts than slots of the
    // largest blob would (~30% more IQ3_XXS).  The shared cache sizes its slots in profile order.  That list does not
    // match --expert-cache-per-layer, whose range for a layer is layer * quota + n: a size cut for one layer could
    // land in another layer's slot (#369).  Every expert of a layer is one size, so there the list is `quota` copies
    // of each layer's own blob, in layer order; `--expert-cache N` stays the budget of N largest blobs, and the
    // quota is how many copies of every layer fit in it (upstream 818ec1c6).
    std::vector<int64_t> sized_slots;
    uint64_t per_layer_bytes = 0;
    if (native_pack && o.expert_cache > 0 && o.expert_cache_per_layer) {
        size_t free_b = 0, total_b = 0;
        O::gpu_mem_info(&free_b, &total_b);
        free_b = clamp_free_to_budget(free_b, true);   // Q4: the VRAM budget
        const auto& lay = O::kernels_cpu_expert_layout();
        const int asked = o.expert_cache;
        const uint64_t budget = (uint64_t) asked * lay.max_blob;
        const size_t keep_free = ((size_t) o.vram_reserve_mib << 20) + (size_t) pipe_first;
        const size_t free_room = free_b > keep_free ? free_b - keep_free : 0;
        const uint64_t cap = std::min<uint64_t>(budget, (uint64_t) free_room);
        uint64_t sum = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) sum += (lay.blob_bytes(l) + 255) / 256 * 256;
        int64_t q = sum > 0 ? (int64_t) (cap / sum) : 0;
        if (q > g.n_expert) q = g.n_expert;
        if (q > 0) {
            per_layer_bytes = sum;
            sized_slots.reserve((size_t) q * (size_t) g.n_layers);
            for (int64_t l = 0; l < g.n_layers; ++l)
                for (int64_t k = 0; k < q; ++k) sized_slots.push_back((int64_t) lay.blob_bytes(l));
            o.expert_cache = (int) sized_slots.size();
            std::fprintf(stderr, "architec generate: per-layer slots use each layer's blob: %d uniform slots "
                                 "(%.2f GiB) -> %d slots, %lld per layer (%.2f GiB)\n",
                         asked, (double) budget / 1073741824.0, o.expert_cache, (long long) q,
                         (double) ((uint64_t) q * per_layer_bytes) / 1073741824.0);
        }
    } else if (native_pack && o.expert_cache > 0 && !profile.empty()) {
        size_t free_b = 0, total_b = 0;
        O::gpu_mem_info(&free_b, &total_b);
        free_b = clamp_free_to_budget(free_b, true);   // Q4: the VRAM budget
        const auto& lay = O::kernels_cpu_expert_layout();
        // M3-1: own planner (ARCHI_EXPERT_CACHE_OWN=0 keeps the loop below): headroom beside the reserve
        static const bool plan_own = [] { const char* v = archi::env::get("ARCHI_EXPERT_CACHE_OWN"); return !(v && v[0] == '0'); }();
        bool planned = false;
        if (plan_own) {
            const char* hv = archi::env::get("ARCHI_VRAM_MIN_HEADROOM_MIB");
            // Wave 6 UMA: OS safety reserve (3 GiB) + graph reserve are already deducted in clamp_free_to_budget(),
            // so keep min_headroom lean (0 MiB unless explicitly overridden) to avoid double-deducting ~640 MiB.
            const long long headroom_mib = hv != nullptr ? std::max(0LL, std::atoll(hv)) : (uma_mode ? 0LL : 640LL);   // M8-2: 1024 -> 640
            archi_own::PlannerInput pin;
            pin.free_vram_bytes = (uint64_t) free_b;
            pin.vram_reserve_bytes = ((uint64_t) std::max(0, o.vram_reserve_mib) << 20) + (uint64_t) std::max<int64_t>(0, (int64_t) pipe_first);
            pin.min_headroom_bytes = (uint64_t) headroom_mib << 20;
            pin.requested_budget_bytes = (uint64_t) o.expert_cache * lay.max_blob;
            pin.profile = profile;
            pin.n_expert = g.n_expert;
            for (int64_t l = 0; l < g.n_layers; ++l) pin.layer_blob_bytes.push_back((uint64_t) lay.blob_bytes(l));
            archi_own::PlannerResult plan = archi_own::plan_expert_cache(pin);
            std::string perr;
            if (!archi_own::verify_plan(pin, plan, perr)) {
                std::fprintf(stderr, "architec generate: own cache planner: plan rejected (%s); using the built-in sizing\n", perr.c_str());
            } else {
                sized_slots = std::move(plan.sized_slots);
                o.expert_cache = (int) sized_slots.size();
                std::fprintf(stderr, "architec generate: own cache planner: %zu slots (%.2f GiB), reserve %.0f MiB + headroom %lld MiB -> predicted free ~%.0f MiB\n",
                             sized_slots.size(), (double) plan.planned_vram_bytes / 1073741824.0, (double) pin.vram_reserve_bytes / 1048576.0,
                             headroom_mib, (double) plan.predicted_free_bytes / 1048576.0);
                planned = true;
            }
        }
        if (!planned) {
        const uint64_t budget = (uint64_t) o.expert_cache * lay.max_blob;   // what the uniform sizing granted
        uint64_t used = 0;
        const size_t keep_free = ((size_t) o.vram_reserve_mib << 20) + (size_t) pipe_first;
        size_t free_room = free_b > keep_free ? free_b - keep_free : 0;
        uint64_t cap = std::min<uint64_t>(budget, (uint64_t) free_room);
        for (const auto& pr : profile) {
            const uint64_t b = (lay.blob_bytes(pr.first) + 255) / 256 * 256;
            if (used + b > cap) break;
            used += b;
            sized_slots.push_back((int64_t) lay.blob_bytes(pr.first));
        }
        // upstream #831: the sized-slots loop walks the profile's pairs, so the profile's length is the ceiling; an
        // explicit --expert-cache above it used to be cut with no word.  A warning only (the allocation is the same).
        if (!auto_cache && o.expert_cache > 0 && sized_slots.size() == profile.size() && (size_t) o.expert_cache > profile.size())
            std::fprintf(stderr, "architec generate: WARNING: --expert-cache %d is more than the %zu pairs of the profile %s: "
                                 "%zu slots (the profile is the ceiling on a native pack; a profile that ranks every "
                                 "(layer, expert) pair lifts it - tools/make_profile.py)\n", o.expert_cache,
                         profile.size(), o.expert_profile.c_str(), profile.size());
        o.expert_cache = (int) sized_slots.size();
        }
    }
    // M7-9 (Track A2): optional file_offset slot ordering (ARCHI_XCACHE_CONTIG_ORDER=1: fixed front half; =2: front
    // half and lent tail half each sorted independently by file_offset, preserving the hot/cold partition boundary and
    // total VRAM bytes identically so contiguous items can coalesce into multi-MiB H2D DMAs).
    int contig_order = 0;
    if (const char* co_env = archi::env::get("ARCHI_XCACHE_CONTIG_ORDER")) {
        const long v = std::strtol(co_env, nullptr, 10);
        if (v == 1 || v == 2) contig_order = (int) v;
    }
    std::vector<std::pair<int32_t, int32_t>> admit_pairs;
    if (contig_order > 0 && !auto_cache && !o.expert_cache_per_layer && !profile.empty() &&
        !sized_slots.empty() && sized_slots.size() <= profile.size()) {
        const auto& lay_co = O::kernels_cpu_expert_layout();
        const size_t n_co = sized_slots.size();
        admit_pairs.assign(profile.begin(), profile.begin() + n_co);
        const size_t split_co = n_co / 2;
        auto by_off = [&](const std::pair<int32_t, int32_t>& a, const std::pair<int32_t, int32_t>& b) {
            return lay_co.blob_offset(a.first, a.second) < lay_co.blob_offset(b.first, b.second);
        };
        std::stable_sort(admit_pairs.begin(), admit_pairs.begin() + (ptrdiff_t) split_co, by_off);
        if (contig_order == 2)
            std::stable_sort(admit_pairs.begin() + (ptrdiff_t) split_co, admit_pairs.end(), by_off);
        for (size_t i = 0; i < n_co; ++i) sized_slots[i] = (int64_t) lay_co.blob_bytes(admit_pairs[i].first);
    }
    // M7-7 (A-2): the NVMe is idle for the expert cache's allocation (~0.4 s): ask the OS, on arena_src's OWN view of
    // experts.bin (the mapping HostArenaPager made: no second view, no unmap), for the profiled pairs' pages.  Stopped and
    // joined right before the profile fill; the loader skips what it asked for.  A hint only.
    const char* cl_io_env = archi::env::get("ARCHI_OWN_CACHE_LOADER_IO");
    const bool xcache_uses_mmap = (cl_io_env != nullptr && std::string_view(cl_io_env) == "mmap");
    if (!same_view_started && xcache_uses_mmap && o.expert_cache > 0 && archi_own::same_view_prefetch_b70::enabled() &&
        srcp == &arena_src && !arena_src.arena_file_path().empty() && !profile.empty()) {
        startup_prefetcher.stop_thread();   // avoid two concurrent prefetchers competing over experts.bin
        const auto& elay = O::kernels_cpu_expert_layout();
        const uint8_t* blob0 = arena_src.blob_at(0, 0);
        const uint64_t view_cap = std::min<uint64_t>(arena_src.arena_mapped_bytes(), (uint64_t) elay.total);
        const size_t n_sv = std::min<size_t>(profile.size(), (size_t) o.expert_cache);
        if (blob0 != nullptr && elay.blob_offset(0, 0) == 0 && view_cap > 0 && n_sv > 0) {
            std::vector<archi_own::same_view_prefetch_b70::Span> spans;
            spans.reserve(n_sv);
            for (size_t i = 0; i < n_sv; ++i)
                spans.push_back({(uint64_t) elay.blob_offset(profile[i].first, profile[i].second),
                                 (size_t) elay.blob_bytes(profile[i].first)});
            (void) same_view_pf.start(blob0, view_cap, std::move(spans), 128);
        }
    }
    // M7-8 (A3): while xcache.open_sized commits 21.68 GiB VRAM (~426 ms), prefill leading 48 slots straight into the
    // borrowed startup_pool slab and warm subsequent experts.bin pages (pure Win32 ReadFile, zero SYCL/L0 calls).
    {
        const char* q4_buf_env = archi::env::get("ARCHI_Q4_BUFFERED_IO");
        const bool q4_direct_io = (q4_buf_env == nullptr || q4_buf_env[0] == '\0' || std::strcmp(q4_buf_env, "0") == 0);
        const bool xcache_is_crf = (cl_io_env == nullptr || *cl_io_env == 0 ||
                                    std::string_view(cl_io_env) == "cached_rf" || std::string_view(cl_io_env) == "rf");
        const int64_t total_exp = (int64_t) g.n_layers * (int64_t) g.n_expert;
        const bool will_all_resident = (o.expert_cache > 0 && total_exp > 0 && o.expert_cache >= total_exp);
        if (xcache_is_crf && !(q4_direct_io && will_all_resident && cl_io_env == nullptr) &&
            !auto_cache && o.expert_cache > 0 && sview.slab != nullptr &&
            srcp == &arena_src && !arena_src.arena_file_path().empty() && !profile.empty() &&
            archi_own::startup_prewarm_b70::xcache_preload_enabled()) {
            const auto& elay = O::kernels_cpu_expert_layout();
            const size_t n_pre = std::min<size_t>(profile.size(), (size_t) o.expert_cache);
            if (n_pre > 0) {
                std::vector<archi_own::startup_prewarm_b70::PreloadSpan> pspans;
                pspans.reserve(n_pre);
                for (size_t i = 0; i < n_pre; ++i)
                    pspans.push_back({(uint64_t) elay.blob_offset(profile[i].first, profile[i].second),
                                      (size_t) elay.blob_bytes(profile[i].first)});
                (void) xcache_preloader.start(arena_src.arena_file_path(), std::move(pspans),
                                              static_cast<uint8_t*>(sview.slab), sview.slab_bytes, 48, 16);
            }
        }
    }
    if (o.expert_cache > 0) {
        // keep the first `keep_bytes` of the cache (the profile's hottest experts first); false when nothing is left
        auto shrink_to = [&](int64_t keep_bytes) -> bool {
            if (keep_bytes <= 0) { o.expert_cache = 0; sized_slots.clear(); return false; }
            if (per_layer_bytes > 0) {
                // whole per-layer lists: cutting the list short would put a layer's blob in the next layer's range
                const auto& lay = O::kernels_cpu_expert_layout();
                int64_t q = keep_bytes / (int64_t) per_layer_bytes;
                if (q > g.n_expert) q = g.n_expert;
                sized_slots.clear();
                if (q <= 0) { o.expert_cache = 0; return false; }
                for (int64_t l = 0; l < g.n_layers; ++l)
                    for (int64_t k = 0; k < q; ++k) sized_slots.push_back((int64_t) lay.blob_bytes(l));
                o.expert_cache = (int) sized_slots.size();
                return true;
            }
            if (!sized_slots.empty()) {
                int64_t used = 0;
                size_t keep = 0;
                while (keep < sized_slots.size() && used + (sized_slots[keep] + 255) / 256 * 256 <= keep_bytes)
                    used += (sized_slots[keep++] + 255) / 256 * 256;
                sized_slots.resize(keep);
                o.expert_cache = (int) keep;
            } else {
                o.expert_cache = (int) (keep_bytes / (int64_t) O::kernels_cpu_expert_layout().max_blob);
            }
            if (o.expert_cache <= 0) { o.expert_cache = 0; sized_slots.clear(); return false; }
            return true;
        };
        auto cache_bytes = [&]() -> int64_t {
            if (sized_slots.empty()) return (int64_t) o.expert_cache * (int64_t) O::kernels_cpu_expert_layout().max_blob;
            int64_t b = 0;
            for (const int64_t s : sized_slots) b += (s + 255) / 256 * 256;
            return b;
        };
        // With `--expert-cache auto` the reserve must still be free once the slots are written. Zero the slots,
        // check free memory again, and reopen a smaller cache if the reserve is short.
        // ARCHI_TEST_CACHE_FAIL=N: the first N opens fail as an out-of-commit cudaMalloc does (tests the retry)
        int fake_fails = archi::env::get("ARCHI_TEST_CACHE_FAIL") ? (int) std::strtol(archi::env::get("ARCHI_TEST_CACHE_FAIL"), nullptr, 10) : 0;
        int failed = 0;
        // the xe driver gives VRAM only with as much RAM free beside it, and the file cache does not count as free
        // there: the OS is made to give it back first (PlainModel's open_experts)
        // Wave 6 Stage S1-2: skip platform_make_free_ram on UMA zero-copy usm_host slab — Direct I/O bypasses the OS
        // file cache, and transiently touching cache_bytes + 2 GiB on 32 GiB UMA starves the iGPU / triggers WDDM TDR.
        if (!uma_zc_slab && core_Runtime::get().device().get_backend() == sycl::backend::ext_oneapi_level_zero)
            O::platform_make_free_ram((uint64_t) cache_bytes() + (2ull << 30));
        for (int attempt = 0;; ++attempt) {
            bool ok = false;
            if (fake_fails > 0) {
                --fake_fails;
                err = "ExpertCache: device allocation failed: out of memory (ARCHI_TEST_CACHE_FAIL)";
            } else {
                // M7-5 (A3): skip full 21.42 GiB initial memset(0) when profile fill will immediately overwrite every slot.
                static const bool skip_zero_env = [] {
                    const char* v = archi::env::get("ARCHI_OWN_CACHE_SKIP_ZERO");
                    return !(v != nullptr && v[0] == '0');
                }();
                const size_t want_slots_sz = sized_slots.empty() ? (size_t) std::max(0, o.expert_cache) : sized_slots.size();
                const bool can_skip_zero = skip_zero_env && (!auto_cache || uma_zc_slab) && !profile.empty() &&
                                           profile.size() >= want_slots_sz && srcp != nullptr;
                xcache.set_skip_initial_zero(can_skip_zero);
                // Wave 6 Stage S1-2: WDDM Level Zero rejects or device-loses a single 13-16 GiB malloc_host slab,
                // whereas 1-2 GiB pieces pass up to 21+ GiB combined with 100% GPU direct-read parity.
                if (uma_zc_slab) {
                    const char* pm = archi::env::get("ARCHI_UMA_PIECE_MIB");
                    const int64_t piece_mib = (pm != nullptr && pm[0] != '\0')
                                                  ? std::clamp<int64_t>(std::strtoll(pm, nullptr, 10), 256, 8192)
                                                  : 2048LL;
                    xcache.set_max_piece((uint64_t) piece_mib << 20);
                }
                ok = sized_slots.empty()
                    ? xcache.open(o.expert_cache, g.n_layers, g.n_expert, (int64_t) O::kernels_cpu_expert_layout().max_blob, err)
                    : xcache.open_sized(sized_slots, g.n_layers, g.n_expert, err);
            }
            if (!ok) {
                // An auto cache retries a smaller size if the allocation fails.  The size comes from what the
                // device says it has NOW: a refused allocation leaves its bytes counted as used, so every smaller
                // whole-arena retry after it is refused by open()'s own check (the B70's xe driver, 2026-10-22:
                // 25.5 GiB refused with 26.4 GiB reported free, then eight 3/4 retries, all refused) - a fresh
                // figure asks once at the size that can fit, or stops at once when nothing can.
                int64_t from = cache_bytes() / 4 * 3;
                size_t fb = 0, tb = 0;
                if (!uma_zc_slab && O::gpu_mem_info(&fb, &tb))   // the reserve's floor: the loop's own check has the exact one
                    from = std::min<int64_t>(from, (int64_t) fb - (((int64_t) o.vram_reserve_mib << 20) + (64ll << 20)));
                if (auto_cache && failed < 8 && shrink_to(from)) {
                    ++failed;
                    std::fprintf(stderr, "architec generate: %s; trying a smaller expert cache: %d slots\n", err.c_str(),
                                 o.expert_cache);
                    continue;
                }
                std::fprintf(stderr, "architec generate: %s\n", err.c_str());
                return 1;
            }
            if (uma_zc_slab || !auto_cache || attempt - failed >= 6) break;
            xcache.zero_arena();   // in pieces, a memset from slot 0 would walk off the first piece
            O::gpu_device_sync();
            size_t free_b = 0, total_b = 0;
            O::gpu_mem_info(&free_b, &total_b);
            const int64_t want = ((int64_t) o.vram_reserve_mib << 20) + pipe_first;
            if ((int64_t) free_b >= want - (64ll << 20)) break;
            // short by (want - free); a figure of 0 only says "at least", so then give back a quarter as well
            int64_t give = want - (int64_t) free_b + (64ll << 20);
            if (free_b < ((size_t) 16 << 20)) give = std::max<int64_t>(give, xcache.bytes() / 4);
            const int64_t keep_bytes = xcache.bytes() - give;
            std::fprintf(stderr, "architec generate: only %lld MiB free once the slots are written (reserve %d MiB); "
                                 "shrinking the expert cache\n", (long long) (free_b >> 20), o.vram_reserve_mib);
            xcache.close();
            if (!shrink_to(keep_bytes)) break;
        }
        if (failed > 0 && o.expert_cache > 0)
            std::fprintf(stderr, "architec generate: expert cache: %d slots (%.2f GiB) after %d smaller tries - a bigger "
                                 "page file lets it use more of the free VRAM\n",
                         o.expert_cache, (double) xcache.bytes() / 1073741824.0, failed);
    }
    if (o.expert_cache > 0) {
        std::fprintf(stderr, "architec generate: expert cache %lld slots, %.2f GiB of VRAM; policy is\n",
                     (long long) xcache.slots(), xcache.gib());
        O::mem_mark("opening the expert cache");
        startup_chrono.mark("xcache_alloc");
        if (defer_preload) start_preload();   // M7-6 (A5): the kernel builds run beside the profile fill
        xcache.set_per_layer_admission(o.expert_cache_per_layer);
        // Round 328 warned here that the GPU hit path was wrong (tokens diverged from a cache-off run from
        // token 0). That fault was fixed long since (native_expert_parity, expert_parity, the grouped kernels'
        // tests), and the warning outlived it (issue #23). What remains is rounding: a GPU expert and the CPU's
        // compute the same quantized expert with different float order, so a near-tie can flip. Measured teacher-
        // forced on 2,557 tokens (bench/results/2026-09-27-cache-parity): 95-98% same top-1, and perplexity equal
        // (on - off = -0.005 +- 0.005 nats). Neither output is more correct than the other.
        std::fprintf(stderr,
                     "architec generate: the GPU computes the experts in the cache; it rounds differently from the CPU,\n"
                     "                 so a reply can differ slightly from a run without the cache (same quality:\n"
                     "                 measured teacher-forced on 2,557 tokens: 95-98%% same top-1).\n");
        if (o.expert_cache_per_layer) {
            int64_t lo = 0, hi = 0;
            xcache.layer_slot_range(0, lo, hi);
            std::fprintf(stderr, "                 R4.2g PER-LAYER: each layer owns %lld slots (%lld..%lld).\n",
                         (long long) (hi - lo), (long long) lo, (long long) (hi - 1));
        } else if (profile.empty()) {
            std::fprintf(stderr, "                 compulsory-miss (fills with whatever the run routes first).\n");
        } else {
            std::fprintf(stderr, "                 PROFILE, ranked by routing frequency, no eviction.\n");
        }
    }
    // ---- R4.2e: fill the tier from the profile.  This is the only place the plan is applied, and it runs
    // ONCE: with `slots` pairs and `slots` slots the cache is full when this returns, so the decode-time
    // admission finds no room and every non-profiled expert stays a CPU miss.  That is what makes the profile
    // the policy rather than a hint.
    // M7-6 (A1): the idle-NVMe window is over: the pre-warm ends (the loader reads from here) and tells how far it got
    startup_prefetcher.stop_thread();
    same_view_pf.stop();   // M7-7: joined (never unmaps: the view is arena_src's)
    xcache_preloader.stop();   // M7-8 (A3): joined before load_expert_cache touches borrowed slab
    const auto xcache_pre_res = xcache_preloader.result();
    if (xcache_pre_res.prefix > 0 || xcache_preloader.scratch_bytes_read() > 0)
        std::fprintf(stderr, "architec: xcache_preload: %zu/%zu slots staged, %.1f MiB warmed\n",
                     xcache_pre_res.prefix, xcache_preloader.slots_planned(),
                     (double) xcache_preloader.scratch_bytes_read() / 1048576.0);
    const uint64_t startup_prewarmed_upto =
        same_view_pf.spans_prefetched() > 0 ? same_view_pf.max_prefetched_offset()
                                            : startup_prefetcher.max_prefetched_offset();
    if (startup_prefetcher.spans_prefetched() > 0)
        std::fprintf(stderr, "architec: startup_prefetch: prewarmed %zu/%zu spans\n", startup_prefetcher.spans_prefetched(),
                     startup_prefetcher.spans_total());
    if (same_view_pf.spans_prefetched() > 0)
        std::fprintf(stderr, "architec: same_view_prefetch: prewarmed %zu/%zu spans\n", same_view_pf.spans_prefetched(),
                     same_view_pf.spans_total());
    int64_t prefilled = 0;
    if (!profile.empty() && srcp != nullptr) {
        const int64_t want = std::min<int64_t>((int64_t) profile.size(), xcache.slots());
        // mapped reads: advise the next `fill_ahead` pairs so their reads overlap; ARCHI_FILL_AHEAD=0 turns it off
        int64_t fill_ahead = 0;
        if (srcp == &src && !src.unbuffered()) {
            const char* v = archi::env::get("ARCHI_FILL_AHEAD");
            fill_ahead = v == nullptr ? 256 : std::max<int64_t>(0, std::strtol(v, nullptr, 10));
            if (fill_ahead > 0 && !src.advise_pairs(profile.data(), std::min<int64_t>(fill_ahead, want))) fill_ahead = 0;
            std::fprintf(stderr, "architec generate: the profile fill asks for %lld pairs ahead (ARCHI_FILL_AHEAD)\n",
                         (long long) fill_ahead);
        }
        const auto fill_t0 = std::chrono::steady_clock::now();
        uint64_t fill_bytes = 0;
        // M7-1 (B1): the arena's profile fill as a pipeline (own/memory/expert_cache_loader_b70.hpp).  Same slots, same
        // bytes as the blocking loop below (admission order unchanged); only the read order and the copies overlap.
        // ARCHI_OWN_CACHE_LOADER=0 keeps the blocking loop.
        std::string own_loader_tag;
        bool own_loader_done = false;
        // Wave 6 Stage S1-2 (UMA zero-copy usm_host slab): read experts.bin straight into the host-USM expert cache
        // slab via FILE_FLAG_NO_BUFFERING (0 H2D DMA copies, 0 staging memory, 0 OS file-cache duplication).
        if (uma_zc_slab && srcp == &arena_src && want > 0 && !arena_src.arena_file_path().empty() &&
            archi::env::get("ARCHI_OWN_CACHE_LOADER_IO") == nullptr) {
            const auto& lay0 = O::kernels_cpu_expert_layout();
            const auto& active_pairs = (!admit_pairs.empty() && (int64_t) admit_pairs.size() >= want) ? admit_pairs : profile;
            std::vector<archi_own::q4_uma_io::DirectSlabItem> ditems;
            ditems.reserve((size_t) want);
            bool all_ok = true;
            for (int64_t i = 0; i < want; ++i) {
                const int32_t slot = xcache.admit(active_pairs[(size_t) i].first, active_pairs[(size_t) i].second);
                if (slot == O::core_kNotResident) break;
                uint8_t* dst = xcache.device_slot(slot);
                if (dst == nullptr) { all_ok = false; break; }
                archi_own::q4_uma_io::DirectSlabItem di;
                di.file_offset = lay0.blob_offset(active_pairs[(size_t) i].first, active_pairs[(size_t) i].second);
                di.bytes = (size_t) lay0.blob_bytes(active_pairs[(size_t) i].first);
                di.dst_ptr = dst;
                ditems.push_back(di);
            }
            archi_own::q4_uma_io::DirectSlabStats dsts;
            std::string derr;
            if (all_ok && archi_own::q4_uma_io::load_direct_to_host_slab(arena_src.arena_file_path(), ditems, 4, dsts, derr)) {
                xcache.add_fills((int64_t) ditems.size());
                prefilled = (int64_t) ditems.size();
                fill_bytes = dsts.bytes_loaded;
                own_loader_done = true;
                char tag[192];
                std::snprintf(tag, sizeof tag, " [uma-direct-slab w=%d zc=%zu bn=%zu h2d=0 io=direct_1x]",
                              dsts.workers, dsts.direct_zero_copy_items, dsts.bounce_items);
                own_loader_tag = tag;
            } else {
                std::fprintf(stderr, "architec: uma-direct-slab fallback (%s); falling back to blocking fill\n",
                             derr.c_str());
                for (int64_t i = 0; i < (int64_t) ditems.size(); ++i) {
                    const auto& pr = active_pairs[(size_t) i];
                    const int32_t sl = xcache.slot_of(pr.first, pr.second);
                    const uint8_t* b = O::blob_to_copy(srcp, pr.first, pr.second, fill_tmp);
                    if (b == nullptr || !xcache.fill_slot_blocking(sl, b, err, (int64_t) ditems[(size_t) i].bytes)) {
                        std::fprintf(stderr, "architec generate: the profile fill failed at pair %lld: %s\n",
                                     (long long) i, err.c_str());
                        return 1;
                    }
                    fill_bytes += ditems[(size_t) i].bytes;
                    ++prefilled;
                }
                own_loader_done = true;
            }
        }
        if (!own_loader_done && srcp == &arena_src && want > 0 && [] { const char* v = archi::env::get("ARCHI_OWN_CACHE_LOADER"); return !(v != nullptr && v[0] == '0'); }()) {
            namespace cl = archi_own::cache_loader_b70;
            const auto& lay0 = O::kernels_cpu_expert_layout();
            std::vector<cl::LoadItem> items;
            items.reserve((size_t) want);
            bool direct = true;
            const auto& active_pairs = (!admit_pairs.empty() && (int64_t) admit_pairs.size() >= want) ? admit_pairs : profile;
            for (int64_t i = 0; i < want; ++i) {   // the admissions, in the blocking loop's order
                const int32_t slot = xcache.admit(active_pairs[(size_t) i].first, active_pairs[(size_t) i].second);
                if (slot == O::core_kNotResident) break;
                cl::LoadItem it;
                it.slot = slot;
                it.layer = active_pairs[(size_t) i].first;
                it.expert = active_pairs[(size_t) i].second;
                it.file_offset = lay0.blob_offset(it.layer, it.expert);
                it.bytes = (size_t) lay0.blob_bytes(it.layer);
                it.src_ptr = arena_src.blob_at(it.layer, it.expert);
                it.dst_ptr = xcache.device_slot(slot);
                if (it.src_ptr == nullptr || it.dst_ptr == nullptr) direct = false;
                items.push_back(it);
            }
            cl::LoaderConfig lcfg;
            lcfg.file_path = arena_src.arena_file_path();   // M7-4 (A3): empty unless the own pager maps the file -> mmap path
            // Wave 6 Stage S1 (UMA): default to FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED IOCP 1x loader so
            // experts.bin never enters OS file cache / WorkingSet (eliminates 10-13 GiB double residency).
            // Explicit ARCHI_OWN_CACHE_LOADER_IO env always overrides inside apply_env(cfg).
            if (uma_mode && !lcfg.file_path.empty() && archi::env::get("ARCHI_OWN_CACHE_LOADER_IO") == nullptr) {
                lcfg.io_mode = cl::IoMode::Overlapped;
                lcfg.use_direct_io = true;
                lcfg.overlapped_qd = 16;
                lcfg.overlapped_slots = 32;
                lcfg.overlapped_inflight = 8;
            } else if (!uma_mode && !lcfg.file_path.empty() && archi::env::get("ARCHI_OWN_CACHE_LOADER_IO") == nullptr) {
                // Post-v1.15.1 Stage 1: when Q4 is 100% VRAM-resident (slots >= total_experts), caching experts.bin in
                // Windows Standby List has zero reuse value and evicts H's warm cache on Cockpit switches.
                const char* q4_buf_env = archi::env::get("ARCHI_Q4_BUFFERED_IO");
                const bool q4_direct_io = (q4_buf_env == nullptr || q4_buf_env[0] == '\0' || std::strcmp(q4_buf_env, "0") == 0);
                const int64_t total_exp = (int64_t) g.n_layers * (int64_t) g.n_expert;
                if (q4_direct_io && total_exp > 0 && want >= total_exp) {
                    lcfg.io_mode = cl::IoMode::Overlapped;
                    lcfg.use_direct_io = true;
                }
            }
            lcfg.prewarmed_upto_offset = startup_prewarmed_upto;   // M7-6 (A1): the pre-warm asked for these already
            lcfg.borrowed_slab = sview.slab;   // M7-7: the startup pool's pinned slab + events (never freed / destroyed there)
            lcfg.borrowed_slab_bytes = sview.slab_bytes;
            lcfg.borrowed_events = sview.events;
            lcfg.borrowed_event_count = sview.event_count;
            lcfg.preloaded_prefix_count = xcache_pre_res.prefix;
            lcfg.preloaded_stride = xcache_pre_res.stride;
            lcfg.preloaded_total_items = xcache_pre_res.total_items;
            lcfg.preloaded_stage_base = xcache_pre_res.stage_base;
            lcfg.preloaded_fingerprint = xcache_pre_res.fingerprint;
            // M7-9 (Track A2): optional dedicated hardware Copy Engine queue (ARCHI_XCACHE_COPY_QUEUE=1)
            struct CopyQueueGuard {
                typename O::gpu_Stream st = nullptr;
                ~CopyQueueGuard() {
                    if (st != nullptr) {
                        (void) O::gpu_stream_sync(st);
                        O::gpu_stream_destroy(st);
                    }
                }
            } cq_guard;
            if (const char* cqe = archi::env::get("ARCHI_XCACHE_COPY_QUEUE"); cqe != nullptr && cqe[0] == '1') {
                cq_guard.st = O::gpu_stream_create_copy();
            }
            struct LoaderCallCtx {
                const core_ArenaExpertSource* arena;
                typename O::gpu_Stream stream;
            } lctx{&arena_src, cq_guard.st};
            cl::LoaderStats lstats;
            cl::LoaderOps ops;
            ops.alloc_host = [](size_t n, void*) -> void* { return O::gpu_alloc_host(n); };
            ops.free_host = [](void* p, void*) { O::gpu_free(p); };
            ops.event_create = [](void*) -> void* {
                gpu_Event* e = nullptr;
                return O::gpu_event_create(&e) ? static_cast<void*>(e) : nullptr;
            };
            ops.event_destroy = [](void* e, void*) { O::gpu_event_destroy(static_cast<gpu_Event*>(e)); };
            ops.event_sync = [](void* e, void*) { return O::gpu_event_sync(static_cast<const gpu_Event*>(e)); };
            ops.copy_async_done = [](void* dst, const void* s, size_t n, void* done, void* c) {
                auto* lc = static_cast<LoaderCallCtx*>(c);
                return O::gpu_copy_async_after(dst, s, n, lc->stream, nullptr, static_cast<gpu_Event*>(done));
            };
            ops.copy_async_nodone = [](void* dst, const void* s, size_t n, void* c) {
                auto* lc = static_cast<LoaderCallCtx*>(c);
                return O::gpu_copy_async(dst, s, n, lc->stream);
            };
            ops.event_record = [](void* ev, void* c) {
                auto* lc = static_cast<LoaderCallCtx*>(c);
                return O::gpu_event_record(static_cast<gpu_Event*>(ev), lc->stream);
            };
            ops.stream_sync = [](void* c) {
                auto* lc = static_cast<LoaderCallCtx*>(c);
                return O::gpu_stream_sync(lc->stream);
            };
            ops.prefetch_pairs = [](const std::pair<int32_t, int32_t>* pr, size_t n, void* c) {
                auto* lc = static_cast<LoaderCallCtx*>(c);
                (void) lc->arena->advise_pairs(pr, (int64_t) n);
            };
            ops.ctx = &lctx;
            const cl::LoadStatus status = direct ? cl::load_expert_cache(items, lcfg, ops, lstats) : cl::LoadStatus::FallbackSync;
            if (status == cl::LoadStatus::Ok) {
                xcache.add_fills((int64_t) items.size());
                prefilled = (int64_t) items.size();
                fill_bytes = lstats.bytes_loaded;
                own_loader_done = true;
                char tag[192];
                std::snprintf(tag, sizeof tag, " [own-loader w=%d s=%d nt=%d b=%d pre=%zu io=%s r=%zu h=%zu cq=%d co=%d]",
                              lstats.workers, lstats.stage_slots, lcfg.use_nt ? 1 : 0, lstats.sync_batch,
                              lstats.preloaded_slots, lstats.io_mode_tag.c_str(), lstats.read_calls,
                              lstats.h2d_calls, cq_guard.st != nullptr ? 1 : 0, contig_order);
                own_loader_tag = tag;
            } else {
                std::fprintf(stderr, "architec generate: the own cache loader %s: the blocking fill\n",
                             status == cl::LoadStatus::Error ? "failed" : "is not available");
                for (const cl::LoadItem& it : items) {   // the same slots, one by one (idempotent over a partial run)
                    const uint8_t* b = O::blob_to_copy(srcp, it.layer, it.expert, fill_tmp);
                    if (b == nullptr || !xcache.fill_slot_blocking(it.slot, b, err, (int64_t) it.bytes)) {
                        std::fprintf(stderr, "architec generate: the profile fill failed at pair %lld: %s\n",
                                     (long long) prefilled, err.c_str());
                        return 1;
                    }
                    fill_bytes += it.bytes;
                    ++prefilled;
                }
                own_loader_done = true;   // the admissions are done; nothing is left for the loop below
            }
        }
        const auto& fb_pairs = (!admit_pairs.empty() && (int64_t) admit_pairs.size() >= want) ? admit_pairs : profile;
        for (int64_t i = 0; !own_loader_done && i < want; ++i) {
            if (fill_ahead > 0 && i + fill_ahead < want) (void) src.advise_pairs(fb_pairs.data() + i + fill_ahead, 1);
            const int32_t slot = xcache.admit(fb_pairs[(size_t) i].first, fb_pairs[(size_t) i].second);
            if (slot == O::core_kNotResident) break;
            const uint8_t* b = O::blob_to_copy(srcp, fb_pairs[(size_t) i].first, fb_pairs[(size_t) i].second, fill_tmp);
            if (b == nullptr || !xcache.fill_slot_blocking(slot, b, err,
                    (int64_t) O::kernels_cpu_expert_layout().blob_bytes(fb_pairs[(size_t) i].first))) {
                std::fprintf(stderr, "architec generate: the profile fill failed at pair %lld: %s\n",
                             (long long) i, err.c_str());
                return 1;
            }
            fill_bytes += O::kernels_cpu_expert_layout().blob_bytes(fb_pairs[(size_t) i].first);
            ++prefilled;
        }
        // M7-5 (A3) fail-safe: if skip_initial_zero was active and any slot remained unfilled, zero it explicitly.
        if (xcache.skip_initial_zero() && prefilled < xcache.slots()) {
            std::vector<uint8_t> filled_bm((size_t) xcache.slots(), 0);
            for (int64_t l = 0; l < g.n_layers; ++l)
                for (int64_t e = 0; e < g.n_expert; ++e) {
                    const int32_t sl = xcache.slot_of(l, e);
                    if (sl >= 0 && (size_t) sl < filled_bm.size()) filled_bm[(size_t) sl] = 1;
                }
            int64_t zeroed_rem = 0;
            for (int32_t sl = 0; sl < (int32_t) xcache.slots(); ++sl) {
                if (!filled_bm[(size_t) sl]) {
                    if (!xcache.zero_slot(sl)) {
                        std::fprintf(stderr, "architec generate: failed to zero unfilled expert cache slot %d\n", sl);
                        return 1;
                    }
                    ++zeroed_rem;
                }
            }
            if (zeroed_rem > 0) O::gpu_device_sync();
        }
        const double fill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - fill_t0).count();
        // **AND ONE SLOT IS READ BACK AND COMPARED.**  A residency table that is right about indices and wrong
        // about bytes produces a plausible token, which is this project's most expensive failure mode; the
        // cache's own `verify_slot` is the check and it costs one 1.38 MB D2H at startup.
        if (prefilled > 0) {
            const auto& lay_v = O::kernels_cpu_expert_layout();
            const int64_t v_bytes = (int64_t) lay_v.blob_bytes(profile[0].first);
            const uint8_t* v_ref = nullptr;
            if (uma_zc_slab && srcp == &arena_src && !arena_src.arena_file_path().empty()) {
                // Verify via DirectColdReader so MapViewOfFile is never faulted even for slot 0
                archi_own::q4_uma_io::DirectColdReader vr;
                std::string verr;
                fill_tmp.resize((size_t) v_bytes);
                if (vr.open(arena_src.arena_file_path(), verr) &&
                    vr.read_at(lay_v.blob_offset(profile[0].first, profile[0].second), (size_t) v_bytes, fill_tmp.data())) {
                    v_ref = fill_tmp.data();
                }
            }
            if (v_ref == nullptr) v_ref = O::blob_to_copy(srcp, profile[0].first, profile[0].second, fill_tmp);
            if (!xcache.verify_slot(xcache.slot_of(profile[0].first, profile[0].second), v_ref, err, v_bytes)) {
                std::fprintf(stderr, "architec generate: %s\n", err.c_str());
                return 1;
            }
        }
        O::mem_mark("the profile fill");
        startup_chrono.mark("xcache_prefill");
        std::fprintf(stderr, "architec generate: pre-filled %lld of %lld slots from the profile in %.1f s (%.0f MB/s)%s; "
                             "slot 0 verified\n",
                     (long long) prefilled, (long long) want, fill_s,
                     fill_s > 0 ? (double) fill_bytes / 1e6 / fill_s : 0.0, own_loader_tag.c_str());
    }
    // M7-7 (A-2): every startup load is done: the 100 MiB pinned slab and the 32 events go back before the steady state
    // (stream_sync first; nothing below borrows them).  Idempotent; the destructor covers the early returns.
    sview = archi_own::startup_staging_pool_b70::BorrowedStagingView{};
    pool_ev_u64.clear();
    startup_pool.release();
    if (defer_preload) start_preload();   // M7-6 (A5): the safety net (no expert cache: it was not started above)
    // M7-6 (A2): the embedding table's background copy must be done before the first gather (the layer graphs, the
    // prompt path, the verify windows and the drafter all read it)
    if (!native_embed.wait_ready(err)) {
        std::fprintf(stderr, "architec generate: %s\n", err.c_str());
        return 1;
    }

    for (auto& stp : stages) {
        GpuStage& st = *stp;
        const auto& lay = O::kernels_cpu_expert_layout();
        int64_t bind = 0;   // the drafters bind on the last stage, after its cache (with its head)
        if (&st == stages.back().get() && !o.mtp.empty() && st.head.loaded()) {
            bind = (int64_t) mtp.bind_bytes(st.head.row_bytes(), n_vocab);
            for (const auto& d : slot_mtp) bind += (int64_t) d->bind_bytes(st.head.row_bytes(), n_vocab);
        }
        const int64_t room = stage_room(st.dev, true, st.ss, bind);
        const core_OnDevice on(st.dev);
        // the expert arena is registered for device copies with CUDA0's context only: this GPU's fills and adaptive
        // swaps copied from it as pageable memory (B70 + 4070, iq3_s: the swaps took 4.5 ms a window against 0.1).
        // LAYER SPLIT, same process only: one RAM expert region serves every stage
        if (st.dev != 0 && !srcp->register_on(st.dev, err))
            std::fprintf(stderr, "architec generate: layer split, CUDA%d: %s; its copies from the arena are slower\n",
                         st.dev, err.c_str());
        std::vector<int64_t> sized;
        int64_t used = 0;
        for (const auto& pr : st.profile) {
            const int64_t b = native_pack ? ((int64_t) lay.blob_bytes(pr.first) + 255) / 256 * 256 : (int64_t) lay.max_blob;
            if (used + b > room) break;
            used += b;
            sized.push_back((int64_t) lay.blob_bytes(pr.first));
        }
        // its prompt path borrows from this cache, and every stage reads prompts in one chunk size: a cache that holds
        // all its layers' experts in less than the room gets empty slots too, up to what the largest chunk borrows
        // (B70 + 4070, IQ2_XS, K=45: the 4070's 3 layers held 1.3 GiB, and 30K-token prompts read in 3072-token
        // chunks took 25.3 s against 14.6 s on the B70 alone in 32768-token ones)
        if (o.prefill_chunk > 0 && !o.no_prefill_borrow && sized.size() == st.profile.size()) {
            const int64_t top = o.prefill_auto ? std::max<int64_t>(8192, std::min<int64_t>(32768, o.max_context))
                                               : o.prefill_chunk;
            const int64_t want = (int64_t) prefill_Prefill::bytes_needed(g, st.ss, top) * 100 / 85 +
                                 128 * (int64_t) lay.max_blob;
            while (used < want && used + (int64_t) lay.max_blob <= room) {
                used += (int64_t) lay.max_blob;
                sized.push_back((int64_t) lay.max_blob);
            }
        }
        // upstream #841: a stage's cache can fail to open with the VRAM free (the free figure ran high): it is tried
        // again with 90% of the slots, up to 3 times, each try said.  Nothing changes when the first open works.
        bool stage_open = false;
        for (int attempt = 0; !sized.empty(); ++attempt) {
            stage_open = native_pack ? st.cache.open_sized(sized, g.n_layers, g.n_expert, err)
                                     : st.cache.open((int64_t) sized.size(), g.n_layers, g.n_expert, (int64_t) lay.max_blob, err);
            if (stage_open || attempt >= 3) break;
            const size_t keep = sized.size() * 9 / 10;
            std::fprintf(stderr, "architec generate: layer split, CUDA%d expert cache: %s; trying %zu of %zu slots "
                                 "(try %d of 3)\n", st.dev, err.c_str(), keep, sized.size(), attempt + 1);
            if (keep == 0) break;
            st.cache.close();
            sized.resize(keep);
        }
        if (!stage_open) {
            std::fprintf(stderr, "architec generate: layer split, CUDA%d expert cache: %s\n", st.dev,
                         sized.empty() ? ("no room (" + std::to_string(room >> 20) + " MiB left after the reserve; on a "
                                          "GPU without memory of its own the RAM the expert arena holds is gone)")
                                             .c_str()
                                       : err.c_str());
            return 1;
        }
        int64_t filled = 0;
        for (const auto& pr : st.profile) {
            if (filled >= st.cache.slots()) break;
            const int32_t slot = st.cache.admit(pr.first, pr.second);
            if (slot == O::core_kNotResident) break;
            const uint8_t* b = O::blob_to_copy(srcp, pr.first, pr.second, fill_tmp);
            if (b == nullptr || !st.cache.fill_slot_blocking(slot, b, err, (int64_t) lay.blob_bytes(pr.first))) {
                std::fprintf(stderr, "architec generate: layer split, CUDA%d profile fill failed at pair %lld: %s\n",
                             st.dev, (long long) filled, err.c_str());
                return 1;
            }
            ++filled;
        }
        st.held = filled;
        if (filled == 0 || !st.cache.verify_slot(st.cache.slot_of(st.profile[0].first, st.profile[0].second),
                                                 O::blob_to_copy(srcp, st.profile[0].first, st.profile[0].second, fill_tmp), err,
                                                 (int64_t) lay.blob_bytes(st.profile[0].first))) {
            std::fprintf(stderr, "architec generate: layer split, CUDA%d expert cache: %s\n", st.dev,
                         filled == 0 ? "nothing filled" : err.c_str());
            return 1;
        }
        std::fprintf(stderr, "architec generate: layer split: CUDA%d runs layers %lld-%lld, expert cache %lld slots "
                             "(%.2f GiB), %lld of its %zu profiled pairs; slot 0 verified\n",
                     st.dev, (long long) st.lb, (long long) (st.le - 1), (long long) st.cache.slots(), st.cache.gib(),
                     (long long) filled, st.profile.size());
    }
    if (multi_gpu)
        std::fprintf(stderr, "architec generate: layer split: CUDA0 runs layers 0-%lld\n", (long long) (split_at[0] - 1));

    std::array<core_RemoteExperts, 3> remote_experts;
    const bool multi_remote = o.expert_cache_remote[1] > 0 || o.expert_cache_remote[2] > 0;
    if (o.expert_cache_remote[0] > 0) {
        if (o.expert_cache <= 0 || profile.empty() || o.no_pool) {
            std::fprintf(stderr, "architec generate: remote experts need --expert-profile, "
                                 "a CUDA0 expert cache and the expert pool\n");
            return 2;
        }
        std::vector<std::pair<int32_t, int32_t>> ranked = profile;
        if (!stages.empty()) {   // a layer split: CUDA0's share of the profile, then the later stages' pairs no cache holds
            for (auto& st : stages)
                for (const auto& pr : st->profile)
                    if (st->cache.slot_of(pr.first, pr.second) < 0) ranked.push_back(pr);
        }
        if (multi_remote) {
            // The shipped frequency profile names only 8000 of 24576 experts. Once exhausted,
            // fill remaining VRAM from unranked pairs in expert-then-layer order: this spreads
            // the tail across all layers instead of concentrating it on layer zero.
            std::vector<uint8_t> seen((size_t) g.n_layers * (size_t) g.n_expert, 0);
            for (const auto& pair : ranked)
                if (pair.first >= 0 && pair.first < g.n_layers && pair.second >= 0 && pair.second < g.n_expert)
                    seen[(size_t) pair.first * (size_t) g.n_expert + (size_t) pair.second] = 1;
            for (int64_t e = 0; e < g.n_expert; ++e)
                for (int64_t l = 0; l < g.n_layers; ++l)
                    if (!seen[(size_t) l * (size_t) g.n_expert + (size_t) e])
                        ranked.emplace_back((int32_t) l, (int32_t) e);
            std::fprintf(stderr, "architec generate: remote ranking: %zu profiled pairs, "
                                 "%zu other pairs to fill CUDA1..3\n", profile.size(), ranked.size() - profile.size());
        }
        std::array<std::vector<std::pair<int32_t, int32_t>>, 3> by_device;
        if (multi_remote) {
            // Either stripe experts for parallel GPU work, or give each layer one
            // secondary GPU to reduce switches and transfers over shared USB4.
            std::vector<uint8_t> assigned((size_t) g.n_layers * (size_t) g.n_expert, 0);
            const int devices = 1 + (o.expert_cache_remote[1] > 0) + (o.expert_cache_remote[2] > 0);
            int next = 0;
            for (const auto& pair : ranked) {
                if (pair.first < 0 || pair.first >= g.n_layers || pair.second < 0 || pair.second >= g.n_expert ||
                    xcache.slot_of(pair.first, pair.second) >= 0) continue;
                const size_t index = (size_t) pair.first * (size_t) g.n_expert + (size_t) pair.second;
                if (assigned[index]) continue;
                int target = -1;
                if (o.expert_cache_remote_placement == "layer") {
                    target = pair.first % devices;
                    // Other layers' owners may still have room: keep scanning ranks.
                    if (by_device[(size_t) target].size() >=
                        (size_t) o.expert_cache_remote[(size_t) target]) continue;
                } else {
                    for (int i = 0; i < devices; ++i) {
                        const int r = (next + i) % devices;
                        if (by_device[(size_t) r].size() < (size_t) o.expert_cache_remote[(size_t) r]) {
                            target = r;
                            break;
                        }
                    }
                    if (target < 0) break;
                }
                assigned[index] = 1;
                by_device[(size_t) target].push_back(pair);
                next = (target + 1) % devices;
            }
            std::fprintf(stderr, "architec generate: remote ranks %s across %d CUDA devices\n",
                         o.expert_cache_remote_placement == "layer" ? "grouped by layer" : "striped", devices);
        } else {
            by_device[0] = std::move(ranked);
        }
        std::vector<uint8_t> claimed((size_t) g.n_layers * (size_t) g.n_expert, 0);
        for (auto& st : stages)   // a layer split: what a stage's cache holds is no helper's
            for (const auto& pr : st->profile)
                if (st->cache.slot_of(pr.first, pr.second) >= 0)
                    claimed[(size_t) pr.first * (size_t) g.n_expert + (size_t) pr.second] = 1;
        for (int r = 0; r < 3; ++r) if (o.expert_cache_remote[(size_t) r] > 0) {
            if (!remote_experts[(size_t) r].open(remote_dev[r], o.expert_cache_remote[(size_t) r],
                     g.n_layers, g.n_expert, by_device[(size_t) r], xcache, *srcp, claimed, err)) {
                std::fprintf(stderr, "architec generate: %s\n", err.c_str());
                return 1;
            }
            std::fprintf(stderr, "architec generate: CUDA%d: %lld additional experts, %.2f GiB; "
                                 "results return through pinned host rows\n", remote_dev[r],
                         (long long) remote_experts[(size_t) r].resident(), remote_experts[(size_t) r].gib());
        }
    }

    Drive drive;
    for (int r = 0; r < 3; ++r) if (o.expert_cache_remote[(size_t) r] > 0)
        drive.d.remote[drive.d.remote_count++] = &remote_experts[(size_t) r];
    drive.d.hit_cpu_order = o.expert_cache_cpu_order;
    drive.d.split_rows = !o.no_split_rows;
    drive.d.pool = &pool;
    drive.d.src = srcp;
    drive.d.n_expert = g.n_expert;
    drive.d.jobs.resize((size_t) K);
    // CS-T: routing-aware prefetch of the file tier: the next layer's router on this layer's MoE input predicts its
    // experts, and with io prefetch (upstream 149) the I/O threads read them ahead (else their pages are only advised).
    // It never changes what is computed; ARCHI_LOOKAHEAD=0 is the A/B arm, ARCHI_LOOKAHEAD_K the experts per token
    // (default 10).  Measured on the RX 9060 XT in a 32 GiB cgroup (IQ3_XXS, upstream v0.2.2, 1K): decode 22.4 tok/s
    // with it, 18.8 without; as a page hint alone (2026-10-04, UD-Q4_K_XL in 62 GiB) it was no faster.
    core_RouterLookahead lookahead;
    if (srcp == &src && src.warms() && [] { const char* v = archi::env::get("ARCHI_LOOKAHEAD"); return v == nullptr || std::strtol(v, nullptr, 10) != 0; }()) {
        std::vector<std::vector<uint16_t>> routers((size_t) g.n_layers);
        bool ok = true;
        for (int64_t l = 0; l < g.n_layers && ok; ++l) {
            const core_WeightRef* w = wt.find("blk." + std::to_string(l) + ".ffn_gate_inp.weight");
            ok = w != nullptr && w->kind == core_WeightKind::Bf16InF32 &&
                 w->bytes == (uint64_t) (g.n_expert * g.n_embd) * 2;
            if (!ok) break;
            routers[(size_t) l].resize((size_t) (g.n_expert * g.n_embd));
            ok = O::gpu_copy(routers[(size_t) l].data(), w->data, (size_t) w->bytes) == true;
        }
        const char* kv = archi::env::get("ARCHI_LOOKAHEAD_K");
        if (ok && lookahead.start(std::move(routers), g.n_embd, g.n_expert, kv ? (int) std::strtol(kv, nullptr, 10) : 10, &src, err)) {
            drive.d.lookahead = &lookahead;
            // two layers ahead with io prefetch (upstream 149's default); ARCHI_IO_PREFETCH_DEPTH 1..4
            if (const char* dv = archi::env::get("ARCHI_IO_PREFETCH_DEPTH"); dv != nullptr && std::strtol(dv, nullptr, 10) > 0)
                lookahead.set_depth((int) std::strtol(dv, nullptr, 10));
            else if (src.io_prefetch())
                lookahead.set_depth(2);
            std::fprintf(stderr, "architec generate: routing-aware prefetch of the file tier on (the next layer's router)\n");
        } else {
            std::fprintf(stderr, "architec generate: routing-aware prefetch off (%s)\n",
                         ok ? err.c_str() : "the routers are not BF16 in the arena");
            err.clear();
        }
    }
    // ---- R4.2c: THE HIT PATH.  Every one of these is required for `hits_ready()`, which is all-or-nothing on
    // purpose: a half-configured hit path would compute some experts twice and others not at all, and a token
    // built on that is wrong rather than refused.
    void* hit_scratch = nullptr;
    int32_t* d_hit_slot = nullptr;
    int32_t* d_hit_dst = nullptr;
    uint8_t* d_hit_q8 = nullptr;
    float* d_hit_q8_scale = nullptr;   ///< R4.2h: the fp32 activation scales the CPU path also uses
    float* d_hit_out = nullptr;
    if (o.expert_cache > 0 && !o.no_pool) {
        const uint64_t sb = O::kernels_moe_hit_grouped_scratch_bytes(K, g.n_embd, O::kernels_cpu_FF);
        if (!O::gpu_alloc_device(&hit_scratch, (size_t) sb) ||
            !O::gpu_alloc_device((void**) &d_hit_slot, (size_t) K * sizeof(int32_t)) ||
            !O::gpu_alloc_device((void**) &d_hit_dst, (size_t) K * sizeof(int32_t)) ||
            !O::gpu_alloc_device((void**) &d_hit_q8, (size_t) (g.n_embd / 32) * 34) ||
            // R4.2h: the fp32 activation scales.  Without this the GPU's hits use the block's fp16 `d`
            // while the CPU's misses use `ActQ::scale`, which is fp32 - a 4.761e-04 relative disagreement on
            // every chunk, and the reason enabling the cache changed the tokens.
            !O::gpu_alloc_device((void**) &d_hit_q8_scale, (size_t) (g.n_embd / 32) * sizeof(float)) ||
            !O::gpu_alloc_device((void**) &d_hit_out, (size_t) K * g.n_embd * 4)) {
            std::fprintf(stderr, "architec generate: the R4 hit path could not allocate its device buffers\n");
            return 1;
        }
        drive.d.cache = &xcache;
        drive.d.cache_stream = main_cs;
        drive.d.cache_base = (const uint8_t*) xcache.device_slot(0);
        drive.d.cache_blob = (int64_t) O::kernels_cpu_expert_layout().max_blob;
        drive.d.cache_slot_off = xcache.slot_offsets();
        drive.d.hit_scratch = hit_scratch;
        drive.d.parts_out = d_parts;
        drive.d.hit_out = d_hit_out;
        drive.d.parts_elems = K * g.n_embd;
        drive.d.mixed = ss.block.mixed;
        drive.d.x_q8_0_hit = d_hit_q8;
        drive.d.x_q8_0_hit_scale = d_hit_q8_scale;
        drive.d.d_slot = d_hit_slot;
        drive.d.d_dst = d_hit_dst;
        drive.d.h_slot.resize((size_t) K);
        gpu_Event* hit_done = nullptr;
        if (!O::gpu_event_create(&hit_done)) {
            std::fprintf(stderr, "architec generate: the hit path could not create its probe event\n");
            return 1;
        }
        drive.d.hit_done = (void*) hit_done;
        drive.d.hit_poke = !o.no_hit_poke;
        drive.d.h_dst.resize((size_t) K);
        O::mem_mark("the R4 hit path");
        startup_chrono.mark("hit_path");
        std::fprintf(stderr, "architec generate: R4 hit path ON - resident experts are computed on the GPU\n");
    }
    // ---- P0.S8: the routing trace.  Only meaningful with the pool running, because the ids arrive through
    // the doorbell that the pool consumes - so `--no-pool` is refused rather than silently producing an empty
    // file that would read as "the router selected nothing".
    // ---- PER-STAGE TIMING.  `--no-capture` only: an event recorded inside a stream capture is silently
    // dropped, so a captured graph cannot carry these events and the numbers would be zeros that read as
    // "every stage is free".  Refusing is the fix.
    if (o.stage_timing) {
        if (!o.no_capture) {
            std::fprintf(stderr, "architec generate: --stage-timing records CUDA events inside the layer path, "
                                 "and an event record inside a stream capture is silently dropped. Pass "
                                 "--no-capture as well.\n");
            return 2;
        }
        if (!O::core_stage_timing_enable()) {
            std::fprintf(stderr, "architec generate: stage_timing_enable failed\n");
            return 1;
        }
        O::core_stage_timing_name(0, "gr_read (attn)");
        O::core_stage_timing_name(1, "attention block");
        O::core_stage_timing_name(2, "gr_write (attn)");
        O::core_stage_timing_name(3, "gr_read (ffn)");
        O::core_stage_timing_name(4, "moe_route");
        O::core_stage_timing_name(5, "moe_finish");
        O::core_stage_timing_name(6, "gr_write (ffn)");
        // The GDN block's internals.  It is 36 of the 48 layers, 0.96 ms each, and its entire weight traffic
        // is ~26 MB - so ~0.11 ms at the measured read rate.  ~13 tiny latency-bound launches live in it and
        // a single "attention block" number cannot say which one costs anything.
        O::core_stage_timing_name(8, "  gdn: quantize x");
        O::core_stage_timing_name(9, "  gdn: qkv gemv");
        O::core_stage_timing_name(10, "  gdn: conv+silu");
        O::core_stage_timing_name(11, "  gdn: l2 norms");
        O::core_stage_timing_name(12, "  gdn: alpha/beta/gate");
        O::core_stage_timing_name(13, "  gdn: gdn_step");
        O::core_stage_timing_name(14, "  gdn: z + out_norm");
        O::core_stage_timing_name(15, "  gdn: out gemv");
    }
    std::FILE* routing = nullptr;
    if (!o.dump_routing.empty()) {
        if (o.no_pool) {
            std::fprintf(stderr, "architec generate: --dump-routing needs the expert pool; the routed ids reach "
                                 "the host through the doorbell the pool reads. Drop --no-pool.\n");
            return 2;
        }
        routing = std::fopen(o.dump_routing.c_str(), "wb");
        if (routing == nullptr) {
            std::fprintf(stderr, "architec generate: cannot write %s\n", o.dump_routing.c_str());
            return 1;
        }
        drive.routing = routing;
    }
    core_PoolFn pool_fn = o.no_pool ? nullptr : O::drive_pool;
    // The hit hook rides the same switch as the pool: with no pool there is no `parts` staging to
    // write into, and a hit path with nowhere to write is a wrong token rather than an error.
    core_HitFn hit_fn =
        (o.no_pool || o.expert_cache <= 0) ? nullptr : O::core_expert_hit_run;
    void* pool_user = o.no_pool ? nullptr : (void*) &drive;
    std::fprintf(stderr, "architec generate: %d expert-pool workers%s%s\n", pool.workers(),
                 pool.host_works() ? " + the host thread" : "",
                 o.no_pool ? " (UNUSED: --no-pool)" : "");
    if (const std::string where = pool.placement_line(); !where.empty())
        std::fprintf(stderr, "architec generate: %s\n", where.c_str());
    {   // --aux-cpus: the plan, now the workers' CPUs are known (the host takes the first physical core, as
        // SessionLoopScratch pins it); the threads that exist already (the GPU runtime's) move now when it is on, the
        // ones created later pin themselves (strata/platform/aux_cpus.hpp)
        std::vector<int> wc = pool.worker_cpus();
        if (pool1) wc.insert(wc.end(), pool1->worker_cpus().begin(), pool1->worker_cpus().end());
        const std::vector<int> hc = O::kernels_cpu_physical_cores(false);
        std::fprintf(stderr, "%s\n", O::aux_cpus_set_topology(hc.empty() ? -1 : hc[0], wc).c_str());
    }

    // **THE MISALIGNMENT WARNING THAT STOOD HERE IS GONE, BECAUSE THE MISALIGNMENT IS FIXED.**
    //
    // It said the tokens were not the model's, and it was true: `session_loop` handed layer `l`'s expert
    // outputs to layer `l+1`, which multiplied them by layer `l+1`'s router weights (LEDGER L100).  The loop
    // now runs a captured PAIR per layer - `pre[l]` ending with the router and the doorbell, then the CPU
    // pool, then `post[l]` which combines those experts with THAT layer's weights - so layer `l`'s experts meet
    // layer `l`'s routing.  The generated ids changed the moment it landed, which is what a correctness fix
    // looks like from the outside.
    //
    // The cost is real and is recorded rather than hidden: the window for the CPU pool is now whatever GPU
    // work follows the ring inside `pre[l]`, which is the shared expert and nothing else - 0.038 ms against
    // 0.514 ms of CPU work per layer.  A per-layer CPU expert pool cannot be hidden behind a strictly serial
    // residual chain; the CPU term is answered by Phase 3's VRAM expert cache, not by this pipeline.

    // ---- the graphs
    core_SessionGraphs gr;
    if (!o.no_capture && !native_pack) {   // plan v0.3 P6: a native pack runs verify windows only
        if (!O::core_session_capture(wt, g, ss, d_parts, gr, err, /*split=*/o.gpu_stages)) {
            std::fprintf(stderr, "architec generate: session_capture: %s\n", err.c_str());
            return 1;
        }
    }

    // **`--no-capture` AND THE EXPERTS ARE MUTUALLY EXCLUSIVE, AND SILENTLY SO.**
    //
    // The CPU expert pool is wired into `session_loop` - the host loop around the captured graphs - and
    // `session_token` has no pool hook at all.  So `--no-capture` did not merely change HOW the layers were
    // launched: it ran the whole model with `parts` left at whatever the buffer held, which is ZERO, and the
    // only symptom was `expert blobs 0` in a stats line nobody had to read.  A run that silently omits the
    // routed experts is not a slow measurement of this model, it is a measurement of a different model.
    //
    // Refusing is the fix.  `--no-pool` is the explicit way to say "I want the GPU-only floor".
    if (o.no_capture && !o.no_pool) {
        std::fprintf(stderr,
                     "architec generate: --no-capture runs `session_token`, which has NO CPU expert pool hook, so "
                     "the routed experts would silently contribute nothing. Pass --no-pool as well if the "
                     "GPU-only floor is what you want.\n");
        return 2;
    }
    // The ladder is written by `session_loop`, and `session_token` does not touch the staging buffer at all - so
    // accepting the flag there would produce a file of uninitialised memory, which reads as a wrong answer rather
    // than as a mistake.  `--no-capture` without `--no-pool` is already refused above, so this catches the pair.
    if (o.no_capture && !o.dump_layers.empty()) {
        std::fprintf(stderr,
                     "architec generate: --dump-layers is written by `session_loop`; `--no-capture` runs "
                     "`session_token` instead, which never fills the staging buffer. Drop one of the two.\n");
        return 2;
    }
    if (o.no_capture && !o.dump_halves.empty()) {
        std::fprintf(stderr,
                     "architec generate: --dump-halves is CAPTURED into the layer graphs, so it needs the "
                     "captured path; `--no-capture` never records it. Drop one of the two.\n");
        return 2;
    }

    O::mem_mark("the expert cache and the graphs");
    startup_chrono.mark("graphs");
    if (o.spec > 0) {   // the verify windows' kernel forms, measured now rather than after the first prompt
        void* ts = O::gpu_stream_create();
        try {
            if (ts != nullptr) core_Verifier::tune_device(g, ts);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "architec generate: verify window tuning: %s\n", e.what());
            O::gpu_stream_destroy(ts);
            return 1;
        }
        if (ts != nullptr) O::gpu_stream_destroy(ts);
    }
    startup_chrono.mark("tune_dev");
    return tail_(std::tie(startup_chrono, o, pcie_given, split_at, split_devs, split_same, multi_gpu, kv_rot, rope_cfg, err, startup_prefetcher, native_pack, native_embed, skip, arena, arena_src, wt, native_dense, d_mrope, mrope_host, g, K, cvec_summary, cvec_digest, sbuf, ss, main_stream, main_cs, ckpt_staging, ckpt_stream, half_stride, half_dump_file, half_dump, half_stage, db, ple_table, d_parts, stages, last_st, batch_mtp, mtp, slot_mtp, draft_geometry, n_vocab, native_head, logits, d_logits, bslot_ss, src, srcp, fill_tmp, pool, pool1, xcache, profile, profile_loaded, profile_all, gdn_snapshot_bytes, stage_of, auto_cache, reserve_adapted, remote_experts, drive, routing, pool_fn, hit_fn, pool_user, gr));
}

}  // namespace archi_own::xcache_init_driver_b70
