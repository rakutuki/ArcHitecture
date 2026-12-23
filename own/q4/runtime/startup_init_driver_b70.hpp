// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/runtime/startup_init_driver_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/startup_init_driver_b70.hpp - ArcHitecture Phase 7-9 (Track B2): the first half of the start-up (options, devices, weights, dense, session, PLE, MTP, head) up to the expert cache.
// Header-only C++20, zero strata/ or sycl/.  The concrete types and functions come in through `O` (the Ops).
#pragma once

#include <algorithm>
#include "../../runtime/env_b70.hpp"
#include "../weights/loop_sidecar_q4.hpp"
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
#include "runtime_control_b70.hpp"
#include "serve_protocol_b70.hpp"
#include "../../runtime/serve_loop_b70.hpp"
#include "cli_options_b70.hpp"
#include "cvec_tap_q4.hpp"
#include "mtp_adaptive_q4.hpp"
#include "q4_vram_budget.hpp"
#include "q4_uma_policy_q4.hpp"
#include "q4_selective_spirv_q4.hpp"
#include "../../memory/native_dense_plan_b70.hpp"
#include "../../runtime/verify_ext_b70.hpp"
#include "../weights/mtp_gguf_q4.hpp"
#include "../../runtime/adapt_tier_b70.hpp"
#include "../../runtime/batch_scheduler_b70.hpp"
#include "../../runtime/eviction_guard_b70.hpp"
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
#include "xcache_init_driver_b70.hpp"
#include "../kernels/ngram_ple_q4.hpp"
#include "../weights/gguf_split_q4.hpp"

// Wave 3b (Q4): the engine identifies itself in `architec --version` (the first token of the line stays `architec`).
#ifndef ARCHI_Q4_VERSION
#define ARCHI_Q4_VERSION "architec-q4-1.12.0"
#endif

namespace archi_own::startup_init_driver_b70 {

template <class O, class B, class Tail>
inline int run_startup_init(B& init_b, Tail&& tail_) {
    using GgufFile = typename O::GgufFile;
    using GgufModel = typename O::GgufModel;
    using MetaValue = typename O::MetaValue;
    using ModelSpec = typename O::ModelSpec;
    using TensorInfo = typename O::TensorInfo;
    using aux_cpus_Config = typename O::aux_cpus_Config;
    using core_ArenaExpertSource = typename O::core_ArenaExpertSource;
    using core_DeviceInfo = typename O::core_DeviceInfo;
    using core_Doorbell = typename O::core_Doorbell;
    using core_ExpertCache = typename O::core_ExpertCache;
    using core_ModelGeometry = typename O::core_ModelGeometry;
    using core_MtpDrafter = typename O::core_MtpDrafter;
    using core_NativeDense = typename O::core_NativeDense;
    using core_NativeEmbed = typename O::core_NativeEmbed;
    using core_NativeHead = typename O::core_NativeHead;
    using core_OnDevice = typename O::core_OnDevice;
    using core_QsaState = typename O::core_QsaState;
    using core_RemoteExperts = typename O::core_RemoteExperts;
    using core_Runtime = typename O::core_Runtime;
    using core_SessionState = typename O::core_SessionState;
    using core_Verifier = typename O::core_Verifier;
    using core_WeightKind = typename O::core_WeightKind;
    using core_WeightRef = typename O::core_WeightRef;
    using core_WeightTable = typename O::core_WeightTable;
    using gpu_Event = typename O::gpu_Event;
    using gpu_Stream = typename O::gpu_Stream;
    using kernels_PleIo = typename O::kernels_PleIo;
    using kernels_PleIoOptions = typename O::kernels_PleIoOptions;
    using kernels_PleTable = typename O::kernels_PleTable;
    using kernels_RopeScaling = typename O::kernels_RopeScaling;
    using kernels_RopeScalingType = typename O::kernels_RopeScalingType;
    using prefill_Gemm = typename O::prefill_Gemm;
    using prefill_Prefill = typename O::prefill_Prefill;
    using program_batch_groups_Input = typename O::program_batch_groups_Input;
    using program_batch_groups_Serial = typename O::program_batch_groups_Serial;
    using Clock = typename O::Clock;
    using DumpFile = typename O::DumpFile;
    using GpuStage = typename O::GpuStage;
    using Options = typename O::Options;
    using SplitDrive = typename O::SplitDrive;
    namespace wd = archi_own::watchdog_b70;
    namespace cbd = archi_own::cli_bench_diag_b70;
    [[maybe_unused]] int argc = init_b.argc;
    [[maybe_unused]] char** argv = init_b.argv;
    // **UNBUFFERED, BECAUSE THE INTERESTING OUTPUT IS THE OUTPUT BEFORE A CRASH.**  `stdout` redirected to a
    // pipe or a file is block-buffered, so a program that dies loses every line it had already printed - which
    // turns "it crashed at step 7" into "it crashed somewhere", and the difference is a debugging session.
    archi_own::b70_startup::StartupChrono startup_chrono;   // M7-4 (A1): per-phase start-up timing (stderr only)
    archi_own::b70_startup::StartupSubChrono gpu_sub;       // M7-9 (A1): gpu_init's sub-phases (one detail line)
    archi_own::eviction_guard_b70::disable_console_quick_edit();   // Phase E1-B: a click must not freeze stdout
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::set_terminate(O::report_and_end);   // issue #10: an exception that leaves the engine is reported, not lost
    O::install_fatal_signals();               // issue #12: and a crash says what it was and where
    O::route_stop_signals();
    O::core_progress_at("starting: reading the options and opening the GPUs");
    // `strata --version` / `-V` (also `strata generate --version`): the version and nothing else, before any GPU is
    // touched (upstream b7dd070d).  The scan itself is own/runtime/cli_options_b70.hpp (ArcHitecture M7-2, B4); the
    // actions stay here, in the original order: version, CUDA_MODULE_LOADING, --gpu, the benches.
    const archi_own::cli::EarlyScanResult early = archi_own::cli::scan_early_args(argc, argv);
    if (early.action == archi_own::cli::EarlyAction::version) {
        std::printf("architec %s\n", ARCHI_Q4_VERSION);
        return 0;
    }
    // Load every CUDA kernel when the context is created, before the expert cache takes the free VRAM.  With the
    // default lazy loading, a kernel first used mid-prompt (MMQ for IQ3_XXS at 64K+ on a 12 GB card) found no VRAM
    // left for its code and the engine ended ("out of memory: cudaFuncSetAttribute").  Costs ~30 MB of VRAM.
    if (archi::env::get("CUDA_MODULE_LOADING") == nullptr) {
#if defined(_WIN32)
        _putenv_s("CUDA_MODULE_LOADING", "EAGER");
#else
        setenv("CUDA_MODULE_LOADING", "EAGER", 0);
#endif
    }
    // --gpu ADDR: the GPU by PCI address from the command line instead of the caller's environment (upstream #852).
    // The runtime reads ARCHI_GPU_PCI when it starts, so this has to happen before anything else; the option loop
    // below consumes the value again.
    if (early.has_gpu_pci) {
#if defined(_WIN32)
        _putenv_s("ARCHI_GPU_PCI", early.gpu_pci.c_str());
#else
        setenv("ARCHI_GPU_PCI", early.gpu_pci.c_str(), 1);
#endif
    }
    // setup's --bench: the machine and the kernels alone, no model loaded
    if (early.action == archi_own::cli::EarlyAction::hw_bench) return O::hw_bench(early.bench_pack, early.bench_native);
    if (early.action == archi_own::cli::EarlyAction::kernel_bench) return O::kernel_bench(early.bench_pack);
    // a model with one residual stream (Ornith-1.5): plain_generate.cpp runs it
#if ARCHI_BUILD_PLAIN_MODELS
    if (const int r = O::program_plain_main(argc, argv); r >= 0) return r;
#endif
    Options o;
    bool have_tokens = false;
    bool have_logits_stride = false;
    {   // the option loop: own/runtime/cli_options_b70.hpp (ArcHitecture M7-2, B4)
        archi_own::cli::ParseHooks hooks;
        hooks.validate_aux_cpus = [](const std::string& spec, std::string& err) {
            aux_cpus_Config acfg;
            return O::aux_cpus_parse_spec(spec, acfg, err);
        };
        hooks.set_prefill_cpu_share = [](double share) { O::prefill_set_cpu_share(share); };
        const archi_own::cli::ParseResult res =
            archi_own::cli::parse_cli_args(argc, argv, o, have_tokens, have_logits_stride, hooks);
        if (res.status == archi_own::cli::ParseResult::Status::help) { O::usage(); return 0; }
        if (res.status == archi_own::cli::ParseResult::Status::error) {
            std::fprintf(stderr, "%s\n", res.error_message.c_str());
            if (res.print_usage_on_error) O::usage();
            return res.exit_code;
        }
    }
    // Layer split (multi-GPU): the later stages run layers [K_i, K_i+1) on their own GPUs (--split-device, default
    // the next discrete ones); "auto" chooses the K before anything is loaded (below).
    {   // the RAM guard (parking, session save/restore): --memory-limit-mib, else ARCHI_MEMORY_LIMIT_MIB, else none
        int64_t mib = o.memory_limit_mib;
        if (mib < 0) {
            std::string limit_err;   // ArcHitecture M7-1: own/runtime/conversation_memory_win.hpp
            if (!archi_own::conv_mem::parse_limit_mib(archi::env::get("ARCHI_MEMORY_LIMIT_MIB"), mib, limit_err)) {
                std::fprintf(stderr, "%s\n", limit_err.c_str());
                return 2;
            }
        }
        O::core_set_memory_limit_bytes((uint64_t) mib << 20);
        if (o.serve || mib > 0) {
            constexpr double GiB = 1073741824.0;
            const auto mem = O::core_sample_host_memory();
            if (!mem) {
                std::fprintf(stderr, "architec generate: memory guard: the available RAM cannot be read; parking and session "
                                     "save/restore are refused\n");
            } else {
                std::fprintf(stderr, "architec generate: memory guard: limit %.1f GiB (source: %s), current %.1f GiB, "
                                     "reclaimable cache credited %.1f GiB; available %.1f GiB (MemAvailable %.1f GiB%s), "
                                     "floor %lld MiB\n",
                             (double) mem->limit / GiB, O::core_memory_source_name(mem->source),
                             (double) mem->current / GiB, (double) mem->credit / GiB, (double) mem->available / GiB,
                             (double) mem->mem_available / GiB,
                             mib > 0 ? (", --memory-limit-mib " + std::to_string((long long) mib)).c_str() : "",
                             (long long) o.conversation_cache_min_free_mib);
            }
        }
    }
    if (o.serve && o.conversation_cache_mib > 0 && (o.prompt_cache == 0 || o.conversation_cache_slots == 0))
        std::fprintf(stderr, "architec serve: warning: conversation caching is disabled by %s\n",
                     o.prompt_cache == 0 ? "--prompt-cache 0" : "--conversation-cache-slots 0");
    if (o.conversation_save_compress && !O::core_conversation_disk_can_compress()) {
        std::fprintf(stderr, "architec: --conversation-save-compress: this build has no ACZ1 compression codec\n");
        return 2;
    }
    // the folder keeps what the RAM cache parks: without parking there is nothing to write
    if (!o.conversation_save.empty() &&
        (o.conversation_cache_mib == 0 || o.conversation_cache_slots == 0 || o.prompt_cache == 0)) {
        if (o.serve)
            std::fprintf(stderr, "architec serve: warning: --conversation-save needs conversation parking "
                                 "(--conversation-cache-mib); not saving conversations\n");
        o.conversation_save.clear();
    }
    bool pcie_given = o.pcie_frac >= 0.0;
    std::vector<int64_t> split_at;
    std::vector<int> split_devs;
    bool split_auto = false, split_same = false;
    if (!o.layer_split.empty()) {
        const int n_dev = core_Runtime::count();
        auto ints = [](const std::string& str, auto& out) -> bool {
            using V = typename std::decay_t<decltype(out)>::value_type;
            size_t a = 0;
            while (a < str.size()) {
                size_t b = str.find(',', a);
                if (b == std::string::npos) b = str.size();
                const std::string t = str.substr(a, b - a);
                if (t.empty() || t.find_first_not_of("0123456789") != std::string::npos) return false;
                out.push_back((V) std::strtoll(t.c_str(), nullptr, 10));
                a = b + 1;
            }
            return !out.empty();
        };
        split_auto = o.layer_split == "auto";
        bool ok = o.serve && (split_auto || ints(o.layer_split, split_at));
        // --split-device: engine numbers, or PCI addresses (setup writes those: its numbers are not the engine's)
        auto devices = [n_dev](const std::string& str, std::vector<int>& out) -> bool {
            size_t a = 0;
            while (a < str.size()) {
                size_t b = str.find(',', a);
                if (b == std::string::npos) b = str.size();
                std::string t = str.substr(a, b - a);
                if (t.empty()) return false;
                if (t.find_first_not_of("0123456789") == std::string::npos) {
                    out.push_back((int) std::strtol(t.c_str(), nullptr, 10));
                } else {
                    for (auto& c : t) c = (char) std::tolower((unsigned char) c);
                    int found = -1;
                    for (int d = 0; d < n_dev && found < 0; ++d)
                        if (O::core_device_info(d).pci == t) found = d;
                    if (found < 0) {
                        std::fprintf(stderr, "architec generate: --split-device: no usable GPU at PCI address %s\n",
                                     t.c_str());
                        return false;
                    }
                    out.push_back(found);
                }
                a = b + 1;
            }
            return !out.empty();
        };
        if (ok && !o.split_device.empty()) ok = devices(o.split_device, split_devs);
        else if (ok)   // without --split-device: the other discrete GPUs (the processor's own graphics only by name)
            for (int d = 1; d < n_dev && (split_auto || split_devs.size() < split_at.size()); ++d)
                if (!O::core_device_info(d).integrated) split_devs.push_back(d);
        if (ok && !split_auto && split_devs.empty() && split_at.size() == 1) split_devs.push_back(0);   // one GPU
        split_same = ok && split_devs.size() == 1 && split_devs[0] == 0 && !split_auto;
        if (ok && split_auto && split_devs.empty()) {
            std::fprintf(stderr, "architec generate: --layer-split auto: one GPU visible, so no split\n");
            o.layer_split.clear();
            split_auto = false;
        } else if (ok) {
            ok = (split_auto || split_at.size() == split_devs.size()) && split_devs.size() < (size_t) SplitDrive::kMax;
            for (size_t i = 0; ok && i < split_at.size(); ++i) ok = split_at[i] >= 2 && (i == 0 || split_at[i] > split_at[i - 1]);
            for (size_t i = 0; ok && !split_same && i < split_devs.size(); ++i) {
                ok = split_devs[i] > 0 && split_devs[i] < n_dev;
                for (size_t j = 0; ok && j < i; ++j) ok = split_devs[i] != split_devs[j];
            }
        }
        if (!ok) {
            std::fprintf(stderr, "architec generate: --layer-split K[,K2..]|auto needs --serve, rising K from 2, and one "
                                 "distinct GPU per K in --split-device (1..%d; or 0 with one K: the same GPU). K is the "
                                 "FIRST LAYER of each later GPU, not a count of layers per card: \"24,36,42\" for 4 "
                                 "GPUs, not \"24,12,6,6\" (got \"%s\")\n", n_dev - 1, o.layer_split.c_str());
            return 2;
        }
    }
    O::core_set_coupled_draft(o.coupled_draft);
    if (o.mmap_experts && !o.shared_expert_arena.empty()) {
        std::fprintf(stderr, "architec generate: --shared-expert-arena cannot use --mmap-experts\n"); return 2;
    }
    if (o.resident_cpu_experts && (!o.mmap_experts || o.expert_profile.empty() || !split_devs.empty())) {
        std::fprintf(stderr, "architec generate: --resident-cpu-experts needs --mmap-experts and a static --expert-profile\n");
        return 2;
    }
    // a layer split across GPUs; --layer-split auto may give its GPU the helper cache's role instead (below)
    bool multi_gpu = !split_devs.empty() && !split_same;
    // the helper-GPU expert caches (--expert-cache-remote, upstream's docs/SECOND_GPU.md): CUDA1..3 on one GPU; with a layer
    // split, the visible GPUs no stage runs on, in order
    int remote_dev[3] = {1, 2, 3};
    if (multi_gpu) {
        if (o.expert_profile.empty()) {
            std::fprintf(stderr, "architec generate: a layer split across GPUs needs --expert-profile\n");
            return 2;
        }
        const int n_vis = core_Runtime::count();
        int next_free = 1;
        for (int r = 0; r < 3; ++r) {
            if (o.expert_cache_remote[(size_t) r] <= 0) continue;
            while (next_free < n_vis &&
                   std::find(split_devs.begin(), split_devs.end(), next_free) != split_devs.end()) ++next_free;
            if (next_free >= n_vis) {
                std::fprintf(stderr, "architec generate: --expert-cache-remote with a layer split needs a GPU that runs no "
                                     "stage (%d visible, %zu used by the split)\n", n_vis, split_devs.size() + 1);
                return 2;
            }
            remote_dev[r] = next_free++;
        }
        std::string devs;
        for (const int d : split_devs) devs += (devs.empty() ? "" : ",") + std::to_string(d);
        std::fprintf(stderr, "architec generate: layer split across %zu GPUs: CUDA0, then CUDA%s (split %s)\n",
                     split_devs.size() + 1, devs.c_str(), o.layer_split.c_str());
    }
    // --pipeline-windows (opt-in): one conversation's windows with the stages of a layer split overlapped.  Decided
    // here, before any stage sizes its expert cache (the second verifier per stage and the snapshots are allocated
    // after the caches, so their room is kept out of them).  What it does not support turns it off, said once.
    if (o.pipeline_windows > 0) {
        const bool helpers = o.expert_cache_remote[0] > 0 || o.expert_cache_remote[1] > 0 || o.expert_cache_remote[2] > 0;
        const char* off = !o.serve ? "it needs --serve"
                        : split_same ? "it needs each stage of the layer split on its own GPU"
                        : !multi_gpu ? "it needs a layer split on two or more GPUs"
                        : split_devs.size() > 1 && o.pipeline_windows == 1
                            ? "--pipeline-windows 1 needs exactly two stages"
                        : o.mtp.empty() || o.spec < 2 ? "it needs the MTP drafter (--mtp, --spec)"
                        : o.batch != 0 ? "not with --batch slots"
                        : helpers ? "not with the helper caches (--expert-cache-device1..3)"
                        : nullptr;
        if (off != nullptr) {
            std::fprintf(stderr, "architec generate: --pipeline-windows %d is off: %s\n", o.pipeline_windows, off);
            o.pipeline_windows = 0;
        }
    }
    // --pipeline-windows: a second verifier on every stage (its arena alone is 70-75 MiB and its graphs come on top) and,
    // with the decode pipelined, two copies of the first stage's GDN state (~3 MiB per GDN layer, twice, ~15 layers:
    // the split search's estimate; the first card's cache counts the real size).  Allocated after the caches, so kept
    // out of them.
    const int64_t kPipeWindowMib = o.pipeline_windows > 0 ? 160 : 0;
    const int64_t kPipeSnapMib = o.pipeline_windows >= 2 ? 96 : 0;
    // what a later stage keeps out of its expert cache besides the reserve: its verify windows ("window up to 6 tokens,
    // 74.1 MiB of device buffers", rounded up as upstream 915f74fe does), and on the stage that carries the drafter
    // what binds after its cache is sized (stage_room).  A flat 1 GiB was withheld from every later stage before: B70 +
    // RTX 4070 at 10 GiB, Q2_0, the 4070 kept 1,393 MiB free after everything had loaded and its windows were captured
    const int64_t kWindowMib = 96;
    if (o.prefill_auto && (o.no_prefill_borrow || o.expert_profile.empty())) {
        o.prefill_auto = false;       // nothing to lend from: the buffers are reserved for the session, so keep them small
        o.prefill_chunk = 2048;
    }
    const bool cvec_tap_mode = !o.cvec_tap_in.empty() || !o.cvec_tap_out.empty();
    if (cvec_tap_mode) {
        std::string tap_err;
        bool disabled_loop = false;
        if (!archi_own::cvec_tap_q4::apply_tap_mode_options(o, have_tokens, tap_err, &disabled_loop)) {
            std::fprintf(stderr, "%s\n", tap_err.c_str());
            return 2;
        }
        if (disabled_loop)
            std::fprintf(stderr, "architec generate: cvec-tap: --loop-adapter disabled (single-pass forced during residual tap)\n");
    }
    if (!have_tokens && o.serve) {   // plan v0.3 P8: requests bring their own tokens
        o.tokens = {248045};
        o.max_new = 1;
        have_tokens = true;
        o.stop_eos = true;
    }
    if (!have_tokens) {
        std::fprintf(stderr, "architec generate: --tokens is required (this build has no tokenizer; see the "
                             "header of src/program/generate.cpp)\n");
        O::usage();
        return 2;
    }

    if ((o.ple_io != "direct" && o.ple_io != "mmap" && o.ple_io != "ram") || o.ple_row_cache < 0 || o.ple_inflight < 1 ||
        o.ple_inflight > 1024 || !(o.ple_delay_us >= 0)) {
        std::fprintf(stderr, "architec generate: invalid --ple-io/--ple-row-cache/--ple-inflight/--ple-delay-us\n");
        return 2;
    }
    if (o.kv == "q4") o.kv = "q4_0";
    if (o.kv != "fp16" && o.kv != "int8" && o.kv != "q4_0" && o.kv != "k8v4") {
        std::fprintf(stderr, "architec generate: --kv must be fp16, int8, q4_0 or k8v4\n");
        return 2;
    }
    O::core_qsa_set_kv_int8(o.kv == "int8");
    O::core_qsa_set_kv_q4(o.kv == "q4_0");   // PR #21: 4-bit codes after a Hadamard rotation (kv_q4.hpp)
    // ARCHI_KV_ROT=1: INT8 K/V through the Hadamard rotation --kv q4_0 already uses (upstream 270650e).  Opt-in:
    // upstream measured the first token's KL to FP16 K/V better on an NVFP4 pack (0.0066 -> 0.0051), worse on
    // IQ2_XS (0.0022 -> 0.0054)
    const char* kv_rot = archi::env::get("ARCHI_KV_ROT");
    O::core_qsa_set_kv_int8_rotate(kv_rot != nullptr && kv_rot[0] == '1');
    O::core_qsa_set_kv_hybrid(o.kv == "k8v4");   // K8V4: INT8 K + rotated Q4_0 V (upstream 2aa8f72)
    if (o.kv_resident < 0) {
        std::fprintf(stderr, "architec generate: --kv-resident must be >= 0\n");
        return 2;
    }
    O::core_qsa_set_kv_resident(o.kv_resident);
    // Prompt lookup (the suffix drafter, on by default): the MTP keeps its --spec windows and a lookup window may be
    // up to 2 tokens longer; the draft policy (strata/spec/draft_policy.hpp) takes one only where it pays. Code
    // edits +6-11%, ordinary text unchanged (bench/results/2026-09-27-spec). --suffix-draft 0 turns it off.
    if (o.suffix_draft > 0 && o.spec >= 2 && o.mtp_max_t == 0) {
        o.mtp_max_t = o.spec;
        o.spec = std::min(o.spec + 2, 8);   // kVerifyMaxT
    }
    // --lookup-chain (opt-in): the MTP keeps its windows; a lookup chained after its drafts may lengthen one by up to K.
    // Sized from the cap actually in force: the suffix block above may already have raised --spec to --spec+2, so sizing
    // from mtp_max_t left K=1 and K=2 with a window identical to not passing the flag at all (upstream ea08bd6e).
    if (o.lookup_chain > 0 && o.spec >= 2) {
        if (o.mtp_max_t == 0) o.mtp_max_t = o.spec;
        const int chain_base = o.spec;
        o.spec = std::max(chain_base, std::min(std::max(chain_base, o.mtp_max_t) + o.lookup_chain, 8));   // kVerifyMaxT
    }
    O::core_layer_set_shared_early(!o.shared_late);
    if (!o.native_preset.empty()) {
        // every shard of --native's model, once: a missing shard is an error that names it (upstream 02cfe36; the
        // shards used to be skipped silently when one could not be opened)
        // Wave 3b-3 Step 1-b: a missing shard 2 is waived only for an explicit standalone PLE + a complete shard 1
        // (archi::q4_weights::resolve_q4_native_shards); every other case keeps the strict error above.
        std::vector<std::string> native_shards;
        bool ple_is_standalone = false, skipped_missing_split = false;
        int q4_body_layers = 0;
        {
            std::string resolve_err;
            if (!archi::q4_weights::resolve_q4_native_shards(o.native_preset, o.ple_gguf, o.no_ple, native_shards,
                                                              ple_is_standalone, skipped_missing_split, q4_body_layers,
                                                              resolve_err)) {
                std::fprintf(stderr, "architec generate: %s\n", resolve_err.c_str());
                return 2;
            }
            if (skipped_missing_split) {
                archi::allow_standalone_body_shard(o.native_preset);
                std::fprintf(stderr,
                             "architec generate: standalone PLE specified (%s) and all %d body layers complete in %s; "
                             "skipping missing split shard\n",
                             o.ple_gguf.c_str(), q4_body_layers, o.native_preset.c_str());
            }
        }
        // --ple-gguf defaults to the shard that holds the PLE table (shard 2 of the ISTA files and of UD-Q4_K_XL)
        if (!o.no_ple && o.ple_gguf.empty()) {
            try {
                const GgufModel model(native_shards);
                size_t at = 0;
                if (model.find("per_layer_token_embd.weight", &at)) o.ple_gguf = model.shard(at).path();
            } catch (const std::exception& e) {
                std::fprintf(stderr, "architec generate: %s\n", e.what());
                return 2;
            }
        }
        if (o.no_ple || o.ple_gguf.empty()) {
            std::fprintf(stderr, "architec generate: --native requires --ple-gguf (the PLE key is native too)\n");
            return 2;
        }
        o.stream_token = true;
        o.gr_native_mmvf = true;
        o.native_bf16 = o.native_bf16_extra = true;
        o.native_ple_key = o.native_moe_combine = o.native_gdn = o.native_router = true;
        o.native_qsa = o.native_qsa_indexer = o.native_rope = o.native_ple_postops = true;
        if (o.native_head_gguf.empty()) o.native_head_gguf = o.native_preset;
        if (o.native_dense_gguf.empty()) {
            // every shard of the model (<name>-0000N-of-0000M.gguf beside --native), then the PLE shard: a split
            // may put any layer in any shard (Swift's GGUFs: layers 13-47 in shard 2, the PLE table in shard 1)
            o.native_dense_gguf = native_shards;
            // a PLE-only table (tools/ple_fp8_pack.py: architecture strata-ple, or a standalone GGUF holding only
            // per_layer_token_embd.weight) holds no dense projections and must not be appended to native_dense_gguf
            // (an unreadable table is not PLE-only: it fails with its own message when it loads)
            // ple_is_standalone was judged on the --ple-gguf given at resolve time; an auto-picked table is judged here
            const bool ple_only = ple_is_standalone || archi::q4_weights::is_standalone_ple_gguf(o.ple_gguf);
            if (!ple_only &&
                std::find(o.native_dense_gguf.begin(), o.native_dense_gguf.end(), o.ple_gguf) == o.native_dense_gguf.end())
                o.native_dense_gguf.push_back(o.ple_gguf);
        }
        // Plan v0.3 (24 Sep): the CPU experts stay on the VNNI kernel.  The llama.cpp-CPU-exact q8_0 contract
        // cost 27.0 vs 17.2 ms/token of pool time and G-C does not need it; `--cpu-oracle-q8-0` still selects it.
    }
    // Wave 4a (Package B): where the MTP draft layer comes from.  After --native fixed native_head_gguf (the body GGUF) and the
    // --suffix-draft / --lookup-chain block above (they only raise o.spec, so `o.spec >= 2` still means "--spec was given"), and
    // before the file prewarmer, the VRAM plan and mtp.load() read o.mtp.  auto / embedded: probe blk.40 of the body GGUF;
    // off / ARCHI_MTP_DISABLE: o.mtp is cleared; a .gguf path or a directory is kept as given.
    bool mtp_auto_detected = false;
    {
        namespace ma = archi_own::mtp_adaptive_q4;
        const std::string mtp_mode = ma::detail::lower(o.mtp);
        const bool mtp_killed = ma::mtp_kill_switched();
        const bool need_probe = !mtp_killed && o.spec >= 2 && !o.native_head_gguf.empty() &&
                                (mtp_mode.empty() || mtp_mode == "auto" || mtp_mode == "embedded");
        const bool has_emb = need_probe && archi_own::mtp_gguf_q4::has_embedded_mtp_gguf(o.native_head_gguf);
        const auto res = ma::resolve_mtp_source(o.mtp, o.spec, o.native_head_gguf, mtp_killed, has_emb);
        if (res.kind == ma::MtpSourceKind::Off) {
            if (mtp_mode == "embedded" && !mtp_killed && o.spec >= 2) {
                std::fprintf(stderr, "architec generate: %s\n", res.note.c_str());
                return 2;
            }
            if (!o.mtp.empty() || mtp_killed) std::fprintf(stderr, "architec generate: MTP is off (%s)\n", res.note.c_str());
            o.mtp.clear();
        } else {
            o.mtp = res.path;
            mtp_auto_detected = res.auto_detected;
            if (res.kind == ma::MtpSourceKind::EmbeddedGguf)
                std::fprintf(stderr, "architec generate: embedded MTP (blk.40 Q5_K) selected from %s%s\n", res.path.c_str(),
                             res.auto_detected ? " (auto)" : "");
        }
    }
    if (o.logits_stride > 1 && (o.max_new != 1 || o.dump_logits.empty())) {
        std::fprintf(stderr, "architec generate: --logits-stride > 1 requires --max-new 1 and --dump-logits\n");
        return 2;
    }
    if (o.no_ple && !o.ple_gguf.empty()) {
        std::fprintf(stderr, "architec generate: --no-ple and --ple-gguf are mutually exclusive\n");
        return 2;
    }
    if (o.native_ple_postops && o.no_ple) {
        std::fprintf(stderr, "architec generate: --native-ple-postops requires PLE enabled\n");
        return 2;
    }
    if (!o.no_ple && o.ple_gguf.empty()) {
        std::fprintf(stderr, "architec generate: --ple-gguf is required; --no-ple explicitly enables a diagnostic ablation\n");
        return 2;
    }
    // P7 audit: positions, cells and pooled-block indices are cast to int32 on the device path.
    if (o.max_context > 2147483647LL - 8) {
        std::fprintf(stderr, "architec generate: --max-context must be below 2^31\n");
        return 2;
    }
    if (o.max_new <= 0 || o.max_context <= 0 || o.max_new > o.max_context ||
        o.tokens.size() > (size_t) (o.max_context - o.max_new)) {
        std::fprintf(stderr, "architec generate: positive --max-new and --max-context must fit the prompt and generation\n");
        return 2;
    }
    // The rope knobs' ranges, at second zero; the configuration itself resolves once the model file has had its say
    kernels_RopeScaling rope_cfg;
    {
        using RST = kernels_RopeScalingType;
        if (o.rope_scaling == "none") rope_cfg.type = RST::None;
        else if (o.rope_scaling == "linear") rope_cfg.type = RST::Linear;
        else if (o.rope_scaling == "yarn") rope_cfg.type = RST::YaRN;
        else if (!o.rope_scaling.empty()) {
            std::fprintf(stderr, "architec generate: --rope-scaling must be none, linear or yarn (got '%s')\n",
                         o.rope_scaling.c_str());
            return 2;
        }
        // finite first: atof("nan") passes every range comparison below
        for (const double v : {o.rope_scale, o.rope_freq_base, o.rope_freq_scale, o.yarn_orig_ctx, o.yarn_ext_factor,
                               o.yarn_attn_factor, o.yarn_beta_fast, o.yarn_beta_slow})
            if (!std::isfinite(v)) {
                std::fprintf(stderr, "architec generate: a rope scaling knob is not a finite number (%g)\n", v);
                return 2;
            }
        if (o.rope_scale != 0 && o.rope_scale < 1.0) {
            std::fprintf(stderr, "architec generate: --rope-scale %g must be >= 1 (it extends the context)\n", o.rope_scale);
            return 2;
        }
        if (o.rope_freq_base != 0 && o.rope_freq_base <= 1.0) {
            std::fprintf(stderr, "architec generate: --rope-freq-base must be a base above 1 (0 = the model's)\n");
            return 2;
        }
        if (o.rope_freq_scale < 0 || o.yarn_orig_ctx < 0 || o.yarn_ext_factor < -1.0 || o.yarn_attn_factor <= 0 ||
            o.yarn_beta_fast <= 0 || o.yarn_beta_slow <= 0) {
            std::fprintf(stderr, "architec generate: invalid rope scaling knob (--yarn-ext-factor < 0 = auto, "
                                 "--yarn-orig-ctx 0 = default, the rest positive)\n");
            return 2;
        }
    }
    if (!std::isfinite(o.temperature) || o.temperature < 0 || !std::isfinite(o.top_p) || !std::isfinite(o.top_nsigma) ||
        o.top_p <= 0 || o.top_p > 1 || o.top_k < 0 || o.expert_cache < -1 ||
        o.pool_workers < 0 || std::any_of(o.expert_cache_remote.begin(), o.expert_cache_remote.end(),
                                           [](int slots) { return slots < 0; }) ||
        (o.expert_cache_remote[1] > 0 && o.expert_cache_remote[0] == 0) ||
        (o.expert_cache_remote[2] > 0 && o.expert_cache_remote[1] == 0)) {
        std::fprintf(stderr, "architec generate: invalid sampling or resource parameter\n");
        return 2;
    }
    {   // --pool-cores / ARCHI_POOL_CORES (experimental): before any expert pool is built.  A list that cannot be read
        // is said and ignored (the default placement), never a reason to stop.
        std::string text = o.pool_cores;
        if (text.empty())
            if (const char* e = archi::env::get("ARCHI_POOL_CORES")) text = e;
        if (!text.empty()) {
            std::vector<int> cpus;
            std::string why;
            if (O::kernels_cpu_parse_pool_cores(text, cpus, why)) O::kernels_cpu_set_pool_cores(cpus);
            else std::fprintf(stderr, "architec generate: --pool-cores: %s; the pool uses its default placement\n", why.c_str());
        }
    }
    if (o.expert_cache_remote_placement != "stripe" && o.expert_cache_remote_placement != "layer") {
        std::fprintf(stderr, "architec generate: --expert-cache-remote-placement must be stripe or layer\n");
        return 2;
    }

    if (o.native_flash_attn_short && o.max_context > 256) {
        std::fprintf(stderr, "architec generate: --native-flash-attn-short requires --max-context <=256\n");
        return 2;
    }
    if (o.native_flash_attn_short && (o.gpu_only_full || o.graph_only || o.gpu_stages)) {
        std::fprintf(stderr, "architec generate: --native-flash-attn-short requires the normal decode loop for status validation\n");
        return 2;
    }
    if (o.native_ple_key && (o.native_dense_gguf.empty() || o.no_ple)) {
        std::fprintf(stderr, "architec generate: --native-ple-key requires PLE and --native-dense-gguf\n");
        return 2;
    }
    if (o.cpu_oracle_q8_0 && (o.expert_cache != 0 || !o.expert_profile.empty())) {
        std::fprintf(stderr, "architec generate: --cpu-oracle-q8-0 cannot be combined with --expert-cache or --expert-profile until the GPU expert contract matches\n");
        return 2;
    }

    // **BEFORE ANYTHING ELSE.**  The CPU expert kernel is AVX-512 (VNNI + VBMI) and its translation unit is
    // compiled with AVX-512 enabled, so on a CPU without those features it does not fail - it executes an illegal
    // instruction at some unpredictable token.  Refusing at second zero is the whole point of P2.S3's check.
    O::kernels_cpu_expert_set_oracle_q8_0(o.cpu_oracle_q8_0);

    std::string err;
    if (!o.native_head_gguf.empty() && !o.stream_token) {
        std::fprintf(stderr, "--native-head-gguf requires --stream-token\n");
        return 2;
    }
    // Plan v0.3 P6: where the experts live.  A native pack (tools/iq_pack.py: the IQ2_XS / IQ3_XXS files) keeps
    // every quantized tensor in its GGUF form, so it needs --native (the dense projections, head and embedding
    // come from the model file) and runs its experts in verify windows only (--spec).
    {
        const core_ModelGeometry g0;
        if (!O::kernels_cpu_expert_layout_load(o.pack, g0.n_layers, g0.n_expert, err)) {
            std::fprintf(stderr, "architec generate: %s\n", err.c_str());
            return 1;
        }
        // Every layer's formats must have GPU expert kernels and a prompt-path dequantizer, checked here, before
        // anything is allocated (upstream efeffd8): an unsupported type would only fail inside the first verify window.
        const auto& lay = O::kernels_cpu_expert_layout();
        for (int64_t l = 0; lay.native && l < (int64_t) lay.fmt.size(); ++l) {
            const auto& f = lay.fmt[(size_t) l];
            if (O::kernels_cpu_native_mixed_gu(f)) {   // this engine's experts take one gate/up type
                std::fprintf(stderr, "architec generate: layer %lld has gate and up of different types\n", (long long) l);
                return 1;
            }
            if (!O::kernels_native_expert_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff)) {
                std::fprintf(stderr, "architec generate: layer %lld's experts are %s/%s (ggml types %d/%d), which this "
                                     "engine has no GPU kernels for\n", (long long) l,
                             O::ggml_type_name((uint32_t) f.gu_type), O::ggml_type_name((uint32_t) f.d_type),
                             f.gu_type, f.d_type);
                return 1;
            }
        }
    }
    gpu_sub.mark("cli_parse");   // M7-9 (A1): start .. expert_layout_load
    // M7-6 (A1): the NVMe is idle for the next ~1.4 s (the GPU context, the session, the cache's allocation): one
    // background thread asks the OS for the profiled experts' pages of experts.bin (ascending file offset, the cache
    // loader's own order) and yields to every dense load below (ScopedPause), so nothing it does competes with them.
    // A hint only: a missing / unreadable profile or file just skips it and the normal path reports the exact error.
    // Stopped right before the profile fill (the loader skips what was asked for), and by the destructor on any return.
    archi_own::startup_prefetch_b70::StartupPrefetcher startup_prefetcher;
    auto startup_paused = [&startup_prefetcher](auto&& load_fn) {
        archi_own::startup_prefetch_b70::StartupPrefetcher::ScopedPause pause_nvme(startup_prefetcher);
        return load_fn();
    };
    // M7-6c: Slot 2 AB/BA proved separate-view StartupPrefetcher regressed xcache_prefill (+365 ms) and mtp_load
    // (+93 ms) by starving arena_src's own PTE prefetch; keep opt-in via ARCHI_OWN_STARTUP_PREFETCH=1 (default OFF).
    const char* sp_env = archi::env::get("ARCHI_OWN_STARTUP_PREFETCH");
    const bool startup_prefetch_opt_in = (sp_env != nullptr && sp_env[0] == '1' && sp_env[1] == '\0');
    if (startup_prefetch_opt_in && !o.mmap_experts && o.shared_expert_arena.empty() && !o.expert_profile.empty()) {
        const core_ModelGeometry gp;
        std::vector<std::pair<int32_t, int32_t>> early_profile;
        int64_t early_slots = 0;
        std::string early_err;
        if (O::core_read_expert_profile(o.expert_profile, gp.n_layers, gp.n_expert, early_profile, early_slots,
                                              early_err) &&
            !early_profile.empty()) {
            const auto& elay = O::kernels_cpu_expert_layout();
            std::vector<archi_own::startup_prefetch_b70::Span> spans;
            const size_t n_early = std::min<size_t>(early_profile.size(), 12000);
            spans.reserve(n_early);
            for (size_t i = 0; i < n_early; ++i) {
                const int64_t l = early_profile[i].first, e = early_profile[i].second;
                spans.push_back({elay.blob_offset(l, e), (size_t) elay.blob_bytes(l)});
            }
            (void) startup_prefetcher.start(o.pack + "/experts.bin", std::move(spans));
        }
    }
    const bool native_pack = O::kernels_cpu_expert_layout().native;
    if (o.expert_cache_remote[0] > 0) {
        // Keep CUDA1's proven startup order: initialise its context before
        // allocating GPU0 weights or mapping the large host expert arena.
        double free_gib = 0;
        if (!core_RemoteExperts::preflight(remote_dev[0], free_gib, err)) {
            std::fprintf(stderr, "architec generate: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "architec generate: CUDA%d context ready, %.2f GiB free before expert arena registration\n",
                     remote_dev[0], free_gib);
    }
    // M7-6c: overlap pure-CPU GGUF/index metadata scans (served_names + hc_side_names) with Level Zero GPU init below.
    struct CpuMetaPreScan {
        std::thread th;
        bool active = false;
        bool served_ok = true;
        std::set<std::string> served_skip;
        std::string served_err;
        bool hc_ok = false;
        std::set<std::string> hc_side;
        std::set<std::string> hc_others;
        std::string hc_err;
        // M7-7: the expert profile (a pure file read) is parsed here too, with the default geometry's layer / expert counts;
        // the main thread reuses it only when its own geometry has the same counts (else it reads the file again).
        bool profile_started = false;
        bool profile_ok = false;
        int64_t prof_n_layers = 0, prof_n_expert = 0;
        std::vector<std::pair<int32_t, int32_t>> profile;
        int64_t profile_slots = 0;
        std::string profile_err;
        void join() {
            if (th.joinable()) th.join();
        }
        ~CpuMetaPreScan() { join(); }
    } meta_prescan;
    {
        const bool want_served = !o.keep_canonical && !o.native_dense_gguf.empty();
        const bool want_profile = !o.expert_profile.empty();
        if (want_served || want_profile) {
            const auto dense_ggufs = o.native_dense_gguf;
            const bool ple_key = o.native_ple_key;
            const std::string pack_dir = o.pack;
            const std::string profile_path = o.expert_profile;
            const bool want_hc = want_served && split_devs.empty() && core_NativeDense::hc_q8_wanted();
            meta_prescan.active = want_served;
            meta_prescan.profile_started = want_profile;
            try {
                meta_prescan.th = std::thread([&meta_prescan, dense_ggufs, ple_key, pack_dir, want_hc, want_served,
                                               want_profile, profile_path]() {
                    try {
                        if (want_served) {
                            meta_prescan.served_ok =
                                core_NativeDense::served_names(dense_ggufs, ple_key, meta_prescan.served_skip,
                                                                        meta_prescan.served_err);
                            if (want_hc) {
                                meta_prescan.hc_ok =
                                    core_NativeDense::hc_side_names(pack_dir, meta_prescan.hc_side,
                                                                             meta_prescan.hc_others, meta_prescan.hc_err);
                            }
                        }
                        if (want_profile) {
                            const core_ModelGeometry g_prof;
                            meta_prescan.prof_n_layers = g_prof.n_layers;
                            meta_prescan.prof_n_expert = g_prof.n_expert;
                            meta_prescan.profile_ok = O::core_read_expert_profile(
                                profile_path, g_prof.n_layers, g_prof.n_expert, meta_prescan.profile,
                                meta_prescan.profile_slots, meta_prescan.profile_err);
                        }
                    } catch (...) {
                        meta_prescan.served_ok = false;
                        meta_prescan.hc_ok = false;
                        meta_prescan.profile_ok = false;
                    }
                });
            } catch (...) {
                meta_prescan.active = false;
                meta_prescan.profile_started = false;
            }
        }
    }
    gpu_sub.mark("prescan_start");
    // M7-8 (A3): warm pack/dense.bin and MTP binaries into OS page cache during gpu_init (~0.7-0.9s idle NVMe/CPU).
    // Pure Win32 ReadFile (zero SYCL/L0 calls, zero pinned memory); stopped before wt.load().
    archi_own::startup_prewarm_b70::FilePrewarmer file_prewarmer;
    {
        std::vector<archi_own::startup_prewarm_b70::PrewarmRange> pr;
        if (!o.pack.empty()) pr.push_back({o.pack + "/dense.bin", 0, 0});
        if (!o.mtp.empty() && !archi_own::mtp_adaptive_q4::is_gguf_path(o.mtp)) {   // an embedded blk.40 is read from the body GGUF
            pr.push_back({o.mtp + "/dense.bin", 0, 0});
            pr.push_back({o.mtp + "/experts.bin", 0, 0});
        }
        (void) file_prewarmer.start(pr);
    }
    // the VRAM free before the engine takes any: setup's warm-up reads it from the log (--vram-free-mib)
    size_t start_free_b = 0;
    {
        size_t total_b = 0;
        O::gpu_mem_info(&start_free_b, &total_b);
        std::fprintf(stderr, "architec generate: %llu MiB of VRAM free at the start%s\n",
                     (unsigned long long) (start_free_b >> 20),
                     o.vram_free_mib >= 0 ? (" (the cache counts at most " + std::to_string(o.vram_free_mib) +
                                             ": --vram-free-mib)").c_str() : "");
    }
    gpu_sub.mark("sycl_mem_info");
    O::core_progress_at("starting: building the GPU kernels (on a thread beside the load)");
    // and on every other GPU of a layer split, with its matrix products' library (each GPU builds its own kernels)
    std::vector<int> preloaded;
    if (multi_gpu) preloaded = split_devs;
    for (int r = 0; r < 3; ++r)   // and on the helper GPUs
        if (o.expert_cache_remote[(size_t) r] > 0) preloaded.push_back(remote_dev[r]);
    // M7-6 (A5): on the B70 the kernel preload starts after the expert cache is allocated (xcache_alloc), not beside the
    // weight loads: its Level Zero module builds took the runtime's lock from the dense / cache allocations.
    // ARCHI_OWN_DEFER_PRELOAD=0 starts it here as before, =1 forces the deferral.
    const bool defer_preload =
        archi_own::b70_startup::defer_preload_policy(O::core_device_info(0).name,
                                                     archi::env::get("ARCHI_OWN_DEFER_PRELOAD")) ||
        (archi::env::get("ARCHI_OWN_DEFER_PRELOAD") == nullptr &&
         archi_own::q4_uma::uma_active(O::core_device_info(0).integrated));
    auto build_selective_spirv_cfg = [&](bool loop_on, bool cvec_on) {
        archi_own::q4_selective_spirv::SelectiveSpirvConfig scfg;
        scfg.configured = true;
        scfg.native_pack = native_pack;
        scfg.loop_active = loop_on;
        scfg.cvec_active = cvec_on;
        scfg.kv_q4 = (o.kv == "q4_0" || o.kv == "k8v4");
        scfg.kv_int8 = (o.kv == "int8" || o.kv == "k8v4");
        const char* kv_rot_v = archi::env::get("ARCHI_KV_ROT");
        scfg.hadamard_active = scfg.kv_q4 || (kv_rot_v != nullptr && kv_rot_v[0] == '1');
        scfg.uma_xe2_lnl = archi_own::b70_startup::is_arc_xe2_lnl_igpu(O::core_device_info(0).name);
        const auto& elay = O::kernels_cpu_expert_layout();
        if (elay.native) {
            for (const auto& f : elay.fmt) scfg.record_expert_fmt(f.gu_type, f.d_type, f.up_type, f.had_block);
        }
        auto scan_gguf_path = [&](const std::string& gpath) {
            if (gpath.empty()) return;
            try {
                const GgufFile gf(gpath);
                for (const auto& ti : gf.tensors()) {
                    const int nd = static_cast<int>(ti.shape.size());
                    const int64_t ne0 = nd > 0 ? static_cast<int64_t>(ti.shape[0]) : 0;
                    scfg.record_gguf_tensor(ti.name, ti.type, ne0, nd);
                }
            } catch (...) {}
        };
        for (const auto& sp : o.native_dense_gguf) scan_gguf_path(sp);
        if (!o.native_head_gguf.empty() &&
            std::find(o.native_dense_gguf.begin(), o.native_dense_gguf.end(), o.native_head_gguf) == o.native_dense_gguf.end()) {
            scan_gguf_path(o.native_head_gguf);
        }
        if (!o.mtp.empty() && archi_own::mtp_adaptive_q4::is_gguf_path(o.mtp) &&
            std::find(o.native_dense_gguf.begin(), o.native_dense_gguf.end(), o.mtp) == o.native_dense_gguf.end()) {
            scan_gguf_path(o.mtp);
        }
        return scfg;
    };
    {
        const bool early_loop = !o.loop_adapter.empty() && o.loop_mode != "off" && o.loop_passes != 1;
        const bool early_cvec = !o.cvec_files.empty() && !archi_own::rt_ctl::cvec_kill_switched();
        archi_own::q4_selective_spirv::set_active_config(build_selective_spirv_cfg(early_loop, early_cvec));
    }
    bool preload_started = false;
    auto start_preload = [&]() {
        if (preload_started) return;
        preload_started = true;
        core_Runtime::get().preload_kernels();   // beside the model's loading (or the profile fill)
        for (const int d : preloaded) core_Runtime::at(d).preload_kernels();
    };
    if (!defer_preload) start_preload();
    gpu_sub.mark("preload_start");
    // stopped when main returns, whichever way (stop_preload)
    struct PreloadStop {
        const std::vector<int>& others;
        ~PreloadStop() {
            core_Runtime::get().stop_preload();
            for (const int d : others) core_Runtime::at(d).stop_preload();
        }
    } preload_stop{preloaded};
    // The matrix products' library (oneMath's backend) loaded and its first products run before the first prompt, and
    // what it holds on this GPU counted into the reserve when the cache is sized (blas_bytes), as for a library loaded
    // at its first use: hipBLASLt holds 0.2-0.3 GiB (172 MiB for its handle, ~78 for each kernel type's code), which
    // counted against the cache cost the RX 9060 XT 209 slots and 6% of its decode, and loaded at the first prompt
    // (1.85 s of module loads) a quarter of a 4K prompt's speed.  Waited for here so that the VRAM it took is known.
    int64_t blas_bytes = 0;
    {
        O::core_progress_at("starting: loading the matrix products' library and running its first products");
        // M7-7: on the B70 prepare() / settle() hold 0 MiB (measured), so the two VRAM probes around them are skipped
        // unless ARCHI_MEASURE_BLAS_BYTES is set (blas_bytes then stays 0, as measured).
        const char* mb_env = archi::env::get("ARCHI_MEASURE_BLAS_BYTES");
        const bool measure_blas = (mb_env != nullptr && mb_env[0] != '\0' && mb_env[0] != '0');
        size_t f0 = 0, f1 = 0, tot = 0;
        if (measure_blas) O::gpu_mem_info(&f0, &tot);
        prefill_Gemm::prepare();
        prefill_Gemm::settle();
        if (measure_blas) {
            O::gpu_mem_info(&f1, &tot);
            blas_bytes = std::max<int64_t>(0, (int64_t) f0 - (int64_t) f1);
        }
    }
    if (multi_gpu)
        for (const int d : split_devs) {
            const core_OnDevice on(d);
            prefill_Gemm::prepare();
        }
    // a helper GPU (--expert-cache-device1): both links, for its share of the prompt's experts (attach_prompt_helper),
    // before the model takes the room the probe copies through; --layer-split auto reads them itself
    if (o.expert_cache_remote[0] > 0 && native_pack)
        for (const int d : {0, remote_dev[0]}) {
            if (O::link_readings().count(d)) continue;
            const core_OnDevice on(d);
            (void) O::probe_pcie_h2d_gbps();
        }
    O::core_progress_at("starting: loading the weights, the session and the expert caches");
    {
        // the GPU this run drives and the paths it takes (chosen from what it reports, never from its name)
        const core_DeviceInfo gi = O::core_device_info(0);
        // Wave 6 Stage S1 / Wave 6.5 Step C: record iGPU UMA status (false on discrete GPUs; kill-switch ARCHI_UMA_DISABLE=1).
        archi_own::mtp_adaptive_q4::set_process_uma_igpu(!multi_gpu && archi_own::q4_uma::uma_active(gi.integrated));
        if (!multi_gpu && archi_own::q4_uma::uma_active(gi.integrated)) {
            archi_own::q4_uma::UmaPresetInput uin;
            uin.device_is_integrated = gi.integrated;
            uin.pool_workers = o.pool_workers;
            uin.pool_workers_given = o.pool_workers_given;
            uin.pcie_frac = o.pcie_frac;
            uin.pcie_given = pcie_given;
            uin.spec = o.spec;
            uin.spec_raw = o.spec_raw;
            uin.spec_given = o.spec_given;
            uin.suffix_draft = o.suffix_draft;
            uin.suffix_draft_given = o.suffix_draft_given;
            uin.lookup_chain = o.lookup_chain;
            uin.lookup_chain_given = o.lookup_chain_given;
            uin.mtp_max_t = o.mtp_max_t;
            uin.mtp_enabled = !o.mtp.empty();
            uin.vram_reserve_given = o.vram_reserve_given;
            uin.vram_reserve_mib = o.vram_reserve_mib;
            const auto ud = archi_own::q4_uma::resolve_uma_preset(uin);
            if (ud.active) {
                o.pool_workers = ud.pool_workers;
                o.pcie_frac = ud.pcie_frac;
                if (ud.pcie_frac_adjusted) pcie_given = true;
                o.spec = ud.spec;
                o.suffix_draft = ud.suffix_draft;
                o.lookup_chain = ud.lookup_chain;
                o.mtp_max_t = ud.mtp_max_t;
                o.vram_reserve_mib = ud.vram_reserve_mib;
                const auto osm = archi_own::q4_uma::query_os_memory();
                // Phase Q-UMA1 (4-Layer Safety Layer 3A): hard stop at startup when OS avail_phys < 3.0 GiB on UMA
                // to prevent WDDM virtual-memory exhaustion and system freeze before any weights or slabs allocate.
                if (!archi_own::q4_uma::uma_startup_ram_ok(osm.avail_phys_bytes, osm.valid)) {
                    std::fprintf(stderr,
                                 "architec: uma_safety_guard: FATAL startup aborted — OS available physical RAM "
                                 "(%.2f GiB) is below the 3.00 GiB UMA hard safety floor. Close background apps or "
                                 "wait for previous process memory reclamation before launching.\n",
                                 (double) osm.avail_phys_bytes / 1073741824.0);
                    return 1;
                }
                // Phase Q-UMA1 (4-Layer Safety Layer 3B): arm pre-capture graph guard (avail_phys < 2.0 GiB -> degrade T).
                archi_own::verify_ext_b70::set_uma_graph_capture_guard(&archi_own::q4_uma::uma_graph_capture_ram_ok_live);
                const auto dxgi_cap = archi_own::q4_uma::query_uma_dxgi_shared_cap();
                archi_own::q4_uma::set_cached_dxgi_shared_cap(dxgi_cap);
                // Phase Q-UMA1: on UMA iGPU (especially 24 GiB+ extended shared cap), prefer ARCHI_HC_Q8=Auto -> Q8_0
                // so side-loaded BF16 HC projections (~0.62 GiB) are reliably freed back to the expert cache.
                archi_own::native_dense_plan_b70::set_uma_auto_hc_q8(
                    !dxgi_cap.valid || dxgi_cap.shared_system_bytes >= archi_own::q4_uma::kUmaAllResidentSharedMinBytes ||
                    archi_own::q4_uma::uma_zerocopy_slab_enabled(gi.integrated));
                std::fprintf(stderr,
                             "architec: uma_policy: active=1 device=%s avail_phys=%.2fGiB dxgi_shared=%.2fGiB "
                             "dxgi_budget=%.2fGiB reserve=%lldMiB graph_res=%lldMiB pool_workers=%d pcie_frac=%.2f "
                             "spec=%d suffix=%d chain=%d direct_io=1\n",
                             gi.name.c_str(), osm.valid ? (double) osm.avail_phys_bytes / 1073741824.0 : 0.0,
                             dxgi_cap.valid ? (double) dxgi_cap.shared_system_bytes / 1073741824.0 : 0.0,
                             dxgi_cap.valid ? (double) dxgi_cap.qvmi_budget_bytes / 1073741824.0 : 0.0,
                             (long long) ud.os_safety_reserve_mib, (long long) ud.graph_reserve_mib,
                             o.pool_workers, o.pcie_frac, o.spec, o.suffix_draft, o.lookup_chain);
            }
        }
        // the experts' products beside the dense ones: a user read "DP4a" alone and took it that RDNA3's WMMA ran
        // nowhere, while the experts' int8 products took it
        std::fprintf(stderr, "architec generate: GPU %s, %u compute units, %.1f GiB, prompt matrix products on %s; the "
                             "experts' in %s\n",
                     gi.name.c_str(), gi.compute_units, (double) gi.total_bytes / (1024.0 * 1024 * 1024),
                     prefill_Gemm::path(), O::prefill_experts_path().c_str());
        // a layer split: each later stage's GPU takes the paths its own report gives (B70 + RTX 4070: XMX and FP16 on
        // one, joint_matrix and int8 on the other)
        std::vector<int> said{0};
        for (const int d : multi_gpu ? split_devs : std::vector<int>{}) {
            if (std::find(said.begin(), said.end(), d) != said.end()) continue;
            said.push_back(d);
            const core_OnDevice on(d);
            const core_DeviceInfo di = O::core_device_info(d);
            std::fprintf(stderr, "architec generate: GPU %d %s, %u compute units, %.1f GiB, prompt matrix products on %s; "
                                 "the experts' in %s\n",
                         d, di.name.c_str(), di.compute_units, (double) di.total_bytes / (1024.0 * 1024 * 1024),
                         prefill_Gemm::path(), O::prefill_experts_path().c_str());
        }
    }
    gpu_sub.mark("gemm_info");
    // plan v0.3 P6: the PCIe share of the missed experts, measured per kind of pack (the paper, finding on PCIe).
    // PR #44: a x8 link carries half of what the native default assumes - the GPU's SMs read that share over the
    // link (the copy kernel, since 0.1.14), so on a slower link it must shrink or the window waits for it.  The
    // real H2D bandwidth is probed once; from 20 GB/s up (x16 PCIe 4/5) the measured default stays.  The canonical
    // pack's 0.2 was never measured against the link, so it is left alone.  `--calibrate` measures it outright.
    if (o.pcie_frac < 0.0) {
        const double base = native_pack ? 0.55 : 0.2;
        std::string bursts;
        // M7-9 (A1): on the B70 the 1.25 GiB host->device probe is replaced by the default share (ARCHI_PCIE_PROBE=1 runs it)
        const char* pcie_probe_env = archi::env::get("ARCHI_PCIE_PROBE");
        const bool force_pcie_probe = (pcie_probe_env != nullptr && pcie_probe_env[0] == '1' && pcie_probe_env[1] == '\0');
        const auto pcie_skip = native_pack ? archi_own::b70_startup::skip_pcie_probe_policy(
                                                 O::core_device_info(0).name, false, force_pcie_probe)
                                           : std::optional<double>{};
        const double bw = (native_pack && !pcie_skip.has_value()) ? O::probe_pcie_h2d_gbps(&bursts) : -1.0;
        if (pcie_skip.has_value()) {
            o.pcie_frac = *pcie_skip;
            std::fprintf(stderr, "architec: b70_startup_policy: PCIe probe -> pcie_frac %.2f [bench skipped]\n",
                         o.pcie_frac);
        } else if (!native_pack) {
            o.pcie_frac = base;
        } else if (bw > 0.0) {
            o.pcie_frac = O::pcie_frac_for_gbps(bw, base);
            std::fprintf(stderr, "architec generate: PCIe probe: %.1f GB/s host->device (best of %s) -> pcie_frac %.2f "
                                 "(default %.2f)\n", bw, bursts.c_str(), o.pcie_frac, base);
        } else {
            o.pcie_frac = base;
            std::fprintf(stderr, "architec generate: PCIe probe failed -> pcie_frac default %.2f\n", base);
        }
    }
    gpu_sub.mark("pcie_probe");
    // the canonical Q2_0 pack's CPU kernels are AVX-512 only; a native pack runs on AVX2 CPUs as well
    if (!native_pack) {
        // #2347 (upstream ed7c7f33): an i-quant or Unsloth pack IS a native pack and runs on an AVX2 CPU.  This
        // refusal is the canonical Q2_0 pack's, reached when the --pack folder has no native_experts.txt - a
        // hand-written config pointing --pack at the wrong folder reads as "this CPU is too old".  Say so before the
        // refusal, and where the file is when it sits one level down (a pack/ subfolder).
        if (!O::kernels_cpu_cpu_features().usable()) {
            std::error_code ec;
            const std::filesystem::path pk(o.pack);
            std::fprintf(stderr, "architec generate: %s has no native_experts.txt, so it is read as the canonical Q2_0 "
                                 "pack, whose CPU kernel needs AVX-512.\n"
                                 "        An i-quant or Unsloth pack has that file in the folder given as --pack and "
                                 "runs on an AVX2 CPU as well;\n",
                         o.pack.c_str());
            if (std::filesystem::exists(pk / "pack" / "native_experts.txt", ec))
                std::fprintf(stderr, "        it is in %s: use that folder as --pack.\n",
                             (pk / "pack").generic_string().c_str());
            else
                std::fprintf(stderr, "        if this is one of those packs, the folder is incomplete or the wrong one "
                                     "(setup writes it; run setup again).\n");
        }
        O::kernels_cpu_cpu_require_expert_support();
    } else if (!O::kernels_cpu_cpu_avx512_ok())
        std::fprintf(stderr, "architec generate: this CPU has no AVX-512: the expert kernels run on %s "
                             "(multi-token for the i-quant gate/up rows)\n",
                     archi::env::get("ARCHI_NO_IQ256") == nullptr ? "AVX-2" : "CPU traits vec_dot (ARCHI_NO_IQ256 set)");
    core_NativeEmbed native_embed;
    if (native_pack) {
        if (o.native_preset.empty() || o.spec < 2 || o.keep_canonical ||
            (o.prefill_chunk <= 0 && o.tokens.size() > 1)) {
            std::fprintf(stderr, "architec generate: %s is a native (IQ) pack: it needs --native SHARD1, --spec T (T >= 2) "
                                 "and --prefill CHUNK\n", o.pack.c_str());
            return 2;
        }
        const core_ModelGeometry g0;
        const auto embed_t0 = std::chrono::steady_clock::now();
        // M7-6 (A2): the pinned allocation and the device alias now (the allocation order is unchanged), the 322 MiB
        // copy on a background thread; joined (wait_ready) after the profile fill, before any gather
        if (!native_embed.load_async(o.embd_gguf.empty() ? o.native_preset : o.embd_gguf, g0.n_embd, 248320, err)) {
            std::fprintf(stderr, "architec generate: %s\n", err.c_str());
            return 1;
        }
        O::core_set_native_embed(&native_embed);
        std::fprintf(stderr, "architec generate: native pack: %s experts (largest blob %.2f MB), token embedding "
                             "%s in mapped host memory (%.0f MiB, %.1f s)\n",
                     o.pack.c_str(), (double) O::kernels_cpu_expert_layout().max_blob / 1e6,
                     O::ggml_type_name((uint32_t) native_embed.type()), (double) native_embed.bytes() / 1048576.0,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - embed_t0).count());
    }
    gpu_sub.mark("embed_setup");
    // Plan v0.3 P1: tensors served in native form are not also loaded in canonical form (~2.7 GB of VRAM back
    // to the expert cache with --native).  `--keep-canonical` loads both, as before.
    std::set<std::string> skip;
    if (!o.keep_canonical) {
        if (!o.native_dense_gguf.empty()) {
            if (meta_prescan.active) {
                meta_prescan.join();
                if (!meta_prescan.served_ok) {
                    err = meta_prescan.served_err;
                    std::fprintf(stderr, "architec generate: %s\n", err.c_str());
                    return 1;
                }
                skip = std::move(meta_prescan.served_skip);
            } else if (!core_NativeDense::served_names(o.native_dense_gguf, o.native_ple_key, skip, err)) {
                std::fprintf(stderr, "architec generate: %s\n", err.c_str());
                return 1;
            }
        }
        if (!o.native_head_gguf.empty()) skip.insert("output.weight");
        // the PLE module validates its canonical key at construction (8 MB); a native pack has none to load
        if (!native_pack) skip.erase("blk.1.ple_key.weight");
        else if (!core_NativeDense::keep_unquantized_ple_key(o.pack, skip, err)) {
            std::fprintf(stderr, "architec generate: %s\n", err.c_str()); return 1;
        }
        if (native_pack) skip.insert("token_embd.weight");
    }
    gpu_sub.mark("prescan_join");
    // ---- --layer-split auto: the split points, chosen before anything is loaded - from what this PC measures and
    // the sizes the files and the geometry give - so the placement then loads as an explicit one: each GPU's sessions
    // carved to its layers, and its dense weights too.
    //   The window time of a placement: per layer, the dense weights read at the GPU's own bandwidth, then the
    //   layer's routed experts - the cached share read by the GPU at its bandwidth while the CPU reads the rest at the
    //   RAM's (the two overlap: the larger counts), the rest scaled by the stage's link - and a hand-off per stage
    //   boundary.
    //   Which experts a cache holds: its layers' profiled pairs, hottest first, until the VRAM its GPU has left is
    //   used: free now, less the reserve, the weights, the sessions (--batch slots too), the prompt path and, on the
    //   last GPU, the head; a later GPU keeps 1 GiB more (its windows and the drafter; and what KV streaming's staging
    //   would take, which is not counted here).  A window routes about k x rows experts a layer (rows:
    //   ARCHI_SPLIT_ROWS, default 3, the average verify window with MTP drafts).
    if (multi_gpu && split_auto) {
        // the geometry, as set up below (the canonical one, the model file's MoE shape)
        core_ModelGeometry ga;
        int64_t Ka = 8;   // Q4: top-8 of 256
        if (!o.native_preset.empty()) {
            try {
                GgufFile model_gguf(o.native_preset);
                if (const MetaValue* v = model_gguf.get("qwen4exp.expert_count")) ga.n_expert = (int64_t) v->u;
                if (const MetaValue* v = model_gguf.get("qwen4exp.expert_used_count")) Ka = (int64_t) v->u;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "architec generate: layer split auto: %s (sizes from the default geometry)\n", e.what());
            }
        }
        const auto& lay = O::kernels_cpu_expert_layout();
        const int ns = (int) split_devs.size() + 1;
        const int64_t L = ga.n_layers;
        std::vector<std::pair<int32_t, int32_t>> prof;
        int64_t pslots = 0;
        if (!O::core_read_expert_profile(o.expert_profile, ga.n_layers, ga.n_expert, prof, pslots, err)) {
            std::fprintf(stderr, "architec generate: --layer-split auto: %s\n", err.c_str());
            return 1;
        }
        auto dev_of_stage = [&](int i) { return i == 0 ? 0 : split_devs[(size_t) i - 1]; };
        // the measurements below are per GPU (i: CUDA0, then --split-device's order); `ord` says which GPU runs each
        // stage of the placement being priced (the order search below)
        std::vector<int> ord((size_t) ns);
        std::iota(ord.begin(), ord.end(), 0);
        // the weights a range holds: the canonical arena's and the native projections'
        uint64_t canon_all = 0;
        if (!core_WeightTable::pool_bytes(o.pack, canon_all, err, skip.empty() ? nullptr : &skip)) {
            std::fprintf(stderr, "architec generate: %s\n", err.c_str());
            return 1;
        }
        std::vector<uint64_t> canon_layer((size_t) L, 0);
        {   // each layer's share: the arena without that layer's blk.N.* tensors (PLE ones excepted)
            std::vector<std::vector<std::string>> names((size_t) L);
            if (std::FILE* f = std::fopen((o.pack + "/index.txt").c_str(), "rb")) {
                char line[1024], name[256];
                while (std::fgets(line, sizeof line, f)) {
                    if (line[0] == '#' || std::sscanf(line, "%255s", name) != 1) continue;
                    const std::string nm = name;
                    if (nm.rfind("blk.", 0) != 0 || nm.find("ple") != std::string::npos) continue;
                    const long l = std::strtol(name + 4, nullptr, 10);
                    if (l >= 0 && l < L) names[(size_t) l].push_back(nm);
                }
                std::fclose(f);
            }
            for (int64_t l = 0; l < L; ++l) {
                std::set<std::string> without = skip;
                without.insert(names[(size_t) l].begin(), names[(size_t) l].end());
                uint64_t b = 0;
                if (core_WeightTable::pool_bytes(o.pack, b, err, &without) && b <= canon_all)
                    canon_layer[(size_t) l] = canon_all - b;
            }
        }
        std::vector<uint64_t> nat_layer;
        uint64_t nat_shared = 0, nat_all = 0;
        if (!o.native_dense_gguf.empty() &&
            !core_NativeDense::layer_bytes(o.native_dense_gguf, o.native_ple_key, L, nat_layer, nat_shared, err)) {
            std::fprintf(stderr, "architec generate: %s\n", err.c_str());
            return 1;
        }
        nat_layer.resize((size_t) L, 0);
        nat_all = nat_shared;
        for (const uint64_t b : nat_layer) nat_all += b;
        uint64_t head_bytes = 0;   // the native head, on the last GPU
        if (!o.native_head_gguf.empty()) {
            try {
                const GgufModel hm = GgufModel::open(o.native_head_gguf);
                size_t at = 0;
                if (const TensorInfo* t = hm.find("output.weight", &at)) head_bytes = O::tensor_payload_bytes(*t);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "architec generate: layer split auto: %s (the head left out of the sizes)\n", e.what());
            }
        }
        // the drafter on the last stage, not loaded yet: its files (the layer as it loads) and at most a head's bytes
        // for the draft head it binds
        int64_t drafter_bytes = 0;
        if (!o.mtp.empty() && archi_own::mtp_adaptive_q4::is_gguf_path(o.mtp)) {
            // Wave 4a: the embedded blk.40 (Q5_K): weights + the layer's K/V window + the draft logits and buffers
            drafter_bytes = (int64_t) archi_own::q4_vram::estimate_mtp_vram_bytes(o.mtp_window, o.kv == "int8" || o.kv == "k8v4", o.spec);
        } else if (!o.mtp.empty()) {
            std::error_code ec;
            for (const char* f : {"dense.bin", "experts.bin"}) {
                const auto b = std::filesystem::file_size(std::filesystem::path(o.mtp) / f, ec);
                if (!ec) drafter_bytes += (int64_t) b;
            }
            drafter_bytes += (int64_t) head_bytes;
        }
        auto weights_of = [&](int64_t lo, int64_t hi) -> uint64_t {
            uint64_t b = canon_all + nat_shared;
            for (int64_t l = 0; l < L; ++l)
                if (l < lo || l >= hi) b -= std::min(b, canon_layer[(size_t) l]);
            for (int64_t l = lo; l < hi; ++l) b += nat_layer[(size_t) l];
            return b;
        };
        // what each GPU has, and what its prompt path takes (the chunk's buffers and the streamed ring, on that GPU;
        // nothing when it borrows them from the expert cache, as it does with a profile)
        const bool own_prompt = o.no_prefill_borrow || o.expert_profile.empty();
        std::vector<int64_t> free0((size_t) ns), prompt((size_t) ns);
        core_QsaState q_ctx{};
        q_ctx.max_cells = o.max_context;
        core_SessionState s_ctx;
        s_ctx.qsa_states = &q_ctx;
        s_ctx.k = Ka;
        for (int i = 0; i < ns; ++i) {
            const core_OnDevice on(dev_of_stage(i));
            size_t fb = 0, tb = 0;
            O::gpu_mem_info(&fb, &tb);
            free0[(size_t) i] = (int64_t) fb;
            prompt[(size_t) i] = o.prefill_chunk > 0 && own_prompt
                                     ? (int64_t) prefill_Prefill::bytes_needed(ga, s_ctx, o.prefill_chunk) : 0;
        }
        // the room for experts a stage has, before it is clamped at 0: below what the prompt path needs, the stage
        // cannot start (upstream 09e5ab4f)
        auto cap_raw = [&](int i, int64_t lo, int64_t hi, bool last) -> int64_t {
            const int64_t base_reserve =   // --vram-reserve-later-mib: the later cards' own reserve (upstream 5c4105c0)
                i > 0 && o.vram_reserve_later_mib >= 0 ? o.vram_reserve_later_mib : o.vram_reserve_mib;
            const int64_t reserve = (base_reserve + (i > 0 ? kWindowMib : kPipeSnapMib) + kPipeWindowMib) << 20;
            const int64_t sess = (int64_t) O::core_session_bytes(ga, o.max_context, Ka, lo, hi) *
                                 (1 + std::max(o.batch, 0));
            return free0[(size_t) ord[(size_t) i]] - reserve - (int64_t) weights_of(lo, hi) - sess -
                   prompt[(size_t) ord[(size_t) i]] -
                   (last ? (int64_t) head_bytes + drafter_bytes : 0);
        };
        // what a stage needs at least for its prompt path: its own buffers are in prompt[] already; a stage that
        // borrows them lends cache slots for the last-resort chunk of 512 tokens
        const int64_t prompt_min = own_prompt || o.prefill_chunk <= 0
                                       ? 0 : (int64_t) prefill_Prefill::bytes_needed(ga, s_ctx, 512);
        // each GPU reading its own memory (bytes per ms; random bytes: a memset's run of one value is compressed on
        // some GPUs, and the B70 then read it at over 1.7 TB/s)
        std::vector<double> bw((size_t) ns);
        auto gpu_bandwidth = [&](int dev) -> double {
            const core_OnDevice on(dev);
            const size_t n = (size_t) 512 << 20;
            std::vector<uint64_t> host(n / 8);
            uint64_t x = 0x9e3779b97f4a7c15ull;
            for (uint64_t& v : host) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; v = x; }
            void* a = nullptr;
            void* b = nullptr;
            std::vector<double> got;
            if (O::gpu_alloc_device(&a, n) && O::gpu_alloc_device(&b, n) &&
                O::gpu_copy(a, host.data(), n) && O::gpu_copy(b, a, n)) {
                for (int rep = 0; rep < 5; ++rep) {
                    const typename Clock::time_point t0 = Clock::now();
                    if (!O::gpu_copy(b, a, n)) break;
                    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                    got.push_back(2.0 * (double) n / std::max(ms, 1e-3));   // read + write
                }
            }
            if (a) O::gpu_free(a);
            if (b) O::gpu_free(b);
            if (got.empty()) return 100e6;   // (100 GB/s when the copy could not run)
            std::sort(got.begin(), got.end());
            return got[got.size() / 2];
        };
        // the RAM as the CPU expert pool reads it (one reader per hardware thread; ARCHI_SPLIT_CPU_GBPS overrides)
        const double cpu_bw = [&] {
            if (const char* v = archi::env::get("ARCHI_SPLIT_CPU_GBPS")) return std::strtod(v, nullptr) * 1e6;
            const int nt = std::max(1, (int) std::thread::hardware_concurrency());
            const size_t per = (size_t) 32 << 20;
            std::vector<std::vector<uint64_t>> bufs((size_t) nt, std::vector<uint64_t>(per / 8, 1));
            double best = 0;
            for (int rep = 0; rep < 3; ++rep) {
                std::atomic<uint64_t> sink{0};
                std::vector<std::thread> th;
                th.reserve((size_t) nt);
                const typename Clock::time_point t0 = Clock::now();
                for (int t = 0; t < nt; ++t)
                    th.emplace_back([&, t] {
                        uint64_t acc = 0;
                        for (const uint64_t v : bufs[(size_t) t]) acc += v;
                        sink += acc;
                    });
                for (auto& t : th) t.join();
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                best = std::max(best, (double) nt * (double) per / std::max(ms, 1e-3));
            }
            return best;
        }();
        // ARCHI_SPLIT_SPEED_SCALE="1,0.55" (upstream 4a1ef86b, a test seam): each stage's speed times this factor, an
        // unequal pair on two equal cards (#2644); unset = nothing changes
        const char* speed_scale = archi::env::get("ARCHI_SPLIT_SPEED_SCALE");
        for (int i = 0; i < ns; ++i) {
            bw[(size_t) i] = gpu_bandwidth(dev_of_stage(i));
            if (speed_scale != nullptr && *speed_scale != '\0') {
                const char* p = speed_scale;
                for (int k = 0; k < i && p != nullptr; ++k) {
                    p = std::strchr(p, ',');
                    if (p != nullptr) ++p;
                }
                const double f = p != nullptr ? std::strtod(p, nullptr) : 0.0;
                if (f > 0.0) bw[(size_t) i] *= f;
            }
            std::fprintf(stderr, "architec generate: layer split auto: CUDA%d reads %.0f GB/s, %.2f GiB free\n",
                         dev_of_stage(i), bw[(size_t) i] / 1e6, (double) free0[(size_t) i] / 1073741824.0);
        }
        std::fprintf(stderr, "architec generate: layer split auto: the CPU experts read RAM at %.0f GB/s\n", cpu_bw / 1e6);
        // each stage's link (upstream 0391e478): the prompt path streams a stage's missed experts over its own link,
        // so a stage on a narrow one pays more per missed expert (upstream: 2x 4090 D, CUDA1 on a x1 link at 1.6 GB/s,
        // K=22 -> 38, prompts ~350 -> ~1410 tok/s).
        // #2007 (upstream 9d41e18b): the same scale moved 2x Tesla T10 from K=23 to K=14 (prompt -23%, decode -15%), so
        // it is now relative to the stage with the fastest link and applies only from a 4x gap on
        // (split_rules::link_miss_scale): a symmetric rig, or a moderate gap, keeps the fitted formula.
        // ARCHI_SPLIT_LINK_ABS=1: the 20 GB/s rule.
        std::vector<double> link_gbps((size_t) ns, -1.0);
        std::vector<double> copy_ms((size_t) ns, -1.0);
        for (int i = 0; i < ns; ++i) {
            const core_OnDevice on(dev_of_stage(i));
            link_gbps[(size_t) i] = native_pack ? O::probe_pcie_h2d_gbps() : -1.0;
            copy_ms[(size_t) i] = O::probe_copy_latency_ms();
        }
        static const bool link_abs = [] { const char* v = archi::env::get("ARCHI_SPLIT_LINK_ABS"); return v && v[0] == '1'; }();
        // ARCHI_SPLIT_UNIFORM=1 (opt-in, upstream b8844516): no per-link scaling at all (the uniform miss cost before
        // upstream 0.1.41), for links where any scaling moves auto off the balanced placement (2x RTX 3090 on x16 + x4:
        // decode -4..-8%)
        static const bool split_uniform = [] {
            const char* v = archi::env::get("ARCHI_SPLIT_UNIFORM");
            return v && v[0] == '1';
        }();
        std::vector<double> link_scale = O::program_split_rules_link_miss_scale(link_gbps);
        // M7-5 (B1): --layer-split auto cost model, permutation search and helper comparison delegated to own/runtime/layer_split_planner_b70.hpp (MIT)
        namespace lsp = archi_own::layer_split_b70;
        lsp::SplitAutoInput sin;
        sin.ns = ns;
        sin.L = L;
        sin.Ka = (int) Ka;
        sin.native_pack = native_pack;
        sin.drafts = !o.mtp.empty();
        sin.split_order_given = o.split_order_given;
        sin.own_prompt = own_prompt;
        sin.allow_helper = !o.no_pool && o.pipeline_windows <= 0 && o.batch <= 0;
        sin.ord = ord;
        sin.dev_ids.resize((size_t) ns);
        sin.dev_pcis.resize((size_t) ns);
        for (int i = 0; i < ns; ++i) {
            sin.dev_ids[(size_t) i] = dev_of_stage(i);
            sin.dev_pcis[(size_t) i] = O::core_device_info(dev_of_stage(i)).pci;
        }
        sin.bw = bw;
        sin.link_gbps = link_gbps;
        sin.copy_ms = copy_ms;
        sin.link_scale = link_scale;
        for (int i = 0; i < ns; ++i) {
            const double lbw = link_gbps[(size_t) i];
            if (split_uniform) sin.link_scale[(size_t) i] = 1.0;
            else if (link_abs) sin.link_scale[(size_t) i] = lbw > 0.0 ? std::clamp(20.0 / lbw, 1.0, 64.0) : 1.0;
        }
        sin.cpu_bw = cpu_bw;
        sin.canon_all = canon_all;
        sin.nat_all = nat_all;
        sin.head_bytes = head_bytes;
        sin.handoff_bytes = (int64_t) core_Verifier::handoff_floats(ga) * (int64_t) sizeof(float);
        sin.prompt_min = prompt_min;
        sin.rows = archi::env::get("ARCHI_SPLIT_ROWS") ? std::strtod(archi::env::get("ARCHI_SPLIT_ROWS"), nullptr) : 3.0;
        sin.mass_exp = archi::env::get("ARCHI_SPLIT_MASS_EXP") ? std::strtod(archi::env::get("ARCHI_SPLIT_MASS_EXP"), nullptr) : 0.8;
        sin.gain_pct = archi::env::get("ARCHI_SPLIT_HELPER_GAIN_PCT") ? std::strtod(archi::env::get("ARCHI_SPLIT_HELPER_GAIN_PCT"), nullptr) : 5.0;
        if (const char* rv = archi::env::get("ARCHI_SPLIT_ROLE")) sin.role_env = rv;
        if (const char* hv = archi::env::get("ARCHI_SPLIT_HEADROOM")) sin.headroom = (hv[0] != '0');
        if (const char* ht = archi::env::get("ARCHI_SPLIT_HEADROOM_TOL")) sin.headroom_tol = std::strtod(ht, nullptr);
        if (const char* nt = archi::env::get("ARCHI_SPLIT_NEAR_TIE_PCT")) sin.near_tie_pct = std::strtod(nt, nullptr);
        sin.layer_blob_bytes.resize((size_t) L);
        sin.layer_slot_cost.resize((size_t) L);
        for (int64_t l = 0; l < L; ++l) {
            sin.layer_blob_bytes[(size_t) l] = (int64_t) lay.blob_bytes(l);
            sin.layer_slot_cost[(size_t) l] = native_pack ? ((int64_t) lay.blob_bytes(l) + 255) / 256 * 256 : (int64_t) lay.max_blob;
        }
        sin.prof.reserve(prof.size());
        for (const auto& pr : prof) sin.prof.emplace_back((int64_t) pr.first, (int64_t) pr.second);
        struct SplitPlanCtx {
            decltype(cap_raw)* cap_fn;
            std::vector<int>* ord_ref;
            int64_t (*helper_fn)(int, void*);
            void* helper_ctx;
        };
        auto helper_cap = [&](int h) -> int64_t {
            const int64_t free_h = free0[(size_t) h] - ((int64_t) (512 + 256) << 20);
            return std::max<int64_t>(free_h, 0);
        };
        struct HelperBox { decltype(helper_cap)* fn; } hbox{&helper_cap};
        SplitPlanCtx spctx{&cap_raw, &ord, [](int h, void* c) { return (*static_cast<HelperBox*>(c)->fn)(h); }, &hbox};
        sin.ctx = &spctx;
        sin.cap_raw_fn = [](int st, int64_t lo, int64_t hi, bool last, void* c) {
            return (*static_cast<SplitPlanCtx*>(c)->cap_fn)(st, lo, hi, last);
        };
        sin.order_sync_fn = [](const int* new_ord, int n, void* c) {
            auto* oref = static_cast<SplitPlanCtx*>(c)->ord_ref;
            oref->assign(new_ord, new_ord + n);
        };
        sin.helper_cap_fn = [](int h, void* c) {
            auto* s = static_cast<SplitPlanCtx*>(c);
            return s->helper_fn(h, s->helper_ctx);
        };
        sin.log_file = stderr;
        const lsp::SplitAutoResult sres = lsp::plan_layer_split_auto(sin);
        if (!sres.ok) return 1;
        ord = sres.best_ord;
        split_at = sres.best_at;
        if (sres.use_helper) {
            o.expert_cache_remote[0] = (int) sres.helper_slots;
            remote_dev[0] = sres.helper_gpu_dev;
            split_devs.clear();
            split_at.clear();
            o.layer_split.clear();
            multi_gpu = false;
        }
    }
    // Layer split across GPUs (upstream e50f2663, 12c099b3, 13f70a34): every GPU holds only the dense weights of ITS
    // layers (the PLE tensors stay everywhere).  A full copy on each card (~1.5 GB for IQ2_XS) is VRAM the expert cache
    // wants: upstream's opt-in ARCHI_STAGE_TRIM=1 is always on here (IQ2_XS, 8 GB cards: hits 22% -> 32%, 7% faster).
    const std::set<std::string> skip_base = skip;
    const bool stage_trim = multi_gpu && !split_auto && !split_at.empty();
    // keep_routers (upstream efec5694): CUDA0 with --mmap-experts keeps every layer's router (ffn_gate_inp, ~2.5 MiB a
    // layer) - the file tier's routing-aware prefetch (RouterLookahead, below) copies all of them from CUDA0's arena,
    // and would otherwise turn itself off
    auto add_foreign = [&](int64_t lb, int64_t le, std::set<std::string>& out, bool keep_routers) {
        std::FILE* f = std::fopen((o.pack + "/index.txt").c_str(), "rb");
        if (!f) return;
        char line[1024], name[256];
        while (std::fgets(line, sizeof line, f)) {
            if (line[0] == '#' || std::sscanf(line, "%255s", name) != 1) continue;
            const std::string n = name;
            if (n.rfind("blk.", 0) != 0 || n.find("ple") != std::string::npos) continue;
            if (keep_routers && n.ends_with(".ffn_gate_inp.weight")) continue;
            const int64_t l = std::strtoll(name + 4, nullptr, 10);
            if (l < lb || l >= le) out.insert(n);
        }
        std::fclose(f);
    };
    if (stage_trim) {
        add_foreign(0, split_at[0], skip, o.mmap_experts);
        core_NativeDense::set_layer_range(0, (int) split_at[0]);
        std::fprintf(stderr, "architec generate: layer split: CUDA0 loads the dense weights of layers 0-%lld only\n",
                     (long long) split_at[0] - 1);
    }
    // ARCHI_HC_Q8 (upstream b60aab1b, one GPU): the layers' hyper-connection down / up projections are left out of
    // the arena and loaded beside it, so that when NativeDense chooses their Q8_0 read their BF16 (1.17 GiB with
    // IQ3_XXS, against 0.62 GiB of Q8_0) goes back to the expert cache.
    std::set<std::string> hc_side, hc_others;
    bool hc_side_ok = false;
    if (split_devs.empty() && !o.keep_canonical && !o.native_dense_gguf.empty() &&
        core_NativeDense::hc_q8_wanted()) {
        if (meta_prescan.active) {
            meta_prescan.join();
            hc_side_ok = meta_prescan.hc_ok;
            if (hc_side_ok) {
                hc_side = std::move(meta_prescan.hc_side);
                hc_others = std::move(meta_prescan.hc_others);
            } else if (!meta_prescan.hc_err.empty()) {
                err = meta_prescan.hc_err;
            }
        } else {
            hc_side_ok = core_NativeDense::hc_side_names(o.pack, hc_side, hc_others, err);
        }
    }
    const bool hc_side_on = hc_side_ok && !hc_side.empty();
    if (hc_side_on) skip.insert(hc_side.begin(), hc_side.end());
    uint64_t pool_bytes = 0;
    if (!core_WeightTable::pool_bytes(o.pack, pool_bytes, err, skip.empty() ? nullptr : &skip)) {
        std::fprintf(stderr, "architec generate: %s\n", err.c_str());
        return 1;
    }
    void* arena = nullptr;
    if (!O::gpu_alloc_device(&arena, pool_bytes)) {
        // #486 (upstream bd649ac): the arena is the first large allocation and its size does not depend on the
        // context, so what is missing is held by something else: say how much was free
        size_t free_b = 0, total_b = 0;
        O::gpu_mem_info(&free_b, &total_b);
        std::fprintf(stderr, "architec generate: device allocation of %llu bytes for the weight arena failed (%s): %llu "
                             "MiB of %llu MiB VRAM free on this GPU. The arena is allocated first, before the KV and "
                             "expert caches: another program (or an engine that is still exiting) holds the rest\n",
                     (unsigned long long) pool_bytes, O::gpu_last_error(), (unsigned long long) (free_b >> 20),
                     (unsigned long long) (total_b >> 20));
        return 1;
    }
    O::mem_mark("the GPU context and the weight arena");
    {   // ArcHitecture-H: one diagnostic line naming the start-up policy profile (b70-fast / b65-compat / igpu-uma / generic-probe)
        const std::string gpu_name_diag = O::gpu_device_name(0);
        const bool uma_diag = archi_own::q4_uma::uma_active(O::core_device_info(0).integrated);
        std::fprintf(stderr, "architec: startup policy: device=%s profile=%s cpu_isa=%s\n", gpu_name_diag.c_str(),
                     archi_own::b70_startup::gpu_profile_name(gpu_name_diag, uma_diag),
                     O::kernels_cpu_cpu_avx512_ok() ? "avx512" : "avx2");
    }
    gpu_sub.mark("wt_arena_alloc");   // M7-9 (A1): gpu_init's last sub-phase, then the detail line
    gpu_sub.emit_stderr(archi_own::b70_startup::kGpuInitDetailPrefix);
    startup_chrono.mark("gpu_init");
    auto load_t0 = std::chrono::steady_clock::now();
    auto load_s = [&] {
        const auto t = std::chrono::steady_clock::now();
        const double s = std::chrono::duration<double>(t - load_t0).count();
        load_t0 = t;
        return s;
    };
    // M7-7 (A-2): ONE pinned staging slab (100 MiB: >= weight_table_b70::par_slab_bytes(4 MiB) = 96 MiB + 4 KiB and >= the
    // expert cache fill's 32 slots x 2.66 MiB) and 32 events, borrowed in turn by wt / hc_wt / dense / mtp / head /
    // xcache_prefill instead of six alloc_host + free_host and event_create + event_destroy cycles.  Released right after
    // xcache_prefill (before the steady state); the destructor covers every early return.  Off (ARCHI_OWN_STAGING_POOL=0,
    // a refused allocation, a layer split): every loader allocates its own staging as before.
    archi_own::startup_staging_pool_b70::StartupStagingPool startup_pool;
    archi_own::startup_staging_pool_b70::BorrowedStagingView sview;
    std::vector<uint64_t> pool_ev_u64;   // the pool's events as the dense loader's handles
    if (!multi_gpu) {
        archi_own::startup_staging_pool_b70::PoolOps pops;
        pops.alloc_host = [](size_t bytes, void*) -> void* { return O::gpu_alloc_host(bytes); };
        pops.free_host = [](void* p, void*) { O::gpu_free(p); };
        pops.event_create = [](void*) -> void* {
            gpu_Event* e = nullptr;
            return O::gpu_event_create(&e) ? static_cast<void*>(e) : nullptr;
        };
        pops.event_destroy = [](void* e, void*) { O::gpu_event_destroy(static_cast<gpu_Event*>(e)); };
        pops.stream_sync = [](void*) { return O::gpu_stream_sync(nullptr); };
        if (startup_pool.init(132ull << 20, 48, pops)) {
            sview = startup_pool.view();
            pool_ev_u64.reserve(sview.event_count);
            for (size_t i = 0; i < sview.event_count; ++i) pool_ev_u64.push_back((uint64_t) (uintptr_t) sview.events[i]);
        }
    }
    const archi_own::startup_staging_pool_b70::BorrowedStagingView* const sview_p = sview.slab != nullptr ? &sview : nullptr;
    // M7-7b: declare arena_src and same_view_pf here (zero VRAM, reverse destruction stops same_view_pf before arena_src
    // unmaps).  When ARCHI_OWN_SV_EARLY=1 on Windows HostArenaPager, open experts.bin right after gpu_init and run
    // SameViewPrefetcher across wt/hc/dense/session/mtp/head/xcache_alloc (~1.8 s) so 100% of hot spans are prewarmed
    // before xcache_prefill starts.
    core_ArenaExpertSource arena_src;
    archi_own::same_view_prefetch_b70::SameViewPrefetcher same_view_pf;
    archi_own::startup_prewarm_b70::XcacheEarlyPreloader xcache_preloader;
    bool arena_early_opened = false;
    bool same_view_started = false;
#if defined(_WIN32)
    {
        const char* sv_early_env = archi::env::get("ARCHI_OWN_SV_EARLY");
        const bool sv_early = (sv_early_env != nullptr && sv_early_env[0] == '1') &&
                              !archi_own::q4_uma::uma_active(O::core_device_info(0).integrated);
        const char* op_env = archi::env::get("ARCHI_ARENA_OWN_PAGER");
        const bool own_pager_on = (op_env == nullptr || op_env[0] != '0');
        if (sv_early && !o.mmap_experts && !multi_gpu && o.shared_expert_arena.empty() && own_pager_on &&
            archi_own::same_view_prefetch_b70::enabled() && !o.expert_profile.empty() &&
            std::ifstream(o.pack + "/experts.bin", std::ios::binary).good()) {
            arena_src.set_gguf(o.native_preset);
            std::string early_err;
            const core_ModelGeometry g_early;
            const auto& elay_chk = O::kernels_cpu_expert_layout();
            if (elay_chk.total > 0 && elay_chk.n_layers == g_early.n_layers && elay_chk.n_expert == g_early.n_expert &&
                arena_src.open(o.pack, g_early.n_layers, g_early.n_expert, /*threads=*/6, early_err, o.shared_expert_arena)) {
                arena_early_opened = true;
                if (meta_prescan.profile_started) meta_prescan.join();
                if (meta_prescan.profile_ok && !meta_prescan.profile.empty()) {
                    const auto& elay = O::kernels_cpu_expert_layout();
                    const uint8_t* blob0 = arena_src.blob_at(0, 0);
                    const uint64_t view_cap = std::min<uint64_t>(arena_src.arena_mapped_bytes(), (uint64_t) elay.total);
                    const size_t n_sv = std::min<size_t>(meta_prescan.profile.size(), 11500);
                    if (blob0 != nullptr && elay.blob_offset(0, 0) == 0 && view_cap > 0 && n_sv > 0) {
                        startup_prefetcher.stop_thread();
                        std::vector<archi_own::same_view_prefetch_b70::Span> spans;
                        spans.reserve(n_sv);
                        for (size_t i = 0; i < n_sv; ++i)
                            spans.push_back({(uint64_t) elay.blob_offset(meta_prescan.profile[i].first,
                                                                         meta_prescan.profile[i].second),
                                             (size_t) elay.blob_bytes(meta_prescan.profile[i].first)});
                        same_view_started = same_view_pf.start(blob0, view_cap, std::move(spans), 128);
                    }
                }
            }
        }
    }
#endif
    file_prewarmer.stop();
    if (file_prewarmer.bytes_warmed() > 0)
        std::fprintf(stderr, "architec: startup_prewarm: %.1f MiB in %.1f ms\n",
                     (double) file_prewarmer.bytes_warmed() / 1048576.0, file_prewarmer.elapsed_ms());
    core_WeightTable wt;
    // the compute queue is in order: the weights' copies are drained through their events + stream_sync before the staging
    // is reused, and the next consumer (hc_wt / dense / the session) is queued behind them, so no device_sync is owed
    if (!startup_paused([&] { return wt.load(o.pack, arena, pool_bytes, err, skip.empty() ? nullptr : &skip, sview_p,
                                              /*skip_final_device_sync=*/true); })) {
        std::fprintf(stderr, "architec generate: %s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr, "architec generate: %llu MiB of weights loaded from %s in %.1f s (%zu canonical tensors "
                         "skipped: served natively)\n",
                 (unsigned long long) (pool_bytes >> 20), o.pack.c_str(), load_s(), skip.size());
    O::mem_mark("the pack weights");
    startup_chrono.mark("wt");
    core_WeightTable hc_wt;
    void* hc_arena = nullptr;
    if (hc_side_on) {
        uint64_t hc_bytes = 0;
        if (!core_WeightTable::pool_bytes(o.pack, hc_bytes, err, &hc_others) ||
            !O::gpu_alloc_device(&hc_arena, hc_bytes) ||
            !startup_paused([&] { return hc_wt.load(o.pack, hc_arena, hc_bytes, err, &hc_others, sview_p,
                                                     /*skip_final_device_sync=*/true); })) {
            std::fprintf(stderr, "architec generate: the hyper-connection projections: %s\n",
                         err.empty() ? O::gpu_last_error() : err.c_str());
            return 1;
        }
        core_NativeDense::adopt(wt, hc_wt);
    }
    startup_chrono.mark("hc_load");   // M7-6 (A3): the hyper-connection table's load, apart from wt and dense

    core_NativeDense native_dense;
    if (!o.native_dense_gguf.empty()) {
        native_dense.set_hc_side(hc_side_on);
        native_dense.set_staging_view(sview.slab, sview.slab_bytes, pool_ev_u64.empty() ? nullptr : pool_ev_u64.data(),
                                      pool_ev_u64.size());
        const bool dense_ok = startup_paused([&] { return native_dense.load(o.native_dense_gguf, wt, err, o.native_ple_key); });
        native_dense.set_staging_view(nullptr, 0, nullptr, 0);
        if (!dense_ok) {
            std::fprintf(stderr, "architec generate: native dense projections: %s\n", err.c_str());
            return 1;
        }
        if (hc_side_on && native_dense.hc_q8_chosen()) {
            if (!native_dense.drop_hc_bf16(wt, err)) {
                std::fprintf(stderr, "architec generate: %s\n", err.c_str());
                return 1;
            }
            O::gpu_free(hc_arena);
            hc_arena = nullptr;
            std::fprintf(stderr, "architec generate: ARCHI_HC_Q8: the BF16 hyper-connection projections freed (%.2f "
                                 "GiB back to the expert cache)\n", (double) hc_wt.report().arena_bytes / 1073741824.0);
        }
        std::fprintf(stderr, "architec generate: %zu native projection matrices, %.2f MiB of weights, in %.1f s\n",
                     native_dense.tensor_count(), (double) native_dense.weight_bytes() / (1024.0 * 1024.0), load_s());
    }
    startup_chrono.mark("dense_load");   // M7-6 (A3): `session` below is now the session and the PLE table alone
    // M7-7: without the native dense load (its compute.wait() drained the weight copies) nothing has waited on them yet
    if (o.native_dense_gguf.empty()) O::gpu_stream_sync(nullptr);

    O::kernels_gr_set_fp32_activations(o.gr_fp32_activations);
    O::kernels_gr_set_native_mmvf(o.gr_native_mmvf);
    // Plan v0.3 P3: the fused hyper-connection read rides the native (FP32-activation) contract; the per-stage
    // and dump measurements need the unfused layout of R, so they keep the old kernels.
    O::core_layer_set_fast_attn(!o.no_fast_attn);
    O::core_layer_set_publish_kernel(!o.no_publish_kernel);
    O::core_layer_set_fused_gdn(!o.no_fused_gdn);
    O::core_layer_set_fast_select(!o.no_fast_select);
    O::core_layer_set_fused_gr(o.gr_native_mmvf && !o.no_fused_gr && !o.gpu_stages && o.dump_layers.empty() &&
                                     o.dump_halves.empty() && !o.stage_timing);
    O::core_layer_set_native_bf16(o.native_bf16);
    O::core_layer_set_native_flash_attn_short(o.native_flash_attn_short);
    O::kernels_ple_set_native_bf16(o.native_bf16_extra);
    O::kernels_shared_expert_set_native_bf16(o.native_bf16_extra);
    O::kernels_native_moe_combine_set_enabled(o.native_moe_combine);
    O::kernels_native_gdn_set_enabled(o.native_gdn);
    O::kernels_native_router_set_enabled(o.native_router);
    O::kernels_native_qsa_set_enabled(o.native_qsa);
    O::kernels_native_qsa_indexer_set_enabled(o.native_qsa_indexer);
    O::kernels_native_rope_set_enabled(o.native_rope);
    // The vision path: every rope kernel reads a cell's (t, h, w) from this table (strata/kernels/mrope.hpp).  It is
    // the identity until an image request, and it is set here, before any CUDA graph captures a rope kernel.
    int32_t* d_mrope = nullptr;
    std::vector<int32_t> mrope_host;
    if (o.vision) {
        const int64_t cells = o.max_context + 64;
        mrope_host.resize((size_t) cells * 3);
        for (int64_t c = 0; c < cells; ++c)
            mrope_host[(size_t) c * 3] = mrope_host[(size_t) c * 3 + 1] = mrope_host[(size_t) c * 3 + 2] = (int32_t) c;
        // M7-7: only the allocation is here (the VRAM order is unchanged); the copy is queued on main_stream below
        if (!O::gpu_alloc_device(&d_mrope, mrope_host.size() * sizeof(int32_t))) {
            std::fprintf(stderr, "architec generate: cannot allocate the image position table\n");
            return 1;
        }
        O::kernels_mrope_table_set(d_mrope);
    }
    O::kernels_ple_set_native_postops(o.native_ple_postops);
    core_ModelGeometry g;   // canonical defaults; the model file overrides the MoE shape below
    int64_t K = 8;   // Q4: top-8 of 256 (the model file's expert_used_count overrides below)
    // the model file's rope keys (llama.cpp's names; the artifact ships none today)
    std::string gguf_rope_type;
    double gguf_rope_base = 0, gguf_rope_factor = 0, gguf_rope_orig_ctx = 0;
    if (!o.native_preset.empty()) {
        // a pruned variant (GSQ-RCO Coder) ships fewer experts than the canonical 512x10; the model file
        // is the authority on its own MoE shape, and every other value it writes must be the geometry's
        try {
            GgufFile model_gguf(o.native_preset);
            ModelSpec spec;
            std::string err;
            if (!O::read_model_spec(model_gguf, spec, err) || !O::core_geometry_from_spec(spec, g, err)) {
                std::fprintf(stderr, "architec generate: %s: %s\n", o.native_preset.c_str(), err.c_str());
                return 1;
            }
            K = spec.n_expert_used;
            gguf_rope_base = spec.rope_base;
            gguf_rope_type = spec.rope_scaling_type;
            gguf_rope_factor = spec.rope_scaling_factor;
            gguf_rope_orig_ctx = spec.rope_scaling_orig_ctx;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "architec generate: reading the model's expert shape from %s: %s\n",
                         o.native_preset.c_str(), e.what());
            return 1;
        }
    }
    // THE ROPE CONFIGURATION, before session_init builds the table and the graphs capture the kernels
    {
        using RST = kernels_RopeScalingType;
        if (!o.rope_scaling.empty()) {
            // `none` here is the CLI opting out of the model file's keys
            rope_cfg.type = o.rope_scaling == "linear" ? RST::Linear : o.rope_scaling == "yarn" ? RST::YaRN : RST::None;
        } else if (!gguf_rope_type.empty()) {
            if (gguf_rope_type == "linear") rope_cfg.type = RST::Linear;
            else if (gguf_rope_type == "yarn") rope_cfg.type = RST::YaRN;
            else if (gguf_rope_type != "none") {
                std::fprintf(stderr, "architec generate: %s carries rope.scaling.type '%s' - none, linear or yarn only\n",
                             o.native_preset.c_str(), gguf_rope_type.c_str());
                return 2;
            }
        }
        if (o.rope_scale > 0) rope_cfg.factor = o.rope_scale;
        else if (gguf_rope_factor > 1.0) rope_cfg.factor = gguf_rope_factor;
        if (o.rope_freq_base > 0) rope_cfg.freq_base = o.rope_freq_base;
        else if (gguf_rope_base > 1.0) rope_cfg.freq_base = gguf_rope_base;
        if (o.yarn_orig_ctx > 0) rope_cfg.orig_ctx = o.yarn_orig_ctx;
        else if (gguf_rope_orig_ctx >= 1) rope_cfg.orig_ctx = gguf_rope_orig_ctx;
        rope_cfg.freq_scale_in = o.rope_freq_scale;
        rope_cfg.ext_factor = o.yarn_ext_factor >= 0 ? o.yarn_ext_factor : (rope_cfg.type == RST::YaRN ? 1.0 : 0.0);
        rope_cfg.attn_factor = o.yarn_attn_factor;
        rope_cfg.beta_fast = o.yarn_beta_fast;
        rope_cfg.beta_slow = o.yarn_beta_slow;
        if (rope_cfg.type == RST::None) {
            // the trained rotation exactly: the scaling knobs are inert; only the frequency base survives
            const bool knobs = o.rope_scale > 1.0 || o.rope_freq_scale > 0 || o.yarn_ext_factor > 0 ||
                               o.yarn_attn_factor != 1.0;
            const double base = rope_cfg.freq_base;
            rope_cfg = kernels_RopeScaling{};
            rope_cfg.freq_base = base;
            if (knobs)
                std::fprintf(stderr, "architec generate: note: no rope scaling is active (none), so --rope-scale, "
                                     "--rope-freq-scale and the --yarn-* knobs have no effect\n");
        }
        if (const char* why = O::kernels_rope_scaling_invalid(rope_cfg)) {
            std::fprintf(stderr, "architec generate: invalid rope scaling configuration: %s (factor %g, freq_scale %g, "
                                 "base %g, original context %g)\n",
                         why, rope_cfg.factor, rope_cfg.freq_scale(), rope_cfg.freq_base, rope_cfg.orig_ctx);
            return 2;
        }
        O::kernels_rope_scaling_set(rope_cfg);
        if (rope_cfg.type != RST::None) {
            std::fprintf(stderr,
                         "architec generate: rope scaling %s, factor %.6g (freq_scale %.6g, base %.6g, mscale %.6f), "
                         "--max-context %lld against a trained context of %.0f\n",
                         rope_cfg.type == RST::YaRN ? "yarn" : "linear", rope_cfg.factor, rope_cfg.freq_scale(),
                         rope_cfg.freq_base, rope_cfg.mscale(), (long long) o.max_context, rope_cfg.orig_ctx);
            if ((double) o.max_context <= rope_cfg.orig_ctx)
                std::fprintf(stderr, "architec generate: note: the context is within the trained %.0f - no position "
                                     "needs the extension, and the scaling still applies to every angle\n",
                             rope_cfg.orig_ctx);
        }
    }
    // before session_init: every graph captured from here on has the vector's kernels where it applies
    std::string cvec_summary = "0";
    uint64_t cvec_digest = 0;   // a session file is bound to the loaded vector (0: none)
    if (!o.cvec_files.empty()) {
        if (archi_own::rt_ctl::cvec_kill_switched()) {
            std::fprintf(stderr, "architec generate: control vector disabled by kill-switch (ARCHI_CVEC_ENABLE=0 / ARCHI_CVEC_ENABLE=0)\n");
        } else {
            std::string ce;
            if (!O::load_control_vectors(o, g, cvec_summary, cvec_digest, ce)) {
                std::fprintf(stderr, "architec generate: control vector: %s\n", ce.c_str());
                return 2;
            }
        }
    }
    // Wave 5b: the Adaptive Looped Core (--loop-adapter).  Off (no adapter, --loop-mode off, --loop-passes 1, ARCHITEC_DISABLE_LOOP=1): nothing is
    // allocated (0 B) and every verify window takes the stock path.  On: the pre-folded sidecar is uploaded here, once, before any graph is
    // recorded; the verifier then allocates its fixed-size snapshot buffers (init_verifier).
    {
        namespace q4l = archi_own::q4_loop;
        q4l::LoopConfig lcfg;
        std::string le;
        if (!q4l::make_loop_config(o.loop_adapter, o.loop_mode, o.loop_passes, o.loop_tau_p1, o.loop_tau_p2, o.loop_cache_mode, o.loop_prefill,
                                   o.loopcd_omega, o.loopcd_ref, lcfg, le)) {
            std::fprintf(stderr, "architec loop: %s\n", le.c_str());
            return 2;
        }
        if (!o.loop_adapter.empty() && lcfg.is_active()) {
            std::string lerr;
            if (!O::kernels_loop_runtime_init(lcfg, lerr)) {
                std::fprintf(stderr, "architec loop: cannot load %s: %s\n", o.loop_adapter.c_str(), lerr.c_str());
                return 2;
            }
            const q4l::LoopConfig& rc = O::kernels_loop_runtime_config();
            std::fprintf(stderr, "architec loop: loaded %s (mode=%s passes=%d cache=%s prefill=%s tau_p1=%.6f tau_p2=%.6f cd_omega=%.3f vram=%.2f MiB)\n",
                         o.loop_adapter.c_str(), q4l::loop_mode_name(rc.effective_mode()), rc.effective_passes(), q4l::loop_cache_mode_name(rc.cache_mode),
                         q4l::loop_prefill_mode_name(rc.prefill_mode), rc.tau_p1, rc.tau_p2, rc.cd_omega,
                         (double) O::kernels_loop_runtime_weights().arena_bytes / 1048576.0);
            if (rc.cache_mode == q4l::LoopCacheMode::Isolated)
                std::fprintf(stderr, "architec loop: warning: --loop-cache-mode isolated is a diagnostic form this build does not run; the loop keeps the pass-0 state (commit_p1, 1x cache)\n");
            if (rc.prefill_mode == q4l::LoopPrefillMode::Same)
                std::fprintf(stderr, "architec loop: note: prompt prefill runs looped per chunk and commit_p1 preserves the pass-0 anchor KV/GDN state (1x cache)\n");
        } else if (!o.loop_adapter.empty()) {
            std::fprintf(stderr, "architec loop: --loop-adapter %s is not used (%s): the stock path runs, 0 B allocated\n", o.loop_adapter.c_str(),
                         q4l::LoopConfig::loop_disabled() ? "ARCHITEC_DISABLE_LOOP=1" : lcfg.effective_passes() <= 1 ? "one pass" : "--loop-mode off");
        }
    }
    if (o.max_context < (int64_t) o.tokens.size() + o.max_new) {
        std::fprintf(stderr, "architec generate: --max-context %lld cannot hold %zu prompt + %lld new tokens\n",
                     (long long) o.max_context, o.tokens.size(), (long long) o.max_new);
        return 2;
    }

    // the elastic K/V (--kv-grow, see kvg_ensure): one GPU, the whole K/V in VRAM (no streaming), a profiled cache
    // that can give slots up, and every expert in RAM for the CPU to compute the ones it gives up; set before the
    // session and the cache are sized
    {
        const char* ev = archi::env::get("ARCHI_KV_GROW");
        bool remote = false;
        for (const int r : o.expert_cache_remote) remote = remote || r > 0;
        const int want = ev != nullptr && ev[0] != '\0' ? (ev[0] != '0' ? 1 : 0) : o.kv_grow;
        // Default (-1): the device's own virtual-memory page size decides.  The B70 (Level Zero) reports 64 KiB and the
        // expert cache in 2 MiB physical segments ran its prompts 45% slower there (the K/V alone was as fast as
        // before); the RTX 4070 reports 2 MiB and was faster in every measure (DETAILS).
        const bool asked = want > 0 || (want < 0 && O::core_vmm_large_pages());
        const bool on = asked && !multi_gpu && o.kv_resident <= 0 && !o.expert_profile.empty() &&
                        !o.resident_cpu_experts && o.expert_cache != 0 && !remote && O::core_vmm_available() &&
                        // the batch slots carve their own K/V and --vram-elastic's cache is not one VMM range
                        o.batch == 0 && !o.vram_elastic;
        if (want > 0 && !on)
            std::fprintf(stderr, "architec generate: --kv-grow is off (one GPU with virtual memory, a profile, the whole "
                                 "K/V in VRAM, every expert in RAM, no --batch or --vram-elastic)\n");
        const char* iv = archi::env::get("ARCHI_KV_GROW_INIT");
        const long long init = iv != nullptr ? std::strtoll(iv, nullptr, 10) : 0;
        O::core_qsa_set_kv_elastic(on, init > 0 ? init : 16384);
        core_ExpertCache::set_vmm(on);
    }
    void* sbuf = nullptr;
    // a layer split with explicit split points (upstream #216, the carve): every GPU's sessions hold the state of its
    // own layers only ([0, K) here, [lb, le) on a later stage); --layer-split auto and one GPU hold every layer
    const bool carve = multi_gpu && !split_auto && !split_at.empty();
    const int64_t hi0 = carve ? split_at[0] : -1;
    auto stage_lo = [&](size_t i) { return split_at[i]; };
    auto stage_hi = [&](size_t i) { return i + 1 < split_at.size() ? split_at[i + 1] : g.n_layers; };
    if (!O::gpu_alloc_device(&sbuf, O::core_session_bytes(g, o.max_context, K, 0, hi0))) {
        std::fprintf(stderr, "architec generate: session state allocation failed\n");
        return 1;
    }
    core_SessionState ss;
    // All four session calls (`session_capture`, `session_replay`, `session_token` and `session_loop`) were handed
    // `nullptr` (stream 0). `bench/micro/kernel_costs.cu` measures what that costs: EVERY kernel it launches through
    // a wrapper comes back at 28-31 us REGARDLESS OF SIZE, `scale_inplace` on 2,048 floats and `silu_inplace`
    // on 10,240 floats being indistinguishable, which is a fixed per-launch cost and not execution.
    // `bench/micro/graph_node_cost.cu` measures the same kernels on a real stream at 3.63 us ungrapped and
    // 0.805 us inside a graph.  **That is an ~8x penalty on every launch in the engine.**
    gpu_Stream main_stream = O::gpu_stream_create();
    if (!main_stream) {
        std::fprintf(stderr, "architec generate: cannot create the main stream\n");
        return 1;
    }
    void* const main_cs = (void*) main_stream;
    struct MropeSyncGuard {
        void* cs = nullptr;
        bool armed = false;
        ~MropeSyncGuard() { if (armed && cs) (void) O::gpu_stream_sync(cs); }
    } mrope_guard{main_cs, false};
    if (d_mrope != nullptr) {
        if (!O::gpu_copy_async(d_mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t), main_cs)) {
            std::fprintf(stderr, "architec generate: cannot allocate the image position table\n");   // as the synchronous copy said
            return 1;
        }
        mrope_guard.armed = true;   // drains async DMA before mrope_host destruction on any early return
    }
    if (O::core_session_init(g, o.max_context, K, sbuf, ss, 0, hi0) == 0) {
        std::fprintf(stderr, "architec generate: session_init failed\n");
        return 1;
    }
    // The session state starts zeroed for every pack (upstream 853aa46, ec64796): a native pack, and a canonical one
    // whose prompt goes through the batched prompt path, start at position 0 without the put_input that zeroed it,
    // and a reused allocation then held overflow/NaN that saturated the layer stack.  --serve zeroes it per request.
    O::core_session_zero(ss, g, nullptr, main_cs);
    if (!O::gpu_stream_sync(main_cs)) {
        std::fprintf(stderr, "architec generate: zeroing the session state failed\n");
        return 1;
    }
    mrope_guard.armed = false;
    // --serve: the checkpoint at a chat's turn boundary, which the next request of the chat resumes from, goes into
    // this pinned buffer as one batch of copies, and into its RAM vectors after the reply: the copies one by one into
    // pageable memory (~118 MB of running state) took 48-58 ms of every follow-up's wait on the RTX 4070's PCIe 4.0 x4.
    // Pinned host memory, not VRAM: 118 MB of the expert cache is 68 of the RTX 4070's 3,419 slots, which costs its
    // decode more.  ARCHI_CKPT_STAGE=0: the copies to RAM as before.
    void* ckpt_staging = nullptr;
    gpu_Stream ckpt_stream = nullptr;
    if (o.serve && o.prompt_cache > 0 && split_devs.empty()) {
        const char* v = archi::env::get("ARCHI_CKPT_STAGE");
        const size_t bytes = O::core_conversation_checkpoint_staged_bytes(ss, g);
        if ((v == nullptr || std::strtol(v, nullptr, 10) != 0) && bytes > 0) {
            ckpt_stream = O::gpu_stream_create();
            if (ckpt_stream == nullptr || !O::gpu_alloc_host(&ckpt_staging, bytes))
                ckpt_staging = nullptr;   // the copies to RAM as without it
        }
    }
    if (g.n_qsa_layers() > 0 && ss.qsa_states[ss.qsa_primary()].kv_mode == 1)
        std::fprintf(stderr, "architec generate: KV streaming: %lld of %lld cells per QSA layer in VRAM, the K/V in "
                             "%.2f GiB of pinned RAM\n", (long long) ss.qsa_states[ss.qsa_primary()].n_slots * 4,
                     (long long) o.max_context, (double) O::core_qsa_kv_host_bytes() / 1073741824.0);

    // ---- **THE HALF-LEVEL DUMP HAS TO BE ARMED BEFORE `session_capture`, AND THE LADDER MUST NOT BE.**  The
    // half copies are issued from inside `block_layer_pre`/`block_layer_post`, so they are only ever enqueued
    // while a graph is being CAPTURED - arming `ss.block.dump` afterwards would produce a file of zeros that
    // reads exactly like a wrong answer.  The ladder is the opposite: `session_loop` enqueues it per token on
    // the replay stream, so it must be armed after capture to stay out of the graph.
    const uint64_t half_stride = (uint64_t) 2 * g.n_embd + (uint64_t) 2 * g.hc +
                                 (uint64_t) g.n_head * g.head_dim +
                                 (uint64_t) 5 * g.n_head_kv * g.head_dim + 8;
    DumpFile half_dump_file;
    std::FILE* half_dump = nullptr;
    float* half_stage = nullptr;
    if (!o.dump_halves.empty()) {
        half_dump_file.reset(std::fopen(o.dump_halves.c_str(), "wb"));
        half_dump = half_dump_file.get();
        if (half_dump == nullptr) {
            std::fprintf(stderr, "architec generate: cannot write %s\n", o.dump_halves.c_str());
            return 1;
        }
        const size_t n = (size_t) g.n_layers * (size_t) half_stride;
        if (!O::gpu_alloc_host((void**) &half_stage, n * sizeof(float))) {
            std::fprintf(stderr, "architec generate: cannot pin the half-dump staging buffer\n");
            return 1;
        }
        ss.block.dump = half_stage;
    }

    core_Doorbell db;
    if (O::core_doorbell_init(g, K, db) == 0) {
        std::fprintf(stderr, "architec generate: doorbell_init failed\n");
        return 1;
    }
    ss.db = &db;

    // ================================ THE PLE ================================
    //
    // **ITS ABSENCE IS WHY GATE C1 FAILED** (LEDGER L123): layer 1 carries six `blk.1.ple_*` tensors, the whole
    // module was built and parity-tested, and nothing called it.  Everything below is construction - the table
    // is a mapping of the ORIGINAL second GGUF shard, the six weights are already loaded in the arena, and the
    // three buffers are the only allocation.
    kernels_PleTable ple_table;
    std::vector<float> ple_emb_host((size_t) O::kernels_NG_N_EMBD);
    float* ple_emb_dev = nullptr;
    float* ple_scratch = nullptr;
    if (!o.ple_gguf.empty()) {
        kernels_PleIoOptions pio;
        pio.mode = o.ple_io == "mmap" || o.ple_io == "ram" ? kernels_PleIo::Mmap : kernels_PleIo::Direct;
        pio.lock = o.ple_io == "ram";   // upstream 12fd16c / 9ec069b
        const auto tpl = Clock::now();
        pio.max_inflight = (uint32_t) o.ple_inflight;
        pio.cache_rows = (uint64_t) o.ple_row_cache;
        pio.io_thread = !o.ple_sync_submit;
        // Keep the SSD awake while rows are asked for (PleReader::set_keepalive, upstream e128d6d): some SSDs stall
        // the first reads 50-150 ms after ~250 ms without a command.  ARCHI_SSD_KEEPALIVE = ms without a read
        // before one page is read anyway (default 100, 0 = off), ARCHI_SSD_KEEPALIVE_WINDOW = seconds after the
        // last row request that this goes on (default 60).
        {
            const char* ka = archi::env::get("ARCHI_SSD_KEEPALIVE");
            const char* kw = archi::env::get("ARCHI_SSD_KEEPALIVE_WINDOW");
            pio.keepalive_ms = ka != nullptr && *ka ? std::clamp(std::strtod(ka, nullptr), 0.0, 10000.0) : 100.0;
            pio.keepalive_window_s = kw != nullptr && *kw ? std::clamp(std::strtod(kw, nullptr), 1.0, 86400.0) : 60.0;
            if (pio.mode != kernels_PleIo::Direct || !pio.io_thread) pio.keepalive_ms = 0;
        }
        // Wave 3b (Q4): the PLE hash constants (qwen4exp.ple.layer_multipliers / head_vocab_sizes / head_offsets) live in the MODEL
        // shard's metadata (shard 0, ...-00001-of-0000N.gguf), not in the table shard o.ple_gguf names.  Read them from shard 0 and
        // inject them BEFORE open(): set_consts survives close()/open() (the reopen below), and a table shard that carries its own
        // keys still wins at open().  No keys at all: the artifact defaults; some but not all, or inconsistent ones: stop.
        if (!o.native_preset.empty()) {
            try {
                std::string meta_path = o.native_preset;
                try {
                    const auto shards0 = O::gguf_split_paths(o.native_preset);
                    if (!shards0.empty()) meta_path = shards0.front();
                } catch (const std::exception&) {
                    meta_path = o.native_preset;   // not a split name: the file itself is shard 0
                }
                GgufFile ple_meta(meta_path);
                archi::kernels::q4::PleConsts ple_c{};
                std::string ple_err;
                bool ple_from_meta = false;
                if (!archi::kernels::q4::ple_consts_from_gguf(ple_meta, archi::kernels::q4::PLE_TABLE_ROWS, ple_c, ple_err,
                                                              &ple_from_meta)) {
                    std::fprintf(stderr, "architec generate: PLE hash constants (%s): %s\n", meta_path.c_str(), ple_err.c_str());
                    return 1;
                }
                if (ple_from_meta) {
                    if (!ple_table.set_consts(ple_c, &ple_err)) {
                        std::fprintf(stderr, "architec generate: PLE hash constants (%s): %s\n", meta_path.c_str(), ple_err.c_str());
                        return 1;
                    }
                    std::fprintf(stderr, "architec generate: PLE hash constants read from %s\n", meta_path.c_str());
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "architec generate: PLE hash constants: cannot read %s: %s\n", o.native_preset.c_str(), e.what());
                return 1;
            }
        }
        if (!ple_table.open(o.ple_gguf, err, pio)) {
            std::fprintf(stderr, "architec generate: %s\n", err.c_str());
            return 1;
        }
        // Recommend, never force: when the default direct reads measure slow, say so.  The switch to the mapped reads
        // (40-100x faster on some DRAM-less NVMe drives) is made only with ARCHI_PLE_AUTO_MMAP=1 (upstream #2040: the
        // 15K rows/s bar is NVMe-calibrated, a SATA SSD tops out at 10-14K with direct's 16 reads in flight, and mapped
        // reads were 7x slower there); an explicit --ple-io direct is kept and only warned about.
        const char* ple_probe_env = archi::env::get("ARCHI_PLE_PROBE");
        const bool force_ple_probe = ple_probe_env != nullptr && ple_probe_env[0] == '1';
        if (pio.mode == kernels_PleIo::Direct && (ple_probe_env == nullptr || force_ple_probe)) {
            constexpr double kSlowRowsPerS = 15000.0;   // ~60 MB/s of 4 KiB pages; a healthy NVMe is >100k
            const auto pol_rps = archi_own::b70_startup::ple_probe_policy(O::gpu_device_name(0), force_ple_probe);
            const double rps = pol_rps.has_value() ? *pol_rps : O::ple_direct_rows_per_s(ple_table);
            if (pol_rps.has_value())
                std::fprintf(stderr, "architec: b70_startup_policy: PLE direct read probe -> %.0f rows/s [bench skipped]\n", rps);
            else if (rps >= kSlowRowsPerS)
                std::fprintf(stderr, "architec generate: PLE direct read probe: %.0f rows/s (fine)\n", rps);
            static const bool auto_mmap = [] {
                const char* v = archi::env::get("ARCHI_PLE_AUTO_MMAP");
                return v != nullptr && std::strtol(v, nullptr, 10) == 1;
            }();
            if (rps > 0 && rps < kSlowRowsPerS) {
                if (!o.ple_io_explicit && auto_mmap) {
                    std::fprintf(stderr, "architec generate: --ple-io direct measures slow here (%.0f rows/s, about %.0f MB/s of "
                                         "random 4 KiB reads): using --ple-io mmap instead (the OS file cache holds the pages; "
                                         "--ple-io direct forces the old mode, --ple-io ram keeps the table in RAM)\n",
                                 rps, rps * 4096.0 / 1e6);
                    ple_table.close();
                    pio.mode = kernels_PleIo::Mmap;
                    pio.keepalive_ms = 0;
                    if (!ple_table.open(o.ple_gguf, err, pio)) {
                        std::fprintf(stderr, "architec generate: %s\n", err.c_str());
                        return 1;
                    }
                } else {
                    std::fprintf(stderr, "architec generate: WARNING: --ple-io direct measures slow here (%.0f rows/s, about %.0f "
                                         "MB/s of random 4 KiB reads): a prompt can spend minutes reading layer 1 and trip the "
                                         "stall watchdog (#1425, #1629). --ple-io mmap was 40-100x faster on some DRAM-less "
                                         "NVMe drives but 7x slower on a SATA SSD (#2040), so it is not chosen for you; "
                                         "--ple-io ram needs the RAM for the table%s\n", rps, rps * 4096.0 / 1e6,
                                 o.ple_io_explicit ? "" : " (kept direct: pass --ple-io mmap or --ple-io ram to change it; in a "
                                                          "config file's \"args\" they are two entries: \"--ple-io\", "
                                                          "\"mmap\")");
                }
            }
        }
#if !defined(_WIN32)
        if (pio.mode == kernels_PleIo::Direct) {
            // upstream #605: --ple-io direct's random reads (up to --ple-inflight at once) are for SSDs; a rotational
            // disk can take longer than the stall watchdog's 60 s for one prompt chunk's rows.  Recommended, not
            // forced.  (WSL's virtual disk says rotational: not there.)
            std::string dev;
            if (!O::platform_under_wsl() && O::on_rotational_disk(o.ple_gguf, dev) == 1)
                std::fprintf(stderr, "architec generate: WARNING: the n-gram table (%s) is on a rotational disk (%s): "
                                     "--ple-io direct reads it at random and can stall a prompt for minutes (#605). "
                                     "--ple-io ram (it then needs RAM for the table) or the model on an SSD is "
                                     "recommended\n", o.ple_gguf.c_str(), dev.c_str());
        }
#endif
        if (pio.lock)
            std::fprintf(stderr, "architec generate: PLE table %s (--ple-io ram) in %.1f s\n",
                         ple_table.locked() ? "locked in RAM" : "loaded (not locked)",
                         std::chrono::duration<double>(Clock::now() - tpl).count());
        std::fprintf(stderr, "architec generate: PLE table format %s\n", ple_table.format());
        if (pio.keepalive_ms > 0)
            std::fprintf(stderr, "architec generate: the SSD is kept awake while rows are read: one page of the table after "
                                 "%.0f ms without a read, until %.0f s after the last request "
                                 "(ARCHI_SSD_KEEPALIVE=0 turns it off)\n", pio.keepalive_ms, pio.keepalive_window_s);
        const core_WeightRef* wk = wt.find("blk.1.ple_key.weight");
        const core_WeightRef* wv = wt.find("blk.1.ple_value.weight");
        const core_WeightRef* wnk = wt.find("blk.1.ple_norm_key.weight");
        const core_WeightRef* wnq = wt.find("blk.1.ple_norm_query.weight");
        const core_WeightRef* wnc = wt.find("blk.1.ple_norm_conv.weight");
        const core_WeightRef* wc = wt.find("blk.1.ple_conv1d.weight");
        if (!wk || !wv || !wnk || !wnq || !wnc || !wc) {
            std::fprintf(stderr, "architec generate: the pack has no blk.1.ple_* tensors, so the PLE cannot be "
                                 "wired - and running without it is a DIFFERENT MODEL (LEDGER L123)\n");
            return 1;
        }
        // The conv1d kernel reads F16, so this cast is a claim about the pack's storage.  A checkpoint that keeps
        // the tensor F32 (Q8_0, UD-Q4_K_XL) would hand the kernel the low halves of the f32 words - not an error,
        // a plausible wrong layer-1 routing.  tools/iq_pack.py narrows it (index kind 3); a pack that did not is
        // refused here (upstream bede5ca, #255).  F16 is index kind 5 or 3 (F16InF32) in a native pack and kind 0
        // (verbatim 2-byte F16) in the canonical Q2_0 pack; BF16 (kind 4) has the same size and is not F16.
        const bool conv_f16 = wc->kind == core_WeightKind::F16InF32 ||
                              (wc->kind == core_WeightKind::Verbatim && wc->code_bits == 0);
        if (!conv_f16 || wc->bytes != (uint64_t) wc->elements * 2) {
            std::fprintf(stderr, "architec generate: blk.1.ple_conv1d.weight is not stored as F16 (pack index kind %d, "
                                 "%llu B for %lld values); the PLE conv1d kernel reads F16 - repack with "
                                 "tools/iq_pack.py\n",
                         (int) wc->kind, (unsigned long long) wc->bytes, (long long) wc->elements);
            return 1;
        }
        // `ple_key` is S2 and the loader has already widened its scales to f32, so the two planes are located
        // by the sizes the `WeightRef` records rather than re-derived - the same rule `plane_ptrs` follows.
        if (!wk->quantized()) {
            // plan v0.3 P6: the IQ model files' BF16 key (the pack's extra.bin, raw BF16)
            ss.ple.w.key_bf16 = (const uint16_t*) wk->data;
        } else if (wk->data != nullptr) {
            ss.ple.w.key_codes = (const uint8_t*) wk->data;
            ss.ple.w.key_scales = (const float*) ((const uint8_t*) wk->data + wk->codes_bytes);
        }
        if (o.native_ple_key && wk->quantized()) {
            // the types kernels::ple takes: Q2_0 (42), IQ3_XXS (18), IQ4_XS (23), Q8_0 (8: Unsloth's UD-IQ4_XS; its
            // aligned row layout once loaded)
            if (!wk->native_data || (wk->native_type != 42 && wk->native_type != 18 && wk->native_type != 23 &&
                                     wk->native_type != 8 && wk->native_type != O::kernels_kNativeQ8Rows) ||
                !wk->native_q8_1) {
                std::fprintf(stderr, "architec generate: native PLE key is absent or incompatible\n");
                return 1;
            }
            ss.ple.w.key_native_data = wk->native_data;
            ss.ple.w.key_native_type = wk->native_type;
            ss.ple.w.key_native_q8_1 = wk->native_q8_1;
        }
        ss.ple.w.value_bf16 = (const uint16_t*) wv->data;
        ss.ple.w.norm_key = (const float*) wnk->data;
        ss.ple.w.norm_query = (const float*) wnq->data;
        ss.ple.w.norm_conv = (const float*) wnc->data;
        ss.ple.w.conv1d_f16 = (const uint16_t*) wc->data;
        ss.ple.consts = O::kernels_ple_artifact_consts();
        if (o.ple_delay_us > 0) ple_table.set_injected_delay_us(o.ple_delay_us);
        ss.ple.table = &ple_table;
        ss.ple.token = &ss.ple_token;
        ss.ple.prev = ss.ple_prev;
        ss.ple.hist = ss.ple_hist;
        ss.ple.emb_host = ple_emb_host.data();
        if (!O::gpu_alloc_device((void**) &ple_emb_dev, (size_t) O::kernels_NG_N_EMBD * 4) ||
            !O::gpu_alloc_device((void**) &ple_scratch, O::core_ple_run_scratch_bytes())) {
            std::fprintf(stderr, "architec generate: the PLE buffers failed\n");
            return 1;
        }
        ss.ple.emb_dev = ple_emb_dev;
        ss.ple.scratch = ple_scratch;
        if (!ss.ple.ready()) {
            std::fprintf(stderr, "architec generate: the PLE run is not ready after construction\n");
            return 1;
        }
        std::fprintf(stderr, "architec generate: PLE on, table %llu rows of %s\n",
                     (unsigned long long) ple_table.rows(), o.ple_gguf.c_str());
    } else {
        std::fprintf(stderr,
                     "architec generate: PLE OFF by explicit --no-ple diagnostic request.\n"
                     "  The tokens below are NOT this model's; this is only useful for A/B measurement.\n");
    }
    O::mem_mark("the session (KV, GDN state, PLE history)");
    startup_chrono.mark("session");

    float* d_parts = nullptr;
    if (!O::gpu_alloc_device(&d_parts, (size_t) K * g.n_embd * 4) ||
        !O::gpu_memset(d_parts, 0, (size_t) K * g.n_embd * 4)) {
        std::fprintf(stderr, "architec generate: the parts buffer failed\n");
        return 1;
    }

    core_Verifier::set_commit_async(true);   // see Verifier::set_commit_async
    // ---- layer split across GPUs: each later stage's own copy of the dense weights, its session and (the last) the
    // head, made on its device before the host arena is mapped
    std::vector<std::unique_ptr<GpuStage>> stages;
    for (size_t i = 0; multi_gpu && i < split_devs.size(); ++i) {
        stages.push_back(std::make_unique<GpuStage>());
        GpuStage& st = *stages.back();
        st.dev = split_devs[i];
        const bool last = i + 1 == split_devs.size();
        double free_gib = 0;
        if (!core_RemoteExperts::preflight(st.dev, free_gib, err)) {
            std::fprintf(stderr, "architec generate: %s\n", err.c_str());
            return 1;
        }
        const core_OnDevice on(st.dev);
        std::set<std::string> skip_s = skip;
        uint64_t pool_s = pool_bytes;
        if (stage_trim) {
            const int64_t lb = split_at[i], le = i + 1 < split_at.size() ? split_at[i + 1] : g.n_layers;
            skip_s = skip_base;
            add_foreign(lb, le, skip_s, false);
            core_NativeDense::set_layer_range((int) lb, (int) le);
            if (!core_WeightTable::pool_bytes(o.pack, pool_s, err, &skip_s)) {
                std::fprintf(stderr, "architec generate: %s\n", err.c_str());
                return 1;
            }
            std::fprintf(stderr,
                         "architec generate: layer split: CUDA%d loads the dense weights of layers %lld-%lld only\n",
                         st.dev, (long long) lb, (long long) le - 1);
        }
        void* arena_s = nullptr;
        if (!O::gpu_alloc_device(&arena_s, pool_s) ||
            !st.wt.load(o.pack, arena_s, pool_s, err, skip_s.empty() ? nullptr : &skip_s)) {
            std::fprintf(stderr, "architec generate: layer split, CUDA%d weights: %s\n", st.dev,
                         err.empty() ? "the weight arena does not fit" : err.c_str());
            return 1;
        }
        if (!o.native_dense_gguf.empty() && !st.dense.load(o.native_dense_gguf, st.wt, err, o.native_ple_key)) {
            std::fprintf(stderr, "architec generate: layer split, CUDA%d native dense projections: %s\n", st.dev,
                         err.c_str());
            return 1;
        }
        void* sbuf_s = nullptr;
        const int64_t slo = carve ? stage_lo(i) : 0, shi = carve ? stage_hi(i) : -1;
        const bool session_ok =
            O::gpu_alloc_device(&sbuf_s, O::core_session_bytes(g, o.max_context, K, slo, shi)) &&
            O::core_session_init(g, o.max_context, K, sbuf_s, st.ss, slo, shi) != 0;
        if (session_ok) st.stream = O::gpu_stream_create();
        if (session_ok && st.stream) st.adapt_stream = O::gpu_stream_create();
        if (!session_ok || !st.stream || !st.adapt_stream || !O::gpu_event_create(&st.adapt_ev)) {
            std::fprintf(stderr, "architec generate: layer split, CUDA%d: the session state failed\n", st.dev);
            return 1;
        }
        const core_WeightRef* wo_s = st.wt.find("output.weight");
        if (wo_s == nullptr ||
            (last && !o.native_head_gguf.empty() && !st.head.load(o.native_head_gguf, g.n_embd, wo_s->ne1, err))) {
            std::fprintf(stderr, "architec generate: layer split, CUDA%d head: %s%s\n", st.dev,
                         wo_s == nullptr ? "output.weight is missing" : err.c_str(),
                         wo_s == nullptr ? "" : O::vram_free_note().c_str());
            return 1;
        }
        // a control vector (the speed projection): its tables on this device too - the stage's layers apply it here
        if (!O::kernels_cvec_replicate(err)) {
            std::fprintf(stderr, "architec generate: layer split, CUDA%d: %s\n", st.dev, err.c_str());
            return 1;
        }
        // --vision: this device's image-position table (the identity until a picture request), read by every rope
        // kernel its stage runs - set before any of its graphs is captured
        if (o.vision) {
            if (!O::gpu_alloc_device(&st.mrope, mrope_host.size() * sizeof(int32_t)) ||
                !O::gpu_copy(st.mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t))) {
                std::fprintf(stderr, "architec generate: layer split, CUDA%d: the image position table failed\n", st.dev);
                return 1;
            }
            O::kernels_mrope_table_set(st.mrope);
        }
        // its own PCIe share of the missed experts (the same rule as CUDA0's above: its link is probed)
        st.pcie_frac = o.pcie_frac;
        if (!pcie_given && native_pack) {
            std::string bursts;
            const double bw = O::probe_pcie_h2d_gbps(&bursts);
            if (bw > 0.0) st.pcie_frac = O::pcie_frac_for_gbps(bw, 0.55);
            std::fprintf(stderr, "architec generate: layer split: CUDA%d PCIe probe %.1f GB/s (best of %s) -> pcie_frac "
                                 "%.2f\n", st.dev, bw, bursts.c_str(), st.pcie_frac);
        }
        size_t fb = 0, tb = 0;
        O::gpu_mem_info(&fb, &tb);
        std::fprintf(stderr, "architec generate: layer split: CUDA%d holds its weights, session%s; %.2f GiB free\n",
                     st.dev, last ? " and head" : "", (double) fb / 1073741824.0);
    }
    GpuStage* const last_st = stages.empty() ? nullptr : stages.back().get();
    auto batch_mtp_serial = [] {   // ARCHI_BATCH_MTP_SERIAL=1: --batch-mtp keeps its serial windows (batch_groups.hpp)
        const char* v = archi::env::get("ARCHI_BATCH_MTP_SERIAL");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    };

    // --batch (upstream PR #559, #465): o.batch more sessions carved like the main one, one per slot of the batch
    // windows.  Before the expert cache is sized, so `--expert-cache auto` leaves them room.  A count the engine
    // cannot run is a warning and fewer slots or none, never a refusal.
    // --batch-mtp (upstream 8cfb3fd7 / c8c79b17, opt-in there; the default here with --batch and --mtp): a slot also
    // verifies one MTP proposal per window, its text the same as without (greedy, 4 slots of 200 tokens: identical to
    // the solo runs on the B70 and the RTX 4070).  4 slots, aggregate: B70 87.4 / 86.8 -> 90.6 / 90.6 tok/s, RTX 4070
    // 45.2 / 44.0 -> 44.6 / 43.8 (the run-to-run spread); 49 MiB a slot.  --no-batch-mtp / ARCHI_BATCH_MTP=0: off.
    // When it was asked for and cannot run it is said and left off (plain batching still starts).
    int want_batch_mtp = o.batch_mtp;
    if (const char* v = archi::env::get("ARCHI_BATCH_MTP"); v != nullptr && v[0] != '\0') want_batch_mtp = v[0] != '0' ? 1 : 0;
    bool batch_mtp = want_batch_mtp != 0;
    if (batch_mtp) {
        // a layer split (upstream 48f2c47d): the slots' drafters live on the LAST stage's GPU, where the solo drafter,
        // the head and the final residual rows are, and the windows carry two rows a slot through every stage.  Not
        // with pipelined slot groups given on the command line (the default groups give way to it: below), and not
        // run with helper expert caches on a layer split (upstream f90bec6f)
        // upstream a0116b27 (#2038): the default groups no longer give way to --batch-mtp (four streams on two GPUs ran
        // 25-30% faster pipelined than in the serial MTP windows); ARCHI_BATCH_MTP_SERIAL=1 or --batch-groups 1 keeps
        // the serial windows with the slots' drafts
        auto groups_given = [&] {
            program_batch_groups_Input bin;
            bin.set = o.batch_groups_set;
            bin.auto_given = o.batch_groups_auto;
            bin.given = o.batch_groups;
            bin.batch = o.batch_auto ? archi_own::q4_vram::kDefaultAutoMaxBatch : o.batch;   // Wave 3c: auto is resolved later
            bin.later_stages = (int) stages.size();
            bin.batch_mtp = true;
            bin.mtp_serial = batch_mtp_serial();
            return O::program_batch_groups_resolve(bin);
        };
        // Wave 3c: --batch auto has o.batch == 0 here; its slot count is resolved (plan_batch_admission) before the slot sessions
        const char* why = (o.batch < 2 && !o.batch_auto) ? "it needs --batch 2 or more" : o.mtp.empty() ? "it needs --mtp"
                        : o.spec < 2 ? "it needs --spec T (T >= 2)"
                        : split_same ? "it needs each stage of a layer split on its own GPU"
                        : !stages.empty() && groups_given().groups > 1
                            ? (groups_given().mtp_dropped
                                   ? "a layer split with --batch pipelines the slots in groups by default and the "
                                     "pipelined groups run no slot drafts (4 streams on 2 GPUs: 25-30% faster than the "
                                     "serial MTP windows); --batch-groups 1 or ARCHI_BATCH_MTP_SERIAL=1 keeps --batch-mtp "
                                     "with serial windows"
                                   : "it does not combine with --batch-groups (pipelined slot groups) yet")
                        : !stages.empty() && o.expert_cache_remote[0] > 0
                            ? "it is not run with helper expert caches on a layer split"
                        : !o.serve ? "it needs --serve" : nullptr;
        if (why != nullptr) {
            if (want_batch_mtp > 0) std::fprintf(stderr, "architec generate: WARNING: --batch-mtp is off: %s\n", why);
            batch_mtp = false;
        }
    }
    // Allocate the MTP weights before registering the large host arena with both CUDA contexts.
    core_MtpDrafter mtp;
    std::vector<std::unique_ptr<core_MtpDrafter>> slot_mtp;   // --batch-mtp: one a slot
    // the draft layer is the canonical model's MTP head (512 experts) even when the target is pruned, so it always sees
    // the canonical geometry; `static` because MtpDrafter keeps a reference (the batch slots' draft K/V copies too)
    static const core_ModelGeometry draft_geometry{};
    if (!o.mtp.empty()) {
        if (o.spec < 2) {
            std::fprintf(stderr, "architec generate: --mtp is ignored without --spec T (T >= 2)\n");
            o.mtp.clear();
            batch_mtp = false;
        }
        if (!o.mtp.empty()) mtp.set_prompt_len((int64_t) o.tokens.size());
        mtp.set_hnorm_per_stream(o.mtp_hnorm_stream);   // --mtp-hnorm stream (opt-in), before any capture
        if (!o.draft_vocab.empty()) {
            core_MtpDrafter::set_draft_vocab_override(o.draft_vocab);
        }
        // with a layer split across GPUs the drafter reads the last stage's residual: it lives on that device
        const core_OnDevice on_mtp(last_st ? last_st->dev : -1);
        // --pipeline-windows 2: 8 rows (the chain runs on past the window in flight: its drafts, its bonus token and
        // the next window's drafts), and the round/step graphs carry the forcing kernel
        const int mtp_t = o.pipeline_windows >= 2 ? O::kernels_kVerifyMaxT : o.spec;
        if (o.pipeline_windows >= 2) mtp.set_force_capture(true);
        mtp.set_staging_view(sview.slab, sview.slab_bytes, pool_ev_u64.empty() ? nullptr : pool_ev_u64.data(),
                             pool_ev_u64.size());
        // Wave 4a: continuous VRAM budget control.  The drafter is housed only when the budget covers it AND leaves the Expert Cache
        // its minimum; otherwise this run goes without MTP (no crash, one warning).  A budget of 0 is the whole free VRAM.
        const int64_t pre_budget_mib = archi_own::q4_vram::resolve_vram_budget_mib_env(o.vram_budget_mib);
        if (!o.mtp.empty() && archi_own::mtp_adaptive_q4::is_gguf_path(o.mtp)) {
            size_t cur_free_b = 0, cur_total_b = 0;
            O::gpu_mem_info(&cur_free_b, &cur_total_b);
            const uint64_t mtp_est = archi_own::q4_vram::estimate_mtp_vram_bytes(o.mtp_window, o.kv == "int8" || o.kv == "k8v4", mtp_t);
            const auto adm = archi_own::q4_vram::plan_mtp_admission(pre_budget_mib, (uint64_t) start_free_b, (uint64_t) cur_free_b, mtp_est);
            if (!adm.admit) {
                std::fprintf(stderr, "architec generate: WARNING: MTP is off for this run: %s (the drafter needs about %llu MiB, the cache "
                                     "budget would keep %llu MiB)\n", adm.reason, (unsigned long long) (adm.mtp_est_bytes >> 20),
                             (unsigned long long) (adm.remaining_cache_bytes >> 20));
                o.mtp.clear();
                batch_mtp = false;   // Wave 3c: no drafter, so no per-slot drafters either (was a latent Wave 4a gap)
            }
        }
        const bool mtp_failed = !o.mtp.empty() && !startup_paused([&] { return mtp.load(o.mtp, draft_geometry, last_st ? last_st->ss : ss, mtp_t, err, o.mtp_window); });
        mtp.set_staging_view(nullptr, 0, nullptr, 0);
        if (mtp_failed) {
            if (mtp_auto_detected || pre_budget_mib > 0) {
                // an auto-selected drafter (or one under a VRAM budget) is an optimization: run without it
                std::fprintf(stderr, "architec generate: WARNING: the MTP drafter did not load (%s)%s; continuing without MTP\n", err.c_str(),
                             O::vram_free_note().c_str());
                err.clear();
                o.mtp.clear();
                batch_mtp = false;
            } else {
                std::fprintf(stderr, "architec generate: %s%s\n", err.c_str(), O::vram_free_note().c_str());
                return 1;
            }
        }
    }
    startup_chrono.mark("mtp_load");
    // THE HEAD BEFORE THE CACHE, AND BEFORE THE ARENA.  The expert cache takes what is free minus the reserve, so
    // everything allocated after it comes out of the reserve.  The native head (~0.5 GB with IQ3_S) was loaded after
    // it and ate most of the 700 MiB: 128K IQ3_S ended with 30 MiB free, the driver paged, and a request stalled for
    // good at its first verify window.  Loaded first, the cache is sized around it.  #620: and before the expert
    // arena registers tens of GiB of host pages, like the drafter above (on Windows the driver then refused the
    // head's allocation with GiBs free).
    const core_WeightRef* wo = wt.find("output.weight");
    if (wo == nullptr) { std::fprintf(stderr, "architec generate: output.weight is missing\n"); return 1; }
    const int64_t n_vocab = wo->ne1;
    core_NativeHead native_head;
    if (!o.native_head_gguf.empty() && !multi_gpu) {   // a layer split's head is on its last stage
        const auto head_t0 = std::chrono::steady_clock::now();
        native_head.set_staging_view(sview.slab, sview.slab_bytes, pool_ev_u64.empty() ? nullptr : pool_ev_u64.data(),
                                     pool_ev_u64.size());
        const bool head_ok = startup_paused([&] { return native_head.load(o.native_head_gguf, g.n_embd, n_vocab, err); });
        native_head.set_staging_view(nullptr, 0, nullptr, 0);
        if (!head_ok) {
            std::fprintf(stderr, "architec generate: %s%s\n", err.c_str(), O::vram_free_note().c_str());
            return 1;
        }
        std::fprintf(stderr, "architec generate: experimental native Q5_K head, %llu bytes, in %.1f s\n",
                     (unsigned long long) native_head.weight_bytes(),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - head_t0).count());
    }
    std::vector<float> logits((size_t) n_vocab);
    O::mem_mark("the native head");
    startup_chrono.mark("head_load");
    float* d_logits = nullptr;
    if (!O::gpu_alloc_device(&d_logits, (size_t) n_vocab * 4)) {
        std::fprintf(stderr, "architec generate: the logits buffer failed%s\n", O::vram_free_note().c_str());
        return 1;
    }
    // Wave 3c: --batch auto / --batch N against the VRAM budget, BEFORE any slot session is carved.  Every expert stays
    // resident: only the VRAM left beside the full Expert Cache, the batch graphs / WDDM reserve and the safety reserve pays
    // for slots, so a 10 / 12 / 16 GB card falls back to one slot without giving up a single cache slot.
    if (o.batch_auto && !o.serve) {
        std::fprintf(stderr, "architec generate: --batch is off: it needs --serve\n");
        o.batch_auto = false;
    }
    if (o.serve && (o.batch_auto || o.batch >= 2)) {
        size_t cur_free_b = 0, cur_total_b = 0;
        O::gpu_mem_info(&cur_free_b, &cur_total_b);
        const int64_t batch_budget_mib = archi_own::q4_vram::resolve_vram_budget_mib_env(o.vram_budget_mib);
        // all experts of the pack (experts.bin), else the canonical 2 MiB blob a layer and expert
        uint64_t total_expert_bytes = (uint64_t) g.n_layers * (uint64_t) g.n_expert * (2048ull * 1024ull);
        {
            const auto& elay = O::kernels_cpu_expert_layout();
            if (elay.total > 0 && elay.n_layers == g.n_layers) {
                total_expert_bytes = elay.total;
            } else if (elay.native && elay.n_layers == g.n_layers && (int64_t) elay.bytes.size() >= g.n_layers) {
                total_expert_bytes = 0;
                for (int64_t l = 0; l < g.n_layers; ++l) total_expert_bytes += elay.blob_bytes(l) * (uint64_t) g.n_expert;
            }
        }
        const bool kv_int8 = o.kv == "int8" || o.kv == "k8v4";
        const uint64_t slot_session_bytes = O::core_session_bytes(g, o.max_context, K, 0, hi0);
        const uint64_t slot_mtp_bytes = archi_own::q4_vram::estimate_slot_mtp_vram_bytes(o.mtp_window, kv_int8, o.spec);
        const uint64_t mtp_bind_bytes = !o.mtp.empty() ? mtp.bind_bytes((uint64_t) native_head.row_bytes(), n_vocab) : 0ull;
        const auto plan = archi_own::q4_vram::plan_batch_admission(
            batch_budget_mib, (uint64_t) start_free_b, (uint64_t) cur_free_b, total_expert_bytes, slot_session_bytes,
            slot_mtp_bytes, mtp_bind_bytes, o.batch, o.batch_auto, batch_mtp, O::kernels_kVerifyMaxT);
        if (plan.admitted_slots >= 2) {
            std::fprintf(stderr, "architec generate: --batch %s: admitted %d slots (max fit %d; %llu MiB surplus beside the full "
                                 "Expert Cache, %llu MiB a slot%s; %s)\n",
                         o.batch_auto ? "auto" : std::to_string(o.batch).c_str(), plan.admitted_slots, plan.max_fit_slots,
                         (unsigned long long) (plan.surplus_bytes >> 20), (unsigned long long) (plan.per_slot_bytes >> 20),
                         batch_mtp ? ", with its drafter" : "", plan.reason);
            o.batch = plan.admitted_slots;
        } else {
            std::fprintf(stderr, "architec generate: WARNING: --batch is off (%s): falling back to 1-slot mode (%llu MiB surplus "
                                 "beside the full Expert Cache, %llu MiB needed a slot)\n",
                         plan.reason, (unsigned long long) (plan.surplus_bytes >> 20),
                         (unsigned long long) (plan.per_slot_bytes >> 20));
            o.batch = 0;
            batch_mtp = false;
        }
        o.batch_auto = false;
    }
    std::vector<std::unique_ptr<core_SessionState>> bslot_ss;
    std::vector<void*> bslot_buf;
    // --batch: the slots given back from the last, down to `keep` (none below two): their drafters, their sessions and
    // the later stages' ones.  The sessions take what VRAM they can before the slots' drafters and the expert cache,
    // and what those then lack is given back here, so that the start goes on with the slots this GPU holds beside them
    // (a user's --batch 32 took all of a 24 GB card, and the start stopped at slot 27's drafter).  `beside`: what they
    // left no room for, said when `say`.
    const int batch_asked = o.batch;
    auto drop_slots = [&](int keep, const char* beside, bool say) {
        if (keep < 2) keep = 0;
        O::gpu_stream_sync(main_cs);
        while ((int) slot_mtp.size() > keep) slot_mtp.pop_back();
        while ((int) bslot_ss.size() > keep) {
            O::gpu_free(bslot_buf.back());
            bslot_buf.pop_back();
            bslot_ss.pop_back();
        }
        for (auto& stp : stages) {
            const core_OnDevice on(stp->dev);
            O::gpu_stream_sync(stp->stream);
            while ((int) stp->bslots.size() > keep) {
                O::gpu_free(stp->bslot_buf.back());
                stp->bslot_buf.pop_back();
                stp->bslots.pop_back();
            }
        }
        o.batch = keep;
        if (keep == 0) batch_mtp = false;
        if (o.batch_groups > 1 && (keep == 0 || keep % o.batch_groups != 0)) o.batch_groups = 1;
        if (!say) return;
        if (keep > 0)
            std::fprintf(stderr, "architec generate: --batch %d: %d slots run - more leave %s no VRAM on this GPU "
                                 "(fewer requests at once: the config's \"parallel\", --batch)\n", batch_asked, keep,
                         beside);
        else
            std::fprintf(stderr, "architec generate: --batch is off: two slots leave %s no VRAM on this GPU\n", beside);
    };
    if (o.batch != 0) {
        const char* why = !o.serve ? "it needs --serve"
                        : o.batch < 2 ? "it needs at least 2 slots"
                        : nullptr;
        if (o.batch > O::kernels_kVerifyMaxT && !batch_mtp) {   // --batch-mtp: the slots rotate through the windows
            std::fprintf(stderr, "architec generate: --batch %d: a window holds %d rows, so %d slots\n", o.batch,
                         O::kernels_kVerifyMaxT, O::kernels_kVerifyMaxT);
            o.batch = O::kernels_kVerifyMaxT;
        }
        if (why != nullptr) {
            std::fprintf(stderr, "architec generate: --batch is off: %s\n", why);
            o.batch = 0;
        }
        const uint64_t bytes = O::core_session_bytes(g, o.max_context, K, 0, hi0);
        for (int b = 0; b < o.batch; ++b) {
            auto u = std::make_unique<core_SessionState>();
            void* buf = nullptr;
            if (!O::gpu_alloc_device(&buf, bytes) ||
                O::core_session_init(g, o.max_context, K, buf, *u, 0, hi0) == 0) {
                if (buf) O::gpu_free(buf);
                std::fprintf(stderr, "architec generate: --batch: slot %d's session does not fit (%.2f GiB each)\n", b,
                             (double) bytes / 1073741824.0);
                break;
            }
            O::core_session_zero(*u, g, nullptr, main_cs);
            bslot_ss.push_back(std::move(u));
            bslot_buf.push_back(buf);
        }
        // a layer split: every later GPU keeps the slots' state of its own layers in sessions of its own (one GPU in
        // two stages shares them: --split-device 0); as many slots as every GPU holds
        for (auto& stp : stages) {
            GpuStage& st = *stp;
            const core_OnDevice on(st.dev);
            // carved like the stage's own session (its layer range)
            const uint64_t sbytes = O::core_session_bytes(g, o.max_context, K, st.ss.layer_lo, st.ss.layer_hi);
            while (st.bslots.size() < bslot_ss.size()) {
                auto u = std::make_unique<core_SessionState>();
                void* buf = nullptr;
                if (!O::gpu_alloc_device(&buf, sbytes) ||
                    O::core_session_init(g, o.max_context, K, buf, *u, st.ss.layer_lo, st.ss.layer_hi) == 0) {
                    if (buf) O::gpu_free(buf);
                    std::fprintf(stderr, "architec generate: --batch: CUDA%d holds %zu slot sessions\n", st.dev,
                                 st.bslots.size());
                    break;
                }
                O::core_session_zero(*u, g, nullptr, st.stream);
                st.bslots.push_back(std::move(u));
                st.bslot_buf.push_back(buf);
            }
            while (bslot_ss.size() > st.bslots.size()) {
                O::gpu_free(bslot_buf.back());
                bslot_buf.pop_back();
                bslot_ss.pop_back();
            }
        }
        for (auto& stp : stages)
            while (stp->bslots.size() > bslot_ss.size()) {
                const core_OnDevice on(stp->dev);
                O::gpu_free(stp->bslot_buf.back());
                stp->bslot_buf.pop_back();
                stp->bslots.pop_back();
            }
        if (o.batch > 0 && bslot_ss.size() < 2) {
            std::fprintf(stderr, "architec generate: --batch is off: not two slot sessions fit\n");
            for (void* b : bslot_buf) O::gpu_free(b);
            bslot_ss.clear();
            bslot_buf.clear();
        }
        o.batch = (int) bslot_ss.size();
        if (o.batch < 2) batch_mtp = false;   // Wave 3c: no slots, no slot drafters (batch_mtp and o.batch stay consistent)
        // --batch-groups (upstream 1bf6344c, ca001df5, cb6c549c, b5d52031): a number, or auto - the most groups, at
        // most one per GPU of the layer split, that divide the slots, so every card is busy (upstream, 4 x R9700, 8
        // clients: 90 tok/s in one group, 136 in 2, 166 in 4); auto is the default for a layer split with 2 or more
        // slots, and that default no longer gives way to --batch-mtp (upstream a0116b27: --batch-mtp is off there, as
        // the pipelined groups run no drafts; ARCHI_BATCH_MTP_SERIAL=1 keeps it in one serial group).
        // Resolved here, with the slots that fit, so INFO batch_groups says what the serve loop runs.  It also gives
        // way to --adapt-async 1 when asked for (upstream b5d52031): the default (-1, on where it applies) does not,
        // and the asynchronous tier is then off beside the pipelined groups.
        if (o.batch > 0) {
            program_batch_groups_Input bin;
            bin.set = o.batch_groups_set;
            bin.auto_given = o.batch_groups_auto;
            bin.given = o.batch_groups;
            bin.batch = o.batch;
            bin.later_stages = (int) stages.size();
            bin.batch_mtp = batch_mtp;
            bin.mtp_serial = batch_mtp_serial();
            bin.adapt_async = o.adapt_async == 1;
            {   // upstream f680a80d8: two NVIDIA cards run --batch faster in one serial group (2x A4000, aggregate tok/s
                // +12..18% at 2 to 8 slots); every GPU of the split on CUDA, as upstream's NVIDIA build.  Unmeasured
                // here (no machine with two NVIDIA cards).  ARCHI_BATCH_GROUPS_NV_SERIAL=0 keeps the pipeline
                const char* nv = archi::env::get("ARCHI_BATCH_GROUPS_NV_SERIAL");
                bool all_cuda = O::core_device_info(O::core_current_device()).backend == "CUDA";
                for (const auto& st : stages) all_cuda = all_cuda && O::core_device_info(st->dev).backend == "CUDA";
                bin.nv_serial_faster = all_cuda && (nv == nullptr || nv[0] != '0');
            }
            const auto r = O::program_batch_groups_resolve(bin);
            if (r.from_auto) {
                o.batch_groups = r.groups;
                if (r.serial == program_batch_groups_Serial::TwoCardsSerialFaster)
                    std::fprintf(stderr, "architec generate: --batch-groups auto: 1 group of %d slots - %s; --batch-groups "
                                         "%d asks for the pipelined groups\n", o.batch,
                                 O::program_batch_groups_serial_what(r.serial), r.would_be);
                else if (r.serial != program_batch_groups_Serial::None)
                    std::fprintf(stderr, "architec generate: --batch-groups auto: 1 group of %d slots - %s does not run "
                                         "in pipelined groups; --batch-groups %d would pipeline them and turn it off\n",
                                 o.batch, O::program_batch_groups_serial_what(r.serial), r.would_be);
                else
                    std::fprintf(stderr, "architec generate: --batch-groups auto: %d group%s of %d slot%s\n", r.groups,
                                 r.groups == 1 ? "" : "s", o.batch / r.groups, o.batch / r.groups == 1 ? "" : "s");
            }
            if (o.batch_groups > 1 && (stages.empty() || o.batch % o.batch_groups != 0)) {
                std::fprintf(stderr, "architec generate: --batch-groups %d is off: it needs a layer split over GPUs of "
                                     "their own and to divide --batch %d\n", o.batch_groups, o.batch);
                o.batch_groups = 1;
            }
        }
        if (o.batch > 0) {
            O::gpu_stream_sync(main_cs);
            size_t fb = 0, tb = 0;
            O::gpu_mem_info(&fb, &tb);
            std::fprintf(stderr, "architec generate: --batch: %d slot sessions (%.2f GiB each); %.2f GiB free\n", o.batch,
                         (double) bytes / 1073741824.0, (double) fb / 1073741824.0);
        }
    }

    if (batch_mtp && !o.mtp.empty()) {
        const core_OnDevice on_mtp(last_st ? last_st->dev : -1);
        for (int b = 0; b < o.batch; ++b) {   // --batch-mtp: a drafter per slot, on the main one's weights
            auto d = std::make_unique<core_MtpDrafter>();
            d->set_hnorm_per_stream(o.mtp_hnorm_stream);
            // where the solo drafter is (the guard above), carved from the slot's session on that GPU: the last
            // stage's with a layer split
            core_SessionState& slot_ss = last_st ? *last_st->bslots[(size_t) b] : *bslot_ss[(size_t) b];
            if (!d->load(o.mtp, draft_geometry, slot_ss, o.spec, err, o.mtp_window, &mtp)) {
                // the slot sessions took what VRAM they could: this slot and the ones after it are given back
                std::fprintf(stderr, "architec generate: --batch: slot %d's drafter does not fit (%s)%s\n", b,
                             err.c_str(), O::vram_free_note().c_str());
                drop_slots(b, "their drafters", true);
                break;
            }
            // Wave 3c: up to spec-1 proposals a window; batch_step lowers it with the number of active slots
            // (batch_sched_q4::plan_slot_draft_budget) before each draft
            d->set_max_drafts(std::max(1, o.spec - 1));
            slot_mtp.push_back(std::move(d));
        }
    }
    // Create the additional contexts after MTP has secured CUDA0 memory, but
    // before the host arena maps its expert pages into their address spaces.
    for (int r = 1; r < 3; ++r) if (o.expert_cache_remote[(size_t) r] > 0) {
        double free_gib = 0;
        if (!core_RemoteExperts::preflight(remote_dev[r], free_gib, err)) {
            std::fprintf(stderr, "architec generate: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "architec generate: CUDA%d context ready, %.2f GiB free before expert arena registration\n",
                     remote_dev[r], free_gib);
    }

    if (!preload_started) {
        const bool final_loop = O::kernels_loop_runtime_config().is_active();
        const bool final_cvec = (cvec_summary != "0");
        auto scfg = build_selective_spirv_cfg(final_loop, final_cvec);
        if (native_head.loaded() && native_head.type() >= 0) scfg.add_type_code(native_head.type());
        if (native_embed.type() >= 0) scfg.add_type_code(native_embed.type());
        if (native_dense.hc_q8_chosen()) scfg.use_q8_0_rows = true;
        archi_own::q4_selective_spirv::set_active_config(scfg);
    }
    return archi_own::xcache_init_driver_b70::run_xcache_init<O>(std::tie(startup_chrono, o, pcie_given, split_at, split_devs, split_same, multi_gpu, remote_dev, kPipeWindowMib, kPipeSnapMib, kWindowMib, kv_rot, rope_cfg, err, startup_prefetcher, native_pack, meta_prescan, start_free_b, defer_preload, start_preload, blas_bytes, native_embed, skip, arena, startup_pool, sview, pool_ev_u64, arena_src, same_view_pf, xcache_preloader, arena_early_opened, same_view_started, wt, native_dense, d_mrope, mrope_host, g, K, cvec_summary, cvec_digest, sbuf, ss, main_stream, main_cs, ckpt_staging, ckpt_stream, half_stride, half_dump_file, half_dump, half_stage, db, ple_table, d_parts, stages, last_st, batch_mtp, mtp, slot_mtp, draft_geometry, n_vocab, native_head, logits, d_logits, bslot_ss, batch_asked, drop_slots), tail_);
}

}  // namespace archi_own::startup_init_driver_b70
