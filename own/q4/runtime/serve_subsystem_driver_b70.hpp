// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/runtime/serve_subsystem_driver_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/serve_subsystem_driver_b70.hpp - ArcHitecture Phase 7-8 (Track B1): full --serve mode subsystem
// orchestration (Verifier & pipeline setup, conversation cache & disk checkpoints, --adapt-async, --vram-elastic,
// --batch / --batch-groups schedulers, ServeLoopDriver dispatch). Header-only C++20, zero strata/ or sycl/ dependency.
#pragma once

#include <algorithm>
#include "../../runtime/env_b70.hpp"
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "../../runtime/adapt_tier_b70.hpp"
#include "../../runtime/batch_scheduler_b70.hpp"
#include "batch_scheduler_q4.hpp"   // Wave 3c: dynamic multi-draft windows (select_rows_q4, decide_keep_multi)
#include "cli_options_b70.hpp"
#include "../../runtime/conv_checkpoint_b70.hpp"
#include "lang_guard_b70.hpp"
#include "runtime_control_b70.hpp"
#include "../memory/q4_uma_direct_loader.hpp"
#include "q4_ephemeral_q4.hpp"
#include "q4_uma_policy_q4.hpp"
#include "../../runtime/eviction_guard_b70.hpp"
#include "../../runtime/serve_loop_b70.hpp"
#include "serve_protocol_b70.hpp"
#include "mtp_adaptive_q4.hpp"
#include "serve_request_driver_b70.hpp"
#include "serve_session_io_b70.hpp"
#include "../../runtime/watchdog_b70.hpp"

namespace archi_own::serve_subsystem_driver_b70 {

using Clock = std::chrono::steady_clock;
using archi_own::serve_loop_b70::JobThread;
using archi_own::serve_loop_b70::ShortReadCost;
using archi_own::watchdog_b70::file_tier_activity;

template <class O, class B>
inline int run_serve_mode(B& b) {
    using Options = typename O::OptionsT;
    using Drive = typename O::DriveT;
    using SplitDrive = typename O::SplitDriveT;
    using GpuStage = typename O::GpuStage;
    using ImgKey = typename O::ImgKey;
    using ConvCheckpoint = typename O::ConvCheckpoint;
    using ConvStateSizes = typename O::ConvStateSizes;
    using SwapHome = typename O::SwapHome;
    using MemSample = typename O::MemSample;
    [[maybe_unused]] auto& g_archi_skipped_rounds = O::get_archi_skipped_rounds();
    [[maybe_unused]] auto& g_pl_diag = O::get_pl_diag();
    [[maybe_unused]] auto& g_req_vram_free_mib = O::get_req_vram_free_mib();
    [[maybe_unused]] static constexpr auto* drive_pool_multi = O::call_drive_pool_multi;
    [[maybe_unused]] static constexpr auto* drive_pool_split = O::call_drive_pool_split;
    [[maybe_unused]] static constexpr auto* pl_diag_print = O::call_pl_diag_print;
    [[maybe_unused]] static constexpr auto ram_note = [](auto&&... a) -> decltype(auto) { return O::call_ram_note(std::forward<decltype(a)>(a)...); };
    [[maybe_unused]] static constexpr auto parse_i64_list = [](auto&&... a) -> decltype(auto) { return O::call_parse_i64_list(std::forward<decltype(a)>(a)...); };
    [[maybe_unused]] static constexpr auto stage_text = [](auto&&... a) -> decltype(auto) { return O::call_stage_text(std::forward<decltype(a)>(a)...); };
    [[maybe_unused]] static constexpr auto vram_free_note = [](auto&&... a) -> decltype(auto) { return O::call_vram_free_note(std::forward<decltype(a)>(a)...); };
    [[maybe_unused]] static constexpr auto refill_blocking = [](auto&&... a) -> decltype(auto) { return O::call_refill_blocking(std::forward<decltype(a)>(a)...); };
    [[maybe_unused]] static constexpr auto pipe_dbg_env = [](auto&&... a) -> decltype(auto) { return O::call_pipe_dbg_env(std::forward<decltype(a)>(a)...); };
    [[maybe_unused]] static constexpr auto helper_holds = [](auto&&... a) -> decltype(auto) { return O::call_helper_holds(std::forward<decltype(a)>(a)...); };
    [[maybe_unused]] static constexpr auto resident_stage_swaps = [](auto&&... a) -> decltype(auto) { return O::call_resident_stage_swaps(std::forward<decltype(a)>(a)...); };
    [[maybe_unused]] static constexpr auto blob_to_copy = [](auto&&... a) -> decltype(auto) { return O::call_blob_to_copy(std::forward<decltype(a)>(a)...); };
    [[maybe_unused]] static constexpr auto chain_tail = [](auto&&... a) -> decltype(auto) { return O::call_chain_tail(std::forward<decltype(a)>(a)...); };
    [[maybe_unused]] static constexpr auto extra_sources_reset = [](auto&&... a) -> decltype(auto) { return O::call_extra_sources_reset(std::forward<decltype(a)>(a)...); };
    [[maybe_unused]] static constexpr auto extra_sources_append = [](auto&&... a) -> decltype(auto) { return O::call_extra_sources_append(std::forward<decltype(a)>(a)...); };
    [[maybe_unused]] static constexpr auto mem_sample = [](auto&&... a) -> decltype(auto) { return O::call_mem_sample(std::forward<decltype(a)>(a)...); };
    [[maybe_unused]] static constexpr auto stall_report = [](auto&&... a) -> decltype(auto) { return O::call_stall_report(std::forward<decltype(a)>(a)...); };
    [[maybe_unused]] static constexpr auto adapt_nowait = [](auto&&... a) -> decltype(auto) { return O::call_adapt_nowait(std::forward<decltype(a)>(a)...); };
    [[maybe_unused]] static constexpr auto adapt_lag = [](auto&&... a) -> decltype(auto) { return O::call_adapt_lag(std::forward<decltype(a)>(a)...); };
    [[maybe_unused]] static constexpr auto adapt_device_table_lags = [](auto&&... a) -> decltype(auto) { return O::call_adapt_device_table_lags(std::forward<decltype(a)>(a)...); };
    [[maybe_unused]] static constexpr auto adapt_cuts_windows = [](auto&&... a) -> decltype(auto) { return O::call_adapt_cuts_windows(std::forward<decltype(a)>(a)...); };
    [[maybe_unused]] static constexpr auto mem_mark = [](auto&&... a) -> decltype(auto) { return O::call_mem_mark(std::forward<decltype(a)>(a)...); };
    [[maybe_unused]] static constexpr auto fnv1a = [](auto&&... a) -> decltype(auto) { return O::call_fnv1a(std::forward<decltype(a)>(a)...); };
    [[maybe_unused]] static constexpr auto conv_state_sizes = [](auto&&... a) -> decltype(auto) { return O::call_conv_state_sizes(std::forward<decltype(a)>(a)...); };
    [[maybe_unused]] static constexpr auto checkpoint_restore = [](auto&&... a) -> decltype(auto) { return O::call_checkpoint_restore(std::forward<decltype(a)>(a)...); };
    [[maybe_unused]] static constexpr auto checkpoint_save = [](auto&&... a) -> decltype(auto) { return O::call_checkpoint_save(std::forward<decltype(a)>(a)...); };
    [[maybe_unused]] static constexpr auto attach_prompt_helper = [](auto&&... a) -> decltype(auto) { return O::call_attach_prompt_helper(std::forward<decltype(a)>(a)...); };
    [[maybe_unused]] static constexpr auto setup_pcie_split = [](auto&&... a) -> decltype(auto) { return O::call_setup_pcie_split(std::forward<decltype(a)>(a)...); };
    [[maybe_unused]] static constexpr auto pcie_move_if_pays = [](auto&&... a) -> decltype(auto) { return O::call_pcie_move_if_pays(std::forward<decltype(a)>(a)...); };
    [[maybe_unused]] static constexpr auto auto_adapt_period = [](auto&&... a) -> decltype(auto) { return O::call_auto_adapt_period(std::forward<decltype(a)>(a)...); };
    [[maybe_unused]] static constexpr auto seed_usage_from_prompt = [](auto&&... a) -> decltype(auto) { return O::call_seed_usage_from_prompt(std::forward<decltype(a)>(a)...); };
    [[maybe_unused]] static constexpr auto cpu_share_default_ok = [](auto&&... a) -> decltype(auto) { return O::call_cpu_share_default_ok(std::forward<decltype(a)>(a)...); };
    [[maybe_unused]] static constexpr auto route_stop_signals = [](auto&&... a) -> decltype(auto) { return O::call_route_stop_signals(std::forward<decltype(a)>(a)...); };

    auto& K = b.K; (void) K;
    auto& arena = b.arena; (void) arena;
    auto& arena_src = b.arena_src; (void) arena_src;
    auto& auto_cache = b.auto_cache; (void) auto_cache;
    auto& batch_mtp = b.batch_mtp; (void) batch_mtp;
    auto& ckpt_staging = b.ckpt_staging; (void) ckpt_staging;
    auto& ckpt_stream = b.ckpt_stream; (void) ckpt_stream;
    auto& cvec_digest = b.cvec_digest; (void) cvec_digest;
    auto& cvec_summary = b.cvec_summary; (void) cvec_summary;
    auto& d_mrope = b.d_mrope; (void) d_mrope;
    auto& d_res = b.d_res; (void) d_res;
    auto& draft_geometry = b.draft_geometry; (void) draft_geometry;
    auto& drive = b.drive; (void) drive;
    auto& err = b.err; (void) err;
    auto& fill_tmp = b.fill_tmp; (void) fill_tmp;
    auto& g = b.g; (void) g;
    auto& gdn_snapshot_bytes = b.gdn_snapshot_bytes; (void) gdn_snapshot_bytes;
    auto& graph_hits = b.graph_hits; (void) graph_hits;
    auto& host_res = b.host_res; (void) host_res;
    auto& kv_rot = b.kv_rot; (void) kv_rot;
    auto& kvg = b.kvg; (void) kvg;
    auto& kvg_ensure = b.kvg_ensure; (void) kvg_ensure;
    auto& kvg_start = b.kvg_start; (void) kvg_start;
    auto& kvg_trim = b.kvg_trim; (void) kvg_trim;
    auto& lend_bytes = b.lend_bytes; (void) lend_bytes;
    auto& lend_bytes_of = b.lend_bytes_of; (void) lend_bytes_of;
    auto& lend_pct = b.lend_pct; (void) lend_pct;
    auto& lend_slots = b.lend_slots; (void) lend_slots;
    auto& lend_slots_of = b.lend_slots_of; (void) lend_slots_of;
    auto& lend_stages = b.lend_stages; (void) lend_stages;
    auto& logits = b.logits; (void) logits;
    auto& main_cs = b.main_cs; (void) main_cs;
    auto& main_stream = b.main_stream; (void) main_stream;
    auto& mrope_host = b.mrope_host; (void) mrope_host;
    auto& mtp = b.mtp; (void) mtp;
    auto& multi_gpu = b.multi_gpu; (void) multi_gpu;
    auto& n_vocab = b.n_vocab; (void) n_vocab;
    auto& native_dense = b.native_dense; (void) native_dense;
    auto& native_embed = b.native_embed; (void) native_embed;
    auto& native_head = b.native_head; (void) native_head;
    auto& o = b.o; (void) o;
    auto& pcie_given = b.pcie_given; (void) pcie_given;
    auto& plan_lend = b.plan_lend; (void) plan_lend;
    auto& pool = b.pool; (void) pool;
    auto& pool1 = b.pool1; (void) pool1;
    auto& pool_fn = b.pool_fn; (void) pool_fn;
    auto& produced = b.produced; (void) produced;
    auto& profile = b.profile; (void) profile;
    auto& remote_experts = b.remote_experts; (void) remote_experts;
    auto& reserve_adapted = b.reserve_adapted; (void) reserve_adapted;
    auto& rope_cfg = b.rope_cfg; (void) rope_cfg;
    auto& routing = b.routing; (void) routing;
    auto& skip = b.skip; (void) skip;
    auto& split_at = b.split_at; (void) split_at;
    auto& split_devs = b.split_devs; (void) split_devs;
    auto& split_same = b.split_same; (void) split_same;
    auto& src = b.src; (void) src;
    auto& srcp = b.srcp; (void) srcp;
    auto& ss = b.ss; (void) ss;
    auto& stage_of = b.stage_of; (void) stage_of;
    auto& stages = b.stages; (void) stages;
    auto& startup_chrono = b.startup_chrono; (void) startup_chrono;
    auto& startup_prefetcher = b.startup_prefetcher; (void) startup_prefetcher;
    auto& thits = b.thits; (void) thits;
    auto& tok = b.tok; (void) tok;
    auto& wt = b.wt; (void) wt;
    auto& xcache = b.xcache; (void) xcache;
    auto& last_st = b.last_st; (void) last_st;
    auto& slot_mtp = b.slot_mtp; (void) slot_mtp;
    auto& bslot_ss = b.bslot_ss; (void) bslot_ss;
    auto& profile_loaded = b.profile_loaded; (void) profile_loaded;
        if (o.spec < 2 || o.prefill_chunk <= 0 ||
            (graph_hits && (thits.d_res == nullptr || host_res.empty()))) {
            std::fprintf(stderr, "architec serve: needs --spec T and --prefill CHUNK (and a fillable "
                                 "--expert-cache; the graphed hit path additionally needs --expert-profile P)\n");
            return 2;
        }
        // --mtp is optional (upstream 3216d271): without it the drafts come from the suffix / prompt-lookup drafter
        // only, or one token a round, and every token is still verified; the draft layer's VRAM goes to the expert
        // cache.  The parked and saved conversations carry the draft layer's K/V, so they are off without it.
        const bool use_mtp = !o.mtp.empty();
        if (!use_mtp && ((o.prompt_cache > 0 && o.conversation_cache_mib > 0) || !o.conversation_save.empty())) {
            std::fprintf(stderr, "architec serve: without --mtp the conversation cache's parked conversations and "
                                 "--conversation-save are off (a parked conversation carries the draft layer's K/V)\n");
            o.conversation_save.clear();
        }
        // ARCHI_PREFILL_HELPER_SOURCE (opt-in): the prompt path may take a blob a helper's VRAM cache already
        // holds from that cache instead of reading the files again.  The helpers are idle while a prompt is read
        // (the serve path is serial: no batch slots), so the copy needs no ordering against their kernel streams.
        // Default off: the prompt path's source is srcp, exactly as before.
        std::vector<typename O::RemoteExpertsT*> prefill_helpers;
        prefill_helpers.reserve((size_t) drive.d.remote_count);
        for (int r = 0; r < drive.d.remote_count; ++r) prefill_helpers.push_back(drive.d.remote[r]);
        std::unique_ptr<typename O::RemotePrefillSourceT> prefill_helper_src;
        typename O::ExpertSourceT* prefill_src = srcp;
        uint64_t helper_blobs_before = 0, helper_bytes_before = 0;
        if (const char* hv = archi::env::get("ARCHI_PREFILL_HELPER_SOURCE"); hv != nullptr && std::strtol(hv, nullptr, 10) != 0 &&
            srcp != nullptr && !multi_gpu && stages.empty() && o.batch <= 0 && !prefill_helpers.empty()) {
            prefill_helper_src = std::make_unique<typename O::RemotePrefillSourceT>(*srcp, prefill_helpers);
            prefill_src = prefill_helper_src.get();
            std::fprintf(stderr, "architec serve: the prompt path reads the experts a helper cache holds from that "
                                 "cache (ARCHI_PREFILL_HELPER_SOURCE)\n");
        }
        // Wave 6 Stage S1-2: on UMA zero-copy slab, route uncached prefill experts through FILE_FLAG_NO_BUFFERING
        // (thread-local lock-free direct I/O) instead of MapViewOfFile, eliminating 4+ GiB OS page-cache WS bloat.
        struct UmaDirectPrefillSource final : public O::ExpertSourceT {
            std::string path;
            const decltype(O::expert_layout())& lay;
            UmaDirectPrefillSource(std::string p, const decltype(O::expert_layout())& l) : path(std::move(p)), lay(l) {}
            const uint8_t* blob(int64_t, int64_t) override { return nullptr; }
            bool pinned(int64_t, int64_t) const override { return false; }
            bool transient(int64_t, int64_t) const override { return true; }
            bool copy_blob(int64_t layer, int64_t expert, uint8_t* dst) override {
                return archi_own::q4_uma_io::DirectColdReader::read_at_tls(
                    path, lay.blob_offset(layer, expert), (size_t) lay.blob_bytes(layer), dst);
            }
        };
        std::unique_ptr<UmaDirectPrefillSource> uma_prefill_src;
        if (prefill_src == &arena_src && !multi_gpu && stages.empty() && !arena_src.arena_file_path().empty() &&
            archi_own::q4_uma::uma_direct_cold_enabled(O::device_info(0).integrated)) {
            uma_prefill_src = std::make_unique<UmaDirectPrefillSource>(arena_src.arena_file_path(), O::expert_layout());
            prefill_src = uma_prefill_src.get();
            std::fprintf(stderr, "architec serve: uma_policy: direct unbuffered prefill source ON (0 MapViewOfFile WS bloat)\n");
        }
        typename O::PrefillT sp;
        void* borrow = nullptr;
        uint64_t borrow_bytes = 0;
        int32_t lend_first = -1;          // the first slot the prompt path may borrow (its largest chunk)
        int32_t lend_first_now = -1;      // where its buffers are laid out now
        // a cache too small to lend the prompt path its buffers would make it allocate them on top - on a card the
        // cache already filled to its reserve, that is the over-subscription the auto sizing avoids - so the
        // prompt chunk is halved until its buffers fit in the lendable slots (a smaller chunk only reads slower)
        if (!o.no_prefill_borrow && d_res != nullptr) {
            // upstream #448: a small card in a layer split caps every stage's chunk (an RTX 3080's 512-slot cache held
            // a 32 GB card's split to 512 tokens: prompts 6.2x slower, decode the same).  Named when it bites: each
            // later stage that cannot lend the chunk CUDA0 alone would read in.  Planned first, so the plan that
            // counts (its ring) is the last one made.
            int64_t alone = 0;
            if (!stages.empty()) {
                int64_t c = o.prefill_chunk;
                lend_stages = false;
                if (plan_lend(c) > 0) alone = c;
                lend_stages = true;
            }
            int64_t chunk = o.prefill_chunk;
            if (const int64_t k = plan_lend(chunk); k > 0) {
                if (o.prefill_auto)
                    std::fprintf(stderr, "architec serve: prompt chunk auto: %lld tokens%s\n", (long long) chunk,
                                 O::prefill_group_cap() ? " (the int8 group scratch holds one group's rows)" : "");
                else if (chunk != o.prefill_chunk)
                    std::fprintf(stderr, "architec serve: prompt chunk %lld -> %lld tokens so its buffers fit in the "
                                         "expert cache\n", (long long) o.prefill_chunk, (long long) chunk);
                o.prefill_chunk = chunk;
                lend_first = (int32_t) (xcache.slots() - k);
                lend_first_now = lend_first;
                borrow = xcache.device_slot(lend_first);
                borrow_bytes = xcache.last_piece_first() > 0
                                   ? (uint64_t) (xcache.bytes() - xcache.bytes_of(lend_first))
                                   : xcache.slot_offsets()
                                         ? (uint64_t) (xcache.bytes() - (int64_t) xcache.slot_offsets()[lend_first])
                                         : (uint64_t) k * (uint64_t) O::expert_layout().max_blob;
                for (const auto& st : stages) {
                    if (alone <= chunk) break;
                    const int64_t kb = lend_slots_of(st->cache, st->ss, st->dev, alone);
                    const int64_t ns = st->cache.slots();
                    if (kb + 128 <= ns && (!o.prefill_auto || kb * 100 <= lend_pct() * ns)) continue;
                    const std::string pct =
                        o.prefill_auto ? ", and lend at most " + std::to_string(lend_pct()) + "%" : "";
                    std::fprintf(stderr, "architec serve: WARNING: prompt chunk %lld tokens, not %lld: CUDA%d (%s) has "
                                         "%lld expert-cache slots, and a %lld-token chunk borrows %lld of them (it "
                                         "must keep 128%s) - prompts read slower than on CUDA0 alone (upstream "
                                         "#448)\n",
                                 (long long) chunk, (long long) alone, st->dev,
                                 O::device_info(st->dev).name.c_str(), (long long) st->cache.slots(),
                                 (long long) alone, (long long) kb, pct.c_str());
                }
            } else if (o.prefill_auto) {
                o.prefill_chunk = 1024;   // nothing lendable: small buffers of its own
            }
        } else if (o.prefill_auto && d_res == nullptr) {
            o.prefill_chunk = 1024;       // #85: no expert cache at all (a full 8 GB card): small buffers of its own
        }
        if (borrow != nullptr)
            std::fprintf(stderr, "architec serve: the prompt path borrows %lld cache slots (%.2f GiB)\n",
                         (long long) (xcache.slots() - lend_first), (double) borrow_bytes / 1073741824.0);
        else
            std::fprintf(stderr, "architec serve: the prompt path allocates its own buffers (too few cache slots to borrow)\n");
        // layer split across GPUs: a prompt path per stage, each handing its chunk's rows to the next; with CUDA0's
        // loan each borrows the chunk's buffers from the end of its own GPU's cache (plan_lend chose a chunk they fit)
        std::vector<int32_t> st_lend_first(stages.size(), -1), st_lend_first_now(stages.size(), -1);
        for (size_t i = 0; i < stages.size(); ++i) {
            GpuStage& st = *stages[i];
            st.sp.set_stage(st.lb, i + 1 < stages.size() ? st.le : -1, i + 1 < stages.size() ? &stages[i + 1]->sp : nullptr);
            void* st_borrow = nullptr;
            uint64_t st_borrow_bytes = 0;
            if (lend_first >= 0) {
                const int64_t k = lend_slots_of(st.cache, st.ss, st.dev, o.prefill_chunk);
                st_lend_first[i] = st_lend_first_now[i] = (int32_t) (st.cache.slots() - k);
                st_borrow = st.cache.device_slot(st_lend_first[i]);
                st_borrow_bytes = lend_bytes_of(st.cache, st_lend_first[i]);
                std::fprintf(stderr, "architec serve: layer split, CUDA%d: the prompt path borrows %lld cache slots "
                                     "(%.2f GiB)\n", st.dev, (long long) k, (double) st_borrow_bytes / 1073741824.0);
            }
            const typename O::OnDeviceT on(st.dev);
            if (!st.sp.init(st.wt, g, st.ss, srcp, &st.cache, host_res.data(), o.prefill_chunk, (void*) st.stream, err,
                            st_borrow, st_borrow_bytes)) {
                std::fprintf(stderr, "architec serve: layer split, CUDA%d prompt path: %s\n", st.dev, err.c_str());
                return 1;
            }
        }
        if (multi_gpu) sp.set_stage(0, split_at[0], &stages[0]->sp);
        // the pool is idle while a prompt is read unless batch slots decode between its parts
        if (!multi_gpu && o.batch <= 0 && !o.no_pool && cpu_share_default_ok(g, xcache, srcp == &src ? &src : nullptr))
            sp.set_cpu_pool(&pool);
        mem_mark("before the prompt path init");
        if (!sp.init(wt, g, ss, prefill_src, &xcache, host_res.data(), o.prefill_chunk, main_cs, err, borrow, borrow_bytes)) {
            std::fprintf(stderr, "architec serve: %s\n", err.c_str());
            if (err.find("fit") != std::string::npos)   // #85: say what frees VRAM
                std::fprintf(stderr, "architec serve: the GPU has too little free VRAM for the prompt path: turn images "
                                     "off (setup: --vision no), close other programs using the GPU, use a shorter "
                                     "context, or read prompts in smaller chunks (--prefill 512)\n");
            return 1;
        }
        if (drive.d.remote_count > 0 && o.batch <= 0 && !multi_gpu) attach_prompt_helper(sp, *drive.d.remote[0], "serve");
        mem_mark("the head and the prompt path");
        startup_chrono.mark("prefill_init");
        kvg_start(borrow != nullptr ? (int64_t) lend_first : xcache.slots());
        // the penalty-history buffer: one row per verify-window row (`penalty_rows`), each the last
        // `penalty_last_n` tokens that row's pick follows, -1 padded in front.  Allocated once at the cap for
        // the widest window; a request without penalties gets a null buffer and takes the byte-for-byte
        // neutral path (no upload, no buffer handed to the sampler).
        constexpr int kPenaltyWindowCap = 4096;
        constexpr size_t kHistSlots = (size_t) kPenaltyWindowCap * (size_t) O::kVerifyMaxT;
        int32_t* d_hist = nullptr;
        std::vector<int32_t> hist_stage(kHistSlots, -1);
        const int hist_dev = last_st ? last_st->dev : -1;   // with the head: the last stage's device
        if (const typename O::OnDeviceT on_h(hist_dev); !O::gpu_alloc_device(&d_hist, kHistSlots * sizeof(int32_t))) {
            std::fprintf(stderr, "architec serve: the penalty-history allocation failed\n");
            return 1;
        }
        // Phase 26 (R3/R2): lazy 64-byte mapped runtime control block (0 B allocated while OFF) + bias group registry
        archi_own::lang_guard::BiasGroupRegistry bias_registry;
        archi_own::rt_ctl::RuntimeControlState* h_rt_ctl = nullptr;
        archi_own::rt_ctl::RuntimeControlState* m_rt_ctl = nullptr;
        struct RtCtlGuard {
            archi_own::rt_ctl::RuntimeControlState*& hp;
            int dev;
            ~RtCtlGuard() {
                if (hp != nullptr) {
                    const typename O::OnDeviceT on_c(dev);
                    O::gpu_free(hp);
                    hp = nullptr;
                }
            }
        } rt_ctl_guard{h_rt_ctl, hist_dev};
        auto ensure_rt_ctl = [&](std::string& rerr) -> bool {
            if (h_rt_ctl != nullptr && m_rt_ctl != nullptr) return true;
            const typename O::OnDeviceT on_c(hist_dev);
            void* hp = nullptr;
            void* mp = nullptr;
            if (!O::gpu_alloc_host(&hp, sizeof(archi_own::rt_ctl::RuntimeControlState)) ||
                !O::gpu_device_pointer(&mp, hp)) {
                if (hp != nullptr) O::gpu_free(hp);
                rerr = "runtime_control: mapped state allocation failed";
                return false;
            }
            h_rt_ctl = static_cast<archi_own::rt_ctl::RuntimeControlState*>(hp);
            m_rt_ctl = static_cast<archi_own::rt_ctl::RuntimeControlState*>(mp);
            *h_rt_ctl = archi_own::rt_ctl::RuntimeControlState{};
            std::atomic_thread_fence(std::memory_order_seq_cst);
            return true;
        };
        // Wave 3b-2: lazy host-mapped USM bitmask of context-penalized ids (~30.3 KiB at n_vocab 248K; 0 B VRAM, 0 B while unused)
        uint32_t* h_ctx_mask = nullptr;
        uint32_t* m_ctx_mask = nullptr;
        size_t ctx_mask_words = 0;
        struct CtxMaskGuard {
            uint32_t*& hp;
            int dev;
            ~CtxMaskGuard() {
                if (hp != nullptr) {
                    const typename O::OnDeviceT on_c(dev);
                    O::gpu_free(hp);
                    hp = nullptr;
                }
            }
        } ctx_mask_guard{h_ctx_mask, hist_dev};
        auto ensure_ctx_mask = [&](size_t words, std::string& rerr) -> bool {
            if (words == 0) { rerr = "bias_ctx: empty mask"; return false; }
            if (h_ctx_mask != nullptr && m_ctx_mask != nullptr && ctx_mask_words >= words) return true;
            const typename O::OnDeviceT on_c(hist_dev);
            void* hp = nullptr;
            void* mp = nullptr;
            if (!O::gpu_alloc_host(&hp, words * sizeof(uint32_t)) || !O::gpu_device_pointer(&mp, hp)) {
                if (hp != nullptr) O::gpu_free(hp);
                rerr = "bias_ctx: mapped mask allocation failed";
                return false;
            }
            if (h_ctx_mask != nullptr) O::gpu_free(h_ctx_mask);   // grown (n_vocab never changes in practice)
            h_ctx_mask = static_cast<uint32_t*>(hp);
            m_ctx_mask = static_cast<uint32_t*>(mp);
            ctx_mask_words = words;
            std::memset(h_ctx_mask, 0, words * sizeof(uint32_t));
            std::atomic_thread_fence(std::memory_order_seq_cst);
            return true;
        };
        // Wave 4a (MTP x Language Guard): the bitset of JA-ending token ids (the same ids as BiasMeta::ends_ja_ids), host-mapped USM so
        // the draft graphs decide "the token before this draft ends in Japanese" on the device (~30.3 KiB at n_vocab 248K; 0 B VRAM,
        // 0 B while unused).  Rebuilt only when the id list changed (its data pointer, size, first / last id).
        uint32_t* h_ends_ja_mask = nullptr;
        uint32_t* m_ends_ja_mask = nullptr;
        size_t ends_ja_mask_words = 0;
        const int32_t* ends_ja_key_ptr = nullptr;
        size_t ends_ja_key_n = (size_t) -1;
        int32_t ends_ja_key_first = -1, ends_ja_key_last = -1;
        struct EndsJaMaskGuard {
            uint32_t*& hp;
            int dev;
            ~EndsJaMaskGuard() {
                if (hp != nullptr) {
                    const typename O::OnDeviceT on_c(dev);
                    O::gpu_free(hp);
                    hp = nullptr;
                }
            }
        } ends_ja_mask_guard{h_ends_ja_mask, hist_dev};
        auto ensure_ends_ja_mask = [&](const std::vector<int32_t>& ids, int64_t vocab, std::string& rerr) -> bool {
            const size_t words = (size_t) ((vocab + 31) / 32);
            if (words == 0) { rerr = "ends_ja mask: empty vocabulary"; return false; }
            bool fresh = false;
            if (h_ends_ja_mask == nullptr || m_ends_ja_mask == nullptr || ends_ja_mask_words < words) {
                const typename O::OnDeviceT on_c(hist_dev);
                void* hp = nullptr;
                void* mp = nullptr;
                if (!O::gpu_alloc_host(&hp, words * sizeof(uint32_t)) || !O::gpu_device_pointer(&mp, hp)) {
                    if (hp != nullptr) O::gpu_free(hp);
                    rerr = "ends_ja mask: mapped allocation failed";
                    return false;
                }
                if (h_ends_ja_mask != nullptr) O::gpu_free(h_ends_ja_mask);
                h_ends_ja_mask = static_cast<uint32_t*>(hp);
                m_ends_ja_mask = static_cast<uint32_t*>(mp);
                ends_ja_mask_words = words;
                fresh = true;
            }
            const int32_t first = ids.empty() ? -1 : ids.front(), last = ids.empty() ? -1 : ids.back();
            if (!fresh && ends_ja_key_ptr == ids.data() && ends_ja_key_n == ids.size() && ends_ja_key_first == first &&
                ends_ja_key_last == last)
                return true;
            std::memset(h_ends_ja_mask, 0, ends_ja_mask_words * sizeof(uint32_t));
            for (const int32_t id : ids)
                if (id >= 0 && (int64_t) id < vocab) h_ends_ja_mask[(size_t) id >> 5] |= 1u << (id & 31);
            ends_ja_key_ptr = ids.data();
            ends_ja_key_n = ids.size();
            ends_ja_key_first = first;
            ends_ja_key_last = last;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            return true;
        };
        if (O::cvec().loaded()) {
            std::string rt_err;
            if (!ensure_rt_ctl(rt_err)) {
                std::fprintf(stderr, "architec serve: %s\n", rt_err.c_str());
                return 1;
            }
            const typename O::OnDeviceT on_c(hist_dev);
            archi_own::rt_ctl::set_cvec_scale(h_rt_ctl, 1.0f, O::cvec().mode == 1);
            O::cvec_bind_scale_ptr(&m_rt_ctl->cvec_scale);
            if constexpr (requires { O::cvec_bind_scale2_ptr(&m_rt_ctl->cvec_scale2); }) {
                O::cvec_bind_scale2_ptr(&m_rt_ctl->cvec_scale2);
            }
        }
        typename O::VerifierT ver;
        typename O::VerifyHitsT vh;
        vh.d_res = thits.d_res;
        vh.cache_base = thits.cache_base;
        vh.blob = thits.blob;
        vh.slot_off = xcache.slot_offsets();   // E-6: the device plan's pointers
        vh.n_slots = xcache.slots();
        vh.h_res = host_res.empty() ? nullptr : host_res.data();   // every expert resident: windows without the host
        // Layer split: `ver` runs layers [0, K1) and hands its residual to the next stage's verifier, and so on; the
        // last runs the head.  The hand-offs are host USM: one buffer between two stages on one GPU, and one on each
        // side between stages on two (a context's host USM is not visible to another GPU; Verifier::run copies).
        // (--split-device 0: the second stage on this GPU, sharing its weights, session and cache - the A/B.
        // LAYER SPLIT, same process only.)
        typename O::VerifierT ver_same;
        SplitDrive split_drive;
        auto stage_ver = [&](int st) -> typename O::VerifierT& {
            return st == 0 ? ver : split_same ? ver_same : stages[(size_t) st - 1]->ver;
        };
        auto pcie_num_of = [](double f) { return std::max(0, std::min(256, (int) std::lround(f * 256.0))); };
        const int n_stages = split_devs.empty() ? 1 : (int) split_at.size() + 1;
        // --pipeline-windows (decided where the split was): two verifiers per stage, one for the even windows and one
        // for the odd ones, sharing one stream of their card, and a hand-off per parity - so stage 0 can run window
        // K+1 while stage 1 still reads window K's hand-off.  With more stages every stage but the last is a "front"
        // stage: window K+1 follows window K through them one card behind, and only the last stage waits for K's
        // verdict (upstream 553b0b78)
        const bool pipe = o.pipeline_windows > 0 && n_stages >= 2 && !split_same &&
                          (int) stages.size() == n_stages - 1 && use_mtp;
        typename O::VerifierT ver_b;
        SplitDrive split_drive_b;
        std::vector<typename O::GpuStreamT> pl_stream(pipe ? (size_t) n_stages : 0, nullptr);
        // stage st's verifier of one parity (0: the even windows, 1: the odd ones)
        auto stage_ver_p = [&](int st, int par) -> typename O::VerifierT& {
            if (st == 0) return par == 0 ? ver : ver_b;
            return par == 0 ? stages[(size_t) st - 1]->ver : stages[(size_t) st - 1]->ver_b;
        };
        // M6-W1: a verifier whose layers read no PCIe share (pcie_num == 0) runs the window graph without the empty PCIe path;
        // a request that asks for a share (pcie_num > 0) puts it back on the ordinary graph.
        auto sync_no_pcie = [&]() {
            if (n_stages > 1) {
                for (int st = 0; st < n_stages; ++st) {
                    const bool z = split_drive.pcie_num[st] == 0;
                    stage_ver(st).set_no_pcie(z);
                    if (pipe) stage_ver_p(st, 1).set_no_pcie(z);
                }
            } else {
                ver.set_no_pcie(drive.d.pcie_num == 0);
            }
        };
        if (pipe) {
            bool ok_p = (pl_stream[0] = O::gpu_stream_create()) != nullptr;   // the current card
            for (int st = 1; st < n_stages && ok_p; ++st) {
                const typename O::OnDeviceT on(stages[(size_t) st - 1]->dev);
                ok_p = (pl_stream[(size_t) st] = O::gpu_stream_create()) != nullptr;
            }
            if (!ok_p) { std::fprintf(stderr, "architec serve: --pipeline-windows: stream creation failed\n"); return 1; }
            for (int st = 0; st < n_stages; ++st)
                for (int par = 0; par < 2; ++par) {
                    stage_ver_p(st, par).set_stream(pl_stream[(size_t) st]);
                    stage_ver_p(st, par).set_always_publish(true);
                }
        }
        if (n_stages > 1) {
            const size_t hb = (size_t) O::kVerifyMaxT *
                              (size_t) O::VerifierT::handoff_floats(g) * sizeof(float);
            auto dev_of = [&](int st) { return st == 0 || split_same ? 0 : stages[(size_t) st - 1]->dev; };
            auto hand_alloc = [&](int dev) -> float* {
                const typename O::OnDeviceT on(dev);
                float* hh = nullptr;
                if (!O::gpu_alloc_host((void**) &hh, hb)) return nullptr;
                std::memset(hh, 0, hb);
                return hh;
            };
            // hand_out[st]: what stage st writes; hand_in[st]: what stage st + 1 reads
            std::vector<float*> hand_out((size_t) n_stages - 1, nullptr), hand_in((size_t) n_stages - 1, nullptr);
            for (int st = 0; st + 1 < n_stages; ++st) {
                hand_out[(size_t) st] = hand_alloc(dev_of(st));
                hand_in[(size_t) st] =
                    dev_of(st + 1) == dev_of(st) ? hand_out[(size_t) st] : hand_alloc(dev_of(st + 1));
                if (!hand_out[(size_t) st] || !hand_in[(size_t) st]) {
                    std::fprintf(stderr, "architec serve: the layer-split hand-off allocation failed\n");
                    return 1;
                }
            }
            split_drive.base = &drive;
            split_drive.n = n_stages;
            for (int st = 0; st < n_stages; ++st) {
                stage_ver(st).set_stage(st == 0 ? 0 : split_at[(size_t) st - 1], st + 1 < n_stages ? split_at[(size_t) st] : -1,
                                        st == 0 ? nullptr : hand_in[(size_t) st - 1],
                                        st + 1 < n_stages ? hand_out[(size_t) st] : nullptr);
                split_drive.end[st] = st + 1 < n_stages ? split_at[(size_t) st] : g.n_layers;
                split_drive.cache_base[st] = drive.d.cache_base;
                split_drive.cache_slot_off[st] = drive.d.cache_slot_off;
                split_drive.pcie_num[st] = pcie_num_of(o.pcie_frac);
            }
            for (int st = 1; st < n_stages; ++st) {
                bool ok_s = false;
                if (split_same) {
                    ok_s = ver_same.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr,
                                         std::max(o.spec, o.batch), err);
                } else {
                    GpuStage& gs = *stages[(size_t) st - 1];
                    const typename O::OnDeviceT on(gs.dev);
                    typename O::VerifyHitsT vs;
                    vs.d_res = gs.d_res;
                    vs.cache_base = gs.cache.device_slot(0);
                    vs.blob = thits.blob;
                    vs.slot_off = gs.cache.slot_offsets();
                    vs.n_slots = gs.cache.slots();
                    // --batch-mtp: every stage runs the first one's windows of two rows a slot (up to kVerifyMaxT rows,
                    // the hand-off's size) and bounds its captured batch layouts like it (upstream 48f2c47d)
                    if (o.batch > 0) gs.ver.set_batch_graph_limit(64);   // Wave 3c: plain batch and batch_mtp alike (LRU bound)
                    if (adapt_device_table_lags()) gs.ver.set_always_publish(true);
                    ok_s = gs.ver.init(gs.wt, g, gs.ss, vs, gs.head.loaded() ? &gs.head : nullptr,
                                       batch_mtp ? O::kVerifyMaxT : std::max(o.spec, o.batch), err);
                    split_drive.cache_base[st] = gs.cache.device_slot(0);
                    split_drive.cache_slot_off[st] = gs.cache.slot_offsets();
                    // the PCIe share's kernels read the missed experts where CUDA0's runtime allocated or registered
                    // them: a CUDA or HIP GPU where they are registered on it too (the RAM copy is made after the
                    // stages, so it is registered here), a Level Zero GPU not at all (an RTX 4070 then a B70: GPU page
                    // faults on those addresses, and the first decode window waited 20 s for a layer that never rang),
                    // so the CPU takes them where it cannot
                    const uint8_t* host_expert = nullptr;
                    for (int64_t l = gs.lb; host_expert == nullptr && l < gs.le; ++l)
                        for (int64_t e = 0; host_expert == nullptr && e < g.n_expert; ++e)
                            host_expert = srcp->device_alias(l, e);
                    // registered on every stage, for its copies as well (fills, swaps, the prompt path's lent experts):
                    // unregistered, a Level Zero GPU copied them as pageable memory
                    std::string reg_err;
                    const bool registered = srcp->register_on(gs.dev, reg_err) && srcp->registered_on(gs.dev);
                    gs.pcie_reads = host_expert == nullptr || O::gpu_kernels_read_host(host_expert) ||
                                    (O::gpu_kernels_read_registered() && registered);
                    if (!reg_err.empty()) std::fprintf(stderr, "architec serve: layer split, CUDA%d: %s\n", gs.dev, reg_err.c_str());
                    if (!gs.pcie_reads && gs.pcie_frac > 0.0)
                        std::fprintf(stderr, "architec serve: layer split, CUDA%d: its kernels cannot read the experts in "
                                             "CUDA0's host memory: the CPU takes its missed experts (no PCIe share)\n",
                                     gs.dev);
                    split_drive.pcie_num[st] = gs.pcie_reads ? pcie_num_of(gs.pcie_frac) : 0;
                }
                if (!ok_s) {
                    std::fprintf(stderr, "architec serve: layer split, stage %d: %s\n", st + 1, err.c_str());
                    return 1;
                }
            }
            for (int st = 0; st + 1 < n_stages; ++st) stage_ver(st).set_next(&stage_ver(st + 1), &split_drive);
            std::string plan_s = "0-" + std::to_string(split_at[0] - 1) + " (CUDA0)";
            for (int st = 1; st < n_stages; ++st)
                plan_s += ", " + std::to_string(split_at[(size_t) st - 1]) + "-" + std::to_string(split_drive.end[st] - 1) +
                          " (CUDA" + std::to_string(split_same ? 0 : stages[(size_t) st - 1]->dev) + ")";
            std::fprintf(stderr, "architec serve: layer split: layers %s, one hand-off per window\n", plan_s.c_str());
        }
        // --pipeline-windows: the odd windows' verifiers and their hand-off (initialized before `ver`, which stays the
        // watchdog's verifier), and the drafter's own row buffer, which either parity's rows are copied into.  The
        // hand-off is host USM on each side, as the even one (a context's host USM is not visible to another GPU):
        // Verifier::pl_finish copies it across.
        float* pl_mtp_R = nullptr;
        if (pipe) {
            const size_t hb = (size_t) O::kVerifyMaxT *
                              (size_t) O::VerifierT::handoff_floats(g) * sizeof(float);
            auto hand_alloc = [&](int dev) -> float* {
                const typename O::OnDeviceT on(dev);
                float* hh = nullptr;
                if (!O::gpu_alloc_host((void**) &hh, hb)) return nullptr;
                std::memset(hh, 0, hb);
                return hh;
            };
            // per boundary: what stage st writes (on its GPU) and what stage st + 1 reads (on its own)
            std::vector<float*> hand_out_b((size_t) n_stages - 1, nullptr), hand_in_b((size_t) n_stages - 1, nullptr);
            for (int st = 0; st + 1 < n_stages; ++st) {
                hand_out_b[(size_t) st] = hand_alloc(st == 0 ? 0 : stages[(size_t) st - 1]->dev);
                hand_in_b[(size_t) st] = hand_alloc(stages[(size_t) st]->dev);
                if (hand_out_b[(size_t) st] == nullptr || hand_in_b[(size_t) st] == nullptr) {
                    std::fprintf(stderr, "architec serve: --pipeline-windows: the second hand-off allocation failed\n");
                    return 1;
                }
            }
            ver_b.set_stage(0, split_at[0], nullptr, hand_out_b[0]);
            for (int st = 1; st < n_stages; ++st) {
                GpuStage& gs = *stages[(size_t) st - 1];
                const bool last = st + 1 == n_stages;
                gs.ver_b.set_stage(split_at[(size_t) st - 1], last ? -1 : split_at[(size_t) st],
                                   hand_in_b[(size_t) st - 1], last ? nullptr : hand_out_b[(size_t) st]);
                const typename O::OnDeviceT on(gs.dev);
                typename O::VerifyHitsT vs;
                vs.d_res = gs.d_res;
                vs.h_res = host_res.empty() ? nullptr : host_res.data();
                vs.cache_base = gs.cache.device_slot(0);
                vs.blob = thits.blob;
                vs.slot_off = gs.cache.slot_offsets();
                vs.n_slots = gs.cache.slots();
                if (!gs.ver_b.init(gs.wt, g, gs.ss, vs, gs.head.loaded() ? &gs.head : nullptr, o.spec, err)) {
                    std::fprintf(stderr, "architec serve: --pipeline-windows: the second verifier on CUDA%d (stage %d): "
                                         "%s (raise --vram-reserve-later-mib by ~200, or --pipeline-windows 0)\n",
                                 gs.dev, st + 1, err.c_str());
                    return 1;
                }
                if (last && !O::gpu_alloc_device(&pl_mtp_R, (size_t) O::kVerifyMaxT *
                                                                      (size_t) (g.hc * g.n_embd) * sizeof(float))) {
                    std::fprintf(stderr, "architec serve: --pipeline-windows: the drafter's row buffer does not fit\n");
                    return 1;
                }
            }
            if (!ver_b.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr, o.spec, err)) {
                std::fprintf(stderr, "architec serve: --pipeline-windows: the second verifier on CUDA0 (the first card): "
                                     "%s (raise --vram-reserve-mib by ~200, or --pipeline-windows 0)\n", err.c_str());
                return 1;
            }
            // the setters reach the later stages, and a stage's rows its next one's hand-off; the pipeline never chains
            // run/commit
            for (int st = 0; st + 1 < n_stages; ++st)
                stage_ver_p(st, 1).set_next(&stage_ver_p(st + 1, 1), &split_drive_b);
        }
        if (o.batch > 0) ver.set_batch_graph_limit(64);   // --batch (Wave 3c: plain and --batch-mtp): slot rotation / multi-draft spans make many layouts (LRU)
        // Wave 5a: when every expert of the model is already VRAM-resident at startup (e.g. Qwen4-35B-A3B 10,240/10,240 on 32 GB),
        // the adaptive tier never evicts or swaps experts, so d_res never lags host_res.  Skipping always_publish enables the
        // zero-doorbell all-resident verify graph for both solo and batch windows (0-ULP equivalent, 0 B extra VRAM).
        // Non-all-resident configs (e.g. 10 GB B570) and ARCHI_Q4_ALL_RES_NO_PUBLISH=0 keep always_publish unchanged.
        const bool all_experts_res_init =
            !host_res.empty() && std::all_of(host_res.begin(), host_res.end(), [](int32_t r) { return r >= 0; });
        const bool q4_all_res_no_publish = [] {
            const char* e = archi::env::get("ARCHI_Q4_ALL_RES_NO_PUBLISH");
            return e == nullptr || std::strtol(e, nullptr, 10) != 0;
        }();
        if (adapt_device_table_lags() && !(all_experts_res_init && q4_all_res_no_publish))
            ver.set_always_publish(true);
        if (!ver.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr,
                      batch_mtp ? O::kVerifyMaxT : std::max(o.spec, o.batch), err) ||
            (use_mtp &&
             !mtp.bind(last_st ? last_st->wt : wt, last_st ? &last_st->head : &native_head,
                       pipe ? pl_mtp_R : ver.final_R_all(), err))) {
            std::fprintf(stderr, "architec serve: %s\n", err.c_str());
            return 1;
        }
        if (pipe) mtp.set_source_R(ver.final_R_all());   // the serial decode's rows (the last stage's even verifier)
        // --batch-mtp: each slot's drafter reads its two window rows' final residuals from a buffer of its own
        std::vector<float*> slot_mtp_rows;
        struct SlotRowsFree {
            std::vector<float*>* v;
            ~SlotRowsFree() { for (float* p : *v) O::gpu_free(p); }
        } slot_rows_free{&slot_mtp_rows};
        for (size_t b = 0; b < slot_mtp.size(); ++b) {
            // like the solo drafter's bind: the last stage's weights and head with a layer split, the buffer on the
            // drafter's GPU
            const typename O::OnDeviceT on_slot_mtp(mtp.device());
            float* r = nullptr;
            if (!O::gpu_alloc_device(&r, (size_t) o.spec * (size_t) g.hc * (size_t) g.n_embd * sizeof(float))) {
                std::fprintf(stderr, "architec serve: batch MTP slot %zu: the residual buffer does not fit%s\n", b,
                             vram_free_note().c_str());
                return 1;
            }
            slot_mtp_rows.push_back(r);
            if (!slot_mtp[b]->bind(last_st ? last_st->wt : wt, last_st ? &last_st->head : &native_head, r, err, &mtp)) {
                std::fprintf(stderr, "architec serve: batch MTP slot %zu: %s%s\n", b, err.c_str(), vram_free_note().c_str());
                return 1;
            }
        }
        if (batch_mtp)
            std::fprintf(stderr, "architec serve: --batch-mtp: %d slots, each verifying one MTP proposal a window\n",
                         o.batch);
        // Wave 5a (P0-3): warm up MTP kernels eagerly at startup before READY so cold-JIT IGC builds never collide
        // with SYCL Graph finalization during the first concurrent batch request.
        if (use_mtp) {
            std::string warm_err;
            if (!mtp.warmup_cold_jit(warm_err)) {
                std::fprintf(stderr, "architec serve: WARNING: MTP cold-JIT warmup incomplete (%s); continuing with non-fatal fallback\n",
                             warm_err.c_str());
            }
        }
        if (o.batch > 0) {   // the verifier gets the slot sessions; one that cannot take them runs without slots
            std::vector<typename O::SessionStateT*> ptrs;
            ptrs.reserve(bslot_ss.size());
            for (auto& u : bslot_ss) ptrs.push_back(u.get());
            bool slots_ok = ver.init_slots(ptrs, err);
            // a layer split: every later stage's verifier takes its own GPU's sessions (--split-device 0: the same)
            for (int st = 1; slots_ok && st < n_stages; ++st) {
                std::vector<typename O::SessionStateT*> sp_ptrs = ptrs;
                if (!split_same) {
                    sp_ptrs.clear();
                    for (auto& u : stages[(size_t) st - 1]->bslots) sp_ptrs.push_back(u.get());
                }
                slots_ok = stage_ver(st).init_slots(sp_ptrs, err);
            }
            if (!slots_ok) {
                std::fprintf(stderr, "architec serve: --batch is off: %s\n", err.c_str());
                err.clear();
                o.batch = 0;
            }
        }
        for (int st = 0; st < n_stages && n_stages > 1; ++st) {
            split_drive.plan[st] = stage_ver(st).plan_sink();
            if (st > 0) {
                stage_ver(st).set_split(o.spec_split);
                stage_ver(st).set_pcie_mode(o.pcie_mode == "dma" ? 0 : o.pcie_mode == "direct" ? 1 : 2);
            }
        }
        if (pipe) {   // the odd windows' pool routing: the same as the even ones', with their plans
            split_drive_b = split_drive;
            for (int st = 0; st < n_stages; ++st) {
                split_drive_b.plan[st] = stage_ver_p(st, 1).plan_sink();
                stage_ver_p(st, 1).set_split(o.spec_split);
                stage_ver_p(st, 1).set_pcie_mode(o.pcie_mode == "dma" ? 0 : o.pcie_mode == "direct" ? 1 : 2);
            }
        }
        // the pool the verify windows call: with a layer split, the wrapper that routes each layer to its stage
        const typename O::PoolMultiFnT win_pool_fn = n_stages > 1 ? drive_pool_split : drive_pool_multi;
        void* const win_pool_user = n_stages > 1 ? (void*) &split_drive : (void*) &drive;
        mem_mark("the verifier and the drafter's binding");
        startup_chrono.mark("verify_init");
        ver.set_split(o.spec_split);
        // auto: the copy kernel for every pack.  DMA (the native packs' default until 0.1.13) has the host call
        // cudaMemcpyAsync + cudaLaunchHostFunc inside a verify window while the GPU spins on the flag they raise;
        // issue #31's thread dumps show the host stuck in that cudaMemcpyAsync on a driver lock for good.  The copy
        // kernel needs no host CUDA call there, and costs ~1-3% decode on IQ3_S (45.3 -> 44.8 tok/s, 8 requests).
        ver.set_pcie_mode(o.pcie_mode == "dma" ? 0 : o.pcie_mode == "direct" ? 1 : 2);
        // Wave 6 Stage S1-2: on UMA partial residency, wrap `drive.d.src` so ExpertDispatch routes cold misses to
        // GPU via Verifier::fetch_dma -> DirectColdReader (pcie_mode=0) without requiring pinned() or device_alias()
        // and without prefetching/faulting MapViewOfFile pages into the OS Working Set.
        struct UmaDirectDecodeSource final : public O::ExpertSourceT {
            typename O::ExpertSourceT& base;
            explicit UmaDirectDecodeSource(typename O::ExpertSourceT& b) : base(b) {}
            const uint8_t* blob(int64_t l, int64_t e) override { return base.blob(l, e); }
            bool pinned(int64_t, int64_t) const override { return true; }
            bool pcie_layer(int64_t) const override { return true; }
            void prefetch(int64_t, int64_t) override {}
            void prefetch(int64_t, const int64_t*, int64_t) override {}
            int64_t prefetch_begin(int64_t, const int64_t*, int64_t) override { return 0; }
        };
        std::unique_ptr<UmaDirectDecodeSource> uma_decode_src;
        if (n_stages == 1 && srcp == &arena_src && !arena_src.arena_file_path().empty()) {
            ver.set_uma_cold_source(arena_src.arena_file_path(), arena_src.blob_at(0, 0), arena_src.arena_mapped_bytes(), o.vision);
            if (ver.uma_cold_reader_active()) {
                uma_decode_src = std::make_unique<UmaDirectDecodeSource>(*srcp);
                drive.d.src = uma_decode_src.get();
                std::fprintf(stderr, "architec serve: uma_policy: direct cold decode dispatch ON (GPU-only cold fetch, 0 MapViewOfFile WS bloat)\n");
            }
        }
        // Wave 6 Stage S1-2 / Phase Q-UMA1: direct 1x unbuffered slab writer for UMA zero-copy host-USM cache
        // (adapt / refill / regrow). Skipped when every expert is already resident (`ver.all_resident()`) so
        // 24 GB all-resident `exec_res_` stays pure zero-L2, zero-hotswap unless explicitly forced.
        const bool all_res_sub = !host_res.empty() &&
                                 std::all_of(host_res.begin(), host_res.end(), [](int32_t s) { return s >= 0; });
        archi_own::q4_uma_io::DirectColdReader uma_slab_io_owned;
        std::string uma_arena_path;
        if (n_stages == 1 && srcp == &arena_src && !arena_src.arena_file_path().empty() &&
            archi_own::q4_uma::uma_zerocopy_slab_enabled(O::device_info(0).integrated) &&
            !all_res_sub) {
            if (ver.uma_cold_reader_active()) {
                uma_arena_path = arena_src.arena_file_path();
            } else {
                std::string uio_err;
                if (uma_slab_io_owned.open(arena_src.arena_file_path(), uio_err)) {
                    uma_arena_path = arena_src.arena_file_path();
                }
            }
        }
        archi_own::q4_uma_io::DirectColdReader& uma_slab_io =
            ver.uma_cold_reader_active() ? ver.uma_cold_reader() : uma_slab_io_owned;
        // --pipeline-windows 2: stage 0's GDN state before a speculative commit, restored when the guess was wrong.
        // Window W reads the state its snapshot must hold and no window writes it (only commits do), so it is copied
        // on a side stream while W runs, into the buffer of W's parity, and only W's speculative commit waits for it
        // (ARCHI_PIPELINE_SNAP_OVERLAP=0: one buffer, copied on the critical path).  With three or more stages every
        // front stage (all but the last) runs speculative windows, so each keeps its own pair of snapshots, side stream
        // and events (upstream 553b0b78); a stage with no GDN layer has nothing to keep.
        struct PlSnap {
            int dev = 0;
            size_t bytes = 0;
            void* state = nullptr;            // the stage's GDN state (its session's)
            float* buf[2] = {nullptr, nullptr};
            typename O::GpuStreamT side = nullptr;
            typename O::GpuEventT *pre[2] = {nullptr, nullptr}, *ev[2] = {nullptr, nullptr};
        };
        const int pl_nf = pipe ? n_stages - 1 : 0;   // the front stages
        std::vector<PlSnap> pl_snaps((size_t) pl_nf);
        bool pl_snap_ok = false, pl_snap_overlap = false;
        if (pipe && o.pipeline_windows >= 2) {
            pl_snap_ok = true;
            pl_snap_overlap = [] {
                const char* v = pipe_dbg_env("ARCHI_PIPELINE_SNAP_OVERLAP");
                return v == nullptr || (int) std::strtol(v, nullptr, 10) != 0;
            }();
            for (int st = 0; st < pl_nf && pl_snap_ok; ++st) {
                PlSnap& sn = pl_snaps[(size_t) st];
                typename O::SessionStateT& sst = st == 0 ? ss : stages[(size_t) st - 1]->ss;
                sn.dev = stage_ver_p(st, 0).device();
                sn.bytes = gdn_snapshot_bytes(sst);
                sn.state = (void*) sst.gdn_state;
                const typename O::OnDeviceT on(sn.dev);
                if (sn.bytes > 0 && !O::gpu_alloc_device(&sn.buf[0], sn.bytes)) {
                    std::fprintf(stderr, "architec serve: --pipeline-windows 2: the GDN snapshot of stage %d (%.1f MiB) "
                                         "does not fit; the decode stays serial\n",
                                 st + 1, (double) sn.bytes / 1048576.0);
                    sn.buf[0] = nullptr;
                    pl_snap_ok = false;
                    break;
                }
                if (pl_snap_overlap) {
                    bool ok_s = (sn.bytes == 0 || O::gpu_alloc_device(&sn.buf[1], sn.bytes)) &&
                                (sn.side = O::gpu_stream_create()) != nullptr;
                    for (int i = 0; i < 2 && ok_s; ++i)
                        ok_s = O::gpu_event_create(&sn.pre[i]) && O::gpu_event_create(&sn.ev[i]);
                    if (!ok_s) pl_snap_overlap = false;
                }
            }
        }
        if (pipe)
            std::fprintf(stderr, "architec serve: --pipeline-windows %d: two verifiers per stage, %d stages overlap "
                                 "across windows%s\n", o.pipeline_windows, n_stages,
                         !pl_snap_ok ? "" : pl_snap_overlap ? " (decode too; the GDN snapshots beside the window)"
                                                            : " (decode too; the GDN snapshot on the critical path)");
        // the verifiers by [stage][parity] - the first stage and the LAST (stage 1 of a two-stage split; the decode
        // loop reaches the middle stages through stage_ver_p) - their pool routing, and the drafter's events (in a
        // pipelined prompt read, a stage-1 window waits until the drafter has read the rows of the same parity's
        // previous window)
        typename O::VerifierT* PV[2][2] = {{&ver, &ver_b}, {pipe ? &stages.back()->ver : nullptr,
                                                             pipe ? &stages.back()->ver_b : nullptr}};
        SplitDrive* PSD[2] = {&split_drive, &split_drive_b};
        typename O::GpuEventT* pl_mtp_ev[2] = {nullptr, nullptr};
        bool pl_mtp_live[2] = {false, false};
        bool pl_prepared = false;
        // every graph captured and the drafter's prompt path sized while nothing is in flight (a capture syncs its stream)
        auto pl_prepare = [&](std::string& e) -> bool {
            if (pl_prepared) return true;
            for (int st = 0; st < n_stages; ++st)
                for (int par = 0; par < 2; ++par) {
                    typename O::VerifierT& v = stage_ver_p(st, par);
                    const typename O::OnDeviceT on(v.device());
                    if (!v.capture_all(e)) return false;
                }
            if (!mtp.prepare_prefill(e)) return false;
            if (o.pipeline_windows >= 2 && pl_snap_ok && !mtp.prepare_chain(e)) return false;
            const typename O::OnDeviceT on(mtp.device());
            for (typename O::GpuEventT*& ev : pl_mtp_ev)
                if (ev == nullptr && !O::gpu_event_create(&ev)) {
                    e = "pipeline: event creation failed";
                    return false;
                }
            pl_prepared = true;
            return true;
        };
        // INVARIANT: nothing pipelined is in flight outside read_windows_pl and the pipelined decode loop - both end
        // here (a checkpoint, a park, the next request and the serial paths all find both stages and the drafter idle).
        // Every window in flight is served to its end (its picks discarded), then both stages and the drafter idle.
        // (--adapt-async: the decode loop then settles the asynchronous tier's round, a_pl_settle, see its end.)
        auto pl_drain = [&]() {
            std::string e2;
            for (int round = 0; round < 10000000; ++round) {
                bool any = false;
                for (int st = 0; st < n_stages && pipe; ++st)
                    for (int par = 0; par < 2; ++par) {
                        typename O::VerifierT& v = stage_ver_p(st, par);
                        if (!v.in_flight()) continue;
                        any = true;
                        if (v.service(drive_pool_split, PSD[par], e2) < 0) return;
                        if (v.done(e2)) v.pl_finish(nullptr, e2);
                        else if (!e2.empty()) return;
                    }
                if (!any) break;
            }
            for (int st = 0; st < n_stages && pipe; ++st) {
                const typename O::OnDeviceT on(stage_ver_p(st, 0).device());
                O::gpu_stream_sync(stage_ver_p(st, 0).stream());
            }
            const typename O::OnDeviceT on(mtp.device());
            O::gpu_stream_sync(mtp.stream());
        };
        std::vector<int64_t> cur;
        // ---- the conversation cache (see ConvCheckpoint).  `live` is what the session holds right now: the tokens
        // it has consumed, so a request that starts with exactly them continues without any copy.  `checks` are the
        // saved points; every one of them is a prefix of `live` (the loop drops the rest), so they form a chain -
        // the radix cache's tree collapsed onto the one branch of history whose cells the session holds.  The
        // chain's root is the deepest point every request so far shared (the end of the system prompt, in
        // practice); the retention policy pins it and rotates the rest LRU (conv_cache.hpp), so a NEW chat that
        // shares that prefix mounts through it instead of reading it again.
        std::vector<int32_t> live;
        std::vector<ImgKey> live_imgs, req_imgs;
        bool live_ok = false;
        // #879: a window met non-finite logits: the next request drops every cached state first and reads from token 0
        bool nan_flush = false;
        // upstream #3465: the non-finite logits came in a window that reads the PROMPT's tail (the last few tokens, read
        // through the verify windows after the batched part).  The retry reads that tail batched (--short-read 0 for one
        // request): a reporter's prompts failed there every time and passed with --short-read 0.
        bool nf_prompt_windows = false, short_read_off_once = false;
        std::vector<ConvCheckpoint> checks;
        uint64_t check_clock = 0;   // the checkpoints' LRU clock; creation and every use advance it
        int64_t tail_ckpt_len = -1;   // --prompt-cache-tail: the length of the one tail checkpoint alive (-1 = none)
        bool cvec_cached = true;   // the control vector's state the live session and the checkpoints were read with
        float cvec_scale_cached = 1.0f;   // Phase 27 (R2): continuous scale cached in live session/checkpoints
        float cvec_scale2_cached = 1.0f;  // Rank-2 second-axis multiplier cached in live session/checkpoints
        // ---- parked conversations (--conversation-cache-mib, upstream ccc660b-cecf697): when a request continues
        // another conversation than the live one, the live one's K/V, running state and checkpoints are copied to
        // host RAM first, and a parked one whose tokens start the request is put back instead of read again.  Saved
        // only on a switch or rewind, not on each continuing request; no graph address changes (the images are
        // ordinary host vectors).
        typename O::ConversationCacheT conversations(
            o.prompt_cache > 0 && use_mtp ? (size_t) o.conversation_cache_mib * 1024 * 1024 : 0,
            (size_t) o.conversation_cache_slots, o.conversation_cache_min_tokens);
        // a layer split parks every GPU's session (its layers), each copied on its own device
        std::vector<typename O::ConversationStageT> conv_stages;
        if (multi_gpu) {
            conv_stages.push_back({&ss, 0});
            for (auto& st : stages) conv_stages.push_back({&st->ss, st->dev});
        }
        auto snapshot_bytes = [&](const typename O::ConvView& v, size_t& bytes, std::string& e) {
            return conv_stages.empty() ? O::conversation_snapshot_bytes(v, ss, g, mtp.kv_state(), bytes, e)
                                       : O::conversation_split_bytes(v, conv_stages, g, mtp.kv_state(),
                                                                                bytes, e);
        };
        auto snapshot_validate = [&](const typename O::SavedConvT& image, std::string& e) {
            return conv_stages.empty() ? O::conversation_snapshot_validate(image, ss, g, mtp.kv_state(), e)
                                       : O::conversation_split_validate(image, conv_stages, g,
                                                                                   mtp.kv_state(), e);
        };
        // ---- --conversation-save: the parked conversations in a folder, read back after a restart.  A file is used
        // only by an engine with the same model files, engine version and settings its state depends on.
        typename O::ConversationDiskT disk;
        if (!o.conversation_save.empty()) {
            // (the string is built by own/runtime/conv_checkpoint_b70.hpp: disk_fingerprint)
            archi_own::conv_ckpt_b70::DiskFingerprintInput fpin;
            fpin.engine = O::engine_version();
            auto identity = [&](const char* key, const std::string& path) {
                fpin.entries.push_back({key, O::conversation_file_identity(path), false, 0.0});
            };
            identity("pack", o.pack);
            identity("native", o.native_preset);
            identity("ple", o.ple_gguf);
            identity("embd", o.embd_gguf);
            identity("head", o.native_head_gguf);
            for (const auto& d : o.native_dense_gguf) identity("dense", d);
            identity("mtp", o.mtp);
            for (const auto& [path, scale] : o.cvec_files) {
                identity("cvec", path);
                fpin.entries.back().has_scale = true;
                fpin.entries.back().scale = (double) scale;
            }
            const char* rot = archi::env::get("ARCHI_KV_ROT");
            fpin.kv = o.kv;
            fpin.rot = rot ? rot : "";
            fpin.max_context = (int64_t) o.max_context;
            fpin.mtp_window = (int64_t) o.mtp_window;
            fpin.turn_token = (int64_t) o.turn_token;
            fpin.no_ple = (int) o.no_ple;
            fpin.cvec_summary = cvec_summary;
            if (multi_gpu) fpin.split_at.assign(split_at.begin(), split_at.end());   // a layer split's files: read only by the same split
            std::string fp = archi_own::conv_ckpt_b70::disk_fingerprint(fpin);
            typename O::ConversationDiskOptionsT dopt;
            dopt.dir = o.conversation_save;
            dopt.fingerprint = std::move(fp);
            dopt.budget = (size_t) o.conversation_save_mib * 1024 * 1024;
            dopt.max_age = std::chrono::hours(o.conversation_save_hours);
            dopt.checkpoints = (size_t) o.conversation_save_checkpoints;
            dopt.compress = o.conversation_save_compress;
            dopt.stage_parts = multi_gpu ? stages.size() : 0;
            std::string de;
            if (disk.open(std::move(dopt), de))
                std::fprintf(stderr, "architec serve: conversation save: %s holds %zu usable conversations (%zu MiB in "
                                     "the folder)%s\n", o.conversation_save.c_str(), disk.size(),
                             disk.folder_bytes() >> 20, o.conversation_save_compress ? "; writing compressed" : "");
            else
                std::fprintf(stderr, "architec serve: conversation save: off (%s)\n", de.c_str());
        }
        Clock::time_point disk_expired_at = Clock::now();
        // a failed write loses only the saved copy: the conversation is read again when it comes back
        auto save_one = [&](const typename O::SavedConvT& image, const char* why) {
            if (!disk.enabled()) return;
            const auto t0 = Clock::now();
            size_t written = 0;
            std::string de;
            if (disk.save(image, written, de))
                std::fprintf(stderr, "architec serve: conversation save: wrote %zu tokens (%s, %zu MiB) in %.1f ms; "
                                     "files=%zu folder=%zu MiB\n", image.live.ids.size(), why, written >> 20,
                             std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), disk.size(),
                             disk.folder_bytes() >> 20);
            else
                std::fprintf(stderr, "architec serve: conversation save: %zu tokens not written (%s)\n",
                             image.live.ids.size(), de.c_str());
        };
        std::vector<typename O::SavedConvT> evicted;   // what the RAM cache pushed out, until written
        auto save_evicted = [&]() {
            for (const auto& image : evicted) save_one(image, "evicted");
            evicted.clear();
        };
        // R2 (fork, ported to 0.2.2): the issue #29/#31 self-kills (serve watchdog, CPU pool stall, GPU hang
        // limit, exchange-rotation guard) never go through the QUIT save path, so every parked conversation
        // dies with the process and the restarted engine faces a cold storm of full re-prefills.  Each
        // self-kill site calls run_stall_hook() right before it stops: write the parks out first - host-side
        // images only, no GPU needed (661 ms/conversation measured).  RAM dies with the process anyway, so
        // evict-as-you-save is free; pinned entries cannot evict, so they are saved in place.
        if (disk.enabled())
            O::register_stall_hook([&]() {
                std::vector<typename O::SavedConvT> doomed;
                while (conversations.evict_oldest(&doomed)) {}
                for (const auto& image : doomed) save_one(image, "stall");
                for (const auto& image : conversations.entries()) save_one(image, "stall-pin");
            });
        // Disk sessions: what a session file is bound to.  The model fingerprint samples every model input this
        // engine loaded, by role (conversation_file.hpp), once; the config fingerprint covers the RESOLVED settings
        // that change what the saved bytes mean - the rope (K is cached post-RoPE), the loaded control vector, the
        // K/V format and the arithmetic switches.  Sampling, seeds, draft tuning and the expert tier are not in it.
        // (each fingerprint is computed once: own/runtime/conv_checkpoint_b70.hpp, SessionIdentityMemo)
        auto session_model_fp = [&](uint64_t& out, std::string& e, const std::function<void()>& next_file) -> bool {
                // what the loaders actually resolved: the CLI inputs, the pack's files and - from the expert source
                // itself - every file its experts were read from (native_experts.txt can name GGUFs per layer/role)
                typename O::SessionInputsT in;
                // startup (Wave 3b-3 Step 1-b) may have waived a missing shard 2 for a standalone PLE + complete
                // shard 1; the same single-file fallback applies here, where startup has already validated the shards
                auto split_or_self = [](const std::string& p) {
                    try { return O::gguf_split_paths(p); }
                    catch (const std::exception&) { return std::vector<std::string>{p}; }
                };
                if (!o.native_preset.empty()) in.native_shards = split_or_self(o.native_preset);
                in.native_dense = o.native_dense_gguf;
                if (!o.native_head_gguf.empty())
                    in.native_head = o.native_head_gguf == o.native_preset ? in.native_shards
                                                                           : split_or_self(o.native_head_gguf);
                in.embedding = o.embd_gguf;
                in.ple = o.ple_gguf;
                in.pack = o.pack;
                // Wave 4a: an embedded blk.40 lives in a GGUF already listed (or the --mtp GGUF itself); a directory has dense.bin
                in.mtp = o.mtp.empty() ? std::string()
                         : archi_own::mtp_adaptive_q4::is_gguf_path(o.mtp) ? o.mtp : o.mtp + "/dense.bin";
                if (srcp != nullptr) in.experts = srcp->model_inputs();
                std::vector<typename O::SessionModelFileT> files = O::session_model_inputs(in);
                // the pack's other files the loader reads (weights.cpp, expert_layout.cpp)
                if (!o.pack.empty()) {
                    for (const char* n : {"index.txt", "dense.bin"}) files.push_back({std::string("pack ") + n, o.pack + "/" + n});
                    for (const char* n : {"embd.bin", "extra.bin", "manifest.json"})
                        files.push_back({std::string("pack ") + n, o.pack + "/" + n, true});
                    if (srcp == nullptr) files.push_back({"pack experts.bin", o.pack + "/experts.bin", true});
                }
                if (!o.mtp.empty() && !archi_own::mtp_adaptive_q4::is_gguf_path(o.mtp)) {
                    for (const char* n : {"dense.txt", "experts.bin"}) files.push_back({std::string("mtp ") + n, o.mtp + "/" + n});
                    files.push_back({"mtp draft_vocab.bin", o.mtp + "/draft_vocab.bin", true});
                }
                uint64_t fp = 0;
                // each file is one blocking read of at most 2 MiB (head and tail): announced before it starts
                if (next_file) next_file();
                if (!O::session_model_fingerprint(files, fp, e, next_file))
                    return false;
                out = fp;
                return true;
        };
        auto session_config_fp = [&]() -> uint64_t {
                typename O::SessionConfigT c;
                c.engine_version = O::engine_version();
#if defined(ARCHI_USE_HIP)
                c.backend = "hip";
#else
                c.backend = "cuda";
#endif
                c.kv = o.kv;
                c.max_context = o.max_context;
                c.kv_resident = o.kv_resident;
                c.mtp_window = o.mtp.empty() ? -1 : o.mtp_window;
                const char* rot = archi::env::get("ARCHI_KV_ROT");
                c.kv_rot = rot != nullptr && rot[0] == '1';
                c.rope = {(int64_t) rope_cfg.type, rope_cfg.freq_base, rope_cfg.factor, rope_cfg.freq_scale(),
                          rope_cfg.orig_ctx, rope_cfg.ext_factor, rope_cfg.attn_factor, rope_cfg.beta_fast,
                          rope_cfg.beta_slow};
                c.cvec = cvec_digest;
                c.switches = {
                    {"no_ple", o.no_ple}, {"native_bf16", o.native_bf16}, {"native_bf16_extra", o.native_bf16_extra},
                    {"native_ple_key", o.native_ple_key}, {"native_moe_combine", o.native_moe_combine},
                    {"native_gdn", o.native_gdn}, {"native_flash_attn_short", o.native_flash_attn_short},
                    {"native_qsa_indexer", o.native_qsa_indexer}, {"native_qsa", o.native_qsa},
                    {"native_rope", o.native_rope}, {"native_ple_postops", o.native_ple_postops},
                    {"native_router", o.native_router}, {"cpu_oracle_q8_0", o.cpu_oracle_q8_0},
                    {"gr_fp32_activations", o.gr_fp32_activations}, {"gr_native_mmvf", o.gr_native_mmvf},
                    {"native_preset", !o.native_preset.empty()}, {"shared_late", o.shared_late},
                    {"keep_canonical", o.keep_canonical}, {"no_fused_gr", o.no_fused_gr},
                    {"no_fast_attn", o.no_fast_attn}, {"no_fused_gdn", o.no_fused_gdn},
                    {"no_fast_select", o.no_fast_select}, {"vision", o.vision}};
                return O::session_config_fingerprint(c);
        };
        struct IdentityCtx {
            decltype(session_model_fp)& model_fn;
            decltype(session_config_fp)& config_fn;
        } identity_ctx{session_model_fp, session_config_fp};
        archi_own::conv_ckpt_b70::SessionIdentityMemo<typename O::SessionFileIdentityT> identity_memo({
            &identity_ctx,
            [](void* c, uint64_t& out, std::string& e, const std::function<void()>& next_file) -> bool {
                return static_cast<IdentityCtx*>(c)->model_fn(out, e, next_file);
            },
            [](void* c) -> uint64_t { return static_cast<IdentityCtx*>(c)->config_fn(); },
        });
        auto session_identity = [&](typename O::SessionFileIdentityT& id, std::string& e,
                                    const std::function<void()>& next_file) -> bool {
            return identity_memo.resolve(id, e, next_file);
        };
        auto park_current = [&](size_t held) -> bool {
            if (!conversations.enabled() || !live_ok || live.empty()) return true;
            // --conversation-cache-min-tokens (upstream 624070c5): a short conversation is not worth one of the slots.
            // Parking is a switch-time decision, so a client's small side requests would otherwise park themselves
            // and, once the cache is full, evict the long conversation they were interleaved with (oldest first) - the
            // reuse it wanted.  Returning true is the same non-error skip the byte-budget and RAM-floor paths take.
            if (!conversations.wants((int64_t) live.size())) {
                std::fprintf(stderr, "architec serve: conversation cache: skip parking (%zu tokens, below the %lld "
                                     "minimum; parked=%zu)\n",
                             live.size(), (long long) o.conversation_cache_min_tokens, conversations.size());
                return true;
            }
            const typename O::ConvView view{live, live_imgs, checks, cvec_cached};
            auto reuse = conversations.take_reuse();
            size_t estimate = 0;
            if (!snapshot_bytes(view, estimate, err)) {
                std::fprintf(stderr, "architec serve: conversation cache: skip parking (%s)\n", err.c_str());
                err.clear();   // a recoverable miss must not poison the batched draft prefill's error channel
                return true;
            }
            const size_t fresh_estimate = estimate;
            if (!reuse.kv.empty() && !O::conversation_snapshot_capture_bytes(
                    reuse, view, ss, g, mtp.kv_state(), estimate, err)) {
                reuse = {};
                estimate = fresh_estimate;
                err.clear();
            }
            // A park carrying its own retained K/V replaces memory the cache already held, so capacity is
            // make_room's call either way and put()'s accounting still bounds the budget.  The with-reuse estimate
            // stays uncapped: it counts the retained buffers' capacity and directories, which put() charges too.
            // #342: before make_room evicts oldest-first, the copies of this conversation a turn back go (they hold
            // nothing the outgoing chain does not, apart from the tail this conversation rewrote)
            if (const size_t dropped = conversations.drop_superseded(live, live_imgs, checks, cvec_cached))
                std::fprintf(stderr, "architec serve: conversation cache: dropped %zu superseded cop%s of this "
                             "conversation; parked=%zu\n", dropped, dropped == 1 ? "y" : "ies", conversations.size());
            const bool room = conversations.make_room(estimate, held, disk.enabled() ? &evicted : nullptr);
            save_evicted();   // before the capture allocates: the pushed-out images are freed once written
            // R1 (fork, ported to 0.2.2): a RAM-gated park does not have to lose the conversation.  Stream it
            // straight to the disk folder from the live state: the K/V never sits in a host buffer (16 MiB
            // blocks), only the running state is captured (a fraction of the full snapshot).  The next request
            // finds it through the disk layer's prefix match and restores it in seconds instead of re-reading
            // the whole prompt (measured on 0.1.43: 98-220 s for a 130k-token conversation, 995/995 parks).
            auto stream_park = [&]() -> bool {
                if (!disk.enabled()) return false;
                typename O::SavedConvT meta;
                std::vector<typename O::SessionKvSourceT> sources;
                std::string serr;
                try {
                    if (!O::conversation_snapshot_sources(meta, sources, view, ss, g, mtp.kv_state(),
                                                                     serr)) {
                        std::fprintf(stderr, "architec serve: conversation cache: streamed park skipped (%s)\n",
                                     serr.c_str());
                        return false;
                    }
                    size_t written = 0;
                    if (!disk.save_streamed(meta, sources, written, serr)) {
                        std::fprintf(stderr, "architec serve: conversation cache: streamed park failed (%s)\n",
                                     serr.c_str());
                        return false;
                    }
                    std::fprintf(stderr, "architec serve: conversation cache: streamed park to disk: %zu tokens, "
                                         "%zu MiB written (the RAM gate refused the snapshot)\n",
                                 view.ids.size(), written >> 20);
                    return true;
                } catch (const std::bad_alloc&) {
                    std::fprintf(stderr, "architec serve: conversation cache: streamed park ran out of RAM\n");
                    return false;
                }
            };
            if (!room) {
                std::fprintf(stderr, "architec serve: conversation cache: skip parking (snapshot %zu MiB exceeds available "
                                     "budget)\n", estimate >> 20);
                stream_park();   // R1: the cache budget cannot hold it, stream it to disk
                return true;
            }
            const auto t0 = Clock::now();
            try {
                const uint64_t floor = (uint64_t) o.conversation_cache_min_free_mib * 1024 * 1024;
                const size_t additional = estimate - reuse.bytes();
                // The physical-RAM gate (upstream 940011da): the incoming snapshot has to fit beside the floor.
                // make_room() above only balanced the cache's own budget, so a full cache leaves this one short even
                // though every parked conversation could give its RAM back - and refusing here throws away the whole
                // prompt read that produced this snapshot (measured upstream: 270k tokens, 96 s).  Evict the least
                // recently active parked conversations until it fits, or until none are left (with --conversation-save
                // each is written first).  Each ConversationBuffer is a list of 16 MiB segments, each its own
                // allocation, so an evicted entry is back with the kernel before the next check reads /proc/meminfo.
                // The reading is the memory guard's (MemAvailable, the cgroup limits above the engine,
                // --memory-limit-mib; upstream daa76552); `mem` keeps the last one for the refusal line.
                size_t freed = 0;
                std::optional<typename O::HostMemoryReadingT> mem;
                auto admit = [&] {
                    mem = O::sample_host_memory();
                    return O::conversation_memory_admit(
                        mem ? std::optional<uint64_t>(mem->available) : std::nullopt, additional, floor);
                };
                struct AdmitCtx {
                    decltype(admit)& admit_fn;
                    decltype(conversations)& conversations;
                    decltype(disk)& disk;
                    decltype(evicted)& evicted;
                    decltype(save_evicted)& save_evicted_fn;
                } admit_ctx{admit, conversations, disk, evicted, save_evicted};
                archi_own::conv_ckpt_b70::ParkAdmitOps admit_ops;
                admit_ops.ctx = &admit_ctx;
                admit_ops.admit = [](void* c) -> bool { return static_cast<AdmitCtx*>(c)->admit_fn(); };
                admit_ops.cache_size = [](void* c) -> size_t { return static_cast<AdmitCtx*>(c)->conversations.size(); };
                admit_ops.cache_slots = [](void* c) -> size_t { return static_cast<AdmitCtx*>(c)->conversations.slots(); };
                admit_ops.evict_oldest = [](void* c) -> bool {   // the pushed-out images are written first (--conversation-save)
                    auto& x = *static_cast<AdmitCtx*>(c);
                    if (!x.conversations.evict_oldest(x.disk.enabled() ? &x.evicted : nullptr)) return false;
                    x.save_evicted_fn();
                    return true;
                };
                const archi_own::conv_ckpt_b70::ParkAdmit park_gate = archi_own::conv_ckpt_b70::park_admit(admit_ops);
                freed = park_gate.freed;
                if (!park_gate.admitted) {
                    std::fprintf(stderr, "architec serve: conversation cache: skip parking (physical RAM admission; need "
                                         "%zu MiB plus %lld MiB floor, %s; evicted %zu, %zu still parked)\n",
                                 additional >> 20, (long long) o.conversation_cache_min_free_mib, ram_note(mem).c_str(),
                                 freed, conversations.size());
                    stream_park();   // R1: refuse the RAM park, park on disk instead
                    return true;
                }
                if (freed)
                    std::fprintf(stderr, "architec serve: conversation cache: evicted %zu parked conversation%s to admit "
                                         "this snapshot (%zu MiB plus %lld MiB floor)\n",
                                 freed, freed == 1 ? "" : "s", additional >> 20,
                                 (long long) o.conversation_cache_min_free_mib);
                // upstream #2049: parking copies the outgoing conversation's running checkpoints and K/V into host
                // memory, a silent stretch of the "request" stage that takes minutes when the OS has paged that memory
                // out.  Named, so a stall report says "parking"; its copies beat (conversation_state.cpp).
                struct ParkStage {
                    ParkStage() { O::progress_at("request: parking the previous conversation"); }
                    ~ParkStage() { O::progress_at("request"); O::progress_beat(); }
                } park_stage;
                typename O::SavedConvT image;
                size_t reused_bytes = 0;
                if (conv_stages.empty() ? !O::conversation_snapshot_save(image, view, ss, g, mtp.kv_state(),
                                                                                    err, std::move(reuse), &reused_bytes)
                                        : !O::conversation_split_save(image, view, conv_stages, g,
                                                                                 mtp.kv_state(), err))
                    return false;
                const auto mem_after = O::sample_host_memory();
                if (!O::conversation_memory_admit(
                        mem_after ? std::optional<uint64_t>(mem_after->available) : std::nullopt, 0, floor)) {
                    std::fprintf(stderr, "architec serve: conversation cache: skip parking (RAM floor after capture: %lld "
                                         "MiB needed, %s)\n",
                                 (long long) o.conversation_cache_min_free_mib, ram_note(mem_after).c_str());
                    save_one(image, "floor-refused");   // R1: the capture exists, write it out before it is dropped
                    return true;
                }
                const size_t snapshot_bytes = image.bytes();
                const bool stored = conversations.put(std::move(image), held, disk.enabled() ? &evicted : nullptr);
                std::fprintf(stderr, "architec serve: conversation cache: %s %zu tokens in %.1f ms; parked=%zu bytes=%zu "
                                     "evictions=%zu snapshot_bytes=%zu reused_kv_bytes=%zu\n",
                             stored ? "parked" : "skipped", live.size(),
                             std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
                             conversations.size(), conversations.bytes(), conversations.evictions(), snapshot_bytes,
                             reused_bytes);
                save_evicted();
            } catch (const std::bad_alloc&) {
                evicted.clear();
                // the live session is untouched: read the prompt the ordinary way instead of ending the server
                std::fprintf(stderr, "architec serve: conversation cache: allocation failed; skip parking\n");
                stream_park();   // R1: the full capture died on RAM; the streamed one may still fit
            }
            return true;
        };
        int64_t pp_total = 0, pp_from = 0, pp_next_check = 0;
        bool pp_tail_saved = false;
        // #471: the position the prompt pass has read up to (a chunk's or a window's end): what a request cancelled
        // mid-read reports as read, instead of the whole prompt
        int64_t pp_reached = 0;
        Clock::time_point pp_t0 = Clock::now();
        // #879: this request met a window whose head logits were not all finite (nonfinite_hit): it ends with
        // DONE ... nonfinite, emitting none of that window's tokens
        bool nf_hit = false;
        auto nonfinite_hit = [&](const typename O::VerifierT& v, const char* what) -> bool {
            const int row = v.nonfinite_row();
            if (row < 0) return false;
            std::fprintf(stderr, "architec serve: non-finite logits (#879) in a %s window at position %lld (row %d): its "
                                 "tokens are not emitted, the request ends (DONE nonfinite) and the next request reads "
                                 "its prompt from token 0\n", what, (long long) v.nonfinite_pos(), row);
            std::fflush(stderr);
            nf_hit = true;
            nan_flush = true;
            if (std::strcmp(what, "prompt") == 0) nf_prompt_windows = true;
            return true;
        };
        auto imgs_below = [&](const std::vector<ImgKey>& all, int64_t L) {
            std::vector<ImgKey> v;
            for (const ImgKey& k : all) if (k.start < L) v.push_back(k);
            return v;
        };
        // a checkpoint of the state after `cur[0, L)`; false only when the copy itself failed
        // A layer split's mid-prompt checkpoints: when the last stage reports a chunk, the earlier ones already read
        // the next, so each stage saves its own part when IT reaches a checkpoint position (the same rule as below:
        // every `prompt_cache_every` tokens from where the request resumed), and the last stage puts them together.
        std::mutex part_mu;
        std::map<int64_t, std::vector<ConvCheckpoint>> part_at;   // position -> one part per stage
        std::vector<int64_t> part_next(stages.size() + 1, INT64_MAX);
        // a checkpoint of the state after `cur[0, L)`; false only when the copy itself failed.  `parts`: the stages'
        // states saved at L (a split's mid-prompt checkpoint); without, they are read now (everything is at L)
        // M7-4 (B3): the retention, the checkpoint copy and the staged copy are archi_own::conv_ckpt_b70::ConvCheckpointManager
        // (own/runtime/conv_checkpoint_b70.hpp); what follows is the engine's side (the sessions, the staging buffer).
        struct CkptCtx {
            typename O::SessionStateT& ss;
            decltype(g)& g;
            decltype(stages)& stages;
            void* staging;
            decltype(ckpt_stream) stream;
        } ckpt_ctx{ss, g, stages, ckpt_staging, ckpt_stream};
        archi_own::conv_ckpt_b70::ConvCkptOps<ConvCheckpoint> ckpt_ops;
        ckpt_ops.ctx = &ckpt_ctx;
        ckpt_ops.n_stages = (int) stages.size();
        ckpt_ops.staging_ready = ckpt_staging != nullptr;
        ckpt_ops.save_main = [](void* c, ConvCheckpoint& ck) -> bool {
            auto& x = *static_cast<CkptCtx*>(c);
            return O::gpu_device_sync() && checkpoint_save(ck, x.ss, x.g);
        };
        ckpt_ops.save_stage = [](void* c, int i, ConvCheckpoint& part) -> bool {   // a layer split's later stages: their sessions' part
            auto& x = *static_cast<CkptCtx*>(c);
            auto& st = x.stages[(size_t) i];
            const typename O::OnDeviceT on(st->dev);
            return O::gpu_device_sync() && checkpoint_save(part, st->ss, x.g);
        };
        ckpt_ops.stage_save = [](void* c, int64_t L, std::string& e) -> bool {
            auto& x = *static_cast<CkptCtx*>(c);
            return O::gpu_device_sync() &&
                   O::conversation_checkpoint_stage(x.staging, x.stream, x.ss, x.g, (size_t) L, e);
        };
        ckpt_ops.unstage = [](void* c, ConvCheckpoint& ck, std::string& e) -> bool {
            auto& x = *static_cast<CkptCtx*>(c);
            return O::conversation_checkpoint_unstage(ck, x.staging, x.ss, x.g, e);
        };
        archi_own::conv_ckpt_b70::ConvCkptConfig ckpt_cfg;
        ckpt_cfg.prompt_cache = o.prompt_cache;
        ckpt_cfg.spread = o.prompt_cache_spread;
        ckpt_cfg.rules = O::conv_ckpt_rules();
        archi_own::conv_ckpt_b70::ConvCheckpointManager<ConvCheckpoint> ckpt_mgr(checks, check_clock, tail_ckpt_len, ckpt_cfg,
                                                                                  ckpt_ops);
        // a checkpoint of the state after `cur[0, L)`; false only when the copy itself failed.  `parts`: the stages' states
        // saved at L (a split's mid-prompt checkpoint); without, they are read now (everything is at L)
        auto checkpoint_at = [&](int64_t L, std::vector<ConvCheckpoint>* parts = nullptr, bool as_tail = false,
                                 bool stage = false) -> bool {
            return ckpt_mgr.checkpoint_at(L, cur, req_imgs, parts, as_tail, stage);
        };
        // the staged checkpoint into RAM and the checkpoints (after the reply that it did not delay)
        auto finish_staged = [&]() -> bool { return ckpt_mgr.finish_staged(); };
        // ARCHI_SPLIT_MTP_BATCH (on by default here, opt-in upstream a22a0e8c; 0 turns it off, draft_kv_plan.hpp): a
        // layer split's drafter is on the last stage, so E-9 (Prefill::draft_kv) runs there, on the prompt path that
        // ran the chunk, instead of the drafter's own pass.
        // Its K/V come from the prompt path's products, not the drafter's own: the drafts may differ, the target's
        // tokens never.
        static const bool split_mtp_batch =
            O::draft_kv_split_env_on(archi::env::get("ARCHI_SPLIT_MTP_BATCH"));
        sp.on_chunk = [&](const float* R_rows, int64_t T, int64_t p0, std::string& e) -> bool {
            std::vector<int32_t> nxt((size_t) T);
            for (int64_t t = 0; t < T; ++t) nxt[(size_t) t] = (int32_t) cur[(size_t) (p0 + t + 1)];
            // E-9: batched through the prompt path when it can (a layer split: not with ARCHI_SPLIT_MTP_BATCH=0)
            bool batched = false;
            const typename O::DraftKvPlanT dkv = O::draft_kv_plan(
                use_mtp, multi_gpu, split_mtp_batch, O::native_embed() != nullptr);
            if (dkv.try_batched || dkv.why != nullptr) {
                typename O::PrefillT& dsp = multi_gpu ? stages.back()->sp : sp;   // the drafter's stage
                const char* why = dkv.why;
                if (dkv.try_batched) batched = dsp.draft_kv(mtp, R_rows, nxt.data(), T, p0, e, &why);
                if (multi_gpu) {   // once per process: what the variable did
                    static bool said = false;
                    if (!said && (batched || (e.empty() && why != nullptr))) {
                        said = true;
                        if (batched)
                            std::fprintf(stderr, "architec serve: draft layer prompt K/V batched on CUDA%d (E-9 on the "
                                                 "layer split)\n", stages.back()->dev);
                        else
                            std::fprintf(stderr, "architec serve: the batched draft layer prompt K/V declined, the "
                                                 "drafter's own pass runs: %s\n", why);
                    }
                }
            }
            if (!e.empty()) return false;
            if (use_mtp && !batched) {
                std::string mtp_err;
                if (!mtp.prefill(R_rows, nxt.data(), T, p0, mtp_err)) {
                    std::fprintf(stderr, "architec serve: WARNING: batched MTP prefill failed (%s); continuing prompt read without fatal error\n",
                                 mtp_err.c_str());
                }
            }
            // progress for the server window: PP <position reached> <prompt tokens> <ms> <fresh tokens/s>
            const int64_t done = p0 + T;
            pp_reached = done;
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - pp_t0).count();
            std::fputs(archi_own::serve_proto::format_pp(done, pp_total, ms, pp_from).c_str(), stdout);
            O::progress_at("reading the prompt (batched), done up to token", done);
            O::progress_beat();
            std::fflush(stdout);
            const bool periodic_checkpoint =
                archi_own::serve_loop_b70::PromptCutPlanner::periodic_due(o.prompt_cache_every, done, pp_next_check);
            // Keep the prefill's existing chunk geometry. One extra near-tail checkpoint
            // can serve a branch whose shared prefix ends before the final cached state.
            const bool tail_checkpoint = archi_own::serve_loop_b70::PromptCutPlanner::tail_due(
                o.prompt_cache_tail, o.prompt_cache, o.prompt_cache_every, multi_gpu, pp_tail_saved, pp_total, done,
                o.short_read, T);   // this chunk's real size (--prefill auto chunks differ from o.prefill_chunk)
            if (periodic_checkpoint || tail_checkpoint) {
                bool saved = false;
                if (multi_gpu) {   // the stages' parts, saved when each of them read this chunk
                    std::vector<ConvCheckpoint> parts;
                    {
                        std::lock_guard<std::mutex> lk(part_mu);
                        auto it = part_at.find(done);
                        if (it != part_at.end()) parts = std::move(it->second);
                        part_at.erase(part_at.begin(), part_at.upper_bound(done));
                    }
                    // a part a stage saved has its tokens (its running state can be empty: a stage of QSA layers only,
                    // as the RTX 4070's layer 47 with K=47 - which dropped every mid-prompt checkpoint of a split)
                    bool complete = parts.size() == stages.size() + 1;
                    for (const ConvCheckpoint& k : parts) complete = complete && !k.ids.empty();
                    saved = !complete || checkpoint_at(done, &parts);   // an incomplete set: no checkpoint here
                } else {
                    saved = checkpoint_at(done, nullptr, tail_checkpoint && !periodic_checkpoint);
                }
                if (!saved) { e = "saving a conversation checkpoint failed"; return false; }
                if (periodic_checkpoint) pp_next_check = done + o.prompt_cache_every;
                if (tail_checkpoint) pp_tail_saved = true;
            }
            return true;
        };
        // LAYER SPLIT, same process only: the conversation cache saves and restores every stage's session itself
        if (multi_gpu) {   // the batched prompt is reported by its last stage (the drafter's rows are there)
            stages.back()->sp.on_chunk = std::move(sp.on_chunk);
            sp.on_chunk = nullptr;
            for (size_t i = 0; i <= stages.size(); ++i) {
                typename O::PrefillT& stage_sp = i == 0 ? sp : stages[i - 1]->sp;
                typename O::SessionStateT& stage_ss = i == 0 ? ss : stages[i - 1]->ss;
                stage_sp.on_stage_chunk = [&, i](int64_t done, std::string& e) -> bool {
                    if (o.prompt_cache <= 0 || o.prompt_cache_every <= 0 || done < part_next[i]) return true;
                    part_next[i] = done + o.prompt_cache_every;
                    ConvCheckpoint part;   // this stage's state at `done` (its stream is synchronized)
                    part.ids.assign(cur.begin(), cur.begin() + done);
                    if (!checkpoint_save(part, stage_ss, g)) { e = "saving a checkpoint part failed"; return false; }
                    std::lock_guard<std::mutex> lk(part_mu);
                    auto& v = part_at[done];
                    v.resize(stages.size() + 1);
                    v[i] = std::move(part);
                    return true;
                };
            }
        }
        drive.d.plan = ver.plan_sink();
        drive.d.pcie_num = std::max(0, std::min(256, (int) std::lround(o.pcie_frac * 256.0)));
        sync_no_pcie();
        typename O::PcieSplitTimesT pcie_split;   // the measured split, kept for the requests that set no share
        setup_pcie_split(drive.d, g.n_layers, o, pcie_given, !split_devs.empty(), ver.fetch_branch(), pcie_split);
        typename O::PcieSplitTimesT* const pcie_split_ptr = drive.d.pcie_split;
        bool pcie_move_decided = false;   // the arena's move into host USM: decided once, after a prompt is read
        std::vector<int64_t> routed_seen;   // the prompts' routings already given to the adaptive tier's counts
        {   // ARCHI_ROUTE_TAIL_SKIP: ON BY DEFAULT (rank 7, upstream b4e3407b; measured on XeStrata's GPUs, docs/DETAILS.md): a
            // missed expert that every token of a verify window routes at rank 7 or lower is neither copied nor computed
            // (answers differ slightly; =0 restores the bytes of a build without it).  No default and no line when every
            // expert is in VRAM (nothing to skip); off with --batch slots (a window then mixes requests, and one request's
            // skip would depend on another's tokens) and with a helper GPU (the dispatch skips nothing there).  A layer
            // split is fine: each stage skips by itself.
            const char* tse = archi::env::get("ARCHI_ROUTE_TAIL_SKIP");
            const bool all_experts_resident = !host_res.empty() &&
                std::all_of(host_res.begin(), host_res.end(), [](int32_t r) { return r >= 0; });
            const bool helper = std::any_of(o.expert_cache_remote.begin(), o.expert_cache_remote.end(),
                                            [](int n) { return n > 0; });
            // #1884 (upstream 6ab541f6): with nearly every expert in the GPU cache the few misses are cheap and the skip
            // costs more draft acceptance than it saves (upstream: V100 32 GB, Coder IQ1_M, 94.8% cached, -1..2% decode).
            // ARCHI_TAIL_SKIP_MAX_CACHED=<percent> (default 90) moves the line; 101 = never.
            size_t cached_experts = 0;
            for (int32_t r : host_res) cached_experts += r >= 0 ? 1 : 0;
            const char* mcs = archi::env::get("ARCHI_TAIL_SKIP_MAX_CACHED");
            const double max_cached = mcs != nullptr && mcs[0] != 0 ? std::strtod(mcs, nullptr) / 100.0 : 0.90;
            const bool nearly_all_cached = !host_res.empty() && !all_experts_resident &&
                                           (double) cached_experts >= max_cached * (double) host_res.size();
            if (tse == nullptr && nearly_all_cached && o.batch <= 0 && !helper)
                std::fprintf(stderr, "architec serve: ARCHI_ROUTE_TAIL_SKIP is off by default: %.1f%% of the experts are in "
                                     "the GPU cache, so few are missed and skipping them costs more draft acceptance than "
                                     "it saves; ARCHI_ROUTE_TAIL_SKIP=7 turns it on\n",
                             100.0 * (double) cached_experts / (double) host_res.size());
            if (tse == nullptr && !all_experts_resident && !nearly_all_cached && o.batch <= 0 && !helper)
                O::set_tail_skip_rank(7);
            if (O::tail_skip_rank() > 0 && !all_experts_resident)
                std::fprintf(stderr, "architec serve: ARCHI_ROUTE_TAIL_SKIP=%d is ON%s: a missed expert a token routes at rank "
                                     "%d or lower contributes zero to it (answers differ slightly); "
                                     "ARCHI_ROUTE_TAIL_SKIP=0 turns it off\n", O::tail_skip_rank(),
                             tse == nullptr ? " (default)" : "", O::tail_skip_rank());
        }
        if (o.adapt_every > 0 && o.adapt_swaps > 0) drive.d.usage.assign((size_t) (g.n_layers * g.n_expert), 0.0f);
        // #477 --expert-profile-save: what the adaptive tier learned, kept across restarts (opt-in; off: `heat` stays
        // empty and nothing below runs).  It needs the adaptive tier's counts and the residency table.
        std::vector<double> heat;
        if (!o.expert_profile_save.empty()) {
            if (drive.d.usage.empty() || host_res.empty())
                std::fprintf(stderr, "architec serve: --expert-profile-save needs the adaptive tier (--adapt-every and "
                                     "--adapt-swaps above 0) and --expert-profile: nothing will be saved\n");
            else
                heat.assign(drive.d.usage.size(), 0.0);
        }
        Clock::time_point profile_saved_at = Clock::now();
        typename O::GpuStreamT adapt_stream = O::gpu_stream_create();
        if (!adapt_stream) {
            std::fprintf(stderr, "architec serve: cannot create the refill stream\n");
            return 1;
        }
        // plan v0.3 P6: swaps in flight - (residency index, slot) admitted when adapt_ev has completed
        std::vector<std::pair<int32_t, int32_t>> pending;
        int pending_age = 0;   // the windows the pending swaps have waited (adapt_lag)
        typename O::GpuEventT* adapt_ev = nullptr;
        O::gpu_event_create(&adapt_ev);
        // a layer split's later stages keep a copy of the residency table on their devices, and swap on their own
        auto res_upload = [&]() {
            if (d_res != nullptr)
                O::gpu_copy(d_res, host_res.data(), host_res.size() * sizeof(int32_t));
            for (auto& st : stages) {
                const typename O::OnDeviceT on(st->dev);
                O::gpu_copy(st->d_res, host_res.data(), host_res.size() * sizeof(int32_t));
            }
        };
        auto apply_pending = [&](bool wait) {
            if (pending.empty()) return;
            if (wait) O::gpu_event_sync(adapt_ev);
            else if (!O::gpu_event_query(adapt_ev)) return;
            for (auto& st : stages)
                if (st->adapt_live) {
                    if (wait) O::gpu_event_sync(st->adapt_ev);
                    else if (!O::gpu_event_query(st->adapt_ev)) return;
                }
            for (auto& st : stages) st->adapt_live = false;
            for (const auto& [i, slot] : pending) {
                host_res[(size_t) i] = slot;
                srcp->release((int64_t) i / g.n_expert, (int64_t) i % g.n_expert);   // in VRAM now: RAM not needed
            }
            src.commit_exchanges();
            pending.clear();
            pending_age = 0;
            res_upload();
        };
        // the VRAM tier follows the conversation (the same rule as the speculative loop below)
        int64_t adapt_swaps_n = 0, adapt_sync_n = 0;   // ARCHI_DECODE_TIMING: swaps issued, of them synchronous
        auto adapt = [&]() -> bool {
            if (!pending.empty()) return true;   // the previous swaps are still in flight
            using Swap = archi_own::adapt_tier_b70::Swap;
            archi_own::adapt_tier_b70::SwapRules swap_rules;
            swap_rules.n_layers = g.n_layers;
            swap_rules.n_expert = g.n_expert;
            swap_rules.min_gain = o.adapt_min_gain;
            swap_rules.ctx = &drive.d;
            swap_rules.candidate_ok = [](void* c, int64_t l, int32_t e) {
                return !helper_holds(*static_cast<const typename O::ExpertDispatchT*>(c), l, e);
            };
            std::vector<Swap> swaps = archi_own::adapt_tier_b70::choose_swaps(drive.d.usage.data(), host_res.data(), swap_rules);
            if ((int) swaps.size() > o.adapt_swaps) swaps.resize((size_t) o.adapt_swaps);
            bool main_live = false;
            auto swap_home = [&](int32_t layer) {   // the cache that owns the layer, on its card's stream
                const int stn = multi_gpu ? stage_of(layer) : 0;
                GpuStage* gs = stn > 0 ? stages[(size_t) stn - 1].get() : nullptr;
                return SwapHome{gs ? &gs->cache : &xcache, gs ? gs->adapt_stream : adapt_stream, gs ? gs->dev : -1};
            };
            if (!resident_stage_swaps(src, host_res, g.n_expert, swaps, swap_home)) return false;
            if (!multi_gpu && uma_slab_io.is_open() && !swaps.empty()) {
                // Wave 6 Stage S1-2: exclusive L1 (usm_host) <-> L2 (bounded non-WDDM Victim/LRU RAM) <-> L3 (NVMe Direct I/O).
                // Preserve evicted L1 blobs in L2 Victim cache before overwriting slots, then load incoming blobs from L2/NVMe.
                const auto& lay_u = O::expert_layout();
                const size_t ns = swaps.size();
                std::vector<uint64_t> u_offs(ns);
                std::vector<size_t> u_szs(ns);
                std::vector<uint8_t*> u_dsts(ns);
                for (size_t si = 0; si < ns; ++si) {
                    const Swap& s = swaps[si];
                    const size_t out = (size_t) s.layer * g.n_expert + s.out;
                    const int32_t slot = host_res[out];
                    if (slot < 0) return false;
                    uint8_t* sdst = xcache.device_slot(slot);
                    const size_t nb = (size_t) lay_u.blob_bytes(s.layer);
                    // Save outgoing expert into L2 Victim cache (0 NVMe I/O if re-routed later)
                    uma_slab_io.put_victim(lay_u.blob_offset(s.layer, s.out), nb, sdst);
                    u_offs[si] = lay_u.blob_offset(s.layer, s.in);
                    u_szs[si] = nb;
                    u_dsts[si] = sdst;
                }
                if (!uma_slab_io.read_batch(u_offs.data(), u_szs.data(), u_dsts.data(), (int) ns)) return false;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                for (const Swap& s : swaps) {
                    const size_t in = (size_t) s.layer * g.n_expert + s.in, out = (size_t) s.layer * g.n_expert + s.out;
                    const int32_t slot = host_res[out];
                    ++adapt_swaps_n;
                    host_res[out] = O::kNotResident;
                    pending.emplace_back((int32_t) in, slot);
                }
                main_live = true;
            } else {
                for (const Swap& s : swaps) {
                    const size_t in = (size_t) s.layer * g.n_expert + s.in, out = (size_t) s.layer * g.n_expert + s.out;
                    const int32_t slot = host_res[out];
                    // a transient source's blob (the GGUF read in place) is copied into fill_tmp: that swap is synchronous
                    const bool tb = srcp->transient(s.layer, s.in);
                    const uint8_t* b = blob_to_copy(srcp, s.layer, s.in, fill_tmp);
                    const int stn = multi_gpu ? stage_of(s.layer) : 0;   // the swap stays in the layer's own cache
                    GpuStage* gs = stn > 0 ? stages[(size_t) stn - 1].get() : nullptr;
                    const typename O::OnDeviceT on(gs ? gs->dev : -1);
                    uint8_t* sdst = gs ? gs->cache.device_slot(slot) : xcache.device_slot(slot);
                    const size_t sn = (size_t) O::expert_layout().blob_bytes(s.layer);
                    ++adapt_swaps_n;
                    if (tb) ++adapt_sync_n;
                    if (slot < 0 || b == nullptr ||
                        !(tb ? O::gpu_copy(sdst, b, sn)
                             : O::gpu_copy_async(sdst, b, sn, gs ? gs->adapt_stream : adapt_stream)))
                        return false;
                    if (gs) gs->adapt_live = true;
                    else main_live = true;
                    host_res[out] = O::kNotResident;   // evicted now: the CPU computes it meanwhile
                    srcp->prefetch(s.layer, s.out);   // a file-backed arena released its pages: read them back ahead
                    pending.emplace_back((int32_t) in, slot);      // resident once the copy has landed
                }
            }
            if (!swaps.empty()) O::gpu_event_record(adapt_ev, adapt_stream);
            (void) main_live;
            for (auto& st : stages)
                if (st->adapt_live) {
                    const typename O::OnDeviceT on(st->dev);
                    O::gpu_event_record(st->adapt_ev, st->adapt_stream);
                }
            // #477: the routing counted since the start (each count adds up to 1 / (1 - --adapt-decay) over its
            // decays: the sum is proportional to the routing itself) - only with --expert-profile-save, else `heat`
            // is empty
            for (size_t i = 0; i < heat.size(); ++i) heat[i] += (double) drive.d.usage[i];
            for (float& v : drive.d.usage) v *= o.adapt_decay;
            return true;
        };
        // ---- --adapt-async 1: the asynchronous adaptive tier (opt-in; the resident RAM mode, see the checks where
        // the RAM copy is built).  adapt() runs a whole round - choose, copy the evicted slots back with a stream sync,
        // copy the new experts in from the RAM copy - on a thread the decode loop joins after the draft: ~24 ms every
        // 4th window with ~90 swaps.  Here a round moves through four steps, each started by `adapt_tick` between
        // windows once the previous step's copies (events) and host work (the job thread) are done:
        //   1. job: choose (adapt()'s rule, over snapshots of the routing counts and the residency) and copy the
        //      evicted slots back into exchange buffers (D2H), each from the cache of the card that owns its layer;
        //   2. stage the exchanges and mark the evicted experts non-resident (the CPU reads them from the exchange
        //      buffers from the next window on); job: copy the new experts in (straight from a page-locked RAM copy,
        //      else through a pinned bounce buffer), on the owning card's refill stream;
        //   3. mark the new experts resident; job: move the evicted blobs into the RAM places the new ones left;
        //   4. flip the copy's offsets.
        // A slot is overwritten only after its old expert stopped being planned for the GPU (step 2, between windows,
        // with the device copies of the residency table uploaded as apply_pending does), and a RAM place only once its
        // expert is resident (step 3), so no window computes from memory that is changing.  A request starts with the
        // round drained (adapt_tick(true)), before its prompt lends any slot.  Not bit-exact run to run: which window
        // first computes a swapped-in expert on the GPU (which rounds differently from the CPU) depends on when its
        // copy lands.  `j`: the swap's exchange buffer (its copy back) and bounce buffer (a_cap + j).
        // --pipeline-windows 2: the pipelined decode loop has windows in flight on both cards at every tick (window K+1
        // on the first while the last verifies or commits K), each one waiting on this thread at every layer (its
        // doorbell) and planning every layer from the residency table as it is when that layer is served.  There the
        // tier keeps two rules (a_pl_idle, set by that loop alone; unset, nothing is in flight at a tick):
        //   - no GPU call of the tier reaches a card while a window there waits on this thread.  A copy queued to a
        //     card whose window spins on a host flag can block in the driver until that window ends (issue #31; on the
        //     B70 a graph or a copy submitted then did not return), and a thread blocked in the driver can hold up this
        //     one, which the window waits for.  So the job thread does host work alone (the choice, the bounce copies,
        //     the RAM moves) and this thread queues each card's copies at that card's next gap - a moment its stage has
        //     no window in flight (a_gap: before a window is launched there, and at every tick) - from page-locked
        //     memory only;
        //   - a gap of a stage after a step is also the step's fence for that card: every window planned there before
        //     the step has completed.  So step 2's copies into the evicted slots (queued at a gap after step 2)
        //     overwrite no slot a window may still read, and step 3's RAM moves wait (AState::RamFence) for a gap after
        //     step 3 on every card whose layers exchanged (a window planned before may still pull an incoming expert
        //     over PCIe from the RAM place its evicted one takes).  The CPU's reads need no fence: the pool runs inside
        //     the loop's service calls.
        // The device copies of the residency table are not uploaded meanwhile (a synchronous copy; the pipelined
        // verifiers publish every row whatever they say): once, when the loop has drained.  The loop ticks once per
        // verdict (after the drafter's chain is launched) and, while a round is in flight, every 0.5 ms without
        // counting a window.
        // M7-4 (B3): the state machine, its flags and counters are archi_own::adapt_tier_b70::AdaptTierController
        // (own/runtime/adapt_tier_b70.hpp); what follows is the engine's side (the cards, the arena, the job thread).
        using ASwap = archi_own::adapt_tier_b70::ASwap;
        using AState = archi_own::adapt_tier_b70::AState;
        struct AHome { typename O::ExpertCacheT* cache; typename O::GpuStreamT stream; typename O::GpuEventT* ev; int dev; };
        // LAYER SPLIT, same process only: one tier swaps every stage's cache from the shared residency table
        std::vector<AHome> ahomes;   // [0] = CUDA0's cache, [k] = layer split stage k's
        std::unique_ptr<JobThread> ajob;
        // The arena mode (upstream 1aa0abf6, one GPU, --adapt-async 1): every expert is in the arena already, a copy
        // that never moves, so a round has no exchange and no RAM move - choose, mark the evicted experts non-resident,
        // copy the new ones in, mark them resident (steps 1-3 reduced to the copy in; RamFence and step 4 pass through).
        // By default (ARCHI_ADAPT_PICK_INLINE) the choice runs on this thread in the tick that starts the round and the
        // copies in are posted in the same tick; the next tick lands them (ARCHI_ADAPT_ASYNC_WAIT: it waits for them,
        // so the window an expert first runs on the GPU does not depend on timing).  The job thread's copies read the
        // arena (blob_at: no counter); ARCHI_ADAPT_ASYNC_BATCH caps the copies per tick (the copy engine is shared with
        // the windows).  At a tick nothing in flight reads a slot (a window's run ends with a stream sync, the draft is
        // synchronous and the commit reads no expert slot), so a slot whose expert was marked non-resident may be
        // overwritten at once; anything that gives a slot away (a K/V growth, the VRAM command) calls adapt_quiesce.
        const bool a_arena = srcp == &arena_src;
        const bool uma_direct_hotswap =
            a_arena && !multi_gpu && !all_res_sub && uma_slab_io.is_open() && !uma_arena_path.empty() &&
            o.pipeline_windows < 2 &&
            archi_own::q4_uma::uma_l1_hotswap_enabled_for_residency(O::device_info(0).integrated, all_res_sub);
        // as the blocking tier's exchange buffers; the arena has none, so its rounds are as large as the blocking tier's
        const int64_t a_cap = uma_direct_hotswap ? archi_own::q4_uma::resolve_uma_hotswap_cap(o.adapt_swaps)
                            : a_arena ? o.adapt_swaps : std::min<int64_t>(o.adapt_swaps, 96);
        const int a_every_eff = uma_direct_hotswap
                              ? archi_own::q4_uma::resolve_uma_hotswap_every(o.adapt_every, o.adapt_every_given)
                              : o.adapt_every;
        const auto a_env = [](const char* name, int def) {
            const char* v = archi::env::get(name);
            return v != nullptr && *v != 0 ? (int) std::strtol(v, nullptr, 10) : def;
        };
        const bool a_inline = a_arena && a_env("ARCHI_ADAPT_PICK_INLINE", 1) != 0;
        const bool a_wait = a_arena && a_env("ARCHI_ADAPT_ASYNC_WAIT", 1) != 0;
        const size_t a_batch = a_arena ? (size_t) std::max(0, a_env("ARCHI_ADAPT_ASYNC_BATCH", 0)) : 0;
        if (o.adapt_async && !drive.d.usage.empty() &&
            ((src.complement_ready() && src.exchange_capacity() >= 2 * a_cap) || a_arena)) {
            ahomes.push_back({&xcache, adapt_stream, adapt_ev, 0});
            for (auto& st : stages) ahomes.push_back({&st->cache, st->adapt_stream, st->adapt_ev, st->dev});
            ajob = std::make_unique<JobThread>();
            std::fprintf(stderr, "architec serve: adaptive tier asynchronous (--adapt-async 1): up to %lld swaps per round, "
                                 "a round every %d windows%s\n", (long long) a_cap, a_every_eff,
                         uma_direct_hotswap ? " (uma-direct-hotswap: L2+DirectIO -> usm_host, deterministic, 0 WS bloat)"
                                            : a_arena ? " (arena: copy-in only)" : "");
        }
        // the adaptive tier at fixed positions of the text, as the generate loop's (window-invariant output, #152):
        // the serial loop of one request; the batch slots, the pipelined windows and --adapt-async keep the per-window
        // rule (each window's rows counted, a round every --adapt-every windows)
        int64_t adapt_period =
            !drive.d.usage.empty() && !ajob && o.batch <= 0 && o.pipeline_windows < 2 ? 4 * (int64_t) o.adapt_every : 0;
        bool adapt_auto = adapt_period > 0 && !o.adapt_every_given;   // auto_adapt_period, once for the server
        // Keep device-side 40-layer accepted-token routing active for `uma_direct_hotswap` (`ajob`)
        // so 100%-L1-hit layers (which ring no host doorbell) still credit their hot resident experts and exclude rejected drafts.
        const bool record_window_routing = (adapt_period > 0) || (ajob != nullptr && uma_direct_hotswap);
        drive.d.usage_by_window = record_window_routing;
        for (int st = 0; st < n_stages; ++st) stage_ver(st).set_route_record(record_window_routing);
        // the pipelined loop's side (see above): whether stage `st` has no window in flight; per home, the copies back
        // and in to queue at its next gap, the RAM fence still to pass and the gaps seen
        // the engine's side of the controller: every hook is a captureless function taking this block as `ctx`
        struct AdaptCtx {
            typename O::FileExpertSourceT& src;
            typename O::ExpertSourceT* srcp;
            std::vector<AHome>& ahomes;
            std::unique_ptr<JobThread>& ajob;
            bool arena, multi_gpu, uma_direct;
            int64_t cap;
            decltype(stage_of)& stage_of_fn;
            decltype(res_upload)& res_upload_fn;
            archi_own::q4_uma_io::DirectColdReader* uma_io;
            const std::string* uma_path;
            archi_own::adapt_tier_b70::AdaptTierController* ctl = nullptr;
        } adapt_ctx{src, srcp, ahomes, ajob, a_arena, multi_gpu, uma_direct_hotswap, a_cap, stage_of, res_upload,
                    &uma_slab_io, &uma_arena_path};
        archi_own::adapt_tier_b70::AdaptTierOps adapt_ops;
        adapt_ops.ctx = &adapt_ctx;
        adapt_ops.usage = &drive.d.usage;
        adapt_ops.host_res = &host_res;
        adapt_ops.heat = &heat;
        adapt_ops.job_post = [](void* c) {
            auto& x = *static_cast<AdaptCtx*>(c);
            x.ajob->post([](void* k) { static_cast<archi_own::adapt_tier_b70::AdaptTierController*>(k)->run_job(); }, x.ctl);
        };
        adapt_ops.job_idle = [](void* c) -> bool { return static_cast<AdaptCtx*>(c)->ajob->idle(); };
        adapt_ops.job_wait = [](void* c) { static_cast<AdaptCtx*>(c)->ajob->wait(); };
        adapt_ops.home_of_layer = [](void* c, int32_t layer) -> int {
            auto& x = *static_cast<AdaptCtx*>(c);
            return x.multi_gpu ? x.stage_of_fn(layer) : 0;
        };
        adapt_ops.has_resident = [](void* c, int32_t layer, int32_t e) -> bool {
            return static_cast<AdaptCtx*>(c)->src.has_resident(layer, e);
        };
        adapt_ops.copy_back = [](void* c, const ASwap& w) -> bool {   // step 1's copy back (D2H) from the home's cache
            auto& x = *static_cast<AdaptCtx*>(c);
            AHome& h = x.ahomes[(size_t) w.home];
            const typename O::OnDeviceT on(h.dev);
            if (!O::gpu_copy_async(x.src.exchange_buffer(w.j, w.layer), h.cache->device_slot(w.slot),
                                         (size_t) O::expert_layout().blob_bytes(w.layer), h.stream)) {
                std::fprintf(stderr, "architec serve: adaptive tier: copy back of layer %d slot %d (GPU %d) failed: %s\n",
                             (int) w.layer, (int) w.slot, h.dev, O::gpu_last_error());
                return false;
            }
            return true;
        };
        adapt_ops.mark_home = [](void* c, int hi) -> bool {   // an event after the copies just queued on the home's stream
            auto& x = *static_cast<AdaptCtx*>(c);
            if (x.uma_direct) {
                std::atomic_thread_fence(std::memory_order_seq_cst);
                return true;
            }
            AHome& h = x.ahomes[(size_t) hi];
            const typename O::OnDeviceT on(h.dev);
            return O::gpu_event_record(h.ev, h.stream);
        };
        adapt_ops.source_blob = [](void* c, const ASwap& w) -> const uint8_t* {   // step 2: where `in` is copied from
            auto& x = *static_cast<AdaptCtx*>(c);
            if (x.uma_direct) {
                // `w.out` was already evicted from `host_res`/`d_res` in AState::CopyBack between
                // Verify windows, so no active or future Verify window reads `w.slot`. Stash `w.out` in L2 Victim RAM
                // (non-blocking try_lock), then load `w.in` from L2 RAM or thread-local unbuffered NVMe straight into
                // `usm_host` `w.slot` (0 MapViewOfFile fault / 0 WS bloat / 0 GPU DMA queue contention).
                uint8_t* dst = x.ahomes[(size_t) w.home].cache->device_slot(w.slot);
                if (dst == nullptr) return nullptr;
                const auto& lay_u = O::expert_layout();
                const size_t nb = (size_t) lay_u.blob_bytes(w.layer);
                (void) x.uma_io->try_put_victim(lay_u.blob_offset(w.layer, w.out), nb, dst);
                if (!x.uma_io->read_for_async_hotswap(*x.uma_path, lay_u.blob_offset(w.layer, w.in), nb, dst)) {
                    std::fprintf(stderr,
                                 "architec serve: uma_l1_hotswap: direct read of layer %d expert %d into slot %d failed\n",
                                 (int) w.layer, (int) w.in, (int) w.slot);
                    return nullptr;
                }
                return dst;
            }
            if (x.arena) {   // the arena's blob, pinned or not (a pageable one blocks the job thread, not the host)
                const uint8_t* b = static_cast<typename O::ArenaExpertSourceT*>(x.srcp)->blob_at(w.layer, w.in);   // (blob() counts reads_: not from this thread)
                if (b == nullptr)
                    std::fprintf(stderr, "architec serve: adaptive tier: layer %d expert %d is not in the arena\n",
                                 (int) w.layer, (int) w.in);
                return b;
            }
            if (x.src.pinned(w.layer, w.in))
                if (const uint8_t* b = x.src.resident_blob(w.layer, w.in)) return b;
            // pageable, or not in the RAM copy: through a bounce buffer (an async copy)
            uint8_t* bb = x.src.exchange_buffer(x.cap + w.j);
            if (bb == nullptr || !x.src.copy_blob(w.layer, w.in, bb)) {
                std::fprintf(stderr, "architec serve: adaptive tier: layer %d expert %d could not be read\n", (int) w.layer,
                             (int) w.in);
                return nullptr;
            }
            return bb;
        };
        adapt_ops.copy_in = [](void* c, const ASwap& w, const uint8_t* b) -> bool {   // step 2: one copy in (H2D)
            auto& x = *static_cast<AdaptCtx*>(c);
            if (x.uma_direct) {
                (void) w;
                (void) b;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                return true;
            }
            AHome& h = x.ahomes[(size_t) w.home];
            const typename O::OnDeviceT on(h.dev);
            if (!O::gpu_copy_async(h.cache->device_slot(w.slot), b,
                                         (size_t) O::expert_layout().blob_bytes(w.layer), h.stream)) {
                std::fprintf(stderr, "architec serve: adaptive tier: copy of layer %d into slot %d (GPU %d) failed: %s\n",
                             (int) w.layer, (int) w.slot, h.dev, O::gpu_last_error());
                return false;
            }
            return true;
        };
        adapt_ops.home_event = [](void* c, int hi, bool wait) -> int {
            auto& x = *static_cast<AdaptCtx*>(c);
            if (x.uma_direct) return 1;
            AHome& h = x.ahomes[(size_t) hi];
            const typename O::OnDeviceT on(h.dev);
            if (wait) return O::gpu_event_sync(h.ev) ? 1 : -1;
            return O::gpu_event_query(h.ev) ? 1 : 0;
        };
        adapt_ops.stage_exchange = [](void* c, const ASwap& w) -> bool {
            return static_cast<AdaptCtx*>(c)->src.stage_exchange(w.layer, w.in, w.out, w.j);
        };
        adapt_ops.prefetch = [](void* c, int32_t layer, int32_t e) {
            auto& x = *static_cast<AdaptCtx*>(c);
            if (x.uma_direct) return;   // never fault MapViewOfFile pages on UMA zero-copy slab
            x.srcp->prefetch(layer, e);
        };
        adapt_ops.release = [](void* c, int32_t layer, int32_t e) {
            auto& x = *static_cast<AdaptCtx*>(c);
            if (x.uma_direct) return;
            x.srcp->release(layer, e);
        };
        adapt_ops.res_upload = [](void* c) { static_cast<AdaptCtx*>(c)->res_upload_fn(); };
        adapt_ops.commit_copies = [](void* c) { static_cast<AdaptCtx*>(c)->src.commit_copies(); };
        adapt_ops.exchange_rotation = [](void* c) -> bool { return static_cast<AdaptCtx*>(c)->src.exchange_rotation(); };
        adapt_ops.commit_flip = [](void* c) { static_cast<AdaptCtx*>(c)->src.commit_flip(); };
        archi_own::adapt_tier_b70::AdaptTierController adapt_ctl;   // declared after ajob and adapt_ctx: ends the job first
        adapt_ctx.ctl = &adapt_ctl;
        if (ajob) {
            archi_own::adapt_tier_b70::AdaptTierConfig acfg;
            acfg.n_layers = g.n_layers;
            acfg.n_expert = g.n_expert;
            acfg.min_gain = uma_direct_hotswap ? archi_own::q4_uma::resolve_uma_hotswap_min_gain(o.adapt_min_gain) : o.adapt_min_gain;
            acfg.decay = uma_direct_hotswap
                       ? archi_own::q4_uma::resolve_uma_hotswap_decay(o.adapt_decay, o.adapt_every, a_every_eff)
                       : o.adapt_decay;
            acfg.every = (int64_t) a_every_eff;
            acfg.cap = a_cap;
            acfg.arena = a_arena;
            acfg.inline_pick = a_inline;
            acfg.wait_async = a_wait;
            acfg.batch = a_batch;
            acfg.homes = ahomes.size();
            adapt_ctl.configure(acfg, adapt_ops);   // the table is copied
        }
        // --pipeline-windows 2: the pipelined loop sets the controller's idle test (adapt_ctl.set_pipelined)
        // between windows: `drain` finishes the round in flight and starts none; `count` false (the pipelined loop
        // between verdicts) moves it on without counting a window.  False when a copy failed.
        auto adapt_tick = [&](bool drain, bool count = true) -> bool { return adapt_ctl.tick(drain, count); };
        auto a_gap = [&](int st) { adapt_ctl.gap(st); };
        // anything about to give cache slots away (a K/V growth, the VRAM command): nothing runs on the device, the
        // blocking tier's swaps have landed AND the asynchronous round in flight is finished - a swap still copying could
        // write a slot the K/V is lent.  A failed round is surfaced as ERR at the next tick (the controller's error flag).
        auto adapt_quiesce = [&] {
            O::gpu_device_sync();
            apply_pending(true);
            if (!adapt_tick(true)) {   // a failed round still has copies in flight: they land before any slot moves
                adapt_ctl.fail_and_wait();
                O::gpu_device_sync();
            }
        };
        // --pipeline-windows 2: the loop has drained (nothing in flight on either card): what waits for a gap goes now
        auto a_pl_settle = [&]() { adapt_ctl.settle_pipelined(); };
        // #477: write the learned profile (between requests and at QUIT: a prompt's lent slots are back by then).
        // A swap still in flight counts as done - its expert is resident once the copy lands.  `why`: for the log.
        auto save_profile = [&](const char* why) {
            if (heat.empty()) return;
            std::vector<uint8_t> resident(host_res.size(), 0);
            for (size_t i = 0; i < host_res.size(); ++i) resident[i] = host_res[i] >= 0;
            for (const auto& p : pending) resident[(size_t) p.first] = 1;
            if (adapt_ctl.state() == AState::SwapIn)   // --adapt-async: the same for a round past its step 2
                for (const ASwap& w : adapt_ctl.swaps()) resident[(size_t) w.layer * g.n_expert + w.in] = 1;
            std::string e;
            const auto ranked = O::rank_learned_profile(g.n_layers, g.n_expert, resident, heat,
                                                                   profile_loaded);
            if (O::write_expert_profile(o.expert_profile_save, g.n_layers, g.n_expert, ranked, e))
                std::fprintf(stderr, "architec serve: expert profile saved to %s (%s)\n", o.expert_profile_save.c_str(),
                             why);
            else
                std::fprintf(stderr, "architec serve: the expert profile was not saved: %s\n", e.c_str());
            profile_saved_at = Clock::now();
        };
        // stdin is read on its own thread, so a STOP line reaches a request that is still running (the client went
        // away, or pressed Esc): the flag is checked between prompt chunks and between verify windows.
        // The reader is detached and may sit in read(2) past QUIT (the server writes more, or closes stdin, while main
        // returns and the process exits), so what it touches is shared with it, never main's locals: a line or EOF
        // after QUIT locked a destroyed mutex (upstream 6339e861).
        archi_own::serve_loop_b70::StdinCommandQueue in_queue;
        in_queue.start({
            nullptr,
            nullptr,
            [](void*) {
                O::name_this_thread("strata-stdin");
                O::aux_cpus_pin_current_thread();
            },
            nullptr,
        });
        std::atomic<bool>& stop_req = in_queue.stop_flag();
        sp.should_stop = [&] { return stop_req.load(); };
        // ARCHI_TRACE=1: one stderr line per step of a request (the log shows where a request stops)
        const bool trace = archi::env::get("ARCHI_TRACE") != nullptr;
        auto tr = [&](const char* what, long long a = -1, long long b = -1) {
            if (!trace) return;
            std::fprintf(stderr, "architec trace: %s %lld %lld\n", what, a, b);
            std::fflush(stderr);
        };
        {
            // Check the reserve once everything is allocated.
            size_t free_b = 0, total_b = 0;
            O::gpu_mem_info(&free_b, &total_b);
            // below ~256 MiB a later allocation (a first-used window's buffers, the desktop, another program) can make
            // the driver page GPU memory, and a verify graph spinning on a host flag then never finishes
            const int64_t free_mib = (int64_t) (free_b >> 20);
            if (free_mib >= 256) {
                std::fprintf(stderr, "architec serve: %lld MiB of VRAM free with everything loaded\n", (long long) free_mib);
            } else if (reserve_adapted) {
                // #496: the reserve was already lowered to make the cache fit - a bigger one would leave it no room
                std::fprintf(stderr, "architec serve: WARNING: %lld MiB of VRAM free with everything loaded - this card "
                                     "only just fits the model (the VRAM reserve was lowered to %d MiB so the expert "
                                     "cache fits): requests may stall. Close other programs that use the GPU, or lower "
                                     "--max-context\n", (long long) free_mib, o.vram_reserve_mib);
            } else {
                std::fprintf(stderr, "architec serve: %lld MiB of VRAM free with everything loaded - LOW: requests may stall;"
                                     " add --vram-reserve-mib %lld to the config's args (or lower --max-context)\n",
                             (long long) free_mib, (long long) (o.vram_reserve_mib + 512 - free_mib));
                // #781 / #831: an explicit --expert-cache N is a byte budget that is not checked against the VRAM once
                // the slots are written (auto is), so on a card it fills a smaller N is the cure: a few hundred slots
                // can be the difference between 14 and 100 tok/s under WDDM.  Said, never changed.
                if (!auto_cache)
                    std::fprintf(stderr, "architec serve: the expert cache was set with --expert-cache (%lld slots): a "
                                         "smaller one - or --expert-cache auto, which checks the free VRAM once the "
                                         "slots are written - leaves room; decode can be several times slower with the "
                                         "card this full\n", (long long) xcache.slots());
            }
            // #2192 (upstream b5217c8b): the same check on a layer split's later cards; the line above reads the first
            // GPU alone.  On 2x RTX 2080 Ti one card had 740 MiB free while the other started its window captures at
            // 153 MiB and fell to 52, and the first window on it never finished.  Said, never changed.
            for (const auto& stp : stages) {
                const typename O::OnDeviceT on(stp->dev);
                size_t sf = 0, stot = 0;
                if (!O::gpu_mem_info(&sf, &stot)) continue;
                const int64_t sf_mib = (int64_t) (sf >> 20);
                const int later_reserve = o.vram_reserve_later_mib >= 0 ? o.vram_reserve_later_mib : o.vram_reserve_mib;
                if (sf_mib >= 512)
                    std::fprintf(stderr, "architec serve: GPU %d: %lld MiB of VRAM free with everything loaded\n", stp->dev,
                                 (long long) sf_mib);
                else
                    std::fprintf(stderr, "architec serve: GPU %d: %lld MiB of VRAM free with everything loaded - LOW: its "
                                         "window graphs are captured on first use and need room too, and a full card can "
                                         "stall a request; add --vram-reserve-later-mib %lld to the config's args (or "
                                         "lower --max-context)\n",
                                 stp->dev, (long long) sf_mib, (long long) (later_reserve + 768 - sf_mib));
            }
        }
        // what the server's Monitor tab shows (servers before 0.1.8 skip unknown lines until READY)
        {
            size_t free_b = 0, total_b = 0;
            O::gpu_mem_info(&free_b, &total_b);
            // #11: arena_mib is what the experts take in RAM as they were placed (the server's RAM warning): the whole
            // arena, or the resident copy of those the GPU does not hold, none when they are read from the files
            const bool arena = srcp != &src;
            const uint64_t ram_experts = arena ? O::expert_layout().total : src.resident_bytes();
            const char* experts_ram = arena ? "arena" : ram_experts > 0 ? "resident" : "none";
            // Intel's compiler 2.27 to 2.30: the version whose GEP simplification the runtime turned off (the server's
            // notice), "none" otherwise
            const std::string igc = O::compiler_workaround();
            const std::string igc_workaround = igc.empty() ? "none" : igc;
            archi_own::serve_proto::InfoFields info;
            info.context = o.max_context;
            info.kv = o.kv.c_str();
            info.kv_resident = g.n_qsa_layers() > 0 && ss.qsa_states[ss.qsa_primary()].kv_mode == 1
                                   ? ss.qsa_states[ss.qsa_primary()].n_slots * 4 : 0;
            info.expert_slots = xcache.slots();
            info.expert_cache_mib = (long long) (xcache.bytes() >> 20);
            info.spec = o.spec;
            info.mtp_max = o.mtp_max_t;
            info.lookup = o.suffix_draft;
            info.vram_free_mib = (long long) (free_b >> 20);
            info.cvec = cvec_summary.c_str();
            info.arena_mib = (long long) (ram_experts >> 20);
            info.pool_workers = pool.workers();
            info.pcie_frac = o.pcie_frac;
            info.spec_min_p = o.spec_min_p;
            info.spec_window = o.spec_window.c_str();
            info.conversation_cache_mib = o.conversation_cache_mib;
            info.conversation_cache_slots = o.conversation_cache_slots;
            info.conversation_cache_min_free_mib = o.conversation_cache_min_free_mib;
            info.conversation_cache_min_tokens = o.conversation_cache_min_tokens;
            info.tail_role_token = o.tail_role_token;
            info.vram_elastic = xcache.segmented() ? 1 : 0;
            info.batch_slots = o.batch;
            info.batch_mtp = (batch_mtp && o.batch >= 2) ? 1 : 0;
            info.batch_groups = o.batch > 0 ? o.batch_groups : 1;
            info.slot_cache = o.batch > 0 && o.prompt_cache > 0 ? 1 : 0;
            info.rt_ctl = 1;
            info.bias_def = 1;
            info.bias_ctx = 1;
            info.bias_think_lite = 1;
            info.cvec_loaded = O::cvec().loaded() ? 1 : 0;
            if (O::kernels_loop_runtime_active()) {   // Wave 5b: only while the loop is on, so the stock INFO line stays byte-identical when it is off
                const auto& lrc = O::kernels_loop_runtime_config();
                info.loop_mode = archi_own::q4_loop::loop_mode_name(lrc.effective_mode());
                info.loop_passes = lrc.effective_passes();
            }
            info.experts_ram = experts_ram;
            info.igc_workaround = igc_workaround.c_str();
            info.engine = O::engine_version();
            info.mtp = o.mtp.empty() ? "off" : (mtp.embedded_gguf() ? "embedded" : "external");
            std::fputs(archi_own::serve_proto::format_info(info).c_str(), stdout);
        }
        // issue #29: a request whose heartbeat (tokens, prompt chunks, verify windows) stops for this long is stuck on
        // a flag nobody will raise - end the engine with where it was, so the server starts it again instead of the
        // GPU spinning forever.  ARCHI_WATCHDOG_S=0 turns it off.  Issue #31: before it does, it reports what every
        // part was doing (stall_report), so one occurrence says where the wait is.
        {
            const char* ws = archi::env::get("ARCHI_WATCHDOG_S");
            const int limit = ws ? (int) std::strtol(ws, nullptr, 10) : 60;   // one step (a prompt layer, a verify window) takes seconds
            // #1407: while the OS is still reading the file tier (major faults / bytes read advance), a silent step is
            // slow, not stuck; it gets up to ARCHI_WATCHDOG_IO_S (default 10 x the limit) of such time. 0 = no allowance.
            const char* wio = archi::env::get("ARCHI_WATCHDOG_IO_S");
            const int io_limit = wio ? (int) std::strtol(wio, nullptr, 10) : limit * 10;
            if (limit > 0)
                std::thread([limit, io_limit] {
                    O::name_this_thread("strata-watchdog");
                    O::aux_cpus_pin_current_thread();
                    typename O::ProgressT& p = O::progress();
                    uint64_t last = p.beats.load(), ticks_at = p.ticks.load();
                    auto since = std::chrono::steady_clock::now();
                    auto io_since = since;
                    uint64_t io_last = file_tier_activity();
                    auto io_active_at = since;   // the last second the file tier was busy
                    bool io_noted = false;
                    for (;;) {
                        std::this_thread::sleep_for(std::chrono::seconds(1));
                        const auto now = std::chrono::steady_clock::now();
                        const uint64_t b = p.beats.load();
                        if (!p.busy.load() || b != last) { last = b; ticks_at = p.ticks.load(); since = now; io_since = now; io_active_at = now; io_noted = false; io_last = file_tier_activity(); continue; }
                        {   // sampled every second, also during the first `limit` seconds, so a busy file tier is seen
                            const uint64_t a = file_tier_activity();
                            if (a >= io_last + 16) io_active_at = now;   // 16 = faults + MiB read in a second: busy
                            io_last = a;
                        }
                        if (now - since < std::chrono::seconds(limit)) continue;
                        if (io_limit > limit && now - io_since < std::chrono::seconds(io_limit)) {
                            // a thrashing host has seconds with almost no reads (one thread waiting on one page while
                            // swap is written): busy within the last 10 s still counts as slow, not stuck (P2003, 46 GB)
                            if (now - io_active_at < std::chrono::seconds(10)) {
                                if (!io_noted) {
                                    io_noted = true;
                                    std::fprintf(stderr, "architec serve: no step finished for %d s, but the file tier is still being read "
                                                         "(slow storage or low RAM): waiting up to %d s in all (ARCHI_WATCHDOG_IO_S) (#1407)\n",
                                                 limit, io_limit);
                                }
                                continue;
                            }
                        }
                        // a blocking step's explicit allowance (session files): still within it, not yet stuck
                        if (O::progress_now_ms() < p.allow_until_ms.load()) continue;
                        std::fprintf(stderr, "architec serve: no progress for %d s during a request (%s) - stopping "
                                             "the engine so the server starts it again (issue #29)\n",
                                     limit, stage_text().c_str());
                        stall_report(stderr, p.ticks.load() - ticks_at);
                        std::fflush(stderr);
                        O::run_stall_hook();   // R2: write the parked conversations out before the abort
                        std::abort();
                    }
                }).detach();
        }
        O::progress_at("idle");
        O::gpu_pin_reserve_release();   // the engine is up: the pinned memory's last reserve goes back
        startup_chrono.emit_stderr(); startup_prefetcher.release_async();   // M7-4 (A1): the start-up phases, one stderr line (never stdout)
        std::fputs(archi_own::serve_proto::format_ready(o.max_context).c_str(), stdout);   // "stop": this engine honours STOP
        std::fflush(stdout);
        // Phase E1-B / E2-B: after READY the model is resident; keep it warm and arm the eviction breaker.
        // RAII: disarmed and its 64 B touch block freed on every way out of this function (QUIT, error returns).
        archi_own::eviction_guard_b70::ServeEvictionGuard<O, typename O::ArenaExpertSourceT> evict_guard(
            arena_src, O::device_info(0).integrated);
        struct BusyCtx {
            typename O::ArenaExpertSourceT* arena;
            decltype(evict_guard)* evict;
        } busy_ctx{&arena_src, &evict_guard};
        std::string line;
        int64_t rounds = 0;
        const int S = o.spec;
        ShortReadCost sr_cost;   // which way a short part of a prompt is read (see ShortReadCost)
        const int S_mtp = o.mtp_max_t > 0 ? std::min(o.mtp_max_t, S) : S;   // the MTP's windows; suffixes go up to S
        // --pipeline-windows 2 loads the drafter with 8 rows: the serial loop's chain keeps its own length
        if (use_mtp && (S_mtp < S || mtp.max_t() > S_mtp)) mtp.set_max_drafts(S_mtp - 1);
        typename O::SuffixDrafterT sfx(std::max(1, o.suffix_draft), 64, (size_t) o.max_context + 4096);
        typename O::DraftPolicyT policy(S);   // MTP or lookup window, learned over the whole process
        // ArcHitecture P9-1: ARCHI_WINDOW_SET=1,2,4,6 - the verify window sizes that run (unset = every size, as before).
        // The decode loop rounds its window to the set, the policy prices only the set's sizes, and a prompt is read in
        // windows of the set's sizes, so no graph (and no work area) is made for a size outside it.
        typename O::WindowSetT wset;
        {
            std::string werr;
            wset = O::WindowSetT::parse(archi::env::get("ARCHI_WINDOW_SET"), werr).limited(S);
            if (!werr.empty()) {
                std::fprintf(stderr, "architec serve: %s\n", werr.c_str());
                return 1;
            }
            if (wset.on()) {
                policy.set_window_set(wset);
                std::fprintf(stderr, "architec serve: ARCHI_WINDOW_SET: verify windows of %s tokens only\n", wset.str().c_str());
            }
        }
        // The vision path (--vision): GENI <max_new> <embeddings file> <id,id,...> carries images.  The file is one
        // or more strata-vision records (int32 'SVE1', n, nx, ny, n_embd, then n x n_embd floats) in prompt order;
        // each image's rows go to its run of <|image_pad|> tokens, whose M-RoPE positions are mtmd's: t = p,
        // h = p + y, w = p + x, and the text after the image continues at p + max(nx, ny).
        constexpr int64_t kImagePad = 248056;   // qwen4exp.ple.image_token_id: the PLE hash reads it for image cells
        bool mrope_identity = true;
        std::vector<float> img_rows;
        std::vector<const float*> row_ptr;
        // ---- #533: VRAM <reserve_mib>, between requests, only with --vram-elastic.  It shrinks the expert cache
        // until that much VRAM is free for other programs, or grows it back towards its full size when more than that
        // is free.  Never on its own: only this command (the server's POST /v1/vram) moves it.  A shrink gives back
        // the cache's LAST segments: the experts in their slots become CPU misses, as any expert outside the cache is,
        // and the prompt path's loan moves down to the end of what is left (a smaller chunk when it no longer fits).
        // A grow maps them again and puts each slot's expert back (or, when the adaptive tier already brought that
        // one back, the most-routed missing expert of the same layer).
        std::vector<std::pair<int32_t, int32_t>> vram_evicted;   // (residency index, slot) the shrinks took
        const int64_t chunk_full = o.prefill_chunk;              // the loan's chunk with the whole cache
        auto relend = [&]() {   // the prompt path's loan: the end of the slots left, its chunk as large as fits
            if (lend_first < 0) return;
            const int64_t live = xcache.slots();
            const archi_own::batch_sched_b70::RelendPlan rp = archi_own::batch_sched_b70::relend_plan(
                chunk_full, live, [](void* c, int64_t chunk_c) -> int64_t { return (*static_cast<std::remove_reference_t<decltype(lend_slots)>*>(c))(chunk_c); },
                &lend_slots);
            o.prefill_chunk = rp.chunk;
            lend_first = rp.lend_first;   // laid out again at the next loan
        };
        auto vram_command = [&](const std::string& cmd, std::string& e) -> bool {
            // `VRAM` alone: the reserve the engine started with (--vram-reserve-mib)
            long long reserve = 0;
            if (!archi_own::serve_proto::parse_vram_args(cmd, (long long) o.vram_reserve_mib, reserve, e)) return false;
            if (!xcache.segmented()) {
                e = "VRAM needs an engine started with --vram-elastic (--serve, one GPU with virtual memory)";
                return false;
            }
            if (!ver.wait_commit(e)) return false;
            adapt_quiesce();                         // the adaptive tier's swaps in flight land first (async too)
            if (!O::gpu_device_sync()) { e = std::string("VRAM: ") + O::gpu_last_error(); return false; }
            const auto t0 = Clock::now();
            size_t free_b = 0, total_b = 0;
            O::gpu_mem_info(&free_b, &total_b);
            const int64_t want_free = (int64_t) reserve << 20, mapped = xcache.mapped_bytes();
            const int64_t before = xcache.slots();
            // what stays at least: the prompt path's smallest loan (256 tokens) and the 128 slots it must leave
            // (the resize decision, the eviction and the regrow order: own/runtime/batch_scheduler_b70.hpp)
            namespace bs70 = archi_own::batch_sched_b70;
            const int64_t floor_slots = bs70::vram_floor_slots(xcache.full_slots(), lend_first >= 0,
                                                               lend_first < 0 ? 0 : lend_slots(256));
            const bs70::VramPlan vplan = bs70::plan_vram((int64_t) free_b, want_free, mapped, xcache.full_bytes(),
                                                         xcache.bytes_of(floor_slots));
            std::string note = vplan.note;
            if (vplan.action == bs70::VramAction::Shrink) {
                if (!xcache.shrink(vplan.target, e)) return false;
                bs70::evict_above(host_res, xcache.slots(), vram_evicted);
                res_upload();
            } else if (vplan.action == bs70::VramAction::Grow) {
                std::string gerr;
                if (!xcache.grow(vplan.target, gerr)) note = " (" + gerr + ")";
                const int64_t live = xcache.slots();
                std::string ferr;
                struct RegrowCtx {
                    decltype(srcp)& srcp; decltype(fill_tmp)& fill_tmp; typename O::ExpertCacheT& xcache;
                    std::string& ferr; int64_t n_expert; archi_own::q4_uma_io::DirectColdReader* uma_io;
                } regrow_ctx{srcp, fill_tmp, xcache, ferr, g.n_expert, uma_slab_io.is_open() ? &uma_slab_io : nullptr};
                bs70::RegrowOps regrow;
                regrow.ctx = &regrow_ctx;
                regrow.fill = [](void* c, int64_t layer, int64_t pick, int32_t slot) -> bool {
                    auto& x = *static_cast<RegrowCtx*>(c);
                    const int64_t eidx = pick % x.n_expert;
                    const size_t nb = (size_t) O::expert_layout().blob_bytes(layer);
                    if (x.uma_io != nullptr && x.uma_io->is_open()) {
                        uint8_t* dst = x.xcache.device_slot(slot);
                        if (dst != nullptr && x.uma_io->read_at(O::expert_layout().blob_offset(layer, eidx), nb, dst))
                            return true;
                    }
                    const uint8_t* b = blob_to_copy(x.srcp, layer, eidx, x.fill_tmp);
                    return b != nullptr && x.xcache.fill_slot_queued(slot, b, x.ferr, (int64_t) nb);
                };
                if (!bs70::plan_regrow(regrow, host_res, drive.d.usage, g.n_expert, live, vram_evicted)) {
                    e = "VRAM: refilling the cache failed: " + ferr;
                    return false;
                }
                if (!xcache.sync_queued(ferr)) { e = "VRAM: " + ferr; return false; }
                res_upload();
            }
            relend();
            O::gpu_mem_info(&free_b, &total_b);
            std::fprintf(stderr, "architec serve: VRAM %lld MiB kept free: the expert cache %lld -> %lld of %lld slots "
                                 "(%.2f of %.2f GiB), %lld MiB free now, prompt chunk %lld, in %.0f ms%s\n",
                         reserve, (long long) before, (long long) xcache.slots(), (long long) xcache.full_slots(),
                         (double) xcache.mapped_bytes() / 1073741824.0, (double) xcache.full_bytes() / 1073741824.0,
                         (long long) (free_b >> 20), (long long) o.prefill_chunk,
                         std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), note.c_str());
            std::fputs(archi_own::serve_proto::format_vram(
                           reserve, (long long) xcache.slots(), (long long) xcache.full_slots(),
                           (long long) (xcache.mapped_bytes() >> 20), (long long) (xcache.full_bytes() >> 20),
                           (long long) (free_b >> 20), (long long) o.prefill_chunk).c_str(), stdout);
            return true;
        };
        // ---- --batch (upstream PR #559, #465): the slots of the batch windows
        struct BSlot {
            bool active = false, stop = false;
            int32_t x = 0;                 ///< the token the next window feeds (not yet in the slot's state)
            std::array<int32_t, O::kVerifyMaxT> draft{};   ///< --batch-mtp: the slot's next proposal
            bool draft_ready = false;
            bool mtp_degraded = false;     ///< Wave 5a (P0-3): non-MTP fallback active for this slot's current request
            int64_t p = 0;                 ///< its position
            int64_t produced = 0, max_new = 0;
            Clock::time_point t0;
            // the slot's own conversation cache (#465): the tokens its session holds (the prompt, then every token a
            // window fed).  Kept when the request ends (`cached`), so the next turn of that conversation continues from
            // it instead of reading its history again (see `slot_source` in the request path).
            std::vector<int32_t> ids;
            bool cached = false;           ///< idle, and its session still holds `ids`
            bool cvec = true;              ///< the control vector setting `ids` were read with
            float cvec_scale = 1.0f;       ///< continuous R2 scale this slot was admitted / read with
            float cvec_scale2 = 1.0f;      ///< Rank-2 second-axis multiplier this slot was admitted / read with
            bool img = false;              ///< the conversation has pictures (never reused from the slot)
            // the checkpoint its prompt read took at the last turn boundary (the history before the new turn's
            // header): a client's next turn renders the history again WITHOUT this reply's thinking, so it matches
            // the slot's tokens only up to there - the slot's K/V up to it plus this state continue from it
            std::vector<ConvCheckpoint> checks;
            // a prompt read that gave way to a waiting request (BYIELD): `ids` is the part read so far, and the same
            // request continues from it (the read goes on with the same chunks; `from0`: it had started at token 0)
            bool partial = false, partial_from0 = false;
            // #879: it was running when non-finite logits dropped the cached state; its state may have started from
            // that state (a checkpoint, a parked conversation), so it is not kept as a cache when it ends
            bool tainted = false;
            // Wave 3c: the slot's OWN Language Guard / penalty state and dynamic draft length (set at BGEN admission, cleared
            // when the slot ends).  Nothing here is shared between slots.
            bool has_bias = false;         ///< a bias vector (manual logit_bias and / or the guard's) is armed for it
            bool has_guard_bias = false;   ///< ... and it is the guard's: its scale follows lg_phase
            bool has_ctx_bias = false;     ///< the context-dependent penalty is armed
            float ctx_bias_pen = 0.0f;
            archi_own::lang_guard::LangGuardPhaseTracker lg_phase;   ///< advanced with every token the slot emits
            std::vector<float> guard_bias; ///< the vector lg_phase's auto-relax reads (outlives the request that made it)
            int pen_last_n = 0;            ///< the request's penalty window (0: no penalties)
            int32_t draft_count = 0;       ///< proposals in `draft` (--batch-mtp, 1..spec-1)
            int64_t drafts_accepted = 0, drafts_offered = 0;
        };
        std::vector<BSlot> bs((size_t) std::max(o.batch, 0));
        size_t batch_next_slot = 0;   // Wave 3c: select_rows_q4's round-robin cursor
        // timing of the batch windows since the slots were last all idle (one stderr line then)
        double bt_run = 0, bt_commit = 0, bt_emit = 0, bt_wait0 = 0, bt_pool0 = 0;
        int64_t bt_windows = 0, bt_rows = 0, bt_accepted = 0;   // bt_accepted: --batch-mtp proposals taken
        // the adaptive VRAM tier in batch windows (upstream e989c671): the windows seen (--adapt-every counts them),
        // and since the last timing line its rounds, the experts it swapped in and the ms a window waited for it
        int64_t ba_window = 0, bt_adapt_rounds = 0, bt_adapt_swaps = 0;
        double bt_adapt_wait = 0;
        bool in_prompt_read = false;   // batch_step runs between a prompt's chunks: the adaptive tier stands still then
        int64_t bt_a_rounds0 = 0, bt_a_swapped0 = 0;   // the asynchronous tier's counters when the timed windows began
        Clock::time_point bt_start = Clock::now();
        int admit_slot = -1;               ///< the slot the request being read will continue in (BGEN)
        long long admit_max_new = 0;
        auto batch_on = [&] { for (const BSlot& b : bs) if (b.active) return true; return false; };
        // the session a request just left behind (its prompt and first token) -> slot b's session
        // (a layer split: each GPU's session -> its own slot session, on that GPU; LAYER SPLIT, same process only)
        auto copy_to_slot = [&](int b, const std::vector<int32_t>& ids, std::string& e) -> bool {
            const int64_t upto = (int64_t) ids.size();
            auto one = [&](int dev, typename O::SessionStateT& from, typename O::SessionStateT& to) -> bool {
                const typename O::OnDeviceT on(dev);
                if (!O::gpu_device_sync()) { e = "batch admission: device sync failed"; return false; }
                typename O::ConversationCheckpointT ck;
                ck.ids = ids;
                if (!O::conversation_checkpoint_save(ck, from, g, e) ||
                    !O::conversation_checkpoint_restore(ck, to, g, e))
                    return false;
                for (int64_t j = from.qsa_ord0; j < from.qsa_ord0 + from.qsa_alloc; ++j) {   // the owned layers
                    typename O::ConversationKvT img;
                    if (!O::conversation_kv_save(img, from.qsa_states[j], g, upto, true, e)) return false;
                    if (!O::gpu_device_sync()) { e = "batch admission: device sync failed"; return false; }
                    if (!O::conversation_kv_restore(img, to.qsa_states[j], g, upto, true, e)) return false;
                }
                if (!O::gpu_device_sync()) { e = "batch admission: device sync failed"; return false; }
                return true;
            };
            if (!one(0, ss, *bslot_ss[(size_t) b])) return false;
            for (auto& stp : stages)
                if (!one(stp->dev, stp->ss, *stp->bslots[(size_t) b])) return false;
            if (batch_mtp) {   // the prompt read built the main drafter's K/V: the slot's drafter continues from it
                const typename O::OnDeviceT on_mtp(mtp.device());   // both drafters' K/V (the last stage's GPU)
                typename O::ConversationKvT image;
                if (!mtp.idle(e) || !slot_mtp[(size_t) b]->idle(e) ||
                    !O::conversation_kv_save(image, mtp.kv_state(), draft_geometry, upto, false, e) ||
                    !O::conversation_kv_restore(image, slot_mtp[(size_t) b]->kv_state(), draft_geometry, upto,
                                                           false, e) ||
                    !O::gpu_device_sync())
                    return false;
                slot_mtp[(size_t) b]->set_prompt_len(upto);
            }
            return true;
        };
        // slot b's session -> the main one (the reverse of copy_to_slot): a request that continues the conversation an
        // idle slot holds reads on from there.  `at`: one of the slot's checkpoints - only the K/V up to it is copied
        // and its state restored instead
        auto copy_from_slot = [&](int b, const ConvCheckpoint* at, std::string& e) -> bool {
            const int64_t upto = at != nullptr ? (int64_t) at->ids.size() : (int64_t) bs[(size_t) b].ids.size();
            typename O::SessionStateT& from = *bslot_ss[(size_t) b];
            if (!O::gpu_device_sync()) { e = "batch slot restore: device sync failed"; return false; }
            if (at != nullptr) {
                if (!O::conversation_checkpoint_restore(*at, ss, g, e)) return false;
            } else {
                typename O::ConversationCheckpointT ck;
                ck.ids = bs[(size_t) b].ids;
                if (!O::conversation_checkpoint_save(ck, from, g, e) ||
                    !O::conversation_checkpoint_restore(ck, ss, g, e))
                    return false;
            }
            for (int64_t j = from.qsa_ord0; j < from.qsa_ord0 + from.qsa_alloc; ++j) {
                typename O::ConversationKvT img;
                if (!O::conversation_kv_save(img, from.qsa_states[j], g, upto, true, e)) return false;
                if (!O::gpu_device_sync()) { e = "batch slot restore: device sync failed"; return false; }
                if (!O::conversation_kv_restore(img, ss.qsa_states[j], g, upto, true, e)) return false;
            }
            if (!O::gpu_device_sync()) { e = "batch slot restore: device sync failed"; return false; }
            if (batch_mtp) {   // a returning request resumes from its slot's draft K/V
                const typename O::OnDeviceT on_mtp(mtp.device());
                typename O::ConversationKvT image;
                if (!slot_mtp[(size_t) b]->idle(e) || !mtp.idle(e) ||
                    !O::conversation_kv_save(image, slot_mtp[(size_t) b]->kv_state(), draft_geometry, upto,
                                                        false, e) ||
                    !O::conversation_kv_restore(image, mtp.kv_state(), draft_geometry, upto, false, e) ||
                    !O::gpu_device_sync())
                    return false;
                mtp.set_prompt_len(upto);
            }
            return true;
        };
        // one batch window over the active slots only (row t is the t-th active slot): an idle slot is not touched,
        // so it keeps the conversation it holds (#465)
        archi_own::batch_sched_b70::BatchRowPicker batch_picker;   // (was the `static size_t next_slot` of batch_step)
        auto batch_step = [&]() -> bool {
            int S = 0;
            int rows[O::kVerifyMaxT] = {};
            int32_t tok[O::kVerifyMaxT] = {}, outb[O::kVerifyMaxT] = {};
            int64_t pos[O::kVerifyMaxT] = {};
            // --batch-mtp: each slot takes two rows (its token and its proposal), the slots rotating when more are
            // active than a window holds
            int first[O::kVerifyMaxT] = {}, active[O::kVerifyMaxT] = {}, span[O::kVerifyMaxT] = {};
            // Wave 3c: a slot takes 1 + k rows (its token and k proposals, k from the number of active slots) and the slots
            // rotate when more are active than a window holds: own/q4/runtime/batch_scheduler_q4.hpp
            static const bool allow_multi = archi_own::batch_sched_q4::multi_draft_enabled();
            const archi_own::batch_sched_q4::MultiRowSelect rsel = archi_own::batch_sched_q4::select_rows_q4(
                bs, batch_mtp, o.spec, O::kVerifyMaxT, allow_multi, batch_next_slot, rows, tok, pos, first, span, active);
            if (!rsel.ok) {
                std::fputs(archi_own::serve_proto::format_err("batch MTP: a live slot has no draft").c_str(), stdout);
                return false;
            }
            S = rsel.S;
            const int A = rsel.A;
            if (S == 0) return true;
            const bool was_busy = O::progress().busy.load();
            O::progress().busy.store(true);
            drive.d.failed = false;
            apply_pending(false);
            // --adapt-async: the round in flight moves on a step when its job and copies are done, or a due round
            // starts (upstream 495dc436).  Never between a prompt's chunks (its loan of cache slots reads the tables);
            // a request drains the round before its prompt lends any slot.  The table changes and uploads are this
            // thread's; the copies are on the helper thread and the cards' refill streams.
            if (ajob && !in_prompt_read) {
                const Clock::time_point ta = Clock::now();
                if (!adapt_tick(false)) {
                    std::fputs(archi_own::serve_proto::format_err("an adaptive refill failed").c_str(), stdout);
                    return false;
                }
                bt_adapt_wait += std::chrono::duration<double, std::milli>(Clock::now() - ta).count();
            }
            if (bt_windows == 0) {
                bt_start = Clock::now();
                bt_wait0 = ver.ms_wait; bt_pool0 = ver.ms_pool;
                bt_a_rounds0 = adapt_ctl.rounds();
                bt_a_swapped0 = adapt_ctl.swapped();
            }
            // Wave 3c: the penalty history of a slot with repetition / frequency / presence penalties: its last tokens, the one
            // this window feeds (sl.x) included.  (Rows after a slot's first see this same history, not the proposals before
            // them: a proposal the target does not pick is dropped anyway.)
            for (int a = 0; a < A; ++a) {
                const BSlot& psl = bs[(size_t) active[a]];
                if (psl.pen_last_n <= 0) continue;
                int32_t rec[256];
                const size_t want = (size_t) std::min(psl.pen_last_n, 256);
                const size_t from_ids = std::min(want > 0 ? want - 1 : (size_t) 0, psl.ids.size());
                size_t nr = 0;
                for (size_t i = psl.ids.size() - from_ids; i < psl.ids.size(); ++i) rec[nr++] = psl.ids[i];
                rec[nr++] = psl.x;
                if (!stage_ver(n_stages - 1).set_slot_recent(active[a], rec, (int) nr, err)) {
                    std::fputs(archi_own::serve_proto::format_err(err).c_str(), stdout);
                    return false;
                }
            }
            const Clock::time_point w0 = Clock::now();
            if (!ver.run_slot_rows(rows, S, tok, pos, win_pool_fn, win_pool_user, outb, err) || drive.d.failed) {
                std::fputs(archi_own::serve_proto::format_err(drive.d.failed && drive.d.fail ? drive.d.fail : err.c_str()).c_str(),
                           stdout);
                return false;
            }
            const Clock::time_point w1 = Clock::now();
            // The adaptive VRAM tier, as the solo loop runs it (upstream e989c671): every --adapt-every windows, on a
            // thread beside the commit, the emits and the drafts.  Every stage's window has finished here, and nothing
            // in flight reads the slots a swap overwrites; the swaps land (apply_pending) before this window ends, so
            // a prompt chunk read between windows, its loan of cache slots and a K/V growth never meet swaps in flight.
            // Not between a prompt's chunks: its loan marks the lent experts missing until it is given back, and a
            // swap would move one of them into a second slot (upstream 495dc436).
            struct AdaptRun {
                std::thread th;
                bool ok = true;
                ~AdaptRun() { if (th.joinable()) th.join(); }   // an error return below still joins it
            } adapt_run;
            if (!drive.d.usage.empty() && !ajob && !in_prompt_read && (++ba_window % o.adapt_every) == 0 &&
                pending.empty())
                adapt_run.th = std::thread([&] {
                    O::name_this_thread("architec-adapt");
                    adapt_run.ok = adapt();
                });
            // Wave 3c: each slot keeps the longest prefix of its rows the target confirmed (1..span): row j's pick is kept while it
            // equals the proposal fed to row j + 1 (batch_sched_q4::decide_keep_multi; EOS / max_new / context / stop bounded)
            std::vector<int> keep(bs.size(), 0);
            for (int a = 0; a < A; ++a) {
                const int b = active[a];
                const BSlot& sl = bs[(size_t) b];
                keep[(size_t) b] = archi_own::batch_sched_q4::decide_keep_multi(
                    batch_mtp, outb, tok, first[a], span[a], o.eos_ids, sl.stop, sl.produced, sl.max_new, sl.p, o.max_context);
            }
            if (!(batch_mtp ? ver.commit_slot_prefixes(keep.data(), err) : ver.commit_slots(err))) {
                std::fputs(archi_own::serve_proto::format_err(err).c_str(), stdout);
                return false;
            }
            const Clock::time_point w2 = Clock::now();
            auto msd = [](Clock::time_point a0, Clock::time_point b0) { return std::chrono::duration<double, std::milli>(b0 - a0).count(); };
            bt_run += msd(w0, w1);
            bt_commit += msd(w1, w2);
            ++bt_windows;
            for (int a = 0; a < A; ++a) {
                bt_rows += keep[(size_t) active[a]];
                bt_accepted += keep[(size_t) active[a]] - 1;
                if (batch_mtp) {
                    BSlot& osl = bs[(size_t) active[a]];
                    osl.drafts_offered += span[a] - 1;
                    osl.drafts_accepted += keep[(size_t) active[a]] - 1;
                }
            }
            // Wave 3c: a slot's guard and drafter bindings end with it (no state leaks into the request that takes the slot next)
            auto release_slot_guard = [&](int b) {
                stage_ver(n_stages - 1).clear_slot_lang_guard(b);
                for (int st = 0; st < n_stages; ++st) stage_ver(st).set_slot_cvec_scale(b, 0.0f);
                BSlot& rs = bs[(size_t) b];
                rs.lg_phase.reset_inactive();
                rs.has_bias = rs.has_guard_bias = rs.has_ctx_bias = false;
                rs.ctx_bias_pen = 0.0f;
                rs.pen_last_n = 0;
                rs.mtp_degraded = false;
                rs.draft_ready = false;
                rs.draft_count = 0;
                rs.guard_bias.clear();
                if (batch_mtp) {
                    slot_mtp[(size_t) b]->set_draft_bias(nullptr, nullptr, nullptr);
                    slot_mtp[(size_t) b]->set_draft_ctx_bias(nullptr, nullptr, nullptr, nullptr);
                }
            };
            for (int a = 0; a < A; ++a) {
                const int b = active[a];
                BSlot& sl = bs[(size_t) b];
                bool nf = false;   // #879: a row of this slot held non-finite logits: the slot ends, nothing emitted
                for (int r = first[a]; r < first[a] + span[a]; ++r) nf = nf || ver.nonfinite_in(r);
                if (nf) {
                    std::fprintf(stderr, "architec batch: non-finite logits (#879) in slot %d at position %lld: it ends "
                                         "(BDONE nonfinite) and the next request reads its prompt from token 0\n", b,
                                 (long long) pos[first[a]]);
                    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - sl.t0).count();
                    std::fputs(archi_own::serve_proto::format_bdone(b, (long long) sl.produced, "nonfinite", ms).c_str(), stdout);
                    sl.active = false;
                    sl.cached = false;
                    sl.checks.clear();
                    release_slot_guard(b);
                    nan_flush = true;
                    continue;
                }
                for (int j = 0; j < keep[(size_t) b]; ++j) {
                    const int32_t y = outb[first[a] + j];
                    sl.ids.push_back(tok[first[a] + j]);   // the window fed it: the slot's session holds it now
                    std::fputs(archi_own::serve_proto::format_bt(b, (int) y).c_str(), stdout);
                    ++sl.produced;
                    if (sl.has_guard_bias || sl.has_ctx_bias) sl.lg_phase.on_token(y);   // this slot's own phase machine
                    const bool eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) y) != o.eos_ids.end();
                    const char* fin = archi_own::batch_sched_b70::finish_reason(eos, sl.stop, sl.produced, sl.max_new, sl.p, o.max_context);
                    if (fin != nullptr) {
                        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - sl.t0).count();
                        std::fputs(archi_own::serve_proto::format_bdone(b, (long long) sl.produced, fin, ms).c_str(), stdout);
                        sl.active = false;
                        sl.cached = o.prompt_cache > 0 && !sl.img && !sl.tainted;   // its session holds sl.ids
                        release_slot_guard(b);
                        break;
                    }
                    sl.x = y;
                    sl.p += 1;
                }
                if (sl.active && (sl.has_guard_bias || sl.has_ctx_bias)) {   // the scales of the slot's next window (verifier and drafter)
                    const float nbs = sl.has_bias ? (sl.has_guard_bias ? sl.lg_phase.active_scale() : 1.0f) : 0.0f;
                    const float ncs = sl.has_ctx_bias ? sl.lg_phase.active_ctx_scale() : 0.0f;
                    stage_ver(n_stages - 1).set_slot_rt_scales(b, nbs, ncs);
                }
            }
            if (batch_mtp) {
                // the slots still running after this window decide how many proposals each offers in the next one
                int n_rem_active = 0;
                for (const BSlot& rs : bs) n_rem_active += rs.active ? 1 : 0;
                const int k_next = archi_own::batch_sched_q4::plan_slot_draft_budget(n_rem_active, o.spec, O::kVerifyMaxT, allow_multi);
                for (int a = 0; a < A; ++a) {
                    const int b = active[a];
                    BSlot& sl = bs[(size_t) b];
                    if (!sl.active) continue;
                    if (sl.mtp_degraded) {
                        sl.draft_count = 0;
                        sl.draft_ready = false;
                        continue;
                    }
                    // the slot's next proposals from the rows it just kept: the last stage's final rows (final_R_all follows the
                    // chain), on the drafter's GPU
                    const typename O::OnDeviceT on_slot_mtp(slot_mtp[(size_t) b]->device());
                    const size_t stride = (size_t) g.hc * (size_t) g.n_embd;
                    int n_got = 0;
                    slot_mtp[(size_t) b]->set_max_drafts(k_next);
                    if (!O::gpu_copy_async(slot_mtp_rows[(size_t) b], ver.final_R_all() + (size_t) first[a] * stride,
                                           (size_t) span[a] * stride * sizeof(float), slot_mtp[(size_t) b]->stream()) ||
                        !slot_mtp[(size_t) b]->draft(span[a], outb + first[a], pos[first[a]], keep[(size_t) b] - 1,
                                                     sl.draft.data(), err, nullptr, {}, &n_got)) {
                        // Wave 5a (P0-3): never kill the serve process or peer slots on an MTP draft failure;
                        // degrade this slot cleanly to non-MTP for the rest of its request.
                        std::fprintf(stderr, "architec batch: WARNING: MTP draft for slot %d failed (%s); degrading slot to non-MTP\n",
                                     b, err.c_str());
                        err.clear();
                        sl.draft_count = 0;
                        sl.draft_ready = false;
                        sl.mtp_degraded = true;
                        continue;
                    }
                    sl.draft_count = std::max(1, std::min(n_got, k_next));
                    sl.draft_ready = true;
                }
            }
            std::fflush(stdout);
            bt_emit += msd(w2, Clock::now());
            if (adapt_run.th.joinable()) {
                const Clock::time_point wa = Clock::now();
                adapt_run.th.join();
                if (!adapt_run.ok) {
                    std::fputs(archi_own::serve_proto::format_err("an adaptive refill failed").c_str(), stdout);
                    return false;
                }
                ++bt_adapt_rounds;
                bt_adapt_swaps += (int64_t) pending.size();
                apply_pending(true);   // the copies land and the tables follow (the next window plans from them)
                bt_adapt_wait += msd(wa, Clock::now());
            }
            O::progress().busy.store(was_busy);
            if (!batch_on() && bt_windows > 0) {
                const double w = (double) bt_windows, wall = msd(bt_start, Clock::now());
                char adapt_txt[112] = "";
                if (!drive.d.usage.empty() && ajob)
                    std::snprintf(adapt_txt, sizeof adapt_txt,
                                  "; adaptive tier (async): %lld rounds started, %lld experts swapped in",
                                  (long long) (adapt_ctl.rounds() - bt_a_rounds0), (long long) (adapt_ctl.swapped() - bt_a_swapped0));
                else if (!drive.d.usage.empty())
                    std::snprintf(adapt_txt, sizeof adapt_txt, "; adaptive tier: %lld rounds, %lld experts swapped in",
                                  (long long) bt_adapt_rounds, (long long) bt_adapt_swaps);
                std::fprintf(stderr, "architec batch: %lld windows, avg %.2f rows, %.2f ms/window = run %.2f (GPU-reach wait "
                                     "%.2f + CPU experts %.2f) + commit %.2f + emit %.2f + adapt wait %.2f%s; "
                                     "%.1f rows/s over %.0f ms of wall time (admissions included)\n",
                             (long long) bt_windows, (double) bt_rows / w,
                             (bt_run + bt_commit + bt_emit + bt_adapt_wait) / w, bt_run / w,
                             (ver.ms_wait - bt_wait0) / w, (ver.ms_pool - bt_pool0) / w, bt_commit / w, bt_emit / w,
                             bt_adapt_wait / w, adapt_txt, 1000.0 * (double) bt_rows / std::max(wall, 1e-9), wall);
                // each slot-window offers one proposal and yields 1 + (accepted) tokens (upstream 70fc0ba4)
                if (batch_mtp)
                    std::fprintf(stderr, "architec batch: MTP proposals accepted %lld of %lld (%.1f%%)\n",
                                 (long long) bt_accepted, (long long) (bt_rows - bt_accepted),
                                 100.0 * (double) bt_accepted / (double) std::max<int64_t>(bt_rows - bt_accepted, 1));
                bt_run = bt_commit = bt_emit = bt_adapt_wait = 0;
                bt_windows = bt_rows = bt_accepted = bt_adapt_rounds = bt_adapt_swaps = 0;
            }
            return true;
        };
        // ---- --batch-groups: the slot groups pipelined through the stages (upstream PR #559).  A group's window runs
        // on one stage at a time, its commit right behind it; when it is done there it moves to the next stage, and the
        // stage it left takes the next group.  Each stage on its own GPU, so the GPUs work on different groups at once.
        // LAYER SPLIT, same process only: this loop launches and polls every stage's verifier itself (the rows between
        // stages go through StageLink::rows).
        const int n_pipe = n_stages;   // (--batch-groups was checked against the split when it was resolved)
        const bool piped = o.batch > 0 && o.batch_groups > 1;
        const int GS = piped ? o.batch / o.batch_groups : o.batch;
        // --batch-cpu-split (experimental): stage 1's CPU experts through a Drive and a pool of their own, and each
        // stage's windows served by a host thread of its own, so the two stages' CPU work runs at once.
        // LAYER SPLIT, same process only.
        const bool pipe_threads = piped && pool1 != nullptr && n_pipe == 2;
        Drive drive1 = drive;
        drive1.d.pool = pool1.get();
        SplitDrive split_drive1 = split_drive;
        split_drive1.base = &drive1;
        // M7-4 (B3): the stage threads, the groups and the turn rules are archi_own::batch_sched_b70::StagePoller / PipeScheduler
        // (own/runtime/batch_scheduler_b70.hpp); what follows is the engine's side.
        static_assert(O::kVerifyMaxT <= archi_own::batch_sched_b70::kPipeMaxRows, "a group's rows");
        struct PollCtx {
            decltype(stage_ver)& sv;
            int k;
            typename O::PoolMultiFnT pool_fn;
            void* user;
        };
        std::vector<std::unique_ptr<PollCtx>> spoll_ctx;   // before spoll: the threads end first
        std::vector<std::unique_ptr<archi_own::batch_sched_b70::StagePoller>> spoll;
        if (pipe_threads)
            for (int k = 0; k < n_pipe; ++k) {
                void* user = k == 0 ? (void*) &split_drive : (void*) &split_drive1;
                spoll_ctx.push_back(std::make_unique<PollCtx>(PollCtx{stage_ver, k, win_pool_fn, user}));
                spoll.push_back(std::make_unique<archi_own::batch_sched_b70::StagePoller>());
                spoll.back()->start([](void* c, std::string& e) -> int {
                    auto& x = *static_cast<PollCtx*>(c);
                    return x.sv(x.k).batch_poll(x.pool_fn, x.user, e);
                }, spoll_ctx.back().get());
            }
        std::vector<double> pipe_pool0((size_t) n_pipe, 0.0);   // each stage's CPU-expert time at the run's start
        if (piped)
            std::fprintf(stderr, "architec serve: --batch %d in %d groups of %d, pipelined through %d GPUs\n", o.batch,
                         o.batch_groups, GS, n_pipe);
        struct PipeCtx {
            std::vector<BSlot>& bs;
            int GS, n_pipe;
            bool pipe_threads;
            decltype(spoll)& spoll;
            decltype(stage_ver)& stage_ver_fn;
            typename O::PoolMultiFnT win_pool_fn;
            void* win_pool_user;
            decltype(apply_pending)& apply_pending_fn;
            decltype(batch_on)& batch_on_fn;
            Drive& drive;
            Drive& drive1;
            const Options& o;
            Clock::time_point& bt_start;
            int64_t& bt_windows;
            int64_t& bt_rows;
            std::vector<double>& pipe_pool0;
        } pipe_ctx{bs, GS, n_pipe, pipe_threads, spoll, stage_ver, win_pool_fn, win_pool_user, apply_pending, batch_on,
                   drive, drive1, o, bt_start, bt_windows, bt_rows, pipe_pool0};
        archi_own::batch_sched_b70::PipeOps pipe_ops;
        pipe_ops.ctx = &pipe_ctx;
        pipe_ops.turn_begin = [](void* c, bool any_inflight) {
            auto& x = *static_cast<PipeCtx*>(c);
            if (x.bt_windows == 0 && !any_inflight) {
                x.bt_start = Clock::now();
                for (int k = 0; k < x.n_pipe; ++k) x.pipe_pool0[(size_t) k] = x.stage_ver_fn(k).ms_pool;
            }
        };
        pipe_ops.poll = [](void* c, int k, std::string& err_out) -> int {
            auto& x = *static_cast<PipeCtx*>(c);
            if (x.pipe_threads) {
                auto& sp = *x.spoll[(size_t) k];
                const int r = sp.result.load();
                if (r < 0) err_out = sp.error();
                if (r == 1) sp.result.store(2);
                return r;
            }
            return x.stage_ver_fn(k).batch_poll(x.win_pool_fn, x.win_pool_user, err_out);
        };
        pipe_ops.group_done = [](void* c, int gi, int S_g) {   // the last stage: the group's picks
            auto& x = *static_cast<PipeCtx*>(c);
            const int32_t* outb = x.stage_ver_fn(x.n_pipe - 1).batch_out();
            for (int t = 0; t < S_g; ++t) {
                const int b = gi * x.GS + t;
                BSlot& sl = x.bs[(size_t) b];
                if (!sl.active) continue;
                const int32_t y = outb[t];
                sl.ids.push_back(sl.x);    // the window fed it: the slot's session holds it now
                std::fputs(archi_own::serve_proto::format_bt(b, (int) y).c_str(), stdout);
                ++sl.produced;
                ++x.bt_rows;
                const bool eos = std::find(x.o.eos_ids.begin(), x.o.eos_ids.end(), (int64_t) y) != x.o.eos_ids.end();
                const char* fin = archi_own::batch_sched_b70::finish_reason(eos, sl.stop, sl.produced, sl.max_new, sl.p, x.o.max_context);
                if (fin != nullptr) {
                    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - sl.t0).count();
                    std::fputs(archi_own::serve_proto::format_bdone(b, (long long) sl.produced, fin, ms).c_str(), stdout);
                    sl.active = false;
                    // a pipelined slot is a cache again, so a request left alone in its slot goes back to the
                    // solo path with its drafts (upstream fc844436, #857): its state is final once its last window
                    // has left the last stage, and a later group window whose pad row writes it clears the flag
                    // where the group starts
                    sl.cached = x.o.prompt_cache > 0 && !sl.img;
                } else {
                    sl.x = y;
                    sl.p += 1;
                }
            }
            std::fflush(stdout);
            ++x.bt_windows;
        };
        pipe_ops.slot_active = [](void* c, int b) -> bool { return static_cast<PipeCtx*>(c)->bs[(size_t) b].active; };
        pipe_ops.group_prepare = [](void* c, int gi, archi_own::batch_sched_b70::PGroup& G) {
            auto& x = *static_cast<PipeCtx*>(c);
            for (int t = 0; t < G.S; ++t) {
                BSlot& sl = x.bs[(size_t) gi * (size_t) x.GS + (size_t) t];
                G.tok[t] = sl.active ? sl.x : 0;
                G.pos[t] = sl.active ? sl.p : 0;
                if (!sl.active) sl.cached = false;   // its pad row writes its state
            }
            x.drive.d.failed = false;
            x.apply_pending_fn(false);
        };
        pipe_ops.launch = [](void* c, int k, int gi, const archi_own::batch_sched_b70::PGroup& G, std::string& err_out) -> bool {
            auto& x = *static_cast<PipeCtx*>(c);
            O::progress().busy.store(true);
            return x.stage_ver_fn(k).batch_launch(gi * x.GS, G.S, G.tok, G.pos, err_out);
        };
        pipe_ops.launched = [](void* c, int k) {
            auto& x = *static_cast<PipeCtx*>(c);
            if (x.pipe_threads) x.spoll[(size_t) k]->trigger();   // the stage's thread serves the window from here
        };
        pipe_ops.report_error = [](void*, const std::string& m) { std::fputs(archi_own::serve_proto::format_err(m).c_str(), stdout); };
        pipe_ops.pool_failed = [](void* c, std::string& m) -> bool {
            auto& x = *static_cast<PipeCtx*>(c);
            if (!(x.drive.d.failed || x.drive1.d.failed)) return false;
            const char* f = x.drive.d.failed ? x.drive.d.fail : x.drive1.d.fail;
            m = f ? f : "the expert pool failed";
            return true;
        };
        pipe_ops.turn_end = [](void* c, bool no_inflight) {
            auto& x = *static_cast<PipeCtx*>(c);
            if (!(no_inflight && !x.batch_on_fn() && x.bt_windows > 0)) return;   // all idle: one timing line
            const double wall = std::chrono::duration<double, std::milli>(Clock::now() - x.bt_start).count();
            std::fprintf(stderr,
                         "architec batch (pipelined, %d groups of %d): %lld group-steps, %lld rows in %.0f ms = %.1f "
                         "rows/s (admissions included)\n", x.o.batch_groups, x.GS, (long long) x.bt_windows,
                         (long long) x.bt_rows, wall, 1000.0 * (double) x.bt_rows / std::max(wall, 1e-9));
            // the host thread serves every stage's CPU experts in turn: how much of the wall time that took
            std::string pools;
            for (int k = 0; k < x.n_pipe; ++k)
                pools += " " + std::to_string((int) (x.stage_ver_fn(k).ms_pool - x.pipe_pool0[(size_t) k])) + " ms";
            std::fprintf(stderr, "architec batch (pipelined): CPU experts per stage:%s of %.0f ms\n", pools.c_str(), wall);
            if (x.pipe_threads) {   // stage 1's routing counts go back to the one the adaptive tier reads
                for (size_t i = 0; i < x.drive.d.usage.size() && i < x.drive1.d.usage.size(); ++i) {
                    x.drive.d.usage[i] += x.drive1.d.usage[i];
                    x.drive1.d.usage[i] = 0.0f;
                }
            }
            x.bt_windows = x.bt_rows = 0;
            O::progress().busy.store(false);
        };
        archi_own::batch_sched_b70::PipeScheduler pipe_sched(n_pipe, piped ? o.batch_groups : 0, GS, pipe_ops);
        auto pipe_inflight = [&] { return pipe_sched.inflight(); };
        // one turn: serve every running stage, hand finished groups on, start what can start
        auto pump = [&](bool may_start) -> bool { return pipe_sched.pump(may_start); };
        auto pipe_drain = [&]() -> bool { return pipe_sched.drain(); };
        struct ServeLoopCtx {
            decltype(batch_on)& batch_on_fn;
            bool piped;
            decltype(pipe_inflight)& pipe_inflight_fn;
            decltype(pump)& pump_fn;
            decltype(batch_step)& batch_step_fn;
            bool pipe_threads;
            decltype(pipe_drain)& pipe_drain_fn;
            std::vector<BSlot>& bs;
            decltype(adapt_tick)& adapt_tick_fn;
            int& admit_slot;
            long long& admit_max_new;
            const Options& o;
            const std::vector<double>& heat;
            Clock::time_point& profile_saved_at;
            decltype(save_profile)& save_profile_fn;
            typename O::ConversationDiskT& disk;
            Clock::time_point& disk_expired_at;
            decltype(vram_command)& vram_command_fn;
            decltype(evict_guard)* evict;
        } loop_ctx{batch_on, piped, pipe_inflight, pump, batch_step, pipe_threads, pipe_drain, bs, adapt_tick,
                   admit_slot, admit_max_new, o, heat, profile_saved_at, save_profile, disk, disk_expired_at,
                   vram_command, &evict_guard};
        archi_own::serve_loop_b70::ServeLoopOps loop_ops;
        loop_ops.ctx = &loop_ctx;
        loop_ops.work_pending = [](void* c) -> bool {
            auto& x = *static_cast<ServeLoopCtx*>(c);
            const bool pending = x.batch_on_fn() || (x.piped && x.pipe_inflight_fn());
            x.evict->notify_batch_work_state(pending);   // P2: hold busy across inter-window gaps & re-base on finish
            return pending;
        };
        loop_ops.pump = [](void* c) -> bool {
            auto& x = *static_cast<ServeLoopCtx*>(c);
            if (!(x.piped ? x.pump_fn(true) : x.batch_step_fn())) return false;
            x.evict->mark_gpu_activity();
            // the stages' threads poll; spinning here slowed them 3x (it starved the runtime's threads)
            if (x.pipe_threads) std::this_thread::sleep_for(std::chrono::microseconds(20));
            return true;
        };
        loop_ops.drain_for_request = [](void* c) -> bool {
            auto& x = *static_cast<ServeLoopCtx*>(c);
            typename decltype(evict_guard)::ScopedAuxGpuOp aux(x.evict);
            return !x.piped || x.pipe_drain_fn();
        };
        loop_ops.bstop = [](void* c, int b) {
            auto& x = *static_cast<ServeLoopCtx*>(c);
            if (b >= 0 && b < (int) x.bs.size()) x.bs[(size_t) b].stop = true;
        };
        loop_ops.adapt_drain = [](void* c) -> bool {
            auto& x = *static_cast<ServeLoopCtx*>(c);
            typename decltype(evict_guard)::ScopedAuxGpuOp aux(x.evict);
            return x.adapt_tick_fn(true);
        };
        loop_ops.admit_reset = [](void* c) { static_cast<ServeLoopCtx*>(c)->admit_slot = -1; };
        loop_ops.slot_free = [](void* c, long b) -> bool {
            auto& x = *static_cast<ServeLoopCtx*>(c);
            return !x.bs.empty() && b >= 0 && b < (long) x.bs.size() && !x.bs[(size_t) b].active;
        };
        loop_ops.admit = [](void* c, int b, long long mn) {
            auto& x = *static_cast<ServeLoopCtx*>(c);
            x.admit_slot = b;
            x.admit_max_new = mn;
            x.evict->notify_batch_work_state(true);   // P2: no gap between BGEN BusyScope exit and loop_ops.pump
        };
        loop_ops.batch_option = [](void* c) -> int { return static_cast<ServeLoopCtx*>(c)->o.batch; };
        loop_ops.maintenance = [](void* c, bool quit) {
            auto& x = *static_cast<ServeLoopCtx*>(c);
            // #477: every --expert-profile-save-every minutes, before the next request (at QUIT: after the loop)
            if (!x.heat.empty() && !quit && x.o.expert_profile_save_min > 0 &&
                Clock::now() - x.profile_saved_at >= std::chrono::duration<double>(x.o.expert_profile_save_min * 60.0))
                x.save_profile_fn("periodic");
            // --conversation-save: files past their age go between requests too, not only at the next start
            if (x.disk.enabled() && !quit && Clock::now() - x.disk_expired_at >= std::chrono::minutes(10)) {
                if (const size_t n = x.disk.expire())
                    std::fprintf(stderr, "architec serve: conversation save: deleted %zu old file%s\n", n, n == 1 ? "" : "s");
                x.disk_expired_at = Clock::now();
            }
        };
        loop_ops.batch_decoding = [](void* c) -> bool { return static_cast<ServeLoopCtx*>(c)->batch_on_fn(); };
        loop_ops.vram = [](void* c, const std::string& l, std::string& verr) {
            auto& x = *static_cast<ServeLoopCtx*>(c);
            typename decltype(evict_guard)::ScopedAuxGpuOp aux(x.evict);
            x.vram_command_fn(l, verr);
        };
        archi_own::serve_loop_b70::ServeLoopDriver loop_driver(in_queue, loop_ops);
        for (;;) {
            archi_own::serve_proto::ServeCommand cmd;
            const auto step = loop_driver.step(line, cmd);
            if (step == archi_own::serve_loop_b70::LoopStep::Continue) continue;
            if (step == archi_own::serve_loop_b70::LoopStep::Quit) break;
            if (step == archi_own::serve_loop_b70::LoopStep::Fail) return 1;
            // the watchdog watches a request from here until this iteration ends, whichever way it ends
            const archi_own::serve_loop_b70::BusyScope::Hooks busy_hooks{
                [](void* c) {
                    O::progress().allow_until_ms.store(0);
                    O::progress().busy.store(true);
                    O::progress_at("request");
                    static_cast<BusyCtx*>(c)->evict->request_begin();   // Phase E1-B
                },
                [](void* c) {
                    O::progress().busy.store(false);
                    O::progress().allow_until_ms.store(0);
                    O::progress_at("idle");
                    static_cast<BusyCtx*>(c)->evict->request_end();   // Phase E1-B
                },
                &busy_ctx,
                // M7-4 (A4): no background pin reads while a request runs (cold prefill, decode); it resumes when idle
                [](void* c, bool busy) { static_cast<BusyCtx*>(c)->arena->set_host_pin_paused(busy); },
            };
            archi_own::serve_loop_b70::BusyScope busy_scope(busy_hooks);
            stop_req.store(false);   // a STOP that arrived between requests is stale
            err.clear();               // nor may a cancelled request's error fail this one (upstream 6cad1fe)
            // Disk sessions: SAVE <path> | RESTORE <path>, between requests (the path runs to the end of the line,
            // UTF-8).  The file holds what a parked conversation holds (conversation_file.hpp).  Answers: SAVED /
            // RESTORED <tokens> <bytes> <ms>; SERR <invalid|storage|memory|io> <published 0|1> <reason> for a refusal
            // or failure that leaves the engine in step (the live session as it was, unless published=1 says the new
            // file already replaced the old one); FATAL <reason> (and the engine exits) for a restore transfer that
            // failed after the device state was touched.  On the way: SESSION <done> <total> after every block of
            // the file moved (at most 16 MiB), and SWAIT <phase> <seconds> before a step that blocks in one call
            // (fingerprint file, state capture, file flush, rename + folder flush, validation, device transfer):
            // that step is allowed <seconds> (session_phase_limit_s) by the watchdog and by the server, no more.
            // (A verifier commit that fails before the command still answers ERR and exits, as for a request.)
            if (cmd.kind == archi_own::serve_proto::CommandKind::BiasDef) {
                std::string grp_name, berr;
                size_t cnt = 0;
                if (bias_registry.define_group(cmd.text, n_vocab, grp_name, cnt, berr)) {
                    std::fprintf(stdout, "OK bias_def %s %zu\n", grp_name.c_str(), cnt);
                } else {
                    std::fputs(archi_own::serve_proto::format_err(berr).c_str(), stdout);
                }
                std::fflush(stdout);
                continue;
            }
            if (cmd.kind == archi_own::serve_proto::CommandKind::BiasMeta) {
                std::string berr;
                if (bias_registry.define_meta(cmd.text, n_vocab, berr)) {
                    std::fputs("OK bias_meta\n", stdout);
                } else {
                    std::fputs(archi_own::serve_proto::format_err(berr).c_str(), stdout);
                }
                std::fflush(stdout);
                continue;
            }
            if (cmd.kind == archi_own::serve_proto::CommandKind::BiasCtx) {
                std::string berr;
                size_t cnt = 0;
                if (bias_registry.define_ctx_mask(cmd.text, n_vocab, cnt, berr)) {
                    std::fprintf(stdout, "OK bias_ctx %zu\n", cnt);
                } else {
                    std::fputs(archi_own::serve_proto::format_err(berr).c_str(), stdout);
                }
                std::fflush(stdout);
                continue;
            }
            if (cmd.kind == archi_own::serve_proto::CommandKind::BiasClear) {
                bias_registry.clear();
                std::fputs("OK bias_clear\n", stdout);
                std::fflush(stdout);
                continue;
            }
            if (cmd.kind == archi_own::serve_proto::CommandKind::Save ||
                cmd.kind == archi_own::serve_proto::CommandKind::Restore) {
                struct ServeIoBind {
                    decltype(cmd)& cmd;
                    decltype(o)& o;
                    decltype(g)& g;
                    decltype(ss)& ss;
                    decltype(mtp)& mtp;
                    decltype(ver)& ver;
                    decltype(stages)& stages;
                    decltype(multi_gpu)& multi_gpu;
                    decltype(use_mtp)& use_mtp;
                    decltype(live)& live;
                    decltype(live_imgs)& live_imgs;
                    decltype(live_ok)& live_ok;
                    decltype(checks)& checks;
                    decltype(cvec_cached)& cvec_cached;
                    decltype(cvec_scale_cached)& cvec_scale_cached;
                    decltype(tail_ckpt_len)& tail_ckpt_len;
                    decltype(nan_flush)& nan_flush;
                    decltype(check_clock)& check_clock;
                    decltype(bs)& bs;
                    decltype(conversations)& conversations;
                    decltype(disk)& disk;
                    decltype(adapt_quiesce)& adapt_quiesce;
                    decltype(kvg_ensure)& kvg_ensure;
                    decltype(session_identity)& session_identity;
                    decltype(err)& err;
                } bind_ServeIoBind{cmd, o, g, ss, mtp, ver, stages, multi_gpu, use_mtp, live, live_imgs, live_ok, checks, cvec_cached, cvec_scale_cached, tail_ckpt_len, nan_flush, check_clock, bs, conversations, disk, adapt_quiesce, kvg_ensure, session_identity, err};
                if (archi_own::serve_session_io_b70::handle_save_restore<O>(bind_ServeIoBind) != 0) return 1;
                continue;
            }
            {
                struct ServeReqBind {
                    using BSlot = decltype(bs)::value_type;
                    using PlSnap = decltype(pl_snaps)::value_type;
                    using AState = decltype(adapt_ctl.state());
                    decltype(cmd)& cmd;
                    decltype(line)& line;
                    decltype(o)& o;
                    decltype(g)& g;
                    decltype(K)& K;
                    decltype(n_vocab)& n_vocab;
                    decltype(ss)& ss;
                    decltype(main_cs)& main_cs;
                    decltype(d_mrope)& d_mrope;
                    decltype(mrope_host)& mrope_host;
                    decltype(mrope_identity)& mrope_identity;
                    decltype(xcache)& xcache;
                    decltype(srcp)& srcp;
                    decltype(src)& src;
                    decltype(pool)& pool;
                    decltype(profile)& profile;
                    decltype(host_res)& host_res;
                    decltype(logits)& logits;
                    decltype(fill_tmp)& fill_tmp;
                    decltype(err)& err;
                    decltype(stages)& stages;
                    decltype(multi_gpu)& multi_gpu;
                    decltype(n_stages)& n_stages;
                    decltype(use_mtp)& use_mtp;
                    decltype(mtp)& mtp;
                    decltype(slot_mtp)& slot_mtp;
                    decltype(ver)& ver;
                    decltype(ver_b)& ver_b;
                    decltype(sp)& sp;
                    decltype(prefill_helper_src)& prefill_helper_src;
                    decltype(req_imgs)& req_imgs;
                    decltype(row_ptr)& row_ptr;
                    decltype(remote_experts)& remote_experts;
                    decltype(drive)& drive;
                    decltype(split_drive)& split_drive;
                    decltype(split_drive_b)& split_drive_b;
                    decltype(win_pool_fn)& win_pool_fn;
                    decltype(win_pool_user)& win_pool_user;
                    decltype(stage_ver)& stage_ver;
                    decltype(stage_ver_p)& stage_ver_p;
                    decltype(pipe)& pipe;
                    decltype(PV)& PV;
                    decltype(PSD)& PSD;
                    decltype(pl_mtp_ev)& pl_mtp_ev;
                    decltype(pl_mtp_live)& pl_mtp_live;
                    decltype(pl_nf)& pl_nf;
                    decltype(pl_snaps)& pl_snaps;
                    decltype(pl_snap_ok)& pl_snap_ok;
                    decltype(pl_snap_overlap)& pl_snap_overlap;
                    decltype(pl_prepare)& pl_prepare;
                    decltype(pl_drain)& pl_drain;
                    decltype(pl_stream)& pl_stream;
                    decltype(live)& live;
                    decltype(live_imgs)& live_imgs;
                    decltype(live_ok)& live_ok;
                    decltype(checks)& checks;
                    decltype(cvec_cached)& cvec_cached;
                    decltype(cvec_scale_cached)& cvec_scale_cached;
                    decltype(cvec_scale2_cached)& cvec_scale2_cached;
                    decltype(tail_ckpt_len)& tail_ckpt_len;
                    decltype(nan_flush)& nan_flush;
                    decltype(check_clock)& check_clock;
                    decltype(conversations)& conversations;
                    decltype(conv_stages)& conv_stages;
                    decltype(disk)& disk;
                    decltype(park_current)& park_current;
                    decltype(checkpoint_at)& checkpoint_at;
                    decltype(nonfinite_hit)& nonfinite_hit;
                    decltype(snapshot_validate)& snapshot_validate;
                    decltype(kvg)& kvg;
                    decltype(kvg_ensure)& kvg_ensure;
                    decltype(kvg_trim)& kvg_trim;
                    decltype(lend_slots)& lend_slots;
                    decltype(lend_slots_of)& lend_slots_of;
                    decltype(lend_bytes)& lend_bytes;
                    decltype(lend_bytes_of)& lend_bytes_of;
                    decltype(lend_first)& lend_first;
                    decltype(lend_first_now)& lend_first_now;
                    decltype(st_lend_first)& st_lend_first;
                    decltype(res_upload)& res_upload;
                    decltype(sync_no_pcie)& sync_no_pcie;
                    decltype(pcie_num_of)& pcie_num_of;
                    decltype(bs)& bs;
                    decltype(batch_mtp)& batch_mtp;
                    decltype(batch_on)& batch_on;
                    decltype(batch_step)& batch_step;
                    decltype(copy_to_slot)& copy_to_slot;
                    decltype(copy_from_slot)& copy_from_slot;
                    decltype(admit_slot)& admit_slot;
                    decltype(admit_max_new)& admit_max_new;
                    decltype(pump)& pump;
                    decltype(in_prompt_read)& in_prompt_read;
                    decltype(in_queue)& in_queue;
                    decltype(stop_req)& stop_req;
                    decltype(adapt_ctl)& adapt_ctl;
                    decltype(adapt_auto)& adapt_auto;
                    decltype(adapt_period)& adapt_period;
                    decltype(adapt_swaps_n)& adapt_swaps_n;
                    decltype(adapt_quiesce)& adapt_quiesce;
                    decltype(adapt_tick)& adapt_tick;
                    decltype(apply_pending)& apply_pending;
                    decltype(a_arena)& a_arena;
                    decltype(a_batch)& a_batch;
                    decltype(a_gap)& a_gap;
                    decltype(a_inline)& a_inline;
                    decltype(a_pl_settle)& a_pl_settle;
                    decltype(a_wait)& a_wait;
                    decltype(ajob)& ajob;
                    decltype(pcie_move_decided)& pcie_move_decided;
                    decltype(routed_seen)& routed_seen;
                    decltype(routing)& routing;
                    decltype(sr_cost)& sr_cost;
                    decltype(nf_hit)& nf_hit;
                    decltype(nf_prompt_windows)& nf_prompt_windows;
                    decltype(d_hist)& d_hist;
                    decltype(hist_dev)& hist_dev;
                    decltype(hist_stage)& hist_stage;
                    decltype(img_rows)& img_rows;
                    decltype(imgs_below)& imgs_below;
                    decltype(finish_staged)& finish_staged;
                    decltype(part_at)& part_at;
                    decltype(part_mu)& part_mu;
                    decltype(part_next)& part_next;
                    decltype(pp_reached)& pp_reached;
                    decltype(pp_t0)& pp_t0;
                    decltype(pp_tail_saved)& pp_tail_saved;
                    decltype(pp_total)& pp_total;
                    decltype(helper_blobs_before)& helper_blobs_before;
                    decltype(helper_bytes_before)& helper_bytes_before;
                    decltype(kImagePad)& kImagePad;
                    decltype(kPenaltyWindowCap)& kPenaltyWindowCap;
                    decltype(sfx)& sfx;
                    decltype(S)& S;
                    decltype(S_mtp)& S_mtp;
                    decltype(adapt)& adapt;
                    decltype(adapt_sync_n)& adapt_sync_n;
                    decltype(cur)& cur;
                    decltype(main_stream)& main_stream;
                    decltype(pcie_split_ptr)& pcie_split_ptr;
                    decltype(pending)& pending;
                    decltype(pending_age)& pending_age;
                    decltype(policy)& policy;
                    decltype(pp_from)& pp_from;
                    decltype(pp_next_check)& pp_next_check;
                    decltype(rounds)& rounds;
                    decltype(short_read_off_once)& short_read_off_once;
                    decltype(split_same)& split_same;
                    decltype(st_lend_first_now)& st_lend_first_now;
                    decltype(tr)& tr;
                    decltype(trace)& trace;
                    decltype(wset)& wset;
                    decltype(bias_registry)& bias_registry;
                    decltype(h_rt_ctl)& h_rt_ctl;
                    decltype(m_rt_ctl)& m_rt_ctl;
                    decltype(ensure_rt_ctl)& ensure_rt_ctl;
                    decltype(h_ctx_mask)& h_ctx_mask;
                    decltype(m_ctx_mask)& m_ctx_mask;
                    decltype(ensure_ctx_mask)& ensure_ctx_mask;
                    decltype(m_ends_ja_mask)& m_ends_ja_mask;
                    decltype(ensure_ends_ja_mask)& ensure_ends_ja_mask;
                    decltype(uma_slab_io)& uma_slab_io;
                    decltype(uma_arena_path)& uma_arena_path;
                } bind_ServeReqBind{cmd, line, o, g, K, n_vocab, ss, main_cs, d_mrope, mrope_host, mrope_identity, xcache, srcp, src, pool, profile, host_res, logits, fill_tmp, err, stages, multi_gpu, n_stages, use_mtp, mtp, slot_mtp, ver, ver_b, sp, prefill_helper_src, req_imgs, row_ptr, remote_experts, drive, split_drive, split_drive_b, win_pool_fn, win_pool_user, stage_ver, stage_ver_p, pipe, PV, PSD, pl_mtp_ev, pl_mtp_live, pl_nf, pl_snaps, pl_snap_ok, pl_snap_overlap, pl_prepare, pl_drain, pl_stream, live, live_imgs, live_ok, checks, cvec_cached, cvec_scale_cached, cvec_scale2_cached, tail_ckpt_len, nan_flush, check_clock, conversations, conv_stages, disk, park_current, checkpoint_at, nonfinite_hit, snapshot_validate, kvg, kvg_ensure, kvg_trim, lend_slots, lend_slots_of, lend_bytes, lend_bytes_of, lend_first, lend_first_now, st_lend_first, res_upload, sync_no_pcie, pcie_num_of, bs, batch_mtp, batch_on, batch_step, copy_to_slot, copy_from_slot, admit_slot, admit_max_new, pump, in_prompt_read, in_queue, stop_req, adapt_ctl, adapt_auto, adapt_period, adapt_swaps_n, adapt_quiesce, adapt_tick, apply_pending, a_arena, a_batch, a_gap, a_inline, a_pl_settle, a_wait, ajob, pcie_move_decided, routed_seen, routing, sr_cost, nf_hit, nf_prompt_windows, d_hist, hist_dev, hist_stage, img_rows, imgs_below, finish_staged, part_at, part_mu, part_next, pp_reached, pp_t0, pp_tail_saved, pp_total, helper_blobs_before, helper_bytes_before, kImagePad, kPenaltyWindowCap, sfx, S, S_mtp, adapt, adapt_sync_n, cur, main_stream, pcie_split_ptr, pending, pending_age, policy, pp_from, pp_next_check, rounds, short_read_off_once, split_same, st_lend_first_now, tr, trace, wset, bias_registry, h_rt_ctl, m_rt_ctl, ensure_rt_ctl, h_ctx_mask, m_ctx_mask, ensure_ctx_mask, m_ends_ja_mask, ensure_ends_ja_mask, uma_slab_io, uma_arena_path};
                if (archi_own::serve_request_driver_b70::handle_gen_request<O>(bind_ServeReqBind) != 0) return 1;
            }
        }
        // --conversation-save: the parked conversations, then the live one (the newest file)
        if (!o.ephemeral && disk.enabled()) {
            for (const auto& image : conversations.entries()) save_one(image, "exit");
            if (live_ok && !live.empty()) {
                (void) conversations.take_reuse();   // its RAM goes before the live session's capture
                const typename O::ConvView view{live, live_imgs, checks, cvec_cached};
                std::string de;
                auto capture = [&](typename O::SavedConvT& image) {
                    const uint64_t floor = (uint64_t) o.conversation_cache_min_free_mib * 1024 * 1024;
                    size_t estimate = 0;
                    if (!ver.wait_commit(de) || !snapshot_bytes(view, estimate, de)) return false;
                    if (!O::conversation_memory_admit(O::available_host_bytes(),
                                                                 estimate, floor)) {
                        de = "physical RAM admission";
                        return false;
                    }
                    return conv_stages.empty()
                               ? O::conversation_snapshot_save(image, view, ss, g, mtp.kv_state(), de)
                               : O::conversation_split_save(image, view, conv_stages, g, mtp.kv_state(), de);
                };
                try {
                    typename O::SavedConvT image;
                    if (capture(image)) save_one(image, "exit");
                    else std::fprintf(stderr, "architec serve: conversation save: live session not written (%s)\n",
                                      de.c_str());
                } catch (const std::bad_alloc&) {
                    std::fprintf(stderr, "architec serve: conversation save: live session not written (allocation "
                                         "failed)\n");
                }
            }
        }
        if (!o.ephemeral) {
            save_profile("exit");   // #477: QUIT, or the server closed stdin
        } else {
            conversations.clear();
            O::session_zero(ss, g, nullptr, main_cs);
            for (auto& sl : bslot_ss) {
                if (sl) O::session_zero(*sl, g, nullptr, main_cs);
            }
            archi_own::q4_ephemeral::secure_zero_vector(live);
            archi_own::q4_ephemeral::secure_zero_vector(logits);
            archi_own::q4_ephemeral::secure_zero_vector(fill_tmp);
            archi_own::q4_ephemeral::secure_zero_vector(drive.d.usage);
            archi_own::q4_ephemeral::secure_zero_vector(heat);
            archi_own::q4_ephemeral::secure_zero_string(line);
        }
        // the GPUs' queues drained before main's locals free their memory, as on SIGTERM (route_stop_signals): a
        // copy still queued then read or wrote memory the exit had freed (an engine memory fault on the B70's copy
        // engine, c540ee63d)
        O::runtime_finish_all();
        return 0;
}

}  // namespace archi_own::serve_subsystem_driver_b70
