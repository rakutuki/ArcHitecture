// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/runtime/cli_exec_driver_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/cli_exec_driver_b70.hpp - ArcHitecture Phase 7-7 (Track B1): single-shot CLI execution driver
// (batched prefill, token loop, speculative decode, dumps, summary, cleanup). Header-only C++20, zero strata/ or sycl/.
#pragma once

#include <algorithm>
#include "../../runtime/env_b70.hpp"
#include "q4_ephemeral_q4.hpp"
#include <atomic>
#include <chrono>
#include <cmath>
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
#include "cli_options_b70.hpp"
#include "cvec_tap_q4.hpp"
#include "mtp_adaptive_q4.hpp"
#include "q4_uma_policy_q4.hpp"
#include "../../runtime/cli_runner_b70.hpp"
#include "../../runtime/conv_checkpoint_b70.hpp"
#include "../../runtime/serve_loop_b70.hpp"
#include "serve_protocol_b70.hpp"

namespace archi_own::cli_exec_driver_b70 {

using Clock = std::chrono::steady_clock;

template <class O, class B>
inline int run_cli_exec(B& b) {
    auto& o = b.o; (void) o;
    auto& g = b.g; (void) g;
    auto& K = b.K; (void) K;
    auto& n_prompt = b.n_prompt; (void) n_prompt;
    auto& n_vocab = b.n_vocab; (void) n_vocab;
    auto& wt = b.wt; (void) wt;
    auto& ss = b.ss; (void) ss;
    auto& db = b.db; (void) db;
    auto& main_cs = b.main_cs; (void) main_cs;
    auto& sbuf = b.sbuf; (void) sbuf;
    auto& arena = b.arena; (void) arena;
    auto& d_parts = b.d_parts; (void) d_parts;
    auto& d_logits = b.d_logits; (void) d_logits;
    auto& d_emb = b.d_emb; (void) d_emb;
    auto& d_next = b.d_next; (void) d_next;
    auto& d_res = b.d_res; (void) d_res;
    auto& host_res = b.host_res; (void) host_res;
    auto& logits = b.logits; (void) logits;
    auto& fill_tmp = b.fill_tmp; (void) fill_tmp;
    auto& err = b.err; (void) err;
    auto& native_pack = b.native_pack; (void) native_pack;
    auto& native_head = b.native_head; (void) native_head;
    auto& ple_table = b.ple_table; (void) ple_table;
    auto& xcache = b.xcache; (void) xcache;
    auto& srcp = b.srcp; (void) srcp;
    auto& src = b.src; (void) src;
    auto& pool = b.pool; (void) pool;
    auto& profile = b.profile; (void) profile;
    auto& remote_experts = b.remote_experts; (void) remote_experts;
    auto& drive = b.drive; (void) drive;
    auto& pool_user = b.pool_user; (void) pool_user;
    auto& split_devs = b.split_devs; (void) split_devs;
    auto& multi_gpu = b.multi_gpu; (void) multi_gpu;
    auto& pcie_given = b.pcie_given; (void) pcie_given;
    auto& mtp = b.mtp; (void) mtp;
    auto& kvg = b.kvg; (void) kvg;
    auto& kvg_start = b.kvg_start; (void) kvg_start;
    auto& kvg_ensure = b.kvg_ensure; (void) kvg_ensure;
    auto& plan_lend = b.plan_lend; (void) plan_lend;
    auto& auto_slots = b.auto_slots; (void) auto_slots;
    auto& lend_slots = b.lend_slots; (void) lend_slots;
    auto& put_input = b.put_input; (void) put_input;
    auto& run_head = b.run_head; (void) run_head;
    auto& token_stream = b.token_stream; (void) token_stream;
    auto& startup_chrono = b.startup_chrono; (void) startup_chrono;
    auto& startup_prefetcher = b.startup_prefetcher; (void) startup_prefetcher;
    auto& t_start = b.t_start; (void) t_start;
    auto& dump = b.dump; (void) dump;
    auto& dump_first = b.dump_first; (void) dump_first;
    auto& dump_positions = b.dump_positions; (void) dump_positions;
    auto& layer_dump = b.layer_dump; (void) layer_dump;
    auto& layer_dump_file = b.layer_dump_file; (void) layer_dump_file;
    auto& layer_stage = b.layer_stage; (void) layer_stage;
    auto& layer_floats = b.layer_floats; (void) layer_floats;
    auto& half_dump = b.half_dump; (void) half_dump;
    auto& half_dump_file = b.half_dump_file; (void) half_dump_file;
    auto& half_stage = b.half_stage; (void) half_stage;
    auto& half_stride = b.half_stride; (void) half_stride;
    auto& ms_ple = b.ms_ple; (void) ms_ple;
    auto& phase_tokens = b.phase_tokens; (void) phase_tokens;
    auto& prefill_ms = b.prefill_ms; (void) prefill_ms;
    auto& produced = b.produced; (void) produced;
    auto& routing = b.routing; (void) routing;
    auto& tok = b.tok; (void) tok;
    auto& total_ms = b.total_ms; (void) total_ms;
    auto& ttft_ms = b.ttft_ms; (void) ttft_ms;
    auto& gr = b.gr; (void) gr;
    auto& hit_fn = b.hit_fn; (void) hit_fn;
    auto& loop_scratch = b.loop_scratch; (void) loop_scratch;
    auto& ms_embed = b.ms_embed; (void) ms_embed;
    auto& ms_head = b.ms_head; (void) ms_head;
    auto& ms_layers = b.ms_layers; (void) ms_layers;
    auto& ms_readback = b.ms_readback; (void) ms_readback;
    auto& ms_sample = b.ms_sample; (void) ms_sample;
    auto& pool_fn = b.pool_fn; (void) pool_fn;
    auto& sp = b.sp; (void) sp;
    auto& tgraph = b.tgraph; (void) tgraph;
    auto& thits = b.thits; (void) thits;

    // Wave 9 Stage W9-1a: self-calibrated Control Vector residual tap batch mode (--cvec-tap-in / --cvec-tap-out)
    if (!o.cvec_tap_in.empty()) {
        return archi_own::cvec_tap_q4::run_cvec_tap_batch<O>(b);
    }

    // ---- plan v0.3 P5: the prompt's conditioning positions [0, n_prompt - 1) in batched chunks.  The token loop
    // then starts at the last prompt position, whose prediction is the first generated token.
    int64_t pos_start = 0;
    // plan v0.3 P6: where the speculative loop starts (a native pack's one-token prompt starts it at 0)
    int64_t spec_pos = O::kSpecNotStarted;
    typename O::PrefillT prefill;
    bool kvg_started = false;   // the elastic K/V took this run's cells
    double prefill_batched_ms = 0;
    std::FILE* final_r = o.dump_final_r.empty() ? nullptr : std::fopen(o.dump_final_r.c_str(), "wb");
    std::vector<float> final_r_host(final_r ? (size_t) (g.hc * g.n_embd) : 0);
    std::vector<std::pair<int32_t, int32_t>> lent;     // (residency index, slot) lent to the prompt path
    if (o.prefill_chunk > 0 && n_prompt > 1) {
        void* borrow = nullptr;
        uint64_t borrow_bytes = 0;
        if (!o.no_prefill_borrow && !host_res.empty() && d_res != nullptr) {
            int64_t chunk = o.prefill_chunk;
            int64_t k = plan_lend(chunk);             // auto: the largest chunk that fits; fixed: halved to fit
            if (k > 0 && chunk > (n_prompt - 1 + 255) / 256 * 256) {   // no bigger than the prompt needs
                chunk = std::max<int64_t>(256, (n_prompt - 1 + 255) / 256 * 256);
                k = o.prefill_auto ? auto_slots(chunk) : lend_slots(chunk);
                if (!o.prefill_auto) o.prefill_chunk = chunk;
            }
            if (o.prefill_auto) {
                o.prefill_chunk = k > 0 ? chunk : 1024;
                std::fprintf(stderr, "architec generate: prompt chunk auto: %lld tokens%s\n", (long long) o.prefill_chunk,
                             O::prefill_group_cap() ? " (the int8 group scratch holds one group's rows)" : "");
            } else if (chunk != o.prefill_chunk) {
                k = 0;                                 // a fixed chunk that does not fit: its own buffers, as before
            }
            const int64_t blob = (int64_t) O::expert_layout().max_blob;
            if (k > 0) {   // the lent slots are refilled after the prompt
                const int32_t first = (int32_t) (xcache.slots() - k);
                // the elastic K/V first: its hot experts move into slots of the loan, which are refilled after it
                kvg_started = true;
                kvg_start(first);
                if (!kvg_ensure(n_prompt + o.max_new + 64, [] { O::gpu_device_sync(); })) return 1;
                for (size_t i = 0; i < host_res.size(); ++i)
                    if (host_res[i] >= first) {
                        lent.emplace_back((int32_t) i, host_res[i]);
                        host_res[i] = O::kNotResident;
                    }
                O::gpu_copy(d_res, host_res.data(), host_res.size() * sizeof(int32_t));
                borrow = xcache.device_slot(first);
                borrow_bytes = xcache.last_piece_first() > 0
                                   ? (uint64_t) (xcache.bytes() - xcache.bytes_of(first))
                                   : xcache.slot_offsets()
                                         ? (uint64_t) (xcache.bytes() - (int64_t) xcache.slot_offsets()[first])
                                         : (uint64_t) k * (uint64_t) blob;
                std::fprintf(stderr, "architec generate: prompt path borrows %lld cache slots (%.2f GiB)\n", (long long) k,
                             (double) borrow_bytes / 1073741824.0);
            }
        }
        if (borrow == nullptr)
            std::fprintf(stderr, "architec generate: prompt path allocates its own buffers (no cache slots to borrow)\n");
        if (!multi_gpu && !o.no_pool && O::call_cpu_share_default_ok(g, xcache, srcp == &src ? &src : nullptr))
            prefill.set_cpu_pool(&pool);
        if (!prefill.init(wt, g, ss, srcp, o.expert_cache > 0 ? &xcache : nullptr,
                          host_res.empty() ? nullptr : host_res.data(), o.prefill_chunk, main_cs, err, borrow,
                          borrow_bytes)) {
            std::fprintf(stderr, "architec generate: %s\n", err.c_str());
            return 1;
        }
        if (drive.d.remote_count > 0 && !multi_gpu) O::call_attach_prompt_helper(prefill, *drive.d.remote[0], "generate");
        if (!o.mtp.empty()) {
            if (!mtp.bind(wt, &native_head, nullptr, err)) {
                std::fprintf(stderr, "architec generate: %s\n", err.c_str());
                return 1;
            }
            prefill.on_chunk = [&](const float* R_rows, int64_t T, int64_t p0, std::string& e) -> bool {
                // cell i pairs R_i with the token at i + 1 (every such token is in the prompt)
                std::vector<int32_t> nxt((size_t) T);
                for (int64_t t = 0; t < T; ++t) nxt[(size_t) t] = (int32_t) o.tokens[(size_t) (p0 + t + 1)];
                if (prefill.draft_kv(mtp, R_rows, nxt.data(), T, p0, e)) return true;   // E-9
                return e.empty() && mtp.prefill(R_rows, nxt.data(), T, p0, e);
            };
        }
        if (!kvg_started) {   // the elastic K/V: every cell this run can reach (no loan)
            kvg_started = true;
            kvg_start(xcache.slots());
            if (!kvg_ensure(n_prompt + o.max_new + 64, [] { O::gpu_device_sync(); })) return 1;
        }
        if (!pcie_given && split_devs.empty() && o.pcie_mode != "dma" && o.pcie_mode != "direct")
            read_memory_rate_before(drive.d, g.n_layers);   // before the prompt's clock: it is not the prompt's time
        const Clock::time_point tp0 = Clock::now();
        const int64_t n_batched = (o.prefill_until > 0 && o.prefill_until < n_prompt - 1) ? o.prefill_until : n_prompt - 1;
        if (!prefill.run(o.tokens.data(), n_batched, 0, err)) {
            std::fprintf(stderr, "architec generate: %s\n", err.c_str());
            return 1;
        }
        // refill the lent slots from the arena and give them back to the decode tier
        if (!lent.empty()) {
            const Clock::time_point tr = Clock::now();
            for (const auto& [i, slot] : lent) {   // D-4: queued, one wait (ARCHI_REFILL_BLOCKING=1: each)
                const bool tb = srcp->transient(i / g.n_expert, i % g.n_expert);   // see the serve loop's refill
                const uint8_t* b = O::call_blob_to_copy(srcp, i / g.n_expert, i % g.n_expert, fill_tmp);
                const int64_t nb = (int64_t) O::expert_layout().blob_bytes(i / g.n_expert);
                if (b == nullptr || !(O::call_refill_blocking() || tb ? xcache.fill_slot_blocking(slot, b, err, nb)
                                                              : xcache.fill_slot_queued(slot, b, err, nb))) {
                    std::fprintf(stderr, "architec generate: refilling a lent slot failed: %s\n", err.c_str());
                    return 1;
                }
                host_res[(size_t) i] = slot;
            }
            if (!xcache.sync_queued(err)) {
                std::fprintf(stderr, "architec generate: refilling the lent slots failed: %s\n", err.c_str());
                return 1;
            }
            O::gpu_copy(d_res, host_res.data(), host_res.size() * sizeof(int32_t));
            std::fprintf(stderr, "architec generate: %zu lent slots refilled in %.1f ms\n", lent.size(),
                         std::chrono::duration<double, std::milli>(Clock::now() - tr).count());
        }
        prefill_batched_ms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
        prefill_ms += prefill_batched_ms;
        pos_start = n_batched;
        tok = o.tokens[(size_t) pos_start];
        // the PLE window of the token path: the two tokens before `pos_start`
        ss.ple_prev[0] = pos_start >= 2 ? (int32_t) o.tokens[(size_t) (pos_start - 2)] : -1;
        ss.ple_prev[1] = pos_start >= 1 ? (int32_t) o.tokens[(size_t) (pos_start - 1)] : -1;
        const typename O::PrefillStatsT& ps = prefill.stats();
        std::fprintf(stderr, "architec generate: prefill %lld tokens in %lld chunks, %.1f ms (%.1f tok/s); experts "
                             "streamed %lld (%lld by DMA, host %.1f ms), resident %lld, on the CPU %lld (share %.2f); "
                             "PLE %.1f ms\n",
                     (long long) ps.tokens, (long long) ps.chunks, ps.ms_total,
                     ps.ms_total > 0 ? 1000.0 * (double) ps.tokens / ps.ms_total : 0.0, (long long) ps.experts_streamed,
                     (long long) ps.experts_dma, ps.ms_experts_host, (long long) ps.experts_resident,
                     (long long) ps.experts_cpu, ps.cpu_share, ps.ms_ple);
    }

    if (!kvg_started) {   // the elastic K/V of a prompt that was not read in batches
        kvg_start(xcache.slots());
        if (!kvg_ensure(n_prompt + o.max_new + 64, [] { O::gpu_device_sync(); })) return 1;
    }
    for (int64_t pos = pos_start;; ++pos) {
        // plan v0.3 P6: a native pack's last prompt token is the first verify window (T = 1)
        if (native_pack) { spec_pos = pos; break; }
        if (pos >= o.max_context) {
            std::fprintf(stderr, "architec generate: ran out of context at position %lld\n", (long long) pos);
            return 2;
        }
        // **THE TOKEN TIMER STARTS HERE, BEFORE ANY OF THE TOKEN'S WORK (A7).**  It used to start after
        // `put_input`/`embed_row`, which excluded the embedding and the PLE window advance from the reported
        // rate, and it stopped before the NaN scan, the logits dump and the sampler.  The published tok/s
        // figure is a WALL-CLOCK rate: everything one token costs, PLE advance to sampled id.  A rate that
        // excludes real per-token work is not a rate anyone can plan against.
        const Clock::time_point t0 = Clock::now();
        // **THE PLE'S TOKEN WINDOW ADVANCES HERE, ONCE PER TOKEN, AND `ple_stage_token` RUNS OUTSIDE THE
        // CAPTURE.**  Both are the driver's job: `ngram_rows` is a host hash over the last three tokens and the
        // table gather is a host read, so either one inside a captured graph would run once at capture time and
        // replay forever.  `ple_prev` is OLDEST FIRST and `-1` means "no predecessor", which `ngram_rows`
        // treats as the EOS cut - a sequence boundary.
        ss.ple_token = (int32_t) tok;
        Clock::time_point tp = Clock::now();
        // Plan v0.3 P2: the 16 SSD reads start here and complete while the embedding is staged; `ms_ple` is
        // the issue plus the time still spent WAITING afterwards, i.e. the part the embedding did not hide.
        if (ss.ple.ready() && !O::ple_issue_token(ss.ple, err)) {
            std::fprintf(stderr, "architec generate: %s\n", err.c_str());
            return 1;
        }
        {
            const Clock::time_point n = Clock::now();
            ms_ple += std::chrono::duration<double, std::milli>(n - tp).count();
            tp = n;
        }
        if (!put_input(tok, pos)) return 1;
        {
            const Clock::time_point n = Clock::now();
            ms_embed += std::chrono::duration<double, std::milli>(n - tp).count();
            tp = n;
        }
        if (ss.ple.ready() && !O::ple_finish_token(ss.ple, token_stream, err)) {
            std::fprintf(stderr, "architec generate: %s\n", err.c_str());
            return 1;
        }
        {
            const Clock::time_point n = Clock::now();
            ms_ple += std::chrono::duration<double, std::milli>(n - tp).count();
            tp = n;
        }

        if (pos % 256 == 0 || pos + 1 >= n_prompt - 1)
            std::fprintf(stderr, "architec generate: position %lld, token %lld%s\n", (long long) pos, (long long) tok,
                         pos < n_prompt ? " (prompt)" : "");
        // **`d.layers` IS THE BLOB'S LAYER AXIS, NOT A COUNTER.**  The adapter uses it to index
        // `experts.bin` as `layer * n_expert + expert`, so it MUST restart at 0 for every token.  Leaving it
        // running across tokens asks for layer 48 of a 48-layer file on the second token - which
        // `FileExpertSource` REFUSES rather than wrapping into layer 0's experts, and that refusal is the only
        // reason this was a clean error instead of a silently wrong second token.
        drive.d.layers = 0;
        drive.d.experts = 0;
        drive.d.failed = false;
        err.clear();
        if (o.no_capture) {
            if (!O::session_token(wt, g, pos, /*pos_base=*/0, ss, d_parts, main_cs,
                                             o.sync_every_layer, err)) {
                std::fprintf(stderr, "architec generate: session_token: %s\n", err.c_str());
                return 1;
            }
        } else {
            O::doorbell_reset(db);
            if (tgraph.captured) {
                if (!O::session_run_token(g, pos, /*pos_base=*/0, ss, tgraph, pool_fn, pool_user,
                                                     loop_scratch.y_miss, main_cs, err)) {
                    std::fprintf(stderr, "architec generate: %s\n", err.c_str());
                    return 1;
                }
            } else if (!O::session_loop(g, pos, /*pos_base=*/0, ss, gr, pool_fn, hit_fn, pool_user, /*overlap=*/true, main_cs,
                                        err, layer_stage, &loop_scratch)) {
                std::fprintf(stderr, "architec generate: session_loop: %s\n", err.c_str());
                return 1;
            }
        }
        if (final_r != nullptr) {
            O::gpu_copy(final_r_host.data(), ss.R, final_r_host.size() * sizeof(float));
            const int64_t posrec[2] = {pos, tok};
            std::fwrite(posrec, sizeof posrec, 1, final_r);
            std::fwrite(final_r_host.data(), sizeof(float), final_r_host.size(), final_r);
        }
        if (drive.d.failed) {
            std::fprintf(stderr, "architec generate: the expert pool failed at layer %lld expert %lld: %s\n",
                         (long long) drive.d.fail_layer, (long long) drive.d.fail_expert,
                         drive.d.fail ? drive.d.fail : "(no message)");
            return 1;
        }
        {
            // **THE LAYER LOOP ITSELF, WHICH IS WHAT `--gpu-only-full` HAS TO BE COMPARED AGAINST.**
            const Clock::time_point n = Clock::now();
            ms_layers += std::chrono::duration<double, std::milli>(n - tp).count();
            tp = n;
        }
        // ---- the ladder for THIS position, in the order `session_loop` filled it: layer 0 first.
        if (layer_dump != nullptr) std::fwrite(layer_stage, sizeof(float), layer_floats, layer_dump);
        if (half_dump != nullptr) {
            std::fwrite(half_stage, sizeof(float), (size_t) g.n_layers * (size_t) half_stride, half_dump);
        }
        if (!run_head(token_stream)) {
            std::fprintf(stderr, "architec generate: lm_head: %s\n", err.c_str());
            return 1;
        }
        // **A CHECKPOINT AFTER THE HEAD, BECAUSE AN ASYNC FAULT IS STICKY AND LIES ABOUT WHERE IT HAPPENED.**
        // Measured, and it cost an hour: without this, `embed_row`'s D2H on the NEXT token reported "an illegal
        // memory access" at a plane offset that has nothing to do with the fault, and the layer that actually
        // faulted had completed its own error checks successfully - because its kernels had not run yet.  A
        // sticky error surfaces at the next SYNCHRONISING call, which is whatever happens to come next.
        if (!o.stream_token && !O::gpu_device_sync()) {
            std::fprintf(stderr, "architec generate: the device faulted in lm_head at position %lld: %s\n",
                         (long long) pos, O::gpu_last_error());
            return 1;
        }
        {
            const Clock::time_point n = Clock::now();
            ms_head += std::chrono::duration<double, std::milli>(n - tp).count();
            tp = n;
        }
        const bool emit_logits = dump != nullptr &&
            O::logits_selected(pos - dump_first, dump_positions, o.logits_stride);
        const bool read_logits = !o.stream_token || o.check_logits || emit_logits;
        if (read_logits && (!O::gpu_copy_async(logits.data(), d_logits, (size_t) n_vocab * 4, token_stream) ||
                            !O::gpu_stream_sync(token_stream))) {
            std::fprintf(stderr, "architec generate: reading the logits back failed\n");
            return 1;
        }
        int bad = 0;
        if (read_logits) for (float v : logits) if (!std::isfinite(v)) ++bad;
        if (bad != 0) {
            std::fprintf(stderr, "architec generate: %d of %lld logits are not finite at position %lld\n", bad,
                         (long long) n_vocab, (long long) pos);
            return 1;
        }
        if (emit_logits && std::fwrite(logits.data(), sizeof(float), (size_t) n_vocab, dump) != (size_t) n_vocab) {
            std::fprintf(stderr, "architec generate: cannot write logits at position %lld\n", (long long) pos);
            std::fclose(dump);
            return 1;
        }
        {
            // **993 KB OF SYNCHRONOUS D2H AND A 248,320-FLOAT HOST SCAN, EVERY TOKEN.**  (The review's notes
            // say 151,936 floats; the artifact's `output.weight` is 248,320 rows, so the real figure is 1.6x
            // that - a number nobody had checked because nothing measured this term.)  R2.6 asks for the dump
            // and the scan to be behind flags; round 36 did exactly that and measured it SLOWER, because on
            // this driver a large blocking readback is also what flushes the pipeline for the sampler that
            // follows.  Timed so the claim can be re-checked rather than remembered.
            const Clock::time_point n = Clock::now();
            ms_readback += std::chrono::duration<double, std::milli>(n - tp).count();
            tp = n;
        }

        int next = 0;
        // The draw is Philox(seed, position), as in a verify window (row t at pos0 draws pos0 + t): a seed gives
        // the same text whether a token comes from this path or from the speculative loop below.
        sp.counter = (uint64_t) pos;
        O::sample_tokens(d_logits, 1, (int) n_vocab, nullptr, 0, sp, d_next, token_stream);
        if (!O::gpu_copy_async(&next, d_next, sizeof(int), token_stream) ||
            !O::gpu_stream_sync(token_stream)) {
            std::fprintf(stderr, "architec generate: reading the sampled token back failed: %s\n",
                         O::gpu_last_error());
            return 1;
        }
        // The sampled-token synchronization also completes every captured QSA
        // status readback. Retain one status per layer so a later layer cannot
        // hide an earlier failure; no extra synchronization or token allocation.
        if (o.native_flash_attn_short) for (int64_t i = ss.qsa_ord0; i < ss.qsa_ord0 + ss.qsa_alloc; ++i) {
            const int32_t status = ss.qsa_states[i].host_step[O::kStepCount];
            if (status != 0) {
                std::fprintf(stderr, "architec generate: native attention status %d at QSA layer %lld, position %lld\n",
                             status, (long long) i, (long long) pos);
                return 1;
            }
        }
        if (next < 0 || next >= n_vocab) {
            std::fprintf(stderr, "architec generate: the sampler returned %d, outside 0..%lld\n", next,
                         (long long) (n_vocab - 1));
            return 1;
        }
        {
            // **TWO DEVICE-WIDE SYNCS FOR FOUR BYTES.**  `sample_tokens(nullptr)` ends in
            // `O::gpu_device_sync()` (`sampler.cu:245`) and the blocking 4-byte read below is the second.
            const Clock::time_point n = Clock::now();
            ms_sample += std::chrono::duration<double, std::milli>(n - tp).count();
            ++phase_tokens;
        }
        // CHARGED HERE, AFTER THE SAMPLER, so the wall-clock rate covers the whole token including the embedding,
        // the NaN scan, the logits readback and the sample (A7).  Only DECODE positions count; prefill is
        // measured separately.
        if (pos >= n_prompt - 1) total_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        else prefill_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        if (pos == n_prompt - 1) ttft_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
        // **THE PREDICTION AT THE LAST PROMPT POSITION *IS* THE FIRST GENERATED TOKEN.**  Sampling on every
        // position and recording only from `n_prompt - 1` onward is what keeps the two cases from needing
        // separate handling - and the version that "obviously" only samples after the prompt loses exactly one
        // token's worth of conditioning.
        if (pos >= n_prompt - 1) produced.push_back(next);
        if ((int64_t) produced.size() >= o.max_new) break;
        if (o.stop_eos && pos >= n_prompt - 1 &&
            std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) next) != o.eos_ids.end()) break;
        // TEACHER FORCING while the prompt lasts: the next input is the prompt's own next token, not the
        // model's guess.  Feeding the guess would make the run depend on the model's own errors from position
        // 1, which is a different (and worse) measurement of the same prompt.
        // and the window advances: the token just decoded becomes the newest predecessor.
        ss.ple_prev[0] = ss.ple_prev[1];
        ss.ple_prev[1] = (int32_t) tok;
        tok = (pos + 1 < n_prompt) ? o.tokens[(size_t) (pos + 1)] : next;
        // Plan v0.3 P6: from the first generated token on, the speculative loop below takes over.
        if (o.spec > 0 && pos >= n_prompt - 1) { spec_pos = pos + 1; break; }
    }

    // ================================ plan v0.3 P6: SPECULATIVE DECODING ================================
    //
    // Each round verifies [the last emitted token, drafts...] in one window; the window's argmax after token t
    // is exactly what greedy decode would emit there, so the first draft that differs ends the round and the
    // round emits (accepted drafts + 1) tokens.  `commit` keeps the state of the tokens that were emitted.
    namespace crb = archi_own::cli_runner_b70;
    archi_own::cli_runner_b70::SingleShotStats ss_stats;
    bool ss_use_mtp = false;
    const bool ended = !produced.empty() && o.stop_eos && archi_own::cli_runner_b70::is_eos_token(o.eos_ids, (int64_t) produced.back());
    if (archi_own::cli_runner_b70::spec_loop_runs(spec_pos, (int64_t) produced.size(), o.max_new, ended)) {
        auto read_ids = [](const std::string& path, std::vector<int64_t>& ids) {
            std::ifstream in(path);
            std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            std::string e;
            return (bool) in && O::call_parse_i64_list(text.c_str(), ids, e);
        };
        std::vector<int64_t> oracle, follow;
        if (!o.spec_oracle.empty() && !read_ids(o.spec_oracle, oracle)) {
            std::fprintf(stderr, "architec generate: cannot read --spec-oracle %s\n", o.spec_oracle.c_str());
            return 2;
        }
        if (!o.spec_follow.empty() && !read_ids(o.spec_follow, follow)) {
            std::fprintf(stderr, "architec generate: cannot read --spec-follow %s\n", o.spec_follow.c_str());
            return 2;
        }
        // --spec-follow: the run ends with the continuation
        const int64_t max_new = follow.empty() ? o.max_new : std::min<int64_t>(o.max_new, (int64_t) follow.size());
        int64_t follow_differ = 0, follow_emitted = 0;
        if (thits.d_res == nullptr) {
            std::fprintf(stderr, "architec generate: --spec needs the device residency table (--expert-profile, "
                                 "--expert-cache and the token graph)\n");
            return 2;
        }
        O::call_mem_mark("the head and the prompt path");
        startup_chrono.mark("prefill_init");
        typename O::VerifierT ver;
        typename O::VerifyHitsT vh;
        vh.d_res = thits.d_res;
        vh.cache_base = thits.cache_base;
        vh.blob = thits.blob;
        vh.slot_off = xcache.slot_offsets();   // E-6: the device plan's pointers
        vh.n_slots = xcache.slots();
        vh.h_res = host_res.empty() ? nullptr : host_res.data();   // every expert resident: windows without the host
        if (O::call_adapt_device_table_lags()) ver.set_always_publish(true);
        if (!ver.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr, o.spec, err)) {
            std::fprintf(stderr, "architec generate: %s\n", err.c_str());
            return 1;
        }
        const bool use_mtp = !o.mtp.empty();
        if (use_mtp && !mtp.bind(wt, &native_head, ver.final_R_all(), err)) {
            std::fprintf(stderr, "architec generate: %s\n", err.c_str());
            return 1;
        }
        O::call_mem_mark("the verifier and the drafter's binding");
        startup_chrono.mark("verify_init");
        startup_chrono.emit_stderr(); startup_prefetcher.release_async();   // M7-4 (A1): the start-up phases, one stderr line (never stdout)
        if (use_mtp) mtp.set_draft_sampling(sp);
        ver.set_sampling(sp);   // the CLI's own sampling (until 0.1.19 this loop was always greedy); no penalties here
        ver.set_split(o.spec_split);
        // auto: the copy kernel for every pack.  DMA (the native packs' default until 0.1.13) has the host call
        // cudaMemcpyAsync + cudaLaunchHostFunc inside a verify window while the GPU spins on the flag they raise;
        // issue #31's thread dumps show the host stuck in that cudaMemcpyAsync on a driver lock for good.  The copy
        // kernel needs no host CUDA call there, and costs ~1-3% decode on IQ3_S (45.3 -> 44.8 tok/s, 8 requests).
        ver.set_pcie_mode(o.pcie_mode == "dma" ? 0 : o.pcie_mode == "direct" ? 1 : 2);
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
        if (!o.mmap_experts && srcp != nullptr && srcp->blob(0, 0) != nullptr) {
            ver.set_uma_cold_source(o.pack + "/experts.bin", srcp->blob(0, 0), O::expert_layout().total);
            if (ver.uma_cold_reader_active()) {
                uma_decode_src = std::make_unique<UmaDirectDecodeSource>(*srcp);
                drive.d.src = uma_decode_src.get();
            }
        }
        drive.d.plan = ver.plan_sink();
        drive.d.pcie_num = (int) std::lround(o.pcie_frac * 256.0);
        if (drive.d.pcie_num < 0) drive.d.pcie_num = 0;
        if (drive.d.pcie_num > 256) drive.d.pcie_num = 256;
        ver.set_no_pcie(drive.d.pcie_num == 0);   // M6-W1
        typename O::PcieSplitTimesT pcie_split;   // the measured split
        O::call_setup_pcie_split(drive.d, g.n_layers, o, pcie_given, !split_devs.empty(), ver.fetch_branch(), pcie_split);
        O::call_pcie_move_if_pays(drive.d, ver.fetch_branch(), prefill.stats(), host_res, o.spec);
        const int64_t pcie0 = drive.d.pcie_experts;
        if (o.adapt_every > 0 && o.adapt_swaps > 0) drive.d.usage.assign((size_t) (g.n_layers * g.n_expert), 0.0f);
        {
            std::vector<int64_t> seen;   // the whole prompt
            O::call_seed_usage_from_prompt(drive.d.usage, prefill.stats(), seen, g.n_expert, 4 * (int64_t) o.adapt_every, o.adapt_decay);
        }
        // the adaptive tier at fixed positions of the text: it counts the routing of the rows whose input was the
        // text (Verifier::add_routing) and swaps when a window ends on a multiple of 4 x --adapt-every tokens, the
        // windows cut there where the CPU and the GPU round differently (O::call_adapt_cuts_windows).  Counted per window (every row, the rejected drafts' too) and swapped every N windows,
        // which experts ran on the CPU and which on the GPU (they round differently) depended on the drafting, and a
        // greedy text with windows of 4 parted from the one with windows of 1 by the fifth token (2026-10-16, RTX 4070).
        // The cut windows cost decode 1.3% there (16 prompts on one text: 57.2 -> 56.5 tok/s); every 32 or 64 tokens
        // with the swaps and the decay scaled to the same rate was slower still (56.0, 55.7)
        int64_t adapt_period = drive.d.usage.empty() ? 0 : 4 * (int64_t) o.adapt_every;
        bool adapt_auto = adapt_period > 0 && !o.adapt_every_given;   // O::call_auto_adapt_period, once
        drive.d.usage_by_window = adapt_period > 0;
        ver.set_route_record(adapt_period > 0);
        int64_t swaps_total = 0;
        double ms_adapt = 0;
        typename O::GpuStreamT adapt_stream = drive.d.usage.empty() ? nullptr : O::gpu_stream_create();
        if (!drive.d.usage.empty() && !adapt_stream) {
            std::fprintf(stderr, "architec generate: cannot create the refill stream\n");
            return 1;
        }
        // plan v0.3 P6: swaps in flight - (residency index, slot) admitted when adapt_ev has completed
        std::vector<std::pair<int32_t, int32_t>> pending;
        int pending_age = 0;   // the windows the pending swaps have waited (O::call_adapt_lag)
        typename O::GpuEventT* adapt_ev = nullptr;
        O::gpu_event_create(&adapt_ev);
        int64_t adapt_rounds = 0;   // counted here: `rounds` is declared below the adapt lambda
        // ARCHI_TRACE_ADAPT=1: whether a round's copies had landed when the next window read the table, and why an
        // adapt round did or did not swap
        static const bool trace_adapt = archi::env::get("ARCHI_TRACE_ADAPT") != nullptr;
        auto apply_pending = [&](bool wait) {
            if (pending.empty()) return;
            if (wait) O::gpu_event_sync(adapt_ev);
            else if (!O::gpu_event_query(adapt_ev)) {
                if (trace_adapt)
                    std::fprintf(stderr, "architec: PENDING not landed, %zu stay non-resident this window\n",
                                 pending.size());
                return;
            }
            if (trace_adapt)
                std::fprintf(stderr, "architec: PENDING landed, %zu experts become resident\n", pending.size());
            for (const auto& [i, slot] : pending) {
                host_res[(size_t) i] = slot;
                srcp->release((int64_t) i / g.n_expert, (int64_t) i % g.n_expert);   // in VRAM now: RAM not needed
            }
            src.commit_exchanges();
            pending.clear();
            pending_age = 0;
            if (d_res != nullptr)
                O::gpu_copy(d_res, host_res.data(), host_res.size() * sizeof(int32_t));
        };
        // Plan v0.3 P6: the VRAM tier follows the conversation.  Candidates are missing experts routed at least
        // twice (decayed); each is paired with its layer's least-routed resident expert and swapped when it was
        // routed clearly more often.  Copies run between rounds, when the GPU is idle.
        auto adapt = [&]() -> bool {
            const Clock::time_point ta = Clock::now();
            ++adapt_rounds;
            if (!pending.empty()) {
                if (trace_adapt)
                    std::fprintf(stderr, "architec: ADAPT round=%lld SKIPPED, %zu swaps still in flight\n",
                                 (long long) adapt_rounds, pending.size());
                return true;   // the previous swaps are still in flight
            }
            if (trace_adapt) std::fprintf(stderr, "architec: ADAPT round=%lld considering\n", (long long) adapt_rounds);
            using Swap = archi_own::adapt_tier_b70::Swap;
            archi_own::adapt_tier_b70::SwapRules swap_rules;
            swap_rules.n_layers = g.n_layers;
            swap_rules.n_expert = g.n_expert;
            swap_rules.min_gain = o.adapt_min_gain;
            swap_rules.ctx = &drive.d;
            swap_rules.candidate_ok = [](void* c, int64_t l, int32_t e) {
                return !O::call_helper_holds(*static_cast<const typename O::ExpertDispatchT*>(c), l, e);
            };
            std::vector<Swap> swaps = archi_own::adapt_tier_b70::choose_swaps(drive.d.usage.data(), host_res.data(), swap_rules);
            if ((int) swaps.size() > o.adapt_swaps) swaps.resize((size_t) o.adapt_swaps);
            if (!O::call_resident_stage_swaps(src, host_res, g.n_expert, swaps,   // this loop refills the first card only
                                      [&](int32_t) { return typename O::SwapHome{&xcache, adapt_stream, -1}; }))
                return false;
            for (const Swap& s : swaps) {
                const size_t in = (size_t) s.layer * g.n_expert + s.in, out = (size_t) s.layer * g.n_expert + s.out;
                const int32_t slot = host_res[out];
                // asynchronous: the copies run while the MTP drafts; the next window waits for them (a transient
                // source's blob - the GGUF read in place - is copied into fill_tmp, so that swap is synchronous)
                const bool tb = srcp->transient(s.layer, s.in);
                const uint8_t* b = O::call_blob_to_copy(srcp, s.layer, s.in, fill_tmp);
                const size_t sn = (size_t) O::expert_layout().blob_bytes(s.layer);
                if (slot < 0 || b == nullptr ||
                    !(tb ? O::gpu_copy(xcache.device_slot(slot), b, sn)
                         : O::gpu_copy_async(xcache.device_slot(slot), b, sn, adapt_stream))) {
                    std::fprintf(stderr, "architec generate: an adaptive refill failed\n");
                    return false;
                }
                host_res[out] = O::kNotResident;   // evicted now: the CPU computes it meanwhile
                srcp->prefetch(s.layer, s.out);   // a file-backed arena released its pages: read them back ahead
                pending.emplace_back((int32_t) in, slot);      // resident once the copy has landed
            }
            if (!swaps.empty()) O::gpu_event_record(adapt_ev, adapt_stream);
            if (trace_adapt)
                std::fprintf(stderr, "architec: ADAPT round=%lld swapped %zu of %d slots, usage decayed\n",
                             (long long) adapt_rounds, swaps.size(), o.adapt_swaps);
            for (float& v : drive.d.usage) v *= o.adapt_decay;
            swaps_total += (int64_t) swaps.size();
            ms_adapt += std::chrono::duration<double, std::milli>(Clock::now() - ta).count();
            return true;
        };
        int64_t p = spec_pos;
        int32_t x = (int32_t) tok;
        std::vector<int32_t> drafts((size_t) o.spec, 0);
        std::vector<float> dprob((size_t) o.spec, 1.0f);
        std::vector<int64_t> window_hist((size_t) o.spec + 1, 0);
        // plan v0.3 P6: with a native pack the first window is the last prompt token alone (it produces the first
        // generated token and the MTP's first cell); otherwise the token loop already did that.
        bool first_window = native_pack;
        const int S_mtp = o.mtp_max_t > 0 ? std::min(o.mtp_max_t, o.spec) : o.spec;
        if (use_mtp && S_mtp < o.spec) mtp.set_max_drafts(S_mtp - 1);
        typename O::DraftPolicyT policy(o.spec);   // MTP or lookup window (see draft_policy.hpp)
        // the window rule, as the chain drafts: another draft after n when the rule would keep it (--spec-window)
        const bool minp_rule = o.spec_window == "min-p";
        const bool is_uma_igpu_cli = archi_own::mtp_adaptive_q4::is_process_uma_igpu() || ver.uma_cold_reader_active();
        const bool all_res_cli = !host_res.empty() &&
                                 std::all_of(host_res.begin(), host_res.end(), [](int32_t s) { return s >= 0; });
        const bool evict_adaptive_on = archi_own::mtp_adaptive_q4::resolve_mtp_adaptive_window_active_v2(
            o.mtp_adaptive_window, archi::env::get("ARCHI_MTP_ADAPTIVE_WINDOW"),
            is_uma_igpu_cli, all_res_cli, use_mtp, minp_rule);
        const auto evict_prof = archi_own::mtp_adaptive_q4::resolve_evict_window_profile(
            o.mtp_adaptive_window, archi::env::get("ARCHI_MTP_ADAPTIVE_WINDOW"), is_uma_igpu_cli, all_res_cli);
        archi_own::mtp_adaptive_q4::EvictWindowConfig evict_cfg =
            archi_own::mtp_adaptive_q4::resolve_evict_window_config_v2(
                o.mtp_adaptive_window, archi::env::get("ARCHI_MTP_ADAPTIVE_WINDOW"), is_uma_igpu_cli, all_res_cli);
        archi_own::mtp_adaptive_q4::apply_evict_tau_env(archi::env::get("ARCHI_MTP_EVICT_TAU"), evict_cfg);
        archi_own::mtp_adaptive_q4::EvictAdaptiveWindowController evict_ctl(evict_cfg);
        if (use_mtp) {
            std::fprintf(stderr, "architec generate: mtp_adaptive_window: active=%d uma=%d all_res=%d profile=%s\n",
                         evict_adaptive_on ? 1 : 0, is_uma_igpu_cli ? 1 : 0, all_res_cli ? 1 : 0,
                         archi_own::mtp_adaptive_q4::evict_window_profile_name(evict_prof));
        }
        int n_drafts_made = 0;
        policy.set_scale_all(minp_rule);
        const typename O::MtpMore draft_more = [&](int n, const float* pr) {
            if (minp_rule) return pr[n - 1] >= (float) o.spec_min_p;
            const bool policy_ok = policy.mtp_extend(pr, n, S_mtp);
            return evict_adaptive_on ? (policy_ok && evict_ctl.should_extend_draft(n, pr, S_mtp - 1)) : policy_ok;
        };
        if (use_mtp && !first_window &&
            !mtp.draft_first(o.spec, ss.R, x, p - 1, drafts.data(), err, dprob.data(), draft_more, &n_drafts_made)) {
            std::fprintf(stderr, "architec generate: %s\n", err.c_str());
            return 1;
        }
        std::vector<int32_t> window((size_t) o.spec), outv((size_t) o.spec);
        std::vector<float> window_logits;       // --dump-logits: the emitted rows of a window
        std::vector<uint8_t> fdiff((size_t) o.spec, 0);
        std::FILE* hashes = o.window_hashes.empty() ? nullptr : std::fopen(o.window_hashes.c_str(), "w");
        if (!o.window_hashes.empty() && hashes == nullptr) {
            std::fprintf(stderr, "architec generate: cannot write %s\n", o.window_hashes.c_str());
            return 1;
        }
        std::vector<float> hash_rows;
        std::vector<int64_t> accepted_hist((size_t) o.spec, 0);
        int64_t rounds = 0, drafts_total = 0, drafts_ok = 0, corrupt_counter = 0;
        typename O::SuffixDrafterT sfx(std::max(1, o.suffix_draft), 64, (size_t) o.max_context + 4096);
        std::vector<int32_t> sbuf((size_t) o.spec, 0);
        int64_t sfx_windows = 0, sfx_drafts = 0, sfx_ok = 0;
        int64_t chain_windows = 0, chain_drafts = 0, chain_ok = 0;   // --lookup-chain's own counts
        std::vector<int32_t> cbuf((size_t) o.spec, 0), ctail;
        typename O::PromptLookupSourceT lookup_src(sfx);
        const bool sfx_on = o.suffix_draft > 0 || o.lookup_chain > 0;
        if (sfx_on) {
            for (int64_t t : o.tokens) sfx.append((int32_t) t);
            for (int64_t t : produced) sfx.append((int32_t) t);
        }
        if (o.lookup_chain > 0) {
            O::call_extra_sources_reset();
            for (int64_t t : o.tokens) { const int32_t t32 = (int32_t) t; O::call_extra_sources_append(&t32, 1); }
            for (int64_t t : produced) { const int32_t t32 = (int32_t) t; O::call_extra_sources_append(&t32, 1); }
        }
        const double pool_ms0 = drive.cpu_ms;
        // pages read back from disk or swap while decoding: the expert arena is not locked, and two runs whose
        // CPU pool was 6x slower came while tens of GB were being downloaded (the 2026-09-30-xe-swift-iq2xs record)
#if defined(_WIN32)
        // Windows counts the soft faults with the hard ones
        const auto major_faults = [] { return (long long) O::call_mem_sample().faults; };
#else
        const auto major_faults = [] { rusage u{}; getrusage(RUSAGE_SELF, &u); return (long long) u.ru_majflt; };
#endif
        const long long majflt0 = major_faults();
        const int64_t misses0 = drive.d.multi_misses, entries0 = drive.d.multi_entries;
        // the low-RAM mode's tiers during the decode only (the startup fill and the prompt read files too)
        const int64_t file_reads0 = src.file_reads(), ram_reads0 = src.ram_reads();
        const uint64_t file_bytes0 = src.file_read_bytes();
        const typename O::FileIoCounters io0 = src.io_counters();
        const int64_t zc0 = src.zero_copies();
        // ARCHI_SPEC_WATCH=<seconds> (diagnostics, off by default; upstream 4c3edf476): the serve watchdog for this
        // loop.  A run whose verify windows and prompt chunks stop beating for that long prints the stage it is in and
        // the stall report, then ends.
        if (const char* sw = archi::env::get("ARCHI_SPEC_WATCH"); sw != nullptr && std::atoi(sw) > 0) {
            const int limit = std::atoi(sw);
            O::progress().busy.store(true);
            std::thread([limit] {
                typename O::ProgressT& pr = O::progress();
                uint64_t last = pr.beats.load(), ticks_at = pr.ticks.load();
                auto since = std::chrono::steady_clock::now();
                for (;;) {
                    std::this_thread::sleep_for(std::chrono::seconds(1));
                    const auto now = std::chrono::steady_clock::now();
                    const uint64_t b = pr.beats.load();
                    if (b != last) { last = b; ticks_at = pr.ticks.load(); since = now; continue; }
                    if (now - since < std::chrono::seconds(limit)) continue;
                    std::fprintf(stderr, "architec generate: no progress for %d s (%s)\n", limit, O::call_stage_text().c_str());
                    O::call_stall_report(stderr, pr.ticks.load() - ticks_at);
                    O::release_gpu_waits(stderr);
                    std::fflush(stderr);
                    std::abort();
                }
            }).detach();
        }
        while ((int64_t) produced.size() < max_new) {
            // Phase Q-UMA1 (4-Layer Safety Layer 3C): runtime physical RAM pressure guard on UMA.
            if (is_uma_igpu_cli) {
                const auto osm_rt = archi_own::q4_uma::query_os_memory();
                const auto press = archi_own::q4_uma::evaluate_uma_ram_pressure(osm_rt.avail_phys_bytes, osm_rt.valid);
                if (press != archi_own::q4_uma::UmaRamPressure::Ok && ver.uma_cold_reader_active() &&
                    ver.uma_cold_reader().l2_capacity_bytes() > 0) {
                    const size_t freed_mib = ver.uma_cold_reader().l2_used_bytes() >> 20;
                    ver.uma_cold_reader().enable_l2_cache(0);
                    ver.uma_cold_reader().clear_l2_cache();
                    std::fprintf(stderr,
                                 "architec generate: uma_safety_guard: avail_phys=%.2f GiB < 1.50 GiB -> released L2 "
                                 "cache (%zu MiB)\n",
                                 (double) osm_rt.avail_phys_bytes / 1073741824.0, freed_mib);
                }
                if (press == archi_own::q4_uma::UmaRamPressure::AbortRequest) {
                    std::fprintf(stderr,
                                 "architec generate: uma_safety_guard: avail_phys=%.2f GiB < 0.75 GiB -> aborting "
                                 "generation safely to prevent system freeze\n",
                                 (double) osm_rt.avail_phys_bytes / 1073741824.0);
                    break;
                }
            }
            const Clock::time_point t0 = Clock::now();
            O::progress_at("spec loop: choosing the window", (int64_t) produced.size());
            int T = S_mtp;
            if (use_mtp && !minp_rule) {
                const int pol_t = policy.mtp_window(dprob.data(), S_mtp);
                T = evict_adaptive_on ? std::min(pol_t, evict_ctl.select_verify_window(n_drafts_made, dprob.data(), S_mtp))
                                      : pol_t;
            }
            else if (use_mtp && o.spec_min_p > 0.0) {
                T = 1;
                while (T < S_mtp && dprob[(size_t) T - 1] >= (float) o.spec_min_p) ++T;
            }
            if (first_window) T = 1;
            bool from_sfx = false;
            int sfx_match = 0;
            if (o.suffix_draft > 0 && !first_window) {
                const int k = sfx.propose(o.spec - 1, sbuf.data());
                sfx_match = sfx.last_match();
                if (k > 0 && (!use_mtp || sbuf[0] == drafts[0])) {
                    const typename O::DraftPickT pk = policy.choose(T, k, sfx_match);
                    if (pk.lookup) { T = pk.t; from_sfx = true; }
                }
            }
            // The window's rows sit at p .. p + T - 1, and past the context there is no cell to verify them in: near
            // its end the window takes only the rows that fit (the admission checked the prompt and max_new, which a
            // full window can overrun)
            int room = (int) std::min<int64_t>(o.spec, o.max_context - p);
            const bool uma_gpu_only_cold = evict_adaptive_on && use_mtp && ver.uma_cold_reader_active();
            if (adapt_period > 0 && !uma_gpu_only_cold && O::call_adapt_cuts_windows())
                room = (int) std::min<int64_t>(room, (p / adapt_period + 1) * adapt_period - p);
            T = std::min(T, room);
            // A window size whose graph is not captured yet takes VRAM to capture.  Where too little is free (the
            // expert cache fills the card, the reserve held the smaller windows' graphs) the largest size that fits
            // runs instead: the B70 at 262K had 22 MiB left when its 6-token window was captured, and the capture
            // ran it out of memory.
            const int T_before_fit = T;
            while (T > 1 && !ver.window_fits(T)) --T;
            if (is_uma_igpu_cli && T < T_before_fit) {
                static bool s_logged_uma_deg_cli = false;
                if (!s_logged_uma_deg_cli) {
                    s_logged_uma_deg_cli = true;
                    std::fprintf(stderr,
                                 "architec generate: uma_safety_guard: degraded new graph capture window %d -> %d "
                                 "(avail_phys < 2.00 GiB or VRAM headroom tight)\n",
                                 T_before_fit, T);
                }
            }
            // --lookup-chain: what followed an earlier occurrence of the context + the MTP's drafts, after them
            int chain_n = 0, cm = 0;
            if (o.lookup_chain > 0 && use_mtp && !first_window && !from_sfx && T < room) {
                int csrc = -1;
                const int nt = O::call_chain_tail(sfx, drafts.data(), T - 1, ctail);
                chain_n = O::propose_from_sources(lookup_src, ctail.data(), nt, T - 1,
                                                             std::min(o.lookup_chain, room - T), o.lookup_chain_min,
                                                             cbuf.data(), &cm, &csrc);
                if (chain_n > 0 && archi::env::get("ARCHI_LOOKUP_CHAIN_FIXED") == nullptr) {
                    double p_mtp = 1.0;
                    for (int i = 0; i < T - 1; ++i) p_mtp *= dprob[(size_t) i];
                    chain_n = policy.chain(T, p_mtp, chain_n, cm);
                }
            }
            const int T_mtp = T;
            T += chain_n;
            const bool timed_round = !first_window;
            ++window_hist[(size_t) T];
            if (p + T > o.max_context) {
                std::fprintf(stderr, "architec generate: ran out of context at position %lld\n", (long long) p);
                return 2;
            }
            window[0] = x;
            for (int i = 1; i < T; ++i) {
                const size_t at = produced.size() - 1 + (size_t) i;
                int32_t d = from_sfx ? sbuf[(size_t) i - 1] : use_mtp ? drafts[(size_t) i - 1]
                                                    : at < oracle.size() ? (int32_t) oracle[at] : 0;
                if (i >= T_mtp) d = cbuf[(size_t) (i - T_mtp)];
                if (o.spec_corrupt > 0 && (++corrupt_counter % o.spec_corrupt) == 0) d = (d + 1) % (int32_t) n_vocab;
                window[(size_t) i] = d;
            }
            drive.d.layers = 0;
            drive.d.experts = 0;
            drive.d.failed = false;
            // #463: the previous adapt round's copies land first - with a non-blocking query, whether a swapped-in
            // expert ran on the GPU or the CPU (they round differently) depended on the copy's timing
            // (ARCHI_ADAPT_NOWAIT=1: 0.1.37's non-blocking query, the A/B)
            if (O::call_adapt_nowait()) apply_pending(false);
            else if (pending.empty() || ++pending_age >= O::call_adapt_lag()) apply_pending(true);
            const double wait_before_cli = ver.ms_wait;
            if (!ver.run(T, window.data(), p, O::call_drive_pool_multi, &drive, outv.data(), err)) {
                std::fprintf(stderr, "architec generate: %s\n", err.c_str());
                return 1;
            }
            const double wait_delta_cli = std::max(0.0, ver.ms_wait - wait_before_cli);
            const double run_elapsed_cli = std::max(0.1, std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            if (drive.d.failed) {
                std::fprintf(stderr, "architec generate: the expert pool failed at layer %lld expert %lld: %s\n",
                             (long long) drive.d.fail_layer, (long long) drive.d.fail_expert,
                             drive.d.fail ? drive.d.fail : "(no message)");
                return 1;
            }
            if (hashes != nullptr) {   // FNV-1a over the window's final residual rows (a test path: a plain copy)
                const size_t n_floats = (size_t) T * (size_t) (g.hc * g.n_embd);
                hash_rows.resize(n_floats);
                if (!O::gpu_copy(hash_rows.data(), ver.final_R_all(), n_floats * sizeof(float))) {
                    std::fprintf(stderr, "architec generate: --window-hashes: %s\n", O::gpu_last_error());
                    return 1;
                }
                uint64_t h = 1469598103934665603ull;
                const auto* bytes = reinterpret_cast<const uint8_t*>(hash_rows.data());
                for (size_t i = 0; i < n_floats * sizeof(float); ++i) h = (h ^ bytes[i]) * 1099511628211ull;
                std::fprintf(hashes, "%lld %lld %d %016llx", (long long) rounds, (long long) p, T, (unsigned long long) h);
                for (int i = 0; i < T; ++i) std::fprintf(hashes, " %d", (int) outv[(size_t) i]);
                std::fprintf(hashes, "\n");
            }
            if (!follow.empty()) {   // the continuation stands in for the argmax
                const size_t k0 = produced.size();
                for (int i = 0; i < T && k0 + (size_t) i < follow.size(); ++i) {
                    fdiff[(size_t) i] = outv[(size_t) i] != (int32_t) follow[k0 + (size_t) i];
                    outv[(size_t) i] = (int32_t) follow[k0 + (size_t) i];
                }
            }
            int a = 0;
            while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;
            if (!from_sfx && !first_window) {
                policy.observe_mtp_drafts(dprob.data(), T_mtp, a);   // before the next drafts
                if (evict_adaptive_on && T_mtp > 1)
                    evict_ctl.observe_round(dprob.data(), T_mtp, std::min(a, T_mtp - 1),
                                            archi_own::mtp_adaptive_q4::last_verify_unique_experts(), (int) ss.k,
                                            all_res_cli ? -1.0 : (wait_delta_cli / run_elapsed_cli));
            }
            if (first_window) {
                first_window = false;
                ttft_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
            }
            // plan v0.3 P6: the adaptive tier's host work (ranking, copy submission) runs on its own thread while the
            // GPU commits and drafts; it touches only the residency tables, which nothing reads until the next window
            std::thread adapt_thr;
            bool adapt_ok = true;
            if (adapt_period > 0) ver.add_routing(drive.d.usage.data(), g.n_expert, a + 1);
            if (adapt_auto && (int64_t) produced.size() >= archi_own::adapt_tier_b70::kAdaptDecideAt) {
                adapt_auto = false;
                adapt_period = O::call_auto_adapt_period(ver, adapt_period, srcp == &src && !src.complement_ready(), "generate");
            }
            if (adapt_period > 0 && (p + a + 1) / adapt_period > p / adapt_period)
                adapt_thr = std::thread([&] {
                    O::name_this_thread("architec-adapt");
                    O::aux_cpus_pin_current_thread();
                    adapt_ok = adapt();
                });
            O::progress_at("spec loop: commit", (int64_t) T);
            if (!ver.commit(a + 1, err)) {
                if (adapt_thr.joinable()) adapt_thr.join();
                std::fprintf(stderr, "architec generate: %s\n", err.c_str());
                return 1;
            }
            ++rounds;
            drafts_total += T - 1;
            drafts_ok += a;
            ++accepted_hist[(size_t) a];
            if (from_sfx) { ++sfx_windows; sfx_drafts += T - 1; sfx_ok += a; }
            if (chain_n > 0) { ++chain_windows; chain_drafts += chain_n; chain_ok += std::max(0, a - (T_mtp - 1)); }
            bool eos = false;
            int emitted = 0;
            for (int i = 0; i <= a && (int64_t) produced.size() < max_new && !eos; ++i, ++emitted) {
                produced.push_back(outv[(size_t) i]);
                if (sfx_on) sfx.append(outv[(size_t) i]);
                if (o.lookup_chain > 0) O::call_extra_sources_append(&outv[(size_t) i], 1);
                eos = o.stop_eos && std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) outv[(size_t) i]) != o.eos_ids.end();
                if (!follow.empty()) { follow_differ += fdiff[(size_t) i]; ++follow_emitted; }
            }
            if (dump != nullptr && emitted > 0) {   // the rows of the emitted tokens; the rejected drafts' are not
                window_logits.resize((size_t) emitted * (size_t) n_vocab);
                if (!ver.read_logits(emitted, window_logits.data(), err)) {
                    if (adapt_thr.joinable()) adapt_thr.join();
                    std::fprintf(stderr, "architec generate: %s\n", err.c_str());
                    return 1;
                }
                for (int i = 0; i < emitted; ++i) {
                    if (!O::logits_selected(p + i - dump_first, dump_positions, o.logits_stride))
                        continue;
                    const float* row = window_logits.data() + (size_t) i * (size_t) n_vocab;
                    if (std::fwrite(row, sizeof(float), (size_t) n_vocab, dump) != (size_t) n_vocab) {
                        if (adapt_thr.joinable()) adapt_thr.join();
                        std::fprintf(stderr, "architec generate: cannot write logits at position %lld\n", (long long) p + (long long) i);
                        return 1;
                    }
                }
            }
            if (eos) {
                if (adapt_thr.joinable()) adapt_thr.join();
                total_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                break;
            }
            const bool drafted = !use_mtp || (int64_t) produced.size() >= max_new ||
                                 mtp.draft(T, outv.data(), p, a, drafts.data(), err, dprob.data(), draft_more, &n_drafts_made);
            if (adapt_thr.joinable()) adapt_thr.join();
            if (!adapt_ok) return 1;
            if (!drafted) {
                std::fprintf(stderr, "architec generate: %s\n", err.c_str());
                return 1;
            }
            x = outv[(size_t) a];
            p += a + 1;
            const double round_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            total_ms += round_ms;
            // A round that captured its window's graph is not the window's cost: on the RX 9060 XT (Gyro-M, 1K) the
            // first 3-token round priced T3 above T4, and the 5- and 6-token windows, scaled from it, were never tried
            // (upstream took them 12 times)
            const bool timed = timed_round && !ver.captured_last();
            if (timed && chain_n == 0) policy.observe(from_sfx, T, a, sfx_match, round_ms);
            else if (timed) policy.observe_chain(T_mtp, chain_n, a, cm, round_ms);
            if (rounds % 64 == 0)
                std::fprintf(stderr, "architec generate: position %lld, %lld tokens, %lld rounds\n", (long long) p,
                             (long long) produced.size(), (long long) rounds);
        }
        // the last commit (set_commit_async) before anything reads the session again
        if (!ver.wait_commit(err)) {
            std::fprintf(stderr, "architec generate: %s\n", err.c_str());
            return 1;
        }
        if (hashes != nullptr) std::fclose(hashes);
        ss_stats.spec_ran = true;
        ss_use_mtp = use_mtp;
        ss_stats.verify_profile = ver.profile_report();
        ss_stats.windows = rounds;
        ss_stats.drafts_accepted = drafts_ok;
        ss_stats.drafts_offered = drafts_total;
        ss_stats.follow_enabled = !follow.empty();
        ss_stats.follow_differ = follow_differ;
        ss_stats.follow_emitted = follow_emitted;
        ss_stats.window_hist = window_hist;
        ss_stats.accepted_hist = accepted_hist;
        ss_stats.sfx_windows = sfx_windows;
        ss_stats.sfx_ok = sfx_ok;
        ss_stats.sfx_drafts = sfx_drafts;
        ss_stats.chain_windows = chain_windows;
        ss_stats.chain_ok = chain_ok;
        ss_stats.chain_drafts = chain_drafts;
        ss_stats.ver_ms_wait = ver.ms_wait;
        ss_stats.ver_ms_pool = ver.ms_pool;
        ss_stats.ver_ms_host = ver.ms_host;
        ss_stats.ver_ms_commit = ver.ms_commit;
        ss_stats.multi_misses_delta = drive.d.multi_misses - misses0;
        ss_stats.multi_entries_delta = drive.d.multi_entries - entries0;
        ss_stats.resident_reads_delta = src.ram_reads() - ram_reads0;
        ss_stats.resident_count = src.resident_count();
        ss_stats.resident_bytes = src.resident_bytes();
        ss_stats.gguf_mode = src.gguf_mode();
        ss_stats.file_reads_delta = src.file_reads() - file_reads0;
        ss_stats.file_bytes_delta = src.file_read_bytes() - file_bytes0;
        ss_stats.io_stats_on = src.io_stats();
        if (rounds > 0 && src.io_stats()) {
            const typename O::FileIoCounters io = src.io_counters();
            ss_stats.io_cached_bytes_delta = io.cached_bytes - io0.cached_bytes;
            ss_stats.io_uncached_bytes_delta = io.uncached_bytes - io0.uncached_bytes;
            ss_stats.io_zero_copies_delta = src.zero_copies() - zc0;
            ss_stats.io_pf_read_blobs_delta = io.pf_read_blobs - io0.pf_read_blobs;
            ss_stats.io_pf_used_delta = io.pf_used - io0.pf_used;
            ss_stats.io_pf_unused_delta = io.pf_unused - io0.pf_unused;
            ss_stats.io_pf_resident_skips_delta = io.pf_resident_skips - io0.pf_resident_skips;
            ss_stats.io_pf_dropped_delta = io.pf_dropped - io0.pf_dropped;
            ss_stats.io_pread_bytes_delta = io.pread_bytes - io0.pread_bytes;
            ss_stats.io_pread_n_delta = io.pread_n - io0.pread_n;
            ss_stats.io_crit_us_delta = io.crit_us - io0.crit_us;
            ss_stats.io_gate_on = src.gate_on();
            ss_stats.io_gate_open = src.gate_open();
            ss_stats.io_gate_ratio = src.gate_ratio();
            ss_stats.io_gate_useful = src.gate_useful();
            ss_stats.io_gate_closed_windows = src.gate_closed_windows();
            ss_stats.io_gate_flips = src.gate_flips();
        }
        if (rounds > 0) {
            ss_stats.major_faults_delta = major_faults() - majflt0;
#if defined(_WIN32)
            ss_stats.win_commit_mib = O::call_mem_sample().commit_mib;
#else
            std::ifstream st("/proc/self/status");
            for (std::string l; std::getline(st, l);)
                if (l.rfind("VmSwap:", 0) == 0) ss_stats.swap_kb = std::strtoll(l.c_str() + 7, nullptr, 10);
#endif
        }
        ss_stats.pool_ms_multi_gu = pool.ms_multi_gu;
        ss_stats.pool_ms_multi_q = pool.ms_multi_q;
        ss_stats.pool_ms_multi_down = pool.ms_multi_down;
        ss_stats.pool_multi_bytes = pool.multi_bytes;
        ss_stats.drive_cpu_ms_delta = drive.cpu_ms - pool_ms0;
        ss_stats.dispatch_ms_plan = drive.d.ms_plan;
        ss_stats.dispatch_ms_actq = drive.d.ms_actq;
        ss_stats.dispatch_ms_jobs = drive.d.ms_jobs;
        ss_stats.dispatch_ms_run = drive.d.ms_run;
        ss_stats.swaps_total = swaps_total;
        ss_stats.adapt_period = adapt_period;
        ss_stats.ms_adapt = ms_adapt;
        ss_stats.pcie_num = drive.d.pcie_num;
        ss_stats.pcie_experts_delta = drive.d.pcie_experts - pcie0;
        ss_stats.mtp_ms_draft = mtp.ms_draft;
        ss_stats.mtp_rounds = mtp.rounds;
        ss_stats.mtp_ms_prefill = mtp.ms_prefill;
        ss_stats.mtp_vram_bytes = mtp.vram_bytes();
    }

    if (dump != nullptr && std::fclose(dump) != 0) {
        std::fprintf(stderr, "architec generate: cannot finish logits dump\n");
        return 1;
    }
    if (layer_dump != nullptr) {
        layer_dump_file.reset();
        layer_dump = nullptr;
        O::gpu_free(layer_stage);
        ss_stats.layers_dumped = true;
    }
    if (half_dump != nullptr) {
        half_dump_file.reset();
        half_dump = nullptr;
        O::gpu_free(half_stage);
        ss_stats.halves_dumped = true;
    }
    if (routing != nullptr) {
        std::fclose(routing);
        drive.routing = nullptr;
        ss_stats.routing_dumped = true;
    }
    if (!o.dump_mixed.empty()) {
        std::vector<float> mx((size_t) g.n_embd);
        if (!O::gpu_copy(mx.data(), ss.block.mixed, mx.size() * sizeof(float))) {
            std::fprintf(stderr, "architec generate: reading mixed back failed\n");
            return 1;
        }
        std::FILE* mf = std::fopen(o.dump_mixed.c_str(), "wb");
        if (mf == nullptr) {
            std::fprintf(stderr, "architec generate: cannot write %s\n", o.dump_mixed.c_str());
            return 1;
        }
        std::fwrite(mx.data(), sizeof(float), mx.size(), mf);
        std::fclose(mf);
        double s2 = 0, mag = 0;
        for (float v : mx) { s2 += (double) v * (double) v; mag += std::fabs((double) v); }
        ss_stats.mixed_dumped = true;
        ss_stats.mixed_rms = std::sqrt(s2 / (double) mx.size());
        ss_stats.mixed_mean_abs = mag / (double) mx.size();
    }
    if (!o.dump_residual.empty()) {
        std::vector<float> R((size_t) g.hc * g.n_embd);
        if (!O::gpu_copy(R.data(), ss.R, R.size() * sizeof(float))) {
            std::fprintf(stderr, "architec generate: reading R back failed\n");
            return 1;
        }
        std::FILE* rf = std::fopen(o.dump_residual.c_str(), "wb");
        if (rf == nullptr) {
            std::fprintf(stderr, "architec generate: cannot write %s\n", o.dump_residual.c_str());
            return 1;
        }
        const int32_t hdr[2] = {(int32_t) g.hc, (int32_t) g.n_embd};
        std::fwrite(hdr, sizeof hdr, 1, rf);
        std::fwrite(R.data(), sizeof(float), R.size(), rf);
        std::fclose(rf);
        double mag = 0, mx = 0;
        int bad = 0;
        for (float v : R) {
            if (!std::isfinite(v)) ++bad;
            else { mag += std::fabs((double) v); mx = std::max(mx, (double) std::fabs((double) v)); }
        }
        ss_stats.residual_dumped = true;
        ss_stats.residual_nonfinite = bad;
        ss_stats.residual_mean_abs = mag / (double) R.size();
        ss_stats.residual_max_abs = mx;
    }

    // M7-5 (B2): single-shot CLI summary & --stats output delegated to own/runtime/cli_runner_b70.hpp (MIT)
    archi_own::cli_runner_b70::SingleShotConfig ss_cfg;
    ss_cfg.tokens = o.tokens;
    ss_cfg.n_layers = g.n_layers;
    ss_cfg.n_embd = g.n_embd;
    ss_cfg.hc = (int32_t) g.hc;
    ss_cfg.spec = o.spec;
    ss_cfg.use_mtp = ss_use_mtp;
    ss_cfg.spec_window = o.spec_window;
    ss_cfg.spec_min_p = o.spec_min_p;
    ss_cfg.suffix_draft = o.suffix_draft;
    ss_cfg.lookup_chain = o.lookup_chain;
    ss_cfg.adapt_enabled = !drive.d.usage.empty();
    ss_cfg.dump_layers = o.dump_layers;
    ss_cfg.dump_halves = o.dump_halves;
    ss_cfg.half_stride = half_stride;
    ss_cfg.dump_routing = o.dump_routing;
    ss_cfg.dump_mixed = o.dump_mixed;
    ss_cfg.dump_residual = o.dump_residual;
    ss_cfg.stage_timing = o.stage_timing;
    ss_cfg.stats = o.stats;
    ss_cfg.expert_cache = o.expert_cache;
    for (int r = 0; r < 3; ++r) ss_cfg.expert_cache_remote[(size_t) r] = o.expert_cache_remote[(size_t) r];

    ss_stats.produced.assign(produced.begin(), produced.end());
    ss_stats.total_ms = total_ms;
    ss_stats.prefill_ms = prefill_ms;
    ss_stats.ttft_ms = ttft_ms;
    ss_stats.phase_tokens = phase_tokens;
    ss_stats.ms_ple = ms_ple;
    ss_stats.ms_embed = ms_embed;
    ss_stats.ms_layers = ms_layers;
    ss_stats.ms_head = ms_head;
    ss_stats.ms_readback = ms_readback;
    ss_stats.ms_sample = ms_sample;
    ss_stats.ple_io_report = ple_table.io_report();
    ss_stats.drive_calls = drive.calls;
    ss_stats.drive_cpu_ms = drive.cpu_ms;
    pool.phase_ms(ss_stats.pool_wait_park_ms, ss_stats.pool_drain_ms, ss_stats.pool_repark_ms);
    ss_stats.expert_blobs_read = srcp->reads();
    for (int r = 0; r < 3; ++r)
        if (o.expert_cache_remote[(size_t) r] > 0)
            ss_stats.remote_computed[(size_t) r] = remote_experts[(size_t) r].computed();
    ss_stats.cache_hits = drive.d.cache_hits;
    ss_stats.cache_admitted = drive.d.cache_admitted;
    ss_stats.cache_refused = drive.d.cache_refused;
    ss_stats.hit_ready = drive.d.hit_ready;
    ss_stats.hit_late = drive.d.hit_late;
    ss_stats.xcache_resident = xcache.resident();
    ss_stats.xcache_slots = xcache.slots();
    ss_stats.kvg_on = kvg.on;
    ss_stats.kvg_cells = kvg.cells;
    ss_stats.kvg_grows = kvg.grows;
    ss_stats.kvg_trims = kvg.trims;
    ss_stats.kvg_evicted = kvg.evicted;
    ss_stats.kvg_refilled = kvg.refilled;
    ss_stats.tgraph_captured = tgraph.captured;
    ss_stats.tgraph_calls = tgraph.calls;
    ss_stats.tgraph_ms_wait = tgraph.ms_wait;
    ss_stats.tgraph_ms_pool = tgraph.ms_pool;
    ss_stats.tgraph_flushes = tgraph.flushes;

    struct ExtraStatsCtx {
        const typename O::SessionGraphsT* gr;
        int64_t n_layers;
        double total_ms;
        double pool_positions;
    } extra_ctx{&gr, g.n_layers, total_ms, g.n_layers > 0 ? (double) drive.calls / (double) g.n_layers : 0.0};
    archi_own::cli_runner_b70::SingleShotOps ss_ops;
    ss_ops.ctx = &extra_ctx;
    ss_ops.stage_timing_report = [](int64_t nl, void*) { O::stage_timing_report(nl); };
    ss_ops.print_extra_stats = [](int64_t decoded, void* c) {
        const auto& x = *static_cast<const ExtraStatsCtx*>(c);
        if (x.gr->captured && x.gr->calls_total > 0) {
            const double decode_ms = decoded > 0 ? x.total_ms / (double) decoded : 0.0;
            const int64_t positions = x.gr->calls_total;
            std::printf("%-24s %lld of %lld over %lld positions\n", "  rings seen MID-GRAPH",
                        (long long) x.gr->rings_mid_graph, (long long) x.n_layers * (long long) positions,
                        (long long) positions);
            std::printf("%-24s %.3f ms of a %.3f ms layer\n", "  ring latency",
                        x.gr->ms_to_ring / (double) (x.n_layers * positions), decode_ms / (double) x.n_layers);
            const double perlap = (double) (x.n_layers * positions);
            std::printf("%-24s %.3f ms/token over %.0f positions (%.3f ms/layer, after the ring)\n",
                        "  host after ring", x.pool_positions > 0.0 ? x.gr->ms_host / x.pool_positions : 0.0,
                        x.pool_positions, x.gr->ms_host / perlap);
        }
    };
    archi_own::cli_runner_b70::print_single_shot_summary(ss_cfg, ss_stats, ss_ops);

    if (dump != nullptr) std::printf("%-24s %s\n", "logits dumped", o.dump_logits.c_str());

    if (o.ephemeral) {
        O::session_zero(ss, g, nullptr, main_cs);
        O::gpu_stream_sync(main_cs);
        archi_own::q4_ephemeral::secure_zero_vector(o.tokens);
        archi_own::q4_ephemeral::secure_zero_vector(logits);
        archi_own::q4_ephemeral::secure_zero_vector(fill_tmp);
        archi_own::q4_ephemeral::secure_zero_vector(drive.d.usage);
    }
    O::session_graphs_free(gr);
    O::doorbell_free(db);
    O::gpu_free(d_next);
    O::gpu_free(d_logits);
    O::gpu_free(d_emb);
    O::gpu_free(d_parts);
    O::session_release(ss);
    O::gpu_free(sbuf);
    O::gpu_free(arena);
    return 0;

}

}  // namespace archi_own::cli_exec_driver_b70
