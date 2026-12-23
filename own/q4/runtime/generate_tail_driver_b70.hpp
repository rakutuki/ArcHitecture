// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/runtime/generate_tail_driver_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/generate_tail_driver_b70.hpp - ArcHitecture Phase 7-9 (Track B5): the tail of `generate`'s main(): everything after the start-up drivers (session is up .. host_pin .. resident .. lend) up to the --serve / single-shot CLI dispatch.
// Header-only C++20, zero strata/ or sycl/.  The concrete types and functions come in through `Ops`; the serve and CLI drivers' view of the engine through `DOps`.
#pragma once

#include <algorithm>
#include "../../runtime/env_b70.hpp"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "../../memory/host_arena_pager.hpp"
#include "../../memory/low_ram_profile_b70.hpp"
#include "../../runtime/batch_scheduler_b70.hpp"
#include "../../runtime/cli_bench_diag_b70.hpp"
#include "cli_exec_driver_b70.hpp"
#include "../../runtime/kv_grow_b70.hpp"
#include "q4_ephemeral_q4.hpp"
#include "q4_uma_policy_q4.hpp"
#include "serve_subsystem_driver_b70.hpp"

namespace archi_own::generate_tail_driver_b70 {

template <class Ops, class DOps, class Vars>
inline int run_generate_tail(Vars&& tail_vars_) {
    namespace cbd = archi_own::cli_bench_diag_b70;
    using core_Doorbell = typename Ops::core_Doorbell;
    using core_ExpertCache = typename Ops::core_ExpertCache;
    using core_ExpertSource = typename Ops::core_ExpertSource;
    using core_FileExpertSource_Pin = typename Ops::core_FileExpertSource_Pin;
    using core_ModelGeometry = typename Ops::core_ModelGeometry;
    using core_OnDevice = typename Ops::core_OnDevice;
    using core_SessionGraphs = typename Ops::core_SessionGraphs;
    using core_SessionLoopScratch = typename Ops::core_SessionLoopScratch;
    using core_SessionState = typename Ops::core_SessionState;
    using core_TokenGraph = typename Ops::core_TokenGraph;
    using core_TokenHits = typename Ops::core_TokenHits;
    using core_VmmChunk = typename Ops::core_VmmChunk;
    using core_detail_HostMemory = typename Ops::core_detail_HostMemory;
    using kernels_SamplerParams = typename Ops::kernels_SamplerParams;
    using Clock = typename Ops::Clock;
    using DumpFile = typename Ops::DumpFile;
        [[maybe_unused]] auto& startup_chrono = std::get<0>(tail_vars_);
        [[maybe_unused]] auto& o = std::get<1>(tail_vars_);
        [[maybe_unused]] auto& pcie_given = std::get<2>(tail_vars_);
        [[maybe_unused]] auto& split_at = std::get<3>(tail_vars_);
        [[maybe_unused]] auto& split_devs = std::get<4>(tail_vars_);
        [[maybe_unused]] auto& split_same = std::get<5>(tail_vars_);
        [[maybe_unused]] auto& multi_gpu = std::get<6>(tail_vars_);
        [[maybe_unused]] auto& kv_rot = std::get<7>(tail_vars_);
        [[maybe_unused]] auto& rope_cfg = std::get<8>(tail_vars_);
        [[maybe_unused]] auto& err = std::get<9>(tail_vars_);
        [[maybe_unused]] auto& startup_prefetcher = std::get<10>(tail_vars_);
        [[maybe_unused]] auto& native_pack = std::get<11>(tail_vars_);
        [[maybe_unused]] auto& native_embed = std::get<12>(tail_vars_);
        [[maybe_unused]] auto& skip = std::get<13>(tail_vars_);
        [[maybe_unused]] auto& arena = std::get<14>(tail_vars_);
        [[maybe_unused]] auto& arena_src = std::get<15>(tail_vars_);
        [[maybe_unused]] auto& wt = std::get<16>(tail_vars_);
        [[maybe_unused]] auto& native_dense = std::get<17>(tail_vars_);
        [[maybe_unused]] auto& d_mrope = std::get<18>(tail_vars_);
        [[maybe_unused]] auto& mrope_host = std::get<19>(tail_vars_);
        [[maybe_unused]] auto& g = std::get<20>(tail_vars_);
        [[maybe_unused]] auto& K = std::get<21>(tail_vars_);
        [[maybe_unused]] auto& cvec_summary = std::get<22>(tail_vars_);
        [[maybe_unused]] auto& cvec_digest = std::get<23>(tail_vars_);
        [[maybe_unused]] auto& sbuf = std::get<24>(tail_vars_);
        [[maybe_unused]] auto& ss = std::get<25>(tail_vars_);
        [[maybe_unused]] auto& main_stream = std::get<26>(tail_vars_);
        [[maybe_unused]] auto& main_cs = std::get<27>(tail_vars_);
        [[maybe_unused]] auto& ckpt_staging = std::get<28>(tail_vars_);
        [[maybe_unused]] auto& ckpt_stream = std::get<29>(tail_vars_);
        [[maybe_unused]] auto& half_stride = std::get<30>(tail_vars_);
        [[maybe_unused]] auto& half_dump_file = std::get<31>(tail_vars_);
        [[maybe_unused]] auto& half_dump = std::get<32>(tail_vars_);
        [[maybe_unused]] auto& half_stage = std::get<33>(tail_vars_);
        [[maybe_unused]] auto& db = std::get<34>(tail_vars_);
        [[maybe_unused]] auto& ple_table = std::get<35>(tail_vars_);
        [[maybe_unused]] auto& d_parts = std::get<36>(tail_vars_);
        [[maybe_unused]] auto& stages = std::get<37>(tail_vars_);
        [[maybe_unused]] auto& last_st = std::get<38>(tail_vars_);
        [[maybe_unused]] auto& batch_mtp = std::get<39>(tail_vars_);
        [[maybe_unused]] auto& mtp = std::get<40>(tail_vars_);
        [[maybe_unused]] auto& slot_mtp = std::get<41>(tail_vars_);
        [[maybe_unused]] auto& draft_geometry = std::get<42>(tail_vars_);
        [[maybe_unused]] auto& n_vocab = std::get<43>(tail_vars_);
        [[maybe_unused]] auto& native_head = std::get<44>(tail_vars_);
        [[maybe_unused]] auto& logits = std::get<45>(tail_vars_);
        [[maybe_unused]] auto& d_logits = std::get<46>(tail_vars_);
        [[maybe_unused]] auto& bslot_ss = std::get<47>(tail_vars_);
        [[maybe_unused]] auto& src = std::get<48>(tail_vars_);
        [[maybe_unused]] auto& srcp = std::get<49>(tail_vars_);
        [[maybe_unused]] auto& fill_tmp = std::get<50>(tail_vars_);
        [[maybe_unused]] auto& pool = std::get<51>(tail_vars_);
        [[maybe_unused]] auto& pool1 = std::get<52>(tail_vars_);
        [[maybe_unused]] auto& xcache = std::get<53>(tail_vars_);
        [[maybe_unused]] auto& profile = std::get<54>(tail_vars_);
        [[maybe_unused]] auto& profile_loaded = std::get<55>(tail_vars_);
        [[maybe_unused]] auto& profile_all = std::get<56>(tail_vars_);
        [[maybe_unused]] auto& gdn_snapshot_bytes = std::get<57>(tail_vars_);
        [[maybe_unused]] auto& stage_of = std::get<58>(tail_vars_);
        [[maybe_unused]] auto& auto_cache = std::get<59>(tail_vars_);
        [[maybe_unused]] auto& reserve_adapted = std::get<60>(tail_vars_);
        [[maybe_unused]] auto& remote_experts = std::get<61>(tail_vars_);
        [[maybe_unused]] auto& drive = std::get<62>(tail_vars_);
        [[maybe_unused]] auto& routing = std::get<63>(tail_vars_);
        [[maybe_unused]] auto& pool_fn = std::get<64>(tail_vars_);
        [[maybe_unused]] auto& hit_fn = std::get<65>(tail_vars_);
        [[maybe_unused]] auto& pool_user = std::get<66>(tail_vars_);
        [[maybe_unused]] auto& gr = std::get<67>(tail_vars_);
    std::fprintf(stderr, "architec generate: session is up (engine %s)\n", Ops::engine_version());
    auto run_head = [&](void* stream) -> bool {
        if (!native_head.loaded())
            return Ops::core_lm_head(wt, g, ss.block, d_logits, stream, err);
        return Ops::core_lm_head_mix(wt, g, ss.block, stream, err) &&
               native_head.run(ss.block.mixed, d_logits, stream, err);
    };
    float* d_emb = nullptr;
    if (!Ops::gpu_alloc_device(&d_emb, (size_t) g.n_embd * 4)) {
        std::fprintf(stderr, "architec generate: the embedding buffer failed\n");
        return 1;
    }
    // **`sample_tokens` TAKES DEVICE POINTERS.**  It is a kernel launch; `logits` and `out` are both read and
    // written on the device.  Passing `logits.data()` - the host vector - faults inside the kernel and the
    // error surfaces at the NEXT synchronising call, which here was the next token's `embed_row`, reporting an
    // illegal access on a weight plane.  Nothing in the parameter names said device.
    int* d_next = nullptr;
    if (!Ops::gpu_alloc_device(&d_next, sizeof(int))) {
        std::fprintf(stderr, "architec generate: the sampler output buffer failed\n");
        return 1;
    }

    // **`R` IS BOTH THE INPUT AND THE OUTPUT, SO THE NEW TOKEN'S EMBEDDING HAS TO REPLACE THE OLD RESIDUAL.**
    // At `pos == 0` that is `session_zero`, which is the reference's own initial condition - the embedding
    // broadcast to all `hc` streams.  After that `session_zero` would also wipe the recurrence, so the
    // broadcast is done directly.  Getting this wrong is invisible for exactly one token.
    void* token_stream = o.stream_token ? main_cs : nullptr;
    auto put_input = [&](int64_t tok, int64_t pos) -> bool {
        if (!Ops::core_embed_row(wt, g, tok, d_emb, token_stream, err)) {
            std::fprintf(stderr, "architec generate: %s\n", err.c_str());
            return false;
        }
        if (pos == 0) {
            Ops::core_session_zero(ss, g, d_emb, token_stream);
        } else {
            for (int64_t c = 0; c < g.hc; ++c)
                if (!Ops::gpu_copy_async(ss.R + (size_t) c * g.n_embd, d_emb, (size_t) g.n_embd * 4, token_stream)) {
                    std::fprintf(stderr, "architec generate: the residual broadcast failed\n");
                    return false;
                }
        }
        return o.stream_token || Ops::gpu_device_sync();
    };

    kernels_SamplerParams sp;
    sp.greedy = o.greedy;
    sp.seed = o.seed;
    sp.top_k = o.top_k;
    sp.top_p = o.top_p;
    sp.top_nsigma = o.top_nsigma > 0.0f ? o.top_nsigma : -1.0f;
    sp.temperature = o.temperature;
    // what this run actually samples with (the speculative loop below gets the same parameters); serve samples
    // per request instead
    if (!o.serve) {
        if (sp.greedy || sp.temperature <= 0.0f)
            std::fprintf(stderr, "architec generate: sampling greedy\n");
        else
            std::fprintf(stderr, "architec generate: sampling temperature=%g top_k=%d top_p=%g seed=%llu\n",
                         (double) sp.temperature, sp.top_k > 0 && sp.top_k < 64 ? sp.top_k : 64, (double) sp.top_p,
                         (unsigned long long) sp.seed);
    }

    std::FILE* dump = nullptr;
    // A native pack reads the prompt batched (no head there), so its rows start at the last prompt token: the
    // row of position p is p - dump_first.  The per-token loop and the verify windows both write rows.
    const int64_t dump_first = native_pack ? (int64_t) o.tokens.size() - 1 : 0;
    const int64_t dump_positions = (int64_t) o.tokens.size() - 1 - dump_first + o.max_new;
    if (!o.dump_logits.empty()) {
        if (dump_positions > INT32_MAX || n_vocab > INT32_MAX) {
            std::fprintf(stderr, "architec generate: logits dump dimensions exceed int32\n");
            return 2;
        }
        dump = std::fopen(o.dump_logits.c_str(), "wb");
        if (dump == nullptr) {
            std::fprintf(stderr, "architec generate: cannot write %s\n", o.dump_logits.c_str());
            return 1;
        }
        // **THE COUNT IS `n_prompt - 1 + max_new`, NOT `n_prompt + max_new`.**  The loop writes one row per
        // position from 0, and it stops once `produced` holds `max_new` tokens - and `produced` only starts
        // receiving at position `n_prompt - 1`.  So a 5-token prompt with `--max-new 6` writes 10 rows, and the
        // header used to claim 11.  A header that describes a different file from the one written is the same
        // class of defect as a self-check that verifies the wrong invariant: anything reading the count instead
        // of the size gets a wrong answer that looks authoritative.  `tools/logits_identical.py` caught it by
        // parsing the header and refusing the file.
        const int32_t n_rows = (int32_t) Ops::program_logits_selection_row_count(dump_positions, o.logits_stride);
        const int32_t hdr[2] = {(int32_t) n_vocab, n_rows};
        if (std::fwrite(hdr, sizeof hdr, 1, dump) != 1) {
            std::fprintf(stderr, "architec generate: cannot write logits header\n");
            std::fclose(dump);
            return 1;
        }
    }

    // ---- THE C1 ORACLE: ONE RESIDUAL SNAPSHOT PER LAYER PER POSITION, so the engine can be bisected against
    // `llama-debug`'s `l_last-<il>` node instead of against a single end-to-end perplexity.  The buffer is
    // PINNED because `session_loop` enqueues a device-to-host copy into it after every layer and the transfer
    // would otherwise be staged through a pageable bounce buffer on the critical path.
    DumpFile layer_dump_file;
    std::FILE* layer_dump = nullptr;
    float* layer_stage = nullptr;
    const size_t layer_floats = (size_t) (g.n_layers + 1) * (size_t) g.hc * (size_t) g.n_embd;
    if (!o.dump_layers.empty()) {
        layer_dump_file.reset(std::fopen(o.dump_layers.c_str(), "wb"));
        layer_dump = layer_dump_file.get();
        if (layer_dump == nullptr) {
            std::fprintf(stderr, "architec generate: cannot write %s\n", o.dump_layers.c_str());
            return 1;
        }
        if (!Ops::gpu_alloc_host((void**) &layer_stage, layer_floats * sizeof(float))) {
            std::fprintf(stderr, "architec generate: cannot pin the layer-dump staging buffer\n");
            return 1;
        }
    }

    // ---- prefill is the DECODE PATH ONE TOKEN AT A TIME, which `phase-2-correct-engine.md:12-13` says is
    // fine here: "process the prompt through the decode-style graphs in small batches; a 19K-token prompt will
    // take minutes".  A real batched prefill is P2.S6's other half and is not this.
    //
    // **THE LOOP IS `feed -> 48 layers -> head -> sample -> feed`, AND THE FIRST GENERATED TOKEN COMES FROM THE
    // LAST *PROMPT* POSITION.**  The first version sampled only on the decode positions, so `produced` was
    // still empty when the first generated position asked for `produced.back()` - an out-of-bounds read on an
    // empty vector.  Teacher forcing below is what makes the distinction unnecessary to special-case: for every
    // position before the last prompt one, the next input is the PROMPT's next token, and after that it is the
    // sampled one.
    std::vector<int64_t> produced;
    double total_ms = 0;
    double prefill_ms = 0;   // positions 0 .. n_prompt-2: prompt tokens that only condition
    const typename Clock::time_point t_start = Clock::now();
    double ttft_ms = 0;
    const int64_t n_prompt = (int64_t) o.tokens.size();
    int64_t tok = o.tokens[0];

    // ---- THE PURE-GPU MEASUREMENT.  `session_replay` launches all 48 `pre` graphs back to back on one stream
    // with NO host work between them - no doorbell poll, no pool, no parts copy - so what it times is the GPU
    // executing the layer sequence and nothing else.  It had been declared, defined and never called since the
    // day it was written.
    //
    // **THIS IS THE MEASUREMENT THAT SAYS WHETHER THE ENGINE IS HOST-BOUND OR GPU-BOUND**, and the stage table
    // cannot answer it: those events measure the interval between two marks on a stream, which includes every
    // gap where the GPU sat idle waiting for the host to enqueue the next kernel.  In `--no-capture` those gaps
    // are the host's launch latency and they are proportional to the KERNEL COUNT rather than to any work, so
    // the no-capture stage shares are shares of kernel count - which is why the attention block, with the most
    // kernels, looks like 55% of the token there.
    // ---- R0.9: THE PER-STAGE TABLE ON THE CAPTURED GRAPH.
    // M7-5 (B1): non-serve GPU diagnostics delegated to own/runtime/cli_bench_diag_b70.hpp (MIT)
    if (o.gpu_stages || o.graph_only || o.gpu_only_full) {
        struct DiagCtx {
            const core_ModelGeometry* g;
            core_SessionState* ss;
            core_SessionGraphs* gr;
            core_Doorbell* db;
            void* main_cs;
            std::function<bool(void*)> run_head_fn;
            std::function<void()> cleanup_fn;
        } dctx{&g, &ss, &gr, &db, main_cs, run_head, [&]() {
            if (o.gpu_stages) {
                if (dump != nullptr) std::fclose(dump);
                if (layer_stage != nullptr) Ops::gpu_free(layer_stage);
                Ops::gpu_free(d_emb);
                Ops::gpu_free(d_next);
                Ops::gpu_free(d_logits);
            }
        }};
        cbd::StageDiagOps dops;
        dops.ctx = &dctx;
        dops.doorbell_reset = [](void* c) { Ops::core_doorbell_reset(*static_cast<DiagCtx*>(c)->db); };
        dops.replay_stages = [](double& m, double& f, double& p, std::string& e, void* c) {
            auto* x = static_cast<DiagCtx*>(c);
            return Ops::core_session_replay_stages(*x->g, 0, 0, *x->ss, *x->gr, x->main_cs, m, f, p, e);
        };
        dops.replay_stages_per_layer = [](std::vector<double>& per, double& f, double& p, std::string& e, void* c) {
            auto* x = static_cast<DiagCtx*>(c);
            return Ops::core_session_replay_stages_per_layer(*x->g, 0, 0, *x->ss, *x->gr, x->main_cs, per, f, p, e);
        };
        dops.is_qsa_layer = [](int64_t l, void* c) { return Ops::core_is_qsa_layer(*static_cast<DiagCtx*>(c)->g, l); };
        dops.replay_stage_prefixes = [](std::vector<double>& s5, std::vector<double>& per, std::string& e, void* c) {
            auto* x = static_cast<DiagCtx*>(c);
            return Ops::core_session_replay_stage_prefixes(*x->g, 0, 0, *x->ss, *x->gr, x->main_cs, s5, per, e);
        };
        dops.replay_stage_sweep = [](int k, double& one, std::string& e, void* c) {
            auto* x = static_cast<DiagCtx*>(c);
            return Ops::core_session_replay_stage_sweep(*x->g, 0, 0, *x->ss, *x->gr, x->main_cs, k, one, e);
        };
        dops.replay_pre = [](std::string& e, void* c) {
            auto* x = static_cast<DiagCtx*>(c);
            return Ops::core_session_replay(*x->g, 0, 0, *x->ss, *x->gr, x->main_cs, e);
        };
        dops.replay_full = [](std::string& e, void* c) {
            auto* x = static_cast<DiagCtx*>(c);
            return Ops::core_session_replay_full(*x->g, 0, 0, *x->ss, *x->gr, x->main_cs, e);
        };
        dops.run_head = [](std::string&, void* c) {
            auto* x = static_cast<DiagCtx*>(c);
            return x->run_head_fn(x->main_cs);
        };
        dops.device_sync = [](void*) { return Ops::gpu_device_sync(); };
        dops.stream_sync = [](void* c) { return Ops::gpu_stream_sync(static_cast<DiagCtx*>(c)->main_cs); };
        dops.last_error = [](void*) { return Ops::gpu_last_error(); };
        dops.cleanup = [](void* c) { static_cast<DiagCtx*>(c)->cleanup_fn(); };
        if (o.gpu_stages) return cbd::run_gpu_stages_diag(dops, g.n_layers);
        if (o.graph_only) return cbd::run_graph_only_diag(dops, g.n_layers);
        double ms_l = 0, ms_h = 0;
        const int rc = cbd::run_gpu_only_full_diag(dops, g.n_layers, &ms_l, &ms_h);
        if (rc == 0) {
            std::printf("                  %8.3f ms per layer\n", ms_l / (double) g.n_layers);
            std::printf("                  %8.3f ms LM head\n", ms_h);
        }
        return rc;
    }

    // ---- **THE TOKEN PATH ALLOCATES NOTHING (P2.T10, review finding H3).**
    //
    // `session_loop` used to allocate its pinned staging buffer, its probe event and its host pin ON EVERY
    // TOKEN, and `cudaFreeHost` at the end of each call implicitly synchronises the device - so every token
    // finished with a device-wide sync nobody asked for.  The scratch is created once here and reused; it also
    // owns the host pin for the whole session rather than taking and releasing it per token.
    core_SessionLoopScratch loop_scratch;
    struct ScratchFree {
        core_SessionLoopScratch* p;
        ~ScratchFree() { if (p != nullptr) p->free(); }
    } scratch_free{&loop_scratch};
    // Initialised unconditionally, including under --no-pool: the loop validates the scratch it is handed, so
    // passing a default-constructed one is an error rather than a fallback.  (It was, and the guard caught it -
    // which is the point of the guard.)  One allocation at setup either way.
    if (!loop_scratch.init((size_t) K * g.n_embd * 4, err)) {
        std::fprintf(stderr, "architec generate: %s\n", err.c_str());
        return 1;
    }
    // Plan v0.3 P3: the whole token as ONE graph whenever nothing needs a host step between the ring and post[l]
    // (the VRAM expert tier and the per-layer dumps do).  `--no-token-graph` keeps two graphs per layer.
    core_TokenGraph tgraph;
    struct TokenGraphFree {
        core_TokenGraph* p;
        ~TokenGraphFree() { Ops::core_token_graph_free(*p); }
    } tgraph_free{&tgraph};
    // Plan v0.3 P4: with a PROFILE-filled cache the residency is static, so the hit decision moves onto the
    // device and the token graph keeps it.  (A cache filled on demand still needs the per-layer host path.)
    std::vector<int32_t> host_res;
    int32_t* d_res = nullptr;
    int32_t* d_hit_count = nullptr;

    // ---- THE ELASTIC K/V (--kv-grow; vmm.hpp, upstream 9e3dbfe7).  Allocated for the whole --max-context up front,
    // the K/V of a long context takes VRAM the expert cache could hold more experts in.  Here the K/V pools hold
    // physical memory only for the cells the requests reach.  When a request needs more, slots just below the prompt
    // path's loan give up their experts (the CPU computes those from RAM, like any miss) and their whole chunks are
    // mapped into the K/V; a later short request hands them back and the slots are refilled with the profile's hottest
    // experts.  Neither side's addresses move, so every captured graph stays valid.  The context is never smaller:
    // --max-context cells always fit, the cache simply holds fewer experts while a long one is live.
    // M7-5 (B2): elastic K/V (--kv-grow) state machine delegated to own/runtime/kv_grow_b70.hpp (MIT)
    namespace kvb = archi_own::kv_grow_b70;
    kvb::KvGrowState kvg;
    struct KvgCtx {
        core_ExpertCache* xcache;
        int32_t** d_res;
        core_ExpertSource** srcp;
        const std::function<void()>* quiesce;
    };
    auto make_kvg_ops = [&](KvgCtx& kctx) -> kvb::KvGrowOps {
        kvb::KvGrowOps ops;
        ops.ctx = &kctx;
        ops.kv_elastic_enabled = [](void*) { return Ops::core_qsa_kv_elastic(); };
        ops.has_vmm_range = [](void* c) { return static_cast<KvgCtx*>(c)->xcache->vmm_range() != nullptr; };
        ops.kv_elastic_cells = [](void*) { return Ops::core_qsa_kv_elastic_cells(); };
        ops.kv_elastic_mapped_bytes = [](void*) { return Ops::core_qsa_kv_elastic_mapped_bytes(); };
        ops.kv_elastic_full_bytes = [](void*) { return Ops::core_qsa_kv_elastic_full_bytes(); };
        ops.kv_elastic_need = [](int64_t target, void*) { return Ops::core_qsa_kv_elastic_need(target); };
        ops.kv_elastic_grow = [](int64_t target, uint64_t (*next_chunk)(void*), void* chunk_ctx, void*) -> bool {
            return Ops::core_qsa_kv_elastic_grow(target, [&]() -> core_VmmChunk {
                return static_cast<core_VmmChunk>(next_chunk(chunk_ctx));
            });
        };
        ops.kv_elastic_shrink = [](int64_t target, void (*give_chunk)(uint64_t, void*), void* chunk_ctx, void*) {
            Ops::core_qsa_kv_elastic_shrink(target, [&](core_VmmChunk h) {
                give_chunk(static_cast<uint64_t>(h), chunk_ctx);
            });
        };
        ops.quiesce = [](void* c) {
            auto* q = static_cast<KvgCtx*>(c)->quiesce;
            if (q != nullptr && *q) (*q)();
        };
        ops.vmm_granularity = [](void*) { return Ops::core_vmm_granularity(); };
        ops.slot_offset = [](int64_t s, void* c) { return static_cast<KvgCtx*>(c)->xcache->slot_offset(s); };
        ops.vmm_mapped = [](int64_t ch, void* c) { return static_cast<KvgCtx*>(c)->xcache->vmm_range()->mapped(ch); };
        ops.vmm_unmap = [](int64_t ch, void* c) -> uint64_t {
            return static_cast<uint64_t>(static_cast<KvgCtx*>(c)->xcache->vmm_range()->unmap(ch));
        };
        ops.vmm_map_range = [](int64_t c0, int64_t cend, uint64_t (*next_chunk)(void*), void* chunk_ctx, void* c) -> bool {
            return static_cast<KvgCtx*>(c)->xcache->vmm_range()->map_range(c0, cend, [&]() -> core_VmmChunk {
                return static_cast<core_VmmChunk>(next_chunk(chunk_ctx));
            });
        };
        ops.blob_bytes = [](int64_t l, void*) -> uint64_t {
            return static_cast<uint64_t>(Ops::kernels_cpu_expert_layout().blob_bytes(l));
        };
        ops.copy_slot = [](int32_t dst_slot, int32_t src_slot, size_t bytes, void* c) -> bool {
            auto* x = static_cast<KvgCtx*>(c);
            return Ops::gpu_copy(x->xcache->device_slot(dst_slot), x->xcache->device_slot(src_slot), bytes);
        };
        ops.refill_slot = [](int32_t slot, int64_t l, int64_t e, void* c) -> bool {
            auto* x = static_cast<KvgCtx*>(c);
            const uint8_t* b = (*x->srcp)->blob(l, e);
            if (b == nullptr) return false;
            const size_t bytes = static_cast<size_t>(Ops::kernels_cpu_expert_layout().blob_bytes(l));
            return Ops::gpu_copy_async(x->xcache->device_slot(slot), b, bytes, nullptr);
        };
        ops.device_sync = [](void*) { return Ops::gpu_device_sync(); };
        ops.upload_res = [](const int32_t* h, size_t n, void* c) {
            return Ops::gpu_copy(*static_cast<KvgCtx*>(c)->d_res, h, n * sizeof(int32_t));
        };
        ops.last_error = [](void*) { return Ops::gpu_last_error(); };
        return ops;
    };
    auto kvg_start = [&](int64_t top) {
        KvgCtx kctx{&xcache, &d_res, &srcp, nullptr};
        kvb::start(kvg, top, o.max_context, xcache.slots(), d_res != nullptr, !host_res.empty(), srcp != nullptr,
                   make_kvg_ops(kctx));
    };
    auto kvg_ensure = [&](int64_t cells, const std::function<void()>& quiesce) -> bool {
        if (!kvg.on || cells <= kvg.cells) return true;
        std::vector<kvb::KvGrowProfileEntry> prof_e;
        prof_e.reserve(profile.size());
        for (const auto& pr : profile) prof_e.push_back({pr.first, pr.second});
        KvgCtx kctx{&xcache, &d_res, &srcp, &quiesce};
        return kvb::ensure_cells(kvg, cells, o.max_context, xcache.slots(), g.n_expert, host_res, drive.d.usage,
                                 prof_e.data(), prof_e.size(), make_kvg_ops(kctx), Ops::core_kNotResident);
    };
    auto kvg_trim = [&](int64_t cells, int64_t hold) -> bool {
        if (!kvg.on) return true;
        std::vector<kvb::KvGrowProfileEntry> prof_e;
        prof_e.reserve(profile.size());
        for (const auto& pr : profile) prof_e.push_back({pr.first, pr.second});
        KvgCtx kctx{&xcache, &d_res, &srcp, nullptr};
        const bool ok = kvb::trim_to_cells(kvg, cells, hold, xcache.slots(), g.n_expert, host_res,
                                           prof_e.data(), prof_e.size(), make_kvg_ops(kctx));
        for (uint64_t h : kvg.spare) Ops::core_vmm_chunk_free(static_cast<core_VmmChunk>(h));
        kvg.spare.clear();
        return ok;
    };
    core_TokenHits thits;
    const bool graph_hits = hit_fn != nullptr && !profile.empty() && !o.no_pool;
    if (graph_hits && !o.no_capture && !o.no_token_graph && layer_dump == nullptr && half_dump == nullptr) {
        host_res.assign((size_t) (g.n_layers * g.n_expert), Ops::core_kNotResident);
        int64_t resident = 0;
        for (int64_t l = 0; l < g.n_layers; ++l)
            for (int64_t e = 0; e < g.n_expert; ++e) {
                const int st = multi_gpu ? stage_of(l) : 0;
                const int32_t slot = st > 0 ? stages[(size_t) st - 1]->cache.slot_of(l, e) : xcache.slot_of(l, e);
                host_res[(size_t) (l * g.n_expert + e)] = slot;
                if (slot != Ops::core_kNotResident) ++resident;
            }
        if (!Ops::gpu_alloc_device((void**) &d_res, host_res.size() * sizeof(int32_t)) ||
            !Ops::gpu_alloc_device((void**) &d_hit_count, sizeof(int32_t)) ||
            !Ops::gpu_copy(d_res, host_res.data(), host_res.size() * sizeof(int32_t))) {
            std::fprintf(stderr, "architec generate: the device residency table could not be staged\n");
            return 1;
        }
        thits.d_res = d_res;
        thits.n_expert = g.n_expert;
        // a file-backed arena (ARCHI_ARENA_MMAP): the experts a GPU holds are handed back first
        // (ARCHI_ARENA_RELEASE=0 keeps them): the fill read the whole arena, and left mapped and referenced it crowds
        // every other allocation into swap.  The ones no GPU holds are those the CPU pool and the prompt path will
        // read: start reading them now instead of faulting them in 4 KB at a time mid-request
        {
            static const bool keep = archi::env::get("ARCHI_ARENA_RELEASE") && archi::env::get("ARCHI_ARENA_RELEASE")[0] == '0';
            uint64_t released = 0;
            if (!keep)
                for (size_t i = 0; i < host_res.size(); ++i)
                    if (host_res[i] != Ops::core_kNotResident)
                        released += srcp->release((int64_t) i / g.n_expert, (int64_t) i % g.n_expert);
            if (released > 0)
                std::fprintf(stderr, "architec generate: expert arena: %.2f GiB of VRAM-held experts handed back to the OS\n",
                             (double) released / (1024.0 * 1024.0 * 1024.0));
            if (!arena_src.is_own_pager())
                for (size_t i = 0; i < host_res.size(); ++i)
                    if (host_res[i] == Ops::core_kNotResident)
                        srcp->prefetch((int64_t) i / g.n_expert, (int64_t) i % g.n_expert);
        }
        // M3-1: the own pager locks the hottest experts no GPU holds (the profile's order), after the prefill's copies
        if (arena_src.is_own_pager() && srcp == &arena_src) {
            std::vector<std::pair<int32_t, int32_t>> ranked_non_vram;
            std::vector<uint8_t> seen(host_res.size(), 0);
            auto take = [&](int64_t l, int64_t e) {
                const size_t i = (size_t) (l * g.n_expert + e);
                if (i >= host_res.size() || seen[i] || host_res[i] != Ops::core_kNotResident) return;
                seen[i] = 1;
                ranked_non_vram.emplace_back((int32_t) l, (int32_t) e);
            };
            for (const auto& pr : profile)
                if (pr.first >= 0 && pr.first < g.n_layers && pr.second >= 0 && pr.second < g.n_expert) take(pr.first, pr.second);
            for (int64_t l = 0; l < g.n_layers; ++l)   // a partial profile: the rest, in layer order
                for (int64_t e = 0; e < g.n_expert; ++e) take(l, e);
            const char* pg = archi::env::get("ARCHI_ARENA_PIN_BUDGET_GIB");
            const char* hg = archi::env::get("ARCHI_ARENA_OS_HEADROOM_GIB");
            // Phase 31b: low-RAM (<= 40 GiB) auto profile; the standard profile keeps 12/12 exactly (AD-456)
            const archi_own::LowRamProfile mem_prof = archi_own::announce_low_ram_profile();
            const bool uma_tail = archi_own::q4_uma::uma_active(Ops::core_device_info(0).integrated);
            const bool uma_zc = archi_own::q4_uma::uma_zerocopy_slab_enabled(Ops::core_device_info(0).integrated);
            // Wave 6 Stage S1-2: on UMA zero-copy host-USM slab, do NOT call SetProcessWorkingSetSizeEx(-1, -1)
            // because it evicts the host-USM expert slab into Standby (inflating avail_phys falsely and causing
            // soft page faults during inference). Keep trim_ws only when UMA zero-copy slab is disabled.
            archi_own::host_arena_trim_mode().store(uma_zc ? false : (uma_tail ? true : mem_prof.trim_mode),
                                                    std::memory_order_relaxed);
            (void) pg; (void) hg;
            // Wave 6 Stage S1 (UMA): never pin non-VRAM experts into host RAM (would duplicate physical memory with iGPU)
            // unless explicitly requested via ARCHI_ARENA_PIN_BUDGET_GIB.
            const double budget_gib = (uma_tail && (pg == nullptr || pg[0] == '\0')) ? 0.0 : mem_prof.pin_budget_gib;
            const double headroom_gib = mem_prof.os_headroom_gib;
            uint64_t locked = 0;
            std::string summary;
            // M7-4 (A4): in --serve the pin runs on a background thread (paused while a request runs, see the busy hooks);
            // ARCHI_OWN_HOST_PIN_ASYNC=0 pins synchronously as before.  A single-shot run always pins synchronously.
            const bool async_pin = o.serve && [] { const char* v = archi::env::get("ARCHI_OWN_HOST_PIN_ASYNC"); return !(v != nullptr && v[0] == '0'); }();
            arena_src.apply_host_pin_budget(ranked_non_vram, (uint64_t) (std::max(0.0, budget_gib) * 1073741824.0),
                                            (uint64_t) (std::max(0.0, headroom_gib) * 1073741824.0), locked, summary, async_pin);
            std::fprintf(stderr, "architec generate: own host pin (post-prefill, %s): %s\n", async_pin ? "async" : "sync", summary.c_str());
            startup_chrono.mark("host_pin");
        }
        for (auto& st : stages) {   // layer split across GPUs: the same table on every device
            const core_OnDevice on(st->dev);
            if (!Ops::gpu_alloc_device((void**) &st->d_res, host_res.size() * sizeof(int32_t)) ||
                !Ops::gpu_copy(st->d_res, host_res.data(), host_res.size() * sizeof(int32_t))) {
                std::fprintf(stderr, "architec generate: layer split: CUDA%d residency table failed\n", st->dev);
                return 1;
            }
        }
        thits.cache_base = drive.d.cache_base;
        thits.blob = drive.d.cache_blob;
        thits.d_slot = drive.d.d_slot;
        thits.d_dst = drive.d.d_dst;
        thits.d_count = d_hit_count;
        thits.x_q8 = drive.d.x_q8_0_hit;
        thits.x_scale = drive.d.x_q8_0_hit_scale;
        thits.scratch = drive.d.hit_scratch;
        thits.hit_out = drive.d.hit_out;
        drive.d.host_res = host_res.data();
        std::fprintf(stderr, "architec generate: token graph hit path: %lld resident experts, decided on the device\n",
                     (long long) resident);
    }
    if (!o.no_capture && !o.no_token_graph && layer_dump == nullptr && half_dump == nullptr &&
        (hit_fn == nullptr || thits.on()) && !native_pack) {
        if (!Ops::core_session_capture_token(wt, g, ss, d_parts, loop_scratch.y_miss, loop_scratch.parts_bytes,
                                                 tgraph, err, thits.on() ? &thits : nullptr)) {
            std::fprintf(stderr, "architec generate: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "architec generate: token graph captured (40 layers, one launch per token)\n");
    }

    // ================================ WHERE THE HOST TERM GOES, PER TOKEN ================================
    //
    // **`--gpu-only-full` MEASURES THE 48 LAYER GRAPHS AND THE LM HEAD AND NOTHING ELSE.**  It never enters
    // this loop, so it does not run `ple_stage_token`, `embed_row`, the whole-vocabulary logits readback, the
    // NaN scan or the sampler - and `--no-pool --stats` against that floor was being read as "the per-layer
    // round trip costs 12.4 ms" when an unknown part of it is per TOKEN, not per layer.  That is the same error
    // the review catalogued as A4/A5, one level down: a difference between two measurements attributed to a
    // mechanism that neither of them isolates.
    //
    // Six accumulators, because the six have different fixes.  Reported in `--stats` as ms/token.  **The
    // boundary after the layer loop is the one that matters**: without it the head's interval swallows all 48
    // layers and the report reads as "head = 50 ms", which is not a thing that can happen to 1.4 ms of GPU
    // work.  That is not hypothetical - it is what the first version of this printed.
    double ms_ple = 0, ms_embed = 0, ms_layers = 0, ms_head = 0, ms_readback = 0, ms_sample = 0;
    int64_t phase_tokens = 0;

    // ================================ plan v0.3 P8: THE PERSISTENT ENGINE (--serve) ================================
    //
    // The weights, the expert arena and the VRAM tier load once; then requests arrive on stdin, one per line,
    //
    //     GEN <max_new> <id,id,...>
    //
    // and each generated token is written to stdout as `T <id>` as soon as its verify window is done, followed by
    //
    //     DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <stop|length|cancel|nonfinite> <drafts accepted>
    //          <drafts offered> <prompt tokens reused> ... <prompt tokens read>   (see the DONE line below; #471)
    //
    // `nonfinite` (#879, upstream f332a855): a window's head logits held a NaN or an infinity
    // (Verifier::nonfinite_row).  None of that window's tokens was written; every state that may carry the poison (the
    // live session, the checkpoints, the parked conversations, the idle batch slots) is dropped at the next request's
    // start, which reads its prompt from token 0.  A batch slot ends the same way: `BDONE <slot> <n> nonfinite`.
    //
    // Before that, `RESUME <n>` (n prompt tokens are not read again), `PP <position> <prompt_tokens> <ms> <tok/s>`
    // after every prompt chunk, and `REUSED <n>` once the prompt is read.  (`ERR <message>` instead when a request
    // cannot run; `STOP` ends the running request at its next step; `QUIT` ends the process.)  A request continues
    // from the live session or the longest conversation checkpoint its prompt starts with (see ConvCheckpoint),
    // otherwise from an empty sequence (`session_zero`); the rest of the prompt goes through the batched prompt path
    // and its last token through the first verify window - the path all three model files share.  Decoding is greedy.
    // The expert-cache slots (from the end of the cache) that hold the prompt path's buffers for a chunk, and the
    // bytes from the first of them to the end.
    Ops::prefill_Prefill_set_expert_group(o.prefill_experts);
    // the share of expert bytes the arena could pin (sizes the prompt path's streamed ring and its lend cap)
    if (srcp != nullptr && o.prefill_chunk > 0) {
        uint64_t pinned = 0, total = 0;
        const auto& lay = Ops::kernels_cpu_expert_layout();
        for (int64_t l = 0; l < g.n_layers; ++l)
            for (int64_t e = 0; e < g.n_expert; ++e) {
                const uint64_t b = lay.blob_bytes(l);
                total += b;
                if (srcp->pinned(l, e)) pinned += b;
            }
        Ops::prefill_Prefill_set_pinned_share(total ? (double) pinned / (double) total : 1.0);
    }
    // (of a cache and its session on device `dev`: CUDA0's, or a layer split stage's - each stage's prompt path
    // borrows from its own GPU's cache, with the chunk every stage shares; -1: the current device)
    auto lend_slots_of = [&](const core_ExpertCache& c, const core_SessionState& s, int dev,
                             int64_t chunk) -> int64_t {
        const core_OnDevice on(dev);   // the streamed ring is sized from that GPU's memory
        const uint64_t need = Ops::prefill_Prefill_bytes_needed(g, s, chunk);
        const int64_t blob = (int64_t) Ops::kernels_cpu_expert_layout().max_blob;
        // Wave 6 Stage S1-2: multi-piece UMA slab stores relative virtual address deltas in slot_offsets(), so
        // prefill borrowing must stay strictly inside the contiguous last piece [last_piece_first(), slots()).
        if (c.last_piece_first() > 0) {
            const int64_t lp = c.last_piece_first();
            const int64_t ns = c.slots();
            const int64_t tot = c.bytes();
            if (tot - c.bytes_of(lp) < (int64_t) need) return ns + 1;   // does not fit in the last contiguous piece
            int64_t first = ns;
            while (first > lp && (uint64_t) (tot - c.bytes_of(first)) < need) --first;
            return ns - first;
        }
        // (sized slots: take slots from the end until they hold `need`: own/runtime/batch_scheduler_b70.hpp)
        return archi_own::batch_sched_b70::lend_slots_for(need, blob, c.slots(), c.bytes(), c.slot_offsets());
    };
    auto lend_bytes_of = [&](const core_ExpertCache& c, int32_t first) -> uint64_t {
        if (c.last_piece_first() > 0) {
            return first >= c.last_piece_first() && first <= c.slots() ? (uint64_t) (c.bytes() - c.bytes_of(first)) : 0ull;
        }
        return archi_own::batch_sched_b70::lend_bytes_for(first, (int64_t) Ops::kernels_cpu_expert_layout().max_blob,
                                                          c.slots(), c.bytes(), c.slot_offsets());
    };
    auto lend_slots = [&](int64_t c) -> int64_t { return lend_slots_of(xcache, ss, -1, c); };
    auto lend_bytes = [&](int32_t first) -> uint64_t { return lend_bytes_of(xcache, first); };
    // every later stage's cache can lend a chunk of c tokens (`fits` its slot count); with lend_stages false, CUDA0's
    // alone decides (#448: what one GPU would read, for the warning where the chunk is chosen)
    bool lend_stages = true;
    // --prefill auto: the slots a chunk of c tokens borrows, 0 when it does not fit.  At 8192-token chunks nearly
    // every expert streams anyway, so a lent slot costs little: 90% when the copies are DMA from pinned RAM (Q2_0
    // 8192 + a 384-slot ring: 1283 tok/s), 85% when host copies are the limit (lending more only streams more
    // through them).  ARCHI_PREFILL_LEND_PCT overrides (tuning).  A chunk that does not fit with the streamed ring
    // of the pinned-share rule takes a 96-slot ring instead (upstream #583): fewer chunks stream far fewer experts,
    // and the bigger ring does not buy that back - on the B70 at ARCHI_VRAM_LIMIT_MIB=8192, IQ3_S, interleaved:
    // 8K prompt 6144/default ring 532-817 tok/s, 8192/96 717-1161 (6 pairs); 32K 4096/default 565-617, 8192/96
    // 1046-1293 (3 pairs); 4K 405-653, 283-712 (3 pairs).  ARCHI_PREFILL_RING still wins.
    auto lend_pct = [] {
        const char* v = archi::env::get("ARCHI_PREFILL_LEND_PCT");
        return v ? (int64_t) std::strtol(v, nullptr, 10)
                 : (int64_t) (Ops::prefill_Prefill_pinned_share() >= 0.9 ? 90 : 85);
    };
    // The prompt path's chunk and the slots it borrows for its buffers: the requested chunk halved until it fits, or with
    // --prefill auto the largest of the auto chunks (32768 ... 256) whose buffers take at most the loan percentage of the
    // slots (own/runtime/batch_scheduler_b70.hpp: auto_slots, plan_lend, plan_big_chunk; the rationale of each number is
    // there).  This lambda is the engine's side: the caches, the prompt path's global switches, the host's free RAM.
    // 0 = none fits.
    // #2090 (upstream 1a55fc37, 987548ce): a chunk above 8192 lends the prompt path about twice the slots of 8192, each
    // read from the RAM side during the read; with the experts read from the files the auto chunk stays at 8192 when
    // the RAM available does not cover the extra loan.  ARCHI_BIG_CHUNK=1 takes the bigger chunks anyway.
    auto big_chunk_fits = [&](int64_t c) {
        static const bool force = [] { const char* v = archi::env::get("ARCHI_BIG_CHUNK"); return v && v[0] == '1'; }();
        if (force || srcp != &src) return true;
        core_detail_HostMemory hm;
        if (!Ops::core_detail_host_available_memory(hm) || hm.available == 0) return true;
        const auto& lay = Ops::kernels_cpu_expert_layout();
        archi_own::batch_sched_b70::BigChunkInput in;
        in.have_memory = true;
        in.available = hm.available;
        in.lend_c = lend_slots(c);
        in.lend_8192 = lend_slots(8192);
        in.max_blob = lay.max_blob;
        in.total = lay.total;
        in.cached = (uint64_t) std::max<int64_t>(0, (int64_t) xcache.bytes());
        in.resident_mode = o.resident_cpu_experts || o.resident_gib != 0;
        in.complement_ready = in.resident_mode && src.complement_ready();
        in.resident_bytes = in.complement_ready ? src.resident_bytes() : 0;
        const archi_own::batch_sched_b70::BigChunkResult r = archi_own::batch_sched_b70::plan_big_chunk(in);
        if (r.fits) return true;
        std::fprintf(stderr, "architec generate: prompt chunks of %lld tokens not taken: they would hold %llu MiB more "
                             "in RAM during a prompt, and %llu MiB is available for %llu MiB of resident experts plus "
                             "that (#2090; ARCHI_BIG_CHUNK=1 takes them anyway)\n", (long long) c,
                     (unsigned long long) (r.extra >> 20), (unsigned long long) (hm.available >> 20),
                     (unsigned long long) (r.pin >> 20));
        return false;
    };
    using bt_lend_slots_fn = decltype(lend_slots);
    using bt_lend_slots_of_fn = decltype(lend_slots_of);
    using bt_stages = decltype(stages);
    using bt_big_chunk_fits_fn = decltype(big_chunk_fits);
    struct LendCtx {
        bt_lend_slots_fn& lend_slots_fn;
        bt_lend_slots_of_fn& lend_slots_of_fn;
        core_ExpertCache& xcache;
        bool& lend_stages;
        bt_stages& stages;
        bt_big_chunk_fits_fn& big_chunk_fits_fn;
    } lend_ctx{lend_slots, lend_slots_of, xcache, lend_stages, stages, big_chunk_fits};
    archi_own::batch_sched_b70::LendOps lend_ops;
    lend_ops.ctx = &lend_ctx;
    lend_ops.lend_slots = [](void* c, int64_t k) -> int64_t { return static_cast<LendCtx*>(c)->lend_slots_fn(k); };
    lend_ops.main_slots = [](void* c) -> int64_t { return static_cast<LendCtx*>(c)->xcache.slots(); };
    lend_ops.stages_fit = [](void* c, int64_t chunk_c, int64_t pct) -> bool {   // every later stage's cache can lend the chunk
        auto& x = *static_cast<LendCtx*>(c);
        if (!x.lend_stages) return true;   // (#448: CUDA0's alone decides)
        for (const auto& st : x.stages)
            if (!archi_own::batch_sched_b70::lend_fits(x.lend_slots_of_fn(st->cache, st->ss, st->dev, chunk_c),
                                                       st->cache.slots(), pct))
                return false;
        return true;
    };
    lend_ops.set_group_cap = [](void*, bool cap) { Ops::prefill_Prefill_set_group_cap(cap); };
    lend_ops.set_ring_override = [](void*, int ring) { Ops::prefill_Prefill_set_ring_override(ring); };
    lend_ops.big_chunk_fits = [](void* c, int64_t chunk_c) -> bool { return static_cast<LendCtx*>(c)->big_chunk_fits_fn(chunk_c); };
    auto auto_slots = [&](int64_t c) -> int64_t { return archi_own::batch_sched_b70::auto_slots(lend_ops, lend_pct(), c); };
    auto plan_lend = [&](int64_t& chunk) -> int64_t {
        static const int64_t auto_max = [] {
            const char* v = archi::env::get("ARCHI_PREFILL_AUTO_MAX");
            return v ? (int64_t) std::strtoll(v, nullptr, 10) : (int64_t) 32768;
        }();
        archi_own::batch_sched_b70::PlanLendConfig lend_cfg;
        lend_cfg.prefill_auto = o.prefill_auto;
        lend_cfg.max_context = o.max_context;
        lend_cfg.auto_max = auto_max;
        lend_cfg.pct = lend_pct();
        return archi_own::batch_sched_b70::plan_lend(lend_ops, lend_cfg, chunk);
    };
    // --adapt-async (upstream b437b8ea, opt-in there; on by default here: with the resident RAM mode the RTX 4070 decoded
    // 14-15% faster - its small cache swaps ~95 experts a round - and the B70 within the run-to-run spread): where the
    // asynchronous adaptive tier does not apply, the blocking tier runs, said once when it was asked for.  It exchanges
    // experts between the GPU cache and the resident RAM copy only.  Beside the --batch slots it advances between
    // their windows, never between a prompt's chunks; not with --batch-groups (the pipelined slot groups; upstream
    // 495dc436).  The pipelined decode loop (--pipeline-windows 2) has windows in flight at
    // every tick: there the steps that overwrite something a window may still read wait for those windows (see
    // adapt_tick); ARCHI_PIPELINE_ADAPT_ASYNC=0 keeps the blocking tier beside it instead (upstream 13eee452).
    auto adapt_async_off = [&](const char* why) {
        if (o.adapt_async > 0)
            std::fprintf(stderr, "architec generate: --adapt-async 1 is off (%s): the blocking adaptive tier\n", why);
        o.adapt_async = 0;
    };
    if (o.ephemeral || archi_own::q4_ephemeral::parse_ephemeral_env()) {
        archi_own::q4_ephemeral::apply_ephemeral_lockdown(o);
        std::fprintf(stderr, "architec: ephemeral confidential mode active (--ephemeral): disk persistence disabled (0 B), "
                             "volatile session buffers zero-cleared on exit\n");
    }
    // Auto-enable non-blocking UMA direct L1 `usm_host` hot-swap in speculative serving (`--mtp` ON)
    // when `--adapt-async` was not forced off; MTP-OFF reference mode keeps position-indexed `adapt_period` unless `--adapt-async 1` is explicit.
    // Phase Q-UMA1: when every expert is already resident in L1 (`uma_all_res`), skip hot-swap automatically unless explicitly forced.
    const bool uma_all_res = (g.n_layers > 0 && g.n_expert > 0 && xcache.slots() >= g.n_layers * g.n_expert);
    if (o.adapt_async < 0 && o.serve && !o.mtp.empty() && o.adapt_every > 0 && o.adapt_swaps > 0 && !multi_gpu &&
        srcp == &arena_src && !arena_src.arena_file_path().empty() && o.pipeline_windows < 2 &&
        !(o.batch > 0 && o.batch_groups > 1) &&
        archi_own::q4_uma::uma_l1_hotswap_enabled_for_residency(Ops::core_device_info(0).integrated, uma_all_res)) {
        o.adapt_async = 1;
    }
    if (o.adapt_async) {
        static const bool pl_async = [] {
            const char* v = archi::env::get("ARCHI_PIPELINE_ADAPT_ASYNC");
            return v == nullptr || (int) std::strtol(v, nullptr, 10) != 0;
        }();
        const char* why = !o.serve ? "it needs --serve"
                        : o.adapt_every <= 0 || o.adapt_swaps <= 0 ? "the adaptive tier is off"
                        : !(o.resident_cpu_experts || o.resident_gib != 0) && !(srcp == &arena_src && o.adapt_async == 1)
                            ? "it needs the resident RAM mode (--resident-experts), or the expert arena and --adapt-async 1"
                        : multi_gpu && srcp == &arena_src ? "not with a layer split in the arena mode"
                        : o.pipeline_windows >= 2 && srcp == &arena_src ? "not with --pipeline-windows 2 in the arena mode"
                        : o.batch > 0 && o.batch_groups > 1 ? "not with --batch-groups (the pipelined slot groups)"
                        : o.pipeline_windows >= 2 && !pl_async ? "not with --pipeline-windows 2 (ARCHI_PIPELINE_ADAPT_ASYNC=0)"
                        : o.pipeline_windows >= 2 && split_devs.size() > 1
                            ? "not with --pipeline-windows 2 on three or more stages"
                        : nullptr;
        if (why != nullptr) adapt_async_off(why);
    }
    if ((o.resident_cpu_experts || o.resident_gib != 0) && srcp == &src) {
        const uint64_t budget = o.resident_gib < 0 ? Ops::core_FileExpertSource_kResidentWhatFits
                                : (uint64_t) (o.resident_gib * 1073741824.0);
        int64_t lend_from = -1;
        int64_t lend_chunk = 0;
        if (o.prefill_chunk > 0 && !o.no_prefill_borrow && d_res && xcache.slots() > 0) {
            int64_t chunk = o.prefill_chunk;
            const int64_t slots = plan_lend(chunk);
            if (slots > 0) { lend_from = xcache.slots() - slots; lend_chunk = chunk; }
        }
        // a layer split: the prompt path borrows the tail slots of every part's cache, CUDA0's and each stage's, at
        // the chunk plan_lend chose (each stage as below at its prompt path's start), and the RAM copy turns its
        // single lend region off once the stages' experts are left out of it: each part's region is handed to it,
        // the highest slot first, as the borrowing takes them (upstream 51d55a9a, aea9dc3e)
        if (lend_from >= 0 && !stages.empty()) {
            auto tail = [&](const core_ExpertCache& c, int64_t lb, int64_t le, int64_t k) {
                std::vector<std::pair<int32_t, int32_t>> region;
                for (int64_t l = lb; l < le; ++l)
                    for (int64_t e = 0; e < g.n_expert; ++e)
                        if (c.slot_of(l, e) >= c.slots() - k) region.emplace_back((int32_t) l, (int32_t) e);
                std::sort(region.begin(), region.end(),
                          [&](const std::pair<int32_t, int32_t>& x, const std::pair<int32_t, int32_t>& y) {
                              return c.slot_of(x.first, x.second) > c.slot_of(y.first, y.second);
                          });
                return region;
            };
            std::vector<std::vector<std::pair<int32_t, int32_t>>> regions;
            regions.push_back(tail(xcache, 0, split_at[0], xcache.slots() - lend_from));
            for (const auto& st : stages)
                regions.push_back(
                    tail(st->cache, st->lb, st->le, lend_slots_of(st->cache, st->ss, st->dev, lend_chunk)));
            src.stage_lend_regions(std::move(regions));
        }
        // with a layer split the RAM tier serves every stage's layers: ranked by the whole profile, without the experts
        // the later stages' caches hold (CUDA0's `profile` is its own layers' only; B70 + 4070, UD-Q4_K_XL: 26 GiB
        // of the 66 GiB budget were filled, and the later stage's misses were read from the SSD)
        std::vector<std::pair<int32_t, int32_t>> other_gpus;
        for (const auto& st : stages)
            other_gpus.insert(other_gpus.end(), st->profile.begin(), st->profile.begin() + st->held);
        // ARCHI_RESIDENT_PIN=0: never page-locked, 1: always; else as the RAM allows (#11)
        using Pin = core_FileExpertSource_Pin;
        const char* pin_env = archi::env::get("ARCHI_RESIDENT_PIN");
        const Pin pin = !o.resident_pin || (pin_env != nullptr && std::strcmp(pin_env, "0") == 0) ? Pin::off
                        : pin_env != nullptr && std::strcmp(pin_env, "1") == 0 ? Pin::on
                                                                               : Pin::automatic;
        if (!src.pin_cache_complement(xcache, err, pin, other_gpus, lend_from, 8ull << 30, budget,
                                      stages.empty() ? &profile : &profile_all)) {
            // upstream #403 / #467: a RAM copy that cannot be made is not a reason to stop - the experts it would have
            // held are read from the files like the ones outside it (pin_cache_complement leaves nothing half-built)
            std::fprintf(stderr, "architec generate: WARNING: the resident RAM mode does not fit (%s); the experts the "
                                 "GPU does not hold are read from the model files through the OS file cache "
                                 "(--mmap-experts), which is slower when the RAM cannot keep them\n", err.c_str());
        } else {
            if (o.adapt_every > 0 && o.adapt_swaps > 0 && !src.reserve_exchanges(o.adapt_swaps, err)) {
                std::fprintf(stderr, "architec generate: CPU expert residency: %s\n", err.c_str()); return 1;
            }
            // --adapt-async: twice the exchange buffers of a round (a_cap below) - the second half bounces the copies in
            // whose source is not page-locked (an asynchronous copy instead of the driver's staged, synchronous one);
            // ARCHI_EXCHANGE_ROTATE keeps that half apart, in the largest block size (upstream fa1d1d1e)
            const int64_t a_round = std::min<int64_t>(o.adapt_swaps, 96);
            if (o.adapt_async && !src.reserve_exchanges(2 * a_round, err, a_round)) adapt_async_off(err.c_str());
            // pageable buffers would make every copy of a round synchronous (the driver stages them): that is the blocking
            // tier's cost, so the asynchronous tier is not worth running - said, and the blocking tier stays (upstream 5288cd29)
            if (o.adapt_async && !src.exchange_pinned()) adapt_async_off("the exchange buffers could not be page-locked");
            // #669 / #765: a big chunk lends many cache slots to the prompt path, and each lent slot's expert is read back
            // from the SSD whenever the RAM could not keep its copy (31 GB: auto:32768 read prompts ~3x slower than auto).
            // Said, never capped: --prefill is the user's, and with the RAM for them it is the faster one (+21-35%).
            if (lend_from >= 0 && o.prefill_chunk > 8192 && xcache.slots() > lend_from &&
                src.resident_lent_slots() < xcache.slots() - lend_from)
                std::fprintf(stderr, "architec generate: WARNING: a prompt chunk of %lld tokens lends %lld cache slots to the "
                                     "prompt path, but only %lld of their experts fit in RAM: the others are read from the "
                                     "SSD on every chunk, and prompts can read ~3x slower than with --prefill auto (#669). "
                                     "A smaller --prefill, or auto, keeps them all in RAM\n",
                             (long long) o.prefill_chunk, (long long) (xcache.slots() - lend_from),
                             (long long) src.resident_lent_slots());
            std::fprintf(stderr, "architec generate: resident CPU experts: %.2f GiB, %lld experts\n",
                         (double) src.resident_bytes() / 1073741824.0, (long long) src.resident_count());
            Ops::mem_mark("the resident experts");
            startup_chrono.mark("resident");
        }
    }
    // The experts the GPU does not hold read from the model files (--mmap-experts, no RAM copy): the window rule is
    // min-p unless --spec-window was given.  A round's time there swings with how many of its experts the SSD reads,
    // and the auto rule's measured costs priced the wider windows out: on the RX 9060 XT in a 32 GiB cgroup (IQ3_XXS,
    // the page cache emptied before each run, 2026-10-24) auto took one-token windows in half the rounds at 32K and
    // decoded 16.1-16.2 tok/s, min-p 17.0; at 1K 26.0-26.3 against 26.1.
    if (!o.spec_window_given && o.spec_window == "auto" && srcp == &src && !src.complement_ready()) {
        o.spec_window = "min-p";
        std::fprintf(stderr, "architec generate: the verify window takes the min-p rule (the experts are read from the "
                             "files; --spec-window auto keeps the measured costs)\n");
    }
    // (the arena mode has no RAM copy to exchange with: its experts are always in RAM, the tier only copies them in)
    if (o.adapt_async && !src.complement_ready() && srcp != &arena_src)
        adapt_async_off("the resident RAM mode is not running");
    if (o.serve) {
        using bt_K = decltype(K);
        using bt_arena = decltype(arena);
        using bt_arena_src = decltype(arena_src);
        using bt_auto_cache = decltype(auto_cache);
        using bt_batch_mtp = decltype(batch_mtp);
        using bt_ckpt_staging = decltype(ckpt_staging);
        using bt_ckpt_stream = decltype(ckpt_stream);
        using bt_cvec_digest = decltype(cvec_digest);
        using bt_cvec_summary = decltype(cvec_summary);
        using bt_d_mrope = decltype(d_mrope);
        using bt_d_res = decltype(d_res);
        using bt_draft_geometry = decltype(draft_geometry);
        using bt_drive = decltype(drive);
        using bt_err = decltype(err);
        using bt_fill_tmp = decltype(fill_tmp);
        using bt_g = decltype(g);
        using bt_gdn_snapshot_bytes = decltype(gdn_snapshot_bytes);
        using bt_graph_hits = decltype(graph_hits);
        using bt_host_res = decltype(host_res);
        using bt_kv_rot = decltype(kv_rot);
        using bt_kvg = decltype(kvg);
        using bt_kvg_ensure = decltype(kvg_ensure);
        using bt_kvg_start = decltype(kvg_start);
        using bt_kvg_trim = decltype(kvg_trim);
        using bt_lend_bytes = decltype(lend_bytes);
        using bt_lend_bytes_of = decltype(lend_bytes_of);
        using bt_lend_pct = decltype(lend_pct);
        using bt_lend_slots = decltype(lend_slots);
        using bt_lend_slots_of = decltype(lend_slots_of);
        using bt_lend_stages = decltype(lend_stages);
        using bt_logits = decltype(logits);
        using bt_main_cs = decltype(main_cs);
        using bt_main_stream = decltype(main_stream);
        using bt_mrope_host = decltype(mrope_host);
        using bt_mtp = decltype(mtp);
        using bt_multi_gpu = decltype(multi_gpu);
        using bt_n_vocab = decltype(n_vocab);
        using bt_native_dense = decltype(native_dense);
        using bt_native_embed = decltype(native_embed);
        using bt_native_head = decltype(native_head);
        using bt_o = decltype(o);
        using bt_pcie_given = decltype(pcie_given);
        using bt_plan_lend = decltype(plan_lend);
        using bt_pool = decltype(pool);
        using bt_pool1 = decltype(pool1);
        using bt_pool_fn = decltype(pool_fn);
        using bt_produced = decltype(produced);
        using bt_profile = decltype(profile);
        using bt_remote_experts = decltype(remote_experts);
        using bt_reserve_adapted = decltype(reserve_adapted);
        using bt_rope_cfg = decltype(rope_cfg);
        using bt_routing = decltype(routing);
        using bt_skip = decltype(skip);
        using bt_split_at = decltype(split_at);
        using bt_split_devs = decltype(split_devs);
        using bt_split_same = decltype(split_same);
        using bt_src = decltype(src);
        using bt_srcp = decltype(srcp);
        using bt_ss = decltype(ss);
        using bt_stage_of = decltype(stage_of);
        using bt_stages = decltype(stages);
        using bt_startup_chrono = decltype(startup_chrono);
        using bt_startup_prefetcher = decltype(startup_prefetcher);
        using bt_thits = decltype(thits);
        using bt_tok = decltype(tok);
        using bt_wt = decltype(wt);
        using bt_xcache = decltype(xcache);
        using bt_last_st = decltype(last_st);
        using bt_slot_mtp = decltype(slot_mtp);
        using bt_bslot_ss = decltype(bslot_ss);
        using bt_profile_loaded = decltype(profile_loaded);
        struct ServeModeBind {
        bt_K& K;
        bt_arena& arena;
        bt_arena_src& arena_src;
        bt_auto_cache& auto_cache;
        bt_batch_mtp& batch_mtp;
        bt_ckpt_staging& ckpt_staging;
        bt_ckpt_stream& ckpt_stream;
        bt_cvec_digest& cvec_digest;
        bt_cvec_summary& cvec_summary;
        bt_d_mrope& d_mrope;
        bt_d_res& d_res;
        bt_draft_geometry& draft_geometry;
        bt_drive& drive;
        bt_err& err;
        bt_fill_tmp& fill_tmp;
        bt_g& g;
        bt_gdn_snapshot_bytes& gdn_snapshot_bytes;
        bt_graph_hits& graph_hits;
        bt_host_res& host_res;
        bt_kv_rot& kv_rot;
        bt_kvg& kvg;
        bt_kvg_ensure& kvg_ensure;
        bt_kvg_start& kvg_start;
        bt_kvg_trim& kvg_trim;
        bt_lend_bytes& lend_bytes;
        bt_lend_bytes_of& lend_bytes_of;
        bt_lend_pct& lend_pct;
        bt_lend_slots& lend_slots;
        bt_lend_slots_of& lend_slots_of;
        bt_lend_stages& lend_stages;
        bt_logits& logits;
        bt_main_cs& main_cs;
        bt_main_stream& main_stream;
        bt_mrope_host& mrope_host;
        bt_mtp& mtp;
        bt_multi_gpu& multi_gpu;
        bt_n_vocab& n_vocab;
        bt_native_dense& native_dense;
        bt_native_embed& native_embed;
        bt_native_head& native_head;
        bt_o& o;
        bt_pcie_given& pcie_given;
        bt_plan_lend& plan_lend;
        bt_pool& pool;
        bt_pool1& pool1;
        bt_pool_fn& pool_fn;
        bt_produced& produced;
        bt_profile& profile;
        bt_remote_experts& remote_experts;
        bt_reserve_adapted& reserve_adapted;
        bt_rope_cfg& rope_cfg;
        bt_routing& routing;
        bt_skip& skip;
        bt_split_at& split_at;
        bt_split_devs& split_devs;
        bt_split_same& split_same;
        bt_src& src;
        bt_srcp& srcp;
        bt_ss& ss;
        bt_stage_of& stage_of;
        bt_stages& stages;
        bt_startup_chrono& startup_chrono;
        bt_startup_prefetcher& startup_prefetcher;
        bt_thits& thits;
        bt_tok& tok;
        bt_wt& wt;
        bt_xcache& xcache;
        bt_last_st& last_st;
        bt_slot_mtp& slot_mtp;
        bt_bslot_ss& bslot_ss;
        bt_profile_loaded& profile_loaded;
        } bind_ServeModeBind{K, arena, arena_src, auto_cache, batch_mtp, ckpt_staging, ckpt_stream, cvec_digest, cvec_summary, d_mrope, d_res, draft_geometry, drive, err, fill_tmp, g, gdn_snapshot_bytes, graph_hits, host_res, kv_rot, kvg, kvg_ensure, kvg_start, kvg_trim, lend_bytes, lend_bytes_of, lend_pct, lend_slots, lend_slots_of, lend_stages, logits, main_cs, main_stream, mrope_host, mtp, multi_gpu, n_vocab, native_dense, native_embed, native_head, o, pcie_given, plan_lend, pool, pool1, pool_fn, produced, profile, remote_experts, reserve_adapted, rope_cfg, routing, skip, split_at, split_devs, split_same, src, srcp, ss, stage_of, stages, startup_chrono, startup_prefetcher, thits, tok, wt, xcache, last_st, slot_mtp, bslot_ss, profile_loaded};
        return archi_own::serve_subsystem_driver_b70::run_serve_mode<DOps>(bind_ServeModeBind);
    }

    using bt_o = decltype(o);
    using bt_g = decltype(g);
    using bt_K = decltype(K);
    using bt_n_prompt = decltype(n_prompt);
    using bt_n_vocab = decltype(n_vocab);
    using bt_wt = decltype(wt);
    using bt_ss = decltype(ss);
    using bt_db = decltype(db);
    using bt_main_cs = decltype(main_cs);
    using bt_sbuf = decltype(sbuf);
    using bt_arena = decltype(arena);
    using bt_d_parts = decltype(d_parts);
    using bt_d_logits = decltype(d_logits);
    using bt_d_emb = decltype(d_emb);
    using bt_d_next = decltype(d_next);
    using bt_d_res = decltype(d_res);
    using bt_host_res = decltype(host_res);
    using bt_logits = decltype(logits);
    using bt_fill_tmp = decltype(fill_tmp);
    using bt_err = decltype(err);
    using bt_native_pack = decltype(native_pack);
    using bt_native_head = decltype(native_head);
    using bt_ple_table = decltype(ple_table);
    using bt_xcache = decltype(xcache);
    using bt_srcp = decltype(srcp);
    using bt_src = decltype(src);
    using bt_pool = decltype(pool);
    using bt_profile = decltype(profile);
    using bt_remote_experts = decltype(remote_experts);
    using bt_drive = decltype(drive);
    using bt_pool_user = decltype(pool_user);
    using bt_split_devs = decltype(split_devs);
    using bt_multi_gpu = decltype(multi_gpu);
    using bt_pcie_given = decltype(pcie_given);
    using bt_mtp = decltype(mtp);
    using bt_kvg = decltype(kvg);
    using bt_kvg_start = decltype(kvg_start);
    using bt_kvg_ensure = decltype(kvg_ensure);
    using bt_plan_lend = decltype(plan_lend);
    using bt_auto_slots = decltype(auto_slots);
    using bt_lend_slots = decltype(lend_slots);
    using bt_put_input = decltype(put_input);
    using bt_run_head = decltype(run_head);
    using bt_token_stream = decltype(token_stream);
    using bt_startup_chrono = decltype(startup_chrono);
    using bt_startup_prefetcher = decltype(startup_prefetcher);
    using bt_t_start = decltype(t_start);
    using bt_dump = decltype(dump);
    using bt_dump_first = decltype(dump_first);
    using bt_dump_positions = decltype(dump_positions);
    using bt_layer_dump = decltype(layer_dump);
    using bt_layer_dump_file = decltype(layer_dump_file);
    using bt_layer_stage = decltype(layer_stage);
    using bt_layer_floats = decltype(layer_floats);
    using bt_half_dump = decltype(half_dump);
    using bt_half_dump_file = decltype(half_dump_file);
    using bt_half_stage = decltype(half_stage);
    using bt_half_stride = decltype(half_stride);
    using bt_ms_ple = decltype(ms_ple);
    using bt_phase_tokens = decltype(phase_tokens);
    using bt_prefill_ms = decltype(prefill_ms);
    using bt_produced = decltype(produced);
    using bt_routing = decltype(routing);
    using bt_tok = decltype(tok);
    using bt_total_ms = decltype(total_ms);
    using bt_ttft_ms = decltype(ttft_ms);
    using bt_gr = decltype(gr);
    using bt_hit_fn = decltype(hit_fn);
    using bt_loop_scratch = decltype(loop_scratch);
    using bt_ms_embed = decltype(ms_embed);
    using bt_ms_head = decltype(ms_head);
    using bt_ms_layers = decltype(ms_layers);
    using bt_ms_readback = decltype(ms_readback);
    using bt_ms_sample = decltype(ms_sample);
    using bt_pool_fn = decltype(pool_fn);
    using bt_sp = decltype(sp);
    using bt_tgraph = decltype(tgraph);
    using bt_thits = decltype(thits);
    struct CliExecBind {
        bt_o& o;
        bt_g& g;
        bt_K& K;
        bt_n_prompt& n_prompt;
        bt_n_vocab& n_vocab;
        bt_wt& wt;
        bt_ss& ss;
        bt_db& db;
        bt_main_cs& main_cs;
        bt_sbuf& sbuf;
        bt_arena& arena;
        bt_d_parts& d_parts;
        bt_d_logits& d_logits;
        bt_d_emb& d_emb;
        bt_d_next& d_next;
        bt_d_res& d_res;
        bt_host_res& host_res;
        bt_logits& logits;
        bt_fill_tmp& fill_tmp;
        bt_err& err;
        bt_native_pack& native_pack;
        bt_native_head& native_head;
        bt_ple_table& ple_table;
        bt_xcache& xcache;
        bt_srcp& srcp;
        bt_src& src;
        bt_pool& pool;
        bt_profile& profile;
        bt_remote_experts& remote_experts;
        bt_drive& drive;
        bt_pool_user& pool_user;
        bt_split_devs& split_devs;
        bt_multi_gpu& multi_gpu;
        bt_pcie_given& pcie_given;
        bt_mtp& mtp;
        bt_kvg& kvg;
        bt_kvg_start& kvg_start;
        bt_kvg_ensure& kvg_ensure;
        bt_plan_lend& plan_lend;
        bt_auto_slots& auto_slots;
        bt_lend_slots& lend_slots;
        bt_put_input& put_input;
        bt_run_head& run_head;
        bt_token_stream& token_stream;
        bt_startup_chrono& startup_chrono;
        bt_startup_prefetcher& startup_prefetcher;
        bt_t_start& t_start;
        bt_dump& dump;
        bt_dump_first& dump_first;
        bt_dump_positions& dump_positions;
        bt_layer_dump& layer_dump;
        bt_layer_dump_file& layer_dump_file;
        bt_layer_stage& layer_stage;
        bt_layer_floats& layer_floats;
        bt_half_dump& half_dump;
        bt_half_dump_file& half_dump_file;
        bt_half_stage& half_stage;
        bt_half_stride& half_stride;
        bt_ms_ple& ms_ple;
        bt_phase_tokens& phase_tokens;
        bt_prefill_ms& prefill_ms;
        bt_produced& produced;
        bt_routing& routing;
        bt_tok& tok;
        bt_total_ms& total_ms;
        bt_ttft_ms& ttft_ms;
        bt_gr& gr;
        bt_hit_fn& hit_fn;
        bt_loop_scratch& loop_scratch;
        bt_ms_embed& ms_embed;
        bt_ms_head& ms_head;
        bt_ms_layers& ms_layers;
        bt_ms_readback& ms_readback;
        bt_ms_sample& ms_sample;
        bt_pool_fn& pool_fn;
        bt_sp& sp;
        bt_tgraph& tgraph;
        bt_thits& thits;
    } bind_CliExecBind{o, g, K, n_prompt, n_vocab, wt, ss, db, main_cs, sbuf, arena, d_parts, d_logits, d_emb, d_next, d_res, host_res, logits, fill_tmp, err, native_pack, native_head, ple_table, xcache, srcp, src, pool, profile, remote_experts, drive, pool_user, split_devs, multi_gpu, pcie_given, mtp, kvg, kvg_start, kvg_ensure, plan_lend, auto_slots, lend_slots, put_input, run_head, token_stream, startup_chrono, startup_prefetcher, t_start, dump, dump_first, dump_positions, layer_dump, layer_dump_file, layer_stage, layer_floats, half_dump, half_dump_file, half_stage, half_stride, ms_ple, phase_tokens, prefill_ms, produced, routing, tok, total_ms, ttft_ms, gr, hit_fn, loop_scratch, ms_embed, ms_head, ms_layers, ms_readback, ms_sample, pool_fn, sp, tgraph, thits};
    return archi_own::cli_exec_driver_b70::run_cli_exec<DOps>(bind_CliExecBind);
}

}  // namespace archi_own::generate_tail_driver_b70
