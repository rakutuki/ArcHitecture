// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/runtime/prefill_driver_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/prefill_driver_b70.hpp - ArcHitecture M7-7 (Wave 3, B4a) + M7-9 (B4b): the host orchestration of Prefill::run (the chunk loop,
// KVA / cross-chunk stream / PLE gather-land / layer walk / MoE host scheduling / timing and hashes), moved unchanged out of
// src/prefill/prefill.cpp.  Header only, C++20, no strata/ or sycl/ include: `Bind` carries the prefill's host fields and `O` the
// engine's types and calls (gpu / kernels / core / mmq, forwarded by name).  Zero overhead: one instantiation, every call inlined.
#pragma once

#include <algorithm>
#include "../../runtime/env_b70.hpp"
#include "q4_ephemeral_q4.hpp"
#include "cvec_tap_q4.hpp"
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>
#include "../../memory/prefill_stager_b70.hpp"
#include "b70_startup_policy.hpp"
#include "prefill_planner_b70.hpp"
#include "archi/kernels/loop_bridge_q4.hpp"   // Wave 5b Job B: Adaptive Looped bridge kernels + runtime registry (Q4 build only)

namespace archi_own::prefill_driver_b70 {
namespace psb = archi_own::prefill_stager_b70;
namespace ppl = archi_own::prefill_planner_b70;

// Stage 5B hotfix: unified Prefill ControlVector dispatch plan (Fix 1: Pass-2 steered tap,
// Fix 2: Rank>2 fallback from gr_write_cvec_norm_rs, Fix 3: apply_target==1 branch_writes).
struct PrefillCvecPlan {
    bool apply_branch = false;
    bool steered_block_end = false;
    bool fuse_next_norm = false;
};

inline PrefillCvecPlan plan_prefill_cvec(int half, int64_t nl, int64_t LE, bool ple_on,
                                         bool covers, int apply_target, int rank, bool cvec_fuse) {
    PrefillCvecPlan p;
    const bool is_bw = (apply_target == 1);
    p.apply_branch = covers && is_bw;
    p.steered_block_end = (half == 1) && covers && !is_bw;
    p.fuse_next_norm = nl < LE && !(half == 1 && nl == 1 && ple_on) &&
                       (!p.steered_block_end || (cvec_fuse && rank <= 2));
    return p;
}

template <class O, class HcwWriteFn>
inline void dispatch_prefill_hc_write_cvec(const PrefillCvecPlan& cp, int64_t l, int64_t T,
                                           bool hcw_own, float* R, float* bo, const float* inj,
                                           const float* wnn_data, float* xn, uint16_t* xn16, uint16_t* xn16_lo,
                                           typename O::gpu_Stream cs, bool& normed, HcwWriteFn&& hcw_fn) {
    if (cp.apply_branch) {
        O::k_cvec_apply_branch(bo, l, T, O::N, cs);
    }
    const bool steered = cp.steered_block_end;
    if (wnn_data && steered) {
        O::gr_write_cvec_norm_rs(R, bo, inj, O::HC, l, wnn_data, O::EPS, xn, xn16, T, cs, xn16_lo);
        normed = true;
    } else if (wnn_data) {
        if (hcw_own) {
            hcw_fn(true);
        } else {
            O::gr_write_norm_rs(R, bo, inj, O::HC, wnn_data, O::EPS, xn, xn16, T, cs, xn16_lo);
        }
        normed = true;
    } else if (hcw_own && !steered) {
        hcw_fn(false);
    } else {
        O::gr_write(R, bo, inj, O::HC, T, cs);
        if (steered)   // --control-vector-scaled
            O::k_cvec_apply(R, l, T, O::D, nullptr, 0, nullptr, 0, false, cs);
    }
}

// Origin: own (ArcHitecture) - M9-1: opt-in switches of this file (default off: unset, empty or "0" = off), each read once per process.
// With all of them unset the prompt path is the AD-431 (archi/m8-1) path, bit for bit.
// M9-2 P1: ARCHI_M9_SEL_BATCH (default 512; =256 restores AD-431).  Clamped by ppl::m9_clamp_sel_batch (+0 bytes of VRAM).
inline int64_t m9_sel_batch_request() {
    static const int64_t v = [] { const char* e = archi::env::get("ARCHI_M9_SEL_BATCH"); return (e && e[0] != '\0') ? (int64_t) std::strtoll(e, nullptr, 10) : (int64_t) 512; }();
    return v;
}

template <class O, class Bind>
inline bool run(Bind& b, const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    using Impl = std::remove_reference_t<decltype(b.impl)>;
    using HelperShare = typename Bind::HelperShare;
    using Clock = typename O::Clock;
    using Gemm = typename O::Gemm;
    using HcwScratch = typename O::HcwScratch;
    using KvaConfig = typename O::KvaConfig;
    using KvaEngine = typename O::KvaEngine;
    using PfTimer = typename O::PfTimer;
    using PrefillLink = typename O::PrefillLink;
    using SeqCtx = typename O::SeqCtx;
    using Stager = typename O::Stager;
    using core_LayerView = typename O::core_LayerView;
    using core_ModelGeometry = typename O::core_ModelGeometry;
    using core_NativeEmbed = typename O::core_NativeEmbed;
    using core_OnDevice = typename O::core_OnDevice;
    using core_QsaState = typename O::core_QsaState;
    using core_SessionState = typename O::core_SessionState;
    using core_WeightKind = typename O::core_WeightKind;
    using core_WeightRef = typename O::core_WeightRef;
    using gpu_Event = typename O::gpu_Event;
    using gpu_Stream = typename O::gpu_Stream;
    using k_KvHostPools = typename O::k_KvHostPools;
    using k_PleOut = typename O::k_PleOut;
    using k_PleWeights = typename O::k_PleWeights;
    using k_QsaAttnPools = typename O::k_QsaAttnPools;
    using k_QsaIndexerBuffers = typename O::k_QsaIndexerBuffers;
    using k_QsaShapes = typename O::k_QsaShapes;
    using k_XmxType = typename O::k_XmxType;
    using kcpu_ExpertJobMulti = typename O::kcpu_ExpertJobMulti;
    using kcpu_ExpertLayout = typename O::kcpu_ExpertLayout;
    using kcpu_NativeFmt = typename O::kcpu_NativeFmt;
    using mmq_GatherGroup = typename O::mmq_GatherGroup;
    using mmq_Product = typename O::mmq_Product;
    auto& stats_ = b.stats_;
    auto& helper_ = b.helper_;
    auto& embd_rows = b.embd_rows;
    auto& should_stop = b.should_stop;
    auto& on_chunk = b.on_chunk;
    auto& on_stage_chunk = b.on_stage_chunk;
    auto& stage_lb_ = b.stage_lb_;
    auto& stage_le_ = b.stage_le_;
    auto& next_ = b.next_;
    auto& hand_in_ = b.hand_in_;
    auto& hand_ev_ = b.hand_ev_;
    auto& hand_pieces_ = b.hand_pieces_;
    auto& cpu_pool_ = b.cpu_pool_;
    err.clear();
    Impl& m = b.impl;
    const core_OnDevice on_device(m.device);
    const core_ModelGeometry& g = *m.g;
    core_SessionState& ss = *m.ss;
    const auto t_start = Clock::now();
    const int64_t LB = stage_lb_, LE = stage_le_;
    // ARCHI_KVA: the approximate-prefix plan of this run, if it qualifies (a cold read of one long prompt, one
    // stage).  Positions [0, kva_frontier) are approximated in the layers at and after the split.  This fork's
    // SYCL kernel tree has no state-only GDN recurrence kernel (upstream's lives in kernels.cu), so a state-only
    // layer runs the full recurrence and skips only the out projection, the residual write and the MoE half
    // (upstream's ARCHI_KVA_GDN_NORM=1 form); the capture and oracle taps are not ported here.
    const KvaConfig& kva = O::kva_config();
    const KvaEngine& kva_eng = O::kva_engine();
    const int64_t kva_suffix = kva.effective_suffix();
    bool kva_routine = false;
    const char* kva_why_not = kva.decline(kva_eng, pos0, n, LB, LE < 0 ? -1 : LE, (int64_t) g.n_layers,
                                          embd_rows != nullptr, false, &kva_routine,
                                          g.n_layers != 40 || g.n_expert != 256);
    if (kva_why_not == nullptr && (g.n_layers != 40 || g.n_expert != 256)) {
        // ARCHI_KVA_ANY_MODEL=1 (research): allowed on a shape KVA was not measured on, with a warning once
        std::atomic<bool>& warned = O::once_flag(0);
        if (!warned.exchange(true))
            std::fprintf(stderr, "architec prefill: WARNING: ARCHI_KVA_ANY_MODEL=1: the KVA shape guard is the Q4 shape "
                                 "(40 layers, 256 experts); this model has %lld layers and %lld experts\n",
                         (long long) g.n_layers, (long long) g.n_expert);
    }
    const bool kva_run = kva_why_not == nullptr;
    // ---- Wave 5b Job B (Spec v2.1 4.2): Adaptive Looped Core during prefill (commit_p1).  Inactive (loop not configured,
    // --loop-prefill off, a layer split, KVA, other shapes) = the stock path below, 0 B of extra VRAM, no extra branch taken.
    const bool loop_prefill_active = [&] {
        if (!archi::kernels::loop_runtime_active()) return false;
        const auto& lc = archi::kernels::loop_runtime_config();
        return lc.prefill_mode == archi_own::q4_loop::LoopPrefillMode::Same && LB == 0 && LE == (int64_t) g.n_layers &&
               !kva_run && g.n_layers == 40 && archi::kernels::loop_runtime_weights().loaded();
    }();
    // a looped chunk is at most 512 rows so the fixed loop scratch stays bounded whatever the context length
    const int64_t chunk_step = loop_prefill_active ? std::min<int64_t>(m.T, 512) : m.T;
    const ppl::KvaPlan kvp = ppl::kva_plan_make(kva_run, kva.split, kva_suffix, (int) kva.only, (int64_t) g.n_layers, n);
    const int64_t kva_split = kvp.split;
    int64_t kva_positions = 0, kva_chunks = 0;   // what actually took the approximate path (diagnostics)
    // the next stage reads chunk c while this one reads chunk c + 1 (declared first: an early return waits for it
    // before anything it reads goes away)
    struct NextWait {
        PrefillLink* l;
        ~NextWait() {
            std::string e;
            if (l != nullptr) (void) l->wait(e);
        }
    } next_wait{next_};
    int hand_buf = 0;
    double host_sync_ms = 0, host_chunk_ms = 0, host_setup_ms = 0;   // ARCHI_PREFILL_TIMING: the host's share
    double host_route_ms = 0, host_fold_ms = 0, host_group_ms = 0;   // ...at each MoE layer: the routing's sync, the
                                                                     // timer's own folding, the grouping
    k_QsaShapes s = O::k_qsa_real_shapes();
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
    PfTimer pt;
    const gpu_Stream cs = m.cs;
    // the MMQ row table lives in the borrowed cache slots, which the refill after a prompt overwrites with experts:
    // write it again for every prompt (a layout is reused as long as the chunk and the slots are the same)
    if (m.ids_identity != nullptr) O::mmq_iota(m.ids_identity, m.T * O::K, m.cs);
    // The PLE rows of a chunk are read from the model file on the host (an SSD read per missed row): the chunk
    // after this one is read on a thread while the GPU runs this one, into the other of two buffers.  The rows
    // depend only on the tokens (the two before a position name its n-grams), so this is the same data.
    const bool ple_on = ss.ple.ready() && LB <= 1 && 1 < LE;
    // the PLE block batched over the chunk: the pinned postops and a BF16 or GGUF-native key (else token by token);
    // ARCHI_PLE_BATCH=0 keeps the per-token block (the A/B)
    static const bool ple_batch_env = [] {
        const char* v = archi::env::get("ARCHI_PLE_BATCH");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    const bool ple_batch = ple_on && ple_batch_env && O::k_ple_native_postops_enabled() &&
                           (ss.ple.w.key_bf16 != nullptr || ss.ple.w.key_native_data != nullptr) &&
                           m.region_bytes / (((uint64_t) 3 * O::k_NG_HC_DIM + (uint64_t) O::N + 4) * 4 + (uint64_t) O::N * 2 + 4096) >= 64;
    const int32_t prev0[2] = {prev[0], prev[1]};
    auto ple_gather = [&m, &ss, tokens, n, prev0, chunk_step](int64_t c0, int buf, std::string& e) -> bool {
        const int64_t T = std::min(chunk_step, n - c0);
        auto at = [&](int64_t i) { return i < 2 ? prev0[i] : (int32_t) tokens[i - 2]; };   // prev0, then the tokens
        int32_t pv[2] = {at(c0), at(c0 + 1)};
        for (int64_t t = 0; t < T; ++t) {
            const int32_t tok = (int32_t) tokens[c0 + t];
            O::k_ngram_rows(&tok, pv, 1, ss.ple.consts,
                                        m.ple_rows[buf].data() + t * O::k_PLE_N_HEADS);
            pv[0] = pv[1];
            pv[1] = tok;
        }
        return ss.ple.table->gather_batch(m.ple_rows[buf].data(), (size_t) T, m.ple_emb_host[buf], e);
    };
    std::string ple_next_err;
    std::future<bool> ple_next;             // declared after everything it reads: an early return waits for it
    int ple_buf = 0;

    std::vector<uint8_t> hcf_seen((size_t) O::kHcfMaxLayers * 6, 0);   // ARCHI_HC_FUSED_CHECK: (layer, half, out) checked this chunk
    long hcf_lines = 0;
    // ArcHitecture P30-2: ARCHI_PREFILL_HCW_OWN (default 1) / ARCHI_HCW_OWN_CHECK (default 0), see hcw_write
    const bool hcw_own = O::hcf_env_flag("ARCHI_PREFILL_HCW_OWN", true);
    const bool hcw_check = hcw_own && O::hcf_env_flag("ARCHI_HCW_OWN_CHECK", false);
    if (hcw_own) {
        std::atomic<bool>& hcw_said = O::once_flag(1);
        if (!hcw_said.exchange(true)) std::fprintf(stderr, "architec: prefill hc write (own) on\n");
    }
    HcwScratch hcw_sc;
    std::vector<uint8_t> hcw_seen((size_t) O::kHcfMaxLayers * 2, 0);   // (layer, half) checked this chunk: 1 seen, 2 norm, 4 xn16_lo
    long hcw_lines = 0;
    // ---- ArcHitecture M5-3b (ARCHI_PREFILL_CROSS_CHUNK, default 1; B2-reduced): when two or more chunks stream every layer's
    // experts (stream_all), one stager generation and one issuer thread carry the stream of all of them, so the copy
    // stream does not drain and refill at each chunk boundary.  The stream of a chunk is the same entries in the same
    // order as the chunk's own issuer would make, at global indices (ring slot = index % ring, as one long chunk).
    // Only when the stream_all chunks are a prefix of the chunks (a short tail takes the staged walk after the issuer is
    // joined).  =0, or fewer than two such chunks: each chunk's own issuer, as before.
    using StreamEntry = ppl::StreamEntry;
    static const bool issuer_on = [] {
        const char* v = archi::env::get("ARCHI_PREFILL_ISSUER");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    const kcpu_ExpertLayout& xlay = O::kcpu_expert_layout();
    SeqCtx seq_ctx{m.src, m.host_res, m.cache != nullptr, (int32_t) m.g->n_expert, &xlay};
    const ppl::SeqOps seq_ops = seq_ops_of(&seq_ctx);
    // One stream entry's device work (the copy into its ring slot, and the stager's hand-back), shared by the run's
    // issuer thread, a chunk's, and the inline path.  `ms` / `streamed` / `dma` are the counters it adds to.
    struct IssueCtx {
        Impl* m;
        const kcpu_ExpertLayout* lay;
        double* ms;
        int64_t *streamed, *dma;
        static void issue(void* c, size_t, uint32_t sl, const ppl::StreamEntry& en) {
            IssueCtx& x = *static_cast<IssueCtx*>(c);
            Impl& m = *x.m;
            const auto th = Clock::now();
            const size_t bytes = (size_t) x.lay->blob_bytes(en.l);
            // the slot's last reader, the copy and its mark in one submission (copy_async_after)
            const gpu_Event* after = m.stage_live[sl] ? m.used[m.used_of[sl]] : nullptr;
            if (en.job < 0) {
                O::gpu_copy_async_after(m.stage_dev[sl], en.blob, bytes, m.copy, after, m.copied[sl]);
                ++*x.dma;
            } else {
                const uint8_t* hb = m.stager->wait(en.job);
                O::gpu_copy_async_after(m.stage_dev[sl], hb, bytes, m.copy, after, m.copied[sl]);
                m.stager->issued_one(en.job, m.copy);
            }
            m.stage_live[sl] = true;
            *x.ms += O::ms_since(th);
            ++*x.streamed;
        }
        static void scoped(void* c, void (*body)(void*), void* arg) {
            const core_OnDevice od(static_cast<IssueCtx*>(c)->m->device);   // the stage's GPU, on the issuer thread too
            body(arg);
        }
        static ppl::StreamIssuer::Ops ops_of(IssueCtx* c) {
            ppl::StreamIssuer::Ops o;
            o.ctx = c; o.issue = &issue; o.run_scoped = &scoped;
            return o;
        }
    };
    ppl::CrossStream xs;
    double xiss_ms = 0;
    int64_t xiss_streamed = 0, xiss_dma = 0;
    bool xc_on = false;
    IssueCtx x_ctx{&m, &xlay, &xiss_ms, &xiss_streamed, &xiss_dma};
    struct XStagerDone {   // declared first = destroyed last: the stager is finished once the issuer is joined
        Stager* st;
        ~XStagerDone() { if (st) st->finish(); }
    } x_stager_done{nullptr};
    ppl::StreamIssuer x_issuer;   // declared after: destroyed first (an early return stops and joins the thread)
    // joins the run's issuer, takes its counters and ends the stager's generation (idempotent)
    auto xc_finish = [&]() {
        if (x_issuer.running()) {
            x_issuer.join();
            stats_.ms_experts_host += xiss_ms;
            stats_.experts_streamed += xiss_streamed;
            stats_.experts_dma += xiss_dma;
            xiss_ms = 0; xiss_streamed = 0; xiss_dma = 0;
        }
        if (x_stager_done.st) { x_stager_done.st->finish(); x_stager_done.st = nullptr; }
    };
    if (!loop_prefill_active && O::cross_chunk_on() && issuer_on && m.ring > O::STAGE && m.src != nullptr && ppl::cross_chunk_qualifies(n, m.T, O::STREAM_ALL_MIN)) {
        if (!ppl::build_cross_stream(seq_ops, n, m.T, O::STREAM_ALL_MIN, LB, LE, (int64_t) g.n_layers, (int32_t) m.g->n_expert,
                                     [&](int64_t c0x, int64_t Tc) { return kvp.chunk_approx(pos0 + c0x, Tc); },
                                     [&](bool approx, int64_t l) { return kvp.skips_layer(approx, l, O::core_is_qsa_layer(g, l)); }, xs)) {
            err = "prefill: expert source has no blob";
            return false;
        }
        if (xs.enabled) {   // (more jobs than the stager's 24-bit index: the per-chunk issuers)
            m.stager->start(O::to_stager_jobs(std::move(xs.jobs)));
            x_stager_done.st = m.stager.get();
            xc_on = true;
            x_issuer.start(&xs.seq, (size_t) m.ring, IssueCtx::ops_of(&x_ctx));
        }
    }
    // layer -> ordinal among the GDN / QSA layers (a table, so a layer re-run by the loop never miscounts)
    std::vector<int64_t> gdn_idx_of((size_t) g.n_layers, 0), qsa_idx_of((size_t) g.n_layers, 0);
    {
        int64_t gi = 0, qi = 0;
        for (int64_t l = 0; l < (int64_t) g.n_layers; ++l) {
            gdn_idx_of[(size_t) l] = gi;
            qsa_idx_of[(size_t) l] = qi;
            (O::core_is_qsa_layer(g, l) ? qi : gi) += 1;
        }
    }
    // ---- the loop's fixed scratch: allocated once per run, only when the loop runs in prefill, freed on every exit
    constexpr int kLoopCoreLo = 12, kLoopCoreHi = 28, kLoopCoreGdn = 12, kLoopCoreQsa = 4;
    struct LoopPrefillScratch {
        struct Snap { float* gdn = nullptr; float* idx_tail = nullptr; int32_t* idx_bpos = nullptr; float* idx_pooled = nullptr; uint16_t* idx_pooled_bf16 = nullptr; };
        std::vector<void*> owned;
        archi::kernels::LoopBridgeScratch sc;
        float *S_prelude = nullptr, *S_0 = nullptr, *S_prev = nullptr, *S_penult = nullptr, *out_adapt = nullptr;
        float *p1_Kc = nullptr, *p1_Vc = nullptr, *syn1_dev = nullptr, *syn2_dev = nullptr;
        Snap pre, p1;
        std::vector<float> h_syn1, h_syn2;
        gpu_Stream cs = nullptr;
        bool live = false;
        bool alloc(void** out, size_t bytes) {   // (a local class cannot have a member template: the typed wrapper is loop_take)
            if (!O::gpu_alloc_device(out, bytes)) return false;
            owned.push_back(*out);
            return true;
        }
        ~LoopPrefillScratch() {
            if (!live) return;
            O::gpu_stream_sync(cs);   // nothing queued may still read what is freed
            archi::kernels::loop_bridge_scratch_free(sc);
            for (void* ptr : owned) O::gpu_free(ptr);
        }
    } loop_ps;
    int64_t loop_max_T = 0, loop_max_blk = 0, loop_kv_dim = 0, loop_tail_floats = 0;
    auto loop_take = [&loop_ps](auto*& out, size_t bytes) -> bool {
        void* ptr = nullptr;
        if (!loop_ps.alloc(&ptr, bytes)) return false;
        out = static_cast<std::remove_reference_t<decltype(out)>>(ptr);
        return true;
    };
    if (loop_prefill_active) {
        loop_ps.cs = m.cs;
        loop_ps.live = true;
        loop_max_T = std::min<int64_t>(n, chunk_step);
        loop_kv_dim = (int64_t) g.n_head_kv * (int64_t) g.head_dim;
        loop_max_blk = (loop_max_T + s.idx_block - 1) / s.idx_block + 2;
        loop_tail_floats = (s.idx_block - 1) * s.idx_dim;
        const auto& lw0 = archi::kernels::loop_runtime_weights();
        const size_t D4 = (size_t) O::D * sizeof(float);
        const size_t rows4 = (size_t) loop_max_T * D4;
        const size_t gdn4 = (size_t) kLoopCoreGdn * gdn_floats * sizeof(float);
        const size_t kv4 = (size_t) kLoopCoreQsa * (size_t) loop_max_T * (size_t) loop_kv_dim * sizeof(float);
        const size_t pool4 = (size_t) kLoopCoreQsa * (size_t) loop_max_blk * (size_t) s.idx_dim;
        bool ok = archi::kernels::loop_bridge_scratch_alloc((int) loop_max_T, std::max(std::max(lw0.entry_rank, lw0.mixer_rank), 1), loop_ps.sc, err);
        ok = ok && loop_take(loop_ps.S_prelude, rows4) && loop_take(loop_ps.S_0, rows4) && loop_take(loop_ps.S_prev, rows4) &&
             loop_take(loop_ps.S_penult, rows4) && loop_take(loop_ps.out_adapt, rows4) &&
             loop_take(loop_ps.p1_Kc, kv4) && loop_take(loop_ps.p1_Vc, kv4) &&
             loop_take(loop_ps.syn1_dev, (size_t) loop_max_T * 4) && loop_take(loop_ps.syn2_dev, (size_t) loop_max_T * 4);
        for (auto* sn : {&loop_ps.pre, &loop_ps.p1})
            ok = ok && loop_take(sn->gdn, gdn4) && loop_take(sn->idx_tail, (size_t) kLoopCoreQsa * (size_t) loop_tail_floats * 4) &&
                 loop_take(sn->idx_bpos, (size_t) kLoopCoreQsa * 4) && loop_take(sn->idx_pooled, pool4 * 4) &&
                 loop_take(sn->idx_pooled_bf16, pool4 * 2);
        if (!ok) {
            if (err.empty()) err = "prefill loop: the fixed loop scratch does not fit in VRAM";
            return false;
        }
        loop_ps.h_syn1.assign((size_t) loop_max_T, 0.0f);
        loop_ps.h_syn2.assign((size_t) loop_max_T, 0.0f);
    }
    for (int64_t c0 = 0; c0 < n; c0 += chunk_step) {
        if (should_stop && should_stop()) { err = "cancelled"; return false; }
        if (archi::env::get("ARCHI_TRACE")) { std::fprintf(stderr, "architec trace: prompt chunk %lld of %lld\n", (long long) c0, (long long) n); std::fflush(stderr); }
        const int64_t T = std::min(chunk_step, n - c0), p0 = pos0 + c0;
        // ARCHI_KVA: this chunk is approximated in the layers at and after the split when its last position is
        // before the suffix frontier (v1 keeps the frontier on a chunk boundary: no layer ever splits one chunk
        // into two regimes)
        const bool kva_approx = kvp.chunk_approx(p0, T);
        if (kva_approx) {
            kva_positions += T;
            ++kva_chunks;
        }
        O::core_progress_at("reading the prompt (batched): preparing the chunk from token", p0);
        ++stats_.chunks;
        pt.mark(O::kPfStart, cs);
        const auto tsetup = Clock::now();
        // ---- embeddings, broadcast to the four streams - or, in a later stage of a layer split, the rows the
        // previous stage handed on
        if (hand_in_ != nullptr && hand_ev_ != nullptr) {
            // ARCHI_HANDOFF_PIPE: each piece's upload is queued once its download on the stage before has landed.
            // The stage before split the chunk it handed on (n rows); one chunk here is all of it, otherwise (a
            // smaller chunk here) every piece is waited for before the one copy.
            const bool whole = c0 == 0 && T == n;
            bool ok = true;
            for (int i = 0; ok && i < hand_pieces_; ++i) {
                int64_t r0 = 0, nr = 0;
                O::handoff_piece(n, hand_pieces_, i, r0, nr);
                ok = O::gpu_event_sync(hand_ev_[i]);
                if (ok && whole && nr > 0)
                    ok = O::gpu_copy_async(m.R + (size_t) r0 * O::D, hand_in_ + (size_t) r0 * O::D, (size_t) nr * O::D * 4,
                                                 m.cs);
            }
            if (ok && !whole) ok = O::gpu_copy_async(m.R, hand_in_ + (size_t) c0 * O::D, (size_t) T * O::D * 4, m.cs);
            if (!ok) {
                err = std::string("prefill: the layer split's hand-off upload failed (ARCHI_HANDOFF_PIPE): ") +
                      O::gpu_last_error();
                return false;
            }
        } else if (hand_in_ != nullptr) {
            if (!O::gpu_copy_async(m.R, hand_in_ + (size_t) c0 * O::D, (size_t) T * O::D * 4, m.cs)) {
                err = "prefill: the layer split's hand-off upload failed";
                return false;
            }
        }
        // C-4: the whole chunk's rows in one gather (the same per-element arithmetic as the per-token path, so the
        // same bits); a chunk with picture rows, or a token outside the table, takes the per-token path
        bool batched = hand_in_ == nullptr && m.tok_dev != nullptr;
        const core_NativeEmbed* nemb = O::core_native_embed();
        const core_WeightRef* wemb = nemb ? nullptr : m.wt->find("token_embd.weight");
        if (batched && nemb == nullptr &&
            (wemb == nullptr || wemb->codebook_iq4nl || wemb->ne0 != g.n_embd || wemb->group_elems <= 0 ||
             (wemb->code_bits != 2 && wemb->code_bits != 4 && wemb->code_bits != 8)))
            batched = false;
        for (int64_t t = 0; batched && t < T; ++t) {
            const int64_t tok = tokens[c0 + t];
            if ((embd_rows && embd_rows[p0 + t]) || tok < 0 || (wemb && tok >= wemb->ne1)) batched = false;
            else m.tok_host[(size_t) t] = (int32_t) tok;
        }
        if (batched) {
            if (!m.tok_up.upload(m.tok_dev, m.tok_host.data(), (size_t) T, m.cs)) {
                err = "prefill: the token id upload failed";
                return false;
            }
            if (nemb) {
                nemb->gather_dev(m.tok_dev, T, m.emb, m.cs);
            } else {
                const auto* codes = (const uint8_t*) wemb->data;
                const auto* scales = (const float*) (codes + wemb->codes_bytes);
                const auto* offsets = wemb->has_offset ? (const float*) (codes + wemb->codes_bytes + wemb->scales_bytes)
                                                       : nullptr;
                O::k_embedding_gather_dev(codes, scales, offsets, m.tok_dev, (int) T, wemb->ne0,
                                                      wemb->code_bits, wemb->code_bias, wemb->group_elems,
                                                      (uint64_t) (wemb->ne0 / (8 / wemb->code_bits)),
                                                      (uint64_t) (wemb->ne0 / wemb->group_elems), m.emb, m.cs);
            }
        }
        // the picture rows go up from one pinned buffer (upstream #1996: from the caller's pageable memory a later
        // prompt on gfx1100 read stale rows); without one, from the caller's memory with the stream waited for
        // (packed: only the chunk's picture rows, so the buffer is a picture's size, not a chunk's)
        int64_t pic_rows = 0;
        for (int64_t t = 0; hand_in_ == nullptr && !batched && embd_rows && t < T; ++t)
            pic_rows += embd_rows[p0 + t] != nullptr;
        float* rows_stage = nullptr;
        if (pic_rows > 0) {
            m.emb_up.init((size_t) (pic_rows * O::N));
            rows_stage = reinterpret_cast<float*>(m.emb_up.begin((size_t) (pic_rows * O::N)));
        }
        const bool rows_pinned = rows_stage != nullptr, rows_pageable = pic_rows > 0 && !rows_pinned;
        int64_t k_row = 0;
        for (int64_t t = 0; hand_in_ == nullptr && !batched && t < T; ++t) {
            const float* row = embd_rows ? embd_rows[p0 + t] : nullptr;
            if (row) {
                const float* src = row;
                if (rows_pinned) {
                    std::memcpy(rows_stage + k_row * O::N, row, (size_t) O::N * 4);
                    src = rows_stage + k_row * O::N;
                    ++k_row;
                }
                if (!O::gpu_copy_async(m.emb + t * O::N, src, (size_t) O::N * 4, m.cs)) {
                    err = "prefill: the image embedding upload failed";
                    return false;
                }
            } else if (!O::core_embed_row(*m.wt, g, tokens[c0 + t], m.emb + t * O::N, m.cs, err)) {
                return false;
            }
        }
        if ((rows_pinned && !m.emb_up.end(m.cs)) || (rows_pageable && !O::gpu_stream_sync(m.cs))) {
            err = "prefill: the image embedding upload failed";
            return false;
        }
        if (hand_in_ == nullptr) O::gr_broadcast(m.emb, m.R, T, m.cs);
        // ---- the PLE rows of the whole chunk, one batched SSD request on a thread (see ple_gather).  A later chunk's
        // were read ahead during the previous chunk; the first chunk's are read beside layer 0 - they are needed from
        // layer 1 on, and gathering them here first left the GPU idle for the whole read (upstream; RTX 4070, 997
        // tokens: 42 ms)
        if (ple_on && !ple_next.valid())
            ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, c0, b = ple_buf] {
                O::aux_pin_current_thread();
                return ple_gather(c0, b, ple_next_err);
            });
        bool ple_pending = ple_on;
        // the chunk's rows onto the device just before layer 1 reads them, and the next chunk's gather started
        auto ple_land = [&]() -> bool {
            if (!ple_pending) return true;
            ple_pending = false;
            const auto tp = Clock::now();
            if (!ple_next.get()) {
                err = ple_next_err;
                return false;
            }
            O::gpu_copy_async(m.ple_emb, m.ple_emb_host[ple_buf], (size_t) T * O::N * 4, m.cs);
            O::gpu_event_record(m.ple_copied[ple_buf], m.cs);
            // the pageable fallback (no pinned RAM): waited for, as a pageable source can be read out of order
            // (upstream #1996)
            if (!m.ple_pageable[ple_buf].empty()) O::gpu_stream_sync(m.cs);
            if (c0 + chunk_step < n) {
                O::gpu_event_sync(m.ple_copied[ple_buf ^ 1]);   // the other buffer's upload (a chunk ago) is done
                ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, c1 = c0 + chunk_step, b = ple_buf ^ 1] {
                    O::aux_pin_current_thread();
                    return ple_gather(c1, b, ple_next_err);
                });
            }
            ple_buf ^= 1;
            stats_.ms_ple += O::ms_since(tp);
            return true;
        };
        for (int64_t t = 0; t < T; ++t) { prev[0] = prev[1]; prev[1] = (int32_t) tokens[c0 + t]; }
        // ---- the QSA step records of every position in the chunk
        for (int64_t t = 0; t < T; ++t) O::k_qsa_step_fill(m.steps_host.data() + t * O::k_kStepCount, p0 + t, s);
        if (!m.steps_up.upload(m.steps_dev, m.steps_host.data(), (size_t) T * O::k_kStepCount, m.cs)) {
            err = "prefill: the QSA step records' upload failed";
            return false;
        }

        // step 3: this chunk's stream - every non-resident expert of every layer, layer by layer in id order (entry
        // k lands in ring slot k % ring); a copy is issued once the entry `ring` before it is consumed (its slot's
        // `used` event recorded), so the copy stream never waits on an event that is not queued yet
        const kcpu_ExpertLayout& lay0 = O::kcpu_expert_layout();
        // ARCHI_KVA: a layer that will not run its MoE half must not queue expert transfers either (its seq
        // range stays empty; the consumer releases it with the layer's state-only break)
        auto kva_skips_layer = [&](int64_t l) { return kvp.skips_layer(kva_approx, l, O::core_is_qsa_layer(g, l)); };
        // a looped prefill re-walks layers 12..27, which the expert ring prefetcher (one monotonic walk) cannot follow: it takes the staged walk
        const bool stream_all = !loop_prefill_active && m.ring > O::STAGE && T >= O::STREAM_ALL_MIN && m.src != nullptr;
        // ArcHitecture M5-3b: a chunk that is not stream_all (the short tail) takes the staged walk: the run's issuer is done first
        if (xc_on && !stream_all) xc_finish();
        const bool xc_chunk = xc_on && stream_all;   // this chunk's stream is a slice of the run's (global indices)
        const size_t xc_ci = (size_t) (c0 / chunk_step);
        ppl::ChunkStream seq_cs;
        const std::vector<StreamEntry>& seq = xc_chunk ? xs.seq : seq_cs.seq;
        const std::vector<size_t>& seq_start = xc_chunk ? xs.start[xc_ci] : seq_cs.start;
        size_t issued = 0, consumed = xc_chunk ? xs.base[xc_ci] : 0;
        if (stream_all && !xc_chunk) {
            std::vector<ppl::StreamJob> pj;
            if (!ppl::build_chunk_stream(seq_ops, LB, LE, (int64_t) g.n_layers, (int32_t) m.g->n_expert, kva_skips_layer, seq_cs, pj)) {
                err = "prefill: expert source has no blob";
                return false;
            }
            m.stager->start(O::to_stager_jobs(std::move(pj)));
        }
        
        struct StagerDone {
            Stager* st;
            ~StagerDone() { if (st) st->finish(); }
        } chunk_stager_done{stream_all && !xc_chunk ? m.stager.get() : nullptr};   // M5-3b: the run's stager is finished by xc_finish
        IssueCtx inl_ctx{&m, &lay0, &stats_.ms_experts_host, &stats_.experts_streamed, &stats_.experts_dma};
        auto issue_until = [&](size_t limit) {
            limit = std::min(limit, seq.size());
            while (issued < limit) {
                IssueCtx::issue(&inl_ctx, issued, (uint32_t) (issued % (size_t) m.ring), seq[issued]);
                ++issued;
            }
        };
        // O::D-5: the stream is issued by its own host thread, so the thread launching the layers' kernels never waits
        // behind a host copy of an unpinned blob (that wait left the GPU idle: the 'wait copy' / 'dequant' time of the
        // i-quant prompts).  The same copies in the same order into the same slots, and a slot is refilled only once
        // the compute stream has recorded that it is done with it: the same results.  ARCHI_PREFILL_ISSUER=0: inline.
        double iss_ms = 0;
        int64_t iss_streamed = 0, iss_dma = 0;
        IssueCtx c_ctx{&m, &lay0, &iss_ms, &iss_streamed, &iss_dma};
        ppl::StreamIssuer c_issuer;   // every exit path stops and joins it (its destructor too)
        const bool threaded_issue = stream_all && issuer_on;
        if (threaded_issue && !xc_chunk) {
            c_issuer.start(&seq, (size_t) m.ring, IssueCtx::ops_of(&c_ctx));
        } else if (stream_all && !threaded_issue) {
            issue_until((size_t) m.ring);   // layer 0's first experts, behind the embedding and the PLE
        }
        // the consumer's side: entry k's copy is on the copy stream (the thread issued it), then k is given back
        std::atomic<size_t>& cur_issued = xc_chunk ? x_issuer.issued : c_issuer.issued;       // ArcHitecture M5-3b: the run's counters
        std::atomic<size_t>& cur_consumed = xc_chunk ? x_issuer.consumed : c_issuer.consumed;
        auto wait_issued = [&](size_t k) {
            if (!threaded_issue) return;
            while (cur_issued.load(std::memory_order_acquire) <= k) std::this_thread::yield();
        };
        auto give_back = [&](size_t upto) {
            if (threaded_issue) cur_consumed.store(upto, std::memory_order_release);
            else issue_until(upto + (size_t) m.ring);
        };
        host_setup_ms += O::ms_since(tsetup);
        bool normed = false;   // F-2: the previous half's write already normed R for this half (rs, xn16)
        auto run_layer = [&](int64_t l, int loop_pass) -> bool {
            int64_t qsa_index = qsa_idx_of[(size_t) l], gdn_index = gdn_idx_of[(size_t) l];
            O::core_progress_beat();   // the serve watchdog: a prompt chunk of 8192 tokens is still moving
            O::core_progress_at("reading the prompt (batched): layer", l, p0);   // a stall names layer and chunk
            const core_LayerView v(*m.wt, l);
            // ARCHI_KVA: `kva_layer` means this layer's output has no consumer left for this chunk, so only its
            // state advances; `kva_state_only` is the default form, ARCHI_KVA_SKIP=moe runs the attention half
            // in full and skips only the MoE half
            const bool kva_layer = kvp.skips_layer(kva_approx, l, O::core_is_qsa_layer(g, l));
            const bool kva_moe_only = kva_layer && kva.skip == KvaConfig::Skip::Moe;
            const bool kva_state_only = kva_layer && !kva_moe_only;
            if (l == std::max<int64_t>(LB, 1) && !ple_land()) return false;   // the PLE rows, read from layer 1 on
            // ---- the PLE block at layer 1, token by token (its conv reads the previous tokens' rows)
            if (l == 1 && ple_on && ple_batch) {
                // the whole chunk at once, in sub-batches carved from the idle scratch region: the key and value
                // projections as GEMMs (a token at a time they re-read ~52 MB of BF16 key per token on the IQ
                // files), the rest with the per-token kernels' arithmetic (native_ple_postops_batch)
                pt.mark(O::kPfPle, cs);
                const auto tp = Clock::now();
                const k_PleWeights& pw = ss.ple.w;
                constexpr int64_t HD = O::k_NG_HC_DIM;
                const uint64_t per_token = (uint64_t) (3 * HD + O::N + 4) * 4 + (uint64_t) O::N * (O::bf16x2() ? 4 : 2) + 4096;
                const int64_t SB = std::min<int64_t>(T, (int64_t) (m.region_bytes / per_token));
                for (int64_t s0 = 0; s0 < T; s0 += SB) {
                    const int64_t nb = std::min(SB, T - s0);
                    uint8_t* q = m.region;
                    auto carve_f = [&](size_t n) { float* p = reinterpret_cast<float*>(q); q += (n * 4 + 255) & ~(size_t) 255; return p; };
                    float* key = carve_f((size_t) nb * HD);
                    float* qn = carve_f((size_t) nb * HD);
                    float* gated = carve_f((size_t) nb * HD);
                    float* val = carve_f((size_t) nb * O::N);
                    float* gate = carve_f((size_t) nb * 4);
                    uint16_t* e16 = (uint16_t*) carve_f((size_t) nb * O::N / 2);
                    uint16_t* e16_lo = O::bf16x2() ? (uint16_t*) carve_f((size_t) nb * O::N / 2) : nullptr;
                    const float* emb = m.ple_emb + s0 * O::N;
                    if (pw.key_bf16 != nullptr) {
                        O::to_bf16(emb, e16, nb * O::N, m.cs, e16_lo);
                        m.gemm.bf16(e16, pw.key_bf16, key, nb, HD, O::N);
                        if (e16_lo) m.gemm.bf16(e16_lo, pw.key_bf16, key, nb, HD, O::N, 0, true);
                    } else {
                        O::to_f16(emb, e16, nb * O::N, m.cs);
                        m.gemm.native(e16, pw.key_native_type, pw.key_native_data, key, nb, HD, O::N);
                        O::to_bf16(emb, e16, nb * O::N, m.cs, e16_lo);
                    }
                    m.gemm.bf16(e16, pw.value_bf16, val, nb, O::N, O::N);
                    if (e16_lo) m.gemm.bf16(e16_lo, pw.value_bf16, val, nb, O::N, O::N, 0, true);
                    try {
                        O::k_native_ple_postops_batch(key, m.R + s0 * O::D, val, ss.ple.hist, pw, qn, gated,
                                                                  gate, (int) nb, m.cs);
                    } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
                }
                stats_.ms_ple += O::ms_since(tp);
            } else if (l == 1 && ple_on) {
                pt.mark(O::kPfPle, cs);
                const auto tp = Clock::now();
                for (int64_t t = 0; t < T; ++t) {
                    k_PleOut po;
                    po.normalized = m.ple_norm;
                    po.result = m.R + t * O::D;
                    try {
                        O::k_ple_block(m.ple_emb + t * O::N, m.R + t * O::D, ss.ple.hist, ss.ple.w, po,
                                                   ss.ple.scratch, m.cs);
                    } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
                    O::k_ple_history_advance(ss.ple.hist, m.ple_norm, m.cs);
                }
                stats_.ms_ple += O::ms_since(tp);
            }
            for (int half = 0; half < 2; ++half) {
                if (kva_moe_only && half == 1) {
                    // KVA moe-skip: the attention half wrote its output into R; this layer's MoE half has no
                    // consumer left for an approximated chunk, so it (and its expert transfers) is skipped
                    normed = false;
                    if (!seq_start.empty()) {   // the streamed ring only exists when stream_all; seq_start is empty otherwise
                        consumed = std::max(consumed, seq_start[(size_t) l + 1]);
                        give_back(consumed);
                    }
                    break;
                }
                // ---- the hyper-connection read of this half
                const char* pre = half == 0 ? "hc_attn_" : "hc_ffn_";
                const std::string sn = std::string(pre) + "norm.weight", sd = std::string(pre) + "down.weight",
                                  su = std::string(pre) + "up.weight", si = std::string(pre) + "inject.weight";
                const core_WeightRef *wn = O::need(v, sn.c_str(), err), *wd = O::need(v, sd.c_str(), err),
                                      *wu = O::need(v, su.c_str(), err), *wi = O::need(v, si.c_str(), err);
                if (!wn || !wd || !wu || !wi) return false;
                pt.mark(O::kPfHc, cs);
                // F-1: the row scales into the start of xn (the FP32 normalized rows are not written; O::gr_mix_r
                // recomputes them from R)
                if (!normed) O::gr_norm_rs(m.R, (const float*) wn->data, O::EPS, m.xn, m.xn16, T, m.cs, m.xn16_lo);
                normed = false;
                // ARCHI_HC_Q8 with the BF16 copies dropped: each from its Q8_0 copy, dequantized on m.cs
                core_WeightRef wdv = *wd, wuv = *wu;
                if (wd->data == nullptr) wdv.data = O::core_hc_bf16_view(wd, 0, m.cs);
                if (wu->data == nullptr) wuv.data = O::core_hc_bf16_view(wu, 1, m.cs);
                if (!O::bf16_proj(m.gemm, &wdv, m.xn16, m.lo, T, sd, err, 0, m.xn16_lo)) return false;
                // ARCHI_PREFILL_HC_OWN (default 1): silu and mix of the read from own/kernels/hc_mix_silu.hpp (0: the
                // engine's O::gr_silu / O::gr_mix_r).  ARCHI_HC_MIXED32_SKIP (M8-2: default 1, =0 turns it off): the FP32 'mixed' is not written in
                // the attention half (only the MoE half reads m.mixed)
                static const bool hc_own = [] { const char* e = archi::env::get("ARCHI_PREFILL_HC_OWN"); return e == nullptr || e[0] != '0'; }();
                static const bool mixed32_skip = [] { const char* e = archi::env::get("ARCHI_HC_MIXED32_SKIP"); return e == nullptr || e[0] == '\0' || e[0] != '0'; }();
                float* const mixed_arg = (mixed32_skip && half == 0) ? nullptr : m.mixed;
                if (hc_own) O::own_hc_silu(O::core_runtime().stream(m.cs), m.lo, m.lo16, T, m.lo16_lo);
                else O::gr_silu(m.lo, m.lo16, T, m.cs, m.lo16_lo);
                // ARCHI_PREFILL_HC_FUSED (default 1): the up product and the mix in one own kernel, when every condition
                // holds and the kernel reports it was submitted (else this half takes the path below, as P28)
                bool hc_fused_done = false;
                {
                    std::string& hcf_why = O::hcf_why();
                    static const bool hcf_on = [&] {
                        const bool ok = O::hcf_static_ok(hc_own, hcf_why);
                        std::fprintf(stderr, "architec: prefill hc fused up+mix (own) %s%s%s%s\n", ok ? "on" : "off",
                                     ok ? "" : " (", ok ? "" : hcf_why.c_str(), ok ? "" : ")");
                        return ok;
                    }();
                    if (hcf_on && wu->kind == core_WeightKind::Bf16InF32 && wuv.data != nullptr &&
                        wu->ne1 == O::own_kHcD && wu->ne0 == O::own_kHcLR &&
                        O::k_xmx_gemm_ok(m.lo16, wuv.data, m.gated, O::D, O::LR, O::D))
                        hc_fused_done = O::own_hc_expand_mix(O::core_runtime().stream(m.cs), m.lo16,
                                                                 (const uint16_t*) wuv.data, m.R, m.xn,
                                                                 (const float*) wn->data, mixed_arg, m.mixed_bf, T,
                                                                 m.mixed_h, m.mixed_bf_lo);
                    if (hcf_on && !hc_fused_done) {
                        std::atomic<bool>& said = O::once_flag(2);
                        if (!said.exchange(true))
                            std::fprintf(stderr, "architec: prefill hc fused up+mix: a half-layer took the P28 path "
                                                 "(layer %lld half %d: weight view, alignment or kernel build)\n",
                                         (long long) l, half);
                    }
                }
                if (!hc_fused_done && !O::bf16_proj(m.gemm, &wuv, m.lo16, m.gated, T, su, err, 0, m.lo16_lo)) return false;
                if (!O::bf16_proj(m.gemm, wi, m.xn16, m.inj, T, si, err, 0, m.xn16_lo)) return false;
                if (hc_fused_done) {
                    // ARCHI_HC_FUSED_CHECK=1 (default 0): only here, in the branch where the fused call ran
                    static const bool hcf_check = O::hcf_env_flag("ARCHI_HC_FUSED_CHECK", false);
                    if (hcf_check && l < O::kHcfMaxLayers) {
                        auto& cq = O::core_runtime().stream(m.cs);
                        if (!O::bf16_proj(m.gemm, &wuv, m.lo16, m.gated, T, su, err, 0, m.lo16_lo)) return false;
                        uint32_t* ctr = O::hcf_counters(cq);
                        if (ctr != nullptr) {
                            O::hcf_compare(cq, m.R, m.xn, (const float*) wn->data, m.gated, mixed_arg, m.mixed_bf,
                                        m.mixed_h, T, ctr + ((size_t) l * 2 + (size_t) half) * 3);
                            hcf_seen[((size_t) l * 2 + (size_t) half) * 3 + 0] |= mixed_arg != nullptr;
                            hcf_seen[((size_t) l * 2 + (size_t) half) * 3 + 1] |= m.mixed_bf != nullptr;
                            hcf_seen[((size_t) l * 2 + (size_t) half) * 3 + 2] |= m.mixed_h != nullptr;
                        }
                    }
                } else if (hc_own)
                    O::own_hc_mix(O::core_runtime().stream(m.cs), m.R, m.xn, (const float*) wn->data, m.gated,
                                      mixed_arg, m.mixed_bf, T, m.mixed_h, m.mixed_bf_lo);
                else
                    O::gr_mix_r(m.R, m.xn, (const float*) wn->data, m.gated, mixed_arg, m.mixed_bf, T, m.cs, m.mixed_h,
                             m.mixed_bf_lo);

                if (half == 0 && !O::core_is_qsa_layer(g, l)) {
                    // ======================= GDN =======================
                    const core_WeightRef *wqkv = O::need(v, "attn_qkv.weight", err), *wg = O::need(v, "attn_gate.weight", err),
                                          *wo = O::need(v, "ssm_out.weight", err), *wa = O::need(v, "ssm_alpha.weight", err),
                                          *wb = O::need(v, "ssm_beta.weight", err), *wc = O::need(v, "ssm_conv1d.weight", err),
                                          *wnm = O::need(v, "ssm_norm.weight", err), *wdt = O::need(v, "ssm_dt.bias", err),
                                          *wsa = O::need(v, "ssm_a", err);
                    if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
                    pt.mark(O::kPfGdn, cs);
                    float* state = ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats;
                    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                    if (!O::native_proj(m.gemm, wqkv, m.mixed_h, m.qkv, T, v.name("attn_qkv.weight"), err)) return false;
                    if (!O::native_proj(m.gemm, wg, m.mixed_h, m.z, T, v.name("attn_gate.weight"), err)) return false;
                    if (!O::bf16_proj(m.gemm, wa, m.mixed_bf, m.ab, T, v.name("ssm_alpha.weight"), err, 2 * O::HV, m.mixed_bf_lo)) return false;
                    if (!O::bf16_proj(m.gemm, wb, m.mixed_bf, m.ab + O::HV, T, v.name("ssm_beta.weight"), err, 2 * O::HV, m.mixed_bf_lo)) return false;
                    pt.mark(O::kPfGdnConv, cs);   // "gdn" is the projections in; the rest on their own lines
                    O::gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, m.cs);
                    O::gdn_conv(conv, m.qkv, (const float*) wc->data, m.hbuf, T, O::EPS, m.cs);
                    pt.mark(O::kPfGdnRec, cs);
                    O::gdn_recurrence(state, m.hbuf, m.gate, m.beta, m.z, (const float*) wnm->data, O::EPS, m.y, kva_state_only ? nullptr : m.y_h, T, m.cs);
                    pt.mark(O::kPfGdnOut, cs);
                    // KVA: the out projection feeds only the residual write and the MoE half (M2-1: y16 == nullptr runs
                    // own/'s state-only recurrence kernel, no norm, no y16)
                    if (!kva_state_only && !O::native_proj(m.gemm, wo, m.y_h, m.bo, T, v.name("ssm_out.weight"), err)) return false;
                    ++gdn_index;
                    if (kva_state_only) {
                        // the layer consumed no expert: its stream entries must still be released, or the issuer
                        // thread fills the ring and the next fully computed layer waits for a copy that never comes
                        if (!seq_start.empty()) {
                            consumed = std::max(consumed, seq_start[(size_t) l + 1]);
                            give_back(consumed);
                        }
                        break;   // state advanced: no gated residual write, no MoE half of this layer
                    }
                } else if (half == 0) {
                    // ======================= QSA =======================
                    const core_QsaState& st = ss.qsa_states[qsa_index];
                    const core_WeightRef *wq = O::need(v, "attn_q.weight", err), *wk = O::need(v, "attn_k.weight", err),
                                          *wv = O::need(v, "attn_v.weight", err), *wo = O::need(v, "attn_output.weight", err),
                                          *wik = O::need(v, "indexer.k_proj.weight", err),
                                          *wiq = O::need(v, "indexer.q_proj.weight", err),
                                          *wqn = O::need(v, "attn_q_norm.weight", err), *wkn = O::need(v, "attn_k_norm.weight", err),
                                          *wiqn = O::need(v, "indexer.q_norm.weight", err),
                                          *wikn = O::need(v, "indexer.k_norm.weight", err);
                    if (!wq || !wk || !wv || !wo || !wik || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
                    pt.mark(O::kPfQsa, cs);
                    if (!O::native_proj(m.gemm, wk, m.mixed_h, m.Kc, T, v.name("attn_k.weight"), err)) return false;
                    if (!O::native_proj(m.gemm, wv, m.mixed_h, m.Vc, T, v.name("attn_v.weight"), err)) return false;
                    // KVA: the query projections have no consumer when only the KV/indexer state advances
                    if (!kva_state_only && !O::native_proj(m.gemm, wq, m.mixed_h, m.Qf, T, v.name("attn_q.weight"), err)) return false;
                    if (!O::bf16_proj(m.gemm, wik, m.mixed_bf, m.idx_raw, T, v.name("indexer.k_proj.weight"), err, 0, m.mixed_bf_lo)) return false;
                    if (!kva_state_only && !O::bf16_proj(m.gemm, wiq, m.mixed_bf, m.q_idx, T, v.name("indexer.q_proj.weight"), err, 0, m.mixed_bf_lo)) return false;
                    O::rms_rows(m.Kc, (const float*) wkn->data, T * 2, 256, 256, O::EPS, m.cs);
                    O::rope(m.Kc, T, 2, 256, 512, p0, O::k_rope_scaling(), m.cs);
                    // KV streaming: this layer's cells [0, p0) come in from the host copy to the staging pool, and the
                    // chunk's cells go to the host copy, the staging pool, and the VRAM slots of resident blocks
                    const bool staged = st.kv_mode == 1;
                    if (staged) {
                        pt.mark(O::kPfKvStage, cs);
                        O::k_kv_stage_from_host(O::pools_of(m.stage, m.ident_table), st.host,
                                                            O::core_qsa_kv_format(st),
                                                            (p0 + s.page_size - 1) / s.page_size, s, m.cs);
                        pt.mark(O::kPfQsa, cs);
                    }
                    // Wave 5b Job B: the pass-0 anchor cells of the loop's core QSA layers, as they are appended (after RoPE / FWHT)
                    const bool loop_kv_save = loop_prefill_active && loop_pass == 0 && l >= kLoopCoreLo && l < kLoopCoreHi;
                    auto loop_save_kv = [&]() {
                        const int64_t cq = qsa_index - qsa_idx_of[(size_t) kLoopCoreLo];
                        const size_t off = (size_t) cq * (size_t) loop_max_T * (size_t) loop_kv_dim;
                        O::gpu_copy_async(loop_ps.p1_Kc + off, m.Kc, (size_t) T * (size_t) loop_kv_dim * 4, m.cs);
                        O::gpu_copy_async(loop_ps.p1_Vc + off, m.Vc, (size_t) T * (size_t) loop_kv_dim * 4, m.cs);
                    };
                    if (st.kv_hybrid) {   // K8V4: O::K INT8 unrotated, V rotated Q4_0 (only V and the output rotate)
                        // streamed: each half writes its part of the host copy and of the staging pool
                        O::k_fwht256_inplace_cuda(m.Vc, T * 2, m.cs);
                        if (loop_kv_save) loop_save_kv();
                        const k_KvHostPools hk = O::k_kv_hybrid_k_half(st.host),
                                                           hv = O::k_kv_hybrid_v_half(st.host),
                                                           sk = O::k_kv_hybrid_k_half(m.stage),
                                                           sv = O::k_kv_hybrid_v_half(m.stage);
                        const bool mirror = st.host.present();
                        O::kv_append(m.Kc, m.Kc, T, p0, st.page_table, s.page_size, nullptr, nullptr,
                                  st.k_q, st.k_q, st.k_scale, st.k_scale, m.cs, mirror ? &hk : nullptr,
                                  staged ? &sk : nullptr);
                        O::k_kv_append_q4(st.v_q4, st.v_q4, st.page_table, p0, T, m.Vc, m.Vc, s, m.cs,
                                                      mirror ? &hv : nullptr, staged ? &sv : nullptr);
                    } else {
                        if (st.kv_rot) {   // rotated O::K and V (kv_q4.hpp), the queries below too, the output back
                            O::k_fwht256_inplace_cuda(m.Kc, T * 2, m.cs);
                            O::k_fwht256_inplace_cuda(m.Vc, T * 2, m.cs);
                        }
                        if (loop_kv_save) loop_save_kv();
                        if (st.kv_q4)
                            O::k_kv_append_q4(st.k_q4, st.v_q4, st.page_table, p0, T, m.Kc, m.Vc, s, m.cs,
                                                          &st.host, staged ? &m.stage : nullptr);
                        else
                            O::kv_append(m.Kc, m.Vc, T, p0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                                      st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs,
                                      &st.host, staged ? &m.stage : nullptr);
                    }
                    O::split_q(m.Qf, m.q, T, m.cs);
                    O::rms_rows(m.q, (const float*) wqn->data, T * 16, 256, 256, O::EPS, m.cs);
                    O::rope(m.q, T, 16, 256, 4096, p0, O::k_rope_scaling(), m.cs);
                    if (st.kv_rot) O::k_fwht256_inplace_cuda(m.q, T * 16, m.cs);
                    O::rms_rows(m.q_idx, (const float*) wiqn->data, T * 4, 128, 128, O::EPS, m.cs);
                    O::rope(m.q_idx, T, 4, 128, 512, p0, O::k_rope_scaling(), m.cs);
                    // the indexer appends, token by token; then scores + selection for many queries at once:
                    // a query reads completed blocks (final once completed) and `dead` for its own tail block
                    const k_QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos, st.idx_pooled_bf16};
                    pt.mark(O::kPfQsaIdx, cs);
                    // C-2: the chunk's appends in three launches instead of one per token (the same end state:
                    // the queries below read it only after the whole chunk is appended). ARCHI_INDEXER_PER_TOKEN=1: the old
                    try {
                        static const bool per_token = archi::env::get("ARCHI_INDEXER_PER_TOKEN") != nullptr;
                        if (!per_token) {
                            O::k_native_qsa_indexer_append_batch(m.idx_raw, T, p0, 0, (const float*) wikn->data,
                                                                             O::EPS, ib, s, st.max_cells,
                                                                             O::k_rope_scaling(), m.cs);
                        }
                        for (int64_t t = 0; per_token && t < T; ++t) {
                            const int32_t* step_t = m.steps_dev + t * O::k_kStepCount;
                            O::k_native_qsa_indexer_append(m.idx_raw + t * 128, step_t + O::k_kStepPos, 0,
                                                                       (const float*) wikn->data, O::EPS, ib, s, st.max_cells,
                                                                       O::k_rope_scaling(), m.cs);
                        }
                    } catch (const std::exception& e) { err = std::string("prefill indexer: ") + e.what(); return false; }
                    // KVA: the KV pages and the indexer's keys/pool are complete for this chunk.  Nothing that
                    // reads them (query side, selection, attention, output projection, the MoE half) has a
                    // consumer left, so the layer ends here.
                    if (kva_state_only) {
                        ++qsa_index;
                        if (!seq_start.empty()) {   // release the stream entries so the issuer cannot stall
                            consumed = std::max(consumed, seq_start[(size_t) l + 1]);
                            give_back(consumed);
                        }
                        break;
                    }
                    pt.mark(O::kPfQsaSel, cs);
                    for (int64_t t0 = 0; t0 < T; t0 += m.sel_batch) {
                        const int64_t nb = std::min(m.sel_batch, T - t0);
                        const int32_t* steps0 = m.steps_dev + t0 * O::k_kStepCount;
                        // C-1: the grid reaches the batch's last query's n_bid (they rise with the position)
                        const int64_t active = (int64_t) m.steps_host[(size_t) ((t0 + nb - 1) * O::k_kStepCount +
                                                                                O::k_kStepNBid)] + 1;
                        // the scores on tensor cores (3xTF32: FP32-level, not bitwise); ARCHI_SELECT_OLD=1: the warp kernel
                        static const bool old_sel = archi::env::get("ARCHI_SELECT_OLD") != nullptr;
                        if (old_sel || !O::k_qsa_block_scores_tc(st.idx_pooled, st.idx_dead, m.q_idx + t0 * 512,
                                                                             steps0, nb, m.max_blocks, s, m.sel_scores,
                                                                             m.cs, active, st.idx_pooled_bf16))
                            O::k_qsa_block_scores(st.idx_pooled, st.idx_dead, m.q_idx + t0 * 512, steps0, nb,
                                                              m.max_blocks, s, m.sel_scores, m.cs, active);
                        O::k_qsa_block_topk(m.sel_scores, steps0, nb, m.max_blocks, m.cap, s,
                                                        m.sel_ids + t0 * m.cap, m.cs);
                    }
                    // ARCHI_SEL_OVERLAP (debug, O::D-1's question): how much do neighbouring queries' selections share?
                    // Per tile of 16 queries: the union of their selected cells against the sum of their widths.
                    if (static const bool ovl = archi::env::get("ARCHI_SEL_OVERLAP") != nullptr; ovl && qsa_index == 0) {
                        std::vector<int32_t> ids((size_t) (T * m.cap));
                        O::gpu_copy_async(ids.data(), m.sel_ids, ids.size() * 4, m.cs);
                        O::gpu_stream_sync(m.cs);
                        double sum_w = 0, sum_u = 0;
                        for (int64_t t0 = 0; t0 + 16 <= T; t0 += 16) {
                            std::vector<int32_t> u;
                            for (int64_t t = t0; t < t0 + 16; ++t) {
                                const int64_t w = m.steps_host[(size_t) (t * O::k_kStepCount + O::k_kStepWidth)];
                                sum_w += (double) w;
                                u.insert(u.end(), ids.begin() + t * m.cap, ids.begin() + t * m.cap + w);
                            }
                            std::sort(u.begin(), u.end());
                            sum_u += (double) (std::unique(u.begin(), u.end()) - u.begin());
                        }
                        std::fprintf(stderr, "architec prefill: selection overlap at %lld: 16-query tiles read %.1f%% of the "
                                             "cells one query at a time does\n", (long long) p0, sum_w > 0 ? 100.0 * sum_u / sum_w : 0.0);
                    }
                    // ARCHI_IDX_FP16_CHECK: would FP16 pooled indexer keys select the same cells? (the KV-streaming
                    // design's last question). Every query is selected again from the pooled keys and `dead` rounded
                    // to fp16 (exactly what an fp16 store reads back); the agreement with the fp32 selection is
                    // printed cumulatively after each chunk's last QSA layer. Debug: syncs per layer.
                    if (static const bool f16chk = archi::env::get("ARCHI_IDX_FP16_CHECK") != nullptr; f16chk) {
                        auto& dbg = O::f16_dbg();
                        float *&pooled16 = dbg.pooled16, *&dead16 = dbg.dead16;
                        int32_t*& ids16 = dbg.ids16;
                        double &shared = dbg.shared, &cells = dbg.cells;
                        long long &queries = dbg.queries, &same = dbg.same, &sel_queries = dbg.sel_queries;
                        const int64_t rows = st.idx_pooled_rows;
                        if (pooled16 == nullptr &&
                            (!O::gpu_alloc_device((void**) &pooled16, (size_t) rows * s.idx_dim * 4) ||
                             !O::gpu_alloc_device((void**) &dead16, (size_t) s.idx_dim * 4) ||
                             !O::gpu_alloc_device((void**) &ids16, (size_t) (m.T * m.cap) * 4))) {
                            err = "ARCHI_IDX_FP16_CHECK: no room for its buffers";
                            return false;
                        }
                        O::round_f16(st.idx_pooled, pooled16, rows * s.idx_dim, m.cs);
                        O::round_f16(st.idx_dead, dead16, s.idx_dim, m.cs);
                        for (int64_t t0 = 0; t0 < T; t0 += m.sel_batch) {
                            const int64_t nb = std::min(m.sel_batch, T - t0);
                            const int32_t* steps0 = m.steps_dev + t0 * O::k_kStepCount;
                            O::k_qsa_block_scores(pooled16, dead16, m.q_idx + t0 * 512, steps0, nb,
                                                              m.max_blocks, s, m.sel_scores, m.cs);
                            O::k_qsa_block_topk(m.sel_scores, steps0, nb, m.max_blocks, m.cap, s,
                                                            ids16 + t0 * m.cap, m.cs);
                        }
                        std::vector<int32_t> a((size_t) (T * m.cap)), b((size_t) (T * m.cap));
                        O::gpu_copy_async(a.data(), m.sel_ids, a.size() * 4, m.cs);
                        O::gpu_copy_async(b.data(), ids16, b.size() * 4, m.cs);
                        O::gpu_stream_sync(m.cs);
                        for (int64_t t = 0; t < T; ++t) {
                            const int64_t w = m.steps_host[(size_t) (t * O::k_kStepCount + O::k_kStepWidth)];
                            const int32_t *x = a.data() + t * m.cap, *y = b.data() + t * m.cap;
                            int64_t i = 0, j = 0, c = 0;
                            while (i < w && j < w) {
                                if (x[i] == y[j]) { ++c; ++i; ++j; } else if (x[i] < y[j]) ++i; else ++j;
                            }
                            ++queries;
                            same += c == w;
                            if (p0 + t + 1 > m.cap) { ++sel_queries; shared += (double) c; cells += (double) w; }
                        }
                        if (qsa_index + 1 == g.n_qsa_layers())
                            std::fprintf(stderr, "architec prefill: FP16 indexer keys: %lld of %lld selections identical; "
                                                 "where the selection is sparse, %.4f%% of cells shared (%lld queries)\n",
                                         same, queries, cells > 0 ? 100.0 * shared / cells : 100.0, sel_queries);
                    }
                    // ARCHI_QSA_DUMP=<file>: append every QSA layer's selected cells for the prompt's last
                    // ARCHI_QSA_DUMP_LAST (4096) positions - records of int32 {qsa layer, pos0, T, cap} + T*cap cells,
                    // for tools/qsa_locality.py (how local the sparse attention's reads are: the KV-streaming question)
                    if (static const char* dump = archi::env::get("ARCHI_QSA_DUMP");
                        dump != nullptr && !archi_own::q4_ephemeral::runtime_ephemeral_active()) {
                        static const long long last = archi::env::get("ARCHI_QSA_DUMP_LAST")
                                                          ? std::strtoll(archi::env::get("ARCHI_QSA_DUMP_LAST"), nullptr, 10) : 4096;
                        if (p0 + T > pos0 + n - last) {
                            std::vector<int32_t> h((size_t) (T * m.cap));
                            O::gpu_copy_async(h.data(), m.sel_ids, h.size() * 4, m.cs);
                            O::gpu_stream_sync(m.cs);
                            if (std::FILE* f = std::fopen(dump, "ab")) {
                                const int32_t hdr[4] = {(int32_t) qsa_index, (int32_t) p0, (int32_t) T, (int32_t) m.cap};
                                std::fwrite(hdr, 4, 4, f);
                                std::fwrite(h.data(), 4, h.size(), f);
                                std::fclose(f);
                            }
                        }
                    }
                    const k_QsaAttnPools pools = staged ? O::pools_of(m.stage, m.ident_table)
                                                                       : O::core_qsa_attn_pools(st);
                    pt.mark(O::kPfQsaAttn, cs);
                    // perf-review O::D-1: the whole chunk on tensor cores, one block per (query, KV head), FP32-level
                    // accuracy but not bitwise (qsa_prompt_attn.hpp). The pools it has no kernel for on this device,
                    // or ARCHI_PROMPT_ATTN_OLD=1: the decode kernel, 32 queries at a time
                    static const bool old_attn = archi::env::get("ARCHI_PROMPT_ATTN_OLD") != nullptr;
                    if (old_attn || !O::k_qsa_prompt_attn_batch(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s,
                                                                            m.attn, T, m.cs))
                        for (int64_t t0 = 0; t0 < T; t0 += m.attn_batch) {
                            const int64_t nb = std::min(m.attn_batch, T - t0);
                            O::k_qsa_decode_attn_batch(m.q + t0 * O::ZV, pools, m.sel_ids + t0 * m.cap,
                                                                   m.steps_dev + t0 * O::k_kStepCount, m.cap,
                                                                   s, m.attn_scratch, m.attn + t0 * O::ZV, nb, m.cs);
                        }
                    if (st.kv_rot || st.kv_hybrid) O::k_fwht256_inplace_cuda(m.attn, T * 16, m.cs);
                    pt.mark(O::kPfQsa, cs);
                    O::gate_attn(m.attn, m.Qf, m.attn_h, T, m.cs);
                    if (!O::native_proj(m.gemm, wo, m.attn_h, m.bo, T, v.name("attn_output.weight"), err)) return false;
                    ++qsa_index;
                } else {
                    // ======================= MoE =======================
                    const core_WeightRef *wr = O::need(v, "ffn_gate_inp.weight", err),
                                          *wgi = O::need(v, "ffn_gate_inp_shexp.weight", err),
                                          *wsg = O::need(v, "ffn_gate_shexp.weight", err),
                                          *wsu = O::need(v, "ffn_up_shexp.weight", err),
                                          *wsd = O::need(v, "ffn_down_shexp.weight", err);
                    if (!wr || !wgi || !wsg || !wsu || !wsd) return false;
                    // ArcHitecture M5-3b (ARCHI_GPU_GROUP_OWN, default 1): the grouping's histogram on the GPU and its counts
                    // alone to the host; the shared expert runs while the host waits for them (no stream_sync, no ids D2H).
                    // The workspace and event are made on first use; a failure keeps the host path for good.
                    bool use_gpu_group = O::u_gpu_group_own_on() && stream_all && !helper_ && m.g->n_expert == O::kPrefillGroupExperts;
                    if (use_gpu_group && !m.grp_tried) {
                        m.grp_tried = true;
                        if (O::gpu_alloc_device(&m.grp_scratch, O::kPrefillGroupScratchBytes) &&
                            O::gpu_event_create(&m.ev_cnt)) {
                            m.grp_blk_off = m.grp_scratch;
                            m.grp_cnt_dev = m.grp_scratch + O::kPrefillGroupBlkOffElems;
                            m.grp_off_dev = m.grp_cnt_dev + O::kPrefillGroupExperts;
                        } else {
                            if (m.grp_scratch) { O::gpu_free(m.grp_scratch); m.grp_scratch = nullptr; }
                            if (m.ev_cnt) { O::gpu_event_destroy(m.ev_cnt); m.ev_cnt = nullptr; }
                        }
                    }
                    use_gpu_group = use_gpu_group && m.grp_scratch != nullptr && m.ev_cnt != nullptr;
                    size_t pt_before_she = 0;
                    pt.mark(O::kPfRouter, cs);
                    if (!O::bf16_proj(m.gemm, wr, m.mixed_bf, m.logits, T, v.name("ffn_gate_inp.weight"), err, 0, m.mixed_bf_lo)) return false;
                    O::route(m.logits, m.ids, m.w, T, m.g->n_expert, m.cs);
                    if (use_gpu_group) {   // ArcHitecture M5-3b
                        O::prefill_group_hist_and_scan(m.cs, m.ids, T * O::K, m.grp_blk_off, m.grp_cnt_dev);
                        m.cnt_host.resize(O::kPrefillGroupExperts);
                        m.cnt_host.from_device(m.grp_cnt_dev, m.cs);
                        O::gpu_event_record(m.ev_cnt, m.cs);
                        pt_before_she = pt.n_recorded();   // the marks up to here complete with ev_cnt
                    }
                    // the shared expert and its scalar gate
                    if (!O::native_proj(m.gemm, wsg, m.mixed_h, m.sgate, T, v.name("ffn_gate_shexp.weight"), err)) return false;
                    if (!O::native_proj(m.gemm, wsu, m.mixed_h, m.sup, T, v.name("ffn_up_shexp.weight"), err)) return false;
                    O::swiglu_pair(m.sgate, m.sup, m.sh_h, T, m.cs);
                    if (!O::native_proj(m.gemm, wsd, m.sh_h, m.shared, T, v.name("ffn_down_shexp.weight"), err)) return false;
                    if (wgi->kind != core_WeightKind::Bf16InF32) { err = "prefill: shared gate is not BF16"; return false; }
                    m.gemm.bf16(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T, 1, O::N);
                    if (m.mixed_bf_lo) m.gemm.bf16(m.mixed_bf_lo, (const uint16_t*) wgi->data, m.sg, T, 1, O::N, 0, true);
                    // group the (token, k) pairs by expert on the host
                    pt.mark(O::kPfHostGroup, cs);
                    const auto t_route = Clock::now();
                    if (!use_gpu_group) {   // ArcHitecture M5-3b: the GPU grouping sends counts only
                        m.ids_host.resize((size_t) T * O::K);
                        m.ids_host.from_device(m.ids, m.cs);
                    }
                    const kcpu_ExpertLayout& lay_c = O::kcpu_expert_layout();
                    bool cpu_maybe = cpu_pool_ != nullptr && O::cpu_share_on() && !stream_all && m.src != nullptr && !m.cpu_dead &&
                                     lay_c.native && !lay_c.fmt.empty();
                    // The share's two pinned buffers are small (~50 MB) but are had mid-request, when the host may have
                    // nothing left (upstream 04dbe561, 0.1.41 report: tight RAM, chats failing).  A buffer that cannot be
                    // had ends the share for this engine - the GPU takes every expert, as with ARCHI_PREFILL_CPU_SHARE=0
                    // - instead of failing the request.
                    auto cpu_share_off = [&](const char* what) {
                        m.cpu_dead = true;
                        cpu_maybe = false;
                        std::fprintf(stderr, "prefill: the CPU share is off for this run: the host could not give %s "
                                             "(RAM is short); the GPU streams every expert\n", what);
                    };
                    bool cpu_arm = true;     // auto: this layer may share (false: the arm without)
                    int cpu_set = -1;        // auto: the wall events' set, -1 when not measured
                    bool cpu_cold = false;   // auto: one-time costs in the window (no reading)
                    // auto shares only while the layers that share cost less per non-resident expert than their
                    // neighbours that do not.  #1282 (upstream, RX 7900 GRE + 5700X3D): every share lost, auto's 0.47 by
                    // 4.5%, the host's issue time per streamed expert rising 107 -> 200 us with the CPU busy - a cost
                    // g / (c + g) cannot see, as both sides are measured with the share on.  The first eligible layers
                    // alternate, without first, until CPU_MIN_RATIOS ratios are in; then the cheaper arm, and every
                    // CPU_PROBE-th layer the other one (a prime: the probes move across the layers from one chunk to the
                    // next), so both stay measured.  Opt-in (ARCHI_PREFILL_CPU_GATE=1): the arms without the share cost
                    // more than the gate saved on XeStrata's GPUs, 1K IQ3_XXS prompts 844 -> 833 tok/s on a B70 and
                    // 296 -> 283 on an RTX 4070 (2026-10-11, four interleaved rounds).
                    static const bool cpu_gate_on = [] { const char* e = archi::env::get("ARCHI_PREFILL_CPU_GATE"); return e != nullptr && e[0] == '1'; }();
                    if (cpu_maybe && O::cpu_share_env() < 0.0 && cpu_gate_on) {
                        const ppl::CpuShareController::Arm arm = m.cpu_ctl.pick_arm(l);
                        cpu_arm = arm.share;
                        cpu_cold = arm.cold;
                        if (m.cpu_wall[0] == nullptr)
                            for (gpu_Event*& e : m.cpu_wall)
                                if (!O::gpu_event_create(&e, true)) {
                                    err = "prefill: CPU share events";
                                    return false;
                                }
                        cpu_set = arm.set;
                        O::gpu_event_record(m.cpu_wall[(size_t) 2 * cpu_set], m.cs);
                    }
                    if (cpu_maybe && cpu_arm) {   // the MoE input, for the CPU's experts
                        const size_t want = (size_t) T * O::N;
                        if (m.cpu_x_n < want) {
                            cpu_cold = true;
                            if (m.cpu_x) O::gpu_free(m.cpu_x);
                            m.cpu_x = nullptr;
                            m.cpu_x_n = 0;
                            if (!O::gpu_alloc_host(&m.cpu_x, want * sizeof(float))) {
                                m.cpu_x = nullptr;
                                cpu_share_off("the activation buffer");
                            } else {
                                m.cpu_x_n = want;
                            }
                        }
                    }
                    if (use_gpu_group) O::gpu_event_sync(m.ev_cnt);   // ArcHitecture M5-3b: the counts only, not the stream
                    else O::gpu_stream_sync(m.cs);
                    host_route_ms += O::ms_since(t_route);
                    const auto t_fold = Clock::now();
                    if (use_gpu_group) pt.fold_upto(pt_before_she);   // ArcHitecture M5-3b: the shared expert's marks are still queued
                    else pt.fold();
                    host_fold_ms += O::ms_since(t_fold);
                    const auto t_group = Clock::now();
                    if (m.cpu_ctl.cpu_pend) {   // auto: the last CPU-sharing layer's GPU time is final now
                        m.cpu_ctl.cpu_pend = false;
                        float g_ms = 0;
                        if (O::gpu_event_elapsed_ms(&g_ms, m.cpu_ev[0], m.cpu_ev[1])) m.cpu_ctl.on_gpu_time(g_ms);
                    }
                    if (cpu_maybe) {   // the rows buffer, once, at its largest (an expert takes at most MAXT tokens' rows)
                        const size_t cap = (size_t) std::min<int64_t>(T * O::K, (int64_t) O::kcpu_MAXT * m.g->n_expert) * O::N;
                        if (m.cpu_rows_n < cap) {
                            cpu_cold = true;
                            if (m.cpu_rows) O::gpu_free(m.cpu_rows);
                            m.cpu_rows = nullptr;
                            m.cpu_rows_n = 0;
                            if (!O::gpu_alloc_host(&m.cpu_rows, cap * sizeof(float))) {
                                m.cpu_rows = nullptr;
                                cpu_share_off("the rows buffer");
                            } else {
                                m.cpu_rows_n = cap;
                            }
                        }
                    }
                    if (m.cpu_ctl.pend_wall) {   // the last eligible layer's wall, and its ratio to the one before it
                        float w_ms = 0;
                        if (O::gpu_event_elapsed_ms(&w_ms, m.cpu_wall[(size_t) 2 * m.cpu_ctl.pend_set], m.cpu_wall[(size_t) 2 * m.cpu_ctl.pend_set + 1])) {
                            const double w = m.cpu_ctl.on_wall(w_ms);
                            // debug: ARCHI_DBG_CPU_GATE=1 prints each reading and what the next layers do
                            if (static const bool dbg = archi::env::get("ARCHI_DBG_CPU_GATE") != nullptr; dbg)
                                std::fprintf(stderr, "cpu gate: layer %d %s, %lld non-resident, %.2f ms (%.4f a expert) -> %s\n",
                                             m.cpu_ctl.pend_l, m.cpu_ctl.pend_wall == 2 ? "shared" : "not shared",
                                             (long long) m.cpu_ctl.pend_wall_n, w_ms, w, m.cpu_ctl.cpu_gate ? "share" : "do not share");
                        }
                        m.cpu_ctl.clear_wall();
                    }
                    if (use_gpu_group) {   // ArcHitecture M5-3b: the counts the GPU made (ids outside 0..511 are not counted)
                        m.cnt.assign(m.cnt_host.data(), m.cnt_host.data() + m.g->n_expert);
                        int64_t tot = 0;
                        for (int32_t e = 0; e < m.g->n_expert; ++e) tot += m.cnt[(size_t) e];
                        if (tot != T * O::K) { err = "prefill: routed id out of range"; return false; }
                    } else {
                    std::fill(m.cnt.begin(), m.cnt.end(), 0);
                    for (int64_t i = 0; i < T * O::K; ++i) {
                        const int32_t e = m.ids_host[(size_t) i];
                        if (e < 0 || e >= m.g->n_expert) { err = "prefill: routed id out of range"; return false; }
                        ++m.cnt[(size_t) e];
                    }
                    }
                    if (stats_.routed.empty()) stats_.routed.assign((size_t) (m.g->n_layers * m.g->n_expert), 0);
                    stats_.routed_k = O::K;
                    for (int32_t e = 0; e < m.g->n_expert; ++e)
                        stats_.routed[(size_t) (l * m.g->n_expert + e)] += m.cnt[(size_t) e];
                    const kcpu_ExpertLayout& lay = O::kcpu_expert_layout();
                    int64_t routed = 0;   // the experts this layer routes to: a chunk's layer takes MMQ by their mean rows
                    for (int32_t e = 0; e < m.g->n_expert; ++e) routed += m.cnt[(size_t) e] > 0;
                    const int64_t below = O::u_mmq_plan().int8_below;
                    const bool use_mmq = !archi_own::cvec_tap_q4::tap_mode_active() &&
                                         O::u_mmq_plan().any && O::u_mmq_plan().layer[(size_t) l] &&
                                         (below == INT64_MAX || T * O::K < below * std::max<int64_t>(routed, 1));
                    // set_helper: the experts the helper GPU computes this layer, the ones it holds that this GPU
                    // would stream and at most max_rows tokens O::route to (their rows last, after the CPU's)
                    // the experts resident in the cache this layer, for the planner (null: no cache)
                    std::vector<char> res_mask;
                    if (m.host_res && m.cache) {
                        res_mask.resize((size_t) m.g->n_expert);
                        for (int32_t e = 0; e < m.g->n_expert; ++e)
                            res_mask[(size_t) e] = m.host_res[(size_t) l * m.g->n_expert + e] >= 0;
                    }
                    const char* resident = res_mask.empty() ? nullptr : res_mask.data();
                    ppl::PrefillMoeGroupPlanner::Helper help_sel;
                    if (helper_ && !stream_all && lay_c.native) {
                        HelperShare& hs = *helper_;
                        help_sel = ppl::PrefillMoeGroupPlanner::select_helper(m.cnt.data(), resident, (int32_t) m.g->n_expert, hs.max_rows,
                                                                         hs.cap, [&](int32_t e) { return hs.h->holds(l, e); });
                    }
                    const std::vector<char>& on_help = help_sel.on;
                    const int64_t rows_help = help_sel.rows, n_help = help_sel.n;
                    auto helped = [&](int32_t e) { return !on_help.empty() && on_help[(size_t) e]; };
                    // set_cpu_pool: the experts the CPU computes this layer (their rows after the GPU's, before the
                    // helper's: [rows_gpu, rows_gpu + rows_cpu))
                    ppl::PrefillMoeGroupPlanner::Cpu cpu_sel;   // their rows' tokens, blobs (taken here: the CPU thread calls no ExpertSource)
                    int64_t n_stream = 0;
                    if (cpu_maybe) {
                        // a blob the CPU reads from RAM: page-locked, or any other that is not assembled into a
                        // short-lived buffer (the arena's unpinned part, the mapped files' pages; upstream 92bce20e)
                        const auto cc = ppl::PrefillMoeGroupPlanner::cpu_candidates(
                            m.cnt.data(), resident, on_help, (int32_t) m.g->n_expert, (int32_t) O::kcpu_MAXT,
                            [&](int32_t e) { return m.src->pinned(l, e) || !m.src->transient(l, e); });
                        n_stream = cc.n_stream;
                        const double share = m.cpu_ctl.share_for(O::cpu_share_env(), cpu_arm);
                        const size_t take = ppl::PrefillMoeGroupPlanner::cpu_take(cc, share);
                        // the MoE input for the CPU's experts, only when it takes some (a layer whose experts all have
                        // more rows than the CPU takes, MAXT, copied the whole input for nothing: 323 MB at 32K tokens)
                        if (take > 0 && (!O::gpu_copy_async(m.cpu_x, m.mixed, (size_t) T * O::N * sizeof(float), m.cs) ||
                                         !O::gpu_stream_sync(m.cs))) {
                            err = std::string("prefill: the CPU share's input: ") + O::gpu_last_error();
                            return false;
                        }
                        // an expert without a blob stays on the GPU
                        cpu_sel = ppl::PrefillMoeGroupPlanner::cpu_pick(cc, take, (int32_t) m.g->n_expert,
                                                                         [&](int32_t e) { return m.src->blob(l, e); });
                    }
                    const std::vector<char>& on_cpu = cpu_sel.on;
                    const std::vector<const uint8_t*>& cpu_blob = cpu_sel.blob;
                    const int64_t rows_cpu = cpu_sel.rows, n_cpu = cpu_sel.n;
                    // The experts, in id order: resident ones from VRAM, the others through the staging ring.  F8:
                    // first, out of that order, the resident experts of at most kIqGemmTileRows rows, whose products
                    // iq_gemm_grouped_f16 takes straight from their GGUF blocks in the cache (dequantized in local
                    // memory to the same FP16 values: the same bits as dequantizing and multiplying, without writing
                    // 9.4 MiB an expert; more rows than one work-group's would decode the weights again per group).
                    // The rows are laid out in this order, so the others' groups stay contiguous.
                    // ARCHI_PREFILL_FUSED=0: every expert dequantized.
                    static const bool fused_on = [] {
                        const char* v = archi::env::get("ARCHI_PREFILL_FUSED");
                        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
                    }();
                    const kcpu_NativeFmt* ffmt = lay.native ? &lay.fmt[(size_t) l] : nullptr;
                    const bool fuse_res = fused_on && !use_mmq && ffmt != nullptr && m.host_res && m.cache &&
                                          O::k_xmx_available(k_XmxType::f16) &&
                                          ffmt->up_off == (size_t) ffmt->n_ff * ffmt->gu_row &&
                                          O::k_iq_gemm_grouped_ok(ffmt->gu_type, 2 * ffmt->n_ff, ffmt->n_embd) &&
                                          O::k_iq_gemm_grouped_ok(ffmt->d_type, ffmt->n_embd, ffmt->n_ff);
                    auto fusable = [&](int32_t e) {
                        return fuse_res && m.cnt[(size_t) e] <= O::k_kIqGemmTileRows && resident[e];   // (fuse_res: a cache)
                    };
                    // upstream 62fc7c8a (ARCHI_MMQ_GROUP_SORT): an MMQ group's launch covers its largest expert's
                    // rows (max_rows), so a layer whose GPU experts are all resident takes them in falling row count:
                    // the groups' padding shrinks.  XeStrata's int8 products give each row the same bits whatever its
                    // group-mates (no stream-k split), so the order changes no answer.  The streamed walk reads its
                    // entries in id order: only a layer with nothing streamed.  ARCHI_MMQ_GROUP_SORT=0: id order.
                    static const bool group_sort = [] {
                        const char* v = archi::env::get("ARCHI_MMQ_GROUP_SORT");
                        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
                    }();
                    // the GPU's experts in launch order (fusable first), the rows' offsets (GPU, CPU's block, helper's last)
                    const ppl::PrefillMoeGroupPlanner::Order ord = ppl::PrefillMoeGroupPlanner::gpu_order(
                        m.cnt.data(), on_cpu, on_help, (int32_t) m.g->n_expert, fusable, group_sort && use_mmq, (size_t) O::MMQ_GROUP, resident);
                    const std::vector<int32_t>& order = ord.order;
                    const size_t nf = ord.nf;
                    ppl::PrefillMoeGroupPlanner::row_offsets(m.cnt.data(), order, on_cpu, on_help, (int32_t) m.g->n_expert, m.off);
                    const int64_t rows_gpu = T * O::K - rows_cpu - rows_help;
                    if (use_gpu_group) {
                        // ArcHitecture M5-3b: slot / src on the device, the host loop's bits (an expert's offset from `off`)
                        pt.mark(O::kPfGather, cs);   // the scatter counts as gather (own, PRE_LB)
                        m.off_host.resize(O::kPrefillGroupExperts);
                        std::memcpy(m.off_host.data(), m.off.data(), (size_t) m.g->n_expert * sizeof(int32_t));
                        m.off_host.to_device(m.grp_off_dev, m.cs);
                        O::prefill_group_scatter_slots(m.cs, m.ids, T, (int) O::K, m.grp_blk_off,
                                                       m.grp_off_dev, m.slot_dev, m.src_dev);
                    } else {
                    ppl::PrefillMoeGroupPlanner::slots_and_sources(m.ids_host, T, O::K, m.off, (int32_t) m.g->n_expert, m.slot_host, m.src_host);
                    m.slot_host.to_device(m.slot_dev, m.cs);
                    m.src_host.to_device(m.src_dev, m.cs);
                    }
                    // set_helper: its rows' tokens gathered here and copied to the shared host rows (the host waits
                    // for them: the helper's stream cannot wait on this GPU's), then its products, queued on its own
                    // stream; the results come back at the combine
                    if (rows_help > 0) {
                        HelperShare& hs = *helper_;
                        const auto& hf = lay.fmt[(size_t) l];
                        const int64_t r0 = rows_gpu + rows_cpu;
                        if (hs.tok_of.size() < (size_t) T) hs.tok_of.resize((size_t) T);
                        hs.toks.clear();
                        int32_t* src = hs.h_meta;
                        int32_t* bounds = hs.h_meta + hs.cap;
                        int64_t ne = 0, maxr = 0;
                        for (int32_t e = 0; e < m.g->n_expert; ++e) {
                            if (!helped(e)) continue;
                            bounds[ne] = m.off[(size_t) e] - (int32_t) r0;
                            hs.h_wtab[ne++] = hs.h->blob_on_device(l, e);
                            maxr = std::max<int64_t>(maxr, m.cnt[(size_t) e]);
                        }
                        bounds[ne] = (int32_t) rows_help;
                        for (int64_t p = 0; p < rows_help; ++p) {
                            const int32_t t = m.src_host[(size_t) (r0 + p)];
                            if (hs.tok_of[(size_t) t] < 0) {
                                hs.tok_of[(size_t) t] = (int32_t) hs.toks.size();
                                hs.toks.push_back(t);
                            }
                            src[p] = hs.tok_of[(size_t) t];
                        }
                        for (const int32_t t : hs.toks) hs.tok_of[(size_t) t] = -1;
                        const int64_t U = (int64_t) hs.toks.size();
                        if (!O::gpu_copy_async(hs.tok_dev, hs.toks.data(), (size_t) U * sizeof(int32_t), m.cs)) {
                            err = std::string("prefill: the helper's tokens: ") + O::gpu_last_error();
                            return false;
                        }
                        O::gather_rows(m.mixed, hs.tok_dev, hs.xg, U, O::N, m.cs);
                        if (!O::gpu_copy_async(hs.x_ex, hs.xg, (size_t) U * O::N * sizeof(float), m.cs) ||
                            !O::gpu_stream_sync(m.cs)) {
                            err = std::string("prefill: the helper's rows: ") + O::gpu_last_error();
                            return false;
                        }
                        try {
                            const core_OnDevice on(hs.dev);
                            const gpu_Stream q = hs.s;
                            int32_t* d_src = hs.meta;
                            int32_t* d_bounds = hs.meta + hs.cap;
                            const int32_t* d_ident = hs.meta + 2 * hs.cap + 1;
                            const bool up_mixed = O::kcpu_native_mixed_gu(hf);
                            const int up_type = up_mixed ? hf.up_type : hf.gu_type;
                            const bool up_xq2 = O::k_iq_mmq_type_dup(up_type) != O::k_iq_mmq_type_dup(hf.gu_type);
                            if (!O::gpu_copy_async(hs.x, hs.x_ex, (size_t) U * O::N * sizeof(float), q) ||
                                !O::gpu_copy_async(d_src, src, (size_t) rows_help * sizeof(int32_t), q) ||
                                !O::gpu_copy_async(d_bounds, bounds, (size_t) (ne + 1) * sizeof(int32_t), q) ||
                                (hs.live == false && !O::gpu_copy_async(const_cast<int32_t*>(d_ident), hs.h_meta + 2 * hs.cap + 1,
                                                                              (size_t) hs.cap * sizeof(int32_t), q)) ||
                                !O::gpu_copy_async(static_cast<void*>(hs.wtab), static_cast<const void*>(hs.h_wtab),
                                                         (size_t) ne * sizeof(void*), q)) {
                                err = std::string("prefill: the helper's tables: ") + O::gpu_last_error();
                                return false;
                            }
                            O::mmq_quantize(hs.x, d_src, hs.xq, hf.gu_type, O::N, O::N, rows_help, q);
                            if (up_mixed && up_xq2) O::mmq_quantize(hs.x, d_src, hs.xq2, up_type, O::N, O::N, rows_help, q);
                            const int64_t ff = hf.n_ff;
                            mmq_Product gu;
                            gu.type = hf.gu_type; gu.w_rows = 2 * ff; gu.w_cols = O::N; gu.n = (int) ne; gu.xq = hs.xq;
                            gu.bounds = d_bounds; gu.ids = d_ident; gu.total_rows = rows_help; gu.max_rows = maxr;
                            gu.rows = rows_help; gu.dst = hs.gu; gu.ld_dst = 2 * ff; gu.wtab = hs.wtab; gu.woff = 0;
                            if (up_mixed) {   // the gate rows, then the up rows in their own type
                                gu.w_rows = ff;
                                hs.ctx->run(gu, q);
                                gu.type = up_type; gu.xq = up_xq2 ? hs.xq2 : hs.xq; gu.dst = hs.gu + ff; gu.woff = hf.up_off;
                            }
                            hs.ctx->run(gu, q);
                            O::mmq_swiglu(hs.gu, hs.hh, rows_help, ff, /*interleaved=*/false, q);
                            O::mmq_quantize(hs.hh, nullptr, hs.hq, hf.d_type, ff, ff, rows_help, q);
                            mmq_Product dn;
                            dn.type = hf.d_type; dn.w_rows = O::N; dn.w_cols = ff; dn.n = (int) ne; dn.xq = hs.hq;
                            dn.bounds = d_bounds; dn.ids = d_ident; dn.total_rows = rows_help; dn.max_rows = maxr;
                            dn.rows = rows_help; dn.dst = hs.d; dn.ld_dst = O::N; dn.wtab = hs.wtab; dn.woff = hf.down_off;
                            hs.ctx->run(dn, q);
                            if (!O::gpu_copy_async(hs.d_ex, hs.d, (size_t) rows_help * O::N * sizeof(float), q)) {
                                err = std::string("prefill: the helper's results: ") + O::gpu_last_error();
                                return false;
                            }
                        } catch (const std::exception& e) {
                            err = std::string("prefill: the helper GPU: ") + e.what();
                            return false;
                        }
                        hs.live = true;
                        hs.rows = rows_help;
                    }
                    // set_cpu_pool: the CPU's experts on a thread while this one streams and runs the GPU's; their
                    // unweighted rows land in Dm's row order, so the combine weights them as any other row.  The
                    // blobs are taken here: the thread calls no ExpertSource (upstream 667f2eca)
                    std::future<bool> cpu_fut;
                    double cpu_ms = 0;
                    if (rows_cpu > 0) {
                        // (the rows buffer was had at its largest after the routing sync)
                        const kcpu_NativeFmt& cf = lay.fmt[(size_t) l];
                        m.cpu_jobs.clear();
                        for (int32_t e = 0; e < m.g->n_expert; ++e) {
                            if (!on_cpu[(size_t) e]) continue;
                            kcpu_ExpertJobMulti j;
                            j.blob = cpu_blob[(size_t) e];
                            j.nt = m.cnt[(size_t) e];
                            for (int r = 0; r < j.nt; ++r)   // the activations are set on the thread
                                j.out[r] = m.cpu_rows + (size_t) ((int64_t) m.off[(size_t) e] + r - rows_gpu) * O::N;
                            m.cpu_jobs.push_back(j);
                        }
                        if (O::cpu_share_env() < 0.0) {
                            if (m.cpu_ev[0] == nullptr &&
                                (!O::gpu_event_create(&m.cpu_ev[0], true) || !O::gpu_event_create(&m.cpu_ev[1], true))) {
                                err = "prefill: CPU share events";
                                return false;
                            }
                            O::gpu_event_record(m.cpu_ev[0], m.cs);
                        }
                        cpu_fut = std::async(std::launch::async, [&m, &cf, &cpu_ms, T, rows_gpu, rows_cpu, pool = cpu_pool_]() -> bool {
                            const auto t0 = std::chrono::steady_clock::now();
                            if (m.cpu_nact.size() < (size_t) T) m.cpu_nact.resize((size_t) T);
                            std::vector<char> need((size_t) T, 0);   // the tokens the CPU's experts read
                            for (int64_t p = rows_gpu; p < rows_gpu + rows_cpu; ++p) need[(size_t) m.src_host[(size_t) p]] = 1;
                            for (int64_t t = 0; t < T; ++t) {
                                if (!need[(size_t) t]) continue;
                                O::kcpu_native_quant_act(cf, m.cpu_x + (size_t) t * O::N, m.cpu_nact[(size_t) t].bytes);
                            }
                            for (auto& j : m.cpu_jobs)
                                for (int r = 0; r < j.nt; ++r) {
                                    const int64_t p = rows_gpu + (int64_t) (j.out[r] - m.cpu_rows) / O::N;
                                    const int64_t tok = m.src_host[(size_t) p];
                                    j.nact[r] = m.cpu_nact[(size_t) tok].bytes;
                                }
                            pool->run_split_multi_native(cf, m.cpu_jobs.data(), (int) m.cpu_jobs.size());
                            cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                            return true;
                        });
                    }
                    struct CpuJoin {   // an early return waits for the thread (it reads this layer's tables)
                        std::future<bool>& f;
                        ~CpuJoin() { if (f.valid()) f.wait(); }
                    } cpu_join{cpu_fut};
                    const int mmq_gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42;
                    const int mmq_dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
                    // APR (prism.hadamard): folded gate/up take H (s * x), folded down H (s * h), on the FP16 path
                    // (O::u_mmq_plan gives such a layer no int8 products); the CPU's rows rotate in native_quant_act
                    const bool had_gu = lay.native && lay.fmt[(size_t) l].had_gu;
                    const bool had_d = lay.native && lay.fmt[(size_t) l].had_d;
                    const int had_block = lay.native ? lay.fmt[(size_t) l].had_block : 0;
                    const float* had_sx = had_gu ? O::k_hadamard_device_signs(lay.fmt[(size_t) l].gu_signs,
                                                                                          (int) lay.fmt[(size_t) l].n_embd)
                                                 : nullptr;
                    // the sign vectors at the layout's widths (upstream dd32704d4), this device's copies made once
                    const float* had_sh = had_d ? O::k_hadamard_device_signs(lay.fmt[(size_t) l].d_signs,
                                                                                         (int) lay.fmt[(size_t) l].n_ff)
                                                : nullptr;
                    const size_t mmq_gub = use_mmq ? O::mmq_matrix_bytes(mmq_gt, 1024, O::N) : 0;
                    const size_t mmq_db = use_mmq ? O::mmq_matrix_bytes(mmq_dt, O::N, 512) : 0;
                    host_group_ms += O::ms_since(t_group);
                    if (!use_gpu_group) pt.mark(O::kPfGather, cs);   // ArcHitecture M5-3b: already marked before the GPU scatter
                    if (use_mmq) {
                        // step 2b: the layer's activations as q8_1 rows in expert order, straight from `mixed`
                        O::mmq_quantize_scatter(m.mixed, m.slot_dev, m.src_dev, m.Xq, mmq_gt, O::N, O::N, T, (int) O::K, m.cs);
                        // each group's rows: absolute bounds (gate/up reads the layer's rows), relative ones (down
                        // reads the group's own quantized H)
                        // the groups: up to O::MMQ_GROUP experts in `order`, ended early when the rows would pass the
                        // group scratch's cap (O::u_mmq_group_rows_cap)
const int64_t cap = O::u_mmq_group_rows_cap(T);
                        ppl::PrefillMoeGroupPlanner::MmqGroups mg = ppl::PrefillMoeGroupPlanner::mmq_groups(
                            m.cnt.data(), order, m.off, rows_gpu, cap, (size_t) O::MMQ_GROUP, T, O::K, m.bounds_host, m.ids_rel_host);
                        m.grp_start = std::move(mg.start);
                        m.grp_of = std::move(mg.of);
                        m.grp_pos = std::move(mg.pos);
                        m.bounds_host.to_device(m.bounds_dev, m.cs);
                        m.ids_rel_host.to_device(m.ids_rel, m.cs);
                    } else {
                        O::gather_rows16(m.mixed_h, m.src_dev, m.Xs, T * O::K, O::N, m.cs);
                        // APR: Hadamard-folded gate/up take H (s * x); Xs is this layer's own gathered copy (rotated in
                        // FP16 storage, in float arithmetic)
                        if (had_gu) O::k_hadamard_rows_f16(m.Xs, T * O::K, O::N, had_block, had_sx, m.cs);
                        // the grouped products' row bounds, `order`'s first rows and the total
                        ppl::PrefillMoeGroupPlanner::fp16_bounds(order, m.off, rows_gpu, m.xb_host);
                        m.xb_host.to_device(m.xb_dev, m.cs);
                        // F8: the fusable resident experts, kIqGemmGroup a launch
                        std::vector<const void*> fgu, fd;
                        for (size_t j0 = 0; j0 < nf; j0 += (size_t) O::k_kIqGemmGroup) {
                            const size_t j1 = std::min(nf, j0 + (size_t) O::k_kIqGemmGroup);
                            fgu.clear();
                            fd.clear();
                            int64_t maxr = 0;
                            for (size_t j = j0; j < j1; ++j) {
                                const int32_t e = order[j];
                                const uint8_t* b = m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e]);
                                fgu.push_back(b);
                                fd.push_back(b + ffmt->down_off);
                                maxr = std::max<int64_t>(maxr, m.cnt[(size_t) e]);
                            }
                            const int G = (int) (j1 - j0);
                            const int64_t r0 = m.xb_host[j0], nr = m.xb_host[j1] - r0;
                            pt.mark(O::kPfGemmGU, cs);
                            O::k_iq_gemm_grouped_f16(ffmt->gu_type, m.Xs, fgu.data(), ffmt->n_ff, m.GU, 1024,
                                                                 m.xb_dev + j0, G, maxr, 1024, O::N, m.cs);
                            O::swiglu_interleaved(m.GU + r0 * 1024, m.Hh + r0 * 512, nr, m.cs);
                            if (had_d) O::k_hadamard_rows_f16(m.Hh + r0 * 512, nr, 512, had_block, had_sh, m.cs);
                            pt.mark(O::kPfGemmD, cs);
                            O::k_iq_gemm_grouped_f16(ffmt->d_type, m.Hh, fd.data(), 0, m.Dm, O::N,
                                                                 m.xb_dev + j0, G, maxr, O::N, 512, m.cs);
                            stats_.experts_resident += G;
                        }
                    }
                    // Stage ahead: the copy stream moves blobs host -> device while the compute stream works.
                    int stage_next = 0;
                    std::vector<int> stage_of(order.size(), -1);
                    // the unpinned ones are copied to pinned buffers by the stager's threads, in this order
                    std::vector<int> job_of(order.size(), -1);
                    if (!stream_all) {
                        std::vector<typename Stager::Job> js;
                        for (size_t j = 0; j < order.size(); ++j) {
                            const int32_t e = order[j];
                            if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                            const bool tr = m.src->transient(l, e);   // copied by the source (never pinned)
                            if (!tr && m.src->pinned(l, e)) continue;
                            const uint8_t* b = tr ? nullptr : m.src->blob(l, e);
                            if (!tr && !b) { err = "prefill: expert source has no blob"; return false; }
                            job_of[j] = (int) js.size();
                            js.push_back({b, (size_t) lay.blob_bytes(l), tr ? m.src : nullptr, (int32_t) l, e});
                        }
                        m.stager->start(std::move(js));
                    }
                    StagerDone stager_done{stream_all ? nullptr : m.stager.get()};
                    // MMQ in place (O::MMQ_RING): expert j's blob in ring slot j % O::MMQ_RING, its group's slots released
                    // together; else the O::STAGE ring, a slot at a time
                    const bool mmq_direct = use_mmq && m.mring != nullptr;
                    auto slot_ptr = [&](int sl) { return mmq_direct ? m.mring + (size_t) sl * O::MMQ_SLOT() : m.stage_dev[sl]; };
                    // O::u_mmq_tab_on: the products' pointer tables, a resident expert's entries in its cache slot (`direct`,
                    // when 16-byte aligned) and every other one's where it is copied (its ring slot, or its group buffer)
                    const bool mtab = use_mmq && O::u_mmq_tab_on() && m.tab_dev != nullptr && m.host_res && m.cache;
                    std::vector<char> direct(mtab ? order.size() : 0, 0);
                    if (mtab) {
                        const auto& f = lay.fmt[(size_t) l];
                        const size_t n = order.size();
                        m.tab_host.resize(4 * n);
                        auto put = [&](size_t i, const uint8_t* p) {
                            std::memcpy(m.tab_host.data() + 2 * i, static_cast<const void*>(&p), sizeof p);
                        };
                        for (size_t j = 0; j < n; ++j) {
                            const int32_t s = m.host_res[(size_t) l * m.g->n_expert + order[j]];
                            const uint8_t* gu = s >= 0 ? m.cache->device_slot(s) : nullptr;
                            const uint8_t* dn = nullptr;
                            direct[j] = (char) (gu != nullptr && ((uintptr_t) gu | f.down_off) % 16 == 0);
                            if (direct[j]) {
                                dn = gu + f.down_off;
                            } else if (mmq_direct) {
                                gu = slot_ptr((int) (j % O::MMQ_RING));
                                dn = gu + f.down_off;
                            } else {
                                gu = m.grp_gu + (size_t) m.grp_pos[j] * mmq_gub;
                                dn = m.grp_d + (size_t) m.grp_pos[j] * mmq_db;
                            }
                            put(j, gu);
                            put(n + j, dn);
                        }
                        m.tab_host.to_device(m.tab_dev, m.cs);
                    }
                    auto stage_one = [&](size_t j) -> bool {
                        const int32_t e = order[j];
                        const bool resident = m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0;
                        if (resident) return true;
                        int sl = (int) (j % O::MMQ_RING);
                        if (!mmq_direct) {
                            sl = stage_next;
                            stage_next = (stage_next + 1) % O::STAGE;
                        }
                        const int par = (int) (j / O::MMQ_GROUP % 2);
                        auto wait_slot = [&] {
                            if (mmq_direct) {
                                if (m.mgrp_live[par]) O::gpu_stream_wait_event(m.copy, m.mgrp_used[par]);
                            } else if (m.stage_live[sl]) {
                                O::gpu_stream_wait_event(m.copy, m.used[m.used_of[sl]]);
                            }
                        };
                        const auto th = Clock::now();
                        const bool tr = m.src->transient(l, e);
                        const uint8_t* b = tr ? nullptr : m.src->blob(l, e);
                        if (!tr && !b) { err = "prefill: expert source has no blob"; return false; }
                        if (!tr && m.src->pinned(l, e)) {
                            // DMA straight from the page-locked arena: the copy stream only waits for the slot
                            wait_slot();
                            O::gpu_copy_async(slot_ptr(sl), b, (size_t) lay.blob_bytes(l), m.copy);
                            ++stats_.experts_dma;
                        } else {
                            // copied to a pinned buffer by the stager (waits only if it is behind), then DMA
                            const uint8_t* hb = m.stager->wait(job_of[j]);
                            if (m.stager->failed.exchange(false)) { err = "prefill: the expert source could not copy a blob"; return false; }
                            wait_slot();
                            O::gpu_copy_async(slot_ptr(sl), hb, (size_t) lay.blob_bytes(l), m.copy);
                            m.stager->issued_one(job_of[j], m.copy);
                        }
                        O::gpu_event_record(m.copied[sl], m.copy);
                        if (!mmq_direct) m.stage_live[sl] = true;
                        stage_of[j] = sl;
                        stats_.ms_experts_host += O::ms_since(th);
                        ++stats_.experts_streamed;
                        return true;
                    };
                    // The streamed walk gathers an MMQ group in one launch, after one wait on its last streamed copy
                    // (the copy queue is in order), and releases its ring slots with one event (upstream b3096357,
                    // e8de49eb): a wait, a gather and a mark an expert were three submissions each, and the RTX 4070's
                    // copy engine stood idle behind them.  Its slots go back to the issuer only then; a skipped ring
                    // entry first flushes the open group (`flush`), so at most a group's entries are held back.
                    // ARCHI_PREFILL_GROUP_GATHER=0: one wait, gather and mark an expert.
                    static const bool group_env = [] {
                        const char* v = archi::env::get("ARCHI_PREFILL_GROUP_GATHER");
                        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
                    }();
                    const bool group_gather = group_env && stream_all && use_mmq && !mmq_direct;
                    mmq_GatherGroup gg;
                    int gg_slots[O::MMQ_GROUP];
                    int gg_nslots = 0;            // ring slots gathered by the next flush
                    size_t gg_consumed = consumed;   // what the issuer may have back after the next flush
                    auto flush = [&]() {
                        if (gg.n > gg.first) {
                            const auto& f = lay.fmt[(size_t) l];
                            if (gg_nslots > 0) {
                                pt.mark(O::kPfWaitCopy, cs);
                                O::gpu_stream_wait_event(m.cs, m.copied[gg_slots[gg_nslots - 1]]);
                                pt.mark(O::kPfDequant, cs);
                            }
                            if (!O::mmq_gather_native_group(gg, f.up_off, mmq_gub / 2, f.down_off, mmq_db, m.grp_gu, mmq_gub,
                                                          m.grp_d, mmq_db, m.cs)) {
                                for (int i = gg.first; i < gg.n; ++i) {   // not 16-byte aligned: one at a time
                                    const uint8_t* b = gg.blob[i];
                                    if (b == nullptr) continue;   // read in its cache slot (O::u_mmq_tab_on)
                                    O::mmq_gather_native(b, b + f.up_off, mmq_gub / 2, b + f.down_off, mmq_db,
                                                       m.grp_gu + i * mmq_gub, m.grp_d + i * mmq_db, m.cs);
                                }
                            }
                            if (gg_nslots > 0) {
                                const int rel = gg_slots[gg_nslots - 1];
                                O::gpu_event_record(m.used[rel], m.cs);
                                for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel;
                            }
                            gg_nslots = 0;
                            gg.first = gg.n;
                        }
                        if (gg_consumed > consumed) {
                            consumed = gg_consumed;
                            give_back(consumed);
                        }
                    };
                    // the MMQ group's last streamed copy into its ring slot (the copy queue is in order): the products
                    // wait for it once, not each copy for its own (upstream 653f0113's grouped staged walk); -1: none yet
                    int grp_last_copy = -1;
                    int64_t grp_rows_last = 0;   // the rows of the last int8 group (GU and H hold that group's)
                    // ArcHitecture P23-2d / P31-1: ARCHI_PF_DQ_GROUP (default 1 since P31; 0 = the per-expert path; read once).  The FP16 native path's per-expert
                    // wait / launch / slot release was host-issue bound (P23-2c: ~118 us host vs ~23 us kernel).  In this
                    // mode compute() only RECORDS an expert's blob pointer and ring slot; `dq_flush` then waits once on the
                    // group's last copy (the copy queue is in order), expands the gathered experts in ONE launch
                    // (own::pf::dequant_experts_f16_group, bit-identical per slot) into the slots the per-expert path wrote,
                    // releases the ring slots with one event and gives them back to the issuer.  Streamed walk only.
                    // The pointer array (host USM, n_expert entries, a cursor a layer) is rewritten only after the next
                    // layer's stream_sync (the routing readback), when the launches that read it are done.
                    // DEADLOCK: the gathered entries' ring slots are held until the flush, so `consumed` does not move; entry
                    // k can be issued only while k < consumed + ring.  Before waiting for an entry with k >= consumed + ring
                    // the open group is flushed early (the launch of what is gathered, the GEMMs still wait for the full
                    // group), and a skipped (not routed) entry flushes too, because consumed must advance in order.
                    static const bool dqg_env = O::hcf_env_flag("ARCHI_PF_DQ_GROUP", true);
                    static const int dqg_var = [] {
                        const char* v = archi::env::get("ARCHI_PF_DQ_GROUP_VAR");
                        const long x = v ? std::strtol(v, nullptr, 10) : 1;   // P31-1: default variant 1 (P23-2d B1)
                        return (int) (x == 0 ? 0 : 1);
                    }();
                    static const bool dqg_check = O::hcf_env_flag("ARCHI_PF_DQ_GROUP_CHECK", false);   // P31-1
                    // P31-1b: DQG_CHECK lines per layer (cap 32 = two groups a layer; the token chunks of a layer each run the
                    // check, so a process-wide cap was used up by the first layers, AD-383)
                    static std::atomic<int> dqg_check_lines[256] = {};
                    std::atomic<bool>& dqg_check_said = O::once_flag(3);
                    if (dqg_check && !dqg_check_said.exchange(true)) {   // the layers and their (gu, down) types the check must reach
                        std::string fl;
                        for (const auto& f : lay.fmt) fl += (fl.empty() ? "" : ",") + std::to_string(f.gu_type) + "/" + std::to_string(f.d_type);
                        std::fprintf(stderr, "DQG_CHECK_LAYERS n=%d cap=32 fmt=%s\n", (int) lay.fmt.size(), fl.c_str());
                    }
                    static const bool dq_fused_g = [] {
                        const char* v = archi::env::get("ARCHI_PF_DQ_FUSED");
                        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
                    }();
                    bool dqg_on = dqg_env && dq_fused_g && stream_all && !use_mmq && lay.native && nf <= order.size();
                    if (dqg_on && m.dqg_ptrs == nullptr &&
                        !O::gpu_alloc_host(&m.dqg_ptrs, (size_t) m.g->n_expert * sizeof(void*)))
                        dqg_on = false;
                    {   // P31-1: say once which dequant path the FP16 streamed walk takes (the slot rule reads this line)
                        std::atomic<bool>& dqg_said = O::once_flag(4);
                        if (stream_all && !use_mmq && lay.native && !dqg_said.exchange(true))
                            std::fprintf(stderr, "architec: prefill dequant group (own) %s (var %d)%s\n", dqg_on ? "on" : "off", dqg_var,
                                         dqg_env ? (dq_fused_g ? "" : " (ARCHI_PF_DQ_FUSED=0)") : " (ARCHI_PF_DQ_GROUP=0)");
                    }
                    size_t dqg_cur = 0;               // this layer's cursor into m.dqg_ptrs
                    int dqg_n = 0, dqg_q0 = 0;        // experts gathered, and the first one's slot in dq_gu / dq_d
                    int dqg_slots[64];
                    int dqg_nslots = 0;               // ring slots gathered (streamed experts only)
                    size_t dqg_consumed = consumed;   // what the issuer gets back once the group is launched
                    auto dq_flush = [&]() {
                        if (dqg_n > 0) {
                            const auto& f = lay.fmt[(size_t) l];
                            if (dqg_nslots > 0) {
                                pt.mark(O::kPfWaitCopy, cs);
                                O::gpu_stream_wait_event(m.cs, m.copied[dqg_slots[dqg_nslots - 1]]);
                            }
                            pt.mark(O::kPfDequant, cs);
                            const void* const* bl = m.dqg_ptrs + dqg_cur;
                            uint16_t *gu0 = m.dq_gu + (int64_t) dqg_q0 * O::GU_ELEMS, *d0 = m.dq_d + (int64_t) dqg_q0 * O::D_ELEMS;
                            if (!O::k_iq_dequant_experts_f16_group_own(f.gu_type, f.d_type, dqg_n, bl, f.up_off,
                                                                                    f.down_off, f.n_ff, f.n_embd, gu0, d0,
                                                                                    m.cs, dqg_var)) {
                                for (int i = 0; i < dqg_n; ++i) {   // a pair or size own/ does not take: one launch each
                                    const uint8_t* b = static_cast<const uint8_t*>(bl[i]);
                                    O::k_iq_dequant_expert_f16(f.gu_type, b, b + f.up_off, f.n_ff, f.n_embd,
                                                                           gu0 + (int64_t) i * O::GU_ELEMS, f.d_type,
                                                                           b + f.down_off, d0 + (int64_t) i * O::D_ELEMS, m.cs);
                                }
                            } else if (dqg_check && dqg_q0 == 0 && l < 256 && dqg_check_lines[l].load() < 32) {
                                // P31-1: ARCHI_PF_DQ_GROUP_CHECK=1 (default 0; slot check arm only).  The layer's first group:
                                // each slot against the engine's one-expert iq_dequant_expert_f16 of the same blob, compared
                                // half by half on the host (one sync per expert; slow, so not for production).  At most 32 lines a layer.
                                static uint16_t *ref_gu = nullptr, *ref_d = nullptr, *h_a = nullptr, *h_b = nullptr;
                                static bool chk_ok = O::gpu_alloc_device(&ref_gu, (size_t) O::GU_ELEMS * 2) &&
                                                     O::gpu_alloc_device(&ref_d, (size_t) O::D_ELEMS * 2) &&
                                                     O::gpu_alloc_host(&h_a, (size_t) O::GU_ELEMS * 2) &&
                                                     O::gpu_alloc_host(&h_b, (size_t) O::GU_ELEMS * 2);
                                for (int i = 0; chk_ok && i < dqg_n && dqg_check_lines[l].load() < 32; ++i) {
                                    const uint8_t* b = static_cast<const uint8_t*>(bl[i]);
                                    O::k_iq_dequant_expert_f16(f.gu_type, b, b + f.up_off, f.n_ff, f.n_embd, ref_gu,
                                                                           f.d_type, b + f.down_off, ref_d, m.cs);
                                    long long mism[2] = {0, 0};
                                    const int64_t ne[2] = {(int64_t) O::GU_ELEMS, (int64_t) O::D_ELEMS};
                                    const uint16_t* own_p[2] = {gu0 + (int64_t) i * O::GU_ELEMS, d0 + (int64_t) i * O::D_ELEMS};
                                    const uint16_t* ref_p[2] = {ref_gu, ref_d};
                                    for (int k = 0; k < 2; ++k) {
                                        O::gpu_copy_async(h_a, own_p[k], (size_t) ne[k] * 2, m.cs);
                                        O::gpu_copy_async(h_b, ref_p[k], (size_t) ne[k] * 2, m.cs);
                                        O::gpu_stream_sync(m.cs);
                                        for (int64_t x = 0; x < ne[k]; ++x) mism[k] += h_a[x] != h_b[x];
                                    }
                                    std::fprintf(stderr, "DQG_CHECK T=%lld layer=%d slot=%d gu=%d d=%d var=%d gu_mism=%lld d_mism=%lld gu_total=%lld d_total=%lld\n",
                                                 (long long) T, (int) l, i, f.gu_type, f.d_type, dqg_var, mism[0], mism[1],
                                                 (long long) O::GU_ELEMS, (long long) O::D_ELEMS);
                                    dqg_check_lines[l].fetch_add(1);
                                }
                                if (!chk_ok) std::fprintf(stderr, "DQG_CHECK_ALLOC_FAILED\n");
                            }
                            dqg_cur += (size_t) dqg_n;
                            dqg_q0 += dqg_n;
                            dqg_n = 0;
                            if (dqg_nslots > 0) {
                                const int rel = dqg_slots[dqg_nslots - 1];
                                O::gpu_event_record(m.used[rel], m.cs);
                                for (int i = 0; i < dqg_nslots; ++i) m.used_of[dqg_slots[i]] = rel;
                            }
                            dqg_nslots = 0;
                        }
                        if (dqg_consumed > consumed) {
                            consumed = dqg_consumed;
                            give_back(consumed);
                        }
                    };
                    // one expert's products from its blob on the device; `slot` (a ring slot, or -1 for a resident
                    // expert) is released once the blob is read
                    auto compute = [&](size_t j, const uint8_t* blob_dev, int slot) -> bool {
                        if (!dqg_on || use_mmq) pt.mark(O::kPfDequant, cs);
                        if (use_mmq) {
                            const size_t q = (size_t) m.grp_pos[j];
                            const bool last_of_group = j + 1 >= (size_t) m.grp_start[(size_t) m.grp_of[j] + 1];
                            const auto& f = lay.fmt[(size_t) l];
                            const bool in_place = mtab && direct[j];   // read in its cache slot: not copied
                            if (mmq_direct) {
                                // a resident expert into its ring slot (the slot's last group is done: same stream)
                                if (slot < 0 && !in_place)
                                    O::gpu_copy_async(slot_ptr((int) (j % O::MMQ_RING)), blob_dev,
                                                            (size_t) lay.blob_bytes(l), m.cs);
                            } else if (group_gather) {
                                gg.blob[q] = in_place ? nullptr : blob_dev;
                                gg.n = (int) q + 1;
                                if (slot >= 0) gg_slots[gg_nslots++] = slot;
                                if (!last_of_group) return true;
                                flush();
                                gg = mmq_GatherGroup{};
                            } else if (!in_place) {
                                // gather the expert into its group slot (its GGUF blocks; O::u_mmq_plan takes native packs)
                                O::mmq_gather_native(blob_dev, blob_dev + f.up_off, mmq_gub / 2, blob_dev + f.down_off,
                                                   mmq_db, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, m.cs);
                                if (slot >= 0) { O::gpu_event_record(m.used[slot], m.cs); m.used_of[slot] = slot; }
                            }
                            if (!last_of_group) return true;
                            // the group's products: gate/up, swiglu, the group's H to int8, down
                            const size_t j0 = j - q, g = (size_t) m.grp_of[j], n = order.size();
                            const int ngx = (int) (q + 1);
                            const int64_t r0 = m.bounds_host[j0], nr = m.bounds_host[j + 1] - r0;
                            int64_t maxr = 0;
                            for (size_t i = j0; i <= j; ++i) maxr = std::max<int64_t>(maxr, m.cnt[(size_t) order[i]]);
                            if (grp_last_copy >= 0) {
                                pt.mark(O::kPfWaitCopy, cs);
                                O::gpu_stream_wait_event(m.cs, m.copied[grp_last_copy]);
                                grp_last_copy = -1;
                            }
                            pt.mark(O::kPfGemmGU, cs);
                            const uint8_t* ring0 = mmq_direct ? slot_ptr((int) (j0 % O::MMQ_RING)) : nullptr;
                            mmq_Product gu;
                            gu.w = mmq_direct ? ring0 : m.grp_gu; gu.type = mmq_gt; gu.w_rows = 1024; gu.w_cols = O::N;
                            gu.expert_bytes = mmq_direct ? O::MMQ_SLOT() : mmq_gub;
                            // the chunk's rows read (absolute bounds), the group's rows written from 0 (ids_rel)
                            gu.n = ngx; gu.xq = m.Xq; gu.bounds = m.bounds_dev + j0; gu.ids = m.ids_rel;
                            gu.total_rows = T * O::K; gu.max_rows = maxr; gu.rows = nr; gu.dst = m.GU; gu.ld_dst = 1024;
                            const auto* tabs = reinterpret_cast<const uint8_t* const*>(m.tab_dev);
                            if (mtab) { gu.wtab = tabs + j0; gu.woff = 0; }
                            m.mmq_ctx->run(gu, m.cs);
                            O::mmq_swiglu(m.GU, m.H, nr, 512, !lay.native, m.cs);
                            pt.mark(O::kPfGemmD, cs);
                            O::mmq_quantize(m.H, nullptr, m.Hq, mmq_dt, 512, 512, nr, m.cs);
                            grp_rows_last = nr;
                            mmq_Product dn;
                            dn.w = mmq_direct ? ring0 + f.down_off : m.grp_d; dn.type = mmq_dt; dn.w_rows = O::N; dn.w_cols = 512;
                            dn.expert_bytes = mmq_direct ? O::MMQ_SLOT() : mmq_db;
                            dn.n = ngx; dn.xq = m.Hq; dn.bounds = m.bounds_dev + n + 1 + g * (O::MMQ_GROUP + 1);
                            dn.ids = m.ids_identity; dn.total_rows = nr; dn.max_rows = maxr; dn.dst = m.Dm + r0 * O::N;
                            dn.ld_dst = O::N;
                            if (mtab) { dn.wtab = tabs + n + j0; dn.woff = 0; }
                            m.mmq_ctx->run(dn, m.cs);
                            if (mmq_direct) {
                                const int par = (int) (g % 2);
                                O::gpu_event_record(m.mgrp_used[par], m.cs);
                                m.mgrp_live[par] = true;
                            }
                            return true;
                        }
                        // dequantize into the group's slot q; the group's products once it is full (or the last)
                        const int G = O::g_expert_group, q = (int) ((j - nf) % (size_t) G);   // groups from nf on
                        uint16_t *gu16 = m.dq_gu + q * O::GU_ELEMS, *d16 = m.dq_d + q * O::D_ELEMS;
                        if (dqg_on) {
                            if (dqg_n == 0) dqg_q0 = q;
                            m.dqg_ptrs[dqg_cur + (size_t) dqg_n] = blob_dev;
                            ++dqg_n;
                            if (slot >= 0) dqg_slots[dqg_nslots++] = slot;
                            if (q + 1 < G && j + 1 < order.size()) return true;
                            dq_flush();
                        } else if (lay.native) {
                            // plan v0.3 P6: a native pack's layer, dequantized by llama.cpp's own formulas
                            const auto& f = lay.fmt[(size_t) l];
                            // ARCHI_PF_DQ_FUSED=0: the two launches (upstream 75109596 fused them)
                            static const bool dq_fused = [] {
                                const char* v = archi::env::get("ARCHI_PF_DQ_FUSED");
                                return v == nullptr || std::strtol(v, nullptr, 10) != 0;
                            }();
                            // ArcHitecture P23-2: own/'s one-launch dequantizer where it takes the pair.  Default on since M5-2
                            // (ARCHI_PF_DQ_OWN=0 or the master switch ARCHI_M52_OWN=0: off)
                            static const bool dq_own = [] {
                                const char* m = archi::env::get("ARCHI_M52_OWN");
                                const char* v = archi::env::get("ARCHI_PF_DQ_OWN");
                                return !(m != nullptr && m[0] == '0') && !(v != nullptr && v[0] == '0');
                            }();
                            if (dq_fused && dq_own &&
                                O::k_iq_dequant_expert_f16_own(f.gu_type, blob_dev, blob_dev + f.up_off, f.n_ff,
                                                                           f.n_embd, gu16, f.d_type,
                                                                           blob_dev + f.down_off, d16, m.cs)) {
                            } else if (dq_fused) {
                                O::k_iq_dequant_expert_f16(f.gu_type, blob_dev, blob_dev + f.up_off, f.n_ff,
                                                                       f.n_embd, gu16, f.d_type, blob_dev + f.down_off,
                                                                       d16, m.cs);
                            } else {
                                O::k_iq_dequant_gu_f16(f.gu_type, blob_dev, blob_dev + f.up_off, f.n_ff,
                                                                   f.n_embd, gu16, m.cs);
                                O::k_iq_dequant_f16(f.d_type, blob_dev + f.down_off, f.n_embd * f.n_ff, d16,
                                                                m.cs);
                            }
                        } else {
                            O::blob_dequant_f16(blob_dev, gu16, d16, m.cs);
                        }
                        if (!dqg_on && slot >= 0) { O::gpu_event_record(m.used[slot], m.cs); m.used_of[slot] = slot; }
                        if (q + 1 < G && j + 1 < order.size()) return true;
                        const size_t j0 = j - (size_t) q;
                        int64_t maxr = 0;
                        for (size_t i = j0; i <= j; ++i) maxr = std::max<int64_t>(maxr, m.cnt[(size_t) order[i]]);
                        const int64_t r0 = m.xb_host[j0], nr = m.xb_host[j + 1] - r0;
                        pt.mark(O::kPfGemmGU, cs);
                        if (!Gemm::f16_groups(m.Xs, m.dq_gu, O::GU_ELEMS, m.GU, m.xb_host.data() + j0, q + 1, 1024, O::N, m.cs))
                            O::k_xmx_gemm_grouped(m.Xs, m.dq_gu, O::GU_ELEMS, m.GU, m.xb_dev + j0, q + 1, maxr,
                                                              1024, O::N, m.cs);
                        O::swiglu_interleaved(m.GU + r0 * 1024, m.Hh + r0 * 512, nr, m.cs);
                        if (had_d) O::k_hadamard_rows_f16(m.Hh + r0 * 512, nr, 512, had_block, had_sh, m.cs);
                        pt.mark(O::kPfGemmD, cs);
                        if (!Gemm::f16_groups(m.Hh, m.dq_d, O::D_ELEMS, m.Dm, m.xb_host.data() + j0, q + 1, O::N, 512, m.cs))
                            O::k_xmx_gemm_grouped(m.Hh, m.dq_d, O::D_ELEMS, m.Dm, m.xb_dev + j0, q + 1, maxr, O::N,
                                                              512, m.cs);
                        return true;
                    };
                    if (!stream_all) {
                        size_t staged = nf;
                        const size_t lookahead = mmq_direct ? (size_t) O::MMQ_GROUP : (size_t) O::STAGE - 1;
                        for (size_t j = nf; j < order.size(); ++j) {
                            while (staged < order.size() && staged <= j + lookahead) {
                                if (!stage_one(staged)) return false;
                                ++staged;
                            }
                            const int32_t e = order[j];
                            if (stage_of[j] < 0) {
                                ++stats_.experts_resident;
                                if (!compute(j, m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e]), -1)) return false;
                            } else {
                                if (mmq_direct && group_env) {
                                    grp_last_copy = stage_of[j];   // waited for once, before the group's products
                                } else {
                                    pt.mark(O::kPfWaitCopy, cs);
                                    O::gpu_stream_wait_event(m.cs, m.copied[stage_of[j]]);
                                }
                                if (!compute(j, slot_ptr(stage_of[j]), stage_of[j])) return false;
                            }
                        }
                    } else {
                        // the streamed walk: this layer's entries [k, kend) in id order; an entry the routing did not
                        // pick only gives its slot back
                        size_t k = seq_start[(size_t) l];
                        const size_t kend = seq_start[(size_t) l + 1];
                        auto release_to = [&](int32_t e_stop) {
                            if (group_gather && k < kend && seq[k].e < e_stop) flush();
                            if (dqg_on && dqg_n > 0 && k < kend && seq[k].e < e_stop) dq_flush();   // consumed moves in order
                            while (k < kend && seq[k].e < e_stop) {
                                O::gpu_event_record(m.used[k % (size_t) m.ring], m.cs);
                                m.used_of[k % (size_t) m.ring] = (int) (k % (size_t) m.ring);
                                consumed = ++k;
                                give_back(consumed);
                            }
                        };
                        for (size_t j = nf; j < order.size(); ++j) {   // from nf on: id order again
                            const int32_t e = order[j];
                            release_to(e);
                            if (k < kend && seq[k].e == e) {
                                const int sl = (int) (k % (size_t) m.ring);
                                // P23-2d: entry k is issued only while k < consumed + ring; the open group holds its
                                // slots back, so launch it first when k would be out of that window (no deadlock)
                                if (dqg_on && dqg_n > 0 && k >= consumed + (size_t) m.ring) dq_flush();
                                pt.mark(O::kPfWaitCopy, cs);
                                wait_issued(k);
                                if (dqg_on) {
                                    dqg_consumed = k + 1;   // given back by the flush that expands it
                                } else if (group_gather) {
                                    gg_consumed = k + 1;   // given back by the flush that gathers it
                                } else {
                                    O::gpu_stream_wait_event(m.cs, m.copied[sl]);
                                }
                                if (!compute(j, m.stage_dev[sl], sl)) return false;
                                ++k;
                                if (!group_gather && !dqg_on) {
                                    consumed = k;
                                    give_back(consumed);
                                }
                            } else {
                                ++stats_.experts_resident;
                                if (!compute(j, m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e]), -1)) return false;
                            }
                        }
                        release_to((int32_t) m.g->n_expert);
                    }
                    pt.mark(O::kPfCombine, cs);
                    if (rows_help > 0) {   // set_helper: its rows into Dm's tail, once its stream is done
                        HelperShare& hs = *helper_;
                        bool ok = false;
                        {
                            const core_OnDevice on(hs.dev);
                            ok = O::gpu_stream_sync(hs.s);
                        }
                        if (!ok || !O::gpu_copy_async(m.Dm + (size_t) (rows_gpu + rows_cpu) * O::N, hs.d_ex,
                                                            (size_t) rows_help * O::N * sizeof(float), m.cs)) {
                            err = std::string("prefill: the helper GPU's rows: ") + O::gpu_last_error();
                            return false;
                        }
                        stats_.experts_helper += n_help;
                        if (static bool said = false; !said) {
                            said = true;
                            std::fprintf(stderr, "architec: the helper GPU computes the prompt's experts it holds that at "
                                                 "most %lld tokens O::route to (%lld of a layer's, %lld rows)\n",
                                         (long long) hs.max_rows, (long long) n_help, (long long) rows_help);
                        }
                    }
                    if (cpu_fut.valid()) {   // set_cpu_pool: the CPU's rows into Dm's tail
                        if (O::cpu_share_env() < 0.0) O::gpu_event_record(m.cpu_ev[1], m.cs);   // after the GPU's experts
                        if (!cpu_fut.get()) { err = "prefill: the CPU experts failed"; return false; }
                        if (O::cpu_share_env() < 0.0 && n_stream > n_cpu) m.cpu_ctl.note_pending(cpu_ms, n_cpu, n_stream);
                        stats_.cpu_share = O::cpu_share_env() >= 0.0 ? O::cpu_share_env() : m.cpu_ctl.cpu_share_now;
                        O::gpu_copy_async(m.Dm + (size_t) rows_gpu * O::N, m.cpu_rows, (size_t) rows_cpu * O::N * sizeof(float),
                                                m.cs);
                        stats_.experts_cpu += n_cpu;
                        if (static bool said = false; !said) {
                            said = true;
                            std::fprintf(stderr, "architec: ARCHI_PREFILL_CPU_SHARE: the CPU pool computes %lld of a layer's "
                                         "%lld streamed experts (share %.2f)\n", (long long) n_cpu, (long long) n_stream,
                                         stats_.cpu_share);
                        }
                    }
                    // no reading from a layer the share could not change (nothing taken) or with one-time costs
                    if (cpu_set >= 0 && n_stream > 0 && (!cpu_arm || n_cpu > 0) && !cpu_cold) {
                        O::gpu_event_record(m.cpu_wall[(size_t) 2 * cpu_set + 1], m.cs);
                        m.cpu_ctl.note_wall(cpu_set, cpu_arm, l, n_stream);
                    }
                    O::moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, m.cs);
                    // debug: ARCHI_DBG_NAN=1 reports the first layer of a chunk whose MoE produced non-finite values
                    if (static const bool dbg = archi::env::get("ARCHI_DBG_NAN") != nullptr; dbg) {
                        O::gpu_stream_sync(m.cs);
                        auto bad = [&](const float* d, int64_t n) {
                            std::vector<float> h((size_t) n);
                            O::gpu_copy(h.data(), d, (size_t) n * 4);
                            int64_t c = 0;
                            for (float v : h) c += !std::isfinite(v);
                            return c;
                        };
                        // (the CPU's rows of GU and H are never written by the GPU: not counted, upstream 4322e241)
                        // (the int8 path's GU and H hold the last group's rows only)
                        const int64_t bgu = bad(m.GU, (use_mmq ? grp_rows_last : rows_gpu) * 1024), bdm = bad(m.Dm, T * O::K * O::N),
                                      bbo = bad(m.bo, T * O::N);
                        const int64_t bh = use_mmq && m.H ? bad(m.H, grp_rows_last * 512) : -1;
                        static int64_t reported = -1;
                        if ((bgu || bdm || bbo || bh > 0) && reported != stats_.chunks) {
                            reported = stats_.chunks;
                            std::fprintf(stderr, "architec dbg: layer %lld (mmq %d, types %d/%d, %zu experts): non-finite GU %lld "
                                         "H %lld Dm %lld bo %lld of T %lld\n", (long long) l, (int) use_mmq, mmq_gt, mmq_dt,
                                         order.size(), (long long) bgu, (long long) bh, (long long) bdm, (long long) bbo,
                                         (long long) T);
                        }
                    }
                }
                // ---- the hyper-connection write of this half; F-2: fused with the next half's norm when nothing else
                // touches R in between (not the stage's last half, not before the PLE block of layer 1, not under a
                // control vector)
                const int64_t nl = half == 0 ? l : l + 1;
                pt.mark(O::kPfHcWrite, cs);   // (after layer 0's: the wait for the PLE rows, ple_land)
                // a steered layer's write, vector and next norm as one pass too (upstream 6448f0f7; the same bits);
                // ARCHI_CVEC_FUSE=0: O::gr_write, cvec_apply, then the next half's own norm
                static const bool cvec_fuse = [] {
                    const char* e = archi::env::get("ARCHI_CVEC_FUSE");
                    return e == nullptr || std::strtol(e, nullptr, 10) != 0;
                }();
                // Stage 5B hotfix: Fix 1 (Pass-2 steered tap allowed when --control-vector loaded),
                // Fix 2 (Rank>2 block_end falls back to gr_write + k_cvec_apply), Fix 3 (branch_writes).
                const auto& cv = O::k_cvec();
                const bool cv_pass_ok = !(loop_prefill_active && loop_pass > 0 && l >= kLoopCoreLo && l < kLoopCoreHi);
                const PrefillCvecPlan cp = plan_prefill_cvec(half, nl, LE, ple_on, cv_pass_ok && cv.covers(l), cv.apply_target, cv.rank, cvec_fuse);
                const core_WeightRef* wnn = nullptr;
                if (cp.fuse_next_norm) {
                    const core_LayerView vn(*m.wt, nl);
                    wnn = O::need(vn, half == 0 ? "hc_ffn_norm.weight" : "hc_attn_norm.weight", err);
                    if (!wnn) return false;
                }
                dispatch_prefill_hc_write_cvec<O>(
                    cp, l, T, hcw_own, m.R, m.bo, m.inj,
                    wnn ? (const float*) wnn->data : nullptr, m.xn, m.xn16, m.xn16_lo, m.cs, normed,
                    [&](bool with_norm) {
                        if (with_norm) {
                            if (hcw_write(hcw_sc, hcw_check, m.cs, (int) l, half, true, m.R, m.bo, m.inj, O::HC, (const float*) wnn->data,
                                          O::EPS, m.xn, m.xn16, T, m.xn16_lo) && l < O::kHcfMaxLayers)
                                hcw_seen[(size_t) l * 2 + (size_t) half] = 1 | 2 | (m.xn16_lo != nullptr ? 4 : 0);
                        } else {
                            if (hcw_write(hcw_sc, hcw_check, m.cs, (int) l, half, false, m.R, m.bo, m.inj, O::HC, nullptr, 0.0f, nullptr,
                                          nullptr, T, nullptr) && l < O::kHcfMaxLayers)
                                hcw_seen[(size_t) l * 2 + (size_t) half] = 1;
                        }
                    });
                // Wave 9 Stage W9-1a: zero-cost prefill residual tap (SPIR-V 0 B change; inactive in normal inference)
                if (half == 1 && archi_own::cvec_tap_q4::tap_active() && c0 + T == n) {
                    if (float* tap_dst = archi_own::cvec_tap_q4::tap_layer_dst(l, (size_t) O::D)) {
                        if (!O::gpu_copy_async(tap_dst, m.R + (size_t) (T - 1) * O::D, (size_t) O::D * sizeof(float), m.cs)) {
                            err = std::string("prefill cvec-tap: D2H copy failed: ") + O::gpu_last_error();
                            return false;
                        }
                    }
                }
            }
            return true;
        };
        if (!loop_prefill_active) {
            for (int64_t l = LB; l < LE; ++l)
                if (!run_layer(l, 0)) return false;
        } else {
            // ================= Wave 5b Job B: prelude L0..11 | Core L12..27 x passes | coda L28..39, commit_p1 =================
            const auto& lcfg = archi::kernels::loop_runtime_config();
            const auto& dw = archi::kernels::loop_runtime_weights();
            const bool is_auto = lcfg.effective_mode() == archi_own::q4_loop::LoopMode::Auto;
            const int eff_passes = std::min(lcfg.effective_passes(), dw.n_extra_passes + 1);
            const float tau1 = lcfg.tau_p1, tau2 = lcfg.tau_p2;
            LoopPrefillScratch& L = loop_ps;
            const size_t row_bytes = (size_t) T * (size_t) O::D * sizeof(float);
            const int64_t core_qsa0 = qsa_idx_of[(size_t) kLoopCoreLo];
            float* const core_gdn = ss.gdn_state + (size_t) (gdn_idx_of[(size_t) kLoopCoreLo] - ss.gdn_ord0) * gdn_floats;
            bool cp_ok = true;
            auto cp = [&](void* dst, const void* src, size_t bytes) { cp_ok = O::gpu_copy_async(dst, src, bytes, m.cs) && cp_ok; };
            // the 12 core GDN layers are contiguous in gdn_state; the 4 core QSA layers' indexer state of this chunk's blocks
            auto snap_state = [&](typename LoopPrefillScratch::Snap& sn, bool save) {
                const size_t gb = (size_t) kLoopCoreGdn * gdn_floats * sizeof(float);
                if (save) cp(sn.gdn, core_gdn, gb); else cp(core_gdn, sn.gdn, gb);
                const int64_t b0 = p0 / s.idx_block;
                for (int q = 0; q < kLoopCoreQsa; ++q) {
                    const core_QsaState& st = ss.qsa_states[core_qsa0 + q];
                    const int64_t nb = std::max<int64_t>(0, std::min<int64_t>({loop_max_blk, (p0 + T - 1) / s.idx_block - b0 + 1, st.idx_pooled_rows - b0}));
                    float* tailp = sn.idx_tail + (size_t) q * (size_t) loop_tail_floats;
                    int32_t* bposp = sn.idx_bpos + q;
                    float* poolp = sn.idx_pooled + (size_t) q * (size_t) loop_max_blk * (size_t) s.idx_dim;
                    uint16_t* poolb = sn.idx_pooled_bf16 + (size_t) q * (size_t) loop_max_blk * (size_t) s.idx_dim;
                    float* live_pool = st.idx_pooled + (size_t) b0 * (size_t) s.idx_dim;
                    uint16_t* live_poolb = st.idx_pooled_bf16 ? st.idx_pooled_bf16 + (size_t) b0 * (size_t) s.idx_dim : nullptr;
                    const size_t tb = (size_t) loop_tail_floats * 4, pb = (size_t) nb * (size_t) s.idx_dim;
                    if (save) {
                        cp(tailp, st.idx_tail, tb);
                        cp(bposp, st.idx_block_pos, 4);
                        if (nb > 0) cp(poolp, live_pool, pb * 4);
                        if (nb > 0 && live_poolb) cp(poolb, live_poolb, pb * 2);
                    } else {
                        cp(st.idx_tail, tailp, tb);
                        cp(st.idx_block_pos, bposp, 4);
                        if (nb > 0) cp(live_pool, poolp, pb * 4);
                        if (nb > 0 && live_poolb) cp(live_poolb, poolb, pb * 2);
                    }
                }
            };
            // the pass-0 anchor KV cells back into the pools: the same append dispatch as pass 0 (the cells are already rotated)
            auto restore_kv = [&](int q) {
                const core_QsaState& st = ss.qsa_states[core_qsa0 + q];
                float* kc = L.p1_Kc + (size_t) q * (size_t) loop_max_T * (size_t) loop_kv_dim;
                float* vc = L.p1_Vc + (size_t) q * (size_t) loop_max_T * (size_t) loop_kv_dim;
                // (the staging pool is rebuilt from the host copy at the next chunk's layer start: only the host copy and the VRAM pools are written)
                if (st.kv_hybrid) {
                    const k_KvHostPools hk = O::k_kv_hybrid_k_half(st.host), hv = O::k_kv_hybrid_v_half(st.host);
                    const bool mirror = st.host.present();
                    O::kv_append(kc, kc, T, p0, st.page_table, s.page_size, nullptr, nullptr, st.k_q, st.k_q, st.k_scale, st.k_scale, m.cs,
                                 mirror ? &hk : nullptr, nullptr);
                    O::k_kv_append_q4(st.v_q4, st.v_q4, st.page_table, p0, T, vc, vc, s, m.cs, mirror ? &hv : nullptr, nullptr);
                } else if (st.kv_q4) {
                    O::k_kv_append_q4(st.k_q4, st.v_q4, st.page_table, p0, T, kc, vc, s, m.cs, &st.host, nullptr);
                } else {
                    O::kv_append(kc, vc, T, p0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool, st.kv_int8 ? nullptr : st.v_pool,
                                 st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs, &st.host, nullptr);
                }
            };
            // ---- prelude L0..11
            for (int64_t l = 0; l < kLoopCoreLo; ++l)
                if (!run_layer(l, 0)) return false;
            cp(L.S_prelude, m.R, row_bytes);
            snap_state(L.pre, true);   // pre_snap: the state every pass starts from
            // ---- core pass 0 (the anchor: its KV cells were saved as they were appended)
            for (int64_t l = kLoopCoreLo; l < kLoopCoreHi; ++l)
                if (!run_layer(l, 0)) return false;
            cp(L.S_0, m.R, row_bytes);
            cp(L.S_prev, m.R, row_bytes);
            cp(L.out_adapt, m.R, row_bytes);
            bool run_extra = eff_passes > 1;
            if (run_extra && is_auto) {
                archi::kernels::loop_hc_syndrome_l27_q4(L.S_0, L.syn1_dev, (int) T, m.cs);
                cp(L.h_syn1.data(), L.syn1_dev, (size_t) T * 4);
                if (!O::gpu_stream_sync(m.cs) || !cp_ok) { err = std::string("prefill loop: ") + O::gpu_last_error(); return false; }
                bool all_done = true;
                for (int64_t t = 0; t < T; ++t) all_done = all_done && (L.h_syn1[(size_t) t] <= tau1);
                run_extra = !all_done;   // every row exits at pass 1: coda_in = S_0 and the pass-0 cache is already committed
            }
            if (run_extra) {
                snap_state(L.p1, true);   // p1_snap: the committed (pass-0) state after the chunk
                for (int p = 1; p < eff_passes; ++p) {
                    snap_state(L.pre, false);
                    archi::kernels::loop_entry_q4(L.S_prelude, L.S_prev, dw, p - 1, m.R, L.sc, (int) T, m.cs);
                    normed = false;
                    for (int64_t l = kLoopCoreLo; l < kLoopCoreHi; ++l) {
                        const int mslot = dw.find_mixer((int) l);
                        if (mslot >= 0) {
                            archi::kernels::loop_mixer_q4(m.R, L.S_prev, dw, mslot, p - 1, m.R, L.sc, (int) T, m.cs);
                            normed = false;
                        }
                        if (!run_layer(l, p)) return false;
                    }
                    if (lcfg.cd_omega != 0.0f && lcfg.cd_ref == archi_own::q4_loop::LoopCdRef::Prev) cp(L.S_penult, L.S_prev, row_bytes);
                    cp(L.S_prev, m.R, row_bytes);
                    if (is_auto) {
                        if (p == 1) {
                            archi::kernels::loop_hc_syndrome_l27_q4(m.R, L.syn2_dev, (int) T, m.cs);
                            archi::kernels::loop_select_adapt_rows_q4(L.out_adapt, m.R, L.syn1_dev, L.syn2_dev, tau1, tau2, 1, (int) T, m.cs);
                            cp(L.h_syn2.data(), L.syn2_dev, (size_t) T * 4);
                            if (!O::gpu_stream_sync(m.cs) || !cp_ok) { err = std::string("prefill loop: ") + O::gpu_last_error(); return false; }
                            bool all_done = true;
                            for (int64_t t = 0; t < T; ++t)
                                all_done = all_done && ((L.h_syn1[(size_t) t] <= tau1) || (L.h_syn2[(size_t) t] <= tau2));
                            if (all_done) break;
                        } else if (p == 2) {
                            archi::kernels::loop_select_adapt_rows_q4(L.out_adapt, m.R, L.syn1_dev, L.syn2_dev, tau1, tau2, 2, (int) T, m.cs);
                        }
                    }
                }
                // commit_p1: the cache of every token is its pass-0 anchor
                snap_state(L.p1, false);
                for (int q = 0; q < kLoopCoreQsa; ++q) restore_kv(q);
                cp(m.R, is_auto ? L.out_adapt : L.S_prev, row_bytes);
                if (lcfg.cd_omega != 0.0f)
                    archi::kernels::loop_cd_hidden_q4(m.R, lcfg.cd_ref == archi_own::q4_loop::LoopCdRef::First ? L.S_0 : L.S_penult, lcfg.cd_omega,
                                                      lcfg.cd_rms_match, lcfg.cd_per_stream, (int) T, m.cs);
                normed = false;
            }
            if (!cp_ok) { err = std::string("prefill loop: a device copy failed: ") + O::gpu_last_error(); return false; }
            // ---- coda L28..39
            normed = false;
            for (int64_t l = kLoopCoreHi; l < (int64_t) g.n_layers; ++l)
                if (!run_layer(l, 0)) return false;
        }
        if (!ple_land()) return false;   // a stage that ends before layer 1: the rows land anyway, the next gather starts
        if (c_issuer.running()) {
            c_issuer.join();
            stats_.ms_experts_host += iss_ms;
            stats_.experts_streamed += iss_streamed;
            stats_.experts_dma += iss_dma;
        }
        if (m.stager && m.stager->failed.exchange(false)) {   // a transient source's copy_blob failed
            err = "prefill: the expert source could not copy a blob";
            return false;
        }
        stats_.tokens += T;
        O::core_progress_at("reading the prompt (batched): finishing the chunk from token", p0);
        if (std::any_of(hcf_seen.begin(), hcf_seen.end(), [](uint8_t b) { return b != 0; })) {
            // ARCHI_HC_FUSED_CHECK: one read of the counters for the whole chunk (this host wait exists only in the check)
            auto& cq = O::core_runtime().stream(m.cs);
            uint32_t* ctr = O::hcf_counters(cq);
            std::vector<uint32_t> host((size_t) O::kHcfMaxLayers * 6, 0u);
            cq.wait();
            cq.memcpy(host.data(), ctr, host.size() * sizeof(uint32_t)).wait();
            static const char* const kOut[3] = {"mean", "bf", "half"};
            for (size_t i = 0; i < hcf_seen.size(); ++i) {
                if (!hcf_seen[i]) continue;
                std::fprintf(stderr, "HCF_CHECK T=%lld layer=%d half=%d out=%s mism=%u total=%lld\n", (long long) T,
                             (int) (i / 6), (int) ((i / 3) % 2), kOut[i % 3], host[i], (long long) (T * O::own_kHcN));
                ++hcf_lines;
                hcf_seen[i] = 0;
            }
            cq.memset(ctr, 0, host.size() * sizeof(uint32_t)).wait();
        }
        if (std::any_of(hcw_seen.begin(), hcw_seen.end(), [](uint8_t b) { return b != 0; })) {
            // ARCHI_HCW_OWN_CHECK: one read of the counters for the whole chunk (this host wait exists only in the check)
            auto& cq = O::core_runtime().stream(m.cs);
            std::vector<uint32_t> host((size_t) O::kHcfMaxLayers * 2 * O::kHcwOuts, 0u);
            cq.wait();
            cq.memcpy(host.data(), hcw_sc.ctr, host.size() * sizeof(uint32_t)).wait();
            static const char* const kOutN[O::kHcwOuts] = {"R", "rs", "xn16", "xn16_lo"};
            for (size_t i = 0; i < hcw_seen.size(); ++i) {
                const uint8_t sv = hcw_seen[i];
                if (!sv) continue;
                const bool norm = (sv & 2) != 0;
                const int64_t tot[O::kHcwOuts] = {T * O::own_kHcD, T * O::own_kHcStreams, T * O::own_kHcD, T * O::own_kHcD};
                for (int o = 0; o < O::kHcwOuts; ++o) {
                    if (o > 0 && !norm) break;
                    if (o == 3 && !(sv & 4)) break;
                    std::fprintf(stderr, "HCW_CHECK T=%lld layer=%d half=%d kind=%s out=%s mism=%u total=%lld\n", (long long) T,
                                 (int) (i / 2), (int) (i % 2), norm ? "norm" : "plain", kOutN[o], host[i * O::kHcwOuts + o],
                                 (long long) tot[o]);
                    ++hcw_lines;
                }
                hcw_seen[i] = 0;
            }
            cq.memset(hcw_sc.ctr, 0, host.size() * sizeof(uint32_t)).wait();
        }
        pt.mark(O::kPfStart, cs);
        if (next_ != nullptr) {
            // the rows to the host buffer the next stage read two chunks ago (it has finished: waited below)
            float* h = m.hand[hand_buf];
            const int hp = m.hand_pieces;
            if (hp > 0) {
                // ARCHI_HANDOFF_PIPE: the pieces' downloads stay queued; the host waits for the chunk's work only (the
                // state on_stage_chunk saves, the error check), the next stage's uploads for the pieces' events
                bool ok = O::gpu_event_record(m.hand_done[hand_buf], m.cs);
                for (int i = 0; ok && i < hp; ++i) {
                    int64_t r0 = 0, nr = 0;
                    O::handoff_piece(T, hp, i, r0, nr);
                    if (nr > 0)
                        ok = O::gpu_copy_async(h + (size_t) r0 * O::D, m.R + (size_t) r0 * O::D, (size_t) nr * O::D * 4,
                                                     m.cs);
                    ok = ok && O::gpu_event_record(m.hand_ev[hand_buf][i], m.cs);
                }
                if (!ok || !O::gpu_event_sync(m.hand_done[hand_buf])) {
                    err = std::string("prefill: the layer split's hand-off: ") + O::gpu_last_error();
                    return false;
                }
            } else if (!O::gpu_copy_async(h, m.R, (size_t) T * O::D * 4, m.cs) ||
                       !O::gpu_stream_sync(m.cs)) {
                err = std::string("prefill: the layer split's hand-off: ") + O::gpu_last_error();
                return false;
            }
            // this stage's state is at the chunk's end now (synced) and moves on with the next chunk below
            if (on_stage_chunk && !on_stage_chunk(p0 + T, err)) return false;
            if (!next_->wait(err)) return false;
            if (hp > 0 ? !next_->chunk_pieces(h, m.hand_ev[hand_buf], hp, tokens + c0, T, p0, err)
                       : !next_->chunk(h, tokens + c0, T, p0, err))
                return false;
            hand_buf ^= 1;
            continue;   // the last stage reports the chunk (on_chunk)
        }
        if (const char* dump = archi::env::get("ARCHI_PREFILL_DUMP_R");
            dump != nullptr && !archi_own::q4_ephemeral::runtime_ephemeral_active()) {   // debug: the final residuals, every 64th
            O::gpu_stream_sync(m.cs);                                  // position (A/B quality of this path)
            if (std::FILE* f = std::fopen(dump, c0 == 0 ? "wb" : "ab")) {
                std::vector<float> row((size_t) O::D);
                for (int64_t t = (64 - p0 % 64) % 64; t < T; t += 64) {
                    O::gpu_copy(row.data(), m.R + t * O::D, (size_t) O::D * 4);
                    const int64_t pos = p0 + t;
                    std::fwrite(&pos, sizeof pos, 1, f);
                    std::fwrite(row.data(), 4, row.size(), f);
                }
                std::fclose(f);
            }
        }
        if (const char* dump = archi::env::get("ARCHI_PREFILL_DUMP_R_ALL");
            dump != nullptr && !archi_own::q4_ephemeral::runtime_ephemeral_active()) {
            // draft-layer distillation data (opt-in, upstream 48d10a49): every position's final multi-stream residual
            // as BF16 (round-to-nearest-even), rows in position order, appended across chunks and requests:
            // [n][hc*n_embd]
            O::gpu_stream_sync(m.cs);
            if (std::FILE* f = std::fopen(dump, "ab")) {
                constexpr int64_t kRows = 512;
                std::vector<float> rows((size_t) (kRows * O::D));
                std::vector<uint16_t> out((size_t) (kRows * O::D));
                for (int64_t t0 = 0; t0 < T; t0 += kRows) {
                    const int64_t nr = std::min<int64_t>(kRows, T - t0);
                    O::gpu_copy(rows.data(), m.R + t0 * O::D, (size_t) (nr * O::D) * 4);
                    for (int64_t i = 0; i < nr * O::D; ++i) {
                        uint32_t u;
                        std::memcpy(&u, &rows[(size_t) i], 4);
                        u += 0x7fffu + ((u >> 16) & 1u);
                        out[(size_t) i] = (uint16_t) (u >> 16);
                    }
                    std::fwrite(out.data(), 2, (size_t) (nr * O::D), f);
                }
                std::fclose(f);
            }
        }
        if (on_chunk || on_stage_chunk) {
            const auto toc = Clock::now();
            if (!O::gpu_stream_sync(m.cs)) {
                err = std::string("prefill: ") + O::gpu_last_error();
                return false;
            }
            const auto toc2 = Clock::now();
            if (on_stage_chunk && !on_stage_chunk(p0 + T, err)) return false;
            if (on_chunk && !on_chunk(m.R, T, p0, err)) return false;
            host_sync_ms += std::chrono::duration<double, std::milli>(toc2 - toc).count();
            host_chunk_ms += O::ms_since(toc2);
        }
    }
    // ArcHitecture M5-3b: the run's issuer ends with its last chunk (every entry consumed): join, count, finish the stager
    xc_finish();
    if (m.stager && m.stager->failed.exchange(false)) {
        err = "prefill: the expert source could not copy a blob";
        return false;
    }
    // ARCHI_KVA (observability): what the read did, or why a run configured for KVA fell back completely —
    // an operator must be able to tell an approximate read from an exact one in the log.
    if (kva_run) {
        const char* mode = kva.skip == KvaConfig::Skip::Moe ? "moe-skip" : "identity";
        const char* only = kva.only == KvaConfig::Only::Gdn ? ", gdn layers only"
                         : kva.only == KvaConfig::Only::Qsa ? ", qsa layers only" : "";
        std::fprintf(stderr, "architec prefill: KVA on: split %lld, suffix %lld, approximated %lld of %lld positions "
                             "in %lld of %lld chunks, mode %s%s\n",
                     (long long) kva_split, (long long) kva_suffix, (long long) kva_positions, (long long) n,
                     (long long) kva_chunks, (long long) (n > 0 && m.T > 0 ? (n + m.T - 1) / m.T : 0), mode, only);
        if (kva_positions > 0) {
            // What a later turn does with this state (serve): it continues from the live session or a checkpoint of
            // it and reads only the new tokens, exactly, over the cells this read left; nothing is approximated twice.
            std::atomic<bool>& said = O::once_flag(5);
            if (!said.exchange(true))
                std::fprintf(stderr, "architec prefill: KVA: the late layers (%lld and up) hold approximated cells for "
                                     "the first %lld positions of this prompt; a follow-up turn that continues from "
                                     "this state reads its new tokens exactly on top of them (nothing is approximated "
                                     "twice); ARCHI_KVA=0 reads every prompt exactly\n",
                             (long long) kva_split, (long long) kva_positions);
        }
    } else if (kva.on && (kva.explicit_on || (n >= kva.min_prompt && !kva_routine && kva_eng.blocked.empty()))) {
        // KVA-8 (observability): a run that was configured for KVA but fell back completely must say so and why,
        // or an operator cannot tell it apart from a run where the feature was never asked for.
        if (kva_why_not == O::kKvaShapeReason)
            std::fprintf(stderr, "architec prefill: KVA configured but NOT applied: this model's shape (%lld layers, %lld experts) "
                                 "is not one KVA was measured on (ARCHI_KVA_ANY_MODEL=1 allows it)\n",
                         (long long) g.n_layers, (long long) g.n_expert);
        else
            std::fprintf(stderr, "architec prefill: KVA configured but NOT applied: %s (prompt %lld positions, "
                                 "min_prompt %lld, suffix %lld, split %lld)\n",
                         kva_why_not != nullptr ? kva_why_not : "not applicable", (long long) n, (long long) kva.min_prompt,
                         (long long) kva_suffix, (long long) kva_split);
    }
    if (next_ != nullptr && !next_->wait(err)) return false;
    ss.ple_prev[0] = prev[0];
    ss.ple_prev[1] = prev[1];
    if (archi::env::get("ARCHI_DBG_NAN") != nullptr) {   // debug: the state the prompt leaves for the token path
        O::gpu_stream_sync(m.cs);
        auto bad = [&](const float* d, int64_t n) {
            std::vector<float> h((size_t) n);
            O::gpu_copy(h.data(), d, (size_t) n * 4);
            int64_t c = 0;
            double mx = 0;
            for (float v : h) { c += !std::isfinite(v); if (std::isfinite(v)) mx = std::max(mx, (double) std::fabs(v)); }
            std::fprintf(stderr, " %lld non-finite (max |x| %.3g)", (long long) c, mx);
        };
        const int64_t last = (n - 1) % m.T;
        std::fprintf(stderr, "architec dbg: prompt end: last residual row");
        bad(m.R + last * O::D, O::D);
        if (ss.ple.ready()) { std::fprintf(stderr, "; PLE history"); bad(ss.ple.hist, (int64_t) O::k_NG_HIST * O::k_NG_HC_DIM); }
        std::fprintf(stderr, "; GDN state 0");
        bad(ss.gdn_state, (int64_t) 64 * 1024);
        std::fprintf(stderr, "\n");
    }
    if (hcf_lines > 0 || O::hcf_env_flag("ARCHI_HC_FUSED_CHECK", false))
        std::fprintf(stderr, "HCF_CHECK_DONE n=%ld\n", hcf_lines);
    if (hcw_lines > 0 || hcw_check)
        std::fprintf(stderr, "HCW_CHECK_DONE n=%ld\n", hcw_lines);
    if (!O::gpu_stream_sync(m.cs)) {
        err = std::string("prefill: ") + O::gpu_last_error();
        return false;
    }
    stats_.ms_total += O::ms_since(t_start);
    if (pt.on) {
        pt.fold();
        double total = 0.0;
        for (double v : pt.ms) total += v;
        std::string line;
        char b[96];
        for (int i = 0; i < O::kPfCount; ++i) {
            if (pt.ms[i] <= 0.0) continue;
            std::snprintf(b, sizeof b, " %s %.0f (%.1f%%)", O::kPfNames[i], pt.ms[i], total > 0 ? 100.0 * pt.ms[i] / total : 0.0);
            line += b;
        }
        std::fprintf(stderr, "architec prefill timing: %lld tokens, GPU timeline %.0f ms, wall %.0f ms, host staging %.0f ms:%s\n",
                     (long long) n, total, O::ms_since(t_start), stats_.ms_experts_host, line.c_str());
        std::fprintf(stderr, "architec prefill timing: host: chunk setup (PLE rows, the expert stream plan) %.0f ms, "
                             "waiting for each chunk %.0f ms, after each chunk (the draft layer, progress) %.0f ms, "
                             "PLE %.0f ms; at each MoE layer: the routing's sync %.0f ms, folding these marks %.0f ms "
                             "(the timing's own cost, charged to 'host grouping'), the grouping %.0f ms\n",
                     host_setup_ms, host_sync_ms, host_chunk_ms, stats_.ms_ple, host_route_ms, host_fold_ms, host_group_ms);
    }
    if (archi::env::get("ARCHI_STATE_HASH_GDN") != nullptr) {   // debug: the GDN states as the prompt path leaves them
        O::gpu_stream_sync(m.cs);
        std::vector<uint8_t> b((size_t) gdn_floats * 4);
        std::string line;
        char h[8];
        for (int64_t i = 0; i < ss.gdn_alloc; ++i) {   // the GDN layers this session owns
            O::gpu_copy(b.data(), ss.gdn_state + (size_t) i * gdn_floats, b.size());
            uint64_t x = 1469598103934665603ull;
            for (uint8_t c : b) x = (x ^ c) * 1099511628211ull;
            std::snprintf(h, sizeof(h), "%04llx ", (unsigned long long) (x & 0xffff));
            line += h;
        }
        std::fprintf(stderr, "architec prefill: GDN_HASH %s\n", line.c_str());
    }
    return true;
    return true;
}

// ======================================================================================================================
// ArcHitecture M7-9 (B4b): the host layers around run(), moved unchanged out of src/prefill/prefill.cpp: the switches,
// the scratch carve (Alloc, carve, init, relayout, release, bytes_needed), the helper share's setup, the MMQ plan and its
// timing, the draft layer's K/V pass.  `O` forwards the engine's gpu / kernels / core / mmq calls and types by name, as for run().
// ======================================================================================================================

// ---- switches (host only) ---------------------------------------------------------------------------------------------
// ARCHI_TEST_PAGEABLE=1 (upstream cfe09ab5) makes every pinned host allocation with a pageable fallback in
// Prefill::init fail, so the fallbacks (what a container's memlock limit forces) run on a PC that can pin - for ASan /
// MALLOC_CHECK_=3 runs.
// #1454 (upstream 199fd1d5, 55dee8ed): `bo` shares `emb`'s storage (carve), which frees T * N floats per chunk.  The
// planner keeps counting them by default, so the auto chunk and the borrowed cache slots (and with them the prompt
// path's bits) stay as before; ARCHI_EMB_REUSE_ACCOUNT=1 lets it use the saved bytes: a larger chunk or more borrowed
// slots where VRAM is the limit (upstream, RTX 3060, IQ3_XXS: chunk 6400 -> 6656, prompt +3.9%).
inline bool env_off(const char* name) {
    const char* v = archi::env::get(name);
    return v != nullptr && std::strtol(v, nullptr, 10) == 0;
}
inline bool env_on(const char* name) {
    const char* v = archi::env::get(name);
    return v != nullptr && std::strtol(v, nullptr, 10) != 0;
}
inline bool emb_reuse_account() {
    static const bool on = [] { const char* v = archi::env::get("ARCHI_EMB_REUSE_ACCOUNT"); return v != nullptr && v[0] == '1'; }();
    return on;
}
inline bool force_pageable() {
    static const bool v = [] { const char* e = archi::env::get("ARCHI_TEST_PAGEABLE"); return e != nullptr && e[0] == '1'; }();
    return v;
}
// The streamed ring: 384 slots when (nearly) every streamed expert is DMA'd from pinned RAM - measured on Q2_0,
// 8192-token chunks: 96 slots 1153 tok/s, 384 1294 (the next layer's experts arrive during its attention half) -
// and 96 when a large share goes through host copies (IQ3_S on 64 GB, a third unpinned: 96 slots 1216, 256 1070 -
// the host copies are the limit and the bigger ring only takes cache slots).  ARCHI_PREFILL_RING overrides.
// On a card with little memory the ring takes at most an eighth of it (384 of IQ3_S's 2.7 MB blobs is 1 GiB, 3% of
// a 32 GB card), so the prompt path's buffers do not crowd out the chunk.  From 8192-token chunks on, up to 512 as
// long as the ring stays within kRingBigBytes (RTX 4070, IQ2_XS's 1.5 MB blobs, a 32K prompt in 8192-token chunks: 384
// slots 1296 tok/s, 512 1364, 768 1376; IQ3_XXS's 2.3 MB blobs, 64K: 384 1043, 512 1034, the ring's slots taken from
// the cache's resident experts).
inline constexpr uint64_t kRingBigBytes = 800ull << 20;
// ArcHitecture M6-W2: own/memory/prefill_stager_b70.hpp (MIT) - the ring rule for a 24 GiB+ card, the stager's deeper
// pinned ring and the non-temporal host copy.  Each has an off switch (=0): the earlier behaviour.
inline bool m6_env_on(const char* name) {
    const char* e = archi::env::get(name);
    return e == nullptr || e[0] == '\0' || std::strtol(e, nullptr, 10) != 0;
}
inline bool m6_ring_own_on() { static const bool on = m6_env_on("ARCHI_M6_RING_OWN"); return on; }
inline bool m6_stager_own_on() { static const bool on = m6_env_on("ARCHI_M6_STAGER_OWN"); return on; }
inline bool m6_stager_nt_on() { static const bool on = m6_env_on("ARCHI_M6_STAGER_NT"); return on; }
inline int m6_ring_target(int ring_max) {   // ARCHI_M6_RING_TARGET: 32..ring_max, default 384
    static const int t = [ring_max] {
        const char* e = archi::env::get("ARCHI_M6_RING_TARGET");
        const long v = (e != nullptr && e[0] != '\0') ? std::strtol(e, nullptr, 10) : 384;
        return (int) std::clamp<long>(v, 32, ring_max);
    }();
    return t;
}
// `dev_mem()`: the current device's memory (read once for each GPU by the caller), asked only when ARCHI_PREFILL_RING is unset
template <class MemFn>
inline int ring_slots(size_t T, uint64_t blob_b, MemFn&& dev_mem, double pinned_share, int ring_override, int ring_max,
                      int64_t stream_all_min, int stage) {
    const char* v = archi::env::get("ARCHI_PREFILL_RING");
    uint64_t mem = 0;
    if (!v) {
        mem = dev_mem();
        if (m6_ring_own_on()) {   // ARCHI_PREFILL_RING (explicit) stays first; the mem/8 cap is inside
            const int r6 = psb::ring_slots_b70(T, blob_b, mem, pinned_share, ring_override, ring_max, m6_ring_target(ring_max));
            return (int64_t) T >= stream_all_min ? r6 : stage;
        }
    }
    const int pinned = (int64_t) T >= 8192 ? (int) std::clamp<uint64_t>(kRingBigBytes / blob_b, 384, 512) : 384;
    int r = v ? (int) std::strtol(v, nullptr, 10) : (ring_override > 0 ? ring_override : pinned_share >= 0.9 ? pinned : 96);
    if (!v) r = (int) std::min<uint64_t>((uint64_t) r, mem / 8 / blob_b);
    const int big = std::clamp<int>(r, 16, ring_max);
    return (int64_t) T >= stream_all_min ? big : stage;
}
// The BF16-weight projections (hyper-connection, SSM alpha/beta, indexer, router, shared gate, PLE key/value) take
// BF16 activations here and FP32 ones in decode.  ARCHI_PREFILL_BF16X2 adds each activation's BF16 remainder as a
// second GEMM (Y = W.hi + W.lo, ~16 mantissa bits; upstream 61638c1, 4e0592b): a router that picks its top 10 from
// the x decode would.  2 = all but the hyper-connection's; 1 = the hyper-connection's too (its activations are 10240
// wide and its up projection writes as much: slower); 0 (the default: it changes the prompt path's numbers) = off.
inline int bf16x2_mode() {
    static const int v = [] {
        const char* e = archi::env::get("ARCHI_PREFILL_BF16X2");
        return e != nullptr ? (int) std::strtol(e, nullptr, 10) : 0;
    }();
    return v;
}
inline bool bf16x2() { return bf16x2_mode() != 0; }
inline bool bf16x2_hc() { return bf16x2_mode() == 1; }
// A small card's prompt chunk is what its buffers leave room for, and every chunk streams the experts again (an
// 8 GB RTX 4070 at a 64K prompt: 2048-token chunks, 291 tok/s against 1,066 with 12 GB).  Two places the buffers
// overlap: the hyper-connection block's rows (xn16, lo, lo16, gated: written and read before a half's GDN, QSA or MoE
// work starts, and xn16 again after it ends) live in the region that work uses (ARCHI_PREFILL_HC_IN_REGION=0: their
// own place); the FP16 experts' input rows (Xs) live in the upper half of their down outputs' rows (Dm), each group's
// down written after its gate/up read them, the rows in ascending order (ARCHI_PREFILL_XS_IN_DM=0: their own place).
// ArcHitecture M5-3b: ARCHI_GPU_GROUP_OWN (default 1): the MoE grouping on the GPU, overlapped with the shared expert;
// ARCHI_PREFILL_CROSS_CHUNK (default 1): one expert-stream issuer across the stream_all chunks of a run.  =0: the legacy paths.
inline bool gpu_group_own_on() { static const bool v = !env_off("ARCHI_GPU_GROUP_OWN"); return v; }
inline bool cross_chunk_on() { static const bool v = !env_off("ARCHI_PREFILL_CROSS_CHUNK"); return v; }
inline bool hc_in_region() { static const bool v = !env_off("ARCHI_PREFILL_HC_IN_REGION"); return v; }
inline bool xs_in_dm() { static const bool v = !env_off("ARCHI_PREFILL_XS_IN_DM"); return v; }
// ARCHI_PREFILL_CPU_SHARE (set_cpu_pool, upstream 978d3558, opt-in there): a chunk below STREAM_ALL_MIN hands the
// decode CPU pool - idle while a prompt is read - the non-resident experts few of its tokens route to, instead of
// streaming them.  `auto` (the default here): the share measured (each layer's CPU time per expert and the GPU's per
// streamed expert, events around its expert work read after the next layer's routing sync, as running means): the
// next layers hand the CPU g / (c + g), where both sides end together, so a GPU that streams faster than the CPU
// computes gives it little.  x: a fixed x.  0: every expert on the GPU.  The CPU rounds differently from the GPU, so
// an answer can differ slightly from the GPU-only one.  Unset, --prefill-cpu-share (set_cpu_share) fixes the share
// where the default arms it: the measured one moves from run to run, and which experts the CPU takes with it, so two
// greedy runs of one prompt parted (2026-10-16, an RTX 4070: logits up to 1.5 apart at the first generated token).
inline double cpu_share_env(double fixed) {   // -1: measured; `fixed` is set_cpu_share's, read at the first call
    static const double v = [fixed] {
        const char* e = archi::env::get("ARCHI_PREFILL_CPU_SHARE");
        if (e == nullptr) return fixed;
        if (std::strcmp(e, "auto") == 0) return -1.0;
        return std::clamp(std::strtod(e, nullptr), 0.0, 1.0);
    }();
    return v;
}
// Step 4 of the prompt-speed plan: the experts the arena could not pin (a third of the streamed ones on IQ3_S) are
// copied into pinned buffers by the stager's threads, ahead of the launches.  Copied in line by the launching thread they
// left the GPU without queued work while each ~2 MB memcpy ran (~15 s of a 32K prompt on IQ3_S).
inline bool stager_sleep() {
    static const bool on = [] {
        const char* v = archi::env::get("ARCHI_STAGER_SLEEP");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}
// The int8 products' group scratch (GU, H, Hq) holds one group's rows instead of the chunk's T x K when the group
// cap is on (Prefill::set_group_cap: the chunk's planner, where the chunk-sized buffers do not fit the cache): a
// group of up to MMQ_GROUP experts ends early when its rows would pass the cap (an expert alone has up to T rows,
// so at least T).  Chunk-sized, GU/H/Hq took 0.69 GB of an 8192-token chunk's buffers and kept a 12 GB card
// (RTX 4070) at that chunk for a 32K prompt; capped at a chunk's rows / 8 they take 0.1 GB.  Off where the
// chunk-sized buffers fit: the smaller groups cost launches (B70, 1K: prefill 1167 -> 1039 tok/s), and a group's
// tile shape rounds its sums, so the answer can differ from the uncapped run's.  ARCHI_MMQ_GROUP_CAP=0 / 1: never /
// always.
inline bool group_cap_on(bool g_group_cap) {
    static const int env = [] { const char* v = archi::env::get("ARCHI_MMQ_GROUP_CAP"); return v == nullptr ? -1 : (*v != '0' ? 1 : 0); }();
    return env < 0 ? g_group_cap : env != 0;
}
// The MMQ products read a resident expert where it is, in its cache slot, through a pointer table (upstream 7d9b50dc's
// ARCHI_MMQ_DIRECT; XeStrata's int8 products read no byte past a matrix, so no guard): it is no longer copied into
// the group's buffer or ring slot first.  The same bytes are read, so the same answers.  ARCHI_MMQ_TAB=0: copied, as
// before.
inline bool mmq_tab_on() {
    static const bool on = [] {
        const char* v = archi::env::get("ARCHI_MMQ_TAB");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}
// ARCHI_PREFILL_MMQ: 0 the FP16 path, 1 the int8 products in every layer that takes them; unset, each chunk's layer
// by its experts' rows against what this GPU measured (int8_rows_below).
inline int mmq_env() {
    const char* env = archi::env::get("ARCHI_PREFILL_MMQ");
    return env == nullptr || env[0] == '\0' ? -1 : (int) std::strtol(env, nullptr, 10);
}
template <class O> inline bool mmq_wanted() {
    return !archi_own::cvec_tap_q4::tap_mode_active() && O::mmq_chosen() && mmq_env() != 0;
}
// ArcHitecture P29-2 (ARCHI_PREFILL_HC_FUSED etc.): the hc read's up product and mix in one kernel.  The conditions that
// do not change between half-layers; `why` says what is missing (empty: on)
inline bool hcf_env_flag(const char* name, bool dflt) {
    const char* e = archi::env::get(name);
    return e == nullptr ? dflt : e[0] != '0';
}
template <class O> inline bool hcf_static_ok(bool hc_own, std::string& why) {
    if (!hcf_env_flag("ARCHI_PREFILL_HC_FUSED", true)) { why = "ARCHI_PREFILL_HC_FUSED=0"; return false; }
    if (!hc_own) { why = "ARCHI_PREFILL_HC_OWN=0"; return false; }
    if (bf16x2()) { why = "ARCHI_PREFILL_BF16X2 is set"; return false; }
    if (!O::k_xmx_available(O::k_XmxType::bf16)) { why = "no bf16 XMX"; return false; }
    if (std::strncmp(O::Gemm::path(), "XeStrata", 8) != 0) { why = "the up product goes through oneMath"; return false; }
    why.clear();
    return true;
}

// ---- ARCHI_PREFILL_TIMING=1: the prompt path's GPU time by phase -------------------------------------------------------
// Events are recorded on the compute stream in order; the time between two consecutive marks is charged to the phase of
// the first, so a gap where the GPU waits (for the host's expert grouping, or for an expert's copy) lands on the phase
// that was waiting.  Events are reused: the marks are folded at every MoE layer's host sync, after which all of them have
// completed.  The folding itself (a query per mark, ~500 a layer at 32K tokens) is host time while the GPU is idle: it
// lands on 'host grouping' (2.7 s of a 32K prompt on a B70, where the grouping is 25 ms) and the host line gives it apart.
// The wait for the first chunk's PLE rows (ple_land, read from the SSD beside layer 0) lands on layer 0's 'hc write'.
enum PfPhase { kPfStart, kPfHc, kPfGdn, kPfQsa, kPfQsaIdx, kPfQsaSel, kPfQsaAttn, kPfRouter, kPfHostGroup, kPfGather,
               kPfWaitCopy, kPfDequant, kPfGemmGU, kPfGemmD, kPfCombine, kPfPle, kPfKvStage, kPfGdnConv, kPfGdnRec, kPfGdnOut,
               kPfHcWrite, kPfCount };
inline constexpr const char* const kPfNames[kPfCount] = {"embed+steps", "hc read", "gdn", "qsa proj", "qsa indexer", "qsa select",
                                        "qsa attn", "router+shared", "host grouping", "gather", "wait copy", "dequant",
                                        "gemm gate/up", "gemm down", "combine", "ple", "kv stage", "gdn conv+gates",
                                        "gdn recurrence", "gdn out proj", "hc write"};
template <class E>   // E: Event, Stream, event_create / event_record / event_elapsed_ms / event_destroy
struct PfTimerT {
    bool on = env_on("ARCHI_PREFILL_TIMING");
    std::vector<typename E::Event*> ev;
    std::vector<int> ph;
    size_t used = 0;
    double ms[kPfCount] = {};
    void mark(int phase, typename E::Stream s) {
        if (!on) return;
        if (used == ev.size()) {
            typename E::Event* e = nullptr;
            E::event_create(&e, true);
            ev.push_back(e);
            ph.push_back(0);
        }
        ph[used] = phase;
        E::event_record(ev[used], s);
        ++used;
    }
    // every recorded mark has completed (the stream was synchronized): charge the gaps, keep the last mark
    void fold() {
        if (!on || used < 2) return;
        for (size_t i = 0; i + 1 < used; ++i) {
            float t = 0.0f;
            if (E::event_elapsed_ms(&t, ev[i], ev[i + 1])) ms[ph[i]] += t;
        }
        std::swap(ev[0], ev[used - 1]);
        std::swap(ph[0], ph[used - 1]);
        used = 1;
    }
    // ArcHitecture M5-3b: the marks recorded so far, and a fold of only the first n of them (all complete: an event
    // recorded after the n-th on the same stream has been waited for); the marks after them stay queued for a later fold
    size_t n_recorded() const { return used; }
    void fold_upto(size_t n) {
        if (!on || n < 2 || n > used) return;
        for (size_t i = 0; i + 1 < n; ++i) {
            float t = 0.0f;
            if (E::event_elapsed_ms(&t, ev[i], ev[i + 1])) ms[ph[i]] += t;
        }
        std::rotate(ev.begin(), ev.begin() + (std::ptrdiff_t) (n - 1), ev.begin() + (std::ptrdiff_t) used);
        std::rotate(ph.begin(), ph.begin() + (std::ptrdiff_t) (n - 1), ph.begin() + (std::ptrdiff_t) used);
        used -= n - 1;
    }
    ~PfTimerT() {
        for (typename E::Event* e : ev) E::event_destroy(e);
    }
};

// ---- the projections the layer walk calls ------------------------------------------------------------------------------
template <class O, class LV>
inline const typename O::core_WeightRef* need(const LV& v, const char* suffix, std::string& err) {
    const typename O::core_WeightRef* r = v.get(suffix);
    if (!r) err = v.name(suffix) + " is missing";
    return r;
}
template <class O, class GemmT, class WR>
inline bool native_proj(GemmT& gm, const WR* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
                        std::string& err, int64_t ldy = 0) {
    if (!w->native_data) { err = "prefill: " + name + " has no native GGUF blocks (run with --native)"; return false; }
    gm.native(X, w->native_type, w->native_data, Y, T, w->ne1, w->ne0, ldy);
    return true;
}
template <class O, class GemmT, class WR>
inline bool bf16_proj(GemmT& gm, const WR* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
                      std::string& err, int64_t ldy = 0, const uint16_t* X_lo = nullptr) {
    if (w->kind != O::core_WeightKind::Bf16InF32 || !w->data) { err = "prefill: " + name + " is not a resident BF16 tensor"; return false; }
    gm.bf16(X, (const uint16_t*) w->data, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy);
    if (X_lo) gm.bf16(X_lo, (const uint16_t*) w->data, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy, true);
    return true;
}

// ---- the scratch allocation and the carve ------------------------------------------------------------------------------
// Either cudaMalloc (owned, freed with the object) or a bump allocation from a borrowed region; with no base and
// no region it only counts, which is how `bytes_needed` sizes the region.
template <class O>
struct Alloc {
    uint8_t* base = nullptr;
    uint64_t cap = 0, used = 0;
    uint64_t failed_bytes = 0;          ///< the take that could not be allocated; the failure message names it
    bool count_only = false;
    std::vector<void*>* owned = nullptr;
    template <typename T> T* take(size_t n, bool& ok) {
        const uint64_t bytes = ppl::ScratchAlloc::bytes_of(n, sizeof(T));   // ArcHitecture M7-4: the planner's rule
        if (count_only) { used += bytes; return nullptr; }
        if (base != nullptr) {
            if (used + bytes > cap) { ok = false; failed_bytes = bytes; return nullptr; }
            T* p = reinterpret_cast<T*>(base + used);
            used += bytes;
            return p;
        }
        void* p = nullptr;
        if (!O::gpu_alloc_device(&p, bytes)) { ok = false; failed_bytes = bytes; return nullptr; }
        owned->push_back(p);
        used += bytes;
        return (T*) p;
    }
};
// upstream 4a9b9041 (#796): what a failed carve had and wanted, for the "do not fit" error
template <class O>
inline std::string fit_failure(const Alloc<O>& o) {
    size_t fb = 0, tb = 0;
    const bool known = O::gpu_mem_info(&fb, &tb);
    return " (" + (known ? std::to_string(fb >> 20) + " of " + std::to_string(tb >> 20) + " MiB free at the failure; "
                         : std::string()) +
           std::to_string(o.used >> 20) + " MiB taken, the failing buffer wanted " + std::to_string(o.failed_bytes >> 20) +
           " MiB)";
}
template <class T> inline T* at(uint8_t* base, uint64_t off) {
    return base != nullptr && off != ppl::kNone ? reinterpret_cast<T*>(base + off) : nullptr;
}
// the staging pool of a streamed session: every page of one layer (same sequence in init and bytes_needed)
// ARCHI_KV_STAGE_OWN (A/B only): the staging pool gets its own allocation instead of borrowed expert slots, so a
// streamed run lends the prompt path exactly the slots a resident one does (a lent expert runs on the CPU, which
// rounds differently: without this an A/B compares two expert placements as well as two KV placements)
inline bool stage_own() { static const bool v = archi::env::get("ARCHI_KV_STAGE_OWN") != nullptr; return v; }
template <class O>
inline typename O::k_QsaShapes qsa_shapes_of(const typename O::core_ModelGeometry& g) {
    typename O::k_QsaShapes s = O::k_qsa_real_shapes();
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    return s;
}
template <class O>
inline ppl::KvStageIn kv_stage_in(const typename O::core_SessionState& ss, const typename O::k_QsaShapes& s) {
    const typename O::core_QsaState& q0 = ss.qsa_states[ss.qsa_primary()];
    ppl::KvStageIn in;
    in.kv_mode = q0.kv_mode;
    in.hybrid = q0.kv_hybrid; in.q4 = q0.kv_q4; in.int8 = q0.kv_int8;
    in.rows = (size_t) q0.n_pages * s.n_head_kv * s.page_size;
    in.head_dim = (size_t) s.head_dim;
    if (q0.kv_hybrid || q0.kv_q4) in.q4_bytes_per_head = (size_t) O::k_kv_q4_bytes_per_head((int) s.head_dim);
    return in;
}
template <class O>
inline void take_stage(Alloc<O>& o_borrowed, const typename O::core_SessionState& ss, const typename O::k_QsaShapes& s,
                       typename O::k_KvHostPools& st, bool& ok) {
    const ppl::KvStageIn in = kv_stage_in<O>(ss, s);
    if (in.kv_mode != 1) return;
    if (stage_own() && o_borrowed.count_only) return;
    Alloc<O> own;
    own.owned = o_borrowed.owned;
    Alloc<O>& o = stage_own() ? own : o_borrowed;
    // the takes and their order are the planner's (K8V4: the three runs of kKvHybrid; pools_of() then reads the hybrid pools)
    for (const ppl::KvStageTake& t : ppl::kv_stage_takes(in)) {
        uint8_t* p = o.template take<uint8_t>((size_t) (t.n * t.elem), ok);
        switch (t.field) {
            case 0: st.k_q = reinterpret_cast<int8_t*>(p); break;
            case 1: st.k_scale = reinterpret_cast<uint16_t*>(p); break;
            case 2: st.v_q4 = p; break;
            case 3: st.k_q4 = p; break;
            case 4: st.v_q = reinterpret_cast<int8_t*>(p); break;
            case 5: st.v_scale = reinterpret_cast<uint16_t*>(p); break;
            case 6: st.k_pool = reinterpret_cast<uint16_t*>(p); break;
            default: st.v_pool = reinterpret_cast<uint16_t*>(p); break;
        }
    }
}
// The carve's inputs for a chunk of T tokens: what this engine knows (the MMQ plan, the switches, the int8 row sizes).
// The sizes and the offsets (the attention / MoE halves' shared region, the experts' group, bytes_needed) are computed in
// own/runtime/prefill_planner_b70.hpp, the take sequence unchanged.
template <class O>
inline ppl::QsaIn qsa_in(int64_t cap, int64_t max_blocks, int64_t sel_batch, int64_t attn_batch, const typename O::k_QsaShapes& s) {
    ppl::QsaIn q;
    q.cap = cap; q.max_blocks = max_blocks; q.sel_batch = sel_batch; q.attn_batch = attn_batch;
    q.attn_scratch_floats = (uint64_t) O::k_qsa_decode_attn_scratch_floats(cap, s);
    return q;
}
template <class O>
inline ppl::CarveIn make_carve_in(size_t T, int64_t n_expert, const ppl::QsaIn& qsa) {
    const ppl::MmqPlan& mp = O::u_mmq_plan();
    ppl::CarveIn in;
    in.T = T;
    in.dims = ppl::Dims{O::N, O::HC, O::D, O::LR, O::K, O::C, O::ZV, O::HV};
    in.n_expert = n_expert;
    in.qsa = qsa;
    in.mmq_any = mp.any; in.mmq_fallback = mp.fallback;
    in.xs_in_dm = xs_in_dm(); in.hc_in_region = hc_in_region(); in.bf16x2_hc = bf16x2_hc();
    in.group_cap = O::group_cap_on();
    if (mp.any) {
        in.q8_x_bytes = (uint64_t) O::mmq_q8_bytes((int64_t) (T * O::K), O::N);
        in.q8_h_bytes = (uint64_t) O::mmq_q8_bytes((int64_t) in.gr_rows(), 512);
    }
    in.group.stream_all_chunk = (int64_t) T >= O::STREAM_ALL_MIN;
    in.group.expert_group = O::g_expert_group; in.group.gu_elems = O::GU_ELEMS; in.group.d_elems = O::D_ELEMS;
    in.group.mmq_group = O::MMQ_GROUP; in.group.gu_max = mp.gu_max; in.group.d_max = mp.d_max;
    return in;
}

// THE ATTENTION HALF AND THE MoE HALF SHARE THEIR BUFFERS.  A layer runs its attention (GDN or QSA), writes it back
// into the residual, and only then its MoE, so the three sets of scratch are never live at once: one region the size
// of the largest holds them all.  That is ~260 KB of the ~680 KB a prompt token cost - which is what lets a chunk
// grow (every expert is streamed once per chunk, so a bigger chunk streams fewer bytes per token).  The sizes are
// counted with the same `take` sequence `init` uses; a mismatch makes `init` fail with "do not fit", never overlap.
// Every device buffer of a chunk of T tokens, from the Alloc `o` (after the GEMM scratch and workspace): `init`
// once, and `relayout` for a request's own chunk.  The order is `bytes_needed`'s.
template <class O, class Impl>
inline bool carve(Impl& m, size_t T, Alloc<O>& o) {
    constexpr int64_t N = O::N, HC = O::HC, D = O::D, LR = O::LR, K = O::K;
    const auto& g = *m.g;
    auto& ss = *m.ss;
    bool ok = true;
    // xn: the row scales only (F-1, gr_norm_rs: the FP32 normalized rows are not kept; a T x D buffer was 335 MB of
    // the borrowed cache slots at an 8192-token chunk)
    m.emb = o.template take<float>(T * N, ok); m.R = o.template take<float>(T * D, ok); m.xn = o.template take<float>(T * HC, ok);
    auto take_hc = [&](Alloc<O>& h) {
        m.xn16 = h.template take<uint16_t>(T * D, ok); m.lo = h.template take<float>(T * LR, ok);
        m.lo16 = h.template take<uint16_t>(T * LR, ok);
        m.gated = h.template take<float>(T * D, ok);
        if (bf16x2_hc()) { m.xn16_lo = h.template take<uint16_t>(T * D, ok); m.lo16_lo = h.template take<uint16_t>(T * LR, ok); }
    };
    if (!hc_in_region()) take_hc(o);
    m.inj = o.template take<float>(T * HC, ok);
    m.mixed = o.template take<float>(T * N, ok); m.mixed_bf = o.template take<uint16_t>(T * N, ok);
    m.mixed_h = o.template take<uint16_t>(T * N, ok);
    // the embedding rows are dead once gr_broadcast has read them on m.cs; the half outputs written into bo come after
    // it on the same in-order queue (the GEMMs' too)
    m.bo = m.emb;
    if (bf16x2()) m.mixed_bf_lo = o.template take<uint16_t>(T * N, ok);
    m.steps_dev = o.template take<int32_t>(T * O::k_kStepCount, ok);
    const typename O::k_QsaShapes s = qsa_shapes_of<O>(g);
    m.cap = O::k_qsa_selection_width(O::k_kTopkMaxCells, s);
    m.max_blocks = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    // One region for the attention half's and the MoE half's scratch (and the hc rows with hc_in_region), and one allocation
    // for the experts' group: laid out by the planner (own/runtime/prefill_planner_b70.hpp) as offsets, 256-byte aligned.
    ppl::CarveIn carve_in = make_carve_in<O>(T, m.g->n_expert, qsa_in<O>(m.cap, m.max_blocks, m.sel_batch, m.attn_batch, s));
    if (const int64_t req = m9_sel_batch_request(); req > 256) {   // M9-1 P1: a larger select batch inside the region the carve already has
        m.sel_batch = ppl::m9_clamp_sel_batch(carve_in, req);
        carve_in.qsa.sel_batch = m.sel_batch;
    }
    const ppl::CarvePlan cp = ppl::carve_plan(carve_in);
    {
        uint8_t* base = o.template take<uint8_t>((size_t) cp.region_bytes, ok);
        m.region = base;
        m.region_bytes = cp.region_bytes;
        if (hc_in_region()) {
            m.xn16 = at<uint16_t>(base, cp.hc.xn16); m.lo = at<float>(base, cp.hc.lo); m.lo16 = at<uint16_t>(base, cp.hc.lo16);
            m.gated = at<float>(base, cp.hc.gated);
            if (bf16x2_hc()) { m.xn16_lo = at<uint16_t>(base, cp.hc.xn16_lo); m.lo16_lo = at<uint16_t>(base, cp.hc.lo16_lo); }
        }
        m.qkv = at<float>(base, cp.gdn.qkv); m.z = at<float>(base, cp.gdn.z); m.ab = at<float>(base, cp.gdn.ab);
        m.gate = at<float>(base, cp.gdn.gate); m.beta = at<float>(base, cp.gdn.beta); m.hbuf = at<float>(base, cp.gdn.hbuf);
        m.y = at<float>(base, cp.gdn.y); m.y_h = at<uint16_t>(base, cp.gdn.y_h);
        m.Kc = at<float>(base, cp.qsa.Kc); m.Vc = at<float>(base, cp.qsa.Vc); m.Qf = at<float>(base, cp.qsa.Qf);
        m.q = at<float>(base, cp.qsa.q); m.idx_raw = at<float>(base, cp.qsa.idx_raw); m.q_idx = at<float>(base, cp.qsa.q_idx);
        m.attn = at<float>(base, cp.qsa.attn); m.attn_h = at<uint16_t>(base, cp.qsa.attn_h);
        m.sel_ids = at<int32_t>(base, cp.qsa.sel_ids); m.sel_scores = at<float>(base, cp.qsa.sel_scores);
        m.attn_scratch = at<float>(base, cp.qsa.attn_scratch);
        m.logits = at<float>(base, cp.moe.logits); m.w = at<float>(base, cp.moe.w); m.ids = at<int32_t>(base, cp.moe.ids);
        m.slot_dev = at<int32_t>(base, cp.moe.slot); m.src_dev = at<int32_t>(base, cp.moe.src);
        m.GU = at<float>(base, cp.moe.GU);
        m.Dm = at<float>(base, cp.moe.Dm);
        m.sgate = at<float>(base, cp.moe.sgate); m.sup = at<float>(base, cp.moe.sup); m.sh_h = at<uint16_t>(base, cp.moe.sh_h);
        m.shared = at<float>(base, cp.moe.shared); m.sg = at<float>(base, cp.moe.sg);
        // the experts' rows: FP16 (Xs, Hh; Xs in Dm's upper half) or int8 (Xq, H, Hq), at the same place
        m.Xs = at<uint16_t>(base, cp.moe.Xs); m.Hh = at<uint16_t>(base, cp.moe.Hh);
        m.Xq = at<uint8_t>(base, cp.moe.Xq); m.H = at<float>(base, cp.moe.H); m.Hq = at<uint8_t>(base, cp.moe.Hq);
        if (base == nullptr) ok = false;
    }
    // the experts' group: FP16 (dq_gu, dq_d) and int8 (grp_gu, grp_d) at one place
    m.dq_gu = m.dq_d = nullptr;
    m.grp_gu = m.grp_d = m.mring = nullptr;
    if (cp.group.bytes != 0) {
        uint8_t* group = o.template take<uint8_t>((size_t) cp.group.bytes, ok);
        if (group == nullptr) ok = false;
        if (ok) {
            m.dq_gu = at<uint16_t>(group, cp.group.dq_gu); m.dq_d = at<uint16_t>(group, cp.group.dq_d);
            m.grp_gu = at<uint8_t>(group, cp.group.grp_gu); m.grp_d = at<uint8_t>(group, cp.group.grp_d);
        }
    }
    m.xb_dev = o.template take<int32_t>((size_t) m.g->n_expert + 1, ok);
    if (O::u_mmq_plan().any) {
        m.ids_identity = o.template take<int32_t>(T * K, ok);
        m.ids_rel = o.template take<int32_t>(T * K, ok);
        // the bounds: n + 1 absolute, then MMQ_GROUP + 1 relative a group; a group may hold one expert (the rows cap)
        m.bounds_dev = o.template take<int32_t>((size_t) (m.g->n_expert + 1 + m.g->n_expert * (O::MMQ_GROUP + 1)), ok);
        m.tab_dev = o.template take<int32_t>((size_t) (4 * m.g->n_expert), ok);
        if ((int64_t) T < O::STREAM_ALL_MIN) m.mring = o.template take<uint8_t>(O::MMQ_RING * O::MMQ_SLOT(), ok);
        m.mgrp_live[0] = m.mgrp_live[1] = false;
        // (written at every run's start, not here: when serving, these are live expert-cache slots until a request
        // lends them - a write now would corrupt a resident expert)
        if (!m.mmq_ctx) m.mmq_ctx = std::make_unique<typename O::mmq_Context>();
    }
    m.ring = O::ring_slots(T);
    if (o.base == nullptr && m.ring > 0) {
        // OWNED buffers: the ring in ONE allocation (upstream 4a9b9041).  384 separate 2.7 MiB allocations took
        // 1,556 MiB on an RTX 4070 (each rounded up to its 2 MiB pages), one of the same total 1,038.  A borrowed
        // region keeps its per-slot layout (and so its price, `bytes_needed`: the loans' slot counts do not move).
        uint8_t* ring_base = o.template take<uint8_t>((size_t) m.ring * O::MMQ_SLOT(), ok);   // slots 256-byte aligned, as alone
        for (int i = 0; ok && i < m.ring; ++i) {
            m.stage_dev[i] = ring_base + (size_t) i * O::MMQ_SLOT();
            m.stage_live[i] = false;                    // a new buffer: nothing of an earlier layout to wait for
            m.used_of[i] = i;
        }
    } else {
        for (int i = 0; i < m.ring; ++i) {
            m.stage_dev[i] = o.template take<uint8_t>((size_t) O::MAXBLOB(), ok);
            m.stage_live[i] = false;                    // a new buffer: nothing of an earlier layout to wait for
            m.used_of[i] = i;
        }
    }
    m.ple_emb = o.template take<float>(T * N, ok);
    m.ple_norm = o.template take<float>((size_t) O::k_NG_HC_DIM, ok);
    take_stage<O>(o, ss, s, m.stage, ok);
    m.T = (int64_t) T;
    return ok;
}

// Prefill::init: the stage's range, the hand-off and token buffers, the ring's events and the stager, the host tables, the GEMM
// scratch, then the carve (`next`: the next stage's link, or null)
template <class O, class Impl, class Stats, class Link>
inline bool init(Impl& m, Stats* stats, int64_t& stage_lb, int64_t& stage_le, Link* next, const typename O::core_WeightTable& wt,
                 const typename O::core_ModelGeometry& g, typename O::core_SessionState& ss, typename O::core_ExpertSource* src,
                 const typename O::core_ExpertCache* cache, const int32_t* host_res, int64_t chunk, void* stream, std::string& err,
                 void* borrow, uint64_t borrow_bytes) {
    constexpr int64_t N = O::N, HC = O::HC, D = O::D, LR = O::LR, K = O::K;
    using Stager = typename O::Stager;
    m.wt = &wt; m.g = &g; m.ss = &ss; m.src = src; m.cache = cache; m.host_res = host_res;
    m.T = chunk; m.cs = stream; m.stats = stats;
    if (g.n_embd != N || g.hc != HC || g.hc_lr != LR || g.n_expert < 1 || ss.k != K) {
        err = "prefill: geometry differs from the artifact's"; return false;
    }
    m.device = O::core_current_device();
    if (stage_le < 0) stage_le = g.n_layers;
    if (stage_lb < 0 || stage_lb >= stage_le || stage_le > g.n_layers || (stage_le < g.n_layers) != (next != nullptr)) {
        err = "prefill: the stage's layer range is wrong";
        return false;
    }
    for (int b = 0; next != nullptr && b < 2; ++b)
        if (!m.hand[b] && !O::gpu_alloc_host((void**) &m.hand[b], (size_t) chunk * D * 4)) {
            err = "prefill: the layer split's hand-off buffers";
            return false;
        }
    if (next != nullptr && O::handoff_pipe_pieces() > 0 && m.hand_pieces == 0) {   // events only: no device memory
        bool ok = true;
        auto make = [](auto*& e) { return e != nullptr || O::gpu_event_create(&e); };
        for (int b = 0; b < 2; ++b) {   // (a retry after a failed init keeps the events it made)
            ok = ok && make(m.hand_done[b]);
            for (int i = 0; ok && i < O::handoff_pipe_pieces(); ++i) ok = make(m.hand_ev[b][i]);
        }
        if (!ok) { err = "prefill: the layer split's hand-off events (ARCHI_HANDOFF_PIPE)"; return false; }
        m.hand_pieces = O::handoff_pipe_pieces();
    }
    if (m.tok_dev == nullptr) {
        if (!O::gpu_alloc_device((void**) &m.tok_dev, (size_t) chunk * sizeof(int32_t))) {
            err = "prefill: the token id buffer";
            return false;
        }
        m.owned.push_back(m.tok_dev);
        m.tok_host.resize((size_t) chunk);
        m.tok_up.init((size_t) chunk);
    }
    m.copy = O::gpu_stream_create_copy();
    if (!m.copy) { err = "prefill: copy stream"; return false; }
    const size_t T = (size_t) chunk;
    m.T_max = chunk;
    m.borrowed = borrow != nullptr;
    bool ok = true;
    // M7-5 (A5): create only the events the active ring needs (e.g. 384 instead of RING_MAX=1024); carve() tops up if
    // ring grows later.  Fixed pointer arrays never reallocate, and release() destroys every non-null entry.
    const int init_ring = std::clamp(O::ring_slots(T), 16, (int) O::RING_MAX);
    for (int i = 0; i < init_ring; ++i) {
        if (!m.copied[i] && !O::gpu_event_create(&m.copied[i])) ok = false;
        if (!m.used[i] && !O::gpu_event_create(&m.used[i])) ok = false;
    }
    for (int p = 0; p < 2; ++p)
        if (!m.mgrp_used[p] && !O::gpu_event_create(&m.mgrp_used[p])) ok = false;
    if (!m.stager) {
        m.stager_host = std::make_unique<typename O::StagerHost>();
        m.stager_host->device = O::core_current_device();
        m.stager_host->nt = m6_stager_nt_on();
        m.stager = std::make_unique<Stager>();
        const int hw = (int) std::thread::hardware_concurrency();
        const char* stv = archi::env::get("ARCHI_STAGER_THREADS");   // D-5: the host copy threads of unpinned blobs
        // The GGUF read in place (the low-RAM mode): most of a chunk's blobs are page faults on the SSD, so the copies
        // need many reads in flight (upstream 361537b: 32 threads and a 128-deep ring, measured on an RTX 5070 / NVMe
        // PC).  Here as many threads as the CPU has, up to 32, and a ring 4 x as deep; every other source keeps
        // the defaults.
        bool files = false;
        for (int64_t l = 0; src != nullptr && !files && l < g.n_layers; ++l)
            for (int64_t e = 0; !files && e < g.n_expert; ++e) files = src->transient(l, e);
        // #1353 (upstream 83a7dbc0): ... but a source answers transient() for every blob it copies out of the GGUF,
        // including the ones whose pages are already in the page cache (a Q8 pack on a big-RAM box with a warm cache).
        // Those copies are memcpy from RAM, where 32 threads and a 128-deep ring ran 4-7x slower than the defaults.  So
        // ask the OS: the SSD profile only when fewer than 90% of a sample of the blobs' pages are resident (-1: it
        // cannot tell, keep it).
        if (files && !stv) {
            const char* ev = archi::env::get("ARCHI_STAGER_SSD");   // 1 / 0: force the profile (A/B, support)
            if (ev != nullptr && ev[0] != '\0') files = ev[0] != '0';
            else if (const double warm = src->cached_share(256); warm >= 0.9) {
                files = false;
                std::fprintf(stderr, "prefill: the GGUF experts are %.0f%% in the page cache; the stager takes the RAM profile\n",
                             warm * 100.0);
            }
        }
        const int threads = stv ? std::clamp((int) std::strtol(stv, nullptr, 10), 1, 32)
                          : files ? std::clamp(hw, 4, 32) : std::max(2, std::min(4, hw / 4));
        if (files && archi::env::get("ARCHI_STAGER_RING") == nullptr) m.stager->kRing = 4 * threads;
        // ArcHitecture M6-W2: the RAM profile's pinned ring 32 deep (ARCHI_STAGER_RING and the SSD profile stay as they were);
        // the thread count and ARCHI_STAGER_SLEEP are untouched (M6-Diag: 12 threads + sleep 0 was slower)
        if (!files && archi::env::get("ARCHI_STAGER_RING") == nullptr && m6_stager_own_on())
            m.stager->kRing = psb::stager_k_ring_b70(m.stager->kRing, files);
        {
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true))
                std::fprintf(stderr, "architec prefill: M6 pipeline ring=%d stager_kRing=%d stager_nt=%d(avx512=%d)\n",
                             O::ring_slots(T), m.stager->kRing, (int) (m6_stager_nt_on() && psb::have_avx512_runtime()),
                             (int) psb::have_avx512_runtime());
        }
        if (!m.stager->init(O::stager_ops(m.stager_host.get()), (size_t) O::MAXBLOB(), threads)) ok = false;
    }
    m.steps_host.resize(T * O::k_kStepCount);
    m.steps_up.init(T * O::k_kStepCount);
    m.ids_host.resize(T * K); m.slot_host.resize(T * K); m.src_host.resize(T * K); m.cnt.resize(m.g->n_expert); m.off.resize(m.g->n_expert + 1);
    for (int b = 0; b < 2; ++b) {
        if (!m.ple_emb_host[b] &&
            (force_pageable() || !O::gpu_alloc_host((void**) &m.ple_emb_host[b], (size_t) T * N * 4))) {
            m.ple_pageable[b].resize(T * N);          // pageable: the upload is staged before it returns
            m.ple_emb_host[b] = m.ple_pageable[b].data();
        }
        if (!m.ple_copied[b] && !O::gpu_event_create(&m.ple_copied[b]))
            ok = false;
        m.ple_rows[b].resize(T * O::k_PLE_N_HEADS);
    }
    if (ss.qsa_states[ss.qsa_primary()].kv_mode == 1) {   // KV streaming: the staging pool's identity page table
        const int64_t pages = ss.qsa_states[ss.qsa_primary()].n_pages;
        std::vector<int32_t> ident((size_t) pages);
        for (int64_t i = 0; i < pages; ++i) ident[(size_t) i] = (int32_t) i;
        if (!O::gpu_alloc_device((void**) &m.ident_table, ident.size() * 4) ||
            !O::gpu_copy(m.ident_table, ident.data(), ident.size() * 4))
            ok = false;
        else
            m.owned.push_back(m.ident_table);
    }
    if (!ok) { err = "prefill: host buffers or events for a chunk of " + std::to_string(chunk) + " tokens"; return false; }
    Alloc<O> o;
    o.base = (uint8_t*) borrow;
    o.cap = borrow_bytes;
    o.owned = &m.owned;
    {
        uint16_t* gs = o.template take<uint16_t>((size_t) O::GEMM_SCRATCH, ok);
        if (!ok) { err = "prefill: GEMM scratch does not fit"; return false; }
        m.gemm.init_external(stream, gs, O::GEMM_SCRATCH);
    }
    if (!carve<O>(m, T, o)) {
        err = "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit" + fit_failure(o);
        return false;
    }
    return true;
}

// Prefill::relayout: the next request's chunk, carved again from its own borrowed region
template <class O, class Impl>
inline bool relayout(Impl& m, int64_t chunk, void* borrow, uint64_t borrow_bytes, std::string& err) {
    if (!m.borrowed || borrow == nullptr || chunk <= 0 || chunk > m.T_max) {
        err = "prefill: relayout needs borrowed buffers and a chunk of at most " + std::to_string(m.T_max);
        return false;
    }
    if (!O::gpu_stream_sync(m.cs) || !O::gpu_stream_sync(m.copy)) {
        err = "prefill: relayout: the stream failed";
        return false;
    }
    bool ok = true;
    Alloc<O> o;
    o.base = (uint8_t*) borrow;
    o.cap = borrow_bytes;
    o.owned = &m.owned;
    uint16_t* gs = o.template take<uint16_t>((size_t) O::GEMM_SCRATCH, ok);
    if (ok) m.gemm.rebind(gs, O::GEMM_SCRATCH);
    if (!ok || !carve<O>(m, (size_t) chunk, o)) {
        err = "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit" + fit_failure(o);
        return false;
    }
    return true;
}

// Prefill::release: the stager first, the streams drained, then every event and buffer this object made
template <class O, class Impl>
inline void release(Impl& m) {
    m.stager.reset();
    if (m.cs) O::gpu_stream_sync(m.cs);
    if (m.copy) O::gpu_stream_sync(m.copy);
    if (m.dqg_ptrs) { O::gpu_free(m.dqg_ptrs); m.dqg_ptrs = nullptr; }
    if (m.grp_scratch) { O::gpu_free(m.grp_scratch); m.grp_scratch = nullptr; }   // ArcHitecture M5-3b
    if (m.ev_cnt) { O::gpu_event_destroy(m.ev_cnt); m.ev_cnt = nullptr; }
    m.steps_up.release();
    m.tok_up.release();
    m.draft_tok_up.release();
    m.emb_up.release();
    for (float* p : {m.cpu_x, m.cpu_rows})
        if (p) O::gpu_free(p);
    for (auto* e : m.cpu_ev)
        if (e) O::gpu_event_destroy(e);
    for (auto* e : m.cpu_wall)
        if (e) O::gpu_event_destroy(e);
    for (int i = 0; i < O::RING_MAX; ++i) {
        if (m.copied[i]) O::gpu_event_destroy(m.copied[i]);
        if (m.used[i]) O::gpu_event_destroy(m.used[i]);
    }
    for (int b = 0; b < 2; ++b) {
        if (m.mgrp_used[b]) O::gpu_event_destroy(m.mgrp_used[b]);
        if (m.hand[b]) O::gpu_free(m.hand[b]);
        if (m.hand_done[b]) O::gpu_event_destroy(m.hand_done[b]);
        for (auto* e : m.hand_ev[b])
            if (e) O::gpu_event_destroy(e);
        if (m.ple_copied[b]) O::gpu_event_destroy(m.ple_copied[b]);
        if (m.ple_emb_host[b] && m.ple_pageable[b].empty()) O::gpu_free(m.ple_emb_host[b]);
    }
    if (m.copy) O::gpu_stream_destroy(m.copy);
    for (void* p : m.owned) O::gpu_free(p);
}

// Prefill::bytes_needed: the same allocation sequence as `init`, counted (the sequence itself: own/runtime/prefill_planner_b70.hpp)
template <class O>
inline uint64_t bytes_needed(const typename O::core_ModelGeometry& g, const typename O::core_SessionState& ss, int64_t chunk) {
    const size_t T = (size_t) chunk;
    const typename O::k_QsaShapes s = qsa_shapes_of<O>(g);
    const int64_t cap = O::k_qsa_selection_width(O::k_kTopkMaxCells, s);
    const int64_t max_blocks = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    ppl::BytesIn b;
    b.carve = make_carve_in<O>(T, g.n_expert, qsa_in<O>(cap, max_blocks, 256, 32, s));
    b.gemm_scratch_elems = (uint64_t) O::GEMM_SCRATCH;
    b.emb_reuse_account = emb_reuse_account();
    b.bf16x2 = bf16x2();
    b.step_count = (int64_t) O::k_kStepCount;
    b.ng_hc_dim = (int64_t) O::k_NG_HC_DIM;
    b.mmq_group = O::MMQ_GROUP;
    b.chunk_below_stream_all = (int64_t) T < O::STREAM_ALL_MIN;
    b.mmq_ring_bytes = (uint64_t) O::MMQ_RING * (uint64_t) O::MMQ_SLOT();
    b.ring_slots = O::ring_slots(T);
    b.maxblob = (uint64_t) O::MAXBLOB();
    if (!stage_own()) b.stage = ppl::kv_stage_takes(kv_stage_in<O>(ss, s));   // (stage_own: its own allocation, not counted)
    return ppl::bytes_needed_b70(b);
}

// ---- the experts' prompt products: the MMQ plan and the timing that picks int8 or FP16 ----------------------------------------
// From how many rows an expert the FP16 path beats the int8 products on this GPU, timed once at the start on 8 experts
// of the model's first int8 layer (its types and shape, synthetic blocks: any bits time alike) at 16 to 1024 rows an
// expert (256 where the device cannot hold the larger buffers), in the calls a chunk makes: the int8 products from the blocks, against the experts dequantized to FP16 and
// their grouped products.  The geometric middle of the last row count int8 won and the first it lost; INT64_MAX where
// it won at every count, 0 where it lost at 16.  The int8 products were a fixed choice before (FP16 where Intel's XMX
// take it): B70, Qwen3.8 IQ3_XXS, the int8 form 1K 923 -> 1074 tok/s, 4K 1594 -> 1604, 32K 2526 -> 2075.  Where the
// timing cannot run, that fixed choice.  The int8 time grows with the rows and the FP16 one hardly does, so a type whose
// int8 products are cheap crosses later: B70, IQ3_S's IQ4_XS and UD-Q4_K_XL's K-quants still won at 256 rows
// (487/609, 592/669 us), and a 32K chunk, about 600 rows an expert, ran its int8 products: 32K prompt 2,318 -> 1,896
// and 2,125 -> 1,721 tok/s.
template <class O>
inline int64_t int8_rows_below(const typename O::kcpu_NativeFmt& f, size_t blob) {
    using Gemm = typename O::Gemm;
    using Clock = typename O::Clock;
    using k_XmxType = typename O::k_XmxType;
    using mmq_Product = typename O::mmq_Product;
    // ArcHitecture M7-1 (B2): the Arc Pro B70 with the qwen4exp IQ3 pack has crossed at 362 rows an expert at every logged
    // start; ARCHI_PREFILL_MMQ (mmq_env) or another shape / device / ARCHI_OWN_STARTUP_POLICY=0 runs the timing.
    if (const auto pol = archi_own::b70_startup::mmq_int8_rows_below_policy(
            O::gpu_device_name(O::core_current_device()), f.gu_type, f.d_type, f.n_embd, f.n_ff, mmq_env() >= 0)) {
        std::fprintf(stderr, "architec: b70_startup_policy: experts' prompt products int8 below %lld [bench skipped]\n",
                     (long long) *pol);
        return *pol;
    }
    const int64_t fixed = O::k_xmx_available(k_XmxType::f16) ? 0 : INT64_MAX;
    constexpr int G = 8;
    constexpr int64_t RS[] = {16, 32, 64, 128, 256, 512, 1024};
    const int64_t FF = f.n_ff, NE = f.n_embd;
    std::vector<void*> owned;
    struct FreeAll {
        std::vector<void*>& o;
        ~FreeAll() { for (void* p : o) O::gpu_free(p); }
    } free_all{owned};
    auto dev = [&](size_t bytes) {
        void* p = O::gpu_alloc_device(bytes);
        if (p != nullptr) owned.push_back(p);
        return p;
    };
    // the row buffers for the most rows timed: 1024 an expert, else 256 (a device short of memory)
    int64_t r_top = 1024;
    if (void* probe = O::gpu_alloc_device((size_t) r_top * G * (NE * 10 + FF * 13 + 4) + O::mmq_q8_bytes(r_top * G, NE) * 2))
        O::gpu_free(probe);
    else
        r_top = 256;
    const int64_t RMAX = r_top * G;
    auto* w = static_cast<uint8_t*>(dev((size_t) G * blob));
    auto* dq_gu = static_cast<uint16_t*>(dev((size_t) G * 2 * FF * NE * 2));
    auto* dq_d = static_cast<uint16_t*>(dev((size_t) G * NE * FF * 2));
    auto* x16 = static_cast<uint16_t*>(dev((size_t) RMAX * NE * 2));
    auto* h16 = static_cast<uint16_t*>(dev((size_t) RMAX * FF * 2));
    auto* gu = static_cast<float*>(dev((size_t) RMAX * 2 * FF * 4));
    auto* dn = static_cast<float*>(dev((size_t) RMAX * NE * 4));
    auto* zx = static_cast<float*>(dev((size_t) RMAX * NE * 4));
    void* xq = dev(O::mmq_q8_bytes(RMAX, NE) * 2);
    void* hq = dev(O::mmq_q8_bytes(RMAX, FF) * 2);
    auto* bounds = static_cast<int32_t*>(dev((size_t) (G + 1) * 4));
    auto* ident = static_cast<int32_t*>(dev((size_t) RMAX * 4));
    auto* wtab = static_cast<const uint8_t**>(dev((size_t) G * sizeof(void*)));
    auto give_up = [&](const char* why) {
        std::fprintf(stderr, "architec: timing the experts' prompt products: %s (%s); %s\n", why, O::gpu_last_error(),
                     fixed == 0 ? "the FP16 path" : "the int8 products");
        return fixed;
    };
    for (const void* p : {(const void*) w, (const void*) dq_gu, (const void*) dq_d, (const void*) x16, (const void*) h16,
                          (const void*) gu, (const void*) dn, (const void*) zx, (const void*) xq, (const void*) hq, (const void*) bounds,
                          (const void*) ident, (const void*) wtab})
        if (p == nullptr) return give_up("no device memory for it");
    try {
        void* s = nullptr;   // the compute queue
        const uint8_t* tab[G];
        for (int e = 0; e < G; ++e) tab[e] = w + (size_t) e * blob;
        if (!O::gpu_memset_async(w, 0x11, (size_t) G * blob, s) || !O::gpu_memset_async(zx, 0, (size_t) RMAX * NE * 4, s) ||
            !O::gpu_memset_async(x16, 0, (size_t) RMAX * NE * 2, s) || !O::gpu_memset_async(h16, 0, (size_t) RMAX * FF * 2, s) ||
            !O::gpu_copy(static_cast<void*>(wtab), static_cast<const void*>(tab), sizeof tab))
            return give_up("its buffers could not be set");
        O::mmq_quantize(zx, nullptr, xq, f.gu_type, NE, NE, RMAX, s);
        O::mmq_quantize(zx, nullptr, hq, f.d_type, FF, FF, RMAX, s);
        O::mmq_iota(ident, RMAX, s);
        typename O::mmq_Context ctx;
        auto time_us = [&](const std::function<void()>& run) {
            run();
            O::gpu_stream_sync(s);
            double best = 1e30;
            for (int t = 0; t < 3; ++t) {
                const auto t0 = Clock::now();
                for (int i = 0; i < 5; ++i) run();
                O::gpu_stream_sync(s);
                best = std::min(best, std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / 5);
            }
            return best;
        };
        int64_t won = 0;
        std::string said;
        for (const int64_t r : RS) {
            if (r > r_top) break;
            std::vector<int32_t> hb(G + 1);
            for (int e = 0; e <= G; ++e) hb[(size_t) e] = (int32_t) (e * r);
            if (!O::gpu_copy(bounds, hb.data(), hb.size() * 4)) return give_up("its row bounds could not be set");
            const int64_t R = G * r;
            const double us8 = time_us([&] {
                mmq_Product a;
                a.type = f.gu_type; a.w_rows = 2 * FF; a.w_cols = NE; a.n = G; a.xq = xq; a.bounds = bounds; a.ids = ident;
                a.total_rows = R; a.max_rows = r; a.rows = R; a.dst = gu; a.ld_dst = 2 * FF; a.wtab = wtab; a.woff = 0;
                ctx.run(a, s);
                mmq_Product b;
                b.type = f.d_type; b.w_rows = NE; b.w_cols = FF; b.n = G; b.xq = hq; b.bounds = bounds; b.ids = ident;
                b.total_rows = R; b.max_rows = r; b.rows = R; b.dst = dn; b.ld_dst = NE; b.wtab = wtab; b.woff = f.down_off;
                ctx.run(b, s);
            });
            const double us16 = time_us([&] {
                for (int e = 0; e < G; ++e)
                    O::k_iq_dequant_expert_f16(f.gu_type, tab[e], tab[e] + f.up_off, FF, NE, dq_gu + (size_t) e * 2 * FF * NE,
                                               f.d_type, tab[e] + f.down_off, dq_d + (size_t) e * NE * FF, s);
                if (!Gemm::f16_groups(x16, dq_gu, 2 * FF * NE, gu, hb.data(), G, 2 * FF, NE, s))
                    O::k_xmx_gemm_grouped(x16, dq_gu, 2 * FF * NE, gu, bounds, G, r, 2 * FF, NE, s);
                if (!Gemm::f16_groups(h16, dq_d, NE * FF, dn, hb.data(), G, NE, FF, s))
                    O::k_xmx_gemm_grouped(h16, dq_d, NE * FF, dn, bounds, G, r, NE, FF, s);
            });
            char buf[64];
            std::snprintf(buf, sizeof buf, "%s%lld: %.0f/%.0f", said.empty() ? "" : ", ", (long long) r, us8, us16);
            said += buf;
            if (us8 >= us16) {
                const int64_t below = won == 0 ? 0 : (int64_t) std::llround(std::sqrt((double) won * (double) r));
                std::fprintf(stderr, "architec: the experts' prompt products: int8 below %lld rows an expert, FP16 from "
                                     "there (us int8/FP16 at rows %s)\n", (long long) below, said.c_str());
                return below;
            }
            won = r;
        }
        std::fprintf(stderr, "architec: the experts' prompt products: int8 at every size (us int8/FP16 at rows %s)\n",
                     said.c_str());
        return INT64_MAX;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "architec: timing the experts' prompt products: %s; %s\n", e.what(),
                     fixed == 0 ? "the FP16 path" : "the int8 products");
        return fixed;
    }
}
// Step 2b: which layers' experts go through MMQ (a native pack's layer whose two weight types it covers; a Strata
// pack's experts keep the FP16 path), whether any layer keeps the FP16 path (a type MMQ lacks), and the largest
// gate/up and down matrices a group buffer slot holds.  ARCHI_PREFILL_MMQ=0: the FP16 path everywhere (the A/B).
// The caller caches the plan per GPU (a layer split's stages can differ, and a stage that took the first GPU's plan
// ran int8 products its own GPU lacks: B70 + RTX 4070, the 4070's prompt chunk stopped at its first layer).
template <class O>
inline ppl::MmqPlan make_mmq_plan() {
    constexpr int64_t N = O::N;
    const auto& lay = O::kcpu_expert_layout();
    const bool on = mmq_wanted<O>() && lay.native;
    const int64_t layers = lay.native ? (int64_t) lay.fmt.size() : lay.n_layers;
    std::vector<ppl::MmqLayerIn> ly;
    if (on && layers > 0) {
        ly.resize((size_t) layers);
        for (int64_t l = 0; l < layers; ++l) {
            const auto& f = lay.fmt[(size_t) l];
            const int gt = f.gu_type, dt = f.d_type;
            // and gate's rows right before up's (the products read them as one matrix)
            // APR: a Hadamard-folded layer takes the FP16 path, which rotates its rows (the int8 products do not)
            const bool takes = O::mmq_supported(gt) && O::mmq_supported(dt) && f.up_off == O::mmq_matrix_bytes(gt, 512, N) &&
                               !f.had_gu && !f.had_d;
            ly[(size_t) l].takes_mmq = takes;
            if (takes) {
                ly[(size_t) l].gu_bytes = O::mmq_matrix_bytes(gt, 1024, N);
                ly[(size_t) l].d_bytes = O::mmq_matrix_bytes(dt, N, 512);
            }
        }
    }
    ppl::MmqPlan p = ppl::build_mmq_plan(on, layers, ly);
    if (p.any && mmq_env() < 0) {   // by the rows a layer's experts average, against this GPU's timing
        const int64_t first = ppl::mmq_first_layer(p);
        // (both kinds of layer: their scratch at one place, moe_set_bytes)
        ppl::apply_int8_below(p, int8_rows_below<O>(lay.fmt[(size_t) first], (size_t) lay.blob_bytes(first)), layers);
    }
    return p;
}

// ---- set_helper: a helper GPU's share of a small chunk's experts ---------------------------------------------------------
// Per MoE layer this GPU gathers the rows of the tokens the helper's experts read and copies them to `x_ex`, host memory
// registered on both GPUs; the helper copies them in, multiplies them against its cache's blobs (int8 products through a
// table of the blobs, as the plain models' prompt path takes them) and copies its rows to `d_ex`, which this GPU copies into
// Dm's tail before the combine.  The host waits between the two GPUs: they share no events (another backend, as a B70's and
// an RTX 4070's).  `HS` is Prefill::HelperShare (its members and its destructor stay with the engine's types).
template <class O, class HS, class Remote>
inline bool set_helper(std::unique_ptr<HS>& helper_, Remote* helper, int64_t max_rows, std::string& err) {
    constexpr int64_t N = O::N;
    helper_.reset();
    if (helper == nullptr || helper->device() < 0 || max_rows <= 0) return true;
    const auto& lay = O::kcpu_expert_layout();
    if (!lay.native || lay.fmt.empty()) { err = "the helper's prompt share needs a native pack"; return false; }
    auto hs = std::make_unique<HS>();
    hs->h = helper;
    hs->prim = O::core_current_device();
    hs->max_rows = max_rows;
    // a layer's rows at most: an 8192-row share is ~84 MB each of rows and results, and few layers of a chunk below
    // the streamed walk's 2048 tokens give the helper more
    hs->cap = 8192;
    const int64_t cap = hs->cap;
    int64_t gu_w = 0, ff = 0;
    for (const auto& f : lay.fmt) { gu_w = std::max<int64_t>(gu_w, 2 * f.n_ff); ff = std::max<int64_t>(ff, f.n_ff); }
    const size_t rows_b = (size_t) cap * N * sizeof(float);
    try {
        {
            const typename O::core_OnDevice on(hs->dev = helper->device());
            if (!O::mmq_chosen() && !O::mmq_built_dp4a()) { err = "the helper GPU has no int8 products"; return false; }
            for (const auto& f : lay.fmt)
                if (!O::mmq_supported(f.gu_type) || !O::mmq_supported(f.d_type) ||
                    (O::kcpu_native_mixed_gu(f) && !O::mmq_supported(f.up_type))) {
                    err = "the helper GPU's int8 products do not take these experts' types";
                    return false;
                }
            hs->s = O::gpu_stream_create();
            hs->ctx = std::make_unique<typename O::mmq_Context>();
            const bool ok = hs->s != nullptr &&
                O::gpu_alloc_device(&hs->x, rows_b) && O::gpu_alloc_device(&hs->d, rows_b) &&
                O::gpu_alloc_device(&hs->gu, (size_t) cap * gu_w * sizeof(float)) &&
                O::gpu_alloc_device(&hs->hh, (size_t) cap * ff * sizeof(float)) &&
                O::gpu_alloc_device(&hs->xq, O::mmq_q8_bytes(cap, N) * 2) &&
                O::gpu_alloc_device(&hs->xq2, O::mmq_q8_bytes(cap, N) * 2) &&
                O::gpu_alloc_device(&hs->hq, O::mmq_q8_bytes(cap, ff) * 2) &&
                O::gpu_alloc_device(&hs->meta, (size_t) (3 * cap + 1) * sizeof(int32_t)) &&
                O::gpu_alloc_device(&hs->wtab, (size_t) cap * sizeof(void*)) &&
                O::gpu_alloc_host(&hs->h_meta, (size_t) (3 * cap + 1) * sizeof(int32_t)) &&
                O::gpu_alloc_host(&hs->h_wtab, (size_t) cap * sizeof(void*));
            if (!ok) { err = std::string("the helper GPU's buffers: ") + O::gpu_last_error(); return false; }
            for (int64_t i = 0; i < cap; ++i) hs->h_meta[2 * cap + 1 + i] = (int32_t) i;   // the identity
        }
        if (!O::gpu_alloc_device(&hs->tok_dev, (size_t) cap * sizeof(int32_t)) ||
            !O::gpu_alloc_device(&hs->xg, rows_b)) {
            err = std::string("this GPU's buffers for the helper: ") + O::gpu_last_error();
            return false;
        }
        for (float** p : {&hs->x_ex, &hs->d_ex}) {
            *p = static_cast<float*>(O::direct_alloc_aligned(rows_b));
            if (*p == nullptr) { err = "no host memory for the helper's rows"; return false; }
            for (const int d : {hs->prim, hs->dev})
                if (!O::gpu_host_register_on(d, *p, rows_b)) {
                    err = std::string("registering the helper's rows on GPU ") + std::to_string(d) + ": " + O::gpu_last_error();
                    return false;
                }
        }
    } catch (const std::exception& e) {
        err = std::string("the helper share: ") + e.what();
        return false;
    }
    hs->tok_of.assign((size_t) 1 << 16, -1);
    helper_ = std::move(hs);
    return true;
}

// ---- draft_kv: the drafter's K/V for a prompt's cells, in batches through this path's GEMMs ------------------------------------
template <class O, class Impl, class Mtp>
inline bool draft_kv(Impl& m, Mtp& mtp, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0,
                     std::string& err, const char** why) {
    constexpr int64_t N = O::N, HC = O::HC, LR = O::LR;
    using Clock = typename O::Clock;
    auto decline = [why](const char* reason) {
        if (why != nullptr) *why = reason;
        return false;
    };
    static const bool off = [] {
        const char* v = archi::env::get("ARCHI_MTP_BATCH");
        return v != nullptr && v[0] == '0';
    }();
    // A ring (KV streaming: the drafter's window, page p in slot p % n_slots over a host copy) takes the same appends
    // with its own page table and host copy, as a streamed main layer does; the cells written are those the window can
    // still reach (r0 below), which the ring holds, so no two of them share a slot.  ARCHI_MTP_BATCH_RING=0: the
    // drafter's own pass for a ring (the A/B).
    static const bool ring_ok = [] {
        const char* v = archi::env::get("ARCHI_MTP_BATCH_RING");
        return v == nullptr || v[0] != '0';
    }();
    auto& st = mtp.kv_state_rw();
    if (off) return decline("ARCHI_MTP_BATCH=0");
    if (n <= 0 || m.g == nullptr || m.region == nullptr) return decline("no prompt scratch region on this path");
    if (st.kv_mode != 0 && !(st.kv_mode == 2 && ring_ok))
        return decline(st.kv_mode == 2 ? "the drafter's K/V is a ring and ARCHI_MTP_BATCH_RING=0"
                                       : "the drafter's K/V mode is not paged or a ring");
    if (mtp.device() != m.device) return decline("the drafter is on another device than this prompt path");
    const typename O::core_OnDevice on_device(m.device);
    const auto t0 = Clock::now();
    const auto& g = *m.g;
    const int64_t Nn = g.n_embd, HCN = g.hc * g.n_embd, KV = g.n_head_kv * g.head_dim;
    if (Nn != N || g.hc != HC || g.hc_lr != LR)   // the hyper-connection kernels' fixed shapes
        return decline("the geometry is not the hyper-connection kernels' fixed shapes");
    const float* w_ne = mtp.tensor_f32("pre_fc_norm_embedding.weight");
    const void* w_fe = mtp.tensor_q8("fc_embedding.weight");
    const float* w_nh = mtp.tensor_f32("pre_fc_norm_hidden.weight");
    const void* w_fh = mtp.tensor_q8("fc_hidden.weight");
    const float* w_hn = mtp.tensor_f32("attn_hyper_connection.hc_norm.weight");
    const uint16_t* w_dn = mtp.tensor_bf16("attn_hyper_connection.input_mix_weight_down.weight");
    const uint16_t* w_up = mtp.tensor_bf16("attn_hyper_connection.input_mix_weight_up.weight");
    const void* w_k = mtp.tensor_q8("self_attn.k_proj.weight");
    const void* w_v = mtp.tensor_q8("self_attn.v_proj.weight");
    const float* w_kn = mtp.tensor_f32("self_attn.k_norm.weight");
    if (!w_ne || !w_fe || !w_nh || !w_fh || !w_hn || !w_dn || !w_up || !w_k || !w_v || !w_kn)
        return decline("a drafter tensor is missing (Q8_0 projections or norms)");
    const auto* nemb = O::core_native_embed();
    const typename O::core_WeightRef* wemb = nemb ? nullptr : m.wt->find("token_embd.weight");
    if (!nemb && (wemb == nullptr || wemb->codebook_iq4nl || wemb->ne0 != g.n_embd || wemb->group_elems <= 0 ||
                  (wemb->code_bits != 2 && wemb->code_bits != 4 && wemb->code_bits != 8)))
        return decline("the token embedding is not gatherable on this path");
    // the cells the drafter's window can still reach
    const int64_t r0 = std::max<int64_t>(0, mtp.first_needed() - cell0);
    if (r0 >= n) return true;
    // per row: emb/e2 (N), en16 (N half), hn/h2/Rm/gated (HCN), hn16/xn16 (HCN half), lo (LR) + lo16, rs, mixed
    // (N) + mixed_h, K and V (KV each), the token id; up to 256 bytes of alignment for each of the 17 buffers
    const uint64_t per_row = 4 * (2 * Nn + 4 * HCN + LR + HC + Nn + 2 * KV + 1) + 2 * (Nn + 2 * HCN + LR + Nn);
    constexpr uint64_t kAlignBytes = (uint64_t) 17 * 256;
    if (m.region_bytes < kAlignBytes) return decline("too little scratch for a 64-row batch");
    int64_t B = std::min<int64_t>(n - r0, (int64_t) ((m.region_bytes - kAlignBytes) / per_row) & ~(int64_t) 63);
    if (st.kv_mode == 2)   // a ring: one batch's cells must not share a slot (a batch can straddle one page more)
        B = std::min<int64_t>(B, ((st.n_slots - 1) * O::k_qsa_real_shapes().page_size) & ~(int64_t) 63);
    if (B < 64) return decline("too little scratch for a 64-row batch");
    uint8_t* q = m.region;
    auto carve = [&](size_t bytes) { void* p = q; q += (bytes + 255) & ~(size_t) 255; return p; };
    auto* emb = (float*) carve((size_t) B * Nn * 4);
    auto* e2 = (float*) carve((size_t) B * Nn * 4);
    auto* en16 = (uint16_t*) carve((size_t) B * Nn * 2);
    auto* hn = (float*) carve((size_t) B * HCN * 4);
    auto* h2 = (float*) carve((size_t) B * HCN * 4);
    auto* Rm = (float*) carve((size_t) B * HCN * 4);
    auto* gated = (float*) carve((size_t) B * HCN * 4);
    auto* hn16 = (uint16_t*) carve((size_t) B * HCN * 2);
    auto* xn16 = (uint16_t*) carve((size_t) B * HCN * 2);
    auto* lo = (float*) carve((size_t) B * LR * 4);
    auto* lo16 = (uint16_t*) carve((size_t) B * LR * 2);
    auto* rs = (float*) carve((size_t) B * HC * 4);
    auto* mixed = (float*) carve((size_t) B * Nn * 4);
    auto* mixed_h = (uint16_t*) carve((size_t) B * Nn * 2);
    auto* Kc = (float*) carve((size_t) B * KV * 4);
    auto* Vc = (float*) carve((size_t) B * KV * 4);
    auto* tok = (int32_t*) carve((size_t) B * 4);
    if ((uint64_t) (q - m.region) > m.region_bytes) return decline("the batch buffers do not fit the scratch region");
    static const bool timing = archi::env::get("ARCHI_DRAFT_TIMING") != nullptr;   // debug: where this pass's time goes
    if (timing) O::gpu_stream_sync(m.cs);
    const auto ti0 = Clock::now();
    if (!mtp.idle(err)) return false;   // the drafter's own stream (its graph uploads) before this writes its K/V
    const double ms_idle = O::ms_since(ti0);
    const auto tl0 = Clock::now();
    const typename O::k_QsaShapes s = qsa_shapes_of<O>(g);
    std::vector<int32_t> tk((size_t) B);
    m.draft_tok_up.init((size_t) B);   // tk is refilled every batch: each batch goes up from the pinned buffer
    for (int64_t b0 = r0; b0 < n; b0 += B) {
        const int64_t nb = std::min(B, n - b0), c0 = cell0 + b0;
        for (int64_t i = 0; i < nb; ++i) tk[(size_t) i] = next_tokens[b0 + i];
        if (!m.draft_tok_up.upload(tok, tk.data(), (size_t) nb, m.cs)) {
            err = "prefill: the draft tokens' upload failed";
            return false;
        }
        // the input branches: the next token's embedding, and this cell's final residual rows
        if (nemb) {
            nemb->gather_dev(tok, nb, emb, m.cs);
        } else {
            const auto* codes = (const uint8_t*) wemb->data;
            const auto* scales = (const float*) (codes + wemb->codes_bytes);
            const auto* offsets = wemb->has_offset ? (const float*) (codes + wemb->codes_bytes + wemb->scales_bytes)
                                                   : nullptr;
            O::k_embedding_gather_dev(codes, scales, offsets, tok, (int) nb, wemb->ne0, wemb->code_bits,
                                      wemb->code_bias, wemb->group_elems,
                                      (uint64_t) (wemb->ne0 / (8 / wemb->code_bits)),
                                      (uint64_t) (wemb->ne0 / wemb->group_elems), emb, m.cs);
        }
        O::rms_rows(emb, w_ne, nb, Nn, Nn, O::EPS, m.cs);
        O::to_f16(emb, en16, nb * Nn, m.cs);
        m.gemm.native(en16, mtp.tensor_q8_type("fc_embedding.weight"), w_fe, e2, nb, Nn, Nn);
        if (!O::gpu_copy_async(hn, R_rows + (size_t) b0 * HCN, (size_t) nb * HCN * 4, m.cs)) {
            err = "prefill: the draft rows' copy failed";
            return false;
        }
        if (mtp.hnorm_per_stream())   // --mtp-hnorm stream: as the drafter's own pass (mtp.cpp)
            O::k_native_qsa_rms_norm_grouped(hn, w_nh, hn, (int) Nn, (int) g.hc, (int) (nb * g.hc), O::EPS, m.cs);
        else
            O::rms_rows(hn, w_nh, nb, HCN, HCN, O::EPS, m.cs);
        O::to_f16(hn, hn16, nb * HCN, m.cs);
        m.gemm.native(hn16, mtp.tensor_q8_type("fc_hidden.weight"), w_fh, h2, nb * g.hc, Nn, Nn);   // every stream through fc_hidden
        O::k_add_streams_broadcast(h2, e2, Rm, Nn, (int) g.hc, (int) nb, m.cs);
        // the attention hyper-connection's read (its mixed input only: this pass writes nothing back)
        O::gr_norm_rs(Rm, w_hn, O::EPS, rs, xn16, nb, m.cs);
        m.gemm.bf16(xn16, w_dn, lo, nb, LR, HCN);
        O::gr_silu(lo, lo16, nb, m.cs);
        m.gemm.bf16(lo16, w_up, gated, nb, HCN, LR);
        O::gr_mix_r(Rm, rs, w_hn, gated, mixed, nullptr, nb, m.cs, mixed_h);
        // K and V into the drafter's cache, as the prompt path's QSA layers append theirs
        m.gemm.native(mixed_h, mtp.tensor_q8_type("self_attn.k_proj.weight"), w_k, Kc, nb, KV, Nn);
        m.gemm.native(mixed_h, mtp.tensor_q8_type("self_attn.v_proj.weight"), w_v, Vc, nb, KV, Nn);
        O::rms_rows(Kc, w_kn, nb * g.n_head_kv, g.head_dim, g.head_dim, O::EPS, m.cs);
        O::rope(Kc, nb, g.n_head_kv, g.head_dim, KV, c0, O::k_rope_scaling(), m.cs);
        if (st.kv_rot) {   // rotated as the drafter's own pass stores them (mtp.cpp)
            O::k_fwht256_inplace_cuda(Kc, nb * g.n_head_kv, m.cs);
            O::k_fwht256_inplace_cuda(Vc, nb * g.n_head_kv, m.cs);
        }
        if (st.kv_q4) {
            O::k_kv_append_q4(st.k_q4, st.v_q4, st.page_table, c0, nb, Kc, Vc, s, m.cs, &st.host);
        } else {
            O::kv_append(Kc, Vc, nb, c0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                         st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs, &st.host);
        }
    }
    if (!O::gpu_stream_sync(m.cs)) {
        err = std::string("prefill: the draft layer's K/V: ") + O::gpu_last_error();
        return false;
    }
    mtp.ms_prefill += O::ms_since(t0);
    if (timing)
        std::fprintf(stderr, "architec draft kv: %lld cells from %lld (first needed %lld), batch %lld: drafter idle %.1f ms, "
                     "the batches %.1f ms, all %.1f ms\n", (long long) n, (long long) cell0,
                     (long long) cell0 + (long long) r0, (long long) B, ms_idle, O::ms_since(tl0), O::ms_since(t0));
    return true;
}

}  // namespace archi_own::prefill_driver_b70
