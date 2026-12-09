// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
// Q4 derivative of own/runtime/prefill_m20_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// own/runtime/prefill_m20_b70.hpp - ArcHitecture Phase 20 Batch 1A: umbrella + data layout + env/geometry helpers
// for src/prefill/prefill.cpp.  Pure MIT, zero strata/.
//   PrefillImplBase<Types>   the whole `Prefill::Impl` data structure; prefill.cpp passes a type table and derives
//   cfg / cpu_share_* / group_cap_on / mmq_group_rows_cap / handoff_pipe_* / hcf_counters / to_stager_jobs
//                            the engine-independent env + geometry helpers (re-exported into strata::prefill)
#pragma once

#include "../kernels/hc_compare_b70.hpp"
#include "../../runtime/env_b70.hpp"
#include "../kernels/hc_expand_mix.hpp"
#include "../kernels/prefill_group_b70.hpp"
#include "b70_startup_policy.hpp"
#include "../../runtime/ctrl_glue_m20_b70.hpp"
#include "../../runtime/generate_m17_b70.hpp"
#include "prefill_m17_b70.hpp"
#include "prefill_m19_b70.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace archi_own::prefill_m20_b70 {

namespace psb = archi_own::prefill_stager_b70;
namespace ppl = archi_own::prefill_planner_b70;
namespace drv = archi_own::prefill_driver_b70;
namespace cg = archi_own::ctrl_glue_m20_b70;
namespace pex = archi_own::prefill_ext_b70;
namespace p8 = archi_own::prefill_m18_b70;
namespace p19 = archi_own::prefill_m19_b70;
using PG = p19::PrefillGeomConstants;

inline p8::Config& cfg() { return p8::config(); }
inline double cpu_share_env() { return drv::cpu_share_env(cfg().cpu_share_fixed); }
inline bool cpu_share_on() { return cpu_share_env() != 0.0; }
inline bool group_cap_on() { return drv::group_cap_on(cfg().group_cap); }
inline int64_t mmq_group_rows_cap(size_t T) { return ppl::mmq_group_rows_cap(T, PG::K, group_cap_on()); }

inline int handoff_pipe_pieces() {
    static const int v = psb::handoff_pipe_pieces_b70(archi::env::get("ARCHI_HANDOFF_PIPE"), 8, PG::kHandPiecesMax);
    return v;
}
inline bool handoff_pipe_worker() { return pex::handoff_pipe_worker_enabled(handoff_pipe_pieces()); }
inline uint32_t* hcf_counters(sycl::queue& q) {
    return p19::hcf_counters_sycl<static_cast<size_t>(archi_own::hc_compare_b70::kHcfMaxLayers)>(q);
}
inline std::vector<psb::StagerCore::Job> to_stager_jobs(std::vector<ppl::StreamJob>&& js) {
    return pex::to_stager_jobs<psb::StagerCore::Job>(std::move(js));
}

// Types must provide: WeightTable, ModelGeometry, SessionState, ExpertSource, ExpertCache, PrefillStats, Gemm,
// MmqContext, KvHostPools, NativeAct, ExpertJobMulti, Stream, Event, StagerHost, UploadEv, GpuEvOps,
// template HostVec<T>, and static host_ops().
template <class Types>
struct PrefillImplBase {
    template <class T> using HostVec = typename Types::template HostVec<T>;

    typename Types::UploadEv upl_ev;
    PrefillImplBase() {
        pex::bind_pinned_uploads(Types::host_ops(),
                                 pex::make_upload_ops<psb::CopyEventOps, typename Types::UploadEv, typename Types::GpuEvOps>(&upl_ev),
                                 steps_up, tok_up, draft_tok_up, emb_up);
    }
    const typename Types::WeightTable* wt = nullptr; const typename Types::ModelGeometry* g = nullptr; typename Types::SessionState* ss = nullptr;
    typename Types::ExpertSource* src = nullptr; const typename Types::ExpertCache* cache = nullptr; const int32_t* host_res = nullptr;
    int64_t T = 0, T_max = 0; bool borrowed = false; typename Types::Stream cs = nullptr, copy = nullptr; typename Types::Gemm gemm;
    std::vector<void*> owned;
    float *emb = nullptr, *R = nullptr, *xn = nullptr, *lo = nullptr, *gated = nullptr, *inj = nullptr, *mixed = nullptr, *bo = nullptr;
    uint16_t *xn16 = nullptr, *lo16 = nullptr, *mixed_bf = nullptr, *mixed_h = nullptr, *xn16_lo = nullptr, *lo16_lo = nullptr, *mixed_bf_lo = nullptr;
    float *qkv = nullptr, *z = nullptr, *ab = nullptr, *gate = nullptr, *beta = nullptr, *hbuf = nullptr, *y = nullptr;
    uint16_t* y_h = nullptr;
    float *Kc = nullptr, *Vc = nullptr, *Qf = nullptr, *q = nullptr, *idx_raw = nullptr, *q_idx = nullptr, *attn = nullptr;
    uint16_t* attn_h = nullptr;
    int32_t *steps_dev = nullptr, *sel_ids = nullptr; std::vector<int32_t> steps_host; psb::PinnedUpload steps_up;
    float *sel_scores = nullptr, *attn_scratch = nullptr;
    int64_t sel_batch = 256, max_blocks = 0, attn_batch = 32, cap = 0;
    float *logits = nullptr, *w = nullptr, *GU = nullptr, *Dm = nullptr, *sgate = nullptr, *sup = nullptr, *shared = nullptr, *sg = nullptr, *H = nullptr;
    int32_t *ids = nullptr, *slot_dev = nullptr, *src_dev = nullptr, *ids_identity = nullptr, *bounds_dev = nullptr, *ids_rel = nullptr, *tab_dev = nullptr;
    uint16_t *Xs = nullptr, *Hh = nullptr, *sh_h = nullptr, *dq_gu = nullptr, *dq_d = nullptr;
    void *Xq = nullptr, *Hq = nullptr;
    HostVec<int32_t> ids_rel_host, bounds_host, tab_host, ids_host, slot_host, src_host, cnt_host, off_host, xb_host;
    std::vector<int32_t> grp_start, grp_of, grp_pos, cnt, off;
    uint8_t *grp_gu = nullptr, *grp_d = nullptr, *mring = nullptr, *stage_dev[PG::RING_MAX] = {}, *region = nullptr;
    typename Types::Event *mgrp_used[2] = {}, *ev_cnt = nullptr, *copied[PG::RING_MAX] = {}, *used[PG::RING_MAX] = {}, *ple_copied[2] = {}, *cpu_ev[2] = {}, *cpu_wall[4] = {};
    bool mgrp_live[2] = {}, grp_tried = false, stage_live[PG::RING_MAX] = {}, cpu_dead = false;
    std::unique_ptr<typename Types::MmqContext> mmq_ctx;
    int32_t *grp_scratch = nullptr, *grp_blk_off = nullptr, *grp_cnt_dev = nullptr, *grp_off_dev = nullptr, *xb_dev = nullptr, *ident_table = nullptr, *tok_dev = nullptr;
    const void** dqg_ptrs = nullptr;
    int ring = PG::STAGE, used_of[PG::RING_MAX] = {}, device = -1, hand_pieces = 0;
    std::unique_ptr<typename Types::StagerHost> stager_host; std::unique_ptr<psb::StagerCore> stager;
    float *ple_emb = nullptr, *ple_emb_host[2] = {}, *ple_norm = nullptr, *cpu_x = nullptr, *cpu_rows = nullptr, *hand[2] = {};
    std::vector<float> ple_pageable[2]; std::vector<uint32_t> ple_rows[2]; uint64_t region_bytes = 0;
    typename Types::PrefillStats* stats = nullptr; typename Types::KvHostPools stage; size_t cpu_x_n = 0, cpu_rows_n = 0;
    std::vector<typename Types::NativeAct> cpu_nact; std::vector<typename Types::ExpertJobMulti> cpu_jobs;
    ppl::CpuShareController cpu_ctl;
    typename Types::Event *hand_done[2] = {}, *hand_ev[2][PG::kHandPiecesMax] = {};
    std::vector<int32_t> tok_host; psb::PinnedUpload tok_up, draft_tok_up, emb_up;
};

} // namespace archi_own::prefill_m20_b70
