// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/runtime/prefill_planner_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/prefill_planner_b70.hpp - ArcHitecture M7-4 (Wave 2, B4): the prefill path's pure-host planning.
// Header only, C++20, no engine (strata/) types, no GPU.  What src/prefill/prefill.cpp used to compute inline:
//   A. the scratch carve (256-byte-aligned takes, region unions, MMQ vs FP16 exclusive layout, bytes_needed),
//   B. the KVA approximate-prefix applicability and the expert stream (xseq) with its issuer thread,
//   C. the CPU/GPU share controller and the MoE 3-way host grouping (helper / CPU / GPU, order, offsets, MMQ groups),
//   D. the layer-split hand-off's worker queue.
// Every device call is a value-copied function table (a `ctx` pointer plus plain functions); a device event is never
// passed as a handle, only a fixed `uint32_t` slot.  The arithmetic, sort keys, tie-breakers and emission orders are
// the engine's, moved unchanged: the prompt path's bits (teacher forcing, 32K / 252K) do not move.
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace archi_own::prefill_planner_b70 {

inline constexpr uint64_t kNone = ~0ull;   // "no such buffer" in an offset table

// =====================================================================================================================
// A. Scratch carve
// =====================================================================================================================

/// The prompt path's fixed widths (prefill.cpp's N, HC, D, LR, K, C, ZV, HV).
struct Dims {
    int64_t N = 2048, HC = 4, D = 8192, LR = 256, K = 8, C = 8192, ZV = 4096, HV = 32;
};

/// A bump allocator over offsets from 0: every take is `n * elem + 256` rounded up to 256 bytes (the engine's rule).
/// `cap` = kNone counts only; a take that would pass `cap` fails (ok = false) and remembers what it wanted.
struct ScratchAlloc {
    uint64_t used = 0, cap = kNone, failed_bytes = 0;
    bool ok = true;
    static constexpr uint64_t bytes_of(uint64_t n, uint64_t elem) { return (n * elem + 256 + 255) & ~255ull; }
    /// The offset of the new take (kNone when it does not fit).
    uint64_t take_bytes(uint64_t n, uint64_t elem) {
        const uint64_t bytes = bytes_of(n, elem);
        if (cap != kNone && used + bytes > cap) { ok = false; failed_bytes = bytes; return kNone; }
        const uint64_t at = used;
        used += bytes;
        return at;
    }
    template <class T> uint64_t take(size_t n) { return take_bytes(n, sizeof(T)); }
};

/// The GDN half's scratch (carve's order).
struct GdnOffsets { uint64_t qkv, z, ab, gate, beta, hbuf, y, y_h, used; };
inline GdnOffsets gdn_layout(size_t T, const Dims& d) {
    ScratchAlloc a;
    GdnOffsets o{};
    o.qkv = a.take<float>(T * (size_t) d.C); o.z = a.take<float>(T * (size_t) d.ZV); o.ab = a.take<float>(T * 2 * (size_t) d.HV);
    o.gate = a.take<float>(T * (size_t) d.HV); o.beta = a.take<float>(T * (size_t) d.HV); o.hbuf = a.take<float>(T * (size_t) d.C);
    o.y = a.take<float>(T * (size_t) d.ZV); o.y_h = a.take<uint16_t>(T * (size_t) d.ZV);
    o.used = a.used;
    return o;
}
inline uint64_t gdn_set_bytes(size_t T, const Dims& d) { return gdn_layout(T, d).used; }

/// The QSA half's scratch.  `attn_scratch_floats` = qsa_decode_attn_scratch_floats(cap, shapes), per attn batch row.
struct QsaIn { int64_t cap = 0, max_blocks = 0, sel_batch = 256, attn_batch = 32; uint64_t attn_scratch_floats = 0; };
struct QsaOffsets { uint64_t Kc, Vc, Qf, q, idx_raw, q_idx, attn, attn_h, sel_ids, sel_scores, attn_scratch, used; };
inline QsaOffsets qsa_layout(size_t T, const QsaIn& in, const Dims& d) {
    ScratchAlloc a;
    QsaOffsets o{};
    o.Kc = a.take<float>(T * 512); o.Vc = a.take<float>(T * 512); o.Qf = a.take<float>(T * 8192);   // Q + gate: 16 heads x 2 x 256
    o.q = a.take<float>(T * (size_t) d.ZV); o.idx_raw = a.take<float>(T * 128); o.q_idx = a.take<float>(T * 512);
    o.attn = a.take<float>(T * (size_t) d.ZV); o.attn_h = a.take<uint16_t>(T * (size_t) d.ZV);
    o.sel_ids = a.take<int32_t>(T * (size_t) in.cap);
    o.sel_scores = a.take<float>((size_t) in.sel_batch * (size_t) in.max_blocks);
    o.attn_scratch = a.take<float>((size_t) in.attn_batch * (size_t) in.attn_scratch_floats);
    o.used = a.used;
    return o;
}
inline uint64_t qsa_set_bytes(size_t T, const QsaIn& in, const Dims& d) { return qsa_layout(T, in, d).used; }

/// The MoE half's scratch.  A layer reads its experts' rows either as FP16 (Xs, Hh) or as int8 (Xq, H, Hq) at the same
/// place; a model with both kinds of layer (`mmq_fallback`) keeps the larger set's room, not both.  `gr_rows` is the
/// rows GU / H / Hq hold (one MMQ group's when every layer takes int8, else the chunk's T * K); `q8_x_bytes` =
/// q8_bytes(T * K, N) and `q8_h_bytes` = q8_bytes(gr_rows, 512), which the engine's MMQ module knows.
struct MoeIn {
    int64_t n_expert = 0;
    bool mmq_any = false, mmq_fallback = true, xs_in_dm = true;
    size_t gr_rows = 0;
    uint64_t q8_x_bytes = 0, q8_h_bytes = 0;
};
struct MoeOffsets {
    uint64_t logits, w, ids, slot, src, GU, Dm, sgate, sup, sh_h, shared, sg;
    uint64_t Xs, Hh, Xq, H, Hq;   // kNone where the layout has none; Xs inside Dm's upper half is an offset into Dm
    uint64_t used;
};
inline MoeOffsets moe_layout(size_t T, const MoeIn& in, const Dims& d) {
    const size_t K = (size_t) d.K, N = (size_t) d.N;
    ScratchAlloc c;
    MoeOffsets o{};
    o.logits = c.take<float>(T * (size_t) in.n_expert); o.w = c.take<float>(T * K); o.ids = c.take<int32_t>(T * K);
    o.slot = c.take<int32_t>(T * K); o.src = c.take<int32_t>(T * K);
    o.GU = c.take<float>(in.gr_rows * 1024);
    o.Dm = c.take<float>(T * K * N);
    o.sgate = c.take<float>(T * 512); o.sup = c.take<float>(T * 512); o.sh_h = c.take<uint16_t>(T * 512);
    o.shared = c.take<float>(T * N); o.sg = c.take<float>(T);
    ScratchAlloc q8 = c;   // the int8 set starts where the FP16 one does
    o.Xs = o.Hh = o.Xq = o.H = o.Hq = kNone;
    if (in.mmq_fallback) {
        // the upper half of Dm's T*K rows of N floats holds the T*K rows of N halves
        o.Xs = in.xs_in_dm ? o.Dm + (uint64_t) T * K * N * sizeof(uint16_t) : c.take<uint16_t>(T * K * N);
        o.Hh = c.take<uint16_t>(T * K * 512);
    }
    if (in.mmq_any) {
        o.Xq = q8.take_bytes(in.q8_x_bytes, 1);
        o.H = q8.take<float>(in.gr_rows * 512);
        o.Hq = q8.take_bytes(in.q8_h_bytes, 1);
    }
    o.used = std::max(c.used, q8.used);
    return o;
}
inline uint64_t moe_set_bytes(size_t T, const MoeIn& in, const Dims& d) { return moe_layout(T, in, d).used; }

/// The hyper-connection block's rows (in the region with hc_in_region, else beside it).
struct HcOffsets { uint64_t xn16, lo, lo16, gated, xn16_lo, lo16_lo, used; };
inline HcOffsets hc_layout(size_t T, bool bf16x2_hc, const Dims& d) {
    ScratchAlloc a;
    HcOffsets o{};
    o.xn16 = a.take<uint16_t>(T * (size_t) d.D); o.lo = a.take<float>(T * (size_t) d.LR); o.lo16 = a.take<uint16_t>(T * (size_t) d.LR);
    o.gated = a.take<float>(T * (size_t) d.D);
    o.xn16_lo = o.lo16_lo = kNone;
    if (bf16x2_hc) { o.xn16_lo = a.take<uint16_t>(T * (size_t) d.D); o.lo16_lo = a.take<uint16_t>(T * (size_t) d.LR); }
    o.used = a.used;
    return o;
}
inline uint64_t hc_set_bytes(size_t T, bool bf16x2_hc, const Dims& d) { return hc_layout(T, bf16x2_hc, d).used; }

/// The experts' group a layer's products read: G experts dequantized to FP16 (dq_gu, dq_d) where some layer keeps the
/// FP16 path, MMQ_GROUP experts' int8 blocks (grp_gu, grp_d) where some layer takes the int8 one and the chunk streams
/// every expert.  One place of the larger.
struct GroupIn {
    bool mmq_fallback = true, mmq_any = false, stream_all_chunk = false;
    int64_t expert_group = 16, gu_elems = 1024ll * 2048, d_elems = 2048ll * 512;
    int64_t mmq_group = 16;
    uint64_t gu_max = 0, d_max = 0;
};
struct GroupOffsets { uint64_t dq_gu, dq_d, grp_gu, grp_d, bytes; };
inline GroupOffsets group_layout(const GroupIn& in) {
    ScratchAlloc dq, q8;
    GroupOffsets o{kNone, kNone, kNone, kNone, 0};
    if (in.mmq_fallback) {
        o.dq_gu = dq.take<uint16_t>((size_t) (in.expert_group * in.gu_elems));
        o.dq_d = dq.take<uint16_t>((size_t) (in.expert_group * in.d_elems));
    }
    if (in.mmq_any && in.stream_all_chunk) {
        o.grp_gu = q8.take<uint8_t>((size_t) ((uint64_t) in.mmq_group * in.gu_max));
        o.grp_d = q8.take<uint8_t>((size_t) ((uint64_t) in.mmq_group * in.d_max));
    }
    o.bytes = std::max(dq.used, q8.used);
    return o;
}
inline uint64_t expert_group_bytes(const GroupIn& in) { return group_layout(in).bytes; }

/// The MMQ group rows cap: a group's scratch holds one group's rows (cap on) or the chunk's T x K.
inline int64_t mmq_group_rows_cap(size_t T, int64_t K, bool cap_on) {
    return cap_on ? std::max<int64_t>((int64_t) T, ((int64_t) T * K + 7) / 8) : (int64_t) T * K;
}

/// Everything the region and group layouts need for one chunk size.
struct CarveIn {
    size_t T = 0;
    Dims dims;
    int64_t n_expert = 0;
    QsaIn qsa;
    bool mmq_any = false, mmq_fallback = true, xs_in_dm = true, hc_in_region = true, bf16x2_hc = false;
    bool group_cap = false;              // mmq_group_rows_cap's switch (Prefill::set_group_cap or ARCHI_MMQ_GROUP_CAP)
    // q8_bytes(rows, cols) of the engine's MMQ module, as the two sizes moe_layout needs; computed by the caller from
    // gr_rows(): gr = mmq_any && !mmq_fallback ? mmq_group_rows_cap(T, K, group_cap) : T * K
    uint64_t q8_x_bytes = 0, q8_h_bytes = 0;
    GroupIn group;
    size_t gr_rows() const {
        return mmq_any && !mmq_fallback ? (size_t) mmq_group_rows_cap(T, dims.K, group_cap) : T * (size_t) dims.K;
    }
};
/// The region (one allocation the attention and MoE halves share, and the hc rows with hc_in_region) and the experts'
/// group, as offsets: region-relative for the sets (each starts at 0), group-relative for the group's pieces.
struct CarvePlan {
    GdnOffsets gdn;
    QsaOffsets qsa;
    MoeOffsets moe;
    HcOffsets hc;
    uint64_t region_bytes = 0;
    GroupOffsets group;
};
inline CarvePlan carve_plan(const CarveIn& in) {
    CarvePlan p{};
    MoeIn m;
    m.n_expert = in.n_expert; m.mmq_any = in.mmq_any; m.mmq_fallback = in.mmq_fallback; m.xs_in_dm = in.xs_in_dm;
    m.gr_rows = in.gr_rows(); m.q8_x_bytes = in.q8_x_bytes; m.q8_h_bytes = in.q8_h_bytes;
    p.gdn = gdn_layout(in.T, in.dims);
    p.qsa = qsa_layout(in.T, in.qsa, in.dims);
    p.moe = moe_layout(in.T, m, in.dims);
    p.hc = hc_layout(in.T, in.bf16x2_hc, in.dims);
    p.region_bytes = std::max({p.gdn.used, p.qsa.used, p.moe.used, in.hc_in_region ? p.hc.used : (uint64_t) 0});
    GroupIn g = in.group;
    g.mmq_any = in.mmq_any; g.mmq_fallback = in.mmq_fallback;
    p.group = group_layout(g);
    return p;
}

/// Origin: own (ArcHitecture) - M9-1 (P1): the qsa select batch (queries scored per launch).  `requested` <= 256 (the default:
/// ARCHI_M9_SEL_BATCH unset or 0) returns 256 = the engine's value, the carve unchanged.  A larger request is rounded down to a
/// multiple of 256 and clamped to the largest value for which the QSA half's scratch (qsa_layout(..).used) still fits the region
/// the carve already has at 256 (the max over the GDN / QSA / MoE / hc halves): +0 bytes of VRAM by construction.  Pure;
/// `base`'s qsa.sel_batch is ignored.
inline int64_t m9_clamp_sel_batch(const CarveIn& base, int64_t requested) {
    if (requested <= 256) return 256;
    CarveIn in = base;
    in.qsa.sel_batch = 256;
    const uint64_t region = carve_plan(in).region_bytes;
    int64_t sb = std::min<int64_t>(requested, ((int64_t) base.T + 255) / 256 * 256);   // more than the chunk's queries is no use
    sb = sb / 256 * 256;
    for (; sb > 256; sb -= 256) {
        in.qsa.sel_batch = sb;
        if (qsa_layout(base.T, in.qsa, base.dims).used <= region) break;
    }
    return std::max<int64_t>(sb, 256);
}

/// The MMQ plan: which layers' experts go through the int8 products, whether any layer keeps the FP16 path, and the
/// largest gate/up and down matrices a group slot holds.
struct MmqPlan {
    bool any = false, fallback = true;
    std::vector<char> layer;                   // per layer: MMQ
    size_t gu_max = 0, d_max = 0;
    int64_t int8_below = INT64_MAX;            // a layer of a chunk takes MMQ while its experts average fewer rows
};
/// What the engine knows of one layer: `takes_mmq` = both weight types supported, up right after gate, no Hadamard fold.
struct MmqLayerIn { bool takes_mmq = false; size_t gu_bytes = 0, d_bytes = 0; };
inline MmqPlan build_mmq_plan(bool wanted_and_native, int64_t layers, const std::vector<MmqLayerIn>& ly) {
    MmqPlan p;
    p.layer.assign((size_t) std::max<int64_t>(layers, 0), 0);
    p.fallback = !wanted_and_native || layers <= 0;
    for (int64_t l = 0; wanted_and_native && l < layers; ++l) {
        const MmqLayerIn& in = ly[(size_t) l];
        if (!in.takes_mmq) { p.fallback = true; continue; }
        p.layer[(size_t) l] = 1;
        p.any = true;
        p.gu_max = std::max(p.gu_max, in.gu_bytes);
        p.d_max = std::max(p.d_max, in.d_bytes);
    }
    return p;
}
/// The first layer that takes MMQ (the one the int8-vs-FP16 timing runs on).
inline int64_t mmq_first_layer(const MmqPlan& p) {
    int64_t first = 0;
    while (!p.layer[(size_t) first]) ++first;
    return first;
}
/// Applies the timed crossover: 0 = FP16 at every size (the plan is cleared), INT64_MAX = int8 everywhere, else both
/// kinds of layer exist (their scratch at one place).
inline void apply_int8_below(MmqPlan& p, int64_t below, int64_t layers) {
    p.int8_below = below;
    if (below == 0) {
        p = MmqPlan{};
        p.layer.assign((size_t) std::max<int64_t>(layers, 0), 0);
    } else if (below != INT64_MAX) {
        p.fallback = true;
    }
}

/// The KV streaming staging pool's takes, in take_stage's order: (field, bytes) with `bytes` = n * element size.
/// field: 0 k_q, 1 k_scale, 2 v_q4, 3 k_q4, 4 v_q, 5 v_scale, 6 k_pool, 7 v_pool.
struct KvStageIn {
    int kv_mode = 0;
    bool hybrid = false, q4 = false, int8 = false;
    size_t rows = 0, head_dim = 0, q4_bytes_per_head = 0;
};
struct KvStageTake { int field; uint64_t n, elem; };
inline std::vector<KvStageTake> kv_stage_takes(const KvStageIn& in) {
    std::vector<KvStageTake> t;
    if (in.kv_mode != 1) return t;
    const uint64_t rows = in.rows, hd = in.head_dim, sc = in.head_dim / 64, q4 = in.q4_bytes_per_head;
    if (in.hybrid) {   // K8V4: the three runs of kKvHybrid
        t = {{0, rows * hd, 1}, {1, rows * sc, 2}, {2, rows * q4, 1}};
    } else if (in.q4) {
        t = {{3, rows * q4, 1}, {2, rows * q4, 1}};
    } else if (in.int8) {
        t = {{0, rows * hd, 1}, {4, rows * hd, 1}, {1, rows * sc, 2}, {5, rows * sc, 2}};
    } else {
        t = {{6, rows * hd, 2}, {7, rows * hd, 2}};
    }
    return t;
}

/// Prefill::bytes_needed: the allocation sequence of `init`, counted (the sequence is the engine's, including what it
/// counts differently from carve: bo, the MMQ bounds, the ring's per-slot takes).
struct BytesIn {
    CarveIn carve;
    uint64_t gemm_scratch_elems = 32ll << 20;   // uint16 elements
    bool emb_reuse_account = false, bf16x2 = false;
    int64_t step_count = 0, ng_hc_dim = 0;
    int64_t mmq_group = 16;
    bool chunk_below_stream_all = false;        // T < STREAM_ALL_MIN
    uint64_t mmq_ring_bytes = 0;                // MMQ_RING * MMQ_SLOT()
    int ring_slots = 0;
    uint64_t maxblob = 0;
    std::vector<KvStageTake> stage;             // empty: none (or stage_own's separate allocation)
};
inline uint64_t bytes_needed_b70(const BytesIn& in) {
    const size_t T = in.carve.T;
    const Dims& d = in.carve.dims;
    const size_t N = (size_t) d.N, ne = (size_t) in.carve.n_expert;
    ScratchAlloc o;
    o.take<uint16_t>((size_t) in.gemm_scratch_elems);
    o.take<float>(T * N); o.take<float>(T * (size_t) d.D); o.take<float>(T * (size_t) d.HC);
    if (!in.carve.hc_in_region) o.take<uint8_t>((size_t) hc_set_bytes(T, in.carve.bf16x2_hc, d));
    o.take<float>(T * (size_t) d.HC); o.take<float>(T * N); o.take<uint16_t>(T * N); o.take<uint16_t>(T * N);
    if (!in.emb_reuse_account) o.take<float>(T * N);   // bo: aliases emb in carve; still counted unless ARCHI_EMB_REUSE_ACCOUNT=1
    if (in.bf16x2) o.take<uint16_t>(T * N);
    o.take<int32_t>(T * (size_t) in.step_count);
    const CarvePlan cp = carve_plan(in.carve);
    o.take<uint8_t>((size_t) cp.region_bytes);
    if (const uint64_t gb = cp.group.bytes) o.take<uint8_t>((size_t) gb);
    o.take<int32_t>(ne + 1);
    if (in.carve.mmq_any) {
        o.take<int32_t>(T * (size_t) d.K);
        o.take<int32_t>((size_t) (2 * (in.carve.n_expert + in.carve.n_expert / in.mmq_group + 2)));
        o.take<int32_t>((size_t) (4 * in.carve.n_expert));
        if (in.chunk_below_stream_all) o.take<uint8_t>((size_t) in.mmq_ring_bytes);
    }
    for (int i = 0; i < in.ring_slots; ++i) o.take<uint8_t>((size_t) in.maxblob);
    o.take<float>(T * N);
    o.take<float>((size_t) in.ng_hc_dim);
    for (const KvStageTake& t : in.stage) o.take_bytes(t.n, t.elem);
    return o.used + (8u << 20);   // alignment slack
}

// =====================================================================================================================
// B. KVA applicability and the expert stream
// =====================================================================================================================

/// ARCHI_KVA's approximate-prefix plan of one run: positions [0, frontier) are approximated in the layers at and after
/// `split`.  `only`: 0 all, 1 GDN layers only, 2 QSA layers only (KvaConfig::Only's order).
struct KvaPlan {
    bool run = false;
    int64_t split = 1, frontier = 0, suffix = 0;
    int only = 0;
    int64_t positions = 0, chunks = 0;   // what actually took the approximate path (diagnostics)
    /// a chunk is approximated when its last position is before the suffix frontier (a layer never splits one chunk)
    bool chunk_approx(int64_t p0, int64_t T) const { return run && (p0 + T <= frontier); }
    /// whether layer l of an approximated chunk is state-only (no consumer for its output)
    bool skips_layer(bool approx, int64_t l, bool is_qsa) const {
        return approx && l >= split && (only == 0 || (only == 1) == !is_qsa);
    }
    void note_chunk(bool approx, int64_t T) { if (approx) { positions += T; ++chunks; } }
};
inline KvaPlan kva_plan_make(bool run, int64_t cfg_split, int64_t suffix, int only, int64_t n_layers, int64_t n) {
    KvaPlan p;
    p.run = run;
    p.split = std::min<int64_t>(std::max<int64_t>(cfg_split, 1), n_layers);
    p.suffix = suffix;
    p.frontier = std::max<int64_t>(0, n - suffix);
    p.only = only;
    return p;
}

/// One expert of a chunk's stream, in launch order: layer, expert, its blob in pinned/mapped memory (null: a transient
/// source copies it), and its stager job (-1: DMA'd straight from `blob`).
struct StreamEntry { int32_t l, e; const uint8_t* blob; int job; };
/// A stager job of the stream (the same shape as prefill_stager_b70::StagerCore::Job).
struct StreamJob { const uint8_t* src; size_t bytes; void* from; int32_t l, e; };

/// The expert source, as value-copied queries.
struct SeqOps {
    void* ctx = nullptr;
    bool (*resident)(void* ctx, int64_t l, int32_t e) = nullptr;   // in the expert cache: not streamed (null: none are)
    bool (*transient)(void* ctx, int64_t l, int32_t e) = nullptr;
    const uint8_t* (*blob)(void* ctx, int64_t l, int32_t e) = nullptr;
    bool (*pinned)(void* ctx, int64_t l, int32_t e) = nullptr;
    uint64_t (*blob_bytes)(void* ctx, int64_t l) = nullptr;
    void* source = nullptr;                                         // StreamJob::from of a transient blob
};
/// Appends layer l's entries (and jobs) in id order, as the engine's walk does.  false: an expert without a blob.
inline bool append_layer_stream(const SeqOps& ops, int64_t l, int32_t n_expert, std::vector<StreamEntry>& seq,
                                std::vector<StreamJob>& jobs) {
    for (int32_t e = 0; e < n_expert; ++e) {
        if (ops.resident && ops.resident(ops.ctx, l, e)) continue;
        const bool tr = ops.transient(ops.ctx, l, e);   // copied by the source in the stager (never pinned)
        const uint8_t* b = tr ? nullptr : ops.blob(ops.ctx, l, e);
        if (!tr && !b) return false;
        int job = -1;
        if (tr || !ops.pinned(ops.ctx, l, e)) {
            job = (int) jobs.size();
            jobs.push_back({b, (size_t) ops.blob_bytes(ops.ctx, l), tr ? ops.source : nullptr, (int32_t) l, e});
        }
        seq.push_back({(int32_t) l, e, b, job});
    }
    return true;
}

/// One chunk's stream: entries for the layers [lb, le) that are not skipped, `start[l]` = the first entry of layer l
/// (and of every layer from `le` on: the end).
struct ChunkStream {
    std::vector<StreamEntry> seq;
    std::vector<size_t> start;   // [n_layers + 1]
};
template <class Skips>
inline bool build_chunk_stream(const SeqOps& ops, int64_t lb, int64_t le, int64_t n_layers, int32_t n_expert,
                               Skips&& skips, ChunkStream& cs, std::vector<StreamJob>& jobs) {
    cs.start.assign((size_t) n_layers + 1, 0);
    for (int64_t l = lb; l < le; ++l) {
        cs.start[(size_t) l] = cs.seq.size();
        if (skips(l)) continue;   // no transfer for a layer whose MoE half is skipped
        if (!append_layer_stream(ops, l, n_expert, cs.seq, jobs)) return false;
    }
    for (int64_t l = std::max<int64_t>(le, 0); l <= n_layers; ++l) cs.start[(size_t) l] = cs.seq.size();
    return true;
}

/// The cross-chunk stream (ARCHI_PREFILL_CROSS_CHUNK): one sequence over the run's stream_all chunks, at global
/// indices (ring slot = index % ring).
struct CrossStream {
    std::vector<StreamEntry> seq;
    std::vector<std::vector<size_t>> start;   // [chunk][layer]: global index of the layer's first entry (empty: not stream_all)
    std::vector<size_t> base;                 // [chunk]: global index of its first entry
    std::vector<StreamJob> jobs;
    bool enabled = false;
};
/// Whether the run's chunks qualify: two or more stream_all chunks, forming a prefix of the chunks.
inline bool cross_chunk_qualifies(int64_t n, int64_t chunk, int64_t stream_all_min) {
    if (n <= 0) return false;
    const int64_t nch = (n + chunk - 1) / chunk;
    int64_t n_stream = 0;
    bool prefix = true, seen_short = false;
    for (int64_t ci = 0; ci < nch; ++ci) {
        const int64_t Tc = std::min(chunk, n - ci * chunk);
        if (Tc >= stream_all_min) { ++n_stream; if (seen_short) prefix = false; }
        else seen_short = true;
    }
    return n_stream >= 2 && prefix;
}
/// Builds the whole run's stream.  `approx_of(c0, Tc)` = the chunk's KVA flag; `skips(approx, l)` = the layer's.
/// Returns false on an expert without a blob; `enabled` stays false when the job count passes the stager's 24 bits.
template <class Approx, class Skips>
inline bool build_cross_stream(const SeqOps& ops, int64_t n, int64_t chunk, int64_t stream_all_min, int64_t lb, int64_t le,
                               int64_t n_layers, int32_t n_expert, Approx&& approx_of, Skips&& skips, CrossStream& xs) {
    const int64_t nch = (n + chunk - 1) / chunk;
    xs.start.assign((size_t) nch, {});
    xs.base.assign((size_t) nch, 0);
    for (int64_t ci = 0; ci < nch; ++ci) {
        const int64_t c0 = ci * chunk, Tc = std::min(chunk, n - c0);
        if (Tc < stream_all_min) continue;
        const bool approx = approx_of(c0, Tc);
        xs.base[(size_t) ci] = xs.seq.size();
        std::vector<size_t>& st = xs.start[(size_t) ci];
        st.assign((size_t) n_layers + 1, 0);
        for (int64_t l = lb; l < le; ++l) {
            st[(size_t) l] = xs.seq.size();
            if (skips(approx, l)) continue;
            if (!append_layer_stream(ops, l, n_expert, xs.seq, xs.jobs)) return false;
        }
        for (int64_t l = std::max<int64_t>(le, 0); l <= n_layers; ++l) st[(size_t) l] = xs.seq.size();
    }
    if (xs.jobs.size() > 0xffffffu) { xs.seq.clear(); xs.enabled = false; return true; }   // the stager's 24-bit job index
    xs.enabled = true;
    return true;
}

/// The expert-stream issuer: a thread issues entry `idx` (a DMA into ring slot idx % ring) once the entry `ring` before
/// it is consumed.  The counters are the consumer's view (`issued` = how many are queued, `consumed` = how many it has
/// given back).  The thread's life is wrapped by the engine's per-thread scope (`run_scoped`, e.g. the GPU device), and
/// every exit path stops and joins it (the destructor included).
class StreamIssuer {
public:
    struct Ops {
        void* ctx = nullptr;
        void (*issue)(void* ctx, size_t idx, uint32_t slot, const StreamEntry& en) = nullptr;
        void (*run_scoped)(void* ctx, void (*body)(void*), void* arg) = nullptr;
    };
    std::atomic<size_t> issued{0}, consumed{0};
    StreamIssuer() = default;
    StreamIssuer(const StreamIssuer&) = delete;
    StreamIssuer& operator=(const StreamIssuer&) = delete;
    ~StreamIssuer() { stop_and_join(); }
    /// `seq` must outlive the thread (it is read by reference).  `consumed0`: the global index the stream starts at.
    void start(const std::vector<StreamEntry>* seq, size_t ring, const Ops& ops) {
        seq_ = seq; ring_ = ring; ops_ = ops;
        stop_.store(false);
        th_ = std::thread([this] {
            if (ops_.run_scoped) ops_.run_scoped(ops_.ctx, [](void* self) { static_cast<StreamIssuer*>(self)->loop(); }, this);
            else loop();
        });
    }
    bool running() const { return th_.joinable(); }
    /// Waits for the thread to finish (every entry issued).
    void join() { if (th_.joinable()) th_.join(); }
    /// An early exit: stop, then join (idempotent).
    void stop_and_join() { if (th_.joinable()) { stop_.store(true); th_.join(); } }
private:
    void loop() {
        for (size_t idx = 0; idx < seq_->size(); ++idx) {
            while (idx >= consumed.load(std::memory_order_acquire) + ring_) {
                if (stop_.load(std::memory_order_acquire)) return;
                std::this_thread::yield();
            }
            ops_.issue(ops_.ctx, idx, (uint32_t) (idx % ring_), (*seq_)[idx]);
            issued.store(idx + 1, std::memory_order_release);
        }
    }
    const std::vector<StreamEntry>* seq_ = nullptr;
    size_t ring_ = 1;
    Ops ops_;
    std::atomic<bool> stop_{false};
    std::thread th_;
};

// =====================================================================================================================
// C. CPU/GPU share controller and the MoE 3-way host grouping
// =====================================================================================================================

/// ARCHI_PREFILL_CPU_SHARE (auto): the measured share and the gate.  Running means of the CPU's ms per expert and the
/// GPU's per streamed expert; adjacent layers of the two arms give a ratio (with / without) and the median of the last
/// kRatios decides.  All the arithmetic is the engine's, in its order.
class CpuShareController {
public:
    static constexpr int kRatios = 5;
    static constexpr int64_t kProbe = 29;       // CPU_PROBE: a prime, so the probes move across the layers
    static constexpr int kMinRatios = 3;        // CPU_MIN_RATIOS
    double cpu_c_ms = 0, cpu_g_ms = 0, cpu_share_now = 0.5;
    bool cpu_gate = false;                      // the median ratio is below 1: the layers that share are the cheaper ones
    int64_t cpu_layers = 0, cpu_first_l = -1;
    int pend_wall = 0, pend_set = 0, pend_l = 0;
    int64_t pend_wall_n = 0;
    bool cpu_pend = false;
    double pend_cpu_ms = 0;
    int64_t pend_n_cpu = 0, pend_n_gpu = 0;
    int cpu_nratio = 0;

    struct Arm { bool share; int set; bool cold; };
    /// An eligible layer's arm: the first layers alternate (without first) until kMinRatios ratios are in, then the
    /// cheaper arm, and every kProbe-th layer the other one.  `set` is the wall events' pair.
    Arm pick_arm(int64_t l) {
        const int64_t i = cpu_layers++;
        Arm a;
        a.share = cpu_nratio < kMinRatios ? (i & 1) != 0 : (i % kProbe == 0) != cpu_gate;
        if (cpu_first_l < 0) cpu_first_l = l;
        a.cold = l == cpu_first_l;
        a.set = (int) (i & 1);
        return a;
    }
    /// The last CPU-sharing layer's GPU time is final (g_ms between its two events).
    void on_gpu_time(float g_ms) {   // (the caller clears cpu_pend first: a failed event query still clears it)
        constexpr double a = 0.25;
        const double c = pend_cpu_ms / (double) pend_n_cpu, gm = g_ms / (double) pend_n_gpu;
        cpu_c_ms = cpu_c_ms > 0 ? cpu_c_ms + a * (c - cpu_c_ms) : c;
        cpu_g_ms = cpu_g_ms > 0 ? cpu_g_ms + a * (gm - cpu_g_ms) : gm;
        cpu_share_now = std::clamp(cpu_g_ms / (cpu_c_ms + cpu_g_ms), 0.05, 0.9);
    }
    /// A sharing layer ended: its CPU ms and the experts each side took (n_stream > n_cpu).
    void note_pending(double cpu_ms, int64_t n_cpu, int64_t n_stream) {
        cpu_pend = true;
        pend_cpu_ms = cpu_ms;
        pend_n_cpu = n_cpu;
        pend_n_gpu = n_stream - n_cpu;
    }
    /// An eligible layer's wall events are recorded (arm 2 = with the share, 1 = without).
    void note_wall(int set, bool arm_share, int64_t l, int64_t n_stream) {
        pend_wall = arm_share ? 2 : 1;
        pend_set = set;
        pend_l = (int) l;
        pend_wall_n = n_stream;
    }
    /// The last eligible layer's wall (w_ms between its events), and its ratio to the one before it.  Returns the
    /// per-expert wall `w` (for the debug line).
    double on_wall(float w_ms) {
        const double w = w_ms / (double) pend_wall_n;
        if (last_arm_ != 0 && last_arm_ != pend_wall && pend_l > last_l_) {   // same chunk
            std::rotate(cpu_ratio_, cpu_ratio_ + 1, cpu_ratio_ + kRatios);
            cpu_ratio_[kRatios - 1] = pend_wall == 2 ? w / last_w_ : last_w_ / w;
            cpu_nratio = std::min(cpu_nratio + 1, kRatios);
            double v[kRatios];
            std::copy(cpu_ratio_ + kRatios - cpu_nratio, cpu_ratio_ + kRatios, v);
            std::nth_element(v, v + cpu_nratio / 2, v + cpu_nratio);   // even: the upper one
            cpu_gate = v[cpu_nratio / 2] < 1.0;
        }
        last_arm_ = pend_wall;
        last_l_ = pend_l;
        last_w_ = w;
        return w;
    }
    void clear_wall() { pend_wall = 0; }
    /// The share this layer takes: a fixed one (>= 0), else the measured one on the sharing arm, else none.
    double share_for(double fixed_share, bool arm_share) const {
        return fixed_share >= 0.0 ? fixed_share : arm_share ? cpu_share_now : 0.0;
    }
private:
    int last_arm_ = 0, last_l_ = 0;
    double last_w_ = 0;
    double cpu_ratio_[kRatios] = {};
};

/// The MoE layer's host grouping.  `cnt[e]` = the tokens routed to expert e; `resident[e]` = non-zero when the expert is
/// in the cache for this layer (null: none).  The sort keys, tie-breakers and emission orders are the engine's: the rows
/// of the three sides (GPU, CPU, helper) are laid out GPU first, then the CPU's, then the helper's, each in expert order.
struct PrefillMoeGroupPlanner {
    /// The experts the helper GPU computes: held there, resident here? no; at most max_rows tokens; and their rows within
    /// `cap` in all.  `holds(ctx, e)` last, as the engine asks.
    struct Helper {
        std::vector<char> on;   // empty: none
        int64_t rows = 0, n = 0;
    };
    template <class Holds>
    static Helper select_helper(const int32_t* cnt, const char* resident, int32_t n_expert, int64_t max_rows, int64_t cap,
                                Holds&& holds) {
        Helper h;
        for (int32_t e = 0; e < n_expert; ++e) {
            const int32_t c = cnt[e];
            if (c == 0 || c > max_rows || h.rows + c > cap || (resident && resident[e]) || !holds(e)) continue;
            if (h.on.empty()) h.on.assign((size_t) n_expert, 0);
            h.on[(size_t) e] = 1;
            h.rows += c;
            ++h.n;
        }
        return h;
    }
    /// The CPU's candidates: the streamed experts (not resident, not the helper's) with at most `max_tokens` tokens whose
    /// blob the CPU can read from RAM, as (tokens, expert) sorted ascending (fewest tokens first, ties by expert id).
    struct CpuCand {
        std::vector<std::pair<int32_t, int32_t>> cand;
        int64_t n_stream = 0;
    };
    template <class CpuReadable>
    static CpuCand cpu_candidates(const int32_t* cnt, const char* resident, const std::vector<char>& on_help,
                                  int32_t n_expert, int32_t max_tokens, CpuReadable&& readable) {
        CpuCand r;
        for (int32_t e = 0; e < n_expert; ++e) {
            const int32_t c = cnt[e];
            if (c == 0 || (resident && resident[e]) || (!on_help.empty() && on_help[(size_t) e])) continue;
            ++r.n_stream;
            if (c <= max_tokens && readable(e)) r.cand.emplace_back(c, e);
        }
        std::sort(r.cand.begin(), r.cand.end());
        return r;
    }
    /// How many of the candidates the CPU takes: llround(share * n_stream), at most all of them.
    static size_t cpu_take(const CpuCand& c, double share) {
        return std::min(c.cand.size(), (size_t) std::llround(share * (double) c.n_stream));
    }
    struct Cpu {
        std::vector<char> on;                      // empty: none
        std::vector<const uint8_t*> blob;          // their blobs, taken on the launching thread
        int64_t rows = 0, n = 0;
    };
    /// The CPU's experts: the first `take` candidates that have a blob (one without stays on the GPU).
    template <class BlobOf>
    static Cpu cpu_pick(const CpuCand& c, size_t take, int32_t n_expert, BlobOf&& blob_of) {
        Cpu r;
        for (size_t i = 0; i < c.cand.size() && r.n < (int64_t) take; ++i) {
            const int32_t e = c.cand[i].second;
            const uint8_t* b = blob_of(e);
            if (b == nullptr) continue;
            if (r.on.empty()) {
                r.on.assign((size_t) n_expert, 0);
                r.blob.assign((size_t) n_expert, nullptr);
            }
            r.on[(size_t) e] = 1;
            r.blob[(size_t) e] = b;
            r.rows += c.cand[i].first;
            ++r.n;
        }
        return r;
    }
    /// The GPU's experts in launch order: first (out of id order) the fusable ones, then the rest by id; with `group_sort`
    /// (an MMQ layer, nothing fusable, more than `mmq_group` experts, all resident) the whole order in falling row count
    /// (stable: ties keep id order).  `nf` = how many are fusable.
    struct Order {
        std::vector<int32_t> order;
        size_t nf = 0;
    };
    template <class Fusable>
    static Order gpu_order(const int32_t* cnt, const std::vector<char>& on_cpu, const std::vector<char>& on_help,
                           int32_t n_expert, Fusable&& fusable, bool group_sort_ok, size_t mmq_group,
                           const char* resident) {
        auto gpu_side = [&](int32_t e) {
            return (on_cpu.empty() || !on_cpu[(size_t) e]) && (on_help.empty() || !on_help[(size_t) e]);
        };
        Order o;
        for (int32_t e = 0; e < n_expert; ++e)
            if (cnt[e] > 0 && gpu_side(e) && fusable(e)) o.order.push_back(e);
        o.nf = o.order.size();
        for (int32_t e = 0; e < n_expert; ++e)
            if (cnt[e] > 0 && gpu_side(e) && !fusable(e)) o.order.push_back(e);
        if (group_sort_ok && o.nf == 0 && resident && o.order.size() > mmq_group &&
            std::all_of(o.order.begin(), o.order.end(), [&](int32_t e) { return resident[e] != 0; }))
            std::stable_sort(o.order.begin(), o.order.end(), [&](int32_t a, int32_t b) { return cnt[a] > cnt[b]; });
        return o;
    }
    /// The experts' first rows: `off[e]` for the GPU's in `order`, then the CPU's block, then the helper's, off[n_expert]
    /// = the total.  `off` has n_expert + 1 entries.
    static void row_offsets(const int32_t* cnt, const std::vector<int32_t>& order, const std::vector<char>& on_cpu,
                            const std::vector<char>& on_help, int32_t n_expert, std::vector<int32_t>& off) {
        int32_t at = 0;
        for (const int32_t e : order) { off[(size_t) e] = at; at += cnt[e]; }
        for (int32_t e = 0; e < n_expert && !on_cpu.empty(); ++e)   // the CPU's block
            if (on_cpu[(size_t) e]) { off[(size_t) e] = at; at += cnt[e]; }
        for (int32_t e = 0; e < n_expert && !on_help.empty(); ++e)   // the helper's, last
            if (on_help[(size_t) e]) { off[(size_t) e] = at; at += cnt[e]; }
        off[(size_t) n_expert] = at;
    }
    /// The host fallback of the GPU's scatter: slot_host[i] = row of routed id i, src_host[row] = its token.
    template <class Vec>
    static void slots_and_sources(Vec& ids, int64_t T, int64_t K, const std::vector<int32_t>& off, int32_t n_expert,
                                  Vec& slot_host, Vec& src_host) {
        std::vector<int32_t> fill(off.begin(), off.begin() + n_expert);
        for (int64_t i = 0; i < T * K; ++i) {
            const int32_t e = ids[(size_t) i];
            const int32_t p = fill[(size_t) e]++;
            slot_host[(size_t) i] = p;
            src_host[(size_t) p] = (int32_t) (i / K);
        }
    }
    /// The grouped products' row bounds (the FP16 path): order's first rows and the total.
    template <class Vec>
    static void fp16_bounds(const std::vector<int32_t>& order, const std::vector<int32_t>& off, int64_t rows_gpu, Vec& xb) {
        xb.resize(order.size() + 1);
        for (size_t j = 0; j < order.size(); ++j) xb[j] = off[(size_t) order[j]];
        xb[order.size()] = (int32_t) rows_gpu;
    }
    /// The MMQ groups over `order`: up to `mmq_group` experts, ended early when the rows would pass `cap` (an expert
    /// alone may pass it); `bounds` = n + 1 absolute bounds, then mmq_group + 1 relative ones a group; `ids_rel[r]` = r
    /// minus its group's first row.
    struct MmqGroups {
        std::vector<int32_t> start, of, pos;   // the groups' starts (ng + 1), and expert j's group and place
        size_t n = 0, ng = 0;
    };
    template <class Vec>
    static MmqGroups mmq_groups(const int32_t* cnt, const std::vector<int32_t>& order, const std::vector<int32_t>& off,
                                int64_t rows_gpu, int64_t cap, size_t mmq_group, int64_t T, int64_t K, Vec& bounds,
                                Vec& ids_rel) {
        MmqGroups g;
        const size_t n = order.size();
        g.n = n;
        g.of.assign(n, 0);
        g.pos.assign(n, 0);
        for (size_t j = 0, rows = 0; j < n; ++j) {
            const int64_t c = cnt[order[j]];
            if (g.start.empty() || j - (size_t) g.start.back() >= mmq_group || (int64_t) rows + c > cap) {
                g.start.push_back((int32_t) j);
                rows = 0;
            }
            g.of[j] = (int32_t) (g.start.size() - 1);
            g.pos[j] = (int32_t) (j - (size_t) g.start.back());
            rows += (size_t) c;
        }
        g.start.push_back((int32_t) n);
        g.ng = g.start.size() - 1;
        bounds.resize(n + 1 + g.ng * (mmq_group + 1));
        for (size_t j = 0; j < n; ++j) bounds[j] = off[(size_t) order[j]];
        bounds[n] = (int32_t) rows_gpu;
        ids_rel.resize((size_t) (T * K));
        for (size_t gi = 0; gi < g.ng; ++gi) {
            const size_t j0 = (size_t) g.start[gi], j1 = (size_t) g.start[gi + 1];
            for (size_t i = 0; i <= mmq_group; ++i)
                bounds[n + 1 + gi * (mmq_group + 1) + i] = bounds[std::min(j1, j0 + i)] - bounds[j0];
            // the gate/up product writes a group's rows from 0 (GU holds one group): row r -> r - first
            for (int32_t r = bounds[j0]; r < bounds[j1]; ++r) ids_rel[(size_t) r] = r - bounds[j0];
        }
        return g;
    }
};

// =====================================================================================================================
// D. The layer-split hand-off's worker queue
// =====================================================================================================================

/// ARCHI_HANDOFF_PIPE: one thread that runs the jobs in turn (a thread per chunk was ~1 ms from the hand-off to the
/// next stage's first call).  `on_start` (a plain function, copied by value) pins the thread to the spare CPUs.
class PrefillWorkerQueue {
public:
    explicit PrefillWorkerQueue(void (*on_start)() = nullptr) : on_start_(on_start) {
        th_ = std::thread([this] {
            if (on_start_) on_start_();
            for (;;) {
                std::packaged_task<bool()> job;
                {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait(lk, [this] { return stop_ || !jobs_.empty(); });
                    if (jobs_.empty()) return;   // stopped, and every job taken has run (no broken promise)
                    job = std::move(jobs_.front());
                    jobs_.pop_front();
                }
                job();
            }
        });
    }
    PrefillWorkerQueue(const PrefillWorkerQueue&) = delete;
    PrefillWorkerQueue& operator=(const PrefillWorkerQueue&) = delete;
    std::future<bool> submit(std::packaged_task<bool()> job) {
        std::future<bool> f = job.get_future();
        {
            std::lock_guard<std::mutex> lk(mu_);
            jobs_.push_back(std::move(job));
        }
        cv_.notify_one();
        return f;
    }
    ~PrefillWorkerQueue() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_one();
        if (th_.joinable()) th_.join();
    }
private:
    void (*on_start_)() = nullptr;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::packaged_task<bool()>> jobs_;
    bool stop_ = false;
    std::thread th_;
};

/// The dispatch half of a link: `job` on the worker (when `use_worker`) or on a thread of its own, its result a future.
/// The caller's `wait` blocks on it and its destructor waits for the chain's last chunk.
class PrefillLinkCore {
public:
    PrefillLinkCore() = default;
    PrefillLinkCore(const PrefillLinkCore&) = delete;
    PrefillLinkCore& operator=(const PrefillLinkCore&) = delete;
    ~PrefillLinkCore() { if (run_.valid()) run_.wait(); }   // before the worker that would run the next one goes
    void dispatch(std::function<bool()> job, bool use_worker, void (*on_worker_start)() = nullptr) {
        if (use_worker) {
            if (!worker_) worker_ = std::make_unique<PrefillWorkerQueue>(on_worker_start);
            run_ = worker_->submit(std::packaged_task<bool()>(std::move(job)));
        } else {
            run_ = std::async(std::launch::async, std::move(job));
        }
    }
    /// true when nothing was started or the last job returned true.
    bool wait() { return !run_.valid() || run_.get(); }
private:
    std::future<bool> run_;
    std::unique_ptr<PrefillWorkerQueue> worker_;   // declared last: destroyed first, after ~PrefillLinkCore's wait
};

}  // namespace archi_own::prefill_planner_b70
