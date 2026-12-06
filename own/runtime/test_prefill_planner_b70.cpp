// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/test_prefill_planner_b70.cpp - ArcHitecture M7-4 (B4): CPU-only test of prefill_planner_b70.hpp.
// The oracles below are the engine's original inline code (prefill.cpp before the extraction), copied literally.
#include "prefill_planner_b70.hpp"

#include <chrono>
#include <cstdio>
#include <random>

namespace pp = archi_own::prefill_planner_b70;

static int g_cases = 0, g_fail = 0;
static void check(bool ok, const char* what, long long a = 0, long long b = 0) {
    ++g_cases;
    if (!ok) { ++g_fail; std::fprintf(stderr, "FAIL: %s (%lld vs %lld)\n", what, a, b); }
}

// ---- the original Alloc (count / base modes), literally
struct RefAlloc {
    uint8_t* base = nullptr;
    uint64_t cap = 0, used = 0;
    bool count_only = false;
    template <typename T> T* take(size_t n, bool& ok) {
        const uint64_t bytes = ((uint64_t) n * sizeof(T) + 256 + 255) & ~255ull;
        if (count_only) { used += bytes; return nullptr; }
        if (used + bytes > cap) { ok = false; return nullptr; }
        T* p = reinterpret_cast<T*>(base + used);
        used += bytes;
        return p;
    }
};
constexpr int64_t N = 2560, HC = 4, D = N * HC, LR = 320, K = 10, C = 10240, ZV = 6144, HV = 48;

static uint64_t ref_gdn(size_t T) {
    RefAlloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * C, ok); a.take<float>(T * ZV, ok); a.take<float>(T * 2 * HV, ok); a.take<float>(T * HV, ok);
    a.take<float>(T * HV, ok); a.take<float>(T * C, ok); a.take<float>(T * ZV, ok); a.take<uint16_t>(T * ZV, ok);
    return a.used;
}
static uint64_t ref_qsa(size_t T, int64_t cap, int64_t max_blocks, int64_t sel_batch, int64_t attn_batch, uint64_t asf) {
    RefAlloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * 512, ok); a.take<float>(T * 512, ok); a.take<float>(T * 12288, ok); a.take<float>(T * ZV, ok);
    a.take<float>(T * 128, ok); a.take<float>(T * 512, ok); a.take<float>(T * ZV, ok); a.take<uint16_t>(T * ZV, ok);
    a.take<int32_t>(T * (size_t) cap, ok);
    a.take<float>((size_t) sel_batch * (size_t) max_blocks, ok);
    a.take<float>((size_t) attn_batch * asf, ok);
    return a.used;
}
static uint64_t ref_moe(size_t T, int64_t n_expert, bool any, bool fallback, bool xs_in_dm, size_t GR, uint64_t q8x, uint64_t q8h) {
    RefAlloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * n_expert, ok); a.take<float>(T * K, ok); a.take<int32_t>(T * K, ok); a.take<int32_t>(T * K, ok);
    a.take<int32_t>(T * K, ok);
    a.take<float>(GR * 1280, ok);
    a.take<float>(T * K * N, ok); a.take<float>(T * 640, ok);
    a.take<float>(T * 640, ok); a.take<uint16_t>(T * 640, ok); a.take<float>(T * N, ok); a.take<float>(T, ok);
    RefAlloc q8 = a;
    if (fallback) {
        if (!xs_in_dm) a.take<uint16_t>(T * K * N, ok);
        a.take<uint16_t>(T * K * 640, ok);
    }
    if (any) {
        q8.take<uint8_t>(q8x, ok);
        q8.take<float>(GR * 640, ok);
        q8.take<uint8_t>(q8h, ok);
    }
    return std::max(a.used, q8.used);
}
static uint64_t ref_hc(size_t T, bool bf) {
    RefAlloc a; a.count_only = true; bool ok = true;
    a.take<uint16_t>(T * D, ok); a.take<float>(T * LR, ok); a.take<uint16_t>(T * LR, ok); a.take<float>(T * D, ok);
    if (bf) { a.take<uint16_t>(T * D, ok); a.take<uint16_t>(T * LR, ok); }
    return a.used;
}

static void test_carve() {
    // alignment rule
    check(pp::ScratchAlloc::bytes_of(0, 4) == 256, "take of 0 -> 256 (the +256 pad rounds to 256)");
    check(pp::ScratchAlloc::bytes_of(1, 4) == 512, "take of 4 B -> 512");
    check(pp::ScratchAlloc::bytes_of(63, 4) == 512 && pp::ScratchAlloc::bytes_of(64, 4) == 512 && pp::ScratchAlloc::bytes_of(65, 4) == 768,
          "256-byte steps", (long long) pp::ScratchAlloc::bytes_of(65, 4));
    pp::ScratchAlloc cap;
    cap.cap = 1000;
    check(cap.take<uint8_t>(500) == 0 && cap.ok, "take within cap");
    check(cap.take<uint8_t>(500) == pp::kNone && !cap.ok && cap.failed_bytes == 768, "take over cap fails, remembers bytes");

    const size_t Ts[] = {1, 7, 64, 1000, 2048, 4096, 8192};
    for (size_t T : Ts)
        for (int mode = 0; mode < 4; ++mode) {   // 0: fallback only, 1: any only, 2: both, 3: any only + group cap
            const bool any = mode != 0, fallback = mode == 0 || mode == 2, cap_on = mode == 3, xs = (T & 1) != 0;
            pp::CarveIn in;
            in.T = T; in.n_expert = 512;
            in.qsa.cap = 2048; in.qsa.max_blocks = 4099; in.qsa.sel_batch = 256; in.qsa.attn_batch = 32; in.qsa.attn_scratch_floats = 33333;
            in.mmq_any = any; in.mmq_fallback = fallback; in.xs_in_dm = xs; in.hc_in_region = true; in.bf16x2_hc = (T % 3) == 0;
            in.group_cap = cap_on;
            const size_t GR = in.gr_rows();
            const size_t want_gr = any && !fallback ? (size_t) std::max<int64_t>((int64_t) T, cap_on ? ((int64_t) T * K + 7) / 8 : (int64_t) T * K) : T * K;
            check(GR == want_gr || (!cap_on && GR == T * K), "gr_rows", (long long) GR, (long long) want_gr);
            in.q8_x_bytes = (uint64_t) (T * K) * 2900 + 17; in.q8_h_bytes = (uint64_t) GR * 800 + 5;
            const pp::CarvePlan p = pp::carve_plan(in);
            check(p.gdn.used == ref_gdn(T), "gdn bytes", (long long) p.gdn.used, (long long) ref_gdn(T));
            check(p.qsa.used == ref_qsa(T, 2048, 4099, 256, 32, 33333), "qsa bytes");
            check(p.moe.used == ref_moe(T, 512, any, fallback, xs, GR, in.q8_x_bytes, in.q8_h_bytes), "moe bytes",
                  (long long) p.moe.used, (long long) ref_moe(T, 512, any, fallback, xs, GR, in.q8_x_bytes, in.q8_h_bytes));
            check(p.hc.used == ref_hc(T, in.bf16x2_hc), "hc bytes");
            const uint64_t want_region = std::max({ref_gdn(T), ref_qsa(T, 2048, 4099, 256, 32, 33333),
                                                   ref_moe(T, 512, any, fallback, xs, GR, in.q8_x_bytes, in.q8_h_bytes), ref_hc(T, in.bf16x2_hc)});
            check(p.region_bytes == want_region, "region = max of the sets");
            // offsets: every buffer 256-aligned, in increasing order, inside the set, FP16/int8 sets disjoint from the chunk's rows
            const uint64_t* mo = &p.moe.logits;
            bool aligned = true;
            for (int i = 0; i < 12; ++i) aligned = aligned && mo[i] % 256 == 0;
            check(aligned && p.moe.logits == 0 && p.moe.w == pp::ScratchAlloc::bytes_of(T * 512, 4), "moe offsets aligned, start at 0");
            check(p.moe.Dm > p.moe.GU && p.moe.sg > p.moe.shared, "moe offsets increasing");
            if (fallback) {
                check(p.moe.Hh != pp::kNone && p.moe.Xs != pp::kNone, "fallback has Xs, Hh");
                if (xs) check(p.moe.Xs == p.moe.Dm + (uint64_t) T * K * N * 2, "Xs in Dm's upper half");
            } else {
                check(p.moe.Xs == pp::kNone && p.moe.Hh == pp::kNone, "int8-only has no Xs / Hh");
            }
            if (any) check(p.moe.Xq != pp::kNone && p.moe.H > p.moe.Xq && p.moe.Hq > p.moe.H, "int8 set Xq < H < Hq");
            else check(p.moe.Xq == pp::kNone, "no int8 set");
            check(p.hc.xn16 == 0 && (in.bf16x2_hc ? p.hc.xn16_lo != pp::kNone : p.hc.xn16_lo == pp::kNone), "hc offsets");
        }

    // the group
    for (int mode = 0; mode < 4; ++mode) {
        pp::GroupIn g;
        g.mmq_fallback = mode & 1; g.mmq_any = mode & 2; g.stream_all_chunk = true;
        g.expert_group = 16; g.gu_max = 1234567; g.d_max = 765432;
        const pp::GroupOffsets o = pp::group_layout(g);
        RefAlloc dq, q8; dq.count_only = q8.count_only = true; bool ok = true;
        if (g.mmq_fallback) { dq.take<uint16_t>((size_t) (16 * (1280ll * 2560)), ok); dq.take<uint16_t>((size_t) (16 * (2560ll * 640)), ok); }
        if (g.mmq_any) { q8.take<uint8_t>(16 * g.gu_max, ok); q8.take<uint8_t>(16 * g.d_max, ok); }
        check(o.bytes == std::max(dq.used, q8.used), "group bytes");
        check((g.mmq_fallback ? o.dq_gu == 0 && o.dq_d == pp::ScratchAlloc::bytes_of((size_t) (16 * 1280ll * 2560), 2) : o.dq_gu == pp::kNone) &&
              (g.mmq_any ? o.grp_gu == 0 && o.grp_d == pp::ScratchAlloc::bytes_of(16 * g.gu_max, 1) : o.grp_gu == pp::kNone),
              "group offsets", mode);
    }
    pp::GroupIn gs; gs.mmq_any = true; gs.mmq_fallback = false; gs.stream_all_chunk = false; gs.gu_max = 100;
    check(pp::expert_group_bytes(gs) == 0, "no group for a small chunk with int8 only");
}

static void test_bytes_needed() {
    // literal copy of the old Prefill::bytes_needed over the same inputs
    for (size_t T : {64ul, 1024ul, 8192ul}) {
        pp::BytesIn b;
        b.carve.T = T; b.carve.n_expert = 512;
        b.carve.qsa.cap = 2048; b.carve.qsa.max_blocks = 4099; b.carve.qsa.sel_batch = 256; b.carve.qsa.attn_batch = 32;
        b.carve.qsa.attn_scratch_floats = 40000;
        b.carve.mmq_any = true; b.carve.mmq_fallback = (T == 1024); b.carve.xs_in_dm = true; b.carve.hc_in_region = (T != 64);
        b.carve.bf16x2_hc = false;
        b.carve.q8_x_bytes = T * 29000; b.carve.q8_h_bytes = T * 8000;
        b.carve.group.gu_max = 2000000; b.carve.group.d_max = 1000000; b.carve.group.stream_all_chunk = T >= 2048;
        b.step_count = 11; b.ng_hc_dim = 4096; b.chunk_below_stream_all = T < 2048; b.mmq_ring_bytes = 32ull * 2796000;
        b.ring_slots = T >= 2048 ? 384 : 8; b.maxblob = 2795520;
        b.emb_reuse_account = false; b.bf16x2 = false;
        b.stage = {{6, 1000ull * 128, 2}, {7, 1000ull * 128, 2}};
        const uint64_t got = pp::bytes_needed_b70(b);

        RefAlloc o; o.count_only = true; bool ok = true;
        o.take<uint16_t>((size_t) (32ll << 20), ok);
        auto f = [&](size_t n) { o.take<float>(n, ok); };
        f(T * N); f(T * D); f(T * HC);
        if (!b.carve.hc_in_region) o.take<uint8_t>((size_t) ref_hc(T, false), ok);
        f(T * HC); f(T * N); o.take<uint16_t>(T * N, ok); o.take<uint16_t>(T * N, ok);
        f(T * N);
        o.take<int32_t>(T * 11, ok);
        const size_t GR = b.carve.gr_rows();
        const uint64_t region = std::max({ref_gdn(T), ref_qsa(T, 2048, 4099, 256, 32, 40000),
                                          ref_moe(T, 512, true, b.carve.mmq_fallback, true, GR, b.carve.q8_x_bytes, b.carve.q8_h_bytes),
                                          b.carve.hc_in_region ? ref_hc(T, false) : (uint64_t) 0});
        o.take<uint8_t>((size_t) region, ok);
        {
            RefAlloc dq, q8; dq.count_only = q8.count_only = true;
            if (b.carve.mmq_fallback) { dq.take<uint16_t>(16 * (1280ll * 2560), ok); dq.take<uint16_t>(16 * (2560ll * 640), ok); }
            if (T >= 2048) { q8.take<uint8_t>(16 * 2000000ull, ok); q8.take<uint8_t>(16 * 1000000ull, ok); }
            if (const uint64_t gb = std::max(dq.used, q8.used)) o.take<uint8_t>((size_t) gb, ok);
        }
        o.take<int32_t>(513, ok);
        o.take<int32_t>(T * K, ok);
        o.take<int32_t>((size_t) (2 * (512 + 512 / 16 + 2)), ok);
        o.take<int32_t>((size_t) (4 * 512), ok);
        if (T < 2048) o.take<uint8_t>(32ull * 2796000, ok);
        for (int i = 0; i < b.ring_slots; ++i) o.take<uint8_t>(2795520, ok);
        f(T * N);
        f(4096);
        o.take<uint16_t>(1000ull * 128, ok); o.take<uint16_t>(1000ull * 128, ok);
        const uint64_t want = o.used + (8u << 20);
        check(got == want, "bytes_needed == the old sequence", (long long) got, (long long) want);
    }
    pp::KvStageIn s;
    s.kv_mode = 0;
    check(pp::kv_stage_takes(s).empty(), "no stage takes outside KV streaming");
    s.kv_mode = 1; s.rows = 100; s.head_dim = 128; s.q4_bytes_per_head = 72;
    auto t = pp::kv_stage_takes(s);
    check(t.size() == 2 && t[0].field == 6 && t[0].n == 12800 && t[0].elem == 2, "fp16 stage");
    s.int8 = true;
    t = pp::kv_stage_takes(s);
    check(t.size() == 4 && t[2].field == 1 && t[2].n == 200 && t[2].elem == 2, "int8 stage (scales hd/64)");
    s.q4 = true;
    t = pp::kv_stage_takes(s);
    check(t.size() == 2 && t[0].field == 3 && t[0].n == 7200, "q4 stage");
    s.hybrid = true;
    t = pp::kv_stage_takes(s);
    check(t.size() == 3 && t[0].field == 0 && t[2].field == 2, "hybrid stage");
}

static void test_mmq_plan() {
    std::vector<pp::MmqLayerIn> ly(6);
    for (int i = 0; i < 6; ++i) ly[(size_t) i] = {i != 2 && i != 5, (size_t) (1000 + i), (size_t) (500 + 10 * i)};
    pp::MmqPlan p = pp::build_mmq_plan(true, 6, ly);
    check(p.any && p.fallback && p.layer[0] == 1 && p.layer[2] == 0 && p.gu_max == 1004 && p.d_max == 540, "mixed plan");
    check(pp::mmq_first_layer(p) == 0, "first mmq layer");
    pp::MmqPlan all = pp::build_mmq_plan(true, 3, std::vector<pp::MmqLayerIn>(3, {true, 10, 20}));
    check(all.any && !all.fallback, "all-mmq plan");
    check(pp::build_mmq_plan(false, 3, {}).fallback && !pp::build_mmq_plan(false, 3, {}).any, "off plan");
    pp::apply_int8_below(all, 362, 3);
    check(all.fallback && all.int8_below == 362 && all.any, "crossover: both kinds");
    pp::MmqPlan z = pp::build_mmq_plan(true, 3, std::vector<pp::MmqLayerIn>(3, {true, 10, 20}));
    pp::apply_int8_below(z, 0, 3);
    check(!z.any && z.fallback && z.layer.size() == 3 && z.layer[0] == 0, "crossover 0: FP16 everywhere");
    pp::MmqPlan m = pp::build_mmq_plan(true, 3, std::vector<pp::MmqLayerIn>(3, {true, 10, 20}));
    pp::apply_int8_below(m, INT64_MAX, 3);
    check(m.any && !m.fallback, "crossover max: int8 everywhere");
}

// ---- the KVA / stream
struct FakeSrc {
    int32_t n_expert = 6;
    std::vector<uint8_t> store = std::vector<uint8_t>(4096);
    bool res(int64_t l, int32_t e) const { return (l + e) % 4 == 0; }
    bool tr(int64_t l, int32_t e) const { return (l * 7 + e) % 5 == 0; }
    bool pin(int64_t l, int32_t e) const { return (l + e) % 3 != 0; }
    bool noblob = false;
};
static bool s_res(void* c, int64_t l, int32_t e) { return static_cast<FakeSrc*>(c)->res(l, e); }
static bool s_tr(void* c, int64_t l, int32_t e) { return static_cast<FakeSrc*>(c)->tr(l, e); }
static bool s_pin(void* c, int64_t l, int32_t e) { return static_cast<FakeSrc*>(c)->pin(l, e); }
static const uint8_t* s_blob(void* c, int64_t l, int32_t e) {
    auto* s = static_cast<FakeSrc*>(c);
    return s->noblob ? nullptr : s->store.data() + (l * 17 + e);
}
static uint64_t s_bytes(void*, int64_t l) { return 1000 + (uint64_t) l; }

static void test_kva_and_stream() {
    pp::KvaPlan k = pp::kva_plan_make(true, 12, 3000, 0, 48, 10000);
    check(k.frontier == 7000 && k.split == 12, "kva frontier / split");
    check(pp::kva_plan_make(true, 0, 10, 0, 48, 5).split == 1 && pp::kva_plan_make(true, 99, 10, 0, 48, 5).split == 48, "kva split clamp");
    check(pp::kva_plan_make(true, 5, 100, 0, 48, 50).frontier == 0, "kva frontier clamps at 0");
    check(k.chunk_approx(0, 7000) && !k.chunk_approx(1, 7000) && !pp::kva_plan_make(false, 12, 3000, 0, 48, 10000).chunk_approx(0, 1),
          "kva chunk_approx on the frontier");
    // `only` filter: the engine's (only == Gdn) == !is_qsa
    bool skip_ok = true;
    for (int only = 0; only < 3; ++only) {
        pp::KvaPlan q = pp::kva_plan_make(true, 12, 3000, only, 48, 10000);
        for (int64_t l = 0; l < 48; ++l)
            for (int qsa = 0; qsa < 2; ++qsa) {
                const bool ref = l >= 12 && (only == 0 || (only == 1) == !qsa);
                skip_ok = skip_ok && q.skips_layer(true, l, qsa) == ref && !q.skips_layer(false, l, qsa);
            }
    }
    check(skip_ok, "kva skips_layer == the engine's predicate");
    k.note_chunk(true, 4096); k.note_chunk(false, 4096); k.note_chunk(true, 100);
    check(k.positions == 4196 && k.chunks == 2, "kva counters");

    // cross-chunk qualification
    check(pp::cross_chunk_qualifies(3 * 4096, 4096, 2048), "3 full chunks qualify");
    check(!pp::cross_chunk_qualifies(4096, 4096, 2048), "one chunk does not");
    check(pp::cross_chunk_qualifies(2 * 4096 + 100, 4096, 2048), "short tail after two: prefix");
    check(pp::cross_chunk_qualifies(4096 + 100, 4096, 100) && !pp::cross_chunk_qualifies(4096 + 100, 4096, 4096), "one stream_all chunk is not enough");
    check(!pp::cross_chunk_qualifies(100 + 4096, 100, 2048) , "all short: no");
    check(!pp::cross_chunk_qualifies(0, 4096, 2048), "empty prompt");

    FakeSrc src;
    pp::SeqOps ops;
    ops.ctx = &src; ops.resident = s_res; ops.transient = s_tr; ops.blob = s_blob; ops.pinned = s_pin; ops.blob_bytes = s_bytes;
    ops.source = &src;
    // one layer: literal old loop as the oracle
    std::vector<pp::StreamEntry> seq;
    std::vector<pp::StreamJob> jobs;
    check(pp::append_layer_stream(ops, 3, src.n_expert, seq, jobs), "append layer");
    {
        std::vector<pp::StreamEntry> rs;
        std::vector<pp::StreamJob> rj;
        for (int32_t e = 0; e < src.n_expert; ++e) {
            if (src.res(3, e)) continue;
            const bool tr = src.tr(3, e);
            const uint8_t* b = tr ? nullptr : src.store.data() + (3 * 17 + e);
            int job = -1;
            if (tr || !src.pin(3, e)) { job = (int) rj.size(); rj.push_back({b, (size_t) s_bytes(nullptr, 3), tr ? &src : nullptr, 3, e}); }
            rs.push_back({3, e, b, job});
        }
        bool same = rs.size() == seq.size() && rj.size() == jobs.size();
        for (size_t i = 0; same && i < rs.size(); ++i)
            same = rs[i].l == seq[i].l && rs[i].e == seq[i].e && rs[i].blob == seq[i].blob && rs[i].job == seq[i].job;
        for (size_t i = 0; same && i < rj.size(); ++i)
            same = rj[i].src == jobs[i].src && rj[i].bytes == jobs[i].bytes && rj[i].from == jobs[i].from && rj[i].e == jobs[i].e;
        check(same && !seq.empty(), "layer stream == the old loop (entries, jobs, order)");
    }
    src.noblob = true;
    std::vector<pp::StreamEntry> s2; std::vector<pp::StreamJob> j2;
    bool failed = false;
    for (int64_t l = 0; l < 6 && !failed; ++l) failed = !pp::append_layer_stream(ops, l, src.n_expert, s2, j2);
    check(failed, "an expert without a blob fails");
    src.noblob = false;

    // one chunk with a skipped layer: starts[] / empty range
    pp::ChunkStream cs;
    std::vector<pp::StreamJob> cj;
    check(pp::build_chunk_stream(ops, 1, 5, 8, src.n_expert, [](int64_t l) { return l == 2; }, cs, cj), "chunk stream");
    check(cs.start.size() == 9 && cs.start[1] == 0 && cs.start[3] > cs.start[2] - 1, "chunk stream starts vector");
    check(cs.start[2] == cs.start[3] && cs.start[8] == cs.seq.size() && cs.start[5] == cs.seq.size(), "skipped layer: empty range; tail = end");

    // the cross-chunk stream: two stream_all chunks and a short tail; chunk 0 approximated
    pp::CrossStream xs;
    check(pp::build_cross_stream(ops, 2 * 4096 + 100, 4096, 2048, 0, 8, 8, src.n_expert,
                                 [](int64_t c0, int64_t) { return c0 == 0; },
                                 [](bool approx, int64_t l) { return approx && l >= 4; }, xs), "cross stream");
    check(xs.enabled && xs.start.size() == 3 && xs.start[2].empty() && !xs.start[0].empty(), "tail chunk has no stream");
    check(xs.base[0] == 0 && xs.base[1] == xs.start[0][8], "chunk 1 starts where chunk 0 ends");
    check(xs.start[0][4] == xs.start[0][8], "approximated layers 4..7 of chunk 0 empty");
    check(xs.start[1][8] - xs.start[1][0] > xs.start[0][8], "chunk 1 (not approximated) is the longer stream");
    // job indices are global and in order
    int last = -1; bool mono = true;
    for (const auto& en : xs.seq) if (en.job >= 0) { mono = mono && en.job == last + 1; last = en.job; }
    check(mono && (size_t) (last + 1) == xs.jobs.size(), "job indices dense and in stream order");
}

// ---- the issuer
struct IssueCtx { std::vector<size_t> order; std::vector<uint32_t> slots; std::atomic<int> scoped{0}; };
static void issue_fn(void* c, size_t idx, uint32_t slot, const pp::StreamEntry&) {
    auto* x = static_cast<IssueCtx*>(c);
    x->order.push_back(idx);
    x->slots.push_back(slot);
}
static void run_scoped_fn(void* c, void (*body)(void*), void* arg) { static_cast<IssueCtx*>(c)->scoped++; body(arg); }

static void test_issuer() {
    std::vector<pp::StreamEntry> seq(100, pp::StreamEntry{0, 0, nullptr, -1});
    IssueCtx ctx;
    pp::StreamIssuer is;
    pp::StreamIssuer::Ops ops;
    ops.ctx = &ctx; ops.issue = issue_fn; ops.run_scoped = run_scoped_fn;
    is.start(&seq, 8, ops);
    // the ring: at most 8 ahead of the consumer
    for (int i = 0; i < 2000 && is.issued.load() < 8; ++i) std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    check(is.issued.load() == 8, "issuer stops `ring` ahead", (long long) is.issued.load(), 8);
    is.consumed.store(50);
    for (int i = 0; i < 100000 && is.issued.load() < 58; ++i) std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    check(is.issued.load() == 58, "issuer follows the consumer", (long long) is.issued.load(), 58);
    is.consumed.store(100);
    is.join();
    check(is.issued.load() == 100 && ctx.order.size() == 100 && ctx.scoped == 1, "all issued, in order, in the scope");
    bool ord = true;
    for (size_t i = 0; i < ctx.order.size(); ++i) ord = ord && ctx.order[i] == i && ctx.slots[i] == i % 8;
    check(ord, "global index order, ring slot = index % ring");
    // an early exit: stop_and_join frees a blocked issuer; the destructor does the same
    IssueCtx c2;
    ops.ctx = &c2;
    {
        pp::StreamIssuer s2;
        s2.start(&seq, 4, ops);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        s2.stop_and_join();
        check(!s2.running() && s2.issued.load() == 4, "stop_and_join on a blocked issuer");
        s2.stop_and_join();   // idempotent
    }
    IssueCtx c3;
    ops.ctx = &c3;
    {
        pp::StreamIssuer s3;
        s3.start(&seq, 4, ops);
    }   // ~StreamIssuer must not hang or terminate
    check(true, "destructor joins a blocked issuer");
}

// ---- the share controller: the old inline code is the oracle
struct OldShare {
    double cpu_c_ms = 0, cpu_g_ms = 0, cpu_share_now = 0.5;
    static constexpr int CPU_RATIOS = 5;
    int64_t cpu_layers = 0, cpu_first_l = -1;
    int pend_wall = 0, pend_set = 0, pend_l = 0;
    int64_t pend_wall_n = 0;
    int last_arm = 0, last_l = 0;
    double last_w = 0;
    double cpu_ratio[CPU_RATIOS] = {};
    int cpu_nratio = 0;
    bool cpu_gate = false;
    bool cpu_pend = false;
    double pend_cpu_ms = 0;
    int64_t pend_n_cpu = 0, pend_n_gpu = 0;
    void gpu(float g_ms) {
        cpu_pend = false;
        constexpr double a = 0.25;
        const double c = pend_cpu_ms / (double) pend_n_cpu, gm = g_ms / (double) pend_n_gpu;
        cpu_c_ms = cpu_c_ms > 0 ? cpu_c_ms + a * (c - cpu_c_ms) : c;
        cpu_g_ms = cpu_g_ms > 0 ? cpu_g_ms + a * (gm - cpu_g_ms) : gm;
        cpu_share_now = std::clamp(cpu_g_ms / (cpu_c_ms + cpu_g_ms), 0.05, 0.9);
    }
    void wall(float w_ms) {
        const double w = w_ms / (double) pend_wall_n;
        if (last_arm != 0 && last_arm != pend_wall && pend_l > last_l) {
            std::rotate(cpu_ratio, cpu_ratio + 1, cpu_ratio + CPU_RATIOS);
            cpu_ratio[CPU_RATIOS - 1] = pend_wall == 2 ? w / last_w : last_w / w;
            cpu_nratio = std::min(cpu_nratio + 1, CPU_RATIOS);
            double v[CPU_RATIOS];
            std::copy(cpu_ratio + CPU_RATIOS - cpu_nratio, cpu_ratio + CPU_RATIOS, v);
            std::nth_element(v, v + cpu_nratio / 2, v + cpu_nratio);
            cpu_gate = v[cpu_nratio / 2] < 1.0;
        }
        last_arm = pend_wall; last_l = pend_l; last_w = w;
    }
    bool arm(int64_t l, bool& cold, int& set) {
        constexpr int64_t CPU_PROBE = 29;
        constexpr int CPU_MIN_RATIOS = 3;
        const int64_t i = cpu_layers++;
        const bool a = cpu_nratio < CPU_MIN_RATIOS ? (i & 1) != 0 : (i % CPU_PROBE == 0) != cpu_gate;
        if (cpu_first_l < 0) cpu_first_l = l;
        cold = l == cpu_first_l;
        set = (int) (i & 1);
        return a;
    }
};

static void test_share() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> ud(0.05, 4.0);
    OldShare o;
    pp::CpuShareController c;
    bool same = true;
    int64_t layer = 0;
    for (int step = 0; step < 4000; ++step) {
        layer = (layer + 1) % 48;
        // the CPU-sharing side
        bool cold; int set;
        const bool oa = o.arm(layer, cold, set);
        const pp::CpuShareController::Arm ca = c.pick_arm(layer);
        same = same && oa == ca.share && cold == ca.cold && set == ca.set;
        const int64_t n_stream = 20 + (step % 37), n_cpu = (step % 3 == 0) ? 0 : 1 + step % 9;
        const float wall = (float) ud(rng) * (float) n_stream;
        if (oa && n_cpu > 0 && n_stream > n_cpu) {
            const double cpu_ms = ud(rng);
            o.cpu_pend = true; o.pend_cpu_ms = cpu_ms; o.pend_n_cpu = n_cpu; o.pend_n_gpu = n_stream - n_cpu;
            c.note_pending(cpu_ms, n_cpu, n_stream);
            const float g = (float) ud(rng) * (float) (n_stream - n_cpu);
            o.gpu(g);
            c.cpu_pend = false; c.on_gpu_time(g);
        }
        o.pend_wall = oa ? 2 : 1; o.pend_set = set; o.pend_l = (int) layer; o.pend_wall_n = n_stream;
        c.note_wall(set, oa, layer, n_stream);
        o.wall(wall);
        const double w = c.on_wall(wall);
        c.clear_wall();
        same = same && w == wall / (double) n_stream;
        same = same && o.cpu_c_ms == c.cpu_c_ms && o.cpu_g_ms == c.cpu_g_ms && o.cpu_share_now == c.cpu_share_now &&
               o.cpu_gate == c.cpu_gate && o.cpu_nratio == c.cpu_nratio;
        if (!same) { std::fprintf(stderr, "share diverged at step %d\n", step); break; }
    }
    check(same, "CpuShareController bit-identical to the old inline math over 4000 steps");
    check(c.share_for(0.3, false) == 0.3 && c.share_for(-1, true) == c.cpu_share_now && c.share_for(-1, false) == 0.0, "share_for");
}

// ---- the MoE grouping: the old inline code is the oracle (written out per step)
struct VecI { std::vector<int32_t> v; void resize(size_t n) { v.resize(n); } int32_t& operator[](size_t i) { return v[i]; } size_t size() const { return v.size(); } };

static void test_grouping() {
    std::mt19937 rng(11);
    const int32_t NE = 512;
    int checked = 0;
    for (int trial = 0; trial < 60; ++trial) {
        const int64_t T = trial % 5 == 0 ? 3000 : 1 + (int) (rng() % 1500), KK = 10;
        std::vector<int32_t> ids((size_t) (T * KK));
        // skewed routing: ties abound, so the tie-breakers matter
        for (auto& e : ids) e = (int32_t) ((rng() % 4 == 0) ? rng() % 16 : rng() % NE);
        std::vector<int32_t> cnt(NE, 0);
        for (int32_t e : ids) ++cnt[(size_t) e];
        std::vector<char> res_m(NE, 0);
        const bool have_res = trial % 3 != 0;
        for (int e = 0; e < NE; ++e) res_m[(size_t) e] = have_res && (rng() % 3 == 0);
        const char* resident = have_res ? res_m.data() : nullptr;
        const bool use_mmq = trial % 2 == 0, fuse_res = trial % 4 == 1;
        const int32_t tile_rows = 16, MAXT = 8;
        const size_t MMQ_GROUP = 16;
        const int64_t max_rows = 6, hcap = 40;

        // --- helper
        auto holds = [&](int32_t e) { return e % 7 != 3; };
        const pp::PrefillMoeGroupPlanner::Helper h = pp::PrefillMoeGroupPlanner::select_helper(cnt.data(), resident, NE, max_rows, hcap, holds);
        std::vector<char> o_help; int64_t o_rows_help = 0, o_n_help = 0;
        for (int32_t e = 0; e < NE; ++e) {   // old
            const int32_t c = cnt[(size_t) e];
            if (c == 0 || c > max_rows || o_rows_help + c > hcap || (resident && resident[e]) || !holds(e)) continue;
            if (o_help.empty()) o_help.assign((size_t) NE, 0);
            o_help[(size_t) e] = 1; o_rows_help += c; ++o_n_help;
        }
        check(h.on == o_help && h.rows == o_rows_help && h.n == o_n_help, "helper selection");
        auto helped = [&](int32_t e) { return !o_help.empty() && o_help[(size_t) e]; };

        // --- cpu
        auto readable = [&](int32_t e) { return e % 5 != 0; };
        const auto cc = pp::PrefillMoeGroupPlanner::cpu_candidates(cnt.data(), resident, h.on, NE, MAXT, readable);
        std::vector<std::pair<int32_t, int32_t>> o_cand; int64_t o_n_stream = 0;
        for (int32_t e = 0; e < NE; ++e) {
            const int32_t c = cnt[(size_t) e];
            if (c == 0 || (resident && resident[e]) || helped(e)) continue;
            ++o_n_stream;
            if (c <= MAXT && readable(e)) o_cand.emplace_back(c, e);
        }
        std::sort(o_cand.begin(), o_cand.end());
        check(cc.cand == o_cand && cc.n_stream == o_n_stream, "cpu candidates sorted (tokens, expert)");
        const double share = 0.05 + 0.85 * (trial % 10) / 9.0;
        const size_t o_take = std::min(o_cand.size(), (size_t) std::llround(share * (double) o_n_stream));
        check(pp::PrefillMoeGroupPlanner::cpu_take(cc, share) == o_take, "cpu take");
        static uint8_t blobs[NE];
        auto blob_of = [&](int32_t e) -> const uint8_t* { return e % 11 == 4 ? nullptr : &blobs[e]; };
        const pp::PrefillMoeGroupPlanner::Cpu cp = pp::PrefillMoeGroupPlanner::cpu_pick(cc, o_take, NE, blob_of);
        std::vector<char> o_cpu; std::vector<const uint8_t*> o_blob; int64_t o_rows_cpu = 0, o_n_cpu = 0;
        for (size_t i = 0; i < o_cand.size() && o_n_cpu < (int64_t) o_take; ++i) {
            const int32_t e = o_cand[i].second;
            const uint8_t* b = blob_of(e);
            if (b == nullptr) continue;
            if (o_cpu.empty()) { o_cpu.assign((size_t) NE, 0); o_blob.assign((size_t) NE, nullptr); }
            o_cpu[(size_t) e] = 1; o_blob[(size_t) e] = b; o_rows_cpu += o_cand[i].first; ++o_n_cpu;
        }
        check(cp.on == o_cpu && cp.blob == o_blob && cp.rows == o_rows_cpu && cp.n == o_n_cpu, "cpu pick (skips a blobless expert)");

        // --- order
        auto fusable = [&](int32_t e) { return fuse_res && cnt[(size_t) e] <= tile_rows && resident && resident[e]; };
        const bool gs_ok = use_mmq;   // group_sort env on
        const auto ord = pp::PrefillMoeGroupPlanner::gpu_order(cnt.data(), cp.on, h.on, NE, fusable, gs_ok, MMQ_GROUP, resident);
        std::vector<int32_t> o_order;
        auto gpu_side = [&](int32_t e) { return (o_cpu.empty() || !o_cpu[(size_t) e]) && !helped(e); };
        for (int32_t e = 0; e < NE; ++e) if (cnt[(size_t) e] > 0 && gpu_side(e) && fusable(e)) o_order.push_back(e);
        const size_t o_nf = o_order.size();
        for (int32_t e = 0; e < NE; ++e) if (cnt[(size_t) e] > 0 && gpu_side(e) && !fusable(e)) o_order.push_back(e);
        if (gs_ok && o_nf == 0 && resident && o_order.size() > MMQ_GROUP &&
            std::all_of(o_order.begin(), o_order.end(), [&](int32_t e) { return resident[e] != 0; }))
            std::stable_sort(o_order.begin(), o_order.end(), [&](int32_t a, int32_t b) { return cnt[(size_t) a] > cnt[(size_t) b]; });
        check(ord.order == o_order && ord.nf == o_nf, "gpu order (fusable first, stable group sort)");

        // --- offsets
        std::vector<int32_t> off((size_t) NE + 1), o_off((size_t) NE + 1);
        pp::PrefillMoeGroupPlanner::row_offsets(cnt.data(), ord.order, cp.on, h.on, NE, off);
        {
            int32_t at = 0;
            for (const int32_t e : o_order) { o_off[(size_t) e] = at; at += cnt[(size_t) e]; }
            for (int32_t e = 0; e < NE && !o_cpu.empty(); ++e) if (o_cpu[(size_t) e]) { o_off[(size_t) e] = at; at += cnt[(size_t) e]; }
            for (int32_t e = 0; e < NE && !o_help.empty(); ++e) if (o_help[(size_t) e]) { o_off[(size_t) e] = at; at += cnt[(size_t) e]; }
            o_off[(size_t) NE] = at;
        }
        // (entries of experts nobody computes are unwritten in both: compare the written ones + the total)
        bool off_same = off[(size_t) NE] == o_off[(size_t) NE] && off[(size_t) NE] == (int32_t) (T * KK);
        for (int32_t e = 0; e < NE; ++e) if (cnt[(size_t) e] > 0) off_same = off_same && off[(size_t) e] == o_off[(size_t) e];
        check(off_same, "row offsets and total");
        const int64_t rows_gpu = T * KK - o_rows_cpu - o_rows_help;

        // --- slots / sources
        VecI ids_v; ids_v.v = ids;
        VecI slot_h, src_h; slot_h.resize((size_t) (T * KK)); src_h.resize((size_t) (T * KK));
        pp::PrefillMoeGroupPlanner::slots_and_sources(ids_v, T, KK, off, NE, slot_h, src_h);
        {
            std::vector<int32_t> fill(o_off.begin(), o_off.end() - 1), o_slot((size_t) (T * KK)), o_src((size_t) (T * KK));
            for (int64_t i = 0; i < T * KK; ++i) {
                const int32_t e = ids[(size_t) i];
                const int32_t p = fill[(size_t) e]++;
                o_slot[(size_t) i] = p;
                o_src[(size_t) p] = (int32_t) (i / KK);
            }
            check(slot_h.v == o_slot && src_h.v == o_src, "slot / src tables");
        }

        // --- fp16 bounds
        VecI xb; pp::PrefillMoeGroupPlanner::fp16_bounds(ord.order, off, rows_gpu, xb);
        bool xb_same = xb.size() == o_order.size() + 1 && xb[o_order.size()] == (int32_t) rows_gpu;
        for (size_t j = 0; j < o_order.size(); ++j) xb_same = xb_same && xb[j] == o_off[(size_t) o_order[j]];
        check(xb_same, "fp16 group bounds");

        // --- MMQ groups, with and without the rows cap
        for (int64_t cap : {(int64_t) T * KK, std::max<int64_t>(T, (T * KK + 7) / 8)}) {
            VecI bounds, ids_rel;
            const auto g = pp::PrefillMoeGroupPlanner::mmq_groups(cnt.data(), ord.order, off, rows_gpu, cap, MMQ_GROUP, T, KK, bounds, ids_rel);
            // old inline code
            std::vector<int32_t> grp_start, grp_of, grp_pos;
            const size_t n = o_order.size();
            grp_of.assign(n, 0); grp_pos.assign(n, 0);
            for (size_t j = 0, rows = 0; j < n; ++j) {
                const int64_t c = cnt[(size_t) o_order[j]];
                if (grp_start.empty() || j - (size_t) grp_start.back() >= MMQ_GROUP || (int64_t) rows + c > cap) { grp_start.push_back((int32_t) j); rows = 0; }
                grp_of[j] = (int32_t) (grp_start.size() - 1);
                grp_pos[j] = (int32_t) (j - (size_t) grp_start.back());
                rows += (size_t) c;
            }
            grp_start.push_back((int32_t) n);
            const size_t ng = grp_start.size() - 1;
            std::vector<int32_t> bh(n + 1 + ng * (MMQ_GROUP + 1)), ir((size_t) (T * KK), -7);
            for (size_t j = 0; j < n; ++j) bh[j] = o_off[(size_t) o_order[j]];
            bh[n] = (int32_t) rows_gpu;
            for (size_t gi = 0; gi < ng; ++gi) {
                const size_t j0 = (size_t) grp_start[gi], j1 = (size_t) grp_start[gi + 1];
                for (size_t i = 0; i <= MMQ_GROUP; ++i) bh[n + 1 + gi * (MMQ_GROUP + 1) + i] = bh[std::min(j1, j0 + i)] - bh[j0];
                for (int32_t r = bh[j0]; r < bh[j1]; ++r) ir[(size_t) r] = r - bh[j0];
            }
            VecI ir_new = ids_rel;
            bool irs = ir_new.v.size() == ir.size();
            // ids_rel is only written for the GPU's rows [0, rows_gpu): compare there
            for (int64_t r = 0; irs && r < rows_gpu; ++r) irs = ids_rel.v[(size_t) r] == ir[(size_t) r];
            check(g.start == grp_start && g.of == grp_of && g.pos == grp_pos && bounds.v == bh && irs, "mmq groups / bounds / ids_rel");
            ++checked;
        }
    }
    check(checked == 120, "all trials ran", checked);
}

// ---- the hand-off worker
static std::atomic<int> g_started{0};
static void on_start() { ++g_started; }

static void test_worker() {
    {
        pp::PrefillWorkerQueue q(on_start);
        std::vector<std::future<bool>> fs;
        std::vector<int> order;
        for (int i = 0; i < 20; ++i) fs.push_back(q.submit(std::packaged_task<bool()>([&order, i] { order.push_back(i); return i != 13; })));
        bool ok = true;
        for (int i = 0; i < 20; ++i) ok = ok && (fs[(size_t) i].get() == (i != 13));
        check(ok && order.size() == 20, "worker runs jobs and returns results");
        bool in_order = true;
        for (int i = 0; i < 20; ++i) in_order = in_order && order[(size_t) i] == i;
        check(in_order && g_started == 1, "in submission order, on one thread started once");
        // a job submitted right before destruction still runs (no broken promise)
    }
    std::future<bool> last;
    int ran = 0;
    {
        pp::PrefillWorkerQueue q;
        last = q.submit(std::packaged_task<bool()>([&ran] { std::this_thread::sleep_for(std::chrono::milliseconds(30)); ++ran; return true; }));
    }
    check(last.get() && ran == 1, "a queued job survives the queue's destruction");

    int a = 0;
    pp::PrefillLinkCore lc;
    check(lc.wait(), "wait with nothing started");
    lc.dispatch([&a] { ++a; return true; }, true, on_start);
    check(lc.wait() && a == 1 && g_started == 2, "dispatch on the worker");
    lc.dispatch([&a] { ++a; return false; }, true);
    check(!lc.wait() && a == 2, "dispatch reports a failure");
    lc.dispatch([&a] { ++a; return true; }, false);
    check(lc.wait() && a == 3, "dispatch on a thread of its own");
    lc.dispatch([&a] { std::this_thread::sleep_for(std::chrono::milliseconds(30)); ++a; return true; }, true);
}   // ~PrefillLinkCore waits for the last chunk, then the worker goes

int main() {
    test_carve();
    test_bytes_needed();
    test_mmq_plan();
    test_kva_and_stream();
    test_issuer();
    test_share();
    test_grouping();
    test_worker();
    std::printf("prefill_planner test: %d cases, %d failures\n", g_cases, g_fail);
    return g_fail == 0 ? 0 : 1;
}
