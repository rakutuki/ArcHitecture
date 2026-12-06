// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// tests/m13_host_runtime_test.cpp - Phase 13 host unit tests for verify_lifecycle_b70.hpp and hcw_driver_b70.hpp.

#include "runtime/verify_lifecycle_b70.hpp"
#include "runtime/hcw_driver_b70.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace vl = archi_own::verify_lifecycle_b70;
namespace hd = archi_own::hcw_driver_b70;

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));   \
            ++g_fail;                                                                 \
        } else {                                                                      \
            ++g_pass;                                                                 \
        }                                                                             \
    } while (0)

void test_phase14_hooks() {
    vl::Phase14DecodeHooks h;
    CHECK(h.enable_graph_batch_cache, "default graph batch cache enabled");
    CHECK(!vl::resolve_commit_async(h, false), "default async commit disabled");
    h.enable_async_commit = true;
    CHECK(vl::resolve_commit_async(h, false), "async commit enabled when no override");
    CHECK(!vl::resolve_commit_async(h, true), "sync override forces sync commit");
    CHECK(vl::window_within_phase14_cap(h, 8), "uncapped window accepts 8");
    CHECK(!vl::window_within_phase14_cap(h, 0), "window t=0 rejected");
    h.max_window_t = 6;
    CHECK(vl::window_within_phase14_cap(h, 6), "capped window accepts 6");
    CHECK(!vl::window_within_phase14_cap(h, 7), "capped window rejects 7");
}

void test_route_resident_stats() {
    vl::RouteResidentState st;
    st.margin = 0.0f;
    struct MockOps {
        bool fail_alloc = false;
        bool fail_memset = false;
        int allocs = 0;
        int frees = 0;
        int atexits = 0;
        std::string last_log;
        std::vector<unsigned long long*> owned;
        bool alloc_device(unsigned long long** ptr, std::size_t bytes) const {
            auto* self = const_cast<MockOps*>(this);
            if (fail_alloc) return false;
            auto* p = new unsigned long long[bytes / sizeof(unsigned long long)]();
            self->owned.push_back(p);
            ++self->allocs;
            *ptr = p;
            return true;
        }
        bool memset_zero(unsigned long long* ptr, std::size_t bytes) const {
            if (fail_memset) return false;
            std::memset(ptr, 0, bytes);
            return true;
        }
        void free_device(unsigned long long* ptr) const {
            auto* self = const_cast<MockOps*>(this);
            ++self->frees;
            delete[] ptr;
        }
        const char* last_error() const { return "mock_err"; }
        void log_error(const std::string& msg) const { const_cast<MockOps*>(this)->last_log = msg; }
        void register_atexit() const { ++const_cast<MockOps*>(this)->atexits; }
        bool copy_d2h(void* dst, const void* src, std::size_t bytes) const {
            std::memcpy(dst, src, bytes);
            return true;
        }
        void log_stats(const std::string& line) const { const_cast<MockOps*>(this)->last_log = line; }
    } ops;

    // margin <= 0 -> nullptr
    CHECK(vl::route_resident_stats_on(st, 0, ops) == nullptr, "margin=0 returns nullptr");
    st.margin = 0.25f;
    CHECK(vl::route_resident_stats_on(st, -1, ops) == nullptr, "dev<0 returns nullptr");

    // Alloc success + idempotent cache hit
    auto* p0 = vl::route_resident_stats_on(st, 0, ops);
    CHECK(p0 != nullptr, "dev0 alloc succeeds");
    CHECK(vl::route_resident_stats_on(st, 0, ops) == p0, "dev0 cached");
    CHECK(ops.allocs == 1 && ops.atexits == 1, "one alloc and one atexit");

    // Alloc failure on dev1 logs error and caches nullptr
    ops.fail_alloc = true;
    CHECK(vl::route_resident_stats_on(st, 1, ops) == nullptr, "dev1 alloc failure returns nullptr");
    CHECK(ops.last_log.find("mock_err") != std::string::npos, "error logged with mock_err");
    ops.fail_alloc = false;

    // Flush when all zero -> returns false
    unsigned long long totals[vl::kRouteResidentStatCounters] = {};
    CHECK(!vl::flush_route_resident_stats(st, ops, nullptr, false, totals), "all-zero flush returns false");

    // Populate counters and flush with free_blocks=true
    p0[0] = 100;
    p0[1] = 25;
    p0[2] = 7;
    CHECK(vl::flush_route_resident_stats(st, ops, nullptr, true, totals), "nonzero flush returns true");
    CHECK(totals[0] == 100 && totals[1] == 25 && totals[2] == 7, "totals aggregated");
    CHECK(ops.last_log.find("25.00%") != std::string::npos, "formatted percentage");
    CHECK(ops.frees == 1 && st.blocks.empty(), "freed and cleared");
}

void test_commit_and_slot_commit() {
    vl::CommitCtx ctx;
    ctx.device = 0;
    ctx.last_t = 4;
    ctx.max_t = 8;
    ctx.ple_stage = true;
    ctx.has_next = true;
    int32_t ple_prev[2] = {10, 20};
    int32_t last_tok[4] = {100, 101, 102, 103};
    ctx.ple_prev = ple_prev;
    ctx.last_tokens = last_tok;

    struct MockCommitOps {
        bool self_commit = false;
        bool fail_launch = false;
        bool fail_sync = false;
        int launches = 0;
        int syncs = 0;
        int ev_records = 0;
        int ple_advances = 0;
        int next_calls = 0;
        bool build_commit_entries(int, int, int64_t, int, bool, bool, bool, void*, bool& sc, std::string&) const {
            sc = self_commit;
            return true;
        }
        bool graph_launch(void*, void*) const {
            ++const_cast<MockCommitOps*>(this)->launches;
            return !fail_launch;
        }
        bool stream_sync(void*) const {
            ++const_cast<MockCommitOps*>(this)->syncs;
            return !fail_sync;
        }
        bool event_record(void*, void*) const {
            ++const_cast<MockCommitOps*>(this)->ev_records;
            return true;
        }
        const char* last_error() const { return "gpu_err"; }
        void advance_ple_prev(int32_t* pp, const int32_t* lt, int nk) const {
            ++const_cast<MockCommitOps*>(this)->ple_advances;
            if (nk >= 1) pp[0] = lt[nk - 1];
        }
        bool next_commit(int, std::string&) const {
            ++const_cast<MockCommitOps*>(this)->next_calls;
            return true;
        }
    } ops;

    std::string err;
    // Self-commit fast path
    ops.self_commit = true;
    CHECK(vl::commit_window(ctx, 1, false, err, ops), "self_committed succeeds");
    CHECK(ops.launches == 0 && ops.ple_advances == 1 && ops.next_calls == 1, "self_committed skips launch");

    // Sync path
    ops.self_commit = false;
    CHECK(vl::commit_window(ctx, 2, false, err, ops), "sync commit succeeds");
    CHECK(ops.launches == 1 && ops.syncs == 1 && !ctx.commit_pending, "sync path waited");

    // Async path
    CHECK(vl::commit_window(ctx, 3, true, err, ops), "async commit succeeds");
    CHECK(ops.launches == 2 && ops.ev_records == 1 && ctx.commit_pending, "async path recorded event");

    // Launch failure
    ops.fail_launch = true;
    CHECK(!vl::commit_window(ctx, 2, false, err, ops), "launch failure returns false");
    CHECK(err.find("gpu_err") != std::string::npos, "error carries gpu_err");

    // Slot commit prefixes
    vl::SlotCommitCtx sctx;
    sctx.last_t = 2;
    sctx.max_t = 4;
    sctx.ple_stage = true;
    sctx.has_next = true;
    int rows[2] = {0, 1};
    int64_t pos_b[2] = {10, 20};
    int keep[2] = {1, 1};
    sctx.last_rows = rows;
    sctx.last_pos_b = pos_b;
    sctx.last_tokens = last_tok;
    struct MockSlotOps {
        int launches = 0, syncs = 0, ple = 0, nexts = 0;
        bool build_slot_commit_entries(const int*, const int*, const int64_t*, int, int, bool, void*, std::string&) const { return true; }
        void* lookup_commit_graph(const int*, int, int) const { return reinterpret_cast<void*>(0x1); }
        bool graph_launch(void*, void*) const { ++const_cast<MockSlotOps*>(this)->launches; return true; }
        bool stream_sync(void*) const { ++const_cast<MockSlotOps*>(this)->syncs; return true; }
        const char* last_error() const { return "slot_err"; }
        void advance_slot_ple_prev(const int*, int, const int*, const int32_t*) const { ++const_cast<MockSlotOps*>(this)->ple; }
        bool next_commit_slot_prefixes(const int*, std::string&) const { ++const_cast<MockSlotOps*>(this)->nexts; return true; }
    } sops;
    CHECK(vl::commit_slot_prefixes_run(sctx, keep, err, sops), "slot commit succeeds");
    CHECK(sops.launches == 1 && sops.syncs == 1 && sops.ple == 1 && sops.nexts == 1, "slot commit called all hooks");
}

void test_sample_bias_logprobs_copy() {
    // sample_rows_run
    int rows[3] = {0, 1, 2};
    int64_t pos_b[3] = {10, 20, 30};
    float logits[3 * 4] = {};
    int32_t m_out[3] = {-1, -1, -1};
    struct SampleOps {
        int sampled = 0;
        int syncs = 0;
        bool slot_is_stochastic(int slot) const { return slot != 1; }
        void sample_row(int slot, float*, int, uint64_t counter, int32_t* out_tok, void*) const {
            ++const_cast<SampleOps*>(this)->sampled;
            *out_tok = static_cast<int32_t>(counter + slot);
        }
        bool stream_sync(void*) const { ++const_cast<SampleOps*>(this)->syncs; return true; }
    } sops;
    std::string err;
    CHECK(vl::sample_rows_run(3, 4, rows, pos_b, logits, m_out, nullptr, err, sops), "sample_rows_run succeeds");
    CHECK(sops.sampled == 2 && sops.syncs == 1 && m_out[0] == 10 && m_out[1] == -1 && m_out[2] == 32, "stochastic slots sampled");

    // set_logit_bias_run
    struct BiasOps {
        std::vector<float> host;
        const float* active = nullptr;
        int uploads = 0;
        float dev_buf[4] = {};
        bool alloc_device(float** ptr, std::size_t) const {
            *ptr = const_cast<float*>(dev_buf);
            return true;
        }
        bool copy_h2d(float* dst, const float* src, std::size_t bytes) const {
            ++const_cast<BiasOps*>(this)->uploads;
            std::memcpy(dst, src, bytes);
            return true;
        }
        std::vector<float>& host_bias() const { return const_cast<BiasOps*>(this)->host; }
        void set_sampling_bias(const float* p) const { const_cast<BiasOps*>(this)->active = p; }
    } bops;
    float* d_bias = nullptr;
    std::vector<float> bad_bias = {1.0f, 2.0f};
    CHECK(!vl::set_logit_bias_run(bad_bias, 4, false, d_bias, err, bops), "size mismatch rejected");
    std::vector<float> good_bias = {0.1f, 0.2f, 0.3f, 0.4f};
    CHECK(vl::set_logit_bias_run(good_bias, 4, false, d_bias, err, bops), "first bias upload succeeds");
    CHECK(bops.uploads == 1 && bops.active == d_bias, "uploaded once and activated");
    CHECK(vl::set_logit_bias_run(good_bias, 4, false, d_bias, err, bops), "identical bias skips upload");
    CHECK(bops.uploads == 1, "upload count unchanged");
    std::vector<float> empty_bias;
    CHECK(vl::set_logit_bias_run(empty_bias, 4, false, d_bias, err, bops), "empty bias disables");
    CHECK(bops.active == nullptr, "sampling bias cleared");

    // copy_logits_run & window_logprobs_run
    float src_logits[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    float dst_row[4] = {};
    struct CopyOps {
        bool copy_d2h(float* dst, const float* src, std::size_t bytes) const {
            std::memcpy(dst, src, bytes);
            return true;
        }
        bool compute_window_logprobs(const float* l, int64_t nv, const int32_t*, int T, int64_t, int32_t, int, std::FILE*) const {
            return nv == 4 && T == 2 && l[4] == 5.0f;
        }
    } cops;
    CHECK(vl::copy_logits_run(1, 4, src_logits, dst_row, cops), "copy_logits row 1 succeeds");
    CHECK(dst_row[0] == 5.0f && dst_row[3] == 8.0f, "copied row 1 values match");
    CHECK(!vl::copy_logits_run(-1, 4, src_logits, dst_row, cops), "negative t rejected");
    int32_t targets[2] = {0, 1};
    CHECK(vl::window_logprobs_run(4, src_logits, targets, 2, 0, -1, 5, stdout, err, cops), "window_logprobs succeeds");
}

void test_hcw_write_driver() {
    hd::HcwScratchState sc;
    constexpr int64_t kN = 4, kD = 8, kS = 4;
    constexpr int64_t T = 2050;  // 3 bands: 1024, 1024, 2
    std::vector<float> R(T * kD, 1.0f);
    std::vector<float> bo(T * kN, 0.5f);
    std::vector<float> inj(T * kD, 0.25f);
    std::vector<float> w(kD, 1.0f);
    std::vector<float> rs(T * kS, 0.0f);
    std::vector<uint16_t> xb(T * kD, 0u);
    std::vector<uint16_t> xbl(T * kD, 0u);

    struct HcwMockOps {
        bool inject_bit = false;
        bool own_ok = true;
        int bands_seen = 0;
        int fallbacks = 0;
        float* alloc_f32(void*, size_t n) const { return new float[n](); }
        uint16_t* alloc_u16(void*, size_t n) const { return new uint16_t[n](); }
        uint32_t* alloc_u32(void*, size_t n) const { return new uint32_t[n](); }
        void zero_u32(void*, uint32_t* p, size_t n) const { std::memset(p, 0, n * sizeof(uint32_t)); }
        void free_ptr(void*, void* p) const { delete[] static_cast<char*>(p); }
        bool own_write(void*, bool norm, float* r, const float*, const float* in, int64_t, const float*, float,
                       float* rso, uint16_t* xbo, int64_t n, uint16_t* xblo) const {
            if (!own_ok) return false;
            for (int64_t i = 0; i < n * kD; ++i) r[i] += in[i];
            if (norm) {
                for (int64_t i = 0; i < n * kS; ++i) rso[i] = 2.0f;
                for (int64_t i = 0; i < n * kD; ++i) xbo[i] = 0x3f80u;
                if (xblo) for (int64_t i = 0; i < n * kD; ++i) xblo[i] = 0x0001u;
            }
            return true;
        }
        void engine_write(void*, bool norm, float* r, const float*, const float* in, int64_t, const float*, float,
                          float* rso, uint16_t* xbo, int64_t n, uint16_t* xblo) const {
            for (int64_t i = 0; i < n * kD; ++i) r[i] += in[i];
            if (norm) {
                for (int64_t i = 0; i < n * kS; ++i) rso[i] = 2.0f;
                for (int64_t i = 0; i < n * kD; ++i) xbo[i] = 0x3f80u;
                if (xblo) for (int64_t i = 0; i < n * kD; ++i) xblo[i] = 0x0001u;
            }
        }
        void memcpy_f32(void*, float* dst, const float* src, size_t n) const {
            std::memcpy(dst, src, n * sizeof(float));
        }
        void compare_f32(void*, const float* a, const float* b, size_t n, uint32_t* ctr) const {
            *ctr += hd::hcw_count_bit_diffs(a, b, n);
        }
        void compare_u16(void*, const uint16_t* a, const uint16_t* b, size_t n, uint32_t* ctr) const {
            *ctr += hd::hcw_count_bit_diffs(a, b, n);
        }
        void note_engine_fallback(const char*) const { ++const_cast<HcwMockOps*>(this)->fallbacks; }
        void inject_band(void*, float* r_band, int64_t band_index, int64_t) const {
            ++const_cast<HcwMockOps*>(this)->bands_seen;
            if (inject_bit && band_index == 2) {
                uint32_t bits = std::bit_cast<uint32_t>(r_band[0]);
                r_band[0] = std::bit_cast<float>(bits ^ 1u);
            }
        }
    } ops;

    void* fake_q = reinterpret_cast<void*>(0x1234);
    const bool ran = hd::hcw_write_run(
        sc, true, fake_q, 3, 1, true, R.data(), bo.data(), inj.data(), kD, w.data(), 1e-6f,
        rs.data(), xb.data(), T, xbl.data(), kN, kD, kS, ops);
    CHECK(ran, "band check ran");
    CHECK(ops.bands_seen == 3, "3 bands processed for T=2050");
    const size_t off = hd::hcw_counter_offset(3, 1, 0);
    CHECK(sc.ctr[off + 0] == 0 && sc.ctr[off + 1] == 0 && sc.ctr[off + 2] == 0 && sc.ctr[off + 3] == 0,
          "0-ULP match across all 4 outputs");

    // Inject 1-ULP difference in band 2
    ops.inject_bit = true;
    hd::hcw_write_run(
        sc, true, fake_q, 3, 1, true, R.data(), bo.data(), inj.data(), kD, w.data(), 1e-6f,
        rs.data(), xb.data(), T, xbl.data(), kN, kD, kS, ops);
    CHECK(sc.ctr[off + 0] == 1, "1-ULP injection detected exactly");

    // Clean release
    struct FreeOps {
        int freed = 0;
        void free_ptr(void*, void* p) const {
            ++const_cast<FreeOps*>(this)->freed;
            // typed delete avoided by matching raw allocations below? Use ::operator delete
            ::operator delete[](p);
        }
    };
    // Delete with matching types explicitly via custom ops
    if (sc.R) delete[] sc.R;
    if (sc.rs) delete[] sc.rs;
    if (sc.xb) delete[] sc.xb;
    if (sc.xbl) delete[] sc.xbl;
    if (sc.ctr) delete[] sc.ctr;
    sc = hd::HcwScratchState{};
}

void test_session_scratch_and_gemm() {
    // SessionLoopScratch lifecycle
    float* y_miss = nullptr;
    void* probe = nullptr;
    size_t parts_bytes = 0;
    bool pinned = false;
    std::string err;

    struct SessOps {
        bool fail_ev = false;
        int freed_host = 0, destroyed_ev = 0, restored = 0, noted = 0, named = 0;
        float* y_ref = nullptr;
        void* ev_ref = nullptr;
        bool alloc_host(float** p, size_t bytes) const {
            *p = new float[bytes / sizeof(float)]();
            return true;
        }
        const char* last_error() const { return "alloc_err"; }
        bool event_create(void** ev) const {
            if (fail_ev) return false;
            *ev = reinterpret_cast<void*>(0xbeef);
            return true;
        }
        bool pin_host_thread() const { return true; }
        void note_owned_thread() const { ++const_cast<SessOps*>(this)->noted; }
        void name_host_thread(const char*) const { ++const_cast<SessOps*>(this)->named; }
        void restore_thread_affinity() const { ++const_cast<SessOps*>(this)->restored; }
        void event_destroy(void*) const { ++const_cast<SessOps*>(this)->destroyed_ev; }
        void free_host(void* p) const {
            ++const_cast<SessOps*>(this)->freed_host;
            delete[] static_cast<float*>(p);
        }
        void free_scratch() const {}
    } sops;

    CHECK(hd::session_loop_scratch_init(y_miss, probe, parts_bytes, pinned, 64, err, sops), "scratch init succeeds");
    CHECK(y_miss != nullptr && probe != nullptr && pinned && sops.noted == 1 && sops.named == 1, "scratch state set");
    CHECK(!hd::session_loop_scratch_init(y_miss, probe, parts_bytes, pinned, 64, err, sops), "double init rejected");
    hd::session_loop_scratch_free(y_miss, probe, parts_bytes, pinned, sops);
    CHECK(y_miss == nullptr && probe == nullptr && !pinned && parts_bytes == 0 && sops.restored == 1 &&
          sops.destroyed_ev == 1 && sops.freed_host == 1, "scratch freed cleanly");

    // Gemm bf16_through_f16 & native drivers
    uint16_t* tc_w = nullptr;
    int64_t tc_w_elems = 0;
    uint16_t* tc_x = nullptr;
    int64_t tc_x_elems = 0;
    std::vector<uint16_t> X(10 * 4, 1u), W(8 * 4, 2u);
    std::vector<float> Y(10 * 8, 0.0f);
    struct GemmOps {
        int syncs = 0, frees = 0, cvts = 0, gemms = 0, dequants = 0, too_small = 0;
        void stream_sync() const { ++const_cast<GemmOps*>(this)->syncs; }
        void free_device(void* p) const { ++const_cast<GemmOps*>(this)->frees; delete[] static_cast<uint16_t*>(p); }
        uint16_t* alloc_device_u16(int64_t n) const { return new uint16_t[n](); }
        void bf16_to_f16(const uint16_t*, uint16_t*, int64_t) const { ++const_cast<GemmOps*>(this)->cvts; }
        void f16_gemm(const uint16_t*, const uint16_t*, float*, int64_t, int64_t, int64_t, int64_t) const {
            ++const_cast<GemmOps*>(this)->gemms;
        }
        void dequant_f16(int, const void*, int64_t, int64_t, int64_t, uint16_t*) const {
            ++const_cast<GemmOps*>(this)->dequants;
        }
        void on_scratch_too_small(int64_t) const { ++const_cast<GemmOps*>(this)->too_small; }
    } gops;

    // T=10 with x_rows=4 -> 3 slices (4,4,2), 1 W cvt + 3 X cvt = 4 cvts, 3 gemms
    CHECK(hd::gemm_bf16_through_f16_run(tc_w, tc_w_elems, tc_x, tc_x_elems, 32, 16, 4,
                                        X.data(), W.data(), Y.data(), 10, 8, 4, 8, gops),
          "bf16_through_f16_run succeeds");
    CHECK(gops.cvts == 4 && gops.gemms == 3 && tc_w_elems == 32 && tc_x_elems == 16, "sliced correctly");

    // Native sliced (N=40, slice_rows=16 -> 3 slices)
    std::vector<uint16_t> scratch(16 * 4, 0u);
    CHECK(hd::gemm_native_run(X.data(), 8, W.data(), Y.data(), 10, 40, 4, 40,
                              scratch.data(), true, false, 16, 40, gops),
          "gemm_native_run sliced succeeds");
    CHECK(gops.dequants == 3 && gops.gemms == 6, "3 dequant+gemm slices");

    // Native scratch too small
    CHECK(!hd::gemm_native_run(X.data(), 8, W.data(), Y.data(), 10, 40, 4, 40,
                               scratch.data(), true, true, 0, 40, gops),
          "scratch_too_small returns false");
    CHECK(gops.too_small == 1, "on_scratch_too_small invoked");

    hd::GemmDeviceBuffers buf;
    buf.tc_w = tc_w;
    buf.tc_w_elems = tc_w_elems;
    buf.tc_x = tc_x;
    buf.tc_x_elems = tc_x_elems;
    hd::gemm_release_buffers(buf, gops);
    CHECK(gops.frees == 2 && buf.tc_w == nullptr && buf.tc_x == nullptr, "gemm buffers released");
}

}  // namespace

int main() {
    test_phase14_hooks();
    test_route_resident_stats();
    test_commit_and_slot_commit();
    test_sample_bias_logprobs_copy();
    test_hcw_write_driver();
    test_session_scratch_and_gemm();
    std::printf("m13_host_runtime_test: PASS=%d FAIL=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
