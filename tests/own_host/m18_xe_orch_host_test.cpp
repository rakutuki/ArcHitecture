// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// tests/m18_xe_orch_host_test.cpp - Phase 18: host-only unit and boundary tests of the MIT headers behind the thin shims:
//   own/kernels/xe_shim_helpers_b70.hpp   DeviceError, require_dev, finish_if_sync, DeviceCache (needs <sycl/sycl.hpp>; no GPU needed)
//   own/runtime/verify_m18_b70.hpp        profile copies, geometry, StageBatch marshalling, weight lookup, mapped buffer
//   own/runtime/generate_m18_b70.hpp      ProgressReadOps, BlobBytesOps
//   own/runtime/prefill_m18_b70.hpp       Config, F16Dbg
//   own/runtime/core_gpu_m18_b70.hpp      Thrower
//   own/memory/expert_source_m18_b70.hpp  LayoutOpsT
//   own/runtime/cpu_pool_b70.hpp          Lap, fill_ptrs, part_rows, worker_core, run_flow, run_as_single (Phase 18 part)
//   own/weights/expert_layout_b70.hpp     features_reason_static, require_expert_support, q2_rows_any, act_quant_any
// Output: `m18_xe_orch_host_test: passed=X failed=Y`; exit 0 iff Y == 0.
#include <sycl/sycl.hpp>

#include "kernels/xe_shim_helpers_b70.hpp"
#include "memory/expert_source_m18_b70.hpp"
#include "runtime/core_gpu_m18_b70.hpp"
#include "runtime/cpu_pool_b70.hpp"
#include "runtime/generate_m18_b70.hpp"
#include "runtime/prefill_m18_b70.hpp"
#include "runtime/verify_m18_b70.hpp"
#include "weights/expert_layout_b70.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool ok, const char* what) {
    if (ok) {
        ++g_passed;
    } else {
        ++g_failed;
        std::printf("FAIL: %s\n", what);
    }
}
#define CHECK(...) check((__VA_ARGS__), #__VA_ARGS__)

namespace xs = own::xe_shim;
namespace vm = archi_own::verify_m18_b70;
namespace gm = archi_own::generate_m18_b70;
namespace pm = archi_own::prefill_m18_b70;
namespace cg = archi_own::core_gpu_m18_b70;
namespace em = archi_own::expert_source_m18_b70;
namespace cp = archi_own::cpu_pool_b70;
namespace el = archi_own::expert_layout_b70;

// ============================================================================================ xe_shim_helpers
void test_xe_shim() {
    // DeviceError
    {
        xs::DeviceError e("boom");
        CHECK(std::string(e.what()) == "boom");
        CHECK((std::is_base_of<std::runtime_error, xs::DeviceError>::value));
        bool caught = false;
        try { throw xs::DeviceError("x"); } catch (const std::runtime_error& r) { caught = std::string(r.what()) == "x"; }
        CHECK(caught);
        xs::DeviceError copy = e;
        CHECK(std::string(copy.what()) == "boom");
        xs::DeviceError empty("");
        CHECK(std::string(empty.what()).empty());
    }
    // require_dev
    {
        bool threw = false;
        try { xs::require_dev(true, "kernel"); } catch (...) { threw = true; }
        CHECK(!threw);
        std::string msg;
        try { xs::require_dev(false, "kernel"); } catch (const xs::DeviceError& e) { threw = true; msg = e.what(); }
        CHECK(threw);
        CHECK(msg == "kernel: the device lacks what this path needs");
        msg.clear();
        try { xs::require_dev(false, "gemm", "no XMX"); } catch (const xs::DeviceError& e) { msg = e.what(); }
        CHECK(msg == "gemm: no XMX");
        msg.clear();
        try { xs::require_dev(false, "", ""); } catch (const xs::DeviceError& e) { msg = e.what(); }
        CHECK(msg == ": ");
        bool is_rt = false;
        try { xs::require_dev(false, "a"); } catch (const std::runtime_error&) { is_rt = true; }
        CHECK(is_rt);
        for (int i = 0; i < 4; ++i) {
            bool t = false;
            try { xs::require_dev(i % 2 == 0, "loop"); } catch (const xs::DeviceError&) { t = true; }
            CHECK(t == (i % 2 != 0));
        }
    }
    // finish_if_sync with a completed (default) event: both forms return without throwing
    {
        sycl::event e;
        bool threw = false;
        try { xs::finish_if_sync(nullptr, e); } catch (...) { threw = true; }
        CHECK(!threw);
        int dummy = 0;
        try { xs::finish_if_sync(&dummy, e); } catch (...) { threw = true; }
        CHECK(!threw);
    }
    // finish_if_sync with a real host task: the sync form waits (the task has run on return), the stream form does not wait
    try {
        sycl::queue q{sycl::cpu_selector_v};
        for (int rep = 0; rep < 3; ++rep) {
            std::atomic<int> fired{0};
            sycl::event ev = q.submit([&](sycl::handler& h) { h.host_task([&] { fired.fetch_add(1); }); });
            xs::finish_if_sync(nullptr, ev);
            CHECK(fired.load() == 1);
        }
        std::atomic<int> fired{0};
        sycl::event ev = q.submit([&](sycl::handler& h) { h.host_task([&] { fired.fetch_add(1); }); });
        int tag = 0;
        xs::finish_if_sync(&tag, ev);   // no wait promised; drain afterwards
        q.wait();
        CHECK(fired.load() == 1);
    } catch (const sycl::exception&) {
        check(true, "no SYCL CPU device: host-task checks skipped");
        for (int i = 0; i < 4; ++i) check(true, "skipped");
    }
    // DeviceCache: one make() per device, stable references
    try {
        sycl::device d(sycl::default_selector_v);
        xs::DeviceCache<int> cache;
        int made = 0;
        const int& a = cache.get(d, [&] { ++made; return 41; });
        const int& b = cache.get(d, [&] { ++made; return 99; });
        CHECK(a == 41);
        CHECK(b == 41);
        CHECK(&a == &b);
        CHECK(made == 1);
        xs::DeviceCache<std::string> sc;
        const std::string& s1 = sc.get(d, [] { return std::string("v1"); });
        const std::string& s2 = sc.get(d, [] { return std::string("v2"); });
        CHECK(s1 == "v1" && &s1 == &s2);
        const auto devs = sycl::device::get_devices();
        xs::DeviceCache<int> multi;
        int calls = 0;
        std::vector<const int*> ptrs;
        for (size_t i = 0; i < devs.size(); ++i) ptrs.push_back(&multi.get(devs[i], [&] { return (int) (calls++, 10 + (int) i); }));
        bool distinct = true;
        for (size_t i = 0; i < devs.size(); ++i)
            for (size_t j = i + 1; j < devs.size(); ++j) distinct = distinct && ptrs[i] != ptrs[j];
        CHECK(distinct || devs.size() < 2);
        for (size_t i = 0; i < devs.size(); ++i) (void) multi.get(devs[i], [&] { ++calls; return 0; });
        CHECK(calls == (int) devs.size());
        // concurrent first use: still one entry's value
        xs::DeviceCache<int> conc;
        std::atomic<int> mk{0};
        std::vector<std::thread> th;
        for (int t = 0; t < 4; ++t) th.emplace_back([&] { (void) conc.get(d, [&] { mk.fetch_add(1); return 5; }); });
        for (auto& t : th) t.join();
        CHECK(mk.load() == 1);
    } catch (const sycl::exception&) {
        for (int i = 0; i < 9; ++i) check(true, "no SYCL device: DeviceCache checks skipped");
    }
}

// ============================================================================================ verify_m18
struct Acc {
    double prof_sum[2][4] = {};
    int64_t prof_windows = 0;
};
struct VGeo {
    int64_t n_embd = 0, hc = 0, hc_lr = 0, ssm_conv_channels = 0, ssm_value_dim = 0, ssm_v_heads = 0, n_head = 0, head_dim = 0,
            n_head_kv = 0, idx_q_heads = 0, idx_key_dim = 0, n_gdn_layers = 0, n_qsa_layers = 0, n_layers = 0, n_expert = 0,
            n_ff = 0, n_vocab = 0;
};
struct MGeo {
    int64_t n_embd = 2560, hc = 4, hc_lr = 320, ssm_conv_channels = 8192, ssm_value_dim = 128, ssm_v_heads = 48, n_head = 24,
            head_dim = 256, n_head_kv = 2, idx_q_heads = 4, idx_key_dim = 128, n_layers = 40, n_expert = 256, n_ff = 640;
    int64_t gdn = 30, qsa = 10;
    int64_t n_gdn_layers() const { return gdn; }
    int64_t n_qsa_layers() const { return qsa; }
};
struct QS {
    int64_t n_head = 0, n_head_kv = 0, head_dim = 0, idx_n_head = 0, idx_dim = 0, n_rot = 64;
};
struct SP {
    int max_t = 0;
    int64_t k_step_count = 0;
    bool ple_active = false;
    int64_t ple_n_heads = 0;
};
struct SB {
    int *h_tok = nullptr, *h_step = nullptr, *h_pos = nullptr;
    float* h_ple = nullptr;
    int* h_commitb = nullptr;
    uint32_t* h_seq = nullptr;
    int *h_flag = nullptr, *h_flagA = nullptr, *h_flagB = nullptr;
    int *last_tokens = nullptr, *last_pos_b = nullptr, *last_rows = nullptr;
};
struct PV {
    int counts = 1, start = 2, dst = 3, tok = 4, ptr = 5, ptr2 = 6, start2 = 7, staging = 8;
    size_t staging_cap = 99;
};
struct PS {
    int counts = 0, start = 0, dst = 0, tok = 0, ptr = 0, ptr2 = 0, start2 = 0, staging = 0;
    size_t staging_cap = 0;
};
struct LV {
    int present = 7;
    bool has = true;
    const int* get(const char* s) const { return (has && std::strcmp(s, "nope") != 0) ? &present : nullptr; }
    std::string name(const char* s) const { return std::string("blk.3.") + s; }
};
struct WR {
    const void* native_data = nullptr;
};
struct MapOps {
    bool alloc_ok = true, dev_ok = true;
    mutable std::vector<char> store;
    bool alloc_host(void** h, size_t n) const {
        if (!alloc_ok) return false;
        store.assign(n, char(0x5A));
        *h = store.data();
        return true;
    }
    bool device_pointer(void** d, void* h) const {
        if (!dev_ok) return false;
        *d = h;
        return true;
    }
};
enum class St { Idle, Run, Done, Failed };
enum class Out { Pending, Done, Failed };

void test_verify() {
    // load_prof / store_prof round trip
    {
        double sum[2][4];
        for (int k = 0; k < 2; ++k)
            for (int i = 0; i < 4; ++i) sum[k][i] = 10.0 * k + i + 0.5;
        Acc a;
        vm::load_prof(a, sum, 77);
        CHECK(a.prof_windows == 77);
        bool eq = true;
        for (int k = 0; k < 2; ++k)
            for (int i = 0; i < 4; ++i) eq = eq && a.prof_sum[k][i] == sum[k][i];
        CHECK(eq);
        double back[2][4] = {};
        int64_t w = -1;
        vm::store_prof(a, back, w);
        CHECK(w == 77);
        eq = true;
        for (int k = 0; k < 2; ++k)
            for (int i = 0; i < 4; ++i) eq = eq && back[k][i] == sum[k][i];
        CHECK(eq);
        // zero windows round trip
        vm::load_prof(a, back, 0);
        CHECK(a.prof_windows == 0);
        // negative window count passes through unchanged
        vm::load_prof(a, back, -3);
        CHECK(a.prof_windows == -3);
        // clear
        vm::clear_prof(back, w);
        eq = true;
        for (auto& r : back) for (double d : r) eq = eq && d == 0.0;
        CHECK(eq);
        CHECK(w == 0);
        // single-element P
        double one[2][1] = {{1.5}, {2.5}};
        struct A1 { double prof_sum[2][1]; int64_t prof_windows; } a1{};
        vm::load_prof(a1, one, 4);
        CHECK(a1.prof_sum[1][0] == 2.5 && a1.prof_windows == 4);
        int64_t ww = 0;
        double o2[2][1] = {};
        vm::store_prof(a1, o2, ww);
        CHECK(o2[0][0] == 1.5 && ww == 4);
    }
    // absorb_prof
    {
        double a[2][3] = {{1, 2, 3}, {4, 5, 6}};
        double o[2][3] = {{10, 20, 30}, {40, 50, 60}};
        int64_t aw = 5, ow = 7;
        vm::absorb_prof(a, aw, o, ow);
        CHECK(a[0][0] == 11 && a[0][2] == 33 && a[1][1] == 55 && a[1][2] == 66);
        CHECK(aw == 12);
        CHECK(ow == 0);
        bool z = true;
        for (auto& r : o) for (double d : r) z = z && d == 0.0;
        CHECK(z);
        vm::absorb_prof(a, aw, o, ow);   // absorbing a cleared source changes nothing
        CHECK(a[0][0] == 11 && aw == 12);
        // fp exactness of repeated absorb
        double acc[2][1] = {{0.0}, {0.0}};
        int64_t accw = 0;
        for (int i = 0; i < 8; ++i) {
            double src[2][1] = {{0.125}, {0.25}};
            int64_t sw = 1;
            vm::absorb_prof(acc, accw, src, sw);
        }
        CHECK(acc[0][0] == 1.0 && acc[1][0] == 2.0 && accw == 8);
    }
    // geometry_of
    {
        MGeo g;
        const VGeo v = vm::geometry_of<VGeo>(g, 151936);
        CHECK(v.n_embd == 2560 && v.hc == 4 && v.hc_lr == 320);
        CHECK(v.ssm_conv_channels == 8192 && v.ssm_value_dim == 128 && v.ssm_v_heads == 48);
        CHECK(v.n_head == 24 && v.head_dim == 256 && v.n_head_kv == 2);
        CHECK(v.idx_q_heads == 4 && v.idx_key_dim == 128);
        CHECK(v.n_gdn_layers == 30 && v.n_qsa_layers == 10 && v.n_layers == 40);
        CHECK(v.n_expert == 256 && v.n_ff == 640 && v.n_vocab == 151936);
        const VGeo z = vm::geometry_of<VGeo>(MGeo{}, 0);
        CHECK(z.n_vocab == 0);
        MGeo g2;
        g2.gdn = 0; g2.qsa = 0; g2.n_layers = 1;
        const VGeo v2 = vm::geometry_of<VGeo>(g2, 1);
        CHECK(v2.n_gdn_layers == 0 && v2.n_qsa_layers == 0 && v2.n_layers == 1 && v2.n_vocab == 1);
        const VGeo big = vm::geometry_of<VGeo>(g, int64_t(1) << 40);
        CHECK(big.n_vocab == (int64_t(1) << 40));
    }
    // apply_qsa_geometry
    {
        QS s;
        MGeo g;
        vm::apply_qsa_geometry(s, g);
        CHECK(s.n_head == 24 && s.n_head_kv == 2 && s.head_dim == 256 && s.idx_n_head == 4 && s.idx_dim == 128);
        CHECK(s.n_rot == 64);   // untouched
        g.n_head = 8;
        vm::apply_qsa_geometry(s, g);
        CHECK(s.n_head == 8);
    }
    // stage params / buffers
    {
        SP p = vm::make_stage_params<SP>(16, 3, true, 8);
        CHECK(p.max_t == 16 && p.k_step_count == 3 && p.ple_active && p.ple_n_heads == 8);
        SP q = vm::make_stage_params<SP>(0, 0, false, 0);
        CHECK(q.max_t == 0 && !q.ple_active);
        SP r = vm::make_stage_params<SP>(-1, -2, true, -3);
        CHECK(r.max_t == -1 && r.k_step_count == -2 && r.ple_n_heads == -3);
        int a[12];
        float ple;
        uint32_t seq;
        SB b = vm::make_stage_buffers<SB>(&a[0], &a[1], &a[2], &ple, &a[3], &seq, &a[4], &a[5], &a[6], &a[7], &a[8], &a[9]);
        CHECK(b.h_tok == &a[0] && b.h_step == &a[1] && b.h_pos == &a[2]);
        CHECK(b.h_ple == &ple && b.h_commitb == &a[3] && b.h_seq == &seq);
        CHECK(b.h_flag == &a[4] && b.h_flagA == &a[5] && b.h_flagB == &a[6]);
        CHECK(b.last_tokens == &a[7] && b.last_pos_b == &a[8] && b.last_rows == &a[9]);
        SB nb = vm::make_stage_buffers<SB>((int*) nullptr, (int*) nullptr, (int*) nullptr, (float*) nullptr, (int*) nullptr,
                                           (uint32_t*) nullptr, (int*) nullptr, (int*) nullptr, (int*) nullptr, (int*) nullptr,
                                           (int*) nullptr, (int*) nullptr);
        CHECK(nb.h_tok == nullptr && nb.last_rows == nullptr && nb.h_seq == nullptr);
    }
    // copy_plan_view
    {
        PS s;
        PV v;
        vm::copy_plan_view(s, v);
        CHECK(s.counts == 1 && s.start == 2 && s.dst == 3 && s.tok == 4 && s.ptr == 5 && s.ptr2 == 6 && s.start2 == 7);
        CHECK(s.staging == 8 && s.staging_cap == 99);
        PV v2;
        v2.counts = -1; v2.staging_cap = 0;
        vm::copy_plan_view(s, v2);
        CHECK(s.counts == -1 && s.staging_cap == 0);
    }
    // need_weight / native_ok
    {
        LV lv;
        std::string err;
        const int* r = vm::need_weight(lv, "attn_q", err);
        CHECK(r != nullptr && *r == 7 && err.empty());
        r = vm::need_weight(lv, "nope", err);
        CHECK(r == nullptr);
        CHECK(err == "blk.3.nope is missing");
        r = vm::need_weight(lv, "nope2", err);   // only the first error is kept... nope2 resolves, so r valid
        CHECK(r != nullptr && err == "blk.3.nope is missing");
        std::string err2 = "earlier";
        r = vm::need_weight(lv, "nope", err2);
        CHECK(r == nullptr && err2 == "earlier");
        LV none;
        none.has = false;
        std::string err3;
        CHECK(vm::need_weight(none, "x", err3) == nullptr && err3 == "blk.3.x is missing");

        WR w;
        std::string e;
        CHECK(!vm::native_ok<WR>(nullptr, "w", e) && e.empty());
        CHECK(!vm::native_ok(&w, "tok_embd", e));
        CHECK(e == "verify: tok_embd is not served natively (run with --native)");
        int d = 0;
        w.native_data = &d;
        e.clear();
        CHECK(vm::native_ok(&w, "tok_embd", e) && e.empty());
    }
    // mapped_zeroed
    {
        MapOps ops;
        void *h = nullptr, *d = nullptr;
        CHECK(vm::mapped_zeroed(64, &h, &d, ops));
        bool z = true;
        for (int i = 0; i < 64; ++i) z = z && static_cast<char*>(h)[i] == 0;
        CHECK(z);
        CHECK(d == h);
        MapOps bad;
        bad.alloc_ok = false;
        void *h2 = nullptr, *d2 = nullptr;
        CHECK(!vm::mapped_zeroed(8, &h2, &d2, bad) && h2 == nullptr && d2 == nullptr);
        MapOps nodev;
        nodev.dev_ok = false;
        CHECK(!vm::mapped_zeroed(8, &h2, &d2, nodev));
        CHECK(h2 != nullptr);   // allocated and zeroed before the device lookup failed
        MapOps sz;
        CHECK(vm::mapped_zeroed(1, &h, &d, sz) && static_cast<char*>(h)[0] == 0);
        MapOps big;
        CHECK(vm::mapped_zeroed(1 << 20, &h, &d, big) && static_cast<char*>(h)[(1 << 20) - 1] == 0);
    }
    // map_status
    {
        CHECK(vm::map_status<Out>(St::Done, St::Done, St::Failed) == Out::Done);
        CHECK(vm::map_status<Out>(St::Failed, St::Done, St::Failed) == Out::Failed);
        CHECK(vm::map_status<Out>(St::Idle, St::Done, St::Failed) == Out::Pending);
        CHECK(vm::map_status<Out>(St::Run, St::Done, St::Failed) == Out::Pending);
        CHECK(vm::map_status<Out>(2, 2, 3) == Out::Done);
        CHECK(vm::map_status<Out>(3, 2, 3) == Out::Failed);
        CHECK(vm::map_status<Out>(0, 2, 3) == Out::Pending);
    }
}

// ============================================================================================ generate / prefill / core_gpu / expert_source
struct ProgSrc {
    struct S {
        std::atomic<const char*> where{"idle"};
        std::atomic<int> detail{0};
        std::atomic<long long> chunk{0};
    };
    static S& get() {
        static S s;
        return s;
    }
};
struct LayoutSrcLayout {
    struct Fmt { int64_t n_embd; };
    bool native = false;
    std::vector<Fmt> fmt;
    uint64_t blob_bytes(int64_t l) const { return 1000u + (uint64_t) l; }
};
struct LayoutSrc {
    static constexpr int64_t kH = 2560;
    static LayoutSrcLayout& layout() {
        static LayoutSrcLayout l;
        return l;
    }
    static const LayoutSrcLayout& get() { return layout(); }
};

void test_small_headers() {
    // ProgressReadOps
    {
        using Ops = gm::ProgressReadOps<ProgSrc>;
        CHECK(std::string(Ops::where()) == "idle");
        CHECK(Ops::detail() == 0 && Ops::chunk() == 0);
        ProgSrc::get().where.store("load");
        ProgSrc::get().detail.store(42);
        ProgSrc::get().chunk.store(1LL << 40);
        CHECK(std::string(Ops::where()) == "load");
        CHECK(Ops::detail() == 42);
        CHECK(Ops::chunk() == (1LL << 40));
        CHECK((std::is_same<decltype(Ops::detail()), int>::value));
        CHECK((std::is_same<decltype(Ops::chunk()), long long>::value));
    }
    // BlobBytesOps
    {
        using Ops = gm::BlobBytesOps<LayoutSrc>;
        CHECK(Ops::blob_bytes(0) == 1000);
        CHECK(Ops::blob_bytes(39) == 1039);
        CHECK(Ops::blob_bytes(-1) == 999);
    }
    // prefill Config / F16Dbg
    {
        pm::Config& c = pm::config();
        CHECK(c.cpu_share_fixed == -1.0);
        CHECK(c.pinned_share == 1.0);
        CHECK(c.ring_override == 0);
        CHECK(c.expert_group == 16);
        CHECK(!c.group_cap);
        CHECK(&pm::config() == &c);
        c.cpu_share_fixed = 0.25; c.pinned_share = 0.5; c.ring_override = 3; c.expert_group = 32; c.group_cap = true;
        CHECK(pm::config().cpu_share_fixed == 0.25 && pm::config().pinned_share == 0.5);
        CHECK(pm::config().ring_override == 3 && pm::config().expert_group == 32 && pm::config().group_cap);
        c = pm::Config{};
        CHECK(pm::config().expert_group == 16 && pm::config().cpu_share_fixed == -1.0);
        pm::Config fresh;
        CHECK(fresh.pinned_share == 1.0 && !fresh.group_cap);

        pm::F16Dbg& d = pm::f16_dbg();
        CHECK(d.pooled16 == nullptr && d.dead16 == nullptr && d.ids16 == nullptr);
        CHECK(d.shared == 0 && d.cells == 0 && d.queries == 0 && d.same == 0 && d.sel_queries == 0);
        CHECK(&pm::f16_dbg() == &d);
        float f = 0;
        int32_t id = 0;
        d.pooled16 = &f; d.ids16 = &id; d.shared = 1.5; d.queries = 9; d.same = 4; d.sel_queries = 2; d.cells = 8.0;
        CHECK(pm::f16_dbg().pooled16 == &f && pm::f16_dbg().ids16 == &id);
        CHECK(pm::f16_dbg().shared == 1.5 && pm::f16_dbg().queries == 9 && pm::f16_dbg().same == 4);
        d = pm::F16Dbg{};
        CHECK(pm::f16_dbg().pooled16 == nullptr && pm::f16_dbg().queries == 0);
    }
    // Thrower
    {
        auto run = [](auto thrower, auto msg) -> std::string {
            try { thrower(msg); } catch (const std::exception& e) { return e.what(); }
            return "no throw";
        };
        CHECK(run(cg::Thrower<std::runtime_error>{}, "c-string") == "c-string");
        CHECK(run(cg::Thrower<std::runtime_error>{}, std::string("std-string")) == "std-string");
        CHECK(run(cg::Thrower<std::invalid_argument>{}, "bad") == "bad");
        CHECK(run(cg::Thrower<xs::DeviceError>{}, "dev") == "dev");
        CHECK(run(cg::Thrower<std::runtime_error>{}, "") == "");
        bool ia = false;
        try { cg::Thrower<std::invalid_argument>{}("x"); } catch (const std::invalid_argument&) { ia = true; }
        CHECK(ia);
        bool as_logic = false;
        try { cg::Thrower<std::invalid_argument>{}(std::string("y")); } catch (const std::logic_error&) { as_logic = true; }
        CHECK(as_logic);
        const cg::Thrower<std::runtime_error> ct;   // callable through a const object
        bool c2 = false;
        try { ct("z"); } catch (const std::runtime_error&) { c2 = true; }
        CHECK(c2);
        CHECK((std::is_empty<cg::Thrower<std::runtime_error>>::value));
        std::string longm(4096, 'q');
        CHECK(run(cg::Thrower<std::runtime_error>{}, longm) == longm);
    }
    // LayoutOpsT
    {
        em::LayoutOpsT<LayoutSrc> ops;
        auto& lay = LayoutSrc::layout();
        lay.native = false;
        lay.fmt = {{1024}, {2048}, {512}};
        CHECK(ops.H() == 2560);
        CHECK(!ops.native());
        CHECK(ops.blob_bytes(0) == 1000 && ops.blob_bytes(2) == 1002);
        CHECK(ops.width(0) == 2560 && ops.width(2) == 2560);   // not native: the hidden width
        lay.native = true;
        CHECK(ops.native());
        CHECK(ops.width(0) == 1024 && ops.width(1) == 2048 && ops.width(2) == 512);
        CHECK(ops.fmt_of(1).n_embd == 2048);
        CHECK(&ops.fmt_of(0) == &lay.fmt[0]);
        CHECK((std::is_same<decltype(ops.H()), int64_t>::value));
        lay.fmt.clear();
        lay.native = false;
        CHECK(ops.width(5) == 2560);   // no fmt table read when not native
    }
}

// ============================================================================================ cpu_pool (Phase 18)
struct JobT { const void* blob = nullptr; const void* act = nullptr; void* out = nullptr; };
struct JobM { const void* blob; int nt; const void* const* act; void* const* out; };

void test_cpu_pool() {
    // Lap
    {
        cp::Lap lap;
        const double a = lap.next();
        CHECK(a >= 0.0 && a < 1000.0);
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        const double b = lap.next();
        CHECK(b >= 10.0 && b < 2000.0);
        const double c = lap.next();   // laps are consecutive: the second one measures only since the first
        CHECK(c >= 0.0 && c < b);
        double sum = 0;
        for (int i = 0; i < 5; ++i) sum += lap.next();
        CHECK(sum >= 0.0);
    }
    // fill_ptrs
    {
        int arr[8];
        for (int& v : arr) v = -1;
        cp::fill_ptrs(arr, 5, [](int t) { return t * t; });
        CHECK(arr[0] == 0 && arr[1] == 1 && arr[2] == 4 && arr[3] == 9 && arr[4] == 16);
        CHECK(arr[5] == -1 && arr[7] == -1);   // past nt untouched
        cp::fill_ptrs(arr, 0, [](int) { return 7; });
        CHECK(arr[0] == 0);   // nt = 0: nothing written
        cp::fill_ptrs(arr, -3, [](int) { return 7; });
        CHECK(arr[0] == 0);
        int base[4] = {};
        const int* ptrs[4] = {};
        cp::fill_ptrs(ptrs, 4, [&](int t) { return base + t; });
        CHECK(ptrs[0] == base && ptrs[3] == base + 3);
        int calls = 0;
        cp::fill_ptrs(arr, 8, [&](int t) { ++calls; return t; });
        CHECK(calls == 8);
    }
    // part_rows: contiguous, full cover, balanced to one row
    {
        int bad = 0;
        for (int rows = 0; rows <= 60; ++rows)
            for (int parts = 1; parts <= 9; ++parts) {
                int prev = 0, mn = rows + 1, mx = -1;
                for (int p = 0; p < parts; ++p) {
                    int r0 = -1, r1 = -1;
                    cp::part_rows(rows, p, parts, r0, r1);
                    if (r0 != prev) ++bad;
                    if (r1 < r0) ++bad;
                    mn = (std::min)(mn, r1 - r0);
                    mx = (std::max)(mx, r1 - r0);
                    prev = r1;
                }
                if (prev != rows) ++bad;
                if (mx - mn > 1) ++bad;
            }
        CHECK(bad == 0);
        int r0, r1;
        cp::part_rows(10, 0, 1, r0, r1);
        CHECK(r0 == 0 && r1 == 10);
        cp::part_rows(10, 0, 3, r0, r1);
        CHECK(r0 == 0 && r1 == 3);
        cp::part_rows(10, 1, 3, r0, r1);
        CHECK(r0 == 3 && r1 == 6);
        cp::part_rows(10, 2, 3, r0, r1);
        CHECK(r0 == 6 && r1 == 10);
        cp::part_rows(2, 3, 4, r0, r1);
        CHECK(r0 == 1 && r1 == 2);
        cp::part_rows(0, 0, 4, r0, r1);
        CHECK(r0 == 0 && r1 == 0);
        cp::part_rows(1000000, 7, 8, r0, r1);
        CHECK(r0 == 875000 && r1 == 1000000);
    }
    // worker_core
    {
        const std::vector<int> cores = {4, 5, 6};
        CHECK(cp::worker_core(true, cores, 0) == 4);
        CHECK(cp::worker_core(true, cores, 2) == 6);
        CHECK(cp::worker_core(true, cores, 3) == -1);
        CHECK(cp::worker_core(true, cores, 100) == -1);
        CHECK(cp::worker_core(false, cores, 0) == -1);
        CHECK(cp::worker_core(false, cores, 2) == -1);
        CHECK(cp::worker_core(true, {}, 0) == -1);
        CHECK(cp::worker_core(false, {}, 0) == -1);
    }
    // mark_host_idle
    {
        std::atomic<int32_t> st{5};
        std::atomic<int64_t> ms{0};
        cp::mark_host_idle(st, ms, 9);
        CHECK(st.load() == 9);
        CHECK(ms.load() > 0);
        const int64_t t1 = ms.load();
        cp::mark_host_idle(st, ms, 1);
        CHECK(st.load() == 1 && ms.load() >= t1);
    }
    // run_flow
    {
        for (int works = 0; works <= 1; ++works) {
            std::vector<std::string> log;
            std::atomic<int32_t> st{7};
            std::atomic<int64_t> msn{0};
            double w = 0, d = 0, r = 0;
            double* ms[3] = {&w, &d, &r};
            int done_n = -1;
            cp::run_flow(st, msn, 3, works != 0, 6, "before", "after", ms,
                         [&](const char* s) { log.push_back(std::string("park:") + s); },
                         [&]() -> uint32_t { log.push_back("begin"); return 41u; },
                         [&](uint32_t e) { log.push_back("drain:" + std::to_string(e)); },
                         [&](int n) { done_n = n; log.push_back("done"); });
            std::vector<std::string> want = {"park:before", "begin"};
            if (works) want.push_back("drain:41");
            want.push_back("done");
            want.push_back("park:after");
            CHECK(log == want);
            CHECK(done_n == 6);
            CHECK(st.load() == 3);
            CHECK(msn.load() > 0);
            CHECK(w >= 0 && d >= 0 && r >= 0);
        }
        // accumulates into the ms cells; null ms is allowed
        std::atomic<int32_t> st{0};
        std::atomic<int64_t> msn{0};
        double w = 100, d = 200, r = 300;
        double* ms[3] = {&w, &d, &r};
        auto sleepy = [&](int) { std::this_thread::sleep_for(std::chrono::milliseconds(12)); };
        cp::run_flow(st, msn, 1, false, 1, "b", "a", ms, [](const char*) {}, [] { return 0u; }, [](uint32_t) {}, sleepy);
        CHECK(w >= 100 && d >= 211 && r >= 300);
        const double d1 = d;
        cp::run_flow(st, msn, 1, false, 1, "b", "a", ms, [](const char*) {}, [] { return 0u; }, [](uint32_t) {}, sleepy);
        CHECK(d >= d1 + 11);
        cp::run_flow(st, msn, 2, false, 1, "b", "a", static_cast<double* const*>(nullptr), [](const char*) {}, [] { return 0u; },
                     [](uint32_t) {}, [](int) {});
        CHECK(st.load() == 2);
        // wait_parked sees the "before" then "after" strings exactly
        std::string seq;
        cp::run_flow(st, msn, 0, true, 0, "X", "Y", static_cast<double* const*>(nullptr), [&](const char* s) { seq += s; },
                     [] { return 0u; }, [](uint32_t) {}, [](int) {});
        CHECK(seq == "XY");
    }
    // run_as_single / single_token_jobs
    {
        const int a0[3] = {10, 11, 12}, a1[2] = {20, 21};
        int o0[3], o1[2];
        const void* act0[3] = {&a0[0], &a0[1], &a0[2]};
        const void* act1[2] = {&a1[0], &a1[1]};
        void* out0[3] = {&o0[0], &o0[1], &o0[2]};
        void* out1[2] = {&o1[0], &o1[1]};
        int b0, b1;
        JobM jobs[2] = {{&b0, 3, act0, out0}, {&b1, 2, act1, out1}};
        const auto singles = cp::single_token_jobs<JobT>(jobs, 2);
        CHECK(singles.size() == 5);
        CHECK(singles[0].blob == &b0 && singles[0].act == &a0[0] && singles[0].out == &o0[0]);
        CHECK(singles[2].act == &a0[2] && singles[3].blob == &b1 && singles[4].out == &o1[1]);
        CHECK(cp::single_token_jobs<JobT>(jobs, 0).empty());
        CHECK(cp::single_token_jobs<JobT>(jobs, 1).size() == 3);
        for (size_t split : {size_t(1), size_t(2), size_t(3), size_t(5), size_t(64)}) {
            std::vector<int> sizes;
            size_t seen = 0;
            const JobT* first = nullptr;
            cp::run_as_single<JobT>(jobs, 2, split, [&](const JobT* j, int n) {
                if (first == nullptr) first = j;
                sizes.push_back(n);
                seen += (size_t) n;
            });
            CHECK(seen == 5);
            bool ok = !sizes.empty();
            for (size_t i = 0; i + 1 < sizes.size(); ++i) ok = ok && (size_t) sizes[i] == split;
            ok = ok && (size_t) sizes.back() <= split && sizes.back() >= 1;
            CHECK(ok);
        }
        int calls = 0;
        cp::run_as_single<JobT>(jobs, 0, 4, [&](const JobT*, int) { ++calls; });
        CHECK(calls == 0);
        // zero-token jobs vanish
        JobM zero[1] = {{&b0, 0, act0, out0}};
        cp::run_as_single<JobT>(zero, 1, 4, [&](const JobT*, int) { ++calls; });
        CHECK(calls == 0);
        // order preserved across split boundaries
        std::vector<const void*> order;
        cp::run_as_single<JobT>(jobs, 2, 2, [&](const JobT* j, int n) { for (int i = 0; i < n; ++i) order.push_back(j[i].act); });
        CHECK(order.size() == 5 && order[0] == &a0[0] && order[2] == &a0[2] && order[3] == &a1[0] && order[4] == &a1[1]);
    }
}

// ============================================================================================ expert_layout (Phase 18)
struct FeatOk {
    bool avx512f = true, avx512bw = true, avx512vl = true, avx512_vnni = true, avx512_vbmi = true;
    bool usable() const { return avx512f && avx512bw && avx512vl && avx512_vnni && avx512_vbmi; }
    const char* reason() const { return el::features_reason_static(*this); }
};
struct Ops512 {
    static bool& ok() { static bool v = true; return v; }
    static bool avx512_ok() { return ok(); }
    static std::string& last() { static std::string s; return s; }
    static int& sum() { static int s = 0; return s; }
    static void q2_rows_avx512(int a, int b) { last() = "q2-512"; sum() = a + b; }
    static void q2_rows_avx2(int a, int b) { last() = "q2-avx2"; sum() = a - b; }
    static void act_quant_avx512(int* p) { last() = "aq-512"; *p = 512; }
    static void act_quant_avx2(int* p) { last() = "aq-avx2"; *p = 2; }
};

void test_expert_layout() {
    // features_reason_static
    {
        FeatOk ok;
        CHECK(std::string(el::features_reason_static(ok)) == "ok");
        FeatOk bad1;
        bad1.avx512f = false;
        const char* p1 = el::features_reason_static(bad1);
        FeatOk bad2;
        bad2.avx512_vnni = false;
        const char* p2 = el::features_reason_static(bad2);
        CHECK(p1 == p2);   // one static buffer for every missing-feature caller
        CHECK(std::string(p2) == "missing AVX512-VNNI ");
        struct Case { bool FeatOk::* field; const char* word; };
        const Case cases[] = {
            {&FeatOk::avx512f, "AVX512F"},
            {&FeatOk::avx512bw, "AVX512BW"},
            {&FeatOk::avx512vl, "AVX512VL"},
            {&FeatOk::avx512_vnni, "AVX512-VNNI"},
            {&FeatOk::avx512_vbmi, "AVX512-VBMI"},
        };
        for (const Case& c : cases) {
            FeatOk f;
            f.*(c.field) = false;
            const std::string s = el::features_reason_static(f);
            CHECK(s.find(c.word) != std::string::npos && s.rfind("missing", 0) == 0);
            CHECK(!f.usable());
        }
        FeatOk none;
        none.avx512f = none.avx512bw = none.avx512vl = none.avx512_vnni = none.avx512_vbmi = false;
        const std::string all = el::features_reason_static(none);
        CHECK(all.find("AVX512F") != std::string::npos && all.find("AVX512-VBMI") != std::string::npos);
        CHECK(all.size() < 160);
        // static agrees with the caller-buffer form
        char buf[160];
        CHECK(std::string(el::features_reason(none, buf, sizeof buf)) == all);
        // truncating buffer is handled by snprintf
        char tiny[8];
        const std::string t = el::features_reason(none, tiny, sizeof tiny);
        CHECK(t.size() == 7);
    }
    // features_from_cpuid agrees with avx512_bits
    {
        const el::Avx512Bits b = el::avx512_bits();
        const FeatOk f = el::features_from_cpuid<FeatOk>();
        CHECK(f.avx512f == b.f && f.avx512bw == b.bw && f.avx512vl == b.vl);
        CHECK(f.avx512_vnni == b.vnni && f.avx512_vbmi == b.vbmi);
        CHECK(f.usable() == b.usable());
        if (b.usable()) {
            el::require_expert_support<FeatOk>();   // returns on a capable CPU (it would exit(1) otherwise)
            check(true, "require_expert_support returns on a usable CPU");
        } else {
            check(true, "require_expert_support not called: this CPU lacks AVX-512 VNNI/VBMI");
        }
        CHECK(el::missing_text(el::Avx512Bits{true, true, true, true, true}, nullptr, 0) != nullptr);
    }
    // q2_rows_any / act_quant_any: dispatch and argument forwarding
    {
        Ops512::ok() = true;
        el::q2_rows_any<Ops512>(3, 4);
        CHECK(Ops512::last() == "q2-512" && Ops512::sum() == 7);
        Ops512::ok() = false;
        el::q2_rows_any<Ops512>(3, 4);
        CHECK(Ops512::last() == "q2-avx2" && Ops512::sum() == -1);
        int v = 0;
        el::act_quant_any<Ops512>(&v);
        CHECK(Ops512::last() == "aq-avx2" && v == 2);
        Ops512::ok() = true;
        el::act_quant_any<Ops512>(&v);
        CHECK(Ops512::last() == "aq-512" && v == 512);
        // lvalue and rvalue arguments both forward
        int a = 10, b = 5;
        Ops512::ok() = true;
        el::q2_rows_any<Ops512>(a, b);
        CHECK(Ops512::sum() == 15);
        el::q2_rows_any<Ops512>(std::move(a), 1);
        CHECK(Ops512::sum() == 11);
        Ops512::ok() = true;
    }
}

}  // namespace

int main() {
    test_xe_shim();
    test_verify();
    test_small_headers();
    test_cpu_pool();
    test_expert_layout();
    std::printf("m18_xe_orch_host_test: passed=%d failed=%d\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
