// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
// tests/m21_phase21_own_test.cpp - Phase 21 pure-MIT host contract test: cpu_pool_driver_b70 (dispatch_diag_pool,
// convert_logical_cpu_layout), xe_orch_iq_b70 lazy entry guards (hadamard_device_signs_lazy, native_expert_grouped_lazy) and
// expert_own_b70 glue (dequant_expert(s)_f16_lazy guards, shape_of / own_parts / down_variant / env_mode_default1).
// Host only: no SYCL queue is created and no kernel is launched; every path checked returns before get_q() would be called.
#include "kernels/expert_own_b70.hpp"
#include "kernels/xe_orch_iq_b70.hpp"
#include "runtime/cpu_pool_driver_b70.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static int g_passed = 0, g_failed = 0;
static void check(bool c, const char* name) {
    if (c) ++g_passed;
    else { ++g_failed; std::fprintf(stderr, "FAIL [m21]: %s\n", name); }
}
#define CHECK(c) check((c), #c)

namespace pd = archi_own::cpu_pool_driver_b70;
namespace iq = ::own::xe_orch::iq;
namespace eg = ::own::expert_glue;

static void set_env(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1); else unsetenv(k);
#endif
}

// ---- fixtures ------------------------------------------------------------------------------------------------------
struct MockPool {
    mutable int calls = 0;
    mutable std::FILE* last = nullptr;
    void diag(std::FILE* f) const { ++calls; last = f; }
};
struct CpuIn { int cpu; int core; };
struct CpuOut { int cpu; int core; };

static int g_q_calls = 0, g_dev_calls = 0;
static sycl::queue& never_queue() { ++g_q_calls; static sycl::queue* p = nullptr; return *p; }   // never reached
static int& never_dev() { ++g_dev_calls; static int* p = nullptr; return *p; }                      // never reached

struct FakeLay {
    int gu_type = 18, up_type = -1, d_type = 20;
    int64_t n_embd = 2048, n_ff = 512;
    size_t gu_row = 0, up_row = 0, d_row = 0, up_off = 0, down_off = 0;
    int had_block = 0;
    const float* d_signs = nullptr;
};
struct FakeHooks {
    sycl::queue* prof_queue() const { return nullptr; }
    bool force_default() const { return false; }
    int own_mode() const { return 1; }
    int down_own_mode() const { return 1; }
    bool gu_own(sycl::queue&, size_t, const unsigned long long*, const int32_t*, const int32_t*, const int32_t*,
                const void*, void*, sycl::event&, float*, float*) const { return false; }
    bool down_own(sycl::queue&, size_t, const unsigned long long*, const int32_t*, const int32_t*, const int32_t*,
                  void*, float*, sycl::event&) const { return false; }
    void prof_note(const sycl::event&, const sycl::event&) const {}
};

static void test_dispatch_diag_pool() {
    std::atomic<const MockPool*> slot{nullptr};
    std::FILE* f1 = reinterpret_cast<std::FILE*>(0x1000);
    std::FILE* f2 = reinterpret_cast<std::FILE*>(0x2000);
    pd::dispatch_diag_pool(slot, f1);                     // null slot: harmless
    pd::dispatch_diag_pool(slot, nullptr);
    CHECK(slot.load() == nullptr);
    MockPool a, b;
    slot.store(&a);
    pd::dispatch_diag_pool(slot, f1);
    CHECK(a.calls == 1);
    CHECK(a.last == f1);
    CHECK(b.calls == 0);
    pd::dispatch_diag_pool(slot, f2);
    CHECK(a.calls == 2);
    CHECK(a.last == f2);
    slot.store(&b);                                       // switch to another pool
    pd::dispatch_diag_pool(slot, f1);
    CHECK(b.calls == 1);
    CHECK(b.last == f1);
    CHECK(a.calls == 2);
    slot.store(nullptr);                                  // reset: no further calls
    pd::dispatch_diag_pool(slot, f2);
    CHECK(a.calls == 2);
    CHECK(b.calls == 1);
    pd::dispatch_diag_pool(slot, nullptr);
    CHECK(a.calls == 2 && b.calls == 1);
    slot.store(&a);
    pd::dispatch_diag_pool(slot, nullptr);                // a null FILE* is forwarded as is
    CHECK(a.calls == 3);
    CHECK(a.last == nullptr);
    for (int i = 0; i < 20; ++i) pd::dispatch_diag_pool(slot, f1);
    CHECK(a.calls == 23);
    CHECK(a.last == f1);
    const std::atomic<const MockPool*>& cslot = slot;     // const slot reference accepted
    pd::dispatch_diag_pool(cslot, f2);
    CHECK(a.calls == 24 && a.last == f2);
}

static void test_convert_layout() {
    {
        std::vector<CpuIn> in;
        auto out = pd::convert_logical_cpu_layout<CpuOut>(in);
        CHECK(out.empty());
    }
    {
        std::vector<CpuIn> in{{5, 2}};
        auto out = pd::convert_logical_cpu_layout<CpuOut>(in);
        CHECK(out.size() == 1);
        CHECK(out[0].cpu == 5 && out[0].core == 2);
    }
    {   // 32 logical threads of a 16-core SMT2 part: cpu 2c and 2c+1 share core c
        std::vector<CpuIn> in;
        for (int c = 0; c < 16; ++c) { in.push_back({2 * c, c}); in.push_back({2 * c + 1, c}); }
        auto out = pd::convert_logical_cpu_layout<CpuOut>(in);
        CHECK(out.size() == 32);
        bool same = out.size() == in.size();
        for (size_t i = 0; same && i < in.size(); ++i) same = out[i].cpu == in[i].cpu && out[i].core == in[i].core;
        CHECK(same);
        for (size_t i = 0; i < out.size(); ++i) {
            check(out[i].cpu == (int) i, "zen5 cpu order");
            check(out[i].core == (int) i / 2, "zen5 core pairing");
        }
    }
    {   // negative and boundary values pass through unchanged, in order
        const int mn = INT32_MIN, mx = INT32_MAX;
        std::vector<CpuIn> in{{-1, -1}, {0, 0}, {mx, mn}, {mn, mx}, {-1, 7}, {7, -1}, {0, mx}};
        auto out = pd::convert_logical_cpu_layout<CpuOut>(in);
        CHECK(out.size() == in.size());
        for (size_t i = 0; i < in.size() && i < out.size(); ++i) {
            check(out[i].cpu == in[i].cpu, "boundary cpu");
            check(out[i].core == in[i].core, "boundary core");
        }
    }
    {   // the input is not modified, a reversed input gives a reversed output
        std::vector<CpuIn> in{{3, 1}, {2, 1}, {1, 0}, {0, 0}};
        const auto copy = in;
        auto out = pd::convert_logical_cpu_layout<CpuOut>(in);
        for (size_t i = 0; i < in.size(); ++i) check(in[i].cpu == copy[i].cpu && in[i].core == copy[i].core, "input untouched");
        CHECK(out[0].cpu == 3 && out[3].cpu == 0);
    }
}

static void test_hadamard_lazy() {
    g_q_calls = g_dev_calls = 0;
    const float signs[4] = {1.f, -1.f, 1.f, -1.f};
    auto gq = []() -> sycl::queue& { return never_queue(); };
    auto gd = []() -> int& { return never_dev(); };
    CHECK(iq::hadamard_device_signs_lazy(gq, gd, nullptr, 256) == nullptr);
    CHECK(iq::hadamard_device_signs_lazy(gq, gd, nullptr, 0) == nullptr);
    CHECK(iq::hadamard_device_signs_lazy(gq, gd, nullptr, -1) == nullptr);
    CHECK(iq::hadamard_device_signs_lazy(gq, gd, nullptr, 1) == nullptr);
    CHECK(g_q_calls == 0 && g_dev_calls == 0);
    const int widths[] = {0, -1, -256, -1000000, INT32_MIN};
    for (int w : widths) {
        check(iq::hadamard_device_signs_lazy(gq, gd, signs, w) == nullptr, "width<=0 -> nullptr");
        check(g_q_calls == 0, "width<=0 no get_q");
        check(g_dev_calls == 0, "width<=0 no get_dev");
    }
    for (int w : widths) {
        check(iq::hadamard_device_signs_lazy(gq, gd, nullptr, w) == nullptr, "null host & width<=0");
    }
    CHECK(g_q_calls == 0 && g_dev_calls == 0);
}

static void test_native_expert_grouped_lazy() {
    g_q_calls = 0;
    auto gq = []() -> sycl::queue& { return never_queue(); };
    FakeLay L;
    FakeHooks H;
    const int64_t vals[] = {0, -1, -64, INT64_MIN};
    const int64_t pos[] = {1, 8, 4096};
    int n = 0;
    for (int64_t cg : vals)
        for (int64_t ce : vals) {   // both non-positive
            iq::native_expert_grouped_lazy(gq, nullptr, L, nullptr, nullptr, nullptr, nullptr, nullptr, cg, ce, nullptr, nullptr,
                                           nullptr, 0, 0.f, H);
            ++n;
        }
    for (int64_t cg : vals)
        for (int64_t ce : pos) {    // groups non-positive, entries positive
            iq::native_expert_grouped_lazy(gq, nullptr, L, nullptr, nullptr, nullptr, nullptr, nullptr, cg, ce, nullptr, nullptr,
                                           nullptr, 0, 0.f, H);
            ++n;
        }
    for (int64_t cg : pos)
        for (int64_t ce : vals) {   // groups positive, entries non-positive
            iq::native_expert_grouped_lazy(gq, nullptr, L, nullptr, nullptr, nullptr, nullptr, nullptr, cg, ce, nullptr, nullptr,
                                           nullptr, 0, 0.f, H);
            ++n;
        }
    check(n == 16 + 12 + 12, "native_expert_grouped_lazy combos run");
    check(g_q_calls == 0, "native_expert_grouped_lazy: get_q never called");
    L.had_block = 128;   // even a Hadamard-folded layout returns before any check when there is no work
    iq::native_expert_grouped_lazy(gq, nullptr, L, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, nullptr, nullptr, nullptr, 0,
                                   0.f, H);
    CHECK(g_q_calls == 0);
}

template <class F>
static void expect_dq1_false(F&& gq, int t, int dt, int64_t n_ff, int64_t n_embd, const char* what) {
    const int before = g_q_calls;
    const bool r = eg::dequant_expert_f16_lazy(gq, t, nullptr, nullptr, n_ff, n_embd, nullptr, dt, nullptr, nullptr, 0);
    check(!r, what);
    check(g_q_calls == before, what);
}

static void test_dequant_expert_lazy() {
    g_q_calls = 0;
    auto gq = []() -> sycl::queue& { return never_queue(); };
    const int gu_ok = 18, d_ok = 20;   // IQ3_XXS gate/up, IQ4_NL down: the supported pair
    CHECK(own::pf::supported(gu_ok, d_ok));
    // unsupported type pairs
    const int bad_gu[] = {0, 1, 2, 16, 19, 20, 24, 30, 42, -1, 255};
    for (int t : bad_gu) expect_dq1_false(gq, t, d_ok, 512, 2048, "unsupported gu type");
    const int bad_d[] = {0, 18, 21, 22, 23, 30, 41, -1, 255};
    for (int d : bad_d) expect_dq1_false(gq, gu_ok, d, 512, 2048, "unsupported d type");
    expect_dq1_false(gq, 0, 0, 512, 2048, "both unsupported");
    // unaligned n_embd (% 256)
    const int64_t bad_embd[] = {1, 255, 257, 2047, 2049, 4095, -1, -255};
    for (int64_t e : bad_embd) expect_dq1_false(gq, gu_ok, d_ok, 512, e, "n_embd % 256 != 0");
    // unaligned n_ff (% 64)
    const int64_t bad_ff[] = {1, 63, 65, 511, 513, 1000, -1, -63};
    for (int64_t f : bad_ff) expect_dq1_false(gq, gu_ok, d_ok, f, 2048, "n_ff % 64 != 0");
    // every supported type pair combined with an unaligned dimension
    const int gus[] = {18, 21, 22, 23};
    const int ds[] = {20, 42};
    for (int g : gus)
        for (int d : ds) {
            check(own::pf::supported(g, d), "supported pair");
            expect_dq1_false(gq, g, d, 512, 2049, "pair + bad n_embd");
            expect_dq1_false(gq, g, d, 513, 2048, "pair + bad n_ff");
        }
    CHECK(g_q_calls == 0);
}

template <class F>
static void expect_dqg_false(F&& gq, int gu, int d, int n, int64_t n_ff, int64_t n_embd, int variant, const char* what) {
    const int before = g_q_calls;
    const bool r = eg::dequant_experts_f16_group_lazy(gq, gu, d, n, nullptr, 0, 0, n_ff, n_embd, nullptr, nullptr, variant);
    check(!r, what);
    check(g_q_calls == before, what);
}

static void test_dequant_group_lazy() {
    g_q_calls = 0;
    auto gq = []() -> sycl::queue& { return never_queue(); };
    const int kmax = own::pf::detail::kMaxGroupExperts;
    CHECK(kmax == 16);
    expect_dqg_false(gq, 0, 20, 4, 512, 2048, 0, "unsupported gu");
    expect_dqg_false(gq, 18, 0, 4, 512, 2048, 0, "unsupported d");
    expect_dqg_false(gq, 20, 18, 4, 512, 2048, 1, "swapped types");
    expect_dqg_false(gq, -1, -1, 4, 512, 2048, 0, "negative types");
    expect_dqg_false(gq, 18, 20, 4, 512, 2047, 0, "n_embd unaligned");
    expect_dqg_false(gq, 18, 20, 4, 512, 255, 1, "n_embd 255");
    expect_dqg_false(gq, 18, 20, 4, 511, 2048, 0, "n_ff unaligned");
    expect_dqg_false(gq, 18, 20, 4, 65, 2048, 1, "n_ff 65");
    const int ns[] = {0, -1, -100, kmax + 1, kmax + 2, 1000, INT32_MAX, INT32_MIN};
    for (int n : ns) {
        expect_dqg_false(gq, 18, 20, n, 512, 2048, 0, "n out of 1..kMax (variant 0)");
        expect_dqg_false(gq, 18, 20, n, 512, 2048, 1, "n out of 1..kMax (variant 1)");
    }
    const int vs[] = {-1, -2, 2, 3, 5, 100, INT32_MIN, INT32_MAX};
    for (int v : vs) {
        for (int n : {1, 2, kmax / 2, kmax}) expect_dqg_false(gq, 18, 20, n, 512, 2048, v, "variant out of 0..1");
    }
    for (int g : {18, 21, 22, 23})
        for (int d : {20, 42}) {
            expect_dqg_false(gq, g, d, 0, 512, 2048, 0, "pair n<1");
            expect_dqg_false(gq, g, d, kmax + 1, 512, 2048, 1, "pair n>max");
            expect_dqg_false(gq, g, d, 2, 512, 2048, 2, "pair variant 2");
            expect_dqg_false(gq, g, d, 2, 512, 2048, -1, "pair variant -1");
        }
    CHECK(g_q_calls == 0);
}

static void test_expert_glue_helpers() {
    // env_mode_default1
    const char* kVar = "ARCHI_M21_TEST_MODE_VAR";
    set_env(kVar, nullptr);
    CHECK(eg::env_mode_default1(kVar) == 1);
    set_env(kVar, "0");
    CHECK(eg::env_mode_default1(kVar) == 0);
    set_env(kVar, "1");
    CHECK(eg::env_mode_default1(kVar) == 1);
    set_env(kVar, "8");
    CHECK(eg::env_mode_default1(kVar) == 8);
    set_env(kVar, "-3");
    CHECK(eg::env_mode_default1(kVar) == -3);
    set_env(kVar, "abc");
    CHECK(eg::env_mode_default1(kVar) == 0);   // strtol of non-numeric text
    set_env(kVar, nullptr);
    CHECK(eg::env_mode_default1(kVar) == 1);

    // down_variant
    const char* kDv = "ARCHI_EXPERT_OWN_DOWN_VAR";
    const char* kDvLegacy = "STRATA_EXPERT_OWN_DOWN_VAR";
    set_env(kDv, nullptr);
    set_env(kDvLegacy, nullptr);
    const int kv = archi_own::exd_b70::kVariants;
    CHECK(kv >= 2);
    for (int v = 0; v < kv; ++v) check(eg::down_variant(v, -1) == v, "explicit variant kept");
    CHECK(eg::down_variant(kv, -1) == 0);
    CHECK(eg::down_variant(kv + 10, 0) == 0);
    CHECK(eg::down_variant(-1, -1) == 0);            // no override, no env
    CHECK(eg::down_variant(-1, 1) == 1);             // override used
    CHECK(eg::down_variant(-5, kv - 1) == kv - 1);   // any v < 0 takes the override
    CHECK(eg::down_variant(-1, kv) == 0);            // override out of range
    CHECK(eg::down_variant(2, 1) == (2 < kv ? 2 : 0));   // explicit wins over override
    set_env(kDv, "1");
    CHECK(eg::down_variant(-1, -1) == 1);            // env used when override < 0
    CHECK(eg::down_variant(-1, 0) == 0);             // override beats env
    CHECK(eg::down_variant(0, -1) == 0);             // explicit beats env
    set_env(kDv, "99");
    CHECK(eg::down_variant(-1, -1) == 0);            // invalid env -> 0
    set_env(kDv, "-4");
    CHECK(eg::down_variant(-1, -1) == 0);
    set_env(kDv, "");
    CHECK(eg::down_variant(-1, -1) == 0);
    set_env(kDv, nullptr);
    // v1.2.0: hidden legacy STRATA_* fallback, and ARCHI_* precedence
    set_env(kDvLegacy, "1");
    CHECK(eg::down_variant(-1, -1) == 1);            // legacy used when canonical unset
    set_env(kDv, "0");
    CHECK(eg::down_variant(-1, -1) == 0);            // ARCHI_*=0 beats STRATA_*=1
    set_env(kDv, nullptr);
    set_env(kDvLegacy, nullptr);

    // shape_of / own_parts
    FakeLay L;
    L.gu_type = 18; L.up_type = -1; L.d_type = 20;
    L.n_embd = 2048; L.n_ff = 512;
    L.gu_row = (size_t) (2048 / 256) * 98;   // IQ3_XXS: 98 bytes per 256
    L.up_off = (size_t) L.n_ff * L.gu_row;
    L.d_row = 4 * 64;
    L.down_off = 2 * L.up_off;
    archi_own::ExpertShape s;
    CHECK(eg::shape_of(L, s));
    CHECK(s.n_embd == 2048 && s.n_ff == 512);
    CHECK(s.gu_row == L.gu_row && s.up_off == L.up_off && s.down_off == L.down_off && s.down_row == L.d_row);
    {
        FakeLay H = L; H.had_block = 128;
        archi_own::ExpertShape t; t.n_embd = -7;
        CHECK(!eg::shape_of(H, t));
        CHECK(t.n_embd == -7);   // not touched on refusal
        CHECK(eg::own_parts(H) == 0);
    }
    {
        FakeLay M = L; M.up_type = 21;   // mixed gate/up
        archi_own::ExpertShape t;
        CHECK(!eg::shape_of(M, t));
        CHECK(eg::own_parts(M) == 0);
        M.up_type = L.gu_type;           // same type: accepted
        CHECK(eg::shape_of(M, t));
        M.up_type = 0;
        CHECK(!eg::shape_of(M, t));
    }
    {
        FakeLay Z = L; Z.had_block = 1;
        archi_own::ExpertShape t;
        CHECK(!eg::shape_of(Z, t));
        Z.had_block = 0;
        CHECK(eg::shape_of(Z, t));
        Z.had_block = -1;                // only > 0 counts as folded
        CHECK(eg::shape_of(Z, t));
    }
    {
        const int p = eg::own_parts(L);
        CHECK(p >= 0 && p <= 3);
        CHECK(((p & 1) != 0) == archi_own::expert_gate_up_has(L.gu_type, s));
        CHECK(((p & 2) != 0) == archi_own::expert_down_b70_has(L.d_type, s));
        FakeLay B = L; B.gu_type = 0; B.d_type = 0;
        CHECK(eg::own_parts(B) == 0);
        FakeLay E = L; E.n_embd = 2049;
        CHECK((eg::own_parts(E) & 1) == 0);    // unaligned n_embd: gate/up refused
        E.n_ff = 513;
        CHECK(eg::own_parts(E) == 0);          // unaligned n_embd & n_ff: neither half
        FakeLay D = L; D.d_type = 30;    // BF16 down: gate/up only
        CHECK((eg::own_parts(D) & 2) == 0);
    }
    // pf_variant stays inside 0..kVariants-1
    CHECK(eg::pf_variant() >= 0 && eg::pf_variant() < own::pf::kVariants);
}

int main() {
    test_dispatch_diag_pool();
    test_convert_layout();
    test_hadamard_lazy();
    test_native_expert_grouped_lazy();
    test_dequant_expert_lazy();
    test_dequant_group_lazy();
    test_expert_glue_helpers();
    std::printf("m21_phase21_own_test: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
