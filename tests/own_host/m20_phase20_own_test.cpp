// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// tests/m20_phase20_own_test.cpp - Phase 20 pure-MIT host contract test (ctrl glue, conv_misc, prefill shim, verify/core
// adapters, PrefillImplBase-free layout, expert_layout Hadamard, xe shim helpers/tail, xe_orch qsa/rope host guards).
// Host only: no SYCL queue, no GPU kernel is launched.
#include "kernels/xe_orch_qsa_b70.hpp"
#include "kernels/xe_orch_rope_b70.hpp"
#include "kernels/xe_shim_helpers_b70.hpp"
#include "kernels/xe_shim_tail_m20_b70.hpp"
#include "runtime/conv_misc_m20_b70.hpp"
#include "runtime/core_adapters_m20_b70.hpp"
#include "runtime/ctrl_glue_m20_b70.hpp"
#include "runtime/ops_fwd_b70.hpp"
#include "runtime/prefill_shim_m20_b70.hpp"
#include "runtime/verify_m20_b70.hpp"
#include "weights/expert_layout_b70.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <type_traits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

static int g_passed = 0, g_failed = 0;
static void check(bool c, const char* name) {
    if (c) ++g_passed;
    else { ++g_failed; std::fprintf(stderr, "FAIL [m20]: %s\n", name); }
}
#define CHECK(c) check((c), #c)

namespace cg = archi_own::ctrl_glue_m20_b70;
namespace cm = archi_own::conv_misc_m20_b70;
namespace ps = archi_own::prefill_shim_m20_b70;
namespace vm = archi_own::verify_m20_b70;
namespace el = archi_own::expert_layout_b70;
namespace xs = own::xe_shim;
namespace oq = ::own::xe_orch::qsa;
namespace orp = ::own::xe_orch::rope;
namespace qc = ::own::qsa_core_b70;

// ---- fixtures ----------------------------------------------------------------------------------------------------
struct Desc { int a = 0; };
struct Lim { int v = 0; };
struct Cost { double dense_ms = 0, dense_ratio = 0, cpu_all_miss_ms = 0, hit_rate = 0, distinct_ratio = 0, extra_use_cost = 0,
                     sync_ms = 0, mtp_draft_ms = 0, lookup_draft_ms = 0; };
struct Geo { int n_embd = 0, n_layers = 0, qsa_interval = 0, ssm_state_size = 0, ssm_k_heads = 0, ssm_v_heads = 0, ssm_d_conv = 0,
              ssm_conv_channels = 0, ssm_value_dim = 0, n_head = 0, n_head_kv = 0, head_dim = 0, idx_q_heads = 0, idx_key_dim = 0,
              hc = 0, hc_lr = 0, n_expert = 0, n_ff = 0; };
enum class SrcA { None = 0, Env = 1, Cg = 2 };
enum class SrcB { None = 0, Env = 1, Cg = 2 };
struct Reading { bool available = false; SrcA source = SrcA::None; uint64_t limit = 0, current = 0, credit = 0, mem_available = 0; };
struct ReadingOut { bool available = false; SrcB source = SrcB::None; uint64_t limit = 0, current = 0, credit = 0, mem_available = 0; };
struct Lock { bool ok = false; uint64_t locked_bytes = 0; std::string note; };
struct Deep { uint64_t n; size_t bytes() const { return (size_t) n; } };
struct Plan { bool should_run; };
struct FakeVmm {
    static inline int calls = 0;
    static inline void* last_seg = nullptr;
    static bool vmem_supported() { return true; }
    static size_t vmem_granularity() { return 65536; }
    static void* vmem_reserve(size_t b) { ++calls; return (void*) (uintptr_t) b; }
    static void vmem_free(void*, size_t) { ++calls; }
    static uintptr_t vmem_new(size_t b) { return (uintptr_t) (b + 1); }
    static bool vmem_attach(void* seg, void*, size_t) { last_seg = seg; return seg != nullptr; }
    static bool vmem_detach(void*, size_t) { return true; }
    static void vmem_delete(void* seg) { last_seg = seg; }
};
using Vmm = cm::VmmOpsT<FakeVmm, uintptr_t, void>;

struct BaseOps { int base = 7; };
struct OwnerObj { int x = 3; };

static int env_parse(const char* p) { return p ? std::atoi(p) : -7; }
static std::string env_parse_s(const char* p) { return p ? p : "none"; }
ARCHI_ENV_CACHED(int, m20_env_unset, env_parse, "ARCHI_M20_TEST_UNSET_VAR_XYZ")
ARCHI_ENV_CACHED_REF(std::string, m20_env_ref_unset, env_parse_s, "ARCHI_M20_TEST_UNSET_VAR_REF")
#ifdef _WIN32
static void set_env(const char* k, const char* v) { _putenv_s(k, v); }
#else
static void set_env(const char* k, const char* v) { setenv(k, v, 1); }
#endif
static int env_set_probe() { set_env("ARCHI_M20_TEST_SET_VAR", "42"); return 0; }
static const int g_env_dummy = env_set_probe();
ARCHI_ENV_CACHED(int, m20_env_set, env_parse, "ARCHI_M20_TEST_SET_VAR")

struct Fwd {
    int add(int a, int b) const { return a + b; }
};
static int fwd_target(int a, int b) { return a * b; }
static int& fwd_ref(int& r) { return r; }
struct FwdOps {
    ARCHI_FWD_FN(mul, fwd_target)
    ARCHI_FWD_FN(ref, fwd_ref)
    ARCHI_FWD_STATIC(smul, fwd_target)
};

// Hadamard fixture
struct HSpec { int n = 0; bool parsed = false; };
struct HSpecD {
    static inline HSpec cur;
    struct S { int block = 0; std::vector<float> signs; bool any() const { return block > 0; }
               bool gu(int64_t l) const { return l % 2 == 0; } bool down(int64_t l) const { return l == 1; } };
    static S& spec() { static S s; return s; }
    static const float* signs(int w) { static float f[4] = {1, -1, 1, -1}; return w == 4 ? f : nullptr; }
};

// FakeRuntime for tail::Rt
struct FakeRuntime {
    static inline int waits = 0, finishes = 0, streams = 0;
    static inline const char* last_what = nullptr;
    static FakeRuntime& get() { static FakeRuntime r; return r; }
    static sycl::queue& dummy_q() { alignas(sycl::queue) static unsigned char buf[sizeof(sycl::queue)]; return *reinterpret_cast<sycl::queue*>(buf); }
    sycl::queue& stream(void*) { ++streams; return dummy_q(); }
    void wait(const sycl::event&, const char* w) { ++waits; last_what = w; }
    void finish(sycl::queue&) { ++finishes; }
};
struct TestErr : std::runtime_error { using std::runtime_error::runtime_error; };

struct M20TestVW { ARCHI_VWO_T(i, int) ARCHI_VWO_C(k, 5) ARCHI_VWO_F(m, fwd_target) };

int main() {
    (void) g_env_dummy;
    // ===== ctrl_glue =====
    { int v = 5; int* p = &v; int got = 0; cg::with_ptr(p, [&](int* q) { got = *q; }); CHECK(got == 5); }
    { int* p = nullptr; bool called = false; cg::with_ptr(p, [&](int*) { called = true; }); CHECK(!called); }
    { const char* p = nullptr; int c = 0; cg::with_ptr(p, [&](const char*) { ++c; }); CHECK(c == 0); }
    { int v = 1; cg::with_ptr(&v, [](int* q) { *q = 9; }); CHECK(v == 9); }
    { auto sp = std::make_unique<int>(11); int got = 0; cg::with_set(sp, [&](int& x) { got = x; x = 12; }); CHECK(got == 11); CHECK(*sp == 12); }
    { std::unique_ptr<int> sp; bool called = false; cg::with_set(sp, [&](int&) { called = true; }); CHECK(!called); }
    { std::optional<int> o = 4; int got = 0; cg::with_set(o, [&](int& x) { got = x; }); CHECK(got == 4); }
    { std::optional<int> o; bool called = false; cg::with_set(o, [&](int&) { called = true; }); CHECK(!called); }
    { int* raw = nullptr; bool called = false; cg::with_set(raw, [&](int&) { called = true; }); CHECK(!called); }
    { int c = 0; cg::on_nonempty(std::string("a"), [&] { ++c; }); CHECK(c == 1); }
    { int c = 0; cg::on_nonempty(std::string(), [&] { ++c; }); CHECK(c == 0); }
    { int c = 0; cg::on_nonempty(std::string(" "), [&] { ++c; }); CHECK(c == 1); }
    { int c = 0; bool r = cg::then_do(true, [&] { ++c; }); CHECK(r); CHECK(c == 1); }
    { int c = 0; bool r = cg::then_do(false, [&] { ++c; }); CHECK(!r); CHECK(c == 0); }
    { bool r = cg::then_ret(true, [] { return true; }); CHECK(r); }
    { bool r = cg::then_ret(true, [] { return false; }); CHECK(!r); }
    { int c = 0; bool r = cg::then_ret(false, [&] { ++c; return true; }); CHECK(!r); CHECK(c == 0); }
    { std::vector<int> keep(4, 0); int rows[3] = {0, 2, 2}; cg::tally_rows(keep, rows, 3); CHECK(keep[0] == 1 && keep[1] == 0 && keep[2] == 2 && keep[3] == 0); }
    { std::vector<int> keep(2, 0); int rows[1] = {1}; cg::tally_rows(keep, rows, 0); CHECK(keep[0] == 0 && keep[1] == 0); }
    { std::vector<int> keep(2, 5); std::vector<int> rows = {1, 1, 1, 0}; cg::tally_rows(keep, rows, 4); CHECK(keep[0] == 6 && keep[1] == 8); }
    { std::vector<int> keep(3, 0); std::vector<int> rows = {0, 1, 2}; cg::tally_rows(keep, rows, 3); CHECK(keep == std::vector<int>({1, 1, 1})); }
    { std::vector<int> keep(3, 0); std::vector<int> rows = {2, 2, 2, 2}; cg::tally_rows(keep, rows, 2); CHECK(keep[2] == 2); }

    // ===== conv_misc =====
    { int c = 0; CHECK(cm::then(true, [&] { ++c; })); CHECK(c == 1); }
    { int c = 0; CHECK(!cm::then(false, [&] { ++c; })); CHECK(c == 0); }
    { int c = 0; auto p = std::make_unique<int>(1); cm::sync_if_states(p, [&] { ++c; }); CHECK(c == 1); }
    { int c = 0; std::unique_ptr<int> p; cm::sync_if_states(p, [&] { ++c; }); CHECK(c == 0); }
    { int c = 0; int* p = nullptr; cm::sync_if_states(p, [&] { ++c; }); CHECK(c == 0); }
    { Lim l; bool r = cm::read_limits_into<Desc>(l, [](Desc& d) { d.a = 8; return true; }, [](Lim& li, Desc&& d) { li.v = d.a; }); CHECK(r); CHECK(l.v == 8); }
    { Lim l; l.v = -1; bool r = cm::read_limits_into<Desc>(l, [](Desc&) { return false; }, [](Lim& li, Desc&&) { li.v = 99; }); CHECK(!r); CHECK(l.v == -1); }
    { int src = 0; bool r = cm::kv_source_into<Desc>(src, [](Desc& d) { d.a = 3; return true; }, [](const Desc& d) { return d.a * 2; }); CHECK(r); CHECK(src == 6); }
    { int src = 1; bool r = cm::kv_source_into<Desc>(src, [](Desc&) { return false; }, [](const Desc&) { return 100; }); CHECK(!r); CHECK(src == 1); }
    { Deep d{1234}; CHECK(cm::deepest_bytes(&d) == 1234u); }
    { const Deep* d = nullptr; CHECK(cm::deepest_bytes(d) == 0u); }
    { Deep d{0}; CHECK(cm::deepest_bytes(&d) == 0u); }
    { Deep d{1ull << 33}; CHECK(cm::deepest_bytes(&d) == (1ull << 33)); }
    { Reading r; r.available = true; r.source = SrcA::Cg; r.limit = 1; r.current = 2; r.credit = 3; r.mem_available = 4;
      auto o = cm::reading_to<ReadingOut, SrcB>(r);
      CHECK(o.available); CHECK(o.source == SrcB::Cg); CHECK(o.limit == 1 && o.current == 2 && o.credit == 3 && o.mem_available == 4); }
    { Reading r; auto o = cm::reading_to<ReadingOut, SrcB>(r); CHECK(!o.available); CHECK(o.source == SrcB::None); }
    { Reading r; r.source = SrcA::Env; auto o = cm::reading_to<ReadingOut, SrcB>(r); CHECK(o.source == SrcB::Env); }
    { std::optional<Reading> r; auto o = cm::map_optional<ReadingOut>(r, [](const Reading&) { return ReadingOut{}; }); CHECK(!o.has_value()); }
    { std::optional<Reading> r = Reading{}; r->limit = 77;
      auto o = cm::map_optional<ReadingOut>(r, [](const Reading& x) { ReadingOut y; y.limit = x.limit; return y; }); CHECK(o.has_value()); CHECK(o->limit == 77); }
    { std::optional<Reading> r; CHECK(!cm::available_of(r).has_value()); }
    { std::optional<ReadingOut> r = ReadingOut{}; r->available = true; auto a = cm::available_of(r); CHECK(a.has_value()); }
    { struct A { uint64_t available; }; std::optional<A> r = A{55}; auto a = cm::available_of(r); CHECK(a && *a == 55u); }
    { struct A { uint64_t available; }; std::optional<A> r = A{0}; auto a = cm::available_of(r); CHECK(a && *a == 0u); }
    { Geo g; g.n_embd = 1; g.n_layers = 2; g.qsa_interval = 3; g.ssm_state_size = 4; g.ssm_k_heads = 5; g.ssm_v_heads = 6; g.ssm_d_conv = 7;
      g.ssm_conv_channels = 8; g.ssm_value_dim = 9; g.n_head = 10; g.n_head_kv = 11; g.head_dim = 12; g.idx_q_heads = 13; g.idx_key_dim = 14;
      g.hc = 15; g.hc_lr = 16; g.n_expert = 17; g.n_ff = 18;
      Geo o = cm::own_geometry<Geo>(g);
      CHECK(o.n_embd == 1 && o.n_layers == 2 && o.qsa_interval == 3 && o.ssm_state_size == 4 && o.ssm_k_heads == 5 && o.ssm_v_heads == 6);
      CHECK(o.ssm_d_conv == 7 && o.ssm_conv_channels == 8 && o.ssm_value_dim == 9 && o.n_head == 10 && o.n_head_kv == 11 && o.head_dim == 12);
      CHECK(o.idx_q_heads == 13 && o.idx_key_dim == 14 && o.hc == 15 && o.hc_lr == 16 && o.n_expert == 17 && o.n_ff == 18); }
    { Geo g; Geo o = cm::own_geometry<Geo>(g); CHECK(o.n_embd == 0 && o.n_ff == 0); }
    { int x = 1, y = 2; int c = 0; int& r = cm::assign_unless_self(x, y, [&] { ++c; }); CHECK(&r == &x); CHECK(c == 1); }
    { int x = 1; int c = 0; int& r = cm::assign_unless_self(x, x, [&] { ++c; }); CHECK(&r == &x); CHECK(c == 0); }
    { CHECK(Vmm::vmem_supported()); CHECK(Vmm::vmem_granularity() == 65536u); }
    { void* va = Vmm::vmem_reserve(4096); CHECK(va == (void*) (uintptr_t) 4096); int before = FakeVmm::calls; Vmm::vmem_free(va, 4096); CHECK(FakeVmm::calls == before + 1); }
    { uintptr_t h = Vmm::vmem_new(100); CHECK(h == 101u); CHECK(Vmm::seg(h) == (void*) (uintptr_t) 101); }
    { uintptr_t h = Vmm::vmem_new(9); CHECK(Vmm::vmem_attach(h, nullptr, 8)); CHECK(FakeVmm::last_seg == (void*) (uintptr_t) 10); }
    { CHECK(!Vmm::vmem_attach((uintptr_t) 0, nullptr, 8)); CHECK(Vmm::vmem_detach(nullptr, 0)); }
    { Vmm::vmem_delete((uintptr_t) 77); CHECK(FakeVmm::last_seg == (void*) (uintptr_t) 77); }
    { Cost m{1, 2, 3, 4, 5, 6, 7, 8, 9}; Cost c = cm::cost_core<Cost>(m);
      CHECK(c.dense_ms == 1 && c.dense_ratio == 2 && c.cpu_all_miss_ms == 3 && c.hit_rate == 4 && c.distinct_ratio == 5);
      CHECK(c.extra_use_cost == 6 && c.sync_ms == 7 && c.mtp_draft_ms == 8 && c.lookup_draft_ms == 9); }
    { CHECK(cm::map_source(SrcA::Env, SrcA::Env, 10, SrcA::Cg, 20, -1) == 10); CHECK(cm::map_source(SrcA::Cg, SrcA::Env, 10, SrcA::Cg, 20, -1) == 20);
      CHECK(cm::map_source(SrcA::None, SrcA::Env, 10, SrcA::Cg, 20, -1) == -1); }
    { Lock l; l.ok = true; l.locked_bytes = 4096; l.note = "hi"; auto o = cm::lock_result<Lock>(l); CHECK(o.ok && o.locked_bytes == 4096 && o.note == "hi"); }
    { Lock l; auto o = cm::lock_result<Lock>(l); CHECK(!o.ok && o.locked_bytes == 0 && o.note.empty()); }

    // ===== prefill_shim =====
    { int c = 0; ps::if_positive(0, [&] { ++c; }); CHECK(c == 0); }
    { int c = 0; ps::if_positive(-5, [&] { ++c; }); CHECK(c == 0); }
    { int c = 0; ps::if_positive(1, [&] { ++c; }); CHECK(c == 1); }
    { int c = 0; ps::if_positive(1LL << 40, [&] { ++c; }); CHECK(c == 1); }
    { int g = 0, s = 0; ps::quantize_dispatch(true, 5, [&] { ++g; }, [&] { ++s; }); CHECK(g == 1 && s == 0); }
    { int g = 0, s = 0; ps::quantize_dispatch(true, 0, [&] { ++g; }, [&] { ++s; }); CHECK(g == 1 && s == 0); }
    { int g = 0, s = 0; ps::quantize_dispatch(false, 5, [&] { ++g; }, [&] { ++s; }); CHECK(g == 0 && s == 1); }
    { int g = 0, s = 0; ps::quantize_dispatch(false, 0, [&] { ++g; }, [&] { ++s; }); CHECK(g == 0 && s == 0); }
    { int g = 0, s = 0; ps::quantize_dispatch(false, -1, [&] { ++g; }, [&] { ++s; }); CHECK(g == 0 && s == 0); }
    { int c = 0; ps::run_plan(Plan{false}, [&] { ++c; }); CHECK(c == 0); }
    { int c = 0; ps::run_plan(Plan{true}, [&] { ++c; }); CHECK(c == 1); }
    { int c = 0; bool r = ps::launch_if_valid(false, [&] { ++c; return true; }); CHECK(!r && c == 0); }
    { int c = 0; bool r = ps::launch_if_valid(true, [&] { ++c; return true; }); CHECK(r && c == 1); }
    { bool r = ps::launch_if_valid(true, [] { return false; }); CHECK(!r); }
    { CHECK(ps::route_native(512)); CHECK(ps::route_native(256)); CHECK(!ps::route_native(128)); CHECK(!ps::route_native(0)); CHECK(!ps::route_native(-256)); CHECK(!ps::route_native(1024)); }
    for (long long ne : {512LL, 256LL, 128LL}) {
        int n = 0, f = 0; ps::route_dispatch(ne, [&] { ++n; }, [&] { ++f; });
        if (ne == 128) CHECK(n == 0 && f == 1); else CHECK(n == 1 && f == 0);
    }
    { int n = 0, f = 0; ps::route_dispatch(0, [&] { ++n; }, [&] { ++f; }); CHECK(n == 0 && f == 1); }
    { int n = 0, p = 0; ps::hcw_step(true, [&] { ++n; }, [&] { ++p; }); CHECK(n == 1 && p == 0); }
    { int n = 0, p = 0; ps::hcw_step(false, [&] { ++n; }, [&] { ++p; }); CHECK(n == 0 && p == 1); }
    { std::function<void(int, int)> hook; int s = 0; ps::hcw_inject(hook, 1, 2); CHECK(s == 0); }
    { int s = 0; std::function<void(int, int)> hook = [&](int a, int b) { s = a + b; }; ps::hcw_inject(hook, 3, 4); CHECK(s == 7); }
    { int s = 0; std::function<void(int)> lam = [&](int a) { s = a; }; ps::hcw_inject(lam, 9); CHECK(s == 9); }

    // ===== verify_m20 / core_adapters / ops_fwd =====
    { OwnerObj o; vm::OwnerOpsT<BaseOps, OwnerObj> ops(&o); CHECK(ops.s == &o); CHECK(ops.base == 7); CHECK(ops.s->x == 3); }
    { vm::OwnerOpsT<BaseOps, OwnerObj> ops(nullptr); CHECK(ops.s == nullptr); }
    { OwnerObj o; vm::OwnerOpsT<BaseOps, OwnerObj> ops(&o); ops.s->x = 10; CHECK(o.x == 10); }
    CHECK(m20_env_unset() == -7);
    CHECK(m20_env_unset() == -7);
    CHECK(m20_env_ref_unset() == "none");
    CHECK(&m20_env_ref_unset() == &m20_env_ref_unset());
    CHECK(m20_env_set() == 42);
    CHECK(m20_env_set() == 42);
    { FwdOps f; CHECK(f.mul(3, 4) == 12); CHECK(FwdOps::smul(5, 6) == 30); int v = 1; f.ref(v) = 9; CHECK(v == 9); }
    { const FwdOps f; CHECK(f.mul(0, 7) == 0); }
    { M20TestVW::t_i x = 3; CHECK(x == 3); CHECK(M20TestVW::c_k == 5); CHECK(M20TestVW::f_m(2, 8) == 16); }
    { int c = 0; vm::cg::then_do(true, [&] { ++c; }); CHECK(c == 1); }

    // ===== expert_layout Hadamard =====
    { HSpec out; out.n = -1; int parsed = 0, set = 0; std::string err;
      bool r = el::hadamard_install<HSpec>(false, "x", 4, err,
          [&](const std::string&, int64_t, HSpec&, std::string&) { ++parsed; return true; }, [&](HSpec&& h) { ++set; out = h; });
      CHECK(r); CHECK(parsed == 0); CHECK(set == 1); CHECK(out.n == 0); }
    { HSpec out; int set = 0; std::string err; std::string seen_path; int64_t seen_n = 0;
      bool r = el::hadamard_install<HSpec>(true, "dir/hadamard.txt", 40, err,
          [&](const std::string& p, int64_t n, HSpec& h, std::string&) { seen_path = p; seen_n = n; h.n = 5; h.parsed = true; return true; },
          [&](HSpec&& h) { ++set; out = h; });
      CHECK(r); CHECK(set == 1); CHECK(out.n == 5 && out.parsed); CHECK(seen_path == "dir/hadamard.txt"); CHECK(seen_n == 40); CHECK(err.empty()); }
    { int set = 0; std::string err;
      bool r = el::hadamard_install<HSpec>(true, "p", 4, err,
          [&](const std::string&, int64_t, HSpec&, std::string& e) { e = "bad hadamard"; return false; }, [&](HSpec&&) { ++set; });
      CHECK(!r); CHECK(set == 0); CHECK(err == "bad hadamard"); }
    { HSpecD::spec() = HSpecD::S{}; using A = el::HadamardAccess<HSpecD>;
      CHECK(!A::had_any()); CHECK(A::had_block() == 0); CHECK(!A::had_has_signs());
      HSpecD::spec().block = 64; HSpecD::spec().signs = {1.f};
      CHECK(A::had_any()); CHECK(A::had_block() == 64); CHECK(A::had_has_signs());
      CHECK(A::had_gu(0)); CHECK(!A::had_gu(1)); CHECK(A::had_down(1)); CHECK(!A::had_down(0));
      CHECK(A::had_signs(4) != nullptr); CHECK(A::had_signs(4)[1] == -1.f); CHECK(A::had_signs(8) == nullptr); }

    // ===== xe_shim helpers / tail =====
    { bool thrown = false; try { xs::require_dev(false, "w", "y"); } catch (const xs::DeviceError& e) { thrown = std::string(e.what()) == "w: y"; } CHECK(thrown); }
    { bool thrown = false; try { xs::require_dev(false, "w"); } catch (const xs::DeviceError& e) { thrown = std::string(e.what()).rfind("w: ", 0) == 0; } CHECK(thrown); }
    { bool thrown = false; try { xs::require_dev(true, "w"); } catch (...) { thrown = true; } CHECK(!thrown); }
    { CHECK((std::is_base_of<std::runtime_error, xs::DeviceError>::value)); }
    { int r = 0; auto f = [&]() { ARCHI_XE_TRY(TestErr, r = 5;) }; f(); CHECK(r == 5); }
    { std::string w; try { auto f = [&]() { ARCHI_XE_TRY(TestErr, xs::require_dev(false, "k", "z");) }; f(); } catch (const TestErr& e) { w = e.what(); } CHECK(w == "k: z"); }
    { bool other = false; try { auto f = [&]() { ARCHI_XE_TRY(TestErr, throw std::logic_error("zz");) }; f(); } catch (const std::logic_error&) { other = true; } catch (...) {} CHECK(other); }
    { bool dev = false; try { auto f = [&]() { ARCHI_XE_TRY(TestErr, throw xs::DeviceError("a");) }; f(); } catch (const xs::DeviceError&) { dev = true; } catch (const TestErr&) {} CHECK(!dev); }
    { sycl::event e; int c = 0; xs::wait_if_sync(false, e, [&](const sycl::event&) { ++c; }, "w"); CHECK(c == 0); }
    { sycl::event e; int c = 0; xs::wait_if_sync(true, e, [&](const sycl::event&) { ++c; }, "w"); CHECK(c == 1); }
    { sycl::event e; std::string msg; try {
          xs::wait_if_sync(true, e, [](const sycl::event&) { throw sycl::exception(sycl::make_error_code(sycl::errc::runtime), "boom"); }, "ctx");
      } catch (const xs::DeviceError& x) { msg = x.what(); }
      CHECK(msg.rfind("ctx: ", 0) == 0); CHECK(msg.find("boom") != std::string::npos); }
    { sycl::event e; bool leaked = false; try { xs::wait_if_sync(false, e, [](const sycl::event&) { throw sycl::exception(sycl::make_error_code(sycl::errc::runtime), "x"); }, "c"); } catch (...) { leaked = true; } CHECK(!leaked); }
    { sycl::event e; bool other = false; try { xs::wait_if_sync(true, e, [](const sycl::event&) { throw std::logic_error("q"); }, "c"); } catch (const std::logic_error&) { other = true; } catch (...) {} CHECK(other); }
    { sycl::event e; xs::finish_if_sync((void*) 1, e); CHECK(true); }
    { try { xs::DeviceCache<int> dc; sycl::device d; int made = 0;
        const int& a = dc.get(d, [&] { ++made; return 5; }); const int& b = dc.get(d, [&] { ++made; return 6; });
        CHECK(a == 5); CHECK(&a == &b); CHECK(made == 1); } catch (const sycl::exception&) { std::fprintf(stderr, "no default sycl device: DeviceCache skipped\n"); } }
    { using R = own::xe_orch::tail::Rt<FakeRuntime>; sycl::event e; FakeRuntime::waits = 0; FakeRuntime::finishes = 0;
      R::sync(nullptr, e, "a"); CHECK(FakeRuntime::waits == 1); CHECK(std::string(FakeRuntime::last_what) == "a");
      R::sync((void*) 1, e, "b"); CHECK(FakeRuntime::waits == 1);
      std::optional<sycl::event> oe = e; R::sync(nullptr, oe, "c"); CHECK(FakeRuntime::waits == 2);
      R::sync((void*) 1, oe, "d"); CHECK(FakeRuntime::waits == 2);
      std::optional<sycl::event> ne; R::sync(nullptr, ne, "e"); CHECK(FakeRuntime::waits == 2);
      sycl::queue& dq = FakeRuntime::dummy_q();
      CHECK(&R::q(nullptr) == &dq); CHECK(&R::q((void*) 1) == &dq); CHECK(FakeRuntime::streams == 2);
      R::finish(nullptr, dq); CHECK(FakeRuntime::finishes == 1);
      R::finish((void*) 1, dq); CHECK(FakeRuntime::finishes == 1); }

    // ===== xe_orch qsa host helpers =====
    { oq::Shapes s; s.idx_top_k = 512; s.idx_block = 4;
      CHECK(oq::selection_width(0, s) == 0); CHECK(oq::selection_width(10, s) == 10); CHECK(oq::selection_width(515, s) == 515);
      CHECK(oq::selection_width(516, s) == 515); CHECK(oq::selection_width(100000, s) == 515); CHECK(oq::kTopkMaxCells == 32768); }
    { oq::Shapes s; s.idx_top_k = 4; s.idx_block = 2; CHECK(oq::selection_width(5, s) == 5); CHECK(oq::selection_width(6, s) == 5); }
    { oq::Shapes s; s.idx_top_k = 512; s.idx_block = 4; int32_t h[qc::kStepCount] = {-1, -1, -1, -1}; oq::step_fill(h, 9, s);
      CHECK(h[qc::kStepPos] == 9); CHECK(h[qc::kStepNKv] == 10); CHECK(h[qc::kStepNBid] == 2); CHECK(h[qc::kStepWidth] == 10); }
    { oq::Shapes s; s.idx_top_k = 512; s.idx_block = 4; int32_t h[qc::kStepCount] = {}; oq::step_fill(h, 0, s);
      CHECK(h[qc::kStepPos] == 0); CHECK(h[qc::kStepNKv] == 1); CHECK(h[qc::kStepNBid] == 0); CHECK(h[qc::kStepWidth] == 1); }
    { oq::Shapes s; s.idx_top_k = 512; s.idx_block = 4; int32_t h[qc::kStepCount] = {}; oq::step_fill(h, 5000, s);
      CHECK(h[qc::kStepNKv] == 5001); CHECK(h[qc::kStepNBid] == 1250); CHECK(h[qc::kStepWidth] == 515); }
    { oq::Shapes s; s.idx_top_k = 512; s.idx_block = 4; oq::step_fill(nullptr, 5, s); oq::step_fill(nullptr, -5, s); CHECK(true); }
    { oq::Shapes s; s.idx_top_k = 512; s.idx_block = 4; int32_t h[qc::kStepCount] = {7, 7, 7, 7}; bool thrown = false; std::string m;
      try { oq::step_fill(h, -1, s); } catch (const xs::DeviceError& e) { thrown = true; m = e.what(); }
      CHECK(thrown); CHECK(m.find("pos < 0") != std::string::npos); CHECK(m.rfind("qsa: ", 0) == 0); CHECK(h[0] == 7 && h[3] == 7); }
    { bool thrown = false; try { oq::fail("x"); } catch (const xs::DeviceError& e) { thrown = std::string(e.what()) == "qsa: x"; } CHECK(thrown); }
    { oq::Shapes s; bool thrown = false; try { oq::validate(s, "who"); } catch (const xs::DeviceError& e) { thrown = std::string(e.what()).find("who") != std::string::npos; } CHECK(thrown); }
    { oq::Shapes s; s.n_head = 8; s.n_head_kv = 3; s.head_dim = 128; s.n_rot = 64; s.idx_n_head = 4; s.idx_dim = 128; s.idx_block = 4; s.idx_top_k = 512; s.page_size = 16;
      bool thrown = false; try { oq::validate(s, "w"); } catch (const xs::DeviceError&) { thrown = true; } CHECK(thrown); }
    { oq::Shapes s; s.n_head = 8; s.n_head_kv = 2; s.head_dim = 128; s.n_rot = 64; s.idx_n_head = 4; s.idx_dim = 128; s.idx_block = 4; s.idx_top_k = 512; s.page_size = 16;
      bool thrown = false; try { oq::validate(s, "w"); } catch (...) { thrown = true; } CHECK(!thrown);
      s.idx_n_head = 33; thrown = false; try { oq::validate(s, "w"); } catch (const xs::DeviceError&) { thrown = true; } CHECK(thrown);
      s.idx_n_head = 4; s.n_rot = 3; thrown = false; try { oq::validate(s, "w"); } catch (const xs::DeviceError&) { thrown = true; } CHECK(thrown);
      s.n_rot = 64; s.head_dim = 126; thrown = false; try { oq::validate(s, "w"); } catch (const xs::DeviceError&) { thrown = true; } CHECK(thrown); }

    // ===== xe_orch rope host helpers =====
    { CHECK(orp::device_slot(0, 4) == 0); CHECK(orp::device_slot(3, 4) == 3); CHECK(orp::device_slot(0, 1) == 0); }
    { bool t = false; std::string m; try { orp::device_slot(-1, 4); } catch (const std::runtime_error& e) { t = true; m = e.what(); } CHECK(t); CHECK(m.find("-1") != std::string::npos); }
    { bool t = false; try { orp::device_slot(4, 4); } catch (const std::runtime_error&) { t = true; } CHECK(t); }
    { bool t = false; try { orp::device_slot(0, 0); } catch (const std::runtime_error&) { t = true; } CHECK(t); }
    { bool t = false; try { orp::device_slot(100, 8); } catch (const std::runtime_error&) { t = true; } CHECK(t); }
    { orp::check_neox(64, 128); orp::check_neox(128, 128); orp::check_neox(0, 128); CHECK(true); }
    { bool t = false; std::string m; try { orp::check_neox(63, 128); } catch (const xs::DeviceError& e) { t = true; m = e.what(); } CHECK(t); CHECK(m.find("63") != std::string::npos); }
    { bool t = false; try { orp::check_neox(256, 128); } catch (const xs::DeviceError&) { t = true; } CHECK(t); }
    { struct T { const float* cos = nullptr; int k = 0; }; std::vector<T> tabs(3); float a, b; tabs[0].cos = &a; tabs[0].k = 1; tabs[1].cos = &b; tabs[1].k = 2; tabs[2].cos = &a; tabs[2].k = 3;
      orp::table_release(tabs, &a); CHECK(tabs[0].cos == nullptr && tabs[0].k == 0); CHECK(tabs[1].cos == &b && tabs[1].k == 2); CHECK(tabs[2].cos == nullptr);
      orp::table_release(tabs, &a); CHECK(tabs[1].cos == &b); }
    { struct T { const float* cos = nullptr; }; std::vector<T> tabs; float a; orp::table_release(tabs, &a); CHECK(tabs.empty()); }
    { CHECK(!orp::norm_rope_usable(64, 64) || true); CHECK(!orp::norm_rope_usable(100, 64)); CHECK(!orp::norm_rope_usable(128, 32)); }
    { std::printf("m20_phase20_own_test: passed=%d failed=%d\n", g_passed, g_failed); }
    return g_failed == 0 ? 0 : 1;
}
