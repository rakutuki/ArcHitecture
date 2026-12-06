// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// tests/m17_host_xe_helpers_test.cpp - Phase 17 Wave 2 (Track H1): CPU-only unit and boundary tests of the MIT host
// headers split out of src/core/{device,verify,expert_source}.cpp and src/program/generate.cpp:
//   own/runtime/device_host_b70.hpp       fatal line, device-status word
//   own/runtime/verify_m17_b70.hpp        tune plan, flag read, the two stall-diagnostic lines
//   own/runtime/generate_m17_b70.hpp      ARCHI_FWD / ARCHI_FWD_AS / ARCHI_FE_EACH / ARCHI_FWD_EACH glue macros
//   own/memory/expert_source_m17_b70.hpp  thread_local scratch, window-fit rule, null-core reads
// and (Track H2) of the headers split out of src/core/{gpu,conversation_*}.cpp and src/prefill/prefill.cpp:
//   own/runtime/gpu_host_m17_b70.hpp      guarded-call wrappers, alloc / mem_info / event-elapsed texts, unit rules
//   own/runtime/conv_state_m17_b70.hpp    KV-layer / geometry / state-layout descriptors, mirror sync, sources
//   own/runtime/prefill_m17_b70.hpp       stage-timer constants, setter clamps, timer cell text
// No strata/*, no <sycl/sycl.hpp>.  Output: `m17_host_xe_helpers_test: passed=X failed=Y`; exit 0 iff Y == 0.
#include "memory/expert_source_m17_b70.hpp"
#include "runtime/conv_state_m17_b70.hpp"
#include "runtime/device_host_b70.hpp"
#include "runtime/gpu_host_m17_b70.hpp"
#include "runtime/generate_m17_b70.hpp"
#include "runtime/prefill_m17_b70.hpp"
#include "runtime/verify_m17_b70.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <thread>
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
#define CHECK(...) check((__VA_ARGS__), #__VA_ARGS__)   // variadic: template-argument commas stay inside

namespace dh = archi_own::device_host_b70;
namespace vm = archi_own::verify_m17_b70;
namespace em = archi_own::expert_source_m17_b70;
namespace gh = archi_own::gpu_host_m17_b70;
namespace cm = archi_own::conv_state_m17;
namespace pm = archi_own::prefill_m17_b70;
namespace grc = archi_own::gpu_runtime_core_b70;

// ---- the forwarding macros: a few free functions behind a struct, reached by prefixed names
namespace fwdns {
int add(int a, int b) { return a + b; }
int twice(int a) { return 2 * a; }
std::string tag(const std::string& s) { return "<" + s + ">"; }
int c1() { return 1; }
int c2() { return 2; }
int c3() { return 3; }
int c4() { return 4; }
int c5() { return 5; }
int c6() { return 6; }
int c7() { return 7; }
int c8() { return 8; }
int c9() { return 9; }
int c10() { return 10; }
int c11() { return 11; }
int c12() { return 12; }
}  // namespace fwdns

struct Fwd {
    ARCHI_FWD(plain_add, fwdns::add)
    ARCHI_FWD_AS(p_, fwdns, twice)
    ARCHI_FWD_EACH(q_, fwdns, add, tag)
    ARCHI_FWD_EACH(r_, fwdns, c1, c2, c3, c4, c5, c6)
    ARCHI_FWD_EACH(s_, fwdns, c7, c8, c9, c10, c11, c12)
};

void test_device_host() {
    CHECK(std::string(dh::device_status_unknown()) == "unknown");
    CHECK(dh::format_fatal_message("watchdog") ==
          "Xe runtime: watchdog; terminating without releasing in-flight allocations\n");
    CHECK(dh::format_fatal_message("") == "Xe runtime: ; terminating without releasing in-flight allocations\n");
    CHECK(dh::format_fatal_message(nullptr).find("(no message)") != std::string::npos);
    const std::string long_msg(4096, 'x');
    const std::string out = dh::format_fatal_message(long_msg.c_str());
    CHECK(out.size() == 4096 + std::string("Xe runtime: ; terminating without releasing in-flight allocations\n").size());
}

void test_verify_tune() {
    CHECK(vm::gdn_tune_needed(32, 16));
    CHECK(!vm::gdn_tune_needed(0, 16));
    CHECK(!vm::gdn_tune_needed(32, 0));
    CHECK(!vm::gdn_tune_needed(0, 0));
    CHECK(!vm::gdn_tune_needed(-1, 4));
    const auto w = vm::bf16_tune_widths(256, 128, 8, 4096, 2048);
    CHECK(w.size() == 5);
    CHECK(w[0] == 256 && w[1] == 128 && w[2] == 8 * 128 && w[3] == 4096 && w[4] == 2048);
    // the product is formed in 64 bits
    const auto big = vm::bf16_tune_widths(1, 1 << 20, 1 << 20, 1, 1);
    CHECK(big[2] == (int64_t(1) << 40));
    const auto zero = vm::bf16_tune_widths(0, 0, 0, 0, 0);
    CHECK(zero[2] == 0);
}

void test_verify_diag() {
    uint32_t word = 0xFFFFFFFFu;
    CHECK(vm::read_flag(nullptr) == 0u);
    CHECK(vm::read_flag(&word) == 0xFFFFFFFFu);
    word = 7;
    CHECK(vm::read_flag(&word) == 7u);

    const std::string cur = vm::format_window_diag(true, 4, 1234567890123LL, 12, 9, 8, 7, 6);
    CHECK(cur == "  verify window: 4 tokens at position 1234567890123, host at layer step 12; the GPU rang 9; flags: "
                 "served 8, plan (A) 7, copies (B) 6\n");
    const std::string last = vm::format_window_diag(false, 1, 0, 1, 0, 0, 0, 0);
    CHECK(last.find("verify window (last window, not the current stage): 1 tokens at position 0") != std::string::npos);
    CHECK(!last.empty() && last.back() == '\n');
    CHECK(vm::format_window_diag(true, 8, -1, 0, 0xFFFFFFFFu, 0, 0, 0).find("rang 4294967295;") != std::string::npos);

    const std::string fl = vm::format_pipelined_diag("pipelined", true, 3, 100, 2, 5, 11, 10, 9, 8, 1);
    CHECK(fl == "  pipelined: IN FLIGHT T=3 pos 100 served 2/5; GPU rang 11, flags served 10 A 9 B 8; commit launched 1\n");
    const std::string idle = vm::format_pipelined_diag("pl", false, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    CHECK(idle == "  pl: idle T=0 pos 0 served 0/0; GPU rang 0, flags served 0 A 0 B 0; commit launched 0\n");
}

void test_generate_macros() {
    CHECK(Fwd::plain_add(2, 3) == 5);
    CHECK(Fwd::p_twice(21) == 42);
    CHECK(Fwd::q_add(40, 2) == 42);
    CHECK(Fwd::q_tag("x") == "<x>");
    CHECK(Fwd::r_c1() == 1 && Fwd::r_c2() == 2 && Fwd::r_c3() == 3);
    CHECK(Fwd::r_c4() == 4 && Fwd::r_c5() == 5 && Fwd::r_c6() == 6);
    CHECK(Fwd::s_c7() == 7 && Fwd::s_c8() == 8 && Fwd::s_c9() == 9);
    CHECK(Fwd::s_c10() == 10 && Fwd::s_c11() == 11 && Fwd::s_c12() == 12);   // the 12-name limit
}

struct TagA {};
struct TagB {};

struct FakeCore {
    int64_t predicted() const { return 41; }
    uint64_t busy_us() const { return 2500; }
};

void test_expert_source() {
    CHECK(em::window_entries_fit(8, 10, 80));
    CHECK(!em::window_entries_fit(8, 10, 79));
    CHECK(em::window_entries_fit(0, 10, 0));
    CHECK(!em::window_entries_fit(1, 1, 0));

    CHECK(em::busy_ms_from_us(0) == 0.0);
    CHECK(em::busy_ms_from_us(2500) == 2.5);
    CHECK(em::busy_ms_from_us(1) == 0.001);

    const FakeCore* none = nullptr;
    const FakeCore core;
    CHECK(em::core_or(none, int64_t{-1}, [](const auto& c) { return c.predicted(); }) == -1);
    CHECK(em::core_or(&core, int64_t{-1}, [](const auto& c) { return c.predicted(); }) == 41);
    CHECK(em::core_or(none, 0.0, [](const auto& c) { return em::busy_ms_from_us(c.busy_us()); }) == 0.0);
    CHECK(em::core_or(&core, 0.0, [](const auto& c) { return em::busy_ms_from_us(c.busy_us()); }) == 2.5);

    // distinct tags are distinct objects; one tag is one object per thread
    CHECK(&em::tl_string<TagA>() != &em::tl_string<TagB>());
    CHECK(&em::tl_string<TagA>() == &em::tl_string<TagA>());
    em::tl_string<TagA>() = "mine";
    em::tl_vector<TagA, int64_t>().assign(3, 7);
    bool other_clean = false;
    const void* other_addr = nullptr;
    std::thread t([&] {
        other_clean = em::tl_string<TagA>().empty() && em::tl_vector<TagA, int64_t>().empty();
        other_addr = &em::tl_string<TagA>();
    });
    t.join();
    CHECK(other_clean);
    CHECK(other_addr != &em::tl_string<TagA>());
    CHECK(em::tl_string<TagA>() == "mine" && em::tl_vector<TagA, int64_t>().size() == 3);
    CHECK((&em::tl_vector<TagA, int64_t>() != reinterpret_cast<void*>(&em::tl_vector<TagA, int32_t>())));
}

// ---- Track H2: gpu_host_m17_b70.hpp
void test_gpu_host() {
    grc::set_error("");
    CHECK(gh::ok("fine", [] {}));
    CHECK(std::string(grc::last_error()).empty());
    CHECK(!gh::ok("copy", [] { throw std::runtime_error("device lost"); }));
    CHECK(std::string(grc::last_error()) == "copy: device lost");
    CHECK(gh::guarded<int>("g", -1, [] { return 7; }) == 7);
    CHECK(gh::guarded<int>("count", -1, []() -> int { throw std::runtime_error("boom"); }) == -1);
    CHECK(std::string(grc::last_error()) == "count: boom");
    void* sentinel = nullptr;
    CHECK(gh::guarded<void*>("p", nullptr, [&]() -> void* { return &sentinel; }) == &sentinel);
    CHECK(gh::guarded<std::string>("name", "none", []() -> std::string { throw std::runtime_error("x"); }) == "none");
    gh::run("quiet", [] {});
    gh::run("loud", [] { throw std::runtime_error("bad"); });
    CHECK(std::string(grc::last_error()) == "loud: bad");

    CHECK(gh::alloc_refused("alloc_device", 4096) == "alloc_device: 4096 bytes refused");
    CHECK(gh::alloc_refused("alloc_host", 1, "; the GPU: ok") == "alloc_host: 1 bytes refused; the GPU: ok");
    CHECK(std::string(gh::kMemInfoNoReport).find("ZES_ENABLE_SYSMAN=1") != std::string::npos);

    CHECK(gh::elapsed_check(true, true, true, true).empty());
    CHECK(gh::elapsed_check(false, true, true, true) == "event_elapsed_ms: an event was not recorded");
    CHECK(gh::elapsed_check(true, false, true, true) == "event_elapsed_ms: an event was not recorded");
    CHECK(gh::elapsed_check(true, true, false, true) == "event_elapsed_ms: an event was not created for timing");
    CHECK(gh::elapsed_check(false, false, false, false) == "event_elapsed_ms: an event was not recorded");   // recorded first
    CHECK(gh::ns_to_ms(1000000, 3500000) == 2.5f);
    CHECK(gh::ns_to_ms(5, 5) == 0.0f);
    CHECK(gh::ns_to_ms(3500000, 1000000) == -2.5f);   // the difference is signed
    CHECK(gh::pin_reserve_mib(true, true) == 640);
    CHECK(gh::pin_reserve_mib(true, false) == 0 && gh::pin_reserve_mib(false, true) == 0 && gh::pin_reserve_mib(false, false) == 0);
}

// ---- Track H2: conv_state_m17_b70.hpp (fake engine types, read through field names only)
struct FakeHost {
    void *k_q = nullptr, *v_q = nullptr, *v_q4 = nullptr, *k_q4 = nullptr, *k_scale = nullptr, *v_scale = nullptr,
         *k_pool = nullptr, *v_pool = nullptr;
    bool on = false;
    bool present() const { return on; }
};
struct FakeMap {
    int32_t *page_table = nullptr, *slot_block = nullptr, *slot_stamp = nullptr, *slot_ref = nullptr, *ctl = nullptr,
            *miss_block = nullptr, *miss_slot = nullptr;
    int64_t n_blocks = 0, n_slots = 0;
};
struct FakeQs {
    int kv_mode = 0;
    bool kv_int8 = false, kv_q4 = false, kv_hybrid = false, kv_rot = false;
    int64_t max_cells = 64, n_pages = 16, n_slots = 4, idx_pooled_rows = 0;
    FakeHost host;
    FakeMap map;
    int32_t* page_table = nullptr;
    void *k_q4 = nullptr, *v_q4 = nullptr, *k_q = nullptr, *v_q = nullptr, *k_scale = nullptr, *v_scale = nullptr,
         *k_pool = nullptr, *v_pool = nullptr, *idx_pooled = nullptr, *idx_tail = nullptr, *idx_dead = nullptr,
         *idx_block_pos = nullptr;
    uint16_t* idx_pooled_bf16 = nullptr;
};
struct FakeSs {
    int64_t max_cells = 64, layer_lo = 0, layer_hi = 0, qsa_ord0 = 0, qsa_alloc = 0, gdn_alloc = 0;
    void *gdn_state = nullptr, *ple_hist = nullptr;
    int32_t* ple_prev = nullptr;
    FakeQs* qsa_states = nullptr;
};
struct FakeStage { FakeSs* session; int device; };
struct FakeGeom {
    int64_t n_embd = 1, n_layers = 8, qsa_interval = 4, ssm_state_size = 3, ssm_k_heads = 4, ssm_v_heads = 5, ssm_d_conv = 6,
            ssm_conv_channels = 7, ssm_value_dim = 8, n_head = 9, n_head_kv = 10, head_dim = 11, idx_q_heads = 12,
            idx_key_dim = 13, hc = 14, hc_lr = 15, n_expert = 16, n_ff = 17;
};
struct FakeShapes { int64_t page_size = 4, idx_block = 8; };
struct FakeSource {
    int format; int64_t cells, heads, head_dim, page_size, pooled_rows, idx_dim; std::array<size_t, 5> sizes;
    std::function<bool(size_t, size_t, void*, size_t)> read; std::function<std::string()> error;
};

void test_conv_state() {
    int a, b, c, d, e, f, g, h;
    FakeQs plain; plain.k_pool = &a; plain.v_pool = &b; plain.idx_pooled = &h;
    auto kd = cm::kv_layer_desc(plain);
    CHECK(kd.pools[0] == &a && kd.pools[1] == &b && kd.pools[2] == nullptr && kd.pools[4] == &h);
    CHECK(kd.pools == kd.resident_pools && kd.handle == &plain && !kd.host_present && kd.format() == 0);
    CHECK(!kd.ring_ok && !kd.stream_map_ok);
    int32_t pt = 0;
    plain.page_table = &pt;
    CHECK(cm::kv_layer_desc(plain).ring_ok);
    plain.v_pool = nullptr;
    CHECK(!cm::kv_layer_desc(plain).ring_ok);

    FakeQs q4; q4.kv_q4 = true; q4.k_q4 = &c; q4.v_q4 = &d; q4.k_q = &e; q4.page_table = &pt;
    kd = cm::kv_layer_desc(q4);
    CHECK(kd.pools[0] == &c && kd.pools[1] == &d && kd.pools[2] == nullptr && kd.ring_ok && kd.format() == 2);
    FakeQs i8; i8.kv_int8 = true; i8.k_q = &a; i8.v_q = &b; i8.k_scale = &c; i8.v_scale = &d; i8.page_table = &pt;
    kd = cm::kv_layer_desc(i8);
    CHECK(kd.pools[0] == &a && kd.pools[1] == &b && kd.pools[2] == &c && kd.pools[3] == &d && kd.ring_ok && kd.format() == 1);
    i8.v_scale = nullptr;
    CHECK(!cm::kv_layer_desc(i8).ring_ok);
    FakeQs hy; hy.kv_hybrid = true; hy.kv_q4 = true; hy.k_q = &e; hy.v_q4 = &f; hy.k_scale = &g;   // hybrid wins over q4
    kd = cm::kv_layer_desc(hy);
    CHECK(kd.pools[0] == &e && kd.pools[1] == &f && kd.pools[2] == &g && kd.pools[3] == nullptr && kd.format() == 3);

    // a streamed layer (kv_mode 1): the host copy is authoritative, the slots are the resident pools
    FakeQs st; st.kv_mode = 1; st.k_pool = &a; st.v_pool = &b; st.host.k_pool = &c; st.host.v_pool = &d; st.host.on = true;
    kd = cm::kv_layer_desc(st);
    CHECK(kd.pools[0] == &c && kd.pools[1] == &d && kd.resident_pools[0] == &a && kd.resident_pools[1] == &b && kd.host_present);
    CHECK(!kd.stream_map_ok);
    int32_t m[7] = {};
    st.map = {&m[0], &m[1], &m[2], &m[3], &m[4], &m[5], &m[6], st.n_pages, st.n_slots};
    CHECK(cm::kv_layer_desc(st).stream_map_ok);
    st.map.n_slots += 1;
    CHECK(!cm::kv_layer_desc(st).stream_map_ok);
    st.map.n_slots -= 1; st.map.miss_slot = nullptr;
    CHECK(!cm::kv_layer_desc(st).stream_map_ok);

    const FakeGeom geom;
    const auto gd = cm::geom_desc(geom, FakeShapes{}, 5, 6, 32, 18);
    CHECK(gd.key[0] == 1 && gd.key[1] == 8 && gd.key[2] == 4 && gd.key[13] == 13 && gd.key[17] == 17);
    CHECK(gd.page_size == 4 && gd.idx_block == 8 && gd.ng_hist == 5 && gd.ng_hc_dim == 6);
    CHECK(gd.q4_block_elems == 32 && gd.q4_block_bytes == 18 && gd.n_qsa_layers() == 2 && gd.n_gdn_layers() == 6);

    // the layer span: a carve, or every QSA layer of the model
    FakeQs layers[3];
    FakeSs ss; ss.qsa_states = layers;
    auto sp = cm::layer_span(ss, false, 3);
    CHECK(sp.first == 0 && sp.count == 3 && sp.inside);
    ss.layer_hi = 8; ss.qsa_ord0 = 1; ss.qsa_alloc = 2;
    sp = cm::layer_span(ss, true, 3);
    CHECK(sp.first == 1 && sp.count == 2 && sp.inside);
    ss.qsa_alloc = 3;                                       // runs past the model
    CHECK(!cm::layer_span(ss, true, 3).inside);
    ss.qsa_alloc = 0;                                       // an empty carve
    CHECK(!cm::layer_span(ss, true, 3).inside);
    ss.qsa_alloc = 2; ss.qsa_ord0 = -1;
    CHECK(!cm::layer_span(ss, true, 3).inside);
    ss.qsa_ord0 = 1; ss.qsa_states = nullptr;
    CHECK(!cm::layer_span(ss, true, 3).inside);

    // the layout descriptor reads layers only when the carve is inside the model
    int tail0, tail1;
    layers[1].idx_tail = &tail0; layers[2].idx_tail = &tail1;
    const auto kv = [](const FakeQs& q) { return cm::kv_layer_desc(q); };
    ss.qsa_states = layers; ss.layer_hi = 8; ss.qsa_ord0 = 1; ss.qsa_alloc = 2; ss.max_cells = 99; ss.gdn_alloc = 6;
    auto ld = cm::layout_desc(ss, 3, kv);
    CHECK(ld.layers.size() == 2 && ld.layers[0].idx_tail == &tail0 && ld.layers[1].idx_tail == &tail1);
    CHECK(ld.carved() && ld.has_qsa_states && ld.max_cells == 99 && ld.gdn_alloc == 6 && ld.qsa_ord0 == 1);
    CHECK(cm::layout_desc(ss, 3, kv, false).layers.empty());
    ss.layer_hi = 0;                                        // uncarved: all three layers
    CHECK(cm::layout_desc(ss, 3, kv).layers.size() == 3);
    ss.layer_hi = 8; ss.qsa_alloc = 5;
    CHECK(cm::layout_desc(ss, 3, kv).layers.empty() && cm::layout_desc(ss, 3, kv).has_qsa_states);

    // stage descriptors: one per stage, the session only when there is one
    FakeSs s1; s1.max_cells = 7;
    const std::vector<FakeStage> stages = {{&s1, 0}, {nullptr, 1}};
    int calls = 0;
    const auto sd = cm::stage_descs(stages, [&](FakeSs& x) { ++calls; cm::cs::StateLayoutDesc l; l.max_cells = x.max_cells; return l; });
    CHECK(sd.size() == 2 && calls == 1 && sd[0].has_session && sd[0].session.max_cells == 7 && sd[0].device == 0);
    CHECK(!sd[1].has_session && sd[1].device == 1);

    // the pooled mirror is made again for the layers that have one and rows to copy
    float pooled0, pooled1, pooled2; uint16_t mir0, mir2;
    FakeQs mq[3];
    mq[0].idx_pooled = &pooled0; mq[0].idx_pooled_bf16 = &mir0; mq[0].idx_pooled_rows = 4;
    mq[1].idx_pooled = &pooled1; mq[1].idx_pooled_rows = 4;                                   // no mirror
    mq[2].idx_pooled = &pooled2; mq[2].idx_pooled_bf16 = &mir2; mq[2].idx_pooled_rows = 0;     // no rows
    FakeSs ms; ms.qsa_states = mq;
    std::vector<int64_t> elems;
    cm::sync_pooled_mirrors(ms, 3, 13, false, [&](const void* src, void* dst, int64_t n) {
        CHECK(src == &pooled0 && dst == &mir0);
        elems.push_back(n);
    });
    CHECK(elems.size() == 1 && elems[0] == 4 * 13);
    mq[2].idx_pooled_rows = 2;
    elems.clear();
    ms.layer_hi = 8; ms.qsa_ord0 = 2; ms.qsa_alloc = 1;                                         // the carve is the last layer only
    cm::sync_pooled_mirrors(ms, 3, 13, true, [&](const void*, void*, int64_t n) { elems.push_back(n); });
    CHECK(elems.size() == 1 && elems[0] == 2 * 13);
    elems.clear();
    ms.qsa_states = nullptr;
    cm::sync_pooled_mirrors(ms, 3, 13, true, [&](const void*, void*, int64_t n) { elems.push_back(n); });
    CHECK(elems.empty());

    // sources
    std::vector<cm::cs::KvSourceDesc> made(2);
    made[0].format = 2; made[0].cells = 64; made[0].heads = 2; made[0].head_dim = 8; made[0].page_size = 4;
    made[0].pooled_rows = 3; made[0].idx_dim = 5; made[0].sizes = {1, 2, 3, 4, 5};
    made[0].read = [](size_t, size_t, void*, size_t) { return true; };
    made[0].error = [] { return std::string("e0"); };
    made[1].format = 1;
    const auto out = cm::make_sources<FakeSource>(made);
    CHECK(out.size() == 2 && out[0].format == 2 && out[0].cells == 64 && out[0].idx_dim == 5 && out[0].sizes[4] == 5);
    CHECK(out[0].read && out[0].read(0, 0, nullptr, 0) && out[0].error() == "e0" && out[1].format == 1);
    CHECK(!made[0].read && !made[0].error);                 // the callbacks were moved out
}

// ---- Track H2: prefill_m17_b70.hpp
struct FakeOps : pm::PfIndexConstants {};

void test_prefill() {
    CHECK(FakeOps::kPfCount == pm::drv::kPfCount && FakeOps::kPfStart == pm::drv::kPfStart);
    CHECK(FakeOps::kPfHcWrite == pm::drv::kPfHcWrite && FakeOps::kPfWaitCopy == pm::drv::kPfWaitCopy);
    CHECK(FakeOps::kPfNames[FakeOps::kPfStart] == pm::drv::kPfNames[pm::drv::kPfStart]);
    CHECK(std::string(FakeOps::kPfNames[0]) == "embed+steps" && std::string(FakeOps::kPfNames[1]) == "hc read");

    CHECK(pm::clamp_ring_override(-3, 1024) == 0 && pm::clamp_ring_override(8, 1024) == 8 && pm::clamp_ring_override(5000, 1024) == 1024);
    CHECK(pm::clamp_expert_group(0) == 1 && pm::clamp_expert_group(16) == 16 && pm::clamp_expert_group(99) == 64);
    CHECK(pm::clamp_cpu_share(-0.5) == -1.0 && pm::clamp_cpu_share(-1e-9) == -1.0);
    CHECK(pm::clamp_cpu_share(0.0) == 0.0 && pm::clamp_cpu_share(0.25) == 0.25 && pm::clamp_cpu_share(7.0) == 1.0);
    CHECK(pm::format_pf_timer_line("gdn", 12.4, 100.0) == " gdn 12 (12.4%)");
    CHECK(pm::format_pf_timer_line("x", 5.0, 0.0) == " x 5 (0.0%)");
}

}  // namespace

int main() {
    test_device_host();
    test_verify_tune();
    test_verify_diag();
    test_generate_macros();
    test_expert_source();
    test_gpu_host();
    test_conv_state();
    test_prefill();
    std::printf("m17_host_xe_helpers_test: passed=%d failed=%d\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
