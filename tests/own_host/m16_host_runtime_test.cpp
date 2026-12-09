// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// tests/m16_host_runtime_test.cpp - Phase 16 CPU-only host runtime unit tests.

#include "runtime/gpu_runtime_core_b70.hpp"
#include "runtime/graph_registry_b70.hpp"
#include "memory/vmm_range_b70.hpp"
#include "runtime/watchdog_b70.hpp"
#include "runtime/device_runtime_ext_b70.hpp"
#include "memory/pinned_arena_driver_b70.hpp"
#include "memory/expert_source_ext_b70.hpp"
#include "runtime/verify_ext_b70.hpp"
#include "runtime/prefill_ext_b70.hpp"
#include "runtime/mls_ext_b70.hpp"
#include "runtime/generate_ext_b70.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace grc = archi_own::gpu_runtime_core_b70;
namespace gr = archi_own::graph_registry_b70;
namespace vr = archi_own::vmm_range_b70;
namespace wd = archi_own::watchdog_b70;
namespace dre = archi_own::device_runtime_ext_b70;
namespace pad = archi_own::pinned_arena_driver_b70;
namespace ese = archi_own::expert_source_ext_b70;
namespace ve = archi_own::verify_ext_b70;
namespace pe = archi_own::prefill_ext_b70;
namespace me = archi_own::mls_ext_b70;
namespace ge = archi_own::generate_ext_b70;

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

class ScopedEnv {
public:
    ScopedEnv(const char* name, const char* value) : name_(name) {
        if (const char* cur = std::getenv(name)) {
            had_prev_ = true;
            prev_ = cur;
        }
        apply(value);
    }
    ~ScopedEnv() {
        if (had_prev_) apply(prev_.c_str());
        else apply(nullptr);
    }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;

private:
    void apply(const char* value) {
#if defined(_WIN32)
        _putenv_s(name_.c_str(), value != nullptr ? value : "");
#else
        if (value != nullptr) setenv(name_.c_str(), value, 1);
        else unsetenv(name_.c_str());
#endif
    }
    std::string name_;
    bool had_prev_ = false;
    std::string prev_;
};

// ----------------------------------------------------------------------------- 1. gpu_runtime_core_b70
void test_gpu_runtime_core() {
    // Thread-local error formatting
    grc::set_error("initial");
    CHECK(std::strcmp(grc::last_error(), "initial") == 0, "set_error/last_error round-trip");

    const std::runtime_error ex("boom");
    CHECK(!grc::fail("op_x", ex), "fail returns false");
    CHECK(std::string(grc::last_error()) == "op_x: boom", "fail formats message");

    const int qst = grc::fail_query("query_y", ex, -7, [](const std::exception&, int& ur) {
        ur = 42;
        return true;
    });
    CHECK(qst == -7, "fail_query returns failed_status");
    CHECK(std::string(grc::last_error()) == "query_y: boom [UR result 42]", "fail_query appends UR code");

    const std::string rep = grc::failure_report(
        ex,
        [](const std::exception&, int& sc, int& ur) {
            sc = 5;
            ur = -99;
            return true;
        },
        []() { return std::string("healthy"); },
        [](size_t* free_b, size_t* total_b) {
            *free_b = size_t(256) << 20;
            *total_b = size_t(1024) << 20;
            return true;
        });
    CHECK(rep.find("SYCL code 5, UR result -99") != std::string::npos, "failure_report includes SYCL/UR codes");
    CHECK(rep.find("the GPU: healthy, 256 MiB of VRAM free") != std::string::npos,
          "failure_report includes GPU status and free MiB");

    const std::string rep_throw = grc::failure_report(
        ex,
        [](const std::exception&, int&, int&) { return false; },
        []() -> std::string { throw std::runtime_error("probe_fail"); },
        [](size_t*, size_t*) { return false; });
    CHECK(rep_throw == "boom; the GPU: unknown", "failure_report handles device_status exception");

    // LiveLedger add/remove/bytes/refusal state
    grc::LiveLedger ledger;
    const void* p1 = reinterpret_cast<const void*>(0x1000);
    const void* p2 = reinterpret_cast<const void*>(0x2000);
    const void* p3 = reinterpret_cast<const void*>(0x3000);
    ledger.record_alloc(p1, size_t(128) << 20, 0);
    ledger.record_alloc(p2, size_t(64) << 20, 0);
    ledger.record_alloc(p3, size_t(32) << 20, 1);
    size_t held = 0, blocks = 0;
    ledger.snapshot(held, blocks);
    CHECK(held == (size_t(224) << 20) && blocks == 3, "ledger snapshot tracks total bytes and block count");
    CHECK(ledger.held_on(0) == (size_t(192) << 20), "ledger held_on(0)");
    CHECK(ledger.held_on(1) == (size_t(32) << 20), "ledger held_on(1)");
    CHECK(ledger.held_on(2) == 0, "ledger held_on(2) zero");

    ledger.record_free(p2);
    ledger.record_free(p2);  // idempotent
    ledger.snapshot(held, blocks);
    CHECK(held == (size_t(160) << 20) && blocks == 2, "ledger record_free updates totals once");
    CHECK(ledger.held_on(0) == (size_t(128) << 20), "ledger held_on(0) after free");

    const std::string refusal = ledger.refusal_state(
        [](uint64_t& fb) {
            fb = uint64_t(512) << 20;
            return true;
        },
        [](uint64_t& mem_free, uint64_t& cached) {
            mem_free = uint64_t(4) << 30;
            cached = uint64_t(12) << 30;
            return true;
        });
    CHECK(refusal.find("device free 512 MiB") != std::string::npos, "refusal_state includes free VRAM");
    CHECK(refusal.find("holds 160 MiB in 2 blocks") != std::string::npos, "refusal_state includes held blocks");
    CHECK(refusal.find("file cache holds 12 GiB") != std::string::npos, "refusal_state includes file cache hint");

    // PinReserve take/release/fallback
    {
        ScopedEnv env_pin("STRATA_PIN_RESERVE_MIB", nullptr);
        grc::PinReserve reserve;
        std::vector<size_t> alloc_sizes;
        std::vector<void*> freed;
        uintptr_t next_ptr = 0x10000;
        reserve.take(
            []() { return uint64_t(128); },
            [&](size_t b) -> void* {
                alloc_sizes.push_back(b);
                if (b > (size_t(64) << 20)) return nullptr;
                next_ptr += 0x1000;
                return reinterpret_cast<void*>(next_ptr);
            });
        CHECK(alloc_sizes.size() == 3 && alloc_sizes[0] == (size_t(128) << 20) &&
                  alloc_sizes[1] == (size_t(64) << 20) && alloc_sizes[2] == (size_t(64) << 20),
              "PinReserve halves soft request and takes hard reserve");

        reserve.release_soft([&](void* p) { freed.push_back(p); });
        CHECK(freed.size() == 1, "release_soft frees soft reserve");

        int attempts = 0;
        void* got = reserve.alloc_with_fallback(
            4096,
            [&](size_t) -> void* {
                ++attempts;
                return attempts == 1 ? nullptr : reinterpret_cast<void*>(0x99990);
            },
            [&](void* p) { freed.push_back(p); });
        CHECK(got == reinterpret_cast<void*>(0x99990) && attempts == 2 && freed.size() == 2,
              "alloc_with_fallback releases hard reserve and retries");

        reserve.release_all([&](void* p) { freed.push_back(p); });
        CHECK(freed.size() == 2, "release_all is no-op when reserves already released");
    }
    {
        ScopedEnv env_zero("STRATA_PIN_RESERVE_MIB", "0");
        grc::PinReserve reserve;
        int calls = 0;
        reserve.take([]() { return uint64_t(64); }, [&](size_t) -> void* { ++calls; return nullptr; });
        CHECK(calls == 0, "STRATA_PIN_RESERVE_MIB=0 skips reserve");
    }

    // CaptureRegistry begin/end/abandon/fork/join
    struct FakeQueue {
        int id = 0;
    };
    struct FakeGraphState {
        int begins = 0;
        int ends = 0;
        std::vector<int> nodes;
    };
    struct FakeGraph {
        std::shared_ptr<FakeGraphState> st;
        void begin_recording(FakeQueue&) { ++st->begins; }
        void end_recording(FakeQueue&) { ++st->ends; }
        const std::vector<int>& get_nodes() const { return st->nodes; }
        bool operator==(const FakeGraph& o) const { return st == o.st; }
    };

    grc::CaptureRegistry<FakeQueue, FakeGraph> reg;
    FakeQueue q1{1}, q2{2};
    std::string err;
    auto st1 = std::make_shared<FakeGraphState>();
    CHECK(reg.begin(q1, [&](FakeQueue&) { return FakeGraph{st1}; }, err), "capture begin succeeds");
    CHECK(reg.is_capturing(q1) && st1->begins == 1, "queue is capturing");
    CHECK(!reg.begin(q1, [&](FakeQueue&) { return FakeGraph{st1}; }, err), "double capture begin rejected");

    // End with 0 nodes fails
    bool finalized = false;
    CHECK(!reg.end(q1, [&](FakeGraph&, size_t) { finalized = true; }, err), "end with 0 nodes fails");
    CHECK(!finalized && !reg.is_capturing(q1), "0-node end does not finalize and clears state");

    // Begin + add nodes + end succeeds
    auto st2 = std::make_shared<FakeGraphState>();
    st2->nodes = {1, 2, 3};
    CHECK(reg.begin(q1, [&](FakeQueue&) { return FakeGraph{st2}; }, err), "second begin succeeds");
    size_t got_nodes = 0;
    CHECK(reg.end(q1, [&](FakeGraph&, size_t n) { got_nodes = n; }, err), "end with 3 nodes succeeds");
    CHECK(got_nodes == 3 && st2->ends == 1, "on_finalize received 3 nodes");

    // Fork + abandon clears both queues sharing graph
    auto st3 = std::make_shared<FakeGraphState>();
    CHECK(reg.begin(q1, [&](FakeQueue&) { return FakeGraph{st3}; }, err), "begin for fork succeeds");
    CHECK(reg.fork_if_capturing(q1, q2, err), "fork_if_capturing succeeds");
    CHECK(reg.is_capturing(q1) && reg.is_capturing(q2) && st3->begins == 2, "both queues capturing");
    reg.abandon(q1);
    CHECK(!reg.is_capturing(q1) && !reg.is_capturing(q2) && st3->ends == 2,
          "abandon stops recording on all forked queues");

    // 1 GiB chunked memset_pieces callback splitting
    struct Piece {
        uintptr_t addr;
        int val;
        size_t len;
    };
    std::vector<Piece> pieces;
    void* fake_dst = reinterpret_cast<void*>(uintptr_t(0x10000000));
    const size_t total = (size_t(2) << 30) + (size_t(512) << 20);  // 2.5 GiB
    const int last_ev = grc::memset_pieces<int>(fake_dst, 0xAB, total, [&](uint8_t* p, int v, size_t n) {
        pieces.push_back({reinterpret_cast<uintptr_t>(p), v, n});
        return static_cast<int>(pieces.size());
    });
    CHECK(last_ev == 3 && pieces.size() == 3, "2.5 GiB splits into 3 pieces");
    CHECK(pieces[0].len == grc::kMemsetPieceBytes && pieces[0].addr == uintptr_t(0x10000000),
          "piece 0 is 1 GiB at base");
    CHECK(pieces[1].len == grc::kMemsetPieceBytes && pieces[1].addr == uintptr_t(0x10000000) + grc::kMemsetPieceBytes,
          "piece 1 is 1 GiB at +1 GiB");
    CHECK(pieces[2].len == (size_t(512) << 20) && pieces[2].val == 0xAB,
          "piece 2 is 512 MiB with correct fill value");
    pieces.clear();
    CHECK(grc::memset_pieces<int>(fake_dst, 0, 0, [&](uint8_t*, int, size_t) { pieces.push_back({0, 0, 0}); return 1; }) == 0 &&
              pieces.empty(),
          "0-byte memset submits 0 pieces");
}

// ----------------------------------------------------------------------------- 2. graph_registry_b70
struct MockGraphObj {
    int id = 0;
    size_t nodes = 0;
};

struct MockEventObj {
    int id = 0;
};

struct MockGraphOps {
    inline static int destroys_g = 0;
    inline static int destroys_e = 0;
    inline static int abandons = 0;
    inline static int launches = 0;
    inline static int records = 0;
    inline static int status_polls = 0;
    inline static int pending_before_done = 0;
    inline static bool fail_begin = false;
    inline static bool fail_status = false;
    inline static bool timeout_status = false;
    inline static int next_id = 1;

    static void reset_counters() {
        destroys_g = destroys_e = abandons = launches = records = status_polls = 0;
        pending_before_done = 0;
        fail_begin = fail_status = timeout_status = false;
    }
    static const char* last_error() { return "mock_graph_err"; }
    static bool begin_capture(void*) { return !fail_begin; }
    static bool end_capture(void*, MockGraphObj** out) {
        *out = new MockGraphObj{next_id++, 5};
        return true;
    }
    static void abandon_capture(void*) { ++abandons; }
    static size_t graph_nodes(MockGraphObj* g) { return g->nodes; }
    static void graph_destroy(MockGraphObj* g) {
        ++destroys_g;
        delete g;
    }
    static bool graph_launch(MockGraphObj*, void*) {
        ++launches;
        return true;
    }
    static bool event_create(MockEventObj** out) {
        *out = new MockEventObj{next_id++};
        return true;
    }
    static void event_destroy(MockEventObj* e) {
        ++destroys_e;
        delete e;
    }
    static bool event_record(MockEventObj*, void*) {
        ++records;
        return true;
    }
    static gr::EventStatus event_status(const MockEventObj*) {
        ++status_polls;
        if (fail_status) return gr::EventStatus::Failed;
        if (timeout_status) return gr::EventStatus::Pending;
        if (status_polls <= pending_before_done) return gr::EventStatus::Pending;
        return gr::EventStatus::Done;
    }
};

struct TestCapturedGraph {
    MockGraphObj* exec = nullptr;
    MockEventObj* done = nullptr;
    bool capturing = false;
    void* capture_stream = nullptr;
    size_t nodes = 0;

    TestCapturedGraph() = default;
    TestCapturedGraph(TestCapturedGraph&& o) noexcept { *this = std::move(o); }
    TestCapturedGraph& operator=(TestCapturedGraph&& o) noexcept {
        if (this != &o) gr::move_assign<MockGraphOps>(fields(), o.fields());
        return *this;
    }
    ~TestCapturedGraph() { gr::reset<MockGraphOps>(fields()); }

    gr::CapturedGraphFields<MockGraphObj, MockEventObj> fields() {
        return {exec, done, capturing, capture_stream, nodes};
    }
    gr::CapturedGraphConstFields<MockGraphObj, MockEventObj> cfields() const { return {exec, done}; }

    bool begin(void* s, std::string& err) { return gr::begin<MockGraphOps>(fields(), s, err); }
    bool end(void* s, std::string& err) { return gr::end<MockGraphOps>(fields(), s, err); }
    void abandon(void* s) { gr::abandon<MockGraphOps>(fields(), s); }
    bool launch(void* s, std::string& err) const { return gr::launch<MockGraphOps>(cfields(), s, err); }
    bool wait_ms(int ms, std::string& err) const { return gr::wait_ms<MockGraphOps>(done, ms, err); }
};

void test_graph_registry() {
    MockGraphOps::reset_counters();
    void* stream = reinterpret_cast<void*>(0x1234);
    std::string err;

    {
        TestCapturedGraph g1;
        CHECK(!g1.launch(stream, err), "launch before record fails");
        CHECK(!g1.wait_ms(10, err), "wait_ms before record fails");

        CHECK(g1.begin(stream, err), "begin succeeds");
        CHECK(g1.capturing && g1.capture_stream == stream, "capturing state set");
        CHECK(!g1.begin(stream, err), "double begin fails");
        CHECK(g1.end(stream, err), "end succeeds");
        CHECK(!g1.capturing && g1.exec != nullptr && g1.done != nullptr && g1.nodes == 5,
              "end populated exec/done/nodes");

        // Move assignment transfers ownership
        TestCapturedGraph g2;
        g2 = std::move(g1);
        CHECK(g1.exec == nullptr && g1.done == nullptr && g1.nodes == 0, "moved-from graph cleared");
        CHECK(g2.exec != nullptr && g2.done != nullptr && g2.nodes == 5, "moved-to graph owns handles");

        // Launch + wait with Pending -> Done transition
        MockGraphOps::pending_before_done = 2;
        CHECK(g2.launch(stream, err), "launch succeeds");
        CHECK(g2.wait_ms(100, err), "wait_ms succeeds after pending polls");
        CHECK(MockGraphOps::status_polls == 3, "polled 3 times before Done");

        // Failed status
        MockGraphOps::fail_status = true;
        CHECK(!g2.wait_ms(100, err) && err.find("mock_graph_err") != std::string::npos,
              "wait_ms reports Failed status");
        MockGraphOps::fail_status = false;

        // Timeout status
        MockGraphOps::timeout_status = true;
        CHECK(!g2.wait_ms(5, err) && err.find("timed out") != std::string::npos, "wait_ms times out cleanly");
        MockGraphOps::timeout_status = false;

        // Abandon during capture
        TestCapturedGraph g3;
        CHECK(g3.begin(stream, err), "g3 begin succeeds");
        g3.abandon(stream);
        CHECK(!g3.capturing && MockGraphOps::abandons == 1, "abandon cleared capturing and called ops");
    }
    CHECK(MockGraphOps::destroys_g == 1 && MockGraphOps::destroys_e == 1, "destructor freed exec and done");

    // GraphRegistry record / find / launch
    MockGraphOps::reset_counters();
    std::map<std::pair<int, int>, TestCapturedGraph> graphs;
    size_t captures = 0;
    int body_runs = 0;
    {
        const bool rec1 = gr::registry_record<decltype(graphs), TestCapturedGraph>(
            graphs, captures, stream, 1, 4, [&]() { ++body_runs; }, err);
        CHECK(rec1, "registry_record first key succeeds");
        CHECK(captures == 1 && body_runs == 1, "one capture recorded");
        const bool rec2 = gr::registry_record<decltype(graphs), TestCapturedGraph>(
            graphs, captures, stream, 1, 4, [&]() { ++body_runs; }, err);
        CHECK(rec2, "registry_record duplicate key is no-op");
        CHECK(captures == 1 && body_runs == 1, "duplicate key did not re-record");
        const bool rec3 = gr::registry_record<decltype(graphs), TestCapturedGraph>(
            graphs, captures, stream, 2, 8, []() { throw std::runtime_error("bad_body"); }, err);
        CHECK(!rec3, "exception in capture body returns false");
    }
    CHECK(err.find("bad_body") != std::string::npos && MockGraphOps::abandons == 1,
          "exception message captured and capture abandoned");

    CHECK(gr::registry_find(graphs, 1, 4) != nullptr, "registry_find finds recorded key");
    CHECK(gr::registry_find(graphs, 2, 8) == nullptr, "registry_find returns nullptr for missing key");
    CHECK(gr::registry_launch(graphs, stream, 1, "decode", 4, 100, err), "registry_launch succeeds");
    CHECK(!gr::registry_launch(graphs, stream, 9, "prefill", 16, 100, err) &&
              err.find("prefill n=16") != std::string::npos,
          "registry_launch missing key reports formatted error");
}

// ----------------------------------------------------------------------------- 3. vmm_range_b70
struct MockVmmOps64K {
    inline static int probe_calls = 0;
    inline static int gran_calls = 0;
    inline static int deletes = 0;
    inline static int attaches = 0;
    inline static int detaches = 0;
    inline static int frees = 0;
    inline static size_t last_reserve_bytes = 0;
    inline static vr::ChunkHandle next_handle = 100;
    inline static bool fail_attach = false;

    static bool vmem_supported() {
        ++probe_calls;
        return true;
    }
    static size_t vmem_granularity() {
        ++gran_calls;
        return size_t(64) << 10;  // 64 KiB -> rounds to 2 MiB
    }
    static vr::ChunkHandle vmem_new(size_t) { return next_handle++; }
    static void vmem_delete(vr::ChunkHandle) { ++deletes; }
    static void* vmem_reserve(size_t bytes) {
        last_reserve_bytes = bytes;
        return reinterpret_cast<void*>(uintptr_t(0x20000000));
    }
    static void vmem_free(void*, size_t) { ++frees; }
    static bool vmem_attach(vr::ChunkHandle, void*, size_t) {
        if (fail_attach) return false;
        ++attaches;
        return true;
    }
    static bool vmem_detach(void*, size_t) {
        ++detaches;
        return true;
    }
};

struct MockVmmOps4M {
    static bool vmem_supported() { return true; }
    static size_t vmem_granularity() { return size_t(4) << 20; }
};

struct MockVmmOpsOff {
    static bool vmem_supported() { return false; }
    static size_t vmem_granularity() { return 0; }
    static vr::ChunkHandle vmem_new(size_t) { return 1; }
};

void test_vmm_range() {
    // 64 KiB device gran rounds up to kMinChunk = 2 MiB; probe cached once
    CHECK(vr::kMinChunk == (uint64_t(2) << 20), "kMinChunk is 2 MiB");
    CHECK(vr::available<MockVmmOps64K>(), "64K ops available");
    CHECK(vr::granularity<MockVmmOps64K>() == vr::kMinChunk, "64 KiB rounded to 2 MiB");
    CHECK(!vr::large_pages<MockVmmOps64K>(), "64 KiB is not large_pages");
    CHECK(MockVmmOps64K::probe_calls == 1 && MockVmmOps64K::gran_calls == 1,
          "API probe cached by call_once");

    // 4 MiB device gran stays 4 MiB and marks large_pages=true
    CHECK(vr::granularity<MockVmmOps4M>() == (uint64_t(4) << 20), "4 MiB granularity preserved");
    CHECK(vr::large_pages<MockVmmOps4M>(), "4 MiB reports large_pages=true");

    // Unsupported ops
    CHECK(!vr::available<MockVmmOpsOff>() && vr::granularity<MockVmmOpsOff>() == 0 &&
              vr::chunk_new<MockVmmOpsOff>() == 0,
          "unsupported VMM reports unavailable");

    // VmmRange lifecycle: reserve -> map_one -> commit_run -> unmap -> release
    unsigned long long base = 0;
    std::vector<vr::ChunkHandle> handles;
    CHECK(!vr::range_reserve<MockVmmOps64K>(base, handles, 0), "reserve 0 bytes fails");
    CHECK(vr::range_reserve<MockVmmOps64K>(base, handles, (uint64_t(5) << 20)), "reserve 5 MiB succeeds");
    CHECK(handles.size() == 3 && MockVmmOps64K::last_reserve_bytes == (size_t(6) << 20),
          "5 MiB rounds up to 3 x 2 MiB chunks");
    CHECK(vr::range_mapped_count(handles) == 0, "initially 0 chunks mapped");

    const vr::ChunkHandle c0 = vr::chunk_new<MockVmmOps64K>();
    const vr::ChunkHandle c1 = vr::chunk_new<MockVmmOps64K>();
    const vr::ChunkHandle c2 = vr::chunk_new<MockVmmOps64K>();
    CHECK(vr::range_map_one<MockVmmOps64K>(base, handles, 0, c0), "map chunk 0 succeeds");
    CHECK(vr::range_map_one<MockVmmOps64K>(base, handles, 1, c1), "map chunk 1 succeeds");
    CHECK(vr::range_mapped_count(handles) == 2, "2 chunks mapped");

    // commit_run success keeps mappings
    CHECK(vr::range_commit_run<MockVmmOps64K>(base, handles, 0, 2, [](int64_t lo, int64_t hi) {
              return lo == 0 && hi == 2;
          }),
          "commit_run success returns true");
    CHECK(vr::range_mapped_count(handles) == 2, "commit_run success preserves mappings");

    // commit_run failure unmaps & frees [1, 3)
    CHECK(vr::range_map_one<MockVmmOps64K>(base, handles, 2, c2), "map chunk 2 succeeds");
    CHECK(!vr::range_commit_run<MockVmmOps64K>(base, handles, 1, 3, [](int64_t, int64_t) { return false; }),
          "commit_run failure returns false");
    CHECK(vr::range_mapped_count(handles) == 1 && handles[0] == c0 && handles[1] == 0 && handles[2] == 0,
          "commit_run failure rolled back [1, 3)");
    CHECK(MockVmmOps64K::deletes == 2, "rolled-back chunks freed");

    // Unmap out of range returns 0; valid unmap returns handle
    CHECK(vr::range_unmap<MockVmmOps64K>(base, handles, -1) == 0, "negative unmap returns 0");
    CHECK(vr::range_unmap<MockVmmOps64K>(base, handles, 0) == c0, "unmap 0 returns c0");
    CHECK(vr::range_mapped_count(handles) == 0, "0 chunks mapped after unmap");
    vr::chunk_free<MockVmmOps64K>(c0);

    // Re-map chunk 2 and release entire range
    const vr::ChunkHandle c3 = vr::chunk_new<MockVmmOps64K>();
    CHECK(vr::range_map_one<MockVmmOps64K>(base, handles, 2, c3), "map chunk 2 before release");
    vr::range_release<MockVmmOps64K>(base, handles);
    CHECK(base == 0 && handles.empty() && MockVmmOps64K::frees == 1 && MockVmmOps64K::deletes == 4,
          "range_release unmaps, deletes chunks, and frees virtual range");
}

// ----------------------------------------------------------------------------- 4. watchdog_b70
void test_watchdog_stall_hook() {
    wd::register_stall_hook(nullptr);
    wd::stall_hook_running().clear();

    // No hook registered: run_stall_hook is safe and does not latch guard
    wd::run_stall_hook();
    CHECK(!wd::stall_hook_running().test_and_set(), "no-hook run_stall_hook leaves guard clear");
    wd::stall_hook_running().clear();

    // Re-entrant hook invocation is blocked by atomic_flag
    int calls = 0;
    wd::register_stall_hook([&]() {
        ++calls;
        wd::run_stall_hook();  // re-entrant call must be suppressed
    });
    wd::run_stall_hook();
    wd::run_stall_hook();  // subsequent call also suppressed until cleared
    CHECK(calls == 1, "stall hook ran exactly once under re-entrancy and repeat call");

    // Throwing hook is caught cleanly
    wd::stall_hook_running().clear();
    bool threw_inside = false;
    wd::register_stall_hook([&]() {
        threw_inside = true;
        throw std::runtime_error("disk full");
    });
    wd::run_stall_hook();
    CHECK(threw_inside, "throwing stall hook caught without propagating");

    wd::register_stall_hook(nullptr);
    wd::stall_hook_running().clear();

    // Formatting helpers
    CHECK(wd::format_stage_text("decode", 12, -1) == "decode 12", "format_stage_text without chunk");
    CHECK(wd::format_stage_text("prefill", 3, 256) == "prefill 3 of the prompt chunk from token 256",
          "format_stage_text with chunk");
    char bits[16] = {};
    wd::format_pipeline_bits(1 | 4 | 32, bits);
    CHECK(std::strcmp(bits, "R-F--V") == 0, "format_pipeline_bits renders bitmask");
}

// ----------------------------------------------------------------------------- 5. device_runtime_ext_b70
void test_device_runtime_ext() {
    // ArenaBookkeeper cursor, alignment, capacity, overflow
    CHECK(dre::ArenaBookkeeper::is_power_of_two(1) && dre::ArenaBookkeeper::is_power_of_two(256) &&
              !dre::ArenaBookkeeper::is_power_of_two(0) && !dre::ArenaBookkeeper::is_power_of_two(48),
          "is_power_of_two validates alignments");

    void* base = reinterpret_cast<void*>(uintptr_t(0x100000));
    dre::ArenaBookkeeper arena(base, 1024);
    const auto r1 = arena.bump(1, 16);
    CHECK(r1.error == nullptr && r1.ptr == base && arena.used() == 1 && arena.remaining() == 1023,
          "first bump starts at base");

    const auto r2 = arena.bump(16, 64);
    CHECK(r2.error == nullptr && r2.ptr == reinterpret_cast<void*>(uintptr_t(0x100040)) && arena.used() == 80,
          "second bump aligns cursor to 64 bytes");

    const auto r3 = arena.bump(944, 1);
    CHECK(r3.error == nullptr && arena.used() == 1024 && arena.remaining() == 0, "exact-capacity bump succeeds");

    const auto r4 = arena.bump(1, 1);
    CHECK(r4.error != nullptr && r4.ptr == nullptr && arena.used() == 1024, "overflow bump fails cleanly");

    const std::string ovf = dre::ArenaBookkeeper::format_overflow_error(512, 256, 800, 1024);
    CHECK(ovf.find("512") != std::string::npos && ovf.find("256") != std::string::npos &&
              ovf.find("800 / 1024") != std::string::npos,
          "format_overflow_error formats sizes");

    uint64_t used = 0;
    std::string fail_msg;
    auto fail_cb = [&](const char* m) { fail_msg = m; };
    void* p = dre::arena_alloc_checked(base, 128, used, 64, 64, fail_cb);
    CHECK(p == base && used == 64 && fail_msg.empty(), "arena_alloc_checked succeeds within capacity");
    (void) dre::arena_alloc_checked(base, 128, used, 128, 64, fail_cb);
    CHECK(!fail_msg.empty(), "arena_alloc_checked invokes fail on overflow");

    // ScopedWaiter registry
    struct FakeWaiter {
        std::chrono::steady_clock::time_point since;
        const char* what;
    };
    std::mutex wmu;
    std::list<FakeWaiter> waiters;
    {
        dre::ScopedWaiter<FakeWaiter> w1(wmu, waiters, "kernel_a");
        CHECK(waiters.size() == 1 && std::strcmp(waiters.front().what, "kernel_a") == 0,
              "ScopedWaiter registers entry");
        {
            dre::ScopedWaiter<FakeWaiter> w2(wmu, waiters, "kernel_b");
            CHECK(waiters.size() == 2, "nested ScopedWaiter appends second entry");
        }
        CHECK(waiters.size() == 1, "inner ScopedWaiter unregisters on scope exit");
    }
    CHECK(waiters.empty(), "outer ScopedWaiter unregisters on scope exit");

    // DeviceInfo assembly & capability summary & unusable/no_gpu_listed formatting
    struct FakeDeviceInfo {
        int ordinal = -1;
        std::string name;
        std::string backend;
        uint32_t vendor_id = 0;
        uint32_t device_id = 0;
        std::string driver_version;
        std::string platform_version;
        uint64_t total_bytes = 0;
        uint64_t free_bytes = 0;
        bool free_bytes_known = false;
        uint32_t compute_units = 0;
        std::string pci;
        bool integrated = false;
        std::vector<size_t> subgroup_sizes;
        bool fp64 = false;
        bool host_usm = false;
        bool device_usm = false;
    };
    dre::RawDeviceFacts facts;
    facts.ordinal = 0;
    facts.name = "Arc Test GPU";
    facts.backend = dre::devrt::BackendKind::Other;
    facts.total_bytes = uint64_t(4096) << 20;
    facts.free_bytes = uint64_t(3072) << 20;
    facts.free_bytes_known = true;
    facts.compute_units = 160;
    facts.pci = "0000:03:00.0";
    facts.subgroup_sizes = {16, 32};
    facts.fp64 = true;
    facts.host_usm = true;
    facts.device_usm = true;
    const auto info = dre::assemble_device_info<FakeDeviceInfo>(facts, uint64_t(2048) << 20);
    CHECK(info.ordinal == 0 && info.total_bytes == (uint64_t(2048) << 20) && info.free_bytes <= info.total_bytes,
          "assemble_device_info applies vram_limit");
    const std::string summary = dre::format_capability_summary(info);
    CHECK(summary.find("Arc Test GPU") != std::string::npos && summary.find("sg=[16,32]") != std::string::npos &&
              summary.find("cu=160") != std::string::npos,
          "format_capability_summary renders device details");

    CHECK(dre::format_static_unusable_reason(true, true, true, {16, 32}).empty(),
          "capable device has empty unusable reason");
    CHECK(dre::format_static_unusable_reason(true, true, true, {8, 16}) == "no 32-wide sub-groups",
          "missing 32-wide subgroup rejected");
    CHECK(!dre::format_static_unusable_reason(false, true, true, {32}).empty(), "missing device USM rejected");
    CHECK(!dre::format_static_unusable_reason(true, true, false, {32}).empty(), "missing fp16 rejected");

    const std::string no_gpu = dre::build_no_gpu_listed_message({"OpenCL CPU", "Mock Platform"});
    CHECK(no_gpu.find("OpenCL CPU") != std::string::npos && no_gpu.find("Mock Platform") != std::string::npos,
          "build_no_gpu_listed_message lists discovered platforms");

    CHECK(dre::pci_matches_filter("0000:03:00.0", true, "0000:03:00.0"), "pci filter matches");
    CHECK(!dre::pci_matches_filter("0000:03:00.0", true, "0000:04:00.0"), "pci filter rejects mismatch");
}

// ----------------------------------------------------------------------------- 6. pinned_arena_driver_b70
void test_pinned_arena_driver() {
    struct MockArenaDriver {
        uint64_t primary_max = 64 << 10;
        uint64_t dev_max = 64 << 10;
        bool throw_on_prepare = false;
        bool corrupt_roundtrip = false;
        int fail_alloc_host_at = -1;
        int alloc_host_calls = 0;
        int free_host_calls = 0;
        int primary_prep = 0;
        int primary_rel = 0;
        int primary_fin = 0;
        int dev_prep = 0;
        int dev_rel = 0;
        int dev_fin = 0;
        int lock_calls = 0;
    } st;

    std::vector<int> copy_devs = {1};
    pad::DriverOps ops;
    ops.ctx = &st;
    ops.copy_devices = &copy_devs;
    ops.primary_max_alloc = [](void* c) { return static_cast<MockArenaDriver*>(c)->primary_max; };
    ops.device_max_alloc = [](void* c, int) { return static_cast<MockArenaDriver*>(c)->dev_max; };
    ops.prepare_copy_primary = [](void* c, void*, size_t) {
        auto* s = static_cast<MockArenaDriver*>(c);
        if (s->throw_on_prepare) throw std::runtime_error("reg_denied");
        ++s->primary_prep;
    };
    ops.release_copy_primary = [](void* c, void*) { ++static_cast<MockArenaDriver*>(c)->primary_rel; };
    ops.finish_primary = [](void* c) { ++static_cast<MockArenaDriver*>(c)->primary_fin; };
    ops.prepare_copy_device = [](void* c, int, void*, size_t) { ++static_cast<MockArenaDriver*>(c)->dev_prep; };
    ops.release_copy_device = [](void* c, int, void*) { ++static_cast<MockArenaDriver*>(c)->dev_rel; };
    ops.finish_device = [](void* c, int) { ++static_cast<MockArenaDriver*>(c)->dev_fin; };
    ops.alloc_host = [](void* c, size_t n) -> void* {
        auto* s = static_cast<MockArenaDriver*>(c);
        if (s->fail_alloc_host_at == s->alloc_host_calls) {
            ++s->alloc_host_calls;
            return nullptr;
        }
        ++s->alloc_host_calls;
        return new uint8_t[n]();
    };
    ops.free_host = [](void* c, void* p) {
        ++static_cast<MockArenaDriver*>(c)->free_host_calls;
        delete[] static_cast<uint8_t*>(p);
    };
    ops.alloc_device = [](void*, int, size_t n) -> uint8_t* { return new uint8_t[n](); };
    ops.free_device = [](void*, int, void* p) { delete[] static_cast<uint8_t*>(p); };
    ops.device_roundtrip = [](void* c, int, uint8_t* dev, const uint8_t* src, uint8_t* back, size_t n) {
        std::memcpy(dev, src, n);
        std::memcpy(back, dev, n);
        if (static_cast<MockArenaDriver*>(c)->corrupt_roundtrip && n > 0) back[0] ^= 0xFF;
    };
    ops.lock_resident = [](void* c, uint8_t*, uint64_t, std::string& note) {
        ++static_cast<MockArenaDriver*>(c)->lock_calls;
        note = "mock VirtualLock ok";
        return true;
    };

    // register_pieces + release_all
    std::vector<uint8_t> backing(128 << 10, 0x5Au);
    std::vector<void*> reg;
    std::vector<std::pair<void*, size_t>> pieces;
    pad::register_pieces(backing.data(), backing.size(), {64 << 10, 128 << 10}, reg, pieces, ops);
    CHECK(reg.size() == 2 && pieces.size() == 2 && st.primary_prep == 2,
          "register_pieces splits 128 KiB into 2 x 64 KiB pieces");
    pad::release_all(reg, ops);
    CHECK(reg.empty() && st.primary_rel == 2, "release_all releases all registered pieces");

    // register_on secondary GPU: success, idempotency, and corrupt probe rollback
    std::vector<std::pair<int, std::vector<void*>>> other_reg;
    std::string err;
    CHECK(pad::register_on(1, pieces, other_reg, ops, err), "register_on GPU 1 succeeds");
    CHECK(other_reg.size() == 1 && st.dev_prep == 2, "GPU 1 registered 2 pieces");
    CHECK(pad::register_on(1, pieces, other_reg, ops, err), "register_on GPU 1 idempotent");
    CHECK(st.dev_prep == 2, "idempotent register_on skips re-registration");

    st.corrupt_roundtrip = true;
    CHECK(!pad::register_on(2, pieces, other_reg, ops, err), "corrupt roundtrip probe fails register_on");
    CHECK(st.dev_rel == 2 && other_reg.size() == 1, "failed register_on rolls back device registrations");
    st.corrupt_roundtrip = false;

    // Helper struct owning all fields for ArenaView
    struct LocalArena {
        void* base = nullptr;
        uint64_t capacity = 0;
        int backing_kind = 0;
        std::string note;
        uint64_t registered_bytes = 0;
        uint64_t slice_bytes = 0;
        int registered_slices = 0;
        std::vector<uint64_t> slice_starts;
        std::vector<uint8_t*> layer_base;
        int shared_fd = -1;
        bool shared_locked = false;
        std::vector<uint64_t> bounds;
        void* map = nullptr;
        size_t map_bytes = 0;
        std::vector<void*> reg;
        std::vector<std::pair<void*, size_t>> pieces;
        std::vector<std::pair<int, std::vector<void*>>> other_reg;

        pad::ArenaView<int> view() {
            return {base, capacity, backing_kind, 2, 1, note, registered_bytes, slice_bytes, registered_slices,
                    slice_starts, layer_base, shared_fd, shared_locked, bounds, map, map_bytes, reg, pieces,
                    other_reg};
        }
    };

    // host_usm init_bounded + partial failure cleanup + teardown
    {
        LocalArena la;
        la.capacity = 16384;
        st.fail_alloc_host_at = 1;
        CHECK(!pad::init_bounded(la.view(), 16384, {0, 4096, 12288, 16384}, 256, true, {}, ops, err),
              "host_usm alloc failure at layer 1 fails");
        CHECK(la.layer_base.empty() && st.free_host_calls == 1, "layer 0 freed on layer 1 failure");
        st.fail_alloc_host_at = -1;

        CHECK(pad::init_bounded(la.view(), 16384, {0, 4096, 12288, 16384}, 256, true, {}, ops, err),
              "host_usm init_bounded succeeds");
        CHECK(la.layer_base.size() == 3 && la.registered_slices == 3 && la.base == la.layer_base[0],
              "host_usm allocated 3 per-layer blocks");
        pad::teardown(la.view(), ops);
        CHECK(st.free_host_calls == 4, "host_usm teardown frees all 3 layer blocks");
    }

    // init_private normal path + exception rollback + teardown (and Win32 ARCHI_ARENA_NO_REGISTER / legacy STRATA_*)
    {
        ScopedEnv env_noreg("ARCHI_ARENA_NO_REGISTER", nullptr);
        ScopedEnv env_noreg_legacy("STRATA_ARENA_NO_REGISTER", nullptr);
        LocalArena la;
        CHECK(!pad::init_private(la.view(), 0, {}, ops, err), "init_private rejects 0 bytes");

        st.throw_on_prepare = true;
        CHECK(!pad::init_private(la.view(), 128 << 10, {64 << 10, 128 << 10}, ops, err),
              "init_private handles prepare_copy_primary throw");
        CHECK(la.base == nullptr && err.find("reg_denied") != std::string::npos, "failed init_private unmaps cleanly");
        st.throw_on_prepare = false;

        st.primary_prep = st.primary_rel = st.primary_fin = 0;
        CHECK(pad::init_private(la.view(), 128 << 10, {64 << 10, 128 << 10}, ops, err),
              "init_private maps and registers 128 KiB");
        CHECK(la.base != nullptr && la.reg.size() == 2 && la.registered_bytes == (128 << 10),
              "init_private state populated");
        pad::teardown(la.view(), ops);
        CHECK(la.base == nullptr && st.primary_fin == 1 && st.primary_rel == 2,
              "private teardown finishes, releases, and unmaps");
    }
#if defined(_WIN32)
    {
        ScopedEnv env_noreg("ARCHI_ARENA_NO_REGISTER", "1");
        LocalArena la;
        st.lock_calls = 0;
        CHECK(pad::init_private(la.view(), 128 << 10, {}, ops, err), "ARCHI_ARENA_NO_REGISTER=1 succeeds on Win32");
        CHECK(st.lock_calls == 1 && la.registered_bytes == 0 && la.note.find("ARCHI_ARENA_NO_REGISTER") != std::string::npos,
              "ARCHI_ARENA_NO_REGISTER skips registration and locks resident");
        pad::teardown(la.view(), ops);
        CHECK(la.base == nullptr, "ARCHI_ARENA_NO_REGISTER teardown unmaps");
    }
    {   // hidden legacy spelling still works (note text names the canonical variable)
        ScopedEnv env_canon("ARCHI_ARENA_NO_REGISTER", nullptr);
        ScopedEnv env_noreg("STRATA_ARENA_NO_REGISTER", "1");
        LocalArena la;
        st.lock_calls = 0;
        CHECK(pad::init_private(la.view(), 128 << 10, {}, ops, err), "legacy STRATA_ARENA_NO_REGISTER=1 succeeds on Win32");
        CHECK(st.lock_calls == 1 && la.registered_bytes == 0 && la.note.find("ARCHI_ARENA_NO_REGISTER") != std::string::npos,
              "legacy STRATA_ARENA_NO_REGISTER skips registration");
        pad::teardown(la.view(), ops);
    }
    {   // ARCHI_ARENA_NO_REGISTER=0 wins over STRATA_ARENA_NO_REGISTER=1: registration stays on
        ScopedEnv env_canon("ARCHI_ARENA_NO_REGISTER", "0");
        ScopedEnv env_noreg("STRATA_ARENA_NO_REGISTER", "1");
        LocalArena la;
        st.lock_calls = 0;
        CHECK(pad::init_private(la.view(), 128 << 10, {64 << 10, 128 << 10}, ops, err), "ARCHI=0 overrides STRATA=1: init_private succeeds");
        CHECK(la.registered_bytes == (128 << 10) && la.note.find("registration skipped") == std::string::npos,
              "ARCHI_ARENA_NO_REGISTER=0 overrides STRATA_ARENA_NO_REGISTER=1");
        pad::teardown(la.view(), ops);
    }
#endif
}

// ----------------------------------------------------------------------------- 7. expert_source_ext_b70
struct MockGgufTensor {
    int type = 12;
    std::vector<int64_t> shape = {64, 64};
    uint64_t offset = 1024;
    const char* type_name() const { return "Q4_K"; }
};

struct MockGgufFile {
    inline static int open_count = 0;
    std::string path;
    std::map<std::string, MockGgufTensor> tensors;
    explicit MockGgufFile(const std::string& p) : path(p) {
        ++open_count;
        tensors["blk.0.ffn_gate_exps.weight"] = MockGgufTensor{12, {64, 64}, 512};
    }
    uint64_t data_start() const { return 4096; }
    uint64_t file_size() const { return 100000; }
    const MockGgufTensor* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

void test_expert_source_ext() {
    // collect_cache_complement_pairs
    struct MockCache {
        bool ok = true;
        int64_t res = 2;
        int64_t f = 2;
        bool valid() const { return ok; }
        int64_t fills() const { return f; }
        int64_t resident() const { return res; }
        int32_t slot_of(int64_t l, int64_t e) const {
            if (l == 0 && e == 1) return 10;
            if (l == 1 && e == 2) return 20;
            return -1;
        }
    } cache;
    std::vector<std::pair<int32_t, int32_t>> pairs;
    std::vector<int32_t> slots;
    std::string err;

    cache.ok = false;
    CHECK(!ese::collect_cache_complement_pairs(cache, 2, 4, -1, pairs, slots, err),
          "invalid cache rejected");
    cache.ok = true;
    cache.f = 1;
    CHECK(!ese::collect_cache_complement_pairs(cache, 2, 4, -1, pairs, slots, err),
          "partially filled cache rejected");
    cache.f = 2;
    CHECK(ese::collect_cache_complement_pairs(cache, 2, 4, -1, pairs, slots, err),
          "valid filled cache collects pairs");
    CHECK(pairs.size() == 2 && slots.size() == 2 && pairs[0] == std::make_pair(0, 1) && slots[0] == 10 &&
              pairs[1] == std::make_pair(1, 2) && slots[1] == 20,
          "collected pairs and slots match cache");

    // check_experts_gguf_cached caches file instances per path
    MockGgufFile::open_count = 0;
    struct MockProbe {
        uint64_t data_start = 0;
        uint64_t file_size = 0;
        bool found = false;
        int type = 0;
        std::string type_name;
        std::vector<int64_t> shape;
        uint64_t payload_bytes = 0;
        uint64_t offset = 0;
    };
    struct MockLayout {
        int64_t n_layers = 2;
        uint64_t total = 8192;
        uint64_t layer_offset(int64_t l) const { return static_cast<uint64_t>(l) * 4096; }
        int64_t block_of(int64_t l) const { return l + 1; }
    } lay;
    bool ok = ese::check_experts_gguf_cached<MockGgufFile, MockProbe>(
        "model.gguf", lay,
        [](const std::string&, const MockLayout&, auto&& probe_fn, std::string&) {
            MockProbe p1, p2;
            probe_fn("shard0.gguf", "blk.0.ffn_gate_exps.weight", p1);
            probe_fn("shard0.gguf", "missing.weight", p2);
            return p1.found && p1.payload_bytes == 4096 && p1.type_name == "Q4_K" && !p2.found;
        },
        [](const MockGgufTensor&) { return uint64_t(4096); }, err);
    CHECK(ok && MockGgufFile::open_count == 1, "check_experts_gguf_cached opens each shard once and populates probe");

    // Env parsers
    {
        ScopedEnv e0("STRATA_EXCHANGE_ROTATE", nullptr);
        CHECK(!ese::env_exchange_rotate(), "env_exchange_rotate false when unset");
        ScopedEnv e1("STRATA_EXCHANGE_ROTATE", "1");
        CHECK(ese::env_exchange_rotate(), "env_exchange_rotate true when 1");
    }
    (void) ese::env_cold_overlap();
    (void) ese::env_dec_batch();
    (void) ese::env_verify_device_plan();
    (void) ese::env_arena_mmap();
    (void) ese::env_arena_own_pager();
    (void) ese::env_arena_host_usm();

    // Conversion helpers
    struct SrcFill { int v; int64_t layer; int64_t e; uint8_t* dst; };
    struct DstFill { int v; int64_t layer; int64_t e; uint8_t* dst; };
    uint8_t buf_a[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    uint8_t buf_b[8] = {};
    SrcFill sf[2] = {{1, 0, 2, buf_a}, {2, 1, 3, buf_b}};
    const auto df = ese::convert_fills<DstFill>(sf, 2);
    CHECK(df.size() == 2 && df[0].e == 2 && df[1].layer == 1 && df[1].dst == buf_b, "convert_fills copies fields");

    CHECK(!ese::copy_blob_bytes(nullptr, buf_b, 8), "copy_blob_bytes rejects nullptr");
    CHECK(ese::copy_blob_bytes(buf_a, buf_b, 8) && std::memcmp(buf_a, buf_b, 8) == 0,
          "copy_blob_bytes copies exact bytes");

    struct LoadStats { uint64_t layers = 0; uint64_t bytes = 0; double seconds = 0.0; bool ok = true; std::string error; };
    struct LoadRes { bool ok = false; double seconds = 0.0; };
    const auto st_ok = ese::gguf_load_result_to_stats<LoadStats>(LoadRes{true, 1.5}, lay);
    const auto st_fail = ese::gguf_load_result_to_stats<LoadStats>(LoadRes{false, 0.0}, lay);
    CHECK(st_ok.ok && st_ok.layers == 2 && st_ok.bytes == 8192 && st_ok.seconds == 1.5,
          "gguf_load_result_to_stats success");
    CHECK(!st_fail.ok && st_fail.seconds < 0.0 && !st_fail.error.empty(), "gguf_load_result_to_stats failure");

    const auto ptrs = ese::build_layer_dst_ptrs(buf_a, lay);
    CHECK(ptrs.size() == 2 && ptrs[0] == buf_a && ptrs[1] == buf_a + 4096, "build_layer_dst_ptrs offsets");

    std::vector<std::pair<std::string, std::string>> inputs;
    ese::record_model_inputs(inputs, "pack/experts.bin", "m.gguf", lay, false,
                             [](const std::string&, const MockLayout&, int64_t, int) { return std::string(); });
    CHECK(inputs.size() == 1 && inputs[0].second == "pack/experts.bin", "record_model_inputs pack mode");
    ese::record_model_inputs(inputs, "pack/experts.bin", "m.gguf", lay, true,
                             [](const std::string&, const MockLayout&, int64_t l, int r) {
                                 return "s" + std::to_string(l) + "_" + std::to_string(r);
                             });
    CHECK(inputs.size() == 6 && inputs[0].first == "expert blk.1.ffn_gate" && inputs[5].second == "s1_2",
          "record_model_inputs gguf mode");

    struct DummyCore { void set_depth(int) {} };
    struct DummyPager {
        bool apply_host_pin_budget(const std::vector<std::pair<int32_t, int32_t>>&, uint64_t, uint64_t, uint64_t&, std::string&, bool) { return false; }
        uint64_t mapped_bytes() const { return 0; }
        bool advise_pairs(const std::pair<int32_t, int32_t>*, size_t) const { return false; }
    };
    int depth_out = 0;
    ese::router_lookahead_set_depth<DummyCore>(nullptr, depth_out, 99);
    CHECK(depth_out == 4, "router_lookahead_set_depth clamps high to 4");
    ese::router_lookahead_set_depth<DummyCore>(nullptr, depth_out, -3);
    CHECK(depth_out == 1, "router_lookahead_set_depth clamps low to 1");

    // Null-safe pager helpers
    uint64_t locked_out = 99;
    std::string psum;
    CHECK(!ese::pager_apply_host_pin_budget<DummyPager>(nullptr, {}, 0, 0, locked_out, psum, false) && locked_out == 0,
          "pager_apply_host_pin_budget handles nullptr");
    CHECK(ese::pager_mapped_bytes<DummyPager>(nullptr) == 0 && !ese::pager_advise_pairs<DummyPager>(nullptr, nullptr, 0),
          "null pager queries return 0/false");
}

// ----------------------------------------------------------------------------- 8. verify_ext_b70
void test_verify_ext() {
    // window_fits_check
    const size_t gbytes = size_t(100) << 20;
    CHECK(!ve::window_fits_check(0, 8, gbytes, [](int) { return false; }, [](size_t*, size_t*) { return true; }),
          "window_fits rejects T=0");
    CHECK(!ve::window_fits_check(9, 8, gbytes, [](int) { return false; }, [](size_t*, size_t*) { return true; }),
          "window_fits rejects T>max_t");
    CHECK(ve::window_fits_check(4, 8, gbytes, [](int) { return true; }, [](size_t*, size_t*) { return false; }),
          "window_fits true when already captured");
    CHECK(ve::window_fits_check(
              4, 8, gbytes, [](int) { return false; },
              [](size_t* f, size_t* t) {
                  *f = (size_t(150) << 20) + (size_t(64) << 20);
                  *t = size_t(512) << 20;
                  return true;
              }),
          "window_fits true at exact threshold");
    CHECK(!ve::window_fits_check(
              4, 8, gbytes, [](int) { return false; },
              [](size_t* f, size_t* t) {
                  *f = (size_t(150) << 20) + (size_t(64) << 20) - 1;
                  *t = size_t(512) << 20;
                  return true;
              }),
          "window_fits false below threshold");

    // all_resident_check
    const int32_t res_tab[12] = {-1, -1, -1, -1, 0, 1, 2, 3, 4, 5, -1, 7};
    CHECK(ve::all_resident_check(res_tab, 1, 2, 4), "layer 1 all resident");
    CHECK(!ve::all_resident_check(res_tab, 1, 3, 4), "layers [1,3) missing an expert");

    // pipelined_done_run
    struct DoneOps {
        ve::PollState ev = ve::PollState::Pending;
        ve::PollState copy = ve::PollState::Done;
        double now_ms = 0.0;
        struct Guard {};
        Guard on_device(int) const { return {}; }
        ve::PollState event_status() const { return ev; }
        ve::PollState copy_stream_status() const { return copy; }
        double clock_ms() const { return now_ms; }
        const char* last_error() const { return "copy_boom"; }
    } dops;
    std::string err;
    CHECK(!ve::pipelined_done_run(false, 4, 4, 0, 0.0, err, dops) && err.empty(), "inactive returns false");
    CHECK(!ve::pipelined_done_run(true, 3, 4, 0, 0.0, err, dops) && err.empty(), "fl_k < fl_total returns false");
    dops.now_ms = 5000.0;
    CHECK(!ve::pipelined_done_run(true, 4, 4, 0, 0.0, err, dops) && err.empty(), "pending within 20s no error");
    dops.now_ms = 25000.0;
    CHECK(!ve::pipelined_done_run(true, 4, 4, 0, 0.0, err, dops) && err.find("never finished") != std::string::npos,
          "pending > 20s sets timeout error");
    err.clear();
    dops.ev = ve::PollState::Done;
    dops.copy = ve::PollState::Done;
    CHECK(ve::pipelined_done_run(true, 4, 4, 0, 0.0, err, dops) && err.empty(), "done when ev and copy done");
    dops.copy = ve::PollState::Failed;
    CHECK(!ve::pipelined_done_run(true, 4, 4, 0, 0.0, err, dops) && err.find("copy_boom") != std::string::npos,
          "copy stream failure reported");

    // accept_handoff_rows
    float dst[12] = {};
    const float src[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    ve::accept_handoff_rows(dst, src, 1, 2, 3);
    CHECK(dst[0] == 0.0f && dst[3] == 3.0f && dst[8] == 8.0f && dst[9] == 0.0f,
          "accept_handoff_rows copies exact row slice");

    // fetch_dma_run & publish_plan_flag
    struct FlagSet {
        uint32_t* flag = nullptr;
        uint32_t value = 0;
    };
    struct DmaOps {
        int raises = 0;
        int marks = 0;
        int copies = 0;
        int host_raises = 0;
        uint32_t last_val = 0;
        void raise_flag(uint32_t* f, uint32_t v) const {
            auto* s = const_cast<DmaOps*>(this);
            ++s->raises;
            s->last_val = v;
            *f = v;
        }
        void m14_copy_mark(const void*) const { ++const_cast<DmaOps*>(this)->marks; }
        void copy_async(uint8_t* dst_p, const uint8_t* src_p, size_t n, void*) const {
            ++const_cast<DmaOps*>(this)->copies;
            std::memcpy(dst_p, src_p, n);
        }
        void launch_host_raise(void*, FlagSet* fs) const {
            ++const_cast<DmaOps*>(this)->host_raises;
            *fs->flag = fs->value;
        }
    } dma_ops;
    uint32_t flagB = 0;
    uint8_t staging[16] = {};
    uint8_t blob0[4] = {1, 2, 3, 4};
    uint8_t blob1[4] = {5, 6, 7, 8};
    const uint8_t* srcs[2] = {blob0, blob1};
    FlagSet fsets[4];
    ve::fetch_dma_run(2, &flagB, staging, reinterpret_cast<void*>(0x1), fsets, 4, srcs, 0, 4, dma_ops);
    CHECK(dma_ops.raises == 1 && flagB == 3 && dma_ops.copies == 0, "fetch_dma n=0 raises flag directly");
    ve::fetch_dma_run(5, &flagB, staging, reinterpret_cast<void*>(0x1), fsets, 4, srcs, 2, 4, dma_ops);
    CHECK(dma_ops.marks == 1 && dma_ops.copies == 2 && dma_ops.host_raises == 1 && flagB == 6 &&
              staging[0] == 1 && staging[7] == 8,
          "fetch_dma n=2 copies blobs and schedules host flag raise");

    uint32_t flagA = 0;
    ve::publish_plan_flag(&flagA, 9);
    CHECK(flagA == 10, "publish_plan_flag stores cur_layer + 1");

    // release_verifier_resources
    int g_a = 1, g_b = 2;
    int s_ext = 1, s_copy = 2;
    int ev_a = 1;
    int host_a = 1;
    int* exec_arr[1] = {&g_a};
    int* null_arr[1] = {nullptr};
    std::vector<int*> segs[1] = {{&g_b}};
    std::map<std::vector<int>, int*> empty_bm;
    void* hosts[1] = {&host_a};
    ve::ReleaseBundle<int, int*, int> bundle{
        &s_ext, &s_ext, nullptr, 0, nullptr, &s_copy, exec_arr, null_arr, null_arr, 1,
        segs, 1, nullptr, empty_bm, empty_bm, &ev_a, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, hosts, 1};
    struct RelOps {
        int g_del = 0, s_del = 0, s_sync = 0, e_del = 0, freed = 0;
        void stream_sync(int*) const { ++const_cast<RelOps*>(this)->s_sync; }
        void graph_destroy(int*) const { ++const_cast<RelOps*>(this)->g_del; }
        void free(void*) const { ++const_cast<RelOps*>(this)->freed; }
        void stream_destroy(int*) const { ++const_cast<RelOps*>(this)->s_del; }
        void event_destroy(int*) const { ++const_cast<RelOps*>(this)->e_del; }
    } rops;
    ve::release_verifier_resources(bundle, rops);
    CHECK(rops.g_del == 2 && rops.s_del == 1 && rops.s_sync == 2 && rops.e_del == 1 && rops.freed == 1,
          "release_verifier_resources destroys graphs/copy stream/event/host and preserves ext_stream");
}

// ----------------------------------------------------------------------------- 9. prefill_ext_b70
void test_prefill_ext() {
    // format_experts_path
    struct Plan {
        bool any = false;
        int64_t int8_below = INT64_MAX;
        std::vector<char> layer;
    } p;
    CHECK(pe::format_experts_path(p, "dp4a") == "FP16", "experts_path FP16 when !any");
    p.any = true;
    p.layer = {1, 1};
    CHECK(pe::format_experts_path(p, "dp4a") == "int8 (dp4a)", "experts_path pure int8");
    p.int8_below = 32;
    p.layer = {1, 0};
    const std::string ep = pe::format_experts_path(p, "dp4a");
    CHECK(ep.find("below 32 rows an expert, FP16 above") != std::string::npos &&
              ep.find("FP16 in the layers of types it lacks") != std::string::npos,
          "experts_path formats threshold and fallback layers");

    // own_mode with force slot
    pe::set_gdn_own_force(0);
    CHECK(pe::own_mode() == 0, "own_mode forced 0");
    pe::set_gdn_own_force(1);
    CHECK(pe::own_mode() == 1, "own_mode forced 1");
    pe::set_gdn_own_force(2);
    CHECK(pe::own_mode() == 2, "own_mode forced 2");
    pe::set_gdn_own_force(-1);

    // moe_own_on override & env
    pe::set_moe_own_override(0);
    CHECK(!pe::moe_own_on(1), "moe_own_on forced off");
    pe::set_moe_own_override(1);
    CHECK(pe::moe_own_on(1), "moe_own_on forced on");
    pe::set_moe_own_override(-1);
    {
        ScopedEnv e_own("STRATA_PREFILL_MOE_OWN", "1");
        ScopedEnv e_mask("STRATA_PREFILL_MOE_MASK", "5");  // bits 0 and 2
        CHECK(pe::moe_own_on(1) && !pe::moe_own_on(2) && pe::moe_own_on(4), "moe_own_on respects bitmask");
    }
    {
        ScopedEnv e_own("STRATA_PREFILL_MOE_OWN", "0");
        CHECK(!pe::moe_own_on(1), "STRATA_PREFILL_MOE_OWN=0 disables moe_own_on");
    }

    // prep_own_on
    {
        ScopedEnv e_m52("STRATA_M52_OWN", "0");
        CHECK(!pe::prep_own_on(1), "STRATA_M52_OWN=0 disables prep_own_on");
    }
    {
        ScopedEnv e_m52("STRATA_M52_OWN", "1");
        ScopedEnv e_own("STRATA_PREFILL_PREP_OWN", "1");
        ScopedEnv e_mask("STRATA_PREFILL_PREP_MASK", "2");
        CHECK(!pe::prep_own_on(1) && pe::prep_own_on(2), "prep_own_on respects mask");
    }

    // gdn_lane_ok
    {
        ScopedEnv e_lane("STRATA_GDN_REC_LANE", "0");
        CHECK(!pe::gdn_lane_ok(true, []() { return true; }, []() { return true; }),
              "STRATA_GDN_REC_LANE=0 disables gdn_lane_ok");
    }
    {
        ScopedEnv e_lane("STRATA_GDN_REC_LANE", nullptr);
        CHECK(!pe::gdn_lane_ok(true, []() { return false; }, []() { return true; }),
              "gdn_lane_ok false when eu_simd < 16");
        CHECK(pe::gdn_lane_ok(true, []() { return true; }, []() { return true; }),
              "gdn_lane_ok true when simd ok and buildable");
        CHECK(!pe::gdn_lane_ok(true, []() { return true; }, []() { return false; }),
              "gdn_lane_ok false when not buildable");
    }

    // gdn_recurrence_dispatch
    struct GdnOps {
        bool rec_ok = true;
        bool norm_ok = true;
        bool fused_ok = true;
        bool state_ok = true;
        int called_rec = 0, called_norm = 0, called_fused = 0, called_state = 0, called_leg_rec = 0, called_leg_norm = 0;
        bool own_state_only() { ++called_state; return state_ok; }
        bool own_fused() { ++called_fused; return fused_ok; }
        bool own_rec() { ++called_rec; return rec_ok; }
        bool own_norm() { ++called_norm; return norm_ok; }
        void legacy_rec() { ++called_leg_rec; }
        void legacy_norm() { ++called_leg_norm; }
    } gops;
    CHECK(pe::gdn_recurrence_dispatch<true>(false, true, true, gops) == -1, "lane_ok=false returns -1");
    pe::set_gdn_own_force(2);
    gops.norm_ok = false;
    CHECK(pe::gdn_recurrence_dispatch<false>(true, true, true, gops) == -2, "KeepLegacy=false norm fail returns -2");
    gops.rec_ok = false;
    CHECK(pe::gdn_recurrence_dispatch<false>(true, true, true, gops) == -3, "KeepLegacy=false rec fail returns -3");
    CHECK(pe::gdn_recurrence_dispatch<true>(true, true, true, gops) == 0 && gops.called_leg_rec == 1 &&
              gops.called_leg_norm == 1,
          "KeepLegacy=true falls back to legacy rec+norm");
    pe::set_gdn_own_force(-1);
}

// ----------------------------------------------------------------------------- 10. mls_ext_b70
struct MockMtpOps {
    static constexpr int kCoupledHistCap = 8;
    inline static int syncs = 0;
    inline static int g_del = 0;
    inline static int e_del = 0;
    inline static int s_del = 0;
    inline static int frees = 0;
    static void reset() { syncs = g_del = e_del = s_del = frees = 0; }
    static void stream_sync(void*) { ++syncs; }
    static void graph_destroy(void*) { ++g_del; }
    static void event_destroy(void*) { ++e_del; }
    static void stream_destroy(void*) { ++s_del; }
    static void free(void*) { ++frees; }
    static int coupled_hist_len(int penalty_last_n, int cap) {
        return penalty_last_n < 0 ? 0 : (penalty_last_n > cap ? cap : penalty_last_n);
    }
    static void coupled_hist_base(const int32_t* tail, int64_t n_tail, int32_t next, int h, int32_t* dst) {
        if (h <= 0) return;
        for (int i = 0; i < h - 1; ++i) {
            const int64_t idx = n_tail - (h - 1) + i;
            dst[i] = idx >= 0 ? tail[idx] : -1;
        }
        dst[h - 1] = next;
    }
};

void test_mls_ext() {
    // MtpDrafter teardown, sampling, history, staging guard
    struct SamplerParams {
        bool greedy = false;
        float temperature = 0.8f;
        int penalty_last_n = 4;
    };
    struct FakeMtp {
        void* cs = nullptr;
        void* side = nullptr;
        std::array<void*, 2> prefill_exec = {};
        std::array<void*, 2> prefill_dev_exec = {};
        std::array<void*, 2> round_exec = {};
        std::array<void*, 2> step_exec = {};
        std::array<void*, 2> round_exec_c = {};
        std::array<void*, 2> step_exec_c = {};
        void* pf_dev = nullptr;
        void* pf_ev = nullptr;
        void* pf_host = nullptr;
        void* cparams = nullptr;
        void* cring = nullptr;
        void* dinv = nullptr;
        void* cscratch = nullptr;
        SamplerParams* h_cparams = nullptr;
        int32_t* h_chist = nullptr;
        void* ev_chain = nullptr;
        std::array<void*, 2> ev_step = {};
        void* h_force = nullptr;
        bool owns_weights = false;
        void* dense = nullptr;
        void* experts = nullptr;
        void* state_arena = nullptr;
        void* arena = nullptr;
        void* head_logits = nullptr;
        bool owns_draft_head = false;
        void* dhead = nullptr;
        void* dvocab = nullptr;
        void* h_tok = nullptr;
        void* h_step = nullptr;
        void* h_pos = nullptr;
        void* h_row = nullptr;
        void* h_out = nullptr;
        void* h_prob = nullptr;
        bool coupled_ok = true;
        bool coupled_active = false;
        void* staging_slab = nullptr;
        size_t staging_slab_bytes = 0;
        void* staging_events = nullptr;
        size_t staging_event_count = 0;
    } mtp;

    SamplerParams host_sp{};
    int32_t host_hist[MockMtpOps::kCoupledHistCap] = {};
    mtp.h_cparams = &host_sp;
    mtp.h_chist = host_hist;

    // Sampling & history
    me::mtp_set_draft_sampling<MockMtpOps>(mtp, SamplerParams{true, 0.8f, 4});
    CHECK(!mtp.coupled_active, "greedy sampling disables coupled_active");
    me::mtp_set_draft_sampling<MockMtpOps>(mtp, SamplerParams{false, 0.7f, 4});
    CHECK(mtp.coupled_active && host_sp.temperature == 0.7f && host_hist[0] == -1 && host_hist[7] == -1,
          "stochastic sampling activates coupled_active and clears history to -1");

    const int32_t tail[3] = {10, 20, 30};
    me::mtp_set_draft_history<MockMtpOps>(mtp, tail, 3, 40);
    CHECK(host_hist[4] == 10 && host_hist[5] == 20 && host_hist[6] == 30 && host_hist[7] == 40,
          "mtp_set_draft_history writes tail + next into end of history buffer");

    // Staging guard clears on exit
    int dummy = 0;
    mtp.staging_slab = &dummy;
    mtp.staging_slab_bytes = 4096;
    mtp.staging_events = &dummy;
    mtp.staging_event_count = 2;
    const int ret = me::mtp_clear_staging_guard(mtp, []() { return 77; });
    CHECK(ret == 77 && mtp.staging_slab == nullptr && mtp.staging_slab_bytes == 0 &&
              mtp.staging_events == nullptr && mtp.staging_event_count == 0,
          "mtp_clear_staging_guard clears staging state on return");

    // Teardown respects owns_weights / owns_draft_head
    MockMtpOps::reset();
    mtp.cs = &dummy;
    mtp.side = &dummy;
    mtp.prefill_exec[0] = &dummy;
    mtp.round_exec[1] = &dummy;
    mtp.ev_chain = &dummy;
    mtp.ev_step[0] = &dummy;
    mtp.dense = &dummy;
    mtp.experts = &dummy;
    mtp.owns_weights = false;
    mtp.dhead = &dummy;
    mtp.owns_draft_head = true;
    mtp.h_tok = &dummy;
    mtp.h_cparams = nullptr;
    mtp.h_chist = nullptr;
    me::mtp_destroy<MockMtpOps>(mtp);
    CHECK(MockMtpOps::syncs == 1 && MockMtpOps::g_del == 2 && MockMtpOps::e_del == 2 && MockMtpOps::s_del == 2 &&
              MockMtpOps::frees == 2,
          "mtp_destroy releases owned resources and skips unowned weights");

    // to_ll_geom
    struct InGeom {
        int64_t n_layers = 32, n_embd = 4096, n_ff = 14336, hc = 4, hc_lr = 16, n_expert = 64, qsa_interval = 4;
        int64_t n_head = 32, n_head_kv = 8, head_dim = 128, idx_q_heads = 4, idx_key_dim = 64;
        int64_t ssm_conv_channels = 2048, ssm_value_dim = 4096, ssm_v_heads = 32, ssm_state_size = 128, ssm_d_conv = 4;
    };
    struct OutGeom {
        int64_t n_layers, n_embd, n_ff, hc, hc_lr, n_expert, qsa_interval;
        int64_t n_head, n_head_kv, head_dim, idx_q_heads, idx_key_dim;
        int64_t ssm_conv_channels, ssm_value_dim, ssm_v_heads, ssm_state_size, ssm_d_conv;
    };
    const InGeom ig;
    const auto og = me::to_ll_geom<OutGeom>(ig);
    CHECK(og.n_layers == 32 && og.n_embd == 4096 && og.n_expert == 64 && og.head_dim == 128 &&
              og.ssm_d_conv == 4 && og.idx_key_dim == 64,
          "to_ll_geom copies all geometry fields");

    // LayerRuntimeFlags & current_kv_runtime_cfg
    me::LayerRuntimeFlags flags;
    CHECK(flags.shared_early && !flags.fused_gr && me::LayerRuntimeFlags::kv_resident_min() == 20480,
          "LayerRuntimeFlags defaults");
    flags.set_kv_resident(-10);
    CHECK(flags.kv_resident == 0, "negative kv_resident clamped to 0");
    flags.set_kv_resident(32768);
    flags.set_kv_int8(true);
    flags.set_kv_int8_rotate(true);
    struct ElasticReg { bool enabled = false; int64_t init_cells = 1024; } ereg;
    me::set_kv_elastic(ereg, true, 4096, true);
    CHECK(ereg.enabled && ereg.init_cells == 4096, "set_kv_elastic enables when VMM available");
    struct KvCfg {
        int64_t kv_resident, kv_resident_min, kv_elastic_init;
        bool ring_off, main_off, kv_elastic, kv_hybrid, kv_int8, kv_int8_rot, kv_q4;
    };
    const auto cfg = flags.current_kv_runtime_cfg<KvCfg>(ereg);
    CHECK(cfg.kv_resident == 32768 && cfg.kv_elastic && cfg.kv_elastic_init == 4096 && cfg.kv_int8 && cfg.kv_int8_rot,
          "current_kv_runtime_cfg captures flags and elastic state");

    // session_release_rope
    struct FakeQsaState {
        bool owns_rope = false;
        void* cos_tab = nullptr;
    };
    FakeQsaState qstates[4];
    qstates[1] = {true, reinterpret_cast<void*>(0x111)};
    qstates[2] = {false, reinterpret_cast<void*>(0x222)};
    qstates[3] = {true, reinterpret_cast<void*>(0x333)};
    struct FakeSession {
        FakeQsaState* qsa_states = nullptr;
        int64_t qsa_ord0 = 1;
        int64_t qsa_alloc = 3;
    } sess{qstates, 1, 3};
    std::vector<void*> released_ropes;
    me::session_release_rope(sess, [&](void* p) { released_ropes.push_back(p); });
    CHECK(released_ropes.size() == 2 && released_ropes[0] == reinterpret_cast<void*>(0x111) &&
              released_ropes[1] == reinterpret_cast<void*>(0x333) && !qstates[1].owns_rope && !qstates[3].owns_rope,
          "session_release_rope frees owned cos_tabs and clears ownership flags");
}

// ----------------------------------------------------------------------------- 11. generate_ext_b70
void test_generate_ext() {
    // vram_free_note
    CHECK(ge::vram_free_note([](size_t*, size_t*) { return false; }).empty(),
          "vram_free_note empty when mem_info fails");
    const std::string vn = ge::vram_free_note([](size_t* f, size_t* t) {
        *f = size_t(1024) << 20;
        *t = size_t(4096) << 20;
        return true;
    });
    CHECK(vn == " (1024 MiB of 4096 MiB VRAM free on this GPU)", "vram_free_note formats MiB note");

    // chain_tail
    struct FakeSuffix {
        std::vector<int32_t> h;
        const std::vector<int32_t>& history() const { return h; }
    } sfx;
    for (int32_t i = 0; i < 80; ++i) sfx.h.push_back(i);
    const int32_t pending[4] = {1000, 1001, 1002, 1003};
    std::vector<int32_t> tail;
    const int n_tail = ge::chain_tail(sfx, pending, 4, tail);
    CHECK(n_tail == 64 && tail.size() == 64 && tail.front() == 20 && tail[59] == 79 && tail[60] == 1000 &&
              tail[63] == 1003,
          "chain_tail caps to 64 tokens keeping most recent history + pending");

    // stage_text
    struct Progress {
        std::atomic<const char*> where{"decode"};
        std::atomic<int64_t> detail{42};
        std::atomic<int64_t> chunk{-1};
    } prog;
    CHECK(ge::stage_text(prog) == "decode 42", "stage_text without chunk");
    prog.where.store("prefill");
    prog.detail.store(7);
    prog.chunk.store(512);
    CHECK(ge::stage_text(prog) == "prefill 7 of the prompt chunk from token 512", "stage_text with chunk");

    // fnv1a
    CHECK(ge::fnv1a("", 0) == 1469598103934665603ull, "fnv1a empty matches offset basis");
    const uint64_t exp_a = (1469598103934665603ull ^ uint64_t('a')) * 1099511628211ull;
    CHECK(ge::fnv1a("a", 1) == exp_a, "fnv1a single byte matches formula");
    CHECK(ge::fnv1a("bar", 3, ge::fnv1a("foo", 3)) == ge::fnv1a("foobar", 6),
          "fnv1a incremental chaining matches contiguous hash");
    CHECK(ge::fnv1a("abc", 3) != ge::fnv1a("abd", 3), "fnv1a distinguishes inputs");

    // adapt_cuts_windows
    struct Fmt { bool had_gu = false; int gu_type = 12; };
    struct Lay { bool native = true; std::vector<Fmt> fmt; } lay;
    lay.native = false;
    CHECK(ge::adapt_layout_cuts_windows(lay, [](const Fmt&) { return true; }),
          "adapt_layout_cuts_windows true for non-native layout");
    lay.native = true;
    lay.fmt = {{false, 12}};
    CHECK(!ge::adapt_layout_cuts_windows(lay, [](const Fmt&) { return true; }),
          "adapt_layout_cuts_windows false for canonical non-hadamard native layout");
    lay.fmt = {{true, 12}};
    CHECK(ge::adapt_layout_cuts_windows(lay, [](const Fmt&) { return true; }),
          "adapt_layout_cuts_windows true for hadamard non-trellis layer");
    lay.fmt = {{true, 145}};
    CHECK(!ge::adapt_layout_cuts_windows(lay, [](const Fmt&) { return true; }),
          "adapt_layout_cuts_windows false for trellis hadamard layer");
    CHECK(!ge::adapt_cuts_windows([&]() -> const Lay& { return lay; }, [](const Fmt&) { return true; }),
          "adapt_cuts_windows caches initial layout decision");

    // conv_state_sizes
    struct ConvSizes { int64_t state_bytes = 0; int64_t conv_bytes = 0; };
    struct MiniGeom { int64_t d = 128; } mg;
    const auto csz = ge::conv_state_sizes<ConvSizes>(mg, [](const MiniGeom& g, ConvSizes& z, std::string&) {
        z.state_bytes = g.d * 16;
        z.conv_bytes = g.d * 4;
    });
    CHECK(csz.state_bytes == 2048 && csz.conv_bytes == 512, "conv_state_sizes delegates and returns Sizes");
}

}  // namespace

int main() {
    test_gpu_runtime_core();
    test_graph_registry();
    test_vmm_range();
    test_watchdog_stall_hook();
    test_device_runtime_ext();
    test_pinned_arena_driver();
    test_expert_source_ext();
    test_verify_ext();
    test_prefill_ext();
    test_mls_ext();
    test_generate_ext();
    std::printf("m16_host_runtime_test: PASS=%d FAIL=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
