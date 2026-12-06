// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
#pragma once

#include "memory/expert_source_m19_b70.hpp"
#include "runtime/core_adapters_m19_b70.hpp"

#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

inline void run_m19_batch3_tests(int& passed, int& failed) {
    auto check = [&](bool cond, const char* name) {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "FAIL [m19_batch3]: %s\n", name);
        }
    };

    namespace ca19 = archi_own::core_adapters_m19_b70;
    namespace e19 = archi_own::expert_source_m19_b70;

    // 1-3: map_event_status
    {
        enum class SrcSt { Done, Pending, Failed };
        enum class DstSt { Done, Pending, Failed };
        check(ca19::map_event_status<DstSt>(SrcSt::Done, SrcSt::Done, SrcSt::Pending) == DstSt::Done,
              "map_event_status maps Done");
        check(ca19::map_event_status<DstSt>(SrcSt::Pending, SrcSt::Done, SrcSt::Pending) == DstSt::Pending,
              "map_event_status maps Pending");
        check(ca19::map_event_status<DstSt>(SrcSt::Failed, SrcSt::Done, SrcSt::Pending) == DstSt::Failed,
              "map_event_status maps Failed");
    }

    // 4-8: build_weight_load_options & apply_weight_load_result & find_weight_ref
    {
        struct MockOpts {
            bool skip_final_device_sync = false;
            void* borrowed_slab = nullptr;
            size_t borrowed_slab_bytes = 0;
            const uint64_t* borrowed_events = nullptr;
            size_t borrowed_event_count = 0;
        };
        struct MockBorrowed {
            void* slab = nullptr;
            size_t slab_bytes = 0;
            const uint64_t* events = nullptr;
            size_t event_count = 0;
        };
        int dummy_slab = 0;
        uint64_t dummy_evs[2] = {1, 2};
        const MockBorrowed bv{&dummy_slab, 4096, dummy_evs, 2};
        const auto lo = ca19::build_weight_load_options<MockOpts>(&bv, true);
        check(lo.skip_final_device_sync && lo.borrowed_slab == &dummy_slab &&
                  lo.borrowed_slab_bytes == 4096 && lo.borrowed_events == dummy_evs && lo.borrowed_event_count == 2,
              "build_weight_load_options forwards borrowed staging view");
        const auto lo_null = ca19::build_weight_load_options<MockOpts>(static_cast<const MockBorrowed*>(nullptr), false);
        check(!lo_null.skip_final_device_sync && lo_null.borrowed_slab == nullptr && lo_null.borrowed_event_count == 0,
              "build_weight_load_options handles null staging");

        struct MockEntry { std::string name; size_t off; };
        struct MockRef { const uint8_t* ptr = nullptr; };
        struct MockStats { bool started = false; size_t tensors = 0; size_t re_rounded = 0; uint64_t bytes_saved = 0; uint64_t arena_bytes = 0; double read_ms = 0; double upload_ms = 0; };
        struct MockReport { size_t tensors = 0; size_t re_rounded = 0; uint64_t bytes_saved = 0; uint64_t arena_bytes = 0; double read_ms = 0; double upload_ms = 0; };
        std::map<std::string, MockRef> table;
        table["stale"] = MockRef{nullptr};
        MockReport rep{};
        std::vector<MockEntry> entries = {{"w0", 16}, {"w1", 32}};
        uint8_t arena[64] = {};
        ca19::apply_weight_load_result<MockRef, int>(
            MockStats{false, 2, 1, 10, 64, 1.5, 2.5}, entries, arena, table, rep,
            [](const MockEntry& e, const uint8_t* b) { return MockRef{b + e.off}; });
        check(table.count("stale") == 1 && rep.tensors == 0, "apply_weight_load_result no-op when !started");
        ca19::apply_weight_load_result<MockRef, int>(
            MockStats{true, 2, 1, 10, 64, 1.5, 2.5}, entries, arena, table, rep,
            [](const MockEntry& e, const uint8_t* b) { return MockRef{b + e.off}; });
        check(table.count("stale") == 0 && table.size() == 2 &&
                  ca19::find_weight_ref(table, "w0")->ptr == arena + 16 &&
                  ca19::find_weight_ref(table, "missing") == nullptr &&
                  rep.tensors == 2 && rep.re_rounded == 1 && rep.bytes_saved == 10 && rep.arena_bytes == 64,
              "apply_weight_load_result populates table and report when started");
    }

    // 9-14: NativeDense helpers
    {
        struct MockTensor { uint64_t offset; };
        struct MockGguf {
            std::string p = "shard0.gguf";
            std::vector<uint8_t> buf = std::vector<uint8_t>(128, 0);
            std::vector<MockTensor> ts = {{16}};
            const std::vector<MockTensor>& tensors() const { return ts; }
            const uint8_t* tensor_data(const MockTensor& t) const { return buf.data() + 32 + t.offset; }
            uint64_t data_start() const { return 32; }
            uint64_t file_size() const { return buf.size(); }
            const std::string& path() const { return p; }
        } mg;
        struct MockShard { std::string path; const uint8_t* base; size_t size; };
        const auto sf = ca19::build_shard_file<MockShard>(mg);
        check(sf.path == "shard0.gguf" && sf.base == mg.buf.data() && sf.size == 128,
              "build_shard_file recovers base pointer from first tensor");

        int post_called = 0;
        ca19::dispatch_native_post_op(nullptr, 4, 8, 1, 1, 2,
                                      [&](void*, int, int) { post_called = 1; },
                                      [&](void*, int, int) { post_called = 2; });
        check(post_called == 1, "dispatch_native_post_op routes q6k");
        ca19::dispatch_native_post_op(nullptr, 4, 8, 2, 1, 2,
                                      [&](void*, int, int) { post_called = 1; },
                                      [&](void*, int, int) { post_called = 2; });
        check(post_called == 2, "dispatch_native_post_op routes q8");
        ca19::dispatch_native_post_op(nullptr, 4, 8, 0, 1, 2,
                                      [&](void*, int, int) { post_called = 9; },
                                      [&](void*, int, int) { post_called = 9; });
        check(post_called == 2, "dispatch_native_post_op ignores none");

        int d0 = 0, d1 = 0, d2 = 0, d3 = 0, s0 = 0, s1 = 0;
        void* hc_sc[4] = {&s0, &s1, nullptr, nullptr};
        std::vector<void*> loose = {&d3};
        std::vector<void*> freed;
        ca19::destroy_native_dense(&d0, &d1, &d2, loose, true, hc_sc, [&](void* p) { freed.push_back(p); });
        check(freed.size() == 8 && hc_sc[0] == nullptr && hc_sc[1] == nullptr,
              "destroy_native_dense frees scratch, arenas, loose, and hc_scratch when hc_side=true");

        struct MockWRef { const void* data; const void* hc_q8; int64_t ne0; int64_t ne1; };
        uint16_t resident_buf[4] = {};
        uint16_t scratch_buf[4] = {};
        uint8_t q8_buf[4] = {};
        void* sc_slots[4] = {scratch_buf, nullptr, nullptr, nullptr};
        int dq_calls = 0;
        MockWRef w_res{resident_buf, q8_buf, 4, 2};
        check(ca19::resolve_hc_bf16_view(&w_res, 0, nullptr, sc_slots, [&](auto...) { ++dq_calls; }) == resident_buf &&
                  dq_calls == 0, "resolve_hc_bf16_view returns resident data directly");
        MockWRef w_q8{nullptr, q8_buf, 4, 2};
        check(ca19::resolve_hc_bf16_view(&w_q8, 0, nullptr, sc_slots, [&](auto...) { ++dq_calls; }) == scratch_buf &&
                  dq_calls == 1, "resolve_hc_bf16_view dequantizes into scratch slot");
        check(ca19::resolve_hc_bf16_view(&w_q8, 5, nullptr, sc_slots, [&](auto...) { ++dq_calls; }) == nullptr &&
                  dq_calls == 1, "resolve_hc_bf16_view rejects out-of-range slot");
    }

    // 15-18: NativeHead / NativeEmbed destroy helpers
    {
        int a = 0, b = 0, c = 0;
        std::vector<void*> freed;
        ca19::destroy_native_head(&a, &b, [&](void* p) { freed.push_back(p); });
        check(freed.size() == 2 && freed[0] == &a && freed[1] == &b, "destroy_native_head frees scratch then weights");
        freed.clear();
        bool joined_ran = false;
        std::thread th([&] { joined_ran = true; });
        std::vector<void*> copies = {&a, nullptr, &b};
        ca19::destroy_native_embed(th, copies, &c, [&](void* p) { freed.push_back(p); });
        check(joined_ran && !th.joinable() && freed.size() == 3 && freed[2] == &c,
              "destroy_native_embed joins thread and frees copies + host");
    }

    // 19-21: SessionAdapter hit_stage & ExpertCacheOpsFactory
    {
        struct MockMoe { int32_t* ids = nullptr; };
        struct MockBlk { float* mixed = nullptr; };
        struct MockSS { MockMoe moe; MockBlk block; int64_t k = 10; } ss;
        struct MockTH { int32_t* d_res = nullptr; int64_t n_expert = 64; int32_t* d_slot = nullptr; int32_t* d_dst = nullptr; int32_t* d_count = nullptr; int8_t* x_q8 = nullptr; float* x_scale = nullptr; uint8_t* cache_base = nullptr; int64_t blob = 1024; void* scratch = nullptr; float* hit_out = nullptr; } th;
        struct MockG { int64_t n_embd = 2560; } g;
        int order = 0;
        ca19::launch_session_hit_stage(
            ss, th, g, 2, nullptr,
            [&](auto...) { if (order == 0) order = 1; },
            [&](auto...) { if (order == 1) order = 2; },
            [&](auto...) { if (order == 2) order = 3; });
        check(order == 3, "launch_session_hit_stage invokes select -> quant -> grouped in order");
    }

    // 22-26: expert_source_m19_b70 FesGpuOpsT & PlanEnvT & SingleOpsT
    {
        struct MockGpu {
            static int& syncs() { static int v = 0; return v; }
            static int& unregs() { static int v = 0; return v; }
            static bool alloc_host(void**, size_t) { return true; }
            static void free(void*) {}
            static bool device_pointer(void**, void*) { return true; }
            static bool device_sync() { ++syncs(); return true; }
            static const char* last_error() { return "ok"; }
            static void host_unregister(void*) {}
            static bool host_register_on(int, void*, size_t) { return true; }
            static void host_unregister_on(int, void*) { ++unregs(); }
        };
        struct MockPlat {
            static void run_stall_hook() {}
            static void unlock_resident(uint8_t*, uint64_t) {}
        };
        struct MockOnDev {
            static int& last_dev() { static int v = -1; return v; }
            explicit MockOnDev(int d) { last_dev() = d; }
        };
        MockGpu::syncs() = 0; MockGpu::unregs() = 0; MockOnDev::last_dev() = -1;
        using FesGpu = e19::FesGpuOpsT<MockGpu, MockPlat, MockOnDev>;
        int p0 = 0, p1 = 0;
        FesGpu::unregister_stage(1, {&p0, &p1});
        check(MockOnDev::last_dev() == 1 && MockGpu::syncs() == 1 && MockGpu::unregs() == 2,
              "FesGpuOpsT::unregister_stage switches device, syncs, and unregisters pointers");
        check(FesGpu::gpu_error() == "ok", "FesGpuOpsT::gpu_error forwards last_error");

        struct MockLayout { uint64_t blob_bytes(int64_t l) const { return static_cast<uint64_t>(l + 1) * 1024; } };
        struct MockLayoutSrc {
            enum { kH = 2560 };
            static const MockLayout& layout() { static MockLayout l; return l; }
        };
        struct MockAct {};
        struct MockQuant {
            static int& calls() { static int v = 0; return v; }
            static void act_quant_q8_1(const float*, int, MockAct&) { ++calls(); }
        };
        MockQuant::calls() = 0;
        struct TagA {};
        e19::SingleOpsT<MockLayoutSrc, MockAct, MockQuant, TagA> sops;
        MockAct ma;
        sops.quant_act(nullptr, 16, ma);
        sops.remote_error() = "test-err";
        check(MockQuant::calls() == 1 && sops.remote_error() == "test-err",
              "SingleOpsT delegates quant_act and thread-local remote_error");

        struct MockDispatch { int64_t layers = 0; };
        struct MockPcieTimes {};
        struct MockPlanApi {
            static int64_t max_tok() { return 8; }
            static int tail_skip_rank() { return 3; }
            static int pcie_split_m(const MockPcieTimes&, bool, int f, int h) { return f + h; }
        };
        using PEnv = e19::PlanEnvT<MockDispatch, MockPcieTimes, MockPlanApi>;
        check(PEnv::max_tok() == 8 && PEnv::tail_skip_rank() == 3 &&
                  PEnv::pcie_split_m(MockPcieTimes{}, false, 2, 5) == 7,
              "PlanEnvT forwards max_tok, tail_skip_rank, and pcie_split_m");
    }
}
