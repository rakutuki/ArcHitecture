// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
#pragma once

#include "memory/pinned_sycl_ops_b70.hpp"
#include "runtime/hcw_sycl_b70.hpp"
#include "runtime/sycl_device_backend_b70.hpp"
#include "runtime/sycl_gpu_backend_b70.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

inline void run_m19_batch1_tests(int& passed, int& failed) {
    auto check = [&](bool cond, const char* name) {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "FAIL [m19_batch1]: %s\n", name);
        }
    };

    namespace sgb = archi_own::sycl_gpu_backend_b70;
    namespace sdb = archi_own::sycl_device_backend_b70;
    namespace pso = archi_own::pinned_sycl_ops_b70;
    namespace hcw = archi_own::hcw_sycl_b70;
    namespace grc = archi_own::gpu_runtime_core_b70;
    namespace gh = archi_own::gpu_host_m17_b70;

    // 1-7: sycl_gpu_backend_b70 pure host helpers
    check(sgb::select_device_ordinal(-1, 2) == 2, "select_device_ordinal negative uses current");
    check(sgb::select_device_ordinal(0, 2) == 0, "select_device_ordinal zero selects zero");
    check(sgb::select_device_ordinal(3, 0) == 3, "select_device_ordinal positive selects explicit");
    check(sgb::mhz_to_khz(2400u) == 2400000, "mhz_to_khz converts MHz to kHz");
    check(sgb::should_use_profiling_tag(true, true), "profiling tag enabled when timing=true");
    check(sgb::should_use_profiling_tag(false, false), "profiling tag enabled when marks_by_barrier=false");
    check(!sgb::should_use_profiling_tag(false, true), "barrier used when timing=false and marks_by_barrier=true");

    // 8-16: copy skip, graph node count, null graph error
    check(sgb::should_skip_copy(0), "should_skip_copy true for 0 bytes");
    check(!sgb::should_skip_copy(16), "should_skip_copy false for non-zero bytes");
    check(sgb::should_skip_copy2d(0, 10) && sgb::should_skip_copy2d(10, 0), "should_skip_copy2d true when dim is 0");
    check(!sgb::should_skip_copy2d(4, 8), "should_skip_copy2d false when both dims > 0");
    struct DummyGraph { size_t nodes = 0; };
    const DummyGraph dg{42};
    check(sgb::graph_node_count<DummyGraph>(nullptr) == 0, "graph_node_count null returns 0");
    check(sgb::graph_node_count(&dg) == 42, "graph_node_count returns stored node count");
    check(sgb::is_null_graph_error(nullptr), "is_null_graph_error true for null");
    check(std::strcmp(grc::last_error(), "graph_launch: null graph") == 0, "is_null_graph_error records error text");
    check(!sgb::is_null_graph_error(&dg), "is_null_graph_error false for non-null");

    // 17-20: gpu_host_m17_b70 / gpu_runtime_core_b70 integration
    check(gh::elapsed_check(false, true, true, true) == "event_elapsed_ms: an event was not recorded",
          "elapsed_check catches unrecorded event");
    check(gh::elapsed_check(true, true, true, false) == "event_elapsed_ms: an event was not created for timing",
          "elapsed_check catches non-timing event");
    check(gh::elapsed_check(true, true, true, true).empty(), "elapsed_check passes valid timing pair");
    check(std::fabs(gh::ns_to_ms(1'000'000ull, 3'500'000ull) - 2.5f) < 1e-5f, "ns_to_ms converts delta accurately");

    // 21-26: sycl_device_backend_b70 host error / queue / label helpers
    {
        std::mutex mu;
        std::exception_ptr ep = nullptr;
        bool threw = false;
        try {
            sdb::check_async_error(mu, ep);
        } catch (...) {
            threw = true;
        }
        check(!threw, "check_async_error no-op when empty");
        ep = std::make_exception_ptr(std::runtime_error("async boom"));
        try {
            sdb::check_async_error(mu, ep);
        } catch (const std::runtime_error& e) {
            threw = (std::string(e.what()) == "async boom");
        }
        check(threw, "check_async_error rethrows stored exception_ptr");
    }
    {
        bool ok_owned = true;
        try {
            sdb::require_owned_queue<std::runtime_error>(true);
        } catch (...) {
            ok_owned = false;
        }
        check(ok_owned, "require_owned_queue passes when owned");
        bool caught_unowned = false;
        try {
            sdb::require_owned_queue<std::runtime_error>(false);
        } catch (const std::runtime_error& e) {
            caught_unowned = std::string(e.what()).find("not owned") != std::string::npos;
        }
        check(caught_unowned, "require_owned_queue throws when not owned");
    }
    check(sdb::select_queue_drain_label(true, false) != nullptr, "select_queue_drain_label returns compute label");
    check(sdb::select_queue_drain_label(false, true) != nullptr, "select_queue_drain_label returns transfer label");

    // 27-30: pinned_sycl_ops_b70 host helpers
    {
        bool no_throw = true;
        try {
            pso::throw_if_failed<std::runtime_error>(true, "ignored");
        } catch (...) {
            no_throw = false;
        }
        check(no_throw, "throw_if_failed passes when ok=true");
        bool threw_msg = false;
        try {
            pso::throw_if_failed<std::runtime_error>(false, "pin failed");
        } catch (const std::runtime_error& e) {
            threw_msg = (std::string(e.what()) == "pin failed");
        }
        check(threw_msg, "throw_if_failed throws message when ok=false");
    }
    {
        struct MockStreamStats {
            double seconds = 0.0;
            uint64_t bytes = 0;
            uint64_t chunk = 0;
        };
        struct MockCtx {
            int opens = 0;
            int copies = 0;
            int finishes = 0;
            uint64_t copied_bytes = 0;
        } mctx;
        archi_own::pinned_arena_b70::StreamOps ops{};
        ops.ctx = &mctx;
        ops.open = [](void* x, uint64_t, std::string&) {
            ++static_cast<MockCtx*>(x)->opens;
            return true;
        };
        ops.copy = [](void* x, const uint8_t*, uint64_t n) {
            auto* c = static_cast<MockCtx*>(x);
            ++c->copies;
            c->copied_bytes += n;
        };
        ops.finish = [](void* x) { ++static_cast<MockCtx*>(x)->finishes; };
        std::vector<uint8_t> buf(4096, 7);
        const auto st = pso::stream_bandwidth_with_ops<std::runtime_error, MockStreamStats>(
            buf.data(), 4096, 1024, 2, ops);
        check(mctx.opens == 1 && mctx.copies == 12 && mctx.finishes == 3 && st.bytes == 8192 && st.chunk == 1024,
              "stream_bandwidth_with_ops executes mock copy loop");
        bool threw_invalid = false;
        try {
            (void) pso::stream_bandwidth_with_ops<std::runtime_error, MockStreamStats>(
                nullptr, 0, 0, 0, ops);
        } catch (const std::runtime_error&) {
            threw_invalid = true;
        }
        check(threw_invalid, "stream_bandwidth_with_ops throws on invalid args");
    }

    // 31-32: hcw_sycl_b70 host helpers & constants
    check(hcw::kHcwMaxLayers == archi_own::hcw_driver_b70::kHcwMaxLayers &&
              hcw::kHcwBand == archi_own::hcw_driver_b70::kHcwBand &&
              hcw::kHcwOuts == archi_own::hcw_driver_b70::kHcwOuts,
          "hcw_sycl_b70 constants match hcw_driver_b70");
    {
        archi_own::hcw_driver_b70::HcwScratchState st{};
        int dummy_q = 0;
        uint32_t dummy_ctr = 0;
        st.q = &dummy_q;
        st.ctr = &dummy_ctr;
        st.failed = true;
        int* q_out = nullptr;
        uint32_t* ctr_out = nullptr;
        bool failed_out = false;
        hcw::sync_scratch_fields(st, q_out, ctr_out, failed_out);
        check(q_out == &dummy_q && ctr_out == &dummy_ctr && failed_out,
              "sync_scratch_fields mirrors HcwScratchState fields");
    }
}
