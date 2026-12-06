// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
#pragma once

#include "runtime/generate_m19_b70.hpp"
#include "runtime/prefill_m19_b70.hpp"
#include "runtime/verify_m19_b70.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <vector>

inline void run_m19_batch4_tests(int& passed, int& failed) {
    auto check = [&](bool cond, const char* name) {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "FAIL [m19_batch4]: %s\n", name);
        }
    };

    namespace v19 = archi_own::verify_m19_b70;
    namespace g19 = archi_own::generate_m19_b70;
    namespace p19 = archi_own::prefill_m19_b70;

    // 1-6: verify_m19_b70 read_logits & wait_commit
    {
        float dst[4] = {};
        float src[4] = {1.f, 2.f, 3.f, 4.f};
        std::string err;
        int next_calls = 0;
        check(v19::run_read_logits(24, 48, true, src, 2, 2, dst, err,
                                   [](void*, const void*, size_t) { return false; },
                                   [&](int, float*, std::string&) { ++next_calls; return true; }) &&
                  next_calls == 1,
              "run_read_logits forwards to next stage when le < n_layers");
        check(!v19::run_read_logits(24, 48, false, src, 2, 2, dst, err,
                                    [](void*, const void*, size_t) { return true; },
                                    [](int, float*, std::string&) { return true; }),
              "run_read_logits returns false when non-last stage has no next");
        check(v19::run_read_logits(48, 48, false, src, 2, 2, dst, err,
                                   [](void* d, const void* s, size_t n) { std::memcpy(d, s, n); return true; },
                                   [](int, float*, std::string&) { return false; }) &&
                  dst[3] == 4.f,
              "run_read_logits copies logits on last stage");
        check(!v19::run_read_logits(48, 48, false, src, 2, 2, dst, err,
                                    [](void*, const void*, size_t) { return false; },
                                    [](int, float*, std::string&) { return true; }) &&
                  err.find("reading the head's logits back failed") != std::string::npos,
              "run_read_logits sets error on copy failure");

        struct MockOnDev { explicit MockOnDev(int) {} };
        bool pending = true;
        int dummy_ev = 0;
        check(!v19::run_wait_commit<MockOnDev>(pending, 0, &dummy_ev, false, err,
                                               [](const int*) { return false; },
                                               [] { return "sync-err"; },
                                               [](std::string&) { return true; }) &&
                  !pending && err == "verify: commit: sync-err",
              "run_wait_commit clears pending and reports sync error");
        pending = false;
        int next_waits = 0;
        check(v19::run_wait_commit<MockOnDev>(pending, 0, &dummy_ev, true, err,
                                              [](const int*) { return false; },
                                              [] { return ""; },
                                              [&](std::string&) { ++next_waits; return true; }) &&
                  next_waits == 1,
              "run_wait_commit chains to next stage when not pending");
    }

    // 7-12: verify_m19_b70 prestage, absorb_stats, tune_device
    {
        bool prestaged = false;
        double ms_host = 0.0;
        std::string err;
        check(!v19::run_prestage(true, 4, 8, prestaged, ms_host, err, [] { return true; }) &&
                  err.find("in flight") != std::string::npos,
              "run_prestage rejects when flight is active");
        check(!v19::run_prestage(false, 0, 8, prestaged, ms_host, err, [] { return true; }) &&
                  err.find("out of range") != std::string::npos,
              "run_prestage rejects T=0");
        check(!v19::run_prestage(false, 9, 8, prestaged, ms_host, err, [] { return true; }),
              "run_prestage rejects T > max_t");
        check(v19::run_prestage(false, 4, 8, prestaged, ms_host, err, [] { return true; }) && prestaged,
              "run_prestage succeeds and sets pl_prestaged");

        double w1 = 1, p1 = 2, h1 = 3, c1 = 4, w2 = 10, p2 = 20, h2 = 30, c2 = 40;
        int64_t win1 = 1, win2 = 2, pw1 = 1, pw2 = 2;
        double ps1[2][2] = {{1, 2}, {3, 4}}, ps2[2][2] = {{10, 20}, {30, 40}};
        v19::run_absorb_stats(w1, p1, h1, c1, win1, ps1, pw1, w2, p2, h2, c2, win2, ps2, pw2);
        check(w1 == 11 && p1 == 22 && h1 == 33 && c1 == 44 && win1 == 3 &&
                  w2 == 0 && p2 == 0 && win2 == 0 && ps1[1][1] == 44 && ps2[1][1] == 0,
              "run_absorb_stats accumulates and zeroes source");

        struct MockGeom { int64_t ssm_conv_channels = 10240, ssm_k_heads = 16, ssm_v_heads = 48, n_expert = 64, idx_key_dim = 128, idx_q_heads = 4, n_embd = 2560; };
        int gdn_calls = 0, fetch_calls = 0, bf16_calls = 0;
        v19::run_tune_device(MockGeom{}, 10240, nullptr,
                             [&](int, int, int, void*) { ++gdn_calls; },
                             [&](void*) { ++fetch_calls; },
                             [&](int64_t, int64_t, void*) { ++bf16_calls; });
        check(gdn_calls == 1 && fetch_calls == 1 && bf16_calls > 0,
              "run_tune_device invokes gdn, fetch, and bf16 tuners");
    }

    // 13-15: verify_m19_b70 commit_async & timing helpers
    check(v19::ms_since(v19::Clock::now()) >= 0.0, "ms_since returns non-negative duration");
    check(v19::now_ms() > 0.0, "now_ms returns positive timestamp");
    check(v19::resolve_commit_async_flag(true, false) == true || v19::resolve_commit_async_flag(false, true) == false,
          "resolve_commit_async_flag respects sync override");

    // 16-21: generate_m19_b70 templates
    {
        struct MockProg {
            std::atomic<const char*> where{"decode"};
            std::atomic<int64_t> detail{3};
            std::atomic<int64_t> chunk{1};
            std::atomic<int64_t> since_ms{1000};
        };
        struct MockProgSrc { static const MockProg& get() { static MockProg p; return p; } };
        struct MockStallApi {
            static const char* version() { return "test-v1"; }
            static int64_t progress_now_ms() { return 6000; }
            static std::atomic<void (*)(std::FILE*)>& diag_pool_fn() { static std::atomic<void (*)(std::FILE*)> f{nullptr}; return f; }
            static std::atomic<void (*)(std::FILE*)>& diag_verify_fn() { static std::atomic<void (*)(std::FILE*)> f{nullptr}; return f; }
            static std::atomic<void (*)(std::FILE*)>& diag_pipeline_fn() { static std::atomic<void (*)(std::FILE*)> f{nullptr}; return f; }
        };
        using StallOps = g19::StallOpsT<MockProgSrc, MockStallApi>;
        check(std::string(StallOps::version()) == "test-v1" && StallOps::elapsed_s() == 5,
              "StallOpsT computes elapsed_s and forwards version");

        struct MockLayout {
            bool native = true;
            std::vector<int> fmt = {1, 2, 3};
            uint64_t blob_bytes(int64_t l) const { return static_cast<uint64_t>(l + 1) * 512; }
        };
        struct MockLayoutSrc { static const MockLayout& get() { static MockLayout l; return l; } };
        struct MockDevApi { static int current_device() { return 1; } };
        using HOps = g19::HelperOpsT<MockLayoutSrc, MockDevApi, 2560>;
        size_t nl = 0;
        check(HOps::native_layers(nl) && nl == 3 && HOps::blob_bytes(2) == 1536 && HOps::current_device() == 1,
              "HelperOpsT reports native layer count, blob_bytes, and current_device");

        struct MockShareMem { bool has_available = false; uint64_t available = 0; uint64_t buffers = 0; uint64_t in_place = 0; };
        struct MockShareApi {
            static bool default_share_has_work() { return true; }
            static std::optional<uint64_t> available_host_bytes() { return 8192ull; }
            static uint64_t layer_blob_bytes(int64_t l) { return static_cast<uint64_t>(l) * 100; }
            static int default_share_memory_verdict(const MockShareMem&) { return 0; }
        };
        using SOps = g19::ShareOpsT<MockShareApi, MockShareMem>;
        uint64_t avail = 0;
        check(SOps::available_host_bytes(&avail) && avail == 8192ull && SOps::layer_blob_bytes(4) == 400,
              "ShareOpsT unpacks optional host bytes and layer_blob_bytes");

        struct MockStopApi {
            static int& finished() { static int v = 0; return v; }
            static void finish_all() { ++finished(); }
        };
        MockStopApi::finished() = 0;
        g19::StopOpsT<MockStopApi>::finish_all();
        check(MockStopApi::finished() == 1, "StopOpsT forwards finish_all");
    }

    // 22-27: prefill_m19_b70 helpers & constants
    {
        check(p19::align_mmq_slot(0) == 0, "align_mmq_slot(0) == 0");
        check(p19::align_mmq_slot(1) == 256, "align_mmq_slot(1) rounds up to 256");
        check(p19::align_mmq_slot(256) == 256, "align_mmq_slot(256) stays 256");
        check(p19::align_mmq_slot(257) == 512, "align_mmq_slot(257) rounds up to 512");

        struct MockGpu {
            static int& allocs() { static int v = 0; return v; }
            static int& frees() { static int v = 0; return v; }
            static void* alloc_host(size_t) { ++allocs(); static int x; return &x; }
            static void free(void*) { ++frees(); }
        };
        MockGpu::allocs() = 0; MockGpu::frees() = 0;
        const auto hops = p19::make_host_alloc_ops<MockGpu>(true);
        void* ptr = nullptr;
        check(hops.force_pageable && hops.alloc_host(nullptr, &ptr, 64) && ptr != nullptr && MockGpu::allocs() == 1,
              "make_host_alloc_ops binds alloc_host and force_pageable");
        hops.free_host(nullptr, ptr);
        check(MockGpu::frees() == 1, "make_host_alloc_ops binds free_host");

        const int slots = p19::compute_ring_slots(512, 1382400, [] { return 32ull << 30; });
        check(slots >= p19::PrefillGeomConstants::STAGE && slots <= p19::PrefillGeomConstants::RING_MAX,
              "compute_ring_slots returns bounded slot count");
    }
}
