// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
#pragma once

#include "runtime/conv_disk_codec_b70.hpp"
#include "runtime/conv_file_m19_b70.hpp"
#include "runtime/conv_state_m19_b70.hpp"
#include "runtime/cpu_pool_driver_b70.hpp"
#include "runtime/plan_cli_b70.hpp"
#include "runtime/prefill_gemm_driver_b70.hpp"
#include "weights/artifact_cli_b70.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

inline void run_m19_batch2_tests(int& passed, int& failed) {
    auto check = [&](bool cond, const char* name) {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "FAIL [m19_batch2]: %s\n", name);
        }
    };

    namespace cpd = archi_own::cpu_pool_driver_b70;
    namespace pgd = archi_own::prefill_gemm_driver_b70;
    namespace c19 = archi_own::conv_state_m19;
    namespace cf19 = archi_own::conv_file_m19;
    namespace cdb = archi_own::conv_disk_codec;
    namespace acli = archi_own::artifact_cli_b70;
    namespace pcli = archi_own::plan_cli_b70;

    // 1-6: cpu_pool_driver_b70
    {
        bool ok = true;
        try { cpd::validate_task_count(0, 4096); cpd::validate_task_count(4096, 4096); } catch (...) { ok = false; }
        check(ok, "validate_task_count accepts boundary 0 and 4096");
        bool threw_lo = false, threw_hi = false;
        try { cpd::validate_task_count(-1, 4096); } catch (const std::invalid_argument&) { threw_lo = true; }
        try { cpd::validate_task_count(4097, 4096); } catch (const std::invalid_argument&) { threw_hi = true; }
        check(threw_lo && threw_hi, "validate_task_count rejects out-of-range");
        const auto def_spin = std::chrono::microseconds(20000);
        check(cpd::resolve_spin_before_sleep(def_spin, nullptr).count() == 20000, "resolve_spin default when null");
        check(cpd::resolve_spin_before_sleep(def_spin, "500").count() == 500, "resolve_spin parses positive env");
        check(cpd::resolve_spin_before_sleep(def_spin, "-10").count() == 0, "resolve_spin clamps negative to 0");
    }
    // 7-8: run_single_flow inline path (n_workers == 1)
    {
        struct MockAct { int v = 0; };
        struct MockJob { const uint8_t* blob; const MockAct* act; float* out; };
        struct MockScratch {};
        MockAct act{5};
        float out[2] = {0.0f, 0.0f};
        MockJob jobs[2] = {{nullptr, &act, &out[0]}, {nullptr, &act, &out[1]}};
        std::vector<MockScratch> sc(1);
        std::atomic<int32_t> hstate{-10};
        std::atomic<int64_t> hms{0};
        double w = 0, d = 0, r = 0;
        MockJob* jf = nullptr;
        int nj = 0, md = 0, calls = 0;
        cpd::run_single_flow(
            jobs, 2, 1, true, sc, hstate, hms, -10, w, d, r, jf, nj, md,
            [&](const uint8_t*, const MockAct& a, float* o, MockScratch&) { *o = static_cast<float>(a.v + calls++); },
            [](const char*) {}, [](int) { return 1u; }, [](uint32_t) {}, [](int) {});
        check(calls == 2 && out[0] == 5.0f && out[1] == 6.0f, "run_single_flow executes inline when n_workers==1");
        cpd::run_single_flow(
            jobs, 0, 1, true, sc, hstate, hms, -10, w, d, r, jf, nj, md,
            [&](const uint8_t*, const MockAct&, float*, MockScratch&) { ++calls; },
            [](const char*) {}, [](int) { return 1u; }, [](uint32_t) {}, [](int) {});
        check(calls == 2, "run_single_flow no-op for n<=0");
    }

    // 9-14: prefill_gemm_driver_b70
    {
        std::vector<void*> freed;
        uint16_t a = 0, b = 0, c = 0;
        pgd::destroy_buffers(false, &a, &b, &c, [&](void* p) { freed.push_back(p); });
        check(freed.size() == 3, "destroy_buffers frees scratch+tc_w+tc_x when non-external");
        freed.clear();
        pgd::destroy_buffers(true, &a, &b, &c, [&](void* p) { freed.push_back(p); });
        check(freed.size() == 2 && freed[0] == &b && freed[1] == &c, "destroy_buffers preserves external scratch");
        void* sf = nullptr;
        uint16_t* sc = nullptr;
        int64_t se = 0;
        std::string err;
        check(pgd::init_scratch(sf, &a, sc, se, 64, err, [&](uint16_t** p, size_t bytes) {
            *p = &b;
            return bytes == 128;
        }) && sf == &a && sc == &b && se == 64, "init_scratch allocates expected byte count");
        check(!pgd::init_scratch(sf, &a, sc, se, 64, err, [](uint16_t**, size_t) { return false; }) && !err.empty(),
              "init_scratch reports error on alloc failure");
        int xmx_calls = 0, rows_calls = 0;
        pgd::run_f16(nullptr, nullptr, nullptr, 0, 8, 8, 0,
                     [](auto...) { return true; },
                     [&](auto...) { ++xmx_calls; }, [&](auto...) { ++rows_calls; });
        check(xmx_calls == 0 && rows_calls == 0, "run_f16 skips empty T==0");
        pgd::run_f16(nullptr, nullptr, nullptr, 2, 8, 8, 0,
                     [](auto...) { return false; },
                     [&](auto...) { ++xmx_calls; }, [&](const uint16_t*, const uint16_t*, float*, int64_t, int64_t, int64_t, int64_t ldy) {
                         if (ldy == 8) ++rows_calls;
                     });
        check(xmx_calls == 0 && rows_calls == 1, "run_f16 normalizes ldy=0 to N and dispatches gemm_rows");
    }

    // 15-20: conv_state_m19_b70
    {
        struct MockGpuOps {
            std::function<int(int)> enter_device;
            std::function<void(int)> leave_device;
        };
        int cur = 0;
        auto ops = c19::make_split_ops(MockGpuOps{}, [&] { return cur; }, [&](int d) { cur = d; }, [&](int d) { cur = d; });
        const int prev = ops.enter_device(2);
        check(prev == 0 && cur == 2, "make_split_ops switches device on non-negative");
        ops.leave_device(prev);
        check(cur == 0, "make_split_ops restores previous device");
        struct SizesDst { size_t gdn, ple, tail, dead, block_pos; };
        struct SizesSrc { size_t gdn, ple, tail, dead, block_pos; };
        const auto sz = c19::copy_state_sizes<SizesDst>(SizesSrc{1, 2, 3, 4, 5});
        check(sz.gdn == 1 && sz.ple == 2 && sz.tail == 3 && sz.dead == 4 && sz.block_pos == 5,
              "copy_state_sizes preserves all 5 fields");
        int synced = 0;
        check(c19::restore_bool_and_sync([] { return true; }, [&] { ++synced; }) && synced == 1,
              "restore_bool_and_sync syncs on true");
        check(!c19::restore_bool_and_sync([] { return false; }, [&] { ++synced; }) && synced == 1,
              "restore_bool_and_sync skips sync on false");
        struct MockStage { int* session; int device; };
        int s0 = 10, s1 = 20;
        std::vector<MockStage> stages = {{&s0, 1}, {nullptr, 2}, {&s1, 3}};
        std::vector<int> seen_devs;
        const int r = c19::split_restore_and_sync(
            [] { return 1; }, 1, stages, ops, [&](int&) { seen_devs.push_back(cur); });
        check(r == 1 && seen_devs.size() == 2 && seen_devs[0] == 1 && seen_devs[1] == 3 && cur == 0,
              "split_restore_and_sync syncs non-null stages on their devices and restores");
    }

    // 21-25: conv_file_m19_b70
    {
        struct PubId { uint64_t model, config; };
        const auto id = cf19::to_own_identity(PubId{11, 22});
        check(id.model == 11 && id.config == 22, "to_own_identity copies model and config");
        struct PubLive { uint64_t state_bytes, tokens, images, kv_layers; };
        const auto lv = cf19::to_own_save_live(PubLive{100, 50, 2, 12});
        check(lv.state_bytes == 100 && lv.tokens == 50 && lv.images == 2 && lv.kv_layers == 12,
              "to_own_save_live copies all fields");
        enum class PubErr { none = 0, invalid = 1, storage = 2, memory = 3, io = 4 };
        struct PubSt { PubErr error = PubErr::none; bool published = false; bool dir_flush_unsupported = false; };
        archi_own::conv_file::Status cst;
        cst.error = archi_own::conv_file::Error::storage;
        cst.published = true;
        cst.dir_flush_unsupported = true;
        PubSt pst;
        cf19::to_public_status<PubErr>(cst, &pst);
        check(pst.error == PubErr::storage && pst.published && pst.dir_flush_unsupported,
              "to_public_status maps error and flags");
        cf19::to_public_status<PubErr>(cst, static_cast<PubSt*>(nullptr));
        check(true, "to_public_status tolerates null output pointer");
        struct MockCkpt { std::vector<int32_t> ids; bool pinned = false; };
        std::vector<MockCkpt> empty_chain;
        check(cf19::deepest_checkpoint_vec(empty_chain).empty(), "deepest_checkpoint_vec empty on empty chain");
    }

    // 26-28: conv_disk_codec_b70 (ACZ1)
    {
        const auto codec = cdb::make_codec(16u << 20, 1);
        check(codec.chunk_bytes == (16u << 20) && codec.kv_f16 == 1 && codec.available == cdb::can_compress(),
              "make_codec initializes chunk_bytes, kv_f16, and availability");
        struct DummyOpts {
            std::filesystem::path dir;
            size_t budget = 0;
            std::chrono::seconds max_age{0};
            std::string fingerprint;
            bool compress = false;
            size_t checkpoints = 0;
            size_t stage_parts = 0;
        };
        struct DummyEntry { std::filesystem::path path; uint64_t bytes = 0; int64_t stamp = 0; };
        std::vector<DummyEntry> entries;
        size_t fbytes = 0;
        check(cdb::expire_disk(false, DummyOpts{}, entries, fbytes) == 0, "expire_disk returns 0 when disabled");
        check(cdb::can_compress() == codec.available, "can_compress matches codec.available");
        check(cdb::can_compress() == true && codec.available && codec.min_packed == 20, "ACZ1 codec is always available");
        // compress -> decompress bit identity: a small chunk (single thread) and a 1.25 MiB one (parallel sub-blocks)
        bool acz_ok = true;
        for (const size_t len : {size_t{0}, size_t{1}, size_t{4097}, size_t{(5u << 18)}}) {
            for (const int ts : {1, 2, 4}) {
                std::vector<uint8_t> src(len);
                for (size_t i = 0; i < len; ++i) src[i] = (uint8_t) (((i / 2) % 11) * 5 + (i % 2 ? 0x3c : 0));
                if (len > 1000) for (size_t i = len / 2; i < len / 2 + 777; ++i) src[i] = (uint8_t) (i * 2654435761u >> 13);
                std::vector<uint8_t> packed(len + codec.max_overhead), back(len, 0xA5);
                const int64_t n = codec.compress_fn(ts, src.data(), len, packed.data(), packed.size());
                acz_ok = acz_ok && n >= (int64_t) codec.min_packed && (size_t) n <= len + codec.max_overhead &&
                         codec.decompress_fn(packed.data(), (size_t) n, back.data(), len) && back == src;
                if (n > 20) {   // a damaged magic and a truncated image are refused
                    std::vector<uint8_t> bad(packed.begin(), packed.begin() + n);
                    bad[0] = 'X';
                    acz_ok = acz_ok && !codec.decompress_fn(bad.data(), (size_t) n, back.data(), len) &&
                             !codec.decompress_fn(packed.data(), (size_t) n - 1, back.data(), len);
                }
            }
        }
        check(acz_ok, "ACZ1 compress -> decompress is bit-identical and refuses damaged images");
    }

    // 29-34: plan_cli_b70 & artifact_cli_b70
    {
        char arg0[] = "strata-plan";
        char arg1[] = "--max-context";
        char arg2[] = "32768";
        char arg3[] = "--vram";
        char arg4[] = "32000000000";
        char arg5[] = "--dense";
        char arg6[] = "4000000000";
        char arg7[] = "--embd";
        char arg8[] = "500000000";
        char arg9[] = "--state";
        char arg10[] = "123456";
        char* argv_ok[] = {arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10};
        const auto parsed = pcli::parse_plan_cli_args(11, argv_ok);
        check(parsed.ok && !parsed.show_help && parsed.ctx == 32768 && parsed.free_vram == 32000000000ull &&
                  parsed.dense_bytes == 4000000000ull && parsed.embd_bytes == 500000000ull &&
                  parsed.state_given && parsed.state_bytes == 123456ull,
              "parse_plan_cli_args parses all numeric flags");
        char flag_help[] = "--help";
        char* argv_help[] = {arg0, flag_help};
        check(pcli::parse_plan_cli_args(2, argv_help).show_help, "parse_plan_cli_args recognizes --help");
        char flag_bad[] = "--bogus";
        char* argv_bad[] = {arg0, flag_bad};
        check(!pcli::parse_plan_cli_args(2, argv_bad).ok, "parse_plan_cli_args rejects unknown flag");
        char* argv_miss[] = {arg0, arg1};
        check(!pcli::parse_plan_cli_args(2, argv_miss).ok, "parse_plan_cli_args rejects missing value");
        check(pcli::compute_effective_pool(1000, 300, 200, 9999) == 500, "compute_effective_pool subtracts dense+embd");
        check(pcli::compute_effective_pool(400, 300, 200, 9999) == 9999, "compute_effective_pool falls back when underflow");
    }
    {
        struct DummyTensor { std::string name; uint64_t offset = 0; int type = 0; uint64_t elements() const { return 0; } };
        struct DummyGguf {
            explicit DummyGguf(const char*) {}
            uint32_t version() const { return 3; }
            std::vector<DummyTensor> ts;
            std::vector<int> md;
            const std::vector<DummyTensor>& tensors() const { return ts; }
            const std::vector<int>& metadata() const { return md; }
            uint64_t data_start() const { return 0; }
            uint64_t file_size() const { return 0; }
            uint64_t count_type(const char*) const { return 0; }
        };
        struct DummyOps {
            bool block_geometry(int, int&, int&) const { return false; }
            std::string check_architecture(const DummyGguf&) const { return {}; }
        };
        char prog[] = "strata-gguf";
        char* argv_only[] = {prog};
        check(acli::run_gguf_cli<DummyGguf>(1, argv_only, DummyOps{}) == 2, "run_gguf_cli returns 2 on missing path");
    }
}
