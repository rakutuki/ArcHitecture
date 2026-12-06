// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/test_p76_runtime.cpp - Unit tests for Phase 7-6 Track A (startup acceleration) and Track B (MIT host/runtime).

#include "memory/startup_prefetch_b70.hpp"
#include "memory/expert_cache_loader_b70.hpp"
#include "memory/weight_table_b70.hpp"
#include "memory/native_dense_plan_b70.hpp"
#include "memory/pinned_arena_b70.hpp"
#include "memory/file_expert_source_b70.hpp"
#include "runtime/b70_startup_policy.hpp"
#include "runtime/verify_driver_b70.hpp"
#include "runtime/mtp_driver_b70.hpp"
#include "runtime/session_driver_b70.hpp"
#include "runtime/pcie_split_b70.hpp"
#include "runtime/device_runtime_b70.hpp"
#include "runtime/layer_driver_b70.hpp"
#include "runtime/prefill_dispatch_b70.hpp"
#include "weights/model_layout_b70.hpp"
#include "weights/artifact_dequant_b70.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

void test_startup_prefetch_and_policy() {
    namespace sp = archi_own::startup_prefetch_b70;
    namespace pol = archi_own::b70_startup;

    // A5: defer_preload_policy
    check(pol::defer_preload_policy("Intel(R) Arc(TM) Pro B70 Graphics", nullptr) == false, "defer_preload B70 default false (m7-6b)");
    check(pol::defer_preload_policy("Intel(R) Arc(TM) Pro B70 Graphics", "0") == false, "defer_preload env=0 false");
    check(pol::defer_preload_policy("Intel(R) Arc(TM) Pro B70 Graphics", "1") == true, "defer_preload env=1 true");
    check(pol::defer_preload_policy("NVIDIA GeForce RTX 4070", nullptr) == false, "defer_preload non-B70 default false");
    check(pol::defer_preload_policy("NVIDIA GeForce RTX 4070", "1") == true, "defer_preload non-B70 env=1 true");

    // A1: StartupPrefetcher on a temp file (pause/resume clamp/stop/monotonic offset)
    const auto tmp = std::filesystem::temp_directory_path() / "p76_prefetch_test.bin";
    {
        std::ofstream f(tmp, std::ios::binary);
        std::vector<uint8_t> buf(256 * 1024, 0x5A);
        f.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize) buf.size());
    }
    sp::StartupPrefetcher pf;
    pf.resume();  // extra resume before start must clamp safely to 0
    pf.resume();
    std::vector<sp::Span> spans;
    for (uint64_t i = 0; i < 16; ++i) spans.push_back({(15 - i) * 16384ull, 16384});
    const bool ok = pf.start(tmp.string(), spans, 4);
#ifdef _WIN32
    check(ok, "StartupPrefetcher starts on Windows");
    {
        sp::StartupPrefetcher::ScopedPause g1(pf);
        sp::StartupPrefetcher::ScopedPause g2(pf);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    pf.stop_thread();
    pf.release_async();
    pf.stop();  // joins release_thread_ idempotently
    check(pf.spans_total() == 16, "StartupPrefetcher spans_total == 16");
    check(pf.spans_prefetched() <= 16, "StartupPrefetcher spans_prefetched <= 16");
    if (pf.spans_prefetched() > 0) {
        check(pf.max_prefetched_offset() > 0 && pf.max_prefetched_offset() <= 256 * 1024ull,
              "StartupPrefetcher max_prefetched_offset in range");
    }
#else
    (void) ok;
#endif
    // Non-existent file must return false cleanly
    sp::StartupPrefetcher pf_bad;
    check(!pf_bad.start((tmp.string() + ".missing"), {{0, 4096}}, 4), "StartupPrefetcher missing file returns false");
    std::error_code ec;
    std::filesystem::remove(tmp, ec);
}

void test_cache_loader_prewarm_skip() {
    namespace cl = archi_own::cache_loader_b70;
    std::vector<uint8_t> src(64 * 1024);
    for (size_t i = 0; i < src.size(); ++i) src[i] = (uint8_t) ((i * 131 + 17) & 0xFF);
    std::vector<uint8_t> dst(64 * 1024, 0);

    std::vector<cl::LoadItem> items;
    for (int i = 0; i < 8; ++i) {
        cl::LoadItem it;
        it.slot = i;
        it.layer = i;
        it.expert = i * 3;
        it.file_offset = (uint64_t) i * 8192;
        it.bytes = 8192;
        it.src_ptr = src.data() + it.file_offset;
        it.dst_ptr = dst.data() + it.file_offset;
        items.push_back(it);
    }

    struct MockCtx {
        std::atomic<size_t> prefetched{0};
    } mctx;

    cl::LoaderOps ops;
    ops.ctx = &mctx;
    ops.alloc_host = [](size_t n, void*) -> void* { return std::malloc(n); };
    ops.free_host = [](void* p, void*) { std::free(p); };
    ops.event_create = [](void*) -> void* { return new int(1); };
    ops.event_destroy = [](void* e, void*) { delete static_cast<int*>(e); };
    ops.event_sync = [](void*, void*) { return true; };
    ops.copy_async_done = [](void* d, const void* s, size_t n, void*, void*) {
        std::memcpy(d, s, n);
        return true;
    };
    ops.stream_sync = [](void*) { return true; };
    ops.prefetch_pairs = [](const std::pair<int32_t, int32_t>*, size_t n, void* c) {
        static_cast<MockCtx*>(c)->prefetched.fetch_add(n);
    };

    cl::LoaderConfig cfg;
    cfg.io_mode = cl::IoMode::Mmap;
    cfg.workers = 2;
    cfg.stage_slots = 8;
    cfg.max_inflight = 4;
    cfg.prefetch_ahead = 8;
    cfg.prefetch_batch = 2;
    cfg.prewarmed_upto_offset = 4ull * 8192;  // first 4 items already prewarmed
    cl::LoaderStats stats;
    const auto st = cl::load_expert_cache(items, cfg, ops, stats);
    check(st == cl::LoadStatus::Ok, "cache_loader with prewarmed_upto_offset OK");
    check(std::memcmp(src.data(), dst.data(), src.size()) == 0, "cache_loader bit-exact bytes");
    check(mctx.prefetched.load() <= 4, "cache_loader skipped prewarmed items");
}

void test_weight_table_parallel_bit_exact() {
    namespace wt = archi_own::weight_table_b70;
    // Build a temporary pack directory with all 4 conversion kinds (Copy, Bf16High, ToF16, WidenF16)
    const auto dir = std::filesystem::temp_directory_path() / "p76_wt_par_test";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);

    // Build dense.bin with 4 tensors:
    // t0: verbatim Copy (1024 bytes)
    // t1: Bf16High (f32 -> bf16, 1024 elems -> 4096 src, 2048 dst)
    // t2: ToF16 (f32 -> f16, 1024 elems -> 4096 src, 2048 dst)
    // t3: quantized codes (1024 B) + fp16 scales widened to f32 (512 B src -> 1024 B dst)
    std::vector<uint8_t> bin;
    auto append = [&](const void* p, size_t n) -> uint64_t {
        const uint64_t off = bin.size();
        const auto* b = static_cast<const uint8_t*>(p);
        bin.insert(bin.end(), b, b + n);
        return off;
    };
    std::vector<uint8_t> t0(1024);
    for (size_t i = 0; i < t0.size(); ++i) t0[i] = (uint8_t) ((i * 73 + 5) & 0xFF);
    const uint64_t off0 = append(t0.data(), t0.size());

    std::vector<float> t1(1024), t2(1024);
    for (int i = 0; i < 1024; ++i) {
        t1[i] = (float) (i - 512) * 0.03125f;
        t2[i] = (float) (i - 500) * 0.0078125f;
    }
    const uint64_t off1 = append(t1.data(), t1.size() * 4);
    const uint64_t off2 = append(t2.data(), t2.size() * 4);

    std::vector<uint8_t> t3_codes(1024, 0x3C);
    std::vector<uint16_t> t3_scales(256);
    for (int i = 0; i < 256; ++i) t3_scales[i] = wt::f32_to_f16((float) (i + 1) * 0.01f);
    const uint64_t off3 = append(t3_codes.data(), t3_codes.size());
    append(t3_scales.data(), t3_scales.size() * 2);

    {
        std::ofstream f(dir / "dense.bin", std::ios::binary);
        f.write(reinterpret_cast<const char*>(bin.data()), (std::streamsize) bin.size());
    }
    // Check index.txt format: 19 fields (name file kind src_off src_bytes dst_off dst_bytes ne0 ne1 code_bits code_bias group_elems codebook has_offset codes_bytes scales_bytes offset_bytes scales_fp16 act_kind)
    const uint64_t d0 = 0, d1 = 1024, d2 = 1024 + 2048, d3 = 1024 + 2048 + 2048;
    const uint64_t pool = d3 + 1024 + 1024;
    {
        std::ofstream idx(dir / "index.txt");
        idx << "# align 256 pool " << pool << " tensors 4\n";
        idx << "t0 0 0 " << off0 << " 1024 " << d0 << " 1024 1024 1 0 0 0 0 0 0 0 0 0 0\n";
        idx << "t1 0 1 " << off1 << " 4096 " << d1 << " 2048 1024 1 0 0 0 0 0 0 0 0 0 0\n";
        idx << "t2 0 3 " << off2 << " 4096 " << d2 << " 2048 1024 1 0 0 0 0 0 0 0 0 0 0\n";
        idx << "t3 0 0 " << off3 << " 1536 " << d3 << " 2048 1024 1 4 8 32 0 0 1024 1024 0 1 0\n";
    }

    wt::WeightMemOps ops;
    ops.alloc_host = [](size_t n, void*) -> void* { return std::malloc(n); };
    ops.free_host = [](void* p, void*) { std::free(p); };
    ops.copy_h2d = [](void* d, const void* s, size_t n, void*) { std::memcpy(d, s, n); return true; };
    ops.copy_h2d_async = [](void* d, const void* s, size_t n, void*) { std::memcpy(d, s, n); return true; };
    ops.event_create = [](void*) -> void* { return new int(1); };
    ops.event_destroy = [](void* e, void*) { delete static_cast<int*>(e); };
    ops.event_record = [](void*, void*) { return true; };
    ops.event_sync = [](void*, void*) { return true; };
    ops.stream_sync = [](void*) { return true; };
    ops.device_sync = [](void*) { return true; };

    std::vector<uint8_t> arena_seq(pool, 0xCC);
    std::vector<wt::TableEntry> out_seq;
    wt::LoadStats st_seq;
    std::string err;
    check(wt::load(dir.string(), arena_seq.data(), pool, err, nullptr, ops, out_seq, st_seq), "weight_table seq load OK");
    check(out_seq.size() == 4, "weight_table seq 4 entries");

    // Exercise parallel path directly via detail::plan_parallel + detail::run_parallel (Windows)
#ifdef _WIN32
    std::vector<wt::detail::IndexRow> rows;
    uint64_t pool_p = 0; int align_p = 0;
    check(wt::detail::parse_index((dir / "index.txt").string(), rows, pool_p, align_p, err), "weight_table parse_index OK");
    std::vector<bool> skipped(rows.size(), false);
    std::vector<wt::detail::ChunkJob> jobs;
    std::vector<wt::TableEntry> out_par;
    wt::LoadStats st_par;
    uint64_t total_src = 0;
    bool file_used[4] = {false, false, false, false};
    check(wt::detail::plan_parallel(rows, skipped, jobs, out_par, st_par, total_src, file_used), "weight_table plan_parallel OK");
    std::vector<uint8_t> arena_par(pool, 0xEE);
    double up_ms = 0;
    check(wt::detail::run_parallel(dir.string(), arena_par.data(), ops, jobs, file_used, up_ms), "weight_table run_parallel OK");
    check(std::memcmp(arena_seq.data(), arena_par.data(), pool) == 0, "weight_table parallel vs seq 0-ULP bit-exact");
#endif
    std::filesystem::remove_all(dir, ec);
}

void test_native_dense_plan() {
    namespace ndp = archi_own::native_dense_plan_b70;
    check(ndp::parse_hc_q8_env(nullptr) == ndp::HcQ8Mode::Auto, "hc_q8_env null -> Auto");
    check(ndp::parse_hc_q8_env("0") == ndp::HcQ8Mode::Off, "hc_q8_env 0 -> Off");
    check(ndp::parse_hc_q8_env("1") == ndp::HcQ8Mode::On, "hc_q8_env 1 -> On");

    uint64_t cur = 0;
    check(ndp::arena_place(cur, 100) == 0 && cur == 100, "arena_place 0");
    check(ndp::arena_place(cur, 50) == 256 && cur == 306, "arena_place 256B align");
    check(ndp::arena_place(cur, 256) == 512 && cur == 768, "arena_place 512");

    struct FakeRef { void* hc_q8 = nullptr; int64_t ne0 = 64, ne1 = 2; };
    FakeRef r1, r2;
    std::vector<ndp::HcPlanItem<FakeRef>> hcs;
    check(!ndp::is_duplicate_hc_q8(r1, hcs), "not duplicate initially");
    hcs.push_back(ndp::HcPlanItem<FakeRef>{&r1, 68, 0, 0, true, 0, 0, nullptr, 64, 2, "blk.0.hc_attn_down.weight", nullptr});
    check(ndp::is_duplicate_hc_q8(r1, hcs), "Audit#3 detects cross-shard duplicate hc_q8");
    check(!ndp::is_duplicate_hc_q8(r2, hcs), "distinct ref not duplicate");

    const auto eval1 = ndp::evaluate_hc_q8_timing(100.0, 200.0, 90.0, 180.0, 80.0, 160.0, -1);
    check(eval1.faster && eval1.fuse, "evaluate_hc_q8_timing picks fused Q8_0");
    const auto eval2 = ndp::evaluate_hc_q8_timing(100.0, 200.0, 110.0, 220.0, 120.0, 230.0, -1);
    check(!eval2.faster && !eval2.fuse, "evaluate_hc_q8_timing keeps BF16 when slower");
}

void test_track_b_drivers() {
    // B3: verify_driver_b70 LRU & doorbell helpers
    namespace vd = archi_own::verify_driver_b70;
    uint32_t seq = 5, flg = 1, flgA = 2, flgB = 3;
    vd::reset_doorbells(&seq, &flg, &flgA, &flgB, false);
    check(seq == 0 && flg == 0 && flgA == 0 && flgB == 0, "verify_driver reset_doorbells");
    vd::raise_flag(&flg, 42);
    check(flg == 42, "verify_driver raise_flag");
    std::map<int, int> layouts{{1, 10}, {2, 20}, {3, 30}};
    std::map<int, uint64_t> used_map{{1, 100}, {2, 50}, {3, 200}};
    auto oldest = vd::lru_oldest(layouts, used_map);
    check(oldest != layouts.end() && oldest->first == 2, "verify_driver lru_oldest picks key 2");

    // B4a: pinned_arena_b70 FNV-1a & piece split
    namespace pa = archi_own::pinned_arena_b70;
    const uint8_t sample[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    check(pa::fnv1a64(sample, 8) == pa::fnv1a64(sample, 8) && pa::fnv1a64(sample, 8) != pa::kFnvBasis,
          "pinned_arena fnv1a64 deterministic");
    const std::vector<uint64_t> cuts = {0, 250, 500, 750, 1000};
    const auto pieces = pa::plan_pieces(1000, cuts, 600);
    check(pieces.size() == 2 && pieces[0].second == 500 && pieces[1].second == 500, "pinned_arena plan_pieces");

    // B6: device_runtime_b70 arena align & poison chunks
    namespace dr = archi_own::device_runtime_b70;
    const auto chunks = dr::plan_arena_poison_chunks(1024, 300);
    check(chunks.size() == 4 && chunks[3].size == 124, "device_runtime plan_arena_poison_chunks");
    uint64_t used = 0;
    alignas(256) uint8_t dummy[1024];
    const auto b1 = dr::arena_bump_alloc(dummy, 1024, used, 100, 256);
    const auto b2 = dr::arena_bump_alloc(dummy, 1024, used, 100, 256);
    check(b1.ptr == dummy && b2.ptr == dummy + 256 && b2.error == nullptr, "device_runtime arena_bump_alloc 256B");

    // B6: prefill_dispatch_b70
    namespace pd = archi_own::prefill_dispatch_b70;
    check(pd::choose_mmq_path(true, false, true) == true, "prefill_dispatch choose_mmq_path");
    check(pd::gemm_is_empty(0, 2560) && !pd::gemm_is_empty(4, 2560), "prefill_dispatch gemm_is_empty");
    check(pd::normalize_gemm_ldy(0, 2560) == 2560 && pd::normalize_gemm_ldy(4096, 2560) == 4096,
          "prefill_dispatch normalize_gemm_ldy");
}

}  // namespace

int main() {
    test_startup_prefetch_and_policy();
    test_cache_loader_prewarm_skip();
    test_weight_table_parallel_bit_exact();
    test_native_dense_plan();
    test_track_b_drivers();
    std::printf("p76_runtime_test: pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
