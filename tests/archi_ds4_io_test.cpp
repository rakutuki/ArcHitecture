// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// tests/archi_ds4_io_test.cpp - Phase DS-1 pure-MIT CPU-only unit test suite (runs on 258V and Desktop alike):
//   [1] DualNvmeExpertReader 3-point integrity check (size + head/tail SHA-256 + src.json) & mirror mismatch fallback
//   [2] Dynamic T_est(d) distribution, 1-in-32 forced probe, asymmetric QD caps, whole-expert non-split reads, peer retry
//   [3] Window-head Engram temporal separation gate (C: priority routing) + safety timeout release
//   [4] Ds4EngramReader 48-head L01/L14 row ID computation (token_map + 2/3/4-gram + EOS/PAD cut)
//   [5] Ds4EngramReader LBA-ascending sort + 4K/8K sector coalescing + fixed 8-way true-LRU cache hit/eviction
//   [6] Ds4ArenaSource pack v-DS4 parsing, 3-tier L1/L2/L3 layout, Stage 1 MEM_DECOMMIT yield (reader-safe) -> L3 fallback
//   [7] Safe shutdown via CancelIoEx + full IOCP drain during active batch I/O
//   [8] AD-492 ServeEvictionGuard<MockDs4Ops, Ds4ArenaSource> integration (Stage 1 relief + 0xE000004D breaker)
//   [10] Phase XT-5 DualNvmeExpertReader::is_prefetch_ready non-blocking completion probe
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "ds4/memory/ds4_arena_source.hpp"
#include "ds4/memory/ds4_engram_reader.hpp"
#include "ds4/memory/ds4_io_common.hpp"
#include "ds4/memory/dual_nvme_expert_reader.hpp"
#include "ds4/memory/l1_hysteresis_policy.hpp"
#include "ds4/memory/ds4_tree_spec.hpp"
#include "../engine_ds4/app/ds4_sampler.hpp"

namespace fs = std::filesystem;
using namespace archi_own::ds4_io;
using namespace archi_own::eviction_guard_b70;

static int g_fail = 0;
#define CHECK(cond)                                                                                  \
    do {                                                                                             \
        if (!(cond)) { std::printf("  FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); ++g_fail; }     \
    } while (0)

struct TempDirGuard {
    fs::path dir;
    explicit TempDirGuard(const std::string& tag) {
        const auto tick = (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count();
        dir = fs::temp_directory_path() / ("archi_ds4_io_test_" + tag + "_" + std::to_string(tick));
        fs::create_directories(dir);
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

static void fill_pattern(uint8_t* buf, size_t n, uint64_t seed) {
    uint64_t x = seed ^ 0x9E3779B97F4A7C15ull;
    for (size_t i = 0; i < n; ++i) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        buf[i] = (uint8_t) (x & 0xFFu);
    }
}

static bool write_file_bytes(const fs::path& p, const std::vector<uint8_t>& data) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(data.data()), (std::streamsize) data.size());
    return (bool) f;
}

static bool write_text(const fs::path& p, const std::string& s) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(s.data(), (std::streamsize) s.size());
    return (bool) f;
}

// Create a small valid pack v-DS4 directory + mirror experts.bin for unit tests.
struct SyntheticPack {
    fs::path pack_dir;
    fs::path primary_experts;
    fs::path mirror_experts;
    fs::path src_json;
    uint32_t n_layers = 4;
    uint32_t n_expert = 16;
    uint32_t blob_bytes = 6144;
    uint32_t stride_bytes = 8192;  // 4096 B aligned
    std::vector<uint8_t> experts_data;
};

static bool create_synthetic_pack(const fs::path& root, SyntheticPack& sp, uint32_t n_layers = 4,
                                  uint32_t n_expert = 16, uint32_t blob_bytes = 6144, uint32_t stride_bytes = 8192) {
    sp.pack_dir = root / "pack";
    fs::create_directories(sp.pack_dir);
    sp.n_layers = n_layers;
    sp.n_expert = n_expert;
    sp.blob_bytes = blob_bytes;
    sp.stride_bytes = stride_bytes;
    sp.primary_experts = sp.pack_dir / "experts.bin";
    sp.mirror_experts = root / "mirror_experts.bin";
    sp.src_json = sp.pack_dir / "experts.bin.src.json";

    const size_t total = (size_t) n_layers * n_expert * stride_bytes;
    sp.experts_data.assign(total, 0);
    for (uint32_t l = 0; l < n_layers; ++l) {
        for (uint32_t e = 0; e < n_expert; ++e) {
            const size_t off = ((size_t) l * n_expert + e) * stride_bytes;
            fill_pattern(sp.experts_data.data() + off, blob_bytes, (uint64_t) l * 100003ull + (uint64_t) e * 97ull + 17ull);
        }
    }
    if (!write_file_bytes(sp.primary_experts, sp.experts_data)) return false;
    if (!write_file_bytes(sp.mirror_experts, sp.experts_data)) return false;

    // index.txt v4
    std::ostringstream idx;
    idx << "# architec pack index v4 -- synthetic test\n";
    idx << "# align 4096 pool 8192 tensors 1 sha256 0000\n";
    idx << "token_embd.weight 8 0 4096 2 5120 128\n";
    if (!write_text(sp.pack_dir / "index.txt", idx.str())) return false;

    // native_experts.txt v6
    std::ostringstream nex;
    nex << "# architec native experts v6: layer gu_type d_type offset blob_bytes stride_bytes gate_off up_off down_off "
           "(n_expert "
        << n_expert << ", total " << total << ", align 4096)\n";
    for (uint32_t l = 0; l < n_layers; ++l) {
        const uint64_t loff = (uint64_t) l * n_expert * stride_bytes;
        nex << l << " 16 22 " << loff << " " << blob_bytes << " " << stride_bytes << " 0 0 0\n";
    }
    if (!write_text(sp.pack_dir / "native_experts.txt", nex.str())) return false;

    // STRP v1 profile (layer-major hot->cold order)
    archi_own::expert_profile::Ranked ranked;
    for (uint32_t l = 0; l < n_layers; ++l) {
        for (uint32_t e = 0; e < n_expert; ++e) {
            ranked.emplace_back((int32_t) l, (int32_t) e);
        }
    }
    std::string perr;
    if (!archi_own::expert_profile::write((sp.pack_dir / "expert-profile-init.bin").string(), n_layers, n_expert,
                                          ranked, perr)) {
        return false;
    }

    // experts.bin.src.json (3-point digest)
    const size_t edge = (std::min<size_t>)(total, (size_t) kEdgeHashBytes);
    const std::string h_head = Sha256::hash_bytes(sp.experts_data.data(), edge);
    const std::string h_tail = Sha256::hash_bytes(sp.experts_data.data() + (total - edge), edge);
    std::ostringstream sj;
    sj << "{\n"
       << "  \"file\": \"experts.bin\",\n"
       << "  \"bytes\": " << total << ",\n"
       << "  \"head_1mib_sha256\": \"" << h_head << "\",\n"
       << "  \"tail_1mib_sha256\": \"" << h_tail << "\"\n"
       << "}\n";
    return write_text(sp.src_json, sj.str());
}

static void test1_integrity_and_fallback() {
    std::puts("[1] DualNvmeExpertReader 3-point integrity check & mirror mismatch fallback");
    TempDirGuard tmp("t1");
    SyntheticPack sp;
    // Use > 1 MiB file (4 layers * 64 experts * 8192 B = 2 MiB) so head 1 MiB and tail 1 MiB are distinct.
    CHECK(create_synthetic_pack(tmp.dir, sp, 4, 64, 6144, 8192));
    CHECK(sp.experts_data.size() == (2u << 20));

    // (a) Valid primary + valid mirror + valid src.json
    {
        DualNvmeExpertReader r;
        std::string err;
        CHECK(r.open(sp.primary_experts.string(), sp.mirror_experts.string(), err));
        CHECK(r.integrity_report().primary_ok);
        CHECK(r.integrity_report().mirror_healthy);
        CHECK(r.integrity_report().src_json_found);
        CHECK(r.integrity_report().src_json_matched);
        CHECK(r.channel(0).healthy.load());
        CHECK(r.channel(1).healthy.load());
        r.close();
    }

    // (b) Missing mirror -> graceful single-drive fallback
    {
        DualNvmeExpertReader r;
        std::string err;
        CHECK(r.open(sp.primary_experts.string(), (tmp.dir / "does_not_exist.bin").string(), err));
        CHECK(r.channel(0).healthy.load());
        CHECK(!r.channel(1).healthy.load());
        CHECK(!r.integrity_report().mirror_healthy);
        CHECK(!r.integrity_report().warning.empty());
        r.close();
    }

    // (c) Corrupted tail 1 MiB in mirror -> mirror.healthy=false, single-drive fallback still reads exact bytes
    {
        std::vector<uint8_t> bad = sp.experts_data;
        bad[bad.size() - 17] ^= 0xFFu;
        const fs::path bad_mirror = tmp.dir / "bad_tail_mirror.bin";
        CHECK(write_file_bytes(bad_mirror, bad));
        DualNvmeExpertReader r;
        std::string err;
        CHECK(r.open(sp.primary_experts.string(), bad_mirror.string(), err));
        CHECK(r.channel(0).healthy.load());
        CHECK(!r.channel(1).healthy.load());
        CHECK(!r.integrity_report().mirror_healthy);
        uint8_t* dst = static_cast<uint8_t*>(alloc_aligned_slab(8192));
        ReadReq req{8192, 8192, dst, 6144, 0, 1};
        IoStats st{};
        CHECK(r.read_batch_async(&req, 1, &st));
        CHECK(st.reads_primary == 1 && st.reads_mirror == 0);
        CHECK(std::memcmp(dst, sp.experts_data.data() + 8192, 8192) == 0);
        free_aligned_slab(dst);
        r.close();
    }

    // (d) Corrupted head 1 MiB in mirror -> fallback
    {
        std::vector<uint8_t> bad = sp.experts_data;
        bad[123] ^= 0xAAu;
        const fs::path bad_mirror = tmp.dir / "bad_head_mirror.bin";
        CHECK(write_file_bytes(bad_mirror, bad));
        DualNvmeExpertReader r;
        std::string err;
        CHECK(r.open(sp.primary_experts.string(), bad_mirror.string(), err));
        CHECK(!r.channel(1).healthy.load());
        r.close();
    }

    // (e) Corrupted src.json head hash -> primary open fails cleanly
    {
        const fs::path bad_json = tmp.dir / "bad.src.json";
        CHECK(write_text(bad_json, "{\"bytes\": 2097152, \"head_1mib_sha256\": \"deadbeef\"}\n"));
        DualNvmeExpertReader r;
        std::string err;
        CHECK(!r.open(sp.primary_experts.string(), "", err, DualNvmeConfig{}, bad_json.string()));
        CHECK(!err.empty());
    }

    // (f) Phase XT-6 Guard 1: Mirror file byte size mismatch -> Fail-Closed error on BOTH reader & arena!
    {
        std::vector<uint8_t> short_mirror(sp.experts_data.begin(), sp.experts_data.begin() + 4096);
        const fs::path mismatch_mirror = tmp.dir / "mismatch_size_mirror.bin";
        CHECK(write_file_bytes(mismatch_mirror, short_mirror));
        {
            DualNvmeExpertReader r;
            std::string err;
            CHECK(!r.open(sp.primary_experts.string(), mismatch_mirror.string(), err));
            CHECK(err.find("size mismatch") != std::string::npos);
        }
        {
            Ds4ArenaSource arena;
            Ds4ArenaConfig acfg{};
            acfg.l1_slot_count = 4;
            acfg.l2_budget_bytes = 64 * 1024;
            std::string err;
            CHECK(!arena.open(sp.pack_dir.string(), mismatch_mirror.string(), acfg, err));
            CHECK(err.find("size mismatch") != std::string::npos);
        }
    }
}

static void test2_dispatch_probe_and_peer_retry() {
    std::puts("[2] Dynamic T_est(d) dispatch, 1-in-32 probe, QD caps, and peer error auto-retry");
    TempDirGuard tmp("t2");
    SyntheticPack sp;
    CHECK(create_synthetic_pack(tmp.dir, sp, 4, 32, 6144, 8192));

    DualNvmeExpertReader r;
    DualNvmeConfig cfg;
    cfg.primary_max_qd = 12;
    cfg.mirror_max_qd = 8;
    cfg.probe_interval = 32;
    std::string err;
    CHECK(r.open(sp.primary_experts.string(), sp.mirror_experts.string(), err, cfg));

    // (a) Pure lock-free selector check: C: faster (8800 vs 6600) so at idle C: is chosen, except 1-in-32 probes go to X:
    int c_picks = 0, x_picks = 0, probes = 0;
    for (int i = 0; i < 64; ++i) {
        bool was_probe = false;
        const int d = r.select_drive_lockfree(10u << 20, 0, false, &was_probe);
        if (d == 0) ++c_picks;
        else if (d == 1) ++x_picks;
        if (was_probe) ++probes;
    }
    CHECK(probes == 2);   // 64 / 32 == 2 forced probes
    CHECK(x_picks == 2);  // both probes targeted the non-selected healthy mirror drive
    CHECK(c_picks == 62);

    // (b) When X: is faster (mock EWMA), T_est(X) < T_est(C) -> selects X:, unless Engram penalty flips it back to C:
    r.set_channel_ewma_for_test(0, 4000.0);
    r.set_channel_ewma_for_test(1, 9000.0);
    CHECK(r.estimate_time_us(1, 8u << 20, 0) < r.estimate_time_us(0, 8u << 20, 0));
    // With 30 in-flight Engram I/Os on X: (+4500 us penalty), C: becomes cheaper than X:
    CHECK(r.estimate_time_us(0, 8u << 20, 30) < r.estimate_time_us(1, 8u << 20, 30));

    // Restore realistic initial EWMA and execute a 48-expert async batch read across both drives.
    r.set_channel_ewma_for_test(0, 8800.0);
    r.set_channel_ewma_for_test(1, 6600.0);
    const size_t n_batch = 48;
    uint8_t* buf = static_cast<uint8_t*>(alloc_aligned_slab(n_batch * sp.stride_bytes));
    CHECK(buf != nullptr);
    std::vector<ReadReq> reqs(n_batch);
    for (size_t i = 0; i < n_batch; ++i) {
        reqs[i] = ReadReq{i * sp.stride_bytes, sp.stride_bytes, buf + i * sp.stride_bytes, sp.blob_bytes, 0, (int32_t) i};
    }
    IoStats st{};
    CHECK(r.read_batch_async(reqs.data(), reqs.size(), &st));
    CHECK(st.reads_total == n_batch);
    CHECK(st.reads_primary > 0 && st.reads_mirror > 0);
    CHECK(st.direct_zero_copy == n_batch && st.slab_bounced == 0);
    for (size_t i = 0; i < n_batch; ++i) {
        CHECK(std::memcmp(buf + i * sp.stride_bytes, sp.experts_data.data() + i * sp.stride_bytes, sp.stride_bytes) == 0);
    }

    // (c) Fault injection on primary (drive 0) -> marks drive 0 unhealthy and transparently retries on mirror (drive 1)
    r.set_channel_ewma_for_test(0, 20000.0);
    r.set_channel_ewma_for_test(1, 1000.0);
    r.inject_drive_error_once(0, 1);
    std::memset(buf, 0, sp.stride_bytes);
    ReadReq one{0, sp.stride_bytes, buf, sp.blob_bytes, 0, 0};
    IoStats st2{};
    CHECK(r.read_batch_async(&one, 1, &st2));
    CHECK(st2.retries == 1);
    CHECK(st2.reads_mirror == 1);
    CHECK(!r.channel(0).healthy.load());
    CHECK(r.channel(0).error_count.load() == 1);
    CHECK(std::memcmp(buf, sp.experts_data.data(), sp.stride_bytes) == 0);

    free_aligned_slab(buf);
    r.close();
}

static void test3_engram_temporal_gate() {
    std::puts("[3] Window-head Engram temporal separation gate + safety timeout");
    TempDirGuard tmp("t3");
    SyntheticPack sp;
    CHECK(create_synthetic_pack(tmp.dir, sp, 2, 16, 6144, 8192));

    DualNvmeExpertReader r;
    DualNvmeConfig cfg;
    cfg.engram_gate_timeout_us = 3000.0;  // 3 ms safety timeout for fast test
    std::string err;
    CHECK(r.open(sp.primary_experts.string(), sp.mirror_experts.string(), err, cfg));

    // Make mirror dramatically faster so without the gate it would always be selected.
    r.set_channel_ewma_for_test(0, 2000.0);
    r.set_channel_ewma_for_test(1, 20000.0);

    std::atomic<uint32_t> fake_engram_inflight{4};
    r.attach_engram_inflight(&fake_engram_inflight);
    r.set_engram_gate_active(true);

    // While gate active & n_engram_inflight > 0 (within timeout), every selection routes to C: (drive 0)
    int gated_cnt = 0;
    for (int i = 0; i < 8; ++i) {
        bool was_gated = false;
        const int d = r.select_drive_lockfree(8192, fake_engram_inflight.load(), true, nullptr, &was_gated);
        CHECK(d == 0);
        if (was_gated) ++gated_cnt;
    }
    CHECK(gated_cnt == 8);

    // Wait past 3 ms safety timeout -> gate must auto-release and allow fast mirror (drive 1)
    std::this_thread::sleep_for(std::chrono::milliseconds(8));
    bool was_gated_after = true;
    const int d_after = r.select_drive_lockfree(8192, 0, true, nullptr, &was_gated_after);
    CHECK(!was_gated_after);
    CHECK(d_after == 1);
    r.set_engram_gate_active(false);

    // End-to-end batch with gate active & external engram inflight > 0 routes 100% to primary
    r.set_engram_gate_active(true);
    uint8_t* buf = static_cast<uint8_t*>(alloc_aligned_slab(4 * sp.stride_bytes));
    ReadReq reqs[4];
    for (int i = 0; i < 4; ++i) reqs[i] = ReadReq{(uint64_t) i * sp.stride_bytes, sp.stride_bytes, buf + i * sp.stride_bytes, sp.blob_bytes, 0, i};
    IoStats st{};
    CHECK(r.read_batch_async(reqs, 4, &st));
    CHECK(st.reads_primary == 4 && st.reads_mirror == 0);
    CHECK(st.engram_gated_to_primary == 4);
    free_aligned_slab(buf);
    r.close();
}

static void test4_and_5_engram_reader() {
    std::puts("[4-5] Ds4EngramReader 48-head row IDs, LBA sort/coalescing, and fixed 8-way true-LRU");
    TempDirGuard tmp("t45");

    // Synthetic Engram table: 192 B header + 4096 rows * 176 B = 721,088 B (padded to 4096 B multiple).
    const uint64_t n_rows = 4096;
    const uint32_t rb = 176;
    const uint64_t table_off = 192;
    const size_t file_bytes = (size_t) align_up_u64(table_off + n_rows * rb, kSectorBytes);
    std::vector<uint8_t> table_file(file_bytes, 0);
    for (uint64_t row = 0; row < n_rows; ++row) {
        fill_pattern(table_file.data() + table_off + row * rb, rb, row * 2654435761ull + 7ull);
    }
    const fs::path gguf_path = tmp.dir / "engram_q5_k.gguf";
    CHECK(write_file_bytes(gguf_path, table_file));

    // Build synthetic model_config.json & engram_token_map.bin matching real deepseek41 schema.
    Ds4EngramConfig cfg{};
    cfg.table_offset = table_off;
    cfg.n_rows = n_rows;
    cfg.row_bytes = rb;
    cfg.max_qd = 64;
    cfg.lru_cache_max_bytes = 64u << 10;  // small 64 KiB fixed cache for LRU hit/eviction test
    cfg.pad_token_id = 2;
    cfg.eos_token_id = 1;

    std::ostringstream mc;
    mc << "{\n";
    mc << "  \"deepseek41.engram.pad_token_id\": 2,\n";
    mc << "  \"tokenizer.ggml.eos_token_id\": 1,\n";
    mc << "  \"deepseek41.ple.layer_multipliers\": [11, 23, 37, 53, 71, 89, 101, 131],\n";
    mc << "  \"deepseek41.ple.head_offsets\": [";
    for (int i = 0; i < 48; ++i) mc << (i ? ", " : "") << (i * 80);
    mc << "],\n  \"deepseek41.ple.head_vocab_sizes\": [";
    for (int i = 0; i < 48; ++i) mc << (i ? ", " : "") << 79;
    mc << "]\n}\n";
    const fs::path mc_path = tmp.dir / "model_config.json";
    CHECK(write_text(mc_path, mc.str()));

    std::vector<int32_t> tmap(256);
    for (int32_t i = 0; i < 256; ++i) tmap[(size_t) i] = (i * 7 + 3) % 200;
    const fs::path tmap_path = tmp.dir / "engram_token_map.bin";
    {
        std::ofstream tf(tmap_path, std::ios::binary | std::ios::trunc);
        tf.write(reinterpret_cast<const char*>(tmap.data()), (std::streamsize) (tmap.size() * 4));
    }

    std::string err;
    CHECK(Ds4EngramReader::load_metadata_from_pack(mc_path.string(), tmap_path.string(), cfg, err));
    CHECK(cfg.token_map.size() == 256);
    CHECK(cfg.head_offsets[47] == 47 * 80);
    CHECK(cfg.layer_multipliers[7] == 131);

    Ds4EngramReader er;
    CHECK(er.open(gguf_path.string(), cfg, err));
    CHECK(er.cache_capacity_rows() > 0 && er.cache_capacity_rows() < 1000);

    // [4] Compute 48 row IDs and verify P0-2 exact formula:
    //   (a) EOS at t-2 does NOT cut lookback (uses compressed tmap[1] and tmap[10]).
    //   (b) Sequence start (raw < 0) and DEAD/image tokens DO cut lookback and pad with tmap[pad_token_id] (tmap[2]).
    {
        const int32_t prev3_eos[3] = {10, 1, 20};  // EOS at t-2 must NOT cut lookback (P0-2)
        uint32_t rows48[48]{};
        er.compute_row_ids_one(30, prev3_eos, rows48);
        const int64_t c0 = tmap[30], c1 = tmap[20], c2 = tmap[1], c3 = tmap[10];
        const uint64_t exp_l0_n2 = ((uint64_t) c0 * 11ull) ^ ((uint64_t) c1 * 23ull);
        const uint64_t exp_l0_n4 = exp_l0_n2 ^ ((uint64_t) c2 * 37ull) ^ ((uint64_t) c3 * 53ull);
        const uint64_t exp_l1_n2 = ((uint64_t) c0 * 71ull) ^ ((uint64_t) c1 * 89ull);
        CHECK(rows48[0] == (uint32_t) (0 + exp_l0_n2 % 79));
        CHECK(rows48[16] == (uint32_t) (16 * 80 + exp_l0_n4 % 79));
        CHECK(rows48[24] == (uint32_t) (24 * 80 + exp_l1_n2 % 79));
    }
    {
        const int32_t prev3_dead[3] = {10, 15, 20};
        const uint8_t dead_mask[3] = {0, 1, 0};  // t-2 is DEAD (image token) -> cuts t-2 and t-3 to tmap[2]
        uint32_t rows48[48]{};
        er.compute_row_ids_one(30, prev3_dead, rows48, false, dead_mask);
        const int64_t comp_pad = tmap[2];
        CHECK(comp_pad != 2);  // ensure compressed pad differs from raw 2
        const int64_t c0 = tmap[30], c1 = tmap[20], c2 = comp_pad, c3 = comp_pad;
        const uint64_t exp_l0_n2 = ((uint64_t) c0 * 11ull) ^ ((uint64_t) c1 * 23ull);
        const uint64_t exp_l0_n4 = exp_l0_n2 ^ ((uint64_t) c2 * 37ull) ^ ((uint64_t) c3 * 53ull);
        CHECK(rows48[0] == (uint32_t) (0 + exp_l0_n2 % 79));
        CHECK(rows48[16] == (uint32_t) (16 * 80 + exp_l0_n4 % 79));
    }
    {
        const int32_t prev3_start[3] = {-1, -1, 20};  // sequence start at t-2 -> cuts t-2 and t-3 to tmap[2]
        uint32_t rows48[48]{};
        er.compute_row_ids_one(30, prev3_start, rows48);
        const int64_t comp_pad = tmap[2];
        const int64_t c0 = tmap[30], c1 = tmap[20], c2 = comp_pad, c3 = comp_pad;
        const uint64_t exp_l0_n4 = ((uint64_t) c0 * 11ull) ^ ((uint64_t) c1 * 23ull) ^
                                   ((uint64_t) c2 * 37ull) ^ ((uint64_t) c3 * 53ull);
        CHECK(rows48[16] == (uint32_t) (16 * 80 + exp_l0_n4 % 79));
    }

    // [5a] Verify LBA-ascending sort and same-4K-sector coalescing
    // Rows 1, 5, 10, 2 (unordered!) all fall inside the first 4096 B sector (192 + 10*176 + 176 = 2128 < 4096)
    // Row 22 straddles the 4096 B boundary: 192 + 22*176 = 4064 .. 4240 -> upgrades window to 8192 B
    // Row 500 is in a far sector
    std::vector<uint8_t> out_coal(6 * rb, 0);
    const uint32_t coal_ids[6] = {500, 10, 2, 22, 5, 1};
    std::vector<std::pair<uint32_t, uint8_t*>> misses;
    for (int i = 0; i < 6; ++i) misses.emplace_back(coal_ids[i], out_coal.data() + i * rb);
    std::vector<Ds4EngramReader::CoalescedWindow> wins;
    uint64_t coalesced_rows = 0;
    Ds4EngramReader::build_coalesced_windows(misses, table_off, rb, 1, wins, coalesced_rows);
    CHECK(wins.size() == 2);              // 5 rows merged into 1 8KiB window + 1 far window!
    CHECK(coalesced_rows == 4);
    CHECK(wins[0].file_offset == 0 && wins[0].length == 8192);
    CHECK(wins[1].file_offset > wins[0].file_offset);  // strictly LBA ascending

    // [5b] Execute actual async Direct I/O read -> verify byte-exactness + coalescing + second-pass 100% LRU hit
    Ds4EngramStats st1{}, st2{};
    CHECK(er.fetch_rows_sync(coal_ids, 6, out_coal.data(), &st1));
    CHECK(st1.cache_hits == 0 && st1.cache_misses == 6);
    CHECK(st1.physical_reads == 2);
    CHECK(st1.coalesced_rows == 4);
    for (int i = 0; i < 6; ++i) {
        const uint8_t* exp = table_file.data() + table_off + (uint64_t) coal_ids[i] * rb;
        CHECK(std::memcmp(out_coal.data() + i * rb, exp, rb) == 0);
    }

    std::fill(out_coal.begin(), out_coal.end(), 0);
    CHECK(er.fetch_rows_sync(coal_ids, 6, out_coal.data(), &st2));
    CHECK(st2.cache_hits == 6 && st2.cache_misses == 0 && st2.physical_reads == 0);
    for (int i = 0; i < 6; ++i) {
        const uint8_t* exp = table_file.data() + table_off + (uint64_t) coal_ids[i] * rb;
        CHECK(std::memcmp(out_coal.data() + i * rb, exp, rb) == 0);
    }
    CHECK(er.n_engram_inflight() == 0);
    er.close();
}

static void test6_arena_3tier_and_mem_decommit() {
    std::puts("[6] Ds4ArenaSource 3-tier pool, Stage 1 MEM_DECOMMIT yield (reader-safe), and L3 fallback");
    TempDirGuard tmp("t6");
    SyntheticPack sp;
    // 4 layers * 16 experts = 64 experts * 8192 B = 512 KiB
    CHECK(create_synthetic_pack(tmp.dir, sp, 4, 16, 6144, 8192));

    Ds4ArenaSource arena;
    Ds4ArenaConfig cfg{};
    cfg.l1_slot_count = 8;               // ranks 0..7 -> L1
    cfg.l2_budget_bytes = 256u << 10;    // ranks 8..39 (32 experts = 256 KiB) -> L2
    cfg.l2_slab_bytes = 64u << 10;       // 4 slabs of 64 KiB each (8 experts per slab)
    cfg.try_virtual_lock = true;
    std::string err;
    CHECK(arena.open(sp.pack_dir.string(), sp.mirror_experts.string(), cfg, err));

    const auto st0 = arena.stats();
    CHECK(st0.total_experts == 64);
    CHECK(st0.l1_experts == 8);
    CHECK(st0.l2_experts == 32);
    CHECK(st0.l3_experts == 24);
    CHECK(st0.l2_slabs_allocated == 4 && st0.l2_slabs_live == 4);
    CHECK(arena.host_pin_locked_bytes() == (256u << 10));

    // Verify tier placement and byte-exact L2 zero-copy view on coldest L2 expert (rank 39 -> layer 2, expert 7)
    const auto [cold_l, cold_e] = arena.metadata().ranked[39];
    CHECK(arena.locate_tier(cold_l, cold_e) == ExpertTier::L2);

    // Reader-safety test: hold an L2View on the coldest slab while another thread calls yield_cold_host_pin_bytes!
    std::atomic<bool> yield_done{false};
    std::atomic<uint64_t> freed_bytes{0};
    {
        auto pinned = arena.acquire_l2_view(cold_l, cold_e);
        CHECK((bool) pinned);
        const size_t exp_off = ((size_t) cold_l * sp.n_expert + (size_t) cold_e) * sp.stride_bytes;
        CHECK(std::memcmp(pinned.data(), sp.experts_data.data() + exp_off, sp.stride_bytes) == 0);

        std::thread yielder([&]() {
            const uint64_t f = arena.yield_cold_host_pin_bytes(64u << 10);
            freed_bytes.store(f, std::memory_order_release);
            yield_done.store(true, std::memory_order_release);
        });
        // Give yielder time to hit active_readers wait barrier; it MUST NOT decommit while `pinned` is alive.
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        CHECK(!yield_done.load(std::memory_order_acquire));
        // Memory is still readable and intact!
        CHECK(std::memcmp(pinned.data(), sp.experts_data.data() + exp_off, sp.stride_bytes) == 0);
        pinned.reset();  // release reader -> yielder completes MEM_DECOMMIT immediately
        yielder.join();
    }
    CHECK(yield_done.load());
    CHECK(freed_bytes.load() == (64u << 10));
    CHECK(arena.locate_tier(cold_l, cold_e) == ExpertTier::L3);
    CHECK(arena.host_pin_locked_bytes() == (192u << 10));
    CHECK(arena.stats().l2_slabs_decommitted == 1);

    // Demoted expert now seamlessly falls back to L3 DualNvmeExpertReader with exact byte parity!
    uint8_t* dst = static_cast<uint8_t*>(alloc_aligned_slab(sp.stride_bytes));
    bool from_l2 = true;
    CHECK(arena.read_expert_host(cold_l, cold_e, dst, &from_l2));
    CHECK(!from_l2);
    const size_t exp_off = ((size_t) cold_l * sp.n_expert + (size_t) cold_e) * sp.stride_bytes;
    CHECK(std::memcmp(dst, sp.experts_data.data() + exp_off, sp.stride_bytes) == 0);

    // Hotter L2 expert (rank 8 -> layer 0, expert 8) is still served from L2!
    const auto [hot_l, hot_e] = arena.metadata().ranked[8];
    CHECK(arena.locate_tier(hot_l, hot_e) == ExpertTier::L2);
    CHECK(arena.read_expert_host(hot_l, hot_e, dst, &from_l2));
    CHECK(from_l2);
    const size_t hot_off = ((size_t) hot_l * sp.n_expert + (size_t) hot_e) * sp.stride_bytes;
    CHECK(std::memcmp(dst, sp.experts_data.data() + hot_off, sp.stride_bytes) == 0);

    free_aligned_slab(dst);
    arena.close();
}

static void test7_cancelioex_safe_shutdown() {
    std::puts("[7] CancelIoEx + full IOCP drain safe shutdown under active I/O");
    TempDirGuard tmp("t7");
    SyntheticPack sp;
    CHECK(create_synthetic_pack(tmp.dir, sp, 4, 32, 6144, 8192));

    DualNvmeExpertReader r;
    DualNvmeConfig cfg;
    cfg.slab_slot_count = 8;
    cfg.slab_slot_bytes = sp.stride_bytes;
    std::string err;
    CHECK(r.open(sp.primary_experts.string(), sp.mirror_experts.string(), err, cfg));

    const size_t n = 64;
    uint8_t* buf = static_cast<uint8_t*>(alloc_aligned_slab(n * sp.stride_bytes));
    std::vector<ReadReq> reqs(n);
    for (size_t i = 0; i < n; ++i) {
        reqs[i] = ReadReq{(i % 32) * sp.stride_bytes, sp.stride_bytes, buf + i * sp.stride_bytes, sp.blob_bytes, 0, (int32_t) (i % 32)};
    }
    const uint64_t tid = r.submit_prefetch(reqs.data(), reqs.size());
    CHECK(tid != 0);
    // Immediately invoke close() while overlapped reads are in flight: must CancelIoEx, drain IOCP to 0, and return cleanly.
    r.close();
    CHECK(!r.is_open());
    CHECK(r.channel(0).inflight_ops.load() == 0);
    CHECK(r.channel(1).inflight_ops.load() == 0);
    free_aligned_slab(buf);
}

static void test10_is_prefetch_ready_nonblocking_probe() {
    std::puts("[10] DualNvmeExpertReader::is_prefetch_ready non-blocking completion probe (XT-5 L3 pipeline)");
    TempDirGuard tmp("t10");
    SyntheticPack sp;
    CHECK(create_synthetic_pack(tmp.dir, sp, 4, 32, 6144, 8192));

    DualNvmeExpertReader r;
    DualNvmeConfig cfg;
    cfg.slab_slot_count = 8;
    cfg.slab_slot_bytes = sp.stride_bytes;
    std::string err;
    CHECK(r.open(sp.primary_experts.string(), sp.mirror_experts.string(), err, cfg));
    const DualNvmeExpertReader& cr = r;  // method must be callable on a const reader

    // Ticket 0 and unknown tickets are never "ready".
    CHECK(!cr.is_prefetch_ready(0));
    CHECK(!cr.is_prefetch_ready(0xDEADBEEFull));

    const size_t n = 8;
    uint8_t* buf = static_cast<uint8_t*>(alloc_aligned_slab(n * sp.stride_bytes));
    std::vector<ReadReq> reqs(n);
    for (size_t i = 0; i < n; ++i) {
        reqs[i] = ReadReq{i * sp.stride_bytes, sp.stride_bytes, buf + i * sp.stride_bytes, sp.blob_bytes, 0, (int32_t) i};
    }
    const uint64_t tid = r.submit_prefetch(reqs.data(), reqs.size());
    CHECK(tid != 0);

    // Poll without blocking until every read of the ticket has completed (bounded to 10 s).
    const auto t0 = std::chrono::steady_clock::now();
    bool ready = false;
    while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(10)) {
        if (cr.is_prefetch_ready(tid)) { ready = true; break; }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    CHECK(ready);
    // Probing never consumes the ticket: still ready, and await_prefetch returns immediately with exact bytes.
    CHECK(cr.is_prefetch_ready(tid));
    CHECK(r.await_prefetch(tid));
    for (size_t i = 0; i < n; ++i) {
        CHECK(std::memcmp(buf + i * sp.stride_bytes, sp.experts_data.data() + i * sp.stride_bytes, sp.blob_bytes) == 0);
    }
    // After await the ticket is retired.
    CHECK(!cr.is_prefetch_ready(tid));

    r.close();
    free_aligned_slab(buf);
}

struct MockDs4Ops {
    static inline std::atomic<int> allocs{0};
    static inline std::atomic<int> touches{0};
    static inline std::atomic<int> frees{0};
    static Ds4Progress& progress() {
        static Ds4Progress p;
        return p;
    }
    static bool gpu_alloc_device(void** p, size_t n) {
        *p = std::malloc(n);
        allocs.fetch_add(1);
        return *p != nullptr;
    }
    static bool gpu_memset(void* p, int v, size_t n) {
        std::memset(p, v, n);
        touches.fetch_add(1);
        return true;
    }
    static void gpu_free(void* p) {
        std::free(p);
        frees.fetch_add(1);
    }
};

static void test8_eviction_guard_wiring() {
    std::puts("[8] AD-492 ServeEvictionGuard<MockDs4Ops, Ds4ArenaSource> & Stage 1 / 0xE000004D integration");
    TempDirGuard tmp("t8");
    SyntheticPack sp;
    CHECK(create_synthetic_pack(tmp.dir, sp, 4, 16, 6144, 8192));

    Ds4ArenaSource arena;
    Ds4ArenaConfig acfg{};
    acfg.l1_slot_count = 0;
    acfg.l2_budget_bytes = 256u << 10;
    acfg.l2_slab_bytes = 64u << 10;
    std::string err;
    CHECK(arena.open(sp.pack_dir.string(), sp.mirror_experts.string(), acfg, err));

    // (a) Verify unmodified ServeEvictionGuard<MockDs4Ops, Ds4ArenaSource> instantiates, arms, and touches GPU.
    {
        MockDs4Ops::allocs.store(0);
        MockDs4Ops::touches.store(0);
        MockDs4Ops::frees.store(0);
#if defined(_WIN32)
        ::_putenv_s("ARCHI_EVICT_GUARD", "1");
        ::_putenv_s("ARCHI_EVICT_TOUCH_S", "1");
#endif
        Ds4ServeEvictionGuard<MockDs4Ops> guard(arena, false);
        CHECK(guard.active());
        CHECK(MockDs4Ops::allocs.load() == 1);
        guard.request_begin();
        guard.mark_gpu_activity();
        guard.request_end();
        {
            Ds4ServeEvictionGuard<MockDs4Ops>::ScopedAuxGpuOp aux(&guard);
        }
#if defined(_WIN32)
        ::_putenv_s("ARCHI_EVICT_GUARD", "");
        ::_putenv_s("ARCHI_EVICT_TOUCH_S", "");
#endif
    }
    CHECK(MockDs4Ops::frees.load() == 1);

    // (b) Drive EvictionGuard directly against live Ds4ArenaSource: Stage 1 relief triggers real MEM_DECOMMIT,
    //     and once all L2 slabs are yielded, commit exhaustion triggers 0xE000004D.
    constexpr uint64_t MiB = 1ull << 20;
    constexpr uint64_t GiB = 1ull << 30;
    struct FakeOs {
        Ds4ArenaSource* arena = nullptr;
        std::atomic<uint64_t> now{10000};
        std::atomic<uint64_t> ws{2 * GiB};
        std::atomic<uint64_t> avail{8 * GiB};
        std::atomic<uint64_t> pf{16 * GiB};
        std::atomic<uint32_t> term_code{0};
    } fos;
    fos.arena = &arena;

    GuardOsOps ops;
    ops.ctx = &fos;
    ops.now_ms = [](void* c) { return static_cast<FakeOs*>(c)->now.load(); };
    ops.sample_mem = [](void* c) {
        auto* f = static_cast<FakeOs*>(c);
        MemSnapshot m;
        m.proc_ws = f->ws.load();
        m.avail_phys = f->avail.load();
        m.avail_pagefile = f->pf.load();
        m.ok = true;
        return m;
    };
    ops.terminate = [](void* c, uint32_t code) { static_cast<FakeOs*>(c)->term_code.store(code); };
    ops.stage1_yield = [](void* c, uint64_t target) -> uint64_t {
        return static_cast<FakeOs*>(c)->arena->yield_cold_host_pin_bytes(target);
    };
    ops.intentional_pin_bytes = [](void* c) -> uint64_t {
        return static_cast<FakeOs*>(c)->arena->host_pin_locked_bytes();
    };

    EvictionGuardConfig gcfg;
    gcfg.stage1_yield_chunk_bytes = 128u << 10;  // yield 2 slabs (128 KiB) per Stage 1 step
    EvictionGuard eg(gcfg, ops);
    eg.arm(false);
    CHECK(arena.host_pin_locked_bytes() == (256u << 10));

    // Drop avail_phys below 2.5 GiB -> Stage 1 yields 128 KiB (2 slabs) from Ds4ArenaSource!
    fos.now += 3000;
    fos.avail.store(2000 * MiB);
    CHECK(eg.evaluate_once() == TriggerReason::None);
    CHECK(eg.stage1_yield_count() == 1);
    CHECK(eg.stage1_freed_bytes() == (128u << 10));
    CHECK(arena.host_pin_locked_bytes() == (128u << 10));

    // Second Stage 1 step after cooldown yields the final 128 KiB
    fos.now += 3000;
    CHECK(eg.evaluate_once() == TriggerReason::None);
    CHECK(arena.host_pin_locked_bytes() == 0);
    CHECK(arena.stats().l2_slabs_decommitted == 4);

    // Now L2 is empty; avail_phys drops below 768 MiB for 3 consecutive polls -> SystemCommitExhausted (0xE000004D)
    fos.now += 3000;
    fos.avail.store(512 * MiB);
    CHECK(eg.evaluate_once() == TriggerReason::None);
    fos.now += 100;
    CHECK(eg.evaluate_once() == TriggerReason::None);
    fos.now += 100;
    CHECK(eg.evaluate_once() == TriggerReason::SystemCommitExhausted);
    CHECK(gcfg.exit_code == 0xE000004Du);

    arena.close();
}

static void test9_engram_mxfp8_dual_format() {
    std::puts("[9] Ds4EngramReader dual-format auto-detect (MXFP8 264B/row + 272B slot stride vs Q5_K 176B/row)");
    TempDirGuard td("engram_mxfp8");
    const uint64_t n_rows_l01 = 64;
    const uint64_t n_rows_l14 = 64;
    const uint64_t n_rows = n_rows_l01 + n_rows_l14;
    const fs::path bin_path = td.dir / "engram_mxfp8.bin";

    std::vector<uint8_t> file_buf(kDs4EngramMxfp8HeaderBytes + n_rows * kDs4EngramMxfp8RowBytes, 0u);
    std::memcpy(file_buf.data(), "DS4ENGM8", 8);
    const uint32_t ver = 1u, rb = kDs4EngramMxfp8RowBytes, dim = 256u, gs = 32u, flags = 1u;
    const uint64_t toff = kDs4EngramMxfp8HeaderBytes;
    std::memcpy(file_buf.data() + 8, &ver, 4);
    std::memcpy(file_buf.data() + 12, &rb, 4);
    std::memcpy(file_buf.data() + 16, &dim, 4);
    std::memcpy(file_buf.data() + 20, &gs, 4);
    std::memcpy(file_buf.data() + 24, &toff, 8);
    std::memcpy(file_buf.data() + 32, &n_rows_l01, 8);
    std::memcpy(file_buf.data() + 40, &n_rows_l14, 8);
    std::memcpy(file_buf.data() + 48, &n_rows, 8);
    std::memcpy(file_buf.data() + 56, &flags, 4);
    for (uint64_t r = 0; r < n_rows; ++r) {
        fill_pattern(file_buf.data() + toff + r * rb, rb, 0x55AA0000ull + r);
    }
    CHECK(write_file_bytes(bin_path, file_buf));

    Ds4EngramConfig cfg{};
    cfg.format = Ds4EngramFormat::Auto;
    cfg.lru_cache_max_bytes = 2ull << 20;
    Ds4EngramReader reader;
    std::string err;
    CHECK(reader.open(bin_path.string(), cfg, err));
    CHECK(reader.is_mxfp8());
    CHECK(reader.config().row_bytes == 264u);
    CHECK(reader.config().table_offset == 4096ull);
    CHECK(reader.config().n_rows == n_rows);
    CHECK(reader.gpu_slot_stride() == 272u);

    // Cold miss fetch + warm LRU hit fetch with 272 B stride padding guard
    const uint32_t rids[6] = {0u, 15u, 63u, 64u, 99u, 127u};
    std::vector<uint8_t> out_cold(6u * 272u, 0xA5u);
    Ds4EngramStats st_cold{};
    CHECK(reader.fetch_rows_sync(rids, 6u, out_cold.data(), &st_cold, 15000, 272u));
    CHECK(st_cold.cache_misses == 6u);
    for (size_t i = 0; i < 6u; ++i) {
        const uint8_t* exp = file_buf.data() + toff + (size_t) rids[i] * 264u;
        CHECK(std::memcmp(out_cold.data() + i * 272u, exp, 264u) == 0);
        // Padding bytes [264..271] must remain untouched
        for (size_t p = 264u; p < 272u; ++p) CHECK(out_cold[i * 272u + p] == 0xA5u);
    }
    std::vector<uint8_t> out_warm(6u * 272u, 0x5Au);
    Ds4EngramStats st_warm{};
    CHECK(reader.fetch_rows_sync(rids, 6u, out_warm.data(), &st_warm, 15000, 272u));
    CHECK(st_warm.cache_hits == 6u && st_warm.cache_misses == 0u);
    for (size_t i = 0; i < 6u; ++i) {
        const uint8_t* exp = file_buf.data() + toff + (size_t) rids[i] * 264u;
        CHECK(std::memcmp(out_warm.data() + i * 272u, exp, 264u) == 0);
    }
    reader.close();
}

static void test11_dynamic_l1_promote_demote_and_backing() {
    std::puts("[11] Phase XT-6 Track 1: O(1) dynamic L1 promote/demote & backing tier preservation");
    TempDirGuard tmp("t11");
    SyntheticPack sp;
    CHECK(create_synthetic_pack(tmp.dir, sp, 4, 16, 4096, 4096));

    Ds4ArenaSource arena;
    Ds4ArenaConfig acfg{};
    acfg.l1_slot_count = 8;
    acfg.l2_budget_bytes = 16u * 4096u;
    acfg.l2_slab_bytes = 8u * 4096u;
    acfg.use_ro_file_map = false;
    std::string err;
    CHECK(arena.open(sp.pack_dir.string(), sp.mirror_experts.string(), acfg, err));

    // Find one initial L1, one L2, and one L3 expert.
    int32_t l1_l = -1, l1_e = -1, l2_l = -1, l2_e = -1, l3_l = -1, l3_e = -1;
    for (int32_t l = 0; l < 4; ++l) {
        for (int32_t e = 0; e < 16; ++e) {
            const ExpertTier t = arena.locate_tier(l, e);
            if (t == ExpertTier::L1 && l1_l < 0) { l1_l = l; l1_e = e; }
            else if (t == ExpertTier::L2 && l2_l < 0) { l2_l = l; l2_e = e; }
            else if (t == ExpertTier::L3 && l3_l < 0) { l3_l = l; l3_e = e; }
        }
    }
    CHECK(l1_l >= 0 && l2_l >= 0 && l3_l >= 0);

    // 1. Demote initial L1 -> must fall back to L3 (not in L2 slabs)
    CHECK(arena.dynamic_demote_from_l1(l1_l, l1_e) == ExpertTier::L3);
    CHECK(arena.locate_tier(l1_l, l1_e) == ExpertTier::L3);

    // 2. Promote L2 expert into L1 -> locate_tier becomes L1, yet live L2 backing remains intact
    CHECK(arena.has_live_l2_backing(l2_l, l2_e));
    arena.dynamic_promote_to_l1(l2_l, l2_e, 0u);
    CHECK(arena.locate_tier(l2_l, l2_e) == ExpertTier::L1);
    CHECK(arena.has_live_l2_backing(l2_l, l2_e));

    // 3. Evict that promoted L2 expert back from L1 -> restores directly to L2 (0 B D2H writeback!)
    CHECK(arena.dynamic_demote_from_l1(l2_l, l2_e) == ExpertTier::L2);
    CHECK(arena.locate_tier(l2_l, l2_e) == ExpertTier::L2);
    {
        auto v = arena.acquire_l2_view(l2_l, l2_e);
        CHECK(static_cast<bool>(v));
        const uint64_t off = arena.metadata().expert_offset(l2_l, l2_e);
        CHECK(std::memcmp(v.data(), sp.experts_data.data() + off, 4096u) == 0);
    }

    // 4. Promote L2 expert, yield ALL L2 slabs (Stage-1 decommit), then demote from L1 -> safely returns L3 (never dangling!)
    arena.dynamic_promote_to_l1(l2_l, l2_e, 1u);
    CHECK(arena.yield_cold_host_pin_bytes(1024ull * 1024ull) > 0u);
    CHECK(arena.locate_tier(l2_l, l2_e) == ExpertTier::L1);  // stayed resident in L1 during L2 yield
    CHECK(arena.dynamic_demote_from_l1(l2_l, l2_e) == ExpertTier::L3);
    CHECK(arena.locate_tier(l2_l, l2_e) == ExpertTier::L3);

    // 5. Promote L3 -> L1 -> demote -> L3
    arena.dynamic_promote_to_l1(l3_l, l3_e, 2u);
    CHECK(arena.locate_tier(l3_l, l3_e) == ExpertTier::L1);
    CHECK(arena.dynamic_demote_from_l1(l3_l, l3_e) == ExpertTier::L3);
    arena.close();
}

static void test12_stochastic_draft_temp_scale_lossless() {
    std::puts("[12] Phase XT-7A/XT-11A: Lossless stochastic draft_temp_scale (0.3, 0.5, 0.65, 1.0) Rejection Sampling TV & Chi-Sq");
    archi_own::lang_guard::BiasGroupRegistry reg;
    std::string gerr;

    const std::vector<float> tgt_logits = {
        2.40f, 2.05f, 1.60f, 1.15f, 0.80f, 0.45f, 0.10f, -0.35f,
        -0.80f, -1.40f, -2.10f, -3.00f, -4.00f, -5.00f, -6.00f, -7.00f
    };
    const std::vector<float> drf_logits = {
        1.95f, 2.25f, 1.10f, 1.50f, 0.55f, 0.70f, -0.10f, -0.50f,
        -1.00f, -1.70f, -2.40f, -3.20f, -4.20f, -5.10f, -6.20f, -7.10f
    };
    const uint32_t V = (uint32_t) tgt_logits.size();
    const std::vector<int32_t> empty_recent;

    const float t_target = 0.6f;
    const float scales[4] = {0.30f, 0.50f, 0.65f, 1.00f};
    double max_q_peak[4] = {0.0, 0.0, 0.0, 0.0};

    for (int si = 0; si < 4; ++si) {
        const float sc = scales[si];
        archi_ds4::Ds4ServeSampling sp{};
        sp.base.temperature = t_target;
        sp.base.top_k = 12;
        sp.base.top_p = 0.95f;
        sp.base.seed = 2026121901ull + (uint64_t) si * 131ull;

        archi_ds4::Ds4TokenSampler sampler;
        sampler.prepare(V, sp, reg, gerr);
        CHECK(gerr.empty());
        CHECK(std::fabs(sampler.temperature() - t_target) < 1e-6f);

        archi_ds4::SparseProbDist p_dist, q_dist;
        sampler.compute_distribution(tgt_logits.data(), empty_recent, p_dist);
        const float t_draft = (std::max)(0.05f, t_target * sc);
        sampler.compute_distribution(drf_logits.data(), empty_recent, q_dist, (sc != 1.0f) ? t_draft : -1.0f);

        CHECK(!p_dist.items.empty() && !q_dist.items.empty());
        max_q_peak[si] = q_dist.items[0].second;

        constexpr int kTrials = 200000;
        std::vector<int> counts(V, 0);
        int acc_cnt = 0;
        for (int t = 0; t < kTrials; ++t) {
            const int32_t x = sampler.sample_from_dist(q_dist);
            int32_t out_tok = -1;
            if (sampler.speculative_accept_or_resample(p_dist, q_dist, x, out_tok)) ++acc_cnt;
            CHECK(out_tok >= 0 && (uint32_t) out_tok < V);
            CHECK(p_dist.prob_of(out_tok) > 0.0);
            ++counts[(size_t) out_tok];
        }

        double tv = 0.0;
        double chi2 = 0.0;
        int valid_bins = 0;
        for (uint32_t v = 0; v < V; ++v) {
            const double pv = p_dist.prob_of((int32_t) v);
            const double emp = (double) counts[v] / (double) kTrials;
            tv += 0.5 * std::fabs(emp - pv);
            const double exp_cnt = pv * (double) kTrials;
            if (exp_cnt >= 5.0) {
                const double diff = (double) counts[v] - exp_cnt;
                chi2 += (diff * diff) / exp_cnt;
                ++valid_bins;
            }
        }
        const int df = (valid_bins > 1) ? (valid_bins - 1) : 1;
        // Conservative upper bound at p ~ 1e-4 for Pearson chi-squared
        const double chi2_limit = (double) df + 4.5 * std::sqrt(2.0 * (double) df) + 12.0;
        std::printf("  scale=%.2f (T_draft=%.3f): TV=%.5f chi2=%.2f (df=%d, lim=%.1f) accept=%.4f q_top1=%.4f\n",
                    sc, t_draft, tv, chi2, df, chi2_limit, (double) acc_cnt / (double) kTrials, max_q_peak[si]);
        CHECK(tv < 0.006);
        CHECK(chi2 < chi2_limit);
    }
    // Sharper draft temperature must monotonically increase top-1 proposal mass
    CHECK(max_q_peak[0] > max_q_peak[1] && max_q_peak[1] > max_q_peak[2] && max_q_peak[2] > max_q_peak[3]);
}

static void test13_l1_hysteresis_policy() {
    std::puts("[13] Phase XT-7A: Dynamic L1 hysteresis (margin, cooldown, per-round cap & priority ordering)");
    using namespace archi_own::ds4_l1_policy;

    // 1. Cooldown checks
    CHECK(!is_slot_in_cooldown(10u, 0u, 16u));    // initial STRP slot is never cooldown-protected
    CHECK(!is_slot_in_cooldown(10u, 5u, 0u));     // cooldown disabled
    CHECK(is_slot_in_cooldown(10u, 10u, 16u));    // same round -> protected
    CHECK(is_slot_in_cooldown(25u, 10u, 16u));    // delta=15 < 16 -> protected
    CHECK(!is_slot_in_cooldown(26u, 10u, 16u));   // delta=16 == 16 -> evictable again

    // 2. Hysteresis margin checks (Pass 1/2 always unobstructed; Pass 3 enforces margin)
    CHECK(clears_promote_margin(3u, 0u, 0u, false));
    CHECK(clears_promote_margin(4u, 3u, 0u, true));    // legacy strict >
    CHECK(!clears_promote_margin(3u, 3u, 0u, true));
    CHECK(!clears_promote_margin(4u, 3u, 2u, true));   // margin=2 blocks diff=1 on Pass 3
    CHECK(clears_promote_margin(5u, 3u, 2u, true));    // margin=2 allows diff=2 on Pass 3
    CHECK(!clears_promote_margin(2u, 5u, 2u, true));   // underflow-safe false
    CHECK(clears_promote_margin(1u, 0u, 2u, false));   // Pass 1/2 (0-hit) is NOT blocked by margin
    CHECK(clears_promote_margin(2u, 0u, 2u, false));

    // 3. Per-round cap & descending hit priority (ties broken by ascending expert ID)
    CHECK(remaining_round_budget(0u, 0u) == 0xFFFFFFFFu);
    CHECK(remaining_round_budget(2u, 4u) == 2u);
    CHECK(remaining_round_budget(4u, 4u) == 0u);
    CHECK(remaining_round_budget(7u, 4u) == 0u);

    std::vector<PromoteCandidate> cands = {
        {10, 4u, false},
        {3, 9u, true},
        {7, 6u, false},
        {2, 6u, false},
        {15, 12u, false},
        {8, 4u, true},
    };
    const auto top3 = select_top_candidates_for_layer(cands, 3u);
    CHECK(top3.size() == 3u);
    CHECK(top3[0] == 15 && top3[1] == 3 && top3[2] == 2); // hits 12, 9, 6 (eid 2 < eid 7)
    const auto empty_sel = select_top_candidates_for_layer(cands, 0u);
    CHECK(empty_sel.empty());
}

static void test14_l1_pass3_margin_and_fair_layer_distribution() {
    std::puts("[14] Phase XT-7A.1: Pass-3-only margin & 40-layer fair rotating promotion budget (no shallow monopoly)");
    using namespace archi_own::ds4_l1_policy;

    // 1. Verify Pass 1/2 (pass3_active_victim=false) is never blocked even for large margin,
    //    while Pass 3 (pass3_active_victim=true) strictly enforces cand_hits >= victim_hits + margin.
    for (uint32_t margin : {1u, 2u, 5u, 10u}) {
        CHECK(clears_promote_margin(1u, 0u, margin, false));
        CHECK(clears_promote_margin(3u, 0u, margin, false));
        CHECK(!clears_promote_margin(3u + margin - 1u, 3u, margin, true));
        CHECK(clears_promote_margin(3u + margin, 3u, margin, true));
        CHECK(!clears_promote_margin(0u, 3u, margin, true));
    }

    // 2. Verify per-layer-only cap (max_round=0, max_layer=2) gives every layer exactly 2 slots per round.
    constexpr uint32_t kLayers = 40u;
    for (uint32_t l = 0u; l < kLayers; ++l) {
        CHECK(compute_layer_promote_budget(l, kLayers, 1ull, 0u, 0u, 2u) == 2u);
        CHECK(compute_layer_promote_budget(l, kLayers, 1ull, 0u, 0u, 0u) == 0xFFFFFFFFu);
    }

    // 3. Simulate 40 rounds where ALL 40 layers request promotions every round under max_round=4 (max_layer=0).
    //    Because stride=7 is coprime to 40, every layer MUST receive exactly 4 promotion slots (0 shallow monopoly!).
    std::vector<uint32_t> per_layer_grants(kLayers, 0u);
    uint32_t total_grants = 0u;
    for (uint64_t r = 1ull; r <= 40ull; ++r) {
        uint32_t round_used = 0u;
        for (uint32_t l = 0u; l < kLayers; ++l) {
            const uint32_t b = compute_layer_promote_budget(l, kLayers, r, round_used, 4u, 0u);
            if (b > 0u) {
                per_layer_grants[l] += b;
                round_used += b;
                total_grants += b;
            }
        }
        CHECK(round_used == 4u);
    }
    CHECK(total_grants == 160u);
    uint32_t min_g = UINT32_MAX, max_g = 0u;
    for (uint32_t l = 0u; l < kLayers; ++l) {
        min_g = (std::min)(min_g, per_layer_grants[l]);
        max_g = (std::max)(max_g, per_layer_grants[l]);
    }
    CHECK(min_g == 4u && max_g == 4u);

    // 4. Verify spill-forward with downstream priority protection when an early priority layer has 0 candidates:
    //    For round_seq=1, rot_L0 = 7 -> priority layers are L07, L08, L09, L10 (max_round=4).
    //    If L07 has no candidates (round_used remains 0), L08 can still take 1, L09 takes 1, L10 takes 1,
    //    and L11 (non-priority) inherits the 1 unused slot from L07 while L00..L06 get 0 (downstream reserved).
    {
        uint32_t round_used = 0u;
        for (uint32_t l = 0u; l < 7u; ++l) {
            CHECK(compute_layer_promote_budget(l, kLayers, 1ull, round_used, 4u, 0u) == 0u);
        }
        CHECK(compute_layer_promote_budget(7u, kLayers, 1ull, round_used, 4u, 0u) == 1u);
        // L07 skips (0 candidates -> round_used stays 0)
        CHECK(compute_layer_promote_budget(8u, kLayers, 1ull, round_used, 4u, 0u) == 1u);
        round_used += 1u;
        CHECK(compute_layer_promote_budget(9u, kLayers, 1ull, round_used, 4u, 0u) == 1u);
        round_used += 1u;
        CHECK(compute_layer_promote_budget(10u, kLayers, 1ull, round_used, 4u, 0u) == 1u);
        round_used += 1u;
        // L11 inherits the 1 unused slot from L07
        CHECK(compute_layer_promote_budget(11u, kLayers, 1ull, round_used, 4u, 0u) == 1u);
        round_used += 1u;
        CHECK(round_used == 4u);
        CHECK(compute_layer_promote_budget(12u, kLayers, 1ull, round_used, 4u, 0u) == 0u);
    }

    // 5. Verify combined max_round=16 + max_layer=2 across 40 rounds distributes uniformly (16 grants/layer).
    std::vector<uint32_t> per_layer_16(kLayers, 0u);
    for (uint64_t r = 1ull; r <= 40ull; ++r) {
        uint32_t round_used = 0u;
        for (uint32_t l = 0u; l < kLayers; ++l) {
            const uint32_t b = compute_layer_promote_budget(l, kLayers, r, round_used, 16u, 2u);
            CHECK(b <= 2u);
            per_layer_16[l] += b;
            round_used += b;
        }
        CHECK(round_used == 16u);
    }
    for (uint32_t l = 0u; l < kLayers; ++l) {
        CHECK(per_layer_16[l] == 16u);
    }
}

static void test15_hybrid_tree_topology_ngram_and_compaction() {
    std::puts("[15] Phase XT-7B: Ds4TreeMeta T0/T1/T2 topology, ancestor N-gram trace, CSA2 KV plan & compaction invariants");
    using namespace archi_own::ds4_tree;

    // 1. T0 Linear fast-path (W=6, is_tree==0)
    const Ds4TreeMeta t0 = make_linear_tree_meta(6u);
    CHECK(t0.is_tree == 0u);
    for (uint32_t w = 0u; w < 6u; ++w) {
        CHECK(t0.parent[w] == (w == 0u ? -1 : (int8_t) (w - 1u)));
        CHECK(t0.pos_off[w] == (uint8_t) w);
        CHECK(t0.tree_mask[w] == (uint8_t) ((1u << (w + 1u)) - 1u));
    }

    // 2. T1 Root Branch (2+2+1): parent=[-1, 0, 0, 1, 2, 3], pos_off=[0, 1, 1, 2, 2, 3]
    const Ds4TreeMeta t1 = make_canonical_t1_meta();
    CHECK(t1.is_tree == 1u);
    const uint8_t exp_t1_pos[6]  = {0u, 1u, 1u, 2u, 2u, 3u};
    const uint8_t exp_t1_mask[6] = {0x01u, 0x03u, 0x05u, 0x0Bu, 0x15u, 0x2Bu};
    for (uint32_t w = 0u; w < 6u; ++w) {
        CHECK(t1.pos_off[w] == exp_t1_pos[w]);
        CHECK(t1.tree_mask[w] == exp_t1_mask[w]);
    }
    // Verify sibling isolation in T1: n2 must not see n1; n4 must see {0,2,4} only (never n1/n3/n5)
    CHECK(((t1.tree_mask[2] >> 1) & 1u) == 0u);
    CHECK(((t1.tree_mask[4] >> 1) & 1u) == 0u);
    CHECK(((t1.tree_mask[4] >> 3) & 1u) == 0u);
    CHECK(((t1.tree_mask[5] >> 2) & 1u) == 0u);
    CHECK(((t1.tree_mask[5] >> 4) & 1u) == 0u);

    // 3. T2 Depth-1 Branch (1+2+2): parent=[-1, 0, 1, 1, 2, 3], pos_off=[0, 1, 2, 2, 3, 3]
    const Ds4TreeMeta t2 = make_canonical_t2_meta();
    CHECK(t2.is_tree == 1u);
    const uint8_t exp_t2_pos[6]  = {0u, 1u, 2u, 2u, 3u, 3u};
    const uint8_t exp_t2_mask[6] = {0x01u, 0x03u, 0x07u, 0x0Bu, 0x17u, 0x2Bu};
    for (uint32_t w = 0u; w < 6u; ++w) {
        CHECK(t2.pos_off[w] == exp_t2_pos[w]);
        CHECK(t2.tree_mask[w] == exp_t2_mask[w]);
    }
    // Invalid non-topological parent (parent[w] >= w) must be rejected
    Ds4TreeMeta bad{};
    const int8_t bad_p[4] = {-1, 2, 0, 1};
    CHECK(!build_tree_meta_from_parents(bad_p, 4u, bad));

    // 4. Ancestor-chain N-gram trace (no sibling leakage + history lookback + dead cut)
    const int32_t hist_toks[4] = {10, 20, 30, 40};
    const uint8_t hist_dead[4] = {0u, 1u, 0u, 0u};
    const int32_t win_toks[6]  = {100, 101, 201, 102, 202, 103};
    const uint8_t win_dead[6]  = {0u, 0u, 0u, 0u, 0u, 0u};
    int32_t p3[3]{};
    uint8_t d3[3]{};
    // T1 node 4 (b2, path [0=100, 2=201, 4=202]): prev3 must be [hist[3]=40, 100, 201] (NEVER 101 or 102!)
    trace_ancestor_prev3(4u, t1, win_toks, win_dead, hist_toks, hist_dead, 4, p3, d3);
    CHECK(p3[0] == 40 && p3[1] == 100 && p3[2] == 201);
    CHECK(d3[0] == 0u && d3[1] == 0u && d3[2] == 0u);
    // T1 node 2 (b1, path [0=100, 2=201]): prev3 must be [hist[2]=30, hist[3]=40, 100]
    trace_ancestor_prev3(2u, t1, win_toks, win_dead, hist_toks, hist_dead, 4, p3, d3);
    CHECK(p3[0] == 30 && p3[1] == 40 && p3[2] == 100);
    // T1 node 0 (anchor): prev3 must be [hist[1]=20 (dead!), hist[2]=30, hist[3]=40]
    trace_ancestor_prev3(0u, t1, win_toks, win_dead, hist_toks, hist_dead, 4, p3, d3);
    CHECK(p3[0] == 20 && p3[1] == 30 && p3[2] == 40);
    CHECK(d3[0] == 1u && d3[1] == 0u && d3[2] == 0u);
    // T2 node 5 (b3, path [0=100, 1=101, 3=102, 5=103]): prev3 must be [100, 101, 102] (NEVER node 2=201 or 4=202!)
    trace_ancestor_prev3(5u, t2, win_toks, win_dead, hist_toks, hist_dead, 4, p3, d3);
    CHECK(p3[0] == 100 && p3[1] == 101 && p3[2] == 102);

    // 5. CSA2 Global KV tree visibility plan (ratio==2 even & odd pos0, ratio==1)
    {
        // T1 @ even pos0=10 (ratio=2 -> base_ent=5): odd P_u nodes are n1(P=11), n2(P=11), n5(P=13) -> 3 pairs
        const Ds4TreeKvPlan pe = build_tree_kv_plan(t1, 6u, 10, 2);
        CHECK(pe.vis.active == 1u && pe.vis.base_ent == 5u && pe.vis.n_tmp == 3u);
        CHECK(pe.src0[0] == 0 && pe.src1[0] == 1 && pe.rope_pos[0] == 10);
        CHECK(pe.src0[1] == 0 && pe.src1[1] == 2 && pe.rope_pos[1] == 10);
        CHECK(pe.src0[2] == 3 && pe.src1[2] == 5 && pe.rope_pos[2] == 12);
        // n4 (branch 2, P=12) must see pair 1 (0,n2) ONLY, NEVER pair 0 (0,n1) or pair 2 (n3,n5)!
        CHECK(!tree_kv_entry_visible(pe.vis, 4u, 5));
        CHECK(tree_kv_entry_visible(pe.vis, 4u, 6));
        CHECK(!tree_kv_entry_visible(pe.vis, 4u, 7));
        // n5 (branch 1, P=13) must see pair 0 & pair 2 ONLY, NEVER pair 1!
        CHECK(tree_kv_entry_visible(pe.vis, 5u, 5));
        CHECK(!tree_kv_entry_visible(pe.vis, 5u, 6));
        CHECK(tree_kv_entry_visible(pe.vis, 5u, 7));

        // T1 @ odd pos0=11 (ratio=2 -> base_ent=5): odd P_u nodes are n0(P=11, staged!), n3(P=13), n4(P=13) -> 3 pairs
        const Ds4TreeKvPlan po = build_tree_kv_plan(t1, 6u, 11, 2);
        CHECK(po.vis.active == 1u && po.vis.base_ent == 5u && po.vis.n_tmp == 3u);
        CHECK(po.src0[0] == -1 && po.src1[0] == 0 && po.rope_pos[0] == 10);
        CHECK(po.src0[1] == 1  && po.src1[1] == 3 && po.rope_pos[1] == 12);
        CHECK(po.src0[2] == 2  && po.src1[2] == 4 && po.rope_pos[2] == 12);
        // n4 sees pair 0 (staged,n0) and pair 2 (n2,n4) ONLY, NEVER pair 1 (n1,n3)!
        CHECK(tree_kv_entry_visible(po.vis, 4u, 5));
        CHECK(!tree_kv_entry_visible(po.vis, 4u, 6));
        CHECK(tree_kv_entry_visible(po.vis, 4u, 7));
    }

    // 6. Ascending in-place compaction invariant (`path[d] >= d`) for every valid path in T1 and T2
    const uint32_t t1_p1[4] = {0u, 1u, 3u, 5u};
    const uint32_t t1_p2[3] = {0u, 2u, 4u};
    const uint32_t t2_p1[4] = {0u, 1u, 2u, 4u};
    const uint32_t t2_p2[4] = {0u, 1u, 3u, 5u};
    const uint32_t bad_path[3] = {0u, 2u, 3u};  // parent[3]==1 != 2 in T1!
    CHECK(check_in_place_compaction_invariant(t1_p1, 4u, t1, 6u));
    CHECK(check_in_place_compaction_invariant(t1_p2, 3u, t1, 6u));
    CHECK(check_in_place_compaction_invariant(t2_p1, 4u, t2, 6u));
    CHECK(check_in_place_compaction_invariant(t2_p2, 4u, t2, 6u));
    CHECK(!check_in_place_compaction_invariant(bad_path, 3u, t1, 6u));
}

static void test16_multi_branch_residual_rejection_sampling() {
    std::puts("[16] Phase XT-7B: Multi-branch without-replacement Iterative Residual Rejection Sampling (200k x 4 cases TV & Chi-Sq)");
    using namespace archi_ds4;
    archi_own::lang_guard::BiasGroupRegistry reg;
    std::string gerr;

    struct CaseSpec {
        const char* name;
        size_t n_branches;
        std::vector<double> p_probs;
        std::vector<double> q_probs;
        uint64_t seed;
    };
    const std::vector<CaseSpec> cases = {
        // Case 1: 2-branch Japanese-like bimodal split (dense distribution, moderate mismatch)
        {"2br_bimodal_dense", 2u,
         {0.34, 0.29, 0.14, 0.09, 0.06, 0.04, 0.025, 0.015},
         {0.26, 0.36, 0.12, 0.11, 0.07, 0.04, 0.02, 0.02},
         2026121911ull},
        // Case 2: 3-branch multi-way split (exercises 3 sequential residual updates)
        {"3br_multiway", 3u,
         {0.28, 0.24, 0.20, 0.12, 0.08, 0.05, 0.03},
         {0.18, 0.30, 0.15, 0.17, 0.10, 0.06, 0.04},
         2026121922ull},
        // Case 3: Sparse vs dense support mismatch (tokens present in P but absent in Q, and vice versa)
        {"2br_sparse_mismatch", 2u,
         {0.40, 0.00, 0.25, 0.20, 0.00, 0.10, 0.05, 0.00},
         {0.15, 0.35, 0.10, 0.00, 0.25, 0.00, 0.05, 0.10},
         2026121933ull},
        // Case 4: Extreme probability case (0.995 vs 0.005 peak inversion -> tests numerical stability & residual norm)
        {"2br_extreme_prob", 2u,
         {0.004, 0.990, 0.003, 0.002, 0.001},
         {0.992, 0.003, 0.002, 0.002, 0.001},
         2026121944ull},
    };

    for (const auto& cs : cases) {
        const size_t V = cs.p_probs.size();
        Ds4ServeSampling sp{};
        sp.base.temperature = 0.6f;
        sp.base.seed = cs.seed;
        Ds4TokenSampler sampler;
        sampler.prepare((uint32_t) V, sp, reg, gerr);
        CHECK(gerr.empty());

        SparseProbDist p_dist, q_base;
        for (size_t v = 0u; v < V; ++v) {
            if (cs.p_probs[v] > 0.0) p_dist.items.emplace_back((int32_t) v, cs.p_probs[v]);
            if (cs.q_probs[v] > 0.0) q_base.items.emplace_back((int32_t) v, cs.q_probs[v]);
        }

        constexpr int kTrials = 200000;
        std::vector<int> counts(V, 0);
        int acc_br0 = 0, acc_br_extra = 0;

        for (int t = 0; t < kTrials; ++t) {
            int32_t c_toks[4]{};
            SparseProbDist c_dists[4];
            size_t k_act = 0u;
            SparseProbDist q_cur = q_base;
            for (size_t bi = 0u; bi < cs.n_branches; ++bi) {
                if (q_cur.items.empty()) break;
                const int32_t x = sampler.sample_from_dist(q_cur);
                c_toks[k_act] = x;
                c_dists[k_act] = q_cur;
                ++k_act;
                if (bi + 1u < cs.n_branches) {
                    SparseProbDist q_next;
                    double rem_top = 0.0;
                    if (!Ds4TokenSampler::build_without_replacement_dist(q_cur, x, q_next, rem_top)) break;
                    q_cur = std::move(q_next);
                }
            }
            // All drawn sibling tokens must be strictly distinct (without replacement!)
            for (size_t i = 0u; i < k_act; ++i) {
                for (size_t j = i + 1u; j < k_act; ++j) {
                    CHECK(c_toks[i] != c_toks[j]);
                }
            }

            int32_t out_tok = -1;
            const int hit = sampler.speculative_accept_or_resample_multi(p_dist, c_toks, c_dists, k_act, out_tok);
            CHECK(out_tok >= 0 && (size_t) out_tok < V);
            CHECK(p_dist.prob_of(out_tok) > 0.0);
            if (hit == 0) ++acc_br0;
            else if (hit > 0) ++acc_br_extra;
            ++counts[(size_t) out_tok];
        }

        double tv = 0.0, chi2 = 0.0;
        int valid_bins = 0;
        for (size_t v = 0u; v < V; ++v) {
            const double pv = p_dist.prob_of((int32_t) v);
            const double emp = (double) counts[v] / (double) kTrials;
            tv += 0.5 * std::fabs(emp - pv);
            if (pv == 0.0) {
                CHECK(counts[v] == 0);
            } else {
                const double exp_cnt = pv * (double) kTrials;
                if (exp_cnt >= 5.0) {
                    const double diff = (double) counts[v] - exp_cnt;
                    chi2 += (diff * diff) / exp_cnt;
                    ++valid_bins;
                }
            }
        }
        const int df = (valid_bins > 1) ? (valid_bins - 1) : 1;
        const double chi2_limit = (double) df + 4.5 * std::sqrt(2.0 * (double) df) + 12.0;
        std::printf("  %-20s (k=%zu): TV=%.5f chi2=%.2f (df=%d, lim=%.1f) acc_b0=%.4f rescue_b1+=%.4f tot_acc=%.4f\n",
                    cs.name, cs.n_branches, tv, chi2, df, chi2_limit,
                    (double) acc_br0 / (double) kTrials, (double) acc_br_extra / (double) kTrials,
                    (double) (acc_br0 + acc_br_extra) / (double) kTrials);
        CHECK(tv < 0.005);
        CHECK(chi2 < chi2_limit);
        CHECK(acc_br_extra > 0);  // Extra branches must actually rescue rejected drafts!
    }
}

static void test17_xt8a_step_ctrl_doorbell_and_single_ccd_mask() {
    std::puts("[17] Phase XT-8A: Ds4StepCtrl/DsparkStepCtrl/Ds4DecodeSyncSlot layout & 1-CCD 8-core physical mask");
    using namespace archi_own::ds4_tree;

    static_assert(std::is_trivially_copyable_v<DsparkStepCtrl>);
    static_assert(std::is_trivially_copyable_v<Ds4StepCtrl>);
    static_assert((alignof(DsparkStepCtrl) % 64u) == 0u);
    static_assert((alignof(Ds4StepCtrl) % 64u) == 0u);
    static_assert((alignof(Ds4DecodeSyncSlot) % 64u) == 0u);
    CHECK(sizeof(DsparkStepCtrl) == 64u);

    // Verify Ds4StepCtrl accurately tracks multi-round mutations across linear / T1 / T2 modes
    Ds4StepCtrl c{};
    c.pos0 = 131;
    c.step_seq = 1u;
    c.swa_min_pos_dec = 16;
    c.need_h_x = 1u;
    c.tree = make_canonical_t1_meta();
    c.epos.active = 1u;
    for (uint32_t w = 0u; w < 6u; ++w) c.epos.pos[w] = c.pos0 + (int32_t) c.tree.pos_off[w];
    CHECK(c.tree.is_tree == 1u && c.epos.pos[2] == 132 && c.epos.pos[4] == 133 && c.epos.pos[5] == 134);

    // Mutate to T2 at next round pos0 = 134
    c.pos0 = 134;
    c.step_seq = 2u;
    c.need_h_x = 0u;
    c.tree = make_canonical_t2_meta();
    for (uint32_t w = 0u; w < 6u; ++w) c.epos.pos[w] = c.pos0 + (int32_t) c.tree.pos_off[w];
    CHECK(c.tree.is_tree == 1u && c.epos.pos[2] == 136 && c.epos.pos[3] == 136 && c.epos.pos[5] == 137);

    // 9950X3D simulated topology: 16 physical cores x 2 SMT = 32 logical CPUs; CCD0 = bits [0..15], CCD1 = bits [16..31].
    uint64_t ryzen_cores[16];
    for (size_t i = 0; i < 16u; ++i) ryzen_cores[i] = (3ull << (2u * i));
    uint32_t cnt = 0u;
    const uint64_t mask_9950 = select_single_ccd_physical_mask(0x0000FFFFull, ryzen_cores, 16u, 8u, &cnt);
    CHECK(cnt == 8u);
    CHECK(mask_9950 == 0x5555ull);  // Strictly 8 distinct physical cores (0,2,4,6,8,10,12,14) inside CCD0!

    // Non-SMT 8-core (e.g. Lunar Lake 258V): 1 logical CPU per core
    uint64_t lnl_cores[8];
    for (size_t i = 0; i < 8u; ++i) lnl_cores[i] = (1ull << i);
    const uint64_t mask_lnl = select_single_ccd_physical_mask(0x00FFull, lnl_cores, 8u, 8u, &cnt);
    CHECK(cnt == 8u && mask_lnl == 0x00FFull);

    // Empty / invalid inputs safely return 0
    CHECK(select_single_ccd_physical_mask(0ull, ryzen_cores, 16u, 8u, &cnt) == 0ull && cnt == 0u);

    // Verify logical-to-physical Global KV block mapping on branched T1 tree (ratio==1 and ratio==2)
    {
        const Ds4TreeMeta t1 = make_canonical_t1_meta();
        const Ds4TreeKvPlan p1 = build_tree_kv_plan(t1, 6u, /*pos0=*/22, /*ratio=*/1);
        // Node 2 has logical pos 23 (pos_off=1) stored at physical slot 22+2=24; node 4 has logical pos 24 at physical slot 26.
        CHECK(tree_kv_max_logical_entry(p1.vis, 2u) == 23);
        CHECK(tree_kv_max_logical_entry(p1.vis, 4u) == 24);
        CHECK(tree_kv_logical_to_phys(p1.vis, 2u, 22) == 22);
        CHECK(tree_kv_logical_to_phys(p1.vis, 2u, 23) == 24);
        CHECK(tree_kv_logical_to_phys(p1.vis, 2u, 24) == -1);
        CHECK(tree_kv_logical_to_phys(p1.vis, 4u, 23) == 24);
        CHECK(tree_kv_logical_to_phys(p1.vis, 4u, 24) == 26);
        CHECK(tree_kv_max_logical_entries_chunk(p1.vis) == 26u);

        const Ds4TreeKvPlan p2 = build_tree_kv_plan(t1, 6u, /*pos0=*/20, /*ratio=*/2);
        // base_ent=10; node 1 (pos 21) -> tmp 0 (log 10), node 2 (pos 21) -> tmp 1 (log 10), node 5 (pos 23) -> tmp 2 (log 11)
        CHECK(tree_kv_max_logical_entry(p2.vis, 2u) == 10);
        CHECK(tree_kv_logical_to_phys(p2.vis, 2u, 10) == 11);
        CHECK(tree_kv_logical_to_phys(p2.vis, 1u, 10) == 10);
        CHECK(tree_kv_logical_to_phys(p2.vis, 5u, 11) == 12);
    }
}

int main() {
    test1_integrity_and_fallback();
    test2_dispatch_probe_and_peer_retry();
    test3_engram_temporal_gate();
    test4_and_5_engram_reader();
    test6_arena_3tier_and_mem_decommit();
    test7_cancelioex_safe_shutdown();
    test8_eviction_guard_wiring();
    test9_engram_mxfp8_dual_format();
    test10_is_prefetch_ready_nonblocking_probe();
    test11_dynamic_l1_promote_demote_and_backing();
    test12_stochastic_draft_temp_scale_lossless();
    test13_l1_hysteresis_policy();
    test14_l1_pass3_margin_and_fair_layer_distribution();
    test15_hybrid_tree_topology_ngram_and_compaction();
    test16_multi_branch_residual_rejection_sampling();
    test17_xt8a_step_ctrl_doorbell_and_single_ccd_mask();
    if (g_fail != 0) {
        std::printf("archi_ds4_io_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::puts("archi_ds4_io_test: all 17 test groups passed");
    return 0;
}
