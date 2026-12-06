// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/memory/test_native_dense_loader.cpp - ArcHitecture M7-3 (A): unit test of native_dense_loader_b70.hpp.
// Host only, no GPU: mock ops copy with memcpy, a temp file stands in for a GGUF shard.  Exit 0 = all checks passed.
#include "memory/native_dense_loader_b70.hpp"

#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace dl = archi_own::dense_loader_b70;
namespace fs = std::filesystem;

namespace {

int g_fail = 0;
int g_checks = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_fail;                                                            \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
        }                                                                        \
    } while (0)

struct Mock {
    std::vector<dl::DenseLoadJob>* jobs = nullptr;
    const std::vector<uint8_t>* file = nullptr;     // the shard's bytes, to check a job's destination at its post-op
    uint64_t events_made = 0, events_released = 0, allocs = 0, frees = 0, copies = 0, queue_waits = 0;
    std::vector<uint32_t> post_order;
    bool post_saw_whole_job = true;
    std::set<uint64_t> live_events;
    int fail_copy_at = -1;      // the Nth copy fails
    int fail_alloc_after = -1;  // allocs beyond this fail
};

dl::DenseLoaderOps ops_of(Mock& m) {
    dl::DenseLoaderOps o;
    o.ctx = &m;
    o.alloc_host = [](void* c, size_t n) -> void* {
        auto* m = static_cast<Mock*>(c);
        if (m->fail_alloc_after >= 0 && (int) m->allocs >= m->fail_alloc_after) return nullptr;
        ++m->allocs;
        return std::malloc(n);
    };
    o.free_host = [](void* c, void* p) { ++static_cast<Mock*>(c)->frees; std::free(p); };
    o.copy_h2d_async = [](void* c, void* dst, const void* src, size_t n, uint64_t* ev) {
        auto* m = static_cast<Mock*>(c);
        if ((int) m->copies++ == m->fail_copy_at) return false;
        std::memcpy(dst, src, n);
        *ev = ++m->events_made;
        m->live_events.insert(*ev);
        return true;
    };
    o.wait_event = [](void* c, uint64_t ev) { return static_cast<Mock*>(c)->live_events.count(ev) == 1; };
    o.release_event = [](void* c, uint64_t ev) {
        auto* m = static_cast<Mock*>(c);
        ++m->events_released;
        m->live_events.erase(ev);
    };
    o.enqueue_post_op = [](void* c, uint32_t i) {
        auto* m = static_cast<Mock*>(c);
        m->post_order.push_back(i);
        const dl::DenseLoadJob& j = (*m->jobs)[i];
        m->post_saw_whole_job = m->post_saw_whole_job &&
                                std::memcmp(j.dst_dev, m->file->data() + j.file_offset, (size_t) j.bytes) == 0;
        return true;
    };
    o.wait_queue = [](void* c) { ++static_cast<Mock*>(c)->queue_waits; return true; };
    return o;
}

void test_names() {
    CHECK(dl::eligible_dense_tensor("blk.3.attn_qkv.weight", 14, false));
    CHECK(dl::eligible_dense_tensor("blk.3.ffn_down_shexp.weight", 8, false));
    CHECK(!dl::eligible_dense_tensor("blk.3.ffn_down_exps.weight", 8, false));
    CHECK(!dl::eligible_dense_tensor("output.weight", 8, false));
    CHECK(!dl::eligible_dense_tensor("blk.1.ple_key.weight", 8, false));
    for (int t : {42, 18, 23, 8}) CHECK(dl::eligible_dense_tensor("blk.1.ple_key.weight", t, true));
    CHECK(!dl::eligible_dense_tensor("blk.1.ple_key.weight", 14, true));
    CHECK(!dl::eligible_dense_tensor("blk.2.ple_key.weight", 8, true));
    CHECK(!dl::servable_dense_tensor("blk.3.attn_qkv.weight", 14, false, false));
    CHECK(dl::servable_dense_tensor("blk.3.attn_qkv.weight", 14, true, false));
    CHECK(dl::hc_q8_tensor_name("output_hc_down.weight") && dl::hc_q8_tensor_name("output_hc_up.weight"));
    CHECK(dl::hc_q8_tensor_name("blk.0.hc_attn_down.weight") && dl::hc_q8_tensor_name("blk.12.hc_ffn_up.weight"));
    CHECK(!dl::hc_q8_tensor_name("blk.0.hc_attn_norm.weight") && !dl::hc_q8_tensor_name("hc_attn_down.weight"));
    CHECK(dl::hc_side_tensor_name("blk.7.hc_attn_up.weight") && !dl::hc_side_tensor_name("output_hc_down.weight"));
    CHECK(dl::layer_index_of("blk.12.attn_q.weight") == 12 && dl::layer_index_of("blk.0.x") == 0);
    CHECK(dl::layer_index_of("output.weight") == -1 && dl::layer_index_of("blk.x") == -1);
    CHECK(dl::in_layer_range("output.weight", 2, 5) && dl::in_layer_range("blk.1.x", -1, -1));
    CHECK(dl::in_layer_range("blk.2.x", 2, 5) && dl::in_layer_range("blk.4.x", 2, 5) && !dl::in_layer_range("blk.5.x", 2, 5));
}

std::string temp_file(const std::vector<uint8_t>& bytes) {
    static int n = 0;
    const fs::path p = fs::temp_directory_path() / ("archi_dense_loader_test_" + std::to_string(++n) + ".bin");
    std::ofstream(p, std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()), (std::streamsize) bytes.size());
    return p.string();
}

void test_load(bool direct, bool bad_path) {
    // one 9.5 MiB "shard"; tensors of 0, 1, 4095, a chunk exactly, a chunk + 1 and a multi-chunk size, out of file order
    std::vector<uint8_t> file(10 * 1024 * 1024 + 123);
    uint32_t x = 12345;
    for (auto& b : file) { x = x * 1664525u + 1013904223u; b = (uint8_t) (x >> 24); }
    const std::string path = bad_path ? (fs::temp_directory_path() / "archi_dense_loader_no_such_file.bin").string()
                                      : temp_file(file);
    std::vector<dl::ShardFile> shards{{path, file.data(), file.size()}};
    const std::vector<std::pair<uint64_t, uint64_t>> spans = {   // offset, bytes
        {6000000, 3000000}, {0, 1}, {100, 0}, {5000, 4095}, {10000, 4u << 20}, {4300000, (4u << 20) + 1}, {9400000, 777}};
    std::vector<std::vector<uint8_t>> dst;
    for (const auto& s : spans) dst.emplace_back((size_t) s.second + 1, (uint8_t) 0xEE);   // a guard byte after each tensor
    std::vector<dl::DenseLoadJob> jobs;
    for (uint32_t i = 0; i < spans.size(); ++i)
        jobs.push_back({i, 0, spans[i].first, spans[i].second, dst[i].data(), (uint8_t) (i % 3)});
    Mock m;
    m.jobs = &jobs;
    m.file = &file;
    dl::DenseLoaderConfig cfg;
    cfg.chunk_bytes = 1 << 20;
    cfg.ring_slots = 5;
    cfg.num_workers = 3;
    cfg.prefer_direct_readfile = direct;
    dl::DenseLoadStats st;
    std::string why;
    CHECK(dl::run_parallel_load(shards, jobs, cfg, ops_of(m), st, &why) == dl::DenseLoadStatus::Ok);
    for (size_t i = 0; i < spans.size(); ++i) {
        const auto& s = spans[i];
        CHECK(std::memcmp(dst[i].data(), file.data() + s.first, (size_t) s.second) == 0);
        CHECK(dst[i].back() == 0xEE);
    }
    uint64_t total = 0;
    size_t post_jobs = 0;
    for (const auto& j : jobs) { total += j.bytes; post_jobs += j.post_op != 0 && j.bytes != 0; }
    CHECK(st.total_bytes == total && st.jobs_loaded == jobs.size() && st.slots == 5 && st.workers == 3);
    // 3 MB -> 3 chunks, 1 -> 1, 0 -> 0, 4095 -> 1, 4 MiB -> 4, 4 MiB + 1 -> 5, 777 -> 1
    CHECK(st.chunks_loaded == 15 && m.copies == 15);
    CHECK(st.used_readfile == (direct && !bad_path));
    CHECK(m.post_order.size() == post_jobs && m.post_saw_whole_job);
    CHECK(m.events_made == m.events_released && m.live_events.empty());
    CHECK(m.allocs == m.frees && m.allocs == 5 && m.queue_waits >= 1);
    // the post-ops follow the file order of the tensors (the queue is in order, so the rewrites are deterministic)
    CHECK(std::is_sorted(m.post_order.begin(), m.post_order.end(), [&](uint32_t a, uint32_t b) {
        return jobs[a].file_offset < jobs[b].file_offset; }));
    if (!bad_path) fs::remove(path);
}

void test_edges() {
    std::vector<uint8_t> file(100000, 7);
    std::vector<dl::ShardFile> shards{{"", file.data(), file.size()}};
    dl::DenseLoadStats st;
    Mock m;
    std::vector<dl::DenseLoadJob> none;
    CHECK(dl::run_parallel_load(shards, none, {}, ops_of(m), st) == dl::DenseLoadStatus::Ok && m.allocs == 0);
    std::vector<uint8_t> out(10);
    std::vector<dl::DenseLoadJob> empty{{0, 0, 5, 0, out.data(), 1}};   // only a zero-byte tensor: nothing is staged
    CHECK(dl::run_parallel_load(shards, empty, {}, ops_of(m), st) == dl::DenseLoadStatus::Ok && m.allocs == 0 &&
          st.jobs_loaded == 1 && m.post_order.empty());
    std::vector<dl::DenseLoadJob> oob{{0, 0, 99990, 20, out.data(), 0}};    // beyond the mapping
    std::string why;
    CHECK(dl::run_parallel_load(shards, oob, {}, ops_of(m), st, &why) == dl::DenseLoadStatus::Fallback && m.allocs == 0);
    std::vector<dl::DenseLoadJob> one{{0, 0, 0, 10, out.data(), 0}};
    Mock a;                // no staging memory: the caller's serial path
    a.fail_alloc_after = 1;
    CHECK(dl::run_parallel_load(shards, one, {}, ops_of(a), st) == dl::DenseLoadStatus::Fallback && a.frees == a.allocs);
    Mock b;                // two slots of eight: smaller ring, same bytes
    b.fail_alloc_after = 2;
    std::vector<uint8_t> big(5 << 20);
    std::vector<uint8_t> src(big.size(), 9);
    std::vector<dl::ShardFile> bs{{"", src.data(), src.size()}};
    std::vector<dl::DenseLoadJob> bj{{0, 0, 0, big.size(), big.data(), 0}};
    dl::DenseLoaderConfig bc;
    bc.chunk_bytes = 1 << 20;
    bc.prefer_direct_readfile = false;
    CHECK(dl::run_parallel_load(bs, bj, bc, ops_of(b), st) == dl::DenseLoadStatus::Ok && st.slots == 2 &&
          big == src && b.allocs == b.frees);
    Mock f;                // a copy fails mid-way: Error, every event released, every buffer freed
    f.fail_copy_at = 2;
    std::fill(big.begin(), big.end(), 0);
    CHECK(dl::run_parallel_load(bs, bj, bc, ops_of(f), st, &why) == dl::DenseLoadStatus::Error);
    CHECK(f.events_made == f.events_released && f.live_events.empty() && f.allocs == f.frees && f.queue_waits >= 1);
}

}  // namespace

int main() {
    test_names();
    test_load(true, false);
    test_load(false, false);
    test_load(true, true);   // the file cannot be opened: the mapping serves every chunk
    test_edges();
    std::printf("native_dense_loader_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
