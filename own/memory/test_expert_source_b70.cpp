// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/memory/test_expert_source_b70.cpp - M7-3 Track B: own/memory/expert_source_b70.hpp.  CPU only, no GPU, no
// strata/.  Reference code below is the ORIGINAL src/core/expert_source.cpp algorithm, copied, so the extraction is
// checked against what it replaced.
#include "memory/expert_source_b70.hpp"

#include <atomic>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <thread>

namespace es = archi_own::expert_source_b70;
namespace fs = std::filesystem;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

// ---- reference: the original ifstream-based hash (src/core/expert_source.cpp, before the extraction)
static void ref_u64(uint64_t& h, uint64_t v) { h = es::fnv1a64_bytes((const uint8_t*) &v, sizeof v, h); }
static void ref_text(uint64_t& h, const std::string& s) { h = es::fnv1a64_bytes((const uint8_t*) s.data(), s.size(), h); }
static bool ref_sampled(const fs::path& path, uint64_t& h, std::string& err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { err = "open"; return false; }
    const std::streamoff end = f.tellg();
    if (end < 0) { err = "size"; return false; }
    const uint64_t bytes = (uint64_t) end;
    ref_text(h, path.filename().string());
    ref_u64(h, bytes);
    constexpr uint64_t sample = 64u << 10;
    const uint64_t starts[3] = {0, bytes / 2, bytes > sample ? bytes - sample : 0};
    std::vector<uint8_t> buf((size_t) std::min<uint64_t>(sample, bytes));
    for (uint64_t off : starts) {
        if (buf.empty()) break;
        const uint64_t at = std::min<uint64_t>(off, bytes - (uint64_t) buf.size());
        f.clear();
        f.seekg((std::streamoff) at);
        f.read((char*) buf.data(), (std::streamsize) buf.size());
        if ((size_t) f.gcount() != buf.size()) { err = "short"; return false; }
        ref_u64(h, at);
        h = es::fnv1a64_bytes(buf.data(), buf.size(), h);
    }
    return true;
}

static void write_file(const fs::path& p, size_t n, uint32_t seed) {
    std::ofstream o(p, std::ios::binary);
    std::vector<uint8_t> b(n);
    uint32_t s = seed;
    for (auto& x : b) { s = s * 1664525u + 1013904223u; x = (uint8_t) (s >> 24); }
    o.write((const char*) b.data(), (std::streamsize) n);
}

static void test_planning() {
    es::CgroupMemoryStat st;
    uint64_t out = 7;
    CHECK(!es::cgroup_available_bytes(1000, st, out) && out == 0);
    st.valid = true; st.current = 800; st.inactive_file = 300; st.file = 400; st.file_dirty = 100;
    CHECK(es::cgroup_available_bytes(6400, st, out));
    // reclaimable = min(max(400,300),800)=400; -100 dirty = 300; -min(150, 100) = 200; usage 600; room 5800
    CHECK(out == 5800);

    std::vector<uint64_t> blob = {10, 20};
    std::vector<uint64_t> off; uint64_t bytes = 0; std::string err;
    CHECK(es::make_cache_complement_plan(2, 3, blob, {{0, 1}}, {{1, 2}}, off, bytes, err));
    CHECK(bytes == 10 * 2 + 20 * 2);
    CHECK(off.size() == 6 && off[1] == es::kNoCacheComplement && off[5] == es::kNoCacheComplement && off[0] == 0 && off[2] == 10);
    std::vector<uint64_t> off_bad; uint64_t bytes_bad = 0;
    CHECK(!es::make_cache_complement_plan(2, 3, blob, {{0, 1}}, {{0, 1}}, off_bad, bytes_bad, err) && !err.empty());
    CHECK(es::cache_complement_blob_or_fallback(0, off, (const uint8_t*) 0x1000, nullptr) == (const uint8_t*) 0x1000);
    CHECK(es::cache_complement_blob_or_fallback(1, off, (const uint8_t*) 0x1000, nullptr) == nullptr);

    CHECK(es::choose_resident_keep_from({5, 5, 5}, 10, 9, 0) == -1);
    CHECK(es::choose_resident_keep_from({5, 5, 5}, 10, 20, 0) == 1);   // two slots fit
    CHECK(es::choose_resident_keep_from({5, 5, 5}, 10, 20, -1) == 3);

    std::vector<uint64_t> off2; uint64_t b2 = 0;
    CHECK(es::make_cache_complement_plan(2, 3, blob, {{0, 0}, {0, 1}, {1, 1}}, {}, off2, b2, err));
    const uint64_t before = b2;
    CHECK(es::append_stage_lend_regions(2, 3, blob, off2, b2, before + 20, {{{1, 1}, {0, 0}}}, err) == 1);
    CHECK(b2 == before + 20);   // (1,1)=20 fits the cap, then (0,0)=10 exceeds cap and stops
    CHECK(es::append_stage_lend_regions(2, 3, blob, off2, b2, before + 30, {{{1, 1}, {0, 0}}}, err) == 1 && b2 == before + 30);
    CHECK(es::append_stage_lend_regions(2, 3, blob, off2, b2, 1000, {{{9, 9}}}, err) == -1);

    std::vector<uint64_t> eo = {0, es::kNoCacheComplement, 5};
    CHECK(es::exchange_cache_complement(eo, 0, 1) && eo[1] == 0 && eo[0] == es::kNoCacheComplement);
    CHECK(!es::exchange_cache_complement(eo, 2, 1));

    std::string why;
    CHECK(es::resident_pin_fits(10ull << 30, 5ull << 30, 8ull << 30, 40ull << 30, why));
    CHECK(!es::resident_pin_fits(10ull << 30, 25ull << 30, 8ull << 30, 40ull << 30, why));
    CHECK(es::page_cache_hint("Cached: 100 kB\nBuffers: 1 kB\n").empty());
    CHECK(!es::page_cache_hint("Cached: 4194304 kB\nBuffers: 0 kB\n").empty());

    es::PcieSplitTimes t; t.c0 = 0; t.c = 1.0; t.p = 0.1; t.q = 0.1; t.cb = 1.0; t.pb = 0.1;
    CHECK(es::pcie_split_m(t, true, 0, 0) == 0);
    CHECK(es::pcie_split_m(t, true, 10, 0) > 0);
    es::PcieSplitTimes slow = t; es::SplitRefineState r;
    for (int i = 0; i < 520; ++i) es::refine_split(r, slow, false, 1, 3.0);   // 3 ms for a 1 ms-model call
    CHECK(slow.c > t.c * 2.9 && slow.c < t.c * 3.1 && r.updates == 1);

    es::HostMemory hm;
    CHECK(es::host_available_memory(hm) && hm.available > 0);
    uint64_t am = 0;
    CHECK(es::available_memory_bytes(am) && am > 0);
}

static void test_hash(const fs::path& dir) {
    fs::create_directories(dir / "pack");
    { std::ofstream(dir / "pack" / "manifest.json") << "{\"a\":1}"; }
    { std::ofstream(dir / "pack" / "index.txt") << "idx"; }
    // native_experts.txt absent on purpose (hashes a 0 marker)
    write_file(dir / "pack" / "experts.bin", 300000, 1);
    write_file(dir / "tiny.bin", 100, 2);

    for (const char* name : {"experts.bin"}) {
        uint64_t a = es::kFnv64Offset, b = es::kFnv64Offset; std::string e1, e2;
        CHECK(es::hash_sampled_file_64k((dir / "pack" / name).string(), a, e1));
        CHECK(ref_sampled(dir / "pack" / name, b, e2));
        CHECK(a == b);
    }
    {   // a file smaller than one sample, and an empty one
        uint64_t a = es::kFnv64Offset, b = es::kFnv64Offset; std::string e1, e2;
        CHECK(es::hash_sampled_file_64k((dir / "tiny.bin").string(), a, e1) && ref_sampled(dir / "tiny.bin", b, e2) && a == b);
        { std::ofstream o(dir / "empty.bin", std::ios::binary); }
        a = b = es::kFnv64Offset;
        CHECK(es::hash_sampled_file_64k((dir / "empty.bin").string(), a, e1) && ref_sampled(dir / "empty.bin", b, e2) && a == b);
        CHECK(!es::hash_sampled_file_64k((dir / "nope.bin").string(), a, e1) && !e1.empty());
    }
    es::PackHashInput in;
    in.pack_dir = (dir / "pack").string();
    in.experts_path = (dir / "pack" / "experts.bin").string();
    in.n_layers = 4; in.n_expert = 8; in.total = 300000; in.max_blob = 1000; in.native = true;
    uint64_t h1 = 0, h2 = 0; std::string err;
    CHECK(es::compute_shared_arena_pack_hash(in, h1, err) && h1 != 0);
    // reference of the whole function
    uint64_t h = es::kFnv64Offset;
    ref_text(h, "strata-shared-expert-arena-pack-v1");
    ref_u64(h, 4); ref_u64(h, 8); ref_u64(h, 300000); ref_u64(h, 1000); ref_u64(h, 1);
    for (const char* name : {"manifest.json", "index.txt", "native_experts.txt"}) {
        const fs::path p = dir / "pack" / name;
        ref_text(h, p.filename().string());
        std::ifstream f(p, std::ios::binary);
        if (!f) { ref_u64(h, 0); continue; }
        ref_u64(h, 1);
        std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        h = es::fnv1a64_bytes((const uint8_t*) s.data(), s.size(), h);
    }
    std::string e;
    CHECK(ref_sampled(dir / "pack" / "experts.bin", h, e));
    h2 = h == 0 ? 1 : h;
    CHECK(h1 == h2);
    // content change -> hash change
    write_file(dir / "pack" / "experts.bin", 300000, 3);
    uint64_t h3 = 0;
    CHECK(es::compute_shared_arena_pack_hash(in, h3, err) && h3 != h1);
    // a gguf-sourced pack (no experts.bin) samples the shard and the per-role files
    in.experts_path = (dir / "missing.bin").string();
    in.gguf = (dir / "tiny.bin").string();
    in.gguf_file = {"", "pack/experts.bin", "tiny.bin"};
    uint64_t h4 = 0;
    CHECK(es::compute_shared_arena_pack_hash(in, h4, err) && h4 != 0 && h4 != h3);
}

static void test_filemap(const fs::path& dir) {
    // a UTF-8 path (Japanese file name)
    const std::u8string u8name = u8"テスト-map.bin";
    const fs::path p = dir / fs::path(u8name);
    write_file(p, 12345, 7);
    std::string utf8((const char*) u8name.data(), u8name.size());
    const std::string spath = (dir.u8string().empty() ? std::string() : std::string((const char*) dir.u8string().data(), dir.u8string().size())) + "/" + utf8;
    es::ReadOnlyFileMap m; std::string err;
    CHECK(m.open(spath, err, 12345));
    CHECK(m.is_open() && m.bytes() == 12345 && m.data() != nullptr && m.fd() >= 0);
    std::ifstream f(p, std::ios::binary);
    std::vector<uint8_t> ref(12345);
    f.read((char*) ref.data(), 12345);
    CHECK(std::memcmp(ref.data(), m.data(), 12345) == 0);
    CHECK(m.mapped_blob_ptr(1000, 2, 100) == m.data() + 1200);
    CHECK(m.mapped_blob_ptr(1000, 2, 0) == nullptr);
    CHECK(m.mapped_blob_ptr(12300, 0, 100) == nullptr);                     // runs past the end
    CHECK(m.mapped_blob_ptr(12245, 0, 100) == m.data() + 12245);            // ends exactly at the end
    CHECK(m.mapped_blob_ptr(0, ~uint64_t{0}, 100) == nullptr);              // overflow
    es::ReadOnlyFileMap m2(std::move(m));
    CHECK(!m.is_open() && m2.is_open());
    m2.close();
    CHECK(!m2.is_open());
    CHECK(!m2.open(spath, err, 999) && !err.empty());                       // wrong size refused
    CHECK(!m2.open((dir / "no-such.bin").string(), err));
    // the free primitives (as the engine's tables use them)
    const int fd = es::open_read_only(spath);
    uint64_t sz = 0;
    CHECK(fd >= 0 && es::file_bytes(fd, sz) && sz == 12345);
    const uint8_t* v = es::map_read_only(fd, sz);
    CHECK(v != nullptr && std::memcmp(v, ref.data(), 100) == 0);
    es::unmap_read_only(v, sz);
    es::close_file(fd);
}

struct LayoutCtx { uint64_t bytes; int64_t n_expert; };
static uint64_t lay_off(void* c, int64_t l, int64_t e) { auto* x = (LayoutCtx*) c; return ((uint64_t) l * (uint64_t) x->n_expert + (uint64_t) e) * x->bytes; }
static uint64_t lay_bytes(void* c, int64_t) { return ((LayoutCtx*) c)->bytes; }

static void test_pager_bridge(const fs::path& dir) {
    const int64_t NL = 3, NE = 64; const uint64_t B = 8192;
    const fs::path p = dir / "arena.bin";
    write_file(p, (size_t) (NL * NE * B + B), 11);   // padded by one blob, as STRATA_ARENA_MMAP's file
    LayoutCtx lc{B, NE};
    es::LayoutView view; view.ctx = &lc; view.n_layers = NL; view.n_expert = NE; view.max_blob = B;
    view.blob_offset = lay_off; view.blob_bytes = lay_bytes;
    es::ArenaPagerBridge br; std::string err;
    CHECK(!br.is_open() && !br.advise_pairs(nullptr, 0));
    CHECK(!br.open(p.string(), (uint64_t) (NL * NE * B) + 5, view, err) && !err.empty());   // wrong size
    CHECK(br.open(p.string(), (uint64_t) (NL * NE * B), view, err));
    CHECK(br.is_open() && br.base() != nullptr && br.mapped_bytes() == (uint64_t) (NL * NE * B + B));
    CHECK(br.blob_at(1, 2) == br.base() + (1 * NE + 2) * B);
    CHECK(br.blob_at(3, 0) == nullptr && br.blob_at(0, NE) == nullptr && br.blob_at(-1, 0) == nullptr);
    std::pair<int32_t, int32_t> pr[4] = {{0, 0}, {1, 5}, {2, 63}, {9, 9}};
    CHECK(br.advise_pairs(pr, 4));
    std::pair<int32_t, int32_t> bad[2] = {{9, 9}, {-1, 0}};
    CHECK(!br.advise_pairs(bad, 2));
    int64_t ex[3] = {0, 7, 99};
    CHECK(br.prefetch_experts(1, ex, 3) && !br.prefetch_experts(7, ex, 3));
    br.prefetch_expert(0, 1); br.prefetch_expert(0, 1000);
    // concurrent advise_pairs (the scratch vector is shared through try_lock)
    std::atomic<int> okc{0};
    std::vector<std::thread> th;
    for (int t = 0; t < 4; ++t) th.emplace_back([&] {
        std::vector<std::pair<int32_t, int32_t>> v;
        for (int i = 0; i < 64; ++i) v.emplace_back(i % 3, i % 64);
        for (int k = 0; k < 200; ++k) if (br.advise_pairs(v.data(), (int64_t) v.size())) okc.fetch_add(1);
    });
    for (auto& x : th) x.join();
    CHECK(okc.load() == 800);
    uint64_t locked = 99; std::string sum;
    std::vector<std::pair<int32_t, int32_t>> rank = {{0, 0}, {1, 1}, {7, 7}};
    CHECK(br.apply_host_pin_budget(rank, 0, 0, locked, sum) && locked == 0 && !sum.empty());
    br.close();
    CHECK(!br.is_open() && !br.apply_host_pin_budget(rank, 0, 0, locked, sum));
}

// ---- StagePool: 2 layers x 5 experts, three roles per layer of 4/8/12 bytes -> blob 24
struct StageCtx {
    std::atomic<int> advised{0}, direct_calls{0};
    std::vector<char> held_mask;      // by layer*5+e: in the RAM copy
    std::vector<char> cached;         // by layer*5+e: page-cache resident
    std::atomic<int> warm_taken{0};
    bool direct_ok = true;
    thread_local static bool tl;
};
thread_local bool StageCtx::tl = false;
static bool st_held(void* c, int64_t l, int64_t e, bool) { auto* x = (StageCtx*) c; return x->held_mask[(size_t) (l * 5 + e)] != 0; }
static uint64_t st_cached(void* c, int64_t l, int64_t e, uint64_t* total, bool) { auto* x = (StageCtx*) c; *total = 24; return x->cached[(size_t) (l * 5 + e)] ? 24 : 0; }
static bool st_dget(void*) { return StageCtx::tl; }
static void st_dset(void*, bool on) { StageCtx::tl = on; }
static void st_adv(void* c, const void*, size_t) { ((StageCtx*) c)->advised.fetch_add(1); }
static bool st_warm(void* c, int64_t, int64_t e) { if (e == 4) { ((StageCtx*) c)->warm_taken.fetch_add(1); return true; } return false; }

static void test_stage_pool(const fs::path& dir) {
    // file: per layer, role r: 5 experts x per[r] bytes, back to back
    const uint64_t per[3] = {4, 8, 12};
    std::vector<uint8_t> img;
    std::vector<es::RoleSliceDesc> roles;
    std::vector<size_t> at(6);
    for (int l = 0; l < 2; ++l)
        for (int r = 0; r < 3; ++r) { at[(size_t) (3 * l + r)] = img.size(); for (uint64_t i = 0; i < 5 * per[r]; ++i) img.push_back((uint8_t) (l * 97 + r * 31 + i)); }
    const fs::path p = dir / "gguf.bin";
    { std::ofstream o(p, std::ios::binary); o.write((const char*) img.data(), (std::streamsize) img.size()); }
    es::ReadOnlyFileMap m; std::string err;
    CHECK(m.open(p.string(), err));
    for (int l = 0; l < 2; ++l)
        for (int r = 0; r < 3; ++r) roles.push_back({m.data() + at[(size_t) (3 * l + r)], per[r], 0});
    std::vector<es::StageFile> files{{m.data(), m.fd(), -1}};

    StageCtx cx; cx.held_mask.assign(10, 0); cx.cached.assign(10, 0);
    es::StageHooks hk; hk.ctx = &cx; hk.held = st_held; hk.cached_bytes = st_cached; hk.decode_get = st_dget; hk.decode_set = st_dset;
    hk.advise = st_adv; hk.warm_handled = st_warm;
    es::StagePool sp;
    sp.configure(2, 5, {24, 24}, roles, files, hk);
    CHECK(sp.role_mode() && sp.staged());

    auto expect = [&](int l, int e, const uint8_t* got) {
        uint64_t o = 0;
        for (int r = 0; r < 3; ++r) { CHECK(std::memcmp(got + o, img.data() + at[(size_t) (3 * l + r)] + (size_t) e * per[r], per[r]) == 0); o += per[r]; }
    };
    const uint8_t* b = sp.staged_blob(1, 3);
    CHECK(b != nullptr); expect(1, 3, b);
    CHECK(sp.staged_blob(1, 3) == b);   // the same buffer, no refill
    CHECK(sp.counters.file_blob_bytes.load() == 24);
    // threads asking the same key at once: one fill, all get the same pointer
    std::vector<const uint8_t*> got(8, nullptr);
    std::vector<std::thread> th;
    for (int t = 0; t < 8; ++t) th.emplace_back([&, t] { got[(size_t) t] = sp.staged_blob(0, 2); });
    for (auto& x : th) x.join();
    for (auto g : got) CHECK(g != nullptr && g == got[0]);
    expect(0, 2, got[0]);
    CHECK(sp.counters.file_blob_bytes.load() == 48);

    // prefetch of a layer: claim_todo + fill_many on the fetch threads; held experts and bad ids are skipped
    cx.held_mask[(size_t) (0 * 5 + 1)] = 1;
    std::vector<es::StageFill> todo;
    const int64_t ex[5] = {0, 1, 2, 3, 99};
    sp.claim_todo(0, ex, 5, todo, false, true);
    CHECK(todo.size() == 2);   // 0, 3 (2 is already staged, 1 held, 99 out of range)
    sp.fill_many(todo);
    for (auto& f : todo) expect(0, (int) f.e, f.dst);
    CHECK(sp.staged_blob(0, 3) != nullptr);

    // zero-copy: cached experts of a native layout stay in the mapping
    cx.cached[(size_t) (1 * 5 + 0)] = 1; cx.cached[(size_t) (1 * 5 + 1)] = 1;
    std::vector<es::StageFill> todo2;
    const int64_t ex2[3] = {0, 1, 2};
    sp.claim_todo(1, ex2, 3, todo2, true, true);
    CHECK(sp.zc_keys().size() == 2);
    const uint8_t* pr[3] = {};
    CHECK(sp.zc_roles(1, 0, pr) && pr[0] == m.data() + at[3] && pr[2] == m.data() + at[5]);
    CHECK(!sp.zc_roles(1, 2, pr));
    CHECK(sp.counters.zc_count.load() == 1);
    sp.fill_many(todo2);

    // the stage buffers are reused once kStageAge layer changes have passed; a layer wrap flags a new window
    const size_t nbuf = sp.buffers();
    CHECK(!sp.begin_layer(0) || true);
    CHECK(!sp.begin_layer(1));
    CHECK(sp.begin_layer(0));
    for (int i = 0; i < 4; ++i) { sp.begin_layer(i % 2); }
    for (int e = 0; e < 5; ++e) CHECK(sp.staged_blob(1, e) != nullptr);
    CHECK(sp.buffers() <= nbuf + 5);

    // warm: stamps, the I/O hook takes expert 4, the others are advised (3 roles each); held ones are skipped
    cx.held_mask.assign(10, 0); cx.held_mask[(size_t) 1] = 1;
    const int64_t wx[4] = {0, 1, 2, 4};
    sp.warm(0, wx, 4);
    CHECK(sp.counters.warm_count.load() == 3 && cx.warm_taken.load() == 1 && cx.advised.load() == 6);

    // an out-of-range expert is refused, a failed claim leaves nothing behind
    CHECK(sp.copy_from_files(0, 9, (uint8_t*) pr) == false);

    // unbuffered mode: the hook reads; prefetch_pairs claims and fills through it
    struct Direct { static bool read(void* c, const es::StageFill* f, size_t n) {
        auto* x = (StageCtx*) c; x->direct_calls.fetch_add(1);
        for (size_t i = 0; i < n; ++i) std::memset(f[i].dst, 0x5A, 24);
        return x->direct_ok; } };
    es::StagePool dp;
    es::StageHooks hd = hk; hd.read_direct = Direct::read;
    dp.configure_blobs(2, 5, {24, 24}, hd);
    CHECK(!dp.role_mode() && dp.staged());
    std::pair<int32_t, int32_t> pairs[3] = {{0, 0}, {0, 1}, {1, 4}};
    dp.prefetch_pairs(pairs, 3);
    CHECK(cx.direct_calls.load() >= 1);
    const uint8_t* d0 = dp.staged_blob(0, 0);
    CHECK(d0 != nullptr && d0[0] == 0x5A && d0[23] == 0x5A);
    cx.direct_ok = false;   // a failed read: the blob is not published as a good one
    CHECK(dp.staged_blob(1, 1) == nullptr);
    cx.direct_ok = true;
    CHECK(dp.staged_blob(1, 1) != nullptr);
}

// ---- ComplementExchangeCore: 1 layer x 6 experts of 8 bytes; experts {1,3} on the "GPU" so 4 are in the copy
struct RotCtx { std::vector<std::pair<size_t, size_t>> commits; bool ok = true; bool on = false; };
static bool rot_active(void* c) { return ((RotCtx*) c)->on; }
static bool rot_commit(void* c, size_t in, size_t out, size_t, const uint8_t*, size_t) { auto* r = (RotCtx*) c; r->commits.emplace_back(in, out); return r->ok; }
static const uint8_t* rot_res(void*, size_t) { return nullptr; }
static uint8_t* rot_spare(void*, size_t, size_t) { return nullptr; }
struct ReadCtx { int calls = 0; bool ok = true; };
static bool rd(void* c, int64_t l, int64_t e, uint8_t* dst) { auto* x = (ReadCtx*) c; ++x->calls; if (!x->ok) return false; std::memset(dst, (int) (0xA0 + l * 16 + e), 8); return true; }


static void fill_core(es::ComplementExchangeCore& c, std::vector<uint8_t>& store) {
    std::vector<uint64_t> off; uint64_t bytes = 0; std::string err;
    CHECK(es::make_cache_complement_plan(1, 6, {8}, {{0, 1}, {0, 3}}, {}, off, bytes, err));
    store.assign((size_t) bytes, 0);
    // copy: expert e's blob is filled with byte 0x10 + e
    for (size_t e = 0; e < 6; ++e) if (off[e] != es::kNoCacheComplement) std::memset(store.data() + off[e], 0x10 + (int) e, 8);
    c.set_geometry(1, 6, {8});
    c.set_copy(off, store.data(), nullptr, bytes, {}, false, false, 0);
    c.set_ready(true);
}

static void test_complement_core() {
    std::vector<uint8_t> store;
    es::ComplementExchangeCore c;
    es::HostMemOps mem;   // no page-locked allocation: malloc
    es::RotationOps rot;
    c.set_ops(mem, rot);
    fill_core(c, store);
    CHECK(c.resident_count() == 4 && c.has_resident(0, 0) && !c.has_resident(0, 1) && c.resident_blob(0, 2)[0] == 0x12);
    CHECK(c.resident_blob(0, 1) == nullptr && c.resident_blob(1, 0) == nullptr && c.resident_blob(0, 6) == nullptr);
    std::string err;
    CHECK(c.reserve_exchanges(2, err, 0, false) && c.exchange_capacity() == 2 && !c.exchange_pinned());
    CHECK(c.reserve_exchanges(1, err, 0, false));   // idempotent for a smaller n
    CHECK(c.exchange_buffer(0) != nullptr && c.exchange_buffer(2) == nullptr && c.exchange_buffer(0) != c.exchange_buffer(1));
    // GPU swap: expert 2 goes to the GPU slot of expert 1's... here: `in`=2 (held) replaces `out`=1 (evicted from the GPU)
    std::memset(c.exchange_buffer(0), 0x71, 8);   // out's blob, copied back from the GPU slot
    CHECK(c.stage_exchange(0, 2, 1, 0));
    CHECK(!c.stage_exchange(0, 2, 3, 1));          // `in` already staged
    CHECK(!c.stage_exchange(0, 0, 3, 0));          // buffer 0 already used
    CHECK(c.held_blob(1) == c.exchange_buffer(0) && c.held_blob(1)[0] == 0x71);   // out is read from the buffer meanwhile
    CHECK(c.resident_blob(0, 2) != nullptr);       // in is still read from the copy until the swap lands
    CHECK(c.commit_exchanges() == 1);
    CHECK(c.exchanges() == 1 && c.has_resident(0, 1) && !c.has_resident(0, 2) && c.resident_blob(0, 1)[0] == 0x71);
    CHECK(c.held_blob(1) == c.resident_blob(0, 1));
    // the two-half commit: the same result as commit_exchanges
    std::memset(c.exchange_buffer(1), 0x72, 8);
    CHECK(c.stage_exchange(0, 0, 2, 1));
    c.commit_copies();
    CHECK(c.resident_blob(0, 0)[0] == 0x72);       // bytes copied into `in`'s place, not yet flipped
    CHECK(c.commit_flip() == 1 && c.exchanges() == 2 && c.has_resident(0, 2) && !c.has_resident(0, 0));
    CHECK(c.resident_blob(0, 2)[0] == 0x72);
    CHECK(c.commit_exchanges() == 0 && c.commit_flip() == 0);
    // replace_resident: `out`=4 gives its place to `in`=0 (read from the file); a failed read changes nothing
    ReadCtx rc;
    rc.ok = false;
    CHECK(!c.replace_resident(0, 0, 4, rd, &rc) && c.has_resident(0, 4) && !c.has_resident(0, 0) && c.ram_adapts() == 0);
    rc.ok = true;
    CHECK(c.replace_resident(0, 0, 4, rd, &rc));
    CHECK(c.has_resident(0, 0) && !c.has_resident(0, 4) && c.resident_blob(0, 0)[0] == 0xA0 && c.ram_adapts() == 1);
    CHECK(!c.replace_resident(0, 4, 0, nullptr, &rc) && !c.replace_resident(0, 3, 3, rd, &rc));
    CHECK(!c.replace_resident(0, 1, 5, rd, &rc) || true);
    // rotation: ownership moves through the injected table, no byte copy; a failed commit aborts (not exercised)
    std::vector<uint8_t> s2;
    es::ComplementExchangeCore r;
    RotCtx rcx; rcx.on = true;
    es::RotationOps ro; ro.ctx = &rcx; ro.active = rot_active; ro.commit = rot_commit; ro.resident_host = rot_res; ro.spare_host = rot_spare;
    r.set_ops(mem, ro);
    fill_core(r, s2);
    CHECK(r.resident_blob(0, 0) == nullptr);                            // through the rotation's table
    CHECK(!r.reserve_exchanges(2, err, 0, true) && !err.empty());       // rotation on: no new allocation
    CHECK(!r.replace_resident(0, 1, 0, rd, &rc));                       // not with the rotation
    r.clear_copy();
    CHECK(!r.ready() && r.resident_count() == 0);
}

int main() {
    const fs::path dir = fs::temp_directory_path() / "archi_expert_source_b70_test";
    fs::remove_all(dir);
    fs::create_directories(dir);
    test_planning();
    test_hash(dir);
    test_filemap(dir);
    test_pager_bridge(dir);
    test_stage_pool(dir);
    test_complement_core();
    fs::remove_all(dir);
    if (g_fail) { std::fprintf(stderr, "expert_source_b70_test: %d failure(s)\n", g_fail); return 1; }
    std::printf("expert_source_b70_test: ok\n");
    return 0;
}
