// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/test_p72_runtime.cpp - ArcHitecture M7-2: unit test of the Phase 7-2 own/ modules (CTest p72_runtime_test):
// A1 b70_startup_policy (the mmq table), B1 conversation_file_b70 (the session file), B2 conversation_disk_b70 (the
// parked conversations on disk, a mock Codec), B3 conversation_state_b70 (K/V layouts, checkpoints, snapshots against a
// mock GPU), B4 cli_options_b70 (the `strata generate` command line).  Host only, no GPU, no model; files live in a
// temporary folder that is removed at the end.  Exit 0 = all checks passed.
#include "runtime/b70_startup_policy.hpp"
#include "runtime/cli_options_b70.hpp"
#include "runtime/conversation_disk_b70.hpp"
#include "runtime/conversation_file_b70.hpp"
#include "runtime/conversation_state_b70.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_fail = 0;
int g_checks = 0;

#define CHECK(cond)                                                                                  \
    do {                                                                                             \
        ++g_checks;                                                                                  \
        if (!(cond)) {                                                                               \
            ++g_fail;                                                                                \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                              \
        }                                                                                            \
    } while (0)

namespace fs = std::filesystem;
namespace cf = archi_own::conv_file;
namespace cd = archi_own::conv_disk;
namespace cs = archi_own::conv_state;
namespace cli = archi_own::cli;
namespace b70 = archi_own::b70_startup;

bool has(const std::string& hay, const char* needle) { return hay.find(needle) != std::string::npos; }

void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value != nullptr ? value : "");   // an empty value removes the variable
#else
    if (value != nullptr) setenv(name, value, 1); else unsetenv(name);
#endif
}

std::vector<uint8_t> slurp(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
void spit(const fs::path& p, const std::vector<uint8_t>& v) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(v.data()), (std::streamsize) v.size());
}
size_t count_files(const fs::path& dir) {
    size_t n = 0;
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) ++n;
    return n;
}

// a deterministic byte stream
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    uint8_t byte() { return (uint8_t) (next() >> 24); }
};
std::vector<uint8_t> bytes_of(uint64_t seed, size_t n) {
    Rng r(seed);
    std::vector<uint8_t> v(n);
    for (auto& b : v) b = r.byte();
    return v;
}

fs::path g_tmp;

// ---- the saved-image types of the engine, stood in for by small ones --------------------------------------------------

// a segmented byte buffer: visit() hands out one segment at a time, so a chunk can span segments
class TBuf {
public:
    static constexpr size_t kSeg = 96;
    size_t size() const { return n_; }
    bool empty() const { return n_ == 0; }
    void resize(size_t n) {
        segs_.resize((n + kSeg - 1) / kSeg);
        for (auto& s : segs_) s.resize(kSeg);
        n_ = n;
    }
    size_t allocation_peak(size_t n) const { return (n + kSeg - 1) / kSeg * kSeg; }
    template<class F> bool visit(size_t off, size_t len, F&& fn) {
        while (len) {
            const size_t in = off % kSeg, k = std::min(len, kSeg - in);
            if (!fn(segs_[off / kSeg].data() + in, k, off)) return false;
            off += k; len -= k;
        }
        return true;
    }
    template<class F> bool visit(size_t off, size_t len, F&& fn) const {
        while (len) {
            const size_t in = off % kSeg, k = std::min(len, kSeg - in);
            if (!fn(static_cast<const uint8_t*>(segs_[off / kSeg].data() + in), k, off)) return false;
            off += k; len -= k;
        }
        return true;
    }
    bool read(uint8_t* dst, size_t at, size_t len) const {
        return visit(at, len, [&](const uint8_t* p, size_t k, size_t from) { std::memcpy(dst + (from - at), p, k); return true; });
    }
    void fill(uint64_t seed, size_t n) {
        resize(n);
        const auto v = bytes_of(seed, n);
        visit(0, n, [&](uint8_t* p, size_t k, size_t from) { std::memcpy(p, v.data() + from, k); return true; });
    }
    std::vector<uint8_t> flat() const {
        std::vector<uint8_t> v(n_);
        read(v.data(), 0, n_);
        return v;
    }
    bool operator==(const TBuf& o) const { return n_ == o.n_ && flat() == o.flat(); }
private:
    std::vector<std::vector<uint8_t>> segs_;
    size_t n_ = 0;
};

struct ImgKey {
    int64_t start = 0;
    uint64_t hash = 0;
    bool operator==(const ImgKey&) const = default;
};
struct Ckpt {
    std::vector<int32_t> ids;
    std::vector<ImgKey> imgs;
    std::vector<uint8_t> gdn, ple, tails, dead, block_pos;
    std::vector<Ckpt> stage_parts;
    uint64_t used = 0;
    bool pinned = false;
    size_t bytes() const {
        return ids.size() * 4 + imgs.size() * 16 + gdn.size() + ple.size() + tails.size() + dead.size() + block_pos.size();
    }
};
struct KvImg {
    int format = 0;
    int64_t cells = 0, heads = 0, head_dim = 0, page_size = 0, pooled_rows = 0, idx_dim = 0;
    TBuf k, v, k_scale, v_scale, pooled;
};
struct Saved {
    std::array<int64_t, 18> geometry{};
    int64_t layer_lo = 0, layer_hi = 0;
    bool cvec = false;
    Ckpt live;
    std::vector<Ckpt> checkpoints;
    std::vector<KvImg> kv;
};
struct Src {
    int format = 0;
    int64_t cells = 0, heads = 0, head_dim = 0, page_size = 0, pooled_rows = 0, idx_dim = 0;
    std::array<size_t, 5> sizes{};
    std::function<bool(size_t, size_t, void*, size_t)> read;
    std::function<std::string()> error;
};

Ckpt make_ckpt(uint64_t seed, int32_t first, size_t n, uint64_t used) {
    Ckpt c;
    for (size_t i = 0; i < n; ++i) c.ids.push_back(first + (int32_t) i);
    c.gdn = bytes_of(seed + 1, 200);
    c.ple = bytes_of(seed + 2, 24);
    c.tails = bytes_of(seed + 3, 40);
    c.dead = bytes_of(seed + 4, 16);
    c.block_pos = bytes_of(seed + 5, 4);
    c.used = used;
    return c;
}
KvImg make_kv(uint64_t seed, int format) {
    KvImg k;
    k.format = format; k.cells = 12; k.heads = 2; k.head_dim = 64; k.page_size = 4; k.pooled_rows = 4; k.idx_dim = 8;
    k.k.fill(seed + 1, 700); k.v.fill(seed + 2, 650); k.k_scale.fill(seed + 3, 97); k.v_scale.fill(seed + 4, 0);
    k.pooled.fill(seed + 5, 130);
    return k;
}
// `live_used` 0 for the disk format, which does not keep the live state's counter
Saved make_saved(uint64_t seed, int32_t first, size_t n, uint64_t live_used) {
    Saved s;
    for (size_t i = 0; i < 18; ++i) s.geometry[i] = (int64_t) (i + 1) * 3;
    s.layer_lo = 0; s.layer_hi = 48; s.cvec = true;
    s.live = make_ckpt(seed, first, n, live_used);
    s.live.imgs = {{2, 0xabcdef01ull}, {(int64_t) n - 1, 0x55ull}};
    for (size_t cut : {n / 2, n * 3 / 4}) {
        Ckpt c = make_ckpt(seed + 100 + cut, first, cut, 5 + cut);
        c.imgs = {{2, 0xabcdef01ull}};
        s.checkpoints.push_back(std::move(c));
    }
    s.kv = {make_kv(seed + 200, 0), make_kv(seed + 300, 1)};
    return s;
}
// the disk format keeps one image list and derives each checkpoint's from it
void derive_imgs(Saved& s) {
    for (Ckpt& c : s.checkpoints) {
        c.imgs.clear();
        for (const ImgKey& k : s.live.imgs) if ((size_t) k.start < c.ids.size()) c.imgs.push_back(k);
    }
}
bool same_ckpt(const Ckpt& a, const Ckpt& b, bool with_used) {
    return a.ids == b.ids && a.imgs == b.imgs && a.gdn == b.gdn && a.ple == b.ple && a.tails == b.tails &&
           a.dead == b.dead && a.block_pos == b.block_pos && (!with_used || a.used == b.used);
}
bool same_saved(const Saved& a, const Saved& b, bool live_used) {
    if (a.geometry != b.geometry || a.cvec != b.cvec || a.checkpoints.size() != b.checkpoints.size() ||
        a.kv.size() != b.kv.size() || !same_ckpt(a.live, b.live, live_used))
        return false;
    for (size_t i = 0; i < a.checkpoints.size(); ++i) if (!same_ckpt(a.checkpoints[i], b.checkpoints[i], true)) return false;
    for (size_t i = 0; i < a.kv.size(); ++i) {
        const KvImg &x = a.kv[i], &y = b.kv[i];
        if (x.format != y.format || x.cells != y.cells || x.heads != y.heads || x.head_dim != y.head_dim ||
            x.page_size != y.page_size || x.pooled_rows != y.pooled_rows || x.idx_dim != y.idx_dim || !(x.k == y.k) ||
            !(x.v == y.v) || !(x.k_scale == y.k_scale) || !(x.v_scale == y.v_scale) || !(x.pooled == y.pooled))
            return false;
    }
    return true;
}
std::vector<Src> make_sources(const Saved& s) {
    std::vector<Src> out;
    for (const KvImg& k : s.kv) {
        Src x;
        x.format = k.format; x.cells = k.cells; x.heads = k.heads; x.head_dim = k.head_dim; x.page_size = k.page_size;
        x.pooled_rows = k.pooled_rows; x.idx_dim = k.idx_dim;
        const std::array<const TBuf*, 5> parts = {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
        for (size_t i = 0; i < 5; ++i) x.sizes[i] = parts[i]->size();
        x.read = [parts](size_t part, size_t at, void* dst, size_t n) {
            return part < 5 && parts[part]->read(static_cast<uint8_t*>(dst), at, n);
        };
        out.push_back(std::move(x));
    }
    return out;
}

// ---- A1. b70_startup_policy --------------------------------------------------------------------------------------------

void test_startup_policy() {
    const std::string dev = "Intel(R) Arc(TM) Pro B70 Graphics";
    set_env("STRATA_OWN_STARTUP_POLICY", nullptr);
    CHECK(b70::enabled());
    CHECK(b70::is_arc_pro_b70(dev));
    CHECK(b70::is_arc_pro_b70("INTEL B70"));
    CHECK(!b70::is_arc_pro_b70("NVIDIA GeForce RTX 4090"));
    CHECK(!b70::is_arc_pro_b70("Intel(R) Arc(TM) A770"));
    CHECK(!b70::is_arc_pro_b70("B70"));
    CHECK(!b70::is_arc_pro_b70(""));

    // the production iq3_s_abl pack's layer 0 and the six other measured pairs
    const std::pair<int, int> measured[] = {{18, 18}, {18, 20}, {18, 42}, {21, 20}, {21, 21}, {21, 23}, {21, 42}};
    for (const auto& [gu, d] : measured) {
        const auto v = b70::mmq_int8_rows_below_policy(dev, gu, d, 2560, 640, false);
        CHECK(v.has_value() && *v == 362);
    }
    CHECK(b70::mmq_int8_rows_below_policy(dev, 18, 20, 2560, 640, false).value_or(0) == 362);
    // unmeasured pairs: IQ4_XS and IQ2_S gate/up, the K-quants, an unknown type, an unmeasured down type
    for (int gu : {23, 22, 10, 12, 13, 14, 99})
        for (int d : {20, 21, 18}) CHECK(!b70::mmq_int8_rows_below_policy(dev, gu, d, 2560, 640, false).has_value());
    CHECK(!b70::mmq_int8_rows_below_policy(dev, 18, 99, 2560, 640, false).has_value());
    CHECK(!b70::mmq_int8_rows_below_policy(dev, 21, 22, 2560, 640, false).has_value());
    // other devices, other shapes, the operator's own variable
    CHECK(!b70::mmq_int8_rows_below_policy("NVIDIA GeForce RTX 4090", 18, 20, 2560, 640, false).has_value());
    CHECK(!b70::mmq_int8_rows_below_policy("", 18, 20, 2560, 640, false).has_value());
    CHECK(!b70::mmq_int8_rows_below_policy(dev, 18, 20, 2048, 640, false).has_value());
    CHECK(!b70::mmq_int8_rows_below_policy(dev, 18, 20, 2560, 512, false).has_value());
    CHECK(!b70::mmq_int8_rows_below_policy(dev, 18, 20, 640, 2560, false).has_value());
    CHECK(!b70::mmq_int8_rows_below_policy(dev, 18, 20, 2560, 640, true).has_value());
    // the other three timings
    const auto hc = b70::hc_q8_policy(dev, false, false);
    CHECK(hc.has_value() && hc->use_q8 && hc->fuse_q8_1);
    CHECK(!b70::hc_q8_policy(dev, true, false).has_value());
    CHECK(!b70::hc_q8_policy(dev, false, true).has_value());
    CHECK(!b70::hc_q8_policy("AMD Radeon", false, false).has_value());
    CHECK(b70::fetch_blobs_wg_policy(dev, false).value_or(0) == 18);
    CHECK(!b70::fetch_blobs_wg_policy(dev, true).has_value());
    CHECK(b70::graph_branch_policy(dev, false).has_value() && !*b70::graph_branch_policy(dev, false));
    CHECK(!b70::graph_branch_policy(dev, true).has_value());
    // the whole policy off
    set_env("STRATA_OWN_STARTUP_POLICY", "0");
    CHECK(!b70::enabled());
    CHECK(!b70::mmq_int8_rows_below_policy(dev, 18, 20, 2560, 640, false).has_value());
    CHECK(!b70::hc_q8_policy(dev, false, false).has_value());
    CHECK(!b70::fetch_blobs_wg_policy(dev, false).has_value());
    CHECK(!b70::graph_branch_policy(dev, false).has_value());
    set_env("STRATA_OWN_STARTUP_POLICY", "1");
    CHECK(b70::enabled());
    CHECK(b70::mmq_int8_rows_below_policy(dev, 18, 20, 2560, 640, false).has_value());
    set_env("STRATA_OWN_STARTUP_POLICY", nullptr);
}

// ---- B1. conversation_file_b70 -----------------------------------------------------------------------------------------

struct Rope {
    int type = 0;
    double freq_base = 1e7, factor = 1, freq_scale = 1, orig_ctx = 0, ext_factor = -1, attn_factor = 1, beta_fast = 32,
           beta_slow = 1;
};
struct Config {
    std::string engine_version = "e1", backend = "xe", kv = "int8";
    int64_t max_context = 262144, kv_resident = 0, mtp_window = 4;
    bool kv_rot = false;
    Rope rope;
    uint64_t cvec = 0;
    std::map<std::string, int64_t> switches{{"a", 1}, {"b", 0}};
};

cf::Status write_img(const std::string& path, const Saved& s, const cf::Identity& id, std::string& err, size_t& bytes,
                     const cf::WriteOptions& opt = {}) {
    cf::Status st;
    cf::write_file(path, s, static_cast<const std::vector<cf::detail::NoSource>*>(nullptr), id, bytes, err, opt, &st);
    return st;
}

void test_hasher() {
    const auto buf = bytes_of(7, 200);
    const uint64_t empty = cf::hash64(buf.data(), 0, 0);
    CHECK(cf::Hasher(0).digest() == empty);
    CHECK(cf::hash64(buf.data(), 0, 1) != empty);
    CHECK(cf::hash64(buf.data(), 0, 0) == empty);   // stable
    // every split point, and every length around the 32-byte lane boundary: streaming == one shot
    for (size_t len : {size_t(1), size_t(3), size_t(7), size_t(8), size_t(31), size_t(32), size_t(33), size_t(63), size_t(64),
                       size_t(65), size_t(100), size_t(200)}) {
        const uint64_t whole = cf::hash64(buf.data(), len, 5);
        bool all = true;
        for (size_t cut = 0; cut <= len; ++cut) {
            cf::Hasher h(5);
            h.update(buf.data(), cut);
            h.update(buf.data() + cut, len - cut);
            all = all && h.digest() == whole;
        }
        CHECK(all);
        cf::Hasher bytewise(5);
        for (size_t i = 0; i < len; ++i) bytewise.update(buf.data() + i, 1);
        CHECK(bytewise.digest() == whole);
        CHECK(cf::hash64(buf.data(), len, 6) != whole);                 // another seed
        auto flipped = buf;
        flipped[len - 1] ^= 1;
        CHECK(cf::hash64(flipped.data(), len, 5) != whole);             // another byte
        CHECK(cf::hash64(buf.data(), len > 1 ? len - 1 : 0, 5) != whole);   // another length
    }
    const char abc[] = "abc";
    CHECK(cf::hash64(abc, 3, 0) != cf::hash64(abc, 2, 0));
    // the digest does not consume the state
    cf::Hasher h(9);
    h.update(buf.data(), 40);
    const uint64_t first = h.digest();
    CHECK(h.digest() == first);
    h.update(buf.data() + 40, 5);
    CHECK(h.digest() != first);
}

void test_identity() {
    cf::IdentityBuilder a(1), b(1);
    a.str("model", "q"); a.i64("n", -3); a.u64("m", 9); a.f64("x", 0.5); a.bytes("raw", "xyz", 3);
    b.str("model", "q"); b.i64("n", -3); b.u64("m", 9); b.f64("x", 0.5); b.bytes("raw", "xyz", 3);
    CHECK(a.digest() == b.digest());
    cf::IdentityBuilder seed2(2);
    seed2.str("model", "q"); seed2.i64("n", -3); seed2.u64("m", 9); seed2.f64("x", 0.5); seed2.bytes("raw", "xyz", 3);
    CHECK(seed2.digest() != a.digest());
    // field order, tag, type and value all count
    cf::IdentityBuilder o1(1), o2(1);
    o1.str("a", "x"); o1.str("b", "y");
    o2.str("b", "y"); o2.str("a", "x");
    CHECK(o1.digest() != o2.digest());
    cf::IdentityBuilder t1(1), t2(1), t3(1), t4(1), t5(1);
    t1.i64("t", 1); t2.u64("t", 1); t3.str("t", "1"); t4.i64("t", 2); t5.i64("u", 1);
    CHECK(t1.digest() != t2.digest() && t1.digest() != t3.digest() && t1.digest() != t4.digest() && t1.digest() != t5.digest());
    // two field lists never share a byte stream
    cf::IdentityBuilder s1(1), s2(1);
    s1.str("ab", "c"); s2.str("a", "bc");
    CHECK(s1.digest() != s2.digest());
    // the field layout: tag length, tag, type, length, bytes
    cf::Hasher manual(3);
    const uint64_t tn = 2, n = 8;
    const uint8_t type = 'i';
    const int64_t value = 77;
    manual.update(&tn, 8); manual.update("ab", 2); manual.update(&type, 1); manual.update(&n, 8); manual.update(&value, 8);
    cf::IdentityBuilder one(3);
    one.i64("ab", 77);
    CHECK(one.digest() == manual.digest());
    cf::Hasher viaFn(3);
    cf::identity_field(viaFn, "ab", 'i', &value, 8);
    CHECK(viaFn.digest() == manual.digest());
    cf::IdentityBuilder f1(1), f2(1);
    f1.f64("x", 0.0); f2.f64("x", -0.0);
    CHECK(f1.digest() != f2.digest());   // the bit pattern, not the value
}

void test_config_fingerprint() {
    Config c;
    const uint64_t base = cf::config_fingerprint(c);
    CHECK(base == cf::config_fingerprint(Config{}));
    auto differs = [&](auto edit) {
        Config d;
        edit(d);
        return cf::config_fingerprint(d) != base;
    };
    CHECK(differs([](Config& d) { d.engine_version = "e2"; }));
    CHECK(differs([](Config& d) { d.backend = "cuda"; }));
    CHECK(differs([](Config& d) { d.kv = "fp16"; }));
    CHECK(differs([](Config& d) { d.max_context = 4096; }));
    CHECK(differs([](Config& d) { d.kv_resident = 1; }));
    CHECK(differs([](Config& d) { d.mtp_window = 5; }));
    CHECK(differs([](Config& d) { d.kv_rot = true; }));
    CHECK(differs([](Config& d) { d.rope.type = 2; }));
    CHECK(differs([](Config& d) { d.rope.freq_base = 1e6; }));
    CHECK(differs([](Config& d) { d.rope.factor = 2; }));
    CHECK(differs([](Config& d) { d.rope.freq_scale = 0.5; }));
    CHECK(differs([](Config& d) { d.rope.orig_ctx = 4096; }));
    CHECK(differs([](Config& d) { d.rope.ext_factor = 1; }));
    CHECK(differs([](Config& d) { d.rope.attn_factor = 1.1; }));
    CHECK(differs([](Config& d) { d.rope.beta_fast = 16; }));
    CHECK(differs([](Config& d) { d.rope.beta_slow = 2; }));
    CHECK(differs([](Config& d) { d.cvec = 1; }));
    CHECK(differs([](Config& d) { d.switches["a"] = 2; }));
    CHECK(differs([](Config& d) { d.switches["c"] = 0; }));
    CHECK(differs([](Config& d) { d.switches.erase("b"); }));
}

void test_save_arithmetic() {
    // the RAM peak, term by term
    cf::SaveLive live{1000, 10, 2, 3};
    const uint64_t peak = cf::save_peak_bytes(5000, live, 16, 40);
    CHECK(peak == cf::kBlock + (uint64_t(1) << 20) + 2 * 5000 + 1000 + 10 * 4 + 2 * 16 + 3 * (40 + 256));
    CHECK(cf::save_peak_bytes(0, cf::SaveLive{}, 0, 0) == cf::kBlock + (uint64_t(1) << 20));
    // saturates instead of wrapping
    CHECK(cf::save_peak_bytes(UINT64_MAX, live, 16, 40) == UINT64_MAX);
    CHECK(cf::save_peak_bytes(0, cf::SaveLive{UINT64_MAX, 1, 0, 0}, 0, 0) == UINT64_MAX);
    CHECK(cf::save_peak_bytes(0, cf::SaveLive{0, UINT64_MAX, 0, 0}, 0, 0) == UINT64_MAX);
    CHECK(cf::save_peak_bytes(0, cf::SaveLive{0, 0, UINT64_MAX, 0}, 16, 0) == UINT64_MAX);

    CHECK(cf::phase_limit_s(0) == 60);
    CHECK(cf::phase_limit_s(uint64_t(1) << 40) == 3600);
    CHECK(cf::phase_limit_s(uint64_t(8) << 22) == 68);

    CHECK(cf::free_space_dir("a/b/c.bin", false) == "a/b");
    CHECK(cf::free_space_dir("c.bin", false) == ".");
    CHECK(cf::free_space_dir("/c.bin", false) == "/");
    CHECK(cf::free_space_dir("C:/x/y.bin", true) == "C:\\x\\");
    CHECK(cf::free_space_dir("C:y.bin", true) == "C:\\");
    CHECK(cf::free_space_dir("y.bin", true).empty());

    // the deepest checkpoint to keep, pinned ones first
    std::vector<Ckpt> chain = {make_ckpt(1, 1, 10, 0), make_ckpt(2, 1, 20, 0), make_ckpt(3, 1, 30, 0)};
    CHECK(cf::deepest_checkpoint(chain)->ids.size() == 30);
    chain[0].pinned = true;
    CHECK(cf::deepest_checkpoint(chain)->ids.size() == 10);
    chain[1].pinned = true;
    CHECK(cf::deepest_checkpoint(chain)->ids.size() == 20);
    CHECK(cf::deepest_checkpoint(std::vector<Ckpt>{}) == nullptr);

    // the RAM preflight: admitted -> only the deepest is copied; refused -> nothing, and the reason
    chain[0].pinned = chain[1].pinned = false;
    std::vector<Ckpt> out;
    std::string why;
    uint64_t asked = 0;
    auto admit_all = [&](uint64_t need, std::string&) { asked = need; return true; };
    CHECK(cf::save_checkpoints(chain, live, 16, 40, admit_all, out, why));
    CHECK(out.size() == 1 && out[0].ids.size() == 30);
    CHECK(asked == cf::save_peak_bytes(chain[2].bytes(), live, 16, 40));
    auto admit_none = [&](uint64_t need, std::string& w) { asked = need; w = "no room"; return false; };
    out.push_back(Ckpt{});
    CHECK(!cf::save_checkpoints(chain, live, 16, 40, admit_none, out, why));
    CHECK(out.empty() && why == "no room");
    CHECK(cf::save_checkpoints(std::vector<Ckpt>{}, live, 16, 40, admit_all, out, why) && out.empty());
    CHECK(asked == cf::save_peak_bytes(0, live, 16, 40));
    CHECK(cf::save_checkpoints(chain, live, 16, 40, {}, out, why) && out.size() == 1);   // no admission callback
    // an astronomically large state: the peak saturates and the admission refuses it
    asked = 0;
    auto small_ram = [&](uint64_t need, std::string& w) { asked = need; w = "over"; return need < (uint64_t(1) << 40); };
    CHECK(!cf::save_checkpoints(chain, cf::SaveLive{UINT64_MAX, 0, 0, 0}, 16, 40, small_ram, out, why));
    CHECK(asked == UINT64_MAX && out.empty());

    // the largest file a read accepts
    cf::ReadLimits open;
    open.max_file_bytes = 12345;
    CHECK(cf::read_max_file_bytes(open) == 12345);
    cf::ReadLimits tight;
    tight.max_tokens = 10; tight.max_checkpoints = 2; tight.max_kv_layers = 1;
    tight.max_state_bytes = {100, 24, 40, 16, 4};
    tight.max_kv_bytes = {{10, 10, 10, 10, 10}};
    const uint64_t bound = cf::read_max_file_bytes(tight);
    CHECK(bound < UINT64_MAX && bound > cf::kHeader + cf::kTrailer);
    tight.max_file_bytes = 100;
    CHECK(cf::read_max_file_bytes(tight) == 100);
    tight.max_kv_bytes.clear();
    tight.max_file_bytes = 777;
    CHECK(cf::read_max_file_bytes(tight) == 777);   // no per-layer sizes: only the caller's cap
    CHECK(cf::read_peak_bytes(0) == cf::kBlock + 4096 + (uint64_t(1) << 20));
    CHECK(cf::read_peak_bytes(UINT64_MAX) == UINT64_MAX);
    CHECK(std::strcmp(cf::error_name(cf::Error::storage), "storage") == 0 && std::strcmp(cf::error_name(cf::Error::none), "none") == 0);
}

void test_session_file() {
    const cf::Identity id{0x1111, 0x2222};
    const Saved image = make_saved(11, 1000, 24, 9);
    const std::string path = (g_tmp / "s1.bin").string();
    std::string err;
    size_t bytes = 0;
    int phases = 0;
    uint64_t last_done = 0, last_total = 0;
    cf::WriteOptions opt;
    opt.phase = [&](const char*, uint64_t) { ++phases; };
    opt.progress = [&](uint64_t d, uint64_t t) { last_done = d; last_total = t; };
    cf::Status st = write_img(path, image, id, err, bytes, opt);
    CHECK(st.error == cf::Error::none && st.published && err.empty());
    CHECK(bytes == fs::file_size(path) && bytes > cf::kHeader + cf::kTrailer);
    CHECK(phases >= 2);   // flush, publish
    CHECK(last_done == last_total && last_total == bytes);
    const auto file = slurp(path);
    CHECK(std::memcmp(file.data(), cf::kMagic, 8) == 0);
    CHECK(std::memcmp(file.data() + file.size() - 8, cf::kEnd, 8) == 0);
    uint64_t payload = 0;
    std::memcpy(&payload, file.data() + 32, 8);
    CHECK(payload == file.size() - cf::kHeader - cf::kTrailer);
    CHECK(count_files(g_tmp) >= 1);

    // read back, bit for bit
    Saved back;
    size_t read_bytes = 0;
    cf::Status rs;
    CHECK(cf::read_file(path, id, back, read_bytes, err, cf::ReadLimits{}, &rs));
    CHECK(rs.error == cf::Error::none && read_bytes == bytes);
    CHECK(same_saved(image, back, true));
    // with limits that fit it exactly
    cf::ReadLimits fit;
    fit.geometry = image.geometry;
    fit.layer_range = std::make_pair(int64_t(0), int64_t(48));
    fit.max_tokens = 24; fit.max_checkpoints = 2; fit.max_kv_layers = 2;
    uint64_t progress_calls = 0;
    fit.progress = [&](uint64_t, uint64_t) { ++progress_calls; };
    bool admitted = false;
    fit.admit = [&](uint64_t need, std::string&) { admitted = need >= bytes; return true; };
    Saved back2;
    CHECK(cf::read_file(path, id, back2, read_bytes, err, fit, &rs));
    CHECK(same_saved(image, back2, true) && admitted && progress_calls >= 1);

    // the K/V streamed from sources gives the very same file as the image's own buffers
    Saved meta = image;
    meta.kv.clear();
    const std::vector<Src> sources = make_sources(image);
    const std::string spath = (g_tmp / "s2.bin").string();
    size_t sbytes = 0;
    cf::Status ss;
    CHECK(cf::write_file(spath, meta, &sources, id, sbytes, err, cf::WriteOptions{}, &ss));
    CHECK(ss.error == cf::Error::none && sbytes == bytes && slurp(spath) == file);
    // a source that cannot be read fails the write, as an I/O error, and leaves no temporary file
    std::vector<Src> broken = sources;
    broken[1].read = [](size_t, size_t, void*, size_t) { return false; };
    broken[1].error = [] { return std::string("device lost"); };
    const std::string bpath = (g_tmp / "s3.bin").string();
    CHECK(!cf::write_file(bpath, meta, &broken, id, sbytes, err, cf::WriteOptions{}, &ss));
    CHECK(ss.error == cf::Error::io && has(err, "device lost") && !fs::exists(bpath));
    // K/V given twice is refused before the disk is touched
    CHECK(!cf::write_file(bpath, image, &sources, id, sbytes, err, cf::WriteOptions{}, &ss));
    CHECK(ss.error == cf::Error::invalid && has(err, "both") && !fs::exists(bpath));
    // layer-split state cannot be saved
    Saved split = image;
    split.live.stage_parts.push_back(Ckpt{});
    st = write_img(bpath, split, id, err, bytes);
    CHECK(st.error == cf::Error::invalid && has(err, "layer-split") && !fs::exists(bpath));
    Saved split2 = image;
    split2.checkpoints[1].stage_parts.push_back(Ckpt{});
    st = write_img(bpath, split2, id, err, bytes);
    CHECK(st.error == cf::Error::invalid && !fs::exists(bpath));
    // an impossible reserve of free disk space
    cf::WriteOptions greedy;
    greedy.min_free_bytes = UINT64_MAX;
    st = write_img(bpath, image, id, err, bytes, greedy);
    CHECK(st.error == cf::Error::storage && has(err, "not enough disk space") && !fs::exists(bpath));
    // a path that names no file
    st = write_img((g_tmp / "dir/").string(), image, id, err, bytes);
    CHECK(st.error != cf::Error::none && !err.empty());
    // an unreachable folder
    st = write_img((g_tmp / "no_such_folder" / "x.bin").string(), image, id, err, bytes);
    CHECK(st.error != cf::Error::none && !err.empty());

    // overwrite: the Windows atomic replacement (MoveFileEx REPLACE_EXISTING) and its POSIX rename
    const Saved image2 = make_saved(12, 5000, 30, 4);
    st = write_img(path, image2, id, err, bytes);
    CHECK(st.error == cf::Error::none && st.published);
    Saved after;
    CHECK(cf::read_file(path, id, after, read_bytes, err, cf::ReadLimits{}, &rs) && same_saved(image2, after, true));
    CHECK(!same_saved(image, after, true));
    // a failed publish keeps the old file intact and leaves no temporary file behind
    const size_t files_before = count_files(g_tmp);
    cf::WriteOptions rename_fails;
    rename_fails.fault = [](const char* step) { return std::strcmp(step, "rename") == 0 ? EIO : 0; };
    st = write_img(path, image, id, err, bytes, rename_fails);
    CHECK(st.error != cf::Error::none && !st.published && has(err, "failed"));
    CHECK(count_files(g_tmp) == files_before);
    CHECK(cf::read_file(path, id, after, read_bytes, err, cf::ReadLimits{}, &rs) && same_saved(image2, after, true));
    // a failed flush likewise
    cf::WriteOptions flush_fails;
    flush_fails.fault = [](const char* step) { return std::strcmp(step, "file_flush") == 0 ? ENOSPC : 0; };
    st = write_img(path, image, id, err, bytes, flush_fails);
    CHECK(st.error != cf::Error::none && count_files(g_tmp) == files_before);
    CHECK(cf::read_file(path, id, after, read_bytes, err, cf::ReadLimits{}, &rs) && same_saved(image2, after, true));
    // a failed directory flush after the move: the new file is in place, the call says so
    cf::WriteOptions dir_fails;
    dir_fails.fault = [](const char* step) { return std::strcmp(step, "dir_flush") == 0 ? EIO : 0; };
    st = write_img(path, image, id, err, bytes, dir_fails);
#ifdef _WIN32
    CHECK(st.error != cf::Error::none && st.published && has(err, "already replaced"));
    CHECK(cf::read_file(path, id, after, read_bytes, err, cf::ReadLimits{}, &rs) && same_saved(image, after, true));
#endif
    // a non-durable write is still a whole file
    cf::WriteOptions lazy;
    lazy.durable = false;
    st = write_img(path, image2, id, err, bytes, lazy);
    CHECK(st.error == cf::Error::none);
    CHECK(cf::read_file(path, id, after, read_bytes, err, cf::ReadLimits{}, &rs) && same_saved(image2, after, true));

    // ---- refusals, in the format's order
    const std::string good = (g_tmp / "good.bin").string();
    CHECK(write_img(good, image, id, err, bytes).error == cf::Error::none);
    const auto gold = slurp(good);
    const std::string bad = (g_tmp / "bad.bin").string();
    Saved sink;
    auto read_bad = [&](const std::vector<uint8_t>& content, const cf::Identity& who, const cf::ReadLimits& lim = {}) {
        spit(bad, content);
        const bool ok = cf::read_file(bad, who, sink, read_bytes, err, lim, &rs);
        return ok;
    };
    auto rehash_header = [](std::vector<uint8_t>& f) {
        const uint64_t hh = cf::hash64(f.data(), 56, 0);
        std::memcpy(f.data() + 56, &hh, 8);
    };
    CHECK(read_bad(gold, id) && same_saved(image, sink, true));
    {   // magic
        auto f = gold; f[0] ^= 0x20;
        CHECK(!read_bad(f, id) && rs.error == cf::Error::invalid && has(err, "magic"));
    }
    {   // the header's own checksum
        auto f = gold; f[20] ^= 1;
        CHECK(!read_bad(f, id) && has(err, "header checksum"));
    }
    {   // version
        auto f = gold; f[8] = 2; rehash_header(f);
        CHECK(!read_bad(f, id) && has(err, "unsupported version 2"));
    }
    {   // header size and reserved fields
        auto f = gold; f[12] = 80; rehash_header(f);
        CHECK(!read_bad(f, id) && has(err, "invalid header fields"));
        auto g = gold; g[40] = 1; rehash_header(g);
        CHECK(!read_bad(g, id) && has(err, "invalid header fields"));
    }
    CHECK(!read_bad(gold, cf::Identity{0x1112, 0x2222}) && has(err, "another model"));
    CHECK(!read_bad(gold, cf::Identity{0x1111, 0x2223}) && has(err, "another engine configuration"));
    {   // truncated, extended, tiny
        auto f = gold; f.resize(f.size() - 10);
        CHECK(!read_bad(f, id) && rs.error == cf::Error::invalid && has(err, "does not match"));
        auto g = gold; g.push_back(0);
        CHECK(!read_bad(g, id) && has(err, "does not match"));
        auto h = gold; h.resize(10);
        CHECK(!read_bad(h, id) && has(err, "below the minimum"));
        CHECK(!read_bad({}, id));
    }
    {   // a flipped byte at the end of the payload: its checksum; in the middle: a checksum or a structure refusal
        auto f = gold; f[f.size() - cf::kTrailer - 3] ^= 0x80;
        CHECK(!read_bad(f, id) && has(err, "payload checksum"));
        auto g = gold; g[cf::kHeader + (g.size() - cf::kHeader - cf::kTrailer) / 2] ^= 0x01;
        CHECK(!read_bad(g, id) && rs.error == cf::Error::invalid && has(err, "session file"));
        auto h = gold; h[cf::kHeader + 3] ^= 0xFF;   // the first token count: larger than the file can hold
        CHECK(!read_bad(h, id) && rs.error == cf::Error::invalid);
    }
    {   // the stored payload checksum and the end marker
        auto f = gold; f[f.size() - 12] ^= 1;
        CHECK(!read_bad(f, id) && has(err, "payload checksum"));
        auto g = gold; g[g.size() - 1] ^= 1;
        CHECK(!read_bad(g, id) && has(err, "end marker"));
    }
    CHECK(sink.live.ids == image.live.ids);   // a refused read never replaces what the caller holds
    {   // limits
        cf::ReadLimits l;
        l.max_file_bytes = 100;
        CHECK(!read_bad(gold, id, l) && has(err, "exceeds this engine's limit"));
        cf::ReadLimits tokens;
        tokens.max_tokens = 5;
        CHECK(!read_bad(gold, id, tokens) && has(err, "element count"));
        cf::ReadLimits cps;
        cps.max_checkpoints = 1;
        CHECK(!read_bad(gold, id, cps) && has(err, "limit 1"));
        cf::ReadLimits layers;
        layers.max_kv_layers = 1;
        CHECK(!read_bad(gold, id, layers) && has(err, "limit 1"));
        cf::ReadLimits geom;
        geom.geometry = image.geometry;
        geom.geometry->at(3) += 1;
        CHECK(!read_bad(gold, id, geom) && has(err, "model geometry"));
        cf::ReadLimits range;
        range.layer_range = std::make_pair(int64_t(0), int64_t(47));
        CHECK(!read_bad(gold, id, range) && has(err, "layer range"));
        cf::ReadLimits state;
        state.max_state_bytes = {10, UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX};
        CHECK(!read_bad(gold, id, state) && has(err, "limit 10"));
        cf::ReadLimits kvl;
        kvl.max_kv_bytes = {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}};
        CHECK(!read_bad(gold, id, kvl) && has(err, "limit 1"));
        cf::ReadLimits memory;
        memory.admit = [](uint64_t, std::string& w) { w = "not enough RAM"; return false; };
        CHECK(!read_bad(gold, id, memory) && rs.error == cf::Error::memory && has(err, "not enough RAM"));
    }
    CHECK(!cf::read_file((g_tmp / "missing.bin").string(), id, sink, read_bytes, err, cf::ReadLimits{}, &rs));
    CHECK(rs.error != cf::Error::none && has(err, "session file"));
}

void test_model_fingerprint() {
    struct File { std::string role, path; bool optional = false; };
    struct Inputs {
        std::vector<std::string> native_shards, native_dense, native_head;
        std::string embedding, ple, pack, mtp;
        std::vector<std::pair<std::string, std::string>> experts;
    };
    const fs::path dir = g_tmp / "model";
    fs::create_directories(dir / "pack");
    spit(dir / "shard0.gguf", bytes_of(31, 3000));
    spit(dir / "dense0.gguf", bytes_of(32, 2500));
    spit(dir / "big.gguf", bytes_of(33, (size_t(1) << 20) * 2 + 4096));
    Inputs in;
    in.native_shards = {(dir / "shard0.gguf").string()};
    in.native_dense = {(dir / "dense0.gguf").string()};
    in.embedding = (dir / "shard0.gguf").string();   // a file in two roles is read once
    in.ple = (dir / "big.gguf").string();
    in.pack = (dir / "pack").string();   // native_experts.txt is optional and absent
    in.experts = {{"experts", (dir / "big.gguf").string()}};
    const auto files = cf::model_inputs<File>(in);
    CHECK(files.size() == 6);
    CHECK(files[0].role == "native shard 0" && files[1].role == "native dense 0" && files[2].role == "embedding");
    CHECK(files[3].role == "ple" && files[4].role == "pack native_experts.txt" && files[4].optional);
    CHECK(files[4].path == in.pack + "/native_experts.txt");
    CHECK(files[5].role == "experts" && !files[5].optional);
    uint64_t fp1 = 0, fp2 = 0;
    std::string err;
    int beats = 0;
    CHECK(cf::model_fingerprint(files, fp1, err, [&] { ++beats; }));
    CHECK(beats == 4);   // shard0 (two roles, one read), dense0, big (two roles, one read), the absent optional file
    CHECK(cf::model_fingerprint(files, fp2, err, {}) && fp1 == fp2);
    // the first MiB, the last MiB and the size are sampled
    auto big = slurp(dir / "big.gguf");
    big[10] ^= 1;
    spit(dir / "big.gguf", big);
    CHECK(cf::model_fingerprint(files, fp2, err, {}) && fp2 != fp1);
    big[10] ^= 1;
    big[big.size() - 5] ^= 1;
    spit(dir / "big.gguf", big);
    CHECK(cf::model_fingerprint(files, fp2, err, {}) && fp2 != fp1);
    big[big.size() - 5] ^= 1;
    big.push_back(0);
    spit(dir / "big.gguf", big);
    CHECK(cf::model_fingerprint(files, fp2, err, {}) && fp2 != fp1);
    big.pop_back();
    spit(dir / "big.gguf", big);
    CHECK(cf::model_fingerprint(files, fp2, err, {}) && fp2 == fp1);
    // a byte in the middle of a big file is not sampled
    big[size_t(1) << 20 | 77] ^= 1;
    spit(dir / "big.gguf", big);
    CHECK(cf::model_fingerprint(files, fp2, err, {}) && fp2 == fp1);
    // a missing required file is refused, a missing optional one is skipped
    auto gone = files;
    gone[0].path = (dir / "nope.gguf").string();
    CHECK(!cf::model_fingerprint(gone, fp2, err, {}) && has(err, "native shard 0"));
    // a present optional file changes the fingerprint
    spit(dir / "pack" / "native_experts.txt", bytes_of(5, 40));
    CHECK(cf::model_fingerprint(files, fp2, err, {}) && fp2 != fp1);
}

// ---- B2. conversation_disk_b70 -----------------------------------------------------------------------------------------

struct DEntry {
    fs::path path;
    Ckpt live;
    std::vector<Ckpt> checkpoints;
    bool cvec = false;
    size_t payload = 0;
};
struct DOpt {
    fs::path dir;
    bool compress = false;
    std::string fingerprint = "fp-A";
    std::chrono::seconds max_age{0};
    size_t budget = size_t(1) << 30;
    size_t checkpoints = 4;
    size_t stage_parts = 0;
};

struct MockCodec {
    int compressed = 0, decompressed = 0;
    cd::Codec make(bool available = true) {
        cd::Codec c;
        c.available = available;
        c.chunk_bytes = 64;
        c.kv_f16 = 0;
        c.min_packed = 1;
        c.max_overhead = 8;
        c.compress_fn = [this](int typesize, const uint8_t* src, size_t len, uint8_t* dst, size_t cap) -> int64_t {
            if ((typesize != 2 && typesize != 4) || cap < len) return -1;
            ++compressed;
            for (size_t i = 0; i < len; ++i) dst[i] = src[i] ^ 0x5A;
            return (int64_t) len;
        };
        c.decompress_fn = [this](const uint8_t* packed, size_t bytes, uint8_t* dst, size_t len) {
            if (bytes != len) return false;
            ++decompressed;
            for (size_t i = 0; i < len; ++i) dst[i] = packed[i] ^ 0x5A;
            return true;
        };
        return c;
    }
};

// A refused file is dropped from the index and deleted on every platform (load() closes its own handle first), and a
// rescan of the folder does not bring it back.
bool index_has(const std::vector<DEntry>& entries, const fs::path& p) {
    return std::any_of(entries.begin(), entries.end(), [&](const DEntry& e) { return e.path == p; });
}

template<class Opt>
void gone_and_stays_gone(const Opt& o, const fs::path& p) {
    CHECK(!fs::exists(p));
    std::vector<DEntry> rescan;
    cd::index_folder(o, rescan);
    CHECK(!index_has(rescan, p));
}

// the cache's own longest-prefix choice, over the folder's index
int longest_prefix(const std::vector<DEntry>& entries, const std::vector<int32_t>& query, size_t& matched) {
    int best = -1;
    matched = 0;
    for (size_t e = 0; e < entries.size(); ++e) {
        std::vector<const std::vector<int32_t>*> candidates = {&entries[e].live.ids};
        for (const auto& c : entries[e].checkpoints) candidates.push_back(&c.ids);
        for (const auto* ids : candidates) {
            size_t n = 0;
            while (n < ids->size() && n < query.size() && (*ids)[n] == query[n]) ++n;
            if (n == ids->size() && n > matched) { matched = n; best = (int) e; }   // the whole checkpoint is a prefix
        }
    }
    return best;
}

void test_disk() {
    const fs::path dir = g_tmp / "park";
    DOpt opt;
    opt.dir = dir;
    MockCodec mc;
    const cd::Codec plain = mc.make(false);
    std::vector<DEntry> entries;
    std::string err;
    size_t folder = 0, written = 0;
    auto holds = [](const Ckpt& deepest, const std::vector<int32_t>& ids, const std::vector<ImgKey>&, const std::vector<Ckpt>&) {
        return deepest.ids.size() <= ids.size() && std::equal(deepest.ids.begin(), deepest.ids.end(), ids.begin());
    };

    CHECK(cd::prepare_folder(opt, plain, err) && fs::is_directory(dir));
    // stale temporary files go; other files stay
    spit(dir / "dead.xsc.tmp", bytes_of(1, 50));
    spit(dir / "notes.txt", bytes_of(2, 10));
    CHECK(cd::prepare_folder(opt, plain, err));
    CHECK(!fs::exists(dir / "dead.xsc.tmp") && fs::exists(dir / "notes.txt"));
    DOpt wants_codec = opt;
    wants_codec.compress = true;
    CHECK(!cd::prepare_folder(wants_codec, plain, err) && err == plain.missing_on_open);
    CHECK(cd::prepare_folder(wants_codec, mc.make(), err));
    DOpt not_a_folder = opt;
    not_a_folder.dir = dir / "notes.txt";
    CHECK(!cd::prepare_folder(not_a_folder, plain, err) && has(err, "is not a folder"));

    // save two conversations, one a continuation of the other
    Saved a = make_saved(21, 100, 8, 0);
    a.checkpoints.clear();
    a.checkpoints.push_back(make_ckpt(210, 100, 8, 3));
    a.checkpoints.push_back(make_ckpt(211, 100, 4, 1));
    derive_imgs(a);
    Saved q = make_saved(22, 100, 16, 0);
    q.checkpoints.clear();
    q.checkpoints.push_back(make_ckpt(220, 100, 16, 6));
    derive_imgs(q);
    CHECK(cd::save(opt, entries, folder, a, plain, holds, written, err) && written > 0);
    CHECK(entries.size() == 1 && entries[0].path.extension() == ".xsc" && fs::exists(entries[0].path));
    CHECK(folder == fs::file_size(entries[0].path) && written == folder && entries[0].payload > 0);
    CHECK(entries[0].checkpoints.size() == 2 && entries[0].live.ids == a.live.ids);
    const fs::path path_a = entries[0].path;

    // a plain file is the same bytes whichever way the K/V came
    const auto plain_bytes = slurp(path_a);
    {
        Saved meta = a;
        meta.kv.clear();
        const auto sources = make_sources(a);
        std::vector<DEntry> scratch;
        size_t scratch_folder = 0, w2 = 0;
        CHECK(cd::save_streamed(opt, scratch, scratch_folder, meta, sources, plain, holds, w2, err));
        CHECK(slurp(path_a) == plain_bytes && w2 == written);
        std::vector<Src> failing = sources;
        failing[0].read = [](size_t, size_t, void*, size_t) { return false; };
        CHECK(!cd::save_streamed(opt, scratch, scratch_folder, meta, failing, plain, holds, w2, err));
        CHECK(!fs::exists(path_a.string() + ".tmp"));
    }
    // the index of a fresh start sees the same
    {
        std::vector<DEntry> fresh;
        cd::index_folder(opt, fresh);
        CHECK(fresh.size() == 1 && fresh[0].path == path_a && fresh[0].live.ids == a.live.ids);
        CHECK(fresh[0].checkpoints.size() == 2 && fresh[0].cvec == a.cvec && fresh[0].payload == entries[0].payload);
        CHECK(fresh[0].checkpoints[0].ids == a.checkpoints[0].ids && fresh[0].checkpoints[0].used == 3);
        // another model's fingerprint is skipped, not deleted
        DOpt other = opt;
        other.fingerprint = "fp-B";
        std::vector<DEntry> none;
        cd::index_folder(other, none);
        CHECK(none.empty() && fs::exists(path_a));
    }
    // load: the whole image, bit for bit
    {
        Saved loaded;
        CHECK(cd::load(opt, entries, 0, loaded, plain, err));
        CHECK(same_saved(a, loaded, false));
    }
    // checkpoints are kept: the deepest, the root, then the most used
    {
        DOpt one = opt;
        one.checkpoints = 1;
        std::vector<DEntry> e1;
        size_t f1 = 0, w1 = 0;
        Saved lone = a;
        lone.live = make_ckpt(31, 100, 8, 0);
        CHECK(cd::save(one, e1, f1, lone, plain, holds, w1, err));
        CHECK(e1.size() == 1 && e1[0].checkpoints.size() == 1 && e1[0].checkpoints[0].ids.size() == 8);
        fs::remove(e1[0].path);
        CHECK(cd::detail::kept_checkpoints(a.checkpoints, 0).empty());
        CHECK(cd::detail::kept_checkpoints(std::vector<Ckpt>{}, 3).empty());
        std::vector<Ckpt> many = {make_ckpt(1, 0, 5, 9), make_ckpt(2, 0, 9, 1), make_ckpt(3, 0, 2, 2), make_ckpt(4, 0, 6, 7),
                                  make_ckpt(5, 0, 7, 8)};
        const auto k3 = cd::detail::kept_checkpoints(many, 3);   // deepest (1), root (2), most used (0), in chain order
        CHECK((k3 == std::vector<size_t>{0, 1, 2}));
        CHECK((cd::detail::kept_checkpoints(many, 9) == std::vector<size_t>{0, 1, 2, 3, 4}));
        CHECK((cd::detail::kept_checkpoints(many, 1) == std::vector<size_t>{1}));
    }
    // the continuation supersedes the shorter file; the match finds the longest prefix
    CHECK(cd::save(opt, entries, folder, q, plain, holds, written, err));
    CHECK(entries.size() == 1 && entries[0].live.ids == q.live.ids && !fs::exists(path_a));
    const fs::path path_q = entries[0].path;
    // an unrelated conversation stays beside it
    Saved other_chat = make_saved(23, 900, 10, 0);
    other_chat.checkpoints.clear();
    other_chat.checkpoints.push_back(make_ckpt(230, 900, 10, 2));
    derive_imgs(other_chat);
    CHECK(cd::save(opt, entries, folder, other_chat, plain, holds, written, err));
    CHECK(entries.size() == 2);
    const fs::path path_o = entries[1].path;
    {
        size_t matched = 0;
        std::vector<int32_t> query = q.live.ids;
        query.push_back(7777);   // the next turn
        int hit = longest_prefix(entries, query, matched);
        CHECK(hit >= 0 && entries[(size_t) hit].path == path_q && matched == 16);
        std::vector<int32_t> partial(q.live.ids.begin(), q.live.ids.begin() + 5);
        partial.push_back(-1);
        CHECK(longest_prefix(entries, partial, matched) == -1 && matched == 0);   // no whole checkpoint is a prefix
        std::vector<int32_t> theirs = other_chat.live.ids;
        hit = longest_prefix(entries, theirs, matched);
        CHECK(hit >= 0 && entries[(size_t) hit].path == path_o && matched == 10);
        CHECK(longest_prefix(entries, {5, 6, 7}, matched) == -1);
    }
    // touch: renewed age, last in the list
    {
        const auto old_time = fs::file_time_type::clock::now() - std::chrono::hours(3);
        std::error_code ec;
        fs::last_write_time(path_q, old_time, ec);
        cd::touch(entries, 0);
        CHECK(entries.back().path == path_q && entries.front().path == path_o);
        CHECK(fs::last_write_time(path_q) > old_time + std::chrono::hours(2));
    }
    // a restart: both come back, and a loaded file still matches
    {
        std::vector<DEntry> fresh;
        cd::index_folder(opt, fresh);
        CHECK(fresh.size() == 2);
        size_t matched = 0;
        CHECK(longest_prefix(fresh, q.live.ids, matched) >= 0 && matched == 16);
        Saved loaded;
        size_t idx = fresh[0].path == path_q ? 0 : 1;
        CHECK(cd::load(opt, fresh, idx, loaded, plain, err) && same_saved(q, loaded, false));
    }
    // expiry by age
    {
        DOpt aging = opt;
        aging.max_age = std::chrono::hours(1);
        std::error_code ec;
        fs::last_write_time(path_o, fs::file_time_type::clock::now() - std::chrono::hours(2), ec);
        size_t f = 0;
        const size_t removed = cd::expire(aging, entries, f);
        CHECK(removed == 1 && entries.size() == 1 && entries[0].path == path_q && !fs::exists(path_o));
        CHECK(f == fs::file_size(path_q));
        CHECK(cd::expire(aging, entries, f) == 0);   // nothing more
    }
    // the budget: the oldest go first, and a conversation over the whole budget is refused
    {
        std::vector<DEntry> lru;
        DOpt wide = opt;
        wide.dir = g_tmp / "lru";
        CHECK(cd::prepare_folder(wide, plain, err));
        size_t f = 0, w = 0;
        std::array<Saved, 3> chats;
        std::array<size_t, 3> sizes{};
        std::array<fs::path, 3> paths;
        for (size_t i = 0; i < 3; ++i) {
            chats[i] = make_saved(40 + i, 1000 * (int32_t) (i + 1), 8, 0);
            chats[i].checkpoints.clear();
            chats[i].checkpoints.push_back(make_ckpt(400 + i, 1000 * (int32_t) (i + 1), 8, 1));
            derive_imgs(chats[i]);
        }
        for (size_t i = 0; i < 2; ++i) {
            CHECK(cd::save(wide, lru, f, chats[i], plain, holds, w, err));
            sizes[i] = w;
            paths[i] = lru.back().path;
            std::error_code ec;
            fs::last_write_time(paths[i], fs::file_time_type::clock::now() - std::chrono::minutes(10 - (int) i), ec);
        }
        CHECK(lru.size() == 2);
        DOpt tight = wide;
        tight.budget = sizes[0] + sizes[1] + 8;   // holds two files of this size, not three
        CHECK(cd::save(tight, lru, f, chats[2], plain, holds, w, err));
        sizes[2] = w;
        paths[2] = lru.back().path;
        CHECK(lru.size() == 2 && !fs::exists(paths[0]) && fs::exists(paths[1]) && fs::exists(paths[2]));
        CHECK(f == sizes[1] + sizes[2] && f <= tight.budget);
        DOpt tiny = wide;
        tiny.budget = 10;
        CHECK(!cd::save(tiny, lru, f, chats[0], plain, holds, w, err) && has(err, "budget") && w == 0);
        // a layer-split mismatch and a checkpoint that is not a prefix are refused
        DOpt staged = wide;
        staged.stage_parts = 1;
        CHECK(!cd::save(staged, lru, f, chats[0], plain, holds, w, err) && has(err, "layer-split"));
        Saved stray = chats[0];
        stray.checkpoints[0].ids[2] = -9;
        CHECK(!cd::save(wide, lru, f, stray, plain, holds, w, err) && has(err, "not a prefix"));
        CHECK(count_files(wide.dir) == 2);   // no temporary file left over
        CHECK(cd::remove_file(lru, paths[1]) && lru.size() == 1 && !fs::exists(paths[1]));
        CHECK(!cd::remove_file(lru, paths[1]));
    }
    // compression through the mock codec: XOR chunks of 64 bytes, FP16 K/V (format 0) and the DeltaNet state packed
    {
        DOpt packed = opt;
        packed.dir = g_tmp / "packed";
        packed.compress = true;
        const cd::Codec codec = mc.make();
        CHECK(cd::prepare_folder(packed, codec, err));
        std::vector<DEntry> pe;
        size_t f = 0, w = 0;
        Saved s = make_saved(51, 300, 12, 0);
        s.checkpoints.clear();
        s.checkpoints.push_back(make_ckpt(510, 300, 12, 4));
        derive_imgs(s);
        mc.compressed = mc.decompressed = 0;
        CHECK(cd::save(packed, pe, f, s, codec, holds, w, err));
        CHECK(mc.compressed > 0);
        // the stored bytes differ from the plain file (same fingerprint and ids: the same name)
        DOpt plain_opt = packed;
        plain_opt.dir = g_tmp / "unpacked";
        plain_opt.compress = false;
        CHECK(cd::prepare_folder(plain_opt, plain, err));
        std::vector<DEntry> ue;
        size_t uf = 0, uw = 0;
        CHECK(cd::save(plain_opt, ue, uf, s, plain, holds, uw, err));
        CHECK(pe[0].path.filename() == ue[0].path.filename() && slurp(pe[0].path) != slurp(ue[0].path));
        CHECK(pe[0].payload == ue[0].payload);
        Saved back;
        CHECK(cd::load(packed, pe, 0, back, codec, err));
        CHECK(mc.decompressed > 0 && same_saved(s, back, false));
        // a build that cannot decompress refuses the file and removes it
        const fs::path packed_path = pe[0].path;
        CHECK(!cd::load(packed, pe, 0, back, plain, err));
        CHECK(has(err, "this build cannot read it") && has(err, "(deleted)") && pe.empty());
        gone_and_stays_gone(packed, packed_path);
        // a codec that fails to compress fails the save and leaves nothing
        cd::Codec failing = mc.make();
        failing.compress_fn = [](int, const uint8_t*, size_t, uint8_t*, size_t) -> int64_t { return 0; };
        CHECK(!cd::save(packed, pe, f, s, failing, holds, w, err) && !fs::exists(packed_path) && !fs::exists(packed_path.string() + ".tmp"));
        // a codec that rejects the packed chunk: the file is deleted
        CHECK(cd::save(packed, pe, f, s, codec, holds, w, err));
        cd::Codec strict = mc.make();
        strict.decompress_fn = [](const uint8_t*, size_t, uint8_t*, size_t) { return false; };
        const fs::path strict_path = pe[0].path;
        CHECK(!cd::load(packed, pe, 0, back, strict, err) && pe.empty());
        gone_and_stays_gone(packed, strict_path);
        // wide_scope is held for the read
        CHECK(cd::save(packed, pe, f, s, codec, holds, w, err));
        int scopes = 0;
        cd::Codec scoped = mc.make();
        scoped.wide_scope = [&scopes]() { ++scopes; return std::shared_ptr<void>(new int(0), [](void* p) { delete static_cast<int*>(p); }); };
        CHECK(cd::load(packed, pe, 0, back, scoped, err) && scopes == 1);
    }
    // damaged files: refused, deleted, never a crash
    {
        DOpt bad = opt;
        bad.dir = g_tmp / "damaged";
        CHECK(cd::prepare_folder(bad, plain, err));
        std::vector<DEntry> be;
        size_t f = 0, w = 0;
        Saved s = make_saved(61, 700, 10, 0);
        s.checkpoints.clear();
        s.checkpoints.push_back(make_ckpt(610, 700, 10, 1));
        derive_imgs(s);
        CHECK(cd::save(bad, be, f, s, plain, holds, w, err));
        const fs::path p = be[0].path;
        const auto gold = slurp(p);
        // junk with the right extension, a truncated header, a header with a flipped byte: not indexed
        spit(bad.dir / "junk.xsc", bytes_of(9, 300));
        spit(bad.dir / "cut.xsc", std::vector<uint8_t>(gold.begin(), gold.begin() + 20));
        auto flipped_header = gold;
        flipped_header[30] ^= 0x10;
        spit(bad.dir / "flip.xsc", flipped_header);
        spit(bad.dir / "empty.xsc", {});
        std::vector<DEntry> fresh;
        cd::index_folder(bad, fresh);
        CHECK(fresh.size() == 1 && fresh[0].path == p);
        // a body flipped: indexed (the header is fine), then refused on load
        auto body = gold;
        body[body.size() - 5] ^= 0x40;
        spit(p, body);
        std::vector<DEntry> again;
        cd::index_folder(bad, again);
        size_t at = 0;
        for (size_t i = 0; i < again.size(); ++i) if (again[i].path == p) at = i;
        Saved out;
        CHECK(!again.empty() && !cd::load(bad, again, at, out, plain, err));
        CHECK(has(err, "checksum differs") && has(err, "(deleted)") && !index_has(again, p));
        gone_and_stays_gone(bad, p);
        // a truncated body
        spit(p, std::vector<uint8_t>(gold.begin(), gold.end() - 200));
        again.clear();
        cd::index_folder(bad, again);
        at = 0;
        for (size_t i = 0; i < again.size(); ++i) if (again[i].path == p) at = i;
        CHECK(!cd::load(bad, again, at, out, plain, err) && has(err, "(deleted)") && !index_has(again, p));
        gone_and_stays_gone(bad, p);
        // trailing bytes
        auto longer = gold;
        longer.push_back(0);
        spit(p, longer);
        again.clear();
        cd::index_folder(bad, again);
        at = 0;
        for (size_t i = 0; i < again.size(); ++i) if (again[i].path == p) at = i;
        CHECK(!cd::load(bad, again, at, out, plain, err) && has(err, "unexpected length") && !index_has(again, p));
        gone_and_stays_gone(bad, p);
        // a file that vanished between the index and the load
        spit(p, gold);
        again.clear();
        cd::index_folder(bad, again);
        at = 0;
        for (size_t i = 0; i < again.size(); ++i) if (again[i].path == p) at = i;
        fs::remove(p);
        CHECK(!cd::load(bad, again, at, out, plain, err) && has(err, "cannot open"));
        // the other model's file is refused by a load under this fingerprint
        spit(p, gold);
        DOpt theirs = bad;
        theirs.fingerprint = "fp-Z";
        again.clear();
        again.push_back(DEntry{p, Ckpt{}, {}, false, 0});
        CHECK(!cd::load(theirs, again, 0, out, plain, err) && has(err, "unreadable header") && !index_has(again, p));
        gone_and_stays_gone(bad, p);
    }
    // the file_identity of a path
    {
        CHECK(cd::file_identity("") == "-");
        const std::string a1 = cd::file_identity((g_tmp / "model" / "shard0.gguf").string());
        CHECK(has(a1, "shard0.gguf:") && a1 == cd::file_identity((g_tmp / "model" / "shard0.gguf").string()));
        spit(g_tmp / "model" / "shard0.gguf", bytes_of(99, 10));
        CHECK(cd::file_identity((g_tmp / "model" / "shard0.gguf").string()) != a1);
        const std::string folder_id = cd::file_identity((g_tmp / "model").string());
        CHECK(has(folder_id, "{") && has(folder_id, "dense0.gguf:") && has(folder_id, "big.gguf:"));
        CHECK(cd::file_identity((g_tmp / "model" / "no" / "such").string()).size() > 1);
    }
    // the Hash: chunked == whole, any lane boundary
    {
        const auto buf = bytes_of(77, 150);
        for (size_t len : {size_t(0), size_t(1), size_t(31), size_t(32), size_t(33), size_t(64), size_t(150)}) {
            cd::detail::Hash whole;
            whole.update(buf.data(), len);
            bool all = true;
            for (size_t cut = 0; cut <= len; cut += 7) {
                cd::detail::Hash h;
                h.update(buf.data(), cut);
                h.update(buf.data() + cut, len - cut);
                all = all && h.digest() == whole.digest();
            }
            CHECK(all);
        }
        cd::detail::Hash x, y;
        x.update(buf.data(), 40);
        y.update(buf.data(), 41);
        CHECK(x.digest() != y.digest());
    }
}

// ---- B3. conversation_state_b70 ----------------------------------------------------------------------------------------

struct Mock {
    int d2h = 0, h2d = 0, d2h_async = 0, h2d_async = 0, fences = 0, resets = 0, rings = 0;
    int calls = 0, fail_at = -1;      // the Nth copy (0-based, any kind) fails
    bool fence_ok = true;
    std::string error;
    struct Job { void* dst; const void* src; size_t n; };
    std::vector<Job> pending;
    cs::GpuTransferOps ops() {
        cs::GpuTransferOps o;
        auto sync_copy = [this](int& counter) {
            return [this, &counter](void* dst, const void* src, size_t n) {
                if (calls++ == fail_at) { error = "injected copy failure"; return false; }
                ++counter;
                std::memcpy(dst, src, n);
                return true;
            };
        };
        o.copy_d2h = sync_copy(d2h);
        o.copy_h2d = sync_copy(h2d);
        o.copy_d2h_async = [this](void* dst, const void* src, size_t n) {
            if (calls++ == fail_at) { error = "injected async failure"; return false; }
            ++d2h_async;
            pending.push_back({dst, src, n});   // the bytes move at the fence
            return true;
        };
        o.copy_h2d_async = o.copy_d2h_async;
        o.fence = [this]() {
            ++fences;
            for (const Job& j : pending) std::memcpy(j.dst, j.src, j.n);
            pending.clear();
            if (!fence_ok) error = "injected fence failure";
            return fence_ok;
        };
        o.last_error = [this]() { return error; };
        o.reset_stream_map = [this](const void*) { ++resets; };
        o.restore_ring = [this](const void*, int64_t, int64_t, int64_t) { ++rings; };
        return o;
    }
    int total() const { return d2h + h2d + d2h_async + h2d_async; }
    void reset() { *this = Mock{}; }
};

// a small model: 4 layers, every second a QSA layer; a virtual VRAM made of host arrays
struct Rig {
    cs::KvGeomDesc g;
    cs::StateLayoutDesc ss;
    cs::KvLayerDesc draft;
    std::deque<std::vector<uint8_t>> mem;
    int32_t ple_prev[2] = {-7, -7};
    uint8_t* alloc(size_t n, uint64_t seed) {
        mem.push_back(n ? bytes_of(seed, n) : std::vector<uint8_t>(1));
        return mem.back().data();
    }
    explicit Rig(int format) {   // 0 fp16, 1 int8, 2 q4_0, 3 k8v4
        g.key = {2560, 4, 2, 4, 2, 2, 3, 6, 4, 8, 2, 64, 4, 8, 4, 2, 16, 640};
        g.page_size = 4; g.idx_block = 4; g.ng_hist = 2; g.ng_hc_dim = 3;
        ss.max_cells = 64; ss.layer_lo = 0; ss.layer_hi = 0;
        ss.gdn_state = alloc(1024, 1);
        ss.ple_hist = alloc(64, 2);
        ss.ple_prev = ple_prev;
        ss.has_qsa_states = true;
        auto kv_of = [&](bool index, uint64_t seed) {
            cs::KvLayerDesc k;
            k.kv_int8 = format == 1; k.kv_q4 = format == 2; k.kv_hybrid = format == 3;
            k.max_cells = 64; k.n_pages = 16; k.n_slots = 16; k.idx_pooled_rows = index ? 20 : 0; k.host_present = true;
            std::array<uint64_t, 5> sizes{};
            std::string e;
            cs::kv_part_sizes(k, g, 64, index, sizes, e);
            for (size_t i = 0; i < 5; ++i) k.pools[i] = sizes[i] ? alloc((size_t) sizes[i], seed * 10 + i) : nullptr;
            return k;
        };
        for (int j = 0; j < 2; ++j) {
            cs::QsaLayerDesc l;
            l.kv = kv_of(true, 10 + (uint64_t) j);
            l.idx_tail = alloc(96, 30 + (uint64_t) j);
            l.idx_dead = alloc(32, 40 + (uint64_t) j);
            l.idx_pooled = alloc(20 * 8 * 4, 50 + (uint64_t) j);
            l.idx_block_pos = alloc(4, 60 + (uint64_t) j);
            ss.layers.push_back(l);
        }
        draft = kv_of(false, 90);
    }
    // overwrite every pool and state buffer with a pattern, to see what a restore writes
    void scramble(uint8_t value) {
        for (auto& v : mem) std::fill(v.begin(), v.end(), value);
    }
    std::vector<uint8_t> snapshot_of(const void* p, size_t n) const {
        return std::vector<uint8_t>(static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n);
    }
};

const char* const kFormatName[4] = {"fp16", "int8", "q4_0", "k8v4"};

void test_state_arithmetic() {
    size_t out = 123;
    CHECK(cs::checked_mul(out, {3, 4, 5}) && out == 60);
    CHECK(cs::checked_mul(out, {}) && out == 1);
    CHECK(cs::checked_mul(out, {0, UINT64_MAX}) && out == 0);
    CHECK(cs::checked_mul(out, {UINT64_MAX, 0}) && out == 0);
    out = 55;
    CHECK(!cs::checked_mul(out, {UINT64_MAX, 2}) && out == 55);          // untouched on overflow
    CHECK(!cs::checked_mul(out, {uint64_t(1) << 40, uint64_t(1) << 40}) && out == 55);
    CHECK(cs::checked_mul(out, {uint64_t(1) << 31, uint64_t(1) << 31}) && out == (size_t(1) << 62));
    CHECK(!cs::checked_mul(out, {uint64_t(1) << 32, uint64_t(1) << 32}));
    CHECK(cs::checked_mul(out, {SIZE_MAX, 1}) && out == SIZE_MAX);
    size_t total = 10;
    CHECK(cs::checked_add(total, 5) && total == 15);
    CHECK(cs::checked_add(total, 0) && total == 15);
    total = SIZE_MAX - 3;
    CHECK(cs::checked_add(total, 3) && total == SIZE_MAX);
    total = SIZE_MAX - 3;
    CHECK(!cs::checked_add(total, 4) && total == SIZE_MAX - 3);
    std::string e;
    CHECK(!cs::fail(e, "boom") && e == "conversation snapshot: boom");
}

void test_kv_layouts() {
    for (int format = 0; format < 4; ++format) {
        Rig rig(format);
        const cs::KvLayerDesc& st = rig.ss.layers[0].kv;
        const auto& g = rig.g;
        // expected bytes per cell and head, by the format's definition
        const size_t k_per = format == 2 ? 36 : format == 0 ? 128 : 64;
        const size_t v_per = format == 3 ? 36 : k_per;
        const size_t scale_per = (format == 1 || format == 3) ? 2 : 0;   // dim/64 * 2 bytes per cell and head
        for (int64_t upto : {int64_t(0), int64_t(1), int64_t(3), int64_t(4), int64_t(5), int64_t(11), int64_t(64)}) {
            std::array<uint64_t, 5> sizes{};
            std::string e;
            CHECK(cs::kv_part_sizes(st, g, upto, true, sizes, e));
            const size_t cells = (size_t) ((upto + 3) / 4 * 4);
            CHECK(sizes[0] == cells * 2 * k_per);
            CHECK(sizes[1] == cells * 2 * v_per);
            CHECK(sizes[2] == cells * 2 * scale_per);
            CHECK(sizes[3] == (format == 3 ? 0 : cells * 2 * scale_per));
            CHECK(sizes[4] == (upto > 0 ? (size_t) (upto / 4 + 1) * 8 * 4 : 0));
            std::array<uint64_t, 5> no_index{};
            CHECK(cs::kv_part_sizes(st, g, upto, false, no_index, e) && no_index[4] == 0 && no_index[0] == sizes[0]);
            size_t sum = 0;
            for (uint64_t s : sizes) sum += (size_t) s;
            CHECK(cs::kv_total_bytes(st, g, upto, true) == sum);
            cs::KvLayout l;
            CHECK(cs::kv_layout(st, g, upto, true, l, e) && l.format == format && l.cells == (int64_t) cells);
        }
        std::array<uint64_t, 5> sizes{};
        std::string e;
        CHECK(!cs::kv_part_sizes(st, g, 65, true, sizes, e) && has(e, "invalid K/V extent"));    // beyond max_cells
        CHECK(!cs::kv_part_sizes(st, g, -1, true, sizes, e));
        CHECK(!cs::kv_part_sizes(st, g, INT64_MAX, true, sizes, e));
        CHECK(cs::kv_total_bytes(st, g, 65, true) == 0 && cs::kv_total_bytes(st, g, 0, true) == 0);
        // a layer whose pages or slots cannot hold the extent is no layer
        cs::KvLayerDesc few_pages = st;
        few_pages.n_pages = 3;
        CHECK(cs::kv_total_bytes(few_pages, g, 64, true) == 0 && cs::kv_total_bytes(few_pages, g, 8, true) > 0);
        cs::KvLayerDesc streamed = st;
        streamed.kv_mode = 1;
        CHECK(cs::kv_total_bytes(streamed, g, 8, true) == 0);   // no streaming map
        streamed.stream_map_ok = true;
        CHECK(cs::kv_total_bytes(streamed, g, 8, true) > 0);
        streamed.host_present = false;
        CHECK(cs::kv_total_bytes(streamed, g, 8, true) == 0);
        cs::KvLayerDesc ring = st;
        ring.kv_mode = 2;
        CHECK(cs::kv_total_bytes(ring, g, 8, true) == 0);
        ring.ring_ok = true;
        if (format == 3) CHECK(cs::kv_total_bytes(ring, g, 8, true) == 0);   // K8V4 cannot be a ring
        else CHECK(cs::kv_total_bytes(ring, g, 8, true) > 0);
        // a bad geometry
        cs::KvGeomDesc bad = g;
        bad.page_size = 0;
        CHECK(!cs::kv_part_sizes(st, bad, 8, true, sizes, e) && has(e, "invalid K/V geometry"));
        bad = g;
        bad.key[11] = 48;   // head_dim not a multiple of 64 / 32
        if (format == 1 || format == 3 || format == 2) CHECK(!cs::kv_part_sizes(st, bad, 8, true, sizes, e));
        // overflow
        cs::KvLayerDesc huge = st;
        huge.max_cells = INT64_MAX / 4;
        cs::KvGeomDesc wide = g;
        wide.key[10] = INT64_MAX / 8;
        CHECK(!cs::kv_part_sizes(huge, wide, int64_t(1) << 40, true, sizes, e) && has(e, "overflow"));
    }
    // the K8V4 flags are exclusive; the rotated INT8 gets the +16 format
    Rig rig(1);
    cs::KvLayerDesc both = rig.ss.layers[0].kv;
    both.kv_hybrid = true;
    std::array<uint64_t, 5> sizes{};
    std::string e;
    CHECK(!cs::kv_part_sizes(both, rig.g, 8, true, sizes, e) && has(e, "hybrid"));
    cs::KvLayerDesc rot = rig.ss.layers[0].kv;
    rot.kv_rot = true;
    cs::KvLayout l;
    CHECK(cs::kv_layout(rot, rig.g, 8, true, l, e) && l.format == 17);
    Rig q4(2);
    cs::KvLayerDesc q4rot = q4.ss.layers[0].kv;
    q4rot.kv_rot = true;
    CHECK(cs::kv_layout(q4rot, q4.g, 8, true, l, e) && l.format == 2);   // always rotated: nothing to tell apart
    CHECK(rig.g.n_qsa_layers() == 2 && rig.g.n_gdn_layers() == 2 && rig.g.q4_bytes_per_head(64) == 36);
}

void test_kv_transfers() {
    for (int format = 0; format < 4; ++format) {
        Rig rig(format);
        Mock mock;
        const cs::GpuTransferOps ops = mock.ops();
        const cs::KvLayerDesc& st = rig.ss.layers[0].kv;
        std::string e;
        KvImg img;
        CHECK(cs::kv_save_image(img, st, rig.g, 10, true, ops, e));
        std::array<uint64_t, 5> sizes{};
        cs::kv_part_sizes(st, rig.g, 10, true, sizes, e);
        CHECK(img.format == format && img.cells == 12 && img.heads == 2 && img.head_dim == 64 && img.page_size == 4);
        CHECK(img.pooled_rows == 3 && img.idx_dim == 8);
        const std::array<const TBuf*, 5> parts = {&img.k, &img.v, &img.k_scale, &img.v_scale, &img.pooled};
        bool exact = true;
        for (size_t i = 0; i < 5; ++i)
            exact = exact && parts[i]->size() == sizes[i] &&
                    (sizes[i] == 0 || parts[i]->flat() == rig.snapshot_of(st.pools[i], (size_t) sizes[i]));
        CHECK(exact);
        CHECK(cs::kv_validate_image(img, st, rig.g, 10, true, e));
        CHECK(cs::kv_capture_estimate<KvImg>(st, rig.g, 10, true) >= (size_t) (sizes[0] + sizes[1]));
        size_t cap = 0;
        CHECK(cs::kv_capture_bytes(img, st, rig.g, 10, true, cap, e) && cap >= (size_t) (sizes[0] + sizes[1]));

        // restore into a scrambled device: the image's bytes land, the rest is untouched
        const auto saved_k = rig.snapshot_of(st.pools[0], (size_t) sizes[0]);
        rig.scramble(0xEE);
        mock.reset();
        const cs::GpuTransferOps ops2 = mock.ops();
        CHECK(cs::kv_restore_image(img, st, rig.g, 10, true, ops2, e));
        CHECK(mock.h2d >= 4 && mock.fences == 1 && mock.d2h == 0);
        bool landed = true;
        for (size_t i = 0; i < 5; ++i)
            landed = landed && (sizes[i] == 0 || parts[i]->flat() == rig.snapshot_of(st.pools[i], (size_t) sizes[i]));
        CHECK(landed);
        CHECK(rig.snapshot_of(st.pools[0], (size_t) sizes[0]) == saved_k);
        CHECK(static_cast<uint8_t*>(st.pools[0])[sizes[0]] == 0xEE);   // beyond the image: not written

        // a prefix of the captured image
        rig.scramble(0x11);
        mock.reset();
        const cs::GpuTransferOps ops3 = mock.ops();
        CHECK(cs::kv_restore_prefix_image(img, st, rig.g, 10, 5, true, ops3, e));
        std::array<uint64_t, 5> psizes{};
        cs::kv_part_sizes(st, rig.g, 5, true, psizes, e);
        bool prefix_ok = true;
        for (size_t i = 0; i < 5; ++i) {
            const auto got = rig.snapshot_of(st.pools[i], (size_t) psizes[i]);
            const auto want = parts[i]->flat();
            prefix_ok = prefix_ok && std::equal(got.begin(), got.end(), want.begin());
        }
        CHECK(prefix_ok && static_cast<uint8_t*>(st.pools[0])[psizes[0]] == 0x11);
        mock.reset();
        const cs::GpuTransferOps ops4 = mock.ops();
        CHECK(!cs::kv_restore_prefix_image(img, st, rig.g, 10, 11, true, ops4, e) && has(e, "beyond"));
        CHECK(!cs::kv_restore_prefix_image(img, st, rig.g, 10, -1, true, ops4, e));
        CHECK(mock.total() == 0 && mock.fences == 0);

        // a failed transfer part-way: false, the device's text in the error
        for (int at : {0, 2, 4}) {
            if (sizes[(size_t) std::min(at, 4)] == 0 && at == 4) continue;
            mock.reset();
            mock.fail_at = at;
            const cs::GpuTransferOps ops5 = mock.ops();
            CHECK(!cs::kv_restore_image(img, st, rig.g, 10, true, ops5, e) && has(e, "injected copy failure"));
        }
        mock.reset();
        mock.fence_ok = false;
        const cs::GpuTransferOps ops6 = mock.ops();
        CHECK(!cs::kv_restore_image(img, st, rig.g, 10, true, ops6, e) && has(e, "residency restore") && mock.fences == 1);

        // reuse of the retained prefix: only the tail is copied again
        KvImg reuse = img;
        for (size_t i = 0; i < 5; ++i)
            if (sizes[i]) static_cast<uint8_t*>(st.pools[i])[0] ^= 0x55;   // changes the unchanged region: must NOT be re-read
        mock.reset();
        const cs::GpuTransferOps ops7 = mock.ops();
        size_t reused = 0;
        CHECK(cs::kv_save_image(reuse, st, rig.g, 10, true, ops7, e, 8, &reused));
        CHECK(reused > 0 && reuse.k.flat()[0] == img.k.flat()[0]);     // the old byte stayed
        CHECK(!cs::kv_save_image(reuse, st, rig.g, 10, true, ops7, e, 11) && has(e, "unchanged prefix"));
        KvImg empty_image;
        CHECK(!cs::kv_save_image(empty_image, st, rig.g, 10, true, ops7, e, 8) && has(e, "unchanged prefix"));
        mock.reset();
        const cs::GpuTransferOps ops8 = mock.ops();
        KvImg again;
        CHECK(cs::kv_save_image(again, st, rig.g, 10, true, ops8, e, 0, nullptr));
        CHECK(!(again.k == img.k) || sizes[0] == 0);   // the first byte of the pools was changed above

        // validation: no device call, no write, and every mismatch refused
        mock.reset();
        KvImg wrong = img;
        wrong.k.resize(img.k.size() + 1);
        CHECK(!cs::kv_validate_image(wrong, st, rig.g, 10, true, e) && has(e, "invalid K/V payload size"));
        wrong = img; wrong.format ^= 1;
        CHECK(!cs::kv_validate_image(wrong, st, rig.g, 10, true, e) && has(e, "incompatible K/V geometry"));
        wrong = img; wrong.cells += 4;
        CHECK(!cs::kv_validate_image(wrong, st, rig.g, 10, true, e));
        wrong = img; wrong.heads = 3;
        CHECK(!cs::kv_validate_image(wrong, st, rig.g, 10, true, e));
        wrong = img; wrong.idx_dim = 9;
        CHECK(!cs::kv_validate_image(wrong, st, rig.g, 10, true, e));
        wrong = img; wrong.pooled.resize(wrong.pooled.size() - 1);
        CHECK(!cs::kv_validate_image(wrong, st, rig.g, 10, true, e));
        CHECK(!cs::kv_validate_image(img, st, rig.g, 14, true, e));   // another extent
        cs::KvLayerDesc no_target = st;
        no_target.pools[0] = nullptr;
        CHECK(!cs::kv_validate_image(img, no_target, rig.g, 10, true, e) && has(e, "missing target"));
        CHECK(mock.total() == 0 && mock.fences == 0);

        // a diagnostic read-back: the fingerprint is stable and a difference is found
        rig.scramble(0x22);
        mock.reset();
        const cs::GpuTransferOps ops9 = mock.ops();
        CHECK(cs::kv_restore_image(img, st, rig.g, 10, true, ops9, e));
        uint64_t fp1 = 0, fp2 = 0;
        CHECK(cs::kv_verify_image(img, st, rig.g, 10, true, ops9, fp1, e));
        CHECK(cs::kv_verify_image(img, st, rig.g, 10, true, ops9, fp2, e) && fp1 == fp2 && fp1 != 0);
        static_cast<uint8_t*>(st.pools[0])[3] ^= 1;
        CHECK(!cs::kv_verify_image(img, st, rig.g, 10, true, ops9, fp2, e) && has(e, "differ"));

        // a streamed source gives the same bytes
        static_cast<uint8_t*>(st.pools[0])[3] ^= 1;
        cs::KvSourceDesc src;
        CHECK(cs::make_kv_source(src, st, rig.g, 10, true, ops9, e));
        CHECK(src.format == format && src.cells == 12 && src.sizes[0] == sizes[0] && src.sizes[4] == sizes[4]);
        std::vector<uint8_t> chunk((size_t) sizes[0]);
        CHECK(src.read(0, 0, chunk.data(), chunk.size()) && chunk == img.k.flat());
        CHECK(src.read(0, 3, chunk.data(), 5) && std::equal(chunk.begin(), chunk.begin() + 5, img.k.flat().begin() + 3));
        CHECK(!src.read(0, 0, chunk.data(), (size_t) sizes[0] + 1) && has(src.error(), "out of range"));
        CHECK(!src.read(5, 0, chunk.data(), 1));
        CHECK(!cs::make_kv_source(src, st, rig.g, 65, true, ops9, e));
        if (format == 3) CHECK(st.kv_hybrid && sizes[1] != sizes[0]);   // K8V4: V is smaller than K
        (void) kFormatName;
    }
}

Ckpt checkpoint_at(Rig& rig, Mock& mock, size_t tokens, std::string& e, bool* ok = nullptr) {
    Ckpt c;
    for (size_t i = 0; i < tokens; ++i) c.ids.push_back((int32_t) (50 + i));
    const cs::GpuTransferOps ops = mock.ops();
    const bool good = cs::save_checkpoint(c, rig.ss, rig.g, ops, e);
    if (ok) *ok = good;
    return c;
}

void test_checkpoints() {
    Rig rig(1);
    Mock mock;
    std::string e;
    cs::StateSizes z;
    CHECK(cs::state_sizes(rig.g, z, e));
    // recurrence 4*2*4 + conv 6*2 = 44 floats a layer, 2 GDN layers; ple 2*3 floats; tail 3*8 floats; dead 8 floats
    CHECK(z.gdn == 2 * 44 * 4 && z.ple == 24 && z.tail == 96 && z.dead == 32 && z.block_pos == 4);
    cs::StateSizes zs;
    CHECK(cs::session_sizes(rig.g, rig.ss, zs, e) && zs.gdn == z.gdn);
    CHECK(cs::staged_bytes(rig.ss, rig.g) == z.gdn + z.ple + 2 * (96 + 32 + 4));
    cs::KvGeomDesc badg = rig.g;
    badg.key[3] = 0;
    CHECK(!cs::state_sizes(badg, z, e) && has(e, "invalid model geometry"));
    badg = rig.g; badg.key[7] = -1;
    CHECK(!cs::state_sizes(badg, z, e));
    badg = rig.g; badg.key[1] = 0;   // no layers is allowed
    CHECK(cs::state_sizes(badg, z, e) && z.gdn == 0);
    badg = rig.g; badg.idx_block = 0;
    CHECK(!cs::state_sizes(badg, z, e));
    badg = rig.g; badg.key[3] = INT64_MAX; badg.key[5] = INT64_MAX;
    CHECK(!cs::state_sizes(badg, z, e) && has(e, "overflow"));
    CHECK(cs::staged_bytes(rig.ss, badg) == 0);
    // a carve of the layers
    cs::StateLayoutDesc carved = rig.ss;
    carved.layer_hi = 4; carved.gdn_alloc = 1; carved.qsa_ord0 = 1; carved.qsa_alloc = 1;
    CHECK(cs::session_sizes(rig.g, carved, zs, e) && zs.gdn == 44 * 4 && cs::owned_qsa(carved, rig.g) == 1);
    carved.gdn_alloc = 3;
    CHECK(!cs::session_sizes(rig.g, carved, zs, e) && has(e, "carve"));

    // save: the device's bytes, in the layout the sizes say
    bool ok = false;
    const Ckpt c = checkpoint_at(rig, mock, 10, e, &ok);
    CHECK(ok);
    CHECK(c.gdn == rig.snapshot_of(rig.ss.gdn_state, 352) && c.ple == rig.snapshot_of(rig.ss.ple_hist, 24));
    CHECK(c.tails.size() == 192 && c.dead.size() == 64 && c.block_pos.size() == 8);
    CHECK(std::equal(c.tails.begin(), c.tails.begin() + 96, static_cast<uint8_t*>(rig.ss.layers[0].idx_tail)));
    CHECK(std::equal(c.tails.begin() + 96, c.tails.end(), static_cast<uint8_t*>(rig.ss.layers[1].idx_tail)));
    CHECK(std::equal(c.dead.begin() + 32, c.dead.end(), static_cast<uint8_t*>(rig.ss.layers[1].idx_dead)));
    CHECK(mock.d2h == 2 + 3 * 2 && mock.fences == 0);
    CHECK(cs::validate_checkpoint(c, rig.ss, rig.g, e));
    // targets that cannot hold the tokens
    Ckpt tooMany = c;
    tooMany.ids.resize(65);
    CHECK(!cs::validate_checkpoint(tooMany, rig.ss, rig.g, e) && has(e, "targets"));
    {
        bool fine = true;
        Mock m2;
        const Ckpt over = checkpoint_at(rig, m2, 65, e, &fine);
        CHECK(!fine && m2.total() == 0);
    }
    Ckpt wrongsize = c;
    wrongsize.gdn.pop_back();
    CHECK(!cs::validate_checkpoint(wrongsize, rig.ss, rig.g, e) && has(e, "payload"));
    Ckpt badimg = c;
    badimg.imgs = {{3, 1}, {3, 2}};
    CHECK(!cs::validate_checkpoint(badimg, rig.ss, rig.g, e));
    badimg.imgs = {{10, 1}};   // starts at the very end: not inside the tokens
    CHECK(!cs::validate_checkpoint(badimg, rig.ss, rig.g, e));
    badimg.imgs = {{0, 1}, {9, 2}};
    CHECK(cs::validate_checkpoint(badimg, rig.ss, rig.g, e));
    CHECK(cs::image_keys(std::vector<ImgKey>{}, 0) && !cs::image_keys(std::vector<ImgKey>{{-1, 0}}, 5));

    // stage + unstage: the same bytes as the synchronous save, one fence, and the bytes only after it
    {
        Mock m;
        const cs::GpuTransferOps ops = m.ops();
        std::vector<uint8_t> staging(cs::staged_bytes(rig.ss, rig.g), 0xCC);
        CHECK(cs::stage_checkpoint(staging.data(), rig.ss, rig.g, 10, ops, e));
        CHECK(m.fences == 1 && m.d2h_async == 2 + 3 * 2 && m.pending.empty());
        Ckpt u;
        u.ids = c.ids;
        CHECK(cs::unstage_checkpoint(u, staging.data(), rig.ss, rig.g, e));
        CHECK(same_ckpt(u, c, false));
        // a failed enqueue still closes the batch with its fence
        Mock bad;
        bad.fail_at = 3;
        const cs::GpuTransferOps bops = bad.ops();
        CHECK(!cs::stage_checkpoint(staging.data(), rig.ss, rig.g, 10, bops, e) && has(e, "stage") && bad.fences == 1);
        CHECK(bad.pending.empty());
        // a failed fence
        Mock nofence;
        nofence.fence_ok = false;
        const cs::GpuTransferOps nops = nofence.ops();
        CHECK(!cs::stage_checkpoint(staging.data(), rig.ss, rig.g, 10, nops, e) && has(e, "injected fence failure"));
        CHECK(nofence.fences == 1);
        // no staging, no targets
        Mock none;
        const cs::GpuTransferOps oo = none.ops();
        CHECK(!cs::stage_checkpoint(nullptr, rig.ss, rig.g, 10, oo, e) && has(e, "missing checkpoint staging") && none.total() == 0);
        CHECK(!cs::stage_checkpoint(staging.data(), rig.ss, rig.g, 65, oo, e) && none.total() == 0 && none.fences == 0);
        Ckpt n;
        CHECK(!cs::unstage_checkpoint(n, nullptr, rig.ss, rig.g, e));
        cs::GpuTransferOps no_fence_op = ops;
        no_fence_op.fence = nullptr;
        CHECK(!cs::stage_checkpoint(staging.data(), rig.ss, rig.g, 10, no_fence_op, e) && has(e, "no fence op"));
    }
    // restore: back to the device, the spare pooled row and the PLE window, one fence
    {
        rig.scramble(0x00);
        Mock m;
        const cs::GpuTransferOps ops = m.ops();
        CHECK(cs::restore_checkpoint(c, rig.ss, rig.g, ops, e));
        CHECK(m.fences == 1 && m.h2d == 2 + 4 * 2);
        CHECK(rig.snapshot_of(rig.ss.gdn_state, 352) == c.gdn && rig.snapshot_of(rig.ss.ple_hist, 24) == c.ple);
        CHECK(rig.snapshot_of(rig.ss.layers[1].idx_tail, 96) == std::vector<uint8_t>(c.tails.begin() + 96, c.tails.end()));
        // the pooled spare row of the block being filled (row 10/4 = 2) is the dead key
        const auto row = std::vector<uint8_t>(static_cast<uint8_t*>(rig.ss.layers[0].idx_pooled) + 2 * 32,
                                              static_cast<uint8_t*>(rig.ss.layers[0].idx_pooled) + 3 * 32);
        CHECK(row == std::vector<uint8_t>(c.dead.begin(), c.dead.begin() + 32));
        CHECK(rig.ple_prev[0] == 58 && rig.ple_prev[1] == 59);
        // invalid payloads write nothing at all
        Mock none;
        const cs::GpuTransferOps nops = none.ops();
        CHECK(!cs::restore_checkpoint(wrongsize, rig.ss, rig.g, nops, e) && none.total() == 0 && none.fences == 0);
        // a transfer that fails
        Mock fails;
        fails.fail_at = 5;
        const cs::GpuTransferOps fops = fails.ops();
        CHECK(!cs::restore_checkpoint(c, rig.ss, rig.g, fops, e) && has(e, "running-state copy") && fails.fences == 0);
    }
    // a missing target buffer
    {
        cs::StateLayoutDesc broken = rig.ss;
        broken.gdn_state = nullptr;
        CHECK(!cs::validate_checkpoint(c, broken, rig.g, e) && has(e, "targets"));
        broken = rig.ss;
        broken.layers[1].idx_dead = nullptr;
        CHECK(!cs::validate_checkpoint(c, broken, rig.g, e) && has(e, "indexer"));
        broken = rig.ss;
        broken.layers[0].kv.idx_pooled_rows = 2;   // too few pooled rows for 10 tokens
        CHECK(!cs::validate_checkpoint(c, broken, rig.g, e));
        broken = rig.ss;
        broken.has_qsa_states = false;
        CHECK(!cs::validate_checkpoint(c, broken, rig.g, e));
    }
    // copy_beating: whole copy, a beat per MiB slice
    {
        int beats = 0;
        cs::GpuTransferOps ops;
        ops.beat = [&] { ++beats; };
        std::vector<uint8_t> big(size_t(2) << 20, 7);
        const auto cp = cs::copy_beating(big, ops);
        CHECK(cp == big && beats == 2);
        beats = 0;
        CHECK(cs::copy_beating(std::vector<uint8_t>{}, ops).empty() && beats == 0);
        Ckpt withparts = c;
        withparts.stage_parts.push_back(c);
        withparts.pinned = true;
        withparts.used = 5;
        const Ckpt copy = cs::copy_checkpoint_beating(withparts, ops);
        CHECK(same_ckpt(copy, withparts, true) && copy.pinned && copy.stage_parts.size() == 1);
        std::vector<Ckpt> list = {c, withparts};
        CHECK(cs::copy_checkpoints_beating(list, ops).size() == 2);
    }
}

struct View {
    std::vector<int32_t> ids;
    std::vector<ImgKey> images;
    std::vector<Ckpt> checkpoints;
    bool cvec = true;
};
struct Reuse {
    std::vector<KvImg> kv;
    int64_t captured_tokens = 0, unchanged_tokens = 0;
};

void test_snapshots() {
    for (int format = 0; format < 4; ++format) {
        Rig rig(format);
        Mock mock;
        std::string e;
        // a conversation of 20 tokens with a checkpoint at 12 and a picture at token 3
        View view;
        for (int32_t i = 0; i < 20; ++i) view.ids.push_back(100 + i);
        view.images = {{3, 0xFEEDull}};
        bool ok = false;
        Ckpt cp = checkpoint_at(rig, mock, 12, e, &ok);
        for (size_t i = 0; i < 12; ++i) cp.ids[i] = view.ids[i];
        cp.imgs = {{3, 0xFEEDull}};
        cp.used = 4;
        view.checkpoints.push_back(cp);
        CHECK(ok && cs::view_validate(view, rig.ss, rig.g, e));
        CHECK(cs::live_valid(view, e) && cs::checkpoint_prefix(cp, view, e));
        // views that are not valid
        {
            View v = view;
            v.ids.clear();
            CHECK(!cs::live_valid(v, e) && has(e, "invalid live"));
            v = view; v.ids[4] = -1;
            CHECK(!cs::live_valid(v, e));
            v = view; v.checkpoints[0].ids[5] = 999;
            CHECK(!cs::checkpoint_prefix(v.checkpoints[0], v, e) && has(e, "not a live token prefix"));
            v = view; v.checkpoints[0].imgs[0].hash = 1;
            CHECK(!cs::checkpoint_prefix(v.checkpoints[0], v, e) && has(e, "image identity"));
            v = view; v.checkpoints[0].imgs.clear();
            CHECK(!cs::checkpoint_prefix(v.checkpoints[0], v, e) && has(e, "image identity"));
            v = view; v.checkpoints[0].stage_parts.push_back(Ckpt{});
            CHECK(!cs::view_validate(v, rig.ss, rig.g, e));
            v = view; v.ids.resize(65, 1);
            CHECK(!cs::view_validate(v, rig.ss, rig.g, e));
        }
        size_t estimate = 0;
        CHECK(cs::snapshot_bytes<KvImg>(view, rig.ss, rig.g, rig.draft, estimate, e) && estimate > 3 * 1000);
        Reuse none;
        size_t capture = 0;
        CHECK(cs::snapshot_capture_bytes(none, view, rig.ss, rig.g, rig.draft, capture, e) && capture == estimate);

        // capture
        Saved image;
        mock.reset();
        const cs::GpuTransferOps ops = mock.ops();
        size_t reused = 0;
        CHECK(cs::snapshot_save(image, view, rig.ss, rig.g, rig.draft, ops, e, Reuse{}, &reused));
        CHECK(mock.fences >= 1 && reused == 0 && image.kv.size() == 3 && image.checkpoints.size() == 1);
        CHECK(image.geometry == rig.g.key && image.live.ids == view.ids && image.cvec);
        CHECK(image.live.gdn == rig.snapshot_of(rig.ss.gdn_state, 352));
        CHECK(same_ckpt(image.checkpoints[0], cp, true));
        CHECK(cs::snapshot_validate(image, rig.ss, rig.g, rig.draft, e));
        // a capture that is refused leaves the caller's image alone
        {
            Saved keep = image;
            Mock bad;
            bad.fail_at = 4;
            const cs::GpuTransferOps bops = bad.ops();
            CHECK(!cs::snapshot_save(keep, view, rig.ss, rig.g, rig.draft, bops, e, Reuse{}, nullptr));
            CHECK(same_saved(keep, image, true));
            View v = view;
            v.ids.resize(70, 1);
            CHECK(!cs::snapshot_save(keep, v, rig.ss, rig.g, rig.draft, ops, e, Reuse{}, nullptr));
        }
        // a capture reusing the retained prefix
        {
            Reuse r;
            r.kv = image.kv;
            r.captured_tokens = 20;
            r.unchanged_tokens = 16;
            r.kv.reserve(8);
            Saved second;
            size_t reused2 = 0;
            mock.reset();
            const cs::GpuTransferOps ops2 = mock.ops();
            size_t cap2 = 0;
            CHECK(cs::snapshot_capture_bytes(r, view, rig.ss, rig.g, rig.draft, cap2, e));
            CHECK(cs::snapshot_save(second, view, rig.ss, rig.g, rig.draft, ops2, e, std::move(r), &reused2));
            CHECK(reused2 > 0 && same_saved(second, image, true));
            Reuse badr;
            badr.kv = image.kv;
            badr.captured_tokens = 20;
            badr.unchanged_tokens = 30;
            CHECK(!cs::snapshot_capture_bytes(badr, view, rig.ss, rig.g, rig.draft, cap2, e) && has(e, "retained K/V prefix"));
        }
        // streamed capture: the metadata plus one source per layer, the same bytes
        {
            Saved meta;
            std::vector<cs::KvSourceDesc> sources;
            mock.reset();
            const cs::GpuTransferOps ops3 = mock.ops();
            CHECK(cs::snapshot_sources(meta, sources, view, rig.ss, rig.g, rig.draft, ops3, e));
            CHECK(sources.size() == 3 && meta.kv.empty() && meta.live.ids == view.ids);
            CHECK(sources[0].sizes[0] == image.kv[0].k.size() && sources[2].sizes[4] == 0);
            std::vector<uint8_t> chunk(sources[1].sizes[1]);
            CHECK(sources[1].read(1, 0, chunk.data(), chunk.size()) && chunk == image.kv[1].v.flat());
            Mock bad;
            bad.fence_ok = false;
            const cs::GpuTransferOps bops = bad.ops();
            Saved meta2;
            std::vector<cs::KvSourceDesc> s2;
            CHECK(!cs::snapshot_sources(meta2, s2, view, rig.ss, rig.g, rig.draft, bops, e) && s2.empty());
        }

        // restore into a scrambled device
        const auto want_k0 = rig.snapshot_of(rig.ss.layers[0].kv.pools[0], image.kv[0].k.size());
        const auto want_draft = rig.snapshot_of(rig.draft.pools[0], image.kv[2].k.size());
        const auto want_gdn = rig.snapshot_of(rig.ss.gdn_state, 352);
        rig.scramble(0x00);
        mock.reset();
        const cs::GpuTransferOps ops4 = mock.ops();
        CHECK(cs::snapshot_restore(image, rig.ss, rig.g, rig.draft, ops4, e) == cs::Restore::restored);
        CHECK(rig.snapshot_of(rig.ss.layers[0].kv.pools[0], image.kv[0].k.size()) == want_k0);
        CHECK(rig.snapshot_of(rig.draft.pools[0], image.kv[2].k.size()) == want_draft);
        CHECK(rig.snapshot_of(rig.ss.gdn_state, 352) == want_gdn);
        CHECK(mock.fences >= 2 && mock.h2d > 0);
        // the prefix: K/V only, not the running state
        rig.scramble(0x00);
        mock.reset();
        const cs::GpuTransferOps ops5 = mock.ops();
        CHECK(cs::snapshot_restore_prefix(image, 12, rig.ss, rig.g, rig.draft, ops5, e) == cs::Restore::restored);
        CHECK(rig.snapshot_of(rig.ss.gdn_state, 8) == std::vector<uint8_t>(8, 0));   // the running state is the caller's
        std::array<uint64_t, 5> psizes{};
        cs::kv_part_sizes(rig.ss.layers[0].kv, rig.g, 12, true, psizes, e);
        CHECK(rig.snapshot_of(rig.ss.layers[0].kv.pools[0], (size_t) psizes[0]) ==
              std::vector<uint8_t>(want_k0.begin(), want_k0.begin() + (std::ptrdiff_t) psizes[0]));
        CHECK(cs::snapshot_restore_prefix(image, 0, rig.ss, rig.g, rig.draft, ops5, e) == cs::Restore::invalid);
        CHECK(cs::snapshot_restore_prefix(image, 21, rig.ss, rig.g, rig.draft, ops5, e) == cs::Restore::invalid &&
              has(e, "borrowed prefix"));

        // invalid images: refused before the first transfer, zero GPU calls
        auto expect_invalid = [&](Saved bad, const char* what) {
            Mock m;
            const cs::GpuTransferOps mo = m.ops();
            const cs::Restore r = cs::snapshot_restore(bad, rig.ss, rig.g, rig.draft, mo, e);
            ++g_checks;
            if (r != cs::Restore::invalid || m.total() != 0 || m.fences != 0) {
                ++g_fail;
                std::printf("FAIL %s:%d: %s (format %s): restore %d, %d copies, %d fences\n", __FILE__, __LINE__, what,
                            kFormatName[format], (int) r, m.total(), m.fences);
            }
            Mock p;
            const cs::GpuTransferOps po = p.ops();
            CHECK(cs::snapshot_restore_prefix(bad, 6, rig.ss, rig.g, rig.draft, po, e) == cs::Restore::invalid && p.total() == 0);
        };
        { Saved b = image; b.kv[0].k.resize(b.kv[0].k.size() + 1); expect_invalid(b, "K/V payload size"); }
        { Saved b = image; b.kv[2].v.resize(b.kv[2].v.size() - 1); expect_invalid(b, "draft payload size"); }
        { Saved b = image; b.kv.pop_back(); expect_invalid(b, "K/V layer count"); }
        { Saved b = image; b.kv.push_back(KvImg{}); expect_invalid(b, "K/V layer count (extra)"); }
        { Saved b = image; b.geometry[0] += 1; expect_invalid(b, "geometry"); }
        { Saved b = image; b.live.gdn.pop_back(); expect_invalid(b, "running state size"); }
        { Saved b = image; b.live.stage_parts.push_back(Ckpt{}); expect_invalid(b, "layer split"); }
        { Saved b = image; b.checkpoints[0].ids[3] += 1; expect_invalid(b, "checkpoint prefix"); }
        { Saved b = image; b.live.ids.resize(66, 0); expect_invalid(b, "too many tokens"); }
        { Saved b = image; b.kv[1].format ^= 3; expect_invalid(b, "K/V format"); }
        { Saved b = image; b.live.ids[0] = -5; expect_invalid(b, "negative token"); }
        { Saved b = image; b.live.imgs = {{9, 1}, {9, 2}}; expect_invalid(b, "image keys"); }
        // a transfer that fails: transfer_failed, with the text
        for (int at : {0, 1, 4, 9}) {
            Mock m;
            m.fail_at = at;
            const cs::GpuTransferOps mo = m.ops();
            CHECK(cs::snapshot_restore(image, rig.ss, rig.g, rig.draft, mo, e) == cs::Restore::transfer_failed);
            CHECK(has(e, "injected copy failure"));
        }
        {
            Mock m;
            m.fence_ok = false;
            const cs::GpuTransferOps mo = m.ops();
            CHECK(cs::snapshot_restore(image, rig.ss, rig.g, rig.draft, mo, e) == cs::Restore::transfer_failed && m.total() == 0);
        }

        // the limits a session file read is held to
        cs::ReadLimitsDesc limits;
        CHECK(cs::read_limits(limits, rig.ss, rig.g, rig.draft, 40, 3, e));
        CHECK(limits.max_tokens == 40 && limits.max_checkpoints == 3 && limits.max_kv_layers == 3 && limits.geometry == rig.g.key);
        CHECK(limits.max_state_bytes[0] == 352 && limits.max_state_bytes[1] == 24 && limits.max_state_bytes[2] == 192);
        {   // the part sizes at min(max_tokens, cells) = 40 tokens
            std::array<uint64_t, 5> at40{};
            CHECK(limits.max_kv_bytes.size() == 3 && cs::kv_part_sizes(rig.ss.layers[0].kv, rig.g, 40, true, at40, e) &&
                  limits.max_kv_bytes[0] == at40 && limits.max_kv_bytes[0][0] > image.kv[0].k.size());
        }
        CHECK(limits.max_kv_bytes[2][4] == 0);   // the draft keeps no indexer
        cs::ReadLimitsDesc big;
        CHECK(cs::read_limits(big, rig.ss, rig.g, rig.draft, 1000, 3, e) && big.max_tokens == 64);   // the session's cells
        cs::ReadLimitsDesc untouched;
        untouched.max_tokens = 77;
        cs::StateLayoutDesc nocells = rig.ss;
        nocells.max_cells = -1;
        CHECK(!cs::read_limits(untouched, nocells, rig.g, rig.draft, 10, 1, e) && untouched.max_tokens == 77);
        nocells = rig.ss;
        nocells.has_qsa_states = false;
        CHECK(!cs::read_limits(untouched, nocells, rig.g, rig.draft, 10, 1, e) && untouched.max_tokens == 77);
    }
}

// ---- B4. cli_options_b70 -----------------------------------------------------------------------------------------------

using Argv = std::vector<const char*>;
cli::ParseResult parse(const Argv& a, cli::Options& o, bool& have_tokens, bool& have_stride, const cli::ParseHooks& hooks = {}) {
    return cli::parse_cli_args((int) a.size(), a.data(), o, have_tokens, have_stride, hooks);
}
cli::ParseResult parse(const Argv& a, cli::Options& o) {
    bool t = false, s = false;
    return parse(a, o, t, s);
}

std::vector<std::string> g_hook_log;
bool hook_aux(const std::string& spec, std::string& err) {
    g_hook_log.push_back("aux:" + spec);
    if (spec == "bad") { err = "bad aux spec"; return false; }
    return true;
}
void hook_share(double share) { g_hook_log.push_back("cpu:" + std::to_string(share).substr(0, 4)); }

void test_cli() {
    using Status = cli::ParseResult::Status;
    // the production :8080 command line
    {
        const Argv a = {"strata", "--serve", "--pack", "D:/pack/iq3_s_abl", "--native", "D:/native", "--ple-gguf", "D:/ple.gguf",
                        "--expert-profile", "D:/profile.bin", "--expert-cache", "8811", "--pcie-frac", "0.00", "--prefill",
                        "auto", "--spec", "4", "--mtp", "D:/mtp.gguf", "--max-context", "262144", "--kv", "int8",
                        "--spec-min-p", "0.70", "--conversation-cache-mib", "3072", "--conversation-cache-min-free-mib",
                        "512", "--prompt-cache-tail", "--conversation-cache-park-gain", "2048", "--prompt-cache-spread",
                        "--conversation-cache-min-tokens", "8192", "--vision"};
        cli::Options o;
        bool have_tokens = false, have_stride = false;
        const auto r = parse(a, o, have_tokens, have_stride);
        CHECK(r.status == Status::ok && r.exit_code == 0 && r.error_message.empty() && !r.print_usage_on_error);
        CHECK(o.serve && o.vision && o.prompt_cache_tail && o.prompt_cache_spread);
        CHECK(o.pack == "D:/pack/iq3_s_abl" && o.native_preset == "D:/native" && o.ple_gguf == "D:/ple.gguf");
        CHECK(o.expert_profile == "D:/profile.bin" && o.mtp == "D:/mtp.gguf" && o.kv == "int8");
        CHECK(o.expert_cache == 8811 && o.pcie_frac == 0.0 && o.spec == 4 && o.max_context == 262144);
        CHECK(o.prefill_auto && o.prefill_chunk == 8192);
        CHECK(o.spec_min_p == 0.70);
        CHECK(o.conversation_cache_mib == 3072 && o.conversation_cache_min_free_mib == 512);
        CHECK(o.conversation_cache_park_gain == 2048 && o.conversation_cache_min_tokens == 8192);
        CHECK(!have_tokens && !have_stride && o.tokens.empty());
        CHECK(o.conversation_cache_slots == 4 && o.max_new == 16);   // untouched defaults
    }
    {   // defaults
        cli::Options o;
        CHECK(parse({"strata"}, o).status == Status::ok);
        CHECK(o.pack == "pack/full" && o.kv == "fp16" && o.max_context == 4096 && o.max_new == 16 && !o.serve && !o.vision);
        CHECK(o.conversation_cache_min_free_mib == 2560 && o.conversation_cache_mib == 0 && o.spec == 0);
        CHECK(o.pcie_frac < 0 && o.expert_cache == 0 && o.prefill_chunk == 0 && !o.prefill_auto);
    }
    // --help / -h
    {
        cli::Options o;
        auto r = parse({"strata", "--help"}, o);
        CHECK(r.status == Status::help && r.exit_code == 0 && r.error_message.empty());
        r = parse({"strata", "-h"}, o);
        CHECK(r.status == Status::help && r.exit_code == 0);
        r = parse({"strata", "--pack", "x", "--help", "--no-such-option"}, o);   // stops at --help
        CHECK(r.status == Status::help && r.exit_code == 0);
        r = parse({"strata", "--no-such-option", "--help"}, o);   // an error before it wins
        CHECK(r.status == Status::error && r.exit_code == 2);
    }
    // errors: exit code 2, message, no exit()
    {
        cli::Options o;
        auto r = parse({"strata", "--bogus"}, o);
        CHECK(r.status == Status::error && r.exit_code == 2 && r.error_message == "unknown argument: --bogus" && r.print_usage_on_error);
        r = parse({"strata", "--stream-experts"}, o);
        CHECK(r.status == Status::error && r.exit_code == 2 && has(r.error_message, "--mmap-experts") && !r.print_usage_on_error);
        for (const char* opt : {"--pack", "--max-context", "--kv", "--expert-cache", "--prefill", "--spec", "--mtp", "--pcie-frac",
                                "--tokens", "--ple-gguf", "--expert-profile", "--spec-min-p", "--conversation-cache-mib",
                                "--prefill-cpu-share", "--aux-cpus", "--pool-tasks", "--batch-cpu-split"}) {
            r = parse({"strata", opt}, o);
            CHECK(r.status == Status::error && r.exit_code == 2 && has(r.error_message, opt) && has(r.error_message, "needs a value"));
        }
        // the value belongs to the option before it
        r = parse({"strata", "--serve", "--pack"}, o);
        CHECK(r.status == Status::error && has(r.error_message, "--pack needs a value"));
    }
    // --tokens: once; a list of non-negative ids
    {
        cli::Options o;
        bool have_tokens = false, have_stride = false;
        auto r = parse({"strata", "--tokens", "1,2,3"}, o, have_tokens, have_stride);
        CHECK(r.status == Status::ok && have_tokens && (o.tokens == std::vector<int64_t>{1, 2, 3}));
        cli::Options p;
        have_tokens = false;
        r = parse({"strata", "--tokens", "1 2", "--tokens", "3"}, p, have_tokens, have_stride);
        CHECK(r.status == Status::error && r.exit_code == 2 && r.error_message == "supply one token input only");
        cli::Options q;
        have_tokens = false;
        r = parse({"strata", "--tokens", "1,x"}, q, have_tokens, have_stride);
        CHECK(r.status == Status::error && r.exit_code == 2 && !r.error_message.empty() && !have_tokens);
        have_tokens = false;
        r = parse({"strata", "--tokens", "-4"}, q, have_tokens, have_stride);
        CHECK(r.status == Status::error);
        // a token file, then a second source of tokens
        const fs::path tf = g_tmp / "tokens.txt";
        spit(tf, std::vector<uint8_t>{'5', ' ', '6', '\n', '7'});
        const std::string tfs = tf.string();
        cli::Options f;
        have_tokens = false;
        r = parse({"strata", "--tokens-file", tfs.c_str()}, f, have_tokens, have_stride);
        CHECK(r.status == Status::ok && have_tokens && (f.tokens == std::vector<int64_t>{5, 6, 7}));
        r = parse({"strata", "--tokens-file", tfs.c_str(), "--tokens", "1"}, f, have_tokens, have_stride);
        CHECK(r.status == Status::error && r.error_message == "supply one token input only");
        cli::Options m;
        have_tokens = false;
        const std::string missing = (g_tmp / "missing_tokens.txt").string();
        r = parse({"strata", "--tokens-file", missing.c_str()}, m, have_tokens, have_stride);
        CHECK(r.status == Status::error && r.error_message == "cannot open token file");
        const fs::path badf = g_tmp / "badtokens.txt";
        spit(badf, std::vector<uint8_t>{'1', 0, '2'});
        const std::string badfs = badf.string();
        r = parse({"strata", "--tokens-file", badfs.c_str()}, m, have_tokens, have_stride);
        CHECK(r.status == Status::error && has(r.error_message, "malformed token file"));
    }
    // values out of range
    {
        cli::Options o;
        for (const char* v : {"-1", "12x", "", " 5", "99999999999999999999", "9223372036854775807"}) {
            auto r = parse({"strata", "--conversation-cache-mib", v}, o);
            CHECK(r.status == Status::error && r.exit_code == 2 && has(r.error_message, "--conversation-cache-mib needs a nonnegative integer"));
        }
        auto r = parse({"strata", "--conversation-cache-slots", "2147483648"}, o);
        CHECK(r.status == Status::error);
        r = parse({"strata", "--conversation-cache-slots", "2147483647"}, o);
        CHECK(r.status == Status::ok && o.conversation_cache_slots == INT32_MAX);
        r = parse({"strata", "--conversation-cache-park-gain", "-5"}, o);
        CHECK(r.status == Status::error);
        r = parse({"strata", "--conversation-cache-min-tokens", "0"}, o);
        CHECK(r.status == Status::ok && o.conversation_cache_min_tokens == 0);
        r = parse({"strata", "--conversation-save-hours", "24", "--conversation-save-mib", "100", "--memory-limit-mib", "65536",
                   "--session-min-free-mib", "1024", "--conversation-save-checkpoints", "3"}, o);
        CHECK(r.status == Status::ok && o.conversation_save_hours == 24 && o.conversation_save_mib == 100 &&
              o.memory_limit_mib == 65536 && o.session_min_free_mib == 1024 && o.conversation_save_checkpoints == 3);
        r = parse({"strata", "--memory-limit-mib", "9223372036854775807"}, o);
        CHECK(r.status == Status::error);
        r = parse({"strata", "--pool-tasks", "4096"}, o);
        CHECK(r.status == Status::ok && o.pool_tasks == 4096);
        for (const char* v : {"4097", "-1", "abc", "5x", ""}) {
            r = parse({"strata", "--pool-tasks", v}, o);
            CHECK(r.status == Status::error && r.exit_code == 2 && has(r.error_message, "--pool-tasks"));
        }
        r = parse({"strata", "--pool-tasks", "0"}, o);
        CHECK(r.status == Status::ok && o.pool_tasks == 0);
        r = parse({"strata", "--batch-cpu-split", "4"}, o);
        CHECK(r.status == Status::error && has(r.error_message, "--batch-cpu-split"));
        r = parse({"strata", "--batch-cpu-split", "0,2"}, o);
        CHECK(r.status == Status::error);
        r = parse({"strata", "--batch-cpu-split", "3,5"}, o);
        CHECK(r.status == Status::ok && o.batch_cpu_split[0] == 3 && o.batch_cpu_split[1] == 5);
        r = parse({"strata", "--resident-budget-gib", "0"}, o);
        CHECK(r.status == Status::error && has(r.error_message, "positive number of GiB"));
        r = parse({"strata", "--resident-budget-gib", "12.5"}, o);
        CHECK(r.status == Status::ok && o.resident_gib == 12.5 && o.resident_pin && o.mmap_experts);
    }
    // the last one wins
    {
        cli::Options o;
        auto r = parse({"strata", "--max-new", "5", "--max-new", "9", "--kv", "fp16", "--kv", "q4_0", "--spec", "2", "--spec", "6",
                        "--conversation-cache-mib", "100", "--conversation-cache-mib", "200"}, o);
        CHECK(r.status == Status::ok && o.max_new == 9 && o.kv == "q4_0" && o.spec == 6 && o.conversation_cache_mib == 200);
        r = parse({"strata", "--prefill", "4096"}, o);
        CHECK(r.status == Status::ok && !o.prefill_auto && o.prefill_chunk == 4096);
        r = parse({"strata", "--prefill", "4096", "--prefill", "auto"}, o);
        CHECK(o.prefill_auto && o.prefill_chunk == 8192);
        r = parse({"strata", "--prefill", "auto", "--prefill", "2048"}, o);
        CHECK(!o.prefill_auto && o.prefill_chunk == 2048);
        r = parse({"strata", "--expert-cache", "auto"}, o);
        CHECK(r.status == Status::ok && o.expert_cache == -1);
        r = parse({"strata", "--expert-cache", "auto", "--expert-cache", "100"}, o);
        CHECK(o.expert_cache == 100);
        r = parse({"strata", "--coupled-draft", "--no-coupled-draft"}, o);
        CHECK(!o.coupled_draft);
        r = parse({"strata", "--no-coupled-draft", "--coupled-draft"}, o);
        CHECK(o.coupled_draft);
        r = parse({"strata", "--batch-mtp", "--no-batch-mtp"}, o);
        CHECK(o.batch_mtp == 0);
        r = parse({"strata", "--prompt-cache", "-3"}, o);
        CHECK(r.status == Status::ok && o.prompt_cache == 0);
        r = parse({"strata", "--prompt-cache-every", "-3", "--prompt-cache-root", "7"}, o);
        CHECK(o.prompt_cache_every == 0 && o.prompt_cache_root == 7);
        r = parse({"strata", "--batch", "3", "--slots", "5"}, o);
        CHECK(o.batch == 5);
        r = parse({"strata", "--batch-groups", "auto"}, o);
        CHECK(o.batch_groups_set && o.batch_groups_auto);
        r = parse({"strata", "--adapt-every", "0"}, o);
        CHECK(o.adapt_every == 0 && o.adapt_every_given);
    }
    // the hooks run where the original calls did, in the argument order
    {
        cli::ParseHooks hooks;
        hooks.validate_aux_cpus = &hook_aux;
        hooks.set_prefill_cpu_share = &hook_share;
        g_hook_log.clear();
        cli::Options o;
        bool t = false, s = false;
        auto r = parse({"strata", "--prefill-cpu-share", "0.5", "--aux-cpus", "1-2", "--prefill-cpu-share", "auto", "--serve"}, o, t, s, hooks);
        CHECK(r.status == Status::ok && o.aux_cpus == "1-2" && o.serve);
        CHECK((g_hook_log == std::vector<std::string>{"cpu:0.50", "aux:1-2", "cpu:-1.0"}));
        g_hook_log.clear();
        cli::Options p;
        r = parse({"strata", "--aux-cpus", "bad", "--prefill-cpu-share", "1"}, p, t, s, hooks);   // the error stops the loop
        CHECK(r.status == Status::error && r.exit_code == 2 && r.error_message == "architec generate: bad aux spec");
        CHECK((g_hook_log == std::vector<std::string>{"aux:bad"}));
        g_hook_log.clear();
        r = parse({"strata", "--aux-cpus"}, p, t, s, hooks);   // no value: the hook is not called
        CHECK(r.status == Status::error && has(r.error_message, "--aux-cpus needs a value") && g_hook_log.empty());
        r = parse({"strata", "--prefill-cpu-share"}, p, t, s, hooks);
        CHECK(r.status == Status::error && g_hook_log.empty());
        // no hooks given: both options are accepted as they are
        g_hook_log.clear();
        cli::Options plain;
        r = parse({"strata", "--aux-cpus", "bad", "--prefill-cpu-share", "0.3"}, plain);
        CHECK(r.status == Status::ok && plain.aux_cpus == "bad" && g_hook_log.empty());
    }
    // the early scan, before any GPU is touched
    {
        auto early = [](const Argv& a) { return cli::scan_early_args((int) a.size(), a.data()); };
        CHECK(early({"strata"}).action == cli::EarlyAction::none);
        CHECK(early({"strata", "--version"}).action == cli::EarlyAction::version);
        CHECK(early({"strata", "-V"}).action == cli::EarlyAction::version);
        CHECK(early({"strata", "--serve", "--version"}).action == cli::EarlyAction::version);
        CHECK(early({"strata", "--serve", "--pack", "--version"}).action == cli::EarlyAction::none);   // not among the first two
        auto r = early({"strata", "--version", "--gpu", "0000:03:00.0"});
        CHECK(r.action == cli::EarlyAction::version && !r.has_gpu_pci);   // returns before --gpu is looked at
        r = early({"strata", "--gpu", "0000:03:00.0", "--gpu", "other"});
        CHECK(r.action == cli::EarlyAction::none && r.has_gpu_pci && r.gpu_pci == "0000:03:00.0");
        r = early({"strata", "--serve", "--gpu"});
        CHECK(!r.has_gpu_pci && r.gpu_pci.empty());
        r = early({"strata", "--hw-bench", "--pack", "P1", "--native", "N1", "--pack", "P2"});
        CHECK(r.action == cli::EarlyAction::hw_bench && r.bench_pack == "P2" && r.bench_native == "N1");
        r = early({"strata", "--pack", "P", "--kernel-bench"});
        CHECK(r.action == cli::EarlyAction::kernel_bench && r.bench_pack == "P");
        r = early({"strata", "--gpu", "G", "--hw-bench", "--native", "N"});
        CHECK(r.action == cli::EarlyAction::hw_bench && r.has_gpu_pci && r.gpu_pci == "G" && r.bench_native == "N");
        r = early({"strata", "--kernel-bench", "--hw-bench"});
        CHECK(r.action == cli::EarlyAction::kernel_bench);   // the first one
        char a0[] = "strata", a1[] = "-V";
        char* mutable_argv[] = {a0, a1};
        CHECK(cli::scan_early_args(2, mutable_argv).action == cli::EarlyAction::version);
        CHECK(cli::scan_early_args(0, static_cast<const char* const*>(nullptr)).action == cli::EarlyAction::none);
    }
    // the help text, byte for byte the original's: at least the options a user needs are in it
    {
        std::FILE* f = std::tmpfile();
        CHECK(f != nullptr);
        if (f != nullptr) {
            cli::print_usage(f);
            const long n = std::ftell(f);
            std::rewind(f);
            std::string text((size_t) std::max(0L, n), '\0');
            const size_t got = std::fread(text.data(), 1, text.size(), f);
            std::fclose(f);
            CHECK(got == text.size() && n > 1000);
            CHECK(has(text, "--pack") && has(text, "--serve") && has(text, "--conversation-cache-mib") && has(text, "--expert-cache"));
        }
    }
    // parse_i64_list: the token list's grammar
    {
        std::vector<int64_t> v;
        std::string e;
        CHECK(cli::parse_i64_list("7,8 9\t10", v, e) && (v == std::vector<int64_t>{7, 8, 9, 10}));
        v.clear();
        CHECK(!cli::parse_i64_list("7,,8x", v, e));
    }
    CHECK(cli::kMaxPoolTasks == 4096);
    set_env("STRATA_SPEC_COUPLED", nullptr);
    CHECK(!cli::coupled_draft_env_default());
    set_env("STRATA_SPEC_COUPLED", "1");
    CHECK(cli::coupled_draft_env_default());
    {
        cli::Options o;   // the environment sets the start value of --coupled-draft
        CHECK(parse({"strata"}, o).status == Status::ok);
    }
    set_env("STRATA_SPEC_COUPLED", "0");
    CHECK(!cli::coupled_draft_env_default());
    set_env("STRATA_SPEC_COUPLED", nullptr);
}

}  // namespace

int main() {
    g_tmp = fs::temp_directory_path() / ("p72_runtime_test_" + cd::detail::hex(cf::detail::random64()));
    std::error_code ec;
    fs::create_directories(g_tmp, ec);
    if (ec) {
        std::printf("cannot create %s\n", g_tmp.string().c_str());
        return 1;
    }
    const auto t0 = std::chrono::steady_clock::now();
    test_startup_policy();
    test_hasher();
    test_identity();
    test_config_fingerprint();
    test_save_arithmetic();
    test_session_file();
    test_model_fingerprint();
    test_disk();
    test_state_arithmetic();
    test_kv_layouts();
    test_kv_transfers();
    test_checkpoints();
    test_snapshots();
    test_cli();
    fs::remove_all(g_tmp, ec);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("p72_runtime_test: %d checks, %d failed, %.2f s\n", g_checks, g_fail, s);
    return g_fail == 0 ? 0 : 1;
}
