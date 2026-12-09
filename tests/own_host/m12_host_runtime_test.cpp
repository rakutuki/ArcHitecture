// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Phase 12 Track A3 + D1: host unit tests for the MIT CPU foundation and the `generate` helpers.  CPU only, no GPU, no
// strata/ link: every engine type is replaced by a small fake.
//   own/kernels/hadamard_cpu_b70.hpp       FWHT, sign tables, hadamard.txt parser
//   own/weights/expert_layout_b70.hpp      CPUID probes, native_experts.txt / hadamard.txt layout reader
//   own/runtime/cpu_pool_b70.hpp           claim protocol, park / publish / waits, row split, placement
//   own/runtime/generate_helpers_b70.hpp   drivers, policies, diagnostics (Ops-injected)
// Build (from the repo root, icx or MSVC, C++20):  icx /std:c++20 /EHsc /Iown tests/m12_host_runtime_test.cpp
#include "kernels/hadamard_cpu_b70.hpp"
#include "weights/expert_layout_b70.hpp"
#include "runtime/cpu_pool_b70.hpp"
#include "runtime/generate_helpers_b70.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
namespace hb = archi_own::hadamard_b70;
namespace xl = archi_own::expert_layout_b70;
namespace cp = archi_own::cpu_pool_b70;
namespace gh = archi_own::generate_helpers_b70;
namespace kvb = archi_own::kv_grow_b70;

static int g_pass = 0;
static int g_fail = 0;
static int g_cases = 0;

#define CHECK(cond) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); } \
} while (0)

#define CASE(name) do { ++g_cases; std::printf("[case] %s\n", #name); name(); } while (0)

static void set_env_var(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v && *v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

static bool has(const std::string& s, const char* sub) { return s.find(sub) != std::string::npos; }

static void write_file(const fs::path& p, const std::string& text) {
    std::ofstream out(p, std::ios::binary);
    out << text;
}

static std::string slurp(std::FILE* f) {
    std::fflush(f);
    std::rewind(f);
    std::string s;
    char buf[512];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
    return s;
}

static fs::path g_dir;   // scratch directory of this run

// ====================================================================================================== hadamard
static std::vector<float> ramp(int n, float a, float b) {
    std::vector<float> v((size_t) n);
    uint32_t s = 12345u;
    for (int i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        v[(size_t) i] = a + b * (float) ((s >> 8) & 0xffff) / 65535.0f;
    }
    return v;
}

static void test_hadamard_involution() {
    for (int block : {16, 64, 256}) {
        const std::vector<float> x0 = ramp(block, -1.0f, 2.0f);
        std::vector<float> x = x0;
        hb::rotate(x.data(), block, block, nullptr);
        hb::rotate(x.data(), block, block, nullptr);
        float worst = 0;
        for (int i = 0; i < block; ++i) worst = std::max(worst, std::fabs(x[(size_t) i] - x0[(size_t) i]));
        CHECK(worst < 1e-4f);   // H is orthonormal and symmetric: H(H(x)) = x
    }
}

static void test_hadamard_norm_and_matrix() {
    for (int block : {16, 64, 256}) {
        const std::vector<float> x0 = ramp(block, -1.0f, 2.0f);
        std::vector<float> y = x0;
        hb::rotate(y.data(), block, block, nullptr);
        double n0 = 0, n1 = 0;
        for (int i = 0; i < block; ++i) { n0 += (double) x0[(size_t) i] * x0[(size_t) i]; n1 += (double) y[(size_t) i] * y[(size_t) i]; }
        CHECK(std::fabs(n0 - n1) < 1e-3 * n0);   // orthogonal: the norm is kept
        // the dense matrix: entry (r, c) = (-1)^popcount(r & c) / sqrt(block)
        double worst = 0;
        for (int r = 0; r < block; ++r) {
            double acc = 0;
            for (int c = 0; c < block; ++c) {
                const int pc = __builtin_popcount((unsigned) (r & c));
                acc += ((pc & 1) ? -1.0 : 1.0) * x0[(size_t) c];
            }
            acc /= std::sqrt((double) block);
            worst = std::max(worst, std::fabs(acc - y[(size_t) r]));
        }
        CHECK(worst < 1e-4);
    }
}

static void test_hadamard_known_values() {
    float a[2] = {1.0f, 0.0f};
    hb::rotate(a, 2, 2, nullptr);
    CHECK(std::fabs(a[0] - 0.70710678f) < 1e-6f && std::fabs(a[1] - 0.70710678f) < 1e-6f);
    float b[4] = {1, 0, 0, 0};
    hb::rotate(b, 4, 4, nullptr);
    CHECK(b[0] == 0.5f && b[1] == 0.5f && b[2] == 0.5f && b[3] == 0.5f);
    float c[4] = {1, 1, 1, 1};
    hb::rotate(c, 4, 4, nullptr);
    CHECK(c[0] == 2.0f && c[1] == 0.0f && c[2] == 0.0f && c[3] == 0.0f);
    // block 1 would be the identity: nothing moves, scale is 1
    float d[3] = {1, 2, 3};
    hb::rotate(d, 3, 1, nullptr);
    CHECK(d[0] == 1.0f && d[1] == 2.0f && d[2] == 3.0f);
    // n = 0: nothing to do
    hb::rotate(nullptr, 0, 4, nullptr);
    CHECK(true);
}

static void test_hadamard_multiblock_and_signs() {
    const int block = 16, n = 64;
    const std::vector<float> x0 = ramp(n, -2.0f, 4.0f);
    // every block is rotated on its own
    std::vector<float> all = x0;
    hb::rotate(all.data(), n, block, nullptr);
    bool same = true;
    for (int b = 0; b < n / block; ++b) {
        std::vector<float> one(x0.begin() + b * block, x0.begin() + (b + 1) * block);
        hb::rotate(one.data(), block, block, nullptr);
        for (int i = 0; i < block; ++i) same = same && one[(size_t) i] == all[(size_t) (b * block + i)];
    }
    CHECK(same);
    // y = H (s * x); then x = s * H(y)
    std::vector<float> s((size_t) n);
    for (int i = 0; i < n; ++i) s[(size_t) i] = (i * 7 % 5 < 2) ? -1.0f : 1.0f;
    std::vector<float> y = x0;
    hb::rotate(y.data(), n, block, s.data());
    std::vector<float> manual = x0;
    for (int i = 0; i < n; ++i) manual[(size_t) i] *= s[(size_t) i];
    hb::rotate(manual.data(), n, block, nullptr);
    CHECK(manual == y);   // the same operations in the same order: bitwise
    hb::rotate(y.data(), n, block, nullptr);
    float worst = 0;
    for (int i = 0; i < n; ++i) worst = std::max(worst, std::fabs(y[(size_t) i] * s[(size_t) i] - x0[(size_t) i]));
    CHECK(worst < 1e-4f);
}

static std::string hadamard_good() {
    return "# strata hadamard v1 test\n"
           "block 4\n"
           "signs 8 1 -1 1 1 -1 -1 1 1\n"
           "signs 4 -1 -1 1 1\n"
           "layer 0 1 1 1\n"
           "layer 1 0 0 1\n";
}

static bool parse_text(const std::string& text, int64_t n_layers, hb::HadamardSpecB70& h, std::string& err, const char* name = "h.txt") {
    const fs::path p = g_dir / name;
    write_file(p, text);
    return hb::parse(p.string(), n_layers, h, err);
}

static void test_hadamard_parse_ok() {
    hb::HadamardSpecB70 h;
    std::string err;
    CHECK(parse_text(hadamard_good(), 3, h, err));
    CHECK(h.block == 4);
    CHECK(h.roles.size() == 3 && h.roles[0] == 7 && h.roles[1] == 4 && h.roles[2] == 0);
    CHECK(h.any() && h.gu(0) && h.down(0) && !h.gu(1) && h.down(1) && !h.gu(2) && !h.down(2));
    CHECK(h.signs.size() == 2 && h.signs.at(8).size() == 8 && h.signs.at(8)[1] == -1.0f && h.signs.at(4)[3] == 1.0f);
    CHECK(hb::signs_of(h, 8) == h.signs.at(8).data());
    CHECK(hb::signs_of(h, 16) == nullptr);   // no vector for the width: identity signs
    // no signs line at all is legal (identity signs); a layer line may be absent (role 0)
    hb::HadamardSpecB70 g;
    CHECK(parse_text("# strata hadamard v1\nblock 2\n", 1, g, err) && g.signs.empty() && g.roles[0] == 0 && !g.gu(0));
    // v1.2.0: canonical "# architec hadamard v1" is read the same; an unknown version is refused in both spellings
    hb::HadamardSpecB70 a;
    CHECK(parse_text("# architec hadamard v1\nblock 2\n", 1, a, err) && a.block == 2 && a.signs.empty() && a.roles[0] == 0);
    hb::HadamardSpecB70 a2;
    CHECK(parse_text("# architec hadamard v1 test\nblock 4\nlayer 0 1 1 1\n", 1, a2, err) && a2.block == 4 && a2.gu(0) && a2.down(0));
    hb::HadamardSpecB70 a3;
    CHECK(!parse_text("# architec hadamard v2\nblock 4\n", 1, a3, err) && has(err, "unknown hadamard.txt version"));
    // a default spec has no folded experts
    hb::HadamardSpecB70 none;
    CHECK(!none.any() && !none.gu(0) && !none.down(0));
}

static void test_hadamard_parse_errors() {
    hb::HadamardSpecB70 h;
    std::string err;
    CHECK(!hb::parse((g_dir / "missing_hadamard.txt").string(), 1, h, err) && has(err, "cannot read"));
    CHECK(!parse_text("block 4\n", 1, h, err) && has(err, "no version header"));
    CHECK(!parse_text("# strata hadamard v1\n", 1, h, err) && has(err, "no version header or no block"));
    CHECK(!parse_text("# strata hadamard v2\nblock 4\n", 1, h, err) && has(err, "unknown hadamard.txt version"));
    CHECK(!parse_text("# strata hadamard v1\nblock 3\n", 1, h, err) && has(err, "bad or repeated block"));
    CHECK(!parse_text("# strata hadamard v1\nblock 1\n", 1, h, err) && has(err, "bad or repeated block"));
    CHECK(!parse_text("# strata hadamard v1\nblock 8192\n", 1, h, err) && has(err, "bad or repeated block"));
    CHECK(!parse_text("# strata hadamard v1\nblock 4\nblock 4\n", 1, h, err) && has(err, "bad or repeated block"));
    CHECK(!parse_text("# strata hadamard v1\nblock x\n", 1, h, err) && has(err, "bad or repeated block"));
    CHECK(!parse_text("# strata hadamard v1\nblock 4\nsigns 6 1 1 1 1 1 1\n", 1, h, err) && has(err, "not whole blocks"));
    CHECK(!parse_text("# strata hadamard v1\nblock 4\nsigns 4 1 1 2 1\n", 1, h, err) && has(err, "must be +1 or -1"));
    CHECK(!parse_text("# strata hadamard v1\nblock 4\nsigns 4 1 1 1\n", 1, h, err) && has(err, "must be +1 or -1"));
    CHECK(!parse_text("# strata hadamard v1\nblock 4\nsigns 4 1 1 1 1 1\n", 1, h, err) && has(err, "longer than its width"));
    CHECK(!parse_text("# strata hadamard v1\nblock 4\nsigns 4 1 1 1 1\nsigns 4 1 1 1 1\n", 1, h, err) && has(err, "bad or repeated signs"));
    CHECK(!parse_text("# strata hadamard v1\nblock 4\nsigns 0\n", 1, h, err) && has(err, "bad or repeated signs"));
    CHECK(!parse_text("# strata hadamard v1\nblock 4\nlayer 0 1 0 0\n", 1, h, err) && has(err, "folds only one of gate/up"));
    CHECK(!parse_text("# strata hadamard v1\nblock 4\nlayer 1 1 1 1\n", 1, h, err) && has(err, "bad or repeated layer"));
    CHECK(!parse_text("# strata hadamard v1\nblock 4\nlayer -1 1 1 1\n", 1, h, err) && has(err, "bad or repeated layer"));
    CHECK(!parse_text("# strata hadamard v1\nblock 4\nlayer 0 2 2 0\n", 1, h, err) && has(err, "bad or repeated layer"));
    CHECK(!parse_text("# strata hadamard v1\nblock 4\nlayer 0 1 1 1\nlayer 0 1 1 1\n", 1, h, err) && has(err, "bad or repeated layer"));
    CHECK(!parse_text("# strata hadamard v1\nblock 4\nlayer 0 1 1\n", 1, h, err) && has(err, "bad or repeated layer"));
    CHECK(!parse_text("# strata hadamard v1\nblock 4\nrotate 1\n", 1, h, err) && has(err, "unknown line"));
}

// ====================================================================================================== expert layout
struct FakeFmt {
    int gu_type = -1, d_type = -1;
    int64_t n_embd = 0, n_ff = 0;
    size_t bytes = 0;
    int had_block = 0;
    bool had_gu = false, had_d = false;
    const float* gu_signs = nullptr;
    const float* d_signs = nullptr;
};
struct FakeLayout {
    bool native = false;
    int64_t n_layers = 0, n_expert = 512;
    std::vector<FakeFmt> fmt;
    std::vector<uint64_t> offset, bytes, gguf_off;
    std::vector<std::string> gguf_file;
    int version = 0;
    uint64_t max_blob = 111;
    uint64_t total = 0;
};
static hb::HadamardSpecB70 g_had;   // the fake process-wide spec
struct LayoutOpsF {
    static inline int fmt_calls = 0;
    static bool native_fmt(int gt, int dt, int64_t h, int64_t ff, FakeFmt& f, std::string& err) {
        ++fmt_calls;
        if (gt > 50 || dt > 50) { err = "ggml-cpu has no dot product for type " + std::to_string(gt > 50 ? gt : dt); return false; }
        f.gu_type = gt;
        f.d_type = dt;
        f.n_embd = h;
        f.n_ff = ff;
        f.bytes = (size_t) ((gt + dt) * 100);
        return true;
    }
    static bool hadamard_install(bool have, const std::string& path, int64_t n_layers, std::string& err) {
        hb::HadamardSpecB70 h;
        if (have && !hb::parse(path, n_layers, h, err)) return false;
        g_had = std::move(h);
        return true;
    }
    static bool had_any() { return g_had.any(); }
    static int had_block() { return g_had.block; }
    static bool had_gu(int64_t l) { return g_had.gu(l); }
    static bool had_down(int64_t l) { return g_had.down(l); }
    static bool had_has_signs() { return !g_had.signs.empty(); }
    static const float* had_signs(int w) { return hb::signs_of(g_had, w); }
};

static fs::path new_pack(const char* name, const std::string& native, const char* had = nullptr) {
    const fs::path d = g_dir / name;
    fs::create_directories(d);
    if (!native.empty()) write_file(d / "native_experts.txt", native);
    if (had) write_file(d / "hadamard.txt", had);
    return d;
}
static bool load_layout(const fs::path& dir, int64_t n_layers, int64_t n_expert, FakeLayout& out, std::string& err, bool enabled = true) {
    return xl::load_native_layout<FakeLayout, FakeFmt, LayoutOpsF>(dir.string(), n_layers, n_expert, 8, 4, 1000, enabled, out, err);
}

static void test_layout_canonical() {
    const fs::path d = new_pack("canon", "");   // no native_experts.txt
    FakeLayout L;
    std::string err;
    g_had.block = 9;   // must be reset by a canonical pack
    CHECK(load_layout(d, 3, 6, L, err));
    CHECK(!L.native && L.total == 3ull * 6 * 1000 && L.n_layers == 3 && L.n_expert == 6 && L.fmt.empty());
    CHECK(!g_had.any());
    // a native-less engine still reads a canonical pack
    FakeLayout M;
    CHECK(load_layout(d, 3, 6, M, err, false) && M.total == L.total);
}

static void test_layout_native_v3() {
    // layer 0: types 1/2 -> 300 B; layer 1: 2/2 -> 400 B; the header says 4 experts (the caller passed 8)
    const fs::path d = new_pack("v3", "# strata native experts v3 (n_expert 4)\n0 1 2 0 300\n1 2 2 1200 400\n");
    FakeLayout L;
    std::string err;
    CHECK(load_layout(d, 2, 8, L, err));
    CHECK(L.native && L.version == 3 && L.n_expert == 4);
    CHECK(L.offset[0] == 0 && L.offset[1] == 1200 && L.bytes[0] == 300 && L.bytes[1] == 400);
    CHECK(L.total == 1200 + 1600 && L.max_blob == 400);
    CHECK(L.fmt[0].gu_type == 1 && L.fmt[1].d_type == 2 && L.fmt[0].n_embd == 8 && L.fmt[0].n_ff == 4);
    CHECK(L.gguf_off.empty() && L.gguf_file.empty() && !g_had.any());
    CHECK(L.fmt[0].had_block == 0 && !L.fmt[0].had_gu);
    // comments and blank lines anywhere; no header: the caller's expert count, version 0
    const fs::path e = new_pack("nohdr", "\n# a comment\n0 1 1 0 200\n\n1 1 1 800 200\n");
    FakeLayout M;
    CHECK(load_layout(e, 2, 4, M, err) && M.version == 0 && M.n_expert == 4 && M.total == 1600);
}

static void test_layout_versions() {
    FakeLayout L;
    std::string err;
    const char* body = "0 1 1 0 200\n";
    CHECK(load_layout(new_pack("v2", std::string("# strata native experts v2\n") + body), 1, 1, L, err) && L.version == 2);
    CHECK(load_layout(new_pack("v4", std::string("# strata native experts v4\n") + body), 1, 1, L, err) && L.version == 4);
    CHECK(load_layout(new_pack("xs1", std::string("# xestrata native experts xs1\n") + body), 1, 1, L, err) && L.version == 4);
    CHECK(!load_layout(new_pack("v6", std::string("# strata native experts v6\n") + body), 1, 1, L, err) && has(err, "v6"));
    CHECK(!load_layout(new_pack("xs3", std::string("# xestrata native experts xs3\n") + body), 1, 1, L, err) && has(err, "xs3"));
    // xs2 / v5 need a hadamard.txt
    CHECK(!load_layout(new_pack("xs2_nohad", std::string("# xestrata native experts xs2\n") + body), 1, 1, L, err) && has(err, "hadamard.txt is missing"));
    CHECK(!load_layout(new_pack("v5_nohad", std::string("# strata native experts v5\n") + body), 1, 1, L, err) && has(err, "hadamard.txt is missing"));
    CHECK(!load_layout(new_pack("v3_had", std::string("# strata native experts v3\n") + body, "# strata hadamard v1\nblock 4\n"), 1, 1, L, err) &&
          has(err, "the pack is inconsistent"));
    // v1.2.0: the canonical "# architec native experts vN" header reads exactly like the legacy "# strata" one
    CHECK(load_layout(new_pack("a_v2", std::string("# architec native experts v2\n") + body), 1, 1, L, err) && L.version == 2);
    CHECK(load_layout(new_pack("a_v3", std::string("# architec native experts v3 (n_expert 1)\n") + body), 1, 1, L, err) && L.version == 3);
    CHECK(load_layout(new_pack("a_v4", std::string("# architec native experts v4\n") + body), 1, 1, L, err) && L.version == 4);
    CHECK(!load_layout(new_pack("a_v6", std::string("# architec native experts v6\n") + body), 1, 1, L, err) && has(err, "v6"));
    CHECK(!load_layout(new_pack("a_v5_nohad", std::string("# architec native experts v5\n") + body), 1, 1, L, err) &&
          has(err, "hadamard.txt is missing"));
    CHECK(!load_layout(new_pack("a_v3_had", std::string("# architec native experts v3\n") + body, "# architec hadamard v1\nblock 4\n"), 1, 1, L, err) &&
          has(err, "the pack is inconsistent"));
    // v5 / xs1 / xs2 with a hadamard.txt in either spelling, in every header combination
    {
        const std::string row2 = "0 1 1 0 200\n1 1 1 800 200\n";
        const std::string had_body = "block 4\nsigns 8 1 -1 1 1 -1 -1 1 1\nsigns 4 -1 -1 1 1\nlayer 0 1 1 1\nlayer 1 0 0 1\n";
        const char* heads[] = {"# architec native experts v5\n", "# strata native experts v5\n", "# xestrata native experts xs2\n"};
        const char* hads[] = {"# architec hadamard v1\n", "# strata hadamard v1\n"};
        int n = 0;
        for (const char* h : heads)
            for (const char* hd : hads) {
                FakeLayout M;
                std::string e2;
                const std::string pack_name = "had_combo" + std::to_string(n++);
                const std::string had_text = std::string(hd) + had_body;
                CHECK(load_layout(new_pack(pack_name.c_str(), std::string(h) + row2, had_text.c_str()), 2, 4, M, e2));
                CHECK(M.version == 5 && g_had.block == 4);
            }
        FakeLayout X;
        std::string e3;
        CHECK(load_layout(new_pack("a_xs1", std::string("# xestrata native experts xs1\n") + body), 1, 1, X, e3) && X.version == 4);
    }
}

static void test_layout_errors() {
    FakeLayout L;
    std::string err;
    CHECK(!load_layout(new_pack("e_malformed", "0 1 2\n"), 1, 1, L, err) && has(err, "malformed line"));
    CHECK(!load_layout(new_pack("e_layer", "5 1 2 0 300\n"), 2, 1, L, err) && has(err, "malformed line"));
    CHECK(!load_layout(new_pack("e_neg", "-1 1 2 0 300\n"), 2, 1, L, err) && has(err, "malformed line"));
    CHECK(!load_layout(new_pack("e_type", "0 99 2 0 300\n"), 1, 1, L, err) && has(err, "no dot product for type 99"));
    CHECK(!load_layout(new_pack("e_blob", "0 1 2 0 301\n"), 1, 1, L, err) && has(err, "blob is 301 B but its formats make 300"));
    CHECK(!load_layout(new_pack("e_gap", "0 1 2 0 300\n1 2 2 999 400\n"), 2, 1, L, err) && has(err, "layer 1 is missing or not contiguous"));
    CHECK(!load_layout(new_pack("e_missing", "0 1 2 0 300\n"), 2, 1, L, err) && has(err, "layer 1 is missing or not contiguous"));
    CHECK(!load_layout(new_pack("e_nonative", "0 1 2 0 300\n"), 1, 1, L, err, false) && has(err, "without ARCHI_NATIVE_EXPERTS"));
    // a failed load leaves the output as it was
    FakeLayout keep;
    keep.total = 77;
    CHECK(!load_layout(new_pack("e_keep", "0 1 2 0 999\n"), 1, 1, keep, err) && keep.total == 77);
}

static void test_layout_gguf_columns() {
    FakeLayout L;
    std::string err;
    // v2 lines: GGUF offsets; one shard name for the layer
    CHECK(load_layout(new_pack("g1", "# strata native experts v3\n0 1 2 0 300 111 222 333 a.gguf\n"), 1, 1, L, err));
    CHECK(L.gguf_off.size() == 3 && L.gguf_off[0] == 111 && L.gguf_off[1] == 222 && L.gguf_off[2] == 333);
    CHECK(L.gguf_file.size() == 3 && L.gguf_file[0] == "a.gguf" && L.gguf_file[1] == "a.gguf" && L.gguf_file[2] == "a.gguf");
    // gate,up,down with an empty field for the --native shard
    CHECK(load_layout(new_pack("g2", "0 1 2 0 300 1 2 3 a.gguf,,c.gguf\n"), 1, 1, L, err));
    CHECK(L.gguf_file[0] == "a.gguf" && L.gguf_file[1].empty() && L.gguf_file[2] == "c.gguf");
    // three names, "-" for the --native shard
    CHECK(load_layout(new_pack("g3", "0 1 2 0 300 1 2 3 - b.gguf c.gguf\n"), 1, 1, L, err));
    CHECK(L.gguf_file[0].empty() && L.gguf_file[1] == "b.gguf" && L.gguf_file[2] == "c.gguf");
    // offsets without a shard column
    CHECK(load_layout(new_pack("g4", "0 1 2 0 300 1 2 3\n"), 1, 1, L, err) && L.gguf_off.size() == 3 && L.gguf_file.empty());
    // two names are neither one nor three
    CHECK(!load_layout(new_pack("g5", "0 1 2 0 300 1 2 3 a.gguf b.gguf\n"), 1, 1, L, err) && has(err, "the shard column"));
    // split_shards directly
    std::vector<std::string> f{"x"};
    CHECK(xl::split_shards(f) && f.size() == 3 && f[2] == "x");
    f = {"a,b"};
    CHECK(!xl::split_shards(f) && f.size() == 2);
    f = {};
    CHECK(xl::split_shards(f) && f.empty());
    f = {"-", "-", "z"};
    CHECK(xl::split_shards(f) && f[0].empty() && f[1].empty() && f[2] == "z");
}

static void test_layout_hadamard() {
    const std::string hx = "# xestrata native experts xs2\n0 1 1 0 200\n1 1 1 800 200\n";
    FakeLayout L;
    std::string err;
    const std::string had = "# strata hadamard v1\nblock 4\nsigns 8 1 -1 1 1 -1 -1 1 1\nsigns 4 -1 -1 1 1\nlayer 0 1 1 1\nlayer 1 0 0 1\n";
    CHECK(load_layout(new_pack("h_ok", hx, had.c_str()), 2, 4, L, err));
    CHECK(L.version == 5 && g_had.block == 4);
    CHECK(L.fmt[0].had_block == 4 && L.fmt[0].had_gu && L.fmt[0].had_d);
    CHECK(L.fmt[1].had_block == 4 && !L.fmt[1].had_gu && L.fmt[1].had_d);
    CHECK(L.fmt[0].gu_signs == hb::signs_of(g_had, 8) && L.fmt[0].gu_signs != nullptr);
    CHECK(L.fmt[0].d_signs == hb::signs_of(g_had, 4) && L.fmt[1].gu_signs == nullptr);
    // the block must divide the widths (n_embd 8, n_ff 4)
    CHECK(!load_layout(new_pack("h_div", hx, "# strata hadamard v1\nblock 16\nlayer 0 1 1 0\n"), 2, 4, L, err) && has(err, "does not divide layer 0"));
    CHECK(!load_layout(new_pack("h_div_d", hx, "# strata hadamard v1\nblock 8\nlayer 1 0 0 1\n"), 2, 4, L, err) && has(err, "does not divide layer 1"));
    // a sign table exists but not for a folded width
    CHECK(!load_layout(new_pack("h_nosign", hx, "# strata hadamard v1\nblock 4\nsigns 8 1 1 1 1 1 1 1 1\nlayer 0 1 1 1\n"), 2, 4, L, err) &&
          has(err, "no sign vector for layer 0"));
    // identity signs (no table at all) are fine
    CHECK(load_layout(new_pack("h_ident", hx, "# strata hadamard v1\nblock 4\nlayer 0 1 1 1\n"), 2, 4, L, err) && L.fmt[0].gu_signs == nullptr && L.fmt[0].had_gu);
    // a bad hadamard.txt fails the load
    CHECK(!load_layout(new_pack("h_bad", hx, "garbage\n"), 2, 4, L, err));
    // Q2_0 (type 42) rows cannot be rotated
    CHECK(!load_layout(new_pack("h_q2", "# xestrata native experts xs2\n0 42 1 0 4300\n", "# strata hadamard v1\nblock 4\nlayer 0 1 1 0\n"), 1, 4, L, err) &&
          has(err, "Q2_0"));
    // a pack without folded layers resets the spec
    CHECK(load_layout(new_pack("h_none", "# strata native experts v3\n0 1 1 0 200\n"), 1, 4, L, err) && !g_had.any());
}

static void test_cpuid_probes() {
    const bool a2 = xl::avx2_ok(), a512 = xl::avx512_ok();
    CHECK(a2 == xl::avx2_ok() && a512 == xl::avx512_ok());   // cached
    const xl::Avx512Bits b = xl::avx512_bits();
    CHECK(!a512 || b.usable());                              // the OS-checked answer implies the feature bits
    CHECK(!a512 || a2);
    const std::string name = xl::cpu_name();
    CHECK(!name.empty() && name.front() != ' ' && name.back() != ' ');
    const int g = xl::iq256_gather_setting();
    CHECK(g >= -1 && g <= 1);
    const bool vnni = xl::avxvnni_ok(true);
    CHECK(!vnni || a2);
    CHECK(!xl::avxvnni_ok(false));
    CHECK(!xl::gather_fast_here(false));
    const bool fast = xl::gather_fast(vnni);
    CHECK(!fast || vnni);
    char buf[160];
    xl::Avx512Bits none;
    CHECK(has(xl::missing_text(none, buf, sizeof buf), "missing AVX512F AVX512BW AVX512VL AVX512-VNNI AVX512-VBMI"));
    xl::Avx512Bits most{true, true, true, false, true};
    const std::string t = xl::missing_text(most, buf, sizeof buf);
    CHECK(has(t, "AVX512-VNNI") && !has(t, "AVX512F") && !has(t, "VBMI"));
    xl::Avx512Bits all{true, true, true, true, true};
    CHECK(std::string(xl::missing_text(all, buf, sizeof buf)) == "ok" && all.usable() && !none.usable());
}

// ====================================================================================================== cpu pool
struct StallF {
    static inline int hooks = 0;
    static void release_gpu_waits(std::FILE*) {}
    static void run_stall_hook() { ++hooks; }
};

static void test_pool_head_and_claim() {
    CHECK(cp::pack_head(5, 3, 0) == ((5ull << 32) | (3ull << 16)));
    const uint64_t h = cp::pack_head(7, 9, 4);
    CHECK(cp::head_epoch(h) == 7 && cp::head_jobs(h) == 9 && cp::head_next(h) == 4);
    std::atomic<uint64_t> head{cp::pack_head(5, 3, 0)};
    CHECK(cp::claim(head, 4) == -1);     // not the batch this thread woke for
    CHECK(cp::claim(head, 6) == -1);
    CHECK(cp::claim(head, 5) == 0 && cp::claim(head, 5) == 1 && cp::claim(head, 5) == 2);
    CHECK(cp::claim(head, 5) == -1);     // exhausted
    CHECK(cp::head_next(head.load()) == 3);
    std::atomic<uint64_t> empty{cp::pack_head(1, 0, 0)};
    CHECK(cp::claim(empty, 1) == -1);    // a zero-job batch
    // the largest batch the 16-bit fields hold
    std::atomic<uint64_t> big{cp::pack_head(2, 0xffff, 0xfffe)};
    CHECK(cp::claim(big, 2) == 0xfffe && cp::claim(big, 2) == -1);
}

static void test_pool_claim_contended() {
    const int n = 20000, threads = 8;
    std::atomic<uint64_t> head{cp::pack_head(3, (uint32_t) n, 0)};
    std::atomic<uint32_t> done{0};
    std::vector<std::atomic<int>> seen((size_t) n);
    for (auto& s : seen) s.store(0);
    std::atomic<int32_t> hstate{0};
    std::atomic<int64_t> hms{0};
    std::atomic<int64_t> sum{0};
    std::vector<std::thread> th;
    for (int t = 0; t < threads; ++t)
        th.emplace_back([&] {
            cp::drain_jobs(head, done, 3, nullptr, hstate, hms, [&](uint32_t i) { seen[i].fetch_add(1); sum.fetch_add((int64_t) i); });
        });
    for (auto& t : th) t.join();
    bool once = true;
    for (auto& s : seen) once = once && s.load() == 1;
    CHECK(once);                                  // every job exactly once
    CHECK(done.load() == (uint32_t) n);
    CHECK(sum.load() == (int64_t) n * (n - 1) / 2);   // the sum matches the serial one
    // a late worker (an older epoch) claims nothing
    uint32_t extra = 0;
    cp::drain_jobs(head, done, 2, nullptr, hstate, hms, [&](uint32_t) { ++extra; });
    CHECK(extra == 0 && done.load() == (uint32_t) n);
    // zero jobs
    std::atomic<uint64_t> h0{cp::pack_head(1, 0, 0)};
    std::atomic<uint32_t> d0{0};
    cp::drain_jobs(h0, d0, 1, nullptr, hstate, hms, [&](uint32_t) { ++extra; });
    CHECK(extra == 0 && d0.load() == 0);
    // a worker's state word follows the job it runs; the host's goes to hstate
    std::atomic<uint64_t> h2{cp::pack_head(1, 3, 0)};
    std::atomic<uint32_t> d2{0};
    std::atomic<int32_t> w{-1};
    std::vector<int32_t> states;
    cp::drain_jobs(h2, d2, 1, &w, hstate, hms, [&](uint32_t i) { states.push_back(w.load()); CHECK((int) i == w.load()); });
    CHECK(states == std::vector<int32_t>({0, 1, 2}) && w.load() == 2 && d2.load() == 3);
    std::atomic<uint64_t> h3{cp::pack_head(1, 2, 0)};
    std::atomic<uint32_t> d3{0};
    cp::drain_jobs(h3, d3, 1, nullptr, hstate, hms, [&](uint32_t) {});
    CHECK(hstate.load() == 1 && hms.load() > 0);
}

static void test_pool_row_split() {
    int64_t g0 = 0, g1 = 0;
    cp::split_range(10, 0, 3, g0, g1);
    CHECK(g0 == 0 && g1 == 3);
    cp::split_range(10, 1, 3, g0, g1);
    CHECK(g0 == 3 && g1 == 6);
    cp::split_range(10, 2, 3, g0, g1);
    CHECK(g0 == 6 && g1 == 10);
    for (const int per : {1, 3, 4, 7, 640}) {
        for (const int64_t experts : {1, 2, 5}) {
            for (const int tasks : {1, 2, 3, 7, 24}) {
                const int64_t rows = experts * per;
                std::vector<int> hit((size_t) rows, 0);
                bool bounded = true;
                for (int i = 0; i < tasks; ++i)
                    cp::for_each_row_span(rows, (uint32_t) i, tasks, per, [&](int e, int r0, int r1) {
                        bounded = bounded && e >= 0 && e < experts && r0 >= 0 && r1 > r0 && r1 <= per;   // never across an expert
                        for (int r = r0; r < r1; ++r) ++hit[(size_t) ((int64_t) e * per + r)];
                    });
                bool exact = true;
                for (int v : hit) exact = exact && v == 1;
                CHECK(bounded && exact);   // every row of the phase exactly once
            }
        }
    }
    // zero rows: no span
    int calls = 0;
    cp::for_each_row_span(0, 0, 4, 8, [&](int, int, int) { ++calls; });
    CHECK(calls == 0);
    CHECK(cp::phase_tasks(0, 1000, 5, true) == 18 && cp::phase_tasks(0, 1000, 5, false) == 15);
    CHECK(cp::phase_tasks(8, 1000, 5, true) == 8 && cp::phase_tasks(4096, 100, 5, true) == 100);   // capped by the rows
    CHECK(cp::split_parts(6, 2) == 9 && cp::split_parts(6, 32) == 1 && cp::split_parts(1, 100) == 1);
    CHECK(cp::choose_workers(3, false, 16, 8) == 3 && cp::choose_workers(0, false, 16, 8) == 8 &&
          cp::choose_workers(0, false, 4, 8) == 4 && cp::choose_workers(0, true, 40, 8) == 40 && cp::choose_workers(0, false, 0, 8) == 1);
    CHECK(cp::worker_cap(0) == 32 && cp::worker_cap(3.5) == 2 && cp::worker_cap(1.0) == 1 && cp::worker_cap(0.5) == 1 && cp::worker_cap(-0.5) == 32 &&
          cp::worker_cap(100.0) == 32 && cp::worker_cap(2.0) == 1);
}

static void test_pool_begin_batch_publish() {
    std::atomic<uint32_t> done{9}, epoch{4}, sleepers{0};
    std::atomic<uint64_t> head{0};
    std::mutex mu;
    std::condition_variable cv;
    int published = 0;
    const uint32_t e = cp::begin_batch<StallF>(done, epoch, head, 17, [&] { ++published; cp::publish(epoch, sleepers, mu, cv); });
    CHECK(e == 5 && epoch.load() == 5 && published == 1 && done.load() == 0);
    CHECK(head.load() == cp::pack_head(5, 17, 0));
    const uint32_t e0 = cp::begin_batch<StallF>(done, epoch, head, 0, [&] { cp::publish(epoch, sleepers, mu, cv); });
    CHECK(e0 == 6 && head.load() == cp::pack_head(6, 0, 0));    // an empty batch is legal
    CHECK(cp::begin_batch<StallF>(done, epoch, head, 0xffff, [&] { cp::publish(epoch, sleepers, mu, cv); }) == 7);
    // publish wakes a sleeper
    std::atomic<bool> woke{false};
    std::thread sleeper([&] {
        std::unique_lock<std::mutex> lk(mu);
        sleepers.fetch_add(1);
        const uint32_t seen = epoch.load();
        cv.wait(lk, [&] { return epoch.load() != seen; });
        sleepers.fetch_sub(1);
        woke = true;
    });
    while (sleepers.load() == 0) std::this_thread::yield();
    cp::publish(epoch, sleepers, mu, cv);
    sleeper.join();
    CHECK(woke.load() && sleepers.load() == 0);
}

// A pool made of cpu_pool_b70's pieces only (the engine's ExpertPool does the same with its own members).
class MiniPool {
public:
    explicit MiniPool(int n, std::chrono::microseconds spin = std::chrono::microseconds(200))
        : n_(n), spin_(spin), wstate_(new std::atomic<int32_t>[(size_t) n]) {
        for (int i = 0; i < n_; ++i) wstate_[(size_t) i].store(kParked);
        for (int i = 0; i < n_; ++i) threads_.emplace_back([this, i] { worker(i); });
    }
    ~MiniPool() {
        stop_.store(true, std::memory_order_release);
        cp::publish(epoch_, sleepers_, mu_, cv_);
        for (auto& t : threads_) t.join();
    }
    void run(int n, const std::function<void(uint32_t)>& job) {
        cp::wait_parked<StallF>(parked_, n_, hstate_, hstate_ms_, kWaitParked, "before a batch", std::chrono::seconds(60));
        job_ = &job;
        const uint32_t e = cp::begin_batch<StallF>(done_, epoch_, head_, n, [this] { cp::publish(epoch_, sleepers_, mu_, cv_); });
        cp::drain_jobs(head_, done_, e, nullptr, hstate_, hstate_ms_, [&](uint32_t i) { job(i); });
        cp::wait_done<StallF>(done_, parked_, n_, n, hstate_, hstate_ms_, kWaitDone, std::chrono::seconds(60));
        cp::wait_parked<StallF>(parked_, n_, hstate_, hstate_ms_, kWaitParked, "after a batch", std::chrono::seconds(60));
        hstate_.store(kIdle);
    }
    uint32_t sleepers() const { return sleepers_.load(); }
    uint32_t parked() const { return parked_.load(); }
    uint32_t done() const { return done_.load(); }
    void diag(std::FILE* f) const {
        cp::diag_text(f, epoch_.load(), head_.load(), done_.load(), parked_.load(), n_, sleepers_.load(), 0, wstate_.get(),
                      hstate_.load(), hstate_ms_.load(), {kParked, kSleeping, kBetween, kIdle, kWaitParked, kWaitDone});
    }
    static constexpr int32_t kParked = -1, kSleeping = -2, kBetween = -3, kIdle = -10, kWaitParked = -11, kWaitDone = -12;

private:
    void worker(int id) {
        uint32_t seen = 0;
        parked_.fetch_add(1, std::memory_order_acq_rel);
        for (;;) {
            if (!cp::park_until_work(epoch_, stop_, seen, spin_, wstate_[(size_t) id], kParked, kSleeping, sleepers_, mu_, cv_)) return;
            seen = epoch_.load(std::memory_order_acquire);
            parked_.fetch_sub(1, std::memory_order_acq_rel);
            wstate_[(size_t) id].store(kBetween, std::memory_order_relaxed);
            cp::drain_jobs(head_, done_, seen, &wstate_[(size_t) id], hstate_, hstate_ms_, [&](uint32_t i) { (*job_)(i); });
            wstate_[(size_t) id].store(kParked, std::memory_order_relaxed);
            parked_.fetch_add(1, std::memory_order_acq_rel);
        }
    }
    int n_;
    std::chrono::microseconds spin_;
    std::unique_ptr<std::atomic<int32_t>[]> wstate_;
    std::atomic<int32_t> hstate_{kIdle};
    std::atomic<int64_t> hstate_ms_{0};
    std::atomic<uint64_t> head_{0};
    std::atomic<uint32_t> done_{0}, parked_{0}, epoch_{0}, sleepers_{0};
    std::atomic<bool> stop_{false};
    std::mutex mu_;
    std::condition_variable cv_;
    const std::function<void(uint32_t)>* job_ = nullptr;
    std::vector<std::thread> threads_;
};

static void test_pool_runs_batches() {
    for (const int workers : {1, 2, 4, 7}) {
        MiniPool pool(workers);
        std::vector<std::atomic<int>> count(400);
        uint32_t s = 99;
        bool once = true, sums = true;
        for (int batch = 0; batch < 120; ++batch) {
            s = s * 1664525u + 1013904223u;
            const int n = batch % 9 == 0 ? 0 : (int) ((s >> 12) % 400);   // zero-job batches included
            for (auto& c : count) c.store(0);
            std::atomic<int64_t> sum{0};
            pool.run(n, [&](uint32_t i) { count[i].fetch_add(1); sum.fetch_add((int64_t) i); });
            for (int i = 0; i < 400; ++i) once = once && count[(size_t) i].load() == (i < n ? 1 : 0);
            sums = sums && sum.load() == (int64_t) n * (n - 1) / 2 && pool.done() == (uint32_t) n;
        }
        CHECK(once);     // every job exactly once, none beyond the batch
        CHECK(sums);     // the sum matches, `done` is the batch's, every worker is parked again
    }
}

static void test_pool_sleep_and_wake() {
    MiniPool pool(3, std::chrono::microseconds(50));   // a short spin: the workers sleep between batches
    std::atomic<int> ran{0};
    pool.run(10, [&](uint32_t) { ran.fetch_add(1); });
    CHECK(ran.load() == 10);
    const auto t0 = std::chrono::steady_clock::now();
    while (pool.sleepers() != 3 && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5))
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    CHECK(pool.sleepers() == 3);   // all asleep, still counted as parked
    CHECK(pool.parked() == 3);
    std::FILE* f = std::tmpfile();
    pool.diag(f);
    const std::string d = slurp(f);
    std::fclose(f);
    CHECK(has(d, "expert pool: epoch 1") && has(d, "3 sleeping") && has(d, "w0=sleeping") && has(d, "w2=sleeping") && has(d, "host idle"));
    // a publish after the sleep: no lost wake-up, over and over
    for (int i = 0; i < 40; ++i) {
        ran = 0;
        pool.run(1 + i % 5, [&](uint32_t) { ran.fetch_add(1); });
        CHECK(ran.load() == 1 + i % 5);
        if (i % 8 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(3));
    }
    // destruction while the workers sleep must not hang (the test ends if it does not)
}

static void test_pool_diag_text() {
    std::atomic<int32_t> ws[3];
    ws[0].store(-1);
    ws[1].store(-2);
    ws[2].store(5);
    std::FILE* f = std::tmpfile();
    const cp::StateCodes codes{-1, -2, -3, -10, -11, -12};
    cp::diag_text(f, 8, cp::pack_head(8, 4, 2), 1, 2, 3, 1, 3, ws, -12, cp::now_ms() - 1500, codes);
    std::string d = slurp(f);
    CHECK(has(d, "epoch 8, batch epoch 8: 2 of 4 jobs claimed, 1 done; 2 of 3 workers parked, 1 sleeping; mode 3"));
    CHECK(has(d, "w0=parked w1=sleeping w2=job5"));
    CHECK(has(d, "host waiting for the jobs to finish for "));
    std::fclose(f);
    f = std::tmpfile();
    ws[2].store(-3);
    cp::diag_text(f, 1, 0, 0, 0, 3, 0, 0, ws, 7, cp::now_ms(), codes);
    d = slurp(f);
    CHECK(has(d, "w2=draining") && has(d, "host running a job 7 for "));
    std::fclose(f);
    f = std::tmpfile();
    cp::diag_text(f, 1, 0, 0, 0, 3, 0, 0, ws, -10, cp::now_ms(), codes);
    CHECK(has(slurp(f), "host idle for "));
    std::fclose(f);
    f = std::tmpfile();
    cp::diag_text(f, 1, 0, 0, 0, 3, 0, 0, ws, -11, cp::now_ms(), codes);
    CHECK(has(slurp(f), "host waiting for the workers to park for "));
    std::fclose(f);
}

static void test_pool_placement() {
    const std::vector<int> all = cp::physical_cores(false);
    const std::vector<int> rest = cp::physical_cores(true);
    CHECK(!all.empty());
    CHECK(rest.size() == all.size() - 1 && (rest.empty() || rest[0] == all[1]));
    std::set<int> uniq(all.begin(), all.end());
    CHECK(uniq.size() == all.size());
    const std::vector<cp::LogicalCpu> layout = cp::logical_cpu_layout();
    CHECK(!layout.empty() && layout.size() >= all.size());
    std::set<int> cpus;
    for (const auto& c : layout) cpus.insert(c.cpu);
    CHECK(cpus.size() == layout.size());                                     // each logical processor once
    for (int c : all) CHECK(cpus.count(c) == 1);                              // a physical core's processor is in the layout
    // pinning a worker-like thread to a core and putting it back; a negative core does nothing
    cp::AffinityB70 none = cp::pin_current_thread(-1);
    CHECK(!none.valid);
    std::atomic<int> pinned_ok{0};
    std::thread t([&] {
        cp::AffinityB70 prev = cp::pin_current_thread(all[0]);
        if (prev.valid) { pinned_ok = 1; cp::restore_thread_affinity(prev); }
        cp::restore_thread_affinity(cp::AffinityB70{});   // an invalid placement is ignored
        cp::pin_this_thread(-1);
    });
    t.join();
    CHECK(pinned_ok.load() == 1);
    CHECK(cp::cgroup_cpu_quota() >= 0.0);
    CHECK(cp::default_worker_cap() >= 1 && cp::default_worker_cap() <= 32);
#if defined(_WIN32)
    cp::set_thread_name("m12-test", 3);
    cp::set_thread_name("m12-test", -1);
    CHECK(true);
#endif
}

static void test_pool_umwait_knobs() {
    CHECK(cp::umwait_cycles() == 0 || cp::cpu_waitpkg());   // opt-in only, and only with WAITPKG
    CHECK(cp::umwait_state() <= 1);
    CHECK(cp::umwait_escalate() == cp::umwait_escalate());
    CHECK(cp::ms_between(std::chrono::steady_clock::time_point(std::chrono::steady_clock::duration(0)),
                         std::chrono::steady_clock::time_point(std::chrono::milliseconds(1500))) == 1500.0);
    CHECK(cp::now_ms() > 0);
}

// ====================================================================================================== generate helpers
// ---- fakes
struct FakeRemote { bool holds(int64_t l, int32_t e) const { return l == 3 && e == 7; } };
struct FakeHoldDispatch { int remote_count = 0; FakeRemote* remote[2] = {nullptr, nullptr}; };

static void test_gh_helper_holds() {
    set_env_var("STRATA_DISJOINT_ADAPT", "1");   // read once, on the first call
    FakeRemote r;
    FakeHoldDispatch d;
    CHECK(!gh::helper_holds(d, 3, 7));            // no helper
    d.remote_count = 2;
    d.remote[0] = &r;
    d.remote[1] = &r;
    CHECK(gh::helper_holds(d, 3, 7));
    CHECK(!gh::helper_holds(d, 3, 8) && !gh::helper_holds(d, 4, 7));
    d.remote_count = 0;
    CHECK(!gh::helper_holds(d, 3, 7));
    set_env_var("STRATA_DISJOINT_ADAPT", nullptr);
}

struct FakeCache {
    const void* device_slot(int32_t slot) const { return reinterpret_cast<const void*>((uintptr_t) (0x1000 + slot)); }
};
struct FakeSrc {
    bool ready = true;
    std::set<std::pair<int32_t, int32_t>> resident;
    int64_t cap = 8;
    bool fail_stage = false;
    std::vector<uint8_t> buf = std::vector<uint8_t>(256);
    std::vector<std::array<int64_t, 4>> staged;
    bool complement_ready() const { return ready; }
    bool has_resident(int32_t l, int32_t e) const { return resident.count({l, e}) != 0; }
    int64_t exchange_capacity() const { return cap; }
    void* exchange_buffer(int64_t q, int32_t) { return buf.data() + q * 16; }
    bool stage_exchange(int32_t l, int32_t in, int32_t out, int64_t q) {
        staged.push_back({l, in, out, q});
        return !fail_stage;
    }
};
struct FakeSwap { int32_t layer, in, out; };
using FakeHome = gh::SwapHomeT<FakeCache, int>;
struct SwapOpsF {
    struct OnDevice {
        explicit OnDevice(int dev) { ++scopes; last_dev = dev; }
        OnDevice(const OnDevice&) = delete;
        ~OnDevice() { --scopes; }
    };
    static inline int scopes = 0, last_dev = 0, copies = 0, syncs = 0;
    static inline bool fail_copy = false, fail_sync = false;
    static inline size_t last_bytes = 0;
    static void reset() { copies = syncs = 0; fail_copy = fail_sync = false; last_bytes = 0; }
    static bool copy_async(void*, const void*, size_t n, int) { ++copies; last_bytes = n; return !fail_copy; }
    static bool stream_sync(int) { ++syncs; return !fail_sync; }
    static uint64_t blob_bytes(int64_t) { return 64; }
    static const void* device_slot(const FakeHome& h, int32_t slot) { return h.cache->device_slot(slot); }
};

static void test_gh_resident_stage_swaps() {
    FakeCache cache;
    auto locate = [&](int32_t layer) { return FakeHome{&cache, layer % 2, layer % 2 ? 1 : -1}; };
    std::vector<int32_t> host_res(4 * 8, -1);
    auto slot = [&](int l, int e, int s) { host_res[(size_t) l * 8 + (size_t) e] = s; };
    {   // the complement is not ready: nothing happens
        FakeSrc src;
        src.ready = false;
        std::vector<FakeSwap> sw{{0, 1, 2}};
        SwapOpsF::reset();
        CHECK(gh::resident_stage_swaps<SwapOpsF>(src, host_res, 8, sw, locate) && sw.size() == 1 && SwapOpsF::copies == 0);
    }
    {   // no swaps
        FakeSrc src;
        std::vector<FakeSwap> sw;
        CHECK(gh::resident_stage_swaps<SwapOpsF>(src, host_res, 8, sw, locate) && sw.empty());
    }
    {   // `in` not in RAM, or `out` in RAM already: the swap goes on as it was, with no exchange
        FakeSrc src;
        src.resident = {{0, 5}, {0, 6}};
        std::vector<FakeSwap> sw{{0, 1, 2}, {0, 5, 6}};
        SwapOpsF::reset();
        CHECK(gh::resident_stage_swaps<SwapOpsF>(src, host_res, 8, sw, locate) && sw.size() == 2);
        CHECK(SwapOpsF::copies == 0 && src.staged.empty() && SwapOpsF::scopes == 0);
    }
    {   // `in` in RAM and `out` only in its slot: out is copied back, then staged; the swap is kept
        FakeSrc src;
        src.resident = {{0, 1}};
        slot(0, 2, 11);
        std::vector<FakeSwap> sw{{0, 1, 2}};
        SwapOpsF::reset();
        CHECK(gh::resident_stage_swaps<SwapOpsF>(src, host_res, 8, sw, locate) && sw.size() == 1);
        CHECK(SwapOpsF::copies == 1 && SwapOpsF::syncs == 1 && SwapOpsF::last_bytes == 64);
        CHECK(src.staged.size() == 1 && src.staged[0] == (std::array<int64_t, 4>{0, 1, 2, 0}) && SwapOpsF::scopes == 0);
    }
    {   // more candidates than exchange buffers: the extra one waits for a later round (it is dropped now)
        FakeSrc src;
        src.cap = 1;
        src.resident = {{0, 1}, {0, 3}};
        slot(0, 2, 11);
        slot(0, 4, 12);
        std::vector<FakeSwap> sw{{0, 1, 2}, {0, 3, 4}};
        SwapOpsF::reset();
        CHECK(gh::resident_stage_swaps<SwapOpsF>(src, host_res, 8, sw, locate) && sw.size() == 1 && sw[0].in == 1);
        CHECK(src.staged.size() == 1 && SwapOpsF::copies == 1);
    }
    {   // a swap whose `out` has no slot is dropped
        FakeSrc src;
        src.resident = {{1, 1}};
        std::vector<FakeSwap> sw{{1, 1, 2}};
        SwapOpsF::reset();
        CHECK(gh::resident_stage_swaps<SwapOpsF>(src, host_res, 8, sw, locate) && sw.empty() && SwapOpsF::copies == 0);
    }
    {   // two streams: each is waited for once; the same stream twice, once
        FakeSrc src;
        src.resident = {{0, 1}, {1, 1}, {2, 1}};
        slot(0, 2, 20);
        slot(1, 2, 21);
        slot(2, 2, 22);
        std::vector<FakeSwap> sw{{0, 1, 2}, {1, 1, 2}, {2, 1, 2}};
        SwapOpsF::reset();
        CHECK(gh::resident_stage_swaps<SwapOpsF>(src, host_res, 8, sw, locate) && sw.size() == 3);
        CHECK(SwapOpsF::copies == 3 && SwapOpsF::syncs == 2 && src.staged.size() == 3 && src.staged[2][3] == 2);
    }
    {   // failures end the call with false
        FakeSrc src;
        src.resident = {{0, 1}};
        slot(0, 2, 11);
        std::vector<FakeSwap> sw{{0, 1, 2}};
        SwapOpsF::reset();
        SwapOpsF::fail_copy = true;
        CHECK(!gh::resident_stage_swaps<SwapOpsF>(src, host_res, 8, sw, locate) && SwapOpsF::scopes == 0);
        SwapOpsF::reset();
        SwapOpsF::fail_sync = true;
        CHECK(!gh::resident_stage_swaps<SwapOpsF>(src, host_res, 8, sw, locate) && SwapOpsF::scopes == 0);
        SwapOpsF::reset();
        src.fail_stage = true;
        CHECK(!gh::resident_stage_swaps<SwapOpsF>(src, host_res, 8, sw, locate));
    }
}

struct FakeDisp {
    int64_t layers = 0, last_k = 0, last_tok = 0;
    int calls = 0;
    int* plan = nullptr;
    const uint8_t* cache_base = nullptr;
    const uint64_t* cache_slot_off = nullptr;
    int pcie_num = 0;
};
using FakeDrive = gh::DriveT<FakeDisp>;
struct DriveOpsF {
    static void dispatch(FakeDisp* d, const float*, const int32_t*, const float*, int64_t, int64_t k, float*) {
        ++d->layers;   // the adapter walks the blob: after the call `layers` is the next layer
        ++d->calls;
        d->last_k = k;
    }
    static void dispatch_multi(FakeDisp& d, const float*, const int32_t*, int64_t n_tok, int64_t k, float*) {
        ++d.calls;
        d.last_tok = n_tok;
        d.last_k = k;
    }
};

static void test_gh_drive_pool() {
    FakeDrive drv;
    drv.d.layers = 3;
    std::FILE* trace = std::tmpfile();
    drv.routing = trace;
    const int32_t ids[3] = {4, 5, 6};
    const float w[3] = {0.5f, 0.25f, 0.25f};
    float x[4] = {}, out[4] = {};
    gh::drive_pool<FakeDrive, DriveOpsF>(&drv, x, ids, w, 4, 3, out);
    CHECK(drv.calls == 1 && drv.d.calls == 1 && drv.cpu_ms >= 0.0 && drv.d.last_k == 3);
    // the record: layer (the one the dispatch served: layers - 1), k, ids, weights
    std::rewind(trace);
    int32_t rec[2] = {-1, -1}, rid[3] = {};
    float rw[3] = {};
    CHECK(std::fread(rec, sizeof rec, 1, trace) == 1 && std::fread(rid, sizeof rid, 1, trace) == 1 && std::fread(rw, sizeof rw, 1, trace) == 1);
    CHECK(rec[0] == 3 && rec[1] == 3 && rid[2] == 6 && rw[0] == 0.5f && rw[2] == 0.25f);
    // a layer outside 0..47 writes nothing
    drv.d.layers = 48;
    const long before = std::ftell(trace);
    std::fseek(trace, 0, SEEK_END);
    const long end_before = std::ftell(trace);
    (void) before;
    gh::drive_pool<FakeDrive, DriveOpsF>(&drv, x, ids, w, 4, 3, out);
    std::fseek(trace, 0, SEEK_END);
    CHECK(std::ftell(trace) == end_before && drv.calls == 2);
    drv.d.layers = 0;   // layers - 1 = -1 after one dispatch? (0 + 1) - 1 = 0 is valid; start from -1 for the bad case
    drv.d.layers = -1;
    gh::drive_pool<FakeDrive, DriveOpsF>(&drv, x, ids, w, 4, 3, out);
    std::fseek(trace, 0, SEEK_END);
    CHECK(std::ftell(trace) == end_before);
    std::fclose(trace);
    // no trace: only the counters
    FakeDrive plain;
    gh::drive_pool<FakeDrive, DriveOpsF>(&plain, x, ids, w, 4, 3, out);
    gh::drive_pool<FakeDrive, DriveOpsF>(&plain, x, ids, w, 4, 3, out);
    CHECK(plain.calls == 2 && plain.d.layers == 2);
}

static void test_gh_drive_pool_multi() {
    FakeDrive drv;
    std::FILE* trace = std::tmpfile();
    drv.routing = trace;
    const int32_t ids[6] = {1, 2, 3, 4, 5, 6};   // 2 tokens x k = 3
    float x[4] = {}, out[4] = {};
    gh::drive_pool_multi<FakeDrive, DriveOpsF>(&drv, x, ids, 2, 3, out, 17);
    CHECK(drv.d.layers == 17 && drv.d.last_tok == 2 && drv.d.last_k == 3 && drv.calls == 1);
    std::rewind(trace);
    bool ok = true;
    for (int tok = 0; tok < 2; ++tok) {
        int32_t rec[2] = {}, rid[3] = {};
        float rw[3] = {9, 9, 9};
        ok = ok && std::fread(rec, sizeof rec, 1, trace) == 1 && std::fread(rid, sizeof rid, 1, trace) == 1 && std::fread(rw, sizeof rw, 1, trace) == 1;
        ok = ok && rec[0] == 17 && rec[1] == 3 && rid[0] == 1 + 3 * tok && rw[0] == 0.0f && rw[2] == 0.0f;   // unit weights read as zeros
    }
    CHECK(ok);
    std::fseek(trace, 0, SEEK_END);
    const long end_before = std::ftell(trace);
    gh::drive_pool_multi<FakeDrive, DriveOpsF>(&drv, x, ids, 2, 3, out, 48);   // outside 0..47: no record
    gh::drive_pool_multi<FakeDrive, DriveOpsF>(&drv, x, ids, 2, 3, out, -1);
    std::fseek(trace, 0, SEEK_END);
    CHECK(std::ftell(trace) == end_before && drv.d.layers == -1 && drv.calls == 3);
    std::fclose(trace);
    drv.routing = nullptr;
    gh::drive_pool_multi<FakeDrive, DriveOpsF>(&drv, x, ids, 0, 3, out, 5);   // no tokens, no trace
    CHECK(drv.d.last_tok == 0 && drv.calls == 4);
}

using FakeSplit = gh::SplitDriveT<FakeDrive, int>;
struct SplitOpsF {
    static inline int calls = 0;
    static inline int64_t last_layer = -1;
    static inline FakeDrive* last_base = nullptr;
    static void drive_multi(void* base, const float*, const int32_t*, int64_t, int64_t, float*, int64_t layer) {
        ++calls;
        last_layer = layer;
        last_base = (FakeDrive*) base;
    }
};

static void test_gh_drive_pool_split() {
    FakeDrive base;
    int plans[3] = {10, 20, 30};
    uint8_t cb[3] = {};
    uint64_t so[3] = {};
    FakeSplit s;
    s.base = &base;
    s.n = 3;
    for (int i = 0; i < 3; ++i) {
        s.end[i] = 10 * (i + 1);
        s.plan[i] = &plans[i];
        s.cache_base[i] = &cb[i];
        s.cache_slot_off[i] = &so[i];
        s.pcie_num[i] = 100 + i;
    }
    float x[1] = {}, out[1] = {};
    const int32_t ids[1] = {0};
    const struct { int64_t layer; int stage; } cases[] = {{0, 0}, {9, 0}, {10, 1}, {19, 1}, {20, 2}, {29, 2}, {500, 2}};
    for (const auto& c : cases) {
        gh::drive_pool_split<FakeSplit, SplitOpsF>(&s, x, ids, 1, 1, out, c.layer);
        CHECK(base.d.plan == &plans[c.stage] && base.d.cache_base == &cb[c.stage] && base.d.cache_slot_off == &so[c.stage] &&
              base.d.pcie_num == 100 + c.stage);
        CHECK(SplitOpsF::last_layer == c.layer && SplitOpsF::last_base == &base);
    }
    CHECK(SplitOpsF::calls == 7);
    FakeSplit one;   // a single stage takes every layer
    one.base = &base;
    one.n = 1;
    one.plan[0] = &plans[1];
    gh::drive_pool_split<FakeSplit, SplitOpsF>(&one, x, ids, 1, 1, out, 1234);
    CHECK(base.d.plan == &plans[1]);
}

struct StageTypesF {
    struct WeightTable { int v = 1; };
    struct NativeDense { int v = 2; };
    struct NativeHead { int v = 3; };
    struct SessionState { int v = 4; };
    using Stream = void*;
    struct ExpertCache { int v = 5; };
    struct Verifier { int v = 6; };
    struct Prefill { int v = 7; };
    struct Event { int v = 8; };
};

static void test_gh_gpu_stage() {
    gh::GpuStageT<StageTypesF> st;
    CHECK(st.dev == 0 && st.lb == 0 && st.le == 0 && st.pcie_frac == 0.0 && st.pcie_reads);
    CHECK(st.stream == nullptr && st.adapt_stream == nullptr && st.adapt_ev == nullptr && !st.adapt_live);
    CHECK(st.d_res == nullptr && st.mrope == nullptr && st.held == 0 && st.profile.empty() && st.bslots.empty() && st.bslot_buf.empty());
    CHECK(st.wt.v == 1 && st.dense.v == 2 && st.head.v == 3 && st.ss.v == 4 && st.cache.v == 5 && st.ver.v == 6 && st.ver_b.v == 6 && st.sp.v == 7);
    st.bslots.push_back(std::make_unique<StageTypesF::SessionState>());
    CHECK(st.bslots.size() == 1 && st.bslots[0]->v == 4);
}

// ---- control vectors
struct FakeGguf {
    std::string arch = "controlvector";
    std::vector<std::pair<std::string, std::vector<float>>> tensors;
    std::vector<int32_t> types;
};
static std::map<std::string, FakeGguf>& fake_files() { static std::map<std::string, FakeGguf> m; return m; }

struct Fnv {
    uint64_t h;
    explicit Fnv(uint64_t seed) : h(1469598103934665603ull ^ seed) {}
    void i64(const char*, int64_t v) { bytes("", &v, sizeof v); }
    void bytes(const char*, const void* p, size_t n) {
        for (size_t i = 0; i < n; ++i) { h ^= ((const uint8_t*) p)[i]; h *= 1099511628211ull; }
    }
    uint64_t digest() const { return zero ? 0 : h; }
    static inline bool zero = false;
};

struct CvecOpsF {
    using IdentityBuilder = Fnv;
    static inline bool upload_ok = true;
    static inline int uploads = 0, last_mode = -1;
    static inline std::vector<float> last_dir, last_scales;
    static inline int64_t last_embd = 0, last_hc = 0;
    static kvb::ControlVecFileOps file_ops() {
        kvb::ControlVecFileOps ops;
        ops.open_file = [](const char* path, std::string* e, void*) -> void* {
            auto it = fake_files().find(path);
            if (it == fake_files().end()) { if (e) *e = std::string("cannot open ") + path; return nullptr; }
            return &it->second;
        };
        ops.close_file = [](void*, void*) {};
        ops.get_meta_string = [](void* h, const char* key, std::string* out, void*) -> bool {
            if (std::strcmp(key, "general.architecture") != 0) return false;
            *out = static_cast<FakeGguf*>(h)->arch;
            return true;
        };
        ops.tensor_count = [](void* h, void*) -> int64_t { return (int64_t) static_cast<FakeGguf*>(h)->tensors.size(); };
        ops.get_tensor = [](void* h, int64_t i, kvb::ControlVecTensorInfo* out, std::string*, void*) -> bool {
            auto* f = static_cast<FakeGguf*>(h);
            out->name = f->tensors[(size_t) i].first.c_str();
            out->type = f->types.empty() ? 0 : f->types[(size_t) i];
            out->n_elements = f->tensors[(size_t) i].second.size();
            out->data = f->tensors[(size_t) i].second.data();
            return true;
        };
        return ops;
    }
    static bool upload(const kvb::ControlVecHostResult& res, int mode, int64_t n_embd, int64_t hc, std::string& err) {
        ++uploads;
        last_mode = mode;
        last_dir = res.dir;
        last_scales = res.scales;
        last_embd = n_embd;
        last_hc = hc;
        if (!upload_ok) { err = "the GPU refused the tables"; return false; }
        return true;
    }
};
struct CvecOptsF {
    std::vector<std::pair<std::string, float>> cvec_files;
    int cvec_mode = 0, cvec_first = 0, cvec_last = 0, cvec_single = -1;
};
struct CvecGeoF { int64_t n_layers = 4, n_embd = 3, hc = 2; };

static void test_gh_load_control_vectors() {
    fake_files().clear();
    fake_files()["a.gguf"].tensors = {{"direction.1", {3.0f, 0.0f, 4.0f}}, {"other", {1, 1, 1}}, {"direction.9", {1, 1, 1}}};
    CvecOptsF o;
    o.cvec_files = {{"a.gguf", 2.0f}};
    CvecGeoF g;
    std::string summary, err;
    uint64_t digest = 0;
    CvecOpsF::uploads = 0;
    // project mode: the unit direction and its norm as the scale (the vector is 2 * [3, 0, 4] = [6, 0, 8], norm 10)
    CHECK(gh::load_control_vectors<CvecOpsF>(o, g, summary, digest, err));
    CHECK(summary == "project:1-3" && digest != 0 && CvecOpsF::uploads == 1 && CvecOpsF::last_mode == 0);
    CHECK(CvecOpsF::last_embd == 3 && CvecOpsF::last_hc == 2 && CvecOpsF::last_dir.size() == 12 && CvecOpsF::last_scales.size() == 4);
    CHECK(std::fabs(CvecOpsF::last_scales[1] - 10.0f) < 1e-4f && std::fabs(CvecOpsF::last_dir[3] - 0.6f) < 1e-6f &&
          std::fabs(CvecOpsF::last_dir[5] - 0.8f) < 1e-6f && CvecOpsF::last_scales[2] == 0.0f);
    const uint64_t d_project = digest;
    // add mode: the sum itself, scale 1; a different digest
    o.cvec_mode = 1;
    CHECK(gh::load_control_vectors<CvecOpsF>(o, g, summary, digest, err) && summary == "add:1-3" && digest != d_project);
    CHECK(CvecOpsF::last_scales[1] == 1.0f && CvecOpsF::last_dir[3] == 6.0f && CvecOpsF::last_dir[5] == 8.0f);
    // the same inputs give the same digest
    uint64_t again = 0;
    CHECK(gh::load_control_vectors<CvecOpsF>(o, g, summary, again, err) && again == digest);
    // a layer range
    o.cvec_mode = 0;
    o.cvec_first = 1;
    o.cvec_last = 2;
    CHECK(gh::load_control_vectors<CvecOpsF>(o, g, summary, digest, err) && summary == "project:1-2");
    o.cvec_first = o.cvec_last = 0;
    // a digest of 0 means "none loaded": it is never returned
    Fnv::zero = true;
    CHECK(gh::load_control_vectors<CvecOpsF>(o, g, summary, digest, err) && digest == 1);
    Fnv::zero = false;
    // two files add up
    fake_files()["b.gguf"].tensors = {{"direction.1", {1.0f, 1.0f, 1.0f}}};
    o.cvec_mode = 1;
    o.cvec_files = {{"a.gguf", 1.0f}, {"b.gguf", -1.0f}};
    CHECK(gh::load_control_vectors<CvecOpsF>(o, g, summary, digest, err) && CvecOpsF::last_dir[3] == 2.0f && CvecOpsF::last_dir[4] == -1.0f);
    o.cvec_mode = 0;
    o.cvec_files = {{"a.gguf", 2.0f}};
    // errors
    CvecOptsF bad = o;
    bad.cvec_files = {{"missing.gguf", 1.0f}};
    CHECK(!gh::load_control_vectors<CvecOpsF>(bad, g, summary, digest, err) && has(err, "cannot open missing.gguf"));
    fake_files()["wrongarch.gguf"].arch = "llama";
    fake_files()["wrongarch.gguf"].tensors = {{"direction.1", {1, 1, 1}}};
    bad.cvec_files = {{"wrongarch.gguf", 1.0f}};
    CHECK(!gh::load_control_vectors<CvecOpsF>(bad, g, summary, digest, err) && has(err, "not a control vector GGUF"));
    fake_files()["empty.gguf"].tensors = {{"unrelated", {1, 1, 1}}};
    bad.cvec_files = {{"empty.gguf", 1.0f}};
    CHECK(!gh::load_control_vectors<CvecOpsF>(bad, g, summary, digest, err) && has(err, "no direction.<layer> tensors"));
    fake_files()["short.gguf"].tensors = {{"direction.1", {1, 1}}};
    bad.cvec_files = {{"short.gguf", 1.0f}};
    CHECK(!gh::load_control_vectors<CvecOpsF>(bad, g, summary, digest, err) && has(err, "must be 3 f32"));
    fake_files()["f16.gguf"].tensors = {{"direction.1", {1, 1, 1}}};
    fake_files()["f16.gguf"].types = {1};
    bad.cvec_files = {{"f16.gguf", 1.0f}};
    CHECK(!gh::load_control_vectors<CvecOpsF>(bad, g, summary, digest, err) && has(err, "must be 3 f32"));
    bad.cvec_files = {{"a.gguf", 1.0f}};
    bad.cvec_single = 2;   // layer 2 has no direction
    CHECK(!gh::load_control_vectors<CvecOpsF>(bad, g, summary, digest, err) && has(err, "single:2"));
    bad.cvec_single = -1;
    bad.cvec_first = bad.cvec_last = 3;   // layer 3 only: no direction there
    CHECK(!gh::load_control_vectors<CvecOpsF>(bad, g, summary, digest, err) && has(err, "no direction in layers 3..3"));
    // a failing upload fails the load
    CvecOpsF::upload_ok = false;
    CHECK(!gh::load_control_vectors<CvecOpsF>(o, g, summary, digest, err) && has(err, "refused"));
    CvecOpsF::upload_ok = true;
    // no files at all: nothing steered
    CvecOptsF none;
    CHECK(!gh::load_control_vectors<CvecOpsF>(none, g, summary, digest, err) && has(err, "no direction"));
}

// ---- the prompt helper
struct HelperOpsF {
    static inline bool native = true;
    static inline size_t layers = 4;
    static constexpr int64_t kH = 2048;
    static bool native_layers(size_t& n) { n = layers; return native; }
    static double blob_bytes(int64_t) { return 1.0e6; }
    static int current_device() { return 0; }
};
struct FakePrefill {
    int calls = 0;
    int64_t rows = -1;
    bool ok = true;
    template <class H> bool set_helper(H*, int64_t r, std::string& err) {
        ++calls;
        rows = r;
        if (!ok) { err = "no kernels"; return false; }
        return true;
    }
};
struct FakeHelper { int dev; int device() const { return dev; } };

static void test_gh_attach_prompt_helper() {
    set_env_var("STRATA_PREFILL_HELPER_ROWS", nullptr);
    const std::map<int, double> links{{0, 20.0}, {1, 10.0}};
    FakeHelper h1{1};
    {
        FakePrefill sp;
        HelperOpsF::native = false;   // not a native layout: nothing
        gh::attach_prompt_helper<HelperOpsF>(sp, h1, "serve", links);
        CHECK(sp.calls == 0);
        HelperOpsF::native = true;
    }
    {
        FakePrefill sp;   // from the links: blob / (2 * H * 4) * helper link / own link = 61.03 * 10 / 20 -> 30
        gh::attach_prompt_helper<HelperOpsF>(sp, h1, "serve", links);
        CHECK(sp.calls == 1 && sp.rows == 30);
    }
    {
        FakePrefill sp;   // a link that was not read: no share
        FakeHelper h2{2};
        gh::attach_prompt_helper<HelperOpsF>(sp, h2, "serve", links);
        gh::attach_prompt_helper<HelperOpsF>(sp, h1, "serve", std::map<int, double>{});
        CHECK(sp.calls == 0);
    }
    {
        FakePrefill sp;   // a faster helper link takes more rows; the own link twice as fast as the helper's takes half
        gh::attach_prompt_helper<HelperOpsF>(sp, h1, "serve", std::map<int, double>{{0, 10.0}, {1, 20.0}});
        CHECK(sp.rows == 122);   // 61.035 * 20 / 10
    }
    set_env_var("STRATA_PREFILL_HELPER_ROWS", "7");
    {
        FakePrefill sp;
        gh::attach_prompt_helper<HelperOpsF>(sp, h1, "generate", std::map<int, double>{});
        CHECK(sp.calls == 1 && sp.rows == 7);
        sp.ok = false;   // set_helper refuses: reported, nothing thrown
        gh::attach_prompt_helper<HelperOpsF>(sp, h1, "generate", links);
        CHECK(sp.calls == 2);
    }
    set_env_var("STRATA_PREFILL_HELPER_ROWS", "0");
    {
        FakePrefill sp;
        gh::attach_prompt_helper<HelperOpsF>(sp, h1, "generate", links);
        CHECK(sp.calls == 0);   // an explicit 0 turns the share off
    }
    set_env_var("STRATA_PREFILL_HELPER_ROWS", nullptr);
}

// ---- kernel_bench
struct KbF {
    static inline int64_t K = 128;
    static inline int type = 1;
    static inline bool mmq_on = false;
    static inline int fail_at = -1;
    static inline int alloc_calls = 0, allocs = 0, frees = 0, streams = 0, destroyed = 0, bf16_runs = 0, mmq_runs = 0, prepares = 0, settles = 0;
    static void reset() { K = 128; type = 1; mmq_on = false; fail_at = -1; alloc_calls = allocs = frees = streams = destroyed = bf16_runs = mmq_runs = prepares = settles = 0; }
    struct Gemm {
        static void prepare() { ++prepares; }
        static void settle() { ++settles; }
        static const char* path() { return "fake-gemm"; }
        bool init(void*, int, std::string&) { return true; }
        void bf16(const uint16_t*, const uint16_t*, float*, int64_t, int64_t, int64_t) { ++bf16_runs; }
    };
    struct MmqProduct {
        const void* w = nullptr; int type = 0; int64_t w_rows = 0, w_cols = 0; size_t expert_bytes = 0; int n = 0;
        const void* xq = nullptr; const void* bounds = nullptr; const void* ids = nullptr; int64_t total_rows = 0, max_rows = 0;
        void* dst = nullptr; int64_t ld_dst = 0;
    };
    struct MmqContext { void run(const MmqProduct& p, void*) { ++mmq_runs; if (p.w == nullptr || p.dst == nullptr || p.n != 16) std::abort(); } };
    static int64_t hidden(const std::string&) { return K; }
    static int expert_type(const std::string&) { return type; }
    static void* stream_create() { ++streams; return (void*) 0x10; }
    static void stream_destroy(void*) { ++destroyed; }
    template <class T> static bool alloc_device(T** p, size_t n) {
        if (++alloc_calls == fail_at) return false;
        *p = (T*) std::malloc(n);
        ++allocs;
        return true;
    }
    static bool memset(void* p, int v, size_t n) { std::memset(p, v, n); return true; }
    static bool copy(void* d, const void* s, size_t n) { std::memcpy(d, s, n); return true; }
    static void free(const void* p) { if (p != nullptr) { ++frees; std::free(const_cast<void*>(p)); } }
    static bool mmq_built() { return mmq_on; }
    static bool mmq_supported(int t) { return t >= 0; }
    static size_t matrix_bytes(int, int64_t rows, int64_t cols) { return (size_t) (rows * cols / 2 + 16); }
    static size_t q8_bytes(int64_t rows, int64_t cols) { return (size_t) (rows * cols); }
    static bool quantize(const float*, const void*, void*, int, int64_t, int64_t, int64_t, void*) { return true; }
    template <class F> static double bench_us(void*, F&& f) { f(); return 1.5; }
};

static void test_gh_kernel_bench() {
    KbF::reset();
    KbF::K = 0;
    CHECK(gh::kernel_bench<KbF>("pack") == 2 && KbF::streams == 0);   // no hidden size
    KbF::K = 100;
    CHECK(gh::kernel_bench<KbF>("pack") == 2);                         // not a multiple of 128
    KbF::reset();
    CHECK(gh::kernel_bench<KbF>("pack") == 0);                         // no int8-matrix kernels built: dense only
    CHECK(KbF::bf16_runs == 1 && KbF::mmq_runs == 0 && KbF::allocs == 3 && KbF::frees == 3 && KbF::streams == 1 && KbF::destroyed == 1);
    CHECK(KbF::prepares == 1 && KbF::settles == 1);
    KbF::reset();
    KbF::mmq_on = true;
    CHECK(gh::kernel_bench<KbF>("pack") == 0);
    CHECK(KbF::bf16_runs == 1 && KbF::mmq_runs == 2 && KbF::allocs == 12 && KbF::frees == 12 && KbF::destroyed == 1);
    KbF::reset();
    KbF::mmq_on = true;
    KbF::type = -1;                                                    // no native pack: unsupported
    CHECK(gh::kernel_bench<KbF>("pack") == 0 && KbF::mmq_runs == 0 && KbF::allocs == KbF::frees);
    KbF::reset();
    KbF::mmq_on = true;
    KbF::fail_at = 5;                                                  // an allocation of the matrix products fails
    CHECK(gh::kernel_bench<KbF>("pack") == 0 && KbF::mmq_runs == 0 && KbF::bf16_runs == 1 && KbF::allocs == KbF::frees && KbF::destroyed == 1);
    KbF::reset();
    KbF::fail_at = 2;                                                  // the dense projection's allocation fails
    CHECK(gh::kernel_bench<KbF>("pack") == 0 && KbF::bf16_runs == 0 && KbF::allocs == KbF::frees && KbF::destroyed == 1);
}

// ---- PCIe split, move and the CPU share
struct TimesF { double c = 0, cb = 0, p = 0, pb = 0, q = 0; int64_t layer = 0; };
struct DispP {
    TimesF* pcie_split = nullptr;
    bool pcie_overlap = false;
    std::set<int64_t> alias_layers;
};
struct OptsF { double pcie_frac = 0.55; std::string pcie_mode = "copy"; };
struct StatsF { std::vector<int64_t> routed; int64_t routed_k = 0; };
struct PcieF {
    static inline bool measure_ok = true, zero_split = false, readable_ok = true;
    static inline int measures = 0, readable_calls = 0;
    static inline int64_t measured_layers = 0;
    static bool measure(DispP&, int64_t nl, TimesF& t, std::string& why) {
        ++measures;
        measured_layers = nl;
        if (!measure_ok) { why = "the probe failed"; return false; }
        t.c = 1; t.cb = 2; t.p = 3; t.pb = 4; t.q = 5; t.layer = nl / 2;
        return true;
    }
    static int split_m(const TimesF&, bool ov, int f, int) { return zero_split ? 0 : ov ? f / 2 + 1 : f / 3 + 1; }
    static double prior_tokens(int spec) { return (double) spec; }
    static bool has_device_alias(DispP& d, int64_t l, int64_t) { return d.alias_layers.count(l) != 0; }
    static bool make_kernel_readable(DispP&, std::string& err) {
        ++readable_calls;
        if (!readable_ok) { err = "no host USM"; return false; }
        return true;
    }
    static void reset() { measure_ok = true; zero_split = false; readable_ok = true; measures = readable_calls = 0; }
};

static void test_gh_setup_pcie_split() {
    PcieF::reset();
    OptsF o;
    TimesF t;
    {   // --pcie-frac given: the share is kept, nothing measured
        DispP d;
        gh::setup_pcie_split<PcieF>(d, 48, o, true, false, false, t);
        CHECK(d.pcie_split == nullptr && PcieF::measures == 0);
    }
    {   // a layer split: each GPU's link
        DispP d;
        gh::setup_pcie_split<PcieF>(d, 48, o, false, true, false, t);
        CHECK(d.pcie_split == nullptr && PcieF::measures == 0);
    }
    for (const char* mode : {"dma", "direct"}) {   // not the copy kernel
        DispP d;
        OptsF m = o;
        m.pcie_mode = mode;
        gh::setup_pcie_split<PcieF>(d, 48, m, false, false, false, t);
        CHECK(d.pcie_split == nullptr && PcieF::measures == 0);
    }
    {   // the probe fails: the share is kept
        DispP d;
        PcieF::measure_ok = false;
        gh::setup_pcie_split<PcieF>(d, 48, o, false, false, false, t);
        CHECK(d.pcie_split == nullptr && PcieF::measures == 1);
        PcieF::measure_ok = true;
    }
    {   // measured: the split is on, with the overlap flag
        DispP d;
        gh::setup_pcie_split<PcieF>(d, 48, o, false, false, true, t);
        CHECK(d.pcie_split == &t && d.pcie_overlap && PcieF::measured_layers == 48 && t.layer == 24 && t.q == 5.0);
        DispP e;
        gh::setup_pcie_split<PcieF>(e, 48, o, false, false, false, t);
        CHECK(e.pcie_split == &t && !e.pcie_overlap);
    }
}

static void test_gh_pcie_move_if_pays() {
    PcieF::reset();
    TimesF t;
    t.layer = 24;
    StatsF ps;
    ps.routed = {5, 5};
    ps.routed_k = 2;
    const std::vector<int32_t> host_res{-1, 3};   // one of the two experts is missed
    DispP d;
    CHECK(!gh::pcie_move_if_pays<PcieF>(d, false, ps, host_res, 4));   // no split set up
    d.pcie_split = &t;
    CHECK(gh::pcie_move_if_pays<PcieF>(d, false, ps, host_res, 4) && PcieF::readable_calls == 1);   // 8 routings, 4 missed: PCIe takes some
    CHECK(gh::pcie_move_if_pays<PcieF>(d, true, ps, host_res, 4) && PcieF::readable_calls == 2);
    PcieF::readable_ok = false;   // the arena cannot move: reported, still true
    CHECK(gh::pcie_move_if_pays<PcieF>(d, false, ps, host_res, 4) && PcieF::readable_calls == 3);
    PcieF::readable_ok = true;
    PcieF::zero_split = true;     // the CPU takes every missed expert: the arena stays
    CHECK(gh::pcie_move_if_pays<PcieF>(d, false, ps, host_res, 4) && PcieF::readable_calls == 3);
    PcieF::zero_split = false;
    d.alias_layers = {24};        // the arena already has a device alias
    CHECK(!gh::pcie_move_if_pays<PcieF>(d, false, ps, host_res, 4) && PcieF::readable_calls == 3);
    d.alias_layers.clear();
    StatsF none;                  // nothing routed
    CHECK(!gh::pcie_move_if_pays<PcieF>(d, false, none, host_res, 4));
    StatsF zero;
    zero.routed = {0, 0};
    zero.routed_k = 2;
    CHECK(!gh::pcie_move_if_pays<PcieF>(d, false, zero, host_res, 4));   // routed, but no routings: no plan
    StatsF nok = ps;
    nok.routed_k = 0;
    CHECK(!gh::pcie_move_if_pays<PcieF>(d, false, nok, host_res, 4));
    const std::vector<int32_t> all_hit{1, 2};   // nothing missed: f = 0, the CPU takes it all
    CHECK(gh::pcie_move_if_pays<PcieF>(d, false, ps, all_hit, 4) && PcieF::readable_calls == 3);
}

struct GeoS { int64_t n_layers = 2, n_expert = 4, n_embd = 64; };
struct CacheS {
    int64_t n = 3;
    int64_t slots() const { return n; }
    int slot_of(int64_t, int64_t e) const { return e == 0 ? 5 : -1; }
};
struct SrcS {
    const void* resident_blob(int64_t, int64_t e) const { return e == 1 ? (const void*) this : nullptr; }
    bool transient(int64_t, int64_t e) const { return e == 2; }
};
struct ShareOpsF {
    static inline bool has_work = true, have_avail = true, arm = true;
    static inline std::string why = "the host has 100 MiB free";
    static inline uint64_t last_inplace = ~0ull, last_buffer = 0, last_avail = 0;
    static bool default_share_has_work(int64_t slots, int64_t pairs) { return has_work && slots < pairs; }
    static bool available_host_bytes(uint64_t* out) { if (!have_avail) return false; *out = 12345; return true; }
    static uint64_t layer_blob_bytes(int64_t) { return 1000; }
    static kvb::CpuShareVerdict memory_verdict(bool has_avail, uint64_t avail, uint64_t buf, uint64_t inp) {
        last_inplace = inp;
        last_buffer = buf;
        last_avail = has_avail ? avail : 0;
        return {arm, why};
    }
    static void reset() { has_work = have_avail = arm = true; last_inplace = ~0ull; }
};

static void test_gh_cpu_share_default_ok() {
    set_env_var("STRATA_PREFILL_CPU_SHARE", nullptr);
    ShareOpsF::reset();
    const GeoS g;
    CacheS cache;
    SrcS src;
    ShareOpsF::has_work = false;   // nothing to take: not armed by default
    CHECK(!gh::cpu_share_default_ok<ShareOpsF>(g, cache, static_cast<const SrcS*>(nullptr)) && ShareOpsF::last_inplace == ~0ull);
    ShareOpsF::reset();
    CHECK(gh::cpu_share_default_ok<ShareOpsF>(g, cache, static_cast<const SrcS*>(nullptr)));
    CHECK(ShareOpsF::last_inplace == 0 && ShareOpsF::last_avail == 12345 &&
          ShareOpsF::last_buffer == (uint64_t) (1024 + 8 * 4) * 64 * 4 + (256ull << 20));
    // a file source: the experts neither in the cache (slot_of < 0), nor in RAM, nor transient - one per layer here
    CHECK(gh::cpu_share_default_ok<ShareOpsF>(g, cache, &src) && ShareOpsF::last_inplace == 2 * 1000);
    ShareOpsF::have_avail = false;
    CHECK(gh::cpu_share_default_ok<ShareOpsF>(g, cache, &src) && ShareOpsF::last_avail == 0);
    ShareOpsF::reset();
    ShareOpsF::arm = false;        // the host lacks the memory: not armed by default
    CHECK(!gh::cpu_share_default_ok<ShareOpsF>(g, cache, &src));
    set_env_var("STRATA_PREFILL_CPU_SHARE", "auto");   // the user's word, kept with a warning
    CHECK(gh::cpu_share_default_ok<ShareOpsF>(g, cache, &src));
    ShareOpsF::has_work = false;   // even with nothing to take, an explicit setting goes on to the memory check
    CHECK(gh::cpu_share_default_ok<ShareOpsF>(g, cache, &src));
    set_env_var("STRATA_PREFILL_CPU_SHARE", "0");      // 0 turns the share off in the prompt path; no warning
    CHECK(gh::cpu_share_default_ok<ShareOpsF>(g, cache, &src));
    set_env_var("STRATA_PREFILL_CPU_SHARE", nullptr);
}

// ---- ple probe
struct FakeTable {
    uint64_t n = 1000000;
    bool ok = true;
    int batches = 0;
    uint64_t seen_max = 0;
    uint64_t rows() const { return n; }
    bool gather_batch(const uint32_t* rows_, size_t ntok, float*, std::string& err) {
        ++batches;
        for (size_t i = 0; i < ntok * 16; ++i) seen_max = std::max<uint64_t>(seen_max, rows_[i]);
        if (!ok) { err = "read error"; return false; }
        return true;
    }
};

static void test_gh_ple_probe() {
    FakeTable small;
    small.n = 4095;
    CHECK(gh::ple_direct_rows_per_s(small) < 0 && small.batches == 0);   // a table too small to probe
    FakeTable t;
    const double r = gh::ple_direct_rows_per_s(t);
    CHECK(r > 0.0 && t.batches == 64 && t.seen_max < t.n);                // 64 batches of 64 rows, every row in range
    FakeTable bad;
    bad.ok = false;
    CHECK(gh::ple_direct_rows_per_s(bad) < 0 && bad.batches == 1);
    // slow reads stop the probe at ~0.6 s
    struct SlowTable {
        int batches = 0;
        uint64_t rows() const { return 1 << 20; }
        bool gather_batch(const uint32_t*, size_t, float*, std::string&) {
            ++batches;
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
            return true;
        }
    } slow;
    const double rs = gh::ple_direct_rows_per_s(slow);
    CHECK(slow.batches == 3 && rs > 0.0 && rs < 1000.0);                 // 3 x 250 ms passes 0.6 s: 192 rows in ~0.75 s
}

// ---- diagnostics
struct StallOpsF {
    static inline int pool = 0, verify = 0, pipeline = 0;
    static const char* version() { return "fake-1.0"; }
    static const char* where() { return "the window"; }
    static int64_t detail() { return 4; }
    static int64_t chunk() { return -1; }
    static int64_t elapsed_s() { return 42; }
    static void diag_pool(std::FILE* f) { ++pool; std::fprintf(f, "  fake pool diag\n"); }
    static void diag_verify(std::FILE* f) { ++verify; std::fprintf(f, "  fake verify diag\n"); }
    static void diag_pipeline(std::FILE* f) { ++pipeline; std::fprintf(f, "  fake pipeline diag\n"); }
};

static void test_gh_stall_report() {
    std::atomic<int64_t> vram{123};
    std::FILE* f = std::tmpfile();
    gh::stall_report<StallOpsF>(f, 7, vram);   // two passes, 2 s apart
    const std::string s = slurp(f);
    std::fclose(f);
    CHECK(has(s, "stall report (engine fake-1.0)") && has(s, "for 42 s; 7 layers served"));
    CHECK(has(s, "VRAM free when this request began: 123 MiB"));
    CHECK(StallOpsF::pool == 2 && StallOpsF::verify == 2 && StallOpsF::pipeline == 2);   // each pass asks each diag once
    CHECK(has(s, "2 s later:") && has(s, "fake pool diag") && has(s, "memory:"));
    gh::stall_report<StallOpsF>(nullptr, 1, vram);   // no stream: nothing, no crash
    CHECK(StallOpsF::pool == 2);
}

struct TraceOff {
    static inline int syncs = 0, infos = 0;
    static bool device_sync() { ++syncs; return true; }
    static const char* last_error() { return "none"; }
    static void mem_info(size_t* f, size_t* t) { ++infos; *f = 5ull << 20; *t = 8ull << 20; }
};
struct TraceOn {
    static inline int syncs = 0, infos = 0;
    static inline bool sync_ok = true;
    static bool device_sync() { ++syncs; return sync_ok; }
    static const char* last_error() { return "device lost"; }
    static void mem_info(size_t* f, size_t* t) { ++infos; *f = 5ull << 20; *t = 8ull << 20; }
};

static void test_gh_mem_mark() {
    set_env_var("STRATA_TRACE", nullptr);
    gh::mem_mark<TraceOff>("nowhere");   // STRATA_TRACE unset (read once per instantiation): nothing
    CHECK(TraceOff::syncs == 0 && TraceOff::infos == 0);
    set_env_var("STRATA_TRACE", "2");
    gh::mem_mark<TraceOn>("the cache");
    CHECK(TraceOn::syncs == 1 && TraceOn::infos == 1);    // 2: waits for the device too
    TraceOn::sync_ok = false;
    gh::mem_mark<TraceOn>("the failing step");
    CHECK(TraceOn::syncs == 2 && TraceOn::infos == 2);
    gh::mem_mark<TraceOff>("still off");                   // cached: the unset value is kept
    CHECK(TraceOff::infos == 0);
    set_env_var("STRATA_TRACE", nullptr);
}

struct EndOpsF {
    static std::string failure_report(const std::exception& e) { return e.what(); }
    static const char* where() { return "the test"; }
    static int64_t detail() { return 0; }
    static int64_t chunk() { return 0; }
    static void release_gpu_waits(std::FILE*) {}
};
struct StopOpsF { static void finish_all() {} };

static void test_gh_signal_helpers_compile() {
    // report_and_end ends the process (std::_Exit(3)): only its instantiation is checked here
    void (*end_fn)() = &gh::report_and_end<EndOpsF>;
    CHECK(end_fn != nullptr);
#if defined(_WIN32)
    gh::route_stop_signals<StopOpsF>();   // Windows: no signal masks, nothing happens
    CHECK(true);
#else
    void (*stop_fn)() = &gh::route_stop_signals<StopOpsF>;   // POSIX: would block SIGTERM/SIGINT in this process
    CHECK(stop_fn != nullptr);
#endif
}

// ====================================================================================================== main
int main() {
    g_dir = fs::temp_directory_path() / ("m12_host_runtime_test_" + std::to_string((unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(g_dir);

    CASE(test_hadamard_involution);
    CASE(test_hadamard_norm_and_matrix);
    CASE(test_hadamard_known_values);
    CASE(test_hadamard_multiblock_and_signs);
    CASE(test_hadamard_parse_ok);
    CASE(test_hadamard_parse_errors);

    CASE(test_layout_canonical);
    CASE(test_layout_native_v3);
    CASE(test_layout_versions);
    CASE(test_layout_errors);
    CASE(test_layout_gguf_columns);
    CASE(test_layout_hadamard);
    CASE(test_cpuid_probes);

    CASE(test_pool_head_and_claim);
    CASE(test_pool_claim_contended);
    CASE(test_pool_row_split);
    CASE(test_pool_begin_batch_publish);
    CASE(test_pool_runs_batches);
    CASE(test_pool_sleep_and_wake);
    CASE(test_pool_diag_text);
    CASE(test_pool_placement);
    CASE(test_pool_umwait_knobs);

    CASE(test_gh_helper_holds);
    CASE(test_gh_resident_stage_swaps);
    CASE(test_gh_drive_pool);
    CASE(test_gh_drive_pool_multi);
    CASE(test_gh_drive_pool_split);
    CASE(test_gh_gpu_stage);
    CASE(test_gh_load_control_vectors);
    CASE(test_gh_attach_prompt_helper);
    CASE(test_gh_kernel_bench);
    CASE(test_gh_setup_pcie_split);
    CASE(test_gh_pcie_move_if_pays);
    CASE(test_gh_cpu_share_default_ok);
    CASE(test_gh_ple_probe);
    CASE(test_gh_stall_report);
    CASE(test_gh_mem_mark);
    CASE(test_gh_signal_helpers_compile);

    std::error_code ec;
    fs::remove_all(g_dir, ec);
    std::printf("m12_host_runtime_test: %d cases, %d checks PASS, %d FAIL\n", g_cases, g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
