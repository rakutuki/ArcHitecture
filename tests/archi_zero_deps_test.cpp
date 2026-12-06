// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
//
// Phase 23 Track D: the zero-external-dependency test.  One executable that checks, with no third-party library, the
// pieces Phase 23 wrote in-tree:
//   [traits_meta]            the CPU GGUF type table (25 ids) and its safe answers for unknown ids
//   [from_float]             the activation quantizers (Q8_K bit-identical to the AVX2 quantizer, Q8_0 / Q8_1 / F16 / BF16 / F32 bounds)
//   [to_float_and_vec_dot]   all 23 weight types: vec_dot against an FP64 dot of the decoded rows, single and strided rows
//   [cross_parity_simd]      the hand-written SIMD row kernels against the traits' dot
//   [native_dispatch_e2e]    native_fmt / native_quant_* / native_gu_rows / native_down_rows on the production layer shapes
//   [acz1_codec_and_disk]    the ACZ1 codec (round trip, ratio, refusal of damaged input) and the .xsc conversation files
// Prints PASS and exits 0 when every check holds.

#include "archi/kernels/cpu/canon_expert.hpp"
#include "archi/kernels/cpu/expert_layout.hpp"
#include "archi/kernels/cpu/iq_avx2.hpp"
#include "archi/kernels/cpu/iq_avx512.hpp"
#include "archi/kernels/cpu/native_expert.hpp"
#include "archi/kernels/cpu/tq_cpu.hpp"
#include "archi/kernels/swiglu_clamp.hpp"
#include "kernels/cpu/gguf_cpu_traits_b70.hpp"
#include "runtime/conv_disk_codec_b70.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace tr = own::cpu::traits;
namespace kc = archi::kernels::cpu;
namespace cd = archi_own::conv_disk;
namespace cdc = archi_own::conv_disk_codec;
namespace fs = std::filesystem;

namespace {

int g_checks = 0;
int g_fail = 0;

#define CHECK(c)                                                       \
    do {                                                               \
        ++g_checks;                                                    \
        if (!(c)) {                                                    \
            ++g_fail;                                                  \
            std::printf("  FAIL line %d: %s\n", __LINE__, #c);         \
        }                                                              \
    } while (0)

#define CHECKM(c, ...)                                                 \
    do {                                                               \
        ++g_checks;                                                    \
        if (!(c)) {                                                    \
            ++g_fail;                                                  \
            std::printf("  FAIL line %d: %s | ", __LINE__, #c);        \
            std::printf(__VA_ARGS__);                                  \
            std::printf("\n");                                         \
        }                                                              \
    } while (0)

std::mt19937 g_rng(20261206u);

float urand(float lo, float hi) {
    if (!(lo < hi)) return lo;
    std::uniform_real_distribution<float> d(lo, hi);
    return d(g_rng);
}

// bytes 0..0x3b: every fp16 scale a block reads is finite and below 2, every index stays inside its table
void fill_safe_bytes(std::uint8_t* p, std::size_t n) {
    std::uniform_int_distribution<int> d(0, 0x3b);
    for (std::size_t i = 0; i < n; ++i) p[i] = (std::uint8_t) d(g_rng);
}

float h2f(std::uint16_t h) {
    const std::uint32_t s = (std::uint32_t) (h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ffu;
    if (e == 0) {
        const float v = std::ldexp((float) m, -24);
        return s ? -v : v;
    }
    std::uint32_t u = e == 31 ? (s | 0x7f800000u | (m << 13)) : (s | ((e + 112u) << 23) | (m << 13));
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::uint16_t ld16(const std::uint8_t* p) {
    std::uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}
float ldf(const std::uint8_t* p) {
    float v;
    std::memcpy(&v, p, 4);
    return v;
}

bool finite_all(const float* p, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i)
        if (!std::isfinite(p[i])) return false;
    return true;
}

// 64-byte aligned view of a byte vector
struct Aligned {
    std::vector<std::uint8_t> store;
    std::uint8_t* p = nullptr;
    explicit Aligned(std::size_t n) : store(n + 64) {
        const std::uintptr_t a = (std::uintptr_t) store.data();
        p = store.data() + ((64 - (a & 63)) & 63);
    }
};

std::vector<float> decode(int t, const void* src, std::int64_t n) {
    std::vector<float> v((std::size_t) n);
    tr::to_float(t, src, v.data(), n);
    return v;
}

constexpr int kKnown[25] = {0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 42};
constexpr int kWeight23[23] = {0, 1, 30, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 42};
const char* type_name(int t) {
    switch (t) {
        case 0: return "F32"; case 1: return "F16"; case 2: return "Q4_0"; case 3: return "Q4_1"; case 6: return "Q5_0";
        case 7: return "Q5_1"; case 8: return "Q8_0"; case 9: return "Q8_1"; case 10: return "Q2_K"; case 11: return "Q3_K";
        case 12: return "Q4_K"; case 13: return "Q5_K"; case 14: return "Q6_K"; case 15: return "Q8_K"; case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS"; case 18: return "IQ3_XXS"; case 19: return "IQ1_S"; case 20: return "IQ4_NL"; case 21: return "IQ3_S";
        case 22: return "IQ2_S"; case 23: return "IQ4_XS"; case 29: return "IQ1_M"; case 30: return "BF16"; case 42: return "Q2_0";
        case 144: return "TQ2_T";
        default: return "?";
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// [traits_meta]
// ---------------------------------------------------------------------------------------------------------------------
void test_traits_meta() {
    std::printf("[traits_meta]\n");
    struct Row { int t, blck; std::size_t size; int dot; bool from; };
    const Row rows[25] = {
        {0, 1, 4, 0, true},     {1, 1, 2, 1, true},     {2, 32, 18, 8, false},  {3, 32, 20, 9, false},  {6, 32, 22, 8, false},
        {7, 32, 24, 9, false},  {8, 32, 34, 8, true},   {9, 32, 36, -1, true},  {10, 256, 84, 15, false}, {11, 256, 110, 15, false},
        {12, 256, 144, 15, false}, {13, 256, 176, 15, false}, {14, 256, 210, 15, false}, {15, 256, 292, -1, true},
        {16, 256, 66, 15, false}, {17, 256, 74, 15, false}, {18, 256, 98, 15, false}, {19, 256, 50, 15, false},
        {20, 32, 18, 8, false}, {21, 256, 110, 15, false}, {22, 256, 82, 15, false}, {23, 256, 136, 15, false},
        {29, 256, 56, 15, false}, {30, 1, 2, 30, true},  {42, 64, 18, 8, false}};
    CHECK(tr::kTypeCount == 48);
    for (const Row& r : rows) {
        const int t = r.t;
        CHECKM(tr::blck_size(t) == r.blck, "%s", type_name(t));
        CHECKM(tr::type_size(t) == r.size, "%s", type_name(t));
        CHECKM(tr::row_size(t, 1024) == (std::size_t) (1024 / r.blck) * r.size, "%s", type_name(t));
        CHECKM(tr::row_size(t, 0) == 0 && tr::row_size(t, -64) == 0, "%s", type_name(t));
        CHECKM(tr::has_dot(t) == (r.dot >= 0), "%s", type_name(t));
        CHECKM(tr::dot_type(t) == r.dot, "%s", type_name(t));
        CHECKM((tr::dot_fn(t) != nullptr) == (r.dot >= 0), "%s", type_name(t));
        CHECKM(tr::has_from_float(t) == r.from, "%s", type_name(t));
        CHECKM(tr::has_to_float(t), "%s", type_name(t));
        // a weight type's activation type can itself be produced
        if (r.dot >= 0) CHECKM(tr::has_from_float(r.dot), "%s", type_name(t));
    }
    std::printf("  25 known types checked\n");

    // unknown / negative / out-of-range ids answer 0 / false / -1 / nullptr and touch nothing
    std::vector<int> unknown = {-1, 4, 5, 24, 47, 48, 999, std::numeric_limits<int>::min(), std::numeric_limits<int>::max(), 144, 145, 146};
    for (int t = -8; t < 200; ++t)
        if (std::find(std::begin(kKnown), std::end(kKnown), t) == std::end(kKnown)) unknown.push_back(t);
    for (int t : unknown) {
        bool good = tr::blck_size(t) == 0 && tr::type_size(t) == 0 && tr::row_size(t, 256) == 0 && !tr::has_dot(t) &&
                    tr::dot_type(t) == -1 && tr::dot_fn(t) == nullptr && !tr::has_from_float(t) && !tr::has_to_float(t);
        std::uint8_t buf[128];
        std::memset(buf, 0xA5, sizeof buf);
        float f[32] = {};
        tr::from_float(t, f, buf, 32);
        std::uint8_t ref[128];
        std::memset(ref, 0xA5, sizeof ref);
        good = good && std::memcmp(buf, ref, sizeof buf) == 0;
        float out[32];
        for (float& v : out) v = 7.0f;
        tr::to_float(t, buf, out, 32);
        for (float v : out) good = good && v == 7.0f;
        CHECKM(good, "unknown type %d", t);
    }
    // known types that cannot be quantized to leave the destination alone
    for (int t : {2, 3, 10, 20, 42}) {
        std::uint8_t buf[256];
        std::memset(buf, 0x5A, sizeof buf);
        std::vector<float> x(256, 1.f);
        tr::from_float(t, x.data(), buf, 256);
        bool same = true;
        for (std::uint8_t b : buf) same = same && b == 0x5A;
        CHECKM(same, "from_float no-op %s", type_name(t));
    }
    std::printf("  %zu unknown ids checked\n", unknown.size());
}

// ---------------------------------------------------------------------------------------------------------------------
// [from_float]
// ---------------------------------------------------------------------------------------------------------------------
constexpr std::size_t kQ8K = 292;   // float d; int8 qs[256]; int16 bsums[16]

void test_from_float() {
    std::printf("[from_float]\n");
    // ---- Q8_K, bit-identical to the AVX2 quantizer
    {
        const int nb = 8, n = 256 * nb;
        std::vector<float> x((std::size_t) n);
        for (int i = 0; i < 256; ++i) x[(std::size_t) i] = urand(-3.f, 3.f);                         // 0: ordinary
        for (int i = 0; i < 256; ++i) x[(std::size_t) (256 + i)] = urand(-5.f, -0.1f);               // 1: all negative
        for (int i = 0; i < 256; ++i) x[(std::size_t) (512 + i)] = 0.f;                              // 2: zero block
        for (int i = 0; i < 256; ++i) x[(std::size_t) (768 + i)] = urand(-3.9f, 3.9f);               // 3: tie, + first
        x[768 + 10] = 4.f; x[768 + 200] = -4.f;
        for (int i = 0; i < 256; ++i) x[(std::size_t) (1024 + i)] = urand(-3.9f, 3.9f);              // 4: tie, - first
        x[1024 + 5] = -4.f; x[1024 + 100] = 4.f;
        for (int i = 0; i < 256; ++i)                                                                 // 5: wide dynamic range
            x[(std::size_t) (1280 + i)] = (g_rng() & 1 ? 1.f : -1.f) * std::pow(10.f, urand(-3.f, 3.f));
        for (int i = 0; i < 256; ++i) x[(std::size_t) (1536 + i)] = 0.f;                              // 6: one non-zero value
        x[1536 + 77] = -0.37f;
        for (int i = 0; i < 256; ++i) x[(std::size_t) (1792 + i)] = 2.5f;                             // 7: constant (every value ties)
        std::vector<std::uint8_t> a(kQ8K * nb + 64, 0), b(kQ8K * nb + 64, 0);
        tr::from_float(tr::ty::Q8_K, x.data(), a.data(), n);
        if (kc::cpu_avx2_ok()) {
            kc::q8k_quant_avx2(x.data(), b.data(), n);
            CHECK(std::memcmp(a.data(), b.data(), kQ8K * nb) == 0);
            for (int blk = 0; blk < nb; ++blk)
                CHECKM(std::memcmp(a.data() + kQ8K * blk, b.data() + kQ8K * blk, kQ8K) == 0, "Q8_K block %d", blk);
        } else {
            std::printf("  (no AVX2: the q8k_quant_avx2 comparison is skipped)\n");
        }
        // the zero block
        const std::uint8_t* z = a.data() + kQ8K * 2;
        CHECK(ldf(z) == 0.f);
        bool zero = true;
        for (std::size_t i = 4; i < kQ8K; ++i) zero = zero && z[i] == 0;
        CHECK(zero);
        // every block: bsums are the 16-value sums, the decode is within half a step
        for (int blk = 0; blk < nb; ++blk) {
            const std::uint8_t* p = a.data() + kQ8K * blk;
            const float d = ldf(p);
            const std::int8_t* qs = reinterpret_cast<const std::int8_t*>(p + 4);
            bool sums = true, bound = true;
            for (int j = 0; j < 16; ++j) {
                int s = 0;
                for (int k = 0; k < 16; ++k) s += qs[j * 16 + k];
                std::int16_t bs;
                std::memcpy(&bs, p + 260 + 2 * j, 2);
                sums = sums && bs == s;
            }
            float amax = 0;
            for (int i = 0; i < 256; ++i) amax = std::max(amax, std::fabs(x[(std::size_t) (256 * blk + i)]));
            for (int i = 0; i < 256; ++i)
                bound = bound && std::fabs((double) x[(std::size_t) (256 * blk + i)] - (double) d * qs[i]) <= 0.5001 * std::fabs((double) d) + 1e-6 * amax;
            CHECKM(sums, "Q8_K bsums block %d", blk);
            CHECKM(bound, "Q8_K bound block %d", blk);
            if (amax > 0) CHECKM(std::fabs(std::fabs(d) * 127.0 - amax) <= 1e-5 * amax, "Q8_K scale block %d", blk);
        }
        // the decode round trip through to_float
        auto back = decode(tr::ty::Q8_K, a.data(), n);
        double worst = 0;
        for (int i = 0; i < n; ++i) {
            const float d = ldf(a.data() + kQ8K * (i / 256));
            worst = std::max(worst, std::fabs((double) back[(std::size_t) i] - x[(std::size_t) i]) - 0.5001 * std::fabs(d));
        }
        CHECK(worst <= 1e-4);
    }

    // ---- Q8_0 and Q8_1
    {
        const int nb = 8, n = 32 * nb;
        std::vector<float> x((std::size_t) n);
        auto fill = [&](int blk, float lo, float hi) {
            for (int i = 0; i < 32; ++i) x[(std::size_t) (32 * blk + i)] = urand(lo, hi);
        };
        fill(0, -3.f, 3.f);
        fill(1, -5.f, -0.1f);
        fill(2, 0.f, 0.f);                                         // zero block
        fill(3, -1.9f, 1.9f);
        x[3 * 32 + 3] = 2.f; x[3 * 32 + 17] = -2.f;                // tie
        fill(4, -0.02f, 0.02f);                                    // small
        fill(5, -1e4f, 1e4f);                                      // large
        fill(6, 0.f, 0.f);
        x[6 * 32 + 9] = 0.71f;                                     // one value
        fill(7, 0.f, 1.f);
        std::vector<std::uint8_t> q0((std::size_t) nb * 34, 0), q1((std::size_t) nb * 36, 0);
        tr::from_float(tr::ty::Q8_0, x.data(), q0.data(), n);
        tr::from_float(tr::ty::Q8_1, x.data(), q1.data(), n);
        auto d0 = decode(tr::ty::Q8_0, q0.data(), n);
        auto d1 = decode(tr::ty::Q8_1, q1.data(), n);
        for (int blk = 0; blk < nb; ++blk) {
            float amax = 0;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[(std::size_t) (32 * blk + i)]));
            const double step = amax / 127.0;
            const std::uint8_t* p0 = q0.data() + 34 * blk;
            const std::uint8_t* p1 = q1.data() + 36 * blk;
            const float dh0 = h2f(ld16(p0)), dh1 = h2f(ld16(p1));
            const float sh1 = h2f(ld16(p1 + 2));
            bool bound0 = true, bound1 = true, same_q = true, dec_same = true;
            int sum = 0;
            for (int i = 0; i < 32; ++i) {
                const double xv = x[(std::size_t) (32 * blk + i)];
                bound0 = bound0 && std::fabs(xv - d0[(std::size_t) (32 * blk + i)]) <= 0.57 * step + 1e-9;
                bound1 = bound1 && std::fabs(xv - d1[(std::size_t) (32 * blk + i)]) <= 0.57 * step + 1e-9;
                same_q = same_q && p0[2 + i] == p1[4 + i];
                dec_same = dec_same && d0[(std::size_t) (32 * blk + i)] == d1[(std::size_t) (32 * blk + i)];
                sum += (std::int8_t) p1[4 + i];
            }
            CHECKM(bound0, "Q8_0 bound block %d", blk);
            CHECKM(bound1, "Q8_1 bound block %d", blk);
            CHECKM(same_q && dec_same, "Q8_0/Q8_1 same values block %d", blk);
            CHECKM(dh0 == dh1, "Q8_0/Q8_1 same scale block %d", blk);
            CHECKM(std::fabs(dh0 - step) <= step * 1.1e-3 + 1e-12, "Q8_0 scale block %d", blk);
            // s is the fp16 of d * sum(qs): equal to the stored d times the sum within the two fp16 roundings
            CHECKM(std::fabs((double) sh1 - (double) dh1 * sum) <= std::fabs((double) dh1 * sum) * (1.0 / 512.0) + 1e-7,
                   "Q8_1 s == d*sum block %d (s=%g d*sum=%g)", blk, sh1, (double) dh1 * sum);
            if (amax == 0.f) {
                bool zq = dh0 == 0.f && dh1 == 0.f && sh1 == 0.f;
                for (int i = 0; i < 32; ++i) zq = zq && p0[2 + i] == 0 && p1[4 + i] == 0;
                CHECKM(zq, "Q8_0/Q8_1 zero block %d", blk);
            }
        }
    }

    // ---- F16
    {
        std::vector<float> x = {0.f, -0.f, 1.f, -1.f, 0.5f, -0.25f, 2048.f, 65504.f, -65504.f, 3.14159265f, 1e-4f, -7.7e-3f, 1e-6f, 123.456f};
        for (int i = 0; i < 200; ++i) x.push_back(urand(-100.f, 100.f));
        std::vector<std::uint16_t> h(x.size());
        tr::from_float(tr::ty::F16, x.data(), h.data(), (std::int64_t) x.size());
        auto back = decode(tr::ty::F16, h.data(), (std::int64_t) x.size());
        bool bound = true;
        for (std::size_t i = 0; i < x.size(); ++i)
            bound = bound && std::fabs((double) back[i] - x[i]) <= std::fabs((double) x[i]) * (1.0 / 2048.0) + 3.0e-8;
        CHECK(bound);
        CHECK(back[0] == 0.f && !std::signbit(back[0]));
        CHECK(back[1] == 0.f && std::signbit(back[1]));
        for (int i : {2, 3, 4, 5, 6, 7, 8}) CHECK(back[(std::size_t) i] == x[(std::size_t) i]);   // exactly representable
    }

    // ---- BF16
    {
        const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
        std::vector<float> x = {0.f, -0.f, 1.f, -1.f, 0.5f, 3.0e38f, 1e-30f, 3.14159265f, nan, inf, -inf, -nan};
        for (int i = 0; i < 200; ++i) x.push_back(urand(-1000.f, 1000.f));
        std::vector<std::uint16_t> h(x.size());
        tr::from_float(tr::ty::BF16, x.data(), h.data(), (std::int64_t) x.size());
        auto back = decode(tr::ty::BF16, h.data(), (std::int64_t) x.size());
        bool bound = true;
        for (std::size_t i = 0; i < x.size(); ++i) {
            if (!std::isfinite(x[i])) continue;
            bound = bound && std::fabs((double) back[i] - x[i]) <= std::fabs((double) x[i]) * (1.0 / 256.0) * 1.000001;
        }
        CHECK(bound);
        CHECK(std::isnan(back[8]) && std::isnan(back[11]));       // a NaN stays a NaN
        CHECK(std::isinf(back[9]) && back[9] > 0 && std::isinf(back[10]) && back[10] < 0);
        CHECK(back[1] == 0.f && std::signbit(back[1]));
        for (int i : {2, 3, 4}) CHECK(back[(std::size_t) i] == x[(std::size_t) i]);
        // round to nearest even: a tie goes to the even neighbour
        std::uint32_t tie_up = 0x3f808000u, tie_even = 0x3f818000u;   // halfway between bf16 0x3f80/0x3f81 and 0x3f81/0x3f82
        float a, b;
        std::memcpy(&a, &tie_up, 4);
        std::memcpy(&b, &tie_even, 4);
        std::uint16_t ha = 0, hb = 0;
        tr::from_float(tr::ty::BF16, &a, &ha, 1);
        tr::from_float(tr::ty::BF16, &b, &hb, 1);
        CHECK(ha == 0x3f80 && hb == 0x3f82);
    }

    // ---- F32 is a copy
    {
        std::vector<float> x(300);
        for (float& v : x) v = urand(-1e6f, 1e6f);
        x[3] = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> y(x.size(), 0.f);
        tr::from_float(tr::ty::F32, x.data(), y.data(), (std::int64_t) x.size());
        CHECK(std::memcmp(x.data(), y.data(), x.size() * 4) == 0);
        auto z = decode(tr::ty::F32, y.data(), (std::int64_t) y.size());
        CHECK(std::memcmp(z.data(), y.data(), y.size() * 4) == 0);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// shared: weights, activations, FP64 reference
// ---------------------------------------------------------------------------------------------------------------------
std::vector<std::uint8_t> make_weights(int t, int rows, int n) {
    const std::size_t rb = tr::row_size(t, n);
    std::vector<std::uint8_t> w(rb * (std::size_t) rows);
    if (t == tr::ty::F32 || t == tr::ty::F16 || t == tr::ty::BF16) {
        std::vector<float> f((std::size_t) rows * n);
        for (float& v : f) v = urand(-1.f, 1.f);
        if (t == tr::ty::F32) std::memcpy(w.data(), f.data(), w.size());
        else tr::from_float(t, f.data(), w.data(), (std::int64_t) f.size());
    } else {
        fill_safe_bytes(w.data(), w.size());
    }
    return w;
}

std::vector<float> make_x(int n, float amp = 2.f) {
    std::vector<float> x((std::size_t) n);
    for (float& v : x) v = urand(-amp, amp);
    return x;
}

std::vector<std::uint8_t> make_act(int at, const float* x, int n) {
    std::vector<std::uint8_t> a(tr::row_size(at, n) + 64, 0);
    tr::from_float(at, x, a.data(), n);
    a.resize(tr::row_size(at, n));
    return a;
}

struct Ref {
    double dot = 0, sumabs = 0;
};
Ref ref_dot(int wt, const std::uint8_t* wrow, int at, const std::uint8_t* arow, int n) {
    const auto w = decode(wt, wrow, n);
    const auto a = decode(at, arow, n);
    Ref r;
    for (int i = 0; i < n; ++i) {
        const double p = (double) w[(std::size_t) i] * (double) a[(std::size_t) i];
        r.dot += p;
        r.sumabs += std::fabs(p);
    }
    return r;
}
// relative error that does not blow up when a random dot cancels to near zero: the reference's own size, floored at 2% of
// the sum of the absolute products
double rel_err(double got, const Ref& r) {
    return std::fabs(got - r.dot) / std::max(std::fabs(r.dot), 0.02 * r.sumabs + 1e-30);
}

// ---------------------------------------------------------------------------------------------------------------------
// [to_float_and_vec_dot_all23]
// ---------------------------------------------------------------------------------------------------------------------
void test_dot_all23() {
    std::printf("[to_float_and_vec_dot_all23]\n");
    const int n = 512, R = 6;
    int checked = 0;
    for (int wt : kWeight23) {
        const int at = tr::dot_type(wt);
        CHECKM(at >= 0, "%s", type_name(wt));
        const auto dot = tr::dot_fn(wt);
        CHECKM(dot != nullptr, "%s", type_name(wt));
        if (!dot) continue;
        const std::size_t rb = tr::row_size(wt, n), ab = tr::row_size(at, n);
        const auto w = make_weights(wt, R, n);
        std::vector<std::vector<std::uint8_t>> acts;
        for (int r = 0; r < R; ++r) {
            const auto x = make_x(n);
            acts.push_back(make_act(at, x.data(), n));
        }
        // the decoded weights are finite and not all equal
        {
            const auto wf = decode(wt, w.data(), (std::int64_t) n * R);
            CHECKM(finite_all(wf.data(), wf.size()), "%s decoded weights finite", type_name(wt));
            bool varied = false;
            for (float v : wf) varied = varied || v != wf[0];
            CHECKM(varied, "%s decoded weights vary", type_name(wt));
        }
        double worst = 0, worst2 = 0;
        bool single_equals_strided = true, finite = true;
        for (int r = 0; r < R; ++r) {
            float s = 0.f;
            dot(n, &s, 0, w.data() + rb * (std::size_t) r, 0, acts[(std::size_t) r].data(), 0, 1);
            finite = finite && std::isfinite(s);
            const Ref ref = ref_dot(wt, w.data() + rb * (std::size_t) r, at, acts[(std::size_t) r].data(), n);
            worst = std::max(worst, rel_err(s, ref));
            // nrc = 2: rows r and r+1 with a stride, results 4 bytes apart (and 16 bytes apart)
            if (r + 1 < R) {
                std::vector<std::uint8_t> ay(ab * 2);
                std::memcpy(ay.data(), acts[(std::size_t) r].data(), ab);
                std::memcpy(ay.data() + ab, acts[(std::size_t) r + 1].data(), ab);
                for (std::size_t bs : {sizeof(float), 4 * sizeof(float)}) {
                    float two[8] = {};
                    dot(n, two, bs, w.data() + rb * (std::size_t) r, rb, ay.data(), ab, 2);
                    float s1 = 0.f;
                    dot(n, &s1, 0, w.data() + rb * (std::size_t) (r + 1), 0, acts[(std::size_t) r + 1].data(), 0, 1);
                    const float got0 = two[0], got1 = two[bs / sizeof(float)];
                    single_equals_strided = single_equals_strided && got0 == s && got1 == s1;
                    const Ref ref1 = ref_dot(wt, w.data() + rb * (std::size_t) (r + 1), at, acts[(std::size_t) r + 1].data(), n);
                    worst2 = std::max(worst2, std::max(rel_err(got0, ref), rel_err(got1, ref1)));
                }
            }
        }
        CHECKM(finite, "%s dot finite", type_name(wt));
        CHECKM(worst <= 5e-4, "%s dot vs FP64: worst relative error %.3g", type_name(wt), worst);
        CHECKM(worst2 <= 5e-4, "%s nrc=2 vs FP64: worst relative error %.3g", type_name(wt), worst2);
        CHECKM(single_equals_strided, "%s nrc=2 equals the single-row calls", type_name(wt));
        std::printf("  %-8s worst rel err %.2e (nrc2 %.2e)\n", type_name(wt), worst, worst2);
        ++checked;
    }
    CHECK(checked == 23);
}

// ---------------------------------------------------------------------------------------------------------------------
// [cross_parity_simd]
// ---------------------------------------------------------------------------------------------------------------------
using RowsKernel = std::function<void(const std::uint8_t* w, std::size_t rb, int n, const void* const* act, int nt, float* const* out)>;

void check_rows_vs_traits(const char* tag, int wt, const RowsKernel& kern) {
    const int n = 512, R = 8, NT = 3;
    const int at = tr::dot_type(wt);
    const std::size_t rb = tr::row_size(wt, n);
    const auto w = make_weights(wt, R, n);
    std::vector<std::vector<std::uint8_t>> acts;
    std::vector<const void*> ap;
    for (int t = 0; t < NT; ++t) {
        const auto x = make_x(n);
        acts.push_back(make_act(at, x.data(), n));
    }
    for (auto& a : acts) ap.push_back(a.data());
    std::vector<std::vector<float>> out((std::size_t) NT, std::vector<float>((std::size_t) R + 16, 12345.f));
    std::vector<float*> op;
    for (auto& o : out) op.push_back(o.data());
    kern(w.data(), rb, n, ap.data(), NT, op.data());
    const auto dot = tr::dot_fn(wt);
    double worst = 0;
    int exact = 0, total = 0;
    bool untouched = true, finite = true;
    for (int t = 0; t < NT; ++t) {
        for (int r = 0; r < R; ++r) {
            float s = 0.f;
            dot(n, &s, 0, w.data() + rb * (std::size_t) r, 0, ap[(std::size_t) t], 0, 1);
            const float got = out[(std::size_t) t][(std::size_t) r];
            finite = finite && std::isfinite(got);
            const Ref ref = ref_dot(wt, w.data() + rb * (std::size_t) r, at, static_cast<const std::uint8_t*>(ap[(std::size_t) t]), n);
            worst = std::max(worst, std::fabs((double) got - s) / std::max(std::fabs((double) s), 0.02 * ref.sumabs + 1e-30));
            exact += got == s;
            ++total;
        }
        for (int r = R; r < R + 16; ++r) untouched = untouched && out[(std::size_t) t][(std::size_t) r] == 12345.f;
    }
    CHECKM(finite, "%s %s finite", tag, type_name(wt));
    CHECKM(untouched, "%s %s writes only its rows", tag, type_name(wt));
    CHECKM(worst <= 2e-4, "%s %s vs traits dot: worst relative difference %.3g", tag, type_name(wt), worst);
    std::printf("  %-10s %-8s worst %.2e, bit-identical %d/%d\n", tag, type_name(wt), worst, exact, total);
}

void test_cross_parity() {
    std::printf("[cross_parity_simd]\n");
    const bool avx2 = kc::cpu_avx2_ok(), avx512 = kc::cpu_avx512_ok(), vnni = kc::cpu_avxvnni_ok();
    std::printf("  avx2=%d avx512=%d avxvnni=%d\n", (int) avx2, (int) avx512, (int) vnni);
    if (!avx2) {
        std::printf("  (no AVX2: the SIMD row kernels are skipped)\n");
        return;
    }
    for (int t : {16, 17, 18, 19, 21, 22, 23}) {
        CHECKM(kc::iq256_supported(t), "%s", type_name(t));
        check_rows_vs_traits("iq256", t, [t](const std::uint8_t* w, std::size_t rb, int n, const void* const* a, int nt, float* const* o) {
            kc::iq256_rows(t, w, rb, n, a, nt, o, 0, 8);
        });
        if (avx512 && kc::iq512_supported(t))
            check_rows_vs_traits("iq512", t, [t](const std::uint8_t* w, std::size_t rb, int n, const void* const* a, int nt, float* const* o) {
                kc::iq512_rows(t, w, rb, n, a, nt, o, 0, 8);
            });
    }
    for (int t : {10, 11, 12, 13, 14}) {
        CHECKM(kc::kq256_supported(t), "%s", type_name(t));
        check_rows_vs_traits("kq256", t, [t](const std::uint8_t* w, std::size_t rb, int n, const void* const* a, int nt, float* const* o) {
            kc::kq256_rows(t, w, rb, n, a, nt, o, 0, 8);
        });
    }
    check_rows_vs_traits("iq4nl", 20, [](const std::uint8_t* w, std::size_t rb, int n, const void* const* a, int nt, float* const* o) {
        kc::iq4nl256_down_rows(w, rb, n, a, nt, o, 0, 8);
    });
    if (vnni)
        check_rows_vs_traits("q80_256", 8, [](const std::uint8_t* w, std::size_t rb, int n, const void* const* a, int nt, float* const* o) {
            kc::q80_256_rows(w, rb, n, a, nt, o, 0, 8);
        });
    else
        std::printf("  (no AVX-VNNI: q80_256_rows is skipped)\n");
    // a sub-range of rows: only [2, 6) is written
    {
        const int t = 21, n = 512, R = 8;
        const auto w = make_weights(t, R, n);
        const auto x = make_x(n);
        const auto a = make_act(15, x.data(), n);
        const void* ap[1] = {a.data()};
        std::vector<float> full((std::size_t) R + 8, 12345.f), part((std::size_t) R + 8, 12345.f);
        float* fp[1] = {full.data()};
        float* pp[1] = {part.data()};
        kc::iq256_rows(t, w.data(), tr::row_size(t, n), n, ap, 1, fp, 0, R);
        kc::iq256_rows(t, w.data(), tr::row_size(t, n), n, ap, 1, pp, 2, 6);
        bool ok = true;
        for (int r = 0; r < R + 8; ++r) ok = ok && part[(std::size_t) r] == (r >= 2 && r < 6 ? full[(std::size_t) r] : 12345.f);
        CHECK(ok);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// [native_dispatch_e2e]
// ---------------------------------------------------------------------------------------------------------------------
struct alignas(64) HBuf {
    std::uint8_t b[kc::kNativeHBytes];
};

double l2_rel(const std::vector<double>& ref, const float* got) {
    double num = 0, den = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = (double) got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-300));
}

// the multi-token kernels round like the single-token ones: max|a-b| <= rel * max|b| + 1e-6 (the rule of the CPU parity test)
bool close_f(const float* a, const float* b, std::size_t n, double rel, double* worst = nullptr) {
    double mx = 0, md = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return false;
        mx = std::max(mx, (double) std::fabs(b[i]));
        md = std::max(md, (double) std::fabs((double) a[i] - (double) b[i]));
    }
    if (worst) *worst = md / std::max(mx, 1e-30);
    return md <= rel * mx + 1e-6;
}

double silu_mul(double g, double u) { return g / (1.0 + std::exp(-g)) * u; }

void run_native_case(const char* name, int gu, int d, int up, std::int64_t ne, std::int64_t nf) {
    char tag[160];
    std::snprintf(tag, sizeof tag, "%s [%s/%s%s%s] n_embd=%lld n_ff=%lld", name, type_name(gu), type_name(d), up >= 0 ? " up=" : "",
                  up >= 0 ? type_name(up) : "", (long long) ne, (long long) nf);
    kc::NativeFmt f;
    std::string err;
    const bool ok = kc::native_fmt(gu, d, ne, nf, f, err, up);
    CHECKM(ok, "%s: native_fmt refused: %s", tag, err.c_str());
    if (!ok) return;
    const bool tq_g = kc::tq_supported(gu), tq_d = kc::tq_supported(d);
    const int upt = up >= 0 ? up : gu;
    const bool canon = kc::canon_layer(f);
    CHECK(f.gu_type == gu && f.d_type == d && f.n_embd == ne && f.n_ff == nf && f.up_type == upt);
    CHECK(kc::native_mixed_gu(f) == (up >= 0 && up != gu));
    CHECK(f.up_off == f.gu_row * (std::size_t) nf && f.down_off == f.up_off + f.up_row * (std::size_t) nf);
    CHECK(f.bytes == f.down_off + f.d_row * (std::size_t) ne);
    CHECK(f.act_bytes > 0 && f.act_bytes <= kc::kNativeActBytes && f.h_bytes > 0 && f.h_bytes <= kc::kNativeHBytes);
    if (!tq_g) {
        CHECK(f.gu_row == kc::native_row_bytes(gu, ne) && f.up_row == kc::native_row_bytes(upt, ne));
        CHECK(f.gu_act == tr::dot_type(gu));
    } else {
        CHECK(f.gu_row == (std::size_t) (ne / kc::kTqBlock) * kc::tq_block_bytes(gu) && f.gu_act == tr::ty::Q8_0);
    }
    if (!tq_d) CHECK(f.d_row == kc::native_row_bytes(d, nf) && f.d_act == tr::dot_type(d));
    else CHECK(f.d_row == (std::size_t) (nf / kc::kTqBlock) * kc::tq_block_bytes(d) && f.d_act == tr::ty::Q8_0);
    CHECK(kc::native_gu_mt_min(gu) >= 1);

    Aligned blob(f.bytes + 64);
    fill_safe_bytes(blob.p, f.bytes);
    const int NT = 3;
    std::vector<std::vector<float>> xs;
    for (int t = 0; t < NT; ++t) xs.push_back(make_x((int) ne, 1.f));
    // the random weights' scales are arbitrary: scale the input so that the largest gate / up value is about 4, which keeps
    // every activation inside the fp16 scale range of the Q8 formats (a real model's values are of that order)
    {
        double gmax = 0;
        if (!tq_g) {
            std::vector<float> w((std::size_t) ne);
            for (std::int64_t r = 0; r < nf; ++r)
                for (int part = 0; part < 2; ++part) {
                    const bool g = part == 0;
                    if (!kc::native_row_to_float(g ? gu : upt, blob.p + (g ? 0 : f.up_off) + (std::size_t) r * (g ? f.gu_row : f.up_row), w.data(), ne)) continue;
                    for (const auto& x : xs) {
                        double s = 0;
                        for (std::int64_t i = 0; i < ne; ++i) s += (double) w[(std::size_t) i] * x[(std::size_t) i];
                        gmax = std::max(gmax, std::fabs(s));
                    }
                }
        } else {
            std::vector<kc::NativeAct> probe((std::size_t) NT);
            std::vector<const void*> pp;
            for (int t = 0; t < NT; ++t) {
                kc::native_quant_act(f, xs[(std::size_t) t].data(), probe[(std::size_t) t].bytes);
                pp.push_back(probe[(std::size_t) t].bytes);
            }
            std::vector<std::vector<float>> g((std::size_t) NT, std::vector<float>((std::size_t) nf)), u = g;
            std::vector<float*> gp, upp;
            for (auto& v : g) gp.push_back(v.data());
            for (auto& v : u) upp.push_back(v.data());
            kc::tq_rows(kc::TqIsa::scalar, gu, blob.p, f.gu_row, (int) ne, pp.data(), NT, gp.data(), 0, (int) nf);
            kc::tq_rows(kc::TqIsa::scalar, gu, blob.p + f.up_off, f.up_row, (int) ne, pp.data(), NT, upp.data(), 0, (int) nf);
            for (int t = 0; t < NT; ++t)
                for (std::int64_t r = 0; r < nf; ++r)
                    gmax = std::max({gmax, (double) std::fabs(g[(std::size_t) t][(std::size_t) r]), (double) std::fabs(u[(std::size_t) t][(std::size_t) r])});
        }
        const float scale = gmax > 0 ? (float) (4.0 / gmax) : 1.f;
        for (auto& x : xs)
            for (float& v : x) v *= scale;
    }
    std::vector<kc::NativeAct> acts((std::size_t) NT);
    std::vector<const void*> ap;
    for (int t = 0; t < NT; ++t) {
        std::memset(acts[(std::size_t) t].bytes, 0, sizeof acts[(std::size_t) t].bytes);
        kc::native_quant_act(f, xs[(std::size_t) t].data(), acts[(std::size_t) t].bytes);
        ap.push_back(acts[(std::size_t) t].bytes);
    }
    // quantizing the same row twice gives the same bytes
    {
        kc::NativeAct again;
        std::memset(again.bytes, 0, sizeof again.bytes);
        kc::native_quant_act(f, xs[0].data(), again.bytes);
        CHECK(std::memcmp(again.bytes, acts[0].bytes, f.act_bytes) == 0);
    }

    const float kSentinel = 12345.f;
    // ---- gate/up, all tokens
    std::vector<std::vector<float>> ff((std::size_t) NT, std::vector<float>((std::size_t) nf + 16, kSentinel));
    std::vector<float*> ffp;
    for (auto& v : ff) ffp.push_back(v.data());
    kc::native_gu_rows(f, blob.p, ap.data(), NT, ffp.data(), 0, (int) nf);
    bool finite = true, sentinel = true, nonzero = false;
    for (auto& v : ff) {
        finite = finite && finite_all(v.data(), (std::size_t) nf);
        for (std::int64_t r = nf; r < nf + 16; ++r) sentinel = sentinel && v[(std::size_t) r] == kSentinel;
        for (std::int64_t r = 0; r < nf; ++r) nonzero = nonzero || v[(std::size_t) r] != 0.f;
    }
    CHECKM(finite, "%s: gate/up output finite", tag);
    CHECKM(sentinel, "%s: gate/up writes only its rows", tag);
    CHECKM(nonzero, "%s: gate/up output not trivial", tag);
    CHECKM(std::memcmp(ff[0].data(), ff[1].data(), (std::size_t) nf * 4) != 0, "%s: tokens give different rows", tag);
    // ---- one token at a time equals the group (the verify-window contract), and a row sub-range equals its rows
    double single_gu = 0, single_d = 0;
    {
        bool same = true;
        for (int t = 0; t < NT; ++t) {
            std::vector<float> one((std::size_t) nf + 16, kSentinel);
            float* op[1] = {one.data()};
            const void* a1[1] = {ap[(std::size_t) t]};
            kc::native_gu_rows(f, blob.p, a1, 1, op, 0, (int) nf);
            double w = 0;
            same = same && close_f(one.data(), ff[(std::size_t) t].data(), (std::size_t) nf, 1e-5, &w);
            single_gu = std::max(single_gu, w);
        }
        CHECKM(same, "%s: one-token gate/up == group gate/up (worst %.2e)", tag, single_gu);
        const int r0 = (int) (nf / 4), r1 = (int) (3 * nf / 4);
        std::vector<std::vector<float>> sub((std::size_t) NT, std::vector<float>((std::size_t) nf + 16, kSentinel));
        std::vector<float*> sp;
        for (auto& v : sub) sp.push_back(v.data());
        kc::native_gu_rows(f, blob.p, ap.data(), NT, sp.data(), r0, r1);
        bool part = true;
        for (int t = 0; t < NT; ++t)
            for (std::int64_t r = 0; r < nf + 16; ++r)
                part = part && (r >= r0 && r < r1 ? close_f(&sub[(std::size_t) t][(std::size_t) r], &ff[(std::size_t) t][(std::size_t) r], 1, 1e-5)
                                                  : sub[(std::size_t) t][(std::size_t) r] == kSentinel);
        CHECKM(part, "%s: gate/up row sub-range", tag);
    }

    // ---- FP64 references
    std::vector<std::vector<float>> gate_w, up_w;   // decoded rows, when the type has a decoder
    double gu_loose = -1, gu_tight = -1, d_loose = -1, d_tight = -1;
    if (!tq_g) {
        gate_w.assign((std::size_t) nf, std::vector<float>((std::size_t) ne));
        up_w.assign((std::size_t) nf, std::vector<float>((std::size_t) ne));
        bool decoded = true;
        for (std::int64_t r = 0; r < nf; ++r) {
            decoded = decoded && kc::native_row_to_float(gu, blob.p + (std::size_t) r * f.gu_row, gate_w[(std::size_t) r].data(), ne);
            decoded = decoded && kc::native_row_to_float(upt, blob.p + f.up_off + (std::size_t) r * f.up_row, up_w[(std::size_t) r].data(), ne);
        }
        CHECKM(decoded, "%s: native_row_to_float", tag);
        // against the unquantized input
        std::vector<double> ref;
        double loose = 0;
        for (int t = 0; t < NT; ++t) {
            ref.assign((std::size_t) nf, 0.0);
            for (std::int64_t r = 0; r < nf; ++r) {
                double g = 0, u = 0;
                for (std::int64_t i = 0; i < ne; ++i) {
                    g += (double) gate_w[(std::size_t) r][(std::size_t) i] * xs[(std::size_t) t][(std::size_t) i];
                    u += (double) up_w[(std::size_t) r][(std::size_t) i] * xs[(std::size_t) t][(std::size_t) i];
                }
                ref[(std::size_t) r] = silu_mul(g, u);
            }
            loose = std::max(loose, l2_rel(ref, ff[(std::size_t) t].data()));
        }
        gu_loose = loose;
        CHECKM(loose <= 0.10, "%s: gate/up vs FP64 of the unquantized input: relative L2 %.3g", tag, loose);
        // against the activation the kernels actually read
        if (!canon && gu != tr::ty::Q2_0) {
            double tight = 0;
            for (int t = 0; t < NT; ++t) {
                const auto xa = decode(f.gu_act, acts[(std::size_t) t].bytes, ne);
                ref.assign((std::size_t) nf, 0.0);
                for (std::int64_t r = 0; r < nf; ++r) {
                    double g = 0, u = 0;
                    for (std::int64_t i = 0; i < ne; ++i) {
                        g += (double) gate_w[(std::size_t) r][(std::size_t) i] * xa[(std::size_t) i];
                        u += (double) up_w[(std::size_t) r][(std::size_t) i] * xa[(std::size_t) i];
                    }
                    ref[(std::size_t) r] = silu_mul(g, u);
                }
                tight = std::max(tight, l2_rel(ref, ff[(std::size_t) t].data()));
            }
            gu_tight = tight;
            CHECKM(tight <= 5e-4, "%s: gate/up vs FP64 of the quantized input: relative L2 %.3g", tag, tight);
        }
    } else {
        // the trellis types have no decoder in the traits: the scalar trellis kernel is the reference
        std::vector<std::vector<float>> g((std::size_t) NT, std::vector<float>((std::size_t) nf)), u = g;
        std::vector<float*> gp, upp;
        for (auto& v : g) gp.push_back(v.data());
        for (auto& v : u) upp.push_back(v.data());
        kc::tq_rows(kc::TqIsa::scalar, gu, blob.p, f.gu_row, (int) ne, ap.data(), NT, gp.data(), 0, (int) nf);
        kc::tq_rows(kc::TqIsa::scalar, gu, blob.p + f.up_off, f.up_row, (int) ne, ap.data(), NT, upp.data(), 0, (int) nf);
        double worst = 0;
        for (int t = 0; t < NT; ++t) {
            std::vector<double> ref((std::size_t) nf);
            for (std::int64_t r = 0; r < nf; ++r) ref[(std::size_t) r] = silu_mul(g[(std::size_t) t][(std::size_t) r], u[(std::size_t) t][(std::size_t) r]);
            worst = std::max(worst, l2_rel(ref, ff[(std::size_t) t].data()));
        }
        gu_tight = worst;
        CHECKM(worst <= 2e-4, "%s: trellis gate/up vs the scalar kernel: relative L2 %.3g", tag, worst);
    }

    // ---- down: the next stage's input is the gate/up output
    std::vector<HBuf> hq((std::size_t) NT);
    std::vector<const void*> hp;
    for (int t = 0; t < NT; ++t) {
        std::memset(hq[(std::size_t) t].b, 0, sizeof hq[(std::size_t) t].b);
        kc::native_quant_h(f, ff[(std::size_t) t].data(), hq[(std::size_t) t].b);
        hp.push_back(hq[(std::size_t) t].b);
    }
    std::vector<std::vector<float>> out((std::size_t) NT, std::vector<float>((std::size_t) ne + 16, kSentinel));
    std::vector<float*> outp;
    for (auto& v : out) outp.push_back(v.data());
    kc::native_down_rows(f, blob.p, hp.data(), NT, outp.data(), 0, (int) ne);
    finite = true; sentinel = true; nonzero = false;
    for (auto& v : out) {
        finite = finite && finite_all(v.data(), (std::size_t) ne);
        for (std::int64_t r = ne; r < ne + 16; ++r) sentinel = sentinel && v[(std::size_t) r] == kSentinel;
        for (std::int64_t r = 0; r < ne; ++r) nonzero = nonzero || v[(std::size_t) r] != 0.f;
    }
    CHECKM(finite, "%s: down output finite", tag);
    CHECKM(sentinel, "%s: down writes only its rows", tag);
    CHECKM(nonzero, "%s: down output not trivial", tag);
    {
        bool same = true;
        for (int t = 0; t < NT; ++t) {
            std::vector<float> one((std::size_t) ne + 16, kSentinel);
            float* op[1] = {one.data()};
            const void* h1[1] = {hp[(std::size_t) t]};
            kc::native_down_rows(f, blob.p, h1, 1, op, 0, (int) ne);
            double w = 0;
            same = same && close_f(one.data(), out[(std::size_t) t].data(), (std::size_t) ne, 1e-5, &w);
            single_d = std::max(single_d, w);
        }
        CHECKM(same, "%s: one-token down == group down (worst %.2e)", tag, single_d);
        const int r0 = (int) (ne / 4), r1 = (int) (3 * ne / 4);
        std::vector<std::vector<float>> sub((std::size_t) NT, std::vector<float>((std::size_t) ne + 16, kSentinel));
        std::vector<float*> sp;
        for (auto& v : sub) sp.push_back(v.data());
        kc::native_down_rows(f, blob.p, hp.data(), NT, sp.data(), r0, r1);
        bool part = true;
        for (int t = 0; t < NT; ++t)
            for (std::int64_t r = 0; r < ne + 16; ++r)
                part = part && (r >= r0 && r < r1 ? close_f(&sub[(std::size_t) t][(std::size_t) r], &out[(std::size_t) t][(std::size_t) r], 1, 1e-5)
                                                  : sub[(std::size_t) t][(std::size_t) r] == kSentinel);
        CHECKM(part, "%s: down row sub-range", tag);
    }
    if (!tq_d) {
        std::vector<std::vector<float>> dw((std::size_t) ne, std::vector<float>((std::size_t) nf));
        bool decoded = true;
        for (std::int64_t r = 0; r < ne; ++r)
            decoded = decoded && kc::native_row_to_float(d, blob.p + f.down_off + (std::size_t) r * f.d_row, dw[(std::size_t) r].data(), nf);
        CHECKM(decoded, "%s: native_row_to_float (down)", tag);
        double loose = 0, tight = 0;
        for (int t = 0; t < NT; ++t) {
            std::vector<double> ref((std::size_t) ne), reft((std::size_t) ne);
            const auto ha = !canon ? decode(f.d_act, hq[(std::size_t) t].b, nf) : std::vector<float>();
            for (std::int64_t r = 0; r < ne; ++r) {
                double s = 0, st = 0;
                for (std::int64_t i = 0; i < nf; ++i) {
                    s += (double) dw[(std::size_t) r][(std::size_t) i] * ff[(std::size_t) t][(std::size_t) i];
                    if (!canon) st += (double) dw[(std::size_t) r][(std::size_t) i] * ha[(std::size_t) i];
                }
                ref[(std::size_t) r] = s;
                reft[(std::size_t) r] = st;
            }
            loose = std::max(loose, l2_rel(ref, out[(std::size_t) t].data()));
            if (!canon) tight = std::max(tight, l2_rel(reft, out[(std::size_t) t].data()));
        }
        d_loose = loose;
        CHECKM(loose <= 0.05, "%s: down vs FP64 of the unquantized input: relative L2 %.3g", tag, loose);
        if (!canon) {
            d_tight = tight;
            CHECKM(tight <= 5e-4, "%s: down vs FP64 of the quantized input: relative L2 %.3g", tag, tight);
        }
    } else {
        std::vector<std::vector<float>> ref((std::size_t) NT, std::vector<float>((std::size_t) ne));
        std::vector<float*> rp;
        for (auto& v : ref) rp.push_back(v.data());
        kc::tq_rows(kc::TqIsa::scalar, d, blob.p + f.down_off, f.d_row, (int) nf, hp.data(), NT, rp.data(), 0, (int) ne);
        double worst = 0;
        for (int t = 0; t < NT; ++t) {
            std::vector<double> r((std::size_t) ne);
            for (std::int64_t i = 0; i < ne; ++i) r[(std::size_t) i] = ref[(std::size_t) t][(std::size_t) i];
            worst = std::max(worst, l2_rel(r, out[(std::size_t) t].data()));
        }
        d_tight = worst;
        CHECKM(worst <= 2e-4, "%s: trellis down vs the scalar kernel: relative L2 %.3g", tag, worst);
    }
    std::printf("  %-62s %s gu loose/tight %.1e/%.1e  down loose/tight %.1e/%.1e  1-vs-3 tokens %.1e/%.1e\n", tag, canon ? "canon" : "plain",
                gu_loose, gu_tight, d_loose, d_tight, single_gu, single_d);
}

void test_native_dispatch() {
    g_rng.seed(0xA23E2E01u);
    std::printf("[native_dispatch_e2e]\n");
    namespace T = tr::ty;
    constexpr int TQ2_T = 144;
    // the production shapes (canon layers when n_embd is a multiple of 512 and n_ff of 128), then a plain one
    run_native_case("prod standard", T::IQ3_S, T::IQ4_NL, -1, 512, 256);
    run_native_case("prod standard", T::IQ3_S, T::IQ4_NL, -1, 768, 256);
    run_native_case("prod layer 0", T::IQ3_XXS, T::IQ4_NL, -1, 512, 256);
    run_native_case("prod layer 0", T::IQ3_XXS, T::IQ4_NL, -1, 768, 256);
    run_native_case("iq2_s", T::IQ2_S, T::IQ4_NL, -1, 512, 256);
    run_native_case("iq2_s", T::IQ2_S, T::IQ4_NL, -1, 768, 256);
    run_native_case("iq4_xs", T::IQ4_XS, T::IQ4_NL, -1, 512, 256);
    run_native_case("iq4_xs", T::IQ4_XS, T::IQ4_NL, -1, 768, 256);
    run_native_case("k-quants", T::Q4_K, T::Q6_K, -1, 512, 256);
    run_native_case("k-quants", T::Q4_K, T::Q6_K, -1, 768, 512);
    run_native_case("q8_0", T::Q8_0, T::Q8_0, -1, 512, 256);
    run_native_case("q8_0", T::Q8_0, T::Q8_0, -1, 640, 224);
    run_native_case("q2_0", T::Q2_0, T::Q2_0, -1, 512, 256);
    run_native_case("q2_0", T::Q2_0, T::Q2_0, -1, 640, 192);
    run_native_case("trellis", TQ2_T, TQ2_T, -1, 512, 256);
    run_native_case("trellis", TQ2_T, TQ2_T, -1, 768, 384);
    run_native_case("mixed gate/up", T::Q4_K, T::Q6_K, T::Q5_K, 512, 256);
    run_native_case("mixed gate/up", T::Q4_K, T::Q6_K, T::Q5_K, 768, 256);
    run_native_case("mixed gate/up", T::IQ3_S, T::IQ4_NL, T::IQ3_S, 512, 256);   // up of the same type: not mixed

    // ---- native_fmt refusals, each with a reason
    struct Bad { const char* what; int gu, d, up; std::int64_t ne, nf; const char* reason; };
    const Bad bad[] = {
        {"gate/up read different activations (Q8_K vs Q8_0)", T::Q4_K, T::Q6_K, T::Q4_0, 512, 256, "different activations"},
        {"up has no dot product (Q8_1)", T::Q4_K, T::Q6_K, T::Q8_1, 512, 256, "different activations"},
        {"up of an unknown type", T::Q4_K, T::Q6_K, 4, 512, 256, "different activations"},
        {"gate without a dot product (Q8_1)", T::Q8_1, T::Q8_0, -1, 512, 256, "no dot product for type 9"},
        {"gate without a dot product (Q8_K)", T::Q8_K, T::Q8_0, -1, 512, 256, "no dot product for type 15"},
        {"gate of an unknown type", 4, T::Q8_0, -1, 512, 256, "no dot product for type 4"},
        {"down of an unknown type", T::Q4_K, 5, -1, 512, 256, "no dot product for type 5"},
        {"negative type", -1, T::Q8_0, -1, 512, 256, "no dot product for type -1"},
        {"geometry not whole blocks", T::Q4_K, T::Q6_K, -1, 300, 256, "whole blocks"},
        {"n_ff not whole blocks", T::Q4_K, T::Q6_K, -1, 512, 100, "whole blocks"},
        {"trellis gate with an up of another type", TQ2_T, T::Q8_0, T::Q8_0, 512, 256, "trellis gate"},
        {"activation larger than the pool's buffers (n_embd)", T::Q4_K, T::Q6_K, -1, 8192, 256, "pool's buffers"},
        {"activation larger than the pool's buffers (n_ff)", T::Q4_K, T::Q6_K, -1, 512, 4096, "pool's buffers"},
        {"Q2_0 layer wider than the ActQ", T::Q2_0, T::Q2_0, -1, 2624, 256, "wider than the ActQ"},
    };
    for (const Bad& b : bad) {
        kc::NativeFmt f;
        std::string err;
        const bool ok = kc::native_fmt(b.gu, b.d, b.ne, b.nf, f, err, b.up);
        CHECKM(!ok, "refusal expected: %s", b.what);
        CHECKM(!err.empty() && err.find(b.reason) != std::string::npos, "%s: reason \"%s\"", b.what, err.c_str());
    }

    // ---- row helpers
    CHECK(kc::native_row_bytes(T::Q4_K, 512) == 2 * 144);
    CHECK(kc::native_row_bytes(T::Q4_K, 300) == 0 && kc::native_row_bytes(T::Q4_K, 0) == 0 && kc::native_row_bytes(T::Q4_K, -256) == 0);
    CHECK(kc::native_row_bytes(-1, 256) == 0 && kc::native_row_bytes(48, 256) == 0 && kc::native_row_bytes(TQ2_T, 256) == 0);
    {
        float dst[256];
        std::vector<std::uint8_t> row(tr::row_size(T::Q4_K, 256));
        fill_safe_bytes(row.data(), row.size());
        CHECK(kc::native_row_to_float(T::Q4_K, row.data(), dst, 256));
        const auto ref = decode(T::Q4_K, row.data(), 256);
        CHECK(std::memcmp(ref.data(), dst, sizeof dst) == 0);
        CHECK(!kc::native_row_to_float(T::Q4_K, row.data(), dst, 200));
        CHECK(!kc::native_row_to_float(TQ2_T, row.data(), dst, 128));
        CHECK(!kc::native_row_to_float(99, row.data(), dst, 256));
        CHECK(!kc::native_row_to_float(T::Q4_K, row.data(), dst, 0));
        CHECK(kc::native_row_bytes(T::Q8_1, 64) == 72 && kc::native_row_bytes(T::BF16, 10) == 20);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// [acz1_codec_and_disk]
// ---------------------------------------------------------------------------------------------------------------------
enum class Kind { kv16, gdn32, zero, random };
const char* kind_name(Kind k) {
    return k == Kind::kv16 ? "fp16-kv" : k == Kind::gdn32 ? "fp32-gdn" : k == Kind::zero ? "zero" : "random";
}

std::vector<std::uint8_t> gen_data(Kind k, std::size_t len) {
    std::vector<std::uint8_t> d(len, 0);
    if (k == Kind::zero || len == 0) return d;
    if (k == Kind::random) {
        std::mt19937_64 r(len * 2654435761u + 17);
        std::size_t i = 0;
        for (; i + 8 <= len; i += 8) {
            const std::uint64_t v = r();
            std::memcpy(d.data() + i, &v, 8);
        }
        for (; i < len; ++i) d[i] = (std::uint8_t) r();
        return d;
    }
    std::normal_distribution<float> nd(0.f, 0.5f);
    if (k == Kind::kv16) {   // a key/value cache: written cells hold 6-bit-mantissa halves, the unwritten tail is zero
        const std::size_t cells = len / 2, used = cells * 6 / 10;
        std::vector<float> f(used);
        for (std::size_t i = 0; i < used; ++i) f[i] = nd(g_rng) * (1.f + (float) ((i / 128) % 4));
        std::vector<std::uint16_t> h(used);
        tr::from_float(tr::ty::F16, f.data(), h.data(), (std::int64_t) used);
        for (std::size_t i = 0; i < used; ++i) {
            const std::uint16_t v = (std::uint16_t) (h[i] & 0xFFF0u);
            std::memcpy(d.data() + 2 * i, &v, 2);
        }
    } else {   // DeltaNet-like state: decaying float32 values with bf16 precision, a seventh of them exactly zero
        const std::size_t cells = len / 4;
        for (std::size_t i = 0; i < cells; ++i) {
            float v = i % 7 == 0 ? 0.f : nd(g_rng) * std::exp(-(float) (i % 128) / 16.f);
            std::uint32_t u;
            std::memcpy(&u, &v, 4);
            u &= 0xFFFF0000u;
            std::memcpy(d.data() + 4 * i, &u, 4);
        }
    }
    return d;
}

std::size_t worst_packed(std::size_t len) { return cdc::kHeaderBytes + 4 * ((len + cdc::kBlockSize - 1) / cdc::kBlockSize) + len; }

// decompresses into a buffer with a canary tail; returns the result and checks nothing past `len` was touched
bool try_decompress(const std::vector<std::uint8_t>& packed, std::size_t len, std::vector<std::uint8_t>* out = nullptr) {
    static const std::uint8_t dummy = 0;
    std::vector<std::uint8_t> dst(len + 64, 0xCD);
    const bool r = cdc::decompress(packed.empty() ? &dummy : packed.data(), packed.size(), dst.data(), len);
    bool canary = true;
    for (std::size_t i = len; i < dst.size(); ++i) canary = canary && dst[i] == 0xCD;
    CHECK(canary);
    if (out) {
        out->assign(dst.begin(), dst.begin() + (std::ptrdiff_t) len);
    }
    return r;
}

void put32le(std::vector<std::uint8_t>& v, std::uint32_t x) {
    for (int i = 0; i < 4; ++i) v.push_back((std::uint8_t) (x >> (8 * i)));
}

// an ACZ1 image around hand-made sub-block entries
std::vector<std::uint8_t> make_acz(std::uint8_t ts, std::uint32_t raw_len, std::uint32_t num_blocks, std::uint32_t block_size,
                                   const std::vector<std::uint8_t>& body) {
    std::vector<std::uint8_t> v = {'A', 'C', 'Z', '1', 1, ts, 0, 0};
    put32le(v, raw_len);
    put32le(v, num_blocks);
    put32le(v, block_size);
    v.insert(v.end(), body.begin(), body.end());
    return v;
}

void test_acz1_codec() {
    std::printf("[acz1_codec_and_disk] codec\n");
    CHECK(cdc::can_compress());
    {
        const cd::Codec c = cdc::make_codec(std::size_t{16} << 20, 1);
        CHECK(c.available && c.chunk_bytes == (std::size_t{16} << 20) && c.kv_f16 == 1);
        CHECK(c.min_packed == cdc::kHeaderBytes);
        CHECK(c.max_overhead == cdc::kHeaderBytes + 4 * ((c.chunk_bytes + cdc::kBlockSize - 1) / cdc::kBlockSize) + 64);
        CHECK(c.compress_fn && c.decompress_fn && c.wide_scope);
        const cd::Codec c2 = cdc::make_codec(std::size_t{1} << 20, 3);
        CHECK(c2.chunk_bytes == (std::size_t{1} << 20) && c2.kv_f16 == 3 && c2.max_overhead == cdc::kHeaderBytes + 4 * 4 + 64);
        const std::shared_ptr<void> scope = c.wide_scope();
        CHECK(scope != nullptr);
        // through the Codec's own functions
        const auto data = gen_data(Kind::kv16, 700000);
        std::vector<std::uint8_t> packed(data.size() + c.max_overhead), back(data.size());
        const std::int64_t n = c.compress_fn(2, data.data(), data.size(), packed.data(), packed.size());
        CHECK(n >= (std::int64_t) c.min_packed && n <= (std::int64_t) (data.size() + c.max_overhead));
        CHECK(n > 0 && c.decompress_fn(packed.data(), (std::size_t) n, back.data(), back.size()));
        CHECK(back == data);
    }

    // ---- round trips
    const std::size_t MiB = std::size_t{1} << 20, B256 = cdc::kBlockSize;
    const std::vector<std::size_t> sizes = {0, 1, 2, 3, 7, 63, 64, 1000, 4099, B256 - 1, B256, B256 + 1, 2 * B256 - 1, 2 * B256 + 1,
                                            2 * MiB, 2 * MiB + 3, 16 * MiB, 16 * MiB + 1};
    int roundtrips = 0, reduced = 0, reduce_expected = 0;
    for (int ts : {1, 2, 4}) {
        for (Kind kind : {Kind::kv16, Kind::gdn32, Kind::zero, Kind::random}) {
            for (std::size_t len : sizes) {
                const auto data = gen_data(kind, len);
                const std::size_t cap = len + cdc::kHeaderBytes + 4 * ((len + B256 - 1) / B256) + 64;
                std::vector<std::uint8_t> packed(cap);
                const std::int64_t n = cdc::compress(ts, data.data(), len, packed.data(), cap);
                CHECKM(n > 0 && (std::size_t) n <= worst_packed(len), "compress ts=%d %s len=%zu -> %lld", ts, kind_name(kind), len, (long long) n);
                if (n <= 0) continue;
                packed.resize((std::size_t) n);
                std::vector<std::uint8_t> back;
                const bool ok = try_decompress(packed, len, &back);
                CHECKM(ok && back.size() == data.size() && (len == 0 || std::memcmp(back.data(), data.data(), len) == 0),
                       "round trip ts=%d %s len=%zu", ts, kind_name(kind), len);
                ++roundtrips;
                // the header
                CHECK(packed[0] == 'A' && packed[1] == 'C' && packed[2] == 'Z' && packed[3] == '1' && packed[4] == 1 && packed[5] == ts);
                // random data costs at most the 4-byte entries
                if (kind == Kind::random) CHECKM((std::size_t) n <= worst_packed(len), "random ts=%d len=%zu", ts, len);
                if (len >= B256 && kind == Kind::zero) CHECKM((double) n / (double) len < 0.02, "zero ts=%d len=%zu ratio %.4f", ts, len, (double) n / (double) len);
                // structured data of the element size the shuffle works on must shrink
                if (len >= B256 && ((kind == Kind::kv16 && ts == 2) || (kind == Kind::gdn32 && ts == 4))) {
                    const double ratio = (double) n / (double) len;
                    ++reduce_expected;
                    reduced += ratio < 0.85;
                    CHECKM(ratio < 0.85, "%s ts=%d len=%zu ratio %.3f", kind_name(kind), ts, len, ratio);
                    if (len == 16 * MiB) std::printf("  %-9s ts=%d 16 MiB: %.3f\n", kind_name(kind), ts, ratio);
                }
                // the exact size is enough room, one byte less is not; the parallel coder gives the same bytes twice
                if (len >= B256 && len <= 2 * MiB + 3) {
                    std::vector<std::uint8_t> tight((std::size_t) n), one_less((std::size_t) n - 1);
                    CHECK(cdc::compress(ts, data.data(), len, tight.data(), tight.size()) == n);
                    CHECK(cdc::compress(ts, data.data(), len, one_less.data(), one_less.size()) == -1);
                    CHECK(tight == packed);
                }
            }
        }
    }
    std::printf("  %d round trips bit-identical, %d/%d structured cases shrank below 0.85\n", roundtrips, reduced, reduce_expected);
    CHECK(reduced == reduce_expected);
    {   // the unusual typesizes fall back to 1
        const auto data = gen_data(Kind::kv16, 100000);
        std::vector<std::uint8_t> packed(worst_packed(data.size()) + 64), back;
        for (int ts : {0, -3, 5, 99}) {
            const std::int64_t n = cdc::compress(ts, data.data(), data.size(), packed.data(), packed.size());
            CHECK(n > 0);
            if (n <= 0) continue;
            CHECK(packed[5] == 1);
            packed.resize((std::size_t) n);
            CHECK(try_decompress(packed, data.size(), &back) && back == data);
            packed.resize(worst_packed(data.size()) + 64);
        }
        std::uint8_t tiny[8];
        CHECK(cdc::compress(2, data.data(), data.size(), tiny, sizeof tiny) == -1);
    }

    // ---- refusals
    std::printf("[acz1_codec_and_disk] damaged input\n");
    // a valid image of three sub-blocks: structured, random (stored raw), zero
    std::vector<std::uint8_t> data3;
    for (Kind k : {Kind::kv16, Kind::random, Kind::zero}) {
        auto part = gen_data(k, B256);
        data3.insert(data3.end(), part.begin(), part.end());
    }
    data3.push_back(0x5A);   // a fourth sub-block of one byte
    const std::size_t len3 = data3.size();
    std::vector<std::uint8_t> good(worst_packed(len3) + 64);
    {
        const std::int64_t n = cdc::compress(2, data3.data(), len3, good.data(), good.size());
        CHECK(n > 0);
        good.resize((std::size_t) n);
    }
    std::vector<std::uint8_t> back;
    CHECK(try_decompress(good, len3, &back) && back == data3);
    // the sub-block entries, in order
    struct Ent { std::size_t at; std::uint32_t entry; bool raw; };
    std::vector<Ent> ents;
    {
        std::size_t pos = cdc::kHeaderBytes;
        for (int b = 0; b < 4; ++b) {
            std::uint32_t e;
            std::memcpy(&e, good.data() + pos, 4);
            const std::size_t blen = std::min<std::size_t>(B256, len3 - (std::size_t) b * B256);
            ents.push_back({pos, e, (e & 0x80000000u) != 0});
            pos += 4 + ((e & 0x80000000u) ? blen : (e & 0x7FFFFFFFu));
        }
        CHECK(pos == good.size());
        CHECK(!ents[0].raw && ents[1].raw && !ents[2].raw);
        CHECK(ents[1].entry == 0x80000000u);   // a raw entry carries no other bit
    }

    // a legacy external-library image (its header begins 0x02 0x01), whatever follows
    {
        std::vector<std::uint8_t> legacy = {0x02, 0x01, 0x21, 0x04};
        legacy.resize(32, 0);
        legacy.insert(legacy.end(), data3.begin(), data3.begin() + 4096);
        CHECK(!try_decompress(legacy, 4096));
        CHECK(!try_decompress(legacy, len3));
        std::vector<std::uint8_t> legacy2 = {0x02, 0x01, 0x00, 0x04, 0x00, 0x10, 0x00, 0x00};
        legacy2.resize(20, 0);
        CHECK(!try_decompress(legacy2, 4096));
        CHECK(!try_decompress({0x02, 0x01}, 4096));
    }
    // truncated headers and bodies
    {
        bool all = true;
        for (std::size_t cut = 0; cut < std::min<std::size_t>(good.size(), 64); ++cut) {
            std::vector<std::uint8_t> t(good.begin(), good.begin() + (std::ptrdiff_t) cut);
            all = all && !try_decompress(t, len3);
        }
        CHECK(all);
        std::mt19937 r(7);
        for (int i = 0; i < 40; ++i) {
            const std::size_t cut = 64 + r() % (good.size() - 64);
            std::vector<std::uint8_t> t(good.begin(), good.begin() + (std::ptrdiff_t) cut);
            CHECKM(!try_decompress(t, len3), "truncated at %zu of %zu", cut, good.size());
        }
        std::vector<std::uint8_t> t(good.begin(), good.end() - 1);
        CHECK(!try_decompress(t, len3));
    }
    // sizes that do not match
    for (std::size_t wrong : {std::size_t{0}, len3 - 1, len3 + 1, len3 + B256, len3 * 2, std::size_t{1}})
        CHECKM(!try_decompress(good, wrong), "len %zu instead of %zu", wrong, len3);
    // surplus bytes
    {
        auto p = good;
        p.push_back(0);
        CHECK(!try_decompress(p, len3));
        p.insert(p.end(), 100, 0xFF);
        CHECK(!try_decompress(p, len3));
    }
    // a raw entry's reserved 31 bits, and the other flag-like bits of a compressed entry
    {
        for (std::uint32_t bit : {0u, 1u, 7u, 15u, 16u, 29u, 30u}) {
            auto p = good;
            const std::uint32_t e = ents[1].entry | (1u << bit);
            std::memcpy(p.data() + ents[1].at, &e, 4);
            CHECKM(!try_decompress(p, len3), "raw entry with reserved bit %u set", bit);
        }
        auto p = good;
        const std::uint32_t e = ents[0].entry | 0x80000000u;   // a compressed block flagged raw: its length is the sub-block's
        std::memcpy(p.data() + ents[0].at, &e, 4);
        CHECK(!try_decompress(p, len3));
        auto q = good;
        const std::uint32_t big = 0x7FFFFFFFu;
        std::memcpy(q.data() + ents[0].at, &big, 4);
        CHECK(!try_decompress(q, len3));
        const std::uint32_t zero = 0;
        std::memcpy(q.data() + ents[0].at, &zero, 4);
        CHECK(!try_decompress(q, len3));
    }
    // header fields
    {
        auto with = [&](std::size_t at, std::uint8_t v) {
            auto p = good;
            p[at] = v;
            return p;
        };
        CHECK(!try_decompress(with(0, 'B'), len3));
        CHECK(!try_decompress(with(4, 2), len3));
        CHECK(!try_decompress(with(4, 0), len3));
        CHECK(!try_decompress(with(5, 0), len3));
        CHECK(!try_decompress(with(5, 5), len3));
        CHECK(!try_decompress(with(5, 255), len3));
        CHECK(!try_decompress(with(6, 1), len3));
        CHECK(!try_decompress(with(7, 1), len3));
        CHECK(!try_decompress(with(12, 9), len3));       // num_blocks
        (void) try_decompress(with(16, 0), len3);        // block_size low byte: another size, may still be coherent
        auto zero_bs = good;
        std::memset(zero_bs.data() + 16, 0, 4);          // block_size 0
        CHECK(!try_decompress(zero_bs, len3));
        auto huge = good;
        std::memset(huge.data() + 12, 0xFF, 4);          // num_blocks 2^32-1
        CHECK(!try_decompress(huge, len3));
    }
    // every byte flipped: nothing crashes, nothing writes past the output; header and entries must be refused
    {
        int refused = 0, accepted = 0;
        for (std::size_t i = 0; i < good.size(); i += (i < cdc::kHeaderBytes + 16 * 4 ? 1 : 997)) {
            auto p = good;
            p[i] ^= 0xFF;
            const bool r = try_decompress(p, len3);
            refused += !r;
            accepted += r;
            bool structure = i < 16;                         // magic, version, typesize*, flags, raw_len, num_blocks
            for (const Ent& e : ents) structure = structure || (i >= e.at && i < e.at + 4);
            if (structure) CHECKM(!r, "flipped structural byte %zu accepted", i);
        }
        std::printf("  byte flips: %d refused, %d decoded (payload bytes carry no checksum at this layer)\n", refused, accepted);
        // XOR 1 on a structural byte
        for (const Ent& e : ents)   // every byte of every entry, flipped whole
            for (std::size_t i = e.at; i < e.at + 4; ++i) {
                auto p = good;
                p[i] ^= 0xFF;
                CHECKM(!try_decompress(p, len3), "entry byte %zu flipped accepted", i);
            }
        for (std::size_t i = 0; i < 20; ++i) {
            if (i == 5 || i >= 16) continue;               // typesize 1..4 and block_size stay coherent
            auto p = good;
            p[i] ^= 1;
            CHECKM(!try_decompress(p, len3), "byte %zu ^ 1 accepted", i);
        }
        for (const Ent& e : ents) {
            auto p = good;
            p[e.at] ^= 1;
            CHECKM(!try_decompress(p, len3), "entry at %zu ^ 1 accepted", e.at);
        }
    }
    // random mutations
    {
        std::mt19937 r(99);
        int accepted = 0;
        for (int it = 0; it < 1500; ++it) {
            auto p = good;
            const int k = 1 + (int) (r() % 4);
            for (int j = 0; j < k; ++j) p[r() % std::min<std::size_t>(p.size(), 2048)] = (std::uint8_t) r();
            accepted += try_decompress(p, len3);
        }
        std::printf("  1500 random mutations survived (%d still decoded)\n", accepted);
    }
    // random garbage with the magic on it
    {
        std::mt19937 r(5);
        for (int it = 0; it < 500; ++it) {
            std::vector<std::uint8_t> p(20 + r() % 200);
            for (auto& b : p) b = (std::uint8_t) r();
            std::memcpy(p.data(), "ACZ1", 4);
            p[4] = 1;
            p[5] = (std::uint8_t) (1 + r() % 4);
            p[6] = p[7] = 0;
            const std::uint32_t len = (std::uint32_t) (r() % 512), blocks = len ? 1 : 0;
            std::memcpy(p.data() + 8, &len, 4);
            std::memcpy(p.data() + 12, &blocks, 4);
            const std::uint32_t bsz = cdc::kBlockSize;
            std::memcpy(p.data() + 16, &bsz, 4);
            try_decompress(p, len);
        }
    }
    // LZ4 streams: a coherent one decodes, and the same with a bad offset / length is refused
    {
        // 12 literals "abcdefghijkl", a 4-byte match at offset OFF, then 12 closing literals "mnopqrstuvwx"
        auto stream = [](std::uint16_t off) {
            std::vector<std::uint8_t> s;
            s.push_back(0xC0);
            for (char c : std::string("abcdefghijkl")) s.push_back((std::uint8_t) c);
            s.push_back((std::uint8_t) off);
            s.push_back((std::uint8_t) (off >> 8));
            s.push_back(0xC0);
            for (char c : std::string("mnopqrstuvwx")) s.push_back((std::uint8_t) c);
            return s;
        };
        auto image = [&](const std::vector<std::uint8_t>& lz, std::uint32_t len, std::uint32_t entry_len) {
            std::vector<std::uint8_t> body;
            put32le(body, entry_len);
            body.insert(body.end(), lz.begin(), lz.end());
            return make_acz(1, len, len ? 1u : 0u, cdc::kBlockSize, body);
        };
        const auto ok_stream = stream(12);
        const std::string expect = "abcdefghijklabcdmnopqrstuvwx";
        std::vector<std::uint8_t> out;
        CHECK(try_decompress(image(ok_stream, 28, (std::uint32_t) ok_stream.size()), 28, &out));
        CHECK(std::string(out.begin(), out.end()) == expect);
        CHECK(!try_decompress(image(stream(0), 28, (std::uint32_t) ok_stream.size()), 28));      // offset 0
        CHECK(!try_decompress(image(stream(13), 28, (std::uint32_t) ok_stream.size()), 28));     // before the start of the block
        CHECK(!try_decompress(image(stream(0xFFFF), 28, (std::uint32_t) ok_stream.size()), 28)); // far out of range
        CHECK(!try_decompress(image(ok_stream, 27, (std::uint32_t) ok_stream.size()), 27));      // output too short for the stream
        CHECK(!try_decompress(image(ok_stream, 29, (std::uint32_t) ok_stream.size()), 29));      // stream ends before the output
        CHECK(!try_decompress(image(ok_stream, 28, 0), 28));                                     // an empty payload
        {   // literal run longer than the payload
            auto s = ok_stream;
            s[0] = 0xF0;
            CHECK(!try_decompress(image(s, 28, (std::uint32_t) s.size()), 28));
        }
        {   // entry length beyond the buffer
            CHECK(!try_decompress(image(ok_stream, 28, (std::uint32_t) ok_stream.size() + 1), 28));
            CHECK(!try_decompress(image(ok_stream, 28, (std::uint32_t) ok_stream.size() - 1), 28));
        }
        {   // a shuffled (typesize 4) stream of the same bytes decodes through the unshuffle
            std::vector<std::uint8_t> body;
            put32le(body, (std::uint32_t) ok_stream.size());
            body.insert(body.end(), ok_stream.begin(), ok_stream.end());
            auto img = make_acz(4, 28, 1, cdc::kBlockSize, body);
            std::vector<std::uint8_t> o2;
            CHECK(try_decompress(img, 28, &o2));
            std::string shuffled(expect), un(28, ' ');
            for (int b = 0; b < 4; ++b)
                for (int i = 0; i < 7; ++i) un[(std::size_t) (i * 4 + b)] = shuffled[(std::size_t) (b * 7 + i)];
            CHECK(std::string(o2.begin(), o2.end()) == un);
        }
        // a raw sub-block: the payload length is the sub-block's, and a reserved bit is refused
        {
            std::vector<std::uint8_t> body;
            put32le(body, 0x80000000u);
            for (int i = 0; i < 10; ++i) body.push_back((std::uint8_t) (i * 3));
            std::vector<std::uint8_t> o3;
            CHECK(try_decompress(make_acz(2, 10, 1, cdc::kBlockSize, body), 10, &o3));
            CHECK(o3.size() == 10 && o3[3] == 9);
            body[0] = 1;
            CHECK(!try_decompress(make_acz(2, 10, 1, cdc::kBlockSize, body), 10));
            body[0] = 0;
            body[3] = 0xC0;   // bit 30
            CHECK(!try_decompress(make_acz(2, 10, 1, cdc::kBlockSize, body), 10));
        }
    }
}

// ---- the .xsc folder
struct Key {
    std::int64_t start = 0;
    std::uint64_t hash = 0;
};
struct Cp {
    std::vector<std::int32_t> ids;
    std::vector<Key> imgs;
    std::uint64_t used = 0;
    std::vector<std::uint8_t> gdn, ple, tails, dead, block_pos;
    std::vector<Cp> stage_parts;
};
struct DBuf {
    std::vector<std::uint8_t> d;
    std::size_t size() const { return d.size(); }
    void resize(std::size_t n) { d.resize(n); }
    template <class F> bool visit(std::size_t at, std::size_t len, F&& f) const {
        return len == 0 || f((const std::uint8_t*) d.data() + at, len, at);
    }
    template <class F> bool visit(std::size_t at, std::size_t len, F&& f) {
        return len == 0 || f(d.data() + at, len, at);
    }
    bool read(std::uint8_t* dst, std::size_t at, std::size_t len) const {
        std::memcpy(dst, d.data() + at, len);
        return true;
    }
};
struct Kv {
    std::int32_t format = 0;
    std::int64_t cells = 0, heads = 0, head_dim = 0, page_size = 0, pooled_rows = 0, idx_dim = 0;
    DBuf k, v, k_scale, v_scale, pooled;
};
struct Image {
    std::array<std::int64_t, 18> geometry{};
    bool cvec = true;
    Cp live;
    std::vector<Cp> checkpoints;
    std::vector<Kv> kv;
};
struct Entry {
    fs::path path;
    Cp live;
    std::vector<Cp> checkpoints;
    bool cvec = true;
    std::size_t payload = 0;
};
struct Opts {
    fs::path dir;
    bool compress = false;
    std::string fingerprint = "zero-deps-test";
    std::size_t budget = std::size_t{1} << 30;
    std::chrono::seconds max_age{0};
    std::size_t checkpoints = 2;
    std::size_t stage_parts = 0;
};

bool same_cp(const Cp& a, const Cp& b) {
    auto same_keys = [](const std::vector<Key>& x, const std::vector<Key>& y) {
        if (x.size() != y.size()) return false;
        for (std::size_t i = 0; i < x.size(); ++i)
            if (x[i].start != y[i].start || x[i].hash != y[i].hash) return false;
        return true;
    };
    return a.ids == b.ids && same_keys(a.imgs, b.imgs) && a.used == b.used && a.gdn == b.gdn && a.ple == b.ple && a.tails == b.tails &&
           a.dead == b.dead && a.block_pos == b.block_pos && a.stage_parts.size() == b.stage_parts.size();
}
bool same_image(const Image& a, const Image& b) {
    if (a.geometry != b.geometry || a.cvec != b.cvec || !same_cp(a.live, b.live) || a.checkpoints.size() != b.checkpoints.size() ||
        a.kv.size() != b.kv.size())
        return false;
    for (std::size_t i = 0; i < a.checkpoints.size(); ++i)
        if (!same_cp(a.checkpoints[i], b.checkpoints[i])) return false;
    for (std::size_t i = 0; i < a.kv.size(); ++i) {
        const Kv& x = a.kv[i];
        const Kv& y = b.kv[i];
        if (x.format != y.format || x.cells != y.cells || x.heads != y.heads || x.head_dim != y.head_dim || x.page_size != y.page_size ||
            x.pooled_rows != y.pooled_rows || x.idx_dim != y.idx_dim || x.k.d != y.k.d || x.v.d != y.v.d ||
            x.k_scale.d != y.k_scale.d || x.v_scale.d != y.v_scale.d || x.pooled.d != y.pooled.d)
            return false;
    }
    return true;
}

Image make_image() {
    Image im;
    for (std::size_t i = 0; i < im.geometry.size(); ++i) im.geometry[i] = (std::int64_t) (100 + 7 * i);
    im.cvec = true;
    for (int i = 0; i < 100; ++i) im.live.ids.push_back((std::int32_t) (g_rng() % 50000));
    im.live.imgs = {{10, 0x1111222233334444ull}, {60, 0x5555666677778888ull}};
    im.live.used = 0;   // the live state's own use count is not stored (only a checkpoint's)
    im.live.gdn = gen_data(Kind::gdn32, 1536 * 1024 + 6);
    im.live.ple = gen_data(Kind::random, 3000);
    im.live.tails = gen_data(Kind::kv16, 9000);
    im.live.dead = gen_data(Kind::zero, 500);
    im.live.block_pos = gen_data(Kind::random, 64);
    auto cp = [&](std::size_t tokens, std::size_t images, std::uint64_t used) {
        Cp c;
        c.ids.assign(im.live.ids.begin(), im.live.ids.begin() + (std::ptrdiff_t) tokens);
        c.imgs.assign(im.live.imgs.begin(), im.live.imgs.begin() + (std::ptrdiff_t) images);
        c.used = used;
        c.gdn = gen_data(Kind::gdn32, 300 * 1024 + 1);
        c.ple = gen_data(Kind::random, 100);
        c.tails = gen_data(Kind::kv16, 2000);
        c.dead = gen_data(Kind::zero, 64);
        c.block_pos = gen_data(Kind::random, 16);
        return c;
    };
    im.checkpoints.push_back(cp(40, 1, 3));
    im.checkpoints.push_back(cp(80, 2, 5));
    auto layer = [&](std::int32_t format, std::size_t kv_bytes) {
        Kv kv;
        kv.format = format;
        kv.cells = 256; kv.heads = 4; kv.head_dim = 128; kv.page_size = 64; kv.pooled_rows = 8; kv.idx_dim = 16;
        const bool f16 = (format & 15) == 1;
        kv.k.d = gen_data(f16 ? Kind::kv16 : Kind::random, kv_bytes);
        kv.v.d = gen_data(f16 ? Kind::kv16 : Kind::zero, kv_bytes + 2);
        kv.k_scale.d = gen_data(Kind::random, 513);
        kv.v_scale.d = gen_data(Kind::zero, 0);
        kv.pooled.d = gen_data(Kind::gdn32, 300 * 1024);
        return kv;
    };
    im.kv.push_back(layer(1, 2 * 1024 * 1024 + 512 * 1024));    // FP16: two and a half 1 MiB chunks
    im.kv.push_back(layer(0, 700 * 1024));                      // not FP16: stored as it is
    im.kv.push_back(layer(17, 1024 * 1024 + 2));                // rotated FP16 (+16)
    return im;
}

// the engine's chain test is not needed here: nothing supersedes
bool holds_nothing(const Cp&, const std::vector<std::int32_t>&, const std::vector<Key>&, const std::vector<Cp>&) { return false; }

struct TempDir {
    fs::path path;
    TempDir() {
        std::error_code ec;
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path(ec) / ("archi_zero_deps_" + std::to_string(stamp) + "_" + std::to_string(std::rand()));
        fs::create_directories(path, ec);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

std::size_t folder_files(const fs::path& dir, const char* ext) {
    std::size_t n = 0;
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec))
        if (it->is_regular_file() && it->path().extension() == ext) ++n;
    return n;
}

void test_acz1_disk() {
    std::printf("[acz1_codec_and_disk] conversation files\n");
    TempDir tmp;
    CHECK(fs::is_directory(tmp.path));
    const Image image = make_image();
    const cd::Codec codec = cdc::make_codec(std::size_t{1} << 20, 1);

    std::uintmax_t packed_size = 0, plain_size = 0;
    for (bool compress : {true, false}) {
        Opts o;
        o.dir = tmp.path / (compress ? "packed" : "plain");
        o.compress = compress;
        std::string err;
        CHECKM(cd::prepare_folder(o, codec, err), "prepare_folder: %s", err.c_str());
        CHECK(fs::is_directory(o.dir));
        std::vector<Entry> entries;
        std::size_t folder_bytes = 0, written = 0;
        CHECKM(cd::save(o, entries, folder_bytes, image, codec, holds_nothing, written, err), "save(compress=%d): %s", (int) compress, err.c_str());
        CHECK(written > 0 && entries.size() == 1 && folder_files(o.dir, ".xsc") == 1 && folder_files(o.dir, ".tmp") == 0);
        if (entries.size() != 1) continue;
        CHECK(entries[0].path.extension() == ".xsc" && fs::exists(entries[0].path));
        const std::uintmax_t fsz = fs::file_size(entries[0].path);
        CHECK(fsz == written);
        (compress ? packed_size : plain_size) = fsz;
        CHECK(folder_bytes == fsz);

        // a fresh index of the folder sees the file
        std::vector<Entry> idx;
        cd::index_folder(o, idx);
        CHECK(idx.size() == 1);
        if (idx.size() != 1) continue;
        CHECK(idx[0].path == entries[0].path && idx[0].live.ids == image.live.ids && idx[0].cvec == image.cvec);
        CHECK(idx[0].live.imgs.size() == 2 && idx[0].live.imgs[1].start == 60 && idx[0].live.imgs[1].hash == 0x5555666677778888ull);
        CHECK(idx[0].checkpoints.size() == 2 && idx[0].checkpoints[0].ids.size() == 40 && idx[0].checkpoints[1].ids.size() == 80);
        CHECK(idx[0].checkpoints[0].imgs.size() == 1 && idx[0].checkpoints[1].imgs.size() == 2);
        CHECK(idx[0].checkpoints[0].used == 3 && idx[0].checkpoints[1].used == 5);
        CHECK(idx[0].payload == entries[0].payload);
        // another fingerprint does not see it
        {
            Opts other = o;
            other.fingerprint = "another-model";
            std::vector<Entry> none;
            cd::index_folder(other, none);
            CHECK(none.empty());
        }
        // load: every field equal
        Image loaded;
        CHECKM(cd::load(o, idx, 0, loaded, codec, err), "load(compress=%d): %s", (int) compress, err.c_str());
        CHECK(same_image(image, loaded));
        CHECK(idx.size() == 1 && fs::exists(entries[0].path));
        // saving the same conversation again replaces the file, not adds one
        CHECK(cd::save(o, entries, folder_bytes, image, codec, holds_nothing, written, err));
        CHECK(entries.size() == 1 && folder_files(o.dir, ".xsc") == 1);
        // the .xsc magic, version and codec tags
        {
            std::FILE* f = std::fopen(entries[0].path.string().c_str(), "rb");
            CHECK(f != nullptr);
            if (f) {
                char magic[4] = {};
                std::uint32_t version = 0;
                CHECK(std::fread(magic, 1, 4, f) == 4 && std::fread(&version, 4, 1, f) == 1);
                CHECK(std::memcmp(magic, "XSCV", 4) == 0 && version == 1);
                std::fclose(f);
            }
        }
        // touching moves the entry to the end; removing deletes the file
        cd::touch(idx, 0);
        const fs::path victim = idx[0].path;
        CHECK(cd::remove_file(idx, victim));
        CHECK(idx.empty() && folder_files(o.dir, ".xsc") == 0);
    }
    std::printf("  file sizes: packed %ju, plain %ju\n", packed_size, plain_size);
    CHECK(packed_size > 0 && plain_size > 0 && packed_size < plain_size);
    CHECKM((double) packed_size / (double) plain_size < 0.85, "the packed folder is smaller: %.3f", plain_size ? (double) packed_size / (double) plain_size : 0.0);

    // a codec that is not available refuses compression at open, and a packed file at load
    {
        Opts o;
        o.dir = tmp.path / "nocodec";
        o.compress = true;
        std::string err;
        const cd::Codec none;
        CHECK(!cd::prepare_folder(o, none, err) && !err.empty());
        Opts p;
        p.dir = tmp.path / "packed2";
        p.compress = true;
        CHECK(cd::prepare_folder(p, codec, err));
        std::vector<Entry> entries;
        std::size_t fb = 0, written = 0;
        CHECK(cd::save(p, entries, fb, image, codec, holds_nothing, written, err));
        std::vector<Entry> idx;
        cd::index_folder(p, idx);
        CHECK(idx.size() == 1);
        Image loaded;
        const bool ok = cd::load(p, idx, 0, loaded, none, err);
        CHECK(!ok && err.find("deleted") != std::string::npos && idx.empty() && folder_files(p.dir, ".xsc") == 0);
    }

    // an old-format file: well-formed .xsc whose compressed chunks hold an external library's bytes (header 0x02 0x01 ...)
    {
        Opts o;
        o.dir = tmp.path / "legacy";
        o.compress = true;
        std::string err;
        CHECK(cd::prepare_folder(o, codec, err));
        cd::Codec legacy = codec;
        legacy.compress_fn = [](int, const std::uint8_t* src, std::size_t len, std::uint8_t* dst, std::size_t cap) -> std::int64_t {
            if (len + 32 > cap) return -1;
            std::memset(dst, 0, 32);
            dst[0] = 0x02;
            dst[1] = 0x01;
            dst[2] = 0x21;
            dst[3] = 0x04;
            std::memcpy(dst + 32, src, len);
            return (std::int64_t) (len + 32);
        };
        std::vector<Entry> entries;
        std::size_t fb = 0, written = 0;
        CHECKM(cd::save(o, entries, fb, image, legacy, holds_nothing, written, err), "legacy save: %s", err.c_str());
        CHECK(entries.size() == 1 && folder_files(o.dir, ".xsc") == 1);
        std::vector<Entry> idx;
        cd::index_folder(o, idx);
        CHECK(idx.size() == 1);   // the header is fine; the body is not
        if (idx.size() == 1) {
            const fs::path path = idx[0].path;
            Image loaded;
            const bool ok = cd::load(o, idx, 0, loaded, codec, err);
            CHECK(!ok);
            CHECKM(err.find("deleted") != std::string::npos, "error: %s", err.c_str());
            CHECK(idx.empty() && !fs::exists(path) && folder_files(o.dir, ".xsc") == 0);
            // nothing of the refused image reaches the caller
            CHECK(loaded.kv.empty() && loaded.live.ids.empty());
        }
        std::vector<Entry> after;
        cd::index_folder(o, after);
        CHECK(after.empty());
    }

    // a damaged file: a flipped byte in the body is refused and deleted (the checksum), a cut file likewise
    {
        Opts o;
        o.dir = tmp.path / "damaged";
        o.compress = true;
        std::string err;
        CHECK(cd::prepare_folder(o, codec, err));
        for (int mode = 0; mode < 3; ++mode) {
            std::vector<Entry> entries;
            std::size_t fb = 0, written = 0;
            CHECK(cd::save(o, entries, fb, image, codec, holds_nothing, written, err));
            CHECK(entries.size() == 1);
            if (entries.size() != 1) break;
            const fs::path path = entries[0].path;
            std::vector<std::uint8_t> bytes((std::size_t) fs::file_size(path));
            {
                std::FILE* f = std::fopen(path.string().c_str(), "rb");
                CHECK(f != nullptr && std::fread(bytes.data(), 1, bytes.size(), f) == bytes.size());
                if (f) std::fclose(f);
            }
            if (mode == 0) bytes[bytes.size() / 2] ^= 0x40;
            if (mode == 1) bytes.resize(bytes.size() - 3);
            if (mode == 2) bytes.push_back(0);
            {
                std::FILE* f = std::fopen(path.string().c_str(), "wb");
                CHECK(f != nullptr && std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size());
                if (f) std::fclose(f);
            }
            std::vector<Entry> idx;
            cd::index_folder(o, idx);
            if (idx.size() != 1) continue;   // a damaged header is not indexed at all
            Image loaded;
            const bool ok = cd::load(o, idx, 0, loaded, codec, err);
            CHECKM(!ok, "damaged file (mode %d) loaded", mode);   // the body checksum or the length check refuses it
            CHECK(!fs::exists(path) && idx.empty());
            std::error_code ec;
            fs::remove(path, ec);
        }
    }

    // the folder is left clean
    {
        std::size_t left = 0;
        std::error_code ec;
        for (fs::recursive_directory_iterator it(tmp.path, ec), end; !ec && it != end; it.increment(ec))
            if (it->is_regular_file() && it->path().extension() == ".tmp") ++left;
        CHECK(left == 0);
    }
}

}  // namespace

int main() {
    std::printf("archi_zero_deps_test\n");
    archi::kernels::expert_swiglu_set_limit(0.f);
    struct Section { const char* name; void (*fn)(); };
    const Section sections[] = {
        {"traits_meta", test_traits_meta},
        {"from_float", test_from_float},
        {"to_float_and_vec_dot_all23", test_dot_all23},
        {"cross_parity_simd", test_cross_parity},
        {"native_dispatch_e2e", test_native_dispatch},
        {"acz1_codec", test_acz1_codec},
        {"acz1_disk", test_acz1_disk},
    };
    for (const Section& s : sections) {
        const int c0 = g_checks, f0 = g_fail;
        s.fn();
        std::printf("  -> %s: %d checks, %d failed\n", s.name, g_checks - c0, g_fail - f0);
    }
    std::printf("checks=%d failed=%d\n", g_checks, g_fail);
    if (g_fail != 0) {
        std::printf("FAIL\n");
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
