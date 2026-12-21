// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// tests/archi_m5_mxfp4_cpu_test.cpp - Mistral 5 Nano (NemoChonk) CPU MXFP4 GEMV unit tests:
//   1. dequant: one-hot dot == dequantize_row_mxfp4_cpu bit-exactly (scalar / AVX2 / AVX-512) for e = 0..254
//   2. e8m0 boundaries (0, 1, 2, 127, 254) dot parity
//   3. GEMV K = 64 / 768 / 1536, N = 1..128 (+ sub-range r0 > 0, padded row stride) vs ds4_mxfp4::mxfp4_gemv_cpu
//   4. m5_clamped_squared_relu boundaries (-5, 0, 1, 16, 100)
//   5. expert_ffn (D_lat = 768, F_exp = 1536) parity, accumulate on/off
//   6. ARCHI_FORCE_AVX2 / ARCHI_CPU_FORCE_ISA / ARCHI_FORCE_CPU_ISA dispatch override
// Scalar path must be 0-ULP vs the reference; SIMD paths use the conditioned relative error
//   |y - y_ref| / max(sum_i |w_i * x_i|, FLT_MIN) < 1e-5   (robust to cancellation in the reference sum).
// AVX-512 checks run only when the CPU passes the CPUID/XCR0 probe (otherwise reported as SKIP).
//
// Build (generic TU at x86-64-v3, AVX-512 code only in the dedicated TU):
//   icx -O2 -march=x86-64-v3 -std=c++20 -Iown -c tests/archi_m5_mxfp4_cpu_test.cpp
//   icx -O2 -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vbmi -mfma -std=c++20 -Iown
//       -c own/m5/kernels/cpu/m5_mxfp4_avx512.cpp

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "m5/kernels/cpu/m5_mxfp4_cpu.hpp"

namespace {

int g_fail = 0;
int g_pass = 0;

#define CHECK(cond, ...)                                                    \
    do {                                                                    \
        if (cond) {                                                         \
            ++g_pass;                                                       \
        } else {                                                            \
            ++g_fail;                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s | ", __FILE__, __LINE__, #cond); \
            std::fprintf(stderr, __VA_ARGS__);                              \
            std::fprintf(stderr, "\n");                                     \
        }                                                                   \
    } while (0)

namespace mx = archi_own::ds4_mxfp4;
namespace m5 = archi_own::m5_cpu;

constexpr double kTol = 1e-5;

void set_env(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v != nullptr ? v : "");
#else
    if (v != nullptr) setenv(k, v, 1); else unsetenv(k);
#endif
}

struct EnvSaver {
    std::string name;
    bool had = false;
    std::string val;
    explicit EnvSaver(const char* n) : name(n) {
        const char* v = std::getenv(n);
        had = (v != nullptr);
        if (had) val = v;
    }
    ~EnvSaver() { set_env(name.c_str(), had ? val.c_str() : nullptr); }
};

void clear_force_env() {
    set_env("ARCHI_FORCE_AVX2", nullptr);
    set_env("ARCHI_CPU_FORCE_ISA", nullptr);
    set_env("ARCHI_FORCE_CPU_ISA", nullptr);
}

/// Random raw blocks: every nibble pattern reachable, e drawn from [e_lo, e_hi].
std::vector<uint8_t> random_rows(std::mt19937& rng, uint32_t N, uint32_t K, size_t row_bytes, int e_lo, int e_hi) {
    std::vector<uint8_t> w((size_t) N * row_bytes, 0xA5u);  // padding bytes (if any) are garbage on purpose
    std::uniform_int_distribution<int> de(e_lo, e_hi), dq(0, 255);
    const uint32_t nb = K / 32u;
    for (uint32_t r = 0; r < N; ++r) {
        for (uint32_t b = 0; b < nb; ++b) {
            uint8_t* blk = w.data() + (size_t) r * row_bytes + (size_t) b * 17u;
            blk[0] = (uint8_t) de(rng);
            for (int j = 0; j < 16; ++j) blk[1 + j] = (uint8_t) dq(rng);
        }
    }
    return w;
}

std::vector<float> random_vec(std::mt19937& rng, uint32_t n, float scale) {
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng) * scale;
    return v;
}

/// sum_i |w_i * x_i| (double) for the conditioned relative error.
double abs_dot(const uint8_t* row, const float* x, uint32_t K) {
    std::vector<float> wd(K);
    mx::dequantize_row_mxfp4_cpu(row, wd.data(), K);
    double s = 0.0;
    for (uint32_t i = 0; i < K; ++i) s += std::fabs((double) wd[i] * (double) x[i]);
    return s;
}

double cond_rel(float y, float ref, double scale) {
    return std::fabs((double) y - (double) ref) / std::max(scale, (double) FLT_MIN);
}

uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

// ---------------------------------------------------------------------------------------------------------------------

void test_dequant(bool has512) {
    std::mt19937 rng(1234);
    std::vector<uint8_t> blk(17);
    std::vector<float> ref(32), x(32, 0.0f);
    int mism_s = 0, mism_a2 = 0, mism_a5 = 0;
    for (int e = 0; e <= 254; ++e) {
        // e >= 253: |v| >= 4 overflows to inf (4 * 2^126 = 2^128), and inf * 0 = NaN would poison the one-hot dot,
        // so restrict nibbles to indices {0..3, 8..11} (|v| <= 3) there. e = 255 (NaN in OCP MX) is not tested.
        const uint8_t qmask = (e >= 253) ? 0xBBu : 0xFFu;
        for (int rep = 0; rep < 4; ++rep) {
            blk[0] = (uint8_t) e;
            for (int j = 0; j < 16; ++j)
                blk[1 + j] = (uint8_t) ((rep == 0 ? (j | (j << 4)) : (rng() & 0xFFu)) & qmask);
            mx::dequantize_row_mxfp4_cpu(blk.data(), ref.data(), 32);
            for (int k = 0; k < 32; ++k) {
                std::fill(x.begin(), x.end(), 0.0f);
                x[k] = 1.0f;
                if (f2u(m5::m5_mxfp4_dot_f32_scalar(blk.data(), x.data(), 32)) != f2u(ref[k]) && ref[k] != 0.0f) ++mism_s;
                if (m5::m5_mxfp4_dot_f32_avx2(blk.data(), x.data(), 32) != ref[k]) ++mism_a2;
                if (has512 && m5::m5_mxfp4_dot_f32_avx512(blk.data(), x.data(), 32) != ref[k]) ++mism_a5;
            }
        }
    }
    CHECK(mism_s == 0, "scalar one-hot mismatches=%d", mism_s);
    CHECK(mism_a2 == 0, "avx2 one-hot mismatches=%d", mism_a2);
    CHECK(mism_a5 == 0, "avx512 one-hot mismatches=%d", mism_a5);

    // split-half order sanity: qs[0] = 0x71 -> w[0] = kValues[1], w[16] = kValues[7] (with e = 128 -> d = 1).
    std::fill(blk.begin(), blk.end(), 0);
    blk[0] = 128;
    blk[1] = 0x71;
    mx::dequantize_row_mxfp4_cpu(blk.data(), ref.data(), 32);
    CHECK(ref[0] == 1.0f && ref[16] == 12.0f && ref[1] == 0.0f, "split-half ref[0]=%g ref[16]=%g", ref[0], ref[16]);
    std::fill(x.begin(), x.end(), 0.0f);
    x[16] = 1.0f;
    CHECK(m5::m5_mxfp4_dot_f32(blk.data(), x.data(), 32) == 12.0f, "dispatch split-half [16]");
}

void test_e8m0_boundaries(bool has512) {
    const int es[] = {0, 1, 2, 127, 254};
    // x scale keeps every product normal & finite: e=0/1 weights are 2^-128/2^-127 (subnormal), e=254 is 2^126.
    const float xs[] = {0x1p100f, 0x1p100f, 0x1p100f, 1.0f, 0x1p-20f};
    std::mt19937 rng(77);
    const uint32_t K = 256;
    for (int i = 0; i < 5; ++i) {
        const uint32_t expected_bits = (es[i] < 2) ? (0x00200000u << es[i]) : ((uint32_t) (es[i] - 1) << 23);
        CHECK(f2u(mx::e8m0_to_fp32_half((uint8_t) es[i])) == expected_bits,
              "e8m0_to_fp32_half(%d)", es[i]);
        auto w = random_rows(rng, 1, K, mx::mxfp4_row_bytes(K), es[i], es[i]);
        if (es[i] >= 253) {  // keep |v| <= 3 so 2^126 * v stays finite (see test_dequant)
            for (uint32_t b = 0; b < K / 32u; ++b)
                for (int j = 0; j < 16; ++j) w[(size_t) b * 17u + 1u + j] &= 0xBBu;
        }
        auto x = random_vec(rng, K, xs[i]);
        float ref = 0.0f;
        mx::mxfp4_gemv_cpu(w.data(), mx::mxfp4_row_bytes(K), x.data(), &ref, 1, 1, K, K, 1, false);
        const double sc = abs_dot(w.data(), x.data(), K);
        const float s = m5::m5_mxfp4_dot_f32_scalar(w.data(), x.data(), K);
        const float a2 = m5::m5_mxfp4_dot_f32_avx2(w.data(), x.data(), K);
        CHECK(f2u(s) == f2u(ref), "e=%d scalar %.9g vs ref %.9g", es[i], s, ref);
        CHECK(std::isfinite(ref) && cond_rel(a2, ref, sc) < kTol, "e=%d avx2 rel=%.3g", es[i], cond_rel(a2, ref, sc));
        if (has512) {
            const float a5 = m5::m5_mxfp4_dot_f32_avx512(w.data(), x.data(), K);
            CHECK(cond_rel(a5, ref, sc) < kTol, "e=%d avx512 rel=%.3g", es[i], cond_rel(a5, ref, sc));
        }
    }
}

void test_gemv(bool has512) {
    std::mt19937 rng(4242);
    const uint32_t Ks[] = {64, 768, 1536};
    const uint32_t Ns[] = {1, 2, 3, 4, 5, 7, 8, 9, 16, 31, 33, 64, 100, 127, 128};
    double worst2 = 0.0, worst5 = 0.0, worstd = 0.0;
    for (uint32_t K : Ks) {
        for (uint32_t N : Ns) {
            for (int pad = 0; pad < 2; ++pad) {
                const size_t rb = mx::mxfp4_row_bytes(K) + (pad ? 13u : 0u);
                auto w = random_rows(rng, N, K, rb, 110, 135);
                auto x = random_vec(rng, K, 1.0f);
                std::vector<float> ref(N), y(N, -7.0f), y5(N, -7.0f);
                mx::mxfp4_gemv_cpu(w.data(), rb, x.data(), ref.data(), 1, N, K, K, N, false);
                m5::m5_mxfp4_gemv_rows(w.data(), rb, x.data(), y.data(), 0, N, K);
                if (has512) m5::m5_mxfp4_gemv_rows_avx512(w.data(), rb, x.data(), y5.data(), 0, N, K);
                for (uint32_t r = 0; r < N; ++r) {
                    const uint8_t* row = w.data() + (size_t) r * rb;
                    const double sc = abs_dot(row, x.data(), K);
                    const float s = m5::m5_mxfp4_dot_f32_scalar(row, x.data(), K);
                    CHECK(f2u(s) == f2u(ref[r]), "K=%u N=%u r=%u scalar not 0-ULP", K, N, r);
                    worst2 = std::max(worst2, cond_rel(m5::m5_mxfp4_dot_f32_avx2(row, x.data(), K), ref[r], sc));
                    worstd = std::max(worstd, cond_rel(y[r], ref[r], sc));
                    if (has512) worst5 = std::max(worst5, cond_rel(y5[r], ref[r], sc));
                }
                // Sub-range: rows outside [r0, r1) must stay untouched.
                if (N >= 3) {
                    std::vector<float> ys(N, -3.0f);
                    const uint32_t r0 = 1, r1 = N - 1;
                    m5::m5_mxfp4_gemv_rows(w.data(), rb, x.data(), ys.data(), r0, r1, K);
                    CHECK(ys[0] == -3.0f && ys[N - 1] == -3.0f, "K=%u N=%u sub-range wrote outside", K, N);
                    for (uint32_t r = r0; r < r1; ++r) {
                        CHECK(ys[r] == y[r], "K=%u N=%u sub-range r=%u differs from full", K, N, r);
                    }
                }
            }
        }
    }
    std::printf("  gemv worst cond-rel: avx2=%.3g dispatch=%.3g avx512=%s%.3g\n", worst2, worstd,
                has512 ? "" : "(skip)", worst5);
    CHECK(worst2 < kTol, "gemv avx2 worst=%.3g", worst2);
    CHECK(worstd < kTol, "gemv dispatch worst=%.3g", worstd);
    CHECK(worst5 < kTol, "gemv avx512 worst=%.3g", worst5);

    // Guards: null pointers / undersized stride / empty range are no-ops.
    std::vector<float> y(4, 5.0f), x(64, 1.0f);
    std::vector<uint8_t> w(4 * 34, 0x11);
    m5::m5_mxfp4_gemv_rows(nullptr, 34, x.data(), y.data(), 0, 4, 64);
    m5::m5_mxfp4_gemv_rows(w.data(), 33, x.data(), y.data(), 0, 4, 64);
    m5::m5_mxfp4_gemv_rows(w.data(), 34, x.data(), y.data(), 3, 3, 64);
    CHECK(y[0] == 5.0f && y[3] == 5.0f, "guard no-op violated");
    CHECK(m5::m5_mxfp4_dot_f32(nullptr, x.data(), 64) == 0.0f, "null row dot");
    CHECK(m5::m5_mxfp4_dot_f32(w.data(), x.data(), 16) == 0.0f, "K < 32 dot");
}

void test_csrelu() {
    auto ref = [](double x, double c) { if (x <= 0) return 0.0; const double y = c * std::tanh(x / c); return y * y; };
    const float xs[] = {-5.0f, 0.0f, 1.0f, 16.0f, 100.0f};
    for (float x : xs) {
        const double r = ref(x, 16.0);
        const float v = m5::m5_clamped_squared_relu(x);
        const double rel = (r == 0.0) ? std::fabs((double) v) : std::fabs(v - r) / r;
        CHECK(rel < 1e-6, "csrelu(%g)=%.9g ref=%.9g", x, v, r);
    }
    CHECK(m5::m5_clamped_squared_relu(-5.0f) == 0.0f, "csrelu(-5) != 0");
    CHECK(m5::m5_clamped_squared_relu(0.0f) == 0.0f, "csrelu(0) != 0");
    CHECK(m5::m5_clamped_squared_relu(-0.0f) == 0.0f, "csrelu(-0) != 0");
    CHECK(m5::m5_clamped_squared_relu(100.0f) < 256.0f && m5::m5_clamped_squared_relu(1e30f) <= 256.0f,
          "csrelu upper bound");
    CHECK(m5::m5_clamped_squared_relu(NAN) == 0.0f, "csrelu(NaN) != 0");
    CHECK(m5::m5_clamped_squared_relu(3.0f, 4.0f) < m5::m5_clamped_squared_relu(3.0f, 16.0f), "clamp_scale effect");
    float prev = 0.0f;
    bool mono = true;
    for (int i = 1; i <= 2000; ++i) {
        const float v = m5::m5_clamped_squared_relu(0.05f * (float) i);
        if (v < prev) mono = false;
        prev = v;
    }
    CHECK(mono, "csrelu not monotonic");
}

void test_expert_ffn(bool has512) {
    const uint32_t D = 768, F = 1536;
    const size_t up_rb = mx::mxfp4_row_bytes(D), dn_rb = mx::mxfp4_row_bytes(F);
    std::mt19937 rng(9001);
    auto up = random_rows(rng, F, D, up_rb, 118, 124);
    auto dn = random_rows(rng, D, F, dn_rb, 116, 122);
    auto x = random_vec(rng, D, 1.0f);
    auto base = random_vec(rng, D, 0.5f);
    const float wt = 0.375f, cs = 16.0f;

    // Reference: scalar mxfp4_gemv_cpu + activation (double-checked scale for conditioned error).
    std::vector<float> hid_ref(F), out_ref(D);
    mx::mxfp4_gemv_cpu(up.data(), up_rb, x.data(), hid_ref.data(), 1, F, D, D, F, false);
    for (auto& h : hid_ref) h = m5::m5_clamped_squared_relu(h, cs);
    mx::mxfp4_gemv_cpu(dn.data(), dn_rb, hid_ref.data(), out_ref.data(), 1, D, F, F, D, false);
    std::vector<double> scale(D);
    for (uint32_t d = 0; d < D; ++d) scale[d] = std::fabs(wt) * abs_dot(dn.data() + (size_t) d * dn_rb, hid_ref.data(), F);

    auto check = [&](const char* tag, auto&& fn) {
        for (int acc = 0; acc < 2; ++acc) {
            std::vector<float> hid(F, NAN), out = base;
            fn(hid.data(), out.data(), acc != 0);
            double worst = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                const float r = (acc ? base[d] : 0.0f) + wt * out_ref[d];
                worst = std::max(worst, cond_rel(out[d], r, scale[d] + (acc ? std::fabs(base[d]) : 0.0)));
            }
            std::printf("  expert_ffn %-8s accumulate=%d worst cond-rel=%.3g\n", tag, acc, worst);
            CHECK(worst < kTol, "expert_ffn %s acc=%d worst=%.3g", tag, acc, worst);
        }
    };
    check("dispatch", [&](float* h, float* o, bool a) {
        m5::m5_mxfp4_expert_ffn(up.data(), up_rb, dn.data(), dn_rb, x.data(), h, o, D, F, wt, cs, a);
    });
    {
        EnvSaver s1("ARCHI_FORCE_AVX2");
        set_env("ARCHI_FORCE_AVX2", "1");
        check("avx2", [&](float* h, float* o, bool a) {
            m5::m5_mxfp4_expert_ffn(up.data(), up_rb, dn.data(), dn_rb, x.data(), h, o, D, F, wt, cs, a);
        });
    }
    if (has512) {
        check("avx512", [&](float* h, float* o, bool a) {
            m5::m5_mxfp4_expert_ffn_avx512(up.data(), up_rb, dn.data(), dn_rb, x.data(), h, o, D, F, wt, cs, a);
        });
    }
    // Guard: undersized stride leaves output untouched.
    std::vector<float> hid(F), out = base;
    m5::m5_mxfp4_expert_ffn(up.data(), up_rb - 1, dn.data(), dn_rb, x.data(), hid.data(), out.data(), D, F, wt);
    CHECK(out == base, "expert_ffn guard wrote output");
}

void test_expert_ffn_batch(bool has512) {
    const uint32_t D = 256, F = 512;
    const size_t up_rb = mx::mxfp4_row_bytes(D), dn_rb = mx::mxfp4_row_bytes(F);
    std::mt19937 rng(20261218);
    auto up = random_rows(rng, F, D, up_rb, 118, 124);
    auto dn = random_rows(rng, D, F, dn_rb, 116, 122);
    const uint32_t Ms[] = {1, 2, 4, 7, 16, 33};
    const float cs = 16.0f;

    auto run_mode = [&](const char* tag, bool force_avx2) {
        EnvSaver s1("ARCHI_FORCE_AVX2");
        if (force_avx2) set_env("ARCHI_FORCE_AVX2", "1");
        else clear_force_env();

        double worst_rel = 0.0;
        for (uint32_t M : Ms) {
            std::vector<std::vector<float>> xs(M), bases(M), refs(M), outs(M);
            std::vector<float> ws(M);
            std::vector<const float*> x_ptrs(M);
            std::vector<float*> o_ptrs(M);
            std::vector<float> hid_single(F);
            for (uint32_t m = 0; m < M; ++m) {
                xs[m] = random_vec(rng, D, 1.0f);
                bases[m] = random_vec(rng, D, 0.25f);
                ws[m] = 0.2f + 0.05f * (float) (m % 7u);
                refs[m] = bases[m];
                m5::m5_mxfp4_expert_ffn(up.data(), up_rb, dn.data(), dn_rb,
                                        xs[m].data(), hid_single.data(), refs[m].data(),
                                        D, F, ws[m], cs, /*accumulate=*/true);
                outs[m] = bases[m];
                x_ptrs[m] = xs[m].data();
                o_ptrs[m] = outs[m].data();
            }
            std::vector<float> hid_batch((size_t) std::min(M, 8u) * F, NAN);
            m5::m5_mxfp4_expert_ffn_batch(up.data(), up_rb, dn.data(), dn_rb,
                                          x_ptrs.data(), ws.data(), o_ptrs.data(),
                                          hid_batch.data(), M, D, F, cs, /*accumulate=*/true);
            for (uint32_t m = 0; m < M; ++m) {
                double norm = 0.0;
                for (uint32_t d = 0; d < D; ++d) norm = std::max(norm, (double) std::fabs(refs[m][d]));
                for (uint32_t d = 0; d < D; ++d) {
                    const double rel = std::fabs((double) outs[m][d] - (double) refs[m][d]) / std::max(norm, 1e-6);
                    worst_rel = std::max(worst_rel, rel);
                }
            }
        }
        std::printf("  expert_ffn_batch %-8s (M=1,2,4,7,16,33) worst rel=%.3g\n", tag, worst_rel);
        CHECK(worst_rel <= 1e-6, "expert_ffn_batch %s worst_rel=%.3g > 1e-6", tag, worst_rel);
    };

    run_mode("avx2", true);
    if (has512) run_mode("avx512", false);
}

void test_vec_tanh_and_csrelu(bool has512) {
    // Test vectorized tanh (max |err| < 5e-7 vs double std::tanh) and vectorized csrelu (< 1e-6 rel)
    // across [-12, 12], saturation +/-100, and non-multiple-of-16 lengths (n = 1, 7, 15, 16, 17, 63, 4096).
    const uint32_t Ns[] = {1u, 7u, 15u, 16u, 17u, 63u, 4096u};
    double worst_tanh_a2 = 0.0, worst_tanh_a5 = 0.0;
    double worst_cs_a2 = 0.0, worst_cs_a5 = 0.0;
    for (uint32_t n : Ns) {
        std::vector<float> in(n), out_a2(n, NAN), out_a5(n, NAN);
        for (uint32_t i = 0; i < n; ++i) {
            if (i == 0u) in[i] = 0.0f;
            else if (i == 1u) in[i] = -0.0f;
            else if (i == 2u) in[i] = 100.0f;
            else if (i == 3u) in[i] = -100.0f;
            else in[i] = -12.0f + 24.0f * (float) i / (float) std::max(n, 4u);
        }
        m5::m5_fast_tanh_vec_avx2(in.data(), out_a2.data(), n);
        if (has512) m5::m5_fast_tanh_vec_avx512(in.data(), out_a5.data(), n);
        for (uint32_t i = 0; i < n; ++i) {
            const double ref = std::tanh((double) in[i]);
            worst_tanh_a2 = std::max(worst_tanh_a2, std::fabs((double) out_a2[i] - ref));
            if (has512) worst_tanh_a5 = std::max(worst_tanh_a5, std::fabs((double) out_a5[i] - ref));
        }

        // Vectorized csrelu (clamp_scale = 16.0f) across [-20, 200]
        std::vector<float> cs_a2(n), cs_a5(n);
        for (uint32_t i = 0; i < n; ++i) {
            const float x = -20.0f + 220.0f * (float) i / (float) std::max(n, 2u);
            cs_a2[i] = x;
            cs_a5[i] = x;
        }
        m5::m5_csrelu_vec_avx2(cs_a2.data(), n, 16.0f);
        if (has512) m5::m5_csrelu_vec_avx512(cs_a5.data(), n, 16.0f);
        for (uint32_t i = 0; i < n; ++i) {
            const float x = -20.0f + 220.0f * (float) i / (float) std::max(n, 2u);
            const double r = (x <= 0.0f) ? 0.0 : std::pow(16.0 * std::tanh((double) x / 16.0), 2.0);
            const double d2 = (r == 0.0) ? std::fabs((double) cs_a2[i]) : std::fabs((double) cs_a2[i] - r) / r;
            worst_cs_a2 = std::max(worst_cs_a2, d2);
            if (has512) {
                const double d5 = (r == 0.0) ? std::fabs((double) cs_a5[i]) : std::fabs((double) cs_a5[i] - r) / r;
                worst_cs_a5 = std::max(worst_cs_a5, d5);
            }
        }
    }
    std::printf("  vec_tanh max abs_err: avx2=%.3g avx512=%s%.3g | vec_csrelu max rel: avx2=%.3g avx512=%s%.3g\n",
                worst_tanh_a2, has512 ? "" : "(skip)", worst_tanh_a5,
                worst_cs_a2, has512 ? "" : "(skip)", worst_cs_a5);
    CHECK(worst_tanh_a2 < 5e-7, "vec_tanh avx2 err=%.3g >= 5e-7", worst_tanh_a2);
    CHECK(worst_tanh_a5 < 5e-7, "vec_tanh avx512 err=%.3g >= 5e-7", worst_tanh_a5);
    CHECK(worst_cs_a2 < 1e-6, "vec_csrelu avx2 rel=%.3g >= 1e-6", worst_cs_a2);
    CHECK(worst_cs_a5 < 1e-6, "vec_csrelu avx512 rel=%.3g >= 1e-6", worst_cs_a5);
}

void test_force_avx2(bool has512) {
    EnvSaver s1("ARCHI_FORCE_AVX2"), s2("ARCHI_CPU_FORCE_ISA"), s3("ARCHI_FORCE_CPU_ISA");
    std::mt19937 rng(555);
    const uint32_t K = 1536;
    auto w = random_rows(rng, 1, K, mx::mxfp4_row_bytes(K), 110, 135);
    auto x = random_vec(rng, K, 1.0f);
    const float a2 = m5::m5_mxfp4_dot_f32_avx2(w.data(), x.data(), K);

    struct Case { const char* k; const char* v; bool forces; };
    const Case cases[] = {
        {"ARCHI_FORCE_AVX2", "1", true},
        {"ARCHI_CPU_FORCE_ISA", "avx2", true},
        {"ARCHI_FORCE_CPU_ISA", "avx2", true},
        {"ARCHI_FORCE_AVX2", "0", false},
        {"ARCHI_CPU_FORCE_ISA", "avx512", false},
    };
    for (const Case& c : cases) {
        clear_force_env();
        set_env(c.k, c.v);
        const bool probe = m5::cpu_has_avx512_m5();
        CHECK(probe == (c.forces ? false : has512), "%s=%s probe=%d", c.k, c.v, (int) probe);
        if (c.forces) {
            const float d = m5::m5_mxfp4_dot_f32(w.data(), x.data(), K);
            CHECK(f2u(d) == f2u(a2), "%s=%s dispatch not bit-identical to AVX2 path", c.k, c.v);
        }
    }
    clear_force_env();
    CHECK(m5::cpu_has_avx512_m5() == has512, "probe not restored after clearing env");
}

}  // namespace

int main() {
    // Probe with overrides cleared (restored afterwards) to learn the real hardware capability.
    bool has512 = false;
    {
        EnvSaver s1("ARCHI_FORCE_AVX2"), s2("ARCHI_CPU_FORCE_ISA"), s3("ARCHI_FORCE_CPU_ISA");
        clear_force_env();
        has512 = m5::cpu_has_avx512_m5();
    }
    clear_force_env();  // tests below control the overrides explicitly
    std::printf("archi_m5_mxfp4_cpu_test: AVX-512 (F/BW/VL/DQ/VBMI) %s\n", has512 ? "AVAILABLE" : "not available -> SKIP");
#if !(defined(__AVX2__) && defined(__FMA__))
    std::printf("  NOTE: test TU built without AVX2/FMA -> m5_mxfp4_dot_f32_avx2 is the scalar fallback\n");
#endif
    test_dequant(has512);
    test_e8m0_boundaries(has512);
    test_gemv(has512);
    test_csrelu();
    test_vec_tanh_and_csrelu(has512);
    test_expert_ffn(has512);
    test_expert_ffn_batch(has512);
    test_force_avx2(has512);
    std::printf("archi_m5_mxfp4_cpu_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
