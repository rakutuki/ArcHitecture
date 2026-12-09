// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/runtime/test_m22_phase22_own.cpp - Phase 22 pure-MIT host unit test (CPU only, no engine / SYCL queue / GPU).
// Covers the Phase 22 own/ modules: float bits + canon q8, rope math, kernel ABI types, n-gram PLE (hash, 7 formats, mock
// table core), scalar dequantizers, GGUF split / reader / model spec, aux-CPU and pool-core planning, window sets, the
// conversation buffer / cache / disk match, exchange storage, KVA config, VMM range mapping and the three iface helper
// headers that the thin include/strata headers forward to.
#define ARCHI_NGRAM_PLE_WITH_TABLE 1

#include "kernels/b70_float_bits.hpp"
#include "kernels/b70_kernel_abi_types.hpp"
#include "kernels/b70_rope_math.hpp"
#include "kernels/cpu/pool_cores_b70.hpp"
#include "kernels/kernel_iface_helpers_b70.hpp"
#include "kernels/ngram_ple_b70.hpp"
#include "memory/exchange_storage_b70.hpp"
#include "memory/vmm_b70.hpp"
#include "runtime/aux_cpus_b70.hpp"
#include "runtime/conversation_buffer_b70.hpp"
#include "runtime/conversation_cache_b70.hpp"
#include "runtime/conversation_disk_iface_b70.hpp"
#include "runtime/host_iface_helpers_b70.hpp"
#include "runtime/kva_b70.hpp"
#include "runtime/verify_helpers_b70.hpp"
#include "spec/spec_iface_helpers_b70.hpp"
#include "spec/window_set_b70.hpp"
#include "weights/dequant_b70.hpp"
#include "weights/gguf_reader_b70.hpp"
#include "weights/gguf_split_b70.hpp"
#include "weights/model_spec_b70.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

static int g_passed = 0, g_failed = 0;
static void check(bool c, const char* what, int line) {
    if (c) ++g_passed;
    else { ++g_failed; std::fprintf(stderr, "FAIL [m22] line %d: %s\n", line, what); }
}
#define CHECK(c) check((c), #c, __LINE__)
#define CHECK_NEAR(a, b, tol) check(std::fabs((double) (a) - (double) (b)) <= (double) (tol), #a " ~ " #b, __LINE__)

namespace ak = archi::kernels;
namespace aw = archi::weights;

// x * 2^e built from the exponent bits. Exact for normal results (all e used here are in [-30, +8]),
// and avoids the CRT import (__imp_ldexpf) that std::ldexp(float, int) pulls in on icx 2026.0 non-SYCL links.
static inline float ldexp_exact(float x, int e) {
    uint32_t bits = static_cast<uint32_t>(127 + e) << 23;
    float p = 0.0f;
    std::memcpy(&p, &bits, sizeof(p));
    return x * p;
}
namespace ar = archi::runtime;
namespace as = archi::spec;
namespace am = archi::memory;

static void set_env(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1); else unsetenv(k);
#endif
}

static uint16_t f16_bits_of(float f) { return ak::f16_from_f32(f); }

// ===================================================================================================================
// Wave 1: b70_float_bits.hpp
// ===================================================================================================================
static void test_float_bits() {
    // FP16 exhaustive roundtrip: every non-NaN input maps to f32 and back to the same bits; every NaN stays a NaN.
    int bad_rt = 0, bad_nan = 0, bad_sign = 0;
    for (uint32_t h = 0; h < 65536; ++h) {
        const uint16_t hb = (uint16_t) h;
        const float f = ak::f32_from_f16(hb);
        const bool is_nan = (hb & 0x7C00u) == 0x7C00u && (hb & 0x3FFu) != 0;
        if (is_nan) {
            if (!std::isnan(f) || (f16_bits_of(f) & 0x7C00u) != 0x7C00u || (f16_bits_of(f) & 0x3FFu) == 0) ++bad_nan;
        } else if (f16_bits_of(f) != hb) {
            ++bad_rt;
        }
        if (std::signbit(f) != ((hb & 0x8000u) != 0)) ++bad_sign;
    }
    CHECK(bad_rt == 0);
    CHECK(bad_nan == 0);
    CHECK(bad_sign == 0);

    // edges
    CHECK(f16_bits_of(0.0f) == 0x0000);
    CHECK(f16_bits_of(-0.0f) == 0x8000);
    CHECK(f16_bits_of(1.0f) == 0x3C00);
    CHECK(f16_bits_of(-2.0f) == 0xC000);
    CHECK(f16_bits_of(65504.0f) == 0x7BFF);
    CHECK(f16_bits_of(65520.0f) == 0x7C00);               // rounds up to inf
    CHECK(f16_bits_of(1e30f) == 0x7C00);                  // finite overflow saturates to inf, not NaN
    CHECK(f16_bits_of(-1e30f) == 0xFC00);
    CHECK(f16_bits_of(HUGE_VALF) == 0x7C00);
    CHECK(f16_bits_of(-HUGE_VALF) == 0xFC00);
    CHECK((f16_bits_of(std::nanf("")) & 0x7E00u) == 0x7E00u);
    CHECK(f16_bits_of(ldexp_exact(1.0f, -24)) == 0x0001);  // smallest subnormal
    CHECK(f16_bits_of(ldexp_exact(1.0f, -25)) == 0x0000);  // tie to even -> 0
    CHECK(f16_bits_of(ldexp_exact(3.0f, -25)) == 0x0002);  // tie to even -> 2
    CHECK(f16_bits_of(ldexp_exact(1.0f, -26)) == 0x0000);
    CHECK(f16_bits_of(ldexp_exact(1.0f, -14)) == 0x0400);  // smallest normal
    CHECK(f16_bits_of(-ldexp_exact(1.0f, -30)) == 0x8000); // underflow keeps the sign
    CHECK(f16_bits_of(1.0f + ldexp_exact(1.0f, -11)) == 0x3C00);       // tie between 0x3C00 / 0x3C01 -> even
    CHECK(f16_bits_of(1.0f + 3.0f * ldexp_exact(1.0f, -11)) == 0x3C02);  // tie between 0x3C01 / 0x3C02 -> even
    CHECK(f16_bits_of(1.0f + 1.5f * ldexp_exact(1.0f, -11)) == 0x3C01);  // above the tie rounds up
    CHECK(ak::f32_from_f16(0x0001) == ldexp_exact(1.0f, -24));
    CHECK(ak::f32_from_f16(0x03FF) == 1023.0f * ldexp_exact(1.0f, -24));
    CHECK(ak::f32_from_f16(0x3C00) == 1.0f);
    CHECK(std::isinf(ak::f32_from_f16(0x7C00)) && ak::f32_from_f16(0x7C00) > 0);
    CHECK(std::isinf(ak::f32_from_f16(0xFC00)) && ak::f32_from_f16(0xFC00) < 0);
    CHECK(ak::f32_from_f16(0x7BFF) == 65504.0f);

    // f32 -> f16 -> f32 error is at most half an ulp of fp16 for a sweep of normal values
    int bad_err = 0;
    for (int i = 1; i < 4000; ++i) {
        const float x = (float) i * 0.0173f;
        const float r = ak::f32_from_f16(f16_bits_of(x));
        if (std::fabs(r - x) > std::fabs(x) * ldexp_exact(1.0f, -11) * 1.0001f) ++bad_err;
    }
    CHECK(bad_err == 0);

    // BF16: RNE rounding, NaN quieting, exact widening
    CHECK(ak::bf16_from_f32(1.0f) == 0x3F80);
    CHECK(ak::bf16_from_f32(-1.0f) == 0xBF80);
    CHECK(ak::bf16_from_f32(0.0f) == 0x0000);
    CHECK(ak::bf16_from_f32(-0.0f) == 0x8000);
    CHECK(ak::bf16_from_f32(ak::canon::from_bits(0x3F808000u)) == 0x3F80);   // tie, even stays
    CHECK(ak::bf16_from_f32(ak::canon::from_bits(0x3F818000u)) == 0x3F82);   // tie, odd rounds up
    CHECK(ak::bf16_from_f32(ak::canon::from_bits(0x3F808001u)) == 0x3F81);   // above the tie
    CHECK(ak::bf16_from_f32(ak::canon::from_bits(0x3F807FFFu)) == 0x3F80);   // below the tie
    CHECK(ak::bf16_from_f32(HUGE_VALF) == 0x7F80);
    CHECK(ak::bf16_from_f32(-HUGE_VALF) == 0xFF80);
    CHECK(ak::bf16_from_f32(ak::canon::from_bits(0x7FFFFFFFu)) == 0x7FFF);   // NaN stays a NaN (not -0)
    CHECK((ak::bf16_from_f32(ak::canon::from_bits(0x7F800001u)) & 0x7FFFu) > 0x7F80u);   // signalling NaN quieted, not inf
    CHECK(ak::bf16_from_f32(ak::canon::from_bits(0x7F7FFFFFu)) == 0x7F80);   // max float rounds up to inf
    int bad_bf = 0;
    for (uint32_t h = 0; h < 65536; ++h) {
        const uint16_t hb = (uint16_t) h;
        const float f = ak::f32_from_bf16(hb);
        const bool is_nan = (hb & 0x7F80u) == 0x7F80u && (hb & 0x7Fu) != 0;
        if (is_nan) { if (!std::isnan(f)) ++bad_bf; }
        else if (ak::bf16_from_f32(f) != hb) ++bad_bf;
    }
    CHECK(bad_bf == 0);
    CHECK(ak::f32_from_bf16(0x3F80) == 1.0f);
    CHECK(ak::f32_from_bf16(0xC000) == -2.0f);

    // canon q8 + helpers
    using namespace ak::canon;
    CHECK(bits(1.0f) == 0x3F800000u);
    CHECK(from_bits(0x40000000u) == 2.0f);
    CHECK(q8_scale(127.0f) == 1.0f);
    CHECK(q8_scale(0.0f) == 0.0f);
    CHECK(q8_scale(1e9f) == kHalfMax);
    CHECK(q8_scale(-0.0f) == 0.0f || q8_scale(-0.0f) == -0.0f);
    CHECK(q8_inv(0.0f) == 0.0f);
    CHECK(q8_inv(1e-31f) == 0.0f);
    CHECK_NEAR(q8_inv(2.0f), 0.5, 1e-6);
    CHECK_NEAR(q8_inv(0.25f), 4.0, 1e-5);
    CHECK_NEAR(q8_inv(127.0f / 63.5f), 63.5 / 127.0, 1e-6);
    CHECK(q8_value(0.5f, 1.0f) == 1);
    CHECK(q8_value(-0.5f, 1.0f) == -1);
    CHECK(q8_value(0.49f, 1.0f) == 0);
    CHECK(q8_value(200.0f, 1.0f) == 127);
    CHECK(q8_value(-200.0f, 1.0f) == -127);
    CHECK(q8_value(2.5f, 1.0f) == 3);
    CHECK(q8_value(-2.5f, 1.0f) == -3);
    CHECK(q8_value(3.0f, 0.5f) == 2);
    CHECK_NEAR(rcp(4.0f), 0.25, 1e-6);
    CHECK_NEAR(rcp(10.0f), 0.1, 1e-7);
    CHECK_NEAR(ak::canon::exp(0.0f), 1.0, 1e-6);
    CHECK_NEAR(ak::canon::exp(1.0f), 2.718281828, 1e-5);
    CHECK_NEAR(ak::canon::exp(-1.0f), 0.367879441, 1e-6);
    CHECK_NEAR(ak::canon::exp(10.0f) / 22026.4658, 1.0, 1e-5);
    CHECK(ak::canon::exp(100.0f) == ak::canon::exp(80.0f));
    CHECK(ak::canon::exp(-100.0f) == ak::canon::exp(-80.0f));
    CHECK(silu_mul(0.0f, 5.0f) == 0.0f);
    CHECK_NEAR(silu_mul(1.0f, 2.0f), 2.0 * 0.7310585786, 1e-5);
    CHECK(silu_mul(-2.0f, 1.0f) < 0.0f);
    CHECK(ak::canon::fma(2.0f, 3.0f, 1.0f) == 7.0f);
}

// ===================================================================================================================
// Wave 1: b70_rope_math.hpp
// ===================================================================================================================
static void test_rope_math() {
    ak::RopeScaling s;
    CHECK(ak::rope_scaling_invalid(s) == nullptr);
    CHECK(s.freq_scale() == 1.0);
    CHECK(s.mscale() == 1.0);
    ak::RopeKernelArgs a0 = s.kernel_args(64);
    CHECK(a0.freq_scale == 1.0f && a0.ext_factor == 0.0f && a0.attn_factor == 1.0f);

    ak::RopeScaling bad = s;
    bad.freq_base = 1.0;
    CHECK(ak::rope_scaling_invalid(bad) != nullptr);
    bad.freq_base = NAN;
    CHECK(ak::rope_scaling_invalid(bad) != nullptr);
    bad.freq_base = INFINITY;
    CHECK(ak::rope_scaling_invalid(bad) != nullptr);

    ak::RopeScaling lin = s;
    lin.type = ak::RopeScalingType::Linear;
    lin.factor = 4.0;
    CHECK(ak::rope_scaling_invalid(lin) == nullptr);
    CHECK(lin.freq_scale() == 0.25);
    lin.freq_scale_in = 0.5;
    CHECK(lin.freq_scale() == 0.5);
    ak::RopeKernelArgs al = lin.kernel_args(64);
    CHECK(al.freq_scale == 0.5f);
    CHECK(al.ext_factor == 0.0f);
    CHECK(al.corr_low >= 0.0f && al.corr_high <= 63.0f);
    lin.freq_scale_in = -1.0;
    CHECK(ak::rope_scaling_invalid(lin) != nullptr);
    lin.freq_scale_in = 0.0;
    lin.factor = 0.5;
    CHECK(ak::rope_scaling_invalid(lin) != nullptr);
    lin.factor = NAN;
    CHECK(ak::rope_scaling_invalid(lin) != nullptr);
    lin.factor = 2.0;
    lin.orig_ctx = 0.0;
    CHECK(ak::rope_scaling_invalid(lin) != nullptr);
    lin.orig_ctx = 4096;
    lin.ext_factor = -0.5;
    CHECK(ak::rope_scaling_invalid(lin) != nullptr);
    lin.ext_factor = 0.0;
    lin.attn_factor = 0.0;
    CHECK(ak::rope_scaling_invalid(lin) != nullptr);
    lin.attn_factor = 1.0;
    lin.beta_fast = 0.0;
    CHECK(ak::rope_scaling_invalid(lin) != nullptr);
    lin.beta_fast = 32.0;
    lin.beta_slow = -1.0;
    CHECK(ak::rope_scaling_invalid(lin) != nullptr);
    lin.beta_slow = 1.0;
    CHECK(ak::rope_scaling_invalid(lin) == nullptr);

    ak::RopeScaling yarn;
    yarn.type = ak::RopeScalingType::YaRN;
    yarn.factor = 4.0;
    yarn.orig_ctx = 8192;
    yarn.ext_factor = 1.0;
    yarn.freq_base = 10000.0;
    CHECK(ak::rope_scaling_invalid(yarn) == nullptr);
    CHECK_NEAR(yarn.mscale(), 1.0 + 0.1 * std::log(4.0), 1e-12);
    double cd[2];
    yarn.corr_dims(128, cd);
    CHECK(cd[0] >= 0.0 && cd[1] <= 127.0 && cd[0] <= cd[1]);
    const ak::RopeKernelArgs ay = yarn.kernel_args(128);
    CHECK(ay.ext_factor == 1.0f);
    CHECK(ay.freq_scale == 0.25f);
    CHECK(ay.corr_low == (float) cd[0] && ay.corr_high == (float) cd[1]);

    // ramp: 1 below low, 0 above high, linear between
    CHECK(ak::rope_yarn_ramp(2.0f, 6.0f, 0) == 1.0f);
    CHECK(ak::rope_yarn_ramp(2.0f, 6.0f, 2) == 1.0f);
    CHECK(ak::rope_yarn_ramp(2.0f, 6.0f, 4) == 0.5f);
    CHECK(ak::rope_yarn_ramp(2.0f, 6.0f, 6) == 0.0f);
    CHECK(ak::rope_yarn_ramp(2.0f, 6.0f, 9) == 0.0f);
    CHECK(std::isfinite(ak::rope_yarn_ramp(3.0f, 3.0f, 3)));

    // cos/sin (the CPU path of rope_cos_sin): None = plain, Linear = scaled angle, YaRN = ramp-mixed + magnitude
    float c = 0, sn = 0;
    ak::rope_scaled_angle(1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0, c, sn);
    CHECK_NEAR(c, std::cos(1.0), 1e-6);
    CHECK_NEAR(sn, std::sin(1.0), 1e-6);
    ak::rope_scaled_angle(2.0f, 0.5f, 0.0f, 0.0f, 0.0f, 1.0f, 3, c, sn);   // Linear: theta = 0.5 * 2
    CHECK_NEAR(c, std::cos(1.0), 1e-6);
    CHECK_NEAR(sn, std::sin(1.0), 1e-6);
    ak::rope_scaled_angle(2.0f, 0.5f, 0.0f, 0.0f, 0.0f, 1.5f, 3, c, sn);   // attn_factor scales both
    CHECK_NEAR(c, 1.5 * std::cos(1.0), 1e-6);
    CHECK_NEAR(sn, 1.5 * std::sin(1.0), 1e-6);
    ak::rope_scaled_angle(2.0f, 0.25f, 4.0f, 8.0f, 1.0f, 1.0f, 12, c, sn);   // YaRN, pair above high: interpolated (scaled) angle
    {
        const double ms = 1.0 + 0.1 * std::log(1.0 / 0.25);
        CHECK_NEAR(c, std::cos(0.5) * ms, 1e-5);
        CHECK_NEAR(sn, std::sin(0.5) * ms, 1e-5);
    }
    ak::rope_scaled_angle(2.0f, 0.25f, 4.0f, 8.0f, 1.0f, 1.0f, 0, c, sn);   // pair below low: the unscaled (extrapolated) angle
    {
        const double ms = 1.0 + 0.1 * std::log(1.0 / 0.25);
        CHECK_NEAR(c, std::cos(2.0) * ms, 1e-5);
        CHECK_NEAR(sn, std::sin(2.0) * ms, 1e-5);
    }
    // unit circle holds without a magnitude correction
    ak::rope_scaled_angle(7.3f, 0.5f, 0.0f, 0.0f, 0.0f, 1.0f, 1, c, sn);
    CHECK_NEAR(c * c + sn * sn, 1.0, 1e-5);

    // MRoPE position: no table = identity; with a table, three sections cycle by pair % 3
    CHECK(ak::mrope_pos(nullptr, 7, 2) == 7);
    const int32_t tab[9] = {10, 11, 12, 20, 21, 22, 30, 31, 32};
    CHECK(ak::mrope_pos(tab, 0, 0) == 10);
    CHECK(ak::mrope_pos(tab, 0, 4) == 11);
    CHECK(ak::mrope_pos(tab, 1, 2) == 22);
    CHECK(ak::mrope_pos(tab, 2, 3) == 30);

    // table lookup: bounds and layout
    std::vector<float> ct(4 * 32), st(4 * 32);
    for (size_t i = 0; i < ct.size(); ++i) { ct[i] = (float) i; st[i] = -(float) i; }
    ak::RopeTab t;
    CHECK(!ak::rope_tab_cs(t, 0, 0, c, sn));
    t.cos = ct.data(); t.sin = st.data(); t.max_pos = 4;
    CHECK(ak::rope_tab_cs(t, 2, 5, c, sn));
    CHECK(c == 69.0f && sn == -69.0f);
    CHECK(!ak::rope_tab_cs(t, 4, 0, c, sn));
    CHECK(!ak::rope_tab_cs(t, -1, 0, c, sn));
    CHECK(ak::rope_tab_cs(t, 3, 31, c, sn) && c == 127.0f);
}

// ===================================================================================================================
// Wave 1: b70_kernel_abi_types.hpp
// ===================================================================================================================
static void test_abi_types() {
    ak::FusedGrArgs a;
    CHECK(a.R == nullptr && a.R_out == nullptr && !a.apply);
    CHECK(a.bo_prev == nullptr && a.inj_prev == nullptr && a.w_norm == nullptr);
    CHECK(a.w_down == nullptr && a.w_up == nullptr && a.w_inject == nullptr);
    CHECK(a.eps == 1e-6f);
    CHECK(a.lo == nullptr && a.rs == nullptr && a.inject_out == nullptr && a.mixed == nullptr);
    CHECK(a.q8_down == nullptr && a.q8_up == nullptr && a.q8_mixed == nullptr);
    static_assert(std::is_standard_layout<ak::FusedGrArgs>::value, "FusedGrArgs layout");
    CHECK(offsetof(ak::FusedGrArgs, R) == 0);
    CHECK(offsetof(ak::FusedGrArgs, R) < offsetof(ak::FusedGrArgs, R_out));
    CHECK(offsetof(ak::FusedGrArgs, R_out) < offsetof(ak::FusedGrArgs, apply));
    CHECK(offsetof(ak::FusedGrArgs, apply) < offsetof(ak::FusedGrArgs, bo_prev));
    CHECK(offsetof(ak::FusedGrArgs, w_inject) < offsetof(ak::FusedGrArgs, eps));
    CHECK(offsetof(ak::FusedGrArgs, eps) < offsetof(ak::FusedGrArgs, lo));
    CHECK(offsetof(ak::FusedGrArgs, q8_mixed) < sizeof(ak::FusedGrArgs));
    CHECK(sizeof(ak::FusedGrArgs) % alignof(ak::FusedGrArgs) == 0);
    CHECK(ak::kFusedGrMaxT == 8);
    CHECK(ak::kXeTypeBase == 0x58530000);
    CHECK(ak::kNativeQ6KRows == ak::kXeTypeBase + 1);
    CHECK(ak::kNativeQ8Rows == ak::kXeTypeBase + 2);
#if defined(SYCL_LANGUAGE_VERSION)
    ak::PerDevice<int> pd;
    sycl::device dev{sycl::cpu_selector_v};
    int made = 0;
    CHECK(pd.get(dev, [&] { ++made; return 5; }) == 5);
    CHECK(pd.get(dev, [&] { ++made; return 9; }) == 5);
    CHECK(made == 1);
#endif
}

// ===================================================================================================================
// Wave 1: dequant_b70.hpp (scalar dequantizers)
// ===================================================================================================================
static void put_f16(uint8_t* p, float f) {
    const uint16_t h = ak::f16_from_f32(f);
    p[0] = (uint8_t) (h & 0xFF);
    p[1] = (uint8_t) (h >> 8);
}

static void test_dequant() {
    uint8_t blk[64];
    float out[64];
    // Q8_0
    std::memset(blk, 0, sizeof blk);
    put_f16(blk, 0.25f);
    for (int j = 0; j < 32; ++j) blk[2 + j] = (uint8_t) (int8_t) (j * 8 - 128);
    aw::dequantize_q8_0(blk, out);
    int bad = 0;
    for (int j = 0; j < 32; ++j) bad += out[j] != (float) (j * 8 - 128) * 0.25f;
    CHECK(bad == 0);
    CHECK(out[0] == -32.0f && out[31] == 30.0f);
    // Q4_0: low nibble j, high nibble j+16, offset 8
    std::memset(blk, 0, sizeof blk);
    put_f16(blk, 0.5f);
    for (int j = 0; j < 16; ++j) blk[2 + j] = (uint8_t) (j | ((15 - j) << 4));
    aw::dequantize_q4_0(blk, out);
    bad = 0;
    for (int j = 0; j < 16; ++j) {
        bad += out[j] != (float) (j - 8) * 0.5f;
        bad += out[j + 16] != (float) (15 - j - 8) * 0.5f;
    }
    CHECK(bad == 0);
    CHECK(out[0] == -4.0f && out[15] == 3.5f && out[16] == 3.5f && out[31] == -4.0f);
    // Q5_0: 5th bit from qh
    std::memset(blk, 0, sizeof blk);
    put_f16(blk, 2.0f);
    const uint32_t qh = 0xA5C3F00Fu;
    for (int i = 0; i < 4; ++i) blk[2 + i] = (uint8_t) (qh >> (8 * i));
    for (int j = 0; j < 16; ++j) blk[6 + j] = (uint8_t) ((j * 7) & 0xFF);
    aw::dequantize_q5_0(blk, out);
    bad = 0;
    for (int j = 0; j < 16; ++j) {
        const uint8_t q = (uint8_t) ((j * 7) & 0xFF);
        const int x0 = (q & 15) | (int) (((qh >> j) & 1u) << 4);
        const int x1 = (q >> 4) | (int) (((qh >> (j + 16)) & 1u) << 4);
        bad += out[j] != (float) (x0 - 16) * 2.0f;
        bad += out[j + 16] != (float) (x1 - 16) * 2.0f;
    }
    CHECK(bad == 0);
    // Q5_1: d, m
    std::memset(blk, 0, sizeof blk);
    put_f16(blk, 0.5f);
    put_f16(blk + 2, -3.0f);
    for (int i = 0; i < 4; ++i) blk[4 + i] = (uint8_t) (qh >> (8 * i));
    for (int j = 0; j < 16; ++j) blk[8 + j] = (uint8_t) ((j * 13 + 5) & 0xFF);
    aw::dequantize_q5_1(blk, out);
    bad = 0;
    for (int j = 0; j < 16; ++j) {
        const uint8_t q = (uint8_t) ((j * 13 + 5) & 0xFF);
        const int x0 = (q & 15) | (int) (((qh >> j) & 1u) << 4);
        const int x1 = (q >> 4) | (int) (((qh >> (j + 16)) & 1u) << 4);
        bad += std::fabs(out[j] - ((float) x0 * 0.5f - 3.0f)) > 1e-6f;
        bad += std::fabs(out[j + 16] - ((float) x1 * 0.5f - 3.0f)) > 1e-6f;
    }
    CHECK(bad == 0);
    // Q2_0: code {0,1,2,3} -> {-1,0,1,2} * d, LSB first
    std::memset(blk, 0, sizeof blk);
    put_f16(blk, 1.5f);
    for (int j = 0; j < 16; ++j) blk[2 + j] = (uint8_t) (0xE4);   // codes 0,1,2,3 repeated
    aw::dequantize_q2_0(blk, out);
    CHECK(out[0] == -1.5f && out[1] == 0.0f && out[2] == 1.5f && out[3] == 3.0f);
    CHECK(out[60] == -1.5f && out[63] == 3.0f);
    // IQ4_NL
    std::memset(blk, 0, sizeof blk);
    put_f16(blk, 2.0f);
    for (int j = 0; j < 16; ++j) blk[2 + j] = (uint8_t) (j | ((15 - j) << 4));
    aw::dequantize_iq4_nl(blk, out);
    bad = 0;
    for (int j = 0; j < 16; ++j) {
        bad += out[j] != 2.0f * (float) aw::kvalues_iq4nl[j];
        bad += out[j + 16] != 2.0f * (float) aw::kvalues_iq4nl[15 - j];
    }
    CHECK(bad == 0);
    CHECK(aw::kvalues_iq4nl[0] == -127 && aw::kvalues_iq4nl[15] == 113);
    // F32 / F16 / BF16 vectors
    const float f32v[4] = {1.0f, -2.5f, 0.0f, 1e-3f};
    uint8_t raw[16];
    std::memcpy(raw, f32v, 16);
    float o4[4];
    aw::dequantize_f32(raw, o4, 4);
    CHECK(std::memcmp(o4, f32v, 16) == 0);
    for (int i = 0; i < 4; ++i) put_f16(raw + 2 * i, f32v[i]);
    aw::dequantize_f16(raw, o4, 4);
    CHECK(o4[0] == 1.0f && o4[1] == -2.5f && o4[2] == 0.0f);
    CHECK_NEAR(o4[3], 1e-3, 1e-6);
    for (int i = 0; i < 4; ++i) {
        const uint16_t b = ak::bf16_from_f32(f32v[i]);
        raw[2 * i] = (uint8_t) (b & 0xFF);
        raw[2 * i + 1] = (uint8_t) (b >> 8);
    }
    aw::dequantize_bf16(raw, o4, 4);
    CHECK(o4[0] == 1.0f && o4[1] == -2.5f && o4[2] == 0.0f);
    CHECK_NEAR(o4[3], 1e-3, 1e-5);
    CHECK(aw::read_u16(raw) == (uint16_t) (raw[0] | (raw[1] << 8)));
    CHECK(aw::fp16_to_fp32(0x3C00) == 1.0f);
    CHECK(aw::bf16_to_fp32(0x3F80) == 1.0f);
    // K-quant scale helper and the Q6_K / Q4_K blocks with an all-zero payload give zeros
    std::vector<uint8_t> big(256, 0);
    std::vector<float> o256(256, 1.0f);
    aw::dequantize_q6_K(big.data(), o256.data());
    bool all0 = true;
    for (float v : o256) all0 = all0 && v == 0.0f;
    CHECK(all0);
    std::fill(o256.begin(), o256.end(), 1.0f);
    aw::dequantize_q4_K(big.data(), o256.data());
    all0 = true;
    for (float v : o256) all0 = all0 && v == 0.0f;
    CHECK(all0);
    uint8_t scales[12] = {};
    for (int i = 0; i < 12; ++i) scales[i] = (uint8_t) (i * 5 + 1);
    uint8_t sc = 0, mn = 0;
    aw::get_scale_min_k4(0, scales, sc, mn);
    CHECK(sc == (scales[0] & 63) && mn == (scales[4] & 63));
    aw::get_scale_min_k4(2, scales, sc, mn);
    CHECK(sc == (scales[2] & 63) && mn == (scales[6] & 63));
}

// ===================================================================================================================
// Wave 1: ngram_ple_b70.hpp - hash, formats, row dequantization
// ===================================================================================================================
static float ref_fp8(uint8_t x) {
    const int s = x >> 7, e = (x >> 3) & 15, m = x & 7;
    float f;
    if (e == 15 && m == 7) f = 0.0f;
    else if (e == 0) f = ldexp_exact((float) m / 8.0f, -6);
    else f = ldexp_exact(1.0f + (float) m / 8.0f, e - 7);
    return s ? -f : f;
}

static void test_ngram_hash() {
    const ak::PleConsts c = ak::ple_artifact_consts();
    CHECK(c.mult[0] == 23703573157769ull && c.mult[1] == 20109073645365ull && c.mult[2] == 8052911324071ull);
    CHECK(c.offset[0] == 0);
    bool run = true, ascending = true;
    for (int i = 0; i + 1 < ak::PLE_N_HEADS; ++i) {
        run = run && c.offset[i + 1] == c.offset[i] + c.vocab[i];
        ascending = ascending && c.vocab[i + 1] > c.vocab[i];
    }
    CHECK(run);
    CHECK(ascending);
    CHECK(c.vocab[0] == 20000003ull && c.vocab[15] == 20000171ull);
    CHECK(ak::PLE_N_HEADS == 16 && ak::NG_HIST == 9 && ak::NG_HC_DIM == 10240);
    CHECK(ak::PLE_ROW_BYTES == 90 && ak::PLE_ROW_BYTES_FP8 == 160 && ak::PLE_ROW_BYTES_Q5_1 == 120);
    CHECK(ak::PLE_ROW_BYTES_Q8_0 == 170 && ak::PLE_ROW_BYTES_BF16 == 320 && ak::PLE_ROW_BYTES_MAX == 320);
    CHECK(ak::TOKEN_NULL == -1 && ak::PLE_EOS_TOKEN_ID == 248044);

    const int64_t ctx[3] = {3, 5, 7};
    CHECK(ak::ngram_mixed(ctx, c.mult, 1) == 3ull * c.mult[0]);
    CHECK(ak::ngram_mixed(ctx, c.mult, 2) == ((3ull * c.mult[0]) ^ (5ull * c.mult[1])));
    CHECK(ak::ngram_mixed(ctx, c.mult, 3) == ((3ull * c.mult[0]) ^ (5ull * c.mult[1]) ^ (7ull * c.mult[2])));
    const int64_t big[3] = {248044, 248044, 248044};
    CHECK(ak::ngram_mixed(big, c.mult, 3) ==
          ((248044ull * c.mult[0]) ^ (248044ull * c.mult[1]) ^ (248044ull * c.mult[2])));

    // rows: tokens {100, 200}, predecessors oldest first
    const int32_t tokens[2] = {100, 200};
    const int32_t prev[4] = {11, 22, 100, ak::TOKEN_NULL};
    uint32_t out[32] = {};
    ak::ngram_rows(tokens, prev, 2, c, out);
    // token 0: ctx = {100, 22, 11}
    {
        const int64_t cx[3] = {100, 22, 11};
        const uint64_t m2 = ak::ngram_mixed(cx, c.mult, 2), m3 = ak::ngram_mixed(cx, c.mult, 3);
        bool ok = true;
        for (int g = 0; g < 8; ++g) {
            ok = ok && out[g] == (uint32_t) (m2 % c.vocab[g] + c.offset[g]);
            ok = ok && out[8 + g] == (uint32_t) (m3 % c.vocab[8 + g] + c.offset[8 + g]);
        }
        CHECK(ok);
    }
    // token 1: newest predecessor is 100 (prev[3] is the NULL slot -> actually prev[2*1+1] = NULL): ctx = {200, EOS, EOS}
    {
        const int64_t cx[3] = {200, ak::PLE_EOS_TOKEN_ID, ak::PLE_EOS_TOKEN_ID};
        const uint64_t m2 = ak::ngram_mixed(cx, c.mult, 2), m3 = ak::ngram_mixed(cx, c.mult, 3);
        bool ok = true;
        for (int g = 0; g < 8; ++g) {
            ok = ok && out[16 + g] == (uint32_t) (m2 % c.vocab[g] + c.offset[g]);
            ok = ok && out[16 + 8 + g] == (uint32_t) (m3 % c.vocab[8 + g] + c.offset[8 + g]);
        }
        CHECK(ok);
    }
    // every index lies inside its head's range
    bool in_range = true;
    for (int i = 0; i < 2; ++i)
        for (int h = 0; h < 16; ++h) {
            const uint32_t r = out[i * 16 + h];
            in_range = in_range && r >= c.offset[h] && r < c.offset[h] + c.vocab[h];
        }
    CHECK(in_range);
    // an EOS predecessor cuts the chain: the older one is replaced by EOS as well
    const int32_t t1[1] = {42};
    const int32_t p1[2] = {7, ak::PLE_EOS_TOKEN_ID};
    uint32_t o1[16] = {}, o2[16] = {};
    ak::ngram_rows(t1, p1, 1, c, o1);
    const int32_t p2[2] = {99, ak::PLE_EOS_TOKEN_ID};
    ak::ngram_rows(t1, p2, 1, c, o2);
    CHECK(std::memcmp(o1, o2, sizeof o1) == 0);      // what lay behind the EOS does not matter
    const int32_t p3[2] = {7, 5};
    uint32_t o3[16] = {};
    ak::ngram_rows(t1, p3, 1, c, o3);
    CHECK(std::memcmp(o1, o3, sizeof o1) != 0);
    // determinism
    uint32_t o4[16] = {};
    ak::ngram_rows(t1, p3, 1, c, o4);
    CHECK(std::memcmp(o3, o4, sizeof o3) == 0);
}

static void test_ple_formats() {
    CHECK(ak::ple_format_count() == 7);
    const ak::PleFormatInfo* f = ak::ple_formats();
    const char* names[7] = {"IQ4_NL", "Q5_0", "F8_E4M3", "Q5_1", "Q8_0", "Q4_0", "BF16"};
    const uint32_t rbs[7] = {90, 110, 160, 120, 170, 90, 320};
    const char* types[7] = {"IQ4_NL", "Q5_0", "I8", "Q5_1", "Q8_0", "Q4_0", "BF16"};
    for (int i = 0; i < 7; ++i) {
        CHECK((int) f[i].id == i);
        CHECK(std::strcmp(f[i].name, names[i]) == 0);
        CHECK(std::strcmp(f[i].gguf_type, types[i]) == 0);
        CHECK(f[i].row_bytes == rbs[i]);
        CHECK(f[i].needs_scale == (i == 2));
        CHECK(f[i].dequant != nullptr);
        CHECK(ak::ple_format_for_type(types[i]) == &f[i]);
        CHECK(&ak::ple_format_info((ak::PleFormat) i) == &f[i]);
        CHECK(f[i].row_bytes <= (uint32_t) ak::PLE_ROW_BYTES_MAX);
    }
    CHECK(ak::ple_format_for_type("F16") == nullptr);
    CHECK(ak::ple_format_for_type("") == nullptr);
    CHECK(ak::ple_format_list() == "IQ4_NL, Q5_0, FP8 (I8), Q5_1, Q8_0, Q4_0 or BF16");

    // per-format row dequantization against an independent reference (5 blocks of 32 values, 160 per row)
    std::vector<uint8_t> row(320);
    float got[160], ref[160];
    auto lcg = [](uint32_t& s) { s = s * 1664525u + 1013904223u; return (uint8_t) (s >> 24); };

    // IQ4_NL (90 B)
    {
        uint32_t seed = 1;
        for (int b = 0; b < 5; ++b) {
            uint8_t* p = row.data() + b * 18;
            put_f16(p, 0.01f * (float) (b + 1));
            for (int j = 0; j < 16; ++j) p[2 + j] = lcg(seed);
        }
        f[0].dequant(row.data(), 1.0f, got);
        for (int b = 0; b < 5; ++b) {
            const uint8_t* p = row.data() + b * 18;
            const float d = ak::f32_from_f16((uint16_t) (p[0] | (p[1] << 8)));
            for (int j = 0; j < 16; ++j) {
                ref[b * 32 + j] = d * (float) aw::kvalues_iq4nl[p[2 + j] & 15];
                ref[b * 32 + j + 16] = d * (float) aw::kvalues_iq4nl[p[2 + j] >> 4];
            }
        }
        CHECK(std::memcmp(got, ref, sizeof got) == 0);
        float direct[160];
        ak::iq4nl_dequant_row(row.data(), direct);
        CHECK(std::memcmp(got, direct, sizeof got) == 0);
        CHECK(ak::iq4nl_code(0) == -127 && ak::iq4nl_code(16) == -127 && ak::iq4nl_code(15) == 113);
    }
    // Q4_0 (90 B): same block shape as IQ4_NL, linear grid
    {
        uint32_t seed = 7;
        for (int b = 0; b < 5; ++b) {
            uint8_t* p = row.data() + b * 18;
            put_f16(p, 0.125f * (float) (b + 1));
            for (int j = 0; j < 16; ++j) p[2 + j] = lcg(seed);
        }
        f[5].dequant(row.data(), 1.0f, got);
        bool ok = true;
        for (int b = 0; b < 5; ++b) {
            const uint8_t* p = row.data() + b * 18;
            const float d = 0.125f * (float) (b + 1);
            for (int j = 0; j < 16; ++j) {
                ok = ok && got[b * 32 + j] == (float) ((p[2 + j] & 15) - 8) * d;
                ok = ok && got[b * 32 + j + 16] == (float) ((p[2 + j] >> 4) - 8) * d;
            }
        }
        CHECK(ok);
    }
    // Q5_0 (110 B)
    {
        uint32_t seed = 11;
        for (int b = 0; b < 5; ++b) {
            uint8_t* p = row.data() + b * 22;
            put_f16(p, 0.0625f * (float) (b + 1));
            for (int i = 0; i < 20; ++i) p[2 + i] = lcg(seed);
        }
        f[1].dequant(row.data(), 1.0f, got);
        bool ok = true;
        for (int b = 0; b < 5; ++b) {
            const uint8_t* p = row.data() + b * 22;
            const float d = 0.0625f * (float) (b + 1);
            const uint32_t h = (uint32_t) p[2] | ((uint32_t) p[3] << 8) | ((uint32_t) p[4] << 16) | ((uint32_t) p[5] << 24);
            for (int j = 0; j < 16; ++j) {
                const int x0 = (p[6 + j] & 15) | (int) (((h >> j) & 1u) << 4);
                const int x1 = (p[6 + j] >> 4) | (int) (((h >> (j + 16)) & 1u) << 4);
                ok = ok && got[b * 32 + j] == (float) (x0 - 16) * d;
                ok = ok && got[b * 32 + j + 16] == (float) (x1 - 16) * d;
            }
        }
        CHECK(ok);
    }
    // Q5_1 (120 B)
    {
        uint32_t seed = 13;
        for (int b = 0; b < 5; ++b) {
            uint8_t* p = row.data() + b * 24;
            put_f16(p, 0.03125f * (float) (b + 1));
            put_f16(p + 2, -0.5f * (float) b);
            for (int i = 0; i < 20; ++i) p[4 + i] = lcg(seed);
        }
        f[3].dequant(row.data(), 1.0f, got);
        bool ok = true;
        for (int b = 0; b < 5; ++b) {
            const uint8_t* p = row.data() + b * 24;
            const float d = 0.03125f * (float) (b + 1), m = -0.5f * (float) b;
            const uint32_t h = (uint32_t) p[4] | ((uint32_t) p[5] << 8) | ((uint32_t) p[6] << 16) | ((uint32_t) p[7] << 24);
            for (int j = 0; j < 16; ++j) {
                const int x0 = (p[8 + j] & 15) | (int) (((h >> j) & 1u) << 4);
                const int x1 = (p[8 + j] >> 4) | (int) (((h >> (j + 16)) & 1u) << 4);
                ok = ok && std::fabs(got[b * 32 + j] - ((float) x0 * d + m)) < 1e-6f;
                ok = ok && std::fabs(got[b * 32 + j + 16] - ((float) x1 * d + m)) < 1e-6f;
            }
        }
        CHECK(ok);
    }
    // Q8_0 (170 B)
    {
        uint32_t seed = 17;
        for (int b = 0; b < 5; ++b) {
            uint8_t* p = row.data() + b * 34;
            put_f16(p, 0.0078125f * (float) (b + 1));
            for (int j = 0; j < 32; ++j) p[2 + j] = lcg(seed);
        }
        f[4].dequant(row.data(), 1.0f, got);
        bool ok = true;
        for (int b = 0; b < 5; ++b) {
            const uint8_t* p = row.data() + b * 34;
            const float d = 0.0078125f * (float) (b + 1);
            for (int j = 0; j < 32; ++j) ok = ok && got[b * 32 + j] == (float) (int8_t) p[2 + j] * d;
        }
        CHECK(ok);
    }
    // F8_E4M3 (160 B, scale)
    {
        for (int j = 0; j < 160; ++j) row[(size_t) j] = (uint8_t) ((j * 37 + 11) & 0xFF);
        row[0] = 0x38; row[1] = 0x00; row[2] = 0x80; row[3] = 0x7F; row[4] = 0xFF; row[5] = 0x01; row[6] = 0xB8; row[7] = 0x40;
        f[2].dequant(row.data(), 0.5f, got);
        bool ok = true;
        for (int j = 0; j < 160; ++j) ok = ok && got[j] == ref_fp8(row[(size_t) j]) * 0.5f;
        CHECK(ok);
        CHECK(got[0] == 0.5f && got[1] == 0.0f && got[3] == 0.0f && got[4] == 0.0f);
        CHECK(got[6] == -0.5f && got[7] == 1.0f);
        CHECK(got[5] == ldexp_exact(1.0f, -9) * 0.5f);
        float direct[160];
        ak::fp8_e4m3_dequant_row(row.data(), 0.5f, direct);
        CHECK(std::memcmp(direct, got, sizeof got) == 0);
    }
    // BF16 (320 B), exact
    {
        for (int j = 0; j < 160; ++j) {
            const uint16_t b = ak::bf16_from_f32((float) (j - 80) * 0.375f);
            row[(size_t) 2 * j] = (uint8_t) (b & 0xFF);
            row[(size_t) 2 * j + 1] = (uint8_t) (b >> 8);
        }
        f[6].dequant(row.data(), 1.0f, got);
        bool ok = true;
        for (int j = 0; j < 160; ++j) ok = ok && got[j] == ak::f32_from_bf16(ak::bf16_from_f32((float) (j - 80) * 0.375f));
        CHECK(ok);
        CHECK(got[80] == 0.0f && got[81] == 0.375f && got[0] == -30.0f);
        float direct[160];
        ak::bf16_dequant_row(row.data(), direct);
        CHECK(std::memcmp(direct, got, sizeof got) == 0);
    }
}

// ---- mock host for PleTableCore ------------------------------------------------------------------------------------
struct MockTensor {
    std::string name;
    std::vector<uint64_t> shape;
    uint64_t offset = 0;
    std::string type;
    const char* type_name() const { return type.c_str(); }
};
struct MockMeta {
    std::string s;
    double v = 0;
    double num() const { return v; }
};
struct MockFile {
    std::vector<MockTensor> ts;
    std::map<std::string, MockMeta> meta;
    std::vector<uint8_t> data;
    uint64_t ds = 192;
    const MockTensor* find(const std::string& n) const {
        for (const auto& t : ts) if (t.name == n) return &t;
        return nullptr;
    }
    const MockMeta* get(const std::string& k) const {
        const auto it = meta.find(k);
        return it == meta.end() ? nullptr : &it->second;
    }
    const std::vector<MockTensor>& tensors() const { return ts; }
    uint64_t data_start() const { return ds; }
    uint64_t file_size() const { return ds + data.size(); }
    const uint8_t* tensor_data(const MockTensor& t) const { return data.data() + t.offset; }
};
struct MockHost {
    using File = MockFile;
    static inline MockFile* g_file = nullptr;
    static File* open_file(const std::string&) {
        if (g_file == nullptr) throw std::runtime_error("mock: no file");
        return new MockFile(*g_file);
    }
    struct Reader {
        using Ticket = int;
        struct Snap {};
        const uint8_t* base = nullptr;
        uint64_t n_rows = 0;
        uint32_t rb = 0;
        bool opened = false;
        bool open(const std::string&, uint64_t table_offset, uint64_t rows, uint32_t, uint64_t, std::string&, bool, uint32_t row_bytes) {
            base = g_file->data.data() + (table_offset - g_file->ds);
            n_rows = rows;
            rb = row_bytes;
            opened = true;
            return true;
        }
        void close() { opened = false; }
        bool is_open() const { return opened; }
        Ticket issue(const uint32_t* rows, size_t n, uint8_t* out) const {
            for (size_t i = 0; i < n; ++i) {
                if (rows[i] >= n_rows) std::memset(out + i * rb, 0, rb);
                else std::memcpy(out + i * rb, base + (size_t) rows[i] * rb, rb);
            }
            return 1;
        }
        bool collect(Ticket, std::string&) const { return true; }
        void set_keepalive(double, double) {}
        void set_injected_delay_us(double) {}
    };
    struct Lock {
        bool ok = true;
        uint64_t locked_bytes = 0;
        std::string note;
    };
    static Lock lock_resident(void*, uint64_t n) { return {true, n, ""}; }
    static void unlock_resident(void*, uint64_t) {}
};

static MockFile make_table(const char* type, uint32_t rb, uint64_t rows, bool fp8_meta, double scale) {
    MockFile f;
    MockTensor t;
    t.name = "per_layer_token_embd.weight";
    t.shape = {160, rows};
    t.offset = 0;
    t.type = type;
    f.ts.push_back(t);
    f.data.resize((size_t) rows * rb);
    uint32_t seed = 12345;
    for (auto& b : f.data) { seed = seed * 1664525u + 1013904223u; b = (uint8_t) (seed >> 24); }
    if (fp8_meta) {
        MockMeta fm; fm.s = "f8_e4m3";
        MockMeta sc; sc.v = scale;
        f.meta["strata.ple.format"] = fm;
        f.meta["strata.ple.scale"] = sc;
    }
    return f;
}

// fix the random scale bytes of IQ4_NL / Q4_0 / Q5_0 / Q5_1 / Q8_0 tables to finite fp16 values
static void sanitize_scales(MockFile& f, uint32_t rb, int block_bytes, int scale_fields) {
    for (size_t r = 0; r * rb < f.data.size(); ++r)
        for (int b = 0; b < 5; ++b)
            for (int s = 0; s < scale_fields; ++s) put_f16(f.data.data() + r * rb + (size_t) b * block_bytes + 2 * s, 0.02f * (float) (b + 1 + s));
}

static void test_ple_table_core() {
    struct Case { const char* type; uint32_t rb; int blk; int scales; ak::PleFormat fmt; bool fp8; };
    const Case cases[] = {
        {"IQ4_NL", 90, 18, 1, ak::PleFormat::IQ4_NL, false}, {"Q5_0", 110, 22, 1, ak::PleFormat::Q5_0, false},
        {"I8", 160, 0, 0, ak::PleFormat::F8_E4M3, true},     {"Q5_1", 120, 24, 2, ak::PleFormat::Q5_1, false},
        {"Q8_0", 170, 34, 1, ak::PleFormat::Q8_0, false},    {"Q4_0", 90, 18, 1, ak::PleFormat::Q4_0, false},
        {"BF16", 320, 0, 0, ak::PleFormat::BF16, false},
    };
    for (const Case& cs : cases) {
        for (int io = 0; io < 2; ++io) {   // 0 = Mmap, 1 = Direct
            MockFile f = make_table(cs.type, cs.rb, 40, cs.fp8, 0.25);
            if (cs.blk) sanitize_scales(f, cs.rb, cs.blk, cs.scales);
            if (cs.fmt == ak::PleFormat::BF16)
                for (size_t i = 0; i + 1 < f.data.size(); i += 2) { const uint16_t b = ak::bf16_from_f32((float) ((int) i % 97 - 48) * 0.0625f); f.data[i] = (uint8_t) b; f.data[i + 1] = (uint8_t) (b >> 8); }
            MockHost::g_file = &f;
            ak::PleTableCore<MockHost> core;
            std::string err;
            ak::PleIoOptions opt;
            opt.mode = io ? ak::PleIo::Direct : ak::PleIo::Mmap;
            CHECK(core.open("mock.gguf", err, opt));
            CHECK(core.is_open());
            CHECK(core.rows() == 40);
            CHECK(std::strcmp(core.format(), ak::ple_format_info(cs.fmt).name) == 0);
            CHECK(core.mode() == opt.mode);
            CHECK(core.bytes_read() == 0);
            const float scale = cs.fp8 ? 0.25f : 1.0f;
            float got[160], ref[160];
            core.read_row(7, got);
            ak::ple_format_info(cs.fmt).dequant(f.data.data() + 7 * (size_t) cs.rb, scale, ref);
            CHECK(std::memcmp(got, ref, sizeof got) == 0);
            CHECK(core.bytes_read() == cs.rb);
            if (!io) {
                core.read_row(40, got);   // out of range: zeros
                bool zero = true;
                for (float v : got) zero = zero && v == 0.0f;
                CHECK(zero);
            }
            // gather: head-slowest layout
            uint32_t rows16[16];
            for (int h = 0; h < 16; ++h) rows16[h] = (uint32_t) ((h * 5 + 3) % 40);
            std::vector<float> g(2560), gref(2560);
            core.gather(rows16, g.data());
            for (int h = 0; h < 16; ++h)
                ak::ple_format_info(cs.fmt).dequant(f.data.data() + (size_t) rows16[h] * cs.rb, scale, gref.data() + h * 160);
            CHECK(std::memcmp(g.data(), gref.data(), 2560 * sizeof(float)) == 0);
            // issue / collect
            std::vector<float> g2(2560);
            CHECK(core.issue(rows16));
            CHECK(core.collect(g2.data(), err));
            CHECK(std::memcmp(g2.data(), gref.data(), 2560 * sizeof(float)) == 0);
            CHECK(!core.collect(g2.data(), err));   // nothing in flight
            // batch of 3 tokens
            uint32_t batch[48];
            for (int i = 0; i < 48; ++i) batch[i] = (uint32_t) ((i * 7 + 1) % 40);
            std::vector<float> gb(3 * 2560), gbref(3 * 2560);
            CHECK(core.gather_batch(batch, 3, gb.data(), err));
            for (int i = 0; i < 48; ++i)
                ak::ple_format_info(cs.fmt).dequant(f.data.data() + (size_t) batch[i] * cs.rb, scale, gbref.data() + (size_t) i * 160);
            CHECK(std::memcmp(gb.data(), gbref.data(), gb.size() * sizeof(float)) == 0);
            if (io) {
                // prefetch two tokens' rows, then ask for them in the other order
                uint32_t pa[16], pb[16];
                for (int h = 0; h < 16; ++h) { pa[h] = (uint32_t) h; pb[h] = (uint32_t) (20 + h); }
                core.prefetch_rows(pa);
                core.prefetch_rows(pb);
                core.prefetch_rows(pa);   // duplicate key: not queued twice
                uint32_t both[32];
                std::memcpy(both, pb, sizeof pb);
                std::memcpy(both + 16, pa, sizeof pa);
                std::vector<float> gp(2 * 2560), gpref(2 * 2560);
                CHECK(core.gather_batch(both, 2, gp.data(), err));
                for (int i = 0; i < 32; ++i)
                    ak::ple_format_info(cs.fmt).dequant(f.data.data() + (size_t) both[i] * cs.rb, scale, gpref.data() + (size_t) i * 160);
                CHECK(std::memcmp(gp.data(), gpref.data(), gp.size() * sizeof(float)) == 0);
            }
            CHECK(core.bytes_read() > cs.rb);
            core.close();
            CHECK(!core.is_open());
            CHECK(core.rows() == 0);
        }
    }

    // open() refusals
    {
        std::string err;
        ak::PleTableCore<MockHost> core;
        MockHost::g_file = nullptr;
        CHECK(!core.open("none.gguf", err));
        CHECK(err.find("mock") != std::string::npos);

        MockFile f = make_table("BF16", 320, 8, false, 1.0);
        MockHost::g_file = &f;
        f.ts[0].name = "other.weight";
        CHECK(!core.open("x.gguf", err) && err.find("per_layer_token_embd.weight is not in") != std::string::npos);

        f = make_table("BF16", 320, 8, false, 1.0);
        f.ts[0].shape = {128, 8};
        CHECK(!core.open("x.gguf", err) && err.find("unexpected shape") != std::string::npos);

        f = make_table("F16", 320, 8, false, 1.0);
        CHECK(!core.open("x.gguf", err) && err.find("not IQ4_NL, Q5_0") != std::string::npos);

        f = make_table("I8", 160, 8, false, 1.0);   // FP8 without its metadata
        CHECK(!core.open("x.gguf", err) && err.find("architec.ple.scale") != std::string::npos);
        f = make_table("I8", 160, 8, true, 0.0);    // a non-positive scale
        CHECK(!core.open("x.gguf", err));
        f = make_table("I8", 160, 8, true, 2.0);    // legacy strata.ple.* compatibility
        CHECK(core.open("x.gguf", err));
        core.close();
        f = make_table("I8", 160, 8, false, 1.0);   // canonical architec.ple.* metadata
        {
            MockMeta fm; fm.s = "f8_e4m3";
            MockMeta sc; sc.v = 2.0;
            f.meta["architec.ple.format"] = fm;
            f.meta["architec.ple.scale"] = sc;
        }
        CHECK(core.open("x.gguf", err));
        core.close();

        f = make_table("BF16", 320, 8, false, 1.0);
        f.data.resize(f.data.size() + 16);   // longer than its table
        CHECK(!core.open("x.gguf", err) && err.find("size mismatch") != std::string::npos);
        CHECK(err.find("longer than its table") != std::string::npos);
        f = make_table("BF16", 320, 8, false, 1.0);
        f.data.resize(f.data.size() - 16);   // shorter
        CHECK(!core.open("x.gguf", err) && err.find("size mismatch") != std::string::npos);
        MockHost::g_file = nullptr;
    }
}

// ===================================================================================================================
// Wave 2: GGUF writer for the synthetic files, split paths, reader, model spec
// ===================================================================================================================
struct GgufBuilder {
    std::vector<uint8_t> kv, ti, data;
    uint64_t n_kv = 0, n_t = 0;
    uint32_t align = 32;
    template <class T> static void put(std::vector<uint8_t>& v, T x) {
        uint8_t b[sizeof(T)];
        std::memcpy(b, &x, sizeof(T));
        v.insert(v.end(), b, b + sizeof(T));
    }
    static void str(std::vector<uint8_t>& v, const std::string& s) {
        put<uint64_t>(v, s.size());
        v.insert(v.end(), s.begin(), s.end());
    }
    GgufBuilder& add_str(const std::string& k, const std::string& val) {
        str(kv, k); put<uint32_t>(kv, 8); str(kv, val); ++n_kv; return *this;
    }
    GgufBuilder& add_u32(const std::string& k, uint32_t val) {
        str(kv, k); put<uint32_t>(kv, 4); put<uint32_t>(kv, val); ++n_kv; return *this;
    }
    GgufBuilder& add_f32(const std::string& k, float val) {
        str(kv, k); put<uint32_t>(kv, 6); put<float>(kv, val); ++n_kv; return *this;
    }
    GgufBuilder& add_u32_array(const std::string& k, const std::vector<uint32_t>& vals) {
        str(kv, k); put<uint32_t>(kv, 9); put<uint32_t>(kv, 4); put<uint64_t>(kv, vals.size());
        for (uint32_t x : vals) put<uint32_t>(kv, x);
        ++n_kv; return *this;
    }
    GgufBuilder& add_f32_array(const std::string& k, const std::vector<float>& vals) {
        str(kv, k); put<uint32_t>(kv, 9); put<uint32_t>(kv, 6); put<uint64_t>(kv, vals.size());
        for (float x : vals) put<float>(kv, x);
        ++n_kv; return *this;
    }
    GgufBuilder& add_tensor(const std::string& name, const std::vector<uint64_t>& shape, uint32_t type, uint64_t offset) {
        str(ti, name); put<uint32_t>(ti, (uint32_t) shape.size());
        for (uint64_t d : shape) put<uint64_t>(ti, d);
        put<uint32_t>(ti, type); put<uint64_t>(ti, offset); ++n_t; return *this;
    }
    std::vector<uint8_t> build(uint32_t version = 3, uint32_t magic = 0x46554747u) const {
        std::vector<uint8_t> out;
        put<uint32_t>(out, magic); put<uint32_t>(out, version); put<uint64_t>(out, n_t); put<uint64_t>(out, n_kv);
        out.insert(out.end(), kv.begin(), kv.end());
        out.insert(out.end(), ti.begin(), ti.end());
        while (out.size() % align) out.push_back(0);
        out.insert(out.end(), data.begin(), data.end());
        return out;
    }
};

static void write_file(const std::filesystem::path& p, const std::vector<uint8_t>& b) {
    std::ofstream f(p, std::ios::binary);
    f.write((const char*) b.data(), (std::streamsize) b.size());
}

struct TempDir {
    std::filesystem::path p;
    TempDir() {
        p = std::filesystem::temp_directory_path() / ("archi_m22_" + std::to_string((unsigned long long) std::hash<std::string>{}(std::to_string((long long) std::clock()) + std::to_string((long long) (size_t) this))));
        std::filesystem::create_directories(p);
    }
    ~TempDir() { std::error_code ec; std::filesystem::remove_all(p, ec); }
    std::string path(const std::string& n) const { return (p / n).string(); }
};

static void test_gguf_split_and_reader() {
    TempDir td;
    // split path parsing
    {
        const std::string solo = td.path("model.gguf");
        CHECK(aw::gguf_split_paths(solo).size() == 1 && aw::gguf_split_paths(solo)[0] == solo);
        CHECK(aw::gguf_split_paths("nothing-of-here.gguf").size() == 1);
        CHECK(aw::gguf_split_paths("m-0000a-of-00002.gguf").size() == 1);
        CHECK(aw::gguf_split_paths("m-00003-of-00002.gguf").size() == 1);   // no > n
        CHECK(aw::gguf_split_paths("m-00000-of-00002.gguf").size() == 1);   // no < 1
        CHECK(aw::gguf_split_paths("m-00001-of-00000.gguf").size() == 1);   // n < 1
        CHECK(aw::gguf_split_paths("m-00001-of-00002.bin").size() == 1);
        CHECK(aw::gguf_split_paths("a-of-b").size() == 1);
        CHECK(aw::gguf_split_paths("").size() == 1);
        for (int i = 1; i <= 3; ++i) {
            char nm[64];
            std::snprintf(nm, sizeof nm, "split-%05d-of-00003.gguf", i);
            write_file(td.p / nm, {1, 2, 3});
        }
        const auto sh = aw::gguf_split_paths(td.path("split-00002-of-00003.gguf"));
        CHECK(sh.size() == 3);
        CHECK(sh[0] == td.path("split-00001-of-00003.gguf"));
        CHECK(sh[1] == td.path("split-00002-of-00003.gguf"));
        CHECK(sh[2] == td.path("split-00003-of-00003.gguf"));
        CHECK(aw::gguf_split_paths(td.path("split-00001-of-00003.gguf")) == sh);
        write_file(td.p / "gap-00001-of-00002.gguf", {1});
        bool threw = false;
        try { aw::gguf_split_paths(td.path("gap-00001-of-00002.gguf")); }
        catch (const std::runtime_error& e) { threw = std::string(e.what()).find("missing model shard") != std::string::npos; }
        CHECK(threw);
    }
    // type names / geometry
    CHECK(std::strcmp(aw::ggml_type_name(0), "F32") == 0 && std::strcmp(aw::ggml_type_name(1), "F16") == 0);
    CHECK(std::strcmp(aw::ggml_type_name(2), "Q4_0") == 0 && std::strcmp(aw::ggml_type_name(8), "Q8_0") == 0);
    {
        int e = 0, b = 0;
        CHECK(aw::block_geometry(0, e, b) && e == 1 && b == 4);
        CHECK(aw::block_geometry(1, e, b) && e == 1 && b == 2);
        CHECK(aw::block_geometry(2, e, b) && e == 32 && b == 18);
        CHECK(aw::block_geometry(3, e, b) && e == 32 && b == 20);
        CHECK(!aw::block_geometry(0xFFFFF, e, b));
    }

    // a small valid file: metadata + 2 tensors
    {
        GgufBuilder g;
        g.add_str("general.architecture", "qwen4exp").add_u32("qwen4exp.block_count", 48).add_f32("x.f", 1.5f)
            .add_u32_array("x.arr", {1, 2, 3});
        g.add_tensor("a.weight", {64, 2}, 0, 0);          // F32 64x2 = 512 B
        g.add_tensor("b.weight", {32, 1}, 2, 512);        // Q4_0: 1 block = 18 B
        g.data.assign(512 + 18, 0);
        for (size_t i = 0; i < g.data.size(); ++i) g.data[i] = (uint8_t) (i * 3);
        const auto bytes = g.build();
        write_file(td.p / "ok.gguf", bytes);
        aw::GgufFile f(td.path("ok.gguf"));
        CHECK(f.version() == 3);
        CHECK(f.tensors().size() == 2);
        CHECK(f.alignment() == 32);
        CHECK(f.data_start() % 32 == 0);
        CHECK(f.file_size() == bytes.size());
        CHECK(f.file_size() - f.data_start() == 530);
        CHECK(f.get("general.architecture") && f.get("general.architecture")->s == "qwen4exp");
        CHECK(f.get("qwen4exp.block_count") && f.get("qwen4exp.block_count")->u == 48);
        CHECK(f.get("x.f") && f.get("x.f")->num() == 1.5);
        CHECK(f.get("x.arr") && f.get("x.arr")->items.size() == 3 && f.get("x.arr")->items[2].u == 3);
        CHECK(f.get("missing") == nullptr);
        CHECK(f.metadata().size() == 4);
        const aw::TensorInfo* a = f.find("a.weight");
        CHECK(a && a->elements() == 128 && std::strcmp(a->type_name(), "F32") == 0);
        CHECK(f.find("zzz") == nullptr);
        CHECK(f.count_type("F32") == 1 && f.count_type("Q4_0") == 1 && f.count_type("Q8_0") == 0);
        CHECK(f.tensor_data(*a)[5] == 15);
        CHECK(f.tensor_data(*f.find("b.weight"))[0] == (uint8_t) (512 * 3));
        CHECK(aw::tensor_payload_bytes(*a) == 512);
        CHECK(aw::tensor_payload_bytes(*f.find("b.weight")) == 18);
        aw::TensorInfo bad = *a;
        bad.shape = {0, 2};
        CHECK(aw::tensor_payload_bytes(bad) == 0);
        bad = *f.find("b.weight");
        bad.shape = {33, 1};   // not whole blocks
        CHECK(aw::tensor_payload_bytes(bad) == 0);
        bad.shape.clear();
        CHECK(aw::tensor_payload_bytes(bad) == 0);
        CHECK(aw::check_architecture(f, aw::Qwen4ExpGuard{48, 2560, 0, 0, 0, 0}) .find("missing") == 0);   // a missing key is named first
    }
    // failure modes
    {
        GgufBuilder g;
        g.add_str("general.architecture", "qwen4exp");
        g.add_tensor("dup.weight", {32}, 0, 0);
        g.add_tensor("dup.weight", {32}, 0, 128);
        g.data.assign(256, 0);
        write_file(td.p / "dup.gguf", g.build());
        bool threw = false;
        try { aw::GgufFile f(td.path("dup.gguf")); }
        catch (const std::runtime_error& e) { threw = std::string(e.what()).find("duplicate tensor name 'dup.weight'") != std::string::npos; }
        CHECK(threw);

        write_file(td.p / "magic.gguf", g.build(3, 0x12345678u));
        threw = false;
        try { aw::GgufFile f(td.path("magic.gguf")); }
        catch (const std::runtime_error& e) { threw = std::string(e.what()).find("bad magic") != std::string::npos; }
        CHECK(threw);

        write_file(td.p / "v2.gguf", g.build(2));
        threw = false;
        try { aw::GgufFile f(td.path("v2.gguf")); }
        catch (const std::runtime_error& e) { threw = std::string(e.what()).find("v2") != std::string::npos; }
        CHECK(threw);

        auto b = g.build();
        b.resize(30);   // cut inside the header
        write_file(td.p / "short.gguf", b);
        threw = false;
        try { aw::GgufFile f(td.path("short.gguf")); }
        catch (const std::runtime_error&) { threw = true; }
        CHECK(threw);

        threw = false;
        try { aw::GgufFile f(td.path("does-not-exist.gguf")); }
        catch (const std::runtime_error&) { threw = true; }
        CHECK(threw);

        GgufBuilder z;
        z.add_str("general.architecture", "qwen4exp");
        z.add_tensor("zero.weight", {32}, 0, 0);
        z.add_tensor("zero2.weight", {0, 5}, 0, 0);   // not an n_dims problem, a zero dimension
        // an n_dims of 0 is refused: patch it by hand
        GgufBuilder nd;
        nd.add_str("general.architecture", "qwen4exp");
        GgufBuilder::str(nd.ti, "nd.weight"); GgufBuilder::put<uint32_t>(nd.ti, 0); GgufBuilder::put<uint32_t>(nd.ti, 0);
        GgufBuilder::put<uint64_t>(nd.ti, 0); ++nd.n_t;
        nd.data.assign(64, 0);
        write_file(td.p / "nd.gguf", nd.build());
        threw = false;
        try { aw::GgufFile f(td.path("nd.gguf")); }
        catch (const std::runtime_error& e) { threw = std::string(e.what()).find("bad n_dims") != std::string::npos; }
        CHECK(threw);
    }
    // metadata-only first shard ends at its header; tensors without a data section are refused
    {
        GgufBuilder g;
        g.add_str("general.architecture", "qwen4exp");
        g.align = 1;
        write_file(td.p / "meta.gguf", g.build());
        aw::GgufFile f(td.path("meta.gguf"));
        CHECK(f.tensors().empty() && f.data_start() == f.file_size());
        GgufBuilder t;
        t.add_str("general.architecture", "qwen4exp").add_u32("general.alignment", 1);
        t.add_tensor("t.weight", {32}, 0, 0);
        t.align = 1;
        write_file(td.p / "nodata.gguf", t.build());
        aw::GgufFile h(td.path("nodata.gguf"));   // alignment 1: the data section starts at EOF, which parses
        CHECK(h.alignment() == 1);
        CHECK(h.tensors().size() == 1 && h.data_start() == h.file_size());
        GgufBuilder t2;
        t2.add_str("general.architecture", "qwen4exp");
        t2.add_tensor("t.weight", {32}, 0, 0);
        t2.align = 1;
        t2.add_u32("general.alignment", 4096);   // the aligned data start now lies past EOF
        t2.add_tensor("t2.weight", {32}, 0, 0);
        write_file(td.p / "pasteof.gguf", t2.build());
        bool threw = false;
        try { aw::GgufFile h2(td.path("pasteof.gguf")); }
        catch (const std::runtime_error& e) { threw = std::string(e.what()).find("data section starts past EOF") != std::string::npos; }
        CHECK(threw);
    }
    // a two-shard model: shard 1 carries the metadata and no tensors; the later shard holds the tensor
    {
        GgufBuilder s1, s2;
        s1.add_str("general.architecture", "qwen4exp").add_u32("split.count", 2).add_u32("split.no", 0).add_u32("split.tensors.count", 1);
        s1.align = 1;
        s2.add_u32("split.count", 2).add_u32("split.no", 1).add_u32("split.tensors.count", 1);
        s2.add_tensor("w.weight", {32}, 0, 0);
        s2.data.assign(128, 7);
        write_file(td.p / "mdl-00001-of-00002.gguf", s1.build());
        write_file(td.p / "mdl-00002-of-00002.gguf", s2.build());
        auto m = aw::GgufModel::open(td.path("mdl-00002-of-00002.gguf"));
        CHECK(m.size() == 2);
        size_t at = 99;
        const aw::TensorInfo* t = m.find("w.weight", &at);
        CHECK(t != nullptr && at == 1);
        CHECK(m.find("nope") == nullptr);
        CHECK(m.meta().get("general.architecture") != nullptr);
        CHECK(m.in_bounds(*t, 1));
        aw::TensorInfo past = *t;
        past.offset = 100;
        CHECK(!m.in_bounds(past, 1));
        CHECK(m.shard(1).tensors().size() == 1);

        // a shard that disagrees about split.no
        GgufBuilder s3 = s2;
        GgufBuilder s3b;
        s3b.add_u32("split.count", 2).add_u32("split.no", 0).add_u32("split.tensors.count", 1);
        s3b.add_tensor("w.weight", {32}, 0, 0);
        s3b.data.assign(128, 7);
        write_file(td.p / "bad-00001-of-00002.gguf", s1.build());
        write_file(td.p / "bad-00002-of-00002.gguf", s3b.build());
        bool threw = false;
        try { aw::GgufModel::open(td.path("bad-00001-of-00002.gguf")); }
        catch (const std::runtime_error& e) { threw = std::string(e.what()).find("does not declare itself shard") != std::string::npos; }
        CHECK(threw);
        // the same tensor in two shards
        GgufBuilder both1 = s1;
        both1.add_tensor("w.weight", {32}, 0, 0);
        both1.data.assign(128, 1);
        both1.align = 32;
        write_file(td.p / "two-00001-of-00002.gguf", both1.build());
        write_file(td.p / "two-00002-of-00002.gguf", s2.build());
        threw = false;
        try { aw::GgufModel::open(td.path("two-00001-of-00002.gguf")); }
        catch (const std::runtime_error& e) { threw = true; (void) e; }
        CHECK(threw);
        // a whole-model open of shard 1 of 2
        threw = false;
        try { aw::GgufModel m1(std::vector<std::string>{td.path("mdl-00001-of-00002.gguf")}); }
        catch (const std::runtime_error& e) { threw = std::string(e.what()).find("opened as a whole model") != std::string::npos; }
        CHECK(threw);
        threw = false;
        try { aw::GgufModel m0(std::vector<std::string>{}); }
        catch (const std::runtime_error&) { threw = true; }
        CHECK(threw);
    }
}

static void add_spec_keys(GgufBuilder& g, const std::string& A, const std::map<std::string, uint32_t>& over = {}) {
    auto u = [&](const char* k, uint32_t d) {
        const auto it = over.find(k);
        g.add_u32(A + "." + k, it == over.end() ? d : it->second);
    };
    g.add_str("general.architecture", A);
    u("block_count", 9); u("nextn_predict_layers", 1); u("embedding_length", 256);
    u("context_length", 4096); u("attention.head_count", 4);
    if (over.find("attention.head_count_kv") == over.end()) u("attention.head_count_kv", 2);
    g.add_f32(A + ".attention.layer_norm_rms_epsilon", 1e-6f);
    u("expert_count", 8); u("expert_used_count", 2);
    u("expert_feed_forward_length", 64); u("expert_shared_feed_forward_length", 32);
    u("ssm.conv_kernel", 4); u("ssm.inner_size", 128); u("ssm.state_size", 32);
    u("ssm.time_step_rank", 4); u("ssm.group_count", 2);
    u("expert_gating_func", 2); g.add_f32(A + ".rope.freq_base", 1e7f); u("rope.dimension_count", 32);
    g.add_u32_array(A + ".rope.dimension_sections", {8, 12, 12});
    u("full_attention_interval", 4); u("leading_dense_block_count", 1); u("feed_forward_length", 512);
    u("hyper_connection.count", 4); u("hyper_connection.low_rank", 8);
}

static aw::GgufFile* open_spec_file(TempDir& td, const std::string& name, GgufBuilder& g) {
    g.align = 1;
    write_file(td.p / name, g.build());
    return new aw::GgufFile(td.path(name));
}

static void test_model_spec() {
    TempDir td;
    aw::ModelSpec s;
    std::string err;
    {
        GgufBuilder g;
        add_spec_keys(g, "qwen4exp");
        std::unique_ptr<aw::GgufFile> f(open_spec_file(td, "s1.gguf", g));
        CHECK(aw::read_model_spec(*f, s, err));
        CHECK(s.arch == aw::ModelArch::Qwen4Exp && s.arch_name == "qwen4exp");
        CHECK(s.n_layer == 8 && s.n_nextn == 1 && s.n_embd == 256 && s.context_length == 4096);
        CHECK(s.n_head == 4 && s.n_head_kv.size() == 9 && s.n_head_kv[0] == 2 && s.n_head_kv[8] == 2);
        CHECK(s.key_length == 64 && s.value_length == 64);   // n_embd / n_head
        CHECK(s.rope_dims == 32);
        CHECK(s.rope_sections.size() == 3 && s.rope_sections[1] == 12);
        CHECK(s.rope_base == 1e7);
        CHECK(s.rms_eps > 9e-7 && s.rms_eps < 1.1e-6);
        CHECK(s.recurrent.size() == 9);
        CHECK(s.recurrent[0] && s.recurrent[1] && s.recurrent[2] && !s.recurrent[3] && s.recurrent[4] && !s.recurrent[7]);
        CHECK(!s.recurrent[8]);   // the MTP layer
        CHECK(s.ssm_d_conv == 4 && s.ssm_d_inner == 128 && s.ssm_d_state == 32 && s.ssm_dt_rank == 4 && s.ssm_n_group == 2);
        CHECK(s.n_expert == 8 && s.n_expert_used == 2 && s.n_ff_exp == 64 && s.n_ff_shexp == 32 && s.n_expert_shared == 1);
        CHECK(s.n_dense_lead == 1 && s.n_ff == 512);
        CHECK(s.gating == aw::ExpertGating::Sigmoid);
        CHECK(s.hc == 4 && s.hc_low_rank == 8);
        CHECK(!s.layer_routes(0) && s.layer_routes(1) && s.layer_routes(7) && !s.layer_routes(8));
        CHECK(s.n_moe_layers() == 7);
        CHECK(s.moe_index(0) == -1 && s.moe_index(1) == 0 && s.moe_index(7) == 6);
        CHECK(s.swiglu_clamp_exp.empty());
    }
    {   // gating default, per-layer arrays, swiglu clamp
        GgufBuilder g;
        add_spec_keys(g, "qwen35moe");
        g.add_f32_array("qwen35moe.swiglu_clamp_exp", {7, 7, 7, 7, 7, 7, 7, 7, 7});
        g.add_u32_array("qwen35moe.attention.recurrent_layers", {1, 0, 1, 0, 1, 0, 1, 0, 1});
        std::unique_ptr<aw::GgufFile> f(open_spec_file(td, "s2.gguf", g));
        CHECK(aw::read_model_spec(*f, s, err));
        CHECK(s.arch == aw::ModelArch::Qwen35Moe);
        CHECK(s.swiglu_clamp_exp.size() == 9 && s.swiglu_clamp_exp[3] == 7.0);
        CHECK(s.recurrent[0] && !s.recurrent[1] && s.recurrent[2] && s.recurrent[6] && !s.recurrent[8]);   // MTP forced false
    }
    {   // qwen3moe: no SSM keys needed
        GgufBuilder g;
        g.add_str("general.architecture", "qwen3moe");
        g.add_u32("qwen3moe.block_count", 4).add_u32("qwen3moe.embedding_length", 128).add_u32("qwen3moe.attention.head_count", 4);
        g.add_u32("qwen3moe.expert_count", 8).add_u32("qwen3moe.expert_used_count", 2).add_f32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6f);
        g.add_u32("qwen3moe.expert_feed_forward_length", 32);
        std::unique_ptr<aw::GgufFile> f(open_spec_file(td, "s3.gguf", g));
        CHECK(aw::read_model_spec(*f, s, err));
        CHECK(s.arch == aw::ModelArch::Qwen3Moe && s.n_layer == 4 && s.gating == aw::ExpertGating::Softmax);
        CHECK(!s.recurrent[0] && !s.recurrent[3]);
        CHECK(s.n_dense_lead == 0 && s.n_moe_layers() == 4);
    }
    // refusals
    auto refuse = [&](const char* name, const std::function<void(GgufBuilder&)>& mk, const char* needle) {
        GgufBuilder g;
        mk(g);
        std::unique_ptr<aw::GgufFile> f(open_spec_file(td, name, g));
        aw::ModelSpec x;
        std::string e;
        const bool ok = aw::read_model_spec(*f, x, e);
        CHECK(!ok);
        CHECK(e.find(needle) != std::string::npos);
    };
    refuse("r1.gguf", [](GgufBuilder& g) { g.add_u32("a", 1); }, "missing general.architecture");
    refuse("r2.gguf", [](GgufBuilder& g) { g.add_str("general.architecture", "llama"); }, "not supported");
    refuse("r3.gguf", [](GgufBuilder& g) { g.add_str("general.architecture", "qwen3moe"); }, "missing qwen3moe.block_count");
    refuse("r4.gguf", [](GgufBuilder& g) { add_spec_keys(g, "qwen4exp", {{"nextn_predict_layers", 9}}); }, "MTP layers");
    refuse("r5.gguf", [](GgufBuilder& g) { add_spec_keys(g, "qwen4exp", {{"expert_gating_func", 9}}); }, "expert_gating_func");
    refuse("r6.gguf", [](GgufBuilder& g) { add_spec_keys(g, "qwen4exp", {{"expert_used_count", 99}}); }, "expert_used_count");
    refuse("r7.gguf", [](GgufBuilder& g) { add_spec_keys(g, "qwen4exp", {{"ssm.inner_size", 0}}); }, "gated delta-net");
    refuse("r8.gguf", [](GgufBuilder& g) { add_spec_keys(g, "qwen4exp", {{"leading_dense_block_count", 8}}); }, "leading_dense_block_count");
    refuse("r9.gguf", [](GgufBuilder& g) { add_spec_keys(g, "qwen4exp", {{"attention.head_count_kv", 0}}); g.add_u32_array("qwen4exp.attention.head_count_kv", {1, 2}); }, "neither a number nor one per layer");
}

// ===================================================================================================================
// Wave 2: aux CPUs, pool cores, window set
// ===================================================================================================================
static void test_aux_and_pool_cores() {
    std::vector<int> v;
    CHECK(ar::aux_cpus::parse_cpu_list("24,26,30-31", v) && v == (std::vector<int>{24, 26, 30, 31}));
    CHECK(ar::aux_cpus::parse_cpu_list("5,3,3,1-2", v) && v == (std::vector<int>{1, 2, 3, 5}));
    CHECK(ar::aux_cpus::parse_cpu_list("0", v) && v == (std::vector<int>{0}));
    CHECK(!ar::aux_cpus::parse_cpu_list("", v) && v.empty());
    CHECK(!ar::aux_cpus::parse_cpu_list("a", v) && v.empty());
    CHECK(!ar::aux_cpus::parse_cpu_list("3-1", v) && v.empty());
    CHECK(!ar::aux_cpus::parse_cpu_list("1,,2", v));
    CHECK(!ar::aux_cpus::parse_cpu_list("1,2,", v));
    CHECK(!ar::aux_cpus::parse_cpu_list("-1", v));
    CHECK(!ar::aux_cpus::parse_cpu_list("1;2", v));
    CHECK(!ar::aux_cpus::parse_cpu_list("200000", v));

    std::vector<ar::aux_cpus::LogicalCpu> topo;
    for (int c = 0; c < 8; ++c) topo.push_back({c, 0, c / 2});
    CHECK((ar::aux_cpus::derive(topo, 0, {2, 4}) == std::vector<int>{1, 6, 7}));
    CHECK((ar::aux_cpus::derive(topo, 0, {}) == std::vector<int>{1, 2, 3, 4, 5, 6, 7}));
    CHECK((ar::aux_cpus::derive(topo, 3, {0}) == std::vector<int>{2, 4, 5, 6, 7}));
    CHECK(ar::aux_cpus::derive({}, 0, {}).empty());
    std::vector<ar::aux_cpus::LogicalCpu> unknown = {{0, -1, -1}, {1, -1, -1}};
    CHECK(ar::aux_cpus::derive(unknown, 0, {}).empty());   // unknown cores are never returned
    CHECK((ar::aux_cpus::restrict_list({0, 1, 2, 9}, topo, 0, {2}) == std::vector<int>{1}));
    CHECK((ar::aux_cpus::restrict_list({5, 6, 7}, topo, -1, {}) == std::vector<int>{5, 6, 7}));
    CHECK(ar::aux_cpus::restrict_list({}, topo, 0, {}).empty());

    ar::aux_cpus::Config cfg;
    std::string err;
    CHECK(ar::aux_cpus::parse_spec("", cfg, err) && !cfg.on);
    CHECK(ar::aux_cpus::parse_spec("off", cfg, err) && !cfg.on && !cfg.use_list);
    CHECK(ar::aux_cpus::parse_spec("auto", cfg, err) && cfg.on && !cfg.use_list);
    CHECK(ar::aux_cpus::parse_spec("24,26", cfg, err) && cfg.on && cfg.use_list && cfg.list.size() == 2);
    CHECK(!ar::aux_cpus::parse_spec("bogus", cfg, err) && err.find("--aux-cpus takes off, auto") != std::string::npos);
    CHECK(!cfg.on);
#if !defined(__linux__)
    CHECK(ar::aux_cpus::configure("auto", err));
    CHECK(!ar::aux_cpus::configure("bogus", err));
    CHECK(!ar::aux_cpus::enabled() && ar::aux_cpus::plan().empty() && ar::aux_cpus::sweep() == 0 && ar::aux_cpus::restore() == 0);
    CHECK(!ar::aux_cpus::set_topology(0, {}).empty());
#endif

    // pool cores
    namespace pc = archi::kernels::cpu;
    CHECK(pc::format_cpu_list({}) == "none");
    CHECK(pc::format_cpu_list({4}) == "4");
    CHECK(pc::format_cpu_list({0, 1, 2, 3}) == "0-3");
    CHECK(pc::format_cpu_list({2, 4, 6, 8, 10, 12}) == "2,4,...,12");
    CHECK(pc::format_cpu_list({0, 1, 5}) == "0,1,5");
    CHECK(pc::format_cpu_list({1, 3, 4, 9}) == "1,3,4,9");
    {
        std::vector<int> many(70);
        for (int i = 0; i < 70; ++i) many[(size_t) i] = i * i;
        CHECK(pc::format_cpu_list(many).find("... and 6 more") != std::string::npos);
    }
    std::string e;
    CHECK(pc::parse_pool_cores("0,2,4,6", v, e) && v == (std::vector<int>{0, 2, 4, 6}));
    CHECK(pc::parse_pool_cores("2-14:2", v, e) && v == (std::vector<int>{2, 4, 6, 8, 10, 12, 14}));
    CHECK(pc::parse_pool_cores(" 1 , 3-5 ", v, e) && v == (std::vector<int>{1, 3, 4, 5}));
    CHECK(pc::parse_pool_cores("3,3,3", v, e) && v == (std::vector<int>{3}));
    CHECK(pc::parse_pool_cores("0-3,2-5", v, e) && v == (std::vector<int>{0, 1, 2, 3, 4, 5}));
    CHECK(!pc::parse_pool_cores("", v, e) && v.empty() && e.find("empty") != std::string::npos);
    CHECK(!pc::parse_pool_cores("x", v, e) && e.find("not a list") != std::string::npos);
    CHECK(!pc::parse_pool_cores("5-2", v, e) && e.find("does not go up") != std::string::npos);
    CHECK(!pc::parse_pool_cores("2-8:0", v, e) && e.find("step") != std::string::npos);
    CHECK(!pc::parse_pool_cores("1,", v, e));
    CHECK(!pc::parse_pool_cores("0-100000:1", v, e) && e.find("4096") != std::string::npos);

    std::vector<pc::LogicalCpuInfo> lay;
    for (int c = 0; c < 8; ++c) lay.push_back({c, c / 2});
    pc::PoolCoresCheck r = pc::check_pool_cores({0, 2, 4, 6}, lay, 1);
    CHECK(r.cpus == (std::vector<int>{0, 2, 4, 6}));
    CHECK(r.warnings.size() == 1 && r.warnings[0].find("shares a core with the host") != std::string::npos);
    r = pc::check_pool_cores({0, 1, 2}, lay, -1);
    CHECK(r.cpus.size() == 3 && r.warnings.size() == 1 && r.warnings[0].find("two hardware threads of one core") != std::string::npos);
    r = pc::check_pool_cores({0, 99, 98}, lay, -1);
    CHECK(r.cpus == (std::vector<int>{0}) && r.warnings.size() == 1 && r.warnings[0].find("left out: 98,99") == std::string::npos);
    CHECK(r.warnings[0].find("left out: 99,98") != std::string::npos && r.warnings[0].find("are not logical processors") != std::string::npos);
    r = pc::check_pool_cores({0, 99}, lay, -1);
    CHECK(r.warnings.size() == 1 && r.warnings[0].find("is not a logical processor") != std::string::npos);
    r = pc::check_pool_cores({2, 4}, lay, 2);
    CHECK(r.warnings.size() == 1 && r.warnings[0].find("also the host thread's") != std::string::npos);
    r = pc::check_pool_cores({2, 4}, lay, 6);
    CHECK(r.warnings.empty());
    r = pc::check_pool_cores({}, lay, 0);
    CHECK(r.cpus.empty() && r.warnings.empty());
    CHECK(pc::describe_worker_placement({}, 0, lay, false).empty());
    {
        const std::string d = pc::describe_worker_placement({2, 4, 6}, 0, lay, false);
        CHECK(d.find("CPU workers on logical processors 2,4,6 (3 workers, one per physical core") == 0);
        CHECK(d.find("host on 0)") != std::string::npos);
        const std::string d2 = pc::describe_worker_placement({2, 3}, 0, lay, true);
        CHECK(d2.find("your --pool-cores list") != std::string::npos && d2.find("1 core carries more than one worker") != std::string::npos);
        const std::string d3 = pc::describe_worker_placement({0}, 0, lay, false);
        CHECK(d3.find("1 worker,") != std::string::npos && d3.find("a worker shares the host's core") != std::string::npos);
        const std::string d4 = pc::describe_worker_placement({40, 41}, -1, lay, false);
        CHECK(d4.find("did not say") != std::string::npos && d4.find("host not pinned") != std::string::npos);
    }
}

static void test_window_set() {
    as::WindowSet w;
    CHECK(!w.on() && w.str() == "off");
    CHECK(w.has(3) && w.has(100) && w.has(0));
    CHECK(w.up(5) == 5 && w.down(5) == 5 && w.next(5) == 6 && w.fit(6, 3) == 6);
    CHECK(w.prompt_window(8, 3) == 3 && w.prompt_window(8, 20) == 8);
    std::string err;
    w = as::WindowSet::parse(nullptr, err);
    CHECK(!w.on() && err.empty());
    w = as::WindowSet::parse("", err);
    CHECK(!w.on() && err.empty());
    w = as::WindowSet::parse("2,4,8", err);
    CHECK(w.on() && err.empty() && w.str() == "1,2,4,8");
    CHECK(w.has(1) && w.has(2) && !w.has(3) && w.has(4) && !w.has(5) && w.has(8) && !w.has(9) && !w.has(0));
    CHECK(w.up(3) == 4 && w.up(4) == 4 && w.up(0) == 1 && w.up(9) == 8);
    CHECK(w.down(7) == 4 && w.down(8) == 8 && w.down(1) == 1 && w.down(100) == 8);
    CHECK(w.next(1) == 2 && w.next(2) == 4 && w.next(4) == 8 && w.next(8) == 0 && w.next(-3) == 1);
    CHECK(w.fit(3, 8) == 4);
    CHECK(w.fit(5, 6) == 4);
    CHECK(w.fit(3, 3) == 2);
    CHECK(w.fit(1, 0) == 1);
    CHECK(w.fit(8, 8) == 8);
    CHECK(w.prompt_window(8, 5) == 4 && w.prompt_window(8, 100) == 8 && w.prompt_window(8, 1) == 1);
    const as::WindowSet lim = w.limited(4);
    CHECK(lim.on() && lim.str() == "1,2,4" && !lim.has(8));
    CHECK(!w.limited(1).on());            // only size 1 left: off
    CHECK(w.limited(0).on() == false);
    CHECK(w.limited(100).str() == "1,2,4,8");
    CHECK(!as::WindowSet().limited(2).on());
    err.clear();
    w = as::WindowSet::parse("2,9", err);
    CHECK(!w.on() && err.find("1..8") != std::string::npos);
    w = as::WindowSet::parse("0", err);
    CHECK(!w.on() && !err.empty());
    w = as::WindowSet::parse("2,x", err);
    CHECK(!w.on() && !err.empty());
    w = as::WindowSet::parse("2 3", err);
    CHECK(!w.on() && !err.empty());
    w = as::WindowSet::parse("1", err);
    CHECK(!w.on() && err.find("only size 1") != std::string::npos);
    w = as::WindowSet::parse("1,1", err);
    CHECK(!w.on() && err.find("only size 1") != std::string::npos);
    w = as::WindowSet::parse("3", err);
    CHECK(w.on() && err.empty() && w.str() == "1,3");
}

// ===================================================================================================================
// Wave 2 Group C: conversation buffer / cache / disk iface, exchange storage, kva, vmm, verify helpers
// ===================================================================================================================
static int g_beats = 0;
static void beat_fn() { ++g_beats; }

static void test_conversation_buffer() {
    ar::ConversationBuffer b;
    CHECK(b.empty() && b.size() == 0 && b.bytes() == 0);
    b.resize(100, 7);
    CHECK(b.size() == 100 && !b.empty());
    uint8_t out[100];
    CHECK(b.read(out, 0, 100));
    bool all7 = true;
    for (uint8_t x : out) all7 = all7 && x == 7;
    CHECK(all7);
    CHECK(!b.read(out, 90, 11));
    CHECK(!b.read(out, 101, 0));
    CHECK(b.read(out, 100, 0));
    CHECK(b.visit(10, 20, [&](uint8_t* p, size_t n, size_t at) { std::memset(p, 9, n); return at == 10 && n == 20; }));
    CHECK(b.read(out, 0, 100) && out[9] == 7 && out[10] == 9 && out[29] == 9 && out[30] == 7);
    b.resize(150, 1);
    CHECK(b.size() == 150 && b.read(out, 99, 1) && out[0] == 7);
    uint8_t tail[1];
    CHECK(b.read(tail, 149, 1) && tail[0] == 1);
    b.pop_back();
    CHECK(b.size() == 149);
    b.resize(10);
    CHECK(b.size() == 10);
    b.resize(0);
    CHECK(b.empty());

    ar::ConversationBuffer l{1, 2, 3, 4};
    CHECK(l.size() == 4);
    uint8_t o4[4];
    CHECK(l.read(o4, 0, 4) && o4[0] == 1 && o4[3] == 4);
    ar::ConversationBuffer c2 = l;
    CHECK(c2 == l);
    c2.visit(2, 1, [](uint8_t* p, size_t, size_t) { *p = 99; return true; });
    CHECK(!(c2 == l));
    ar::ConversationBuffer m = std::move(c2);
    CHECK(m.size() == 4 && c2.size() == 0);
    ar::ConversationBuffer n2;
    n2 = std::move(m);
    CHECK(n2.size() == 4 && m.size() == 0);
    const ar::ConversationBuffer cl = l;
    CHECK(cl.visit(1, 2, [](const uint8_t* p, size_t n, size_t) { return n == 2 && p[0] == 2; }));
    CHECK(!cl.visit(3, 2, [](const uint8_t*, size_t, size_t) { return true; }));
    CHECK(ar::ConversationBuffer{}.size() == 0);
    CHECK(ar::ConversationBuffer({1, 2}) == ar::ConversationBuffer({1, 2}));
    CHECK(!(ar::ConversationBuffer({1, 2}) == ar::ConversationBuffer({1, 2, 3})));
    CHECK(l.bytes() >= l.size());
    CHECK(l.allocation_peak(2) == l.bytes());
    CHECK(l.allocation_peak(1000) >= l.bytes());
    CHECK(ar::ConversationBuffer().allocation_peak(100) >= 100);
    CHECK(ar::ConversationBuffer().allocation_peak(SIZE_MAX) == SIZE_MAX || ar::ConversationBuffer().allocation_peak(SIZE_MAX) > 0);

    // segments: 17 MiB spans two 16 MiB segments; content survives the boundary
    ar::ConversationBuffer seg;
    g_beats = 0;
    CHECK(ar::conversation_buffer_set_beat(&beat_fn));
    seg.resize(ar::ConversationBuffer::segment_bytes + 1024, 5);
    CHECK(g_beats >= 2);
    CHECK(seg.size() == ar::ConversationBuffer::segment_bytes + 1024);
    uint8_t edge[4];
    CHECK(seg.read(edge, ar::ConversationBuffer::segment_bytes - 2, 4) && edge[0] == 5 && edge[3] == 5);
    int visits = 0;
    CHECK(seg.visit(ar::ConversationBuffer::segment_bytes - 10, 20, [&](uint8_t*, size_t, size_t) { ++visits; return true; }));
    CHECK(visits == 2);
    seg.resize(ar::ConversationBuffer::segment_bytes / 2);
    CHECK(seg.size() == ar::ConversationBuffer::segment_bytes / 2);
    ar::conversation_buffer_set_beat(nullptr);
    ar::conversation_buffer_beat();   // no hook: nothing happens
    CHECK(g_beats >= 2);
}

static ar::SavedConversation make_saved(std::initializer_list<int32_t> ids, size_t kv_bytes, bool pinned_cp = false, std::initializer_list<int32_t> cp = {}) {
    ar::SavedConversation s;
    s.live.ids.assign(ids);
    if (cp.size()) {
        ar::ConversationCheckpoint c;
        c.ids.assign(cp);
        c.pinned = pinned_cp;
        s.checkpoints.push_back(c);
    }
    ar::ConversationKv kv;
    kv.k.resize(kv_bytes);
    s.kv.push_back(std::move(kv));
    return s;
}

static void test_conversation_cache_and_disk() {
    using ar::ConversationCheckpoint;
    ConversationCheckpoint cp;
    cp.ids = {1, 2, 3};
    const std::vector<int32_t> prompt = {1, 2, 3, 4, 5};
    const std::vector<ar::ConversationImageKey> none;
    CHECK(ar::conversation_prefix(cp, prompt, none) == 3);
    CHECK(ar::conversation_prefix(cp, std::vector<int32_t>{1, 2, 3}, none) == 0);          // the whole prompt: nothing to extend
    CHECK(ar::conversation_prefix(cp, std::vector<int32_t>{1, 9, 3, 4}, none) == 0);       // diverges
    CHECK(ar::conversation_prefix(ConversationCheckpoint{}, prompt, none) == 0);
    cp.imgs = {{1, 0xAB}};
    CHECK(ar::conversation_prefix(cp, prompt, none) == 0);                                  // image missing from the prompt
    CHECK(ar::conversation_prefix(cp, prompt, {{1, 0xAB}}) == 3);
    CHECK(ar::conversation_prefix(cp, prompt, {{1, 0xCD}}) == 0);
    CHECK(ar::conversation_prefix(cp, prompt, {{1, 0xAB}, {4, 0x11}}) == 3);                // an image past the prefix is ignored
    CHECK((ar::ConversationImageKey{1, 2} == ar::ConversationImageKey{1, 2}));
    CHECK(!(ar::ConversationImageKey{1, 2} == ar::ConversationImageKey{1, 3}));
    CHECK(cp.bytes() > 0);
    ConversationCheckpoint withparts = cp;
    withparts.stage_parts.push_back(cp);
    CHECK(withparts.bytes() > cp.bytes());

    CHECK(ar::conversation_chain_holds(cp, cp.ids, cp.imgs, {}));
    CHECK(!ar::conversation_chain_holds(cp, {1, 2}, cp.imgs, {}));
    CHECK(ar::conversation_chain_holds(cp, {1, 2}, {}, {cp}));

    ar::ConversationCache off(0, 4);
    CHECK(!off.enabled());
    CHECK(!off.put(make_saved({1, 2, 3}, 10)));
    ar::ConversationCache cache(1 << 20, 3, 100);
    CHECK(cache.enabled() && cache.size() == 0 && cache.slots() == 3);
    CHECK(!cache.wants(99) && cache.wants(100));
    CHECK(ar::ConversationCache(10, 1).wants(1));
    CHECK(cache.can_fit(1000) && !cache.can_fit(1 << 21) && !cache.can_fit(10, 1 << 21));
    CHECK(cache.put(make_saved({1, 2, 3}, 1000)));
    CHECK(cache.size() == 1 && cache.bytes() > 1000);
    CHECK(cache.longest_tokens() == 3);
    auto m = cache.best(std::vector<int32_t>{1, 2, 3, 4}, none, true);
    CHECK(m.tokens == 3 && m.live && m.index == 0 && m.serial == 1);
    CHECK(cache.best(std::vector<int32_t>{9, 9}, none, true).tokens == 0);
    CHECK(cache.best(std::vector<int32_t>{1, 2, 3, 4}, none, false).tokens == 0);          // other cvec mode
    CHECK(cache.find(m.serial) != nullptr && cache.find(77) == nullptr);
    CHECK(cache.index_of(m.serial) == 0 && cache.index_of(77) == SIZE_MAX);
    CHECK(!cache.borrows(m));                                                                // live match: no borrow
    {
        ar::SavedConversation two = make_saved({5, 6, 7, 8}, 500, false, {5, 6});
        ar::ConversationCheckpoint deeper;
        deeper.ids = {5, 6, 7};
        two.checkpoints.push_back(deeper);
        CHECK(cache.put(std::move(two)));
    }
    auto m2 = cache.best(std::vector<int32_t>{5, 6, 9}, none, true);
    CHECK(m2.tokens == 2 && !m2.live && m2.index == 1);
    CHECK(cache.borrows(m2));
    CHECK(cache.best(std::vector<int32_t>{5, 6, 7, 9}, none, true).tokens == 3);
    CHECK(!cache.borrows(cache.best(std::vector<int32_t>{5, 6, 7, 9}, none, true)));   // the deepest checkpoint: nothing left to borrow
    cache.count_borrow();
    CHECK(cache.borrowed() == 1);
    cache.guard(m2.serial);
    CHECK(!cache.guard_blocked());
    cache.unguard();
    CHECK(cache.evictions() == 0);
    CHECK(cache.put(make_saved({10, 11}, 100)));
    CHECK(cache.size() == 3);
    CHECK(cache.put(make_saved({12, 13}, 100)));        // slots full: the oldest leaves
    CHECK(cache.size() == 3 && cache.evictions() == 1);
    CHECK(cache.best(std::vector<int32_t>{1, 2, 3, 4}, none, true).tokens == 0);
    std::vector<ar::SavedConversation> evicted;
    CHECK(cache.make_room(10, 0, &evicted) && evicted.size() == 1);
    CHECK(!cache.make_room(1 << 22));
    auto taken = cache.take(0);
    CHECK(taken.live.ids.size() == 4 || taken.live.ids.size() == 2);
    CHECK(cache.evict_oldest());
    CHECK(cache.clear() <= 3 && cache.size() == 0 && cache.bytes() == 0);
    CHECK(!cache.evict_oldest());

    // superseded entries: a chain that holds the old deepest checkpoint drops it
    ar::ConversationCache c2(1 << 20, 4);
    CHECK(c2.put(make_saved({1, 2, 3, 4}, 10, false, {1, 2})));
    ar::SavedConversation next = make_saved({1, 2, 3, 4, 5, 6}, 10, false, {1, 2});
    CHECK(c2.put(std::move(next)));
    CHECK(c2.size() == 1 && c2.superseded() == 1);
    CHECK(c2.parked_prefix_tokens({1, 2}, {}, {}, true) == 2);
    CHECK(c2.parked_prefix_tokens({9}, {}, {}, true) == 0);
    // pinned shared prefixes are never evicted
    ar::ConversationCache c3(1 << 20, 1);
    CHECK(c3.put(make_saved({1, 2, 3}, 10, true, {1, 2})));
    CHECK(c3.entries()[0].pinned());
    CHECK(!c3.put(make_saved({7, 8, 9}, 10)));
    CHECK(c3.size() == 1);
    // KV reuse
    ar::ConversationCache c4(1 << 20, 2);
    std::vector<ar::ConversationKv> kvs(1);
    kvs[0].k.resize(1000);
    c4.retain(std::move(kvs), 50);
    CHECK(c4.retained_bytes() >= 1000 && c4.bytes() >= 1000);
    c4.limit_reuse(20);
    ar::ConversationKvReuse re = c4.take_reuse();
    CHECK(re.captured_tokens == 50 && re.unchanged_tokens == 20 && re.kv.size() == 1 && re.bytes() >= 1000);
    CHECK(c4.retained_bytes() == 0 || c4.retained_bytes() < 1000);
    std::vector<ar::ConversationKv> kvs2(1);
    kvs2[0].k.resize(10);
    c4.retain(std::move(kvs2), 5);
    c4.limit_reuse(0);
    CHECK(c4.take_reuse().kv.empty());
    ar::ConversationKv ckv;
    ckv.k.resize(10); ckv.v.resize(20);
    CHECK(ckv.bytes() >= 30);

    // disk match
    std::vector<ar::ConversationDiskEntry> entries(3);
    entries[0].live.ids = {1, 2, 3};
    entries[1].live.ids = {1, 2};
    entries[1].checkpoints.resize(1);
    entries[1].checkpoints[0].ids = {1, 2, 3, 4};
    entries[2].live.ids = {1, 2, 3, 4, 5};
    entries[2].cvec = false;
    const std::vector<int32_t> p = {1, 2, 3, 4, 5, 6};
    ar::ConversationDiskMatch dm = ar::conversation_disk_best(entries, p, none, true);
    CHECK(dm.tokens == 4 && dm.index == 1 && !dm.live);
    dm = ar::conversation_disk_best(entries, p, none, false);
    CHECK(dm.tokens == 5 && dm.index == 2 && dm.live);
    dm = ar::conversation_disk_best(entries, std::vector<int32_t>{1, 2, 3, 9}, none, true);
    CHECK(dm.tokens == 3 && dm.index == 0 && dm.live);
    dm = ar::conversation_disk_best(entries, std::vector<int32_t>{7}, none, true);
    CHECK(dm.tokens == 0);
    CHECK(ar::conversation_disk_best(std::vector<ar::ConversationDiskEntry>{}, p, none, true).tokens == 0);
    ar::ConversationDiskOptions opt;
    CHECK(opt.budget == 0 && opt.checkpoints == 2 && !opt.compress && opt.stage_parts == 0 && opt.max_age.count() == 0);
}

static void test_exchange_storage() {
    am::ExchangeStorage ex;
    CHECK(!ex.active() && ex.exchanges() == 0 && ex.block_sizes() == 0);
    std::vector<uint8_t> resident(40, 0), spare(20, 0);
    const std::vector<uint64_t> offsets = {0, 10, 20, 30, ~uint64_t{0}};
    std::string err;
    CHECK(ex.initialize(offsets, resident.data(), resident.data(), 40, spare.data(), spare.data(), 2, 10, err));
    CHECK(ex.active() && ex.block_sizes() == 1);
    CHECK(ex.resident(0).host == resident.data() && ex.resident(3).host == resident.data() + 30);
    CHECK(ex.resident(4).host == nullptr && ex.resident(99).host == nullptr);
    CHECK(ex.spare(0).host == spare.data() && ex.spare(1).host == spare.data() + 10);
    CHECK(ex.spare(2).host == nullptr);
    CHECK(ex.spare(0, 11).host == nullptr);
    CHECK(!ex.initialize(offsets, resident.data(), resident.data(), 40, spare.data(), spare.data(), 2, 10, err) && err.find("already") != std::string::npos);
    // commit: expert 4 (absent) takes spare 0, expert 1's block goes back to the spare list
    CHECK(!ex.commit(1, 4, 0, resident.data(), 10));                         // staged pointer is not the spare
    CHECK(ex.commit(1, 4, 0, spare.data(), 10));
    CHECK(ex.resident(4).host == spare.data() && ex.resident(1).host == nullptr);
    CHECK(ex.spare(0).host == resident.data() + 10);
    CHECK(ex.exchanges() == 1 && ex.avoided_bytes() == 10);
    CHECK(!ex.commit(1, 2, 0, resident.data() + 10, 10));                    // expert 1 no longer resident / 2 is
    CHECK(!ex.commit(9, 1, 0, spare.data(), 10));
    CHECK(!ex.commit(0, 1, 5, spare.data(), 10));
    CHECK(!ex.commit(0, 1, 0, nullptr, 10));
    CHECK(!ex.commit(0, 1, 0, resident.data() + 10, 7));                     // no spare of that size
    ex.clear();
    CHECK(!ex.active() && ex.exchanges() == 0);

    // geometry refusals
    CHECK(!ex.initialize(offsets, nullptr, resident.data(), 40, spare.data(), spare.data(), 2, 10, err) && err.find("invalid") != std::string::npos);
    CHECK(!ex.initialize(offsets, resident.data(), resident.data(), 41, spare.data(), spare.data(), 2, 10, err));
    CHECK(!ex.initialize({0, 10, 10, 30}, resident.data(), resident.data(), 40, spare.data(), spare.data(), 2, 10, err) && err.find("duplicate") != std::string::npos);
    CHECK(!ex.initialize({0, 10, 20}, resident.data(), resident.data(), 40, spare.data(), spare.data(), 2, 10, err) && err.find("unassigned") != std::string::npos);
    CHECK(!ex.initialize({0, 10, 20, 35}, resident.data(), resident.data(), 40, spare.data(), spare.data(), 2, 10, err));
    CHECK(!ex.initialize({0, 10, 20, 30}, resident.data(), resident.data(), 40, spare.data(), spare.data(), 0, 10, err));

    // sized: two classes (8 and 16 bytes)
    std::vector<uint8_t> r2(64, 0), s2(200, 0);
    const std::vector<uint64_t> offs = {0, 8, 16, 32};
    const std::vector<uint64_t> sizes = {8, 8, 16, 16};
    CHECK(am::ExchangeStorage::exchange_bytes_needed(sizes, 2, 0) == 2 * (8 + 16));
    CHECK(am::ExchangeStorage::exchange_bytes_needed(sizes, 2, 1) == 1 * 24 + 16);
    CHECK(am::ExchangeStorage::exchange_bytes_needed(sizes, 2, 3) == 0);
    CHECK(am::ExchangeStorage::exchange_bytes_needed({}, 2, 0) == 0);
    CHECK(am::ExchangeStorage::exchange_bytes_needed(sizes, 0, 0) == 0);
    CHECK(ex.initialize_sized(offs, sizes, r2.data(), r2.data(), 64, s2.data(), s2.data(), 48, 2, 0, err));
    CHECK(ex.block_sizes() == 2);
    CHECK(ex.spare(0, 8).host == s2.data() && ex.spare(1, 8).host == s2.data() + 8);
    CHECK(ex.spare(0, 16).host == s2.data() + 16 && ex.spare(1, 16).host == s2.data() + 32);
    CHECK(ex.spare(0).host == ex.spare(0, 16).host);   // the largest size
    CHECK(ex.spare(0, 12).host == nullptr);
    ex.clear();
    CHECK(!ex.initialize_sized(offs, sizes, r2.data(), r2.data(), 64, s2.data(), s2.data(), 40, 2, 0, err) && err.find("does not hold") != std::string::npos);
    CHECK(!ex.initialize_sized(offs, {8, 8}, r2.data(), r2.data(), 64, s2.data(), s2.data(), 48, 2, 0, err));
    CHECK(!ex.initialize_sized({0, 4}, {8, 8}, r2.data(), r2.data(), 64, s2.data(), s2.data(), 48, 2, 0, err) && err.find("duplicate") != std::string::npos);
    CHECK(!ex.initialize_sized({60}, {8}, r2.data(), r2.data(), 64, s2.data(), s2.data(), 48, 2, 0, err) && err.find("invalid resident") != std::string::npos);
    // bounce spares exist in the largest class only
    CHECK(ex.initialize_sized(offs, sizes, r2.data(), r2.data(), 64, s2.data(), s2.data(), 48, 2, 1, err));
    CHECK(ex.spare(1, 8).host == nullptr && ex.spare(1, 16).host != nullptr && ex.spare(0, 8).host != nullptr);
}

static void test_kva_and_vmm() {
    CHECK(ar::kKvaBackend);
    CHECK(ar::kKvaSuffixDefault == 2048 && ar::kKvaSplitDefault == 36);
    CHECK(std::strstr(ar::kKvaShapeReason, "not one KVA was measured on") != nullptr);
    CHECK(ar::kva_engine().blocked.empty());
    const char* names[] = {"ARCHI_KVA", "ARCHI_KVA_SPLIT", "ARCHI_KVA_SUFFIX", "ARCHI_KVA_MIN_PROMPT", "ARCHI_KVA_PARITY", "ARCHI_KVA_DRAFT_FLOOR",
                           "ARCHI_KVA_ANY_MODEL", "ARCHI_KVA_CAPTURE", "ARCHI_KVA_ORACLE", "ARCHI_KVA_PROJECTOR", "ARCHI_KVA_MODE", "ARCHI_KVA_SKIP",
                           "ARCHI_KVA_ONLY", "ARCHI_KVA_CAPTURE_FP32", "ARCHI_KVA_ORACLE_FP32"};
    auto clear_env = [&] { for (const char* n : names) set_env(n, nullptr); };
    clear_env();
#ifdef _WIN32
    // _putenv_s with an empty string removes the variable on Windows; the readers treat "" and unset alike
#endif
    ar::KvaConfig k = ar::kva_config_from_env();
    CHECK(!k.on && !k.explicit_on && !k.capture && !k.parity && !k.any_model);
    CHECK(k.split == 36 && k.suffix_env == 0 && k.min_prompt == 4096);
    CHECK(k.mode == ar::KvaConfig::Mode::Identity && k.only == ar::KvaConfig::Only::All && k.skip == ar::KvaConfig::Skip::StateOnly);
    CHECK(k.effective_suffix() == 2048);
    set_env("ARCHI_KVA", "1"); set_env("ARCHI_KVA_SPLIT", "40"); set_env("ARCHI_KVA_SUFFIX", "512"); set_env("ARCHI_KVA_MIN_PROMPT", "1000");
    set_env("ARCHI_KVA_PARITY", "1"); set_env("ARCHI_KVA_ONLY", "gdn"); set_env("ARCHI_KVA_SKIP", "moe"); set_env("ARCHI_KVA_MODE", "linear");
    set_env("ARCHI_KVA_CAPTURE", "/tmp/cap"); set_env("ARCHI_KVA_CAPTURE_FP32", "1");
    k = ar::kva_config_from_env();
    CHECK(k.on && k.explicit_on && k.split == 40 && k.suffix_env == 512 && k.min_prompt == 1000 && k.parity);
    CHECK(k.only == ar::KvaConfig::Only::Gdn && k.skip == ar::KvaConfig::Skip::Moe && k.mode == ar::KvaConfig::Mode::Linear);
    CHECK(k.capture && k.capture_dir == "/tmp/cap" && k.capture_fp32);
    CHECK(k.effective_suffix() == 512);
    set_env("ARCHI_KVA", "0");
    k = ar::kva_config_from_env();
    CHECK(!k.on && !k.explicit_on);
    set_env("ARCHI_KVA", "1"); set_env("ARCHI_KVA_MODE", "oracle"); set_env("ARCHI_KVA_ONLY", "qsa"); set_env("ARCHI_KVA_SUFFIX", "-5");
    set_env("ARCHI_KVA_ORACLE", "/tmp/o"); set_env("ARCHI_KVA_ORACLE_FP32", "1");
    k = ar::kva_config_from_env();
    CHECK(k.mode == ar::KvaConfig::Mode::Oracle && k.only == ar::KvaConfig::Only::Qsa && k.suffix_env == 0 && k.oracle_dir == "/tmp/o" && k.oracle_fp32);
    set_env("ARCHI_KVA_PROJECTOR", "/tmp/p"); set_env("ARCHI_KVA_MODE", "bogus");
    k = ar::kva_config_from_env();
    CHECK(k.projector == "/tmp/p" && k.mode == ar::KvaConfig::Mode::Identity);
    clear_env();
    CHECK(ar::kva_env_i64("ARCHI_KVA_NOPE", 17) == 17);
    set_env("ARCHI_KVA_NOPE", "23");
    CHECK(ar::kva_env_i64("ARCHI_KVA_NOPE", 17) == 23);
    CHECK(ar::kva_env_flag("ARCHI_KVA_NOPE", false));
    set_env("ARCHI_KVA_NOPE", "0");
    CHECK(!ar::kva_env_flag("ARCHI_KVA_NOPE", true));
    set_env("ARCHI_KVA_NOPE", nullptr);
    CHECK(ar::kva_env_flag("ARCHI_KVA_NOPE", true));

    // decline reasons, in order
    ar::KvaConfig c;
    ar::KvaEngine e;
    bool routine = true;
    CHECK(std::strstr(c.decline(e, 0, 10000, 0, -1, 48, false, false, &routine), "off") != nullptr && !routine);
    c.on = true;
    c.capture = true;
    CHECK(std::strcmp(c.decline(e, 0, 10000, 0, -1, 48), "capture mode") == 0);
    c.capture = false;
    e.blocked = "blocked by test";
    CHECK(std::strcmp(c.decline(e, 0, 10000, 0, -1, 48), "blocked by test") == 0);
    e.blocked.clear();
    CHECK(std::strstr(c.decline(e, 5, 10000, 0, -1, 48, false, false, &routine), "continuation") != nullptr && routine);
    CHECK(std::strstr(c.decline(e, 0, 10000, 2, -1, 48), "layer split") != nullptr);
    CHECK(std::strstr(c.decline(e, 0, 10000, 0, 24, 48), "layer split") != nullptr);
    CHECK(c.decline(e, 0, 10000, 0, 48, 48) == nullptr);
    CHECK(std::strstr(c.decline(e, 0, 10000, 0, -1, 48, true), "pictures") != nullptr);
    CHECK(std::strstr(c.decline(e, 0, 10000, 0, -1, 48, false, true), "DFlash2") != nullptr);
    CHECK(std::strstr(c.decline(e, 0, 100, 0, -1, 48, false, false, &routine), "shorter") != nullptr && routine);
    c.min_prompt = 10;
    CHECK(std::strstr(c.decline(e, 0, 2100, 0, -1, 48, false, false, &routine), "suffix") != nullptr && routine);
    CHECK(c.decline(e, 0, 2200, 0, -1, 48) == nullptr);
    CHECK(c.decline(e, 0, 2200, 0, -1, 48, false, false, nullptr, true) == ar::kKvaShapeReason);
    c.any_model = true;
    CHECK(c.decline(e, 0, 2200, 0, -1, 48, false, false, nullptr, true) == nullptr);
    c.draft_floor = true;
    CHECK(c.wants_cell_floor(e, true) && !c.wants_cell_floor(e, false));
    e.blocked = "x";
    CHECK(!c.wants_cell_floor(e, true));
    c.on = false;
    e.blocked.clear();
    CHECK(!c.wants_cell_floor(e, true));

    // VMM range mapper
    using Run = std::pair<int64_t, int64_t>;
    {
        std::vector<bool> mapped(8, false);
        mapped[3] = true;
        std::vector<Run> runs;
        int next_handle = 1;
        std::vector<int64_t> mapped_calls;
        const bool ok = am::vmm_map_range(
            0, 8, 8, [] { return am::VmmChunkHandle{0}; }, [&](int64_t i) { return (bool) mapped[(size_t) i]; },
            [&](int64_t i, am::VmmChunkHandle) { mapped_calls.push_back(i); mapped[(size_t) i] = true; return true; },
            [&](int64_t a, int64_t b) { runs.emplace_back(a, b); return true; },
            [&] { return (am::VmmChunkHandle) next_handle++; }, [](am::VmmChunkHandle) {});
        CHECK(ok);
        CHECK(runs.size() == 2 && runs[0] == Run(0, 3) && runs[1] == Run(4, 8));
        CHECK(mapped_calls.size() == 7 && next_handle == 8);
    }
    {   // spare handles are taken before new chunks
        int taken = 0, created = 0;
        std::vector<Run> runs;
        const bool ok = am::vmm_map_range(
            0, 3, 3, [&] { return taken < 2 ? (am::VmmChunkHandle) (100 + taken++) : am::VmmChunkHandle{0}; }, [](int64_t) { return false; },
            [](int64_t, am::VmmChunkHandle) { return true; }, [&](int64_t a, int64_t b) { runs.emplace_back(a, b); return true; },
            [&] { ++created; return (am::VmmChunkHandle) 7; }, [](am::VmmChunkHandle) {});
        CHECK(ok && taken == 2 && created == 1 && runs.size() == 1 && runs[0] == Run(0, 3));
    }
    {   // a map failure frees the chunk and commits the run so far
        std::vector<Run> runs;
        int freed = 0;
        const bool ok = am::vmm_map_range(
            0, 5, 5, [] { return am::VmmChunkHandle{0}; }, [](int64_t) { return false; },
            [](int64_t i, am::VmmChunkHandle) { return i < 2; }, [&](int64_t a, int64_t b) { runs.emplace_back(a, b); return true; },
            [] { return (am::VmmChunkHandle) 9; }, [&](am::VmmChunkHandle h) { freed += (h == 9); });
        CHECK(!ok && freed == 1 && runs.size() == 1 && runs[0] == Run(0, 2));
    }
    {   // a chunk that cannot be created
        const bool ok = am::vmm_map_range(
            0, 5, 5, [] { return am::VmmChunkHandle{0}; }, [](int64_t) { return false; }, [](int64_t, am::VmmChunkHandle) { return true; },
            [](int64_t, int64_t) { return true; }, [] { return am::VmmChunkHandle{0}; }, [](am::VmmChunkHandle) {});
        CHECK(!ok);
    }
    {   // the range is clamped to [0, chunks); empty ranges succeed; a failed commit fails the call
        int calls = 0;
        const bool ok = am::vmm_map_range(
            -5, 100, 2, [] { return am::VmmChunkHandle{0}; }, [](int64_t) { return false; }, [&](int64_t, am::VmmChunkHandle) { ++calls; return true; },
            [](int64_t, int64_t) { return false; }, [] { return (am::VmmChunkHandle) 1; }, [](am::VmmChunkHandle) {});
        CHECK(!ok && calls == 2);
        CHECK(am::vmm_map_range(
            5, 3, 8, [] { return am::VmmChunkHandle{0}; }, [](int64_t) { return false; }, [](int64_t, am::VmmChunkHandle) { return true; },
            [](int64_t, int64_t) { return false; }, [] { return (am::VmmChunkHandle) 1; }, [](am::VmmChunkHandle) {}));
        CHECK(am::vmm_map_range(
            0, 4, 4, [] { return am::VmmChunkHandle{0}; }, [](int64_t) { return true; }, [](int64_t, am::VmmChunkHandle) { return false; },
            [](int64_t, int64_t) { return false; }, [] { return (am::VmmChunkHandle) 1; }, [](am::VmmChunkHandle) {}));   // all mapped already
    }
}

static void test_verify_helpers() {
    int called = 0;
    int next = 5;
    ar::verify_forward_next(&next, [&](int& n) { called += n; });
    CHECK(called == 5);
    int* none = nullptr;
    ar::verify_forward_next(none, [&](int&) { called = -1; });
    CHECK(called == 5);
    std::vector<int> slots(3, 0);
    ar::verify_assign_slot(slots, 1, 9);
    CHECK(slots[1] == 9);
    ar::verify_assign_slot(slots, -1, 7);
    ar::verify_assign_slot(slots, 3, 7);
    CHECK(slots[0] == 0 && slots[2] == 0);
    CHECK(ar::verify_mask_bit(0x5u, 0) && !ar::verify_mask_bit(0x5u, 1) && ar::verify_mask_bit(0x5u, 2));
    CHECK(ar::verify_mask_bit(0x80000000u, 31) && !ar::verify_mask_bit(0xFFFFFFFFu, 32) && !ar::verify_mask_bit(0xFFFFFFFFu, -1));
    const int rows[3] = {4, 5, 6};
    CHECK((ar::verify_batch_key(rows, 3, 100) == std::vector<int>{100, 4, 5, 6}));
    CHECK((ar::verify_batch_key(rows, 0, 7) == std::vector<int>{7}));
}

// ===================================================================================================================
// Group E: host / spec / kernel iface helpers (what the thin include/strata headers forward to)
// ===================================================================================================================
static void test_iface_helpers() {
    // draft_kv_plan
    CHECK(ar::draft_kv_split_env_on(nullptr));
    CHECK(!ar::draft_kv_split_env_on("0"));
    CHECK(ar::draft_kv_split_env_on("1"));
    CHECK(ar::draft_kv_split_env_on(""));
    CHECK(ar::draft_kv_split_env_on("abc"));
    CHECK(ar::draft_kv_split_env_on("7"));
    CHECK(ar::draft_kv_split_env_on("-1"));
    CHECK(!ar::draft_kv_split_env_on("00"));
    CHECK(!ar::draft_kv_split_env_on("0x"));
    CHECK(ar::draft_kv_split_env_on("x0"));
    for (int mask = 0; mask < 16; ++mask) {
        const bool use_mtp = mask & 1, multi = mask & 2, env = mask & 4, native = mask & 8;
        const ar::DraftKvPlan p = ar::draft_kv_plan(use_mtp, multi, env, native);
        const bool want = use_mtp && (!multi || (env && native));
        CHECK(p.try_batched == want);
        CHECK((p.why != nullptr) == (use_mtp && multi && env && !native));
    }
    CHECK(std::strstr(ar::draft_kv_plan(true, true, true, false).why, "not --native") != nullptr);

    // share memory verdict
    std::string why;
    const uint64_t G = 1ull << 30;
    CHECK(ar::share_memory_arm(ar::kShareUnknownBytes, 2 * G, 100 * G, why) && why.empty());
    CHECK(ar::share_memory_arm(16 * G, 1 * G, 0, why) && why.empty());
    CHECK(!ar::share_memory_arm(3 * G, 1 * G, 0, why) && why.find("only 3.0 GiB of RAM is free") == 0 && why.find("1.00 GiB") != std::string::npos);
    CHECK(!ar::share_memory_arm(8 * G, 1 * G, 6 * G, why) && why.find("file pages") != std::string::npos && why.find("6.0 GiB") != std::string::npos);
    CHECK(ar::share_memory_arm(8 * G, 1 * G, 4 * G, why));
    CHECK(!ar::share_memory_arm(4 * G - 1, 1 * G, 0, why));
    CHECK(ar::share_memory_arm(4 * G, 1 * G, 0, why));
    CHECK(ar::kShareRamMarginBytes == 3 * G);

    // helper GPU lookups, device registrations, read rate
    struct H { int64_t layer; int32_t expert; bool holds(int64_t l, int32_t e) const { return l == layer && e == expert; } };
    H h1{1, 2}, h2{3, 4};
    std::vector<H*> hs = {&h1, &h2};
    CHECK(ar::any_helper_holds(hs, 3, 4) && ar::any_helper_holds(hs, 1, 2) && !ar::any_helper_holds(hs, 1, 4));
    CHECK(!ar::any_helper_holds(std::vector<H*>{}, 1, 2));
    uint8_t hit[5] = {1, 1, 1, 1, 1};
    ar::zero_hits(hit, 4);
    CHECK(hit[0] == 0 && hit[3] == 0 && hit[4] == 1);
    ar::zero_hits(hit, 0);
    std::vector<std::pair<int, int>> reg = {{0, 1}, {2, 3}};
    CHECK(ar::device_registered(reg, 2) && !ar::device_registered(reg, 1));
    CHECK(!ar::device_registered(std::vector<std::pair<int, int>>{}, 0));
    CHECK(ar::read_gib_per_second(1ull << 30, 0.0, 4) == 0.0);
    CHECK(ar::read_gib_per_second(1ull << 30, 1.0, 0) == 0.0);
    CHECK(ar::read_gib_per_second(1ull << 30, -1.0, 4) == 0.0);
    CHECK_NEAR(ar::read_gib_per_second(1ull << 30, 4.0, 4), 1.0, 1e-12);
    CHECK_NEAR(ar::read_gib_per_second(2ull << 30, 2.0, 1), 1.0, 1e-12);

    // KV format pick: hybrid, then Q4, then INT8, else F16
    CHECK(ar::kv_format_pick(true, true, true, 3, 2, 1, 0) == 3);
    CHECK(ar::kv_format_pick(false, true, true, 3, 2, 1, 0) == 2);
    CHECK(ar::kv_format_pick(false, false, true, 3, 2, 1, 0) == 1);
    CHECK(ar::kv_format_pick(false, false, false, 3, 2, 1, 0) == 0);
    CHECK(ar::kv_format_pick(true, false, false, 3, 2, 1, 0) == 3);

    // join guard, device guard, hook call
    std::thread t([] {});
    ar::join_if_joinable(t);
    CHECK(!t.joinable());
    ar::join_if_joinable(t);   // second call: nothing to join
    int dev = -5;
    ar::apply_if_device(3, [&](int d) { dev = d; });
    CHECK(dev == 3);
    ar::apply_if_device(-1, [&](int) { dev = 99; });
    CHECK(dev == 3);
    ar::apply_if_device(0, [&](int d) { dev = d; });
    CHECK(dev == 0);
    int hook_arg = 0;
    using Fn = void (*)(int*);
    Fn fn = [](int* p) { *p = 42; };
    ar::call_if_set(fn, &hook_arg);
    CHECK(hook_arg == 42);
    Fn nofn = nullptr;
    hook_arg = 1;
    ar::call_if_set(nofn, &hook_arg);
    CHECK(hook_arg == 1);

    // coupled ring base: the last h tokens of (tail, next), -1 padded in front
    const int32_t tail[3] = {10, 11, 12};
    int32_t ring[6];
    std::fill(ring, ring + 6, 77);
    ar::coupled_hist_base_fill(tail, 3, 13, 6, ring);
    CHECK(ring[0] == -1 && ring[1] == -1 && ring[2] == 10 && ring[3] == 11 && ring[4] == 12 && ring[5] == 13);
    ar::coupled_hist_base_fill(tail, 3, 13, 2, ring);
    CHECK(ring[0] == 12 && ring[1] == 13);
    std::fill(ring, ring + 6, 77);
    ar::coupled_hist_base_fill(tail, 3, 13, 0, ring);
    CHECK(ring[0] == 77);
    ar::coupled_hist_base_fill(tail, 0, 5, 3, ring);
    CHECK(ring[0] == -1 && ring[1] == -1 && ring[2] == 5);

    // spec helper: window mask
    CHECK(as::window_mask(false, 8, [](int) { return true; }) == 0u);
    CHECK(as::window_mask(true, 8, [](int t) { return t == 1 || t == 4; }) == ((1u << 1) | (1u << 4)));
    CHECK(as::window_mask(true, 3, [](int) { return true; }) == ((1u << 1) | (1u << 2) | (1u << 3)));
    CHECK(as::window_mask(true, 0, [](int) { return true; }) == 0u);
    CHECK(as::window_mask(true, 8, [](int) { return false; }) == 0u);
    std::string wserr;
    const as::WindowSet ws = as::WindowSet::parse("2,5", wserr);
    CHECK(as::window_mask(ws.on(), as::WindowSet::kMax, [&](int t) { return ws.has(t); }) == ((1u << 1) | (1u << 2) | (1u << 5)));

    // kernel helpers: penalty rows
    const int32_t tl[3] = {1, 2, 3};
    const int32_t win[3] = {4, 5, 6};
    int32_t rows[3 * 4];
    ak::penalty_rows(tl, 3, win, 3, 4, rows);
    CHECK(rows[0] == 1 && rows[1] == 2 && rows[2] == 3 && rows[3] == 4);        // row 0: tail + window[0]
    CHECK(rows[4] == 2 && rows[5] == 3 && rows[6] == 4 && rows[7] == 5);        // row 1
    CHECK(rows[8] == 3 && rows[9] == 4 && rows[10] == 5 && rows[11] == 6);      // row 2
    int32_t wide[2 * 6];
    ak::penalty_rows(tl, 3, win, 2, 6, wide);
    CHECK(wide[0] == -1 && wide[1] == -1 && wide[2] == 1 && wide[5] == 4);
    CHECK(wide[6] == -1 && wide[7] == 1 && wide[8] == 2 && wide[11] == 5);
    int32_t empty_tail[2 * 3];
    ak::penalty_rows(nullptr, 0, win, 2, 3, empty_tail);
    CHECK(empty_tail[0] == -1 && empty_tail[1] == -1 && empty_tail[2] == 4 && empty_tail[3] == -1 && empty_tail[4] == 4 && empty_tail[5] == 5);
    // swiglu clamp
    float g = 10.0f, u = -9.0f;
    ak::swiglu_clamp(g, u, 0.0f);
    CHECK(g == 10.0f && u == -9.0f);
    ak::swiglu_clamp(g, u, -1.0f);
    CHECK(g == 10.0f && u == -9.0f);
    ak::swiglu_clamp(g, u, 7.0f);
    CHECK(g == 7.0f && u == -7.0f);
    g = 3.0f; u = 5.0f;
    ak::swiglu_clamp(g, u, 7.0f);
    CHECK(g == 3.0f && u == 5.0f);
    g = -50.0f; u = 50.0f;
    ak::swiglu_clamp(g, u, 7.0f);
    CHECK(g == -50.0f && u == 7.0f);      // the gate is cut above only
    CHECK_NEAR(ak::swiglu_host(1.0f, 2.0f, 0.0f), 2.0 * (1.0 / (1.0 + std::exp(-1.0))), 1e-6);
    CHECK_NEAR(ak::swiglu_host(100.0f, 100.0f, 2.0f), 2.0 * (2.0 / (1.0 + std::exp(-2.0))), 1e-6);
    CHECK(ak::swiglu_host(0.0f, 5.0f, 0.0f) == 0.0f);
}

#define RUN(f) do { std::fprintf(stderr, "[m22] %s\n", #f); f(); } while (0)

int main() {
    RUN(test_float_bits);
    RUN(test_rope_math);
    RUN(test_abi_types);
    RUN(test_dequant);
    RUN(test_ngram_hash);
    RUN(test_ple_formats);
    RUN(test_ple_table_core);
    RUN(test_gguf_split_and_reader);
    RUN(test_model_spec);
    RUN(test_aux_and_pool_cores);
    RUN(test_window_set);
    RUN(test_conversation_buffer);
    RUN(test_conversation_cache_and_disk);
    RUN(test_exchange_storage);
    RUN(test_kva_and_vmm);
    RUN(test_verify_helpers);
    RUN(test_iface_helpers);
    std::printf("m22_phase22_own_test: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
