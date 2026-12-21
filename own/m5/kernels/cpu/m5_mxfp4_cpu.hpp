// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/m5/kernels/cpu/m5_mxfp4_cpu.hpp - Mistral 5 Nano (NemoChonk) CPU MXFP4 GEMV & latent expert FFN.
//
// Block format (shared with own/ds4/kernels/mxfp4_b70.hpp, GGML_TYPE_MXFP4 = 39):
//   BlockMxfp4 = { uint8_t e; uint8_t qs[16]; }  -> 17 bytes / 32 elements
//   w[j]      = kValuesMxfp4[qs[j] & 0x0F] * e8m0_to_fp32_half(e)   (j = 0..15)
//   w[j + 16] = kValuesMxfp4[qs[j] >>   4] * e8m0_to_fp32_half(e)   (split-half nibble order, NOT interleaved)
//
// ISA isolation:
//   * This header is safe for the generic x86-64-v3 build: it contains scalar + AVX2/FMA code only, NO AVX-512.
//   * AVX-512 code lives strictly in own/m5/kernels/cpu/m5_mxfp4_avx512.cpp (dedicated TU, AVX-512 flags).
//   * Runtime dispatch: CPUID + XCR0 (AVX-512 F/BW/VL/DQ/VBMI) unless ARCHI_FORCE_AVX2=1,
//     ARCHI_CPU_FORCE_ISA=avx2 or ARCHI_FORCE_CPU_ISA=avx2.
//   * The AVX-512 TU defines ARCHI_M5_MXFP4_AVX512_TU before including this header; that hides every inline
//     function body below so no AVX-512-compiled COMDAT copy of an AVX2/scalar function can be selected by the
//     linker for generic callers (ODR-safe on AVX2-only CPUs).
//
// Row length K must be a multiple of 32 (trailing K % 32 elements are ignored, matching mxfp4_gemv_cpu).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "../../../ds4/kernels/mxfp4_b70.hpp"

#if !defined(ARCHI_M5_MXFP4_AVX512_TU)
#  include "../../../runtime/env_b70.hpp"
#  if defined(__x86_64__) || defined(_M_X64)
#    include <immintrin.h>
#    if defined(_MSC_VER)
#      include <intrin.h>
#    elif defined(__GNUC__) || defined(__clang__)
#      include <cpuid.h>
#    endif
#  endif
#endif

namespace archi_own::m5_cpu {

using archi_own::ds4_mxfp4::BlockMxfp4;
using archi_own::ds4_mxfp4::kBlockMxfp4Bytes;
using archi_own::ds4_mxfp4::kQkMxfp4;

/// Default NemoChonk clamped-squared-ReLU clamp scale.
inline constexpr float kM5DefaultClampScale = 16.0f;

// ---- Dedicated AVX-512 TU entry points (own/m5/kernels/cpu/m5_mxfp4_avx512.cpp ONLY) -----------------------------
float m5_mxfp4_dot_f32_avx512(const uint8_t* row, const float* x, uint32_t K) noexcept;

void m5_mxfp4_gemv_rows_avx512(const uint8_t* w, size_t row_bytes, const float* x, float* y,
                               uint32_t r0, uint32_t r1, uint32_t K) noexcept;

void m5_fast_tanh_vec_avx512(const float* in, float* out, uint32_t n) noexcept;
void m5_csrelu_vec_avx512(float* x, uint32_t n, float clamp_scale) noexcept;

void m5_mxfp4_expert_ffn_avx512(const uint8_t* up_w, size_t up_row_bytes, const uint8_t* down_w, size_t down_row_bytes,
                                const float* x_lat, float* hid_buf, float* out_lat, uint32_t D_lat, uint32_t F_exp,
                                float weight, float clamp_scale, bool accumulate) noexcept;

/// Multi-token batched MXFP4 expert FFN (streams up_w and down_w from DDR5 ONCE across M tokens, up to 8-wide tile).
/// `hid_buf` must hold at least `min(M, 8u) * F_exp` floats.
void m5_mxfp4_expert_ffn_batch_avx512(
    const uint8_t* up_w, size_t up_row_bytes, const uint8_t* down_w, size_t down_row_bytes,
    const float* const* x_ptrs, const float* weights, float* const* out_ptrs,
    float* hid_buf, uint32_t M, uint32_t D_lat, uint32_t F_exp,
    float clamp_scale, bool accumulate) noexcept;

#if !defined(ARCHI_M5_MXFP4_AVX512_TU)

/// Clamped squared ReLU: x <= 0 -> 0; else y = c * tanh(x / c); return y * y.
/// A non-positive (or NaN) clamp_scale disables the soft clamp (plain squared ReLU).
inline float m5_clamped_squared_relu(float x, float clamp_scale = kM5DefaultClampScale) noexcept {
    if (!(x > 0.0f)) return 0.0f;  // also maps NaN -> 0
    if (!(clamp_scale > 0.0f)) return x * x;
    const float y = clamp_scale * std::tanh(x / clamp_scale);
    return y * y;
}

#if defined(__AVX2__) && defined(__FMA__)
/// AVX2/FMA 8-wide vectorized tanh approximation (max |err| < 2e-7 vs double std::tanh).
inline __m256 m5_fast_tanh_avx2_reg(__m256 x) noexcept {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 sign = _mm256_and_ps(x, sign_mask);
    const __m256 ax = _mm256_andnot_ps(sign_mask, x);
    const __m256 v_clamp = _mm256_set1_ps(9.5f);
    const __m256 ax_c = _mm256_min_ps(ax, v_clamp);

    const __m256 z = _mm256_add_ps(ax_c, ax_c);
    const __m256 inv_ln2 = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125f);
    const __m256 ln2_lo = _mm256_set1_ps(1.428606765330187e-6f);
    const __m256 kf = _mm256_round_ps(_mm256_mul_ps(z, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256i ki = _mm256_cvtps_epi32(kf);
    const __m256 r = _mm256_fnmadd_ps(kf, ln2_lo, _mm256_fnmadd_ps(kf, ln2_hi, z));
    const __m256 nr = _mm256_xor_ps(r, sign_mask);

    __m256 p = _mm256_set1_ps(1.0f / 720.0f);
    p = _mm256_fmadd_ps(p, nr, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, nr, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, nr, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, nr, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, nr, _mm256_set1_ps(1.0f));
    const __m256 expmr = _mm256_fmadd_ps(p, nr, _mm256_set1_ps(1.0f));

    const __m256i scale_bits = _mm256_slli_epi32(_mm256_sub_epi32(_mm256_set1_epi32(127), ki), 23);
    const __m256 em2x = _mm256_mul_ps(expmr, _mm256_castsi256_ps(scale_bits));
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 t_exp = _mm256_div_ps(_mm256_sub_ps(one, em2x), _mm256_add_ps(one, em2x));

    const __m256 x2 = _mm256_mul_ps(ax_c, ax_c);
    const __m256 num = _mm256_mul_ps(ax_c, _mm256_fmadd_ps(x2, _mm256_add_ps(_mm256_set1_ps(105.0f), x2), _mm256_set1_ps(945.0f)));
    const __m256 den = _mm256_fmadd_ps(x2, _mm256_fmadd_ps(_mm256_set1_ps(15.0f), x2, _mm256_set1_ps(420.0f)), _mm256_set1_ps(945.0f));
    const __m256 t_small = _mm256_div_ps(num, den);

    const __m256 m_small = _mm256_cmp_ps(ax_c, _mm256_set1_ps(0.35f), _CMP_LT_OQ);
    const __m256 m_sat = _mm256_cmp_ps(ax, v_clamp, _CMP_GE_OQ);
    __m256 t = _mm256_blendv_ps(t_exp, t_small, m_small);
    t = _mm256_blendv_ps(t, one, m_sat);
    return _mm256_or_ps(t, sign);
}
#endif

inline void m5_fast_tanh_vec_avx2(const float* in, float* out, uint32_t n) noexcept {
    if (in == nullptr || out == nullptr || n == 0u) return;
    uint32_t i = 0u;
#if defined(__AVX2__) && defined(__FMA__)
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(out + i, m5_fast_tanh_avx2_reg(_mm256_loadu_ps(in + i)));
    }
#endif
    for (; i < n; ++i) out[i] = std::tanh(in[i]);
}

inline void m5_csrelu_vec_avx2(float* x, uint32_t n, float clamp_scale = kM5DefaultClampScale) noexcept {
    if (x == nullptr || n == 0u) return;
    uint32_t i = 0u;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 zero = _mm256_setzero_ps();
    if (!(clamp_scale > 0.0f)) {
        for (; i + 8u <= n; i += 8u) {
            const __m256 v = _mm256_loadu_ps(x + i);
            const __m256 pos = _mm256_cmp_ps(v, zero, _CMP_GT_OQ);
            _mm256_storeu_ps(x + i, _mm256_and_ps(pos, _mm256_mul_ps(v, v)));
        }
    } else {
        const __m256 c_vec = _mm256_set1_ps(clamp_scale);
        const __m256 inv_c = _mm256_set1_ps(1.0f / clamp_scale);
        for (; i + 8u <= n; i += 8u) {
            const __m256 v = _mm256_loadu_ps(x + i);
            const __m256 pos = _mm256_cmp_ps(v, zero, _CMP_GT_OQ);
            if (_mm256_movemask_ps(pos) == 0) {
                _mm256_storeu_ps(x + i, zero);
                continue;
            }
            const __m256 vp = _mm256_and_ps(pos, v);
            const __m256 t = m5_fast_tanh_avx2_reg(_mm256_mul_ps(vp, inv_c));
            const __m256 y = _mm256_mul_ps(c_vec, t);
            _mm256_storeu_ps(x + i, _mm256_and_ps(pos, _mm256_mul_ps(y, y)));
        }
    }
#endif
    for (; i < n; ++i) x[i] = m5_clamped_squared_relu(x[i], clamp_scale);
}

/// Runtime CPUID + XCR0 probe for AVX-512 (F, BW, VL, DQ, VBMI), honoring
/// ARCHI_FORCE_AVX2=1 / ARCHI_CPU_FORCE_ISA=avx2 / ARCHI_FORCE_CPU_ISA=avx2.
inline bool cpu_has_avx512_m5() noexcept {
    {
        const char* f1 = archi::env::get("ARCHI_FORCE_AVX2");
        if (f1 != nullptr && f1[0] == '1') return false;
        const char* f2 = archi::env::get("ARCHI_CPU_FORCE_ISA");
        if (f2 != nullptr && std::strcmp(f2, "avx2") == 0) return false;
        const char* f3 = archi::env::get("ARCHI_FORCE_CPU_ISA");
        if (f3 != nullptr && std::strcmp(f3, "avx2") == 0) return false;
    }
    static const bool hw_has_avx512 = []() noexcept -> bool {
#if defined(__x86_64__) || defined(_M_X64)
        auto cpuid_ex = [](int leaf, int subleaf, uint32_t out[4]) noexcept {
#  if defined(_MSC_VER)
            int r[4]{};
            __cpuidex(r, leaf, subleaf);
            for (int i = 0; i < 4; ++i) out[i] = (uint32_t) r[i];
#  else
            __cpuid_count(leaf, subleaf, out[0], out[1], out[2], out[3]);
#  endif
        };
        uint32_t r0[4]{};
        cpuid_ex(0, 0, r0);
        if (r0[0] < 7u) return false;
        uint32_t r1[4]{};
        cpuid_ex(1, 0, r1);
        if ((r1[2] & (1u << 27)) == 0u) return false;  // OSXSAVE
        uint64_t xcr0 = 0;
#  if defined(_MSC_VER)
        xcr0 = _xgetbv(0);
#  else
        uint32_t lo = 0, hi = 0;
        __asm__ __volatile__("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        xcr0 = ((uint64_t) hi << 32) | lo;
#  endif
        // XMM(1), YMM(2), opmask(5), ZMM_Hi256(6), Hi16_ZMM(7) -> 0xE6
        if ((xcr0 & 0xE6ull) != 0xE6ull) return false;
        uint32_t r7[4]{};
        cpuid_ex(7, 0, r7);
        const bool avx512f = (r7[1] & (1u << 16)) != 0u;
        const bool avx512dq = (r7[1] & (1u << 17)) != 0u;
        const bool avx512bw = (r7[1] & (1u << 30)) != 0u;
        const bool avx512vl = (r7[1] & (1u << 31)) != 0u;
        const bool avx512vbmi = (r7[2] & (1u << 1)) != 0u;
        return avx512f && avx512dq && avx512bw && avx512vl && avx512vbmi;
#else
        return false;
#endif
    }();
    return hw_has_avx512;
}

/// Scalar reference dot: bit-identical to one row of ds4_mxfp4::mxfp4_gemv_cpu (same fmaf order).
inline float m5_mxfp4_dot_f32_scalar(const uint8_t* row, const float* x, uint32_t K) noexcept {
    using archi_own::ds4_mxfp4::e8m0_to_fp32_half;
    using archi_own::ds4_mxfp4::kValuesMxfp4;
    if (row == nullptr || x == nullptr) return 0.0f;
    const uint32_t nb = K / kQkMxfp4;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t) b * kBlockMxfp4Bytes;
        const float d = e8m0_to_fp32_half(blk[0]);
        const uint8_t* qs = blk + 1u;
        const float* xb = x + (size_t) b * kQkMxfp4;
        for (uint32_t j = 0; j < 16u; ++j) {
            const uint8_t p = qs[j];
            const float w0 = (float) kValuesMxfp4[p & 0x0Fu] * d;
            const float w1 = (float) kValuesMxfp4[p >> 4] * d;
            acc = std::fmaf(w0, xb[j], acc);
            acc = std::fmaf(w1, xb[j + 16u], acc);
        }
    }
    return acc;
}

/// AVX2/FMA dot (falls back to scalar when the TU is not compiled with AVX2).
/// Decode: pshufb int8 codebook LUT -> cvtepi8_epi32 -> cvtepi32_ps -> * d (exact: |v| <= 12, d = 2^k) -> FMA.
inline float m5_mxfp4_dot_f32_avx2(const uint8_t* row, const float* x, uint32_t K) noexcept {
#if defined(__AVX2__) && defined(__FMA__)
    using archi_own::ds4_mxfp4::e8m0_to_fp32_half;
    using archi_own::ds4_mxfp4::kValuesMxfp4;
    if (row == nullptr || x == nullptr) return 0.0f;
    const uint32_t nb = K / kQkMxfp4;
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kValuesMxfp4));
    const __m128i m4 = _mm_set1_epi8(0x0F);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t) b * kBlockMxfp4Bytes;
        const __m256 d = _mm256_set1_ps(e8m0_to_fp32_half(blk[0]));
        const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
        const __m128i vlo = _mm_shuffle_epi8(lut, _mm_and_si128(q, m4));                     // elements [0..15]
        const __m128i vhi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q, 4), m4));  // elements [16..31]
        const float* xb = x + (size_t) b * kQkMxfp4;
        const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vlo)), d);
        const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vlo, 8))), d);
        const __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vhi)), d);
        const __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vhi, 8))), d);
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb + 0), acc0);
        acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8), acc1);
        acc2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), acc2);
        acc3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), acc3);
    }
    const __m256 s = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 0x55));
    return _mm_cvtss_f32(s4);
#else
    return m5_mxfp4_dot_f32_scalar(row, x, K);
#endif
}

// ---- Runtime-dispatched entry points --------------------------------------------------------------------------------

inline void m5_fast_tanh_vec(const float* in, float* out, uint32_t n) noexcept {
    if (in == nullptr || out == nullptr || n == 0u) return;
    if (cpu_has_avx512_m5()) {
        m5_fast_tanh_vec_avx512(in, out, n);
        return;
    }
    m5_fast_tanh_vec_avx2(in, out, n);
}

inline void m5_csrelu_vec(float* x, uint32_t n, float clamp_scale = kM5DefaultClampScale) noexcept {
    if (x == nullptr || n == 0u) return;
    if (cpu_has_avx512_m5()) {
        m5_csrelu_vec_avx512(x, n, clamp_scale);
        return;
    }
    m5_csrelu_vec_avx2(x, n, clamp_scale);
}

/// Single-row MXFP4 x FP32 dot product (K elements, K % 32 == 0).
inline float m5_mxfp4_dot_f32(const uint8_t* row, const float* x, uint32_t K) noexcept {
    if (row == nullptr || x == nullptr || K < kQkMxfp4) return 0.0f;
    if (cpu_has_avx512_m5()) return m5_mxfp4_dot_f32_avx512(row, x, K);
    return m5_mxfp4_dot_f32_avx2(row, x, K);
}

/// y[r] = dot(w[r], x) for r in [r0, r1). Row r starts at w + r * row_bytes; y is indexed absolutely.
inline void m5_mxfp4_gemv_rows(const uint8_t* w, size_t row_bytes, const float* x, float* y,
                               uint32_t r0, uint32_t r1, uint32_t K) noexcept {
    if (w == nullptr || x == nullptr || y == nullptr || r0 >= r1) return;
    if (row_bytes < ds4_mxfp4::mxfp4_row_bytes(K)) return;  // row stride would overlap the next row
    if (cpu_has_avx512_m5()) {
        m5_mxfp4_gemv_rows_avx512(w, row_bytes, x, y, r0, r1, K);
        return;
    }
    for (uint32_t r = r0; r < r1; ++r) {
        y[r] = m5_mxfp4_dot_f32_avx2(w + (size_t) r * row_bytes, x, K);
    }
}

/// NemoChonk latent routed expert:
///   hid_buf[f] = m5_clamped_squared_relu(dot(up_w[f], x_lat), clamp_scale)             f = 0..F_exp-1 (K = D_lat)
///   out_lat[d] = (accumulate ? out_lat[d] : 0) + weight * dot(down_w[d], hid_buf)      d = 0..D_lat-1 (K = F_exp)
/// hid_buf is caller-provided scratch of F_exp floats. D_lat and F_exp must be multiples of 32.
inline void m5_mxfp4_expert_ffn(const uint8_t* up_w, size_t up_row_bytes, const uint8_t* down_w, size_t down_row_bytes,
                                const float* x_lat, float* hid_buf, float* out_lat, uint32_t D_lat, uint32_t F_exp,
                                float weight, float clamp_scale = kM5DefaultClampScale,
                                bool accumulate = true) noexcept {
    if (up_w == nullptr || down_w == nullptr || x_lat == nullptr || hid_buf == nullptr || out_lat == nullptr) return;
    if (D_lat == 0u || F_exp == 0u) return;
    if (up_row_bytes < ds4_mxfp4::mxfp4_row_bytes(D_lat) || down_row_bytes < ds4_mxfp4::mxfp4_row_bytes(F_exp)) return;
    if (cpu_has_avx512_m5()) {
        m5_mxfp4_expert_ffn_avx512(up_w, up_row_bytes, down_w, down_row_bytes, x_lat, hid_buf, out_lat, D_lat, F_exp,
                                   weight, clamp_scale, accumulate);
        return;
    }
    for (uint32_t f = 0; f < F_exp; ++f) {
        hid_buf[f] = m5_mxfp4_dot_f32_avx2(up_w + (size_t) f * up_row_bytes, x_lat, D_lat);
    }
    m5_csrelu_vec_avx2(hid_buf, F_exp, clamp_scale);
    for (uint32_t d = 0; d < D_lat; ++d) {
        const float v = weight * m5_mxfp4_dot_f32_avx2(down_w + (size_t) d * down_row_bytes, hid_buf, F_exp);
        out_lat[d] = accumulate ? (out_lat[d] + v) : v;
    }
}

/// AVX2/FMA 1-row x BM-token dot (BM in 1..4): decodes each MXFP4 block once and broadcasts across BM tokens.
template <uint32_t BM>
inline void m5_mxfp4_dot_batch_avx2(const uint8_t* row, const float* const* x_ptrs, uint32_t K, float out[BM]) noexcept {
#if defined(__AVX2__) && defined(__FMA__)
    using archi_own::ds4_mxfp4::e8m0_to_fp32_half;
    using archi_own::ds4_mxfp4::kValuesMxfp4;
    const uint32_t nb = K / kQkMxfp4;
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kValuesMxfp4));
    const __m128i m4 = _mm_set1_epi8(0x0F);
    __m256 a0[BM], a1[BM];
    for (uint32_t m = 0; m < BM; ++m) {
        a0[m] = _mm256_setzero_ps();
        a1[m] = _mm256_setzero_ps();
    }
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t) b * kBlockMxfp4Bytes;
        const __m256 d = _mm256_set1_ps(e8m0_to_fp32_half(blk[0]));
        const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
        const __m128i vlo = _mm_shuffle_epi8(lut, _mm_and_si128(q, m4));
        const __m128i vhi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q, 4), m4));
        const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vlo)), d);
        const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vlo, 8))), d);
        const __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vhi)), d);
        const __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vhi, 8))), d);
        const size_t xoff = (size_t) b * kQkMxfp4;
        for (uint32_t m = 0; m < BM; ++m) {
            const float* xb = x_ptrs[m] + xoff;
            a0[m] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb + 0), a0[m]);
            a1[m] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8), a1[m]);
            a0[m] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), a0[m]);
            a1[m] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), a1[m]);
        }
    }
    for (uint32_t m = 0; m < BM; ++m) {
        const __m256 s = _mm256_add_ps(a0[m], a1[m]);
        __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
        s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 0x55));
        out[m] = _mm_cvtss_f32(s4);
    }
#else
    for (uint32_t m = 0; m < BM; ++m) out[m] = m5_mxfp4_dot_f32_scalar(row, x_ptrs[m], K);
#endif
}

inline void m5_mxfp4_expert_ffn_batch_avx2(
    const uint8_t* up_w, size_t up_row_bytes, const uint8_t* down_w, size_t down_row_bytes,
    const float* const* x_ptrs, const float* weights, float* const* out_ptrs,
    float* hid_buf, uint32_t M, uint32_t D_lat, uint32_t F_exp,
    float clamp_scale, bool accumulate) noexcept {
    constexpr uint32_t kTile = 4u;
    for (uint32_t m0 = 0; m0 < M; m0 += kTile) {
        const uint32_t bm = (M - m0 >= kTile) ? kTile : (M - m0);
        const float* xp[kTile]{};
        const float* hp[kTile]{};
        for (uint32_t i = 0; i < bm; ++i) {
            xp[i] = x_ptrs[m0 + i];
            hp[i] = hid_buf + (size_t) i * F_exp;
        }
        auto run_tile = [&](auto tag) {
            constexpr uint32_t B = decltype(tag)::value;
            for (uint32_t f = 0; f < F_exp; ++f) {
                float o[B];
                m5_mxfp4_dot_batch_avx2<B>(up_w + (size_t) f * up_row_bytes, xp, D_lat, o);
                for (uint32_t i = 0; i < B; ++i) {
                    hid_buf[(size_t) i * F_exp + f] = o[i];
                }
            }
            for (uint32_t i = 0; i < B; ++i) {
                m5_csrelu_vec_avx2(hid_buf + (size_t) i * F_exp, F_exp, clamp_scale);
            }
            for (uint32_t d = 0; d < D_lat; ++d) {
                float o[B];
                m5_mxfp4_dot_batch_avx2<B>(down_w + (size_t) d * down_row_bytes, hp, F_exp, o);
                for (uint32_t i = 0; i < B; ++i) {
                    const float v = weights[m0 + i] * o[i];
                    float& dst = out_ptrs[m0 + i][d];
                    dst = accumulate ? (dst + v) : v;
                }
            }
        };
        if (bm == 4u) run_tile(std::integral_constant<uint32_t, 4u>{});
        else if (bm == 3u) run_tile(std::integral_constant<uint32_t, 3u>{});
        else if (bm == 2u) run_tile(std::integral_constant<uint32_t, 2u>{});
        else run_tile(std::integral_constant<uint32_t, 1u>{});
    }
}

/// Runtime-dispatched multi-token batched expert FFN (AVX-512 8-wide tile or AVX2 4-wide tile).
/// `hid_buf` must hold at least `min(M, 8u) * F_exp` floats.
inline void m5_mxfp4_expert_ffn_batch(
    const uint8_t* up_w, size_t up_row_bytes, const uint8_t* down_w, size_t down_row_bytes,
    const float* const* x_ptrs, const float* weights, float* const* out_ptrs,
    float* hid_buf, uint32_t M, uint32_t D_lat, uint32_t F_exp,
    float clamp_scale = kM5DefaultClampScale, bool accumulate = true) noexcept {
    if (up_w == nullptr || down_w == nullptr || x_ptrs == nullptr || weights == nullptr ||
        out_ptrs == nullptr || hid_buf == nullptr || M == 0u || D_lat == 0u || F_exp == 0u) {
        return;
    }
    if (up_row_bytes < ds4_mxfp4::mxfp4_row_bytes(D_lat) || down_row_bytes < ds4_mxfp4::mxfp4_row_bytes(F_exp)) return;
    if (M == 1u) {
        m5_mxfp4_expert_ffn(up_w, up_row_bytes, down_w, down_row_bytes,
                            x_ptrs[0], hid_buf, out_ptrs[0], D_lat, F_exp, weights[0], clamp_scale, accumulate);
        return;
    }
    if (cpu_has_avx512_m5()) {
        m5_mxfp4_expert_ffn_batch_avx512(up_w, up_row_bytes, down_w, down_row_bytes,
                                         x_ptrs, weights, out_ptrs, hid_buf, M, D_lat, F_exp, clamp_scale, accumulate);
        return;
    }
    m5_mxfp4_expert_ffn_batch_avx2(up_w, up_row_bytes, down_w, down_row_bytes,
                                   x_ptrs, weights, out_ptrs, hid_buf, M, D_lat, F_exp, clamp_scale, accumulate);
}

#endif  // !ARCHI_M5_MXFP4_AVX512_TU

}  // namespace archi_own::m5_cpu
