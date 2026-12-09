// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/cpu/q2_expert_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/cpu/q2_expert_b70.hpp - Phase 17 Wave 1 Track C1: the Q2_0 CPU expert kernels (AVX-512 ZMM, the 256-bit
// YMM variant, the oracle Q8_0 contract and the scalar oracle), as a pure-MIT header.
//
// Include this only from a translation unit compiled for AVX-512 (F, BW, VL, DQ, VNNI, VBMI, F16C, FMA).  Everything
// internal lives in own::cpu::q2x512 so that no inline function of it can share a symbol with the AVX2-only kernels
// (q2_avx2_b70.hpp) - the ODR hazard #795 is about.  The activation / scratch types are template parameters
// (`AQ`, `WS`), so this header does not depend on any strata type: AQ must have
//     int8_t q[kH]; float scale[kMAXC]; int32_t sum[kMAXC]; float hx[kMAXC]; int nchunks;
// (aligned to 64 for q), WS the members `a1`, `a2`, `ff` (single) / `a2[]`, `ff[][kFF]`, `single` (multi).
// The oracle-Q8_0 switch (a process flag in the engine) is passed in as `oracle`.
//
// Bit contract: every summation order, rounding and fp16 conversion is that of the pre-existing kernels; the legacy
// copy is kept in tests/legacy_cpu/m17_cpu_legacy_expert.cpp for a build-and-compare job.
#pragma once

#include <immintrin.h>
#include "../../../runtime/env_b70.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "cpu_common_b70.hpp"

namespace own::cpu {
namespace {
namespace q2x512 {

inline constexpr int H = kH;
inline constexpr int FF = kFF;
inline constexpr int QK = kQK;
inline constexpr int QKA = kQKA;
inline constexpr int SC_GU = kSC_GU;
inline constexpr int SC_D = kSC_D;
inline constexpr int ROW_GU = kROW_GU;
inline constexpr int ROW_D = kROW_D;
inline constexpr std::size_t O_GU_CODES = kO_GU_CODES;
inline constexpr std::size_t O_D_CODES = kO_D_CODES;
inline constexpr std::size_t O_GU_SCALES = kO_GU_SCALES;
inline constexpr std::size_t O_D_SCALES = kO_D_SCALES;

/// fp16 (unaligned little-endian bytes) -> fp32, exact (no F16C: subnormals are the one place they can differ).
inline float h2f(const std::uint8_t* p) {
    std::uint16_t h;
    std::memcpy(&h, p, 2);
    return h2f_strict(h);
}

/// ARCHI_CPU_YMM set: the 256-bit row dot instead of the 512-bit one (read once).
inline bool zmm_enabled() {
    static const bool on = archi::env::get("ARCHI_CPU_YMM") == nullptr;
    return on;
}

// The x86 Q8_0 quantization sequence of the pinned oracle contract (FP16-rounded scale, nearest-even codes).
template <class AQ>
inline void quantize_oracle_q8_0(const float* x, int n, AQ& a) {
    a.nchunks = n / QKA;
    for (int chunk = 0; chunk < a.nchunks; ++chunk) {
        const float* xb = x + chunk * QKA;
        __m256 v0 = _mm256_loadu_ps(xb);
        __m256 v1 = _mm256_loadu_ps(xb + 8);
        __m256 v2 = _mm256_loadu_ps(xb + 16);
        __m256 v3 = _mm256_loadu_ps(xb + 24);
        const __m256 sign = _mm256_set1_ps(-0.0f);
        __m256 maximum = _mm256_andnot_ps(sign, v0);
        maximum = _mm256_max_ps(maximum, _mm256_andnot_ps(sign, v1));
        maximum = _mm256_max_ps(maximum, _mm256_andnot_ps(sign, v2));
        maximum = _mm256_max_ps(maximum, _mm256_andnot_ps(sign, v3));
        __m128 max4 = _mm_max_ps(_mm256_extractf128_ps(maximum, 1), _mm256_castps256_ps128(maximum));
        max4 = _mm_max_ps(max4, _mm_movehl_ps(max4, max4));
        max4 = _mm_max_ss(max4, _mm_movehdup_ps(max4));
        const float amax = _mm_cvtss_f32(max4);
        const float d = amax / 127.0f;
        const std::uint16_t half_d = static_cast<std::uint16_t>(_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(d), 0)));
        const __m256 inverse = _mm256_set1_ps(amax != 0.0f ? 127.0f / amax : 0.0f);
        v0 = _mm256_round_ps(_mm256_mul_ps(v0, inverse), _MM_FROUND_TO_NEAREST_INT);
        v1 = _mm256_round_ps(_mm256_mul_ps(v1, inverse), _MM_FROUND_TO_NEAREST_INT);
        v2 = _mm256_round_ps(_mm256_mul_ps(v2, inverse), _MM_FROUND_TO_NEAREST_INT);
        v3 = _mm256_round_ps(_mm256_mul_ps(v3, inverse), _MM_FROUND_TO_NEAREST_INT);
        __m256i i0 = _mm256_packs_epi32(_mm256_cvtps_epi32(v0), _mm256_cvtps_epi32(v1));
        const __m256i i2 = _mm256_packs_epi32(_mm256_cvtps_epi32(v2), _mm256_cvtps_epi32(v3));
        i0 = _mm256_packs_epi16(i0, i2);
        i0 = _mm256_permutevar8x32_epi32(i0, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        std::int8_t* q = a.q + chunk * QKA;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q), i0);
        std::int32_t sum = 0;
        for (int j = 0; j < QKA; ++j) sum += q[j];
        a.scale[chunk] = h2f_strict(half_d);
        a.sum[chunk] = sum;
        a.hx[chunk] = a.scale[chunk] * float(sum);
    }
}

/// 2-bit unpack via VPMULTISHIFTQB (argument order is (control, data): determined empirically).
/// 32 codes of ONE activation chunk (4 qword lanes).
inline __m256i unpack_q2_0(const std::uint8_t* codes) {
    const __m128i packed = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes));
    const __m256i lanes = _mm256_cvtepu16_epi64(packed);
    const __m256i ctrl = _mm256_set1_epi64x(static_cast<long long>(0x0E0C0A0806040200ULL));
    return _mm256_and_si256(_mm256_multishift_epi64_epi8(ctrl, lanes), _mm256_set1_epi8(3));
}

inline __m256i block_dot(const std::uint8_t* codes, const std::int8_t* xq) {
    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), unpack_q2_0(codes),
                               _mm256_load_si256(reinterpret_cast<const __m256i*>(xq)));
}

inline float hsum_ps(__m256 v) {
    const __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    return _mm_cvtss_f32(_mm_hadd_ps(_mm_hadd_ps(s, s), s));
}

// ---- the row dot in 512-bit lanes: one unpack, one VNNI dot, one convert, one FMA per 64-weight block ----
inline __m512i unpack64_q2_0(const std::uint8_t* codes) {
    const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes));
    const __m512i lanes = _mm512_cvtepu16_epi64(packed);
    const __m512i ctrl = _mm512_set1_epi64(static_cast<long long>(0x0E0C0A0806040200ULL));
    return _mm512_and_si512(_mm512_multishift_epi64_epi8(ctrl, lanes), _mm512_set1_epi8(3));
}

// For blocks [b0, b0+nb) (nb <= 8): p[2i+h] = d_{b0+i} * xscale[2(b0+i)+h], dd[2i+h] = d_{b0+i}.
template <class AQ>
inline void scales8(const std::uint8_t* wscales, const AQ& a, int b0, int nb, __m512& p, __m512& dd) {
    const __mmask8 m8 = nb >= 8 ? static_cast<__mmask8>(0xFF) : static_cast<__mmask8>((1u << nb) - 1u);
    const __m128i h = _mm_maskz_loadu_epi16(m8, wscales + 2 * b0);
    const __m512 d8 = _mm512_castps256_ps512(_mm256_cvtph_ps(h));
    const __m512i dup = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    dd = _mm512_permutexvar_ps(dup, d8);
    const __mmask16 m16 = nb >= 8 ? static_cast<__mmask16>(0xFFFF) : static_cast<__mmask16>((1u << (2 * nb)) - 1u);
    dd = _mm512_maskz_mov_ps(m16, dd);
    p = _mm512_mul_ps(dd, _mm512_maskz_loadu_ps(m16, a.scale + 2 * b0));
}

template <class AQ>
inline float row_dot_z(const std::uint8_t* codes, const std::uint8_t* scales, const AQ& a, int nblocks) {
    __m512 acc = _mm512_setzero_ps(), corr = _mm512_setzero_ps();
    const __m512i base = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    for (int b0 = 0; b0 < nblocks; b0 += 8) {
        const int nb = nblocks - b0 < 8 ? nblocks - b0 : 8;
        __m512 p, dd;
        scales8(scales, a, b0, nb, p, dd);
        const __mmask16 m16 = nb >= 8 ? static_cast<__mmask16>(0xFFFF) : static_cast<__mmask16>((1u << (2 * nb)) - 1u);
        corr = _mm512_fmadd_ps(dd, _mm512_maskz_loadu_ps(m16, a.hx + 2 * b0), corr);
        for (int i = 0; i < nb; ++i) {
            const int b = b0 + i;
            const __m512i dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpack64_q2_0(codes + b * 16),
                                                    _mm512_load_si512(static_cast<const void*>(a.q + b * QK)));
            const __m512 sv = _mm512_permutexvar_ps(_mm512_add_epi32(base, _mm512_set1_epi32(2 * i)), p);
            acc = _mm512_fmadd_ps(sv, _mm512_cvtepi32_ps(dot), acc);
        }
    }
    return _mm512_reduce_add_ps(acc) - _mm512_reduce_add_ps(corr);
}

template <int NT, class AQ>
inline void row_dot_multi_z(const std::uint8_t* codes, const std::uint8_t* scales, const AQ* const* a, int nblocks,
                            float* res) {
    __m512 acc[NT], corr[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm512_setzero_ps(); corr[t] = _mm512_setzero_ps(); }
    const __m512i base = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    for (int b0 = 0; b0 < nblocks; b0 += 8) {
        const int nb = nblocks - b0 < 8 ? nblocks - b0 : 8;
        const __mmask16 m16 = nb >= 8 ? static_cast<__mmask16>(0xFFFF) : static_cast<__mmask16>((1u << (2 * nb)) - 1u);
        __m512 p[NT];
        for (int t = 0; t < NT; ++t) {
            __m512 dd;
            scales8(scales, *a[t], b0, nb, p[t], dd);
            corr[t] = _mm512_fmadd_ps(dd, _mm512_maskz_loadu_ps(m16, a[t]->hx + 2 * b0), corr[t]);
        }
        for (int i = 0; i < nb; ++i) {
            const int b = b0 + i;
            const __m512i w = unpack64_q2_0(codes + b * 16);
            const __m512i idx = _mm512_add_epi32(base, _mm512_set1_epi32(2 * i));
            for (int t = 0; t < NT; ++t) {
                const __m512i dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w,
                                                        _mm512_load_si512(static_cast<const void*>(a[t]->q + b * QK)));
                acc[t] = _mm512_fmadd_ps(_mm512_permutexvar_ps(idx, p[t]), _mm512_cvtepi32_ps(dot), acc[t]);
            }
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = _mm512_reduce_add_ps(acc[t]) - _mm512_reduce_add_ps(corr[t]);
}

/// One weight row against a quantized activation:  sum_j (c_j - 1) d_w xhat_j d_x == d_w (d_x sum(c xhat) - d_x sum(xhat)),
/// split per 32-chunk (d_x changes at the chunk boundary, d_w does not).  The accumulator stays a float vector for the
/// whole row and is reduced once at the end.
template <class AQ>
inline float row_dot(const std::uint8_t* codes, const std::uint8_t* scales, const AQ& a, int nblocks) {
    if (zmm_enabled()) return row_dot_z(codes, scales, a, nblocks);
    __m256 acc = _mm256_setzero_ps();
    // The -sum(xhat) term is a SCALAR: broadcast into 8 lanes and hsum'd it would apply eight times per block.
    float corr = 0.f;
    for (int b = 0; b < nblocks; ++b) {
        const float d = h2f(scales + 2 * b);
        const __m256 slo = _mm256_cvtepi32_ps(block_dot(codes + b * 16, a.q + b * QK));
        const __m256 shi = _mm256_cvtepi32_ps(block_dot(codes + b * 16 + 8, a.q + b * QK + QKA));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d * a.scale[2 * b]), slo, acc);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d * a.scale[2 * b + 1]), shi, acc);
        corr += d * (a.hx[2 * b] + a.hx[2 * b + 1]);
    }
    return hsum_ps(acc) - corr;
}

// Oracle contract: integer partial sums are exact; remove the Q2_0 code offset BEFORE conversion to float, then the
// pinned generic CPU dot's two-chunk / per-64-block reduction.
inline int chunk_dot_oracle(const std::uint8_t* codes, const std::int8_t* q, int sum) {
    const __m256i lanes = block_dot(codes, q);
    const __m128i halves = _mm_add_epi32(_mm256_castsi256_si128(lanes), _mm256_extracti128_si256(lanes, 1));
    const __m128i pairs = _mm_hadd_epi32(halves, halves);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(pairs, pairs)) - sum;
}

template <class AQ>
inline float row_dot_oracle(const std::uint8_t* codes, const std::uint8_t* scales, const AQ& a, int nblocks) {
    float result = 0.0f;
    for (int b = 0; b < nblocks; ++b) {
        float block = 0.0f;
        for (int half = 0; half < 2; ++half) {
            const int chunk = 2 * b + half;
            const int dot = chunk_dot_oracle(codes + b * 16 + half * 8, a.q + chunk * QKA, a.sum[chunk]);
            block += a.scale[chunk] * float(dot);
        }
        result += h2f(scales + 2 * b) * block;
    }
    return result;
}

/// `row_dot` for NT activations at once: each token's accumulator sees exactly the operations `row_dot` applies.
template <int NT, class AQ>
inline void row_dot_multi(const std::uint8_t* codes, const std::uint8_t* scales, const AQ* const* a, int nblocks,
                          float* res) {
    if (zmm_enabled()) { row_dot_multi_z<NT>(codes, scales, a, nblocks, res); return; }
    __m256 acc[NT];
    float corr[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); corr[t] = 0.f; }
    for (int b = 0; b < nblocks; ++b) {
        const float d = h2f(scales + 2 * b);
        const __m256i lo = unpack_q2_0(codes + b * 16);
        const __m256i hi = unpack_q2_0(codes + b * 16 + 8);
        for (int t = 0; t < NT; ++t) {
            const __m256 slo = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(
                _mm256_setzero_si256(), lo, _mm256_load_si256(reinterpret_cast<const __m256i*>(a[t]->q + b * QK))));
            const __m256 shi = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(
                _mm256_setzero_si256(), hi,
                _mm256_load_si256(reinterpret_cast<const __m256i*>(a[t]->q + b * QK + QKA))));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * a[t]->scale[2 * b]), slo, acc[t]);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * a[t]->scale[2 * b + 1]), shi, acc[t]);
            corr[t] += d * (a[t]->hx[2 * b] + a[t]->hx[2 * b + 1]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_ps(acc[t]) - corr[t];
}

}  // namespace q2x512
}

// ======================================= activation quantizer =======================================

/// `x` -> `a` (n a multiple of 32, at most kH).  The legacy contract is bitwise the scalar rule (max |x|, one multiply,
/// +-0.5 away from zero, truncation, clamp to +-127); `oracle` selects the pinned x86 Q8_0 contract instead.
template <class AQ>
inline void act_quant_q8_1(const float* x, int n, AQ& a, bool oracle) {
    using namespace q2x512;
    if (oracle) {
        quantize_oracle_q8_0(x, n, a);
        return;
    }
    a.nchunks = n / QKA;
    const __m512 half = _mm512_set1_ps(0.5f), mhalf = _mm512_set1_ps(-0.5f), zero = _mm512_setzero_ps();
    const __m512i lo = _mm512_set1_epi32(-127), hi = _mm512_set1_epi32(127);
    const __m512 absmask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
    for (int k = 0; k < a.nchunks; ++k) {
        const float* xb = x + k * QKA;
        const __m512 x0 = _mm512_loadu_ps(xb), x1 = _mm512_loadu_ps(xb + 16);
        const float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_and_ps(x0, absmask), _mm512_and_ps(x1, absmask)));
        const float s = amax > 0.f ? amax / 127.f : 0.f;
        const float inv = s > 0.f ? 1.f / s : 0.f;
        const __m512 vinv = _mm512_set1_ps(inv);
        const __m512 t0 = _mm512_mul_ps(x0, vinv), t1 = _mm512_mul_ps(x1, vinv);
        const __m512 r0 = _mm512_add_ps(t0, _mm512_mask_blend_ps(_mm512_cmp_ps_mask(t0, zero, _CMP_GE_OQ), mhalf, half));
        const __m512 r1 = _mm512_add_ps(t1, _mm512_mask_blend_ps(_mm512_cmp_ps_mask(t1, zero, _CMP_GE_OQ), mhalf, half));
        __m512i v0 = _mm512_cvttps_epi32(r0), v1 = _mm512_cvttps_epi32(r1);
        v0 = _mm512_min_epi32(_mm512_max_epi32(v0, lo), hi);
        v1 = _mm512_min_epi32(_mm512_max_epi32(v1, lo), hi);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(a.q + k * QKA), _mm512_cvtepi32_epi8(v0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(a.q + k * QKA + 16), _mm512_cvtepi32_epi8(v1));
        const std::int32_t sum = _mm512_reduce_add_epi32(_mm512_add_epi32(v0, v1));
        a.scale[k] = s;
        a.sum[k] = sum;
        a.hx[k] = s * static_cast<float>(sum);
    }
}

// ======================================= one expert =======================================

namespace {
namespace q2x512 {

template <int NT, class AQ, class WS>
void expert_multi(const std::uint8_t* blob, const AQ* const* a1, float* const* out, WS& ws) {
    float g[NT], u[NT];
    for (int r = 0; r < FF; ++r) {
        row_dot_multi<NT>(blob + O_GU_CODES + static_cast<std::size_t>(2 * r) * ROW_GU,
                          blob + O_GU_SCALES + static_cast<std::size_t>(2 * r) * SC_GU * 2, a1, SC_GU, g);
        row_dot_multi<NT>(blob + O_GU_CODES + static_cast<std::size_t>(2 * r + 1) * ROW_GU,
                          blob + O_GU_SCALES + static_cast<std::size_t>(2 * r + 1) * SC_GU * 2, a1, SC_GU, u);
        for (int t = 0; t < NT; ++t) ws.ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
    const AQ* a2[NT];
    for (int t = 0; t < NT; ++t) {
        act_quant_q8_1(ws.ff[t], FF, ws.a2[t], false);   // expert_multi runs only under the legacy contract
        a2[t] = &ws.a2[t];
    }
    float o[NT];
    for (int r = 0; r < H; ++r) {
        row_dot_multi<NT>(blob + O_D_CODES + static_cast<std::size_t>(r) * ROW_D,
                          blob + O_D_SCALES + static_cast<std::size_t>(r) * SC_D * 2, a2, SC_D, o);
        for (int t = 0; t < NT; ++t) out[t][r] = o[t];
    }
}

template <class AQ, class WS>
void expert_oracle_q8_0(const std::uint8_t* blob, const AQ& a1, float* out, WS& ws) {
    for (int r = 0; r < FF; ++r) {
        const float g = row_dot_oracle(blob + O_GU_CODES + std::size_t(2 * r) * ROW_GU,
                                       blob + O_GU_SCALES + std::size_t(2 * r) * SC_GU * 2, a1, SC_GU);
        const float u = row_dot_oracle(blob + O_GU_CODES + std::size_t(2 * r + 1) * ROW_GU,
                                       blob + O_GU_SCALES + std::size_t(2 * r + 1) * SC_GU * 2, a1, SC_GU);
        ws.ff[r] = (g / (1.f + std::exp(-g))) * u;
    }
    quantize_oracle_q8_0(ws.ff, FF, ws.a2);
    for (int r = 0; r < H; ++r)
        out[r] = row_dot_oracle(blob + O_D_CODES + std::size_t(r) * ROW_D,
                                blob + O_D_SCALES + std::size_t(r) * SC_D * 2, ws.a2, SC_D);
}

template <int NT, class AQ>
void gu_rows_multi(const std::uint8_t* blob, const AQ* const* a1, float* const* ff, int r0, int r1) {
    float g[NT], u[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot_multi<NT>(blob + O_GU_CODES + static_cast<std::size_t>(2 * r) * ROW_GU,
                          blob + O_GU_SCALES + static_cast<std::size_t>(2 * r) * SC_GU * 2, a1, SC_GU, g);
        row_dot_multi<NT>(blob + O_GU_CODES + static_cast<std::size_t>(2 * r + 1) * ROW_GU,
                          blob + O_GU_SCALES + static_cast<std::size_t>(2 * r + 1) * SC_GU * 2, a1, SC_GU, u);
        for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

template <int NT, class AQ>
void down_rows_multi(const std::uint8_t* blob, const AQ* const* a2, float* const* out, int r0, int r1) {
    float o[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot_multi<NT>(blob + O_D_CODES + static_cast<std::size_t>(r) * ROW_D,
                          blob + O_D_SCALES + static_cast<std::size_t>(r) * SC_D * 2, a2, SC_D, o);
        for (int t = 0; t < NT; ++t) out[t][r] = o[t];
    }
}

// Q2_0 rows in the GGUF block layout (fp16 d, then 16 code bytes: 18 bytes per 64 weights).
template <int NT, class AQ>
void q2g_row_multi(const std::uint8_t* row, const AQ* const* a, int nblocks, float* res) {
    __m512 acc[NT], corr[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm512_setzero_ps(); corr[t] = _mm512_setzero_ps(); }
    const __m512i base = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    const __m512i dup = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    for (int b0 = 0; b0 < nblocks; b0 += 8) {
        const int nb = nblocks - b0 < 8 ? nblocks - b0 : 8;
        const __mmask16 m16 = nb >= 8 ? static_cast<__mmask16>(0xFFFF) : static_cast<__mmask16>((1u << (2 * nb)) - 1u);
        alignas(16) std::uint16_t sc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int i = 0; i < nb; ++i) std::memcpy(&sc[i], row + static_cast<std::size_t>(b0 + i) * 18, 2);
        const __m512 d8 = _mm512_castps256_ps512(_mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(sc))));
        const __m512 dd = _mm512_maskz_mov_ps(m16, _mm512_permutexvar_ps(dup, d8));
        __m512 p[NT];
        for (int t = 0; t < NT; ++t) {
            p[t] = _mm512_mul_ps(dd, _mm512_maskz_loadu_ps(m16, a[t]->scale + 2 * b0));
            corr[t] = _mm512_fmadd_ps(dd, _mm512_maskz_loadu_ps(m16, a[t]->hx + 2 * b0), corr[t]);
        }
        for (int i = 0; i < nb; ++i) {
            const int b = b0 + i;
            const __m512i w = unpack64_q2_0(row + static_cast<std::size_t>(b) * 18 + 2);
            const __m512i idx = _mm512_add_epi32(base, _mm512_set1_epi32(2 * i));
            for (int t = 0; t < NT; ++t) {
                const __m512i dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w,
                                                        _mm512_load_si512(static_cast<const void*>(a[t]->q + b * QK)));
                acc[t] = _mm512_fmadd_ps(_mm512_permutexvar_ps(idx, p[t]), _mm512_cvtepi32_ps(dot), acc[t]);
            }
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = _mm512_reduce_add_ps(acc[t]) - _mm512_reduce_add_ps(corr[t]);
}

template <int NT, class AQ>
void q2g_rows(const std::uint8_t* w, std::size_t row_bytes, int nblocks, const AQ* const* a, float* const* out,
                     int r0, int r1) {
    float res[NT];
    for (int r = r0; r < r1; ++r) {
        q2g_row_multi<NT>(w + static_cast<std::size_t>(r) * row_bytes, a, nblocks, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[t];
    }
}

}  // namespace q2x512
}

/// One expert from a quantized activation.  Under `oracle` the pinned Q8_0 contract is used end to end.
template <class AQ, class WS>
inline void s2_expert_vnni_q(const std::uint8_t* blob, const AQ& a1, float* out, WS& ws, bool oracle) {
    using namespace q2x512;
    if (oracle) {
        expert_oracle_q8_0(blob, a1, out, ws);
        return;
    }
    for (int r = 0; r < FF; ++r) {
        const float g = row_dot(blob + O_GU_CODES + static_cast<std::size_t>(2 * r) * ROW_GU,
                                blob + O_GU_SCALES + static_cast<std::size_t>(2 * r) * SC_GU * 2, a1, SC_GU);
        const float u = row_dot(blob + O_GU_CODES + static_cast<std::size_t>(2 * r + 1) * ROW_GU,
                                blob + O_GU_SCALES + static_cast<std::size_t>(2 * r + 1) * SC_GU * 2, a1, SC_GU);
        // SiLU on the GATE, multiplied by up.
        ws.ff[r] = (g / (1.f + std::exp(-g))) * u;
    }
    act_quant_q8_1(ws.ff, FF, ws.a2, false);
    for (int r = 0; r < H; ++r)
        out[r] = row_dot(blob + O_D_CODES + static_cast<std::size_t>(r) * ROW_D,
                         blob + O_D_SCALES + static_cast<std::size_t>(r) * SC_D * 2, ws.a2, SC_D);
}

template <class WS>
inline void s2_expert_vnni(const std::uint8_t* blob, const float* x, float* out, WS& ws, bool oracle) {
    act_quant_q8_1(x, kH, ws.a1, oracle);
    s2_expert_vnni_q(blob, ws.a1, out, ws, oracle);
}

/// Gate/up rows [r0, r1): ff[r] = silu(gate_r . x) * (up_r . x).
template <class AQ>
inline void s2_expert_gu_rows(const std::uint8_t* blob, const AQ& a1, float* ff, int r0, int r1) {
    using namespace q2x512;
    for (int r = r0; r < r1; ++r) {
        const float g = row_dot(blob + O_GU_CODES + static_cast<std::size_t>(2 * r) * ROW_GU,
                                blob + O_GU_SCALES + static_cast<std::size_t>(2 * r) * SC_GU * 2, a1, SC_GU);
        const float u = row_dot(blob + O_GU_CODES + static_cast<std::size_t>(2 * r + 1) * ROW_GU,
                                blob + O_GU_SCALES + static_cast<std::size_t>(2 * r + 1) * SC_GU * 2, a1, SC_GU);
        ff[r] = (g / (1.f + std::exp(-g))) * u;
    }
}

/// Down rows [r0, r1) from the intermediate's quantized image.
template <class AQ>
inline void s2_expert_down_rows(const std::uint8_t* blob, const AQ& a2, float* out, int r0, int r1) {
    using namespace q2x512;
    for (int r = r0; r < r1; ++r)
        out[r] = row_dot(blob + O_D_CODES + static_cast<std::size_t>(r) * ROW_D,
                         blob + O_D_SCALES + static_cast<std::size_t>(r) * SC_D * 2, a2, SC_D);
}

template <class AQ>
inline void s2_expert_gu_rows_multi(const std::uint8_t* blob, const AQ* const* a1, int n_tokens, float* const* ff,
                                    int r0, int r1) {
    using namespace q2x512;
    switch (n_tokens) {
        case 1: gu_rows_multi<1>(blob, a1, ff, r0, r1); break;
        case 2: gu_rows_multi<2>(blob, a1, ff, r0, r1); break;
        case 3: gu_rows_multi<3>(blob, a1, ff, r0, r1); break;
        case 4: gu_rows_multi<4>(blob, a1, ff, r0, r1); break;
        case 5: gu_rows_multi<5>(blob, a1, ff, r0, r1); break;
        case 6: gu_rows_multi<6>(blob, a1, ff, r0, r1); break;
        case 7: gu_rows_multi<7>(blob, a1, ff, r0, r1); break;
        default: gu_rows_multi<8>(blob, a1, ff, r0, r1); break;
    }
}

template <class AQ>
inline void s2_expert_down_rows_multi(const std::uint8_t* blob, const AQ* const* a2, int n_tokens, float* const* out,
                                      int r0, int r1) {
    using namespace q2x512;
    switch (n_tokens) {
        case 1: down_rows_multi<1>(blob, a2, out, r0, r1); break;
        case 2: down_rows_multi<2>(blob, a2, out, r0, r1); break;
        case 3: down_rows_multi<3>(blob, a2, out, r0, r1); break;
        case 4: down_rows_multi<4>(blob, a2, out, r0, r1); break;
        case 5: down_rows_multi<5>(blob, a2, out, r0, r1); break;
        case 6: down_rows_multi<6>(blob, a2, out, r0, r1); break;
        case 7: down_rows_multi<7>(blob, a2, out, r0, r1); break;
        default: down_rows_multi<8>(blob, a2, out, r0, r1); break;
    }
}

/// Rows [r0, r1) of a Q2_0 matrix in the GGUF block layout against `nt` activations: out[t][r].
template <class AQ>
inline void q2_0_gguf_rows_multi(const std::uint8_t* w, std::size_t row_bytes, int nblocks, const AQ* const* a, int nt,
                                 float* const* out, int r0, int r1) {
    using namespace q2x512;
    switch (nt) {
        case 1: q2g_rows<1>(w, row_bytes, nblocks, a, out, r0, r1); break;
        case 2: q2g_rows<2>(w, row_bytes, nblocks, a, out, r0, r1); break;
        case 3: q2g_rows<3>(w, row_bytes, nblocks, a, out, r0, r1); break;
        case 4: q2g_rows<4>(w, row_bytes, nblocks, a, out, r0, r1); break;
        case 5: q2g_rows<5>(w, row_bytes, nblocks, a, out, r0, r1); break;
        case 6: q2g_rows<6>(w, row_bytes, nblocks, a, out, r0, r1); break;
        case 7: q2g_rows<7>(w, row_bytes, nblocks, a, out, r0, r1); break;
        default: q2g_rows<8>(w, row_bytes, nblocks, a, out, r0, r1); break;
    }
}

/// ONE expert for up to `max_tokens` (8) tokens routed to it; each token's output is bitwise `s2_expert_vnni_q`'s.
/// Falls back to one `s2_expert_vnni_q` per token under `oracle` or for n_tokens outside [1, max_tokens].
template <class AQ, class WS>
inline void s2_expert_vnni_multi(const std::uint8_t* blob, const AQ* const* a1, int n_tokens, float* const* out, WS& ws,
                                 bool oracle, int max_tokens = 8) {
    using namespace q2x512;
    if (oracle || n_tokens < 1 || n_tokens > max_tokens) {
        for (int t = 0; t < n_tokens; ++t) s2_expert_vnni_q(blob, *a1[t], out[t], ws.single, oracle);
        return;
    }
    switch (n_tokens) {
        case 1: expert_multi<1>(blob, a1, out, ws); break;
        case 2: expert_multi<2>(blob, a1, out, ws); break;
        case 3: expert_multi<3>(blob, a1, out, ws); break;
        case 4: expert_multi<4>(blob, a1, out, ws); break;
        case 5: expert_multi<5>(blob, a1, out, ws); break;
        case 6: expert_multi<6>(blob, a1, out, ws); break;
        case 7: expert_multi<7>(blob, a1, out, ws); break;
        default: expert_multi<8>(blob, a1, out, ws); break;
    }
}

/// The scalar transcription of ggml's formula: the oracle the VNNI path is checked against.  `quant_acts` quantizes the
/// activation at BOTH stages (input and intermediate) so the two differ only by FP32 evaluation order.  AQ is given
/// explicitly (it types the two local quantized activations): s2_expert_scalar<ActQ>(...).
template <class AQ>
inline void s2_expert_scalar(const std::uint8_t* blob, const float* x_in, float* out, bool quant_acts, bool oracle) {
    using namespace q2x512;
    float xq[H];
    const float* x = x_in;
    if (quant_acts) {
        AQ a1;
        act_quant_q8_1(x_in, H, a1, oracle);
        for (int i = 0; i < H; ++i) xq[i] = a1.scale[i / QKA] * static_cast<float>(a1.q[i]);
        x = xq;
    }
    float ff[FF];
    for (int r = 0; r < FF; ++r) {
        const std::uint8_t* gc = blob + O_GU_CODES + static_cast<std::size_t>(2 * r) * ROW_GU;
        const std::uint8_t* gs = blob + O_GU_SCALES + static_cast<std::size_t>(2 * r) * SC_GU * 2;
        const std::uint8_t* uc = blob + O_GU_CODES + static_cast<std::size_t>(2 * r + 1) * ROW_GU;
        const std::uint8_t* us = blob + O_GU_SCALES + static_cast<std::size_t>(2 * r + 1) * SC_GU * 2;
        float sg = 0.f, su = 0.f;
        for (int b = 0; b < SC_GU; ++b) {
            const float dg = h2f(gs + 2 * b), du = h2f(us + 2 * b);
            for (int j = 0; j < QK; ++j) {
                const int o = b * QK + j;
                sg += static_cast<float>(((gc[b * 16 + (j >> 2)] >> (2 * (j & 3))) & 3) - 1) * dg * x[o];
                su += static_cast<float>(((uc[b * 16 + (j >> 2)] >> (2 * (j & 3))) & 3) - 1) * du * x[o];
            }
        }
        ff[r] = (sg / (1.f + std::exp(-sg))) * su;
    }
    if (quant_acts) {
        AQ a2;
        act_quant_q8_1(ff, FF, a2, oracle);
        for (int i = 0; i < FF; ++i) ff[i] = a2.scale[i / QKA] * static_cast<float>(a2.q[i]);
    }
    for (int r = 0; r < H; ++r) {
        const std::uint8_t* dc = blob + O_D_CODES + static_cast<std::size_t>(r) * ROW_D;
        const std::uint8_t* ds = blob + O_D_SCALES + static_cast<std::size_t>(r) * SC_D * 2;
        float acc = 0.f;
        for (int b = 0; b < SC_D; ++b) {
            const float d = h2f(ds + 2 * b);
            for (int j = 0; j < QK; ++j)
                acc += static_cast<float>(((dc[b * 16 + (j >> 2)] >> (2 * (j & 3))) & 3) - 1) * d * ff[b * QK + j];
        }
        out[r] = acc;
    }
}

}  // namespace own::cpu
