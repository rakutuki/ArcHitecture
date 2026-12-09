// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/cpu/canon_expert_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/cpu/canon_expert_b70.hpp - an expert's rows on the CPU in the GPU's arithmetic (Phase 17 Track C3).
// Host-only, AVX2 + FMA + F16C (include from a TU compiled for them): no strata/*, src/*, third_party/*, ggml*.h or
// <sycl/sycl.hpp> include.  Block layouts, grids, h2f_strict/f2h_rtne, OWN_CPU_NO_CONTRACT and own::cpu::canon::* come
// from cpu_common_b70.hpp.  What the caller owns is injected through `Ops` (the i-quant gate/up rows, the prefetch
// distance, the AVX-VNNI probe) and the format struct (any type with NativeFmt's field names, e.g. strata's NativeFmt).
//
// The GPU's grouped experts take the gate/up activations as q8_1 blocks whose scale is one for each 256 values, the down
// activations with one for each 32.  An i-quant gate/up row's eight 32-value calls of a 256-value block share a scale:
// their exact integer sums, (2 ls + 1)-weighted, add first, then the block's scale product times that sum is added with
// one fma into the even or the odd blocks' sum, and the two are added at the end.  A down row's call (IQ4_NL: 16
// values, Q2_0: 32) has a scale of its own: its scale product times its integer sum goes with one fma into the sum of the
// call's lane, and the lane sums are added as the GPU's butterfly (j += j ^ o, o = 4 .. 1).  These rows take the same
// steps, so a row is the same bits wherever it ran; the integer sums are exact in any order, so the CPU keeps a down
// activation's values in the order its rows decode the weights (act_pos).
//
// This file includes itself once per row-kernel flavour (OWN_CANON_EXPERT_ROWS_PASS): namespace plain (AVX2) and, with
// ARCHI_AVXVNNI, namespace vnni (AVX-VNNI's vpdpwssd / vpdpbusd for the integer sums: the same bits).
#if defined(OWN_CANON_EXPERT_ROWS_PASS)

// ---- the AVX2 rows of the down projection and of Q2_0 gate/up (this section is compiled twice, see above)
// the weights `pf` bytes ahead (iq_avx2's rows_ahead: the rows stream from DRAM)
OWN_CANON_ROWS_FN inline void canon_ahead(const uint8_t* p, int pf) {
    if (pf <= 0) return;
    _mm_prefetch((const char*) p + pf, _MM_HINT_T0);
    _mm_prefetch((const char*) p + pf + 64, _MM_HINT_T0);
}

// Four blocks' 16 code bytes (at b0, b0 + stride, ...) as the calls' first and second 4 bytes a lane: w0 = [b0's
// dwords 0, 2, b1's 0, 2 | b2's 0, 2, b3's 0, 2], w1 the same with dwords 1, 3 (two loads a lane, one shufps each)
OWN_CANON_ROWS_FN inline void call_dwords(const uint8_t* b0, ptrdiff_t stride, __m256i& w0, __m256i& w1) {
    const __m256 a = _mm256_castsi256_ps(_mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b0))),
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(b0 + 2 * stride)), 1));
    const __m256 b = _mm256_castsi256_ps(_mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b0 + stride))),
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(b0 + 3 * stride)), 1));
    w0 = _mm256_castps_si256(_mm256_shuffle_ps(a, b, 0x88));
    w1 = _mm256_castps_si256(_mm256_shuffle_ps(a, b, 0xDD));
}

// acc + madd(p16, sc)
OWN_CANON_ROWS_FN inline __m256i madd_add(__m256i acc, __m256i p16, __m256i sc) {
#if OWN_CANON_ROWS_VNNI
    return _mm256_dpwssd_avx_epi32(acc, p16, sc);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(p16, sc));
#endif
}

// four u8 x s8 products per int32 lane (u8 an |IQ4_NL value| <= 127: maddubs does not saturate either)
OWN_CANON_ROWS_FN inline __m256i dot4u(__m256i u8, __m256i s8) {
#if OWN_CANON_ROWS_VNNI
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u8, s8);
#else
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u8, s8), _mm256_set1_epi16(1));
#endif
}

// four int32 vectors -> their four lane sums, in order (exact)
OWN_CANON_ROWS_FN inline __m128i hsum4_i32(__m256i a, __m256i b, __m256i c, __m256i d) {
    const __m256i ab = _mm256_hadd_epi32(a, b), cd = _mm256_hadd_epi32(c, d);
    const __m256i abcd = _mm256_hadd_epi32(ab, cd);   // [a0+a1+a2+a3 b.. c.. d.. | a4+..+a7 b.. c.. d..]
    return _mm_add_epi32(_mm256_castsi256_si128(abcd), _mm256_extracti128_si256(abcd, 1));
}

// acc + four u8 x s8 products per int32 lane
OWN_CANON_ROWS_FN inline __m256i dot4u_add(__m256i acc, __m256i u8, __m256i s8) {
#if OWN_CANON_ROWS_VNNI
    return _mm256_dpbusd_avx_epi32(acc, u8, s8);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(u8, s8), _mm256_set1_epi16(1)));
#endif
}

// one IQ4_NL row against NT tokens' activations in IQ4_NL's call order (canon_quant's iq4nl_calls: four blocks' 128
// values as 4 vectors, lane k = 2 b + c of vector m holding block b's call c's m-th 4 values), with a scale for each
// block (dx).  The GPU's 8 lanes a row: call k (16 values: block k / 2's values 0-7 and 16-23, or 8-15 and 24-31) on
// lane k % 8, its scale product x its integer sum added with one fma.  The weights are decoded into the same order
// (block b's bytes 0-3 and 8-11 give vectors 0 and 2, 4-7 and 12-15 vectors 1 and 3), so the 4 products add
// vertically into the 8 calls' sums; at the end the GPU's butterfly, ((l0 + l4) + (l2 + l6)) + ((l1 + l5) + (l3 + l7)).
template <int NT> OWN_CANON_ROWS_FN void iq4nl_rows_nt(const uint8_t* row, int n, const int8_t* const* x, const float* const* dx,
                                     float* res, int pf) {
    OWN_CPU_NO_CONTRACT
    const __m256i kv = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl)));
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i dup = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    const int nb = n / QK4_NL;   // a multiple of 4 (canon_layer)
    for (int k0 = 0; k0 < nb; k0 += 4) {
        const auto* w = reinterpret_cast<const block_iq4_nl*>(row) + k0;
        canon_ahead(reinterpret_cast<const uint8_t*>(w), pf);
        __m256i b02, b13;
        call_dwords(w[0].qs, (ptrdiff_t) sizeof(block_iq4_nl), b02, b13);
        __m256i wv[4], wa[4];
        wv[0] = _mm256_shuffle_epi8(kv, _mm256_and_si256(b02, m4));
        wv[1] = _mm256_shuffle_epi8(kv, _mm256_and_si256(b13, m4));
        wv[2] = _mm256_shuffle_epi8(kv, _mm256_and_si256(_mm256_srli_epi16(b02, 4), m4));
        wv[3] = _mm256_shuffle_epi8(kv, _mm256_and_si256(_mm256_srli_epi16(b13, 4), m4));
        for (int m = 0; m < 4; ++m) wa[m] = _mm256_sign_epi8(wv[m], wv[m]);
        // [d0, d0, d1, d1, d2, d2, d3, d3]: a block's two calls share its scale
        const __m256 dw = _mm256_cvtph_ps(_mm_set_epi16((short) w[3].d, (short) w[3].d, (short) w[2].d, (short) w[2].d,
                                                        (short) w[1].d, (short) w[1].d, (short) w[0].d, (short) w[0].d));
        for (int t = 0; t < NT; ++t) {
            const int8_t* xb = x[t] + 32 * (ptrdiff_t) k0;
            __m256i T = _mm256_setzero_si256();
            for (int m = 0; m < 4; ++m) {
                const __m256i y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 32 * (ptrdiff_t) m));
                T = dot4u_add(T, wa[m], _mm256_sign_epi8(y, wv[m]));
            }
            const __m256 xs = _mm256_permutevar8x32_ps(_mm256_castps128_ps256(_mm_loadu_ps(dx[t] + k0)), dup);
            acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(dw, xs), _mm256_cvtepi32_ps(T), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        const __m128 v = _mm_add_ps(_mm256_castps256_ps128(acc[t]), _mm256_extractf128_ps(acc[t], 1));   // l + (l + 4)
        const __m128 u = _mm_add_ps(v, _mm_movehl_ps(v, v));                                              // + (l + 2)
        res[t] = _mm_cvtss_f32(u) + _mm_cvtss_f32(_mm_shuffle_ps(u, u, 1));
    }
}

// Q2_0, four blocks (8 calls of 32 values) at b0: c[2 p + h] the codes of plane p of the calls' first (h 0) or second
// 4 bytes, lane k call k; dw [d0, d0, d1, d1, d2, d2, d3, d3]
OWN_CANON_ROWS_FN inline void q20_step_codes(const uint8_t* b0, __m256i (&c)[8], __m256& dw) {
    const __m256i m3 = _mm256_set1_epi8(3);
    __m256i w0, w1;
    call_dwords(b0 + 2, 18, w0, w1);
    for (int p = 0; p < 4; ++p) {
        c[2 * (size_t) p] = _mm256_and_si256(_mm256_srli_epi16(w0, 2 * p), m3);
        c[2 * (size_t) p + 1] = _mm256_and_si256(_mm256_srli_epi16(w1, 2 * p), m3);
    }
    uint16_t h[4];
    for (int b = 0; b < 4; ++b) std::memcpy(&h[b], b0 + 18 * (ptrdiff_t) b, 2);
    dw = _mm256_permutevar8x32_ps(
        _mm256_castps128_ps256(_mm_cvtph_ps(_mm_set_epi16(0, 0, 0, 0, (short) h[3], (short) h[2], (short) h[1],
                                                          (short) h[0]))), _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3));
}

// the 8 calls' exact (code - 1) x q sums against 256 values in Q2_0's order at xb (qs: their 8 sums of q)
OWN_CANON_ROWS_FN inline __m256i q20_step_sums(const __m256i (&c)[8], const int8_t* xb, const int32_t* qs) {
#if OWN_CANON_ROWS_VNNI
    __m256i T = _mm256_setzero_si256();
    for (int m = 0; m < 8; ++m)
        T = _mm256_dpbusd_avx_epi32(T, c[m], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 32 * (ptrdiff_t) m)));
#else
    __m256i s16[2];   // two chains of int16 sums (|sum| <= 4 x 762 each)
    for (int m = 0; m < 2; ++m)
        s16[m] = _mm256_maddubs_epi16(c[m], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 32 * (ptrdiff_t) m)));
    for (int m = 2; m < 8; ++m)
        s16[m & 1] = _mm256_add_epi16(s16[m & 1], _mm256_maddubs_epi16(c[m], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 32 * (ptrdiff_t) m))));
    const __m256i T = _mm256_madd_epi16(_mm256_add_epi16(s16[0], s16[1]), _mm256_set1_epi16(1));
#endif
    return _mm256_sub_epi32(T, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs)));
}

// one Q2_0 row against NT tokens' activations in Q2_0's order (canon_quant's q2_planes), with a scale for each 32
// (dx) and their 32-value integer sums (qs32): each call of 32 values is (code - 1) x q summed as code x q - sum(q),
// exact, then d x the scale x that sum into the sum of the call index modulo 4 (the GPU's 4 lanes a row); at the end
// (lane 0 + lane 2) + (lane 1 + lane 3).
//   Four blocks (8 calls) a step: 8 vectors (plane p of the calls' first or second 4 bytes), lane k of each holding
// call k's codes, so the 8 products add vertically into the 8 calls' sums (without VNNI in int16, then one madd).
// A last pair of blocks (n / 64 not a multiple of 4) as two 64-value plane blocks (value 4 k + p at 16 p + k): the
// 4-call form in 128 bits was 8% slower there with AVX-VNNI.
template <int NT> OWN_CANON_ROWS_FN void q20_rows_nt(const uint8_t* row, int n, const int8_t* const* x,
                                                  const float* const* dx, const int32_t* const* qs32, float* res, int pf) {
    OWN_CPU_NO_CONTRACT
    const __m256i m3 = _mm256_set1_epi8(3);
    __m128 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm_setzero_ps();
    const int nb = n / 64;   // even (canon_layer: n a multiple of 128)
    int k0 = 0;
    for (; k0 + 4 <= nb; k0 += 4) {
        const uint8_t* b0 = row + (size_t) k0 * 18;
        canon_ahead(b0, pf);
        __m256i c[8];
        __m256 dw;
        q20_step_codes(b0, c, dw);
        for (int t = 0; t < NT; ++t) {
            const __m256i T = q20_step_sums(c, x[t] + 64 * (ptrdiff_t) k0, qs32[t] + 2 * (ptrdiff_t) k0);
            const __m256 cT = _mm256_mul_ps(dw, _mm256_loadu_ps(dx[t] + 2 * (ptrdiff_t) k0));   // calls 2 k0 .. + 7
            const __m256 Tf = _mm256_cvtepi32_ps(T);
            acc[t] = _mm_fmadd_ps(_mm256_castps256_ps128(cT), _mm256_castps256_ps128(Tf), acc[t]);
            acc[t] = _mm_fmadd_ps(_mm256_extractf128_ps(cT, 1), _mm256_extractf128_ps(Tf, 1), acc[t]);
        }
    }
    if (k0 < nb) {   // two blocks: plane p of a block's 16 bytes, bytes 0-7 the first call's, 8-15 the second's
        const __m256i sh01 = _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2), sh23 = _mm256_setr_epi32(4, 4, 4, 4, 6, 6, 6, 6);
        const uint8_t* b0 = row + (size_t) k0 * 18;
        __m256i ca[2], cb[2];
        for (int b = 0; b < 2; ++b) {
            const __m256i q = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b0 + 18 * (ptrdiff_t) b + 2)));
            ca[b] = _mm256_and_si256(_mm256_srlv_epi32(q, sh01), m3);   // planes 0 | 1
            cb[b] = _mm256_and_si256(_mm256_srlv_epi32(q, sh23), m3);   // planes 2 | 3
        }
        uint16_t h0, h1;
        std::memcpy(&h0, b0, 2);
        std::memcpy(&h1, b0 + 18, 2);
        const __m128 dw = _mm_cvtph_ps(_mm_set_epi16(0, 0, 0, 0, (short) h1, (short) h1, (short) h0, (short) h0));
        for (int t = 0; t < NT; ++t) {
            const int8_t* xb = x[t] + 64 * (ptrdiff_t) k0;
            __m256i sb[2];
            for (int b = 0; b < 2; ++b) {
                const __m256i xa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 64 * (ptrdiff_t) b));
                const __m256i xc = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 64 * (ptrdiff_t) b + 32));
                sb[b] = _mm256_add_epi32(dot4u(ca[b], xa), dot4u(cb[b], xc));
            }
            // lanes 0, 1, 4, 5 a block's first call, 2, 3, 6, 7 its second
            const __m256i hh = _mm256_hadd_epi32(sb[0], sb[1]);
            const __m128i ti = _mm_sub_epi32(_mm_add_epi32(_mm256_castsi256_si128(hh), _mm256_extracti128_si256(hh, 1)),
                                             _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs32[t] + 2 * (ptrdiff_t) k0)));
            acc[t] = _mm_fmadd_ps(_mm_mul_ps(dw, _mm_loadu_ps(dx[t] + 2 * (ptrdiff_t) k0)), _mm_cvtepi32_ps(ti), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        const __m128 v = _mm_add_ps(acc[t], _mm_movehl_ps(acc[t], acc[t]));
        res[t] = _mm_cvtss_f32(v) + _mm_cvtss_f32(_mm_shuffle_ps(v, v, 1));
    }
}

// one Q2_0 gate/up row against NT tokens' activations in Q2_0's order with one scale for each 256 (dx) and their
// 32-value sums (qs32): each call (32 values) d x the scale x its exact sum into the sum of the call index modulo 16
// (the GPU's 16 lanes a gate/up row; two 8-lane sums, the steps of 8 calls in turn); at the end the GPU's
// butterfly, ((l + l + 8) + (l + 4)) + ..., in four steps.  n a multiple of 256.
template <int NT> OWN_CANON_ROWS_FN void q20_gu_rows_nt(const uint8_t* row, int n, const int8_t* const* x,
                                                     const float* const* dx, const int32_t* const* qs32, float* res, int pf) {
    OWN_CPU_NO_CONTRACT
    __m256 acc[NT][2];
    for (int t = 0; t < NT; ++t) acc[t][0] = acc[t][1] = _mm256_setzero_ps();
    const int nb = n / 64;
    for (int k0 = 0; k0 < nb; k0 += 4) {
        const uint8_t* b0 = row + (size_t) k0 * 18;
        canon_ahead(b0, pf);
        __m256i c[8];
        __m256 dw;
        q20_step_codes(b0, c, dw);
        const int h = (k0 >> 2) & 1;   // calls 2 k0 .. + 7 are lanes 0-7 or 8-15 of the 16
        for (int t = 0; t < NT; ++t) {
            const __m256i T = q20_step_sums(c, x[t] + 64 * (ptrdiff_t) k0, qs32[t] + 2 * (ptrdiff_t) k0);
            const __m256 cT = _mm256_mul_ps(dw, _mm256_set1_ps(dx[t][k0 >> 2]));
            acc[t][h] = _mm256_fmadd_ps(cT, _mm256_cvtepi32_ps(T), acc[t][h]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        const __m256 w = _mm256_add_ps(acc[t][0], acc[t][1]);                                   // l + (l + 8)
        const __m128 u = _mm_add_ps(_mm256_castps256_ps128(w), _mm256_extractf128_ps(w, 1));    // + (l + 4)
        const __m128 v = _mm_add_ps(u, _mm_movehl_ps(u, u));                                    // + (l + 2)
        res[t] = _mm_cvtss_f32(v) + _mm_cvtss_f32(_mm_shuffle_ps(v, v, 1));                     // + (l + 1)
    }
}


#elif !defined(OWN_CANON_EXPERT_B70_HPP)
#define OWN_CANON_EXPERT_B70_HPP

#if !(defined(__AVX2__) && defined(__FMA__))
#error "canon_expert_b70.hpp needs AVX2 + FMA (compile the including TU with -mavx2 -mfma -mf16c)"
#endif

#include <immintrin.h>
#include "../../../runtime/env_b70.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "cpu_common_b70.hpp"

namespace own::cpu::canon_expert {

using std::int8_t;
using std::int16_t;
using std::int32_t;
using std::int64_t;
using std::ptrdiff_t;
using std::size_t;
using std::uint8_t;
using std::uint16_t;
using std::uint32_t;

/// The order of an activation's int8 values in memory (the values and their scales are the GPU's either way).
enum class Order { plain, q2_planes, iq4nl_calls };

/// What the caller injects (nothing here includes the caller's code).
struct Ops {
    /// An i-quant gate/up type's canonical rows (IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, IQ2_S, IQ4_XS): out[t][r] = row r against
    /// the int8 values xq[t] with one scale for each 256 (xd[t]), in the GPU's order; rows [r0, r1).
    void (*iq256_canon_rows)(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const int8_t* const* xq,
                             const float* const* xd, int nt, float* const* out, int r0, int r1) = nullptr;
    /// How far ahead (bytes) the rows prefetch their weights (0 or null: off).
    int (*prefetch_bytes)() = nullptr;
    /// Whether the AVX-VNNI kernels run here (null: no).
    bool (*avxvnni_ok)() = nullptr;
    /// Capacity of one quantized gate/up activation and of one quantized down activation, bytes.
    size_t act_cap = 8192, h_cap = 4096;
};

inline float h2f(std::uint16_t h) { return h2f_strict(h); }
inline std::uint16_t f2h(float f) { return f2h_rtne(f); }

// The CPU's form of a canonical activation of n values with a scale for each `group` (the same values as the GPU's
// q8_1 blocks, laid out for aligned loads): the scales as floats (the fp16 value), each 32 values' integer sum (Q2_0's
// rows take code x q - sum q), then the int8 values from a 64-byte boundary.
inline size_t qs_offset(int64_t n, int group) { return (size_t) (((n / group) * 4 + (n / 32) * 4 + 63) / 64 * 64); }
inline const float* act_scales(const void* a) { return static_cast<const float*>(a); }
inline const int32_t* act_sums(const void* a, int64_t n, int group) {
    return reinterpret_cast<const int32_t*>(static_cast<const float*>(a) + n / group);
}
inline const int8_t* act_values(const void* a, int64_t n, int group) {
    return static_cast<const int8_t*>(a) + qs_offset(n, group);
}

// Where value j of an activation of n values goes in the order a down projection's rows read it (canon_quant's
// `order`).  Q2_0: four blocks' 256 values as 8 vectors of 32, lane k of vector 2 p + h (4 values) holding call k's
// values 16 h + 4 i + p, i = 0..3 (codes 4 bytes a lane, plane p); the last 128 values when the 256s do not fill n
// as two 64-value plane blocks (value 4 k + p at 16 p + k).  IQ4_NL: four blocks' 128 values as 4 vectors of 32, lane
// 2 b + c of vector m (4 values) holding block b's call c's m-th 4 values (a call: values 0-7 and 16-23, or 8-15 and
// 24-31).
inline constexpr int64_t act_pos(int64_t j, Order order, int64_t n) {
    if (order == Order::q2_planes) {
        if ((j & ~int64_t{255}) + 256 > n) return (j & ~int64_t{63}) + 16 * (j & 3) + ((j & 63) >> 2);   // the tail
        const int64_t v = j & 255, w = v & 31;   // call v / 32, its value w: 16 h + 4 i + p
        return (j & ~int64_t{255}) + 32 * (2 * (w & 3) + (w >> 4)) + 4 * (v >> 5) + ((w >> 2) & 3);
    }
    if (order == Order::iq4nl_calls) {
        const int64_t v = j & 31, r = v & 15, b = (j >> 5) & 3;
        const int64_t c = r >> 3, m = (v >= 16 ? 2 : 0) + ((r >> 2) & 1);
        return (j & ~int64_t{127}) + 32 * m + 4 * (2 * b + c) + (r & 3);
    }
    return j;
}

// act_pos within a pattern, as tables: Q2_0's 256 values (or the 64 of a last plane block), IQ4_NL's 128
struct PosTables {
    uint8_t q2[256], q2_tail[64], iq4[128];
    constexpr PosTables() : q2{}, q2_tail{}, iq4{} {
        for (int j = 0; j < 256; ++j) q2[j] = (uint8_t) act_pos(j, Order::q2_planes, 256);
        for (int j = 0; j < 64; ++j) q2_tail[j] = (uint8_t) act_pos(j, Order::q2_planes, 64);
        for (int j = 0; j < 128; ++j) iq4[j] = (uint8_t) act_pos(j, Order::iq4nl_calls, 128);
    }
};
inline constexpr PosTables kPos{};

// one IQ2_XS row of n values against an activation with a scale per 256 values (the reference loops)
inline float iq2xs_row(const block_iq2_xs* w, int n, const void* a) {
    OWN_CPU_NO_CONTRACT
    const int8_t* xq = act_values(a, n, QK_K);
    const float* xd = act_scales(a);
    float s[2] = {0.0f, 0.0f};
    const int nb = n / QK_K;
    for (int kbx = 0; kbx < nb; ++kbx) {
        int t = 0;
        for (int ib = 0; ib < 8; ++ib) {
            const int8_t* q = xq + (ptrdiff_t) kbx * QK_K + 32 * (ptrdiff_t) ib;
            int sum[2] = {0, 0};
            for (int l = 0; l < 4; ++l) {
                const uint16_t qv = w[kbx].qs[4 * ib + l];
                const uint8_t* g = (const uint8_t*) (iq2xs_grid + (qv & 511));
                const uint8_t signs = ksigns_iq2xs_val(qv >> 9);
                for (int j = 0; j < 8; ++j) {
                    const int v = (int) g[j] * (int) q[8 * l + j];
                    sum[l / 2] += (signs >> j) & 1 ? -v : v;
                }
            }
            t += sum[0] * (2 * (w[kbx].scales[ib] & 0x0F) + 1) + sum[1] * (2 * (w[kbx].scales[ib] >> 4) + 1);
        }
        const float c = h2f(w[kbx].d) * xd[kbx] * 0.125f;
        s[kbx & 1] = canon::fma(c, (float) t, s[kbx & 1]);
    }
    return s[0] + s[1];
}

// one IQ4_NL row of n values against an activation with a scale per 32 values (the reference loops): the GPU's lane
// 2 (block % 4) + call, a call the block's values 0-7 and 16-23, or 8-15 and 24-31
inline float iq4nl_row(const block_iq4_nl* w, int n, const void* a) {
    OWN_CPU_NO_CONTRACT
    const int8_t* xq = act_values(a, n, QK4_NL);
    const float* xd = act_scales(a);
    float s[8] = {};
    const int nb = n / QK4_NL;
    for (int kbx = 0; kbx < nb; ++kbx) {
        const float c = h2f(w[kbx].d) * xd[kbx];
        for (int call = 0; call < 2; ++call) {
            int t = 0;
            for (int i = 8 * call; i < 8 * call + 8; ++i) {
                t += (int) kvalues_iq4nl[w[kbx].qs[i] & 0x0F] * (int) xq[act_pos(32 * kbx + i, Order::iq4nl_calls, n)];
                t += (int) kvalues_iq4nl[w[kbx].qs[i] >> 4] *
                     (int) xq[act_pos(32 * kbx + i + 16, Order::iq4nl_calls, n)];
            }
            float& l = s[2 * (kbx % 4) + call];
            l = canon::fma(c, (float) t, l);
        }
    }
    for (int o = 4; o > 0; o >>= 1)
        for (int l = 0; l < o; ++l) s[l] += s[l + o];
    return s[0];
}

// canon::silu_mul 8 at a time: the same operations in the same order (exp's range reduction, its polynomial and the
// exponent bits; rcp's seed and Newton steps), so the same bits
inline __m256 rcp8(__m256 v) {
    __m256 r = _mm256_castsi256_ps(_mm256_sub_epi32(_mm256_set1_epi32(0x7EF311C3), _mm256_castps_si256(v)));
    const __m256 one = _mm256_set1_ps(1.0f);
    for (int i = 0; i < 3; ++i) {
        const __m256 e = _mm256_fnmadd_ps(v, r, one);   // fma(-v, r, 1)
        r = _mm256_fmadd_ps(r, e, r);
    }
    return r;
}
inline __m256 exp8(__m256 x) {
    x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(80.0f)), _mm256_set1_ps(-80.0f));
    const __m256 big = _mm256_set1_ps(12582912.0f);
    const __m256 kf = _mm256_sub_ps(_mm256_add_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), big), big);
    __m256 r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(0.693145752f), x);
    r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(1.42860677e-06f), r);
    __m256 p = _mm256_set1_ps(1.0f / 720.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    const __m256i k = _mm256_slli_epi32(_mm256_cvttps_epi32(kf), 23);   // kf is an integer: the cast is exact
    return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p), k));
}
inline __m256 silu_mul8(__m256 g, __m256 u) {
    const __m256 e = exp8(_mm256_xor_ps(g, _mm256_castsi256_ps(_mm256_set1_epi32((int) 0x80000000u))));
    return _mm256_mul_ps(_mm256_mul_ps(g, rcp8(_mm256_add_ps(_mm256_set1_ps(1.0f), e))), u);
}

// one Q2_0 gate/up row of n values against an activation in Q2_0's order with a scale per 256 values (the reference
// loops): call k (32 values) d x the scale x its exact (code - 1) x q sum into the sum of k modulo 16, the 16 added
// as the GPU's butterfly
inline float q20_gu_row(const block_q2_0* w, int n, const void* a) {
    OWN_CPU_NO_CONTRACT
    const int8_t* xq = act_values(a, n, QK_K);
    const float* xd = act_scales(a);
    float s[16] = {};
    for (int k = 0; k < n / 32; ++k) {
        const block_q2_0& b = w[k / 2];
        int t = 0;
        for (int i = 0; i < 32; ++i) {
            const int v = 32 * (k % 2) + i;   // the value in its block
            const int code = (b.qs[v / 4] >> (2 * (v % 4))) & 3;
            t += (code - 1) * (int) xq[act_pos(32 * k + i, Order::q2_planes, n)];
        }
        const float c = h2f(b.d) * xd[(32 * k) / QK_K];
        s[k % 16] = canon::fma(c, (float) t, s[k % 16]);
    }
    for (int o = 8; o > 0; o >>= 1)
        for (int l = 0; l < o; ++l) s[l] += s[l + o];
    return s[0];
}
// ---- the AVX2 forms of the down rows (the gate/up rows: the injected iq256_canon_rows)
namespace plain {
#define OWN_CANON_ROWS_VNNI 0
#define OWN_CANON_ROWS_FN
#define OWN_CANON_EXPERT_ROWS_PASS
#include "canon_expert_b70.hpp"
#undef OWN_CANON_EXPERT_ROWS_PASS
#undef OWN_CANON_ROWS_VNNI
#undef OWN_CANON_ROWS_FN
}  // namespace plain
#if ARCHI_AVXVNNI
namespace vnni {
#define OWN_CANON_ROWS_VNNI 1
#define OWN_CANON_ROWS_FN __attribute__((target("avxvnni")))
#define OWN_CANON_EXPERT_ROWS_PASS
#include "canon_expert_b70.hpp"
#undef OWN_CANON_EXPERT_ROWS_PASS
#undef OWN_CANON_ROWS_VNNI
#undef OWN_CANON_ROWS_FN
}  // namespace vnni
#endif

inline bool vnni_on(const Ops& ops) {
#if ARCHI_AVXVNNI
    static const bool on = ops.avxvnni_ok != nullptr && ops.avxvnni_ok();
    return on;
#else
    (void) ops;
    return false;
#endif
}

template <class F> inline void with_nt(int nt, F&& f) {
    switch (nt) {
        case 1: f(std::integral_constant<int, 1>{}); break;
        case 2: f(std::integral_constant<int, 2>{}); break;
        case 3: f(std::integral_constant<int, 3>{}); break;
        case 4: f(std::integral_constant<int, 4>{}); break;
        case 5: f(std::integral_constant<int, 5>{}); break;
        case 6: f(std::integral_constant<int, 6>{}); break;
        case 7: f(std::integral_constant<int, 7>{}); break;
        default: f(std::integral_constant<int, 8>{}); break;
    }
}

/// Whether this layer's experts take the canonical rows.
template <class Fmt>
inline bool canon_layer(const Fmt& f, const Ops& ops) {
    static const bool on = [] {   // ARCHI_CANON=0: the CPU's former kernels (comparisons; no longer the GPU's bits)
        const char* v = archi::env::get("ARCHI_CANON");
        return v == nullptr || v[0] != '0';
    }();
    const auto gu_ok = [](int t) { return t == 16 || t == 17 || t == 18 || t == 21 || t == 22 || t == 23 || t == 42; };
    const auto fits = [](int64_t n, int group, size_t cap) { return (size_t) n + qs_offset(n, group) <= cap; };
    const int up = f.up_type < 0 ? f.gu_type : f.up_type;
    return on && gu_ok(f.gu_type) && gu_ok(up) && (f.gu_type == 42) == (up == 42) && (f.d_type == 20 || f.d_type == 42) &&
           f.n_embd % (int64_t{2} * QK_K) == 0 && f.n_ff % 128 == 0 && fits(f.n_embd, QK_K, ops.act_cap) &&
           fits(f.n_ff, 32, ops.h_cap);
}

/// n floats -> the canonical int8 values and their scales, one for each `group` values (32 or 256; n a multiple of it):
/// the GPU's q8_1 blocks' values, laid out for the CPU (the scales as floats, each group's integer sum, then the values
/// from a 64-byte boundary).  `dst` 64-byte aligned.  `order`: a down projection's values in the order its rows decode
/// their weights (Q2_0's 2-bit planes, IQ4_NL's calls).

inline void canon_quant(const float* x, int64_t n, int group, void* dst, Order order = Order::plain) {
    OWN_CPU_NO_CONTRACT
    float* ds = static_cast<float*>(dst);
    int32_t* sums = reinterpret_cast<int32_t*>(ds + n / group);   // one for each 32
    int8_t* q = static_cast<int8_t*>(dst) + qs_offset(n, group);
    static const bool scalar = archi::env::get("ARCHI_CANON_SCALAR") != nullptr;   // the reference loops (A/B)
    if (scalar) {
        for (int64_t g0 = 0; g0 < n; g0 += group) {
            float amax = 0.0f;
            for (int i = 0; i < group; ++i) {
                const float a = std::fabs(x[g0 + i]);
                amax = a > amax ? a : amax;
            }
            const float d = canon::q8_scale(amax), id = canon::q8_inv(d);
            ds[g0 / group] = h2f(f2h(d));   // the fp16 value the GPU's blocks hold
            for (int i = 0; i < group; ++i) {
                const int8_t v = canon::q8_value(x[g0 + i], id);
                q[act_pos(g0 + i, order, n)] = v;
                if (i % 32 == 0) sums[(g0 + i) / 32] = 0;
                sums[(g0 + i) / 32] += v;
            }
        }
        return;
    }
    // canon::q8_value 8 at a time: t = x id, t + 0.5 with t's sign, held to [-127, 127], truncated (the same
    // operations, so the same bits); group a multiple of 32
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 signm = _mm256_castsi256_ps(_mm256_set1_epi32((int) 0x80000000u));
    const __m256 half = _mm256_set1_ps(0.5f), lo = _mm256_set1_ps(-127.0f), hi = _mm256_set1_ps(127.0f);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    alignas(32) int8_t tmp[256];
    for (int64_t g0 = 0; g0 < n; g0 += group) {
        const float* xg = x + g0;
        __m256 m = _mm256_setzero_ps();
        for (int i = 0; i < group; i += 8) m = _mm256_max_ps(m, _mm256_and_ps(_mm256_loadu_ps(xg + i), absm));
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        h = _mm_max_ss(h, _mm_shuffle_ps(h, h, 1));
        const float amax = _mm_cvtss_f32(h);
        const float d = canon::q8_scale(amax), id = canon::q8_inv(d);
        ds[g0 / group] = h2f(f2h(d));   // the fp16 value the GPU's blocks hold
        const __m256 vid = _mm256_set1_ps(id);
        int8_t* out = order == Order::plain ? q + g0 : tmp;
        for (int i = 0; i < group; i += 32) {
            __m256i v[4], acc = _mm256_setzero_si256();
            for (int j = 0; j < 4; ++j) {
                const __m256 t = _mm256_mul_ps(_mm256_loadu_ps(xg + i + 8 * (ptrdiff_t) j), vid);
                const __m256 r = _mm256_add_ps(t, _mm256_or_ps(_mm256_and_ps(t, signm), half));
                v[j] = _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(r, lo), hi));
                acc = _mm256_add_epi32(acc, v[j]);
            }
            const __m256i p8 = _mm256_packs_epi16(_mm256_packs_epi32(v[0], v[1]), _mm256_packs_epi32(v[2], v[3]));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), _mm256_permutevar8x32_epi32(p8, perm));
            __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
            s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
            s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
            sums[(g0 + i) / 32] = _mm_cvtsi128_si32(s4);
        }
        if (order != Order::plain) {
            if (group == 32 || group == 256) {   // a down activation's 32, a Q2_0 gate/up's 256: the pattern's table
                const bool q2 = order == Order::q2_planes;
                const int64_t span = q2 ? ((g0 & ~int64_t{255}) + 256 <= n ? 256 : 64) : 128;
                const uint8_t* tbl = (q2 ? (span == 256 ? kPos.q2 : kPos.q2_tail) : kPos.iq4) + (g0 & (span - 1));
                int8_t* base = q + (g0 & ~(span - 1));
                for (int i = 0; i < group; ++i) base[tbl[i]] = tmp[i];
            } else {
                for (int i = 0; i < group; ++i) q[act_pos(g0 + i, order, n)] = tmp[i];
            }
        }
    }
}

template <class Fmt>
inline void canon_gu_rows(const Fmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff, int r0,
                          int r1, const Ops& ops) {
    const int pf = ops.prefetch_bytes != nullptr ? ops.prefetch_bytes() : 0;
    const int n = (int) f.n_embd;
    const int8_t* x[8];
    const float* dx[8];
    for (int t = 0; t < nt; ++t) {
        x[t] = act_values(act[t], n, QK_K);
        dx[t] = act_scales(act[t]);
    }
    const int up_type = f.up_type < 0 ? f.gu_type : f.up_type;
    const size_t up_row = f.up_row != 0 ? f.up_row : f.gu_row;
    const int32_t* qs32[8];
    if (f.gu_type == 42)
        for (int t = 0; t < nt; ++t) qs32[t] = act_sums(act[t], n, QK_K);
    // iq_avx2's canonical rows (or the reference loops of IQ2_XS, A/B), a chunk of rows at a time for the gate and the
    // up rows, then the SwiGLU
    static const bool scalar_env = archi::env::get("ARCHI_CANON_SCALAR") != nullptr;
    const bool scalar = scalar_env && f.gu_type == up_type && (f.gu_type == 17 || f.gu_type == 42);
    constexpr int kChunk = 32;
    float gb[8][kChunk], ub[8][kChunk];
    for (int c0 = r0; c0 < r1; c0 += kChunk) {
        const int c1 = c0 + kChunk < r1 ? c0 + kChunk : r1;
        float* g[8];
        float* u[8];
        for (int t = 0; t < nt; ++t) {
            g[t] = gb[t] - c0;
            u[t] = ub[t] - c0;
        }
        if (scalar && f.gu_type == 42) {
            for (int r = c0; r < c1; ++r)
                for (int t = 0; t < nt; ++t) {
                    g[t][r] = q20_gu_row(reinterpret_cast<const block_q2_0*>(blob + (size_t) r * f.gu_row), n, act[t]);
                    u[t][r] = q20_gu_row(reinterpret_cast<const block_q2_0*>(blob + f.up_off + (size_t) r * up_row), n, act[t]);
                }
        } else if (scalar) {
            for (int r = c0; r < c1; ++r)
                for (int t = 0; t < nt; ++t) {
                    g[t][r] = iq2xs_row(reinterpret_cast<const block_iq2_xs*>(blob + (size_t) r * f.gu_row), n, act[t]);
                    u[t][r] = iq2xs_row(reinterpret_cast<const block_iq2_xs*>(blob + f.up_off + (size_t) r * up_row), n, act[t]);
                }
        } else if (f.gu_type == 42) {   // Q2_0 (the activation in its order)
            with_nt(nt, [&](auto NTc) {
                constexpr int NT = decltype(NTc)::value;
                float gr[NT], ur[NT];
                for (int r = c0; r < c1; ++r) {
#if ARCHI_AVXVNNI
                    if (vnni_on(ops)) {
                        vnni::q20_gu_rows_nt<NT>(blob + (size_t) r * f.gu_row, n, x, dx, qs32, gr, pf);
                        vnni::q20_gu_rows_nt<NT>(blob + f.up_off + (size_t) r * up_row, n, x, dx, qs32, ur, pf);
                    } else
#endif
                    {
                        plain::q20_gu_rows_nt<NT>(blob + (size_t) r * f.gu_row, n, x, dx, qs32, gr, pf);
                        plain::q20_gu_rows_nt<NT>(blob + f.up_off + (size_t) r * up_row, n, x, dx, qs32, ur, pf);
                    }
                    for (int t = 0; t < NT && t < nt; ++t) {
                        g[t][r] = gr[t];
                        u[t][r] = ur[t];
                    }
                }
            });
        } else {
            ops.iq256_canon_rows(f.gu_type, blob, f.gu_row, n, x, dx, nt, g, c0, c1);
            ops.iq256_canon_rows(up_type, blob + f.up_off, up_row, n, x, dx, nt, u, c0, c1);
        }
        for (int t = 0; t < nt; ++t) {
            int r = c0;
            for (; r + 8 <= c1; r += 8)
                _mm256_storeu_ps(ff[t] + r, silu_mul8(_mm256_loadu_ps(g[t] + r), _mm256_loadu_ps(u[t] + r)));
            for (; r < c1; ++r) ff[t][r] = canon::silu_mul(g[t][r], u[t][r]);
        }
    }
}

template <class Fmt>
inline void canon_down_rows(const Fmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out, int r0,
                            int r1, const Ops& ops) {
    const int pf = ops.prefetch_bytes != nullptr ? ops.prefetch_bytes() : 0;
    const int n = (int) f.n_ff;
    const int8_t* x[8];
    const float* dx[8];
    for (int t = 0; t < nt; ++t) {
        x[t] = act_values(hq[t], n, QK4_NL);
        dx[t] = act_scales(hq[t]);
    }
    static const bool scalar = archi::env::get("ARCHI_CANON_SCALAR") != nullptr;
    if (f.d_type == 42) {   // Q2_0
        const int32_t* qs32[8];
        for (int t = 0; t < nt; ++t) qs32[t] = act_sums(hq[t], n, 32);
        with_nt(nt, [&](auto NTc) {
            constexpr int NT = decltype(NTc)::value;
            for (int r = r0; r < r1; ++r) {
                const uint8_t* dr = blob + f.down_off + (size_t) r * f.d_row;
                float o[NT];
#if ARCHI_AVXVNNI
                if (vnni_on(ops)) vnni::q20_rows_nt<NT>(dr, n, x, dx, qs32, o, pf);
                else
#endif
                    plain::q20_rows_nt<NT>(dr, n, x, dx, qs32, o, pf);
                for (int t = 0; t < NT; ++t) out[t][r] = o[t];
            }
        });
        return;
    }
    with_nt(nt, [&](auto NTc) {
        constexpr int NT = decltype(NTc)::value;
        for (int r = r0; r < r1; ++r) {
            const uint8_t* dr = blob + f.down_off + (size_t) r * f.d_row;
            float o[NT];
            if (scalar)
                for (int t = 0; t < NT; ++t) o[t] = iq4nl_row(reinterpret_cast<const block_iq4_nl*>(dr), n, hq[t]);
            else
#if ARCHI_AVXVNNI
                if (vnni_on(ops)) vnni::iq4nl_rows_nt<NT>(dr, n, x, dx, o, pf);
                else
#endif
                    plain::iq4nl_rows_nt<NT>(dr, n, x, dx, o, pf);
            for (int t = 0; t < NT; ++t) out[t][r] = o[t];
        }
    });
}

}  // namespace own::cpu::canon_expert

#endif  // OWN_CANON_EXPERT_B70_HPP
