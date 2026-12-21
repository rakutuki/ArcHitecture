// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/m5/kernels/cpu/m5_mxfp4_avx512.cpp - Dedicated AVX-512 TU for Mistral 5 Nano (NemoChonk) MXFP4 GEMV / expert FFN.
// Compiled ONLY with -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vbmi -mfma (allow-listed in
// tools/audit_avx512_isa.py as m5_mxfp4_avx512.cpp.obj) and runtime-dispatched via cpu_has_avx512_m5().
//
// Decode of one 17-byte BlockMxfp4 (blk[0] = e, blk[1..16] = qs[0..15]) into two ZMM halves:
//   idx_lo = cvtepu8_epi32(qs & 0x0F)        -> elements [ 0..15]
//   idx_hi = cvtepu8_epi32((qs >> 4) & 0x0F) -> elements [16..31]
//   w_half = permutexvar_ps(idx, LUT16(kValuesMxfp4)) * broadcast(e8m0_to_fp32_half(e))   (exact: |v| <= 12, d = 2^k)
//   acc    = fmadd(w_half, x_half, acc)
// Weights are decoded bit-exactly; only the float summation order differs from the scalar reference.

#define ARCHI_M5_MXFP4_AVX512_TU 1
#include "m5_mxfp4_cpu.hpp"

#include <immintrin.h>
#include <type_traits>

namespace archi_own::m5_cpu {

namespace {

// TU-local fast AVX-512 vectorized tanh & clamped squared ReLU (max |err| < 2e-7 vs double std::tanh).
// Must stay consistent with m5_clamped_squared_relu / m5_csrelu_vec in m5_mxfp4_cpu.hpp.
inline __m512 fast_tanh_avx512(__m512 x) noexcept {
    const __m512 sign_mask = _mm512_set1_ps(-0.0f);
    const __m512 sign = _mm512_and_ps(x, sign_mask);
    const __m512 ax = _mm512_andnot_ps(sign_mask, x);
    const __m512 v_clamp = _mm512_set1_ps(9.5f);
    const __m512 ax_c = _mm512_min_ps(ax, v_clamp);

    // Branch A: |x| >= 0.35 -> exp(-2|x|) via Cody-Waite range reduction + deg-6 Horner
    const __m512 z = _mm512_add_ps(ax_c, ax_c);
    const __m512 inv_ln2 = _mm512_set1_ps(1.4426950408889634f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 ln2_lo = _mm512_set1_ps(1.428606765330187e-6f);
    const __m512 kf = _mm512_roundscale_ps(_mm512_mul_ps(z, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512i ki = _mm512_cvtps_epi32(kf);
    const __m512 r = _mm512_fnmadd_ps(kf, ln2_lo, _mm512_fnmadd_ps(kf, ln2_hi, z));
    const __m512 nr = _mm512_xor_ps(r, sign_mask);

    __m512 p = _mm512_set1_ps(1.0f / 720.0f);
    p = _mm512_fmadd_ps(p, nr, _mm512_set1_ps(1.0f / 120.0f));
    p = _mm512_fmadd_ps(p, nr, _mm512_set1_ps(1.0f / 24.0f));
    p = _mm512_fmadd_ps(p, nr, _mm512_set1_ps(1.0f / 6.0f));
    p = _mm512_fmadd_ps(p, nr, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, nr, _mm512_set1_ps(1.0f));
    const __m512 expmr = _mm512_fmadd_ps(p, nr, _mm512_set1_ps(1.0f));

    const __m512i scale_bits = _mm512_slli_epi32(_mm512_sub_epi32(_mm512_set1_epi32(127), ki), 23);
    const __m512 em2x = _mm512_mul_ps(expmr, _mm512_castsi512_ps(scale_bits));
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 t_exp = _mm512_div_ps(_mm512_sub_ps(one, em2x), _mm512_add_ps(one, em2x));

    // Branch B: |x| < 0.35 -> Pade [5/4] (zero cancellation near 0)
    const __m512 x2 = _mm512_mul_ps(ax_c, ax_c);
    const __m512 num = _mm512_mul_ps(ax_c, _mm512_fmadd_ps(x2, _mm512_add_ps(_mm512_set1_ps(105.0f), x2), _mm512_set1_ps(945.0f)));
    const __m512 den = _mm512_fmadd_ps(x2, _mm512_fmadd_ps(_mm512_set1_ps(15.0f), x2, _mm512_set1_ps(420.0f)), _mm512_set1_ps(945.0f));
    const __m512 t_small = _mm512_div_ps(num, den);

    const __mmask16 m_small = _mm512_cmp_ps_mask(ax_c, _mm512_set1_ps(0.35f), _CMP_LT_OQ);
    const __mmask16 m_sat = _mm512_cmp_ps_mask(ax, v_clamp, _CMP_GE_OQ);
    __m512 t = _mm512_mask_blend_ps(m_small, t_exp, t_small);
    t = _mm512_mask_blend_ps(m_sat, t, one);
    return _mm512_or_ps(t, sign);
}

inline float csrelu_local(float x, float clamp_scale) noexcept {
    if (!(x > 0.0f)) return 0.0f;
    if (!(clamp_scale > 0.0f)) return x * x;
    const float y = clamp_scale * std::tanh(x / clamp_scale);
    return y * y;
}

inline __m512 load_lut16() noexcept {
    const __m128i v8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(archi_own::ds4_mxfp4::kValuesMxfp4));
    return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v8));
}

struct Decoded {
    __m512 lo;  // elements [0..15]
    __m512 hi;  // elements [16..31]
};

inline Decoded decode_block(const uint8_t* blk, __m512 lut, __m128i m4) noexcept {
    const __m512 d = _mm512_set1_ps(archi_own::ds4_mxfp4::e8m0_to_fp32_half(blk[0]));
    const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
    const __m512i ilo = _mm512_cvtepu8_epi32(_mm_and_si128(q, m4));
    const __m512i ihi = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(q, 4), m4));
    Decoded out;
    out.lo = _mm512_mul_ps(_mm512_permutexvar_ps(ilo, lut), d);
    out.hi = _mm512_mul_ps(_mm512_permutexvar_ps(ihi, lut), d);
    return out;
}

inline float dot1(const uint8_t* row, const float* x, uint32_t nb, __m512 lut, __m128i m4) noexcept {
    __m512 a0 = _mm512_setzero_ps();
    __m512 a1 = _mm512_setzero_ps();
    for (uint32_t b = 0; b < nb; ++b) {
        const Decoded w = decode_block(row + (size_t) b * kBlockMxfp4Bytes, lut, m4);
        const float* xb = x + (size_t) b * kQkMxfp4;
        a0 = _mm512_fmadd_ps(w.lo, _mm512_loadu_ps(xb), a0);
        a1 = _mm512_fmadd_ps(w.hi, _mm512_loadu_ps(xb + 16), a1);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
}

/// 4-row unrolled dot: X halves are loaded once per block and reused by 4 weight rows.
inline void dot4(const uint8_t* w, size_t row_bytes, const float* x, uint32_t nb, __m512 lut, __m128i m4,
                 float out[4]) noexcept {
    const uint8_t* p0 = w;
    const uint8_t* p1 = w + row_bytes;
    const uint8_t* p2 = w + 2 * row_bytes;
    const uint8_t* p3 = w + 3 * row_bytes;
    __m512 a0 = _mm512_setzero_ps(), b0 = _mm512_setzero_ps();
    __m512 a1 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps(), b2 = _mm512_setzero_ps();
    __m512 a3 = _mm512_setzero_ps(), b3 = _mm512_setzero_ps();
    for (uint32_t b = 0; b < nb; ++b) {
        const size_t off = (size_t) b * kBlockMxfp4Bytes;
        const float* xb = x + (size_t) b * kQkMxfp4;
        const __m512 xlo = _mm512_loadu_ps(xb);
        const __m512 xhi = _mm512_loadu_ps(xb + 16);
        const Decoded w0 = decode_block(p0 + off, lut, m4);
        const Decoded w1 = decode_block(p1 + off, lut, m4);
        const Decoded w2 = decode_block(p2 + off, lut, m4);
        const Decoded w3 = decode_block(p3 + off, lut, m4);
        a0 = _mm512_fmadd_ps(w0.lo, xlo, a0);
        b0 = _mm512_fmadd_ps(w0.hi, xhi, b0);
        a1 = _mm512_fmadd_ps(w1.lo, xlo, a1);
        b1 = _mm512_fmadd_ps(w1.hi, xhi, b1);
        a2 = _mm512_fmadd_ps(w2.lo, xlo, a2);
        b2 = _mm512_fmadd_ps(w2.hi, xhi, b2);
        a3 = _mm512_fmadd_ps(w3.lo, xlo, a3);
        b3 = _mm512_fmadd_ps(w3.hi, xhi, b3);
    }
    out[0] = _mm512_reduce_add_ps(_mm512_add_ps(a0, b0));
    out[1] = _mm512_reduce_add_ps(_mm512_add_ps(a1, b1));
    out[2] = _mm512_reduce_add_ps(_mm512_add_ps(a2, b2));
    out[3] = _mm512_reduce_add_ps(_mm512_add_ps(a3, b3));
}

/// Shared GEMV core: calls emit(r, dot) for every r in [r0, r1).
template <class Emit>
inline void gemv_core(const uint8_t* w, size_t row_bytes, const float* x, uint32_t r0, uint32_t r1, uint32_t K,
                      Emit&& emit) noexcept {
    const uint32_t nb = K / kQkMxfp4;
    const __m512 lut = load_lut16();
    const __m128i m4 = _mm_set1_epi8(0x0F);
    uint32_t r = r0;
    for (; r + 4u <= r1; r += 4u) {
        float o[4];
        dot4(w + (size_t) r * row_bytes, row_bytes, x, nb, lut, m4, o);
        emit(r + 0u, o[0]);
        emit(r + 1u, o[1]);
        emit(r + 2u, o[2]);
        emit(r + 3u, o[3]);
    }
    for (; r < r1; ++r) {
        emit(r, dot1(w + (size_t) r * row_bytes, x, nb, lut, m4));
    }
}

}  // namespace

float m5_mxfp4_dot_f32_avx512(const uint8_t* row, const float* x, uint32_t K) noexcept {
    if (row == nullptr || x == nullptr) return 0.0f;
    return dot1(row, x, K / kQkMxfp4, load_lut16(), _mm_set1_epi8(0x0F));
}

void m5_mxfp4_gemv_rows_avx512(const uint8_t* w, size_t row_bytes, const float* x, float* y,
                               uint32_t r0, uint32_t r1, uint32_t K) noexcept {
    if (w == nullptr || x == nullptr || y == nullptr || r0 >= r1) return;
    if (row_bytes < ds4_mxfp4::mxfp4_row_bytes(K)) return;
    gemv_core(w, row_bytes, x, r0, r1, K, [y](uint32_t r, float v) noexcept { y[r] = v; });
}

void m5_fast_tanh_vec_avx512(const float* in, float* out, uint32_t n) noexcept {
    if (in == nullptr || out == nullptr || n == 0u) return;
    uint32_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        const __m512 v = _mm512_loadu_ps(in + i);
        _mm512_storeu_ps(out + i, fast_tanh_avx512(v));
    }
    if (i < n) {
        const __mmask16 k = (uint16_t) ((1u << (n - i)) - 1u);
        const __m512 v = _mm512_maskz_loadu_ps(k, in + i);
        _mm512_mask_storeu_ps(out + i, k, fast_tanh_avx512(v));
    }
}

void m5_csrelu_vec_avx512(float* x, uint32_t n, float clamp_scale) noexcept {
    if (x == nullptr || n == 0u) return;
    const __m512 zero = _mm512_setzero_ps();
    if (!(clamp_scale > 0.0f)) {
        uint32_t i = 0u;
        for (; i + 16u <= n; i += 16u) {
            const __m512 v = _mm512_loadu_ps(x + i);
            const __mmask16 pos = _mm512_cmp_ps_mask(v, zero, _CMP_GT_OQ);
            const __m512 y = _mm512_maskz_mul_ps(pos, v, v);
            _mm512_storeu_ps(x + i, y);
        }
        for (; i < n; ++i) x[i] = (x[i] > 0.0f) ? (x[i] * x[i]) : 0.0f;
        return;
    }
    const __m512 c_vec = _mm512_set1_ps(clamp_scale);
    const __m512 inv_c = _mm512_set1_ps(1.0f / clamp_scale);
    uint32_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        const __m512 v = _mm512_loadu_ps(x + i);
        const __mmask16 pos = _mm512_cmp_ps_mask(v, zero, _CMP_GT_OQ);
        if (pos == 0u) {
            _mm512_storeu_ps(x + i, zero);
            continue;
        }
        const __m512 vp = _mm512_maskz_mov_ps(pos, v);
        const __m512 t = fast_tanh_avx512(_mm512_mul_ps(vp, inv_c));
        const __m512 y = _mm512_mul_ps(c_vec, t);
        _mm512_storeu_ps(x + i, _mm512_maskz_mul_ps(pos, y, y));
    }
    if (i < n) {
        const __mmask16 k = (uint16_t) ((1u << (n - i)) - 1u);
        const __m512 v = _mm512_maskz_loadu_ps(k, x + i);
        const __mmask16 pos = _mm512_cmp_ps_mask(v, zero, _CMP_GT_OQ) & k;
        const __m512 vp = _mm512_maskz_mov_ps(pos, v);
        const __m512 t = fast_tanh_avx512(_mm512_mul_ps(vp, inv_c));
        const __m512 y = _mm512_mul_ps(c_vec, t);
        _mm512_mask_storeu_ps(x + i, k, _mm512_maskz_mul_ps(pos, y, y));
    }
}

void m5_mxfp4_expert_ffn_avx512(const uint8_t* up_w, size_t up_row_bytes, const uint8_t* down_w, size_t down_row_bytes,
                                const float* x_lat, float* hid_buf, float* out_lat, uint32_t D_lat, uint32_t F_exp,
                                float weight, float clamp_scale, bool accumulate) noexcept {
    if (up_w == nullptr || down_w == nullptr || x_lat == nullptr || hid_buf == nullptr || out_lat == nullptr) return;
    if (D_lat == 0u || F_exp == 0u) return;
    if (up_row_bytes < ds4_mxfp4::mxfp4_row_bytes(D_lat) || down_row_bytes < ds4_mxfp4::mxfp4_row_bytes(F_exp)) return;
    gemv_core(up_w, up_row_bytes, x_lat, 0u, F_exp, D_lat,
              [hid_buf](uint32_t f, float v) noexcept { hid_buf[f] = v; });
    m5_csrelu_vec_avx512(hid_buf, F_exp, clamp_scale);
    gemv_core(down_w, down_row_bytes, hid_buf, 0u, D_lat, F_exp,
              [out_lat, weight, accumulate](uint32_t d, float v) noexcept {
                  const float s = weight * v;
                  out_lat[d] = accumulate ? (out_lat[d] + s) : s;
              });
}

namespace {

/// AVX-512 1-row x BM-token dot (BM in 1..8): decodes each MXFP4 block ONCE into 2 ZMMs
/// and multiplies against BM token activation vectors (16 ZMM accumulators at BM=8, zero register spills!).
template <uint32_t BM>
inline void dot_row_batch_avx512(const uint8_t* row, const float* const* x_ptrs, uint32_t nb,
                                 __m512 lut, __m128i m4, float out[BM]) noexcept {
    __m512 a0[BM], a1[BM];
    for (uint32_t m = 0; m < BM; ++m) {
        a0[m] = _mm512_setzero_ps();
        a1[m] = _mm512_setzero_ps();
    }
    for (uint32_t b = 0; b < nb; ++b) {
        const Decoded w = decode_block(row + (size_t) b * kBlockMxfp4Bytes, lut, m4);
        const size_t xoff = (size_t) b * kQkMxfp4;
        for (uint32_t m = 0; m < BM; ++m) {
            const float* xb = x_ptrs[m] + xoff;
            a0[m] = _mm512_fmadd_ps(w.lo, _mm512_loadu_ps(xb), a0[m]);
            a1[m] = _mm512_fmadd_ps(w.hi, _mm512_loadu_ps(xb + 16), a1[m]);
        }
    }
    for (uint32_t m = 0; m < BM; ++m) {
        out[m] = _mm512_reduce_add_ps(_mm512_add_ps(a0[m], a1[m]));
    }
}

template <uint32_t BM>
inline void ffn_tile_avx512(const uint8_t* up_w, size_t up_row_bytes,
                            const uint8_t* down_w, size_t down_row_bytes,
                            const float* const* x_ptrs, const float* weights, float* const* out_ptrs,
                            float* hid_buf, uint32_t D_lat, uint32_t F_exp,
                            float clamp_scale, bool accumulate) noexcept {
    const __m512 lut = load_lut16();
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const uint32_t nb_up = D_lat / kQkMxfp4;
    const uint32_t nb_dn = F_exp / kQkMxfp4;
    const float* hp[BM];
    for (uint32_t m = 0; m < BM; ++m) hp[m] = hid_buf + (size_t) m * F_exp;

    for (uint32_t f = 0; f < F_exp; ++f) {
        float o[BM];
        dot_row_batch_avx512<BM>(up_w + (size_t) f * up_row_bytes, x_ptrs, nb_up, lut, m4, o);
        for (uint32_t m = 0; m < BM; ++m) {
            hid_buf[(size_t) m * F_exp + f] = o[m];
        }
    }
    for (uint32_t m = 0; m < BM; ++m) {
        m5_csrelu_vec_avx512(hid_buf + (size_t) m * F_exp, F_exp, clamp_scale);
    }
    for (uint32_t d = 0; d < D_lat; ++d) {
        float o[BM];
        dot_row_batch_avx512<BM>(down_w + (size_t) d * down_row_bytes, hp, nb_dn, lut, m4, o);
        for (uint32_t m = 0; m < BM; ++m) {
            const float v = weights[m] * o[m];
            float& dst = out_ptrs[m][d];
            dst = accumulate ? (dst + v) : v;
        }
    }
}

}  // namespace

void m5_mxfp4_expert_ffn_batch_avx512(
    const uint8_t* up_w, size_t up_row_bytes, const uint8_t* down_w, size_t down_row_bytes,
    const float* const* x_ptrs, const float* weights, float* const* out_ptrs,
    float* hid_buf, uint32_t M, uint32_t D_lat, uint32_t F_exp,
    float clamp_scale, bool accumulate) noexcept {
    if (up_w == nullptr || down_w == nullptr || x_ptrs == nullptr || weights == nullptr ||
        out_ptrs == nullptr || hid_buf == nullptr || M == 0u || D_lat == 0u || F_exp == 0u) {
        return;
    }
    if (up_row_bytes < ds4_mxfp4::mxfp4_row_bytes(D_lat) || down_row_bytes < ds4_mxfp4::mxfp4_row_bytes(F_exp)) return;
    constexpr uint32_t kTile = 8u;
    for (uint32_t m0 = 0; m0 < M; m0 += kTile) {
        const uint32_t bm = (M - m0 >= kTile) ? kTile : (M - m0);
        const float* const* xp = x_ptrs + m0;
        const float* wp = weights + m0;
        float* const* op = out_ptrs + m0;
        switch (bm) {
            case 8u: ffn_tile_avx512<8u>(up_w, up_row_bytes, down_w, down_row_bytes, xp, wp, op, hid_buf, D_lat, F_exp, clamp_scale, accumulate); break;
            case 7u: ffn_tile_avx512<7u>(up_w, up_row_bytes, down_w, down_row_bytes, xp, wp, op, hid_buf, D_lat, F_exp, clamp_scale, accumulate); break;
            case 6u: ffn_tile_avx512<6u>(up_w, up_row_bytes, down_w, down_row_bytes, xp, wp, op, hid_buf, D_lat, F_exp, clamp_scale, accumulate); break;
            case 5u: ffn_tile_avx512<5u>(up_w, up_row_bytes, down_w, down_row_bytes, xp, wp, op, hid_buf, D_lat, F_exp, clamp_scale, accumulate); break;
            case 4u: ffn_tile_avx512<4u>(up_w, up_row_bytes, down_w, down_row_bytes, xp, wp, op, hid_buf, D_lat, F_exp, clamp_scale, accumulate); break;
            case 3u: ffn_tile_avx512<3u>(up_w, up_row_bytes, down_w, down_row_bytes, xp, wp, op, hid_buf, D_lat, F_exp, clamp_scale, accumulate); break;
            case 2u: ffn_tile_avx512<2u>(up_w, up_row_bytes, down_w, down_row_bytes, xp, wp, op, hid_buf, D_lat, F_exp, clamp_scale, accumulate); break;
            default: ffn_tile_avx512<1u>(up_w, up_row_bytes, down_w, down_row_bytes, xp, wp, op, hid_buf, D_lat, F_exp, clamp_scale, accumulate); break;
        }
    }
}

}  // namespace archi_own::m5_cpu
