// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/vision/vision_kernels_simd_impl.hpp - ArcHitecture-H: the SIMD core of the vision tower's CPU kernels (F32 / F16 /
// Q8_0 linear layers, tiled online-softmax attention), written once and compiled per ISA.
//
// NO include guard on purpose: a translation unit defines ARCHI_VISION_ISA_NS (the namespace of its ISA, under
// archi::vision) and includes this file once, with the ISA flags of that TU:
//   engine/vision/vision_kernels_avx2.cpp    -mavx2/-march=x86-64-v3  + ARCHI_VISION_FORCE_AVX2_ONLY (no VNNI at all)
//   engine/vision/vision_kernels_avxvnni.cpp x86-64-v3 + -mavxvnni
//   engine/vision/vision_kernels_avx512.cpp  AVX-512 F/BW/VL/DQ/VNNI/VBMI
//   own/vision/vision_kernels_zen5.hpp       the compile-time ISA of the including TU (non-dispatch, header-only use)
// Everything here is in the ISA namespace, so the inline functions of different ISAs never share a symbol.  The file is
// deliberately free of std containers / std::function / std::min|max|fill and of the thread pool class: those
// templates have ISA-independent names and a linker could keep the AVX-512-compiled copy.  The pool arrives as a
// ParForRef.  Pure MIT; no external dependency.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "vision_parfor.hpp"

#if defined(__AVX512F__) || defined(__AVX2__) || defined(__F16C__)
#include <immintrin.h>
#endif

#if !defined(ARCHI_VISION_ISA_NS)
#error "define ARCHI_VISION_ISA_NS (the ISA namespace) before including vision_kernels_simd_impl.hpp"
#endif

namespace archi::vision::ARCHI_VISION_ISA_NS {
namespace isa_detail {

template <class T> inline T imin(T a, T b) { return b < a ? b : a; }
template <class T> inline T imax(T a, T b) { return a < b ? b : a; }
inline void apply_rope_inplace(float* v, int d_head, const float* cos_row, const float* sin_row) {
    const int n_dims = d_head / 2;
    for (int ic = 0; ic < n_dims; ++ic) {
        const float x0 = v[ic], x1 = v[ic + n_dims], c = cos_row[ic], s = sin_row[ic];
        v[ic] = x0 * c - x1 * s;
        v[ic + n_dims] = x0 * s + x1 * c;
    }
}

// ---- FP16 ----------------------------------------------------------------------------------------------------
inline float half_to_float(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, bits;
    if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {
            int32_t ee = 1;
            while (!(m & 0x400u)) {
                m <<= 1;
                --ee;
            }
            m &= 0x3FFu;
            bits = s | ((uint32_t)(ee + 112) << 23) | (m << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
#endif
}

// ---- SIMD abstraction (3 tiers) -----------------------------------------------------------------------------
// ---- SIMD abstraction (3 tiers) -----------------------------------------------------------------------------
#if defined(__AVX512F__)
constexpr int kVW = 16;
using vf = __m512;
inline vf vzero() { return _mm512_setzero_ps(); }
inline vf vset1(float x) { return _mm512_set1_ps(x); }
inline vf vload(const float* p) { return _mm512_loadu_ps(p); }
inline void vstore(float* p, vf a) { _mm512_storeu_ps(p, a); }
inline vf vmul(vf a, vf b) { return _mm512_mul_ps(a, b); }
inline vf vfma(vf a, vf b, vf c) { return _mm512_fmadd_ps(a, b, c); }
inline float vhsum(vf a) { return _mm512_reduce_add_ps(a); }
inline vf vload_f16(const uint16_t* p) { return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)p)); }
inline vf vsub(vf a, vf b) { return _mm512_sub_ps(a, b); }
inline vf vmax(vf a, vf b) { return _mm512_max_ps(a, b); }
inline float vhmax(vf a) { return _mm512_reduce_max_ps(a); }
// exp(x) for x <= 0 (rel. error ~1e-7); x < -88 returns 0 (also -inf).  Cephes-style range reduction + degree-6 poly.
inline vf vexp_f32(vf x) {
    const __mmask16 under = _mm512_cmp_ps_mask(x, _mm512_set1_ps(-88.0f), _CMP_LT_OQ);
    x = _mm512_max_ps(x, _mm512_set1_ps(-88.0f));
    const __m512 kf = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)),
                                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(0.693359375f), x);
    r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(-2.12194440e-4f), r);
    __m512 y = _mm512_set1_ps(1.9875691500e-4f);
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.3981999507e-3f));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(8.3334519073e-3f));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(4.1665795894e-2f));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.6666665459e-1f));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(5.0000001201e-1f));
    const __m512 z = _mm512_add_ps(_mm512_fmadd_ps(y, _mm512_mul_ps(r, r), r), _mm512_set1_ps(1.0f));
    // 2^k in two steps so that results down to the denormal range (x >= -88) stay correct
    const __m512i ki = _mm512_cvtps_epi32(kf), k1 = _mm512_srai_epi32(ki, 1), k2 = _mm512_sub_epi32(ki, k1);
    const __m512i bias = _mm512_set1_epi32(127);
    const __m512 s1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(k1, bias), 23));
    const __m512 s2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(k2, bias), 23));
    const __m512 res = _mm512_mul_ps(_mm512_mul_ps(z, s1), s2);
    return _mm512_mask_blend_ps(under, res, _mm512_setzero_ps());
}
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
constexpr int kVW = 8;
using vf = __m256;
inline vf vzero() { return _mm256_setzero_ps(); }
inline vf vset1(float x) { return _mm256_set1_ps(x); }
inline vf vload(const float* p) { return _mm256_loadu_ps(p); }
inline void vstore(float* p, vf a) { _mm256_storeu_ps(p, a); }
inline vf vmul(vf a, vf b) { return _mm256_mul_ps(a, b); }
inline vf vfma(vf a, vf b, vf c) { return _mm256_fmadd_ps(a, b, c); }
inline float vhsum(vf a) {
    __m128 lo = _mm256_castps256_ps128(a), hi = _mm256_extractf128_ps(a, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}
inline vf vload_f16(const uint16_t* p) { return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)p)); }
inline vf vsub(vf a, vf b) { return _mm256_sub_ps(a, b); }
inline vf vmax(vf a, vf b) { return _mm256_max_ps(a, b); }
inline float vhmax(vf a) {
    __m128 lo = _mm256_castps256_ps128(a), hi = _mm256_extractf128_ps(a, 1);
    lo = _mm_max_ps(lo, hi);
    lo = _mm_max_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_max_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}
// AVX2 twin of the AVX-512 vexp_f32 (same constants / same steps).
inline vf vexp_f32(vf x) {
    const __m256 under = _mm256_cmp_ps(x, _mm256_set1_ps(-88.0f), _CMP_LT_OQ);
    x = _mm256_max_ps(x, _mm256_set1_ps(-88.0f));
    const __m256 kf = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(5.0000001201e-1f));
    const __m256 z = _mm256_add_ps(_mm256_fmadd_ps(y, _mm256_mul_ps(r, r), r), _mm256_set1_ps(1.0f));
    const __m256i ki = _mm256_cvtps_epi32(kf), k1 = _mm256_srai_epi32(ki, 1), k2 = _mm256_sub_epi32(ki, k1);
    const __m256i bias = _mm256_set1_epi32(127);
    const __m256 s1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(k1, bias), 23));
    const __m256 s2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(k2, bias), 23));
    const __m256 res = _mm256_mul_ps(_mm256_mul_ps(z, s1), s2);
    return _mm256_andnot_ps(under, res);
}
#else
constexpr int kVW = 1;
using vf = float;
inline vf vzero() { return 0.0f; }
inline vf vset1(float x) { return x; }
inline vf vload(const float* p) { return *p; }
inline void vstore(float* p, vf a) { *p = a; }
inline vf vmul(vf a, vf b) { return a * b; }
inline vf vfma(vf a, vf b, vf c) { return a * b + c; }
inline float vhsum(vf a) { return a; }
inline vf vload_f16(const uint16_t* p) { return half_to_float(*p); }
inline vf vsub(vf a, vf b) { return a - b; }
inline vf vmax(vf a, vf b) { return a < b ? b : a; }
inline float vhmax(vf a) { return a; }
inline vf vexp_f32(vf x) { return x < -88.0f ? 0.0f : std::exp(x); }
#endif

template <int NT> inline void dot_f32(const float* w, const float* const* x, int64_t n, float* out) {
    vf acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = vzero();
    int64_t i = 0;
    for (; i + kVW <= n; i += kVW) {
        const vf wv = vload(w + i);
        for (int t = 0; t < NT; ++t) acc[t] = vfma(wv, vload(x[t] + i), acc[t]);
    }
    for (int t = 0; t < NT; ++t) {
        float s = vhsum(acc[t]);
        for (int64_t j = i; j < n; ++j) s += w[j] * x[t][j];
        out[t] = s;
    }
}

template <int NT> inline void dot_f16(const uint16_t* w, const float* const* x, int64_t n, float* out) {
    vf acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = vzero();
    int64_t i = 0;
    for (; i + kVW <= n; i += kVW) {
        const vf wv = vload_f16(w + i);
        for (int t = 0; t < NT; ++t) acc[t] = vfma(wv, vload(x[t] + i), acc[t]);
    }
    for (int t = 0; t < NT; ++t) {
        float s = vhsum(acc[t]);
        for (int64_t j = i; j < n; ++j) s += half_to_float(w[j]) * x[t][j];
        out[t] = s;
    }
}

// ---- Q8_0 x Q8_0 ---------------------------------------------------------------------------------------------
constexpr int kQ8xBlockBytes = 36;

#if !defined(ARCHI_VISION_FORCE_AVX2_ONLY) && ((defined(__AVX512VNNI__) && defined(__AVX512VL__)) || defined(__AVXVNNI__))
#define ARCHI_Q8_VNNI 1
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
#define ARCHI_DPBUSD256(src, a, b) _mm256_dpbusd_epi32((src), (a), (b))
#else
#define ARCHI_DPBUSD256(src, a, b) _mm256_dpbusd_avx_epi32((src), (a), (b))
#endif
#endif

// Row of n_blocks weight blocks (34 bytes each) against NT quantised activation rows.
template <int NT> inline void dot_q8q(const uint8_t* w, const uint8_t* const* xq, int64_t n_blocks, float* out) {
#if defined(ARCHI_Q8_VNNI) || (defined(__AVX2__) && defined(__FMA__))
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
#if defined(ARCHI_Q8_VNNI)
    const __m256i c128 = _mm256_set1_epi8((char)0x80); // unsigned 128
#else
    const __m256i x80 = _mm256_set1_epi8((char)0x80), ones = _mm256_set1_epi16(1);
#endif
    for (int64_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = w + (size_t)b * 34;
        uint16_t dh;
        std::memcpy(&dh, blk, 2);
        const __m256 dw = _mm256_set1_ps(half_to_float(dh));
        const __m256i wq = _mm256_loadu_si256((const __m256i*)(blk + 2));
#if defined(ARCHI_Q8_VNNI)
        // sum(qs*w) = sum(qu*w) - 128*sum(w); the bias term is folded into the dpbusd accumulator once per weight block
        const __m256i nbw = _mm256_sub_epi32(_mm256_setzero_si256(), ARCHI_DPBUSD256(_mm256_setzero_si256(), c128, wq));
#else
        const __m256i aw = _mm256_sign_epi8(wq, wq); // |w| as unsigned (-128 -> 128)
#endif
        for (int t = 0; t < NT; ++t) {
            const uint8_t* xb = xq[t] + (size_t)b * kQ8xBlockBytes;
            float dx;
            std::memcpy(&dx, xb, 4);
            const __m256i xu = _mm256_loadu_si256((const __m256i*)(xb + 4));
#if defined(ARCHI_Q8_VNNI)
            const __m256i isum = ARCHI_DPBUSD256(nbw, xu, wq);
#else
            const __m256i sx = _mm256_sign_epi8(_mm256_xor_si256(xu, x80), wq); // qs * sign(w)
            const __m256i isum = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones); // |w| * qs*sign(w), no saturation
#endif
            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(_mm256_set1_ps(dx), dw), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        __m128 lo = _mm_add_ps(_mm256_castps256_ps128(acc[t]), _mm256_extractf128_ps(acc[t], 1));
        lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
        lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
        out[t] = _mm_cvtss_f32(lo);
    }
#else
    float acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int64_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = w + (size_t)b * 34;
        uint16_t dh;
        std::memcpy(&dh, blk, 2);
        const float dw = half_to_float(dh);
        const int8_t* qs = (const int8_t*)(blk + 2);
        for (int t = 0; t < NT; ++t) {
            const uint8_t* xb = xq[t] + (size_t)b * kQ8xBlockBytes;
            float dx;
            std::memcpy(&dx, xb, 4);
            int isum = 0;
            for (int j = 0; j < 32; ++j) isum += ((int)xb[4 + j] - 128) * (int)qs[j];
            acc[t] += (float)isum * (dx * dw);
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = acc[t];
#endif
}

template <int NT> inline void dot_any(int type, const uint8_t* wrow, const float* const* x, int64_t n, float* out) {
    if (type == 0) dot_f32<NT>((const float*)wrow, x, n, out);
    else dot_f16<NT>((const uint16_t*)wrow, x, n, out);
}

// One group of NT tokens against one weight row.  xq: quantised activations (type 8 only), row stride xrow bytes.
template <int NT>
inline void linear_group(int type, const uint8_t* wrow, const float* X, const uint8_t* xq, int64_t in_dim, int64_t xrow, int64_t t,
                         float* r) {
    if (type == 8) {
        const uint8_t* xs[NT];
        for (int k = 0; k < NT; ++k) xs[k] = xq + (size_t)(t + k) * (size_t)xrow;
        dot_q8q<NT>(wrow, xs, in_dim / 32, r);
    } else {
        const float* xs[NT];
        for (int k = 0; k < NT; ++k) xs[k] = X + (t + k) * in_dim;
        dot_any<NT>(type, wrow, xs, in_dim, r);
    }
}

constexpr int kAttnBQ = 16, kAttnBK = 64, kAttnMaxD = 128;
constexpr int kAttnQG = (kVW >= 16) ? 4 : 2;       // queries per register group
constexpr int kAttnNV = 4;                         // key vectors per register group
constexpr int kAttnMaxND = (kVW >= 16) ? 5 : 4;    // output vectors per PV register group
static_assert(kAttnBQ % kAttnQG == 0 && kAttnBK % (kAttnNV * kVW) == 0 && kAttnMaxD % kVW == 0, "attention tiling");

// s[qq * kAttnBK + j] = sum_d q[qq][d] * kt[d * kAttnBK + j]   for the kAttnQG queries of a group
inline void qk_group(const float* const* q, const float* kt, int d_head, float* s) {
    constexpr int QG = kAttnQG, NV = kAttnNV, CW = kAttnNV * kVW;
    for (int c = 0; c < kAttnBK; c += CW) {
        vf acc[QG][NV];
        for (int qq = 0; qq < QG; ++qq)
            for (int v = 0; v < NV; ++v) acc[qq][v] = vzero();
        const float* kp = kt + c;
        for (int d = 0; d < d_head; ++d, kp += kAttnBK) {
            vf kv[NV];
            for (int v = 0; v < NV; ++v) kv[v] = vload(kp + v * kVW);
            for (int qq = 0; qq < QG; ++qq) {
                const vf qb = vset1(q[qq][d]);
                for (int v = 0; v < NV; ++v) acc[qq][v] = vfma(qb, kv[v], acc[qq][v]);
            }
        }
        for (int qq = 0; qq < QG; ++qq)
            for (int v = 0; v < NV; ++v) vstore(s + qq * kAttnBK + c + v * kVW, acc[qq][v]);
    }
}

// acc[qq][0 .. ND*VW) = acc * corr[qq] + sum_j p[qq][j] * v[j][0 .. ND*VW)     (acc row stride kAttnMaxD, v row stride vstride)
template <int ND> inline void pv_chunk(const float* p, int nk, const float* v, int64_t vstride, float* acc, const float* corr) {
    constexpr int QG = kAttnQG;
    vf a[QG][ND];
    for (int qq = 0; qq < QG; ++qq) {
        const vf cv = vset1(corr[qq]);
        for (int u = 0; u < ND; ++u) a[qq][u] = vmul(vload(acc + qq * kAttnMaxD + u * kVW), cv);
    }
    for (int j = 0; j < nk; ++j, v += vstride) {
        vf vv[ND];
        for (int u = 0; u < ND; ++u) vv[u] = vload(v + u * kVW);
        for (int qq = 0; qq < QG; ++qq) {
            const vf pb = vset1(p[qq * kAttnBK + j]);
            for (int u = 0; u < ND; ++u) a[qq][u] = vfma(pb, vv[u], a[qq][u]);
        }
    }
    for (int qq = 0; qq < QG; ++qq)
        for (int u = 0; u < ND; ++u) vstore(acc + qq * kAttnMaxD + u * kVW, a[qq][u]);
}

inline void pv_group(const float* p, int nk, const float* v, int64_t vstride, float* acc, const float* corr, int n_vec) {
    int d0 = 0;
    while (n_vec > 0) {
        const int nd = imin<int>(n_vec, kAttnMaxND);
        switch (nd) {
        case 1: pv_chunk<1>(p, nk, v + d0, vstride, acc + d0, corr); break;
        case 2: pv_chunk<2>(p, nk, v + d0, vstride, acc + d0, corr); break;
        case 3: pv_chunk<3>(p, nk, v + d0, vstride, acc + d0, corr); break;
        case 4: pv_chunk<4>(p, nk, v + d0, vstride, acc + d0, corr); break;
        default: pv_chunk<kAttnMaxND>(p, nk, v + d0, vstride, acc + d0, corr); break;
        }
        d0 += nd * kVW;
        n_vec -= nd;
    }
}

} // namespace isa_detail

// Vector width (floats) of this ISA's attention tiling.
inline constexpr int kVecWidth = isa_detail::kVW;

// Rows of Y = X W^T + bias, tiled over (64 tokens x 16 output rows).  xq: quantised activations (type 8 only).
inline void linear_forward_impl(const ::archi::vision::ParForRef& pf, const void* W, int type, int64_t in_dim, int64_t out_dim,
                                const float* X, int64_t n_tokens, const float* bias, float* Y, const uint8_t* xq, int64_t xrow,
                                size_t row_bytes) {
    namespace d = isa_detail;
    constexpr int64_t TT = 64, OT = 16;
    const int64_t n_tt = (n_tokens + TT - 1) / TT, n_ot = (out_dim + OT - 1) / OT;
    const uint8_t* wb = (const uint8_t*)W;
    pf(0, n_tt * n_ot, [&](int64_t task) {
        const int64_t tt = task / n_ot, ot = task % n_ot;
        const int64_t t_beg = tt * TT, t_end = d::imin<int64_t>(n_tokens, t_beg + TT);
        const int64_t o_beg = ot * OT, o_end = d::imin<int64_t>(out_dim, o_beg + OT);
        for (int64_t o = o_beg; o < o_end; ++o) {
            const uint8_t* wrow = wb + (size_t)o * row_bytes;
            const float b = bias ? bias[o] : 0.0f;
            int64_t t = t_beg;
            for (; t + 8 <= t_end; t += 8) {
                float r[8];
                d::linear_group<8>(type, wrow, X, xq, in_dim, xrow, t, r);
                for (int k = 0; k < 8; ++k) Y[(t + k) * out_dim + o] = r[k] + b;
            }
            for (; t + 4 <= t_end; t += 4) {
                float r[4];
                d::linear_group<4>(type, wrow, X, xq, in_dim, xrow, t, r);
                for (int k = 0; k < 4; ++k) Y[(t + k) * out_dim + o] = r[k] + b;
            }
            for (; t < t_end; ++t) {
                float r[1];
                d::linear_group<1>(type, wrow, X, xq, in_dim, xrow, t, r);
                Y[t * out_dim + o] = r[0] + b;
            }
        }
    });
}

// Float count of the attention scratch: head-major Q, zero padded V, K transposed in 64-key tiles.
inline size_t mhsa_scratch_floats_impl(int64_t n_pos, int n_head, int d_head) {
    constexpr int kBK = isa_detail::kAttnBK;
    const int n_vec = (d_head + isa_detail::kVW - 1) / isa_detail::kVW;
    const int64_t dpad = (int64_t)n_vec * isa_detail::kVW;
    const int64_t n_tile = (n_pos + kBK - 1) / kBK;
    return (size_t)n_head * (size_t)n_pos * (size_t)d_head + (size_t)n_head * (size_t)n_pos * (size_t)dpad +
           (size_t)n_head * (size_t)n_tile * (size_t)d_head * kBK;
}

// Tiled online-softmax full self-attention.  Arguments are validated by the caller (d_head <= 128, rope sizes).
// rope_cos / rope_sin: [n_pos, d_head / 2] or nullptr.  scratch: mhsa_scratch_floats_impl floats.
inline void mhsa_full_forward_impl(const ::archi::vision::ParForRef& pf, const float* qkv, int64_t n_pos, int n_head, int d_head,
                                   const float* rope_cos, const float* rope_sin, float* attn_out, float* scratch) {
    namespace d = isa_detail;
    constexpr int kBQ = d::kAttnBQ, kBK = d::kAttnBK, kMaxDHead = d::kAttnMaxD, QG = d::kAttnQG;
    const int64_t n_embd = (int64_t)n_head * d_head;
    const int n_vec = (d_head + d::kVW - 1) / d::kVW;
    const int64_t dpad = (int64_t)n_vec * d::kVW;
    const int64_t n_tile = (n_pos + kBK - 1) / kBK;
    const size_t q_sz = (size_t)n_head * (size_t)n_pos * (size_t)d_head;
    const size_t v_sz = (size_t)n_head * (size_t)n_pos * (size_t)dpad;
    float* Q = scratch;
    float* V = Q + q_sz;
    float* Kt = V + v_sz;
    const int n_dims = d_head / 2;
    const float scale = 1.0f / std::sqrt((float)d_head);
    // zero the padding keys of the last tile (their scores are masked later, this only keeps the data finite)
    {
        const int64_t valid = n_pos - (n_tile - 1) * kBK;
        for (int h = 0; h < n_head; ++h) {
            float* kt = Kt + ((int64_t)h * n_tile + (n_tile - 1)) * d_head * kBK;
            for (int dd = 0; dd < d_head; ++dd)
                for (int64_t j = valid; j < kBK; ++j) kt[(int64_t)dd * kBK + j] = 0.0f;
        }
    }
    // head-major layout + RoPE on Q / K + scaling of Q
    pf(0, n_pos, [&](int64_t p) {
        const float* src = qkv + p * 3 * n_embd;
        float qv[kMaxDHead], kv[kMaxDHead];
        const int64_t tile = p / kBK, j = p % kBK;
        for (int h = 0; h < n_head; ++h) {
            std::memcpy(qv, src + (int64_t)h * d_head, sizeof(float) * (size_t)d_head);
            std::memcpy(kv, src + n_embd + (int64_t)h * d_head, sizeof(float) * (size_t)d_head);
            if (rope_cos) {
                d::apply_rope_inplace(qv, d_head, rope_cos + (size_t)p * (size_t)n_dims, rope_sin + (size_t)p * (size_t)n_dims);
                d::apply_rope_inplace(kv, d_head, rope_cos + (size_t)p * (size_t)n_dims, rope_sin + (size_t)p * (size_t)n_dims);
            }
            float* q = Q + ((int64_t)h * n_pos + p) * d_head;
            for (int dd = 0; dd < d_head; ++dd) q[dd] = qv[dd] * scale;
            float* kt = Kt + ((int64_t)h * n_tile + tile) * d_head * kBK + j;
            for (int dd = 0; dd < d_head; ++dd) kt[(int64_t)dd * kBK] = kv[dd];
            float* v = V + ((int64_t)h * n_pos + p) * dpad;
            std::memcpy(v, src + 2 * n_embd + (int64_t)h * d_head, sizeof(float) * (size_t)d_head);
            for (int64_t dd = d_head; dd < dpad; ++dd) v[dd] = 0.0f;
        }
    });
    const int64_t n_qb = (n_pos + kBQ - 1) / kBQ;
    pf(0, (int64_t)n_head * n_qb, [&](int64_t task) {
        const int h = (int)(task / n_qb);
        const int64_t q0 = (task % n_qb) * kBQ, q1 = d::imin<int64_t>(n_pos, q0 + kBQ);
        const int nq = (int)(q1 - q0);
        const int n_grp = (nq + QG - 1) / QG, nq_pad = n_grp * QG;
        const float* Qh = Q + (int64_t)h * n_pos * d_head;
        const float* Vh = V + (int64_t)h * n_pos * dpad;
        const float* qrow[kBQ];
        for (int i = 0; i < kBQ; ++i) qrow[i] = Qh + (q0 + d::imin<int>(i, nq - 1)) * d_head; // clamped: rows >= nq are dummies
        float m[kBQ], l[kBQ], corr[kBQ];
        float acc[kBQ * kMaxDHead];
        float S[kBQ * kBK];
        for (int i = 0; i < kBQ; ++i) {
            m[i] = -__builtin_huge_valf();
            l[i] = 0.0f;
            corr[i] = 1.0f;
        }
        for (int i = 0; i < kBQ * kMaxDHead; ++i) acc[i] = 0.0f;
        for (int64_t tile = 0; tile < n_tile; ++tile) {
            const int64_t k0 = tile * kBK;
            const int nk = (int)d::imin<int64_t>(kBK, n_pos - k0);
            const float* kt = Kt + ((int64_t)h * n_tile + tile) * d_head * kBK;
            for (int g = 0; g < n_grp; ++g) d::qk_group(qrow + g * QG, kt, d_head, S + g * QG * kBK);
            for (int i = 0; i < nq; ++i) {
                float* s = S + i * kBK;
                for (int j = nk; j < kBK; ++j) s[j] = -__builtin_huge_valf();
                d::vf tm = d::vload(s);
                for (int j = d::kVW; j < kBK; j += d::kVW) tm = d::vmax(tm, d::vload(s + j));
                const float m_new = d::imax<float>(m[i], d::vhmax(tm));
                corr[i] = std::exp(m[i] - m_new);
                const d::vf mv = d::vset1(m_new);
                d::vf ps = d::vzero();
                for (int j = 0; j < kBK; j += d::kVW) {
                    const d::vf pv = d::vexp_f32(d::vsub(d::vload(s + j), mv));
                    d::vstore(s + j, pv);
                    ps = d::vfma(pv, d::vset1(1.0f), ps);
                }
                l[i] = l[i] * corr[i] + d::vhsum(ps);
                m[i] = m_new;
            }
            for (int i = nq; i < nq_pad; ++i)
                for (int j = 0; j < kBK; ++j) S[i * kBK + j] = 0.0f;
            for (int g = 0; g < n_grp; ++g)
                d::pv_group(S + g * QG * kBK, nk, Vh + k0 * dpad, dpad, acc + g * QG * kMaxDHead, corr + g * QG, n_vec);
        }
        for (int i = 0; i < nq; ++i) {
            float* o = attn_out + (q0 + i) * n_embd + (int64_t)h * d_head;
            const float inv = 1.0f / l[i];
            const float* a = acc + (size_t)i * kMaxDHead;
            for (int dd = 0; dd < d_head; ++dd) o[dd] = a[dd] * inv;
        }
    });
}

} // namespace archi::vision::ARCHI_VISION_ISA_NS

#undef ARCHI_Q8_VNNI
#undef ARCHI_DPBUSD256
