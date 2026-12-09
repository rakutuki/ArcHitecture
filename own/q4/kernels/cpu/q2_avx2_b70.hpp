// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/cpu/q2_avx2_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/cpu/q2_avx2_b70.hpp - Phase 17 Wave 1 Track C1: the Q2_0 expert rows and the activation quantizer for
// CPUs without AVX-512 (Intel Core 12th-14th gen and Core Ultra, AMD Zen 2/3), as a pure-MIT header.
//
// Include this only from a translation unit compiled for AVX2 + FMA + F16C (NOT AVX-512), so nothing here can fault on
// those CPUs.  The row kernel's AVX-VNNI copy (vpdpbusd, the same sums) is compiled under its own target attribute
// (ARCHI_AVXVNNI, #795) and called only where the caller says the CPU has AVX-VNNI (`avxvnni_ok` / `vnni`).
// Internals live in own::cpu::q2x256, apart from the AVX-512 kernels (q2_expert_b70.hpp), to keep their inline
// symbols from ever being merged across translation units compiled for different ISAs.
//
// The activation type `AQ` is a template parameter (no strata dependency).  It needs, besides q / scale / sum / hx /
// nchunks as in q2_expert_b70.hpp, the bit-plane image: alignas(32) int8_t qp[kH]; int32_t psum[kH/16];
// float pscale[kH/16]; int bp_pairs.
//   Per pair p of 64-value blocks:  qp[128p + 32k + 16h + i] = q[128p + 64h + 4i + k],
//   psum[8p + 4h + m] = sum of q[128p + 64h + 16m .. +16),  pscale[8p + 2c + e] = scale[4p + c];
//   bp_pairs = 0 when the image is absent (n % 128 != 0).
//
// Bit contract: the arithmetic of the AVX-512 kernels (codes 0..3 against the int8 activation per 32-value chunk, times
// the weight scale and the chunk scale, minus the weight scale times the chunk's hx); the quantizer is the scalar rule
// bit for bit.  The legacy copy is tests/legacy_cpu/m17_cpu_legacy_q2_avx2.cpp.
#pragma once

#include <immintrin.h>
#include "../../../runtime/env_b70.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "cpu_common_b70.hpp"

// ARCHI_AVXVNNI (CMake: the compiler has the AVX-VNNI intrinsics; cpu_common_b70.hpp defaults it to 0)
#if ARCHI_AVXVNNI && (defined(__GNUC__) || defined(__clang__))
#define OWN_Q2AVX2_VNNI_FN __attribute__((target("avxvnni")))
#else
#define OWN_Q2AVX2_VNNI_FN
#endif

namespace own::cpu {
namespace q2x256 {

inline constexpr int QKA = kQKA;

inline float h2f(const std::uint8_t* p) {
    std::uint16_t h;
    std::memcpy(&h, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

// 16 bytes of 2-bit codes (value i in byte i/4, bits 2*(i%4)) -> 64 codes in value order, two 32-byte vectors
inline void unpack64(const std::uint8_t* codes, __m256i& lo, __m256i& hi) {
    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes));
    const __m128i m3 = _mm_set1_epi8(3);
    const __m128i c0 = _mm_and_si128(b, m3);
    const __m128i c1 = _mm_and_si128(_mm_srli_epi16(b, 2), m3);
    const __m128i c2 = _mm_and_si128(_mm_srli_epi16(b, 4), m3);
    const __m128i c3 = _mm_and_si128(_mm_srli_epi16(b, 6), m3);
    const __m128i a0 = _mm_unpacklo_epi8(c0, c1), a1 = _mm_unpacklo_epi8(c2, c3);   // bytes 0..7
    const __m128i b0 = _mm_unpackhi_epi8(c0, c1), b1 = _mm_unpackhi_epi8(c2, c3);   // bytes 8..15
    lo = _mm256_set_m128i(_mm_unpackhi_epi16(a0, a1), _mm_unpacklo_epi16(a0, a1));  // values 0..31
    hi = _mm256_set_m128i(_mm_unpackhi_epi16(b0, b1), _mm_unpacklo_epi16(b0, b1));  // values 32..63
}

// ---- the row kernel, twice: the AVX2 form (plain) and the AVX-VNNI one (vnni; every function under the target attribute)
namespace plain {

inline __m256i dot4(__m256i codes, __m256i act) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(codes, act), _mm256_set1_epi16(1));
}

template <int NT, class AQ>
inline void row_multi(const std::uint8_t* row, const AQ* const* a, int nblocks, float* res) {
    __m256 acc[NT];
    float corr[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); corr[t] = 0.f; }
    for (int b = 0; b < nblocks; ++b) {
        const std::uint8_t* blk = row + static_cast<std::size_t>(b) * 18;
        const float d = h2f(blk);
        __m256i lo, hi;
        unpack64(blk + 2, lo, hi);
        for (int t = 0; t < NT; ++t) {
            const std::int8_t* q = a[t]->q + static_cast<std::ptrdiff_t>(b) * 64;
            const __m256i s0 = dot4(lo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q)));
            const __m256i s1 = dot4(hi, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 32)));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * a[t]->scale[2 * static_cast<std::size_t>(b)]), _mm256_cvtepi32_ps(s0), acc[t]);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * a[t]->scale[2 * b + 1]), _mm256_cvtepi32_ps(s1), acc[t]);
            corr[t] += d * (a[t]->hx[2 * static_cast<std::size_t>(b)] + a[t]->hx[2 * static_cast<std::size_t>(b) + 1]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        const __m128 h = _mm_add_ps(_mm256_castps256_ps128(acc[t]), _mm256_extractf128_ps(acc[t], 1));
        const __m128 s = _mm_add_ps(h, _mm_movehl_ps(h, h));
        res[t] = _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s))) - corr[t];
    }
}

template <int NT, class AQ>
inline void rows(const std::uint8_t* w, std::size_t row_bytes, int nblocks, const AQ* const* a, float* const* out,
                 int r0, int r1) {
    float res[NT];
    for (int r = r0; r < r1; ++r) {
        row_multi<NT>(w + static_cast<std::size_t>(r) * row_bytes, a, nblocks, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[t];
    }
}

template <class AQ>
inline void rows_nt(const std::uint8_t* w, std::size_t row_bytes, int nblocks, const AQ* const* a, int nt,
                    float* const* out, int r0, int r1) {
    switch (nt) {
        case 1: rows<1>(w, row_bytes, nblocks, a, out, r0, r1); break;
        case 2: rows<2>(w, row_bytes, nblocks, a, out, r0, r1); break;
        case 3: rows<3>(w, row_bytes, nblocks, a, out, r0, r1); break;
        case 4: rows<4>(w, row_bytes, nblocks, a, out, r0, r1); break;
        default:
            for (int t0 = 0; t0 < nt; t0 += 4) {
                const int k = nt - t0 < 4 ? nt - t0 : 4;
                rows_nt(w, row_bytes, nblocks, a + t0, k, out + t0, r0, r1);
            }
    }
}

}  // namespace plain

#if ARCHI_AVXVNNI
namespace vnni {

// vpdpbusd is one uop where maddubs + madd(ones) take two on the multiply ports; maddubs cannot saturate (a pair is at
// most 2 * 3 * 128), so the sums are the same.
OWN_Q2AVX2_VNNI_FN inline __m256i dot4(__m256i codes, __m256i act) {
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), codes, act);
}

template <int NT, class AQ> OWN_Q2AVX2_VNNI_FN
inline void row_multi(const std::uint8_t* row, const AQ* const* a, int nblocks, float* res) {
    __m256 acc[NT];
    float corr[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); corr[t] = 0.f; }
    for (int b = 0; b < nblocks; ++b) {
        const std::uint8_t* blk = row + static_cast<std::size_t>(b) * 18;
        const float d = h2f(blk);
        __m256i lo, hi;
        unpack64(blk + 2, lo, hi);
        for (int t = 0; t < NT; ++t) {
            const std::int8_t* q = a[t]->q + static_cast<std::ptrdiff_t>(b) * 64;
            const __m256i s0 = dot4(lo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q)));
            const __m256i s1 = dot4(hi, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 32)));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * a[t]->scale[2 * static_cast<std::size_t>(b)]), _mm256_cvtepi32_ps(s0), acc[t]);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * a[t]->scale[2 * b + 1]), _mm256_cvtepi32_ps(s1), acc[t]);
            corr[t] += d * (a[t]->hx[2 * static_cast<std::size_t>(b)] + a[t]->hx[2 * static_cast<std::size_t>(b) + 1]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        const __m128 h = _mm_add_ps(_mm256_castps256_ps128(acc[t]), _mm256_extractf128_ps(acc[t], 1));
        const __m128 s = _mm_add_ps(h, _mm_movehl_ps(h, h));
        res[t] = _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s))) - corr[t];
    }
}

template <int NT, class AQ> OWN_Q2AVX2_VNNI_FN
inline void rows(const std::uint8_t* w, std::size_t row_bytes, int nblocks, const AQ* const* a, float* const* out,
                 int r0, int r1) {
    float res[NT];
    for (int r = r0; r < r1; ++r) {
        row_multi<NT>(w + static_cast<std::size_t>(r) * row_bytes, a, nblocks, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[t];
    }
}

template <class AQ> OWN_Q2AVX2_VNNI_FN
inline void rows_nt(const std::uint8_t* w, std::size_t row_bytes, int nblocks, const AQ* const* a, int nt,
                    float* const* out, int r0, int r1) {
    switch (nt) {
        case 1: rows<1>(w, row_bytes, nblocks, a, out, r0, r1); break;
        case 2: rows<2>(w, row_bytes, nblocks, a, out, r0, r1); break;
        case 3: rows<3>(w, row_bytes, nblocks, a, out, r0, r1); break;
        case 4: rows<4>(w, row_bytes, nblocks, a, out, r0, r1); break;
        default:
            for (int t0 = 0; t0 < nt; t0 += 4) {
                const int k = nt - t0 < 4 ? nt - t0 : 4;
                rows_nt(w, row_bytes, nblocks, a + t0, k, out + t0, r0, r1);
            }
    }
}

}  // namespace vnni
#endif  // ARCHI_AVXVNNI

// ========================== the "bit-plane" row dot (default; ARCHI_Q2_BITPLANE=0: off) ==========================
//   * NO INTERLEAVE: byte i of a block's 16 code bytes holds the codes of values 4i..4i+3; `(bytes >> 2k) & 3` is
//     "plane k".  The activation is permuted once per token (act_quant_q8_1_avx2 -> qp) into the same plane order.
//     Two blocks share one ymm (one per 128-bit lane).
//   * The four planes are summed in int16 (|sum| <= 3048: no saturation), then ONE madd.
//   * The -1 code offset is subtracted in the integers (psum), so sum((c-1)q) is exact.
//   * ONE FMA per two blocks per token: acc += (d0 x4 | d1 x4) * (float(isum) * pscale).
// The integer part is exact; only the float summation order differs from the plain kernel.  A token's operations are
// the same whatever the group width, so its rows are bitwise the same alone or in a verify window.
template <int NT, class AQ>
inline void row_bp_acc(const std::uint8_t* row, const AQ* const* a, int npairs, __m256* acc) {
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i didx = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
    for (int p = 0; p < npairs; ++p) {
        const std::uint8_t* blk = row + static_cast<std::size_t>(p) * 36;
        std::uint16_t d0, d1;
        std::memcpy(&d0, blk, 2);
        std::memcpy(&d1, blk + 18, 2);
        const __m128 d01 = _mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(static_cast<std::uint32_t>(d0) | (static_cast<std::uint32_t>(d1) << 16))));
        const __m256 dp = _mm256_permutevar8x32_ps(_mm256_castps128_ps256(d01), didx);
        const __m256i c = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2))),
                                                  _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 20)), 1);
        const __m256i c0 = _mm256_and_si256(c, m3);
        const __m256i c1 = _mm256_and_si256(_mm256_srli_epi16(c, 2), m3);
        const __m256i c2 = _mm256_and_si256(_mm256_srli_epi16(c, 4), m3);
        const __m256i c3 = _mm256_and_si256(_mm256_srli_epi16(c, 6), m3);
        for (int t = 0; t < NT; ++t) {
            const std::int8_t* q = a[t]->qp + static_cast<std::size_t>(p) * 128;
            __m256i s = _mm256_maddubs_epi16(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(q)));
            s = _mm256_add_epi16(s, _mm256_maddubs_epi16(c1, _mm256_load_si256(reinterpret_cast<const __m256i*>(q + 32))));
            s = _mm256_add_epi16(s, _mm256_maddubs_epi16(c2, _mm256_load_si256(reinterpret_cast<const __m256i*>(q + 64))));
            s = _mm256_add_epi16(s, _mm256_maddubs_epi16(c3, _mm256_load_si256(reinterpret_cast<const __m256i*>(q + 96))));
            const __m256i i32 = _mm256_sub_epi32(_mm256_madd_epi16(s, ones),
                                                 _mm256_load_si256(reinterpret_cast<const __m256i*>(a[t]->psum + static_cast<std::ptrdiff_t>(p) * 8)));
            const __m256 v = _mm256_mul_ps(_mm256_cvtepi32_ps(i32), _mm256_load_ps(a[t]->pscale + static_cast<std::ptrdiff_t>(p) * 8));
            acc[t] = _mm256_fmadd_ps(dp, v, acc[t]);
        }
    }
}

// Every row is reduced with ONE tree, ((x0+x1)+(x2+x3)) + ((x4+x5)+(x6+x7)), whether alone or four at a time, so a row's
// bits do not depend on how the rows were cut into tasks.
inline float reduce1(__m256 v) {
    __m256 h = _mm256_hadd_ps(v, v);
    h = _mm256_hadd_ps(h, h);
    return _mm_cvtss_f32(_mm_add_ss(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1)));
}
inline __m128 reduce4(__m256 a0, __m256 a1, __m256 a2, __m256 a3) {
    const __m256 h = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3));
    return _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
}

template <int NT, class AQ>
inline void rows_bp(const std::uint8_t* w, std::size_t row_bytes, int npairs, const AQ* const* a, float* const* out,
                    int r0, int r1) {
    int r = r0;
    for (; r + 4 <= r1; r += 4) {
        __m256 acc[4][NT];
        for (int k = 0; k < 4; ++k) row_bp_acc<NT>(w + static_cast<std::size_t>(r + k) * row_bytes, a, npairs, acc[k]);
        for (int t = 0; t < NT; ++t) _mm_storeu_ps(out[t] + r, reduce4(acc[0][t], acc[1][t], acc[2][t], acc[3][t]));
    }
    for (; r < r1; ++r) {
        __m256 acc[NT];
        row_bp_acc<NT>(w + static_cast<std::size_t>(r) * row_bytes, a, npairs, acc);
        for (int t = 0; t < NT; ++t) out[t][r] = reduce1(acc[t]);
    }
}

// qp / psum / pscale from q and scale.  One 64-value block: four 16-byte groups, each shuffled to plane-major (4 bytes
// per plane), then a 4x4 dword transpose gives the four 16-byte planes.
template <class AQ>
inline void bitplane_image(AQ& a) {
    if (a.nchunks % 4 != 0) { a.bp_pairs = 0; return; }
    const int nblk = a.nchunks / 2;
    const __m128i shuf = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m128i bias = _mm_set1_epi8(static_cast<char>(0x80));
    for (int b = 0; b < nblk; ++b) {
        const std::int8_t* q = a.q + static_cast<std::ptrdiff_t>(b) * 64;
        __m128i s[4];
        for (int g = 0; g < 4; ++g) {
            const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 16 * static_cast<std::ptrdiff_t>(g)));
            s[g] = _mm_shuffle_epi8(v, shuf);
            // sum of 16 signed bytes: sad of (q ^ 0x80) = sum(q + 128), two 8-byte halves
            const __m128i sad = _mm_sad_epu8(_mm_xor_si128(v, bias), _mm_setzero_si128());
            a.psum[(b >> 1) * 8 + (b & 1) * 4 + g] =
                _mm_cvtsi128_si32(sad) + _mm_extract_epi16(sad, 4) - 16 * 128;
        }
        const __m128i t0 = _mm_unpacklo_epi32(s[0], s[1]), t1 = _mm_unpacklo_epi32(s[2], s[3]);
        const __m128i t2 = _mm_unpackhi_epi32(s[0], s[1]), t3 = _mm_unpackhi_epi32(s[2], s[3]);
        std::int8_t* dst = a.qp + static_cast<std::ptrdiff_t>(b >> 1) * 128 + static_cast<std::ptrdiff_t>(b & 1) * 16;
        _mm_store_si128(reinterpret_cast<__m128i*>(dst), _mm_unpacklo_epi64(t0, t1));
        _mm_store_si128(reinterpret_cast<__m128i*>(dst + 32), _mm_unpackhi_epi64(t0, t1));
        _mm_store_si128(reinterpret_cast<__m128i*>(dst + 64), _mm_unpacklo_epi64(t2, t3));
        _mm_store_si128(reinterpret_cast<__m128i*>(dst + 96), _mm_unpackhi_epi64(t2, t3));
    }
    for (int c = 0; c < a.nchunks; ++c) {
        a.pscale[2 * static_cast<std::size_t>(c)] = a.scale[c];
        a.pscale[2 * c + 1] = a.scale[c];
    }
    a.bp_pairs = nblk / 2;
}

}  // namespace q2x256

/// Unless ARCHI_Q2_BITPLANE=0 (read once): the AVX-2 Q2_0 kernel reads the bit-plane image instead of the plain one.
inline bool q2_bitplane_enabled() {
    static const bool on = [] {
        const char* e = archi::env::get("ARCHI_Q2_BITPLANE");
        return e == nullptr || std::strtol(e, nullptr, 10) != 0;
    }();
    return on;
}

/// Rows [r0, r1) of a Q2_0 GGUF matrix against `nt` activations with AVX-VNNI on or off (`vnni` is honoured only where
/// the build has ARCHI_AVXVNNI; the caller guarantees the CPU runs it).
template <class AQ>
inline void q2_0_gguf_rows_multi_avx2_v(bool vnni_rows, const std::uint8_t* w, std::size_t row_bytes, int nblocks,
                                        const AQ* const* a, int nt, float* const* out, int r0, int r1) {
#if ARCHI_AVXVNNI
    if (vnni_rows) {
        q2x256::vnni::rows_nt(w, row_bytes, nblocks, a, nt, out, r0, r1);
        return;
    }
#endif
    (void) vnni_rows;
    q2x256::plain::rows_nt(w, row_bytes, nblocks, a, nt, out, r0, r1);
}

/// The pre-bit-plane AVX-2 kernel (ARCHI_Q2_BITPLANE=0).  `avxvnni_ok` = the CPU (and OS) runs AVX-VNNI
/// (cpu_avxvnni_ok() in the engine); it is used only where the build has ARCHI_AVXVNNI.
template <class AQ>
inline void q2_0_gguf_rows_multi_avx2_legacy(bool avxvnni_ok, const std::uint8_t* w, std::size_t row_bytes, int nblocks,
                                             const AQ* const* a, int nt, float* const* out, int r0, int r1) {
    q2_0_gguf_rows_multi_avx2_v(ARCHI_AVXVNNI && avxvnni_ok, w, row_bytes, nblocks, a, nt, out, r0, r1);
}

template <class AQ>
inline void q2_0_gguf_rows_multi_avx2(bool avxvnni_ok, const std::uint8_t* w, std::size_t row_bytes, int nblocks,
                                      const AQ* const* a, int nt, float* const* out, int r0, int r1) {
    bool bp = q2_bitplane_enabled() && nblocks % 2 == 0;
    for (int t = 0; t < nt && bp; ++t) bp = a[t]->bp_pairs == nblocks / 2;
    if (!bp) {
        q2_0_gguf_rows_multi_avx2_legacy(avxvnni_ok, w, row_bytes, nblocks, a, nt, out, r0, r1);
        return;
    }
    const int np = nblocks / 2;
    switch (nt) {
        case 1: q2x256::rows_bp<1>(w, row_bytes, np, a, out, r0, r1); break;
        case 2: q2x256::rows_bp<2>(w, row_bytes, np, a, out, r0, r1); break;
        case 3: q2x256::rows_bp<3>(w, row_bytes, np, a, out, r0, r1); break;
        case 4: q2x256::rows_bp<4>(w, row_bytes, np, a, out, r0, r1); break;
        default:
            for (int t0 = 0; t0 < nt; t0 += 4) {
                const int k = nt - t0 < 4 ? nt - t0 : 4;
                q2_0_gguf_rows_multi_avx2(avxvnni_ok, w, row_bytes, nblocks, a + t0, k, out + t0, r0, r1);
            }
    }
}

/// `x` -> `a`, AVX2 form of the scalar rule (max |x|, one multiply, +-0.5 away from zero, truncation, clamp), plus the
/// bit-plane image when ARCHI_Q2_BITPLANE is on.
template <class AQ>
inline void act_quant_q8_1_avx2(const float* x, int n, AQ& a) {
    using q2x256::QKA;
    a.nchunks = n / QKA;
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 half = _mm256_set1_ps(0.5f), mhalf = _mm256_set1_ps(-0.5f), zero = _mm256_setzero_ps();
    const __m256i lo = _mm256_set1_epi32(-127), hi = _mm256_set1_epi32(127);
    for (int k = 0; k < a.nchunks; ++k) {
        const float* xb = x + static_cast<std::ptrdiff_t>(k) * QKA;
        __m256 v[4];
        __m256 m = _mm256_setzero_ps();
        for (int i = 0; i < 4; ++i) {
            v[i] = _mm256_loadu_ps(xb + 8 * static_cast<std::ptrdiff_t>(i));
            m = _mm256_max_ps(m, _mm256_and_ps(v[i], absmask));
        }
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        const float amax = _mm_cvtss_f32(_mm_max_ss(h, _mm_movehdup_ps(h)));
        const float s = amax > 0.f ? amax / 127.f : 0.f;
        const float inv = s > 0.f ? 1.f / s : 0.f;
        const __m256 vinv = _mm256_set1_ps(inv);
        __m256i sum = _mm256_setzero_si256();
        alignas(32) std::int32_t qi[QKA];
        for (int i = 0; i < 4; ++i) {
            const __m256 t = _mm256_mul_ps(v[i], vinv);
            const __m256 r = _mm256_add_ps(t, _mm256_blendv_ps(mhalf, half, _mm256_cmp_ps(t, zero, _CMP_GE_OQ)));
            __m256i q = _mm256_cvttps_epi32(r);
            q = _mm256_min_epi32(_mm256_max_epi32(q, lo), hi);
            sum = _mm256_add_epi32(sum, q);
            _mm256_store_si256(reinterpret_cast<__m256i*>(qi + 8 * static_cast<std::ptrdiff_t>(i)), q);
        }
        for (int j = 0; j < QKA; ++j) a.q[k * QKA + j] = static_cast<std::int8_t>(qi[j]);
        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
        const std::int32_t total = _mm_cvtsi128_si32(s4);
        a.scale[k] = s;
        a.sum[k] = total;
        a.hx[k] = s * static_cast<float>(total);
    }
    if (q2_bitplane_enabled()) q2x256::bitplane_image(a);   // the image costs a pass per token: only when its kernel will read it
    else a.bp_pairs = 0;
}

}  // namespace own::cpu
