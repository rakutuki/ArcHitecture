// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/cpu/tq_avx512_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/cpu/tq_avx512_b70.hpp - the trellis expert rows (TQ2_T / TQK6 / TQK7) on AVX-512 F/BW/VL/VNNI (Phase 17
// Track C3).  Include ONLY from a TU compiled for AVX-512 and reached behind a CPU check; the guard keeps every AVX-512
// instruction out of any other TU (ISA separation, #795).  Host-only; no strata/*, src/*, third_party/*, ggml*.h.
//
// Per 128-weight block: the AVX2 kernel's decode (scalar states, scalar 8-byte state-table loads, one ZMM of 32 int16
// weights per Q8_0 sub-block); per token four VPDPWSSD against the unpacked int16 activations, an unpack/add tree to
// the four exact sub-block sums S[k] in one XMM, and the scalar kernel's float steps lane for lane (0-ULP vs. rows_scalar
// and the AVX2 rows).  The weights are decoded once per block for all the tokens of the group.
#pragma once

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__) && defined(__FMA__)

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

#include "tq_states_b70.hpp"

namespace own::cpu::tq::avx512 {

// `tab`: the 32768 x 4 int16 state table (tq_cpu_b70.hpp's state_table(), passed in so this header never includes the
// baseline TU's code).

// four ZMM of 16 int32 partial sums -> [S0, S1, S2, S3] (exact integer adds)
inline __m128i reduce4(__m512i p0, __m512i p1, __m512i p2, __m512i p3) {
    const __m512i a = _mm512_add_epi32(_mm512_unpacklo_epi32(p0, p1), _mm512_unpackhi_epi32(p0, p1));
    const __m512i b = _mm512_add_epi32(_mm512_unpacklo_epi32(p2, p3), _mm512_unpackhi_epi32(p2, p3));
    const __m512i c = _mm512_add_epi32(_mm512_unpacklo_epi64(a, b), _mm512_unpackhi_epi64(a, b));
    // c: per 128-bit lane [p0, p1, p2, p3] partial sums; add the four lanes
    const __m256i d = _mm256_add_epi32(_mm512_castsi512_si256(c), _mm512_extracti64x4_epi64(c, 1));
    return _mm_add_epi32(_mm256_castsi256_si128(d), _mm256_extracti128_si256(d, 1));
}

// four state-table rows (8 bytes each) into one YMM: scalar loads, broadcast and blended in; two make a ZMM
inline __m256i rows4(const long long* tab, std::uint32_t s0, std::uint32_t s1, std::uint32_t s2, std::uint32_t s3) {
    __m256i v = _mm256_castsi128_si256(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(tab + s0)));
    v = _mm256_blend_epi32(v, _mm256_set1_epi64x(tab[s1]), 0x0C);
    v = _mm256_blend_epi32(v, _mm256_set1_epi64x(tab[s2]), 0x30);
    return _mm256_blend_epi32(v, _mm256_set1_epi64x(tab[s3]), 0xC0);
}

template <int KB>
inline __m512i rows8(const long long* tab, const std::uint8_t* qs, std::uint64_t wr, int t0) {
    const __m256i lo = rows4(tab, state_at<KB>(qs, wr, t0), state_at<KB>(qs, wr, t0 + 1), state_at<KB>(qs, wr, t0 + 2),
                             state_at<KB>(qs, wr, t0 + 3));
    const __m256i hi = rows4(tab, state_at<KB>(qs, wr, t0 + 4), state_at<KB>(qs, wr, t0 + 5),
                             state_at<KB>(qs, wr, t0 + 6), state_at<KB>(qs, wr, t0 + 7));
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

// NT, the token count, is a template parameter so the accumulators stay in registers.
template <int KB, int NT, class ActT>
void rows_t(const std::int16_t* table, const std::uint8_t* w, std::size_t row_bytes, int n, const ActT* const* a, float* const* out, int r0,
            int r1) {
    constexpr int nt = NT;
    const int nb = n / 128;
    constexpr std::size_t bsz = 2 + 4 * KB;
    const long long* tab = (const long long*) table;
    for (int r = r0; r < r1; ++r) {
        const std::uint8_t* x = w + (std::size_t) r * row_bytes;
        __m128 acc[NT];
        for (int t = 0; t < nt; ++t) acc[t] = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const std::uint8_t* blk = x + (std::size_t) i * bsz;
            const std::uint8_t* qs = blk + 2;
            const std::uint64_t wr = state_wrap<KB>(qs);
            // states 8k .. 8k+7 -> weights 32k .. 32k+31 = Q8_0 sub-block k
            const __m512i w0 = rows8<KB>(tab, qs, wr, 0), w1 = rows8<KB>(tab, qs, wr, 8);
            const __m512i w2 = rows8<KB>(tab, qs, wr, 16), w3 = rows8<KB>(tab, qs, wr, 24);
            const __m128 dx = _mm_set1_ps(half_to_float(ld16(blk)));
            for (int t = 0; t < nt; ++t) {
                const __m512i* q = (const __m512i*) (a[t]->q + 128 * i);
                const __m512i z = _mm512_setzero_si512();
                const __m128i s = reduce4(_mm512_dpwssd_epi32(z, w0, _mm512_load_si512(q + 0)),
                                          _mm512_dpwssd_epi32(z, w1, _mm512_load_si512(q + 1)),
                                          _mm512_dpwssd_epi32(z, w2, _mm512_load_si512(q + 2)),
                                          _mm512_dpwssd_epi32(z, w3, _mm512_load_si512(q + 3)));
                const __m128 sc = _mm_mul_ps(dx, _mm_loadu_ps(a[t]->d + 4 * i));
                acc[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(s), sc, acc[t]);
            }
        }
        for (int t = 0; t < nt; ++t) {
            alignas(16) float v[4];
            _mm_store_ps(v, acc[t]);
            out[t][r] = ((v[0] + v[1]) + (v[2] + v[3])) * (1.0f / 8192.0f);
        }
    }
}

template <int KB, class ActT>
void rows_nt(const std::int16_t* table, const std::uint8_t* w, std::size_t row_bytes, int n, const ActT* const* a, int nt, float* const* out,
             int r0, int r1) {
    static_assert(kMaxTokens == 8, "one case per token count");
    switch (nt) {
    case 1: rows_t<KB, 1>(table, w, row_bytes, n, a, out, r0, r1); break;
    case 2: rows_t<KB, 2>(table, w, row_bytes, n, a, out, r0, r1); break;
    case 3: rows_t<KB, 3>(table, w, row_bytes, n, a, out, r0, r1); break;
    case 4: rows_t<KB, 4>(table, w, row_bytes, n, a, out, r0, r1); break;
    case 5: rows_t<KB, 5>(table, w, row_bytes, n, a, out, r0, r1); break;
    case 6: rows_t<KB, 6>(table, w, row_bytes, n, a, out, r0, r1); break;
    case 7: rows_t<KB, 7>(table, w, row_bytes, n, a, out, r0, r1); break;
    case 8: rows_t<KB, 8>(table, w, row_bytes, n, a, out, r0, r1); break;
    default: break;
    }
}

/// The AVX-512 rows kernel (`Ops::rows_avx512` with the table bound): kb 8 / 6 / 7.
template <class ActT>
void rows(const std::int16_t* table, int kb, const std::uint8_t* w, std::size_t row_bytes, int n, const ActT* const* a, int nt, float* const* out,
          int r0, int r1) {
    if (kb == 8) rows_nt<8>(table, w, row_bytes, n, a, nt, out, r0, r1);
    else if (kb == 6) rows_nt<6>(table, w, row_bytes, n, a, nt, out, r0, r1);
    else rows_nt<7>(table, w, row_bytes, n, a, nt, out, r0, r1);
}

}  // namespace own::cpu::tq::avx512

#endif  // AVX-512 F/BW/VL/VNNI
