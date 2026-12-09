// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/cpu/tq_avx2_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/cpu/tq_avx2_b70.hpp - the trellis expert rows (TQ2_T / TQK6 / TQK7) on AVX2 + FMA (Phase 17 Track C3).
// Include ONLY from a TU compiled for AVX2 (-mavx2 -mfma -mf16c) and reached behind a CPU check; the guard keeps every
// AVX instruction out of any other TU (ISA separation, #795).  Host-only; no strata/*, src/*, third_party/*, ggml*.h.
//
// Per 128-weight block: the 32 states in scalar code (tq_states_b70.hpp: one 32-bit read, a shift and a mask each, used
// as table indices straight away), four 8-byte state-table rows per YMM register as scalar loads, then per token
// VPMADDWD against the unpacked int16 activations and a VPHADDD tree that leaves the four exact sub-block sums S[k] in
// one XMM, so the float part is the scalar kernel's, lane for lane (0-ULP vs. tq_cpu_b70.hpp's rows_scalar).  The
// weights are decoded once per block for all the tokens of the group.
#pragma once

#if defined(__AVX2__) && defined(__FMA__)

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

#include "tq_states_b70.hpp"

namespace own::cpu::tq::avx2 {

// `tab`: the 32768 x 4 int16 state table (tq_cpu_b70.hpp's state_table(), passed in so this header never includes the
// baseline TU's code).

// four state-table rows (8 bytes each) into one YMM: a load and three broadcast loads blended in.  Broadcast loads and
// VPBLENDD avoid the shuffle port that VPINSRQ / VINSERTI128 need.
inline __m256i rows4(const long long* tab, std::uint32_t s0, std::uint32_t s1, std::uint32_t s2, std::uint32_t s3) {
    __m256i v = _mm256_castsi128_si256(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(tab + s0)));
    v = _mm256_blend_epi32(v, _mm256_set1_epi64x(tab[s1]), 0x0C);
    v = _mm256_blend_epi32(v, _mm256_set1_epi64x(tab[s2]), 0x30);
    return _mm256_blend_epi32(v, _mm256_set1_epi64x(tab[s3]), 0xC0);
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
            __m256i wv[8];   // wv[m] = weights 16m .. 16m+15 (states 4m .. 4m+3)
#if defined(__GNUC__)
#pragma GCC unroll 8
#endif
            for (int m = 0; m < 8; ++m)
                wv[m] = rows4(tab, state_at<KB>(qs, wr, 4 * m), state_at<KB>(qs, wr, 4 * m + 1),
                              state_at<KB>(qs, wr, 4 * m + 2), state_at<KB>(qs, wr, 4 * m + 3));
            const __m128 dx = _mm_set1_ps(half_to_float(ld16(blk)));
            for (int t = 0; t < nt; ++t) {
                const __m256i* q = (const __m256i*) (a[t]->q + 128 * i);
                const __m256i p0 = _mm256_add_epi32(_mm256_madd_epi16(wv[0], _mm256_load_si256(q + 0)),
                                                    _mm256_madd_epi16(wv[1], _mm256_load_si256(q + 1)));
                const __m256i p1 = _mm256_add_epi32(_mm256_madd_epi16(wv[2], _mm256_load_si256(q + 2)),
                                                    _mm256_madd_epi16(wv[3], _mm256_load_si256(q + 3)));
                const __m256i p2 = _mm256_add_epi32(_mm256_madd_epi16(wv[4], _mm256_load_si256(q + 4)),
                                                    _mm256_madd_epi16(wv[5], _mm256_load_si256(q + 5)));
                const __m256i p3 = _mm256_add_epi32(_mm256_madd_epi16(wv[6], _mm256_load_si256(q + 6)),
                                                    _mm256_madd_epi16(wv[7], _mm256_load_si256(q + 7)));
                // per 128-bit lane [p0, p1, p2, p3] partial sums, then the two lanes added: S[0..3], exact
                const __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3));
                const __m128i s = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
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

/// The AVX2 rows kernel (`Ops::rows_avx2` with the table bound): kb 8 / 6 / 7.
template <class ActT>
void rows(const std::int16_t* table, int kb, const std::uint8_t* w, std::size_t row_bytes, int n, const ActT* const* a, int nt, float* const* out,
          int r0, int r1) {
    if (kb == 8) rows_nt<8>(table, w, row_bytes, n, a, nt, out, r0, r1);
    else if (kb == 6) rows_nt<6>(table, w, row_bytes, n, a, nt, out, r0, r1);
    else rows_nt<7>(table, w, row_bytes, n, a, nt, out, r0, r1);
}

}  // namespace own::cpu::tq::avx2

#endif  // __AVX2__ && __FMA__
