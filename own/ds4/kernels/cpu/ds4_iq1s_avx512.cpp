// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/ds4/kernels/cpu/ds4_iq1s_avx512.cpp - Dedicated AVX-512 TU for DeepSeek-V4.1-Flash IQ1_S expert rows.
// Compiled ONLY with AVX-512 flags (allow-listed in tools/audit_avx512_isa.py) and runtime-dispatched via CPUID/XCR0.
// Computes the EXACT same per-block integer dot product and float accumulation order as ds4_iq1s_dot_q8k_avx2
// -> guaranteed 0-ULP parity on Zen 5 vs AVX2.

#include "ds4_iq1s_cpu.hpp"

#include <immintrin.h>

namespace archi_own::ds4_cpu {

namespace {

inline int32_t iq1s_block_int_sum_avx512(const uint8_t* b, const int8_t* yqs) noexcept {
    using namespace own::cpu;
    using namespace own::iq_ggml;
    const __m512i zero = _mm512_setzero_si512();
    const __m512i one_pos = _mm512_set1_epi8(1);
    const __m512i one_neg = _mm512_set1_epi8(-1);
    __m512i acc32 = _mm512_setzero_si512();

    // Process 64 values per iteration (2 x 32-value sub-blocks: ib0 = 2*j, ib1 = 2*j + 1).
    for (int j = 0; j < 4; ++j) {
        const int ib0 = 2 * j;
        const int ib1 = 2 * j + 1;
        const uint8_t* q0 = b + 2 + 4 * ib0;
        const uint8_t* q1 = b + 2 + 4 * ib1;
        uint16_t h0 = 0, h1 = 0;
        std::memcpy(&h0, b + 34 + 2 * ib0, 2);
        std::memcpy(&h1, b + 34 + 2 * ib1, 2);

        const uint64_t g0 = iq1s_grid_from_gpu(iq1s_grid_gpu[q0[0] | (((h0 >> 0) & 7u) << 8)]);
        const uint64_t g1 = iq1s_grid_from_gpu(iq1s_grid_gpu[q0[1] | (((h0 >> 3) & 7u) << 8)]);
        const uint64_t g2 = iq1s_grid_from_gpu(iq1s_grid_gpu[q0[2] | (((h0 >> 6) & 7u) << 8)]);
        const uint64_t g3 = iq1s_grid_from_gpu(iq1s_grid_gpu[q0[3] | (((h0 >> 9) & 7u) << 8)]);
        const uint64_t g4 = iq1s_grid_from_gpu(iq1s_grid_gpu[q1[0] | (((h1 >> 0) & 7u) << 8)]);
        const uint64_t g5 = iq1s_grid_from_gpu(iq1s_grid_gpu[q1[1] | (((h1 >> 3) & 7u) << 8)]);
        const uint64_t g6 = iq1s_grid_from_gpu(iq1s_grid_gpu[q1[2] | (((h1 >> 6) & 7u) << 8)]);
        const uint64_t g7 = iq1s_grid_from_gpu(iq1s_grid_gpu[q1[3] | (((h1 >> 9) & 7u) << 8)]);

        const __m512i v = _mm512_set_epi64((long long) g7, (long long) g6, (long long) g5, (long long) g4,
                                           (long long) g3, (long long) g2, (long long) g1, (long long) g0);
        const __m512i v2 = _mm512_add_epi8(v, v);
        const __m512i v4 = _mm512_add_epi8(v2, v2);
        const __mmask64 neg_mask = ((h0 & 0x8000u) ? 0x00000000FFFFFFFFull : 0ull) |
                                   ((h1 & 0x8000u) ? 0xFFFFFFFF00000000ull : 0ull);
        const __m512i dlt = _mm512_mask_blend_epi8(neg_mask, one_pos, one_neg);
        const __m512i v8 = _mm512_add_epi8(_mm512_add_epi8(v4, v4), dlt);

        // v8 is odd in [-9, +9] (never 0); mag = |v8| in [1..9], sign_mask = (v8 < 0).
        const __m512i mag = _mm512_abs_epi8(v8);
        const __mmask64 sm = _mm512_cmpgt_epi8_mask(zero, v8);
        const __m512i yv = _mm512_loadu_si512(reinterpret_cast<const void*>(yqs + 64 * j));
        const __m512i ys = _mm512_mask_sub_epi8(yv, sm, zero, yv);

        const int16_t ls0 = (int16_t) (2 * (int) ((h0 >> 12) & 7u) + 1);
        const int16_t ls1 = (int16_t) (2 * (int) ((h1 >> 12) & 7u) + 1);
        const __m512i sc = _mm512_mask_blend_epi16(0xFFFF0000u, _mm512_set1_epi16(ls0), _mm512_set1_epi16(ls1));
        const __m512i p16 = _mm512_maddubs_epi16(mag, ys);
        acc32 = _mm512_add_epi32(acc32, _mm512_madd_epi16(p16, sc));
    }
    return _mm512_reduce_add_epi32(acc32);
}

}  // namespace

float ds4_iq1s_dot_q8k_avx512(const uint8_t* row, int nblocks, const own::iq_ggml::block_q8_K* y) noexcept {
    using namespace own::cpu;
    float acc = 0.0f;
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* b = row + (size_t) i * 50u;
        uint16_t dh = 0;
        std::memcpy(&dh, b, 2);
        const float dx = h2f_strict(dh) * 0.125f;
        const int32_t block_sum = iq1s_block_int_sum_avx512(b, y[i].qs);
        const float scale = dx * y[i].d;
        acc = std::fmaf(scale, (float) block_sum, acc);
    }
    return acc;
}

void ds4_iq1s_dot_rows_avx512(const uint8_t* w, size_t row_bytes, int n_cols, const own::iq_ggml::block_q8_K* const* acts,
                              int n_tok, float* const* out, int r0, int r1) noexcept {
    using namespace own::cpu;
    const int nb = n_cols / 256;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * row_bytes;
        // Decode each 64-element chunk once across up to 8 tokens in the batch, accumulating per-block float in the
        // exact same order as ds4_iq1s_dot_q8k_avx2 (0-ULP guarantee).
        int t0 = 0;
        while (t0 < n_tok) {
            const int nt = (n_tok - t0 < 8) ? (n_tok - t0) : 8;
            float acc[8] = {0.0f};
            for (int i = 0; i < nb; ++i) {
                const uint8_t* b = row + (size_t) i * 50u;
                uint16_t dh = 0;
                std::memcpy(&dh, b, 2);
                const float dx = h2f_strict(dh) * 0.125f;
                const __m512i zero = _mm512_setzero_si512();
                const __m512i one_pos = _mm512_set1_epi8(1);
                const __m512i one_neg = _mm512_set1_epi8(-1);
                __m512i acci[8];
                for (int t = 0; t < nt; ++t) acci[t] = _mm512_setzero_si512();
                for (int j = 0; j < 4; ++j) {
                    const int ib0 = 2 * j, ib1 = 2 * j + 1;
                    const uint8_t* q0 = b + 2 + 4 * ib0;
                    const uint8_t* q1 = b + 2 + 4 * ib1;
                    uint16_t h0 = 0, h1 = 0;
                    std::memcpy(&h0, b + 34 + 2 * ib0, 2);
                    std::memcpy(&h1, b + 34 + 2 * ib1, 2);
                    using namespace own::iq_ggml;
                    const uint64_t g0 = iq1s_grid_from_gpu(iq1s_grid_gpu[q0[0] | (((h0 >> 0) & 7u) << 8)]);
                    const uint64_t g1 = iq1s_grid_from_gpu(iq1s_grid_gpu[q0[1] | (((h0 >> 3) & 7u) << 8)]);
                    const uint64_t g2 = iq1s_grid_from_gpu(iq1s_grid_gpu[q0[2] | (((h0 >> 6) & 7u) << 8)]);
                    const uint64_t g3 = iq1s_grid_from_gpu(iq1s_grid_gpu[q0[3] | (((h0 >> 9) & 7u) << 8)]);
                    const uint64_t g4 = iq1s_grid_from_gpu(iq1s_grid_gpu[q1[0] | (((h1 >> 0) & 7u) << 8)]);
                    const uint64_t g5 = iq1s_grid_from_gpu(iq1s_grid_gpu[q1[1] | (((h1 >> 3) & 7u) << 8)]);
                    const uint64_t g6 = iq1s_grid_from_gpu(iq1s_grid_gpu[q1[2] | (((h1 >> 6) & 7u) << 8)]);
                    const uint64_t g7 = iq1s_grid_from_gpu(iq1s_grid_gpu[q1[3] | (((h1 >> 9) & 7u) << 8)]);
                    const __m512i v = _mm512_set_epi64((long long) g7, (long long) g6, (long long) g5, (long long) g4,
                                                       (long long) g3, (long long) g2, (long long) g1, (long long) g0);
                    const __m512i v2 = _mm512_add_epi8(v, v);
                    const __m512i v4 = _mm512_add_epi8(v2, v2);
                    const __mmask64 neg_mask = ((h0 & 0x8000u) ? 0x00000000FFFFFFFFull : 0ull) |
                                               ((h1 & 0x8000u) ? 0xFFFFFFFF00000000ull : 0ull);
                    const __m512i v8 = _mm512_add_epi8(_mm512_add_epi8(v4, v4),
                                                       _mm512_mask_blend_epi8(neg_mask, one_pos, one_neg));
                    const __m512i mag = _mm512_abs_epi8(v8);
                    const __mmask64 sm = _mm512_cmpgt_epi8_mask(zero, v8);
                    const int16_t ls0 = (int16_t) (2 * (int) ((h0 >> 12) & 7u) + 1);
                    const int16_t ls1 = (int16_t) (2 * (int) ((h1 >> 12) & 7u) + 1);
                    const __m512i sc = _mm512_mask_blend_epi16(0xFFFF0000u, _mm512_set1_epi16(ls0), _mm512_set1_epi16(ls1));
                    for (int t = 0; t < nt; ++t) {
                        const __m512i yv = _mm512_loadu_si512(reinterpret_cast<const void*>(acts[t0 + t][i].qs + 64 * j));
                        const __m512i ys = _mm512_mask_sub_epi8(yv, sm, zero, yv);
                        acci[t] = _mm512_add_epi32(acci[t], _mm512_madd_epi16(_mm512_maddubs_epi16(mag, ys), sc));
                    }
                }
                for (int t = 0; t < nt; ++t) {
                    const int32_t bsum = _mm512_reduce_add_epi32(acci[t]);
                    const float scale = dx * acts[t0 + t][i].d;
                    acc[t] = std::fmaf(scale, (float) bsum, acc[t]);
                }
            }
            for (int t = 0; t < nt; ++t) out[t0 + t][r] = acc[t];
            t0 += nt;
        }
    }
}

void ds4_iq1s_gu_rows_avx512(const uint8_t* gate_w, const uint8_t* up_w, size_t row_bytes, int n_cols,
                             const own::iq_ggml::block_q8_K* const* acts, int n_tok, float* const* out_ff,
                             int r0, int r1, float swiglu_lim) noexcept {
    const int nb = n_cols / 256;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* grow = gate_w + (size_t) r * row_bytes;
        const uint8_t* urow = up_w + (size_t) r * row_bytes;
        for (int t = 0; t < n_tok; ++t) {
            const float g = ds4_iq1s_dot_q8k_avx512(grow, nb, acts[t]);
            const float u = ds4_iq1s_dot_q8k_avx512(urow, nb, acts[t]);
            out_ff[t][r] = ds4_swiglu_asym(g, u, swiglu_lim);
        }
    }
}

}  // namespace archi_own::ds4_cpu
