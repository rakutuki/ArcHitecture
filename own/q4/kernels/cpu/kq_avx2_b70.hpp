// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/cpu/kq_avx2_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/cpu/kq_avx2_b70.hpp - Phase 17 Wave 1 Track C1: the routing-aware prefetch's BF16 router dot product, four
// tokens per pass over the weights.  Include only from a TU compiled with -mavx2 -mfma; call only where AVX2 + FMA run.
// Legacy copy: tests/legacy_cpu/m17_cpu_legacy_kq_avx2.cpp.
#pragma once

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

#include "cpu_common_b70.hpp"

namespace own::cpu {
namespace kq256 {

inline float hsum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

}  // namespace kq256

/// out[t * rows + r] = w_r . x_t for BF16 rows (bits) and `nt` fp32 tokens (x: nt rows of cols, cols % 8 == 0).
inline void bf16_rows_dot_multi(const std::uint16_t* w, int rows, int cols, const float* x, int nt, float* out) {
    using kq256::hsum8;
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int m = nt - t0 < 4 ? nt - t0 : 4;
        const float* x0 = x + static_cast<std::size_t>(t0) * cols;
        const float* x1 = x0 + cols;
        const float* x2 = x1 + cols;
        const float* x3 = x2 + cols;
        for (int r = 0; r < rows; ++r) {
            const std::uint16_t* wr = w + static_cast<std::size_t>(r) * static_cast<std::size_t>(cols);
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(),
                   a3 = _mm256_setzero_ps();
            for (int c = 0; c + 8 <= cols; c += 8) {
                const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + c));
                const __m256 wf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
                a0 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x0 + c), a0);
                if (m > 1) a1 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x1 + c), a1);
                if (m > 2) a2 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x2 + c), a2);
                if (m > 3) a3 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x3 + c), a3);
            }
            out[static_cast<std::size_t>(t0) * rows + r] = hsum8(a0);
            if (m > 1) out[static_cast<std::size_t>(t0 + 1) * rows + r] = hsum8(a1);
            if (m > 2) out[static_cast<std::size_t>(t0 + 2) * rows + r] = hsum8(a2);
            if (m > 3) out[static_cast<std::size_t>(t0 + 3) * rows + r] = hsum8(a3);
        }
    }
}

}  // namespace own::cpu
