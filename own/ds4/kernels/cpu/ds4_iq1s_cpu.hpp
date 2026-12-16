// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/ds4/kernels/cpu/ds4_iq1s_cpu.hpp - Phase DS-2: CPU IQ1_S dot & asymmetric-SwiGLU expert rows with strict
// x86-64-v3 / AVX-512 TU isolation and 0-ULP parity between AVX2 and AVX-512 paths.
//
// Generic TUs include this header safely under `-march=x86-64-v3`; AVX-512 instructions live strictly inside
// `own/ds4/kernels/cpu/ds4_iq1s_avx512.cpp` (dispatched via runtime CPUID/XCR0 + ARCHI_FORCE_AVX2 guard).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#  include <immintrin.h>
#  if defined(_MSC_VER)
#    include <intrin.h>
#  elif defined(__GNUC__) || defined(__clang__)
#    include <cpuid.h>
#  endif
#endif

#include "../../../kernels/cpu/cpu_common_b70.hpp"
#include "../../../kernels/cpu/gguf_cpu_traits_b70.hpp"
#include "../../../runtime/env_b70.hpp"

namespace archi_own::ds4_cpu {

/// P0-4 ground truth: asymmetric SwiGLU clamp shared by Routed and Shared experts.
///   up   = clamp(up, -lim, +lim)
///   gate = min(gate, +lim)   (NO lower clamp!)
///   out  = silu(gate) * up
inline float ds4_swiglu_asym(float gate, float up, float lim = 10.0f) noexcept {
    if (lim > 0.0f) {
        if (gate > lim) gate = lim;
        if (up > lim) up = lim;
        if (up < -lim) up = -lim;
    }
    const float sg = gate / (1.0f + std::exp(-gate));
    return sg * up;
}

/// Runtime CPUID + XCR0 probe for AVX-512 (F, BW, VL, DQ, VNNI, VBMI), honoring ARCHI_FORCE_AVX2 / ARCHI_CPU_FORCE_ISA.
inline bool cpu_has_avx512_ds4() noexcept {
    auto env_forces_avx2 = []() noexcept -> bool {
        const char* f1 = archi::env::get("ARCHI_FORCE_AVX2");
        if (f1 != nullptr && f1[0] == '1') return true;
        const char* f2 = archi::env::get("ARCHI_CPU_FORCE_ISA");
        if (f2 != nullptr && std::strcmp(f2, "avx2") == 0) return true;
        const char* f3 = archi::env::get("ARCHI_FORCE_CPU_ISA");
        if (f3 != nullptr && std::strcmp(f3, "avx2") == 0) return true;
        return false;
    };
    if (env_forces_avx2()) return false;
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
    const bool osxsave = (r1[2] & (1u << 27)) != 0u;
    if (!osxsave) return false;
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
    const bool avx512vnni = (r7[2] & (1u << 11)) != 0u;
    return avx512f && avx512dq && avx512bw && avx512vl && avx512vbmi && avx512vnni;
#else
    return false;
#endif
}

/// Scalar/AVX2-safe canonical block integer sum for IQ1_S (matches both AVX2 and AVX-512 paths bit-for-bit).
/// For each 256-value block i = 0..nblocks-1:
///   sum_i = sum_{ib=0..7} (2*ls + 1) * sum_{k=0..31} (8 * g[k] + delta_sign) * q8[32*ib + k]
///   acc  += (d_x * 0.125f * d_y) * (float) sum_i
inline float ds4_iq1s_dot_q8k_avx2(const uint8_t* row, int nblocks, const own::iq_ggml::block_q8_K* y) noexcept {
    using namespace own::cpu;
    using namespace own::iq_ggml;
    float acc = 0.0f;
#if defined(__AVX2__)
    const __m256i one_pos = _mm256_set1_epi8(1);
    const __m256i one_neg = _mm256_set1_epi8(-1);
#endif
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* b = row + (size_t) i * 50u;
        uint16_t dh = 0;
        std::memcpy(&dh, b, 2);
        const float dx = h2f_strict(dh) * 0.125f;
        int32_t block_sum = 0;
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t* q = b + 2 + 4 * ib;
            uint16_t h = 0;
            std::memcpy(&h, b + 34 + 2 * ib, 2);
            const int32_t ls = 2 * (int32_t) ((h >> 12) & 7u) + 1;
            const uint64_t g0 = iq1s_grid_from_gpu(iq1s_grid_gpu[q[0] | (((h >> 0) & 7u) << 8)]);
            const uint64_t g1 = iq1s_grid_from_gpu(iq1s_grid_gpu[q[1] | (((h >> 3) & 7u) << 8)]);
            const uint64_t g2 = iq1s_grid_from_gpu(iq1s_grid_gpu[q[2] | (((h >> 6) & 7u) << 8)]);
            const uint64_t g3 = iq1s_grid_from_gpu(iq1s_grid_gpu[q[3] | (((h >> 9) & 7u) << 8)]);
#if defined(__AVX2__)
            const __m256i v = _mm256_set_epi64x((long long) g3, (long long) g2, (long long) g1, (long long) g0);
            const __m256i v2 = _mm256_add_epi8(v, v);
            const __m256i v4 = _mm256_add_epi8(v2, v2);
            const __m256i v8 = _mm256_add_epi8(_mm256_add_epi8(v4, v4), (h & 0x8000u) ? one_neg : one_pos);
            const __m256i mag = _mm256_abs_epi8(v8);
            const __m256i yv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[i].qs + 32 * ib));
            const __m256i ys = _mm256_sign_epi8(yv, v8);
            const __m256i p16 = _mm256_maddubs_epi16(mag, ys);
            const __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16((short) ls));
            const __m128i lo = _mm256_castsi256_si128(p32);
            const __m128i hi = _mm256_extracti128_si256(p32, 1);
            __m128i s4 = _mm_add_epi32(lo, hi);
            s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
            s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
            block_sum += _mm_cvtsi128_si32(s4);
#else
            const int32_t dlt = (h & 0x8000u) ? -1 : 1;
            const uint64_t gs[4] = {g0, g1, g2, g3};
            int32_t sub = 0;
            for (int l = 0; l < 4; ++l) {
                for (int k = 0; k < 8; ++k) {
                    const int32_t gv = (int32_t) (int8_t) ((gs[l] >> (8 * k)) & 0xFFu);
                    const int32_t w8 = gv * 8 + dlt;
                    sub += w8 * (int32_t) y[i].qs[32 * ib + 8 * l + k];
                }
            }
            block_sum += ls * sub;
#endif
        }
        const float scale = dx * y[i].d;
        acc = std::fmaf(scale, (float) block_sum, acc);
    }
    return acc;
}

/// Dedicated AVX-512 TU entry points (compiled in own/ds4/kernels/cpu/ds4_iq1s_avx512.cpp ONLY).
/// Guaranteed 0-ULP identical to ds4_iq1s_dot_q8k_avx2 on every input block.
float ds4_iq1s_dot_q8k_avx512(const uint8_t* row, int nblocks, const own::iq_ggml::block_q8_K* y) noexcept;

void ds4_iq1s_dot_rows_avx512(const uint8_t* w, size_t row_bytes, int n_cols, const own::iq_ggml::block_q8_K* const* acts,
                              int n_tok, float* const* out, int r0, int r1) noexcept;

void ds4_iq1s_gu_rows_avx512(const uint8_t* gate_w, const uint8_t* up_w, size_t row_bytes, int n_cols,
                             const own::iq_ggml::block_q8_K* const* acts, int n_tok, float* const* out_ff,
                             int r0, int r1, float swiglu_lim) noexcept;

/// Dedicated AVX-512 TU entry points for IQ2_XXS(16)/IQ2_XS(17)/IQ3_XXS(18)/IQ3_S(21)/IQ2_S(22) with DS4 asymmetric SwiGLU.
void ds4_iq512_dot_rows_avx512(int ggml_type, const uint8_t* w, size_t row_bytes, int n_cols,
                               const own::iq_ggml::block_q8_K* const* acts, int n_tok, float* const* out,
                               int r0, int r1) noexcept;

void ds4_iq512_gu_rows_avx512(int ggml_type, const uint8_t* gate_w, const uint8_t* up_w, size_t row_bytes, int n_cols,
                              const own::iq_ggml::block_q8_K* const* acts, int n_tok, float* const* out_ff,
                              int r0, int r1, float swiglu_lim) noexcept;

/// True for every DS4 Routed Expert quantization type supported by independent CPU Q8_K dispatch
/// (IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q2_K — covers all 40 layers of UD-IQ2_XXS!).
constexpr bool ds4_cpu_expert_type_supported(int ggml_type) noexcept {
    using namespace own::cpu::traits::ty;
    return ggml_type == IQ1_S || ggml_type == IQ2_XXS || ggml_type == IQ2_XS ||
           ggml_type == IQ2_S || ggml_type == IQ3_XXS || ggml_type == IQ3_S || ggml_type == Q2_K;
}

constexpr bool ds4_iq512_type_supported(int ggml_type) noexcept {
    using namespace own::cpu::traits::ty;
    return ggml_type == IQ2_XXS || ggml_type == IQ2_XS || ggml_type == IQ3_XXS ||
           ggml_type == IQ3_S || ggml_type == IQ2_S;
}

/// Runtime-dispatched IQ1_S single-row dot product (0-ULP identical across AVX-512 and AVX2).
inline float ds4_iq1s_dot_q8k(const uint8_t* row, int nblocks, const own::iq_ggml::block_q8_K* y) noexcept {
    if (cpu_has_avx512_ds4()) {
        return ds4_iq1s_dot_q8k_avx512(row, nblocks, y);
    }
    return ds4_iq1s_dot_q8k_avx2(row, nblocks, y);
}

inline void ds4_iq1s_dot_rows(const uint8_t* w, size_t row_bytes, int n_cols, const own::iq_ggml::block_q8_K* const* acts,
                              int n_tok, float* const* out, int r0, int r1) noexcept {
    if (cpu_has_avx512_ds4()) {
        ds4_iq1s_dot_rows_avx512(w, row_bytes, n_cols, acts, n_tok, out, r0, r1);
        return;
    }
    const int nb = n_cols / 256;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * row_bytes;
        for (int t = 0; t < n_tok; ++t) {
            out[t][r] = ds4_iq1s_dot_q8k_avx2(row, nb, acts[t]);
        }
    }
}

inline void ds4_iq1s_gu_rows(const uint8_t* gate_w, const uint8_t* up_w, size_t row_bytes, int n_cols,
                             const own::iq_ggml::block_q8_K* const* acts, int n_tok, float* const* out_ff,
                             int r0, int r1, float swiglu_lim = 10.0f) noexcept {
    if (cpu_has_avx512_ds4()) {
        ds4_iq1s_gu_rows_avx512(gate_w, up_w, row_bytes, n_cols, acts, n_tok, out_ff, r0, r1, swiglu_lim);
        return;
    }
    const int nb = n_cols / 256;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* grow = gate_w + (size_t) r * row_bytes;
        const uint8_t* urow = up_w + (size_t) r * row_bytes;
        for (int t = 0; t < n_tok; ++t) {
            const float g = ds4_iq1s_dot_q8k_avx2(grow, nb, acts[t]);
            const float u = ds4_iq1s_dot_q8k_avx2(urow, nb, acts[t]);
            out_ff[t][r] = ds4_swiglu_asym(g, u, swiglu_lim);
        }
    }
}

/// Independent per-part (gate/up) mixed-type CPU expert row dispatch with P0-4 asymmetric SwiGLU clamp.
inline void ds4_mixed_gu_rows(int gu_type, const uint8_t* gate_w, const uint8_t* up_w, size_t row_bytes, int n_cols,
                              const own::iq_ggml::block_q8_K* const* acts, int n_tok, float* const* out_ff,
                              int r0, int r1, float swiglu_lim = 10.0f) noexcept {
    if (gu_type == own::cpu::traits::ty::IQ1_S) {
        ds4_iq1s_gu_rows(gate_w, up_w, row_bytes, n_cols, acts, n_tok, out_ff, r0, r1, swiglu_lim);
        return;
    }
    if (cpu_has_avx512_ds4() && ds4_iq512_type_supported(gu_type)) {
        ds4_iq512_gu_rows_avx512(gu_type, gate_w, up_w, row_bytes, n_cols, acts, n_tok, out_ff, r0, r1, swiglu_lim);
        return;
    }
    const auto dot = own::cpu::traits::dot_fn(gu_type);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* grow = gate_w + (size_t) r * row_bytes;
        const uint8_t* urow = up_w + (size_t) r * row_bytes;
        for (int t = 0; t < n_tok; ++t) {
            float g = 0.0f, u = 0.0f;
            dot(n_cols, &g, 0, grow, 0, acts[t], 0, 1);
            dot(n_cols, &u, 0, urow, 0, acts[t], 0, 1);
            out_ff[t][r] = ds4_swiglu_asym(g, u, swiglu_lim);
        }
    }
}

/// Independent per-part (down) mixed-type CPU expert row dispatch.
inline void ds4_mixed_dot_rows(int d_type, const uint8_t* w, size_t row_bytes, int n_cols,
                               const own::iq_ggml::block_q8_K* const* acts, int n_tok, float* const* out,
                               int r0, int r1) noexcept {
    if (d_type == own::cpu::traits::ty::IQ1_S) {
        ds4_iq1s_dot_rows(w, row_bytes, n_cols, acts, n_tok, out, r0, r1);
        return;
    }
    if (cpu_has_avx512_ds4() && ds4_iq512_type_supported(d_type)) {
        ds4_iq512_dot_rows_avx512(d_type, w, row_bytes, n_cols, acts, n_tok, out, r0, r1);
        return;
    }
    const auto dot = own::cpu::traits::dot_fn(d_type);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * row_bytes;
        for (int t = 0; t < n_tok; ++t) {
            dot(n_cols, &out[t][r], 0, row, 0, acts[t], 0, 1);
        }
    }
}

}  // namespace archi_own::ds4_cpu
