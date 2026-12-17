// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// engine_ds4/app/architec_ds4_quant.cpp - Phase XT-4 Step 2:
//   Pure-MIT, zero-dependency, multi-threaded CPU quantizer converting MXFP4 (GGML_TYPE_MXFP4 = 39)
//   DSpark routed expert tensors into GGML_TYPE_IQ2_XXS (16), GGML_TYPE_IQ1_S (19) or GGML_TYPE_IQ2_S (22) using the exact
//   GGUF codebook tables in `own/kernels/iq_ggml_grids_mit.hpp`.
//
// Compiled with generic x86-64-v3 flags (0 AVX-512 instructions, 0 SYCL dependency).
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "kernels/iq_ggml_grids_mit.hpp"
#include "kernels/cpu/gguf_cpu_traits_b70.hpp"
#include "ds4/kernels/mxfp4_b70.hpp"

namespace {

using namespace own::iq_ggml;
using namespace archi_own::ds4_mxfp4;

// ---- IEEE-754 FP32 <-> FP16 exact helpers (zero external deps) --------------------------------------------------

inline uint16_t fp32_to_fp16(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t) ((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        mant |= 0x00800000u;
        const uint32_t shift = (uint32_t) (14 - exp);
        uint32_t half_m = mant >> shift;
        if ((mant >> (shift - 1u)) & 1u) ++half_m;
        return (uint16_t) (sign | half_m);
    }
    if (exp >= 31) {
        return (uint16_t) (sign | 0x7BFFu);  // clamp finite max (65504.0) to avoid Inf weights
    }
    uint32_t half_m = (mant + 0x00001000u) >> 13;
    if (half_m >= 0x0400u) {
        half_m = 0;
        ++exp;
        if (exp >= 31) return (uint16_t) (sign | 0x7BFFu);
    }
    return (uint16_t) (sign | ((uint32_t) exp << 10) | half_m);
}

inline float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | ((uint32_t) (e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline int popcount8(uint32_t x) noexcept {
    int c = 0;
    while (x) {
        x &= (x - 1u);
        ++c;
    }
    return c;
}

// ---- Precomputed tables for IQ2_XXS (256 grid entries) & IQ1_S (2048 grid entries + 3^8 LUT) --------------------

struct Iq2XxsTables {
    float g[256][8];
    float norm2[256];
    float inv_norm[256];

    Iq2XxsTables() {
        for (int i = 0; i < 256; ++i) {
            const uint64_t word = iq2xxs_grid[i];
            float n2 = 0.0f;
            for (int j = 0; j < 8; ++j) {
                const float v = (float) (uint8_t) ((word >> (8 * j)) & 0xFFu);
                g[i][j] = v;
                n2 += v * v;
            }
            norm2[i] = n2;
            inv_norm[i] = (n2 > 0.0f) ? (1.0f / std::sqrt(n2)) : 0.0f;
        }
    }
};

struct Iq1STables {
    static constexpr int kPow3 = 6561;  // 3^8
    static constexpr int kTopK = 8;

    int8_t g_q[2048][8];      // val in {0, 1, 2} (matching dq_iq1_s: (val + delta) where delta = -1 +- 0.125)
    float g_m[2048][8];       // centered {-1, 0, +1}
    uint16_t topk[kPow3][kTopK];

    Iq1STables() {
        for (int i = 0; i < 2048; ++i) {
            const uint32_t word = iq1s_grid_gpu[i];
            const uint32_t g0 = word & 0x0F0F0F0Fu;
            const uint32_t g1 = (word >> 4) & 0x0F0F0F0Fu;
            for (int j = 0; j < 4; ++j) {
                const int8_t v0 = (int8_t) ((g0 >> (8 * j)) & 0xFFu);
                const int8_t v1 = (int8_t) ((g1 >> (8 * j)) & 0xFFu);
                g_q[i][j] = v0;
                g_q[i][j + 4] = v1;
                g_m[i][j] = (float) v0 - 1.0f;
                g_m[i][j + 4] = (float) v1 - 1.0f;
            }
        }
        // Build O(1) 3^8 -> top-8 nearest IQ1_S grid index lookup table (~20 ms once at startup).
        // Use explicit packed `(dist << 12) | idx` + std::partial_sort to stay immune to aggressive loop-shift opts.
        std::vector<uint32_t> scored(2048);
        int8_t vec[8];
        for (int key = 0; key < kPow3; ++key) {
            int t = key;
            for (int j = 0; j < 8; ++j) {
                vec[j] = (int8_t) (t % 3);  // 0, 1, 2
                t /= 3;
            }
            for (int i = 0; i < 2048; ++i) {
                uint32_t dist = 0u;
                for (int j = 0; j < 8; ++j) {
                    const int diff = (int) vec[j] - (int) g_q[i][j];
                    dist += (uint32_t) (diff * diff);
                }
                scored[(size_t) i] = (dist << 12) | (uint32_t) i;
            }
            std::partial_sort(scored.begin(), scored.begin() + kTopK, scored.end());
            for (int k = 0; k < kTopK; ++k) {
                topk[key][k] = (uint16_t) (scored[(size_t) k] & 0x7FFu);
            }
        }
    }
};

// IQ2_S (type 22, 2.5625 bpw): 1024-entry grid (10-bit index), free 8-bit signs per 8-vector, 4-bit scale per 16 elems.
// SoA grid layout lets one 8-vector's dot products against ALL 1024 grid points be computed in a single vectorised sweep.
struct Iq2STables {
    alignas(32) float g_soa[8][1024];
    alignas(32) float norm2[1024];
    float grid_rms;

    Iq2STables() {
        double tot = 0.0;
        for (int i = 0; i < 1024; ++i) {
            const uint64_t word = iq2s_grid[i];
            float n2 = 0.0f;
            for (int j = 0; j < 8; ++j) {
                const float v = (float) (uint8_t) ((word >> (8 * j)) & 0xFFu);
                g_soa[j][i] = v;
                n2 += v * v;
            }
            norm2[i] = n2;
            tot += (double) n2;
        }
        grid_rms = (float) std::sqrt(tot / (1024.0 * 8.0));
    }
};

// Per-thread scratch: cached dots[1024] for each of the 32 eight-element vectors of a 256-element block.
struct Iq2SScratch {
    alignas(32) float dots[32][1024];
};

// ---- Exact CPU dequantizers matching `own/kernels/iq_dequant_b70.hpp` 1:1 (for self-test & SNR audit) ----------

inline void dequant_block_iq2_xxs_ref(const block_iq2_xxs& blk, float out[QK_K]) noexcept {
    const float d_base = fp16_to_fp32(blk.d);
    for (int ib = 0; ib < 8; ++ib) {
        const uint16_t* q2 = blk.qs + 4 * ib;
        const uint32_t aux32 = (uint32_t) q2[2] | ((uint32_t) q2[3] << 16);
        const float d = d_base * (0.5f + (float) (aux32 >> 28)) * 0.25f;
        for (int il = 0; il < 4; ++il) {
            const uint8_t aux8 = (uint8_t) (q2[il / 2] >> (8 * (il % 2)));
            const uint64_t grid = iq2xxs_grid[aux8];
            const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * il)) & 127u];
            float* y = out + 32 * ib + 8 * il;
            for (int j = 0; j < 8; ++j) {
                const float gval = (float) (uint8_t) ((grid >> (8 * j)) & 0xFFu);
                y[j] = d * gval * ((signs & (1u << j)) ? -1.0f : 1.0f);
            }
        }
    }
}

inline void dequant_block_iq1_s_ref(const block_iq1_s& blk, float out[QK_K]) noexcept {
    const float d_base = fp16_to_fp32(blk.d);
    for (int ib = 0; ib < 8; ++ib) {
        const uint16_t qh = blk.qh[ib];
        const float d = d_base * (float) (2 * ((qh >> 12) & 7) + 1);
        const float delta = (qh & 0x8000u) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
        for (int il = 0; il < 4; ++il) {
            const uint32_t idx = (uint32_t) blk.qs[4 * ib + il] | ((((uint32_t) qh >> (3 * il)) & 7u) << 8);
            const uint32_t g = iq1s_grid_gpu[idx];
            const uint32_t g0 = g & 0x0F0F0F0Fu;
            const uint32_t g1 = (g >> 4) & 0x0F0F0F0Fu;
            float* y = out + 32 * ib + 8 * il;
            for (int j = 0; j < 4; ++j) {
                y[j] = d * ((float) (int8_t) ((g0 >> (8 * j)) & 0xFFu) + delta);
                y[j + 4] = d * ((float) (int8_t) ((g1 >> (8 * j)) & 0xFFu) + delta);
            }
        }
    }
}

inline void dequant_block_iq2_s_ref(const block_iq2_s& blk, float out[QK_K]) noexcept {
    // 1:1 with `dq_iq2_s` in own/kernels/iq_dequant_b70.hpp.
    const float d_base = fp16_to_fp32(blk.d);
    for (int ib = 0; ib < 8; ++ib) {
        for (int il = 0; il < 4; ++il) {
            const uint32_t idx = (uint32_t) blk.qs[4 * ib + il] | (((uint32_t) blk.qh[ib] << (8 - 2 * il)) & 0x300u);
            const uint64_t grid = iq2s_grid[idx];
            const uint32_t s4 = ((uint32_t) blk.scales[ib] >> (4 * (il / 2))) & 0xFu;
            const float d = d_base * (0.5f + (float) s4) * 0.25f;
            const uint32_t signs = blk.qs[QK_K / 8 + 4 * ib + il];
            float* y = out + 32 * ib + 8 * il;
            for (int j = 0; j < 8; ++j) {
                const float gval = (float) (uint8_t) ((grid >> (8 * j)) & 0xFFu);
                y[j] = d * gval * ((signs & (1u << j)) ? -1.0f : 1.0f);
            }
        }
    }
}

// ---- High-SNR L2-optimal block quantizers -----------------------------------------------------------------------

inline void quantize_block_iq2_xxs(const float x[QK_K], block_iq2_xxs& out, const Iq2XxsTables& tbl) noexcept {
    // Helper: pick exact L2-optimal (grid_idx, sign7) for an 8-element vector under a fixed scale `d_sub`:
    //   minimize ||v - d_sub * sign * g_i||^2  <=>  maximize  2 * d_sub * eff_dot(i) - d_sub^2 * ||g_i||^2
    auto find_best_for_scale = [&](const float a[8], uint32_t neg_mask, bool odd_parity, float d_sub,
                                   uint8_t& out_idx, uint8_t& out_s7, float& out_dot) {
        const float d2 = d_sub * d_sub;
        const float two_d = 2.0f * d_sub;
        float best_obj = -1e38f;
        int best_i = 0;
        float best_dot = 0.0f;
        int best_flip = 0;
        if (!odd_parity) {
            for (int i = 0; i < 256; ++i) {
                const float* gi = tbl.g[i];
                const float dot = a[0] * gi[0] + a[1] * gi[1] + a[2] * gi[2] + a[3] * gi[3] +
                                  a[4] * gi[4] + a[5] * gi[5] + a[6] * gi[6] + a[7] * gi[7];
                const float obj = two_d * dot - d2 * tbl.norm2[i];
                if (obj > best_obj) {
                    best_obj = obj;
                    best_i = i;
                    best_dot = dot;
                }
            }
            out_idx = (uint8_t) best_i;
            out_s7 = (uint8_t) (neg_mask & 127u);
        } else {
            for (int i = 0; i < 256; ++i) {
                const float* gi = tbl.g[i];
                float dot = 0.0f;
                float min_p = std::numeric_limits<float>::max();
                int min_j = 0;
                for (int j = 0; j < 8; ++j) {
                    const float p = a[j] * gi[j];
                    dot += p;
                    if (p < min_p) {
                        min_p = p;
                        min_j = j;
                    }
                }
                const float eff_dot = dot - 2.0f * min_p;
                const float obj = two_d * eff_dot - d2 * tbl.norm2[i];
                if (obj > best_obj) {
                    best_obj = obj;
                    best_i = i;
                    best_dot = eff_dot;
                    best_flip = min_j;
                }
            }
            out_idx = (uint8_t) best_i;
            out_s7 = (uint8_t) ((neg_mask ^ (1u << best_flip)) & 127u);
        }
        out_dot = best_dot;
    };

    float abs_v[8][4][8];
    uint32_t neg_m[8][4];
    bool odd_p[8][4];
    uint8_t grid_idx[8][4];
    uint8_t sign7[8][4];
    float sb_dot[8];
    float sb_n2[8];
    float sb_scale[8];
    float max_scale = 0.0f;

    // Pass 1: Estimate initial shared subblock scale via RMS + 1-step exact L2 refinement across all 4 vectors
    for (int ib = 0; ib < 8; ++ib) {
        float sum2 = 0.0f;
        for (int il = 0; il < 4; ++il) {
            const float* v = x + 32 * ib + 8 * il;
            uint32_t nm = 0u;
            for (int j = 0; j < 8; ++j) {
                sum2 += v[j] * v[j];
                if (v[j] < 0.0f) {
                    nm |= (1u << j);
                    abs_v[ib][il][j] = -v[j];
                } else {
                    abs_v[ib][il][j] = v[j];
                }
            }
            neg_m[ib][il] = nm;
            odd_p[ib][il] = (popcount8(nm) & 1) != 0;
        }
        const float rms = std::sqrt(sum2 * (1.0f / 32.0f));
        if (rms <= 1e-30f) {
            sb_dot[ib] = 0.0f;
            sb_n2[ib] = 0.0f;
            sb_scale[ib] = 0.0f;
            for (int il = 0; il < 4; ++il) { grid_idx[ib][il] = 0; sign7[ib][il] = 0; }
            continue;
        }
        // Typical IQ2_XXS grid entry RMS is ~24.0; try initial scale and refine 2x
        float s_cur = rms / 24.0f;
        float sum_dot = 0.0f, sum_n2 = 0.0f;
        for (int it = 0; it < 2; ++it) {
            sum_dot = 0.0f;
            sum_n2 = 0.0f;
            for (int il = 0; il < 4; ++il) {
                float d_i = 0.0f;
                find_best_for_scale(abs_v[ib][il], neg_m[ib][il], odd_p[ib][il], s_cur,
                                    grid_idx[ib][il], sign7[ib][il], d_i);
                if (d_i > 0.0f) sum_dot += d_i;
                sum_n2 += tbl.norm2[grid_idx[ib][il]];
            }
            if (sum_n2 > 0.0f && sum_dot > 0.0f) s_cur = sum_dot / sum_n2;
        }
        sb_dot[ib] = sum_dot;
        sb_n2[ib] = sum_n2;
        sb_scale[ib] = s_cur;
        if (s_cur > max_scale) max_scale = s_cur;
    }

    if (max_scale <= 0.0f) {
        std::memset(&out, 0, sizeof(out));
        return;
    }

    // Pass 2: Optimize super-block FP16 scale `d` + 8 per-subblock 4-bit scales `ls[ib] in [0..15]`.
    // Exact dequant subblock scale: d_sub = d * (0.5 + ls) * 0.25.
    const float d_init = max_scale / (15.5f * 0.25f);
    float best_d = d_init;
    int best_ls[8] = {0};
    float best_obj = -1e38f;

    constexpr float kCandMults[9] = {0.82f, 0.88f, 0.93f, 0.97f, 1.00f, 1.03f, 1.07f, 1.12f, 1.18f};
    for (float mult : kCandMults) {
        float d = d_init * mult;
        int ls[8];
        for (int iter = 0; iter < 2; ++iter) {
            const float inv_025d = (d > 1e-30f) ? (4.0f / d) : 0.0f;
            float num = 0.0f;
            float den = 0.0f;
            for (int ib = 0; ib < 8; ++ib) {
                int l = (int) std::lround(sb_scale[ib] * inv_025d - 0.5f);
                l = std::clamp(l, 0, 15);
                ls[ib] = l;
                const float f = (0.5f + (float) l) * 0.25f;
                num += sb_dot[ib] * f;
                den += sb_n2[ib] * f * f;
            }
            if (den > 0.0f) d = num / den;
        }
        const uint16_t dh = fp32_to_fp16(d);
        const float df = fp16_to_fp32(dh);
        float obj = 0.0f;
        for (int ib = 0; ib < 8; ++ib) {
            const float d_sub = df * (0.5f + (float) ls[ib]) * 0.25f;
            obj += 2.0f * sb_dot[ib] * d_sub - sb_n2[ib] * d_sub * d_sub;
        }
        if (obj > best_obj) {
            best_obj = obj;
            best_d = df;
            for (int ib = 0; ib < 8; ++ib) best_ls[ib] = ls[ib];
        }
    }

    // Pass 3: Re-select exact L2-optimal grid entries & signs under the final quantized `d_sub`!
    out.d = fp32_to_fp16(best_d);
    const float df = fp16_to_fp32(out.d);
    for (int ib = 0; ib < 8; ++ib) {
        const float d_sub = df * (0.5f + (float) best_ls[ib]) * 0.25f;
        for (int il = 0; il < 4; ++il) {
            float d_dummy = 0.0f;
            find_best_for_scale(abs_v[ib][il], neg_m[ib][il], odd_p[ib][il], d_sub,
                                grid_idx[ib][il], sign7[ib][il], d_dummy);
        }
        uint16_t* q2 = out.qs + 4 * ib;
        q2[0] = (uint16_t) grid_idx[ib][0] | ((uint16_t) grid_idx[ib][1] << 8);
        q2[1] = (uint16_t) grid_idx[ib][2] | ((uint16_t) grid_idx[ib][3] << 8);
        const uint32_t aux32 = ((uint32_t) (sign7[ib][0] & 127u)) |
                               ((uint32_t) (sign7[ib][1] & 127u) << 7) |
                               ((uint32_t) (sign7[ib][2] & 127u) << 14) |
                               ((uint32_t) (sign7[ib][3] & 127u) << 21) |
                               ((uint32_t) (best_ls[ib] & 15) << 28);
        q2[2] = (uint16_t) (aux32 & 0xFFFFu);
        q2[3] = (uint16_t) (aux32 >> 16);
    }
}

inline uint16_t iq1s_find_best_grid8(const float v[8], float d_sub, float delta,
                                     const Iq1STables& tbl, float& out_err) noexcept {
    const float inv_d = (d_sub > 1e-30f) ? (1.0f / d_sub) : 0.0f;
    int key = 0;
    int p3 = 1;
    for (int j = 0; j < 8; ++j) {
        const float qf = v[j] * inv_d - delta;  // target in {0, 1, 2}
        const int qi = (qf < 0.5f) ? 0 : ((qf > 1.5f) ? 2 : 1);
        key += qi * p3;
        p3 *= 3;
    }
    uint16_t best_idx = tbl.topk[key][0];
    float best_e = std::numeric_limits<float>::max();
    for (int k = 0; k < Iq1STables::kTopK; ++k) {
        const uint16_t idx = tbl.topk[key][k];
        const int8_t* gq = tbl.g_q[idx];
        float e = 0.0f;
        for (int j = 0; j < 8; ++j) {
            const float diff = v[j] - d_sub * ((float) gq[j] + delta);
            e += diff * diff;
        }
        if (e < best_e) {
            best_e = e;
            best_idx = idx;
        }
    }
    out_err = best_e;
    return best_idx;
}

inline void quantize_block_iq1_s(const float x[QK_K], block_iq1_s& out, const Iq1STables& tbl) noexcept {
    // 1. Estimate optimal continuous scale & delta sign per 32-element subblock
    float sb_scale[8];
    uint8_t sb_dsign[8];
    float max_scale = 0.0f;

    for (int ib = 0; ib < 8; ++ib) {
        const float* xb = x + 32 * ib;
        float sum2 = 0.0f;
        for (int j = 0; j < 32; ++j) sum2 += xb[j] * xb[j];
        const float rms = std::sqrt(sum2 * (1.0f / 32.0f));
        if (rms <= 1e-30f) {
            sb_scale[ib] = 0.0f;
            sb_dsign[ib] = 0u;
            continue;
        }
        float best_err = std::numeric_limits<float>::max();
        float best_s = rms;
        uint8_t best_ds = 0u;
        constexpr float kScMult[4] = {0.80f, 1.00f, 1.25f, 1.55f};
        for (uint8_t ds = 0; ds < 2; ++ds) {
            const float delta = ds ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
            for (float m : kScMult) {
                const float s_try = rms * m;
                float num = 0.0f;
                float den = 0.0f;
                uint16_t idxs[4];
                for (int il = 0; il < 4; ++il) {
                    float e_dummy = 0.0f;
                    idxs[il] = iq1s_find_best_grid8(xb + 8 * il, s_try, delta, tbl, e_dummy);
                    const int8_t* gq = tbl.g_q[idxs[il]];
                    const float* v = xb + 8 * il;
                    for (int j = 0; j < 8; ++j) {
                        const float w = (float) gq[j] + delta;
                        num += v[j] * w;
                        den += w * w;
                    }
                }
                const float s_opt = (den > 0.0f && num > 0.0f) ? (num / den) : s_try;
                float err = 0.0f;
                for (int il = 0; il < 4; ++il) {
                    const int8_t* gq = tbl.g_q[idxs[il]];
                    const float* v = xb + 8 * il;
                    for (int j = 0; j < 8; ++j) {
                        const float diff = v[j] - s_opt * ((float) gq[j] + delta);
                        err += diff * diff;
                    }
                }
                if (err < best_err) {
                    best_err = err;
                    best_s = s_opt;
                    best_ds = ds;
                }
            }
        }
        sb_scale[ib] = best_s;
        sb_dsign[ib] = best_ds;
        if (best_s > max_scale) max_scale = best_s;
    }

    if (max_scale <= 0.0f) {
        std::memset(&out, 0, sizeof(out));
        return;
    }

    // 2. Fit shared FP16 super-block scale `d` + 8 3-bit scales `ls[ib] in [0..7]` (factor = 2*ls + 1)
    const float d_init = max_scale / 15.0f;
    float best_d = d_init;
    int best_ls[8] = {0};
    float best_s_err = std::numeric_limits<float>::max();

    constexpr float kDMult[7] = {0.75f, 0.85f, 0.93f, 1.00f, 1.08f, 1.18f, 1.30f};
    for (float dm : kDMult) {
        float d = d_init * dm;
        int ls[8];
        for (int iter = 0; iter < 2; ++iter) {
            float num = 0.0f;
            float den = 0.0f;
            for (int ib = 0; ib < 8; ++ib) {
                int l = (d > 1e-30f) ? (int) std::lround((sb_scale[ib] / d - 1.0f) * 0.5f) : 0;
                l = std::clamp(l, 0, 7);
                ls[ib] = l;
                const float f = (float) (2 * l + 1);
                num += sb_scale[ib] * f;
                den += f * f;
            }
            if (den > 0.0f) d = num / den;
        }
        const float df = fp16_to_fp32(fp32_to_fp16(d));
        float serr = 0.0f;
        for (int ib = 0; ib < 8; ++ib) {
            const float diff = sb_scale[ib] - df * (float) (2 * ls[ib] + 1);
            serr += diff * diff;
        }
        if (serr < best_s_err) {
            best_s_err = serr;
            best_d = df;
            for (int ib = 0; ib < 8; ++ib) best_ls[ib] = ls[ib];
        }
    }

    // 3. Final exact grid + delta re-assignment under the quantized FP16 `d` and `best_ls[ib]`
    out.d = fp32_to_fp16(best_d);
    const float df = fp16_to_fp32(out.d);
    for (int ib = 0; ib < 8; ++ib) {
        const float d_sub = df * (float) (2 * best_ls[ib] + 1);
        uint16_t best_idxs[4] = {0, 0, 0, 0};
        uint8_t best_ds = sb_dsign[ib];
        float best_err = std::numeric_limits<float>::max();
        for (uint8_t ds = 0; ds < 2; ++ds) {
            const float delta = ds ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
            uint16_t cur_idxs[4];
            float tot_e = 0.0f;
            for (int il = 0; il < 4; ++il) {
                float e = 0.0f;
                cur_idxs[il] = iq1s_find_best_grid8(x + 32 * ib + 8 * il, d_sub, delta, tbl, e);
                tot_e += e;
            }
            if (tot_e < best_err) {
                best_err = tot_e;
                best_ds = ds;
                for (int il = 0; il < 4; ++il) best_idxs[il] = cur_idxs[il];
            }
        }
        uint16_t qh = (uint16_t) ((best_ls[ib] & 7) << 12) | (best_ds ? 0x8000u : 0u);
        for (int il = 0; il < 4; ++il) {
            out.qs[4 * ib + il] = (uint8_t) (best_idxs[il] & 0xFFu);
            qh |= (uint16_t) (((best_idxs[il] >> 8) & 7u) << (3 * il));
        }
        out.qh[ib] = qh;
    }
}

// ---- IQ2_S L2-optimal block quantizer (cached dots[1024], 3 passes) ---------------------------------------------------
//   Error for a fixed scale d_sub and sign-matched |v|:  ||v||^2 - (2*d_sub*dot_i - d_sub^2*||g_i||^2)
//   -> maximise obj_i = 2*d_sub*dots[i] - d_sub^2*norm2[i]  over all 1024 grid points (signs are free: sign(v)).

inline void iq2s_dots(const float a[8], const Iq2STables& t, float* __restrict dots) noexcept {
    const float* __restrict g0 = t.g_soa[0];
    const float* __restrict g1 = t.g_soa[1];
    const float* __restrict g2 = t.g_soa[2];
    const float* __restrict g3 = t.g_soa[3];
    const float* __restrict g4 = t.g_soa[4];
    const float* __restrict g5 = t.g_soa[5];
    const float* __restrict g6 = t.g_soa[6];
    const float* __restrict g7 = t.g_soa[7];
    for (int i = 0; i < 1024; ++i) {
        dots[i] = a[0] * g0[i] + a[1] * g1[i] + a[2] * g2[i] + a[3] * g3[i] +
                  a[4] * g4[i] + a[5] * g5[i] + a[6] * g6[i] + a[7] * g7[i];
    }
}

// Deterministic argmax (8 lanes, strict '>' per lane, ties -> smaller index).
inline float iq2s_argmax(const float* dots, const float* n2, float two_d, float d2, int& best_i) noexcept {
    float bv[8];
    int bi[8];
    for (int k = 0; k < 8; ++k) { bv[k] = -1e38f; bi[k] = k; }
    for (int i = 0; i < 1024; i += 8) {
        for (int k = 0; k < 8; ++k) {
            const float o = two_d * dots[i + k] - d2 * n2[i + k];
            if (o > bv[k]) { bv[k] = o; bi[k] = i + k; }
        }
    }
    float v = bv[0];
    int ix = bi[0];
    for (int k = 1; k < 8; ++k) {
        if (bv[k] > v || (bv[k] == v && bi[k] < ix)) { v = bv[k]; ix = bi[k]; }
    }
    best_i = ix;
    return v;
}

inline void quantize_block_iq2_s(const float x[QK_K], block_iq2_s& out, const Iq2STables& tbl,
                                 Iq2SScratch& sc) noexcept {
    std::memset(&out, 0, sizeof(out));
    uint8_t sgn[32];
    float half_sum2[16];
    float total2 = 0.0f;
    for (int hh = 0; hh < 16; ++hh) half_sum2[hh] = 0.0f;
    for (int v = 0; v < 32; ++v) {
        const float* xv = x + 8 * v;
        float a[8];
        uint32_t s = 0u;
        float s2 = 0.0f;
        for (int j = 0; j < 8; ++j) {
            if (xv[j] < 0.0f) { s |= (1u << j); a[j] = -xv[j]; } else { a[j] = xv[j]; }
            s2 += xv[j] * xv[j];
        }
        sgn[v] = (uint8_t) s;
        half_sum2[v / 2] += s2;
        total2 += s2;
        iq2s_dots(a, tbl, sc.dots[v]);
    }
    if (!(total2 > 1e-30f)) return;  // all-zero block: d = 0, everything dequantizes to 0

    // Pass 1: per 16-element half-subblock initial scale + 3 closed-form refinement iterations.
    float hs[16];
    int hidx[16][2];
    float max_s = 0.0f;
    for (int hh = 0; hh < 16; ++hh) {
        hidx[hh][0] = hidx[hh][1] = 0;
        const float rms = std::sqrt(half_sum2[hh] * (1.0f / 16.0f));
        if (rms <= 1e-30f) { hs[hh] = 0.0f; continue; }
        float s = rms / tbl.grid_rms;
        for (int it = 0; it < 3; ++it) {
            float sd = 0.0f, sn = 0.0f;
            for (int k = 0; k < 2; ++k) {
                int bi = 0;
                iq2s_argmax(sc.dots[2 * hh + k], tbl.norm2, 2.0f * s, s * s, bi);
                hidx[hh][k] = bi;
                sd += sc.dots[2 * hh + k][bi];
                sn += tbl.norm2[bi];
            }
            if (sd > 0.0f && sn > 0.0f) s = sd / sn;
        }
        hs[hh] = s;
        if (s > max_s) max_s = s;
    }
    if (!(max_s > 0.0f)) return;

    // Pass 2: choose the FP16-representable super-block scale d (d_sub = d * (0.5 + s4) * 0.25, s4 in 0..15).
    const float d_init = max_s * 4.0f / 15.5f;
    constexpr float kMult[9] = {0.80f, 0.86f, 0.92f, 0.96f, 1.00f, 1.04f, 1.09f, 1.15f, 1.22f};
    float best_d = fp16_to_fp32(fp32_to_fp16(d_init));
    float best_obj = -1e38f;
    for (float m : kMult) {
        const float d = fp16_to_fp32(fp32_to_fp16(d_init * m));
        if (!(d > 0.0f)) continue;
        float obj = 0.0f;
        for (int hh = 0; hh < 16; ++hh) {
            if (!(hs[hh] > 0.0f)) continue;
            int s4 = (int) (4.0f * hs[hh] / d);
            s4 = s4 < 0 ? 0 : (s4 > 15 ? 15 : s4);
            const float d_sub = d * (0.5f + (float) s4) * 0.25f;
            for (int k = 0; k < 2; ++k) {
                const int bi = hidx[hh][k];
                obj += 2.0f * d_sub * sc.dots[2 * hh + k][bi] - d_sub * d_sub * tbl.norm2[bi];
            }
        }
        if (obj > best_obj) { best_obj = obj; best_d = d; }
    }
    if (!(best_d > 0.0f)) return;

    // Pass 3: under the quantized d, exhaustive s4 in 0..15 with exact optimal grid re-selection per vector.
    out.d = fp32_to_fp16(best_d);
    for (int hh = 0; hh < 16; ++hh) {
        float h_best = -1e38f;
        int h_s4 = 0;
        int h_idx[2] = {0, 0};
        for (int s4 = 0; s4 < 16; ++s4) {
            const float d_sub = best_d * (0.5f + (float) s4) * 0.25f;
            const float two_d = 2.0f * d_sub, d2 = d_sub * d_sub;
            int i0 = 0, i1 = 0;
            const float o = iq2s_argmax(sc.dots[2 * hh], tbl.norm2, two_d, d2, i0) +
                            iq2s_argmax(sc.dots[2 * hh + 1], tbl.norm2, two_d, d2, i1);
            if (o > h_best) { h_best = o; h_s4 = s4; h_idx[0] = i0; h_idx[1] = i1; }
        }
        const int ib = hh / 2, half = hh % 2;
        out.scales[ib] = (uint8_t) (out.scales[ib] | (h_s4 << (4 * half)));
        for (int k = 0; k < 2; ++k) {
            const int il = 2 * half + k;
            const uint32_t idx = (uint32_t) h_idx[k];
            out.qs[4 * ib + il] = (uint8_t) (idx & 0xFFu);
            out.qh[ib] = (uint8_t) (out.qh[ib] | (((idx >> 8) & 3u) << (2 * il)));
            out.qs[QK_K / 8 + 4 * ib + il] = sgn[4 * ib + il];
        }
    }
}

// ---- Self-test: verify exact roundtrip SNR & bit layout against `dq_iq2_xxs` / `dq_iq1_s` -----------------------

int run_selftest() {
    const Iq2XxsTables tbl2{};
    const Iq1STables tbl1{};
    const auto tbl2s_p = std::make_unique<Iq2STables>();
    const Iq2STables& tbl2s = *tbl2s_p;
    const auto sc2s = std::make_unique<Iq2SScratch>();

    constexpr uint32_t kRows = 32;
    constexpr uint32_t kCols = 512;  // 2 blocks of 256 per row
    std::vector<float> src(kRows * kCols);
    uint32_t rng = 0x20261217u;
    auto next_f = [&]() -> float {
        // Box-Muller approximate Gaussian via sum of 4 uniforms
        float s = 0.0f;
        for (int k = 0; k < 4; ++k) {
            rng = rng * 1664525u + 1013904223u;
            s += (float) ((rng >> 8) & 0xFFFFFFu) / (float) 0x1000000u - 0.5f;
        }
        return s * 0.15f;
    };
    for (float& v : src) v = next_f();

    // First quantize to MXFP4 and dequantize (exact pipeline used on DSpark)
    const size_t mxfp4_rb = mxfp4_row_bytes(kCols);
    std::vector<uint8_t> mx(kRows * mxfp4_rb);
    std::vector<float> ref(kRows * kCols);
    for (uint32_t r = 0; r < kRows; ++r) {
        quantize_row_mxfp4_cpu(src.data() + (size_t) r * kCols, mx.data() + (size_t) r * mxfp4_rb, kCols);
        dequantize_row_mxfp4_cpu(mx.data() + (size_t) r * mxfp4_rb, ref.data() + (size_t) r * kCols, kCols);
    }

    auto eval_type = [&](int32_t dst_type, const char* name, double min_cos) -> bool {
        const size_t nblk = kCols / QK_K;
        double dot = 0.0, na = 0.0, nb = 0.0, err2 = 0.0;
        std::vector<float> dec(kCols);
        for (uint32_t r = 0; r < kRows; ++r) {
            const float* row = ref.data() + (size_t) r * kCols;
            if (dst_type == 16) {
                std::vector<block_iq2_xxs> qrow(nblk);
                for (size_t b = 0; b < nblk; ++b) quantize_block_iq2_xxs(row + b * QK_K, qrow[b], tbl2);
                for (size_t b = 0; b < nblk; ++b) dequant_block_iq2_xxs_ref(qrow[b], dec.data() + b * QK_K);
                // Cross-check against own::cpu::traits::to_float(16, ...)
                std::vector<float> dec_traits(kCols);
                own::cpu::traits::to_float(16, qrow.data(), dec_traits.data(), (int64_t) kCols);
                for (uint32_t c = 0; c < kCols; ++c) {
                    if (std::fabs(dec[c] - dec_traits[c]) > 1e-6f) {
                        std::fprintf(stderr, "FAIL: %s ref vs traits mismatch at c=%u (%g vs %g)\n",
                                     name, c, dec[c], dec_traits[c]);
                        return false;
                    }
                }
            } else if (dst_type == 22) {
                std::vector<block_iq2_s> qrow(nblk);
                for (size_t b = 0; b < nblk; ++b) quantize_block_iq2_s(row + b * QK_K, qrow[b], tbl2s, *sc2s);
                for (size_t b = 0; b < nblk; ++b) dequant_block_iq2_s_ref(qrow[b], dec.data() + b * QK_K);
                std::vector<float> dec_traits(kCols);
                own::cpu::traits::to_float(22, qrow.data(), dec_traits.data(), (int64_t) kCols);
                for (uint32_t c = 0; c < kCols; ++c) {
                    if (std::fabs(dec[c] - dec_traits[c]) > 1e-6f) {
                        std::fprintf(stderr, "FAIL: %s ref vs traits mismatch at c=%u (%g vs %g)\n",
                                     name, c, dec[c], dec_traits[c]);
                        return false;
                    }
                }
            } else {
                std::vector<block_iq1_s> qrow(nblk);
                for (size_t b = 0; b < nblk; ++b) quantize_block_iq1_s(row + b * QK_K, qrow[b], tbl1);
                for (size_t b = 0; b < nblk; ++b) dequant_block_iq1_s_ref(qrow[b], dec.data() + b * QK_K);
                std::vector<float> dec_traits(kCols);
                own::cpu::traits::to_float(19, qrow.data(), dec_traits.data(), (int64_t) kCols);
                for (uint32_t c = 0; c < kCols; ++c) {
                    if (std::fabs(dec[c] - dec_traits[c]) > 1e-6f) {
                        std::fprintf(stderr, "FAIL: %s ref vs traits mismatch at c=%u (%g vs %g)\n",
                                     name, c, dec[c], dec_traits[c]);
                        return false;
                    }
                }
            }
            for (uint32_t c = 0; c < kCols; ++c) {
                const double a = row[c], b = dec[c];
                dot += a * b;
                na += a * a;
                nb += b * b;
                err2 += (a - b) * (a - b);
            }
        }
        const double cos_sim = dot / std::sqrt(na * nb);
        const double rel_l2 = std::sqrt(err2 / na);
        std::printf("[ds4-quant-selftest] %s: cos=%.6f rel_l2=%.6f (min_cos=%.3f)\n", name, cos_sim, rel_l2, min_cos);
        if (!(cos_sim >= min_cos)) {
            std::fprintf(stderr, "FAIL: %s cos_sim %.6f < %.3f\n", name, cos_sim, min_cos);
            return false;
        }
        return true;
    };

    if (!eval_type(16, "IQ2_XXS", 0.94)) return 1;
    if (!eval_type(19, "IQ1_S", 0.89)) return 1;
    if (!eval_type(22, "IQ2_S", 0.96)) return 1;
    std::printf("[ds4-quant-selftest] PASS\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool selftest = false;
    std::string in_path;
    std::string out_path;
    uint64_t in_offset = 0;
    uint64_t out_offset = 0;
    uint64_t n_rows = 0;
    uint32_t k_cols = 0;
    std::string dst_type_str;
    int threads = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* f) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", f);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--selftest") selftest = true;
        else if (a == "--in") in_path = need("--in");
        else if (a == "--out") out_path = need("--out");
        else if (a == "--in-offset") in_offset = std::strtoull(need("--in-offset").c_str(), nullptr, 10);
        else if (a == "--out-offset") out_offset = std::strtoull(need("--out-offset").c_str(), nullptr, 10);
        else if (a == "--rows") n_rows = std::strtoull(need("--rows").c_str(), nullptr, 10);
        else if (a == "--cols") k_cols = (uint32_t) std::strtoul(need("--cols").c_str(), nullptr, 10);
        else if (a == "--dst-type") dst_type_str = need("--dst-type");
        else if (a == "--threads") threads = std::atoi(need("--threads").c_str());
        else if (a == "--version") {
            std::printf("architec-ds4-quant-1.12.0\n");
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            return 2;
        }
    }

    if (selftest) return run_selftest();

    int32_t dst_type = 0;
    if (dst_type_str == "IQ2_XXS" || dst_type_str == "iq2_xxs" || dst_type_str == "16") dst_type = 16;
    else if (dst_type_str == "IQ1_S" || dst_type_str == "iq1_s" || dst_type_str == "19") dst_type = 19;
    else if (dst_type_str == "IQ2_S" || dst_type_str == "iq2_s" || dst_type_str == "22") dst_type = 22;
    else {
        std::fprintf(stderr, "Unsupported --dst-type '%s' (expected IQ2_XXS, IQ1_S or IQ2_S)\n", dst_type_str.c_str());
        return 2;
    }
    if (in_path.empty() || out_path.empty() || n_rows == 0 || k_cols == 0 || (k_cols % QK_K) != 0) {
        std::fprintf(stderr, "Invalid args: need --in --out --rows --cols (multiple of 256) --dst-type\n");
        return 2;
    }

    const int n_threads = (threads > 0) ? threads : (int) (std::max)(1u, std::thread::hardware_concurrency());
    const size_t src_rb = mxfp4_row_bytes(k_cols);
    const size_t nblk = k_cols / QK_K;
    const size_t dst_rb = (dst_type == 16) ? (nblk * sizeof(block_iq2_xxs))
                        : (dst_type == 22) ? (nblk * sizeof(block_iq2_s))
                                           : (nblk * sizeof(block_iq1_s));

    std::unique_ptr<Iq2XxsTables> tbl2;
    std::unique_ptr<Iq1STables> tbl1;
    std::unique_ptr<Iq2STables> tbl2s;
    if (dst_type == 16) tbl2 = std::make_unique<Iq2XxsTables>();
    else if (dst_type == 22) tbl2s = std::make_unique<Iq2STables>();
    else tbl1 = std::make_unique<Iq1STables>();

    std::ifstream fin(in_path, std::ios::binary);
    if (!fin) {
        std::fprintf(stderr, "Cannot open input file: %s\n", in_path.c_str());
        return 1;
    }
    std::fstream fout(out_path, std::ios::binary | std::ios::in | std::ios::out);
    if (!fout) {
        fout.clear();
        fout.open(out_path, std::ios::binary | std::ios::out);
    }
    if (!fout) {
        std::fprintf(stderr, "Cannot open output file: %s\n", out_path.c_str());
        return 1;
    }
    fin.seekg((std::streamoff) in_offset, std::ios::beg);
    fout.seekp((std::streamoff) out_offset, std::ios::beg);
    if (!fin || !fout) {
        std::fprintf(stderr, "Seek failed (in_offset=%llu out_offset=%llu)\n",
                     (unsigned long long) in_offset, (unsigned long long) out_offset);
        return 1;
    }

    // Stream in chunks of ~32 MiB to keep host RAM footprint tiny (< 100 MiB even with 16 threads).
    const uint64_t chunk_rows = (std::max<uint64_t>)(256ull, (32ull << 20) / src_rb);
    std::vector<uint8_t> in_buf;
    std::vector<uint8_t> out_buf;

    double tot_dot = 0.0, tot_na = 0.0, tot_nb = 0.0, tot_err2 = 0.0;
    uint64_t done_rows = 0;

    while (done_rows < n_rows) {
        const uint64_t take = (std::min)(chunk_rows, n_rows - done_rows);
        in_buf.resize((size_t) take * src_rb);
        out_buf.resize((size_t) take * dst_rb);
        if (!fin.read(reinterpret_cast<char*>(in_buf.data()), (std::streamsize) in_buf.size())) {
            std::fprintf(stderr, "Short read at row %llu\n", (unsigned long long) done_rows);
            return 1;
        }

        const int w = (int) (std::min<uint64_t>)((uint64_t) n_threads, take);
        std::vector<double> w_dot(w, 0.0), w_na(w, 0.0), w_nb(w, 0.0), w_err2(w, 0.0);
        std::vector<std::thread> pool;
        pool.reserve((size_t) w);

        for (int ti = 0; ti < w; ++ti) {
            const uint64_t r0 = (take * (uint64_t) ti) / (uint64_t) w;
            const uint64_t r1 = (take * (uint64_t) (ti + 1)) / (uint64_t) w;
            pool.emplace_back([&, ti, r0, r1]() {
                std::vector<float> frow(k_cols);
                std::vector<float> dec(k_cols);
                std::unique_ptr<Iq2SScratch> sc2s;
                if (dst_type == 22) sc2s = std::make_unique<Iq2SScratch>();
                double ld = 0.0, la = 0.0, lb = 0.0, le = 0.0;
                for (uint64_t r = r0; r < r1; ++r) {
                    const uint8_t* sptr = in_buf.data() + (size_t) r * src_rb;
                    uint8_t* dptr = out_buf.data() + (size_t) r * dst_rb;
                    dequantize_row_mxfp4_cpu(sptr, frow.data(), k_cols);
                    const bool sample_snr = (((done_rows + r) & 63ull) == 0ull);
                    if (dst_type == 16) {
                        auto* qblk = reinterpret_cast<block_iq2_xxs*>(dptr);
                        for (size_t b = 0; b < nblk; ++b) {
                            quantize_block_iq2_xxs(frow.data() + b * QK_K, qblk[b], *tbl2);
                        }
                        if (sample_snr) {
                            for (size_t b = 0; b < nblk; ++b) {
                                dequant_block_iq2_xxs_ref(qblk[b], dec.data() + b * QK_K);
                            }
                        }
                    } else if (dst_type == 22) {
                        auto* qblk = reinterpret_cast<block_iq2_s*>(dptr);
                        for (size_t b = 0; b < nblk; ++b) {
                            quantize_block_iq2_s(frow.data() + b * QK_K, qblk[b], *tbl2s, *sc2s);
                        }
                        if (sample_snr) {
                            for (size_t b = 0; b < nblk; ++b) {
                                dequant_block_iq2_s_ref(qblk[b], dec.data() + b * QK_K);
                            }
                        }
                    } else {
                        auto* qblk = reinterpret_cast<block_iq1_s*>(dptr);
                        for (size_t b = 0; b < nblk; ++b) {
                            quantize_block_iq1_s(frow.data() + b * QK_K, qblk[b], *tbl1);
                        }
                        if (sample_snr) {
                            for (size_t b = 0; b < nblk; ++b) {
                                dequant_block_iq1_s_ref(qblk[b], dec.data() + b * QK_K);
                            }
                        }
                    }
                    if (sample_snr) {
                        for (uint32_t c = 0; c < k_cols; ++c) {
                            const double a = frow[c], b = dec[c];
                            ld += a * b;
                            la += a * a;
                            lb += b * b;
                            le += (a - b) * (a - b);
                        }
                    }
                }
                w_dot[ti] = ld;
                w_na[ti] = la;
                w_nb[ti] = lb;
                w_err2[ti] = le;
            });
        }
        for (auto& th : pool) th.join();
        for (int ti = 0; ti < w; ++ti) {
            tot_dot += w_dot[ti];
            tot_na += w_na[ti];
            tot_nb += w_nb[ti];
            tot_err2 += w_err2[ti];
        }

        if (!fout.write(reinterpret_cast<const char*>(out_buf.data()), (std::streamsize) out_buf.size())) {
            std::fprintf(stderr, "Write failed at row %llu\n", (unsigned long long) done_rows);
            return 1;
        }
        done_rows += take;
    }
    fout.flush();

    const double cos_sim = (tot_na > 0.0 && tot_nb > 0.0) ? (tot_dot / std::sqrt(tot_na * tot_nb)) : 1.0;
    const double rel_l2 = (tot_na > 0.0) ? std::sqrt(tot_err2 / tot_na) : 0.0;
    std::printf("{\"dst_type\":%d,\"rows\":%llu,\"cols\":%u,\"out_bytes\":%llu,\"cos_sim\":%.6f,\"rel_l2\":%.6f}\n",
                dst_type, (unsigned long long) n_rows, k_cols, (unsigned long long) (n_rows * dst_rb),
                cos_sim, rel_l2);
    return 0;
}
