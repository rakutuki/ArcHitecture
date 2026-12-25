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
#include <chrono>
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
#include <unordered_map>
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

// ---- Phase XT-11D: High-SNR L2-optimal Q4_K (ggml_type == 12, 144 B / 256 elems) quantizer & ref dequant ----

inline void get_scale_min_k4_host(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = (uint8_t) (q[j] & 63u);
        m = (uint8_t) (q[j + 4] & 63u);
    } else {
        d = (uint8_t) ((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = (uint8_t) ((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

inline void dequant_block_q4_K_ref(const block_q4_K& blk, float out[QK_K]) noexcept {
    const float dall = fp16_to_fp32(blk.data.d);
    const float dmin = fp16_to_fp32(blk.data.dmin);
    for (int il = 0; il < 4; ++il) {
        uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
        get_scale_min_k4_host(2 * il + 0, blk.scales, sc0, m0);
        get_scale_min_k4_host(2 * il + 1, blk.scales, sc1, m1);
        const float d1 = dall * (float) sc0, mn1 = dmin * (float) m0;
        const float d2 = dall * (float) sc1, mn2 = dmin * (float) m1;
        const uint8_t* q = blk.qs + 32 * il;
        float* y = out + 64 * il;
        for (int l = 0; l < 32; ++l) {
            y[l]      = d1 * (float) (q[l] & 0x0Fu) - mn1;
            y[l + 32] = d2 * (float) (q[l] >> 4)    - mn2;
        }
    }
}

inline void quantize_block_q4_K(const float x[QK_K], block_q4_K& out) noexcept {
    std::memset(&out, 0, sizeof(out));
    float sb_d[8] = {0.0f};
    float sb_m[8] = {0.0f};
    float max_d = 0.0f;
    float max_m = 0.0f;

    // Pass 1: Per 32-element subblock L2-optimal (d_j >= 0, m_j >= 0) via multi-clip init + closed-form ALS
    constexpr float kClipAlphas[4] = {1.00f, 0.96f, 0.92f, 0.88f};
    for (int j = 0; j < 8; ++j) {
        const float* xb = x + 32 * j;
        float xmin = xb[0], xmax = xb[0];
        float sum_x = 0.0f;
        for (int i = 0; i < 32; ++i) {
            if (xb[i] < xmin) xmin = xb[i];
            if (xb[i] > xmax) xmax = xb[i];
            sum_x += xb[i];
        }
        if (xmax - xmin <= 1e-30f) {
            sb_d[j] = 0.0f;
            sb_m[j] = (xmin < 0.0f) ? -xmin : 0.0f;
            if (sb_m[j] > max_m) max_m = sb_m[j];
            continue;
        }

        float best_err = std::numeric_limits<float>::max();
        float best_d = (xmax - (xmin < 0.0f ? xmin : 0.0f)) / 15.0f;
        float best_m = (xmin < 0.0f) ? -xmin : 0.0f;

        for (float alpha : kClipAlphas) {
            const float lo = (xmin < 0.0f) ? (xmin * alpha) : 0.0f;
            const float hi = (xmax > 0.0f) ? (xmax * alpha) : 0.0f;
            float m = -lo;
            float d = (hi - lo) / 15.0f;
            if (!(d > 1e-30f)) d = 1e-30f;

            uint8_t q[32];
            for (int it = 0; it < 3; ++it) {
                const float inv_d = 1.0f / d;
                float sq = 0.0f, sq2 = 0.0f, sxq = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    int qi = (int) std::lround((xb[i] + m) * inv_d);
                    if (qi < 0) qi = 0;
                    else if (qi > 15) qi = 15;
                    q[i] = (uint8_t) qi;
                    const float qf = (float) qi;
                    sq += qf;
                    sq2 += qf * qf;
                    sxq += xb[i] * qf;
                }
                const float det = 32.0f * sq2 - sq * sq;
                if (det > 1e-12f) {
                    const float d_new = (32.0f * sxq - sq * sum_x) / det;
                    const float m_new = (sq * sxq - sq2 * sum_x) / det;
                    if (d_new > 1e-30f && m_new >= 0.0f) {
                        d = d_new;
                        m = m_new;
                    } else if (sq2 > 1e-12f) {
                        m = 0.0f;
                        d = (sxq > 1e-30f) ? (sxq / sq2) : d;
                    }
                }
            }
            const float inv_d = 1.0f / d;
            float err = 0.0f;
            for (int i = 0; i < 32; ++i) {
                int qi = (int) std::lround((xb[i] + m) * inv_d);
                if (qi < 0) qi = 0;
                else if (qi > 15) qi = 15;
                const float diff = xb[i] - (d * (float) qi - m);
                err += diff * diff;
            }
            if (err < best_err) {
                best_err = err;
                best_d = d;
                best_m = m;
            }
        }
        sb_d[j] = (best_d > 0.0f) ? best_d : 0.0f;
        sb_m[j] = (best_m > 0.0f) ? best_m : 0.0f;
        if (sb_d[j] > max_d) max_d = sb_d[j];
        if (sb_m[j] > max_m) max_m = sb_m[j];
    }

    if (max_d <= 0.0f && max_m <= 0.0f) return;

    auto fit_6bit_scales = [](const float vals[8], float max_v, uint16_t& out_h, uint8_t out_q[8]) {
        if (!(max_v > 0.0f)) {
            out_h = 0u;
            for (int j = 0; j < 8; ++j) out_q[j] = 0u;
            return;
        }
        const float d_init = max_v / 63.0f;
        constexpr float kMults[7] = {0.88f, 0.93f, 0.97f, 1.00f, 1.03f, 1.07f, 1.12f};
        float best_err = std::numeric_limits<float>::max();
        uint16_t best_h = fp32_to_fp16(d_init);
        uint8_t best_q[8] = {0};
        for (float mul : kMults) {
            float d = d_init * mul;
            uint8_t q[8];
            for (int it = 0; it < 2; ++it) {
                float num = 0.0f, den = 0.0f;
                const float inv = (d > 1e-30f) ? (1.0f / d) : 0.0f;
                for (int j = 0; j < 8; ++j) {
                    int qi = (int) std::lround(vals[j] * inv);
                    if (qi < 0) qi = 0;
                    else if (qi > 63) qi = 63;
                    q[j] = (uint8_t) qi;
                    num += vals[j] * (float) qi;
                    den += (float) (qi * qi);
                }
                if (den > 0.0f && num > 0.0f) d = num / den;
            }
            const uint16_t dh = fp32_to_fp16(d);
            const float df = fp16_to_fp32(dh);
            float err = 0.0f;
            for (int j = 0; j < 8; ++j) {
                int qi = (df > 1e-30f) ? (int) std::lround(vals[j] / df) : 0;
                if (qi < 0) qi = 0;
                else if (qi > 63) qi = 63;
                q[j] = (uint8_t) qi;
                const float diff = vals[j] - df * (float) qi;
                err += diff * diff;
            }
            if (err < best_err) {
                best_err = err;
                best_h = dh;
                for (int j = 0; j < 8; ++j) best_q[j] = q[j];
            }
        }
        out_h = best_h;
        for (int j = 0; j < 8; ++j) out_q[j] = best_q[j];
    };

    uint8_t sc[8] = {0}, mn[8] = {0};
    fit_6bit_scales(sb_d, max_d, out.data.d, sc);
    fit_6bit_scales(sb_m, max_m, out.data.dmin, mn);

    for (int j = 0; j < 4; ++j) {
        out.scales[j]     = (uint8_t) ((sc[j] & 63u) | ((sc[j + 4] >> 4) << 6));
        out.scales[j + 4] = (uint8_t) ((mn[j] & 63u) | ((mn[j + 4] >> 4) << 6));
        out.scales[j + 8] = (uint8_t) ((sc[j + 4] & 0x0Fu) | ((mn[j + 4] & 0x0Fu) << 4));
    }

    const float dall = fp16_to_fp32(out.data.d);
    const float dmin = fp16_to_fp32(out.data.dmin);
    for (int il = 0; il < 4; ++il) {
        const float d0 = dall * (float) sc[2 * il + 0];
        const float m0 = dmin * (float) mn[2 * il + 0];
        const float d1 = dall * (float) sc[2 * il + 1];
        const float m1 = dmin * (float) mn[2 * il + 1];
        const float inv0 = (d0 > 1e-30f) ? (1.0f / d0) : 0.0f;
        const float inv1 = (d1 > 1e-30f) ? (1.0f / d1) : 0.0f;
        const float* xlo = x + 64 * il;
        const float* xhi = xlo + 32;
        uint8_t* qdst = out.qs + 32 * il;
        for (int l = 0; l < 32; ++l) {
            int ql = (inv0 > 0.0f) ? (int) std::lround((xlo[l] + m0) * inv0) : 0;
            int qh = (inv1 > 0.0f) ? (int) std::lround((xhi[l] + m1) * inv1) : 0;
            if (ql < 0) ql = 0; else if (ql > 15) ql = 15;
            if (qh < 0) qh = 0; else if (qh > 15) qh = 15;
            qdst[l] = (uint8_t) ((ql & 0x0Fu) | ((qh & 0x0Fu) << 4));
        }
    }
}

// ---- Phase XT-11B: Zero-Dependency Multi-Threaded DSpark Head Self-Distillation Solver --------------------------

inline float bf16_to_f32_host(uint16_t u) noexcept {
    const uint32_t bits = (uint32_t) u << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline uint16_t f32_to_bf16_host(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t) ((u + 0x7FFFu + lsb) >> 16);
}

struct CalibRecord {
    int32_t prev_tok = 0;
    int32_t draft_tok = 0;
    int32_t teacher_tok = 0;
    uint8_t accepted = 0;
    uint8_t slot_idx = 0;
    float orig_conf = 0.0f;
    std::vector<uint16_t> conf_bf16;
    int32_t topk_ids[32] = {};
    float topk_logits[32] = {};
};

int run_calib_dspark_head(const std::string& trace_path, const std::string& gguf_path,
                          const std::string& out_dir, const std::string& mode,
                          uint64_t conf_off, uint64_t w1_off, uint64_t w2_off,
                          uint32_t D, uint32_t R, uint32_t V,
                          const std::string& ascii_mask_path,
                          float lambda_conf, float lambda_markov_ja, float lambda_markov_ascii,
                          int epochs_markov, int epochs_conf, int n_threads) {
    const auto t0 = std::chrono::steady_clock::now();
    std::ifstream tf(trace_path, std::ios::binary);
    if (!tf) {
        std::fprintf(stderr, "Cannot open trace: %s\n", trace_path.c_str());
        return 1;
    }
    char magic[4] = {};
    uint32_t hdr[3] = {};
    tf.read(magic, 4);
    tf.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!tf || std::memcmp(magic, "DS4C", 4) != 0 || hdr[0] != 1u || hdr[1] != D || hdr[2] != 32u) {
        std::fprintf(stderr, "Invalid DS4C trace header in %s (got ver=%u D=%u K=%u)\n",
                     trace_path.c_str(), hdr[0], hdr[1], hdr[2]);
        return 1;
    }

    std::vector<CalibRecord> recs;
    std::vector<uint8_t> obs_w1(V, 0u), obs_w2(V, 0u);
    while (true) {
        CalibRecord rec;
        uint8_t meta_u8[2] = {};
        uint16_t flags = 0;
        if (!tf.read(reinterpret_cast<char*>(&rec.prev_tok), 4)) break;
        tf.read(reinterpret_cast<char*>(&rec.draft_tok), 4);
        tf.read(reinterpret_cast<char*>(&rec.teacher_tok), 4);
        tf.read(reinterpret_cast<char*>(meta_u8), 2);
        tf.read(reinterpret_cast<char*>(&flags), 2);
        tf.read(reinterpret_cast<char*>(&rec.orig_conf), 4);
        rec.conf_bf16.resize(D);
        tf.read(reinterpret_cast<char*>(rec.conf_bf16.data()), (std::streamsize) (D * sizeof(uint16_t)));
        tf.read(reinterpret_cast<char*>(rec.topk_ids), sizeof(rec.topk_ids));
        tf.read(reinterpret_cast<char*>(rec.topk_logits), sizeof(rec.topk_logits));
        if (!tf) break;
        rec.accepted = meta_u8[0];
        rec.slot_idx = meta_u8[1];
        if (rec.prev_tok >= 0 && (uint32_t) rec.prev_tok < V) obs_w1[(size_t) rec.prev_tok] = 1u;
        for (int k = 0; k < 32; ++k) {
            if (rec.topk_ids[k] >= 0 && (uint32_t) rec.topk_ids[k] < V) obs_w2[(size_t) rec.topk_ids[k]] = 1u;
        }
        recs.push_back(std::move(rec));
    }
    if (recs.empty()) {
        std::fprintf(stderr, "No records in trace %s\n", trace_path.c_str());
        return 1;
    }

    std::vector<uint8_t> ascii_mask(V, 0u);
    if (!ascii_mask_path.empty()) {
        std::ifstream mf(ascii_mask_path, std::ios::binary);
        if (mf) mf.read(reinterpret_cast<char*>(ascii_mask.data()), (std::streamsize) V);
    }

    std::ifstream gf(gguf_path, std::ios::binary);
    if (!gf) {
        std::fprintf(stderr, "Cannot open source GGUF: %s\n", gguf_path.c_str());
        return 1;
    }
    std::vector<float> conf_w0((size_t) D + R);
    gf.seekg((std::streamoff) conf_off, std::ios::beg);
    gf.read(reinterpret_cast<char*>(conf_w0.data()), (std::streamsize) (conf_w0.size() * sizeof(float)));

    std::vector<uint16_t> w1_bf16((size_t) V * R);
    gf.seekg((std::streamoff) w1_off, std::ios::beg);
    gf.read(reinterpret_cast<char*>(w1_bf16.data()), (std::streamsize) (w1_bf16.size() * sizeof(uint16_t)));

    std::vector<uint16_t> w2_bf16((size_t) V * R);
    gf.seekg((std::streamoff) w2_off, std::ios::beg);
    gf.read(reinterpret_cast<char*>(w2_bf16.data()), (std::streamsize) (w2_bf16.size() * sizeof(uint16_t)));
    if (!gf) {
        std::fprintf(stderr, "Short read from source GGUF %s\n", gguf_path.c_str());
        return 1;
    }

    std::vector<int32_t> w1_row_to_idx(V, -1), w2_row_to_idx(V, -1);
    std::vector<uint32_t> w1_idx_to_row, w2_idx_to_row;
    for (uint32_t v = 0; v < V; ++v) {
        if (obs_w1[v]) { w1_row_to_idx[v] = (int32_t) w1_idx_to_row.size(); w1_idx_to_row.push_back(v); }
        if (obs_w2[v]) { w2_row_to_idx[v] = (int32_t) w2_idx_to_row.size(); w2_idx_to_row.push_back(v); }
    }
    const size_t nw1 = w1_idx_to_row.size();
    const size_t nw2 = w2_idx_to_row.size();
    std::vector<float> w1_0(nw1 * R), w1_cur(nw1 * R);
    std::vector<float> w2_0(nw2 * R), w2_cur(nw2 * R);
    for (size_t i = 0; i < nw1; ++i) {
        const size_t row = w1_idx_to_row[i];
        for (uint32_t r = 0; r < R; ++r) {
            const float f = bf16_to_f32_host(w1_bf16[row * R + r]);
            w1_0[i * R + r] = f;
            w1_cur[i * R + r] = f;
        }
    }
    for (size_t i = 0; i < nw2; ++i) {
        const size_t row = w2_idx_to_row[i];
        for (uint32_t r = 0; r < R; ++r) {
            const float f = bf16_to_f32_host(w2_bf16[row * R + r]);
            w2_0[i * R + r] = f;
            w2_cur[i * R + r] = f;
        }
    }

    const size_t N = recs.size();
    const size_t n_train = (std::max<size_t>)(1u, (N * 85u) / 100u);
    const size_t n_val = (n_train < N) ? (N - n_train) : N;
    const size_t val_start = (n_train < N) ? n_train : 0u;

    auto eval_markov = [&](size_t beg, size_t cnt, const std::vector<float>& cw1, const std::vector<float>& cw2,
                           double& out_ce) -> double {
        size_t hits = 0;
        double ce = 0.0;
        for (size_t ni = 0; ni < cnt; ++ni) {
            const auto& rec = recs[beg + ni];
            const int32_t i1 = (rec.prev_tok >= 0 && (uint32_t) rec.prev_tok < V) ? w1_row_to_idx[rec.prev_tok] : -1;
            if (i1 < 0) continue;
            const float* u = cw1.data() + (size_t) i1 * R;
            float sc[32];
            float mx = -1e38f;
            int best_k = 0;
            int teach_k = -1;
            for (int k = 0; k < 32; ++k) {
                const int32_t vid = rec.topk_ids[k];
                const int32_t i2 = (vid >= 0 && (uint32_t) vid < V) ? w2_row_to_idx[vid] : -1;
                float dot = 0.0f;
                if (i2 >= 0) {
                    const float* wv = cw2.data() + (size_t) i2 * R;
                    for (uint32_t r = 0; r < R; ++r) dot += u[r] * wv[r];
                }
                sc[k] = rec.topk_logits[k] + dot;
                if (sc[k] > mx) { mx = sc[k]; best_k = k; }
                if (vid == rec.teacher_tok) teach_k = k;
            }
            if (rec.topk_ids[best_k] == rec.teacher_tok) ++hits;
            if (teach_k >= 0) {
                double z = 0.0;
                for (int k = 0; k < 32; ++k) z += std::exp((double) (sc[k] - mx));
                ce += (double) (mx - sc[teach_k]) + std::log(z + 1e-12);
            }
        }
        out_ce = ce / (double) (std::max<size_t>)(1u, cnt);
        return (double) hits / (double) (std::max<size_t>)(1u, cnt);
    };

    double tr_ce_b = 0.0, va_ce_b = 0.0;
    const double tr_top1_before = eval_markov(0, n_train, w1_cur, w2_cur, tr_ce_b);
    const double va_top1_before = eval_markov(val_start, n_val, w1_cur, w2_cur, va_ce_b);
    double tr_top1_after = tr_top1_before, va_top1_after = va_top1_before;
    double va_ce_after = va_ce_b;

    if ((mode == "both" || mode == "markov_only") && epochs_markov > 0) {
        std::vector<float> best_w1 = w1_cur, best_w2 = w2_cur;
        double best_va_score = va_top1_before - 0.05 * va_ce_b;
        std::vector<float> m1(nw1 * R, 0.0f), v1(nw1 * R, 0.0f);
        std::vector<float> m2(nw2 * R, 0.0f), v2(nw2 * R, 0.0f);
        std::vector<float> g1(nw1 * R, 0.0f), g2(nw2 * R, 0.0f);
        const float inv_n = 1.0f / (float) n_train;
        const float base_lr = 0.015f;

        for (int ep = 1; ep <= epochs_markov; ++ep) {
            std::fill(g1.begin(), g1.end(), 0.0f);
            std::fill(g2.begin(), g2.end(), 0.0f);
            for (size_t ni = 0; ni < n_train; ++ni) {
                const auto& rec = recs[ni];
                const int32_t i1 = (rec.prev_tok >= 0 && (uint32_t) rec.prev_tok < V) ? w1_row_to_idx[rec.prev_tok] : -1;
                if (i1 < 0) continue;
                const float* u = w1_cur.data() + (size_t) i1 * R;
                float sc[32];
                float mx = -1e38f;
                int32_t i2s[32];
                for (int k = 0; k < 32; ++k) {
                    const int32_t vid = rec.topk_ids[k];
                    const int32_t i2 = (vid >= 0 && (uint32_t) vid < V) ? w2_row_to_idx[vid] : -1;
                    i2s[k] = i2;
                    float dot = 0.0f;
                    if (i2 >= 0) {
                        const float* wv = w2_cur.data() + (size_t) i2 * R;
                        for (uint32_t r = 0; r < R; ++r) dot += u[r] * wv[r];
                    }
                    sc[k] = rec.topk_logits[k] + dot;
                    if (sc[k] > mx) mx = sc[k];
                }
                float ex[32], z = 0.0f;
                for (int k = 0; k < 32; ++k) {
                    const float d = sc[k] - mx;
                    ex[k] = (d > -40.0f) ? std::exp(d) : 0.0f;
                    z += ex[k];
                }
                const float inv_z = 1.0f / (z + 1e-12f);
                float* g1p = g1.data() + (size_t) i1 * R;
                for (int k = 0; k < 32; ++k) {
                    const int32_t i2 = i2s[k];
                    if (i2 < 0) continue;
                    const float prob = ex[k] * inv_z;
                    const float target = (rec.topk_ids[k] == rec.teacher_tok) ? 1.0f : 0.0f;
                    const float diff = (prob - target) * inv_n;
                    const float* wv = w2_cur.data() + (size_t) i2 * R;
                    float* g2p = g2.data() + (size_t) i2 * R;
                    for (uint32_t r = 0; r < R; ++r) {
                        g1p[r] += diff * wv[r];
                        g2p[r] += diff * u[r];
                    }
                }
            }

            const float lr = base_lr * (0.5f + 0.5f * std::cos(3.14159265f * (float) (ep - 1) / (float) (std::max)(1, epochs_markov)));
            const float b1 = 0.9f, b2 = 0.999f;
            const float bc1 = 1.0f / (1.0f - std::pow(b1, (float) ep));
            const float bc2 = 1.0f / (1.0f - std::pow(b2, (float) ep));
            auto apply_adam = [&](size_t nrows, const std::vector<uint32_t>& idx2row,
                                  std::vector<float>& w, const std::vector<float>& w0,
                                  const std::vector<float>& g, std::vector<float>& m, std::vector<float>& v) {
                for (size_t i = 0; i < nrows; ++i) {
                    const float lam = ascii_mask[idx2row[i]] ? lambda_markov_ascii : lambda_markov_ja;
                    const size_t base = i * R;
                    double n0 = 0.0, nd = 0.0;
                    for (uint32_t r = 0; r < R; ++r) {
                        const float gr = g[base + r] + lam * (w[base + r] - w0[base + r]);
                        m[base + r] = b1 * m[base + r] + (1.0f - b1) * gr;
                        v[base + r] = b2 * v[base + r] + (1.0f - b2) * gr * gr;
                        const float mh = m[base + r] * bc1;
                        const float vh = v[base + r] * bc2;
                        w[base + r] -= lr * mh / (std::sqrt(vh) + 1e-6f);
                        const float dw = w[base + r] - w0[base + r];
                        n0 += (double) w0[base + r] * (double) w0[base + r];
                        nd += (double) dw * (double) dw;
                    }
                    const double max_d = 0.35 * std::sqrt(n0) + 0.05;
                    const double cur_d = std::sqrt(nd);
                    if (cur_d > max_d) {
                        const float sc_c = (float) (max_d / cur_d);
                        for (uint32_t r = 0; r < R; ++r) {
                            w[base + r] = w0[base + r] + (w[base + r] - w0[base + r]) * sc_c;
                        }
                    }
                }
            };
            apply_adam(nw1, w1_idx_to_row, w1_cur, w1_0, g1, m1, v1);
            apply_adam(nw2, w2_idx_to_row, w2_cur, w2_0, g2, m2, v2);

            double va_ce = 0.0;
            const double va_acc = eval_markov(val_start, n_val, w1_cur, w2_cur, va_ce);
            const double score = va_acc - 0.05 * va_ce;
            if (score > best_va_score) {
                best_va_score = score;
                best_w1 = w1_cur;
                best_w2 = w2_cur;
            }
        }
        w1_cur = std::move(best_w1);
        w2_cur = std::move(best_w2);
        double tr_ce_a = 0.0;
        tr_top1_after = eval_markov(0, n_train, w1_cur, w2_cur, tr_ce_a);
        va_top1_after = eval_markov(val_start, n_val, w1_cur, w2_cur, va_ce_after);

        for (size_t i = 0; i < nw1; ++i) {
            const size_t row = w1_idx_to_row[i];
            for (uint32_t r = 0; r < R; ++r) w1_bf16[row * R + r] = f32_to_bf16_host(w1_cur[i * R + r]);
        }
        for (size_t i = 0; i < nw2; ++i) {
            const size_t row = w2_idx_to_row[i];
            for (uint32_t r = 0; r < R; ++r) w2_bf16[row * R + r] = f32_to_bf16_host(w2_cur[i * R + r]);
        }
    }

    const uint32_t DR = D + R;
    std::vector<float> y_conf(N, 0.0f);
    for (size_t ni = 0; ni < N; ++ni) {
        const auto& rec = recs[ni];
        const int32_t i1 = (rec.prev_tok >= 0 && (uint32_t) rec.prev_tok < V) ? w1_row_to_idx[rec.prev_tok] : -1;
        if (i1 < 0) { y_conf[ni] = rec.accepted ? 1.0f : 0.0f; continue; }
        const float* u = w1_cur.data() + (size_t) i1 * R;
        float mx = -1e38f;
        int best_k = 0;
        for (int k = 0; k < 32; ++k) {
            const int32_t vid = rec.topk_ids[k];
            const int32_t i2 = (vid >= 0 && (uint32_t) vid < V) ? w2_row_to_idx[vid] : -1;
            float dot = 0.0f;
            if (i2 >= 0) {
                const float* wv = w2_cur.data() + (size_t) i2 * R;
                for (uint32_t r = 0; r < R; ++r) dot += u[r] * wv[r];
            }
            const float s = rec.topk_logits[k] + dot;
            if (s > mx) { mx = s; best_k = k; }
        }
        y_conf[ni] = (rec.topk_ids[best_k] == rec.teacher_tok) ? 1.0f : 0.0f;
    }

    std::vector<float> X_conf(N * DR, 0.0f);
    for (size_t ni = 0; ni < N; ++ni) {
        float* row = X_conf.data() + ni * DR;
        for (uint32_t d = 0; d < D; ++d) row[d] = bf16_to_f32_host(recs[ni].conf_bf16[d]);
        const int32_t i1 = (recs[ni].prev_tok >= 0 && (uint32_t) recs[ni].prev_tok < V) ? w1_row_to_idx[recs[ni].prev_tok] : -1;
        if (i1 >= 0) {
            std::memcpy(row + D, w1_cur.data() + (size_t) i1 * R, (size_t) R * sizeof(float));
        }
    }

    auto eval_bce = [&](size_t beg, size_t cnt, const std::vector<float>& w) -> double {
        double tot = 0.0;
        for (size_t ni = 0; ni < cnt; ++ni) {
            const float* z = X_conf.data() + (beg + ni) * DR;
            double lg = 0.0;
            for (uint32_t j = 0; j < DR; ++j) lg += (double) w[j] * (double) z[j];
            if (lg > 30.0) lg = 30.0; else if (lg < -30.0) lg = -30.0;
            const double p = 1.0 / (1.0 + std::exp(-lg));
            const double y = (double) y_conf[beg + ni];
            tot += -(y * std::log((std::max)(1e-7, p)) + (1.0 - y) * std::log((std::max)(1e-7, 1.0 - p)));
        }
        return tot / (double) (std::max<size_t>)(1u, cnt);
    };

    const double va_bce_before = eval_bce(val_start, n_val, conf_w0);
    std::vector<float> cw = conf_w0, best_cw = conf_w0;
    double best_bce = va_bce_before;
    std::vector<float> cm(DR, 0.0f), cv(DR, 0.0f);
    const int w_th = (std::max)(1, (std::min)(n_threads, (int) n_train));
    std::vector<std::vector<double>> th_grads((size_t) w_th, std::vector<double>(DR, 0.0));
    const double inv_nc = 1.0 / (double) n_train;

    for (int ep = 1; ep <= epochs_conf; ++ep) {
        std::vector<std::thread> pool;
        pool.reserve((size_t) w_th);
        for (int ti = 0; ti < w_th; ++ti) {
            const size_t i0 = (n_train * (size_t) ti) / (size_t) w_th;
            const size_t i1 = (n_train * (size_t) (ti + 1)) / (size_t) w_th;
            pool.emplace_back([&, ti, i0, i1]() {
                auto& lg_v = th_grads[(size_t) ti];
                std::fill(lg_v.begin(), lg_v.end(), 0.0);
                for (size_t ni = i0; ni < i1; ++ni) {
                    const float* z = X_conf.data() + ni * DR;
                    double dot = 0.0;
                    for (uint32_t j = 0; j < DR; ++j) dot += (double) cw[j] * (double) z[j];
                    if (dot > 30.0) dot = 30.0; else if (dot < -30.0) dot = -30.0;
                    const double diff = (1.0 / (1.0 + std::exp(-dot)) - (double) y_conf[ni]) * inv_nc;
                    for (uint32_t j = 0; j < DR; ++j) lg_v[j] += diff * (double) z[j];
                }
            });
        }
        for (auto& th : pool) th.join();

        const float lr = 0.01f * (0.5f + 0.5f * std::cos(3.14159265f * (float) (ep - 1) / (float) (std::max)(1, epochs_conf)));
        const float b1 = 0.9f, b2 = 0.999f;
        const float bc1 = 1.0f / (1.0f - std::pow(b1, (float) ep));
        const float bc2 = 1.0f / (1.0f - std::pow(b2, (float) ep));
        for (uint32_t j = 0; j < DR; ++j) {
            double g = (double) lambda_conf * (double) (cw[j] - conf_w0[j]);
            for (int ti = 0; ti < w_th; ++ti) g += th_grads[(size_t) ti][j];
            const float gf_v = (float) g;
            cm[j] = b1 * cm[j] + (1.0f - b1) * gf_v;
            cv[j] = b2 * cv[j] + (1.0f - b2) * gf_v * gf_v;
            cw[j] -= lr * (cm[j] * bc1) / (std::sqrt(cv[j] * bc2) + 1e-6f);
        }
        const double vb = eval_bce(val_start, n_val, cw);
        if (vb < best_bce) {
            best_bce = vb;
            best_cw = cw;
        }
    }

    auto write_bin = [](const std::string& p, const void* data, size_t nbytes) -> bool {
        std::ofstream f(p, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        f.write(reinterpret_cast<const char*>(data), (std::streamsize) nbytes);
        return (bool) f;
    };
    if (mode != "markov_only") {
        if (!write_bin(out_dir + "/conf_proj.f32", best_cw.data(), best_cw.size() * sizeof(float))) {
            std::fprintf(stderr, "Failed writing conf_proj.f32 in %s\n", out_dir.c_str());
            return 1;
        }
    }
    if (mode == "both" || mode == "markov_only") {
        if (!write_bin(out_dir + "/markov_w1.bf16", w1_bf16.data(), w1_bf16.size() * sizeof(uint16_t)) ||
            !write_bin(out_dir + "/markov_w2.bf16", w2_bf16.data(), w2_bf16.size() * sizeof(uint16_t))) {
            std::fprintf(stderr, "Failed writing markov_w1/w2.bf16 in %s\n", out_dir.c_str());
            return 1;
        }
    }

    const double dt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const bool upd_m = (mode == "both" || mode == "markov_only");
    std::printf(
        "{\"solver\":\"cpp20_mt\",\"mode\":\"%s\",\"n_records\":%zu,\"train_top1_before\":%.6f,\"train_top1_after\":%.6f,"
        "\"val_top1_before\":%.6f,\"val_top1_after\":%.6f,\"val_ce_before\":%.6f,\"val_ce_after\":%.6f,"
        "\"val_conf_bce_before\":%.6f,\"val_conf_bce_after\":%.6f,\"updated_w1_rows\":%zu,\"updated_w2_rows\":%zu,\"elapsed_s\":%.2f}\n",
        mode.c_str(), N, tr_top1_before, tr_top1_after, va_top1_before, va_top1_after, va_ce_b, va_ce_after,
        va_bce_before, (mode == "markov_only") ? va_bce_before : best_bce, upd_m ? nw1 : 0u, upd_m ? nw2 : 0u, dt_s);
    return 0;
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
            } else if (dst_type == 12) {
                std::vector<block_q4_K> qrow(nblk);
                for (size_t b = 0; b < nblk; ++b) quantize_block_q4_K(row + b * QK_K, qrow[b]);
                for (size_t b = 0; b < nblk; ++b) dequant_block_q4_K_ref(qrow[b], dec.data() + b * QK_K);
                std::vector<float> dec_traits(kCols);
                own::cpu::traits::to_float(12, qrow.data(), dec_traits.data(), (int64_t) kCols);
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
    if (!eval_type(12, "Q4_K", 0.991)) return 1;
    std::printf("[ds4-quant-selftest] PASS\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool selftest = false;
    bool calib_dspark = false;
    std::string in_path;
    std::string out_path;
    std::string trace_path;
    std::string ascii_mask_path;
    std::string calib_mode = "both";
    uint64_t in_offset = 0;
    uint64_t out_offset = 0;
    uint64_t conf_off = 0, w1_off = 0, w2_off = 0;
    uint32_t calib_D = 5120u, calib_R = 256u, calib_V = 129280u;
    float lambda_conf = 1.0f, lambda_markov_ja = 0.5f, lambda_markov_ascii = 5.0f;
    int epochs_markov = 25, epochs_conf = 120;
    uint64_t n_rows = 0;
    uint32_t k_cols = 0;
    std::string src_type_str = "MXFP4";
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
        else if (a == "--calib-dspark-head") calib_dspark = true;
        else if (a == "--trace") trace_path = need("--trace");
        else if (a == "--mode") calib_mode = need("--mode");
        else if (a == "--conf-off") conf_off = std::strtoull(need("--conf-off").c_str(), nullptr, 10);
        else if (a == "--w1-off") w1_off = std::strtoull(need("--w1-off").c_str(), nullptr, 10);
        else if (a == "--w2-off") w2_off = std::strtoull(need("--w2-off").c_str(), nullptr, 10);
        else if (a == "--d-model") calib_D = (uint32_t) std::strtoul(need("--d-model").c_str(), nullptr, 10);
        else if (a == "--rank") calib_R = (uint32_t) std::strtoul(need("--rank").c_str(), nullptr, 10);
        else if (a == "--vocab") calib_V = (uint32_t) std::strtoul(need("--vocab").c_str(), nullptr, 10);
        else if (a == "--ascii-mask") ascii_mask_path = need("--ascii-mask");
        else if (a == "--lambda-conf") lambda_conf = (float) std::atof(need("--lambda-conf").c_str());
        else if (a == "--lambda-markov-ja") lambda_markov_ja = (float) std::atof(need("--lambda-markov-ja").c_str());
        else if (a == "--lambda-markov-ascii") lambda_markov_ascii = (float) std::atof(need("--lambda-markov-ascii").c_str());
        else if (a == "--epochs-markov") epochs_markov = std::atoi(need("--epochs-markov").c_str());
        else if (a == "--epochs-conf") epochs_conf = std::atoi(need("--epochs-conf").c_str());
        else if (a == "--in") in_path = need("--in");
        else if (a == "--out") out_path = need("--out");
        else if (a == "--in-offset") in_offset = std::strtoull(need("--in-offset").c_str(), nullptr, 10);
        else if (a == "--out-offset") out_offset = std::strtoull(need("--out-offset").c_str(), nullptr, 10);
        else if (a == "--rows") n_rows = std::strtoull(need("--rows").c_str(), nullptr, 10);
        else if (a == "--cols") k_cols = (uint32_t) std::strtoul(need("--cols").c_str(), nullptr, 10);
        else if (a == "--src-type") src_type_str = need("--src-type");
        else if (a == "--dst-type") dst_type_str = need("--dst-type");
        else if (a == "--threads") threads = std::atoi(need("--threads").c_str());
        else if (a == "--version") {
            std::printf("architec-ds4-quant-1.20.0\n");
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            return 2;
        }
    }

    if (selftest) return run_selftest();

    const int n_threads = (threads > 0) ? threads : (int) (std::max)(1u, std::thread::hardware_concurrency());
    if (calib_dspark) {
        return run_calib_dspark_head(trace_path, in_path, out_path, calib_mode, conf_off, w1_off, w2_off,
                                     calib_D, calib_R, calib_V, ascii_mask_path,
                                     lambda_conf, lambda_markov_ja, lambda_markov_ascii,
                                     epochs_markov, epochs_conf, n_threads);
    }

    int32_t src_type = 39;
    if (src_type_str == "MXFP4" || src_type_str == "mxfp4" || src_type_str == "39") src_type = 39;
    else if (src_type_str == "Q6_K" || src_type_str == "q6_k" || src_type_str == "14") src_type = 14;
    else if (src_type_str == "Q5_K" || src_type_str == "q5_k" || src_type_str == "13") src_type = 13;
    else if (src_type_str == "Q8_0" || src_type_str == "q8_0" || src_type_str == "8") src_type = 8;
    else if (src_type_str == "F32" || src_type_str == "f32" || src_type_str == "0") src_type = 0;
    else if (src_type_str == "BF16" || src_type_str == "bf16" || src_type_str == "30") src_type = 30;
    else {
        std::fprintf(stderr, "Unsupported --src-type '%s' (expected MXFP4, Q6_K, Q5_K, Q8_0, F32, BF16)\n", src_type_str.c_str());
        return 2;
    }

    int32_t dst_type = 0;
    if (dst_type_str == "IQ2_XXS" || dst_type_str == "iq2_xxs" || dst_type_str == "16") dst_type = 16;
    else if (dst_type_str == "IQ1_S" || dst_type_str == "iq1_s" || dst_type_str == "19") dst_type = 19;
    else if (dst_type_str == "IQ2_S" || dst_type_str == "iq2_s" || dst_type_str == "22") dst_type = 22;
    else if (dst_type_str == "Q4_K" || dst_type_str == "q4_k" || dst_type_str == "12") dst_type = 12;
    else {
        std::fprintf(stderr, "Unsupported --dst-type '%s' (expected IQ2_XXS, IQ1_S, IQ2_S or Q4_K)\n", dst_type_str.c_str());
        return 2;
    }
    if (in_path.empty() || out_path.empty() || n_rows == 0 || k_cols == 0 || (k_cols % QK_K) != 0) {
        std::fprintf(stderr, "Invalid args: need --in --out --rows --cols (multiple of 256) --dst-type\n");
        return 2;
    }

    const size_t src_rb = (src_type == 39) ? mxfp4_row_bytes(k_cols)
                                           : own::cpu::traits::row_size(src_type, (int64_t) k_cols);
    const size_t nblk = k_cols / QK_K;
    const size_t dst_rb = (dst_type == 16) ? (nblk * sizeof(block_iq2_xxs))
                        : (dst_type == 22) ? (nblk * sizeof(block_iq2_s))
                        : (dst_type == 12) ? (nblk * sizeof(block_q4_K))
                                           : (nblk * sizeof(block_iq1_s));

    std::unique_ptr<Iq2XxsTables> tbl2;
    std::unique_ptr<Iq1STables> tbl1;
    std::unique_ptr<Iq2STables> tbl2s;
    if (dst_type == 16) tbl2 = std::make_unique<Iq2XxsTables>();
    else if (dst_type == 22) tbl2s = std::make_unique<Iq2STables>();
    else if (dst_type == 19) tbl1 = std::make_unique<Iq1STables>();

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
                    if (src_type == 39) {
                        dequantize_row_mxfp4_cpu(sptr, frow.data(), k_cols);
                    } else {
                        own::cpu::traits::to_float(src_type, sptr, frow.data(), (int64_t) k_cols);
                    }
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
                    } else if (dst_type == 12) {
                        auto* qblk = reinterpret_cast<block_q4_K*>(dptr);
                        for (size_t b = 0; b < nblk; ++b) {
                            quantize_block_q4_K(frow.data() + b * QK_K, qblk[b]);
                        }
                        if (sample_snr) {
                            for (size_t b = 0; b < nblk; ++b) {
                                dequant_block_q4_K_ref(qblk[b], dec.data() + b * QK_K);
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
