// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/ds4/vision/deepseek41_vit_b70.hpp - Pure-CPU DeepSeek-V4.1-Flash vision encoder ("deepseek41v").
// Executes the 32-layer native-resolution ViT (RMSNorm, 2D axial RoPE, SwiGLU MLP, zero bias in MLP),
// 3x3 pixel-unshuffle aligner (C-major unfold with bottom/right zero-padding) + 2-layer exact GELU(erf) MLP,
// and deepseek41v reading-order sentinel assembly:
//   [img_start] + ([aligner_row] * n_llm_w + [image_newline]) * n_llm_h + [img_end]
// Reuses own/vision/{image_codec_b70,vision_kernels_zen5}.hpp (3-ISA runtime dispatch AVX-512/AVX-VNNI/AVX2)
// without modifying engine/ or own/vision/. Supports both Q8_0 and original BF16 mmproj GGUF zero-copy.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <istream>
#include <memory>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "vision/image_codec_b70.hpp"
#include "vision/vision_kernels_zen5.hpp"
#include "weights/gguf_reader_b70.hpp"

namespace archi_own::ds4_vision {

struct Ds41VisionResult {
    int n_tokens = 0;
    int nx = 0;     // n_llm_w
    int ny = 0;     // n_llm_h
    int n_embd = 0; // projection_dim (5120)
    std::vector<float> embeddings; // [n_tokens, n_embd]
};

struct Ds41ImagePlan {
    int n_llm_h = 0;
    int n_llm_w = 0;
    int best_height = 0;
    int best_width = 0;
    int n_vit_h = 0;
    int n_vit_w = 0;
    int n_tokens = 0;
};

inline int ds41_num_image_tokens(int n_llm_h, int n_llm_w) noexcept {
    return n_llm_h * (n_llm_w + 1) + 2;
}

inline std::pair<int, int> ds41_llm_grid(int best_h, int best_w, int patch_size, int scale_factor) noexcept {
    const int vh = best_h / patch_size;
    const int vw = best_w / patch_size;
    return {(vh + scale_factor - 1) / scale_factor, (vw + scale_factor - 1) / scale_factor};
}

inline std::pair<int, int> ds41_solve_resize_ratio(int height, int width, int patch_size, int scale_factor,
                                                   int max_n_token) noexcept {
    const double r = (double)height / (double)width;
    const double max_w_float = std::sqrt(((double)(max_n_token - 2)) / r + 0.25) - 0.5;
    const double max_h_float = max_w_float * r;
    const int cell = patch_size * scale_factor;
    if (max_w_float < 1.0) {
        const int h_cells = std::max(1, (max_n_token - 2) / 2);
        return {h_cells * cell, cell};
    }
    if (max_h_float < 1.0) {
        const int w_cells = std::max(1, max_n_token - 3);
        return {cell, w_cells * cell};
    }
    const double bw = std::floor(max_w_float) * (double)cell / (double)width;
    const double bh = std::floor(max_h_float) * (double)cell / (double)height;
    const double beta = std::min(bw, bh);
    const int bh_px = std::max(patch_size, (int)std::floor((double)height * beta / (double)patch_size) * patch_size);
    const int bw_px = std::max(patch_size, (int)std::floor((double)width * beta / (double)patch_size) * patch_size);
    return {bh_px, bw_px};
}

// Matches DeepSeek-V4.1 official image_processor.py plan_image_grid + safe_resize.
inline Ds41ImagePlan plan_ds41_image_grid(int in_w, int in_h, int patch_size, int scale_factor,
                                          int64_t min_pixels, int max_n_token) noexcept {
    Ds41ImagePlan p{};
    if (in_w <= 0 || in_h <= 0 || patch_size <= 0 || scale_factor <= 0) return p;
    const int eff_max = std::max(4, max_n_token);
    int w = in_w;
    int h = in_h;
    const int64_t area = (int64_t)w * (int64_t)h;
    if (min_pixels > 0 && area > 0 && area < min_pixels) {
        const double ratio = std::sqrt((double)min_pixels / (double)area);
        w = std::max(1, (int)((double)w * ratio));
        h = std::max(1, (int)((double)h * ratio));
    }
    int best_w = ((w + patch_size - 1) / patch_size) * patch_size;
    int best_h = ((h + patch_size - 1) / patch_size) * patch_size;
    auto [lh, lw] = ds41_llm_grid(best_h, best_w, patch_size, scale_factor);
    if (ds41_num_image_tokens(lh, lw) > eff_max) {
        auto [sh, sw] = ds41_solve_resize_ratio(h, w, patch_size, scale_factor, eff_max);
        best_h = sh;
        best_w = sw;
        std::tie(lh, lw) = ds41_llm_grid(best_h, best_w, patch_size, scale_factor);
    }
    p.best_height = best_h;
    p.best_width = best_w;
    p.n_vit_h = best_h / patch_size;
    p.n_vit_w = best_w / patch_size;
    p.n_llm_h = lh;
    p.n_llm_w = lw;
    p.n_tokens = ds41_num_image_tokens(lh, lw);
    return p;
}

// Pillow ImageOps.pad(image, (target_w, target_h), method=BICUBIC, color=(127, 127, 127)) equivalent.
inline archi::vision::RgbImage resize_bicubic_pad_gray127(const archi::vision::RgbImage& src,
                                                          int target_w, int target_h, uint8_t pad_val = 127) {
    archi::vision::RgbImage out;
    out.width = target_w;
    out.height = target_h;
    out.rgb.assign((size_t)target_w * (size_t)target_h * 3u, pad_val);
    if (src.width <= 0 || src.height <= 0 || target_w <= 0 || target_h <= 0) return out;

    const double scale = std::min((double)target_w / (double)src.width, (double)target_h / (double)src.height);
    const int new_w = std::max(1, std::min((int)std::lround((double)src.width * scale), target_w));
    const int new_h = std::max(1, std::min((int)std::lround((double)src.height * scale), target_h));

    constexpr int kBits = 22;
    std::vector<uint8_t> tmp;
    if (src.width == new_w) {
        tmp = src.rgb;
    } else {
        const auto ch = archi::vision::detail::precompute_coeffs(src.width, new_w);
        tmp.assign((size_t)src.height * (size_t)new_w * 3u, 0);
        for (int y = 0; y < src.height; ++y) {
            const uint8_t* row = &src.rgb[(size_t)y * (size_t)src.width * 3u];
            uint8_t* orow = &tmp[(size_t)y * (size_t)new_w * 3u];
            for (int x = 0; x < new_w; ++x) {
                const int32_t* k = &ch.k[(size_t)x * (size_t)ch.ksize];
                const int x0 = ch.xmin[(size_t)x];
                const int n = ch.xsize[(size_t)x];
                for (int c = 0; c < 3; ++c) {
                    int64_t acc = (int64_t)1 << (kBits - 1);
                    for (int i = 0; i < n; ++i) acc += (int64_t)row[(size_t)(x0 + i) * 3u + (size_t)c] * k[i];
                    orow[(size_t)x * 3u + (size_t)c] = archi::vision::detail::clip8(acc >> kBits);
                }
            }
        }
    }

    std::vector<uint8_t> res;
    if (src.height == new_h) {
        res = std::move(tmp);
    } else {
        const auto cv = archi::vision::detail::precompute_coeffs(src.height, new_h);
        res.assign((size_t)new_h * (size_t)new_w * 3u, 0);
        for (int y = 0; y < new_h; ++y) {
            const int32_t* k = &cv.k[(size_t)y * (size_t)cv.ksize];
            const int y0 = cv.xmin[(size_t)y];
            const int n = cv.xsize[(size_t)y];
            uint8_t* orow = &res[(size_t)y * (size_t)new_w * 3u];
            for (int x = 0; x < new_w * 3; ++x) {
                int64_t acc = (int64_t)1 << (kBits - 1);
                for (int i = 0; i < n; ++i) acc += (int64_t)tmp[(size_t)(y0 + i) * (size_t)new_w * 3u + (size_t)x] * k[i];
                orow[x] = archi::vision::detail::clip8(acc >> kBits);
            }
        }
    }

    if (new_w == target_w && new_h == target_h) {
        out.rgb = std::move(res);
        return out;
    }
    const int ox = (target_w - new_w) / 2;
    const int oy = (target_h - new_h) / 2;
    for (int y = 0; y < new_h; ++y) {
        std::copy_n(&res[(size_t)y * (size_t)new_w * 3u], (size_t)new_w * 3u,
                    &out.rgb[((size_t)(y + oy) * (size_t)target_w + (size_t)ox) * 3u]);
    }
    return out;
}

inline float bf16_to_f32(uint16_t h) noexcept {
    const uint32_t bits = (uint32_t)h << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

inline void rms_norm_rows(archi::vision::ThreadPool& pool, const float* x, const float* w, float* y,
                          int64_t n_rows, int64_t dim, float eps) {
    pool.parallel_for(0, n_rows, [&](int64_t r) {
        const float* xr = x + r * dim;
        float* yr = y + r * dim;
        double ss = 0.0;
        for (int64_t d = 0; d < dim; ++d) {
            const double v = (double)xr[d];
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / (double)dim + (double)eps);
        for (int64_t d = 0; d < dim; ++d) {
            yr[d] = (float)((double)xr[d] * inv * (double)w[d]);
        }
    });
}

inline void silu_mul_inplace(archi::vision::ThreadPool& pool, float* gate, const float* up, int64_t n) {
    constexpr int64_t kChunk = 4096;
    pool.parallel_for(0, (n + kChunk - 1) / kChunk, [&](int64_t c) {
        const int64_t e = std::min(n, (c + 1) * kChunk);
        for (int64_t i = c * kChunk; i < e; ++i) {
            const float g = gate[i];
            const float sig = 1.0f / (1.0f + std::exp(-g));
            gate[i] = (g * sig) * up[i];
        }
    });
}

// Exact erf-based GELU matching PyTorch F.gelu(x) and llama.cpp FFN_GELU_ERF.
inline void gelu_erf_inplace(archi::vision::ThreadPool& pool, float* x, int64_t n) {
    constexpr int64_t kChunk = 4096;
    constexpr float kInvSqrt2 = 0.70710678118654752440f;
    pool.parallel_for(0, (n + kChunk - 1) / kChunk, [&](int64_t c) {
        const int64_t e = std::min(n, (c + 1) * kChunk);
        for (int64_t i = c * kChunk; i < e; ++i) {
            const float v = x[i];
            x[i] = 0.5f * v * (1.0f + std::erff(v * kInvSqrt2));
        }
    });
}

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
inline float ds4_hsum256(__m256 v) noexcept {
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}
#endif

template <int NT>
inline void ds4_dot_bf16_f32(const uint16_t* w, const float* const* x, int64_t in_dim, float* out) noexcept {
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    __m256 acc[NT];
    for (int k = 0; k < NT; ++k) acc[k] = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= in_dim; i += 8) {
        const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i));
        const __m256 wv = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw16), 16));
        for (int k = 0; k < NT; ++k) {
            acc[k] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x[k] + i), acc[k]);
        }
    }
    for (int k = 0; k < NT; ++k) {
        float s = ds4_hsum256(acc[k]);
        for (int64_t j = i; j < in_dim; ++j) s += bf16_to_f32(w[j]) * x[k][j];
        out[k] = s;
    }
#else
    for (int k = 0; k < NT; ++k) {
        float s = 0.0f;
        for (int64_t j = 0; j < in_dim; ++j) s += bf16_to_f32(w[j]) * x[k][j];
        out[k] = s;
    }
#endif
}

// Q8_0 weight (34B / 32 elems: fp16 d + int8 qs[32]) x unquantized FP32 activations.
// Keeps activations in full FP32 across all 32 ViT layers + 3x3 aligner (eliminates activation outlier quantization loss).
template <int NT>
inline void ds4_dot_q8_f32(const uint8_t* wrow, const float* const* x, int64_t n_blocks, float* out) noexcept {
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    __m256 acc[NT];
    for (int k = 0; k < NT; ++k) acc[k] = _mm256_setzero_ps();
    for (int64_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = wrow + (size_t)b * 34u;
        uint16_t dh = 0;
        std::memcpy(&dh, blk, 2);
        const __m256 vd = _mm256_set1_ps(archi::vision::fp16_to_fp32(dh));
        const uint8_t* qs = blk + 2;
        const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 0)))), vd);
        const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 8)))), vd);
        const __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 16)))), vd);
        const __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 24)))), vd);
        const int64_t off = b * 32;
        for (int k = 0; k < NT; ++k) {
            const float* xp = x[k] + off;
            __m256 a = acc[k];
            a = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp + 0), a);
            a = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp + 8), a);
            a = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp + 16), a);
            a = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp + 24), a);
            acc[k] = a;
        }
    }
    for (int k = 0; k < NT; ++k) out[k] = ds4_hsum256(acc[k]);
#else
    float acc[NT];
    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;
    for (int64_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = wrow + (size_t)b * 34u;
        uint16_t dh = 0;
        std::memcpy(&dh, blk, 2);
        const float d = archi::vision::fp16_to_fp32(dh);
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        const int64_t off = b * 32;
        for (int k = 0; k < NT; ++k) {
            const float* xp = x[k] + off;
            float s = 0.0f;
            for (int j = 0; j < 32; ++j) s += (float)qs[j] * xp[j];
            acc[k] += s * d;
        }
    }
    for (int k = 0; k < NT; ++k) out[k] = acc[k];
#endif
}

// Pure-CPU tiled BF16 linear forward (x86-64-v3 AVX2+FMA; used when loading unquantized BF16 mmproj directly).
inline bool linear_forward_bf16(archi::vision::ThreadPool& pool, const uint16_t* W, int64_t in_dim, int64_t out_dim,
                                const float* X, int64_t n_tokens, const float* bias, float* Y) {
    if (!W || !X || !Y || in_dim <= 0 || out_dim <= 0 || n_tokens < 0) return false;
    if (n_tokens == 0) return true;
    constexpr int64_t TT = 64, OT = 16;
    const int64_t n_tt = (n_tokens + TT - 1) / TT;
    const int64_t n_ot = (out_dim + OT - 1) / OT;
    pool.parallel_for(0, n_tt * n_ot, [&](int64_t task) {
        const int64_t tt = task / n_ot, ot = task % n_ot;
        const int64_t t_beg = tt * TT, t_end = std::min(n_tokens, t_beg + TT);
        const int64_t o_beg = ot * OT, o_end = std::min(out_dim, o_beg + OT);
        for (int64_t o = o_beg; o < o_end; ++o) {
            const uint16_t* wrow = W + o * in_dim;
            const float b = bias ? bias[o] : 0.0f;
            int64_t t = t_beg;
            for (; t + 8 <= t_end; t += 8) {
                const float* xs[8];
                for (int k = 0; k < 8; ++k) xs[k] = X + (t + k) * in_dim;
                float r[8];
                ds4_dot_bf16_f32<8>(wrow, xs, in_dim, r);
                for (int k = 0; k < 8; ++k) Y[(t + k) * out_dim + o] = r[k] + b;
            }
            for (; t + 4 <= t_end; t += 4) {
                const float* xs[4];
                for (int k = 0; k < 4; ++k) xs[k] = X + (t + k) * in_dim;
                float r[4];
                ds4_dot_bf16_f32<4>(wrow, xs, in_dim, r);
                for (int k = 0; k < 4; ++k) Y[(t + k) * out_dim + o] = r[k] + b;
            }
            for (; t < t_end; ++t) {
                const float* xs[1] = {X + t * in_dim};
                float r[1];
                ds4_dot_bf16_f32<1>(wrow, xs, in_dim, r);
                Y[t * out_dim + o] = r[0] + b;
            }
        }
    });
    return true;
}

// Pure-CPU tiled Q8_0-weight x FP32-activation linear forward (x86-64-v3 AVX2+FMA, 0 activation quantization error).
inline bool linear_forward_q8_f32(archi::vision::ThreadPool& pool, const uint8_t* W, int64_t in_dim, int64_t out_dim,
                                  const float* X, int64_t n_tokens, const float* bias, float* Y) {
    if (!W || !X || !Y || in_dim <= 0 || out_dim <= 0 || n_tokens < 0 || (in_dim % 32) != 0) return false;
    if (n_tokens == 0) return true;
    const int64_t n_blocks = in_dim / 32;
    const size_t row_bytes = (size_t)n_blocks * 34u;
    constexpr int64_t TT = 64, OT = 16;
    const int64_t n_tt = (n_tokens + TT - 1) / TT;
    const int64_t n_ot = (out_dim + OT - 1) / OT;
    pool.parallel_for(0, n_tt * n_ot, [&](int64_t task) {
        const int64_t tt = task / n_ot, ot = task % n_ot;
        const int64_t t_beg = tt * TT, t_end = std::min(n_tokens, t_beg + TT);
        const int64_t o_beg = ot * OT, o_end = std::min(out_dim, o_beg + OT);
        for (int64_t o = o_beg; o < o_end; ++o) {
            const uint8_t* wrow = W + (size_t)o * row_bytes;
            const float b = bias ? bias[o] : 0.0f;
            int64_t t = t_beg;
            for (; t + 8 <= t_end; t += 8) {
                const float* xs[8];
                for (int k = 0; k < 8; ++k) xs[k] = X + (t + k) * in_dim;
                float r[8];
                ds4_dot_q8_f32<8>(wrow, xs, n_blocks, r);
                for (int k = 0; k < 8; ++k) Y[(t + k) * out_dim + o] = r[k] + b;
            }
            for (; t + 4 <= t_end; t += 4) {
                const float* xs[4];
                for (int k = 0; k < 4; ++k) xs[k] = X + (t + k) * in_dim;
                float r[4];
                ds4_dot_q8_f32<4>(wrow, xs, n_blocks, r);
                for (int k = 0; k < 4; ++k) Y[(t + k) * out_dim + o] = r[k] + b;
            }
            for (; t < t_end; ++t) {
                const float* xs[1] = {X + t * in_dim};
                float r[1];
                ds4_dot_q8_f32<1>(wrow, xs, n_blocks, r);
                Y[t * out_dim + o] = r[0] + b;
            }
        }
    });
    return true;
}

inline bool write_ds41_sve_file(const std::string& path, const Ds41VisionResult& res, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        err = "cannot open '" + path + "' for writing";
        return false;
    }
    const int32_t hdr[5] = {0x31455653, res.n_tokens, res.nx, res.ny, res.n_embd};
    const size_t n = res.embeddings.size();
    bool ok = std::fwrite(hdr, sizeof(int32_t), 5, f) == 5;
    if (ok && n) ok = std::fwrite(res.embeddings.data(), sizeof(float), n, f) == n;
    if (std::fflush(f) != 0) ok = false;
    if (std::fclose(f) != 0) ok = false;
    if (!ok) err = "write failed for '" + path + "'";
    return ok;
}

inline bool verify_ds41_model_embd_optional(const std::string& model_path, int expected_embd, std::string& err) {
    if (model_path.empty()) return true;
    // Only check when model_path points to an existing GGUF file (header_shard1.gguf etc.).
    // If model_path is a pack directory or non-GGUF marker, accept silently for ResidentVision compatibility.
    std::FILE* f = std::fopen(model_path.c_str(), "rb");
    if (!f) return true;
    char magic[4] = {};
    const size_t nr = std::fread(magic, 1, 4, f);
    std::fclose(f);
    if (nr != 4 || std::memcmp(magic, "GGUF", 4) != 0) return true;
    try {
        archi::weights::GgufFile g(model_path);
        const auto* a = g.get("general.architecture");
        if (!a || a->s.empty()) return true;
        const auto* e = g.get(a->s + ".embedding_length");
        if (!e || !e->is_num()) return true;
        if ((int64_t)e->u != (int64_t)expected_embd) {
            err = "text model embedding_length " + std::to_string((long long)e->u) +
                  " != mmproj projection_dim " + std::to_string(expected_embd);
            return false;
        }
        return true;
    } catch (const std::exception& ex) {
        err = std::string("cannot read model header: ") + ex.what();
        return false;
    }
}

class DeepSeek41ViTEncoder {
public:
    explicit DeepSeek41ViTEncoder(int n_threads = 1) : pool_(n_threads) {}

    int n_embd() const noexcept { return n_embd_; }
    int projection_dim() const noexcept { return proj_dim_; }
    int n_layers() const noexcept { return n_layer_; }
    int patch_size() const noexcept { return patch_; }
    int scale_factor() const noexcept { return scale_; }
    int64_t min_pixels() const noexcept { return min_pixels_; }

    bool load(const std::string& path, std::string& err) {
        try {
            return load_impl(path, err);
        } catch (const std::exception& ex) {
            err = std::string("mmproj: ") + ex.what();
            return false;
        }
    }

    bool encode_rgb(const archi::vision::RgbImage& img, int max_tokens, Ds41VisionResult& out, std::string& err) {
        try {
            return encode_impl(img, max_tokens, out, err);
        } catch (const std::exception& ex) {
            err = std::string("encode: ") + ex.what();
            return false;
        }
    }

private:
    struct Lin {
        const uint8_t* w = nullptr;
        int type = 0; // 0=F32, 1=F16, 8=Q8_0, 30=BF16
        int64_t in = 0;
        int64_t out = 0;
        const float* bias = nullptr; // nullptr for bias-free SwiGLU projections
    };
    struct Layer {
        const float* ln1 = nullptr;
        const float* ln2 = nullptr;
        Lin qkv, attn_out;
        Lin ffn_gate, ffn_up, ffn_down;
    };

    static bool num_key(const archi::weights::GgufFile& g, const char* k, double& v) {
        const auto* m = g.get(k);
        if (!m || !m->is_num()) return false;
        v = m->num();
        return true;
    }

    const uint8_t* payload(const archi::weights::TensorInfo& t, std::string& err) const {
        const uint64_t bytes = archi::weights::tensor_payload_bytes(t);
        if (!bytes || g_->data_start() + t.offset > g_->file_size() ||
            bytes > g_->file_size() - g_->data_start() - t.offset) {
            err = "tensor '" + t.name + "' is truncated or has an unsupported layout";
            return nullptr;
        }
        return g_->tensor_data(t);
    }

    bool to_float(const archi::weights::TensorInfo& t, std::vector<float>& dst, std::string& err) const {
        const uint8_t* p = payload(t, err);
        if (!p) return false;
        const uint64_t n = t.elements();
        dst.resize((size_t)n);
        if (t.type == 0) {
            std::memcpy(dst.data(), p, (size_t)n * 4u);
        } else if (t.type == 1) {
            const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
            for (uint64_t i = 0; i < n; ++i) dst[(size_t)i] = archi::vision::fp16_to_fp32(h[i]);
        } else if (t.type == 30) {
            const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
            for (uint64_t i = 0; i < n; ++i) dst[(size_t)i] = bf16_to_f32(h[i]);
        } else {
            err = "tensor '" + t.name + "' must be F32, F16, or BF16";
            return false;
        }
        return true;
    }

    const float* bind_f32(const std::string& name, uint64_t expect_elems, std::string& err) {
        const auto* t = g_->find(name);
        if (!t) {
            err = "missing tensor '" + name + "'";
            return nullptr;
        }
        if (t->elements() != expect_elems) {
            err = "tensor '" + name + "' has unexpected size";
            return nullptr;
        }
        if (t->type == 0) {
            const uint8_t* p = payload(*t, err);
            return p ? reinterpret_cast<const float*>(p) : nullptr;
        }
        owned_.emplace_back();
        if (!to_float(*t, owned_.back(), err)) return nullptr;
        return owned_.back().data();
    }

    bool bind_lin(const std::string& base, int64_t in, int64_t out, bool need_bias, Lin& l, std::string& err) {
        const auto* t = g_->find(base + ".weight");
        if (!t) {
            err = "missing tensor '" + base + ".weight'";
            return false;
        }
        if (t->shape.size() != 2 || (int64_t)t->shape[0] != in || (int64_t)t->shape[1] != out) {
            err = "tensor '" + t->name + "' has unexpected shape";
            return false;
        }
        if (t->type != 0 && t->type != 1 && t->type != 8 && t->type != 30) {
            err = "tensor '" + t->name + "' has unsupported type " + std::to_string(t->type);
            return false;
        }
        if (t->type == 8 && (in % 32) != 0) {
            err = "tensor '" + t->name + "': Q8_0 requires in_dim % 32 == 0";
            return false;
        }
        l.w = payload(*t, err);
        if (!l.w) return false;
        l.type = (int)t->type;
        l.in = in;
        l.out = out;
        if (need_bias) {
            l.bias = bind_f32(base + ".bias", (uint64_t)out, err);
            return l.bias != nullptr;
        }
        l.bias = nullptr;
        return true;
    }

    bool run_lin(const Lin& l, const float* X, int64_t n_tokens, float* Y) {
        if (l.type == 30) {
            return linear_forward_bf16(pool_, reinterpret_cast<const uint16_t*>(l.w),
                                       l.in, l.out, X, n_tokens, l.bias, Y);
        }
        if (l.type == 8) {
            return linear_forward_q8_f32(pool_, l.w, l.in, l.out, X, n_tokens, l.bias, Y);
        }
        return archi::vision::linear_forward(pool_, l.w, l.type, l.in, l.out, X, n_tokens, l.bias, Y);
    }

    bool load_impl(const std::string& path, std::string& err) {
        g_.reset();
        owned_.clear();
        layers_.clear();
        g_ = std::make_unique<archi::weights::GgufFile>(path);
        const auto& G = *g_;

        const auto* arch = G.get("general.architecture");
        if (!arch || arch->s != "clip") {
            err = "mmproj: general.architecture must be 'clip'";
            return false;
        }
        const auto* proj = G.get("clip.projector_type");
        if (!proj || proj->s != "deepseek41v") {
            err = "mmproj: clip.projector_type must be 'deepseek41v'";
            return false;
        }
        double v = 0.0;
        auto need = [&](const char* k, int& dst) {
            if (!num_key(G, k, v) || v < 1.0 || v > 1e7) {
                err = std::string("mmproj: missing or invalid key ") + k;
                return false;
            }
            dst = (int)v;
            return true;
        };
        if (!need("clip.vision.patch_size", patch_) ||
            !need("clip.vision.embedding_length", n_embd_) ||
            !need("clip.vision.feed_forward_length", ffn_) ||
            !need("clip.vision.block_count", n_layer_) ||
            !need("clip.vision.attention.head_count", n_head_) ||
            !need("clip.vision.projection_dim", proj_dim_)) {
            return false;
        }
        scale_ = 3;
        if (num_key(G, "clip.vision.projector.scale_factor", v) && v >= 1.0) scale_ = (int)v;
        min_pixels_ = 295936;
        if (num_key(G, "clip.vision.image_min_pixels", v) && v >= 0.0) min_pixels_ = (int64_t)v;
        eps_ = 1e-6f;
        if (num_key(G, "clip.vision.attention.layer_norm_epsilon", v)) eps_ = (float)v;

        for (int c = 0; c < 3; ++c) { mean_[c] = 0.5f; std_[c] = 0.5f; }
        auto get3 = [&](const char* k, float* dst) {
            const auto* a = G.get(k);
            if (a && a->type == archi::weights::MetaType::ARRAY && a->items.size() >= 3) {
                for (int c = 0; c < 3; ++c) dst[c] = (float)a->items[(size_t)c].num();
            }
        };
        get3("clip.vision.image_mean", mean_);
        get3("clip.vision.image_std", std_);
        for (int c = 0; c < 3; ++c) {
            if (std_[c] == 0.0f) {
                err = "mmproj: image_std contains 0";
                return false;
            }
        }
        if (n_embd_ % n_head_ != 0 || (n_embd_ / n_head_) % 4 != 0 || n_embd_ / n_head_ > 128) {
            err = "mmproj: unsupported head geometry";
            return false;
        }
        d_head_ = n_embd_ / n_head_;
        const int64_t E = n_embd_;
        const int64_t P = patch_;

        // Patch embedding: v.patch_embd.weight [P, P, 3, E] (contiguous [E, 3*P*P]) + bias [E]
        {
            const auto* tp = G.find("v.patch_embd.weight");
            if (!tp) {
                err = "missing tensor 'v.patch_embd.weight'";
                return false;
            }
            if (tp->elements() != (uint64_t)(E * 3 * P * P)) {
                err = "tensor 'v.patch_embd.weight' has unexpected size";
                return false;
            }
            if (!to_float(*tp, patch_w_, err)) return false;
            patch_b_ = bind_f32("v.patch_embd.bias", (uint64_t)E, err);
            if (!patch_b_) return false;
        }

        layers_.resize((size_t)n_layer_);
        for (int il = 0; il < n_layer_; ++il) {
            const std::string b = "v.blk." + std::to_string(il) + ".";
            Layer& L = layers_[(size_t)il];
            L.ln1 = bind_f32(b + "ln1.weight", (uint64_t)E, err);
            L.ln2 = bind_f32(b + "ln2.weight", (uint64_t)E, err);
            if (!L.ln1 || !L.ln2) return false;
            if (!bind_lin(b + "attn_qkv", E, 3 * E, true, L.qkv, err) ||
                !bind_lin(b + "attn_out", E, E, true, L.attn_out, err) ||
                !bind_lin(b + "ffn_gate", E, ffn_, false, L.ffn_gate, err) ||
                !bind_lin(b + "ffn_up", E, ffn_, false, L.ffn_up, err) ||
                !bind_lin(b + "ffn_down", ffn_, E, false, L.ffn_down, err)) {
                return false;
            }
        }

        post_ln_ = bind_f32("v.post_ln.weight", (uint64_t)E, err);
        if (!post_ln_) return false;
        const int64_t align_in = E * (int64_t)scale_ * (int64_t)scale_;
        if (!bind_lin("mm.1", align_in, proj_dim_, true, mm1_, err) ||
            !bind_lin("mm.2", proj_dim_, proj_dim_, true, mm2_, err)) {
            return false;
        }

        img_start_ = bind_f32("v.token_embd.img_start", (uint64_t)proj_dim_, err);
        img_end_ = bind_f32("v.token_embd.img_end", (uint64_t)proj_dim_, err);
        img_newline_ = bind_f32("v.image_newline", (uint64_t)proj_dim_, err);
        if (!img_start_ || !img_end_ || !img_newline_) return false;

        return true;
    }

    bool encode_impl(const archi::vision::RgbImage& img, int max_tokens, Ds41VisionResult& out, std::string& err) {
        if (!g_) {
            err = "encoder not loaded";
            return false;
        }
        if (img.width <= 0 || img.height <= 0 || img.rgb.size() != (size_t)img.width * (size_t)img.height * 3u) {
            err = "invalid input image";
            return false;
        }
        const int eff_max_toks = max_tokens > 0 ? max_tokens : 1024;
        const Ds41ImagePlan plan = plan_ds41_image_grid(img.width, img.height, patch_, scale_, min_pixels_, eff_max_toks);
        if (plan.n_tokens <= 0 || plan.n_vit_h <= 0 || plan.n_vit_w <= 0) {
            err = "invalid planned image grid";
            return false;
        }

        const archi::vision::RgbImage rs = resize_bicubic_pad_gray127(img, plan.best_width, plan.best_height, 127);
        const std::vector<float> plane = archi::vision::normalize_rgb_planar(rs, mean_, std_);

        const int vh = plan.n_vit_h;
        const int vw = plan.n_vit_w;
        const int64_t n_pos = (int64_t)vh * (int64_t)vw;
        const int64_t E = n_embd_;
        const int64_t P = patch_;
        const int64_t PP = P * P;
        const int W = plan.best_width;
        const int H = plan.best_height;

        // 1. Raster-order patch extraction [n_pos, 3, P, P] + 2D grid positions (hpos=py, wpos=px).
        patches_.resize((size_t)(n_pos * 3 * PP));
        std::vector<int32_t> pos_y((size_t)n_pos), pos_x((size_t)n_pos);
        pool_.parallel_for(0, n_pos, [&](int64_t idx) {
            const int py = (int)(idx / vw);
            const int px = (int)(idx % vw);
            pos_y[(size_t)idx] = py;
            pos_x[(size_t)idx] = px;
            float* dst = &patches_[(size_t)(idx * 3 * PP)];
            for (int64_t c = 0; c < 3; ++c) {
                for (int64_t ky = 0; ky < P; ++ky) {
                    const float* srow = &plane[(size_t)((c * H + (int64_t)py * P + ky) * W + (int64_t)px * P)];
                    std::copy(srow, srow + P, dst + (c * P + ky) * P);
                }
            }
        });

        // 2. Linear patch embedding (no learned positional embedding).
        hidden_.resize((size_t)(n_pos * E));
        if (!archi::vision::linear_forward(pool_, patch_w_.data(), 0, 3 * PP, E,
                                           patches_.data(), n_pos, patch_b_, hidden_.data())) {
            err = "patch embedding failed";
            return false;
        }

        // 3. 2D Axial RoPE (d_head=64 -> n_dims=32, sec=16; first 16 = hpos, next 16 = wpos; NeoX half-split).
        archi::vision::VisionRopeCache rope;
        if (!archi::vision::build_vision_rope_cache(pos_y.data(), pos_x.data(), (int)n_pos, d_head_, rope)) {
            err = "2D RoPE cache build failed";
            return false;
        }

        // 4. 32-layer ViT backbone (RMSNorm -> QKV -> Full Bidirectional MHSA -> Out -> RMSNorm -> SwiGLU).
        norm_.resize((size_t)(n_pos * E));
        qkv_.resize((size_t)(n_pos * 3 * E));
        attn_.resize((size_t)(n_pos * E));
        proj_.resize((size_t)(n_pos * E));
        gate_buf_.resize((size_t)(n_pos * ffn_));
        up_buf_.resize((size_t)(n_pos * ffn_));

        for (int il = 0; il < n_layer_; ++il) {
            const Layer& L = layers_[(size_t)il];
            rms_norm_rows(pool_, hidden_.data(), L.ln1, norm_.data(), n_pos, E, eps_);
            if (!run_lin(L.qkv, norm_.data(), n_pos, qkv_.data()) ||
                !archi::vision::mhsa_full_forward(pool_, qkv_.data(), n_pos, n_head_, d_head_,
                                                  &rope, attn_.data(), attn_scratch_) ||
                !run_lin(L.attn_out, attn_.data(), n_pos, proj_.data())) {
                err = "attention failed at vision layer " + std::to_string(il);
                return false;
            }
            archi::vision::add_inplace(pool_, hidden_.data(), proj_.data(), n_pos * E);

            rms_norm_rows(pool_, hidden_.data(), L.ln2, norm_.data(), n_pos, E, eps_);
            if (!run_lin(L.ffn_gate, norm_.data(), n_pos, gate_buf_.data()) ||
                !run_lin(L.ffn_up, norm_.data(), n_pos, up_buf_.data())) {
                err = "SwiGLU gate/up failed at vision layer " + std::to_string(il);
                return false;
            }
            silu_mul_inplace(pool_, gate_buf_.data(), up_buf_.data(), n_pos * ffn_);
            if (!run_lin(L.ffn_down, gate_buf_.data(), n_pos, proj_.data())) {
                err = "SwiGLU down failed at vision layer " + std::to_string(il);
                return false;
            }
            archi::vision::add_inplace(pool_, hidden_.data(), proj_.data(), n_pos * E);
        }

        // 5. Post-RMSNorm.
        rms_norm_rows(pool_, hidden_.data(), post_ln_, hidden_.data(), n_pos, E, eps_);

        // 6. Aligner: 3x3 pixel-unshuffle (PyTorch F.unfold layout: outer C, mid dy, inner dx; bottom/right 0-pad).
        const int r = scale_;
        const int lh = plan.n_llm_h;
        const int lw = plan.n_llm_w;
        const int64_t n_grid = (int64_t)lh * (int64_t)lw;
        const int64_t align_in = E * (int64_t)r * (int64_t)r;
        unfold_buf_.assign((size_t)(n_grid * align_in), 0.0f);

        pool_.parallel_for(0, n_grid, [&](int64_t gidx) {
            const int gy = (int)(gidx / lw);
            const int gx = (int)(gidx % lw);
            float* dst = &unfold_buf_[(size_t)(gidx * align_in)];
            for (int dy = 0; dy < r; ++dy) {
                const int py = gy * r + dy;
                if (py >= vh) continue;
                for (int dx = 0; dx < r; ++dx) {
                    const int px = gx * r + dx;
                    if (px >= vw) continue;
                    const float* src = &hidden_[((size_t)py * (size_t)vw + (size_t)px) * (size_t)E];
                    const int64_t k_off = (int64_t)dy * r + dx;
                    const int64_t rr = (int64_t)r * r;
                    for (int64_t c = 0; c < E; ++c) {
                        dst[c * rr + k_off] = src[c];
                    }
                }
            }
        });

        // 7. 2-layer Aligner MLP: mm.1 -> GELU(erf) -> mm.2.
        mm_mid_.resize((size_t)(n_grid * proj_dim_));
        grid_out_.resize((size_t)(n_grid * proj_dim_));
        if (!run_lin(mm1_, unfold_buf_.data(), n_grid, mm_mid_.data())) {
            err = "aligner mm.1 failed";
            return false;
        }
        gelu_erf_inplace(pool_, mm_mid_.data(), n_grid * proj_dim_);
        if (!run_lin(mm2_, mm_mid_.data(), n_grid, grid_out_.data())) {
            err = "aligner mm.2 failed";
            return false;
        }

        // 8. Assemble deepseek41v reading-order token block:
        //    [img_start] + ([aligner_row] * lw + [image_newline]) * lh + [img_end]
        const int n_out = plan.n_tokens;
        out.embeddings.resize((size_t)n_out * (size_t)proj_dim_);
        auto put_row = [&](int row_idx, const float* src) {
            std::memcpy(&out.embeddings[(size_t)row_idx * (size_t)proj_dim_], src, (size_t)proj_dim_ * sizeof(float));
        };
        int cur = 0;
        put_row(cur++, img_start_);
        for (int gy = 0; gy < lh; ++gy) {
            for (int gx = 0; gx < lw; ++gx) {
                put_row(cur++, &grid_out_[((size_t)gy * (size_t)lw + (size_t)gx) * (size_t)proj_dim_]);
            }
            put_row(cur++, img_newline_);
        }
        put_row(cur++, img_end_);
        if (cur != n_out) {
            err = "internal token assembly mismatch";
            return false;
        }

        for (float f : out.embeddings) {
            if (!std::isfinite(f)) {
                err = "non-finite value in DeepSeek-ViT embeddings";
                return false;
            }
        }
        out.n_tokens = n_out;
        out.nx = lw;
        out.ny = lh;
        out.n_embd = proj_dim_;
        return true;
    }

    archi::vision::ThreadPool pool_;
    std::unique_ptr<archi::weights::GgufFile> g_;
    std::deque<std::vector<float>> owned_;
    std::vector<Layer> layers_;
    int patch_ = 14;
    int scale_ = 3;
    int n_embd_ = 1024;
    int ffn_ = 2816;
    int n_layer_ = 32;
    int n_head_ = 16;
    int d_head_ = 64;
    int proj_dim_ = 5120;
    int64_t min_pixels_ = 295936;
    float eps_ = 1e-6f;
    float mean_[3] = {0.5f, 0.5f, 0.5f};
    float std_[3] = {0.5f, 0.5f, 0.5f};
    std::vector<float> patch_w_;
    const float* patch_b_ = nullptr;
    const float* post_ln_ = nullptr;
    Lin mm1_, mm2_;
    const float* img_start_ = nullptr;
    const float* img_end_ = nullptr;
    const float* img_newline_ = nullptr;
    // Reusable scratch workspaces
    std::vector<float> patches_, hidden_, norm_, qkv_, attn_, proj_, gate_buf_, up_buf_;
    std::vector<float> unfold_buf_, mm_mid_, grid_out_, attn_scratch_;
};

// ResidentVision-compatible ENC / OK / QUIT line protocol loop for DeepSeek41ViTEncoder.
inline int run_ds41_vision_ipc_loop(std::istream& in, std::ostream& out, DeepSeek41ViTEncoder& enc, int max_tokens) {
    auto trim = [](const std::string& s) {
        size_t b = 0, e = s.size();
        while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
        while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
        return s.substr(b, e - b);
    };
    auto one_line = [](std::string s) {
        for (char& c : s) if (c == '\n' || c == '\r') c = ' ';
        return s;
    };
    out << "READY\n" << std::flush;
    std::string line;
    while (std::getline(in, line)) {
        line = trim(line);
        if (line.empty()) continue;
        if (line == "QUIT") break;
        if (line.compare(0, 4, "ENC ") == 0) {
            const std::string rest = trim(line.substr(4));
            const size_t sp = rest.find_last_of(" \t");
            if (sp == std::string::npos) {
                out << "ERR usage: ENC <image> <sve>\n" << std::flush;
                continue;
            }
            const std::string img_path = trim(rest.substr(0, sp));
            const std::string sve_path = trim(rest.substr(sp + 1));
            try {
                archi::vision::RgbImage img;
                std::string err;
                Ds41VisionResult res;
                if (!archi::vision::load_image_file(img_path, img, err) ||
                    !enc.encode_rgb(img, max_tokens, res, err) ||
                    !write_ds41_sve_file(sve_path, res, err)) {
                    out << "ERR " << one_line(err) << "\n" << std::flush;
                    continue;
                }
                out << "OK " << res.n_tokens << ' ' << res.nx << ' ' << res.ny << "\n" << std::flush;
            } catch (const std::exception& ex) {
                out << "ERR " << one_line(ex.what()) << "\n" << std::flush;
            }
            continue;
        }
        out << "ERR unknown command\n" << std::flush;
    }
    return 0;
}

} // namespace archi_own::ds4_vision
