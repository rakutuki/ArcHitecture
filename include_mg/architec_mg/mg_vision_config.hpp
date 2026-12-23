// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// include_mg/architec_mg/mg_vision_config.hpp - Meta Muse Glimmer 1.5 ViT-G/14 Vision config,
// aspect-ratio-preserving grid planner, Lanczos-3 resizer, 2D bilinear pos-emb interpolator,
// sparse-window & pixel-shuffle permutation builder, and zero-copy mmproj GGUF mmap loader.
//
// Primary specifications verified against:
//   * mmproj-Muse-Glimmer-1.5-30B-BF16.gguf (810 tensors, 3,852,786,720 B)
//   * Meta/HuggingFace config.json (`muse_glimmer_vision`, use_ij_pos_encoding=true)
//   * llama.cpp tools/mtmd/models/muse-glimmer.cpp & mtmd-subcontext.cpp & mtmd-image.cpp
//
// Zero external dependencies (pure C++20 stdlib + OS mmap).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "mg_gguf_loader.hpp"

namespace archi_mg::vision {

inline constexpr uint32_t kMgVitDefaultLayers       = 50u;
inline constexpr uint32_t kMgVitDefaultHidden       = 1536u;
inline constexpr uint32_t kMgVitDefaultFfn          = 8960u;
inline constexpr uint32_t kMgVitDefaultHeads        = 16u;
inline constexpr uint32_t kMgVitDefaultPatchSize    = 14u;
inline constexpr uint32_t kMgVitDefaultMergeSize    = 2u;
inline constexpr uint32_t kMgVitDefaultSparseFactor = 4u;
inline constexpr uint32_t kMgVitDefaultPosGrid      = 32u;
inline constexpr uint32_t kMgVitDefaultProjDim      = 6656u;
inline constexpr uint32_t kMgVitDefaultMaxImgTokens = 4096u;
inline constexpr float    kMgVitDefaultEps          = 1e-5f;
inline constexpr float    kMgVitDefaultRopeTheta    = 10000.0f;

struct MgVisionConfig {
    std::string projector_type = "muse-glimmer-1.5";
    bool use_ij_pos_encoding = true; // true for muse-glimmer-1.5 (no WH swap); false for legacy muse-glimmer

    uint32_t num_layers       = kMgVitDefaultLayers;
    uint32_t hidden_size      = kMgVitDefaultHidden;
    uint32_t ffn_size         = kMgVitDefaultFfn;
    uint32_t num_heads        = kMgVitDefaultHeads;
    uint32_t patch_size       = kMgVitDefaultPatchSize;
    uint32_t merge_size       = kMgVitDefaultMergeSize;
    uint32_t sparse_factor    = kMgVitDefaultSparseFactor;
    uint32_t pos_grid         = kMgVitDefaultPosGrid;
    uint32_t projection_dim   = kMgVitDefaultProjDim;
    uint32_t max_image_tokens = kMgVitDefaultMaxImgTokens;
    uint32_t adapter_hidden   = 4096u;

    float layer_norm_eps = kMgVitDefaultEps;
    float rope_theta     = kMgVitDefaultRopeTheta;
    float image_mean[3]  = {0.5f, 0.5f, 0.5f};
    float image_std[3]   = {0.5f, 0.5f, 0.5f};

    bool has_f16_weights = false; // Flagged to warn against F16 GPU repeat collapse

    uint32_t head_dim() const noexcept { return (num_heads > 0u) ? (hidden_size / num_heads) : 0u; }
    uint32_t patch_hw() const noexcept { return patch_size * merge_size; }
    uint32_t merged_dim() const noexcept { return hidden_size * merge_size * merge_size; }

    /// Every 4th layer (il = 3, 7, ..., 47) AND the last layer (il = n_layer - 1) are Global Full Attention.
    bool is_global_layer(uint32_t il) const noexcept {
        if (num_layers == 0u) return true;
        return (il + 1u == num_layers) || (sparse_factor > 0u && ((il + 1u) % sparse_factor == 0u));
    }
};

struct MgVisionGridSize {
    uint32_t target_w = 0u; // pixels (multiple of patch_size * merge_size)
    uint32_t target_h = 0u;
    uint32_t grid_w   = 0u; // patches X (= target_w / patch_size)
    uint32_t grid_h   = 0u; // patches Y (= target_h / patch_size)
    uint32_t out_w    = 0u; // output LLM tokens X (= grid_w / merge_size)
    uint32_t out_h    = 0u; // output LLM tokens Y (= grid_h / merge_size)
    uint32_t n_patches() const noexcept { return grid_w * grid_h; }
    uint32_t n_out_tokens() const noexcept { return out_w * out_h; }
};

/// Exact replica of HF MuseGlimmerImageProcessor `get_aspect_ratio_preserving_size`
/// and llama.cpp `muse_glimmer_grid_size`.
inline MgVisionGridSize plan_mg_image_grid(uint32_t img_w, uint32_t img_h,
                                           uint32_t patch_size, uint32_t merge_size,
                                           uint32_t max_tokens) noexcept {
    MgVisionGridSize g{};
    if (img_w == 0u || img_h == 0u || patch_size == 0u || merge_size == 0u || max_tokens == 0u) {
        return g;
    }
    const uint32_t patch_hw = patch_size * merge_size;
    double i_nph = static_cast<double>(img_h) / static_cast<double>(patch_hw);
    double i_npw = static_cast<double>(img_w) / static_cast<double>(patch_hw);
    const double ratio = (i_nph > 0.0) ? (i_npw / i_nph) : 1.0;
    if (i_nph * i_npw > static_cast<double>(max_tokens)) {
        i_nph = std::sqrt(static_cast<double>(max_tokens) / ratio);
        i_npw = i_nph * ratio;
    }
    const int hs[2] = {static_cast<int>(std::floor(i_nph)), static_cast<int>(std::ceil(i_nph))};
    const int ws[2] = {static_cast<int>(std::floor(i_npw)), static_cast<int>(std::ceil(i_npw))};
    const double target_ar = static_cast<double>(img_h) / static_cast<double>(img_w);

    int best_nph = -1;
    int best_npw = -1;
    double best_d = 0.0;
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
            const int nph = hs[a];
            const int npw = ws[b];
            if (nph < 1 || npw < 1 || static_cast<uint64_t>(nph) * static_cast<uint64_t>(npw) > max_tokens) {
                continue;
            }
            const double d = std::fabs(static_cast<double>(nph) / static_cast<double>(npw) - target_ar);
            const int n_tok = nph * npw;
            const int best_tok = best_nph * best_npw;
            if (best_nph < 0 || d < best_d || (d == best_d && n_tok > best_tok)) {
                best_nph = nph;
                best_npw = npw;
                best_d = d;
            }
        }
    }
    if (best_nph < 1 || best_npw < 1) {
        // Extreme aspect-ratio fallback: clamp to valid >=1 grid within max_tokens
        if (img_w >= img_h) {
            best_nph = 1;
            best_npw = static_cast<int>((std::min)(static_cast<uint32_t>(std::max(1.0, std::floor(i_npw))), max_tokens));
        } else {
            best_npw = 1;
            best_nph = static_cast<int>((std::min)(static_cast<uint32_t>(std::max(1.0, std::floor(i_nph))), max_tokens));
        }
        best_nph = (std::max)(1, best_nph);
        best_npw = (std::max)(1, best_npw);
    }

    g.out_w    = static_cast<uint32_t>(best_npw);
    g.out_h    = static_cast<uint32_t>(best_nph);
    g.grid_w   = g.out_w * merge_size;
    g.grid_h   = g.out_h * merge_size;
    g.target_w = g.grid_w * patch_size;
    g.target_h = g.grid_h * patch_size;
    return g;
}

/// High-precision Lanczos-3 separable stretch resize (matching PIL Image.Resampling.LANCZOS, PAD_NONE).
inline std::vector<uint8_t> resize_lanczos3_rgb(const uint8_t* src_rgb, uint32_t src_w, uint32_t src_h,
                                                uint32_t dst_w, uint32_t dst_h) {
    if (!src_rgb || src_w == 0u || src_h == 0u || dst_w == 0u || dst_h == 0u) return {};
    if (src_w == dst_w && src_h == dst_h) {
        return std::vector<uint8_t>(src_rgb, src_rgb + static_cast<size_t>(src_w) * src_h * 3u);
    }

    constexpr double kPi = 3.14159265358979323846;
    constexpr double kA = 3.0;
    auto lanczos = [&](double x) noexcept -> double {
        const double ax = std::fabs(x);
        if (ax < 1e-12) return 1.0;
        if (ax >= kA) return 0.0;
        const double pix = kPi * ax;
        return (kA * std::sin(pix) * std::sin(pix / kA)) / (pix * pix);
    };

    struct TapTable {
        std::vector<int32_t> xmin;
        std::vector<int32_t> count;
        std::vector<float> weights;
        int32_t max_k = 0;
    };

    auto build_taps = [&](uint32_t in_n, uint32_t out_n) -> TapTable {
        TapTable t{};
        t.xmin.resize(out_n);
        t.count.resize(out_n);
        const double scale = static_cast<double>(in_n) / static_cast<double>(out_n);
        const double filter_scale = (scale > 1.0) ? scale : 1.0;
        const double support = kA * filter_scale;
        t.max_k = static_cast<int32_t>(std::ceil(support)) * 2 + 2;
        t.weights.assign(static_cast<size_t>(out_n) * static_cast<size_t>(t.max_k), 0.0f);

        for (uint32_t o = 0u; o < out_n; ++o) {
            const double center = (static_cast<double>(o) + 0.5) * scale;
            int32_t x0 = static_cast<int32_t>(std::floor(center - support));
            int32_t x1 = static_cast<int32_t>(std::ceil(center + support));
            if (x0 < 0) x0 = 0;
            if (x1 > static_cast<int32_t>(in_n)) x1 = static_cast<int32_t>(in_n);
            const int32_t cnt = (std::max)(1, x1 - x0);
            t.xmin[o] = x0;
            t.count[o] = cnt;
            double sum = 0.0;
            float* wp = t.weights.data() + static_cast<size_t>(o) * static_cast<size_t>(t.max_k);
            for (int32_t i = 0; i < cnt; ++i) {
                const double dist = (static_cast<double>(x0 + i) + 0.5 - center) / filter_scale;
                const double w = lanczos(dist);
                wp[i] = static_cast<float>(w);
                sum += w;
            }
            const float inv = (std::fabs(sum) > 1e-12) ? static_cast<float>(1.0 / sum) : 1.0f;
            for (int32_t i = 0; i < cnt; ++i) wp[i] *= inv;
        }
        return t;
    };

    auto clamp_u8 = [](float v) noexcept -> uint8_t {
        if (v <= 0.0f) return 0u;
        if (v >= 255.0f) return 255u;
        return static_cast<uint8_t>(std::lrint(v));
    };

    // Pass 1: horizontal (src_w -> dst_w), float intermediate to avoid double rounding
    std::vector<float> tmp(static_cast<size_t>(src_h) * dst_w * 3u, 0.0f);
    if (src_w == dst_w) {
        for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = static_cast<float>(src_rgb[i]);
    } else {
        const TapTable ch = build_taps(src_w, dst_w);
        for (uint32_t y = 0u; y < src_h; ++y) {
            const uint8_t* srow = src_rgb + static_cast<size_t>(y) * src_w * 3u;
            float* drow = tmp.data() + static_cast<size_t>(y) * dst_w * 3u;
            for (uint32_t x = 0u; x < dst_w; ++x) {
                const int32_t x0 = ch.xmin[x];
                const int32_t cnt = ch.count[x];
                const float* wp = ch.weights.data() + static_cast<size_t>(x) * static_cast<size_t>(ch.max_k);
                float r = 0.0f, g = 0.0f, b = 0.0f;
                for (int32_t i = 0; i < cnt; ++i) {
                    const float w = wp[i];
                    const uint8_t* p = srow + static_cast<size_t>(x0 + i) * 3u;
                    r += w * static_cast<float>(p[0]);
                    g += w * static_cast<float>(p[1]);
                    b += w * static_cast<float>(p[2]);
                }
                drow[static_cast<size_t>(x) * 3u + 0u] = r;
                drow[static_cast<size_t>(x) * 3u + 1u] = g;
                drow[static_cast<size_t>(x) * 3u + 2u] = b;
            }
        }
    }

    // Pass 2: vertical (src_h -> dst_h)
    std::vector<uint8_t> out(static_cast<size_t>(dst_h) * dst_w * 3u, 0u);
    if (src_h == dst_h) {
        for (size_t i = 0; i < out.size(); ++i) out[i] = clamp_u8(tmp[i]);
    } else {
        const TapTable cv = build_taps(src_h, dst_h);
        for (uint32_t y = 0u; y < dst_h; ++y) {
            const int32_t y0 = cv.xmin[y];
            const int32_t cnt = cv.count[y];
            const float* wp = cv.weights.data() + static_cast<size_t>(y) * static_cast<size_t>(cv.max_k);
            uint8_t* orow = out.data() + static_cast<size_t>(y) * dst_w * 3u;
            for (uint32_t x = 0u; x < dst_w; ++x) {
                float r = 0.0f, g = 0.0f, b = 0.0f;
                for (int32_t i = 0; i < cnt; ++i) {
                    const float w = wp[i];
                    const float* p = tmp.data() + (static_cast<size_t>(y0 + i) * dst_w + x) * 3u;
                    r += w * p[0];
                    g += w * p[1];
                    b += w * p[2];
                }
                orow[static_cast<size_t>(x) * 3u + 0u] = clamp_u8(r);
                orow[static_cast<size_t>(x) * 3u + 1u] = clamp_u8(g);
                orow[static_cast<size_t>(x) * 3u + 2u] = clamp_u8(b);
            }
        }
    }
    return out;
}

/// Normalize interleaved RGB uint8 [H, W, 3] into CHW FP32 [3, H, W]: (px/255 - mean) / std.
inline std::vector<float> normalize_rgb_to_chw(const uint8_t* rgb, uint32_t w, uint32_t h,
                                               const float mean[3], const float stdv[3]) {
    const size_t hw = static_cast<size_t>(w) * static_cast<size_t>(h);
    std::vector<float> chw(3u * hw);
    const float inv255 = 1.0f / 255.0f;
    const float inv_s0 = 1.0f / stdv[0], inv_s1 = 1.0f / stdv[1], inv_s2 = 1.0f / stdv[2];
    for (size_t i = 0; i < hw; ++i) {
        chw[0u * hw + i] = (static_cast<float>(rgb[i * 3u + 0u]) * inv255 - mean[0]) * inv_s0;
        chw[1u * hw + i] = (static_cast<float>(rgb[i * 3u + 1u]) * inv255 - mean[1]) * inv_s1;
        chw[2u * hw + i] = (static_cast<float>(rgb[i * 3u + 2u]) * inv255 - mean[2]) * inv_s2;
    }
    return chw;
}

/// Bilinearly resize learned position embeddings [pos_grid * pos_grid, C] -> [grid_h * grid_w, C].
/// Matches PyTorch `F.interpolate(..., mode='bilinear', align_corners=False)` and `ggml_interpolate(BILINEAR)`.
/// When `use_ij_pos_encoding == true` (Muse Glimmer 1.5), `swap_pos_wh == false`:
///   pos_embd stored as [pos_grid_h, pos_grid_w, C] -> interpolated directly to [grid_h, grid_w, C].
inline std::vector<float> interpolate_pos_embd_bilinear(const float* src, uint32_t C,
                                                        uint32_t src_grid,
                                                        uint32_t grid_w, uint32_t grid_h,
                                                        bool use_ij_pos_encoding) {
    const uint32_t out_w = use_ij_pos_encoding ? grid_w : grid_h;
    const uint32_t out_h = use_ij_pos_encoding ? grid_h : grid_w;
    const size_t n_tok = static_cast<size_t>(grid_w) * static_cast<size_t>(grid_h);
    std::vector<float> out(n_tok * static_cast<size_t>(C), 0.0f);

    const float scale_x = static_cast<float>(src_grid) / static_cast<float>(out_w);
    const float scale_y = static_cast<float>(src_grid) / static_cast<float>(out_h);

    for (uint32_t y = 0u; y < out_h; ++y) {
        float sy = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
        if (sy < 0.0f) sy = 0.0f;
        const int32_t y0 = (std::min)(static_cast<int32_t>(std::floor(sy)), static_cast<int32_t>(src_grid) - 1);
        const int32_t y1 = (std::min)(y0 + 1, static_cast<int32_t>(src_grid) - 1);
        const float dy = sy - static_cast<float>(y0);

        for (uint32_t x = 0u; x < out_w; ++x) {
            float sx = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
            if (sx < 0.0f) sx = 0.0f;
            const int32_t x0 = (std::min)(static_cast<int32_t>(std::floor(sx)), static_cast<int32_t>(src_grid) - 1);
            const int32_t x1 = (std::min)(x0 + 1, static_cast<int32_t>(src_grid) - 1);
            const float dx = sx - static_cast<float>(x0);

            const float w00 = (1.0f - dy) * (1.0f - dx);
            const float w01 = (1.0f - dy) * dx;
            const float w10 = dy * (1.0f - dx);
            const float w11 = dy * dx;

            const float* p00 = src + (static_cast<size_t>(y0) * src_grid + static_cast<size_t>(x0)) * C;
            const float* p01 = src + (static_cast<size_t>(y0) * src_grid + static_cast<size_t>(x1)) * C;
            const float* p10 = src + (static_cast<size_t>(y1) * src_grid + static_cast<size_t>(x0)) * C;
            const float* p11 = src + (static_cast<size_t>(y1) * src_grid + static_cast<size_t>(x1)) * C;

            // Output token index in raster order (out_w x out_h): note ggml reshapes [C, out_w, out_h] -> [C, n_tok]
            float* dst = out.data() + (static_cast<size_t>(y) * out_w + static_cast<size_t>(x)) * C;
            for (uint32_t c = 0u; c < C; ++c) {
                dst[c] = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
            }
        }
    }
    return out;
}

struct MgVisionPermPlan {
    uint32_t grid_w = 0u;
    uint32_t grid_h = 0u;
    uint32_t n_tok  = 0u;
    uint32_t out_w  = 0u;
    uint32_t out_h  = 0u;
    uint32_t n_out  = 0u;

    std::vector<int32_t> sp_perm;     // [n_tok]: permuted index -> original raster index
    std::vector<int32_t> inv_perm;    // [n_tok]: original raster index -> permuted index
    std::vector<int32_t> rpos_w;      // [n_tok]: 1-indexed width pos in permuted order
    std::vector<int32_t> rpos_h;      // [n_tok]: 1-indexed height pos in permuted order
    std::vector<uint32_t> tok_win_beg; // [n_tok]: start offset of this token's sparse window
    std::vector<uint32_t> tok_win_end; // [n_tok]: end offset (exclusive) of this token's sparse window
    std::vector<int32_t> ds_perm;     // [n_tok]: pixel-shuffle gather indices (raster order)
};

/// Build sparse window grouping (pgrid x pgrid windows), 1-indexed 2D RoPE coords, and ds_perm.
inline MgVisionPermPlan build_mg_vision_perm_plan(uint32_t grid_w, uint32_t grid_h,
                                                  uint32_t pos_grid, uint32_t merge_size) {
    MgVisionPermPlan p{};
    p.grid_w = grid_w;
    p.grid_h = grid_h;
    p.n_tok  = grid_w * grid_h;
    p.out_w  = grid_w / merge_size;
    p.out_h  = grid_h / merge_size;
    p.n_out  = p.out_w * p.out_h;

    const uint32_t win = (pos_grid > 0u) ? pos_grid : 32u;
    const uint32_t nwin_h = (grid_h + win - 1u) / win;
    const uint32_t nwin_w = (grid_w + win - 1u) / win;

    p.sp_perm.reserve(p.n_tok);
    p.tok_win_beg.resize(p.n_tok, 0u);
    p.tok_win_end.resize(p.n_tok, 0u);

    for (uint32_t wy = 0u; wy < nwin_h; ++wy) {
        for (uint32_t wx = 0u; wx < nwin_w; ++wx) {
            const uint32_t beg = static_cast<uint32_t>(p.sp_perm.size());
            for (uint32_t hh = 0u; hh < win; ++hh) {
                for (uint32_t ww = 0u; ww < win; ++ww) {
                    const uint32_t gy = wy * win + hh;
                    const uint32_t gx = wx * win + ww;
                    if (gy < grid_h && gx < grid_w) {
                        p.sp_perm.push_back(static_cast<int32_t>(gy * grid_w + gx));
                    }
                }
            }
            const uint32_t end = static_cast<uint32_t>(p.sp_perm.size());
            for (uint32_t i = beg; i < end; ++i) {
                p.tok_win_beg[i] = beg;
                p.tok_win_end[i] = end;
            }
        }
    }

    p.inv_perm.resize(p.n_tok, 0);
    p.rpos_w.resize(p.n_tok, 1);
    p.rpos_h.resize(p.n_tok, 1);
    for (uint32_t i = 0u; i < p.n_tok; ++i) {
        const uint32_t orig = static_cast<uint32_t>(p.sp_perm[i]);
        p.rpos_w[i] = static_cast<int32_t>((orig % grid_w) + 1u);
        p.rpos_h[i] = static_cast<int32_t>((orig / grid_w) + 1u);
        p.inv_perm[orig] = static_cast<int32_t>(i);
    }

    p.ds_perm.reserve(p.n_tok);
    for (uint32_t oy = 0u; oy < p.out_h; ++oy) {
        for (uint32_t ox = 0u; ox < p.out_w; ++ox) {
            for (uint32_t ry = 0u; ry < merge_size; ++ry) {
                for (uint32_t rx = 0u; rx < merge_size; ++rx) {
                    const uint32_t gy = oy * merge_size + ry;
                    const uint32_t gx = ox * merge_size + rx;
                    p.ds_perm.push_back(static_cast<int32_t>(gy * grid_w + gx));
                }
            }
        }
    }
    return p;
}

struct MgVisionLayerViews {
    MgTensorView ln1_w, ln1_b;
    MgTensorView attn_q_w, attn_q_b;
    MgTensorView attn_k_w, attn_k_b;
    MgTensorView attn_v_w, attn_v_b;
    MgTensorView attn_out_w, attn_out_b;
    MgTensorView ln2_w, ln2_b;
    MgTensorView ffn_up_w, ffn_up_b;
    MgTensorView ffn_down_w, ffn_down_b;
};

/// Zero-copy mmap GGUF loader for `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf` (810 tensors).
class MgVisionGgufFile {
public:
    MgVisionGgufFile() = default;
    ~MgVisionGgufFile() { close(); }
    MgVisionGgufFile(const MgVisionGgufFile&) = delete;
    MgVisionGgufFile& operator=(const MgVisionGgufFile&) = delete;

    bool load(const std::string& path, std::string& err) {
        close();
        if (!map_file(path, err)) return false;

        size_t pos = 0u;
        auto need = [&](size_t n) -> bool { return pos + n <= map_size_; };
        auto read_u8  = [&](uint8_t& v)  -> bool { if (!need(1)) return false; v = map_base_[pos++]; return true; };
        auto read_u32 = [&](uint32_t& v) -> bool { if (!need(4)) return false; std::memcpy(&v, map_base_ + pos, 4); pos += 4; return true; };
        auto read_u64 = [&](uint64_t& v) -> bool { if (!need(8)) return false; std::memcpy(&v, map_base_ + pos, 8); pos += 8; return true; };
        auto read_f32 = [&](float& v)    -> bool { if (!need(4)) return false; std::memcpy(&v, map_base_ + pos, 4); pos += 4; return true; };
        auto read_str = [&](std::string& s) -> bool {
            uint64_t len = 0u;
            if (!read_u64(len) || !need(static_cast<size_t>(len))) return false;
            s.assign(reinterpret_cast<const char*>(map_base_ + pos), static_cast<size_t>(len));
            pos += static_cast<size_t>(len);
            return true;
        };

        auto skip_val = [&](auto& self, uint32_t vt) -> bool {
            switch (vt) {
                case 0u: case 1u: case 7u: if (!need(1)) return false; pos += 1; return true;
                case 2u: case 3u:          if (!need(2)) return false; pos += 2; return true;
                case 4u: case 5u: case 6u: if (!need(4)) return false; pos += 4; return true;
                case 10u: case 11u: case 12u: if (!need(8)) return false; pos += 8; return true;
                case 8u: { uint64_t n = 0u; if (!read_u64(n) || !need(static_cast<size_t>(n))) return false; pos += static_cast<size_t>(n); return true; }
                case 9u: {
                    uint32_t et = 0u; uint64_t cnt = 0u;
                    if (!read_u32(et) || !read_u64(cnt)) return false;
                    for (uint64_t i = 0u; i < cnt; ++i) {
                        if (!self(self, et)) return false;
                    }
                    return true;
                }
                default: return false;
            }
        };

        if (!need(24u) || std::memcmp(map_base_, "GGUF", 4u) != 0) {
            err = "mmproj: invalid GGUF magic";
            close();
            return false;
        }
        pos = 4u;
        uint32_t ver = 0u; uint64_t n_tensors = 0u, n_kv = 0u;
        if (!read_u32(ver) || !read_u64(n_tensors) || !read_u64(n_kv)) {
            err = "mmproj: truncated GGUF header";
            close();
            return false;
        }
        if (ver != 2u && ver != 3u) {
            err = "mmproj: unsupported GGUF version";
            close();
            return false;
        }

        uint64_t alignment = 32u;
        cfg_ = MgVisionConfig{};

        for (uint64_t i = 0u; i < n_kv; ++i) {
            std::string key;
            uint32_t vt = 0u;
            if (!read_str(key) || !read_u32(vt)) {
                err = "mmproj: truncated GGUF KV";
                close();
                return false;
            }
            if (key == "general.alignment" && (vt == 4u || vt == 10u)) {
                if (vt == 4u) { uint32_t v = 32u; if (!read_u32(v)) { close(); return false; } alignment = v; }
                else { if (!read_u64(alignment)) { close(); return false; } }
            } else if ((key == "clip.vision.projector_type" || key == "clip.projector_type") && vt == 8u) {
                if (!read_str(cfg_.projector_type)) { close(); return false; }
                cfg_.use_ij_pos_encoding = (cfg_.projector_type != "muse-glimmer");
            } else if (key == "clip.vision.block_count" && (vt == 4u || vt == 5u)) {
                uint32_t v = 0u; if (!read_u32(v)) { close(); return false; } cfg_.num_layers = v;
            } else if (key == "clip.vision.embedding_length" && (vt == 4u || vt == 5u)) {
                uint32_t v = 0u; if (!read_u32(v)) { close(); return false; } cfg_.hidden_size = v;
            } else if (key == "clip.vision.feed_forward_length" && (vt == 4u || vt == 5u)) {
                uint32_t v = 0u; if (!read_u32(v)) { close(); return false; } cfg_.ffn_size = v;
            } else if (key == "clip.vision.attention.head_count" && (vt == 4u || vt == 5u)) {
                uint32_t v = 0u; if (!read_u32(v)) { close(); return false; } cfg_.num_heads = v;
            } else if (key == "clip.vision.patch_size" && (vt == 4u || vt == 5u)) {
                uint32_t v = 0u; if (!read_u32(v)) { close(); return false; } cfg_.patch_size = v;
            } else if (key == "clip.vision.spatial_merge_size" && (vt == 4u || vt == 5u)) {
                uint32_t v = 0u; if (!read_u32(v)) { close(); return false; } cfg_.merge_size = v;
            } else if (key == "clip.vision.projection_dim" && (vt == 4u || vt == 5u)) {
                uint32_t v = 0u; if (!read_u32(v)) { close(); return false; } cfg_.projection_dim = v;
            } else if (key == "clip.vision.attention.layer_norm_epsilon" && vt == 6u) {
                if (!read_f32(cfg_.layer_norm_eps)) { close(); return false; }
            } else if (key == "clip.vision.image_mean" && vt == 9u) {
                uint32_t et = 0u; uint64_t cnt = 0u;
                if (!read_u32(et) || !read_u64(cnt)) { close(); return false; }
                for (uint64_t k = 0u; k < cnt; ++k) {
                    float v = 0.5f;
                    if (et == 6u) { if (!read_f32(v)) { close(); return false; } }
                    else { if (!skip_val(skip_val, et)) { close(); return false; } }
                    if (k < 3u) cfg_.image_mean[k] = v;
                }
            } else if (key == "clip.vision.image_std" && vt == 9u) {
                uint32_t et = 0u; uint64_t cnt = 0u;
                if (!read_u32(et) || !read_u64(cnt)) { close(); return false; }
                for (uint64_t k = 0u; k < cnt; ++k) {
                    float v = 0.5f;
                    if (et == 6u) { if (!read_f32(v)) { close(); return false; } }
                    else { if (!skip_val(skip_val, et)) { close(); return false; } }
                    if (k < 3u) cfg_.image_std[k] = v;
                }
            } else if (key == "clip.vision.use_ij_pos_encoding" && vt == 7u) {
                uint8_t b = 1u; if (!read_u8(b)) { close(); return false; } cfg_.use_ij_pos_encoding = (b != 0u);
            } else {
                if (!skip_val(skip_val, vt)) {
                    err = "mmproj: failed to skip GGUF KV " + key;
                    close();
                    return false;
                }
            }
        }

        if (cfg_.projector_type != "muse-glimmer-1.5" && cfg_.projector_type != "muse-glimmer") {
            err = "mmproj: unsupported clip.vision.projector_type=" + cfg_.projector_type;
            close();
            return false;
        }

        struct RawDesc {
            std::string name;
            uint32_t n_dims = 0u;
            uint64_t ne[4] = {1u, 1u, 1u, 1u};
            uint32_t gtype = 0u;
            uint64_t offset = 0u;
        };
        std::vector<RawDesc> descs;
        descs.reserve(static_cast<size_t>(n_tensors));
        for (uint64_t i = 0u; i < n_tensors; ++i) {
            RawDesc d{};
            if (!read_str(d.name) || !read_u32(d.n_dims) || d.n_dims == 0u || d.n_dims > 4u) {
                err = "mmproj: invalid tensor descriptor";
                close();
                return false;
            }
            for (uint32_t k = 0u; k < d.n_dims; ++k) {
                if (!read_u64(d.ne[k])) { err = "mmproj: truncated tensor dim"; close(); return false; }
            }
            if (!read_u32(d.gtype) || !read_u64(d.offset)) {
                err = "mmproj: truncated tensor type/offset";
                close();
                return false;
            }
            if (d.gtype == kMgGgmlF16) cfg_.has_f16_weights = true;
            descs.push_back(std::move(d));
        }

        if (alignment == 0u) alignment = 32u;
        const size_t data_base = ((pos + static_cast<size_t>(alignment) - 1u) / static_cast<size_t>(alignment)) *
                                 static_cast<size_t>(alignment);
        if (data_base > map_size_) {
            err = "mmproj: data section past EOF";
            close();
            return false;
        }

        tensors_.clear();
        for (const auto& d : descs) {
            const size_t rb = mg_ggml_row_bytes(d.gtype, d.ne[0]);
            if (rb == 0u) {
                err = "mmproj: unsupported ggml_type=" + std::to_string(d.gtype) + " on " + d.name;
                close();
                return false;
            }
            const uint64_t rows = d.ne[1] * d.ne[2] * d.ne[3];
            const size_t nbytes = rb * static_cast<size_t>(rows);
            const size_t abs_off = data_base + static_cast<size_t>(d.offset);
            if (abs_off + nbytes > map_size_) {
                err = "mmproj: tensor out of bounds: " + d.name;
                close();
                return false;
            }
            MgTensorView tv{};
            tv.name = d.name;
            tv.data = map_base_ + abs_off;
            tv.nbytes = nbytes;
            tv.row_bytes = rb;
            tv.gtype = d.gtype;
            tv.n_dims = d.n_dims;
            for (int k = 0; k < 4; ++k) tv.ne[k] = d.ne[k];
            tensors_.emplace(tv.name, tv);
        }

        // Resolve required tensors
        auto req = [&](const std::string& name, MgTensorView& out) -> bool {
            auto it = tensors_.find(name);
            if (it == tensors_.end()) {
                err = "mmproj: missing required tensor " + name;
                return false;
            }
            out = it->second;
            return true;
        };
        auto opt = [&](const std::string& name, MgTensorView& out) {
            auto it = tensors_.find(name);
            if (it != tensors_.end()) out = it->second;
            else out = MgTensorView{};
        };

        if (!req("v.patch_embd.weight", patch_embd_0_)) { close(); return false; }
        opt("v.patch_embd.weight.1", patch_embd_1_);
        if (!req("v.position_embd.weight", position_embd_)) { close(); return false; }
        if (!req("v.pre_ln.weight", pre_ln_w_) || !req("v.pre_ln.bias", pre_ln_b_)) { close(); return false; }
        if (!req("v.post_ln.weight", post_ln_w_) || !req("v.post_ln.bias", post_ln_b_)) { close(); return false; }
        if (!req("mm.0.weight", mm0_w_) || !req("mm.1.weight", mm1_w_) || !req("mm.2.weight", mm2_w_)) {
            close();
            return false;
        }

        // Derive pos_grid and adapter_hidden from actual tensor shapes
        cfg_.pos_grid = static_cast<uint32_t>(std::lrint(std::sqrt(static_cast<double>(position_embd_.ne[1]))));
        if (cfg_.pos_grid * cfg_.pos_grid != position_embd_.ne[1]) {
            err = "mmproj: v.position_embd.weight ne[1] is not a perfect square";
            close();
            return false;
        }
        cfg_.adapter_hidden = static_cast<uint32_t>(mm0_w_.ne[1]);
        cfg_.projection_dim = static_cast<uint32_t>(mm2_w_.ne[1]);

        layers_.clear();
        layers_.resize(cfg_.num_layers);
        for (uint32_t il = 0u; il < cfg_.num_layers; ++il) {
            const std::string p = "v.blk." + std::to_string(il) + ".";
            auto& L = layers_[il];
            if (!req(p + "ln1.weight", L.ln1_w) || !req(p + "ln1.bias", L.ln1_b) ||
                !req(p + "attn_q.weight", L.attn_q_w) || !req(p + "attn_q.bias", L.attn_q_b) ||
                !req(p + "attn_k.weight", L.attn_k_w) || !req(p + "attn_k.bias", L.attn_k_b) ||
                !req(p + "attn_v.weight", L.attn_v_w) || !req(p + "attn_v.bias", L.attn_v_b) ||
                !req(p + "attn_out.weight", L.attn_out_w) || !req(p + "attn_out.bias", L.attn_out_b) ||
                !req(p + "ln2.weight", L.ln2_w) || !req(p + "ln2.bias", L.ln2_b) ||
                !req(p + "ffn_up.weight", L.ffn_up_w) || !req(p + "ffn_up.bias", L.ffn_up_b) ||
                !req(p + "ffn_down.weight", L.ffn_down_w) || !req(p + "ffn_down.bias", L.ffn_down_b)) {
                close();
                return false;
            }
        }
        return true;
    }

    void close() noexcept {
        tensors_.clear();
        layers_.clear();
#if defined(_WIN32)
        if (map_base_) { UnmapViewOfFile(map_base_); map_base_ = nullptr; }
        if (h_map_) { CloseHandle(h_map_); h_map_ = nullptr; }
        if (h_file_ != INVALID_HANDLE_VALUE) { CloseHandle(h_file_); h_file_ = INVALID_HANDLE_VALUE; }
#else
        if (map_base_ && map_size_ > 0u) { munmap(const_cast<uint8_t*>(map_base_), map_size_); map_base_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
        map_size_ = 0u;
    }

    bool is_open() const noexcept { return map_base_ != nullptr; }
    const MgVisionConfig& config() const noexcept { return cfg_; }
    const MgTensorView& patch_embd_0() const noexcept { return patch_embd_0_; }
    /// Phase MG-6C: Unmap host mmproj GGUF while keeping `cfg_` intact (for on-demand deferred Vision & post-upload UMA cleanup).
    void release_mmap_keep_config() noexcept {
#if defined(_WIN32)
        if (map_base_) { UnmapViewOfFile(map_base_); map_base_ = nullptr; }
        if (h_map_) { CloseHandle(h_map_); h_map_ = nullptr; }
        if (h_file_ != INVALID_HANDLE_VALUE) { CloseHandle(h_file_); h_file_ = INVALID_HANDLE_VALUE; }
#else
        if (map_base_) { ::munmap(const_cast<uint8_t*>(map_base_), map_size_); map_base_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
        map_size_ = 0u;
        tensors_.clear();
        layers_.clear();
        patch_embd_0_ = patch_embd_1_ = position_embd_ = MgTensorView{};
        pre_ln_w_ = pre_ln_b_ = post_ln_w_ = post_ln_b_ = MgTensorView{};
        mm0_w_ = mm1_w_ = mm2_w_ = MgTensorView{};
    }

    bool is_mapped() const noexcept { return map_base_ != nullptr; }
    size_t mapped_bytes() const noexcept { return map_size_; }

    const MgTensorView& patch_embd_1() const noexcept { return patch_embd_1_; }
    const MgTensorView& position_embd() const noexcept { return position_embd_; }
    const MgTensorView& pre_ln_w() const noexcept { return pre_ln_w_; }
    const MgTensorView& pre_ln_b() const noexcept { return pre_ln_b_; }
    const MgTensorView& post_ln_w() const noexcept { return post_ln_w_; }
    const MgTensorView& post_ln_b() const noexcept { return post_ln_b_; }
    const MgTensorView& mm0_w() const noexcept { return mm0_w_; }
    const MgTensorView& mm1_w() const noexcept { return mm1_w_; }
    const MgTensorView& mm2_w() const noexcept { return mm2_w_; }
    const std::vector<MgVisionLayerViews>& layers() const noexcept { return layers_; }
    size_t tensor_count() const noexcept { return tensors_.size(); }

private:
    bool map_file(const std::string& path, std::string& err) {
#if defined(_WIN32)
        std::wstring wpath;
        int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        if (wlen <= 0) { err = "mmproj: UTF-8 path conversion failed"; return false; }
        wpath.resize(static_cast<size_t>(wlen));
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen);
        h_file_ = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (h_file_ == INVALID_HANDLE_VALUE) { err = "mmproj: failed to open " + path; return false; }
        LARGE_INTEGER fsz{};
        if (!GetFileSizeEx(h_file_, &fsz) || fsz.QuadPart <= 0) {
            err = "mmproj: invalid file size " + path;
            close();
            return false;
        }
        map_size_ = static_cast<size_t>(fsz.QuadPart);
        h_map_ = CreateFileMappingW(h_file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!h_map_) { err = "mmproj: CreateFileMappingW failed"; close(); return false; }
        map_base_ = static_cast<const uint8_t*>(MapViewOfFile(h_map_, FILE_MAP_READ, 0, 0, 0));
        if (!map_base_) { err = "mmproj: MapViewOfFile failed"; close(); return false; }
        return true;
#else
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) { err = "mmproj: open failed " + path; return false; }
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size <= 0) { err = "mmproj: fstat failed"; close(); return false; }
        map_size_ = static_cast<size_t>(st.st_size);
        void* p = ::mmap(nullptr, map_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (p == MAP_FAILED) { err = "mmproj: mmap failed"; close(); return false; }
        map_base_ = static_cast<const uint8_t*>(p);
        return true;
#endif
    }

#if defined(_WIN32)
    HANDLE h_file_ = INVALID_HANDLE_VALUE;
    HANDLE h_map_ = nullptr;
#else
    int fd_ = -1;
#endif
    const uint8_t* map_base_ = nullptr;
    size_t map_size_ = 0u;

    MgVisionConfig cfg_{};
    std::unordered_map<std::string, MgTensorView> tensors_;
    MgTensorView patch_embd_0_, patch_embd_1_, position_embd_;
    MgTensorView pre_ln_w_, pre_ln_b_, post_ln_w_, post_ln_b_;
    MgTensorView mm0_w_, mm1_w_, mm2_w_;
    std::vector<MgVisionLayerViews> layers_;
};

} // namespace archi_mg::vision
