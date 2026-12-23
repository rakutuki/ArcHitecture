// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// engine_mg/vision/mg_vision_encoder.hpp - Xe2 SYCL BF16 ViT-G/14 Vision Encoder
// for ArcHitecture-MG (Meta Muse Glimmer 1.5, 50-layer ViT, width=1536, patch=14,
// use_ij_pos_encoding=true, 32x32 sparse block-diagonal + 13 global layers, 2x2 pixel-shuffle,
// 3-layer exact erf-GELU BF16 adapter/projector -> 6656d).
//
// Design guarantees:
//   * Zero modifications to architec-vision.exe / architec-ds4-vision.exe / engine/.
//   * Zero temporary %TEMP%\vis-* directories or .sve files (in-memory embeddings direct to GPU).
//   * BF16 weights + FP32 accumulation + Xe2 XMX DPAS GEMM (eliminates F16 GPU repeat collapse).
//   * Automatic VRAM-aware resident vs layer-streaming execution (3.58 GiB resident on B70 32 GB,
//     or ~70 MiB layer-streaming fallback when free VRAM is tight / UMA).
//   * Strict ContractionOff == 0, h.depends_on == 0, AVX-512 in generic TU == 0.
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "architec_mg/mg_vision_config.hpp"
#include "../kernels/mg_quant_kernels.hpp"
#include "vision/image_codec_b70.hpp"

namespace archi_mg::vision {

struct MgVisionEncodeResult {
    uint32_t n_tokens = 0u;
    uint32_t out_w    = 0u;
    uint32_t out_h    = 0u;
    uint32_t proj_dim = 0u;
    double encode_ms  = 0.0;
    std::vector<float> embeddings; // [n_tokens, proj_dim] FP32
};

namespace detail_mg_vit {

inline float f32_gelu_erf(float x) noexcept {
    constexpr float kInvSqrt2 = 0.70710678118654752440f;
    return 0.5f * x * (1.0f + sycl::erf(x * kInvSqrt2));
}

inline uint16_t f32_to_bf16_rne_host(float f) noexcept {
    uint32_t x = 0u;
    std::memcpy(&x, &f, 4u);
    const uint32_t lsb = (x >> 16) & 1u;
    x += 0x7FFFu + lsb;
    return static_cast<uint16_t>(x >> 16);
}

inline float bf16_to_f32_host(uint16_t h) noexcept {
    uint32_t bits = static_cast<uint32_t>(h) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, 4u);
    return out;
}

/// Convert any 2D weight matrix [N, K] (BF16/F32/F16) into host BF16 buffer [N, K].
inline bool extract_matrix_bf16_host(const MgTensorView& tv, std::vector<uint16_t>& out, std::string& err) {
    const uint64_t K = tv.ne[0];
    const uint64_t N = tv.ne[1];
    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(K);
    out.resize(total);
    if (tv.gtype == kMgGgmlBF16) {
        std::memcpy(out.data(), tv.data, total * sizeof(uint16_t));
        return true;
    }
    std::vector<float> row(static_cast<size_t>(K));
    for (uint64_t r = 0u; r < N; ++r) {
        if (!mg_dequantize_row_cpu(tv.data + static_cast<size_t>(r) * tv.row_bytes,
                                   tv.gtype, static_cast<uint32_t>(K), row.data())) {
            err = "mmproj: failed to dequantize matrix " + tv.name;
            return false;
        }
        uint16_t* dst = out.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
        for (uint64_t k = 0u; k < K; ++k) dst[k] = f32_to_bf16_rne_host(row[k]);
    }
    return true;
}

inline bool extract_vec_f32_host(const MgTensorView& tv, std::vector<float>& out, std::string& err) {
    const size_t n = static_cast<size_t>(tv.numel());
    out.resize(n);
    if (tv.gtype == kMgGgmlF32) {
        std::memcpy(out.data(), tv.data, n * sizeof(float));
        return true;
    }
    const uint32_t ne0 = static_cast<uint32_t>(tv.ne[0]);
    const uint64_t rows = tv.ne[1] * tv.ne[2] * tv.ne[3];
    for (uint64_t r = 0u; r < rows; ++r) {
        if (!mg_dequantize_row_cpu(tv.data + static_cast<size_t>(r) * tv.row_bytes,
                                   tv.gtype, ne0, out.data() + static_cast<size_t>(r) * ne0)) {
            err = "mmproj: failed to extract f32 vector " + tv.name;
            return false;
        }
    }
    return true;
}

// ---- Xe2 SYCL Kernels (strict ContractionOff == 0, h.depends_on == 0) ----

struct VitPatchConvPosKernel {
    const float* chw;        // [3, H, W]
    const float* w_patch;    // [E, 3 * P * P] (pre-summed w0 + w1 for still image)
    const float* pos_emb;    // [n_tok, E]
    float* out;              // [n_tok, E]
    uint32_t grid_w;
    uint32_t grid_h;
    uint32_t img_w;
    uint32_t img_h;
    uint32_t P;
    uint32_t E;

    void operator()(sycl::nd_item<1> it) const {
        const size_t gid = it.get_global_id(0);
        const size_t total = static_cast<size_t>(grid_w) * grid_h * E;
        if (gid >= total) return;
        const uint32_t e = static_cast<uint32_t>(gid % E);
        const uint32_t tok = static_cast<uint32_t>(gid / E);
        const uint32_t py = tok / grid_w;
        const uint32_t px = tok % grid_w;
        const uint32_t y0 = py * P;
        const uint32_t x0 = px * P;
        const size_t hw = static_cast<size_t>(img_w) * img_h;
        const size_t k_dim = static_cast<size_t>(3u) * P * P;
        const float* we = w_patch + static_cast<size_t>(e) * k_dim;

        float acc = 0.0f;
        for (uint32_t c = 0u; c < 3u; ++c) {
            const float* ch_base = chw + static_cast<size_t>(c) * hw;
            const float* wc = we + static_cast<size_t>(c) * P * P;
            for (uint32_t dy = 0u; dy < P; ++dy) {
                const float* img_row = ch_base + static_cast<size_t>(y0 + dy) * img_w + x0;
                const float* w_row = wc + static_cast<size_t>(dy) * P;
                for (uint32_t dx = 0u; dx < P; ++dx) {
                    acc = sycl::fma(w_row[dx], img_row[dx], acc);
                }
            }
        }
        out[gid] = acc + pos_emb[gid];
    }
};

struct VitGatherRowsKernel {
    const float* src;    // [T, D]
    const int32_t* perm; // [T]
    float* dst;          // [T, D]
    uint32_t T;
    uint32_t D;

    void operator()(sycl::nd_item<1> it) const {
        const size_t gid = it.get_global_id(0);
        const size_t total = static_cast<size_t>(T) * D;
        if (gid >= total) return;
        const uint32_t d = static_cast<uint32_t>(gid % D);
        const uint32_t t = static_cast<uint32_t>(gid / D);
        const uint32_t s = static_cast<uint32_t>(perm[t]);
        dst[gid] = src[static_cast<size_t>(s) * D + d];
    }
};

struct VitLayerNormKernel {
    const float* X;
    const float* W;
    const float* B;
    float* Y;
    uint32_t T;
    uint32_t D;
    float eps;
    sycl::local_accessor<float, 1> smem;

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t t = static_cast<uint32_t>(it.get_group(0));
        if (t >= T) return;
        const uint32_t lid = static_cast<uint32_t>(it.get_local_id(0));
        const uint32_t wg = static_cast<uint32_t>(it.get_local_range(0));
        const float* xr = X + static_cast<size_t>(t) * D;
        float* yr = Y + static_cast<size_t>(t) * D;

        float sum = 0.0f;
        for (uint32_t d = lid; d < D; d += wg) sum += xr[d];
        smem[lid] = sum;
        it.barrier(sycl::access::fence_space::local_space);
        for (uint32_t s = wg >> 1; s > 0u; s >>= 1) {
            if (lid < s) smem[lid] += smem[lid + s];
            it.barrier(sycl::access::fence_space::local_space);
        }
        const float mean = smem[0] / static_cast<float>(D);
        it.barrier(sycl::access::fence_space::local_space);

        float vsum = 0.0f;
        for (uint32_t d = lid; d < D; d += wg) {
            const float diff = xr[d] - mean;
            vsum = sycl::fma(diff, diff, vsum);
        }
        smem[lid] = vsum;
        it.barrier(sycl::access::fence_space::local_space);
        for (uint32_t s = wg >> 1; s > 0u; s >>= 1) {
            if (lid < s) smem[lid] += smem[lid + s];
            it.barrier(sycl::access::fence_space::local_space);
        }
        const float inv_std = sycl::rsqrt(smem[0] / static_cast<float>(D) + eps);
        for (uint32_t d = lid; d < D; d += wg) {
            const float nrm = (xr[d] - mean) * inv_std;
            yr[d] = sycl::fma(nrm, W[d], B[d]);
        }
    }
};

struct VitAddBiasKernel {
    float* Y;
    const float* B;
    uint32_t T;
    uint32_t N;
    int32_t apply_gelu;

    void operator()(sycl::nd_item<1> it) const {
        const size_t gid = it.get_global_id(0);
        const size_t total = static_cast<size_t>(T) * N;
        if (gid >= total) return;
        const uint32_t n = static_cast<uint32_t>(gid % N);
        float v = Y[gid] + (B ? B[n] : 0.0f);
        if (apply_gelu) v = f32_gelu_erf(v);
        Y[gid] = v;
    }
};

struct VitAddResidualBiasKernel {
    float* X;
    const float* Y;
    const float* B;
    uint32_t T;
    uint32_t D;

    void operator()(sycl::nd_item<1> it) const {
        const size_t gid = it.get_global_id(0);
        const size_t total = static_cast<size_t>(T) * D;
        if (gid >= total) return;
        const uint32_t d = static_cast<uint32_t>(gid % D);
        X[gid] = X[gid] + Y[gid] + (B ? B[d] : 0.0f);
    }
};

/// 2D RoPE on Q and K ([T, H, Hd]), mode=0 (interleaved pairs (2k, 2k+1)):
///   first half [0, Hd/2) uses rpos_w (1-indexed), second half [Hd/2, Hd) uses rpos_h (1-indexed).
struct VitRope2dKernel {
    float* Q;
    float* K;
    const float* bQ;
    const float* bK;
    const int32_t* pos_w;
    const int32_t* pos_h;
    uint32_t T;
    uint32_t H;
    uint32_t Hd;
    float theta;

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t half_pairs = Hd >> 1; // total pairs per head
        const size_t gid = it.get_global_id(0);
        const size_t total = static_cast<size_t>(T) * H * half_pairs;
        if (gid >= total) return;

        const uint32_t pair = static_cast<uint32_t>(gid % half_pairs);
        const size_t th = gid / half_pairs;
        const uint32_t h = static_cast<uint32_t>(th % H);
        const uint32_t t = static_cast<uint32_t>(th / H);

        const uint32_t half_dim = Hd >> 1;
        const uint32_t q_pairs = half_dim >> 1; // pairs per axis (24 for Hd=96)
        const bool is_h_axis = (pair >= q_pairs);
        const uint32_t axis_pair = is_h_axis ? (pair - q_pairs) : pair;
        const float pos = static_cast<float>(is_h_axis ? pos_h[t] : pos_w[t]);
        const float exponent = -2.0f * static_cast<float>(axis_pair) / static_cast<float>(half_dim);
        const float angle = pos * sycl::pow(theta, exponent);
        const float cs = sycl::cos(angle);
        const float sn = sycl::sin(angle);

        const uint32_t d0 = pair * 2u;
        const uint32_t d1 = d0 + 1u;
        const uint32_t col0 = h * Hd + d0;
        const uint32_t col1 = h * Hd + d1;
        const size_t idx0 = static_cast<size_t>(t) * (H * Hd) + col0;
        const size_t idx1 = idx0 + 1u;

        const float q0 = Q[idx0] + (bQ ? bQ[col0] : 0.0f);
        const float q1 = Q[idx1] + (bQ ? bQ[col1] : 0.0f);
        Q[idx0] = q0 * cs - q1 * sn;
        Q[idx1] = q0 * sn + q1 * cs;

        const float k0 = K[idx0] + (bK ? bK[col0] : 0.0f);
        const float k1 = K[idx1] + (bK ? bK[col1] : 0.0f);
        K[idx0] = k0 * cs - k1 * sn;
        K[idx1] = k0 * sn + k1 * cs;
    }
};

/// Bidirectional Online Softmax Attention (both 32x32 sparse window and full global layers).
/// 1 SIMD16 subgroup handles one (query_tok, head) pair; supports arbitrary Hd <= 128 (Hd=96 -> 6 elems/lane).
struct VitAttnOnlineKernel {
    const float* Q;          // [T, H * Hd]
    const float* K;          // [T, H * Hd]
    const float* V;          // [T, H * Hd]
    const float* bV;         // [H * Hd]
    float* O;                // [T, H * Hd]
    const uint32_t* win_beg; // [T] (nullptr for global layer)
    const uint32_t* win_end; // [T] (nullptr for global layer)
    uint32_t T;
    uint32_t H;
    uint32_t Hd;
    float scale;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const size_t sg_id = it.get_global_id(0) / 16u;
        const size_t total_qh = static_cast<size_t>(T) * H;
        if (sg_id >= total_qh) return;

        const uint32_t h = static_cast<uint32_t>(sg_id % H);
        const uint32_t qt = static_cast<uint32_t>(sg_id / H);
        const uint32_t E = H * Hd;

        const uint32_t k_beg = win_beg ? win_beg[qt] : 0u;
        const uint32_t k_end = win_end ? win_end[qt] : T;

        // Up to 8 elements per lane -> supports Hd up to 128 (96 uses 6 slots)
        float q_reg[8];
        float o_reg[8];
        float bv_reg[8];
        const float* qr = Q + static_cast<size_t>(qt) * E + h * Hd;
        const float* bvh = bV ? (bV + h * Hd) : nullptr;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t d = lane + static_cast<uint32_t>(i) * 16u;
            q_reg[i] = (d < Hd) ? qr[d] : 0.0f;
            bv_reg[i] = (bvh && d < Hd) ? bvh[d] : 0.0f;
            o_reg[i] = 0.0f;
        }

        float m_max = -1e30f;
        float l_sum = 0.0f;

        for (uint32_t kt = k_beg; kt < k_end; ++kt) {
            const float* kr = K + static_cast<size_t>(kt) * E + h * Hd;
            float p_dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t d = lane + static_cast<uint32_t>(i) * 16u;
                if (d < Hd) p_dot = sycl::fma(q_reg[i], kr[d], p_dot);
            }
            const float score = sycl::reduce_over_group(sg, p_dot, sycl::plus<float>()) * scale;

            const float new_m = (score > m_max) ? score : m_max;
            const float exp_old = sycl::exp(m_max - new_m);
            const float exp_cur = sycl::exp(score - new_m);
            l_sum = l_sum * exp_old + exp_cur;
            m_max = new_m;

            const float* vr = V + static_cast<size_t>(kt) * E + h * Hd;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t d = lane + static_cast<uint32_t>(i) * 16u;
                if (d < Hd) {
                    o_reg[i] = sycl::fma(exp_cur, vr[d] + bv_reg[i], o_reg[i] * exp_old);
                }
            }
        }

        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        float* orow = O + static_cast<size_t>(qt) * E + h * Hd;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t d = lane + static_cast<uint32_t>(i) * 16u;
            if (d < Hd) orow[d] = o_reg[i] * inv_l;
        }
    }
};

/// Pixel-shuffle downsample (channel-outer):
///   out[o, c * (ds*ds) + s] = x[ds_perm[o * (ds*ds) + s], c]
struct VitPixelShuffleKernel {
    const float* X;          // [n_tok, E]
    const int32_t* ds_perm;  // [n_out * ds2]
    float* Y;                // [n_out, E * ds2]
    uint32_t n_out;
    uint32_t E;
    uint32_t ds2;

    void operator()(sycl::nd_item<1> it) const {
        const size_t gid = it.get_global_id(0);
        const uint32_t out_dim = E * ds2;
        const size_t total = static_cast<size_t>(n_out) * out_dim;
        if (gid >= total) return;

        const uint32_t col = static_cast<uint32_t>(gid % out_dim);
        const uint32_t o = static_cast<uint32_t>(gid / out_dim);
        const uint32_t c = col / ds2;
        const uint32_t s = col % ds2;
        const uint32_t src_tok = static_cast<uint32_t>(ds_perm[static_cast<size_t>(o) * ds2 + s]);
        Y[gid] = X[static_cast<size_t>(src_tok) * E + c];
    }
};

} // namespace detail_mg_vit

class MgVisionEncoder {
public:
    MgVisionEncoder() = default;
    ~MgVisionEncoder() { release(); }
    MgVisionEncoder(const MgVisionEncoder&) = delete;
    MgVisionEncoder& operator=(const MgVisionEncoder&) = delete;

    /// Load mmproj GGUF onto the given in-order SYCL queue.
    /// If `ondemand` is true (default on 258V UMA), validates headers and closes host mmap immediately
    /// (0 B GPU VRAM, 0 B host RAM) until the first image request arrives.
    /// If `resident_weights` is true (default when free VRAM >= 5.5 GiB), keeps all 50 layers BF16 in VRAM.
    /// Otherwise automatically streams one layer at a time (~70 MiB VRAM).
    bool load(sycl::queue& q, const std::string& mmproj_path, std::string& err,
              bool force_streaming = false, bool ondemand = false, bool release_after_encode = false) {
        release();
        q_ = &q;
        mmproj_path_ = mmproj_path;
        force_streaming_ = force_streaming;
        ondemand_ = ondemand;
        release_after_encode_ = release_after_encode;

        if (!gguf_.load(mmproj_path, err)) {
            release();
            return false;
        }
        const auto& cfg = gguf_.config();

        if (cfg.has_f16_weights) {
            std::fprintf(stderr,
                         "[mg-vision] WARNING: mmproj contains F16 weights; BF16 mmproj-Muse-Glimmer-1.5-30B-BF16.gguf "
                         "is recommended to avoid F16 GPU repetition artifacts.\n");
        }

        if (ondemand_) {
            // Validate headers only; close host mmap so 0 B GPU VRAM and 0 B OS page-cache remain until an image arrives.
            gguf_.release_mmap_keep_config();
            weights_uploaded_ = false;
            resident_layers_ = false;
            vram_bytes_ = 0u;
            loaded_ = true;
            return true;
        }

        if (!upload_weights_from_open_gguf(err)) {
            release();
            return false;
        }
        loaded_ = true;
        return true;
    }

    /// Release GPU weights & host mmap while keeping config & path ready for future on-demand reload.
    void unload_weights_keep_config() noexcept {
        if (q_) {
            try { q_->wait(); } catch (...) {}
            auto sfree = [&](auto*& p) {
                if (p) { try { sycl::free(p, *q_); } catch (...) {} p = nullptr; }
            };
            sfree(d_patch_w_);
            sfree(d_pre_ln_w_); sfree(d_pre_ln_b_);
            sfree(d_post_ln_w_); sfree(d_post_ln_b_);
            sfree(d_mm0_w_); sfree(d_mm1_w_); sfree(d_mm2_w_);
            for (auto& DL : dev_layers_) {
                sfree(DL.ln1_w); sfree(DL.ln1_b);
                sfree(DL.q_w); sfree(DL.q_b);
                sfree(DL.k_w); sfree(DL.k_b);
                sfree(DL.v_w); sfree(DL.v_b);
                sfree(DL.o_w); sfree(DL.o_b);
                sfree(DL.ln2_w); sfree(DL.ln2_b);
                sfree(DL.up_w); sfree(DL.up_b);
                sfree(DL.down_w); sfree(DL.down_b);
            }
            dev_layers_.clear();
        }
        patch_w_merged_host_.clear();
        pos_embd_host_.clear();
        gguf_.release_mmap_keep_config();
        vram_bytes_ = 0u;
        resident_layers_ = false;
        weights_uploaded_ = false;
    }

    void release() noexcept {
        unload_weights_keep_config();
        gguf_.close();
        q_ = nullptr;
        mmproj_path_.clear();
        force_streaming_ = false;
        ondemand_ = false;
        release_after_encode_ = false;
        loaded_ = false;
    }

    bool is_loaded() const noexcept { return loaded_; }
    bool is_resident() const noexcept { return resident_layers_; }
    bool is_ondemand() const noexcept { return ondemand_; }
    bool is_weights_uploaded() const noexcept { return weights_uploaded_; }
    uint64_t vram_bytes() const noexcept { return vram_bytes_; }
    size_t host_mapped_bytes() const noexcept { return gguf_.mapped_bytes(); }
    const MgVisionConfig& config() const noexcept { return gguf_.config(); }

    /// Encode an image file (PNG/JPEG/BMP/GIF/WebP via Win32 WIC, zero temp files).
    bool encode_image_file(const std::string& path, uint32_t max_tokens,
                           MgVisionEncodeResult& out, std::string& err) {
        archi::vision::RgbImage img;
        if (!archi::vision::load_image_file(path, img, err)) return false;
        return encode_rgb(img.rgb.data(), static_cast<uint32_t>(img.width), static_cast<uint32_t>(img.height),
                          max_tokens, out, err);
    }

    /// Encode an in-memory encoded image buffer (PNG/JPEG/BMP/GIF/WebP via Win32 WIC, zero temp files).
    bool encode_image_memory(const uint8_t* data, size_t size, uint32_t max_tokens,
                             MgVisionEncodeResult& out, std::string& err) {
        archi::vision::RgbImage img;
        if (!archi::vision::decode_image_memory(data, size, img, err)) return false;
        return encode_rgb(img.rgb.data(), static_cast<uint32_t>(img.width), static_cast<uint32_t>(img.height),
                          max_tokens, out, err);
    }

    /// Encode raw interleaved RGB uint8 [H, W, 3] on Xe2 SYCL GPU -> [n_out, projection_dim] FP32.
    bool encode_rgb(const uint8_t* rgb, uint32_t img_w, uint32_t img_h,
                    uint32_t max_tokens, MgVisionEncodeResult& out, std::string& err) {
        if (!loaded_ || !q_) { err = "mg-vision: encoder not loaded"; return false; }
        const auto t0 = std::chrono::steady_clock::now();
        if (!weights_uploaded_) {
            if (!ensure_weights_uploaded(err)) return false;
        }
        struct PostEncodeScope {
            MgVisionEncoder* self;
            ~PostEncodeScope() {
                if (self && self->release_after_encode_) {
                    self->unload_weights_keep_config();
                }
            }
        } post_scope{this};
        const auto& cfg = gguf_.config();
        const uint32_t eff_max = (max_tokens > 0u) ? max_tokens : cfg.max_image_tokens;

        const MgVisionGridSize grid = plan_mg_image_grid(img_w, img_h, cfg.patch_size, cfg.merge_size, eff_max);
        if (grid.n_patches() == 0u || grid.n_out_tokens() == 0u) {
            err = "mg-vision: invalid image dimensions";
            return false;
        }

        const std::vector<uint8_t> resized = resize_lanczos3_rgb(rgb, img_w, img_h, grid.target_w, grid.target_h);
        const std::vector<float> chw = normalize_rgb_to_chw(resized.data(), grid.target_w, grid.target_h,
                                                            cfg.image_mean, cfg.image_std);
        const std::vector<float> pos_interp = interpolate_pos_embd_bilinear(
            pos_embd_host_.data(), cfg.hidden_size, cfg.pos_grid,
            grid.grid_w, grid.grid_h, cfg.use_ij_pos_encoding);
        const MgVisionPermPlan plan = build_mg_vision_perm_plan(
            grid.grid_w, grid.grid_h, cfg.pos_grid, cfg.merge_size);

        const uint32_t T = plan.n_tok;
        const uint32_t E = cfg.hidden_size;
        const uint32_t FF = cfg.ffn_size;
        const uint32_t H = cfg.num_heads;
        const uint32_t Hd = cfg.head_dim();
        const uint32_t ds2 = cfg.merge_size * cfg.merge_size;
        const uint32_t n_out = plan.n_out;
        const uint32_t merged_d = E * ds2;
        const uint32_t ad_d = cfg.adapter_hidden;
        const uint32_t proj_d = cfg.projection_dim;

        // Allocate ephemeral per-image activation workspace and free deterministically on scope exit
        float* d_chw = nullptr;
        float* d_pos_emb = nullptr;
        float* d_x0 = nullptr;
        float* d_x1 = nullptr;
        float* d_norm = nullptr;
        float* d_q = nullptr;
        float* d_k = nullptr;
        float* d_v = nullptr;
        float* d_attn = nullptr;
        float* d_ffn = nullptr;
        uint16_t* d_x_bf16 = nullptr;
        int32_t* d_sp_perm = nullptr;
        int32_t* d_inv_perm = nullptr;
        int32_t* d_rpos_w = nullptr;
        int32_t* d_rpos_h = nullptr;
        uint32_t* d_win_beg = nullptr;
        uint32_t* d_win_end = nullptr;
        int32_t* d_ds_perm = nullptr;
        float* d_merged = nullptr;
        float* d_ad0 = nullptr;
        float* d_ad1 = nullptr;
        float* d_proj = nullptr;

        auto cleanup = [&]() noexcept {
            if (!q_) return;
            try { q_->wait(); } catch (...) {}
            auto sf = [&](auto*& p) { if (p) { try { sycl::free(p, *q_); } catch (...) {} p = nullptr; } };
            sf(d_chw); sf(d_pos_emb); sf(d_x0); sf(d_x1); sf(d_norm);
            sf(d_q); sf(d_k); sf(d_v); sf(d_attn); sf(d_ffn); sf(d_x_bf16);
            sf(d_sp_perm); sf(d_inv_perm); sf(d_rpos_w); sf(d_rpos_h);
            sf(d_win_beg); sf(d_win_end); sf(d_ds_perm);
            sf(d_merged); sf(d_ad0); sf(d_ad1); sf(d_proj);
        };

        auto alloc_f = [&](float*& p, size_t n) -> bool {
            p = sycl::malloc_device<float>(n, *q_);
            return p != nullptr;
        };
        const size_t max_bf16_in = (std::max)({static_cast<size_t>(T) * E,
                                               static_cast<size_t>(T) * FF,
                                               static_cast<size_t>(n_out) * merged_d,
                                               static_cast<size_t>(n_out) * ad_d});
        if (!alloc_f(d_chw, chw.size()) || !alloc_f(d_pos_emb, pos_interp.size()) ||
            !alloc_f(d_x0, static_cast<size_t>(T) * E) || !alloc_f(d_x1, static_cast<size_t>(T) * E) ||
            !alloc_f(d_norm, static_cast<size_t>(T) * E) || !alloc_f(d_q, static_cast<size_t>(T) * E) ||
            !alloc_f(d_k, static_cast<size_t>(T) * E) || !alloc_f(d_v, static_cast<size_t>(T) * E) ||
            !alloc_f(d_attn, static_cast<size_t>(T) * E) || !alloc_f(d_ffn, static_cast<size_t>(T) * FF) ||
            !(d_x_bf16 = sycl::malloc_device<uint16_t>(max_bf16_in, *q_)) ||
            !(d_sp_perm = sycl::malloc_device<int32_t>(T, *q_)) ||
            !(d_inv_perm = sycl::malloc_device<int32_t>(T, *q_)) ||
            !(d_rpos_w = sycl::malloc_device<int32_t>(T, *q_)) ||
            !(d_rpos_h = sycl::malloc_device<int32_t>(T, *q_)) ||
            !(d_win_beg = sycl::malloc_device<uint32_t>(T, *q_)) ||
            !(d_win_end = sycl::malloc_device<uint32_t>(T, *q_)) ||
            !(d_ds_perm = sycl::malloc_device<int32_t>(T, *q_)) ||
            !alloc_f(d_merged, static_cast<size_t>(n_out) * merged_d) ||
            !alloc_f(d_ad0, static_cast<size_t>(n_out) * ad_d) ||
            !alloc_f(d_ad1, static_cast<size_t>(n_out) * ad_d) ||
            !alloc_f(d_proj, static_cast<size_t>(n_out) * proj_d)) {
            cleanup();
            err = "mg-vision: VRAM OOM allocating activation buffers";
            return false;
        }

        q_->memcpy(d_chw, chw.data(), chw.size() * sizeof(float));
        q_->memcpy(d_pos_emb, pos_interp.data(), pos_interp.size() * sizeof(float));
        q_->memcpy(d_sp_perm, plan.sp_perm.data(), T * sizeof(int32_t));
        q_->memcpy(d_inv_perm, plan.inv_perm.data(), T * sizeof(int32_t));
        q_->memcpy(d_rpos_w, plan.rpos_w.data(), T * sizeof(int32_t));
        q_->memcpy(d_rpos_h, plan.rpos_h.data(), T * sizeof(int32_t));
        q_->memcpy(d_win_beg, plan.tok_win_beg.data(), T * sizeof(uint32_t));
        q_->memcpy(d_win_end, plan.tok_win_end.data(), T * sizeof(uint32_t));
        q_->memcpy(d_ds_perm, plan.ds_perm.data(), T * sizeof(int32_t));

        constexpr size_t wg = 256u;
        auto round_up = [](size_t n, size_t m) -> size_t { return ((n + m - 1u) / m) * m; };

        // 1. Patchify conv + learned position embedding -> d_x0 [T, E]
        {
            const size_t gs = round_up(static_cast<size_t>(T) * E, wg);
            q_->submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(gs, wg),
                               detail_mg_vit::VitPatchConvPosKernel{
                                   d_chw, d_patch_w_, d_pos_emb, d_x0,
                                   grid.grid_w, grid.grid_h, grid.target_w, grid.target_h, cfg.patch_size, E});
            });
        }

        // 2. Sparse-window permutation -> d_x1 [T, E]
        {
            const size_t gs = round_up(static_cast<size_t>(T) * E, wg);
            q_->submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(gs, wg),
                               detail_mg_vit::VitGatherRowsKernel{d_x0, d_sp_perm, d_x1, T, E});
            });
        }

        // 3. Pre-LayerNorm -> d_x0 [T, E] (residual stream starts in d_x0)
        auto launch_ln = [&](const float* src, const float* w, const float* b, float* dst) {
            constexpr size_t ln_wg = 256u;
            q_->submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> smem(sycl::range<1>(ln_wg), h);
                h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * ln_wg, ln_wg),
                               detail_mg_vit::VitLayerNormKernel{src, w, b, dst, T, E, cfg.layer_norm_eps, smem});
            });
        };
        launch_ln(d_x1, d_pre_ln_w_, d_pre_ln_b_, d_x0);

        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(Hd));
        const size_t rope_gs = round_up(static_cast<size_t>(T) * H * (Hd >> 1), wg);
        const size_t attn_gs = round_up(static_cast<size_t>(T) * H * 16u, wg);
        const size_t te_gs   = round_up(static_cast<size_t>(T) * E, wg);
        const size_t tff_gs  = round_up(static_cast<size_t>(T) * FF, wg);

        // 4. 50 ViT Transformer layers
        for (uint32_t il = 0u; il < cfg.num_layers; ++il) {
            DevVitLayer* DL_ptr = nullptr;
            if (resident_layers_) {
                DL_ptr = &dev_layers_[il];
            } else {
                DL_ptr = &dev_layers_[0];
                if (!stream_layer_to_device(il, *DL_ptr, err)) {
                    cleanup();
                    return false;
                }
            }
            const DevVitLayer& DL = *DL_ptr;

            // ln1 -> d_norm
            launch_ln(d_x0, DL.ln1_w, DL.ln1_b, d_norm);
            kernels::launch_mg_convert_x_bf16(*q_, d_norm, d_x_bf16, T, E);

            // Q, K, V projections (Xe2 XMX BF16 DPAS GEMM)
            kernels::launch_mg_bf16_gemm(*q_, DL.q_w, d_norm, d_q, T, E, E, false, d_x_bf16, nullptr);
            kernels::launch_mg_bf16_gemm(*q_, DL.k_w, d_norm, d_k, T, E, E, false, d_x_bf16, nullptr);
            kernels::launch_mg_bf16_gemm(*q_, DL.v_w, d_norm, d_v, T, E, E, false, d_x_bf16, nullptr);

            // Fused Q/K bias + 2D RoPE
            q_->submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(rope_gs, wg),
                               detail_mg_vit::VitRope2dKernel{
                                   d_q, d_k, DL.q_b, DL.k_b, d_rpos_w, d_rpos_h, T, H, Hd, cfg.rope_theta});
            });

            // Sparse-window (37 layers) or Global Full Attention (13 layers: every 4th + last)
            const bool is_global = cfg.is_global_layer(il);
            q_->submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(attn_gs, wg),
                               detail_mg_vit::VitAttnOnlineKernel{
                                   d_q, d_k, d_v, DL.v_b, d_attn,
                                   is_global ? nullptr : d_win_beg,
                                   is_global ? nullptr : d_win_end,
                                   T, H, Hd, attn_scale});
            });

            // Out projection + bias + residual -> d_x0
            kernels::launch_mg_convert_x_bf16(*q_, d_attn, d_x_bf16, T, E);
            kernels::launch_mg_bf16_gemm(*q_, DL.o_w, d_attn, d_x1, T, E, E, false, d_x_bf16, nullptr);
            q_->submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(te_gs, wg),
                               detail_mg_vit::VitAddResidualBiasKernel{d_x0, d_x1, DL.o_b, T, E});
            });

            // ln2 -> d_norm
            launch_ln(d_x0, DL.ln2_w, DL.ln2_b, d_norm);
            kernels::launch_mg_convert_x_bf16(*q_, d_norm, d_x_bf16, T, E);

            // FFN up + bias + exact erf-GELU
            kernels::launch_mg_bf16_gemm(*q_, DL.up_w, d_norm, d_ffn, T, FF, E, false, d_x_bf16, nullptr);
            q_->submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(tff_gs, wg),
                               detail_mg_vit::VitAddBiasKernel{d_ffn, DL.up_b, T, FF, 1});
            });

            // FFN down + bias + residual -> d_x0
            kernels::launch_mg_convert_x_bf16(*q_, d_ffn, d_x_bf16, T, FF);
            kernels::launch_mg_bf16_gemm(*q_, DL.down_w, d_ffn, d_x1, T, E, FF, false, d_x_bf16, nullptr);
            q_->submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(te_gs, wg),
                               detail_mg_vit::VitAddResidualBiasKernel{d_x0, d_x1, DL.down_b, T, E});
            });
        }

        // 5. Post-LayerNorm -> d_x1, then inverse permutation back to raster order -> d_x0
        launch_ln(d_x0, d_post_ln_w_, d_post_ln_b_, d_x1);
        q_->submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(te_gs, wg),
                           detail_mg_vit::VitGatherRowsKernel{d_x1, d_inv_perm, d_x0, T, E});
        });

        // 6. 2x2 Pixel-Shuffle downsample (channel-outer) -> d_merged [n_out, 6144]
        {
            const size_t gs = round_up(static_cast<size_t>(n_out) * merged_d, wg);
            q_->submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(gs, wg),
                               detail_mg_vit::VitPixelShuffleKernel{d_x0, d_ds_perm, d_merged, n_out, E, ds2});
            });
        }

        // 7. 3-Layer Adapter + LLM Vision Projection (BF16 XMX DPAS, exact erf-GELU, no bias)
        //    mm.0 [6144 -> 4096] -> gelu_erf -> mm.1 [4096 -> 4096] -> gelu_erf -> mm.2 [4096 -> 6656]
        const size_t ad_gs = round_up(static_cast<size_t>(n_out) * ad_d, wg);
        kernels::launch_mg_convert_x_bf16(*q_, d_merged, d_x_bf16, n_out, merged_d);
        kernels::launch_mg_bf16_gemm(*q_, d_mm0_w_, d_merged, d_ad0, n_out, ad_d, merged_d, false, d_x_bf16, nullptr);
        q_->submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(ad_gs, wg),
                           detail_mg_vit::VitAddBiasKernel{d_ad0, nullptr, n_out, ad_d, 1});
        });

        kernels::launch_mg_convert_x_bf16(*q_, d_ad0, d_x_bf16, n_out, ad_d);
        kernels::launch_mg_bf16_gemm(*q_, d_mm1_w_, d_ad0, d_ad1, n_out, ad_d, ad_d, false, d_x_bf16, nullptr);
        q_->submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(ad_gs, wg),
                           detail_mg_vit::VitAddBiasKernel{d_ad1, nullptr, n_out, ad_d, 1});
        });

        kernels::launch_mg_convert_x_bf16(*q_, d_ad1, d_x_bf16, n_out, ad_d);
        kernels::launch_mg_bf16_gemm(*q_, d_mm2_w_, d_ad1, d_proj, n_out, proj_d, ad_d, false, d_x_bf16, nullptr);

        out.n_tokens = n_out;
        out.out_w = grid.out_w;
        out.out_h = grid.out_h;
        out.proj_dim = proj_d;
        out.embeddings.resize(static_cast<size_t>(n_out) * proj_d);
        q_->memcpy(out.embeddings.data(), d_proj, out.embeddings.size() * sizeof(float)).wait();

        cleanup();
        out.encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    /// Pure-CPU FP32 reference forward pass (for unit-test CPU vs Xe2 GPU parity verification).
    bool encode_rgb_cpu_ref(const uint8_t* rgb, uint32_t img_w, uint32_t img_h,
                            uint32_t max_tokens, MgVisionEncodeResult& out, std::string& err) const {
        std::unique_ptr<MgVisionGgufFile> tmp_g;
        const MgVisionGgufFile* g = &gguf_;
        if (!gguf_.is_open()) {
            if (mmproj_path_.empty()) { err = "mg-vision: gguf not open"; return false; }
            tmp_g = std::make_unique<MgVisionGgufFile>();
            if (!tmp_g->load(mmproj_path_, err)) return false;
            g = tmp_g.get();
        }
        const auto& cfg = g->config();
        const uint32_t eff_max = (max_tokens > 0u) ? max_tokens : cfg.max_image_tokens;
        const MgVisionGridSize grid = plan_mg_image_grid(img_w, img_h, cfg.patch_size, cfg.merge_size, eff_max);
        if (grid.n_patches() == 0u) { err = "mg-vision: invalid image size"; return false; }

        const std::vector<uint8_t> resized = resize_lanczos3_rgb(rgb, img_w, img_h, grid.target_w, grid.target_h);
        const std::vector<float> chw = normalize_rgb_to_chw(resized.data(), grid.target_w, grid.target_h,
                                                            cfg.image_mean, cfg.image_std);
        const std::vector<float> pos_interp = interpolate_pos_embd_bilinear(
            pos_embd_host_.data(), cfg.hidden_size, cfg.pos_grid,
            grid.grid_w, grid.grid_h, cfg.use_ij_pos_encoding);
        const MgVisionPermPlan plan = build_mg_vision_perm_plan(
            grid.grid_w, grid.grid_h, cfg.pos_grid, cfg.merge_size);

        const uint32_t T = plan.n_tok;
        const uint32_t E = cfg.hidden_size;
        const uint32_t FF = cfg.ffn_size;
        const uint32_t H = cfg.num_heads;
        const uint32_t Hd = cfg.head_dim();
        const uint32_t P = cfg.patch_size;
        const uint32_t ds2 = cfg.merge_size * cfg.merge_size;
        const uint32_t n_out = plan.n_out;
        const uint32_t merged_d = E * ds2;
        const uint32_t ad_d = cfg.adapter_hidden;
        const uint32_t proj_d = cfg.projection_dim;

        auto ln_cpu = [&](const std::vector<float>& in, const MgTensorView& wt, const MgTensorView& bt,
                          std::vector<float>& dst) -> bool {
            std::vector<float> w, b;
            if (!detail_mg_vit::extract_vec_f32_host(wt, w, err) ||
                !detail_mg_vit::extract_vec_f32_host(bt, b, err)) return false;
            dst.resize(in.size());
            for (uint32_t t = 0u; t < T; ++t) {
                const float* xr = in.data() + static_cast<size_t>(t) * E;
                float* yr = dst.data() + static_cast<size_t>(t) * E;
                double m = 0.0;
                for (uint32_t d = 0u; d < E; ++d) m += xr[d];
                m /= static_cast<double>(E);
                double v = 0.0;
                for (uint32_t d = 0u; d < E; ++d) { double df = xr[d] - m; v += df * df; }
                const float inv = static_cast<float>(1.0 / std::sqrt(v / static_cast<double>(E) + cfg.layer_norm_eps));
                for (uint32_t d = 0u; d < E; ++d) yr[d] = (xr[d] - static_cast<float>(m)) * inv * w[d] + b[d];
            }
            return true;
        };

        auto linear_cpu = [&](const std::vector<float>& X, uint32_t nT, uint32_t K, uint32_t N,
                              const MgTensorView& Wtv, const MgTensorView* Btv, std::vector<float>& Y) -> bool {
            std::vector<uint16_t> w16;
            if (!detail_mg_vit::extract_matrix_bf16_host(Wtv, w16, err)) return false;
            std::vector<float> bias;
            if (Btv && Btv->valid()) {
                if (!detail_mg_vit::extract_vec_f32_host(*Btv, bias, err)) return false;
            }
            Y.assign(static_cast<size_t>(nT) * N, 0.0f);
            for (uint32_t t = 0u; t < nT; ++t) {
                const float* xr = X.data() + static_cast<size_t>(t) * K;
                float* yr = Y.data() + static_cast<size_t>(t) * N;
                for (uint32_t n = 0u; n < N; ++n) {
                    const uint16_t* wr = w16.data() + static_cast<size_t>(n) * K;
                    float acc = bias.empty() ? 0.0f : bias[n];
                    for (uint32_t k = 0u; k < K; ++k) {
                        acc += xr[k] * detail_mg_vit::bf16_to_f32_host(wr[k]);
                    }
                    yr[n] = acc;
                }
            }
            return true;
        };

        // 1. Patchify + pos_emb
        std::vector<float> x0(static_cast<size_t>(T) * E, 0.0f);
        const size_t hw = static_cast<size_t>(grid.target_w) * grid.target_h;
        const size_t k_dim = static_cast<size_t>(3u) * P * P;
        for (uint32_t tok = 0u; tok < T; ++tok) {
            const uint32_t py = tok / grid.grid_w;
            const uint32_t px = tok % grid.grid_w;
            for (uint32_t e = 0u; e < E; ++e) {
                const float* we = patch_w_merged_host_.data() + static_cast<size_t>(e) * k_dim;
                float acc = 0.0f;
                for (uint32_t c = 0u; c < 3u; ++c) {
                    for (uint32_t dy = 0u; dy < P; ++dy) {
                        for (uint32_t dx = 0u; dx < P; ++dx) {
                            acc += we[(c * P + dy) * P + dx] *
                                   chw[c * hw + static_cast<size_t>(py * P + dy) * grid.target_w + (px * P + dx)];
                        }
                    }
                }
                x0[static_cast<size_t>(tok) * E + e] = acc + pos_interp[static_cast<size_t>(tok) * E + e];
            }
        }

        // 2. sp_perm
        std::vector<float> x(static_cast<size_t>(T) * E);
        for (uint32_t t = 0u; t < T; ++t) {
            std::memcpy(&x[static_cast<size_t>(t) * E], &x0[static_cast<size_t>(plan.sp_perm[t]) * E], E * sizeof(float));
        }
        // 3. pre_ln
        if (!ln_cpu(x, g->pre_ln_w(), g->pre_ln_b(), x0)) return false;
        x = std::move(x0);

        const float scale = 1.0f / std::sqrt(static_cast<float>(Hd));
        for (uint32_t il = 0u; il < cfg.num_layers; ++il) {
            const auto& L = g->layers()[il];
            std::vector<float> nrm, Q, K, V, A(static_cast<size_t>(T) * E, 0.0f), O, F1, F2;
            if (!ln_cpu(x, L.ln1_w, L.ln1_b, nrm)) return false;
            if (!linear_cpu(nrm, T, E, E, L.attn_q_w, &L.attn_q_b, Q)) return false;
            if (!linear_cpu(nrm, T, E, E, L.attn_k_w, &L.attn_k_b, K)) return false;
            if (!linear_cpu(nrm, T, E, E, L.attn_v_w, &L.attn_v_b, V)) return false;

            // 2D RoPE on Q, K
            const uint32_t half_dim = Hd >> 1;
            const uint32_t q_pairs = half_dim >> 1;
            for (uint32_t t = 0u; t < T; ++t) {
                for (uint32_t h = 0u; h < H; ++h) {
                    for (uint32_t pair = 0u; pair < (Hd >> 1); ++pair) {
                        const bool is_h = (pair >= q_pairs);
                        const uint32_t ap = is_h ? (pair - q_pairs) : pair;
                        const float pos = static_cast<float>(is_h ? plan.rpos_h[t] : plan.rpos_w[t]);
                        const float ang = pos * std::pow(cfg.rope_theta, -2.0f * static_cast<float>(ap) / static_cast<float>(half_dim));
                        const float cs = std::cos(ang), sn = std::sin(ang);
                        const size_t i0 = static_cast<size_t>(t) * E + h * Hd + pair * 2u;
                        const float q0 = Q[i0], q1 = Q[i0 + 1u];
                        Q[i0] = q0 * cs - q1 * sn; Q[i0 + 1u] = q0 * sn + q1 * cs;
                        const float k0 = K[i0], k1 = K[i0 + 1u];
                        K[i0] = k0 * cs - k1 * sn; K[i0 + 1u] = k0 * sn + k1 * cs;
                    }
                }
            }

            const bool is_global = cfg.is_global_layer(il);
            for (uint32_t qt = 0u; qt < T; ++qt) {
                const uint32_t kb = is_global ? 0u : plan.tok_win_beg[qt];
                const uint32_t ke = is_global ? T : plan.tok_win_end[qt];
                for (uint32_t h = 0u; h < H; ++h) {
                    std::vector<float> sc(ke - kb);
                    float mx = -1e30f;
                    for (uint32_t kt = kb; kt < ke; ++kt) {
                        float dot = 0.0f;
                        for (uint32_t d = 0u; d < Hd; ++d) {
                            dot += Q[static_cast<size_t>(qt) * E + h * Hd + d] * K[static_cast<size_t>(kt) * E + h * Hd + d];
                        }
                        sc[kt - kb] = dot * scale;
                        if (sc[kt - kb] > mx) mx = sc[kt - kb];
                    }
                    float sm = 0.0f;
                    for (float& v : sc) { v = std::exp(v - mx); sm += v; }
                    for (uint32_t d = 0u; d < Hd; ++d) {
                        float acc = 0.0f;
                        for (uint32_t kt = kb; kt < ke; ++kt) {
                            acc += (sc[kt - kb] / sm) * V[static_cast<size_t>(kt) * E + h * Hd + d];
                        }
                        A[static_cast<size_t>(qt) * E + h * Hd + d] = acc;
                    }
                }
            }

            if (!linear_cpu(A, T, E, E, L.attn_out_w, &L.attn_out_b, O)) return false;
            for (size_t i = 0; i < x.size(); ++i) x[i] += O[i];

            if (!ln_cpu(x, L.ln2_w, L.ln2_b, nrm)) return false;
            if (!linear_cpu(nrm, T, E, FF, L.ffn_up_w, &L.ffn_up_b, F1)) return false;
            for (float& v : F1) v = 0.5f * v * (1.0f + std::erf(v * 0.70710678118654752440f));
            if (!linear_cpu(F1, T, FF, E, L.ffn_down_w, &L.ffn_down_b, F2)) return false;
            for (size_t i = 0; i < x.size(); ++i) x[i] += F2[i];
        }

        // post_ln + inv_perm
        std::vector<float> post, raster(static_cast<size_t>(T) * E);
        if (!ln_cpu(x, g->post_ln_w(), g->post_ln_b(), post)) return false;
        for (uint32_t t = 0u; t < T; ++t) {
            std::memcpy(&raster[static_cast<size_t>(t) * E], &post[static_cast<size_t>(plan.inv_perm[t]) * E], E * sizeof(float));
        }

        // Pixel shuffle (channel-outer)
        std::vector<float> merged(static_cast<size_t>(n_out) * merged_d);
        for (uint32_t o = 0u; o < n_out; ++o) {
            for (uint32_t c = 0u; c < E; ++c) {
                for (uint32_t s = 0u; s < ds2; ++s) {
                    const uint32_t st = static_cast<uint32_t>(plan.ds_perm[static_cast<size_t>(o) * ds2 + s]);
                    merged[static_cast<size_t>(o) * merged_d + c * ds2 + s] = raster[static_cast<size_t>(st) * E + c];
                }
            }
        }

        std::vector<float> ad0, ad1, proj;
        if (!linear_cpu(merged, n_out, merged_d, ad_d, g->mm0_w(), nullptr, ad0)) return false;
        for (float& v : ad0) v = 0.5f * v * (1.0f + std::erf(v * 0.70710678118654752440f));
        if (!linear_cpu(ad0, n_out, ad_d, ad_d, g->mm1_w(), nullptr, ad1)) return false;
        for (float& v : ad1) v = 0.5f * v * (1.0f + std::erf(v * 0.70710678118654752440f));
        if (!linear_cpu(ad1, n_out, ad_d, proj_d, g->mm2_w(), nullptr, proj)) return false;

        out.n_tokens = n_out;
        out.out_w = grid.out_w;
        out.out_h = grid.out_h;
        out.proj_dim = proj_d;
        out.embeddings = std::move(proj);
        return true;
    }

private:
    struct DevVitLayer {
        float* ln1_w = nullptr; float* ln1_b = nullptr;
        uint16_t* q_w = nullptr; float* q_b = nullptr;
        uint16_t* k_w = nullptr; float* k_b = nullptr;
        uint16_t* v_w = nullptr; float* v_b = nullptr;
        uint16_t* o_w = nullptr; float* o_b = nullptr;
        float* ln2_w = nullptr; float* ln2_b = nullptr;
        uint16_t* up_w = nullptr; float* up_b = nullptr;
        uint16_t* down_w = nullptr; float* down_b = nullptr;
    };

    bool upload_weights_from_open_gguf(std::string& err) {
        const auto& cfg = gguf_.config();
        {
            std::vector<float> w0, w1;
            if (!detail_mg_vit::extract_vec_f32_host(gguf_.patch_embd_0(), w0, err)) return false;
            if (gguf_.patch_embd_1().valid()) {
                if (!detail_mg_vit::extract_vec_f32_host(gguf_.patch_embd_1(), w1, err)) return false;
                if (w1.size() != w0.size()) {
                    err = "mmproj: patch_embd.weight.1 size mismatch";
                    return false;
                }
                for (size_t i = 0; i < w0.size(); ++i) w0[i] += w1[i];
            }
            patch_w_merged_host_ = std::move(w0);
        }
        if (!detail_mg_vit::extract_vec_f32_host(gguf_.position_embd(), pos_embd_host_, err)) return false;

        auto upload_f32 = [&](const std::vector<float>& v, float*& dst) -> bool {
            dst = sycl::malloc_device<float>(v.size(), *q_);
            if (!dst) { err = "mg-vision: VRAM OOM (f32)"; return false; }
            q_->memcpy(dst, v.data(), v.size() * sizeof(float)).wait();
            vram_bytes_ += v.size() * sizeof(float);
            return true;
        };
        auto upload_tv_f32 = [&](const MgTensorView& tv, float*& dst) -> bool {
            std::vector<float> tmp;
            if (!detail_mg_vit::extract_vec_f32_host(tv, tmp, err)) return false;
            return upload_f32(tmp, dst);
        };
        auto upload_tv_bf16 = [&](const MgTensorView& tv, uint16_t*& dst) -> bool {
            std::vector<uint16_t> tmp;
            if (!detail_mg_vit::extract_matrix_bf16_host(tv, tmp, err)) return false;
            dst = sycl::malloc_device<uint16_t>(tmp.size(), *q_);
            if (!dst) { err = "mg-vision: VRAM OOM (bf16)"; return false; }
            q_->memcpy(dst, tmp.data(), tmp.size() * sizeof(uint16_t)).wait();
            vram_bytes_ += tmp.size() * sizeof(uint16_t);
            return true;
        };

        if (!upload_f32(patch_w_merged_host_, d_patch_w_) ||
            !upload_tv_f32(gguf_.pre_ln_w(), d_pre_ln_w_) ||
            !upload_tv_f32(gguf_.pre_ln_b(), d_pre_ln_b_) ||
            !upload_tv_f32(gguf_.post_ln_w(), d_post_ln_w_) ||
            !upload_tv_f32(gguf_.post_ln_b(), d_post_ln_b_) ||
            !upload_tv_bf16(gguf_.mm0_w(), d_mm0_w_) ||
            !upload_tv_bf16(gguf_.mm1_w(), d_mm1_w_) ||
            !upload_tv_bf16(gguf_.mm2_w(), d_mm2_w_)) {
            return false;
        }

        const size_t per_layer_bf16_bytes =
            (4ull * cfg.hidden_size * cfg.hidden_size + 2ull * cfg.hidden_size * cfg.ffn_size) * 2ull;
        const size_t all_layers_bytes = per_layer_bf16_bytes * cfg.num_layers;

        bool can_reside = !force_streaming_;
        if (can_reside) {
            try {
                const auto dev = q_->get_device();
                if (dev.has(sycl::aspect::ext_intel_free_memory)) {
                    const uint64_t free_b = dev.get_info<sycl::ext::intel::info::device::free_memory>();
                    if (free_b < all_layers_bytes + (2048ull << 20)) {
                        can_reside = false;
                    }
                }
            } catch (...) {}
        }

        resident_layers_ = can_reside;
        const uint32_t alloc_layers = resident_layers_ ? cfg.num_layers : 1u;
        dev_layers_.resize(alloc_layers);
        for (uint32_t i = 0u; i < alloc_layers; ++i) {
            auto& DL = dev_layers_[i];
            const auto& HL = gguf_.layers()[i];
            if (!upload_tv_f32(HL.ln1_w, DL.ln1_w) || !upload_tv_f32(HL.ln1_b, DL.ln1_b) ||
                !upload_tv_f32(HL.attn_q_b, DL.q_b) || !upload_tv_f32(HL.attn_k_b, DL.k_b) ||
                !upload_tv_f32(HL.attn_v_b, DL.v_b) || !upload_tv_f32(HL.attn_out_b, DL.o_b) ||
                !upload_tv_f32(HL.ln2_w, DL.ln2_w) || !upload_tv_f32(HL.ln2_b, DL.ln2_b) ||
                !upload_tv_f32(HL.ffn_up_b, DL.up_b) || !upload_tv_f32(HL.ffn_down_b, DL.down_b) ||
                !upload_tv_bf16(HL.attn_q_w, DL.q_w) || !upload_tv_bf16(HL.attn_k_w, DL.k_w) ||
                !upload_tv_bf16(HL.attn_v_w, DL.v_w) || !upload_tv_bf16(HL.attn_out_w, DL.o_w) ||
                !upload_tv_bf16(HL.ffn_up_w, DL.up_w) || !upload_tv_bf16(HL.ffn_down_w, DL.down_w)) {
                return false;
            }
        }

        // Phase MG-6C: When all layers reside on GPU on UMA/on-demand, immediately release host mmap to avoid double residency!
        if (resident_layers_ && (ondemand_ || release_after_encode_)) {
            gguf_.release_mmap_keep_config();
        }
        weights_uploaded_ = true;
        return true;
    }

    bool ensure_weights_uploaded(std::string& err) {
        if (weights_uploaded_) return true;
        if (mmproj_path_.empty() || !q_) {
            err = "mg-vision: missing mmproj path for on-demand load";
            return false;
        }
        if (!gguf_.is_mapped()) {
            if (!gguf_.load(mmproj_path_, err)) return false;
        }
        if (!upload_weights_from_open_gguf(err)) {
            unload_weights_keep_config();
            return false;
        }
        return true;
    }

    bool stream_layer_to_device(uint32_t il, DevVitLayer& DL, std::string& err) {
        const auto& HL = gguf_.layers()[il];
        auto copy_f32 = [&](const MgTensorView& tv, float* dst) -> bool {
            std::vector<float> tmp;
            if (!detail_mg_vit::extract_vec_f32_host(tv, tmp, err)) return false;
            q_->memcpy(dst, tmp.data(), tmp.size() * sizeof(float)).wait();
            return true;
        };
        auto copy_bf16 = [&](const MgTensorView& tv, uint16_t* dst) -> bool {
            std::vector<uint16_t> tmp;
            if (!detail_mg_vit::extract_matrix_bf16_host(tv, tmp, err)) return false;
            q_->memcpy(dst, tmp.data(), tmp.size() * sizeof(uint16_t)).wait();
            return true;
        };
        if (!copy_f32(HL.ln1_w, DL.ln1_w) || !copy_f32(HL.ln1_b, DL.ln1_b) ||
            !copy_f32(HL.attn_q_b, DL.q_b) || !copy_f32(HL.attn_k_b, DL.k_b) ||
            !copy_f32(HL.attn_v_b, DL.v_b) || !copy_f32(HL.attn_out_b, DL.o_b) ||
            !copy_f32(HL.ln2_w, DL.ln2_w) || !copy_f32(HL.ln2_b, DL.ln2_b) ||
            !copy_f32(HL.ffn_up_b, DL.up_b) || !copy_f32(HL.ffn_down_b, DL.down_b) ||
            !copy_bf16(HL.attn_q_w, DL.q_w) || !copy_bf16(HL.attn_k_w, DL.k_w) ||
            !copy_bf16(HL.attn_v_w, DL.v_w) || !copy_bf16(HL.attn_out_w, DL.o_w) ||
            !copy_bf16(HL.ffn_up_w, DL.up_w) || !copy_bf16(HL.ffn_down_w, DL.down_w)) {
            return false;
        }
        return true;
    }

    sycl::queue* q_ = nullptr;
    MgVisionGgufFile gguf_{};
    std::vector<float> patch_w_merged_host_;
    std::vector<float> pos_embd_host_;

    float* d_patch_w_ = nullptr;
    float* d_pre_ln_w_ = nullptr;
    float* d_pre_ln_b_ = nullptr;
    float* d_post_ln_w_ = nullptr;
    float* d_post_ln_b_ = nullptr;
    uint16_t* d_mm0_w_ = nullptr;
    uint16_t* d_mm1_w_ = nullptr;
    uint16_t* d_mm2_w_ = nullptr;
    std::vector<DevVitLayer> dev_layers_;

    uint64_t vram_bytes_ = 0u;
    bool resident_layers_ = false;
    bool loaded_ = false;
    bool ondemand_ = false;
    bool weights_uploaded_ = false;
    bool force_streaming_ = false;
    bool release_after_encode_ = false;
    std::string mmproj_path_;
};

} // namespace archi_mg::vision
