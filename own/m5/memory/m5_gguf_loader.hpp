// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/m5/memory/m5_gguf_loader.hpp - Zero-copy multi-shard GGUF v2/v3 loader for Mistral 5 Nano (NemoChonk).
//
// Features:
//   * Auto-discovers 2-shard (or N-shard) GGUF splits (*-00001-of-00002.gguf) and maps them zero-copy via
//     Win32 CreateFileMappingW/MapViewOfFile (or POSIX mmap).
//   * Parses all NemoChonk hyperparameters (40 trunk blocks, 3-stream Wide Residual, GDP 3-Householder,
//     DSA NoPE + Lightning Indexer, Latent Shortcut MoE 512 experts / Top-10).
//   * Safely ignores optional MTP draft layers (blk.40.*) when loading -MTP GGUF variants.
//   * Classifies each trunk block cleanly into GdpDense, GdpOnly (no FFN), GdpMoe, or DsaMoe.
//   * Pure C++20 standard library + OS mmap only (zero external dependencies).
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../../ds4/kernels/fp4_e2m1_common_b70.hpp"

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

namespace archi_own::m5_io {

static_assert(std::endian::native == std::endian::little, "GGUF loader requires little-endian host");

// GGML tensor type IDs used by NemoChonk BF16-MXFP4 & MTP Q8_0 GGUFs
inline constexpr uint32_t kGgmlTypeF32   = 0u;
inline constexpr uint32_t kGgmlTypeF16   = 1u;
inline constexpr uint32_t kGgmlTypeQ8_0  = 8u;
inline constexpr uint32_t kGgmlTypeBf16  = 30u;
inline constexpr uint32_t kGgmlTypeMxfp4 = 39u;
// Internal device-only tensor format: Per-Row Scaled FP8 E4M3FN (1 byte/elem + FP32 scale per output row)
inline constexpr uint32_t kM5DevTypeFp8Row = 0x1001u;

inline constexpr uint32_t kQ8_0Qk     = 32u;
inline constexpr uint32_t kQ8_0Bytes  = 34u;  // fp16 d (2 B) + int8 qs[32] (32 B)
inline constexpr uint32_t kMxfp4Qk    = 32u;
inline constexpr uint32_t kMxfp4Bytes = 17u;

inline size_t ggml_type_row_bytes(uint32_t gtype, uint64_t ne0) noexcept {
    switch (gtype) {
        case kGgmlTypeF32:   return (size_t) ne0 * 4u;
        case kGgmlTypeF16:   return (size_t) ne0 * 2u;
        case kGgmlTypeQ8_0:  return (size_t) ((ne0 + kQ8_0Qk - 1u) / kQ8_0Qk) * kQ8_0Bytes;
        case kGgmlTypeBf16:  return (size_t) ne0 * 2u;
        case kGgmlTypeMxfp4: return (size_t) ((ne0 + kMxfp4Qk - 1u) / kMxfp4Qk) * kMxfp4Bytes;
        default:             return 0u;
    }
}

inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t s = ((uint32_t) (h & 0x8000u)) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t bits = 0u;
    if (e == 0u) {
        if (m == 0u) {
            bits = s;
        } else {
            uint32_t mant = m;
            int32_t exp = -14;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = s | ((uint32_t) (exp + 127) << 23) | (mant << 13);
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t bits = ((uint32_t) b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t) ((bits >> 16) | 0x0040u);  // quiet NaN
    }
    const uint32_t rounding_bias = 0x00007FFFu + ((bits >> 16) & 1u);
    return (uint16_t) ((bits + rounding_bias) >> 16);
}

/// Dequantize a single Q8_0 row of K elements (K % 32 == 0) into FP32.
inline void dequant_q8_0_row(const uint8_t* src, float* dst, size_t K) noexcept {
    const size_t nb = K / kQ8_0Qk;
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * kQ8_0Bytes;
        uint16_t d16 = 0u;
        std::memcpy(&d16, blk, sizeof(d16));
        const float d = fp16_to_f32(d16);
        const auto* qs = reinterpret_cast<const int8_t*>(blk + 2u);
        float* out = dst + b * kQ8_0Qk;
        for (size_t j = 0; j < kQ8_0Qk; ++j) {
            out[j] = (float) qs[j] * d;
        }
    }
}

/// Convert any small 1D/2D tensor (F32/F16/BF16/Q8_0) to contiguous FP32 vector.
inline bool tensor_to_f32_vec(const uint8_t* data, uint32_t gtype, size_t n_elems, std::vector<float>& out) {
    if (!data && n_elems > 0u) return false;
    out.resize(n_elems);
    if (gtype == kGgmlTypeF32) {
        std::memcpy(out.data(), data, n_elems * sizeof(float));
        return true;
    }
    if (gtype == kGgmlTypeBf16) {
        const auto* src = reinterpret_cast<const uint16_t*>(data);
        for (size_t i = 0; i < n_elems; ++i) out[i] = bf16_to_f32(src[i]);
        return true;
    }
    if (gtype == kGgmlTypeF16) {
        const auto* src = reinterpret_cast<const uint16_t*>(data);
        for (size_t i = 0; i < n_elems; ++i) out[i] = fp16_to_f32(src[i]);
        return true;
    }
    if (gtype == kGgmlTypeQ8_0 && (n_elems % kQ8_0Qk) == 0u) {
        dequant_q8_0_row(data, out.data(), n_elems);
        return true;
    }
    return false;
}

/// Parallel load-time conversion of a 2D BF16/F16/F32/Q8_0 weight matrix [N, K] into Per-Row Scaled FP8 E4M3FN.
/// Each output row r in [0, N) gets scale[r] = max(|row|) / 448.0f (or 1.0f if near zero).
inline bool convert_weight_to_fp8_row_parallel(
    const uint8_t* src, uint32_t gtype, uint32_t N, uint32_t K,
    uint8_t* dst_fp8, float* dst_scales, int n_threads = 16) {
    if (!src || !dst_fp8 || !dst_scales || N == 0u || K == 0u) return false;
    if (gtype != kGgmlTypeBf16 && gtype != kGgmlTypeF16 && gtype != kGgmlTypeF32 && gtype != kGgmlTypeQ8_0) return false;
    if (gtype == kGgmlTypeQ8_0 && (K % kQ8_0Qk) != 0u) return false;

    auto convert_range = [&](uint32_t r0, uint32_t r1) {
        if (gtype == kGgmlTypeQ8_0) {
            const size_t rb = ggml_type_row_bytes(kGgmlTypeQ8_0, K);
            std::vector<float> tmp(K);
            for (uint32_t r = r0; r < r1; ++r) {
                dequant_q8_0_row(src + (size_t) r * rb, tmp.data(), K);
                float amax = 0.0f;
                for (uint32_t k = 0; k < K; ++k) {
                    const float a = std::fabs(tmp[k]);
                    if (a > amax) amax = a;
                }
                const float sc = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
                const float inv = 1.0f / sc;
                dst_scales[r] = sc;
                uint8_t* out = dst_fp8 + (size_t) r * K;
                for (uint32_t k = 0; k < K; ++k) {
                    out[k] = archi_own::ds4_fp4::f32_to_fp8_e4m3(tmp[k] * inv);
                }
            }
            return;
        }
        if (gtype == kGgmlTypeBf16) {
            const auto* w = reinterpret_cast<const uint16_t*>(src);
            for (uint32_t r = r0; r < r1; ++r) {
                const uint16_t* row = w + (size_t) r * K;
                float amax = 0.0f;
                for (uint32_t k = 0; k < K; ++k) {
                    const float a = std::fabs(bf16_to_f32(row[k]));
                    if (a > amax) amax = a;
                }
                const float sc = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
                const float inv = 1.0f / sc;
                dst_scales[r] = sc;
                uint8_t* out = dst_fp8 + (size_t) r * K;
                for (uint32_t k = 0; k < K; ++k) {
                    out[k] = archi_own::ds4_fp4::f32_to_fp8_e4m3(bf16_to_f32(row[k]) * inv);
                }
            }
        } else if (gtype == kGgmlTypeF16) {
            const auto* w = reinterpret_cast<const uint16_t*>(src);
            for (uint32_t r = r0; r < r1; ++r) {
                const uint16_t* row = w + (size_t) r * K;
                float amax = 0.0f;
                for (uint32_t k = 0; k < K; ++k) {
                    const float a = std::fabs(fp16_to_f32(row[k]));
                    if (a > amax) amax = a;
                }
                const float sc = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
                const float inv = 1.0f / sc;
                dst_scales[r] = sc;
                uint8_t* out = dst_fp8 + (size_t) r * K;
                for (uint32_t k = 0; k < K; ++k) {
                    out[k] = archi_own::ds4_fp4::f32_to_fp8_e4m3(fp16_to_f32(row[k]) * inv);
                }
            }
        } else {
            const auto* w = reinterpret_cast<const float*>(src);
            for (uint32_t r = r0; r < r1; ++r) {
                const float* row = w + (size_t) r * K;
                float amax = 0.0f;
                for (uint32_t k = 0; k < K; ++k) {
                    const float a = std::fabs(row[k]);
                    if (a > amax) amax = a;
                }
                const float sc = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
                const float inv = 1.0f / sc;
                dst_scales[r] = sc;
                uint8_t* out = dst_fp8 + (size_t) r * K;
                for (uint32_t k = 0; k < K; ++k) {
                    out[k] = archi_own::ds4_fp4::f32_to_fp8_e4m3(row[k] * inv);
                }
            }
        }
    };

    const int nt = (N >= 256u && n_threads > 1) ? (std::min)(n_threads, (int) ((N + 63u) / 64u)) : 1;
    if (nt <= 1) {
        convert_range(0u, N);
        return true;
    }
    std::vector<std::thread> ths;
    ths.reserve((size_t) nt);
    for (int t = 0; t < nt; ++t) {
        const uint32_t r0 = (uint32_t) ((uint64_t) t * N / (uint64_t) nt);
        const uint32_t r1 = (uint32_t) ((uint64_t) (t + 1) * N / (uint64_t) nt);
        ths.emplace_back(convert_range, r0, r1);
    }
    for (auto& th : ths) th.join();
    return true;
}

struct M5TensorView {
    std::string name;
    const uint8_t* data = nullptr;
    size_t nbytes = 0u;
    size_t row_bytes = 0u;
    uint32_t gtype = 0u;
    uint32_t n_dims = 0u;
    uint64_t ne[4] = {1u, 1u, 1u, 1u};
    int shard_idx = -1;

    bool valid() const noexcept { return data != nullptr && nbytes > 0u; }
    uint64_t numel() const noexcept { return ne[0] * ne[1] * ne[2] * ne[3]; }
};

enum class M5BlockKind : uint8_t {
    GdpOnly  = 0,  // Standalone GDP (no FFN): blk.2,6,11,16,21,26,31,35
    GdpDense = 1,  // GDP + Dense FFN:         blk.0,1,38,39
    GdpMoe   = 2,  // GDP + Latent MoE:        20 blocks
    DsaMoe   = 3,  // DSA (NoPE) + Latent MoE: blk.3,7,12,17,22,27,32,36
};

inline const char* m5_block_kind_name(M5BlockKind k) noexcept {
    switch (k) {
        case M5BlockKind::GdpOnly:  return "GdpOnly";
        case M5BlockKind::GdpDense: return "GdpDense";
        case M5BlockKind::GdpMoe:   return "GdpMoe";
        case M5BlockKind::DsaMoe:   return "DsaMoe";
    }
    return "Unknown";
}

struct M5HParams {
    std::string architecture = "nemochonk";
    uint32_t n_layer = 40u;                // Trunk layers (blk.0..39; MTP blk.40 ignored)
    uint32_t n_layer_nextn = 0u;           // Optional MTP count in GGUF (ignored)
    uint32_t n_embd = 3072u;
    uint32_t vocab_size = 262144u;
    uint32_t max_context = 1048576u;
    int32_t bos_token_id = 1;
    int32_t eos_token_id = 2;
    int32_t think_start_token_id = -1;
    int32_t think_end_token_id = -1;

    // Wide Residual Hyper-Connections
    uint32_t n_stream = 3u;

    // Normalization epsilons
    float rms_eps = 1e-5f;
    float layer_norm_eps = 1e-6f;

    // DSA Attention (NoPE, head_count_kv == 1)
    uint32_t n_head = 16u;
    uint32_t head_dim = 256u;
    uint32_t indexer_n_head = 4u;
    uint32_t indexer_head_dim = 128u;
    uint32_t indexer_top_k = 2048u;

    // GDP (Gated DeltaProduct) 3-Householder Linear Attention
    uint32_t ssm_conv_k = 4u;
    uint32_t ssm_d_state = 128u;           // d_qk
    uint32_t ssm_d_inner = 1536u;          // h * d_v = 24 * 64
    uint32_t ssm_n_group = 24u;            // h = 24
    uint32_t ssm_dt_rank = 24u;
    uint32_t ssm_householder_count = 3u;   // r = 3
    float ssm_decay_min = 0.0f;            // < 0 -> clamp(g, ssm_decay_min, 0.0f)

    // Latent Shortcut MoE + Squared-ReLU Clamp
    uint32_t moe_latent_size = 768u;
    uint32_t n_expert = 512u;
    uint32_t n_expert_used = 10u;
    uint32_t n_expert_shared = 1u;
    float expert_weights_scale = 3.16f;
    bool expert_weights_norm = true;
    uint32_t expert_gating_func = 2u;      // 2 = sigmoid
    bool router_bias_on_logits = false;    // false -> "score" space (sigmoid(logit) + bias)
    float relu_clamp = 16.0f;              // relu(16 * tanh(x / 16))^2

    // Per-layer arrays (sized to n_layer)
    std::vector<uint32_t> n_head_kv_arr;
    std::vector<uint32_t> n_ff_arr;
    std::vector<uint32_t> n_ff_exp_arr;
    std::vector<uint32_t> n_expert_used_arr;
    std::vector<M5BlockKind> block_kind;

    uint32_t d_v() const noexcept { return (ssm_n_group > 0u) ? (ssm_d_inner / ssm_n_group) : 0u; }
    uint32_t gdp_qkv_channels() const noexcept {
        return ssm_n_group * (ssm_d_state + ssm_householder_count * (ssm_d_state + d_v()));
    }
    uint32_t num_gdp_layers() const noexcept {
        uint32_t c = 0u;
        for (auto k : block_kind) if (k != M5BlockKind::DsaMoe) ++c;
        return c;
    }
    uint32_t num_dsa_layers() const noexcept {
        uint32_t c = 0u;
        for (auto k : block_kind) if (k == M5BlockKind::DsaMoe) ++c;
        return c;
    }
    uint32_t num_moe_layers() const noexcept {
        uint32_t c = 0u;
        for (auto k : block_kind) if (k == M5BlockKind::GdpMoe || k == M5BlockKind::DsaMoe) ++c;
        return c;
    }
};

struct M5LayerWeights {
    uint32_t layer_id = 0u;
    M5BlockKind kind = M5BlockKind::GdpOnly;

    // Wide Residual (attention sub-block)
    M5TensorView hc_attn_read;   // F32 [3]
    M5TensorView hc_attn_write;  // F32 [3]
    M5TensorView hc_attn_mix;    // F32 [3, 3]
    M5TensorView attn_norm;      // F32 [n_embd]

    // GDP tensors (when kind != DsaMoe)
    M5TensorView wq;             // [n_embd, h*d_qk]
    M5TensorView wk;             // [n_embd, h*d_qk*r]
    M5TensorView wv;             // [n_embd, h*d_v*r]
    M5TensorView wo;             // [h*d_v, n_embd]
    M5TensorView wg;             // [n_embd, h*d_v]
    M5TensorView ssm_conv1d;     // F32 [conv_k, channels]
    M5TensorView ssm_alpha;      // [n_embd, h]
    M5TensorView ssm_beta;       // [n_embd, h*r]
    M5TensorView ssm_a;          // F32 [h] (already -exp(A_log))
    M5TensorView ssm_dt_b;       // F32 [h]
    M5TensorView ssm_norm;       // F32 [h*d_v] (or [d_v])

    // DSA tensors (when kind == DsaMoe; wq/wk/wv/wo reused above)
    M5TensorView idx_q_norm;     // F32 [n_embd]
    M5TensorView idx_q_norm_b;   // F32 [n_embd]
    M5TensorView idx_k_norm;     // F32 [idx_d]
    M5TensorView idx_k_norm_b;   // F32 [idx_d]
    M5TensorView idx_attn_q_b;   // [n_embd, idx_d * idx_h]
    M5TensorView idx_attn_k;     // [n_embd, idx_d]
    M5TensorView idx_proj;       // [n_embd, idx_h]

    // Wide Residual (FFN / MoE sub-block; absent when kind == GdpOnly)
    M5TensorView ffn_norm;       // F32 [n_embd]
    M5TensorView hc_ffn_read;    // F32 [3]
    M5TensorView hc_ffn_write;   // F32 [3]
    M5TensorView hc_ffn_mix;     // F32 [3, 3]

    // Dense FFN (when kind == GdpDense)
    M5TensorView ffn_up;         // [n_embd, n_ff]
    M5TensorView ffn_down;       // [n_ff, n_embd]

    // Latent Shortcut MoE (when kind == GdpMoe || kind == DsaMoe)
    M5TensorView hc_moe_read;      // F32 [3]
    M5TensorView ffn_pre_exp_norm; // F32 [n_embd]
    M5TensorView ffn_gate_inp;     // [n_embd, n_expert]
    M5TensorView ffn_exp_probs_b;  // F32 [n_expert]
    M5TensorView ffn_latent_down;  // [n_embd, d_lat]
    M5TensorView ffn_latent_up;    // [d_lat, n_embd]
    M5TensorView ffn_routed_norm;  // F32 [d_lat]
    M5TensorView ffn_up_exps;      // MXFP4 [d_lat, f_exp, n_expert]
    M5TensorView ffn_down_exps;    // MXFP4 [f_exp, d_lat, n_expert]
    M5TensorView ffn_up_shexp;     // [n_embd, f_exp]
    M5TensorView ffn_down_shexp;   // [f_exp, n_embd]

    // Helper: pointer & size for expert `e` inside [K, N, n_expert] tensor
    const uint8_t* expert_up_ptr(uint32_t e) const noexcept {
        const size_t stride = ffn_up_exps.row_bytes * (size_t) ffn_up_exps.ne[1];
        return ffn_up_exps.data + (size_t) e * stride;
    }
    size_t expert_up_bytes() const noexcept {
        return ffn_up_exps.row_bytes * (size_t) ffn_up_exps.ne[1];
    }
    const uint8_t* expert_down_ptr(uint32_t e) const noexcept {
        const size_t stride = ffn_down_exps.row_bytes * (size_t) ffn_down_exps.ne[1];
        return ffn_down_exps.data + (size_t) e * stride;
    }
    size_t expert_down_bytes() const noexcept {
        return ffn_down_exps.row_bytes * (size_t) ffn_down_exps.ne[1];
    }
};

struct M5MappedFile {
    std::string path;
    const uint8_t* data = nullptr;
    size_t size = 0u;
#if defined(_WIN32)
    HANDLE h_file = INVALID_HANDLE_VALUE;
    HANDLE h_map = nullptr;
#else
    int fd = -1;
#endif

    M5MappedFile() = default;
    M5MappedFile(const M5MappedFile&) = delete;
    M5MappedFile& operator=(const M5MappedFile&) = delete;
    M5MappedFile(M5MappedFile&& o) noexcept { *this = std::move(o); }
    M5MappedFile& operator=(M5MappedFile&& o) noexcept {
        if (this == &o) return *this;
        close();
        path = std::move(o.path);
        data = o.data; o.data = nullptr;
        size = o.size; o.size = 0u;
#if defined(_WIN32)
        h_file = o.h_file; o.h_file = INVALID_HANDLE_VALUE;
        h_map = o.h_map; o.h_map = nullptr;
#else
        fd = o.fd; o.fd = -1;
#endif
        return *this;
    }
    ~M5MappedFile() { close(); }

    bool open(const std::string& p, std::string& err) {
        close();
        path = p;
#if defined(_WIN32)
        int wlen = MultiByteToWideChar(CP_UTF8, 0, p.c_str(), -1, nullptr, 0);
        if (wlen <= 0) { err = "m5_mmap: UTF-8 path conversion failed"; return false; }
        std::wstring wp((size_t) wlen, L'\0');
        MultiByteToWideChar(CP_UTF8, 0, p.c_str(), -1, wp.data(), wlen);
        h_file = CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                             OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h_file == INVALID_HANDLE_VALUE) {
            err = "m5_mmap: cannot open file: " + p;
            return false;
        }
        LARGE_INTEGER li{};
        if (!GetFileSizeEx(h_file, &li) || li.QuadPart <= 0) {
            err = "m5_mmap: empty or unreadable file: " + p;
            close();
            return false;
        }
        size = (size_t) li.QuadPart;
        h_map = CreateFileMappingW(h_file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!h_map) {
            err = "m5_mmap: CreateFileMappingW failed: " + p;
            close();
            return false;
        }
        void* view = MapViewOfFile(h_map, FILE_MAP_READ, 0, 0, 0);
        if (!view) {
            err = "m5_mmap: MapViewOfFile failed: " + p;
            close();
            return false;
        }
        data = static_cast<const uint8_t*>(view);
        return true;
#else
        fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) { err = "m5_mmap: cannot open file: " + p; return false; }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
            err = "m5_mmap: stat failed: " + p;
            close();
            return false;
        }
        size = (size_t) st.st_size;
        void* view = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (view == MAP_FAILED) {
            err = "m5_mmap: mmap failed: " + p;
            close();
            return false;
        }
        data = static_cast<const uint8_t*>(view);
        return true;
#endif
    }

    void close() noexcept {
#if defined(_WIN32)
        if (data) { UnmapViewOfFile(data); data = nullptr; }
        if (h_map) { CloseHandle(h_map); h_map = nullptr; }
        if (h_file != INVALID_HANDLE_VALUE) { CloseHandle(h_file); h_file = INVALID_HANDLE_VALUE; }
#else
        if (data) { ::munmap(const_cast<uint8_t*>(data), size); data = nullptr; }
        if (fd >= 0) { ::close(fd); fd = -1; }
#endif
        size = 0u;
    }
};

namespace detail_gguf {

struct MemReader {
    const uint8_t* base = nullptr;
    size_t size = 0u;
    size_t pos = 0u;

    bool read_bytes(void* dst, size_t n) noexcept {
        if (n > size - pos) return false;
        if (n > 0u) std::memcpy(dst, base + pos, n);
        pos += n;
        return true;
    }
    bool skip(size_t n) noexcept {
        if (n > size - pos) return false;
        pos += n;
        return true;
    }
    template <typename T>
    bool read_val(T& v) noexcept { return read_bytes(&v, sizeof(T)); }

    bool read_str(std::string& s) {
        uint64_t len = 0u;
        if (!read_val(len) || len > (64ull << 20) || len > size - pos) return false;
        s.assign(reinterpret_cast<const char*>(base + pos), (size_t) len);
        pos += (size_t) len;
        return true;
    }
};

struct KvValue {
    uint32_t vtype = 0u;
    int64_t i64 = 0;
    uint64_t u64 = 0u;
    double f64 = 0.0;
    bool bval = false;
    std::string str;
    std::vector<uint32_t> u32_arr;

    uint32_t as_u32(uint32_t def = 0u) const noexcept {
        switch (vtype) {
            case 0: case 2: case 4: case 10: return (uint32_t) u64;
            case 1: case 3: case 5: case 11: return (i64 >= 0) ? (uint32_t) i64 : def;
            case 7: return bval ? 1u : 0u;
            default: return def;
        }
    }
    float as_f32(float def = 0.0f) const noexcept {
        switch (vtype) {
            case 6: case 12: return (float) f64;
            case 0: case 2: case 4: case 10: return (float) u64;
            case 1: case 3: case 5: case 11: return (float) i64;
            default: return def;
        }
    }
    bool as_bool(bool def = false) const noexcept {
        if (vtype == 7u) return bval;
        return as_u32(def ? 1u : 0u) != 0u;
    }
};

inline bool skip_kv_value(MemReader& rd, uint32_t vt, int depth) {
    if (depth > 4) return false;
    switch (vt) {
        case 0: case 1: case 7: return rd.skip(1);
        case 2: case 3: return rd.skip(2);
        case 4: case 5: case 6: return rd.skip(4);
        case 10: case 11: case 12: return rd.skip(8);
        case 8: {
            uint64_t ln = 0u;
            return rd.read_val(ln) && ln <= (64ull << 20) && rd.skip((size_t) ln);
        }
        case 9: {
            uint32_t et = 0u;
            uint64_t cnt = 0u;
            if (!rd.read_val(et) || !rd.read_val(cnt) || cnt > 4000000ull) return false;
            if (et == 0 || et == 1 || et == 7) return rd.skip((size_t) cnt);
            if (et == 2 || et == 3) return rd.skip((size_t) cnt * 2u);
            if (et == 4 || et == 5 || et == 6) return rd.skip((size_t) cnt * 4u);
            if (et == 10 || et == 11 || et == 12) return rd.skip((size_t) cnt * 8u);
            for (uint64_t i = 0; i < cnt; ++i) {
                if (!skip_kv_value(rd, et, depth + 1)) return false;
            }
            return true;
        }
        default: return false;
    }
}

inline bool read_kv_value(MemReader& rd, uint32_t vt, bool keep, KvValue& out) {
    if (!keep) return skip_kv_value(rd, vt, 0);
    out = KvValue{};
    out.vtype = vt;
    switch (vt) {
        case 0: { uint8_t v = 0; if (!rd.read_val(v)) return false; out.u64 = v; return true; }
        case 1: { int8_t v = 0; if (!rd.read_val(v)) return false; out.i64 = v; return true; }
        case 2: { uint16_t v = 0; if (!rd.read_val(v)) return false; out.u64 = v; return true; }
        case 3: { int16_t v = 0; if (!rd.read_val(v)) return false; out.i64 = v; return true; }
        case 4: { uint32_t v = 0; if (!rd.read_val(v)) return false; out.u64 = v; return true; }
        case 5: { int32_t v = 0; if (!rd.read_val(v)) return false; out.i64 = v; return true; }
        case 6: { float v = 0; if (!rd.read_val(v)) return false; out.f64 = (double) v; return true; }
        case 7: { uint8_t v = 0; if (!rd.read_val(v)) return false; out.bval = (v != 0); return true; }
        case 8: return rd.read_str(out.str);
        case 10: return rd.read_val(out.u64);
        case 11: return rd.read_val(out.i64);
        case 12: return rd.read_val(out.f64);
        case 9: {
            uint32_t et = 0u;
            uint64_t cnt = 0u;
            if (!rd.read_val(et) || !rd.read_val(cnt) || cnt > 4000000ull) return false;
            // Only keep small numeric arrays (per-layer hparams, <= 256 elements)
            if (cnt <= 256u && (et == 4u || et == 5u || et == 2u || et == 3u || et == 10u || et == 11u)) {
                out.u32_arr.reserve((size_t) cnt);
                for (uint64_t i = 0; i < cnt; ++i) {
                    KvValue elem;
                    if (!read_kv_value(rd, et, true, elem)) return false;
                    out.u32_arr.push_back(elem.as_u32(0u));
                }
                return true;
            }
            for (uint64_t i = 0; i < cnt; ++i) {
                if (!skip_kv_value(rd, et, 1)) return false;
            }
            return true;
        }
        default: return false;
    }
}

/// Auto-discover multi-shard GGUF paths if path matches `*-00001-of-NNNNN.gguf`.
inline std::vector<std::string> discover_gguf_shards(const std::string& first_path) {
    // Support explicit comma-separated shard list as well.
    if (first_path.find(',') != std::string::npos) {
        std::vector<std::string> out;
        size_t start = 0u;
        while (start < first_path.size()) {
            size_t c = first_path.find(',', start);
            std::string part = (c == std::string::npos) ? first_path.substr(start) : first_path.substr(start, c - start);
            if (!part.empty()) out.push_back(std::move(part));
            if (c == std::string::npos) break;
            start = c + 1u;
        }
        return out;
    }

    // Match pattern: <prefix>-00001-of-00002.gguf (5-digit shard index & total)
    const std::string suffix = ".gguf";
    if (first_path.size() > 20u && first_path.ends_with(suffix)) {
        const size_t pos_of = first_path.rfind("-of-");
        if (pos_of != std::string::npos && pos_of >= 6u && pos_of + 4u + 5u + suffix.size() == first_path.size()) {
            const std::string idx_s = first_path.substr(pos_of - 5u, 5u);
            const std::string tot_s = first_path.substr(pos_of + 4u, 5u);
            auto all_digits = [](const std::string& s) {
                for (char ch : s) if (ch < '0' || ch > '9') return false;
                return !s.empty();
            };
            if (first_path[pos_of - 6u] == '-' && all_digits(idx_s) && all_digits(tot_s)) {
                const int tot = std::atoi(tot_s.c_str());
                if (tot >= 2 && tot <= 64) {
                    const std::string prefix = first_path.substr(0, pos_of - 5u);
                    std::vector<std::string> shards;
                    shards.reserve((size_t) tot);
                    bool all_exist = true;
                    for (int k = 1; k <= tot; ++k) {
                        char num[32];
                        std::snprintf(num, sizeof(num), "%05d-of-%05d.gguf", k, tot);
                        std::string cand = prefix + num;
                        if (!std::filesystem::is_regular_file(
                                std::filesystem::path(reinterpret_cast<const char8_t*>(cand.c_str())))) {
                            all_exist = false;
                            break;
                        }
                        shards.push_back(std::move(cand));
                    }
                    if (all_exist && !shards.empty()) return shards;
                }
            }
        }
    }
    return {first_path};
}

}  // namespace detail_gguf

class M5GgufModel {
public:
    M5GgufModel() = default;
    M5GgufModel(const M5GgufModel&) = delete;
    M5GgufModel& operator=(const M5GgufModel&) = delete;

    bool load(const std::string& model_path, std::string& err) {
        clear();
        const auto shard_paths = detail_gguf::discover_gguf_shards(model_path);
        if (shard_paths.empty()) {
            err = "m5_gguf: empty model path";
            return false;
        }

        shards_.resize(shard_paths.size());
        std::unordered_map<std::string, detail_gguf::KvValue> kvs;

        for (size_t si = 0; si < shard_paths.size(); ++si) {
            if (!shards_[si].open(shard_paths[si], err)) {
                clear();
                return false;
            }
            if (!parse_shard((int) si, shards_[si], kvs, err)) {
                clear();
                return false;
            }
        }

        if (!extract_hparams(kvs, err)) {
            clear();
            return false;
        }
        hp_.think_start_token_id = scanned_think_start_id_;
        hp_.think_end_token_id = scanned_think_end_id_;
        if (!bind_tensors(err)) {
            clear();
            return false;
        }
        loaded_ = true;
        return true;
    }

    void clear() noexcept {
        loaded_ = false;
        tensors_.clear();
        layers_.clear();
        tok_embd_ = {};
        output_norm_ = {};
        hc_head_read_ = {};
        output_ = {};
        hp_ = {};
        scanned_think_start_id_ = -1;
        scanned_think_end_id_ = -1;
        shards_.clear();
    }

    bool loaded() const noexcept { return loaded_; }
    const M5HParams& hparams() const noexcept { return hp_; }
    const M5TensorView& tok_embd() const noexcept { return tok_embd_; }
    const M5TensorView& output_norm() const noexcept { return output_norm_; }
    const M5TensorView& hc_head_read() const noexcept { return hc_head_read_; }
    const M5TensorView& output() const noexcept { return output_; }
    const std::vector<M5LayerWeights>& layers() const noexcept { return layers_; }
    const M5LayerWeights& layer(uint32_t il) const noexcept { return layers_[il]; }
    const std::vector<M5MappedFile>& shards() const noexcept { return shards_; }

    const M5TensorView* find_tensor(const std::string& name) const noexcept {
        auto it = tensors_.find(name);
        return (it != tensors_.end()) ? &it->second : nullptr;
    }

    size_t total_mapped_bytes() const noexcept {
        size_t tot = 0u;
        for (const auto& s : shards_) tot += s.size;
        return tot;
    }

    /// Release OS file mappings after all needed weights have been uploaded to VRAM / copied to Host RAM.
    /// Keeps `hp_` metadata intact while preventing OS page-cache bloat on 55+ GiB GGUF files.
    void release_mappings() noexcept {
        shards_.clear();
    }

    uint32_t skipped_mtp_tensors() const noexcept { return skipped_mtp_tensors_; }

private:
    bool parse_shard(int shard_idx, const M5MappedFile& mf,
                     std::unordered_map<std::string, detail_gguf::KvValue>& kvs,
                     std::string& err) {
        detail_gguf::MemReader rd{mf.data, mf.size, 0u};
        char magic[4]{};
        uint32_t ver = 0u;
        uint64_t n_tensors = 0u, n_kv = 0u;
        if (!rd.read_bytes(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
            err = "m5_gguf: bad GGUF magic in " + mf.path;
            return false;
        }
        if (!rd.read_val(ver) || (ver != 2u && ver != 3u)) {
            err = "m5_gguf: unsupported GGUF version " + std::to_string(ver) + " in " + mf.path;
            return false;
        }
        if (!rd.read_val(n_tensors) || !rd.read_val(n_kv) || n_tensors > 200000ull || n_kv > 200000ull) {
            err = "m5_gguf: header counts out of range in " + mf.path;
            return false;
        }

        uint64_t alignment = 32ull;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key;
            uint32_t vt = 0u;
            if (!rd.read_str(key) || !rd.read_val(vt)) {
                err = "m5_gguf: truncated KV metadata in " + mf.path;
                return false;
            }
            if (key == "tokenizer.ggml.tokens" && vt == 9u) {
                uint32_t et = 0u;
                uint64_t cnt = 0u;
                if (!rd.read_val(et) || !rd.read_val(cnt) || cnt > 4000000ull) {
                    err = "m5_gguf: failed reading tokenizer.ggml.tokens in " + mf.path;
                    return false;
                }
                if (et == 8u) {
                    for (uint64_t ti = 0; ti < cnt; ++ti) {
                        uint64_t slen = 0u;
                        if (!rd.read_val(slen) || slen > (64ull << 20) || slen > rd.size - rd.pos) {
                            err = "m5_gguf: truncated token string in " + mf.path;
                            return false;
                        }
                        if (slen == 7u && std::memcmp(rd.base + rd.pos, "[THINK]", 7) == 0 &&
                            scanned_think_start_id_ < 0) {
                            scanned_think_start_id_ = (int32_t) ti;
                        } else if (slen == 8u && std::memcmp(rd.base + rd.pos, "[/THINK]", 8) == 0 &&
                                   scanned_think_end_id_ < 0) {
                            scanned_think_end_id_ = (int32_t) ti;
                        }
                        rd.pos += (size_t) slen;
                    }
                } else {
                    for (uint64_t ti = 0; ti < cnt; ++ti) {
                        if (!detail_gguf::skip_kv_value(rd, et, 1)) {
                            err = "m5_gguf: failed skipping tokenizer.ggml.tokens in " + mf.path;
                            return false;
                        }
                    }
                }
                continue;
            }
            const bool keep = (key == "general.alignment") ||
                              (key == "general.architecture") ||
                              (key == "general.name") ||
                              (key.rfind("nemochonk.", 0) == 0) ||
                              (key.rfind("split.", 0) == 0) ||
                              (key == "tokenizer.ggml.eos_token_id") ||
                              (key == "tokenizer.ggml.bos_token_id");
            detail_gguf::KvValue val;
            if (!detail_gguf::read_kv_value(rd, vt, keep, val)) {
                err = "m5_gguf: failed reading KV '" + key + "' in " + mf.path;
                return false;
            }
            if (keep) {
                if (key == "general.alignment") {
                    const uint64_t a = val.as_u32(32u);
                    if (a > 0u) alignment = a;
                }
                if (shard_idx == 0 || kvs.find(key) == kvs.end()) {
                    kvs[key] = std::move(val);
                }
            }
        }

        struct RawT {
            M5TensorView tv;
            uint64_t offset = 0u;
        };
        std::vector<RawT> raws;
        raws.reserve((size_t) n_tensors);

        for (uint64_t i = 0; i < n_tensors; ++i) {
            RawT rt{};
            if (!rd.read_str(rt.tv.name) || !rd.read_val(rt.tv.n_dims) ||
                rt.tv.n_dims == 0u || rt.tv.n_dims > 4u) {
                err = "m5_gguf: malformed tensor header in " + mf.path;
                return false;
            }
            for (uint32_t d = 0; d < rt.tv.n_dims; ++d) {
                if (!rd.read_val(rt.tv.ne[d]) || rt.tv.ne[d] == 0u) {
                    err = "m5_gguf: invalid tensor dim for " + rt.tv.name;
                    return false;
                }
            }
            if (!rd.read_val(rt.tv.gtype) || !rd.read_val(rt.offset)) {
                err = "m5_gguf: truncated tensor metadata for " + rt.tv.name;
                return false;
            }
            rt.tv.shard_idx = shard_idx;
            rt.tv.row_bytes = ggml_type_row_bytes(rt.tv.gtype, rt.tv.ne[0]);
            const uint64_t n_rows = rt.tv.ne[1] * rt.tv.ne[2] * rt.tv.ne[3];
            rt.tv.nbytes = rt.tv.row_bytes * (size_t) n_rows;
            raws.push_back(std::move(rt));
        }

        const size_t data_base = ((rd.pos + (size_t) alignment - 1u) / (size_t) alignment) * (size_t) alignment;
        for (auto& rt : raws) {
            // Skip MTP draft layer (blk.40.* etc.) harmlessly if present in -MTP GGUFs.
            // We defer layer-index filtering until extract_hparams if needed, or store pointer safely.
            if (rt.tv.nbytes > 0u) {
                if (data_base + (size_t) rt.offset > mf.size ||
                    rt.tv.nbytes > mf.size - (data_base + (size_t) rt.offset)) {
                    err = "m5_gguf: tensor '" + rt.tv.name + "' exceeds file bounds in " + mf.path;
                    return false;
                }
                rt.tv.data = mf.data + data_base + (size_t) rt.offset;
            }
            tensors_[rt.tv.name] = std::move(rt.tv);
        }
        return true;
    }

    bool extract_hparams(const std::unordered_map<std::string, detail_gguf::KvValue>& kvs, std::string& err) {
        auto get = [&](const std::string& k) -> const detail_gguf::KvValue* {
            auto it = kvs.find(k);
            return (it != kvs.end()) ? &it->second : nullptr;
        };
        const auto* arch_v = get("general.architecture");
        if (!arch_v || arch_v->str != "nemochonk") {
            err = "m5_gguf: expected general.architecture='nemochonk', got '" +
                  (arch_v ? arch_v->str : std::string("<missing>")) + "'";
            return false;
        }
        hp_.architecture = arch_v->str;
        const std::string p = "nemochonk.";

        auto req_u32 = [&](const std::string& suffix, uint32_t& dst) -> bool {
            const auto* v = get(p + suffix);
            if (!v) { err = "m5_gguf: missing required KV " + p + suffix; return false; }
            dst = v->as_u32(0u);
            return true;
        };
        auto opt_u32 = [&](const std::string& suffix, uint32_t& dst) {
            if (const auto* v = get(p + suffix)) dst = v->as_u32(dst);
        };
        auto opt_f32 = [&](const std::string& suffix, float& dst) {
            if (const auto* v = get(p + suffix)) dst = v->as_f32(dst);
        };

        if (!req_u32("block_count", hp_.n_layer) || !req_u32("embedding_length", hp_.n_embd)) {
            return false;
        }
        opt_u32("nextn_predict_layers", hp_.n_layer_nextn);
        if (hp_.n_layer_nextn > 0u && hp_.n_layer > hp_.n_layer_nextn) {
            hp_.n_layer -= hp_.n_layer_nextn;
        }
        opt_u32("context_length", hp_.max_context);
        if (const auto* v = get("tokenizer.ggml.bos_token_id")) hp_.bos_token_id = (int32_t) v->as_u32(1u);
        if (const auto* v = get("tokenizer.ggml.eos_token_id")) hp_.eos_token_id = (int32_t) v->as_u32(2u);
        opt_u32("hyper_connection.count", hp_.n_stream);
        opt_f32("attention.layer_norm_rms_epsilon", hp_.rms_eps);
        opt_f32("attention.layer_norm_epsilon", hp_.layer_norm_eps);

        opt_u32("attention.head_count", hp_.n_head);
        opt_u32("attention.key_length", hp_.head_dim);
        opt_u32("attention.indexer.head_count", hp_.indexer_n_head);
        opt_u32("attention.indexer.key_length", hp_.indexer_head_dim);
        opt_u32("attention.indexer.top_k", hp_.indexer_top_k);

        opt_u32("ssm.conv_kernel", hp_.ssm_conv_k);
        opt_u32("ssm.state_size", hp_.ssm_d_state);
        opt_u32("ssm.inner_size", hp_.ssm_d_inner);
        opt_u32("ssm.group_count", hp_.ssm_n_group);
        opt_u32("ssm.time_step_rank", hp_.ssm_dt_rank);
        opt_f32("ssm.decay_min", hp_.ssm_decay_min);
        hp_.ssm_householder_count = 3u;
        hp_.relu_clamp = 16.0f;

        opt_u32("moe_latent_size", hp_.moe_latent_size);
        opt_u32("expert_count", hp_.n_expert);
        opt_u32("expert_used_count", hp_.n_expert_used);
        opt_u32("expert_shared_count", hp_.n_expert_shared);
        opt_f32("expert_weights_scale", hp_.expert_weights_scale);
        if (const auto* v = get(p + "expert_weights_norm")) hp_.expert_weights_norm = v->as_bool(true);
        opt_u32("expert_gating_func", hp_.expert_gating_func);
        if (const auto* v = get(p + "router_bias_space")) {
            hp_.router_bias_on_logits = (v->str == "logit");
        }

        // Per-layer arrays (scalar or array KV)
        auto load_layer_arr = [&](const std::string& suffix, uint32_t def_val, std::vector<uint32_t>& out) {
            out.assign(hp_.n_layer, def_val);
            const auto* v = get(p + suffix);
            if (!v) return;
            if (v->vtype == 9u && !v->u32_arr.empty()) {
                for (uint32_t i = 0; i < hp_.n_layer && i < (uint32_t) v->u32_arr.size(); ++i) {
                    out[i] = v->u32_arr[i];
                }
            } else {
                const uint32_t sc = v->as_u32(def_val);
                std::fill(out.begin(), out.end(), sc);
            }
        };
        load_layer_arr("attention.head_count_kv", 0u, hp_.n_head_kv_arr);
        load_layer_arr("feed_forward_length", 0u, hp_.n_ff_arr);
        load_layer_arr("expert_feed_forward_length", 0u, hp_.n_ff_exp_arr);
        load_layer_arr("expert_used_count", hp_.n_expert_used, hp_.n_expert_used_arr);

        if (hp_.n_layer == 0u || hp_.n_embd == 0u || hp_.n_stream != 3u || hp_.ssm_conv_k != 4u) {
            err = "m5_gguf: unsupported NemoChonk core geometry (n_layer=" + std::to_string(hp_.n_layer) +
                  ", n_embd=" + std::to_string(hp_.n_embd) + ", n_stream=" + std::to_string(hp_.n_stream) + ")";
            return false;
        }

        hp_.block_kind.resize(hp_.n_layer);
        for (uint32_t i = 0; i < hp_.n_layer; ++i) {
            const bool is_gdp = (hp_.n_head_kv_arr[i] == 0u);
            const bool has_moe = (hp_.n_ff_exp_arr[i] > 0u);
            const bool has_dense = (!has_moe && hp_.n_ff_arr[i] > 0u);
            if (!is_gdp) {
                hp_.block_kind[i] = M5BlockKind::DsaMoe;
            } else if (has_moe) {
                hp_.block_kind[i] = M5BlockKind::GdpMoe;
            } else if (has_dense) {
                hp_.block_kind[i] = M5BlockKind::GdpDense;
            } else {
                hp_.block_kind[i] = M5BlockKind::GdpOnly;
            }
        }
        return true;
    }

    bool bind_tensors(std::string& err) {
        // Count and ignore any MTP tensors (blk.L.* where L >= n_layer)
        skipped_mtp_tensors_ = 0u;
        for (const auto& kv : tensors_) {
            if (kv.first.rfind("blk.", 0) == 0) {
                const size_t dot = kv.first.find('.', 4);
                if (dot != std::string::npos) {
                    const int lid = std::atoi(kv.first.substr(4, dot - 4).c_str());
                    if (lid >= (int) hp_.n_layer) ++skipped_mtp_tensors_;
                }
            }
        }

        auto req_t = [&](const std::string& name, M5TensorView& dst) -> bool {
            const M5TensorView* tv = find_tensor(name);
            if (!tv || !tv->valid()) {
                err = "m5_gguf: missing required tensor '" + name + "'";
                return false;
            }
            dst = *tv;
            return true;
        };

        if (!req_t("token_embd.weight", tok_embd_) ||
            !req_t("output_norm.weight", output_norm_) ||
            !req_t("hc_head_read.weight", hc_head_read_) ||
            !req_t("output.weight", output_)) {
            return false;
        }
        hp_.vocab_size = (uint32_t) tok_embd_.ne[1];
        if (tok_embd_.ne[0] != hp_.n_embd || output_.ne[0] != hp_.n_embd || output_.ne[1] != hp_.vocab_size) {
            err = "m5_gguf: token_embd / output shape mismatch";
            return false;
        }

        layers_.clear();
        layers_.resize(hp_.n_layer);

        for (uint32_t i = 0; i < hp_.n_layer; ++i) {
            auto& l = layers_[i];
            l.layer_id = i;
            l.kind = hp_.block_kind[i];
            const std::string bp = "blk." + std::to_string(i) + ".";

            if (!req_t(bp + "attn_norm.weight", l.attn_norm) ||
                !req_t(bp + "hc_attn_read.weight", l.hc_attn_read) ||
                !req_t(bp + "hc_attn_write.weight", l.hc_attn_write) ||
                !req_t(bp + "hc_attn_mix.weight", l.hc_attn_mix)) {
                return false;
            }

            if (l.kind != M5BlockKind::DsaMoe) {
                if (!req_t(bp + "attn_q.weight", l.wq) ||
                    !req_t(bp + "attn_k.weight", l.wk) ||
                    !req_t(bp + "attn_v.weight", l.wv) ||
                    !req_t(bp + "attn_output.weight", l.wo) ||
                    !req_t(bp + "attn_gate.weight", l.wg) ||
                    !req_t(bp + "ssm_conv1d.weight", l.ssm_conv1d) ||
                    !req_t(bp + "ssm_alpha.weight", l.ssm_alpha) ||
                    !req_t(bp + "ssm_beta.weight", l.ssm_beta) ||
                    !req_t(bp + "ssm_a.weight", l.ssm_a) ||
                    !req_t(bp + "ssm_dt.bias", l.ssm_dt_b) ||
                    !req_t(bp + "ssm_norm.weight", l.ssm_norm)) {
                    return false;
                }
            } else {
                if (!req_t(bp + "attn_q.weight", l.wq) ||
                    !req_t(bp + "attn_k.weight", l.wk) ||
                    !req_t(bp + "attn_v.weight", l.wv) ||
                    !req_t(bp + "attn_output.weight", l.wo) ||
                    !req_t(bp + "indexer.q_norm.weight", l.idx_q_norm) ||
                    !req_t(bp + "indexer.q_norm.bias", l.idx_q_norm_b) ||
                    !req_t(bp + "indexer.k_norm.weight", l.idx_k_norm) ||
                    !req_t(bp + "indexer.k_norm.bias", l.idx_k_norm_b) ||
                    !req_t(bp + "indexer.attn_q_b.weight", l.idx_attn_q_b) ||
                    !req_t(bp + "indexer.attn_k.weight", l.idx_attn_k) ||
                    !req_t(bp + "indexer.proj.weight", l.idx_proj)) {
                    return false;
                }
            }

            // Trap 2: Standalone GDP blocks (GdpOnly) legitimately have NO ffn_* / hc_ffn_* tensors!
            if (l.kind == M5BlockKind::GdpOnly) {
                continue;
            }

            if (!req_t(bp + "ffn_norm.weight", l.ffn_norm) ||
                !req_t(bp + "hc_ffn_read.weight", l.hc_ffn_read) ||
                !req_t(bp + "hc_ffn_write.weight", l.hc_ffn_write) ||
                !req_t(bp + "hc_ffn_mix.weight", l.hc_ffn_mix)) {
                return false;
            }

            if (l.kind == M5BlockKind::GdpDense) {
                if (!req_t(bp + "ffn_up.weight", l.ffn_up) ||
                    !req_t(bp + "ffn_down.weight", l.ffn_down)) {
                    return false;
                }
            } else {
                // GdpMoe or DsaMoe
                if (!req_t(bp + "hc_moe_read.weight", l.hc_moe_read) ||
                    !req_t(bp + "ffn_pre_exp_norm.weight", l.ffn_pre_exp_norm) ||
                    !req_t(bp + "ffn_gate_inp.weight", l.ffn_gate_inp) ||
                    !req_t(bp + "exp_probs_b.bias", l.ffn_exp_probs_b) ||
                    !req_t(bp + "ffn_latent_down.weight", l.ffn_latent_down) ||
                    !req_t(bp + "ffn_latent_up.weight", l.ffn_latent_up) ||
                    !req_t(bp + "ffn_routed_norm.weight", l.ffn_routed_norm) ||
                    !req_t(bp + "ffn_up_exps.weight", l.ffn_up_exps) ||
                    !req_t(bp + "ffn_down_exps.weight", l.ffn_down_exps) ||
                    !req_t(bp + "ffn_up_shexp.weight", l.ffn_up_shexp) ||
                    !req_t(bp + "ffn_down_shexp.weight", l.ffn_down_shexp)) {
                    return false;
                }
                if (l.ffn_up_exps.ne[2] != hp_.n_expert || l.ffn_down_exps.ne[2] != hp_.n_expert) {
                    err = "m5_gguf: MoE expert count mismatch at layer " + std::to_string(i);
                    return false;
                }
            }
        }
        return true;
    }

    bool loaded_ = false;
    M5HParams hp_{};
    std::vector<M5MappedFile> shards_;
    std::unordered_map<std::string, M5TensorView> tensors_;
    M5TensorView tok_embd_{};
    M5TensorView output_norm_{};
    M5TensorView hc_head_read_{};
    M5TensorView output_{};
    std::vector<M5LayerWeights> layers_;
    uint32_t skipped_mtp_tensors_ = 0u;
    int32_t scanned_think_start_id_ = -1;
    int32_t scanned_think_end_id_ = -1;
};

}  // namespace archi_own::m5_io
