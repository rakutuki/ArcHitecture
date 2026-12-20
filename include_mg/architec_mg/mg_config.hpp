// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// include_mg/architec_mg/mg_config.hpp - Canonical configuration, architectural invariants,
// KV cache budget formulas, and forward-phase extension hooks for ArcHitecture-MG
// (Meta Muse Glimmer 1.5 30B Dense + 39:13 Hybrid SWA/Global Attention).
//
// Primary spec sources verified against upstream config.json, llama.cpp muse-glimmer.cpp,
// and Unsloth Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf header:
//   * general.architecture = "muse-glimmer" (also accept "muse_glimmer")
//   * 52 layers, hidden_size = 6656, intermediate_size = 19968, SwiGLU (silu), attention_bias = false
//   * GQA 32:2 (16:1), head_dim = 128, Gated Attention (sigmoid(attn_gate @ attn_inp) * attn_out)
//   * 39:13 hybrid map: [Local, Local, Local, Global] x 13 (0-indexed (l % 4) == 3 is Global Full + NoPE;
//     remaining 39 layers are Local SWA window = 2048 + Normal RoPE with rope_theta = 500000.0)
//   * Scaleless QK-Norm with qk_scale_factor = 3.87 (synthesized into attn_q_norm = 3.87, attn_k_norm = 1.0)
//   * Embedding weightless RMSNorm (eps = 1e-5)
//   * Sandwich RMSNorm: pre-attn / pre-ffn / final norm eps = 1e-5; post-attn / post-ffw norm eps = 1e-8;
//     weights preserve bf16(1 + w) quantization grid (folded at GGUF conversion time)
//   * vocab_size = 202048, tie_word_embeddings = false, logit_scale = 1/sqrt(26) ~= 0.19611613513818404,
//     final_logit_softcapping = 20.0 (20.0f * tanhf(logit / 20.0f))
//   * bos = 200000, eos = {200001, 200008}, pad = 200018, max_position_embeddings = 1048576
#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace archi_mg {

// ---- Canonical Muse Glimmer 1.5 (30B) architectural constants ----
inline constexpr std::string_view kMgArchNameHyphen     = "muse-glimmer";
inline constexpr std::string_view kMgArchNameUnderscore = "muse_glimmer";
inline constexpr std::string_view kMgDFlashArchName     = "dflash";

inline constexpr uint32_t kMgDefaultNumLayers              = 52u;
inline constexpr uint32_t kMgDefaultHiddenSize             = 6656u;
inline constexpr uint32_t kMgDefaultIntermediateSize       = 19968u;
inline constexpr uint32_t kMgDefaultNumAttentionHeads      = 32u;
inline constexpr uint32_t kMgDefaultNumKeyValueHeads       = 2u;
inline constexpr uint32_t kMgDefaultHeadDim                = 128u;
inline constexpr uint32_t kMgDefaultGqaGroupSize           = 16u;
inline constexpr uint32_t kMgDefaultSlidingWindow          = 2048u;
inline constexpr uint32_t kMgDefaultSwaPeriod              = 4u;
inline constexpr uint32_t kMgDefaultLocalSwaLayers         = 39u;
inline constexpr uint32_t kMgDefaultGlobalFullLayers       = 13u;

inline constexpr float    kMgDefaultQkScaleFactor          = 3.87f;
inline constexpr float    kMgDefaultRmsNormEps             = 1e-5f;
inline constexpr float    kMgDefaultPostNormEps            = 1e-8f;
inline constexpr float    kMgDefaultLogitScale             = 0.19611613513818404f; // 1 / sqrt(26)
inline constexpr float    kMgDefaultFinalLogitSoftcapping  = 20.0f;
inline constexpr float    kMgDefaultRopeTheta              = 500000.0f;
inline constexpr uint32_t kMgDefaultMaxPositionEmbeddings  = 1048576u;

inline constexpr uint32_t kMgDefaultVocabSize              = 202048u;
inline constexpr bool     kMgDefaultTieWordEmbeddings      = false;
inline constexpr bool     kMgDefaultAttentionBias          = false;

inline constexpr int32_t  kMgDefaultBosTokenId             = 200000;
inline constexpr int32_t  kMgDefaultEosTokenId             = 200001;
inline constexpr int32_t  kMgDefaultEotTokenId             = 200008;
inline constexpr int32_t  kMgDefaultPadTokenId             = 200018;

// Official recommended sampling defaults (use T=0.0 only for deterministic parity tests)
inline constexpr float    kMgRecommendedTemperature        = 1.0f;
inline constexpr float    kMgRecommendedTopP               = 0.95f;
inline constexpr int32_t  kMgRecommendedTopK               = 64;

// Phase MG-2 ControlVector default layer bands (hidden_size = 6656)
inline constexpr uint32_t kMgCvecAdditiveFirstLayer        = 20u;
inline constexpr uint32_t kMgCvecAdditiveLastLayer         = 42u;
inline constexpr uint32_t kMgCvecProjectFirstLayer         = 8u;
inline constexpr uint32_t kMgCvecProjectLastLayer          = 46u;
inline constexpr uint32_t kMgCvecMaxRank                   = 6u;

// Phase MG-4 DFlash-2 5-layer tap schedule
// Output of layers {1, 13, 25, 37, 49} == input of layers {2, 14, 26, 38, 50} (dflash.target_layers)
inline constexpr uint32_t kMgDFlashNumTaps = 5u;
inline constexpr std::array<uint32_t, kMgDFlashNumTaps> kMgDFlashTargetLayerIds = {1u, 13u, 25u, 37u, 49u};
inline constexpr std::array<uint32_t, kMgDFlashNumTaps> kMgDFlashTargetInputLayerIds = {2u, 14u, 26u, 38u, 50u};

inline bool is_mg_architecture(std::string_view arch) noexcept {
    return arch == kMgArchNameHyphen || arch == kMgArchNameUnderscore;
}

inline bool is_mg_default_global_layer(uint32_t layer_idx) noexcept {
    return (layer_idx % kMgDefaultSwaPeriod) == (kMgDefaultSwaPeriod - 1u);
}

inline bool is_mg_default_local_swa_layer(uint32_t layer_idx) noexcept {
    return !is_mg_default_global_layer(layer_idx);
}

// ---- BF16 (1 + w) numeric grid helpers ----
// Preserves the exact bf16(1 + w) contract without FP32 re-expansion drift (+0.0037 KLD).
inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t rounding_bias = 0x00007FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

/// Rounds raw weight w into bf16(1.0f + bf16(w)) matching Meta/Unsloth Sandwich RMSNorm contract.
inline float quantize_bf16_one_plus_w(float w) noexcept {
    const float w_bf16 = bf16_to_f32(f32_to_bf16_rne(w));
    return bf16_to_f32(f32_to_bf16_rne(1.0f + w_bf16));
}

/// Returns true iff an FP32 value lies exactly on the BF16 grid (low 16 mantissa bits are zero).
inline bool is_exact_bf16_grid_f32(float v) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    return (bits & 0xFFFFu) == 0u;
}

/// Applies Muse Glimmer output logit scaling and tanh softcapping:
///   y = softcap * tanh((logit * logit_scale) / softcap)
inline float apply_mg_logit_postop(float logit, float logit_scale, float softcap) noexcept {
    float v = logit * logit_scale;
    if (softcap > 0.0f) {
        v = softcap * std::tanh(v / softcap);
    }
    return v;
}

enum class MgLayerAttnKind : uint8_t {
    LocalSwa   = 0,  // Sliding window = 2048 + Normal RoPE (theta = 500000.0)
    GlobalFull = 1,  // Full context + NoPE (RoPE skipped)
};

enum class MgRopeStyle : uint8_t {
    NormalAdjacent = 0,  // LLAMA_ROPE_TYPE_NORM: consecutive pairs (2i, 2i+1)
    NeoXSplitHalf  = 1,  // Reserved for diagnostics only
};

enum class MgKvFormat : uint8_t {
    Fp16 = 0,  // 2 bytes / element (default for both 39 SWA and 13 Global layers)
    Int4 = 1,  // Reserved extension for 13 Global layers (32-elem group FP16 scale+min + 16B packed nibbles = 20 B / 32 elem)
};

enum class MgBehaviorProfile : uint8_t {
    Standard    = 0,  // reasoning_effort=medium(32), CVec OFF
    StrictGuard = 1,  // reasoning_effort=medium(32), CVec additive_rms L20..42
    CodingAgent = 2,  // reasoning_effort=high(256), CVec OFF (DFlash-2 Gear 2 preferred in MG-4)
    Creative    = 3,  // reasoning_effort=low(8)/medium(32), CVec project_orth L08..46
};

// ---- Phase MG-2 reserved Dual-Mode ControlVector extension hooks (disabled by default, zero overhead) ----
enum class MgCvecMode : uint8_t {
    Off         = 0,
    AdditiveRms = 1,  // Over-refusal / strict guard: h <- h + alpha * (rms(h)/sigma_ref) * u_l on L20..42
    ProjectOrth = 2,  // Refusal relaxation / creative: dh <- dh - s * sum_{r=1..k} (dh . v_{l,r}) v_{l,r} on L08..46
};

enum class MgCvecTapKind : uint8_t {
    None      = 0,
    PromptEnd = 1,
    ThinkEnd  = 2,
};

struct MgCvecHookConfig {
    bool enabled = false;
    MgCvecMode mode = MgCvecMode::Off;
    uint32_t hidden_size = kMgDefaultHiddenSize;
    uint32_t first_layer = kMgCvecAdditiveFirstLayer;
    uint32_t last_layer  = kMgCvecAdditiveLastLayer;
    uint32_t rank        = 1u;   // 1..6 for ProjectOrth; 1 for AdditiveRms
    float scale          = 0.0f;
    bool tap_with_cvec   = false;
    MgCvecTapKind tap_kind = MgCvecTapKind::None;
    const float* d_directions = nullptr; // Device pointer [n_layers, rank, hidden_size] (reserved)
    const float* d_ref_rms    = nullptr; // Device pointer [n_layers] for AdditiveRms (reserved)
    float* d_tap_out          = nullptr; // Device tap sink [n_layers, hidden_size] (reserved)
};

// ---- Phase MG-4 reserved DFlash-2 5-layer tap hook (disabled by default, zero overhead) ----
struct MgDFlashTapHook {
    bool enabled = false;
    std::array<uint32_t, kMgDFlashNumTaps> target_layer_ids = kMgDFlashTargetLayerIds;
    std::array<const float*, kMgDFlashNumTaps> d_layer_out_ptrs = {nullptr, nullptr, nullptr, nullptr, nullptr};
    float* d_tap_ring = nullptr; // Optional device ring buffer [5, hidden_size] for DFlash-2 drafter

    bool is_tap_layer(uint32_t layer_idx, uint32_t& out_slot) const noexcept {
        if (!enabled) return false;
        for (uint32_t s = 0u; s < kMgDFlashNumTaps; ++s) {
            if (target_layer_ids[s] == layer_idx) {
                out_slot = s;
                return true;
            }
        }
        return false;
    }
};

// ---- KV cache memory budget report ----
struct MgKvBudget {
    uint32_t max_ctx = 0u;
    uint32_t local_swa_layers = 0u;
    uint32_t global_full_layers = 0u;
    uint32_t sliding_window = 0u;
    MgKvFormat global_kv_format = MgKvFormat::Fp16;
    uint64_t local_swa_bytes = 0u;
    uint64_t global_bytes_per_token = 0u;
    uint64_t global_bytes_total = 0u;
    uint64_t total_kv_bytes = 0u;

    double local_swa_mib() const noexcept { return static_cast<double>(local_swa_bytes) / (1024.0 * 1024.0); }
    double global_total_mib() const noexcept { return static_cast<double>(global_bytes_total) / (1024.0 * 1024.0); }
    double total_kv_gib() const noexcept { return static_cast<double>(total_kv_bytes) / (1024.0 * 1024.0 * 1024.0); }
};

struct MgModelConfig {
    std::string architecture            = std::string(kMgArchNameHyphen);
    uint32_t num_hidden_layers          = kMgDefaultNumLayers;
    uint32_t hidden_size                = kMgDefaultHiddenSize;
    uint32_t intermediate_size          = kMgDefaultIntermediateSize;
    uint32_t num_attention_heads        = kMgDefaultNumAttentionHeads;
    uint32_t num_key_value_heads        = kMgDefaultNumKeyValueHeads;
    uint32_t head_dim                   = kMgDefaultHeadDim;
    uint32_t sliding_window             = kMgDefaultSlidingWindow;
    uint32_t vocab_size                 = kMgDefaultVocabSize;
    uint32_t max_position_embeddings    = kMgDefaultMaxPositionEmbeddings;

    bool     attention_bias             = kMgDefaultAttentionBias;
    bool     tie_word_embeddings        = kMgDefaultTieWordEmbeddings;
    bool     gated_attention            = true;
    bool     use_embedding_rmsnorm      = true;
    bool     sandwich_post_norm         = true;
    bool     norm_weight_has_plus_one   = true; // GGUF weights already store bf16(1 + w)

    float    rms_norm_eps               = kMgDefaultRmsNormEps;
    float    post_norm_eps              = kMgDefaultPostNormEps;
    float    qk_scale_factor            = kMgDefaultQkScaleFactor;
    float    logit_scale                = kMgDefaultLogitScale;
    float    final_logit_softcapping    = kMgDefaultFinalLogitSoftcapping;
    float    rope_theta                 = kMgDefaultRopeTheta;
    MgRopeStyle rope_style              = MgRopeStyle::NormalAdjacent;

    int32_t  bos_token_id               = kMgDefaultBosTokenId;
    int32_t  eos_token_id               = kMgDefaultEosTokenId;
    int32_t  eot_token_id               = kMgDefaultEotTokenId;
    int32_t  pad_token_id               = kMgDefaultPadTokenId;

    // Per-layer attention type & RoPE mask (len == num_hidden_layers)
    std::vector<MgLayerAttnKind> layer_attn_kinds;
    std::vector<uint8_t> layer_uses_rope;

    static MgModelConfig make_default_30b() {
        MgModelConfig c;
        c.init_default_layer_schedule();
        return c;
    }

    void init_default_layer_schedule() {
        layer_attn_kinds.resize(num_hidden_layers);
        layer_uses_rope.resize(num_hidden_layers);
        for (uint32_t l = 0u; l < num_hidden_layers; ++l) {
            const bool is_local = is_mg_default_local_swa_layer(l);
            layer_attn_kinds[l] = is_local ? MgLayerAttnKind::LocalSwa : MgLayerAttnKind::GlobalFull;
            layer_uses_rope[l]  = is_local ? 1u : 0u; // Local SWA = RoPE, Global Full = NoPE
        }
    }

    void apply_swa_pattern(const std::vector<bool>& is_swa_pattern) {
        layer_attn_kinds.resize(num_hidden_layers);
        layer_uses_rope.resize(num_hidden_layers);
        for (uint32_t l = 0u; l < num_hidden_layers; ++l) {
            const bool is_local = (l < is_swa_pattern.size()) ? is_swa_pattern[l] : is_mg_default_local_swa_layer(l);
            layer_attn_kinds[l] = is_local ? MgLayerAttnKind::LocalSwa : MgLayerAttnKind::GlobalFull;
            layer_uses_rope[l]  = is_local ? 1u : 0u;
        }
    }

    bool is_local_swa_layer(uint32_t layer_idx) const noexcept {
        if (layer_idx < layer_attn_kinds.size()) {
            return layer_attn_kinds[layer_idx] == MgLayerAttnKind::LocalSwa;
        }
        return is_mg_default_local_swa_layer(layer_idx);
    }

    bool is_global_layer(uint32_t layer_idx) const noexcept {
        return !is_local_swa_layer(layer_idx);
    }

    bool layer_has_rope(uint32_t layer_idx) const noexcept {
        if (layer_idx < layer_uses_rope.size()) {
            return layer_uses_rope[layer_idx] != 0u;
        }
        return is_local_swa_layer(layer_idx);
    }

    uint32_t local_swa_layer_count() const noexcept {
        uint32_t n = 0u;
        for (uint32_t l = 0u; l < num_hidden_layers; ++l) {
            if (is_local_swa_layer(l)) ++n;
        }
        return n;
    }

    uint32_t global_full_layer_count() const noexcept {
        return num_hidden_layers - local_swa_layer_count();
    }

    uint32_t q_dim() const noexcept { return num_attention_heads * head_dim; }
    uint32_t kv_dim() const noexcept { return num_key_value_heads * head_dim; }
    uint32_t gqa_group_size() const noexcept {
        return (num_key_value_heads > 0u) ? (num_attention_heads / num_key_value_heads) : 0u;
    }
    float attn_kq_scale() const noexcept {
        return (head_dim > 0u) ? (1.0f / std::sqrt(static_cast<float>(head_dim))) : 1.0f;
    }

    bool is_eos_token(int32_t tok) const noexcept {
        return tok == eos_token_id || tok == eot_token_id;
    }

    MgKvBudget compute_kv_budget(uint32_t max_ctx, MgKvFormat global_fmt = MgKvFormat::Fp16) const noexcept {
        MgKvBudget b{};
        b.max_ctx = max_ctx;
        b.local_swa_layers = local_swa_layer_count();
        b.global_full_layers = global_full_layer_count();
        b.sliding_window = sliding_window;
        b.global_kv_format = global_fmt;

        // Local SWA ring buffer: fixed 2048 slots in FP16 (K and V, 2 bytes each)
        const uint64_t kv_elems_per_layer_tok = 2ull * static_cast<uint64_t>(num_key_value_heads) * static_cast<uint64_t>(head_dim);
        const uint64_t fp16_bytes_per_layer_tok = kv_elems_per_layer_tok * 2ull;
        b.local_swa_bytes = static_cast<uint64_t>(b.local_swa_layers) * static_cast<uint64_t>(sliding_window) * fp16_bytes_per_layer_tok;

        if (global_fmt == MgKvFormat::Fp16) {
            b.global_bytes_per_token = static_cast<uint64_t>(b.global_full_layers) * fp16_bytes_per_layer_tok;
        } else {
            // INT4 group-32: 16B packed nibbles + 2B fp16 scale + 2B fp16 min = 20B per 32 elements
            const uint64_t groups_per_layer_tok = (kv_elems_per_layer_tok + 31ull) / 32ull;
            b.global_bytes_per_token = static_cast<uint64_t>(b.global_full_layers) * groups_per_layer_tok * 20ull;
        }
        b.global_bytes_total = b.global_bytes_per_token * static_cast<uint64_t>(max_ctx);
        b.total_kv_bytes = b.local_swa_bytes + b.global_bytes_total;
        return b;
    }

    bool validate(std::string& err, bool strict_30b = false) const {
        if (!is_mg_architecture(architecture)) {
            err = "unsupported architecture: '" + architecture + "' (expected 'muse-glimmer' or 'muse_glimmer')";
            return false;
        }
        if (num_hidden_layers == 0u || hidden_size == 0u || intermediate_size == 0u) {
            err = "invalid zero dimension in layer/hidden/intermediate sizes";
            return false;
        }
        if (num_attention_heads == 0u || num_key_value_heads == 0u || head_dim == 0u) {
            err = "invalid zero attention head configuration";
            return false;
        }
        if ((num_attention_heads % num_key_value_heads) != 0u) {
            err = "num_attention_heads must be divisible by num_key_value_heads";
            return false;
        }
        if ((head_dim % 2u) != 0u) {
            err = "head_dim must be even for RoPE";
            return false;
        }
        if (sliding_window == 0u || vocab_size == 0u) {
            err = "sliding_window and vocab_size must be positive";
            return false;
        }
        if (rms_norm_eps <= 0.0f || post_norm_eps <= 0.0f || qk_scale_factor <= 0.0f || logit_scale <= 0.0f) {
            err = "eps/qk_scale_factor/logit_scale must be strictly positive";
            return false;
        }
        if (final_logit_softcapping < 0.0f || rope_theta <= 0.0f) {
            err = "final_logit_softcapping must be >= 0 and rope_theta > 0";
            return false;
        }
        if (attention_bias) {
            err = "Muse Glimmer requires attention_bias == false";
            return false;
        }
        if (!layer_attn_kinds.empty() && layer_attn_kinds.size() != num_hidden_layers) {
            err = "layer_attn_kinds size mismatch";
            return false;
        }
        if (!layer_uses_rope.empty() && layer_uses_rope.size() != num_hidden_layers) {
            err = "layer_uses_rope size mismatch";
            return false;
        }
        if (strict_30b) {
            if (num_hidden_layers != kMgDefaultNumLayers ||
                hidden_size != kMgDefaultHiddenSize ||
                intermediate_size != kMgDefaultIntermediateSize ||
                num_attention_heads != kMgDefaultNumAttentionHeads ||
                num_key_value_heads != kMgDefaultNumKeyValueHeads ||
                head_dim != kMgDefaultHeadDim ||
                sliding_window != kMgDefaultSlidingWindow ||
                vocab_size != kMgDefaultVocabSize ||
                tie_word_embeddings != kMgDefaultTieWordEmbeddings) {
                err = "strict 30B Muse Glimmer 1.5 parameter mismatch";
                return false;
            }
            if (local_swa_layer_count() != kMgDefaultLocalSwaLayers ||
                global_full_layer_count() != kMgDefaultGlobalFullLayers) {
                err = "strict 30B requires 39 Local SWA and 13 Global Full layers";
                return false;
            }
        }
        return true;
    }
};

} // namespace archi_mg
