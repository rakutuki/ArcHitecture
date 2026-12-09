// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/q4/memory/native_dense_loader_q4.hpp - Wave 3b (Package B1): the Q4 (Qwen4-35B-A3B) dense-tensor planning rules.
//
// Derived from own/memory/native_dense_loader_b70.hpp, which is NOT modified: this header includes it and adds
// the Q4-specific rules in its own namespace (no redefinition, no ODR clash when both are included):
//   * the fused `blk.L.attn_qkv_gate.weight` ([2048, 12288], L < 40) is eligible; the driver serves it as the two
//     logical tensors attn_qkv ([2048, 8192]) and attn_gate ([2048, 4096]) with ZERO copy (two plans over one tensor);
//   * the MTP block `blk.40.*` (block_count 41, nextn_predict_layers 1) is never served: layer >= n_layers is out.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "../../memory/native_dense_loader_b70.hpp"

namespace archi_own::dense_loader_q4 {

namespace base = archi_own::dense_loader_b70;

using base::ends_with;
using base::layer_index_of;

/// Q4 body depth: block_count 41 minus nextn_predict_layers 1.
inline constexpr int kQ4Layers = 40;
/// The fused tensor's split (rows of the [2048, 12288] matrix): attn_qkv = ssm_conv_channels, attn_gate = ssm_value_dim.
inline constexpr int kFusedQkvRows = 8192;
inline constexpr int kFusedGateRows = 4096;

inline constexpr std::string_view kFusedSuffix = ".attn_qkv_gate.weight";

/// "blk.N.attn_qkv_gate.weight" (any N).
inline bool is_fused_qkv_gate_name(std::string_view name) {
    return name.substr(0, 4) == "blk." && layer_index_of(name) >= 0 && ends_with(name, kFusedSuffix);
}

/// True when the tensor belongs past the body (the MTP / nextn block, "blk.40.*" and above).
inline bool is_beyond_body(std::string_view name, int n_layers = kQ4Layers) {
    const long l = layer_index_of(name);
    return l >= 0 && l >= n_layers;
}

/// set_layer_range with the Q4 cap: non-block tensors are in range; layer >= n_layers never is (blk.40 excluded);
/// lb < 0 means "no lower/upper bound" for the body, as in the base rule.
inline bool in_layer_range(std::string_view name, int lb, int le, int n_layers = kQ4Layers) {
    if (is_beyond_body(name, n_layers)) return false;
    return base::in_layer_range(name, lb, le);
}

/// base::eligible_dense_tensor plus ".attn_qkv_gate.weight"; blk.>=n_layers is never eligible.
inline bool eligible_dense_tensor(std::string_view name, int gguf_type, bool include_ple_key,
                                  int n_layers = kQ4Layers) {
    if (is_beyond_body(name, n_layers)) return false;
    if (is_fused_qkv_gate_name(name)) return true;
    return base::eligible_dense_tensor(name, gguf_type, include_ple_key);
}

inline bool servable_dense_tensor(std::string_view name, int gguf_type, bool native_mmvq_ok, bool include_ple_key,
                                  int n_layers = kQ4Layers) {
    return native_mmvq_ok && eligible_dense_tensor(name, gguf_type, include_ple_key, n_layers);
}

/// "blk.L.attn_qkv_gate.weight" -> "blk.L.attn_qkv.weight".
inline std::string fused_qkv_name(std::string_view fused) {
    return std::string(fused.substr(0, fused.size() - kFusedSuffix.size())) + ".attn_qkv.weight";
}
/// "blk.L.attn_qkv_gate.weight" -> "blk.L.attn_gate.weight".
inline std::string fused_gate_name(std::string_view fused) {
    return std::string(fused.substr(0, fused.size() - kFusedSuffix.size())) + ".attn_gate.weight";
}

}  // namespace archi_own::dense_loader_q4
