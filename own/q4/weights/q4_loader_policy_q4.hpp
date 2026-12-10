// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
//
// own/q4/weights/q4_loader_policy_q4.hpp - Wave 5a: single entry point for Q4 (Qwen4-35B-A3B) GGUF / PLE loader policy.
// Consolidates the 4-layer loader checks (standalone PLE waiver, qwen4exp geometry validation, blk.40 embedded-MTP body
// exclusion) used by engine_q4/core/{native_head_q4,native_dense}.cpp and own/q4/weights/gguf_split_q4.hpp.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace archi::q4_loader {

inline constexpr int64_t kQ4BodyLayers = 40;
inline constexpr int64_t kQ4MtpLayerIndex = 40;
inline constexpr int64_t kQ4NumExperts = 256;
inline constexpr int64_t kQ4TopK = 8;
inline constexpr int64_t kQ4NEmbd = 2048;

/// Architecture strings accepted for a standalone PLE GGUF (engram-Q8_0.gguf_file / engram-IQ4_NL.gguf_file).
inline constexpr bool is_standalone_ple_arch(std::string_view arch) noexcept {
    return arch == "strata-ple" || arch == "architec-ple";
}

/// True when a GGUF tensor name belongs to the embedded MTP layer (blk.40.*) and must be excluded from body loading.
inline bool is_embedded_mtp_tensor(std::string_view name) noexcept {
    return name.rfind("blk.40.", 0) == 0;
}

/// True when the layer index is a Q4 body layer (0..39).
inline constexpr bool is_body_layer(int64_t layer) noexcept {
    return layer >= 0 && layer < kQ4BodyLayers;
}

/// True when a standalone PLE file permits waiving a missing trailing PLE shard (e.g. UD-Q4_K_XL shard 2 of 2).
inline constexpr bool allows_standalone_ple_waiver(bool has_explicit_ple, bool ple_is_standalone,
                                                   bool body_shard_complete) noexcept {
    return has_explicit_ple && ple_is_standalone && body_shard_complete;
}

}  // namespace archi::q4_loader
