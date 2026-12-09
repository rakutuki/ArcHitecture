// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/q4/weights/gguf_reader_q4.hpp - Wave 3b (Package B1): the GGUF reader's architecture guard for Qwen4-35B-A3B.
//
// Based on own/weights/gguf_reader_b70.hpp (NOT modified): the reader itself (GgufFile, MetaValue, tensor_payload_bytes,
// ...) is re-used by including it; only the guard differs, so only the guard is defined here, in the same namespace
// (`archi::weights`) under Q4 names - no redefinition when both headers are in one translation unit.
//
// The Q4 GGUF writes block_count = 41 with nextn_predict_layers = 1: the 41st block (blk.40) is the MTP / nextn layer and
// the body has 41 - 1 = 40 layers.  A file that writes the body count directly (block_count = 40) is accepted as well.
// 41 WITHOUT nextn_predict_layers = 1, or any other count, is refused with the numbers in the message.
#pragma once

#include <cstdint>
#include <string>

#include "../../weights/gguf_reader_b70.hpp"

namespace archi::weights {

struct Qwen4ExpGuardQ4 {
    uint32_t block_count = 40;          ///< the body depth (see body_layers_ok): 40, or 41 with nextn_predict_layers 1
    uint32_t nextn_layers = 1;          ///< the MTP layers that may follow the body in block_count
    uint32_t hidden = 2048, experts = 256, experts_used = 8, head_count = 16, head_count_kv = 2;
    // 0 = presence-only for experts / experts_used / head_count_kv (a pruned variant legitimately ships fewer experts).
};

/// block_count / nextn_predict_layers (`nextn` 0 when the key is absent) -> true when the body has `want_body` layers:
/// block_count == want_body (no MTP layer counted), or block_count - nextn == want_body with nextn == want_nextn.
inline bool q4_body_layers_ok(uint64_t block_count, uint64_t nextn, uint32_t want_body, uint32_t want_nextn) {
    if (block_count == want_body) return nextn == 0 || nextn == want_nextn;   // body count written directly
    return nextn == want_nextn && nextn != 0 && block_count >= nextn && block_count - nextn == want_body;
}

inline std::string check_architecture_q4(const GgufFile& g, const Qwen4ExpGuardQ4& want = {}) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != "qwen4exp") return "architecture is '" + arch->s + "', this engine requires 'qwen4exp'";
    const MetaValue* bc = g.get("qwen4exp.block_count");
    if (!bc) return "missing qwen4exp.block_count";
    const MetaValue* nx = g.get("qwen4exp.nextn_predict_layers");
    const uint64_t nextn = nx ? nx->u : 0;
    if (!q4_body_layers_ok(bc->u, nextn, want.block_count, want.nextn_layers))
        return "qwen4exp.block_count = " + std::to_string(bc->u) + " with nextn_predict_layers = " + std::to_string(nextn) +
               ", expected " + std::to_string(want.block_count) + " body layers (block_count " +
               std::to_string(want.block_count) + ", or " + std::to_string(want.block_count + want.nextn_layers) +
               " with nextn_predict_layers " + std::to_string(want.nextn_layers) + ")";
    struct Req {
        const char* key;
        uint64_t want;
    };
    const Req reqs[] = {
        {"qwen4exp.embedding_length", want.hidden},
        {"qwen4exp.expert_count", want.experts},
        {"qwen4exp.expert_used_count", want.experts_used},
        {"qwen4exp.attention.head_count", want.head_count},
        {"qwen4exp.attention.head_count_kv", want.head_count_kv},
    };
    for (const auto& r : reqs) {
        const MetaValue* v = g.get(r.key);
        if (!v) return std::string("missing ") + r.key;
        if (r.want && v->u != r.want)
            return std::string(r.key) + " = " + std::to_string(v->u) + ", expected " + std::to_string(r.want);
    }
    return {};   // empty == ok
}

}  // namespace archi::weights
