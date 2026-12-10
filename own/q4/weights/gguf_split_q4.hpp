// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/q4/weights/gguf_split_q4.hpp - Wave 3b-3 Step 1-b: resolve the shards of a Qwen4-35B-A3B --native model.
//
// Unsloth's UD-Q4_K_XL is `-00001-of-00002.gguf` + `-00002-of-00002.gguf`, with the PLE table inside shard 2.  When a
// standalone PLE GGUF (the engram file) is given with --ple-gguf, shard 2 is not needed IF shard 1 alone holds every
// body-layer expert tensor plus token_embd / output_norm / output.  gguf_split_paths() (own/weights, unmodified) keeps
// its strict contract (a missing shard throws); this header only decides, for the Q4 engine, whether that exception
// may be waived.  Anything short of "standalone PLE explicitly given AND shard 1 complete" keeps the original error.
#pragma once

#include <cstdint>
#include <exception>
#include <string>
#include <vector>

#include "../../weights/gguf_reader_b70.hpp"
#include "q4_loader_policy_q4.hpp"

namespace archi::q4_weights {

/// A GGUF that holds only the PLE table: architecture "strata-ple", or exactly one tensor per_layer_token_embd.weight.
/// An unreadable file is not standalone (it fails with its own message when it loads).
inline bool is_standalone_ple_gguf(const std::string& ple_path) {
    try {
        archi::weights::GgufFile pg(ple_path);
        if (const archi::weights::MetaValue* v = pg.get("general.architecture");
            v && archi::q4_loader::is_standalone_ple_arch(v->s))
            return true;
        return pg.tensors().size() == 1 && pg.find("per_layer_token_embd.weight") != nullptr;
    } catch (const std::exception&) {
        return false;
    }
}

namespace detail {
// `<arch>.<suffix>` for qwen4exp first, then any `*.<suffix>`; nullptr when absent.
inline const archi::weights::MetaValue* find_arch_key(const archi::weights::GgufFile& g, const std::string& suffix) {
    if (const auto* v = g.get("qwen4exp." + suffix)) return v;
    const std::string tail = "." + suffix;
    for (const auto& kv : g.metadata())
        if (kv.first.size() > tail.size() && kv.first.compare(kv.first.size() - tail.size(), tail.size(), tail) == 0)
            return &kv.second;
    return nullptr;
}
}  // namespace detail

/// True when `shard_path` alone is a whole model body: no PLE table, token_embd / output_norm / output present, and
/// blk.0 .. blk.<body_layers-1> each carry ffn_gate_exps / ffn_up_exps / ffn_down_exps (body_layers = block_count -
/// nextn_predict_layers; the MTP layer is not part of it).  On false, `out_reason` names what is missing.
inline bool has_complete_q4_body_layers(const std::string& shard_path, int* out_body_layers = nullptr,
                                        std::string* out_reason = nullptr) {
    auto fail = [&](const std::string& why) {
        if (out_reason) *out_reason = why;
        return false;
    };
    try {
        archi::weights::GgufFile g(shard_path);
        if (g.find("per_layer_token_embd.weight") != nullptr)
            return fail("per_layer_token_embd.weight is in this shard (not a standalone body shard)");
        for (const char* name : {"token_embd.weight", "output.weight"})
            if (g.find(name) == nullptr) return fail(std::string("missing ") + name);
        if (g.find("output_hc_norm.weight") == nullptr && g.find("output_norm.weight") == nullptr)
            return fail("missing output_hc_norm.weight (or output_norm.weight)");
        const auto* bc = detail::find_arch_key(g, "block_count");
        const auto* nx = detail::find_arch_key(g, "nextn_predict_layers");
        const int64_t block_count = bc ? static_cast<int64_t>(bc->u) : 40;
        const int64_t nextn = nx ? static_cast<int64_t>(nx->u) : 0;
        const int64_t body = block_count - nextn;
        if (body <= 0 || body > 4096) return fail("implausible body layer count " + std::to_string(body));
        for (int64_t l = 0; l < body; ++l)
            for (const char* suf : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}) {
                const std::string name = "blk." + std::to_string(l) + "." + suf;
                if (g.find(name) == nullptr) return fail("missing " + name);
            }
        if (out_body_layers) *out_body_layers = static_cast<int>(body);
        return true;
    } catch (const std::exception& e) {
        return fail(e.what());
    }
}

/// Shards of --native for the Q4 engine.  Existing behaviour first: gguf_split_paths() succeeding returns its shards
/// untouched.  Only when it throws (a missing split shard) AND a standalone PLE GGUF was given explicitly (not
/// --no-ple) AND shard 1 alone holds all body layers, shard 1 is used alone (`out_skipped_missing_split`).  Every other
/// case returns false with the original exception text in `out_err`.
inline bool resolve_q4_native_shards(const std::string& native_preset, const std::string& ple_gguf, bool no_ple,
                                     std::vector<std::string>& out_shards, bool& out_ple_is_standalone,
                                     bool& out_skipped_missing_split, int& out_body_layers, std::string& out_err) {
    out_ple_is_standalone = (!no_ple && !ple_gguf.empty()) ? is_standalone_ple_gguf(ple_gguf) : false;
    out_skipped_missing_split = false;
    try {
        out_shards = archi::weights::gguf_split_paths(native_preset);
        return true;
    } catch (const std::exception& e) {
        std::string reason;
        if (!no_ple && !ple_gguf.empty() && out_ple_is_standalone &&
            has_complete_q4_body_layers(native_preset, &out_body_layers, &reason)) {
            out_shards = {native_preset};
            out_skipped_missing_split = true;
            return true;
        }
        out_err = e.what();
        return false;
    }
}

}  // namespace archi::q4_weights
