// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/q4/weights/model_layout_q4.hpp - Wave 3b (Package B1): the pack's shape checks for the Q4 geometry (Qwen4-35B-A3B).
// Derived from own/weights/model_layout_b70.hpp (NOT modified); same templates and signatures, in namespace
// `archi_own::model_layout_q4` so both can be included together.  The Geometry defaults are the Q4 values:
// n_embd 2048, 40 layers (block_count 41 less 1 nextn / MTP layer; qsa_interval 4 -> 30 GDN + 10 QSA), 32 value heads,
// conv channels 8192, value dim 4096, 16 heads, hc_lr 256, 256 experts, n_ff 512.  `check_all` enforces the 10 QSA / 30 GDN split.
// The weight table checked is the LOGICAL one: a fused blk.L.attn_qkv_gate.weight [2048, 12288] is presented to it as
// attn_qkv [2048, 8192] + attn_gate [2048, 4096] (see own/q4/memory/native_weights_driver_q4.hpp).
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>

namespace archi_own::model_layout_q4 {

/// The model's geometry (docs/semantics.md); every field is a number a kernel depends on.
struct Geometry {
    int64_t n_embd = 2048;
    int64_t n_layers = 40;
    int64_t qsa_interval = 4;
    int64_t ssm_state_size = 128;
    int64_t ssm_k_heads = 16;
    int64_t ssm_v_heads = 32;
    int64_t ssm_d_conv = 4;
    int64_t ssm_conv_channels = 8192;
    int64_t ssm_value_dim = 4096;
    int64_t n_head = 16;
    int64_t n_head_kv = 2;
    int64_t head_dim = 256;
    int64_t idx_q_heads = 4;
    int64_t idx_key_dim = 128;
    int64_t hc = 4;
    int64_t hc_lr = 256;
    int64_t n_expert = 256;
    int64_t n_ff = 512;

    constexpr int64_t hc_dim() const { return hc * n_embd; }
    constexpr int64_t n_qsa_layers() const { return n_layers / qsa_interval; }
    constexpr int64_t n_gdn_layers() const { return n_layers - n_qsa_layers(); }
};

// The Q4 layer split, fixed at compile time: 40 layers, every 4th is QSA.
static_assert(Geometry{}.n_qsa_layers() == 10 && Geometry{}.n_gdn_layers() == 30, "Q4 geometry is 10 QSA + 30 GDN");
static_assert(Geometry{}.hc_dim() == 8192, "Q4 hc_dim is 4 x 2048");

/// The engine's integer codes of the two 1-D forms the checks name (WeightKind::F32 / ::Bf16InF32).
struct KindCodes {
    int f32 = 2;
    int bf16 = 1;
};

inline bool is_qsa_layer(const Geometry& g, int64_t layer) { return layer % g.qsa_interval == g.qsa_interval - 1; }

inline std::string tensor_name(int64_t layer, const char* suffix) { return "blk." + std::to_string(layer) + "." + suffix; }

namespace detail {

struct Want2 {
    const char* suffix;
    int64_t ne0, ne1;
    bool qsa_only, gdn_only;
};
struct Want1 {
    const char* suffix;
    int64_t elements;
    int kind;
    bool qsa_only, gdn_only;
};

inline bool fail(std::string& err, int64_t layer, const char* suffix, const char* what, int64_t got, int64_t want) {
    char buf[512];
    std::snprintf(buf, sizeof buf, "layer %lld: %s %s is %lld, the kernels require %lld", (long long) layer,
                  tensor_name(layer, suffix).c_str(), what, (long long) got, (long long) want);
    err = buf;
    return false;
}

inline bool missing(std::string& err, int64_t layer, const char* suffix) {
    err = "layer " + std::to_string(layer) + ": missing " + tensor_name(layer, suffix);
    return false;
}

template <class Table>
bool check_one(const Table& t, const Geometry& g, const KindCodes& k, int64_t layer, std::string& err) {
    const bool qsa = is_qsa_layer(g, layer);
    auto get = [&](const char* suffix) { return t.find(tensor_name(layer, suffix)); };

    const Want2 want2[] = {
        // gated residual, EVERY layer: `gr_read` takes w_down (hc_lr, hc_dim) and w_up (hc_lr, hc_dim) after its own
        // transpose, so the pack's orientation is [hc_dim, hc_lr] and [hc_lr, hc_dim]
        {"hc_attn_down.weight", g.hc_dim(), g.hc_lr, false, false},
        {"hc_attn_up.weight", g.hc_lr, g.hc_dim(), false, false},
        {"hc_attn_inject.weight", g.hc_dim(), g.hc, false, false},
        {"hc_ffn_down.weight", g.hc_dim(), g.hc_lr, false, false},
        {"hc_ffn_up.weight", g.hc_lr, g.hc_dim(), false, false},
        {"hc_ffn_inject.weight", g.hc_dim(), g.hc, false, false},
        // MoE, EVERY layer
        {"ffn_gate_inp.weight", g.n_embd, g.n_expert, false, false},
        {"ffn_gate_shexp.weight", g.n_embd, g.n_ff, false, false},
        {"ffn_up_shexp.weight", g.n_embd, g.n_ff, false, false},
        {"ffn_down_shexp.weight", g.n_ff, g.n_embd, false, false},
        // GDN only
        {"attn_qkv.weight", g.n_embd, g.ssm_conv_channels, false, true},
        {"attn_gate.weight", g.n_embd, g.ssm_value_dim, false, true},
        {"ssm_out.weight", g.ssm_value_dim, g.n_embd, false, true},
        {"ssm_conv1d.weight", g.ssm_d_conv, g.ssm_conv_channels, false, true},
        {"ssm_alpha.weight", g.n_embd, g.ssm_v_heads, false, true},
        {"ssm_beta.weight", g.n_embd, g.ssm_v_heads, false, true},
        // QSA only
        {"attn_q.weight", g.n_embd, 2 * g.n_head * g.head_dim, true, false},
        {"attn_k.weight", g.n_embd, g.n_head_kv * g.head_dim, true, false},
        {"attn_v.weight", g.n_embd, g.n_head_kv * g.head_dim, true, false},
        {"attn_output.weight", g.n_head * g.head_dim, g.n_embd, true, false},
        // THE INDEXER: `q_proj` is the QUERY count and `k_proj` the KEY width, and they are different numbers
        {"indexer.q_proj.weight", g.n_embd, g.idx_q_heads * g.idx_key_dim, true, false},
        {"indexer.k_proj.weight", g.n_embd, g.idx_key_dim, true, false},
    };
    for (const Want2& w : want2) {
        if (w.qsa_only && !qsa) continue;
        if (w.gdn_only && qsa) continue;
        const auto* r = get(w.suffix);
        if (!r) return missing(err, layer, w.suffix);
        if (r->ne0 != w.ne0) return fail(err, layer, w.suffix, "ne0", r->ne0, w.ne0);
        if (r->ne1 != w.ne1) return fail(err, layer, w.suffix, "ne1", r->ne1, w.ne1);
    }

    // the 1-D set: every one is F32 EXCEPT the shared expert's scalar gate, which is BF16
    const Want1 want1[] = {
        {"hc_attn_norm.weight", g.hc_dim(), k.f32, false, false},
        {"hc_ffn_norm.weight", g.hc_dim(), k.f32, false, false},
        {"ffn_gate_inp_shexp.weight", g.n_embd, k.bf16, false, false},
        {"ssm_a", g.ssm_v_heads, k.f32, false, true},
        {"ssm_dt.bias", g.ssm_v_heads, k.f32, false, true},
        {"ssm_norm.weight", g.ssm_state_size, k.f32, false, true},
        {"attn_q_norm.weight", g.head_dim, k.f32, true, false},
        {"attn_k_norm.weight", g.head_dim, k.f32, true, false},
        {"indexer.q_norm.weight", g.idx_key_dim, k.f32, true, false},
        {"indexer.k_norm.weight", g.idx_key_dim, k.f32, true, false},
    };
    for (const Want1& w : want1) {
        if (w.qsa_only && !qsa) continue;
        if (w.gdn_only && qsa) continue;
        const auto* r = get(w.suffix);
        if (!r) return missing(err, layer, w.suffix);
        if (r->elements != w.elements) return fail(err, layer, w.suffix, "elements", r->elements, w.elements);
        if ((int) r->kind != w.kind) {
            // the byte count makes this a real check and not a label: a consumer reading a 2 B/elem tensor as 4 B/elem
            // walks off its end
            const uint64_t want_bytes = (uint64_t) w.elements * (w.kind == k.bf16 ? 2u : 4u);
            char buf[512];
            std::snprintf(buf, sizeof buf,
                          "layer %lld: %s is engine form %d (%llu B), the kernels read it as form %d (%llu B)",
                          (long long) layer, tensor_name(layer, w.suffix).c_str(), (int) r->kind,
                          (unsigned long long) r->bytes, w.kind, (unsigned long long) want_bytes);
            err = buf;
            return false;
        }
    }
    return true;
}

}  // namespace detail

/// Every shape the kernels depend on, for ONE layer; false and `err` name the first mismatch.
template <class Table>
bool check_layer(const Table& table, const Geometry& g, const KindCodes& k, int64_t layer, std::string& err) {
    if (layer < 0 || layer >= g.n_layers) {
        err = "layer " + std::to_string(layer) + " is outside 0.." + std::to_string(g.n_layers - 1);
        return false;
    }
    return detail::check_one(table, g, k, layer, err);
}

/// `check_layer` over every layer, plus the layer split: the predicate and the pack must agree on 30 GDN / 10 QSA (Q4).
template <class Table>
bool check_all(const Table& table, const Geometry& g, const KindCodes& k, std::string& err) {
    int64_t n_qsa = 0, n_gdn = 0;
    if (g.n_layers == 40 && g.qsa_interval == 4 && (g.n_qsa_layers() != 10 || g.n_gdn_layers() != 30)) {
        err = "Q4 geometry must split 40 layers into 10 QSA / 30 GDN";
        return false;
    }
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (!detail::check_one(table, g, k, l, err)) return false;
        if (is_qsa_layer(g, l)) ++n_qsa;
        else ++n_gdn;
    }
    if (n_qsa != g.n_qsa_layers() || n_gdn != g.n_gdn_layers()) {
        char buf[256];
        std::snprintf(buf, sizeof buf, "layer split is %lld QSA / %lld GDN, the geometry says %lld / %lld",
                      (long long) n_qsa, (long long) n_gdn, (long long) g.n_qsa_layers(), (long long) g.n_gdn_layers());
        err = buf;
        return false;
    }
    return true;
}

/// Fills `g` from a GGUF spec (`Spec` carries the artifact's field names).  Every value the file writes must equal
/// the kernels' default, except `n_expert`, which a pruned variant legitimately lowers; a 0 is "not written".
template <class Spec>
bool geometry_from_spec(const Spec& s, bool arch_is_qwen4exp, Geometry& g, std::string& err) {
    if (!arch_is_qwen4exp) {
        err = "architecture '" + s.arch_name + "': these layers are qwen4exp's";
        return false;
    }
    const Geometry d;   // what the kernels are built for
    int64_t head_kv = 0;   // the full-attention layers' K/V heads: the first layer that is not recurrent
    for (int64_t l = 0; l < (int64_t) s.n_layer; ++l)
        if (!s.recurrent[(size_t) l]) { head_kv = (int64_t) s.n_head_kv[(size_t) l]; break; }
    struct Field {
        const char* key;
        int64_t file, want;
    };
    const Field fields[] = {
        {"embedding_length", s.n_embd, d.n_embd},
        {"block_count (without the MTP layers: 41 - nextn_predict_layers 1)", s.n_layer, d.n_layers},
        {"full_attention_interval", s.full_attention_interval, d.qsa_interval},
        {"ssm.state_size", s.ssm_d_state, d.ssm_state_size},
        {"ssm.group_count", s.ssm_n_group, d.ssm_k_heads},
        {"ssm.time_step_rank", s.ssm_dt_rank, d.ssm_v_heads},
        {"ssm.conv_kernel", s.ssm_d_conv, d.ssm_d_conv},
        {"ssm.inner_size", s.ssm_d_inner, d.ssm_value_dim},
        {"attention.head_count", s.n_head, d.n_head},
        {"attention.head_count_kv", head_kv, d.n_head_kv},
        {"attention.key_length", s.key_length, d.head_dim},
        {"attention.indexer.head_count", s.idx_n_head, d.idx_q_heads},
        {"attention.indexer.key_length", s.idx_key_length, d.idx_key_dim},
        {"hyper_connection.count", s.hc, d.hc},
        {"hyper_connection.low_rank", s.hc_low_rank, d.hc_lr},
        {"expert_feed_forward_length", s.n_ff_exp, d.n_ff},
    };
    for (const Field& f : fields) {
        if (f.file == 0) continue;   // not written: the default stands
        if (f.file != f.want) {
            err = "qwen4exp." + std::string(f.key) + " is " + std::to_string(f.file) + ", the kernels are built for " +
                  std::to_string(f.want);
            return false;
        }
    }
    g = d;
    g.n_expert = (int64_t) s.n_expert;
    return true;
}

}  // namespace archi_own::model_layout_q4
