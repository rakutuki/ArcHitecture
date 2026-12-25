// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/ds4/kernels/dspark_draft_b70.hpp - Phase DS-3 (Gate DS3-0 / Step DS3-3):
//   Pure-MIT self-contained GGUF v3 loader + Xe2 SYCL 3-layer DSpark (`dflash` / BACKBONE_DSV41) drafter.
//
// Verified line-by-line against official MIT ggml-org/llama.cpp (`src/models/dspark.cpp` & `dflash.cpp` & `speculative.cpp`):
//   1. Context KV injection (`inject_context`):
//        * Input: concatenated target_layers=[37,38,39] 4-stream mean hidden states `[n_tok, 3*D]` (`15360d`).
//        * `inp_g = RMSNorm(fc.weight @ feats, enc.output_norm.weight, eps=1e-20)`
//        * For each stage il in 0..n_layer-1:
//            kv = tail_rope_plain(RMSNorm(wkv @ inp_g, attn_kv_a_norm, eps=1e-20), pos, base=10000)
//            store kv into DSpark stage `il`'s SWA ring at `pos % ring_cap`.
//   2. Parallel block draft (`draft_block`, `block_size=5`, `sample_from_anchor=true`):
//        * Block tokens `[anchor_tok, mask_token_id, ..., mask_token_id]` (len `n_block <= 5`) at positions `[pos0..pos0+n_block-1]`.
//        * Shared target `token_embd` -> replicate 4 streams -> 3 stages of Single-Pass mHC (L00 copy-0, 20-iter Sinkhorn,
//          lagged `pre_prev`, L02 FFN `ffn_mix.pre` terminal collapse) + non-causal `block_uniform` SWA-128 Attention
//          (every block query attends to injected past `[max(0, pos0-128)..pos0-1]` + full current block `[pos0..pos0+n_block-1]`)
//          + tail-64d De-RoPE + 8-Group Output LoRA + 128-Expert/Top-3 `MXFP4` MoE (`sqrt(softplus)`) + `Q8_0` Shared Expert.
//        * Note: block KV is NEVER committed into `swa_rings_` (only verified target tokens via `inject_context` commit).
//        * `conf_inp` = UN-NORMED terminal collapsed hidden state (`dspark.cpp:876-877`).
//        * `base_logits = shared_output_weight @ RMSNorm(conf_inp, output_norm, eps=1e-20)`.
//   3. Sequential Markov + Confidence head (`i = 0..n_block-1`, `prev = anchor_tok`):
//        * `w1_prev = markov_w1[prev]` (`256d`, BF16 -> F32)
//        * `conf_i  = sigmoid(dot(conf_proj[5376], [conf_inp[i]; w1_prev]))`
//        * `logits_i = base_logits[i] + markov_w2 @ w1_prev` -> GPU-resident fused Argmax -> `draft_i` -> `prev = draft_i`.
//        * Host truncates at first `i` where `p_min > 0 && conf_i < p_min` (`speculative.cpp:1644`).
//
// Zero `#pragma clang fp contract(off)`, zero `h.depends_on(ev)` (in-order queue), zero external deps.
#pragma once

#include <sycl/sycl.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "kernels/cpu/gguf_cpu_traits_b70.hpp"
#include "mxfp4_b70.hpp"
#include "mhc_sinkhorn_b70.hpp"
#include "csa2_kv_fp4_b70.hpp"
#include "csa2_attn_b70.hpp"
#include "ds4_router_moe_b70.hpp"
#include "../oracle/ds4_math_core.hpp"
#include "../memory/ds4_fast_loader.hpp"
#include "../memory/ds4_tree_spec.hpp"

namespace archi_own::ds4_dspark {

struct DsparkHyperParams {
    uint32_t n_layers = 3u;
    uint32_t block_size = 5u;
    uint32_t d_model = 5120u;
    uint32_t hc_count = 4u;
    uint32_t n_head = 64u;
    uint32_t d_kv = 512u;
    uint32_t q_lora_rank = 1280u;
    uint32_t o_group_count = 8u;
    uint32_t o_lora_rank = 1024u;
    uint32_t swa_window = 128u;
    uint32_t d_ff = 2304u;
    uint32_t n_expert = 128u;
    uint32_t expert_used = 3u;
    uint32_t rope_dim = 64u;
    uint32_t markov_rank = 256u;
    int32_t mask_token_id = 128799;
    float rope_freq_base = 10000.0f;
    float rms_eps = 1e-20f;
    float hc_eps = 1e-6f;
    uint32_t sinkhorn_iters = 20u;
    float expert_weights_scale = 1.5f;
    float swiglu_clamp = 10.0f;
    bool sample_from_anchor = true;
    bool has_confidence_head = true;
    std::vector<uint32_t> target_layers = {37u, 38u, 39u};
};

struct DsparkTensorMeta {
    std::string name;
    std::vector<uint64_t> dims;
    int32_t ggml_type = 0;
    uint64_t offset = 0;
    uint64_t abs_off = 0;
    uint64_t nbytes = 0;
};

struct DsparkGgufMeta {
    DsparkHyperParams hp{};
    uint64_t data_start = 0;
    uint64_t alignment = 32;
    std::vector<DsparkTensorMeta> tensors;
};

inline uint64_t dspark_row_bytes(int32_t ggml_type, uint64_t k) noexcept {
    if (ggml_type == archi_own::ds4_mxfp4::kGgmlTypeMxfp4) {
        return archi_own::ds4_mxfp4::mxfp4_row_bytes((size_t) k);
    }
    return (uint64_t) own::cpu::traits::row_size(ggml_type, (int64_t) k);
}

inline uint64_t dspark_tensor_nbytes(int32_t ggml_type, const std::vector<uint64_t>& dims) noexcept {
    if (dims.empty()) return 0;
    uint64_t rows = 1;
    for (size_t i = 1; i < dims.size(); ++i) rows *= dims[i];
    return rows * dspark_row_bytes(ggml_type, dims[0]);
}

namespace detail_gguf {

template <typename T>
inline bool read_pod(std::ifstream& f, T& v) {
    return (bool) f.read(reinterpret_cast<char*>(&v), sizeof(T));
}

inline bool read_str(std::ifstream& f, std::string& out) {
    uint64_t len = 0;
    if (!read_pod(f, len) || len > (64ull << 20)) return false;
    out.resize((size_t) len);
    if (len > 0 && !f.read(out.data(), (std::streamsize) len)) return false;
    return true;
}

inline bool skip_val(std::ifstream& f, uint32_t vtype) {
    switch (vtype) {
        case 0: case 1: case 7: f.seekg(1, std::ios::cur); return (bool) f;
        case 2: case 3:         f.seekg(2, std::ios::cur); return (bool) f;
        case 4: case 5: case 6: f.seekg(4, std::ios::cur); return (bool) f;
        case 10: case 11: case 12: f.seekg(8, std::ios::cur); return (bool) f;
        case 8: { std::string s; return read_str(f, s); }
        case 9: {
            uint32_t elem_t = 0;
            uint64_t count = 0;
            if (!read_pod(f, elem_t) || !read_pod(f, count)) return false;
            if (elem_t == 8 || elem_t == 9) {
                for (uint64_t i = 0; i < count; ++i) {
                    if (!skip_val(f, elem_t)) return false;
                }
                return true;
            }
            size_t esz = 0;
            if (elem_t == 0 || elem_t == 1 || elem_t == 7) esz = 1;
            else if (elem_t == 2 || elem_t == 3) esz = 2;
            else if (elem_t == 4 || elem_t == 5 || elem_t == 6) esz = 4;
            else if (elem_t == 10 || elem_t == 11 || elem_t == 12) esz = 8;
            else return false;
            f.seekg((std::streamoff) (count * esz), std::ios::cur);
            return (bool) f;
        }
        default: return false;
    }
}

inline bool read_int_val(std::ifstream& f, uint32_t vtype, int64_t& out) {
    switch (vtype) {
        case 0: { uint8_t v;  if (!read_pod(f, v)) return false; out = v; return true; }
        case 1: { int8_t v;   if (!read_pod(f, v)) return false; out = v; return true; }
        case 2: { uint16_t v; if (!read_pod(f, v)) return false; out = v; return true; }
        case 3: { int16_t v;  if (!read_pod(f, v)) return false; out = v; return true; }
        case 4: { uint32_t v; if (!read_pod(f, v)) return false; out = v; return true; }
        case 5: { int32_t v;  if (!read_pod(f, v)) return false; out = v; return true; }
        case 7: { uint8_t v;  if (!read_pod(f, v)) return false; out = v ? 1 : 0; return true; }
        case 10: { uint64_t v; if (!read_pod(f, v)) return false; out = (int64_t) v; return true; }
        case 11: { int64_t v;  if (!read_pod(f, v)) return false; out = v; return true; }
        default: return false;
    }
}

inline bool read_flt_val(std::ifstream& f, uint32_t vtype, double& out) {
    if (vtype == 6) { float v; if (!read_pod(f, v)) return false; out = v; return true; }
    if (vtype == 12) { double v; if (!read_pod(f, v)) return false; out = v; return true; }
    int64_t iv = 0;
    if (read_int_val(f, vtype, iv)) { out = (double) iv; return true; }
    return false;
}

}  // namespace detail_gguf

/// Parse a DSpark (`general.architecture == "dflash"`) GGUF v3 header with zero external dependencies.
inline bool parse_dspark_gguf(const std::string& path, DsparkGgufMeta& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "Dspark: cannot open GGUF: " + path; return false; }

    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!detail_gguf::read_pod(f, magic) || !detail_gguf::read_pod(f, version) ||
        !detail_gguf::read_pod(f, n_tensors) || !detail_gguf::read_pod(f, n_kv)) {
        err = "Dspark: truncated GGUF header";
        return false;
    }
    if (magic != 0x46554747u || version < 2u || version > 3u) {
        err = "Dspark: invalid GGUF magic/version";
        return false;
    }

    out = DsparkGgufMeta{};
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!detail_gguf::read_str(f, key) || !detail_gguf::read_pod(f, vtype)) {
            err = "Dspark: truncated GGUF KV entry";
            return false;
        }
        int64_t iv = 0;
        double dv = 0.0;
        if (key == "general.alignment" && detail_gguf::read_int_val(f, vtype, iv)) {
            if (iv > 0) out.alignment = (uint64_t) iv;
        } else if (key == "dflash.block_count" && detail_gguf::read_int_val(f, vtype, iv)) {
            out.hp.n_layers = (uint32_t) iv;
        } else if (key == "dflash.block_size" && detail_gguf::read_int_val(f, vtype, iv)) {
            out.hp.block_size = (uint32_t) iv;
        } else if (key == "dflash.embedding_length" && detail_gguf::read_int_val(f, vtype, iv)) {
            out.hp.d_model = (uint32_t) iv;
        } else if (key == "dflash.hyper_connection.count" && detail_gguf::read_int_val(f, vtype, iv)) {
            out.hp.hc_count = (uint32_t) iv;
        } else if (key == "dflash.hyper_connection.sinkhorn_iterations" && detail_gguf::read_int_val(f, vtype, iv)) {
            out.hp.sinkhorn_iters = (uint32_t) iv;
        } else if (key == "dflash.hyper_connection.epsilon" && detail_gguf::read_flt_val(f, vtype, dv)) {
            out.hp.hc_eps = (float) dv;
        } else if (key == "dflash.attention.head_count" && detail_gguf::read_int_val(f, vtype, iv)) {
            out.hp.n_head = (uint32_t) iv;
        } else if (key == "dflash.attention.key_length" && detail_gguf::read_int_val(f, vtype, iv)) {
            out.hp.d_kv = (uint32_t) iv;
        } else if (key == "dflash.attention.q_lora_rank" && detail_gguf::read_int_val(f, vtype, iv)) {
            out.hp.q_lora_rank = (uint32_t) iv;
        } else if (key == "dflash.attention.output_group_count" && detail_gguf::read_int_val(f, vtype, iv)) {
            out.hp.o_group_count = (uint32_t) iv;
        } else if (key == "dflash.attention.output_lora_rank" && detail_gguf::read_int_val(f, vtype, iv)) {
            out.hp.o_lora_rank = (uint32_t) iv;
        } else if (key == "dflash.attention.sliding_window" && detail_gguf::read_int_val(f, vtype, iv)) {
            out.hp.swa_window = (uint32_t) iv;
        } else if (key == "dflash.attention.layer_norm_rms_epsilon" && detail_gguf::read_flt_val(f, vtype, dv)) {
            out.hp.rms_eps = (float) dv;
        } else if (key == "dflash.expert_count" && detail_gguf::read_int_val(f, vtype, iv)) {
            out.hp.n_expert = (uint32_t) iv;
        } else if (key == "dflash.expert_used_count" && detail_gguf::read_int_val(f, vtype, iv)) {
            out.hp.expert_used = (uint32_t) iv;
        } else if (key == "dflash.expert_feed_forward_length" && detail_gguf::read_int_val(f, vtype, iv)) {
            out.hp.d_ff = (uint32_t) iv;
        } else if (key == "dflash.expert_weights_scale" && detail_gguf::read_flt_val(f, vtype, dv)) {
            out.hp.expert_weights_scale = (float) dv;
        } else if (key == "dflash.rope.dimension_count" && detail_gguf::read_int_val(f, vtype, iv)) {
            out.hp.rope_dim = (uint32_t) iv;
        } else if (key == "dflash.rope.freq_base" && detail_gguf::read_flt_val(f, vtype, dv)) {
            out.hp.rope_freq_base = (float) dv;
        } else if (key == "dflash.sample_from_anchor" && detail_gguf::read_int_val(f, vtype, iv)) {
            out.hp.sample_from_anchor = (iv != 0);
        } else if (key == "dflash.has_confidence_head" && detail_gguf::read_int_val(f, vtype, iv)) {
            out.hp.has_confidence_head = (iv != 0);
        } else if (key == "tokenizer.ggml.mask_token_id" && detail_gguf::read_int_val(f, vtype, iv)) {
            out.hp.mask_token_id = (int32_t) iv;
        } else if (key == "dflash.target_layers" && vtype == 9u) {
            uint32_t et = 0;
            uint64_t cnt = 0;
            if (!detail_gguf::read_pod(f, et) || !detail_gguf::read_pod(f, cnt)) return false;
            out.hp.target_layers.clear();
            for (uint64_t k = 0; k < cnt; ++k) {
                int64_t lv = 0;
                if (!detail_gguf::read_int_val(f, et, lv)) return false;
                out.hp.target_layers.push_back((uint32_t) lv);
            }
        } else if (key == "dflash.swiglu_clamp_exp" && vtype == 9u) {
            uint32_t et = 0;
            uint64_t cnt = 0;
            if (!detail_gguf::read_pod(f, et) || !detail_gguf::read_pod(f, cnt)) return false;
            for (uint64_t k = 0; k < cnt; ++k) {
                double cv = 10.0;
                if (!detail_gguf::read_flt_val(f, et, cv)) return false;
                if (k == 0) out.hp.swiglu_clamp = (float) cv;
            }
        } else {
            if (!detail_gguf::skip_val(f, vtype)) {
                err = "Dspark: failed skipping KV key " + key;
                return false;
            }
        }
    }

    out.tensors.reserve((size_t) n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        DsparkTensorMeta tm{};
        uint32_t n_dims = 0;
        uint32_t tid = 0;
        if (!detail_gguf::read_str(f, tm.name) || !detail_gguf::read_pod(f, n_dims) || n_dims > 4u) {
            err = "Dspark: invalid tensor header";
            return false;
        }
        tm.dims.resize(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) {
            if (!detail_gguf::read_pod(f, tm.dims[d])) { err = "Dspark: truncated dims"; return false; }
        }
        if (!detail_gguf::read_pod(f, tid) || !detail_gguf::read_pod(f, tm.offset)) {
            err = "Dspark: truncated tensor type/offset";
            return false;
        }
        tm.ggml_type = (int32_t) tid;
        tm.nbytes = dspark_tensor_nbytes(tm.ggml_type, tm.dims);
        if (tm.name == "markov_w1.weight" && !tm.dims.empty()) {
            out.hp.markov_rank = (uint32_t) tm.dims[0];
        }
        out.tensors.push_back(std::move(tm));
    }

    const uint64_t pos = (uint64_t) f.tellg();
    const uint64_t al = (out.alignment > 0) ? out.alignment : 32ull;
    out.data_start = ((pos + al - 1ull) / al) * al;
    for (auto& tm : out.tensors) {
        tm.abs_off = out.data_start + tm.offset;
    }
    return true;
}

namespace detail_dspark_sycl {

/// Extract `markov_w1[prev_tok]` (BF16 or F32) into `out_w1 [R]` AND compute `conf = sigmoid(dot(conf_proj, [conf_inp_i; w1]))`.
struct DsparkMarkovStepPrepKernel {
    const void* markov_w1;      // [vocab, R] in BF16(30) or F32(0)
    const float* conf_inp_i;    // [D] (un-normed collapsed hidden state at slot i)
    const float* conf_proj;     // [D + R] (F32, nullable if no confidence head)
    const int32_t* prev_tok_ptr;// [1] device pointer holding previous token ID
    float* out_w1;              // [R]
    float* out_conf_slot;       // [1] output confidence for slot i
    uint32_t D;
    uint32_t R;
    uint32_t vocab;
    int32_t w1_type;            // 30 = BF16, 0 = F32
    sycl::local_accessor<float, 1> smem;  // [16]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);  // 256
        int32_t tok = prev_tok_ptr[0];
        if (tok < 0 || (uint32_t) tok >= vocab) tok = 0;

        // 1. Decode markov_w1[tok] into out_w1[0..R-1]
        for (uint32_t r = lid; r < R; r += lsz) {
            float v = 0.0f;
            if (w1_type == 30) {
                const uint16_t b = reinterpret_cast<const uint16_t*>(markov_w1)[(size_t) tok * R + r];
                v = sycl::bit_cast<float>((uint32_t) b << 16);
            } else {
                v = reinterpret_cast<const float*>(markov_w1)[(size_t) tok * R + r];
            }
            out_w1[r] = v;
        }
        sycl::group_barrier(it.get_group());

        // 2. Confidence head: sigmoid(dot(conf_proj, [conf_inp_i; out_w1]))
        if (conf_proj == nullptr) {
            if (lid == 0u) out_conf_slot[0] = 1.0f;
            return;
        }
        float part = 0.0f;
        for (uint32_t d = lid; d < D; d += lsz) {
            part = sycl::fma(conf_inp_i[d], conf_proj[d], part);
        }
        for (uint32_t r = lid; r < R; r += lsz) {
            part = sycl::fma(out_w1[r], conf_proj[D + r], part);
        }
        auto sg = it.get_sub_group();
        part = sycl::reduce_over_group(sg, part, sycl::plus<float>());
        if (sg.get_local_linear_id() == 0u) smem[sg.get_group_linear_id()] = part;
        sycl::group_barrier(it.get_group());
        if (lid == 0u) {
            float tot = 0.0f;
            for (uint32_t s = 0; s < lsz / 16u; ++s) tot += smem[s];
            out_conf_slot[0] = 1.0f / (1.0f + sycl::exp(-tot));
        }
    }
};

/// Fused Markov bias + base_logits addition + block-wise Argmax (Stage 1: vocab -> n_groups partials).
/// Optionally writes full biased logits into `debug_logits` when non-null (for Gate DS3-0 exact math verification).
struct DsparkMarkovBiasArgmaxStage1Kernel {
    const void* markov_w2;      // [vocab, R] in BF16(30) or F32(0)
    const float* w1_prev;       // [R]
    const float* base_logits_i; // [vocab]
    float* debug_logits_i;      // nullable [vocab]
    float* part_vals;           // [n_groups]
    int32_t* part_ids;          // [n_groups]
    uint32_t vocab;
    uint32_t R;
    int32_t w2_type;            // 30 = BF16, 0 = F32
    sycl::local_accessor<float, 1> sm_v;    // [16]
    sycl::local_accessor<int32_t, 1> sm_id; // [16]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();      // 0..15
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();     // 0..15
        const uint32_t gid = (uint32_t) it.get_group(0);
        const uint32_t n_groups = (uint32_t) it.get_group_range(0);
        const uint32_t total_sgs = n_groups * 16u;
        const uint32_t global_sg = gid * 16u + sg_id;

        float best_v = -1e38f;
        int32_t best_id = 0;

        for (uint32_t v = global_sg; v < vocab; v += total_sgs) {
            float acc = 0.0f;
            if (w2_type == 30) {
                const uint16_t* row = reinterpret_cast<const uint16_t*>(markov_w2) + (size_t) v * R;
                for (uint32_t r = lane; r < R; r += 16u) {
                    const float w = sycl::bit_cast<float>((uint32_t) row[r] << 16);
                    acc = sycl::fma(w, w1_prev[r], acc);
                }
            } else {
                const float* row = reinterpret_cast<const float*>(markov_w2) + (size_t) v * R;
                for (uint32_t r = lane; r < R; r += 16u) {
                    acc = sycl::fma(row[r], w1_prev[r], acc);
                }
            }
            const float bias = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0u) {
                const float logit = base_logits_i[v] + bias;
                if (debug_logits_i != nullptr) debug_logits_i[v] = logit;
                if (logit > best_v || (logit == best_v && (int32_t) v < best_id)) {
                    best_v = logit;
                    best_id = (int32_t) v;
                }
            }
        }

        if (lane == 0u) {
            sm_v[sg_id] = best_v;
            sm_id[sg_id] = best_id;
        }
        sycl::group_barrier(it.get_group());
        if (sg_id == 0u && lane == 0u) {
            float gv = -1e38f;
            int32_t gid_best = 0;
            for (uint32_t s = 0; s < 16u; ++s) {
                if (sm_v[s] > gv || (sm_v[s] == gv && sm_id[s] < gid_best)) {
                    gv = sm_v[s];
                    gid_best = sm_id[s];
                }
            }
            part_vals[gid] = gv;
            part_ids[gid] = gid_best;
        }
    }
};

/// Stage 2 Argmax reduction (single WG over `n_groups` partials -> writes `out_tok_slot` AND updates `prev_tok_ptr`).
struct DsparkMarkovArgmaxStage2Kernel {
    const float* part_vals;
    const int32_t* part_ids;
    int32_t* out_tok_slot;
    int32_t* prev_tok_ptr;
    uint32_t n_groups;

    void operator()(sycl::nd_item<1> it) const {
        if (it.get_local_id(0) != 0u) return;
        float best_v = -1e38f;
        int32_t best_id = 0;
        for (uint32_t i = 0; i < n_groups; ++i) {
            const float v = part_vals[i];
            const int32_t id = part_ids[i];
            if (v > best_v || (v == best_v && id < best_id)) {
                best_v = v;
                best_id = id;
            }
        }
        out_tok_slot[0] = best_id;
        prev_tok_ptr[0] = best_id;
    }
};

/// Phase XT-7B: Fused Markov bias + base_logits + block-wise Top-2 reduction (Stage 1: vocab -> n_groups x 2 partials).
/// Reuses existing `dev_arg_vals_[0..2*n_groups-1]` and `dev_arg_ids_[0..2*n_groups-1]` (n_groups <= 128 -> 0 B extra VRAM!).
/// Zero `#pragma clang fp contract(off)`, deterministic lowest-ID tie-break matching Stage 1 Argmax bit-for-bit.
struct DsparkMarkovBiasTop2Stage1Kernel {
    const void* markov_w2;      // [vocab, R] in BF16(30) or F32(0)
    const float* w1_prev;       // [R]
    const float* base_logits_i; // [vocab]
    float* part_vals;           // [2 * n_groups]: [0..n_groups-1]=best1, [n_groups..2*n_groups-1]=best2
    int32_t* part_ids;          // [2 * n_groups]
    uint32_t vocab;
    uint32_t R;
    int32_t w2_type;            // 30 = BF16, 0 = F32
    sycl::local_accessor<float, 1> sm_v1;    // [16]
    sycl::local_accessor<int32_t, 1> sm_id1; // [16]
    sycl::local_accessor<float, 1> sm_v2;    // [16]
    sycl::local_accessor<int32_t, 1> sm_id2; // [16]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();      // 0..15
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();     // 0..15
        const uint32_t gid = (uint32_t) it.get_group(0);
        const uint32_t n_groups = (uint32_t) it.get_group_range(0);
        const uint32_t total_sgs = n_groups * 16u;
        const uint32_t global_sg = gid * 16u + sg_id;

        float b1_v = -1e38f;
        int32_t b1_id = 0;
        float b2_v = -1e38f;
        int32_t b2_id = 0;

        for (uint32_t v = global_sg; v < vocab; v += total_sgs) {
            float acc = 0.0f;
            if (w2_type == 30) {
                const uint16_t* row = reinterpret_cast<const uint16_t*>(markov_w2) + (size_t) v * R;
                for (uint32_t r = lane; r < R; r += 16u) {
                    const float w = sycl::bit_cast<float>((uint32_t) row[r] << 16);
                    acc = sycl::fma(w, w1_prev[r], acc);
                }
            } else {
                const float* row = reinterpret_cast<const float*>(markov_w2) + (size_t) v * R;
                for (uint32_t r = lane; r < R; r += 16u) {
                    acc = sycl::fma(row[r], w1_prev[r], acc);
                }
            }
            const float bias = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0u) {
                const float logit = base_logits_i[v] + bias;
                const int32_t vid = (int32_t) v;
                if (logit > b1_v || (logit == b1_v && vid < b1_id)) {
                    b2_v = b1_v;
                    b2_id = b1_id;
                    b1_v = logit;
                    b1_id = vid;
                } else if (logit > b2_v || (logit == b2_v && vid < b2_id)) {
                    b2_v = logit;
                    b2_id = vid;
                }
            }
        }

        if (lane == 0u) {
            sm_v1[sg_id] = b1_v;
            sm_id1[sg_id] = b1_id;
            sm_v2[sg_id] = b2_v;
            sm_id2[sg_id] = b2_id;
        }
        sycl::group_barrier(it.get_group());
        if (sg_id == 0u && lane == 0u) {
            float g1_v = -1e38f, g2_v = -1e38f;
            int32_t g1_id = 0, g2_id = 0;
            auto push_cand = [&](float v, int32_t id) {
                if (v <= -1e37f) return;
                if (v > g1_v || (v == g1_v && id < g1_id)) {
                    if (g1_v > -1e37f && g1_id != id) { g2_v = g1_v; g2_id = g1_id; }
                    g1_v = v; g1_id = id;
                } else if (id != g1_id && (v > g2_v || (v == g2_v && id < g2_id))) {
                    g2_v = v; g2_id = id;
                }
            };
            for (uint32_t s = 0u; s < 16u; ++s) {
                push_cand(sm_v1[s], sm_id1[s]);
                push_cand(sm_v2[s], sm_id2[s]);
            }
            part_vals[gid] = g1_v;
            part_ids[gid] = g1_id;
            part_vals[n_groups + gid] = g2_v;
            part_ids[n_groups + gid] = g2_id;
        }
    }
};

/// Phase XT-7B: Stage 2 Top-2 reduction (single WG over `n_groups` Top-2 partials -> writes `out_ids[0..1]`, `out_vals[0..1]`).
struct DsparkMarkovTop2Stage2Kernel {
    const float* part_vals;  // [2 * n_groups]
    const int32_t* part_ids; // [2 * n_groups]
    int32_t* out_ids;        // [2]
    float* out_vals;         // [2]
    int32_t* prev_tok_ptr;   // [1] updated to best1_id
    uint32_t n_groups;

    void operator()(sycl::nd_item<1> it) const {
        if (it.get_local_id(0) != 0u) return;
        float g1_v = -1e38f, g2_v = -1e38f;
        int32_t g1_id = 0, g2_id = 0;
        auto push_cand = [&](float v, int32_t id) {
            if (v <= -1e37f) return;
            if (v > g1_v || (v == g1_v && id < g1_id)) {
                if (g1_v > -1e37f && g1_id != id) { g2_v = g1_v; g2_id = g1_id; }
                g1_v = v; g1_id = id;
            } else if (id != g1_id && (v > g2_v || (v == g2_v && id < g2_id))) {
                g2_v = v; g2_id = id;
            }
        };
        for (uint32_t i = 0u; i < n_groups; ++i) {
            push_cand(part_vals[i], part_ids[i]);
            push_cand(part_vals[n_groups + i], part_ids[n_groups + i]);
        }
        out_ids[0] = g1_id;
        out_ids[1] = g2_id;
        out_vals[0] = g1_v;
        out_vals[1] = g2_v;
        prev_tok_ptr[0] = g1_id;
    }
};

/// Phase XT-6 Track 2: GPU-side router Top-K grouping into ascending-expert-ID `Ds4ExpertTaskDesc` array.
/// Eliminates all 3 per-layer host D2H syncs (`q_->wait()`) in DSpark 3-layer backbone (zero FP math -> ContractionOff == 0).
struct DsparkBuildPackedTasksKernel {
    const int32_t* router_ids;  // [n_block, K]
    const float* router_wts;    // [n_block, K]
    const uint8_t* exp_base;    // packed_exps_[il].ptr
    size_t exp_stride;
    archi_own::ds4_sycl::Ds4ExpertTaskDesc* out_tasks;  // [max_tasks]
    uint32_t n_block;
    uint32_t K;
    uint32_t max_tasks;

    void operator()(sycl::nd_item<1> it) const {
        if (it.get_local_id(0) != 0u) return;
        int32_t u_exp[16];
        uint32_t u_nt[16];
        int32_t u_tids[16][8];
        float u_twts[16][8];
        uint32_t n_grp = 0u;

        for (uint32_t i = 0; i < n_block; ++i) {
            for (uint32_t k = 0; k < K; ++k) {
                const int32_t e = router_ids[(size_t) i * K + k];
                const float w = router_wts[(size_t) i * K + k];
                uint32_t found = n_grp;
                for (uint32_t g = 0; g < n_grp; ++g) {
                    if (u_exp[g] == e) { found = g; break; }
                }
                if (found == n_grp) {
                    if (n_grp >= max_tasks || n_grp >= 16u) continue;
                    u_exp[n_grp] = e;
                    u_nt[n_grp] = 0u;
                    ++n_grp;
                }
                const uint32_t c = u_nt[found];
                if (c < 8u) {
                    u_tids[found][c] = (int32_t) i;
                    u_twts[found][c] = w;
                    u_nt[found] = c + 1u;
                }
            }
        }

        // Deterministic ascending expert-ID sort (exact parity with host std::sort).
        uint32_t ord[16];
        for (uint32_t g = 0; g < n_grp; ++g) ord[g] = g;
        for (uint32_t i = 1; i < n_grp; ++i) {
            const uint32_t key = ord[i];
            const int32_t key_e = u_exp[key];
            uint32_t j = i;
            while (j > 0u && u_exp[ord[j - 1u]] > key_e) {
                ord[j] = ord[j - 1u];
                --j;
            }
            ord[j] = key;
        }

        uint32_t hit_cursor = 0u;
        for (uint32_t oi = 0; oi < n_grp; ++oi) {
            const uint32_t g = ord[oi];
            archi_own::ds4_sycl::Ds4ExpertTaskDesc td{};
            td.blob = exp_base + (size_t) u_exp[g] * exp_stride;
            td.nt = u_nt[g];
            td.out_slot_base = hit_cursor;
            for (uint32_t c = 0; c < td.nt; ++c) {
                td.tids[c] = u_tids[g][c];
                td.twts[c] = u_twts[g][c];
                td.slot_k[c] = 0u;
            }
            hit_cursor += td.nt;
            out_tasks[oi] = td;
        }
        for (uint32_t oi = n_grp; oi < max_tasks; ++oi) {
            out_tasks[oi].nt = 0u;
            out_tasks[oi].out_slot_base = 0u;
            out_tasks[oi].blob = nullptr;
        }
    }
};

}  // namespace detail_dspark_sycl

/// Phase XT-10A: Placement tier for DSpark 3-layer Routed Experts (`packed_exps_`, ~3.55 GiB in IQ2_XXS).
enum class DsparkExpertsTier : uint8_t {
    Auto = 0u,  // Host Pinned USM on discrete GPUs with offloaded target experts (B70 32 GB), VRAM otherwise
    Vram = 1u,  // Legacy: keep DSpark routed experts in device VRAM
    Host = 2u,  // Zero-VRAM-Steal: place DSpark routed experts in 64B-aligned Pinned Host USM
};

inline DsparkExpertsTier parse_dspark_experts_tier(std::string_view s) noexcept {
    if (s == "vram" || s == "VRAM" || s == "device" || s == "1") return DsparkExpertsTier::Vram;
    if (s == "host" || s == "HOST" || s == "pin" || s == "pinned" || s == "2") return DsparkExpertsTier::Host;
    return DsparkExpertsTier::Auto;
}

inline const char* dspark_experts_tier_name(DsparkExpertsTier t) noexcept {
    switch (t) {
        case DsparkExpertsTier::Vram: return "vram";
        case DsparkExpertsTier::Host: return "host";
        case DsparkExpertsTier::Auto:
        default: return "auto";
    }
}

/// Xe2 SYCL 3-layer DSpark (`dflash` / BACKBONE_DSV41) drafter.
class DsparkSyclDrafter {
public:
    struct DevTensor {
        uint8_t* ptr = nullptr;
        int32_t ggml_type = 0;
        uint64_t nbytes = 0;
        std::vector<uint64_t> dims;
    };

    ~DsparkSyclDrafter() { close(); }

    bool open(sycl::queue* q, const std::string& gguf_path,
              const uint8_t* shared_tok_embd_host, int32_t tok_embd_type, size_t tok_embd_row_bytes,
              const uint8_t* shared_output_dev, int32_t output_type, size_t output_row_bytes,
              uint32_t vocab_size, std::string& err, bool use_fastload = true,
              bool experts_in_host = false, bool host_dma_staging = false) {
        close();
        q_ = q;
        tok_embd_host_ = shared_tok_embd_host;
        tok_embd_type_ = tok_embd_type;
        tok_embd_row_bytes_ = tok_embd_row_bytes;
        output_dev_ = shared_output_dev;
        output_type_ = output_type;
        output_row_bytes_ = output_row_bytes;
        vocab_size_ = vocab_size;
        experts_in_host_ = experts_in_host;
        host_dma_staging_ = experts_in_host && host_dma_staging;

        if (!parse_dspark_gguf(gguf_path, meta_, err)) return false;
        hp_ = meta_.hp;

        if (!load_weights_vram(gguf_path, use_fastload, err)) { close(); return false; }
        if (!alloc_scratch(err)) { close(); return false; }
#if ARCHI_DS4_HAS_SYCL_GRAPH
        dspark_graph_ok_ = !host_dma_staging_;
#else
        dspark_graph_ok_ = false;
#endif
        dspark_step_seq_ = 0u;
        open_ = true;
        return true;
    }

    void close() {
        if (q_) {
            q_->wait();
#if ARCHI_DS4_HAS_SYCL_GRAPH
            for (auto& g : dspark_graphs_) g.reset();
#endif
            auto fr = [&](auto*& p) { if (p) { sycl::free(p, *q_); p = nullptr; } };
            for (auto& r : swa_rings_) r.free(*q_);
            swa_rings_.clear();
            for (uint8_t* s : weight_slabs_) sycl::free(s, *q_);
            weight_slabs_.clear();
            for (uint8_t* hs : host_weight_slabs_) sycl::free(hs, *q_);
            host_weight_slabs_.clear();
            fr(dev_exp_host_stage_);
            packed_exps_.clear();
            tensors_.clear();
            fr(dev_inv_freq_);
            fr(dev_inj_g_);
            fr(dev_inj_kv_);
            fr(dev_H_);
            fr(dev_pre_prev_);
            fr(dev_mix_pre_);
            fr(dev_mix_post_);
            fr(dev_mix_comb_);
            fr(dev_x_in_);
            fr(dev_h_norm_);
            fr(dev_sub_out_);
            fr(dev_qkv_tmp_);
            dspark_q81_scratch_.free(*q_);
            fr(dev_qa_norm_);
            fr(dev_swa_chunk_);
            fr(dev_q_buf_);
            fr(dev_o_buf_);
            fr(dev_oa_buf_);
            fr(dev_grp_in_);
            fr(dev_grp_out_);
            fr(dev_router_logits_);
            fr(dev_router_ids_);
            fr(dev_router_wts_);
            fr(dev_exp_x_);
            fr(dev_exp_gate_);
            fr(dev_exp_up_);
            fr(dev_exp_out_);
            fr(dev_exp_tok_ids_);
            fr(dev_exp_tok_wts_);
            fr(dev_exp_tasks_);
            fr(h_pin_exp_tasks_);
            fr(dev_batched_act_);
            fr(dev_batched_out_);
            fr(dev_conf_inp_);
            fr(dev_base_logits_);
            fr(dev_w1_prev_);
            fr(dev_prev_tok_);
            fr(dev_draft_toks_);
            fr(dev_confs_);
            fr(dev_arg_vals_);
            fr(dev_arg_ids_);
            fr(dev_debug_logits_);
            fr(d_dspark_ctrl_);
            fr(h_pin_dspark_ctrl_);
            fr(h_pin_draft_logits_);
            fr(h_pin_H_);
            fr(h_pin_pre_);
            fr(h_pin_prev_tok_);
            fr(h_pin_toks_);
            fr(h_pin_confs_);
            fr(h_pin_rids_);
            fr(h_pin_rwts_);
            layer_ptrs_.clear();
            t_fc_ = t_enc_norm_ = t_output_norm_ = t_mw1_ = t_mw2_ = t_conf_proj_ = nullptr;
        }
        vram_bytes_ = 0;
        host_pinned_bytes_ = 0;
        experts_in_host_ = false;
        host_dma_staging_ = false;
        dspark_graph_ok_ = false;
        dspark_step_seq_ = 0u;
        open_ = false;
        q_ = nullptr;
    }

    bool is_open() const noexcept { return open_; }
    const DsparkHyperParams& hparams() const noexcept { return hp_; }
    uint64_t vram_bytes() const noexcept { return vram_bytes_; }
    uint64_t host_pinned_bytes() const noexcept { return host_pinned_bytes_; }
    bool experts_in_host() const noexcept { return open_ && experts_in_host_; }
    bool host_dma_staging() const noexcept { return open_ && host_dma_staging_; }
    void invalidate_graphs() noexcept {
#if ARCHI_DS4_HAS_SYCL_GRAPH
        for (auto& g : dspark_graphs_) g.reset();
#endif
    }
    void set_graph_enabled(bool enabled) noexcept {
        if (dspark_graph_enabled_ != enabled) {
            dspark_graph_enabled_ = enabled;
            invalidate_graphs();
        }
    }
    void set_xmx_enabled(bool enabled) noexcept {
        if (dspark_xmx_enabled_ != enabled) {
            dspark_xmx_enabled_ = enabled;
            invalidate_graphs();
        }
    }
    void set_moe_opt_enabled(bool enabled) noexcept {
        if (dspark_moe_opt_enabled_ != enabled) {
            dspark_moe_opt_enabled_ = enabled;
            invalidate_graphs();
        }
    }
    void set_dense_opt_enabled(bool enabled) noexcept {
        if (dspark_dense_opt_enabled_ != enabled) {
            dspark_dense_opt_enabled_ = enabled;
            invalidate_graphs();
        }
    }
    bool graph_enabled() const noexcept { return dspark_graph_enabled_; }
    bool graph_active() const noexcept { return open_ && dspark_graph_enabled_ && dspark_graph_ok_; }
    bool xmx_enabled() const noexcept { return dspark_xmx_enabled_; }
    bool moe_opt_enabled() const noexcept { return dspark_moe_opt_enabled_; }
    bool dense_opt_enabled() const noexcept { return dspark_dense_opt_enabled_; }

    void set_verify_dp4a_enabled(bool enabled) {
        if (dspark_verify_dp4a_enabled_ != enabled) {
            dspark_verify_dp4a_enabled_ = enabled;
            invalidate_graphs();
        }
    }
    bool verify_dp4a_enabled() const noexcept { return dspark_verify_dp4a_enabled_; }
    void set_verify_fp32_sg16_enabled(bool enabled) noexcept {
        if (dspark_verify_fp32_sg16_enabled_ != enabled) {
            dspark_verify_fp32_sg16_enabled_ = enabled;
            invalidate_graphs();
        }
    }
    bool verify_fp32_sg16_enabled() const noexcept { return dspark_verify_fp32_sg16_enabled_; }

    void reset() {
        if (!open_) return;
        for (auto& r : swa_rings_) {
            q_->memset(r.data, 0, (size_t) r.cap * hp_.d_kv * sizeof(float));
        }
        q_->wait();
    }

    /// Snapshot all DSpark 3-layer SWA ring buffers to host RAM (~1.5 MiB) for Turn Checkpoint restore.
    bool save_swa_rings(std::vector<float>& dst) const {
        dst.clear();
        if (!open_ || !q_ || swa_rings_.empty()) return false;
        size_t total = 0u;
        for (const auto& r : swa_rings_) total += (size_t) r.cap * hp_.d_kv;
        dst.resize(total);
        size_t off = 0u;
        for (const auto& r : swa_rings_) {
            const size_t n = (size_t) r.cap * hp_.d_kv;
            q_->memcpy(dst.data() + off, r.data, n * sizeof(float));
            off += n;
        }
        q_->wait();
        return true;
    }

    /// Restore all DSpark 3-layer SWA ring buffers from a Turn Checkpoint host snapshot.
    bool restore_swa_rings(const std::vector<float>& src) {
        if (!open_ || !q_ || swa_rings_.empty()) return false;
        size_t total = 0u;
        for (const auto& r : swa_rings_) total += (size_t) r.cap * hp_.d_kv;
        if (src.size() != total) return false;
        size_t off = 0u;
        for (auto& r : swa_rings_) {
            const size_t n = (size_t) r.cap * hp_.d_kv;
            q_->memcpy(r.data, src.data() + off, n * sizeof(float));
            off += n;
        }
        q_->wait();
        return true;
    }

    /// Inject verified target features `dev_feats [n_tok, n_target_layers * D]` at positions `[pos0 .. pos0 + n_tok - 1]`.
    bool inject_context(const float* dev_feats, int32_t pos0, uint32_t n_tok, std::string& err) {
        using namespace archi_own::ds4_sycl;
        if (!open_ || n_tok == 0u) return true;
        const uint32_t D = hp_.d_model;
        const uint32_t enc_in = (uint32_t) hp_.target_layers.size() * D;
        const DevTensor* fc = find_t("fc.weight");
        const DevTensor* enc_norm = find_t("enc.output_norm.weight");
        if (!fc || !enc_norm) { err = "Dspark: missing fc.weight or enc.output_norm.weight"; return false; }

        // Only the last `swa_window` positions can ever be visible to future draft blocks; chunk by `inj_cap_`.
        uint32_t start = 0u;
        if (n_tok > hp_.swa_window) start = n_tok - hp_.swa_window;

        for (uint32_t off = start; off < n_tok; off += inj_cap_) {
            const uint32_t nc = (std::min)(inj_cap_, n_tok - off);
            const int32_t p0 = pos0 + (int32_t) off;
            const float* src = dev_feats + (size_t) off * enc_in;
            const size_t fc_rb = (size_t) dspark_row_bytes(fc->ggml_type, enc_in);
            launch_ds4_matmul(*q_, fc->ptr, fc_rb, fc->ggml_type, src, dev_inj_g_, nc, D, enc_in,
                              enc_in, D, false, &dspark_q81_scratch_, false, dspark_xmx_enabled_,
                              dspark_dense_opt_enabled_, dspark_verify_dp4a_enabled_);
            launch_rms_norm_rows(*q_, dev_inj_g_, reinterpret_cast<const float*>(enc_norm->ptr),
                                 dev_inj_g_, nc, D, hp_.rms_eps);
            for (uint32_t il = 0; il < hp_.n_layers; ++il) {
                const std::string pfx = "blk." + std::to_string(il) + ".";
                const DevTensor* wkv = find_t(pfx + "attn_kv.weight");
                const DevTensor* kvn = find_t(pfx + "attn_kv_a_norm.weight");
                if (!wkv || !kvn) { err = "Dspark: missing wkv/kv_norm at L" + std::to_string(il); return false; }
                const size_t kv_rb = (size_t) dspark_row_bytes(wkv->ggml_type, D);
                launch_ds4_matmul(*q_, wkv->ptr, kv_rb, wkv->ggml_type, dev_inj_g_, dev_inj_kv_,
                                  nc, hp_.d_kv, D, D, hp_.d_kv, false, &dspark_q81_scratch_, false,
                                  dspark_xmx_enabled_, dspark_dense_opt_enabled_, dspark_verify_dp4a_enabled_);
                launch_rms_norm_rows(*q_, dev_inj_kv_, reinterpret_cast<const float*>(kvn->ptr),
                                     dev_inj_kv_, nc, hp_.d_kv, hp_.rms_eps);
                launch_tail_rope(*q_, dev_inj_kv_, dev_inv_freq_, nc, 1u, hp_.d_kv, hp_.rope_dim, p0, 1, false);
                launch_swa_ring_commit(*q_, dev_inj_kv_, swa_rings_[il], nc, p0);
            }
        }
        return true;
    }

    /// Phase XT-1: Stochastic DSpark draft generation for lossless temperature > 0 Speculative Rejection Sampling.
    /// Runs the exact same 3-layer backbone + LM head as `draft_block`, then at each Markov chain step `i`:
    ///   1. Computes Markov-biased draft logits [vocab_size_] on GPU (zero new SPIR-V kernels, ContractionOff == 0).
    ///   2. Copies confidence + logits to pinned host buffer and invokes `sample_step(step_idx, logits_ptr, vocab_size)`
    ///      to compute q_j(.), draw draft token x_j ~ q_j, and store q_j for rejection verification.
    ///   3. Feeds sampled x_j back into `dev_prev_tok_` so the next Markov step conditions on x_j.
    template <class SampleStepFn>
    bool draft_block_stochastic(int32_t anchor_tok, int32_t pos0, uint32_t n_block, float p_min,
                                SampleStepFn&& sample_step,
                                std::vector<int32_t>& out_draft_toks, std::vector<float>& out_confs,
                                std::string& err, float p_min_decay = 1.0f) {
        using namespace archi_own::ds4_sycl;
        out_draft_toks.clear();
        out_confs.clear();
        if (!open_ || n_block == 0u) return true;
        if (n_block > hp_.block_size) n_block = hp_.block_size;

        if (!run_dspark_backbone(anchor_tok, pos0, n_block, err)) return false;

        const uint32_t D = hp_.d_model;
        const DevTensor* mw1 = t_mw1_ ? t_mw1_ : find_t("markov_w1.weight");
        const DevTensor* mw2 = t_mw2_ ? t_mw2_ : find_t("markov_w2.weight");
        const DevTensor* cp = t_conf_proj_ ? t_conf_proj_ : find_t("conf_proj.weight");
        if (!mw1 || !mw2) { err = "Dspark: missing markov_w1/w2"; return false; }
        const float* cp_ptr = (hp_.has_confidence_head && cp) ? reinterpret_cast<const float*>(cp->ptr) : nullptr;
        const uint32_t R = hp_.markov_rank;
        const uint32_t i_beg = hp_.sample_from_anchor ? 0u : 1u;

        if (dev_debug_logits_ == nullptr) {
            dev_debug_logits_ = sycl::malloc_device<float>((size_t) hp_.block_size * vocab_size_, *q_);
            if (!dev_debug_logits_) { err = "Dspark: VRAM OOM for stochastic draft logits"; return false; }
        }
        if (h_pin_draft_logits_ == nullptr) {
            h_pin_draft_logits_ = sycl::malloc_host<float>(vocab_size_, *q_);
            if (!h_pin_draft_logits_) { err = "Dspark: Pinned USM OOM for stochastic draft logits"; return false; }
        }

        const uint32_t n_groups = (std::min<uint32_t>)(kArgmaxGroups, (vocab_size_ + 15u) / 16u);
        for (uint32_t i = i_beg; i < n_block; ++i) {
            q_->submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> smem(16, h);
                h.parallel_for(sycl::nd_range<1>(256, 256),
                               detail_dspark_sycl::DsparkMarkovStepPrepKernel{
                                   mw1->ptr, dev_conf_inp_ + (size_t) i * D, cp_ptr,
                                   dev_prev_tok_, dev_w1_prev_, dev_confs_ + i,
                                   D, R, vocab_size_, mw1->ggml_type, smem});
            });

            // Phase XT-7A: Early confidence check (4 B D2H only) before Stage1 logits & 517 KB D2H copy.
            // Eliminates wasted 517 KB PCIe D2H and Stage1 GEMV on truncated Markov steps (100% lossless).
            const float thr_i = (p_min > 0.0f)
                                    ? (p_min * (p_min_decay == 1.0f ? 1.0f : std::pow(p_min_decay, (float) (i - i_beg))))
                                    : 0.0f;
            float conf_i = 1.0f;
            if (p_min > 0.0f) {
                q_->memcpy(h_pin_confs_, dev_confs_ + i, sizeof(float));
                q_->wait();
                conf_i = h_pin_confs_[0];
                if (conf_i < thr_i) break;
            }

            float* step_logits_dev = dev_debug_logits_ + (size_t) i * vocab_size_;
            q_->submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> sm_v(16, h);
                sycl::local_accessor<int32_t, 1> sm_id(16, h);
                h.parallel_for(sycl::nd_range<1>((size_t) n_groups * 256u, 256),
                               detail_dspark_sycl::DsparkMarkovBiasArgmaxStage1Kernel{
                                   mw2->ptr, dev_w1_prev_, dev_base_logits_ + (size_t) i * vocab_size_,
                                   step_logits_dev, dev_arg_vals_, dev_arg_ids_, vocab_size_, R, mw2->ggml_type,
                                   sm_v, sm_id});
            });

            if (p_min <= 0.0f) {
                q_->memcpy(h_pin_confs_, dev_confs_ + i, sizeof(float));
            }
            q_->memcpy(h_pin_draft_logits_, step_logits_dev, (size_t) vocab_size_ * sizeof(float));
            q_->wait();
            if (p_min <= 0.0f) {
                conf_i = h_pin_confs_[0];
            }

            const int32_t sampled_tok = sample_step((uint32_t) (i - i_beg), h_pin_draft_logits_, vocab_size_);
            out_draft_toks.push_back(sampled_tok);
            out_confs.push_back(conf_i);

            if (i + 1u < n_block) {
                h_pin_prev_tok_[0] = sampled_tok;
                q_->memcpy(dev_prev_tok_, h_pin_prev_tok_, sizeof(int32_t));
            }
        }
        return true;
    }

    /// Generate up to `n_block` (<= block_size = 5) draft tokens from `anchor_tok` at position `pos0`.
    /// Truncates at first slot i where `p_min > 0.0f && conf < p_min * p_min_decay^(i - i_beg)` (decay 1.0 = legacy).
    bool draft_block(int32_t anchor_tok, int32_t pos0, uint32_t n_block, float p_min,
                     std::vector<int32_t>& out_draft_toks, std::vector<float>& out_confs,
                     std::string& err, std::vector<float>* debug_logits_out = nullptr, float p_min_decay = 1.0f) {
        using namespace archi_own::ds4_sycl;
        out_draft_toks.clear();
        out_confs.clear();
        if (!open_ || n_block == 0u) return true;
        if (n_block > hp_.block_size) n_block = hp_.block_size;

        if (!run_dspark_backbone(anchor_tok, pos0, n_block, err)) return false;
        const uint32_t D = hp_.d_model;

        // 4. Sequential Markov + Confidence chain on GPU (single D2H sync at end: 40 B total!).
        {
            const DevTensor* mw1 = t_mw1_ ? t_mw1_ : find_t("markov_w1.weight");
            const DevTensor* mw2 = t_mw2_ ? t_mw2_ : find_t("markov_w2.weight");
            const DevTensor* cp = t_conf_proj_ ? t_conf_proj_ : find_t("conf_proj.weight");
            if (!mw1 || !mw2) { err = "Dspark: missing markov_w1/w2"; return false; }
            const float* cp_ptr = (hp_.has_confidence_head && cp) ? reinterpret_cast<const float*>(cp->ptr) : nullptr;
            const uint32_t R = hp_.markov_rank;
            const uint32_t i_beg = hp_.sample_from_anchor ? 0u : 1u;

            if (debug_logits_out != nullptr && dev_debug_logits_ == nullptr) {
                dev_debug_logits_ = sycl::malloc_device<float>((size_t) hp_.block_size * vocab_size_, *q_);
            }

            const uint32_t n_groups = (std::min<uint32_t>)(kArgmaxGroups, (vocab_size_ + 15u) / 16u);
            for (uint32_t i = i_beg; i < n_block; ++i) {
                q_->submit([&](sycl::handler& h) {
                    sycl::local_accessor<float, 1> smem(16, h);
                    h.parallel_for(sycl::nd_range<1>(256, 256),
                                   detail_dspark_sycl::DsparkMarkovStepPrepKernel{
                                       mw1->ptr, dev_conf_inp_ + (size_t) i * D, cp_ptr,
                                       dev_prev_tok_, dev_w1_prev_, dev_confs_ + i,
                                       D, R, vocab_size_, mw1->ggml_type, smem});
                });
                float* dbg_i = (debug_logits_out != nullptr && dev_debug_logits_ != nullptr)
                                   ? (dev_debug_logits_ + (size_t) i * vocab_size_)
                                   : nullptr;
                q_->submit([&](sycl::handler& h) {
                    sycl::local_accessor<float, 1> sm_v(16, h);
                    sycl::local_accessor<int32_t, 1> sm_id(16, h);
                    h.parallel_for(sycl::nd_range<1>((size_t) n_groups * 256u, 256),
                                   detail_dspark_sycl::DsparkMarkovBiasArgmaxStage1Kernel{
                                       mw2->ptr, dev_w1_prev_, dev_base_logits_ + (size_t) i * vocab_size_,
                                       dbg_i, dev_arg_vals_, dev_arg_ids_, vocab_size_, R, mw2->ggml_type,
                                       sm_v, sm_id});
                });
                q_->submit([&](sycl::handler& h) {
                    h.parallel_for(sycl::nd_range<1>(16, 16),
                                   detail_dspark_sycl::DsparkMarkovArgmaxStage2Kernel{
                                       dev_arg_vals_, dev_arg_ids_, dev_draft_toks_ + i, dev_prev_tok_, n_groups});
                });
            }

            q_->memcpy(h_pin_toks_, dev_draft_toks_, n_block * sizeof(int32_t));
            q_->memcpy(h_pin_confs_, dev_confs_, n_block * sizeof(float));
            if (debug_logits_out != nullptr && dev_debug_logits_ != nullptr) {
                debug_logits_out->resize((size_t) n_block * vocab_size_);
                q_->memcpy(debug_logits_out->data(), dev_debug_logits_, (size_t) n_block * vocab_size_ * sizeof(float));
            }
            q_->wait();

            for (uint32_t i = i_beg; i < n_block; ++i) {
                const float thr_i = (p_min > 0.0f)
                                        ? (p_min * (p_min_decay == 1.0f ? 1.0f : std::pow(p_min_decay, (float) (i - i_beg))))
                                        : 0.0f;
                if (p_min > 0.0f && h_pin_confs_[i] < thr_i) break;
                out_draft_toks.push_back(h_pin_toks_[i]);
                out_confs.push_back(h_pin_confs_[i]);
            }
        }
        return true;
    }

    /// Phase XT-11B: Extract compact offline calibration features for a single draft slot after backbone+draft.
    /// Zero overhead when unused (only called when `--dump-dspark-calib` is active).
    /// Copies `conf_inp[slot_idx]` (D floats -> BF16) and top-32 `base_logits[slot_idx]` (guaranteed to include
    /// both `teacher_tok` and `draft_tok`).
    bool extract_calib_slot(uint32_t slot_idx, int32_t teacher_tok, int32_t draft_tok,
                            std::vector<uint16_t>& out_conf_bf16,
                            int32_t out_ids[32], float out_logits[32]) {
        if (!open_ || !q_ || !dev_conf_inp_ || !dev_base_logits_) return false;
        if (slot_idx >= hp_.block_size || vocab_size_ == 0u) return false;
        const uint32_t D = hp_.d_model;
        if (h_pin_draft_logits_ == nullptr) {
            h_pin_draft_logits_ = sycl::malloc_host<float>(vocab_size_, *q_);
            if (!h_pin_draft_logits_) return false;
        }
        std::vector<float> conf_f32(D, 0.0f);
        q_->memcpy(conf_f32.data(), dev_conf_inp_ + (size_t) slot_idx * D, (size_t) D * sizeof(float));
        q_->memcpy(h_pin_draft_logits_, dev_base_logits_ + (size_t) slot_idx * vocab_size_,
                   (size_t) vocab_size_ * sizeof(float));
        q_->wait();

        // Round-to-nearest-even FP32 -> BF16
        out_conf_bf16.resize(D);
        for (uint32_t d = 0u; d < D; ++d) {
            uint32_t u = 0u;
            std::memcpy(&u, &conf_f32[d], 4);
            const uint32_t lsb = (u >> 16) & 1u;
            u += 0x7FFFu + lsb;
            out_conf_bf16[d] = (uint16_t) (u >> 16);
        }

        // Extract top-32 base_logits entries in O(V) with a tiny sorted buffer of size 32.
        constexpr int kTopK = 32;
        float top_v[kTopK];
        int32_t top_i[kTopK];
        for (int k = 0; k < kTopK; ++k) {
            top_v[k] = -1e38f;
            top_i[k] = 0;
        }
        float min_v = -1e38f;
        for (uint32_t v = 0u; v < vocab_size_; ++v) {
            const float lv = h_pin_draft_logits_[v];
            if (lv > min_v) {
                int pos = kTopK - 1;
                while (pos > 0 && lv > top_v[pos - 1]) {
                    top_v[pos] = top_v[pos - 1];
                    top_i[pos] = top_i[pos - 1];
                    --pos;
                }
                top_v[pos] = lv;
                top_i[pos] = (int32_t) v;
                min_v = top_v[kTopK - 1];
            }
        }

        auto ensure_present = [&](int32_t tok, int fallback_slot) {
            if (tok < 0 || (uint32_t) tok >= vocab_size_) return;
            for (int k = 0; k < kTopK; ++k) {
                if (top_i[k] == tok) return;
            }
            top_i[fallback_slot] = tok;
            top_v[fallback_slot] = h_pin_draft_logits_[tok];
        };
        ensure_present(teacher_tok, kTopK - 1);
        ensure_present(draft_tok, (top_i[kTopK - 1] == teacher_tok) ? (kTopK - 2) : (kTopK - 1));

        for (int k = 0; k < kTopK; ++k) {
            out_ids[k] = top_i[k];
            out_logits[k] = top_v[k];
        }
        return true;
    }

    /// Output of Adaptive Hybrid Chain/Tree drafting (W <= 6, topological order `parent[w] < w`).
    struct DsparkTreeDraftResult {
        uint32_t W = 1u;  // Total window nodes including anchor_tok at index 0 (1..6)
        int32_t win_toks[8]{};
        float node_confs[8]{};
        archi_own::ds4_tree::Ds4TreeMeta meta{};
        archi_own::ds4_tree::Ds4TreeTopology topology = archi_own::ds4_tree::Ds4TreeTopology::T0_Linear;
    };

    /// Phase XT-7B (Greedy T=0, zero 517 KB D2H): Adaptive Hybrid Chain/Tree drafting reusing ONE DSpark backbone pass.
    /// Dynamically selects T0 (linear depth<=5), T1 (root 2-way branch 2+2+1), or T2 (depth-1 2-way branch 1+2+2)
    /// strictly inside `W <= 1 + max_drafts <= 6`, with 0 B extra VRAM and GPU-side Top-2 extraction (20 B D2H/node).
    bool draft_tree(int32_t anchor_tok, int32_t pos0, uint32_t max_drafts, float p_min, float p_min_decay,
                    archi_own::ds4_tree::Ds4TreeMode mode, const archi_own::ds4_tree::Ds4TreeThresholds& thr,
                    DsparkTreeDraftResult& out, std::string& err) {
        using namespace archi_own::ds4_sycl;
        using namespace archi_own::ds4_tree;
        out = DsparkTreeDraftResult{};
        out.W = 1u;
        out.win_toks[0] = anchor_tok;
        out.node_confs[0] = 1.0f;
        out.meta = make_linear_tree_meta(1u);
        out.topology = Ds4TreeTopology::T0_Linear;
        if (!open_ || max_drafts == 0u) return true;

        const uint32_t max_budget = (std::min)(max_drafts, kMaxVerifyWindow - 1u);
        const uint32_t budget = (std::min)(max_budget, hp_.block_size);
        if (budget == 0u || hp_.block_size == 0u) return true;

        // If mode==Off or budget < 2, run the exact legacy single-D2H linear fast path.
        if (mode == Ds4TreeMode::Off || budget < 2u || !hp_.sample_from_anchor) {
            std::vector<int32_t> dtoks;
            std::vector<float> dconfs;
            if (!draft_block(anchor_tok, pos0, budget, p_min, dtoks, dconfs, err, nullptr, p_min_decay)) return false;
            out.W = 1u + (uint32_t) dtoks.size();
            for (uint32_t j = 0u; j < (uint32_t) dtoks.size(); ++j) {
                out.win_toks[1u + j] = dtoks[j];
                out.node_confs[1u + j] = dconfs[j];
            }
            out.meta = make_linear_tree_meta(out.W);
            out.topology = Ds4TreeTopology::T0_Linear;
            return true;
        }

        const uint32_t n_block = budget;
        if (!run_dspark_backbone(anchor_tok, pos0, n_block, err)) return false;

        const uint32_t D = hp_.d_model;
        const DevTensor* mw1 = t_mw1_ ? t_mw1_ : find_t("markov_w1.weight");
        const DevTensor* mw2 = t_mw2_ ? t_mw2_ : find_t("markov_w2.weight");
        const DevTensor* cp = t_conf_proj_ ? t_conf_proj_ : find_t("conf_proj.weight");
        if (!mw1 || !mw2) { err = "Dspark: missing markov_w1/w2"; return false; }
        const float* cp_ptr = (hp_.has_confidence_head && cp) ? reinterpret_cast<const float*>(cp->ptr) : nullptr;
        const uint32_t R = hp_.markov_rank;
        const uint32_t n_groups_top2 = (std::min<uint32_t>)(kTop2Groups, (vocab_size_ + 15u) / 16u);

        auto eval_conf = [&](uint32_t slot_s, int32_t prev_tok) -> float {
            h_pin_prev_tok_[0] = prev_tok;
            q_->memcpy(dev_prev_tok_, h_pin_prev_tok_, sizeof(int32_t));
            q_->submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> smem(16, h);
                h.parallel_for(sycl::nd_range<1>(256, 256),
                               detail_dspark_sycl::DsparkMarkovStepPrepKernel{
                                   mw1->ptr, dev_conf_inp_ + (size_t) slot_s * D, cp_ptr,
                                   dev_prev_tok_, dev_w1_prev_, dev_confs_,
                                   D, R, vocab_size_, mw1->ggml_type, smem});
            });
            q_->memcpy(h_pin_confs_, dev_confs_, sizeof(float));
            q_->wait();
            return h_pin_confs_[0];
        };

        struct Top2Out { int32_t id1 = 0, id2 = 0; float v1 = 0.0f, v2 = -1e30f, p2 = 0.0f; };
        auto eval_top2 = [&](uint32_t slot_s) -> Top2Out {
            q_->submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> sm_v1(16, h);
                sycl::local_accessor<int32_t, 1> sm_id1(16, h);
                sycl::local_accessor<float, 1> sm_v2(16, h);
                sycl::local_accessor<int32_t, 1> sm_id2(16, h);
                h.parallel_for(sycl::nd_range<1>((size_t) n_groups_top2 * 256u, 256),
                               detail_dspark_sycl::DsparkMarkovBiasTop2Stage1Kernel{
                                   mw2->ptr, dev_w1_prev_, dev_base_logits_ + (size_t) slot_s * vocab_size_,
                                   dev_arg_vals_, dev_arg_ids_, vocab_size_, R, mw2->ggml_type,
                                   sm_v1, sm_id1, sm_v2, sm_id2});
            });
            q_->submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(16, 16),
                               detail_dspark_sycl::DsparkMarkovTop2Stage2Kernel{
                                   dev_arg_vals_, dev_arg_ids_, dev_draft_toks_, dev_confs_ + 1u,
                                   dev_prev_tok_, n_groups_top2});
            });
            q_->memcpy(h_pin_toks_, dev_draft_toks_, 2u * sizeof(int32_t));
            q_->memcpy(h_pin_confs_ + 1u, dev_confs_ + 1u, 2u * sizeof(float));
            q_->wait();
            Top2Out r{};
            r.id1 = h_pin_toks_[0];
            r.id2 = h_pin_toks_[1];
            r.v1 = h_pin_confs_[1];
            r.v2 = h_pin_confs_[2];
            const float gap = (std::max)(0.0f, (std::min)(40.0f, r.v1 - r.v2));
            r.p2 = (r.id2 != r.id1 && r.v2 > -1e30f) ? (1.0f / (1.0f + std::exp(gap))) : 0.0f;
            return r;
        };

        int8_t parents[8] = {-1, 0, 1, 2, 3, 4, 5, 6};
        uint32_t W = 1u;
        const uint32_t max_W = 1u + max_budget;
        auto push_node = [&](int8_t parent, int32_t tok, float conf) -> uint32_t {
            const uint32_t idx = W++;
            parents[idx] = parent;
            out.meta.parent[idx] = parent;
            out.win_toks[idx] = tok;
            out.node_confs[idx] = conf;
            return idx;
        };
        auto pmin_at = [&](uint32_t depth_idx) -> float {
            if (p_min <= 0.0f) return 0.0f;
            return p_min * (p_min_decay == 1.0f ? 1.0f : std::pow(p_min_decay, (float) depth_idx));
        };

        // ---- Slot 0 (root children from anchor_tok) ----
        // Lean-ROI Unconditional Expected Gain Pruning:
        //   Each added MoE verify node costs ~18-24 ms vs ~71 ms/tok -> break-even expected gain ~0.26-0.28 tok/node.
        //   Track `e_gain[w]` = unconditional expected acceptance probability of node w (`e_gain[child] = e_gain[parent]*conf`).
        const float conf0 = eval_conf(0u, anchor_tok);
        const bool force = (mode == Ds4TreeMode::ForceTree);
        if (!force && p_min > 0.0f && conf0 < thr.conf_branch_lo) {
            out.W = 1u;
            out.meta = make_linear_tree_meta(1u);
            out.topology = Ds4TreeTopology::T0_Linear;
            return true;
        }
        const Top2Out r0 = eval_top2(0u);
        const float e_b1_0 = (1.0f - conf0) * r0.p2;
        const bool want_t1 = force || (conf0 < thr.conf_linear_hi) || (r0.p2 >= thr.top2_trigger_prob);
        const bool spawn_b1 = want_t1 && (max_W >= 3u) && (r0.id2 != r0.id1) &&
                              (force || (r0.p2 >= thr.p_branch_min && e_b1_0 >= thr.p_branch_min * 0.65f));

        if (spawn_b1) {
            // ---- T1: Lean-ROI Root Branch (prunes sub-breakeven grandchildren) ----
            const uint32_t n1 = push_node(0, r0.id1, conf0);
            const uint32_t n2 = push_node(0, r0.id2, conf0);
            const float e_n1 = conf0;
            const float e_n2 = e_b1_0;
            uint32_t n3 = 0u;
            uint32_t n4 = 0u;
            uint32_t n5 = 0u;
            float e_n3 = 0.0f;
            float e_n4 = 0.0f;
            float e_n5 = 0.0f;
            if (W < max_W && 1u < n_block && (force || e_n1 >= thr.p_extend_min)) {
                const float c_a2 = eval_conf(1u, r0.id1);
                if (force || (e_n1 * c_a2) >= thr.p_extend_min) {
                    const Top2Out r1a = eval_top2(1u);
                    n3 = push_node((int8_t) n1, r1a.id1, c_a2);
                    e_n3 = e_n1 * c_a2;
                }
            }
            if (W < max_W && 1u < n_block && (force || e_n2 >= thr.p_extend_min)) {
                const float c_b2 = eval_conf(1u, r0.id2);
                if (force || (e_n2 * c_b2) >= thr.p_extend_min) {
                    const Top2Out r1b = eval_top2(1u);
                    n4 = push_node((int8_t) n2, r1b.id1, c_b2);
                    e_n4 = e_n2 * c_b2;
                }
            }
            if (W < max_W && n3 > 0u && 2u < n_block && (force || e_n3 >= thr.p_extend_min)) {
                const float c_a3 = eval_conf(2u, out.win_toks[n3]);
                if (force || (e_n3 * c_a3) >= thr.p_extend_min) {
                    const Top2Out r2a = eval_top2(2u);
                    n5 = push_node((int8_t) n3, r2a.id1, c_a3);
                    e_n5 = e_n3 * c_a3;
                }
            }
            // Phase XT-9C Gear 3 (M=7..8): extend secondary & depth-3 leaves when unconditional gain clears ROI.
            if (W < max_W && n4 > 0u && 2u < n_block && (force || e_n4 >= thr.p_extend_min)) {
                const float c_b3 = eval_conf(2u, out.win_toks[n4]);
                if (force || (e_n4 * c_b3) >= thr.p_extend_min) {
                    const Top2Out r2b = eval_top2(2u);
                    (void) push_node((int8_t) n4, r2b.id1, c_b3);
                }
            }
            if (W < max_W && n5 > 0u && 3u < n_block && (force || e_n5 >= thr.p_extend_min)) {
                const float c_a4 = eval_conf(3u, out.win_toks[n5]);
                if (force || (e_n5 * c_a4) >= thr.p_extend_min) {
                    const Top2Out r3a = eval_top2(3u);
                    (void) push_node((int8_t) n5, r3a.id1, c_a4);
                }
            }
            out.W = W;
            out.topology = Ds4TreeTopology::T1_RootBranch;
            (void) build_tree_meta_from_parents(parents, W, out.meta, /*force_tree_flag=*/true);
            return true;
        }

        // Root did not branch: if Auto with p_min > 0 and conf0 < p_min (weak top2 so T1 declined), stop cleanly.
        if (!force && p_min > 0.0f && conf0 < pmin_at(0u)) {
            out.W = 1u;
            out.meta = make_linear_tree_meta(1u);
            out.topology = Ds4TreeTopology::T0_Linear;
            return true;
        }
        const uint32_t n1 = push_node(0, r0.id1, conf0);
        const float e_n1 = conf0;

        // ---- Slot 1 (children of n1 -> T2 vs T0 decision) ----
        if (W < max_W && 1u < n_block) {
            const float conf1 = eval_conf(1u, r0.id1);
            if (!force && p_min > 0.0f && conf1 < thr.conf_branch_lo) {
                out.W = W;
                out.topology = Ds4TreeTopology::T0_Linear;
                (void) build_tree_meta_from_parents(parents, W, out.meta, force);
                return true;
            }
            const Top2Out r1 = eval_top2(1u);
            const float e_b2 = e_n1 * (1.0f - conf1) * r1.p2;
            const bool want_t2 = force || (conf1 < thr.conf_depth1_hi) || (r1.p2 >= thr.top2_trigger_prob);
            const bool spawn_b2 = want_t2 && (W + 2u <= max_W) && (r1.id2 != r1.id1) &&
                                  (force || (r1.p2 >= thr.p_branch_min && e_b2 >= thr.p_branch_min * 0.65f));
            if (spawn_b2) {
                // ---- T2: Lean-ROI Depth-1 Branch ----
                const uint32_t n2 = push_node((int8_t) n1, r1.id1, conf1);
                const uint32_t n3 = push_node((int8_t) n1, r1.id2, conf1);
                const float e_n2 = e_n1 * conf1;
                const float e_n3 = e_b2;
                uint32_t n4 = 0u;
                uint32_t n5 = 0u;
                float e_n4 = 0.0f;
                float e_n5 = 0.0f;
                if (W < max_W && 2u < n_block && (force || e_n2 >= thr.p_extend_min)) {
                    const float c_a3 = eval_conf(2u, r1.id1);
                    if (force || (e_n2 * c_a3) >= thr.p_extend_min) {
                        const Top2Out r2a = eval_top2(2u);
                        n4 = push_node((int8_t) n2, r2a.id1, c_a3);
                        e_n4 = e_n2 * c_a3;
                    }
                }
                if (W < max_W && 2u < n_block && (force || e_n3 >= thr.p_extend_min)) {
                    const float c_b3 = eval_conf(2u, r1.id2);
                    if (force || (e_n3 * c_b3) >= thr.p_extend_min) {
                        const Top2Out r2b = eval_top2(2u);
                        n5 = push_node((int8_t) n3, r2b.id1, c_b3);
                        e_n5 = e_n3 * c_b3;
                    }
                }
                // Phase XT-9C Gear 3 (M=7..8): extend depth-3 leaves on T2 branches when ROI holds.
                if (W < max_W && n4 > 0u && 3u < n_block && (force || e_n4 >= thr.p_extend_min)) {
                    const float c_a4 = eval_conf(3u, out.win_toks[n4]);
                    if (force || (e_n4 * c_a4) >= thr.p_extend_min) {
                        const Top2Out r3a = eval_top2(3u);
                        (void) push_node((int8_t) n4, r3a.id1, c_a4);
                    }
                }
                if (W < max_W && n5 > 0u && 3u < n_block && (force || e_n5 >= thr.p_extend_min)) {
                    const float c_b4 = eval_conf(3u, out.win_toks[n5]);
                    if (force || (e_n5 * c_b4) >= thr.p_extend_min) {
                        const Top2Out r3b = eval_top2(3u);
                        (void) push_node((int8_t) n5, r3b.id1, c_b4);
                    }
                }
                out.W = W;
                out.topology = Ds4TreeTopology::T2_Depth1Branch;
                (void) build_tree_meta_from_parents(parents, W, out.meta, /*force_tree_flag=*/true);
                return true;
            }

            // ---- T0: Linear Chain fast path ----
            if (!force && p_min > 0.0f && conf1 < pmin_at(1u)) {
                out.W = W;
                out.topology = Ds4TreeTopology::T0_Linear;
                (void) build_tree_meta_from_parents(parents, W, out.meta, force);
                return true;
            }
            uint32_t prev_node = push_node((int8_t) n1, r1.id1, conf1);
            for (uint32_t s = 2u; s < n_block && W < max_W; ++s) {
                const float cs = eval_conf(s, out.win_toks[prev_node]);
                if (!force && p_min > 0.0f && cs < pmin_at(s)) break;
                const Top2Out rs = eval_top2(s);
                prev_node = push_node((int8_t) prev_node, rs.id1, cs);
            }
        }

        out.W = W;
        out.topology = Ds4TreeTopology::T0_Linear;
        (void) build_tree_meta_from_parents(parents, W, out.meta, force);
        return true;
    }

    /// Phase XT-7B (Stochastic T>0 or modifier-aware Greedy): Adaptive Hybrid Chain/Tree drafting.
    /// Callback signature:
    ///   `sample_node_fn(uint32_t parent_idx, uint32_t slot_s, const float* raw_logits, uint32_t vocab,
    ///                   bool allow_branch, float top2_trigger_prob, float p_branch_min, bool force_branch,
    ///                   float conf_cur, float conf_linear_hi,
    ///                   int32_t& out_tok1, bool& out_spawn_2, int32_t& out_tok2,
    ///                   int32_t& out_alt_tok, double& out_alt_prob)`
    /// Never issues Stage1 GEMV or 517 KB D2H on confidence-truncated branches (early 4 B `conf` break preserved!).
    template <class SampleNodeFn>
    bool draft_tree_stochastic(int32_t anchor_tok, int32_t pos0, uint32_t max_drafts, float p_min, float p_min_decay,
                               archi_own::ds4_tree::Ds4TreeMode mode,
                               const archi_own::ds4_tree::Ds4TreeThresholds& thr,
                               SampleNodeFn&& sample_node_fn,
                               DsparkTreeDraftResult& out, std::string& err) {
        using namespace archi_own::ds4_sycl;
        using namespace archi_own::ds4_tree;
        out = DsparkTreeDraftResult{};
        out.W = 1u;
        out.win_toks[0] = anchor_tok;
        out.node_confs[0] = 1.0f;
        out.meta = make_linear_tree_meta(1u);
        out.topology = Ds4TreeTopology::T0_Linear;
        if (!open_ || max_drafts == 0u) return true;

        const uint32_t max_budget = (std::min)(max_drafts, kMaxVerifyWindow - 1u);
        const uint32_t budget = (std::min)(max_budget, hp_.block_size);
        if (budget == 0u || hp_.block_size == 0u) return true;

        const uint32_t n_block = budget;
        if (!run_dspark_backbone(anchor_tok, pos0, n_block, err)) return false;

        const uint32_t D = hp_.d_model;
        const DevTensor* mw1 = t_mw1_ ? t_mw1_ : find_t("markov_w1.weight");
        const DevTensor* mw2 = t_mw2_ ? t_mw2_ : find_t("markov_w2.weight");
        const DevTensor* cp = t_conf_proj_ ? t_conf_proj_ : find_t("conf_proj.weight");
        if (!mw1 || !mw2) { err = "Dspark: missing markov_w1/w2"; return false; }
        const float* cp_ptr = (hp_.has_confidence_head && cp) ? reinterpret_cast<const float*>(cp->ptr) : nullptr;
        const uint32_t R = hp_.markov_rank;

        if (dev_debug_logits_ == nullptr) {
            dev_debug_logits_ = sycl::malloc_device<float>((size_t) hp_.block_size * vocab_size_, *q_);
            if (!dev_debug_logits_) { err = "Dspark: VRAM OOM for stochastic tree logits"; return false; }
        }
        if (h_pin_draft_logits_ == nullptr) {
            h_pin_draft_logits_ = sycl::malloc_host<float>(vocab_size_, *q_);
            if (!h_pin_draft_logits_) { err = "Dspark: Pinned USM OOM for stochastic tree logits"; return false; }
        }
        const uint32_t n_groups = (std::min<uint32_t>)(kArgmaxGroups, (vocab_size_ + 15u) / 16u);

        auto eval_conf = [&](uint32_t slot_s, int32_t prev_tok) -> float {
            h_pin_prev_tok_[0] = prev_tok;
            q_->memcpy(dev_prev_tok_, h_pin_prev_tok_, sizeof(int32_t));
            q_->submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> smem(16, h);
                h.parallel_for(sycl::nd_range<1>(256, 256),
                               detail_dspark_sycl::DsparkMarkovStepPrepKernel{
                                   mw1->ptr, dev_conf_inp_ + (size_t) slot_s * D, cp_ptr,
                                   dev_prev_tok_, dev_w1_prev_, dev_confs_,
                                   D, R, vocab_size_, mw1->ggml_type, smem});
            });
            q_->memcpy(h_pin_confs_, dev_confs_, sizeof(float));
            q_->wait();
            return h_pin_confs_[0];
        };

        auto fetch_logits = [&](uint32_t slot_s) -> const float* {
            float* step_logits_dev = dev_debug_logits_;  // reuse slot 0 (0 extra VRAM)
            q_->submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> sm_v(16, h);
                sycl::local_accessor<int32_t, 1> sm_id(16, h);
                h.parallel_for(sycl::nd_range<1>((size_t) n_groups * 256u, 256),
                               detail_dspark_sycl::DsparkMarkovBiasArgmaxStage1Kernel{
                                   mw2->ptr, dev_w1_prev_, dev_base_logits_ + (size_t) slot_s * vocab_size_,
                                   step_logits_dev, dev_arg_vals_, dev_arg_ids_, vocab_size_, R, mw2->ggml_type,
                                   sm_v, sm_id});
            });
            q_->memcpy(h_pin_draft_logits_, step_logits_dev, (size_t) vocab_size_ * sizeof(float));
            q_->wait();
            return h_pin_draft_logits_;
        };

        int8_t parents[8] = {-1, 0, 1, 2, 3, 4, 5, 6};
        uint32_t W = 1u;
        const uint32_t max_W = 1u + max_budget;
        auto push_node = [&](int8_t parent, int32_t tok, float conf) -> uint32_t {
            const uint32_t idx = W++;
            parents[idx] = parent;
            out.meta.parent[idx] = parent;
            out.win_toks[idx] = tok;
            out.node_confs[idx] = conf;
            return idx;
        };
        auto pmin_at = [&](uint32_t depth_idx) -> float {
            if (p_min <= 0.0f) return 0.0f;
            return p_min * (p_min_decay == 1.0f ? 1.0f : std::pow(p_min_decay, (float) depth_idx));
        };

        const bool force = (mode == Ds4TreeMode::ForceTree);
        const bool tree_allowed = (mode != Ds4TreeMode::Off && budget >= 2u && hp_.sample_from_anchor);

        // ---- Slot 0 (root) ----
        const float conf0 = eval_conf(0u, anchor_tok);
        if (!force && p_min > 0.0f) {
            const float stop_lo = tree_allowed ? thr.conf_branch_lo : pmin_at(0u);
            if (conf0 < stop_lo) {
                out.W = 1u;
                out.meta = make_linear_tree_meta(1u);
                out.topology = Ds4TreeTopology::T0_Linear;
                return true;
            }
        }

        const float* lg0 = fetch_logits(0u);
        int32_t a1 = 0, b1 = 0;
        bool spawn_b1 = false;
        const bool can_branch_0 = tree_allowed && (max_W >= 3u);
        sample_node_fn(0u, 0u, lg0, vocab_size_, can_branch_0, thr.top2_trigger_prob, thr.p_branch_min, force,
                       conf0, thr.conf_linear_hi, /*next_node_idx=*/W, a1, spawn_b1, b1);

        if (spawn_b1) {
            // ---- T1: Lean-ROI Root Branch (prunes sub-breakeven grandchildren -> 0 wasted 517KB D2H!) ----
            const uint32_t n1 = push_node(0, a1, conf0);
            const uint32_t n2 = push_node(0, b1, conf0);
            const float e_n1 = conf0;
            const float e_n2 = (std::max)(thr.p_branch_min, (1.0f - conf0) * 0.5f);
            uint32_t n3 = 0u;
            float e_n3 = 0.0f;
            if (W < max_W && 1u < n_block && (force || e_n1 >= thr.p_extend_min)) {
                const float c_a2 = eval_conf(1u, a1);
                if (force || (e_n1 * c_a2) >= thr.p_extend_min) {
                    const float* lg1a = fetch_logits(1u);
                    int32_t a2 = 0, unused2 = 0;
                    bool unused_sp = false;
                    sample_node_fn(n1, 1u, lg1a, vocab_size_, false, 1.0f, 1.0f, false,
                                   c_a2, 1.0f, W, a2, unused_sp, unused2);
                    n3 = push_node((int8_t) n1, a2, c_a2);
                    e_n3 = e_n1 * c_a2;
                }
            }
            if (W < max_W && 1u < n_block && (force || e_n2 >= thr.p_extend_min)) {
                const float c_b2 = eval_conf(1u, b1);
                if (force || (e_n2 * c_b2) >= thr.p_extend_min) {
                    const float* lg1b = fetch_logits(1u);
                    int32_t b2 = 0, unused2 = 0;
                    bool unused_sp = false;
                    sample_node_fn(n2, 1u, lg1b, vocab_size_, false, 1.0f, 1.0f, false,
                                   c_b2, 1.0f, W, b2, unused_sp, unused2);
                    (void) push_node((int8_t) n2, b2, c_b2);
                }
            }
            if (W < max_W && n3 > 0u && 2u < n_block && (force || e_n3 >= thr.p_extend_min)) {
                const float c_a3 = eval_conf(2u, out.win_toks[n3]);
                if (force || (e_n3 * c_a3) >= thr.p_extend_min) {
                    const float* lg2a = fetch_logits(2u);
                    int32_t a3 = 0, unused2 = 0;
                    bool unused_sp = false;
                    sample_node_fn(n3, 2u, lg2a, vocab_size_, false, 1.0f, 1.0f, false,
                                   c_a3, 1.0f, W, a3, unused_sp, unused2);
                    (void) push_node((int8_t) n3, a3, c_a3);
                }
            }
            out.W = W;
            out.topology = Ds4TreeTopology::T1_RootBranch;
            (void) build_tree_meta_from_parents(parents, W, out.meta, /*force_tree_flag=*/true);
            return true;
        }

        // Root did not branch: check legacy p_min gate before committing a1 on T0 path.
        if (!force && p_min > 0.0f && conf0 < pmin_at(0u)) {
            out.W = 1u;
            out.meta = make_linear_tree_meta(1u);
            out.topology = Ds4TreeTopology::T0_Linear;
            return true;
        }
        const uint32_t n1 = push_node(0, a1, conf0);
        const float e_n1 = conf0;

        // ---- Slot 1 (children of n1 -> T2 vs T0) ----
        if (W < max_W && 1u < n_block) {
            const float conf1 = eval_conf(1u, a1);
            if (!force && p_min > 0.0f) {
                const float stop_lo = tree_allowed ? thr.conf_branch_lo : pmin_at(1u);
                if (conf1 < stop_lo) {
                    out.W = W;
                    out.topology = Ds4TreeTopology::T0_Linear;
                    (void) build_tree_meta_from_parents(parents, W, out.meta, force);
                    return true;
                }
            }
            const float* lg1 = fetch_logits(1u);
            int32_t a2 = 0, b2 = 0;
            bool spawn_b2 = false;
            const bool can_branch_1 = tree_allowed && (W + 2u <= max_W);
            sample_node_fn(n1, 1u, lg1, vocab_size_, can_branch_1, thr.top2_trigger_prob, thr.p_branch_min, force,
                           conf1, thr.conf_depth1_hi, W, a2, spawn_b2, b2);
            if (spawn_b2) {
                // ---- T2: Lean-ROI Depth-1 Branch ----
                const uint32_t n2 = push_node((int8_t) n1, a2, conf1);
                const uint32_t n3 = push_node((int8_t) n1, b2, conf1);
                const float e_n2 = e_n1 * conf1;
                const float e_n3 = e_n1 * (std::max)(thr.p_branch_min, (1.0f - conf1) * 0.5f);
                if (W < max_W && 2u < n_block && (force || e_n2 >= thr.p_extend_min)) {
                    const float c_a3 = eval_conf(2u, a2);
                    if (force || (e_n2 * c_a3) >= thr.p_extend_min) {
                        const float* lg2a = fetch_logits(2u);
                        int32_t a3 = 0, unused2 = 0;
                        bool unused_sp = false;
                        sample_node_fn(n2, 2u, lg2a, vocab_size_, false, 1.0f, 1.0f, false,
                                       c_a3, 1.0f, W, a3, unused_sp, unused2);
                        (void) push_node((int8_t) n2, a3, c_a3);
                    }
                }
                if (W < max_W && 2u < n_block && (force || e_n3 >= thr.p_extend_min)) {
                    const float c_b3 = eval_conf(2u, b2);
                    if (force || (e_n3 * c_b3) >= thr.p_extend_min) {
                        const float* lg2b = fetch_logits(2u);
                        int32_t b3 = 0, unused2 = 0;
                        bool unused_sp = false;
                        sample_node_fn(n3, 2u, lg2b, vocab_size_, false, 1.0f, 1.0f, false,
                                       c_b3, 1.0f, W, b3, unused_sp, unused2);
                        (void) push_node((int8_t) n3, b3, c_b3);
                    }
                }
                out.W = W;
                out.topology = Ds4TreeTopology::T2_Depth1Branch;
                (void) build_tree_meta_from_parents(parents, W, out.meta, /*force_tree_flag=*/true);
                return true;
            }

            // ---- T0: Linear Chain fast path ----
            if (!force && p_min > 0.0f && conf1 < pmin_at(1u)) {
                out.W = W;
                out.topology = Ds4TreeTopology::T0_Linear;
                (void) build_tree_meta_from_parents(parents, W, out.meta, force);
                return true;
            }
            uint32_t prev_node = push_node((int8_t) n1, a2, conf1);
            for (uint32_t s = 2u; s < n_block && W < max_W; ++s) {
                const float cs = eval_conf(s, out.win_toks[prev_node]);
                if (!force && p_min > 0.0f && cs < pmin_at(s)) break;
                const float* lgs = fetch_logits(s);
                int32_t xs = 0, unused2 = 0;
                bool unused_sp = false;
                sample_node_fn(prev_node, s, lgs, vocab_size_, false, 1.0f, 1.0f, false,
                               cs, 1.0f, W, xs, unused_sp, unused2);
                prev_node = push_node((int8_t) prev_node, xs, cs);
            }
        }

        out.W = W;
        out.topology = Ds4TreeTopology::T0_Linear;
        (void) build_tree_meta_from_parents(parents, W, out.meta, force);
        return true;
    }

private:
    static constexpr uint32_t kArgmaxGroups = 256u;
    static constexpr uint32_t kTop2Groups = 128u;

    bool can_use_backbone_graph(uint32_t n_block) const noexcept {
#if ARCHI_DS4_HAS_SYCL_GRAPH
        if (!dspark_graph_enabled_ || !dspark_graph_ok_ || host_dma_staging_ || n_block == 0u || n_block > 6u) return false;
        if (!d_dspark_ctrl_ || !h_pin_dspark_ctrl_ || !dev_exp_tasks_ || !dev_batched_act_ || !dev_batched_out_) {
            return false;
        }
        const uint32_t max_possible_tasks = n_block * hp_.expert_used;
        if (max_possible_tasks > kMaxDsparkBatchTasks || max_possible_tasks > kMaxDsparkBatchHits) return false;
        if (packed_exps_.size() < hp_.n_layers) return false;
        for (uint32_t il = 0u; il < hp_.n_layers; ++il) {
            if (packed_exps_[il].ptr == nullptr) return false;
        }
        return true;
#else
        (void) n_block;
        return false;
#endif
    }

    bool enqueue_dspark_backbone_ops(uint32_t n_block, int32_t pos0, bool graph_mode, std::string& err) {
        using namespace archi_own::ds4_sycl;
        const uint32_t D = hp_.d_model;
        const uint32_t HC = hp_.hc_count;
        const uint32_t D_hc = D * HC;
        const uint32_t d_ff = hp_.d_ff;
        const int32_t* pos0_ptr = graph_mode ? &d_dspark_ctrl_->pos0 : nullptr;

        auto run_dt_mm = [&](const DevTensor* dt, const float* X, float* Y, uint32_t T,
                             uint32_t N, uint32_t K, uint32_t xs, uint32_t ys, bool acc) -> bool {
            if (!dt) { err = "Dspark: missing cached tensor"; return false; }
            const size_t rb = (size_t) dspark_row_bytes(dt->ggml_type, K);
            launch_ds4_matmul(*q_, dt->ptr, rb, dt->ggml_type, X, Y, T, N, K, xs, ys, acc, &dspark_q81_scratch_, false,
                              dspark_xmx_enabled_, dspark_dense_opt_enabled_, dspark_verify_dp4a_enabled_,
                              dspark_verify_fp32_sg16_enabled_);
            return true;
        };

        bool attn_norm_prefused = false;
        for (uint32_t il = 0; il < hp_.n_layers; ++il) {
            const DsparkLayerPtrs& lp = layer_ptrs_[il];
            if (!lp.hc_attn_fn || !lp.hc_attn_base || !lp.hc_attn_scale || !lp.attn_norm) {
                err = "Dspark: missing attn mHC/norm"; return false;
            }
            if (!attn_norm_prefused) {
                if (HC == 4u) {
                    launch_mhc_collapse_rms_norm(*q_, dev_H_, dev_pre_prev_,
                                                 reinterpret_cast<const float*>(lp.attn_norm->ptr),
                                                 dev_h_norm_, dev_x_in_, n_block, D, hp_.rms_eps);
                } else {
                    launch_mhc_collapse(*q_, dev_H_, dev_pre_prev_, dev_x_in_, n_block, HC, D);
                    launch_rms_norm_rows(*q_, dev_x_in_, reinterpret_cast<const float*>(lp.attn_norm->ptr),
                                         dev_h_norm_, n_block, D, hp_.rms_eps);
                }
            }
            attn_norm_prefused = false;
            launch_mhc_compute_mix(*q_, dev_H_, reinterpret_cast<const float*>(lp.hc_attn_fn->ptr),
                                   reinterpret_cast<const float*>(lp.hc_attn_base->ptr),
                                   reinterpret_cast<const float*>(lp.hc_attn_scale->ptr),
                                   dev_mix_pre_, dev_mix_post_, dev_mix_comb_,
                                   n_block, D_hc, hp_.rms_eps, hp_.hc_eps, hp_.sinkhorn_iters);

            // Phase XT-8A: Fused vertical projection [attn_q_a; attn_kv] -> strided split RMSNorm (0-ULP bit-exact!).
            {
                if (!lp.attn_q_a_norm || !lp.attn_kv_a_norm) { err = "Dspark: missing attn_q_a_norm/kv_a_norm"; return false; }
                if (dspark_graph_enabled_ && lp.attn_qkv_fused.ptr != nullptr && dev_qkv_tmp_ != nullptr) {
                    const uint32_t qkv_n = hp_.q_lora_rank + hp_.d_kv;
                    if (!run_dt_mm(&lp.attn_qkv_fused, dev_h_norm_, dev_qkv_tmp_, n_block,
                                   qkv_n, D, D, qkv_n, false)) return false;
                    launch_rms_norm_rows(*q_, dev_qkv_tmp_, reinterpret_cast<const float*>(lp.attn_q_a_norm->ptr),
                                         dev_qa_norm_, n_block, hp_.q_lora_rank, hp_.rms_eps, qkv_n);
                    launch_rms_norm_rows(*q_, dev_qkv_tmp_ + hp_.q_lora_rank,
                                         reinterpret_cast<const float*>(lp.attn_kv_a_norm->ptr),
                                         dev_swa_chunk_, n_block, hp_.d_kv, hp_.rms_eps, qkv_n);
                } else {
                    if (!run_dt_mm(lp.attn_q_a, dev_h_norm_, dev_qa_norm_, n_block,
                                   hp_.q_lora_rank, D, D, hp_.q_lora_rank, false)) return false;
                    launch_rms_norm_rows(*q_, dev_qa_norm_, reinterpret_cast<const float*>(lp.attn_q_a_norm->ptr),
                                         dev_qa_norm_, n_block, hp_.q_lora_rank, hp_.rms_eps);
                    if (!run_dt_mm(lp.attn_kv, dev_h_norm_, dev_swa_chunk_, n_block,
                                   hp_.d_kv, D, D, hp_.d_kv, false)) return false;
                    launch_rms_norm_rows(*q_, dev_swa_chunk_, reinterpret_cast<const float*>(lp.attn_kv_a_norm->ptr),
                                         dev_swa_chunk_, n_block, hp_.d_kv, hp_.rms_eps);
                }
                if (!run_dt_mm(lp.attn_q_b, dev_qa_norm_, dev_q_buf_, n_block,
                               hp_.n_head * hp_.d_kv, hp_.q_lora_rank, hp_.q_lora_rank, hp_.n_head * hp_.d_kv, false))
                    return false;
                launch_tail_rope(*q_, dev_q_buf_, dev_inv_freq_, n_block, hp_.n_head, hp_.d_kv, hp_.rope_dim,
                                 pos0, 1, false, {}, pos0_ptr, nullptr);
                launch_tail_rope(*q_, dev_swa_chunk_, dev_inv_freq_, n_block, 1u, hp_.d_kv, hp_.rope_dim,
                                 pos0, 1, false, {}, pos0_ptr, nullptr);
            }

            {
                const float* sp = lp.attn_sinks ? reinterpret_cast<const float*>(lp.attn_sinks->ptr) : nullptr;
                launch_csa2_gqa_attn_derope(*q_, dev_q_buf_, swa_rings_[il], dev_swa_chunk_,
                                            nullptr, nullptr, nullptr, sp, dev_inv_freq_, dev_o_buf_,
                                            n_block, hp_.n_head, hp_.swa_window, 0u, hp_.rope_dim,
                                            pos0, /*use_global_kv=*/false, /*block_uniform=*/true,
                                            0, {}, pos0_ptr, nullptr, nullptr);
            }

            {
                const DevTensor* woa = lp.attn_output_a;
                if (!woa) { err = "Dspark: missing attn_output_a"; return false; }
                const uint32_t q_full = hp_.n_head * hp_.d_kv;
                const uint32_t g_in = q_full / hp_.o_group_count;
                const uint32_t g_out = hp_.o_lora_rank;
                const uint32_t oa_dim = hp_.o_group_count * g_out;
                const size_t woa_rb = (size_t) dspark_row_bytes(woa->ggml_type, g_in);
                // Phase XT-6 Track 2: Reuse existing fused 8-group Output LoRA GEMV (24 launches -> 1 launch!).
                if (!launch_grouped_ds4_gemv(*q_, woa->ptr, woa_rb, woa->ggml_type,
                                             dev_o_buf_, dev_oa_buf_, n_block, hp_.o_group_count,
                                             g_out, g_in, q_full, oa_dim, dspark_xmx_enabled_,
                                             dspark_dense_opt_enabled_, &dspark_q81_scratch_,
                                             dspark_verify_dp4a_enabled_)) {
                    const size_t woa_grp_bytes = (size_t) g_out * woa_rb;
                    for (uint32_t g = 0; g < hp_.o_group_count; ++g) {
                        launch_pack_strided(*q_, dev_o_buf_, dev_grp_in_, n_block, g_in, q_full, g * g_in);
                        launch_ds4_matmul(*q_, woa->ptr + (size_t) g * woa_grp_bytes, woa_rb, woa->ggml_type,
                                          dev_grp_in_, dev_grp_out_, n_block, g_out, g_in, g_in, g_out, false,
                                          &dspark_q81_scratch_, false, dspark_xmx_enabled_,
                                          dspark_dense_opt_enabled_, dspark_verify_dp4a_enabled_);
                        launch_unpack_strided(*q_, dev_grp_out_, dev_oa_buf_, n_block, g_out, oa_dim, g * g_out);
                    }
                }
                if (!run_dt_mm(lp.attn_output_b, dev_oa_buf_, dev_sub_out_, n_block,
                               D, oa_dim, oa_dim, D, false)) return false;
            }

            {
                if (!lp.hc_ffn_fn || !lp.hc_ffn_base || !lp.hc_ffn_scale || !lp.ffn_norm) {
                    err = "Dspark: missing ffn mHC/norm"; return false;
                }
                if (HC == 4u) {
                    launch_mhc_update_collapse_rms_norm(*q_, dev_H_, dev_sub_out_, dev_mix_post_, dev_mix_comb_,
                                                        dev_mix_pre_, dev_pre_prev_,
                                                        reinterpret_cast<const float*>(lp.ffn_norm->ptr),
                                                        dev_h_norm_, dev_x_in_, n_block, D, hp_.rms_eps);
                } else {
                    launch_mhc_update_residual(*q_, dev_H_, dev_sub_out_, dev_mix_post_, dev_mix_comb_, n_block, D);
                    q_->memcpy(dev_pre_prev_, dev_mix_pre_, (size_t) n_block * HC * sizeof(float));
                    launch_mhc_collapse(*q_, dev_H_, dev_pre_prev_, dev_x_in_, n_block, HC, D);
                    launch_rms_norm_rows(*q_, dev_x_in_, reinterpret_cast<const float*>(lp.ffn_norm->ptr),
                                         dev_h_norm_, n_block, D, hp_.rms_eps);
                }
                launch_mhc_compute_mix(*q_, dev_H_, reinterpret_cast<const float*>(lp.hc_ffn_fn->ptr),
                                       reinterpret_cast<const float*>(lp.hc_ffn_base->ptr),
                                       reinterpret_cast<const float*>(lp.hc_ffn_scale->ptr),
                                       dev_mix_pre_, dev_mix_post_, dev_mix_comb_,
                                       n_block, D_hc, hp_.rms_eps, hp_.hc_eps, hp_.sinkhorn_iters);
            }

            // Phase XT-6 Track 2: Reuse existing fused Shared Expert Gate+Up+SwiGLU (3 launches -> 1 launch!).
            {
                bool fused_sh = false;
                if (n_block <= 8u && lp.ffn_gate_shexp && lp.ffn_up_shexp &&
                    lp.ffn_gate_shexp->ggml_type == lp.ffn_up_shexp->ggml_type) {
                    const size_t sh_rb = (size_t) dspark_row_bytes(lp.ffn_gate_shexp->ggml_type, D);
                    fused_sh = launch_fused_gate_up_swiglu(*q_, lp.ffn_gate_shexp->ptr, lp.ffn_up_shexp->ptr,
                                                           sh_rb, lp.ffn_gate_shexp->ggml_type, dev_h_norm_,
                                                           dev_exp_gate_, n_block, d_ff, D, D, d_ff, hp_.swiglu_clamp,
                                                           dspark_xmx_enabled_, dspark_dense_opt_enabled_,
                                                           &dspark_q81_scratch_, dspark_verify_dp4a_enabled_,
                                                           dspark_verify_fp32_sg16_enabled_);
                }
                if (!fused_sh) {
                    if (!run_dt_mm(lp.ffn_gate_shexp, dev_h_norm_, dev_exp_gate_, n_block, d_ff, D, D, d_ff, false) ||
                        !run_dt_mm(lp.ffn_up_shexp, dev_h_norm_, dev_exp_up_, n_block, d_ff, D, D, d_ff, false))
                        return false;
                    launch_swiglu_asym(*q_, dev_exp_gate_, dev_exp_up_, dev_exp_gate_, (size_t) n_block * d_ff, hp_.swiglu_clamp);
                }
                if (!run_dt_mm(lp.ffn_down_shexp, dev_exp_gate_, dev_sub_out_, n_block, D, d_ff, d_ff, D, false))
                    return false;
            }

            {
                const DevTensor* bias = lp.exp_probs_b;
                const bool use_packed_batch =
                    (il < packed_exps_.size() && packed_exps_[il].ptr != nullptr &&
                     dev_exp_tasks_ != nullptr && h_pin_exp_tasks_ != nullptr &&
                     dev_batched_act_ != nullptr && dev_batched_out_ != nullptr);
                const DevTensor* g_exps = use_packed_batch ? nullptr : lp.ffn_gate_exps;
                const DevTensor* u_exps = use_packed_batch ? nullptr : lp.ffn_up_exps;
                const DevTensor* d_exps = use_packed_batch ? nullptr : lp.ffn_down_exps;
                if (!bias || (!use_packed_batch && (!g_exps || !u_exps || !d_exps))) {
                    err = "Dspark: missing MoE weights";
                    return false;
                }
                if (!run_dt_mm(lp.ffn_gate_inp, dev_h_norm_, dev_router_logits_, n_block,
                               hp_.n_expert, D, D, hp_.n_expert, false)) return false;
                launch_router_sqrt_softplus_topk(*q_, dev_router_logits_, reinterpret_cast<const float*>(bias->ptr),
                                                 nullptr, dev_router_ids_, dev_router_wts_,
                                                 n_block, hp_.n_expert, hp_.expert_used, hp_.expert_weights_scale);

                const uint32_t max_possible_tasks = n_block * hp_.expert_used;
                const bool use_host_stage = (experts_in_host_ && host_dma_staging_ && dev_exp_host_stage_ != nullptr);
                if (use_packed_batch && !use_host_stage && max_possible_tasks <= kMaxDsparkBatchTasks &&
                    max_possible_tasks <= kMaxDsparkBatchHits && n_block <= 6u) {
                    // Phase XT-6 Track 2: 100% GPU-side task build + batched dispatch -> ZERO host syncs per layer!
                    const auto& pe = packed_exps_[il];
                    q_->submit([&](sycl::handler& h) {
                        h.parallel_for(sycl::nd_range<1>(16, 16),
                                       detail_dspark_sycl::DsparkBuildPackedTasksKernel{
                                           dev_router_ids_, dev_router_wts_, pe.ptr, pe.exp_stride,
                                           dev_exp_tasks_, n_block, hp_.expert_used, max_possible_tasks});
                    });
                    launch_batched_experts_f32(*q_, dev_exp_tasks_, max_possible_tasks, n_block, n_block, dev_h_norm_,
                                               dev_batched_act_, dev_batched_out_, dev_sub_out_,
                                               D, d_ff, pe.gu_type, pe.gu_rb, pe.up_off,
                                               pe.d_type, pe.d_rb, pe.down_off, hp_.swiglu_clamp,
                                               nullptr, dspark_moe_opt_enabled_);
                } else {
                    const size_t nr = (size_t) n_block * hp_.expert_used;
                    q_->memcpy(h_pin_rids_, dev_router_ids_, nr * sizeof(int32_t));
                    q_->memcpy(h_pin_rwts_, dev_router_wts_, nr * sizeof(float));
                    q_->wait();

                    struct Grp { int32_t e = 0; int32_t tids[8]{}; float twts[8]{}; uint32_t nt = 0; };
                    std::vector<Grp> grps;
                    grps.reserve(nr);
                    for (uint32_t i = 0; i < n_block; ++i) {
                        for (uint32_t k = 0; k < hp_.expert_used; ++k) {
                            const int32_t e = h_pin_rids_[(size_t) i * hp_.expert_used + k];
                            const float w = h_pin_rwts_[(size_t) i * hp_.expert_used + k];
                            size_t found = grps.size();
                            for (size_t gi = 0; gi < grps.size(); ++gi) {
                                if (grps[gi].e == e) { found = gi; break; }
                            }
                            if (found == grps.size()) {
                                Grp g{}; g.e = e; grps.push_back(g);
                            }
                            if (grps[found].nt < 8u) {
                                grps[found].tids[grps[found].nt] = (int32_t) i;
                                grps[found].twts[grps[found].nt] = w;
                                ++grps[found].nt;
                            }
                        }
                    }

                    if (use_packed_batch) {
                        std::sort(grps.begin(), grps.end(), [](const Grp& a, const Grp& b) { return a.e < b.e; });
                        const auto& pe = packed_exps_[il];
                        size_t pos = 0u;
                        while (pos < grps.size()) {
                            uint32_t n_tasks = 0u;
                            uint32_t hit_cursor = 0u;
                            uint32_t max_nt = 0u;
                            while (pos < grps.size() && n_tasks < kMaxDsparkBatchTasks &&
                                   hit_cursor + grps[pos].nt <= kMaxDsparkBatchHits) {
                                const auto& g = grps[pos];
                                Ds4ExpertTaskDesc& td = h_pin_exp_tasks_[n_tasks];
                                if (use_host_stage) {
                                    uint8_t* stage_dst = dev_exp_host_stage_ + (size_t) n_tasks * pe.exp_stride;
                                    q_->memcpy(stage_dst, pe.ptr + (size_t) g.e * pe.exp_stride, pe.exp_stride);
                                    td.blob = stage_dst;
                                } else {
                                    td.blob = pe.ptr + (size_t) g.e * pe.exp_stride;
                                }
                                td.nt = g.nt;
                                td.out_slot_base = hit_cursor;
                                for (uint32_t c = 0; c < g.nt; ++c) {
                                    td.tids[c] = g.tids[c];
                                    td.twts[c] = g.twts[c];
                                }
                                if (g.nt > max_nt) max_nt = g.nt;
                                hit_cursor += g.nt;
                                ++n_tasks;
                                ++pos;
                            }
                            q_->memcpy(dev_exp_tasks_, h_pin_exp_tasks_, (size_t) n_tasks * sizeof(Ds4ExpertTaskDesc));
                            launch_batched_experts_f32(*q_, dev_exp_tasks_, n_tasks, max_nt, n_block, dev_h_norm_,
                                                       dev_batched_act_, dev_batched_out_, dev_sub_out_,
                                                       D, d_ff, pe.gu_type, pe.gu_rb, pe.up_off,
                                                       pe.d_type, pe.d_rb, pe.down_off, hp_.swiglu_clamp,
                                                       nullptr, dspark_moe_opt_enabled_);
                            if (pos < grps.size()) q_->wait();
                        }
                    } else {
                        const size_t g_rb = (size_t) dspark_row_bytes(g_exps->ggml_type, D);
                        const size_t u_rb = (size_t) dspark_row_bytes(u_exps->ggml_type, D);
                        const size_t d_rb = (size_t) dspark_row_bytes(d_exps->ggml_type, d_ff);
                        const size_t g_eb = (size_t) d_ff * g_rb;
                        const size_t u_eb = (size_t) d_ff * u_rb;
                        const size_t d_eb = (size_t) D * d_rb;

                        for (const auto& grp : grps) {
                            const uint8_t* wg = g_exps->ptr + (size_t) grp.e * g_eb;
                            const uint8_t* wu = u_exps->ptr + (size_t) grp.e * u_eb;
                            const uint8_t* wd = d_exps->ptr + (size_t) grp.e * d_eb;
                            if (grp.nt == 1u) {
                                const uint32_t tid = (uint32_t) grp.tids[0];
                                const float* xin = dev_h_norm_ + (size_t) tid * D;
                                launch_ds4_matmul(*q_, wg, g_rb, g_exps->ggml_type, xin, dev_exp_gate_, 1u, d_ff, D, D, d_ff, false, nullptr, false);
                                launch_ds4_matmul(*q_, wu, u_rb, u_exps->ggml_type, xin, dev_exp_up_, 1u, d_ff, D, D, d_ff, false, nullptr, false);
                                launch_swiglu_asym(*q_, dev_exp_gate_, dev_exp_up_, dev_exp_gate_, d_ff, hp_.swiglu_clamp);
                                launch_ds4_matmul(*q_, wd, d_rb, d_exps->ggml_type, dev_exp_gate_, dev_exp_out_, 1u, D, d_ff, d_ff, D, false, nullptr, false);
                                launch_add_inplace(*q_, dev_sub_out_ + (size_t) tid * D, dev_exp_out_, D, grp.twts[0]);
                            } else {
                                q_->memcpy(dev_exp_tok_ids_, grp.tids, grp.nt * sizeof(int32_t));
                                q_->memcpy(dev_exp_tok_wts_, grp.twts, grp.nt * sizeof(float));
                                launch_gather_rows(*q_, dev_h_norm_, dev_exp_tok_ids_, dev_exp_x_, grp.nt, D);
                                launch_ds4_matmul(*q_, wg, g_rb, g_exps->ggml_type, dev_exp_x_, dev_exp_gate_, grp.nt, d_ff, D, D, d_ff, false, nullptr, false);
                                launch_ds4_matmul(*q_, wu, u_rb, u_exps->ggml_type, dev_exp_x_, dev_exp_up_, grp.nt, d_ff, D, D, d_ff, false, nullptr, false);
                                launch_swiglu_asym(*q_, dev_exp_gate_, dev_exp_up_, dev_exp_gate_, (size_t) grp.nt * d_ff, hp_.swiglu_clamp);
                                launch_ds4_matmul(*q_, wd, d_rb, d_exps->ggml_type, dev_exp_gate_, dev_exp_out_, grp.nt, D, d_ff, d_ff, D, false, nullptr, false);
                                launch_scatter_add_weighted(*q_, dev_exp_out_, dev_exp_tok_ids_, dev_exp_tok_wts_, dev_sub_out_, grp.nt, D);
                            }
                        }
                        if (n_block > 1u) q_->wait();
                    }
                }
            }

            if (HC == 4u && il + 1u < hp_.n_layers && layer_ptrs_[il + 1u].attn_norm != nullptr) {
                launch_mhc_update_collapse_rms_norm(*q_, dev_H_, dev_sub_out_, dev_mix_post_, dev_mix_comb_,
                                                    dev_mix_pre_, dev_pre_prev_,
                                                    reinterpret_cast<const float*>(layer_ptrs_[il + 1u].attn_norm->ptr),
                                                    dev_h_norm_, dev_x_in_, n_block, D, hp_.rms_eps);
                attn_norm_prefused = true;
            } else if (HC == 4u) {
                launch_mhc_update_residual_and_pre(*q_, dev_H_, dev_sub_out_, dev_mix_post_, dev_mix_comb_,
                                                   dev_mix_pre_, dev_pre_prev_, n_block, D);
            } else {
                launch_mhc_update_residual(*q_, dev_H_, dev_sub_out_, dev_mix_post_, dev_mix_comb_, n_block, D);
                q_->memcpy(dev_pre_prev_, dev_mix_pre_, (size_t) n_block * HC * sizeof(float));
            }
        }

        launch_mhc_collapse(*q_, dev_H_, dev_pre_prev_, dev_conf_inp_, n_block, HC, D);
        {
            const DevTensor* onw = t_output_norm_ ? t_output_norm_ : find_t("output_norm.weight");
            if (!onw) { err = "Dspark: missing output_norm.weight"; return false; }
            launch_rms_norm_rows(*q_, dev_conf_inp_, reinterpret_cast<const float*>(onw->ptr),
                                 dev_x_in_, n_block, D, hp_.rms_eps);
            launch_ds4_matmul(*q_, output_dev_, output_row_bytes_, output_type_, dev_x_in_, dev_base_logits_,
                              n_block, vocab_size_, D, D, vocab_size_, false, &dspark_q81_scratch_, false,
                              dspark_xmx_enabled_, dspark_dense_opt_enabled_, dspark_verify_dp4a_enabled_);
        }
        return true;
    }

    bool record_dspark_graph(uint32_t n_block, std::string& err) {
#if ARCHI_DS4_HAS_SYCL_GRAPH
        namespace sx = sycl::ext::oneapi::experimental;
        if (n_block == 0u || n_block >= dspark_graphs_.size()) return false;
        bool recording = false;
        try {
            q_->wait();
            sx::command_graph<sx::graph_state::modifiable> graph(q_->get_context(), q_->get_device());
            graph.begin_recording(*q_);
            recording = true;
            std::string rec_err;
            const bool ok = enqueue_dspark_backbone_ops(n_block, 0, /*graph_mode=*/true, rec_err);
            graph.end_recording(*q_);
            recording = false;
            if (!ok) {
                err = rec_err;
                dspark_graphs_[n_block].reset();
                return false;
            }
            dspark_graphs_[n_block].emplace(graph.finalize());
            return true;
        } catch (...) {
            if (recording) {
                try {
                    sx::command_graph<sx::graph_state::modifiable> dummy(q_->get_context(), q_->get_device());
                    dummy.end_recording(*q_);
                } catch (...) {}
            }
            dspark_graphs_[n_block].reset();
            return false;
        }
#else
        (void) n_block; (void) err;
        return false;
#endif
    }

    bool run_dspark_backbone(int32_t anchor_tok, int32_t pos0, uint32_t n_block, std::string& err) {
        const uint32_t D = hp_.d_model;
        const uint32_t HC = hp_.hc_count;
        const uint32_t D_hc = D * HC;

        // 1. Phase XT-6 Track 2 + XT-8A: Zero-sync Pinned USM embed + DsparkStepCtrl upload.
        {
            embed_h2d_ev_.wait();  // Already complete after previous round's terminal wait (0.00 ms)
            std::memset(h_pin_pre_, 0, (size_t) n_block * HC * sizeof(float));
            for (uint32_t i = 0; i < n_block; ++i) {
                const int32_t tok = (i == 0u) ? anchor_tok : hp_.mask_token_id;
                if (tok < 0 || (uint32_t) tok >= vocab_size_) { err = "Dspark: token out of range"; return false; }
                float* dst0 = h_pin_H_ + (size_t) i * D_hc;
                own::cpu::traits::to_float(tok_embd_type_,
                                           tok_embd_host_ + (size_t) tok * tok_embd_row_bytes_,
                                           dst0, (int64_t) D);
                for (uint32_t c = 1u; c < HC; ++c) {
                    std::memcpy(dst0 + (size_t) c * D, dst0, D * sizeof(float));
                }
                h_pin_pre_[(size_t) i * HC + 0u] = 1.0f;
            }
            h_pin_prev_tok_[0] = anchor_tok;
            q_->memcpy(dev_H_, h_pin_H_, (size_t) n_block * D_hc * sizeof(float));
            q_->memcpy(dev_pre_prev_, h_pin_pre_, (size_t) n_block * HC * sizeof(float));
            if (d_dspark_ctrl_ && h_pin_dspark_ctrl_) {
                h_pin_dspark_ctrl_->pos0 = pos0;
                h_pin_dspark_ctrl_->anchor_tok = anchor_tok;
                h_pin_dspark_ctrl_->n_block = n_block;
                h_pin_dspark_ctrl_->step_seq = ++dspark_step_seq_;
                q_->memcpy(dev_prev_tok_, h_pin_prev_tok_, sizeof(int32_t));
                embed_h2d_ev_ = q_->memcpy(d_dspark_ctrl_, h_pin_dspark_ctrl_, sizeof(archi_own::ds4_tree::DsparkStepCtrl));
            } else {
                embed_h2d_ev_ = q_->memcpy(dev_prev_tok_, h_pin_prev_tok_, sizeof(int32_t));
            }
            // No q_->wait()! Pinned USM stays alive until next call's embed_h2d_ev_.wait()!
        }

        // 2. Phase XT-8A: Single SYCL Command Graph replay for the entire 3-layer DSpark backbone + LM head!
#if ARCHI_DS4_HAS_SYCL_GRAPH
        if (can_use_backbone_graph(n_block)) {
            if (!dspark_graphs_[n_block].has_value()) {
                std::string gerr;
                if (!record_dspark_graph(n_block, gerr)) {
                    dspark_graph_ok_ = false;
                }
            }
            if (dspark_graph_ok_ && dspark_graphs_[n_block].has_value()) {
                q_->ext_oneapi_graph(*dspark_graphs_[n_block]);
                return true;
            }
        }
#endif
        return enqueue_dspark_backbone_ops(n_block, pos0, /*graph_mode=*/false, err);
    }

    const DevTensor* find_t(const std::string& name) const noexcept {
        auto it = tensors_.find(name);
        return (it != tensors_.end()) ? &it->second : nullptr;
    }

    static bool is_f32_small_param(const std::string& name) {
        return name.find("norm.weight") != std::string::npos ||
               name.find("hc_attn_") != std::string::npos ||
               name.find("hc_ffn_") != std::string::npos ||
               name.find("attn_sinks.weight") != std::string::npos ||
               name.find("exp_probs_b") != std::string::npos ||
               name.find("conf_proj.weight") != std::string::npos;
    }

    bool load_weights_vram(const std::string& gguf_path, bool use_fastload, std::string& err) {
        archi_own::ds4_io::Ds4FastFileReader fast_rd;
        archi_own::ds4_io::Ds4FastFileReader::DoubleBufH2D fast_db;
        bool fast_ok = false;
        std::ifstream f;
        if (use_fastload) {
            if (fast_rd.open(gguf_path, true, err) && fast_db.alloc(q_)) {
                fast_ok = true;
            } else {
                fast_rd.close();
                err.clear();
            }
        }
        if (!fast_ok) {
            f.open(gguf_path, std::ios::binary);
            if (!f) { err = "Dspark: cannot reopen GGUF " + gguf_path; return false; }
        }

        // Phase XT-4 Step 2: Detect compact quantized routed expert layers (IQ2_XXS / IQ1_S / etc.) supported by
        // `launch_batched_experts_f32` and pack [gate_e | up_e | down_e] contiguously per expert (0 extra VRAM).
        std::unordered_map<std::string, const DsparkTensorMeta*> by_name;
        by_name.reserve(meta_.tensors.size());
        for (const auto& t : meta_.tensors) by_name[t.name] = &t;

        packed_exps_.assign(hp_.n_layers, PackedLayerExperts{});
        std::unordered_map<std::string, bool> skip_in_pool;
        for (uint32_t il = 0; il < hp_.n_layers; ++il) {
            const std::string pfx = "blk." + std::to_string(il) + ".";
            const auto it_g = by_name.find(pfx + "ffn_gate_exps.weight");
            const auto it_u = by_name.find(pfx + "ffn_up_exps.weight");
            const auto it_d = by_name.find(pfx + "ffn_down_exps.weight");
            if (it_g == by_name.end() || it_u == by_name.end() || it_d == by_name.end()) continue;
            const DsparkTensorMeta* tg = it_g->second;
            const DsparkTensorMeta* tu = it_u->second;
            const DsparkTensorMeta* td = it_d->second;
            if (tg->ggml_type == tu->ggml_type &&
                archi_own::ds4_sycl::ds4_batched_expert_types_supported(
                    tg->ggml_type, td->ggml_type, hp_.d_model, hp_.d_ff)) {
                PackedLayerExperts pe{};
                pe.gu_type = tg->ggml_type;
                pe.d_type = td->ggml_type;
                pe.gu_rb = (size_t) dspark_row_bytes(pe.gu_type, hp_.d_model);
                pe.d_rb = (size_t) dspark_row_bytes(pe.d_type, hp_.d_ff);
                pe.up_off = (size_t) hp_.d_ff * pe.gu_rb;
                pe.down_off = 2u * pe.up_off;
                const size_t blob_b = pe.down_off + (size_t) hp_.d_model * pe.d_rb;
                pe.exp_stride = ((blob_b + 255u) / 256u) * 256u;
                const uint64_t total_b = (uint64_t) hp_.n_expert * (uint64_t) pe.exp_stride;
                if (experts_in_host_) {
                    // Phase XT-10A: Zero-VRAM-Steal DSpark — place 3-layer Routed Experts (~3.55 GiB)
                    // in 64B-aligned Pinned Host USM so target L1 VRAM gains +460..520 slots!
                    pe.ptr = static_cast<uint8_t*>(sycl::aligned_alloc_host(64u, (size_t) total_b, *q_));
                    if (!pe.ptr) {
                        err = "Dspark: Pinned Host USM OOM allocating packed experts L" + std::to_string(il);
                        return false;
                    }
                    host_weight_slabs_.push_back(pe.ptr);
                    host_pinned_bytes_ += total_b;
                    std::memset(pe.ptr, 0, (size_t) total_b);

                    const size_t g_eb = pe.up_off;
                    const size_t d_eb = (size_t) hp_.d_model * pe.d_rb;
                    if (fast_ok) {
                        auto stream_part_host = [&](uint64_t file_base, size_t exp_bytes, size_t dst_part_off) -> bool {
                            const uint32_t max_e_per_buf = (uint32_t) (std::max<size_t>)(
                                1u, fast_db.payload_cap / (std::max<size_t>)(1u, exp_bytes));
                            for (uint32_t e0 = 0u; e0 < hp_.n_expert; e0 += max_e_per_buf) {
                                const uint32_t ne = (std::min)(max_e_per_buf, hp_.n_expert - e0);
                                const size_t chunk_b = (size_t) ne * exp_bytes;
                                if (!fast_rd.read_exact_range(file_base + (uint64_t) e0 * exp_bytes, chunk_b,
                                                              fast_db.bufs[0], err)) {
                                    return false;
                                }
                                for (uint32_t k = 0u; k < ne; ++k) {
                                    std::memcpy(pe.ptr + (size_t) (e0 + k) * pe.exp_stride + dst_part_off,
                                                fast_db.bufs[0] + (size_t) k * exp_bytes, exp_bytes);
                                }
                            }
                            return true;
                        };
                        if (!stream_part_host(tg->abs_off, g_eb, 0u) ||
                            !stream_part_host(tu->abs_off, g_eb, pe.up_off) ||
                            !stream_part_host(td->abs_off, d_eb, pe.down_off)) {
                            return false;
                        }
                    } else {
                        for (uint32_t e = 0u; e < hp_.n_expert; ++e) {
                            uint8_t* dst_e = pe.ptr + (size_t) e * pe.exp_stride;
                            f.seekg((std::streamoff) (tg->abs_off + (uint64_t) e * g_eb), std::ios::beg);
                            if (!f.read(reinterpret_cast<char*>(dst_e), (std::streamsize) g_eb)) {
                                err = "Dspark: short read host packed gate L" + std::to_string(il);
                                return false;
                            }
                            f.seekg((std::streamoff) (tu->abs_off + (uint64_t) e * g_eb), std::ios::beg);
                            if (!f.read(reinterpret_cast<char*>(dst_e + pe.up_off), (std::streamsize) g_eb)) {
                                err = "Dspark: short read host packed up L" + std::to_string(il);
                                return false;
                            }
                            f.seekg((std::streamoff) (td->abs_off + (uint64_t) e * d_eb), std::ios::beg);
                            if (!f.read(reinterpret_cast<char*>(dst_e + pe.down_off), (std::streamsize) d_eb)) {
                                err = "Dspark: short read host packed down L" + std::to_string(il);
                                return false;
                            }
                        }
                    }
                } else {
                    pe.ptr = sycl::malloc_device<uint8_t>(total_b, *q_);
                    if (!pe.ptr) { err = "Dspark: VRAM OOM allocating packed experts L" + std::to_string(il); return false; }
                    weight_slabs_.push_back(pe.ptr);
                    vram_bytes_ += total_b;

                    const size_t g_eb = pe.up_off;
                    const size_t d_eb = (size_t) hp_.d_model * pe.d_rb;
                    if (fast_ok) {
                        // Phase XT-8B-3: Sequential NO_BUFFERING batch streaming per tensor (eliminates 1,152 random seeks!).
                        q_->memset(pe.ptr, 0, total_b);
                        auto stream_part = [&](uint64_t file_base, size_t exp_bytes, size_t dst_part_off) -> bool {
                            const uint32_t max_e_per_buf = (uint32_t) (std::max<size_t>)(1u, fast_db.payload_cap / (std::max<size_t>)(1u, exp_bytes));
                            for (uint32_t e0 = 0u; e0 < hp_.n_expert; e0 += max_e_per_buf) {
                                const uint32_t ne = (std::min)(max_e_per_buf, hp_.n_expert - e0);
                                const size_t chunk_b = (size_t) ne * exp_bytes;
                                const int b = fast_db.cur;
                                if (fast_db.ev_valid[b]) {
                                    fast_db.evs[b].wait();
                                    fast_db.ev_valid[b] = false;
                                }
                                if (!fast_rd.read_exact_range(file_base + (uint64_t) e0 * exp_bytes, chunk_b, fast_db.bufs[b], err)) {
                                    return false;
                                }
                                sycl::event last_ev{};
                                for (uint32_t k = 0u; k < ne; ++k) {
                                    last_ev = q_->memcpy(pe.ptr + (size_t) (e0 + k) * pe.exp_stride + dst_part_off,
                                                         fast_db.bufs[b] + (size_t) k * exp_bytes, exp_bytes);
                                }
                                fast_db.evs[b] = last_ev;
                                fast_db.ev_valid[b] = true;
                                fast_db.cur = 1 - b;
                            }
                            return true;
                        };
                        if (!stream_part(tg->abs_off, g_eb, 0u) ||
                            !stream_part(tu->abs_off, g_eb, pe.up_off) ||
                            !stream_part(td->abs_off, d_eb, pe.down_off)) {
                            return false;
                        }
                    } else {
                        std::vector<uint8_t> ebuf(pe.exp_stride, 0u);
                        for (uint32_t e = 0; e < hp_.n_expert; ++e) {
                            f.seekg((std::streamoff) (tg->abs_off + (uint64_t) e * g_eb), std::ios::beg);
                            if (!f.read(reinterpret_cast<char*>(ebuf.data()), (std::streamsize) g_eb)) {
                                err = "Dspark: short read packed gate L" + std::to_string(il);
                                return false;
                            }
                            f.seekg((std::streamoff) (tu->abs_off + (uint64_t) e * g_eb), std::ios::beg);
                            if (!f.read(reinterpret_cast<char*>(ebuf.data() + pe.up_off), (std::streamsize) g_eb)) {
                                err = "Dspark: short read packed up L" + std::to_string(il);
                                return false;
                            }
                            f.seekg((std::streamoff) (td->abs_off + (uint64_t) e * d_eb), std::ios::beg);
                            if (!f.read(reinterpret_cast<char*>(ebuf.data() + pe.down_off), (std::streamsize) d_eb)) {
                                err = "Dspark: short read packed down L" + std::to_string(il);
                                return false;
                            }
                            q_->memcpy(pe.ptr + (size_t) e * pe.exp_stride, ebuf.data(), pe.exp_stride).wait();
                        }
                    }
                }
                packed_exps_[il] = pe;
                skip_in_pool[tg->name] = true;
                skip_in_pool[tu->name] = true;
                skip_in_pool[td->name] = true;
            }
        }

        // Phase XT-8A: Vertically fuse [attn_q_a; attn_kv] contiguously in VRAM (0 B extra VRAM!) when types match.
        std::vector<DevTensor> fused_qkv_layers(hp_.n_layers);
        for (uint32_t il = 0u; il < hp_.n_layers; ++il) {
            const std::string pfx = "blk." + std::to_string(il) + ".";
            const auto it_qa = by_name.find(pfx + "attn_q_a.weight");
            const auto it_kv = by_name.find(pfx + "attn_kv.weight");
            if (it_qa == by_name.end() || it_kv == by_name.end()) continue;
            const DsparkTensorMeta* tqa = it_qa->second;
            const DsparkTensorMeta* tkv = it_kv->second;
            const uint64_t rb = dspark_row_bytes(tqa->ggml_type, hp_.d_model);
            if (tqa->ggml_type == tkv->ggml_type && rb > 0ull &&
                tqa->nbytes == (uint64_t) hp_.q_lora_rank * rb &&
                tkv->nbytes == (uint64_t) hp_.d_kv * rb) {
                const uint64_t tot = tqa->nbytes + tkv->nbytes;
                uint8_t* ptr = sycl::malloc_device<uint8_t>(tot, *q_);
                if (!ptr) { err = "Dspark: VRAM OOM allocating fused qkv L" + std::to_string(il); return false; }
                weight_slabs_.push_back(ptr);
                vram_bytes_ += tot;
                if (fast_ok) {
                    if (!fast_rd.stream_range_to_device(fast_db, tqa->abs_off, tqa->nbytes, ptr, err) ||
                        !fast_rd.stream_range_to_device(fast_db, tkv->abs_off, tkv->nbytes, ptr + tqa->nbytes, err)) {
                        return false;
                    }
                } else {
                    std::vector<uint8_t> buf((size_t) tot);
                    f.seekg((std::streamoff) tqa->abs_off, std::ios::beg);
                    if (!f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize) tqa->nbytes)) {
                        err = "Dspark: failed reading fused attn_q_a L" + std::to_string(il);
                        return false;
                    }
                    f.seekg((std::streamoff) tkv->abs_off, std::ios::beg);
                    if (!f.read(reinterpret_cast<char*>(buf.data() + tqa->nbytes), (std::streamsize) tkv->nbytes)) {
                        err = "Dspark: failed reading fused attn_kv L" + std::to_string(il);
                        return false;
                    }
                    q_->memcpy(ptr, buf.data(), (size_t) tot).wait();
                }

                DevTensor dqa{};
                dqa.ptr = ptr;
                dqa.ggml_type = tqa->ggml_type;
                dqa.nbytes = tqa->nbytes;
                dqa.dims = tqa->dims;
                tensors_[tqa->name] = std::move(dqa);

                DevTensor dkv{};
                dkv.ptr = ptr + tqa->nbytes;
                dkv.ggml_type = tkv->ggml_type;
                dkv.nbytes = tkv->nbytes;
                dkv.dims = tkv->dims;
                tensors_[tkv->name] = std::move(dkv);

                DevTensor dfused{};
                dfused.ptr = ptr;
                dfused.ggml_type = tqa->ggml_type;
                dfused.nbytes = tot;
                dfused.dims = {hp_.d_model, (uint64_t) (hp_.q_lora_rank + hp_.d_kv)};
                fused_qkv_layers[il] = std::move(dfused);

                skip_in_pool[tqa->name] = true;
                skip_in_pool[tkv->name] = true;
            }
        }

        // Compute exact remaining pool byte requirement to avoid wasting up to 255 MiB in the tail slab!
        uint64_t rem_pool_bytes = 0;
        for (const auto& t : meta_.tensors) {
            if (skip_in_pool.count(t.name)) continue;
            uint64_t nb = t.nbytes;
            if (is_f32_small_param(t.name) && t.ggml_type != 0 && t.ggml_type != archi_own::ds4_mxfp4::kGgmlTypeMxfp4) {
                uint64_t nel = 1;
                for (uint64_t d : t.dims) nel *= d;
                nb = nel * sizeof(float);
            }
            rem_pool_bytes += ((nb + 255ull) / 256ull) * 256ull;
        }

        constexpr uint64_t kSlabCap = 256ull << 20;
        uint8_t* cur_slab = nullptr;
        uint64_t cur_off = 0, cur_cap = 0;

        auto alloc_in_pool = [&](uint64_t nb) -> uint8_t* {
            const uint64_t need = ((nb + 255ull) / 256ull) * 256ull;
            if (!cur_slab || cur_off + need > cur_cap) {
                const uint64_t sz = (std::max)(need, (std::min)(kSlabCap, rem_pool_bytes));
                cur_slab = sycl::malloc_device<uint8_t>(sz, *q_);
                if (!cur_slab) return nullptr;
                weight_slabs_.push_back(cur_slab);
                vram_bytes_ += sz;
                cur_off = 0;
                cur_cap = sz;
            }
            uint8_t* p = cur_slab + cur_off;
            cur_off += need;
            rem_pool_bytes = (rem_pool_bytes >= need) ? (rem_pool_bytes - need) : 0ull;
            return p;
        };

        std::vector<const DsparkTensorMeta*> rem_tensors;
        rem_tensors.reserve(meta_.tensors.size());
        for (const auto& t : meta_.tensors) {
            if (!skip_in_pool.count(t.name)) rem_tensors.push_back(&t);
        }
        if (fast_ok) {
            std::sort(rem_tensors.begin(), rem_tensors.end(),
                      [](const DsparkTensorMeta* a, const DsparkTensorMeta* b) { return a->abs_off < b->abs_off; });
        }

        std::vector<uint8_t> hbuf;
        std::vector<float> f32buf;
        for (const DsparkTensorMeta* tp : rem_tensors) {
            const auto& t = *tp;
            DevTensor dt{};
            dt.dims = t.dims;
            const bool need_f32 =
                is_f32_small_param(t.name) && t.ggml_type != 0 && t.ggml_type != archi_own::ds4_mxfp4::kGgmlTypeMxfp4;
            if (fast_ok && !need_f32) {
                dt.ggml_type = t.ggml_type;
                dt.nbytes = t.nbytes;
                dt.ptr = alloc_in_pool(dt.nbytes);
                if (!dt.ptr) { err = "Dspark: VRAM OOM loading " + t.name; return false; }
                if (dt.nbytes > 0) {
                    if (!fast_rd.stream_range_to_device(fast_db, t.abs_off, dt.nbytes, dt.ptr, err)) return false;
                }
            } else {
                hbuf.resize((size_t) t.nbytes);
                if (t.nbytes > 0) {
                    if (fast_ok) {
                        if (!fast_rd.read_exact_range(t.abs_off, t.nbytes, hbuf.data(), err)) return false;
                    } else {
                        f.seekg((std::streamoff) t.abs_off, std::ios::beg);
                        if (!f.read(reinterpret_cast<char*>(hbuf.data()), (std::streamsize) t.nbytes)) {
                            err = "Dspark: failed reading tensor " + t.name;
                            return false;
                        }
                    }
                }
                if (need_f32) {
                    uint64_t nel = 1;
                    for (uint64_t d : t.dims) nel *= d;
                    f32buf.resize((size_t) nel);
                    own::cpu::traits::to_float(t.ggml_type, hbuf.data(), f32buf.data(), (int64_t) nel);
                    dt.ggml_type = 0;
                    dt.nbytes = nel * sizeof(float);
                    dt.ptr = alloc_in_pool(dt.nbytes);
                    if (!dt.ptr) { err = "Dspark: VRAM OOM loading " + t.name; return false; }
                    q_->memcpy(dt.ptr, f32buf.data(), (size_t) dt.nbytes).wait();
                } else {
                    dt.ggml_type = t.ggml_type;
                    dt.nbytes = t.nbytes;
                    dt.ptr = alloc_in_pool(dt.nbytes);
                    if (!dt.ptr) { err = "Dspark: VRAM OOM loading " + t.name; return false; }
                    if (dt.nbytes > 0) q_->memcpy(dt.ptr, hbuf.data(), (size_t) dt.nbytes).wait();
                }
            }
            tensors_[t.name] = std::move(dt);
        }
        if (fast_ok) {
            fast_db.flush();
            q_->wait();
        }

        // Phase XT-6 Track 2: Cache direct DevTensor* pointers per layer to eliminate ~60 string/hash lookups per round.
        layer_ptrs_.assign(hp_.n_layers, DsparkLayerPtrs{});
        for (uint32_t il = 0; il < hp_.n_layers; ++il) {
            const std::string pfx = "blk." + std::to_string(il) + ".";
            DsparkLayerPtrs& lp = layer_ptrs_[il];
            lp.hc_attn_fn = find_t(pfx + "hc_attn_fn.weight");
            lp.hc_attn_base = find_t(pfx + "hc_attn_base.weight");
            lp.hc_attn_scale = find_t(pfx + "hc_attn_scale.weight");
            lp.attn_norm = find_t(pfx + "attn_norm.weight");
            lp.attn_q_a = find_t(pfx + "attn_q_a.weight");
            lp.attn_q_a_norm = find_t(pfx + "attn_q_a_norm.weight");
            lp.attn_q_b = find_t(pfx + "attn_q_b.weight");
            lp.attn_kv = find_t(pfx + "attn_kv.weight");
            lp.attn_kv_a_norm = find_t(pfx + "attn_kv_a_norm.weight");
            lp.attn_qkv_fused = fused_qkv_layers[il];
            lp.attn_sinks = find_t(pfx + "attn_sinks.weight");
            lp.attn_output_a = find_t(pfx + "attn_output_a.weight");
            lp.attn_output_b = find_t(pfx + "attn_output_b.weight");
            lp.hc_ffn_fn = find_t(pfx + "hc_ffn_fn.weight");
            lp.hc_ffn_base = find_t(pfx + "hc_ffn_base.weight");
            lp.hc_ffn_scale = find_t(pfx + "hc_ffn_scale.weight");
            lp.ffn_norm = find_t(pfx + "ffn_norm.weight");
            lp.ffn_gate_shexp = find_t(pfx + "ffn_gate_shexp.weight");
            lp.ffn_up_shexp = find_t(pfx + "ffn_up_shexp.weight");
            lp.ffn_down_shexp = find_t(pfx + "ffn_down_shexp.weight");
            lp.ffn_gate_inp = find_t(pfx + "ffn_gate_inp.weight");
            lp.exp_probs_b = find_t(pfx + "exp_probs_b.bias");
            lp.ffn_gate_exps = find_t(pfx + "ffn_gate_exps.weight");
            lp.ffn_up_exps = find_t(pfx + "ffn_up_exps.weight");
            lp.ffn_down_exps = find_t(pfx + "ffn_down_exps.weight");
        }
        t_fc_ = find_t("fc.weight");
        t_enc_norm_ = find_t("enc.output_norm.weight");
        t_output_norm_ = find_t("output_norm.weight");
        t_mw1_ = find_t("markov_w1.weight");
        t_mw2_ = find_t("markov_w2.weight");
        t_conf_proj_ = find_t("conf_proj.weight");
        return true;
    }

    bool alloc_scratch(std::string& err) {
        using namespace archi_own::ds4_sycl;
        const uint32_t D = hp_.d_model;
        const uint32_t HC = hp_.hc_count;
        const uint32_t B = (std::max)(8u, hp_.block_size);
        inj_cap_ = 32u;

        // RoPE inv_freq table (plain base=10000, no YaRN)
        std::vector<double> r0_d;
        archi_own::ds4_math::rope_build_inv_freq(hp_.rope_dim, hp_.rope_freq_base, false, 1.0f, 0.0f, 32.0f, 1.0f, r0_d);
        std::vector<float> r0_f(r0_d.begin(), r0_d.end());
        dev_inv_freq_ = sycl::malloc_device<float>(r0_f.size(), *q_);
        if (!dev_inv_freq_) { err = "Dspark: VRAM OOM inv_freq"; return false; }
        q_->memcpy(dev_inv_freq_, r0_f.data(), r0_f.size() * sizeof(float)).wait();
        vram_bytes_ += r0_f.size() * sizeof(float);

        // 3-layer SWA rings (cap = 256 >= swa_window + block_size)
        const uint32_t ring_cap = (std::max<uint32_t>)(256u, hp_.swa_window + 32u);
        swa_rings_.resize(hp_.n_layers);
        for (uint32_t il = 0; il < hp_.n_layers; ++il) {
            if (!swa_rings_[il].alloc(*q_, ring_cap)) { err = "Dspark: VRAM OOM SWA ring"; return false; }
            q_->memset(swa_rings_[il].data, 0, (size_t) ring_cap * hp_.d_kv * sizeof(float));
            vram_bytes_ += (uint64_t) ring_cap * hp_.d_kv * sizeof(float);
        }

        auto alloc_f = [&](size_t n) -> float* {
            float* p = sycl::malloc_device<float>(n, *q_);
            if (p) vram_bytes_ += n * sizeof(float);
            return p;
        };
        auto alloc_i = [&](size_t n) -> int32_t* {
            int32_t* p = sycl::malloc_device<int32_t>(n, *q_);
            if (p) vram_bytes_ += n * sizeof(int32_t);
            return p;
        };

        dev_inj_g_ = alloc_f((size_t) inj_cap_ * D);
        dev_inj_kv_ = alloc_f((size_t) inj_cap_ * hp_.d_kv);
        dev_H_ = alloc_f((size_t) B * HC * D);
        dev_pre_prev_ = alloc_f((size_t) B * HC);
        dev_mix_pre_ = alloc_f((size_t) B * HC);
        dev_mix_post_ = alloc_f((size_t) B * HC);
        dev_mix_comb_ = alloc_f((size_t) B * HC * HC);
        dev_x_in_ = alloc_f((size_t) B * D);
        dev_h_norm_ = alloc_f((size_t) B * D);
        dev_sub_out_ = alloc_f((size_t) B * D);
        dev_qkv_tmp_ = alloc_f((size_t) B * (hp_.q_lora_rank + hp_.d_kv));
        // Phase XT-9B: Tiny Q8_1 SoA scratch for DSpark 3-layer drafter (8 * 16384 * 2 B = 256 KiB).
        const size_t dsp_q81_halfs = 8ull * 16384ull;
        if (dspark_q81_scratch_.alloc(*q_, dsp_q81_halfs, 8u)) {
            vram_bytes_ += dspark_q81_scratch_.bytes_allocated();
        }
        dev_qa_norm_ = alloc_f((size_t) B * hp_.q_lora_rank);
        dev_swa_chunk_ = alloc_f((size_t) B * hp_.d_kv);
        dev_q_buf_ = alloc_f((size_t) B * hp_.n_head * hp_.d_kv);
        dev_o_buf_ = alloc_f((size_t) B * hp_.n_head * hp_.d_kv);
        dev_oa_buf_ = alloc_f((size_t) B * hp_.o_group_count * hp_.o_lora_rank);
        dev_grp_in_ = alloc_f((size_t) B * (hp_.n_head / hp_.o_group_count) * hp_.d_kv);
        dev_grp_out_ = alloc_f((size_t) B * hp_.o_lora_rank);
        dev_router_logits_ = alloc_f((size_t) B * hp_.n_expert);
        dev_router_ids_ = alloc_i((size_t) B * hp_.expert_used);
        dev_router_wts_ = alloc_f((size_t) B * hp_.expert_used);
        dev_exp_x_ = alloc_f((size_t) B * D);
        dev_exp_gate_ = alloc_f((size_t) B * hp_.d_ff);
        dev_exp_up_ = alloc_f((size_t) B * hp_.d_ff);
        dev_exp_out_ = alloc_f((size_t) B * D);
        dev_exp_tok_ids_ = alloc_i(B);
        dev_exp_tok_wts_ = alloc_f(B);
        dev_conf_inp_ = alloc_f((size_t) B * D);
        dev_base_logits_ = alloc_f((size_t) B * vocab_size_);
        dev_w1_prev_ = alloc_f(hp_.markov_rank);
        dev_prev_tok_ = alloc_i(1);
        dev_draft_toks_ = alloc_i(B);
        dev_confs_ = alloc_f(B);
        dev_arg_vals_ = alloc_f(kArgmaxGroups);
        dev_arg_ids_ = alloc_i(kArgmaxGroups);

        bool any_packed = false;
        size_t max_exp_stride = 0u;
        for (const auto& pe : packed_exps_) {
            if (pe.ptr != nullptr) {
                any_packed = true;
                if (pe.exp_stride > max_exp_stride) max_exp_stride = pe.exp_stride;
            }
        }
        if (any_packed) {
            dev_exp_tasks_ = sycl::malloc_device<archi_own::ds4_sycl::Ds4ExpertTaskDesc>(kMaxDsparkBatchTasks, *q_);
            h_pin_exp_tasks_ = sycl::malloc_host<archi_own::ds4_sycl::Ds4ExpertTaskDesc>(kMaxDsparkBatchTasks, *q_);
            if (dev_exp_tasks_) vram_bytes_ += (uint64_t) kMaxDsparkBatchTasks * sizeof(archi_own::ds4_sycl::Ds4ExpertTaskDesc);
            dev_batched_act_ = alloc_f((size_t) kMaxDsparkBatchHits * hp_.d_ff);
            dev_batched_out_ = alloc_f((size_t) kMaxDsparkBatchHits * D);
            if (!dev_exp_tasks_ || !h_pin_exp_tasks_ || !dev_batched_act_ || !dev_batched_out_) {
                err = "Dspark: VRAM/USM OOM allocating batched expert scratch";
                return false;
            }
            if (experts_in_host_ && host_dma_staging_ && max_exp_stride > 0u) {
                const uint64_t stage_bytes = (uint64_t) kMaxDsparkBatchTasks * (uint64_t) max_exp_stride;
                dev_exp_host_stage_ = sycl::malloc_device<uint8_t>(stage_bytes, *q_);
                if (!dev_exp_host_stage_) {
                    err = "Dspark: VRAM OOM allocating active-only host DMA staging buffer";
                    return false;
                }
                vram_bytes_ += stage_bytes;
            }
        }
        // Phase XT-6 Track 2 + XT-8A: Pre-allocated Pinned Host USM & Device USM control block for zero-sync graph replay.
        d_dspark_ctrl_ = sycl::malloc_device<archi_own::ds4_tree::DsparkStepCtrl>(1u, *q_);
        if (d_dspark_ctrl_) vram_bytes_ += sizeof(archi_own::ds4_tree::DsparkStepCtrl);
        h_pin_dspark_ctrl_ = sycl::malloc_host<archi_own::ds4_tree::DsparkStepCtrl>(1u, *q_);
        h_pin_H_ = sycl::malloc_host<float>((size_t) B * HC * D, *q_);
        h_pin_pre_ = sycl::malloc_host<float>((size_t) B * HC, *q_);
        h_pin_prev_tok_ = sycl::malloc_host<int32_t>(1, *q_);
        h_pin_toks_ = sycl::malloc_host<int32_t>(B, *q_);
        h_pin_confs_ = sycl::malloc_host<float>(B, *q_);
        h_pin_rids_ = sycl::malloc_host<int32_t>((size_t) B * hp_.expert_used, *q_);
        h_pin_rwts_ = sycl::malloc_host<float>((size_t) B * hp_.expert_used, *q_);
        q_->wait();

        if (!dev_inj_g_ || !dev_H_ || !dev_q_buf_ || !dev_base_logits_ || !dev_arg_ids_ ||
            !h_pin_H_ || !h_pin_pre_ || !h_pin_prev_tok_ || !h_pin_toks_ || !h_pin_confs_ ||
            !h_pin_rids_ || !h_pin_rwts_) {
            err = "Dspark: VRAM/Pinned-USM OOM allocating scratch buffers";
            return false;
        }
        return true;
    }

    sycl::queue* q_ = nullptr;
    DsparkGgufMeta meta_{};
    DsparkHyperParams hp_{};
    const uint8_t* tok_embd_host_ = nullptr;
    int32_t tok_embd_type_ = 0;
    size_t tok_embd_row_bytes_ = 0;
    const uint8_t* output_dev_ = nullptr;
    int32_t output_type_ = 0;
    size_t output_row_bytes_ = 0;
    uint32_t vocab_size_ = 0;
    uint32_t inj_cap_ = 32u;

    struct PackedLayerExperts {
        uint8_t* ptr = nullptr;
        int32_t gu_type = 0;
        int32_t d_type = 0;
        size_t gu_rb = 0;
        size_t d_rb = 0;
        size_t up_off = 0;
        size_t down_off = 0;
        size_t exp_stride = 0;
    };
    static constexpr uint32_t kMaxDsparkBatchTasks = 16u;
    static constexpr uint32_t kMaxDsparkBatchHits = 24u;

    struct DsparkLayerPtrs {
        const DevTensor* hc_attn_fn = nullptr;
        const DevTensor* hc_attn_base = nullptr;
        const DevTensor* hc_attn_scale = nullptr;
        const DevTensor* attn_norm = nullptr;
        const DevTensor* attn_q_a = nullptr;
        const DevTensor* attn_q_a_norm = nullptr;
        const DevTensor* attn_q_b = nullptr;
        const DevTensor* attn_kv = nullptr;
        const DevTensor* attn_kv_a_norm = nullptr;
        DevTensor attn_qkv_fused{};
        const DevTensor* attn_sinks = nullptr;
        const DevTensor* attn_output_a = nullptr;
        const DevTensor* attn_output_b = nullptr;
        const DevTensor* hc_ffn_fn = nullptr;
        const DevTensor* hc_ffn_base = nullptr;
        const DevTensor* hc_ffn_scale = nullptr;
        const DevTensor* ffn_norm = nullptr;
        const DevTensor* ffn_gate_shexp = nullptr;
        const DevTensor* ffn_up_shexp = nullptr;
        const DevTensor* ffn_down_shexp = nullptr;
        const DevTensor* ffn_gate_inp = nullptr;
        const DevTensor* exp_probs_b = nullptr;
        const DevTensor* ffn_gate_exps = nullptr;
        const DevTensor* ffn_up_exps = nullptr;
        const DevTensor* ffn_down_exps = nullptr;
    };

    std::unordered_map<std::string, DevTensor> tensors_;
    std::vector<DsparkLayerPtrs> layer_ptrs_;
    const DevTensor* t_fc_ = nullptr;
    const DevTensor* t_enc_norm_ = nullptr;
    const DevTensor* t_output_norm_ = nullptr;
    const DevTensor* t_mw1_ = nullptr;
    const DevTensor* t_mw2_ = nullptr;
    const DevTensor* t_conf_proj_ = nullptr;
    std::vector<PackedLayerExperts> packed_exps_;
    std::vector<uint8_t*> weight_slabs_;
    std::vector<uint8_t*> host_weight_slabs_;
    uint8_t* dev_exp_host_stage_ = nullptr;
    std::vector<archi_own::ds4_sycl::SwaRingBuffer> swa_rings_;
    uint64_t vram_bytes_ = 0;
    uint64_t host_pinned_bytes_ = 0;
    bool experts_in_host_ = false;
    bool host_dma_staging_ = false;
    bool open_ = false;

    float* dev_inv_freq_ = nullptr;
    float* dev_inj_g_ = nullptr;
    float* dev_inj_kv_ = nullptr;
    float* dev_H_ = nullptr;
    float* dev_pre_prev_ = nullptr;
    float* dev_mix_pre_ = nullptr;
    float* dev_mix_post_ = nullptr;
    float* dev_mix_comb_ = nullptr;
    float* dev_x_in_ = nullptr;
    float* dev_h_norm_ = nullptr;
    float* dev_sub_out_ = nullptr;
    float* dev_qkv_tmp_ = nullptr;
    float* dev_qa_norm_ = nullptr;
    float* dev_swa_chunk_ = nullptr;
    float* dev_q_buf_ = nullptr;
    float* dev_o_buf_ = nullptr;
    float* dev_oa_buf_ = nullptr;
    float* dev_grp_in_ = nullptr;
    float* dev_grp_out_ = nullptr;
    float* dev_router_logits_ = nullptr;
    int32_t* dev_router_ids_ = nullptr;
    float* dev_router_wts_ = nullptr;
    float* dev_exp_x_ = nullptr;
    float* dev_exp_gate_ = nullptr;
    float* dev_exp_up_ = nullptr;
    float* dev_exp_out_ = nullptr;
    int32_t* dev_exp_tok_ids_ = nullptr;
    float* dev_exp_tok_wts_ = nullptr;
    archi_own::ds4_sycl::Ds4ExpertTaskDesc* dev_exp_tasks_ = nullptr;
    archi_own::ds4_sycl::Ds4ExpertTaskDesc* h_pin_exp_tasks_ = nullptr;
    float* dev_batched_act_ = nullptr;
    float* dev_batched_out_ = nullptr;
    float* dev_conf_inp_ = nullptr;
    float* dev_base_logits_ = nullptr;
    float* dev_w1_prev_ = nullptr;
    int32_t* dev_prev_tok_ = nullptr;
    int32_t* dev_draft_toks_ = nullptr;
    float* dev_confs_ = nullptr;
    float* dev_arg_vals_ = nullptr;
    int32_t* dev_arg_ids_ = nullptr;
    float* dev_debug_logits_ = nullptr;
    float* h_pin_draft_logits_ = nullptr;
    float* h_pin_H_ = nullptr;
    float* h_pin_pre_ = nullptr;
    int32_t* h_pin_prev_tok_ = nullptr;
    int32_t* h_pin_toks_ = nullptr;
    float* h_pin_confs_ = nullptr;
    int32_t* h_pin_rids_ = nullptr;
    float* h_pin_rwts_ = nullptr;
    archi_own::ds4_tree::DsparkStepCtrl* d_dspark_ctrl_ = nullptr;
    archi_own::ds4_tree::DsparkStepCtrl* h_pin_dspark_ctrl_ = nullptr;
    bool dspark_graph_enabled_ = true;
    bool dspark_graph_ok_ = false;
    bool dspark_xmx_enabled_ = false;
    bool dspark_moe_opt_enabled_ = true;
    bool dspark_dense_opt_enabled_ = true;
    bool dspark_verify_dp4a_enabled_ = true;
    bool dspark_verify_fp32_sg16_enabled_ = true;
    archi_own::ds4_sycl::Ds4XmxScratch dspark_q81_scratch_{};
    uint32_t dspark_step_seq_ = 0u;
#if ARCHI_DS4_HAS_SYCL_GRAPH
    std::array<std::optional<sycl::ext::oneapi::experimental::command_graph<
        sycl::ext::oneapi::experimental::graph_state::executable>>, 9> dspark_graphs_;
#endif
    sycl::event embed_h2d_ev_{};
};

}  // namespace archi_own::ds4_dspark
