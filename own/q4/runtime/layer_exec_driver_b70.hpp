// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/runtime/layer_exec_driver_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/layer_exec_driver_b70.hpp - ArcHitecture M7-8 (Track B3a): the host-side layer execution orchestration
// (gdn_layer, qsa_layer, the MoE block, embed / lm_head, block_layer_pre / post, the PLE token helpers, qsa_state_init / zero),
// moved unchanged out of src/core/layer.cpp.  Header only, C++20, no engine or device-runtime include: `O` is the static
// dispatch ops struct (the engine's types, kernels, flags and layer-local helpers, forwarded by name), the same pattern as
// own/runtime/layer_driver_b70.hpp and prefill_driver_b70.hpp.  Zero overhead: one instantiation, every call inlined.
#pragma once

#include "../../runtime/layer_driver_b70.hpp"
#include "../../runtime/layer_layout_b70.hpp"
#include "../../runtime/env_b70.hpp"
#include "archi/kernels/shared_expert.hpp"   // Wave 4a D1-3: shared_expert_native_bf16() (the layer table `O` does not forward it)

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <string>

namespace archi_own::layer_exec_driver_b70 {
namespace ll = archi_own::layer_layout_b70;
namespace ld = archi_own::layer_driver_b70;

inline constexpr int Q8K_BYTES_PER_BLOCK = 292;
inline constexpr int Q8K_ELEMS_PER_BLOCK = 256;
inline constexpr float RMS_EPS = 1e-6f;
inline constexpr int TPR = 32;
inline const std::string EMBEDDING_NAME = "token_embd.weight";
using Planes = ld::PlanePtrs;

template <class O>
inline void dump_slot(float* dump, const typename O::ModelGeometry& g, int64_t layer, const float* src, uint64_t off,
                      uint64_t n, void* stream) {
    if (dump == nullptr || src == nullptr || n == 0) return;
    O::gpu_copy_async(dump + (size_t) layer * ld::dump_stride_floats(O::to_ll_geom(g)) + off,
                      src, n * sizeof(float), stream);
}

template <class O>
inline void dump_half(const typename O::BlockBuffers& bb, const typename O::ModelGeometry& g, int64_t layer, const float* src,
                      uint64_t off, uint64_t n, void* stream) {
    dump_slot<O>(bb.dump, g, layer, src, off, n, stream);
}

template <class O>
inline bool sform_of(const typename O::WeightRef& r, typename O::SForm& f, const std::string& name, std::string& err) {
    if (!r.quantized()) {
        err = name + " is not a quantized tensor, so it has no S-form";
        return false;
    }
    f.code_bits = r.code_bits;
    f.code_bias = r.code_bias;
    f.group_elems = r.group_elems;
    using CB = typename O::k_Codebook;
    f.codebook = r.codebook_iq4nl ? CB::Iq4Nl : CB::Affine;
    f.has_offset = r.has_offset;
    f.act_kind = r.act_kind;
    return true;
}

template <class O>
inline bool plane_ptrs(const typename O::WeightRef& r, const std::string& name, Planes& out, std::string& err) {
    ld::PlaneDesc desc;
    desc.data = r.data;
    desc.bytes = r.bytes;
    desc.codes_bytes = r.codes_bytes;
    desc.scales_bytes = r.scales_bytes;
    desc.offset_bytes = r.offset_bytes;
    desc.code_bits = r.code_bits;
    desc.has_offset = r.has_offset;
    return ld::validate_and_split_planes(desc, name, out, err);
}

template <class O>
inline void project_bf16(const float* x, const uint16_t* x_bf16, const uint16_t* weights, float* out, int64_t n_in, int64_t n_out, bool split, void* stream) {
    if (O::native_bf16_projections) O::k_bf16_gemv_fp32_mmvf(x, weights, out, n_in, n_out, stream);
    else if (split) O::k_bf16_gemv_split(x_bf16, weights, out, n_in, n_out, TPR, stream);
    else O::k_bf16_gemv(x_bf16, weights, out, n_in, n_out, stream);
}

template <class O>
inline bool gemv_quantized(const typename O::WeightRef& w, const Planes& p, const typename O::SForm& f, const uint8_t* x80, const uint8_t* xq8k, float* y, int64_t n_in, int64_t n_out, const std::string& name, void* stream, std::string& err, const float* x_f32 = nullptr, bool x_q8_1_ready = false) {
    if (w.native_data) {
        if (!x_f32 || !w.native_q8_1 || !stream || n_in != w.ne0 || n_out != w.ne1) {
            err = name + ": native projection requires matching FP32 input and session scratch";
            return false;
        }
        try {
            if (!x_q8_1_ready) O::k_native_quantize_q8_1(x_f32, w.native_q8_1, (int) n_in, 1, stream);
            O::k_native_mmvq(w.native_type, w.native_data, w.native_q8_1, y, (int) n_in, (int) n_out, 1, stream);
        } catch (const std::exception& error) {
            err = name + ": " + error.what();
            return false;
        }
        return true;
    }
    if ((w.code_bits == 2 || !w.wants_q8k()) ? !x80 : !xq8k) {
        err = name + ": missing canonical quantized activation";
        return false;
    }
    if (w.code_bits == 2) {
        if (w.has_offset || p.offset != nullptr) {
            err = name + ": an S2 form must have no offset plane";
            return false;
        }
        if (w.group_elems != 64 || w.code_bias != -1) {
            err = name + ": an S2 form must be group 64 with bias -1, this one is group " +
                  std::to_string(w.group_elems) + " with bias " + std::to_string(w.code_bias);
            return false;
        }
        O::k_s2_gemv_q8(x80, p.codes, p.scales, y, n_in, n_out, TPR, stream);
        return true;
    }
    if (!w.wants_q8k()) {
        O::k_s_gemv_q8_0_split(x80, p.codes, p.scales, p.offset, y, n_in, n_out, f, stream);
        return true;
    }
    O::k_s_gemv_q8k_split(xq8k, p.codes, p.scales, p.offset, y, n_in, n_out, f, stream);
    return true;
}

template <class O>
inline bool gdn_layer(const typename O::WeightTable& tables, const typename O::ModelGeometry& g, int64_t layer, const typename O::GdnBuffers& b, const float* mixed, float* out, void* stream, std::string& err) {
    using WeightRef = typename O::WeightRef;
    using LayerView = typename O::LayerView;
    using SForm = typename O::SForm;
    using GdnShapes = typename O::GdnShapes;
    using GpuStream = typename O::gpu_Stream;
    const LayerView v(tables, layer);
    const int64_t C = g.ssm_conv_channels;
    const WeightRef* w_qkv = v.get("attn_qkv.weight");
    const WeightRef* w_gate = v.get("attn_gate.weight");
    const WeightRef* w_out = v.get("ssm_out.weight");
    const WeightRef* w_alpha = v.get("ssm_alpha.weight");
    const WeightRef* w_beta = v.get("ssm_beta.weight");
    const WeightRef* w_conv = v.get("ssm_conv1d.weight");
    const WeightRef* w_norm = v.get("ssm_norm.weight");
    const WeightRef* w_dt = v.get("ssm_dt.bias");
    const WeightRef* w_a = v.get("ssm_a");
    const char* missing = !w_qkv ? "attn_qkv.weight" : !w_gate ? "attn_gate.weight"
                          : !w_out ? "ssm_out.weight" : !w_alpha ? "ssm_alpha.weight"
                          : !w_beta ? "ssm_beta.weight" : !w_conv ? "ssm_conv1d.weight"
                          : !w_norm ? "ssm_norm.weight" : !w_dt ? "ssm_dt.bias"
                          : !w_a ? "ssm_a" : nullptr;
    if (missing) { err = v.name(missing) + " is missing"; return false; }

    const float* conv_kernel = (const float*) w_conv->data;
    const float* ssm_norm = (const float*) w_norm->data;
    const float* dt = (const float*) w_dt->data;
    const float* ssm_a = (const float*) w_a->data;

    SForm f_qkv, f_gate, f_out;
    if (!sform_of<O>(*w_qkv, f_qkv, v.name("attn_qkv.weight"), err)) return false;
    if (!sform_of<O>(*w_gate, f_gate, v.name("attn_gate.weight"), err)) return false;
    if (!sform_of<O>(*w_out, f_out, v.name("ssm_out.weight"), err)) return false;
    Planes p_qkv, p_gate, p_out;
    if (!plane_ptrs<O>(*w_qkv, v.name("attn_qkv.weight"), p_qkv, err)) return false;
    if (!plane_ptrs<O>(*w_gate, v.name("attn_gate.weight"), p_gate, err)) return false;
    if (!plane_ptrs<O>(*w_out, v.name("ssm_out.weight"), p_out, err)) return false;

    GpuStream st = stream;

    O::st_begin(layer, 8, stream);
    if (!w_qkv->native_data || !w_gate->native_data) {
        O::k_quantize_q8_K(mixed, b.x_q8k, g.n_embd, stream);
        O::k_quantize_q8_0(mixed, b.x_q8_0, g.n_embd, stream);
    }
    O::st_end(layer, 8, stream);

    O::st_begin(layer, 9, stream);
    if (!gemv_quantized<O>(*w_qkv, p_qkv, f_qkv, b.x_q8_0, b.x_q8k, b.qkv, g.n_embd, C,
                        v.name("attn_qkv.weight"), stream, err, mixed)) return false;
    O::st_end(layer, 9, stream);

    O::st_begin(layer, 10, stream);
    const bool fused_pre = O::g_fused_gdn && O::k_native_gdn_enabled() && O::native_bf16_projections &&
                           g.ssm_d_conv == 4 && g.ssm_state_size == 128;
    if (fused_pre) {
        O::k_fused_gdn_conv_l2(b.conv_state, b.qkv, conv_kernel, b.h, (int) C, (int) (2 * g.ssm_k_heads), RMS_EPS, stream);
    } else {
        try {
            if (O::k_native_gdn_enabled()) O::k_native_gdn_conv_silu(b.conv_state, b.qkv, conv_kernel, b.conv_out, b.h, C, g.ssm_d_conv, stream);
            else {
                O::k_gdn_conv_step(b.conv_state, b.qkv, conv_kernel, b.conv_out, C, g.ssm_d_conv, stream);
                O::gpu_copy_async(b.h, b.conv_out, (size_t) C * 4, st);
                O::k_silu_inplace(b.h, C, stream);
            }
        } catch (const std::exception& error) { err = v.name("gdn_conv_silu") + ": " + error.what(); return false; }
    }
    O::st_end(layer, 10, stream);

    O::st_begin(layer, 11, stream);
    const int64_t qk = g.ssm_state_size * g.ssm_k_heads;
    if (!fused_pre) {
        try {
            if (O::k_native_gdn_enabled()) {
                O::k_native_gdn_l2_norm(b.h, g.ssm_k_heads, g.ssm_state_size, RMS_EPS, stream);
                O::k_native_gdn_l2_norm(b.h + qk, g.ssm_k_heads, g.ssm_state_size, RMS_EPS, stream);
            } else {
                O::k_gdn_l2_norm(b.h, g.ssm_k_heads, g.ssm_state_size, RMS_EPS, stream);
                O::k_gdn_l2_norm(b.h + qk, g.ssm_k_heads, g.ssm_state_size, RMS_EPS, stream);
            }
        } catch (const std::exception& error) { err = v.name("gdn_l2_norm") + ": " + error.what(); return false; }
    }
    if (!O::k_native_gdn_enabled()) O::k_scale_inplace(b.h, qk, 1.0f / std::sqrt((float) g.ssm_state_size), stream);
    O::st_end(layer, 11, stream);

    O::st_begin(layer, 12, stream);
    if (fused_pre) {
        O::k_fused_gdn_ab(mixed, (const uint16_t*) w_alpha->data, (const uint16_t*) w_beta->data, dt, ssm_a,
                     b.gate, b.beta, (int) g.n_embd, (int) g.ssm_v_heads, stream);
    } else {
        if (!O::native_bf16_projections) O::k_f32_to_bf16_bulk(mixed, b.x_bf16, g.n_embd, stream);
        project_bf16<O>(mixed, b.x_bf16, (const uint16_t*) w_alpha->data, b.alpha, g.n_embd, g.ssm_v_heads, true, stream);
        project_bf16<O>(mixed, b.x_bf16, (const uint16_t*) w_beta->data, b.beta, g.n_embd, g.ssm_v_heads, true, stream);
        try {
            if (O::k_native_gdn_enabled()) {
                O::k_native_gdn_beta_gate(b.beta, g.ssm_v_heads, stream);
                O::k_native_gdn_gate(b.alpha, dt, ssm_a, b.gate, g.ssm_v_heads, stream);
            } else {
                O::k_gdn_beta_gate(b.beta, g.ssm_v_heads, stream);
                O::k_gdn_gate(b.alpha, dt, ssm_a, b.gate, 1, g.ssm_v_heads, stream);
            }
        } catch (const std::exception& error) { err = v.name("gdn_gate") + ": " + error.what(); return false; }
    }
    O::st_end(layer, 12, stream);

    O::st_begin(layer, 13, stream);
    GdnShapes gs{g.ssm_state_size, g.ssm_k_heads, g.ssm_v_heads};
    const bool fused_gdn = O::g_fused_gdn && O::k_native_gdn_enabled() && g.ssm_state_size == 128;
    if (!fused_gdn) {
        try {
            if (O::k_native_gdn_enabled()) O::k_native_gdn_step(b.state, b.h, b.h + qk, b.h + 2 * qk, b.gate, b.beta, b.o, gs, stream);
            else O::k_gdn_step(b.state, b.h, b.h + qk, b.h + 2 * qk, b.gate, b.beta, b.o, gs, stream);
        } catch (const std::exception& error) { err = v.name("gdn_step") + ": " + error.what(); return false; }
    }
    O::st_end(layer, 13, stream);

    O::st_begin(layer, 14, stream);
    if (!gemv_quantized<O>(*w_gate, p_gate, f_gate, b.x_q8_0, b.x_q8k, b.z, g.n_embd, g.ssm_value_dim,
                        v.name("attn_gate.weight"), stream, err, mixed,
                        w_qkv->native_data != nullptr && w_gate->native_data != nullptr)) return false;
    try {
        if (fused_gdn) {
            O::k_fused_gdn_step_norm(b.state, b.h, b.h + qk, b.h + 2 * qk, b.gate, b.beta, b.z, ssm_norm, RMS_EPS, b.y,
                                (int) g.ssm_k_heads, (int) g.ssm_v_heads, stream);
        } else if (O::k_native_gdn_enabled()) {
            O::k_native_gdn_out_norm(b.o, b.z, ssm_norm, b.y, g.ssm_v_heads, g.ssm_state_size, RMS_EPS, stream);
        } else {
            O::k_gdn_out_norm(b.o, b.z, ssm_norm, b.y, g.ssm_v_heads, g.ssm_state_size, RMS_EPS, stream);
        }
    } catch (const std::exception& error) { err = v.name("gdn_out_norm") + ": " + error.what(); return false; }
    O::st_end(layer, 14, stream);

    O::st_begin(layer, 15, stream);
    if (!w_out->native_data) {
        O::k_quantize_q8_K(b.y, b.y_q8k, g.ssm_value_dim, stream);
        O::k_quantize_q8_0(b.y, b.y_q8_0, g.ssm_value_dim, stream);
    }
    if (!gemv_quantized<O>(*w_out, p_out, f_out, b.y_q8_0, b.y_q8k, out, g.ssm_value_dim, g.n_embd,
                        v.name("ssm_out.weight"), stream, err, b.y)) return false;
    O::st_end(layer, 15, stream);
    return true;
}

template <class O>
inline bool moe_route(const typename O::WeightTable& tables, const typename O::ModelGeometry& g, int64_t layer, int64_t k, const typename O::MoEBuffers& b, const float* x, void* stream, std::string& err, const typename O::Doorbell* db) {
    using WeightRef = typename O::WeightRef;
    using LayerView = typename O::LayerView;
    const LayerView v(tables, layer);
    const WeightRef* w_router = v.get("ffn_gate_inp.weight");
    if (w_router == nullptr) { err = v.name("ffn_gate_inp.weight") + " is missing"; return false; }
    if (k < 1 || k > 64) { err = "moe_route: k must be 1..64"; return false; }

    if (!O::native_bf16_projections) O::k_f32_to_bf16_bulk(x, b.x_bf16, g.n_embd, stream);
    project_bf16<O>(x, b.x_bf16, (const uint16_t*) w_router->data, b.logits, g.n_embd, g.n_expert, true, stream);

    if (O::k_native_router_enabled() && g.n_expert == 256 && k == 8) {
        try { O::k_native_router_top10(b.logits, b.ids, b.weights, stream); }
        catch (const std::exception& error) { err = v.name("router") + ": " + error.what(); return false; }
    } else {
        O::k_router_top10(b.logits, 1, (int) g.n_expert, (int) k, b.ids, b.weights, stream);
    }

    if (db != nullptr && O::g_publish_kernel) {
        O::k_doorbell_publish(x, b.ids, b.weights, g.n_embd, k,
                                          db->d_x_f, db->d_ids, db->d_weights, db->d_seq, stream);
    } else if (db != nullptr) {
        if (!O::gpu_copy_async(db->d_x_f, x, (size_t) g.n_embd * 4, stream) ||
            !O::gpu_copy_async(db->d_ids, b.ids, (size_t) k * 4, stream) ||
            !O::gpu_copy_async(db->d_weights, b.weights, (size_t) k * 4, stream)) {
            err = "moe_route: the doorbell handoff copy failed";
            return false;
        }
        O::k_doorbell_ring(db->d_seq, stream);
    }
    return true;
}

template <class O>
inline bool moe_shared(const typename O::WeightTable& tables, const typename O::ModelGeometry& g, int64_t layer, const typename O::MoEBuffers& b, const float* x, void* stream, std::string& err) {
    using WeightRef = typename O::WeightRef;
    using WeightKind = typename O::WeightKind;
    using LayerView = typename O::LayerView;
    using SForm = typename O::SForm;
    using NativeSharedWeights = typename O::NativeSharedWeights;
    const LayerView v(tables, layer);
    const WeightRef* w_ginp = v.get("ffn_gate_inp_shexp.weight");
    const WeightRef* w_sgate = v.get("ffn_gate_shexp.weight");
    const WeightRef* w_sup = v.get("ffn_up_shexp.weight");
    const WeightRef* w_sdown = v.get("ffn_down_shexp.weight");
    const char* missing = !w_ginp ? "ffn_gate_inp_shexp.weight" : !w_sgate ? "ffn_gate_shexp.weight"
                          : !w_sup ? "ffn_up_shexp.weight" : !w_sdown ? "ffn_down_shexp.weight" : nullptr;
    if (missing) { err = v.name(missing) + " is missing"; return false; }

    SForm f_gate, f_up, f_down;
    if (!sform_of<O>(*w_sgate, f_gate, v.name("ffn_gate_shexp.weight"), err)) return false;
    if (!sform_of<O>(*w_sup, f_up, v.name("ffn_up_shexp.weight"), err)) return false;
    if (!sform_of<O>(*w_sdown, f_down, v.name("ffn_down_shexp.weight"), err)) return false;
    Planes p_gate, p_up, p_down;
    if (!plane_ptrs<O>(*w_sgate, v.name("ffn_gate_shexp.weight"), p_gate, err)) return false;
    if (!plane_ptrs<O>(*w_sup, v.name("ffn_up_shexp.weight"), p_up, err)) return false;
    if (!plane_ptrs<O>(*w_sdown, v.name("ffn_down_shexp.weight"), p_down, err)) return false;

    if (w_ginp->kind != WeightKind::Bf16InF32) {
        err = v.name("ffn_gate_inp_shexp.weight") + " is engine form " +
              std::to_string((int) w_ginp->kind) + " (" + std::to_string(w_ginp->bytes) +
              " B); the scalar gate reads it as bf16, so it must be form 1 (" +
              std::to_string((uint64_t) g.n_embd * 2) + " B)";
        return false;
    }

    // Wave 4a D1-3 (ARCHI_Q4_D1_SHARED_F32, default on; "0" = off): with all three shared-expert projections native and the shared
    // expert's native-bf16 mode on, shared_expert() reads x only as `x_f32` (the projections' q8_1 and the f32 scalar gate); its
    // `x_bf16` is touched by scalar_gate alone, in the non-native branch.  So the f32 -> bf16 copy of the layer's input is dead work.
    static const bool d1_shared_f32 = [] {
        const char* v = archi::env::get("ARCHI_Q4_D1_SHARED_F32");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    const bool shared_x_f32_only = d1_shared_f32 && w_sgate->native_data && w_sup->native_data && w_sdown->native_data &&
                                   archi::kernels::shared_expert_native_bf16();
    if (!shared_x_f32_only) O::k_f32_to_bf16_bulk(x, b.x_bf16, g.n_embd, stream);
    if (!w_sgate->native_data || !w_sup->native_data) {
        O::k_quantize_q8_K(x, b.x_q8k, g.n_embd, stream);
        O::k_quantize_q8_0(x, b.x_q8_0, g.n_embd, stream);
    }
    NativeSharedWeights native;
    native.gate_type = w_sgate->native_type; native.gate_data = w_sgate->native_data;
    native.up_type = w_sup->native_type; native.up_data = w_sup->native_data;
    native.down_type = w_sdown->native_type; native.down_data = w_sdown->native_data;
    native.q8_1 = w_sgate->native_q8_1 ? w_sgate->native_q8_1 :
                  w_sup->native_q8_1 ? w_sup->native_q8_1 : w_sdown->native_q8_1;
    try {
        O::k_shared_expert(b.x_q8_0, b.x_q8k, b.x_bf16, f_gate, p_gate.codes, p_gate.scales, p_gate.offset,
                      f_up, p_up.codes, p_up.scales, p_up.offset, f_down, p_down.codes, p_down.scales,
                      p_down.offset, (const uint16_t*) w_ginp->data, b.sh_scratch, b.shared,
                      g.n_embd, g.n_ff, /*tpr=*/32, stream, x, &native);
    } catch (const std::exception& error) {
        err = v.name("shared_expert") + ": " + error.what();
        return false;
    }
    return true;
}

template <class O>
inline bool moe_combine_parts(const typename O::ModelGeometry& g, int64_t layer, int64_t k, const typename O::MoEBuffers& b, const float* parts, float* out, void* stream, std::string& err) {
    if (k < 1 || k > 64) { err = "moe_finish: k must be 1..64"; return false; }
    try {
        if (O::k_native_moe_combine_enabled()) O::k_native_moe_combine(parts, b.weights, b.shared, out, g.n_embd, k, stream);
        else O::k_moe_combine(parts, b.weights, b.shared, out, g.n_embd, k, stream);
    } catch (const std::exception& error) {
        err = "blk." + std::to_string(layer) + ".moe_combine" + ": " + error.what();
        return false;
    }
    return true;
}

template <class O>
inline bool moe_finish(const typename O::WeightTable& tables, const typename O::ModelGeometry& g, int64_t layer, int64_t k, const typename O::MoEBuffers& b, const float* x, const float* parts, float* out, void* stream, std::string& err) {
    if (k < 1 || k > 64) { err = "moe_finish: k must be 1..64"; return false; }
    if (!moe_shared<O>(tables, g, layer, b, x, stream, err)) return false;
    return moe_combine_parts<O>(g, layer, k, b, parts, out, stream, err);
}

template <class O>
inline bool moe_layer(const typename O::WeightTable& tables, const typename O::ModelGeometry& g, int64_t layer, int64_t k, const typename O::MoEBuffers& b, const float* x, const float* parts, float* out, void* stream, std::string& err, const typename O::Doorbell* db) {
    if (!moe_route<O>(tables, g, layer, k, b, x, stream, err, db)) return false;
    return moe_finish<O>(tables, g, layer, k, b, x, parts, out, stream, err);
}

template <class O>
inline bool layer_verify_compatible(std::string& why) {
    ll::LayerVerifyFlags f;
    f.native_bf16_projections = O::native_bf16_projections;
    f.fused_gr = O::g_fused_gr;
    f.fused_gdn = O::g_fused_gdn;
    f.native_gdn_enabled = O::k_native_gdn_enabled();
    f.fast_attn = O::g_fast_attn;
    f.native_flash_attn_short = O::native_flash_attn_short;
    f.fast_select = O::g_fast_select;
    f.native_qsa_indexer_enabled = O::k_native_qsa_indexer_enabled();
    return ll::check_layer_verify_compatible(f, why);
}

template <class O>
inline uint64_t qsa_state_init(const typename O::ModelGeometry& g, int64_t max_cells, void* base, typename O::QsaState& st, const typename O::QsaState* share_rope, int64_t ring_cells, bool sync) {
    using QsaState = typename O::QsaState;
    using KvStreamMap = typename O::KvStreamMap;
    ld::QsaStateInitOps ops;
    ops.alloc_host = [](void** p, size_t n, void*) { return O::gpu_alloc_host(p, n); };
    ops.device_pointer = [](void** d, void* h, void*) { return O::gpu_device_pointer(d, h); };
    ops.gpu_copy = [](void* dst, const void* src, size_t n, void*) { O::gpu_copy(dst, src, n); };
    ops.gpu_device_sync = [](void*) { return O::gpu_device_sync(); };
    ops.kv_block_bytes = [](const ll::QsaLayoutShapes& s, int fmt, void*) {
        return static_cast<uint64_t>(O::k_kv_block_bytes(O::from_ll_qsa_shapes(s), fmt));
    };
    ops.build_rope_table = [](int n_rot, int cells, float* hc, float* hs, void*) {
        O::k_build_rope_table(n_rot, O::k_rope_scaling(), cells, hc, hs);
    };
    ops.rope_table_set = [](const float* c_tab, const float* s_tab, int cells, void*) {
        O::k_rope_table_set(c_tab, s_tab, cells, O::k_rope_scaling());
    };
    ops.kv_stream_reset = [](void* map, void* stream, void*) {
        O::k_kv_stream_reset(*static_cast<KvStreamMap*>(map), stream);
    };
    ops.kv_ring_table = [](int32_t* tab, int64_t pages, int64_t slots, void* stream, void*) {
        O::k_kv_ring_table(tab, pages, slots, stream);
    };
    ops.kv_ctl_ints = O::k_kKvCtlInts;
    ops.step_count = O::k_kStepCount;
    ops.qsa_step_bytes = O::k_qsa_step_bytes();

    return ld::qsa_state_init_host(O::to_ll_geom(g), max_cells, base, st, share_rope, ring_cells, sync,
                                   O::to_ll_qsa_shapes(O::k_qsa_real_shapes()),
                                   O::current_kv_runtime_cfg(), O::make_ll_qsa_ops(),
                                   O::elastic_registry(), O::make_vmm_ops(), ops, O::g_kv_host_bytes,
                                   [](const QsaState& s) { return O::core_qsa_kv_format(s); });
}

template <class O>
inline void qsa_state_zero(const typename O::QsaState& st, const typename O::ModelGeometry& g, void* stream) {
    using KvStreamMap = typename O::KvStreamMap;
    const int64_t live_slots =
        ld::elastic_registry_live_slots(O::elastic_registry(), st.kv_elastic, st.n_slots, O::make_vmm_ops());
    ld::QsaZeroOps ops;
    ops.memset_async = [](void* dst, int v, size_t n, void* s, void*) { O::gpu_memset_async(dst, v, n, s); };
    ops.kv_stream_reset = [](const void* map, void* s, void*) {
        O::k_kv_stream_reset(*static_cast<const KvStreamMap*>(map), s);
    };
    ops.kv_q4_bytes_per_head = [](int head_dim, void*) {
        return static_cast<uint64_t>(O::k_kv_q4_bytes_per_head(head_dim));
    };
    ops.kv_q8_group = O::k_KV_Q8_GROUP;
    ld::qsa_state_zero_host(st, O::to_ll_qsa_shapes(O::qsa_shapes(g)), live_slots, stream, ops);
}

template <class O>
inline bool qsa_layer(const typename O::WeightTable& tables, const typename O::ModelGeometry& g, int64_t layer, int64_t pos, int32_t pos_base, const typename O::QsaState& st, const typename O::QsaBuffers& b, const float* x, float* out, void* stream, std::string& err, float* dump) {
    using WeightRef = typename O::WeightRef;
    using WeightKind = typename O::WeightKind;
    using LayerView = typename O::LayerView;
    using SForm = typename O::SForm;
    using QsaShapes = typename O::QsaShapes;
    using QsaIndexerBuffers = typename O::QsaIndexerBuffers;
    using KvHostPools = typename O::KvHostPools;
    using QsaAttnPools = typename O::QsaAttnPools;
    const QsaShapes s = O::qsa_shapes(g);
    const LayerView v(tables, layer);
    if ((int64_t) pos_base + pos >= st.max_cells || pos_base < 0) {
        err = "qsa_layer: position " + std::to_string((long long) pos_base + pos) +
              " is outside the RoPE table (" + std::to_string((long long) st.max_cells) + " rows)";
        return false;
    }
    const int64_t cap = O::k_qsa_selection_width(O::k_kTopkMaxCells, s);
    // Wave 5a D1-2 (ARCHI_Q4_D1_NORM_ROPE, default on; "0" = off): fuse Q/K RMSNorm + NeoX RoPE (and Q split copy from q_full)
    // via existing native_qsa_rms_norm_rope kernel (zero new SPIR-V / ContractionOff).
    static const bool d1_norm_rope = [] {
        const char* env_v = archi::env::get("ARCHI_Q4_D1_NORM_ROPE");
        return env_v == nullptr || std::strcmp(env_v, "0") != 0;
    }();
    const auto normalize_rotate = [&](float* data, const WeightRef* norm, int rows, int cols) {
        try {
            if (d1_norm_rope && O::k_native_qsa_enabled() && O::k_native_rope_enabled() &&
                O::k_native_norm_rope_usable(cols, (int) s.n_rot)) {
                O::k_native_qsa_rms_norm_rope(data, cols, (const float*) norm->data, data, rows, cols, (int) s.n_rot,
                                              RMS_EPS, O::k_rope_scaling(), st.pos_dev, stream);
                return true;
            }
            if (O::k_native_qsa_enabled()) O::k_native_qsa_rms_norm_weighted(data, (const float*) norm->data, data, cols, rows, RMS_EPS, stream);
            else O::k_rms_norm_weighted(data, (const float*) norm->data, rows, cols, RMS_EPS, stream);
            if (O::k_native_rope_enabled()) O::k_native_rope_apply(data, data, rows, cols, (int) s.n_rot, O::k_rope_scaling(), st.pos_dev, stream);
            else O::k_rope_neox_apply(data, data, rows, cols, (int) s.n_rot, st.cos_tab, st.sin_tab, st.pos_dev, stream);
            return true;
        } catch (const std::exception& error) {
            err = v.name("qsa_norm_rope") + ": " + error.what();
            return false;
        }
    };

    const WeightRef* w_idxk = v.get("indexer.k_proj.weight");
    const WeightRef* w_attnq = v.get("attn_q.weight");
    const WeightRef* w_attnk = v.get("attn_k.weight");
    const WeightRef* w_attnv = v.get("attn_v.weight");
    const WeightRef* w_attno = v.get("attn_output.weight");
    const WeightRef* w_idxq = v.get("indexer.q_proj.weight");
    const WeightRef* w_qn = v.get("attn_q_norm.weight");
    const WeightRef* w_kn = v.get("attn_k_norm.weight");
    const WeightRef* w_iqn = v.get("indexer.q_norm.weight");
    const WeightRef* w_ikn = v.get("indexer.k_norm.weight");
    const char* missing = !w_idxk ? "indexer.k_proj.weight" : !w_attnq ? "attn_q.weight"
                          : !w_attnk ? "attn_k.weight" : !w_attnv ? "attn_v.weight"
                          : !w_attno ? "attn_output.weight" : !w_idxq ? "indexer.q_proj.weight"
                          : !w_qn ? "attn_q_norm.weight" : !w_kn ? "attn_k_norm.weight"
                          : !w_iqn ? "indexer.q_norm.weight" : !w_ikn ? "indexer.k_norm.weight" : nullptr;
    if (missing) { err = v.name(missing) + " is missing"; return false; }
    if (pos < 0 || pos >= st.max_cells) {
        err = "qsa_layer: pos " + std::to_string(pos) + " is outside the state's 0.." +
              std::to_string(st.max_cells - 1);
        return false;
    }
    if (w_idxk->kind != WeightKind::Bf16InF32 || w_idxq->kind != WeightKind::Bf16InF32) {
        err = v.name("indexer.*_proj.weight") + " must be engine form 1 (bf16); they are " +
              std::to_string((int) w_idxk->kind) + " and " + std::to_string((int) w_idxq->kind);
        return false;
    }

    if (!w_attnk->native_data || !w_attnv->native_data || !w_attnq->native_data) {
        O::k_quantize_q8_K(x, b.x_q8k, g.n_embd, stream);
        O::k_quantize_q8_0(x, b.x_q8_0, g.n_embd, stream);
    }
    if (!O::native_bf16_projections) O::k_f32_to_bf16_bulk(x, b.x_bf16, g.n_embd, stream);

    {
        O::k_qsa_step_fill(st.host_step, pos, s);
        for (int64_t h = 0; h < g.n_head; ++h) st.host_pos[h] = (int32_t) (pos_base + pos);
        int32_t* m_step = nullptr;
        int32_t* m_pos = nullptr;
        if (O::g_publish_kernel && O::gpu_device_pointer((void**) &m_step, st.host_step) &&
            O::gpu_device_pointer((void**) &m_pos, st.host_pos)) {
            O::k_copy_i32_from_mapped(st.step, m_step, O::k_kStepCount, stream);
            O::k_copy_i32_from_mapped(st.pos_dev, m_pos, g.n_head, stream);
        } else if (!O::gpu_copy_async(st.step, st.host_step, O::k_qsa_step_bytes(), stream) ||
                   !O::gpu_copy_async(st.pos_dev, st.host_pos, (size_t) g.n_head * 4, stream)) {
            err = "qsa_layer: the step-state upload failed";
            return false;
        }
    }

    project_bf16<O>(x, b.x_bf16, (const uint16_t*) w_idxk->data, b.idx_raw, g.n_embd, g.idx_key_dim, false, stream);

    SForm f_k, f_v, f_o, f_q;
    if (!sform_of<O>(*w_attnk, f_k, v.name("attn_k.weight"), err)) return false;
    if (!sform_of<O>(*w_attnv, f_v, v.name("attn_v.weight"), err)) return false;
    if (!sform_of<O>(*w_attno, f_o, v.name("attn_output.weight"), err)) return false;
    if (!sform_of<O>(*w_attnq, f_q, v.name("attn_q.weight"), err)) return false;
    Planes p_k, p_v, p_o, p_q;
    if (!plane_ptrs<O>(*w_attnk, v.name("attn_k.weight"), p_k, err)) return false;
    if (!plane_ptrs<O>(*w_attnv, v.name("attn_v.weight"), p_v, err)) return false;
    if (!plane_ptrs<O>(*w_attno, v.name("attn_output.weight"), p_o, err)) return false;
    if (!plane_ptrs<O>(*w_attnq, v.name("attn_q.weight"), p_q, err)) return false;

    if (!gemv_quantized<O>(*w_attnk, p_k, f_k, b.x_q8_0, b.x_q8k, b.kcur, g.n_embd, g.n_head_kv * g.head_dim,
                        v.name("attn_k.weight"), stream, err, x)) return false;
    if (!gemv_quantized<O>(*w_attnv, p_v, f_v, b.x_q8_0, b.x_q8k, b.vcur, g.n_embd, g.n_head_kv * g.head_dim,
                        v.name("attn_v.weight"), stream, err, x, w_attnk->native_data && w_attnv->native_data)) return false;
    dump_slot<O>(dump, g, layer, b.vcur,
              (uint64_t) 2 * g.n_embd + 2 * g.hc + (uint64_t) g.n_head * g.head_dim,
              (uint64_t) g.n_head_kv * g.head_dim, stream);
    if (!normalize_rotate(b.kcur, w_kn, (int) g.n_head_kv, (int) g.head_dim)) return false;

    if (st.kv_hybrid) {
        O::k_fwht256_inplace_cuda(b.vcur, g.n_head_kv, stream);
        const KvHostPools hk = O::k_kv_hybrid_k_half(st.host),
                                           hv = O::k_kv_hybrid_v_half(st.host);
        const bool mirror = st.host.present();
        O::k_kv_append_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, st.step, b.kcur, b.kcur,
                          s, stream, mirror ? &hk : nullptr);
        O::k_kv_append_q4_step(st.v_q4, st.v_q4, st.page_table, st.step, b.vcur, b.vcur,
                                           s, stream, mirror ? &hv : nullptr);
    } else if (st.kv_q4) {
        O::k_fwht256_inplace_cuda(b.kcur, g.n_head_kv, stream);
        O::k_fwht256_inplace_cuda(b.vcur, g.n_head_kv, stream);
        O::k_kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, st.step, b.kcur, b.vcur,
                                           s, stream, &st.host);
    } else if (st.kv_int8) {
        if (st.kv_rot) {
            O::k_fwht256_inplace_cuda(b.kcur, g.n_head_kv, stream);
            O::k_fwht256_inplace_cuda(b.vcur, g.n_head_kv, stream);
        }
        O::k_kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, st.step, b.kcur, b.vcur,
                          s, stream, &st.host);
    } else {
        O::k_kv_append_step(st.k_pool, st.v_pool, st.page_table, st.step, b.kcur, b.vcur, s, stream, &st.host);
    }

    {
        const uint64_t nvk = (uint64_t) g.n_head_kv * g.head_dim;
        const uint64_t base = (uint64_t) 2 * g.n_embd + 2 * g.hc + (uint64_t) g.n_head * g.head_dim + 2 * nvk + 8;
        if (!st.kv_int8 && !st.kv_hybrid) dump_slot<O>(dump, g, layer, (const float*) st.k_pool, base, nvk / 2, stream);
        if (!st.kv_int8 && !st.kv_hybrid) dump_slot<O>(dump, g, layer, (const float*) st.v_pool, base + nvk / 2, nvk / 2, stream);
        dump_slot<O>(dump, g, layer, b.vcur, base + nvk, nvk, stream);
        dump_slot<O>(dump, g, layer, b.kcur, base + 2 * nvk, nvk, stream);
    }

    {
        const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos, st.idx_pooled_bf16};
        if (O::k_native_qsa_indexer_enabled()) {
            try {
                O::k_native_qsa_indexer_append(b.idx_raw, st.step + O::k_kStepPos, pos_base,
                                          (const float*) w_ikn->data, RMS_EPS, ib, s, st.max_cells,
                                          O::k_rope_scaling(), stream);
            } catch (const std::exception& error) { err = v.name("native_indexer") + ": " + error.what(); return false; }
        } else {
            O::k_indexer_key_append(b.idx_raw, st.pos_dev, pos_base, (const float*) w_ikn->data, RMS_EPS, ib, s,
                               st.cos_tab, st.sin_tab, stream);
        }
    }

    if (!gemv_quantized<O>(*w_attnq, p_q, f_q, b.x_q8_0, b.x_q8k, b.q_full, g.n_embd, g.n_head * 2 * g.head_dim,
                        v.name("attn_q.weight"), stream, err, x, w_attnv->native_data && w_attnq->native_data)) return false;
    if (d1_norm_rope && O::k_native_qsa_enabled() && O::k_native_rope_enabled() &&
        O::k_native_norm_rope_usable((int) g.head_dim, (int) s.n_rot)) {
        try {
            O::k_native_qsa_rms_norm_rope(b.q_full, (int) (2 * g.head_dim), (const float*) w_qn->data, b.qcur,
                                          (int) g.n_head, (int) g.head_dim, (int) s.n_rot, RMS_EPS,
                                          O::k_rope_scaling(), st.pos_dev, stream);
        } catch (const std::exception& error) {
            err = v.name("qsa_q_split_norm_rope") + ": " + error.what();
            return false;
        }
    } else {
        if (!O::gpu_copy2d_async(b.qcur, (size_t) g.head_dim * 4, b.q_full, (size_t) g.head_dim * 2 * 4,
                                       (size_t) g.head_dim * 4, (size_t) g.n_head, stream)) {
            err = "qsa_layer: the q/gate split failed";
            return false;
        }
        if (!normalize_rotate(b.qcur, w_qn, (int) g.n_head, (int) g.head_dim)) return false;
    }

    project_bf16<O>(x, b.x_bf16, (const uint16_t*) w_idxq->data, b.q_idx, g.n_embd,
                 g.idx_q_heads * g.idx_key_dim, false, stream);
    if (!normalize_rotate(b.q_idx, w_iqn, (int) g.idx_q_heads, (int) g.idx_key_dim)) return false;

    const int64_t max_blocks = (st.max_cells / s.idx_block) + 2;
    if (O::g_fast_select) {
        O::k_qsa_block_scores(st.idx_pooled, st.idx_dead, b.q_idx, st.step, 1, max_blocks, s, b.cell_scores, stream, -1,
                              st.idx_pooled_bf16);
        O::k_qsa_block_topk(b.cell_scores, st.step, 1, max_blocks, cap, s, b.ids, stream);
    } else {
        O::k_qsa_index_step(st.idx_pooled, b.q_idx, nullptr, s, st.step, max_blocks, b.cell_scores, stream);
        O::k_topk_512_step(b.cell_scores, s, cap, st.step, b.ids, stream);
    }

    O::core_qsa_kv_resolve(st, g, b.ids, st.step, 1, cap, stream);
    if (st.kv_rot) O::k_fwht256_inplace_cuda(b.qcur, g.n_head, stream);
    if (O::g_fast_attn && !O::native_flash_attn_short && dump == nullptr) {
        const QsaAttnPools pools = O::core_qsa_attn_pools(st);
        O::k_qsa_decode_attn_step(b.qcur, pools, b.ids, st.step, cap, s, b.attn_scratch, b.attn, stream);
    } else {
        if (st.kv_hybrid) {
            O::k_kv_gather_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, b.ids, st.step, cap, s,
                              b.k_scratch, b.k_scratch, stream);
            O::k_kv_gather_q4_step(st.v_q4, st.v_q4, st.page_table, b.ids, st.step, cap, s,
                                               b.v_scratch, b.v_scratch, stream);
        } else if (st.kv_q4) {
            O::k_kv_gather_q4_step(st.k_q4, st.v_q4, st.page_table, b.ids, st.step, cap, s,
                                               b.k_scratch, b.v_scratch, stream);
        } else if (st.kv_int8) {
            O::k_kv_gather_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, b.ids, st.step, cap, s,
                              b.k_scratch, b.v_scratch, stream);
        } else {
            O::k_kv_gather_step(st.k_pool, st.v_pool, st.page_table, b.ids, st.step, cap, s, b.k_scratch, b.v_scratch, stream);
        }
        if (O::native_flash_attn_short) {
            if (st.max_cells < 1 || st.max_cells > 256 || !st.attention_status || !st.host_step) {
                err = v.name("native_flash_attn") + ": short adapter requires context <=256 and persistent status storage";
                return false;
            }
            try {
                O::k_native_flash_attn_short_step(b.qcur, b.k_scratch, b.v_scratch, st.step, cap,
                                             (int) st.max_cells, s, b.attn, st.attention_status, nullptr, stream);
            } catch (const std::exception& error) { err = v.name("native_flash_attn") + ": " + error.what(); return false; }
            if (!O::gpu_copy_async(st.host_step + O::k_kStepCount, st.attention_status, sizeof(int32_t), stream)) {
                err = v.name("native_flash_attn") + ": status readback failed";
                return false;
            }
        } else {
            O::k_qsa_attend_step(b.qcur, b.k_scratch, b.v_scratch, st.step, cap, s, b.attn, nullptr, stream);
        }
    }

    if (st.kv_rot || st.kv_hybrid) O::k_fwht256_inplace_cuda(b.attn, g.n_head, stream);
    dump_slot<O>(dump, g, layer, b.attn, (uint64_t) 2 * g.n_embd + 2 * g.hc,
              (uint64_t) g.n_head * g.head_dim, stream);
    {
        const uint64_t vs = (uint64_t) 2 * g.n_embd + 2 * g.hc + (uint64_t) g.n_head * g.head_dim +
                            (uint64_t) 2 * g.n_head_kv * g.head_dim;
        dump_slot<O>(dump, g, layer, (const float*) b.v_scratch, vs, (uint64_t) g.n_head_kv * g.head_dim / 2, stream);
        dump_slot<O>(dump, g, layer, (const float*) b.ids, vs + (uint64_t) g.n_head_kv * g.head_dim / 2, 4, stream);
        dump_slot<O>(dump, g, layer, (const float*) st.step, vs + (uint64_t) g.n_head_kv * g.head_dim / 2 + 4, 4, stream);
    }

    try {
        if (O::k_native_qsa_enabled()) O::k_native_qsa_gate_apply(b.attn, b.q_full, b.attn32, (int) g.n_head, (int) g.head_dim, stream);
        else O::k_qsa_gate_apply_f32(b.attn, b.q_full, s, b.attn32, stream);
    } catch (const std::exception& error) { err = v.name("qsa_gate") + ": " + error.what(); return false; }

    if (!w_attno->native_data) O::k_quantize_q8_K(b.attn32, b.attn_q8k, g.n_head * g.head_dim, stream);
    if (w_attno->native_data) {
        if (!gemv_quantized<O>(*w_attno, p_o, f_o, nullptr, b.attn_q8k, out,
                            g.n_head * g.head_dim, g.n_embd, v.name("attn_output.weight"),
                            stream, err, b.attn32)) return false;
    } else {
        O::k_s_gemv_q8k_split(b.attn_q8k, p_o.codes, p_o.scales, p_o.offset, out,
                         g.n_head * g.head_dim, g.n_embd, f_o, stream);
    }
    return true;
}

template <class O>
inline bool embed_row(const typename O::WeightTable& tables, const typename O::ModelGeometry& g, int64_t token, float* out_dev, void* stream, std::string& err) {
    using WeightRef = typename O::WeightRef;
    using NativeEmbed = typename O::NativeEmbed;
    if (const NativeEmbed* ne = O::core_native_embed()) {
        if (token < 0 || out_dev == nullptr) { err = "embed_row: invalid token or output"; return false; }
        ne->gather_one(token, out_dev, stream);
        return true;
    }
    const WeightRef* w = tables.find(EMBEDDING_NAME);
    if (w == nullptr) { err = "token_embd.weight is missing"; return false; }
    ld::EmbedDesc desc;
    desc.data = w->data; desc.ne0 = w->ne0; desc.ne1 = w->ne1; desc.group_elems = w->group_elems;
    desc.code_bits = w->code_bits; desc.codebook_iq4nl = w->codebook_iq4nl; desc.has_offset = w->has_offset;
    desc.bytes = w->bytes; desc.codes_bytes = w->codes_bytes; desc.scales_bytes = w->scales_bytes;
    desc.offset_bytes = w->offset_bytes;
    ld::EmbedRowPtrs row;
    if (!ld::validate_embed_row(desc, g.n_embd, token, out_dev, row, err)) return false;
    O::k_embedding_gather(row.codes, row.scales, row.offsets, w->ne0,
                                      w->code_bits, w->code_bias, w->group_elems, out_dev, stream);
    return true;
}

template <class O>
inline bool lm_head_mix(const typename O::WeightTable& tables, const typename O::ModelGeometry& g, const typename O::BlockBuffers& bb, void* stream, std::string& err) {
    using WeightRef = typename O::WeightRef;
    using WeightKind = typename O::WeightKind;
    using GrShapes = typename O::GrShapes;
    const WeightRef* wn = tables.find("output_hc_norm.weight");
    const WeightRef* wd = tables.find("output_hc_down.weight");
    const WeightRef* wu = tables.find("output_hc_up.weight");
    if (!wn || !wd || !wu) { err = "lm_head: an output_hc_* weight is missing"; return false; }
    if (wn->kind != WeightKind::F32 || wd->kind != WeightKind::Bf16InF32 || wu->kind != WeightKind::Bf16InF32) {
        err = "lm_head: the output_hc_* weights have the wrong engine forms";
        return false;
    }
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    O::k_gr_read(bb.R, (const float*) wn->data, (const uint16_t*) wd->data,
                             (const uint16_t*) wu->data, nullptr, RMS_EPS, gs, bb.gr,
                             bb.mixed, bb.inject, stream);
    return true;
}

template <class O>
inline bool lm_head(const typename O::WeightTable& tables, const typename O::ModelGeometry& g, const typename O::BlockBuffers& bb, float* logits, void* stream, std::string& err) {
    using WeightRef = typename O::WeightRef;
    using SForm = typename O::SForm;
    const WeightRef* wo = tables.find("output.weight");
    if (!wo) { err = "output.weight is missing"; return false; }
    SForm form;
    Planes planes;
    if (!sform_of<O>(*wo, form, "output.weight", err) ||
        !plane_ptrs<O>(*wo, "output.weight", planes, err)) return false;
    if (g.n_embd % Q8K_ELEMS_PER_BLOCK != 0) {
        err = "lm_head: n_embd is not a multiple of 256";
        return false;
    }
    if (!lm_head_mix<O>(tables, g, bb, stream, err)) return false;
    O::k_quantize_q8_K(bb.mixed, bb.head_q8k, g.n_embd, stream);
    return gemv_quantized<O>(*wo, planes, form, bb.head_q8k, bb.head_q8k, logits,
                          g.n_embd, wo->ne1, "output.weight", stream, err);
}

template <class O>
inline bool block_layer_pre(const typename O::WeightTable& tables, const typename O::ModelGeometry& g, int64_t layer, int64_t pos, int32_t pos_base, const typename O::GdnBuffers& gb, const typename O::QsaState& qst, const typename O::QsaBuffers& qb, const typename O::MoEBuffers& mb, int64_t k, const typename O::BlockBuffers& bb, void* stream, std::string& err, const typename O::Doorbell* db = nullptr, const typename O::PleRun* ple = nullptr, int half = 0, int stage_prefix = 0) {
    using WeightRef = typename O::WeightRef;
    using WeightKind = typename O::WeightKind;
    using LayerView = typename O::LayerView;
    using GrShapes = typename O::GrShapes;
    using FusedGrArgs = typename O::FusedGrArgs;
    using PleOut = typename O::PleOut;
    const bool fused = O::g_fused_gr && stage_prefix == 0 && half == 0 &&
                       O::k_fused_gr_supported(g.n_embd, g.hc, g.hc_lr);
    const bool prev_block_end_cvec = layer > 0 && O::k_cvec().apply_target == 0 && O::k_cvec().covers(layer - 1);
    bool pending_ffn = fused && layer > 0 && !prev_block_end_cvec;
    if (ple != nullptr && ple->ready() && layer == 1 && (half == 0 || half == 1)) {
        if (pending_ffn) {
            const GrShapes gs0{g.n_embd, g.hc, g.hc_lr};
            O::k_gr_write(bb.R, bb.block_out, bb.inject2, gs0, bb.R, stream);
            pending_ffn = false;
        }
        PleOut po;
        po.normalized = (float*) ((uint8_t*) ple->scratch + O::k_ple_block_scratch_bytes());
        po.result = bb.R;
        try {
            O::k_ple_block(ple->emb_dev, bb.R, ple->hist, ple->w, po, ple->scratch, stream);
        } catch (const std::exception& error) {
            err = std::string("block_layer_pre PLE: ") + error.what();
            return false;
        }
        O::k_ple_history_advance(ple->hist, po.normalized, stream);
    }

    const bool qsa = O::core_is_qsa_layer(g, layer);
    const LayerView v(tables, layer);
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    const char* pre[2] = {"hc_attn_", "hc_ffn_"};
    const WeightRef* w_norm[2];
    const WeightRef* w_down[2];
    const WeightRef* w_up[2];
    const WeightRef* w_inject[2];
    for (int h = 0; h < 2; ++h) {
        const std::string a = std::string(pre[h]) + "norm.weight";
        const std::string d = std::string(pre[h]) + "down.weight";
        const std::string u = std::string(pre[h]) + "up.weight";
        const std::string i = std::string(pre[h]) + "inject.weight";
        w_norm[h] = v.get(a.c_str());
        w_down[h] = v.get(d.c_str());
        w_up[h] = v.get(u.c_str());
        w_inject[h] = v.get(i.c_str());
        if (!w_norm[h] || !w_down[h] || !w_up[h] || !w_inject[h]) {
            err = v.name((std::string(pre[h]) + "{norm,down,up,inject}.weight").c_str()) + " is missing";
            return false;
        }
        if (w_down[h]->kind != WeightKind::Bf16InF32 || w_up[h]->kind != WeightKind::Bf16InF32 ||
            w_inject[h]->kind != WeightKind::Bf16InF32 || w_norm[h]->kind != WeightKind::F32) {
            err = v.name(pre[h]) + "has the wrong engine forms (norm must be F32, the other three bf16)";
            return false;
        }
    }

    float* R = bb.R;
    const ld::BlockStageMask sm = ld::compute_block_stage_mask(half, stage_prefix);
    if (sm.run0) {
        O::st_begin(layer, 0, stream);
        if (fused) {
            FusedGrArgs fa;
            fa.R = R; fa.R_out = R; fa.apply = pending_ffn; fa.bo_prev = bb.block_out; fa.inj_prev = bb.inject2;
            fa.w_norm = (const float*) w_norm[0]->data; fa.w_down = O::core_hc_bf16_view(w_down[0], 2, stream);
            fa.w_up = O::core_hc_bf16_view(w_up[0], 3, stream); fa.w_inject = (const uint16_t*) w_inject[0]->data;
            fa.eps = RMS_EPS; fa.lo = bb.gr.lo; fa.rs = bb.gr_rs; fa.inject_out = bb.inject; fa.mixed = bb.mixed;
            O::k_fused_gr_read(fa, stream);
        } else {
            O::k_gr_read(R, (const float*) w_norm[0]->data, O::core_hc_bf16_view(w_down[0], 2, stream),
                    O::core_hc_bf16_view(w_up[0], 3, stream), (const uint16_t*) w_inject[0]->data, RMS_EPS, gs,
                    bb.gr, bb.mixed, bb.inject, stream);
        }
        O::st_end(layer, 0, stream);
        dump_half<O>(bb, g, layer, bb.inject, 2 * g.n_embd, g.hc, stream);
    }
    if (sm.run1) {
        O::st_begin(layer, 1, stream);
        if (qsa) {
            if (!qsa_layer<O>(tables, g, layer, pos, pos_base, qst, qb, bb.mixed, bb.block_out, stream, err, bb.dump))
                return false;
        } else {
            if (!gdn_layer<O>(tables, g, layer, gb, bb.mixed, bb.block_out, stream, err)) return false;
        }
        O::st_end(layer, 1, stream);
        dump_half<O>(bb, g, layer, bb.block_out, 0, g.n_embd, stream);
        if (O::k_cvec().apply_target == 1 && O::k_cvec().covers(layer)) {
            try {
                O::k_cvec_apply_branch(bb.block_out, layer, 1, g.n_embd, nullptr, stream);
            } catch (const std::exception& e) {
                err = std::string("block_layer_pre cvec_apply_branch: ") + e.what();
                return false;
            }
        }
    }
    if (sm.run2) {
        O::st_begin(layer, 2, stream);
        if (!fused) O::k_gr_write(R, bb.block_out, bb.inject, gs, R, stream);
        O::st_end(layer, 2, stream);
    }
    if (sm.run3) {
        O::st_begin(layer, 3, stream);
        if (fused) {
            FusedGrArgs fa;
            fa.R = R; fa.R_out = R; fa.apply = true; fa.bo_prev = bb.block_out; fa.inj_prev = bb.inject;
            fa.w_norm = (const float*) w_norm[1]->data; fa.w_down = O::core_hc_bf16_view(w_down[1], 2, stream);
            fa.w_up = O::core_hc_bf16_view(w_up[1], 3, stream); fa.w_inject = (const uint16_t*) w_inject[1]->data;
            fa.eps = RMS_EPS; fa.lo = bb.gr.lo; fa.rs = bb.gr_rs; fa.inject_out = bb.inject2; fa.mixed = bb.mixed;
            O::k_fused_gr_read(fa, stream);
        } else {
            O::k_gr_read(R, (const float*) w_norm[1]->data, O::core_hc_bf16_view(w_down[1], 2, stream),
                    O::core_hc_bf16_view(w_up[1], 3, stream), (const uint16_t*) w_inject[1]->data, RMS_EPS, gs,
                    bb.gr, bb.mixed, bb.inject, stream);
        }
        O::st_end(layer, 3, stream);
    }
    if (sm.run4) {
        O::st_begin(layer, 4, stream);
        const bool ok = moe_route<O>(tables, g, layer, k, mb, bb.mixed, stream, err, db);
        O::st_end(layer, 4, stream);
        if (!ok) return false;
        if (O::g_shared_early && !moe_shared<O>(tables, g, layer, mb, bb.mixed, stream, err)) return false;
    }
    return true;
}

template <class O>
inline bool ple_issue_token(const typename O::PleRun& p, std::string& err) {
    if (!p.ready()) { err = "ple_issue_token: the PLE run is not ready"; return false; }
    uint32_t rows[O::k_PLE_N_HEADS];
    O::k_ngram_rows(p.token, p.prev, 1, p.consts, rows);
    if (!p.table->issue(rows)) { err = "ple_issue_token: the previous token's rows were never collected"; return false; }
    return true;
}

template <class O>
inline bool ple_finish_token(const typename O::PleRun& p, void* stream, std::string& err) {
    if (!p.ready()) { err = "ple_finish_token: the PLE run is not ready"; return false; }
    if (!p.table->collect(p.emb_host, err)) { err = "ple_finish_token: " + err; return false; }
    if (!O::gpu_copy_async(p.emb_dev, p.emb_host, (size_t) O::k_NG_N_EMBD * sizeof(float), stream)) {
        err = "ple_finish_token: the row upload failed";
        return false;
    }
    return true;
}

template <class O>
inline bool ple_stage_token(const typename O::PleRun& p, void* stream, std::string& err) {
    if (!ple_issue_token<O>(p, err)) return false;
    return ple_finish_token<O>(p, stream, err);
}

template <class O>
inline uint64_t ple_run_scratch_bytes() {
    return O::k_ple_block_scratch_bytes() + O::k_NG_HC_DIM * sizeof(float);
}

template <class O>
inline bool block_layer_post(const typename O::WeightTable& tables, const typename O::ModelGeometry& g, int64_t layer, int64_t k, const typename O::MoEBuffers& mb, const typename O::BlockBuffers& bb, const float* parts, void* stream, std::string& err) {
    using GrShapes = typename O::GrShapes;
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    O::st_begin(layer, 5, stream);
    if (O::g_shared_early ? !moe_combine_parts<O>(g, layer, k, mb, parts, bb.block_out, stream, err)
                       : !moe_finish<O>(tables, g, layer, k, mb, bb.mixed, parts, bb.block_out, stream, err)) return false;
    O::st_end(layer, 5, stream);
    dump_half<O>(bb, g, layer, bb.block_out, (uint64_t) g.n_embd, g.n_embd, stream);
    dump_half<O>(bb, g, layer, bb.inject, (uint64_t) 2 * g.n_embd + g.hc, g.hc, stream);
    O::st_begin(layer, 6, stream);
    const auto& cv = O::k_cvec();
    const bool covers = cv.covers(layer);
    const bool is_bw = (cv.apply_target == 1);
    const bool steer = covers && !is_bw;
    try {
        if (covers && is_bw) {
            O::k_cvec_apply_branch(bb.block_out, layer, 1, g.n_embd, nullptr, stream);
        }
        if (!(O::g_fused_gr && O::k_fused_gr_supported(g.n_embd, g.hc, g.hc_lr))) {
            O::k_gr_write(bb.R, bb.block_out, bb.inject, gs, bb.R, stream);
            if (steer) O::k_cvec_apply(bb.R, layer, 1, g.hc * g.n_embd, nullptr, 0, nullptr, 0, false, stream);
        } else if (layer == g.n_layers - 1) {
            O::k_gr_write(bb.R, bb.block_out, bb.inject2, gs, bb.R, stream);
            if (steer) O::k_cvec_apply(bb.R, layer, 1, g.hc * g.n_embd, nullptr, 0, nullptr, 0, false, stream);
        } else if (steer) {
            O::k_cvec_apply(bb.R, layer, 1, g.hc * g.n_embd, bb.block_out, g.n_embd, bb.inject2, g.hc,
                                        true, stream);
        }
    } catch (const std::exception& e) {
        err = std::string("block_layer_post: ") + e.what();
        return false;
    }
    O::st_end(layer, 6, stream);
    return true;
}

template <class O>
inline bool block_layer(const typename O::WeightTable& tables, const typename O::ModelGeometry& g, int64_t layer, int64_t pos, int32_t pos_base, const typename O::GdnBuffers& gb, const typename O::QsaState& qst, const typename O::QsaBuffers& qb, const typename O::MoEBuffers& mb, int64_t k, const typename O::BlockBuffers& bb, const float* parts, void* stream, std::string& err, const typename O::Doorbell* db, const typename O::PleRun* ple) {
    if (!block_layer_pre<O>(tables, g, layer, pos, pos_base, gb, qst, qb, mb, k, bb, stream, err, db, ple))
        return false;
    return block_layer_post<O>(tables, g, layer, k, mb, bb, parts, stream, err);
}

}  // namespace archi_own::layer_exec_driver_b70
