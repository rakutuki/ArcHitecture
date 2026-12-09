// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/kernels/xe_orch_shared_expert_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/xe_orch_shared_expert_b70.hpp - ArcHitecture Phase 18 Batch 2B: the host-side orchestration of the shared expert
// (h = silu(x W_gate) * (x W_up), then W_down, scaled by the per-token scalar gate sigmoid(x . w)) and the MoE block's final
// combination (what the shared_expert shim held).  Pure MIT, header only.
// The native SwiGLU and sigmoid are the precise division and exp (the CUDA original's were fast-math intrinsics); the scalar gate's
// warp sums are xor butterflies whose lane 0 adds in the order of CUDA's shuffle-down tree (own/kernels/shared_expert_ops_b70.hpp).
// The engine's other kernels reach this file through `Api` - a policy class whose static functions forward to the engine's:
// native_quantize_q8_1, native_mmvq, native_mmvq_pair, native_mmvq_pair2, native_mmvq_supported, native_mmvq_weight_bytes,
// native_swiglu_q8_1, bf16_gemv_fp32_mmvf, bf16_gemv_fp32_mmvf_multi, s2_gemv_q8, s_gemv_q8k_split, s_gemv_q8_0_split,
// quantize_q8_K, quantize_q8_0 - and the engine's weight types through `NW` (NativeSharedWeights) and `SF` (SForm).
// Includes exactly the kernel headers shared_expert.cpp included for its launches (decode_ops_b70.hpp, shared_expert_ops_b70.hpp).
#pragma once

#include <sycl/sycl.hpp>
#include "../../runtime/env_b70.hpp"

#include <climits>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "../../kernels/xe_shim_helpers_b70.hpp"
#include "../../kernels/xe_device_helpers_b70.hpp"
#include "decode_ops_b70.hpp"
#include "../../kernels/shared_expert_ops_b70.hpp"
#include "../../kernels/xe_scratch_calc_b70.hpp"

namespace own::xe_orch::shared_expert {

namespace ops = ::own::shared_expert_ops_b70;
using ::own::xe_shim::DeviceError;
using ::own::xe_shim::finish_if_sync;

/// Whether the native (ggml-order) input projections are on: set by the engine per model.
inline bool& native_bf16() {
    static bool v = false;
    return v;
}

inline uint64_t scratch_bytes(int64_t n_ff) { return ::own::xe_scratch_calc::shared_expert_scratch_bytes(n_ff); }

// silu(gate) * up with the silu in DOUBLE, as ref/moe.py computes it (double where the device has FP64, float elsewhere)
inline void swiglu(sycl::queue& q, const float* gate, const float* up, float* out, int n) {
    ops::swiglu_b70(q, ::own::xe_dev::has_fp64(q), gate, up, out, n);
}
// ggml unary op_silu then the gated multiply, in FP32
inline void native_swiglu(sycl::queue& q, const float* gate, const float* up, float* out, int n) {
    ops::native_swiglu_b70(q, gate, up, out, n);
}
// sigmoid(dot(x, w)) over BF16 operands, accumulated in double (float without FP64): one work-group of 256, then a two-level warp sum
inline void scalar_gate(sycl::queue& q, const uint16_t* x_bf16, const uint16_t* w_bf16, float* out, int n_embd) {
    ops::scalar_gate_b70(q, ::own::xe_dev::has_fp64(q), x_bf16, w_bf16, out, n_embd);
}
inline void scale_rows(sycl::queue& q, float* out, const float* g, int n, int n_tok) {
    ::own::decode_ops_b70::scale_rows_b70(q, out, g, n, n_tok);
}
// the native gate's sigmoid and the row scale in one launch: each work-item takes its row's sigmoid of the raw gate and scales four
// columns where the rows are 16-byte aligned (upstream 822251be)
inline void sigmoid_scale_rows(sycl::queue& q, float* out, const float* g, int n, int n_tok) {
    ::own::decode_ops_b70::sigmoid_scale_rows_b70(q, out, g, n, n_tok);
}

/// 1..8 tokens through the native weights; true when the combine is left to scale the rows by the gate (`gate_later`).
template <class Api, class NW>
inline bool shared_expert_multi(sycl::queue& q, int n_tok, const float* x, const uint16_t* x_bf16, const NW& nw,
                                const uint16_t* gate_inp_bf16, float* gate, float* up, float* g, float* out, int64_t n_embd,
                                int64_t n_ff, void* stream, bool gate_later, bool g_ready, const void* x_q8_1) {
    if (n_tok < 1 || n_tok > 8 || !nw.q8_1 || !nw.gate_data || !nw.up_data || !nw.down_data || !stream)
        throw std::invalid_argument("shared_expert_multi: needs 1..8 tokens, native weights, scratch and a stream");
    const void* xq = x_q8_1;
    if (xq == nullptr) {
        Api::native_quantize_q8_1(x, nw.q8_1, (int) n_embd, n_tok, stream);
        xq = nw.q8_1;
    }
    // gate and up in one launch where the layout allows (upstream b08cf3e1; ARCHI_LFUSE_PAIR=0: two)
    static const bool pair_on = [] {
        const char* v = archi::env::get("ARCHI_LFUSE_PAIR");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    // ArcHitecture M14 D3 (ARCHI_M14_MMVQ_PAIR, default ON unless "0"): gate and up of DIFFERENT types (the heterogeneous layers) in one
    // launch as well, through native_mmvq_pair2 (own::mmvq_b70 fuses the mixes); every output the two calls' bits; false = the two calls
    static const bool m14_pair = [] {
        const char* v = archi::env::get("ARCHI_M14_MMVQ_PAIR");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    bool paired = false;
    if (pair_on) {
        if (nw.gate_type == nw.up_type)
            paired = Api::native_mmvq_pair(nw.gate_type, nw.gate_data, nw.up_data, xq, gate, up, (int) n_embd, (int) n_ff, n_tok, stream);
        else if (m14_pair)
            paired = Api::native_mmvq_pair2(nw.gate_type, nw.gate_data, (int) n_ff, nw.up_type, nw.up_data, (int) n_ff, xq, gate, up,
                                            (int) n_embd, n_tok, stream);
    }
    if (!paired) {
        Api::native_mmvq(nw.gate_type, nw.gate_data, xq, gate, (int) n_embd, (int) n_ff, n_tok, stream);
        Api::native_mmvq(nw.up_type, nw.up_data, xq, up, (int) n_embd, (int) n_ff, n_tok, stream);
    }
    // the SwiGLU and its q8_1 image in one launch (upstream be7889ed); ARCHI_VERIFY_QDEDUP=0: two
    static const bool fused_q8 = [] {
        const char* v = archi::env::get("ARCHI_VERIFY_QDEDUP");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    if (fused_q8) {
        Api::native_swiglu_q8_1(gate, up, nw.q8_1, (int) n_ff, n_tok, stream);
    } else {
        native_swiglu(q, gate, up, gate, (int) (n_ff * n_tok));
        Api::native_quantize_q8_1(gate, nw.q8_1, (int) n_ff, n_tok, stream);
    }
    Api::native_mmvq(nw.down_type, nw.down_data, nw.q8_1, out, (int) n_ff, (int) n_embd, n_tok, stream);
    static const bool batch = [] { const char* v = archi::env::get("ARCHI_DEC_BATCH"); return v == nullptr || std::atoi(v) != 0; }();
    const bool nat = native_bf16();
    if (nat && g_ready) {
        // the router's launch computed the raw gates
    } else if (nat && batch && n_tok > 1) {   // one gemv for all rows (outputs identical), the sigmoid in the scale
        Api::bf16_gemv_fp32_mmvf_multi(x, n_embd, gate_inp_bf16, g, 1, n_embd, 1, n_tok, stream);
    } else {
        for (int t = 0; t < n_tok; ++t) {
            if (nat) Api::bf16_gemv_fp32_mmvf(x + (size_t) t * n_embd, gate_inp_bf16, g + t, n_embd, 1, stream);
            else scalar_gate(q, x_bf16 + (size_t) t * n_embd, gate_inp_bf16, g + t, (int) n_embd);
        }
    }
    if (nat && gate_later) return true;                             // the combine scales the rows
    if (nat) sigmoid_scale_rows(q, out, g, (int) n_embd, n_tok);   // g holds the raw gates
    else scale_rows(q, out, g, (int) n_embd, n_tok);               // scalar_gate wrote the sigmoids
    return false;
}

/// One token through the shared expert; the weights in the engine's S forms (`SF`) or, per projection, the native `NW`.
template <class Api, class SF, class NW>
inline void shared_expert(sycl::queue& q, const uint8_t* x_q8_0, const uint8_t* x_q8k, const uint16_t* x_bf16, const SF& gate_form,
                          const uint8_t* gate_codes, const float* gate_scales, const float* gate_off, const SF& up_form,
                          const uint8_t* up_codes, const float* up_scales, const float* up_off, const SF& down_form,
                          const uint8_t* down_codes, const float* down_scales, const float* down_off,
                          const uint16_t* gate_inp_bf16, float* scratch, float* out, int64_t n_embd, int64_t n_ff, int tpr,
                          void* stream, const float* x_f32, const NW* native) {
    if (n_embd <= 0 || n_ff <= 0) return;
    const bool use_native = native_bf16();
    const bool native_gate = native && native->gate_data && Api::native_mmvq_supported(native->gate_type);
    const bool native_up = native && native->up_data && Api::native_mmvq_supported(native->up_type);
    const bool native_down = native && native->down_data && Api::native_mmvq_supported(native->down_type);
    const bool native_projection = native_gate || native_up || native_down;
    if ((use_native || native_gate || native_up) && !x_f32)
        throw std::invalid_argument("shared_expert native input projection requires unrounded x_f32");
    if (native_projection) {
        if (!native->q8_1 || !stream || n_embd > INT_MAX || n_ff > INT_MAX)
            throw std::invalid_argument("shared_expert native projections require scratch, stream and int32 dimensions");
        // Validate every active shape before any kernel is enqueued.
        if (native_gate) Api::native_mmvq_weight_bytes(native->gate_type, (int) n_embd, (int) n_ff);
        if (native_up) Api::native_mmvq_weight_bytes(native->up_type, (int) n_embd, (int) n_ff);
        if (native_down) Api::native_mmvq_weight_bytes(native->down_type, (int) n_ff, (int) n_embd);
    }
    if (scratch == nullptr)
        throw DeviceError("shared_expert: scratch is null; the caller owns it (see shared_expert_scratch_bytes)");
    if (!native_down && down_form.act_kind == 1 && n_ff % 256 != 0)
        throw DeviceError("shared_expert: the down weight wants Q8_K but n_ff " + std::to_string(n_ff) +
                          " is not a multiple of 256; Q8_K is structurally impossible here");
    // Every step below is enqueued on the caller's queue without waiting; a null stream waits once at the end.
    void* s = &q;

    uint8_t* p = (uint8_t*) scratch;
    const auto sc = ::own::xe_scratch_calc::shared_expert_scratch(n_ff);
    float* gate = (float*) (p + sc.gate_off);
    float* up = (float*) (p + sc.up_off);
    uint8_t* h_q8_0 = (uint8_t*) (p + sc.q8_0_off);
    uint8_t* h_q8k = (uint8_t*) (p + sc.q8k_off);
    float* g = (float*) (p + sc.g_off);

    // which activation this projection wants, read from its own form (act_kind)
    auto gemv = [&](const SF& f, const uint8_t* codes, const float* scales, const float* off, const uint8_t* act80,
                    const uint8_t* actq8k, float* y, int64_t nin, int64_t nout) {
        if (f.code_bits == 2) Api::s2_gemv_q8(act80, codes, scales, y, nin, nout, tpr, s);
        else if (f.act_kind == 1) Api::s_gemv_q8k_split(actq8k, codes, scales, off, y, nin, nout, f, s);
        else Api::s_gemv_q8_0_split(act80, codes, scales, off, y, nin, nout, f, s);
    };

    if (native_gate || native_up) Api::native_quantize_q8_1(x_f32, native->q8_1, (int) n_embd, 1, s);
    if (native_gate)
        Api::native_mmvq(native->gate_type, native->gate_data, native->q8_1, gate, (int) n_embd, (int) n_ff, 1, s);
    else
        gemv(gate_form, gate_codes, gate_scales, gate_off, x_q8_0, x_q8k, gate, n_embd, n_ff);
    if (native_up)
        Api::native_mmvq(native->up_type, native->up_data, native->q8_1, up, (int) n_embd, (int) n_ff, 1, s);
    else
        gemv(up_form, up_codes, up_scales, up_off, x_q8_0, x_q8k, up, n_embd, n_ff);
    if (native_projection) native_swiglu(q, gate, up, gate, (int) n_ff);
    else swiglu(q, gate, up, gate, (int) n_ff);

    // down, with the intermediate quantized to the down weight's own activation contract
    if (native_down) {
        Api::native_quantize_q8_1(gate, native->q8_1, (int) n_ff, 1, s);
        Api::native_mmvq(native->down_type, native->down_data, native->q8_1, out, (int) n_ff, (int) n_embd, 1, s);
    } else if (down_form.act_kind == 1) {
        Api::quantize_q8_K(gate, h_q8k, n_ff, s);
        gemv(down_form, down_codes, down_scales, down_off, h_q8_0, h_q8k, out, n_ff, n_embd);
    } else {
        Api::quantize_q8_0(gate, h_q8_0, n_ff, s);
        gemv(down_form, down_codes, down_scales, down_off, h_q8_0, h_q8k, out, n_ff, n_embd);
    }

    // the per-token scalar gate, from the ORIGINAL hidden state, then the multiply
    if (use_native) {
        Api::bf16_gemv_fp32_mmvf(x_f32, gate_inp_bf16, g, n_embd, 1, s);
        sigmoid_scale_rows(q, out, g, (int) n_embd, 1);
    } else {
        scalar_gate(q, x_bf16, gate_inp_bf16, g, (int) n_embd);
        scale_rows(q, out, g, (int) n_embd, 1);
    }
    if (!stream) q.wait_and_throw();
}

/// y = the experts' parts weighted, plus the shared output; k <= 64 (a larger k is refused rather than truncated).
inline void moe_combine(sycl::queue& q, void* stream, const float* parts, const float* weights, const float* shared, float* y,
                        int64_t n_embd, int64_t k) {
    if (n_embd <= 0 || k <= 0) return;
    if (k > 64) throw DeviceError("moe_combine: k = " + std::to_string(k) + " exceeds 64");
    finish_if_sync(stream, ops::moe_combine_b70(q, ::own::xe_dev::has_fp64(q), parts, weights, shared, y, (int) n_embd, (int) k));
}

}  // namespace own::xe_orch::shared_expert
