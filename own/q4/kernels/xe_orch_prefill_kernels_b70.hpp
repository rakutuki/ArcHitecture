// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/xe_orch_prefill_kernels_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/xe_orch_prefill_kernels_b70.hpp - ArcHitecture Phase 18 Batch 2E: the dispatcher of the prompt path's element-wise, GatedDeltaNet,
// routing, MoE-gather and attention-prep kernels (src/prefill/kernels.cpp used to hold it) over own/kernels/prefill_*_b70.hpp, qsa_ops_b70.hpp,
// head_embed_ple_b70.hpp, gdn_rec_own.hpp and own/runtime/prefill_ext_b70.hpp.  Every function takes the stream's queue; the engine's host-pool,
// scaling and control-vector structs are template parameters, read field by field.  Pure MIT, header only.
#pragma once

#include "../../kernels/gdn_rec_own.hpp"
#include "prefill_moe_ops_b70.hpp"
#include "prefill_prep_b70.hpp"
#include "../../kernels/qsa_ops_b70.hpp"
#include "head_embed_ple_b70.hpp"
#include "prefill_elem_b70.hpp"
#include "../../runtime/prefill_ext_b70.hpp"
#include "../../kernels/m52_m53_flags_b70.hpp"
#include "../../kernels/xe_shim_helpers_b70.hpp"

#include <cstdint>
#include <string>

namespace own::xe_orch::prefill_kernels {

constexpr int N = 2048, HC = 4;   // the residual width and the hyper-connection count of the control-vector path
namespace pe = ::own::kernels::prefill_elem;
namespace pex = ::archi_own::prefill_ext_b70;
using Queue = sycl::queue&;
using ::own::xe_shim::DeviceError;

namespace detail {
template <int HK, int HV>
struct Gdn {
    static void gates(Queue q, const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T) {
        if (T <= 0) return;
        ::own::prefill_moe_ops_b70::gdn_gates_b70(q, ab, dt, ssm_a, gate, beta, T, HV);
    }
    static void conv(Queue q, float* hist, const float* qkv, const float* w, float* h, int64_t T, float eps) {
        if (T <= 0) return;
        const bool serial = pex::gdn_conv_serial();
        ::own::prefill_moe_ops_b70::gdn_conv_b70<HK, HV>(q, hist, qkv, w, h, T, eps, serial, pex::gdn_conv_own_fused());
    }
    static bool lane_ok(sycl::queue& q) {
        static ::own::xe_shim::DeviceCache<bool> per_device;
        return per_device.get(q.get_device(), [&] {
            return pex::gdn_lane_ok(
                false,
                [&] {
                    const sycl::device d = q.get_device();
                    return d.has(sycl::aspect::ext_intel_gpu_eu_simd_width) &&
                           d.get_info<sycl::ext::intel::info::device::gpu_eu_simd_width>() >= 16;
                },
                [&] { return ::archi_own::detail::gdn_state_only_supported<HK, HV>(q); });
        });
    }
    static void recurrence(Queue q, float* state, const float* h, const float* gate, const float* beta, const float* z, const float* gamma,
                           float eps, float* y, uint16_t* y16, int64_t T, bool silu) {
        if (T <= 0) return;
        struct RecOps {
            sycl::queue& q; float *state, *y; const float *h, *gate, *beta, *z, *gamma; float eps; uint16_t* y16; int64_t T; bool silu;
            bool own_state_only() const { return ::archi_own::gdn_rec_state_only_own<HK, HV>(q, state, h, gate, beta, T); }
            bool own_fused() const { return ::archi_own::gdn_rec_norm_fused_own<HK, HV>(q, state, h, gate, beta, z, gamma, eps, y16, T, silu); }
            bool own_rec() const { return ::archi_own::gdn_rec_own<HK, HV>(q, state, h, gate, beta, y, T); }
            bool own_norm() const { return ::archi_own::gdn_out_norm_own<HV>(q, y, z, gamma, eps, y16, T, silu); }
        };
        const int rc = pex::gdn_recurrence_dispatch<false>(lane_ok(q), y16 != nullptr, y != nullptr,
                                                           RecOps{q, state, y, h, gate, beta, z, gamma, eps, y16, T, silu});
        if (rc == -1) throw DeviceError("gdn_recurrence: the register-lane kernel (Xe2, 256-GRF mode) does not run on this device");
        if (rc == -2) throw DeviceError("gdn_recurrence: own/'s output norm does not run on this device");
        if (rc == -3) throw DeviceError("gdn_recurrence: own/'s recurrence does not run on this device");
    }
};

template <class F>
inline void gdn_dispatch(int64_t h_k, int64_t h_v, const char* what, F&& f) {
    if (h_k == 16 && h_v == 32) f(Gdn<16, 32>{});
    else throw DeviceError(std::string(what) + ": no kernels for " + std::to_string(h_k) + " key and " + std::to_string(h_v) + " value heads");
}
}  // namespace detail

// ---- KV append, conversions ----------------------------------------------------------------------------------------------------------
template <class HostP>
inline void kv_append(Queue q, const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size,
                      uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
                      const HostP* host_p, const HostP* stage_p) {
    if (T <= 0) return;
    if (page_size > 0 && ::own::flags::qsa_ops_own_on(2)) {
        ::own::qsa_ops_b70::prefill_kv_append_b70(q, K, V, T, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale,
                                                  ::own::qsa_ops_b70::HostPools::from(host_p), ::own::qsa_ops_b70::HostPools::from(stage_p));
        return;
    }
    pe::kv_append_b70(q, K, V, T, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale, pe::HostPools::from(host_p),
                      pe::HostPools::from(stage_p));
}
inline void to_f16(Queue q, const float* x, uint16_t* y, int64_t n) {
    if (n <= 0) return;
    if (::own::flags::head_embed_own_on(32)) ::own::head_embed_ple_b70::to_f16_b70(q, x, y, n); else pe::to_f16_b70(q, x, y, n);
}
inline void bf16_to_f16(Queue q, const uint16_t* x, uint16_t* y, int64_t n) { pe::bf16_to_f16_b70(q, x, y, n); }
inline void round_f16(Queue q, const float* x, float* y, int64_t n) { pe::round_f16_b70(q, x, y, n); }
inline void to_bf16(Queue q, const float* x, uint16_t* y, int64_t n, uint16_t* ylo) {
    if (n <= 0) return;
    if (::own::flags::head_embed_own_on(32)) ::own::head_embed_ple_b70::to_bf16_b70(q, x, y, n, ylo); else pe::to_bf16_b70(q, x, y, n, ylo);
}
inline void blob_dequant(Queue q, const uint8_t* blob, uint16_t* gu16, uint16_t* down16) { pe::blob_dequant_b70<false>(q, blob, gu16, down16); }
inline void blob_dequant_f16(Queue q, const uint8_t* blob, uint16_t* gu16, uint16_t* down16) { pe::blob_dequant_b70<true>(q, blob, gu16, down16); }

// ---- the hyper-connection residual ---------------------------------------------------------------------------------------------------
inline void gr_silu(Queue q, const float* lo, uint16_t* lo16, int64_t T, uint16_t* lo16_lo) { pe::gr_silu_b70(q, lo, lo16, T, lo16_lo); }
inline void gr_norm_rs(Queue q, const float* R, const float* w, float eps, float* rs_out, uint16_t* xn16, int64_t T, uint16_t* xn16_lo) {
    if (T <= 0) return;
    ::own::prefill_prep_b70::gr_norm_rs_b70(q, R, w, eps, rs_out, xn16, T, xn16_lo);
}
inline void gr_mix_r(Queue q, const float* R, const float* rs, const float* w, const float* g, float* mixed, uint16_t* mixed16, int64_t T,
                     uint16_t* mixed_h, uint16_t* mixed16_lo) {
    pe::gr_mix_r_b70(q, R, rs, w, g, mixed, mixed16, T, mixed_h, mixed16_lo);
}
inline void gr_write_norm_rs(Queue q, float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w, float eps, float* rs_out,
                             uint16_t* xn16, int64_t T, uint16_t* xn16_lo) {
    pe::gr_write_norm_rs_b70(q, R, bo, inj, inj_ld, w, eps, rs_out, xn16, T, xn16_lo);
}
/// `tb`: the control-vector tables (dir, s, on), `mode`: its mode, n_embd / hc: its shape.
template <class Tables, class Mode>
inline void gr_write_cvec_norm_rs(Queue q, const Tables& tb, int64_t n_embd, int64_t hc, const Mode& mode, float* R, const float* bo,
                                  const float* inj, int64_t inj_ld, int64_t layer, const float* w, float eps, float* rs_out, uint16_t* xn16,
                                  int64_t T, uint16_t* xn16_lo) {
    if (tb.dir == nullptr || n_embd != N || hc != HC) throw DeviceError("gr_write_cvec_norm_rs: no control vector");
    const float* dir2 = nullptr;
    const float* s2 = nullptr;
    const float* req_scale2 = nullptr;
    if constexpr (requires { tb.dir2; tb.s2; tb.req_scale2; }) {
        dir2 = tb.dir2;
        s2 = tb.s2;
        req_scale2 = tb.req_scale2;
    }
    pe::gr_write_cvec_norm_rs_b70(q, R, bo, inj, inj_ld, layer, tb.dir, tb.s, tb.on, mode, w, eps, rs_out, xn16, T, xn16_lo,
                                  tb.req_scale, dir2, s2, req_scale2);
}
inline void gr_write(Queue q, float* R, const float* bo, const float* inj, int64_t inj_ld, int64_t T) { pe::gr_write_b70(q, R, bo, inj, inj_ld, T); }
inline void gr_broadcast(Queue q, const float* e, float* R, int64_t T) {
    if (T <= 0) return;
    if (::own::flags::head_embed_own_on(16)) ::own::head_embed_ple_b70::gr_broadcast_b70(q, e, R, T); else pe::gr_broadcast_b70(q, e, R, T);
}

// ---- GatedDeltaNet -------------------------------------------------------------------------------------------------------------------
inline void gdn_gates(Queue q, const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, int64_t h_k, int64_t h_v) {
    detail::gdn_dispatch(h_k, h_v, "gdn_gates", [&](auto g) { decltype(g)::gates(q, ab, dt, ssm_a, gate, beta, T); });
}
inline void gdn_conv(Queue q, float* history, const float* qkv, const float* conv_w, float* h, int64_t T, float eps, int64_t h_k, int64_t h_v) {
    detail::gdn_dispatch(h_k, h_v, "gdn_conv", [&](auto g) { decltype(g)::conv(q, history, qkv, conv_w, h, T, eps); });
}
inline void gdn_recurrence(Queue q, float* state, const float* h, const float* gate, const float* beta, const float* z, const float* gamma,
                           float eps, float* y, uint16_t* y16, int64_t T, int64_t h_k, int64_t h_v, bool silu) {
    detail::gdn_dispatch(h_k, h_v, "gdn_recurrence", [&](auto g) { decltype(g)::recurrence(q, state, h, gate, beta, z, gamma, eps, y, y16, T, silu); });
}

// ---- routing, MoE gather / scatter, attention prep -----------------------------------------------------------------------------------
/// Top-8 routing of the 256 experts (32 lanes x 8 values: route_b70<8>); any other count is a caller error.
inline void route(Queue q, const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert) {
    if (n_expert != 256) throw DeviceError("route: the Q4 build routes 256 experts, got " + std::to_string(n_expert));
    ::own::prefill_prep_b70::route_b70<8>(q, logits, ids, weights, T);
}
inline void swiglu_interleaved(Queue q, const float* gu, uint16_t* h16, int64_t n) {
    if (n > 0) ::own::prefill_moe_ops_b70::swiglu_interleaved_b70(q, gu, h16, n);
}
inline void swiglu_pair(Queue q, const float* g, const float* u, uint16_t* h16, int64_t n, int64_t width) {
    if (n > 0) ::own::prefill_moe_ops_b70::swiglu_pair_b70(q, g, u, h16, n, width);
}
inline void gather_rows16(Queue q, const uint16_t* x16, const int32_t* src, uint16_t* dst16, int64_t n, int64_t width) {
    if (n > 0) ::own::prefill_moe_ops_b70::gather_rows16_b70(q, x16, src, dst16, n, width);
}
inline void gather_rows(Queue q, const float* x, const int32_t* src, float* dst, int64_t n, int64_t width) {
    if (n > 0) ::own::prefill_moe_ops_b70::gather_rows_b70(q, x, src, dst, n, width);
}
inline void scatter_rows(Queue q, const float* src, const int32_t* dst_row, float* dst, int64_t n, int64_t width) {
    if (n > 0) ::own::prefill_moe_ops_b70::scatter_rows_b70(q, src, dst_row, dst, n, width);
}
inline void moe_combine(Queue q, const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg, float* bo, int64_t T) {
    if (T > 0) ::own::prefill_moe_ops_b70::moe_combine_b70(q, Dm, slot, w, shared, sg, bo, T, N);
}
inline void rms_rows(Queue q, float* x, const float* w, int64_t rows, int64_t cols, int64_t ld, float eps) {
    if (rows > 0) ::own::prefill_prep_b70::rms_rows_b70(q, x, w, rows, cols, ld, eps);
}
template <class Scaling>
inline void rope(Queue q, float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0, const Scaling& scaling) {
    if (T <= 0 || heads <= 0) return;
    if (!(dim >= 64 && ld >= heads * dim)) throw DeviceError("rope: unsupported shape (needs dim >= 64 and ld >= heads * dim)");
    ::own::qsa_ops_b70::prefill_rope_b70(q, x, T, heads, dim, ld, pos0, scaling);
}
inline void split_q(Queue q, const float* qf, float* qo, int64_t T) {
    if (T > 0) ::own::prefill_prep_b70::split_q_b70(q, qf, qo, T);
}
inline void gate_attn(Queue q, const float* a, const float* qf, uint16_t* o16, int64_t T) {
    if (T > 0) ::own::prefill_prep_b70::gate_attn_b70(q, a, qf, o16, T);
}

}  // namespace own::xe_orch::prefill_kernels
