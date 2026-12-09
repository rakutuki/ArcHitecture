// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/kernels/xe_orch_iq_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/xe_orch_iq_b70.hpp - ArcHitecture Phase 18 Batch 2B: the host-side orchestration of the i-quant kernels (what
// the iq_kernels shim held: validation, the q8_1 quantizer, the Hadamard rotation, iq_mmvq, the dequantizers, the
// embedding gather and the grouped native experts).  Pure MIT, header only.  The engine's own types (NativeExpertLayout, the
// queue lookup, expert_own.cpp's entry points, the SwiGLU limit) stay in the shim: the layout is a template parameter, the
// expert_own hooks a policy object (a separate translation unit, so none of its kernels is built here), the limit a value.
// Includes exactly the kernel headers iq_kernels.cpp included, so its device image is unchanged.
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>

#include "../../kernels/xe_shim_helpers_b70.hpp"
#include "../../kernels/xe_device_helpers_b70.hpp"
#include "../../kernels/m52_m53_flags_b70.hpp"
#include "decode_ops_b70.hpp"
#include "head_embed_ple_b70.hpp"
#include "../../kernels/hadamard_b70.hpp"
#include "iq_dequant_b70.hpp"
#include "iq_expert_default_b70.hpp"
#include "../../kernels/iq_ggml_grids_mit.hpp"
#include "iq_mmvq_b70.hpp"
#include "../../kernels/m15_common_b70.hpp"
#include "../../kernels/xe_host_meta_b70.hpp"

namespace own::xe_orch::iq {

namespace gg = ::own::iq_ggml;
namespace ied = ::own::iq_expert_default_b70;
namespace xh = ::own::xe_host_meta;
using ::own::xe_shim::DeviceError;
using ::own::xe_shim::finish_if_sync;

// the block sizes the host header's constants stand for
static_assert(xh::kBlkIq2xxs == sizeof(gg::block_iq2_xxs) && xh::kBlkIq2xs == sizeof(gg::block_iq2_xs) &&
              xh::kBlkIq3xxs == sizeof(gg::block_iq3_xxs) && xh::kBlkIq4nl == sizeof(gg::block_iq4_nl) &&
              xh::kBlkIq3s == sizeof(gg::block_iq3_s) && xh::kBlkIq2s == sizeof(gg::block_iq2_s) &&
              xh::kBlkIq1m == sizeof(gg::block_iq1_m) && xh::kBlkIq1s == sizeof(gg::block_iq1_s) &&
              xh::kBlkIq4xs == sizeof(gg::block_iq4_xs) && xh::kBlkQ2K == sizeof(gg::block_q2_K) &&
              xh::kBlkQ3K == sizeof(gg::block_q3_K) && xh::kBlkQ2_0 == sizeof(::own::iq_prim::block_q2_0_64) &&
              xh::kBlkQ4K == sizeof(gg::block_q4_K) && xh::kBlkQ5K == sizeof(gg::block_q5_K) &&
              xh::kBlkQ51 == sizeof(gg::block_q5_1) && xh::kBlkQ80 == sizeof(gg::block_q8_0) &&
              xh::kBlkQ50 == sizeof(gg::block_q5_0) && xh::kBlkQ40 == sizeof(gg::block_q4_0) &&
              xh::kBlkQ41 == sizeof(gg::block_q4_1) && xh::kBlkQ6K == sizeof(gg::block_q6_K) &&
              xh::kBlkTq2t == sizeof(gg::block_tq2_t) && xh::kBlkTqk6 == sizeof(gg::block_tqk6) &&
              xh::kBlkTqk7 == sizeof(gg::block_tqk7) && xh::kQ81Bytes == sizeof(gg::block_q8_1),
              "own/kernels/xe_host_meta_b70.hpp block sizes");

inline void require(bool ok, const char* what) {
    if (!ok) throw DeviceError(std::string(what) + ": bad arguments");
}

// APR's Hadamard block must be a power of two dividing the row width
inline void require_hadamard(int64_t width, int block, const char* what) {
    if (!::own::hadamard_b70::block_ok(width, block))
        throw DeviceError(std::string(what) + ": Hadamard block " + std::to_string(block) +
                          " is not a power of two dividing the row width " + std::to_string(width) +
                          " (hadamard.txt's block and the expert widths disagree)");
}

inline size_t local_mem_bytes(sycl::queue& q) {
    static ::own::xe_shim::DeviceCache<size_t> per_device;
    const sycl::device d = q.get_device();
    return per_device.get(d, [&d] { return (size_t) d.get_info<sycl::info::device::local_mem_size>(); });
}

/// The engine's layout struct (`Lay`: gu_type, up_type, d_type, n_embd, n_ff, gu_row, up_row, d_row, up_off, down_off, had_block).
template <class Lay>
inline ::own::m15::ExpertLayoutPod layout_pod(const Lay& L) {
    ::own::m15::ExpertLayoutPod p;
    p.gu_type = L.gu_type;
    p.up_type = L.up_type;
    p.d_type = L.d_type;
    p.n_embd = (int) L.n_embd;
    p.n_ff = (int) L.n_ff;
    p.gu_row = L.gu_row;
    p.up_row = L.up_row;
    p.d_row = L.d_row;
    p.up_off = L.up_off;
    p.down_off = L.down_off;
    p.had_block = L.had_block;
    return p;   // d_signs (floats) travels separately: the pod's is the int8 mirror
}

inline bool embed_type_supported(int t) noexcept { return xh::is_iq(t) || t == 30; }

/// The layout of one expert blob (`Lay` the engine's NativeExpertLayout).
template <class Lay>
inline Lay native_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, int up_type) {
    const auto c = xh::expert_layout_calc(gu_type, d_type, n_embd, n_ff, up_type);
    Lay L;
    L.gu_type = c.gu_type;
    L.d_type = c.d_type;
    L.up_type = c.up_type;
    L.n_embd = c.n_embd;
    L.n_ff = c.n_ff;
    L.gu_row = c.gu_row;
    L.up_row = c.up_row;
    L.d_row = c.d_row;
    L.up_off = c.up_off;
    L.down_off = c.down_off;
    L.bytes = c.bytes;
    return L;
}

// the experts' activations with the canonical scale: one scale for each 256 values where the rows are whole 256s, one for each 32 otherwise
inline void quantize_q8_1_rows(sycl::queue& q, void* stream, const float* x, int64_t n_rows, int64_t n_cols, void* y) {
    if ((long long) n_rows * n_cols <= 0) return;
    require(n_cols % 32 == 0, "quantize_q8_1_rows");
    finish_if_sync(stream, ::own::decode_ops_b70::quantize_q8_1_rows_b70(q, x, n_rows, n_cols, y));
}

inline void hadamard_rows(sycl::queue& q, void* stream, const float* x, float* y, int64_t rows, int64_t width, int block,
                          const float* signs) {
    if (rows <= 0) return;
    require_hadamard(width, block, "hadamard_rows");
    finish_if_sync(stream, ::own::hadamard_b70::launch_hadamard_rows<float>(q, x, y, rows, width, block, signs));
}

inline void hadamard_rows_f16(sycl::queue& q, void* stream, uint16_t* x, int64_t rows, int64_t width, int block,
                              const float* signs) {
    if (rows <= 0) return;
    require_hadamard(width, block, "hadamard_rows_f16");
    auto* h = reinterpret_cast<sycl::half*>(x);
    finish_if_sync(stream, ::own::hadamard_b70::launch_hadamard_rows<sycl::half>(q, h, h, rows, width, block, signs));
}

/// The device copy (made on `q`, the engine's compute queue) of a host sign vector, one per (device, host vector, width).
inline const float* hadamard_device_signs(sycl::queue& q, int device, const float* host, int width) {
    if (host == nullptr || width <= 0) return nullptr;
    static xh::SignTable<float*> table;
    return table.get(device, host, width, [&] {
        float* d = sycl::malloc_device<float>((size_t) width, q.get_device(), q.get_context());
        if (d == nullptr) throw DeviceError("hadamard_device_signs: device allocation failed");
        q.memcpy(d, host, (size_t) width * sizeof(float));
        q.wait_and_throw();
        return d;
    });
}

inline void iq_mmvq(sycl::queue& q, void* stream, int t, const void* w, const void* x_q8_1, float* y, int n_in, int n_out,
                    int ncols) {
    sycl::event e;
    if (!::own::iq_mmvq_b70::dispatch_iq_mmvq(q, t, (const uint8_t*) w, xh::iq_row_bytes(t, n_in), (const gg::block_q8_1*) x_q8_1,
                                              y, n_in, n_out, ncols, e))
        throw DeviceError("iq_mmvq: type " + std::to_string(t) + " is not supported");
    finish_if_sync(stream, e);
}

inline void iq_dequant_f16(sycl::queue& q, void* stream, int t, const void* src, int64_t n, uint16_t* dst) {
    require(n % 256 == 0 && xh::is_iq(t), "iq_dequant_f16");
    finish_if_sync(stream, ::own::iq_dequant_b70::launch_dequant_flat<sycl::half>(q, t, src, n, (sycl::half*) dst));
}

inline void iq_dequant_f32(sycl::queue& q, void* stream, int t, const void* src, int64_t n, float* dst) {
    require(n % 256 == 0 && embed_type_supported(t), "iq_dequant_f32");
    finish_if_sync(stream, ::own::iq_dequant_b70::launch_dequant_flat<float>(q, t, src, n, dst));
}

inline void iq_embed_rows(sycl::queue& q, void* stream, int t, const void* table, size_t row_bytes, const int32_t* tokens,
                          int64_t n_tok, int64_t n_embd, float* out) {
    if (n_tok <= 0) return;
    require(n_embd % 256 == 0 && embed_type_supported(t), "iq_embed_rows");
    // M5-3: own/'s gather, the same bits, for IQ4_XS (23), IQ4_NL (20), Q8_0 (8), BF16 (30); the other types gather in iq_dequant_b70
    if ((t == 23 || t == 20 || t == 8 || t == 30) && ::own::flags::head_embed_own_on(8))
        finish_if_sync(stream, ::own::head_embed_ple_b70::iq_embed_rows_b70(q, t, table, row_bytes, tokens, n_tok, n_embd, out));
    else
        finish_if_sync(stream, ::own::iq_dequant_b70::launch_embed_rows(q, t, table, row_bytes, tokens, n_tok, n_embd, out));
}

inline void iq_dequant_gu_f16(sycl::queue& q, void* stream, int t, const void* gate, const void* up, int64_t n_ff, int64_t n_embd,
                              uint16_t* dst) {
    require(n_embd % 256 == 0 && xh::is_iq(t), "iq_dequant_gu_f16");
    finish_if_sync(stream, ::own::iq_dequant_b70::launch_dequant_gu_f16(q, t, gate, up, n_ff, n_embd, (sycl::half*) dst));
}

inline void iq_dequant_expert_f16(sycl::queue& q, void* stream, int t, const void* gate, const void* up, int64_t n_ff,
                                  int64_t n_embd, uint16_t* gu_dst, int dt, const void* down, uint16_t* d_dst) {
    require(n_embd % 256 == 0 && xh::is_iq(t) && xh::is_iq(dt), "iq_dequant_expert_f16");
    finish_if_sync(stream, ::own::iq_dequant_b70::launch_dequant_expert_f16(q, t, gate, up, n_ff, n_embd, (sycl::half*) gu_dst, dt,
                                                                           down, (sycl::half*) d_dst));
}

/// Grouped native experts.  `Lay`: the engine's layout (d_signs included); `Hooks`: expert_own.cpp's entry points -
/// prof_queue() (ex_parity's profiling queue or nullptr), force_default(), own_mode(), down_own_mode(),
/// gu_own(q, cap_groups, grp_ptr, grp_start, n_groups, ent_tok, x_q81, h_q81, ev, gate, up), down_own(q, cap_groups, grp_ptr,
/// grp_start, n_groups, ent_dst, h_q81, out, ev), prof_note(gu_event, down_event).  `lim`: the SwiGLU limit.
template <class Lay, class Hooks>
inline void native_expert_grouped(sycl::queue& sq, void* stream, const Lay& L, const unsigned long long* grp_ptr,
                                  const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
                                  int64_t cap_groups, int64_t cap_entries, const void* x_q8_1, void* scratch, float* out,
                                  int64_t grid_groups, float lim, const Hooks& hooks) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    sycl::queue* const prof_q = hooks.prof_queue();   // ex_parity's profiling queue while it times a call (else nullptr)
    sycl::queue& q = prof_q != nullptr ? *prof_q : sq;   // in order: the launches below follow one another
    // upstream 0bc1594: the gate/up and down grids take grid_groups rows of groups; ARCHI_GROUPED_V1=1: a row per possible group (A/B)
    static const bool v1 = xh::grouped_v1_env();
    // APR: Hadamard-folded down weights take the rotated h, so h exists as floats first (the separate passes)
    const bool had = L.had_block > 0;
    if (had) require_hadamard(L.n_ff, L.had_block, "native_expert_grouped");
    // upstream's expert mode 8: gate/up for the grid formats and IQ4_XS, down for IQ4_NL and Q2_0, each where its local memory fits;
    // never for a call whose grid strides over the groups (a verify window's PCIe call)
    const bool m8 = !(grid_groups > 0 && grid_groups < cap_groups) && !had && !hooks.force_default() && xh::exp_mode8_env();
    const size_t xbytes = (size_t) ied::kEntriesPass * (size_t) (L.n_embd / 32) * sizeof(gg::block_q8_1);
    const size_t grid_bytes = L.gu_type == 22 ? sizeof(gg::iq2s_grid) : L.gu_type == 16 ? sizeof(gg::iq2xxs_grid)
                              : L.gu_type == 18 ? sizeof(gg::iq3xxs_grid) : L.gu_type == 21 ? sizeof(gg::iq3s_grid) : 0;
    const bool fused_gu = m8 && (L.up_type < 0 || L.up_type == L.gu_type) &&
                          (L.gu_type == 16 || L.gu_type == 18 || L.gu_type == 21 || L.gu_type == 22 || L.gu_type == 23) &&
                          grid_bytes + xbytes + (size_t) ied::kEntriesPass * ied::kM8Rows * sizeof(float) <= local_mem_bytes(q);
    const bool lds_down = m8 && (L.d_type == 20 || L.d_type == 42) &&
                          (size_t) ied::kEntriesPass * (size_t) (L.n_ff / 32) * sizeof(gg::block_q8_1) <= local_mem_bytes(q);
    const int ex_own = hooks.own_mode();   // ARCHI_EXPERT_OWN (default 1; 0 = off): the mode-8 launches from own/ where it has them
    const auto* X = (const gg::block_q8_1*) x_q8_1;
    sycl::event e_gu;
    const sycl::event e = ied::launch_native_expert_grouped(
        q, layout_pod(L), L.d_signs, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, X, scratch, out,
        grid_groups, lim, v1, fused_gu, lds_down, e_gu,
        [&](sycl::event& ev, float* gate, float* up, gg::block_q8_1* hq) {   // the fused gate/up + SwiGLU + q8_1
            return ex_own != 0 && hooks.gu_own(q, (size_t) cap_groups, grp_ptr, grp_start, n_groups, ent_tok, X, hq, ev, gate, up);
        },
        [&](sycl::event& ev, gg::block_q8_1* hq) {   // M4-1: ARCHI_EXPERT_OWN_DOWN (default 1), not bit-identical (ex_parity --ex-tol)
            return ex_own != 0 && hooks.down_own_mode() != 0 &&
                   hooks.down_own(q, (size_t) cap_groups, grp_ptr, grp_start, n_groups, ent_dst, hq, out, ev);
        });
    if (prof_q != nullptr) hooks.prof_note(e_gu, e);
    finish_if_sync(stream, e);
}

/// native_expert_grouped with the queue looked up only when there is work (cap_groups/cap_entries > 0).
template <class GetQueueFn, class Lay, class Hooks>
inline void native_expert_grouped_lazy(GetQueueFn&& get_q, void* stream, const Lay& L, const unsigned long long* grp_ptr,
                                       const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                       const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const void* x_q8_1,
                                       void* scratch, float* out, int64_t grid_groups, float swiglu_limit, const Hooks& hooks) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    native_expert_grouped(get_q(), stream, L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_1,
                          scratch, out, grid_groups, swiglu_limit, hooks);
}

/// The same for BF16 experts, against the tokens' FP32 rows `x`.
template <class Lay>
inline void native_expert_grouped_bf16(sycl::queue& q, void* stream, const Lay& L, const unsigned long long* grp_ptr,
                                       const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                       const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const float* x, void* scratch,
                                       float* out, int64_t grid_groups, float lim) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    if (L.gu_type != 30 || L.d_type != 30) throw DeviceError("native_expert_grouped_bf16: not a BF16 expert");
    finish_if_sync(stream, ied::launch_native_expert_grouped_bf16(q, layout_pod(L), grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
                                                                  cap_groups, cap_entries, x, scratch, out, grid_groups, lim));
}

/// Lazy host-side dispatch (ABI entries call these with lambdas, so the entry TU carries no control flow): the device signs, or nullptr
/// when there is nothing to upload.
template <class GetQueueFn, class GetDevFn>
inline const float* hadamard_device_signs_lazy(GetQueueFn&& get_q, GetDevFn&& get_dev, const float* host, int width) {
    if (host == nullptr || width <= 0) return nullptr;
    return hadamard_device_signs(get_q(), get_dev(), host, width);
}

}  // namespace own::xe_orch::iq
