// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/prefill/kernels.hpp"
#include "archi/kernels/cvec.hpp"
#include "archi/kernels/router_top10.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_prefill_kernels_b70.hpp"
#include "runtime/prefill_shim_m20_b70.hpp"

namespace archi::prefill {
namespace {
namespace orch = ::own::xe_orch::prefill_kernels;
namespace ps = archi_own::prefill_shim_m20_b70;
sycl::queue& Q(void* stream) { return core::Runtime::get().stream(stream); }
}

void kv_append(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size,
               uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
               void* stream, const archi::kernels::KvHostPools* host_p, const archi::kernels::KvHostPools* stage_p) {
    orch::kv_append(Q(stream), K, V, T, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale, host_p, stage_p);
}
void to_f16(const float* x, uint16_t* y, int64_t n, void* stream) { orch::to_f16(Q(stream), x, y, n); }
void bf16_to_f16(const uint16_t* x, uint16_t* y, int64_t n, void* stream) { orch::bf16_to_f16(Q(stream), x, y, n); }
void round_f16(const float* x, float* y, int64_t n, void* stream) { orch::round_f16(Q(stream), x, y, n); }
void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream, uint16_t* ylo) { orch::to_bf16(Q(stream), x, y, n, ylo); }
void blob_dequant(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) { orch::blob_dequant(Q(stream), blob, gu16, down16); }
void blob_dequant_f16(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) { orch::blob_dequant_f16(Q(stream), blob, gu16, down16); }
void gr_silu(const float* lo, uint16_t* lo16, int64_t T, void* stream, uint16_t* lo16_lo) { orch::gr_silu(Q(stream), lo, lo16, T, lo16_lo); }
void gr_norm_rs(const float* R, const float* w, float eps, float* rs_out, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo) { orch::gr_norm_rs(Q(stream), R, w, eps, rs_out, xn16, T, xn16_lo); }
void gr_mix_r(const float* R, const float* rs, const float* w, const float* g, float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    orch::gr_mix_r(Q(stream), R, rs, w, g, mixed, mixed16, T, mixed_h, mixed16_lo);
}
void gr_write_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w, float eps, float* rs_out, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo) {
    orch::gr_write_norm_rs(Q(stream), R, bo, inj, inj_ld, w, eps, rs_out, xn16, T, xn16_lo);
}
void gr_write_cvec_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, int64_t layer, const float* w, float eps, float* rs_out, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo) {
    const kernels::Cvec& cv = kernels::cvec();
    orch::gr_write_cvec_norm_rs(Q(stream), kernels::cvec_tables(), cv.n_embd, cv.hc, cv.mode, R, bo, inj, inj_ld, layer, w, eps, rs_out, xn16, T, xn16_lo);
}
void gr_write(float* R, const float* bo, const float* inj, int64_t inj_ld, int64_t T, void* stream) { orch::gr_write(Q(stream), R, bo, inj, inj_ld, T); }
void gr_broadcast(const float* e, float* R, int64_t T, void* stream) { orch::gr_broadcast(Q(stream), e, R, T); }
void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, void* stream, int64_t h_k, int64_t h_v) {
    orch::gdn_gates(Q(stream), ab, dt, ssm_a, gate, beta, T, h_k, h_v);
}
void gdn_conv(float* history, const float* qkv, const float* conv_w, float* h, int64_t T, float eps, void* stream, int64_t h_k, int64_t h_v) {
    orch::gdn_conv(Q(stream), history, qkv, conv_w, h, T, eps, h_k, h_v);
}
void gdn_recurrence(float* state, const float* h, const float* gate, const float* beta, const float* z, const float* gamma, float eps, float* y, uint16_t* y16, int64_t T, void* stream, int64_t h_k, int64_t h_v, bool silu) {
    orch::gdn_recurrence(Q(stream), state, h, gate, beta, z, gamma, eps, y, y16, T, h_k, h_v, silu);
}
void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, void* stream) {
    ps::route_dispatch(
        n_expert, [&] { orch::route(Q(stream), logits, ids, weights, T, n_expert); },
        [&] { archi::kernels::router_top10(logits, (int) T, (int) n_expert, 10, ids, weights, stream); });
}
void swiglu_interleaved(const float* gu, uint16_t* h16, int64_t n, void* stream) { orch::swiglu_interleaved(Q(stream), gu, h16, n); }
void swiglu_pair(const float* g, const float* u, uint16_t* h16, int64_t n, void* stream, int64_t width) { orch::swiglu_pair(Q(stream), g, u, h16, n, width); }
void gather_rows16(const uint16_t* x16, const int32_t* src, uint16_t* dst16, int64_t n, int64_t width, void* stream) { orch::gather_rows16(Q(stream), x16, src, dst16, n, width); }
void gather_rows(const float* x, const int32_t* src, float* dst, int64_t n, int64_t width, void* stream) { orch::gather_rows(Q(stream), x, src, dst, n, width); }
void scatter_rows(const float* src, const int32_t* dst_row, float* dst, int64_t n, int64_t width, void* stream) { orch::scatter_rows(Q(stream), src, dst_row, dst, n, width); }
void moe_combine(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg, float* bo, int64_t T, void* stream) {
    orch::moe_combine(Q(stream), Dm, slot, w, shared, sg, bo, T);
}
void rms_rows(float* x, const float* w, int64_t rows, int64_t cols, int64_t ld, float eps, void* stream) { orch::rms_rows(Q(stream), x, w, rows, cols, ld, eps); }
void rope(float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0, const archi::kernels::RopeScaling& scaling, void* stream) { orch::rope(Q(stream), x, T, heads, dim, ld, pos0, scaling); }
void split_q(const float* qf, float* q, int64_t T, void* stream) { orch::split_q(Q(stream), qf, q, T); }
void gate_attn(const float* a, const float* qf, uint16_t* o16, int64_t T, void* stream) { orch::gate_attn(Q(stream), a, qf, o16, T); }

}
