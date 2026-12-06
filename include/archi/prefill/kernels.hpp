// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "archi/kernels/kv_stream.hpp"
#include "archi/kernels/rope_scaling.hpp"

#include <cstdint>

namespace archi::prefill {

void gr_norm_rs(const float* R, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream,
                uint16_t* xn16_lo = nullptr);

void gr_mix_r(const float* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16,
              int64_t T, void* stream, uint16_t* mixed_h = nullptr, uint16_t* mixed16_lo = nullptr);

void gr_write_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next, float eps,
                      float* rs, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo = nullptr);

void gr_silu(const float* lo, uint16_t* lo16, int64_t T, void* stream, uint16_t* lo16_lo = nullptr);

void gr_write(float* R, const float* bo, const float* inj, int64_t inj_ld, int64_t T, void* stream);

void gr_write_cvec_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, int64_t layer,
                           const float* w_norm_next, float eps, float* rs_out, uint16_t* xn16, int64_t T, void* stream,
                           uint16_t* xn16_lo = nullptr);

void gr_broadcast(const float* e, float* R, int64_t T, void* stream);

void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, void* stream,
               int64_t h_k = 16, int64_t h_v = 48);

void gdn_conv(float* history, const float* qkv, const float* conv_w, float* h, int64_t T, float eps, void* stream,
              int64_t h_k = 16, int64_t h_v = 48);

void gdn_recurrence(float* state, const float* h, const float* gate, const float* beta, const float* z,
                    const float* gamma, float eps, float* y, uint16_t* y16, int64_t T, void* stream, int64_t h_k = 16,
                    int64_t h_v = 48, bool silu = false);

void gdn_own_force(int mode);

bool gdn_rec_lane_ok(void* stream);

void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, void* stream);

void blob_dequant(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream);

void swiglu_interleaved(const float* gu, uint16_t* h16, int64_t n, void* stream);

void swiglu_pair(const float* g, const float* u, uint16_t* h16, int64_t n, void* stream, int64_t width = 640);

void gather_rows16(const uint16_t* x16, const int32_t* src, uint16_t* dst16, int64_t n, int64_t width, void* stream);

void gather_rows(const float* x, const int32_t* src, float* dst, int64_t n, int64_t width, void* stream);

void scatter_rows(const float* src, const int32_t* dst_row, float* dst, int64_t n, int64_t width, void* stream);

void moe_combine(const float* D, const int32_t* slot, const float* w, const float* shared, const float* sg, float* bo,
                 int64_t T, void* stream);

void prefill_moe_ops_prof_override(int mode);

void rms_rows(float* x, const float* w, int64_t rows, int64_t cols, int64_t ld, float eps, void* stream);

void rope(float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0,
          const archi::kernels::RopeScaling& scaling, void* stream);

void split_q(const float* q_full, float* q, int64_t T, void* stream);

void gate_attn(const float* attn, const float* q_full, uint16_t* out16, int64_t T, void* stream);

void kv_append(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size,
               uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
               void* stream, const archi::kernels::KvHostPools* host = nullptr,
               const archi::kernels::KvHostPools* stage = nullptr);

void to_f16(const float* x, uint16_t* y, int64_t n, void* stream);
void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream, uint16_t* ylo = nullptr);

void bf16_to_f16(const uint16_t* x, uint16_t* y, int64_t n, void* stream);

void round_f16(const float* x, float* y, int64_t n, void* stream);

void blob_dequant_f16(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream);

}
