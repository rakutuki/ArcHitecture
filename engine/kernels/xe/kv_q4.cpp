// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/kv_q4.hpp"
#include "archi/kernels/kv_stream.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_kv_q4_b70.hpp"
#include "kernels/xe_shim_tail_m20_b70.hpp"
namespace archi::kernels {
namespace {
namespace orch = ::own::xe_orch::kv_q4;
using RT = ::own::xe_orch::tail::Rt<core::Runtime>;
}
void fwht256_cuda(const float* src, float* dst, int64_t n_rows, void* stream) { orch::fwht256<RT>(stream, src, dst, n_rows); }
void kv_append_q4_steps(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step, int step_stride, int n_steps,
                        const float* kcur, const float* vcur, const QsaShapes& s, void* stream, const KvHostPools* host) {
    orch::append_steps<RT>(stream, k_q4, v_q4, page_table, step, step_stride, n_steps, kcur, vcur, (int) s.n_head_kv, (int) s.page_size, s.head_dim,
                           host ? *host : KvHostPools{});
}
void kv_append_q4_step(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step, const float* kcur, const float* vcur,
                       const QsaShapes& s, void* stream, const KvHostPools* host) {
    kv_append_q4_steps(k_q4, v_q4, page_table, step, 0, 1, kcur, vcur, s, stream, host);
}
void kv_append_q4(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, int64_t pos0, int64_t T, const float* K, const float* V,
                  const QsaShapes& s, void* stream, const KvHostPools* host, const KvHostPools* stage) {
    orch::append_batch<RT>(stream, k_q4, v_q4, page_table, pos0, T, K, V, (int) s.n_head_kv, (int) s.page_size, s.head_dim,
                           host ? *host : KvHostPools{}, stage ? *stage : KvHostPools{});
}
void kv_gather_q4_step(const uint8_t* k_q4, const uint8_t* v_q4, const int32_t* page_table, const int32_t* ids, const int32_t* step,
                       int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch, uint16_t* v_scratch, void* stream) {
    orch::gather_step<RT>(stream, k_q4, v_q4, page_table, ids, step, max_ids, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, k_scratch, v_scratch);
}
}
