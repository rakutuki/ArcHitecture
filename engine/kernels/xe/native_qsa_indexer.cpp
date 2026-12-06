// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/native_qsa_indexer.hpp"
#include "archi/kernels/rope_scaling.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_native_qsa_indexer_b70.hpp"
#include "kernels/xe_shim_tail_m20_b70.hpp"
#include <atomic>
namespace archi::kernels {
namespace {
namespace orch = ::own::xe_orch::native_qsa_indexer;
using RT = ::own::xe_orch::tail::Rt<core::Runtime>;
std::atomic<bool> enabled{false};
}
void native_qsa_indexer_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_qsa_indexer_enabled() { return enabled.load(std::memory_order_relaxed); }
void native_qsa_indexer_append_steps(const float* raw, const int32_t* relative_pos_device, int pos_stride, int n_steps, int32_t pos_base,
                                     const float* gamma, float epsilon, const QsaIndexerBuffers& b, const QsaShapes& s, int64_t max_cells,
                                     const RopeScaling& scaling, void* stream) {
    orch::append_steps<RT>(stream, raw, relative_pos_device, pos_stride, n_steps, pos_base, gamma, epsilon, b, s, max_cells, scaling,
                           rope_scaling_invalid(scaling) != nullptr);
}
void native_qsa_indexer_append_steps_layers(const float* raw0, int64_t raw_stride, const int32_t* relative_pos_device, int pos_stride, int n_steps,
                                            int32_t pos_base, float epsilon, const QsaIndexerLayers& L, int n_layers, const QsaShapes& s,
                                            int64_t max_cells, const RopeScaling& scaling, void* stream) {
    orch::append_steps_layers<RT>(stream, raw0, raw_stride, relative_pos_device, pos_stride, n_steps, pos_base, epsilon, L, n_layers,
                                  n_layers <= QsaIndexerLayers::kMax, s, max_cells, scaling, rope_scaling_invalid(scaling) != nullptr);
}

void native_qsa_sync_pooled_bf16(const float* pooled, uint16_t* pooled_bf16, int64_t n_floats, void* stream) {
    orch::sync_pooled_bf16<RT>(stream, pooled, pooled_bf16, n_floats);
}
void native_qsa_indexer_append(const float* raw, const int32_t* relative_pos_device, int32_t pos_base, const float* gamma, float epsilon,
                               const QsaIndexerBuffers& b, const QsaShapes& s, int64_t max_cells, const RopeScaling& scaling, void* stream) {
    native_qsa_indexer_append_steps(raw, relative_pos_device, 0, 1, pos_base, gamma, epsilon, b, s, max_cells, scaling, stream);
}
void native_qsa_indexer_append_batch(const float* raw, int64_t n, int64_t p0, int32_t pos_base, const float* gamma, float epsilon,
                                     const QsaIndexerBuffers& b, const QsaShapes& s, int64_t max_cells, const RopeScaling& scaling, void* stream) {
    orch::append_batch<RT>(stream, raw, n, p0, pos_base, gamma, epsilon, b, s, max_cells, scaling, rope_scaling_invalid(scaling) != nullptr);
}
}
