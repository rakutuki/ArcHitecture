// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/dequant_bf16.hpp"
#include "archi/kernels/iq_kernels.hpp"
#include "archi/kernels/native_mmvq.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_dequant_bf16_b70.hpp"
#include "kernels/xe_shim_tail_m20_b70.hpp"
namespace archi::kernels {
namespace ob = ::own::xe_orch::dequant_bf16;
using RT = ::own::xe_orch::tail::Rt<core::Runtime>;
bool dequant_bf16_supported(int t) noexcept { return ob::dequant_supported(t); }
void dequant_bf16(int t, const void* blocks, int64_t row0, int64_t rows, int64_t cols, uint16_t* out, void* stream) { ob::dequant_bf16<RT>(stream, t, blocks, row0, rows, cols, out); }
void dequant_f16(int t, const void* blocks, int64_t row0, int64_t rows, int64_t cols, uint16_t* out, void* stream) {
    ob::dequant_f16<RT>(stream, t, blocks, row0, rows, cols, out,
                        [&] { iq_dequant_f16(t, (const uint8_t*) blocks + (size_t) row0 * iq_row_bytes(t, cols), rows * cols, out, stream); });
}
void dequant_f32(int t, const void* blocks, int64_t row0, int64_t rows, int64_t cols, float* out, void* stream) {
    ob::dequant_f32<RT>(stream, t, blocks, row0, rows, cols, out,
                        [&] { iq_dequant_f32(t, (const uint8_t*) blocks + (size_t) row0 * iq_row_bytes(t, cols), rows * cols, out, stream); });
}
}
