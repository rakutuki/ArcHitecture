// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/native_ple_postops.hpp"
#include "archi/kernels/native_gr_norm.hpp"
#include "archi/kernels/ngram.hpp"
#include "archi/kernels/f16_bits.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_native_ple_postops_b70.hpp"
namespace archi::kernels {
namespace ox = ::own::xe_orch::native_ple_postops;
void native_ple_postops(const float* projected_key, const float* hidden, const float* value, const float* history, const PleWeights& w,
                        const NativePlePostopsBuffers& b, void* stream) {
    ox::validate(stream, projected_key, hidden, value, history, w.norm_key, w.norm_query, w.norm_conv, w.conv1d_f16, b.key, b.query, b.gate,
                 b.gated, b.normalized, b.conv, b.result);
    auto& q = core::Runtime::get().stream(stream);
    native_gr_rms_norm_weighted(projected_key, w.norm_key, b.key, ox::N, ox::H, NG_RMS_EPS, stream);
    native_gr_rms_norm_weighted(hidden, w.norm_query, b.query, ox::N, ox::H, NG_RMS_EPS, stream);
    ox::gate_and_gated(q, b.key, b.query, b.gate, value, b.gated);
    native_gr_rms_norm_weighted(b.gated, w.norm_conv, b.normalized, ox::N, ox::H, NG_RMS_EPS, stream);
    ox::conv_residual(q, b.normalized, history, w.conv1d_f16, b.conv, b.result, hidden, b.gated);
}
void native_ple_postops_batch(float* key, float* hidden, const float* value, float* history, const PleWeights& w, float* query_norm, float* gated,
                              float* gate_out, int T, void* stream) { native_ple_postops_batch_snap(key, hidden, value, history, w, query_norm, gated, gate_out, T, nullptr, stream); }
void native_ple_postops_batch_snap(float* key, float* hidden, const float* value, float* history, const PleWeights& w, float* query_norm,
                                   float* gated, float* gate_out, int T, float* snap, void* stream) {
    ox::batch_snap(core::Runtime::get().stream(stream), stream != nullptr, key, hidden, value, history, w.norm_key, w.norm_query, w.norm_conv,
                   w.conv1d_f16, query_norm, gated, gate_out, T, snap);
}
}
