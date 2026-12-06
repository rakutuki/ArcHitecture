// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/ple.hpp"
#include "archi/kernels/bf16_gemv.hpp"
#include "archi/kernels/ngram.hpp"
#include "archi/kernels/quantize_act.hpp"
#include "archi/kernels/s2_gemv_q8.hpp"
#include "archi/kernels/native_mmvq.hpp"
#include "archi/kernels/native_ple_postops.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_ple_b70.hpp"
#include "kernels/xe_shim_tail_m20_b70.hpp"
namespace archi::kernels {
namespace {
namespace ox = ::own::xe_orch::ple;
using RT = ::own::xe_orch::tail::Rt<core::Runtime>;
static_assert(ox::own_ple::kNEmbd == NG_N_EMBD && ox::own_ple::kHc == NG_HC && ox::own_ple::kHcDim == NG_HC_DIM &&
              ox::own_ple::kHist == NG_HIST && ox::own_ple::kNgramSize == NGRAM_SIZE && ox::own_ple::kConvKernel == PLE_CONV_KERNEL &&
              ox::own_ple::kRmsEps == NG_RMS_EPS, "own/kernels/ple_b70.hpp geometry drifted from ngram.hpp");

struct XeOps {
    const PleWeights& w;
    void bf16_gemv(const float* emb, const uint16_t* wt, float* y, int k, int m, void* st) const { bf16_gemv_fp32_mmvf(emb, wt, y, k, m, st); }
    void native_quantize_q8_1(const float* emb, void* q8_1, int k, int rows, void* st) const { ::archi::kernels::native_quantize_q8_1(emb, q8_1, k, rows, st); }
    void native_mmvq(int type, const void* wt, const void* q8_1, float* y, int k, int m, int rows, void* st) const { ::archi::kernels::native_mmvq(type, wt, q8_1, y, k, m, rows, st); }
    void quantize_q8_0(const float* x, uint8_t* blocks, int64_t n, void* st) const { ::archi::kernels::quantize_q8_0(x, blocks, n, st); }
    void s2_gemv_q8(const uint8_t* act, const uint8_t* codes, const float* scales, float* y, int k, int m, int tiles, void* st) const { ::archi::kernels::s2_gemv_q8(act, codes, scales, y, k, m, tiles, st); }
    void native_postops(const float* key, const float* hidden, const float* value, const float* hist_rows, const ox::Bufs& b, void* st) const { native_ple_postops(key, hidden, value, hist_rows, w, NativePlePostopsBuffers{b.key, b.query, b.gate, b.gated, b.normalized, b.conv, b.result}, st); }
    size_t native_q8_1_bytes(int k) const { return ::archi::kernels::native_q8_1_bytes(k); }
    size_t native_mmvq_weight_bytes(int type, int k, int m) const { return ::archi::kernels::native_mmvq_weight_bytes(type, k, m); }
    bool native_type_supported(int t) const { return t == 42 || t == 18 || t == 23 || t == 8 || t == kNativeQ8Rows; }
};
}
void ple_set_native_bf16(bool enabled) { ox::native_bf16 = enabled; }
bool ple_native_bf16() { return ox::native_bf16; }
void ple_set_native_postops(bool enabled) { ox::native_postops = enabled; }
bool ple_native_postops_enabled() { return ox::native_postops; }
void ple_history_advance(float* hist, const float* normalized, void* stream) { ox::history_advance(RT::q(stream), stream, hist, normalized); }
uint64_t ple_block_scratch_bytes() { return ox::scratch_bytes(); }
void ple_block(const float* emb, const float* hidden, const float* hist_rows, const PleWeights& w, PleOut& out, void* scratch, void* stream) {
    const ox::Weights ow{w.key_codes, w.key_scales, w.value_bf16, w.norm_key, w.norm_query, w.norm_conv, w.conv1d_f16, w.key_native_data, w.key_native_type, w.key_native_q8_1, w.key_bf16, w.pre_key, w.pre_value}; ox::Out o{out.key, out.value, out.gate, out.gated, out.normalized, out.conv, out.result}; ox::block(XeOps{w}, RT::q(stream), stream, emb, hidden, hist_rows, ow, o, scratch); }
}
