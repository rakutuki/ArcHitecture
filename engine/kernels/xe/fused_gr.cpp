// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/fused_gr.hpp"
#include "archi/kernels/verify_kernels.hpp"
#include "archi/kernels/native_mmvq.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_gr_b70.hpp"

namespace archi::kernels {
namespace {
namespace orch = ::own::xe_orch::gr;
static_assert(kFusedGrMaxT == orch::kFusedGrMaxT, "fused GR window size");
sycl::queue& queue_for(void* stream) { return core::Runtime::get().stream(stream); }
const auto kWait = [](const sycl::event& e, const char* what) { core::Runtime::get().wait(e, what); };
}

void fused_gr_read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream, unsigned long long* stamp_buf,
                         int stamp_i0) {
    auto& q = queue_for(stream);
    const auto stamp = [&q](unsigned long long* buf, int i) { gpu_stamp(buf, i, &q); };
    ARCHI_XE_TRY(core::DeviceError, orch::fused_gr_read_multi(q, !stream, kWait, stamp, a, n_tok, xn_scratch, stamp_buf, stamp_i0);)
}

void fused_gr_quantize_q8_0(const uint16_t* src, uint8_t* dst, int64_t nb, void* stream) {
    orch::fused_gr_quantize_q8_0(queue_for(stream), src, dst, nb);
}

void fused_gr_set_q8_fuse(bool on) { orch::q8_fuse_cell() = on; }
bool fused_gr_q8_fuse() { return orch::q8_fuse_cell(); }

void fused_gr_time_q8(const FusedGrArgs& w, int n_tok, int reps, void* stream, double& bf16_us, double& q8_us, double& q8f_us) {
    const auto read = [stream](const FusedGrArgs* a, int n, float* xn) { fused_gr_read_multi(a, n, xn, stream); };
    const auto quant = [stream](float* mixed, float* xq, int n, int n_tok_) { native_quantize_q8_1(mixed, xq, n, n_tok_, stream); };
    ARCHI_XE_TRY(core::DeviceError, orch::fused_gr_time_q8<FusedGrArgs>(queue_for(stream), read, quant, w, n_tok, reps, bf16_us, q8_us, q8f_us);)
}

void fused_gr_q8_rows_to_bf16(const uint8_t* q8, uint16_t* dst, int64_t ne0, int64_t ne1, void* stream) {
    ARCHI_XE_TRY(core::DeviceError, orch::fused_gr_q8_rows_to_bf16(queue_for(stream), q8, dst, ne0, ne1);)
}

bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr) { return orch::fused_gr_supported(n_embd, hc, hc_lr); }

void fused_gr_read(const FusedGrArgs& a, void* stream) {
    ARCHI_XE_TRY(core::DeviceError, orch::fused_gr_read(queue_for(stream), !stream, kWait, a);)
}

}
