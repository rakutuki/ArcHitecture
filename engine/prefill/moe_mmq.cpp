// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/prefill/moe_mmq.hpp"
#include "archi/kernels/swiglu_clamp.hpp"
#include "archi/core/per_device.hpp"
#include "archi/core/runtime.hpp"
#include "archi/kernels/iq_mmq.hpp"
#include "archi/kernels/xmx_gemm.hpp"
#include "kernels/xe_orch_prefill_moe_mmq_b70.hpp"
#include "runtime/prefill_dispatch_b70.hpp"
#include "runtime/prefill_shim_m20_b70.hpp"

namespace archi::prefill::mmq {
namespace {
namespace pd = archi_own::prefill_dispatch_b70;
namespace ps = archi_own::prefill_shim_m20_b70;
namespace orch = ::own::xe_orch::prefill_moe_mmq;
static_assert(orch::kGatherMax == kGatherGroupMax, "own/'s gather group size");
sycl::queue& Q(void* stream) { return core::Runtime::get().stream(stream); }
}

bool built() { return kernels::iq_mmq_usable(core::Runtime::get().compute()); }
bool built_dp4a() { return kernels::iq_mmq_dp4a_usable(core::Runtime::get().compute()); }
bool chosen() { return pd::choose_mmq_path(built(), built_dp4a(), kernels::f16_matrix_engines()); }
const char* path() { return chosen() ? kernels::iq_mmq_path(core::Runtime::get().compute()) : nullptr; }
bool supported(int t) { return kernels::iq_mmq_type_ok(t); }
size_t matrix_bytes(int t, int64_t rows, int64_t cols) { return pd::mmq_matrix_bytes(rows, kernels::iq_mmq_row_bytes(t, cols)); }
size_t q8_bytes(int64_t rows, int64_t cols) { return kernels::iq_mmq_act_bytes(rows, cols); }

void quantize(const float* x, const int32_t* ids, void* xq, int t, int64_t cols, int64_t ld, int64_t rows, void* stream) {
    ps::if_positive(rows, [&] { kernels::iq_mmq_quantize(Q(stream), x, ids, xq, cols, ld, rows, kernels::iq_mmq_type_sums(t), kernels::iq_mmq_type_dup(t)); });
}

void quantize_scatter(const float* x, const int32_t* slot, const int32_t* src, void* xq, int t, int64_t cols, int64_t ld, int64_t tokens,
                      int k_used, void* stream) {
    static const bool gather = pd::quant_gather_env_enabled();
    ps::quantize_dispatch(
        gather, tokens, [&] { quantize(x, src, xq, t, cols, ld, tokens * k_used, stream); },
        [&] { kernels::iq_mmq_quantize_scatter(Q(stream), x, slot, xq, cols, ld, tokens, k_used, kernels::iq_mmq_type_sums(t), kernels::iq_mmq_type_dup(t)); });
}

Context::Context() {}
Context::~Context() {}
void Context::run(const Product& p, void* stream) {
    const pd::MmqRunPlan plan = pd::plan_mmq_run(p.n, p.max_rows, p.w_cols, kernels::iq_mmq_type_dup(p.type), p.rows, p.total_rows);
    ps::run_plan(plan, [&] {
        kernels::iq_mmq_grouped(Q(stream), p.type, p.w, p.expert_bytes, p.w_rows, plan.effective_cols, p.n, p.xq, p.total_rows, p.bounds,
                                p.max_rows, p.ids, p.dst, p.ld_dst, p.wtab, p.woff, plan.effective_rows);
    });
}

void gather_native(const void* gate, const void* up, size_t gu_half_bytes, const void* down, size_t d_bytes, void* gu_dst, void* d_dst, void* stream) {
    orch::gather_native(Q(stream), gate, up, gu_half_bytes, down, d_bytes, gu_dst, d_dst);
}

bool gather_native_group(const GatherGroup& g, size_t up_off, size_t gu_half_bytes, size_t down_off, size_t d_bytes, void* gu_dst,
                         size_t gu_stride, void* d_dst, size_t d_stride, void* stream) {
    return ps::launch_if_valid(pd::gather_group_bounds_valid(g.first, g.n, kGatherGroupMax), [&] {
        return orch::gather_native_group(Q(stream), g, up_off, gu_half_bytes, down_off, d_bytes, gu_dst, gu_stride, d_dst, d_stride);
    });
}

void swiglu(const float* gu, float* h, int64_t rows, int64_t n_ff, bool interleaved, void* stream) {
    ps::if_positive(rows, [&] { orch::swiglu(Q(stream), gu, h, rows, n_ff, interleaved, kernels::expert_swiglu_limit()); });
}

void iota(int32_t* dst, int64_t n, void* stream) { ps::if_positive(n, [&] { orch::iota(Q(stream), dst, n); }); }

}
