// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/iq_mmq.hpp"
#include "archi/kernels/native_mmvq.hpp"
#include "archi/kernels/matrix_report.hpp"
#include "kernels/xe_shim_helpers_b70.hpp"
#include "kernels/xe_device_helpers_b70.hpp"
#include "runtime/b70_startup_policy.hpp"
#include "kernels/iq_ggml_grids_mit.hpp"
#include "kernels/xe_orch_iq_mmq_b70.hpp"
namespace archi::kernels {
namespace {
using namespace ::own::iq_ggml;
namespace oq = ::own::xe_orch::iq_mmq;
namespace xh = ::own::xe_host_meta;
static_assert(xh::kTypeQ6KRows == kNativeQ6KRows && xh::kTypeQ8Rows == kNativeQ8Rows, "own/ type ids");

static_assert(xh::kBlkIq2xxs == sizeof(block_iq2_xxs) && xh::kBlkIq2xs == sizeof(block_iq2_xs)  &&
              xh::kBlkIq3xxs == sizeof(block_iq3_xxs) && xh::kBlkIq1s == sizeof(block_iq1_s) && xh::kBlkIq4nl == sizeof(block_iq4_nl) &&
              xh::kBlkIq3s == sizeof(block_iq3_s) && xh::kBlkIq2s == sizeof(block_iq2_s) && xh::kBlkIq4xs == sizeof(block_iq4_xs) &&
              xh::kBlkIq1m == sizeof(block_iq1_m) && xh::kBlkQ2_0 == sizeof(block_q2_0) && xh::kBlkQ80 == sizeof(block_q8_0) && xh::kBlkQ6K == sizeof(block_q6_K) &&
              xh::kBlkQ50 == sizeof(block_q5_0) && xh::kBlkQ4K == sizeof(block_q4_K) && xh::kBlkQ5K == sizeof(block_q5_K) && xh::kBlkQ3K == sizeof(block_q3_K) && xh::kBlkQ2K == sizeof(block_q2_K), "own/kernels/xe_host_meta_b70.hpp block sizes");
}
bool iq_mmq_usable(sycl::queue& q) { return oq::usable(q, &matrix_combinations); }
bool iq_mmq_dp4a_usable(sycl::queue&) { return false; }
const char* iq_mmq_path(sycl::queue& q) { return iq_mmq_usable(q) ? "XMX" : nullptr; }
bool iq_mmq_type_sums(int t) { return xh::iq_mmq_type_sums(t); }
bool iq_mmq_type_ok(int t) { return xh::iq_mmq_type_ok(t); }
size_t iq_mmq_row_bytes(int t, int64_t cols) { return xh::iq_mmq_row_bytes(t, cols); }
size_t iq_mmq_act_bytes(int64_t rows, int64_t cols) { return xh::iq_mmq_act_bytes(rows, cols); }
bool iq_mmq_type_dup(int t) { return xh::iq_mmq_type_dup(t); }
sycl::event iq_mmq_quantize(sycl::queue& q, const float* x, const int32_t* ids, void* xq, int64_t cols, int64_t ld, int64_t rows, bool sums, bool dup) {
    return oq::quantize(q, &matrix_combinations, x, ids, xq, cols, ld, rows, sums, dup); }
sycl::event iq_mmq_quantize_scatter(sycl::queue& q, const float* x, const int32_t* slot, void* xq, int64_t cols, int64_t ld, int64_t tokens, int k_used, bool sums, bool dup) {
    return oq::quantize_scatter(q, &matrix_combinations, x, slot, xq, cols, ld, tokens, k_used, sums, dup); }
sycl::event iq_mmq_grouped(sycl::queue& q, int t, const void* w, size_t expert_bytes, int64_t w_rows, int64_t w_cols, int n, const void* xq, int64_t total_rows, const int32_t* bounds, int64_t max_rows, const int32_t* ids, float* dst, int64_t ld_dst, const uint8_t* const* wtab, size_t woff, int64_t rows) {
    return oq::grouped(q, &matrix_combinations, t, w, expert_bytes, w_rows, w_cols, n, xq, total_rows, bounds, max_rows, ids, dst, ld_dst, wtab, woff, rows); }
}
