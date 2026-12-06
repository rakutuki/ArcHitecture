// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/s2_expert_grouped.hpp"
#include "archi/kernels/verify_kernels.hpp"
#include "archi/kernels/quantize_act.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_s2_expert_b70.hpp"
#include "kernels/xe_shim_tail_m20_b70.hpp"
namespace archi::kernels {
namespace {
namespace os = ::own::xe_orch::s2;

static_assert(os::oe::kGmax >= kVerifyMaxT, "a verify window's group can exceed GMAX entries");
using RT = ::own::xe_orch::tail::Rt<core::Runtime>;

struct ProdQuant { void operator()(sycl::queue& q, const float* x, uint8_t* blocks, int64_t n) const { void* s = &q; quantize_q8_0(x, blocks, n, s); } };
}
uint64_t moe_hit_grouped_scratch_bytes(int64_t n_hits, int64_t n_embd, int64_t n_ff) { return os::hit_grouped_scratch_bytes(n_hits, n_embd, n_ff); }
void moe_hit_grouped_s2(const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index, int64_t n_hits, int64_t blob_bytes, const uint8_t* x_q8_0, void* scratch, float* out, void* stream, const float* x_scales) {
    os::hit_grouped_s2(RT::q(stream), stream, blob_base, slot_index, dst_index, n_hits, blob_bytes, x_q8_0, scratch, out, x_scales, ProdQuant{}); }
void moe_hit_select(const int32_t* ids, const int32_t* res_row, int k, int n_expert, int32_t* slot, int32_t* dst, int32_t* count, void* stream) {
    os::hit_select(RT::q(stream), stream, ids, res_row, k, n_expert, slot, dst, count); }
void moe_hit_grouped_s2_dev(const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index, const int32_t* d_count, int64_t cap, int64_t blob_bytes, const uint8_t* x_q8_0, void* scratch, float* out, void* stream, const float* x_scales) {
    os::hit_grouped_s2_dev(RT::q(stream), stream, blob_base, slot_index, dst_index, d_count, cap, blob_bytes, x_q8_0, scratch, out, x_scales, ProdQuant{}); }
void moe_hit_select_multi(const int32_t* ids, const int32_t* res_row, int n, int n_expert, int32_t* slot, int32_t* dst, int32_t* count, void* stream) {
    os::hit_select_multi(RT::q(stream), stream, ids, res_row, n, n_expert, slot, dst, count); }
void moe_hit_grouped_s2_multi(const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index, const int32_t* d_count, int64_t cap, int64_t blob_bytes, const uint8_t* x_q8_0, const float* x_scales, int k_per_token, void* scratch, float* out, void* stream) {
    os::hit_grouped_s2_multi(RT::q(stream), stream, blob_base, slot_index, dst_index, d_count, cap, blob_bytes, x_q8_0, x_scales, k_per_token, scratch, out, ProdQuant{}); }
void moe_group_resident(const int32_t* ids, int n, int k_per_tok, const uint8_t* base, int64_t blob, unsigned long long* grp_ptr, int32_t* grp_start, int32_t* counts, int32_t* ent_dst, int32_t* ent_tok, void* stream) {
    os::group_resident(RT::q(stream), stream, ids, n, k_per_tok, base, blob, grp_ptr, grp_start, counts, ent_dst, ent_tok); }
void moe_grouped_s2(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const uint8_t* x_q8_0, const float* x_scales, void* scratch, float* out, void* stream) {
    os::grouped_s2(RT::q(stream), stream, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_0, x_scales, scratch, out, ProdQuant{}); }
void moe_hit_add(float* parts, const float* hit_out, const int32_t* dst, const int32_t* count, int64_t cap, int64_t n_embd, void* stream) {
    os::hit_add(RT::q(stream), stream, parts, hit_out, dst, count, cap, n_embd); }

void moe_hit_grouped_s2_cpu_order(const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index, int64_t n_hits, int64_t blob_bytes, const uint8_t* x_q8_0, void* scratch, float* out, void* stream, const float* x_scales, float* ) {
    os::hit_grouped_s2_cpu_order(RT::q(stream), stream, blob_base, slot_index, dst_index, n_hits, blob_bytes, x_q8_0, scratch, out, x_scales, ProdQuant{}); }
}
