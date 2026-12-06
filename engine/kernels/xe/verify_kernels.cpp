// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/verify_kernels.hpp"
#include "archi/kernels/gdn.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_verify_b70.hpp"
#include "kernels/xe_shim_tail_m20_b70.hpp"
namespace archi::kernels {
namespace {
namespace orch = ::own::xe_orch::verify;
static_assert(kVerifyMaxT == orch::kVerifyMaxT, "verify window size");
using RT = ::own::xe_orch::tail::Rt<core::Runtime>;
const auto kWait = [](const sycl::event& e, const char* what) { core::Runtime::get().wait(e, what); };
}
void gdn_conv_l2_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads, float eps, int n_tok, void* stream, int t_begin, bool commit) {
    ARCHI_XE_TRY(core::DeviceError, orch::gdn_conv_l2_multi(RT::q(stream), !stream, kWait, history, qkv, conv_w, h, channels, qk_heads, eps, n_tok, t_begin, commit);) }
void gdn_conv_commit(float* history, const float* qkv, int channels, const int32_t* n_keep, void* stream) {
    ARCHI_XE_TRY(core::DeviceError, orch::gdn_conv_commit(RT::q(stream), !stream, kWait, history, qkv, channels, n_keep);) }
void gdn_ab_multi(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a, float* gate, float* beta, int n_embd, int h_v, int n_tok, void* stream) {
    ARCHI_XE_TRY(core::DeviceError, orch::gdn_ab_multi(RT::q(stream), !stream, kWait, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);) }

void gdn_step_tune(int, int, int, void*) {}
void gdn_step_norm_multi(float* state, const float* hbuf, int C, const float* gate, const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int n_tok, const int32_t* n_keep, void* stream, int t_out_begin, void* y_q8_1) {
    ARCHI_XE_TRY(core::DeviceError, orch::gdn_step_norm_multi(RT::q(stream), !stream, kWait, gdn_silu_gate(), state, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin, y_q8_1);) }
bool gdn_commit_layers(float* state, int64_t state_stride, int64_t conv_off, const float* qkv, int64_t qkv_stride, const float* h, int64_t h_stride, const float* gate, const float* beta, int64_t gb_stride, int conv_channels, int h_k, int h_v, int n_max, int n_layers, const int32_t* n_keep, void* stream) {
    ARCHI_XE_TRY(core::DeviceError, return orch::gdn_commit_layers(RT::q(stream), !stream, kWait, state, state_stride, conv_off, qkv, qkv_stride, h, h_stride, gate, beta, gb_stride, conv_channels, h_k, h_v, n_max, n_layers, n_keep);) }
bool graph_branch_pays(void* stream, void* side0, void* side1) { ARCHI_XE_TRY(core::DeviceError, return orch::graph_branch_pays(RT::q(stream), RT::q(side0), RT::q(side1));) }
void wait_flag_ge(const uint32_t* flag, uint32_t value, void* stream) { orch::wait_flag_ge(RT::q(stream), flag, value); }
bool doorbell_visible(void* stream) { return orch::doorbell_visible(RT::q(stream)); }
void resident_plan(const int32_t* ids, int n, int k, const int32_t* res, int n_expert, const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* pl, long long capx, uint32_t* skip, uint32_t ring, void* stream) {
    ARCHI_XE_TRY(core::DeviceError, orch::resident_plan(RT::q(stream), !stream, kWait, ids, n, k, res, n_expert, cache_base, slot_off, blob, pl, capx, skip, ring);) }
void wait_flag_ge_or(const uint32_t* flag, uint32_t value, const uint32_t* skip, void* stream) { orch::wait_flag_ge_or(RT::q(stream), flag, value, skip); }
void copy_i32_from_mapped_unless(int32_t* dst, const int32_t* src, long long n, const uint32_t* skip, uint32_t value, void* stream) { orch::copy_i32_from_mapped_unless(RT::q(stream), dst, src, n, skip, value); }
void wait_and_copy_i32_from_mapped(const uint32_t* flag, uint32_t value, int32_t* dst, const int32_t* src, int64_t n, void* stream) { orch::wait_and_copy_i32_from_mapped(RT::q(stream), flag, value, dst, src, n); }
void wait_and_copy_i32_from_mapped_unless(const uint32_t* flag, uint32_t value, const uint32_t* skip, int32_t* dst, const int32_t* src, int64_t n, void* stream) {
    orch::wait_and_copy_i32_from_mapped_unless(RT::q(stream), flag, value, skip, dst, src, n); }
void wait_and_copy_rows_from_mapped(const uint32_t* flag, uint32_t value, float* dst, const float* src, int64_t rows, int64_t width, const int32_t* hit_rows, const int32_t* count, void* stream, bool skip_hit_zero) {
    orch::wait_and_copy_rows_from_mapped(RT::q(stream), flag, value, dst, src, rows, width, hit_rows, count, skip_hit_zero); }
void copy_or_zero_from_mapped(float* dst, const float* src, long long n, const uint32_t* skip, uint32_t value, void* stream) { orch::copy_or_zero_from_mapped(RT::q(stream), dst, src, n, skip, value); }
void embedding_gather_dev(const uint8_t* codes, const float* scales, const float* offsets, const int32_t* tokens, int n_tok, int64_t n, int code_bits, int code_bias, int group_elems, uint64_t row_codes, uint64_t row_groups, float* out, void* stream) {
    ARCHI_XE_TRY(core::DeviceError, orch::embedding_gather_dev(RT::q(stream), !stream, kWait, codes, scales, offsets, tokens, n_tok, n, code_bits, code_bias, group_elems, row_codes, row_groups, out);) }
void broadcast_streams(const float* x, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
    ARCHI_XE_TRY(core::DeviceError, orch::broadcast_streams(RT::q(stream), !stream, kWait, x, R, n_embd, hc, n_tok);) }
void copy_indexed(float* dst, const float* src, int64_t stride, const int32_t* index, int64_t n, void* stream) {
    ARCHI_XE_TRY(core::DeviceError, orch::copy_indexed(RT::q(stream), !stream, kWait, dst, src, stride, index, n);) }
void fetch_blobs_tune(void* stream) { orch::fetch_blobs_tune(RT::q(stream)); }
void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap, void* stream) {
    ARCHI_XE_TRY(core::DeviceError, orch::fetch_blobs(RT::q(stream), !stream, kWait, src, n, dst, blob_bytes, cap);) }
void rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* stream) {
    ARCHI_XE_TRY(core::DeviceError, orch::rebase_ptrs(RT::q(stream), !stream, kWait, ptr, n, base, blob_bytes);) }
void add_streams_broadcast(const float* h, const float* ex, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
    ARCHI_XE_TRY(core::DeviceError, orch::add_streams_broadcast(RT::q(stream), !stream, kWait, h, ex, R, n_embd, hc, n_tok);) }
void mtp_select(const float* R_src, int64_t R_stride, const int32_t* ids, const int32_t* row_dev, float* R_dst, int32_t* tok_dst, int32_t* out, int j, void* stream, const float* probs, float* out_p) {
    ARCHI_XE_TRY(core::DeviceError, orch::mtp_select(RT::q(stream), !stream, kWait, R_src, R_stride, ids, row_dev, R_dst, tok_dst, out, j, probs, out_p);) }
void force_token(int32_t* tok, const int32_t* force, int j, void* stream) { ARCHI_XE_TRY(core::DeviceError, orch::force_token(RT::q(stream), !stream, kWait, tok, force, j);) }
void copy_row_to_first(const int32_t* row_dev, float* a, int64_t a_n, float* b, int64_t b_n, float* c, int64_t c_n, void* stream) {
    ARCHI_XE_TRY(core::DeviceError, orch::copy_row_to_first(RT::q(stream), !stream, kWait, row_dev, a, a_n, b, b_n, c, c_n);) }
void gather_rows(const uint8_t* src, int64_t row_bytes, const int32_t* ids, int64_t n, uint8_t* dst, void* stream) {
    ARCHI_XE_TRY(core::DeviceError, orch::gather_rows(RT::q(stream), !stream, kWait, src, row_bytes, ids, n, dst);) }
void map_ids(int32_t* ids, const int32_t* table, int n, void* stream) { ARCHI_XE_TRY(core::DeviceError, orch::map_ids(RT::q(stream), !stream, kWait, ids, table, n);) }
void row_top_prob(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* stream) {
    ARCHI_XE_TRY(core::DeviceError, orch::row_top_prob(RT::q(stream), !stream, kWait, logits, n_rows, n_vocab, ids, probs);) }
void logits_nonfinite_rows(const float* logits, int n_rows, int n, uint32_t* flags, void* stream) {
    ARCHI_XE_TRY(core::DeviceError, orch::logits_nonfinite_rows(RT::q(stream), !stream, kWait, logits, n_rows, n, flags);) }
bool sample_greedy_nonfinite(const float* logits, int n_tokens, int n_vocab, int* out, uint32_t* flags, void* stream) {
    ARCHI_XE_TRY(core::DeviceError, return orch::sample_greedy_nonfinite(RT::q(stream), !stream, kWait, logits, n_tokens, n_vocab, out, flags);) }
void window_ids(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, void* stream) {
    ARCHI_XE_TRY(core::DeviceError, orch::window_ids(RT::q(stream), !stream, kWait, steps, n, window, ids, ids_stride);) }
void gpu_stamp(unsigned long long* buf, int i, void* stream) { ARCHI_XE_TRY(core::DeviceError, orch::gpu_stamp(RT::q(stream), core::Runtime::get().compute(), buf, i);) }
bool gpu_stamp_available() { return orch::gpu_stamp_available(core::Runtime::get().compute()); }
}
