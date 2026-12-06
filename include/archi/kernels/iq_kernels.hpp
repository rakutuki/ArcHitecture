// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace archi::kernels {

bool iq_supported(int ggml_type) noexcept;

bool embed_type_supported(int ggml_type) noexcept;

size_t iq_row_bytes(int ggml_type, int64_t n) noexcept;

void quantize_q8_1_rows(const float* x, int64_t n_rows, int64_t n_cols, void* y, void* stream);

void iq_mmvq(int ggml_type, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);

void iq_dequant_f16(int ggml_type, const void* src, int64_t n, uint16_t* dst, void* stream);
void iq_dequant_f32(int ggml_type, const void* src, int64_t n, float* dst, void* stream);

void iq_embed_rows(int ggml_type, const void* table, size_t row_bytes, const int32_t* tokens, int64_t n_tok,
                   int64_t n_embd, float* out, void* stream);

void iq_dequant_gu_f16(int ggml_type, const void* gate, const void* up, int64_t n_ff, int64_t n_embd, uint16_t* dst,
                       void* stream);

void iq_dequant_expert_f16(int gu_type, const void* gate, const void* up, int64_t n_ff, int64_t n_embd, uint16_t* gu_dst,
                           int d_type, const void* down, uint16_t* d_dst, void* stream);

bool iq_dequant_expert_f16_own(int gu_type, const void* gate, const void* up, int64_t n_ff, int64_t n_embd,
                               uint16_t* gu_dst, int d_type, const void* down, uint16_t* d_dst, void* stream, int variant = -1);

bool iq_dequant_experts_f16_group_own(int gu_type, int d_type, int n, const void* const* blobs, int64_t up_off, int64_t down_off,
                                      int64_t n_ff, int64_t n_embd, uint16_t* gu_dst, uint16_t* d_dst, void* stream, int variant);

bool iq_gemm_grouped_ok(int ggml_type, int64_t N, int64_t K) noexcept;

constexpr int kIqGemmGroup = 32;

constexpr int kIqGemmTileRows = 256;

void iq_gemm_grouped_f16(int ggml_type, const uint16_t* X, const void* const* W, int64_t interleave, float* Y,
                         int64_t ldy, const int32_t* bounds, int G, int64_t max_rows, int64_t N, int64_t K,
                         void* stream);

void iq_gemm_f16_prof_override(int mode);

struct NativeExpertLayout {
    int gu_type = -1, d_type = -1;
    int up_type = -1;
    int64_t n_embd = 0, n_ff = 0;
    size_t gu_row = 0, d_row = 0;
    size_t up_row = 0;
    size_t up_off = 0, down_off = 0;
    size_t bytes = 0;

    int had_block = 0;
    const float* d_signs = nullptr;
};

bool native_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, int up_type = -1) noexcept;
NativeExpertLayout native_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, int up_type = -1);

size_t native_expert_scratch_bytes(int64_t cap_entries, int64_t n_ff);

void native_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                           const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                           int64_t cap_entries, const void* x_q8_1, void* scratch, float* out, void* stream,
                           int64_t grid_groups = 0);

void hadamard_rows(const float* x, float* y, int64_t rows, int64_t width, int block, const float* signs, void* stream);
void hadamard_rows_f16(uint16_t* x, int64_t rows, int64_t width, int block, const float* signs, void* stream);

const float* hadamard_device_signs(const float* host, int width);

void native_expert_grouped_bf16(const NativeExpertLayout& L, const unsigned long long* grp_ptr,
                                const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const float* x,
                                void* scratch, float* out, void* stream, int64_t grid_groups = 0);

void native_expert_prof_own(int v);

void native_expert_prof_dots(int v);

void native_expert_prof_down_var(int v);
struct ExpertProfTimes { double gu_us = 0, down_us = 0, span_us = 0; };
void native_expert_prof_submit(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                               const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
                               int64_t cap_groups, int64_t cap_entries, const void* x_q8_1, void* scratch, float* out);
void native_expert_prof_finish(std::vector<ExpertProfTimes>& out);

int native_expert_own_parts(const NativeExpertLayout& L);

}
