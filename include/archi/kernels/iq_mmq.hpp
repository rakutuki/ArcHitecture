// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace archi::kernels {

bool iq_mmq_usable(sycl::queue& q);

bool iq_mmq_dp4a_usable(sycl::queue& q);

const char* iq_mmq_path(sycl::queue& q);

bool iq_mmq_type_ok(int ggml_type);

size_t iq_mmq_row_bytes(int ggml_type, int64_t cols);

size_t iq_mmq_act_bytes(int64_t rows, int64_t cols);

bool iq_mmq_type_sums(int ggml_type);

bool iq_mmq_type_dup(int ggml_type);

sycl::event iq_mmq_quantize(sycl::queue& q, const float* x, const int32_t* ids, void* xq, int64_t cols, int64_t ld,
                            int64_t rows, bool sums, bool dup = false);

sycl::event iq_mmq_quantize_scatter(sycl::queue& q, const float* x, const int32_t* slot, void* xq, int64_t cols,
                                    int64_t ld, int64_t tokens, int k_used, bool sums, bool dup = false);

sycl::event iq_mmq_grouped(sycl::queue& q, int ggml_type, const void* w, size_t expert_bytes, int64_t w_rows,
                           int64_t w_cols, int n, const void* xq, int64_t total_rows, const int32_t* bounds,
                           int64_t max_rows, const int32_t* ids, float* dst, int64_t ld_dst,
                           const uint8_t* const* wtab = nullptr, size_t woff = 0, int64_t rows = 0);

void iq_mmq_prof_override(int mode, int var = 0);

}
