// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "kernels/b70_kernel_abi_types.hpp"

namespace archi::kernels {


bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr);

void fused_gr_quantize_q8_0(const uint16_t* src, uint8_t* dst, int64_t nb, void* stream);
void fused_gr_read(const FusedGrArgs& a, void* stream);

void fused_gr_q8_rows_to_bf16(const uint8_t* q8, uint16_t* dst, int64_t ne0, int64_t ne1, void* stream);

void fused_gr_time_q8(const FusedGrArgs& w, int n_tok, int reps, void* stream, double& bf16_us, double& q8_us,
                      double& q8f_us);

void fused_gr_set_q8_fuse(bool on);
bool fused_gr_q8_fuse();

void fused_gr_read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                         unsigned long long* stamp_buf = nullptr, int stamp_i0 = 0);

struct GrProfTimes {
    double down_us, fold_us, up_us, span_us;
};
void fused_gr_prof_submit(const FusedGrArgs* a, int n_tok, float* xn_scratch);

void fused_gr_prof_evict(const float* buf, size_t n_floats, float* out);
void fused_gr_prof_finish(std::vector<GrProfTimes>& out);

void fused_gr_prof_variant(int fold1, int v2, int probe);

void fused_gr_prof_own(int own);

void fused_gr_prof_down_own(int own);

}
