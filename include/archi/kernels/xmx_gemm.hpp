// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

namespace archi::kernels {

enum class XmxType { f16, bf16 };

bool xmx_available(XmxType t);

bool f16_matrix_engines();

bool f16_only_matrix_engines();

const char* gemm_path(XmxType t);

bool xmx_gemm_ok(const void* X, const void* W, const float* Y, int64_t N, int64_t K, int64_t ldy) noexcept;

void xmx_gemm(XmxType t, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
              void* stream, bool accumulate = false);

bool xmx_gemm_tile_bf16(int wm, int wn, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K,
                        int64_t ldy, void* stream);

bool hc_up_mix_bf16(int variant, const uint16_t* X, const uint16_t* Wp, const float* R, const float* rs,
                    const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, int64_t N,
                    int64_t K, void* stream);

void xmx_gemm_grouped(const uint16_t* X, const uint16_t* W, int64_t w_stride, float* Y, const int32_t* bounds, int G,
                      int64_t max_rows, int64_t N, int64_t K, void* stream);

void gemm_rows(XmxType t, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
               void* stream, bool accumulate = false);

void xmx_gemm_prof_override(int own, int var = -1);

}
