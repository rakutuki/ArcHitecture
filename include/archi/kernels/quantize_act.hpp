// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

namespace archi::kernels {

void quantize_q8_0(const float* x, uint8_t* blocks, int64_t n, void* stream);

void quantize_q8_0_scaled(const float* x, uint8_t* blocks, float* scales, int64_t n, void* stream);

void dequant_q8_0(const uint8_t* blocks, float* x, int64_t n, void* stream);

void quantize_q8_K(const float* x, uint8_t* blocks, int64_t n, void* stream);

void dequant_q8_K(const uint8_t* blocks, float* x, int64_t n, void* stream);

}
