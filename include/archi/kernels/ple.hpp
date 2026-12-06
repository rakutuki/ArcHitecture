// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

namespace archi::kernels {

void ple_set_native_bf16(bool enabled);
bool ple_native_bf16();

void ple_set_native_postops(bool enabled);
bool ple_native_postops_enabled();

struct PleWeights {
    const uint8_t* key_codes = nullptr;
    const float* key_scales = nullptr;
    const uint16_t* value_bf16 = nullptr;
    const float* norm_key = nullptr;
    const float* norm_query = nullptr;
    const float* norm_conv = nullptr;
    const uint16_t* conv1d_f16 = nullptr;

    const void* key_native_data = nullptr;
    int key_native_type = -1;
    void* key_native_q8_1 = nullptr;

    const uint16_t* key_bf16 = nullptr;

    const float* pre_key = nullptr;
    const float* pre_value = nullptr;
};

struct PleOut {
    float* key = nullptr;
    float* value = nullptr;
    float* gate = nullptr;
    float* gated = nullptr;
    float* normalized = nullptr;
    float* conv = nullptr;
    float* result = nullptr;
};

uint64_t ple_block_scratch_bytes();

void ple_block(const float* emb, const float* hidden, const float* hist_rows, const PleWeights& w,
               PleOut& out, void* scratch, void* stream);

void ple_history_advance(float* hist, const float* normalized, void* stream);

bool ple_block_available();

}
