// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace archi::kernels::cpu {

inline constexpr size_t kNativeActBytes = 8192;

struct alignas(64) NativeAct {
    uint8_t bytes[kNativeActBytes];
};

inline constexpr size_t kNativeHBytes = 4096;

inline constexpr int64_t kNativeMaxFF = 2048;

struct NativeFmt {
    int gu_type = -1, d_type = -1;
    int gu_act = -1, d_act = -1;

    int up_type = -1;
    int64_t n_embd = 0, n_ff = 0;
    size_t gu_row = 0, d_row = 0;
    size_t up_row = 0;
    size_t up_off = 0, down_off = 0;
    size_t bytes = 0;
    size_t act_bytes = 0, h_bytes = 0;

    size_t tail_off = 0;

    int had_block = 0;
    bool had_gu = false, had_d = false;
    const float* gu_signs = nullptr;
    const float* d_signs = nullptr;
};

inline bool native_mixed_gu(const NativeFmt& f) { return f.up_type >= 0 && f.up_type != f.gu_type; }

bool native_fmt(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err,
                int up_type = -1);

bool native_row_to_float(int type, const void* src, float* dst, int64_t n);

size_t native_row_bytes(int type, int64_t n);

void native_quant_act(const NativeFmt& f, const float* x, void* dst);

void native_quant_h(const NativeFmt& f, const float* h, void* dst);

int native_gu_mt_min(int gu_type);

void native_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                    int r0, int r1);

void native_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out,
                      int r0, int r1);

}
