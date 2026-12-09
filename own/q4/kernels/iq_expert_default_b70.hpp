// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/iq_expert_default_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// Derived from llama.cpp's vecdotq.cuh / dequantize.cuh / quantize.cu (MIT, (c) 2023-2026 The ggml authors) through the
// engine's Xe port; the block layouts and codebooks are own/kernels/iq_ggml_grids_mit.hpp's.
//
// own/q4/kernels/iq_expert_default_b70.hpp - ArcHitecture Phase 15 Track 1: the grouped native experts' default kernels of
// src/kernels/xe/iq_kernels.cpp: gate/up and down rows over GGUF blocks (launch_native_gu / launch_native_down), the q8_1
// quantizer with the canonical scale, the SwiGLU (FP32) and the one-pass SwiGLU + q8_1, and the BF16 experts.
// launch_native_expert_grouped / launch_native_expert_grouped_bf16 are the whole call after the bridge has decided the layout:
// the bridge's hooks (ARCHI_EXPERT_OWN's fused gate/up and down kernels) are tried first where it says they may apply.
// Header only (SYCL 2020); no strata includes, no clang fp pragma, no waits.
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "../../kernels/hadamard_b70.hpp"
#include "iq_dot_b70.hpp"
#include "../../kernels/m15_common_b70.hpp"

namespace own::iq_expert_default_b70 {

using namespace own::iq_dot_b70;
using own::m15::ExpertLayoutPod;

// Mode 8's work-group rows (the bridge sizes the fused kernels' local memory with it).
constexpr int kM8Rows = 64;

// ---------------------------------------------------------------- grouped native experts
// Lanes a row in the experts' projections, measured on the B70 (the 2026-10-02-xe-decode-gpu record): 16 for the
// 2560-wide gate/up rows, 8 for the 640-wide down rows (tuned at 2560 / 640; the lane counts do not depend on the width, Qwen4 is 2048 / 512) (32 lanes left most of a 180-360 byte row's lanes idle).  A
// down row of under 12 bytes per 32 values (Q2_0's 180) takes 4: a verify window's grouped experts 3-6% faster on the
// B70 and on an RTX 4070 (scratch lpr_probe), where IQ4_NL's 360-byte rows were 11% slower with 4 (8 and 16 for gate
// and up were slower on one or both).
constexpr int GU_LPR = 16;
constexpr int DOWN_LPR = 8;
template<int TG> constexpr int down_lpr() { return Fmt<TG>::bsz * 32 / Fmt<TG>::qk < 12 ? 4 : DOWN_LPR; }
constexpr int GU_ROWS = 8;     // rows per work-group (one sub-group each)
// entries (a window's tokens routed to one expert) a pass over the row; the verify window of --spec 4 fits in one
constexpr int kEntriesPass = 4;

// The experts' projections: LPR lanes a row (seg_dot), GU_ROWS sub-groups a work-group, so a work-group covers
// GU_ROWS * kWarp / LPR rows.  A row in range for some lanes of a sub-group and not others is masked per segment,
// with no early return, so the segment shuffles see the whole sub-group.
// `part`: -1 the gate and up rows, 0 the gate rows only, 1 the up rows only (a layer whose gate and up differ in type
// takes one launch a type)
template<int TG, int LPR>
inline sycl::event launch_native_gu(sycl::queue& q, size_t cap_groups, const unsigned long long* grp_ptr,
                             const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok,
                             const block_q8_1* xq, ExpertLayoutPod L, float* gate, float* up, int part = -1) {
    constexpr int RPW = kWarp / LPR;
    const int row_lo = part == 1 ? (int) L.n_ff : 0, row_hi = part == 0 ? (int) L.n_ff : (int) (2 * L.n_ff);
    const size_t xgroups = (size_t) ((row_hi - row_lo + (int64_t) GU_ROWS * RPW - 1) / ((int64_t) GU_ROWS * RPW));
    return q.parallel_for(sycl::nd_range<2>({cap_groups, xgroups * GU_ROWS * kWarp}, {1, GU_ROWS * kWarp}),
                          [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kWarp)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int warp = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
        const int row0 = row_lo + ((int) it.get_group(1) * GU_ROWS + warp) * RPW;
        if (row0 >= row_hi) return;                                          // the whole sub-group
        const int row = row0 + lane / LPR, seg_lane = lane % LPR;
        const bool valid = row < row_hi;
        const bool is_up = row >= L.n_ff;
        const int r = valid ? (is_up ? row - (int) L.n_ff : row) : 0;
        const int nb = valid ? (int) (L.n_embd / Fmt<TG>::qk) : 0, xb = (int) (L.n_embd / 32);
        // the groups g, g + grid rows, ...: a group's rows are the same code in the same order whatever the grid
        for (int g = (int) it.get_group(0); g < *n_groups; g += (int) it.get_group_range(0)) {
            const uint8_t* blob = (const uint8_t*) grp_ptr[g];
            const uint8_t* wr = blob + (is_up && valid ? L.up_off + (size_t) r * L.up_row : (size_t) r * L.gu_row);
            const int e0 = grp_start[g], e1 = grp_start[g + 1];
            for (int e = e0; e < e1; e += kEntriesPass) {   // the row's blocks decoded once for kEntriesPass entries
                const int n = sycl::min(kEntriesPass, e1 - e);
                const block_q8_1* xs[kEntriesPass];
                for (int j = 0; j < kEntriesPass; ++j) xs[j] = xq + (size_t) ent_tok[j < n ? e + j : e] * xb;
                float s[kEntriesPass];
                seg_dot_multi<TG, LPR, kEntriesPass>(sg, wr, xs, n, nb, (int) (L.n_embd / Fmt<TG>::qk), seg_lane, s);
                if (valid && seg_lane == 0)
                    for (int j = 0; j < n; ++j) (is_up ? up : gate)[(size_t) (e + j) * L.n_ff + r] = s[j];
            }
        }
    });
}

template<int TD, int LPR>
inline sycl::event launch_native_down(sycl::queue& q, size_t cap_groups, const unsigned long long* grp_ptr,
                               const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                               const block_q8_1* hq, ExpertLayoutPod L, float* out) {
    constexpr int RPW = kWarp / LPR;
    const size_t xgroups = (size_t) ((L.n_embd + (int64_t) 8 * RPW - 1) / ((int64_t) 8 * RPW));
    return q.parallel_for(sycl::nd_range<2>({cap_groups, xgroups * 8 * kWarp}, {1, 8 * kWarp}),
                          [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kWarp)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int warp = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
        const int r0 = ((int) it.get_group(1) * 8 + warp) * RPW;
        if (r0 >= L.n_embd) return;                                          // the whole sub-group
        const int r = r0 + lane / LPR, seg_lane = lane % LPR;
        const bool valid = r < L.n_embd;
        const int nb = valid ? (int) (L.n_ff / Fmt<TD>::qk) : 0, hb = (int) (L.n_ff / 32);
        for (int g = (int) it.get_group(0); g < *n_groups; g += (int) it.get_group_range(0)) {   // as gate/up
            const uint8_t* blob = (const uint8_t*) grp_ptr[g];
            const uint8_t* wr = blob + L.down_off + (size_t) (valid ? r : 0) * L.d_row;
            const int e0 = grp_start[g], e1 = grp_start[g + 1];
            for (int e = e0; e < e1; e += kEntriesPass) {
                const int n = sycl::min(kEntriesPass, e1 - e);
                const block_q8_1* xs[kEntriesPass];
                for (int j = 0; j < kEntriesPass; ++j) xs[j] = hq + (size_t) (j < n ? e + j : e) * hb;
                float s[kEntriesPass];
                seg_dot_multi<TD, LPR, kEntriesPass, void, false>(sg, wr, xs, n, nb, (int) (L.n_ff / Fmt<TD>::qk), seg_lane, s);
                if (valid && seg_lane == 0)
                    for (int j = 0; j < n; ++j) out[(size_t) ent_dst[e + j] * L.n_embd + r] = s[j];
            }
        }
    });
}

// ---------------------------------------------------------------- q8_1 (quantize.cu)
// n is a multiple of 32, so every sub-group is either wholly in range or wholly out of it.  canon_math.hpp's scale (the
// experts' activations: the CPU's rows of an expert quantize alike).
inline sycl::event launch_quantize_q8_1_canon(sycl::queue& q, const float* x, block_q8_1* y, long long n) {
    const size_t total = (size_t) ((n + 255) / 256) * 256;
    return q.parallel_for(sycl::nd_range<1>(total, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
        const long long i = (long long) it.get_global_linear_id();
        if (i >= n) return;
        const sycl::sub_group sg = it.get_sub_group();
        const float xi = x[i];
        const float amax = warp_max(sg, sycl::fabs(xi));
        const float sum = warp_sum(sg, xi);
        const float d = canon::q8_scale(amax);
        const long long ib = i / 32, iqs = i % 32;
        y[ib].qs[iqs] = canon::q8_value(xi, canon::q8_inv(d));
        if (iqs == 0) y[ib].ds = ggml_half2(sycl::half(d), sycl::half(q8_1_finite(sum)));
    });
}


// SwiGLU over `nh` floats, FP32 (the down rows and the Hadamard rotation read floats).
inline sycl::event launch_swiglu_f32(sycl::queue& q, const float* gate, const float* up, float* h, long long nh, float lim) {
    return q.parallel_for(sycl::range<1>((size_t) nh), [=](sycl::id<1> i) {
        float g = gate[i], u = up[i];
        swiglu_clamp_val(g, u, lim);
        h[i] = canon::silu_mul(g, u);
    });
}

// SwiGLU into q8_1 in one pass over [grp_start[0], grp_start[n]): the product rounded to FP32 on its own, as when it went
// through memory, then launch_quantize_q8_1_canon's body (a sub-group is one block of one entry).
inline sycl::event launch_swiglu_q8_1_onepass(sycl::queue& q, const float* gate, const float* up, block_q8_1* hq,
                                              long long nh, int64_t n_ff, const int32_t* grp_start,
                                              const int32_t* n_groups, float lim) {
    return q.parallel_for(sycl::nd_range<1>((size_t) ((nh + 255) / 256) * 256, 256),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
        const long long i = (long long) it.get_global_linear_id();
        if (i >= nh) return;
        const long long e = i / n_ff;
        if (e < grp_start[0] || e >= grp_start[*n_groups]) return;
        const sycl::sub_group sg = it.get_sub_group();
        // the SwiGLU (after GLM-5.3-Flash's clamp; none elsewhere) and the int8 scale of canon: the CPU's rows of the same
        // expert are the same bits
        float g = gate[i], u = up[i];
        swiglu_clamp_val(g, u, lim);
        const float xi = canon::silu_mul(g, u);
        const float amax = warp_max(sg, sycl::fabs(xi));
        const float sum = warp_sum(sg, xi);
        const float d = canon::q8_scale(amax);
        const int8_t qv = canon::q8_value(xi, canon::q8_inv(d));
        const long long ib = i / 32, iqs = i % 32;
        hq[ib].qs[iqs] = qv;
        if (iqs == 0) hq[ib].ds = ggml_half2(sycl::half(d), sycl::half(q8_1_finite(sum)));
    });
}

/// One grouped expert call, the default kernels.  The bridge has decided (from the layout, the environment and the device's
/// local memory) whether the fused gate/up (`fused_gu`) and the LDS down (`lds_down`) may be tried: `gu_hook(e_gu, gate, up,
/// hq)` runs the fused gate/up + SwiGLU + q8_1 and returns true when it handled the call; `down_hook(e, hq)` likewise for
/// the down rows.  Where a hook is false or not tried, the default kernels run.  `d_signs`: the Hadamard signs (device) of
/// L.had_block > 0, or nullptr.  `v1`: the two-pass SwiGLU + q8_1.  The returned event is the down launch's.
template<class GuHook, class DownHook>
sycl::event launch_native_expert_grouped(sycl::queue& q, const ExpertLayoutPod& L, const float* d_signs,
                                         const unsigned long long* grp_ptr, const int32_t* grp_start,
                                         const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
                                         int64_t cap_groups, int64_t cap_entries, const block_q8_1* X, void* scratch,
                                         float* out, int64_t grid_groups, float lim, bool v1, bool fused_gu,
                                         bool lds_down, sycl::event& e_gu, GuHook&& gu_hook, DownHook&& down_hook) {
    const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float), fa = (f + 255) & ~(size_t) 255;
    float* gate = (float*) scratch;
    float* up = (float*) ((uint8_t*) scratch + fa);
    float* h = (float*) ((uint8_t*) scratch + 2 * fa);
    block_q8_1* hq = (block_q8_1*) ((uint8_t*) scratch + 3 * fa);
    const size_t cg = (size_t) (v1 || grid_groups <= 0 ? cap_groups : std::min(grid_groups, cap_groups));
    const bool had = L.had_block > 0;
    if (!(fused_gu && gu_hook(e_gu, gate, up, hq))) {
        // the gate and up rows in one launch, or one a type where they differ (native_mixed_gu's layers)
        auto gu_rows = [&](int ty, int part) {
        switch (ty) {
            case 16: launch_native_gu<16, GU_LPR>(q, cg, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, part); break;
            case 17: launch_native_gu<17, GU_LPR>(q, cg, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, part); break;
            case 18: launch_native_gu<18, GU_LPR>(q, cg, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, part); break;
            case 21: launch_native_gu<21, GU_LPR>(q, cg, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, part); break;
            case 22: launch_native_gu<22, GU_LPR>(q, cg, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, part); break;
            case 23: launch_native_gu<23, GU_LPR>(q, cg, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, part); break;
            case 29: launch_native_gu<29, GU_LPR>(q, cg, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, part); break;
            case 19: launch_native_gu<19, GU_LPR>(q, cg, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, part); break;
            case 42: launch_native_gu<42, GU_LPR>(q, cg, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, part); break;
            case 12: launch_native_gu<12, GU_LPR>(q, cg, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, part); break;
            case 13: launch_native_gu<13, GU_LPR>(q, cg, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, part); break;
            case 8: launch_native_gu<8, GU_LPR>(q, cg, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, part); break;
            case 6: launch_native_gu<6, GU_LPR>(q, cg, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, part); break;
            case 2: launch_native_gu<2, GU_LPR>(q, cg, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, part); break;
            case 3: launch_native_gu<3, GU_LPR>(q, cg, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, part); break;
            case 14: launch_native_gu<14, GU_LPR>(q, cg, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, part); break;
            case 10: launch_native_gu<10, GU_LPR>(q, cg, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, part); break;
            case 11: launch_native_gu<11, GU_LPR>(q, cg, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, part); break;
            case 144: launch_native_gu<144, GU_LPR>(q, cg, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, part); break;
            case 145: launch_native_gu<145, GU_LPR>(q, cg, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, part); break;
            case 146: launch_native_gu<146, GU_LPR>(q, cg, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, part); break;
            default: throw std::invalid_argument("native_expert_grouped: gate/up type " + std::to_string(ty));
        }
        };
        if (L.up_type >= 0 && L.up_type != L.gu_type) {
            gu_rows(L.gu_type, 0);
            gu_rows(L.up_type, 1);
        } else {
            gu_rows(L.gu_type, -1);
        }
        const long long nh = (long long) cap_entries * L.n_ff;
        if (v1 || had) {
            launch_swiglu_f32(q, gate, up, h, nh, lim);
            if (had) own::hadamard_b70::launch_hadamard_rows<float>(q, h, h, cap_entries, L.n_ff, L.had_block, d_signs);
            launch_quantize_q8_1_canon(q, h, hq, nh);
        } else {
            launch_swiglu_q8_1_onepass(q, gate, up, hq, nh, (int64_t) L.n_ff, grp_start, n_groups, lim);
        }
    }
    sycl::event e;
    if (!(lds_down && down_hook(e, hq))) {
        switch (L.d_type) {
        case 20: e = launch_native_down<20, down_lpr<20>()>(q, cg, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 23: e = launch_native_down<23, down_lpr<23>()>(q, cg, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 42: e = launch_native_down<42, down_lpr<42>()>(q, cg, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 7: e = launch_native_down<7, down_lpr<7>()>(q, cg, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 8: e = launch_native_down<8, down_lpr<8>()>(q, cg, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 6: e = launch_native_down<6, down_lpr<6>()>(q, cg, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 2: e = launch_native_down<2, down_lpr<2>()>(q, cg, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 3: e = launch_native_down<3, down_lpr<3>()>(q, cg, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 14: e = launch_native_down<14, down_lpr<14>()>(q, cg, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 10: e = launch_native_down<10, down_lpr<10>()>(q, cg, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 11: e = launch_native_down<11, down_lpr<11>()>(q, cg, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 12: e = launch_native_down<12, down_lpr<12>()>(q, cg, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 13: e = launch_native_down<13, down_lpr<13>()>(q, cg, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        // the grid formats as down rows (GLM-5.3-Flash's unsloth files: IQ3_S, IQ3_XXS), seg_dot_multi as gate/up's
        case 16: e = launch_native_down<16, down_lpr<16>()>(q, cg, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 17: e = launch_native_down<17, down_lpr<17>()>(q, cg, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 18: e = launch_native_down<18, down_lpr<18>()>(q, cg, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 21: e = launch_native_down<21, down_lpr<21>()>(q, cg, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 22: e = launch_native_down<22, down_lpr<22>()>(q, cg, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        // the trellis types (Gyro)
        case 144: e = launch_native_down<144, down_lpr<144>()>(q, cg, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 145: e = launch_native_down<145, down_lpr<145>()>(q, cg, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 146: e = launch_native_down<146, down_lpr<146>()>(q, cg, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        default: throw std::invalid_argument("native_expert_grouped: down type " + std::to_string(L.d_type));
        }
    }
    return e;
}

namespace detail_bf16 {
// sum_i w[i] * x[i] over a BF16 row of `len` values for `n` (<= kEntriesPass) FP32 rows xs[j]: the lanes over the row's
// value pairs, then a sub-group sum
inline void bf16_dot_multi(const sycl::sub_group& sg, const uint32_t* w, const float* const* xs, int n, int64_t len,
                           int lane, float* s) {
    for (int j = 0; j < kEntriesPass; ++j) s[j] = 0.0f;
    for (int64_t i = lane; i < len / 2; i += kWarp) {
        const uint32_t p = w[i];
        const float w0 = sycl::bit_cast<float>(p << 16), w1 = sycl::bit_cast<float>(p & 0xffff0000u);
        for (int j = 0; j < kEntriesPass; ++j)
            if (j < n) s[j] += w0 * xs[j][2 * i] + w1 * xs[j][2 * i + 1];
    }
    for (int j = 0; j < kEntriesPass; ++j) s[j] = sycl::reduce_over_group(sg, s[j], sycl::plus<float>());
}
}  // namespace detail_bf16

/// The BF16 experts (gate/up and down both type 30): FP32 dots over BF16 rows, SwiGLU in FP32 (exp, not the canonical one).
/// The returned event is the down launch's.
inline sycl::event launch_native_expert_grouped_bf16(sycl::queue& q, const ExpertLayoutPod& L,
                                                     const unsigned long long* grp_ptr, const int32_t* grp_start,
                                                     const int32_t* n_groups, const int32_t* ent_dst,
                                                     const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                                                     const float* x, void* scratch, float* out, int64_t grid_groups,
                                                     float lim) {
    using detail_bf16::bf16_dot_multi;
    const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float), fa = (f + 255) & ~(size_t) 255;
    float* gate = (float*) scratch;
    float* up = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + fa);
    float* h = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + 2 * fa);
    const size_t cg = (size_t) (grid_groups <= 0 ? cap_groups : std::min(grid_groups, cap_groups));
    const int64_t N = L.n_embd, FF = L.n_ff;
    constexpr int kRows = 8;   // rows (sub-groups) a work-group
    // gate/up: row r of the gate, then of the up, against each entry's token row
    q.parallel_for(sycl::nd_range<2>({cg, (size_t) ((2 * FF + kRows - 1) / kRows) * kRows * kWarp}, {1, (size_t) kRows * kWarp}),
                   [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kWarp)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int64_t row = (int64_t) it.get_group(1) * kRows + (int64_t) sg.get_group_linear_id();
        const int lane = (int) sg.get_local_linear_id();
        if (row >= 2 * FF) return;   // the whole sub-group
        const bool is_up = row >= FF;
        const int64_t r = is_up ? row - FF : row;
        for (int g = (int) it.get_group(0); g < *n_groups; g += (int) it.get_group_range(0)) {
            const auto* wr = (const uint32_t*) ((const uint8_t*) grp_ptr[g] + (is_up ? L.up_off : 0) + (size_t) r * L.gu_row);
            const int e0 = grp_start[g], e1 = grp_start[g + 1];
            for (int e = e0; e < e1; e += kEntriesPass) {
                const int n = sycl::min(kEntriesPass, e1 - e);
                const float* xs[kEntriesPass];
                for (int j = 0; j < kEntriesPass; ++j) xs[j] = x + (size_t) ent_tok[j < n ? e + j : e] * N;
                float s[kEntriesPass];
                bf16_dot_multi(sg, wr, xs, n, N, lane, s);
                if (lane == 0)
                    for (int j = 0; j < n; ++j) (is_up ? up : gate)[(size_t) (e + j) * FF + r] = s[j];
            }
        }
    });
    // SwiGLU over the call's entries, in FP32 (the down rows read floats)
    const int64_t nh = cap_entries * FF;
    q.parallel_for(sycl::range<1>((size_t) nh), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], e = i / FF;
        if (e < grp_start[0] || e >= grp_start[*n_groups]) return;
        float g = gate[i], u = up[i];
        swiglu_clamp_val(g, u, lim);
        h[i] = (g / (1.0f + sycl::exp(-g))) * u;
    });
    // down: row r of the output for each entry, written to row ent_dst[e]
    const sycl::event e = q.parallel_for(
        sycl::nd_range<2>({cg, (size_t) ((N + kRows - 1) / kRows) * kRows * kWarp}, {1, (size_t) kRows * kWarp}),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kWarp)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int64_t r = (int64_t) it.get_group(1) * kRows + (int64_t) sg.get_group_linear_id();
        const int lane = (int) sg.get_local_linear_id();
        if (r >= N) return;
        for (int g = (int) it.get_group(0); g < *n_groups; g += (int) it.get_group_range(0)) {
            const auto* wr = (const uint32_t*) ((const uint8_t*) grp_ptr[g] + L.down_off + (size_t) r * L.d_row);
            const int e0 = grp_start[g], e1 = grp_start[g + 1];
            for (int en = e0; en < e1; en += kEntriesPass) {
                const int n = sycl::min(kEntriesPass, e1 - en);
                const float* xs[kEntriesPass];
                for (int j = 0; j < kEntriesPass; ++j) xs[j] = h + (size_t) (j < n ? en + j : en) * FF;
                float s[kEntriesPass];
                bf16_dot_multi(sg, wr, xs, n, FF, lane, s);
                if (lane == 0)
                    for (int j = 0; j < n; ++j) out[(size_t) ent_dst[en + j] * N + r] = s[j];
            }
        }
    });
    return e;
}

}  // namespace own::iq_expert_default_b70
