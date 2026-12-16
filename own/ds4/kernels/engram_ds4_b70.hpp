// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/ds4/kernels/engram_ds4_b70.hpp - Xe2 SYCL 48-Head 2-Layer Engram injection (L01 & L14 layer start, P0-6).
//   1. Batch-dequantizes 24 Q5_K rows (176 B/row -> 256 FP32 each = 6144d) per token on GPU.
//   2. After `kv_all [T, 25600] = eng_f32 @ engram_kv^T` (Q6_K), splits key [4, 5120] + value [5120],
//      applies independent per-stream unweighted RMSNorm (eps=1e-20f) to H_c and key_c, computes
//      dot_c = (1/sqrt(5120)) * sum_d x_hat_d * k_hat_d * engram_gate[c, d],
//      g_c = is_dead ? 0 : sigmoid(copysign(sqrt(max(|dot_c|, 1e-6f)), dot_c)),
//      and updates H_c += g_c * value.
//
// Strict ContractionOff==0 & in-order SYCL queue compliant.
#pragma once

#include <sycl/sycl.hpp>
#include <cstdint>

#include "fp4_e2m1_common_b70.hpp"
#include "../../kernels/iq_dequant_b70.hpp"

namespace archi_own::ds4_sycl {

namespace detail_engram {

/// Dequantize `n_rows` contiguous Q5_K rows (each 1 block = 256 elements = 176 B) into FP32 [n_rows, 256].
struct EngramDequantQ5KKernel {
    const uint8_t* raw_q5k;  // [n_rows * 176]
    float* out_f32;          // [n_rows * 256]
    uint32_t n_rows;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        // 32 work-items per Q5_K block (matches own::iq_dequant_b70::dq_q5_k contract).
        const uint32_t gid = (uint32_t) it.get_global_id(0);
        const uint32_t row = gid / 32u;
        const int tid = (int) (gid % 32u);
        if (row >= n_rows) return;
        own::iq_dequant_b70::ToGlobal<float> out{out_f32 + (size_t) row * 256u};
        own::iq_dequant_b70::dq_q5_k(raw_q5k, (int64_t) row, out, tid);
    }
};

/// Phase XT-1: Dequantize `n_rows` MXFP8 Engram rows ([256 B F8_E4M3FN + 8 B UE8M0 = 264 B],
/// stored at `row_stride` bytes per row, e.g. 272 B 16B-aligned pinned slot stride) into FP32 [n_rows, 256].
/// Uses a 256-entry Xe2 SLM LUT for F8_E4M3FN -> FP32 + UE8M0 2^(e-127) scale with 0xFF NaN -> 0.0f guard.
/// Strict ContractionOff == 0 compliant (single multiply, bit-exact match with Python reference).
struct EngramDequantMXFP8Kernel {
    const uint8_t* raw_mxfp8;  // [n_rows * row_stride], row_stride >= 264 (default 272 B)
    float* out_f32;            // [n_rows * 256]
    uint32_t n_rows;
    uint32_t row_stride;
    sycl::local_accessor<float, 1> fp8_lut;  // [256]

    static constexpr uint32_t kRowsPerWg = 8u;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t lid = (uint32_t) it.get_local_id(0);  // 0..255
        fp8_lut[lid] = ds4_fp4::fp8_e4m3_to_f32((uint8_t) lid);
        sycl::group_barrier(it.get_group());

        const uint32_t row0 = (uint32_t) it.get_group(0) * kRowsPerWg;
        const uint32_t grp = lid >> 5;  // 0..7 (32 elements per UE8M0 scale)
        for (uint32_t r = 0u; r < kRowsPerWg; ++r) {
            const uint32_t row = row0 + r;
            if (row >= n_rows) break;
            const uint8_t* src = raw_mxfp8 + (size_t) row * (size_t) row_stride;
            const float w_val = fp8_lut[src[lid]];
            const uint8_t sb = src[256u + grp];
            float res;
            if (sb == 0u) {
                // Avoid GPU DAZ flushing subnormal 2^-127 input: multiply by normal 0.5f then normal 2^-126.
                res = (w_val * 0.5f) * ds4_fp4::bit_u32_to_f32(0x00800000u);
            } else {
                res = w_val * ds4_fp4::ue8m0_to_f32(sb);
            }
            out_f32[(size_t) row * 256u + lid] = res;
        }
    }
};

/// Per-(token, stream) Engram gate kernel: 1 work-group (256 threads) per (t, c).
struct EngramGateKernel {
    float* H;                  // [T, HC, D]
    const float* kv_all;       // [T, (HC + 1) * D]
    const float* engram_gate;  // [HC, D]
    const uint8_t* is_dead;    // [T] (nullable)
    uint32_t T;
    uint32_t HC;
    uint32_t D;
    float rms_eps;
    sycl::local_accessor<float, 1> smem;  // [64]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp reciprocal(off)
        const uint32_t wg_id = (uint32_t) it.get_group(0);
        const uint32_t t = wg_id / HC;
        const uint32_t c = wg_id % HC;
        if (t >= T) return;
        if (is_dead != nullptr && is_dead[t] != 0u) return;  // P0-6: DEAD/image token -> g_c = 0

        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);  // 256
        auto sg = it.get_sub_group();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t nsg = lsz / 16u;

        float* xc = H + ((size_t) t * HC + c) * D;
        const float* kc = kv_all + ((size_t) t * (HC + 1u) + c) * D;
        const float* val = kv_all + ((size_t) t * (HC + 1u) + HC) * D;
        const float* gc = engram_gate + (size_t) c * D;

        float sx = 0.0f, sk = 0.0f, sdot = 0.0f;
        for (uint32_t d = lid; d < D; d += lsz) {
            const float xv = xc[d];
            const float kv = kc[d];
            sx += xv * xv;
            sk += kv * kv;
            sdot += xv * kv * gc[d];
        }
        sx = sycl::reduce_over_group(sg, sx, sycl::plus<float>());
        sk = sycl::reduce_over_group(sg, sk, sycl::plus<float>());
        sdot = sycl::reduce_over_group(sg, sdot, sycl::plus<float>());
        if (lane == 0u) {
            smem[sg_id] = sx;
            smem[16u + sg_id] = sk;
            smem[32u + sg_id] = sdot;
        }
        sycl::group_barrier(it.get_group());

        if (lid == 0u) {
            float tx = 0.0f, tk = 0.0f, td = 0.0f;
            for (uint32_t s = 0; s < nsg; ++s) {
                tx += smem[s];
                tk += smem[16u + s];
                td += smem[32u + s];
            }
            const float inv_rx = 1.0f / sycl::sqrt(tx / (float) D + rms_eps);
            const float inv_rk = 1.0f / sycl::sqrt(tk / (float) D + rms_eps);
            const float dot = td * inv_rx * inv_rk * (1.0f / sycl::sqrt((float) D));
            const float ad = sycl::fabs(dot);
            const float sq = sycl::sqrt(ad > 1e-6f ? ad : 1e-6f);
            const float sgn_sq = sycl::copysign(sq, dot);
            float gate;
            if (sgn_sq >= 0.0f) gate = 1.0f / (1.0f + sycl::exp(-sgn_sq));
            else {
                const float z = sycl::exp(sgn_sq);
                gate = z / (1.0f + z);
            }
            smem[0] = gate;
        }
        sycl::group_barrier(it.get_group());

        const float gate = smem[0];
        for (uint32_t d = lid; d < D; d += lsz) {
            xc[d] += gate * val[d];
        }
    }
};

}  // namespace detail_engram

inline void launch_engram_dequant_q5k(sycl::queue& q, const uint8_t* raw_q5k, float* out_f32, uint32_t n_rows) {
    if (n_rows == 0u) return;
    const size_t wg = 256;
    const size_t total = (size_t) n_rows * 32u;
    const size_t gs = (total + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs, wg), detail_engram::EngramDequantQ5KKernel{raw_q5k, out_f32, n_rows});
    });
}

inline void launch_engram_dequant_mxfp8(sycl::queue& q, const uint8_t* raw_mxfp8, float* out_f32,
                                        uint32_t n_rows, uint32_t row_stride = 272u) {
    if (n_rows == 0u) return;
    const size_t wg = 256;
    const size_t n_wg = ((size_t) n_rows + detail_engram::EngramDequantMXFP8Kernel::kRowsPerWg - 1u) /
                        detail_engram::EngramDequantMXFP8Kernel::kRowsPerWg;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> fp8_lut(256, h);
        h.parallel_for(sycl::nd_range<1>(n_wg * wg, wg),
                       detail_engram::EngramDequantMXFP8Kernel{raw_mxfp8, out_f32, n_rows, row_stride, fp8_lut});
    });
}

inline void launch_engram_gate_apply(sycl::queue& q, float* H, const float* kv_all, const float* engram_gate,
                                     const uint8_t* is_dead, uint32_t T, uint32_t HC, uint32_t D,
                                     float rms_eps = 1e-20f) {
    if (T == 0u) return;
    const size_t wg = 256;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(64, h);
        h.parallel_for(sycl::nd_range<1>((size_t) T * HC * wg, wg),
                       detail_engram::EngramGateKernel{H, kv_all, engram_gate, is_dead, T, HC, D, rms_eps, smem});
    });
}

}  // namespace archi_own::ds4_sycl
