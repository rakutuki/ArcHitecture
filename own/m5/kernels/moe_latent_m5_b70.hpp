// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/m5/kernels/moe_latent_m5_b70.hpp - Xe2 SYCL & CPU reference kernels for Mistral 5 Nano (NemoChonk)
// Latent Shortcut MoE (28 layers x 512 experts, Top-10, D_lat=768, F_exp=1536, MXFP4):
//   * Router: probs = sigmoid(logits), selection_score = (bias_on_logits ? sigmoid(logits+bias) : probs+bias),
//     select Top-K (K=10) by descending selection_score (tie-break: lower expert id), normalize chosen probs
//     by sum(probs) when expert_weights_norm=true, multiply by routed_scale (3.16f).
//   * GPU L1 Batched MXFP4 Expert FFN:
//       - Uses unmodified `archi_own::ds4_fp4::e2m1_lut_lane` / `e2m1_decode_sg16` SIMD16 register-shuffle decode
//         and `archi_own::ds4_mxfp4::e8m0_to_fp32_half` (0 B SLM, coalesced 16-byte qs reads).
//       - Up projection fused with Tanh-soft-clamped Squared-ReLU (limit = 16.0f).
//       - Down projection fused with router-weight multiply & reduction across all L1-hit experts for each token.
//   * Host Cold Experts: executed in parallel on Zen 5 AVX-512 CPU threads via `m5_mxfp4_cpu.hpp`, then merged
//     into the latent buffer before `RMSNorm(ffn_routed_norm)` -> `ffn_latent_up` + `shared_expert`.
//
// Strict invariants:
//   * Zero `#pragma clang fp contract(off)` (ContractionOff == 0).
//   * In-order SYCL queue only (never uses `h.depends_on`).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include "../../ds4/kernels/fp4_e2m1_common_b70.hpp"
#include "../../ds4/kernels/mxfp4_b70.hpp"
#include "wide_residual_m5_b70.hpp"

#if defined(SYCL_LANGUAGE_VERSION)
#  include <sycl/sycl.hpp>
#endif

namespace archi_own::m5_sycl {

struct M5RouterChoice {
    int32_t expert_id = -1;
    float weight = 0.0f;
};

/// Exact CPU Router Top-K matching NemoChonk `router_bias_space="score"` (or `"logit"`),
/// `NORMALIZED_SIGMOID`, and `expert_weights_scale` (3.16f).
inline void m5_router_topk_cpu(const float* logits, const float* bias,
                               uint32_t T, uint32_t n_expert, uint32_t top_k,
                               bool bias_on_logits, bool norm_weights, float routed_scale,
                               int32_t* out_ids, float* out_weights) {
    std::vector<std::pair<float, int32_t>> cand(n_expert);
    std::vector<float> probs(n_expert);
    for (uint32_t t = 0; t < T; ++t) {
        const float* lt = logits + (size_t) t * n_expert;
        for (uint32_t e = 0; e < n_expert; ++e) {
            const float x = lt[e];
            const float p = 1.0f / (1.0f + std::exp(-x));
            probs[e] = p;
            const float b = bias ? bias[e] : 0.0f;
            const float sel = bias_on_logits ? (x + b) : (p + b);
            cand[e] = {sel, (int32_t) e};
        }
        std::partial_sort(cand.begin(), cand.begin() + top_k, cand.end(),
                          [](const auto& a, const auto& b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
        float wsum = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) {
            const int32_t eid = cand[k].second;
            out_ids[(size_t) t * top_k + k] = eid;
            const float pw = probs[(size_t) eid];
            out_weights[(size_t) t * top_k + k] = pw;
            wsum += pw;
        }
        const float inv = (norm_weights && wsum > 1e-20f) ? (routed_scale / wsum) : routed_scale;
        for (uint32_t k = 0; k < top_k; ++k) {
            out_weights[(size_t) t * top_k + k] *= inv;
        }
    }
}

/// CPU reference routed MXFP4 MoE FFN for a single token (used for golden parity tests).
inline void m5_moe_routed_cpu(const uint8_t* up_exps, size_t up_row_bytes,
                              const uint8_t* down_exps, size_t down_row_bytes,
                              const float* x_lat, const int32_t* top_ids, const float* top_w,
                              float* out_lat, uint32_t T, uint32_t top_k,
                              uint32_t D_lat, uint32_t F_exp, float clamp_scale = 16.0f) {
    const size_t up_exp_bytes = up_row_bytes * F_exp;
    const size_t down_exp_bytes = down_row_bytes * D_lat;
    std::vector<float> hid(F_exp), tmp(D_lat);
    for (uint32_t t = 0; t < T; ++t) {
        float* yt = out_lat + (size_t) t * D_lat;
        std::memset(yt, 0, (size_t) D_lat * sizeof(float));
        const float* xt = x_lat + (size_t) t * D_lat;
        for (uint32_t k = 0; k < top_k; ++k) {
            const int32_t eid = top_ids[(size_t) t * top_k + k];
            const float w = top_w[(size_t) t * top_k + k];
            if (eid < 0 || w == 0.0f) continue;
            ds4_mxfp4::mxfp4_gemv_cpu(up_exps + (size_t) eid * up_exp_bytes, up_row_bytes,
                                      xt, hid.data(), 1u, F_exp, D_lat, D_lat, F_exp, false);
            for (uint32_t f = 0; f < F_exp; ++f) {
                hid[f] = clamped_squared_relu_f32(hid[f], clamp_scale);
            }
            ds4_mxfp4::mxfp4_gemv_cpu(down_exps + (size_t) eid * down_exp_bytes, down_row_bytes,
                                      hid.data(), tmp.data(), 1u, D_lat, F_exp, F_exp, D_lat, false);
            for (uint32_t d = 0; d < D_lat; ++d) {
                yt[d] += w * tmp[d];
            }
        }
    }
}

#if defined(SYCL_LANGUAGE_VERSION)

struct M5L1Task {
    uint32_t tok_idx;     // token index in [0, T)
    uint32_t l1_slot;     // resident L1 VRAM slot index
    float weight;         // normalized * routed_scale weight
};

namespace detail_m5_moe {

/// Batched GPU MXFP4 Up + Tanh-Clamped Squared-ReLU across `n_tasks` L1-resident (token, expert) pairs.
/// Each SIMD16 subgroup computes 1 output row `r in [0, F_exp)` for task `ti in [0, n_tasks)`.
struct M5L1UpActKernel {
    const uint8_t* l1_pool;   // Contiguous L1 VRAM pool: slot s at l1_pool + s * slot_stride
    size_t slot_stride;       // aligned up_bytes + down_bytes
    size_t up_row_bytes;      // (D_lat / 32) * 17
    const M5L1Task* tasks;    // [n_tasks]
    const float* x_lat;       // [T, D_lat]
    float* hid_out;           // [n_tasks, F_exp]
    uint32_t n_tasks;
    uint32_t D_lat;
    uint32_t F_exp;
    float clamp_scale;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<2> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t ti = (uint32_t) it.get_global_id(0);
        const uint32_t r = (uint32_t) (it.get_global_id(1) / 16u);
        if (ti >= n_tasks || r >= F_exp) return;

        const M5L1Task task = tasks[ti];
        const uint8_t* w_up = l1_pool + (size_t) task.l1_slot * slot_stride;
        const uint8_t* row = w_up + (size_t) r * up_row_bytes;
        const float* xt = x_lat + (size_t) task.tok_idx * D_lat;

        const float lut2 = ds4_fp4::e2m1_lut_lane(lane) * 2.0f;
        const uint32_t nb = D_lat / ds4_mxfp4::kQkMxfp4;
        float acc = 0.0f;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t) b * ds4_mxfp4::kBlockMxfp4Bytes;
            const float d = ds4_mxfp4::e8m0_to_fp32_half(blk[0]);
            const uint8_t p = blk[1u + lane];
            const float w0 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (p & 0x0Fu)) * d;
            const float w1 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (p >> 4)) * d;
            const uint32_t k0 = b * 32u + lane;
            acc = sycl::fma(w0, xt[k0], acc);
            acc = sycl::fma(w1, xt[k0 + 16u], acc);
        }
        const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0u) {
            float y = 0.0f;
            if (sum > 0.0f) {
                const float c = (clamp_scale > 0.0f) ? (clamp_scale * sycl::tanh(sum / clamp_scale)) : sum;
                y = (c > 0.0f) ? (c * c) : 0.0f;
            }
            hid_out[(size_t) ti * F_exp + r] = y;
        }
    }
};

/// Batched GPU MXFP4 Down projection + weight scaling across `n_tasks` L1-resident pairs.
/// Writes per-task weighted output `task_out[ti, d]`, then a fast deterministic reduce sums into `out_lat[t, d]`
/// (avoids FP atomic nondeterminism for bit-clean parity!).
struct M5L1DownKernel {
    const uint8_t* l1_pool;
    size_t slot_stride;
    size_t down_offset;       // aligned up_bytes inside each slot
    size_t down_row_bytes;    // (F_exp / 32) * 17
    const M5L1Task* tasks;    // [n_tasks]
    const float* hid_in;      // [n_tasks, F_exp]
    float* task_out;          // [n_tasks, D_lat]
    uint32_t n_tasks;
    uint32_t D_lat;
    uint32_t F_exp;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<2> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t ti = (uint32_t) it.get_global_id(0);
        const uint32_t r = (uint32_t) (it.get_global_id(1) / 16u);
        if (ti >= n_tasks || r >= D_lat) return;

        const M5L1Task task = tasks[ti];
        const uint8_t* w_dn = l1_pool + (size_t) task.l1_slot * slot_stride + down_offset;
        const uint8_t* row = w_dn + (size_t) r * down_row_bytes;
        const float* ht = hid_in + (size_t) ti * F_exp;

        const float lut2 = ds4_fp4::e2m1_lut_lane(lane) * 2.0f;
        const uint32_t nb = F_exp / ds4_mxfp4::kQkMxfp4;
        float acc = 0.0f;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t) b * ds4_mxfp4::kBlockMxfp4Bytes;
            const float d = ds4_mxfp4::e8m0_to_fp32_half(blk[0]);
            const uint8_t p = blk[1u + lane];
            const float w0 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (p & 0x0Fu)) * d;
            const float w1 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (p >> 4)) * d;
            const uint32_t k0 = b * 32u + lane;
            acc = sycl::fma(w0, ht[k0], acc);
            acc = sycl::fma(w1, ht[k0 + 16u], acc);
        }
        const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0u) {
            task_out[(size_t) ti * D_lat + r] = sum * task.weight;
        }
    }
};

struct M5L1ReduceKernel {
    const M5L1Task* tasks;    // [n_tasks] sorted by tok_idx
    const float* task_out;    // [n_tasks, D_lat]
    const uint32_t* tok_beg;  // [T]
    const uint32_t* tok_end;  // [T]
    float* out_lat;           // [T, D_lat] (accumulates onto existing values!)
    uint32_t T;
    uint32_t D_lat;

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t gid = (uint32_t) it.get_global_id(0);
        if (gid >= T * D_lat) return;
        const uint32_t t = gid / D_lat;
        const uint32_t d = gid % D_lat;
        const uint32_t b = tok_beg[t];
        const uint32_t e = tok_end[t];
        float sum = 0.0f;
        for (uint32_t ti = b; ti < e; ++ti) {
            sum += task_out[(size_t) ti * D_lat + d];
        }
        out_lat[gid] += sum;
    }
};

}  // namespace detail_m5_moe

inline void launch_m5_l1_experts(sycl::queue& q,
                                 const uint8_t* l1_pool, size_t slot_stride,
                                 size_t up_row_bytes, size_t down_offset, size_t down_row_bytes,
                                 const M5L1Task* d_tasks, uint32_t n_tasks,
                                 const uint32_t* d_tok_beg, const uint32_t* d_tok_end,
                                 const float* d_x_lat, float* d_hid, float* d_task_out, float* d_out_lat,
                                 uint32_t T, uint32_t D_lat, uint32_t F_exp, float clamp_scale = 16.0f) {
    if (n_tasks == 0u || T == 0u) return;
    constexpr size_t wg = 256u;
    const size_t gs_up = ((size_t) F_exp * 16u + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({(size_t) n_tasks, gs_up}, {1u, wg}),
                       detail_m5_moe::M5L1UpActKernel{
                           l1_pool, slot_stride, up_row_bytes, d_tasks, d_x_lat, d_hid,
                           n_tasks, D_lat, F_exp, clamp_scale});
    });
    const size_t gs_dn = ((size_t) D_lat * 16u + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({(size_t) n_tasks, gs_dn}, {1u, wg}),
                       detail_m5_moe::M5L1DownKernel{
                           l1_pool, slot_stride, down_offset, down_row_bytes, d_tasks, d_hid, d_task_out,
                           n_tasks, D_lat, F_exp});
    });
    const size_t gs_red = ((size_t) T * D_lat + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs_red, wg),
                       detail_m5_moe::M5L1ReduceKernel{d_tasks, d_task_out, d_tok_beg, d_tok_end, d_out_lat, T, D_lat});
    });
}

#endif  // SYCL_LANGUAGE_VERSION

}  // namespace archi_own::m5_sycl
