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
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>
#include <utility>
#include <vector>

#include "../../ds4/kernels/fp4_e2m1_common_b70.hpp"
#include "../../ds4/kernels/mxfp4_b70.hpp"
#include "wide_residual_m5_b70.hpp"

#if defined(SYCL_LANGUAGE_VERSION)
#  include <sycl/sycl.hpp>
#  if __has_include(<sycl/ext/oneapi/experimental/graph.hpp>)
#    include <sycl/ext/oneapi/experimental/graph.hpp>
#    define ARCHI_M5_HAS_SYCL_GRAPH 1
#  else
#    define ARCHI_M5_HAS_SYCL_GRAPH 0
#  endif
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
    uint32_t l1_slot;     // resident L1 VRAM slot index, or kM5ColdSlotSentinel if cold
    float weight;         // normalized * routed_scale weight
};

/// Prefill grouped L1 task (packs up to 8 tokens sharing the same L1 MXFP4 expert slot so each block is decoded ONCE).
struct M5L1Group {
    uint32_t l1_slot;
    uint32_t count;           // 1..8
    uint32_t tok_idx[8];      // index into d_x_lat [T, D_lat]
    uint32_t task_idx[8];     // original [t * top_k + k] slot in d_hid / d_task_out
    float weight[8];
};

/// Prefill XMX grouped L1 tile (up to 32 tokens sharing one L1 MXFP4 expert slot, stored in CSR slices).
struct M5L1XmxTile {
    uint32_t l1_slot;
    uint32_t beg;             // start offset in csr_tok / csr_task / csr_w
    uint32_t count;           // 8..32
};

/// Pinned USM per-MoE-layer doorbell slot for zero-sync T==1 Command Graph Decode overlap.
inline constexpr uint32_t kM5MaxDoorbellLatent = 1536u;
inline constexpr uint32_t kM5MaxDoorbellTopK   = 16u;

struct alignas(64) M5DecodeSyncSlot {
    volatile uint32_t route_seq;
    volatile uint32_t n_cold;
    int32_t cold_ids[kM5MaxDoorbellTopK];
    float cold_w[kM5MaxDoorbellTopK];
    int32_t all_ids[kM5MaxDoorbellTopK];
    uint32_t _pad0[12];
    alignas(64) float lat_in[kM5MaxDoorbellLatent];
    alignas(64) float lat_cold[kM5MaxDoorbellLatent];
    volatile uint32_t done_seq;
    uint32_t _pad1[15];
};

/// Pinned USM per-MoE-layer doorbell slot for Multi-Width (W in {2,3,4,5}) Verify SYCL Command Graph.
inline constexpr uint32_t kM5VerifyGraphMaxW = 5u;
inline constexpr uint32_t kM5VerifyMaxTasks  = kM5VerifyGraphMaxW * kM5MaxDoorbellTopK;  // 80

/// Unique-L1-slot grouped task descriptor for small-batch Verify Graph (W in [2..5]):
/// loads each resident 1.65 MiB MXFP4 expert weight ONCE from VRAM and applies it to all `count` tokens sharing it!
struct M5L1SharedGroup {
    uint32_t l1_slot;
    uint32_t count;
    uint32_t tok_idx[kM5VerifyGraphMaxW];
    uint32_t task_idx[kM5VerifyGraphMaxW];
    float weight[kM5VerifyGraphMaxW];
};

struct alignas(64) M5VerifySyncSlot {
    volatile uint32_t route_seq;
    volatile uint32_t n_cold;
    uint32_t cold_tok[kM5VerifyMaxTasks];
    int32_t cold_ids[kM5VerifyMaxTasks];
    float cold_w[kM5VerifyMaxTasks];
    int32_t all_ids[kM5VerifyMaxTasks];
    alignas(64) float lat_in[kM5VerifyGraphMaxW * kM5MaxDoorbellLatent];
    alignas(64) float lat_cold[kM5VerifyGraphMaxW * kM5MaxDoorbellLatent];
    volatile uint32_t done_seq;
    uint32_t _pad1[15];
};

inline constexpr uint32_t kM5ColdSlotSentinel = 0xFFFFFFFFu;

/// Pack AoS GGML MXFP4 matrix [N, nb * 17] into 16B-aligned SoA [qs: N * nb * 16 B][scales: N * nb B] (0 extra bytes!).
/// Gives Xe2 GPU kernels 16-byte / 64-byte cache-line-aligned coalesced loads instead of strided 17-byte unaligned loads!
inline void m5_mxfp4_pack_aos_to_soa(const uint8_t* src, size_t src_row_bytes,
                                     uint8_t* dst, uint32_t N, uint32_t K) noexcept {
    const uint32_t nb = K / ds4_mxfp4::kQkMxfp4;
    const size_t qs_row = (size_t) nb * 16u;
    uint8_t* dst_qs = dst;
    uint8_t* dst_sc = dst + (size_t) N * qs_row;
    for (uint32_t r = 0; r < N; ++r) {
        const uint8_t* srow = src + (size_t) r * src_row_bytes;
        uint8_t* qrow = dst_qs + (size_t) r * qs_row;
        uint8_t* erow = dst_sc + (size_t) r * nb;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t* blk = srow + (size_t) b * ds4_mxfp4::kBlockMxfp4Bytes;
            erow[b] = blk[0];
            std::memcpy(qrow + (size_t) b * 16u, blk + 1u, 16u);
        }
    }
}

/// Inverse of `m5_mxfp4_pack_aos_to_soa`: unpack SoA [qs][scales] back into AoS GGML MXFP4 [N, dst_row_bytes].
/// Used by dynamic L1 promotion when evicting an initial-L1 expert back to Host Cold RAM (0-loss bit-exact).
inline void m5_mxfp4_unpack_soa_to_aos(const uint8_t* src, uint8_t* dst, size_t dst_row_bytes,
                                       uint32_t N, uint32_t K) noexcept {
    const uint32_t nb = K / ds4_mxfp4::kQkMxfp4;
    const size_t qs_row = (size_t) nb * 16u;
    const uint8_t* src_qs = src;
    const uint8_t* src_sc = src + (size_t) N * qs_row;
    for (uint32_t r = 0; r < N; ++r) {
        const uint8_t* qrow = src_qs + (size_t) r * qs_row;
        const uint8_t* erow = src_sc + (size_t) r * nb;
        uint8_t* drow = dst + (size_t) r * dst_row_bytes;
        for (uint32_t b = 0; b < nb; ++b) {
            uint8_t* blk = drow + (size_t) b * ds4_mxfp4::kBlockMxfp4Bytes;
            blk[0] = erow[b];
            std::memcpy(blk + 1u, qrow + (size_t) b * 16u, 16u);
        }
    }
}

namespace detail_m5_moe {

/// GPU-resident Router Top-K + L1/Cold slot dispatch (eliminates per-layer host D2H + q.wait() stall!).
/// 1 work-group (256 work-items = 16 subgroups of 16) per token t in [0, T).
/// Tie-break strictly matches CPU `m5_router_topk_cpu`: higher selection score first, lower expert_id on ties.
struct M5RouterTopKDispatchKernel {
    const float* logits;         // [T, n_expert]
    const float* bias;           // [n_expert] (optional, may be nullptr)
    const int32_t* slot_table;   // [n_expert]: >= 0 L1 slot, -1 cold
    int32_t* out_ids;            // [T, top_k]
    float* out_weights;          // [T, top_k]
    M5L1Task* out_l1_tasks;      // [T, top_k] (l1_slot = kM5ColdSlotSentinel if cold)
    uint32_t T;
    uint32_t n_expert;
    uint32_t top_k;
    int32_t bias_on_logits;
    int32_t norm_weights;
    float routed_scale;
    int32_t renorm_hits;         // != 0: rescale hit L1 weights by sum(all_k)/sum(hit_k) (Partial-MoE mode)
    sycl::local_accessor<float, 1> s_sel;     // [n_expert]
    sycl::local_accessor<float, 1> s_prob;    // [n_expert]
    sycl::local_accessor<float, 1> s_sg_val;  // [16]
    sycl::local_accessor<int32_t, 1> s_sg_id; // [16]
    sycl::local_accessor<int32_t, 1> s_top_e; // [top_k]
    sycl::local_accessor<float, 1> s_top_p;   // [top_k]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t t = (uint32_t) it.get_group(0);
        if (t >= T) return;
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);  // 256
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t nsg = lsz / 16u;

        const float* lt = logits + (size_t) t * n_expert;
        for (uint32_t e = lid; e < n_expert; e += lsz) {
            const float x = lt[e];
            const float p = 1.0f / (1.0f + sycl::exp(-x));
            const float b = (bias != nullptr) ? bias[e] : 0.0f;
            s_prob[e] = p;
            s_sel[e] = bias_on_logits ? (x + b) : (p + b);
        }
        sycl::group_barrier(grp);

        for (uint32_t k = 0; k < top_k; ++k) {
            float best_v = -3.402823466e+38f;
            int32_t best_e = 0x7FFFFFFF;
            for (uint32_t e = lid; e < n_expert; e += lsz) {
                const float v = s_sel[e];
                if (v > best_v || (v == best_v && (int32_t) e < best_e)) {
                    best_v = v;
                    best_e = (int32_t) e;
                }
            }
            // Sub-group argmax reduction with exact lower-id tie-break
            for (uint32_t off = 8u; off > 0u; off >>= 1) {
                const float ov = sycl::shift_group_left(sg, best_v, off);
                const int32_t oe = sycl::shift_group_left(sg, best_e, off);
                if (ov > best_v || (ov == best_v && oe < best_e)) {
                    best_v = ov;
                    best_e = oe;
                }
            }
            if (lane == 0u) {
                s_sg_val[sg_id] = best_v;
                s_sg_id[sg_id] = best_e;
            }
            sycl::group_barrier(grp);
            if (lid == 0u) {
                float gv = s_sg_val[0];
                int32_t ge = s_sg_id[0];
                for (uint32_t s = 1u; s < nsg; ++s) {
                    const float sv = s_sg_val[s];
                    const int32_t se = s_sg_id[s];
                    if (sv > gv || (sv == gv && se < ge)) {
                        gv = sv;
                        ge = se;
                    }
                }
                s_top_e[k] = ge;
                s_top_p[k] = (ge >= 0 && (uint32_t) ge < n_expert) ? s_prob[(uint32_t) ge] : 0.0f;
                if (ge >= 0 && (uint32_t) ge < n_expert) {
                    s_sel[(uint32_t) ge] = -3.402823466e+38f;
                }
            }
            sycl::group_barrier(grp);
        }

        if (lid < top_k) {
            float wsum = 0.0f;
            float hit_sum = 0.0f;
            for (uint32_t k = 0; k < top_k; ++k) {
                wsum += s_top_p[k];
                if (renorm_hits != 0 && slot_table != nullptr) {
                    const int32_t ek = s_top_e[k];
                    if (ek >= 0 && (uint32_t) ek < n_expert && slot_table[(uint32_t) ek] >= 0) {
                        hit_sum += s_top_p[k];
                    }
                }
            }
            const float inv = (norm_weights && wsum > 1e-20f) ? (routed_scale / wsum) : routed_scale;
            const float hit_scale = (renorm_hits != 0 && hit_sum > 1e-20f) ? (wsum / hit_sum) : 1.0f;
            const int32_t eid = s_top_e[lid];
            const float w = s_top_p[lid] * inv;
            const size_t oi = (size_t) t * top_k + lid;
            out_ids[oi] = eid;
            out_weights[oi] = w;
            const int32_t slot = (slot_table != nullptr && eid >= 0 && (uint32_t) eid < n_expert)
                                     ? slot_table[(uint32_t) eid]
                                     : -1;
            const float task_w = (slot >= 0) ? (w * hit_scale) : w;
            out_l1_tasks[oi] = M5L1Task{t, (slot >= 0) ? (uint32_t) slot : kM5ColdSlotSentinel, task_w};
        }
    }
};

/// Batched GPU MXFP4 Up + Tanh-Clamped Squared-ReLU (SoA 16B-aligned qs, zero SLM, 64B coalesced 4-block x 2 rows/SG).
struct M5L1UpActKernel {
    const uint8_t* l1_pool;   // Contiguous L1 VRAM pool (SoA packed: qs[F_exp*nb*16] followed by sc[F_exp*nb])
    size_t slot_stride;
    const M5L1Task* tasks;    // [n_tasks]
    const float* x_lat;       // [T, D_lat]
    float* hid_out;           // [n_tasks, F_exp]
    uint32_t n_tasks;
    uint32_t D_lat;
    uint32_t F_exp;
    float clamp_scale;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<2> it) const {
        const uint32_t ti = (uint32_t) it.get_global_id(0);
        if (ti >= n_tasks) return;
        const M5L1Task task = tasks[ti];
        if (task.l1_slot == kM5ColdSlotSentinel) return;
        const uint32_t r0 = (uint32_t) (it.get_global_id(1) / 16u) * 2u;
        if (r0 >= F_exp) return;

        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const float* xt = x_lat + (size_t) task.tok_idx * D_lat;

        const uint32_t nb = D_lat / ds4_mxfp4::kQkMxfp4;
        const uint8_t* w_up = l1_pool + (size_t) task.l1_slot * slot_stride;
        const uint8_t* sc_base = w_up + (size_t) F_exp * nb * 16u;
        const float lut2 = ds4_fp4::e2m1_lut_lane(lane) * 2.0f;

        const bool two_rows = (r0 + 1u < F_exp);
        float acc0 = 0.0f;
        float acc1 = 0.0f;

        if ((nb & 3u) == 0u && two_rows && (((uintptr_t) xt & 15u) == 0u) && (((uintptr_t) w_up & 3u) == 0u)) {
            const sycl::float4* x4 = reinterpret_cast<const sycl::float4*>(xt);
            const uint32_t* qs0_u32 = reinterpret_cast<const uint32_t*>(w_up + (size_t) r0 * nb * 16u);
            const uint32_t* qs1_u32 = reinterpret_cast<const uint32_t*>(w_up + (size_t) (r0 + 1u) * nb * 16u);
            const uint32_t* sc0_u32 = reinterpret_cast<const uint32_t*>(sc_base + (size_t) r0 * nb);
            const uint32_t* sc1_u32 = reinterpret_cast<const uint32_t*>(sc_base + (size_t) (r0 + 1u) * nb);
            const uint32_t blk_in_4 = lane >> 2;
            const uint32_t q_in_blk = lane & 3u;
            auto dec_u32 = [&](uint32_t q4, const sycl::float4& xlo, const sycl::float4& xhi) -> float {
                const uint32_t p0 = q4 & 0xFFu;
                const uint32_t p1 = (q4 >> 8) & 0xFFu;
                const uint32_t p2 = (q4 >> 16) & 0xFFu;
                const uint32_t p3 = q4 >> 24;
                float bacc = 0.0f;
                bacc = sycl::fma(ds4_fp4::e2m1_decode_sg16(sg, lut2, p0 & 0x0Fu), xlo.x(), bacc);
                bacc = sycl::fma(ds4_fp4::e2m1_decode_sg16(sg, lut2, p1 & 0x0Fu), xlo.y(), bacc);
                bacc = sycl::fma(ds4_fp4::e2m1_decode_sg16(sg, lut2, p2 & 0x0Fu), xlo.z(), bacc);
                bacc = sycl::fma(ds4_fp4::e2m1_decode_sg16(sg, lut2, p3 & 0x0Fu), xlo.w(), bacc);
                bacc = sycl::fma(ds4_fp4::e2m1_decode_sg16(sg, lut2, p0 >> 4), xhi.x(), bacc);
                bacc = sycl::fma(ds4_fp4::e2m1_decode_sg16(sg, lut2, p1 >> 4), xhi.y(), bacc);
                bacc = sycl::fma(ds4_fp4::e2m1_decode_sg16(sg, lut2, p2 >> 4), xhi.z(), bacc);
                bacc = sycl::fma(ds4_fp4::e2m1_decode_sg16(sg, lut2, p3 >> 4), xhi.w(), bacc);
                return bacc;
            };
            for (uint32_t b0 = 0u; b0 < nb; b0 += 4u) {
                const uint32_t b = b0 + blk_in_4;
                const sycl::float4 xlo = x4[b * 8u + q_in_blk];
                const sycl::float4 xhi = x4[b * 8u + 4u + q_in_blk];
                const uint32_t qidx = (b0 << 2) + lane;
                const uint32_t sc4_0 = sc0_u32[b0 >> 2];
                const uint32_t sc4_1 = sc1_u32[b0 >> 2];
                const float d0 = ds4_mxfp4::e8m0_to_fp32_half((sc4_0 >> (blk_in_4 * 8u)) & 0xFFu);
                const float d1 = ds4_mxfp4::e8m0_to_fp32_half((sc4_1 >> (blk_in_4 * 8u)) & 0xFFu);
                acc0 = sycl::fma(dec_u32(qs0_u32[qidx], xlo, xhi), d0, acc0);
                acc1 = sycl::fma(dec_u32(qs1_u32[qidx], xlo, xhi), d1, acc1);
            }
        } else {
            const uint8_t* qs_r0 = w_up + (size_t) r0 * nb * 16u;
            const uint8_t* sc_r0 = sc_base + (size_t) r0 * nb;
            const uint8_t* qs_r1 = two_rows ? (w_up + (size_t) (r0 + 1u) * nb * 16u) : nullptr;
            const uint8_t* sc_r1 = two_rows ? (sc_base + (size_t) (r0 + 1u) * nb) : nullptr;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint32_t k0 = b * 32u + lane;
                const float x0 = xt[k0];
                const float x1 = xt[k0 + 16u];
                const float d0 = ds4_mxfp4::e8m0_to_fp32_half(sc_r0[b]);
                const uint8_t p0 = qs_r0[(size_t) b * 16u + lane];
                acc0 = sycl::fma(ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (p0 & 0x0Fu)) * d0, x0, acc0);
                acc0 = sycl::fma(ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (p0 >> 4)) * d0, x1, acc0);
                if (two_rows) {
                    const float d1 = ds4_mxfp4::e8m0_to_fp32_half(sc_r1[b]);
                    const uint8_t p1 = qs_r1[(size_t) b * 16u + lane];
                    acc1 = sycl::fma(ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (p1 & 0x0Fu)) * d1, x0, acc1);
                    acc1 = sycl::fma(ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (p1 >> 4)) * d1, x1, acc1);
                }
            }
        }
        auto emit_up = [&](uint32_t r, float acc) {
            const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0u) {
                float y = 0.0f;
                if (sum > 0.0f) {
                    const float c = (clamp_scale > 0.0f) ? (clamp_scale * sycl::tanh(sum / clamp_scale)) : sum;
                    y = (c > 0.0f) ? (c * c) : 0.0f;
                }
                hid_out[(size_t) ti * F_exp + r] = y;
            }
        };
        emit_up(r0, acc0);
        if (two_rows) emit_up(r0 + 1u, acc1);
    }
};

/// Batched GPU MXFP4 Down projection + weight scaling (SoA 16B-aligned qs, zero SLM, 64B coalesced 4-block x 2 rows/SG).
struct M5L1DownKernel {
    const uint8_t* l1_pool;
    size_t slot_stride;
    size_t down_offset;
    const M5L1Task* tasks;    // [n_tasks]
    const float* hid_in;      // [n_tasks, F_exp]
    float* task_out;          // [n_tasks, D_lat]
    uint32_t n_tasks;
    uint32_t D_lat;
    uint32_t F_exp;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<2> it) const {
        const uint32_t ti = (uint32_t) it.get_global_id(0);
        if (ti >= n_tasks) return;
        const M5L1Task task = tasks[ti];
        if (task.l1_slot == kM5ColdSlotSentinel) return;
        const uint32_t r0 = (uint32_t) (it.get_global_id(1) / 16u) * 2u;
        if (r0 >= D_lat) return;

        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const float* ht = hid_in + (size_t) ti * F_exp;

        const uint32_t nb = F_exp / ds4_mxfp4::kQkMxfp4;
        const uint8_t* w_dn = l1_pool + (size_t) task.l1_slot * slot_stride + down_offset;
        const uint8_t* sc_base = w_dn + (size_t) D_lat * nb * 16u;
        const float lut2 = ds4_fp4::e2m1_lut_lane(lane) * 2.0f;

        const bool two_rows = (r0 + 1u < D_lat);
        float acc0 = 0.0f;
        float acc1 = 0.0f;

        if ((nb & 3u) == 0u && two_rows && (((uintptr_t) ht & 15u) == 0u) && (((uintptr_t) w_dn & 3u) == 0u)) {
            const sycl::float4* x4 = reinterpret_cast<const sycl::float4*>(ht);
            const uint32_t* qs0_u32 = reinterpret_cast<const uint32_t*>(w_dn + (size_t) r0 * nb * 16u);
            const uint32_t* qs1_u32 = reinterpret_cast<const uint32_t*>(w_dn + (size_t) (r0 + 1u) * nb * 16u);
            const uint32_t* sc0_u32 = reinterpret_cast<const uint32_t*>(sc_base + (size_t) r0 * nb);
            const uint32_t* sc1_u32 = reinterpret_cast<const uint32_t*>(sc_base + (size_t) (r0 + 1u) * nb);
            const uint32_t blk_in_4 = lane >> 2;
            const uint32_t q_in_blk = lane & 3u;
            auto dec_u32 = [&](uint32_t q4, const sycl::float4& xlo, const sycl::float4& xhi) -> float {
                const uint32_t p0 = q4 & 0xFFu;
                const uint32_t p1 = (q4 >> 8) & 0xFFu;
                const uint32_t p2 = (q4 >> 16) & 0xFFu;
                const uint32_t p3 = q4 >> 24;
                float bacc = 0.0f;
                bacc = sycl::fma(ds4_fp4::e2m1_decode_sg16(sg, lut2, p0 & 0x0Fu), xlo.x(), bacc);
                bacc = sycl::fma(ds4_fp4::e2m1_decode_sg16(sg, lut2, p1 & 0x0Fu), xlo.y(), bacc);
                bacc = sycl::fma(ds4_fp4::e2m1_decode_sg16(sg, lut2, p2 & 0x0Fu), xlo.z(), bacc);
                bacc = sycl::fma(ds4_fp4::e2m1_decode_sg16(sg, lut2, p3 & 0x0Fu), xlo.w(), bacc);
                bacc = sycl::fma(ds4_fp4::e2m1_decode_sg16(sg, lut2, p0 >> 4), xhi.x(), bacc);
                bacc = sycl::fma(ds4_fp4::e2m1_decode_sg16(sg, lut2, p1 >> 4), xhi.y(), bacc);
                bacc = sycl::fma(ds4_fp4::e2m1_decode_sg16(sg, lut2, p2 >> 4), xhi.z(), bacc);
                bacc = sycl::fma(ds4_fp4::e2m1_decode_sg16(sg, lut2, p3 >> 4), xhi.w(), bacc);
                return bacc;
            };
            for (uint32_t b0 = 0u; b0 < nb; b0 += 4u) {
                const uint32_t b = b0 + blk_in_4;
                const sycl::float4 xlo = x4[b * 8u + q_in_blk];
                const sycl::float4 xhi = x4[b * 8u + 4u + q_in_blk];
                const uint32_t qidx = (b0 << 2) + lane;
                const uint32_t sc4_0 = sc0_u32[b0 >> 2];
                const uint32_t sc4_1 = sc1_u32[b0 >> 2];
                const float d0 = ds4_mxfp4::e8m0_to_fp32_half((sc4_0 >> (blk_in_4 * 8u)) & 0xFFu);
                const float d1 = ds4_mxfp4::e8m0_to_fp32_half((sc4_1 >> (blk_in_4 * 8u)) & 0xFFu);
                acc0 = sycl::fma(dec_u32(qs0_u32[qidx], xlo, xhi), d0, acc0);
                acc1 = sycl::fma(dec_u32(qs1_u32[qidx], xlo, xhi), d1, acc1);
            }
        } else {
            const uint8_t* qs_r0 = w_dn + (size_t) r0 * nb * 16u;
            const uint8_t* sc_r0 = sc_base + (size_t) r0 * nb;
            const uint8_t* qs_r1 = two_rows ? (w_dn + (size_t) (r0 + 1u) * nb * 16u) : nullptr;
            const uint8_t* sc_r1 = two_rows ? (sc_base + (size_t) (r0 + 1u) * nb) : nullptr;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint32_t k0 = b * 32u + lane;
                const float x0 = ht[k0];
                const float x1 = ht[k0 + 16u];
                const float d0 = ds4_mxfp4::e8m0_to_fp32_half(sc_r0[b]);
                const uint8_t p0 = qs_r0[(size_t) b * 16u + lane];
                acc0 = sycl::fma(ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (p0 & 0x0Fu)) * d0, x0, acc0);
                acc0 = sycl::fma(ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (p0 >> 4)) * d0, x1, acc0);
                if (two_rows) {
                    const float d1 = ds4_mxfp4::e8m0_to_fp32_half(sc_r1[b]);
                    const uint8_t p1 = qs_r1[(size_t) b * 16u + lane];
                    acc1 = sycl::fma(ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (p1 & 0x0Fu)) * d1, x0, acc1);
                    acc1 = sycl::fma(ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (p1 >> 4)) * d1, x1, acc1);
                }
            }
        }
        const float sum0 = sycl::reduce_over_group(sg, acc0, sycl::plus<float>());
        if (lane == 0u) task_out[(size_t) ti * D_lat + r0] = sum0 * task.weight;
        if (two_rows) {
            const float sum1 = sycl::reduce_over_group(sg, acc1, sycl::plus<float>());
            if (lane == 0u) task_out[(size_t) ti * D_lat + r0 + 1u] = sum1 * task.weight;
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

/// Fused T==1 L1 MXFP4 Down projection + router-weight reduction across all Top-K slots (eliminates d_l1_tout + Reduce!).
/// 1 WG (256 threads = 16 sub-groups) processes 16 output rows of D_lat across all L1-hit experts k in [0, top_k).
struct M5L1DownReduceT1Kernel {
    const uint8_t* l1_pool;
    size_t slot_stride;
    size_t down_offset;
    const M5L1Task* tasks;    // [top_k]
    const float* hid_in;      // [top_k, F_exp]
    float* out_lat;           // [D_lat]
    uint32_t top_k;
    uint32_t D_lat;
    uint32_t F_exp;
    sycl::local_accessor<float, 1> h_slm;  // [kTileF] (4 KB)

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        constexpr uint32_t kTileBlocks = 32u;  // 32 blocks = 1024 floats = 4 KB SLM

        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);  // 256
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t r = (uint32_t) (it.get_global_id(0) / 16u);
        const bool valid_r = (r < D_lat);

        const uint32_t nb = F_exp / ds4_mxfp4::kQkMxfp4;
        const float lut2 = ds4_fp4::e2m1_lut_lane(lane) * 2.0f;
        float out_acc = 0.0f;

        for (uint32_t k = 0u; k < top_k; ++k) {
            const M5L1Task task = tasks[k];
            if (task.l1_slot == kM5ColdSlotSentinel) continue;

            const uint8_t* w_dn = l1_pool + (size_t) task.l1_slot * slot_stride + down_offset;
            const uint8_t* qs_row = valid_r ? (w_dn + (size_t) r * nb * 16u) : nullptr;
            const uint8_t* sc_row = valid_r ? (w_dn + (size_t) D_lat * nb * 16u + (size_t) r * nb) : nullptr;
            const float* hk = hid_in + (size_t) k * F_exp;

            float exp_acc = 0.0f;
            for (uint32_t b0 = 0u; b0 < nb; b0 += kTileBlocks) {
                const uint32_t tb = (nb - b0 >= kTileBlocks) ? kTileBlocks : (nb - b0);
                const uint32_t tf = tb * 32u;
                const uint32_t f0 = b0 * 32u;
                for (uint32_t idx = lid; idx < tf; idx += lsz) {
                    h_slm[idx] = hk[f0 + idx];
                }
                sycl::group_barrier(grp);

                if (valid_r) {
                    for (uint32_t db = 0u; db < tb; ++db) {
                        const uint32_t b = b0 + db;
                        const float d = ds4_mxfp4::e8m0_to_fp32_half(sc_row[b]);
                        const uint8_t p = qs_row[(size_t) b * 16u + lane];
                        const float w0 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (p & 0x0Fu)) * d;
                        const float w1 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (p >> 4)) * d;
                        const uint32_t kf = db * 32u + lane;
                        exp_acc = sycl::fma(w0, h_slm[kf], exp_acc);
                        exp_acc = sycl::fma(w1, h_slm[kf + 16u], exp_acc);
                    }
                }
                sycl::group_barrier(grp);
            }
            if (valid_r) {
                const float sum = sycl::reduce_over_group(sg, exp_acc, sycl::plus<float>());
                out_acc = sycl::fma(sum, task.weight, out_acc);
            }
        }
        if (valid_r && lane == 0u) {
            out_lat[r] = out_acc;
        }
    }
};

/// Fixed-stride [T, top_k] reduction kernel (reads directly from GPU-generated d_l1_tasks with zero host sync!).
struct M5L1ReduceFixedKernel {
    const M5L1Task* tasks;    // [T * top_k]
    const float* task_out;    // [T * top_k, D_lat]
    float* out_lat;           // [T, D_lat] (overwrites with L1 sum; no separate memset needed!)
    uint32_t T;
    uint32_t top_k;
    uint32_t D_lat;

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t gid = (uint32_t) it.get_global_id(0);
        if (gid >= T * D_lat) return;
        const uint32_t t = gid / D_lat;
        const uint32_t d = gid % D_lat;
        const uint32_t base = t * top_k;
        float sum = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) {
            if (tasks[base + k].l1_slot != kM5ColdSlotSentinel) {
                sum += task_out[(size_t) (base + k) * D_lat + d];
            }
        }
        out_lat[gid] = sum;
    }
};

/// Prefill grouped GPU MXFP4 Up + Clamped-SqReLU (zero SLM, 64B coalesced 4-block weights reused across <= 8 tokens).
struct M5L1UpGroupedKernel {
    const uint8_t* l1_pool;
    size_t slot_stride;
    const M5L1Group* groups;  // [n_groups]
    const float* x_lat;       // [T, D_lat]
    float* hid_out;           // [T * top_k, F_exp]
    uint32_t n_groups;
    uint32_t D_lat;
    uint32_t F_exp;
    float clamp_scale;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<2> it) const {
        const uint32_t gi = (uint32_t) it.get_global_id(0);
        if (gi >= n_groups) return;
        const M5L1Group grp = groups[gi];
        const uint32_t cnt = grp.count;
        const uint32_t r = (uint32_t) (it.get_global_id(1) / 16u);
        if (r >= F_exp) return;

        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();

        const uint32_t nb = D_lat / ds4_mxfp4::kQkMxfp4;
        const uint8_t* w_up = l1_pool + (size_t) grp.l1_slot * slot_stride;
        const uint8_t* qs_row = w_up + (size_t) r * nb * 16u;
        const uint8_t* sc_row = w_up + (size_t) F_exp * nb * 16u + (size_t) r * nb;

        const float lut2 = ds4_fp4::e2m1_lut_lane(lane) * 2.0f;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        if ((nb & 3u) == 0u && (((uintptr_t) w_up & 3u) == 0u) && (((uintptr_t) x_lat & 15u) == 0u)) {
            const uint32_t* qs_u32 = reinterpret_cast<const uint32_t*>(qs_row);
            const uint32_t* sc_u32 = reinterpret_cast<const uint32_t*>(sc_row);
            const sycl::float4* x4[8]{};
            for (uint32_t c = 0u; c < cnt; ++c) {
                x4[c] = reinterpret_cast<const sycl::float4*>(x_lat + (size_t) grp.tok_idx[c] * D_lat);
            }
            const uint32_t blk_in_4 = lane >> 2;
            const uint32_t q_in_blk = lane & 3u;
            for (uint32_t b0 = 0u; b0 < nb; b0 += 4u) {
                const uint32_t b = b0 + blk_in_4;
                const uint32_t sc4 = sc_u32[b0 >> 2];
                const float d = ds4_mxfp4::e8m0_to_fp32_half((sc4 >> (blk_in_4 * 8u)) & 0xFFu);
                const uint32_t q4 = qs_u32[(b0 << 2) + lane];
                const uint32_t p0 = q4 & 0xFFu;
                const uint32_t p1 = (q4 >> 8) & 0xFFu;
                const uint32_t p2 = (q4 >> 16) & 0xFFu;
                const uint32_t p3 = q4 >> 24;
                const float w0 = ds4_fp4::e2m1_decode_sg16(sg, lut2, p0 & 0x0Fu) * d;
                const float w1 = ds4_fp4::e2m1_decode_sg16(sg, lut2, p1 & 0x0Fu) * d;
                const float w2 = ds4_fp4::e2m1_decode_sg16(sg, lut2, p2 & 0x0Fu) * d;
                const float w3 = ds4_fp4::e2m1_decode_sg16(sg, lut2, p3 & 0x0Fu) * d;
                const float w4 = ds4_fp4::e2m1_decode_sg16(sg, lut2, p0 >> 4) * d;
                const float w5 = ds4_fp4::e2m1_decode_sg16(sg, lut2, p1 >> 4) * d;
                const float w6 = ds4_fp4::e2m1_decode_sg16(sg, lut2, p2 >> 4) * d;
                const float w7 = ds4_fp4::e2m1_decode_sg16(sg, lut2, p3 >> 4) * d;
                const uint32_t idx_lo = b * 8u + q_in_blk;
                const uint32_t idx_hi = idx_lo + 4u;
                for (uint32_t c = 0u; c < cnt; ++c) {
                    const sycl::float4 xlo = x4[c][idx_lo];
                    const sycl::float4 xhi = x4[c][idx_hi];
                    acc[c] = sycl::fma(w0, xlo.x(), acc[c]);
                    acc[c] = sycl::fma(w1, xlo.y(), acc[c]);
                    acc[c] = sycl::fma(w2, xlo.z(), acc[c]);
                    acc[c] = sycl::fma(w3, xlo.w(), acc[c]);
                    acc[c] = sycl::fma(w4, xhi.x(), acc[c]);
                    acc[c] = sycl::fma(w5, xhi.y(), acc[c]);
                    acc[c] = sycl::fma(w6, xhi.z(), acc[c]);
                    acc[c] = sycl::fma(w7, xhi.w(), acc[c]);
                }
            }
        } else {
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = ds4_mxfp4::e8m0_to_fp32_half(sc_row[b]);
                const uint8_t p = qs_row[(size_t) b * 16u + lane];
                const float w0 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (p & 0x0Fu)) * d;
                const float w1 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (p >> 4)) * d;
                const uint32_t k0 = b * 32u + lane;
                for (uint32_t c = 0; c < cnt; ++c) {
                    const float* xt = x_lat + (size_t) grp.tok_idx[c] * D_lat + k0;
                    acc[c] = sycl::fma(w0, xt[0], acc[c]);
                    acc[c] = sycl::fma(w1, xt[16], acc[c]);
                }
            }
        }
        for (uint32_t c = 0; c < cnt; ++c) {
            const float sum = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
            if (lane == 0u) {
                float y = 0.0f;
                if (sum > 0.0f) {
                    const float cv = (clamp_scale > 0.0f) ? (clamp_scale * sycl::tanh(sum / clamp_scale)) : sum;
                    y = (cv > 0.0f) ? (cv * cv) : 0.0f;
                }
                hid_out[(size_t) grp.task_idx[c] * F_exp + r] = y;
            }
        }
    }
};

/// Prefill grouped GPU MXFP4 Down + weight scaling (zero SLM, 64B coalesced 4-block weights reused across <= 8 tokens).
struct M5L1DownGroupedKernel {
    const uint8_t* l1_pool;
    size_t slot_stride;
    size_t down_offset;
    const M5L1Group* groups;
    const float* hid_in;      // [T * top_k, F_exp]
    float* task_out;          // [T * top_k, D_lat]
    uint32_t n_groups;
    uint32_t D_lat;
    uint32_t F_exp;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<2> it) const {
        const uint32_t gi = (uint32_t) it.get_global_id(0);
        if (gi >= n_groups) return;
        const M5L1Group grp = groups[gi];
        const uint32_t cnt = grp.count;
        const uint32_t r = (uint32_t) (it.get_global_id(1) / 16u);
        if (r >= D_lat) return;

        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();

        const uint32_t nb = F_exp / ds4_mxfp4::kQkMxfp4;
        const uint8_t* w_dn = l1_pool + (size_t) grp.l1_slot * slot_stride + down_offset;
        const uint8_t* qs_row = w_dn + (size_t) r * nb * 16u;
        const uint8_t* sc_row = w_dn + (size_t) D_lat * nb * 16u + (size_t) r * nb;

        const float lut2 = ds4_fp4::e2m1_lut_lane(lane) * 2.0f;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        if ((nb & 3u) == 0u && (((uintptr_t) w_dn & 3u) == 0u) && (((uintptr_t) hid_in & 15u) == 0u)) {
            const uint32_t* qs_u32 = reinterpret_cast<const uint32_t*>(qs_row);
            const uint32_t* sc_u32 = reinterpret_cast<const uint32_t*>(sc_row);
            const sycl::float4* h4[8]{};
            for (uint32_t c = 0u; c < cnt; ++c) {
                h4[c] = reinterpret_cast<const sycl::float4*>(hid_in + (size_t) grp.task_idx[c] * F_exp);
            }
            const uint32_t blk_in_4 = lane >> 2;
            const uint32_t q_in_blk = lane & 3u;
            for (uint32_t b0 = 0u; b0 < nb; b0 += 4u) {
                const uint32_t b = b0 + blk_in_4;
                const uint32_t sc4 = sc_u32[b0 >> 2];
                const float d = ds4_mxfp4::e8m0_to_fp32_half((sc4 >> (blk_in_4 * 8u)) & 0xFFu);
                const uint32_t q4 = qs_u32[(b0 << 2) + lane];
                const uint32_t p0 = q4 & 0xFFu;
                const uint32_t p1 = (q4 >> 8) & 0xFFu;
                const uint32_t p2 = (q4 >> 16) & 0xFFu;
                const uint32_t p3 = q4 >> 24;
                const float w0 = ds4_fp4::e2m1_decode_sg16(sg, lut2, p0 & 0x0Fu) * d;
                const float w1 = ds4_fp4::e2m1_decode_sg16(sg, lut2, p1 & 0x0Fu) * d;
                const float w2 = ds4_fp4::e2m1_decode_sg16(sg, lut2, p2 & 0x0Fu) * d;
                const float w3 = ds4_fp4::e2m1_decode_sg16(sg, lut2, p3 & 0x0Fu) * d;
                const float w4 = ds4_fp4::e2m1_decode_sg16(sg, lut2, p0 >> 4) * d;
                const float w5 = ds4_fp4::e2m1_decode_sg16(sg, lut2, p1 >> 4) * d;
                const float w6 = ds4_fp4::e2m1_decode_sg16(sg, lut2, p2 >> 4) * d;
                const float w7 = ds4_fp4::e2m1_decode_sg16(sg, lut2, p3 >> 4) * d;
                const uint32_t idx_lo = b * 8u + q_in_blk;
                const uint32_t idx_hi = idx_lo + 4u;
                for (uint32_t c = 0u; c < cnt; ++c) {
                    const sycl::float4 hlo = h4[c][idx_lo];
                    const sycl::float4 hhi = h4[c][idx_hi];
                    acc[c] = sycl::fma(w0, hlo.x(), acc[c]);
                    acc[c] = sycl::fma(w1, hlo.y(), acc[c]);
                    acc[c] = sycl::fma(w2, hlo.z(), acc[c]);
                    acc[c] = sycl::fma(w3, hlo.w(), acc[c]);
                    acc[c] = sycl::fma(w4, hhi.x(), acc[c]);
                    acc[c] = sycl::fma(w5, hhi.y(), acc[c]);
                    acc[c] = sycl::fma(w6, hhi.z(), acc[c]);
                    acc[c] = sycl::fma(w7, hhi.w(), acc[c]);
                }
            }
        } else {
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = ds4_mxfp4::e8m0_to_fp32_half(sc_row[b]);
                const uint8_t p = qs_row[(size_t) b * 16u + lane];
                const float w0 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (p & 0x0Fu)) * d;
                const float w1 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (p >> 4)) * d;
                const uint32_t k0 = b * 32u + lane;
                for (uint32_t c = 0; c < cnt; ++c) {
                    const float* ht = hid_in + (size_t) grp.task_idx[c] * F_exp + k0;
                    acc[c] = sycl::fma(w0, ht[0], acc[c]);
                    acc[c] = sycl::fma(w1, ht[16], acc[c]);
                }
            }
        }
        for (uint32_t c = 0; c < cnt; ++c) {
            const float sum = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
            if (lane == 0u) {
                task_out[(size_t) grp.task_idx[c] * D_lat + r] = sum * grp.weight[c];
            }
        }
    }
};

/// Pure-SYCL Xe2 XMX (joint_matrix DPAS 8x16x16 BF16->FP32) Grouped L1 MXFP4 Expert Up / Down Kernel.
/// Up (IsUp=true):  hid_out[csr_task] = clamped_sqrelu(X[csr_tok] @ W_up[slot]^T)
/// Down (IsUp=false): task_out[csr_task] = (hid_in[csr_task] @ W_down[slot]^T) * csr_w
template <bool IsUp>
struct M5L1XmxKernel {
    static constexpr uint32_t WM = 32u;
    static constexpr uint32_t WN = 128u;
    static constexpr uint32_t KC = 64u;
    static constexpr uint32_t LDK = KC + 8u;   // 72 bf16
    static constexpr uint32_t LDN = WN + 2u;   // 130 bf16 (260 B -> 0-way SLM bank conflict)
    static constexpr int TM = 8, TN = 16, TK = 16;
    static constexpr int NSG_M = 2, NSG_N = 4;
    static constexpr int SGM = 2, SGN = 2;     // MS=16, NS=32
    static constexpr uint32_t NSG = (uint32_t) (NSG_M * NSG_N);  // 8
    static constexpr uint32_t WG = NSG * 16u;                    // 128

    using bf16_t = sycl::ext::oneapi::bfloat16;

    const uint8_t* l1_pool;
    size_t slot_stride;
    size_t w_offset;              // 0 for Up, down_offset for Down
    const M5L1XmxTile* tiles;     // [n_tiles]
    const uint32_t* csr_src;      // csr_tok (Up) or csr_task (Down)
    const uint32_t* csr_task;     // destination task_idx
    const float* csr_w;           // router weight (Down only)
    const float* x_in;            // d_x_lat (Up) or d_hid (Down)
    float* y_out;                 // d_hid (Up) or d_task_out (Down)
    uint32_t n_tiles;
    uint32_t N_out;               // F_exp (Up) or D_lat (Down)
    uint32_t K_in;                // D_lat (Up) or F_exp (Down)
    float clamp_scale;
    sycl::local_accessor<bf16_t, 1> slm_x;   // [WM * LDK]
    sycl::local_accessor<bf16_t, 1> slm_w;   // [KC * LDN]
    sycl::local_accessor<float, 1> slm_out;  // [NSG * 128]

    void operator()(sycl::nd_item<1> it) const {
#if ARCHI_DEVICE_NOT_INTEL
        (void) it;
#else
        namespace mx = sycl::ext::oneapi::experimental::matrix;
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();

        const uint32_t nN = (N_out + WN - 1u) / WN;
        const uint32_t g = (uint32_t) it.get_group(0);
        const uint32_t ti = g / nN;
        if (ti >= n_tiles) return;
        const uint32_t tn = g % nN;
        const uint32_t bn = tn * WN;

        const M5L1XmxTile tile = tiles[ti];
        const uint32_t cnt = tile.count;
        const uint32_t beg = tile.beg;
        const uint32_t nb = K_in / ds4_mxfp4::kQkMxfp4;
        const uint8_t* w_base = l1_pool + (size_t) tile.l1_slot * slot_stride + w_offset;
        const uint8_t* w_qs_base = w_base;
        const uint8_t* w_sc_base = w_base + (size_t) N_out * nb * 16u;
        const float lut2 = ds4_fp4::e2m1_lut_lane(lane) * 2.0f;

        const uint32_t sg_m = sg_id / (uint32_t) NSG_N;
        const uint32_t sg_n = sg_id % (uint32_t) NSG_N;
        const uint32_t m_sg = sg_m * (uint32_t) (SGM * TM);
        const uint32_t n_sg = sg_n * (uint32_t) (SGN * TN);

        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> c[SGM][SGN];
        for (int i = 0; i < SGM; ++i)
            for (int j = 0; j < SGN; ++j)
                mx::joint_matrix_fill(sg, c[i][j], 0.0f);

        const auto p_slm_x = slm_x.template get_multi_ptr<sycl::access::decorated::no>();
        const auto p_slm_w = slm_w.template get_multi_ptr<sycl::access::decorated::no>();

        for (uint32_t k0 = 0u; k0 < K_in; k0 += KC) {
            // 1. Load & convert X[cnt rows, k0..k0+63] -> slm_x[m * LDK + k]
            const uint32_t k_off = k0 + lane * 4u;
            const bool k_vec_ok = (k_off + 3u < K_in);
            for (uint32_t m = sg_id; m < WM; m += NSG) {
                bf16_t* dst = &slm_x[(size_t) m * LDK + lane * 4u];
                if (m < cnt) {
                    const float* gx = x_in + (size_t) csr_src[beg + m] * K_in + k_off;
                    if (k_vec_ok) {
                        if ((((uintptr_t) gx) & 15u) == 0u) {
                            const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(gx);
                            dst[0] = detail_m5_wr::dev_f32_to_bf16(xv.x());
                            dst[1] = detail_m5_wr::dev_f32_to_bf16(xv.y());
                            dst[2] = detail_m5_wr::dev_f32_to_bf16(xv.z());
                            dst[3] = detail_m5_wr::dev_f32_to_bf16(xv.w());
                        } else {
                            dst[0] = detail_m5_wr::dev_f32_to_bf16(gx[0]);
                            dst[1] = detail_m5_wr::dev_f32_to_bf16(gx[1]);
                            dst[2] = detail_m5_wr::dev_f32_to_bf16(gx[2]);
                            dst[3] = detail_m5_wr::dev_f32_to_bf16(gx[3]);
                        }
                    } else {
                        for (uint32_t cc = 0u; cc < 4u; ++cc) {
                            dst[cc] = (k_off + cc < K_in) ? detail_m5_wr::dev_f32_to_bf16(gx[cc]) : sycl::bit_cast<bf16_t>((uint16_t) 0u);
                        }
                    }
                } else {
                    const bf16_t z = sycl::bit_cast<bf16_t>((uint16_t) 0u);
                    dst[0] = z; dst[1] = z; dst[2] = z; dst[3] = z;
                }
            }

            // 2. Dequantize SoA MXFP4 blocks (b0, b0+1) -> lossless BF16 transposed in slm_w[k * LDN + n]
            const uint32_t b0 = k0 >> 5;
            const bool vec32 = ((nb & 1u) == 0u) && (b0 + 1u < nb) && (((uintptr_t) w_qs_base & 1u) == 0u);
            for (uint32_t n = sg_id; n < WN; n += NSG) {
                const uint32_t gn = bn + n;
                const bool valid_n = (gn < N_out);
                const uint8_t* qs_row = valid_n ? (w_qs_base + (size_t) gn * nb * 16u) : nullptr;
                const uint8_t* sc_row = valid_n ? (w_sc_base + (size_t) gn * nb) : nullptr;
                if (vec32 && valid_n) {
                    const uint32_t db = lane >> 3;
                    const uint32_t q_in_blk = lane & 7u;
                    const uint16_t p2 = reinterpret_cast<const uint16_t*>(qs_row + (size_t) b0 * 16u)[lane];
                    const float d = ds4_mxfp4::e8m0_to_fp32_half(sc_row[b0 + db]);
                    const uint32_t p_lo = p2 & 0xFFu;
                    const uint32_t p_hi = p2 >> 8;
                    const uint32_t k0_lo = db * 32u + q_in_blk * 2u;
                    const uint32_t k0_hi = k0_lo + 16u;
                    slm_w[(size_t) (k0_lo + 0u) * LDN + n] = detail_m5_wr::dev_f32_to_bf16(
                        ds4_fp4::e2m1_decode_sg16(sg, lut2, p_lo & 0x0Fu) * d);
                    slm_w[(size_t) (k0_lo + 1u) * LDN + n] = detail_m5_wr::dev_f32_to_bf16(
                        ds4_fp4::e2m1_decode_sg16(sg, lut2, p_hi & 0x0Fu) * d);
                    slm_w[(size_t) (k0_hi + 0u) * LDN + n] = detail_m5_wr::dev_f32_to_bf16(
                        ds4_fp4::e2m1_decode_sg16(sg, lut2, p_lo >> 4) * d);
                    slm_w[(size_t) (k0_hi + 1u) * LDN + n] = detail_m5_wr::dev_f32_to_bf16(
                        ds4_fp4::e2m1_decode_sg16(sg, lut2, p_hi >> 4) * d);
                } else {
                    for (uint32_t db = 0u; db < 2u; ++db) {
                        const uint32_t b = b0 + db;
                        const uint32_t kbase = db * 32u;
                        if (valid_n && b < nb) {
                            const float d = ds4_mxfp4::e8m0_to_fp32_half(sc_row[b]);
                            const uint8_t p = qs_row[(size_t) b * 16u + lane];
                            const float w0 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (p & 0x0Fu)) * d;
                            const float w1 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (p >> 4)) * d;
                            slm_w[(size_t) (kbase + lane) * LDN + n] = detail_m5_wr::dev_f32_to_bf16(w0);
                            slm_w[(size_t) (kbase + lane + 16u) * LDN + n] = detail_m5_wr::dev_f32_to_bf16(w1);
                        } else {
                            const bf16_t z = sycl::bit_cast<bf16_t>((uint16_t) 0u);
                            slm_w[(size_t) (kbase + lane) * LDN + n] = z;
                            slm_w[(size_t) (kbase + lane + 16u) * LDN + n] = z;
                        }
                    }
                }
            }

            sycl::group_barrier(grp);

            // 3. Straight-line Xe2 XMX DPAS K-step (KC=64 -> 4 x 16)
            for (int kk = 0; kk < (int) KC; kk += TK) {
                mx::joint_matrix<sycl::sub_group, bf16_t, mx::use::a, TM, TK, mx::layout::row_major> a[SGM];
                mx::joint_matrix<sycl::sub_group, bf16_t, mx::use::b, TK, TN, mx::layout::row_major> b[SGN];
                for (int i = 0; i < SGM; ++i) {
                    const auto off_a = (std::ptrdiff_t) ((size_t) (m_sg + (uint32_t) i * (uint32_t) TM) * LDK + (size_t) kk);
                    mx::joint_matrix_load(sg, a[i], p_slm_x + off_a, LDK);
                }
                for (int j = 0; j < SGN; ++j) {
                    const auto off_b = (std::ptrdiff_t) ((size_t) kk * LDN + (size_t) (n_sg + (uint32_t) j * (uint32_t) TN));
                    mx::joint_matrix_load(sg, b[j], p_slm_w + off_b, LDN);
                }
                for (int i = 0; i < SGM; ++i)
                    for (int j = 0; j < SGN; ++j)
                        mx::joint_matrix_mad(sg, c[i][j], a[i], b[j], c[i][j]);
            }

            if (k0 + KC < K_in) sycl::group_barrier(grp);
        }

        // 4. Store with fused Clamped-SqReLU (Up) or router weight multiply (Down)
        const auto p_slm_out = slm_out.template get_multi_ptr<sycl::access::decorated::no>() + (std::ptrdiff_t) (sg_id * 128u);
        float* s_tile = &slm_out[sg_id * 128u];
        for (int j = 0; j < SGN; ++j) {
            const uint32_t gn = bn + n_sg + (uint32_t) j * (uint32_t) TN + lane;
            const bool valid_n = (gn < N_out);
            for (int i = 0; i < SGM; ++i) {
                mx::joint_matrix_store(sg, c[i][j], p_slm_out, 16, mx::layout::row_major);
                sycl::group_barrier(sg);
                if (valid_n) {
                    const uint32_t m0 = m_sg + (uint32_t) i * (uint32_t) TM;
                    for (uint32_t r = 0u; r < (uint32_t) TM; ++r) {
                        const uint32_t m = m0 + r;
                        if (m < cnt) {
                            const float raw = s_tile[r * 16u + lane];
                            float out_v = raw;
                            if constexpr (IsUp) {
                                float y = 0.0f;
                                if (raw > 0.0f) {
                                    const float cv = (clamp_scale > 0.0f) ? (clamp_scale * sycl::tanh(raw / clamp_scale)) : raw;
                                    y = (cv > 0.0f) ? (cv * cv) : 0.0f;
                                }
                                out_v = y;
                            } else {
                                out_v = raw * csr_w[beg + m];
                            }
                            y_out[(size_t) csr_task[beg + m] * N_out + gn] = out_v;
                        }
                    }
                }
                sycl::group_barrier(sg);
            }
        }
#endif
    }

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
};

}  // namespace detail_m5_moe

inline void launch_m5_router_topk_dispatch(
    sycl::queue& q,
    const float* d_logits, const float* d_bias, const int32_t* d_slot_table_layer,
    int32_t* d_out_ids, float* d_out_weights, M5L1Task* d_out_l1_tasks,
    uint32_t T, uint32_t n_expert, uint32_t top_k,
    bool bias_on_logits, bool norm_weights, float routed_scale,
    bool renorm_hits = false) {
    if (T == 0u || n_expert == 0u || top_k == 0u) return;
    constexpr size_t wg = 256u;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_sel(sycl::range<1>(n_expert), h);
        sycl::local_accessor<float, 1> s_prob(sycl::range<1>(n_expert), h);
        sycl::local_accessor<float, 1> s_sg_val(sycl::range<1>(16u), h);
        sycl::local_accessor<int32_t, 1> s_sg_id(sycl::range<1>(16u), h);
        sycl::local_accessor<int32_t, 1> s_top_e(sycl::range<1>(top_k), h);
        sycl::local_accessor<float, 1> s_top_p(sycl::range<1>(top_k), h);
        h.parallel_for(sycl::nd_range<1>((size_t) T * wg, wg),
                       detail_m5_moe::M5RouterTopKDispatchKernel{
                           d_logits, d_bias, d_slot_table_layer, d_out_ids, d_out_weights, d_out_l1_tasks,
                           T, n_expert, top_k, bias_on_logits ? 1 : 0, norm_weights ? 1 : 0, routed_scale,
                           renorm_hits ? 1 : 0,
                           s_sel, s_prob, s_sg_val, s_sg_id, s_top_e, s_top_p});
    });
}

inline void launch_m5_l1_experts_fixed(
    sycl::queue& q,
    const uint8_t* l1_pool, size_t slot_stride,
    size_t /*up_row_bytes*/, size_t down_offset, size_t /*down_row_bytes*/,
    const M5L1Task* d_tasks, uint32_t T, uint32_t top_k,
    const float* d_x_lat, float* d_hid, float* d_task_out, float* d_out_lat,
    uint32_t D_lat, uint32_t F_exp, float clamp_scale = 16.0f) {
    if (T == 0u || top_k == 0u) return;
    const uint32_t n_tasks = T * top_k;
    constexpr size_t wg = 256u;
    const size_t n_sg_up = ((size_t) F_exp + 1u) / 2u;
    const size_t gs_up = (n_sg_up * 16u + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({(size_t) n_tasks, gs_up}, {1u, wg}),
                       detail_m5_moe::M5L1UpActKernel{
                           l1_pool, slot_stride, d_tasks, d_x_lat, d_hid,
                           n_tasks, D_lat, F_exp, clamp_scale});
    });
    const size_t n_sg_dn = ((size_t) D_lat + 1u) / 2u;
    const size_t gs_dn = (n_sg_dn * 16u + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({(size_t) n_tasks, gs_dn}, {1u, wg}),
                       detail_m5_moe::M5L1DownKernel{
                           l1_pool, slot_stride, down_offset, d_tasks, d_hid, d_task_out,
                           n_tasks, D_lat, F_exp});
    });
    const size_t gs_red = ((size_t) T * D_lat + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs_red, wg),
                       detail_m5_moe::M5L1ReduceFixedKernel{d_tasks, d_task_out, d_out_lat, T, top_k, D_lat});
    });
}

inline void launch_m5_l1_experts_grouped(
    sycl::queue& q,
    const uint8_t* l1_pool, size_t slot_stride,
    size_t /*up_row_bytes*/, size_t down_offset, size_t /*down_row_bytes*/,
    const M5L1Group* d_groups, uint32_t n_groups,
    const M5L1Task* d_tasks_fixed, uint32_t T, uint32_t top_k,
    const float* d_x_lat, float* d_hid, float* d_task_out, float* d_out_lat,
    uint32_t D_lat, uint32_t F_exp, float clamp_scale = 16.0f) {
    if (T == 0u || top_k == 0u) return;
    if (n_groups == 0u) {
        q.memset(d_out_lat, 0, (size_t) T * D_lat * sizeof(float));
        return;
    }
    constexpr size_t wg = 256u;
    const size_t gs_up = ((size_t) F_exp * 16u + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({(size_t) n_groups, gs_up}, {1u, wg}),
                       detail_m5_moe::M5L1UpGroupedKernel{
                           l1_pool, slot_stride, d_groups, d_x_lat, d_hid,
                           n_groups, D_lat, F_exp, clamp_scale});
    });
    const size_t gs_dn = ((size_t) D_lat * 16u + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({(size_t) n_groups, gs_dn}, {1u, wg}),
                       detail_m5_moe::M5L1DownGroupedKernel{
                           l1_pool, slot_stride, down_offset, d_groups, d_hid, d_task_out,
                           n_groups, D_lat, F_exp});
    });
    const size_t gs_red = ((size_t) T * D_lat + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs_red, wg),
                       detail_m5_moe::M5L1ReduceFixedKernel{d_tasks_fixed, d_task_out, d_out_lat, T, top_k, D_lat});
    });
}

inline void launch_m5_l1_experts_grouped_xmx(
    sycl::queue& q,
    const uint8_t* l1_pool, size_t slot_stride,
    size_t up_row_bytes, size_t down_offset, size_t down_row_bytes,
    const M5L1XmxTile* d_xmx_tiles, uint32_t n_xmx_tiles,
    const uint32_t* d_csr_tok, const uint32_t* d_csr_task, const float* d_csr_w,
    const M5L1Group* d_small_groups, uint32_t n_small_groups,
    const M5L1Task* d_tasks_fixed, uint32_t T, uint32_t top_k,
    const float* d_x_lat, float* d_hid, float* d_task_out, float* d_out_lat,
    uint32_t D_lat, uint32_t F_exp, float clamp_scale = 16.0f) {
    if (T == 0u || top_k == 0u) return;
    if (n_xmx_tiles == 0u && n_small_groups == 0u) {
        q.memset(d_out_lat, 0, (size_t) T * D_lat * sizeof(float));
        return;
    }
    const bool can_xmx = (n_xmx_tiles > 0u) && ((D_lat & 31u) == 0u) && ((F_exp & 31u) == 0u) &&
                         detail_m5_wr::m5_device_supports_bf16_xmx_cached(q.get_device());
    if (!can_xmx) {
        // Fallback: if caller passed small groups only, or XMX unavailable (caller keeps groups in d_small_groups)
        launch_m5_l1_experts_grouped(q, l1_pool, slot_stride, up_row_bytes, down_offset, down_row_bytes,
                                     d_small_groups, n_small_groups, d_tasks_fixed, T, top_k,
                                     d_x_lat, d_hid, d_task_out, d_out_lat, D_lat, F_exp, clamp_scale);
        return;
    }

    // 1. Run XMX Grouped Up & Down for tiles with count >= 8
    {
        using UpKn = detail_m5_moe::M5L1XmxKernel<true>;
        const size_t nN_up = ((size_t) F_exp + UpKn::WN - 1u) / UpKn::WN;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<UpKn::bf16_t, 1> slm_x(sycl::range<1>((size_t) UpKn::WM * UpKn::LDK), h);
            sycl::local_accessor<UpKn::bf16_t, 1> slm_w(sycl::range<1>((size_t) UpKn::KC * UpKn::LDN), h);
            sycl::local_accessor<float, 1> slm_out(sycl::range<1>((size_t) UpKn::NSG * 128u), h);
            h.parallel_for(sycl::nd_range<1>((size_t) n_xmx_tiles * nN_up * UpKn::WG, UpKn::WG),
                           UpKn{l1_pool, slot_stride, 0u, d_xmx_tiles, d_csr_tok, d_csr_task, d_csr_w,
                                d_x_lat, d_hid, n_xmx_tiles, F_exp, D_lat, clamp_scale, slm_x, slm_w, slm_out});
        });

        using DnKn = detail_m5_moe::M5L1XmxKernel<false>;
        const size_t nN_dn = ((size_t) D_lat + DnKn::WN - 1u) / DnKn::WN;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<DnKn::bf16_t, 1> slm_x(sycl::range<1>((size_t) DnKn::WM * DnKn::LDK), h);
            sycl::local_accessor<DnKn::bf16_t, 1> slm_w(sycl::range<1>((size_t) DnKn::KC * DnKn::LDN), h);
            sycl::local_accessor<float, 1> slm_out(sycl::range<1>((size_t) DnKn::NSG * 128u), h);
            h.parallel_for(sycl::nd_range<1>((size_t) n_xmx_tiles * nN_dn * DnKn::WG, DnKn::WG),
                           DnKn{l1_pool, slot_stride, down_offset, d_xmx_tiles, d_csr_task, d_csr_task, d_csr_w,
                                d_hid, d_task_out, n_xmx_tiles, D_lat, F_exp, clamp_scale, slm_x, slm_w, slm_out});
        });
    }

    // 2. Run SIMT Grouped Up & Down for tail small buckets (< 4 tokens)
    constexpr size_t wg = 256u;
    if (n_small_groups > 0u) {
        const size_t gs_up = ((size_t) F_exp * 16u + wg - 1u) / wg * wg;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<2>({(size_t) n_small_groups, gs_up}, {1u, wg}),
                           detail_m5_moe::M5L1UpGroupedKernel{
                               l1_pool, slot_stride, d_small_groups, d_x_lat, d_hid,
                               n_small_groups, D_lat, F_exp, clamp_scale});
        });
        const size_t gs_dn = ((size_t) D_lat * 16u + wg - 1u) / wg * wg;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<2>({(size_t) n_small_groups, gs_dn}, {1u, wg}),
                           detail_m5_moe::M5L1DownGroupedKernel{
                               l1_pool, slot_stride, down_offset, d_small_groups, d_hid, d_task_out,
                               n_small_groups, D_lat, F_exp});
        });
    }

    // 3. Single unified reduction across all [T, top_k] tasks
    const size_t gs_red = ((size_t) T * D_lat + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs_red, wg),
                       detail_m5_moe::M5L1ReduceFixedKernel{d_tasks_fixed, d_task_out, d_out_lat, T, top_k, D_lat});
    });
}

inline void launch_m5_l1_experts(sycl::queue& q,
                                 const uint8_t* l1_pool, size_t slot_stride,
                                 size_t /*up_row_bytes*/, size_t down_offset, size_t /*down_row_bytes*/,
                                 const M5L1Task* d_tasks, uint32_t n_tasks,
                                 const uint32_t* d_tok_beg, const uint32_t* d_tok_end,
                                 const float* d_x_lat, float* d_hid, float* d_task_out, float* d_out_lat,
                                 uint32_t T, uint32_t D_lat, uint32_t F_exp, float clamp_scale = 16.0f) {
    if (n_tasks == 0u || T == 0u) return;
    constexpr size_t wg = 256u;
    const size_t n_sg_up = ((size_t) F_exp + 1u) / 2u;
    const size_t gs_up = (n_sg_up * 16u + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({(size_t) n_tasks, gs_up}, {1u, wg}),
                       detail_m5_moe::M5L1UpActKernel{
                           l1_pool, slot_stride, d_tasks, d_x_lat, d_hid,
                           n_tasks, D_lat, F_exp, clamp_scale});
    });
    const size_t n_sg_dn = ((size_t) D_lat + 1u) / 2u;
    const size_t gs_dn = (n_sg_dn * 16u + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({(size_t) n_tasks, gs_dn}, {1u, wg}),
                       detail_m5_moe::M5L1DownKernel{
                           l1_pool, slot_stride, down_offset, d_tasks, d_hid, d_task_out,
                           n_tasks, D_lat, F_exp});
    });
    const size_t gs_red = ((size_t) T * D_lat + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs_red, wg),
                       detail_m5_moe::M5L1ReduceKernel{d_tasks, d_task_out, d_tok_beg, d_tok_end, d_out_lat, T, D_lat});
    });
}

namespace detail_m5_moe {

/// T==1 Graph-invariant Router Top-K + Doorbell writer.
/// Writes `slot->all_ids`, compressed `slot->cold_ids/cold_w/n_cold`, `*d_layer_n_cold`,
/// copies `d_lat_in -> slot->lat_in` ONLY when `n_cold > 0`, and rings `slot->route_seq = *d_step_seq`.
struct M5RouterTopKDoorbellT1Kernel {
    const float* logits;         // [n_expert]
    const float* bias;           // [n_expert] or nullptr
    const int32_t* slot_table;   // [n_expert]: >= 0 L1 slot, -1 cold
    const float* d_lat_in;       // [D_lat]
    M5L1Task* out_l1_tasks;      // [top_k]
    M5DecodeSyncSlot* slot;      // Pinned Host USM
    uint32_t* d_layer_n_cold;    // Device scalar [1] for WaitAndAdd zero-sync fast path
    const uint32_t* d_step_seq;  // Device scalar [1]
    uint32_t n_expert;
    uint32_t top_k;
    uint32_t D_lat;
    int32_t bias_on_logits;
    int32_t norm_weights;
    float routed_scale;
    sycl::local_accessor<float, 1> s_sel;     // [n_expert]
    sycl::local_accessor<float, 1> s_prob;    // [n_expert]
    sycl::local_accessor<float, 1> s_sg_val;  // [16]
    sycl::local_accessor<int32_t, 1> s_sg_id; // [16]
    sycl::local_accessor<int32_t, 1> s_top_e; // [top_k]
    sycl::local_accessor<float, 1> s_top_p;   // [top_k]
    sycl::local_accessor<uint32_t, 1> s_nc;   // [1]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);  // 256
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t nsg = lsz / 16u;

        for (uint32_t e = lid; e < n_expert; e += lsz) {
            const float x = logits[e];
            const float p = 1.0f / (1.0f + sycl::exp(-x));
            const float b = (bias != nullptr) ? bias[e] : 0.0f;
            s_prob[e] = p;
            s_sel[e] = bias_on_logits ? (x + b) : (p + b);
        }
        sycl::group_barrier(grp);

        for (uint32_t k = 0u; k < top_k; ++k) {
            float best_v = -3.402823466e+38f;
            int32_t best_e = 0x7FFFFFFF;
            for (uint32_t e = lid; e < n_expert; e += lsz) {
                const float v = s_sel[e];
                if (v > best_v || (v == best_v && (int32_t) e < best_e)) {
                    best_v = v;
                    best_e = (int32_t) e;
                }
            }
            for (uint32_t off = 8u; off > 0u; off >>= 1) {
                const float ov = sycl::shift_group_left(sg, best_v, off);
                const int32_t oe = sycl::shift_group_left(sg, best_e, off);
                if (ov > best_v || (ov == best_v && oe < best_e)) {
                    best_v = ov;
                    best_e = oe;
                }
            }
            if (lane == 0u) {
                s_sg_val[sg_id] = best_v;
                s_sg_id[sg_id] = best_e;
            }
            sycl::group_barrier(grp);
            if (lid == 0u) {
                float gv = s_sg_val[0];
                int32_t ge = s_sg_id[0];
                for (uint32_t s = 1u; s < nsg; ++s) {
                    const float sv = s_sg_val[s];
                    const int32_t se = s_sg_id[s];
                    if (sv > gv || (sv == gv && se < ge)) {
                        gv = sv;
                        ge = se;
                    }
                }
                s_top_e[k] = ge;
                s_top_p[k] = (ge >= 0 && (uint32_t) ge < n_expert) ? s_prob[(uint32_t) ge] : 0.0f;
                if (ge >= 0 && (uint32_t) ge < n_expert) {
                    s_sel[(uint32_t) ge] = -3.402823466e+38f;
                }
            }
            sycl::group_barrier(grp);
        }

        if (lid == 0u) {
            float wsum = 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) wsum += s_top_p[k];
            const float inv = (norm_weights && wsum > 1e-20f) ? (routed_scale / wsum) : routed_scale;
            uint32_t nc = 0u;
            for (uint32_t k = 0u; k < top_k; ++k) {
                const int32_t eid = s_top_e[k];
                const float w = s_top_p[k] * inv;
                const int32_t lslot = (slot_table != nullptr && eid >= 0 && (uint32_t) eid < n_expert)
                                          ? slot_table[(uint32_t) eid]
                                          : -1;
                out_l1_tasks[k] = M5L1Task{0u, (lslot >= 0) ? (uint32_t) lslot : kM5ColdSlotSentinel, w};
                if (k < kM5MaxDoorbellTopK) {
                    slot->all_ids[k] = eid;
                    if (lslot < 0 && eid >= 0) {
                        slot->cold_ids[nc] = eid;
                        slot->cold_w[nc] = w;
                        ++nc;
                    }
                }
            }
            slot->n_cold = nc;
            *d_layer_n_cold = nc;
            s_nc[0] = nc;
        }
        sycl::group_barrier(grp);

        if (s_nc[0] > 0u) {
            for (uint32_t d = lid; d < D_lat; d += lsz) {
                slot->lat_in[d] = d_lat_in[d];
            }
            sycl::group_barrier(grp);
        }

        if (lid == 0u) {
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
            *reinterpret_cast<volatile uint32_t*>(&slot->route_seq) = *d_step_seq;
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
        }
    }
};

/// T==1 Graph-invariant Wait-and-Add Cold MoE output kernel.
/// Zero-sync fast path: if `*d_layer_n_cold == 0u`, exits immediately without touching Pinned Host USM!
struct M5WaitAndAddColdT1Kernel {
    const M5DecodeSyncSlot* slot;
    const uint32_t* d_layer_n_cold;
    const uint32_t* d_step_seq;
    float* d_lat_out;
    uint32_t D_lat;

    void operator()(sycl::nd_item<1> it) const {
        if (*d_layer_n_cold == 0u) return;
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);  // 256
        if (lid == 0u) {
            const uint32_t target = *d_step_seq;
            for (uint32_t iter = 0u; iter < (1u << 28); ++iter) {
                const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(&slot->done_seq);
                sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                if (v >= target) break;
            }
        }
        sycl::group_barrier(it.get_group());
        for (uint32_t d = lid; d < D_lat; d += lsz) {
            d_lat_out[d] += slot->lat_cold[d];
        }
    }
};

/// Multi-Width (W in [2..kM5VerifyGraphMaxW]) Graph-invariant Router Top-K + Doorbell writer.
/// Single WG (256 threads) processes tokens t=0..W-1 deterministically with zero inter-WG races,
/// fills `out_l1_tasks[W * top_k]`, packs all cold tasks + `lat_in[W, D_lat]` into `slot`,
/// and rings `slot->route_seq = *d_step_seq` once per MoE layer.
struct M5RouterTopKDoorbellMultiKernel {
    const float* logits;         // [W, n_expert]
    const float* bias;           // [n_expert]
    const int32_t* slot_table;   // [n_expert]: >= 0 L1 slot, -1 cold
    const float* d_lat_in;       // [W, D_lat]
    M5L1Task* out_l1_tasks;      // [W * top_k]
    M5L1SharedGroup* out_l1_shared;  // Optional [W * top_k] unique-slot shared groups (nullptr => skip)
    M5VerifySyncSlot* slot;      // Pinned Host USM
    uint32_t* d_layer_n_cold;    // Device USM [1]
    const uint32_t* d_step_seq;  // Device USM [1]
    uint32_t W;
    uint32_t n_expert;
    uint32_t top_k;
    uint32_t D_lat;
    int32_t bias_on_logits;
    int32_t norm_weights;
    float routed_scale;
    sycl::local_accessor<float, 1> s_sel;     // [n_expert]
    sycl::local_accessor<float, 1> s_prob;    // [n_expert]
    sycl::local_accessor<float, 1> s_sg_val;  // [16]
    sycl::local_accessor<int32_t, 1> s_sg_id; // [16]
    sycl::local_accessor<int32_t, 1> s_top_e; // [top_k]
    sycl::local_accessor<float, 1> s_top_p;   // [top_k]
    sycl::local_accessor<uint32_t, 1> s_nc;   // [1]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);  // 256
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t nsg = lsz / 16u;

        if (lid == 0u) s_nc[0] = 0u;
        sycl::group_barrier(grp);

        for (uint32_t t = 0u; t < W; ++t) {
            const float* lt = logits + (size_t) t * n_expert;
            for (uint32_t e = lid; e < n_expert; e += lsz) {
                const float x = lt[e];
                const float b = (bias != nullptr) ? bias[e] : 0.0f;
                const float p = 1.0f / (1.0f + sycl::exp(-x));
                s_prob[e] = p;
                s_sel[e] = bias_on_logits ? (x + b) : (p + b);
            }
            sycl::group_barrier(grp);

            for (uint32_t k = 0; k < top_k; ++k) {
                float best_v = -3.402823466e+38f;
                int32_t best_e = 0x7FFFFFFF;
                for (uint32_t e = lid; e < n_expert; e += lsz) {
                    const float v = s_sel[e];
                    if (v > best_v || (v == best_v && (int32_t) e < best_e)) {
                        best_v = v;
                        best_e = (int32_t) e;
                    }
                }
                for (uint32_t off = 8u; off > 0u; off >>= 1) {
                    const float ov = sycl::shift_group_left(sg, best_v, off);
                    const int32_t oe = sycl::shift_group_left(sg, best_e, off);
                    if (ov > best_v || (ov == best_v && oe < best_e)) {
                        best_v = ov;
                        best_e = oe;
                    }
                }
                if (lane == 0u) {
                    s_sg_val[sg_id] = best_v;
                    s_sg_id[sg_id] = best_e;
                }
                sycl::group_barrier(grp);
                if (lid == 0u) {
                    float gv = s_sg_val[0];
                    int32_t ge = s_sg_id[0];
                    for (uint32_t s = 1u; s < nsg; ++s) {
                        const float sv = s_sg_val[s];
                        const int32_t se = s_sg_id[s];
                        if (sv > gv || (sv == gv && se < ge)) {
                            gv = sv;
                            ge = se;
                        }
                    }
                    s_top_e[k] = ge;
                    s_top_p[k] = (ge >= 0 && (uint32_t) ge < n_expert) ? s_prob[(uint32_t) ge] : 0.0f;
                    if (ge >= 0 && (uint32_t) ge < n_expert) {
                        s_sel[(uint32_t) ge] = -3.402823466e+38f;
                    }
                }
                sycl::group_barrier(grp);
            }

            if (lid == 0u) {
                float wsum = 0.0f;
                for (uint32_t k = 0; k < top_k; ++k) wsum += s_top_p[k];
                const float inv = (norm_weights && wsum > 1e-20f) ? (routed_scale / wsum) : routed_scale;
                uint32_t nc = s_nc[0];
                for (uint32_t k = 0; k < top_k; ++k) {
                    const int32_t eid = s_top_e[k];
                    const float w = s_top_p[k] * inv;
                    const size_t oi = (size_t) t * top_k + k;
                    if (oi < kM5VerifyMaxTasks) slot->all_ids[oi] = eid;
                    const int32_t l1s = (slot_table != nullptr && eid >= 0 && (uint32_t) eid < n_expert)
                                            ? slot_table[(uint32_t) eid]
                                            : -1;
                    if (l1s >= 0) {
                        out_l1_tasks[oi] = M5L1Task{t, (uint32_t) l1s, w};
                    } else {
                        out_l1_tasks[oi] = M5L1Task{t, kM5ColdSlotSentinel, w};
                        if (nc < kM5VerifyMaxTasks) {
                            slot->cold_tok[nc] = t;
                            slot->cold_ids[nc] = eid;
                            slot->cold_w[nc] = w;
                            ++nc;
                        }
                    }
                }
                s_nc[0] = nc;
            }
            sycl::group_barrier(grp);
        }

        if (lid == 0u) {
            slot->n_cold = s_nc[0];
            *d_layer_n_cold = s_nc[0];
            // Build unique-L1-slot shared groups on GPU (< 1 us for W*top_k <= 50) so Up+Down read each L1 expert ONCE!
            if (out_l1_shared != nullptr) {
                const uint32_t tot_tasks = W * top_k;
                uint32_t n_grp = 0u;
                for (uint32_t oi = 0u; oi < tot_tasks; ++oi) {
                    const M5L1Task tk = out_l1_tasks[oi];
                    if (tk.l1_slot == kM5ColdSlotSentinel) continue;
                    uint32_t found = n_grp;
                    for (uint32_t g = 0u; g < n_grp; ++g) {
                        if (out_l1_shared[g].l1_slot == tk.l1_slot) {
                            found = g;
                            break;
                        }
                    }
                    if (found == n_grp) {
                        out_l1_shared[n_grp].l1_slot = tk.l1_slot;
                        out_l1_shared[n_grp].count = 1u;
                        out_l1_shared[n_grp].tok_idx[0] = tk.tok_idx;
                        out_l1_shared[n_grp].task_idx[0] = oi;
                        out_l1_shared[n_grp].weight[0] = tk.weight;
                        ++n_grp;
                    } else {
                        const uint32_t m = out_l1_shared[found].count;
                        if (m < kM5VerifyGraphMaxW) {
                            out_l1_shared[found].tok_idx[m] = tk.tok_idx;
                            out_l1_shared[found].task_idx[m] = oi;
                            out_l1_shared[found].weight[m] = tk.weight;
                            out_l1_shared[found].count = m + 1u;
                        }
                    }
                }
                for (uint32_t g = n_grp; g < tot_tasks; ++g) {
                    out_l1_shared[g].l1_slot = kM5ColdSlotSentinel;
                    out_l1_shared[g].count = 0u;
                }
            }
        }
        sycl::group_barrier(grp);

        if (s_nc[0] > 0u) {
            const uint32_t tot_lat = W * D_lat;
            for (uint32_t d = lid; d < tot_lat; d += lsz) {
                slot->lat_in[d] = d_lat_in[d];
            }
            sycl::group_barrier(grp);
        }

        if (lid == 0u) {
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
            *reinterpret_cast<volatile uint32_t*>(&slot->route_seq) = *d_step_seq;
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
        }
    }
};

/// Multi-Width Graph-invariant Wait-and-Add Cold MoE output kernel.
struct M5WaitAndAddColdMultiKernel {
    const M5VerifySyncSlot* slot;
    const uint32_t* d_layer_n_cold;
    const uint32_t* d_step_seq;
    float* d_lat_out;
    uint32_t total_elems;  // W * D_lat

    void operator()(sycl::nd_item<1> it) const {
        if (*d_layer_n_cold == 0u) return;
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);
        if (lid == 0u) {
            const uint32_t target = *d_step_seq;
            for (uint32_t iter = 0u; iter < (1u << 28); ++iter) {
                const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(&slot->done_seq);
                sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                if (v >= target) break;
            }
        }
        sycl::group_barrier(it.get_group());
        for (uint32_t i = lid; i < total_elems; i += lsz) {
            d_lat_out[i] += slot->lat_cold[i];
        }
    }
};

/// Unique-L1-slot shared GPU MXFP4 Up + Tanh-Clamped Squared-ReLU for Verify Graph (W in [2..5]).
/// Reads each resident L1 expert weight ONCE from VRAM and decodes e2m1 ONCE across all `count` (1..5) tokens!
struct M5L1UpActSharedKernel {
    const uint8_t* l1_pool;
    size_t slot_stride;
    const M5L1SharedGroup* groups;  // [max_groups]
    const float* x_lat;             // [W, D_lat]
    float* hid_out;                 // [max_groups, F_exp] indexed by group.task_idx[m]
    uint32_t max_groups;
    uint32_t D_lat;
    uint32_t F_exp;
    float clamp_scale;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<2> it) const {
        const uint32_t gi = (uint32_t) it.get_global_id(0);
        if (gi >= max_groups) return;
        const M5L1SharedGroup grp = groups[gi];
        if (grp.l1_slot == kM5ColdSlotSentinel || grp.count == 0u) return;
        const uint32_t r0 = (uint32_t) (it.get_global_id(1) / 16u) * 2u;
        if (r0 >= F_exp) return;

        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t cnt = (grp.count <= kM5VerifyGraphMaxW) ? grp.count : kM5VerifyGraphMaxW;
        const uint32_t nb = D_lat / ds4_mxfp4::kQkMxfp4;
        const uint8_t* w_up = l1_pool + (size_t) grp.l1_slot * slot_stride;
        const uint8_t* sc_base = w_up + (size_t) F_exp * nb * 16u;
        const float lut2 = ds4_fp4::e2m1_lut_lane(lane) * 2.0f;
        const bool two_rows = (r0 + 1u < F_exp);

        float acc0[kM5VerifyGraphMaxW];
        float acc1[kM5VerifyGraphMaxW];
        for (uint32_t m = 0u; m < kM5VerifyGraphMaxW; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

        if ((nb & 3u) == 0u && two_rows && (((uintptr_t) x_lat & 15u) == 0u) && (((uintptr_t) w_up & 3u) == 0u)) {
            const uint32_t* qs0_u32 = reinterpret_cast<const uint32_t*>(w_up + (size_t) r0 * nb * 16u);
            const uint32_t* qs1_u32 = reinterpret_cast<const uint32_t*>(w_up + (size_t) (r0 + 1u) * nb * 16u);
            const uint32_t* sc0_u32 = reinterpret_cast<const uint32_t*>(sc_base + (size_t) r0 * nb);
            const uint32_t* sc1_u32 = reinterpret_cast<const uint32_t*>(sc_base + (size_t) (r0 + 1u) * nb);
            const uint32_t blk_in_4 = lane >> 2;
            const uint32_t q_in_blk = lane & 3u;

            for (uint32_t b0 = 0u; b0 < nb; b0 += 4u) {
                const uint32_t b = b0 + blk_in_4;
                const uint32_t qidx = (b0 << 2) + lane;
                const uint32_t sc4_0 = sc0_u32[b0 >> 2];
                const uint32_t sc4_1 = sc1_u32[b0 >> 2];
                const float d0 = ds4_mxfp4::e8m0_to_fp32_half((sc4_0 >> (blk_in_4 * 8u)) & 0xFFu);
                const float d1 = ds4_mxfp4::e8m0_to_fp32_half((sc4_1 >> (blk_in_4 * 8u)) & 0xFFu);
                const uint32_t q0 = qs0_u32[qidx];
                const uint32_t q1 = qs1_u32[qidx];

                // Decode 8 MXFP4 nibbles ONCE per row and reuse across all `cnt` tokens sharing this expert!
                const float w0_l0 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (q0) & 0x0Fu);
                const float w0_l1 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (q0 >> 8) & 0x0Fu);
                const float w0_l2 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (q0 >> 16) & 0x0Fu);
                const float w0_l3 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (q0 >> 24) & 0x0Fu);
                const float w0_h0 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (q0 >> 4) & 0x0Fu);
                const float w0_h1 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (q0 >> 12) & 0x0Fu);
                const float w0_h2 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (q0 >> 20) & 0x0Fu);
                const float w0_h3 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (q0 >> 28) & 0x0Fu);

                const float w1_l0 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (q1) & 0x0Fu);
                const float w1_l1 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (q1 >> 8) & 0x0Fu);
                const float w1_l2 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (q1 >> 16) & 0x0Fu);
                const float w1_l3 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (q1 >> 24) & 0x0Fu);
                const float w1_h0 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (q1 >> 4) & 0x0Fu);
                const float w1_h1 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (q1 >> 12) & 0x0Fu);
                const float w1_h2 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (q1 >> 20) & 0x0Fu);
                const float w1_h3 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (q1 >> 28) & 0x0Fu);

                const uint32_t xoff_lo = b * 8u + q_in_blk;
                const uint32_t xoff_hi = xoff_lo + 4u;
                for (uint32_t m = 0u; m < cnt; ++m) {
                    const sycl::float4* x4 = reinterpret_cast<const sycl::float4*>(x_lat + (size_t) grp.tok_idx[m] * D_lat);
                    const sycl::float4 xlo = x4[xoff_lo];
                    const sycl::float4 xhi = x4[xoff_hi];
                    float b0_acc = 0.0f;
                    b0_acc = sycl::fma(w0_l0, xlo.x(), b0_acc);
                    b0_acc = sycl::fma(w0_l1, xlo.y(), b0_acc);
                    b0_acc = sycl::fma(w0_l2, xlo.z(), b0_acc);
                    b0_acc = sycl::fma(w0_l3, xlo.w(), b0_acc);
                    b0_acc = sycl::fma(w0_h0, xhi.x(), b0_acc);
                    b0_acc = sycl::fma(w0_h1, xhi.y(), b0_acc);
                    b0_acc = sycl::fma(w0_h2, xhi.z(), b0_acc);
                    b0_acc = sycl::fma(w0_h3, xhi.w(), b0_acc);
                    acc0[m] = sycl::fma(b0_acc, d0, acc0[m]);

                    float b1_acc = 0.0f;
                    b1_acc = sycl::fma(w1_l0, xlo.x(), b1_acc);
                    b1_acc = sycl::fma(w1_l1, xlo.y(), b1_acc);
                    b1_acc = sycl::fma(w1_l2, xlo.z(), b1_acc);
                    b1_acc = sycl::fma(w1_l3, xlo.w(), b1_acc);
                    b1_acc = sycl::fma(w1_h0, xhi.x(), b1_acc);
                    b1_acc = sycl::fma(w1_h1, xhi.y(), b1_acc);
                    b1_acc = sycl::fma(w1_h2, xhi.z(), b1_acc);
                    b1_acc = sycl::fma(w1_h3, xhi.w(), b1_acc);
                    acc1[m] = sycl::fma(b1_acc, d1, acc1[m]);
                }
            }
        } else {
            const uint8_t* qs_r0 = w_up + (size_t) r0 * nb * 16u;
            const uint8_t* sc_r0 = sc_base + (size_t) r0 * nb;
            const uint8_t* qs_r1 = two_rows ? (w_up + (size_t) (r0 + 1u) * nb * 16u) : nullptr;
            const uint8_t* sc_r1 = two_rows ? (sc_base + (size_t) (r0 + 1u) * nb) : nullptr;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint32_t k0 = b * 32u + lane;
                const float d0 = ds4_mxfp4::e8m0_to_fp32_half(sc_r0[b]);
                const uint8_t p0 = qs_r0[(size_t) b * 16u + lane];
                const float w0a = ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (p0 & 0x0Fu)) * d0;
                const float w0b = ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (p0 >> 4)) * d0;
                float w1a = 0.0f, w1b = 0.0f;
                if (two_rows) {
                    const float d1 = ds4_mxfp4::e8m0_to_fp32_half(sc_r1[b]);
                    const uint8_t p1 = qs_r1[(size_t) b * 16u + lane];
                    w1a = ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (p1 & 0x0Fu)) * d1;
                    w1b = ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (p1 >> 4)) * d1;
                }
                for (uint32_t m = 0u; m < cnt; ++m) {
                    const float* xt = x_lat + (size_t) grp.tok_idx[m] * D_lat;
                    const float x0 = xt[k0];
                    const float x1 = xt[k0 + 16u];
                    acc0[m] = sycl::fma(w0a, x0, acc0[m]);
                    acc0[m] = sycl::fma(w0b, x1, acc0[m]);
                    if (two_rows) {
                        acc1[m] = sycl::fma(w1a, x0, acc1[m]);
                        acc1[m] = sycl::fma(w1b, x1, acc1[m]);
                    }
                }
            }
        }
        auto emit_up = [&](uint32_t ti, uint32_t r, float acc) {
            const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0u) {
                float y = 0.0f;
                if (sum > 0.0f) {
                    const float c = (clamp_scale > 0.0f) ? (clamp_scale * sycl::tanh(sum / clamp_scale)) : sum;
                    y = (c > 0.0f) ? (c * c) : 0.0f;
                }
                hid_out[(size_t) ti * F_exp + r] = y;
            }
        };
        for (uint32_t m = 0u; m < cnt; ++m) {
            const uint32_t ti = grp.task_idx[m];
            emit_up(ti, r0, acc0[m]);
            if (two_rows) emit_up(ti, r0 + 1u, acc1[m]);
        }
    }
};

/// Unique-L1-slot shared GPU MXFP4 Down projection for Verify Graph (W in [2..5]).
/// Writes into exact original `task_out[group.task_idx[m], D_lat]` so `M5L1ReduceFixedKernel` stays 0-ULP identical!
struct M5L1DownSharedKernel {
    const uint8_t* l1_pool;
    size_t slot_stride;
    size_t down_offset;
    const M5L1SharedGroup* groups;  // [max_groups]
    const float* hid_in;            // [max_groups, F_exp]
    float* task_out;                // [max_groups, D_lat]
    uint32_t max_groups;
    uint32_t D_lat;
    uint32_t F_exp;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<2> it) const {
        const uint32_t gi = (uint32_t) it.get_global_id(0);
        if (gi >= max_groups) return;
        const M5L1SharedGroup grp = groups[gi];
        if (grp.l1_slot == kM5ColdSlotSentinel || grp.count == 0u) return;
        const uint32_t r0 = (uint32_t) (it.get_global_id(1) / 16u) * 2u;
        if (r0 >= D_lat) return;

        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t) sg.get_local_linear_id();
        const uint32_t cnt = (grp.count <= kM5VerifyGraphMaxW) ? grp.count : kM5VerifyGraphMaxW;
        const uint32_t nb = F_exp / ds4_mxfp4::kQkMxfp4;
        const uint8_t* w_dn = l1_pool + (size_t) grp.l1_slot * slot_stride + down_offset;
        const uint8_t* sc_base = w_dn + (size_t) D_lat * nb * 16u;
        const float lut2 = ds4_fp4::e2m1_lut_lane(lane) * 2.0f;
        const bool two_rows = (r0 + 1u < D_lat);

        float acc0[kM5VerifyGraphMaxW];
        float acc1[kM5VerifyGraphMaxW];
        for (uint32_t m = 0u; m < kM5VerifyGraphMaxW; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

        if ((nb & 3u) == 0u && two_rows && (((uintptr_t) hid_in & 15u) == 0u) && (((uintptr_t) w_dn & 3u) == 0u)) {
            const uint32_t* qs0_u32 = reinterpret_cast<const uint32_t*>(w_dn + (size_t) r0 * nb * 16u);
            const uint32_t* qs1_u32 = reinterpret_cast<const uint32_t*>(w_dn + (size_t) (r0 + 1u) * nb * 16u);
            const uint32_t* sc0_u32 = reinterpret_cast<const uint32_t*>(sc_base + (size_t) r0 * nb);
            const uint32_t* sc1_u32 = reinterpret_cast<const uint32_t*>(sc_base + (size_t) (r0 + 1u) * nb);
            const uint32_t blk_in_4 = lane >> 2;
            const uint32_t q_in_blk = lane & 3u;

            for (uint32_t b0 = 0u; b0 < nb; b0 += 4u) {
                const uint32_t b = b0 + blk_in_4;
                const uint32_t qidx = (b0 << 2) + lane;
                const uint32_t sc4_0 = sc0_u32[b0 >> 2];
                const uint32_t sc4_1 = sc1_u32[b0 >> 2];
                const float d0 = ds4_mxfp4::e8m0_to_fp32_half((sc4_0 >> (blk_in_4 * 8u)) & 0xFFu);
                const float d1 = ds4_mxfp4::e8m0_to_fp32_half((sc4_1 >> (blk_in_4 * 8u)) & 0xFFu);
                const uint32_t q0 = qs0_u32[qidx];
                const uint32_t q1 = qs1_u32[qidx];

                const float w0_l0 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (q0) & 0x0Fu);
                const float w0_l1 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (q0 >> 8) & 0x0Fu);
                const float w0_l2 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (q0 >> 16) & 0x0Fu);
                const float w0_l3 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (q0 >> 24) & 0x0Fu);
                const float w0_h0 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (q0 >> 4) & 0x0Fu);
                const float w0_h1 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (q0 >> 12) & 0x0Fu);
                const float w0_h2 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (q0 >> 20) & 0x0Fu);
                const float w0_h3 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (q0 >> 28) & 0x0Fu);

                const float w1_l0 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (q1) & 0x0Fu);
                const float w1_l1 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (q1 >> 8) & 0x0Fu);
                const float w1_l2 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (q1 >> 16) & 0x0Fu);
                const float w1_l3 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (q1 >> 24) & 0x0Fu);
                const float w1_h0 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (q1 >> 4) & 0x0Fu);
                const float w1_h1 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (q1 >> 12) & 0x0Fu);
                const float w1_h2 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (q1 >> 20) & 0x0Fu);
                const float w1_h3 = ds4_fp4::e2m1_decode_sg16(sg, lut2, (q1 >> 28) & 0x0Fu);

                const uint32_t xoff_lo = b * 8u + q_in_blk;
                const uint32_t xoff_hi = xoff_lo + 4u;
                for (uint32_t m = 0u; m < cnt; ++m) {
                    const sycl::float4* x4 = reinterpret_cast<const sycl::float4*>(hid_in + (size_t) grp.task_idx[m] * F_exp);
                    const sycl::float4 xlo = x4[xoff_lo];
                    const sycl::float4 xhi = x4[xoff_hi];
                    float b0_acc = 0.0f;
                    b0_acc = sycl::fma(w0_l0, xlo.x(), b0_acc);
                    b0_acc = sycl::fma(w0_l1, xlo.y(), b0_acc);
                    b0_acc = sycl::fma(w0_l2, xlo.z(), b0_acc);
                    b0_acc = sycl::fma(w0_l3, xlo.w(), b0_acc);
                    b0_acc = sycl::fma(w0_h0, xhi.x(), b0_acc);
                    b0_acc = sycl::fma(w0_h1, xhi.y(), b0_acc);
                    b0_acc = sycl::fma(w0_h2, xhi.z(), b0_acc);
                    b0_acc = sycl::fma(w0_h3, xhi.w(), b0_acc);
                    acc0[m] = sycl::fma(b0_acc, d0, acc0[m]);

                    float b1_acc = 0.0f;
                    b1_acc = sycl::fma(w1_l0, xlo.x(), b1_acc);
                    b1_acc = sycl::fma(w1_l1, xlo.y(), b1_acc);
                    b1_acc = sycl::fma(w1_l2, xlo.z(), b1_acc);
                    b1_acc = sycl::fma(w1_l3, xlo.w(), b1_acc);
                    b1_acc = sycl::fma(w1_h0, xhi.x(), b1_acc);
                    b1_acc = sycl::fma(w1_h1, xhi.y(), b1_acc);
                    b1_acc = sycl::fma(w1_h2, xhi.z(), b1_acc);
                    b1_acc = sycl::fma(w1_h3, xhi.w(), b1_acc);
                    acc1[m] = sycl::fma(b1_acc, d1, acc1[m]);
                }
            }
        } else {
            const uint8_t* qs_r0 = w_dn + (size_t) r0 * nb * 16u;
            const uint8_t* sc_r0 = sc_base + (size_t) r0 * nb;
            const uint8_t* qs_r1 = two_rows ? (w_dn + (size_t) (r0 + 1u) * nb * 16u) : nullptr;
            const uint8_t* sc_r1 = two_rows ? (sc_base + (size_t) (r0 + 1u) * nb) : nullptr;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint32_t k0 = b * 32u + lane;
                const float d0 = ds4_mxfp4::e8m0_to_fp32_half(sc_r0[b]);
                const uint8_t p0 = qs_r0[(size_t) b * 16u + lane];
                const float w0a = ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (p0 & 0x0Fu)) * d0;
                const float w0b = ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (p0 >> 4)) * d0;
                float w1a = 0.0f, w1b = 0.0f;
                if (two_rows) {
                    const float d1 = ds4_mxfp4::e8m0_to_fp32_half(sc_r1[b]);
                    const uint8_t p1 = qs_r1[(size_t) b * 16u + lane];
                    w1a = ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (p1 & 0x0Fu)) * d1;
                    w1b = ds4_fp4::e2m1_decode_sg16(sg, lut2, (uint32_t) (p1 >> 4)) * d1;
                }
                for (uint32_t m = 0u; m < cnt; ++m) {
                    const float* ht = hid_in + (size_t) grp.task_idx[m] * F_exp;
                    const float x0 = ht[k0];
                    const float x1 = ht[k0 + 16u];
                    acc0[m] = sycl::fma(w0a, x0, acc0[m]);
                    acc0[m] = sycl::fma(w0b, x1, acc0[m]);
                    if (two_rows) {
                        acc1[m] = sycl::fma(w1a, x0, acc1[m]);
                        acc1[m] = sycl::fma(w1b, x1, acc1[m]);
                    }
                }
            }
        }
        for (uint32_t m = 0u; m < cnt; ++m) {
            const uint32_t ti = grp.task_idx[m];
            const float wt = grp.weight[m];
            const float sum0 = sycl::reduce_over_group(sg, acc0[m], sycl::plus<float>());
            if (lane == 0u) task_out[(size_t) ti * D_lat + r0] = sum0 * wt;
            if (two_rows) {
                const float sum1 = sycl::reduce_over_group(sg, acc1[m], sycl::plus<float>());
                if (lane == 0u) task_out[(size_t) ti * D_lat + r0 + 1u] = sum1 * wt;
            }
        }
    }
};

}  // namespace detail_m5_moe

inline void launch_m5_router_topk_doorbell_t1(
    sycl::queue& q,
    const float* d_logits, const float* d_bias, const int32_t* d_slot_table_layer,
    const float* d_lat_in, M5L1Task* d_out_l1_tasks,
    M5DecodeSyncSlot* h_pin_slot, uint32_t* d_layer_n_cold, const uint32_t* d_step_seq,
    uint32_t n_expert, uint32_t top_k, uint32_t D_lat,
    bool bias_on_logits, bool norm_weights, float routed_scale) {
    if (n_expert == 0u || top_k == 0u) return;
    constexpr size_t wg = 256u;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_sel(sycl::range<1>(n_expert), h);
        sycl::local_accessor<float, 1> s_prob(sycl::range<1>(n_expert), h);
        sycl::local_accessor<float, 1> s_sg_val(sycl::range<1>(16u), h);
        sycl::local_accessor<int32_t, 1> s_sg_id(sycl::range<1>(16u), h);
        sycl::local_accessor<int32_t, 1> s_top_e(sycl::range<1>(top_k), h);
        sycl::local_accessor<float, 1> s_top_p(sycl::range<1>(top_k), h);
        sycl::local_accessor<uint32_t, 1> s_nc(sycl::range<1>(1u), h);
        h.parallel_for(sycl::nd_range<1>(wg, wg),
                       detail_m5_moe::M5RouterTopKDoorbellT1Kernel{
                           d_logits, d_bias, d_slot_table_layer, d_lat_in, d_out_l1_tasks,
                           h_pin_slot, d_layer_n_cold, d_step_seq,
                           n_expert, top_k, D_lat,
                           bias_on_logits ? 1 : 0, norm_weights ? 1 : 0, routed_scale,
                           s_sel, s_prob, s_sg_val, s_sg_id, s_top_e, s_top_p, s_nc});
    });
}

inline void launch_m5_wait_and_add_cold_t1(
    sycl::queue& q, const M5DecodeSyncSlot* h_pin_slot,
    const uint32_t* d_layer_n_cold, const uint32_t* d_step_seq,
    float* d_lat_out, uint32_t D_lat) {
    constexpr size_t wg = 256u;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(wg, wg),
                       detail_m5_moe::M5WaitAndAddColdT1Kernel{h_pin_slot, d_layer_n_cold, d_step_seq, d_lat_out, D_lat});
    });
}

inline void launch_m5_router_topk_doorbell_multi(
    sycl::queue& q,
    const float* d_logits, const float* d_bias, const int32_t* d_slot_table_layer,
    const float* d_lat_in, M5L1Task* d_out_l1_tasks, M5L1SharedGroup* d_out_l1_shared,
    M5VerifySyncSlot* h_pin_slot, uint32_t* d_layer_n_cold, const uint32_t* d_step_seq,
    uint32_t W, uint32_t n_expert, uint32_t top_k, uint32_t D_lat,
    bool bias_on_logits, bool norm_weights, float routed_scale) {
    if (W == 0u || n_expert == 0u || top_k == 0u) return;
    constexpr size_t wg = 256u;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_sel(sycl::range<1>(n_expert), h);
        sycl::local_accessor<float, 1> s_prob(sycl::range<1>(n_expert), h);
        sycl::local_accessor<float, 1> s_sg_val(sycl::range<1>(16u), h);
        sycl::local_accessor<int32_t, 1> s_sg_id(sycl::range<1>(16u), h);
        sycl::local_accessor<int32_t, 1> s_top_e(sycl::range<1>(top_k), h);
        sycl::local_accessor<float, 1> s_top_p(sycl::range<1>(top_k), h);
        sycl::local_accessor<uint32_t, 1> s_nc(sycl::range<1>(1u), h);
        h.parallel_for(sycl::nd_range<1>(wg, wg),
                       detail_m5_moe::M5RouterTopKDoorbellMultiKernel{
                           d_logits, d_bias, d_slot_table_layer, d_lat_in, d_out_l1_tasks, d_out_l1_shared,
                           h_pin_slot, d_layer_n_cold, d_step_seq,
                           W, n_expert, top_k, D_lat,
                           bias_on_logits ? 1 : 0, norm_weights ? 1 : 0, routed_scale,
                           s_sel, s_prob, s_sg_val, s_sg_id, s_top_e, s_top_p, s_nc});
    });
}

inline void launch_m5_l1_experts_shared_verify(
    sycl::queue& q,
    const uint8_t* l1_pool, size_t slot_stride,
    size_t down_offset,
    const M5L1Task* d_tasks, const M5L1SharedGroup* d_shared_groups,
    uint32_t W, uint32_t top_k,
    const float* d_x_lat, float* d_hid, float* d_task_out, float* d_out_lat,
    uint32_t D_lat, uint32_t F_exp, float clamp_scale = 16.0f) {
    if (W == 0u || top_k == 0u) return;
    const uint32_t max_groups = W * top_k;
    constexpr size_t wg = 256u;
    const size_t n_sg_up = ((size_t) F_exp + 1u) / 2u;
    const size_t gs_up = (n_sg_up * 16u + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({(size_t) max_groups, gs_up}, {1u, wg}),
                       detail_m5_moe::M5L1UpActSharedKernel{
                           l1_pool, slot_stride, d_shared_groups, d_x_lat, d_hid,
                           max_groups, D_lat, F_exp, clamp_scale});
    });
    const size_t n_sg_dn = ((size_t) D_lat + 1u) / 2u;
    const size_t gs_dn = (n_sg_dn * 16u + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({(size_t) max_groups, gs_dn}, {1u, wg}),
                       detail_m5_moe::M5L1DownSharedKernel{
                           l1_pool, slot_stride, down_offset, d_shared_groups, d_hid, d_task_out,
                           max_groups, D_lat, F_exp});
    });
    const size_t gs_red = ((size_t) W * D_lat + wg - 1u) / wg * wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gs_red, wg),
                       detail_m5_moe::M5L1ReduceFixedKernel{d_tasks, d_task_out, d_out_lat, W, top_k, D_lat});
    });
}

inline void launch_m5_wait_and_add_cold_multi(
    sycl::queue& q, const M5VerifySyncSlot* h_pin_slot,
    const uint32_t* d_layer_n_cold, const uint32_t* d_step_seq,
    float* d_lat_out, uint32_t W, uint32_t D_lat) {
    if (W == 0u || D_lat == 0u) return;
    constexpr size_t wg = 256u;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(wg, wg),
                       detail_m5_moe::M5WaitAndAddColdMultiKernel{
                           h_pin_slot, d_layer_n_cold, d_step_seq, d_lat_out, W * D_lat});
    });
}

/// Probe whether GPU<->CPU Pinned USM system-scope doorbell works inside SYCL Command Graph replay (< 2 ms).
inline bool m5_probe_doorbell_visible(sycl::queue& q) noexcept {
#if ARCHI_M5_HAS_SYCL_GRAPH
    try {
        auto* m = sycl::malloc_host<uint32_t>(4u, q);
        if (!m) return false;
        volatile uint32_t* hm = m;
        hm[0] = 0u; hm[1] = 0u; hm[2] = 0u; hm[3] = 0u;
        uint32_t* ring = m;
        uint32_t* flag = m + 1;
        uint32_t* seen = m + 2;

        namespace sx = sycl::ext::oneapi::experimental;
        sx::command_graph<sx::graph_state::modifiable> g(q.get_context(), q.get_device());
        g.begin_recording(q);
        q.single_task([=]() {
            *reinterpret_cast<volatile uint32_t*>(ring) = 1u;
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
            for (uint32_t i = 0u; i < (1u << 22); ++i) {
                const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(flag);
                sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                if (v == 1u) { *seen = 1u; break; }
            }
        });
        g.end_recording(q);
        auto exec = g.finalize();
        sycl::event ev = q.ext_oneapi_graph(exec);

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
        bool host_saw = false;
        while (std::chrono::steady_clock::now() < deadline) {
            std::atomic_thread_fence(std::memory_order_acquire);
            if (hm[0] == 1u) {
                hm[1] = 1u;
                std::atomic_thread_fence(std::memory_order_release);
                host_saw = true;
                break;
            }
        }
        ev.wait();
        const bool ok = host_saw && (hm[2] == 1u);
        sycl::free(m, q);
        return ok;
    } catch (...) {
        return false;
    }
#else
    (void) q;
    return false;
#endif
}

#endif  // SYCL_LANGUAGE_VERSION

}  // namespace archi_own::m5_sycl
