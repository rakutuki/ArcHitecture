// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/cvec_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/cvec_b70.hpp - ArcHitecture Phase 12 Track C: the control vector (cvec) on the residual streams for the Arc Pro B70
// (Xe2).  Header only (SYCL 2020), free of the engine's headers.  Two parts:
//   * `apply`  - the kernel: one work-group of 256 a (token, stream), the pending write `R += bo * 2 sigmoid(inj / hc)` (the
//                fused read's arithmetic: sycl::fma, exact 1 / (1 + exp(-x))), h . v by a sub-group xor butterfly then the 8 warp
//                sums, then the update.  Same expressions in the same order as the engine's kernel (m12_xe_legacy.cpp).
//   * `State`  - the per-device tables (dir, s, on) and the host copy, with upload / replicate / set_enabled / tables.  The
//                runtime is injected as `Ops`:
//                  int  current_device()                          the engine device of the calling thread
//                  sycl::queue& queue(int d)                      device d's compute queue
//                  void free(int d, void* p)                      free device d's allocation (drains its queues first)
//                  void finish(int d)                             drain device d
//                  void finish_queue(int d, sycl::queue& q)       drain one queue
//                  void wait(int d, sycl::event e, const char* what)
// Not used here: a contraction pragma, an event-dependency call.
#pragma once

#include <sycl/sycl.hpp>
#include "../../runtime/env_b70.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef OWN_M12_XE_OWN_SWITCH
#define OWN_M12_XE_OWN_SWITCH
namespace own::m12_xe {
// ARCHI_M12_XE_OWN (default 1 = the own/ kernels, 0 = the legacy bodies where the build carries them).  Read once.
inline bool own_on() {
    static const bool on = [] {
        const char* v = archi::env::get("ARCHI_M12_XE_OWN");
        return !(v != nullptr && v[0] == '0');
    }();
    return on;
}
}  // namespace own::m12_xe
#endif

namespace own::cvec_b70 {

inline constexpr int kThreads = 256;
inline constexpr int kMaxK = 16;   // n_embd up to 4096, held in registers between the dot and the update
inline constexpr int kWarp = 32;
inline constexpr int kMaxDevices = 16;

struct Tables {
    float* dir = nullptr;
    float* s = nullptr;
    int* on = nullptr;
    float* req_scale = nullptr;   // Phase 27 (R2): per-request continuous scale (device or host-mapped USM)
    // Wave 10: optional Rank-2 second orthonormal basis (nullptr => Rank-1 fast path, 0-ULP identical to v1.10.0)
    float* dir2 = nullptr;
    float* s2 = nullptr;
    float* req_scale2 = nullptr;
    // Stage 5B (v4): optional Rank-3..6 orthonormal bases (all nullptr => 0 extra VRAM, Rank-1/2 fast paths unchanged)
    static constexpr int kMaxExtraAxes = 4;
    static constexpr int kMaxRank = 6;
    std::array<float*, 4> dir_extra{};
    std::array<float*, 4> s_extra{};
    int apply_target = 0;   // 0 = block_end, 1 = branch_writes
};

struct Rank6Ptrs {
    const float* dir[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    const float* s[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
};

inline Rank6Ptrs make_rank6_ptrs(const Tables& t) {
    Rank6Ptrs p{};
    p.dir[0] = t.dir;
    p.s[0] = t.s;
    p.dir[1] = t.dir2;
    p.s[1] = t.s2;
    for (int ax = 0; ax < 4; ++ax) {
        p.dir[ax + 2] = t.dir_extra[(size_t) ax];
        p.s[ax + 2] = t.s_extra[(size_t) ax];
    }
    return p;
}

inline bool has_extra_axes(const Tables& t) {
    for (int ax = 0; ax < 4; ++ax) {
        if (t.dir_extra[(size_t) ax] != nullptr && t.s_extra[(size_t) ax] != nullptr) return true;
    }
    return false;
}

// the fused hyper-connection read's gate (fused_gr), so a write done here is bitwise the one it would have folded
inline float sigmoidf_(float x) {
    return 1.0f / (1.0f + sycl::exp(-x));
}

/// Fast path for B70 target geometry (n == 2048, 16-byte aligned buffers/strides):
/// 1 sub-group (32 lanes) per (token, stream), 16 float4/lane, zero SLM, zero group_barrier.
/// When `row_scales != nullptr` (Wave 3c batch isolation), row `tok` uses `row_scales[tok]` instead of `*t.req_scale`.
inline sycl::event apply_2048_sg32(sycl::queue& q, float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo,
                                   int64_t bo_ld, const float* inj, int64_t inj_ld, bool write, const Tables& t,
                                   int mode, int hc, const float* row_scales = nullptr) {
    constexpr int kN = 2048;
    constexpr int kVec = kN / (4 * kWarp);   // 16 float4 per lane
    static_assert(kN == 2048 && kVec == 16, "Qwen4-35B-A3B geometry");
    const float* dir = t.dir + layer * kN;
    const float* s_l = t.s;
    const int* on = t.on;
    const float* req_scale = t.req_scale;
    const int wr = write ? 1 : 0;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t) (T * hc) * kWarp, kWarp),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t row = (int64_t) it.get_group(0);
            const int64_t tok = row / hc;
            const int c = (int) (row % hc);
            const int lane = (int) it.get_local_id(0);
            const float sv = s_l[layer];
            const float rs_mul = (row_scales != nullptr) ? row_scales[tok] : ((req_scale != nullptr) ? *req_scale : 1.0f);
            const bool steer = (*on != 0) && (sv != 0.0f) && (rs_mul != 0.0f);
            if (!steer && !wr) return;

            auto* r4 = reinterpret_cast<sycl::float4*>(R + tok * r_ld + (int64_t) c * kN);
            const auto* v4 = reinterpret_cast<const sycl::float4*>(dir);
            const auto* b4 = wr ? reinterpret_cast<const sycl::float4*>(bo + tok * bo_ld) : nullptr;
            const float w = wr ? 2.0f * sigmoidf_(inj[tok * inj_ld + c] / (float) hc) : 0.0f;

            sycl::float4 x[kVec];
            float dot = 0.0f;
            #pragma unroll
            for (int k = 0; k < kVec; ++k) {
                const int idx = lane + k * kWarp;
                sycl::float4 xv = r4[idx];
                if (wr) {
                    const sycl::float4 bv = b4[idx];
                    xv.x() = sycl::fma(bv.x(), w, xv.x());
                    xv.y() = sycl::fma(bv.y(), w, xv.y());
                    xv.z() = sycl::fma(bv.z(), w, xv.z());
                    xv.w() = sycl::fma(bv.w(), w, xv.w());
                }
                x[k] = xv;
                if (steer && mode == 0) {
                    const sycl::float4 vv = v4[idx];
                    dot = sycl::fma(xv.x(), vv.x(), dot);
                    dot = sycl::fma(xv.y(), vv.y(), dot);
                    dot = sycl::fma(xv.z(), vv.z(), dot);
                    dot = sycl::fma(xv.w(), vv.w(), dot);
                }
            }
            if (steer && mode == 0) {
                for (int o = 16; o > 0; o >>= 1) dot += sycl::permute_group_by_xor(sg, dot, o);
                dot *= (sv * rs_mul);
            }
            #pragma unroll
            for (int k = 0; k < kVec; ++k) {
                const int idx = lane + k * kWarp;
                sycl::float4 xv = x[k];
                if (steer) {
                    const sycl::float4 vv = v4[idx];
                    if (mode == 0) {
                        xv.x() = sycl::fma(-dot, vv.x(), xv.x());
                        xv.y() = sycl::fma(-dot, vv.y(), xv.y());
                        xv.z() = sycl::fma(-dot, vv.z(), xv.z());
                        xv.w() = sycl::fma(-dot, vv.w(), xv.w());
                    } else if (rs_mul == 1.0f) {
                        xv.x() += vv.x(); xv.y() += vv.y(); xv.z() += vv.z(); xv.w() += vv.w();
                    } else {
                        xv.x() = sycl::fma(rs_mul, vv.x(), xv.x());
                        xv.y() = sycl::fma(rs_mul, vv.y(), xv.y());
                        xv.z() = sycl::fma(rs_mul, vv.z(), xv.z());
                        xv.w() = sycl::fma(rs_mul, vv.w(), xv.w());
                    }
                }
                r4[idx] = xv;
            }
        });
    });
}

/// Wave 10: single-pass fused Rank-2 fast path for Qwen4-35B-A3B geometry (n == 2048, 16-byte aligned).
/// Accumulates dot1 = h . v1 and dot2 = h . v2 in registers within one kernel launch (0 extra launches, 0 SLM).
inline sycl::event apply_2048_sg32_rank2(sycl::queue& q, float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo,
                                         int64_t bo_ld, const float* inj, int64_t inj_ld, bool write, const Tables& t,
                                         int mode, int hc, const float* row_scales = nullptr) {
    constexpr int kN = 2048;
    constexpr int kVec = kN / (4 * kWarp);   // 16 float4 per lane
    static_assert(kN == 2048 && kVec == 16, "Qwen4-35B-A3B geometry");
    const float* dir1 = t.dir + layer * kN;
    const float* dir2 = t.dir2 + layer * kN;
    const float* s1_l = t.s;
    const float* s2_l = t.s2;
    const int* on = t.on;
    const float* req_scale = t.req_scale;
    const float* req_scale2 = t.req_scale2;
    const int wr = write ? 1 : 0;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t) (T * hc) * kWarp, kWarp),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t row = (int64_t) it.get_group(0);
            const int64_t tok = row / hc;
            const int c = (int) (row % hc);
            const int lane = (int) it.get_local_id(0);
            const float sv1 = s1_l[layer];
            const float sv2 = s2_l[layer];
            const float rs_mul1 = (row_scales != nullptr) ? row_scales[tok] : ((req_scale != nullptr) ? *req_scale : 1.0f);
            const float rs_mul2 = (row_scales != nullptr) ? row_scales[tok] : ((req_scale2 != nullptr) ? *req_scale2 : rs_mul1);
            const bool steer1 = (*on != 0) && (sv1 != 0.0f) && (rs_mul1 != 0.0f);
            const bool steer2 = (*on != 0) && (sv2 != 0.0f) && (rs_mul2 != 0.0f);
            if (!steer1 && !steer2 && !wr) return;

            auto* r4 = reinterpret_cast<sycl::float4*>(R + tok * r_ld + (int64_t) c * kN);
            const auto* v1_4 = reinterpret_cast<const sycl::float4*>(dir1);
            const auto* v2_4 = reinterpret_cast<const sycl::float4*>(dir2);
            const auto* b4 = wr ? reinterpret_cast<const sycl::float4*>(bo + tok * bo_ld) : nullptr;
            const float w = wr ? 2.0f * sigmoidf_(inj[tok * inj_ld + c] / (float) hc) : 0.0f;

            sycl::float4 x[kVec];
            float dot1 = 0.0f;
            float dot2 = 0.0f;
            #pragma unroll
            for (int k = 0; k < kVec; ++k) {
                const int idx = lane + k * kWarp;
                sycl::float4 xv = r4[idx];
                if (wr) {
                    const sycl::float4 bv = b4[idx];
                    xv.x() = sycl::fma(bv.x(), w, xv.x());
                    xv.y() = sycl::fma(bv.y(), w, xv.y());
                    xv.z() = sycl::fma(bv.z(), w, xv.z());
                    xv.w() = sycl::fma(bv.w(), w, xv.w());
                }
                x[k] = xv;
                if (mode == 0) {
                    if (steer1) {
                        const sycl::float4 u1 = v1_4[idx];
                        dot1 = sycl::fma(xv.x(), u1.x(), dot1);
                        dot1 = sycl::fma(xv.y(), u1.y(), dot1);
                        dot1 = sycl::fma(xv.z(), u1.z(), dot1);
                        dot1 = sycl::fma(xv.w(), u1.w(), dot1);
                    }
                    if (steer2) {
                        const sycl::float4 u2 = v2_4[idx];
                        dot2 = sycl::fma(xv.x(), u2.x(), dot2);
                        dot2 = sycl::fma(xv.y(), u2.y(), dot2);
                        dot2 = sycl::fma(xv.z(), u2.z(), dot2);
                        dot2 = sycl::fma(xv.w(), u2.w(), dot2);
                    }
                }
            }
            if (mode == 0) {
                if (steer1) {
                    for (int o = 16; o > 0; o >>= 1) dot1 += sycl::permute_group_by_xor(sg, dot1, o);
                    dot1 *= (sv1 * rs_mul1);
                }
                if (steer2) {
                    for (int o = 16; o > 0; o >>= 1) dot2 += sycl::permute_group_by_xor(sg, dot2, o);
                    dot2 *= (sv2 * rs_mul2);
                }
            }
            #pragma unroll
            for (int k = 0; k < kVec; ++k) {
                const int idx = lane + k * kWarp;
                sycl::float4 xv = x[k];
                if (steer1) {
                    const sycl::float4 u1 = v1_4[idx];
                    if (mode == 0) {
                        xv.x() = sycl::fma(-dot1, u1.x(), xv.x());
                        xv.y() = sycl::fma(-dot1, u1.y(), xv.y());
                        xv.z() = sycl::fma(-dot1, u1.z(), xv.z());
                        xv.w() = sycl::fma(-dot1, u1.w(), xv.w());
                    } else if (rs_mul1 == 1.0f) {
                        xv.x() += u1.x(); xv.y() += u1.y(); xv.z() += u1.z(); xv.w() += u1.w();
                    } else {
                        xv.x() = sycl::fma(rs_mul1, u1.x(), xv.x());
                        xv.y() = sycl::fma(rs_mul1, u1.y(), xv.y());
                        xv.z() = sycl::fma(rs_mul1, u1.z(), xv.z());
                        xv.w() = sycl::fma(rs_mul1, u1.w(), xv.w());
                    }
                }
                if (steer2) {
                    const sycl::float4 u2 = v2_4[idx];
                    if (mode == 0) {
                        xv.x() = sycl::fma(-dot2, u2.x(), xv.x());
                        xv.y() = sycl::fma(-dot2, u2.y(), xv.y());
                        xv.z() = sycl::fma(-dot2, u2.z(), xv.z());
                        xv.w() = sycl::fma(-dot2, u2.w(), xv.w());
                    } else if (rs_mul2 == 1.0f) {
                        xv.x() += u2.x(); xv.y() += u2.y(); xv.z() += u2.z(); xv.w() += u2.w();
                    } else {
                        xv.x() = sycl::fma(rs_mul2, u2.x(), xv.x());
                        xv.y() = sycl::fma(rs_mul2, u2.y(), xv.y());
                        xv.z() = sycl::fma(rs_mul2, u2.z(), xv.z());
                        xv.w() = sycl::fma(rs_mul2, u2.w(), xv.w());
                    }
                }
                r4[idx] = xv;
            }
        });
    });
}

/// Wave 10: single-pass fused Rank-2 generic path (arbitrary n <= 4096, 2 barriers shared by dot1 and dot2).
inline sycl::event apply_rank2(sycl::queue& q, float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld,
                               const float* inj, int64_t inj_ld, bool write, const Tables& t, int mode, int n, int hc,
                               const float* row_scales = nullptr) {
    const float* dir1 = t.dir;
    const float* dir2 = t.dir2;
    const float* s1_l = t.s;
    const float* s2_l = t.s2;
    const int* on = t.on;
    const float* req_scale = t.req_scale;
    const float* req_scale2 = t.req_scale2;
    const int wr = write ? 1 : 0;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> part(sycl::range<1>(2 * (kThreads / kWarp)), h);
        h.parallel_for(sycl::nd_range<2>({(size_t) T, (size_t) hc * kThreads}, {1, kThreads}),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kWarp)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int c = (int) it.get_group(1);
            const int64_t tok = (int64_t) it.get_group(0);
            const int tid = (int) it.get_local_id(1);
            float* r = R + tok * r_ld + (int64_t) c * n;
            const float sv1 = s1_l[layer];
            const float sv2 = s2_l[layer];
            const float rs_mul1 = (row_scales != nullptr) ? row_scales[tok] : ((req_scale != nullptr) ? *req_scale : 1.0f);
            const float rs_mul2 = (row_scales != nullptr) ? row_scales[tok] : ((req_scale2 != nullptr) ? *req_scale2 : rs_mul1);
            const bool steer1 = (*on != 0) && (sv1 != 0.0f) && (rs_mul1 != 0.0f);
            const bool steer2 = (*on != 0) && (sv2 != 0.0f) && (rs_mul2 != 0.0f);
            if (!steer1 && !steer2 && !wr) return;
            const float* v1 = dir1 + layer * n;
            const float* v2 = dir2 + layer * n;
            const float w = wr ? 2.0f * sigmoidf_(inj[tok * inj_ld + c] / (float) hc) : 0.0f;
            const float* b = wr ? bo + tok * bo_ld : nullptr;
            float x[kMaxK];
            float dot1 = 0.0f;
            float dot2 = 0.0f;
            for (int k = 0; k < kMaxK; ++k) {
                const int d = tid + k * kThreads;
                if (d < n) {
                    float xv = r[d];
                    if (wr) xv = sycl::fma(b[d], w, xv);
                    x[k] = xv;
                    if (mode == 0) {
                        if (steer1) dot1 = sycl::fma(xv, v1[d], dot1);
                        if (steer2) dot2 = sycl::fma(xv, v2[d], dot2);
                    }
                }
            }
            if (mode == 0 && (steer1 || steer2)) {
                constexpr int kWarps = kThreads / kWarp;
                if (steer1) {
                    for (int o = 16; o > 0; o >>= 1) dot1 += sycl::permute_group_by_xor(sg, dot1, o);
                    if ((tid & 31) == 0) part[tid >> 5] = dot1;
                }
                if (steer2) {
                    for (int o = 16; o > 0; o >>= 1) dot2 += sycl::permute_group_by_xor(sg, dot2, o);
                    if ((tid & 31) == 0) part[kWarps + (tid >> 5)] = dot2;
                }
                sycl::group_barrier(it.get_group());
                if (tid < 32) {
                    if (steer1) {
                        float p1 = tid < kWarps ? part[tid] : 0.0f;
                        for (int o = 16; o > 0; o >>= 1) p1 += sycl::permute_group_by_xor(sg, p1, o);
                        if (tid == 0) part[0] = p1;
                    }
                    if (steer2) {
                        float p2 = tid < kWarps ? part[kWarps + tid] : 0.0f;
                        for (int o = 16; o > 0; o >>= 1) p2 += sycl::permute_group_by_xor(sg, p2, o);
                        if (tid == 0) part[kWarps] = p2;
                    }
                }
                sycl::group_barrier(it.get_group());
                if (steer1) dot1 = part[0] * (sv1 * rs_mul1);
                if (steer2) dot2 = part[kWarps] * (sv2 * rs_mul2);
            }
            for (int k = 0; k < kMaxK; ++k) {
                const int d = tid + k * kThreads;
                if (d < n) {
                    float xv = x[k];
                    if (steer1) {
                        xv = mode == 0 ? sycl::fma(-dot1, v1[d], xv)
                                       : (rs_mul1 == 1.0f ? (xv + v1[d]) : sycl::fma(rs_mul1, v1[d], xv));
                    }
                    if (steer2) {
                        xv = mode == 0 ? sycl::fma(-dot2, v2[d], xv)
                                       : (rs_mul2 == 1.0f ? (xv + v2[d]) : sycl::fma(rs_mul2, v2[d], xv));
                    }
                    r[d] = xv;
                }
            }
        });
    });
}

/// Stage 5B (v4): single-pass fused Rank-3..6 generic path (arbitrary n <= 4096, 6x8 SLM = 192 B, 2 barriers, row_scales aware).
inline sycl::event apply_rank_n(sycl::queue& q, float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld,
                                const float* inj, int64_t inj_ld, bool write, const Tables& t, int mode, int n, int hc,
                                const float* row_scales = nullptr) {
    const Rank6Ptrs ptrs = make_rank6_ptrs(t);
    const int* on = t.on;
    const float* req_scale = t.req_scale;
    const float* req_scale2 = t.req_scale2;
    const int wr = write ? 1 : 0;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> part(sycl::range<1>(6 * (kThreads / kWarp)), h);
        h.parallel_for(sycl::nd_range<2>({(size_t) T, (size_t) hc * kThreads}, {1, kThreads}),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kWarp)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int c = (int) it.get_group(1);
            const int64_t tok = (int64_t) it.get_group(0);
            const int tid = (int) it.get_local_id(1);
            float* r = R + tok * r_ld + (int64_t) c * n;
            const bool is_on = (*on != 0);
            const float rs1 = (row_scales != nullptr) ? row_scales[tok] : ((req_scale != nullptr) ? *req_scale : 1.0f);
            const float rs2 = (row_scales != nullptr) ? row_scales[tok] : ((req_scale2 != nullptr) ? *req_scale2 : rs1);
            float sv[6];
            float rsm[6];
            bool st[6];
            bool any_steer = false;
            #pragma unroll
            for (int a = 0; a < 6; ++a) {
                const bool has_a = (ptrs.dir[a] != nullptr && ptrs.s[a] != nullptr);
                sv[a] = has_a ? ptrs.s[a][layer] : 0.0f;
                rsm[a] = (a == 1) ? rs2 : rs1;
                st[a] = is_on && has_a && (sv[a] != 0.0f) && (rsm[a] != 0.0f);
                any_steer = any_steer || st[a];
            }
            if (!any_steer && !wr) return;
            const float w = wr ? 2.0f * sigmoidf_(inj[tok * inj_ld + c] / (float) hc) : 0.0f;
            const float* b = wr ? bo + tok * bo_ld : nullptr;
            float x[kMaxK];
            float dot[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int k = 0; k < kMaxK; ++k) {
                const int d = tid + k * kThreads;
                if (d < n) {
                    float xv = r[d];
                    if (wr) xv = sycl::fma(b[d], w, xv);
                    x[k] = xv;
                    if (mode == 0 && any_steer) {
                        #pragma unroll
                        for (int a = 0; a < 6; ++a) {
                            if (st[a]) dot[a] = sycl::fma(xv, ptrs.dir[a][layer * n + d], dot[a]);
                        }
                    }
                }
            }
            if (mode == 0 && any_steer) {
                constexpr int kWarps = kThreads / kWarp;
                #pragma unroll
                for (int a = 0; a < 6; ++a) {
                    if (st[a]) {
                        float da = dot[a];
                        for (int o = 16; o > 0; o >>= 1) da += sycl::permute_group_by_xor(sg, da, o);
                        if ((tid & 31) == 0) part[a * kWarps + (tid >> 5)] = da;
                    }
                }
                sycl::group_barrier(it.get_group());
                if (tid < 32) {
                    #pragma unroll
                    for (int a = 0; a < 6; ++a) {
                        if (st[a]) {
                            float p = tid < kWarps ? part[a * kWarps + tid] : 0.0f;
                            for (int o = 16; o > 0; o >>= 1) p += sycl::permute_group_by_xor(sg, p, o);
                            if (tid == 0) part[a * kWarps] = p;
                        }
                    }
                }
                sycl::group_barrier(it.get_group());
                #pragma unroll
                for (int a = 0; a < 6; ++a) {
                    if (st[a]) dot[a] = part[a * kWarps] * (sv[a] * rsm[a]);
                }
            }
            for (int k = 0; k < kMaxK; ++k) {
                const int d = tid + k * kThreads;
                if (d < n) {
                    float xv = x[k];
                    #pragma unroll
                    for (int a = 0; a < 6; ++a) {
                        if (st[a]) {
                            const float vd = ptrs.dir[a][layer * n + d];
                            xv = mode == 0 ? sycl::fma(-dot[a], vd, xv)
                                           : (rsm[a] == 1.0f ? (xv + vd) : sycl::fma(rsm[a], vd, xv));
                        }
                    }
                    r[d] = xv;
                }
            }
        });
    });
}

/// Stage 5B (v4): 1-stream branch_writes apply kernel (Rank-1..6, row_scales aware).
inline sycl::event apply_branch_1stream(sycl::queue& q, float* X, int64_t layer, int64_t T, int64_t x_ld,
                                        const Tables& t, int mode, int n, const float* row_scales = nullptr) {
    const Rank6Ptrs ptrs = make_rank6_ptrs(t);
    const int* on = t.on;
    const float* req_scale = t.req_scale;
    const float* req_scale2 = t.req_scale2;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> part(sycl::range<1>(6 * (kThreads / kWarp)), h);
        h.parallel_for(sycl::nd_range<1>((size_t) T * kThreads, kThreads),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t tok = (int64_t) it.get_group(0);
            const int tid = (int) it.get_local_id(0);
            float* r = X + tok * x_ld;
            const bool is_on = (*on != 0);
            const float rs1 = (row_scales != nullptr) ? row_scales[tok] : ((req_scale != nullptr) ? *req_scale : 1.0f);
            const float rs2 = (row_scales != nullptr) ? row_scales[tok] : ((req_scale2 != nullptr) ? *req_scale2 : rs1);
            float sv[6];
            float rsm[6];
            bool st[6];
            bool any_steer = false;
            #pragma unroll
            for (int a = 0; a < 6; ++a) {
                const bool has_a = (ptrs.dir[a] != nullptr && ptrs.s[a] != nullptr);
                sv[a] = has_a ? ptrs.s[a][layer] : 0.0f;
                rsm[a] = (a == 1) ? rs2 : rs1;
                st[a] = is_on && has_a && (sv[a] != 0.0f) && (rsm[a] != 0.0f);
                any_steer = any_steer || st[a];
            }
            if (!any_steer) return;
            float x[kMaxK];
            float dot[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int k = 0; k < kMaxK; ++k) {
                const int d = tid + k * kThreads;
                if (d < n) {
                    const float xv = r[d];
                    x[k] = xv;
                    if (mode == 0) {
                        #pragma unroll
                        for (int a = 0; a < 6; ++a) {
                            if (st[a]) dot[a] = sycl::fma(xv, ptrs.dir[a][layer * n + d], dot[a]);
                        }
                    }
                }
            }
            if (mode == 0) {
                constexpr int kWarps = kThreads / kWarp;
                #pragma unroll
                for (int a = 0; a < 6; ++a) {
                    if (st[a]) {
                        float da = dot[a];
                        for (int o = 16; o > 0; o >>= 1) da += sycl::permute_group_by_xor(sg, da, o);
                        if ((tid & 31) == 0) part[a * kWarps + (tid >> 5)] = da;
                    }
                }
                sycl::group_barrier(it.get_group());
                if (tid < 32) {
                    #pragma unroll
                    for (int a = 0; a < 6; ++a) {
                        if (st[a]) {
                            float p = tid < kWarps ? part[a * kWarps + tid] : 0.0f;
                            for (int o = 16; o > 0; o >>= 1) p += sycl::permute_group_by_xor(sg, p, o);
                            if (tid == 0) part[a * kWarps] = p;
                        }
                    }
                }
                sycl::group_barrier(it.get_group());
                #pragma unroll
                for (int a = 0; a < 6; ++a) {
                    if (st[a]) dot[a] = part[a * kWarps] * (sv[a] * rsm[a]);
                }
            }
            for (int k = 0; k < kMaxK; ++k) {
                const int d = tid + k * kThreads;
                if (d < n) {
                    float xv = x[k];
                    #pragma unroll
                    for (int a = 0; a < 6; ++a) {
                        if (st[a]) {
                            const float vd = ptrs.dir[a][layer * n + d];
                            xv = mode == 0 ? sycl::fma(-dot[a], vd, xv)
                                           : (rsm[a] == 1.0f ? (xv + vd) : sycl::fma(rsm[a], vd, xv));
                        }
                    }
                    r[d] = xv;
                }
            }
        });
    });
}

/// Layer `layer`'s vector on T tokens' residual stacks (`R + t * r_ld`, hc streams of n).  `t` is the calling device's tables.
inline sycl::event apply(sycl::queue& q, float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld,
                         const float* inj, int64_t inj_ld, bool write, const Tables& t, int mode, int n, int hc,
                         const float* row_scales = nullptr) {
    if (has_extra_axes(t)) {
        return apply_rank_n(q, R, layer, T, r_ld, bo, bo_ld, inj, inj_ld, write, t, mode, n, hc, row_scales);
    }
    const bool rank2 = (t.dir2 != nullptr && t.s2 != nullptr);
    const bool aligned_2048 =
        (n == 2048) && ((r_ld & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(R) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(t.dir) & 15u) == 0u) &&
        (!rank2 || ((reinterpret_cast<uintptr_t>(t.dir2) & 15u) == 0u)) &&
        (!write || (((bo_ld & 3) == 0) && ((reinterpret_cast<uintptr_t>(bo) & 15u) == 0u)));
    if (rank2) {
        if (aligned_2048) {
            return apply_2048_sg32_rank2(q, R, layer, T, r_ld, bo, bo_ld, inj, inj_ld, write, t, mode, hc, row_scales);
        }
        return apply_rank2(q, R, layer, T, r_ld, bo, bo_ld, inj, inj_ld, write, t, mode, n, hc, row_scales);
    }
    if (aligned_2048) {
        return apply_2048_sg32(q, R, layer, T, r_ld, bo, bo_ld, inj, inj_ld, write, t, mode, hc, row_scales);
    }
    const float* dir = t.dir;
    const float* s_l = t.s;
    const int* on = t.on;
    const float* req_scale = t.req_scale;
    const int wr = write ? 1 : 0;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> part(sycl::range<1>(kThreads / kWarp), h);
        // one work-group per (stream, token): the pending write, then h . v over the stream, then the update
        h.parallel_for(sycl::nd_range<2>({(size_t) T, (size_t) hc * kThreads}, {1, kThreads}),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kWarp)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int c = (int) it.get_group(1);
            const int64_t t = (int64_t) it.get_group(0);
            const int tid = (int) it.get_local_id(1);
            float* r = R + t * r_ld + (int64_t) c * n;
            const float sv = s_l[layer];
            const float rs_mul = (row_scales != nullptr) ? row_scales[t] : ((req_scale != nullptr) ? *req_scale : 1.0f);
            const bool steer = (*on != 0) && (sv != 0.0f) && (rs_mul != 0.0f);   // uniform over the group
            if (!steer && !wr) return;
            const float* v = dir + layer * n;
            const float w = wr ? 2.0f * sigmoidf_(inj[t * inj_ld + c] / (float) hc) : 0.0f;
            const float* b = wr ? bo + t * bo_ld : nullptr;
            float x[kMaxK];
            float dot = 0.0f;
            for (int k = 0; k < kMaxK; ++k) {
                const int d = tid + k * kThreads;
                if (d < n) {
                    float xv = r[d];
                    if (wr) xv = sycl::fma(b[d], w, xv);
                    x[k] = xv;
                    if (steer && mode == 0) dot = sycl::fma(xv, v[d], dot);
                }
            }
            if (steer && mode == 0) {
                for (int o = 16; o > 0; o >>= 1) dot += sycl::permute_group_by_xor(sg, dot, o);
                if ((tid & 31) == 0) part[tid >> 5] = dot;
                sycl::group_barrier(it.get_group());
                if (tid < 32) {
                    float p = tid < kThreads / 32 ? part[tid] : 0.0f;
                    for (int o = 16; o > 0; o >>= 1) p += sycl::permute_group_by_xor(sg, p, o);
                    if (tid == 0) part[0] = p;
                }
                sycl::group_barrier(it.get_group());
                dot = part[0] * (sv * rs_mul);   // (s * req_scale) * (h . v)
            }
            for (int k = 0; k < kMaxK; ++k) {
                const int d = tid + k * kThreads;
                if (d < n) {
                    float xv = x[k];
                    if (steer) {
                        xv = mode == 0 ? sycl::fma(-dot, v[d], xv)
                                       : (rs_mul == 1.0f ? (xv + v[d]) : sycl::fma(rs_mul, v[d], xv));
                    }
                    r[d] = xv;
                }
            }
        });
    });
}

// What the loader gave (the engine's Cvec without the device pointers).
struct Meta {
    int mode = 0;                 // 0 = project, 1 = add
    int first = 0, last = -1;     // the steered layers, inclusive
    int64_t n_embd = 0, hc = 0;
    int rank = 1;                 // 1..6
    int apply_target = 0;         // 0 = block_end, 1 = branch_writes
    std::vector<bool> steered;    // host copy of (any axis scale != 0)
    Tables home;                  // the tables of the device that uploaded
};

class State {
public:
    bool loaded() const { return meta.home.dir != nullptr; }
    bool enabled() const { return loaded() && on_host && (scale_host != 0.0f || (rank() >= 2 && scale2_host != 0.0f)); }
    float scale() const { return loaded() && on_host ? scale_host : 0.0f; }
    float scale2() const { return loaded() && on_host ? scale2_host : 0.0f; }
    int rank() const { return loaded() ? meta.rank : 0; }
    int apply_target() const { return loaded() ? meta.apply_target : 0; }

    Meta meta;
    bool on_host = false;
    float scale_host = 1.0f;
    float scale2_host = 1.0f;
    std::array<Tables, kMaxDevices> devs{};
    std::array<float*, kMaxDevices> owned_req_scale{};
    std::array<float*, kMaxDevices> owned_req_scale2{};
    std::array<bool, kMaxDevices> ext_scale2_explicit{};
    std::vector<float> dir_host, s_host;
    std::vector<float> dir2_host, s2_host;
    std::array<std::vector<float>, 4> extra_dirs_host;
    std::array<std::vector<float>, 4> extra_s_host;
};

namespace detail {

// the device d's tables
inline Tables& here(State& st, int d) {
    if (d < 0 || d >= kMaxDevices) throw std::runtime_error("control vector: engine device " + std::to_string(d));
    return st.devs[(size_t) d];
}

template <class Ops>
inline void free_tables(State& st, Ops& ops) {
    for (int d = 0; d < kMaxDevices; ++d) {
        Tables& t = st.devs[(size_t) d];
        float*& owned_sc = st.owned_req_scale[(size_t) d];
        float*& owned_sc2 = st.owned_req_scale2[(size_t) d];
        st.ext_scale2_explicit[(size_t) d] = false;
        bool any_extra = false;
        for (int ax = 0; ax < 4; ++ax) {
            if (t.dir_extra[(size_t) ax] != nullptr || t.s_extra[(size_t) ax] != nullptr) any_extra = true;
        }
        if (t.dir == nullptr && t.s == nullptr && t.on == nullptr && owned_sc == nullptr &&
            t.dir2 == nullptr && t.s2 == nullptr && owned_sc2 == nullptr && !any_extra) {
            t = Tables{};
            continue;
        }
        ops.free(d, t.dir);
        ops.free(d, t.s);
        ops.free(d, t.on);
        ops.free(d, owned_sc);
        ops.free(d, t.dir2);
        ops.free(d, t.s2);
        ops.free(d, owned_sc2);
        for (int ax = 0; ax < 4; ++ax) {
            ops.free(d, t.dir_extra[(size_t) ax]);
            ops.free(d, t.s_extra[(size_t) ax]);
        }
        owned_sc = nullptr;
        owned_sc2 = nullptr;
        t = Tables{};
    }
}

template <class Ops>
inline bool upload_here(State& st, Ops& ops, std::string& err) {
    const int d = ops.current_device();
    Tables& t = here(st, d);
    if (t.dir != nullptr) return true;
    auto& q = ops.queue(d);
    const int flag = st.on_host ? 1 : 0;
    const float sc = st.scale_host;
    const float sc2 = st.scale2_host;
    const bool has_r2 = !st.dir2_host.empty() && !st.s2_host.empty();
    t.dir = sycl::malloc_device<float>(st.dir_host.size(), q.get_device(), q.get_context());
    t.s = sycl::malloc_device<float>(st.s_host.size(), q.get_device(), q.get_context());
    t.on = sycl::malloc_device<int>(1, q.get_device(), q.get_context());
    t.req_scale = sycl::malloc_device<float>(1, q.get_device(), q.get_context());
    if (has_r2) {
        t.dir2 = sycl::malloc_device<float>(st.dir2_host.size(), q.get_device(), q.get_context());
        t.s2 = sycl::malloc_device<float>(st.s2_host.size(), q.get_device(), q.get_context());
        t.req_scale2 = sycl::malloc_device<float>(1, q.get_device(), q.get_context());
    }
    bool extra_alloc_ok = true;
    for (int ax = 0; ax < 4; ++ax) {
        if (!st.extra_dirs_host[(size_t) ax].empty() && !st.extra_s_host[(size_t) ax].empty()) {
            t.dir_extra[(size_t) ax] = sycl::malloc_device<float>(st.extra_dirs_host[(size_t) ax].size(), q.get_device(), q.get_context());
            t.s_extra[(size_t) ax] = sycl::malloc_device<float>(st.extra_s_host[(size_t) ax].size(), q.get_device(), q.get_context());
            if (!t.dir_extra[(size_t) ax] || !t.s_extra[(size_t) ax]) extra_alloc_ok = false;
        }
    }
    if (!t.dir || !t.s || !t.on || !t.req_scale || (has_r2 && (!t.dir2 || !t.s2 || !t.req_scale2)) || !extra_alloc_ok) {
        err = "control vector: device allocation failed";
        ops.free(d, t.dir);
        ops.free(d, t.s);
        ops.free(d, t.on);
        ops.free(d, t.req_scale);
        ops.free(d, t.dir2);
        ops.free(d, t.s2);
        ops.free(d, t.req_scale2);
        for (int ax = 0; ax < 4; ++ax) {
            ops.free(d, t.dir_extra[(size_t) ax]);
            ops.free(d, t.s_extra[(size_t) ax]);
        }
        t = Tables{};
        st.owned_req_scale[(size_t) d] = nullptr;
        st.owned_req_scale2[(size_t) d] = nullptr;
        st.ext_scale2_explicit[(size_t) d] = false;
        return false;
    }
    t.apply_target = st.meta.apply_target;
    st.owned_req_scale[(size_t) d] = t.req_scale;
    st.owned_req_scale2[(size_t) d] = t.req_scale2;
    st.ext_scale2_explicit[(size_t) d] = false;
    q.memcpy(t.dir, st.dir_host.data(), st.dir_host.size() * sizeof(float));
    q.memcpy(t.s, st.s_host.data(), st.s_host.size() * sizeof(float));
    q.memcpy(t.on, &flag, sizeof(int));
    q.memcpy(t.req_scale, &sc, sizeof(float));
    if (has_r2) {
        q.memcpy(t.dir2, st.dir2_host.data(), st.dir2_host.size() * sizeof(float));
        q.memcpy(t.s2, st.s2_host.data(), st.s2_host.size() * sizeof(float));
        q.memcpy(t.req_scale2, &sc2, sizeof(float));
    }
    for (int ax = 0; ax < 4; ++ax) {
        if (t.dir_extra[(size_t) ax] != nullptr && t.s_extra[(size_t) ax] != nullptr) {
            q.memcpy(t.dir_extra[(size_t) ax], st.extra_dirs_host[(size_t) ax].data(),
                     st.extra_dirs_host[(size_t) ax].size() * sizeof(float));
            q.memcpy(t.s_extra[(size_t) ax], st.extra_s_host[(size_t) ax].data(),
                     st.extra_s_host[(size_t) ax].size() * sizeof(float));
        }
    }
    ops.finish_queue(d, q);
    return true;
}

}  // namespace detail

/// The current device's tables ({} without a vector).
template <class Ops>
inline Tables tables(State& st, Ops& ops) {
    if (!st.loaded()) return {};
    const Tables& t = detail::here(st, ops.current_device());
    if (t.dir == nullptr) throw std::runtime_error("cvec_tables: the control vector is not on this device (cvec_replicate)");
    return t;
}

/// Stage 5B (v4): Upload a Rank-1..6 vector with optional apply_target (0 = block_end, 1 = branch_writes). Starts ON.
template <class Ops>
inline bool upload(State& st, Ops& ops, const std::vector<float>& dir, const std::vector<float>& s,
                   const std::vector<float>& dir2, const std::vector<float>& s2,
                   const std::array<std::vector<float>, 4>& extra_dirs,
                   const std::array<std::vector<float>, 4>& extra_scales,
                   int apply_target,
                   int mode, int first, int last, int64_t n_embd, int64_t hc, std::string& err) {
    if (n_embd < 1 || n_embd > (int64_t) kThreads * kMaxK) { err = "control vector: unsupported n_embd"; return false; }
    if (s.empty() || dir.size() != s.size() * (size_t) n_embd) { err = "control vector: bad table sizes"; return false; }
    const bool has_r2 = !dir2.empty() || !s2.empty();
    if (has_r2 && (s2.size() != s.size() || dir2.size() != dir.size())) {
        err = "control vector: bad rank-2 table sizes";
        return false;
    }
    int eff_rank = has_r2 ? 2 : 1;
    for (int ax = 0; ax < 4; ++ax) {
        const bool has_ex = !extra_dirs[(size_t) ax].empty() || !extra_scales[(size_t) ax].empty();
        if (has_ex) {
            if (extra_scales[(size_t) ax].size() != s.size() || extra_dirs[(size_t) ax].size() != dir.size()) {
                err = "control vector: bad extra axis table sizes";
                return false;
            }
            eff_rank = std::max(eff_rank, ax + 3);
        }
    }
    detail::free_tables(st, ops);   // a new vector replaces the old one (free drains the queues first)
    st.dir_host = dir;
    st.s_host = s;
    st.dir2_host = has_r2 ? dir2 : std::vector<float>{};
    st.s2_host = has_r2 ? s2 : std::vector<float>{};
    for (int ax = 0; ax < 4; ++ax) {
        if (!extra_dirs[(size_t) ax].empty() && !extra_scales[(size_t) ax].empty()) {
            st.extra_dirs_host[(size_t) ax] = extra_dirs[(size_t) ax];
            st.extra_s_host[(size_t) ax] = extra_scales[(size_t) ax];
        } else {
            st.extra_dirs_host[(size_t) ax].clear();
            st.extra_s_host[(size_t) ax].clear();
        }
    }
    st.meta.apply_target = apply_target;
    st.on_host = true;
    st.scale_host = 1.0f;
    st.scale2_host = 1.0f;
    if (!detail::upload_here(st, ops, err)) return false;
    const Tables& t = detail::here(st, ops.current_device());
    st.meta.home = t;
    st.meta.mode = mode;
    st.meta.first = first;
    st.meta.last = last;
    st.meta.n_embd = n_embd;
    st.meta.hc = hc;
    st.meta.rank = eff_rank;
    st.meta.steered.assign(s.size(), false);
    for (size_t l = 0; l < s.size(); ++l) {
        bool st_l = (s[l] != 0.0f) || (has_r2 && s2[l] != 0.0f);
        for (int ax = 0; ax < 4; ++ax) {
            if (!st.extra_s_host[(size_t) ax].empty() && st.extra_s_host[(size_t) ax][l] != 0.0f) st_l = true;
        }
        st.meta.steered[l] = st_l;
    }
    return true;
}

/// Upload a Rank-1 or Rank-2 vector built by the loader (`dir` n_layers * n_embd, `s` n_layers, optional `dir2`/`s2`). Starts ON.
template <class Ops>
inline bool upload(State& st, Ops& ops, const std::vector<float>& dir, const std::vector<float>& s,
                   const std::vector<float>& dir2, const std::vector<float>& s2,
                   int mode, int first, int last, int64_t n_embd, int64_t hc, std::string& err) {
    static const std::array<std::vector<float>, 4> kEmptyExtra{};
    return upload(st, ops, dir, s, dir2, s2, kEmptyExtra, kEmptyExtra, 0, mode, first, last, n_embd, hc, err);
}

/// Backward-compatible Rank-1 upload overload (`dir2 == nullptr` fast path).
template <class Ops>
inline bool upload(State& st, Ops& ops, const std::vector<float>& dir, const std::vector<float>& s, int mode, int first,
                   int last, int64_t n_embd, int64_t hc, std::string& err) {
    static const std::vector<float> kEmpty;
    return upload(st, ops, dir, s, kEmpty, kEmpty, mode, first, last, n_embd, hc, err);
}

/// A layer split: put the loaded vector's tables on the CURRENT device too.
template <class Ops>
inline bool replicate(State& st, Ops& ops, std::string& err) {
    return !st.loaded() || detail::upload_here(st, ops, err);
}

/// Bind an external device-visible 4-byte scale pointer (e.g. host-mapped RuntimeControlState::cvec_scale)
/// for the current device BEFORE SYCL graph capture. Passing nullptr restores the owned device buffer.
/// When Rank-2 is active and bind_scale2_ptr has not been explicitly bound, req_scale2 follows req_scale.
template <class Ops>
inline void bind_scale_ptr(State& st, Ops& ops, float* dev_scale_ptr) {
    if (!st.loaded()) return;
    const int d = ops.current_device();
    Tables& t = detail::here(st, d);
    if (t.dir == nullptr) return;
    t.req_scale = (dev_scale_ptr != nullptr) ? dev_scale_ptr : st.owned_req_scale[(size_t) d];
    if (dev_scale_ptr == nullptr) {
        st.ext_scale2_explicit[(size_t) d] = false;
        t.req_scale2 = st.owned_req_scale2[(size_t) d];
    } else if (t.dir2 != nullptr && !st.ext_scale2_explicit[(size_t) d]) {
        t.req_scale2 = dev_scale_ptr;
    }
    if (st.meta.home.dir == t.dir) {
        st.meta.home.req_scale = t.req_scale;
        st.meta.home.req_scale2 = t.req_scale2;
    }
}

/// Wave 10: bind an independent external 4-byte scale2 pointer (e.g. RuntimeControlState::cvec_scale2)
/// BEFORE SYCL graph capture. Passing nullptr restores the owned device buffer.
template <class Ops>
inline void bind_scale2_ptr(State& st, Ops& ops, float* dev_scale2_ptr) {
    if (!st.loaded()) return;
    const int d = ops.current_device();
    Tables& t = detail::here(st, d);
    if (t.dir == nullptr) return;
    if (dev_scale2_ptr != nullptr) {
        t.req_scale2 = dev_scale2_ptr;
        st.ext_scale2_explicit[(size_t) d] = true;
    } else {
        st.ext_scale2_explicit[(size_t) d] = false;
        t.req_scale2 = st.owned_req_scale2[(size_t) d];
    }
    if (st.meta.home.dir == t.dir) st.meta.home.req_scale2 = t.req_scale2;
}

/// The per-request switch, on every device that holds the vector.
template <class Ops>
inline void set_enabled(State& st, Ops& ops, bool on) {
    if (!st.loaded() || on == st.on_host) return;
    const int v = on ? 1 : 0;
    for (int d = 0; d < kMaxDevices; ++d) {   // every GPU that holds the tables
        if (st.devs[(size_t) d].on == nullptr) continue;
        ops.finish(d);   // nothing in flight may still read the flag
        ops.wait(d, ops.queue(d).memcpy(st.devs[(size_t) d].on, &v, sizeof(int)), "cvec_set_enabled");
    }
    st.on_host = on;
}

/// Phase 27 (R2) + Wave 10: continuous per-request scale update. Devices bound to host-mapped RuntimeControlState
/// need zero GPU synchronization or memcpy (their `on` stays 1 and `rs_mul == 0.0f` disables steering).
template <class Ops>
inline void set_scale(State& st, Ops& ops, float scale) {
    if (!st.loaded()) return;
    if (!std::isfinite(scale)) scale = 0.0f;
    const bool want_on = (scale != 0.0f);
    for (int d = 0; d < kMaxDevices; ++d) {
        Tables& t = st.devs[(size_t) d];
        if (t.dir == nullptr) continue;
        const bool ext_bound = (t.req_scale != nullptr && t.req_scale != st.owned_req_scale[(size_t) d]);
        if (ext_bound) continue;   // host already updated mapped RuntimeControlState::cvec_scale
        const int v = want_on ? 1 : 0;
        const bool need_on = (want_on != st.on_host);
        const bool need_sc = (scale != st.scale_host);
        const bool need_sc2 = (t.req_scale2 != nullptr && t.req_scale2 == st.owned_req_scale2[(size_t) d] && scale != st.scale2_host);
        if (!need_on && !need_sc && !need_sc2) continue;
        ops.finish(d);
        if (need_on && t.on != nullptr)
            ops.wait(d, ops.queue(d).memcpy(t.on, &v, sizeof(int)), "cvec_set_scale_on");
        if (need_sc && t.req_scale != nullptr)
            ops.wait(d, ops.queue(d).memcpy(t.req_scale, &scale, sizeof(float)), "cvec_set_scale");
        if (need_sc2)
            ops.wait(d, ops.queue(d).memcpy(t.req_scale2, &scale, sizeof(float)), "cvec_set_scale2");
    }
    st.on_host = want_on;
    st.scale_host = scale;
    st.scale2_host = scale;
}

/// Wave 10: independent 2nd-axis scale update (no-op on GPU when bound to host-mapped RuntimeControlState::cvec_scale2).
template <class Ops>
inline void set_scale2(State& st, Ops& ops, float scale2) {
    if (!st.loaded()) return;
    if (!std::isfinite(scale2)) scale2 = 0.0f;
    const bool want_on = (st.scale_host != 0.0f || scale2 != 0.0f);
    for (int d = 0; d < kMaxDevices; ++d) {
        Tables& t = st.devs[(size_t) d];
        if (t.dir == nullptr) continue;
        const bool ext_bound2 = (t.req_scale2 != nullptr && t.req_scale2 != st.owned_req_scale2[(size_t) d]);
        if (ext_bound2) continue;
        const int v = want_on ? 1 : 0;
        const bool need_on = (want_on != st.on_host);
        const bool need_sc2 = (t.req_scale2 != nullptr && scale2 != st.scale2_host);
        if (!need_on && !need_sc2) continue;
        ops.finish(d);
        if (need_on && t.on != nullptr)
            ops.wait(d, ops.queue(d).memcpy(t.on, &v, sizeof(int)), "cvec_set_scale2_on");
        if (need_sc2)
            ops.wait(d, ops.queue(d).memcpy(t.req_scale2, &scale2, sizeof(float)), "cvec_set_scale2");
    }
    st.on_host = want_on;
    st.scale2_host = scale2;
}

}  // namespace own::cvec_b70
