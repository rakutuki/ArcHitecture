// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/m5/kernels/cvec_m5_b70.hpp - Xe2 SYCL 3072d x 3-stream Wide Residual Control Vector kernel for Mistral 5 Nano.
//
// Mathematical contract (applied at every block end `l_out`):
//   * OFF: zero kernel launches, 0-ULP identical, 0 B resident VRAM.
//   * ON (project, mode == 0): single-pass per-stream Rank-1 / Rank-2 orthogonal projection:
//       For each token t and each stream s in {0, 1, 2}:
//         h_s' = h_s - (sv1 * req_s1) * <h_s, u1> * u1 - (sv2 * req_s2) * <h_s, u2> * u2
//   * ON (add, mode == 1): single-pass per-stream Rank-1 / Rank-2 vector addition:
//       h_s' = h_s + (sv1 * req_s1) * v1 + (sv2 * req_s2) * v2
//
// Strict invariants:
//   * Zero `#pragma clang fp contract(off)` (ContractionOff == 0).
//   * In-order SYCL queue only (never uses `h.depends_on`).
#pragma once

#include <sycl/sycl.hpp>
#include <cstdint>
#include <string>
#include <vector>

#include "../runtime/cvec_tap_m5.hpp"

namespace archi_own::m5_sycl {

struct M5CvecDeviceState {
    bool loaded = false;
    int mode = 0;          // 0 = project, 1 = add
    int apply_target = 0;  // 0 = block_end (3-stream), 1 = branch_writes (1-stream before hc_write)
    int first_layer = 0;
    int last_layer = -1;
    uint32_t n_layers = 0u;
    uint32_t n_embd = 0u;
    int rank = 1;
    float scale2_ratio = 1.0f;
    std::string summary = "off";

    float* d_dir1 = nullptr;    // [n_layers, n_embd]
    float* d_dir2 = nullptr;    // [n_layers, n_embd] (nullptr when rank == 1)
    std::vector<float> h_s1;    // [n_layers]
    std::vector<float> h_s2;    // [n_layers]
    std::vector<float> h_s_mixer1;  // [n_layers] branch_writes mixer scale axis 1
    std::vector<float> h_s_mixer2;  // [n_layers] branch_writes mixer scale axis 2
    std::vector<float> h_s_ffn1;    // [n_layers] branch_writes ffn/moe scale axis 1
    std::vector<float> h_s_ffn2;    // [n_layers] branch_writes ffn/moe scale axis 2

    bool upload(sycl::queue& q, const archi_own::m5_cvec::M5CvecHostData& host, std::string& err) {
        release(q);
        if (!host.loaded) return true;
        const size_t n_elems = (size_t) host.n_layers * (size_t) host.n_embd;
        d_dir1 = sycl::malloc_device<float>(n_elems, q);
        if (!d_dir1) {
            err = "M5CvecDeviceState: VRAM OOM allocating dir1";
            return false;
        }
        q.memcpy(d_dir1, host.dir1.data(), n_elems * sizeof(float));
        if (host.rank >= 2 && host.dir2.size() == n_elems) {
            d_dir2 = sycl::malloc_device<float>(n_elems, q);
            if (!d_dir2) {
                sycl::free(d_dir1, q);
                d_dir1 = nullptr;
                err = "M5CvecDeviceState: VRAM OOM allocating dir2";
                return false;
            }
            q.memcpy(d_dir2, host.dir2.data(), n_elems * sizeof(float));
        }
        q.wait();
        loaded = true;
        mode = host.mode;
        apply_target = host.apply_target;
        first_layer = host.first_layer;
        last_layer = host.last_layer;
        n_layers = host.n_layers;
        n_embd = host.n_embd;
        rank = (d_dir2 != nullptr) ? 2 : 1;
        scale2_ratio = host.scale2_ratio;
        summary = host.info_summary();
        h_s1 = host.s1;
        h_s2 = host.s2;
        h_s_mixer1 = host.s_mixer1;
        h_s_mixer2 = host.s_mixer2;
        h_s_ffn1 = host.s_ffn1;
        h_s_ffn2 = host.s_ffn2;
        return true;
    }

    void release(sycl::queue& q) noexcept {
        if (d_dir1) { sycl::free(d_dir1, q); d_dir1 = nullptr; }
        if (d_dir2) { sycl::free(d_dir2, q); d_dir2 = nullptr; }
        h_s1.clear();
        h_s2.clear();
        h_s_mixer1.clear();
        h_s_mixer2.clear();
        h_s_ffn1.clear();
        h_s_ffn2.clear();
        loaded = false;
        apply_target = 0;
        rank = 1;
        first_layer = 0;
        last_layer = -1;
        summary = "off";
    }

    bool layer_active(uint32_t layer, float req_s1, float req_s2) const noexcept {
        if (!loaded || layer >= n_layers) return false;
        const bool a1 = (layer < h_s1.size()) && (h_s1[layer] != 0.0f) && (req_s1 != 0.0f);
        const bool a2 = (d_dir2 != nullptr) && (layer < h_s2.size()) && (h_s2[layer] != 0.0f) && (req_s2 != 0.0f);
        return a1 || a2;
    }

    bool mixer_active(uint32_t layer, float req_s1, float req_s2) const noexcept {
        if (!loaded || apply_target != archi_own::m5_cvec::kCvecTargetBranchWrites || layer >= n_layers) return false;
        const bool a1 = (layer < h_s_mixer1.size()) && (h_s_mixer1[layer] != 0.0f) && (req_s1 != 0.0f);
        const bool a2 = (d_dir2 != nullptr) && (layer < h_s_mixer2.size()) && (h_s_mixer2[layer] != 0.0f) && (req_s2 != 0.0f);
        return a1 || a2;
    }

    bool ffn_active(uint32_t layer, float req_s1, float req_s2) const noexcept {
        if (!loaded || apply_target != archi_own::m5_cvec::kCvecTargetBranchWrites || layer >= n_layers) return false;
        const bool a1 = (layer < h_s_ffn1.size()) && (h_s_ffn1[layer] != 0.0f) && (req_s1 != 0.0f);
        const bool a2 = (d_dir2 != nullptr) && (layer < h_s_ffn2.size()) && (h_s_ffn2[layer] != 0.0f) && (req_s2 != 0.0f);
        return a1 || a2;
    }
};

namespace detail_m5_cvec {

/// 1 work-group (256 work-items = 16 subgroups of 16) per (token t, stream s) pair.
/// Single-pass dot + Rank-2 update independently on each stream s in {0, 1, 2}.
struct M5PerStreamCvecKernel {
    float* H;             // [T, n_stream, D]
    const float* v1;      // [D]
    const float* v2;      // [D] or nullptr
    uint32_t total_rows;  // T * n_stream
    uint32_t D;
    int mode;             // 0 = project, 1 = add
    float sv1;
    float req_s1;
    float sv2;
    float req_s2;
    sycl::local_accessor<float, 1> smem;  // [32]: [0..15] dot1, [16..31] dot2

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t row_id = (uint32_t) it.get_group(0);
        if (row_id >= total_rows) return;
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);  // 256
        const bool steer1 = (v1 != nullptr) && (sv1 != 0.0f) && (req_s1 != 0.0f);
        const bool steer2 = (v2 != nullptr) && (sv2 != 0.0f) && (req_s2 != 0.0f);
        if (!steer1 && !steer2) return;

        float* hs = H + (size_t) row_id * D;
        float dot1 = 0.0f, dot2 = 0.0f;

        if (mode == 0) {
            for (uint32_t d = lid; d < D; d += lsz) {
                const float x = hs[d];
                if (steer1) dot1 = sycl::fma(x, v1[d], dot1);
                if (steer2) dot2 = sycl::fma(x, v2[d], dot2);
            }
            auto sg = it.get_sub_group();
            const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
            const uint32_t lane = (uint32_t) sg.get_local_linear_id();
            const uint32_t nsg = lsz / 16u;
            if (steer1) {
                dot1 = sycl::reduce_over_group(sg, dot1, sycl::plus<float>());
                if (lane == 0u) smem[sg_id] = dot1;
            }
            if (steer2) {
                dot2 = sycl::reduce_over_group(sg, dot2, sycl::plus<float>());
                if (lane == 0u) smem[16u + sg_id] = dot2;
            }
            sycl::group_barrier(it.get_group());
            if (lid == 0u) {
                if (steer1) {
                    float tot = 0.0f;
                    for (uint32_t k = 0; k < nsg; ++k) tot += smem[k];
                    smem[0] = tot;
                }
                if (steer2) {
                    float tot = 0.0f;
                    for (uint32_t k = 0; k < nsg; ++k) tot += smem[16u + k];
                    smem[16u] = tot;
                }
            }
            sycl::group_barrier(it.get_group());
            if (steer1) dot1 = smem[0];
            if (steer2) dot2 = smem[16u];
        }

        const float c1 = steer1 ? (mode == 0 ? (-dot1 * sv1 * req_s1) : (sv1 * req_s1)) : 0.0f;
        const float c2 = steer2 ? (mode == 0 ? (-dot2 * sv2 * req_s2) : (sv2 * req_s2)) : 0.0f;

        for (uint32_t d = lid; d < D; d += lsz) {
            float delta = 0.0f;
            if (steer1) delta = sycl::fma(c1, v1[d], delta);
            if (steer2) delta = sycl::fma(c2, v2[d], delta);
            hs[d] += delta;
        }
    }
};

struct M5PerStreamCvecPtrKernel {
    float* H;                  // [T, n_stream, D]
    const float* v1;           // [D]
    const float* v2;           // [D] or nullptr
    const float* d_req_scales; // [2]: {req_s1, req_s2}
    uint32_t total_rows;       // T * n_stream
    uint32_t D;
    int mode;                  // 0 = project, 1 = add
    float sv1;
    float sv2;
    sycl::local_accessor<float, 1> smem;  // [32]

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t row_id = (uint32_t) it.get_group(0);
        if (row_id >= total_rows) return;
        const float req_s1 = d_req_scales[0];
        const float req_s2 = d_req_scales[1];
        const bool steer1 = (v1 != nullptr) && (sv1 != 0.0f) && (req_s1 != 0.0f);
        const bool steer2 = (v2 != nullptr) && (sv2 != 0.0f) && (req_s2 != 0.0f);
        if (!steer1 && !steer2) return;

        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);
        float* hs = H + (size_t) row_id * D;
        float dot1 = 0.0f, dot2 = 0.0f;

        if (mode == 0) {
            for (uint32_t d = lid; d < D; d += lsz) {
                const float x = hs[d];
                if (steer1) dot1 = sycl::fma(x, v1[d], dot1);
                if (steer2) dot2 = sycl::fma(x, v2[d], dot2);
            }
            auto sg = it.get_sub_group();
            const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
            const uint32_t lane = (uint32_t) sg.get_local_linear_id();
            const uint32_t nsg = lsz / 16u;
            if (steer1) {
                dot1 = sycl::reduce_over_group(sg, dot1, sycl::plus<float>());
                if (lane == 0u) smem[sg_id] = dot1;
            }
            if (steer2) {
                dot2 = sycl::reduce_over_group(sg, dot2, sycl::plus<float>());
                if (lane == 0u) smem[16u + sg_id] = dot2;
            }
            sycl::group_barrier(it.get_group());
            if (lid == 0u) {
                if (steer1) {
                    float tot = 0.0f;
                    for (uint32_t k = 0; k < nsg; ++k) tot += smem[k];
                    smem[0] = tot;
                }
                if (steer2) {
                    float tot = 0.0f;
                    for (uint32_t k = 0; k < nsg; ++k) tot += smem[16u + k];
                    smem[16u] = tot;
                }
            }
            sycl::group_barrier(it.get_group());
            if (steer1) dot1 = smem[0];
            if (steer2) dot2 = smem[16u];
        }

        const float c1 = steer1 ? (mode == 0 ? (-dot1 * sv1 * req_s1) : (sv1 * req_s1)) : 0.0f;
        const float c2 = steer2 ? (mode == 0 ? (-dot2 * sv2 * req_s2) : (sv2 * req_s2)) : 0.0f;

        for (uint32_t d = lid; d < D; d += lsz) {
            float delta = 0.0f;
            if (steer1) delta = sycl::fma(c1, v1[d], delta);
            if (steer2) delta = sycl::fma(c2, v2[d], delta);
            hs[d] += delta;
        }
    }
};

}  // namespace detail_m5_cvec

inline void launch_m5_cvec_apply(sycl::queue& q, float* d_H, uint32_t layer, uint32_t tc,
                                 uint32_t n_stream, uint32_t D, const M5CvecDeviceState& st,
                                 float req_s1, float req_s2) {
    if (!st.loaded || tc == 0u || layer >= st.n_layers) return;
    const float sv1 = (layer < st.h_s1.size()) ? st.h_s1[layer] : 0.0f;
    const float sv2 = (st.d_dir2 != nullptr && layer < st.h_s2.size()) ? st.h_s2[layer] : 0.0f;
    const bool steer1 = (st.d_dir1 != nullptr) && (sv1 != 0.0f) && (req_s1 != 0.0f);
    const bool steer2 = (st.d_dir2 != nullptr) && (sv2 != 0.0f) && (req_s2 != 0.0f);
    if (!steer1 && !steer2) return;

    const float* v1 = steer1 ? (st.d_dir1 + (size_t) layer * D) : nullptr;
    const float* v2 = steer2 ? (st.d_dir2 + (size_t) layer * D) : nullptr;
    const uint32_t total_rows = tc * n_stream;
    constexpr size_t kWg = 256u;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(32u), h);
        h.parallel_for(sycl::nd_range<1>((size_t) total_rows * kWg, kWg),
                       detail_m5_cvec::M5PerStreamCvecKernel{
                           d_H, v1, v2, total_rows, D, st.mode, sv1, req_s1, sv2, req_s2, smem});
    });
}

inline void launch_m5_cvec_apply_ptr(sycl::queue& q, float* d_H, uint32_t layer, uint32_t tc,
                                     uint32_t n_stream, uint32_t D, const M5CvecDeviceState& st,
                                     const float* d_req_scales) {
    if (!st.loaded || tc == 0u || layer >= st.n_layers) return;
    const float sv1 = (layer < st.h_s1.size()) ? st.h_s1[layer] : 0.0f;
    const float sv2 = (st.d_dir2 != nullptr && layer < st.h_s2.size()) ? st.h_s2[layer] : 0.0f;
    if ((st.d_dir1 == nullptr || sv1 == 0.0f) && (st.d_dir2 == nullptr || sv2 == 0.0f)) return;
    const float* v1 = (st.d_dir1 != nullptr && sv1 != 0.0f) ? (st.d_dir1 + (size_t) layer * D) : nullptr;
    const float* v2 = (st.d_dir2 != nullptr && sv2 != 0.0f) ? (st.d_dir2 + (size_t) layer * D) : nullptr;
    const uint32_t total_rows = tc * n_stream;
    constexpr size_t kWg = 256u;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(32u), h);
        h.parallel_for(sycl::nd_range<1>((size_t) total_rows * kWg, kWg),
                       detail_m5_cvec::M5PerStreamCvecPtrKernel{
                           d_H, v1, v2, d_req_scales, total_rows, D, st.mode, sv1, sv2, smem});
    });
}

/// Single-stream [tc, D] branch-write projection/addition before `hc_write` (reuses M5PerStreamCvecKernel, 0 new SPIR-V).
inline void launch_m5_cvec_apply_branch(sycl::queue& q, float* d_y, uint32_t layer, uint32_t tc,
                                        uint32_t D, const M5CvecDeviceState& st, bool is_ffn,
                                        float req_s1, float req_s2) {
    if (!st.loaded || tc == 0u || layer >= st.n_layers ||
        st.apply_target != archi_own::m5_cvec::kCvecTargetBranchWrites) {
        return;
    }
    const auto& s1v = is_ffn ? st.h_s_ffn1 : st.h_s_mixer1;
    const auto& s2v = is_ffn ? st.h_s_ffn2 : st.h_s_mixer2;
    const float sv1 = (layer < s1v.size()) ? s1v[layer] : 0.0f;
    const float sv2 = (st.d_dir2 != nullptr && layer < s2v.size()) ? s2v[layer] : 0.0f;
    const bool steer1 = (st.d_dir1 != nullptr) && (sv1 != 0.0f) && (req_s1 != 0.0f);
    const bool steer2 = (st.d_dir2 != nullptr) && (sv2 != 0.0f) && (req_s2 != 0.0f);
    if (!steer1 && !steer2) return;

    const float* v1 = steer1 ? (st.d_dir1 + (size_t) layer * D) : nullptr;
    const float* v2 = steer2 ? (st.d_dir2 + (size_t) layer * D) : nullptr;
    constexpr size_t kWg = 256u;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(32u), h);
        h.parallel_for(sycl::nd_range<1>((size_t) tc * kWg, kWg),
                       detail_m5_cvec::M5PerStreamCvecKernel{
                           d_y, v1, v2, tc, D, st.mode, sv1, req_s1, sv2, req_s2, smem});
    });
}

/// Graph-safe single-stream [tc, D] branch-write projection/addition reading request scales from `d_req_scales`.
inline void launch_m5_cvec_apply_branch_ptr(sycl::queue& q, float* d_y, uint32_t layer, uint32_t tc,
                                            uint32_t D, const M5CvecDeviceState& st, bool is_ffn,
                                            const float* d_req_scales) {
    if (!st.loaded || tc == 0u || layer >= st.n_layers ||
        st.apply_target != archi_own::m5_cvec::kCvecTargetBranchWrites) {
        return;
    }
    const auto& s1v = is_ffn ? st.h_s_ffn1 : st.h_s_mixer1;
    const auto& s2v = is_ffn ? st.h_s_ffn2 : st.h_s_mixer2;
    const float sv1 = (layer < s1v.size()) ? s1v[layer] : 0.0f;
    const float sv2 = (st.d_dir2 != nullptr && layer < s2v.size()) ? s2v[layer] : 0.0f;
    if ((st.d_dir1 == nullptr || sv1 == 0.0f) && (st.d_dir2 == nullptr || sv2 == 0.0f)) return;
    const float* v1 = (st.d_dir1 != nullptr && sv1 != 0.0f) ? (st.d_dir1 + (size_t) layer * D) : nullptr;
    const float* v2 = (st.d_dir2 != nullptr && sv2 != 0.0f) ? (st.d_dir2 + (size_t) layer * D) : nullptr;
    constexpr size_t kWg = 256u;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(32u), h);
        h.parallel_for(sycl::nd_range<1>((size_t) tc * kWg, kWg),
                       detail_m5_cvec::M5PerStreamCvecPtrKernel{
                           d_y, v1, v2, d_req_scales, tc, D, st.mode, sv1, sv2, smem});
    });
}

}  // namespace archi_own::m5_sycl
