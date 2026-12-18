// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/ds4/kernels/cvec_ds4_b70.hpp - Xe2 SYCL 5120d Control Vector kernel for DeepSeek-V4.1 mHC 4-stream residuals.
//
// Mathematical contract (prevents 4x scale amplification and Sinkhorn stream imbalance):
//   1. Compute 4-stream mean h_bar[t, d] = (1 / HC) * sum_{s=0..HC-1} H[t, s, d].
//   2. In project mode (mode == 0), compute dot1 = <h_bar, v1> and (if Rank-2) dot2 = <h_bar, v2>.
//   3. Broadcast the exact same delta vector delta_v[t, d] uniformly to all HC streams:
//        H[t, s, d] += delta_v[t, d]  for all s in [0, HC).
//
// Strict SPIR-V ContractionOff == 0 discipline:
//   * NEVER use `#pragma clang fp contract(off)`.
//   * In-order SYCL queue only (`h.depends_on` never used).
#pragma once

#include <sycl/sycl.hpp>
#include <cstdint>
#include <string>

#include "ds4/runtime/cvec_tap_ds4.hpp"

namespace archi_own::ds4_sycl {

struct Ds4CvecDeviceState {
    bool loaded = false;
    int mode = 0;       // 0 = project, 1 = add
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

    bool upload(sycl::queue& q, const archi_own::ds4_cvec::Ds4CvecHostData& host, std::string& err) {
        release(q);
        if (!host.loaded) return true;
        const size_t n_elems = (size_t) host.n_layers * (size_t) host.n_embd;
        d_dir1 = sycl::malloc_device<float>(n_elems, q);
        if (!d_dir1) {
            err = "Ds4CvecDeviceState: VRAM OOM allocating dir1";
            return false;
        }
        q.memcpy(d_dir1, host.dir1.data(), n_elems * sizeof(float));
        if (host.rank >= 2 && host.dir2.size() == n_elems) {
            d_dir2 = sycl::malloc_device<float>(n_elems, q);
            if (!d_dir2) {
                sycl::free(d_dir1, q);
                d_dir1 = nullptr;
                err = "Ds4CvecDeviceState: VRAM OOM allocating dir2";
                return false;
            }
            q.memcpy(d_dir2, host.dir2.data(), n_elems * sizeof(float));
        }
        q.wait();
        loaded = true;
        mode = host.mode;
        first_layer = host.first_layer;
        last_layer = host.last_layer;
        n_layers = host.n_layers;
        n_embd = host.n_embd;
        rank = (d_dir2 != nullptr) ? 2 : 1;
        scale2_ratio = host.scale2_ratio;
        summary = host.info_summary();
        h_s1 = host.s1;
        h_s2 = host.s2;
        return true;
    }

    void release(sycl::queue& q) noexcept {
        if (d_dir1) {
            sycl::free(d_dir1, q);
            d_dir1 = nullptr;
        }
        if (d_dir2) {
            sycl::free(d_dir2, q);
            d_dir2 = nullptr;
        }
        h_s1.clear();
        h_s2.clear();
        loaded = false;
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
};

namespace detail_cvec {

struct Ds4Mhc4CvecKernel {
    float* H;             // [T, HC, D]
    const float* v1;      // [D]
    const float* v2;      // [D] or nullptr
    uint32_t T;
    uint32_t HC;
    uint32_t D;
    int mode;             // 0 = project, 1 = add
    float sv1;
    float req_s1;
    float sv2;
    float req_s2;
    sycl::local_accessor<float, 1> smem;  // [32]: [0..15] for dot1, [16..31] for dot2

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t t = (uint32_t) it.get_group(0);
        if (t >= T) return;
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        const uint32_t lsz = (uint32_t) it.get_local_range(0);  // 256 (16 subgroups of 16)
        const bool steer1 = (v1 != nullptr) && (sv1 != 0.0f) && (req_s1 != 0.0f);
        const bool steer2 = (v2 != nullptr) && (sv2 != 0.0f) && (req_s2 != 0.0f);
        if (!steer1 && !steer2) return;

        float* H_t = H + (size_t) t * HC * D;
        const float inv_hc = 1.0f / (float) HC;

        float dot1 = 0.0f;
        float dot2 = 0.0f;
        if (mode == 0) {
            for (uint32_t d = lid; d < D; d += lsz) {
                float hbar = 0.0f;
                for (uint32_t s = 0; s < HC; ++s) {
                    hbar += H_t[(size_t) s * D + d];
                }
                hbar *= inv_hc;
                if (steer1) dot1 += hbar * v1[d];
                if (steer2) dot2 += hbar * v2[d];
            }
            auto sg = it.get_sub_group();
            const uint32_t sg_id = (uint32_t) sg.get_group_linear_id();
            const uint32_t lane = (uint32_t) sg.get_local_linear_id();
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
                const uint32_t nsg = lsz / 16u;
                if (steer1) {
                    float tot1 = 0.0f;
                    for (uint32_t k = 0; k < nsg; ++k) tot1 += smem[k];
                    smem[0] = tot1;
                }
                if (steer2) {
                    float tot2 = 0.0f;
                    for (uint32_t k = 0; k < nsg; ++k) tot2 += smem[16u + k];
                    smem[16u] = tot2;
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
            if (steer1) delta += c1 * v1[d];
            if (steer2) delta += c2 * v2[d];
            for (uint32_t s = 0; s < HC; ++s) {
                H_t[(size_t) s * D + d] += delta;
            }
        }
    }
};

}  // namespace detail_cvec

inline void launch_ds4_mhc4_cvec_apply(sycl::queue& q, float* d_H, uint32_t layer, uint32_t tc,
                                       uint32_t hc, uint32_t D, const Ds4CvecDeviceState& st,
                                       float req_s1, float req_s2) {
    if (!st.loaded || tc == 0u || layer >= st.n_layers) return;
    const float sv1 = (layer < st.h_s1.size()) ? st.h_s1[layer] : 0.0f;
    const float sv2 = (st.d_dir2 != nullptr && layer < st.h_s2.size()) ? st.h_s2[layer] : 0.0f;
    const bool steer1 = (st.d_dir1 != nullptr) && (sv1 != 0.0f) && (req_s1 != 0.0f);
    const bool steer2 = (st.d_dir2 != nullptr) && (sv2 != 0.0f) && (req_s2 != 0.0f);
    if (!steer1 && !steer2) return;

    const float* v1 = steer1 ? (st.d_dir1 + (size_t) layer * D) : nullptr;
    const float* v2 = steer2 ? (st.d_dir2 + (size_t) layer * D) : nullptr;
    constexpr size_t kWg = 256u;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(32u), h);
        h.parallel_for(sycl::nd_range<1>((size_t) tc * kWg, kWg),
                       detail_cvec::Ds4Mhc4CvecKernel{
                           d_H, v1, v2, tc, hc, D, st.mode, sv1, req_s1, sv2, req_s2, smem});
    });
}

}  // namespace archi_own::ds4_sycl
