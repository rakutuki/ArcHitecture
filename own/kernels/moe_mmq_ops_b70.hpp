// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/moe_mmq_ops_b70.hpp - ArcHitecture M5-1: the small steps around the prompt path's MoE products
// (src/prefill/moe_mmq.cpp): the expert blobs' gather into the products' layout, SwiGLU and the identity row map, on
// work-groups of 256.  Header only (SYCL 2020, no ggml-common.h): included by moe_mmq.cpp.
//
// Each writes the bytes (or, for swiglu, the floats) of the engine's kernel it replaces.  What is new against them:
//   * gather_native / gather_native_group: three straight copy loops with a 16-byte access each, no per-element branch on
//     which blob an index falls in; the group's launch is one work-group row an expert, the blobs' pointers a kernel
//     argument;
//   * swiglu: a work-group row a row of the product and a work-item an output, so no 64-bit division by n_ff per element;
//   * iota: work-groups of 256, the last one's surplus lanes idle.
// Rules as the other own/ kernels: functors, no lambdas; no barrier.
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace own::moe_mmq_ops_b70 {

constexpr int kWg = 256;
constexpr int kGatherMax = 16;   // the most experts one gather_native_group takes (strata::prefill::mmq::kGatherGroupMax)

namespace detail {
using u32x4 = uint32_t __attribute__((ext_vector_type(4)));   // one 16-byte access

struct GatherNativeKernel {
    const u32x4 *g, *u, *dn;
    u32x4 *gu, *dd;
    int64_t h, nd;
    void operator()(sycl::nd_item<1> it) const {
        const int64_t step = (int64_t) it.get_global_range(0), id = (int64_t) it.get_global_id(0);
        for (int64_t i = id; i < h; i += step) {   // gate and up halves of the product's input
            gu[i] = g[i];
            gu[h + i] = u[i];
        }
        for (int64_t i = id; i < nd; i += step) dd[i] = dn[i];
    }
};

struct Blobs {
    const u32x4* p[kGatherMax];
};
struct GatherGroupKernel {
    Blobs blobs;
    u32x4 *gu, *dd;
    int64_t h, nd, uo, dof, gs, ds;
    int first;
    void operator()(sycl::nd_item<2> it) const {
        const int q = first + (int) it.get_group(0);
        const u32x4* src = blobs.p[q];
        if (src == nullptr) return;   // an expert the products read where it is (no copy); uniform for the group
        u32x4* ab = gu + q * gs;
        u32x4* cd = dd + q * ds;
        const int64_t step = (int64_t) it.get_global_range(1), id = (int64_t) it.get_global_id(1);
        for (int64_t i = id; i < h; i += step) {
            ab[i] = src[i];
            ab[h + i] = src[uo + i];
        }
        for (int64_t i = id; i < nd; i += step) cd[i] = src[dof + i];
    }
};

struct SwigluKernel {
    const float* gu;
    float* h;
    int64_t n_ff;
    bool interleaved;
    float lim;
    void operator()(sycl::nd_item<2> it) const {
        const int64_t k = (int64_t) it.get_global_id(1);
        if (k >= n_ff) return;
        const int64_t r = (int64_t) it.get_group(0);
        const float* row = gu + r * 2 * n_ff;
        float g = interleaved ? row[2 * k] : row[k], u = interleaved ? row[2 * k + 1] : row[n_ff + k];
        if (lim > 0.0f) {   // strata::kernels::swiglu_clamp
            g = g < lim ? g : lim;
            u = u < -lim ? -lim : (u > lim ? lim : u);
        }
        h[r * n_ff + k] = g / (1.0f + sycl::exp(-g)) * u;
    }
};

struct IotaKernel {
    int32_t* dst;
    int64_t n;
    void operator()(sycl::nd_item<1> it) const {
        const int64_t i = (int64_t) it.get_global_id(0);
        if (i < n) dst[i] = (int32_t) i;
    }
};
}  // namespace detail

/// gate's and up's rows (gu_half_bytes each) then down's (d_bytes) copied to gu_dst (gate, then up) and d_dst; one kernel
/// of 16-byte copies on 256 lanes, or three memcpys where an address or size is not a multiple of 16.
inline void gather_native(sycl::queue& q, const void* gate, const void* up, size_t gu_half_bytes, const void* down,
                          size_t d_bytes, void* gu_dst, void* d_dst) {
    const auto a16 = [](const void* p) { return ((uintptr_t) p & 15) == 0; };
    if (!a16(gate) || !a16(up) || !a16(down) || !a16(gu_dst) || !a16(d_dst) || gu_half_bytes % 16 != 0 ||
        d_bytes % 16 != 0) {
        q.memcpy(gu_dst, gate, gu_half_bytes);
        q.memcpy(static_cast<uint8_t*>(gu_dst) + gu_half_bytes, up, gu_half_bytes);
        q.memcpy(d_dst, down, d_bytes);
        return;
    }
    using detail::u32x4;
    const int64_t h = (int64_t) (gu_half_bytes / 16), nd = (int64_t) (d_bytes / 16);
    const size_t groups = (size_t) std::max<int64_t>(1, std::min<int64_t>((std::max(h, nd) + kWg - 1) / kWg, 1024));
    const detail::GatherNativeKernel k{static_cast<const u32x4*>(gate), static_cast<const u32x4*>(up),
                                       static_cast<const u32x4*>(down), static_cast<u32x4*>(gu_dst),
                                       static_cast<u32x4*>(d_dst), h, nd};
    q.parallel_for(sycl::nd_range<1>(groups * kWg, kWg), k);
}

/// Experts first .. n - 1 of a group (blob[q]: nullptr = read where it is) each copied as gather_native does, into
/// gu_dst + q * gu_stride and d_dst + q * d_stride; its up rows at up_off and down rows at down_off of the blob.  false
/// (nothing launched) where the group is out of range or an address, size or stride is not a multiple of 16.
inline bool gather_native_group(sycl::queue& q, const uint8_t* const* blob, int first, int n, size_t up_off,
                                size_t gu_half_bytes, size_t down_off, size_t d_bytes, void* gu_dst, size_t gu_stride,
                                void* d_dst, size_t d_stride) {
    if (first < 0 || n <= first || n > kGatherMax) return false;
    uintptr_t a = (uintptr_t) gu_dst | (uintptr_t) d_dst | up_off | gu_half_bytes | down_off | d_bytes | gu_stride |
                  d_stride;
    for (int i = first; i < n; ++i) a |= (uintptr_t) blob[i];
    if (a % 16 != 0) return false;
    using detail::u32x4;
    detail::Blobs blobs{};
    for (int i = first; i < n; ++i) blobs.p[i] = reinterpret_cast<const u32x4*>(blob[i]);
    const int64_t h = (int64_t) (gu_half_bytes / 16), nd = (int64_t) (d_bytes / 16);
    const size_t ne = (size_t) (n - first),
                 groups = (size_t) std::max<int64_t>(1, std::min<int64_t>((std::max(h, nd) + kWg - 1) / kWg, 256));
    const detail::GatherGroupKernel k{blobs, static_cast<u32x4*>(gu_dst), static_cast<u32x4*>(d_dst), h, nd,
                                      (int64_t) (up_off / 16), (int64_t) (down_off / 16), (int64_t) (gu_stride / 16),
                                      (int64_t) (d_stride / 16), first};
    q.parallel_for(sycl::nd_range<2>({ne, groups * kWg}, {1, kWg}), k);
    return true;
}

/// h[r, k] = silu(gate) * up of the rows of gu [2 n_ff wide], interleaved (gate 2k, up 2k + 1) or split (gate k, up
/// n_ff + k), after the clamp of strata::kernels::swiglu_clamp when clamp_lim > 0.
inline void swiglu(sycl::queue& q, const float* gu, float* h, int64_t rows, int64_t n_ff, bool interleaved,
                   float clamp_lim) {
    if (rows <= 0 || n_ff <= 0) return;
    const size_t cols = (size_t) ((n_ff + kWg - 1) / kWg) * kWg;
    const detail::SwigluKernel k{gu, h, n_ff, interleaved, clamp_lim};
    q.parallel_for(sycl::nd_range<2>({(size_t) rows, cols}, {1, kWg}), k);
}

/// dst[i] = i for i < n.
inline void iota(sycl::queue& q, int32_t* dst, int64_t n) {
    if (n <= 0) return;
    const detail::IotaKernel k{dst, n};
    q.parallel_for(sycl::nd_range<1>((size_t) ((n + kWg - 1) / kWg) * kWg, kWg), k);
}

}  // namespace own::moe_mmq_ops_b70
