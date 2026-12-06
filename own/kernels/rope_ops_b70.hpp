// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/rope_ops_b70.hpp - ArcHitecture Phase 16 Track K3: the two RoPE kernels of src/kernels/xe/rope.cpp for the Arc
// Pro B70 (Xe2): the NEOX partial rotation over a host-built cos/sin table (rope_neox_apply) and the pinned ggml text IMRoPE
// (native_rope_apply: float32 angle, optional table, optional YaRN).  Header only (SYCL 2020), zero strata/* or src/* includes:
// the few small helpers they need (mrope_pos, rope_tab_cs, rope_yarn_ramp, rope_scaled_angle, rope_cos_sin, rope_neox_pair)
// are transcribed expression for expression, so every output is the engine's bit (0-ULP, tests/m16_k3_rope_gemv_parity.cpp).
//
// SPIR-V RULE: this header (and every Track K3 header) has NO `#pragma clang fp`.  A `contract(off)` would put
// `OpExecutionMode ContractionOff` in the device image and Intel IGC then expands `OpenCL.std pow` without FMA, which breaks
// RoPE pair = 2, 3 by 1 ULP (see qsa_ops_b70.hpp).  The kernels are compiled in the including TU exactly as the engine's were.
//
// The kernels return the event; the caller (rope.cpp) waits when it has no stream.  Table / M-RoPE pointers are arguments (the
// engine's per-device registry stays in rope.cpp).
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace own::rope_ops_b70 {

// strata::kernels::RopeKernelArgs (the float32 constants of the analytic rotation; the defaults are the identity)
struct KernelArgs {
    float freq_scale = 1.0f;
    float corr_low = 0.0f;
    float corr_high = 0.0f;
    float ext_factor = 0.0f;
    float attn_factor = 1.0f;
};

// strata::kernels::RopeTab (the session's float64 table, [max_pos][32] cos and sin; null cos = none)
struct Tab {
    const float* cos = nullptr;
    const float* sin = nullptr;
    int max_pos = 0;
};

// ggml rope_multi, is_imrope, sectors 11/11/10/0: for pairs 0..31 the stream is pair % 3 of the (t, h, w) triple.
inline int mrope_pos(const int32_t* tab, int pos, int pair) {
    return tab ? tab[(std::size_t) pos * 3 + pair % 3] : pos;
}

inline bool tab_cs(const Tab& t, int p, int pair, float& c, float& s) {
    if (t.cos == nullptr || p < 0 || p >= t.max_pos) return false;
    c = t.cos[(std::size_t) p * 32 + pair];
    s = t.sin[(std::size_t) p * 32 + pair];
    return true;
}

// ggml-cuda rope_yarn_ramp over the pair index
inline float yarn_ramp(float low, float high, int pair) {
    const float y = ((float) pair - low) / (high - low > 0.001f ? high - low : 0.001f);
    const float clamped = y < 0.0f ? 0.0f : (y > 1.0f ? 1.0f : y);
    return 1.0f - clamped;
}

inline void scaled_angle(float theta_extrap, float freq_scale, float corr_low, float corr_high, float ext_factor,
                         float mscale_in, int pair, float& cos_out, float& sin_out) {
    float theta = freq_scale * theta_extrap;
    float mscale = mscale_in;
    if (ext_factor != 0.0f) {
        const float ramp_mix = yarn_ramp(corr_low, corr_high, pair) * ext_factor;
        theta = theta * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * sycl::log(1.0f / freq_scale);
    }
    cos_out = sycl::cos(theta) * mscale;
    sin_out = sycl::sin(theta) * mscale;
}

inline void cos_sin(float theta, bool scaled, const KernelArgs& a, int pair, float& c, float& s) {
    if (!scaled) {
        c = sycl::cos(theta);
        s = sycl::sin(theta);
        return;
    }
    scaled_angle(theta, a.freq_scale, a.corr_low, a.corr_high, a.ext_factor, a.attn_factor, pair, c, s);
}

inline void neox_pair(float a, float b, float c, float s, float& oa, float& ob) {
    oa = a * c - b * s;
    ob = a * s + b * c;
}

// rope_neox_apply: one work-item per row (the tail copy and the rotation of a row never race).  `mtab` is the current device's
// M-RoPE table (or null).
inline sycl::event rope_neox_apply_b70(sycl::queue& q, const float* x, float* out, int64_t rows, int head_dim, int n_rot,
                                       const float* cos_tab, const float* sin_tab, const int* pos, const int32_t* mtab) {
    return q.parallel_for(sycl::range<1>((size_t) rows), [=](sycl::id<1> id) {
        const int64_t r = (int64_t) id[0];
        const int half = n_rot / 2;
        const float* xr = x + r * head_dim;
        float* orow = out + r * head_dim;
        for (int d = n_rot; d < head_dim; ++d) orow[d] = xr[d];      // the PARTIAL rotation's untouched tail
        for (int i = 0; i < half; ++i) {
            const size_t toff = (size_t) mrope_pos(mtab, pos[r], i) * half;   // the image path's per-pair position
            neox_pair(xr[i], xr[half + i], cos_tab[toff + i], sin_tab[toff + i], orow[i], orow[half + i]);
        }
    });
}

// native_rope_apply: (rows x width/2) work-items, one rotated pair (or one copied tail pair) each.  theta_scale is the host's
// float powf(freq_base, -2 / n_rot); `scaled` is the same for every work-item.
inline sycl::event native_rope_apply_b70(sycl::queue& q, const float* x, float* out, int rows, int head_dim, int n_rot,
                                         const int* positions, const int32_t* mtab, float theta_scale, bool scaled,
                                         const KernelArgs& ka, const Tab& tab) {
    const int width = head_dim;
    return q.parallel_for(sycl::range<2>((size_t) rows, (size_t) width / 2), [=](sycl::id<2> id) {
        const int row = (int) id[0], pair = (int) id[1];
        const size_t start = size_t(row) * width;
        if (pair >= n_rot / 2) {
            if (x != out) {
                out[start + 2 * pair] = x[start + 2 * pair];
                out[start + 2 * pair + 1] = x[start + 2 * pair + 1];
            }
            return;
        }
        const int p = mrope_pos(mtab, positions[row], pair);
        float c, s;
        if (!tab_cs(tab, p, pair, c, s))
            cos_sin((float) p * sycl::pow(theta_scale, float(pair)), scaled, ka, pair, c, s);
        const float a = x[start + pair], b = x[start + pair + n_rot / 2];
        out[start + pair] = a * c - b * s;
        out[start + pair + n_rot / 2] = a * s + b * c;
    });
}

}  // namespace own::rope_ops_b70
