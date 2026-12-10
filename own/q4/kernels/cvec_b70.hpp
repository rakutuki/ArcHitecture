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
};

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

/// Layer `layer`'s vector on T tokens' residual stacks (`R + t * r_ld`, hc streams of n).  `t` is the calling device's tables.
inline sycl::event apply(sycl::queue& q, float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld,
                         const float* inj, int64_t inj_ld, bool write, const Tables& t, int mode, int n, int hc,
                         const float* row_scales = nullptr) {
    const bool aligned_2048 =
        (n == 2048) && ((r_ld & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(R) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(t.dir) & 15u) == 0u) &&
        (!write || (((bo_ld & 3) == 0) && ((reinterpret_cast<uintptr_t>(bo) & 15u) == 0u)));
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
    std::vector<bool> steered;    // host copy of s_l != 0
    Tables home;                  // the tables of the device that uploaded
};

class State {
public:
    bool loaded() const { return meta.home.dir != nullptr; }
    bool enabled() const { return loaded() && on_host && scale_host != 0.0f; }
    float scale() const { return loaded() && on_host ? scale_host : 0.0f; }

    Meta meta;
    bool on_host = false;
    float scale_host = 1.0f;
    std::array<Tables, kMaxDevices> devs{};
    std::array<float*, kMaxDevices> owned_req_scale{};
    std::vector<float> dir_host, s_host;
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
        if (t.dir == nullptr && t.s == nullptr && t.on == nullptr && owned_sc == nullptr) {
            t = Tables{};
            continue;
        }
        ops.free(d, t.dir);
        ops.free(d, t.s);
        ops.free(d, t.on);
        ops.free(d, owned_sc);
        owned_sc = nullptr;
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
    t.dir = sycl::malloc_device<float>(st.dir_host.size(), q.get_device(), q.get_context());
    t.s = sycl::malloc_device<float>(st.s_host.size(), q.get_device(), q.get_context());
    t.on = sycl::malloc_device<int>(1, q.get_device(), q.get_context());
    t.req_scale = sycl::malloc_device<float>(1, q.get_device(), q.get_context());
    if (!t.dir || !t.s || !t.on || !t.req_scale) {
        err = "control vector: device allocation failed";
        ops.free(d, t.dir);
        ops.free(d, t.s);
        ops.free(d, t.on);
        ops.free(d, t.req_scale);
        t = Tables{};
        st.owned_req_scale[(size_t) d] = nullptr;
        return false;
    }
    st.owned_req_scale[(size_t) d] = t.req_scale;
    q.memcpy(t.dir, st.dir_host.data(), st.dir_host.size() * sizeof(float));
    q.memcpy(t.s, st.s_host.data(), st.s_host.size() * sizeof(float));
    q.memcpy(t.on, &flag, sizeof(int));
    q.memcpy(t.req_scale, &sc, sizeof(float));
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

/// Upload a vector built by the loader (`dir` n_layers * n_embd, `s` n_layers).  Starts ON.
template <class Ops>
inline bool upload(State& st, Ops& ops, const std::vector<float>& dir, const std::vector<float>& s, int mode, int first,
                   int last, int64_t n_embd, int64_t hc, std::string& err) {
    if (n_embd < 1 || n_embd > (int64_t) kThreads * kMaxK) { err = "control vector: unsupported n_embd"; return false; }
    if (s.empty() || dir.size() != s.size() * (size_t) n_embd) { err = "control vector: bad table sizes"; return false; }
    detail::free_tables(st, ops);   // a new vector replaces the old one (free drains the queues first)
    st.dir_host = dir;
    st.s_host = s;
    st.on_host = true;
    st.scale_host = 1.0f;
    if (!detail::upload_here(st, ops, err)) return false;
    const Tables& t = detail::here(st, ops.current_device());
    st.meta.home = t;
    st.meta.mode = mode;
    st.meta.first = first;
    st.meta.last = last;
    st.meta.n_embd = n_embd;
    st.meta.hc = hc;
    st.meta.steered.assign(s.size(), false);
    for (size_t l = 0; l < s.size(); ++l) st.meta.steered[l] = s[l] != 0.0f;
    return true;
}

/// A layer split: put the loaded vector's tables on the CURRENT device too.
template <class Ops>
inline bool replicate(State& st, Ops& ops, std::string& err) {
    return !st.loaded() || detail::upload_here(st, ops, err);
}

/// Bind an external device-visible 4-byte scale pointer (e.g. host-mapped RuntimeControlState::cvec_scale)
/// for the current device BEFORE SYCL graph capture. Passing nullptr restores the owned device buffer.
template <class Ops>
inline void bind_scale_ptr(State& st, Ops& ops, float* dev_scale_ptr) {
    if (!st.loaded()) return;
    const int d = ops.current_device();
    Tables& t = detail::here(st, d);
    if (t.dir == nullptr) return;
    t.req_scale = (dev_scale_ptr != nullptr) ? dev_scale_ptr : st.owned_req_scale[(size_t) d];
    if (st.meta.home.dir == t.dir) st.meta.home.req_scale = t.req_scale;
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

/// Phase 27 (R2): continuous per-request scale update. Devices bound to host-mapped RuntimeControlState::cvec_scale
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
        if (!need_on && !need_sc) continue;
        ops.finish(d);
        if (need_on && t.on != nullptr)
            ops.wait(d, ops.queue(d).memcpy(t.on, &v, sizeof(int)), "cvec_set_scale_on");
        if (need_sc && t.req_scale != nullptr)
            ops.wait(d, ops.queue(d).memcpy(t.req_scale, &scale, sizeof(float)), "cvec_set_scale");
    }
    st.on_host = want_on;
    st.scale_host = scale;
}

}  // namespace own::cvec_b70
