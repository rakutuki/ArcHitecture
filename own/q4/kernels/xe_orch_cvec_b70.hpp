// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/kernels/xe_orch_cvec_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// own/kernels/xe_orch_cvec_b70.hpp - ArcHitecture Phase 18 Batch 2D: the host-side orchestration of the Xe control vector (the one
// process-wide State behind the per-device tables, upload / replicate / switch, the apply launch with its wait-unless-streamed rule),
// free of any engine header.  `Ops` is the engine runtime (current_device, queue, free, finish, finish_queue, wait, and
// `stream(void*)` for the apply's queue).  Pure MIT, header only (SYCL 2020).  Includes exactly the kernel header the old cvec.cpp did.
#pragma once

#include <sycl/sycl.hpp>

#include "../../kernels/xe_shim_helpers_b70.hpp"
#include "cvec_b70.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace own::xe_orch::cvec {

namespace own_cv = ::own::cvec_b70;
namespace sh = ::own::xe_shim;

inline own_cv::State g_state;   // the loaded vector, its host copies and every device's tables

template <class Ops>
inline own_cv::Tables tables(Ops& ops) { return own_cv::tables(g_state, ops); }

template <class Ops>
inline bool upload(Ops& ops, const std::vector<float>& dir, const std::vector<float>& s, int mode, int first, int last, int64_t n_embd,
                   int64_t hc, std::string& err) {
    return own_cv::upload(g_state, ops, dir, s, mode, first, last, n_embd, hc, err);
}

template <class Ops>
inline bool upload(Ops& ops, const std::vector<float>& dir, const std::vector<float>& s,
                   const std::vector<float>& dir2, const std::vector<float>& s2,
                   int mode, int first, int last, int64_t n_embd, int64_t hc, std::string& err) {
    return own_cv::upload(g_state, ops, dir, s, dir2, s2, mode, first, last, n_embd, hc, err);
}

template <class Ops>
inline bool upload(Ops& ops, const std::vector<float>& dir, const std::vector<float>& s,
                   const std::vector<float>& dir2, const std::vector<float>& s2,
                   const std::array<std::vector<float>, 4>& extra_dirs,
                   const std::array<std::vector<float>, 4>& extra_scales,
                   int apply_target,
                   int mode, int first, int last, int64_t n_embd, int64_t hc, std::string& err) {
    return own_cv::upload(g_state, ops, dir, s, dir2, s2, extra_dirs, extra_scales, apply_target, mode, first, last, n_embd, hc, err);
}

template <class Ops>
inline bool replicate(Ops& ops, std::string& err) { return own_cv::replicate(g_state, ops, err); }

template <class Ops>
inline void set_enabled(Ops& ops, bool on) { own_cv::set_enabled(g_state, ops, on); }

template <class Ops>
inline void set_scale(Ops& ops, float scale) { own_cv::set_scale(g_state, ops, scale); }

template <class Ops>
inline void set_scale2(Ops& ops, float scale2) { own_cv::set_scale2(g_state, ops, scale2); }

template <class Ops>
inline void bind_scale_ptr(Ops& ops, float* dev_scale_ptr) { own_cv::bind_scale_ptr(g_state, ops, dev_scale_ptr); }

template <class Ops>
inline void bind_scale2_ptr(Ops& ops, float* dev_scale2_ptr) { own_cv::bind_scale2_ptr(g_state, ops, dev_scale2_ptr); }

inline bool enabled() { return g_state.enabled(); }
inline float scale() { return g_state.scale(); }
inline float scale2() { return g_state.scale2(); }
inline int rank() { return g_state.rank(); }

/// The public view (the engine's Cvec) of the state: the uploading device's pointers and the loader's meta.
template <class V>
inline void fill_view(V& v) {
    const own_cv::Meta& m = g_state.meta;
    v.dir = m.home.dir;
    v.s = m.home.s;
    v.on = m.home.on;
    v.req_scale = m.home.req_scale;
    if constexpr (requires { v.dir2; }) v.dir2 = m.home.dir2;
    if constexpr (requires { v.s2; }) v.s2 = m.home.s2;
    if constexpr (requires { v.req_scale2; }) v.req_scale2 = m.home.req_scale2;
    if constexpr (requires { v.dir_extra; }) {
        for (size_t ax = 0; ax < 4; ++ax) v.dir_extra[ax] = m.home.dir_extra[ax];
    }
    if constexpr (requires { v.s_extra; }) {
        for (size_t ax = 0; ax < 4; ++ax) v.s_extra[ax] = m.home.s_extra[ax];
    }
    if constexpr (requires { v.apply_target; }) v.apply_target = m.apply_target;
    if constexpr (requires { v.rank; }) v.rank = m.rank;
    v.mode = m.mode;
    v.first = m.first;
    v.last = m.last;
    v.n_embd = m.n_embd;
    v.hc = m.hc;
    v.steered = m.steered;
}

template <class Ops>
inline void apply(Ops& ops, float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj,
                  int64_t inj_ld, bool write, void* stream) {
    if (!g_state.loaded() || T < 1) return;
    const auto t = own_cv::tables(g_state, ops);
    if (t.dir == nullptr) throw std::runtime_error("cvec_apply: the control vector is not on this device (cvec_replicate)");
    sh::finish_if_sync(stream, own_cv::apply(ops.stream(stream), R, layer, T, r_ld, bo, bo_ld, inj, inj_ld, write, t, g_state.meta.mode,
                                             (int) g_state.meta.n_embd, (int) g_state.meta.hc));
}

template <class Ops>
inline void apply_rows(Ops& ops, float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj,
                       int64_t inj_ld, bool write, const float* row_scales, void* stream) {
    if (!g_state.loaded() || T < 1) return;
    const auto t = own_cv::tables(g_state, ops);
    if (t.dir == nullptr) throw std::runtime_error("cvec_apply_rows: the control vector is not on this device (cvec_replicate)");
    sh::finish_if_sync(stream, own_cv::apply(ops.stream(stream), R, layer, T, r_ld, bo, bo_ld, inj, inj_ld, write, t, g_state.meta.mode,
                                             (int) g_state.meta.n_embd, (int) g_state.meta.hc, row_scales));
}

template <class Ops>
inline void apply_branch(Ops& ops, float* X, int64_t layer, int64_t T, int64_t x_ld, const float* row_scales, void* stream) {
    if (!g_state.loaded() || T < 1) return;
    const auto t = own_cv::tables(g_state, ops);
    if (t.dir == nullptr) throw std::runtime_error("cvec_apply_branch: the control vector is not on this device (cvec_replicate)");
    sh::finish_if_sync(stream, own_cv::apply_branch_1stream(ops.stream(stream), X, layer, T, x_ld, t, g_state.meta.mode,
                                                            (int) g_state.meta.n_embd, row_scales));
}

/// Phase 20 (Track 2 round 2): upload, then (when it succeeded) fill the engine's public view `view`; false with `err` set when the upload failed.
template <class Ops, class V>
inline bool upload(Ops& ops, V& view, const std::vector<float>& dir, const std::vector<float>& s, int mode, int first, int last,
                   int64_t n_embd, int64_t hc, std::string& err) {
    if (!upload(ops, dir, s, mode, first, last, n_embd, hc, err)) return false;
    fill_view(view);
    return true;
}

template <class Ops, class V>
inline bool upload(Ops& ops, V& view, const std::vector<float>& dir, const std::vector<float>& s,
                   const std::vector<float>& dir2, const std::vector<float>& s2,
                   int mode, int first, int last, int64_t n_embd, int64_t hc, std::string& err) {
    if (!upload(ops, dir, s, dir2, s2, mode, first, last, n_embd, hc, err)) return false;
    fill_view(view);
    return true;
}

template <class Ops, class V>
inline bool upload(Ops& ops, V& view, const std::vector<float>& dir, const std::vector<float>& s,
                   const std::vector<float>& dir2, const std::vector<float>& s2,
                   const std::array<std::vector<float>, 4>& extra_dirs,
                   const std::array<std::vector<float>, 4>& extra_scales,
                   int apply_target,
                   int mode, int first, int last, int64_t n_embd, int64_t hc, std::string& err) {
    if (!upload(ops, dir, s, dir2, s2, extra_dirs, extra_scales, apply_target, mode, first, last, n_embd, hc, err)) return false;
    fill_view(view);
    return true;
}

}  // namespace own::xe_orch::cvec
