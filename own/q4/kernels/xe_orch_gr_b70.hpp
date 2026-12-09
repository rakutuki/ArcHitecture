// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/xe_orch_gr_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/xe_orch_gr_b70.hpp - ArcHitecture Phase 18 Batch 2A: the production logic of src/kernels/xe/fused_gr.cpp and
// src/kernels/xe/gr.cpp (argument checks, the GrMulti conversion, the env switches, the workspace table and the dispatch to
// the own/ gated-residual kernels), free of any engine header.  The engine's argument types (FusedGrArgs, GrShapes,
// GrWorkspace) are template parameters; the engine's shim passes the resolved queue, "was no stream given" (is_sync) and a
// wait functor: `wait(event, what)` for an event, `finish(queue)` for a queue.
// Errors are own::xe_shim::DeviceError (the shim maps them to core::DeviceError) or std::invalid_argument.
// Pure MIT, header only (SYCL 2020).  Every own/ kernel is launched with the template arguments and in the order it had.
#pragma once

#include <sycl/sycl.hpp>
#include "../../runtime/env_b70.hpp"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

#include "bf16_gemv_b70.hpp"
#include "../../kernels/dequant_dense_b70.hpp"
#include "fused_gr_ops_b70.hpp"
#include "../../kernels/gr_ops_b70.hpp"
#include "hc_down_q8.hpp"
#include "hc_up_q8.hpp"
#include "head_embed_ple_b70.hpp"
#include "../../kernels/m52_m53_flags_b70.hpp"
#include "../../kernels/xe_device_helpers_b70.hpp"
#include "../../kernels/xe_scratch_calc_b70.hpp"
#include "../../kernels/xe_shim_helpers_b70.hpp"
#include "../../kernels/xe_verify_host_b70.hpp"

namespace own::xe_orch::gr {

namespace sh = ::own::xe_shim;

constexpr int kFusedGrMaxT = 8;   // the verify window's longest read (the engine's kFusedGrMaxT)
constexpr int N = 2048;           // n_embd
constexpr int HC = 4;             // streams
constexpr int D = N * HC;         // 8192
constexpr int LR = 256;           // hc_lr
// ARCHI_HC_Q8: `down` on (8 groups of 32 rows + the inject rows) x 16 chunks of 512 columns, each staging its chunk of
// R' * w_norm (unscaled) for the T tokens and writing the chunk's partial dots and sums of squares; `up` adds them per stream in
// a fixed order, applies rs and runs the epilogue.  The weights are kNativeQ8Rows' (each row's int8 values, then its fp16 scales).
constexpr int Q8_KC = 512, Q8_NKC = D / Q8_KC;     // 16 chunks, 4 per stream
constexpr int Q8_CPS = N / Q8_KC;                  // chunks per stream
constexpr int PR = LR + HC;                        // partial rows: the down rows, then the inject rows
constexpr size_t Q8_ROW_D = (size_t) D / 32 * 34;  // a down row: D int8, then D / 32 scales
constexpr size_t Q8_ROW_U = (size_t) LR / 32 * 34; // an up row: LR int8, then LR / 32 scales

static_assert(archi_own::kHcEmbd == N && archi_own::kHcStreams == HC && archi_own::kHcRank == LR &&
              archi_own::kHcPartRows == PR && archi_own::kHcChunks == Q8_NKC && archi_own::kHcChunksPerStream == Q8_CPS &&
              (size_t) archi_own::kHcUpRowBytes == Q8_ROW_U && archi_own::kHcMaxTokens >= kFusedGrMaxT,
              "own/ hc up kernel geometry");
static_assert(archi_own::kHcResid == D && archi_own::kHcChunkCols == Q8_KC && (size_t) archi_own::kHcDownRowBytes == Q8_ROW_D,
              "own/ hc down kernel geometry");

template <class Args>
struct GrMulti {
    Args a[kFusedGrMaxT];
    float* xn;
    int T;
};

// ARCHI_HC_DOWN_OWN: 2 = one row pair a sub-group (11 work-groups a chunk) instead of two (6), a timing option with the same bits.
inline int gr_down_own() {
    static const int v = ::own::xe_verify_host::env_int_or("ARCHI_HC_DOWN_OWN", 1);   // unset or empty = 1; "0" = off
    return v;
}

// the glue: GrMulti -> own/'s argument struct
template <int T, class Args>
sycl::event gr_up_own_run(sycl::queue& q, const GrMulti<Args>& m, const float* part, const float* ssg, const float* fold) {
    archi_own::HcUpArgs u;
    for (int k = 0; k < T; ++k) {
        const Args& s = m.a[k];
        archi_own::HcUpToken& d = u.tok[k];
        d.resid = s.R; d.resid_out = s.R_out; d.prev_out = s.bo_prev; d.prev_inj = s.inj_prev; d.norm_w = s.w_norm;
        d.scale_out = s.rs; d.inj_out = s.inject_out; d.mixed = s.mixed; d.mixed_q81 = s.q8_mixed; d.eps = s.eps;
        d.apply = s.apply ? 1 : 0;
    }
    u.up_q8 = m.a[0].q8_up; u.part = part; u.ssq = ssg; u.fold = fold; u.n_tok = T;
    u.has_inject = m.a[0].w_inject != nullptr ? 1 : 0;
    u.write_q81 = m.a[0].q8_mixed != nullptr ? 1 : 0;
    return archi_own::hc_up_q8<T>(q, u);
}

template <int T, class Args>
sycl::event gr_down_own_run(sycl::queue& q, const GrMulti<Args>& m, float* part, float* ssg) {
    archi_own::HcDownArgs d;
    for (int k = 0; k < T; ++k) {
        const Args& s = m.a[k];
        archi_own::HcDownToken& t = d.tok[k];
        t.resid = s.R; t.prev_out = s.bo_prev; t.prev_inj = s.inj_prev; t.norm_w = s.w_norm; t.apply = s.apply ? 1 : 0;
    }
    d.down_q8 = m.a[0].q8_down; d.inject_bf16 = m.a[0].w_inject; d.part = part; d.ssq = ssg; d.n_tok = T;
    return gr_down_own() == 2 ? archi_own::hc_down_q8<T, 1>(q, d) : archi_own::hc_down_q8<T, 2>(q, d);
}

// ARCHI_HC_Q8: the read from the Q8_0 projections; `part` holds T * Q8_NKC * PR partial dots and then T * Q8_NKC sums of
// squares.  `stamp(buf, i)` writes a device-clock stamp (the norm is in `down`: both of the BF16 read's stamps after it).
template <int T, class Args, class StampFn>
sycl::event gr_read_q8(sycl::queue& q, const GrMulti<Args>& m, float* part, unsigned long long* stamp_buf, int stamp_i0,
                       StampFn&& stamp) {
    float* ssg = part + (size_t) T * Q8_NKC * PR;
    (void) gr_down_own_run<T>(q, m, part, ssg);
    if (stamp_buf) {
        stamp(stamp_buf, stamp_i0);
        stamp(stamp_buf, stamp_i0 + 1);
    }
    return gr_up_own_run<T>(q, m, part, ssg, nullptr);
}

template <class Args, class WaitFn, class StampFn>
inline void fused_gr_read_multi(sycl::queue& q, bool is_sync, WaitFn&& wait, StampFn&& stamp, const Args* a, int n_tok,
                                float* xn_scratch, unsigned long long* stamp_buf, int stamp_i0) {
    if (n_tok < 1 || n_tok > kFusedGrMaxT || xn_scratch == nullptr)
        throw sh::DeviceError("fused_gr_read_multi: invalid arguments");
    GrMulti<Args> m;
    for (int t = 0; t < n_tok; ++t) {
        m.a[t] = a[t];
        const Args& x = a[t];
        // the BF16 projections, or (ARCHI_HC_Q8 with the BF16 copies dropped) the Q8_0 ones alone
        if (!x.R || !x.w_norm || (!(x.w_down && x.w_up) && !x.q8_down) || !x.lo || !x.rs || !x.mixed ||
            (x.w_inject && !x.inject_out) ||
            (x.apply && (!x.bo_prev || !x.inj_prev || !x.R_out)) || x.w_down != a[0].w_down || x.w_up != a[0].w_up ||
            x.w_inject != a[0].w_inject || x.w_norm != a[0].w_norm || x.q8_down != a[0].q8_down ||
            x.q8_up != a[0].q8_up || (x.q8_down == nullptr) != (x.q8_up == nullptr) ||
            (x.q8_mixed != nullptr && x.q8_down == nullptr) || (x.q8_mixed == nullptr) != (a[0].q8_mixed == nullptr))
            throw sh::DeviceError("fused_gr_read_multi: invalid arguments for token " + std::to_string(t));
    }
    m.xn = xn_scratch;
    m.T = n_tok;
    if (a[0].q8_down != nullptr) {   // ARCHI_HC_Q8: its partials in the scratch (T * 4,160 of its T * 8,192 floats)
        const auto e = n_tok == 1   ? gr_read_q8<1>(q, m, xn_scratch, stamp_buf, stamp_i0, stamp)
                       : n_tok == 2 ? gr_read_q8<2>(q, m, xn_scratch, stamp_buf, stamp_i0, stamp)
                       : n_tok == 3 ? gr_read_q8<3>(q, m, xn_scratch, stamp_buf, stamp_i0, stamp)
                       : n_tok == 4 ? gr_read_q8<4>(q, m, xn_scratch, stamp_buf, stamp_i0, stamp)
                       : n_tok == 5 ? gr_read_q8<5>(q, m, xn_scratch, stamp_buf, stamp_i0, stamp)
                       : n_tok == 6 ? gr_read_q8<6>(q, m, xn_scratch, stamp_buf, stamp_i0, stamp)
                       : n_tok == 7 ? gr_read_q8<7>(q, m, xn_scratch, stamp_buf, stamp_i0, stamp)
                                    : gr_read_q8<8>(q, m, xn_scratch, stamp_buf, stamp_i0, stamp);
        if (is_sync) wait(e, "fused_gr_read_multi");
        return;
    }

    // own/kernels/bf16_gemv_b70.hpp (MIT), the BF16 read's norm + down (token tile) + up.  Where its checks would refuse
    // (alignment), the read throws.  It also takes the stamped calls (their stamps are the Q8_0 read's alone).
    if (!own::bf16_gemv_b70::fused_gr_read_bf16_supported(a, n_tok) || (reinterpret_cast<uintptr_t>(xn_scratch) & 15u) != 0)
        throw sh::DeviceError("fused_gr_read_multi: legacy BF16 fallback disabled");
    const auto oe = own::bf16_gemv_b70::fused_gr_read_bf16_multi_b70(q, a, n_tok, xn_scratch, ::own::flags::bf16_gemv_own_on(8) ? 0 : 1);
    if (is_sync) wait(oe, "fused_gr_read_multi");
}

inline void fused_gr_quantize_q8_0(sycl::queue& q, const uint16_t* src, uint8_t* dst, int64_t nb) {
    if (nb <= 0) return;
    own::fused_gr_ops_b70::fused_gr_quantize_q8_0_b70(q, src, dst, nb);
}

// The Q8_0 read writes mixed's q8_1 itself where fused_gr_time_q8 found it faster at load.  Process-wide.
inline bool& q8_fuse_cell() {
    static bool v = false;
    return v;
}

// `read(a, n_tok, xn)` is the engine's fused_gr_read_multi on the caller's stream; `quant(mixed, xq, n, n_tok)` its
// native_quantize_q8_1.
template <class Args, class ReadFn, class QuantFn>
inline void fused_gr_time_q8(sycl::queue& q, ReadFn&& read, QuantFn&& quant, const Args& w, int n_tok, int reps,
                             double& bf16_us, double& q8_us, double& q8f_us) {
    if (n_tok < 1 || n_tok > kFusedGrMaxT || reps < 1 || w.q8_down == nullptr || w.q8_up == nullptr)
        throw sh::DeviceError("fused_gr_time_q8: invalid arguments");
    // per token: R, its block output, injection, lo, rs, inject_out, mixed; then the xn scratch, then mixed's q8_1
    const size_t per = (size_t) D + N + HC + LR + HC + HC + N, q81 = (size_t) N / 32 * 36 / sizeof(float);
    const size_t total = per * (size_t) n_tok + (size_t) n_tok * D + (size_t) n_tok * q81 + N;
    float* buf = sycl::malloc_device<float>(total, q);
    if (buf == nullptr) throw sh::DeviceError("fused_gr_time_q8: no device memory for the inputs");
    q.memset(buf, 0, total * sizeof(float)).wait();
    float* xn = buf + per * (size_t) n_tok;
    float* xq = xn + (size_t) n_tok * D;
    float* mixed = buf + (size_t) n_tok * per;   // the quantize launch's n_tok contiguous rows (the xn scratch)
    Args a[kFusedGrMaxT];
    for (int t = 0; t < n_tok; ++t) {
        float* b = buf + per * (size_t) t;
        a[t] = w;
        a[t].R = b; a[t].R_out = b; a[t].apply = true;
        a[t].bo_prev = b + D; a[t].inj_prev = b + D + N; a[t].lo = b + D + N + HC; a[t].rs = b + D + N + HC + LR;
        a[t].inject_out = b + D + N + HC + LR + HC; a[t].mixed = b + D + N + HC + LR + (size_t) 2 * HC;
    }
    auto run = [&](int form) {   // 0 BF16 + quantize, 1 Q8_0 + quantize, 2 Q8_0 writing the q8_1
        for (int t = 0; t < n_tok; ++t) {
            a[t].q8_down = form > 0 ? w.q8_down : nullptr;
            a[t].q8_up = form > 0 ? w.q8_up : nullptr;
            a[t].q8_mixed = form == 2 ? (void*) (xq + q81 * (size_t) t) : nullptr;
        }
        auto once = [&] {
            read(a, n_tok, xn);
            if (form < 2) quant(mixed, xq, N, n_tok);
        };
        for (int i = 0; i < 3; ++i) once();
        q.wait();
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) once();
        q.wait();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
    };
    bf16_us = run(0);
    q8_us = run(1);
    q8f_us = run(2);
    bf16_us = (bf16_us + run(0)) / 2;   // the BF16 read timed on either side of the others
    sycl::free(buf, q);
}

inline void fused_gr_q8_rows_to_bf16(sycl::queue& q, const uint8_t* q8, uint16_t* dst, int64_t ne0, int64_t ne1) {
    if (ne0 <= 0 || ne1 <= 0) return;
    if (ne0 % 32 != 0) throw sh::DeviceError("fused_gr_q8_rows_to_bf16: a row is not whole Q8_0 blocks");
    own::dequant_dense_b70::q8_rows_to_bf16_b70(q, q8, dst, ne0, ne1);
}

inline bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr) {
    return ::own::xe_verify_host::fused_gr_geometry_ok(n_embd, hc, hc_lr, N, HC, LR);
}

template <class Args, class WaitFn>
inline void fused_gr_read(sycl::queue& q, bool is_sync, WaitFn&& wait, const Args& a) {
    if (!a.R || !a.w_norm || !a.w_down || !a.w_up || !a.lo || !a.rs || !a.mixed ||
        (a.w_inject && !a.inject_out) || (a.apply && (!a.bo_prev || !a.inj_prev || !a.R_out)) ||
        (a.apply && a.inj_prev == a.inject_out))
        throw sh::DeviceError("fused_gr_read: invalid arguments");
    own::fused_gr_ops_b70::ReadArgs r;
    r.R = a.R;
    r.R_out = a.R_out;
    r.apply = a.apply;
    r.bo_prev = a.bo_prev;
    r.inj_prev = a.inj_prev;
    r.w_norm = a.w_norm;
    r.w_down = a.w_down;
    r.w_up = a.w_up;
    r.w_inject = a.w_inject;
    r.eps = a.eps;
    r.lo = a.lo;
    r.rs = a.rs;
    r.inject_out = a.inject_out;
    r.mixed = a.mixed;
    const sycl::event e = own::fused_gr_ops_b70::fused_gr_read_b70(q, r);
    if (is_sync) wait(e, "fused_gr_read");
}

// ---- gr.cpp ----------------------------------------------------------------------------------------------------------
inline bool& fp32_activations_cell() {
    static bool v = false;
    return v;
}
inline bool& native_mmvf_cell() {
    static bool v = false;
    return v;
}

inline void check_pointer(const void* p, const char* what) {
    if (!p || reinterpret_cast<std::uintptr_t>(p) % alignof(float) != 0) throw std::invalid_argument(what);
}
inline void check_shape(int n, int hc) {
    if (n <= 0 || hc <= 0 || std::uint64_t(n) * hc > std::uint64_t(std::numeric_limits<int>::max()))
        throw std::invalid_argument("native GR postops require positive bounded dimensions");
}

// `finish(q)` waits for the queue; it runs when the call was made without a stream (is_sync).
template <class FinishFn>
inline void native_gr_rms_norm_weighted(sycl::queue& q, bool is_sync, FinishFn&& finish, const float* input, const float* gamma,
                                        float* output, int n_cols, int n_rows, float epsilon) {
    if (n_cols <= 0 || n_rows <= 0 || !std::isfinite(epsilon) || epsilon < 0.0f)
        throw std::invalid_argument("native GR RMSNorm requires positive dimensions and finite nonnegative epsilon");
    const char* msg = "native GR RMSNorm requires non-null four-byte aligned pointers";
    check_pointer(input, msg);
    check_pointer(gamma, msg);
    check_pointer(output, msg);
    // a device that takes no 1024-item work-group sums the long rows in another order
    const int wg = n_cols < 1024 ? 256 : ::own::xe_dev::work_group_upto_1024(q);
    ::own::gr_ops_b70::gr_rms_norm_weighted_b70(q, wg, input, gamma, output, n_cols, n_rows, epsilon);
    if (is_sync) finish(q);
}

template <class FinishFn>
inline void native_gr_down_silu(sycl::queue& q, bool is_sync, FinishFn&& finish, float* lo, int hc_lr, int hc) {
    check_shape(hc_lr, hc);
    check_pointer(lo, "native GR postops require non-null four-byte aligned pointers");
    ::own::gr_ops_b70::gr_down_silu_b70(q, lo, hc_lr, hc);
    if (is_sync) finish(q);
}

template <class FinishFn>
inline void native_gr_pre_gated(sycl::queue& q, bool is_sync, FinishFn&& finish, const float* xn, float* gate, float* mixed,
                                int n_embd, int hc, bool fused_layer) {
    check_shape(n_embd, hc);
    const char* msg = "native GR postops require non-null four-byte aligned pointers";
    check_pointer(xn, msg); check_pointer(gate, msg); check_pointer(mixed, msg);
    ::own::gr_ops_b70::gr_pre_gated_b70(q, xn, gate, mixed, n_embd, hc, fused_layer);
    if (is_sync) finish(q);
}

template <class FinishFn>
inline void native_gr_post(sycl::queue& q, bool is_sync, FinishFn&& finish, const float* residual, const float* block_out,
                           const float* inject, float* output, int n_embd, int hc) {
    check_shape(n_embd, hc);
    const char* msg = "native GR postops require non-null four-byte aligned pointers";
    check_pointer(residual, msg); check_pointer(block_out, msg); check_pointer(inject, msg); check_pointer(output, msg);
    // gr_write_multi_b70 with one token and the native-MMVF arithmetic (an exact residual/output alias is supported)
    ::own::head_embed_ple_b70::gr_write_multi_b70(q, residual, block_out, inject, n_embd, hc, output, 1, true);
    if (is_sync) finish(q);
}

template <class FinishFn>
inline void native_gr_post_multi(sycl::queue& q, bool is_sync, FinishFn&& finish, const float* residual, const float* block_out,
                                 const float* inject, float* output, int n_embd, int hc, int n_tok) {
    check_shape(n_embd, hc);
    const char* msg = "native GR postops require non-null four-byte aligned pointers";
    check_pointer(residual, msg); check_pointer(block_out, msg); check_pointer(inject, msg); check_pointer(output, msg);
    ::own::head_embed_ple_b70::gr_write_multi_b70(q, residual, block_out, inject, n_embd, hc, output, n_tok, true);
    if (is_sync) finish(q);
}

/// Carves `base` (device memory, or null to size only) into `out` with one table, one index `k` per region.
template <class Workspace, class Shapes>
inline size_t gr_workspace_init(const Shapes& s, void* base, Workspace& out) {
    const auto c = ::own::xe_scratch_calc::gr_workspace_calc(s.n_embd, s.hc, s.hc_lr);
    out.bytes = c.bytes;
    if (base != nullptr) {
        unsigned char* p = (unsigned char*) base;
        out.xn = (float*) (p + c.offset[0]);
        out.xq = (uint16_t*) (p + c.offset[1]);
        out.lq = (uint16_t*) (p + c.offset[2]);
        out.gated = (float*) (p + c.offset[3]);
        out.lo = (float*) (p + c.offset[4]);
    }
    return c.bytes;
}

/// `mmvf(x, w, y, n_in, n_out)` is the engine's bf16_gemv_fp32_mmvf on this queue (the native-MMVF projections).
template <class Shapes, class Workspace, class FinishFn, class MmvfFn>
inline void gr_read(sycl::queue& q, bool is_sync, FinishFn&& finish, MmvfFn&& mmvf, const float* R, const float* w_norm,
                    const uint16_t* w_down, const uint16_t* w_up, const uint16_t* w_inject, float eps, const Shapes& s,
                    const Workspace& ws, float* mixed, float* inject) {
    if (s.n_embd <= 0 || s.hc <= 0 || s.hc_lr <= 0) return;
    if (ws.xn == nullptr || ws.xq == nullptr || ws.lq == nullptr || ws.gated == nullptr || ws.lo == nullptr)
        throw sh::DeviceError("gr_read: GrWorkspace is not initialised (see gr_workspace_init)");
    const size_t need = ::own::xe_scratch_calc::gr_workspace_calc(s.n_embd, s.hc, s.hc_lr).bytes;
    if (ws.bytes < need)
        throw sh::DeviceError("gr_read: GrWorkspace is " + std::to_string(ws.bytes) + " bytes but this geometry needs " +
                              std::to_string(need));
    const int n_embd = (int) s.n_embd, hc = (int) s.hc, hc_lr = (int) s.hc_lr;
    const int hc_dim = (int) (s.hc * s.n_embd);

    const bool use_native = native_mmvf_cell();
    const bool use_fp32 = fp32_activations_cell() || use_native;
    // the kernels below all run on the caller's queue, in order: no per-call finish
    if (use_native) {
        if ((hc_dim & 1) != 0 || (hc_lr & 1) != 0)
            throw std::invalid_argument("gr_read native MMVF requires even hc*n_embd and hc_lr");
        native_gr_rms_norm_weighted(q, false, finish, R, w_norm, ws.xn, n_embd, hc, eps);
        mmvf(ws.xn, w_down, ws.lo, hc_dim, hc_lr);
        native_gr_down_silu(q, false, finish, ws.lo, hc_lr, hc);
        mmvf(ws.lo, w_up, ws.gated, hc_lr, hc_dim);
        // The existing null-injection contract identifies the final mixer.
        native_gr_pre_gated(q, false, finish, ws.xn, ws.gated, mixed, n_embd, hc, w_inject != nullptr);
        if (w_inject != nullptr) mmvf(ws.xn, w_inject, inject, hc_dim, hc);
    } else {
        // BF16 / FP32 activations, the non-native projections: norm, down, gate, the mean over the streams, then (a layer's
        // read) the injection; the final mixer (null w_inject) writes none.
        ::own::gr_ops_b70::gr_read_nonnative_b70(q, use_fp32, R, w_norm, w_down, w_up, w_inject, eps, n_embd, hc, hc_lr,
                                                 ws.xn, ws.xq, ws.lq, ws.lo, ws.gated, mixed, inject);
    }
    if (is_sync) finish(q);
}

template <class Shapes, class FinishFn>
inline void gr_write(sycl::queue& q, bool is_sync, FinishFn&& finish, const float* R, const float* block_out,
                     const float* inject, const Shapes& s, float* R_out) {
    if (s.n_embd <= 0 || s.hc <= 0) return;
    if (native_mmvf_cell()) {
        native_gr_post(q, false, finish, R, block_out, inject, R_out, (int) s.n_embd, (int) s.hc);
    } else {
        const int n_embd = (int) s.n_embd, hc = (int) s.hc;
        // w = 2*sigmoid(inject/hc) per stream; R_out = R + block_out * w (the plain, unfused arithmetic)
        ::own::head_embed_ple_b70::gr_write_multi_b70(q, R, block_out, inject, n_embd, hc, R_out, 1, false);
    }
    if (is_sync) finish(q);
}

template <class Shapes, class FinishFn>
inline void gr_write_multi(sycl::queue& q, bool is_sync, FinishFn&& finish, const float* R, const float* block_out,
                           const float* inject, const Shapes& s, float* R_out, int n_tok) {
    if (n_tok <= 0 || s.n_embd <= 0 || s.hc <= 0) return;
    static const bool per_token = [] {
        const char* v = archi::env::get("ARCHI_NO_MULTI_GR");
        return v != nullptr && std::strtol(v, nullptr, 10) != 0;
    }();
    if (native_mmvf_cell() && n_tok > 1 && !per_token) {
        native_gr_post_multi(q, is_sync, finish, R, block_out, inject, R_out, (int) s.n_embd, (int) s.hc, n_tok);
        return;
    }
    const size_t hc_dim = (size_t) s.hc * (size_t) s.n_embd;
    for (int t = 0; t < n_tok; ++t)
        gr_write(q, is_sync, finish, R + t * hc_dim, block_out + (size_t) t * s.n_embd, inject + (size_t) t * s.hc, s,
                 R_out + t * hc_dim);
}

}  // namespace own::xe_orch::gr
