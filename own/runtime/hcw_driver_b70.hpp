// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>

namespace archi_own::hcw_driver_b70 {

// ============================================================================
// 1. Band-checked hyper-connection write orchestration & scratch lifecycle
// ============================================================================

inline constexpr int kHcwMaxLayers = 128;
inline constexpr int64_t kHcwBand = 1024;
inline constexpr int kHcwOuts = 4;  // 0: R, 1: rs, 2: xn16, 3: xn16_lo
inline constexpr size_t kHcwCounterCount =
    static_cast<size_t>(kHcwMaxLayers) * 2u * static_cast<size_t>(kHcwOuts);

inline constexpr size_t hcw_counter_offset(int layer, int half, int out_idx = 0) noexcept {
    return (static_cast<size_t>(layer) * 2u + static_cast<size_t>(half)) *
               static_cast<size_t>(kHcwOuts) +
           static_cast<size_t>(out_idx);
}

struct HcwScratchState {
    void* q = nullptr;
    float* R = nullptr;
    float* rs = nullptr;
    uint16_t* xb = nullptr;
    uint16_t* xbl = nullptr;
    uint32_t* ctr = nullptr;
    bool failed = false;
};

// Host-side bitwise difference counter matching the device comparison contract.
template <class E>
inline uint32_t hcw_count_bit_diffs(const E* a, const E* b, size_t n) noexcept {
    static_assert(sizeof(E) == 2 || sizeof(E) == 4,
                  "hcw_count_bit_diffs supports 16-bit and 32-bit element types");
    using U = std::conditional_t<sizeof(E) == 4, uint32_t, uint16_t>;
    uint32_t diffs = 0;
    for (size_t i = 0; i < n; ++i) {
        if (std::bit_cast<U>(a[i]) != std::bit_cast<U>(b[i])) {
            ++diffs;
        }
    }
    return diffs;
}

// Required Ops for hcw_scratch_ensure:
//   float*    ops.alloc_f32(void* q, size_t count)
//   uint16_t* ops.alloc_u16(void* q, size_t count)
//   uint32_t* ops.alloc_u32(void* q, size_t count)
//   void      ops.zero_u32(void* q, uint32_t* ptr, size_t count)
// Optional Ops:
//   void      ops.log_alloc_failed()
template <class Ops>
inline bool hcw_scratch_ensure(HcwScratchState& sc,
                               void* q,
                               bool lo,
                               int64_t kHcD,
                               int64_t kHcStreams,
                               const Ops& ops) {
    if (sc.failed) {
        return false;
    }
    if (kHcD <= 0 || kHcStreams <= 0) {
        sc.failed = true;
        return false;
    }

    const size_t band = static_cast<size_t>(kHcwBand);
    const size_t d_u = static_cast<size_t>(kHcD);
    const size_t s_u = static_cast<size_t>(kHcStreams);
    if (d_u > (std::numeric_limits<size_t>::max() / band) ||
        s_u > (std::numeric_limits<size_t>::max() / band)) {
        if constexpr (requires { ops.log_alloc_failed(); }) {
            ops.log_alloc_failed();
        }
        sc.failed = true;
        return false;
    }

    const size_t band_d = band * d_u;
    const size_t band_s = band * s_u;

    const bool uninitialized =
        (sc.q == nullptr && sc.R == nullptr && sc.rs == nullptr && sc.xb == nullptr && sc.ctr == nullptr);
    if (uninitialized) {
        sc.q = q;
        sc.R = ops.alloc_f32(q, band_d);
        sc.rs = ops.alloc_f32(q, band_s);
        sc.xb = ops.alloc_u16(q, band_d);
        sc.ctr = ops.alloc_u32(q, kHcwCounterCount);
        if (sc.ctr != nullptr) {
            ops.zero_u32(q, sc.ctr, kHcwCounterCount);
        }
    }

    void* alloc_q = (sc.q != nullptr) ? sc.q : q;
    if (lo && sc.xbl == nullptr) {
        sc.xbl = ops.alloc_u16(alloc_q, band_d);
    }

    if (!sc.R || !sc.rs || !sc.xb || !sc.ctr || (lo && !sc.xbl)) {
        if constexpr (requires { ops.log_alloc_failed(); }) {
            ops.log_alloc_failed();
        }
        sc.failed = true;
        return false;
    }
    return true;
}

// Required Ops for hcw_scratch_release:
//   void ops.free_ptr(void* q, void* ptr)
// Optional Ops:
//   void ops.wait(void* q)
template <class Ops>
inline void hcw_scratch_release(HcwScratchState& sc, const Ops& ops) {
    const bool has_any = (sc.q != nullptr || sc.R != nullptr || sc.rs != nullptr ||
                          sc.xb != nullptr || sc.xbl != nullptr || sc.ctr != nullptr);
    if (!has_any) {
        sc.failed = false;
        return;
    }
    if constexpr (requires { ops.wait(sc.q); }) {
        ops.wait(sc.q);
    }
    if (sc.R != nullptr) ops.free_ptr(sc.q, sc.R);
    if (sc.rs != nullptr) ops.free_ptr(sc.q, sc.rs);
    if (sc.xb != nullptr) ops.free_ptr(sc.q, sc.xb);
    if (sc.xbl != nullptr) ops.free_ptr(sc.q, sc.xbl);
    if (sc.ctr != nullptr) ops.free_ptr(sc.q, sc.ctr);
    sc = HcwScratchState{};
}

// Required Ops for hcw_write_run (in addition to hcw_scratch_ensure ops when check=true):
//   bool ops.own_write(void* q, bool norm, float* r, const float* bo, const float* inj,
//                      int64_t inj_ld, const float* w, float eps, float* rs, uint16_t* xb,
//                      int64_t n, uint16_t* xbl)
//   void ops.engine_write(void* q, bool norm, float* r, const float* bo, const float* inj,
//                         int64_t inj_ld, const float* w, float eps, float* rs, uint16_t* xb,
//                         int64_t n, uint16_t* xbl)
//   void ops.memcpy_f32(void* q, float* dst, const float* src, size_t count)
//   void ops.compare_f32(void* q, const float* a, const float* b, size_t count, uint32_t* ctr)
//   void ops.compare_u16(void* q, const uint16_t* a, const uint16_t* b, size_t count, uint32_t* ctr)
// Optional Ops:
//   void ops.note_engine_fallback(const char* reason)
//   void ops.inject_band(void* q, float* r_band, int64_t band_index, int64_t n)
template <class Ops>
inline bool hcw_write_run(HcwScratchState& sc,
                          bool check,
                          void* q,
                          int layer,
                          int half,
                          bool norm,
                          float* R,
                          const float* bo,
                          const float* inj,
                          int64_t inj_ld,
                          const float* w,
                          float eps,
                          float* rs,
                          uint16_t* xb,
                          int64_t T,
                          uint16_t* xbl,
                          int64_t kHcN,
                          int64_t kHcD,
                          int64_t kHcStreams,
                          const Ops& ops) {
    if (T <= 0) {
        return false;
    }

    auto note_fallback = [&](const char* reason) {
        if constexpr (requires { ops.note_engine_fallback(reason); }) {
            ops.note_engine_fallback(reason);
        }
    };

    const bool can_check =
        check &&
        layer >= 0 && layer < kHcwMaxLayers &&
        half >= 0 && half < 2 &&
        hcw_scratch_ensure(sc, q, norm && xbl != nullptr, kHcD, kHcStreams, ops);

    if (!can_check) {
        if (!ops.own_write(q, norm, R, bo, inj, inj_ld, w, eps, rs, xb, T, xbl)) {
            note_fallback(norm ? "norm, own returned false" : "plain, own returned false");
            ops.engine_write(q, norm, R, bo, inj, inj_ld, w, eps, rs, xb, T, xbl);
        }
        return false;
    }

    uint32_t* ctr = sc.ctr + hcw_counter_offset(layer, half, 0);
    for (int64_t t0 = 0; t0 < T; t0 += kHcwBand) {
        const int64_t n = std::min<int64_t>(kHcwBand, T - t0);
        const size_t n_d = static_cast<size_t>(n) * static_cast<size_t>(kHcD);
        const size_t n_s = static_cast<size_t>(n) * static_cast<size_t>(kHcStreams);

        float* R_band = R + t0 * kHcD;
        const float* bo_band = bo + t0 * kHcN;
        const float* inj_band = inj + t0 * inj_ld;
        float* rs_band = norm ? (rs + t0 * kHcStreams) : nullptr;
        uint16_t* xb_band = norm ? (xb + t0 * kHcD) : nullptr;
        uint16_t* xbl_band = (norm && xbl != nullptr) ? (xbl + t0 * kHcD) : nullptr;
        uint16_t* sc_xbl = (norm && xbl != nullptr) ? sc.xbl : nullptr;

        ops.memcpy_f32(q, sc.R, R_band, n_d);
        ops.engine_write(q, norm, sc.R, bo_band, inj_band, inj_ld, w, eps, sc.rs, sc.xb, n, sc_xbl);

        if (!ops.own_write(q, norm, R_band, bo_band, inj_band, inj_ld, w, eps, rs_band, xb_band, n, xbl_band)) {
            note_fallback(norm ? "norm, own returned false" : "plain, own returned false");
            ops.engine_write(q, norm, R_band, bo_band, inj_band, inj_ld, w, eps, rs_band, xb_band, n, xbl_band);
            continue;
        }

        if constexpr (requires { ops.inject_band(q, R_band, t0 / kHcwBand, n); }) {
            ops.inject_band(q, R_band, t0 / kHcwBand, n);
        }

        ops.compare_f32(q, sc.R, R_band, n_d, ctr + 0);
        if (norm) {
            ops.compare_f32(q, sc.rs, rs_band, n_s, ctr + 1);
            ops.compare_u16(q, sc.xb, xb_band, n_d, ctr + 2);
            if (xbl_band != nullptr) {
                ops.compare_u16(q, sc.xbl, xbl_band, n_d, ctr + 3);
            }
        }
    }
    return true;
}

// ============================================================================
// 2. SessionLoopScratch lifecycle (matches src/core/session.cpp)
// ============================================================================

// Required Ops for session_loop_scratch_init:
//   bool  ops.alloc_host(float** ptr, size_t bytes)
//   const char* / std::string ops.last_error()
//   bool  ops.event_create(void** ev)
//   bool  ops.pin_host_thread()   // finds physical_cores(false)[0] and pins; returns true if pinned
//   void  ops.note_owned_thread()
//   void  ops.name_host_thread(const char* name)
//   void  ops.free_scratch()      // called on partial failure
template <class Ops>
inline bool session_loop_scratch_init(float*& y_miss,
                                      void*& probe,
                                      size_t& parts_bytes,
                                      bool& pinned,
                                      size_t parts_bytes_in,
                                      std::string& err,
                                      const Ops& ops) {
    if (y_miss != nullptr || probe != nullptr) {
        err = "SessionLoopScratch::init: already initialised";
        return false;
    }
    parts_bytes = parts_bytes_in;
    if (!ops.alloc_host(&y_miss, parts_bytes)) {
        err = std::string("SessionLoopScratch: host allocation for the pool's staging failed: ") +
              ops.last_error();
        return false;
    }
    if (parts_bytes > 0) {
        std::memset(y_miss, 0, parts_bytes);
    }
    if (!ops.event_create(&probe)) {
        err = "SessionLoopScratch: event create failed";
        ops.free_scratch();
        return false;
    }
    if (ops.pin_host_thread()) {
        pinned = true;
    }
    ops.note_owned_thread();
    ops.name_host_thread("strata-host");
    return true;
}

// Required Ops for session_loop_scratch_free:
//   void ops.restore_thread_affinity()
//   void ops.event_destroy(void* ev)
//   void ops.free_host(void* ptr)
template <class Ops>
inline void session_loop_scratch_free(float*& y_miss,
                                      void*& probe,
                                      size_t& parts_bytes,
                                      bool& pinned,
                                      const Ops& ops) {
    if (pinned) {
        ops.restore_thread_affinity();
        pinned = false;
    }
    if (probe != nullptr) {
        ops.event_destroy(probe);
        probe = nullptr;
    }
    if (y_miss != nullptr) {
        ops.free_host(y_miss);
        y_miss = nullptr;
    }
    parts_bytes = 0;
}

// ============================================================================
// 3. Prefill::Gemm BF16-through-FP16 & native slice execution drivers
//    (matches src/prefill/gemm.cpp)
// ============================================================================

struct GemmDeviceBuffers {
    uint16_t* scratch = nullptr;
    int64_t scratch_elems = 0;
    bool external = false;
    uint16_t* tc_w = nullptr;
    int64_t tc_w_elems = 0;
    uint16_t* tc_x = nullptr;
    int64_t tc_x_elems = 0;
};

// Required Ops for gemm_grow_buffer:
//   void      ops.stream_sync()
//   void      ops.free_device(void* p)
//   uint16_t* ops.alloc_device_u16(int64_t elems)
template <class Ops>
inline bool gemm_grow_buffer(uint16_t*& p, int64_t& have, int64_t want, const Ops& ops) {
    if (have >= want) {
        return true;
    }
    if (p != nullptr) {
        ops.stream_sync();
        ops.free_device(p);
    }
    p = ops.alloc_device_u16(want);
    have = (p != nullptr) ? want : 0;
    return p != nullptr;
}

template <class Ops>
inline void gemm_release_buffers(GemmDeviceBuffers& buf, const Ops& ops) {
    if (!buf.external && buf.scratch != nullptr) {
        ops.free_device(buf.scratch);
        buf.scratch = nullptr;
        buf.scratch_elems = 0;
    }
    if (buf.tc_w != nullptr) {
        ops.free_device(buf.tc_w);
        buf.tc_w = nullptr;
        buf.tc_w_elems = 0;
    }
    if (buf.tc_x != nullptr) {
        ops.free_device(buf.tc_x);
        buf.tc_x = nullptr;
        buf.tc_x_elems = 0;
    }
}

// Required Ops for gemm_bf16_through_f16_run:
//   void      ops.stream_sync()
//   void      ops.free_device(void* p)
//   uint16_t* ops.alloc_device_u16(int64_t elems)
//   void      ops.bf16_to_f16(const uint16_t* src, uint16_t* dst, int64_t n)
//   void      ops.f16_gemm(const uint16_t* X, const uint16_t* W, float* Y,
//                          int64_t T, int64_t N, int64_t K, int64_t ldy)
template <class Ops>
inline bool gemm_bf16_through_f16_run(uint16_t*& tc_w,
                                      int64_t& tc_w_elems,
                                      uint16_t*& tc_x,
                                      int64_t& tc_x_elems,
                                      int64_t w_elems,
                                      int64_t x_elems,
                                      int64_t x_rows,
                                      const uint16_t* X,
                                      const uint16_t* W,
                                      float* Y,
                                      int64_t T,
                                      int64_t N,
                                      int64_t K,
                                      int64_t ldy,
                                      const Ops& ops) {
    if (w_elems <= 0 || x_elems <= 0 || x_rows <= 0) {
        return false;
    }
    if (!gemm_grow_buffer(tc_w, tc_w_elems, w_elems, ops) ||
        !gemm_grow_buffer(tc_x, tc_x_elems, x_elems, ops)) {
        return false;
    }
    ops.bf16_to_f16(W, tc_w, w_elems);
    for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
        const int64_t nt = std::min(x_rows, T - t0);
        ops.bf16_to_f16(X + t0 * K, tc_x, nt * K);
        ops.f16_gemm(tc_x, tc_w, Y + t0 * ldy, nt, N, K, ldy);
    }
    return true;
}

// Required Ops for gemm_native_run:
//   void ops.dequant_f16(int ggml_type, const void* W_blocks, int64_t r0, int64_t n,
//                        int64_t K, uint16_t* scratch)
//   void ops.f16_gemm(const uint16_t* X, const uint16_t* W, float* Y,
//                     int64_t T, int64_t N, int64_t K, int64_t ldy)
//   void ops.on_scratch_too_small(int64_t K)
template <class Ops>
inline bool gemm_native_run(const uint16_t* X,
                            int ggml_type,
                            const void* W_blocks,
                            float* Y,
                            int64_t T,
                            int64_t N,
                            int64_t K,
                            int64_t ldy,
                            uint16_t* scratch,
                            bool needs_slicing,
                            bool scratch_too_small,
                            int64_t slice_rows,
                            int64_t effective_ldy,
                            const Ops& ops) {
    if (needs_slicing) {
        if (scratch_too_small || slice_rows <= 0) {
            ops.on_scratch_too_small(K);
            return false;
        }
        for (int64_t r0 = 0; r0 < N; r0 += slice_rows) {
            const int64_t n = std::min(slice_rows, N - r0);
            ops.dequant_f16(ggml_type, W_blocks, r0, n, K, scratch);
            ops.f16_gemm(X, scratch, Y + r0, T, n, K, effective_ldy);
        }
        return true;
    }
    ops.dequant_f16(ggml_type, W_blocks, 0, N, K, scratch);
    ops.f16_gemm(X, scratch, Y, T, N, K, ldy);
    return true;
}

}  // namespace archi_own::hcw_driver_b70
