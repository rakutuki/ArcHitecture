// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/kernels/b70_kernel_abi_types.hpp - the plain types the engine's kernel interfaces and the own/ kernels share, pure MIT:
// the hyper-connection read's argument block (FusedGrArgs, kFusedGrMaxT), the engine's weight-layout type ids
// (kNativeQ6KRows, kNativeQ8Rows) and the per-GPU value cache (PerDevice, SYCL TUs only).  No engine includes and
// references; the engine headers fused_gr.hpp, native_mmvq.hpp and per_device.hpp re-export these.
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(SYCL_LANGUAGE_VERSION)
#include <sycl/sycl.hpp>

#include <mutex>
#include <unordered_map>
#endif

namespace archi::kernels {

struct FusedGrArgs {
    const float* R = nullptr;          ///< (hc, n_embd), read by `down`; `up` updates it in place when apply
    float* R_out = nullptr;            ///< == R for the in-place update
    bool apply = false;                ///< fold the previous half's gr_write
    const float* bo_prev = nullptr;    ///< that half's block output, n_embd
    const float* inj_prev = nullptr;   ///< that half's injection, hc
    const float* w_norm = nullptr;     ///< (hc * n_embd) f32
    const uint16_t* w_down = nullptr;  ///< bf16 [hc_lr][hc*n_embd]
    const uint16_t* w_up = nullptr;    ///< bf16 [hc*n_embd][hc_lr]
    const uint16_t* w_inject = nullptr;///< bf16 [hc][hc*n_embd], or null (the final mixer)
    float eps = 1e-6f;
    float* lo = nullptr;               ///< workspace, hc_lr floats
    float* rs = nullptr;               ///< workspace, hc floats
    float* inject_out = nullptr;       ///< hc floats (when w_inject)
    float* mixed = nullptr;            ///< n_embd
    /// STRATA_HC_Q8=1: the GGUF's Q8_0 down and up projections in kNativeQ8Rows' layout (each row's int8 values,
    /// then its fp16 scales), both or neither; fused_gr_read_multi reads them in place of w_down / w_up
    const uint8_t* q8_down = nullptr;  ///< [hc_lr][hc*n_embd]
    const uint8_t* q8_up = nullptr;    ///< [hc*n_embd][hc_lr]
    /// with the Q8_0 read: this token's mixed is also written as q8_1 blocks here (n_embd / 32 of 36 bytes, bitwise
    /// native_quantize_q8_1's) by a 32-column up (upstream 0a379a1f); every token's or none
    void* q8_mixed = nullptr;
};

/// The most tokens one fused_gr_read_multi window takes (plan v0.3 P6: a verify window shares the weights).
constexpr int kFusedGrMaxT = 8;

/// The engine's own weight-type ids live from kXeTypeBase ("XS" << 16) on, apart from ggml's and upstream Strata's (below 100).
/// kNativeQ6KRows: Q6_K with each row's blocks split into four arrays (ql, qh, scales, d); kNativeQ8Rows: Q8_0 split into
/// two (qs, d).  Never written to a file.
constexpr int kXeTypeBase = 0x58530000;
constexpr int kNativeQ6KRows = kXeTypeBase + 1;
constexpr int kNativeQ8Rows = kXeTypeBase + 2;

#if defined(SYCL_LANGUAGE_VERSION)
/// A value worked out once per GPU: a kernel's choice from what the device reports, or a buffer of its own.  With a layer
/// split the engine drives GPUs of different makers in one process, so a choice cached for the first one would be wrong
/// for the next.
template <class T>
class PerDevice {
public:
    /// The value for `device`, made by `make()` the first time it is asked for.
    template <class F>
    const T& get(const sycl::device& device, F&& make) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = values_.find(device);
        if (it == values_.end()) it = values_.emplace(device, make()).first;
        return it->second;
    }

private:
    std::mutex mutex_;
    std::unordered_map<sycl::device, T> values_;
};
#endif

}  // namespace archi::kernels
