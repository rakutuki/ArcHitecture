// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/runtime/gpu_host_m17_b70.hpp - ArcHitecture Phase 17 Wave 2 (Track H2): the pure-host half of src/core/gpu.cpp.
// Every entry point of strata::gpu wraps one SYCL call in "run it; on a std::exception record `what: message` and return
// the failure value".  That wrapper, the message texts and the small size / unit rules are here; the SYCL calls stay
// in gpu.cpp.  Zero strata/, zero SYCL.
//   guarded / ok / run      the three shapes of the wrapper (value with fallback, bool, void)
//   alloc_refused           "alloc_device: N bytes refused" + the caller's refusal state
//   kMemInfoNoReport        the text of a device that does not report free memory
//   elapsed_check           why two events cannot give an elapsed time ("" when they can)
//   ns_to_ms                two profiling end-stamps -> milliseconds (as the signed difference, in float)
//   pin_reserve_mib         the pinned-memory reserve to take on this host
#pragma once

#include "runtime/gpu_runtime_core_b70.hpp"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <string>
#include <utility>

namespace archi_own::gpu_host_m17_b70 {
namespace grc = archi_own::gpu_runtime_core_b70;

template <class R, class F>
R guarded(const char* what, R fallback, F&& f) {
    try { return static_cast<R>(f()); }
    catch (const std::exception& e) { grc::fail(what, e); return fallback; }
}

template <class F>
bool ok(const char* what, F&& f) {
    try { f(); return true; }
    catch (const std::exception& e) { return grc::fail(what, e); }
}

template <class F>
void run(const char* what, F&& f) {
    try { f(); }
    catch (const std::exception& e) { grc::fail(what, e); }
}

inline std::string alloc_refused(const char* what, size_t bytes, const std::string& state = {}) {
    return std::string(what) + ": " + std::to_string(bytes) + " bytes refused" + state;
}

inline constexpr const char* kMemInfoNoReport = "mem_info: the device does not report free memory (set ZES_ENABLE_SYSMAN=1)";

inline std::string elapsed_check(bool from_recorded, bool to_recorded, bool from_timing, bool to_timing) {
    if (!from_recorded || !to_recorded) return "event_elapsed_ms: an event was not recorded";
    if (!from_timing || !to_timing) return "event_elapsed_ms: an event was not created for timing";
    return {};
}

inline float ns_to_ms(uint64_t from_end, uint64_t to_end) {
    return (float) ((double) (int64_t) (to_end - from_end) / 1e6);
}

// Windows on a CUDA backend keeps 640 MiB of pinned memory back; everywhere else the reserve is empty.
inline uint64_t pin_reserve_mib(bool windows, bool cuda_backend) { return windows && cuda_backend ? 640 : 0; }

}  // namespace archi_own::gpu_host_m17_b70
