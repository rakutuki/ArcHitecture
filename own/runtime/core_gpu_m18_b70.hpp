// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/runtime/core_gpu_m18_b70.hpp - ArcHitecture Phase 18 Wave 2 (Track H1): the "raise this error type" callable that
// src/core/device.cpp spelled out as seven identical lambdas (zero strata/, zero SYCL).
#pragma once

namespace archi_own::core_gpu_m18_b70 {

// A fail-callback for the devext::* validators: throws E(message) for a const char* or a std::string message.
template <class E>
struct Thrower {
    template <class M>
    [[noreturn]] void operator()(const M& m) const { throw E(m); }
};

}  // namespace archi_own::core_gpu_m18_b70
