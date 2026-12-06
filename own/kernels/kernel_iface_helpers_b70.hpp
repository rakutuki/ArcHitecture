// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/kernels/kernel_iface_helpers_b70.hpp - the small branching helpers behind include/strata/kernels/sampler.hpp
// and swiglu_clamp.hpp (penalty-history rows of a verify window, the experts' SwiGLU clamp).  Pure MIT, header only,
// no engine types; usable from host and from SYCL device code (plain arithmetic, no allocation).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace archi::kernels {

/// The penalty-history rows of a verify window, on the host: row t of `out` (T rows of `h` slots) is the last `h`
/// tokens of `tail[0..n_tail)` followed by `window[0..t]`, most recent LAST, -1 in the unused front slots.
inline void penalty_rows(const int32_t* tail, int64_t n_tail, const int32_t* window, int T, int h, int32_t* out) {
    for (int t = 0; t < T; ++t) {
        int32_t* row = out + (size_t) t * (size_t) h;
        const int64_t avail = n_tail + t + 1;                      // tail + window[0..t]
        const int take = (int) std::min<int64_t>(h, avail);
        std::fill(row, row + (h - take), -1);
        for (int j = 0; j < take; ++j) {
            const int64_t i = avail - take + j;                     // index into (tail, window)
            row[h - take + j] = i < n_tail ? tail[i] : window[i - n_tail];
        }
    }
}

/// gate <= lim, -lim <= up <= lim when lim > 0 (host and device); lim <= 0 leaves both as they are.
inline void swiglu_clamp(float& gate, float& up, float lim) {
    const bool on = lim > 0.0f;
    const float g = gate < lim ? gate : lim;
    const float u = up < -lim ? -lim : (up > lim ? lim : up);
    gate = on ? g : gate;
    up = on ? u : up;
}

/// silu(gate) * up after the clamp: with lim 0, the expression the CPU kernels always used.
inline float swiglu_host(float gate, float up, float lim) {
    swiglu_clamp(gate, up, lim);
    return (gate / (1.f + std::exp(-gate))) * up;
}

}  // namespace archi::kernels
