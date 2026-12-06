// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/xe_rope_table_b70.hpp - ArcHitecture X1: the host-built RoPE cos/sin tables (moved from src/kernels/xe/rope.cpp).
// Pure MIT, header only, host code (no SYCL), no engine header.  Every (position, pair) is a pure function of (p, i) in
// float64 with no state shared between rows, so the positions split into row ranges filled by different threads with the very
// same code: the bits are the single-thread loop's.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

namespace own::rope_table {

template <class Fill>
inline void rope_rows_parallel(int max_pos, Fill fill) {
    constexpr int kParallelRows = 4096;
    const unsigned hw = std::thread::hardware_concurrency();
    const unsigned n = std::min<unsigned>(8u, hw);
    if (max_pos < kParallelRows || n < 2) {
        fill(0, max_pos);
        return;
    }
    struct JoinGuard {
        std::vector<std::thread> th;
        ~JoinGuard() { for (auto& t : th) if (t.joinable()) t.join(); }
    } guard;
    const int64_t max_pos64 = max_pos;
    const int64_t per = (max_pos64 + (int64_t) n - 1) / (int64_t) n;
    int next = 0;   // the first row not yet handed to a thread
    try {
        for (unsigned w = 1; w < n; ++w) {   // the caller keeps range 0 for itself
            const int64_t p0_64 = (int64_t) w * per;
            if (p0_64 >= max_pos64) break;
            const int p0 = (int) p0_64;
            const int p1 = (int) std::min<int64_t>(max_pos64, p0_64 + per);
            if (p0 >= p1) break;
            guard.th.emplace_back([&fill, p0, p1]() { fill(p0, p1); });
            next = p1;
        }
    } catch (...) {
        // thread creation failed: the caller fills what the started threads do not cover (below)
    }
    // the caller: range 0, then (after a failed thread creation) everything from the first row nobody was given
    const int first_end = (int) std::min<int64_t>(max_pos64, per);
    fill(0, first_end);
    const int covered = guard.th.empty() ? first_end : std::max(first_end, next);
    if (covered < max_pos) fill(covered, max_pos);
}

/// the plain table: inv = theta^(-2 i / n_rot), angle = p * inv; cos/sin tables of (max_pos, n_rot / 2) floats
inline void build(int n_rot, double theta, int max_pos, float* cos_tab, float* sin_tab) {
    const int half = n_rot / 2;
    rope_rows_parallel(max_pos, [=](int p0, int p1) {
        for (int p = p0; p < p1; ++p) {
            for (int i = 0; i < half; ++i) {
                // float64 throughout, in the reference's order: inv, then ang, then cos/sin
                const double inv = std::pow(theta, -2.0 * (double) i / (double) n_rot);
                const double ang = (double) p * inv;
                cos_tab[(size_t) p * half + i] = (float) std::cos(ang);
                sin_tab[(size_t) p * half + i] = (float) std::sin(ang);
            }
        }
    });
}

/// the scaled table (linear / YaRN): `fs` the frequency scale, `ms` the magnitude scale, `ext_factor` != 0 turns the YaRN
/// correction on with the ramp `ramp(i)` (a float in [0, 1]) per pair
template <class Ramp>
inline void build_scaled(int n_rot, double freq_base, double fs, double ms, double ext_factor, Ramp ramp, int max_pos,
                         float* cos_tab, float* sin_tab) {
    const int half = n_rot / 2;
    const bool correct = ext_factor != 0;   // ggml: the correction rides on ext_factor, not the type
    rope_rows_parallel(max_pos, [&](int p0, int p1) {
        for (int p = p0; p < p1; ++p) {
            for (int i = 0; i < half; ++i) {
                const double inv = std::pow(freq_base, -2.0 * (double) i / (double) n_rot);
                const double extrap = (double) p * inv;    // the trained angle, ggml's theta_extrap
                const double interp = fs * extrap;         // ggml's theta_interp
                double ang = interp;
                if (correct) {
                    const double r = (double) ramp(i) * ext_factor;
                    ang = interp * (1.0 - r) + extrap * r;
                }
                cos_tab[(size_t) p * half + i] = (float) (std::cos(ang) * ms);
                sin_tab[(size_t) p * half + i] = (float) (std::sin(ang) * ms);
            }
        }
    });
}

}  // namespace own::rope_table
