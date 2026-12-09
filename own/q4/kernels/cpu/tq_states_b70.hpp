// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/cpu/tq_states_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/cpu/tq_states_b70.hpp - the 32 trellis states of one TQ2_T / TQK6 / TQK7 block in plain C++ (Phase 17
// Track C3).  Baseline x86-64 / any ISA safe: no intrinsics.  Host-only; no strata/*, src/*, third_party/*, ggml*.h or
// <sycl/sycl.hpp> include.  Used by tq_cpu_b70.hpp (scalar), tq_avx2_b70.hpp and tq_avx512_b70.hpp.
//
// TQ2_T (K = 8): state t = qs[(t + 31) % 32] << 8 | qs[t], masked to 15 bits.
// TQK (K = 6, 7): the 16 stream bits from bit (31 - t)*K, LSB first, circular modulo 32*K bits, masked to 15 bits.
// Every window is one unaligned 32-bit little-endian read inside the block's 4*K bytes, except the windows that run
// past the end (t = 0 and 1), which read a 64-bit view of the last four bytes followed by the first four.
#pragma once

#include <cstdint>
#include <cstring>

#include "cpu_common_b70.hpp"

namespace own::cpu::tq {

inline constexpr int kMaxTokens = 8;    // largest token group per call
inline constexpr int kMaxN = 4096;      // widest row the kernels take

// Everything below is internal to each including TU (anonymous namespace): the AVX2 / AVX-512 TUs get their own copies, so
// the linker can never pick a copy compiled with AVX for the baseline TU (ISA separation, #795).
namespace {

inline constexpr std::uint32_t kStateMask = TQ_STATE_MASK;   // 0x7fff (TQ_STATE_BITS = 15)
static_assert(TQ_STATE_BITS == 15u && kStateMask == 0x7fffu, "trellis state is 15 bits");

inline std::uint32_t ld32(const std::uint8_t* p) {
    std::uint32_t v;
    std::memcpy(&v, p, 4);
    return v;   // x86 (and every target this builds for) is little-endian
}

inline std::uint16_t ld16(const std::uint8_t* p) {
    std::uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

/// fp16 bits -> float, exact (the block scales and the Q8_0 activation scales).
inline float half_to_float(std::uint16_t h) { return h2f_strict(h); }

/// State t alone (t a constant after unrolling); `wrap` = state_wrap<KB>(qs) for the TQK windows past the end.
template <int KB>
inline std::uint64_t state_wrap(const std::uint8_t* qs) {
    if constexpr (KB == 8) return 0;
    else return (std::uint64_t) ld32(qs + 4 * KB - 4) | ((std::uint64_t) ld32(qs) << 32);
}

template <int KB>
inline std::uint32_t state_at(const std::uint8_t* qs, std::uint64_t wrap, int t) {
    if constexpr (KB == 8) {
        return (((std::uint32_t) qs[(t + 31) & 31] << 8) | qs[t]) & kStateMask;
    } else {
        constexpr int NB = 4 * KB;
        const int off = (31 - t) * KB, b = off >> 3;
        const std::uint32_t v = b + 4 <= NB ? ld32(qs + b) >> (off & 7) : (std::uint32_t) (wrap >> (off - 8 * (NB - 4)));
        return v & kStateMask;
    }
}

template <int KB>
inline void states32(const std::uint8_t* qs, std::uint32_t* st) {
    if constexpr (KB == 8) {
        st[0] = (((std::uint32_t) qs[31] << 8) | qs[0]) & kStateMask;
#if defined(__GNUC__)
#pragma GCC unroll 31
#endif
        for (int t = 1; t < 32; ++t) st[t] = (((std::uint32_t) qs[t - 1] << 8) | qs[t]) & kStateMask;
    } else {
        constexpr int NB = 4 * KB;
        const std::uint64_t wrap = (std::uint64_t) ld32(qs + NB - 4) | ((std::uint64_t) ld32(qs) << 32);
#if defined(__GNUC__)
#pragma GCC unroll 32
#endif
        for (int t = 0; t < 32; ++t) {
            const int off = (31 - t) * KB, b = off >> 3;
            const std::uint32_t v =
                b + 4 <= NB ? ld32(qs + b) >> (off & 7) : (std::uint32_t) (wrap >> (off - 8 * (NB - 4)));
            st[t] = v & kStateMask;
        }
    }
}

}  // namespace

}  // namespace own::cpu::tq
