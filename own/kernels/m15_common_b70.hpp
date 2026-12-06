// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/m15_common_b70.hpp - ArcHitecture Phase 15 common MIT primitives, POD descriptors,
// and per-track runtime kill-switches (default ON = 1, 0 = legacy fallback in strata_kernels_legacy).
// Zero strata/* or src/kernels/xe/* includes. Zero #pragma clang fp. Zero h.depends_on / queue wait.
#pragma once

#include <sycl/sycl.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__SYCL_DEVICE_ONLY__) && !defined(__NVPTX__) && !defined(__AMDGCN__)
extern SYCL_EXTERNAL int __spirv_SDotKHR(int a, int b, int packed_format);
#endif

namespace own::m15 {

inline bool read_env_default_on(const char* name) {
#if defined(_WIN32)
    char* buf = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || buf == nullptr) return true;
    const bool on = !(buf[0] == '0' && buf[1] == '\0');
    std::free(buf);
    return on;
#else
    const char* v = std::getenv(name);
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
#endif
}

inline bool master_own_on() {
    static const bool on = read_env_default_on("STRATA_M15_OWN");
    return on;
}

template <int TrackId>
struct TrackSwitch {
    static std::atomic<int>& override_cell() {
        static std::atomic<int> cell{-1};
        return cell;
    }
    static void set_override(int mode) { override_cell().store(mode, std::memory_order_relaxed); }
    static bool enabled(const char* env_name) {
        const int ov = override_cell().load(std::memory_order_relaxed);
        if (ov >= 0) return ov != 0;
        static const bool env_val = read_env_default_on(env_name);
        return master_own_on() && env_val;
    }
};

// Track 4: router.cpp / gr.cpp / shared_expert.cpp
inline bool router_gr_own_on() { return TrackSwitch<4>::enabled("STRATA_M15_ROUTER_GR_OWN"); }
inline void set_router_gr_override(int mode) { TrackSwitch<4>::set_override(mode); }

// Track 2: native_mmvq.cpp (non-5 types + aux kernels)
inline bool mmvq_own_on() { return TrackSwitch<2>::enabled("STRATA_M15_MMVQ_OWN"); }
inline void set_mmvq_override(int mode) { TrackSwitch<2>::set_override(mode); }

// Track 3: s2_expert_grouped.cpp / s_gemv.cpp / s2_gemv.cpp
inline bool gemv_own_on() { return TrackSwitch<3>::enabled("STRATA_M15_GEMV_OWN"); }
inline void set_gemv_override(int mode) { TrackSwitch<3>::set_override(mode); }

// Track 1: iq_kernels.cpp
inline bool iq_own_on() { return TrackSwitch<1>::enabled("STRATA_M15_IQ_OWN"); }
inline void set_iq_override(int mode) { TrackSwitch<1>::set_override(mode); }

// POD mirror of strata::kernels::NativeExpertLayout (zero strata header dependency).
struct ExpertLayoutPod {
    int gu_type = 0;
    int up_type = 0;
    int d_type = 0;
    int n_embd = 0;
    int n_ff = 0;
    std::size_t gu_row = 0;
    std::size_t up_row = 0;
    std::size_t d_row = 0;
    std::size_t up_off = 0;
    std::size_t down_off = 0;
    int had_block = 0;
    const std::int8_t* d_signs = nullptr;
};

// POD mirror of strata::kernels::SForm (zero strata header dependency).
struct SFormPod {
    int code_bits = 0;    // 4 or 8
    int code_bias = 0;
    int group_elems = 0;  // 16, 32, 64, 256
    int codebook_id = 0;  // 0 = Affine, 1 = Iq4Nl
    bool has_offset = false;
};

// Bit-exact RNE f32 -> fp16 bits (matches IEEE-754 RNE and include/strata/kernels/f16_bits.hpp).
inline std::uint16_t f16_from_f32_bits(float f) {
    const std::uint32_t x = sycl::bit_cast<std::uint32_t>(f);
    const std::uint32_t sign = (x >> 16) & 0x8000u;
    const std::uint32_t rawexp = (x >> 23) & 0xFFu;
    const int exp = static_cast<int>(rawexp) - 127 + 15;
    std::uint32_t man = x & 0x7FFFFFu;
    if (rawexp == 0xFFu) return static_cast<std::uint16_t>(sign | 0x7C00u | (man ? 0x200u : 0u));
    if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return static_cast<std::uint16_t>(sign);
        man |= 0x800000u;
        const std::uint32_t sh = static_cast<std::uint32_t>(14 - exp);
        std::uint32_t h = (man >> sh) & 0x3FFu;
        const std::uint32_t rem = man & ((1u << sh) - 1u);
        if (rem > (1u << (sh - 1)) || (rem == (1u << (sh - 1)) && (h & 1u))) ++h;
        return static_cast<std::uint16_t>(sign | h);
    }
    std::uint16_t h = static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | (man >> 13));
    const std::uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return h;
}

// Exact fp16 bits -> f32 (subnormals preserved).
inline float f32_from_f16_bits(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const std::uint32_t ex = (h >> 10) & 0x1Fu;
    const std::uint32_t man = h & 0x3FFu;
    std::uint32_t out = 0;
    if (ex == 0) {
        if (man == 0) {
            out = sign;
        } else {
            std::uint32_t m = man;
            int s = 0;
            while ((m & 0x400u) == 0) { m <<= 1; ++s; }
            out = sign | (static_cast<std::uint32_t>(113 - s) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (ex == 31u) {
        out = sign | 0x7F800000u | (man << 13);
    } else {
        out = sign | ((ex - 15u + 127u) << 23) | (man << 13);
    }
    return sycl::bit_cast<float>(out);
}

// Bit-exact RNE f32 -> bf16 bits (quiet NaN preserved).
inline std::uint16_t bf16_from_f32_bits(float f) {
    std::uint32_t i = sycl::bit_cast<std::uint32_t>(f);
    if ((i & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<std::uint16_t>((i >> 16) | 64u);
    i = (i + ((i >> 16) & 1u) + 0x7FFFu) & 0xFFFF0000u;
    return static_cast<std::uint16_t>(i >> 16);
}

inline float f32_from_bf16_bits(std::uint16_t h) {
    return sycl::bit_cast<float>(static_cast<std::uint32_t>(h) << 16);
}

// Signed 4x8-bit dot product accumulate (DP4A / SPIR-V SDotKHR on Xe2).
inline int dp4a(int a, int b, int c) {
#if defined(__SYCL_DEVICE_ONLY__) && !defined(__NVPTX__) && !defined(__AMDGCN__)
    return c + __spirv_SDotKHR(a, b, 0);
#else
    for (int k = 0; k < 4; ++k) c += static_cast<int>(static_cast<std::int8_t>(a >> (8 * k))) *
                                     static_cast<int>(static_cast<std::int8_t>(b >> (8 * k)));
    return c;
#endif
}

inline std::uint32_t byte_perm(std::uint32_t x, std::uint32_t y, std::uint32_t s) {
    std::uint32_t r = 0;
    for (int i = 0; i < 4; ++i) {
        const std::uint32_t sel = (s >> (4 * i)) & 7u;
        const std::uint32_t src = (sel & 4u) ? y : x;
        r |= ((src >> (8u * (sel & 3u))) & 0xFFu) << (8u * i);
    }
    return r;
}

inline int vcmpne4(std::uint32_t a, std::uint32_t b) {
    const std::uint32_t x = a ^ b;
    const std::uint32_t t = (((x & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x) & 0x80808080u;
    return static_cast<int>((t << 1) - (t >> 7));
}

inline int vsub4(std::uint32_t a, std::uint32_t b) {
    return static_cast<int>(((a | 0x80808080u) - (b & 0x7F7F7F7Fu)) ^ ((a ^ ~b) & 0x80808080u));
}

inline int vsubss4(int ai, int bi) {
    const std::uint32_t a = static_cast<std::uint32_t>(ai);
    const std::uint32_t b = static_cast<std::uint32_t>(bi);
    const std::uint32_t d = ((a | 0x80808080u) - (b & 0x7F7F7F7Fu)) ^ ((a ^ ~b) & 0x80808080u);
    const std::uint32_t o = (a ^ b) & (a ^ d) & 0x80808080u;
    const std::uint32_t m = (o << 1) - (o >> 7);
    const std::uint32_t sat = 0x7F7F7F7Fu + ((a & 0x80808080u) >> 7);
    return static_cast<int>((d & ~m) | (sat & m));
}

// 32-lane sub-group XOR reduction (descending 16 -> 1), preserving exact FP addition tree order.
template <typename T>
inline T warp_sum32(const sycl::sub_group& sg, T v) {
    for (int off = 16; off > 0; off >>= 1) v += sycl::permute_group_by_xor(sg, v, off);
    return v;
}

inline float warp_max32(const sycl::sub_group& sg, float v) {
    for (int off = 16; off > 0; off >>= 1) v = sycl::fmax(v, sycl::permute_group_by_xor(sg, v, off));
    return v;
}

}  // namespace own::m15
