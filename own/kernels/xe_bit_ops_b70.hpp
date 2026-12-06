// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/xe_bit_ops_b70.hpp - ArcHitecture X1: CUDA-style integer intrinsics (dp4a, byte_perm, vcmpne4, vsub4, vsubss4) and the i-quant decoders' word handling.
// Pure MIT, header only (SYCL 2020), no engine header.  Moved from src/kernels/xe/, whose headers now forward here.
#pragma once

#include "xe_device_helpers_b70.hpp"

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

#if defined(__SYCL_DEVICE_ONLY__) && !defined(__NVPTX__) && !defined(__AMDGCN__)
extern SYCL_EXTERNAL int __spirv_SDotKHR(int a, int b, int packed_format);   // 0: PackedVectorFormat4x8Bit
#endif

namespace own::xe_bits {

// ---- cuda_intrinsics ----
// cuda_intrinsics - CUDA's integer intrinsics as the Xe kernels ported from llama.cpp use them.
//
// __dp4a is SPIR-V's non-saturating 4x8-bit dot product (SPV_KHR_integer_dot_product, enabled for the device
// compile in CMakeLists.txt), which the B70 runs 4.2 times faster than the byte loop it replaces; CUDA's __dp4a
// does not saturate either, so the sum is the same integer.  The others are written out with their PTX meaning.
// Compiled for NVIDIA GPUs (__NVPTX__), __dp4a and __byte_perm are the PTX instructions themselves; sm_60 (Pascal
// GP100) has no dp4a instruction, and takes the byte loop, the same integer (upstream e200e08f's STRATA_DP4A).  For
// AMD GPUs (__AMDGCN__), the dot instruction of the GPU's family and v_perm_b32.
inline int dp4a(int a, int b, int c) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__) && STRATA_NV_ARCH >= 610
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#elif defined(__SYCL_DEVICE_ONLY__) && (defined(__GFX11__) || defined(__GFX12__))
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);   // v_dot4_i32_iu8, both operands signed, no clamp
#elif defined(__SYCL_DEVICE_ONLY__) && defined(__GFX10__)
    return __builtin_amdgcn_sdot4(a, b, c, false);                // RDNA2's v_dot4_i32_i8 (gfx103x), no clamp
#elif defined(__SYCL_DEVICE_ONLY__) && !defined(__NVPTX__) && !defined(__AMDGCN__)
    return c + __spirv_SDotKHR(a, b, 0);
#else
    for (int k = 0; k < 4; ++k) c += (int) (int8_t) (a >> (8 * k)) * (int) (int8_t) (b >> (8 * k));
    return c;
#endif
}

// __byte_perm(x, y, s): result byte i is byte ((s >> 4i) & 7) of the eight bytes y:x.  In 32-bit operations: the
// selector's bit 2 picks x or y, its low bits the byte.  A variable shift of the 64-bit y:x, as first written, costs
// several instructions on Xe, and the i-quant decoders call this per weight word (the B70's expert kernels were
// bound by these integer instructions, not by memory: the 2026-10-02-xe-decode-gpu record).
inline uint32_t byte_perm(uint32_t x, uint32_t y, uint32_t s) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
    return __nvvm_prmt(x, y, s & 0x7777u);   // prmt's default mode; bit 3 of each selector (sign replication) unused
#elif defined(__SYCL_DEVICE_ONLY__) && defined(__AMDGCN__)
    // v_perm_b32: selector bytes 0-3 pick from its second operand, 4-7 from its first, so the nibbles are spread to
    // bytes (as upstream's HIP backend does)
    const uint32_t sel = (s & 0x7u) | ((s & 0x70u) << 4) | ((s & 0x700u) << 8) | ((s & 0x7000u) << 12);
    return __builtin_amdgcn_perm(y, x, sel);
#else
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t sel = (s >> (4 * i)) & 7;
        const uint32_t src = (sel & 4) ? y : x;
        r |= ((src >> (8 * (sel & 3))) & 0xFF) << (8 * i);
    }
    return r;
#endif
}

// __vcmpne4: 0xFF in every byte where a and b differ.
// All four bytes at once: a byte of a ^ b is nonzero when its high bit is set or its low seven bits carry into it.
inline int vcmpne4(uint32_t a, uint32_t b) {
    const uint32_t x = a ^ b;
    const uint32_t t = (((x & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x) & 0x80808080u;
    return (int) ((t << 1) - (t >> 7));                 // (t >> 7) * 0xFF without the multiply
}

// __vsub4: bytewise a - b, modulo 256.
// All four bytes at once (Hacker's Delight 2-18): the high bits are set aside so no borrow crosses a byte.
inline int vsub4(uint32_t a, uint32_t b) {
    return (int) (((a | 0x80808080u) - (b & 0x7F7F7F7Fu)) ^ ((a ^ ~b) & 0x80808080u));
}

// __vsubss4: bytewise signed subtraction, saturated to [-128, 127].  All four bytes at once: the wrapped difference
// (as vsub4), then the bytes that overflowed (a and b of different signs, and the difference's sign not a's) take
// -128 or 127 by a's sign.
inline int vsubss4(int ai, int bi) {
    const uint32_t a = (uint32_t) ai, b = (uint32_t) bi;
    const uint32_t d = ((a | 0x80808080u) - (b & 0x7F7F7F7Fu)) ^ ((a ^ ~b) & 0x80808080u);
    const uint32_t o = (a ^ b) & (a ^ d) & 0x80808080u;
    const uint32_t m = (o << 1) - (o >> 7);             // 0xFF in the bytes that overflowed
    const uint32_t sat = 0x7F7F7F7Fu + ((a & 0x80808080u) >> 7);
    return (int) ((d & ~m) | (sat & m));
}


namespace iq {
// ---- iq_bits ----
// iq_bits - the i-quant decoders' word handling, shared by the dot products (iq_kernels.cpp) and
// the int8 matrix products (iq_mmq.cpp): unaligned words of a block, the grids' value pairs, the sign bytes, IQ4's
// 16-entry tables, Q2_0's codes and IQ1_M's block scale.  Transcribed from llama.cpp
// (ggml/src/ggml-cuda/vecdotq.cuh; MIT license, third_party/main/ggml/LICENSE, quoted in iq_kernels.cpp) through
// Strata's CUDA version.

inline int get_int_b2(const void* x, int i32) {
    const uint16_t* x16 = (const uint16_t*) x;
    return (int) ((uint32_t) x16[2 * i32 + 0] | ((uint32_t) x16[2 * i32 + 1] << 16));
}
inline int get_int_b4(const void* x, int i32) { return ((const int*) x)[i32]; }
// Two consecutive ints at a two-byte aligned address (get_int_b2 at i32 and i32 + 1): the aligned words around them,
// joined by shifts, instead of four 16-bit loads each with its own address.
struct U2 { uint32_t x, y; };
inline U2 get_int2_b2(const void* x, int i32) {
    const uintptr_t a = (uintptr_t) ((const uint8_t*) x + (size_t) 4 * i32);
    const uint32_t* w = (const uint32_t*) (a & ~(uintptr_t) 3);
    const uint32_t w0 = w[0], w1 = w[1];
    if ((a & 2) == 0) return {w0, w1};
    const uint32_t w2 = w[2];
    return {(w0 >> 16) | (w1 << 16), (w1 >> 16) | (w2 << 16)};
}
inline uint8_t byte_of(uint32_t v, int i) { return (uint8_t) (v >> (8 * i)); }
inline uint16_t half_of(uint32_t v, int i) { return (uint16_t) (v >> (16 * i)); }
// The 7-bit signs with their parity as bit 7 (CUDA's unpack_ksigns, one byte instead of four copies).
inline uint32_t ksigns_byte(uint8_t v) { return (uint32_t) (v ^ (sycl::popcount((uint32_t) v) & 1) << 7) & 0xFF; }
struct Int2 { int x, y; };
inline Int2 get_int_from_table_16(int q4, const int8_t* table) {
    const uint32_t* table32 = reinterpret_cast<const uint32_t*>(table);
    uint32_t tmp[2];
    const uint32_t sel = 0x32103210 | (((uint32_t) q4 & 0x88888888) >> 1);
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = xe_bits::byte_perm(table32[0], table32[1], (uint32_t) q4 >> shift);
        const uint32_t high = xe_bits::byte_perm(table32[2], table32[3], (uint32_t) q4 >> shift);
        tmp[i] = xe_bits::byte_perm(low, high, sel >> shift);
    }
    return {(int) xe_bits::byte_perm(tmp[0], tmp[1], 0x6420), (int) xe_bits::byte_perm(tmp[0], tmp[1], 0x7531)};
}
inline Int2 grid_pair(const uint64_t* grid, int index) {
    const uint64_t g = grid[index];
    return {(int) (uint32_t) g, (int) (uint32_t) (g >> 32)};
}
// four sign bits as a 0xFF byte mask each
inline uint32_t sign_mask(uint32_t nib) { return (((nib & 0xF) * 0x00204081u) & 0x01010101u) * 0xFFu; }

// Q2_0's four 2-bit codes of a byte (the lowest first) as four signed bytes code - 1: the bytes CUDA's __byte_perm
// table 0x020100FF gives.  The codes are spread to the low bits of the four bytes with two shift-and-mask steps, and
// each byte has 1 taken off without a borrow crossing bytes (its high bit set first, flipped back after).  On Xe the
// __byte_perm translation was about 30 integer instructions a call, and the expert down projections ran out of
// integer issue (VTune: ALU1 72% busy at 95 GB/s).
inline uint32_t q2_0_bytes(uint32_t b) {
    uint32_t t = (b | (b << 12)) & 0x000F000Fu;
    t = (t | (t << 6)) & 0x03030303u;
    return ((t | 0x80808080u) - 0x01010101u) ^ 0x80808080u;
}

// IQ1_M's FP16 block scale, its four nibbles spread over the tops of the four scale words.
inline float iq1m_scale(const uint16_t* sc) {
    const uint16_t u16 =
        (uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000));
    return (float) sycl::bit_cast<sycl::half>(u16);
}

}  // namespace iq

}  // namespace own::xe_bits
