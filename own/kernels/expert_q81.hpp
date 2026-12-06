// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/expert_q81.hpp - ArcHitecture P15: the gate/up half of a routed MoE expert whose weights are i-quants
// (IQ3_XXS, IQ3_S, IQ2_S, IQ4_XS), against int8 (q8_1) activations, with SwiGLU and the q8_1 quantization of the
// result fused into the same launch.  Header only (SYCL 2020).
//
// What one launch computes.  The caller hands over G expert "groups"; group g has a weight blob (gate rows, then up
// rows, then down rows) and a run of entries [start[g], start[g+1]); entry e is one token's activation row x_tok(e)
// (n_embd values as q8_1 blocks of 32: fp16 scale, fp16 sum, 32 int8).  For every entry and every row r < n_ff:
//     g = dot(gate row r, x), u = dot(up row r, x), h[r] = silu(g) * u   (g and u optionally clamped first)
// and h is written as q8_1 blocks (32 rows a block): scale = amax / 127 (at most 65504), int8 = round half away
// from zero of h * (1 / scale), the block's fp16 sum.
//
// The weight formats are llama.cpp's (ggml-common.h, MIT): 256 values a super-block, fp16 super-block scale d, eight
// sub-blocks of 32 values.  What a value is:
//   IQ3_XXS  d * (0.5 + ls) / 2 * grid3xxs[index] byte, sign from a 7-bit pattern + parity, ls 4 bits a sub-block
//   IQ3_S    d * (1 + 2 ls) * grid3s[9-bit index] byte, one sign bit a value, ls 4 bits a sub-block
//   IQ2_S    d * (0.5 + ls) / 4 * grid2s[10-bit index] byte, one sign bit a value, ls 4 bits a half sub-block
//   IQ4_XS   d * (ls - 32) * kvalues[4-bit code], ls 6 bits a sub-block
//
// Bit-exactness: the "canonical" order.  The products are meant to come out bit for bit as the host engine's own
// expert path forms them (its CPU and GPU rows agree on one fixed order), so the floating-point steps here are those,
// and only those:
//   1. per super-block b and sub-block j, an exact integer I(b, j) = sum over the 32 values of (integer weight code
//      with its sign) * (int8 activation), times the integer sub-block factor (2 ls + 1, 1 + 2 ls, ls - 32);
//   2. T(b) = sum over j of I(b, j) - exact, so any split of the sub-blocks among work-items gives the same T(b);
//   3. c(b) = d(b) * dx(b) [* 1/4 for IQ3_XXS, * 1/8 for IQ2_S], dx(b) being the activation scale of the first
//      32 of super-block b (the activations come with one scale for every 256 values);
//   4. two running sums from 0: even super-blocks in increasing order, s_even = fma(c(b), float(T(b)), s_even), and
//      the odd ones the same way; the dot is s_even + s_odd.
// SwiGLU and the q8_1 scale use only exact IEEE steps (+, *, fma), never exp / division / a hardware reciprocal,
// so they too give one result everywhere (see silu_times and the q8 helpers).  The q8_1 block's amax and sum are
// the two halves of 32 values folded in half repeatedly (value i with value i + 16, then + 8, + 4, + 2, + 1).  A
// product that must stay rounded before an addition is kept from being fused into it (ARCHI_EXACT_FP).
//
// How work is split (this file's own choice): a work-group of 8 sub-groups x 16 lanes takes one group and one
// q8_1 block of h (32 rows of gate and the same 32 of up).  A sub-group takes 4 of the 32 rows, one at a time, with
// lanes 0-7 on the gate row and 8-15 on the up row; within those 8 lanes, lane m takes super-block parity m / 4 and
// the sub-blocks 2 (m % 4) and 2 (m % 4) + 1, so the integer sum T(b) is a 4-lane exchange and the parity sums meet
// in one more.  Up to 4 entries share each decoded weight word; their activations and the codebook sit in local
// memory.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

#include "iq_ggml_grids_mit.hpp"   // GGUF spec codebook constants (MIT)

#if defined(__clang__)
#define ARCHI_EXACT_FP _Pragma("clang fp contract(off)")
#else
#define ARCHI_EXACT_FP
#endif

#if defined(__SYCL_DEVICE_ONLY__)
extern SYCL_EXTERNAL int __spirv_SDotKHR(int, int, int);   // SPIR-V OpSDot, 4 x int8, format 0
#endif

namespace archi_own {

using own::iq_ggml::iq3xxs_grid;
using own::iq_ggml::iq3s_grid;
using own::iq_ggml::iq2s_grid;
using own::iq_ggml::kvalues_iq4nl;

// ggml type ids of the formats here
constexpr int kExIQ3XXS = 18, kExIQ3S = 21, kExIQ2S = 22, kExIQ4XS = 23;

// one expert's blob: gate rows at 0, up rows at up_off, down rows at down_off (row strides gu_row / down_row bytes)
struct ExpertShape {
    int n_embd = 0, n_ff = 0;
    std::size_t gu_row = 0, up_off = 0, down_off = 0, down_row = 0;
};
// the groups of one call (device pointers): blob address, entry runs (count + 1 values), the group count
struct ExpertGroups {
    const unsigned long long* blob = nullptr;
    const std::int32_t* start = nullptr;
    const std::int32_t* count = nullptr;
    std::size_t cap_groups = 0;
};
// optional (a test): the gate and up dot products as floats, entry e's row r at [e * n_ff + r]
struct ExpertDots {
    float* gate = nullptr;
    float* up = nullptr;
};

namespace exq {

constexpr int kLanes = 16;      // sub-group
constexpr int kWarps = 8;       // sub-groups a work-group
constexpr int kEnt = 4;         // entries a pass
constexpr int kQ81Words = 9;    // a q8_1 block as 32-bit words: scales, then 8 words of int8

template <int F> struct Quant;
template <> struct Quant<kExIQ3XXS> { static constexpr int bytes = 98; using G = std::uint32_t; static constexpr int ngrid = 256; };
template <> struct Quant<kExIQ3S> { static constexpr int bytes = 110; using G = std::uint32_t; static constexpr int ngrid = 512; };
template <> struct Quant<kExIQ2S> { static constexpr int bytes = 82; using G = std::uint64_t; static constexpr int ngrid = 1024; };
template <> struct Quant<kExIQ4XS> { static constexpr int bytes = 136; using G = std::int8_t; static constexpr int ngrid = 16; };

template <int F> inline const typename Quant<F>::G* codebook() {
    if constexpr (F == kExIQ3XXS) return iq3xxs_grid;
    else if constexpr (F == kExIQ3S) return iq3s_grid;
    else if constexpr (F == kExIQ2S) return iq2s_grid;
    else return kvalues_iq4nl;
}

inline int dot4x8(std::uint32_t a, std::uint32_t b, int acc) {
#if defined(__SYCL_DEVICE_ONLY__)
    return acc + __spirv_SDotKHR((int) a, (int) b, 0);
#else
    for (int i = 0; i < 4; ++i) acc += (int) (std::int8_t) (a >> (8 * i)) * (int) (std::int8_t) (b >> (8 * i));
    return acc;
#endif
}

inline float half_at(const std::uint8_t* p) { return (float) sycl::bit_cast<sycl::half>(*reinterpret_cast<const std::uint16_t*>(p)); }
// 32 bits at a 2-byte aligned address
inline std::uint32_t word2(const std::uint8_t* p) {
    const std::uint16_t* h = reinterpret_cast<const std::uint16_t*>(p);
    return (std::uint32_t) h[0] | ((std::uint32_t) h[1] << 16);
}
inline std::uint32_t word4(const std::uint8_t* p) { return *reinterpret_cast<const std::uint32_t*>(p); }

// bit i of the low four bits -> byte i all ones
inline std::uint32_t sign_bytes(std::uint32_t bits) {
    constexpr std::uint32_t kCopies = 1u | (1u << 7) | (1u << 14) | (1u << 21);   // bit i lands on bit 8 i (+ others)
    return (((bits & 15u) * kCopies) & 0x01010101u) * 0xFFu;
}
// the bytes of a positive grid word under `neg` (0xFF bytes) negated: invert, then add one in those bytes (a grid
// byte is never 0, so the one never carries into the next byte)
inline std::uint32_t with_signs(std::uint32_t grid_word, std::uint32_t neg) { return (grid_word ^ neg) + (neg & 0x01010101u); }

// Two sub-blocks of one super-block, decoded: 16 words of signed int8 (8 for each sub-block, in value order) and a
// factor for each run of 4 words.
struct Decoded {
    std::uint32_t w[16];
    int f[4];
};

// K consecutive 32-bit words at a 2-byte aligned address: K + 1 aligned loads, the halves joined when the address
// sits in the middle of a word
template <int K>
inline void words_at(const std::uint8_t* p, std::uint32_t (&o)[K]) {
    const std::uintptr_t a = reinterpret_cast<std::uintptr_t>(p);
    const std::uint32_t* base = reinterpret_cast<const std::uint32_t*>(a & ~(std::uintptr_t) 3);
    if ((a & 2) == 0) {
        for (int k = 0; k < K; ++k) o[k] = base[k];
        return;
    }
    std::uint32_t prev = base[0];
    for (int k = 0; k < K; ++k) {
        const std::uint32_t next = base[k + 1];
        o[k] = (prev >> 16) | (next << 16);
        prev = next;
    }
}
inline std::uint32_t byte_in(const std::uint32_t* words, int i) { return (words[i >> 2] >> (8 * (i & 3))) & 0xFFu; }
inline std::uint32_t half_word(const std::uint8_t* p) { return *reinterpret_cast<const std::uint16_t*>(p); }

template <int F>
inline void decode2(const std::uint8_t* blk, int q, const typename Quant<F>::G* grid, Decoded& o) {
    if constexpr (F == kExIQ3XXS) {
        // bytes: d (2) | 64 grid indices | 8 words: four 7-bit sign patterns + 4-bit ls, a sub-block each
        std::uint32_t idx[4], aux[2];
        words_at<4>(blk + 2 + 16 * q, idx);
        words_at<2>(blk + 66 + 8 * q, aux);
        for (int s = 0; s < 2; ++s) {
            const int factor = 2 * (int) (aux[s] >> 28) + 1;
            o.f[2 * s] = factor;
            o.f[2 * s + 1] = factor;
            for (int l = 0; l < 4; ++l) {
                const std::uint32_t s7 = (aux[s] >> (7 * l)) & 127u;
                const std::uint32_t sign8 = s7 | ((sycl::popcount(s7) & 1u) << 7);
                o.w[8 * s + 2 * l] = with_signs(grid[byte_in(idx, 8 * s + 2 * l)], sign_bytes(sign8));
                o.w[8 * s + 2 * l + 1] = with_signs(grid[byte_in(idx, 8 * s + 2 * l + 1)], sign_bytes(sign8 >> 4));
            }
        }
    } else if constexpr (F == kExIQ3S) {
        // bytes: d (2) | 64 index low bytes | 8 high-bit bytes | 32 sign bytes | 4 ls bytes (two nibbles each)
        std::uint32_t idx[4], sgn[2];
        words_at<4>(blk + 2 + 16 * q, idx);
        words_at<2>(blk + 74 + 8 * q, sgn);
        const std::uint32_t hi2 = half_word(blk + 66 + 2 * q);
        const std::uint32_t ls2 = blk[106 + q];
        for (int s = 0; s < 2; ++s) {
            const std::uint32_t hi = hi2 >> (8 * s);
            const int factor = 1 + 2 * (int) ((ls2 >> (4 * s)) & 15u);
            o.f[2 * s] = factor;
            o.f[2 * s + 1] = factor;
            for (int l = 0; l < 8; ++l) {
                const std::uint32_t code = byte_in(idx, 8 * s + l) | (((hi >> l) & 1u) << 8);
                const std::uint32_t sb = sgn[s] >> (8 * (l >> 1));
                o.w[8 * s + l] = with_signs(grid[code], sign_bytes((l & 1) ? sb >> 4 : sb));
            }
        }
    } else if constexpr (F == kExIQ2S) {
        // bytes: d (2) | 32 index low bytes | 32 sign bytes | 8 high-bit bytes (2 bits an index) | 8 ls bytes
        std::uint32_t idx[2], sgn[2];
        words_at<2>(blk + 2 + 8 * q, idx);
        words_at<2>(blk + 34 + 8 * q, sgn);
        const std::uint32_t hi2 = half_word(blk + 66 + 2 * q);
        const std::uint32_t ls2 = half_word(blk + 74 + 2 * q);
        for (int s = 0; s < 2; ++s) {
            const std::uint32_t hi = hi2 >> (8 * s), ls = (ls2 >> (8 * s)) & 0xFFu;
            o.f[2 * s] = 2 * (int) (ls & 15u) + 1;
            o.f[2 * s + 1] = 2 * (int) (ls >> 4) + 1;
            for (int l = 0; l < 4; ++l) {
                const std::uint32_t code = ((idx[s] >> (8 * l)) & 0xFFu) | (((hi >> (2 * l)) & 3u) << 8);
                const std::uint64_t g8 = grid[code];
                const std::uint32_t sb = sgn[s] >> (8 * l);
                o.w[8 * s + 2 * l] = with_signs((std::uint32_t) g8, sign_bytes(sb));
                o.w[8 * s + 2 * l + 1] = with_signs((std::uint32_t) (g8 >> 32), sign_bytes(sb >> 4));
            }
        }
    } else {
        // bytes: d (2) | ls high bits (u16, 2 bits a sub-block) | ls low nibbles (4) | 128 bytes of 4-bit codes
        const std::int8_t* tab = grid;
        const std::uint32_t lsh = *reinterpret_cast<const std::uint16_t*>(blk + 2);
        const std::uint32_t lsl = blk[4 + q];
        for (int s = 0; s < 2; ++s) {
            const int j = 2 * q + s;
            const int factor = (int) (((lsl >> (4 * s)) & 15u) | (((lsh >> (2 * j)) & 3u) << 4)) - 32;
            o.f[2 * s] = factor;
            o.f[2 * s + 1] = factor;
            for (int k = 0; k < 4; ++k) {
                const std::uint32_t c = word4(blk + 8 + 16 * j + 4 * k);   // codes of values 4k.. (low) and 16 + 4k.. (high)
                std::uint32_t lo = 0, hi = 0;
                for (int i = 0; i < 4; ++i) {
                    lo |= (std::uint32_t) (std::uint8_t) tab[(c >> (8 * i)) & 15u] << (8 * i);
                    hi |= (std::uint32_t) (std::uint8_t) tab[(c >> (8 * i + 4)) & 15u] << (8 * i);
                }
                o.w[8 * s + k] = lo;
                o.w[8 * s + 4 + k] = hi;
            }
        }
    }
}

// the activation scale's factor of a format's super-block (step 3)
template <int F> inline float block_scale(float d_weight, float d_act) {
    ARCHI_EXACT_FP
    const float c = d_weight * d_act;
    if constexpr (F == kExIQ3XXS) return c * 0.25f;
    else if constexpr (F == kExIQ2S) return c * 0.125f;
    else return c;
}

// ---- exact SwiGLU and q8 helpers (only +, *, fma; see the header comment)
inline std::uint32_t fbits(float v) { return sycl::bit_cast<std::uint32_t>(v); }
inline float bitsf(std::uint32_t u) { return sycl::bit_cast<float>(u); }

// 1 / v (v positive, normal, with a normal reciprocal): an estimate from the exponent field, then three
// Newton-Raphson refinements r <- r + r (1 - v r)
inline float recip_nr(float v) {
    ARCHI_EXACT_FP
    constexpr std::uint32_t kSeed = 0x7EF311C3u;
    float r = bitsf(kSeed - fbits(v));
    for (int it = 0; it < 3; ++it) r = sycl::fma(r, sycl::fma(-v, r, 1.0f), r);
    return r;
}

// e^x, x held to [-80, 80]: x = n ln2 + t with n = nearest integer to x / ln2 (by the 1.5 * 2^23 shifter) and ln2 in
// two pieces, e^t by its Taylor series to t^6 / 6! (Horner, fma), and n added to the exponent field
inline float exp_poly(float x) {
    ARCHI_EXACT_FP
    constexpr float kLog2e = 1.44269504f, kShift = 12582912.0f;
    constexpr float kLn2Hi = 0.693145752f, kLn2Lo = 1.42860677e-06f;
    constexpr float kTaylor[7] = {1.0f / 720.0f, 1.0f / 120.0f, 1.0f / 24.0f, 1.0f / 6.0f, 0.5f, 1.0f, 1.0f};
    const float xc = x < -80.0f ? -80.0f : (x > 80.0f ? 80.0f : x);   // a NaN passes
    const float scaled = xc * kLog2e;
    const float n = (scaled + kShift) - kShift;
    const float t = sycl::fma(-n, kLn2Lo, sycl::fma(-n, kLn2Hi, xc));
    float p = kTaylor[0];
    for (int i = 1; i < 7; ++i) p = sycl::fma(p, t, kTaylor[i]);
    return bitsf(fbits(p) + ((std::uint32_t) (int) n << 23));
}

// silu(g) * u = g / (1 + e^-g) * u, as (g * (1 / (1 + e^-g))) * u
inline float silu_times(float g, float u) {
    ARCHI_EXACT_FP
    const float den = 1.0f + exp_poly(-g);
    const float sg = g * recip_nr(den);
    return sg * u;
}

// the q8_1 scale for a block whose largest magnitude is amax (fp16 range kept)
inline float q8_step(float amax) {
    ARCHI_EXACT_FP
    const float step = amax * (1.0f / 127.0f);
    return step > 65504.0f ? 65504.0f : step;
}
inline float q8_step_inv(float step) { return step >= 1e-30f ? recip_nr(step) : 0.0f; }
inline std::int8_t q8_code(float v, float inv) {
    ARCHI_EXACT_FP
    const float scaled = v * inv;
    const float nudged = scaled < 0.0f ? scaled - 0.5f : scaled + 0.5f;
    const float held = nudged > 127.0f ? 127.0f : (nudged < -127.0f ? -127.0f : nudged);
    return (std::int8_t) (std::int32_t) held;
}
inline float fp16_range(float x) { return x > 65504.0f ? 65504.0f : (x < -65504.0f ? -65504.0f : x); }

template <int F>
sycl::event gate_up_launch(sycl::queue& q, const ExpertGroups& gr, const ExpertShape& sh, const std::int32_t* ent_tok,
                           const void* x_q81, void* h_q81, float clamp_limit, const ExpertDots& dots) {
    using G = typename Quant<F>::G;
    constexpr int n_codes = Quant<F>::ngrid, BB = Quant<F>::bytes, kGroupSize = kLanes * kWarps;
    const int xblk = sh.n_embd / 32, nsup = sh.n_embd / 256, n_hblock = sh.n_ff / 32;
    const std::size_t row_bytes = sh.gu_row, up_off = sh.up_off;
    const unsigned long long* blobs = gr.blob;
    const std::int32_t* starts = gr.start;
    const std::int32_t* count = gr.count;
    const std::uint32_t* xw = static_cast<const std::uint32_t*>(x_q81);
    std::uint8_t* hout = static_cast<std::uint8_t*>(h_q81);
    const float lim = clamp_limit;
    float* const dot_gate = dots.gate;
    float* const dot_up = dots.up;
    const int n_ff = sh.n_ff;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<G, 1> l_grid(sycl::range<1>(n_codes), h);
        sycl::local_accessor<std::uint32_t, 1> l_x(sycl::range<1>((std::size_t) kEnt * xblk * kQ81Words), h);
        sycl::local_accessor<float, 1> l_dot(sycl::range<1>((std::size_t) kEnt * 64), h);
        h.parallel_for(sycl::nd_range<2>({gr.cap_groups, (std::size_t) n_hblock * kGroupSize}, {1, (std::size_t) kGroupSize}),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kLanes)]] {
            ARCHI_EXACT_FP
            const int grp = (int) it.get_group(0);
            if (grp >= *count) return;   // the whole work-group
            const auto sg = it.get_sub_group();
            const int tid = static_cast<int>(it.get_local_linear_id());
            const int wid = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int hblock = (int) it.get_group(1);
            const int is_up = lane >> 3, m = lane & 7, par = m >> 2, qq = m & 3;
            {
                const G* table = codebook<F>();
                for (int c = tid; c < n_codes; c += kGroupSize) l_grid[c] = table[c];
            }
            const G* grid = l_grid.template get_multi_ptr<sycl::access::decorated::no>().get();
            const std::uint8_t* blob = reinterpret_cast<const std::uint8_t*>(blobs[grp]);
            const int e_first = starts[grp], e_last = starts[grp + 1];
            for (int ebase = e_first; ebase < e_last; ebase += kEnt) {
                const int n = sycl::min(kEnt, e_last - ebase);
                sycl::group_barrier(it.get_group());
                const int per_entry = xblk * kQ81Words;
                for (int w = tid; w < n * per_entry; w += kGroupSize) {   // the pass's activations, word by word
                    const int which = w / per_entry;
                    l_x[w] = xw[(std::size_t) ent_tok[ebase + which] * per_entry + (w - which * per_entry)];
                }
                sycl::group_barrier(it.get_group());
                for (int i = 0; i < 4; ++i) {
                    const int hr = wid + kWarps * i;                       // row within the block of 32
                    const int r = hblock * 32 + hr;
                    const std::uint8_t* row = blob + (is_up ? up_off : 0) + (std::size_t) r * row_bytes;
                    float acc[kEnt];
                    for (int e = 0; e < kEnt; ++e) acc[e] = 0.0f;
                    for (int k = 0; 2 * k < nsup; ++k) {
                        const int b = 2 * k + par;
                        const bool on = b < nsup;
                        const int bb = on ? b : 0;
                        const std::uint8_t* blk = row + (std::size_t) bb * BB;
                        Decoded dw;
                        decode2<F>(blk, qq, grid, dw);
                        const float dwt = half_at(blk);
                        for (int e = 0; e < kEnt; ++e) {
                            if (e >= n) break;                             // n: the whole work-group's
                            const std::uint32_t* xa = &l_x[(std::size_t) (e * xblk + 8 * bb + 2 * qq) * kQ81Words];
                            int t = 0;
                            for (int s = 0; s < 2; ++s) {
                                const std::uint32_t* xsub = xa + s * kQ81Words + 1;
                                int lo = 0, up = 0;
                                for (int w = 0; w < 4; ++w) lo = dot4x8(dw.w[8 * s + w], xsub[w], lo);
                                for (int w = 4; w < 8; ++w) up = dot4x8(dw.w[8 * s + w], xsub[w], up);
                                t += lo * dw.f[2 * s] + up * dw.f[2 * s + 1];
                            }
                            t += sycl::permute_group_by_xor(sg, t, 1);
                            t += sycl::permute_group_by_xor(sg, t, 2);
                            const float dx = (float) sycl::bit_cast<sycl::half>(
                                (std::uint16_t) l_x[(std::size_t) (e * xblk + 8 * bb) * kQ81Words]);
                            const float c = block_scale<F>(dwt, dx);
                            if (on) acc[e] = sycl::fma(c, (float) t, acc[e]);
                        }
                    }
                    for (int e = 0; e < kEnt; ++e) {
                        if (e >= n) break;
                        const float v = acc[e] + sycl::permute_group_by_xor(sg, acc[e], 4);
                        if (m == 0) {
                            l_dot[e * 64 + is_up * 32 + hr] = v;
                            float* dbg = is_up ? dot_up : dot_gate;
                            if (dbg != nullptr) dbg[(std::size_t) (ebase + e) * n_ff + r] = v;
                        }
                    }
                }
                sycl::group_barrier(it.get_group());
                if (wid < n) {
                    // entry ebase + wid: lane j holds h rows j and j + 16 of the block
                    float g0 = l_dot[wid * 64 + lane], u0 = l_dot[wid * 64 + 32 + lane];
                    float g1 = l_dot[wid * 64 + 16 + lane], u1 = l_dot[wid * 64 + 48 + lane];
                    if (lim > 0.0f) {
                        g0 = g0 < lim ? g0 : lim;
                        g1 = g1 < lim ? g1 : lim;
                        u0 = u0 < -lim ? -lim : (u0 > lim ? lim : u0);
                        u1 = u1 < -lim ? -lim : (u1 > lim ? lim : u1);
                    }
                    const float h0 = silu_times(g0, u0), h1 = silu_times(g1, u1);
                    float amax = sycl::fmax(sycl::fabs(h0), sycl::fabs(h1));
                    float sum = h0 + h1;
                    for (int o = 8; o > 0; o >>= 1) {
                        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, o));
                        sum = sum + sycl::permute_group_by_xor(sg, sum, o);
                    }
                    const float d = q8_step(amax), inv = q8_step_inv(d);
                    std::uint8_t* blk = hout + ((std::size_t) (ebase + wid) * n_hblock + hblock) * (kQ81Words * 4);
                    blk[4 + lane] = (std::uint8_t) q8_code(h0, inv);
                    blk[4 + 16 + lane] = (std::uint8_t) q8_code(h1, inv);
                    if (lane == 0) {
                        const std::uint32_t lo = sycl::bit_cast<std::uint16_t>(sycl::half(d));
                        const std::uint32_t hi = sycl::bit_cast<std::uint16_t>(sycl::half(fp16_range(sum)));
                        *reinterpret_cast<std::uint32_t*>(blk) = lo | (hi << 16);
                    }
                }
            }
        });
    });
}

}  // namespace exq

inline int expert_fmt_bytes(int fmt) {
    return fmt == kExIQ3XXS ? exq::Quant<kExIQ3XXS>::bytes : fmt == kExIQ3S ? exq::Quant<kExIQ3S>::bytes
           : fmt == kExIQ2S ? exq::Quant<kExIQ2S>::bytes : fmt == kExIQ4XS ? exq::Quant<kExIQ4XS>::bytes : 0;
}

// whether expert_gate_up takes this format and shape
inline bool expert_gate_up_has(int fmt, const ExpertShape& s) {
    const int bb = expert_fmt_bytes(fmt);
    return bb > 0 && s.n_embd > 0 && s.n_embd % 256 == 0 && s.n_embd <= 4096 && s.n_ff > 0 && s.n_ff % 32 == 0 &&
           s.gu_row == (std::size_t) (s.n_embd / 256) * (std::size_t) bb && s.up_off == (std::size_t) s.n_ff * s.gu_row;
}

// the launch (expert_gate_up_has first): h_q81 gets entry e's n_ff / 32 blocks at block e * (n_ff / 32)
inline sycl::event expert_gate_up(sycl::queue& q, int fmt, const ExpertGroups& g, const ExpertShape& s,
                                  const std::int32_t* ent_tok, const void* x_q81, void* h_q81, float clamp_limit,
                                  const ExpertDots& dots = ExpertDots{}) {
    switch (fmt) {
        case kExIQ3XXS: return exq::gate_up_launch<kExIQ3XXS>(q, g, s, ent_tok, x_q81, h_q81, clamp_limit, dots);
        case kExIQ3S: return exq::gate_up_launch<kExIQ3S>(q, g, s, ent_tok, x_q81, h_q81, clamp_limit, dots);
        case kExIQ2S: return exq::gate_up_launch<kExIQ2S>(q, g, s, ent_tok, x_q81, h_q81, clamp_limit, dots);
        default: return exq::gate_up_launch<kExIQ4XS>(q, g, s, ent_tok, x_q81, h_q81, clamp_limit, dots);
    }
}

}  // namespace archi_own
