// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/kv_gather_b70.hpp - ArcHitecture Phase 16 Track K3: the Q4_0 and INT8 KV gathers of src/kernels/xe/kv_q4.cpp and
// kv_q8.cpp for the Arc Pro B70 (Xe2): the cells named by `ids` (step[kStepWidth] of them) are dequantized into FP16 scratch
// [id][kv_head][head_dim].  Header only (SYCL 2020), zero strata/* or src/* includes: the fp16 conversions of f16_bits.hpp and
// the block layouts are transcribed, so every scratch value is the engine's bit (0-ULP).  No `#pragma clang fp` (Track K3 rule).
//
// The kernels return the event; the caller waits when it has no stream.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace own::kv_gather_b70 {

constexpr int kStepWidth = 3;     // strata::kernels::kStepWidth: the step buffer's selection width
constexpr int kWarp = 32;
constexpr int kQ4Block = 32;      // QK4_0
constexpr int kQ8Group = 64;      // KV_Q8_GROUP: values per int8 scale

#pragma pack(push, 1)
struct BlockQ4_0 {
    uint16_t d;              // scale (fp16 bits)
    uint8_t qs[kQ4Block / 2];
};
#pragma pack(pop)
static_assert(sizeof(BlockQ4_0) == 18, "block_q4_0 must be 18 bytes");

// Round-to-nearest-even f32 -> fp16 bits (f16_bits.hpp, written out)
inline uint16_t f16_from_f32(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t rawexp = (x >> 23) & 0xFFu;
    int exp = (int) rawexp - 127 + 15;
    uint32_t man = x & 0x7FFFFFu;
    if (rawexp == 0xFFu) return (uint16_t) (sign | 0x7C00u | (man ? 0x200u : 0u));   // inf, or a quiet NaN
    if (exp >= 31) return (uint16_t) (sign | 0x7C00u);                             // finite overflow -> inf
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;                                // underflows to a signed zero
        man |= 0x800000u;                                                     // restore the implicit 1
        const uint32_t sh = (uint32_t) (14 - exp);
        uint32_t h = (man >> sh) & 0x3FFu;
        const uint32_t rem = man & ((1u << sh) - 1u);
        if (rem > (1u << (sh - 1)) || (rem == (1u << (sh - 1)) && (h & 1u))) ++h;
        return (uint16_t) (sign | h);
    }
    uint16_t h = (uint16_t) (sign | ((uint32_t) exp << 10) | (man >> 13));
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;                   // the carry may bump the exponent
    return h;
}

// Exact fp16 bits -> f32 (f16_bits.hpp, written out)
inline float f32_from_f16(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t ex = (h >> 10) & 0x1Fu, man = h & 0x3FFu;
    uint32_t out;
    if (ex == 0) {
        if (man == 0) {
            out = sign;
        } else {
            uint32_t m = man;
            int s = 0;
            while ((m & 0x400u) == 0) { m <<= 1; ++s; }
            out = sign | ((uint32_t) (113 - s) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (ex == 31) {
        out = sign | 0x7F800000u | (man << 13);
    } else {
        out = sign | ((ex - 15 + 127) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

// kv_gather_q4_step: one sub-group of 32 per Q4_0 block, 4 blocks a work-group.  The cache rows are the Hadamard-rotated K / V.
inline sycl::event kv_gather_q4_step_b70(sycl::queue& q, const uint8_t* k_q4, const uint8_t* v_q4, const int32_t* page_table,
                                         const int32_t* ids, const int32_t* step, int64_t max_ids, int kv_heads, int head_dim,
                                         int page_size, uint16_t* k_scratch, uint16_t* v_scratch) {
    const int blocks_per_head = head_dim / kQ4Block;
    const int64_t cap_blocks = max_ids * kv_heads * blocks_per_head;
    constexpr int rows_per_group = 4;
    const size_t groups = (size_t) ((cap_blocks + rows_per_group - 1) / rows_per_group);
    const int32_t* table = page_table;
    return q.parallel_for(sycl::nd_range<2>({groups * rows_per_group, kWarp}, {rows_per_group, kWarp}),
                          [=](sycl::nd_item<2> it) {
        const long long n_ids = (long long) step[kStepWidth];
        const int bytes_per_head = blocks_per_head * (int) sizeof(BlockQ4_0);    // 144
        const long long total_blocks = n_ids * kv_heads * blocks_per_head;
        const long long blk_idx = (long long) it.get_global_id(0);
        if (blk_idx >= total_blocks) return;
        const int t = (int) it.get_local_id(1);
        const long long id = blk_idx / (kv_heads * blocks_per_head);
        const int rem = (int) (blk_idx % (kv_heads * blocks_per_head));
        const int h = rem / blocks_per_head;
        const int b = rem % blocks_per_head;
        const int cell = ids[id];
        const long long page = (long long) table[cell / page_size];
        const long long row = (page * kv_heads + h) * page_size + (cell % page_size);
        const BlockQ4_0* k_blk = reinterpret_cast<const BlockQ4_0*>(k_q4 + row * bytes_per_head) + b;
        const BlockQ4_0* v_blk = reinterpret_cast<const BlockQ4_0*>(v_q4 + row * bytes_per_head) + b;
        const float kd = f32_from_f16(k_blk->d);
        const float vd = f32_from_f16(v_blk->d);
        const int j = t < 16 ? t : (t - 16);
        const uint8_t k_byte = k_blk->qs[j];
        const uint8_t v_byte = v_blk->qs[j];
        const int kq = (t < 16) ? ((k_byte & 0x0F) - 8) : ((k_byte >> 4) - 8);
        const int vq = (t < 16) ? ((v_byte & 0x0F) - 8) : ((v_byte >> 4) - 8);
        const long long dst_offset = ((id * kv_heads + h) * head_dim) + (b * kQ4Block + t);
        k_scratch[dst_offset] = f16_from_f32((float) kq * kd);
        v_scratch[dst_offset] = f16_from_f32((float) vq * vd);
    });
}

// kv_gather_q8_step: one work-item per 4 int8 values (an int8 scale per 64).
inline sycl::event kv_gather_q8_step_b70(sycl::queue& q, const int8_t* k_q, const int8_t* v_q, const uint16_t* k_scale,
                                         const uint16_t* v_scale, const int32_t* page_table, const int32_t* ids,
                                         const int32_t* step, int64_t max_ids, int kv_heads, int head_dim, int page_size,
                                         uint16_t* k_scratch, uint16_t* v_scratch) {
    const long long cap = max_ids * kv_heads * (head_dim / 4);
    const int32_t* table = page_table;
    return q.parallel_for(sycl::nd_range<1>((size_t) ((cap + 255) / 256) * 256, 256), [=](sycl::nd_item<1> it) {
        const long long n_ids = (long long) step[kStepWidth];
        const int per = head_dim / 4;
        const long long total = n_ids * kv_heads * per;
        const long long i = (long long) it.get_global_id(0);
        if (i >= total) return;
        const long long id = i / (kv_heads * (long long) per);
        const int rem = (int) (i % (kv_heads * (long long) per));
        const int h = rem / per, q4 = rem - h * per;
        const int cell = ids[id];
        const long long page = (long long) table[cell / page_size];
        const long long row = (page * kv_heads + h) * page_size + (cell % page_size);
        const int d = q4 * 4;
        const int groups = head_dim / kQ8Group;
        const float ks = f32_from_f16(k_scale[row * groups + d / kQ8Group]);
        const float vs = f32_from_f16(v_scale[row * groups + d / kQ8Group]);
        const int8_t* kc = k_q + row * head_dim + d;
        const int8_t* vc = v_q + row * head_dim + d;
        const long long dst = ((id * kv_heads + h) * (long long) per + q4) * 4;
        for (int j = 0; j < 4; ++j) {
            k_scratch[dst + j] = f16_from_f32((float) kc[j] * ks);
            v_scratch[dst + j] = f16_from_f32((float) vc[j] * vs);
        }
    });
}

}  // namespace own::kv_gather_b70
