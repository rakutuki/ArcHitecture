// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/qsa_ops_b70.hpp - ArcHitecture M5-3: the QSA layer's rotary / KV-append / indexer / gate kernels for the
// Arc Pro B70 (Xe2).  Header only (SYCL 2020).  Every kernel computes each output element with the same expression, in the
// same order, as the engine's kernel (src/prefill/kernels.cpp: rope, kv_append; src/kernels/xe: rope.cpp, kv_q8.cpp,
// native_qsa_indexer.cpp, native_qsa.cpp, kv_q4.cpp), so the results are the same bits.
//
// Windows `icx` (clang-cl) ignores -ffp-contract=off and by default allows contraction, reassociation and reciprocal
// hoisting.  Every function here that does arithmetic therefore starts with `#pragma clang fp reciprocal(off)`: no
// `x * (1/d)` for `x / d` (kv_append, kv_append_q8_steps, gate, rms norm, indexer, q4).  `#pragma clang fp contract(off)`
// is deliberately NOT used: in an Intel IGC SPIR-V device image a single `OpExecutionMode ContractionOff` also turns off
// FMA contraction in the `OpenCL.std pow` expansion of the other kernels in that image (prefill_rope_b70,
// qsa_rms_norm_rope_b70, qsa_indexer_*), which gave 1-ULP differences at pair=2,3.  The legacy icx build keeps
// contraction ON for the QSA/Head kernels, so the a*c - b*s and x*id + 8.5f expressions may contract to fma here too.
// The explicit fma of the indexer's SCALE (sycl::fma(0.25f, sum, 0.0f)) stays an fma.
//
// Reductions that are not exact in any order are kept in the engine's order:
//   qsa_rms_norm_rope   SIMD32 (reqd_sub_group_size(32)), one column a lane, work-group 256: the sub-group xor 16..1 sum of
//                       the lane's square, the 8 warp sums through local memory, then the engine's second xor 16..1 sum
//                       over 32 lanes (lanes 8.. hold 0)
//   indexer             the same two-level sum with 4 live warps (D = 128): the second level is ((p0 + p2) + (p1 + p3)),
//                       exactly what the 32-lane xor tree gives with zeros in lanes 4.. (x + 0 == x), so the work-group is
//                       128 instead of 256 and the idle half is gone
//   q4 group max        a max with a total order (|x|, then the larger value): any order is the same
//   amax (q8 / int8)    fmax is exact: any order is the same
// The launch shape changes only where the result cannot: rope takes a work-group a token and computes each pair's cos / sin
// once for all heads; kv_append_q8_steps takes four values a lane (16-byte loads, 4-byte stores); the gate takes four values
// a work-item; the q4 batch append does K and V in one launch; the indexer's work-group is 128.
//
// Dependencies: <sycl/sycl.hpp>, b70_float_bits.hpp, b70_rope_math.hpp (MIT headers, no link
// dependency unless the convenience overloads that read the process's rope tables are called).  KvHostPools,
// QsaIndexerBuffers and QsaIndexerLayers are mirrored by HostPools / IndexerBuffers / IndexerLayers below (same fields; each
// converts implicitly from the engine's struct), so the engine libraries need not share headers.
// All kernels assume an in-order queue (the engine's stream), as the engine's multi-launch functions do.
//
// Own-kernel mask (the caller's STRATA_*_OWN style bit mask, bit 0..7): see QsaOpsMask.
#pragma once

#include <sycl/sycl.hpp>
#include "runtime/env_b70.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

#include "b70_float_bits.hpp"
#include "b70_rope_math.hpp"

namespace own::qsa_ops_b70 {

// The bits a caller's own-kernel mask gives these kernels.
enum QsaOpsMask : unsigned {
    kMaskPrefillRope = 1u << 0,        // prefill_rope_b70
    kMaskPrefillKvAppend = 1u << 1,    // prefill_kv_append_b70
    kMaskRmsNormRope = 1u << 2,        // qsa_rms_norm_rope_b70
    kMaskKvAppendQ8Steps = 1u << 3,    // kv_append_q8_steps_b70
    kMaskIndexer = 1u << 4,            // qsa_indexer_append_steps_b70 / _steps_layers_b70 / _batch_b70
    kMaskGateApply = 1u << 5,          // qsa_gate_apply_b70
    kMaskKvAppendQ4 = 1u << 6,         // kv_append_q4_b70 / kv_append_q4_steps_b70
    kMaskFwht256 = 1u << 7,            // fwht256_b70
};
inline bool mask_on(unsigned mask, unsigned bit) { return (mask & bit) != 0; }

constexpr int kStepPos = 0;       // the engine's kStepPos (qsa.hpp): the new cell's position in a step buffer
constexpr int kWarp = 32;
constexpr int kKvHeads = 2;       // the prompt path's kv_append geometry (kernels.cpp): 2 kv heads of 256
constexpr int kKvHeadDim = 256;
constexpr int kKvGroup = 64;      // values per int8 scale (KV_Q8_GROUP)
constexpr int kQ4Block = 32;      // QK4_0
constexpr int kQ4BlockBytes = 18; // sizeof(block_q4_0)
constexpr int kIdxD = 128, kIdxR = 4, kRot = 64;
constexpr int kIdxThreads = 128;  // work-group of the indexer (the engine's 256 has 128 idle items)

// The host copy / staging pool of one layer: the engine's KvHostPools' fields.
struct HostPools {
    uint16_t* k_pool = nullptr;
    uint16_t* v_pool = nullptr;
    int8_t* k_q = nullptr;
    int8_t* v_q = nullptr;
    uint16_t* k_scale = nullptr;
    uint16_t* v_scale = nullptr;
    uint8_t* k_q4 = nullptr;
    uint8_t* v_q4 = nullptr;
    HostPools() = default;
    template <class P>
    HostPools(const P& p)   // implicit, from KvHostPools
        : k_pool(p.k_pool), v_pool(p.v_pool), k_q(p.k_q), v_q(p.v_q), k_scale(p.k_scale), v_scale(p.v_scale),
          k_q4(p.k_q4), v_q4(p.v_q4) {}
    template <class P>
    static HostPools from(const P* p) { return p ? HostPools(*p) : HostPools(); }
};

// the engine's QsaIndexerBuffers' fields.
struct IndexerBuffers {
    float* tail = nullptr;
    float* dead = nullptr;
    float* pooled = nullptr;
    int32_t* block_pos = nullptr;
    uint16_t* pooled_bf16 = nullptr;   // ArcHitecture M8-1: a BF16 mirror of `pooled` (ARCHI_M8_QSA_POOLED_BF16), or null
    IndexerBuffers() = default;
    template <class B>
    IndexerBuffers(const B& b)
        : tail(b.tail), dead(b.dead), pooled(b.pooled), block_pos(b.block_pos), pooled_bf16(b.pooled_bf16) {}
};

// the engine's QsaIndexerLayers' fields.
struct IndexerLayers {
    static constexpr int kMax = 16;
    const float* gamma[kMax] = {};
    const float* tail_src[kMax] = {};
    float* tail[kMax] = {};
    float* dead[kMax] = {};
    float* pooled[kMax] = {};
    int32_t* block_pos[kMax] = {};
    uint16_t* pooled_bf16[kMax] = {};   // ArcHitecture M8-1: the BF16 mirrors of `pooled`, or null
    IndexerLayers() = default;
    template <class L>
    IndexerLayers(const L& l) {
        for (int i = 0; i < kMax; ++i) {
            gamma[i] = l.gamma[i];
            tail_src[i] = l.tail_src[i];
            tail[i] = l.tail[i];
            dead[i] = l.dead[i];
            pooled[i] = l.pooled[i];
            block_pos[i] = l.block_pos[i];
            pooled_bf16[i] = l.pooled_bf16[i];
        }
    }
};

namespace detail {

using f32x4 = float __attribute__((ext_vector_type(4)));

inline bool aligned(const void* p, std::uintptr_t a) { return (reinterpret_cast<std::uintptr_t>(p) & (a - 1)) == 0; }

// ARCHI_KV_WIDE_HOST (default on): the host copy and the staging pool are written four bytes a lane.
inline bool wide_host_env() {
    static const bool on = [] {
        const char* v = archi::env::get("ARCHI_KV_WIDE_HOST");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}
inline bool resolve_wide(int wide) { return wide < 0 ? wide_host_env() : wide != 0; }

inline uint16_t hf(float f) { return archi::kernels::f16_from_f32(f); }
inline float f16f(uint16_t h) { return archi::kernels::f32_from_f16(h); }
// SET_ROWS stores F16; GET_ROWS expands those exact values to F32
inline float through_f16(float x) { return f16f(hf(x)); }

inline float warp_sum32(const sycl::sub_group& sg, float x) {
    for (int offset = 16; offset; offset >>= 1) x += sycl::permute_group_by_xor(sg, x, offset);
    return x;
}

inline float theta_scale_for(const archi::kernels::RopeScaling& scaling, int n_rot) {
    return std::pow((float) scaling.freq_base, -2.0f / (float) n_rot);
}

// q8: the quantized value against the STORED (fp16-rounded) scale; rint is round-half-to-even.
inline int q8_code(float x, float sf) {
#pragma clang fp reciprocal(off)
    int q = 0;
    if (sf > 0.0f) {
        q = (int) sycl::rint(x / sf);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
    }
    return q;
}
inline uint32_t pack4_i8(int a, int b, int c, int d) {
    return (uint32_t) (uint8_t) (int8_t) a | (uint32_t) (uint8_t) (int8_t) b << 8 |
           (uint32_t) (uint8_t) (int8_t) c << 16 | (uint32_t) (uint8_t) (int8_t) d << 24;
}

struct Span { const void* p; std::size_t n; };
inline void validate_span(Span s) {
    const auto p = reinterpret_cast<std::uintptr_t>(s.p);
    if (!p || p % 4 || s.n > UINTPTR_MAX - p)
        throw std::invalid_argument("qsa_ops_b70: spans must be aligned, non-null and bounded");
}
inline bool overlaps(Span a, Span b) {
    const auto x = reinterpret_cast<std::uintptr_t>(a.p), y = reinterpret_cast<std::uintptr_t>(b.p);
    return x < y + b.n && y < x + a.n;
}

}  // namespace detail

// ===================================================================================================================
// 1. prefill_rope_b70  (legacy: src/prefill/kernels.cpp  rope)
// x: T rows of `ld` floats; each row holds `heads` heads of `dim`; the first 64 values of a head are rotated as 32 NEOX
// pairs (i, i + 32) at position pos0 + t (M-RoPE: mrope_pos(mtab, pos0 + t, pair); ARCHI_ROPE_TABLE: `tab`).
// One work-group of 256 a token: lane = pair, the 8 sub-groups' items step over the heads; the pair's cos / sin is
// computed once and applied to every head (the same call, the same bits).  mtab / tab: the process's tables (null / empty
// when there is none); the overload without them reads archi::kernels::b70_mrope_table() / b70_rope_table_for(scaling) (declared in b70_rope_math.hpp, defined by the engine's rope unit).
inline sycl::event prefill_rope_b70(sycl::queue& q, float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0,
                                    const archi::kernels::RopeScaling& scaling, const int32_t* mtab,
                                    const archi::kernels::RopeTab& tab) {
    if (T <= 0 || heads <= 0) return sycl::event();
    if (dim < 64 || ld < heads * dim) throw std::invalid_argument("prefill_rope_b70: bad shape");
    // one sub-group (32 pairs) a head, at most 8: no idle sub-groups for the small head counts (K 2, Qidx 4)
    const int kHeadLanes = (int) (heads < 8 ? heads : 8), WG = kHeadLanes * 32;
    const float theta_scale = detail::theta_scale_for(scaling, 64);
    const bool scaled = scaling.type != archi::kernels::RopeScalingType::None;
    const archi::kernels::RopeKernelArgs ka = scaling.kernel_args(64);
    return q.parallel_for(sycl::nd_range<1>((size_t) T * WG, WG), [=](sycl::nd_item<1> it) {
        const int64_t t = (int64_t) it.get_group(0);
        const int lid = (int) it.get_local_id(0);
        const int pair = lid & 31, hsub = lid >> 5;
        const int rp = archi::kernels::mrope_pos(mtab, (int) (pos0 + t), pair);
        float c, s;
        if (!archi::kernels::rope_tab_cs(tab, rp, pair, c, s))
            archi::kernels::rope_cos_sin((float) rp * sycl::pow(theta_scale, (float) pair), scaled, ka, pair, c, s);
        for (int64_t hh = hsub; hh < heads; hh += kHeadLanes) {
            float* p = x + t * ld + hh * dim;
            const float a = p[pair], b = p[pair + 32];
            p[pair] = a * c - b * s;
            p[pair + 32] = a * s + b * c;
        }
    });
}
inline sycl::event prefill_rope_b70(sycl::queue& q, float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0,
                                    const archi::kernels::RopeScaling& scaling) {
    return prefill_rope_b70(q, x, T, heads, dim, ld, pos0, scaling, archi::kernels::b70_mrope_table(),
                            archi::kernels::b70_rope_table_for(scaling));
}

// ===================================================================================================================
// 2. prefill_kv_append_b70  (legacy: src/prefill/kernels.cpp  kv_append)
// K, V: T rows of 512 floats (2 kv heads of 256).  One work-group of 64 (two sub-groups of 32) per (token, kv head, 64-value
// group, K or V).  k_pool != nullptr: FP16 pools (v_pool too); else INT8: k_q / v_q codes and k_scale / v_scale (one fp16
// scale per 64 values: sb = f16(amax / 127), q = clamp(rint(x / f32(sb)), -127, 127)).  The pool page is written only when
// the block is resident (page_table >= 0); `host` and `stage` (identity layout, row_id from the position) always when
// present.  wide: 4-byte stores to host / stage (-1: ARCHI_KV_WIDE_HOST, default on).
inline sycl::event prefill_kv_append_b70(sycl::queue& q, const float* K, const float* V, int64_t T, int64_t pos0,
                                         const int32_t* page_table, int64_t page_size, uint16_t* k_pool, uint16_t* v_pool,
                                         int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
                                         const HostPools& host, const HostPools& stage, int wide_mode = -1) {
    if (T <= 0) return sycl::event();
    if (page_size <= 0) throw std::invalid_argument("prefill_kv_append_b70: page_size");
    const int32_t* table = page_table;
    const bool wide = detail::resolve_wide(wide_mode);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> wm(sycl::range<1>(2), h);
        sycl::local_accessor<uint32_t, 1> lane(sycl::range<1>(64), h);   // the group's 64 values, for the wide stores
        h.parallel_for(sycl::nd_range<3>({(size_t) T, 2, 8 * 64}, {1, 1, 64}),
                       [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(kWarp)]] {
#pragma clang fp reciprocal(off)
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t t = (int64_t) it.get_group(0);
            const int kvh = (int) it.get_group(1), z = (int) it.get_group(2), g = z >> 1;
            const bool is_v = (z & 1) != 0;
            const int tid = (int) it.get_local_id(2);
            const int d = g * 64 + tid;
            const float x = (is_v ? V : K)[t * 512 + kvh * 256 + d];
            const int64_t pos = pos0 + t;
            const int64_t page = table[pos / page_size];
            const int64_t row = (page * 2 + kvh) * page_size + pos % page_size;
            const int64_t row_id = ((pos / page_size) * 2 + kvh) * page_size + pos % page_size;
            if (k_pool != nullptr) {   // uniform
                const uint16_t hv = detail::hf(x);
                if (page >= 0) (is_v ? v_pool : k_pool)[row * 256 + d] = hv;
                if (wide && (host.k_pool != nullptr || stage.k_pool != nullptr)) {   // uniform
                    lane[tid] = hv;
                    sycl::group_barrier(it.get_group());
                    if (tid < 32) {
                        const size_t l2 = 2 * (size_t) tid;
                        const uint32_t w = lane[l2] | (lane[l2 + 1] << 16);
                        if (host.k_pool != nullptr)
                            reinterpret_cast<uint32_t*>((is_v ? host.v_pool : host.k_pool) + row_id * 256 + (int64_t) g * 64)[tid] = w;
                        if (stage.k_pool != nullptr)
                            reinterpret_cast<uint32_t*>((is_v ? stage.v_pool : stage.k_pool) + row_id * 256 + (int64_t) g * 64)[tid] = w;
                    }
                    return;
                }
                if (host.k_pool != nullptr) (is_v ? host.v_pool : host.k_pool)[row_id * 256 + d] = hv;
                if (stage.k_pool != nullptr) (is_v ? stage.v_pool : stage.k_pool)[row_id * 256 + d] = hv;
                return;
            }
            float a = sycl::fabs(x);
            for (int o = 16; o > 0; o >>= 1) a = sycl::fmax(a, sycl::permute_group_by_xor(sg, a, o));
            if ((tid & 31) == 0) wm[tid >> 5] = a;
            sycl::group_barrier(it.get_group());
            const float amax = sycl::fmax(wm[0], wm[1]);
            const uint16_t sb = detail::hf(amax / 127.0f);
            const float sf = detail::f16f(sb);
            const int qv = detail::q8_code(x, sf);
            if (page >= 0) {
                (is_v ? v_q : k_q)[row * 256 + d] = (int8_t) qv;
                if (tid == 0) (is_v ? v_scale : k_scale)[row * 4 + g] = sb;
            }
            if (wide && (host.k_q != nullptr || stage.k_q != nullptr)) {   // uniform
                lane[tid] = (uint32_t) (uint8_t) (int8_t) qv;
                sycl::group_barrier(it.get_group());
                if (tid < 16) {
                    const size_t l4 = 4 * (size_t) tid;
                    const uint32_t w = lane[l4] | (lane[l4 + 1] << 8) | (lane[l4 + 2] << 16) | (lane[l4 + 3] << 24);
                    if (host.k_q != nullptr)
                        reinterpret_cast<uint32_t*>((is_v ? host.v_q : host.k_q) + row_id * 256 + (int64_t) g * 64)[tid] = w;
                    if (stage.k_q != nullptr)
                        reinterpret_cast<uint32_t*>((is_v ? stage.v_q : stage.k_q) + row_id * 256 + (int64_t) g * 64)[tid] = w;
                }
                if (tid == 0) {
                    if (host.k_q != nullptr) (is_v ? host.v_scale : host.k_scale)[row_id * 4 + g] = sb;
                    if (stage.k_q != nullptr) (is_v ? stage.v_scale : stage.k_scale)[row_id * 4 + g] = sb;
                }
                return;
            }
            if (host.k_q != nullptr) {
                (is_v ? host.v_q : host.k_q)[row_id * 256 + d] = (int8_t) qv;
                if (tid == 0) (is_v ? host.v_scale : host.k_scale)[row_id * 4 + g] = sb;
            }
            if (stage.k_q != nullptr) {
                (is_v ? stage.v_q : stage.k_q)[row_id * 256 + d] = (int8_t) qv;
                if (tid == 0) (is_v ? stage.v_scale : stage.k_scale)[row_id * 4 + g] = sb;
            }
        });
    });
}

// ===================================================================================================================
// 3. qsa_rms_norm_rope_b70  (legacy: src/kernels/xe/rope.cpp  native_qsa_rms_norm_rope)
// `rows` heads: out[row] = rope(rms_norm(x[row * in_stride ...]) * gamma) over head_dim (128 or 256) columns, n_rot (64 or
// head_dim) rotated NEOX pairs at positions[row] (device, int32).  in_stride >= head_dim (the Q path's split+norm+rope reads
// [q | gate] rows with in_stride = 2 * head_dim); out may be x only when in_stride == head_dim.  The first n_rot ... head_dim
// columns pass through normed.  mtab / tab are used for n_rot == 64 only (as the engine).
inline sycl::event qsa_rms_norm_rope_b70(sycl::queue& q, const float* x, int in_stride, const float* gamma, float* out, int rows,
                                         int head_dim, int n_rot, float epsilon,
                                         const archi::kernels::RopeScaling& scaling, const int* positions,
                                         const int32_t* mtab_in, const archi::kernels::RopeTab& tab_in) {
    if (!x || !gamma || !out || !positions || rows < 1 || rows > 65535 || (head_dim != 128 && head_dim != 256) ||
        in_stride < head_dim || (n_rot != 64 && n_rot != head_dim) || !std::isfinite(epsilon) || epsilon < 0.0f ||
        archi::kernels::rope_scaling_invalid(scaling) != nullptr || (x == out && in_stride != head_dim) ||
        !detail::aligned(x, 4) || !detail::aligned(gamma, 4) || !detail::aligned(out, 4) || !detail::aligned(positions, 4))
        throw std::invalid_argument("qsa_rms_norm_rope_b70: invalid arguments");
    constexpr int BlockSize = 256;
    const float theta_scale = detail::theta_scale_for(scaling, n_rot);
    const int32_t* mtab = n_rot == 64 ? mtab_in : nullptr;
    const bool scaled = scaling.type != archi::kernels::RopeScalingType::None;
    const archi::kernels::RopeKernelArgs ka = scaling.kernel_args(n_rot);
    const archi::kernels::RopeTab tab = n_rot == 64 ? tab_in : archi::kernels::RopeTab{};
    const int n_cols = head_dim;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sums(sycl::range<1>(32), h);
        h.parallel_for(sycl::nd_range<1>((size_t) rows * BlockSize, BlockSize),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int tid = (int) it.get_local_id(0);
            const size_t row = it.get_group(0);
            const float* in = x + row * (size_t) in_stride;
            float* o = out + row * (size_t) n_cols;
            float partial = 0.0f;
            for (size_t col = tid; col < size_t(n_cols); col += BlockSize) {
                const float v = in[col];
                partial += v * v;
            }
            const int half = n_rot / 2;
            const float x_tid = tid < n_cols ? in[tid] : 0.0f;       // every item reads before the barrier: out may be x
            const float x_hi = tid < half ? in[tid + half] : 0.0f;
            for (int offset = 16; offset; offset >>= 1) partial += sycl::permute_group_by_xor(sg, partial, offset);
            const int lane = tid % 32;
            if (lane == 0) sums[tid / 32] = partial;
            sycl::group_barrier(it.get_group());
            partial = lane < BlockSize / 32 ? sums[lane] : 0.0f;
            for (int offset = 16; offset; offset >>= 1) partial += sycl::permute_group_by_xor(sg, partial, offset);
            const float mean = partial / (float) n_cols;
            const float scale = sycl::rsqrt(mean + epsilon);
            if (tid >= n_rot && tid < n_cols) {
                o[tid] = scale * x_tid * gamma[tid];
            } else if (tid < half) {
                const float a = scale * x_tid * gamma[tid], b = scale * x_hi * gamma[tid + half];
                const int p = archi::kernels::mrope_pos(mtab, positions[row], tid);
                float c, s;
                if (!archi::kernels::rope_tab_cs(tab, p, tid, c, s))
                    archi::kernels::rope_cos_sin((float) p * sycl::pow(theta_scale, float(tid)), scaled, ka, tid, c, s);
                o[tid] = a * c - b * s;
                o[tid + half] = a * s + b * c;
            }
        });
    });
}
inline sycl::event qsa_rms_norm_rope_b70(sycl::queue& q, const float* x, int in_stride, const float* gamma, float* out, int rows,
                                         int head_dim, int n_rot, float epsilon,
                                         const archi::kernels::RopeScaling& scaling, const int* positions) {
    return qsa_rms_norm_rope_b70(q, x, in_stride, gamma, out, rows, head_dim, n_rot, epsilon, scaling, positions,
                                 n_rot == 64 ? archi::kernels::b70_mrope_table() : nullptr,
                                 n_rot == 64 ? archi::kernels::b70_rope_table_for(scaling) : archi::kernels::RopeTab{});
}

// ===================================================================================================================
// 4. kv_append_q8_steps_b70  (legacy: src/kernels/xe/kv_q8.cpp  kv_append_q8_steps)
// n_tok cells; cell j's position is step[j * step_stride + kStepPos]; kcur / vcur rows of cur_stride floats hold kv_heads x
// head_dim values (head_dim % 64 == 0).  planes = 1 when k_q == v_q && kcur == vcur (a shared K=V cell), else 2.  Per (cell,
// plane, head, 64-value group): scale sb = f16(amax / 127), q = clamp(rint(x / f32(sb)), -127, 127).  Pool page written
// when the block is resident; `host` (and `stage`, when given) always, in identity layout.
// One sub-group of 16 a group: four consecutive values a lane (a float4 load and a 4-byte store when aligned, else the
// scalar form); the amax is the lane's four, then fmax over xor 8..1.  wide (-1: ARCHI_KV_WIDE_HOST): 4-byte stores to
// host / stage.
inline sycl::event kv_append_q8_steps_b70(sycl::queue& q, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
                                          const int32_t* page_table, const int32_t* step, int step_stride, const float* kcur,
                                          const float* vcur, int cur_stride, int n_tok, int kv_heads, int head_dim,
                                          int page_size, const HostPools& host = HostPools(),
                                          const HostPools& stage = HostPools(), int wide_mode = -1) {
    if (head_dim % kKvGroup != 0 || kv_heads <= 0 || page_size <= 0)
        throw std::invalid_argument("kv_append_q8_steps_b70: head_dim must be a multiple of 64");
    if (n_tok < 1) return sycl::event();
    const int groups = head_dim / kKvGroup;
    const int planes = (k_q == v_q && kcur == vcur) ? 1 : 2;
    const int32_t* table = page_table;
    const bool wide = detail::resolve_wide(wide_mode);
    const bool vec_in = detail::aligned(kcur, 16) && detail::aligned(vcur, 16) && cur_stride % 4 == 0;
    const bool vec_pool = detail::aligned(k_q, 4) && detail::aligned(v_q, 4);
    const bool vec_host = wide && detail::aligned(host.k_q, 4) && detail::aligned(host.v_q, 4);
    const bool vec_stage = wide && detail::aligned(stage.k_q, 4) && detail::aligned(stage.v_q, 4);
    return q.parallel_for(
        sycl::nd_range<3>({(size_t) n_tok * planes, (size_t) groups, (size_t) kv_heads * 16}, {1, 1, 16}),
        [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
#pragma clang fp reciprocal(off)
            const int j = (int) it.get_group(0) / planes;
            const long long pos = (long long) step[(long long) j * step_stride + kStepPos];
            const int h = (int) it.get_group(2), g = (int) it.get_group(1), t = (int) it.get_local_id(2);
            const bool is_v = (int) it.get_group(0) % planes == 1;
            const sycl::sub_group sg = it.get_sub_group();
            const float* src = (is_v ? vcur : kcur) + (long long) j * cur_stride + (long long) h * head_dim +
                               (long long) g * kKvGroup + 4 * t;
            float x[4];
            if (vec_in) {
                const detail::f32x4 v4 = *reinterpret_cast<const detail::f32x4*>(src);
                x[0] = v4[0]; x[1] = v4[1]; x[2] = v4[2]; x[3] = v4[3];
            } else {
                for (int i = 0; i < 4; ++i) x[i] = src[i];
            }
            float a = sycl::fmax(sycl::fmax(sycl::fabs(x[0]), sycl::fabs(x[1])), sycl::fmax(sycl::fabs(x[2]), sycl::fabs(x[3])));
            for (int o = 8; o > 0; o >>= 1) a = sycl::fmax(a, sycl::permute_group_by_xor(sg, a, o));
            const uint16_t sbits = detail::hf(a / 127.0f);
            const float sf = detail::f16f(sbits);                          // quantize against the STORED scale
            int c[4];
            for (int i = 0; i < 4; ++i) c[i] = detail::q8_code(x[i], sf);
            const uint32_t w = detail::pack4_i8(c[0], c[1], c[2], c[3]);
            const long long page = (long long) table[pos / page_size];
            const long long within = (long long) g * kKvGroup + 4 * t;
            if (page >= 0) {
                const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
                int8_t* dst = (is_v ? v_q : k_q) + row * head_dim + within;
                if (vec_pool) *reinterpret_cast<uint32_t*>(dst) = w;
                else for (int i = 0; i < 4; ++i) dst[i] = (int8_t) c[i];
                if (t == 0) (is_v ? v_scale : k_scale)[row * groups + g] = sbits;
            }
            const long long row_id = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
            if (host.k_q != nullptr) {
                int8_t* dst = (is_v ? host.v_q : host.k_q) + row_id * head_dim + within;
                if (vec_host) *reinterpret_cast<uint32_t*>(dst) = w;
                else for (int i = 0; i < 4; ++i) dst[i] = (int8_t) c[i];
                if (t == 0) (is_v ? host.v_scale : host.k_scale)[row_id * groups + g] = sbits;
            }
            if (stage.k_q != nullptr) {
                int8_t* dst = (is_v ? stage.v_q : stage.k_q) + row_id * head_dim + within;
                if (vec_stage) *reinterpret_cast<uint32_t*>(dst) = w;
                else for (int i = 0; i < 4; ++i) dst[i] = (int8_t) c[i];
                if (t == 0) (is_v ? stage.v_scale : stage.k_scale)[row_id * groups + g] = sbits;
            }
        });
}

// A float as BF16 bits, round to nearest even (a NaN stays a NaN).  ArcHitecture M8-1: the pooled keys' BF16 mirror.
inline uint16_t f32_to_bf16_rne(float f) {
    const uint32_t u = sycl::bit_cast<uint32_t>(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40u);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// ===================================================================================================================
// 5. the QSA indexer's pooled-key append  (legacy: src/kernels/xe/native_qsa_indexer.cpp)
// Geometry: D = 128 keys, blocks of R = 4 cells, ROT = 64 rotated values (NEOX pairs i, i + 32; M-RoPE positions).  Keys go
// through F16, the block mean is fma(0.25f, ((k0 + k1) + k2) + k3, 0.0f), then rsqrt(sum(mean^2) / 128 + eps) * mean * gamma
// and the rotation at the block's first cell (pos_base + 4 * block; cell 0 of a sequence: position 0).
namespace idx {

__attribute__((always_inline)) inline float pooled_value(const float* values, int d, int rope_pos, float theta_scale,
                                                         const int32_t* mtab, bool zero_pos, bool scaled,
                                                         const archi::kernels::RopeKernelArgs& ka,
                                                         const archi::kernels::RopeTab& tab) {
    float y = values[d];
    if (d < kRot) {
        const int pair = d % (kRot / 2);
        const int p = zero_pos ? 0 : archi::kernels::mrope_pos(mtab, rope_pos, pair);
        float c, s;
        if (!archi::kernels::rope_tab_cs(tab, p, pair, c, s))
            archi::kernels::rope_cos_sin((float) p * sycl::pow(theta_scale, (float) pair), scaled, ka, pair, c, s);
        const float a = values[pair], z = values[pair + kRot / 2];
        y = d < kRot / 2 ? a * c - z * s : a * s + z * c;
    }
    return y;
}

// the block mean's sum of squares over the 128 items (4 sub-groups of 32), reduced with the same warp_sum32 as the legacy
// path (lanes 0..3 of the second level read the 4 partials, the rest 0).  Writing the reduction as the same warp_sum32
// call keeps the add order identical to the legacy SubgroupShuffleXorINTEL tree under AllowReassocINTEL.  Every item
// takes part (one barrier).
inline float norm_square_sum(const sycl::nd_item<1>& it, float mean, float* partials) {
    const sycl::sub_group sg = it.get_sub_group();
    const int d = int(it.get_local_id(0));
    float square_sum = detail::warp_sum32(sg, mean * mean);
    const int lane = d % 32;
    if (lane == 0) partials[d / 32] = square_sum;
    sycl::group_barrier(it.get_group());
    square_sum = lane < (kIdxThreads / kWarp) ? partials[lane] : 0.0f;
    return detail::warp_sum32(sg, square_sum);
}

inline float block_scale(float square_sum, float epsilon) {
    return sycl::rsqrt(square_sum / (float) kIdxD + epsilon);
}

// One work-group's appends of n_steps cells into one layer's buffers.  `values` (D) and `partials` (4) are local memory.
inline void append_cells(const sycl::nd_item<1>& it, float* values, float* partials, const float* raw,
                         const int32_t* relative_pos_device, int pos_stride, int n_steps, int32_t pos_base,
                         const float* gamma, float epsilon, float* tail, float* dead, float* pooled, int32_t* block_pos,
                         int mc, float theta_scale, const int32_t* mtab, bool scaled,
                         const archi::kernels::RopeKernelArgs& ka, const archi::kernels::RopeTab& tab,
                         uint16_t* pooled_bf16 = nullptr) {
    const int d = int(it.get_local_id(0));   // 0..127
    // the cells in order; a work-item reads back only the tail and dead lanes it wrote itself, so the barrier between
    // cells guards the work-group's local values and partials only
    for (int step = 0; step < n_steps; ++step) {
        if (step > 0) sycl::group_barrier(it.get_group());
        const int pos = relative_pos_device[std::size_t(step) * pos_stride];
        if (pos < 0 || pos >= mc) continue;   // uniform
        const int slot = pos % kIdxR;
        const float incoming = detail::through_f16(raw[std::size_t(step) * kIdxD + d]);
        if (slot < kIdxR - 1) tail[slot * kIdxD + d] = incoming;
        if (pos != 0 && slot != kIdxR - 1) continue;   // uniform
        // the spare's four gather indices all name cell zero; completed blocks use chronological slices
        float sum = pos == 0 ? incoming : tail[d];
        for (int j = 1; j < kIdxR; ++j) sum = sum + (pos == 0 || j == kIdxR - 1 ? incoming : tail[j * kIdxD + d]);
        const float mean = sycl::fma(0.25f, sum, 0.0f);   // SCALE includes a zero bias
        const float scale = block_scale(norm_square_sum(it, mean, partials), epsilon);
        values[d] = scale * mean * gamma[d];
        sycl::group_barrier(it.get_group());
        const int bl = pos / kIdxR;
        const int rope_pos = pos == 0 ? 0 : pos_base + kIdxR * bl;
        const float y = pooled_value(values, d, rope_pos, theta_scale, mtab, pos == 0, scaled, ka, tab);
        pooled[std::size_t(bl) * kIdxD + d] = y;
        if (pooled_bf16 != nullptr) pooled_bf16[std::size_t(bl) * kIdxD + d] = f32_to_bf16_rne(y);
        if (pos == 0) dead[d] = y;
        else {
            pooled[std::size_t(bl + 1) * kIdxD + d] = dead[d];
            if (pooled_bf16 != nullptr) pooled_bf16[std::size_t(bl + 1) * kIdxD + d] = f32_to_bf16_rne(dead[d]);
        }
        if (d == 0 && pos != 0) *block_pos = rope_pos;
    }
}

inline void check_geometry(int32_t pos_base, int64_t max_cells, float epsilon,
                           const archi::kernels::RopeScaling& scaling, const char* what) {
    if (max_cells < 1 || max_cells > INT32_MAX || pos_base < 0 || pos_base % kIdxR ||
        int64_t(pos_base) + max_cells > INT32_MAX || !std::isfinite(epsilon) || epsilon <= 0.0f ||
        archi::kernels::rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument(what);
}

inline void check_layer_spans(const float* raw, int n_steps, const int32_t* rel, int pos_stride, const float* gamma,
                              float* tail, float* dead, float* pooled, int32_t* block_pos, int64_t max_cells) {
    const std::size_t pos_span = n_steps == 1 || pos_stride <= 0 ? 4 : (std::size_t(n_steps - 1) * pos_stride + 1) * 4;
    const detail::Span spans[] = {{raw, std::size_t(n_steps) * kIdxD * 4}, {rel, pos_span}, {gamma, std::size_t(kIdxD) * 4},
                                  {tail, std::size_t(kIdxR - 1) * kIdxD * 4}, {dead, kIdxD * 4},
                                  {pooled, std::size_t(max_cells / kIdxR + 1) * kIdxD * 4}, {block_pos, 4}};
    for (const auto& span : spans) detail::validate_span(span);
    for (int i = 0; i < 7; ++i)
        for (int j = i + 1; j < 7; ++j)
            if (detail::overlaps(spans[i], spans[j])) throw std::invalid_argument("qsa indexer: buffers overlap");
}

}  // namespace idx

// (legacy native_qsa_indexer_append_steps) one work-group, n_steps cells of one layer.
inline sycl::event qsa_indexer_append_steps_b70(sycl::queue& q, const float* raw, const int32_t* relative_pos_device,
                                                int pos_stride, int n_steps, int32_t pos_base, const float* gamma,
                                                float epsilon, const IndexerBuffers& b, int64_t max_cells,
                                                const archi::kernels::RopeScaling& scaling, const int32_t* mtab,
                                                const archi::kernels::RopeTab& tab) {
    if (n_steps <= 0) return sycl::event();
    idx::check_geometry(pos_base, max_cells, epsilon, scaling, "qsa_indexer_append_steps_b70: bad geometry or parameters");
    idx::check_layer_spans(raw, n_steps, relative_pos_device, pos_stride, gamma, b.tail, b.dead, b.pooled, b.block_pos, max_cells);
    const float theta_scale = detail::theta_scale_for(scaling, kRot);
    const bool scaled = scaling.type != archi::kernels::RopeScalingType::None;
    const archi::kernels::RopeKernelArgs ka = scaling.kernel_args(kRot);
    const int mc = int(max_cells);
    float* tail = b.tail;
    float* dead = b.dead;
    float* pooled = b.pooled;
    uint16_t* pooled_bf16 = b.pooled_bf16;
    int32_t* block_pos = b.block_pos;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> values(sycl::range<1>(kIdxD), h);
        sycl::local_accessor<float, 1> partials(sycl::range<1>(4), h);
        h.parallel_for(sycl::nd_range<1>(kIdxThreads, kIdxThreads), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
            idx::append_cells(it, &values[0], &partials[0], raw, relative_pos_device, pos_stride, n_steps, pos_base, gamma,
                              epsilon, tail, dead, pooled, block_pos, mc, theta_scale, mtab, scaled, ka, tab, pooled_bf16);
        });
    });
}
inline sycl::event qsa_indexer_append_steps_b70(sycl::queue& q, const float* raw, const int32_t* relative_pos_device,
                                                int pos_stride, int n_steps, int32_t pos_base, const float* gamma,
                                                float epsilon, const IndexerBuffers& b, int64_t max_cells,
                                                const archi::kernels::RopeScaling& scaling) {
    return qsa_indexer_append_steps_b70(q, raw, relative_pos_device, pos_stride, n_steps, pos_base, gamma, epsilon, b,
                                        max_cells, scaling, archi::kernels::b70_mrope_table(),
                                        archi::kernels::b70_rope_table_for(scaling));
}

// (legacy native_qsa_indexer_append_steps_layers) one work-group a layer (n_layers <= 16); layer i's raw keys start at
// raw0 + i * raw_stride.  Each work-group first restores its tail from tail_src[i] (the window's snapshot, volatile reads as
// copy_from_mapped), then makes that layer's appends.
inline sycl::event qsa_indexer_append_steps_layers_b70(sycl::queue& q, const float* raw0, int64_t raw_stride,
                                                       const int32_t* relative_pos_device, int pos_stride, int n_steps,
                                                       int32_t pos_base, float epsilon, const IndexerLayers& L, int n_layers,
                                                       int64_t max_cells, const archi::kernels::RopeScaling& scaling,
                                                       const int32_t* mtab, const archi::kernels::RopeTab& tab) {
    if (n_steps <= 0 || n_layers <= 0) return sycl::event();
    if (n_layers > IndexerLayers::kMax) throw std::invalid_argument("qsa_indexer_append_steps_layers_b70: n_layers");
    idx::check_geometry(pos_base, max_cells, epsilon, scaling, "qsa_indexer_append_steps_layers_b70: bad geometry or parameters");
    for (int i = 0; i < n_layers; ++i)
        idx::check_layer_spans(raw0 + (std::size_t) i * (std::size_t) raw_stride, n_steps, relative_pos_device, pos_stride,
                               L.gamma[i], L.tail[i], L.dead[i], L.pooled[i], L.block_pos[i], max_cells);
    const float theta_scale = detail::theta_scale_for(scaling, kRot);
    const bool scaled = scaling.type != archi::kernels::RopeScalingType::None;
    const archi::kernels::RopeKernelArgs ka = scaling.kernel_args(kRot);
    const int mc = int(max_cells);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> values(sycl::range<1>(kIdxD), h);
        sycl::local_accessor<float, 1> partials(sycl::range<1>(4), h);
        h.parallel_for(sycl::nd_range<1>((size_t) n_layers * kIdxThreads, kIdxThreads),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
            const int i = (int) it.get_group(0);
            float* tail = L.tail[i];
            if (L.tail_src[i] != nullptr) {
                for (int j = (int) it.get_local_id(0); j < (kIdxR - 1) * kIdxD; j += kIdxThreads)
                    tail[j] = reinterpret_cast<const volatile float*>(L.tail_src[i])[j];   // as copy_from_mapped reads it
                sycl::group_barrier(it.get_group());
            }
            idx::append_cells(it, &values[0], &partials[0], raw0 + (std::size_t) i * (std::size_t) raw_stride,
                              relative_pos_device, pos_stride, n_steps, pos_base, L.gamma[i], epsilon, tail, L.dead[i],
                              L.pooled[i], L.block_pos[i], mc, theta_scale, mtab, scaled, ka, tab, L.pooled_bf16[i]);
        });
    });
}
inline sycl::event qsa_indexer_append_steps_layers_b70(sycl::queue& q, const float* raw0, int64_t raw_stride,
                                                       const int32_t* relative_pos_device, int pos_stride, int n_steps,
                                                       int32_t pos_base, float epsilon, const IndexerLayers& L, int n_layers,
                                                       int64_t max_cells, const archi::kernels::RopeScaling& scaling) {
    return qsa_indexer_append_steps_layers_b70(q, raw0, raw_stride, relative_pos_device, pos_stride, n_steps, pos_base,
                                               epsilon, L, n_layers, max_cells, scaling, archi::kernels::b70_mrope_table(),
                                               archi::kernels::b70_rope_table_for(scaling));
}

// ArcHitecture M8-1: the BF16 mirror of n_floats pooled keys (the whole ring after a snapshot restore): the same rounding
// as the appends' mirror writes.  An in-order queue; no dependencies declared.
inline sycl::event sync_pooled_bf16_b70(sycl::queue& q, const float* pooled, uint16_t* pooled_bf16, int64_t n_floats) {
    if (n_floats <= 0 || pooled == nullptr || pooled_bf16 == nullptr) return sycl::event();
    return q.parallel_for(sycl::range<1>((size_t) n_floats), [=](sycl::id<1> i) {
        pooled_bf16[i[0]] = f32_to_bf16_rne(pooled[i[0]]);
    });
}

// (legacy native_qsa_indexer_append_batch) n raw keys at cells p0 .. p0 + n - 1: the spare / cell 0 (p0 == 0), the blocks
// completed by the batch (their earlier cells from `tail`), then the tail after the batch.  Three launches in order.
inline sycl::event qsa_indexer_append_batch_b70(sycl::queue& q, const float* raw, int64_t n, int64_t p0, int32_t pos_base,
                                                const float* gamma, float epsilon, const IndexerBuffers& b, int64_t max_cells,
                                                const archi::kernels::RopeScaling& scaling, const int32_t* mtab,
                                                const archi::kernels::RopeTab& tab) {
    if (n <= 0) return sycl::event();
    if (p0 < 0 || p0 + n > max_cells || max_cells > INT32_MAX || pos_base < 0 || pos_base % kIdxR ||
        int64_t(pos_base) + max_cells > INT32_MAX || !std::isfinite(epsilon) || epsilon <= 0.0f ||
        archi::kernels::rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("qsa_indexer_append_batch_b70: bad geometry, positions or parameters");
    const float theta_scale = detail::theta_scale_for(scaling, kRot);
    const bool scaled = scaling.type != archi::kernels::RopeScalingType::None;
    const archi::kernels::RopeKernelArgs ka = scaling.kernel_args(kRot);
    float* tail = b.tail;
    float* dead = b.dead;
    float* pooled = b.pooled;
    uint16_t* pooled_bf16 = b.pooled_bf16;
    int32_t* block_pos = b.block_pos;
    sycl::event last;
    if (p0 == 0) {
        // cell 0 of a sequence: the spare (every gather index names cell 0), written to pooled[0] and dead
        last = q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> values(sycl::range<1>(kIdxD), h);
            sycl::local_accessor<float, 1> partials(sycl::range<1>(4), h);
            h.parallel_for(sycl::nd_range<1>(kIdxThreads, kIdxThreads), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
                const int d = int(it.get_local_id(0));
                const float incoming = detail::through_f16(raw[d]);
                float sum = incoming;
                for (int j = 1; j < kIdxR; ++j) sum = sum + incoming;
                const float mean = sycl::fma(0.25f, sum, 0.0f);
                const float scale = idx::block_scale(idx::norm_square_sum(it, mean, &partials[0]), epsilon);
                values[d] = scale * mean * gamma[d];
                sycl::group_barrier(it.get_group());
                const float y = idx::pooled_value(&values[0], d, 0, theta_scale, mtab, true, scaled, ka, tab);
                pooled[d] = y;
                if (pooled_bf16 != nullptr) pooled_bf16[d] = f32_to_bf16_rne(y);
                dead[d] = y;
            });
        });
    }
    // completed blocks: those whose last cell (4b+3) lies in [p0, p0 + n)
    const int64_t first = p0 <= kIdxR - 1 ? 0 : (p0 - (kIdxR - 1) + kIdxR - 1) / kIdxR;
    const int64_t hi = p0 + n - 1 >= kIdxR - 1 ? (p0 + n - 1 - (kIdxR - 1)) / kIdxR : -1;
    if (hi >= first) {
        last = q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> values(sycl::range<1>(kIdxD), h);
            sycl::local_accessor<float, 1> partials(sycl::range<1>(4), h);
            h.parallel_for(sycl::nd_range<1>(size_t(hi - first + 1) * kIdxThreads, kIdxThreads),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
                const int64_t bl = first + int64_t(it.get_group(0));
                const int d = int(it.get_local_id(0));
                // the cell's value by lambda (no local array), as in the legacy path, so the sum below keeps its order
                auto key = [&](int j) -> float {
                    const int64_t cell = bl * kIdxR + j;
                    return cell >= p0 ? detail::through_f16(raw[(cell - p0) * kIdxD + d]) : tail[j * kIdxD + d];
                };
                float sum = key(0);
                for (int j = 1; j < kIdxR; ++j) sum = sum + key(j);
                const float mean = sycl::fma(0.25f, sum, 0.0f);
                const float scale = idx::block_scale(idx::norm_square_sum(it, mean, &partials[0]), epsilon);
                values[d] = scale * mean * gamma[d];
                sycl::group_barrier(it.get_group());
                const int rope_pos = pos_base + kIdxR * int(bl);
                const float yv = idx::pooled_value(&values[0], d, rope_pos, theta_scale, mtab, false, scaled, ka, tab);
                pooled[std::size_t(bl) * kIdxD + d] = yv;
                if (pooled_bf16 != nullptr) pooled_bf16[std::size_t(bl) * kIdxD + d] = f32_to_bf16_rne(yv);
                if (bl == hi) {
                    pooled[std::size_t(bl + 1) * kIdxD + d] = dead[d];
                    if (pooled_bf16 != nullptr) pooled_bf16[std::size_t(bl + 1) * kIdxD + d] = f32_to_bf16_rne(dead[d]);
                    if (d == 0) *block_pos = rope_pos;
                }
            });
        });
    }
    // the tail after the batch: slot s holds the key of the batch's last cell with cell % 4 == s (s < 3), if any
    last = q.parallel_for(sycl::range<2>(kIdxR - 1, kIdxD), [=](sycl::id<2> id) {
        const int sl = int(id[0]), d = int(id[1]);
        const int64_t lastc = p0 + n - 1;
        const int64_t cell = lastc - ((lastc % kIdxR) - sl + kIdxR) % kIdxR;
        if (cell < p0) return;
        tail[sl * kIdxD + d] = detail::through_f16(raw[(cell - p0) * kIdxD + d]);
    });
    return last;
}
inline sycl::event qsa_indexer_append_batch_b70(sycl::queue& q, const float* raw, int64_t n, int64_t p0, int32_t pos_base,
                                                const float* gamma, float epsilon, const IndexerBuffers& b, int64_t max_cells,
                                                const archi::kernels::RopeScaling& scaling) {
    return qsa_indexer_append_batch_b70(q, raw, n, p0, pos_base, gamma, epsilon, b, max_cells, scaling,
                                        archi::kernels::b70_mrope_table(), archi::kernels::b70_rope_table_for(scaling));
}

// ===================================================================================================================
// 6. qsa_gate_apply_b70  (legacy: src/kernels/xe/native_qsa.cpp  native_qsa_gate_apply)
// output[h * head_dim + c] = attn[h * head_dim + c] * (1 / (1 + exp(-q_full[h * 2 * head_dim + head_dim + c]))).
// Four channels a work-item (float4 loads and a float4 store when the pointers are 16-byte aligned and head_dim % 4 == 0),
// an exact division for the sigmoid (reciprocal(off)).
inline sycl::event qsa_gate_apply_b70(sycl::queue& q, const float* attn, const float* q_full, float* output, int n_head,
                                      int head_dim) {
    if (n_head <= 0 || head_dim <= 0) throw std::invalid_argument("qsa_gate_apply_b70: bad shape");
    constexpr int WG = 256;
    const uint64_t count = (uint64_t) n_head * (uint64_t) head_dim;
    const bool vec = head_dim % 4 == 0 && detail::aligned(attn, 16) && detail::aligned(q_full, 16) && detail::aligned(output, 16);
    const uint64_t items = vec ? count / 4 : count;
    return q.parallel_for(sycl::nd_range<1>((size_t) ((items + WG - 1) / WG) * WG, WG), [=](sycl::nd_item<1> it) {
#pragma clang fp reciprocal(off)
        const uint64_t g = (uint64_t) it.get_global_id(0);
        if (g >= items) return;
        if (vec) {
            const uint64_t i = g * 4, head = i / head_dim, channel = i % head_dim;
            const detail::f32x4 a = *reinterpret_cast<const detail::f32x4*>(attn + i);
            const detail::f32x4 r = *reinterpret_cast<const detail::f32x4*>(q_full + head * 2 * head_dim + head_dim + channel);
            detail::f32x4 o;
            for (int k = 0; k < 4; ++k) {
                const float sigmoid = 1.0f / (1.0f + sycl::exp(-r[k]));
                o[k] = a[k] * sigmoid;
            }
            *reinterpret_cast<detail::f32x4*>(output + i) = o;
        } else {
            const uint64_t head = g / head_dim, channel = g % head_dim;
            const float raw = q_full[head * 2 * head_dim + head_dim + channel];
            const float sigmoid = 1.0f / (1.0f + sycl::exp(-raw));
            output[g] = attn[g] * sigmoid;
        }
    });
}

// ===================================================================================================================
// 7. q4_0 KV append and the Walsh-Hadamard transform  (legacy: src/kernels/xe/kv_q4.cpp)
namespace q4 {

// One 32-value group per sub-group of 32: the value of largest magnitude (ties to the larger value) sets d = max / -8; the
// code is (int)(x * (1 / d) + 8.5f) clamped to 0..15 (truncation; no fma, an exact 1 / d); lanes 0..15 pack their code with
// lane + 16's into one byte.  Returns d as fp16 bits.
inline uint16_t group(const sycl::sub_group& sg, float x, uint8_t& byte) {
#pragma clang fp reciprocal(off)
    float amax = sycl::fabs(x), mval = x;
    for (int o = 16; o > 0; o >>= 1) {
        const float a = sycl::permute_group_by_xor(sg, amax, o);
        const float v = sycl::permute_group_by_xor(sg, mval, o);
        if (a > amax || (a == amax && v > mval)) { amax = a; mval = v; }
    }
    const float d = mval / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    const int qi = (int) (x * id + 8.5f);                   // __float2int_rz: truncation toward zero
    const uint8_t qc = (uint8_t) (qi < 0 ? 0 : (qi > 15 ? 15 : qi));
    const uint8_t qhi = sycl::permute_group_by_xor(sg, qc, 16);   // lanes 0..15 read lane + 16, as __shfl_down(16)
    byte = (uint8_t) (qc | (qhi << 4));
    return detail::hf(d);
}

// block_q4_0 b of the row: fp16 d (2 bytes, little endian) then 16 bytes of codes; a row of a 256-head is 8 blocks = 144 B.
inline void store(uint8_t* pool, long long row, int b, int lane, uint16_t d, uint8_t byte) {
    uint8_t* blk = pool + row * (long long) (kQ4BlockBytes * (kKvHeadDim / kQ4Block)) + (long long) b * kQ4BlockBytes;
    if (lane == 0) { blk[0] = (uint8_t) (d & 0xffu); blk[1] = (uint8_t) (d >> 8); }
    if (lane < 16) blk[2 + lane] = byte;
}

}  // namespace q4

// (legacy kv_append_q4_steps) n_tok cells, cell j's position step[j * step_stride + kStepPos]; kcur / vcur rows are
// [kv_head][256] contiguous (cell j at (j * kv_heads + h) * 256).  planes = 1 when k_q4 == v_q4 && kcur == vcur.
// One sub-group of 32 per (cell, plane, kv head, Q4_0 block); head_dim is 256.
inline sycl::event kv_append_q4_steps_b70(sycl::queue& q, uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table,
                                          const int32_t* step, int step_stride, int n_steps, const float* kcur,
                                          const float* vcur, int kv_heads, int page_size,
                                          const HostPools& host = HostPools()) {
    if (n_steps <= 0) return sycl::event();
    if (kv_heads <= 0 || page_size <= 0) throw std::invalid_argument("kv_append_q4_steps_b70: bad shape");
    constexpr int head_dim = kKvHeadDim;
    const int planes = (k_q4 == v_q4 && kcur == vcur) ? 1 : 2;
    const int32_t* table = page_table;
    return q.parallel_for(
        sycl::nd_range<3>({(size_t) n_steps * planes, (size_t) (head_dim / kQ4Block), (size_t) kv_heads * kWarp}, {1, 1, kWarp}),
        [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(kWarp)]] {
#pragma clang fp reciprocal(off)
            const int j = (int) it.get_group(0) / planes;
            const long long pos = (long long) step[(long long) j * step_stride + kStepPos];
            const int h = (int) it.get_group(2), b = (int) it.get_group(1), t = (int) it.get_local_id(2);
            const bool is_v = (int) it.get_group(0) % planes == 1;
            const float x = (is_v ? vcur : kcur)[((long long) j * kv_heads + h) * head_dim + (long long) b * kQ4Block + t];
            uint8_t byte;
            const uint16_t d = q4::group(it.get_sub_group(), x, byte);
            const long long page = (long long) table[pos / page_size];
            if (page >= 0) q4::store(is_v ? v_q4 : k_q4, (page * kv_heads + h) * page_size + (pos % page_size), b, t, d, byte);
            if (host.k_q4 != nullptr)
                q4::store(is_v ? host.v_q4 : host.k_q4, ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size), b,
                          t, d, byte);
        });
}

// (legacy kv_append_q4) the prompt path: T cells at pos0 .., K / V rows of kv_heads * 256 floats.  K and V in one launch
// (the legacy's two launches write disjoint pools).  The pool page when resident, `host` and `stage` always.
inline sycl::event kv_append_q4_b70(sycl::queue& q, uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, int64_t pos0,
                                    int64_t T, const float* K, const float* V, int kv_heads, int page_size,
                                    const HostPools& host = HostPools(), const HostPools& stage = HostPools()) {
    if (T <= 0) return sycl::event();
    if (kv_heads <= 0 || page_size <= 0) throw std::invalid_argument("kv_append_q4_b70: bad shape");
    constexpr int head_dim = kKvHeadDim;
    const int32_t* table = page_table;
    return q.parallel_for(
        sycl::nd_range<3>({(size_t) T * 2, (size_t) kv_heads, (size_t) (head_dim / kQ4Block) * kWarp}, {1, 1, kWarp}),
        [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(kWarp)]] {
#pragma clang fp reciprocal(off)
            const long long t = (long long) (it.get_group(0) >> 1);
            const bool is_v = (it.get_group(0) & 1) != 0;
            const long long pos = pos0 + t;
            const int h = (int) it.get_group(1), b = (int) it.get_group(2), th = (int) it.get_local_id(2);
            const float x = (is_v ? V : K)[t * ((long long) kv_heads * head_dim) + (long long) h * head_dim + (long long) b * kQ4Block + th];
            uint8_t byte;
            const uint16_t d = q4::group(it.get_sub_group(), x, byte);
            const long long page = (long long) table[pos / page_size];
            const long long row_id = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
            if (page >= 0) q4::store(is_v ? v_q4 : k_q4, (page * kv_heads + h) * page_size + (pos % page_size), b, th, d, byte);
            if (host.k_q4 != nullptr) q4::store(is_v ? host.v_q4 : host.k_q4, row_id, b, th, d, byte);
            if (stage.k_q4 != nullptr) q4::store(is_v ? stage.v_q4 : stage.k_q4, row_id, b, th, d, byte);
        });
}

// (legacy fwht256_cuda) the orthonormal Walsh-Hadamard transform of rows of 256 floats (scale 1/16 first), its own inverse;
// dst may be src.  One sub-group of 32 a row (4 rows a work-group), 8 values a lane: 5 xor stages through the sub-group,
// then 3 butterfly stages in registers.
inline sycl::event fwht256_b70(sycl::queue& q, const float* src, float* dst, int64_t n_rows) {
    if (n_rows <= 0) return sycl::event();
    constexpr int rows_per_group = 4;
    const size_t groups = (size_t) ((n_rows + rows_per_group - 1) / rows_per_group);
    const float scale = 1.0f / 16.0f;
    return q.parallel_for(sycl::nd_range<2>({groups * rows_per_group, kWarp}, {rows_per_group, kWarp}),
                          [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kWarp)]] {
#pragma clang fp reciprocal(off)
        constexpr int N = 256;
        constexpr int el_w = N / kWarp;   // 8
        const int64_t r = (int64_t) it.get_global_id(0);
        if (r >= n_rows) return;                              // uniform across the row's sub-group
        const sycl::sub_group sg = it.get_sub_group();
        const float* row_src = src + r * N;
        float* row_dst = dst + r * N;
        float reg[el_w];
        const int lane = (int) it.get_local_id(1);
        for (int i = 0; i < el_w; ++i) reg[i] = row_src[i * kWarp + lane] * scale;
        for (int h = 1; h < kWarp; h *= 2) {
            for (int j = 0; j < el_w; ++j) {
                const float val = reg[j];
                const float val2 = sycl::permute_group_by_xor(sg, val, h);
                reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
            }
        }
        for (int h = kWarp; h < N; h *= 2) {
            const int step = h / kWarp;
            for (int j = 0; j < el_w; j += 2 * step) {
                for (int k = 0; k < step; ++k) {
                    const float x = reg[j + k];
                    const float y = reg[j + k + step];
                    reg[j + k] = x + y;
                    reg[j + k + step] = x - y;
                }
            }
        }
        for (int i = 0; i < el_w; ++i) row_dst[i * kWarp + lane] = reg[i];
    });
}

}  // namespace own::qsa_ops_b70
