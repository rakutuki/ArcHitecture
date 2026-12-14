// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/prefill_elem_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/prefill_elem_b70.hpp - ArcHitecture Phase 12 Track B: the element-wise and hyper-connection kernels of the
// prompt path that src/prefill/kernels.cpp still ran from its own source, for the Arc Pro B70 (Xe2).  Header only (SYCL 2020),
// standalone: it includes none of the engine's headers (the FP16 conversions are written out below, bit for bit the engine's).
// Every kernel computes each output element with the same expression, in the same order, with the same launch shape and
// the same sub-group xor trees as the kernel in tests/legacy_prefill/kernels_legacy.cpp (the former src/prefill/kernels.cpp body),
// so the results are the same bits.  The engine builds with -ffp-contract=off.  This header has no FP-contraction pragma at all:
// in an Intel IGC SPIR-V device image one ContractionOff also disables FMA contraction in the `OpenCL.std pow` expansion of the
// other kernels in that image (see qsa_ops_b70.hpp), so the ContractionOff count of the image does not grow.  Each kernel that
// divides says `#pragma clang fp reciprocal(off)`.  No kernel orders itself on an earlier launch through the handler (SYCL
// Graph capture) and no kernel merges a global_space and a local_space pointer at run time.
//
//   legacy kernel (tests/legacy_prefill/kernels_legacy.cpp)    own kernel (namespace own::kernels::prefill_elem)
//   blob_dequant, blob_dequant_f16                    blob_dequant_b70<false>, <true>
//   kv_append (the prompt path's element kernel)      kv_append_b70
//   to_f16, to_bf16, bf16_to_f16, round_f16           to_f16_b70, to_bf16_b70, bf16_to_f16_b70, round_f16_b70
//   gr_silu, gr_mix_r, gr_write, gr_broadcast         gr_silu_b70, gr_mix_r_b70, gr_write_b70, gr_broadcast_b70
//   gr_write_norm_rs, gr_write_cvec_norm_rs           gr_write_norm_rs_b70, gr_write_cvec_norm_rs_b70
//
// Kernel names: PrefillElemB70_*.  Switch: ARCHI_M12_PREFILL_ELEM_OWN (default 1 = own/, 0 = the legacy kernels), read at
// every call (a getenv is ~10 ns) so a parity program can change it in one process; a build with
// ARCHI_KEEP_LEGACY_FALLBACK=0 has no legacy kernels and prefill_elem_own_on() is always true.
#pragma once

#include <sycl/sycl.hpp>
#include "../../runtime/env_b70.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

#ifndef ARCHI_KEEP_LEGACY_FALLBACK
#define ARCHI_KEEP_LEGACY_FALLBACK 1
#endif

namespace own::kernels::prefill_elem {

constexpr int kN = 2048;           // the model width
constexpr int kHC = 4;             // residual streams
constexpr int kD = kN * kHC;       // 8192
constexpr int kLR = 256;           // hc_lr
constexpr int kWarp = 32;
constexpr int kWg = 256;

// ARCHI_M12_PREFILL_ELEM_OWN: unset, empty or any value but 0 = own/'s kernels, "0" = the legacy kernels (a KEEP build only)
inline bool prefill_elem_own_on() {
#if ARCHI_KEEP_LEGACY_FALLBACK
    const char* v = archi::env::get("ARCHI_M12_PREFILL_ELEM_OWN");
    return !(v != nullptr && v[0] == '0');
#else
    return true;
#endif
}

// The host copy / staging pool of one layer (strata::kernels::KvHostPools' fields the prompt path's append writes).
struct HostPools {
    uint16_t* k_pool = nullptr;
    uint16_t* v_pool = nullptr;
    int8_t* k_q = nullptr;
    int8_t* v_q = nullptr;
    uint16_t* k_scale = nullptr;
    uint16_t* v_scale = nullptr;
    HostPools() = default;
    template <class P>
    HostPools(const P& p) : k_pool(p.k_pool), v_pool(p.v_pool), k_q(p.k_q), v_q(p.v_q), k_scale(p.k_scale), v_scale(p.v_scale) {}
    template <class P>
    static HostPools from(const P* p) { return p ? HostPools(*p) : HostPools(); }
};

namespace detail {

// kernel names
template <bool HALF> class PrefillElemB70_BlobDequant;
class PrefillElemB70_KvAppend;
class PrefillElemB70_ToF16;
class PrefillElemB70_ToBf16;
class PrefillElemB70_Bf16ToF16;
class PrefillElemB70_RoundF16;
class PrefillElemB70_GrSilu;
class PrefillElemB70_GrMixR;
class PrefillElemB70_GrWriteNormRs;
class PrefillElemB70_GrWriteCvecNormRs;
class PrefillElemB70_GrWriteCvecNormRsRank2;
class PrefillElemB70_GrWrite;
class PrefillElemB70_GrBroadcast;

// ARCHI_KV_WIDE_HOST (default on): the host copy and the staging pool are written four bytes a lane.
inline bool wide_host_env() {
    static const bool on = [] {
        const char* v = archi::env::get("ARCHI_KV_WIDE_HOST");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}

// ---- fp16 / bf16 conversions: the engine's (strata::kernels::f16_from_f32 / f32_from_f16, prefill's bf / bf_lo / hf_sat)
inline uint16_t hf(float f) {   // round to nearest even, finite overflow -> inf, inf / NaN stay
    const uint32_t x = sycl::bit_cast<uint32_t>(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t rawexp = (x >> 23) & 0xFFu;
    int exp = (int) rawexp - 127 + 15;
    uint32_t man = x & 0x7FFFFFu;
    if (rawexp == 0xFFu) return (uint16_t) (sign | 0x7C00u | (man ? 0x200u : 0u));
    if (exp >= 31) return (uint16_t) (sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        man |= 0x800000u;
        const uint32_t sh = (uint32_t) (14 - exp);
        uint32_t h = (man >> sh) & 0x3FFu;
        const uint32_t rem = man & ((1u << sh) - 1u);
        if (rem > (1u << (sh - 1)) || (rem == (1u << (sh - 1)) && (h & 1u))) ++h;
        return (uint16_t) (sign | h);
    }
    uint16_t h = (uint16_t) (sign | ((uint32_t) exp << 10) | (man >> 13));
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return h;
}
inline float f16f(uint16_t h) {   // exact, subnormals included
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
    return sycl::bit_cast<float>(out);
}
inline uint16_t hf_sat(float f) {   // saturated at +-65504, NaN stays NaN
    return hf(sycl::isnan(f) ? f : sycl::fmin(sycl::fmax(f, -65504.0f), 65504.0f));
}
inline uint16_t bf(float f) {   // no NaN handling (the engine's)
    uint32_t u = sycl::bit_cast<uint32_t>(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
inline uint16_t bf_lo(float f, uint16_t hi) { return bf(f - sycl::bit_cast<float>((uint32_t) hi << 16)); }
inline float sigm(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }

inline float warp_sum(const sycl::sub_group& sg, float v) {   // the engine's 32-lane xor tree
    for (int o = 16; o > 0; o >>= 1) v += sycl::permute_group_by_xor(sg, v, o);
    return v;
}
// work-group sum for up to 1024 work-items, the result broadcast (the engine's block_sum)
inline float block_sum(const sycl::nd_item<1>& it, float v, float* sh) {
    const sycl::sub_group sg = it.get_sub_group();
    const int tid = (int) it.get_local_id(0), lane = tid & 31, w = tid >> 5;
    v = warp_sum(sg, v);
    sycl::group_barrier(it.get_group());
    if (lane == 0) sh[w] = v;
    sycl::group_barrier(it.get_group());
    const int nw = ((int) it.get_local_range(0) + 31) >> 5;
    float t = (tid < nw) ? sh[tid] : 0.0f;
    if (w == 0) t = warp_sum(sg, t);
    if (tid == 0) sh[0] = t;
    sycl::group_barrier(it.get_group());
    return sh[0];
}

}  // namespace detail

// ===================================================================================================================
// Strata blob: gate/up codes [1024][512 B], down codes [2048][128 B], gate/up scales [1024][32] f16, down scales [2048][8] f16
// -> BF16 (HALF = false) or FP16 (HALF = true) matrices: gate/up [1024, 2048], down [2048, 512].  One work-item a code byte.
template <bool HALF>
inline sycl::event blob_dequant_b70(sycl::queue& q, const uint8_t* blob, uint16_t* gu16, uint16_t* d16) {
    constexpr size_t O_D_CODES = (size_t) 1024 * 512, O_GU_SC = O_D_CODES + (size_t) 2048 * 128,
                     O_D_SC = O_GU_SC + (size_t) 1024 * 32 * 2;
    static_assert(O_D_SC + (size_t) 2048 * 8 * 2 == 884736, "Qwen4-35B-A3B expert blob (kBLOB)");
    const int64_t n_gu = 1024LL * 512, n_d = 2048LL * 128;
    return q.parallel_for<detail::PrefillElemB70_BlobDequant<HALF>>(sycl::range<1>((size_t) (n_gu + n_d)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0];
        auto out = [](float v) -> uint16_t { return HALF ? detail::hf(v) : detail::bf(v); };
        if (i < n_gu) {
            const int64_t row = i / 512, byte = i % 512;
            const uint8_t c = blob[row * 512 + byte];
            const uint8_t* sp = blob + O_GU_SC + (size_t) (row * 32 + (byte * 4) / 64) * 2;
            const float d = detail::f16f((uint16_t) (sp[0] | (sp[1] << 8)));
            uint16_t* o = gu16 + row * 2048 + byte * 4;
            for (int k = 0; k < 4; ++k) o[k] = out((float) (((c >> (2 * k)) & 3) - 1) * d);
        } else {
            const int64_t j = i - n_gu, row = j / 128, byte = j % 128;
            const uint8_t c = blob[O_D_CODES + row * 128 + byte];
            const uint8_t* sp = blob + O_D_SC + (size_t) (row * 8 + (byte * 4) / 64) * 2;
            const float d = detail::f16f((uint16_t) (sp[0] | (sp[1] << 8)));
            uint16_t* o = d16 + row * 512 + byte * 4;
            for (int k = 0; k < 4; ++k) o[k] = out((float) (((c >> (2 * k)) & 3) - 1) * d);
        }
    });
}

// ===================================================================================================================
// K and V of T consecutive cells (K, V: [T, 2, 256]; positions pos0 .. pos0 + T - 1) into the paged pools: FP16
// (k_pool / v_pool) or INT8 codes + an FP16 scale per 64 (k_q ..., sb = f16(amax / 127), q = clamp(rint(x / f32(sb)), +-127)).
// One work-group of 64 a (token, kv head, 64-value group).  The pool page is written only when its table entry is >= 0; the
// host copy and the staging pool (identity layout, row_id from the position) whenever given.  wide_mode: -1 = ARCHI_KV_WIDE_HOST
// (default on), else 0 / 1: the host / staging stores four bytes a lane, 64 contiguous bytes a group.
// page_size must be > 0 (a position is mapped through page_table[pos / page_size]).
inline sycl::event kv_append_b70(sycl::queue& q, const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table,
                                 int64_t page_size, uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale,
                                 uint16_t* v_scale, const HostPools& host, const HostPools& stage, int wide_mode = -1) {
    if (T <= 0) return sycl::event();
    if (page_size <= 0) throw std::invalid_argument("prefill_elem::kv_append_b70: page_size");
    const int32_t* table = page_table;
    const bool wide = wide_mode < 0 ? detail::wide_host_env() : wide_mode != 0;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> wm(sycl::range<1>(2), h);
        sycl::local_accessor<uint32_t, 1> lane(sycl::range<1>(64), h);   // the group's 64 values, for the wide stores
        h.parallel_for<detail::PrefillElemB70_KvAppend>(
            sycl::nd_range<3>({(size_t) T, 2, 8 * 64}, {1, 1, 64}), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(kWarp)]] {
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
            int qv = 0;
            if (sf > 0.0f) { qv = (int) sycl::rint(x / sf); qv = qv < -127 ? -127 : (qv > 127 ? 127 : qv); }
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
// casts: n elements
inline sycl::event to_f16_b70(sycl::queue& q, const float* x, uint16_t* y, int64_t n) {   // y = fp16 bits of x
    if (n <= 0) return sycl::event();
    return q.parallel_for<detail::PrefillElemB70_ToF16>(sycl::range<1>((size_t) n), [=](sycl::id<1> i) { y[i] = detail::hf(x[i]); });
}
// y = bf16 bits of x; ylo (null: none) = bf16(x - y), W.y + W.ylo carrying ~16 mantissa bits of x
inline sycl::event to_bf16_b70(sycl::queue& q, const float* x, uint16_t* y, int64_t n, uint16_t* ylo) {
    if (n <= 0) return sycl::event();
    return q.parallel_for<detail::PrefillElemB70_ToBf16>(sycl::range<1>((size_t) n), [=](sycl::id<1> i) {
        const uint16_t h = detail::bf(x[i]);
        y[i] = h;
        if (ylo) ylo[i] = detail::bf_lo(x[i], h);
    });
}
// bf16 -> fp16 bits, finite values past FP16's range saturated at +-65504 (Inf and NaN stay)
inline sycl::event bf16_to_f16_b70(sycl::queue& q, const uint16_t* x, uint16_t* y, int64_t n) {
    if (n <= 0) return sycl::event();
    return q.parallel_for<detail::PrefillElemB70_Bf16ToF16>(sycl::range<1>((size_t) n), [=](sycl::id<1> i) {
        const float f = sycl::bit_cast<float>((uint32_t) x[i] << 16);
        y[i] = sycl::isinf(f) ? detail::hf(f) : detail::hf_sat(f);
    });
}
// y = fp32(fp16(x))
inline sycl::event round_f16_b70(sycl::queue& q, const float* x, float* y, int64_t n) {
    if (n <= 0) return sycl::event();
    return q.parallel_for<detail::PrefillElemB70_RoundF16>(sycl::range<1>((size_t) n), [=](sycl::id<1> i) { y[i] = detail::f16f(detail::hf(x[i])); });
}

// ===================================================================================================================
// hyper-connection (n_embd 2048, hc 4, hc_lr 256)
// lo16[t, k] = bf16(silu(lo[t, k] / hc)), lo16_lo (null: none) = its bf16 residual
inline sycl::event gr_silu_b70(sycl::queue& q, const float* lo, uint16_t* lo16, int64_t T, uint16_t* lo16_lo) {
    if (T <= 0) return sycl::event();
    return q.parallel_for<detail::PrefillElemB70_GrSilu>(sycl::range<1>((size_t) (T * kLR)), [=](sycl::id<1> i) {
        const float x = lo[i] / (float) kHC;
        const float v = x / (1.0f + sycl::exp(-x));
        const uint16_t h = detail::bf(v);
        lo16[i] = h;
        if (lo16_lo) lo16_lo[i] = detail::bf_lo(v, h);
    });
}

// mixed[t, d] = mean_c (R * rs * w)[t, c, d] * sigmoid(g[t, c, d]); mixed / mixed16 / mixed_h / mixed16_lo may be null
inline sycl::event gr_mix_r_b70(sycl::queue& q, const float* R, const float* rs, const float* w, const float* g, float* mixed,
                                uint16_t* mixed16, int64_t T, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    if (T <= 0) return sycl::event();
    return q.parallel_for<detail::PrefillElemB70_GrMixR>(sycl::range<1>((size_t) (T * kN)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], t = i / kN, d = i % kN;
        float s = 0.0f;
        for (int c = 0; c < kHC; ++c) {
            const int64_t j = t * kD + c * kN + d;
            const float x = R[j] * rs[t * kHC + c] * w[(int64_t) c * kN + d];   // gr_norm_rs's value, bit for bit
            s = sycl::fma(x, detail::sigm(g[j]), s);
        }
        s /= (float) kHC;
        if (mixed) mixed[i] = s;
        if (mixed16) {
            const uint16_t h = detail::bf(s);
            mixed16[i] = h;
            if (mixed16_lo) mixed16_lo[i] = detail::bf_lo(s, h);
        }
        if (mixed_h) mixed_h[i] = detail::hf(s);
    });
}

// gr_write for one row (t, c), then gr_norm_rs's reduction over it with the next half's norm weights (work-group 256, stride 256)
inline sycl::event gr_write_norm_rs_b70(sycl::queue& q, float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w,
                                        float eps, float* rs_out, uint16_t* xn16, int64_t T, uint16_t* xn16_lo) {
    if (T <= 0) return sycl::event();
    constexpr int PER = (kN + 255) / 256;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(sycl::range<1>(32), h);
        h.parallel_for<detail::PrefillElemB70_GrWriteNormRs>(
            sycl::nd_range<1>((size_t) (T * kHC) * kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
            const int64_t row = (int64_t) it.get_group(0);   // t * 4 + c
            const int64_t t = row / kHC;
            const int c = (int) (row % kHC);
            const int tid = (int) it.get_local_id(0);
            float* r = R + row * kN;
            const float sc = 2.0f * detail::sigm(inj[t * inj_ld + c] / (float) kHC);
            float v[PER];
            float ss = 0.0f;
            int k = 0;
            for (int d = tid; d < kN; d += 256, ++k) {
                const float x = sycl::fma(bo[t * kN + d], sc, r[d]);
                r[d] = x;
                v[k] = x;
                ss += x * x;
            }
            const float rs = sycl::rsqrt(detail::block_sum(it, ss, &sh[0]) / (float) kN + eps);
            if (tid == 0) rs_out[row] = rs;
            k = 0;
            for (int d = tid; d < kN; d += 256, ++k) {
                const float x = v[k] * rs * w[c * kN + d];
                const uint16_t hi = detail::bf(x);
                xn16[row * kN + d] = hi;
                if (xn16_lo) xn16_lo[row * kN + d] = detail::bf_lo(x, hi);
            }
        });
    });
}

// gr_write, the control vector's steer (cvec_apply's dot order and two-level sum) and gr_norm_rs of the next half in one pass.
// dir: the control vector's directions [layers][kN] (device); s_l: its per-layer strengths (device); on: its enable flag
// (device int); mode: 0 = projection, else additive.  The caller has checked that a vector is loaded.
// Wave 10: optional Rank-2 second basis (dir2_tab, s2_l, req_scale2). When dir2_tab == nullptr, executes the unchanged Rank-1 kernel (0-ULP).
inline sycl::event gr_write_cvec_norm_rs_b70(sycl::queue& q, float* R, const float* bo, const float* inj_in, int64_t inj_ld, int64_t layer,
                                             const float* dir_tab, const float* s_l, const int* on, int mode, const float* w, float eps,
                                             float* rs_out, uint16_t* xn16, int64_t T, uint16_t* xn16_lo,
                                             const float* req_scale = nullptr,
                                             const float* dir2_tab = nullptr, const float* s2_l = nullptr,
                                             const float* req_scale2 = nullptr) {
    if (T <= 0) return sycl::event();
    constexpr int PER = (kN + 255) / 256;
    const float* inj = inj_in;
    const float* dir = dir_tab + layer * kN;
    if (dir2_tab != nullptr && s2_l != nullptr) {
        const float* dir2 = dir2_tab + layer * kN;
        return q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sh(sycl::range<1>(32), h);
            sycl::local_accessor<float, 1> part(sycl::range<1>(2 * (256 / kWarp)), h);
            h.parallel_for<detail::PrefillElemB70_GrWriteCvecNormRsRank2>(
                sycl::nd_range<1>((size_t) (T * kHC) * kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
                const sycl::sub_group sg = it.get_sub_group();
                const int64_t row = (int64_t) it.get_group(0);   // t * 4 + c
                const int64_t t = row / kHC;
                const int c = (int) (row % kHC);
                const int tid = (int) it.get_local_id(0);
                float* r = R + row * kN;
                const float sc = 2.0f * detail::sigm(inj[t * inj_ld + c] / (float) kHC);
                const float sv1 = s_l[layer];
                const float sv2 = s2_l[layer];
                const float rs_mul1 = (req_scale != nullptr) ? *req_scale : 1.0f;
                const float rs_mul2 = (req_scale2 != nullptr) ? *req_scale2 : rs_mul1;
                const bool steer1 = (*on != 0) && (sv1 != 0.0f) && (rs_mul1 != 0.0f);
                const bool steer2 = (*on != 0) && (sv2 != 0.0f) && (rs_mul2 != 0.0f);
                float x[PER];
                float dot1 = 0.0f;
                float dot2 = 0.0f;
                int k = 0;
                for (int d = tid; d < kN; d += 256, ++k) {
                    const float xv = sycl::fma(bo[t * kN + d], sc, r[d]);
                    x[k] = xv;
                    if (mode == 0) {
                        if (steer1) dot1 = sycl::fma(xv, dir[d], dot1);
                        if (steer2) dot2 = sycl::fma(xv, dir2[d], dot2);
                    }
                }
                if (mode == 0 && (steer1 || steer2)) {
                    constexpr int kWarps = 256 / kWarp;
                    if (steer1) {
                        for (int o = 16; o > 0; o >>= 1) dot1 += sycl::permute_group_by_xor(sg, dot1, o);
                        if ((tid & 31) == 0) part[tid >> 5] = dot1;
                    }
                    if (steer2) {
                        for (int o = 16; o > 0; o >>= 1) dot2 += sycl::permute_group_by_xor(sg, dot2, o);
                        if ((tid & 31) == 0) part[kWarps + (tid >> 5)] = dot2;
                    }
                    sycl::group_barrier(it.get_group());
                    if (tid < 32) {
                        if (steer1) {
                            float p1 = tid < kWarps ? part[tid] : 0.0f;
                            for (int o = 16; o > 0; o >>= 1) p1 += sycl::permute_group_by_xor(sg, p1, o);
                            if (tid == 0) part[0] = p1;
                        }
                        if (steer2) {
                            float p2 = tid < kWarps ? part[kWarps + tid] : 0.0f;
                            for (int o = 16; o > 0; o >>= 1) p2 += sycl::permute_group_by_xor(sg, p2, o);
                            if (tid == 0) part[kWarps] = p2;
                        }
                    }
                    sycl::group_barrier(it.get_group());
                    if (steer1) dot1 = part[0] * (sv1 * rs_mul1);
                    if (steer2) dot2 = part[kWarps] * (sv2 * rs_mul2);
                }
                float ss = 0.0f;
                k = 0;
                for (int d = tid; d < kN; d += 256, ++k) {
                    float xv = x[k];
                    if (steer1) {
                        xv = mode == 0 ? sycl::fma(-dot1, dir[d], xv)
                                       : (rs_mul1 == 1.0f ? (xv + dir[d]) : sycl::fma(rs_mul1, dir[d], xv));
                    }
                    if (steer2) {
                        xv = mode == 0 ? sycl::fma(-dot2, dir2[d], xv)
                                       : (rs_mul2 == 1.0f ? (xv + dir2[d]) : sycl::fma(rs_mul2, dir2[d], xv));
                    }
                    r[d] = xv;
                    x[k] = xv;
                    ss += xv * xv;
                }
                const float rs = sycl::rsqrt(detail::block_sum(it, ss, &sh[0]) / (float) kN + eps);
                if (tid == 0) rs_out[row] = rs;
                k = 0;
                for (int d = tid; d < kN; d += 256, ++k) {
                    const float v = x[k] * rs * w[c * kN + d];
                    const uint16_t hi = detail::bf(v);
                    xn16[row * kN + d] = hi;
                    if (xn16_lo) xn16_lo[row * kN + d] = detail::bf_lo(v, hi);
                }
            });
        });
    }
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(sycl::range<1>(32), h);
        sycl::local_accessor<float, 1> part(sycl::range<1>(256 / kWarp), h);
        h.parallel_for<detail::PrefillElemB70_GrWriteCvecNormRs>(
            sycl::nd_range<1>((size_t) (T * kHC) * kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t row = (int64_t) it.get_group(0);   // t * 4 + c
            const int64_t t = row / kHC;
            const int c = (int) (row % kHC);
            const int tid = (int) it.get_local_id(0);
            float* r = R + row * kN;
            const float sc = 2.0f * detail::sigm(inj[t * inj_ld + c] / (float) kHC);
            const float sv = s_l[layer];
            const float rs_mul = (req_scale != nullptr) ? *req_scale : 1.0f;
            const bool steer = (*on != 0) && (sv != 0.0f) && (rs_mul != 0.0f);   // uniform over the group
            float x[PER];
            float dot = 0.0f;
            int k = 0;
            for (int d = tid; d < kN; d += 256, ++k) {   // gr_write, then cvec_apply's dot
                const float xv = sycl::fma(bo[t * kN + d], sc, r[d]);
                x[k] = xv;
                if (steer && mode == 0) dot = sycl::fma(xv, dir[d], dot);
            }
            if (steer && mode == 0) {   // cvec_apply's two-level sum
                for (int o = 16; o > 0; o >>= 1) dot += sycl::permute_group_by_xor(sg, dot, o);
                if ((tid & 31) == 0) part[tid >> 5] = dot;
                sycl::group_barrier(it.get_group());
                if (tid < 32) {
                    float p = tid < 256 / 32 ? part[tid] : 0.0f;
                    for (int o = 16; o > 0; o >>= 1) p += sycl::permute_group_by_xor(sg, p, o);
                    if (tid == 0) part[0] = p;
                }
                sycl::group_barrier(it.get_group());
                dot = part[0] * (sv * rs_mul);
            }
            float ss = 0.0f;
            k = 0;
            for (int d = tid; d < kN; d += 256, ++k) {   // the update, then gr_norm_rs's sum of squares
                float xv = x[k];
                if (steer) {
                    xv = mode == 0 ? sycl::fma(-dot, dir[d], xv)
                                   : (rs_mul == 1.0f ? (xv + dir[d]) : sycl::fma(rs_mul, dir[d], xv));
                }
                r[d] = xv;
                x[k] = xv;
                ss += xv * xv;
            }
            const float rs = sycl::rsqrt(detail::block_sum(it, ss, &sh[0]) / (float) kN + eps);
            if (tid == 0) rs_out[row] = rs;
            k = 0;
            for (int d = tid; d < kN; d += 256, ++k) {
                const float v = x[k] * rs * w[c * kN + d];
                const uint16_t hi = detail::bf(v);
                xn16[row * kN + d] = hi;
                if (xn16_lo) xn16_lo[row * kN + d] = detail::bf_lo(v, hi);
            }
        });
    });
}

// R[t, c, d] += bo[t, d] * 2 sigmoid(inj[t, c] / hc)   (inj has row stride inj_ld)
inline sycl::event gr_write_b70(sycl::queue& q, float* R, const float* bo, const float* inj, int64_t inj_ld, int64_t T) {
    if (T <= 0) return sycl::event();
    return q.parallel_for<detail::PrefillElemB70_GrWrite>(sycl::range<1>((size_t) (T * kD)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], t = i / kD, c = (i % kD) / kN, d = i % kN;
        R[i] = sycl::fma(bo[t * kN + d], 2.0f * detail::sigm(inj[t * inj_ld + c] / (float) kHC), R[i]);
    });
}

// R[t, c, :] = e[t, :] for all four streams (the embedding broadcast)
inline sycl::event gr_broadcast_b70(sycl::queue& q, const float* e, float* R, int64_t T) {
    if (T <= 0) return sycl::event();
    return q.parallel_for<detail::PrefillElemB70_GrBroadcast>(sycl::range<1>((size_t) (T * kD)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], t = i / kD, d = i % kN;
        R[i] = e[t * kN + d];
    });
}

}  // namespace own::kernels::prefill_elem
