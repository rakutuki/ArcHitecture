// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/cpu/tq_cpu_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/cpu/tq_cpu_b70.hpp - the trellis expert formats (TQ2_T / TQK6 / TQK7, ggml types 144-146) on the CPU,
// baseline x86-64 part (Phase 17 Track C3): the 32768 x 4 int16 state table, the scalar reference rows, the Q8_0
// activation unpacking, the run-time ISA choice and the row / gate-up dispatch.  NO AVX here (ISA separation, #795):
// the AVX2 and AVX-512 rows are in tq_avx2_b70.hpp / tq_avx512_b70.hpp and reach this code only through the function
// pointers of `Ops` (injected by the caller), so a TU that includes this header holds no AVX instruction.
// Host-only; no strata/*, src/*, third_party/*, ggml*.h or <sycl/sycl.hpp> include.
//
// THE DECODE: a 32768 x 4 int16 table maps a state straight to its four weights at scale 2^13 (fp16 * 8192, round half
// away from zero).  THE ARITHMETIC, identical on every ISA (the 0-ULP contract across scalar / AVX2 / AVX-512):
//   S[i][k] = sum_j w16[i][32k + j] * q8[i][k][j]                    exact in int32
//   acc[k]  = fma((float) S[i][k], d_w[i] * d_a[i][k], acc[k])        blocks i in order, k = 0..3
//   dot     = ((acc[0] + acc[1]) + (acc[2] + acc[3])) * 2^-13
#pragma once

#include <cmath>
#include "../../../runtime/env_b70.hpp"
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "cpu_common_b70.hpp"
#include "tq_states_b70.hpp"

// The AVX units exist on x86-64 builds only; anything else (arm64) runs the scalar kernel.
#if defined(__x86_64__) || defined(_M_X64)
#define OWN_TQ_X86 1
#endif

namespace own::cpu::tq {

enum class Isa : int { scalar = 0, avx2 = 1, avx512 = 2 };

inline constexpr int kBlock = 128;

static_assert(sizeof(block_tq2_t) == 2 + 4 * 8 && sizeof(block_tqk6) == 2 + 4 * 6 && sizeof(block_tqk7) == 2 + 4 * 7,
              "trellis block sizes: 2 + 4 * K");

/// One token's Q8_0 activation unpacked for the kernels: int8 widened to int16, the scales as floats.  Callers may pass
/// any type with the same two members (`q`, `d`) as `Act` to the templates below.
struct Act {
    alignas(64) std::int16_t q[kMaxN];
    alignas(64) float d[kMaxN / 32];
};

/// Run-time CPU probes, injected (the CPUID code lives elsewhere).
struct Probe {
    bool (*avx2_ok)() = nullptr;
    bool (*avx512_ok)() = nullptr;
};

template <class ActT>
using RowsFn = void (*)(int kb, const std::uint8_t* w, std::size_t row_bytes, int n, const ActT* const* a, int nt,
                        float* const* out, int r0, int r1);

/// The per-ISA row kernels, injected (null = not compiled; the scalar kernel runs).
template <class ActT>
struct Ops {
    Probe probe;
    RowsFn<ActT> rows_avx2 = nullptr;
    RowsFn<ActT> rows_avx512 = nullptr;
};

// ---- the state table ----
namespace detail {

alignas(64) inline std::int16_t g_table[(kStateMask + 1) * 4];

inline void fill_table() {
    for (std::uint32_t s = 0; s <= kStateMask; ++s) {
        const std::uint32_t x = s * 0x9e3779b1u;
        const std::uint32_t pts[2] = {x >> 21, (x >> 10) & 2047u};   // the hash's two codebook points
        for (int h = 0; h < 2; ++h)
            for (int j = 0; j < 2; ++j) {
                // fp16 * 2^13 is exact in float; round half away from zero, as the fork's ggml-cpu table does
                const float v = half_to_float(tq_lut_f16[2 * pts[h] + j]) * 8192.0f;
                g_table[4 * s + 2 * h + j] = (std::int16_t) (v < 0.0f ? v - 0.5f : v + 0.5f);
            }
    }
}

inline int env_isa_cap() {
    const char* e = archi::env::get("ARCHI_TQ_ISA");
    if (e == nullptr || *e == 0) return 2;
    const std::string v(e);
    if (v == "scalar") return 0;
    if (v == "avx2") return 1;
    return 2;
}

template <int KB, class ActT>
void rows_scalar_t(const std::uint8_t* w, std::size_t row_bytes, int n, const ActT* const* a, int nt, float* const* out,
                   int r0, int r1);

}  // namespace detail

/// The 32768 x 4 int16 state table (filled on first use; thread-safe).
inline const std::int16_t* state_table() {
    static std::once_flag once;
    std::call_once(once, detail::fill_table);
    return detail::g_table;
}

inline bool supported(int t) noexcept { return t == 144 || t == 145 || t == 146; }
inline int kbits(int t) noexcept { return t == 144 ? 8 : t == 145 ? 6 : t == 146 ? 7 : 0; }
inline std::size_t block_bytes(int t) noexcept { return (std::size_t) (2 + 4 * kbits(t)); }

inline bool isa_ok(Isa isa, const Probe& p) {
#if defined(OWN_TQ_X86)
    switch (isa) {
        case Isa::avx512: return p.avx512_ok != nullptr && p.avx512_ok();
        case Isa::avx2: return p.avx2_ok != nullptr && p.avx2_ok();
        default: return true;
    }
#else
    (void) p;
    return isa == Isa::scalar;   // the AVX units are not compiled, the scalar kernel runs
#endif
}

/// The best ISA this CPU runs (capped by ARCHI_TQ_ISA).
inline Isa best_isa(const Probe& p) {
    static const Isa isa = [&p] {
        const int cap = detail::env_isa_cap();
        if (cap >= 2 && isa_ok(Isa::avx512, p)) return Isa::avx512;
        if (cap >= 1 && isa_ok(Isa::avx2, p)) return Isa::avx2;
        return Isa::scalar;
    }();
    return isa;
}

/// ARCHI_NO_TQ_KERNELS=1 absent.  Every CPU runs the kernels (the scalar one on baseline x86-64).
inline bool kernels_enabled() {
    static const bool on = [] {
        if (const char* e = archi::env::get("ARCHI_NO_TQ_KERNELS"); e != nullptr && std::atoi(e) != 0) return false;
        return true;
    }();
    return on;
}

inline const char* isa_name(Isa isa) {
    return isa == Isa::avx512 ? "avx512" : isa == Isa::avx2 ? "avx2" : "scalar";
}

/// Q8_0 (block_q8_0: fp16 d, 32 x int8) -> int16 values and float scales.
template <class ActT>
inline void unpack_act(const void* q8_0, int n, ActT& a) {
    const std::uint8_t* p = (const std::uint8_t*) q8_0;
    for (int b = 0; b < n / 32; ++b, p += 34) {
        a.d[b] = half_to_float(ld16(p));
        const std::int8_t* q = (const std::int8_t*) (p + 2);
        for (int j = 0; j < 32; ++j) a.q[32 * b + j] = q[j];
    }
}

template <class ActT>
void rows_scalar(int kb, const std::uint8_t* w, std::size_t row_bytes, int n, const ActT* const* a, int nt,
                 float* const* out, int r0, int r1);

namespace detail {

template <int KB, class ActT>
void rows_scalar_t(const std::uint8_t* w, std::size_t row_bytes, int n, const ActT* const* a, int nt, float* const* out,
                   int r0, int r1) {
    const int nb = n / 128;
    constexpr std::size_t bsz = 2 + 4 * KB;
    const std::int16_t* tab = state_table();
    for (int r = r0; r < r1; ++r) {
        const std::uint8_t* x = w + (std::size_t) r * row_bytes;
        float acc[kMaxTokens][4] = {};
        for (int i = 0; i < nb; ++i) {
            const std::uint8_t* blk = x + (std::size_t) i * bsz;
            const float dx = half_to_float(ld16(blk));
            std::uint32_t st[32];
            states32<KB>(blk + 2, st);
            for (int t = 0; t < nt; ++t) {
                const std::int16_t* q = a[t]->q + 128 * i;
                for (int k = 0; k < 4; ++k) {
                    std::int32_t s = 0;
                    for (int j = 0; j < 8; ++j) {
                        const std::int16_t* wv = tab + 4 * st[8 * k + j];
                        const std::int16_t* qv = q + 32 * k + 4 * j;
                        s += wv[0] * qv[0] + wv[1] * qv[1] + wv[2] * qv[2] + wv[3] * qv[3];
                    }
                    const float sc = dx * a[t]->d[4 * i + k];
                    acc[t][k] = std::fma((float) s, sc, acc[t][k]);
                }
            }
        }
        for (int t = 0; t < nt; ++t)
            out[t][r] = ((acc[t][0] + acc[t][1]) + (acc[t][2] + acc[t][3])) * (1.0f / 8192.0f);
    }
}

// the activations of one call, unpacked once for all its rows
template <class ActT>
struct ActSet {
    ActT act[kMaxTokens];
    const ActT* ptr[kMaxTokens];
};

template <class ActT>
ActSet<ActT>& unpack_all(const void* const* act, int n, int nt) {
    thread_local std::unique_ptr<ActSet<ActT>> set;
    if (!set) set.reset(new ActSet<ActT>);
    for (int t = 0; t < nt; ++t) {
        unpack_act(act[t], n, set->act[t]);
        set->ptr[t] = &set->act[t];
    }
    return *set;
}

template <class ActT>
void rows_on(const Ops<ActT>& ops, Isa isa, int kb, const std::uint8_t* w, std::size_t row_bytes, int n,
             const ActT* const* a, int nt, float* const* out, int r0, int r1) {
    switch (isa) {
#if defined(OWN_TQ_X86)
        case Isa::avx512:
            if (ops.rows_avx512 != nullptr) { ops.rows_avx512(kb, w, row_bytes, n, a, nt, out, r0, r1); return; }
            break;
        case Isa::avx2:
            if (ops.rows_avx2 != nullptr) { ops.rows_avx2(kb, w, row_bytes, n, a, nt, out, r0, r1); return; }
            break;
#endif
        default: break;
    }
    rows_scalar(kb, w, row_bytes, n, a, nt, out, r0, r1);
}

}  // namespace detail

/// The scalar reference rows (rows [r0, r1)).
template <class ActT>
void rows_scalar(int kb, const std::uint8_t* w, std::size_t row_bytes, int n, const ActT* const* a, int nt,
                 float* const* out, int r0, int r1) {
    if (kb == 8) detail::rows_scalar_t<8>(w, row_bytes, n, a, nt, out, r0, r1);
    else if (kb == 6) detail::rows_scalar_t<6>(w, row_bytes, n, a, nt, out, r0, r1);
    else detail::rows_scalar_t<7>(w, row_bytes, n, a, nt, out, r0, r1);
}

/// Rows [r0, r1) of a trellis matrix against `nt` (<= 8) Q8_0 activations of n values: out[t][r] = w_r . a[t].
template <class ActT>
void rows(const Ops<ActT>& ops, Isa isa, int ggml_type, const std::uint8_t* w, std::size_t row_bytes, int n,
          const void* const* act, int nt, float* const* out, int r0, int r1) {
    if (!isa_ok(isa, ops.probe)) std::abort();   // a caller bug: asked for an ISA this CPU does not have
    state_table();
    const detail::ActSet<ActT>& s = detail::unpack_all<ActT>(act, n, nt);
    detail::rows_on(ops, isa, kbits(ggml_type), w, row_bytes, n, s.ptr, nt, out, r0, r1);
}

/// Gate and up rows [r0, r1) (gate at blob, up at blob + up_off): ff[t][r] = silu(g) * u (native_gu_rows' expression).
template <class ActT>
void gu_rows(const Ops<ActT>& ops, Isa isa, int ggml_type, const std::uint8_t* blob, std::size_t gu_row,
             std::size_t up_off, int n, const void* const* act, int nt, float* const* ff, int r0, int r1) {
    if (!isa_ok(isa, ops.probe)) std::abort();
    state_table();
    const detail::ActSet<ActT>& s = detail::unpack_all<ActT>(act, n, nt);
    thread_local std::vector<float> gbuf, ubuf;
    const std::size_t nr = (std::size_t) r1;   // row r of token t at [t * r1 + r]
    if (gbuf.size() < nr * kMaxTokens) { gbuf.resize(nr * kMaxTokens); ubuf.resize(nr * kMaxTokens); }
    float* gp[kMaxTokens] = {};
    float* up[kMaxTokens] = {};
    for (int t = 0; t < nt; ++t) {
        gp[t] = gbuf.data() + (std::size_t) t * nr;
        up[t] = ubuf.data() + (std::size_t) t * nr;
    }
    const int kb = kbits(ggml_type);
    detail::rows_on(ops, isa, kb, blob, gu_row, n, s.ptr, nt, gp, r0, r1);
    detail::rows_on(ops, isa, kb, blob + up_off, gu_row, n, s.ptr, nt, up, r0, r1);
    for (int t = 0; t < nt; ++t)
        for (int r = r0; r < r1; ++r) {
            const float g = gp[t][r], u = up[t][r];
            ff[t][r] = (g / (1.f + std::exp(-g))) * u;
        }
}

}  // namespace own::cpu::tq
