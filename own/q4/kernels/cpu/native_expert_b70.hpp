// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/cpu/native_expert_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/cpu/native_expert_b70.hpp - Phase 17 Wave 1 Track C4: the routing of one native (GGUF-form) expert on the CPU.
//
// Everything that decides WHICH kernel computes a row set lives here: the layer geometry (native_fmt), the activation
// quantizers (Hadamard rotation first, then canon / Q2_0 ActQ / Q8_K AVX2 / the traits' from_float), the gate/up and down
// dispatch (canon, Q2_0, mixed gate/up, trellis, IQ AVX-512 / AVX-2, K-quant / Q8_0 multi-token, CPU traits dot) and the
// SwiGLU join.  The rules, the env knobs, the #152 verify-window contract (native_gu_mt_min = 1) and every message are the
// engine's (src/kernels/cpu/native_expert.cpp, before the move) character for character.
//
// Host-only, MIT: no strata/*, src/*, third_party/*, external-library headers or <sycl/sycl.hpp> include.  What needs the CPU native traits (gguf_cpu_traits_b70.hpp; type traits:
// from_float, vec_dot, to_float, type_size, blck_size) and the other CPU kernels comes in through `Ops`, a struct of static
// members the engine fills (see the "Ops contract" below).  GGUF type ids are the plain numbers of the GGUF type enumeration.
#pragma once

#include <cmath>
#include "../../../runtime/env_b70.hpp"
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <new>
#include <string>
#include <vector>

namespace own::cpu {

// ---- GGUF type ids this routing names (the numbers of the GGUF type enumeration; the engine static_asserts them) ----
inline constexpr int kNxQ5_1 = 7, kNxQ8_0 = 8, kNxQ2_K = 10, kNxQ3_K = 11, kNxQ4_K = 12, kNxQ8_K = 15, kNxIQ4_NL = 20,
                     kNxQ2_0 = 42;

// ---- the pool's buffer limits (a native layer must fit them) ----
inline constexpr std::size_t kNativeActBytes = 8192;   // the largest quantized gate/up activation
inline constexpr std::size_t kNativeHBytes = 4096;     // the largest quantized down activation
inline constexpr std::int64_t kNativeMaxFF = 2048;     // the widest expert intermediate

// ---- "is this format handled by that kernel" (answered here, not next to a wide-ISA kernel, #795) ----
constexpr bool native_iq512_supported(int type) noexcept {
    return type == 16 || type == 17 || type == 18 || type == 21 || type == 22;
}
constexpr bool native_iq256_supported(int type) noexcept {
    return type == 16 || type == 17 || type == 18 || type == 19 || type == 21 || type == 22 || type == 23;
}
constexpr bool native_kq256_supported(int type) noexcept { return type == 10 || type == 11 || type == 12 || type == 13 || type == 14; }

// ---- Ops contract (what `Ops` must provide; all static) ----
//  types:     Fmt (the engine's NativeFmt: gu_type, d_type, gu_act, d_act, up_type, n_embd, n_ff, gu_row, up_row, d_row,
//             up_off, down_off, bytes, act_bytes, h_bytes, had_block, had_gu, had_d, gu_signs, d_signs), ActQ, DotFn
//  constants: kH (n_embd of the Q2_0 ActQ), kMaxT, kTqBlock
//  traits:    cpu_init(), type_count(), blck_size(t), row_size(t, n), has_dot(t), dot_type(t), dot_fn(t), has_from_float(t),
//             from_float(t, x, dst, n), has_to_float(t), to_float(t, src, dst, n)
//  kernels:   cpu_avx2_ok(), cpu_avx512_ok(), cpu_avxvnni_ok(), expert_swiglu_limit(), swiglu_host(g, u, lim),
//             hadamard_rotate(x, n, block, signs), canon_layer(f), canon_quant(x, n, blk, dst, order: 0 plain, 1 q2_planes,
//             2 iq4nl_calls), canon_gu_rows / canon_down_rows, act_quant_any(x, n, ActQ&), q2_rows_any(...),
//             q8k_quant_avx2(x, dst, n), iq512_gu_rows, iq256_gu_rows, iq256_rows, kq256_rows, kq256_gu_rows, q80_256_rows,
//             q80_256_gu_rows, iq4nl256_down_rows, tq_supported(t), tq_kernels_enabled(), tq_block_bytes(t), tq_isa(),
//             tq_gu_rows, tq_rows

template <class Ops>
bool native_mixed_gu(const typename Ops::Fmt& f) { return f.up_type >= 0 && f.up_type != f.gu_type; }

namespace native_detail {

inline const char* mt_min_env() {
    static const char* env = archi::env::get("ARCHI_IQ_MT_MIN");
    return env;
}

template <class Ops>
void init_once() {
    static std::once_flag once;
    std::call_once(once, [] { Ops::cpu_init(); });
}

// Do the trellis rows take Strata's own kernels?  Always, unless ARCHI_NO_TQ_KERNELS=1 asks for the CPU traits' vec_dot AND this
// traits have a dot for the type (they have none for the trellis ids, which must never be asked about).
template <class Ops>
bool tq_rows_own(int type) {
    if (!Ops::tq_supported(type)) return false;
    if (Ops::tq_kernels_enabled()) return true;
    return type >= Ops::type_count() || !Ops::has_dot(type);
}

// Q8_K (the activations of every i-quant row): the AVX2 quantizer writes the same bytes as the scalar traits' one.
// ARCHI_NO_Q8K_AVX2=1: the scalar traits' on any CPU.
template <class Ops>
bool q8k_avx2(int type) {
    static const bool on = Ops::cpu_avx2_ok() && archi::env::get("ARCHI_NO_Q8K_AVX2") == nullptr;
    return on && type == kNxQ8_K;
}

// The K-quants and Q8_0 on the AVX-2 multi-token kernels.  ARCHI_NO_KQ256=1: the CPU traits' dot for every token count.  Q8_0
// only with AVX-VNNI.
template <class Ops>
bool kq_on(int type) {
    static const bool on = Ops::cpu_avx2_ok() && archi::env::get("ARCHI_NO_KQ256") == nullptr;
    static const bool q80 = on && Ops::cpu_avxvnni_ok();
    return type == kNxQ8_0 ? q80 : on && native_kq256_supported(type);
}

// From how many tokens a K-quant or Q8_0 part takes the multi-token kernel, the same at every token count (#152):
// Q4_K, Q5_K and Q6_K from one token; Q2_K, Q3_K and Q8_0 never.  ARCHI_IQ_MT_MIN set: the earlier rules.
template <class Ops>
int kq_mt_min(int type, int mt_min) {
    const bool k23 = type == kNxQ2_K || type == kNxQ3_K;
    if (mt_min_env() != nullptr) return k23 ? (mt_min > 4 ? mt_min : 4) : mt_min;
    return k23 || type == kNxQ8_0 ? Ops::kMaxT + 1 : 1;
}

// out[t][r] = w_r . act[t] for rows [r0, r1) of one part of type `type` (the multi-token kernels where the type has one and
// the group is large enough, else the CPU traits' dot)
template <class Ops>
void part_rows(int type, const std::uint8_t* w, std::size_t row_bytes, int n, const void* const* act, int nt,
               float* const* out, int r0, int r1, int mt_min) {
    if (nt >= kq_mt_min<Ops>(type, mt_min) && kq_on<Ops>(type)) {
        if (type == kNxQ8_0) Ops::q80_256_rows(w, row_bytes, n, act, nt, out, r0, r1);
        else Ops::kq256_rows(type, w, row_bytes, n, act, nt, out, r0, r1);
        return;
    }
    const auto dot = Ops::dot_fn(type);
    for (int r = r0; r < r1; ++r)
        for (int t = 0; t < nt; ++t) dot(n, &out[t][r], 0, w + (std::size_t) r * row_bytes, 0, act[t], 0, 1);
}

}  // namespace native_detail

template <class Ops>
std::size_t native_row_bytes(int type, std::int64_t n) {
    if (type < 0 || type >= Ops::type_count() || n <= 0 || Ops::blck_size(type) <= 0 || n % Ops::blck_size(type)) return 0;
    return Ops::row_size(type, n);
}

template <class Ops>
bool native_row_to_float(int type, const void* src, float* dst, std::int64_t n) {
    if (native_row_bytes<Ops>(type, n) == 0) return false;
    if (!Ops::has_to_float(type)) return false;
    Ops::to_float(type, src, dst, n);
    return true;
}

// Fills `f` for a layer; false (with a reason) when the CPU native traits have no dot product for a type.
template <class Ops>
bool native_fmt(int gu_type, int d_type, std::int64_t n_embd, std::int64_t n_ff, typename Ops::Fmt& f, std::string& err,
                int up_type) {
    native_detail::init_once<Ops>();
    if (up_type < 0) up_type = gu_type;
    // The trellis types (type ids 144-146) are outside the traits' type table (ids below kTypeCount):
    // their geometry and activation format (Q8_0) are known here, and their rows run on the tq kernels.
    const bool tq_g = Ops::tq_supported(gu_type), tq_d = Ops::tq_supported(d_type);
    const bool has_u = !tq_g && Ops::has_dot(up_type);
    const bool has_g = !tq_g && Ops::has_dot(gu_type);
    const bool has_d = !tq_d && Ops::has_dot(d_type);
    if ((!tq_g && !has_g) || (!tq_d && !has_d)) {
        err = "native experts: CPU native traits have no dot product for type " + std::to_string(!tq_g && !has_g ? gu_type : d_type);
        return false;
    }
    const int vdt_g = tq_g ? kNxQ8_0 : Ops::dot_type(gu_type);
    const int vdt_d = tq_d ? kNxQ8_0 : Ops::dot_type(d_type);
    if (!Ops::has_from_float(vdt_g) || !Ops::has_from_float(vdt_d)) {
        err = "native experts: CPU native traits cannot quantize an activation for this layer";
        return false;
    }
    if (!tq_g && (!has_u || Ops::dot_type(up_type) != Ops::dot_type(gu_type))) {
        err = "native experts: gate and up of types that read different activations";
        return false;
    }
    if (tq_g && up_type != gu_type) {
        err = "native experts: a trellis gate with an up of another type";
        return false;
    }
    if ((tq_g ? n_embd % Ops::kTqBlock : (n_embd % Ops::blck_size(gu_type) || n_embd % Ops::blck_size(up_type))) ||
        (tq_d ? n_ff % Ops::kTqBlock : n_ff % Ops::blck_size(d_type)) || n_embd % Ops::blck_size(vdt_g) ||
        n_ff % Ops::blck_size(vdt_d)) {
        err = "native experts: expert geometry is not whole blocks";
        return false;
    }
    f.gu_type = gu_type;
    f.d_type = d_type;
    f.gu_act = vdt_g;
    f.d_act = vdt_d;
    f.n_embd = n_embd;
    f.n_ff = n_ff;
    f.up_type = up_type;
    f.gu_row = tq_g ? (std::size_t) (n_embd / Ops::kTqBlock) * Ops::tq_block_bytes(gu_type) : Ops::row_size(gu_type, n_embd);
    f.up_row = tq_g ? f.gu_row : Ops::row_size(up_type, n_embd);
    f.d_row = tq_d ? (std::size_t) (n_ff / Ops::kTqBlock) * Ops::tq_block_bytes(d_type) : Ops::row_size(d_type, n_ff);
    f.up_off = f.gu_row * (std::size_t) n_ff;
    f.down_off = f.up_off + f.up_row * (std::size_t) n_ff;
    f.bytes = f.down_off + f.d_row * (std::size_t) n_embd;
    f.act_bytes = gu_type == kNxQ2_0 ? sizeof(typename Ops::ActQ) : Ops::row_size(vdt_g, n_embd);
    if (gu_type == kNxQ2_0 && n_embd > Ops::kH) {
        err = "native experts: a Q2_0 layer wider than the ActQ";
        return false;
    }
    f.h_bytes = Ops::row_size(vdt_d, n_ff);
    if (f.act_bytes > kNativeActBytes || f.h_bytes > kNativeHBytes || n_ff > kNativeMaxFF) {
        err = "native experts: activation larger than the pool's buffers";
        return false;
    }
    return true;
}

// x (n_embd floats) -> the gate/up activation the layer's rows read, rotated first when the layer is Hadamard-folded.
template <class Ops>
void native_quant_act(const typename Ops::Fmt& f, const float* x, void* dst) {
    if (f.had_gu) {   // Hadamard-folded gate/up: quantize H (s * x), never x itself
        thread_local std::vector<float> tmp;
        tmp.assign(x, x + f.n_embd);
        Ops::hadamard_rotate(tmp.data(), (int) f.n_embd, f.had_block, f.gu_signs);
        x = tmp.data();
    }
    if (Ops::canon_layer(f)) {   // a Q2_0 gate/up's values in the order its rows decode their codes
        Ops::canon_quant(x, f.n_embd, 256, dst, f.gu_type == kNxQ2_0 ? 1 : 0);
        return;
    }
    // native_gu_rows reads a Q2_0 layer's ActQ, not the traits' dot_type
    if (f.gu_type == kNxQ2_0) { Ops::act_quant_any(x, (int) f.n_embd, *new (dst) typename Ops::ActQ); return; }
    if (native_detail::q8k_avx2<Ops>(f.gu_act)) { Ops::q8k_quant_avx2(x, dst, f.n_embd); return; }
    Ops::from_float(f.gu_act, x, dst, f.n_embd);
}

// h (n_ff floats) -> the down activation, rotated first when the layer is Hadamard-folded.
template <class Ops>
void native_quant_h(const typename Ops::Fmt& f, const float* h, void* dst) {
    if (f.had_d) {   // Hadamard-folded down: quantize H (s * h)
        thread_local std::vector<float> tmp;
        tmp.assign(h, h + f.n_ff);
        Ops::hadamard_rotate(tmp.data(), (int) f.n_ff, f.had_block, f.d_signs);
        h = tmp.data();
    }
    if (Ops::canon_layer(f)) {
        Ops::canon_quant(h, f.n_ff, 32, dst, f.d_type == kNxQ2_0 ? 1 : 2);
        return;
    }
    if (native_detail::q8k_avx2<Ops>(f.d_act)) { Ops::q8k_quant_avx2(h, dst, f.n_ff); return; }
    Ops::from_float(f.d_act, h, dst, f.n_ff);
}

// From how many tokens native_gu_rows gives this gate/up type to a multi-token kernel.  #152: a token's expert rows must
// round the same alone as in a group, or greedy output depends on how many drafts a verify window held.  So the multi-token
// kernels from ONE token on, on every CPU: native_gu_mt_min = 1 (the verify-window contract).  ARCHI_IQ_MT_MIN=N (A/B): from
// N tokens, and the K-quant rules before 2026-10-16.
template <class Ops>
int native_gu_mt_min(int) {
    static const int mt_min = native_detail::mt_min_env() ? (int) std::strtol(native_detail::mt_min_env(), nullptr, 10) : 1;
    return mt_min;
}

// ff[t][r] = silu(gate_r . a[t]) * (up_r . a[t]) for rows r in [r0, r1), `nt` tokens.
template <class Ops>
void native_gu_rows(const typename Ops::Fmt& f, const std::uint8_t* blob, const void* const* act, int nt, float* const* ff,
                    int r0, int r1) {
    using namespace native_detail;
    constexpr int MAXT = Ops::kMaxT;
    if (Ops::canon_layer(f)) { Ops::canon_gu_rows(f, blob, act, nt, ff, r0, r1); return; }
    if (f.gu_type == kNxQ2_0) {   // Q2_0: Strata's GGUF-layout kernels on the ActQ native_quant_act wrote
        using ActQ = typename Ops::ActQ;
        thread_local float ub[MAXT][kNativeMaxFF];
        float* up[MAXT] = {};
        const ActQ* qa[MAXT] = {};
        for (int t = 0; t < nt; ++t) {
            up[t] = ub[t];
            qa[t] = std::launder(static_cast<const ActQ*>(act[t]));
        }
        const int nbk = (int) (f.n_embd / 64);
        Ops::q2_rows_any(blob, f.gu_row, nbk, qa, nt, ff, r0, r1);
        Ops::q2_rows_any(blob + f.up_off, f.gu_row, nbk, qa, nt, up, r0, r1);
        for (int t = 0; t < nt; ++t)
            for (int r = r0; r < r1; ++r) ff[t][r] = (ff[t][r] / (1.f + std::exp(-ff[t][r]))) * up[t][r];
        return;
    }
    if (native_mixed_gu<Ops>(f)) {   // gate and up of different types: each part on its own, then the SwiGLU
        thread_local float ub[MAXT][kNativeMaxFF];
        float* up[MAXT] = {};
        for (int t = 0; t < nt; ++t) up[t] = ub[t];
        const int mt = native_gu_mt_min<Ops>(f.gu_type);
        part_rows<Ops>(f.gu_type, blob, f.gu_row, (int) f.n_embd, act, nt, ff, r0, r1, mt);
        part_rows<Ops>(f.up_type, blob + f.up_off, f.up_row, (int) f.n_embd, act, nt, up, r0, r1, mt);
        const float lim = Ops::expert_swiglu_limit();
        for (int t = 0; t < nt; ++t)
            for (int r = r0; r < r1; ++r) ff[t][r] = Ops::swiglu_host(ff[t][r], up[t][r], lim);
        return;
    }
    // the multi-token kernels decode the weights once for all tokens.  AVX-512 first, then the AVX-2 one.  ARCHI_NO_IQ512
    // drops an AVX-512 CPU to the AVX-2 kernel, ARCHI_NO_IQ256 drops the AVX-2 kernel; the CPU traits' single-token vec_dot is
    // reached only with both set.
    static const bool avx512 = Ops::cpu_avx512_ok() && archi::env::get("ARCHI_NO_IQ512") == nullptr;
    static const bool avx2 = archi::env::get("ARCHI_NO_IQ256") == nullptr;
    const int mt_min = native_gu_mt_min<Ops>(f.gu_type);   // #152
    // Unsloth UD-Q4_K_XL's Q4_K gate/up: bit-exact against the traits' per-token dot (any group size, no #152 rule).  Opt-in,
    // ARCHI_KQ256=1.
    static const bool kq = [] { const char* v = archi::env::get("ARCHI_KQ256"); return Ops::cpu_avx2_ok() && v != nullptr && std::atoi(v) != 0; }();
    if (kq && f.gu_type == kNxQ4_K && nt >= 2) {   // one token: the traits' own dot below (the same bits, less overhead)
        Ops::kq256_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
        return;
    }
    // The trellis types (TQ2_T / TQK6 / TQK7): Strata's own kernels, for every group size (no #152 rule needed).
    if (tq_rows_own<Ops>(f.gu_type)) {
        Ops::tq_gu_rows(Ops::tq_isa(), f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
        return;
    }
    // A format with only an AVX-2 kernel (IQ4_XS, #415) takes it on AVX-2 CPUs only: an AVX-512 CPU keeps the CPU traits' dot for it.
    static const bool cpu512 = Ops::cpu_avx512_ok();
    if (nt >= mt_min && (native_iq512_supported(f.gu_type) || (!cpu512 && native_iq256_supported(f.gu_type)))) {
        if (avx512 && native_iq512_supported(f.gu_type)) {
            Ops::iq512_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
            return;
        }
        if (avx2 && native_iq256_supported(f.gu_type)) {
            Ops::iq256_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
            return;
        }
    }
    if (nt >= kq_mt_min<Ops>(f.gu_type, mt_min) && kq_on<Ops>(f.gu_type)) {
        if (f.gu_type == kNxQ8_0) Ops::q80_256_gu_rows(blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
        else Ops::kq256_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
        return;
    }
    const auto dot = Ops::dot_fn(f.gu_type);
    const int n = (int) f.n_embd;
    const float lim = Ops::expert_swiglu_limit();
    for (int r = r0; r < r1; ++r) {
        const std::uint8_t* gr = blob + (std::size_t) r * f.gu_row;
        const std::uint8_t* ur = blob + f.up_off + (std::size_t) r * f.gu_row;
        for (int t = 0; t < nt; ++t) {
            float g = 0.f, u = 0.f;
            dot(n, &g, 0, gr, 0, act[t], 0, 1);
            dot(n, &u, 0, ur, 0, act[t], 0, 1);
            ff[t][r] = Ops::swiglu_host(g, u, lim);
        }
    }
}

// out[t][r] = down_r . hq[t] for rows r in [r0, r1).
template <class Ops>
void native_down_rows(const typename Ops::Fmt& f, const std::uint8_t* blob, const void* const* hq, int nt, float* const* out,
                      int r0, int r1) {
    using namespace native_detail;
    if (Ops::canon_layer(f)) { Ops::canon_down_rows(f, blob, hq, nt, out, r0, r1); return; }
    // IQ4_NL down rows: the AVX-2 multi-token kernel; ARCHI_NO_IQ4NL falls back to the CPU traits' dot.  From one token on, as the
    // gate/up rows (#152).
    static const bool iq4nl_mt = archi::env::get("ARCHI_NO_IQ4NL") == nullptr;
    const int mt_min = native_gu_mt_min<Ops>(f.gu_type);
    static const bool kq = [] { const char* v = archi::env::get("ARCHI_KQ256"); return v != nullptr && std::atoi(v) != 0; }();
    if (tq_rows_own<Ops>(f.d_type)) {   // the trellis types, as in native_gu_rows
        Ops::tq_rows(Ops::tq_isa(), f.d_type, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
        return;
    }
    if (Ops::cpu_avx2_ok() && kq && nt >= 2 && (f.d_type == kNxQ5_1 || f.d_type == kNxQ8_0)) {   // bit-exact, any group size
        Ops::kq256_rows(f.d_type, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
        return;
    }
    if (nt >= mt_min && f.d_type == kNxIQ4_NL && iq4nl_mt) {   // #152: the same rule as the gate/up rows
        Ops::iq4nl256_down_rows(blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
        return;
    }
    // the i-quant down rows by the gate/up rows' AVX-2 kernel on its Q8_K rows, on AVX-2 CPUs only (an AVX-512 CPU keeps
    // the CPU traits' dot for them)
    static const bool avx2 = archi::env::get("ARCHI_NO_IQ256") == nullptr;
    static const bool cpu512 = Ops::cpu_avx512_ok();
    if (nt >= mt_min && avx2 && !cpu512 && native_iq256_supported(f.d_type)) {
        Ops::iq256_rows(f.d_type, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
        return;
    }
    if (nt >= kq_mt_min<Ops>(f.d_type, mt_min) && kq_on<Ops>(f.d_type)) {   // the K-quant and Q8_0 down rows: the same rule
        if (f.d_type == kNxQ8_0) Ops::q80_256_rows(blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
        else Ops::kq256_rows(f.d_type, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
        return;
    }
    const auto dot = Ops::dot_fn(f.d_type);
    const int n = (int) f.n_ff;
    for (int r = r0; r < r1; ++r) {
        const std::uint8_t* dr = blob + f.down_off + (std::size_t) r * f.d_row;
        for (int t = 0; t < nt; ++t) {
            float s = 0.f;
            dot(n, &s, 0, dr, 0, hq[t], 0, 1);
            out[t][r] = s;
        }
    }
}

}  // namespace own::cpu
