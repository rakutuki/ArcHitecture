// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/cpu/canon_expert.hpp"
#include "archi/kernels/cpu/native_expert.hpp"
#include "archi/kernels/cpu/expert.hpp"
#include "archi/kernels/cpu/iq_avx512.hpp"
#include "archi/kernels/cpu/iq_avx2.hpp"
#include "archi/kernels/cpu/expert_layout.hpp"
#include "archi/kernels/swiglu_clamp.hpp"
#include "archi/kernels/cpu/hadamard.hpp"
#include "archi/kernels/cpu/tq_cpu.hpp"
#include "kernels/cpu/native_expert_b70.hpp"
#include "kernels/cpu/gguf_cpu_traits_b70.hpp"

#include <utility>

namespace archi::kernels::cpu {
namespace {
namespace nx = own::cpu;
namespace tr = own::cpu::traits;
static_assert(nx::kNxQ5_1 == tr::ty::Q5_1 && nx::kNxQ8_0 == tr::ty::Q8_0 && nx::kNxQ2_K == tr::ty::Q2_K &&
              nx::kNxQ3_K == tr::ty::Q3_K && nx::kNxQ4_K == tr::ty::Q4_K && nx::kNxQ8_K == tr::ty::Q8_K &&
              nx::kNxIQ4_NL == tr::ty::IQ4_NL && nx::kNxQ2_0 == tr::ty::Q2_0, "own/ routing names the GGUF type numbers");
static_assert(nx::kNativeActBytes == kNativeActBytes && nx::kNativeHBytes == kNativeHBytes && nx::kNativeMaxFF == kNativeMaxFF,
              "own/ routing and the header agree on the pool's buffer limits");
static_assert(sizeof(ActQ) <= sizeof(NativeAct) && alignof(ActQ) <= alignof(NativeAct),
              "a Q2_0 layer's ActQ is kept in a NativeAct");

#define NX_FORWARD(name) template <class... A> static void name(A&&... a) { archi::kernels::cpu::name(std::forward<A>(a)...); }
#define NX_FORWARDED(X) X(canon_gu_rows) X(canon_down_rows) X(q2_rows_any) X(iq512_gu_rows) X(iq256_gu_rows) X(iq256_rows) \
    X(kq256_rows) X(kq256_gu_rows) X(q80_256_rows) X(q80_256_gu_rows) X(iq4nl256_down_rows) X(tq_gu_rows) X(tq_rows)

struct NativeOps {
    using Fmt = NativeFmt;
    using ActQ = archi::kernels::cpu::ActQ;
    using DotFn = tr::DotFn;
    static constexpr int kH = archi::kernels::cpu::H, kMaxT = archi::kernels::cpu::MAXT;
    static constexpr int kTqBlock = archi::kernels::cpu::kTqBlock;

    static void cpu_init() { tr::cpu_init(); }
    static int type_count() { return tr::kTypeCount; }
    static int blck_size(int t) { return tr::blck_size(t); }
    static size_t row_size(int t, int64_t n) { return tr::row_size(t, n); }
    static bool has_dot(int t) { return tr::has_dot(t); }
    static int dot_type(int t) { return tr::dot_type(t); }
    static DotFn dot_fn(int t) { return tr::dot_fn(t); }
    static bool has_from_float(int t) { return tr::has_from_float(t); }
    static void from_float(int t, const float* x, void* dst, int64_t n) { tr::from_float(t, x, dst, n); }
    static bool has_to_float(int t) { return tr::has_to_float(t); }
    static void to_float(int t, const void* s, float* d, int64_t n) { tr::to_float(t, s, d, n); }

    static bool cpu_avx2_ok() { return archi::kernels::cpu::cpu_avx2_ok(); }
    static bool cpu_avx512_ok() { return archi::kernels::cpu::cpu_avx512_ok(); }
    static bool cpu_avxvnni_ok() { return archi::kernels::cpu::cpu_avxvnni_ok(); }
    static float expert_swiglu_limit() { return archi::kernels::expert_swiglu_limit(); }
    static float swiglu_host(float g, float u, float lim) { return archi::kernels::swiglu_host(g, u, lim); }
    static void hadamard_rotate(float* x, int n, int block, const float* s) { archi::kernels::cpu::hadamard_rotate(x, n, block, s); }
    static bool canon_layer(const NativeFmt& f) { return archi::kernels::cpu::canon_layer(f); }
    static void canon_quant(const float* x, int64_t n, int group, void* dst, int order) {
        archi::kernels::cpu::canon_quant(x, n, group, dst,
            order == 1 ? CanonOrder::q2_planes : order == 2 ? CanonOrder::iq4nl_calls : CanonOrder::plain);
    }
    static void act_quant_any(const float* x, int n, ActQ& a) { archi::kernels::cpu::act_quant_any(x, n, a); }
    static void q8k_quant_avx2(const float* x, void* y, int64_t n) { archi::kernels::cpu::q8k_quant_avx2(x, y, n); }
    NX_FORWARDED(NX_FORWARD)
    static bool tq_supported(int t) { return archi::kernels::cpu::tq_supported(t); }
    static bool tq_kernels_enabled() { return archi::kernels::cpu::tq_kernels_enabled(); }
    static size_t tq_block_bytes(int t) { return archi::kernels::cpu::tq_block_bytes(t); }
    static TqIsa tq_isa() { return archi::kernels::cpu::tq_isa(); }
};
#undef NX_FORWARDED
#undef NX_FORWARD
}

bool iq512_supported(int type) noexcept { return nx::native_iq512_supported(type); }
bool iq256_supported(int type) noexcept { return nx::native_iq256_supported(type); }
bool kq256_supported(int type) noexcept { return nx::native_kq256_supported(type); }

size_t native_row_bytes(int type, int64_t n) { return nx::native_row_bytes<NativeOps>(type, n); }
bool native_row_to_float(int type, const void* src, float* dst, int64_t n) { return nx::native_row_to_float<NativeOps>(type, src, dst, n); }
bool native_fmt(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err, int up_type) {
    return nx::native_fmt<NativeOps>(gu_type, d_type, n_embd, n_ff, f, err, up_type);
}
void native_quant_act(const NativeFmt& f, const float* x, void* dst) { nx::native_quant_act<NativeOps>(f, x, dst); }
void native_quant_h(const NativeFmt& f, const float* h, void* dst) { nx::native_quant_h<NativeOps>(f, h, dst); }
int native_gu_mt_min(int gu_type) { return nx::native_gu_mt_min<NativeOps>(gu_type); }
void native_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff, int r0, int r1) {
    nx::native_gu_rows<NativeOps>(f, blob, act, nt, ff, r0, r1);
}
void native_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out, int r0, int r1) {
    nx::native_down_rows<NativeOps>(f, blob, hq, nt, out, r0, r1);
}

}
