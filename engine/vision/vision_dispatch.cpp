// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// engine/vision/vision_dispatch.cpp - ArcHitecture-H: CPUID/XCR0 based tier selection and the validated entry points.
// Compiled with x86-64-v3 only (no AVX-512 / AVX-VNNI instruction here).
#include "vision_dispatch.hpp"

#include <atomic>
#include <cstdlib>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif

namespace archi::vision {

namespace {

struct Cpu {
    bool avx2 = false;     // AVX2 + FMA + F16C + OS state
    bool avxvnni = false;  // CPUID 7.1 EAX[4] (and avx2)
    bool avx512 = false;   // F + BW + VL + VNNI + OS state (XCR0 0xE6)
};

void cpuid(unsigned leaf, unsigned sub, unsigned r[4]) {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int x[4];
    __cpuidex(x, (int)leaf, (int)sub);
    for (int i = 0; i < 4; ++i) r[i] = (unsigned)x[i];
#elif defined(__x86_64__) || defined(__i386__)
    __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#else
    (void)leaf; (void)sub;
    r[0] = r[1] = r[2] = r[3] = 0;
#endif
}

unsigned long long xcr0() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    return _xgetbv(0);
#elif defined(__x86_64__) || defined(__i386__)
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return ((unsigned long long)hi << 32) | lo;
#else
    return 0;
#endif
}

Cpu detect_cpu() {
    Cpu c;
    unsigned r[4] = {0, 0, 0, 0};
    cpuid(0, 0, r);
    const unsigned max_leaf = r[0];
    if (max_leaf < 7) return c;
    cpuid(1, 0, r);
    const unsigned ecx1 = r[2];
    const bool osxsave = (ecx1 >> 27) & 1u;
    if (!osxsave || !((ecx1 >> 12) & 1u) || !((ecx1 >> 28) & 1u) || !((ecx1 >> 29) & 1u)) return c;  // FMA, AVX, F16C
    const unsigned long long x = xcr0();
    if ((x & 0x6) != 0x6) return c;
    cpuid(7, 0, r);
    const unsigned ebx7 = r[1], ecx7 = r[2];
    if (!((ebx7 >> 5) & 1u)) return c;  // AVX2
    c.avx2 = true;
    {
        unsigned r1[4] = {0, 0, 0, 0};
        cpuid(7, 0, r1);
        const unsigned max_sub = r1[0];
        if (max_sub >= 1) {
            cpuid(7, 1, r1);
            c.avxvnni = ((r1[0] >> 4) & 1u) != 0;
        }
    }
    if ((x & 0xE6) == 0xE6 && ((ebx7 >> 16) & 1u) && ((ebx7 >> 30) & 1u) && ((ebx7 >> 31) & 1u) && ((ecx7 >> 11) & 1u))
        c.avx512 = true;
    return c;
}

const Cpu& cpu() {
    static const Cpu c = detect_cpu();
    return c;
}

bool env_one(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1';
}

bool built(VisionIsa isa) {
    switch (isa) {
    case VisionIsa::Avx2: return vision_isa_kernels_avx2() != nullptr;
    case VisionIsa::AvxVnni:
#if defined(ARCHI_VISION_HAVE_AVXVNNI)
        return vision_isa_kernels_avxvnni() != nullptr;
#else
        return false;
#endif
    case VisionIsa::Avx512: return vision_isa_kernels_avx512() != nullptr;
    }
    return false;
}

const VisionIsaKernels* kernels_of(VisionIsa isa) {
    switch (isa) {
    case VisionIsa::Avx2: return vision_isa_kernels_avx2();
    case VisionIsa::AvxVnni:
#if defined(ARCHI_VISION_HAVE_AVXVNNI)
        return vision_isa_kernels_avxvnni();
#else
        return nullptr;
#endif
    case VisionIsa::Avx512: return vision_isa_kernels_avx512();
    }
    return nullptr;
}

VisionIsa select_isa() {
    if (env_one("STRATA_FORCE_AVX2") || env_one("ARCHI_FORCE_AVX2")) return VisionIsa::Avx2;
    if (vision_isa_available(VisionIsa::Avx512)) return VisionIsa::Avx512;
    if (!env_one("STRATA_NO_AVXVNNI") && !env_one("ARCHI_NO_AVXVNNI") && vision_isa_available(VisionIsa::AvxVnni))
        return VisionIsa::AvxVnni;
    return VisionIsa::Avx2;
}

std::atomic<int> g_active{-1};

}  // namespace

bool vision_isa_available(VisionIsa isa) {
    if (!built(isa)) return false;
    switch (isa) {
    case VisionIsa::Avx2: return cpu().avx2;
    case VisionIsa::AvxVnni: return cpu().avx2 && cpu().avxvnni;
    case VisionIsa::Avx512: return cpu().avx512;
    }
    return false;
}

VisionIsa active_vision_isa() {
    int v = g_active.load(std::memory_order_acquire);
    if (v < 0) {
        v = (int)select_isa();
        g_active.store(v, std::memory_order_release);
    }
    return (VisionIsa)v;
}

const char* vision_isa_name(VisionIsa isa) {
    switch (isa) {
    case VisionIsa::Avx512: return "avx512";
    case VisionIsa::AvxVnni: return "avxvnni";
    case VisionIsa::Avx2: return "avx2";
    }
    return "avx2";
}

const char* active_vision_isa_name() { return vision_isa_name(active_vision_isa()); }

void vision_isa_reset_for_test() { g_active.store(-1, std::memory_order_release); }

bool linear_forward_isa(VisionIsa isa, ThreadPool& pool, const void* W, int type, int64_t in_dim, int64_t out_dim,
                        const float* X, int64_t n_tokens, const float* bias, float* Y) {
    if (!vision_isa_available(isa)) return false;
    return linear_forward_driver(kernels_of(isa)->linear, pool, W, type, in_dim, out_dim, X, n_tokens, bias, Y);
}

bool mhsa_full_forward_isa(VisionIsa isa, ThreadPool& pool, const float* qkv, int64_t n_pos, int n_head, int d_head,
                           const VisionRopeCache* rope, float* attn_out, std::vector<float>& scratch) {
    if (!vision_isa_available(isa)) return false;
    const VisionIsaKernels* k = kernels_of(isa);
    return mhsa_full_forward_driver(k->mhsa_scratch, k->mhsa, pool, qkv, n_pos, n_head, d_head, rope, attn_out, scratch);
}

bool linear_forward_dispatch(ThreadPool& pool, const void* W, int type, int64_t in_dim, int64_t out_dim, const float* X,
                             int64_t n_tokens, const float* bias, float* Y) {
    return linear_forward_isa(active_vision_isa(), pool, W, type, in_dim, out_dim, X, n_tokens, bias, Y);
}

bool mhsa_full_forward_dispatch(ThreadPool& pool, const float* qkv, int64_t n_pos, int n_head, int d_head,
                                const VisionRopeCache* rope, float* attn_out, std::vector<float>& scratch) {
    return mhsa_full_forward_isa(active_vision_isa(), pool, qkv, n_pos, n_head, d_head, rope, attn_out, scratch);
}

#define ARCHI_VISION_ISA_WRAPPERS(Name, Isa)                                                                            \
    bool linear_forward_##Name(ThreadPool& pool, const void* W, int type, int64_t in_dim, int64_t out_dim,              \
                               const float* X, int64_t n_tokens, const float* bias, float* Y) {                         \
        return linear_forward_isa(Isa, pool, W, type, in_dim, out_dim, X, n_tokens, bias, Y);                           \
    }                                                                                                                   \
    bool mhsa_full_forward_##Name(ThreadPool& pool, const float* qkv, int64_t n_pos, int n_head, int d_head,            \
                                  const VisionRopeCache* rope, float* attn_out, std::vector<float>& scratch) {          \
        return mhsa_full_forward_isa(Isa, pool, qkv, n_pos, n_head, d_head, rope, attn_out, scratch);                   \
    }
ARCHI_VISION_ISA_WRAPPERS(avx2, VisionIsa::Avx2)
ARCHI_VISION_ISA_WRAPPERS(avxvnni, VisionIsa::AvxVnni)
ARCHI_VISION_ISA_WRAPPERS(avx512, VisionIsa::Avx512)
#undef ARCHI_VISION_ISA_WRAPPERS

#if !defined(ARCHI_VISION_HAVE_AVXVNNI)
const VisionIsaKernels* vision_isa_kernels_avxvnni() { return nullptr; }
#endif

}  // namespace archi::vision
