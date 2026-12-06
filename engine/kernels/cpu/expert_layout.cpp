// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/cpu/expert_layout.hpp"
#include "archi/kernels/cpu/hadamard.hpp"
#include "weights/expert_layout_b70.hpp"

#include <atomic>

namespace archi::kernels::cpu {
namespace {
namespace xl = archi_own::expert_layout_b70;
ExpertLayout g_layout;
std::atomic<bool> g_oracle_q8_0{false};

#if defined(STRATA_HAVE_AVXVNNI)
constexpr bool kBuildAvxVnni = true;
#else
constexpr bool kBuildAvxVnni = false;
#endif
#if defined(STRATA_NATIVE_EXPERTS)
constexpr bool kNativeExperts = true;
#else
constexpr bool kNativeExperts = false;
#endif

struct KernelOps {
    ARCHI_FWD_STATIC(avx512_ok, cpu_avx512_ok)
    ARCHI_FWD_STATIC(q2_rows_avx512, q2_0_gguf_rows_multi) ARCHI_FWD_STATIC(q2_rows_avx2, q2_0_gguf_rows_multi_avx2)
    ARCHI_FWD_STATIC(act_quant_avx512, act_quant_q8_1) ARCHI_FWD_STATIC(act_quant_avx2, act_quant_q8_1_avx2)
};

struct LayoutOps : xl::HadamardAccess<LayoutOps> {
    ARCHI_FWD_STATIC(spec, hadamard_spec) ARCHI_FWD_STATIC(signs, hadamard_signs)
    static bool native_fmt(int gt, int dt, int64_t h, int64_t ff, NativeFmt& f, std::string& err) {
        return archi::kernels::cpu::native_fmt(gt, dt, h, ff, f, err, -1);
    }
    static bool hadamard_install(bool have, const std::string& path, int64_t n_layers, std::string& err) {
        return xl::hadamard_install<HadamardSpec>(have, path, n_layers, err,
            [](auto&&... a) { return hadamard_parse(static_cast<decltype(a)&&>(a)...); },
            [](auto&& h) { hadamard_set(static_cast<decltype(h)&&>(h)); });
    }
};
}

const ExpertLayout& expert_layout() { return g_layout; }
void expert_layout_set(const ExpertLayout& layout) { g_layout = layout; }
bool cpu_avx512_ok() { return xl::avx512_ok(); }
bool cpu_avx2_ok() { return xl::avx2_ok(); }
bool cpu_avxvnni_ok() { return xl::avxvnni_ok(kBuildAvxVnni); }
int iq256_gather_setting() { return xl::iq256_gather_setting(); }
bool cpu_gather_fast() { return xl::gather_fast(cpu_avxvnni_ok()); }
bool cpu_gather_fast_here() { return xl::gather_fast_here(cpu_gather_fast()); }
std::string cpu_name() { return xl::cpu_name(); }
void expert_set_oracle_q8_0(bool enabled) { g_oracle_q8_0.store(enabled, std::memory_order_relaxed); }
bool expert_oracle_q8_0_enabled() { return g_oracle_q8_0.load(std::memory_order_relaxed); }

const char* CpuFeatures::reason() const { return xl::features_reason_static(*this); }
CpuFeatures cpu_features() { return xl::features_from_cpuid<CpuFeatures>(); }
void cpu_require_expert_support() { xl::require_expert_support<CpuFeatures>(); }

void q2_rows_any(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt, float* const* out,
                 int r0, int r1) { xl::q2_rows_any<KernelOps>(w, row_bytes, nblocks, a, nt, out, r0, r1); }
void act_quant_any(const float* x, int n, ActQ& a) { xl::act_quant_any<KernelOps>(x, n, a); }

bool expert_layout_load(const std::string& pack_dir, int64_t n_layers, int64_t n_expert, std::string& err) {
    return xl::load_native_layout<ExpertLayout, NativeFmt, LayoutOps>(pack_dir, n_layers, n_expert, H, FF, (uint64_t) BLOB, kNativeExperts, g_layout, err);
}

}
