// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include <sycl/sycl.hpp>

#include "archi/core/runtime.hpp"
#include "archi/kernels/iq_kernels.hpp"
#include "archi/kernels/swiglu_clamp.hpp"

#include "kernels/expert_own_b70.hpp"

namespace archi::kernels {
namespace archi_ex {
namespace eg = own::expert_glue;

int own_mode() { static const int env = eg::env_mode_default1("STRATA_EXPERT_OWN"); return env; }
int down_own_mode() { static const int env = eg::env_mode_default1("STRATA_EXPERT_OWN_DOWN"); return env; }
int down_own_variant(int v) { return eg::down_variant(v, -1); }
sycl::queue* prof_queue() { return nullptr; }
bool force_default() { return false; }
void prof_note(const sycl::event&, const sycl::event&) {}

bool gu_own(sycl::queue& q, const NativeExpertLayout& L, size_t cap_groups, const unsigned long long* grp_ptr,
            const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok, const void* x_q81, void* h_q81,
            sycl::event& ev, float* gate_dbg, float* up_dbg) {
    return eg::gate_up(q, L, cap_groups, grp_ptr, grp_start, n_groups, ent_tok, x_q81, h_q81, ev, gate_dbg, up_dbg, 0,
                       expert_swiglu_limit());
}

bool down_own(sycl::queue& q, const NativeExpertLayout& L, size_t cap_groups, const unsigned long long* grp_ptr,
              const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const void* h_q81, float* out,
              sycl::event& ev) {
    return eg::down(q, L, cap_groups, grp_ptr, grp_start, n_groups, ent_dst, h_q81, out, ev, down_own_variant(-1));
}
}

int native_expert_own_parts(const NativeExpertLayout& L) { return archi_ex::eg::own_parts(L); }

bool iq_dequant_expert_f16_own(int t, const void* gate, const void* up, int64_t n_ff, int64_t n_embd, uint16_t* gu_dst, int dt,
                               const void* down, uint16_t* d_dst, void* stream, int variant) {
    return archi_ex::eg::dequant_expert_f16_lazy([&]() -> sycl::queue& { return core::Runtime::get().stream(stream); }, t, gate, up,
                                                 n_ff, n_embd, gu_dst, dt, down, d_dst, variant);
}

bool iq_dequant_experts_f16_group_own(int gu_type, int d_type, int n, const void* const* blobs, int64_t up_off, int64_t down_off,
                                      int64_t n_ff, int64_t n_embd, uint16_t* gu_dst, uint16_t* d_dst, void* stream, int variant) {
    return archi_ex::eg::dequant_experts_f16_group_lazy([&]() -> sycl::queue& { return core::Runtime::get().stream(stream); },
                                                        gu_type, d_type, n, blobs, up_off, down_off, n_ff, n_embd, gu_dst, d_dst,
                                                        variant);
}

}
