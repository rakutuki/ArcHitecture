// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/cpu/expert.hpp"
#include "archi/kernels/cpu/expert_layout.hpp"

#include "kernels/cpu/q2_avx2_b70.hpp"

namespace archi::kernels::cpu {

bool q2_bitplane_enabled() { return own::cpu::q2_bitplane_enabled(); }

void q2_0_gguf_rows_multi_avx2_v(bool vnni_rows, const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a,
                                 int nt, float* const* out, int r0, int r1) {
    own::cpu::q2_0_gguf_rows_multi_avx2_v(vnni_rows, w, row_bytes, nblocks, a, nt, out, r0, r1);
}

void q2_0_gguf_rows_multi_avx2_legacy(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt,
                                      float* const* out, int r0, int r1) {
    own::cpu::q2_0_gguf_rows_multi_avx2_legacy(cpu_avxvnni_ok(), w, row_bytes, nblocks, a, nt, out, r0, r1);
}

void q2_0_gguf_rows_multi_avx2(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt,
                               float* const* out, int r0, int r1) {
    own::cpu::q2_0_gguf_rows_multi_avx2(cpu_avxvnni_ok(), w, row_bytes, nblocks, a, nt, out, r0, r1);
}

void act_quant_q8_1_avx2(const float* x, int n, ActQ& a) { own::cpu::act_quant_q8_1_avx2(x, n, a); }

}
