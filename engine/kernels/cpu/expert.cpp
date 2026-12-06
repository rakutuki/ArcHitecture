// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/cpu/expert.hpp"

#include "kernels/cpu/q2_expert_b70.hpp"

namespace archi::kernels::cpu {

void act_quant_q8_1(const float* x, int n, ActQ& a) { own::cpu::act_quant_q8_1(x, n, a, expert_oracle_q8_0_enabled()); }
void s2_expert_vnni(const uint8_t* blob, const float* x, float* out, ExpertScratch& ws) {
    own::cpu::s2_expert_vnni(blob, x, out, ws, expert_oracle_q8_0_enabled());
}
void s2_expert_vnni_q(const uint8_t* blob, const ActQ& a1, float* out, ExpertScratch& ws) {
    own::cpu::s2_expert_vnni_q(blob, a1, out, ws, expert_oracle_q8_0_enabled());
}
void s2_expert_gu_rows(const uint8_t* blob, const ActQ& a1, float* ff, int r0, int r1) {
    own::cpu::s2_expert_gu_rows(blob, a1, ff, r0, r1);
}
void s2_expert_down_rows(const uint8_t* blob, const ActQ& a2, float* out, int r0, int r1) {
    own::cpu::s2_expert_down_rows(blob, a2, out, r0, r1);
}
void s2_expert_gu_rows_multi(const uint8_t* blob, const ActQ* const* a1, int n_tokens, float* const* ff, int r0,
                             int r1) {
    own::cpu::s2_expert_gu_rows_multi(blob, a1, n_tokens, ff, r0, r1);
}
void s2_expert_down_rows_multi(const uint8_t* blob, const ActQ* const* a2, int n_tokens, float* const* out, int r0,
                               int r1) {
    own::cpu::s2_expert_down_rows_multi(blob, a2, n_tokens, out, r0, r1);
}
void q2_0_gguf_rows_multi(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt,
                          float* const* out, int r0, int r1) {
    own::cpu::q2_0_gguf_rows_multi(w, row_bytes, nblocks, a, nt, out, r0, r1);
}
void s2_expert_vnni_multi(const uint8_t* blob, const ActQ* const* a1, int n_tokens, float* const* out,
                          ExpertScratchMulti& ws) {
    own::cpu::s2_expert_vnni_multi(blob, a1, n_tokens, out, ws, expert_oracle_q8_0_enabled(), MAXT);
}
void s2_expert_scalar(const uint8_t* blob, const float* x, float* out, bool quant_acts) {
    own::cpu::s2_expert_scalar<ActQ>(blob, x, out, quant_acts, expert_oracle_q8_0_enabled());
}

}
