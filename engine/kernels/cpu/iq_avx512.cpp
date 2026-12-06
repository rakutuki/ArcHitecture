// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/cpu/iq_avx512.hpp"
#include "archi/kernels/swiglu_clamp.hpp"

#include "kernels/cpu/iq_avx512_b70.hpp"

namespace archi::kernels::cpu {

void iq512_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    own::cpu::iq512_gu_rows(type, blob, gu_row, up_off, n, act, nt, ff, r0, r1, g_expert_swiglu_limit);
}

void iq512_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    own::cpu::iq512_rows(type, w, row_bytes, n, act, nt, out, r0, r1);
}

}
