// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/cpu/kq_avx2.hpp"

#include "kernels/cpu/kq_avx2_b70.hpp"

namespace archi::kernels::cpu {

void bf16_rows_dot_multi(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out) {
    own::cpu::bf16_rows_dot_multi(w, rows, cols, x, nt, out);
}

}
