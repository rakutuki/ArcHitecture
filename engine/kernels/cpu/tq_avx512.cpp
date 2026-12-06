// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/cpu/tq_cpu.hpp"

#include <cstdlib>

#include "kernels/cpu/tq_avx512_b70.hpp"

namespace archi::kernels::cpu::tq_detail {

void tq_rows_avx512(int kb, const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt,
                  float* const* out, int r0, int r1) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__) && defined(__FMA__)
    own::cpu::tq::avx512::rows(tq_state_table(), kb, w, row_bytes, n, a, nt, out, r0, r1);
#else
    (void) kb; (void) w; (void) row_bytes; (void) n; (void) a; (void) nt; (void) out; (void) r0; (void) r1;
    std::abort();
#endif
}

}
