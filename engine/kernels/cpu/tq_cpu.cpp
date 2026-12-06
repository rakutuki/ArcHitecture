// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/cpu/tq_cpu.hpp"
#include "archi/kernels/cpu/expert_layout.hpp"

#include "kernels/cpu/tq_cpu_b70.hpp"

namespace archi::kernels::cpu {
namespace {
namespace tq = own::cpu::tq;
static_assert(kTqMaxTokens == tq::kMaxTokens && kTqMaxN == tq::kMaxN && (int) TqIsa::avx512 == (int) tq::Isa::avx512 &&
                  (int) TqIsa::avx2 == (int) tq::Isa::avx2 && (int) TqIsa::scalar == (int) tq::Isa::scalar, "own::cpu::tq limits");
const tq::Probe& probe() { static const tq::Probe p{&cpu_avx2_ok, &cpu_avx512_ok}; return p; }
const tq::Ops<tq_detail::TqAct>& ops() {
#if defined(OWN_TQ_X86)
    static const tq::Ops<tq_detail::TqAct> o{probe(), &tq_detail::tq_rows_avx2, &tq_detail::tq_rows_avx512};
#else
    static const tq::Ops<tq_detail::TqAct> o{probe(), nullptr, nullptr};
#endif
    return o;
}
tq::Isa to(TqIsa i) { return static_cast<tq::Isa>(i); }
}

const int16_t* tq_state_table() { return tq::state_table(); }
bool tq_supported(int t) noexcept { return tq::supported(t); }
int tq_kbits(int t) noexcept { return tq::kbits(t); }
bool tq_isa_ok(TqIsa isa) { return tq::isa_ok(to(isa), probe()); }
TqIsa tq_isa() { return static_cast<TqIsa>(tq::best_isa(probe())); }
bool tq_kernels_enabled() { return tq::kernels_enabled(); }
const char* tq_isa_name(TqIsa isa) { return tq::isa_name(to(isa)); }

void tq_detail::unpack_act(const void* q8_0, int n, TqAct& a) { tq::unpack_act(q8_0, n, a); }
void tq_detail::tq_rows_scalar(int kb, const uint8_t* w, size_t rb, int n, const TqAct* const* a, int nt, float* const* out,
                               int r0, int r1) {
    tq::rows_scalar(kb, w, rb, n, a, nt, out, r0, r1);
}

void tq_rows(TqIsa isa, int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
             float* const* out, int r0, int r1) {
    tq::rows(ops(), to(isa), ggml_type, w, row_bytes, n, act, nt, out, r0, r1);
}

void tq_gu_rows(TqIsa isa, int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                const void* const* act, int nt, float* const* ff, int r0, int r1) {
    tq::gu_rows(ops(), to(isa), ggml_type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
}

}
