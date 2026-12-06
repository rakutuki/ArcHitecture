// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/cpu/iq_avx2.hpp"
#include "archi/kernels/cpu/expert_layout.hpp"
#include "archi/kernels/swiglu_clamp.hpp"
#include "kernels/cpu/iq_avx2_b70.hpp"

namespace archi::kernels::cpu {
namespace {
constexpr own::cpu::Iq256Host kHost{&cpu_avxvnni_ok, &iq256_gather_setting, &cpu_gather_fast_here};
}
void q8k_quant_avx2(const float* x, void* y, int64_t n) { own::cpu::q8k_quant_avx2(x, y, n); }
int iq256_variant() noexcept { return own::cpu::iq256_variant(kHost); }
int iq_prefetch_bytes() noexcept { return own::cpu::iq_prefetch_bytes(); }
int iq256_variants() noexcept { return own::cpu::iq256_variants(kHost); }
void iq256_gu_rows_v(int variant, int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                     const void* const* act, int nt, float* const* ff, int r0, int r1) {
    own::cpu::iq256_gu_rows_v(variant, type, blob, gu_row, up_off, n, act, nt, ff, r0, r1, &expert_swiglu_limit);
}
void iq256_rows_v(int variant, int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                  float* const* out, int r0, int r1) {
    own::cpu::iq256_rows_v(variant, type, w, row_bytes, n, act, nt, out, r0, r1);
}
void iq256_canon_rows(int type, const uint8_t* w, size_t row_bytes, int n, const int8_t* const* xq,
                      const float* const* xd, int nt, float* const* out, int r0, int r1) {
    own::cpu::iq256_canon_rows(kHost, type, w, row_bytes, n, xq, xd, nt, out, r0, r1);
}
void iq256_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    own::cpu::iq256_gu_rows(kHost, type, blob, gu_row, up_off, n, act, nt, ff, r0, r1, &expert_swiglu_limit);
}
void iq256_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    own::cpu::iq256_rows(kHost, type, w, row_bytes, n, act, nt, out, r0, r1);
}
void iq4nl256_down_rows_v(int variant, const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt,
                          float* const* out, int r0, int r1) {
    own::cpu::iq4nl256_down_rows_v(variant, w, row_bytes, n, hq, nt, out, r0, r1);
}
void iq4nl256_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt, float* const* out,
                        int r0, int r1) {
    own::cpu::iq4nl256_down_rows(kHost, w, row_bytes, n, hq, nt, out, r0, r1);
}
void kq256_gu_rows_v(int variant, int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                     const void* const* act, int nt, float* const* ff, int r0, int r1) {
    own::cpu::kq256_gu_rows_v(variant, type, blob, gu_row, up_off, n, act, nt, ff, r0, r1, &expert_swiglu_limit);
}
void kq256_rows_v(int variant, int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                  float* const* out, int r0, int r1) {
    own::cpu::kq256_rows_v(variant, type, w, row_bytes, n, act, nt, out, r0, r1);
}
void kq256_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    own::cpu::kq256_gu_rows(kHost, type, blob, gu_row, up_off, n, act, nt, ff, r0, r1, &expert_swiglu_limit);
}
void kq256_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    own::cpu::kq256_rows(kHost, type, w, row_bytes, n, act, nt, out, r0, r1);
}
void q80_256_gu_rows_v(int variant, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                       int nt, float* const* ff, int r0, int r1) {
    own::cpu::q80_256_gu_rows_v(variant, blob, gu_row, up_off, n, act, nt, ff, r0, r1, &expert_swiglu_limit);
}
void q80_256_rows_v(int variant, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                    float* const* out, int r0, int r1) {
    own::cpu::q80_256_rows_v(variant, w, row_bytes, n, act, nt, out, r0, r1);
}
void q80_256_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                     float* const* ff, int r0, int r1) {
    own::cpu::q80_256_gu_rows(kHost, blob, gu_row, up_off, n, act, nt, ff, r0, r1, &expert_swiglu_limit);
}
void q80_256_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                  int r0, int r1) {
    own::cpu::q80_256_rows(kHost, w, row_bytes, n, act, nt, out, r0, r1);
}

}
