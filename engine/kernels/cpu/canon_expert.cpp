// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/cpu/canon_expert.hpp"

#include "archi/kernels/cpu/expert_layout.hpp"
#include "archi/kernels/cpu/iq_avx2.hpp"

#include "kernels/cpu/canon_expert_b70.hpp"

namespace archi::kernels::cpu {
namespace {

namespace ce = own::cpu::canon_expert;
static_assert(static_cast<int>(CanonOrder::plain) == static_cast<int>(ce::Order::plain) &&
                  static_cast<int>(CanonOrder::q2_planes) == static_cast<int>(ce::Order::q2_planes) &&
                  static_cast<int>(CanonOrder::iq4nl_calls) == static_cast<int>(ce::Order::iq4nl_calls),
              "CanonOrder and ce::Order enumerators");

const ce::Ops& ops() {
    static const ce::Ops o{&iq256_canon_rows, &iq_prefetch_bytes, &cpu_avxvnni_ok, kNativeActBytes, kNativeHBytes};
    return o;
}

}

bool canon_layer(const NativeFmt& f) { return ce::canon_layer(f, ops()); }

void canon_quant(const float* x, int64_t n, int group, void* dst, CanonOrder order) {
    ce::canon_quant(x, n, group, dst, static_cast<ce::Order>(order));
}

void canon_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff, int r0,
                   int r1) {
    ce::canon_gu_rows(f, blob, act, nt, ff, r0, r1, ops());
}

void canon_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out, int r0,
                     int r1) {
    ce::canon_down_rows(f, blob, hq, nt, out, r0, r1, ops());
}

}
