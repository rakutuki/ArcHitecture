// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/runtime/ops_fwd_b70.hpp - ArcHitecture Phase 20 (Track 2A): one-line forwarding members for the thin "Ops" structs the CPU
// shims hand to own/ templates (header only, free of any engine header).
#pragma once

#ifndef ARCHI_FWD_FN
/// A const member `name(...)` that forwards its arguments to the (qualified) function `target`.
#define ARCHI_FWD_FN(name, target) \
    template <class... A> decltype(auto) name(A&&... a) const { return target(static_cast<A&&>(a)...); }
/// The same as a static member (for Ops structs that are used as types, e.g. `Ops::name(...)`).
#define ARCHI_FWD_STATIC(name, target) \
    template <class... A> static decltype(auto) name(A&&... a) { return target(static_cast<A&&>(a)...); }
#endif
