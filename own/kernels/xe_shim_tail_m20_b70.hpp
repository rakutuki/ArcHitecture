// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/xe_shim_tail_m20_b70.hpp - ArcHitecture Phase 20 Track 2B: the queue lookup and the "wait unless a stream was given" step
// that the thin Xe shims repeated, over a runtime type R the shim names (R::get().stream(s), R::get().wait(e, what)), so this header
// stays free of any engine header.  Pure MIT, header only, host side only (no kernel code).
#pragma once

#include <sycl/sycl.hpp>

#include <optional>

namespace own::xe_orch::tail {

template <class R>
struct Rt {
    static sycl::queue& q(void* s) { return R::get().stream(s); }
    static void sync(void* s, const sycl::event& e, const char* what) { if (!s) R::get().wait(e, what); }
    static void sync(void* s, const std::optional<sycl::event>& e, const char* what) { if (e && !s) R::get().wait(*e, what); }
    static void finish(void* s, sycl::queue& q) { if (!s) R::get().finish(q); }   // Phase 20 round 2: finish the queue unless a stream was given
};

}  // namespace own::xe_orch::tail
