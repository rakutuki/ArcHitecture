// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
// Q4 derivative of own/runtime/verify_m20_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// own/runtime/verify_m20_b70.hpp - ArcHitecture Phase 20 Batch 1A: umbrella + glue for src/core/verify.cpp.
// Pure MIT, zero strata/.  Collects the own/ + std includes of the verifier adapter and the type-independent glue:
//   ARCHI_ENV_CACHED / ARCHI_ENV_CACHED_REF   one-shot cached env-var parser accessors
//   OwnerOpsT<Base, Owner>                    "ops that carry the owning object" base of the local Ops structs
//   ARCHI_VWO_T / _C / _F / _FS               type / constant / forwarder / namespaced-forwarder member macros
#pragma once

#include "b70_startup_policy.hpp"
#include "../../runtime/env_b70.hpp"
#include "../../runtime/ctrl_glue_m20_b70.hpp"
#include "../../runtime/generate_m17_b70.hpp"
#include "../../runtime/verify_m19_b70.hpp"
#include "verify_window_driver_b70.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace archi_own::verify_m20_b70 {

namespace cg = archi_own::ctrl_glue_m20_b70;

// Ops base that remembers the object whose private state the (function-local) derived Ops reaches into.
template <class Base, class Owner>
struct OwnerOpsT : Base {
    Owner* s;
    explicit OwnerOpsT(Owner* v) : s(v) {}
};

} // namespace archi_own::verify_m20_b70

// `fn()` returns `parser(getenv(name))`, parsed once.
#define ARCHI_ENV_CACHED(ret, fn, parser, name) \
    ret fn() { static const ret v = parser(archi::env::get(name)); return v; }
// Same, returning a const reference to the cached value.
#define ARCHI_ENV_CACHED_REF(ret, fn, parser, name) \
    const ret& fn() { static const auto v = parser(archi::env::get(name)); return v; }

// Member-definition macros of the window-driver Ops (vwo::Ops): type alias, constant, forwarder, ns-forwarder.
#define ARCHI_VWO_T(n, e) using t_##n = e;
#define ARCHI_VWO_C(n, e) static constexpr auto c_##n = e;
#define ARCHI_VWO_F(n, e) static constexpr auto f_##n = [](auto&&... a) -> decltype(auto) { return e(std::forward<decltype(a)>(a)...); };
#define ARCHI_VWO_FS(p, n, x) ARCHI_VWO_F(p##x, n::x)
