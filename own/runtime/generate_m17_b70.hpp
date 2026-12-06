// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/runtime/generate_m17_b70.hpp - ArcHitecture Phase 17 Wave 2 (Track H1): the forwarding-glue macros of the
// `generate` driver (src/program/generate.cpp) and of the verifier's window-driver bridge (src/core/verify.cpp),
// as one pure-preprocessor MIT header (zero strata/, zero SYCL).  Rest of the host helpers: generate_ext_b70.hpp.
//
//   ARCHI_FWD(name, target)             static forwarder `name(...)` -> `target(...)`
//   ARCHI_FWD_AS(pfx, ns, x)            ARCHI_FWD(pfx##x, ns::x)
//   ARCHI_FE_EACH(M, p, n, a, b, ...)   M(p, n, a) M(p, n, b) ...   (1..12 names)
//   ARCHI_FWD_EACH(pfx, ns, a, b, ...)  one ARCHI_FWD_AS per name
#pragma once

#include <utility>

#define ARCHI_FWD(name, target) template <class... A> static decltype(auto) name(A&&... a) { return target(std::forward<A>(a)...); }
#define ARCHI_FWD_AS(pfx, ns, x) ARCHI_FWD(pfx##x, ns::x)

#define ARCHI_FE_1(M, p, n, x) M(p, n, x)
#define ARCHI_FE_2(M, p, n, x, ...) M(p, n, x) ARCHI_FE_1(M, p, n, __VA_ARGS__)
#define ARCHI_FE_3(M, p, n, x, ...) M(p, n, x) ARCHI_FE_2(M, p, n, __VA_ARGS__)
#define ARCHI_FE_4(M, p, n, x, ...) M(p, n, x) ARCHI_FE_3(M, p, n, __VA_ARGS__)
#define ARCHI_FE_5(M, p, n, x, ...) M(p, n, x) ARCHI_FE_4(M, p, n, __VA_ARGS__)
#define ARCHI_FE_6(M, p, n, x, ...) M(p, n, x) ARCHI_FE_5(M, p, n, __VA_ARGS__)
#define ARCHI_FE_7(M, p, n, x, ...) M(p, n, x) ARCHI_FE_6(M, p, n, __VA_ARGS__)
#define ARCHI_FE_8(M, p, n, x, ...) M(p, n, x) ARCHI_FE_7(M, p, n, __VA_ARGS__)
#define ARCHI_FE_9(M, p, n, x, ...) M(p, n, x) ARCHI_FE_8(M, p, n, __VA_ARGS__)
#define ARCHI_FE_10(M, p, n, x, ...) M(p, n, x) ARCHI_FE_9(M, p, n, __VA_ARGS__)
#define ARCHI_FE_11(M, p, n, x, ...) M(p, n, x) ARCHI_FE_10(M, p, n, __VA_ARGS__)
#define ARCHI_FE_12(M, p, n, x, ...) M(p, n, x) ARCHI_FE_11(M, p, n, __VA_ARGS__)
#define ARCHI_FE_PICK(_1,_2,_3,_4,_5,_6,_7,_8,_9,_10,_11,_12, N, ...) N
#define ARCHI_FE_EACH(M, p, n, ...) \
    ARCHI_FE_PICK(__VA_ARGS__, ARCHI_FE_12, ARCHI_FE_11, ARCHI_FE_10, ARCHI_FE_9, ARCHI_FE_8, ARCHI_FE_7, ARCHI_FE_6, ARCHI_FE_5, ARCHI_FE_4, ARCHI_FE_3, ARCHI_FE_2, ARCHI_FE_1, ~)(M, p, n, __VA_ARGS__)
#define ARCHI_FWD_EACH(pfx, ns, ...) ARCHI_FE_EACH(ARCHI_FWD_AS, pfx, ns, __VA_ARGS__)
