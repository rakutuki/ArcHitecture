// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "archi/core/gpu.hpp"
#include "runtime/env_b70.hpp"

#include <atomic>
#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace archi::core::wintrace {

inline long long limit() {
    static const long long n = [] {
        const char* v = archi::env::get("ARCHI_WINDOW_TRACE");
        return v ? std::atoll(v) : 0LL;
    }();
    return n;
}
inline bool on() { return limit() > 0; }

inline std::atomic<long long> g_ver_caps{0};
inline std::atomic<long long> g_mtp_caps{0};

inline long long free_mib() {
    size_t f = 0, t = 0;
    return archi::gpu::mem_info(&f, &t) ? (long long) (f >> 20) : -1LL;
}

inline void event(const char* fmt, ...) {
    if (!on()) return;
    char b[512];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    std::fprintf(stderr, "architec trace: graph %s\n", b);
    std::fflush(stderr);
}

struct GraphScope {
    const char* what;
    int idx;
    int coupled;
    std::atomic<long long>* counter;
    long long f0 = -1;
    GraphScope(const char* w, int i, int c, std::atomic<long long>* ctr) : what(w), idx(i), coupled(c), counter(ctr) {
        if (on()) f0 = free_mib();
    }
    bool done(bool ok) {
        if (ok && counter) ++*counter;
        if (on())
            event("%s new idx=%d coupled=%d ok=%d free_before_mib=%lld free_after_mib=%lld", what, idx, coupled, ok ? 1 : 0,
                  f0, free_mib());
        return ok;
    }
};

}
