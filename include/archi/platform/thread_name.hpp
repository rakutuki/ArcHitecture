// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#if defined(__linux__) || defined(__APPLE__)
#include <pthread.h>

#include <cstdio>
#endif

namespace archi::platform {

#if defined(_WIN32)
void name_this_thread(const char* base, int index = -1);
#else
inline void name_this_thread(const char* base, int index = -1) {
#if defined(__linux__) || defined(__APPLE__)
    char name[64];
    if (index >= 0) std::snprintf(name, sizeof name, "%s-%d", base, index);
    else std::snprintf(name, sizeof name, "%s", base);
#if defined(__linux__)
    name[15] = '\0';
    (void) pthread_setname_np(pthread_self(), name);
#else
    (void) pthread_setname_np(name);
#endif
#else
    (void) base;
    (void) index;
#endif
}
#endif

}
