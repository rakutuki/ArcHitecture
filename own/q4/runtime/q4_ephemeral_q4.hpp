// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/q4/runtime/q4_ephemeral_q4.hpp - Confidential Ephemeral Mode (`--ephemeral` / `ARCHI_EPHEMERAL=1`).
//   1. Hard-blocks all disk persistence and diagnostic dump outputs (`conversation_save`,
//      `expert_profile_save`, routing/logit/layer/half/residual/window-hash dumps, and env trace hooks)
//      to strictly 0 B written on disk.
//   2. Provides compiler-barrier-guaranteed volatile zero-clearing (`SecureZeroMemory` on Windows,
//      volatile byte wipe + `atomic_signal_fence` on POSIX) for host session/token/logit/routing
//      buffers upon session exit.
//
// Pure MIT, header-only, zero SYCL or mainline engine dependency.
#pragma once

#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../../runtime/env_b70.hpp"

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef NOGDI
#    define NOGDI
#  endif
#  pragma push_macro("near")
#  pragma push_macro("far")
#  pragma push_macro("ERROR")
#  include <windows.h>
#  ifdef near
#    undef near
#  endif
#  ifdef far
#    undef far
#  endif
#  ifdef ERROR
#    undef ERROR
#  endif
#  pragma pop_macro("ERROR")
#  pragma pop_macro("far")
#  pragma pop_macro("near")
#endif

namespace archi_own::q4_ephemeral {

inline constexpr const char* kEphemeralEnv = "ARCHI_EPHEMERAL";

inline bool parse_ephemeral_env(const char* v = archi::env::get(kEphemeralEnv)) {
    if (v == nullptr || v[0] == '\0') return false;
    std::string s(v);
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    return !(s == "0" || s == "false" || s == "off" || s == "no");
}

inline std::atomic<bool>& runtime_ephemeral_flag() {
    static std::atomic<bool> flag{false};
    return flag;
}

inline void set_runtime_ephemeral_active(bool on) {
    runtime_ephemeral_flag().store(on, std::memory_order_relaxed);
}

inline bool runtime_ephemeral_active() {
    return runtime_ephemeral_flag().load(std::memory_order_relaxed);
}

/// Compiler-proof volatile zero wipe for sensitive host buffers.
inline void secure_zero_bytes(void* ptr, size_t bytes) noexcept {
    if (ptr == nullptr || bytes == 0) return;
#ifdef _WIN32
    ::SecureZeroMemory(ptr, bytes);
#else
    volatile unsigned char* p = static_cast<volatile unsigned char*>(ptr);
    for (size_t i = 0; i < bytes; ++i) p[i] = 0;
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

template <class T>
inline void secure_zero_vector(std::vector<T>& v) noexcept {
    if (!v.empty()) {
        secure_zero_bytes(static_cast<void*>(v.data()), v.size() * sizeof(T));
    }
    v.clear();
}

inline void secure_zero_string(std::string& s) noexcept {
    if (!s.empty()) {
        secure_zero_bytes(static_cast<void*>(s.data()), s.size());
    }
    s.clear();
}

/// Scrub every disk-output path on `Options` when `--ephemeral` / `ARCHI_EPHEMERAL=1` is active.
template <class OptionsT>
inline void apply_ephemeral_lockdown(OptionsT& o) {
    o.ephemeral = true;
    o.conversation_save.clear();
    o.conversation_save_checkpoints = 0;
    o.conversation_save_compress = false;
    o.expert_profile_save.clear();
    o.expert_profile_save_min = 0.0;
    o.dump_routing.clear();
    o.dump_logits.clear();
    o.dump_layers.clear();
    o.dump_halves.clear();
    o.dump_final_r.clear();
    o.window_hashes.clear();
    o.dump_mixed.clear();
    o.dump_residual.clear();
    set_runtime_ephemeral_active(true);
}

}  // namespace archi_own::q4_ephemeral
