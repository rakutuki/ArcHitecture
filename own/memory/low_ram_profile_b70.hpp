// Origin: own (ArcHitecture)
// Phase 31b ArcHitecture-L: low-RAM (<= 40 GiB) auto profile for the host arena pin. Pure MIT, header-only, no SYCL.
// Standard profile (> 40 GiB RAM, no override) reproduces AD-456 exactly: pin 12 GiB, headroom 12 GiB, trim = legacy.
#pragma once

#include <cstdint>
#include "runtime/env_b70.hpp"
#include <cstdio>
#include <cstdlib>
#include <string>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#endif

namespace archi_own {

struct MemProbe {
    uint64_t total_phys = 0;     // bytes of installed RAM
    uint64_t commit_limit = 0;   // bytes (RAM + pagefile)
};

/// Injectable raw environment reader (nullptr = unset). Canonical ARCHI_* names are resolved through
/// archi::env::get_with, so a legacy STRATA_* entry is honoured only when its ARCHI_* twin is unset.
using EnvGetter = const char* (*)(const char*);

inline const char* low_ram_default_getenv(const char* k) { return std::getenv(k); }

inline MemProbe low_ram_system_probe() {
    MemProbe p;
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms)) {
        p.total_phys = (uint64_t) ms.ullTotalPhys;
        p.commit_limit = (uint64_t) ms.ullTotalPageFile;
    }
#endif
    return p;
}

struct LowRamProfile {
    bool low_ram = false;
    double total_phys_gib = 0.0;
    double commit_limit_gib = 0.0;
    double pin_budget_gib = 12.0;
    double os_headroom_gib = 12.0;
    int trim_mode = -1;            // -1 = legacy behavior (sync trims, async does not), 0 = off, 1 = on
    bool commit_warning = false;   // commit limit < 56 GiB (or low-RAM and unknown)
    const char* name() const { return low_ram ? "low-ram-32g" : "standard"; }
};

constexpr uint64_t kLowRamThresholdBytes = 40ULL << 30;
constexpr uint64_t kMinCommitLimitBytes = 56ULL << 30;
constexpr double kLowRamPinMaxGib = 1.5;
constexpr double kLowRamHeadroomMinGib = 6.0;
constexpr double kLowRamHeadroomMaxGib = 8.0;

/// Parses a non-negative finite GiB value; returns false when unset/invalid (value untouched).
inline bool low_ram_parse_gib(const char* s, double& out) {
    if (s == nullptr || s[0] == '\0') return false;
    char* end = nullptr;
    const double v = std::strtod(s, &end);
    if (end == s || !(v == v)) return false;
    out = v < 0.0 ? 0.0 : v;
    if (out > 4096.0) out = 4096.0;
    return true;
}

inline double low_ram_clamp(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }

inline LowRamProfile resolve_low_ram_profile(const MemProbe& probe, EnvGetter env = low_ram_default_getenv) {
    LowRamProfile r;
    r.total_phys_gib = (double) probe.total_phys / 1073741824.0;
    r.commit_limit_gib = (double) probe.commit_limit / 1073741824.0;
    const char* ov = archi::env::get_with(env, "ARCHI_LOW_RAM_PROFILE");
    bool low = probe.total_phys != 0 && probe.total_phys <= kLowRamThresholdBytes;
    if (ov != nullptr && ov[0] == '1') low = true;
    else if (ov != nullptr && ov[0] == '0') low = false;
    r.low_ram = low;
    if (low) {
        r.pin_budget_gib = 0.0;
        r.os_headroom_gib = 6.5;
        r.trim_mode = 1;
    }
    double v = 0.0;
    if (low_ram_parse_gib(archi::env::get_with(env, "ARCHI_ARENA_PIN_BUDGET_GIB"), v)) r.pin_budget_gib = v;   // explicit override wins
    else if (low) r.pin_budget_gib = low_ram_clamp(r.pin_budget_gib, 0.0, kLowRamPinMaxGib);
    if (low_ram_parse_gib(archi::env::get_with(env, "ARCHI_ARENA_OS_HEADROOM_GIB"), v)) r.os_headroom_gib = v;
    else if (low) r.os_headroom_gib = low_ram_clamp(r.os_headroom_gib, kLowRamHeadroomMinGib, kLowRamHeadroomMaxGib);
    const char* tw = archi::env::get_with(env, "ARCHI_ARENA_TRIM_WS");
    if (tw != nullptr && tw[0] != '\0') r.trim_mode = (tw[0] == '0') ? 0 : 1;
    r.commit_warning = probe.commit_limit != 0 ? probe.commit_limit < kMinCommitLimitBytes : false;
    if (low && probe.commit_limit == 0) r.commit_warning = true;
    return r;
}

inline std::string format_low_ram_diagnostic(const LowRamProfile& p) {
    char buf[400];
    const char* trim = p.trim_mode < 0 ? "default" : (p.trim_mode ? "true" : "false");
    std::snprintf(buf, sizeof buf,
                  "architec: memory profile=%s total_phys_gib=%.2f commit_limit_gib=%.2f pin_budget_gib=%.2f "
                  "os_headroom_gib=%.2f trim_ws=%s",
                  p.name(), p.total_phys_gib, p.commit_limit_gib, p.pin_budget_gib, p.os_headroom_gib, trim);
    return buf;
}

/// Empty string when no warning is needed.
inline std::string format_commit_limit_warning(const LowRamProfile& p) {
    if (!p.commit_warning) return std::string();
    char buf[500];
    std::snprintf(buf, sizeof buf,
                  "architec: WARNING: Windows commit limit is %.2f GiB (< 56 GiB). Stable 32 GB RAM operation needs a "
                  "pagefile of at least 32 GB (RAM + pagefile >= 56 GiB commit limit). Please enlarge the pagefile "
                  "(System Properties > Advanced > Performance > Virtual memory) to avoid out-of-memory failures.",
                  p.commit_limit_gib);
    return buf;
}

/// Resolves from the system, prints the diagnostic (+ warning) to stderr, returns the profile.
inline LowRamProfile announce_low_ram_profile() {
    const LowRamProfile p = resolve_low_ram_profile(low_ram_system_probe());
    std::fprintf(stderr, "%s\n", format_low_ram_diagnostic(p).c_str());
    const std::string w = format_commit_limit_warning(p);
    if (!w.empty()) std::fprintf(stderr, "%s\n", w.c_str());
    return p;
}

}  // namespace archi_own
