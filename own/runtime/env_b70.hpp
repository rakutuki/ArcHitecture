// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
//
// own/runtime/env_b70.hpp - Canonical ARCHI_* environment lookup with hidden
// legacy STRATA_* fallback compatibility. Header-only, C++20, zero deps.

#pragma once

#include <cctype>
#include <cstdlib>
#include <cstring>
#include <string>

namespace archi::env {

namespace detail {

inline bool starts_with(const char* s, const char* prefix, std::size_t n) noexcept {
    return s != nullptr && std::strncmp(s, prefix, n) == 0;
}

inline const char* getenv_prefixed(const char* prefix, std::size_t prefix_len, const char* suffix) noexcept {
    if (suffix == nullptr) return nullptr;
    const std::size_t slen = std::strlen(suffix);
    if (prefix_len + slen < 160) {
        char buf[160];
        std::memcpy(buf, prefix, prefix_len);
        std::memcpy(buf + prefix_len, suffix, slen + 1);
        return std::getenv(buf);
    }
    std::string key;
    key.reserve(prefix_len + slen);
    key.append(prefix, prefix_len);
    key.append(suffix, slen);
    return std::getenv(key.c_str());
}

}  // namespace detail

/// Look up an environment variable with canonical ARCHI_* precedence and hidden
/// STRATA_* legacy fallback:
///   - get("ARCHI_FOO"): checks ARCHI_FOO first, then STRATA_FOO if unset.
///   - get("STRATA_FOO"): checks ARCHI_FOO first, then STRATA_FOO if unset.
///   - Any other name: delegates directly to std::getenv(name).
/// If the canonical ARCHI_* variable is set (even to "" or "0"), it always
/// wins over the legacy STRATA_* variable.
inline const char* get(const char* name) noexcept {
    if (name == nullptr || *name == '\0') return nullptr;
    if (detail::starts_with(name, "ARCHI_", 6)) {
        if (const char* v = std::getenv(name); v != nullptr) return v;
        return detail::getenv_prefixed("STRATA_", 7, name + 6);
    }
    if (detail::starts_with(name, "STRATA_", 7)) {
        if (const char* v = detail::getenv_prefixed("ARCHI_", 6, name + 7); v != nullptr) return v;
        return std::getenv(name);
    }
    return std::getenv(name);
}

/// Lookup through an injectable callable `lookup(const char*) -> const char*`
/// (e.g. unit-test mock env) with the same ARCHI_* > STRATA_* fallback order.
template <class LookupFn>
inline const char* get_with(LookupFn&& lookup, const char* name) {
    if (name == nullptr || *name == '\0') return nullptr;
    if (detail::starts_with(name, "ARCHI_", 6)) {
        if (const char* v = lookup(name); v != nullptr) return v;
        const std::size_t slen = std::strlen(name + 6);
        if (7 + slen < 160) {
            char buf[160];
            std::memcpy(buf, "STRATA_", 7);
            std::memcpy(buf + 7, name + 6, slen + 1);
            return lookup(buf);
        }
        std::string key("STRATA_");
        key.append(name + 6, slen);
        return lookup(key.c_str());
    }
    if (detail::starts_with(name, "STRATA_", 7)) {
        const std::size_t slen = std::strlen(name + 7);
        if (6 + slen < 160) {
            char buf[160];
            std::memcpy(buf, "ARCHI_", 6);
            std::memcpy(buf + 6, name + 7, slen + 1);
            if (const char* v = lookup(buf); v != nullptr) return v;
        } else {
            std::string key("ARCHI_");
            key.append(name + 7, slen);
            if (const char* v = lookup(key.c_str()); v != nullptr) return v;
        }
        return lookup(name);
    }
    return lookup(name);
}

/// Copy-out variant returning true when the variable is present (even if empty).
inline bool get_copy(const char* name, std::string& out) {
    const char* v = get(name);
    if (v == nullptr) {
        out.clear();
        return false;
    }
    out.assign(v);
    return true;
}

/// True if the canonical ARCHI_* (or legacy fallback) variable is present.
inline bool has(const char* name) noexcept {
    return get(name) != nullptr;
}

/// True if present, non-empty, and not "0".
inline bool is_on(const char* name) noexcept {
    const char* v = get(name);
    return v != nullptr && *v != '\0' && std::strcmp(v, "0") != 0;
}

/// True if present and explicitly set to a disable token ("0", "false", "off", "no"),
/// ASCII case-insensitive with optional leading/trailing whitespace.
inline bool is_disabled(const char* name) noexcept {
    const char* v = get(name);
    if (v == nullptr) return false;
    while (*v && std::isspace(static_cast<unsigned char>(*v))) ++v;
    const char* end = v + std::strlen(v);
    while (end > v && std::isspace(static_cast<unsigned char>(end[-1]))) --end;
    const std::size_t n = static_cast<std::size_t>(end - v);
    if (n == 1 && v[0] == '0') return true;
    auto eq_ci = [&](const char* lit, std::size_t ln) noexcept {
        if (n != ln) return false;
        for (std::size_t i = 0; i < ln; ++i) {
            if (std::tolower(static_cast<unsigned char>(v[i])) != lit[i]) return false;
        }
        return true;
    };
    return eq_ci("false", 5) || eq_ci("off", 3) || eq_ci("no", 2);
}

}  // namespace archi::env
