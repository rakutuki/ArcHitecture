// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
#pragma once
// legacy-include/spec/window_set.hpp - ArcHitecture P9-1: STRATA_WINDOW_SET=1,2,4,6, the verify window sizes allowed.
//
// A verify window of T tokens has its own graph (Verifier::capture) and its own work area (about 79 MiB each); with
// little VRAM left the rarely used sizes (T = 3, 5) cannot get theirs, and their rounds are then slow enough that the
// policy prices them out (P6-2).  With a set, the serve loop rounds the size the policy picked up to the smallest size
// of the set that is at least as large (down to the largest one if it is beyond the set's largest), or down to the
// largest size of the set it has the drafts for: the window only changes how many drafts are verified, so the
// accepted tokens are the same.  Off (no set): every function returns its argument and nothing else changes.

#include <cstdint>
#include <cstdlib>
#include <string>

namespace archi::spec {

class WindowSet {
public:
    static constexpr int kMax = 8;   // DraftPolicy::kMaxT

    WindowSet() = default;   // off

    /// "1,2,4,6" -> the set.  Size 1 is always in it (the first window of a request, and the fallback with no draft).
    /// null or empty = off.  A token that is not an integer in 1..kMax, or a set of only 1, is an error (`err`), and
    /// the result is off.
    static WindowSet parse(const char* s, std::string& err) {
        WindowSet w;
        err.clear();
        if (s == nullptr || *s == '\0') return w;
        uint32_t m = 0;
        const char* p = s;
        while (*p != '\0') {
            char* end = nullptr;
            const long v = std::strtol(p, &end, 10);
            if (end == p || v < 1 || v > kMax || (*end != ',' && *end != '\0')) {
                err = std::string("STRATA_WINDOW_SET: not a list of sizes 1..") + std::to_string(kMax) + ": " + s;
                return WindowSet();
            }
            m |= 1u << v;
            p = (*end == ',') ? end + 1 : end;
        }
        m |= 1u << 1;
        if (m == (1u << 1)) {
            err = std::string("STRATA_WINDOW_SET: the set holds only size 1: ") + s;
            return WindowSet();
        }
        w.mask_ = m;
        return w;
    }

    bool on() const { return mask_ != 0; }
    /// The set without the sizes above `max_t` (1 stays).
    WindowSet limited(int max_t) const {
        WindowSet w = *this;
        if (!on()) return w;
        if (max_t < 1) max_t = 1;
        for (int t = max_t + 1; t <= kMax; ++t) w.mask_ &= ~(1u << t);
        if (w.mask_ == (1u << 1)) w.mask_ = 0;   // nothing but size 1 is left: no rounding to do
        return w;
    }
    bool has(int t) const { return !on() || (t >= 1 && t <= kMax && ((mask_ >> t) & 1u) != 0); }
    /// The smallest size of the set >= t; the largest one when t is beyond it.  Off: t.
    int up(int t) const {
        if (!on()) return t;
        for (int u = t < 1 ? 1 : t; u <= kMax; ++u)
            if ((mask_ >> u) & 1u) return u;
        return down(kMax);
    }
    /// The largest size of the set <= t (at least 1).  Off: t.
    int down(int t) const {
        if (!on()) return t;
        for (int u = t > kMax ? kMax : t; u >= 1; --u)
            if ((mask_ >> u) & 1u) return u;
        return 1;
    }
    /// The smallest size of the set > t, 0 if there is none.  Off: t + 1 (kMax bounds it for the caller).
    int next(int t) const {
        if (!on()) return t + 1;
        for (int u = t < 0 ? 1 : t + 1; u <= kMax; ++u)
            if ((mask_ >> u) & 1u) return u;
        return 0;
    }
    /// The window the policy's size `t` becomes when only `cap` rows can be had (the drafts made + 1, the cuts at the
    /// end of the context and of the tokens to send): rounded up, or down when the round-up needs more than `cap`.
    int fit(int t, int cap) const {
        if (!on()) return t;
        if (cap < 1) cap = 1;
        const int u = up(t);
        return u <= cap ? u : down(cap);
    }
    /// The size of the next window of a prompt read in windows of up to `S` with `rem` tokens left.
    int prompt_window(int S, int64_t rem) const {
        const int64_t w = rem < (int64_t) S ? rem : (int64_t) S;
        return on() ? down((int) w) : (int) w;
    }
    std::string str() const {
        if (!on()) return "off";
        std::string s;
        for (int t = 1; t <= kMax; ++t)
            if ((mask_ >> t) & 1u) s += (s.empty() ? "" : ",") + std::to_string(t);
        return s;
    }

private:
    uint32_t mask_ = 0;
};

}  // namespace archi::spec
