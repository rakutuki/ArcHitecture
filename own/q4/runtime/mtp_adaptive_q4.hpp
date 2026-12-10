// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/q4/runtime/mtp_adaptive_q4.hpp - Wave 4a (Package A): `--mtp` source resolution, the kill switch, and the adaptive
// draft-chain controller (method D-2: hybrid adaptive MTP chain K = 2..4 with suffix cooperation).  Pure MIT, header only.
#pragma once

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <string>

namespace archi_own::mtp_adaptive_q4 {

enum class MtpSourceKind { Off, EmbeddedGguf, ExternalDir };

struct MtpSourceResolution {
    MtpSourceKind kind = MtpSourceKind::Off;
    std::string path;
    bool auto_detected = false;
    std::string note;
};

namespace detail {
inline std::string lower(std::string s) {
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}
inline bool ends_with(const std::string& s, const char* suf) {
    const std::string x(suf);
    return s.size() >= x.size() && s.compare(s.size() - x.size(), x.size(), x) == 0;
}
}  // namespace detail

/// "1" / "true" / "on" / "yes" (case-insensitive) switch MTP off.
inline bool mtp_kill_switched_str(const char* env_val) {
    if (env_val == nullptr) return false;
    const std::string v = detail::lower(env_val);
    return v == "1" || v == "true" || v == "on" || v == "yes";
}

/// ARCHI_MTP_DISABLE in the process environment.
inline bool mtp_kill_switched() { return mtp_kill_switched_str(std::getenv("ARCHI_MTP_DISABLE")); }

/// A path ending in .gguf or .gguf_file (case-insensitive).
inline bool is_gguf_path(const std::string& s) {
    const std::string l = detail::lower(s);
    return detail::ends_with(l, ".gguf") || detail::ends_with(l, ".gguf_file");
}

/// Decide the MTP source.  `cli_mtp`: the --mtp value ("" = not given).  `spec`: the speculative depth (< 2 = no drafting).
inline MtpSourceResolution resolve_mtp_source(const std::string& cli_mtp, int spec, const std::string& native_gguf,
                                              bool kill_switched, bool native_has_embedded_mtp) {
    MtpSourceResolution r;
    const std::string v = detail::lower(cli_mtp);
    if (kill_switched) { r.note = "mtp disabled by ARCHI_MTP_DISABLE"; return r; }
    if (spec < 2) { r.note = "mtp off: spec < 2"; return r; }
    if (v == "off" || v == "none" || v == "0") { r.note = "mtp off: --mtp " + cli_mtp; return r; }
    if (v == "embedded") {
        if (native_has_embedded_mtp) {
            r.kind = MtpSourceKind::EmbeddedGguf;
            r.path = native_gguf;
            r.note = "mtp: embedded blk.40 of the native GGUF";
        } else {
            r.note = "error: --mtp embedded, but the native GGUF has no embedded MTP layer (blk.40)";
        }
        return r;
    }
    if (v == "auto" || (v.empty() && native_has_embedded_mtp)) {
        if (native_has_embedded_mtp) {
            r.kind = MtpSourceKind::EmbeddedGguf;
            r.path = native_gguf;
            r.auto_detected = true;
            r.note = "mtp: auto-detected embedded blk.40";
        } else {
            r.note = "mtp off: auto found no embedded MTP layer";
        }
        return r;
    }
    if (v.empty()) { r.note = "mtp off: not requested"; return r; }
    if (is_gguf_path(cli_mtp)) {
        r.kind = MtpSourceKind::EmbeddedGguf;
        r.path = cli_mtp;
        r.note = "mtp: GGUF file " + cli_mtp;
        return r;
    }
    r.kind = MtpSourceKind::ExternalDir;
    r.path = cli_mtp;
    r.note = "mtp: external directory " + cli_mtp;
    return r;
}

struct AdaptiveChainConfig {
    int min_k = 1;
    int max_k = 4;
    double ema_alpha = 0.15;
    double accept_ema = 0.65;        ///< initial EMA of the per-draft acceptance rate
    double high_thresh = 0.72;
    double low_thresh = 0.38;
    double step_prob_floor = 0.18;   ///< a step whose confidence is below this ends the chain
    int suffix_min_match = 3;
    int lookup_chain_cap = 2;
};

/// Tracks an EMA of the accepted / offered ratio and tunes the chain length: low acceptance -> 2, middle -> 3, high -> 4
/// (never above max_k, never below 2 unless max_k itself is lower).
class AdaptiveDraftController {
public:
    explicit AdaptiveDraftController(const AdaptiveChainConfig& cfg = {}) : cfg_(cfg), ema_(cfg.accept_ema) {}

    double accept_ema() const { return ema_; }
    const AdaptiveChainConfig& config() const { return cfg_; }

    int recommended_max_k() const {
        const int hi = std::max(1, cfg_.max_k);
        const int k = ema_ >= cfg_.high_thresh ? 4 : ema_ < cfg_.low_thresh ? 2 : 3;
        return std::max(std::min(k, hi), std::min(2, hi));
    }

    /// Whether to draft one more token: `drafts_so_far` already drafted, `probs[drafts_so_far - 1]` the confidence of the
    /// last one (may be null: no information).  Always extends up to min_k; stops at the recommended / hard cap.
    bool should_extend(int drafts_so_far, const float* probs, int hard_max_k) const {
        const int cap = std::min(recommended_max_k(), hard_max_k);
        if (drafts_so_far >= cap) return false;
        if (drafts_so_far < cfg_.min_k) return true;
        if (probs != nullptr && drafts_so_far > 0 && (double) probs[drafts_so_far - 1] < cfg_.step_prob_floor) return false;
        return true;
    }

    /// One round: `drafts_offered` tokens were drafted, `accepted` of them verified.
    void observe(int drafts_offered, int accepted) {
        if (drafts_offered <= 0) return;
        const double r = (double) std::clamp(accepted, 0, drafts_offered) / (double) drafts_offered;
        ema_ += cfg_.ema_alpha * (r - ema_);
    }

    void reset() { ema_ = cfg_.accept_ema; }

private:
    AdaptiveChainConfig cfg_;
    double ema_;
};

}  // namespace archi_own::mtp_adaptive_q4
