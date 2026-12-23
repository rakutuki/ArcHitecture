// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/q4/runtime/mtp_adaptive_q4.hpp - Wave 4a (Package A) & Wave 6.5 Step C (AD-486):
//   - `--mtp` source resolution, kill switch, and legacy EMA draft-chain controller.
//   - `EVICT`-style MoE bandwidth-aware cumulative-confidence adaptive Verify window controller
//     (`W in {2, 3, 4}`, `--mtp-adaptive-window auto|on|off` / `ARCHI_MTP_ADAPTIVE_WINDOW=0`).
// Pure MIT, header only, zero SPIR-V dependency.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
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

// ---- Wave 6.5 Step C (AD-486): EVICT-style Adaptive Verify Window Controller (`W in {2, 3, 4}`) ---------------------

inline std::atomic<bool>& process_uma_igpu_slot() {
    static std::atomic<bool> flag{false};
    return flag;
}
inline void set_process_uma_igpu(bool v) { process_uma_igpu_slot().store(v, std::memory_order_relaxed); }
inline bool is_process_uma_igpu() { return process_uma_igpu_slot().load(std::memory_order_relaxed); }

inline std::atomic<int>& last_verify_unique_experts_slot() {
    static std::atomic<int> slot{0};
    return slot;
}
inline void set_last_verify_unique_experts(int n) { last_verify_unique_experts_slot().store(n, std::memory_order_relaxed); }
inline int last_verify_unique_experts() { return last_verify_unique_experts_slot().load(std::memory_order_relaxed); }

/// Count distinct active MoE expert IDs (>= 0) routed across `n_tok` rows (`k` experts per row) in host-mapped `ids`.
/// Stack-only O(M^2) over <= 64 ints (~40 ns on host), zero allocation, zero GPU touch.
inline int count_unique_routed_experts(const int32_t* ids, int n_tok, int k) {
    if (ids == nullptr || n_tok <= 0 || k <= 0) return 0;
    const int total = std::min(n_tok * k, 64);
    int32_t uniq[64];
    int n_uniq = 0;
    for (int i = 0; i < total; ++i) {
        const int32_t e = ids[i];
        if (e < 0) continue;
        bool seen = false;
        for (int u = 0; u < n_uniq; ++u) {
            if (uniq[u] == e) { seen = true; break; }
        }
        if (!seen) uniq[n_uniq++] = e;
    }
    return n_uniq;
}

enum class MtpAdaptiveWindowMode { Auto, On, Off, B70 };

/// Validate and normalize `--mtp-adaptive-window auto|on|off|b70`.
inline bool parse_mtp_adaptive_window_cli(const std::string& raw, std::string& canonical_out) {
    const std::string v = detail::lower(raw);
    if (v.empty() || v == "auto") { canonical_out = "auto"; return true; }
    if (v == "on" || v == "1" || v == "true" || v == "yes") { canonical_out = "on"; return true; }
    if (v == "off" || v == "0" || v == "false" || v == "no" || v == "none") { canonical_out = "off"; return true; }
    if (v == "b70") { canonical_out = "b70"; return true; }
    return false;
}

/// Resolve effective mode with kill-switch priority:
/// Either `--mtp-adaptive-window off` OR `ARCHI_MTP_ADAPTIVE_WINDOW=0|off|false|no` forces `Off`.
inline MtpAdaptiveWindowMode resolve_mtp_adaptive_window_mode(const std::string& cli_val, const char* env_val) {
    const std::string c = detail::lower(cli_val);
    const std::string e = env_val != nullptr ? detail::lower(env_val) : std::string();
    auto is_off = [](const std::string& s) {
        return s == "0" || s == "off" || s == "false" || s == "no" || s == "none";
    };
    auto is_on = [](const std::string& s) {
        return s == "1" || s == "on" || s == "true" || s == "yes";
    };
    auto is_b70 = [](const std::string& s) {
        return s == "b70";
    };
    if (is_off(e) || is_off(c)) return MtpAdaptiveWindowMode::Off;
    if (is_b70(e) || is_b70(c)) return MtpAdaptiveWindowMode::B70;
    if (is_on(e) || is_on(c)) return MtpAdaptiveWindowMode::On;
    return MtpAdaptiveWindowMode::Auto;
}

/// Effective activation predicate:
/// - Never active when MTP is disabled (`!use_mtp`) or when per-request `min-p` rule is active (`minp_rule`).
/// - In `Auto` mode (default), activates automatically on UMA integrated GPUs (`is_uma_igpu == true`), leaving
///   discrete Desktop GPUs (e.g. Arc Pro B70) and MTP-OFF 0-ULP paths completely untouched unless `b70` / `on` is chosen.
inline bool resolve_mtp_adaptive_window_active(const std::string& cli_val, const char* env_val,
                                               bool is_uma_igpu, bool use_mtp, bool minp_rule) {
    if (!use_mtp || minp_rule) return false;
    const MtpAdaptiveWindowMode m = resolve_mtp_adaptive_window_mode(cli_val, env_val);
    if (m == MtpAdaptiveWindowMode::Off) return false;
    if (m == MtpAdaptiveWindowMode::On || m == MtpAdaptiveWindowMode::B70) return true;
    return is_uma_igpu;
}

/// Phase Q-GEAR2: Residency-aware 3-profile taxonomy for `--mtp-adaptive-window auto`.
enum class EvictWindowProfile {
    DgpuAllResident,     ///< dGPU + all_resident() == true (e.g. B70 ArcHitecture-F / F-loop)
    UmaAllResident,      ///< UMA iGPU + all_resident() == true (e.g. 258V 24 GB ArcHitecture-S exec_res_)
    PartialResidentCold  ///< all_resident() == false (e.g. B70 ArcHitecture-H 397B PCIe DMA, 258V 18 GB partial S)
};

inline const char* evict_window_profile_name(EvictWindowProfile p) {
    switch (p) {
        case EvictWindowProfile::DgpuAllResident: return "dgpu_all_resident";
        case EvictWindowProfile::UmaAllResident: return "uma_all_resident";
        case EvictWindowProfile::PartialResidentCold: return "partial_resident_cold";
    }
    return "partial_resident_cold";
}

/// Phase Q-GEAR2: 3-profile activation predicate (preserves legacy 5-arg overload for existing tests).
/// - Never active when MTP is disabled (`!use_mtp`) or when per-request `min-p` rule is active (`minp_rule`).
/// - Respects `--mtp-adaptive-window off` and kill-switch `ARCHI_MTP_ADAPTIVE_WINDOW=0`.
/// - In `Auto`, activates across all 3 residency-aware profiles (dGPU all-res, UMA all-res, partial cold).
inline bool resolve_mtp_adaptive_window_active_v2(const std::string& cli_val, const char* env_val,
                                                  bool is_uma_igpu, bool all_resident,
                                                  bool use_mtp, bool minp_rule) {
    (void) is_uma_igpu;
    (void) all_resident;
    if (!use_mtp || minp_rule) return false;
    const MtpAdaptiveWindowMode m = resolve_mtp_adaptive_window_mode(cli_val, env_val);
    return m != MtpAdaptiveWindowMode::Off;
}

inline EvictWindowProfile resolve_evict_window_profile(const std::string& cli_val, const char* env_val,
                                                       bool is_uma_igpu, bool all_resident) {
    const MtpAdaptiveWindowMode m = resolve_mtp_adaptive_window_mode(cli_val, env_val);
    if (m == MtpAdaptiveWindowMode::B70) return EvictWindowProfile::DgpuAllResident;
    if (all_resident) {
        return is_uma_igpu ? EvictWindowProfile::UmaAllResident : EvictWindowProfile::DgpuAllResident;
    }
    return EvictWindowProfile::PartialResidentCold;
}

/// Thresholds calibrated against Core Ultra 7 258V (LPDDR5X-8533 UMA, UD-IQ4_XS 40-layer MoE) measured
/// Verify + Draft marginal latencies (W1=50.1ms, W2=62.9ms, W3=70.0ms, W4=77.3ms; verify-only 45.9/57.6/62.8/70.6ms).
struct EvictWindowConfig {
    double tau_w2 = 0.28;               ///< min calibrated q0 to verify already-drafted drafts[0] (W=2 vs W=1)
    double tau_draft_1 = 0.42;          ///< min calibrated q0 before launching sequential mtp_step(1) (for W=3)
    double tau_draft_2 = 0.48;          ///< min cumulative survival q0*q1 before launching mtp_step(2) (for W=4)
    double step_floor = 0.44;           ///< min single-step calibrated q_{j-1} to continue drafting
    double tau_verify_3 = 0.34;         ///< post-draft cumulative q0*q1 gate to verify W=3 (mtp_step(1) already sunk)
    double verify_3_last_floor = 0.36;  ///< post-draft min q1 to verify W=3 rather than trimming back to W=2
    double tau_verify_4 = 0.40;         ///< post-draft cumulative q0*q1*q2 gate to verify W=4 (avoids +7.7ms MoE scatter)
    double verify_4_last_floor = 0.42;  ///< post-draft min q2 to verify W=4 rather than trimming back to W=3
    double prior_n = 6.0;
    double prior_q = 0.72;
    double calib_decay = 0.97;
    double gamma_min = 0.55;
    double gamma_max = 1.30;
    bool hysteresis_enabled = false;    ///< Phase Q-GEAR2: asymmetric accept/reject streak + cold-wait ratio hysteresis
    double streak_relax = 0.06;         ///< threshold relaxation on >= 2 consecutive high-accept rounds (keeps W=4)
    double reject_tighten = 0.08;       ///< threshold tightening on >= 2 consecutive zero-accept rounds (early break)
    double cold_wait_gain = 0.0;        ///< extra threshold shift from cold PCIe/NVMe ms_wait ratio (0 on all-resident)
    double cold_wait_max = 0.14;        ///< upper cap on cold-wait threshold shift

    /// Post-v1.15.1 Stage 5A / Phase Q-GEAR2 Profile A: Discrete Arc Pro B70 all-resident early-break profile
    /// (`!is_uma_igpu && all_resident()`, e.g. ArcHitecture-F / F-loop).
    /// Never discards already-drafted tokens (verify thresholds = 0.0); only skips launching the next
    /// 417 MB MTP Head step when single-step or cumulative survival confidence is very low.
    static EvictWindowConfig b70_early_break() {
        EvictWindowConfig c;
        c.tau_w2 = 0.0;
        c.tau_draft_1 = 0.18;
        c.tau_draft_2 = 0.15;
        c.step_floor = 0.20;
        c.tau_verify_3 = 0.0;
        c.verify_3_last_floor = 0.0;
        c.tau_verify_4 = 0.0;
        c.verify_4_last_floor = 0.0;
        c.hysteresis_enabled = true;
        c.streak_relax = 0.05;
        c.reject_tighten = 0.08;
        c.cold_wait_gain = 0.0;
        return c;
    }

    static EvictWindowConfig dgpu_all_resident() { return b70_early_break(); }

    /// Phase Q-GEAR2 Profile B: 258V 24 GB UMA all-resident `exec_res_` profile (`is_uma_igpu && all_resident()`).
    /// Calibrated on 258V 10,240/10,240 all-resident Mission 0 data (22.80 tok/s, ja_text 31.7 tok/s, zero cold read):
    /// lifts the legacy partial-UMA 0.42/0.40 over-trimming clamp and only gates ultra-low-confidence W=4 tails.
    static EvictWindowConfig uma_all_resident() {
        EvictWindowConfig c;
        c.tau_w2 = 0.0;
        c.tau_draft_1 = 0.22;
        c.tau_draft_2 = 0.20;
        c.step_floor = 0.22;
        c.tau_verify_3 = 0.0;
        c.verify_3_last_floor = 0.0;
        c.tau_verify_4 = 0.10;
        c.verify_4_last_floor = 0.12;
        c.hysteresis_enabled = true;
        c.streak_relax = 0.06;
        c.reject_tighten = 0.08;
        c.cold_wait_gain = 0.0;
        return c;
    }

    /// Phase Q-GEAR2 Profile C: Partial-resident cold-fetch profile (`all_resident() == false`).
    /// - UMA partial residency (258V 18 GB NVMe cold read): preserves calibrated 0.42/0.48 + 0.34/0.40 thresholds.
    /// - dGPU partial residency (B70 ArcHitecture-H 397B, 60 layers L1 9,355 + PCIe DMA): balanced Stage 1 early-break
    ///   + Stage 2 tail trim modulated dynamically by observed PCIe cold-wait ratio (`ms_wait / round_ms`).
    static EvictWindowConfig partial_resident_cold(bool is_uma_igpu = true) {
        EvictWindowConfig c;
        if (is_uma_igpu) {
            c.hysteresis_enabled = true;
            c.streak_relax = 0.05;
            c.reject_tighten = 0.06;
            c.cold_wait_gain = 0.20;
            c.cold_wait_max = 0.10;
            return c;
        }
        // B70 ArcHitecture-H (397B, L1 9,355 + PCIe DMA): keep full W=4 on high-acceptance streaks while trimming
        // likely-rejected W=3/W=4 tails whenever PCIe cold DMA wait spikes or consecutive rejections occur.
        c.tau_w2 = 0.0;
        c.tau_draft_1 = 0.24;
        c.tau_draft_2 = 0.22;
        c.step_floor = 0.24;
        c.tau_verify_3 = 0.14;
        c.verify_3_last_floor = 0.16;
        c.tau_verify_4 = 0.20;
        c.verify_4_last_floor = 0.22;
        c.hysteresis_enabled = true;
        c.streak_relax = 0.06;
        c.reject_tighten = 0.09;
        c.cold_wait_gain = 0.35;
        c.cold_wait_max = 0.14;
        return c;
    }
};

inline EvictWindowConfig resolve_evict_window_config(const std::string& cli_val, const char* env_val,
                                                     bool is_uma_igpu) {
    const MtpAdaptiveWindowMode m = resolve_mtp_adaptive_window_mode(cli_val, env_val);
    if (m == MtpAdaptiveWindowMode::B70 || (!is_uma_igpu && m == MtpAdaptiveWindowMode::Auto)) {
        return EvictWindowConfig::b70_early_break();
    }
    return EvictWindowConfig{};
}

/// Phase Q-GEAR2: Residency-aware 3-profile config resolver for S / F / F-loop / H.
inline EvictWindowConfig resolve_evict_window_config_v2(const std::string& cli_val, const char* env_val,
                                                        bool is_uma_igpu, bool all_resident) {
    const EvictWindowProfile prof = resolve_evict_window_profile(cli_val, env_val, is_uma_igpu, all_resident);
    switch (prof) {
        case EvictWindowProfile::DgpuAllResident: return EvictWindowConfig::dgpu_all_resident();
        case EvictWindowProfile::UmaAllResident: return EvictWindowConfig::uma_all_resident();
        case EvictWindowProfile::PartialResidentCold: return EvictWindowConfig::partial_resident_cold(is_uma_igpu);
    }
    return EvictWindowConfig::partial_resident_cold(is_uma_igpu);
}

/// Optional diagnostic override `ARCHI_MTP_EVICT_TAU="tau_d1,tau_d2[,tau_w2,tau_v3,tau_v4]"`.
inline void apply_evict_tau_env(const char* env_val, EvictWindowConfig& cfg) {
    if (env_val == nullptr || *env_val == '\0') return;
    double vals[5] = {};
    int count = 0;
    const char* p = env_val;
    while (*p != '\0' && count < 5) {
        char* end = nullptr;
        const double v = std::strtod(p, &end);
        if (end == p) break;
        vals[count++] = std::clamp(v, 0.0, 1.0);
        p = end;
        if (*p == ',') ++p;
    }
    if (count >= 1) cfg.tau_draft_1 = vals[0];
    if (count >= 2) cfg.tau_draft_2 = vals[1];
    if (count >= 3) cfg.tau_w2 = vals[2];
    if (count >= 4) cfg.tau_verify_3 = vals[3];
    if (count >= 5) cfg.tau_verify_4 = vals[4];
}

class EvictAdaptiveWindowController {
public:
    explicit EvictAdaptiveWindowController(const EvictWindowConfig& cfg = {}) : cfg_(cfg) {}

    const EvictWindowConfig& config() const { return cfg_; }

    /// Online probability calibration factor gamma = (observed_accepted + prior) / (predicted_prob_sum + prior).
    /// Corrects draft sub-vocabulary (`draft_vocab` 32K/20K) softmax over-confidence without offline retraining.
    double calib_gamma() const {
        const double prior = cfg_.prior_n * cfg_.prior_q;
        const double num = dq_ok_ + prior;
        const double den = std::max(1e-6, dq_p_ + prior);
        return std::clamp(num / den, cfg_.gamma_min, cfg_.gamma_max);
    }

    double calibrated_q(float raw_p) const {
        if (!std::isfinite(raw_p) || raw_p <= 0.0f) return 0.0;
        const double p = std::clamp((double) raw_p, 0.0, 1.0);
        return std::clamp(p * calib_gamma(), 0.0, 1.0);
    }

    /// Adaptive threshold shift [-0.03, +0.05] from observed unique active MoE experts per layer.
    double moe_scatter_bias() const {
        const double delta = (moe_scatter_ema_ - 1.0) * 0.16;
        return std::clamp(delta, -0.03, 0.05);
    }

    double moe_scatter_ema() const { return moe_scatter_ema_; }
    double cold_wait_ema() const { return cold_wait_ema_; }
    int accept_streak() const { return accept_streak_; }
    int reject_streak() const { return reject_streak_; }

    /// Phase Q-GEAR2: Asymmetric hysteresis bias from consecutive acceptance/rejection streaks + cold PCIe/NVMe wait.
    double hysteresis_bias() const {
        if (!cfg_.hysteresis_enabled) return 0.0;
        double b = 0.0;
        if (accept_streak_ >= 2) b -= cfg_.streak_relax;
        else if (reject_streak_ >= 2) b += cfg_.reject_tighten;
        if (cfg_.cold_wait_gain > 0.0 && cold_wait_ema_ > 0.15) {
            b += std::clamp((cold_wait_ema_ - 0.15) * cfg_.cold_wait_gain, 0.0, cfg_.cold_wait_max);
        }
        return std::clamp(b, -0.08, 0.20);
    }

    /// Stage 1 (during `run_draft_chain`): decide whether to launch sequential `mtp_step(drafts_so_far)`.
    /// `drafts_so_far` tokens (0..drafts_so_far-1) are already in `probs[]`.
    bool should_extend_draft(int drafts_so_far, const float* probs, int hard_max_k) const {
        if (drafts_so_far <= 0) return hard_max_k >= 1;
        if (drafts_so_far >= hard_max_k || probs == nullptr) return false;
        double conf_cum = 1.0;
        double q_last = 0.0;
        for (int m = 0; m < drafts_so_far; ++m) {
            q_last = calibrated_q(probs[m]);
            conf_cum *= q_last;
        }
        const double hbias = hysteresis_bias();
        if (drafts_so_far == 1) {
            const double tau1 = (cfg_.tau_draft_1 <= 0.0) ? 0.0 : std::clamp(cfg_.tau_draft_1 + hbias, 0.05, 0.85);
            return q_last >= tau1;
        }
        const double floor_eff = (cfg_.step_floor <= 0.0) ? 0.0 : std::clamp(cfg_.step_floor + hbias * 0.5, 0.05, 0.85);
        const double tau2 = std::clamp(cfg_.tau_draft_2 + moe_scatter_bias() + hbias, 0.08, 0.85);
        return q_last >= floor_eff && conf_cum >= tau2;
    }

    /// Stage 2 (before `ver.run(W)`): choose effective Verify window `W in {1, 2, 3, 4}` from `n_drafts_made`
    /// and all observed draft probabilities `probs[0..n_drafts_made-1]`.
    /// Trims trailing low-confidence drafts so 40/60-layer MoE Verify never pays unique-expert read/PCIe
    /// amplification on a likely-rejected tail draft.
    int select_verify_window(int n_drafts_made, const float* probs, int max_t) {
        const int cap_t = std::max(1, max_t);
        const int k_avail = std::clamp(n_drafts_made, 0, cap_t - 1);
        if (k_avail <= 0 || probs == nullptr) {
            record_win(1);
            return 1;
        }
        const double hbias = hysteresis_bias();
        const double q0 = calibrated_q(probs[0]);
        if (cfg_.tau_w2 > 0.0 && q0 < std::clamp(cfg_.tau_w2 + hbias * 0.5, 0.05, 0.80)) {
            ++trimmed_;
            record_win(1);
            return 1;
        }
        int w = 2;
        double conf_cum = q0;
        if (k_avail >= 2) {
            const double q1 = calibrated_q(probs[1]);
            conf_cum *= q1;
            const double tau3 = (cfg_.tau_verify_3 <= 0.0)
                                    ? 0.0
                                    : std::clamp(cfg_.tau_verify_3 + hbias, 0.05, 0.80);
            const double floor3 = (cfg_.verify_3_last_floor <= 0.0)
                                      ? 0.0
                                      : std::clamp(cfg_.verify_3_last_floor + hbias * 0.5, 0.05, 0.80);
            if (q1 >= floor3 && conf_cum >= tau3) {
                w = 3;
                if (k_avail >= 3) {
                    const double q2 = calibrated_q(probs[2]);
                    const double conf3 = conf_cum * q2;
                    const double tau4 = (cfg_.tau_verify_4 <= 0.0)
                                            ? 0.0
                                            : std::clamp(cfg_.tau_verify_4 + moe_scatter_bias() + hbias, 0.05, 0.80);
                    const double floor4 = (cfg_.verify_4_last_floor <= 0.0)
                                              ? 0.0
                                              : std::clamp(cfg_.verify_4_last_floor + hbias * 0.5, 0.05, 0.80);
                    if (q2 >= floor4 && conf3 >= tau4) {
                        w = 4;
                        conf_cum = conf3;
                        for (int j = 3; j < k_avail; ++j) {
                            const double qj = calibrated_q(probs[j]);
                            conf_cum *= qj;
                            if (qj < floor4 || conf_cum < tau4) { ++trimmed_; break; }
                            ++w;
                        }
                    } else {
                        ++trimmed_;
                    }
                }
            } else {
                ++trimmed_;
            }
        }
        w = std::min(w, cap_t);
        record_win(w);
        return w;
    }

    /// Causal post-Verify feedback: updates probability calibration over tested drafts `0..min(t_mtp-2, accepted)`,
    /// MoE unique-expert scatter EMA when `unique_experts_sample > 0`, asymmetric accept/reject streak hysteresis,
    /// and cold-wait ratio EMA (`ms_wait / round_ms` in `[0, 1]` when supplied).
    void observe_round(const float* probs, int t_mtp, int accepted, int unique_experts_sample = 0, int k_per_tok = 8,
                       double cold_wait_ratio = -1.0) {
        if (probs != nullptr && t_mtp > 1) {
            dq_ok_ *= cfg_.calib_decay;
            dq_p_ *= cfg_.calib_decay;
            dq_n_ *= cfg_.calib_decay;
            const int acc = std::clamp(accepted, 0, t_mtp - 1);
            for (int d = 0; d < t_mtp - 1 && d <= acc; ++d) {
                const float rp = std::isfinite(probs[d]) ? probs[d] : 0.0f;
                dq_n_ += 1.0;
                dq_p_ += std::clamp((double) rp, 0.0, 1.0);
                dq_ok_ += (d < acc) ? 1.0 : 0.0;
            }
            const int offered = t_mtp - 1;
            if (acc >= offered || (offered >= 2 && acc * 3 >= offered * 2)) {
                accept_streak_ = std::min(accept_streak_ + 1, 16);
                reject_streak_ = 0;
            } else if (acc == 0) {
                reject_streak_ = std::min(reject_streak_ + 1, 16);
                accept_streak_ = 0;
            } else {
                accept_streak_ = 0;
                reject_streak_ = 0;
            }
        }
        if (t_mtp >= 3 && unique_experts_sample > 0 && k_per_tok > 0) {
            // Expected unique active experts on Qwen4-35B-A3B (top-8 of 256): ~14.7 at W=3, ~18.1 at W=4.
            const double expected_uniq = (1.0 + 0.42 * (double) (t_mtp - 1)) * (double) k_per_tok;
            const double ratio = std::clamp((double) unique_experts_sample / std::max(1.0, expected_uniq), 0.60, 1.60);
            moe_scatter_ema_ += 0.10 * (ratio - moe_scatter_ema_);
        }
        if (cold_wait_ratio >= 0.0 && std::isfinite(cold_wait_ratio)) {
            const double cw = std::clamp(cold_wait_ratio, 0.0, 1.0);
            cold_wait_ema_ += 0.20 * (cw - cold_wait_ema_);
        }
        ++rounds_;
    }

    void reset() {
        dq_ok_ = 0.0;
        dq_p_ = 0.0;
        dq_n_ = 0.0;
        moe_scatter_ema_ = 1.0;
        cold_wait_ema_ = 0.0;
        accept_streak_ = 0;
        reject_streak_ = 0;
        rounds_ = 0;
        trimmed_ = 0;
        win_hist_.fill(0);
    }

    int64_t rounds() const { return rounds_; }
    int64_t trimmed_count() const { return trimmed_; }
    int64_t verify_window_count(int w) const {
        return (w >= 0 && w < (int) win_hist_.size()) ? win_hist_[(size_t) w] : 0;
    }

private:
    void record_win(int w) {
        if (w >= 0 && w < (int) win_hist_.size()) ++win_hist_[(size_t) w];
    }

    EvictWindowConfig cfg_;
    double dq_ok_ = 0.0;
    double dq_p_ = 0.0;
    double dq_n_ = 0.0;
    double moe_scatter_ema_ = 1.0;
    double cold_wait_ema_ = 0.0;
    int accept_streak_ = 0;
    int reject_streak_ = 0;
    int64_t rounds_ = 0;
    int64_t trimmed_ = 0;
    std::array<int64_t, 9> win_hist_{};
};

}  // namespace archi_own::mtp_adaptive_q4
