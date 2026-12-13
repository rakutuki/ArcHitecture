// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/q4/runtime/lang_guard_b70.hpp (Q4 overlay, Wave 3b-2: context mask, think_start re-entry, JA-ending ids) - Phase 26: R3 Language Guard runtime registry,
// compressed ID-range parser, per-request logit_bias composer, and lightweight
// </think> / code-fence (```) / consecutive-hit auto-relax state machine.
// Pure MIT, header-only C++20, zero sycl/ or external dependency.
#pragma once

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace archi_own::lang_guard {

enum class BiasPhase : uint8_t {
    Always     = 0,
    AfterThink = 1,
    ThinkLite  = 2,  // AQ-1c: inside <think> the lexical bias runs at half strength (ctx bias stays off); full after </think>
};

struct BiasGroup {
    std::string name;
    float default_penalty = 0.0f;
    std::vector<int32_t> ids;  // sorted, deduplicated
};

struct BiasMeta {
    int32_t think_end_id = -1;
    int32_t think_start_id = -1;      // Wave 3b-2: <think> re-entry
    std::vector<int32_t> ends_ja_ids; // Wave 3b-2: sorted ids whose decoded text ends in a JA character
    std::vector<int32_t> fence_ids;  // sorted: tokens with odd number of "```"
    std::vector<int32_t> bt1_ids;    // sorted: tokens ending in single "`"
    std::vector<int32_t> bt2_ids;    // sorted: tokens ending in double "``"

    void clear() {
        think_end_id = -1;
        think_start_id = -1;
        ends_ja_ids.clear();
        fence_ids.clear();
        bt1_ids.clear();
        bt2_ids.clear();
    }
};

namespace detail {

inline std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n'))
        s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n'))
        s.remove_suffix(1);
    return s;
}

inline bool parse_i64(std::string_view s, int64_t& out) {
    if (s.empty()) return false;
    int64_t v = 0;
    const char* b = s.data();
    const char* e = s.data() + s.size();
    const auto r = std::from_chars(b, e, v);
    if (r.ec != std::errc{} || r.ptr != e) return false;
    out = v;
    return true;
}

inline bool parse_f32(std::string_view s, float& out) {
    if (s.empty()) return false;
    std::string tmp(s);
    char* end = nullptr;
    const float v = std::strtof(tmp.c_str(), &end);
    if (end == nullptr || *end != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}

inline bool split_next_token(std::string_view& rest, std::string_view& tok) {
    while (!rest.empty() && (rest.front() == ' ' || rest.front() == '\t')) rest.remove_prefix(1);
    if (rest.empty()) return false;
    size_t i = 0;
    while (i < rest.size() && rest[i] != ' ' && rest[i] != '\t') ++i;
    tok = rest.substr(0, i);
    rest.remove_prefix(i);
    return true;
}

inline bool valid_group_name(std::string_view name) {
    if (name.empty() || name.size() > 64) return false;
    for (char c : name) {
        const unsigned char uc = static_cast<unsigned char>(c);
        const bool ok = (uc >= 'a' && uc <= 'z') || (uc >= 'A' && uc <= 'Z') ||
                        (uc >= '0' && uc <= '9') || c == '_' || c == '-';
        if (!ok) return false;
    }
    return true;
}

inline bool contains_sorted(const std::vector<int32_t>& v, int32_t id) {
    return !v.empty() && std::binary_search(v.begin(), v.end(), id);
}

}  // namespace detail

// Parse compressed comma-separated IDs / ranges: e.g. "10,12-15,20" or "-" (empty).
inline bool parse_id_ranges(std::string_view spec, int64_t n_vocab, std::vector<int32_t>& out, std::string& err) {
    out.clear();
    spec = detail::trim(spec);
    if (spec.empty() || spec == "-") return true;

    const int64_t max_expand = (n_vocab > 0) ? n_vocab : 1048576;
    size_t pos = 0;
    while (pos <= spec.size()) {
        const size_t comma = spec.find(',', pos);
        const std::string_view part = (comma == std::string_view::npos)
                                          ? spec.substr(pos)
                                          : spec.substr(pos, comma - pos);
        if (!part.empty()) {
            const size_t dash = part.find('-');
            if (dash == std::string_view::npos) {
                int64_t id = -1;
                if (!detail::parse_i64(part, id) || id < 0 || (n_vocab > 0 && id >= n_vocab) ||
                    id > std::numeric_limits<int32_t>::max()) {
                    err = "bias range: invalid token id '" + std::string(part) + "'";
                    return false;
                }
                out.push_back(static_cast<int32_t>(id));
            } else {
                const std::string_view lo_s = part.substr(0, dash);
                const std::string_view hi_s = part.substr(dash + 1);
                int64_t lo = -1, hi = -1;
                if (!detail::parse_i64(lo_s, lo) || !detail::parse_i64(hi_s, hi) ||
                    lo < 0 || hi < lo || (n_vocab > 0 && hi >= n_vocab) ||
                    hi > std::numeric_limits<int32_t>::max()) {
                    err = "bias range: invalid token range '" + std::string(part) + "'";
                    return false;
                }
                if ((hi - lo + 1) > max_expand || static_cast<int64_t>(out.size()) + (hi - lo + 1) > max_expand * 2) {
                    err = "bias range: expansion limit exceeded";
                    return false;
                }
                out.reserve(out.size() + static_cast<size_t>(hi - lo + 1));
                for (int64_t id = lo; id <= hi; ++id) out.push_back(static_cast<int32_t>(id));
            }
        }
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return true;
}

inline BiasPhase parse_bias_phase(std::string_view s) {
    s = detail::trim(s);
    if (s == "after_think") return BiasPhase::AfterThink;
    if (s == "think_lite") return BiasPhase::ThinkLite;
    return BiasPhase::Always;
}

class BiasGroupRegistry {
public:
    // Args after "BIAS_DEF ": "<group> <default_penalty> <id_or_range,...|->"
    bool define_group(std::string_view args, int64_t n_vocab, std::string& group_out,
                      size_t& count_out, std::string& err) {
        std::string_view rest = detail::trim(args);
        std::string_view name_sv, pen_sv, ranges_sv;
        if (!detail::split_next_token(rest, name_sv) ||
            !detail::split_next_token(rest, pen_sv) ||
            !detail::split_next_token(rest, ranges_sv)) {
            err = "BIAS_DEF expects: BIAS_DEF <group> <penalty> <id_ranges|->";
            return false;
        }
        if (!detail::valid_group_name(name_sv)) {
            err = "BIAS_DEF: invalid group name '" + std::string(name_sv) + "'";
            return false;
        }
        float penalty = 0.0f;
        if (!detail::parse_f32(pen_sv, penalty) || penalty < -100.0f || penalty > 100.0f) {
            err = "BIAS_DEF: penalty out of range [-100, 100]";
            return false;
        }
        std::vector<int32_t> ids;
        if (!parse_id_ranges(ranges_sv, n_vocab, ids, err)) return false;

        BiasGroup g;
        g.name = std::string(name_sv);
        g.default_penalty = penalty;
        g.ids = std::move(ids);
        group_out = g.name;
        count_out = g.ids.size();
        groups_[g.name] = std::move(g);
        return true;
    }

    // Args after "BIAS_META ": "think_end=<id> fence=<ranges|-> bt1=<ranges|-> bt2=<ranges|->"
    bool define_meta(std::string_view args, int64_t n_vocab, std::string& err) {
        BiasMeta next = meta_;
        std::string_view rest = detail::trim(args);
        if (rest.empty()) {
            err = "BIAS_META expects key=value pairs";
            return false;
        }
        std::string_view tok;
        while (detail::split_next_token(rest, tok)) {
            const size_t eq = tok.find('=');
            if (eq == std::string_view::npos) {
                err = "BIAS_META: expected key=value, got '" + std::string(tok) + "'";
                return false;
            }
            const std::string_view k = tok.substr(0, eq);
            const std::string_view v = tok.substr(eq + 1);
            if (k == "think_end") {
                int64_t tid = -1;
                if (!detail::parse_i64(v, tid) || tid < -1 || (n_vocab > 0 && tid >= n_vocab) ||
                    tid > std::numeric_limits<int32_t>::max()) {
                    err = "BIAS_META: invalid think_end id '" + std::string(v) + "'";
                    return false;
                }
                next.think_end_id = static_cast<int32_t>(tid);
            } else if (k == "think_start") {
                int64_t tid = -1;
                if (!detail::parse_i64(v, tid) || tid < -1 || (n_vocab > 0 && tid >= n_vocab) ||
                    tid > std::numeric_limits<int32_t>::max()) {
                    err = "BIAS_META: invalid think_start id '" + std::string(v) + "'";
                    return false;
                }
                next.think_start_id = static_cast<int32_t>(tid);
            } else if (k == "ends_ja") {
                if (!parse_id_ranges(v, n_vocab, next.ends_ja_ids, err)) return false;
            } else if (k == "fence") {
                if (!parse_id_ranges(v, n_vocab, next.fence_ids, err)) return false;
            } else if (k == "bt1") {
                if (!parse_id_ranges(v, n_vocab, next.bt1_ids, err)) return false;
            } else if (k == "bt2") {
                if (!parse_id_ranges(v, n_vocab, next.bt2_ids, err)) return false;
            } else {
                err = "BIAS_META: unknown key '" + std::string(k) + "'";
                return false;
            }
        }
        meta_ = std::move(next);
        return true;
    }

    // Args after "BIAS_CTX ": "<penalty> <id_ranges|->" - the context-dependent (prev token ends in JA) penalty set.
    bool define_ctx_mask(std::string_view args, int64_t n_vocab, size_t& count_out, std::string& err) {
        std::string_view rest = detail::trim(args);
        std::string_view pen_sv, ranges_sv;
        if (!detail::split_next_token(rest, pen_sv) || !detail::split_next_token(rest, ranges_sv)) {
            err = "BIAS_CTX expects: BIAS_CTX <penalty> <id_ranges|->";
            return false;
        }
        float penalty = 0.0f;
        if (!detail::parse_f32(pen_sv, penalty) || penalty < -100.0f || penalty > 100.0f) {
            err = "BIAS_CTX: penalty out of range [-100, 100]";
            return false;
        }
        std::vector<int32_t> ids;
        if (!parse_id_ranges(ranges_sv, n_vocab, ids, err)) return false;
        ctx_ids_ = std::move(ids);
        ctx_default_penalty_ = penalty;
        count_out = ctx_ids_.size();
        return true;
    }

    // Per-request ctx bitmask: pen_spec = "" | "off" | "0" (off) | "default" | <float in [-100,100]>.
    // out_words = ceil(n_vocab/32) words, bit set = penalized id (allow_spec ids cleared).  Collapses to empty when inert.
    bool compose_request_ctx_mask(std::string_view pen_spec, std::string_view allow_spec, int64_t n_vocab,
                                  std::vector<uint32_t>& out_words, float& out_penalty, bool& has_ctx,
                                  std::string& err) const {
        has_ctx = false;
        out_penalty = 0.0f;
        out_words.clear();
        pen_spec = detail::trim(pen_spec);
        if (pen_spec.empty() || pen_spec == "off" || pen_spec == "0") return true;
        if (pen_spec == "default") {
            out_penalty = ctx_default_penalty_;
        } else {
            float pen = 0.0f;
            if (!detail::parse_f32(pen_spec, pen) || pen < -100.0f || pen > 100.0f) {
                err = "bias_ctx_pen: invalid penalty '" + std::string(pen_spec) + "'";
                return false;
            }
            out_penalty = pen;
        }
        if (ctx_ids_.empty() || out_penalty == 0.0f) {
            out_penalty = 0.0f;
            return true;
        }
        if (n_vocab <= 0) {
            err = "bias_ctx_pen: invalid vocabulary size";
            out_penalty = 0.0f;
            return false;
        }
        std::vector<int32_t> allow_ids;
        if (!parse_id_ranges(allow_spec, n_vocab, allow_ids, err)) {
            out_penalty = 0.0f;
            return false;
        }
        out_words.assign(static_cast<size_t>((n_vocab + 31) / 32), 0u);
        for (int32_t id : ctx_ids_) {
            if (id >= 0 && static_cast<int64_t>(id) < n_vocab)
                out_words[static_cast<size_t>(id) >> 5] |= 1u << (static_cast<unsigned>(id) & 31u);
        }
        for (int32_t id : allow_ids) {
            if (id >= 0 && static_cast<int64_t>(id) < n_vocab)
                out_words[static_cast<size_t>(id) >> 5] &= ~(1u << (static_cast<unsigned>(id) & 31u));
        }
        bool any = false;
        for (uint32_t w : out_words) {
            if (w != 0u) { any = true; break; }
        }
        if (!any) {
            out_words.clear();
            out_penalty = 0.0f;
            return true;
        }
        has_ctx = true;
        return true;
    }

    size_t ctx_count() const { return ctx_ids_.size(); }
    float ctx_default_penalty() const { return ctx_default_penalty_; }

    void clear() {
        groups_.clear();
        meta_.clear();
        ctx_ids_.clear();
        ctx_default_penalty_ = 0.0f;
    }

    bool empty() const { return groups_.empty(); }
    size_t group_count() const { return groups_.size(); }
    const BiasMeta& meta() const { return meta_; }

    const BiasGroup* find(const std::string& name) const {
        auto it = groups_.find(name);
        return it == groups_.end() ? nullptr : &it->second;
    }

    // Compose effective per-request logit_bias vector [n_vocab]:
    //  1) If groups_spec is empty -> pass through manual_bias untouched (has_guard_bias = false).
    //  2) Otherwise apply each requested group (resolving overlaps by stronger |penalty|),
    //     zero out allow_spec IDs, and overlay non-zero manual_bias entries with highest priority.
    //  3) If all entries are zero -> out_bias.clear(), has_guard_bias = false (0 overhead).
    bool compose_request_bias(std::string_view groups_spec, std::string_view allow_spec,
                              const std::vector<float>& manual_bias, int64_t n_vocab,
                              std::vector<float>& out_bias, bool& has_guard_bias, std::string& err) const {
        has_guard_bias = false;
        groups_spec = detail::trim(groups_spec);
        if (groups_spec.empty()) {
            out_bias = manual_bias;
            return true;
        }
        if (n_vocab <= 0) {
            err = "bias_groups: invalid vocabulary size";
            return false;
        }
        if (!manual_bias.empty() && manual_bias.size() != static_cast<size_t>(n_vocab)) {
            err = "bias_groups: manual logit_bias size mismatch";
            return false;
        }

        out_bias.assign(static_cast<size_t>(n_vocab), 0.0f);
        bool any_guard = false;

        size_t pos = 0;
        while (pos <= groups_spec.size()) {
            const size_t comma = groups_spec.find(',', pos);
            const std::string_view item = detail::trim((comma == std::string_view::npos)
                                                           ? groups_spec.substr(pos)
                                                           : groups_spec.substr(pos, comma - pos));
            if (!item.empty()) {
                const size_t colon = item.find(':');
                const std::string_view name_sv = (colon == std::string_view::npos) ? item : item.substr(0, colon);
                auto it = groups_.find(std::string(name_sv));
                if (it == groups_.end()) {
                    err = "bias_groups: unknown group '" + std::string(name_sv) + "'";
                    out_bias.clear();
                    return false;
                }
                float pen = it->second.default_penalty;
                if (colon != std::string_view::npos) {
                    const std::string_view pen_sv = item.substr(colon + 1);
                    if (!detail::parse_f32(pen_sv, pen) || pen < -100.0f || pen > 100.0f) {
                        err = "bias_groups: invalid penalty override '" + std::string(pen_sv) + "'";
                        out_bias.clear();
                        return false;
                    }
                }
                if (pen != 0.0f) {
                    for (int32_t id : it->second.ids) {
                        if (id >= 0 && static_cast<int64_t>(id) < n_vocab) {
                            float& dst = out_bias[static_cast<size_t>(id)];
                            if (dst == 0.0f || std::fabs(pen) > std::fabs(dst)) {
                                dst = pen;
                                any_guard = true;
                            }
                        }
                    }
                }
            }
            if (comma == std::string_view::npos) break;
            pos = comma + 1;
        }

        // Conversation whitelist exemptions (zero out guard penalties only; manual bias still wins below).
        std::vector<int32_t> allow_ids;
        if (!parse_id_ranges(allow_spec, n_vocab, allow_ids, err)) {
            out_bias.clear();
            return false;
        }
        for (int32_t id : allow_ids) {
            if (id >= 0 && static_cast<int64_t>(id) < n_vocab) out_bias[static_cast<size_t>(id)] = 0.0f;
        }

        // Check if any guard bias remains active after allow-list exemption.
        bool any_nonzero = false;
        if (any_guard) {
            for (float v : out_bias) {
                if (v != 0.0f) {
                    any_nonzero = true;
                    break;
                }
            }
        }
        has_guard_bias = any_nonzero;

        // Explicit user logit_bias overrides guard entries.
        if (!manual_bias.empty()) {
            for (size_t i = 0; i < manual_bias.size(); ++i) {
                if (manual_bias[i] != 0.0f) {
                    out_bias[i] = manual_bias[i];
                    any_nonzero = true;
                }
            }
        }

        if (!any_nonzero) {
            out_bias.clear();
            has_guard_bias = false;
        }
        return true;
    }

private:
    std::map<std::string, BiasGroup> groups_;
    BiasMeta meta_;
    float ctx_default_penalty_ = 0.0f;
    std::vector<int32_t> ctx_ids_;  // sorted, deduplicated
};

// Lightweight per-request state machine updated on committed tokens after each verify window.
class LangGuardPhaseTracker {
public:
    void reset_inactive() {
        active_req_ = false;
        meta_ = nullptr;
        bias_ = nullptr;
        in_think_ = false;
        in_code_block_ = false;
        code_exempt_ = false;
        backtick_run_ = 0;
        relax_run_ = 0;
        guard_hit_run_ = 0;
        auto_relaxed_ = false;
        phase_ = BiasPhase::Always;
        ctx_enabled_ = false;
        ctx_penalty_ = 0.0f;
    }

    void reset(const BiasMeta& meta, BiasPhase phase, bool code_exempt, int relax_run,
               const std::vector<float>* active_bias, bool ctx_enabled = false, float ctx_penalty = 0.0f) {
        ctx_enabled_ = ctx_enabled;
        ctx_penalty_ = ctx_penalty;
        active_req_ = (active_bias != nullptr && !active_bias->empty()) || (ctx_enabled && ctx_penalty != 0.0f);
        meta_ = &meta;
        bias_ = active_bias;
        phase_ = phase;
        in_think_ = active_req_ && (phase == BiasPhase::AfterThink || phase == BiasPhase::ThinkLite) &&
                    (meta.think_end_id >= 0);
        in_code_block_ = false;
        code_exempt_ = code_exempt;
        backtick_run_ = 0;
        relax_run_ = relax_run > 0 ? relax_run : 0;
        guard_hit_run_ = 0;
        auto_relaxed_ = false;
    }

    void on_token(int32_t tok) {
        if (!active_req_ || meta_ == nullptr) return;

        if (!in_think_ && meta_->think_start_id >= 0 && tok == meta_->think_start_id) {
            // <think> re-entry: suspended until the next </think> (only for requests that began in AfterThink mode).
            if ((phase_ == BiasPhase::AfterThink || phase_ == BiasPhase::ThinkLite) && meta_->think_end_id >= 0) {
                in_think_ = true;
                backtick_run_ = 0;
                guard_hit_run_ = 0;
                return;
            }
        }

        if (in_think_) {
            if (tok == meta_->think_end_id) {
                in_think_ = false;
                backtick_run_ = 0;
                guard_hit_run_ = 0;
            }
            return;
        }

        if (code_exempt_) {
            if (detail::contains_sorted(meta_->fence_ids, tok)) {
                in_code_block_ = !in_code_block_;
                backtick_run_ = 0;
                guard_hit_run_ = 0;
                return;
            } else if (detail::contains_sorted(meta_->bt2_ids, tok)) {
                backtick_run_ += 2;
                if (backtick_run_ >= 3) {
                    in_code_block_ = !in_code_block_;
                    backtick_run_ = 0;
                    guard_hit_run_ = 0;
                    return;
                }
            } else if (detail::contains_sorted(meta_->bt1_ids, tok)) {
                backtick_run_ += 1;
                if (backtick_run_ >= 3) {
                    in_code_block_ = !in_code_block_;
                    backtick_run_ = 0;
                    guard_hit_run_ = 0;
                    return;
                }
            } else {
                backtick_run_ = 0;
            }
        }

        if (in_code_block_) {
            guard_hit_run_ = 0;
            return;
        }

        if (!auto_relaxed_ && relax_run_ > 0 && bias_ != nullptr &&
            tok >= 0 && static_cast<size_t>(tok) < bias_->size()) {
            if ((*bias_)[static_cast<size_t>(tok)] < 0.0f) {
                ++guard_hit_run_;
                if (guard_hit_run_ >= relax_run_) auto_relaxed_ = true;
            } else {
                guard_hit_run_ = 0;
            }
        }
    }

    /// Wave 3c: a batch slot keeps a copy of the tracker beyond the request that made it; its auto-relax then reads the slot's
    /// own copy of the bias vector (the request's is gone).  The state machine itself is untouched.
    void rebind_bias(const std::vector<float>* active_bias) { bias_ = active_bias; }

    bool active_request() const { return active_req_; }
    bool in_think() const { return in_think_; }
    bool in_code_block() const { return in_code_block_; }
    bool auto_relaxed() const { return auto_relaxed_; }
    int guard_hit_run() const { return guard_hit_run_; }

    float active_scale() const {
        if (!active_req_ || in_code_block_ || auto_relaxed_) return 0.0f;
        if (in_think_) return (phase_ == BiasPhase::ThinkLite) ? 0.5f : 0.0f;
        return 1.0f;
    }

    bool ctx_active() const {
        return ctx_enabled_ && ctx_penalty_ != 0.0f && active_req_ && !in_think_ && !in_code_block_ && !auto_relaxed_;
    }
    float active_ctx_scale() const { return ctx_active() ? ctx_penalty_ : 0.0f; }

    bool token_ends_ja(int32_t tok) const { return meta_ != nullptr && detail::contains_sorted(meta_->ends_ja_ids, tok); }

    // Bit t set when window row t's input token (tokens[t]) ends in a JA character: row t then predicts the token after it.
    uint32_t compute_prev_ja_mask(const int32_t* tokens, int T) const {
        uint32_t m = 0u;
        if (tokens == nullptr) return m;
        for (int t = 0; t < T && t < 32; ++t) {
            if (token_ends_ja(tokens[t])) m |= (1u << t);
        }
        return m;
    }

private:
    bool active_req_ = false;
    const BiasMeta* meta_ = nullptr;
    const std::vector<float>* bias_ = nullptr;
    bool in_think_ = false;
    bool in_code_block_ = false;
    bool code_exempt_ = false;
    int backtick_run_ = 0;
    int relax_run_ = 0;
    int guard_hit_run_ = 0;
    bool auto_relaxed_ = false;
    BiasPhase phase_ = BiasPhase::Always;
    bool ctx_enabled_ = false;
    float ctx_penalty_ = 0.0f;
};

}  // namespace archi_own::lang_guard
