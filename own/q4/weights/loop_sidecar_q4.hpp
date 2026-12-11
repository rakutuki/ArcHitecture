// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
//
// own/q4/weights/loop_sidecar_q4.hpp - Wave 5b P1: Adaptive Looped Qwen4-35B-A3B sidecar (config, loader, pre-fold, CPU oracle).
// Pure C++20, header only, no SYCL / OS / engine include, zero third-party dependency (own strict JSON + SafeTensors reader).
// The math is Spec v2.1 section 3 (docs/research/02_ArcHitecture_Qwen4_Looped_Antigravity_Spec.md) and is the CPU oracle
// the GPU bridge kernels (own/q4/kernels/loop_bridge_b70.hpp) are checked against.
//
//   * LoopConfig        CLI-level configuration + the three env kill-switches
//                       (ARCHITEC_DISABLE_LOOP / _LOOP_FUSION / _LOOP_ADAPTIVE).
//   * LoopSidecarMeta   loop_sidecar.json (v3), flat or nested under "loop_config", strictly validated.
//   * SafeTensorsFile   .safetensors reader (F32 / BF16 / F16 only), every offset and byte length validated.
//   * LoopSidecarWeights  the pre-folded host image: per extra pass the gates are folded once at load time (tanh, the
//                       (p_idx, rem_idx) slot sum, 1 + w of the grouped norms); the BF16 matrices stay as stored.
//   * *_cpu             entry / mixer / hc_syndrome_l27 / LoopCD-Hidden reference math (FP32 with FP64 accumulation).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace archi_own::q4_loop {

// ---------------------------------------------------------------------------------------------------------------------
// Enums, names, parsers
// ---------------------------------------------------------------------------------------------------------------------

enum class LoopMode : int { Off = 0, Auto = 1, Fixed = 2 };
enum class LoopCacheMode : int { CommitP1 = 0, Isolated = 1 };
enum class LoopPrefillMode : int { Same = 0, Off = 1 };
enum class LoopCdRef : int { First = 0, Prev = 1 };

inline const char* loop_mode_name(LoopMode m) noexcept {
    switch (m) {
        case LoopMode::Off: return "off";
        case LoopMode::Auto: return "auto";
        case LoopMode::Fixed: return "fixed";
    }
    return "off";
}
inline const char* loop_cache_mode_name(LoopCacheMode m) noexcept { return m == LoopCacheMode::Isolated ? "isolated" : "commit_p1"; }
inline const char* loop_prefill_mode_name(LoopPrefillMode m) noexcept { return m == LoopPrefillMode::Off ? "off" : "same"; }
inline const char* loop_cd_ref_name(LoopCdRef r) noexcept { return r == LoopCdRef::Prev ? "prev" : "first"; }

inline bool parse_loop_mode(const std::string& s, LoopMode& out) noexcept {
    if (s == "off") out = LoopMode::Off;
    else if (s == "auto") out = LoopMode::Auto;
    else if (s == "fixed") out = LoopMode::Fixed;
    else return false;
    return true;
}
inline bool parse_loop_cache_mode(const std::string& s, LoopCacheMode& out) noexcept {
    if (s == "commit_p1") out = LoopCacheMode::CommitP1;
    else if (s == "isolated") out = LoopCacheMode::Isolated;
    else return false;
    return true;
}
inline bool parse_loop_prefill_mode(const std::string& s, LoopPrefillMode& out) noexcept {
    if (s == "same") out = LoopPrefillMode::Same;
    else if (s == "off") out = LoopPrefillMode::Off;
    else return false;
    return true;
}
inline bool parse_loop_cd_ref(const std::string& s, LoopCdRef& out) noexcept {
    if (s == "first") out = LoopCdRef::First;
    else if (s == "prev") out = LoopCdRef::Prev;
    else return false;
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// LoopConfig + kill-switches
// ---------------------------------------------------------------------------------------------------------------------

/// Environment lookup callback (nullptr result = unset).  Tests pass their own; the default is std::getenv.
using EnvGetter = const char* (*)(const char*);
inline const char* default_env_get(const char* name) noexcept { return std::getenv(name); }

namespace detail {
/// A kill-switch is on when the variable is set, non-empty and not "0".
inline bool env_flag(EnvGetter g, const char* name) noexcept {
    if (g == nullptr) g = default_env_get;
    const char* v = g(name);
    return v != nullptr && *v != '\0' && !(v[0] == '0' && v[1] == '\0');
}
}  // namespace detail

struct LoopConfig {
    std::string adapter_path;   ///< empty = the loop is disabled (0 B, stock 0-ULP path)
    LoopMode mode = LoopMode::Off;
    int max_passes = 3;         ///< valid 1..3
    float tau_p1 = 2.536153f;
    float tau_p2 = 2.607781f;
    LoopCacheMode cache_mode = LoopCacheMode::CommitP1;
    LoopPrefillMode prefill_mode = LoopPrefillMode::Same;
    float cd_omega = 0.0f;
    LoopCdRef cd_ref = LoopCdRef::First;
    bool cd_rms_match = true;
    bool cd_per_stream = true;

    /// ARCHITEC_DISABLE_LOOP=1: force T=1 (Off, 1 pass, inactive).
    static bool loop_disabled(EnvGetter g = default_env_get) noexcept { return detail::env_flag(g, "ARCHITEC_DISABLE_LOOP"); }
    /// ARCHITEC_DISABLE_LOOP_FUSION=1: use the simple unfused reference bridge kernels.
    static bool fusion_disabled(EnvGetter g = default_env_get) noexcept { return detail::env_flag(g, "ARCHITEC_DISABLE_LOOP_FUSION"); }
    /// ARCHITEC_DISABLE_LOOP_ADAPTIVE=1: no early exit (Auto becomes Fixed).
    static bool adaptive_disabled(EnvGetter g = default_env_get) noexcept { return detail::env_flag(g, "ARCHITEC_DISABLE_LOOP_ADAPTIVE"); }

    bool passes_valid() const noexcept { return max_passes >= 1 && max_passes <= 3; }

    LoopMode effective_mode(EnvGetter g = default_env_get) const noexcept {
        if (adapter_path.empty() || loop_disabled(g)) return LoopMode::Off;
        if (mode == LoopMode::Auto && adaptive_disabled(g)) return LoopMode::Fixed;
        return mode;
    }
    int effective_passes(EnvGetter g = default_env_get) const noexcept {
        if (effective_mode(g) == LoopMode::Off) return 1;
        return std::min(3, std::max(1, max_passes));
    }
    /// True when bridge kernels, sidecar weights and snapshot buffers are needed at all.
    bool is_active(EnvGetter g = default_env_get) const noexcept {
        return !adapter_path.empty() && effective_mode(g) != LoopMode::Off && effective_passes(g) > 1;
    }
    bool active(EnvGetter g = default_env_get) const noexcept { return is_active(g); }
};

/// Builds a LoopConfig from the CLI option strings (cli_options_b70.hpp Options::loop_*).  False + err on a bad value.
inline bool make_loop_config(const std::string& adapter, const std::string& mode, int passes, float tau1, float tau2,
                             const std::string& cache_mode, const std::string& prefill, float cd_omega,
                             const std::string& cd_ref, LoopConfig& out, std::string& err) {
    LoopConfig c;
    c.adapter_path = adapter;
    if (!parse_loop_mode(mode, c.mode)) { err = "loop mode must be off, auto or fixed, got '" + mode + "'"; return false; }
    if (passes < 1 || passes > 3) { err = "loop passes must be 1..3"; return false; }
    c.max_passes = passes;
    if (!std::isfinite(tau1) || !std::isfinite(tau2)) { err = "loop tau must be finite"; return false; }
    c.tau_p1 = tau1;
    c.tau_p2 = tau2;
    if (!parse_loop_cache_mode(cache_mode, c.cache_mode)) { err = "loop cache mode must be commit_p1 or isolated"; return false; }
    if (!parse_loop_prefill_mode(prefill, c.prefill_mode)) { err = "loop prefill must be same or off"; return false; }
    if (!std::isfinite(cd_omega)) { err = "loopcd omega must be finite"; return false; }
    c.cd_omega = cd_omega;
    if (!parse_loop_cd_ref(cd_ref, c.cd_ref)) { err = "loopcd ref must be first or prev"; return false; }
    out = c;
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// Minimal strict JSON (RFC 8259 subset: no comments, no trailing commas, no trailing garbage)
// ---------------------------------------------------------------------------------------------------------------------

struct JsonValue {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool b = false;
    double num = 0.0;
    bool is_uint = false;   ///< a non-negative integer literal that fits in uint64 (no fraction / exponent)
    uint64_t u = 0;
    bool is_int = false;    ///< an integer literal that fits in int64
    int64_t i = 0;
    std::string str;
    std::vector<JsonValue> arr;
    std::vector<std::string> keys;   ///< Object: keys[k] <-> vals[k]
    std::vector<JsonValue> vals;

    const JsonValue* find(const std::string& key) const {
        if (type != Type::Object) return nullptr;
        for (size_t k = 0; k < keys.size(); ++k)
            if (keys[k] == key) return &vals[k];
        return nullptr;
    }
};

class JsonParser {
public:
    JsonParser(const char* b, const char* e) : begin_(b), p_(b), end_(e) {}

    bool parse(JsonValue& out, std::string& err) {
        skip_ws();
        if (!value(out, 0)) { err = err_; return false; }
        skip_ws();
        if (p_ != end_) { err = "json: trailing characters at offset " + std::to_string(p_ - begin_); return false; }
        return true;
    }

private:
    static constexpr int kMaxDepth = 64;
    const char* begin_;
    const char* p_;
    const char* end_;
    std::string err_;

    bool fail(const std::string& m) {
        err_ = "json: " + m + " at offset " + std::to_string(p_ - begin_);
        return false;
    }
    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_;
    }
    bool literal(const char* lit) {
        const size_t n = std::strlen(lit);
        if ((size_t) (end_ - p_) < n || std::memcmp(p_, lit, n) != 0) return fail("bad literal");
        p_ += n;
        return true;
    }
    static void put_utf8(std::string& s, uint32_t cp) {
        if (cp < 0x80) s += (char) cp;
        else if (cp < 0x800) { s += (char) (0xC0 | (cp >> 6)); s += (char) (0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) { s += (char) (0xE0 | (cp >> 12)); s += (char) (0x80 | ((cp >> 6) & 0x3F)); s += (char) (0x80 | (cp & 0x3F)); }
        else { s += (char) (0xF0 | (cp >> 18)); s += (char) (0x80 | ((cp >> 12) & 0x3F)); s += (char) (0x80 | ((cp >> 6) & 0x3F)); s += (char) (0x80 | (cp & 0x3F)); }
    }
    bool hex4(uint32_t& v) {
        if (end_ - p_ < 4) return fail("short \\u escape");
        v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = *p_++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t) (c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t) (c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t) (c - 'A' + 10);
            else return fail("bad \\u escape");
        }
        return true;
    }
    bool string_lit(std::string& out) {
        if (p_ >= end_ || *p_ != '"') return fail("expected string");
        ++p_;
        out.clear();
        while (true) {
            if (p_ >= end_) return fail("unterminated string");
            const unsigned char c = (unsigned char) *p_++;
            if (c == '"') return true;
            if (c < 0x20) return fail("control character in string");
            if (c != '\\') { out += (char) c; continue; }
            if (p_ >= end_) return fail("unterminated escape");
            const char e = *p_++;
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!hex4(cp)) return false;
                    if (cp >= 0xD800 && cp < 0xDC00) {
                        if (end_ - p_ < 2 || p_[0] != '\\' || p_[1] != 'u') return fail("lone surrogate");
                        p_ += 2;
                        uint32_t lo = 0;
                        if (!hex4(lo)) return false;
                        if (lo < 0xDC00 || lo > 0xDFFF) return fail("bad surrogate pair");
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        return fail("lone surrogate");
                    }
                    put_utf8(out, cp);
                    break;
                }
                default: return fail("bad escape");
            }
        }
    }
    bool number(JsonValue& out) {
        const char* s = p_;
        bool neg = false, frac_exp = false;
        if (p_ < end_ && *p_ == '-') { neg = true; ++p_; }
        if (p_ >= end_ || *p_ < '0' || *p_ > '9') return fail("bad number");
        if (*p_ == '0') ++p_;
        else while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        const char* int_end = p_;
        if (p_ < end_ && *p_ == '.') {
            frac_exp = true;
            ++p_;
            if (p_ >= end_ || *p_ < '0' || *p_ > '9') return fail("bad fraction");
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            frac_exp = true;
            ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            if (p_ >= end_ || *p_ < '0' || *p_ > '9') return fail("bad exponent");
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        const std::string tok(s, p_);
        out.type = JsonValue::Type::Number;
        out.num = std::strtod(tok.c_str(), nullptr);
        if (!frac_exp) {
            uint64_t mag = 0;
            bool over = false;
            for (const char* q = s + (neg ? 1 : 0); q < int_end; ++q) {
                const uint64_t d = (uint64_t) (*q - '0');
                if (mag > (std::numeric_limits<uint64_t>::max() - d) / 10) { over = true; break; }
                mag = mag * 10 + d;
            }
            if (!over) {
                if (!neg) {
                    out.is_uint = true;
                    out.u = mag;
                    if (mag <= (uint64_t) std::numeric_limits<int64_t>::max()) { out.is_int = true; out.i = (int64_t) mag; }
                } else if (mag <= (uint64_t) std::numeric_limits<int64_t>::max()) {
                    out.is_int = true;
                    out.i = -(int64_t) mag;
                }
            }
        }
        return true;
    }
    bool value(JsonValue& out, int depth) {
        if (depth > kMaxDepth) return fail("nesting too deep");
        if (p_ >= end_) return fail("unexpected end");
        const char c = *p_;
        if (c == '{') {
            ++p_;
            out.type = JsonValue::Type::Object;
            skip_ws();
            if (p_ < end_ && *p_ == '}') { ++p_; return true; }
            while (true) {
                skip_ws();
                std::string key;
                if (!string_lit(key)) return false;
                skip_ws();
                if (p_ >= end_ || *p_ != ':') return fail("expected ':'");
                ++p_;
                skip_ws();
                JsonValue v;
                if (!value(v, depth + 1)) return false;
                out.keys.push_back(std::move(key));
                out.vals.push_back(std::move(v));
                skip_ws();
                if (p_ >= end_) return fail("unterminated object");
                if (*p_ == ',') { ++p_; continue; }
                if (*p_ == '}') { ++p_; return true; }
                return fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            ++p_;
            out.type = JsonValue::Type::Array;
            skip_ws();
            if (p_ < end_ && *p_ == ']') { ++p_; return true; }
            while (true) {
                skip_ws();
                JsonValue v;
                if (!value(v, depth + 1)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (p_ >= end_) return fail("unterminated array");
                if (*p_ == ',') { ++p_; continue; }
                if (*p_ == ']') { ++p_; return true; }
                return fail("expected ',' or ']'");
            }
        }
        if (c == '"') { out.type = JsonValue::Type::String; return string_lit(out.str); }
        if (c == 't') { out.type = JsonValue::Type::Bool; out.b = true; return literal("true"); }
        if (c == 'f') { out.type = JsonValue::Type::Bool; out.b = false; return literal("false"); }
        if (c == 'n') { out.type = JsonValue::Type::Null; return literal("null"); }
        if (c == '-' || (c >= '0' && c <= '9')) return number(out);
        return fail("unexpected character");
    }
};

inline bool parse_json(const std::string& text, JsonValue& out, std::string& err) {
    out = JsonValue{};
    JsonParser p(text.data(), text.data() + text.size());
    return p.parse(out, err);
}

// ---------------------------------------------------------------------------------------------------------------------
// loop_sidecar.json (v3)
// ---------------------------------------------------------------------------------------------------------------------

struct LoopSidecarMeta {
    int version = 3;
    int t_max = 3;
    int core_start = 12;
    int core_end = 28;
    int num_passes = 3;
    int max_trained_passes = 3;
    int hc_count = 4;
    int hidden_size = 2048;
    int entry_rank = 128;
    int mixer_rank = 128;
    int lora_rank = 0;
    int coda_lora_rank = 0;
    bool per_pass_conditioning = true;
    bool delta_rms_match = true;
    std::string s_hat_mode = "rms_match";
    std::string mixer_source = "core_exit";
    std::vector<int> mixer_layers = {15, 19, 23, 27};
    float loop_cd_omega = 0.0f;
    std::string loop_cd_ref = "first";
    bool loop_cd_rms_match = true;
    std::string loop_cd_rms_mode = "per_stream";
};

namespace detail {

struct MetaReader {
    const JsonValue* cfg = nullptr;    // "loop_config" when present and an object, else the root
    const JsonValue* root = nullptr;
    std::string err;

    const JsonValue* get(const char* key) const {
        if (const JsonValue* v = cfg->find(key)) return v;
        if (cfg != root) return root->find(key);
        return nullptr;
    }
    bool read_int(const char* key, int& dst) {
        const JsonValue* v = get(key);
        if (v == nullptr) return true;
        if (v->type != JsonValue::Type::Number || !v->is_int || v->i < std::numeric_limits<int>::min() || v->i > std::numeric_limits<int>::max()) {
            err = std::string("loop_sidecar.json: '") + key + "' must be an integer";
            return false;
        }
        dst = (int) v->i;
        return true;
    }
    bool read_bool(const char* key, bool& dst) {
        const JsonValue* v = get(key);
        if (v == nullptr) return true;
        if (v->type != JsonValue::Type::Bool) { err = std::string("loop_sidecar.json: '") + key + "' must be a boolean"; return false; }
        dst = v->b;
        return true;
    }
    bool read_str(const char* key, std::string& dst) {
        const JsonValue* v = get(key);
        if (v == nullptr) return true;
        if (v->type != JsonValue::Type::String) { err = std::string("loop_sidecar.json: '") + key + "' must be a string"; return false; }
        dst = v->str;
        return true;
    }
    bool read_float(const char* key, float& dst) {
        const JsonValue* v = get(key);
        if (v == nullptr) return true;
        if (v->type != JsonValue::Type::Number || !std::isfinite(v->num)) { err = std::string("loop_sidecar.json: '") + key + "' must be a finite number"; return false; }
        dst = (float) v->num;
        return true;
    }
};

}  // namespace detail

/// Parses loop_sidecar.json (flat or nested under "loop_config"); missing keys keep the v3 defaults.
inline bool parse_loop_sidecar_json(const std::string& text, LoopSidecarMeta& out, std::string& err) {
    JsonValue root;
    if (!parse_json(text, root, err)) return false;
    if (root.type != JsonValue::Type::Object) { err = "loop_sidecar.json: top level must be an object"; return false; }
    detail::MetaReader r;
    r.root = &root;
    r.cfg = &root;
    if (const JsonValue* lc = root.find("loop_config")) {
        if (lc->type != JsonValue::Type::Object) { err = "loop_sidecar.json: 'loop_config' must be an object"; return false; }
        r.cfg = lc;
    }
    LoopSidecarMeta m;
    const bool ok = r.read_int("version", m.version) && r.read_int("t_max", m.t_max) && r.read_int("core_start", m.core_start) &&
                    r.read_int("core_end", m.core_end) && r.read_int("num_passes", m.num_passes) &&
                    r.read_int("max_trained_passes", m.max_trained_passes) && r.read_int("hc_count", m.hc_count) &&
                    r.read_int("hidden_size", m.hidden_size) && r.read_int("entry_rank", m.entry_rank) &&
                    r.read_int("mixer_rank", m.mixer_rank) && r.read_int("lora_rank", m.lora_rank) &&
                    r.read_int("coda_lora_rank", m.coda_lora_rank) && r.read_bool("per_pass_conditioning", m.per_pass_conditioning) &&
                    r.read_bool("delta_rms_match", m.delta_rms_match) && r.read_str("s_hat_mode", m.s_hat_mode) &&
                    r.read_str("mixer_source", m.mixer_source) && r.read_float("loop_cd_omega", m.loop_cd_omega) &&
                    r.read_str("loop_cd_ref", m.loop_cd_ref) && r.read_bool("loop_cd_rms_match", m.loop_cd_rms_match) &&
                    r.read_str("loop_cd_rms_mode", m.loop_cd_rms_mode);
    if (!ok) { err = r.err; return false; }
    if (const JsonValue* ml = r.get("mixer_layers")) {
        if (ml->type != JsonValue::Type::Array) { err = "loop_sidecar.json: 'mixer_layers' must be an array"; return false; }
        m.mixer_layers.clear();
        for (const JsonValue& e : ml->arr) {
            if (e.type != JsonValue::Type::Number || !e.is_int || e.i < 0 || e.i > 1000000) {
                err = "loop_sidecar.json: 'mixer_layers' entries must be non-negative integers";
                return false;
            }
            m.mixer_layers.push_back((int) e.i);
        }
    }
    if (m.hc_count != 4) { err = "loop_sidecar.json: hc_count must be 4"; return false; }
    if (m.hidden_size != 2048) { err = "loop_sidecar.json: hidden_size must be 2048"; return false; }
    if (m.core_start != 12 || m.core_end != 28) { err = "loop_sidecar.json: the core window must be layers 12..28"; return false; }
    if (m.entry_rank <= 0 || m.entry_rank > 8192) { err = "loop_sidecar.json: entry_rank must be in 1..8192"; return false; }
    if (m.mixer_rank <= 0 || m.mixer_rank > 8192) { err = "loop_sidecar.json: mixer_rank must be in 1..8192"; return false; }
    if (m.lora_rank != 0) { err = "loop_sidecar.json: lora_rank must be 0 (LoRA sidecars are not supported)"; return false; }
    if (m.coda_lora_rank != 0) { err = "loop_sidecar.json: coda_lora_rank must be 0 (LoRA sidecars are not supported)"; return false; }
    if (m.max_trained_passes < 1) { err = "loop_sidecar.json: max_trained_passes must be >= 1"; return false; }
    if (m.mixer_layers.empty()) { err = "loop_sidecar.json: mixer_layers must not be empty"; return false; }
    if (m.mixer_layers.size() > 4) { err = "loop_sidecar.json: at most 4 mixer layers are supported"; return false; }
    for (size_t a = 0; a < m.mixer_layers.size(); ++a) {
        if (m.mixer_layers[a] < m.core_start || m.mixer_layers[a] >= m.core_end) {
            err = "loop_sidecar.json: mixer_layers must lie in [core_start, core_end)";
            return false;
        }
        for (size_t b = 0; b < a; ++b)
            if (m.mixer_layers[a] == m.mixer_layers[b]) { err = "loop_sidecar.json: duplicate mixer layer"; return false; }
    }
    if (m.s_hat_mode != "rms_match" && m.s_hat_mode != "mul_ref_rms") { err = "loop_sidecar.json: s_hat_mode must be rms_match or mul_ref_rms"; return false; }
    if (m.mixer_source != "core_exit") { err = "loop_sidecar.json: mixer_source must be core_exit"; return false; }
    if (m.loop_cd_ref != "first" && m.loop_cd_ref != "prev") { err = "loop_sidecar.json: loop_cd_ref must be first or prev"; return false; }
    if (m.loop_cd_rms_mode != "per_stream" && m.loop_cd_rms_mode != "global") { err = "loop_sidecar.json: loop_cd_rms_mode must be per_stream or global"; return false; }
    out = std::move(m);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// BF16 / F16 helpers
// ---------------------------------------------------------------------------------------------------------------------

inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

/// Round-to-nearest-even; NaN stays a (quiet) NaN.
inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) (((u >> 16) & 0x8000u) | 0x7fc0u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t) (u >> 16);
}

inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t man = h & 0x3ffu;
    uint32_t u;
    if (exp == 0) {
        if (man == 0) u = sign;
        else {
            int e = -1;
            do { ++e; man <<= 1; } while ((man & 0x400u) == 0);
            u = sign | (uint32_t) (127 - 15 - e) << 23 | (man & 0x3ffu) << 13;
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | man << 13;
    } else {
        u = sign | (exp + 127 - 15) << 23 | man << 13;
    }
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// ---------------------------------------------------------------------------------------------------------------------
// SafeTensors
// ---------------------------------------------------------------------------------------------------------------------

struct SafeTensorEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off_begin = 0;
    uint64_t off_end = 0;
    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
};

struct SafeTensorsFile {
    uint64_t data_base = 0;    ///< 8 + header_len: the first byte of the tensor data
    uint64_t file_size = 0;
    std::unordered_map<std::string, SafeTensorEntry> tensors;
    std::vector<uint8_t> raw;   ///< the whole file

    const SafeTensorEntry* find(const std::string& name) const {
        const auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
    const uint8_t* data(const SafeTensorEntry& e) const { return raw.data() + data_base + e.off_begin; }
};

inline int safetensor_elem_bytes(const std::string& dtype) noexcept {
    if (dtype == "F32") return 4;
    if (dtype == "BF16" || dtype == "F16") return 2;
    return 0;
}

inline uint64_t read_le_u64(const uint8_t* p) noexcept {
    uint64_t v = 0;
    for (int k = 7; k >= 0; --k) v = (v << 8) | p[k];
    return v;
}

/// Reads and validates a .safetensors file (F32 / BF16 / F16 tensors only).
inline bool load_safetensors_file(const std::string& path, SafeTensorsFile& out, std::string& err) {
    out = SafeTensorsFile{};
    std::error_code ec;
    if (!std::filesystem::is_regular_file(std::filesystem::path(path), ec)) { err = "safetensors: not a file: " + path; return false; }
    const uint64_t size = (uint64_t) std::filesystem::file_size(std::filesystem::path(path), ec);
    if (ec) { err = "safetensors: cannot stat " + path; return false; }
    if (size < 8) { err = "safetensors: file shorter than 8 bytes"; return false; }
    if (size > (1ull << 32)) { err = "safetensors: file larger than 4 GiB is not a loop sidecar"; return false; }
    std::ifstream in(path, std::ios::binary);
    if (!in) { err = "safetensors: cannot open " + path; return false; }
    out.raw.resize((size_t) size);
    in.read(reinterpret_cast<char*>(out.raw.data()), (std::streamsize) size);
    if (!in || (uint64_t) in.gcount() != size) { err = "safetensors: short read"; out = SafeTensorsFile{}; return false; }
    out.file_size = size;
    const uint64_t header_len = read_le_u64(out.raw.data());
    if (header_len == 0 || header_len > 64ull * 1024 * 1024 || 8 + header_len > size) {
        err = "safetensors: bad header length " + std::to_string(header_len);
        out = SafeTensorsFile{};
        return false;
    }
    out.data_base = 8 + header_len;
    const uint64_t data_size = size - out.data_base;
    JsonValue hdr;
    std::string jerr;
    {
        JsonParser jp(reinterpret_cast<const char*>(out.raw.data()) + 8, reinterpret_cast<const char*>(out.raw.data()) + 8 + header_len);
        if (!jp.parse(hdr, jerr)) { err = "safetensors header: " + jerr; out = SafeTensorsFile{}; return false; }
    }
    if (hdr.type != JsonValue::Type::Object) { err = "safetensors: header is not an object"; out = SafeTensorsFile{}; return false; }
    for (size_t k = 0; k < hdr.keys.size(); ++k) {
        const std::string& name = hdr.keys[k];
        if (name == "__metadata__") continue;
        const JsonValue& t = hdr.vals[k];
        auto bad = [&](const char* what) {
            err = "safetensors: tensor '" + name + "': " + what;
            out = SafeTensorsFile{};
            return false;
        };
        if (t.type != JsonValue::Type::Object) return bad("entry is not an object");
        const JsonValue* dt = t.find("dtype");
        const JsonValue* sh = t.find("shape");
        const JsonValue* of = t.find("data_offsets");
        if (dt == nullptr || dt->type != JsonValue::Type::String) return bad("missing dtype");
        if (sh == nullptr || sh->type != JsonValue::Type::Array) return bad("missing shape");
        if (of == nullptr || of->type != JsonValue::Type::Array || of->arr.size() != 2) return bad("missing data_offsets");
        const int eb = safetensor_elem_bytes(dt->str);
        if (eb == 0) return bad("unsupported dtype (only F32, BF16, F16)");
        SafeTensorEntry e;
        e.dtype = dt->str;
        uint64_t numel = 1;
        for (const JsonValue& d : sh->arr) {
            if (d.type != JsonValue::Type::Number || !d.is_int || d.i < 0) return bad("bad shape");
            if (d.i != 0 && numel > (1ull << 40) / (uint64_t) d.i) return bad("shape too large");
            numel *= (uint64_t) d.i;
            e.shape.push_back(d.i);
        }
        const JsonValue& o0 = of->arr[0];
        const JsonValue& o1 = of->arr[1];
        if (!o0.is_uint || !o1.is_uint) return bad("bad data_offsets");
        e.off_begin = o0.u;
        e.off_end = o1.u;
        if (e.off_begin > e.off_end) return bad("data_offsets begin > end");
        if (e.off_end > data_size) return bad("data_offsets exceed the file");
        if (e.off_end - e.off_begin != numel * (uint64_t) eb) return bad("byte length does not match shape and dtype");
        if (!out.tensors.emplace(name, std::move(e)).second) return bad("duplicate name");
    }
    return true;
}

/// Directory: loop_sidecar.safetensors (+ loop_sidecar.json).  File: *.safetensors (+ the sibling .json of the same stem).
/// json_path stays empty when the json is absent (the v3 defaults then apply).
inline bool resolve_loop_adapter_paths(const std::string& input_path, std::string& safetensors_path, std::string& json_path, std::string& err) {
    namespace fs = std::filesystem;
    const std::string input = input_path;   // a caller may pass one of the output strings as the input
    safetensors_path.clear();
    json_path.clear();
    if (input.empty()) { err = "loop adapter path is empty"; return false; }
    std::error_code ec;
    const fs::path in(input);
    if (fs::is_directory(in, ec)) {
        const fs::path st = in / "loop_sidecar.safetensors";
        if (!fs::is_regular_file(st, ec)) { err = "loop adapter: " + st.string() + " not found"; return false; }
        safetensors_path = st.string();
        const fs::path js = in / "loop_sidecar.json";
        if (fs::is_regular_file(js, ec)) json_path = js.string();
        return true;
    }
    if (fs::is_regular_file(in, ec)) {
        if (in.extension() != ".safetensors") { err = "loop adapter: a file must be a .safetensors, got " + input; return false; }
        safetensors_path = in.string();
        fs::path js = in;
        js.replace_extension(".json");
        if (fs::is_regular_file(js, ec)) json_path = js.string();
        return true;
    }
    err = "loop adapter: path not found: " + input;
    return false;
}

// ---------------------------------------------------------------------------------------------------------------------
// Pre-folded host weights
// ---------------------------------------------------------------------------------------------------------------------

struct EntryPassGates {
    std::vector<float> gs_tanh;   ///< [8192] tanh(g_state_base + g_state_pass[pi] + g_state_rem[ri])
    std::vector<float> gm_eff;    ///< [8192] delta_rms_match ? tanh(gm) : gm
};

struct LoopSidecarWeights {
    static constexpr int kHc = 4;
    static constexpr int kHidden = 2048;
    static constexpr int kStreamDim = 8192;   ///< kHc * kHidden
    static constexpr int kMaxExtraPasses = 2;
    static constexpr int kMaxMixers = 4;

    int n_extra_passes = 0;   ///< 1 for T_fold = 2, 2 for T_fold = 3
    int entry_rank = 128;
    int mixer_rank = 128;
    bool delta_rms_match = true;
    bool s_hat_mul_ref_rms = false;

    // shared entry weights
    std::vector<float> entry_norm_s_1pw;    ///< [8192] 1 + w
    std::vector<float> entry_norm_a_1pw;    ///< [8192] 1 + w
    std::vector<uint16_t> entry_a_bf16;     ///< [entry_rank, 16384] as stored
    std::vector<uint16_t> entry_b_bf16;     ///< [8192, entry_rank] as stored
    EntryPassGates entry_pass[kMaxExtraPasses];

    struct MixerPassGates {
        std::vector<float> g_eff;    ///< [8192]
        std::vector<float> dk_eff;   ///< [8192]
    };
    struct MixerSlot {
        int layer_idx = -1;
        std::vector<float> norm_1pw;       ///< [8192] 1 + w
        std::vector<uint16_t> mix_a_bf16;  ///< [mixer_rank, 8192]
        std::vector<uint16_t> mix_b_bf16;  ///< [8192, mixer_rank]
        MixerPassGates pass[kMaxExtraPasses];
    };
    int n_mixers = 0;
    MixerSlot mixers[kMaxMixers];

    int find_mixer_slot(int layer_idx) const {
        for (int s = 0; s < n_mixers; ++s)
            if (mixers[s].layer_idx == layer_idx) return s;
        return -1;
    }
    bool loaded() const noexcept { return n_extra_passes > 0; }

    /// Host bytes held (diagnostics).
    size_t host_bytes() const {
        size_t b = (entry_norm_s_1pw.size() + entry_norm_a_1pw.size()) * 4 + (entry_a_bf16.size() + entry_b_bf16.size()) * 2;
        for (const auto& p : entry_pass) b += (p.gs_tanh.size() + p.gm_eff.size()) * 4;
        for (int s = 0; s < n_mixers; ++s) {
            b += mixers[s].norm_1pw.size() * 4 + (mixers[s].mix_a_bf16.size() + mixers[s].mix_b_bf16.size()) * 2;
            for (const auto& p : mixers[s].pass) b += (p.g_eff.size() + p.dk_eff.size()) * 4;
        }
        return b;
    }
};

namespace detail {

inline const SafeTensorEntry* find_any(const SafeTensorsFile& f, const std::string& prefix, const std::string& base) {
    if (const SafeTensorEntry* e = f.find(prefix + "." + base + ".weight")) return e;
    return f.find(prefix + "." + base);
}

inline bool tensor_f32(const SafeTensorsFile& f, const SafeTensorEntry& e, std::vector<float>& out) {
    const int64_t n = e.numel();
    out.assign((size_t) n, 0.0f);
    const uint8_t* p = f.data(e);
    if (e.dtype == "F32") {
        if (n > 0) std::memcpy(out.data(), p, (size_t) n * 4);
    } else if (e.dtype == "BF16") {
        for (int64_t k = 0; k < n; ++k) { uint16_t b; std::memcpy(&b, p + 2 * k, 2); out[(size_t) k] = bf16_to_f32(b); }
    } else if (e.dtype == "F16") {
        for (int64_t k = 0; k < n; ++k) { uint16_t h; std::memcpy(&h, p + 2 * k, 2); out[(size_t) k] = f16_to_f32(h); }
    } else {
        return false;
    }
    for (float v : out)
        if (!std::isfinite(v)) return false;
    return true;
}

/// BF16 bits: BF16 sources are copied bit-exactly, F32 / F16 are rounded to nearest even.
inline bool tensor_bf16(const SafeTensorsFile& f, const SafeTensorEntry& e, std::vector<uint16_t>& out) {
    const int64_t n = e.numel();
    out.assign((size_t) n, 0);
    const uint8_t* p = f.data(e);
    if (e.dtype == "BF16") {
        if (n > 0) std::memcpy(out.data(), p, (size_t) n * 2);
        for (uint16_t b : out)
            if ((b & 0x7f80u) == 0x7f80u) return false;   // inf / NaN
        return true;
    }
    std::vector<float> tmp;
    if (!tensor_f32(f, e, tmp)) return false;
    for (int64_t k = 0; k < n; ++k) out[(size_t) k] = f32_to_bf16(tmp[(size_t) k]);
    return true;
}

}  // namespace detail

/// Loads the sidecar behind `adapter_path` (file or directory) and folds it for a pass budget of `t_fold` (1..3): the
/// per-extra-pass gates use the (p_idx, rem_idx) slots of Spec v2.1 section 3.3.  t_fold <= 1 reads nothing (0 B).
inline bool load_and_prefold_loop_sidecar(const std::string& adapter_path, int t_fold, LoopSidecarWeights& out, std::string& err) {
    using W = LoopSidecarWeights;
    out = W{};
    if (t_fold <= 1) return true;
    if (t_fold > 3) { err = "loop sidecar: t_fold must be 1..3"; return false; }

    std::string st_path, js_path;
    if (!resolve_loop_adapter_paths(adapter_path, st_path, js_path, err)) return false;
    LoopSidecarMeta meta;
    if (!js_path.empty()) {
        std::ifstream in(js_path, std::ios::binary);
        if (!in) { err = "loop sidecar: cannot open " + js_path; return false; }
        const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        if (!parse_loop_sidecar_json(text, meta, err)) return false;
    }
    if (t_fold > meta.t_max && meta.t_max >= 1) { err = "loop sidecar: t_fold exceeds the sidecar's t_max"; return false; }
    SafeTensorsFile f;
    if (!load_safetensors_file(st_path, f, err)) return false;

    // Spec 3.1: legacy (core_steps.*) checkpoints store the norm weight as the full multiplier (one_plus_w = w), the
    // canonical workspace_entry.* / cross_pass_mixers.* ones store the offset (one_plus_w = 1 + w).
    bool legacy = false;
    for (const auto& kv : f.tensors)
        if (kv.first.rfind("core_steps.", 0) == 0) { legacy = true; break; }

    constexpr int S = W::kStreamDim;
    auto fail = [&](const std::string& m) { err = "loop sidecar: " + m; out = W{}; return false; };
    auto need = [&](const std::string& prefix, const std::string& base) -> const SafeTensorEntry* {
        return detail::find_any(f, prefix, base);
    };
    auto read_vec = [&](const std::string& prefix, const std::string& base, int64_t numel_mult_of, std::vector<float>& v, int& slots) -> bool {
        const SafeTensorEntry* e = need(prefix, base);
        if (e == nullptr) return fail("missing tensor " + prefix + "." + base);
        const int64_t n = e->numel();
        if (n <= 0 || n % numel_mult_of != 0) return fail("bad size of tensor " + prefix + "." + base);
        if (!detail::tensor_f32(f, *e, v)) return fail("tensor " + prefix + "." + base + " has non-finite values");
        slots = (int) (n / numel_mult_of);
        return true;
    };
    auto read_norm_named = [&](const std::string& prefix, const std::string& base, std::vector<float>& one_plus_w) -> bool {
        const SafeTensorEntry* e = need(prefix, base);
        if (e == nullptr) return fail("missing tensor " + prefix + "." + base);
        if (e->numel() != S) return fail("tensor " + prefix + "." + base + " must hold 8192 values");
        std::vector<float> w;
        if (!detail::tensor_f32(f, *e, w)) return fail("tensor " + prefix + "." + base + " has non-finite values");
        one_plus_w.resize((size_t) S);
        for (int k = 0; k < S; ++k) one_plus_w[(size_t) k] = legacy ? w[(size_t) k] : 1.0f + w[(size_t) k];
        return true;
    };
    auto read_matrix = [&](const std::string& prefix, const std::string& base, int64_t d0, int64_t d1, std::vector<uint16_t>& v) -> bool {
        const SafeTensorEntry* e = need(prefix, base);
        if (e == nullptr) return fail("missing tensor " + prefix + "." + base);
        if (e->shape.size() != 2 || e->shape[0] != d0 || e->shape[1] != d1)
            return fail("tensor " + prefix + "." + base + " must have shape [" + std::to_string(d0) + ", " + std::to_string(d1) + "]");
        if (!detail::tensor_bf16(f, *e, v)) return fail("tensor " + prefix + "." + base + " has non-finite values");
        return true;
    };

    out.entry_rank = meta.entry_rank;
    out.mixer_rank = meta.mixer_rank;
    out.delta_rms_match = meta.delta_rms_match;
    out.s_hat_mul_ref_rms = (meta.s_hat_mode == "mul_ref_rms");
    out.n_extra_passes = t_fold - 1;
    const int max_trained_slot = std::max(0, meta.max_trained_passes - 2);
    auto slot = [&](int want, int n_slots) { return std::clamp(want, 0, std::min(n_slots - 1, max_trained_slot)); };
    auto tanh_or_id = [&](float x) { return meta.delta_rms_match ? std::tanh(x) : x; };

    // ---- workspace entry ---------------------------------------------------------------------------------------
    {
        const std::string pre = "workspace_entry";
        if (!read_norm_named(pre, "norm_s", out.entry_norm_s_1pw) || !read_norm_named(pre, "norm_a", out.entry_norm_a_1pw)) return false;
        if (!read_matrix(pre, "entry_a", meta.entry_rank, 2 * S, out.entry_a_bf16) ||
            !read_matrix(pre, "entry_b", S, meta.entry_rank, out.entry_b_bf16))
            return false;
        std::vector<float> gs_base, gs_pass, gs_rem, gm_base, gm_pass, gm_rem;
        int n0 = 0, ns_pass_s = 0, ns_rem_s = 0, ns_pass_m = 0, ns_rem_m = 0;
        if (!read_vec(pre, "g_state_base", S, gs_base, n0) || n0 != 1) return fail("g_state_base must hold 8192 values");
        if (!read_vec(pre, "g_state_pass", S, gs_pass, ns_pass_s) || !read_vec(pre, "g_state_rem", S, gs_rem, ns_rem_s)) return false;
        if (!read_vec(pre, "g_mix_base", S, gm_base, n0) || n0 != 1) return fail("g_mix_base must hold 8192 values");
        if (!read_vec(pre, "g_mix_pass", S, gm_pass, ns_pass_m) || !read_vec(pre, "g_mix_rem", S, gm_rem, ns_rem_m)) return false;
        for (int p = 1; p < t_fold; ++p) {
            EntryPassGates& g = out.entry_pass[p - 1];
            g.gs_tanh.resize((size_t) S);
            g.gm_eff.resize((size_t) S);
            const int pis = slot(p - 1, ns_pass_s), ris = slot((t_fold - 1) - p, ns_rem_s);
            const int pim = slot(p - 1, ns_pass_m), rim = slot((t_fold - 1) - p, ns_rem_m);
            for (int k = 0; k < S; ++k) {
                g.gs_tanh[(size_t) k] = std::tanh(gs_base[(size_t) k] + gs_pass[(size_t) pis * S + k] + gs_rem[(size_t) ris * S + k]);
                g.gm_eff[(size_t) k] = tanh_or_id(gm_base[(size_t) k] + gm_pass[(size_t) pim * S + k] + gm_rem[(size_t) rim * S + k]);
            }
        }
    }

    // ---- cross-pass mixers -------------------------------------------------------------------------------------
    out.n_mixers = (int) meta.mixer_layers.size();
    for (int mi = 0; mi < out.n_mixers; ++mi) {
        const int lid = meta.mixer_layers[(size_t) mi];
        W::MixerSlot& m = out.mixers[mi];
        m.layer_idx = lid;
        std::string pre;
        for (const std::string& cand : {"cross_pass_mixers." + std::to_string(lid), "core_steps." + std::to_string(lid - meta.core_start) + ".mixer",
                                        "core_steps." + std::to_string(lid) + ".mixer"}) {
            if (need(cand, "norm") != nullptr) { pre = cand; break; }
        }
        if (pre.empty()) return fail("missing mixer tensors for layer " + std::to_string(lid));
        if (!read_norm_named(pre, "norm", m.norm_1pw)) return false;
        if (!read_matrix(pre, "mix_a", meta.mixer_rank, S, m.mix_a_bf16) || !read_matrix(pre, "mix_b", S, meta.mixer_rank, m.mix_b_bf16)) return false;
        std::vector<float> g_base, g_pass, g_rem, k_base, k_pass, k_rem;
        int n0 = 0, ns_gp = 0, ns_gr = 0, ns_kp = 0, ns_kr = 0;
        if (!read_vec(pre, "gamma", S, g_base, n0) || n0 != 1) return fail("gamma must hold 8192 values");
        if (!read_vec(pre, "gamma_pass", S, g_pass, ns_gp) || !read_vec(pre, "gamma_rem", S, g_rem, ns_gr)) return false;
        if (!read_vec(pre, "delta_kappa", S, k_base, n0) || n0 != 1) return fail("delta_kappa must hold 8192 values");
        if (!read_vec(pre, "dkappa_pass", S, k_pass, ns_kp) || !read_vec(pre, "dkappa_rem", S, k_rem, ns_kr)) return false;
        for (int p = 1; p < t_fold; ++p) {
            W::MixerPassGates& g = m.pass[p - 1];
            g.g_eff.resize((size_t) S);
            g.dk_eff.resize((size_t) S);
            const int pig = slot(p - 1, ns_gp), rig = slot((t_fold - 1) - p, ns_gr);
            const int pik = slot(p - 1, ns_kp), rik = slot((t_fold - 1) - p, ns_kr);
            for (int k = 0; k < S; ++k) {
                g.g_eff[(size_t) k] = tanh_or_id(g_base[(size_t) k] + g_pass[(size_t) pig * S + k] + g_rem[(size_t) rig * S + k]);
                g.dk_eff[(size_t) k] = tanh_or_id(k_base[(size_t) k] + k_pass[(size_t) pik * S + k] + k_rem[(size_t) rik * S + k]);
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// CPU reference math (Spec v2.1 sections 3.2 - 3.7).  Row layout: [T][4][2048] FP32, stream-major, 8192 floats a token.
// ---------------------------------------------------------------------------------------------------------------------

/// out = src * (rms(ref) / rms(src)) per row of H floats (T * hc rows), rms(x) = sqrt(mean(x^2) + eps).  out may alias src.
inline void rms_match_fp32_cpu(const float* src, const float* ref, float* out, int T, int hc, int H, float eps = 1e-6f) {
    const int rows = T * hc;
    for (int r = 0; r < rows; ++r) {
        const float* s = src + (size_t) r * H;
        const float* q = ref + (size_t) r * H;
        double ss = 0.0, rr = 0.0;
        for (int i = 0; i < H; ++i) { ss += (double) s[i] * s[i]; rr += (double) q[i] * q[i]; }
        const float src_rms = (float) std::sqrt(ss / H + (double) eps);
        const float ref_rms = (float) std::sqrt(rr / H + (double) eps);
        const float scale = ref_rms / src_rms;
        float* o = out + (size_t) r * H;
        for (int i = 0; i < H; ++i) o[i] = s[i] * scale;
    }
}

namespace detail {

/// GroupedOnePlusRMSNorm: x * rsqrt(mean(x^2) + eps) * one_plus_w, one RMS per 2048-wide stream.
inline void grouped_norm_cpu(const float* x, const float* one_plus_w, float* out, int T, float eps = 1e-6f) {
    constexpr int hc = LoopSidecarWeights::kHc, H = LoopSidecarWeights::kHidden;
    for (int t = 0; t < T; ++t)
        for (int a = 0; a < hc; ++a) {
            const float* s = x + ((size_t) t * hc + a) * H;
            const float* w = one_plus_w + (size_t) a * H;
            double ss = 0.0;
            for (int i = 0; i < H; ++i) ss += (double) s[i] * s[i];
            const float inv = (float) (1.0 / std::sqrt(ss / H + (double) eps));
            float* o = out + ((size_t) t * hc + a) * H;
            for (int i = 0; i < H; ++i) o[i] = s[i] * inv * w[i];
        }
}

/// delta[t][j] = sum_r (sum_k in[t][k] * A[r][k]) * B[j][r], A [rank][k_dim] and B [8192][rank] in BF16 (FP64 accumulation).
inline void low_rank_cpu(const float* in, int k_dim, const uint16_t* A, const uint16_t* B, int rank, float* delta, int T) {
    constexpr int S = LoopSidecarWeights::kStreamDim;
    std::vector<float> mid((size_t) rank);
    for (int t = 0; t < T; ++t) {
        const float* x = in + (size_t) t * k_dim;
        for (int r = 0; r < rank; ++r) {
            const uint16_t* ar = A + (size_t) r * k_dim;
            double acc = 0.0;
            for (int k = 0; k < k_dim; ++k) acc += (double) x[k] * (double) bf16_to_f32(ar[k]);
            mid[(size_t) r] = (float) acc;
        }
        for (int j = 0; j < S; ++j) {
            const uint16_t* bj = B + (size_t) j * rank;
            double acc = 0.0;
            for (int r = 0; r < rank; ++r) acc += (double) mid[(size_t) r] * (double) bf16_to_f32(bj[r]);
            delta[(size_t) t * S + j] = (float) acc;
        }
    }
}

}  // namespace detail

/// PreFoldedFourStreamEntry for extra pass `pass_idx` (0 = pass 1): anchor = S_prelude, s_prev = S_core_exit_prev.  `out` must not alias.
inline void entry_forward_cpu(const LoopSidecarWeights& w, int pass_idx, const float* anchor, const float* s_prev, float* out, int T) {
    constexpr int S = LoopSidecarWeights::kStreamDim, hc = LoopSidecarWeights::kHc, H = LoopSidecarWeights::kHidden;
    const EntryPassGates& g = w.entry_pass[pass_idx];
    std::vector<float> ns((size_t) T * S), na((size_t) T * S), cat((size_t) T * 2 * S), delta((size_t) T * S), s_hat((size_t) T * S);
    detail::grouped_norm_cpu(s_prev, w.entry_norm_s_1pw.data(), ns.data(), T);
    detail::grouped_norm_cpu(anchor, w.entry_norm_a_1pw.data(), na.data(), T);
    if (w.s_hat_mul_ref_rms) {
        for (int t = 0; t < T; ++t)
            for (int a = 0; a < hc; ++a) {
                const size_t o = ((size_t) t * hc + a) * H;
                double ss = 0.0;
                for (int i = 0; i < H; ++i) ss += (double) anchor[o + i] * anchor[o + i];
                const float rms = (float) std::sqrt(ss / H + 1e-6);
                for (int i = 0; i < H; ++i) s_hat[o + i] = ns[o + i] * rms;
            }
    } else {
        rms_match_fp32_cpu(ns.data(), anchor, s_hat.data(), T, hc, H, 1e-6f);
    }
    for (int t = 0; t < T; ++t) {
        std::memcpy(&cat[(size_t) t * 2 * S], &ns[(size_t) t * S], (size_t) S * 4);
        std::memcpy(&cat[(size_t) t * 2 * S + S], &na[(size_t) t * S], (size_t) S * 4);
    }
    detail::low_rank_cpu(cat.data(), 2 * S, w.entry_a_bf16.data(), w.entry_b_bf16.data(), w.entry_rank, delta.data(), T);
    if (w.delta_rms_match) rms_match_fp32_cpu(delta.data(), anchor, delta.data(), T, hc, H, 1e-6f);
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < S; ++j) {
            const size_t o = (size_t) t * S + j;
            out[o] = anchor[o] + g.gs_tanh[(size_t) j] * (s_hat[o] - anchor[o]) + g.gm_eff[(size_t) j] * delta[o];
        }
}

/// PreFoldedGroupedCrossPassMixer of mixer slot `mixer_slot` for extra pass `pass_idx`: x = R before layer lid, m_prev =
/// S_core_exit_prev.  `out` must not alias x.
inline void mixer_forward_cpu(const LoopSidecarWeights& w, int mixer_slot, int pass_idx, const float* x, const float* m_prev, float* out, int T) {
    constexpr int S = LoopSidecarWeights::kStreamDim, hc = LoopSidecarWeights::kHc, H = LoopSidecarWeights::kHidden;
    const LoopSidecarWeights::MixerSlot& m = w.mixers[mixer_slot];
    const LoopSidecarWeights::MixerPassGates& g = m.pass[pass_idx];
    std::vector<float> u((size_t) T * S), delta((size_t) T * S);
    detail::grouped_norm_cpu(m_prev, m.norm_1pw.data(), u.data(), T);
    detail::low_rank_cpu(u.data(), S, m.mix_a_bf16.data(), m.mix_b_bf16.data(), w.mixer_rank, delta.data(), T);
    if (w.delta_rms_match) rms_match_fp32_cpu(delta.data(), x, delta.data(), T, hc, H, 1e-6f);
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < S; ++j) {
            const size_t o = (size_t) t * S + j;
            out[o] = x[o] + g.dk_eff[(size_t) j] * x[o] + g.g_eff[(size_t) j] * delta[o];
        }
}

/// syndrome[t] = 4 - 0.25 * |sum_a s[t][a] / (|s[t][a]| + eps)|^2, in [0, 4].
inline void hc_syndrome_l27_cpu(const float* s_l27, float* out_syn, int T, int hc = 4, int H = 2048, float eps = 1e-8f) {
    std::vector<double> sum((size_t) H);
    for (int t = 0; t < T; ++t) {
        std::fill(sum.begin(), sum.end(), 0.0);
        for (int a = 0; a < hc; ++a) {
            const float* s = s_l27 + ((size_t) t * hc + a) * H;
            double nn = 0.0;
            for (int i = 0; i < H; ++i) nn += (double) s[i] * s[i];
            const double inv = 1.0 / (std::sqrt(nn) + (double) eps);
            for (int i = 0; i < H; ++i) sum[(size_t) i] += (double) s[i] * inv;
        }
        double dot = 0.0;
        for (int i = 0; i < H; ++i) dot += sum[(size_t) i] * sum[(size_t) i];
        out_syn[t] = (float) (4.0 - 0.25 * dot);
    }
}

/// LoopCD-Hidden in place on coda_in (= mf): ext = mf + omega * (mf - rf), then (rms_match) rescaled to mf's RMS per stream
/// (H floats) or over the whole token row (hc * H floats, "global").  omega == 0 is the identity and returns at once.
inline void loop_cd_hidden_cpu(float* coda_in, const float* ref_s, int T, float omega, bool rms_match, bool per_stream, int hc = 4,
                               int H = 2048, float eps = 1e-6f) {
    if (omega == 0.0f) return;
    const size_t n = (size_t) T * hc * H;
    std::vector<float> mf(coda_in, coda_in + n), ext(n);
    for (size_t i = 0; i < n; ++i) ext[i] = mf[i] + omega * (mf[i] - ref_s[i]);
    if (rms_match) {
        if (per_stream) rms_match_fp32_cpu(ext.data(), mf.data(), ext.data(), T, hc, H, eps);
        else rms_match_fp32_cpu(ext.data(), mf.data(), ext.data(), T, 1, hc * H, eps);
    }
    std::memcpy(coda_in, ext.data(), n * sizeof(float));
}

}  // namespace archi_own::q4_loop
