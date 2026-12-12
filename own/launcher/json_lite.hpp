// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Lightweight zero-dependency JSON parser & order-preserving serializer (C++20).
// Preserves key order and unknown fields when round-tripping config/*.json files.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace archi::launcher {

struct JsonValue {
    enum class Type { Null, Bool, Int, Double, String, Array, Object };

    Type type = Type::Null;
    bool bval = false;
    int64_t ival = 0;
    double dval = 0.0;
    std::string sval;
    std::vector<JsonValue> aval;
    std::vector<std::pair<std::string, JsonValue>> oval;

    static JsonValue make_null() { return JsonValue{}; }
    static JsonValue make_bool(bool v) {
        JsonValue j;
        j.type = Type::Bool;
        j.bval = v;
        return j;
    }
    static JsonValue make_int(int64_t v) {
        JsonValue j;
        j.type = Type::Int;
        j.ival = v;
        j.dval = static_cast<double>(v);
        return j;
    }
    static JsonValue make_double(double v) {
        JsonValue j;
        j.type = Type::Double;
        j.dval = v;
        return j;
    }
    static JsonValue make_string(std::string v) {
        JsonValue j;
        j.type = Type::String;
        j.sval = std::move(v);
        return j;
    }
    static JsonValue make_array() {
        JsonValue j;
        j.type = Type::Array;
        return j;
    }
    static JsonValue make_object() {
        JsonValue j;
        j.type = Type::Object;
        return j;
    }

    bool is_null() const { return type == Type::Null; }
    bool is_bool() const { return type == Type::Bool; }
    bool is_number() const { return type == Type::Int || type == Type::Double; }
    bool is_string() const { return type == Type::String; }
    bool is_array() const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    double as_double(double fallback = 0.0) const {
        if (type == Type::Double) return dval;
        if (type == Type::Int) return static_cast<double>(ival);
        return fallback;
    }
    int64_t as_int(int64_t fallback = 0) const {
        if (type == Type::Int) return ival;
        if (type == Type::Double && std::isfinite(dval)) return static_cast<int64_t>(dval);
        return fallback;
    }
    bool as_bool(bool fallback = false) const {
        return type == Type::Bool ? bval : fallback;
    }
    std::string as_string(const std::string& fallback = "") const {
        return type == Type::String ? sval : fallback;
    }

    const JsonValue* find(std::string_view key) const {
        if (type != Type::Object) return nullptr;
        for (const auto& kv : oval) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    JsonValue* find_mut(std::string_view key) {
        if (type != Type::Object) return nullptr;
        for (auto& kv : oval) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    JsonValue& set(std::string key, JsonValue val) {
        if (type != Type::Object) {
            type = Type::Object;
            oval.clear();
        }
        for (auto& kv : oval) {
            if (kv.first == key) {
                kv.second = std::move(val);
                return kv.second;
            }
        }
        oval.emplace_back(std::move(key), std::move(val));
        return oval.back().second;
    }

    bool erase(std::string_view key) {
        if (type != Type::Object) return false;
        for (auto it = oval.begin(); it != oval.end(); ++it) {
            if (it->first == key) {
                oval.erase(it);
                return true;
            }
        }
        return false;
    }

    JsonValue& ensure_object(std::string_view key) {
        if (auto* p = find_mut(key)) {
            if (p->is_object()) return *p;
            *p = make_object();
            return *p;
        }
        return set(std::string(key), make_object());
    }
};

namespace detail {

inline void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        out.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.append("\xEF\xBF\xBD");
    }
}

struct JsonParser {
    std::string_view s;
    size_t pos = 0;
    std::string err;

    void skip_ws() {
        while (pos < s.size()) {
            char c = s[pos];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos;
            } else {
                break;
            }
        }
    }

    bool fail(const std::string& msg) {
        if (err.empty()) {
            err = msg + " at byte " + std::to_string(pos);
        }
        return false;
    }

    bool parse_hex4(uint32_t& out) {
        if (pos + 4 > s.size()) return fail("truncated \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s[pos++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else return fail("invalid hex digit in \\u escape");
        }
        out = v;
        return true;
    }

    bool parse_string(std::string& out) {
        if (pos >= s.size() || s[pos] != '"') return fail("expected '\"'");
        ++pos;
        out.clear();
        while (pos < s.size()) {
            char c = s[pos++];
            if (c == '"') return true;
            if (static_cast<unsigned char>(c) < 0x20) return fail("unescaped control char in string");
            if (c == '\\') {
                if (pos >= s.size()) return fail("truncated escape");
                char e = s[pos++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            if (pos + 2 <= s.size() && s[pos] == '\\' && s[pos + 1] == 'u') {
                                pos += 2;
                                uint32_t low = 0;
                                if (!parse_hex4(low)) return false;
                                if (low >= 0xDC00 && low <= 0xDFFF) {
                                    cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                                }
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        return fail("unknown escape sequence");
                }
            } else {
                out.push_back(c);
            }
        }
        return fail("unterminated string");
    }

    bool parse_number(JsonValue& out) {
        size_t start = pos;
        if (pos < s.size() && s[pos] == '-') ++pos;
        if (pos >= s.size()) return fail("expected number");
        if (s[pos] == '0') {
            ++pos;
        } else if (s[pos] >= '1' && s[pos] <= '9') {
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
        } else {
            return fail("invalid number");
        }
        bool is_float = false;
        if (pos < s.size() && s[pos] == '.') {
            is_float = true;
            ++pos;
            if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return fail("invalid fraction");
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
        }
        if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
            is_float = true;
            ++pos;
            if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
            if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return fail("invalid exponent");
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
        }
        std::string num(s.substr(start, pos - start));
        if (!is_float) {
            char* endp = nullptr;
            errno = 0;
            long long iv = std::strtoll(num.c_str(), &endp, 10);
            if (errno == 0 && endp && *endp == '\0') {
                out = JsonValue::make_int(static_cast<int64_t>(iv));
                return true;
            }
        }
        char* endp = nullptr;
        errno = 0;
        double dv = std::strtod(num.c_str(), &endp);
        if (errno != 0 || !endp || *endp != '\0' || !std::isfinite(dv)) {
            return fail("number out of range");
        }
        out = JsonValue::make_double(dv);
        return true;
    }

    bool parse_value(JsonValue& out, int depth) {
        if (depth > 64) return fail("JSON nesting too deep");
        skip_ws();
        if (pos >= s.size()) return fail("unexpected end of input");
        char c = s[pos];
        if (c == '"') {
            std::string str;
            if (!parse_string(str)) return false;
            out = JsonValue::make_string(std::move(str));
            return true;
        }
        if (c == '{') {
            ++pos;
            out = JsonValue::make_object();
            skip_ws();
            if (pos < s.size() && s[pos] == '}') {
                ++pos;
                return true;
            }
            while (true) {
                skip_ws();
                std::string k;
                if (!parse_string(k)) return false;
                skip_ws();
                if (pos >= s.size() || s[pos] != ':') return fail("expected ':'");
                ++pos;
                JsonValue v;
                if (!parse_value(v, depth + 1)) return false;
                out.set(std::move(k), std::move(v));
                skip_ws();
                if (pos >= s.size()) return fail("unterminated object");
                if (s[pos] == '}') {
                    ++pos;
                    return true;
                }
                if (s[pos] != ',') return fail("expected ',' or '}'");
                ++pos;
            }
        }
        if (c == '[') {
            ++pos;
            out = JsonValue::make_array();
            skip_ws();
            if (pos < s.size() && s[pos] == ']') {
                ++pos;
                return true;
            }
            while (true) {
                JsonValue elem;
                if (!parse_value(elem, depth + 1)) return false;
                out.aval.push_back(std::move(elem));
                skip_ws();
                if (pos >= s.size()) return fail("unterminated array");
                if (s[pos] == ']') {
                    ++pos;
                    return true;
                }
                if (s[pos] != ',') return fail("expected ',' or ']'");
                ++pos;
            }
        }
        if (c == 't' && s.substr(pos, 4) == "true") {
            pos += 4;
            out = JsonValue::make_bool(true);
            return true;
        }
        if (c == 'f' && s.substr(pos, 5) == "false") {
            pos += 5;
            out = JsonValue::make_bool(false);
            return true;
        }
        if (c == 'n' && s.substr(pos, 4) == "null") {
            pos += 4;
            out = JsonValue::make_null();
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number(out);
        }
        return fail("unexpected token");
    }
};

inline void write_escaped_string(std::string& out, std::string_view str) {
    out.push_back('"');
    for (unsigned char c : str) {
        switch (c) {
            case '"': out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out.append(buf);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
}

inline void dump_impl(const JsonValue& v, std::string& out, int indent, int level) {
    auto add_indent = [&](int lv) {
        if (indent > 0) out.append(static_cast<size_t>(lv * indent), ' ');
    };
    switch (v.type) {
        case JsonValue::Type::Null:
            out.append("null");
            break;
        case JsonValue::Type::Bool:
            out.append(v.bval ? "true" : "false");
            break;
        case JsonValue::Type::Int:
            out.append(std::to_string(v.ival));
            break;
        case JsonValue::Type::Double: {
            if (!std::isfinite(v.dval)) {
                out.append("null");
            } else {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.15g", v.dval);
                std::string s(buf);
                if (s.find('.') == std::string::npos && s.find('e') == std::string::npos &&
                    s.find('E') == std::string::npos) {
                    s.append(".0");
                }
                out.append(s);
            }
            break;
        }
        case JsonValue::Type::String:
            write_escaped_string(out, v.sval);
            break;
        case JsonValue::Type::Array:
            if (v.aval.empty()) {
                out.append("[]");
                break;
            }
            out.push_back('[');
            if (indent > 0) out.push_back('\n');
            for (size_t i = 0; i < v.aval.size(); ++i) {
                if (indent > 0) add_indent(level + 1);
                dump_impl(v.aval[i], out, indent, level + 1);
                if (i + 1 < v.aval.size()) out.push_back(',');
                if (indent > 0) out.push_back('\n');
            }
            if (indent > 0) add_indent(level);
            out.push_back(']');
            break;
        case JsonValue::Type::Object:
            if (v.oval.empty()) {
                out.append("{}");
                break;
            }
            out.push_back('{');
            if (indent > 0) out.push_back('\n');
            for (size_t i = 0; i < v.oval.size(); ++i) {
                if (indent > 0) add_indent(level + 1);
                write_escaped_string(out, v.oval[i].first);
                out.append(indent > 0 ? ": " : ":");
                dump_impl(v.oval[i].second, out, indent, level + 1);
                if (i + 1 < v.oval.size()) out.push_back(',');
                if (indent > 0) out.push_back('\n');
            }
            if (indent > 0) add_indent(level);
            out.push_back('}');
            break;
    }
}

}  // namespace detail

inline bool parse_json(std::string_view input, JsonValue& out, std::string* err_out = nullptr) {
    // Strip optional UTF-8 BOM
    if (input.size() >= 3 && static_cast<unsigned char>(input[0]) == 0xEF &&
        static_cast<unsigned char>(input[1]) == 0xBB &&
        static_cast<unsigned char>(input[2]) == 0xBF) {
        input.remove_prefix(3);
    }
    detail::JsonParser p{input, 0, {}};
    if (!p.parse_value(out, 0)) {
        if (err_out) *err_out = p.err;
        return false;
    }
    p.skip_ws();
    if (p.pos != input.size()) {
        if (err_out) *err_out = "trailing data at byte " + std::to_string(p.pos);
        return false;
    }
    return true;
}

inline std::string dump_json(const JsonValue& v, int indent = 2) {
    std::string out;
    out.reserve(512);
    detail::dump_impl(v, out, indent, 0);
    if (indent > 0) out.push_back('\n');
    return out;
}

}  // namespace archi::launcher
