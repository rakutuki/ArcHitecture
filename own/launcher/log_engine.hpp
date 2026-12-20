// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Async-pipe stream decoder (UTF-8 / CP932 auto-detection, split-chunk safe),
// keepwarm periodic log filter (with error safety guard), ring buffer, and build progress parser.
#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <deque>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace archi::launcher {

// Returns true iff the entire byte sequence is strictly valid UTF-8.
inline bool is_valid_utf8(std::string_view s) {
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const uint8_t c = static_cast<uint8_t>(s[i]);
        if (c <= 0x7F) {
            ++i;
        } else if (c >= 0xC2 && c <= 0xDF) {
            if (i + 1 >= n) return false;
            const uint8_t c1 = static_cast<uint8_t>(s[i + 1]);
            if ((c1 & 0xC0) != 0x80) return false;
            i += 2;
        } else if (c == 0xE0) {
            if (i + 2 >= n) return false;
            const uint8_t c1 = static_cast<uint8_t>(s[i + 1]);
            const uint8_t c2 = static_cast<uint8_t>(s[i + 2]);
            if (c1 < 0xA0 || c1 > 0xBF || (c2 & 0xC0) != 0x80) return false;
            i += 3;
        } else if ((c >= 0xE1 && c <= 0xEC) || (c >= 0xEE && c <= 0xEF)) {
            if (i + 2 >= n) return false;
            const uint8_t c1 = static_cast<uint8_t>(s[i + 1]);
            const uint8_t c2 = static_cast<uint8_t>(s[i + 2]);
            if ((c1 & 0xC0) != 0x80 || (c2 & 0xC0) != 0x80) return false;
            i += 3;
        } else if (c == 0xED) {
            if (i + 2 >= n) return false;
            const uint8_t c1 = static_cast<uint8_t>(s[i + 1]);
            const uint8_t c2 = static_cast<uint8_t>(s[i + 2]);
            if (c1 < 0x80 || c1 > 0x9F || (c2 & 0xC0) != 0x80) return false;
            i += 3;
        } else if (c == 0xF0) {
            if (i + 3 >= n) return false;
            const uint8_t c1 = static_cast<uint8_t>(s[i + 1]);
            const uint8_t c2 = static_cast<uint8_t>(s[i + 2]);
            const uint8_t c3 = static_cast<uint8_t>(s[i + 3]);
            if (c1 < 0x90 || c1 > 0xBF || (c2 & 0xC0) != 0x80 || (c3 & 0xC0) != 0x80) return false;
            i += 4;
        } else if (c >= 0xF1 && c <= 0xF3) {
            if (i + 3 >= n) return false;
            const uint8_t c1 = static_cast<uint8_t>(s[i + 1]);
            const uint8_t c2 = static_cast<uint8_t>(s[i + 2]);
            const uint8_t c3 = static_cast<uint8_t>(s[i + 3]);
            if ((c1 & 0xC0) != 0x80 || (c2 & 0xC0) != 0x80 || (c3 & 0xC0) != 0x80) return false;
            i += 4;
        } else if (c == 0xF4) {
            if (i + 3 >= n) return false;
            const uint8_t c1 = static_cast<uint8_t>(s[i + 1]);
            const uint8_t c2 = static_cast<uint8_t>(s[i + 2]);
            const uint8_t c3 = static_cast<uint8_t>(s[i + 3]);
            if (c1 < 0x80 || c1 > 0x8F || (c2 & 0xC0) != 0x80 || (c3 & 0xC0) != 0x80) return false;
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

// Convert UTF-8 string to UTF-16 wstring.
inline std::wstring utf8_to_wide(std::string_view s) {
    if (s.empty()) return {};
#ifdef _WIN32
    int len = ::MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (len <= 0) return {};
    std::wstring w(static_cast<size_t>(len), L'\0');
    ::MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), len);
    return w;
#else
    std::wstring w;
    w.reserve(s.size());
    for (unsigned char c : s) w.push_back(static_cast<wchar_t>(c));
    return w;
#endif
}

// Convert UTF-16 wstring to UTF-8 string.
inline std::string wide_to_utf8(std::wstring_view w) {
    if (w.empty()) return {};
#ifdef _WIN32
    int len = ::WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    if (len <= 0) return {};
    std::string s(static_cast<size_t>(len), '\0');
    ::WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), s.data(), len, nullptr, nullptr);
    return s;
#else
    std::string s;
    s.reserve(w.size());
    for (wchar_t c : w) s.push_back(static_cast<char>(c & 0xFF));
    return s;
#endif
}

// Decode a single raw line into UTF-16: prefers strict UTF-8, automatically falls back to CP932
// (Shift-JIS) on Windows so cmd.exe / setvars.bat / CMake Japanese output never turns into mojibake.
inline std::wstring decode_line_auto(std::string_view raw) {
    if (raw.empty()) return {};
    // Strip UTF-8 BOM if present at start of line
    if (raw.size() >= 3 && static_cast<unsigned char>(raw[0]) == 0xEF &&
        static_cast<unsigned char>(raw[1]) == 0xBB &&
        static_cast<unsigned char>(raw[2]) == 0xBF) {
        raw.remove_prefix(3);
    }
    if (is_valid_utf8(raw)) {
        return utf8_to_wide(raw);
    }
#ifdef _WIN32
    // Fallback to CP932 (Japanese Windows default console code page)
    int len = ::MultiByteToWideChar(932, 0, raw.data(), static_cast<int>(raw.size()), nullptr, 0);
    if (len > 0) {
        std::wstring w(static_cast<size_t>(len), L'\0');
        ::MultiByteToWideChar(932, 0, raw.data(), static_cast<int>(raw.size()), w.data(), len);
        return w;
    }
    // Last resort: system ANSI code page
    len = ::MultiByteToWideChar(CP_ACP, 0, raw.data(), static_cast<int>(raw.size()), nullptr, 0);
    if (len > 0) {
        std::wstring w(static_cast<size_t>(len), L'\0');
        ::MultiByteToWideChar(CP_ACP, 0, raw.data(), static_cast<int>(raw.size()), w.data(), len);
        return w;
    }
#endif
    return utf8_to_wide(raw);
}

// Strip ANSI CSI escape sequences (e.g. \x1b[32m) so Win32 Edit log output stays clean.
inline std::string strip_ansi_escapes(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '\x1b' && i + 1 < raw.size() && raw[i + 1] == '[') {
            i += 2;
            while (i < raw.size() && !(raw[i] >= '@' && raw[i] <= '~')) {
                ++i;
            }
            continue;
        }
        if (raw[i] != '\0') {
            out.push_back(raw[i]);
        }
    }
    return out;
}

// Incremental line splitter + UTF-8/CP932 decoder safe across arbitrary pipe read boundaries.
class TextStreamDecoder {
public:
    std::vector<std::wstring> feed(std::string_view chunk) {
        std::vector<std::wstring> lines;
        pending_.append(chunk.data(), chunk.size());
        size_t start = 0;
        while (start < pending_.size()) {
            size_t nl = pending_.find('\n', start);
            if (nl == std::string::npos) break;
            size_t end = nl;
            if (end > start && pending_[end - 1] == '\r') --end;
            std::string clean = strip_ansi_escapes(std::string_view(pending_).substr(start, end - start));
            lines.push_back(decode_line_auto(clean));
            start = nl + 1;
        }
        if (start > 0) {
            pending_.erase(0, start);
        }
        // Guard against unbounded single line without newline (e.g. progress bar \r updates)
        if (pending_.size() > 16384) {
            std::string clean = strip_ansi_escapes(pending_);
            lines.push_back(decode_line_auto(clean));
            pending_.clear();
        }
        return lines;
    }

    std::vector<std::wstring> flush() {
        std::vector<std::wstring> lines;
        if (!pending_.empty()) {
            while (!pending_.empty() && (pending_.back() == '\r' || pending_.back() == '\n')) {
                pending_.pop_back();
            }
            if (!pending_.empty()) {
                std::string clean = strip_ansi_escapes(pending_);
                lines.push_back(decode_line_auto(clean));
            }
            pending_.clear();
        }
        return lines;
    }

    void reset() { pending_.clear(); }

private:
    std::string pending_;
};

inline std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>((c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c));
    }
    return out;
}

// Safety-preserving keepwarm periodic log filter.
// Returns true if the line should be hidden when keepwarm filtering is ON (default).
// Error / crash / warning diagnostics are NEVER filtered out.
inline bool is_keepwarm_log_line(std::string_view utf8_line) {
    const std::string low = to_lower_ascii(utf8_line);
    if (low.empty()) return false;

    // Never hide error / failure / crash / exception lines even if they mention keepwarm
    static constexpr std::string_view kNeverHide[] = {
        "error", "fatal", "exception", "traceback", "crash", "died", "fail",
        "nonfinite", "non-finite", "refuse", "abort", "panic", "oom"
    };
    for (auto kw : kNeverHide) {
        if (low.find(kw) != std::string::npos) return false;
    }

    // Explicit keepwarm / keep-alive periodic markers
    if (low.find("[keepwarm]") != std::string::npos) return true;
    if (low.find("keepwarm:") != std::string::npos) return true;
    if (low.find("keepwarm ") != std::string::npos && low.find("startup") == std::string::npos &&
        low.find("config") == std::string::npos && low.find("interval") == std::string::npos) {
        return true;
    }
    if (low.find("internal_keepwarm") != std::string::npos) return true;
    if (low.find(": keep-alive") != std::string::npos) return true;

    // Periodic health/metrics poll access logs (if any proxy/server emits HTTP access lines)
    if ((low.find("\"get /health") != std::string::npos ||
         low.find("\"get /api/health") != std::string::npos ||
         low.find("\"get /metrics") != std::string::npos) &&
        low.find(" 200 ") != std::string::npos) {
        return true;
    }

    // Engine periodic 1-token keepwarm / micro-telemetry lines
    if (low.find("ckpt=0") != std::string::npos &&
        (low.find("gen 1 ") != std::string::npos || low.find("keepwarm") != std::string::npos)) {
        return true;
    }
    // Engine stderr keepwarm 1-token probe & per-probe periodic telemetry lines
    // Matches the canonical "architec serve:" prefix and the legacy "strata serve:" prefix
    // still emitted by older rollback engine binaries.
    if ((low.find("strata serve: prompt ") != std::string::npos ||
         low.find("architec serve: prompt ") != std::string::npos) &&
        low.find(" 1 generated in ") != std::string::npos &&
        low.find("0 checkpoints") != std::string::npos) {
        return true;
    }
    if (low.find("strata serve: draft cost table:") != std::string::npos ||
        low.find("strata serve: decode expert cache hit rate:") != std::string::npos ||
        low.find("strata serve: route tail skip:") != std::string::npos ||
        low.find("architec serve: draft cost table:") != std::string::npos ||
        low.find("architec serve: decode expert cache hit rate:") != std::string::npos ||
        low.find("architec serve: route tail skip:") != std::string::npos) {
        return true;
    }
    return false;
}

inline bool is_keepwarm_log_line_w(std::wstring_view line) {
    return is_keepwarm_log_line(wide_to_utf8(line));
}

// Display-only: normalize the legacy engine stderr prefixes ("strata:", "strata serve:", "strata generate:")
// emitted by older rollback engine binaries to "architec..." (canonical prefixes pass through unchanged).
inline std::wstring format_engine_log_line_w(std::wstring_view raw) {
    size_t lead = 0;
    while (lead < raw.size() && (raw[lead] == L' ' || raw[lead] == L'\t')) ++lead;
    std::wstring_view rest = raw.substr(lead);
    if (rest.size() >= 6) {
        std::wstring head6(rest.substr(0, 6));
        for (auto& ch : head6) {
            if (ch >= L'A' && ch <= L'Z') ch = static_cast<wchar_t>(ch - L'A' + L'a');
        }
        if (head6 == L"strata" &&
            (rest.size() == 6 || rest[6] == L':' || rest[6] == L' ' || rest[6] == L'-')) {
            std::wstring out(raw.substr(0, lead));
            out += L"architec";
            out.append(rest.substr(6));
            return out;
        }
    }
    return std::wstring(raw);
}

// Parse Ninja/CMake build progress prefix "[cur/total] ..." -> returns true if matched.
inline bool parse_build_progress(std::string_view utf8_line, int& cur_out, int& total_out) {
    size_t i = 0;
    while (i < utf8_line.size() && (utf8_line[i] == ' ' || utf8_line[i] == '\t')) ++i;
    if (i >= utf8_line.size() || utf8_line[i] != '[') return false;
    ++i;
    int cur = 0;
    size_t d1 = i;
    while (i < utf8_line.size() && utf8_line[i] >= '0' && utf8_line[i] <= '9') {
        cur = cur * 10 + (utf8_line[i] - '0');
        ++i;
        if (cur > 1000000) return false;
    }
    if (i == d1 || i >= utf8_line.size() || utf8_line[i] != '/') return false;
    ++i;
    int total = 0;
    size_t d2 = i;
    while (i < utf8_line.size() && utf8_line[i] >= '0' && utf8_line[i] <= '9') {
        total = total * 10 + (utf8_line[i] - '0');
        ++i;
        if (total > 1000000) return false;
    }
    if (i == d2 || i >= utf8_line.size() || utf8_line[i] != ']' || total <= 0 || cur > total) return false;
    cur_out = cur;
    total_out = total;
    return true;
}

namespace calib_detail {

enum class Kind {
    None,
    Tap,
    Analysis,
    Phase1,
    Phase2,
    Pass1,
    Pass2,
    Rank2,
    PerBlockV4,
    CrossSvd,
    ScreenStart,
    ScreenStep,
    SelfCheck,
    Done,
};

struct Parsed {
    Kind kind = Kind::None;
    std::string stage;
    int cur = 0;
    int tot = 0;
};

inline bool parse_nonneg(std::string_view s, int& out) {
    if (s.empty() || s.size() > 7) return false;
    int v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        v = v * 10 + (c - '0');
    }
    out = v;
    return true;
}

// Classifies one "[calib ...]" line. Returns false when the line is not a calibration progress line.
inline bool classify(std::string_view utf8_line, Parsed& out) {
    out = Parsed{};
    size_t pos = utf8_line.find("[calib");
    if (pos == std::string_view::npos) return false;
    std::string_view rest = utf8_line.substr(pos + 6);
    if (rest.empty()) return false;
    const std::string low_all = to_lower_ascii(rest);
    if (low_all.find("phase 1/2") != std::string::npos) {
        out.kind = Kind::Phase1;
        out.stage = "phase1_direct";
        return true;
    }
    if (low_all.find("phase 2/2") != std::string::npos) {
        out.kind = Kind::Phase2;
        out.stage = "phase2_thinking";
        return true;
    }
    if (rest[0] == ']') {
        const std::string low = to_lower_ascii(rest.substr(1));
        if (low.find("done:") != std::string::npos || low.find("committed") != std::string::npos) {
            out.kind = Kind::Done;
            out.stage = "done";
            return true;
        }
        if (low.find("calibrating per-block") != std::string::npos ||
            low.find("per-block hybrid qr") != std::string::npos) {
            out.kind = Kind::PerBlockV4;
            out.stage = "per_block_v4";
            return true;
        }
        if (low.find("calibrating cross-layer") != std::string::npos ||
            low.find("cross-layer shared-subspace") != std::string::npos) {
            out.kind = Kind::CrossSvd;
            out.stage = "cross_layer_svd";
            return true;
        }
        if (low.find("calibrating rank-2") != std::string::npos ||
            low.find("rank-2 subspace") != std::string::npos) {
            out.kind = Kind::Rank2;
            out.stage = "rank2_subspace";
            return true;
        }
        if (low.find("screening ") != std::string::npos || low.find("screening\t") != std::string::npos) {
            out.kind = Kind::ScreenStart;
            out.stage = "screen";
            return true;
        }
        if (low.find("self-check") != std::string::npos || low.find("smoke") != std::string::npos) {
            out.kind = Kind::SelfCheck;
            out.stage = "selfcheck";
            return true;
        }
        return false;
    }
    if (rest[0] != ' ') return false;
    size_t i = 1;
    while (i < rest.size() && rest[i] == ' ') ++i;
    size_t rb = rest.find(']', i);
    if (rb == std::string_view::npos || rb <= i) return false;
    std::string_view body = rest.substr(i, rb - i);
    while (!body.empty() && body.back() == ' ') body.remove_suffix(1);
    const std::string body_low = to_lower_ascii(body);
    if (body_low == "done") {
        out.kind = Kind::Done;
        out.stage = "done";
        return true;
    }
    if (body_low == "pass-1") {
        out.kind = Kind::Pass1;
        out.stage = "pass1_basis";
        return true;
    }
    if (body_low == "pass-2") {
        out.kind = Kind::Pass2;
        out.stage = "pass2_on_policy";
        return true;
    }
    if (body_low == "screen") {
        out.kind = Kind::ScreenStart;
        out.stage = "screen";
        return true;
    }
    std::string stage = "tap";
    std::string_view frac = body;
    size_t sp = body.rfind(' ');
    if (sp != std::string_view::npos) {
        stage = std::string(body.substr(0, sp));
        frac = body.substr(sp + 1);
    }
    size_t sl = frac.find('/');
    if (sl == std::string_view::npos || sl == 0 || sl + 1 >= frac.size()) return false;
    int cur = 0, tot = 0;
    if (!parse_nonneg(frac.substr(0, sl), cur) || !parse_nonneg(frac.substr(sl + 1), tot) || tot <= 0 || cur > tot) {
        return false;
    }
    if (stage == "tap") {
        out.kind = Kind::Tap;
    } else if (to_lower_ascii(stage) == "screen") {
        out.kind = Kind::ScreenStep;
    } else {
        out.kind = Kind::Analysis;
    }
    out.stage = stage;
    out.cur = cur;
    out.tot = tot;
    return true;
}

}  // namespace calib_detail

// Parse tools/calibrate_cvec.py progress lines (single-phase mapping):
//   "[calib 12/42] ..."                          -> tap phase (0..75%)
//   "[calib anchor 8/40]" / "[calib over_refusal 16/40]" -> analysis phase (75..92%)
//   "[calib phase 1/2] ..."                      -> 2%   (stage "phase1_direct")
//   "[calib phase 2/2] ..."                      -> 40%  (stage "phase2_thinking")
//   "[calib pass-1] ..."                         -> 77%  (stage "pass1_basis")
//   "[calib] Calibrating Rank-2 Subspace..."     -> 78%  (stage "rank2_subspace")
//   "[calib pass-2] ..."                         -> 80%  (stage "pass2_on_policy")
//   "[calib] Calibrating Per-Block Hybrid QR v4" -> 89%  (stage "per_block_v4")
//   "[calib] Screening ..." / "[calib screen k/N]" -> 92..94% (stage "screen")
//   "[calib] self-check ..."                     -> 94%
//   "[calib] done: ..." / "[calib done] OK ..."  -> 100%
inline bool parse_cvec_calib_progress(std::string_view utf8_line,
                                      int& pct_out,
                                      std::string* stage_out = nullptr) {
    using namespace calib_detail;
    Parsed ps;
    if (!classify(utf8_line, ps)) return false;
    switch (ps.kind) {
        case Kind::Phase1: pct_out = 2; break;
        case Kind::Phase2: pct_out = 40; break;
        case Kind::Pass1: pct_out = 77; break;
        case Kind::Rank2: pct_out = 78; break;
        case Kind::Pass2: pct_out = 80; break;
        case Kind::PerBlockV4: pct_out = 89; break;
        case Kind::CrossSvd: pct_out = 89; break;
        case Kind::ScreenStart: pct_out = 92; break;
        case Kind::ScreenStep:
            pct_out = std::clamp(92 + static_cast<int>((ps.cur * 2LL) / ps.tot), 92, 94);
            break;
        case Kind::SelfCheck: pct_out = 94; break;
        case Kind::Done: pct_out = 100; break;
        case Kind::Tap:
            pct_out = std::clamp(static_cast<int>((ps.cur * 75LL) / ps.tot), 0, 75);
            break;
        case Kind::Analysis:
            pct_out = std::clamp(75 + static_cast<int>((ps.cur * 17LL) / ps.tot), 75, 92);
            break;
        default: return false;
    }
    if (stage_out) *stage_out = ps.stage;
    return true;
}

// Phase-aware variant for Dual-Mode (Direct / Thinking) and 2-Pass On-Policy v4 calibration runs.
// phase_io:
//   0 = unknown / single mode
//   1 = Phase 1/2 Direct Mode tap (2..38%)
//   2 = Phase 2/2 Thinking Mode tap (40..76%)
//   3 = Pass-1 provisional basis (77..79%)
//   4 = Pass-2 On-Policy Steered Thinking tap (80..88%)
//   5 = Final Per-Block Hybrid QR v4 / Cross-Layer SVD calibration (89..92%)
//   6 = branch_writes Screening (93..96%; subsequent Self-check maps to 97%)
// label_out receives a short human-readable status string.
inline bool parse_cvec_calib_progress_dual(std::string_view utf8_line,
                                           int& phase_io,
                                           int& pct_out,
                                           std::string* stage_out = nullptr,
                                           std::string* label_out = nullptr) {
    using namespace calib_detail;
    Parsed ps;
    if (!classify(utf8_line, ps)) return false;
    int pct = 0;
    std::string label;
    switch (ps.kind) {
        case Kind::Phase1:
            phase_io = 1;
            pct = 2;
            label = "Phase 1/2: Direct Mode Tap...";
            break;
        case Kind::Phase2:
            phase_io = 2;
            pct = 40;
            label = "Phase 2/2: Thinking Mode Tap...";
            break;
        case Kind::Pass1:
            phase_io = 3;
            pct = 77;
            label = "Pass-1: Building provisional basis...";
            break;
        case Kind::Pass2:
            phase_io = 4;
            pct = 80;
            label = "Pass-2: On-Policy Steered Tap...";
            break;
        case Kind::Tap:
            if (phase_io == 1) {
                pct = 2 + static_cast<int>((ps.cur * 36LL) / ps.tot);
                label = "Phase 1/2: Direct Mode Tap...";
            } else if (phase_io == 2) {
                pct = 40 + static_cast<int>((ps.cur * 36LL) / ps.tot);
                label = "Phase 2/2: Thinking Mode Tap...";
            } else if (phase_io == 4) {
                pct = 80 + static_cast<int>((ps.cur * 8LL) / ps.tot);
                label = "Pass-2: On-Policy Steered Tap...";
            } else {
                pct = static_cast<int>((ps.cur * 75LL) / ps.tot);
                label = "Tap...";
            }
            break;
        case Kind::Rank2:
            pct = 78;
            label = "Calibrating Rank-2 Subspace...";
            break;
        case Kind::PerBlockV4:
            phase_io = 5;
            pct = 89;
            label = "Calibrating Per-Block Hybrid QR v4...";
            break;
        case Kind::CrossSvd:
            phase_io = 5;
            pct = 89;
            label = "Calibrating Cross-Layer SVD...";
            break;
        case Kind::Analysis:
            if (phase_io == 3) {
                pct = 77 + static_cast<int>((ps.cur * 2LL) / ps.tot);
                label = "Pass-1: Building provisional basis...";
            } else if (phase_io == 5) {
                pct = 89 + static_cast<int>((ps.cur * 3LL) / ps.tot);
                label = "Calibrating Per-Block Hybrid QR v4...";
            } else {
                pct = 78 + static_cast<int>((ps.cur * 14LL) / ps.tot);
                label = (phase_io > 0) ? "Calibrating Rank-2 Subspace..." : "Calibrating...";
            }
            break;
        case Kind::ScreenStart:
            phase_io = 6;
            pct = 93;
            label = "Screening branch_writes profiles...";
            break;
        case Kind::ScreenStep:
            phase_io = 6;
            pct = 93 + static_cast<int>((ps.cur * 3LL) / ps.tot);
            label = "Screening branch_writes profiles...";
            break;
        case Kind::SelfCheck:
            pct = (phase_io >= 6) ? 97 : 94;
            label = "Self-check...";
            break;
        case Kind::Done:
            pct = 100;
            label = "Done";
            break;
        default: return false;
    }
    pct_out = std::clamp(pct, 0, 100);
    if (stage_out) *stage_out = ps.stage;
    if (label_out) *label_out = std::move(label);
    return true;
}

struct LogEntry {
    std::wstring text;
    bool keepwarm = false;
};

// Bounded ring buffer storing raw log entries so toggling keepwarm filter re-renders instantly.
class LogRingBuffer {
public:
    explicit LogRingBuffer(size_t max_lines = 4000) : max_lines_(max_lines) {}

    bool append(std::wstring line, bool filter_keepwarm) {
        const bool kw = is_keepwarm_log_line_w(line);
        if (kw) ++keepwarm_total_;
        entries_.push_back(LogEntry{std::move(line), kw});
        while (entries_.size() > max_lines_) {
            entries_.pop_front();
        }
        return !(filter_keepwarm && kw);
    }

    std::wstring render(bool filter_keepwarm) const {
        std::wstring out;
        out.reserve(entries_.size() * 64);
        for (const auto& e : entries_) {
            if (filter_keepwarm && e.keepwarm) continue;
            out.append(e.text);
            out.append(L"\r\n");
        }
        return out;
    }

    std::string render_utf8(bool filter_keepwarm) const {
        std::string out;
        out.reserve(entries_.size() * 64);
        for (const auto& e : entries_) {
            if (filter_keepwarm && e.keepwarm) continue;
            out.append(wide_to_utf8(e.text));
            out.push_back('\n');
        }
        return out;
    }

    void clear() {
        entries_.clear();
        keepwarm_total_ = 0;
    }

    size_t total_count() const { return entries_.size(); }
    size_t keepwarm_hidden_count() const { return keepwarm_total_; }

private:
    size_t max_lines_;
    std::deque<LogEntry> entries_;
    size_t keepwarm_total_ = 0;
};

}  // namespace archi::launcher
