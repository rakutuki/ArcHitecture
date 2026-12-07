// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Configuration model, JSON round-trip (preserving unknown keys & args),
// R3 Language Guard / R2 Control Vector settings (both default OFF), and CLI builder.
#pragma once

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include "json_lite.hpp"
#include "log_engine.hpp"

namespace archi::launcher {

namespace fs = std::filesystem;

struct LauncherConfig {
    // Active config file path (UTF-8)
    std::string config_path;

    // Basic server & engine settings
    std::string exe = "build/architec.exe";
    std::string vision_exe = "build/architec-vision.exe";
    std::string cwd = ".";
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string model_name = "Qwen3.8-Flash-Next-IQ3_S";
    std::string pack_dir = "data/packs/iq3_s";
    std::string tokenizer_dir = "data/packs/iq3_s/tokenizer";
    std::string native_gguf;
    std::string ple_gguf;
    std::string expert_cache;
    std::string vision_model;
    int max_context = 262144;
    double keepwarm_s = 25.0;
    std::string log_path = "data/logs/architec.log";

    // R3 Language Guard (strictly OFF by default)
    bool lang_guard_enabled = false;
    std::string lang_guard_mode = "off";  // "off" | "auto" | "ja"

    // R2 Control Vector (strictly OFF by default, no bundled .gguf)
    bool cvec_enabled = false;
    bool cvec_use_preset = true;           // Use verified-model simple preset when eligible
    std::string cvec_path;
    std::string cvec_mode = "project";     // "project" | "add"
    std::string cvec_dir = "per-layer";    // "per-layer" | "shared"
    int cvec_layer_start = 4;
    int cvec_layer_end = 44;
    double cvec_scale = 1.0;

    // Original parsed JSON document so unknown keys (env, vision, args, etc.) are preserved intact
    JsonValue raw_json = JsonValue::make_object();
};

// Helper: find value following a CLI flag in an args array (e.g. "--max-context", "262144").
inline std::string get_arg_flag(const JsonValue& args_arr, std::string_view flag, const std::string& fallback = "") {
    if (!args_arr.is_array()) return fallback;
    for (size_t i = 0; i + 1 < args_arr.aval.size(); ++i) {
        if (args_arr.aval[i].is_string() && args_arr.aval[i].sval == flag && args_arr.aval[i + 1].is_string()) {
            return args_arr.aval[i + 1].sval;
        }
    }
    return fallback;
}

// Helper: update or append a "--flag value" pair inside an args JsonValue array without touching other flags.
inline void set_arg_flag(JsonValue& args_arr, std::string_view flag, const std::string& value) {
    if (!args_arr.is_array()) args_arr = JsonValue::make_array();
    for (size_t i = 0; i + 1 < args_arr.aval.size(); ++i) {
        if (args_arr.aval[i].is_string() && args_arr.aval[i].sval == flag) {
            args_arr.aval[i + 1] = JsonValue::make_string(value);
            return;
        }
    }
    args_arr.aval.push_back(JsonValue::make_string(std::string(flag)));
    args_arr.aval.push_back(JsonValue::make_string(value));
}

inline std::string normalize_lang_guard_mode(std::string_view mode, bool enabled) {
    const std::string low = to_lower_ascii(mode);
    if (!enabled) return "off";
    if (low == "auto" || low == "ja") return low;
    return "auto";
}

inline std::string normalize_cvec_mode(std::string_view mode) {
    const std::string low = to_lower_ascii(mode);
    return (low == "add") ? "add" : "project";
}

inline std::string normalize_cvec_dir(std::string_view dir) {
    const std::string low = to_lower_ascii(dir);
    if (low == "shared") return "shared";
    if (low.rfind("single:", 0) == 0 && low.size() > 7) return low;
    return "per-layer";
}

inline bool load_config_from_json_string(std::string_view json_text, LauncherConfig& cfg, std::string* err_out = nullptr) {
    JsonValue doc;
    if (!parse_json(json_text, doc, err_out)) return false;
    if (!doc.is_object()) {
        if (err_out) *err_out = "config root must be a JSON object";
        return false;
    }
    cfg.raw_json = doc;
    if (auto* v = doc.find("exe")) cfg.exe = v->as_string(cfg.exe);
    if (auto* v = doc.find("cwd")) cfg.cwd = v->as_string(cfg.cwd);
    if (auto* v = doc.find("host")) cfg.host = v->as_string(cfg.host);
    if (auto* v = doc.find("port")) cfg.port = static_cast<int>(v->as_int(cfg.port));
    if (auto* v = doc.find("model_name")) cfg.model_name = v->as_string(cfg.model_name);
    if (auto* v = doc.find("tokenizer")) cfg.tokenizer_dir = v->as_string(cfg.tokenizer_dir);
    if (auto* v = doc.find("log")) cfg.log_path = v->as_string(cfg.log_path);
    if (auto* v = doc.find("keepwarm")) {
        if (v->is_bool()) cfg.keepwarm_s = v->as_bool() ? 25.0 : 0.0;
        else if (v->is_number()) cfg.keepwarm_s = v->as_double(25.0);
    }

    cfg.native_gguf.clear();
    cfg.ple_gguf.clear();
    cfg.expert_cache.clear();
    if (auto* args = doc.find("args"); args && args->is_array()) {
        std::string pack = get_arg_flag(*args, "--pack");
        if (!pack.empty()) cfg.pack_dir = pack;
        cfg.native_gguf = get_arg_flag(*args, "--native");
        cfg.ple_gguf = get_arg_flag(*args, "--ple-gguf");
        cfg.expert_cache = get_arg_flag(*args, "--expert-cache");
        std::string ctx = get_arg_flag(*args, "--max-context");
        if (!ctx.empty()) {
            try {
                int parsed = std::stoi(ctx);
                if (parsed > 0) cfg.max_context = parsed;
            } catch (...) {
            }
        }
    }

    cfg.vision_model.clear();
    if (auto* vis = doc.find("vision"); vis && vis->is_object()) {
        if (auto* ve = vis->find("exe")) cfg.vision_exe = ve->as_string(cfg.vision_exe);
        if (auto* vm = vis->find("model")) cfg.vision_model = vm->as_string("");
    }

    // R3 Language Guard (default OFF)
    cfg.lang_guard_enabled = false;
    cfg.lang_guard_mode = "off";
    if (auto* lg = doc.find("lang_guard"); lg && lg->is_object()) {
        const bool en = lg->find("enabled") ? lg->find("enabled")->as_bool(false) : false;
        const std::string md = lg->find("mode") ? to_lower_ascii(lg->find("mode")->as_string("off")) : "off";
        if (en || md == "auto" || md == "ja") {
            cfg.lang_guard_enabled = (md != "off");
            cfg.lang_guard_mode = (md == "auto" || md == "ja") ? md : (en ? "auto" : "off");
        }
    }

    // R2 Control Vector (default OFF)
    cfg.cvec_enabled = false;
    cfg.cvec_use_preset = true;
    cfg.cvec_path.clear();
    cfg.cvec_mode = "project";
    cfg.cvec_dir = "per-layer";
    cfg.cvec_layer_start = 4;
    cfg.cvec_layer_end = 44;
    cfg.cvec_scale = 1.0;
    if (auto* cv = doc.find("control_vector"); cv && cv->is_object()) {
        if (auto* v = cv->find("enabled")) cfg.cvec_enabled = v->as_bool(false);
        if (auto* v = cv->find("use_preset")) cfg.cvec_use_preset = v->as_bool(true);
        if (auto* v = cv->find("path")) cfg.cvec_path = v->as_string("");
        if (auto* v = cv->find("mode")) cfg.cvec_mode = normalize_cvec_mode(v->as_string("project"));
        if (auto* v = cv->find("dir")) cfg.cvec_dir = normalize_cvec_dir(v->as_string("per-layer"));
        if (auto* v = cv->find("default_scale"); v && v->is_number()) {
            double sc = v->as_double(1.0);
            if (std::isfinite(sc)) cfg.cvec_scale = sc;
        }
        if (auto* lv = cv->find("layers"); lv && lv->is_array() && lv->aval.size() == 2) {
            int lo = static_cast<int>(lv->aval[0].as_int(4));
            int hi = static_cast<int>(lv->aval[1].as_int(44));
            if (lo >= 1 && hi >= lo) {
                cfg.cvec_layer_start = lo;
                cfg.cvec_layer_end = hi;
            }
        }
    }
    return true;
}

inline JsonValue apply_config_to_json(const LauncherConfig& cfg) {
    JsonValue doc = cfg.raw_json.is_object() ? cfg.raw_json : JsonValue::make_object();
    doc.set("exe", JsonValue::make_string(cfg.exe));
    if (!cfg.cwd.empty()) doc.set("cwd", JsonValue::make_string(cfg.cwd));
    doc.set("host", JsonValue::make_string(cfg.host.empty() ? "127.0.0.1" : cfg.host));
    doc.set("port", JsonValue::make_int(cfg.port > 0 && cfg.port <= 65535 ? cfg.port : 8080));
    if (!cfg.model_name.empty()) doc.set("model_name", JsonValue::make_string(cfg.model_name));
    if (!cfg.tokenizer_dir.empty()) doc.set("tokenizer", JsonValue::make_string(cfg.tokenizer_dir));
    if (!cfg.log_path.empty()) doc.set("log", JsonValue::make_string(cfg.log_path));
    if (cfg.keepwarm_s == static_cast<double>(static_cast<int64_t>(cfg.keepwarm_s))) {
        doc.set("keepwarm", JsonValue::make_int(static_cast<int64_t>(cfg.keepwarm_s)));
    } else {
        doc.set("keepwarm", JsonValue::make_double(cfg.keepwarm_s));
    }

    // Preserve all existing engine args; update --pack, --native, --ple-gguf, and --max-context
    JsonValue* args = doc.find_mut("args");
    if (!args || !args->is_array()) {
        args = &doc.set("args", JsonValue::make_array());
    }
    if (!cfg.pack_dir.empty()) {
        set_arg_flag(*args, "--pack", cfg.pack_dir);
    }
    if (!cfg.native_gguf.empty()) {
        set_arg_flag(*args, "--native", cfg.native_gguf);
    }
    if (!cfg.ple_gguf.empty()) {
        set_arg_flag(*args, "--ple-gguf", cfg.ple_gguf);
    }
    if (!cfg.expert_cache.empty()) {
        set_arg_flag(*args, "--expert-cache", cfg.expert_cache);
    }
    if (cfg.max_context > 0) {
        set_arg_flag(*args, "--max-context", std::to_string(cfg.max_context));
    }

    // Preserve existing vision fields if present
    if (auto* vis = doc.find_mut("vision"); vis && vis->is_object()) {
        if (!cfg.vision_exe.empty()) vis->set("exe", JsonValue::make_string(cfg.vision_exe));
        if (!cfg.vision_model.empty()) vis->set("model", JsonValue::make_string(cfg.vision_model));
    }

    // R3 Language Guard (preserve penalty / exemption keys if already present)
    JsonValue& lg = doc.ensure_object("lang_guard");
    const std::string lg_mode = normalize_lang_guard_mode(cfg.lang_guard_mode, cfg.lang_guard_enabled);
    lg.set("enabled", JsonValue::make_bool(lg_mode != "off"));
    lg.set("mode", JsonValue::make_string(lg_mode));
    if (!lg.find("penalty_non_jis")) lg.set("penalty_non_jis", JsonValue::make_double(-4.5));
    if (!lg.find("penalty_hangul")) lg.set("penalty_hangul", JsonValue::make_double(-4.5));
    if (!lg.find("penalty_zh_func")) lg.set("penalty_zh_func", JsonValue::make_double(-3.5));
    if (!lg.find("exempt_thinking")) lg.set("exempt_thinking", JsonValue::make_bool(true));
    if (!lg.find("exempt_code_block")) lg.set("exempt_code_block", JsonValue::make_bool(true));
    if (!lg.find("whitelist_conversation_chars")) lg.set("whitelist_conversation_chars", JsonValue::make_bool(true));
    if (!lg.find("relax_consecutive_hits")) lg.set("relax_consecutive_hits", JsonValue::make_int(3));

    // R2 Control Vector
    JsonValue& cv = doc.ensure_object("control_vector");
    cv.set("enabled", JsonValue::make_bool(cfg.cvec_enabled));
    cv.set("use_preset", JsonValue::make_bool(cfg.cvec_use_preset));
    cv.set("path", JsonValue::make_string(cfg.cvec_path));
    cv.set("mode", JsonValue::make_string(normalize_cvec_mode(cfg.cvec_mode)));
    cv.set("dir", JsonValue::make_string(normalize_cvec_dir(cfg.cvec_dir)));
    JsonValue layers = JsonValue::make_array();
    layers.aval.push_back(JsonValue::make_int(cfg.cvec_layer_start >= 1 ? cfg.cvec_layer_start : 4));
    layers.aval.push_back(JsonValue::make_int(cfg.cvec_layer_end >= cfg.cvec_layer_start ? cfg.cvec_layer_end : 44));
    cv.set("layers", std::move(layers));
    cv.set("default_scale", JsonValue::make_double(std::isfinite(cfg.cvec_scale) ? cfg.cvec_scale : 1.0));

    return doc;
}

inline bool load_config_file(const fs::path& path, LauncherConfig& cfg, std::string* err_out = nullptr) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        if (err_out) *err_out = "cannot open config file: " + wide_to_utf8(path.wstring());
        return false;
    }
    std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    cfg.config_path = wide_to_utf8(path.wstring());
    return load_config_from_json_string(content, cfg, err_out);
}

inline bool save_config_file(const fs::path& path, const LauncherConfig& cfg, std::string* err_out = nullptr) {
    const JsonValue doc = apply_config_to_json(cfg);
    const std::string text = dump_json(doc, 2);
    std::error_code ec;
    if (path.has_parent_path()) fs::create_directories(path.parent_path(), ec);
    // Atomic write via sibling temp file
    fs::path tmp = path;
    tmp += L".tmp";
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            if (err_out) *err_out = "cannot write temp config file: " + wide_to_utf8(tmp.wstring());
            return false;
        }
        ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
        ofs.flush();
        if (!ofs) {
            if (err_out) *err_out = "failed flushing temp config file";
            return false;
        }
    }
    fs::rename(tmp, path, ec);
    if (ec) {
        // Windows rename fails if destination exists; fall back to overwrite copy + remove
        fs::copy_file(tmp, path, fs::copy_options::overwrite_existing, ec);
        std::error_code ec2;
        fs::remove(tmp, ec2);
        if (ec) {
            if (err_out) *err_out = "failed replacing config file: " + ec.message();
            return false;
        }
    }
    return true;
}

// Quote a single Windows CommandLineToArgvW argument safely.
inline std::wstring quote_win_arg(std::wstring_view arg) {
    if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring_view::npos) {
        return std::wstring(arg);
    }
    std::wstring out;
    out.push_back(L'"');
    for (auto it = arg.begin(); ; ++it) {
        size_t bs = 0;
        while (it != arg.end() && *it == L'\\') {
            ++it;
            ++bs;
        }
        if (it == arg.end()) {
            out.append(bs * 2, L'\\');
            break;
        }
        if (*it == L'"') {
            out.append(bs * 2 + 1, L'\\');
            out.push_back(L'"');
        } else {
            out.append(bs, L'\\');
            out.push_back(*it);
        }
    }
    out.push_back(L'"');
    return out;
}

inline std::wstring join_win_cmdline(const std::vector<std::wstring>& argv) {
    std::wstring cmd;
    for (size_t i = 0; i < argv.size(); ++i) {
        if (i > 0) cmd.push_back(L' ');
        cmd.append(quote_win_arg(argv[i]));
    }
    return cmd;
}

inline std::string format_double_compact(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6g", std::isfinite(v) ? v : 1.0);
    return std::string(buf);
}

// Build argv for launching `own/serve/server.py` matching the exact Phase 26/27 CLI contract.
inline std::vector<std::wstring> build_server_argv(
    const std::wstring& python_exe,
    const std::wstring& server_py,
    const std::wstring& config_json_path,
    const LauncherConfig& cfg,
    const std::wstring& engine_kind = L"architec") {
    std::vector<std::wstring> argv;
    argv.push_back(python_exe);
    argv.push_back(L"-u");  // unbuffered stdout/stderr for real-time pipe streaming
    argv.push_back(server_py);
    argv.push_back(L"--engine");
    argv.push_back(engine_kind);
    if (!config_json_path.empty()) {
        argv.push_back(L"--config");
        argv.push_back(config_json_path);
    }
    argv.push_back(L"--host");
    argv.push_back(utf8_to_wide(cfg.host.empty() ? "127.0.0.1" : cfg.host));
    argv.push_back(L"--port");
    argv.push_back(std::to_wstring(cfg.port > 0 && cfg.port <= 65535 ? cfg.port : 8080));

    // Keepwarm interval
    argv.push_back(L"--keepwarm-s");
    argv.push_back(utf8_to_wide(format_double_compact(cfg.keepwarm_s >= 0.0 ? cfg.keepwarm_s : 25.0)));

    // R3 Language Guard explicit CLI pass-through (default OFF)
    const std::string lg_mode = normalize_lang_guard_mode(cfg.lang_guard_mode, cfg.lang_guard_enabled);
    argv.push_back(L"--lang-guard");
    argv.push_back(utf8_to_wide(lg_mode));

    // R2 Control Vector explicit CLI pass-through (default OFF)
    argv.push_back(L"--cvec-enabled");
    argv.push_back(cfg.cvec_enabled ? L"on" : L"off");
    if (!cfg.cvec_path.empty()) {
        argv.push_back(L"--cvec-path");
        argv.push_back(utf8_to_wide(cfg.cvec_path));
        argv.push_back(L"--cvec-scale");
        argv.push_back(utf8_to_wide(format_double_compact(cfg.cvec_scale)));
        argv.push_back(L"--cvec-mode");
        argv.push_back(utf8_to_wide(normalize_cvec_mode(cfg.cvec_mode)));
        argv.push_back(L"--cvec-dir");
        argv.push_back(utf8_to_wide(normalize_cvec_dir(cfg.cvec_dir)));
        argv.push_back(L"--cvec-layers");
        argv.push_back(std::to_wstring(cfg.cvec_layer_start) + L"," + std::to_wstring(cfg.cvec_layer_end));
    }
    return argv;
}

// Validate basic fields before launching. Returns empty string on OK, or human-readable error.
inline std::string validate_launcher_config(const LauncherConfig& cfg,
                                            bool allow_empty_cvec_for_preset = false) {
    if (cfg.host.empty()) return "Bind IP (host) cannot be empty";
    if (cfg.port < 1 || cfg.port > 65535) return "Port must be between 1 and 65535";
    if (cfg.max_context < 1024 || cfg.max_context > 1048576) {
        return "Context length must be between 1024 and 1048576";
    }
    if (!std::isfinite(cfg.cvec_scale) || cfg.cvec_scale < -10.0 || cfg.cvec_scale > 10.0) {
        return "Control Vector scale must be a finite number in [-10.0, 10.0]";
    }
    if (cfg.cvec_enabled && cfg.cvec_path.empty() && !(allow_empty_cvec_for_preset && cfg.cvec_use_preset)) {
        return "Control Vector is enabled, but no .gguf file path is selected";
    }
    return {};
}

// Launcher-side preferences persisted separately in config/launcher-prefs.json
// so immutable production configs are never altered.
struct LauncherPrefs {
    std::string models_root;  // Default: <AppRoot>/models when empty
};

inline fs::path launcher_prefs_path(const fs::path& root) {
    return (root / L"config" / L"launcher-prefs.json").lexically_normal();
}

inline fs::path resolve_models_root(const LauncherPrefs& prefs, const fs::path& root) {
    if (!prefs.models_root.empty()) {
        fs::path p(utf8_to_wide(prefs.models_root));
        if (p.is_absolute()) return p.lexically_normal();
        return (root / p).lexically_normal();
    }
    return (root / L"models").lexically_normal();
}

inline bool load_launcher_prefs(const fs::path& root, LauncherPrefs& prefs) {
    prefs = LauncherPrefs{};
    std::ifstream ifs(launcher_prefs_path(root), std::ios::binary);
    if (!ifs) return false;
    std::string body((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonValue doc;
    if (!parse_json(body, doc) || !doc.is_object()) return false;
    if (auto* v = doc.find("models_root")) prefs.models_root = v->as_string("");
    return true;
}

inline bool save_launcher_prefs(const fs::path& root, const LauncherPrefs& prefs, std::string* err_out = nullptr) {
    JsonValue doc = JsonValue::make_object();
    doc.set("models_root", JsonValue::make_string(prefs.models_root));
    const std::string text = dump_json(doc, 2);
    fs::path p = launcher_prefs_path(root);
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        if (err_out) *err_out = "cannot save launcher-prefs.json";
        return false;
    }
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
    return static_cast<bool>(ofs);
}

// Protect immutable production rollback configs (prod-architec-*.json / prod-abl*.json) from accidental overwrite.
inline bool is_protected_prod_profile(const fs::path& path) {
    std::wstring n = path.filename().wstring();
    for (auto& c : n) c = static_cast<wchar_t>(::towlower(c));
    return (n.rfind(L"prod-architec-", 0) == 0 || n.rfind(L"prod-abl", 0) == 0 || n == L"prod-architec.json");
}

inline fs::path default_user_config_path(const fs::path& root) {
    return (root / L"config" / L"architec-user.json").lexically_normal();
}

// Enumerate candidate JSON config profiles under root/config/.
inline std::vector<fs::path> discover_config_profiles(const fs::path& root) {
    std::vector<fs::path> out;
    const fs::path cfg_dir = root / L"config";
    std::error_code ec;
    if (!fs::is_directory(cfg_dir, ec)) return out;
    for (const auto& entry : fs::directory_iterator(cfg_dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        std::wstring fname = entry.path().filename().wstring();
        std::wstring low = fname;
        for (auto& ch : low) ch = static_cast<wchar_t>(::towlower(ch));
        if (low == L"launcher-prefs.json") continue;
        auto ext = entry.path().extension().wstring();
        for (auto& ch : ext) ch = static_cast<wchar_t>(::towlower(ch));
        if (ext == L".json") {
            out.push_back(entry.path());
        }
    }
    std::sort(out.begin(), out.end(), [](const fs::path& a, const fs::path& b) {
        static const std::wstring kM = L"prod-architec-m";
        auto lower = [](const fs::path& p) {
            std::wstring n = p.filename().wstring();
            for (auto& c : n) c = static_cast<wchar_t>(::towlower(c));
            return n;
        };
        auto mnum = [&](const std::wstring& n) -> long long {
            if (n.compare(0, kM.size(), kM) != 0) return -1;
            size_t i = kM.size();
            long long v = -1;
            while (i < n.size() && n[i] >= L'0' && n[i] <= L'9') {
                v = (v < 0 ? 0 : v) * 10 + (n[i] - L'0');
                if (v > 1000000000LL) v = 1000000000LL;
                ++i;
            }
            return v;
        };
        auto rank = [&](const std::wstring& n) -> int {
            if (n == L"architec-user.json") return 0;
            const long long num = mnum(n);
            // Current milestone series: m10..m69 (historical Phase 7-9 used wave codes like m79b, m82, m92c).
            if (num >= 10 && num <= 69) return 1;
            if (num >= 0) return 2;
            if (n == L"prod-architec.json" || n.compare(0, 14, L"prod-architec-") == 0) return 2;
            if (n == L"architec.json") return 3;
            if (n == L"architec.example.json") return 5;
            return 4;
        };
        const std::wstring la = lower(a), lb = lower(b);
        int ra = rank(la), rb = rank(lb);
        if (ra != rb) return ra < rb;
        if (ra == 1) {
            long long na = mnum(la), nb = mnum(lb);
            if (na != nb) return na > nb;
        }
        return la > lb;
    });
    return out;
}

// Check whether a pack directory contains required pack payload files (dense.bin & experts.bin).
inline bool is_valid_model_pack_dir(const fs::path& pack_dir) {
    std::error_code ec;
    if (!fs::is_directory(pack_dir, ec)) return false;
    return fs::is_regular_file(pack_dir / L"dense.bin", ec) &&
           fs::is_regular_file(pack_dir / L"experts.bin", ec);
}

// Discover valid sibling model packs around configured models_root (default: <AppRoot>/models),
// current pack path, and legacy root/data/packs.
inline std::vector<fs::path> discover_model_packs(const LauncherConfig& cfg,
                                                  const fs::path& root,
                                                  const fs::path& models_root = {}) {
    std::vector<fs::path> dirs_to_scan;
    const fs::path mroot = models_root.empty() ? (root / L"models") : models_root;
    dirs_to_scan.push_back(mroot);
    dirs_to_scan.push_back(mroot / L"packs");
    dirs_to_scan.push_back(root / L"models");
    dirs_to_scan.push_back(root / L"models" / L"packs");
    if (!cfg.pack_dir.empty()) {
        fs::path cur(utf8_to_wide(cfg.pack_dir));
        if (!cur.is_absolute()) {
            fs::path base = cfg.cwd.empty() ? root : fs::path(utf8_to_wide(cfg.cwd));
            if (!base.is_absolute()) base = root / base;
            cur = (base / cur).lexically_normal();
        }
        if (cur.has_parent_path()) dirs_to_scan.push_back(cur.parent_path());
    }
    dirs_to_scan.push_back(root / L"data" / L"packs");

    std::vector<fs::path> out;
    std::error_code ec;
    auto push_unique = [&](const fs::path& p) {
        fs::path norm = p.lexically_normal();
        for (const auto& ex : out) {
            if (_wcsicmp(ex.wstring().c_str(), norm.wstring().c_str()) == 0) return;
        }
        out.push_back(norm);
    };

    for (const auto& parent : dirs_to_scan) {
        if (!fs::is_directory(parent, ec)) continue;
        if (is_valid_model_pack_dir(parent)) push_unique(parent);
        for (const auto& entry : fs::directory_iterator(parent, ec)) {
            if (entry.is_directory(ec) && is_valid_model_pack_dir(entry.path())) {
                push_unique(entry.path());
            }
        }
    }
    std::sort(out.begin(), out.end(), [](const fs::path& a, const fs::path& b) {
        return a.filename().wstring() < b.filename().wstring();
    });
    return out;
}

// Search candidate models roots (up to depth 2) for a GGUF shard filename recorded in experts.bin.src.json.
inline fs::path find_shard_gguf(const std::string& shard_name,
                                const fs::path& pack_dir,
                                const LauncherConfig& cfg,
                                const fs::path& root,
                                const fs::path& models_root = {}) {
    if (shard_name.empty()) return {};
    const std::wstring wname = utf8_to_wide(shard_name);
    std::vector<fs::path> search_roots;
    if (!models_root.empty()) {
        search_roots.push_back(models_root);
        if (models_root.has_parent_path()) search_roots.push_back(models_root.parent_path() / L"models");
    }
    search_roots.push_back(root / L"models");
    if (!cfg.native_gguf.empty()) {
        fs::path np(utf8_to_wide(cfg.native_gguf));
        if (np.has_parent_path()) {
            search_roots.push_back(np.parent_path());
            if (np.parent_path().has_parent_path()) search_roots.push_back(np.parent_path().parent_path());
        }
    }
    if (pack_dir.has_parent_path() && pack_dir.parent_path().has_parent_path()) {
        search_roots.push_back(pack_dir.parent_path().parent_path() / L"models");
    }
    search_roots.push_back(root / L"data" / L"models");

    std::error_code ec;
    for (const auto& sr : search_roots) {
        if (!fs::is_directory(sr, ec)) continue;
        fs::path direct = sr / wname;
        if (fs::is_regular_file(direct, ec)) return direct.lexically_normal();
        for (const auto& sub : fs::directory_iterator(sr, ec)) {
            if (!sub.is_directory(ec)) continue;
            fs::path cand = sub.path() / wname;
            if (fs::is_regular_file(cand, ec)) return cand.lexically_normal();
        }
    }
    return {};
}

// Verified model classification for simple Control Vector preset eligibility.
// Zero real .gguf files are bundled in the repo; default vectors are auto-discovered locally
// only for verified standard (non-abliterated) models (IQ3_S normal & future UD-IQ4_XS normal).
enum class VerifiedModelKind {
    None,
    VerifiedIQ3SNormal,
    VerifiedUDIQ4XSNormal,
    AlreadyAbliterated,
};

struct VerifiedCvecPreset {
    VerifiedModelKind kind = VerifiedModelKind::None;
    std::string model_label = "未検証モデル";
    bool eligible = false;          // true only for VerifiedIQ3SNormal / VerifiedUDIQ4XSNormal
    bool has_default_gguf = false;
    fs::path default_gguf_path;
    std::string mode = "project";
    std::string dir = "per-layer";
    int layer_start = 4;
    int layer_end = 44;
    double scale = 1.0;
};

// Scan convention directories for a locally placed Control Vector .gguf (< 128 MiB guard to prevent
// ever matching multi-GB model weight shards).
inline fs::path find_local_default_cvec_gguf(const fs::path& pack_dir,
                                             const fs::path& root,
                                             const fs::path& models_root = {}) {
    std::error_code ec;
    constexpr uintmax_t kMaxCvecBytes = 128ull * 1024ull * 1024ull;
    auto is_small_gguf = [&](const fs::path& p) -> bool {
        if (!fs::is_regular_file(p, ec)) return false;
        auto ext = p.extension().wstring();
        for (auto& c : ext) c = static_cast<wchar_t>(::towlower(c));
        if (ext != L".gguf") return false;
        uintmax_t sz = fs::file_size(p, ec);
        return (!ec && sz > 0 && sz < kMaxCvecBytes);
    };

    if (!pack_dir.empty()) {
        fs::path direct = pack_dir / L"control_vector.gguf";
        if (is_small_gguf(direct)) return direct.lexically_normal();
    }

    std::vector<fs::path> scan_dirs;
    const fs::path mroot = models_root.empty() ? (root / L"models") : models_root;
    scan_dirs.push_back(mroot / L"control_vectors");
    scan_dirs.push_back(mroot / L"abliteration");
    scan_dirs.push_back(root / L"models" / L"control_vectors");
    if (!pack_dir.empty() && pack_dir.has_parent_path() && pack_dir.parent_path().has_parent_path()) {
        fs::path data_root = pack_dir.parent_path().parent_path();
        scan_dirs.push_back(data_root / L"control_vectors");
        scan_dirs.push_back(data_root / L"abliteration");
    }
    scan_dirs.push_back(root / L"data" / L"control_vectors");

    for (const auto& d : scan_dirs) {
        if (!fs::is_directory(d, ec)) continue;
        std::vector<fs::path> matches;
        for (const auto& e : fs::directory_iterator(d, ec)) {
            if (is_small_gguf(e.path())) matches.push_back(e.path().lexically_normal());
        }
        if (!matches.empty()) {
            std::sort(matches.begin(), matches.end());
            return matches.front();
        }
    }
    return {};
}

// Classify active model pack to decide whether simple (one-click preset) Control Vector mode is available.
inline VerifiedCvecPreset detect_verified_cvec_preset(const LauncherConfig& cfg,
                                                      const fs::path& root,
                                                      const fs::path& models_root = {}) {
    VerifiedCvecPreset out;
    fs::path pdir;
    if (!cfg.pack_dir.empty()) {
        pdir = fs::path(utf8_to_wide(cfg.pack_dir));
        if (!pdir.is_absolute()) {
            fs::path base = cfg.cwd.empty() ? root : fs::path(utf8_to_wide(cfg.cwd));
            if (!base.is_absolute()) base = root / base;
            pdir = (base / pdir).lexically_normal();
        }
    }

    std::string combined = to_lower_ascii(wide_to_utf8(pdir.filename().wstring())) + " " +
                           to_lower_ascii(wide_to_utf8(fs::path(utf8_to_wide(cfg.native_gguf)).filename().wstring()));

    // Also inspect <pack>/experts.bin.src.json shard name if present for authoritative identification
    std::error_code ec;
    if (!pdir.empty() && fs::is_regular_file(pdir / L"experts.bin.src.json", ec)) {
        std::ifstream ifs(pdir / L"experts.bin.src.json", std::ios::binary);
        if (ifs) {
            std::string body((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            JsonValue doc;
            if (parse_json(body, doc) && doc.is_object()) {
                if (auto* shards = doc.find("shards"); shards && shards->is_array() && !shards->aval.empty()) {
                    if (auto* n0 = shards->aval[0].find("name"); n0 && n0->is_string()) {
                        combined += " " + to_lower_ascii(n0->sval);
                    }
                }
            }
        }
    }

    const bool is_abl = (combined.find("abliterat") != std::string::npos ||
                         combined.find("_abl") != std::string::npos ||
                         combined.find("-abl") != std::string::npos);
    const bool is_iq3s = (combined.find("iq3_s") != std::string::npos ||
                          combined.find("iq3-s") != std::string::npos);
    const bool is_udiq4 = (combined.find("ud-iq4_xs") != std::string::npos ||
                           combined.find("ud_iq4_xs") != std::string::npos ||
                           combined.find("iq4_xs") != std::string::npos ||
                           combined.find("iq4-xs") != std::string::npos);

    if (is_abl) {
        out.kind = VerifiedModelKind::AlreadyAbliterated;
        out.model_label = is_udiq4 ? "UD-IQ4_XS (既abl版)" : "IQ3_S (既abl版)";
        out.eligible = false;
        return out;
    }
    if (is_udiq4) {
        out.kind = VerifiedModelKind::VerifiedUDIQ4XSNormal;
        out.model_label = "UD-IQ4_XS (通常版)";
        out.eligible = true;
    } else if (is_iq3s) {
        out.kind = VerifiedModelKind::VerifiedIQ3SNormal;
        out.model_label = "IQ3_S (通常版)";
        out.eligible = true;
    } else {
        out.kind = VerifiedModelKind::None;
        out.model_label = "未検証モデル";
        out.eligible = false;
        return out;
    }

    out.default_gguf_path = find_local_default_cvec_gguf(pdir, root, models_root);
    out.has_default_gguf = !out.default_gguf_path.empty();
    return out;
}

// Resolve effective launch config taking verified-model simple preset into account.
inline bool resolve_effective_cvec_config(const LauncherConfig& cfg,
                                          const VerifiedCvecPreset& preset,
                                          LauncherConfig& effective_out,
                                          std::string* err_out = nullptr) {
    effective_out = cfg;
    if (!cfg.cvec_enabled) {
        effective_out.cvec_enabled = false;
        return true;
    }
    if (cfg.cvec_use_preset && preset.eligible) {
        if (!preset.has_default_gguf) {
            if (err_out) {
                *err_out = "対応モデル (" + preset.model_label +
                           ") の既定 Control Vector (.gguf) が見つかりません。models\\control_vectors\\ へ配置するか、詳細設定で GGUF を指定してください。";
            }
            return false;
        }
        effective_out.cvec_path = wide_to_utf8(preset.default_gguf_path.wstring());
        effective_out.cvec_mode = preset.mode;
        effective_out.cvec_dir = preset.dir;
        effective_out.cvec_layer_start = preset.layer_start;
        effective_out.cvec_layer_end = preset.layer_end;
        effective_out.cvec_scale = preset.scale;
        return true;
    }
    if (cfg.cvec_path.empty()) {
        if (err_out) {
            *err_out = "Control Vector を有効にするには、詳細設定タブで .gguf ファイルを指定してください。";
        }
        return false;
    }
    return true;
}

// True if model_name is empty or one of the launcher's own auto-generated names (safe to overwrite).
inline bool is_auto_managed_model_name(std::string_view name) {
    if (name.empty()) return true;
    const std::string low = to_lower_ascii(std::string(name));
    for (const char* pre : {"xe-strata-", "architec-", "qwen3.8-flash-next"}) {
        if (low.rfind(pre, 0) == 0) return true;
    }
    return low == "ud-iq4-xs" || low == "iq3-s" || low == "iq3-s43" || low == "default";
}

// Infer served model name from pack identity. Empty string = leave unchanged.
inline std::string infer_model_name_for_pack(const fs::path& pdir,
                                             const std::string& native_gguf,
                                             const std::string& shard0_name) {
    const std::string combined = to_lower_ascii(
        wide_to_utf8(pdir.filename().wstring()) + " " +
        wide_to_utf8(fs::path(utf8_to_wide(native_gguf)).filename().wstring()) + " " + shard0_name);
    auto has = [&](const char* s) { return combined.find(s) != std::string::npos; };
    if (has("ud-iq4_xs") || has("ud_iq4_xs") || has("iq4_xs") || has("iq4-xs")) {
        if (has("abliterat") || has("_abl") || has("-abl")) return "xe-strata-ud-iq4-xs-abl";
        return "xe-strata-ud-iq4-xs";
    }
    if (has("iq3_s") || has("iq3-s")) return "xe-strata-iq3-s";
    return "";
}

// When the user switches model pack (e.g. iq3_s_abl -> iq3_s43), automatically synchronize:
//  - tokenizer (<pack>/tokenizer if present)
//  - --native, --ple-gguf, and vision.model (resolved via <pack>/experts.bin.src.json shards[0..1])
// Returns true if any companion field was updated.
inline bool sync_pack_companions(LauncherConfig& cfg,
                                 const fs::path& root,
                                 std::vector<std::string>* notes_out = nullptr,
                                 const fs::path& models_root = {}) {
    if (cfg.pack_dir.empty()) return false;
    fs::path pdir(utf8_to_wide(cfg.pack_dir));
    if (!pdir.is_absolute()) {
        fs::path base = cfg.cwd.empty() ? root : fs::path(utf8_to_wide(cfg.cwd));
        if (!base.is_absolute()) base = root / base;
        pdir = (base / pdir).lexically_normal();
    }
    std::error_code ec;
    bool changed = false;
    std::string shard0_name;

    fs::path tok_dir = pdir / L"tokenizer";
    if (fs::is_directory(tok_dir, ec)) {
        std::string tok_u8 = wide_to_utf8(tok_dir.wstring());
        if (cfg.tokenizer_dir != tok_u8) {
            cfg.tokenizer_dir = tok_u8;
            changed = true;
            if (notes_out) notes_out->push_back("tokenizer -> " + tok_u8);
        }
    }

    fs::path src_json = pdir / L"experts.bin.src.json";
    if (fs::is_regular_file(src_json, ec)) {
        std::ifstream ifs(src_json, std::ios::binary);
        if (ifs) {
            std::string body((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            JsonValue doc;
            if (parse_json(body, doc) && doc.is_object()) {
                if (auto* shards = doc.find("shards"); shards && shards->is_array() && !shards->aval.empty()) {
                    if (auto* n0 = shards->aval[0].find("name"); n0 && n0->is_string()) {
                        shard0_name = n0->sval;
                        fs::path g0 = find_shard_gguf(n0->sval, pdir, cfg, root, models_root);
                        if (!g0.empty()) {
                            std::string g0_u8 = wide_to_utf8(g0.wstring());
                            if (cfg.native_gguf != g0_u8) {
                                cfg.native_gguf = g0_u8;
                                changed = true;
                                if (notes_out) notes_out->push_back("--native -> " + g0_u8);
                            }
                            if (!cfg.vision_model.empty() && cfg.vision_model != g0_u8) {
                                cfg.vision_model = g0_u8;
                                changed = true;
                                if (notes_out) notes_out->push_back("vision.model -> " + g0_u8);
                            }
                        }
                    }
                    if (shards->aval.size() >= 2) {
                        if (auto* nlast = shards->aval.back().find("name"); nlast && nlast->is_string()) {
                            fs::path g1 = find_shard_gguf(nlast->sval, pdir, cfg, root, models_root);
                            if (!g1.empty()) {
                                std::string g1_u8 = wide_to_utf8(g1.wstring());
                                if (cfg.ple_gguf != g1_u8) {
                                    cfg.ple_gguf = g1_u8;
                                    changed = true;
                                    if (notes_out) notes_out->push_back("--ple-gguf -> " + g1_u8);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    {
        const std::string inferred = infer_model_name_for_pack(pdir, cfg.native_gguf, shard0_name);
        if (!inferred.empty() && is_auto_managed_model_name(cfg.model_name) && cfg.model_name != inferred) {
            cfg.model_name = inferred;
            changed = true;
            if (notes_out) notes_out->push_back("model_name -> " + inferred);
        }
        if (inferred.rfind("xe-strata-ud-iq4-xs", 0) == 0 && !cfg.expert_cache.empty() &&
            to_lower_ascii(cfg.expert_cache) != "auto") {
            cfg.expert_cache = "auto";
            changed = true;
            if (notes_out) notes_out->push_back("--expert-cache -> auto");
        }
    }
    return changed;
}

}  // namespace archi::launcher
