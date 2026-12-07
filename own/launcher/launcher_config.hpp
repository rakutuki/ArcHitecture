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
    std::string vision_model;
    int max_context = 262144;
    double keepwarm_s = 25.0;
    std::string log_path = "data/logs/architec.log";

    // R3 Language Guard (strictly OFF by default)
    bool lang_guard_enabled = false;
    std::string lang_guard_mode = "off";  // "off" | "auto" | "ja"

    // R2 Control Vector (strictly OFF by default, no bundled .gguf)
    bool cvec_enabled = false;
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
    if (auto* args = doc.find("args"); args && args->is_array()) {
        std::string pack = get_arg_flag(*args, "--pack");
        if (!pack.empty()) cfg.pack_dir = pack;
        cfg.native_gguf = get_arg_flag(*args, "--native");
        cfg.ple_gguf = get_arg_flag(*args, "--ple-gguf");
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
    cfg.cvec_path.clear();
    cfg.cvec_mode = "project";
    cfg.cvec_dir = "per-layer";
    cfg.cvec_layer_start = 4;
    cfg.cvec_layer_end = 44;
    cfg.cvec_scale = 1.0;
    if (auto* cv = doc.find("control_vector"); cv && cv->is_object()) {
        if (auto* v = cv->find("enabled")) cfg.cvec_enabled = v->as_bool(false);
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
inline std::string validate_launcher_config(const LauncherConfig& cfg) {
    if (cfg.host.empty()) return "Bind IP (host) cannot be empty";
    if (cfg.port < 1 || cfg.port > 65535) return "Port must be between 1 and 65535";
    if (cfg.max_context < 1024 || cfg.max_context > 1048576) {
        return "Context length must be between 1024 and 1048576";
    }
    if (!std::isfinite(cfg.cvec_scale) || cfg.cvec_scale < -10.0 || cfg.cvec_scale > 10.0) {
        return "Control Vector scale must be a finite number in [-10.0, 10.0]";
    }
    if (cfg.cvec_enabled && cfg.cvec_path.empty()) {
        return "Control Vector is enabled, but no .gguf file path is selected";
    }
    return {};
}

// Enumerate candidate JSON config profiles under root/config/.
inline std::vector<fs::path> discover_config_profiles(const fs::path& root) {
    std::vector<fs::path> out;
    const fs::path cfg_dir = root / L"config";
    std::error_code ec;
    if (!fs::is_directory(cfg_dir, ec)) return out;
    for (const auto& entry : fs::directory_iterator(cfg_dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        auto ext = entry.path().extension().wstring();
        for (auto& ch : ext) ch = static_cast<wchar_t>(::towlower(ch));
        if (ext == L".json") {
            out.push_back(entry.path());
        }
    }
    std::sort(out.begin(), out.end(), [](const fs::path& a, const fs::path& b) {
        auto rank = [](const fs::path& p) -> int {
            std::wstring n = p.filename().wstring();
            for (auto& c : n) c = static_cast<wchar_t>(::towlower(c));
            if (n.find(L"prod-architec-m27") != std::wstring::npos) return 0;
            if (n.find(L"prod-architec-") != std::wstring::npos) return 1;
            if (n == L"architec.json") return 2;
            if (n == L"architec.example.json") return 4;
            return 3;
        };
        int ra = rank(a), rb = rank(b);
        if (ra != rb) return ra < rb;
        // Prefer lexicographically higher prod-architec-mXX version first
        return a.filename().wstring() > b.filename().wstring();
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

// Discover valid sibling model packs around the current pack path and root/data/packs.
inline std::vector<fs::path> discover_model_packs(const LauncherConfig& cfg, const fs::path& root) {
    std::vector<fs::path> dirs_to_scan;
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
                                const fs::path& root) {
    if (shard_name.empty()) return {};
    const std::wstring wname = utf8_to_wide(shard_name);
    std::vector<fs::path> search_roots;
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

// When the user switches model pack (e.g. iq3_s_abl -> iq3_s43), automatically synchronize:
//  - tokenizer (<pack>/tokenizer if present)
//  - --native, --ple-gguf, and vision.model (resolved via <pack>/experts.bin.src.json shards[0..1])
// Returns true if any companion field was updated.
inline bool sync_pack_companions(LauncherConfig& cfg,
                                 const fs::path& root,
                                 std::vector<std::string>* notes_out = nullptr) {
    if (cfg.pack_dir.empty()) return false;
    fs::path pdir(utf8_to_wide(cfg.pack_dir));
    if (!pdir.is_absolute()) {
        fs::path base = cfg.cwd.empty() ? root : fs::path(utf8_to_wide(cfg.cwd));
        if (!base.is_absolute()) base = root / base;
        pdir = (base / pdir).lexically_normal();
    }
    std::error_code ec;
    bool changed = false;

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
                        fs::path g0 = find_shard_gguf(n0->sval, pdir, cfg, root);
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
                        if (auto* n1 = shards->aval[1].find("name"); n1 && n1->is_string()) {
                            fs::path g1 = find_shard_gguf(n1->sval, pdir, cfg, root);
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
    return changed;
}

}  // namespace archi::launcher
