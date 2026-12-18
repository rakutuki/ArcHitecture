// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Win32 process supervision (CREATE_NO_WINDOW, Job Object KILL_ON_JOB_CLOSE, async pipe reader,
// Named Event graceful shutdown), WinHTTP /health & /metrics poller, and engine log file tailer.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "json_lite.hpp"
#include "log_engine.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winhttp.h>
#endif

namespace archi::launcher {

struct HealthSnapshot {
    bool reachable = false;
    bool loaded = false;
    std::string status = "stopped";
    std::string version;
    int64_t expert_slots = 0;
    int64_t vram_free_mib = -1;
    std::string live_state;
    double tok_s = 0.0;
    bool vision_ready = false;
    bool lang_guard_enabled = false;
    std::string lang_guard_mode = "off";
    bool cvec_enabled = false;
    bool cvec_loaded = false;
    double cvec_scale = 0.0;
    int64_t keepwarm_count = 0;
    std::string engine_failure;
    // v1.3.0 (all optional: older servers simply leave these at their defaults)
    std::string model_name;
    int64_t max_context = 0;
    double ttft_ms_p50 = 0.0;
    int64_t requests_total = 0;
    double uptime_s = 0.0;
    bool conv_enabled = false;
    int64_t conv_count = 0;
    double conv_total_mib = 0.0;
    // Adaptive Looped (Qwen4); empty / 0 when the engine does not report it
    std::string loop_mode;
    int64_t loop_passes = 0;
};

inline bool parse_health_json(std::string_view body, bool& loaded_out, std::string& status_out) {
    JsonValue j;
    if (!parse_json(body, j) || !j.is_object()) return false;
    if (auto* v = j.find("loaded")) loaded_out = v->as_bool(false);
    if (auto* v = j.find("status")) status_out = v->as_string("unknown");
    return true;
}

inline bool parse_metrics_json(std::string_view body, HealthSnapshot& snap) {
    JsonValue j;
    if (!parse_json(body, j) || !j.is_object()) return false;
    if (auto* eng = j.find("engine"); eng && eng->is_object()) {
        if (auto* v = eng->find("version")) snap.version = v->as_string("");
        if (auto* v = eng->find("expert_slots")) snap.expert_slots = v->as_int(0);
        if (auto* v = eng->find("vram_free_mib")) snap.vram_free_mib = v->as_int(-1);
        if (auto* v = eng->find("model"); v && v->is_string()) snap.model_name = v->sval;
        if (auto* v = eng->find("max_context")) snap.max_context = v->as_int(0);
        if (auto* v = eng->find("loop_mode"); v && v->is_string()) snap.loop_mode = v->sval;
        if (auto* v = eng->find("loop_passes")) snap.loop_passes = v->as_int(0);
    }
    {
        const JsonValue* lat = j.find("latency_summary");
        if (!(lat && lat->is_object())) lat = j.find("latency");
        if (lat && lat->is_object()) {
            if (auto* v = lat->find("ttft_ms_p50")) snap.ttft_ms_p50 = v->as_double(0.0);
        }
    }
    if (auto* tot = j.find("totals"); tot && tot->is_object()) {
        if (auto* v = tot->find("requests")) snap.requests_total = v->as_int(0);
    }
    if (auto* v = j.find("uptime_s")) snap.uptime_s = v->as_double(0.0);
    if (auto* cv = j.find("conversations"); cv && cv->is_object()) {
        if (auto* v = cv->find("enabled")) snap.conv_enabled = v->as_bool(false);
        if (auto* v = cv->find("count")) snap.conv_count = v->as_int(0);
        if (auto* v = cv->find("total_mib")) snap.conv_total_mib = v->as_double(0.0);
    }
    if (auto* live = j.find("live"); live && live->is_object()) {
        if (auto* v = live->find("state")) snap.live_state = v->as_string("");
        if (auto* v = live->find("tok_s")) snap.tok_s = v->as_double(0.0);
    }
    if (auto* ef = j.find("engine_failure"); ef && ef->is_string()) {
        snap.engine_failure = ef->sval;
    }
    if (auto* vis = j.find("vision"); vis && vis->is_object()) {
        if (auto* v = vis->find("ready")) snap.vision_ready = v->as_bool(false);
    }
    if (auto* kw = j.find("keepwarm"); kw && kw->is_object()) {
        if (auto* v = kw->find("count")) snap.keepwarm_count = v->as_int(0);
    }
    if (auto* rc = j.find("runtime_control"); rc && rc->is_object()) {
        if (auto* lg = rc->find("lang_guard"); lg && lg->is_object()) {
            if (auto* v = lg->find("enabled")) snap.lang_guard_enabled = v->as_bool(false);
            if (auto* v = lg->find("mode")) snap.lang_guard_mode = v->as_string("off");
        }
        if (auto* cv = rc->find("control_vector"); cv && cv->is_object()) {
            if (auto* v = cv->find("enabled")) snap.cvec_enabled = v->as_bool(false);
            if (auto* v = cv->find("loaded")) snap.cvec_loaded = v->as_bool(false);
            if (auto* v = cv->find("default_scale")) snap.cvec_scale = v->as_double(0.0);
        }
    }
    return true;
}

// One-line live status for the main bar (UTF-8). Pure; unit-tested.
inline std::string format_live_metrics_summary(const HealthSnapshot& s, const std::string& fallback_pack_label) {
    auto num = [](double v, int prec) {
        char b[48];
        std::snprintf(b, sizeof b, "%.*f", prec, v);
        return std::string(b);
    };
    std::string o = "モデル: " + (s.model_name.empty() ? fallback_pack_label : s.model_name);
    o += " | slots=" + std::to_string(s.expert_slots);
    if (s.vram_free_mib >= 0) o += " | VRAM空き " + std::to_string(s.vram_free_mib) + " MiB";
    if (s.tok_s > 0.0) o += " | " + num(s.tok_s, 1) + " tok/s";
    else if (s.ttft_ms_p50 > 0.0) o += " | TTFT " + num(s.ttft_ms_p50, 0) + "ms";
    const bool is_m5_ver = (s.version.find("architec-m5") != std::string::npos);
    o += std::string(" | Vision: ") + (is_m5_ver ? "非対応(テキスト専用)" : (s.vision_ready ? "OK" : "待機"));
    o += " | 日本語ガード: " + (is_m5_ver ? std::string("不要(M5ネイティブ)") : (s.lang_guard_enabled ? s.lang_guard_mode : std::string("OFF")));
    o += " | ステアリング: ";
    if (s.cvec_enabled) o += "ON(" + num(s.cvec_scale, 2) + ")";
    else o += "OFF";
    if (s.conv_enabled) o += " | 会話: " + std::to_string(s.conv_count) + "件 (" + num(s.conv_total_mib, 1) + "MiB)";
    if (!s.loop_mode.empty() && s.loop_mode != "off") {
        o += " | Loop: " + s.loop_mode + "(" + std::to_string(s.loop_passes) + "P)";
    }
    return o;
}

// OpenAI-compatible base URL for clients (wildcard / empty bind hosts map to loopback).
inline std::string build_api_base_url(const std::string& host, int port) {
    std::string h = host;
    if (h.empty() || h == "0.0.0.0" || h == "::") h = "127.0.0.1";
    return "http://" + h + ":" + std::to_string(port) + "/v1";
}

// ---- Saved conversations (/v1/conversations) -------------------------------------------------------------
// Same contract as own/serve/conversations.py: 1..128 chars of [A-Za-z0-9._-], never "." or "..".
inline bool is_valid_conversation_id(std::string_view id) {
    if (id.empty() || id.size() > 128) return false;
    if (id == "." || id == "..") return false;
    for (char c : id) {
        const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
                        c == '.' || c == '_' || c == '-';
        if (!ok) return false;
    }
    return true;
}

struct ConversationItem {
    std::string id;
    std::string kind;
    int64_t files = 0;
    int64_t bytes = 0;
    double mib = 0.0;
    double mtime = 0.0;
    bool compressed = false;
};

struct ConversationListSnapshot {
    bool ok = false;
    bool enabled = false;
    int64_t count = 0;
    int64_t total_bytes = 0;
    double total_mib = 0.0;
    std::vector<ConversationItem> items;
    std::string error;
    int http_status = 0;
};

// Parses a GET /v1/conversations body. Unknown / missing keys (e.g. "dir") are tolerated; http_status is kept.
inline bool parse_conversations_json(std::string_view body, ConversationListSnapshot& out) {
    const int keep_status = out.http_status;
    out = ConversationListSnapshot{};
    out.http_status = keep_status;
    JsonValue j;
    if (!parse_json(body, j) || !j.is_object()) {
        out.error = "invalid JSON";
        return false;
    }
    if (auto* v = j.find("enabled")) out.enabled = v->as_bool(false);
    if (auto* v = j.find("total_bytes")) out.total_bytes = v->as_int(0);
    if (auto* v = j.find("total_mib")) out.total_mib = v->as_double(0.0);
    if (auto* arr = j.find("items"); arr && arr->is_array()) {
        for (const auto& it : arr->aval) {
            if (!it.is_object()) continue;
            ConversationItem ci;
            if (auto* v = it.find("id"); v && v->is_string()) ci.id = v->sval;
            if (ci.id.empty()) continue;
            if (auto* v = it.find("kind")) ci.kind = v->as_string("");
            if (auto* v = it.find("files")) ci.files = v->as_int(0);
            if (auto* v = it.find("bytes")) ci.bytes = v->as_int(0);
            if (auto* v = it.find("mib")) ci.mib = v->as_double(0.0);
            else ci.mib = static_cast<double>(ci.bytes) / (1024.0 * 1024.0);
            if (auto* v = it.find("mtime")) ci.mtime = v->as_double(0.0);
            if (auto* v = it.find("compressed")) ci.compressed = v->as_bool(false);
            out.items.push_back(std::move(ci));
        }
    }
    out.count = static_cast<int64_t>(out.items.size());
    if (auto* v = j.find("count")) out.count = v->as_int(out.count);
    out.ok = true;
    return true;
}

// One list-box row (UTF-8): "<id>  |  <kind>  |  <MiB> MiB  |  <files> files  |  ACZ1 | raw".
inline std::string format_conversation_list_row(const ConversationItem& item) {
    char mib[48];
    std::snprintf(mib, sizeof mib, "%.2f", item.mib);
    std::string o = item.id;
    o += "  |  " + (item.kind.empty() ? std::string("-") : item.kind);
    o += "  |  " + std::string(mib) + " MiB";
    o += "  |  " + std::to_string(item.files) + " files";
    o += item.compressed ? "  |  ACZ1" : "  |  raw";
    return o;
}

#ifdef _WIN32

// API key for the local server (ARCHI_API_KEY), UTF-8; empty when unset. CR/LF-bearing values are rejected.
inline std::string get_env_api_key() {
    DWORD need = ::GetEnvironmentVariableW(L"ARCHI_API_KEY", nullptr, 0);
    if (need == 0) return {};
    std::wstring buf(need, L'\0');
    DWORD got = ::GetEnvironmentVariableW(L"ARCHI_API_KEY", buf.data(), need);
    buf.resize(got);
    std::string key = wide_to_utf8(buf);
    const auto b = key.find_first_not_of(" \t");
    const auto e = key.find_last_not_of(" \t");
    key = (b == std::string::npos) ? std::string() : key.substr(b, e - b + 1);
    if (key.find_first_of("\r\n") != std::string::npos) return {};
    return key;
}

// Pure WinHTTP request helper (zero external dependencies, bypasses system proxy for localhost).
// When api_key is non-empty an "Authorization: Bearer <key>" header is attached. Returns true on HTTP 2xx.
inline bool http_request_local(const std::wstring& method, const std::string& host, int port,
                               const std::wstring& path, int timeout_ms, std::string& body_out,
                               int* status_out = nullptr, const std::string& api_key = "") {
    body_out.clear();
    if (status_out) *status_out = 0;

    std::string connect_host = host;
    if (connect_host.empty() || connect_host == "0.0.0.0" || connect_host == "::") {
        connect_host = "127.0.0.1";
    }
    std::wstring whost = utf8_to_wide(connect_host);

    HINTERNET hSession = ::WinHttpOpen(L"ArcHitectureLauncher/1.0",
                                       WINHTTP_ACCESS_TYPE_NO_PROXY,
                                       WINHTTP_NO_PROXY_NAME,
                                       WINHTTP_NO_PROXY_BYPASS, 0);
    if (!hSession) return false;
    ::WinHttpSetTimeouts(hSession, timeout_ms, timeout_ms, timeout_ms, timeout_ms);

    HINTERNET hConnect = ::WinHttpConnect(hSession, whost.c_str(), static_cast<INTERNET_PORT>(port), 0);
    if (!hConnect) {
        ::WinHttpCloseHandle(hSession);
        return false;
    }

    HINTERNET hRequest = ::WinHttpOpenRequest(hConnect, method.c_str(), path.c_str(),
                                              nullptr, WINHTTP_NO_REFERER,
                                              WINHTTP_DEFAULT_ACCEPT_TYPES, 0);
    if (!hRequest) {
        ::WinHttpCloseHandle(hConnect);
        ::WinHttpCloseHandle(hSession);
        return false;
    }

    if (!api_key.empty() && api_key.find_first_of("\r\n") == std::string::npos) {
        const std::wstring hdr = L"Authorization: Bearer " + utf8_to_wide(api_key);
        ::WinHttpAddRequestHeaders(hRequest, hdr.c_str(), static_cast<DWORD>(-1L), WINHTTP_ADDREQ_FLAG_ADD);
    }

    bool ok = false;
    if (::WinHttpSendRequest(hRequest, WINHTTP_NO_ADDITIONAL_HEADERS, 0,
                             WINHTTP_NO_REQUEST_DATA, 0, 0, 0) &&
        ::WinHttpReceiveResponse(hRequest, nullptr)) {
        DWORD status = 0;
        DWORD sz = sizeof(status);
        if (::WinHttpQueryHeaders(hRequest,
                                  WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                                  WINHTTP_HEADER_NAME_BY_INDEX, &status, &sz,
                                  WINHTTP_NO_HEADER_INDEX)) {
            if (status_out) *status_out = static_cast<int>(status);
            DWORD avail = 0;
            while (::WinHttpQueryDataAvailable(hRequest, &avail) && avail > 0) {
                if (body_out.size() + avail > 2 * 1024 * 1024) break;
                size_t old_sz = body_out.size();
                body_out.resize(old_sz + avail);
                DWORD read_n = 0;
                if (!::WinHttpReadData(hRequest, body_out.data() + old_sz, avail, &read_n)) {
                    body_out.resize(old_sz);
                    break;
                }
                body_out.resize(old_sz + read_n);
                if (read_n == 0) break;
            }
            ok = (status >= 200 && status < 300);
        }
    }

    ::WinHttpCloseHandle(hRequest);
    ::WinHttpCloseHandle(hConnect);
    ::WinHttpCloseHandle(hSession);
    return ok;
}

// GET wrapper (kept for /health and /metrics); attaches ARCHI_API_KEY when it is set in the environment.
inline bool http_get_local(const std::string& host, int port, const std::wstring& path,
                           int timeout_ms, std::string& body_out, int* status_out = nullptr) {
    return http_request_local(L"GET", host, port, path, timeout_ms, body_out, status_out, get_env_api_key());
}

// GET /v1/conversations (blocking: call from a worker thread).
inline ConversationListSnapshot fetch_conversations_local(const std::string& host, int port, int timeout_ms = 2000) {
    ConversationListSnapshot snap;
    std::string body;
    int code = 0;
    const bool ok = http_request_local(L"GET", host, port, L"/v1/conversations", timeout_ms, body, &code,
                                       get_env_api_key());
    snap.http_status = code;
    if (!ok) {
        snap.error = code == 0 ? "サーバーに接続できません"
                               : (code == 401 ? "認証エラー (HTTP 401: ARCHI_API_KEY を確認してください)"
                                              : "HTTP " + std::to_string(code));
        return snap;
    }
    if (!parse_conversations_json(body, snap)) {
        snap.http_status = code;
        if (snap.error.empty()) snap.error = "応答の解析に失敗しました";
    }
    return snap;
}

// DELETE /v1/conversations/<id> (blocking: call from a worker thread). The id is validated first.
inline bool delete_conversation_local(const std::string& host, int port, const std::string& session_id,
                                      std::string& err_out, int* status_out = nullptr, int timeout_ms = 5000) {
    err_out.clear();
    if (status_out) *status_out = 0;
    if (!is_valid_conversation_id(session_id)) {
        err_out = "不正なセッション ID です";
        return false;
    }
    std::string body;
    int code = 0;
    const bool ok = http_request_local(L"DELETE", host, port, L"/v1/conversations/" + utf8_to_wide(session_id),
                                       timeout_ms, body, &code, get_env_api_key());
    if (status_out) *status_out = code;
    if (ok) return true;
    if (code == 0) err_out = "サーバーに接続できません";
    else if (code == 404) err_out = "会話が見つかりません (HTTP 404)";
    else if (code == 401) err_out = "認証エラー (HTTP 401: ARCHI_API_KEY を確認してください)";
    else err_out = "HTTP " + std::to_string(code);
    return false;
}

inline HealthSnapshot poll_server_health(const std::string& host, int port, int timeout_ms = 1200) {
    HealthSnapshot snap;
    std::string health_body;
    int code = 0;
    if (!http_get_local(host, port, L"/health", timeout_ms, health_body, &code)) {
        return snap;
    }
    snap.reachable = true;
    parse_health_json(health_body, snap.loaded, snap.status);
    std::string metrics_body;
    if (http_get_local(host, port, L"/metrics", timeout_ms, metrics_body, &code)) {
        parse_metrics_json(metrics_body, snap);
    }
    return snap;
}

// Returns true if the current process has Administrator (elevated) privileges.
inline bool is_process_elevated() {
    HANDLE hTok = nullptr;
    if (!::OpenProcessToken(::GetCurrentProcess(), TOKEN_QUERY, &hTok)) return false;
    TOKEN_ELEVATION elev{};
    DWORD ret = 0;
    BOOL ok = ::GetTokenInformation(hTok, TokenElevation, &elev, sizeof(elev), &ret);
    ::CloseHandle(hTok);
    return ok && elev.TokenIsElevated != 0;
}

// Construct a Windows Unicode environment block merging current process env (or explicit base_env) + overrides.
inline std::vector<wchar_t> build_merged_env_block(const std::map<std::wstring, std::wstring>& overrides,
                                                   const std::vector<std::wstring>& prepend_paths = {},
                                                   const std::map<std::wstring, std::wstring>* base_env = nullptr) {
    struct CaseInsensitiveLess {
        bool operator()(const std::wstring& a, const std::wstring& b) const {
            return _wcsicmp(a.c_str(), b.c_str()) < 0;
        }
    };
    std::map<std::wstring, std::wstring, CaseInsensitiveLess> env_map;
    if (base_env && !base_env->empty()) {
        for (const auto& kv : *base_env) {
            if (!kv.first.empty()) env_map[kv.first] = kv.second;
        }
    } else if (wchar_t* block = ::GetEnvironmentStringsW()) {
        for (const wchar_t* p = block; *p != L'\0'; p += wcslen(p) + 1) {
            std::wstring_view entry(p);
            size_t eq = entry.find(L'=');
            if (eq != std::wstring_view::npos && eq > 0) {
                env_map[std::wstring(entry.substr(0, eq))] = std::wstring(entry.substr(eq + 1));
            }
        }
        ::FreeEnvironmentStringsW(block);
    }
    if (!prepend_paths.empty()) {
        std::wstring prefix;
        for (const auto& d : prepend_paths) {
            if (!d.empty()) {
                if (!prefix.empty()) prefix.push_back(L';');
                prefix.append(d);
            }
        }
        auto it = env_map.find(L"PATH");
        if (it != env_map.end() && !it->second.empty()) {
            it->second = prefix + L";" + it->second;
        } else {
            env_map[L"PATH"] = prefix;
        }
    }
    for (const auto& kv : overrides) {
        env_map[kv.first] = kv.second;
    }

    std::vector<wchar_t> out;
    for (const auto& kv : env_map) {
        out.insert(out.end(), kv.first.begin(), kv.first.end());
        out.push_back(L'=');
        out.insert(out.end(), kv.second.begin(), kv.second.end());
        out.push_back(L'\0');
    }
    out.push_back(L'\0');
    return out;
}

// Managed child process with CREATE_NO_WINDOW, Job Object (KILL_ON_JOB_CLOSE),
// deadlock-free async pipe reader thread, and Named Event graceful shutdown.
class ManagedProcess {
public:
    using LineCallback = std::function<void(const std::wstring&)>;
    using ExitCallback = std::function<void(DWORD)>;

    ManagedProcess() = default;
    ~ManagedProcess() { stop(4000); }

    ManagedProcess(const ManagedProcess&) = delete;
    ManagedProcess& operator=(const ManagedProcess&) = delete;

    bool start(const std::wstring& cmdline,
               const std::wstring& work_dir,
               const std::map<std::wstring, std::wstring>& env_overrides,
               const std::vector<std::wstring>& prepend_paths,
               LineCallback on_line,
               ExitCallback on_exit,
               std::string* err_out = nullptr,
               const std::map<std::wstring, std::wstring>* base_env = nullptr) {
        stop(2000);

        // Create Job Object with KILL_ON_JOB_CLOSE so no child (python / architec / vision) can ever leak
        HANDLE hJob = ::CreateJobObjectW(nullptr, nullptr);
        if (!hJob) {
            if (err_out) *err_out = "CreateJobObjectW failed";
            return false;
        }
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli{};
        jeli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (!::SetInformationJobObject(hJob, JobObjectExtendedLimitInformation, &jeli, sizeof(jeli))) {
            ::CloseHandle(hJob);
            if (err_out) *err_out = "SetInformationJobObject failed";
            return false;
        }

        // Create unique Named Event for cooperative graceful shutdown (server.py listens on ARCHI_SHUTDOWN_EVENT)
        static std::atomic<uint64_t> seq{1};
        std::wstring ev_name = L"Local\\ArcHitectureLauncherStop_" +
                               std::to_wstring(::GetCurrentProcessId()) + L"_" +
                               std::to_wstring(seq.fetch_add(1));
        HANDLE hStopEv = ::CreateEventW(nullptr, TRUE, FALSE, ev_name.c_str());

        // Create stdout/stderr anonymous pipe with non-inheritable parent read end (prevents EOF deadlock)
        SECURITY_ATTRIBUTES sa{};
        sa.nLength = sizeof(sa);
        sa.bInheritHandle = TRUE;
        HANDLE hReadPipe = nullptr, hWritePipe = nullptr;
        if (!::CreatePipe(&hReadPipe, &hWritePipe, &sa, 64 * 1024)) {
            if (hStopEv) ::CloseHandle(hStopEv);
            ::CloseHandle(hJob);
            if (err_out) *err_out = "CreatePipe failed";
            return false;
        }
        ::SetHandleInformation(hReadPipe, HANDLE_FLAG_INHERIT, 0);

        // NUL stdin so children never block waiting for console input
        HANDLE hNullIn = ::CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                       &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);

        std::map<std::wstring, std::wstring> merged_ov = env_overrides;
        merged_ov[L"ARCHI_NO_WINDOW"] = L"1";
        merged_ov[L"PYTHONUTF8"] = L"1";
        merged_ov[L"PYTHONIOENCODING"] = L"utf-8";
        if (hStopEv) {
            merged_ov[L"ARCHI_SHUTDOWN_EVENT"] = ev_name;
        }
        auto env_block = build_merged_env_block(merged_ov, prepend_paths, base_env);

        STARTUPINFOW si{};
        si.cb = sizeof(si);
        si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
        si.wShowWindow = SW_HIDE;
        si.hStdInput = (hNullIn != INVALID_HANDLE_VALUE) ? hNullIn : nullptr;
        si.hStdOutput = hWritePipe;
        si.hStdError = hWritePipe;

        PROCESS_INFORMATION pi{};
        std::wstring mutable_cmd = cmdline;
        const wchar_t* cwd_ptr = work_dir.empty() ? nullptr : work_dir.c_str();
        DWORD flags = CREATE_NO_WINDOW | CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT;

        BOOL ok = ::CreateProcessW(nullptr, mutable_cmd.data(), nullptr, nullptr, TRUE,
                                   flags, env_block.data(), cwd_ptr, &si, &pi);

        // Parent MUST close its copy of child pipe handles immediately so ReadFile sees EOF on child exit
        ::CloseHandle(hWritePipe);
        if (hNullIn != INVALID_HANDLE_VALUE) ::CloseHandle(hNullIn);

        if (!ok) {
            DWORD gle = ::GetLastError();
            ::CloseHandle(hReadPipe);
            if (hStopEv) ::CloseHandle(hStopEv);
            ::CloseHandle(hJob);
            if (err_out) *err_out = "CreateProcessW failed (err=" + std::to_string(gle) + ")";
            return false;
        }

        // Assign while suspended (zero race window for grand-child spawns) then resume
        ::AssignProcessToJobObject(hJob, pi.hProcess);
        ::ResumeThread(pi.hThread);
        ::CloseHandle(pi.hThread);

        {
            std::lock_guard<std::mutex> lk(mu_);
            hJob_ = hJob;
            hProc_ = pi.hProcess;
            hStopEvent_ = hStopEv;
            pid_ = pi.dwProcessId;
            running_.store(true);
        }

        reader_thread_ = std::thread([this, hReadPipe, hProc = pi.hProcess,
                                      on_line = std::move(on_line),
                                      on_exit = std::move(on_exit)]() {
            TextStreamDecoder dec;
            char buf[4096];
            DWORD got = 0;
            while (::ReadFile(hReadPipe, buf, sizeof(buf), &got, nullptr) && got > 0) {
                auto lines = dec.feed(std::string_view(buf, got));
                if (on_line) {
                    for (const auto& ln : lines) on_line(ln);
                }
            }
            auto tail = dec.flush();
            if (on_line) {
                for (const auto& ln : tail) on_line(ln);
            }
            ::CloseHandle(hReadPipe);

            ::WaitForSingleObject(hProc, INFINITE);
            DWORD exit_code = 0;
            ::GetExitCodeProcess(hProc, &exit_code);
            running_.store(false);
            if (on_exit) on_exit(exit_code);
        });

        return true;
    }

    // Cooperative graceful stop via Named Event, escalating to Job Object termination on timeout.
    void stop(DWORD graceful_timeout_ms = 8000) {
        HANDLE hProc = nullptr;
        HANDLE hJob = nullptr;
        HANDLE hStop = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            hProc = hProc_;
            hJob = hJob_;
            hStop = hStopEvent_;
        }

        if (hStop) {
            ::SetEvent(hStop);
        }
        if (hProc) {
            DWORD w = ::WaitForSingleObject(hProc, graceful_timeout_ms);
            if (w == WAIT_TIMEOUT && hJob) {
                ::TerminateJobObject(hJob, 1);
                ::WaitForSingleObject(hProc, 3000);
            }
        }
        if (reader_thread_.joinable() && reader_thread_.get_id() != std::this_thread::get_id()) {
            reader_thread_.join();
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (hJob_) {
            // Closing Job Object with KILL_ON_JOB_CLOSE guarantees zero surviving descendant processes
            ::CloseHandle(hJob_);
            hJob_ = nullptr;
        }
        if (hProc_) {
            ::CloseHandle(hProc_);
            hProc_ = nullptr;
        }
        if (hStopEvent_) {
            ::CloseHandle(hStopEvent_);
            hStopEvent_ = nullptr;
        }
        pid_ = 0;
        running_.store(false);
    }

    bool is_running() const { return running_.load(); }
    DWORD pid() const {
        std::lock_guard<std::mutex> lk(mu_);
        return pid_;
    }

private:
    mutable std::mutex mu_;
    HANDLE hJob_ = nullptr;
    HANDLE hProc_ = nullptr;
    HANDLE hStopEvent_ = nullptr;
    DWORD pid_ = 0;
    std::atomic<bool> running_{false};
    std::thread reader_thread_;
};

// Non-blocking file tailer for engine stderr logs (e.g. logs/engine.log).
class LogFileTailer {
public:
    void attach(const std::filesystem::path& path, bool start_at_end = true) {
        path_ = path;
        offset_ = 0;
        dec_.reset();
        if (start_at_end && !path_.empty()) {
            std::error_code ec;
            auto sz = std::filesystem::file_size(path_, ec);
            if (!ec) offset_ = sz;
        }
    }

    void detach() {
        path_.clear();
        offset_ = 0;
        dec_.reset();
    }

    std::vector<std::wstring> poll() {
        std::vector<std::wstring> out;
        if (path_.empty()) return out;
        std::error_code ec;
        if (!std::filesystem::is_regular_file(path_, ec)) return out;
        uint64_t sz = std::filesystem::file_size(path_, ec);
        if (ec) return out;
        if (sz < offset_) offset_ = 0;  // File truncated/rotated
        if (sz == offset_) return out;

        std::ifstream ifs(path_, std::ios::binary);
        if (!ifs) return out;
        ifs.seekg(static_cast<std::streamoff>(offset_), std::ios::beg);
        constexpr size_t kMaxChunk = 65536;
        size_t to_read = static_cast<size_t>(std::min<uint64_t>(sz - offset_, kMaxChunk));
        std::string buf(to_read, '\0');
        ifs.read(buf.data(), static_cast<std::streamsize>(to_read));
        std::streamsize got = ifs.gcount();
        if (got > 0) {
            offset_ += static_cast<uint64_t>(got);
            out = dec_.feed(std::string_view(buf.data(), static_cast<size_t>(got)));
        }
        return out;
    }

private:
    std::filesystem::path path_;
    uint64_t offset_ = 0;
    TextStreamDecoder dec_;
};

#endif  // _WIN32

}  // namespace archi::launcher
