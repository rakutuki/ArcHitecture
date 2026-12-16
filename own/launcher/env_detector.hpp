// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Automatic environment & toolchain detector + offline build command generator.
// Detects:
//  (1) Prebuilt binaries (architec.exe, architec-vision.exe)
//  (2) Python .venv / system Python & own/serve/server.py (supports side-by-side prod layouts)
//  (3) Model pack / GGUF presence
//  (4) Build toolchain (Intel oneAPI setvars.bat, CMake, Ninja, Visual Studio Build Tools)
#pragma once

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "launcher_config.hpp"
#include "log_engine.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <intrin.h>
#endif

namespace archi::launcher {

namespace fs = std::filesystem;

enum class BuildPreset {
    GenericX86_64V3Release = 0,    // ArcHitecture-H default: generic x86-64-v3 CPU + Arc Pro B70/B65 (architec + vision + launcher)
    GenericX86_64V3WithTests = 1,  // generic x86-64-v3, every target + pure-MIT test suites
    Zen5B70Release = 2,            // Zen 5 native (-march=native, AVX-512) + B70
    Zen5B70WithTests = 3,          // Zen 5 native, every target + pure-MIT test suites
    CpuOnlyTools = 4,              // architec-vision + architec-launcher (fast CPU-only build, generic x86-64-v3)
};

/// The order of the GUI preset drop-down (index 0 = default recommendation).
inline constexpr std::array<BuildPreset, 5> kBuildPresetOrder = {
    BuildPreset::GenericX86_64V3Release, BuildPreset::GenericX86_64V3WithTests, BuildPreset::Zen5B70Release,
    BuildPreset::Zen5B70WithTests, BuildPreset::CpuOnlyTools};

inline bool build_preset_is_zen5(BuildPreset p) {
    return p == BuildPreset::Zen5B70Release || p == BuildPreset::Zen5B70WithTests;
}
inline bool build_preset_with_tests(BuildPreset p) {
    return p == BuildPreset::GenericX86_64V3WithTests || p == BuildPreset::Zen5B70WithTests;
}
/// The CMake ARCHI_CPU_TARGET value a preset builds.
inline const wchar_t* build_preset_cpu_target(BuildPreset p) {
    return build_preset_is_zen5(p) ? L"zen5-b70-native" : L"generic-x86_64-v3";
}

inline std::wstring build_preset_id(BuildPreset p) {
    switch (p) {
        case BuildPreset::GenericX86_64V3Release: return L"generic-x86_64-v3-release";
        case BuildPreset::GenericX86_64V3WithTests: return L"generic-x86_64-v3-with-tests";
        case BuildPreset::Zen5B70Release: return L"zen5-b70-release";
        case BuildPreset::Zen5B70WithTests: return L"zen5-b70-with-tests";
        case BuildPreset::CpuOnlyTools: return L"vision-and-launcher-only";
    }
    return L"generic-x86_64-v3-release";
}

inline std::wstring build_preset_label(BuildPreset p) {
    switch (p) {
        case BuildPreset::GenericX86_64V3Release:
            return L"汎用 x86-64-v3 + Arc Pro B70/B65 Release (既定推奨: architec + vision + launcher)";
        case BuildPreset::GenericX86_64V3WithTests:
            return L"汎用 x86-64-v3 + Arc Pro B70/B65 全ターゲット + 純 MIT テスト (Release)";
        case BuildPreset::Zen5B70Release:
            return L"Zen 5 ネイティブ + B70 Release (AVX-512 全面, architec + vision + launcher)";
        case BuildPreset::Zen5B70WithTests:
            return L"Zen 5 ネイティブ + B70 全ターゲット + 純 MIT テスト (Release)";
        case BuildPreset::CpuOnlyTools:
            return L"CPU ツールのみ高速ビルド (vision + launcher)";
    }
    return L"汎用 x86-64-v3 + Arc Pro B70/B65 Release";
}

/// Accepts the new ids and every older id ("zen5-b70-release", "with-tests", "full", "cpu-only", "tools", ...).
/// Unknown / empty -> GenericX86_64V3Release (the ArcHitecture-H default).
inline BuildPreset parse_build_preset(std::string_view s) {
    const std::string low = to_lower_ascii(s);
    if (low == "generic-x86_64-v3-with-tests" || low == "generic-with-tests" || low == "generic-full") {
        return BuildPreset::GenericX86_64V3WithTests;
    }
    if (low == "zen5-b70-with-tests" || low == "with-tests" || low == "full") {
        return BuildPreset::Zen5B70WithTests;
    }
    if (low == "zen5-b70-release" || low == "zen5" || low == "zen5-b70" || low == "zen5-b70-native") {
        return BuildPreset::Zen5B70Release;
    }
    if (low == "vision-and-launcher-only" || low == "cpu-only" || low == "tools") {
        return BuildPreset::CpuOnlyTools;
    }
    return BuildPreset::GenericX86_64V3Release;
}

/// Host CPU class from the three CPUID/XCR0 facts: "AVX-512", "AVX2+AVX-VNNI", "AVX2 (x86-64-v3)", "pre-AVX2".
inline std::string classify_cpu_isa(bool avx2, bool avxvnni, bool avx512) {
    if (!avx2) return "pre-AVX2";
    if (avx512) return "AVX-512";
    if (avxvnni) return "AVX2+AVX-VNNI";
    return "AVX2 (x86-64-v3)";
}

#if defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__))
#if defined(__clang__)
__attribute__((target("xsave"), noinline))
#endif
inline unsigned long long read_xcr0_for_isa() { return _xgetbv(0); }

inline std::string detect_cpu_isa() {
    int x[4] = {0, 0, 0, 0};
    __cpuidex(x, 0, 0);
    if (x[0] < 7) return classify_cpu_isa(false, false, false);
    __cpuidex(x, 1, 0);
    const unsigned ecx1 = static_cast<unsigned>(x[2]);
    // FMA (12), OSXSAVE (27), AVX (28), F16C (29)
    if (!((ecx1 >> 12) & 1u) || !((ecx1 >> 27) & 1u) || !((ecx1 >> 28) & 1u) || !((ecx1 >> 29) & 1u))
        return classify_cpu_isa(false, false, false);
    const unsigned long long xcr0 = read_xcr0_for_isa();
    if ((xcr0 & 0x6) != 0x6) return classify_cpu_isa(false, false, false);
    __cpuidex(x, 7, 0);
    const unsigned max_sub = static_cast<unsigned>(x[0]);
    const unsigned ebx7 = static_cast<unsigned>(x[1]), ecx7 = static_cast<unsigned>(x[2]);
    if (!((ebx7 >> 5) & 1u)) return classify_cpu_isa(false, false, false);
    const bool avx512 = (xcr0 & 0xE6) == 0xE6 && ((ebx7 >> 16) & 1u) && ((ebx7 >> 30) & 1u) && ((ebx7 >> 31) & 1u) &&
                        ((ecx7 >> 11) & 1u);
    bool vnni = false;
    if (max_sub >= 1) {
        __cpuidex(x, 7, 1);
        vnni = ((static_cast<unsigned>(x[0]) >> 4) & 1u) != 0;
    }
    return classify_cpu_isa(true, vnni, avx512);
}
#else
inline std::string detect_cpu_isa() { return "unknown"; }
#endif

struct EnvironmentStatus {
    fs::path root_dir;
    fs::path source_dir;  // Where CMakeLists.txt lives (may equal root_dir)

    // (1) Binaries
    bool has_engine_exe = false;
    fs::path engine_exe;
    bool has_vision_exe = false;
    fs::path vision_exe;

    // (2) Python & serve layer
    bool has_venv_python = false;
    fs::path python_exe;
    bool has_server_py = false;
    fs::path server_py;
    fs::path serve_pythonpath;  // Directory to prepend to PYTHONPATH (e.g. own-serve-m27 or root)

    // (3) Model / Pack
    bool has_model_pack = false;
    fs::path model_pack_path;
    bool has_native_gguf = false;
    fs::path native_gguf_path;
    bool has_config_file = false;
    fs::path config_file;

    // (3b) Adaptive Looped sidecar (Qwen4 only, optional)
    bool has_loop_adapter = false;
    std::string loop_adapter_path;

    // (4) Build toolchain
    bool has_source_tree = false;
    bool has_oneapi_setvars = false;
    fs::path oneapi_setvars;
    fs::path oneapi_root;
    bool has_cmake = false;
    fs::path cmake_exe;
    bool has_ninja = false;
    fs::path ninja_exe;
    bool has_vs_build_tools = false;
    fs::path vs_install_dir;

    // (5) Host CPU class (CPUID/XCR0): "AVX-512" | "AVX2+AVX-VNNI" | "AVX2 (x86-64-v3)" | "pre-AVX2"
    std::string cpu_isa;

    // (5b) Wave 6 Stage S1-3: display adapter / iGPU UMA detection (pure Win32 user32, zero GPU DLL dependency)
    std::string gpu_adapter_name;
    bool is_igpu_uma = false;

    // (6) v1.4.0 RAM / commit-limit snapshot (GlobalMemoryStatusEx)
    RamStatus ram;

    // (7) ArcHitecture-X (DeepSeek-V4.1-Flash-1214 748B Dual-NVMe) asset status
    Ds4AssetStatus ds4_assets;

    bool ready_to_launch() const {
        return has_engine_exe && has_venv_python && has_server_py && has_config_file;
    }

    bool ready_to_build() const {
        return has_source_tree && has_oneapi_setvars && has_cmake && has_ninja;
    }

    bool ready_to_build_cpu_only() const {
        return has_source_tree && has_cmake && has_ninja && (has_oneapi_setvars || has_vs_build_tools);
    }
};

using EnvironmentReport = EnvironmentStatus;

// Query live RAM / commit limit (GlobalMemoryStatusEx). Tests inject RamStatus directly instead.
inline RamStatus query_ram_status() {
    RamStatus r;
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (::GlobalMemoryStatusEx(&ms)) {
        r.total_phys = ms.ullTotalPhys;
        r.total_page_file = ms.ullTotalPageFile;
        r.avail_phys = ms.ullAvailPhys;
    }
#endif
    return r;
}

/// Pure classifier for Core Ultra 200V / Intel Arc 140V / 130V integrated UMA GPU adapter names.
inline bool is_igpu_uma_adapter_name(std::string_view name) {
    const std::string low = to_lower_ascii(name);
    if (low.empty()) return false;
    return low.find("140v") != std::string::npos ||
           low.find("130v") != std::string::npos ||
           low.find("lunar lake") != std::string::npos ||
           (low.find("intel") != std::string::npos && low.find("arc") != std::string::npos &&
            low.find("graphics") != std::string::npos && low.find("pro") == std::string::npos &&
            low.find("b5") == std::string::npos && low.find("b6") == std::string::npos &&
            low.find("b7") == std::string::npos);
}

/// Detect primary display adapter string via pure Win32 EnumDisplayDevicesW (user32.lib only; zero GPU DLL link).
inline std::string detect_display_adapter_name() {
#ifdef _WIN32
    DISPLAY_DEVICEW dd{};
    dd.cb = sizeof(dd);
    std::string first_name;
    for (DWORD i = 0; ::EnumDisplayDevicesW(nullptr, i, &dd, 0); ++i) {
        if (dd.DeviceString[0] == L'\0') continue;
        const std::string s = wide_to_utf8(dd.DeviceString);
        if (first_name.empty()) first_name = s;
        if (is_igpu_uma_adapter_name(s) || to_lower_ascii(s).find("arc") != std::string::npos) {
            return s;
        }
    }
    return first_name;
#else
    return {};
#endif
}

inline std::wstring get_env_wide(const wchar_t* name) {
#ifdef _WIN32
    DWORD need = ::GetEnvironmentVariableW(name, nullptr, 0);
    if (need == 0) return {};
    std::wstring buf(need, L'\0');
    DWORD got = ::GetEnvironmentVariableW(name, buf.data(), need);
    buf.resize(got);
    return buf;
#else
    (void)name;
    return {};
#endif
}

inline fs::path resolve_rel_path(const fs::path& base, const std::string& raw) {
    if (raw.empty()) return {};
    fs::path p(utf8_to_wide(raw));
    if (p.is_absolute()) return p.lexically_normal();
    return (base / p).lexically_normal();
}

inline fs::path find_in_path_win(const std::wstring& exe_name) {
#ifdef _WIN32
    wchar_t buf[MAX_PATH * 4]{};
    DWORD n = ::SearchPathW(nullptr, exe_name.c_str(), nullptr,
                            static_cast<DWORD>(sizeof(buf) / sizeof(buf[0])), buf, nullptr);
    if (n > 0 && n < sizeof(buf) / sizeof(buf[0])) {
        return fs::path(buf);
    }
#else
    (void)exe_name;
#endif
    return {};
}

inline fs::path detect_oneapi_setvars() {
    std::error_code ec;
    std::vector<fs::path> candidates;
    std::wstring env_root = get_env_wide(L"ONEAPI_ROOT");
    if (!env_root.empty()) {
        candidates.push_back(fs::path(env_root) / L"setvars.bat");
    }
    std::wstring pf86 = get_env_wide(L"ProgramFiles(x86)");
    if (!pf86.empty()) candidates.push_back(fs::path(pf86) / L"Intel" / L"oneAPI" / L"setvars.bat");
    std::wstring pf = get_env_wide(L"ProgramFiles");
    if (!pf.empty()) candidates.push_back(fs::path(pf) / L"Intel" / L"oneAPI" / L"setvars.bat");
    candidates.push_back(L"C:\\Program Files (x86)\\Intel\\oneAPI\\setvars.bat");
    candidates.push_back(L"C:\\Program Files\\Intel\\oneAPI\\setvars.bat");
    for (const auto& c : candidates) {
        if (fs::is_regular_file(c, ec)) return c.lexically_normal();
    }
    return {};
}

inline fs::path detect_cmake_exe() {
    std::error_code ec;
    if (auto p = find_in_path_win(L"cmake.exe"); !p.empty() && fs::is_regular_file(p, ec)) return p;
    std::vector<fs::path> candidates;
    std::wstring pf = get_env_wide(L"ProgramFiles");
    if (!pf.empty()) candidates.push_back(fs::path(pf) / L"CMake" / L"bin" / L"cmake.exe");
    candidates.push_back(L"C:\\Program Files\\CMake\\bin\\cmake.exe");
    for (const auto& c : candidates) {
        if (fs::is_regular_file(c, ec)) return c.lexically_normal();
    }
    return {};
}

inline fs::path detect_ninja_exe() {
    std::error_code ec;
    if (auto p = find_in_path_win(L"ninja.exe"); !p.empty() && fs::is_regular_file(p, ec)) return p;

    // Visual Studio bundled CMake/Ninja (VS 2026/18, 2022, 2019 — BuildTools/Community/Pro/Enterprise)
    std::vector<fs::path> vs_roots;
    std::wstring pf = get_env_wide(L"ProgramFiles");
    std::wstring pf86 = get_env_wide(L"ProgramFiles(x86)");
    if (!pf.empty()) vs_roots.push_back(fs::path(pf) / L"Microsoft Visual Studio");
    if (!pf86.empty()) vs_roots.push_back(fs::path(pf86) / L"Microsoft Visual Studio");
    const std::vector<std::wstring> years = {L"18", L"2026", L"2022", L"2019"};
    const std::vector<std::wstring> editions = {L"BuildTools", L"Community", L"Professional", L"Enterprise"};
    for (const auto& r : vs_roots) {
        for (const auto& y : years) {
            for (const auto& ed : editions) {
                fs::path cand = r / y / ed / L"Common7" / L"IDE" / L"CommonExtensions" / L"Microsoft" / L"CMake" / L"Ninja" / L"ninja.exe";
                if (fs::is_regular_file(cand, ec)) return cand.lexically_normal();
            }
        }
    }

    std::wstring local_app = get_env_wide(L"LOCALAPPDATA");
    if (!local_app.empty()) {
        fs::path wg = fs::path(local_app) / L"Microsoft" / L"WinGet" / L"Packages";
        if (fs::is_directory(wg, ec)) {
            for (const auto& e : fs::directory_iterator(wg, ec)) {
                std::wstring n = e.path().filename().wstring();
                if (n.find(L"Ninja") != std::wstring::npos) {
                    fs::path cand = e.path() / L"ninja.exe";
                    if (fs::is_regular_file(cand, ec)) return cand.lexically_normal();
                }
            }
        }
    }
    return {};
}

inline fs::path detect_vs_build_tools() {
    std::error_code ec;
    // Check common Visual Studio 2022 / 2026 (18) / BuildTools paths without spawning external processes
    std::vector<fs::path> roots;
    std::wstring pf = get_env_wide(L"ProgramFiles");
    std::wstring pf86 = get_env_wide(L"ProgramFiles(x86)");
    if (!pf.empty()) roots.push_back(fs::path(pf) / L"Microsoft Visual Studio");
    if (!pf86.empty()) roots.push_back(fs::path(pf86) / L"Microsoft Visual Studio");

    const std::vector<std::wstring> years = {L"18", L"2026", L"2022", L"2019"};
    const std::vector<std::wstring> editions = {L"BuildTools", L"Community", L"Professional", L"Enterprise"};
    for (const auto& r : roots) {
        for (const auto& y : years) {
            for (const auto& ed : editions) {
                fs::path base = r / y / ed;
                fs::path vcvars = base / L"VC" / L"Auxiliary" / L"Build" / L"vcvars64.bat";
                if (fs::is_regular_file(vcvars, ec)) {
                    return base.lexically_normal();
                }
            }
        }
    }
    // Also check vswhere.exe presence as indicator of VS installation
    if (!pf86.empty()) {
        fs::path vswhere = fs::path(pf86) / L"Microsoft Visual Studio" / L"Installer" / L"vswhere.exe";
        if (fs::is_regular_file(vswhere, ec)) {
            return vswhere.parent_path().lexically_normal();
        }
    }
    return {};
}

// Collect oneAPI runtime bin directories (including tcm & ocloc required by Level Zero UR in oneAPI 2026)
// as a fast fallback when setvars.bat environment capture is unavailable.
inline std::vector<fs::path> collect_oneapi_runtime_bins(const fs::path& oneapi_root) {
    std::vector<fs::path> bins;
    if (oneapi_root.empty()) return bins;
    std::error_code ec;
    const std::vector<fs::path> rels = {
        L"tcm\\latest\\bin",
        L"umf\\latest\\bin",
        L"ocloc\\latest\\bin",
        L"compiler\\latest\\lib\\ocloc",
        L"compiler\\latest\\bin",
        L"compiler\\latest\\windows\\redist\\intel64_win\\compiler",
        L"tbb\\latest\\bin",
    };
    for (const auto& rel : rels) {
        fs::path p = (oneapi_root / rel).lexically_normal();
        if (fs::is_directory(p, ec)) bins.push_back(p);
    }
    return bins;
}

#ifdef _WIN32
// Execute `call "<setvars.bat>" intel64 >nul && set` hidden (CREATE_NO_WINDOW) once and return
// the full environment map identical to START-HERE*.bat (zero console window flash).
inline bool capture_oneapi_setvars_env(const fs::path& setvars_bat,
                                       std::map<std::wstring, std::wstring>& env_out,
                                       std::string* err_out = nullptr) {
    env_out.clear();
    std::error_code ec;
    if (setvars_bat.empty() || !fs::is_regular_file(setvars_bat, ec)) {
        if (err_out) *err_out = "oneAPI setvars.bat not found";
        return false;
    }

    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE hRead = nullptr, hWrite = nullptr;
    if (!::CreatePipe(&hRead, &hWrite, &sa, 128 * 1024)) {
        if (err_out) *err_out = "CreatePipe failed for setvars";
        return false;
    }
    ::SetHandleInformation(hRead, HANDLE_FLAG_INHERIT, 0);

    HANDLE hNullIn = ::CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                   &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    HANDLE hNullErr = ::CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                    &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    si.hStdInput = (hNullIn != INVALID_HANDLE_VALUE) ? hNullIn : nullptr;
    si.hStdOutput = hWrite;
    si.hStdError = (hNullErr != INVALID_HANDLE_VALUE) ? hNullErr : hWrite;

    // Emit a unique sentinel line before `set` so any banner printed by setvars.bat is cleanly skipped
    std::wstring cmd = L"cmd.exe /d /s /c \"call " + quote_win_arg(setvars_bat.wstring()) +
                       L" intel64 >nul 2>&1 && echo __ARCHI_ENV_BEGIN__ && set\"";
    PROCESS_INFORMATION pi{};
    BOOL ok = ::CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, TRUE,
                               CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    ::CloseHandle(hWrite);
    if (hNullIn != INVALID_HANDLE_VALUE) ::CloseHandle(hNullIn);
    if (hNullErr != INVALID_HANDLE_VALUE) ::CloseHandle(hNullErr);

    if (!ok) {
        ::CloseHandle(hRead);
        if (err_out) *err_out = "CreateProcessW failed for setvars.bat";
        return false;
    }

    std::string raw;
    char buf[8192];
    DWORD got = 0;
    while (::ReadFile(hRead, buf, sizeof(buf), &got, nullptr) && got > 0) {
        raw.append(buf, got);
        if (raw.size() > 2 * 1024 * 1024) break;
    }
    ::CloseHandle(hRead);
    ::WaitForSingleObject(pi.hProcess, 15000);
    DWORD rc = 1;
    ::GetExitCodeProcess(pi.hProcess, &rc);
    ::CloseHandle(pi.hThread);
    ::CloseHandle(pi.hProcess);

    bool in_env = false;
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t nl = raw.find('\n', pos);
        size_t end = (nl == std::string::npos) ? raw.size() : nl;
        size_t trim = end;
        if (trim > pos && raw[trim - 1] == '\r') --trim;
        std::string_view line(raw.data() + pos, trim - pos);
        pos = (nl == std::string::npos) ? raw.size() : (nl + 1);
        if (!in_env) {
            if (line.find("__ARCHI_ENV_BEGIN__") != std::string_view::npos) in_env = true;
            continue;
        }
        size_t eq = line.find('=');
        if (eq != std::string_view::npos && eq > 0) {
            std::wstring k = decode_line_auto(line.substr(0, eq));
            std::wstring v = decode_line_auto(line.substr(eq + 1));
            if (!k.empty() && k[0] != L'=') {
                env_out[k] = v;
            }
        }
    }
    if (env_out.empty()) {
        if (err_out) *err_out = "setvars.bat produced empty environment";
        return false;
    }
    return true;
}
#endif

// Determine the workspace/installation root given the executable directory (supports bin/ or build/ subdirs).
inline fs::path infer_root_from_exe_dir(const fs::path& exe_dir) {
    std::error_code ec;
    auto looks_like_root = [&](const fs::path& d) -> bool {
        return fs::is_regular_file(d / L"CMakeLists.txt", ec) ||
               fs::is_directory(d / L"config", ec) ||
               fs::is_directory(d / L"own" / L"serve", ec) ||
               fs::is_regular_file(d / L"START-HERE21.bat", ec);
    };
    if (looks_like_root(exe_dir)) return exe_dir.lexically_normal();
    if (exe_dir.has_parent_path() && looks_like_root(exe_dir.parent_path())) {
        return exe_dir.parent_path().lexically_normal();
    }
    return exe_dir.lexically_normal();
}

// Pick the newest side-by-side own-serve-* directory or standard root/own/serve/server.py.
inline bool detect_serve_script(const fs::path& root, fs::path& server_py_out, fs::path& pythonpath_out) {
    std::error_code ec;
    // 1) Check side-by-side production serve dirs (own-serve-m27, own-serve-m26, own-serve-m5, ...)
    std::vector<fs::path> side_dirs;
    if (fs::is_directory(root, ec)) {
        for (const auto& e : fs::directory_iterator(root, ec)) {
            if (!e.is_directory(ec)) continue;
            std::wstring name = e.path().filename().wstring();
            if (name.rfind(L"own-serve-", 0) == 0) {
                fs::path sp = e.path() / L"own" / L"serve" / L"server.py";
                if (fs::is_regular_file(sp, ec)) {
                    side_dirs.push_back(e.path());
                }
            }
        }
    }
    if (!side_dirs.empty()) {
        // 1a) If latest START-HERE<N>.bat in root explicitly references an own-serve-* dir, prefer it first.
        const auto bat_targets = detect_latest_start_bat_targets(root);
        if (!bat_targets.serve_dir_name.empty()) {
            const std::string want_low = to_lower_ascii(bat_targets.serve_dir_name);
            for (const auto& d : side_dirs) {
                if (to_lower_ascii(wide_to_utf8(d.filename().wstring())) == want_low) {
                    pythonpath_out = d.lexically_normal();
                    server_py_out = (pythonpath_out / L"own" / L"serve" / L"server.py").lexically_normal();
                    return true;
                }
            }
        }
        // 1b) Otherwise rank by server.py feature capability (--ephemeral +2, --cvec-preset +1), then numeric suffix desc.
        auto feature_score = [](const fs::path& d) -> int {
            fs::path sp = d / L"own" / L"serve" / L"server.py";
            std::ifstream ifs(sp, std::ios::binary);
            if (!ifs) return 0;
            std::string body((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            int sc = 0;
            if (body.find("--ephemeral") != std::string::npos) sc += 2;
            if (body.find("--cvec-preset") != std::string::npos) sc += 1;
            return sc;
        };
        auto extract_num = [](const fs::path& p) -> int {
            std::wstring n = p.filename().wstring();
            int val = 0;
            bool in_num = false;
            for (wchar_t c : n) {
                if (c >= L'0' && c <= L'9') {
                    val = val * 10 + (c - L'0');
                    in_num = true;
                } else if (in_num) {
                    break;
                }
            }
            return val;
        };
        std::sort(side_dirs.begin(), side_dirs.end(), [&](const fs::path& a, const fs::path& b) {
            int sa = feature_score(a), sb = feature_score(b);
            if (sa != sb) return sa > sb;
            int na = extract_num(a), nb = extract_num(b);
            if (na != nb) return na > nb;
            return a.filename().wstring() > b.filename().wstring();
        });
        pythonpath_out = side_dirs.front().lexically_normal();
        server_py_out = (pythonpath_out / L"own" / L"serve" / L"server.py").lexically_normal();
        return true;
    }

    // 2) Standard repository / release layout
    fs::path std_sp = root / L"own" / L"serve" / L"server.py";
    if (fs::is_regular_file(std_sp, ec)) {
        pythonpath_out = root.lexically_normal();
        server_py_out = std_sp.lexically_normal();
        return true;
    }
    return false;
}

inline EnvironmentStatus detect_environment(
    const fs::path& root_dir,
    const LauncherConfig* cfg = nullptr,
    bool probe_system_toolchain = true) {
    EnvironmentStatus st;
    std::error_code ec;
    st.root_dir = root_dir.lexically_normal();
    st.cpu_isa = detect_cpu_isa();
    st.gpu_adapter_name = detect_display_adapter_name();
    st.is_igpu_uma = is_igpu_uma_adapter_name(st.gpu_adapter_name);
    st.ram = query_ram_status();

    // Source tree detection (root itself, or sibling ArcHitecture-core if running inside prod dir)
    if (fs::is_regular_file(st.root_dir / L"CMakeLists.txt", ec)) {
        st.has_source_tree = true;
        st.source_dir = st.root_dir;
    } else if (st.root_dir.has_parent_path() &&
               fs::is_regular_file(st.root_dir.parent_path() / L"ArcHitecture-core" / L"CMakeLists.txt", ec)) {
        st.has_source_tree = true;
        st.source_dir = (st.root_dir.parent_path() / L"ArcHitecture-core").lexically_normal();
    }

    // Config file detection
    if (cfg && !cfg->config_path.empty()) {
        fs::path cp = resolve_rel_path(st.root_dir, cfg->config_path);
        if (fs::is_regular_file(cp, ec)) {
            st.has_config_file = true;
            st.config_file = cp;
        }
    }
    if (!st.has_config_file) {
        auto profiles = discover_config_profiles(st.root_dir);
        if (!profiles.empty()) {
            st.has_config_file = true;
            st.config_file = profiles.front();
        }
    }

    // (1) Engine & Vision binaries (strictly verify explicit config paths when provided)
    if (cfg && !cfg->exe.empty()) {
        fs::path base = cfg->cwd.empty() ? st.root_dir : resolve_rel_path(st.root_dir, cfg->cwd);
        fs::path c1 = resolve_rel_path(base, cfg->exe);
        fs::path c2 = resolve_rel_path(st.root_dir, cfg->exe);
        if (fs::is_regular_file(c1, ec)) {
            st.has_engine_exe = true;
            st.engine_exe = c1.lexically_normal();
        } else if (fs::is_regular_file(c2, ec)) {
            st.has_engine_exe = true;
            st.engine_exe = c2.lexically_normal();
        }
    } else {
        for (const auto& c : {st.root_dir / L"bin" / L"architec.exe",
                              st.root_dir / L"build" / L"architec.exe",
                              st.root_dir / L"architec.exe"}) {
            if (fs::is_regular_file(c, ec)) {
                st.has_engine_exe = true;
                st.engine_exe = c.lexically_normal();
                break;
            }
        }
    }

    if (cfg && !cfg->vision_exe.empty()) {
        fs::path base = cfg->cwd.empty() ? st.root_dir : resolve_rel_path(st.root_dir, cfg->cwd);
        fs::path c1 = resolve_rel_path(base, cfg->vision_exe);
        fs::path c2 = resolve_rel_path(st.root_dir, cfg->vision_exe);
        if (fs::is_regular_file(c1, ec)) {
            st.has_vision_exe = true;
            st.vision_exe = c1.lexically_normal();
        } else if (fs::is_regular_file(c2, ec)) {
            st.has_vision_exe = true;
            st.vision_exe = c2.lexically_normal();
        }
    } else {
        for (const auto& c : {st.root_dir / L"bin" / L"architec-vision.exe",
                              st.root_dir / L"build" / L"architec-vision.exe",
                              st.root_dir / L"architec-vision.exe"}) {
            if (fs::is_regular_file(c, ec)) {
                st.has_vision_exe = true;
                st.vision_exe = c.lexically_normal();
                break;
            }
        }
    }

    // (2) Python .venv & server.py
    fs::path venv_py = st.root_dir / L".venv" / L"Scripts" / L"python.exe";
    if (fs::is_regular_file(venv_py, ec)) {
        st.has_venv_python = true;
        st.python_exe = venv_py.lexically_normal();
    } else if (probe_system_toolchain) {
        fs::path sys_py = find_in_path_win(L"python.exe");
        if (!sys_py.empty()) {
#ifdef _WIN32
            DWORD attr = ::GetFileAttributesW(sys_py.c_str());
            if (attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY) == 0) {
                st.python_exe = sys_py;
            }
#else
            if (fs::is_regular_file(sys_py, ec)) st.python_exe = sys_py;
#endif
        }
    }
    st.has_server_py = detect_serve_script(st.root_dir, st.server_py, st.serve_pythonpath);

    // (3) Model pack & native GGUF presence (strict check: never silently fall back when user specified a path)
    if (cfg && !cfg->pack_dir.empty()) {
        fs::path base = cfg->cwd.empty() ? st.root_dir : resolve_rel_path(st.root_dir, cfg->cwd);
        fs::path pk = resolve_rel_path(base, cfg->pack_dir);
        if (is_valid_model_pack_dir(pk)) {
            st.has_model_pack = true;
            st.model_pack_path = pk;
        }
    } else {
        const std::vector<fs::path> scan_roots = {
            st.root_dir / L"models",
            st.root_dir / L"models" / L"packs",
            st.root_dir / L"data" / L"packs",
        };
        for (const auto& packs : scan_roots) {
            if (!fs::is_directory(packs, ec)) continue;
            for (const auto& e : fs::directory_iterator(packs, ec)) {
                if (e.is_directory(ec) && is_valid_model_pack_dir(e.path())) {
                    st.has_model_pack = true;
                    st.model_pack_path = e.path().lexically_normal();
                    break;
                }
            }
            if (st.has_model_pack) break;
        }
    }
    if (cfg && !cfg->native_gguf.empty()) {
        fs::path base = cfg->cwd.empty() ? st.root_dir : resolve_rel_path(st.root_dir, cfg->cwd);
        fs::path ng = resolve_rel_path(base, cfg->native_gguf);
        if (fs::is_regular_file(ng, ec)) {
            st.has_native_gguf = true;
            st.native_gguf_path = ng;
        }
    }

    // (3b) Adaptive Looped sidecar: canonical Qwen4 pack dir, then sibling models/loop_adapter
    {
        const std::vector<fs::path> loop_cands = {
            st.root_dir / L"data" / L"models" / L"qwen4_35b_a3b_ud_q4_k_xl" / L"loop_sidecar.safetensors",
            st.root_dir / L"models" / L"loop_adapter" / L"loop_sidecar.safetensors",
        };
        for (const auto& lc : loop_cands) {
            if (fs::is_regular_file(lc, ec)) {
                st.has_loop_adapter = true;
                st.loop_adapter_path = wide_to_utf8(lc.lexically_normal().wstring());
                break;
            }
        }
    }

    // (3c) ArcHitecture-X (748B Dual-NVMe) asset verification
    st.ds4_assets = inspect_ds4_pack_assets(
        cfg, st.root_dir, static_cast<double>(st.ram.total_phys) / (1024.0 * 1024.0 * 1024.0));

    // (4) Build toolchain
    if (probe_system_toolchain) {
        st.oneapi_setvars = detect_oneapi_setvars();
        st.has_oneapi_setvars = !st.oneapi_setvars.empty();
        if (st.has_oneapi_setvars) st.oneapi_root = st.oneapi_setvars.parent_path();

        st.cmake_exe = detect_cmake_exe();
        st.has_cmake = !st.cmake_exe.empty();

        st.ninja_exe = detect_ninja_exe();
        st.has_ninja = !st.ninja_exe.empty();

        st.vs_install_dir = detect_vs_build_tools();
        st.has_vs_build_tools = !st.vs_install_dir.empty();
    }
    return st;
}

// Build a cmd.exe command line that initializes oneAPI setvars.bat, configures CMake+Ninja offline,
// and compiles the chosen preset targets.
inline std::wstring build_offline_compile_cmdline(
    const EnvironmentStatus& env,
    BuildPreset preset,
    const fs::path& build_dir_override = {}) {
    const fs::path src = env.source_dir.empty() ? env.root_dir : env.source_dir;
    const fs::path bdir = build_dir_override.empty() ? (src / L"build") : build_dir_override;
    const std::wstring cmake_cmd = env.cmake_exe.empty() ? L"cmake" : quote_win_arg(env.cmake_exe.wstring());

    std::wstring script;
    if (env.has_oneapi_setvars) {
        script += L"call " + quote_win_arg(env.oneapi_setvars.wstring()) + L" intel64 >nul && ";
    }
    if (!env.ninja_exe.empty()) {
        script += L"set \"PATH=" + env.ninja_exe.parent_path().wstring() + L";%PATH%\" && ";
    }

    const bool with_tests = build_preset_with_tests(preset);
    script += cmake_cmd + L" -S " + quote_win_arg(src.wstring()) +
              L" -B " + quote_win_arg(bdir.wstring()) +
              L" -G Ninja -DCMAKE_BUILD_TYPE=Release"
              L" -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icx"
              L" -DARCHI_CPU_TARGET=" + std::wstring(build_preset_cpu_target(preset)) +
              L" -DARCHI_BUILD_TESTS=" + std::wstring(with_tests ? L"ON" : L"OFF") +
              L" -DARCHI_BUILD_LAUNCHER=ON && ";

    script += cmake_cmd + L" --build " + quote_win_arg(bdir.wstring());
    if (preset == BuildPreset::GenericX86_64V3Release || preset == BuildPreset::Zen5B70Release) {
        script += L" --target architec architec-q4 architec-vision architec-launcher";
    } else if (preset == BuildPreset::CpuOnlyTools) {
        script += L" --target architec-vision architec-launcher";
    }
    script += L" --parallel";

    return L"cmd.exe /d /s /c \"" + script + L"\"";
}

// ---- Wave 2-C2: model onboarding (tools/prepare_model.py) -------------------------------------------------
// Catalog of the 4 supported model slots (+ "auto"). Sizes are measured first-party values (shards + mmproj).
struct ModelOnboardingSpec {
    std::string id;     // "auto", "ud-iq4-xs", "iq3-s", "gyro-m", "qwen4-35b-a3b"
    std::string label;  // UTF-8 drop-down text
    int ram_gib = 0;
    int vram_gib = 0;
    double download_gib = 0.0;    // approx. download size (GGUF shards + mmproj)
    double total_need_gib = 0.0;  // download + pack expansion estimate
    bool preview_only = false;    // true: GGUF pre-download only (dedicated engine not released yet)
};

inline std::vector<ModelOnboardingSpec> get_model_onboarding_catalog() {
    return {
        {"auto", "自動推奨 (auto)", 0, 0, 0.0, 0.0, false},
        {"ud-iq4-xs", "UD-IQ4_XS (最高品質 / 64GB RAM / 約87.2 GiB)", 64, 32, 88.1, 150.5, false},
        {"iq3-s", "GSQ-RCO-IQ3_S (高速標準 / 64GB RAM / 約77.9 GiB)", 64, 32, 78.7, 157.0, false},
        {"gyro-m", "Gyro-M TQ2_0 (32GB ArcHitecture-L / 約85.6 GiB)", 32, 32, 86.5, 120.9, false},
        {"qwen4-35b-a3b", "Qwen4-35B-A3B UD-Q4_K_XL + engram-Q8_0 (ArcHitecture-F / 32GB+10GB VRAM / 約44.1 GiB)", 32, 10,
         44.1, 67.1, false},
        {"qwen4-35b-a3b-iq4-xs", "Qwen4-35B-A3B UD-IQ4_XS (ArcHitecture-Small / 32GB UMA / 約30.7 GiB)", 32, 16,
         30.7, 49.1, false},
    };
}

inline bool is_known_onboarding_model_id(std::string_view id) {
    for (const auto& sp : get_model_onboarding_catalog()) {
        if (sp.id == id) return true;
    }
    return false;
}

// "auto": VRAM in (0, 28) GiB -> qwen4-35b-a3b; <= 40 GiB RAM -> gyro-m; otherwise (or unknown) -> ud-iq4-xs.
inline std::string resolve_onboarding_model_id(const std::string& id, double host_ram_gib, double host_vram_gib = 0.0) {
    if (id == "auto") {
        if (host_vram_gib > 0.0 && host_vram_gib < 28.0) return "qwen4-35b-a3b";
        return (host_ram_gib > 0.0 && host_ram_gib <= 40.0) ? "gyro-m" : "ud-iq4-xs";
    }
    return is_known_onboarding_model_id(id) ? id : std::string();
}

// Wave 5a: Intel Arc B / Arc Pro B full lineup virtual presets (10 / 12 / 16 / 24 / 32 GB VRAM)
struct GpuVramBandPreset {
    std::string id;
    std::string label;
    int vram_gib = 32;
    int recommended_vram_budget_mib = 0;  // 0 = unlimited
    int recommended_max_context = 65536;
    int recommended_batch = 0;            // 0 = 1-slot serial; >0 = auto upper bound
    bool recommend_mtp = true;
    std::string recommended_model = "qwen4-35b-a3b";
};

inline std::vector<GpuVramBandPreset> get_arc_b_gpu_presets() {
    return {
        {"b570-10gb", "Intel Arc B570 (10 GB VRAM)", 10, 9728, 65536, 0, true, "qwen4-35b-a3b"},
        {"b580-12gb", "Intel Arc B580 (12 GB VRAM)", 12, 11520, 65536, 0, true, "qwen4-35b-a3b"},
        {"pro-b50-16gb", "Intel Arc Pro B50 (16 GB VRAM)", 16, 15360, 65536, 0, true, "qwen4-35b-a3b"},
        {"pro-b60-24gb", "Intel Arc Pro B60 (24 GB VRAM)", 24, 23552, 65536, 0, true, "qwen4-35b-a3b"},
        {"pro-b65-32gb", "Intel Arc Pro B65 (32 GB VRAM)", 32, 0, 262144, 4, true, "ud-iq4-xs"},
        {"pro-b70-32gb", "Intel Arc Pro B70 (32 GB VRAM)", 32, 0, 262144, 4, true, "ud-iq4-xs"},
        {"arc-140v-uma-32gb", "Intel Arc 140V (Core Ultra 200V / 32 GB UMA, ArcHitecture-Small)", 16, 0, 32768, 0, true,
         "qwen4-35b-a3b-iq4-xs"},
        {"arc-140v-uma-32gb-64k", "Intel Arc 140V (Core Ultra 200V / 32 GB UMA, 64K Long-Context)", 16, 0, 65536, 0, true,
         "qwen4-35b-a3b-iq4-xs"},
    };
}

inline GpuVramBandPreset recommend_arc_b_preset(double vram_gib, double host_ram_gib, bool is_igpu_uma = false) {
    if (is_igpu_uma) return get_arc_b_gpu_presets()[6];
    if (vram_gib > 0.0 && vram_gib <= 10.5) return get_arc_b_gpu_presets()[0];
    if (vram_gib > 0.0 && vram_gib <= 13.0) return get_arc_b_gpu_presets()[1];
    if (vram_gib > 0.0 && vram_gib <= 18.0) return get_arc_b_gpu_presets()[2];
    if (vram_gib > 0.0 && vram_gib <= 26.0) return get_arc_b_gpu_presets()[3];
    GpuVramBandPreset p = get_arc_b_gpu_presets()[5];
    if (host_ram_gib > 0.0 && host_ram_gib <= 40.0) {
        p.recommended_model = "gyro-m";
        p.recommended_max_context = 131072;
    }
    return p;
}

struct DiskSpaceCheck {
    bool ok = false;
    double free_gib = 0.0;
    double required_download_gib = 0.0;
    double recommended_need_gib = 0.0;
    bool enough_for_download = false;
    bool enough_for_pack = false;
    std::string message;
};

// free < download -> refuse; free < download + pack -> warn (confirm); otherwise OK.
inline DiskSpaceCheck evaluate_disk_space_for_model(double free_gib, const ModelOnboardingSpec& spec) {
    DiskSpaceCheck c;
    c.free_gib = free_gib;
    c.required_download_gib = spec.download_gib;
    c.recommended_need_gib = spec.total_need_gib;
    c.enough_for_download = free_gib >= spec.download_gib;
    c.enough_for_pack = c.enough_for_download && free_gib >= spec.total_need_gib;
    c.ok = c.enough_for_download;
    char b[256];
    if (!c.enough_for_download) {
        std::snprintf(b, sizeof b, "空き容量不足: 空き %.1f GiB / ダウンロードに約 %.1f GiB 必要です", free_gib,
                      spec.download_gib);
    } else if (!c.enough_for_pack) {
        std::snprintf(b, sizeof b, "容量逼迫: 空き %.1f GiB / ダウンロード約 %.1f GiB + パック展開を含め約 %.1f GiB 推奨", free_gib,
                      spec.download_gib, spec.total_need_gib);
    } else {
        std::snprintf(b, sizeof b, "容量OK: 空き %.1f GiB / 推奨 %.1f GiB", free_gib, spec.total_need_gib);
    }
    c.message = b;
    return c;
}

// Free space (GiB) available to the caller on the volume holding `dir`; a missing dir probes its nearest parent.
inline bool query_free_disk_gib(const fs::path& dir, double& free_gib_out) {
    free_gib_out = 0.0;
    std::error_code ec;
    fs::path probe = dir.empty() ? fs::current_path(ec) : dir;
    if (probe.is_relative()) probe = fs::absolute(probe, ec);
    while (!probe.empty() && !fs::is_directory(probe, ec)) {
        fs::path parent = probe.parent_path();
        if (parent == probe) break;
        probe = parent;
    }
    if (probe.empty()) return false;
#ifdef _WIN32
    ULARGE_INTEGER avail{}, total{}, freeb{};
    if (!::GetDiskFreeSpaceExW(probe.c_str(), &avail, &total, &freeb)) return false;
    free_gib_out = static_cast<double>(avail.QuadPart) / (1024.0 * 1024.0 * 1024.0);
    return true;
#else
    auto si = fs::space(probe, ec);
    if (ec) return false;
    free_gib_out = static_cast<double>(si.available) / (1024.0 * 1024.0 * 1024.0);
    return true;
#endif
}

// "<python>" "<root>/tools/prepare_model.py" --root "<root>" --model <id> [--no-vision]  (UTF-8, safely quoted).
// python: <root>\.venv\Scripts\python.exe -> env.python_exe -> "python". Unknown model ids yield "".
inline std::string build_prepare_model_command(const EnvironmentStatus& env, const fs::path& root,
                                               const std::string& model_id, bool no_vision = false,
                                               bool with_loop_adapter = false) {
    if (!is_known_onboarding_model_id(model_id)) return {};
    std::error_code ec;
    std::wstring py = L"python";
    const fs::path venv_py = root / L".venv" / L"Scripts" / L"python.exe";
    if (fs::is_regular_file(venv_py, ec)) {
        py = venv_py.wstring();
    } else if (!env.python_exe.empty()) {
        py = env.python_exe.wstring();
    }
    std::vector<std::wstring> argv = {py, (root / L"tools" / L"prepare_model.py").wstring(), L"--root", root.wstring(),
                                      L"--model", utf8_to_wide(model_id)};
    if (no_vision) argv.push_back(L"--no-vision");
    if (with_loop_adapter && (model_id == "qwen4-35b-a3b" || model_id == "qwen4-35b-a3b-iq4-xs")) argv.push_back(L"--loop-adapter");
    return wide_to_utf8(join_win_cmdline(argv));
}

// Percent (0..100) from "[DL 42%] ..." or "(42%)" anywhere in the line; -1 when absent.
inline int parse_model_download_progress(std::string_view line) {
    auto digits_pct = [](std::string_view s, size_t pos, std::string_view closer) -> int {
        size_t i = pos, n = 0;
        int v = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9' && n < 4) {
            v = v * 10 + (s[i] - '0');
            ++i;
            ++n;
        }
        if (n == 0 || i >= s.size() || s[i] != '%') return -1;
        if (s.substr(i + 1, closer.size()) != closer) return -1;
        return std::clamp(v, 0, 100);
    };
    if (size_t p = line.find("[DL "); p != std::string_view::npos) {
        int v = digits_pct(line, p + 4, "]");
        if (v >= 0) return v;
    }
    for (size_t p = line.find('('); p != std::string_view::npos; p = line.find('(', p + 1)) {
        int v = digits_pct(line, p + 1, ")");
        if (v >= 0) return v;
    }
    return -1;
}

}  // namespace archi::launcher
