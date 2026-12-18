// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Entry point for architec-launcher.exe (pure C++20 + Win32 API, zero external DLLs).
// Launches GUI by default; supports headless CLI modes (--version, --selftest, --check-env,
// --headless-run, --headless-build, --gui-smoke-ms) for automated E2E verification.

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "launcher/env_detector.hpp"
#include "launcher/json_lite.hpp"
#include "launcher/launcher_config.hpp"
#include "launcher/launcher_ui.hpp"
#include "launcher/log_engine.hpp"
#include "launcher/process_monitor.hpp"

namespace {

using namespace archi::launcher;
namespace fs = std::filesystem;

constexpr const char* kLauncherVersion = "architec-launcher-1.3.0";

void emit_stdout_utf8(const std::string& text) {
    HANDLE hOut = ::GetStdHandle(STD_OUTPUT_HANDLE);
    if (hOut && hOut != INVALID_HANDLE_VALUE) {
        DWORD written = 0;
        ::WriteFile(hOut, text.data(), static_cast<DWORD>(text.size()), &written, nullptr);
    }
}

void write_optional_file(const fs::path& out_path, const std::string& text) {
    if (out_path.empty()) return;
    std::error_code ec;
    if (out_path.has_parent_path()) fs::create_directories(out_path.parent_path(), ec);
    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (ofs) ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
}

fs::path get_exe_dir() {
    wchar_t buf[MAX_PATH * 4]{};
    DWORD n = ::GetModuleFileNameW(nullptr, buf, static_cast<DWORD>(sizeof(buf) / sizeof(buf[0])));
    if (n == 0) return fs::current_path();
    return fs::path(buf).parent_path();
}

int run_selftest(const fs::path& out_file) {
    // Verify core launcher subsystems in-process (JSON round-trip, keepwarm filter, UTF-8/CP932, CLI quoting)
    LauncherConfig cfg;
    const std::string sample = R"({"exe":"build/architec.exe","host":"127.0.0.1","port":8080,"args":["--pack","data/packs/iq3_s","--max-context","262144"],"lang_guard":{"enabled":false,"mode":"off"},"control_vector":{"enabled":false,"path":"","default_scale":1.0},"custom_keep":42})";
    std::string err;
    if (!load_config_from_json_string(sample, cfg, &err)) {
        emit_stdout_utf8("SELFTEST FAIL: json load: " + err + "\n");
        return 1;
    }
    if (cfg.lang_guard_enabled || cfg.cvec_enabled || cfg.max_context != 262144) {
        emit_stdout_utf8("SELFTEST FAIL: defaults mismatch\n");
        return 1;
    }
    JsonValue rt = apply_config_to_json(cfg);
    if (!rt.find("custom_keep") || rt.find("custom_keep")->as_int() != 42) {
        emit_stdout_utf8("SELFTEST FAIL: unknown field not preserved\n");
        return 1;
    }
    if (!is_keepwarm_log_line("[keepwarm] ok 12.3 ms") ||
        is_keepwarm_log_line("[keepwarm] ERROR: engine died") ||
        is_keepwarm_log_line("ready: http://127.0.0.1:8080")) {
        emit_stdout_utf8("SELFTEST FAIL: keepwarm filter mismatch\n");
        return 1;
    }
    int cur = 0, tot = 0;
    if (!parse_build_progress("[42/120] Building CXX object foo.obj", cur, tot) || cur != 42 || tot != 120) {
        emit_stdout_utf8("SELFTEST FAIL: progress parser mismatch\n");
        return 1;
    }
    // v1.4.0: memory profile / RAM diagnostics / Gyro-M / ArcHitecture-M5 helpers
    {
        RamStatus r32{32ull * kGiB, 64ull * kGiB, 20ull * kGiB};
        RamStatus r64{64ull * kGiB, 96ull * kGiB, 40ull * kGiB};
        if (resolve_memory_profile(MemoryProfile::Auto, r32) != MemoryProfile::LowRam ||
            resolve_memory_profile(MemoryProfile::Auto, r64) != MemoryProfile::Standard ||
            parse_memory_profile("low-ram") != MemoryProfile::LowRam || !name_is_gyro_m("Qwen3.8-Flash-Next-Gyro-M-TQ2_0.gguf") ||
            !name_is_abliterated("iq3_s_abl") ||
            parse_factory_profile_id("M5") != FactoryProfileKind::M5 ||
            !name_is_mistral5_nano("NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf") ||
            classify_model_pack(L"nemochonk_mxfp4").kind != ModelPackKind::Mistral5_Nano ||
            classify_model_pack(L"ud_iq4_xs").display_name != "UD-IQ4_XS（unsloth）" ||
            classify_model_pack(L"gsq_rco_iq3_s").display_name != "GSQ-RCO-IQ3_S（ISTA-DASLab）" ||
            classify_model_pack(L"gyro_m_tq2_0").display_name != "Gyro-M-TQ2_0（agentionai）") {
            emit_stdout_utf8("SELFTEST FAIL: memory profile or model display mismatch\n");
            return 1;
        }
    }
    const RamDiagnosis ram_diag = classify_ram(query_ram_status());
    std::string msg = std::string(kLauncherVersion) + " selftest OK\n" + "[ram] " + ram_diag.summary_ja + "\n";
    if (!ram_diag.warning_ja.empty()) msg += "[ram] " + ram_diag.warning_ja + "\n";
    emit_stdout_utf8(msg);
    write_optional_file(out_file, msg);
    return 0;
}

int run_check_env(const fs::path& root, const fs::path& cfg_path, const fs::path& out_file) {
    LauncherConfig cfg;
    bool cfg_ok = false;
    if (!cfg_path.empty()) {
        cfg_ok = load_config_file(cfg_path, cfg);
    } else {
        auto profs = discover_config_profiles(root);
        if (!profs.empty()) cfg_ok = load_config_file(profs.front(), cfg);
    }
    EnvironmentStatus st = detect_environment(root, cfg_ok ? &cfg : nullptr, true);

    JsonValue j = JsonValue::make_object();
    j.set("version", JsonValue::make_string(kLauncherVersion));
    j.set("root_dir", JsonValue::make_string(wide_to_utf8(st.root_dir.wstring())));
    j.set("source_dir", JsonValue::make_string(wide_to_utf8(st.source_dir.wstring())));
    j.set("has_engine_exe", JsonValue::make_bool(st.has_engine_exe));
    j.set("engine_exe", JsonValue::make_string(wide_to_utf8(st.engine_exe.wstring())));
    j.set("has_vision_exe", JsonValue::make_bool(st.has_vision_exe));
    j.set("vision_exe", JsonValue::make_string(wide_to_utf8(st.vision_exe.wstring())));
    j.set("has_venv_python", JsonValue::make_bool(st.has_venv_python));
    j.set("python_exe", JsonValue::make_string(wide_to_utf8(st.python_exe.wstring())));
    j.set("has_server_py", JsonValue::make_bool(st.has_server_py));
    j.set("server_py", JsonValue::make_string(wide_to_utf8(st.server_py.wstring())));
    j.set("has_model_pack", JsonValue::make_bool(st.has_model_pack));
    j.set("model_pack_path", JsonValue::make_string(wide_to_utf8(st.model_pack_path.wstring())));
    j.set("model_display_name", JsonValue::make_string(
        st.has_model_pack ? format_pack_display_label(st.model_pack_path, cfg_ok ? cfg.native_gguf : "") : ""));
    j.set("current_pack_is_abliterated", JsonValue::make_bool(
        st.has_model_pack && is_abliterated_pack_dir(st.model_pack_path)));
    j.set("has_config_file", JsonValue::make_bool(st.has_config_file));
    j.set("config_file", JsonValue::make_string(wide_to_utf8(st.config_file.wstring())));
    j.set("has_source_tree", JsonValue::make_bool(st.has_source_tree));
    j.set("has_oneapi_setvars", JsonValue::make_bool(st.has_oneapi_setvars));
    j.set("oneapi_setvars", JsonValue::make_string(wide_to_utf8(st.oneapi_setvars.wstring())));
    j.set("has_cmake", JsonValue::make_bool(st.has_cmake));
    j.set("cmake_exe", JsonValue::make_string(wide_to_utf8(st.cmake_exe.wstring())));
    j.set("has_ninja", JsonValue::make_bool(st.has_ninja));
    j.set("ninja_exe", JsonValue::make_string(wide_to_utf8(st.ninja_exe.wstring())));
    j.set("has_vs_build_tools", JsonValue::make_bool(st.has_vs_build_tools));
    j.set("cpu_isa", JsonValue::make_string(st.cpu_isa));
    j.set("is_m5", JsonValue::make_bool(cfg_ok && is_m5_config_hint(cfg)));
    j.set("m5_model_gguf", JsonValue::make_string(cfg_ok ? cfg.m5_model_gguf : ""));
    j.set("m5_pack_cache", JsonValue::make_string(cfg_ok ? cfg.pack_cache : ""));
    {
        LauncherPrefs prefs;
        load_launcher_prefs(root, prefs);
        const fs::path mroot = resolve_models_root(prefs, root);
        const auto discovered = discover_model_packs(cfg, root, mroot);
        const auto labels = build_pack_combo_labels(discovered);
        JsonValue arr = JsonValue::make_array();
        for (size_t i = 0; i < discovered.size(); ++i) {
            const ModelPackInfo mi = classify_model_pack(discovered[i]);
            JsonValue item = JsonValue::make_object();
            item.set("display_name", JsonValue::make_string(mi.display_name));
            item.set("combo_label", JsonValue::make_string(labels[i]));
            item.set("folder", JsonValue::make_string(mi.folder_name));
            item.set("path", JsonValue::make_string(wide_to_utf8(discovered[i].wstring())));
            item.set("canonical", JsonValue::make_bool(mi.is_canonical_dir));
            arr.aval.push_back(std::move(item));
        }
        j.set("discovered_packs", std::move(arr));
        const RamDiagnosis rd = classify_ram(st.ram);
        j.set("ram_total_phys_gib", JsonValue::make_double(rd.phys_gib));
        j.set("ram_commit_limit_gib", JsonValue::make_double(rd.commit_gib));
        j.set("ram_recommended_profile", JsonValue::make_string(memory_profile_id(rd.recommended)));
        j.set("ram_recommended_label", JsonValue::make_string(rd.recommended_label_ja));
        j.set("ram_commit_warning", JsonValue::make_bool(rd.commit_warning));
        j.set("ram_warning", JsonValue::make_string(rd.warning_ja));
        j.set("memory_profile", JsonValue::make_string(memory_profile_id(prefs.memory_profile)));
        j.set("memory_profile_resolved", JsonValue::make_string(memory_profile_id(resolve_memory_profile(prefs.memory_profile, st.ram))));
    }
    j.set("ready_to_launch", JsonValue::make_bool(st.ready_to_launch()));
    j.set("ready_to_build", JsonValue::make_bool(st.ready_to_build()));

    std::string body = dump_json(j, 2);
    emit_stdout_utf8(body);
    write_optional_file(out_file, body);
    return 0;
}

int run_headless_server(const fs::path& root,
                        const fs::path& cfg_path,
                        int port_override,
                        const std::string& host_override,
                        const std::string& pack_override,
                        const std::string& engine_kind,
                        const std::string& lg_mode_ov,
                        const std::string& cvec_path_ov,
                        bool cvec_on_ov,
                        bool cvec_simple_ov,
                        double cvec_scale_ov,
                        const std::string& memory_profile_ov,
                        int ready_timeout_s,
                        bool ready_timeout_explicit,
                        int hold_ms,
                        const fs::path& out_file) {
    LauncherConfig cfg;
    std::string err;
    if (!load_config_file(cfg_path, cfg, &err)) {
        emit_stdout_utf8("ERROR: " + err + "\n");
        return 2;
    }
    if (!host_override.empty()) cfg.host = host_override;
    if (port_override > 0) cfg.port = port_override;
    LauncherPrefs prefs;
    load_launcher_prefs(root, prefs);
    const fs::path models_root = resolve_models_root(prefs, root);
    const MemoryProfile mem_requested =
        memory_profile_ov.empty() ? prefs.memory_profile : parse_memory_profile(memory_profile_ov);
    const RamStatus ram_now = query_ram_status();
    const MemoryProfile mem_resolved = resolve_memory_profile(mem_requested, ram_now);

    std::vector<std::string> pack_notes;
    if (!pack_override.empty()) {
        cfg.pack_dir = pack_override;
        sync_pack_companions(cfg, root, &pack_notes, models_root);
    }
    if (!lg_mode_ov.empty()) {
        cfg.lang_guard_mode = lg_mode_ov;
        cfg.lang_guard_enabled = (lg_mode_ov != "off");
    }
    if (cvec_simple_ov) {
        cfg.cvec_enabled = true;
        cfg.cvec_use_preset = true;
        cfg.cvec_path.clear();
    } else if (!cvec_path_ov.empty()) {
        cfg.cvec_use_preset = false;
        cfg.cvec_path = cvec_path_ov;
        cfg.cvec_enabled = cvec_on_ov;
        cfg.cvec_scale = cvec_scale_ov;
    }

    VerifiedCvecPreset preset = detect_verified_cvec_preset(cfg, root, models_root);
    LauncherConfig eff_cfg;
    if (!resolve_effective_cvec_config(cfg, preset, eff_cfg, &err)) {
        emit_stdout_utf8("ERROR: " + err + "\n");
        return 2;
    }
    cfg = eff_cfg;
    if (is_m5_config_hint(cfg)) {
        cfg.lang_guard_enabled = false;
        cfg.lang_guard_mode = "off";
        if (!ready_timeout_explicit && ready_timeout_s < 360) {
            ready_timeout_s = 360;  // allow first-time ~150 s --pack-cache generation
        }
    }
    if (mem_resolved == MemoryProfile::LowRam) {
        apply_low_ram_serve_defaults(cfg, false, &pack_notes);
    }

    EnvironmentStatus env = detect_environment(root, &cfg, true);
    if (!env.has_venv_python || !env.has_server_py) {
        emit_stdout_utf8("ERROR: python or server.py not detected under root\n");
        return 3;
    }

    // Write runtime config reflecting live overrides (same path as GUI start_server)
    fs::path runtime_cfg = root / L"logs" / L"launcher-headless-config.json";
    if (!save_config_file(runtime_cfg, cfg, &err)) {
        emit_stdout_utf8("ERROR: save runtime config failed: " + err + "\n");
        return 3;
    }

    std::map<std::wstring, std::wstring> setvars_env;
    if (env.has_oneapi_setvars && engine_kind != "mock") {
        capture_oneapi_setvars_env(env.oneapi_setvars, setvars_env);
    }

    auto argv = build_server_argv(env.python_exe.wstring(), env.server_py.wstring(),
                                  runtime_cfg.wstring(), cfg, utf8_to_wide(engine_kind));
    std::wstring cmdline = join_win_cmdline(argv);

    std::map<std::wstring, std::wstring> env_ov;
    env_ov[L"ZES_ENABLE_SYSMAN"] = L"1";
    env_ov[L"ARCHI_SKIP_DEVICE_TUNE"] = L"1";
    env_ov[L"ARCHI_ARENA_NO_REGISTER"] = L"1";
    apply_memory_profile_env(env_ov, mem_requested, ram_now);
    if (!env.serve_pythonpath.empty()) {
        std::wstring cur_pp = get_env_wide(L"PYTHONPATH");
        env_ov[L"PYTHONPATH"] = cur_pp.empty()
                                    ? env.serve_pythonpath.wstring()
                                    : (env.serve_pythonpath.wstring() + L";" + cur_pp);
    }
    std::vector<std::wstring> extra_paths;
    if (setvars_env.empty()) {
        for (const auto& b : collect_oneapi_runtime_bins(env.oneapi_root)) {
            extra_paths.push_back(b.wstring());
        }
    }

    ManagedProcess proc;
    std::mutex log_mu;
    LogRingBuffer ring;
    std::atomic<bool> exited{false};
    std::atomic<DWORD> exit_code{0};

    const auto* base_env_ptr = setvars_env.empty() ? nullptr : &setvars_env;
    if (!proc.start(
            cmdline, root.wstring(), env_ov, extra_paths,
            [&](const std::wstring& ln) {
                std::lock_guard<std::mutex> lk(log_mu);
                ring.append(ln, true);
            },
            [&](DWORD rc) {
                exit_code.store(rc);
                exited.store(true);
            },
            &err, base_env_ptr)) {
        emit_stdout_utf8("ERROR: start failed: " + err + "\n");
        return 4;
    }

    DWORD child_pid = proc.pid();
    auto t0 = std::chrono::steady_clock::now();
    HealthSnapshot snap;
    bool became_ready = false;
    while (!exited.load()) {
        snap = poll_server_health(cfg.host, cfg.port, 1200);
        if (snap.reachable && snap.loaded) {
            became_ready = true;
            break;
        }
        auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
                           std::chrono::steady_clock::now() - t0)
                           .count();
        if (elapsed >= ready_timeout_s) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }

    if (became_ready && hold_ms > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(hold_ms));
        snap = poll_server_health(cfg.host, cfg.port, 1200);
    }

    auto t_stop0 = std::chrono::steady_clock::now();
    proc.stop(10000);
    auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::steady_clock::now() - t_stop0)
                       .count();

    // Verify endpoint is unreachable after clean stop
    HealthSnapshot after_stop = poll_server_health(cfg.host, cfg.port, 500);

    JsonValue j = JsonValue::make_object();
    j.set("version", JsonValue::make_string(kLauncherVersion));
    j.set("pack_dir", JsonValue::make_string(cfg.pack_dir));
    j.set("native_gguf", JsonValue::make_string(cfg.native_gguf));
    j.set("ple_gguf", JsonValue::make_string(cfg.ple_gguf));
    j.set("model_name", JsonValue::make_string(cfg.model_name));
    j.set("expert_cache", JsonValue::make_string(cfg.expert_cache));
    j.set("memory_profile", JsonValue::make_string(memory_profile_id(mem_requested)));
    j.set("memory_profile_resolved", JsonValue::make_string(memory_profile_id(mem_resolved)));
    j.set("max_context", JsonValue::make_int(cfg.max_context));
    j.set("ram_summary", JsonValue::make_string(classify_ram(ram_now).summary_ja));
    j.set("cvec_preset_label", JsonValue::make_string(preset.model_label));
    j.set("cvec_preset_eligible", JsonValue::make_bool(preset.eligible));
    j.set("cvec_resolved_path", JsonValue::make_string(cfg.cvec_path));
    j.set("setvars_env_count", JsonValue::make_int(static_cast<int64_t>(setvars_env.size())));
    j.set("cmdline", JsonValue::make_string(wide_to_utf8(cmdline)));
    j.set("child_pid", JsonValue::make_int(static_cast<int64_t>(child_pid)));
    j.set("became_ready", JsonValue::make_bool(became_ready));
    j.set("stop_ms", JsonValue::make_int(stop_ms));
    j.set("reachable_after_stop", JsonValue::make_bool(after_stop.reachable));
    j.set("engine_version", JsonValue::make_string(snap.version));
    j.set("expert_slots", JsonValue::make_int(snap.expert_slots));
    j.set("vram_free_mib", JsonValue::make_int(snap.vram_free_mib));
    j.set("lang_guard_enabled", JsonValue::make_bool(snap.lang_guard_enabled));
    j.set("lang_guard_mode", JsonValue::make_string(snap.lang_guard_mode));
    j.set("cvec_enabled", JsonValue::make_bool(snap.cvec_enabled));
    j.set("cvec_loaded", JsonValue::make_bool(snap.cvec_loaded));
    j.set("cvec_scale", JsonValue::make_double(snap.cvec_scale));
    {
        std::lock_guard<std::mutex> lk(log_mu);
        j.set("log_lines_total", JsonValue::make_int(static_cast<int64_t>(ring.total_count())));
        j.set("keepwarm_hidden", JsonValue::make_int(static_cast<int64_t>(ring.keepwarm_hidden_count())));
        j.set("log_filtered", JsonValue::make_string(ring.render_utf8(true)));
    }

    std::string body = dump_json(j, 2);
    emit_stdout_utf8(body);
    write_optional_file(out_file, body);
    return (became_ready && !after_stop.reachable) ? 0 : 5;
}

int run_headless_build(const fs::path& root,
                       const std::string& preset_str,
                       const fs::path& build_dir,
                       const fs::path& out_file) {
    EnvironmentStatus env = detect_environment(root, nullptr, true);
    BuildPreset preset = parse_build_preset(preset_str);
    std::wstring cmdline = build_offline_compile_cmdline(env, preset, build_dir);

    ManagedProcess proc;
    std::mutex mu;
    int max_cur = 0, max_tot = 0;
    size_t lines_n = 0;
    std::atomic<bool> done{false};
    std::atomic<DWORD> rc_val{1};
    std::string err;

    auto t0 = std::chrono::steady_clock::now();
    if (!proc.start(
            cmdline, (env.source_dir.empty() ? root : env.source_dir).wstring(), {}, {},
            [&](const std::wstring& ln) {
                std::lock_guard<std::mutex> lk(mu);
                ++lines_n;
                int c = 0, t = 0;
                if (parse_build_progress(wide_to_utf8(ln), c, t)) {
                    max_cur = c;
                    max_tot = t;
                }
            },
            [&](DWORD rc) {
                rc_val.store(rc);
                done.store(true);
            },
            &err)) {
        emit_stdout_utf8("ERROR: headless build start failed: " + err + "\n");
        return 2;
    }

    while (!done.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    proc.stop(1000);
    double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    JsonValue j = JsonValue::make_object();
    j.set("version", JsonValue::make_string(kLauncherVersion));
    j.set("preset", JsonValue::make_string(wide_to_utf8(build_preset_id(preset))));
    j.set("cmdline", JsonValue::make_string(wide_to_utf8(cmdline)));
    j.set("rc", JsonValue::make_int(static_cast<int64_t>(rc_val.load())));
    j.set("elapsed_s", JsonValue::make_double(elapsed_s));
    j.set("progress_cur", JsonValue::make_int(max_cur));
    j.set("progress_total", JsonValue::make_int(max_tot));
    j.set("log_lines", JsonValue::make_int(static_cast<int64_t>(lines_n)));

    std::string body = dump_json(j, 2);
    emit_stdout_utf8(body);
    write_optional_file(out_file, body);
    return rc_val.load() == 0 ? 0 : 1;
}

}  // namespace

int WINAPI wWinMain(HINSTANCE hInst, HINSTANCE, PWSTR, int nCmdShow) {
    int argc = 0;
    LPWSTR* argv_w = ::CommandLineToArgvW(::GetCommandLineW(), &argc);
    std::vector<std::wstring> args;
    if (argv_w) {
        for (int i = 1; i < argc; ++i) args.emplace_back(argv_w[i]);
        ::LocalFree(argv_w);
    }

    // Attach to parent console only when CLI flags are passed so double-clicking never flashes a console
    if (!args.empty()) {
        ::AttachConsole(ATTACH_PARENT_PROCESS);
    }

    fs::path root_dir = infer_root_from_exe_dir(get_exe_dir());
    fs::path cfg_path;
    fs::path out_file;
    fs::path build_dir;
    bool do_version = false;
    bool do_selftest = false;
    bool do_check_env = false;
    bool do_headless_run = false;
    bool do_headless_build = false;
    int gui_smoke_ms = 0;
    int port_ov = 0;
    std::string host_ov;
    std::string pack_ov;
    std::string engine_kind = "architec";
    std::string lg_mode_ov;
    std::string cvec_path_ov;
    std::string memory_profile_ov;
    bool cvec_on_ov = false;
    bool cvec_simple_ov = false;
    double cvec_scale_ov = 1.0;
    std::string preset_str = "generic-x86_64-v3-release";
    int ready_timeout_s = 120;
    bool ready_timeout_explicit = false;
    int hold_ms = 1000;

    for (size_t i = 0; i < args.size(); ++i) {
        const auto& a = args[i];
        auto next_val = [&]() -> std::wstring {
            return (i + 1 < args.size()) ? args[++i] : L"";
        };
        if (a == L"--version" || a == L"-v") do_version = true;
        else if (a == L"--selftest") do_selftest = true;
        else if (a == L"--check-env") do_check_env = true;
        else if (a == L"--headless-run") do_headless_run = true;
        else if (a == L"--headless-build") do_headless_build = true;
        else if (a == L"--root") root_dir = fs::path(next_val());
        else if (a == L"--config") cfg_path = fs::path(next_val());
        else if (a == L"--out") out_file = fs::path(next_val());
        else if (a == L"--build-dir") build_dir = fs::path(next_val());
        else if (a == L"--preset") preset_str = wide_to_utf8(next_val());
        else if (a == L"--port") port_ov = std::stoi(wide_to_utf8(next_val()));
        else if (a == L"--host") host_ov = wide_to_utf8(next_val());
        else if (a == L"--pack") pack_ov = wide_to_utf8(next_val());
        else if (a == L"--engine") engine_kind = wide_to_utf8(next_val());
        else if (a == L"--lang-guard") lg_mode_ov = wide_to_utf8(next_val());
        else if (a == L"--cvec-path") cvec_path_ov = wide_to_utf8(next_val());
        else if (a == L"--memory-profile") memory_profile_ov = wide_to_utf8(next_val());
        else if (a == L"--cvec-on") cvec_on_ov = true;
        else if (a == L"--cvec-simple") cvec_simple_ov = true;
        else if (a == L"--cvec-scale") cvec_scale_ov = std::stod(wide_to_utf8(next_val()));
        else if (a == L"--ready-timeout-s") { ready_timeout_s = std::stoi(wide_to_utf8(next_val())); ready_timeout_explicit = true; }
        else if (a == L"--hold-ms") hold_ms = std::stoi(wide_to_utf8(next_val()));
        else if (a == L"--gui-smoke-ms") gui_smoke_ms = std::stoi(wide_to_utf8(next_val()));
    }

    if (do_version) {
        std::string v = std::string(kLauncherVersion) + "\n";
        emit_stdout_utf8(v);
        write_optional_file(out_file, v);
        return 0;
    }
    if (do_selftest) {
        return run_selftest(out_file);
    }
    if (do_check_env) {
        return run_check_env(root_dir, cfg_path, out_file);
    }
    if (do_headless_run) {
        return run_headless_server(root_dir, cfg_path, port_ov, host_ov, pack_ov, engine_kind,
                                   lg_mode_ov, cvec_path_ov, cvec_on_ov, cvec_simple_ov, cvec_scale_ov,
                                   memory_profile_ov, ready_timeout_s, ready_timeout_explicit, hold_ms, out_file);
    }
    if (do_headless_build) {
        return run_headless_build(root_dir, preset_str, build_dir, out_file);
    }

    ui::LauncherWindow win(root_dir, cfg_path, gui_smoke_ms);
    return win.run(hInst, nCmdShow);
}
