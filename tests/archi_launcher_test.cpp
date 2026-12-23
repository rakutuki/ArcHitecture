// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Pure-MIT unit & integration test suite for Phase 28 GUI Launcher (architec-launcher).
// Tests: JSON round-trip, config/CLI generation, R3/R2 default-OFF contract, keepwarm filter,
// UTF-8/CP932 split-chunk decoding, environment & toolchain detection, and Win32 Job Object process lifecycle.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

#include "launcher/env_detector.hpp"
#include "launcher/json_lite.hpp"
#include "launcher/launcher_config.hpp"
#include "launcher/log_engine.hpp"
#include "launcher/process_monitor.hpp"

using namespace archi::launcher;
namespace fs = std::filesystem;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void write_synth_cvec_gguf(const fs::path& out_path,
                           const std::string& arch,
                           const std::vector<std::tuple<std::string, std::vector<uint64_t>>>& tensors);

void test_json_roundtrip_and_unknown_preservation() {
    const std::string src = "\xEF\xBB\xBF"
        R"({
  "exe": "C:\\opt\\engine\\architec.exe",
  "host": "0.0.0.0",
  "port": 8080,
  "keepwarm": 25,
  "args": ["--pack", "data/packs/iq3_s", "--max-context", "262144", "--kv", "int8", "--spec", "4"],
  "env": {"ZES_ENABLE_SYSMAN": "1", "ARCHI_KVA": "1"},
  "conversation_save_compress": true,
  "reasoning_budget_tokens": 4096,
  "vision": {"exe": "build/architec-vision.exe", "gpu": false, "max_tokens": 1024},
  "lang_guard": {"enabled": false, "mode": "off", "penalty_non_jis": -4.5},
  "control_vector": {"enabled": false, "path": "", "mode": "project", "dir": "per-layer", "layers": [4, 44], "default_scale": 1.0}
})";

    LauncherConfig cfg;
    std::string err;
    CHECK(load_config_from_json_string(src, cfg, &err));
    CHECK(cfg.host == "0.0.0.0");
    CHECK(cfg.port == 8080);
    CHECK(cfg.max_context == 262144);
    CHECK(cfg.pack_dir == "data/packs/iq3_s");
    CHECK(cfg.vision_exe == "build/architec-vision.exe");
    CHECK(!cfg.lang_guard_enabled);
    CHECK(cfg.lang_guard_mode == "off");
    CHECK(!cfg.cvec_enabled);
    CHECK(cfg.cvec_path.empty());
    CHECK(std::fabs(cfg.cvec_scale - 1.0) < 1e-9);

    // Modify UI-editable fields and serialize back
    cfg.port = 18080;
    cfg.max_context = 131072;
    cfg.lang_guard_enabled = true;
    cfg.lang_guard_mode = "auto";
    cfg.cvec_enabled = true;
    cfg.cvec_path = "synth.gguf";
    cfg.cvec_scale = 0.75;
    cfg.cvec_dir = "shared";

    JsonValue out = apply_config_to_json(cfg);
    std::string dumped = dump_json(out, 2);

    // Re-parse and verify unknown keys & flags are completely preserved
    LauncherConfig cfg2;
    CHECK(load_config_from_json_string(dumped, cfg2, &err));
    CHECK(cfg2.port == 18080);
    CHECK(cfg2.max_context == 131072);
    CHECK(cfg2.lang_guard_enabled);
    CHECK(cfg2.lang_guard_mode == "auto");
    CHECK(cfg2.cvec_enabled);
    CHECK(cfg2.cvec_path == "synth.gguf");
    CHECK(cfg2.cvec_dir == "shared");
    CHECK(std::fabs(cfg2.cvec_scale - 0.75) < 1e-6);

    // Verify unknown keys & engine flags survived untouched
    CHECK(cfg2.raw_json.find("conversation_save_compress") != nullptr);
    CHECK(cfg2.raw_json.find("conversation_save_compress")->as_bool(false) == true);
    CHECK(cfg2.raw_json.find("reasoning_budget_tokens")->as_int() == 4096);
    CHECK(cfg2.raw_json.find("env")->find("ARCHI_KVA")->as_string() == "1");
    CHECK(get_arg_flag(*cfg2.raw_json.find("args"), "--kv") == "int8");
    CHECK(get_arg_flag(*cfg2.raw_json.find("args"), "--spec") == "4");
    CHECK(cfg2.raw_json.find("vision")->find("max_tokens")->as_int() == 1024);

    // Unicode surrogate pair & escapes
    JsonValue uj;
    CHECK(parse_json(R"({"ja":"\u65E5\u672C\u8A9E","emoji":"\uD83D\uDE80"})", uj, &err));
    CHECK(uj.find("ja")->as_string() == "\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E");
    CHECK(uj.find("emoji")->as_string() == "\xF0\x9F\x9A\x80");
}

void test_cli_generation_and_quoting() {
    CHECK(quote_win_arg(L"simple") == L"simple");
    CHECK(quote_win_arg(L"path with space\\a") == L"\"path with space\\a\"");
    CHECK(quote_win_arg(L"C:\\Program Files\\") == L"\"C:\\Program Files\\\\\"");
    CHECK(quote_win_arg(L"a\"b") == L"\"a\\\"b\"");

    LauncherConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 18080;
    cfg.keepwarm_s = 25.0;
    cfg.lang_guard_enabled = false;
    cfg.lang_guard_mode = "off";
    cfg.cvec_enabled = false;
    cfg.cvec_path = "";

    auto argv = build_server_argv(L".venv\\Scripts\\python.exe", L"own\\serve\\server.py",
                                  L"config\\architec.json", cfg, L"architec");
    std::wstring cmd = join_win_cmdline(argv);
    CHECK(cmd.find(L"--engine architec") != std::wstring::npos);
    CHECK(cmd.find(L"--host 127.0.0.1") != std::wstring::npos);
    CHECK(cmd.find(L"--port 18080") != std::wstring::npos);
    CHECK(cmd.find(L"--lang-guard off") != std::wstring::npos);
    CHECK(cmd.find(L"--cvec-enabled off") != std::wstring::npos);
    CHECK(cmd.find(L"--cvec-path") == std::wstring::npos);

    // Enable both R3 and R2
    cfg.lang_guard_enabled = true;
    cfg.lang_guard_mode = "ja";
    cfg.cvec_enabled = true;
    cfg.cvec_path = "C:\\temp\\my vec.gguf";
    cfg.cvec_scale = 0.5;
    cfg.cvec_dir = "shared";
    auto argv2 = build_server_argv(L"python.exe", L"server.py", L"cfg.json", cfg, L"architec");
    std::wstring cmd2 = join_win_cmdline(argv2);
    CHECK(cmd2.find(L"--lang-guard ja") != std::wstring::npos);
    CHECK(cmd2.find(L"--cvec-enabled on") != std::wstring::npos);
    CHECK(cmd2.find(L"--cvec-path \"C:\\temp\\my vec.gguf\"") != std::wstring::npos);
    CHECK(cmd2.find(L"--cvec-scale 0.5") != std::wstring::npos);
    CHECK(cmd2.find(L"--cvec-dir shared") != std::wstring::npos);

    // Validation guards
    LauncherConfig bad = cfg;
    bad.cvec_enabled = true;
    bad.cvec_path.clear();
    CHECK(!validate_launcher_config(bad).empty());
    bad.cvec_enabled = false;
    bad.port = 70000;
    CHECK(!validate_launcher_config(bad).empty());
}

void test_keepwarm_filter_and_ring_buffer() {
    // Filtered lines
    CHECK(is_keepwarm_log_line("[keepwarm] ok 14.2 ms"));
    CHECK(is_keepwarm_log_line("Keepwarm: tick #12 ok"));
    CHECK(is_keepwarm_log_line("internal_keepwarm completed"));
    CHECK(is_keepwarm_log_line("127.0.0.1 - - \"GET /health HTTP/1.1\" 200 -"));
    CHECK(is_keepwarm_log_line("127.0.0.1 - - \"GET /metrics HTTP/1.1\" 200 -"));
    CHECK(is_keepwarm_log_line("GEN 1 ckpt=0 1,2,3"));
    CHECK(is_keepwarm_log_line(": keep-alive"));

    // Real Desktop engine.log 25s keepwarm 4-line probe pattern (canonical architec prefix and legacy strata prefix from older rollback engines)
    CHECK(is_keepwarm_log_line("strata serve: prompt 53 tokens = 0 reused + 53 read in 259 ms (204.6 tok/s), 1 generated in 17 ms (58.8 tok/s), drafts accepted 0 of 0, 0 checkpoints"));
    CHECK(is_keepwarm_log_line("architec serve: prompt 53 tokens = 0 reused + 53 read in 259 ms (204.6 tok/s), 1 generated in 17 ms (58.8 tok/s), drafts accepted 0 of 0, 0 checkpoints"));
    CHECK(is_keepwarm_log_line("strata serve: draft cost table: n=1 17.0ms"));
    CHECK(is_keepwarm_log_line("architec serve: draft cost table: n=1 17.0ms"));
    CHECK(is_keepwarm_log_line("strata serve: decode expert cache hit rate: 98.4% (hits=120/122)"));
    CHECK(is_keepwarm_log_line("strata serve: route tail skip: 12 / 64"));

    // Engine log prefix display normalization (legacy "strata:" -> "architec:")
    CHECK(format_engine_log_line_w(L"strata: startup_timing_ms: total=4200.0") == L"architec: startup_timing_ms: total=4200.0");
    CHECK(format_engine_log_line_w(L"strata serve: prompt 10 tokens") == L"architec serve: prompt 10 tokens");
    CHECK(format_engine_log_line_w(L"  strata generate: ready") == L"  architec generate: ready");
    CHECK(format_engine_log_line_w(L"path C:\\Strata-data\\models unchanged") == L"path C:\\Strata-data\\models unchanged");

    // NEVER filtered lines (normal logs + real generation + keepwarm errors!)
    CHECK(!is_keepwarm_log_line("strata serve: prompt 128 tokens = 0 reused + 128 read in 400 ms, 64 generated in 800 ms, drafts accepted 20 of 30, 1 checkpoints"));
    CHECK(!is_keepwarm_log_line("ready: http://127.0.0.1:8080"));
    CHECK(!is_keepwarm_log_line("strata: startup_timing_ms: total=4174.1"));
    CHECK(!is_keepwarm_log_line("[keepwarm] ERROR: engine died (rc=1)"));
    CHECK(!is_keepwarm_log_line("keepwarm failed: timeout exception"));
    CHECK(!is_keepwarm_log_line("keepwarm interval configured: 25s"));
    CHECK(!is_keepwarm_log_line("127.0.0.1 - - \"GET /health HTTP/1.1\" 503 -"));

    LogRingBuffer buf(100);
    CHECK(buf.append(L"ready: http://127.0.0.1:8080", true) == true);
    CHECK(buf.append(L"[keepwarm] ok 11.0 ms", true) == false);
    CHECK(buf.append(L"[keepwarm] ERROR: connection lost", true) == true);
    CHECK(buf.append(L"keepwarm: ping 2", true) == false);
    CHECK(buf.total_count() == 4);
    CHECK(buf.keepwarm_hidden_count() == 2);

    std::string filtered = buf.render_utf8(true);
    std::string unfiltered = buf.render_utf8(false);
    CHECK(filtered.find("ready:") != std::string::npos);
    CHECK(filtered.find("ERROR: connection lost") != std::string::npos);
    CHECK(filtered.find("[keepwarm] ok") == std::string::npos);
    CHECK(unfiltered.find("[keepwarm] ok") != std::string::npos);
    CHECK(unfiltered.find("keepwarm: ping 2") != std::string::npos);
}

void test_utf8_and_cp932_split_chunk_decoder() {
    // Valid UTF-8 Japanese string split mid-character across chunks
    const std::string jp_utf8 = "\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E\xE3\x83\x86\xE3\x82\xB9\xE3\x83\x88";  // 日本語テスト
    CHECK(is_valid_utf8(jp_utf8));
    std::string full_utf8 = "\x1b[32m" + jp_utf8 + "\x1b[0m\r\n";

    TextStreamDecoder dec;
    auto l1 = dec.feed(std::string_view(full_utf8).substr(0, 7));  // split inside multi-byte char
    CHECK(l1.empty());
    auto l2 = dec.feed(std::string_view(full_utf8).substr(7));
    CHECK(l2.size() == 1);
    CHECK(wide_to_utf8(l2[0]) == jp_utf8);

    // CP932 bytes for "日本語" = 93 FA 96 7B 8C EA (invalid UTF-8 -> auto CP932 decode on Windows)
    const std::string jp_cp932("\x93\xFA\x96\x7B\x8C\xEA", 6);
    CHECK(!is_valid_utf8(jp_cp932));
#ifdef _WIN32
    std::wstring w_cp932 = decode_line_auto(jp_cp932);
    CHECK(w_cp932 == L"\u65E5\u672C\u8A9E");
#endif

    // Build progress parser
    int cur = 0, tot = 0;
    CHECK(parse_build_progress("[1/95] Building CXX object foo.cpp.obj", cur, tot));
    CHECK(cur == 1 && tot == 95);
    CHECK(parse_build_progress("  [95/95] Linking CXX executable architec.exe", cur, tot));
    CHECK(cur == 95 && tot == 95);
    CHECK(!parse_build_progress("[96/95] invalid", cur, tot));
    CHECK(!parse_build_progress("[info] not progress", cur, tot));
}

void test_env_detection_and_build_cmdline() {
    std::error_code ec;
    fs::path tmp = fs::temp_directory_path(ec) / L"archi_launcher_test_env";
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp / L"config", ec);
    fs::create_directories(tmp / L"own-serve-m26" / L"own" / L"serve", ec);
    fs::create_directories(tmp / L"own-serve-m27" / L"own" / L"serve", ec);
    fs::create_directories(tmp / L".venv" / L"Scripts", ec);
    fs::create_directories(tmp / L"data" / L"packs" / L"iq3_s", ec);

    // Unbuilt state: CMakeLists.txt exists, no architec.exe yet.
    // Also verify strict pack validation: empty pack dir must NOT pass as valid pack.
    std::ofstream(tmp / L"CMakeLists.txt") << "# dummy\n";
    std::ofstream(tmp / L"own-serve-m26" / L"own" / L"serve" / L"server.py") << "# m26\n";
    std::ofstream(tmp / L"own-serve-m27" / L"own" / L"serve" / L"server.py") << "# m27\n";
    std::ofstream(tmp / L".venv" / L"Scripts" / L"python.exe") << "MZ";
    std::ofstream(tmp / L"config" / L"prod-architec-m27b.json") << R"({"exe":"build/architec.exe","port":8080})";

    CHECK(!is_valid_model_pack_dir(tmp / L"data" / L"packs" / L"iq3_s"));
    EnvironmentStatus st_empty_pack = detect_environment(tmp, nullptr, false);
    CHECK(!st_empty_pack.has_model_pack);

    // Populate required pack payload files (dense.bin & experts.bin)
    std::ofstream(tmp / L"data" / L"packs" / L"iq3_s" / L"dense.bin") << "DENSE";
    std::ofstream(tmp / L"data" / L"packs" / L"iq3_s" / L"experts.bin") << "EXPERTS";
    CHECK(is_valid_model_pack_dir(tmp / L"data" / L"packs" / L"iq3_s"));

    EnvironmentStatus st_unbuilt = detect_environment(tmp, nullptr, false);
    CHECK(!st_unbuilt.has_engine_exe);
    CHECK(st_unbuilt.has_venv_python);
    CHECK(st_unbuilt.has_server_py);
    CHECK(st_unbuilt.serve_pythonpath.filename() == L"own-serve-m27");  // newest side-by-side wins
    CHECK(st_unbuilt.has_model_pack);
    CHECK(st_unbuilt.has_config_file);
    CHECK(st_unbuilt.has_source_tree);
    CHECK(!st_unbuilt.ready_to_launch());

    // Simulate toolchain detected -> verify build command generation
    st_unbuilt.has_oneapi_setvars = true;
    st_unbuilt.oneapi_setvars = L"C:\\Program Files (x86)\\Intel\\oneAPI\\setvars.bat";
    st_unbuilt.has_cmake = true;
    st_unbuilt.cmake_exe = L"C:\\Program Files\\CMake\\bin\\cmake.exe";
    st_unbuilt.has_ninja = true;
    st_unbuilt.ninja_exe = L"C:\\tools\\ninja.exe";
    CHECK(st_unbuilt.ready_to_build());
    std::wstring bcmd = build_offline_compile_cmdline(st_unbuilt, BuildPreset::Zen5B70Release);
    CHECK(bcmd.find(L"setvars.bat") != std::wstring::npos);
    CHECK(bcmd.find(L"-G Ninja") != std::wstring::npos);
    CHECK(bcmd.find(L"-DCMAKE_CXX_COMPILER=icx") != std::wstring::npos);
    CHECK(bcmd.find(L"--target architec architec-q4 architec-vision architec-launcher") != std::wstring::npos);

    // After build completes: binaries exist -> ready_to_launch becomes true
    fs::create_directories(tmp / L"build", ec);
    std::ofstream(tmp / L"build" / L"architec.exe") << "MZ";
    std::ofstream(tmp / L"build" / L"architec-vision.exe") << "MZ";
    EnvironmentStatus st_built = detect_environment(tmp, nullptr, false);
    CHECK(st_built.has_engine_exe);
    CHECK(st_built.has_vision_exe);
    CHECK(st_built.ready_to_launch());

    // Strict check: explicit non-existent exe or pack_dir in cfg MUST report false (no silent fallback)
    LauncherConfig strict_cfg;
    strict_cfg.cwd = wide_to_utf8(tmp.wstring());
    strict_cfg.exe = wide_to_utf8((tmp / L"missing" / L"architec.exe").wstring());
    strict_cfg.pack_dir = wide_to_utf8((tmp / L"data" / L"packs" / L"does_not_exist").wstring());
    EnvironmentStatus st_strict = detect_environment(tmp, &strict_cfg, false);
    CHECK(!st_strict.has_engine_exe);
    CHECK(!st_strict.has_model_pack);
    CHECK(!st_strict.ready_to_launch());

    // Save/load config file round-trip on disk
    LauncherConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 18081;
    cfg.lang_guard_enabled = false;
    cfg.cvec_enabled = false;
    std::string err;
    fs::path cfg_out = tmp / L"config" / L"saved.json";
    CHECK(save_config_file(cfg_out, cfg, &err));
    LauncherConfig cfg_reloaded;
    CHECK(load_config_file(cfg_out, cfg_reloaded, &err));
    CHECK(cfg_reloaded.port == 18081);

    fs::remove_all(tmp, ec);
}

void test_pack_discovery_and_companion_sync() {
    std::error_code ec;
    fs::path tmp = fs::temp_directory_path(ec) / L"archi_launcher_test_packs";
    fs::remove_all(tmp, ec);

    fs::path packs = tmp / L"Strata-data" / L"packs";
    fs::path models = tmp / L"Strata-data" / L"models";
    fs::create_directories(packs / L"iq3_s_abl" / L"tokenizer", ec);
    fs::create_directories(packs / L"iq3_s43" / L"tokenizer", ec);
    fs::create_directories(packs / L"broken_pack", ec);  // missing dense.bin/experts.bin
    fs::create_directories(models / L"IQ3_S_abl", ec);
    fs::create_directories(models / L"IQ3_S", ec);

    // Pack payloads
    std::ofstream(packs / L"iq3_s_abl" / L"dense.bin") << "D1";
    std::ofstream(packs / L"iq3_s_abl" / L"experts.bin") << "E1";
    std::ofstream(packs / L"iq3_s_abl" / L"experts.bin.src.json")
        << R"({"schema":1,"shards":[{"name":"Model-ABL-00001-of-00002.gguf"},{"name":"Model-ABL-00002-of-00002.gguf"}]})";

    std::ofstream(packs / L"iq3_s43" / L"dense.bin") << "D2";
    std::ofstream(packs / L"iq3_s43" / L"experts.bin") << "E2";
    std::ofstream(packs / L"iq3_s43" / L"experts.bin.src.json")
        << R"({"schema":1,"shards":[{"name":"Model-NORM-00001-of-00002.gguf"},{"name":"Model-NORM-00002-of-00002.gguf"}]})";

    // Matching GGUF shards (dummy tiny files, cleaned up at end of test)
    std::ofstream(models / L"IQ3_S_abl" / L"Model-ABL-00001-of-00002.gguf") << "G";
    std::ofstream(models / L"IQ3_S_abl" / L"Model-ABL-00002-of-00002.gguf") << "G";
    std::ofstream(models / L"IQ3_S" / L"Model-NORM-00001-of-00002.gguf") << "G";
    std::ofstream(models / L"IQ3_S" / L"Model-NORM-00002-of-00002.gguf") << "G";

    // Start from iq3_s_abl config (with raw_json containing vision object like prod-architec-m27b.json)
    LauncherConfig cfg;
    cfg.raw_json.ensure_object("vision").set("exe", JsonValue::make_string("build/architec-vision.exe"));
    cfg.cwd = wide_to_utf8(tmp.wstring());
    cfg.pack_dir = wide_to_utf8((packs / L"iq3_s_abl").wstring());
    cfg.tokenizer_dir = wide_to_utf8((packs / L"iq3_s_abl" / L"tokenizer").wstring());
    cfg.native_gguf = wide_to_utf8((models / L"IQ3_S_abl" / L"Model-ABL-00001-of-00002.gguf").wstring());
    cfg.ple_gguf = wide_to_utf8((models / L"IQ3_S_abl" / L"Model-ABL-00002-of-00002.gguf").wstring());
    cfg.vision_model = cfg.native_gguf;
    cfg.raw_json.ensure_object("vision").set("model", JsonValue::make_string(cfg.vision_model));
    cfg.model_name = "my-custom-alias";  // protected custom name: never auto-overwritten

    // Discover valid standard packs only (broken_pack and abliterated iq3_s_abl excluded)
    auto discovered = discover_model_packs(cfg, tmp);
    CHECK(discovered.size() == 1);
    if (!discovered.empty()) CHECK(discovered[0].filename() == L"iq3_s43");
    auto discovered_with_abl = discover_model_packs(cfg, tmp, {}, true);
    CHECK(discovered_with_abl.size() == 2);

    // Switch pack -> iq3_s43 and sync companions
    cfg.pack_dir = wide_to_utf8((packs / L"iq3_s43").wstring());
    std::vector<std::string> notes;
    CHECK(sync_pack_companions(cfg, tmp, &notes));
    CHECK(notes.size() == 4);
    CHECK(cfg.tokenizer_dir.find("iq3_s43") != std::string::npos);
    CHECK(cfg.native_gguf.find("Model-NORM-00001-of-00002.gguf") != std::string::npos);
    CHECK(cfg.ple_gguf.find("Model-NORM-00002-of-00002.gguf") != std::string::npos);
    CHECK(cfg.vision_model == cfg.native_gguf);

    // Verify apply_config_to_json persists all 4 companion fields cleanly
    JsonValue out = apply_config_to_json(cfg);
    CHECK(out.find("tokenizer") != nullptr && out.find("tokenizer")->as_string() == cfg.tokenizer_dir);
    CHECK(out.find("args") != nullptr);
    CHECK(get_arg_flag(*out.find("args"), "--pack") == cfg.pack_dir);
    CHECK(get_arg_flag(*out.find("args"), "--native") == cfg.native_gguf);
    CHECK(get_arg_flag(*out.find("args"), "--ple-gguf") == cfg.ple_gguf);
    CHECK(out.find("vision") != nullptr && out.find("vision")->find("model") != nullptr);
    if (out.find("vision") && out.find("vision")->find("model")) {
        CHECK(out.find("vision")->find("model")->as_string() == cfg.vision_model);
    }

    // Strict env check confirms has_native_gguf == true
    EnvironmentStatus st = detect_environment(tmp, &cfg, false);
    CHECK(st.has_model_pack);
    CHECK(st.has_native_gguf);

    // 4-shard pack (UD-IQ4_XS): --native -> shard 1, --ple-gguf -> last shard (shard 4)
    fs::create_directories(packs / L"ud_iq4_xs" / L"tokenizer", ec);
    fs::create_directories(models / L"UD-IQ4_XS", ec);
    std::ofstream(packs / L"ud_iq4_xs" / L"dense.bin") << "d";
    std::ofstream(packs / L"ud_iq4_xs" / L"experts.bin") << "e";
    std::ofstream(packs / L"ud_iq4_xs" / L"experts.bin.src.json")
        << "{\"shards\":[{\"name\":\"Model-UD-IQ4_XS-00001-of-00004.gguf\"},"
           "{\"name\":\"Model-UD-IQ4_XS-00002-of-00004.gguf\"},"
           "{\"name\":\"Model-UD-IQ4_XS-00003-of-00004.gguf\"},"
           "{\"name\":\"Model-UD-IQ4_XS-00004-of-00004.gguf\"}]}";
    std::ofstream(models / L"UD-IQ4_XS" / L"Model-UD-IQ4_XS-00001-of-00004.gguf") << "G";
    std::ofstream(models / L"UD-IQ4_XS" / L"Model-UD-IQ4_XS-00002-of-00004.gguf") << "G";
    std::ofstream(models / L"UD-IQ4_XS" / L"Model-UD-IQ4_XS-00003-of-00004.gguf") << "G";
    std::ofstream(models / L"UD-IQ4_XS" / L"Model-UD-IQ4_XS-00004-of-00004.gguf") << "G";
    cfg.pack_dir = wide_to_utf8((packs / L"ud_iq4_xs").wstring());
    notes.clear();
    CHECK(sync_pack_companions(cfg, tmp, &notes));
    CHECK(notes.size() == 4);
    CHECK(cfg.tokenizer_dir.find("ud_iq4_xs") != std::string::npos);
    CHECK(cfg.native_gguf.find("Model-UD-IQ4_XS-00001-of-00004.gguf") != std::string::npos);
    CHECK(cfg.ple_gguf.find("Model-UD-IQ4_XS-00004-of-00004.gguf") != std::string::npos);
    CHECK(cfg.vision_model == cfg.native_gguf);
    CHECK(cfg.model_name == "my-custom-alias");  // custom name preserved across both syncs

    // v1.2.2: auto-managed model_name / expert_cache sync
    LauncherConfig c2;
    c2.cwd = wide_to_utf8(tmp.wstring());
    c2.model_name = "xe-strata-iq3-s";  // legacy (pre-1.2.0) auto name: must upgrade to architec-*
    c2.expert_cache = "8811";
    c2.pack_dir = wide_to_utf8((packs / L"ud_iq4_xs").wstring());
    notes.clear();
    CHECK(sync_pack_companions(c2, tmp, &notes));
    CHECK(c2.model_name == "architec-ud-iq4-xs");
    CHECK(c2.ple_gguf.find("00004-of-00004.gguf") != std::string::npos);
    CHECK(c2.expert_cache == "auto");
    JsonValue o2 = apply_config_to_json(c2);
    CHECK(get_arg_flag(*o2.find("args"), "--expert-cache") == "auto");
    {
        std::string s2 = dump_json(o2);
        CHECK(s2.find("architec-ud-iq4-xs") != std::string::npos || o2.find("model_name") == nullptr);
    }
    // ud_iq4_xs -> iq3_s43 (2-shard)
    c2.pack_dir = wide_to_utf8((packs / L"iq3_s43").wstring());
    CHECK(sync_pack_companions(c2, tmp, &notes));
    CHECK(c2.model_name == "architec-iq3-s");

    CHECK(is_auto_managed_model_name("xe-strata-iq3-s"));   // legacy auto name still managed
    CHECK(is_auto_managed_model_name("architec-iq3-s"));
    CHECK(is_auto_managed_model_name(""));
    CHECK(is_auto_managed_model_name("Qwen3.8-Flash-Next-IQ3_S"));
    CHECK(!is_auto_managed_model_name("my-custom-alias"));

    fs::remove_all(tmp, ec);
}

void test_v12_prefs_protected_profiles_and_verified_cvec_preset() {
    std::error_code ec;
    fs::path tmp = fs::temp_directory_path(ec) / L"archi_launcher_test_v12";
    fs::remove_all(tmp, ec);

    // 1) LauncherPrefs default (<root>/models) & custom save/load
    LauncherPrefs prefs;
    CHECK(resolve_models_root(prefs, tmp) == (tmp / L"models").lexically_normal());
    prefs.models_root = wide_to_utf8((tmp / L"custom_models").wstring());
    CHECK(save_launcher_prefs(tmp, prefs));
    LauncherPrefs prefs2;
    CHECK(load_launcher_prefs(tmp, prefs2));
    CHECK(resolve_models_root(prefs2, tmp) == (tmp / L"custom_models").lexically_normal());

    // 2) Protected production profiles & priority ordering (architec-user.json first, launcher-prefs.json excluded)
    CHECK(is_protected_prod_profile(L"prod-architec-m27b.json"));
    CHECK(is_protected_prod_profile(L"prod-abl.json"));
    CHECK(!is_protected_prod_profile(L"architec-user.json"));
    CHECK(!is_protected_prod_profile(L"custom.json"));
    fs::create_directories(tmp / L"config", ec);
    std::ofstream(tmp / L"config" / L"prod-architec-m27b.json") << "{}";
    std::ofstream(tmp / L"config" / L"architec-user.json") << "{}";
    auto profs = discover_config_profiles(tmp);
    CHECK(profs.size() == 2);
    CHECK(profs[0].filename() == L"architec-user.json");
    CHECK(profs[1].filename() == L"prod-architec-m27b.json");
    for (const wchar_t* n : {L"prod-architec-m9.json", L"prod-architec-m92c.json", L"prod-architec-m26a.json", L"prod-architec-m29a.json"}) {
        std::ofstream(tmp / L"config" / n) << "{}";
    }
    profs = discover_config_profiles(tmp);
    CHECK(profs.size() == 6);
    if (profs.size() == 6) {
        CHECK(profs[0].filename() == L"architec-user.json");
        CHECK(profs[1].filename() == L"prod-architec-m29a.json");
        CHECK(profs[2].filename() == L"prod-architec-m27b.json");
        CHECK(profs[3].filename() == L"prod-architec-m26a.json");
        // Historical Phase 9 wave-coded m92c & m9 rank below current m10..m69 series
        CHECK(profs[4].filename() == L"prod-architec-m92c.json");
        CHECK(profs[5].filename() == L"prod-architec-m9.json");
    }
    fs::remove(tmp / L"config" / L"prod-architec-m9.json", ec);
    fs::remove(tmp / L"config" / L"prod-architec-m92c.json", ec);
    fs::remove(tmp / L"config" / L"prod-architec-m26a.json", ec);
    fs::remove(tmp / L"config" / L"prod-architec-m29a.json", ec);

    // 3) Verified-model simple Control Vector preset classification & resolution
    fs::path data = tmp / L"DataRoot";
    fs::create_directories(data / L"packs" / L"iq3_s43", ec);
    fs::create_directories(data / L"packs" / L"iq3_s_abl", ec);
    fs::create_directories(data / L"packs" / L"ud_iq4_xs", ec);
    fs::create_directories(data / L"packs" / L"other_model", ec);
    fs::create_directories(data / L"abliteration", ec);

    std::ofstream(data / L"packs" / L"iq3_s43" / L"dense.bin") << "D";
    std::ofstream(data / L"packs" / L"iq3_s43" / L"experts.bin") << "E";
    std::ofstream(data / L"packs" / L"iq3_s43" / L"experts.bin.src.json")
        << R"({"schema":1,"shards":[{"name":"Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"}]})";

    std::ofstream(data / L"packs" / L"iq3_s_abl" / L"dense.bin") << "D";
    std::ofstream(data / L"packs" / L"iq3_s_abl" / L"experts.bin") << "E";
    std::ofstream(data / L"packs" / L"iq3_s_abl" / L"experts.bin.src.json")
        << R"({"schema":1,"shards":[{"name":"Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf"}]})";

    std::ofstream(data / L"packs" / L"ud_iq4_xs" / L"dense.bin") << "D";
    std::ofstream(data / L"packs" / L"ud_iq4_xs" / L"experts.bin") << "E";
    std::ofstream(data / L"packs" / L"other_model" / L"dense.bin") << "D";
    std::ofstream(data / L"packs" / L"other_model" / L"experts.bin") << "E";

    // Local convention Control Vector .gguf (tiny synthetic file, cleaned up below)
    fs::path cv_file = data / L"abliteration" / L"default-refusal-v2.gguf";
    write_synth_cvec_gguf(cv_file, "controlvector", {{"direction.4", {2560}}, {"direction.44", {2560}}});

    // (a) IQ3_S normal -> eligible + auto-discovered default GGUF + one-click resolve succeeds without cvec_path
    LauncherConfig c_norm;
    c_norm.pack_dir = wide_to_utf8((data / L"packs" / L"iq3_s43").wstring());
    c_norm.cvec_enabled = true;
    c_norm.cvec_use_preset = true;
    c_norm.cvec_path.clear();
    auto p_norm = detect_verified_cvec_preset(c_norm, tmp);
    CHECK(p_norm.kind == VerifiedModelKind::VerifiedIQ3SNormal);
    CHECK(p_norm.eligible);
    CHECK(p_norm.has_default_gguf);
    CHECK(p_norm.default_gguf_path.filename() == L"default-refusal-v2.gguf");
    LauncherConfig eff;
    std::string err;
    CHECK(resolve_effective_cvec_config(c_norm, p_norm, eff, &err));
    CHECK(eff.cvec_path.find("default-refusal-v2.gguf") != std::string::npos);
    CHECK(eff.cvec_mode == "project" && eff.cvec_dir == "per-layer" && std::fabs(eff.cvec_scale - 1.0) < 1e-9);

    // (b) UD-IQ4_XS normal -> eligible (future verified model slot)
    LauncherConfig c_ud;
    c_ud.pack_dir = wide_to_utf8((data / L"packs" / L"ud_iq4_xs").wstring());
    auto p_ud = detect_verified_cvec_preset(c_ud, tmp);
    CHECK(p_ud.kind == VerifiedModelKind::VerifiedUDIQ4XSNormal);
    CHECK(p_ud.eligible && p_ud.has_default_gguf);

    // (c) IQ3_S abliterated -> AlreadyAbliterated (simple preset disabled, requires explicit custom GGUF)
    LauncherConfig c_abl;
    c_abl.pack_dir = wide_to_utf8((data / L"packs" / L"iq3_s_abl").wstring());
    c_abl.cvec_enabled = true;
    c_abl.cvec_use_preset = true;
    auto p_abl = detect_verified_cvec_preset(c_abl, tmp);
    CHECK(p_abl.kind == VerifiedModelKind::AlreadyAbliterated);
    CHECK(!p_abl.eligible);
    CHECK(!resolve_effective_cvec_config(c_abl, p_abl, eff, &err));
    c_abl.cvec_path = wide_to_utf8(cv_file.wstring());
    CHECK(resolve_effective_cvec_config(c_abl, p_abl, eff, &err));

    // (d) Unverified model -> None (simple preset disabled, custom GGUF required)
    LauncherConfig c_other;
    c_other.pack_dir = wide_to_utf8((data / L"packs" / L"other_model").wstring());
    c_other.cvec_enabled = true;
    c_other.cvec_use_preset = true;
    auto p_other = detect_verified_cvec_preset(c_other, tmp);
    CHECK(p_other.kind == VerifiedModelKind::None);
    CHECK(!p_other.eligible);
    CHECK(!resolve_effective_cvec_config(c_other, p_other, eff, &err));

    fs::remove_all(tmp, ec);
}

void test_metrics_parser() {
    const std::string health = R"({"loaded": true, "status": "ok"})";
    bool loaded = false;
    std::string status;
    CHECK(parse_health_json(health, loaded, status));
    CHECK(loaded && status == "ok");

    const std::string metrics = R"({
        "engine": {"version": "architec-core-1.0.0", "expert_slots": 11520, "vram_free_mib": 1030},
        "live": {"state": "idle", "tok_s": 88.5},
        "vision": {"ready": true},
        "keepwarm": {"count": 14},
        "runtime_control": {
            "lang_guard": {"enabled": true, "mode": "auto"},
            "control_vector": {"enabled": false, "loaded": true, "default_scale": 1.0}
        }
    })";
    HealthSnapshot snap;
    CHECK(parse_metrics_json(metrics, snap));
    CHECK(snap.version == "architec-core-1.0.0");
    CHECK(snap.expert_slots == 11520);
    CHECK(snap.vram_free_mib == 1030);
    CHECK(std::fabs(snap.tok_s - 88.5) < 1e-6);
    CHECK(snap.vision_ready);
    CHECK(snap.keepwarm_count == 14);
    CHECK(snap.lang_guard_enabled && snap.lang_guard_mode == "auto");
    CHECK(!snap.cvec_enabled && snap.cvec_loaded);
}

void test_v13_metrics_fields_and_live_summary() {
    const char* full = R"({
        "engine": {"model": "architec-ud-iq4-xs", "max_context": 262144, "version": "v", "expert_slots": 64, "vram_free_mib": 2048},
        "live": {"state": "idle", "tok_s": 0.0},
        "latency_summary": {"samples": 3, "ttft_ms_p50": 412.6},
        "totals": {"requests": 7},
        "uptime_s": 123.4,
        "vision": {"ready": true},
        "conversations": {"enabled": true, "count": 3, "total_mib": 12.34},
        "runtime_control": {"lang_guard": {"enabled": true, "mode": "ja"}, "control_vector": {"enabled": true, "default_scale": 0.5}}
    })";
    HealthSnapshot s;
    CHECK(parse_metrics_json(full, s));
    CHECK(s.model_name == "architec-ud-iq4-xs");
    CHECK(s.max_context == 262144);
    CHECK(std::fabs(s.ttft_ms_p50 - 412.6) < 1e-6);
    CHECK(s.requests_total == 7);
    CHECK(std::fabs(s.uptime_s - 123.4) < 1e-6);
    CHECK(s.conv_enabled && s.conv_count == 3 && std::fabs(s.conv_total_mib - 12.34) < 1e-6);

    // Legacy server without any v1.3.0 field: defaults, still parses.
    HealthSnapshot old;
    CHECK(parse_metrics_json(R"({"engine": {"version": "x", "expert_slots": 5}, "live": {"tok_s": 1.5}})", old));
    CHECK(old.model_name.empty() && old.max_context == 0 && old.ttft_ms_p50 == 0.0);
    CHECK(old.requests_total == 0 && old.uptime_s == 0.0);
    CHECK(!old.conv_enabled && old.conv_count == 0 && old.conv_total_mib == 0.0);

    // TTFT shown when idle (tok_s == 0); served model id preferred over fallback.
    std::string line = format_live_metrics_summary(s, "fallback-pack");
    CHECK(line.find("architec-ud-iq4-xs") != std::string::npos);
    CHECK(line.find("fallback-pack") == std::string::npos);
    CHECK(line.find("slots=64") != std::string::npos);
    CHECK(line.find("VRAM空き 2048 MiB") != std::string::npos);
    CHECK(line.find("TTFT 413ms") != std::string::npos);
    CHECK(line.find("tok/s") == std::string::npos);
    CHECK(line.find("Vision: OK") != std::string::npos);
    CHECK(line.find("日本語ガード: ja") != std::string::npos);
    CHECK(line.find("ステアリング: ON(0.50)") != std::string::npos);
    CHECK(line.find("会話: 3件 (12.3MiB)") != std::string::npos);

    // tok/s wins over TTFT while generating.
    s.tok_s = 42.25;
    line = format_live_metrics_summary(s, "fallback-pack");
    CHECK(line.find("tok/s") != std::string::npos && line.find("TTFT") == std::string::npos);

    // Legacy snapshot: fallback label, Vision waiting, guard/steering OFF, no conversation segment.
    line = format_live_metrics_summary(old, "fallback-pack");
    CHECK(line.find("fallback-pack") != std::string::npos);
    CHECK(line.find("1.5 tok/s") != std::string::npos);
    CHECK(line.find("Vision: 待機") != std::string::npos);
    CHECK(line.find("日本語ガード: OFF") != std::string::npos);
    CHECK(line.find("ステアリング: OFF") != std::string::npos);
    CHECK(line.find("会話:") == std::string::npos);
    old.tok_s = 0.0;
    line = format_live_metrics_summary(old, "fallback-pack");
    CHECK(line.find("TTFT") == std::string::npos && line.find("tok/s") == std::string::npos);

    CHECK(build_api_base_url("0.0.0.0", 8080) == "http://127.0.0.1:8080/v1");
    CHECK(build_api_base_url("::", 9000) == "http://127.0.0.1:9000/v1");
    CHECK(build_api_base_url("", 1) == "http://127.0.0.1:1/v1");
    CHECK(build_api_base_url("127.0.0.1", 8080) == "http://127.0.0.1:8080/v1");
    CHECK(build_api_base_url("192.168.1.10", 8081) == "http://192.168.1.10:8081/v1");
}

#ifdef _WIN32
void test_win32_managed_process_and_job_cleanup() {
    ManagedProcess proc;
    std::mutex mu;
    std::vector<std::wstring> lines;
    std::atomic<bool> exited{false};
    std::atomic<DWORD> rc{999};
    std::string err;

    // 1) Short-lived child: verify async pipe capture + EOF exit (no deadlock)
    bool ok = proc.start(
        L"cmd.exe /d /c \"echo HELLO_LAUNCHER_LINE1 && echo [keepwarm] tick && echo HELLO_LAUNCHER_LINE2\"",
        L"", {}, {},
        [&](const std::wstring& ln) {
            std::lock_guard<std::mutex> lk(mu);
            lines.push_back(ln);
        },
        [&](DWORD code) {
            rc.store(code);
            exited.store(true);
        },
        &err);
    CHECK(ok);
    for (int i = 0; i < 100 && !exited.load(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    proc.stop(1000);
    CHECK(exited.load());
    CHECK(rc.load() == 0);
    bool got1 = false, got2 = false;
    for (const auto& l : lines) {
        if (l.find(L"HELLO_LAUNCHER_LINE1") != std::wstring::npos) got1 = true;
        if (l.find(L"HELLO_LAUNCHER_LINE2") != std::wstring::npos) got2 = true;
    }
    CHECK(got1 && got2);

    // 2) Long-lived child tree: verify Job Object clean termination leaves 0 survivors
    std::atomic<bool> exited2{false};
    bool ok2 = proc.start(
        L"cmd.exe /d /c \"ping -n 30 127.0.0.1 >nul\"",
        L"", {}, {},
        nullptr,
        [&](DWORD) { exited2.store(true); },
        &err);
    CHECK(ok2);
    DWORD child_pid = proc.pid();
    CHECK(child_pid != 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    proc.stop(200);  // Escalates to TerminateJobObject cleanly
    CHECK(!proc.is_running());

    // Confirm PID is genuinely gone
    HANDLE hCheck = ::OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, child_pid);
    bool alive = false;
    if (hCheck) {
        DWORD code = 0;
        if (::GetExitCodeProcess(hCheck, &code) && code == STILL_ACTIVE) alive = true;
        ::CloseHandle(hCheck);
    }
    CHECK(!alive);

    // 3) Verify base_env + prepend_paths + case-insensitive override merging
    std::map<std::wstring, std::wstring> base_env;
    base_env[L"Path"] = L"C:\\Windows\\System32";
    base_env[L"ONEAPI_ROOT"] = L"C:\\opt\\oneapi";
    std::map<std::wstring, std::wstring> ov;
    ov[L"oneapi_root"] = L"C:\\opt\\oneapi2";
    ov[L"ZES_ENABLE_SYSMAN"] = L"1";
    auto blk = build_merged_env_block(ov, {L"C:\\opt\\bin"}, &base_env);
    std::vector<std::wstring> entries;
    for (size_t i = 0; i < blk.size() && blk[i] != L'\0'; ) {
        std::wstring s(&blk[i]);
        i += s.size() + 1;
        entries.push_back(s);
    }
    CHECK(entries.size() == 3);  // Path, ONEAPI_ROOT (overridden, no duplicate), ZES_ENABLE_SYSMAN
    bool path_ok = false, oneapi_ok = false, sysman_ok = false;
    for (const auto& e : entries) {
        if (e.find(L"C:\\opt\\bin;C:\\Windows\\System32") != std::wstring::npos) path_ok = true;
        if (e.find(L"=C:\\opt\\oneapi2") != std::wstring::npos) oneapi_ok = true;
        if (e == L"ZES_ENABLE_SYSMAN=1") sysman_ok = true;
    }
    CHECK(path_ok && oneapi_ok && sysman_ok);
}
#endif

// ArcHitecture-H: five build presets, old ids still accepted, explicit -DARCHI_CPU_TARGET, host CPU ISA label
void test_h_presets_and_cpu_isa() {
    // ids round-trip
    CHECK(build_preset_id(BuildPreset::GenericX86_64V3Release) == L"generic-x86_64-v3-release");
    CHECK(build_preset_id(BuildPreset::GenericX86_64V3WithTests) == L"generic-x86_64-v3-with-tests");
    CHECK(build_preset_id(BuildPreset::Zen5B70Release) == L"zen5-b70-release");
    CHECK(build_preset_id(BuildPreset::Zen5B70WithTests) == L"zen5-b70-with-tests");
    CHECK(build_preset_id(BuildPreset::CpuOnlyTools) == L"vision-and-launcher-only");
    for (BuildPreset p : kBuildPresetOrder) {
        const std::string id = wide_to_utf8(build_preset_id(p));
        CHECK(parse_build_preset(id) == p);
        CHECK(!build_preset_label(p).empty());
    }
    CHECK(kBuildPresetOrder[0] == BuildPreset::GenericX86_64V3Release);   // default recommendation first
    // defaults and older ids
    CHECK(parse_build_preset("") == BuildPreset::GenericX86_64V3Release);
    CHECK(parse_build_preset("nonsense") == BuildPreset::GenericX86_64V3Release);
    CHECK(parse_build_preset("zen5-b70-release") == BuildPreset::Zen5B70Release);
    CHECK(parse_build_preset("ZEN5-B70-WITH-TESTS") == BuildPreset::Zen5B70WithTests);
    CHECK(parse_build_preset("with-tests") == BuildPreset::Zen5B70WithTests);
    CHECK(parse_build_preset("full") == BuildPreset::Zen5B70WithTests);
    CHECK(parse_build_preset("cpu-only") == BuildPreset::CpuOnlyTools);
    CHECK(parse_build_preset("tools") == BuildPreset::CpuOnlyTools);

    // command lines
    EnvironmentStatus st;
    st.root_dir = L"C:\\src";
    st.source_dir = L"C:\\src";
    st.has_cmake = true;
    st.cmake_exe = L"C:\\cmake\\cmake.exe";
    st.has_ninja = true;
    st.ninja_exe = L"C:\\tools\\ninja.exe";
    const std::wstring g_rel = build_offline_compile_cmdline(st, BuildPreset::GenericX86_64V3Release);
    CHECK(g_rel.find(L"-DARCHI_CPU_TARGET=generic-x86_64-v3") != std::wstring::npos);
    CHECK(g_rel.find(L"zen5-b70-native") == std::wstring::npos);
    CHECK(g_rel.find(L"-DARCHI_BUILD_TESTS=OFF") != std::wstring::npos);
    CHECK(g_rel.find(L"--target architec architec-q4 architec-vision architec-launcher") != std::wstring::npos);
    const std::wstring g_tst = build_offline_compile_cmdline(st, BuildPreset::GenericX86_64V3WithTests);
    CHECK(g_tst.find(L"-DARCHI_CPU_TARGET=generic-x86_64-v3") != std::wstring::npos);
    CHECK(g_tst.find(L"-DARCHI_BUILD_TESTS=ON") != std::wstring::npos);
    CHECK(g_tst.find(L"--target") == std::wstring::npos);
    const std::wstring z_rel = build_offline_compile_cmdline(st, BuildPreset::Zen5B70Release);
    CHECK(z_rel.find(L"-DARCHI_CPU_TARGET=zen5-b70-native") != std::wstring::npos);
    CHECK(z_rel.find(L"-DARCHI_BUILD_TESTS=OFF") != std::wstring::npos);
    const std::wstring z_tst = build_offline_compile_cmdline(st, BuildPreset::Zen5B70WithTests);
    CHECK(z_tst.find(L"-DARCHI_CPU_TARGET=zen5-b70-native") != std::wstring::npos);
    CHECK(z_tst.find(L"-DARCHI_BUILD_TESTS=ON") != std::wstring::npos);
    const std::wstring c_only = build_offline_compile_cmdline(st, BuildPreset::CpuOnlyTools);
    CHECK(c_only.find(L"-DARCHI_CPU_TARGET=generic-x86_64-v3") != std::wstring::npos);
    CHECK(c_only.find(L"--target architec-vision architec-launcher") != std::wstring::npos);
    CHECK(c_only.find(L"--target architec architec-vision") == std::wstring::npos);

    // CPU class labels
    CHECK(classify_cpu_isa(false, false, false) == "pre-AVX2");
    CHECK(classify_cpu_isa(false, true, true) == "pre-AVX2");
    CHECK(classify_cpu_isa(true, false, false) == "AVX2 (x86-64-v3)");
    CHECK(classify_cpu_isa(true, true, false) == "AVX2+AVX-VNNI");
    CHECK(classify_cpu_isa(true, true, true) == "AVX-512");
    CHECK(classify_cpu_isa(true, false, true) == "AVX-512");
    const std::string isa = detect_cpu_isa();
    std::printf("  host cpu_isa = %s\n", isa.c_str());
    CHECK(isa == "AVX-512" || isa == "AVX2+AVX-VNNI" || isa == "AVX2 (x86-64-v3)" || isa == "pre-AVX2");
    const EnvironmentStatus det = detect_environment(fs::temp_directory_path(), nullptr, false);
    CHECK(det.cpu_isa == isa);
}

// ---- v1.4.0: ArcHitecture-L memory profile / RAM diagnostics / Gyro-M ----
void test_v14_ram_diagnostics_and_memory_profile() {
    const RamStatus r64{64ull * kGiB, 96ull * kGiB, 40ull * kGiB};
    const RamStatus r32{32ull * kGiB, 64ull * kGiB, 20ull * kGiB};
    const RamStatus r32_low_commit{32ull * kGiB, 48ull * kGiB, 20ull * kGiB};
    const RamStatus r40{40ull * kGiB, 72ull * kGiB, 20ull * kGiB};
    const RamStatus r_unknown{};

    const RamDiagnosis d64 = classify_ram(r64);
    CHECK(d64.valid);
    CHECK(std::fabs(d64.phys_gib - 64.0) < 1e-9);
    CHECK(std::fabs(d64.commit_gib - 96.0) < 1e-9);
    CHECK(d64.recommended == MemoryProfile::Standard);
    CHECK(!d64.commit_warning && d64.warning_ja.empty());
    CHECK(d64.recommended_label_ja == "ArcHitecture 標準 (64 GB+)");

    const RamDiagnosis d32 = classify_ram(r32);
    CHECK(d32.recommended == MemoryProfile::LowRam);
    CHECK(!d32.commit_warning);
    CHECK(d32.recommended_label_ja == "ArcHitecture-L 省 DRAM (32 GB)");
    CHECK(d32.summary_ja.find("32.0 GiB") != std::string::npos);
    CHECK(classify_ram(r40).recommended == MemoryProfile::LowRam);                              // boundary: <= 40 GiB
    CHECK(classify_ram({41ull * kGiB, 80ull * kGiB, 0}).recommended == MemoryProfile::Standard);  // just above

    const RamDiagnosis dw = classify_ram(r32_low_commit);
    CHECK(dw.commit_warning);
    CHECK(dw.warning_ja.find("56 GiB") != std::string::npos);
    CHECK(dw.warning_ja.find("32 GB") != std::string::npos);
    CHECK(!classify_ram({64ull * kGiB, 56ull * kGiB, 0}).commit_warning);   // exactly 56 GiB: no warning
    CHECK(classify_ram({64ull * kGiB, 56ull * kGiB - 1, 0}).commit_warning);

    const RamDiagnosis du = classify_ram(r_unknown);
    CHECK(!du.valid && !du.commit_warning && du.recommended == MemoryProfile::Standard);

    // Parse / id round trip; unknown strings fall back to Auto
    CHECK(parse_memory_profile("auto") == MemoryProfile::Auto);
    CHECK(parse_memory_profile("") == MemoryProfile::Auto);
    CHECK(parse_memory_profile("garbage") == MemoryProfile::Auto);
    CHECK(parse_memory_profile("Standard") == MemoryProfile::Standard);
    CHECK(parse_memory_profile("low-ram") == MemoryProfile::LowRam);
    CHECK(parse_memory_profile("LOW_RAM") == MemoryProfile::LowRam);
    for (MemoryProfile p : {MemoryProfile::Auto, MemoryProfile::Standard, MemoryProfile::LowRam}) {
        CHECK(parse_memory_profile(memory_profile_id(p)) == p);
    }

    // Resolution
    CHECK(resolve_memory_profile(MemoryProfile::Auto, r64) == MemoryProfile::Standard);
    CHECK(resolve_memory_profile(MemoryProfile::Auto, r32) == MemoryProfile::LowRam);
    CHECK(resolve_memory_profile(MemoryProfile::Standard, r32) == MemoryProfile::Standard);
    CHECK(resolve_memory_profile(MemoryProfile::LowRam, r64) == MemoryProfile::LowRam);

    // Environment generation
    std::map<std::wstring, std::wstring> env;
    apply_memory_profile_env(env, MemoryProfile::Auto, r64);
    CHECK(env.empty());  // 64 GB + Auto => identical to v1.3.0 (no new env var)
    apply_memory_profile_env(env, MemoryProfile::Auto, r32);
    CHECK(env[L"ARCHI_LOW_RAM_PROFILE"] == L"1");
    env.clear();
    apply_memory_profile_env(env, MemoryProfile::LowRam, r64);
    CHECK(env[L"ARCHI_LOW_RAM_PROFILE"] == L"1");
    env.clear();
    apply_memory_profile_env(env, MemoryProfile::Standard, r32);
    CHECK(env[L"ARCHI_LOW_RAM_PROFILE"] == L"0");

    // Serve defaults: force (GUI switch) vs non-force (headless/auto)
    LauncherConfig cfg;
    std::string err;
    CHECK(load_config_from_json_string(R"({"args":["--pack","p","--max-context","262144"]})", cfg, &err));
    std::vector<std::string> notes;
    apply_low_ram_serve_defaults(cfg, false, &notes);
    CHECK(cfg.max_context == 131072);
    CHECK(get_arg_flag(*cfg.raw_json.find("args"), "--conversation-cache-mib") == "512");
    CHECK(notes.size() == 2);
    JsonValue out = apply_config_to_json(cfg);
    CHECK(get_arg_flag(*out.find("args"), "--max-context") == "131072");
    CHECK(get_arg_flag(*out.find("args"), "--conversation-cache-mib") == "512");
    CHECK(get_arg_flag(*out.find("args"), "--pack") == "p");

    cfg.max_context = 65536;
    set_arg_flag(*cfg.raw_json.find_mut("args"), "--conversation-cache-mib", "1024");
    apply_low_ram_serve_defaults(cfg, false);  // user choices survive
    CHECK(cfg.max_context == 65536);
    CHECK(get_arg_flag(*cfg.raw_json.find("args"), "--conversation-cache-mib") == "1024");
    apply_low_ram_serve_defaults(cfg, true);   // explicit profile switch resets
    CHECK(cfg.max_context == 131072);
    CHECK(get_arg_flag(*cfg.raw_json.find("args"), "--conversation-cache-mib") == "512");

    // Config without any args array
    LauncherConfig bare;
    apply_low_ram_serve_defaults(bare, true);
    CHECK(bare.raw_json.find("args") != nullptr);
    CHECK(get_arg_flag(*bare.raw_json.find("args"), "--conversation-cache-mib") == "512");

    // Prefs persistence: default Auto, round trip, legacy prefs file without the key stays Auto
    std::error_code ec;
    fs::path tmp = fs::temp_directory_path(ec) / L"archi_launcher_test_v14_prefs";
    fs::remove_all(tmp, ec);
    LauncherPrefs prefs;
    CHECK(prefs.memory_profile == MemoryProfile::Auto);
    fs::create_directories(tmp / L"config", ec);
    std::ofstream(tmp / L"config" / L"launcher-prefs.json") << R"({"models_root":"models"})";
    CHECK(load_launcher_prefs(tmp, prefs));
    CHECK(prefs.memory_profile == MemoryProfile::Auto);
    prefs.memory_profile = MemoryProfile::LowRam;
    CHECK(save_launcher_prefs(tmp, prefs));
    LauncherPrefs back;
    CHECK(load_launcher_prefs(tmp, back));
    CHECK(back.memory_profile == MemoryProfile::LowRam && back.models_root == "models");
    fs::remove_all(tmp, ec);

    // Live query sanity (real Win32 GlobalMemoryStatusEx) + environment snapshot
    const RamStatus live = query_ram_status();
    CHECK(live.total_phys > 0 && live.total_page_file >= live.total_phys / 2);
    const EnvironmentStatus det = detect_environment(fs::temp_directory_path(), nullptr, false);
    CHECK(det.ram.total_phys > 0);
}

void test_v14_gyro_m_single_gguf_sync() {
    std::error_code ec;
    fs::path tmp = fs::temp_directory_path(ec) / L"archi_launcher_test_v14_gyro";
    fs::remove_all(tmp, ec);
    fs::path packs = tmp / L"data" / L"packs";
    fs::path models = tmp / L"models";
    fs::create_directories(packs / L"gyro_m" / L"tokenizer", ec);
    fs::create_directories(packs / L"mystery_v5", ec);
    fs::create_directories(packs / L"plain_pack", ec);
    fs::create_directories(models / L"Qwen3.8-Flash-Next-Gyro-M", ec);
    fs::create_directories(models / L"UD-IQ4_XS", ec);

    for (const wchar_t* n : {L"gyro_m", L"mystery_v5", L"plain_pack"}) {
        std::ofstream(packs / n / L"dense.bin") << "D";
        std::ofstream(packs / n / L"experts.bin") << "E";
    }
    std::ofstream(packs / L"gyro_m" / L"native_experts.txt") << "native_experts v5\n";
    std::ofstream(packs / L"gyro_m" / L"hadamard.txt") << "hadamard\n";
    std::ofstream(packs / L"mystery_v5" / L"native_experts.txt") << "# native_experts.txt v5\n";
    std::ofstream(packs / L"mystery_v5" / L"hadamard.txt") << "h\n";
    std::ofstream(packs / L"plain_pack" / L"native_experts.txt") << "v5\n";  // no hadamard.txt => not Gyro-M

    const fs::path gyro_gguf = models / L"Qwen3.8-Flash-Next-Gyro-M" / L"Qwen3.8-Flash-Next-Gyro-M-TQ2_0.gguf";
    std::ofstream(gyro_gguf) << "G";
    for (int i = 1; i <= 4; ++i) {
        std::ofstream(models / L"UD-IQ4_XS" / (L"Model-UD-IQ4_XS-0000" + std::to_wstring(i) + L"-of-00004.gguf")) << "G";
    }

    // Detection
    const GyroMPackInfo gi = detect_gyro_m_pack(packs / L"gyro_m");
    CHECK(gi.is_gyro_m && gi.name_match && gi.has_v5 && gi.has_hadamard);
    const GyroMPackInfo mi = detect_gyro_m_pack(packs / L"mystery_v5");
    CHECK(mi.is_gyro_m && !mi.name_match && mi.has_v5 && mi.has_hadamard);
    CHECK(!detect_gyro_m_pack(packs / L"plain_pack").is_gyro_m);
    CHECK(name_is_gyro_m("Qwen3.8-Flash-Next-Gyro-M-TQ2_0.gguf") && name_is_gyro_m("GYRO_M") && !name_is_gyro_m("iq3_s"));

    // Sync: single .gguf -> BOTH --native and --ple-gguf, model_name + expert-cache auto
    LauncherConfig cfg;
    cfg.cwd = wide_to_utf8(tmp.wstring());
    cfg.pack_dir = wide_to_utf8((packs / L"gyro_m").wstring());
    cfg.expert_cache = "1024";
    cfg.ple_gguf = "stale-ple.gguf";
    std::vector<std::string> notes;
    CHECK(sync_pack_companions(cfg, tmp, &notes));
    CHECK(fs::path(utf8_to_wide(cfg.native_gguf)).filename() == gyro_gguf.filename());
    CHECK(cfg.ple_gguf == cfg.native_gguf);
    CHECK(cfg.model_name == "architec-gyro-m");
    CHECK(cfg.expert_cache == "auto");
    CHECK(cfg.tokenizer_dir.find("gyro_m") != std::string::npos);
    JsonValue out = apply_config_to_json(cfg);
    CHECK(get_arg_flag(*out.find("args"), "--native") == get_arg_flag(*out.find("args"), "--ple-gguf"));
    CHECK(get_arg_flag(*out.find("args"), "--expert-cache") == "auto");

    // Custom model_name is protected; re-sync is idempotent
    cfg.model_name = "my-alias";
    CHECK(!sync_pack_companions(cfg, tmp));
    CHECK(cfg.model_name == "my-alias");

    // Wave 6.6: Gyro-M is eligible for the 2560d [4..44] simple preset; still fails closed when no GGUF is placed
    const VerifiedCvecPreset pr = detect_verified_cvec_preset(cfg, tmp);
    CHECK(pr.eligible && pr.kind == VerifiedModelKind::VerifiedGyroMNormal && !pr.has_default_gguf);
    CHECK(pr.expected_dim == 2560 && pr.layer_start == 4 && pr.layer_end == 44);
    LauncherConfig eff;
    LauncherConfig simple = cfg;
    simple.cvec_enabled = true;
    simple.cvec_use_preset = true;
    simple.cvec_path.clear();
    std::string err;
    CHECK(!resolve_effective_cvec_config(simple, pr, eff, &err));

    // Unnamed pack recognised by v5 + hadamard.txt
    LauncherConfig cfg2;
    cfg2.cwd = cfg.cwd;
    cfg2.pack_dir = wide_to_utf8((packs / L"mystery_v5").wstring());
    CHECK(sync_pack_companions(cfg2, tmp));
    CHECK(cfg2.ple_gguf == cfg2.native_gguf && !cfg2.native_gguf.empty());

    // Non-Gyro pack (plain_pack) never gets the single-file treatment
    LauncherConfig cfg3;
    cfg3.cwd = cfg.cwd;
    cfg3.pack_dir = wide_to_utf8((packs / L"plain_pack").wstring());
    sync_pack_companions(cfg3, tmp);
    CHECK(cfg3.native_gguf.empty() && cfg3.ple_gguf.empty());

    // Regression: 4-shard UD-IQ4_XS keeps last-shard PLE sync, model name, and cvec eligibility
    fs::create_directories(packs / L"ud_iq4_xs", ec);
    std::ofstream(packs / L"ud_iq4_xs" / L"dense.bin") << "D";
    std::ofstream(packs / L"ud_iq4_xs" / L"experts.bin") << "E";
    std::ofstream(packs / L"ud_iq4_xs" / L"experts.bin.src.json")
        << R"({"shards":[{"name":"Model-UD-IQ4_XS-00001-of-00004.gguf"},{"name":"Model-UD-IQ4_XS-00002-of-00004.gguf"},{"name":"Model-UD-IQ4_XS-00003-of-00004.gguf"},{"name":"Model-UD-IQ4_XS-00004-of-00004.gguf"}]})";
    LauncherConfig ud;
    ud.cwd = cfg.cwd;
    ud.pack_dir = wide_to_utf8((packs / L"ud_iq4_xs").wstring());
    CHECK(sync_pack_companions(ud, tmp));
    CHECK(ud.native_gguf.find("00001-of-00004") != std::string::npos);
    CHECK(ud.ple_gguf.find("00004-of-00004") != std::string::npos);
    CHECK(ud.model_name == "architec-ud-iq4-xs");
    CHECK(detect_verified_cvec_preset(ud, tmp).kind == VerifiedModelKind::VerifiedUDIQ4XSNormal);

    fs::remove_all(tmp, ec);
}

// ---- v1.1.0: Model selection refresh (exclude abl, Quant (Author) display, <AppRoot>/models/packs canonical layout) ----
void test_v110_model_selection_and_canonical_dirs() {
    std::error_code ec;
    fs::path tmp = fs::temp_directory_path(ec) / L"archi_launcher_test_v110_models";
    fs::remove_all(tmp, ec);

    fs::path models = tmp / L"models";
    fs::path packs = models / L"packs";
    auto make_pack = [&](const std::wstring& name, const std::string& src_json = "") {
        fs::path d = packs / name;
        fs::create_directories(d / L"tokenizer", ec);
        std::ofstream(d / L"dense.bin") << "D";
        std::ofstream(d / L"experts.bin") << "E";
        if (!src_json.empty()) {
            std::ofstream(d / L"experts.bin.src.json") << src_json;
        }
        return d;
    };

    // Standard packs (canonical + legacy) + unregistered + abl variants (to be excluded)
    fs::path p_ud = make_pack(
        L"ud_iq4_xs",
        R"({"shards":[{"name":"Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf"},{"name":"Qwen3.8-Flash-Next-UD-IQ4_XS-00004-of-00004.gguf"}]})");
    fs::path p_iq3 = make_pack(
        L"gsq_rco_iq3_s",
        R"({"shards":[{"name":"Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"},{"name":"Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf"}]})");
    fs::path p_gyro_canon = make_pack(L"gyro_m_tq2_0");
    std::ofstream(p_gyro_canon / L"native_experts.txt") << "native_experts v5\n";
    std::ofstream(p_gyro_canon / L"hadamard.txt") << "hadamard\n";
    fs::path p_gyro_old = make_pack(L"gyro_m");
    std::ofstream(p_gyro_old / L"native_experts.txt") << "native_experts v5\n";
    std::ofstream(p_gyro_old / L"hadamard.txt") << "hadamard\n";
    fs::path p_iq3_old = make_pack(
        L"iq3_s43",
        R"({"shards":[{"name":"Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"},{"name":"Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf"}]})");
    fs::path p_custom = make_pack(L"custom_local_q4");
    fs::path p_xxs = make_pack(L"gsq_rco_iq3_xxs");

    // Excluded abl variants: folder name abl, hyphen abl, and neutral folder name with abliterated shard
    fs::path p_abl1 = make_pack(L"iq3_s_abl");
    fs::path p_abl2 = make_pack(L"ud_iq4_xs-abl");
    fs::path p_abl3 = make_pack(
        L"neutral_dir",
        R"({"shards":[{"name":"Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf"}]})");

    // GGUF files placed under <AppRoot>/models/<ModelDir>/
    fs::create_directories(models / L"UD-IQ4_XS", ec);
    fs::create_directories(models / L"GSQ-RCO-IQ3_S", ec);
    fs::create_directories(models / L"Gyro-M", ec);
    std::ofstream(models / L"UD-IQ4_XS" / L"Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf") << "G";
    std::ofstream(models / L"UD-IQ4_XS" / L"Qwen3.8-Flash-Next-UD-IQ4_XS-00004-of-00004.gguf") << "G";
    std::ofstream(models / L"GSQ-RCO-IQ3_S" / L"Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf") << "G";
    std::ofstream(models / L"GSQ-RCO-IQ3_S" / L"Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf") << "G";
    std::ofstream(models / L"Gyro-M" / L"Qwen3.8-Flash-Next-Gyro-M-TQ2_0.gguf") << "G";

    // 1) Classification & fallback display names
    CHECK(classify_model_pack(p_ud).display_name == "UD-IQ4_XS（unsloth）");
    CHECK(classify_model_pack(p_iq3).display_name == "GSQ-RCO-IQ3_S（ISTA-DASLab）");
    CHECK(classify_model_pack(p_gyro_canon).display_name == "Gyro-M-TQ2_0（agentionai）");
    CHECK(classify_model_pack(p_custom).kind == ModelPackKind::Unknown);
    CHECK(classify_model_pack(p_custom).display_name == "custom_local_q4");
    CHECK(classify_model_pack(p_xxs).kind == ModelPackKind::Unknown);
    CHECK(classify_model_pack(p_xxs).display_name == "gsq_rco_iq3_xxs");
    CHECK(is_abliterated_pack_dir(p_abl1));
    CHECK(is_abliterated_pack_dir(p_abl2));
    CHECK(is_abliterated_pack_dir(p_abl3));
    CHECK(!is_abliterated_pack_dir(p_ud));
    CHECK(!is_abliterated_pack_dir(p_iq3));
    CHECK(!is_abliterated_pack_dir(p_gyro_canon));

    // 2) Discovery excludes all 3 abl packs and orders canonical standard packs first
    LauncherConfig cfg;
    cfg.cwd = wide_to_utf8(tmp.wstring());
    const auto disc = discover_model_packs(cfg, tmp, models);
    CHECK(disc.size() == 7);
    for (const auto& d : disc) {
        CHECK(!is_abliterated_pack_dir(d));
    }
    if (disc.size() == 7) {
        CHECK(disc[0].filename() == L"ud_iq4_xs");
        CHECK(disc[1].filename() == L"gsq_rco_iq3_s");
        CHECK(disc[2].filename() == L"iq3_s43");
        CHECK(disc[3].filename() == L"gyro_m_tq2_0");
        CHECK(disc[4].filename() == L"gyro_m");
        CHECK(disc[5].filename() == L"custom_local_q4");
        CHECK(disc[6].filename() == L"gsq_rco_iq3_xxs");
    }

    // 3) Combo labels: pure "Quant (Author)" when unique, "[folder]" only when duplicates exist
    const auto unique_labels = build_pack_combo_labels({p_ud, p_iq3, p_gyro_canon, p_custom});
    CHECK(unique_labels.size() == 4);
    if (unique_labels.size() == 4) {
        CHECK(unique_labels[0] == "UD-IQ4_XS（unsloth）");
        CHECK(unique_labels[1] == "GSQ-RCO-IQ3_S（ISTA-DASLab）");
        CHECK(unique_labels[2] == "Gyro-M-TQ2_0（agentionai）");
        CHECK(unique_labels[3] == "custom_local_q4");
    }
    const auto dup_labels = build_pack_combo_labels(disc);
    CHECK(dup_labels.size() == 7);
    if (dup_labels.size() == 7) {
        CHECK(dup_labels[0] == "UD-IQ4_XS（unsloth）");
        CHECK(dup_labels[1] == "GSQ-RCO-IQ3_S（ISTA-DASLab） [gsq_rco_iq3_s]");
        CHECK(dup_labels[2] == "GSQ-RCO-IQ3_S（ISTA-DASLab） [iq3_s43]");
        CHECK(dup_labels[3] == "Gyro-M-TQ2_0（agentionai） [gyro_m_tq2_0]");
        CHECK(dup_labels[4] == "Gyro-M-TQ2_0（agentionai） [gyro_m]");
        CHECK(dup_labels[5] == "custom_local_q4");
        CHECK(dup_labels[6] == "gsq_rco_iq3_xxs");
    }

    // 4) sync_pack_companions() works for canonical <AppRoot>/models/packs/* AND legacy iq3_s43
    for (const auto& [pack_path, exp_model, exp_nat_sub, exp_ple_sub] :
         std::vector<std::tuple<fs::path, std::string, std::string, std::string>>{
             {p_ud, "architec-ud-iq4-xs", "UD-IQ4_XS-00001-of-00004.gguf", "UD-IQ4_XS-00004-of-00004.gguf"},
             {p_iq3, "architec-iq3-s", "GSQ-RCO-IQ3_S-00001-of-00002.gguf", "GSQ-RCO-IQ3_S-00002-of-00002.gguf"},
             {p_iq3_old, "architec-iq3-s", "GSQ-RCO-IQ3_S-00001-of-00002.gguf", "GSQ-RCO-IQ3_S-00002-of-00002.gguf"},
             {p_gyro_canon, "architec-gyro-m", "Gyro-M-TQ2_0.gguf", "Gyro-M-TQ2_0.gguf"},
         }) {
        LauncherConfig c;
        c.cwd = wide_to_utf8(tmp.wstring());
        c.pack_dir = wide_to_utf8(pack_path.wstring());
        c.expert_cache = "8811";
        std::vector<std::string> notes;
        CHECK(sync_pack_companions(c, tmp, &notes, models));
        CHECK(c.tokenizer_dir.find(wide_to_utf8(pack_path.filename().wstring())) != std::string::npos);
        CHECK(c.native_gguf.find(exp_nat_sub) != std::string::npos);
        CHECK(c.ple_gguf.find(exp_ple_sub) != std::string::npos);
        CHECK(c.model_name == exp_model);
        if (exp_model == "architec-ud-iq4-xs" || exp_model == "architec-gyro-m") {
            CHECK(c.expert_cache == "auto");
        }
    }

    // 5) Manual legacy config pointing at an abl pack loads & validates safely without appearing in UI choices
    LauncherConfig abl_cfg;
    std::string err;
    const std::string abl_json =
        "{\"exe\":\"build/architec.exe\",\"host\":\"127.0.0.1\",\"port\":8080,\"args\":[\"--pack\",\"" +
        [&]() {
            std::string s = wide_to_utf8(p_abl1.wstring());
            std::string out;
            for (char ch : s) {
                if (ch == '\\') out += "\\\\";
                else out += ch;
            }
            return out;
        }() +
        "\",\"--max-context\",\"262144\"]}";
    CHECK(load_config_from_json_string(abl_json, abl_cfg, &err));
    CHECK(validate_launcher_config(abl_cfg).empty());
    fs::create_directories(tmp / L"build", ec);
    fs::create_directories(tmp / L"config", ec);
    fs::create_directories(tmp / L".venv" / L"Scripts", ec);
    fs::create_directories(tmp / L"own" / L"serve", ec);
    std::ofstream(tmp / L"build" / L"architec.exe") << "MZ";
    std::ofstream(tmp / L".venv" / L"Scripts" / L"python.exe") << "MZ";
    std::ofstream(tmp / L"own" / L"serve" / L"server.py") << "# ok\n";
    std::ofstream(tmp / L"config" / L"manual-abl.json") << abl_json;
    abl_cfg.config_path = wide_to_utf8((tmp / L"config" / L"manual-abl.json").wstring());
    const EnvironmentStatus st_abl = detect_environment(tmp, &abl_cfg, false);
    CHECK(st_abl.has_model_pack);
    CHECK(st_abl.ready_to_launch());
    CHECK(is_abliterated_pack_dir(st_abl.model_pack_path));
    const auto disc_from_abl = discover_model_packs(abl_cfg, tmp, models);
    for (const auto& d : disc_from_abl) {
        CHECK(!is_abliterated_pack_dir(d));
    }

    fs::remove_all(tmp, ec);
}

// ---- v1.1.1: discover_config_profiles() prod-architec-v* semantic/numeric priority ----
void test_v111_discover_config_profile_priority() {
    std::error_code ec;
    fs::path tmp = fs::temp_directory_path(ec) / L"archi_launcher_test_v111_profiles";
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp / L"config", ec);

    // 1) Core contract: user > v111 > m33a > v110 > m30a > m92c > prod-architec.json
    const std::vector<std::wstring> core_files = {
        L"prod-architec.json",
        L"prod-architec-m92c.json",
        L"prod-architec-m30a.json",
        L"prod-architec-v110.json",
        L"prod-architec-m33a.json",
        L"prod-architec-v111.json",
        L"architec-user.json",
    };
    for (const auto& f : core_files) {
        std::ofstream(tmp / L"config" / f) << "{}";
    }
    auto profs = discover_config_profiles(tmp);
    CHECK(profs.size() == 7);
    if (profs.size() == 7) {
        CHECK(profs[0].filename() == L"architec-user.json");
        CHECK(profs[1].filename() == L"prod-architec-v111.json");
        CHECK(profs[2].filename() == L"prod-architec-m33a.json");
        CHECK(profs[3].filename() == L"prod-architec-v110.json");
        CHECK(profs[4].filename() == L"prod-architec-m30a.json");
        CHECK(profs[5].filename() == L"prod-architec-m92c.json");
        CHECK(profs[6].filename() == L"prod-architec.json");
    }

    // 2) Without architec-user.json and without v111: m33a still outranks legacy v110 (zero regression on AD-462)
    fs::remove(tmp / L"config" / L"architec-user.json", ec);
    fs::remove(tmp / L"config" / L"prod-architec-v111.json", ec);
    profs = discover_config_profiles(tmp);
    CHECK(profs.size() == 5);
    if (profs.size() == 5) {
        CHECK(profs[0].filename() == L"prod-architec-m33a.json");
        CHECK(profs[1].filename() == L"prod-architec-v110.json");
        CHECK(profs[2].filename() == L"prod-architec-m30a.json");
        CHECK(profs[3].filename() == L"prod-architec-m92c.json");
        CHECK(profs[4].filename() == L"prod-architec.json");
    }

    // 3) Semantic & numeric descending order across v200 / v1.10.0 / v1.2.0 / v112 / v111 / m33a / v110 / v100 / m30a
    for (const wchar_t* f : {L"prod-architec-v111.json", L"prod-architec-v112.json", L"prod-architec-v1.2.0.json",
                             L"prod-architec-v1.10.0.json", L"prod-architec-v200.json", L"prod-architec-v100.json",
                             L"architec.json", L"architec.example.json"}) {
        std::ofstream(tmp / L"config" / f) << "{}";
    }
    profs = discover_config_profiles(tmp);
    CHECK(profs.size() == 13);
    if (profs.size() == 13) {
        CHECK(profs[0].filename() == L"prod-architec-v200.json");
        CHECK(profs[1].filename() == L"prod-architec-v1.10.0.json");
        CHECK(profs[2].filename() == L"prod-architec-v1.2.0.json");
        CHECK(profs[3].filename() == L"prod-architec-v112.json");
        CHECK(profs[4].filename() == L"prod-architec-v111.json");
        CHECK(profs[5].filename() == L"prod-architec-m33a.json");
        CHECK(profs[6].filename() == L"prod-architec-v110.json");
        CHECK(profs[7].filename() == L"prod-architec-v100.json");
        CHECK(profs[8].filename() == L"prod-architec-m30a.json");
        CHECK(profs[9].filename() == L"prod-architec-m92c.json");
        CHECK(profs[10].filename() == L"prod-architec.json");
        CHECK(profs[11].filename() == L"architec.json");
        CHECK(profs[12].filename() == L"architec.example.json");
    }

    fs::remove_all(tmp, ec);
}

// ---------------------------------------------------------------- Wave 2-C2: conversations
void test_c2_conversation_id_and_json() {
    CHECK(is_valid_conversation_id("session-1"));
    CHECK(is_valid_conversation_id("A.b_c-9"));
    CHECK(is_valid_conversation_id("a"));
    CHECK(is_valid_conversation_id(std::string(128, 'x')));
    CHECK(!is_valid_conversation_id(""));
    CHECK(!is_valid_conversation_id("."));
    CHECK(!is_valid_conversation_id(".."));
    CHECK(is_valid_conversation_id("..."));  // same contract as own/serve/conversations.py (only "." and ".." rejected)
    CHECK(!is_valid_conversation_id("a/b"));
    CHECK(!is_valid_conversation_id("a\\b"));
    CHECK(!is_valid_conversation_id("../x"));
    CHECK(!is_valid_conversation_id("sp ace"));
    CHECK(!is_valid_conversation_id("日本語"));
    CHECK(!is_valid_conversation_id(std::string(129, 'x')));

    // normal 2 items (no "dir" key)
    const std::string ok_body = R"({"enabled": true, "count": 2, "total_bytes": 3145728, "total_mib": 3.0,
      "items": [
        {"id": "chat-b", "kind": "dir", "files": 3, "bytes": 2097152, "mib": 2.0, "mtime": 1760000000.5, "compressed": true},
        {"id": "chat-a", "kind": "file", "files": 1, "bytes": 1048576, "mib": 1.0, "mtime": 1750000000.0, "compressed": false}
      ]})";
    ConversationListSnapshot snap;
    snap.http_status = 200;
    CHECK(parse_conversations_json(ok_body, snap));
    CHECK(snap.ok && snap.enabled && snap.count == 2 && snap.total_bytes == 3145728);
    CHECK(std::fabs(snap.total_mib - 3.0) < 1e-9);
    CHECK(snap.http_status == 200);
    CHECK(snap.items.size() == 2);
    if (snap.items.size() == 2) {
        CHECK(snap.items[0].id == "chat-b" && snap.items[0].kind == "dir" && snap.items[0].files == 3);
        CHECK(snap.items[0].bytes == 2097152 && std::fabs(snap.items[0].mib - 2.0) < 1e-9);
        CHECK(std::fabs(snap.items[0].mtime - 1760000000.5) < 1e-3 && snap.items[0].compressed);
        CHECK(snap.items[1].id == "chat-a" && !snap.items[1].compressed);
    }

    // with an extra "dir" key + an entry lacking "mib" / garbage entries are skipped
    ConversationListSnapshot s2;
    CHECK(parse_conversations_json(
        R"({"enabled": true, "dir": "C:\\data\\conversations", "count": 1, "total_bytes": 1048576, "total_mib": 1.0,
            "items": [42, {"kind": "x"}, {"id": "only", "bytes": 1048576}]})", s2));
    CHECK(s2.items.size() == 1 && s2.items[0].id == "only" && std::fabs(s2.items[0].mib - 1.0) < 1e-9);

    // disabled
    ConversationListSnapshot s3;
    CHECK(parse_conversations_json(R"({"enabled": false, "count": 0, "total_bytes": 0, "total_mib": 0.0, "items": []})", s3));
    CHECK(s3.ok && !s3.enabled && s3.count == 0 && s3.items.empty());

    // invalid
    ConversationListSnapshot s4;
    s4.http_status = 200;
    CHECK(!parse_conversations_json("not json", s4));
    CHECK(!s4.ok && !s4.error.empty() && s4.items.empty() && s4.http_status == 200);
    CHECK(!parse_conversations_json("[1,2,3]", s4));
    CHECK(!parse_conversations_json("", s4));

    // row formatting
    ConversationItem it;
    it.id = "chat-b";
    it.kind = "dir";
    it.files = 3;
    it.mib = 2.0;
    it.compressed = true;
    const std::string row = format_conversation_list_row(it);
    CHECK(row.find("chat-b") == 0);
    CHECK(row.find("dir") != std::string::npos && row.find("2.00 MiB") != std::string::npos);
    CHECK(row.find("3 files") != std::string::npos && row.find("ACZ1") != std::string::npos);
    it.compressed = false;
    it.mib = 0.126;
    const std::string row2 = format_conversation_list_row(it);
    CHECK(row2.find("ACZ1") == std::string::npos && row2.find("0.13 MiB") != std::string::npos);

#ifdef _WIN32
    // Network helpers fail closed (nothing listens on port 1) and never accept invalid ids.
    ConversationListSnapshot net = fetch_conversations_local("127.0.0.1", 1, 500);
    CHECK(!net.ok && net.http_status == 0 && !net.error.empty());
    std::string err;
    int st = -1;
    CHECK(!delete_conversation_local("127.0.0.1", 1, "../evil", err, &st, 500));
    CHECK(st == 0 && !err.empty());
    CHECK(!delete_conversation_local("127.0.0.1", 1, "good-id", err, &st, 500));
    CHECK(st == 0 && !err.empty());
    std::string body;
    int code = -1;
    CHECK(!http_get_local("127.0.0.1", 1, L"/health", 500, body, &code));
    CHECK(code == 0 && body.empty());
#endif
}

// ---------------------------------------------------------------- Wave 2-C2: model onboarding
void test_c2_onboarding_catalog_and_disk() {
    const auto cat = get_model_onboarding_catalog();
    CHECK(cat.size() == 7);
    if (cat.size() == 7) {
        CHECK(cat[0].id == "auto" && cat[1].id == "ud-iq4-xs" && cat[2].id == "iq3-s");
        CHECK(cat[3].id == "gyro-m" && cat[4].id == "qwen4-35b-a3b" && cat[5].id == "qwen4-35b-a3b-iq4-xs");
        CHECK(cat[6].id == "m5-nano");
        CHECK(cat[6].ram_gib == 64 && cat[6].vram_gib == 32);
        CHECK(std::fabs(cat[6].download_gib - 55.8) < 0.1);
        CHECK(cat[6].label.find("ArcHitecture-M5") != std::string::npos);
        CHECK(cat[0].label == "自動推奨 (auto)");
        CHECK(cat[1].label.find("UD-IQ4_XS") == 0 && cat[1].label.find("87.2 GiB") != std::string::npos);
        CHECK(cat[4].label.find("Qwen4-35B-A3B") == 0 && cat[4].label.find("ArcHitecture-F") != std::string::npos);
        CHECK(cat[5].label.find("Qwen4-35B-A3B") == 0 && cat[5].label.find("ArcHitecture-Small") != std::string::npos);
        CHECK(cat[1].ram_gib == 64 && cat[3].ram_gib == 32 && cat[4].ram_gib == 32 && cat[4].vram_gib == 10);
        CHECK(cat[5].ram_gib == 32 && cat[5].vram_gib == 16);
        for (size_t i = 0; i < cat.size(); ++i) {
            CHECK(!cat[i].preview_only);
            if (i > 0) CHECK(cat[i].download_gib > 0.0 && cat[i].total_need_gib > cat[i].download_gib);
        }
        // Qwen4: UD-Q4_K_XL shard 1 24719106144 + engram-Q8_0 21760487616 + mmproj 902822144 bytes ~= 44.1 GiB
        CHECK(std::fabs(cat[4].download_gib - 44.1) < 0.1);
        CHECK(std::fabs(cat[4].total_need_gib - 67.1) < 0.1);
        CHECK(cat[4].label.find("UD-Q4_K_XL + engram-Q8_0") != std::string::npos);
        // Qwen4-Small: UD-IQ4_XS shard1 20516282464 + shard2 11520258240 + mmproj 902822144 bytes ~= 30.7 GiB
        CHECK(std::fabs(cat[5].download_gib - 30.7) < 0.1);
        CHECK(std::fabs(cat[5].total_need_gib - 49.1) < 0.1);
    }
    for (const auto& sp : cat) CHECK(is_known_onboarding_model_id(sp.id));
    CHECK(!is_known_onboarding_model_id("bogus"));

    // auto resolution mirrors tools/prepare_model.py
    CHECK(resolve_onboarding_model_id("auto", 32.0) == "gyro-m");
    CHECK(resolve_onboarding_model_id("auto", 40.0) == "gyro-m");
    CHECK(resolve_onboarding_model_id("auto", 40.5) == "ud-iq4-xs");
    CHECK(resolve_onboarding_model_id("auto", 63.9) == "ud-iq4-xs");
    CHECK(resolve_onboarding_model_id("auto", 0.0) == "ud-iq4-xs");
    CHECK(resolve_onboarding_model_id("iq3-s", 16.0) == "iq3-s");
    CHECK(resolve_onboarding_model_id("qwen4-35b-a3b", 128.0) == "qwen4-35b-a3b");
    CHECK(resolve_onboarding_model_id("evil & calc", 64.0).empty());

    // disk evaluation (ud-iq4-xs: download 88.1 / total 150.5)
    const ModelOnboardingSpec& ud = cat[1];
    DiskSpaceCheck c = evaluate_disk_space_for_model(ud.download_gib - 1.0, ud);
    CHECK(!c.ok && !c.enough_for_download && !c.enough_for_pack && !c.message.empty());
    c = evaluate_disk_space_for_model(ud.download_gib + 5.0, ud);
    CHECK(c.ok && c.enough_for_download && !c.enough_for_pack);
    c = evaluate_disk_space_for_model(ud.total_need_gib + 1.0, ud);
    CHECK(c.ok && c.enough_for_download && c.enough_for_pack);
    CHECK(std::fabs(c.required_download_gib - ud.download_gib) < 1e-9 && std::fabs(c.recommended_need_gib - ud.total_need_gib) < 1e-9);
    c = evaluate_disk_space_for_model(ud.download_gib, ud);  // boundary: exactly enough to download
    CHECK(c.enough_for_download && !c.enough_for_pack);
    c = evaluate_disk_space_for_model(ud.total_need_gib, ud);  // boundary: exactly the recommended size
    CHECK(c.enough_for_pack);

    std::error_code ec;
    const fs::path tmp = fs::temp_directory_path(ec) / L"archi_c2_disk_probe";
    fs::remove_all(tmp, ec);
    double free_gib = 0.0;
    // missing dir probes its nearest existing parent
    CHECK(query_free_disk_gib(tmp / L"data" / L"models", free_gib) && free_gib > 0.0);
    fs::create_directories(tmp, ec);
    double free2 = 0.0;
    CHECK(query_free_disk_gib(tmp, free2) && free2 > 0.0);
    fs::remove_all(tmp, ec);
}

void test_c2_prepare_model_command_and_progress() {
    std::error_code ec;
    const fs::path root = fs::temp_directory_path(ec) / L"archi c2 cmd root";  // contains spaces: must be quoted
    fs::remove_all(root, ec);
    fs::create_directories(root, ec);

    EnvironmentStatus env;
    env.python_exe = fs::path(L"C:\\Python 3\\python.exe");
    auto q = [](const std::wstring& w) { return wide_to_utf8(quote_win_arg(w)); };
    const std::string script = q((root / L"tools" / L"prepare_model.py").wstring());
    const std::string rootq = q(root.wstring());

    // env.python_exe used when there is no .venv
    std::string cmd = build_prepare_model_command(env, root, "gyro-m");
    CHECK(cmd == q(env.python_exe.wstring()) + " " + script + " --root " + rootq + " --model gyro-m");
    CHECK(cmd.find("\"C:\\Python 3\\python.exe\"") == 0);
    CHECK(cmd.find("--no-vision") == std::string::npos);

    cmd = build_prepare_model_command(env, root, "qwen4-35b-a3b", true);
    CHECK(cmd.find(" --model qwen4-35b-a3b --no-vision") != std::string::npos);
    CHECK(build_prepare_model_command(env, root, "auto").find("--model auto") != std::string::npos);

    // rejected ids
    CHECK(build_prepare_model_command(env, root, "").empty());
    CHECK(build_prepare_model_command(env, root, "bogus").empty());
    CHECK(build_prepare_model_command(env, root, "gyro-m & calc").empty());
    CHECK(build_prepare_model_command(env, root, "gyro-m\" --evil").empty());

    // .venv python has priority; fallback to bare "python" when nothing is known
    fs::create_directories(root / L".venv" / L"Scripts", ec);
    std::ofstream(root / L".venv" / L"Scripts" / L"python.exe") << "x";
    cmd = build_prepare_model_command(env, root, "iq3-s");
    CHECK(cmd.find(q((root / L".venv" / L"Scripts" / L"python.exe").wstring())) == 0);
    fs::remove_all(root / L".venv", ec);
    EnvironmentStatus empty_env;
    cmd = build_prepare_model_command(empty_env, root, "iq3-s");
    CHECK(cmd.find("python ") == 0);
    fs::remove_all(root, ec);

    // progress parser
    CHECK(parse_model_download_progress("[DL 42%] x.gguf 1.0/2.0 GiB 10.0 MB/s") == 42);
    CHECK(parse_model_download_progress("[model] [DL 7%] x.gguf") == 7);
    CHECK(parse_model_download_progress("\r[DL 0%] x") == 0);
    CHECK(parse_model_download_progress("[DL 100%] done: x.gguf") == 100);
    CHECK(parse_model_download_progress("x.gguf 1.0/2.0 GiB (100%) 3 MB/s") == 100);
    CHECK(parse_model_download_progress("x.gguf (42%)") == 42);
    CHECK(parse_model_download_progress("[DL 150%] overflow") == 100);
    CHECK(parse_model_download_progress("downloading...") == -1);
    CHECK(parse_model_download_progress("") == -1);
    CHECK(parse_model_download_progress("(abc%)") == -1);
    CHECK(parse_model_download_progress("[DL x%]") == -1);
    CHECK(parse_model_download_progress("50% done") == -1);
}

void write_synth_cvec_gguf(const fs::path& out_path,
                           const std::string& arch,
                           const std::vector<std::tuple<std::string, std::vector<uint64_t>>>& tensors) {
    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    auto wr_u32 = [&](uint32_t v) {
        uint8_t b[4] = {uint8_t(v & 0xff), uint8_t((v >> 8) & 0xff), uint8_t((v >> 16) & 0xff), uint8_t((v >> 24) & 0xff)};
        ofs.write(reinterpret_cast<const char*>(b), 4);
    };
    auto wr_u64 = [&](uint64_t v) {
        uint8_t b[8];
        for (int i = 0; i < 8; ++i) b[i] = uint8_t((v >> (i * 8)) & 0xff);
        ofs.write(reinterpret_cast<const char*>(b), 8);
    };
    auto wr_str = [&](const std::string& s) {
        wr_u64(s.size());
        ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
    };
    ofs.write("GGUF", 4);
    wr_u32(3);  // version 3
    wr_u64(tensors.size());
    wr_u64(arch.empty() ? 0 : 1);
    if (!arch.empty()) {
        wr_str("general.architecture");
        wr_u32(8);  // STRING
        wr_str(arch);
    }
    uint64_t off = 0;
    for (const auto& [name, dims] : tensors) {
        wr_str(name);
        wr_u32(static_cast<uint32_t>(dims.size()));
        for (uint64_t d : dims) wr_u64(d);
        wr_u32(0);  // F32
        wr_u64(off);
        off += 32;
    }
}

void test_v130_qwen4_pack_and_cvec_gguf_validation() {
    std::error_code ec;
    const fs::path tmp = fs::temp_directory_path() / L"archi_launcher_test_v130_q4";
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp / L"models" / L"packs" / L"qwen4_35b_a3b_ud_q4_k_xl", ec);
    fs::create_directories(tmp / L"models" / L"packs" / L"qwen4_35b_a3b_ud_iq4_xs", ec);
    fs::create_directories(tmp / L"models" / L"packs" / L"ud_iq4_xs", ec);
    fs::create_directories(tmp / L"bin", ec);
    for (const auto& d : {L"qwen4_35b_a3b_ud_q4_k_xl", L"qwen4_35b_a3b_ud_iq4_xs", L"ud_iq4_xs"}) {
        std::ofstream(tmp / L"models" / L"packs" / d / L"dense.bin") << "d";
        std::ofstream(tmp / L"models" / L"packs" / d / L"experts.bin") << "e";
    }
    std::ofstream(tmp / L"bin" / L"architec.exe") << "x";
    std::ofstream(tmp / L"bin" / L"architec-q4.exe") << "q";

    // Qwen4 packs (including legacy ud_iq4_xs naming) must classify as Qwen4_35B, NOT UDIQ4XS
    const auto mi_q4 = classify_model_pack(tmp / L"models" / L"packs" / L"qwen4_35b_a3b_ud_q4_k_xl");
    CHECK(mi_q4.kind == ModelPackKind::Qwen4_35B);
    CHECK(mi_q4.is_canonical_dir);
    CHECK(mi_q4.display_name.find("Qwen4-35B-A3B") != std::string::npos);

    const auto mi_q4_old = classify_model_pack(tmp / L"models" / L"packs" / L"qwen4_35b_a3b_ud_iq4_xs");
    CHECK(mi_q4_old.kind == ModelPackKind::Qwen4_35B);
    CHECK(mi_q4_old.is_canonical_dir && mi_q4_old.canonical_dir_name == "qwen4_35b_a3b_ud_iq4_xs");
    CHECK(mi_q4_old.display_name.find("UD-IQ4_XS") != std::string::npos);

    const auto mi_q38 = classify_model_pack(tmp / L"models" / L"packs" / L"ud_iq4_xs");
    CHECK(mi_q38.kind == ModelPackKind::UDIQ4XS);

    CHECK(infer_model_name_for_pack(tmp / L"models" / L"packs" / L"qwen4_35b_a3b_ud_q4_k_xl", "", "") == "architec-qwen4-35b-a3b");
    CHECK(infer_model_name_for_pack(tmp / L"models" / L"packs" / L"qwen4_35b_a3b_ud_iq4_xs", "", "") == "architec-qwen4-35b-a3b-small");
    CHECK(is_auto_managed_model_name("architec-qwen4-35b-a3b"));
    CHECK(is_auto_managed_model_name("qwen4-35b-a3b"));

    // Companion sync: switching to Q4 adjusts exe -> architec-q4.exe and default cvec layers -> 4..36
    LauncherConfig cfg;
    cfg.exe = "bin/architec.exe";
    cfg.pack_dir = wide_to_utf8((tmp / L"models" / L"packs" / L"qwen4_35b_a3b_ud_q4_k_xl").wstring());
    cfg.model_name = "architec-ud-iq4-xs";
    cfg.cvec_layer_start = 4;
    cfg.cvec_layer_end = 44;
    std::vector<std::string> notes;
    CHECK(sync_pack_companions(cfg, tmp, &notes, tmp / L"models"));
    CHECK(cfg.model_name == "architec-qwen4-35b-a3b");
    CHECK(cfg.cvec_layer_end == 36);
    CHECK(to_lower_ascii(cfg.exe).find("architec-q4.exe") != std::string::npos);

    // Switching back to Qwen3.8 restores architec.exe and default 4..44 layers
    cfg.pack_dir = wide_to_utf8((tmp / L"models" / L"packs" / L"ud_iq4_xs").wstring());
    CHECK(sync_pack_companions(cfg, tmp, &notes, tmp / L"models"));
    CHECK(cfg.model_name == "architec-ud-iq4-xs");
    CHECK(cfg.cvec_layer_end == 44);
    CHECK(to_lower_ascii(cfg.exe).find("architec.exe") != std::string::npos);
    CHECK(to_lower_ascii(cfg.exe).find("architec-q4.exe") == std::string::npos);

    // Wave 6.6: Verified preset for Q4 is eligible with strict 2048d [4..36] matching (has_default_gguf=false until 2048d GGUF placed)
    LauncherConfig q4_cfg;
    q4_cfg.pack_dir = wide_to_utf8((tmp / L"models" / L"packs" / L"qwen4_35b_a3b_ud_q4_k_xl").wstring());
    const auto q4_preset = detect_verified_cvec_preset(q4_cfg, tmp, tmp / L"models");
    CHECK(q4_preset.eligible && q4_preset.kind == VerifiedModelKind::VerifiedQwen4_35BNormal);
    CHECK(q4_preset.expected_dim == 2048 && q4_preset.layer_start == 4 && q4_preset.layer_end == 36 && !q4_preset.has_default_gguf);

    // Synthetic Control Vector GGUF header validation (cleaned up below)
    const fs::path cv_2048 = tmp / L"cv_2048.gguf";
    const fs::path cv_2560 = tmp / L"cv_2560.gguf";
    const fs::path cv_2d = tmp / L"cv_2d.gguf";
    const fs::path cv_badname = tmp / L"cv_badname.gguf";
    const fs::path cv_wrongarch = tmp / L"cv_wrongarch.gguf";
    write_synth_cvec_gguf(cv_2048, "controlvector", {{"direction.4", {2048}}, {"direction.36", {2048}}});
    write_synth_cvec_gguf(cv_2560, "controlvector", {{"direction.4", {2560}}, {"direction.44", {2560}}});
    write_synth_cvec_gguf(cv_2d, "controlvector", {{"direction.4", {2, 1024}}});
    write_synth_cvec_gguf(cv_badname, "controlvector", {{"direction.abc", {2048}}});
    write_synth_cvec_gguf(cv_wrongarch, "qwen3", {{"direction.4", {2048}}});

    const auto r2048 = inspect_cvec_gguf_header(cv_2048);
    CHECK(r2048.ok && r2048.dim == 2048 && r2048.n_directions == 2 && r2048.min_layer == 4 && r2048.max_layer == 36);
    CHECK(!inspect_cvec_gguf_header(cv_2d).ok);
    CHECK(!inspect_cvec_gguf_header(cv_badname).ok);
    CHECK(!inspect_cvec_gguf_header(cv_wrongarch).ok);

    // Q4 + 2048 + 4..36 -> PASS
    std::string err;
    q4_cfg.cvec_enabled = true;
    q4_cfg.cvec_path = wide_to_utf8(cv_2048.wstring());
    q4_cfg.cvec_layer_start = 4;
    q4_cfg.cvec_layer_end = 36;
    CHECK(validate_cvec_gguf_for_pack(q4_cfg, tmp, &err));

    // Q4 + 2560 -> REJECT (dimension mismatch)
    q4_cfg.cvec_path = wide_to_utf8(cv_2560.wstring());
    err.clear();
    CHECK(!validate_cvec_gguf_for_pack(q4_cfg, tmp, &err));
    CHECK(err.find("2048") != std::string::npos && err.find("2560") != std::string::npos);

    // Q4 + 2048 + 41..44 -> REJECT (layer start >= 40)
    q4_cfg.cvec_path = wide_to_utf8(cv_2048.wstring());
    q4_cfg.cvec_layer_start = 41;
    q4_cfg.cvec_layer_end = 44;
    err.clear();
    CHECK(!validate_cvec_gguf_for_pack(q4_cfg, tmp, &err));
    CHECK(err.find("41") != std::string::npos && err.find("39") != std::string::npos);

    // Qwen3.8 + 2560 + 4..44 -> PASS; Qwen3.8 + 2048 -> REJECT
    LauncherConfig q38_cfg;
    q38_cfg.pack_dir = wide_to_utf8((tmp / L"models" / L"packs" / L"ud_iq4_xs").wstring());
    q38_cfg.cvec_enabled = true;
    q38_cfg.cvec_path = wide_to_utf8(cv_2560.wstring());
    q38_cfg.cvec_layer_start = 4;
    q38_cfg.cvec_layer_end = 44;
    CHECK(validate_cvec_gguf_for_pack(q38_cfg, tmp, &err));
    q38_cfg.cvec_path = wide_to_utf8(cv_2048.wstring());
    err.clear();
    CHECK(!validate_cvec_gguf_for_pack(q38_cfg, tmp, &err));
    CHECK(err.find("2560") != std::string::npos && err.find("2048") != std::string::npos);

    fs::remove_all(tmp, ec);
}

}  // namespace

void test_v140_arc_b_gpu_presets() {
    using namespace archi::launcher;
    const auto presets = get_arc_b_gpu_presets();
    CHECK(presets.size() == 8);
    CHECK(presets[7].id == "arc-140v-uma-32gb-64k" && presets[7].recommended_max_context == 65536 &&
          presets[7].recommended_model == "qwen4-35b-a3b-iq4-xs");
    CHECK(presets[0].id == "b570-10gb" && presets[0].recommended_vram_budget_mib == 9728);
    CHECK(presets[1].id == "b580-12gb" && presets[1].recommended_vram_budget_mib == 11520);
    CHECK(presets[2].id == "pro-b50-16gb" && presets[2].recommended_vram_budget_mib == 15360);
    CHECK(presets[3].id == "pro-b60-24gb" && presets[3].recommended_vram_budget_mib == 23552);
    CHECK(presets[6].id == "arc-140v-uma-32gb" && presets[6].recommended_max_context == 32768 &&
          presets[6].recommended_vram_budget_mib == 0 && presets[6].recommended_model == "qwen4-35b-a3b-iq4-xs");
    CHECK(recommend_arc_b_preset(10.0, 32.0).recommended_model == "qwen4-35b-a3b");
    CHECK(recommend_arc_b_preset(16.0, 64.0).recommended_model == "qwen4-35b-a3b");
    CHECK(recommend_arc_b_preset(32.0, 64.0).recommended_model == "ud-iq4-xs");
    CHECK(recommend_arc_b_preset(32.0, 32.0).recommended_model == "gyro-m");
    // Wave 6 Stage S1-3: Core Ultra 200V / Arc 140V iGPU UMA detection & preset recommendation
    CHECK(is_igpu_uma_adapter_name("Intel(R) Arc(TM) 140V GPU (16GB)"));
    CHECK(is_igpu_uma_adapter_name("Intel(R) Arc(TM) 130V GPU (8GB)"));
    CHECK(!is_igpu_uma_adapter_name("Intel(R) Arc(TM) Pro B70 Graphics"));
    CHECK(!is_igpu_uma_adapter_name("Intel(R) Arc(TM) B580 Graphics"));
    const auto uma_rec = recommend_arc_b_preset(16.0, 32.0, /*is_igpu_uma=*/true);
    CHECK(uma_rec.id == "arc-140v-uma-32gb" && uma_rec.recommended_max_context == 32768 &&
          uma_rec.recommended_model == "qwen4-35b-a3b-iq4-xs");
    LauncherConfig ep_cfg;
    CHECK(load_config_from_json_string("{\"exe\":\"build/architec-q4.exe\",\"ephemeral\":true,\"args\":[\"--max-context\",\"65536\"]}", ep_cfg));
    CHECK(ep_cfg.ephemeral && ep_cfg.max_context == 65536);
    const auto ep_argv = build_server_argv(L"python", L"own/serve/server.py", L"config/architec.json", ep_cfg);
    const std::wstring ep_cmd = join_win_cmdline(ep_argv);
    CHECK(ep_cmd.find(L"--ephemeral") != std::wstring::npos && ep_cmd.find(L"--max-context 65536") != std::wstring::npos);
    EnvironmentStatus dummy_env;
    dummy_env.python_exe = fs::path(L"python");
    const std::string small_cmd = build_prepare_model_command(dummy_env, fs::path(L"C:\\archi"), "qwen4-35b-a3b-iq4-xs", false, true);
    CHECK(small_cmd.find("--model qwen4-35b-a3b-iq4-xs") != std::string::npos &&
          small_cmd.find("--loop-adapter") != std::string::npos);
    // Backward-compatible 2-arg call + new 3-arg VRAM-aware call
    CHECK(resolve_onboarding_model_id("auto", 64.0) == "ud-iq4-xs");
    CHECK(resolve_onboarding_model_id("auto", 32.0) == "gyro-m");
    CHECK(resolve_onboarding_model_id("auto", 64.0, 12.0) == "qwen4-35b-a3b");
    CHECK(resolve_onboarding_model_id("auto", 64.0, 32.0) == "ud-iq4-xs");
}

void test_wave5b_loop_adapter() {
    std::error_code ec;
    const fs::path tmp = fs::temp_directory_path() / L"archi_launcher_test_w5b_loop";
    fs::remove_all(tmp, ec);
    const fs::path q4 = tmp / L"models" / L"packs" / L"qwen4_35b_a3b_ud_q4_k_xl";
    const fs::path q38 = tmp / L"models" / L"packs" / L"ud_iq4_xs";
    fs::create_directories(q4, ec);
    fs::create_directories(q38, ec);
    for (const auto& d : {q4, q38}) {
        std::ofstream(d / L"dense.bin") << "d";
        std::ofstream(d / L"experts.bin") << "e";
    }
    const fs::path sidecar_dir = tmp / L"loop";
    fs::create_directories(sidecar_dir, ec);
    const fs::path sidecar = sidecar_dir / L"loop_sidecar.safetensors";
    const std::string side_u8 = wide_to_utf8(sidecar.wstring());

    // --- JSON round-trip: absent flags leave a legacy config untouched; adapter alone defaults to auto
    LauncherConfig legacy;
    CHECK(load_config_from_json_string(R"({"args": ["--pack", "p", "--kv", "int8"]})", legacy));
    CHECK(legacy.loop_adapter.empty() && legacy.loop_mode == "off" && legacy.loop_passes == 3);
    JsonValue lj = apply_config_to_json(legacy);
    CHECK(get_arg_flag(*lj.find("args"), "--loop-adapter").empty());
    CHECK(get_arg_flag(*lj.find("args"), "--loop-mode").empty());

    LauncherConfig a;
    CHECK(load_config_from_json_string(R"({"args": ["--pack", "p", "--loop-adapter", "x/loop_sidecar.safetensors"]})", a));
    CHECK(a.loop_adapter == "x/loop_sidecar.safetensors" && a.loop_mode == "auto" && a.loop_passes == 3);
    LauncherConfig b;
    CHECK(load_config_from_json_string(
        R"({"args": ["--loop-adapter", "y", "--loop-mode", "FIXED", "--loop-passes", "2", "--kv", "int8"]})", b));
    CHECK(b.loop_mode == "fixed" && b.loop_passes == 2);
    CHECK(normalize_loop_mode("bogus") == "off" && normalize_loop_mode("Auto") == "auto");

    JsonValue bj = apply_config_to_json(b);
    const JsonValue& bargs = *bj.find("args");
    CHECK(get_arg_flag(bargs, "--loop-adapter") == "y");
    CHECK(get_arg_flag(bargs, "--loop-mode") == "fixed");
    CHECK(get_arg_flag(bargs, "--loop-passes") == "2");
    CHECK(get_arg_flag(bargs, "--kv") == "int8");  // unrelated flags preserved
    // passes back to 3 -> flag removed (engine default)
    b.loop_passes = 3;
    CHECK(get_arg_flag(*apply_config_to_json(b).find("args"), "--loop-passes").empty());
    // mode off / adapter cleared -> every loop flag removed
    b.loop_mode = "off";
    JsonValue off_json = apply_config_to_json(b);
    CHECK(get_arg_flag(*off_json.find("args"), "--loop-adapter").empty());
    CHECK(get_arg_flag(*off_json.find("args"), "--loop-mode").empty());
    b.loop_mode = "auto";
    b.loop_adapter.clear();
    CHECK(get_arg_flag(*apply_config_to_json(b).find("args"), "--loop-mode").empty());
    // remove_arg_flag edge cases
    JsonValue arr = JsonValue::make_array();
    arr.aval.push_back(JsonValue::make_string("--a"));
    arr.aval.push_back(JsonValue::make_string("1"));
    arr.aval.push_back(JsonValue::make_string("--b"));
    remove_arg_flag(arr, "--b");  // trailing flag without value
    CHECK(arr.aval.size() == 2);
    remove_arg_flag(arr, "--missing");
    remove_arg_flag(arr, "--a");
    CHECK(arr.aval.empty());

    // --- validate_loop_adapter_for_pack
    LauncherConfig v;
    v.pack_dir = wide_to_utf8(q4.wstring());
    v.loop_adapter = side_u8;
    v.loop_mode = "off";
    std::string err;
    CHECK(validate_loop_adapter_for_pack(v, err));  // disabled always passes
    v.loop_mode = "auto";
    CHECK(!validate_loop_adapter_for_pack(v, err) && err.find("not found") != std::string::npos);  // missing file
    {
        std::ofstream(sidecar, std::ios::binary) << "x";
        CHECK(validate_loop_adapter_for_pack(v, err));  // file
        v.loop_adapter = wide_to_utf8(sidecar_dir.wstring());
        CHECK(validate_loop_adapter_for_pack(v, err));  // directory containing loop_sidecar.safetensors
        v.pack_dir = wide_to_utf8(q38.wstring());
        err.clear();
        CHECK(!validate_loop_adapter_for_pack(v, err) && err.find("Qwen4") != std::string::npos);  // non-Qwen4
    }

    // --- sync_pack_companions: leaving Qwen4 turns the loop off; Qwen4 keeps it
    LauncherConfig s;
    s.cwd = wide_to_utf8(tmp.wstring());
    s.pack_dir = wide_to_utf8(q4.wstring());
    s.loop_adapter = side_u8;
    s.loop_mode = "auto";
    std::vector<std::string> notes;
    sync_pack_companions(s, tmp, &notes);
    CHECK(s.loop_mode == "auto");
    s.pack_dir = wide_to_utf8(q38.wstring());
    notes.clear();
    CHECK(sync_pack_companions(s, tmp, &notes));
    CHECK(s.loop_mode == "off");
    CHECK(get_arg_flag(*apply_config_to_json(s).find("args"), "--loop-adapter").empty());

    // --- env probing + prepare_model command
    {
        const fs::path envroot = tmp / L"envroot";
        fs::create_directories(envroot / L"data" / L"models" / L"qwen4_35b_a3b_ud_q4_k_xl", ec);
        EnvironmentStatus e0 = detect_environment(envroot, nullptr, false);
        CHECK(!e0.has_loop_adapter && e0.loop_adapter_path.empty());
        std::ofstream(envroot / L"data" / L"models" / L"qwen4_35b_a3b_ud_q4_k_xl" / L"loop_sidecar.safetensors") << "x";
        EnvironmentStatus e1 = detect_environment(envroot, nullptr, false);
        CHECK(e1.has_loop_adapter && e1.loop_adapter_path.find("loop_sidecar.safetensors") != std::string::npos);
    }
    {
        EnvironmentStatus env;
        env.python_exe = fs::path(L"C:\\Python 3\\python.exe");
        const std::string base = build_prepare_model_command(env, tmp, "qwen4-35b-a3b");
        CHECK(base.find("--loop-adapter") == std::string::npos);
        const std::string withl = build_prepare_model_command(env, tmp, "qwen4-35b-a3b", false, true);
        CHECK(withl == base + " --loop-adapter");
        CHECK(build_prepare_model_command(env, tmp, "gyro-m", false, true).find("--loop-adapter") == std::string::npos);
    }

    // --- metrics: parse + live summary
    HealthSnapshot hs;
    CHECK(parse_metrics_json(R"({"engine": {"expert_slots": 8, "loop_mode": "auto", "loop_passes": 3}})", hs));
    CHECK(hs.loop_mode == "auto" && hs.loop_passes == 3);
    CHECK(format_live_metrics_summary(hs, "p").find(" | Loop: auto(3P)") != std::string::npos);
    HealthSnapshot hs_off;
    CHECK(parse_metrics_json(R"({"engine": {"expert_slots": 8, "loop_mode": "off", "loop_passes": 0}})", hs_off));
    CHECK(format_live_metrics_summary(hs_off, "p").find("Loop:") == std::string::npos);
    HealthSnapshot hs_none;
    CHECK(parse_metrics_json(R"({"engine": {"expert_slots": 8}})", hs_none));
    CHECK(hs_none.loop_mode.empty() && format_live_metrics_summary(hs_none, "p").find("Loop:") == std::string::npos);

    fs::remove_all(tmp, ec);
}

void test_wave66_all_5_profiles_cvec_preset_coexistence() {
    using namespace archi::launcher;
    std::error_code ec;
    const fs::path tmp = fs::temp_directory_path(ec) / L"archi_launcher_test_w66_cvec5";
    fs::remove_all(tmp, ec);

    const fs::path models = tmp / L"models";
    const fs::path packs = models / L"packs";
    const fs::path cvecs = models / L"control_vectors";
    fs::create_directories(cvecs, ec);

    auto make_pack = [&](const std::wstring& dir_name, bool gyro = false) -> fs::path {
        fs::path d = packs / dir_name;
        fs::create_directories(d, ec);
        std::ofstream(d / L"dense.bin") << "d";
        std::ofstream(d / L"experts.bin") << "e";
        if (gyro) {
            std::ofstream(d / L"native_experts.txt") << "native_experts v5\n";
            std::ofstream(d / L"hadamard.txt") << "hadamard\n";
        }
        return d;
    };

    const fs::path p_h_ud  = make_pack(L"ud_iq4_xs");
    const fs::path p_h_iq3 = make_pack(L"gsq_rco_iq3_s");
    const fs::path p_l_gyr = make_pack(L"gyro_m_tq2_0", true);
    const fs::path p_f_q4  = make_pack(L"qwen4_35b_a3b_ud_q4_k_xl");
    const fs::path p_s_q4  = make_pack(L"qwen4_35b_a3b_ud_iq4_xs");

    // 1) Discovery and unique combo labels across all 5 standard packs (ordered H -> L -> F -> S)
    LauncherConfig base_cfg;
    base_cfg.cwd = wide_to_utf8(tmp.wstring());
    const auto disc = discover_model_packs(base_cfg, tmp, models);
    CHECK(disc.size() == 5);
    if (disc.size() == 5) {
        CHECK(disc[0].filename() == L"ud_iq4_xs");
        CHECK(disc[1].filename() == L"gsq_rco_iq3_s");
        CHECK(disc[2].filename() == L"gyro_m_tq2_0");
        CHECK(disc[3].filename() == L"qwen4_35b_a3b_ud_q4_k_xl");
        CHECK(disc[4].filename() == L"qwen4_35b_a3b_ud_iq4_xs");
        const auto labels = build_pack_combo_labels(disc);
        CHECK(labels[3] == "Qwen4-35B-A3B UD-Q4_K_XL（unsloth）");
        CHECK(labels[4] == "Qwen4-35B-A3B UD-IQ4_XS（unsloth）");
    }

    // 2) Place ONLY a 2560d GGUF + an invalid 00_corrupt.gguf first: 2048d packs MUST NOT match 2560d!
    write_synth_cvec_gguf(cvecs / L"a_cvec_2560.gguf", "controlvector",
                          {{"direction.4", {2560}}, {"direction.44", {2560}}});
    std::ofstream(cvecs / L"00_corrupt.gguf") << "NOT_A_VALID_GGUF";
    {
        LauncherConfig q4_only2560;
        q4_only2560.pack_dir = wide_to_utf8(p_s_q4.wstring());
        const auto pr_miss = detect_verified_cvec_preset(q4_only2560, tmp, models);
        CHECK(pr_miss.eligible && !pr_miss.has_default_gguf);
    }

    // 3) Add z_cvec_2048.gguf (sorts alphabetically AFTER a_cvec_2560.gguf): both families coexist cleanly
    write_synth_cvec_gguf(cvecs / L"z_cvec_2048.gguf", "controlvector",
                          {{"direction.4", {2048}}, {"direction.36", {2048}}});

    struct Case5 {
        fs::path pack;
        VerifiedModelKind exp_kind;
        uint64_t exp_dim;
        int exp_end;
        std::wstring exp_file;
        bool with_loop;
    };
    const std::vector<Case5> cases = {
        {p_h_ud,  VerifiedModelKind::VerifiedUDIQ4XSNormal,   2560, 44, L"a_cvec_2560.gguf", false},
        {p_h_iq3, VerifiedModelKind::VerifiedIQ3SNormal,      2560, 44, L"a_cvec_2560.gguf", false},
        {p_l_gyr, VerifiedModelKind::VerifiedGyroMNormal,     2560, 44, L"a_cvec_2560.gguf", false},
        {p_f_q4,  VerifiedModelKind::VerifiedQwen4_35BNormal, 2048, 36, L"z_cvec_2048.gguf", false},
        {p_f_q4,  VerifiedModelKind::VerifiedQwen4_35BNormal, 2048, 36, L"z_cvec_2048.gguf", true},   // ArcHitecture-F-loop
        {p_s_q4,  VerifiedModelKind::VerifiedQwen4_35BNormal, 2048, 36, L"z_cvec_2048.gguf", false},  // ArcHitecture-S
    };
    for (const auto& cs : cases) {
        LauncherConfig c;
        c.cwd = wide_to_utf8(tmp.wstring());
        c.pack_dir = wide_to_utf8(cs.pack.wstring());
        c.cvec_enabled = true;
        c.cvec_use_preset = true;
        c.cvec_path.clear();
        if (cs.with_loop) {
            c.loop_adapter = "loop_sidecar.safetensors";
            c.loop_mode = "auto";
        }
        const auto pr = detect_verified_cvec_preset(c, tmp, models);
        CHECK(pr.eligible && pr.kind == cs.exp_kind && pr.has_default_gguf);
        CHECK(pr.expected_dim == cs.exp_dim && pr.layer_start == 4 && pr.layer_end == cs.exp_end);
        CHECK(pr.default_gguf_path.filename() == cs.exp_file);

        LauncherConfig eff;
        std::string err;
        CHECK(resolve_effective_cvec_config(c, pr, eff, &err));
        CHECK(eff.cvec_layer_start == 4 && eff.cvec_layer_end == cs.exp_end);
        CHECK(eff.cvec_mode == "project" && eff.cvec_dir == "per-layer" && std::fabs(eff.cvec_scale - 1.0) < 1e-9);
        CHECK(validate_cvec_gguf_for_pack(eff, tmp, &err));
    }

    // 4) JSON "preset": "auto" / "off" round-trip & CLI --cvec-preset auto emission
    LauncherConfig jcfg;
    CHECK(load_config_from_json_string(R"({"control_vector":{"enabled":false,"preset":"off"}})", jcfg));
    CHECK(!jcfg.cvec_enabled && !jcfg.cvec_use_preset);
    CHECK(load_config_from_json_string(R"({"control_vector":{"enabled":true,"preset":"auto"}})", jcfg));
    CHECK(jcfg.cvec_enabled && jcfg.cvec_use_preset && jcfg.cvec_path.empty());
    JsonValue jout = apply_config_to_json(jcfg);
    CHECK(jout.find("control_vector")->find("preset")->as_string() == "auto");
    const std::wstring cmd = join_win_cmdline(build_server_argv(L"python.exe", L"server.py", L"cfg.json", jcfg));
    CHECK(cmd.find(L"--cvec-enabled on") != std::wstring::npos && cmd.find(L"--cvec-preset auto") != std::wstring::npos);

    fs::remove_all(tmp, ec);
}

void test_v181_qwen4_companion_sync_and_active_bat_priority() {
    std::error_code ec;
    const fs::path tmp = fs::temp_directory_path(ec) / L"archi_launcher_test_v181";
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp / L"config", ec);
    fs::create_directories(tmp / L"data", ec);
    fs::create_directories(tmp / L"engine-v180-e59b44ba", ec);
    fs::create_directories(tmp / L"own-serve-v180" / L"own" / L"serve", ec);
    fs::create_directories(tmp / L"own-serve-v200" / L"own" / L"serve", ec);
    fs::create_directories(tmp / L"models" / L"vision", ec);
    fs::create_directories(tmp / L"models" / L"mtp" / L"rt", ec);
    fs::create_directories(tmp / L"models" / L"packs" / L"ud_iq4_xs" / L"tokenizer", ec);
    fs::create_directories(tmp / L"models" / L"packs" / L"qwen4_35b_a3b" / L"tokenizer", ec);
    fs::create_directories(tmp / L"models" / L"gguf" / L"ud_iq4_xs", ec);
    fs::create_directories(tmp / L"models" / L"gguf" / L"qwen4_35b_a3b", ec);

    auto write_strp = [](const fs::path& p, uint32_t nl, uint32_t ne) {
        std::ofstream ofs(p, std::ios::binary);
        const char magic[4] = {'S', 'T', 'R', 'P'};
        ofs.write(magic, 4);
        uint32_t vals[4] = {1u, nl, ne, nl * ne};
        ofs.write(reinterpret_cast<const char*>(vals), sizeof(vals));
    };

    // 1) Active START-HERE35.bat beats legacy temporary v200 config & own-serve-v200
    std::ofstream(tmp / L"config" / L"prod-architec-v200.json") << "{}";
    std::ofstream(tmp / L"config" / L"prod-architec-v180.json") << "{}";
    std::ofstream(tmp / L"own-serve-v200" / L"own" / L"serve" / L"server.py") << "# legacy\n";
    std::ofstream(tmp / L"own-serve-v180" / L"own" / L"serve" / L"server.py") << "# --ephemeral --cvec-preset\n";
    std::ofstream(tmp / L"START-HERE30.bat")
        << "\"%PROD%own-serve-v200\\own\\serve\\server.py\" --config \"%PROD%config\\prod-architec-v200.json\"\n";
    std::ofstream(tmp / L"START-HERE35.bat")
        << "\"%PROD%own-serve-v180\\own\\serve\\server.py\" --config \"%PROD%config\\prod-architec-v180.json\"\n";

    const auto bt = detect_latest_start_bat_targets(tmp);
    CHECK(bt.config_filename == "prod-architec-v180.json");
    CHECK(bt.serve_dir_name == "own-serve-v180");

    const auto profs = discover_config_profiles(tmp);
    CHECK(profs.size() == 2 && profs[0].filename() == L"prod-architec-v180.json");

    fs::path srv_py, py_path;
    CHECK(detect_serve_script(tmp, srv_py, py_path));
    CHECK(py_path.filename() == L"own-serve-v180");

    // Without START-HERE*.bat, feature capability (--ephemeral + --cvec-preset) still picks own-serve-v180 over legacy own-serve-v200
    fs::remove(tmp / L"START-HERE30.bat", ec);
    fs::remove(tmp / L"START-HERE35.bat", ec);
    CHECK(detect_serve_script(tmp, srv_py, py_path));
    CHECK(py_path.filename() == L"own-serve-v180");

    // 2) STRP header inspection & Qwen3.8 -> Qwen4 -> Qwen3.8 companion sync
    write_strp(tmp / L"data" / L"expert-profile-ud-iq4-xs-learned.bin", 48, 512);
    write_strp(tmp / L"data" / L"expert-profile-qwen4-35b-a3b.bin", 40, 256);
    uint32_t nl = 0, ne = 0;
    CHECK(inspect_expert_profile_dims(tmp / L"data" / L"expert-profile-ud-iq4-xs-learned.bin", nl, ne) && nl == 48 && ne == 512);
    CHECK(inspect_expert_profile_dims(tmp / L"data" / L"expert-profile-qwen4-35b-a3b.bin", nl, ne) && nl == 40 && ne == 256);

    std::ofstream(tmp / L"engine-v180-e59b44ba" / L"architec.exe") << "MZ";
    std::ofstream(tmp / L"engine-v180-e59b44ba" / L"architec-q4.exe") << "MZ";
    std::ofstream(tmp / L"models" / L"vision" / L"mmproj-Qwen3.8-Flash-Next-Q8_0.gguf") << "GGUF";
    std::ofstream(tmp / L"models" / L"vision" / L"mmproj-Qwen4-35B-A3B-Q8_0.gguf") << "GGUF";
    std::ofstream(tmp / L"models" / L"gguf" / L"qwen4_35b_a3b" / L"Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf") << "GGUF";
    std::ofstream(tmp / L"models" / L"gguf" / L"qwen4_35b_a3b" / L"Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf") << "GGUF";
    std::ofstream(tmp / L"models" / L"gguf" / L"ud_iq4_xs" / L"Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf") << "GGUF";
    std::ofstream(tmp / L"models" / L"gguf" / L"ud_iq4_xs" / L"Qwen3.8-Flash-Next-UD-IQ4_XS-00004-of-00004.gguf") << "GGUF";
    std::ofstream(tmp / L"models" / L"packs" / L"qwen4_35b_a3b" / L"dense.bin") << "x";
    std::ofstream(tmp / L"models" / L"packs" / L"qwen4_35b_a3b" / L"experts.bin") << "x";
    std::ofstream(tmp / L"models" / L"packs" / L"qwen4_35b_a3b" / L"experts.bin.src.json")
        << R"({"n_layers":40,"n_expert":256,"shards":[{"name":"Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"},{"name":"Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"}]})";
    std::ofstream(tmp / L"models" / L"packs" / L"ud_iq4_xs" / L"dense.bin") << "x";
    std::ofstream(tmp / L"models" / L"packs" / L"ud_iq4_xs" / L"experts.bin") << "x";
    std::ofstream(tmp / L"models" / L"packs" / L"ud_iq4_xs" / L"experts.bin.src.json")
        << R"({"n_layers":48,"n_expert":512,"shards":[{"name":"Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf"},{"name":"Qwen3.8-Flash-Next-UD-IQ4_XS-00004-of-00004.gguf"}]})";

    const std::string q3_json = std::string(R"({
      "exe": ")") + wide_to_utf8((tmp / L"engine-v180-e59b44ba" / L"architec.exe").wstring()) + R"(",
      "cwd": ")" + wide_to_utf8(tmp.wstring()) + R"(",
      "model_name": "architec-ud-iq4-xs",
      "args": [
        "--pack", ")" + wide_to_utf8((tmp / L"models" / L"packs" / L"ud_iq4_xs").wstring()) + R"(",
        "--expert-profile", ")" + wide_to_utf8((tmp / L"data" / L"expert-profile-ud-iq4-xs-learned.bin").wstring()) + R"(",
        "--mtp", ")" + wide_to_utf8((tmp / L"models" / L"mtp" / L"rt").wstring()) + R"("
      ],
      "expert_profile_save": ")" + wide_to_utf8((tmp / L"data" / L"expert-profile-ud-iq4-xs-learned.bin").wstring()) + R"(",
      "conversation_save": ")" + wide_to_utf8((tmp / L"data" / L"conv-sessions-ud-iq4-xs").wstring()) + R"(",
      "vision": {
        "mmproj": ")" + wide_to_utf8((tmp / L"models" / L"vision" / L"mmproj-Qwen3.8-Flash-Next-Q8_0.gguf").wstring()) + R"(",
        "model": ")" + wide_to_utf8((tmp / L"models" / L"gguf" / L"ud_iq4_xs" / L"Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf").wstring()) + R"("
      }
    })";
    auto esc_bs = [](std::string s) {
        std::string r;
        for (char c : s) { if (c == '\\') r += "\\\\"; else r += c; }
        return r;
    };
    LauncherConfig cfg;
    CHECK(load_config_from_json_string(esc_bs(q3_json), cfg));

    // Switch pack to Qwen4
    cfg.pack_dir = wide_to_utf8((tmp / L"models" / L"packs" / L"qwen4_35b_a3b").wstring());
    std::vector<std::string> notes;
    CHECK(sync_pack_companions(cfg, tmp, &notes, tmp / L"models"));
    CHECK(to_lower_ascii(cfg.exe).find("architec-q4.exe") != std::string::npos);
    CHECK(to_lower_ascii(cfg.expert_profile).find("expert-profile-qwen4-35b-a3b.bin") != std::string::npos);
    CHECK(to_lower_ascii(cfg.expert_profile_save).find("expert-profile-qwen4-35b-a3b-learned.bin") != std::string::npos);
    CHECK(to_lower_ascii(cfg.conversation_save).find("conv-sessions-qwen4-35b-a3b") != std::string::npos);
    CHECK(cfg.mtp_spec == "auto");
    CHECK(to_lower_ascii(cfg.vision_mmproj).find("mmproj-qwen4-35b-a3b-q8_0.gguf") != std::string::npos);

    JsonValue out_q4 = apply_config_to_json(cfg);
    CHECK(get_arg_flag(*out_q4.find("args"), "--expert-profile") == cfg.expert_profile);
    CHECK(get_arg_flag(*out_q4.find("args"), "--mtp") == "auto");
    CHECK(out_q4.find("expert_profile_save")->as_string() == cfg.expert_profile_save);
    CHECK(out_q4.find("conversation_save")->as_string() == cfg.conversation_save);
    CHECK(out_q4.find("vision")->find("mmproj")->as_string() == cfg.vision_mmproj);

    // If no Qwen4 expert profile exists on disk, --expert-profile is cleanly removed (never leaves 48x512)
    fs::remove(tmp / L"data" / L"expert-profile-qwen4-35b-a3b.bin", ec);
    cfg.expert_profile = wide_to_utf8((tmp / L"data" / L"expert-profile-ud-iq4-xs-learned.bin").wstring());
    CHECK(sync_pack_companions(cfg, tmp, &notes, tmp / L"models"));
    CHECK(cfg.expert_profile.empty() && cfg.expert_profile_cleared);
    JsonValue out_q4_noep = apply_config_to_json(cfg);
    CHECK(get_arg_flag(*out_q4_noep.find("args"), "--expert-profile").empty());

    // Switch back to Qwen3.8 UD-IQ4_XS
    cfg.pack_dir = wide_to_utf8((tmp / L"models" / L"packs" / L"ud_iq4_xs").wstring());
    cfg.expert_profile = wide_to_utf8((tmp / L"data" / L"expert-profile-qwen4-35b-a3b.bin").wstring());
    CHECK(sync_pack_companions(cfg, tmp, &notes, tmp / L"models"));
    CHECK(to_lower_ascii(cfg.exe).find("architec.exe") != std::string::npos);
    CHECK(to_lower_ascii(cfg.expert_profile).find("expert-profile-ud-iq4-xs-learned.bin") != std::string::npos);
    CHECK(to_lower_ascii(cfg.expert_profile_save).find("expert-profile-ud-iq4-xs-learned.bin") != std::string::npos);
    CHECK(to_lower_ascii(cfg.conversation_save).find("conv-sessions-ud-iq4-xs") != std::string::npos);
    CHECK(to_lower_ascii(cfg.mtp_spec).find("mtp") != std::string::npos);
    CHECK(to_lower_ascii(cfg.vision_mmproj).find("mmproj-qwen3.8-flash-next-q8_0.gguf") != std::string::npos);

    fs::remove_all(tmp, ec);
}

void test_aq1a_top_nsigma_and_relax_default() {
    std::string err;
    // Qwen4 + Language Guard ON, no explicit top_nsigma -> recommended 1.2 and relax_consecutive_hits = 0
    {
        LauncherConfig cfg;
        CHECK(load_config_from_json_string(R"({"exe": "build/architec-q4.exe", "model_name": "architec-qwen4-35b-a3b",
          "args": ["--pack", "data/packs/qwen4_35b_a3b_ud_q4_k_xl"],
          "lang_guard": {"enabled": true, "mode": "auto"}})", cfg, &err));
        CHECK(!cfg.has_top_nsigma);
        JsonValue out = apply_config_to_json(cfg);
        CHECK(out.find("lang_guard")->find("relax_consecutive_hits")->as_int() == 0);
        CHECK(out.find("top_nsigma") != nullptr);
        CHECK(std::fabs(out.find("top_nsigma")->as_double(-9.0) - 1.2) < 1e-9);
    }
    // Explicit JSON value (incl. a kill value) is preserved verbatim
    {
        LauncherConfig cfg;
        CHECK(load_config_from_json_string(R"({"model_name": "architec-qwen4-35b-a3b", "top_nsigma": -1,
          "lang_guard": {"enabled": true, "mode": "auto"}})", cfg, &err));
        CHECK(cfg.has_top_nsigma && std::fabs(cfg.top_nsigma + 1.0) < 1e-9);
        JsonValue out = apply_config_to_json(cfg);
        CHECK(std::fabs(out.find("top_nsigma")->as_double(-9.0) + 1.0) < 1e-9);
    }
    // Qwen4 with Language Guard OFF: no top_nsigma injected
    {
        LauncherConfig cfg;
        CHECK(load_config_from_json_string(R"({"model_name": "architec-qwen4-35b-a3b",
          "lang_guard": {"enabled": false, "mode": "off"}})", cfg, &err));
        JsonValue out = apply_config_to_json(cfg);
        CHECK(out.find("top_nsigma") == nullptr);
    }
    // Non-Qwen4 (H / L packs): no interference even with Language Guard ON
    {
        LauncherConfig cfg;
        CHECK(load_config_from_json_string(R"({"exe": "build/architec.exe", "model_name": "Qwen3.8-Flash-Next-IQ3_S",
          "args": ["--pack", "data/packs/iq3_s"], "lang_guard": {"enabled": true, "mode": "auto"}})", cfg, &err));
        JsonValue out = apply_config_to_json(cfg);
        CHECK(out.find("top_nsigma") == nullptr);
        CHECK(out.find("lang_guard")->find("relax_consecutive_hits")->as_int() == 0);
    }
}

void write_synth_selfcalib_gguf(const fs::path& out_path,
                                uint64_t dim,
                                int layer_start,
                                int layer_end,
                                float recommended_scale,
                                const std::string& preset) {
    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    auto wr_u32 = [&](uint32_t v) {
        uint8_t b[4] = {static_cast<uint8_t>(v), static_cast<uint8_t>(v >> 8),
                        static_cast<uint8_t>(v >> 16), static_cast<uint8_t>(v >> 24)};
        ofs.write(reinterpret_cast<const char*>(b), 4);
    };
    auto wr_f32 = [&](float f) {
        uint32_t bits = 0;
        std::memcpy(&bits, &f, 4);
        wr_u32(bits);
    };
    auto wr_u64 = [&](uint64_t v) {
        uint8_t b[8];
        for (int i = 0; i < 8; ++i) b[i] = static_cast<uint8_t>(v >> (i * 8));
        ofs.write(reinterpret_cast<const char*>(b), 8);
    };
    auto wr_str = [&](const std::string& s) {
        wr_u64(s.size());
        if (!s.empty()) ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
    };
    const uint64_t n_tensors = static_cast<uint64_t>(layer_end - layer_start + 1);
    const uint64_t n_kv = 6;
    ofs.write("GGUF", 4);
    wr_u32(3);
    wr_u64(n_tensors);
    wr_u64(n_kv);

    wr_str("general.architecture"); wr_u32(8); wr_str("controlvector");
    wr_str("controlvector.method"); wr_u32(8); wr_str("self-calibrated-svd-v1");
    wr_str("controlvector.preset"); wr_u32(8); wr_str(preset);
    wr_str("controlvector.layer_start"); wr_u32(4); wr_u32(static_cast<uint32_t>(layer_start));
    wr_str("controlvector.layer_end"); wr_u32(4); wr_u32(static_cast<uint32_t>(layer_end));
    wr_str("controlvector.recommended_scale"); wr_u32(6); wr_f32(recommended_scale);

    uint64_t off = 0;
    for (int l = layer_start; l <= layer_end; ++l) {
        wr_str("direction." + std::to_string(l));
        wr_u32(1);
        wr_u64(dim);
        wr_u32(0);
        wr_u64(off);
        off += 32;
    }
}

void test_wave9_selfcalib_cvec_metadata_and_argv() {
    std::error_code ec;
    const fs::path tmp = fs::temp_directory_path() / L"archi_launcher_test_w9_3";
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp / L"models" / L"control_vectors", ec);
    fs::create_directories(tmp / L"bin", ec);
    fs::create_directories(tmp / L"models" / L"packs" / L"ud_iq4_xs" / L"tokenizer", ec);
    fs::create_directories(tmp / L"models" / L"packs" / L"qwen4_35b_a3b_ud_iq4_xs" / L"tokenizer", ec);
    fs::create_directories(tmp / L"models" / L"packs" / L"qwen4_35b_a3b_ud_q4_k_xl" / L"tokenizer", ec);
    fs::create_directories(tmp / L"models" / L"packs" / L"gyro_m_tq2_0" / L"tokenizer", ec);
    fs::create_directories(tmp / L"models" / L"packs" / L"gsq_rco_iq3_s" / L"tokenizer", ec);
    { std::ofstream(tmp / L"bin" / L"architec.exe", std::ios::binary) << "MZ"; }
    { std::ofstream(tmp / L"bin" / L"architec-q4.exe", std::ios::binary) << "MZ"; }

    // 1) Self-calibrated GGUF header metadata (recommended_scale, layer_start/end, preset, method)
    const fs::path sc2048 = tmp / L"models" / L"control_vectors" / L"qwen4-2048d-selfcalib-composite.gguf";
    write_synth_selfcalib_gguf(sc2048, 2048, 12, 36, 0.50f, "composite");
    {
        const CvecGgufInspectResult insp = inspect_cvec_gguf_header(sc2048);
        CHECK(insp.ok);
        CHECK(insp.dim == 2048);
        CHECK(insp.has_recommended_scale);
        CHECK(std::fabs(insp.recommended_scale - 0.50) < 1e-5);
        CHECK(insp.meta_layer_start == 12 && insp.meta_layer_end == 36);
        CHECK(insp.preset == "composite");
        CHECK(insp.method == "self-calibrated-svd-v1");
    }

    // Auto-discovery picks up recommended_scale=0.50 and L12..36
    {
        LauncherConfig cfg;
        cfg.pack_dir = wide_to_utf8((tmp / L"models" / L"packs" / L"qwen4_35b_a3b_ud_iq4_xs").wstring());
        cfg.cvec_enabled = true;
        cfg.cvec_use_preset = true;
        const VerifiedCvecPreset pr = detect_verified_cvec_preset(cfg, tmp, tmp / L"models");
        CHECK(pr.eligible && pr.has_default_gguf && pr.has_recommended_scale);
        CHECK(std::fabs(pr.scale - 0.50) < 1e-5);
        CHECK(pr.layer_start == 12 && pr.layer_end == 36);
        LauncherConfig eff;
        std::string err;
        CHECK(resolve_effective_cvec_config(cfg, pr, eff, &err));
        CHECK(std::fabs(eff.cvec_scale - 0.50) < 1e-5);
        CHECK(eff.cvec_layer_start == 12 && eff.cvec_layer_end == 36);
    }

    // Explicit custom path without explicit scale/layers adopts GGUF metadata, while explicit override wins
    {
        LauncherConfig cfg;
        cfg.pack_dir = wide_to_utf8((tmp / L"models" / L"packs" / L"qwen4_35b_a3b_ud_iq4_xs").wstring());
        cfg.cvec_enabled = true;
        cfg.cvec_use_preset = false;
        cfg.cvec_path = wide_to_utf8(sc2048.wstring());
        cfg.cvec_scale_explicit = false;
        cfg.cvec_layers_explicit = false;
        LauncherConfig eff;
        VerifiedCvecPreset pr;
        CHECK(resolve_effective_cvec_config(cfg, pr, eff));
        CHECK(std::fabs(eff.cvec_scale - 0.50) < 1e-5);
        CHECK(eff.cvec_layer_start == 12 && eff.cvec_layer_end == 36);

        cfg.cvec_scale = 0.85;
        cfg.cvec_scale_explicit = true;
        cfg.cvec_layer_start = 8;
        cfg.cvec_layer_end = 30;
        cfg.cvec_layers_explicit = true;
        LauncherConfig eff2;
        CHECK(resolve_effective_cvec_config(cfg, pr, eff2));
        CHECK(std::fabs(eff2.cvec_scale - 0.85) < 1e-5);
        CHECK(eff2.cvec_layer_start == 8 && eff2.cvec_layer_end == 30);
    }

    // 2) Legacy teacher 2560d GGUF without metadata stays 100% backward compatible (scale=1.0, L4..44)
    const fs::path teacher2560 = tmp / L"models" / L"control_vectors" / L"Huihui-teacher-2560d.gguf";
    write_synth_cvec_gguf(teacher2560, "controlvector", {{"direction.1", {2560}}, {"direction.47", {2560}}});
    {
        const CvecGgufInspectResult insp = inspect_cvec_gguf_header(teacher2560);
        CHECK(insp.ok && !insp.has_recommended_scale);
        LauncherConfig cfg;
        cfg.pack_dir = wide_to_utf8((tmp / L"models" / L"packs" / L"ud_iq4_xs").wstring());
        cfg.cvec_enabled = true;
        cfg.cvec_use_preset = true;
        const VerifiedCvecPreset pr = detect_verified_cvec_preset(cfg, tmp, tmp / L"models");
        CHECK(pr.eligible && pr.has_default_gguf && !pr.has_recommended_scale);
        CHECK(std::fabs(pr.scale - 1.0) < 1e-6);
        CHECK(pr.layer_start == 4 && pr.layer_end == 44);
    }

    // 3) Non-clobbering selfcalib output paths coexist with existing teacher GGUFs
    {
        LauncherConfig c_q38;
        c_q38.pack_dir = wide_to_utf8((tmp / L"models" / L"packs" / L"ud_iq4_xs").wstring());
        const fs::path out_q38 = build_cvec_selfcalib_output_path(tmp / L"models", tmp, c_q38, "over_refusal");
        CHECK(out_q38.filename() == L"qwen38-2560d-selfcalib-over_refusal.gguf");
        CHECK(out_q38 != teacher2560);

        LauncherConfig c_q4;
        c_q4.pack_dir = wide_to_utf8((tmp / L"models" / L"packs" / L"qwen4_35b_a3b_ud_iq4_xs").wstring());
        const fs::path out_q4 = build_cvec_selfcalib_output_path(tmp / L"models", tmp, c_q4, "ja_natural");
        CHECK(out_q4.filename() == L"qwen4-2048d-selfcalib-ja_natural.gguf");
    }

    // 4) Engine auto-resolution across all 5 profiles + UMA vs dGPU argv contract
    struct ProfCase { const wchar_t* pack; const wchar_t* want_exe; bool is_q4; };
    const ProfCase cases[] = {
        {L"ud_iq4_xs", L"architec.exe", false},
        {L"gsq_rco_iq3_s", L"architec.exe", false},
        {L"gyro_m_tq2_0", L"architec.exe", false},
        {L"qwen4_35b_a3b_ud_q4_k_xl", L"architec-q4.exe", true},
        {L"qwen4_35b_a3b_ud_iq4_xs", L"architec-q4.exe", true},
    };
    for (const auto& tc : cases) {
        LauncherConfig cfg;
        cfg.pack_dir = wide_to_utf8((tmp / L"models" / L"packs" / tc.pack).wstring());
        cfg.tokenizer_dir = wide_to_utf8((tmp / L"models" / L"packs" / tc.pack / L"tokenizer").wstring());
        // Pass opposite detected engine intentionally to verify profile-aware sibling resolution
        const fs::path opp = tmp / L"bin" / (tc.is_q4 ? L"architec.exe" : L"architec-q4.exe");
        const fs::path resolved = resolve_engine_exe_for_pack(opp, cfg, tmp);
        CHECK(resolved.filename() == tc.want_exe);
    }

    // UMA single-objective (--max-pairs 12, --max-anchors 10, --probe-tokens 1, --expert-cache 1024)
    {
        CvecCalibParams p;
        p.python_exe = L"C:\\py\\python.exe";
        p.script_path = tmp / L"tools" / L"calibrate_cvec.py";
        p.engine_exe = tmp / L"bin" / L"architec.exe";
        p.root_dir = tmp;
        p.cfg.pack_dir = wide_to_utf8((tmp / L"models" / L"packs" / L"qwen4_35b_a3b_ud_iq4_xs").wstring());
        p.preset = "over_refusal";
        p.output_gguf = sc2048;
        p.is_igpu_uma = true;
        const std::wstring cmd = join_win_cmdline(build_cvec_calibrate_argv(p));
        CHECK(cmd.find(L"architec-q4.exe") != std::wstring::npos);
        CHECK(cmd.find(L"--probe-tokens 1") != std::wstring::npos);
        CHECK(cmd.find(L"--max-pairs 12") != std::wstring::npos);
        CHECK(cmd.find(L"--max-anchors 10") != std::wstring::npos);
        CHECK(cmd.find(L"--tap-chunk-tokens 560") != std::wstring::npos);
        CHECK(cmd.find(L"--smoke-max-new 16") != std::wstring::npos);
        CHECK(cmd.find(L"--extra-arg=--expert-cache") != std::wstring::npos);
        CHECK(cmd.find(L"--extra-arg=1024") != std::wstring::npos);
        CHECK(cmd.find(L"--extra-arg=--ple-io") != std::wstring::npos);
        // Non-M5 UMA Qwen4 must remain byte-identical to v1.14.4 (zero M5/v4 flag leakage)
        CHECK(cmd.find(L"--model-family") == std::wstring::npos);
        CHECK(cmd.find(L"--basis-mode") == std::wstring::npos);
        CHECK(cmd.find(L"--pass2-on-policy") == std::wstring::npos);
        CHECK(cmd.find(L"--no-pass2-on-policy") == std::wstring::npos);
        CHECK(cmd.find(L"--tap-rollout") == std::wstring::npos);
        CHECK(cmd.find(L"--rank") == std::wstring::npos);

        // UMA ja_natural & composite keep total token budget balanced for 3 chunks (<= 90 s & >= 3.0 GiB)
        p.preset = "ja_natural";
        const std::wstring cmd_ja = join_win_cmdline(build_cvec_calibrate_argv(p));
        CHECK(cmd_ja.find(L"--preset ja_natural") != std::wstring::npos);
        CHECK(cmd_ja.find(L"--max-pairs 12") != std::wstring::npos);
        CHECK(cmd_ja.find(L"--max-anchors 10") != std::wstring::npos);
        CHECK(cmd_ja.find(L"--tap-chunk-tokens 560") != std::wstring::npos);
        CHECK(cmd_ja.find(L"--probe-tokens 1") != std::wstring::npos);

        p.preset = "composite";
        const std::wstring cmd_comp = join_win_cmdline(build_cvec_calibrate_argv(p));
        CHECK(cmd_comp.find(L"--preset composite") != std::wstring::npos);
        CHECK(cmd_comp.find(L"--max-pairs 6") != std::wstring::npos);
        CHECK(cmd_comp.find(L"--max-anchors 10") != std::wstring::npos);
        CHECK(cmd_comp.find(L"--tap-chunk-tokens 560") != std::wstring::npos);
        CHECK(cmd_comp.find(L"--probe-tokens 1") != std::wstring::npos);

        // dGPU full budget (no --max-pairs, --max-anchors 40, --probe-tokens 4, --expert-cache auto)
        p.is_igpu_uma = false;
        p.preset = "over_refusal";
        p.cfg.pack_dir = wide_to_utf8((tmp / L"models" / L"packs" / L"ud_iq4_xs").wstring());
        const std::wstring cmd_dgpu = join_win_cmdline(build_cvec_calibrate_argv(p));
        CHECK(cmd_dgpu.find(L"architec.exe") != std::wstring::npos);
        CHECK(cmd_dgpu.find(L"--probe-tokens 4") != std::wstring::npos);
        CHECK(cmd_dgpu.find(L"--max-anchors 40") != std::wstring::npos);
        CHECK(cmd_dgpu.find(L"--max-pairs") == std::wstring::npos);
        CHECK(cmd_dgpu.find(L"--extra-arg=auto") != std::wstring::npos);
        // Non-M5 dGPU Qwen3.8 must remain byte-identical to v1.14.4 (zero M5/v4 flag leakage)
        CHECK(cmd_dgpu.find(L"--model-family") == std::wstring::npos);
        CHECK(cmd_dgpu.find(L"--basis-mode") == std::wstring::npos);
        CHECK(cmd_dgpu.find(L"--pass2-on-policy") == std::wstring::npos);
        CHECK(cmd_dgpu.find(L"--no-pass2-on-policy") == std::wstring::npos);
        CHECK(cmd_dgpu.find(L"--tap-rollout") == std::wstring::npos);
        CHECK(cmd_dgpu.find(L"--rank") == std::wstring::npos);

        // Custom JSONL pairs
        p.preset = "custom";
        p.custom_pairs_jsonl = tmp / L"my_pairs.jsonl";
        const std::wstring cmd_cust = join_win_cmdline(build_cvec_calibrate_argv(p));
        CHECK(cmd_cust.find(L"--preset custom") != std::wstring::npos);
        CHECK(cmd_cust.find(L"--pairs") != std::wstring::npos);
    }

    // 5) Progress parser & .part cleanup
    {
        int pct = -1;
        std::string st;
        CHECK(parse_cvec_calib_progress("[calib 0/42] engine tap start (42 samples)", pct, &st) && pct == 0 && st == "tap");
        CHECK(parse_cvec_calib_progress("[cvec] [calib 21/42] sample", pct, &st) && pct == 37 && st == "tap");
        CHECK(parse_cvec_calib_progress("[calib 42/42] engine tap done", pct, &st) && pct == 75 && st == "tap");
        CHECK(parse_cvec_calib_progress("[calib over_refusal 20/40]", pct, &st) && pct == 83 && st == "over_refusal");
        CHECK(parse_cvec_calib_progress("[calib] self-check running", pct, &st) && pct == 94 && st == "selfcheck");
        CHECK(parse_cvec_calib_progress("[calib] done: wrote foo.gguf", pct, &st) && pct == 100 && st == "done");
        CHECK(parse_cvec_calib_progress("[calib done] OK range=12..36 layers=25", pct, &st) && pct == 100 && st == "done");
        CHECK(!parse_cvec_calib_progress("[engine] random diagnostic line", pct, &st));

        const fs::path dummy_out = tmp / L"partial.gguf";
        const fs::path dummy_part(dummy_out.wstring() + L".part");
        { std::ofstream(dummy_part, std::ios::binary) << "partial"; }
        CHECK(fs::exists(dummy_part, ec));
        CHECK(cleanup_cvec_part_file(dummy_out));
        CHECK(!fs::exists(dummy_part, ec));
        CHECK(!cleanup_cvec_part_file(dummy_out));
    }

    fs::remove_all(tmp, ec);
}

void write_synth_rank2_gguf(const fs::path& out_path,
                            const std::vector<std::tuple<std::string, std::vector<uint64_t>>>& tensors,
                            bool with_meta,
                            bool with_ratio) {
    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    auto wr_u32 = [&](uint32_t v) {
        uint8_t b[4] = {uint8_t(v & 0xff), uint8_t((v >> 8) & 0xff), uint8_t((v >> 16) & 0xff), uint8_t((v >> 24) & 0xff)};
        ofs.write(reinterpret_cast<const char*>(b), 4);
    };
    auto wr_u64 = [&](uint64_t v) {
        uint8_t b[8];
        for (int i = 0; i < 8; ++i) b[i] = uint8_t((v >> (i * 8)) & 0xff);
        ofs.write(reinterpret_cast<const char*>(b), 8);
    };
    auto wr_f32 = [&](float f) {
        uint32_t bits = 0;
        std::memcpy(&bits, &f, sizeof(bits));
        wr_u32(bits);
    };
    auto wr_str = [&](const std::string& t) {
        wr_u64(t.size());
        if (!t.empty()) ofs.write(t.data(), static_cast<std::streamsize>(t.size()));
    };
    uint64_t n_kv = 1;
    if (with_meta) n_kv += 6 + (with_ratio ? 1 : 0);
    ofs.write("GGUF", 4);
    wr_u32(3);
    wr_u64(tensors.size());
    wr_u64(n_kv);
    wr_str("general.architecture"); wr_u32(8); wr_str("controlvector");
    if (with_meta) {
        wr_str("controlvector.layer_start"); wr_u32(4); wr_u32(8);
        wr_str("controlvector.layer_end"); wr_u32(4); wr_u32(33);
        wr_str("controlvector.rank"); wr_u32(4); wr_u32(2);
        wr_str("controlvector.recommended_scale"); wr_u32(6); wr_f32(1.25f);
        wr_str("controlvector.recommended_scale2"); wr_u32(6); wr_f32(1.0625f);
        if (with_ratio) { wr_str("controlvector.scale2_ratio"); wr_u32(6); wr_f32(0.85f); }
        wr_str("controlvector.basis_type"); wr_u32(8); wr_str("dual_mode_gs");
    }
    uint64_t off = 0;
    for (const auto& [name, dims] : tensors) {
        wr_str(name);
        wr_u32(static_cast<uint32_t>(dims.size()));
        for (uint64_t d : dims) wr_u64(d);
        wr_u32(0);
        wr_u64(off);
        off += 32;
    }
}

void test_rank2_dual_mode_cvec_inspect_helpers_and_progress() {
    std::error_code ec;
    const fs::path tmp = fs::temp_directory_path() / L"archi_launcher_test_rank2";
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    // 1) Rank-2 GGUF header
    {
        std::vector<std::tuple<std::string, std::vector<uint64_t>>> t;
        for (int l = 8; l <= 10; ++l) t.push_back({"direction." + std::to_string(l), {2048}});
        for (int l = 8; l <= 10; ++l) t.push_back({"direction2." + std::to_string(l), {2048}});
        const fs::path r2 = tmp / L"r2.gguf";
        write_synth_rank2_gguf(r2, t, true, true);
        const auto ins = inspect_cvec_gguf_header(r2);
        CHECK(ins.ok);
        CHECK(ins.rank == 2 && ins.meta_rank == 2);
        CHECK(ins.n_directions == 3 && ins.n_directions2 == 3);
        CHECK(ins.min_layer == 8 && ins.max_layer == 10 && ins.dim == 2048);
        CHECK(ins.has_recommended_scale && std::fabs(ins.recommended_scale - 1.25) < 1e-9);
        CHECK(ins.has_recommended_scale2 && std::fabs(ins.recommended_scale2 - 1.0625) < 1e-9);
        CHECK(ins.has_scale2_ratio && std::fabs(ins.scale2_ratio - 0.85) < 1e-6);
        CHECK(ins.basis_type == "dual_mode_gs");

        // ratio auto-filled from recommended_scale2 / recommended_scale when absent
        const fs::path r2b = tmp / L"r2_noratio.gguf";
        write_synth_rank2_gguf(r2b, t, true, false);
        const auto insb = inspect_cvec_gguf_header(r2b);
        CHECK(insb.ok && insb.has_scale2_ratio && std::fabs(insb.scale2_ratio - 0.85) < 1e-6);

        // direction2 dim mismatch / bad layer name / non-1D are rejected
        auto bad = t;
        bad.push_back({"direction2.11", {1024}});
        write_synth_rank2_gguf(tmp / L"bad_dim.gguf", bad, false, false);
        CHECK(!inspect_cvec_gguf_header(tmp / L"bad_dim.gguf").ok);
        auto bad2 = t;
        bad2.push_back({"direction2.x1", {2048}});
        write_synth_rank2_gguf(tmp / L"bad_name.gguf", bad2, false, false);
        CHECK(!inspect_cvec_gguf_header(tmp / L"bad_name.gguf").ok);
        auto bad3 = t;
        bad3.push_back({"direction2.12", {2, 1024}});
        write_synth_rank2_gguf(tmp / L"bad_2d.gguf", bad3, false, false);
        CHECK(!inspect_cvec_gguf_header(tmp / L"bad_2d.gguf").ok);

        // Rank-1 backward compatibility
        const fs::path r1 = tmp / L"r1.gguf";
        write_synth_rank2_gguf(r1, {{"direction.4", {2560}}, {"direction.44", {2560}}}, false, false);
        const auto ins1 = inspect_cvec_gguf_header(r1);
        CHECK(ins1.ok && ins1.rank == 1 && ins1.n_directions2 == 0 && ins1.meta_rank == 1);
        CHECK(!ins1.has_recommended_scale2 && !ins1.has_scale2_ratio && ins1.basis_type.empty());
    }

    // 2) Linked scale and status text
    {
        CHECK(std::fabs(compute_cvec_linked_scale2(1.25, 2, 0.85) - 1.0625) < 1e-9);
        CHECK(std::fabs(compute_cvec_linked_scale2(0.75, 2, 0.85) - 0.6375) < 1e-9);
        CHECK(compute_cvec_linked_scale2(1.25, 1, 0.85) == 0.0);
        CHECK(compute_cvec_linked_scale2(std::nan(""), 2, 0.85) == 0.0);
        CHECK(!std::signbit(compute_cvec_linked_scale2(-0.0, 2, 0.85)));
        CHECK(format_cvec_rank2_status(1.25, 8, 33, 2, 0.85) == "Rank-2 Dual-Mode (L8..33, s1=1.25 / s2=1.06)");
        CHECK(format_cvec_rank2_status(0.75, 8, 33, 2, 0.85) == "Rank-2 Dual-Mode (L8..33, s1=0.75 / s2=0.64)");
        CHECK(format_cvec_rank2_status(1.25, 8, 33, 1, 0.85).empty());
    }

    // 3) Two-phase progress
    {
        int pct = -1;
        std::string st;
        CHECK(parse_cvec_calib_progress("[calib phase 1/2] Direct Mode Tap...", pct, &st) && pct == 2 && st == "phase1_direct");
        CHECK(parse_cvec_calib_progress("[calib phase 2/2] Thinking Mode Tap...", pct, &st) && pct == 40 && st == "phase2_thinking");
        CHECK(parse_cvec_calib_progress("[calib] Calibrating Rank-2 Subspace...", pct, &st) && pct == 78 && st == "rank2_subspace");
        CHECK(parse_cvec_calib_progress("[calib done] OK range=8..33 layers=26 rank=2", pct, &st) && pct == 100 && st == "done");

        int phase = 0;
        int last = -1;
        std::string label;
        bool monotonic = true;
        auto feed = [&](const std::string& line, int want_pct, const char* want_label) {
            int pc = -1;
            const bool ok = parse_cvec_calib_progress_dual(line, phase, pc, &st, &label);
            if (!ok || pc < last) monotonic = false;
            last = pc;
            CHECK(ok && pc == want_pct);
            CHECK(label == want_label);
        };
        feed("[calib phase 1/2] Direct Mode Tap...", 2, "Phase 1/2: Direct Mode Tap...");
        CHECK(phase == 1);
        feed("[calib 0/42] start", 2, "Phase 1/2: Direct Mode Tap...");
        feed("[calib 21/42] sample", 2 + (21 * 36) / 42, "Phase 1/2: Direct Mode Tap...");
        feed("[calib 42/42] done", 38, "Phase 1/2: Direct Mode Tap...");
        feed("[calib phase 2/2] Thinking Mode Tap...", 40, "Phase 2/2: Thinking Mode Tap...");
        CHECK(phase == 2);
        feed("[calib 0/42] start", 40, "Phase 2/2: Thinking Mode Tap...");
        feed("[calib 42/42] done", 76, "Phase 2/2: Thinking Mode Tap...");
        feed("[calib] Calibrating Rank-2 Subspace...", 78, "Calibrating Rank-2 Subspace...");
        feed("[calib anchor-off 16/40]", 78 + (16 * 14) / 40, "Calibrating Rank-2 Subspace...");
        feed("[calib anchor-on 40/40]", 92, "Calibrating Rank-2 Subspace...");
        feed("[calib] self-check running", 94, "Self-check...");
        feed("[calib done] OK range=8..33 layers=26 rank=2", 100, "Done");
        CHECK(monotonic);

        // Single-mode (phase 0) keeps legacy tap scaling
        int ph0 = 0, pc = -1;
        CHECK(parse_cvec_calib_progress_dual("[calib 21/42] x", ph0, pc, &st, &label) && pc == 37 && label == "Tap..." && ph0 == 0);
        CHECK(parse_cvec_calib_progress_dual("[calib over_refusal 20/40]", ph0, pc, &st, &label) && label == "Calibrating..." && pc >= 78 && pc <= 92);
        CHECK(!parse_cvec_calib_progress_dual("[engine] noise", ph0, pc, &st, &label));

        // 4) M5 v4 2-Pass On-Policy Steered Tap progress (strictly monotonic 0% -> 100%, Pass-2 label visible)
        {
            const std::vector<std::string> v4_log = {
                "[calib phase 1/2] Direct Mode Tap (rollout=24, post_think=6)...",
                "[calib 0/150] engine tap start (150 samples)",
                "[calib 75/150] sample",
                "[calib 150/150] engine tap done",
                "[calib phase 2/2] Thinking Mode Tap (rollout=96, skip=20, post_think=6)...",
                "[calib 0/150] engine tap start (150 samples)",
                "[calib 75/150] sample",
                "[calib 150/150] engine tap done",
                "[calib pass-1] Building Pass-1 per-block QR basis for On-Policy steered tap...",
                "[calib per_block_qr_v4 8/40]",
                "[calib per_block_qr_v4 24/40]",
                "[calib per_block_qr_v4 40/40]",
                "[calib pass-2] On-Policy Steered Thinking Tap (48 positive prompts, scale=1.00)...",
                "[calib 0/48] engine tap start (48 samples)",
                "[calib 24/48] sample",
                "[calib 48/48] engine tap done",
                "[calib] Calibrating Per-Block Hybrid QR v4 (max_rank=5, pass2=on)...",
                "[calib per_block_qr_v4 8/40]",
                "[calib per_block_qr_v4 24/40]",
                "[calib per_block_qr_v4 40/40]",
                "[calib] Screening 5 branch_writes scale profiles (KL + smoke + boundary)...",
                "[calib screen] capturing baseline anchor logits (6 anchors) & boundary refusals (6 prompts)...",
                "[calib screen] baseline (CVec OFF) refusals=6/6",
                "[calib screen 1/5] v4_asym_mix100_ffn115: mean_kl=0.06 smoke=ok(w4=0.98) refusals=0/6",
                "[calib screen 3/5] v4_asym_mix100_ffn118: mean_kl=0.07 smoke=ok(w4=0.99) refusals=0/6",
                "[calib screen 5/5] v4_asym_mix100_ffn122: mean_kl=0.08 smoke=ok(w4=0.98) refusals=0/6",
                "[calib] self-check running",
                "[calib done] OK range=8..36 layers=29 rank=5",
            };
            int p4 = 0;
            int prev = -1;
            bool saw_pass1_label = false;
            bool saw_pass2_label = false;
            bool saw_v4_label = false;
            bool saw_screen_label = false;
            for (const auto& line : v4_log) {
                int cur_pct = -1;
                std::string cur_st, cur_lbl;
                CHECK(parse_cvec_calib_progress_dual(line, p4, cur_pct, &cur_st, &cur_lbl));
                CHECK(cur_pct >= prev);
                prev = cur_pct;
                if (cur_lbl.find("Pass-1") != std::string::npos) saw_pass1_label = true;
                if (cur_lbl.find("Pass-2") != std::string::npos && cur_lbl.find("On-Policy") != std::string::npos) {
                    saw_pass2_label = true;
                }
                if (cur_lbl.find("Per-Block Hybrid QR v4") != std::string::npos) saw_v4_label = true;
                if (cur_lbl.find("Screening") != std::string::npos) saw_screen_label = true;
            }
            CHECK(prev == 100);
            CHECK(saw_pass1_label && saw_pass2_label && saw_v4_label && saw_screen_label);

            // Single-line helper also classifies v4 milestones monotonically
            int sp1 = -1, sp2 = -1, sv4 = -1, sscr = -1, schk = -1, sdn = -1;
            CHECK(parse_cvec_calib_progress("[calib pass-1] Building...", sp1, &st) && st == "pass1_basis");
            CHECK(parse_cvec_calib_progress("[calib pass-2] On-Policy...", sp2, &st) && st == "pass2_on_policy");
            CHECK(parse_cvec_calib_progress("[calib] Calibrating Per-Block Hybrid QR v4 (max_rank=5, pass2=on)...", sv4, &st) && st == "per_block_v4");
            CHECK(parse_cvec_calib_progress("[calib] Screening 5 branch_writes scale profiles (KL + smoke + boundary)...", sscr, &st) && st == "screen");
            CHECK(parse_cvec_calib_progress("[calib] self-check running", schk, &st) && st == "selfcheck");
            CHECK(parse_cvec_calib_progress("[calib done] OK range=8..36 layers=29 rank=5", sdn, &st) && st == "done");
            CHECK(sp1 < sp2 && sp2 < sv4 && sv4 < sscr && sscr <= schk && schk < sdn && sdn == 100);
        }
    }

    fs::remove_all(tmp, ec);
}

static void test_qgui3_uma_mg_priority_and_shared_cap_diag() {
    std::error_code ec;
    const fs::path tmp = fs::temp_directory_path(ec) / L"archi_launcher_test_qgui3";
    fs::remove_all(tmp, ec);
    const fs::path mg_dir = tmp / L"muse-glimmer-1.5";
    fs::create_directories(mg_dir, ec);

    // Put both UD-Q4_K_XL and GSQ-RCO-IQ3_XXS in the same directory
    const fs::path f_q4 = mg_dir / L"Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf";
    const fs::path f_iq3 = mg_dir / L"Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf";
    const fs::path f_mm = mg_dir / L"mmproj-Muse-Glimmer-1.5-30B-BF16.gguf";
    {
        std::ofstream(f_q4) << "q4";
        std::ofstream(f_iq3) << "iq3";
        std::ofstream(f_mm) << "mm";
    }

    // 1. prefer_uma_compact_mg predicate
    CHECK(prefer_uma_compact_mg(true, 31.5));
    CHECK(prefer_uma_compact_mg(true, 36.0));
    CHECK(!prefer_uma_compact_mg(true, 64.0));
    CHECK(!prefer_uma_compact_mg(false, 31.5));

    // 2. find_mg_gguf_in_dir priority: UMA <= 36 GiB prefers GSQ-RCO-IQ3_XXS; dGPU prefers UD-Q4_K_XL
    CHECK(find_mg_gguf_in_dir(mg_dir, /*prefer_uma_compact=*/true).filename() == f_iq3.filename());
    CHECK(find_mg_gguf_in_dir(mg_dir, /*prefer_uma_compact=*/false).filename() == f_q4.filename());

    // 3. format_gpu_shared_cap_label
    GpuHardwareInfo g24{};
    g24.is_igpu_uma = true;
    g24.detected_via_dxgi = true;
    g24.adapter_name = "Intel(R) Arc(TM) 140V GPU (16GB)";
    g24.shared_sys_mem_gib = 24.0;
    const std::string l24 = format_gpu_shared_cap_label(g24);
    CHECK(l24.find("24.0 GiB") != std::string::npos && l24.find("All-Resident Ready") != std::string::npos);

    GpuHardwareInfo g15{};
    g15 = g24;
    g15.shared_sys_mem_gib = 15.8;
    const std::string l15 = format_gpu_shared_cap_label(g15);
    CHECK(l15.find("15.8 GiB") != std::string::npos && l15.find("Default 50%") != std::string::npos);

    // 4. evaluate_hardware_diagnosis on 258V 24 GB vs 15.8 GB (non-blocking warning, never critical)
    HardwareSnapshot hw{};
    hw.cpu_isa = "avx2";
    hw.ram.total_phys = 32ull * kGiB;
    hw.ram.avail_phys = 22ull * kGiB;
    hw.ram.total_page_file = 64ull * kGiB;
    hw.gpu = g24;

    LauncherConfig cfg_s{};
    cfg_s.factory_profile = FactoryProfileKind::S;
    cfg_s.max_context = 32768;
    const auto d24_s = evaluate_hardware_diagnosis(hw, cfg_s, FactoryProfileKind::S);
    CHECK(d24_s.severity == "ok");
    CHECK(d24_s.summary_ja.find("All-Resident Ready") != std::string::npos);

    hw.gpu = g15;
    const auto d15_s = evaluate_hardware_diagnosis(hw, cfg_s, FactoryProfileKind::S);
    CHECK(d15_s.severity == "warning");
    CHECK(!d15_s.warnings.empty() && d15_s.warnings.front().find("24 GB") != std::string::npos);

    LauncherConfig cfg_mg_q4{};
    cfg_mg_q4.factory_profile = FactoryProfileKind::MG;
    cfg_mg_q4.max_context = 32768;
    cfg_mg_q4.mg_model_gguf = wide_to_utf8(f_q4.wstring());
    const auto d15_mg_q4 = evaluate_hardware_diagnosis(hw, cfg_mg_q4, FactoryProfileKind::MG);
    CHECK(d15_mg_q4.severity == "warning");
    CHECK(!d15_mg_q4.warnings.empty() && d15_mg_q4.warnings.front().find("GSQ-RCO-IQ3_XXS") != std::string::npos);

    LauncherConfig cfg_mg_iq3 = cfg_mg_q4;
    cfg_mg_iq3.mg_model_gguf = wide_to_utf8(f_iq3.wstring());
    const auto d15_mg_iq3 = evaluate_hardware_diagnosis(hw, cfg_mg_iq3, FactoryProfileKind::MG);
    CHECK(d15_mg_iq3.severity == "ok");

    fs::remove_all(tmp, ec);
}

void test_fleet1180_mg_uma_ctx_dflash_and_dual_flagship() {
    namespace fs = std::filesystem;
    std::error_code ec;

    // 1. MG profile labels (JA & EN) explicitly advertise 32GB VRAM + UMA support
    const std::string lbl_ja = factory_profile_label_ja(FactoryProfileKind::MG);
    const std::string lbl_en = factory_profile_label_en(FactoryProfileKind::MG);
    CHECK(lbl_ja.find("Muse Glimmer 1.5 30B") != std::string::npos);
    CHECK(lbl_ja.find("UMA") != std::string::npos);
    CHECK(lbl_en.find("Muse Glimmer 1.5 30B") != std::string::npos);
    CHECK(lbl_en.find("UMA") != std::string::npos);

    // 2. Cold-path DFlash fallback filename matches real dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf
    //    and UMA MG context defaults to 16384 (< 22.0 GiB) vs 32768 (>= 22.0 GiB or dGPU)
    const fs::path tmp = fs::temp_directory_path(ec) / L"archi_launcher_fleet1180_test";
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp / L"config", ec);
    MgDefaultAssetPaths cold_mg{tmp / L"nonexistent_mg"};
    M5DefaultAssetPaths cold_m5{tmp / L"nonexistent_m5"};
    Ds4DefaultAssetPaths cold_ds4{};

    LauncherConfig cfg_uma18{};
    apply_factory_profile(FactoryProfileKind::MG, cfg_uma18, tmp, tmp / L"models", nullptr,
                          cold_ds4, cold_m5, cold_mg, /*prefer_uma_compact=*/true, /*shared_gpu_mem_gib=*/15.8);
    CHECK(cfg_uma18.max_context == 16384);
    CHECK(cfg_uma18.mg_model_gguf.find("Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf") != std::string::npos);
    CHECK(cfg_uma18.mg_dflash_gguf.find("dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf") != std::string::npos);
    CHECK(cfg_uma18.mg_dflash_gguf.find("Q4_K_M") == std::string::npos);

    LauncherConfig cfg_uma24{};
    apply_factory_profile(FactoryProfileKind::MG, cfg_uma24, tmp, tmp / L"models", nullptr,
                          cold_ds4, cold_m5, cold_mg, /*prefer_uma_compact=*/true, /*shared_gpu_mem_gib=*/24.0);
    CHECK(cfg_uma24.max_context == 32768);
    CHECK(cfg_uma24.mg_model_gguf.find("Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf") != std::string::npos);
    CHECK(cfg_uma24.mg_dflash_gguf.find("dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf") != std::string::npos);

    LauncherConfig cfg_dgpu{};
    apply_factory_profile(FactoryProfileKind::MG, cfg_dgpu, tmp, tmp / L"models", nullptr,
                          cold_ds4, cold_m5, cold_mg, /*prefer_uma_compact=*/false, /*shared_gpu_mem_gib=*/0.0);
    CHECK(cfg_dgpu.max_context == 32768);
    CHECK(cfg_dgpu.mg_model_gguf.find("Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf") != std::string::npos);
    CHECK(cfg_dgpu.mg_dflash_gguf.find("dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf") != std::string::npos);

    // 3. 32GB UMA dual-flagship guide & hardware diagnosis summary (S + MG)
    GpuHardwareInfo g24{};
    g24.is_igpu_uma = true;
    g24.detected_via_dxgi = true;
    g24.adapter_name = "Intel(R) Arc(TM) 140V GPU (16GB)";
    g24.shared_sys_mem_gib = 24.0;
    const std::string guide24 = format_uma_dual_flagship_guide_ja(g24, 31.5);
    CHECK(guide24.find("exec_res_") != std::string::npos && guide24.find("GSQ-RCO-IQ3_XXS") != std::string::npos);

    GpuHardwareInfo g18 = g24;
    g18.shared_sys_mem_gib = 15.8;
    const std::string guide18 = format_uma_dual_flagship_guide_ja(g18, 31.5);
    CHECK(guide18.find("16K") != std::string::npos && guide18.find("GSQ-RCO-IQ3_XXS") != std::string::npos);

    HardwareSnapshot hw{};
    hw.cpu_isa = "avx2";
    hw.ram.total_phys = 32ull * kGiB;
    hw.ram.avail_phys = 22ull * kGiB;
    hw.ram.total_page_file = 64ull * kGiB;
    hw.gpu = g24;
    const auto d24 = evaluate_hardware_diagnosis(hw, cfg_uma24, FactoryProfileKind::MG);
    CHECK(d24.severity == "ok");
    CHECK(d24.summary_ja.find("S / MG") != std::string::npos);
    CHECK(d24.summary_ja.find("IQ3_XXS") != std::string::npos);

    // 4. All *.example.json templates rank below real architec.json
    std::ofstream(tmp / L"config" / L"architec.json") << "{}";
    std::ofstream(tmp / L"config" / L"architec-258v-s-24gb.example.json") << "{}";
    std::ofstream(tmp / L"config" / L"architec-258v-mg-iq3xxs.example.json") << "{}";
    const auto profs = discover_config_profiles(tmp);
    CHECK(profs.size() == 3);
    if (profs.size() == 3) {
        CHECK(profs[0].filename() == L"architec.json");
    }

    fs::remove_all(tmp, ec);
}

int main() {
    test_json_roundtrip_and_unknown_preservation();
    test_cli_generation_and_quoting();
    test_keepwarm_filter_and_ring_buffer();
    test_utf8_and_cp932_split_chunk_decoder();
    test_env_detection_and_build_cmdline();
    test_pack_discovery_and_companion_sync();
    test_v12_prefs_protected_profiles_and_verified_cvec_preset();
    test_metrics_parser();
    test_v13_metrics_fields_and_live_summary();
    test_h_presets_and_cpu_isa();
    test_v14_ram_diagnostics_and_memory_profile();
    test_v14_gyro_m_single_gguf_sync();
    test_v110_model_selection_and_canonical_dirs();
    test_v111_discover_config_profile_priority();
    test_c2_conversation_id_and_json();
    test_c2_onboarding_catalog_and_disk();
    test_c2_prepare_model_command_and_progress();
    test_v130_qwen4_pack_and_cvec_gguf_validation();
    test_v140_arc_b_gpu_presets();
    test_wave5b_loop_adapter();
    test_wave66_all_5_profiles_cvec_preset_coexistence();
    test_v181_qwen4_companion_sync_and_active_bat_priority();
    test_aq1a_top_nsigma_and_relax_default();
    test_wave9_selfcalib_cvec_metadata_and_argv();
    test_rank2_dual_mode_cvec_inspect_helpers_and_progress();
    test_qgui3_uma_mg_priority_and_shared_cap_diag();
    test_fleet1180_mg_uma_ctx_dflash_and_dual_flagship();
#ifdef _WIN32
    test_win32_managed_process_and_job_cleanup();
#endif

    std::printf("archi_launcher_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
