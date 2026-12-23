// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Standalone pure-MIT unit tests for ArcHitecture-M5 (Mistral 5 Nano Preview MXFP4)
// launcher integration. Covers:
//  (1) architec-m5.example.json round-trip (--model, --pack-cache, --trunk-precision fp8,
//      --vram-min-free-mib 1250, --prefill-chunk 512, --max-think-frac 0.75, default_reasoning_effort,
//      ready_timeout_s >= 900, Language Guard forced OFF, Vision stripped)
//  (2) FactoryProfileKind::M5 expansion, ID parsing, and read-only protection
//  (3) 2-tier Personal -> Factory expert profile JSON resolution (STRP .bin rejected)
//  (4) --pack-cache safety policy (existing / NVMe >= 110 GiB / low free / SATA / disabled)
//  (5) 3072d L4..35 ControlVector eligibility & build_cvec_calibrate_argv (--model-family m5)
//  (6) Hardware diagnosis (RAM < 48 GiB / VRAM < 28 GiB / iGPU UMA / SATA / ctx > 32K vs OK)
//  (7) Round-trip profile transitions: H -> M5 -> H, X -> M5 -> X, S -> M5 -> S

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "launcher/env_detector.hpp"
#include "launcher/launcher_config.hpp"
#include "m5/runtime/m5_spec_drafter.hpp"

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

void write_text(const fs::path& p, const std::string& body) {
    std::error_code ec;
    if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(body.data(), static_cast<std::streamsize>(body.size()));
}

void write_dummy_pack(const fs::path& dir, const std::string& shard0_name = "", const std::string& arch = "") {
    write_text(dir / L"dense.bin", "DENSE");
    write_text(dir / L"experts.bin", "EXPERTS");
    fs::create_directories(dir / L"tokenizer");
    if (!shard0_name.empty()) {
        std::string j = "{\"shards\":[{\"name\":\"" + shard0_name + "\"}]";
        if (!arch.empty()) j += ",\"architecture\":\"" + arch + "\"";
        j += "}\n";
        write_text(dir / L"experts.bin.src.json", j);
    }
}

fs::path make_temp_dir(const wchar_t* tag) {
    std::error_code ec;
    fs::path tmp = fs::temp_directory_path(ec) / (std::wstring(L"archi_m5_launcher_test_") + tag);
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    return tmp;
}

std::wstring join_argv(const std::vector<std::wstring>& argv) {
    std::wstring out;
    for (const auto& a : argv) out += a + L" ";
    return out;
}

void test_m5_json_roundtrip_and_cli_argv(const fs::path& root) {
    const std::string raw = R"({
  "exe": "bin/architec-m5.exe",
  "cwd": ".",
  "protocol": "mistral5",
  "tokenizer": "data/models/nemochonk_mxfp4/tokenizer",
  "model_name": "architec-m5-nemochonk",
  "host": "127.0.0.1",
  "port": 8080,
  "keepwarm": 25,
  "default_temperature": 1.0,
  "default_reasoning_effort": "none",
  "max_think_frac": 0.75,
  "ready_timeout_s": 900,
  "args": [
    "--model", "data/models/nemochonk_mxfp4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf",
    "--max-context", "32768",
    "--trunk-precision", "fp8",
    "--vram-min-free-mib", "1250",
    "--prefill-chunk", "512",
    "--max-think-frac", "0.75",
    "--expert-profile", "assets/m5-expert-profile-factory.json",
    "--pack-cache", "data/models/nemochonk_mxfp4/m5_v3_fastload.pack",
    "--kv", "int8",
    "--spec", "4"
  ],
  "vision": { "exe": "bin/architec-vision.exe", "mmproj": "bad.gguf", "model": "bad.gguf" },
  "lang_guard": { "enabled": true, "mode": "ja" },
  "expert_profile_save": "data/expert_profile_learned.bin",
  "conversation_save": "data/conversations"
})";

    LauncherConfig cfg;
    std::string err;
    CHECK(load_config_from_json_string(raw, cfg, &err));
    CHECK(is_m5_config_hint(cfg));
    CHECK(cfg.exe == "bin/architec-m5.exe");
    CHECK(cfg.protocol == "mistral5");
    CHECK(cfg.m5_model_gguf == "data/models/nemochonk_mxfp4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf");
    CHECK(cfg.pack_cache == "data/models/nemochonk_mxfp4/m5_v3_fastload.pack");
    CHECK(cfg.default_reasoning_effort == "none");
    CHECK(std::fabs(cfg.max_think_frac - 0.75) < 1e-6);
    CHECK(cfg.ready_timeout_s == 900);

    cfg.loop_adapter = "models/loop_adapter/loop_sidecar.safetensors";
    cfg.loop_mode = "auto";
    cfg.lang_guard_enabled = true;
    cfg.lang_guard_mode = "ja";

    const fs::path saved = root / L"m5-rt.json";
    CHECK(save_config_file(saved, cfg, &err));

    LauncherConfig rt;
    CHECK(load_config_file(saved, rt, &err));
    CHECK(rt.raw_json.find("vision") == nullptr);
    CHECK(rt.raw_json.find("expert_profile_save") == nullptr);
    CHECK(rt.raw_json.find("conversation_save") == nullptr);
    CHECK(rt.lang_guard_enabled == false);
    CHECK(rt.lang_guard_mode == "off");
    CHECK(rt.loop_adapter.empty());
    CHECK(rt.default_reasoning_effort == "none");
    CHECK(rt.ready_timeout_s == 900);

    const JsonValue* rt_args = rt.raw_json.find("args");
    CHECK(rt_args && rt_args->is_array());
    if (rt_args) {
        CHECK(get_arg_flag(*rt_args, "--model") == cfg.m5_model_gguf);
        CHECK(get_arg_flag(*rt_args, "--pack-cache") == cfg.pack_cache);
        CHECK(get_arg_flag(*rt_args, "--trunk-precision") == "fp8");
        CHECK(get_arg_flag(*rt_args, "--vram-min-free-mib") == "1250");
        CHECK(get_arg_flag(*rt_args, "--prefill-chunk") == "512");
        CHECK(get_arg_flag(*rt_args, "--max-think-frac") == "0.75");
        CHECK(get_arg_flag(*rt_args, "--max-context") == "32768");
        CHECK(get_arg_flag(*rt_args, "--expert-profile") == "assets/m5-expert-profile-factory.json");
        CHECK(get_arg_flag(*rt_args, "--kv").empty());
        CHECK(get_arg_flag(*rt_args, "--spec").empty());
        CHECK(get_arg_flag(*rt_args, "--loop-adapter").empty());
    }

    // Disabling pack cache removes --pack-cache cleanly.
    rt.m5_pack_cache_disabled = true;
    const JsonValue no_pc = apply_config_to_json(rt);
    const JsonValue* no_pc_args = no_pc.find("args");
    CHECK(no_pc_args && get_arg_flag(*no_pc_args, "--pack-cache").empty());

    // build_server_argv forces --lang-guard off and emits --default-reasoning-effort + --max-think-frac.
    const std::wstring cmd = join_argv(build_server_argv(L"python.exe", L"own/serve/server.py", saved.wstring(), cfg));
    CHECK(cmd.find(L"--lang-guard off ") != std::wstring::npos);
    CHECK(cmd.find(L"--default-reasoning-effort none ") != std::wstring::npos);
    CHECK(cmd.find(L"--max-think-frac 0.75 ") != std::wstring::npos);
}

void test_m5_two_tier_profile_and_pack_cache_policy(const fs::path& root) {
    const fs::path mdir = root / L"models" / L"nemochonk_mxfp4";
    fs::create_directories(mdir / L"tokenizer");
    write_text(mdir / L"NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf", "GGUF");
    const fs::path fac = root / L"assets" / L"m5-expert-profile-factory.json";
    write_text(fac, "{\"architecture\":\"nemochonk\",\"layers\":{\"3\":[10,20]}}\n");

    LauncherConfig cfg;
    cfg.cwd = wide_to_utf8(root.wstring());

    // 1. Only Factory exists -> resolves to Factory.
    const M5ExpertProfileResolution r_fac = resolve_m5_expert_profile(cfg, mdir, root);
    CHECK(!r_fac.path.empty());
    CHECK(r_fac.is_personal == false);
    CHECK(r_fac.path.filename() == L"m5-expert-profile-factory.json");

    // 2. STRP .bin configured -> ignored, falls back to Factory JSON.
    const fs::path bad_strp = root / L"data" / L"expert-profile.bin";
    write_text(bad_strp, "STRP01234567890123456789");
    cfg.expert_profile = wide_to_utf8(bad_strp.wstring());
    const M5ExpertProfileResolution r_strp = resolve_m5_expert_profile(cfg, mdir, root);
    CHECK(r_strp.is_personal == false);
    CHECK(r_strp.path.filename() == L"m5-expert-profile-factory.json");

    // 3. Personal JSON placed next to model -> overrides Factory.
    cfg.expert_profile.clear();
    const fs::path per = mdir / L"m5_expert_profile.json";
    write_text(per, "{\"architecture\":\"nemochonk\",\"layers\":{\"3\":[99,1]}}\n");
    const M5ExpertProfileResolution r_per = resolve_m5_expert_profile(cfg, mdir, root);
    CHECK(r_per.is_personal == true);
    CHECK(r_per.path.filename() == L"m5_expert_profile.json");

    // 4. --pack-cache safety policy
    const auto d_exist = evaluate_m5_pack_cache_policy(mdir, false, true, true, false, 10.0);
    CHECK(d_exist.use_pack_cache && d_exist.existing_cache);
    const auto d_ok = evaluate_m5_pack_cache_policy(mdir, false, false, true, false, 120.0);
    CHECK(d_ok.use_pack_cache && !d_ok.existing_cache);
    const auto d_low = evaluate_m5_pack_cache_policy(mdir, false, false, true, false, 50.0);
    CHECK(!d_low.use_pack_cache);
    const auto d_sata = evaluate_m5_pack_cache_policy(mdir, false, false, true, true, 500.0);
    CHECK(!d_sata.use_pack_cache);
    const auto d_off = evaluate_m5_pack_cache_policy(mdir, true, true, true, false, 500.0);
    CHECK(!d_off.use_pack_cache);
}

void test_m5_factory_cvec_hwdiag_and_transitions(const fs::path& root) {
    const fs::path bin_dir = root / L"bin";
    write_text(bin_dir / L"architec.exe", "MZ");
    write_text(bin_dir / L"architec-q4.exe", "MZ");
    write_text(bin_dir / L"architec-ds4.exe", "MZ");
    write_text(bin_dir / L"architec-m5.exe", "MZ");
    write_text(bin_dir / L"architec-vision.exe", "MZ");
    write_text(bin_dir / L"architec-ds4-vision.exe", "MZ");

    const fs::path p_h = root / L"models" / L"packs" / L"ud_iq4_xs";
    const fs::path p_s = root / L"models" / L"packs" / L"qwen4_35b_a3b_ud_iq4_xs";
    const fs::path p_x = root / L"ds4_root" / L"pack_iq1s_p320";
    const fs::path p_m5 = root / L"models" / L"nemochonk_mxfp4";
    write_dummy_pack(p_h, "Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf");
    write_dummy_pack(p_s, "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf");
    write_dummy_pack(p_x, "DeepSeek-V4.1-Flash-1214-IQ1_S-00001-of-00006.gguf", "deepseek41");
    fs::create_directories(p_m5 / L"tokenizer");
    write_text(p_m5 / L"NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf", "GGUF");
    write_text(p_m5 / L"m5_v3_fastload.pack", "ARCHIM5P");
    write_text(root / L"assets" / L"m5-expert-profile-factory.json", "{\"layers\":{\"3\":[1]}}\n");

    // Factory IDs & protection
    CHECK(parse_factory_profile_id("M5") == FactoryProfileKind::M5);
    CHECK(parse_factory_profile_id("nemochonk") == FactoryProfileKind::M5);
    CHECK(factory_profile_id(FactoryProfileKind::M5) == "M5");
    CHECK(sanitize_personal_profile_name("m5").empty());
    CHECK(is_protected_factory_or_prod_path(root / L"config" / L"profiles" / L"m5.json"));

    // apply_factory_profile(M5)
    LauncherConfig cfg;
    cfg.exe = wide_to_utf8((bin_dir / L"architec.exe").wstring());
    cfg.vision_exe = wide_to_utf8((bin_dir / L"architec-vision.exe").wstring());
    apply_factory_profile(FactoryProfileKind::M5, cfg, root);
    CHECK(cfg.factory_profile == FactoryProfileKind::M5);
    CHECK(cfg.protocol == "mistral5");
    CHECK(cfg.model_name == "architec-m5-nemochonk");
    CHECK(cfg.max_context == 32768);
    CHECK(cfg.lang_guard_enabled == false);
    CHECK(cfg.cvec_layer_start == 1 && cfg.cvec_layer_end == 39);
    CHECK(fs::path(utf8_to_wide(cfg.exe)).filename() == L"architec-m5.exe");
    CHECK(resolve_vision_exe_for_pack(bin_dir / L"architec-vision.exe", cfg, root).empty());
    CHECK(cfg.pack_cache.find("m5_v3_fastload.pack") != std::string::npos);

    // ControlVector 3072d L1..39 (40 trunk layers 0..39) + calibrate_cvec argv (v3 rollout + Rank-4 + branch_writes)
    // Isolate pack_dir to the test temp pack so host X:\models\nemochonk legacy GGUF metadata cannot leak into the default-range check.
    LauncherConfig cfg_iso = cfg;
    cfg_iso.pack_dir = wide_to_utf8(p_m5.wstring());
    cfg_iso.m5_model_gguf = wide_to_utf8((p_m5 / L"NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf").wstring());
    const VerifiedCvecPreset cvp = detect_verified_cvec_preset(cfg_iso, root);
    CHECK(cvp.eligible == true);
    CHECK(cvp.kind == VerifiedModelKind::VerifiedMistral5Normal);
    CHECK(cvp.expected_dim == 3072);
    CHECK(cvp.layer_start == 1 && cvp.layer_end == 39);
    const fs::path cvec_out = build_cvec_selfcalib_output_path(root / L"models", root, cfg, "over_refusal");
    CHECK(cvec_out.filename() == L"m5-3072d-selfcalib-over_refusal.gguf");

    CvecCalibParams cp;
    cp.python_exe = L"python.exe";
    cp.script_path = root / L"tools" / L"calibrate_cvec.py";
    cp.engine_exe = bin_dir / L"architec-m5.exe";
    cp.root_dir = root;
    cp.cfg = cfg;
    cp.preset = "over_refusal";
    cp.is_igpu_uma = false;
    cp.output_gguf = cvec_out;
    const std::wstring cal_cmd = join_argv(build_cvec_calibrate_argv(cp));
    CHECK(cal_cmd.find(L"--model-family m5 ") != std::wstring::npos);
    CHECK(cal_cmd.find(L"--preset over_refusal ") != std::wstring::npos);
    CHECK(cal_cmd.find(L"--tap-rollout 24 ") != std::wstring::npos);
    CHECK(cal_cmd.find(L"--tap-rollout-thinking 96 ") != std::wstring::npos);
    CHECK(cal_cmd.find(L"--tap-skip-thinking 20 ") != std::wstring::npos);
    CHECK(cal_cmd.find(L"--tap-post-think 6 ") != std::wstring::npos);
    CHECK(cal_cmd.find(L"--rank auto ") != std::wstring::npos);
    CHECK(cal_cmd.find(L"--basis-mode per-block-v4 ") != std::wstring::npos);
    CHECK(cal_cmd.find(L"--apply-target branch_writes ") != std::wstring::npos);
    CHECK(cal_cmd.find(L"--pass2-on-policy ") != std::wstring::npos);
    CHECK(cal_cmd.find(L"--max-pairs 48 ") != std::wstring::npos);
    CHECK(cal_cmd.find(L"--max-anchors 54 ") != std::wstring::npos);
    CHECK(cal_cmd.find(L"--smoke-max-new 96 ") != std::wstring::npos);
    CHECK(cal_cmd.find(L"--rank 4 ") == std::wstring::npos);
    CHECK(cal_cmd.find(L"--max-pairs 64 ") == std::wstring::npos);
    CHECK(cal_cmd.find(L"--max-anchors 32 ") == std::wstring::npos);
    CHECK(cal_cmd.find(L"--no-pass2-on-policy") == std::wstring::npos);
    CHECK(cal_cmd.find(L"--extra-arg=--trunk-precision ") != std::wstring::npos);
    CHECK(cal_cmd.find(L"--extra-arg=--pack-cache ") != std::wstring::npos);

    // M5 dGPU composite uses --max-pairs 24 + --max-anchors 54 + per-block-v4 + --pass2-on-policy
    cp.preset = "composite";
    const std::wstring cal_comp = join_argv(build_cvec_calibrate_argv(cp));
    CHECK(cal_comp.find(L"--preset composite ") != std::wstring::npos);
    CHECK(cal_comp.find(L"--rank auto ") != std::wstring::npos);
    CHECK(cal_comp.find(L"--basis-mode per-block-v4 ") != std::wstring::npos);
    CHECK(cal_comp.find(L"--pass2-on-policy ") != std::wstring::npos);
    CHECK(cal_comp.find(L"--max-pairs 24 ") != std::wstring::npos);
    CHECK(cal_comp.find(L"--max-anchors 54 ") != std::wstring::npos);

    // M5 UMA iGPU degraded profile disables Pass-2 (--no-pass2-on-policy) and keeps bounded pair/anchor budgets
    cp.preset = "over_refusal";
    cp.is_igpu_uma = true;
    const std::wstring cal_uma = join_argv(build_cvec_calibrate_argv(cp));
    CHECK(cal_uma.find(L"--model-family m5 ") != std::wstring::npos);
    CHECK(cal_uma.find(L"--no-pass2-on-policy ") != std::wstring::npos);
    CHECK(cal_uma.find(L"--pass2-on-policy ") == std::wstring::npos);
    CHECK(cal_uma.find(L"--max-pairs 16 ") != std::wstring::npos);
    CHECK(cal_uma.find(L"--max-anchors 16 ") != std::wstring::npos);
    CHECK(cal_uma.find(L"--smoke-max-new 48 ") != std::wstring::npos);

    // Hardware diagnosis
    HardwareSnapshot hw_ok{};
    hw_ok.ram = {64ull * kGiB, 96ull * kGiB, 48ull * kGiB};
    hw_ok.gpu = {"Intel(R) Arc(TM) Pro B70", 32ull * kGiB, 32ull * kGiB, 32.0, 32.0, 0x8086, 0, false, true};
    hw_ok.primary_drive = {"X:\\", 250ull * kGiB, 1000ull * kGiB, 250.0, 1000.0, 1, 1, "NVMe", true, false, true};
    CHECK(evaluate_hardware_diagnosis(hw_ok, cfg, FactoryProfileKind::M5).severity == "ok");

    HardwareSnapshot hw_low = hw_ok;
    hw_low.ram = {32ull * kGiB, 64ull * kGiB, 24ull * kGiB};
    hw_low.gpu.dedicated_vram_gib = 16.0;
    CHECK(evaluate_hardware_diagnosis(hw_low, cfg, FactoryProfileKind::M5).severity == "critical");

    // Round-trip transitions: M5 -> H -> M5 -> X -> M5 -> S -> M5
    auto switch_to = [&](const fs::path& dir, const wchar_t* exp_exe) {
        cfg.pack_dir = wide_to_utf8(dir.wstring());
        std::vector<std::string> notes;
        sync_pack_companions(cfg, root, &notes);
        CHECK(fs::path(utf8_to_wide(cfg.exe)).filename() == exp_exe);
    };
    switch_to(p_h, L"architec.exe");
    CHECK(cfg.protocol.empty());
    switch_to(p_m5, L"architec-m5.exe");
    CHECK(cfg.protocol == "mistral5");
    switch_to(p_x, L"architec-ds4.exe");
    CHECK(cfg.protocol == "deepseek41");
    switch_to(p_m5, L"architec-m5.exe");
    switch_to(p_s, L"architec-q4.exe");
    CHECK(cfg.protocol.empty());
    switch_to(p_m5, L"architec-m5.exe");
}

static void write_minimal_cvec_gguf(const fs::path& path, uint32_t dim, uint32_t layer_start, uint32_t layer_end) {
    fs::create_directories(path.parent_path());
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    auto wr_u32 = [&](uint32_t v) { ofs.write(reinterpret_cast<const char*>(&v), 4); };
    auto wr_u64 = [&](uint64_t v) { ofs.write(reinterpret_cast<const char*>(&v), 8); };
    auto wr_str = [&](const std::string& s) {
        wr_u64(static_cast<uint64_t>(s.size()));
        ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
    };
    const uint64_t n_tensors = static_cast<uint64_t>(layer_end - layer_start + 1);
    ofs.write("GGUF", 4);
    wr_u32(3);          // version 3
    wr_u64(n_tensors);  // n_tensors
    wr_u64(1);          // n_kv: general.architecture = "controlvector"
    wr_str("general.architecture");
    wr_u32(8);          // GGUF_TYPE_STRING
    wr_str("controlvector");
    for (uint32_t l = layer_start; l <= layer_end; ++l) {
        wr_str("direction." + std::to_string(l));
        wr_u32(1);      // 1-D
        wr_u64(dim);
        wr_u32(0);      // F32
        wr_u64(0);      // offset
    }
    wr_u32(0);          // non-empty body
}

static void test_m5_external_default_path_and_cvec_hotfix(const fs::path& base) {
    // Root has NO M5 pack under <AppRoot>\models; M5 lives in an external directory (mirroring X:\models\nemochonk).
    const fs::path root = base / L"t4_ext_default";
    const fs::path ext_m5 = base / L"t4_ext_drive" / L"models" / L"nemochonk";
    const fs::path bin_dir = root / L"engine-v1140-test";
    const fs::path serve_dir = root / L"own-serve-v1140";
    fs::create_directories(root / L"models");
    fs::create_directories(bin_dir);
    fs::create_directories(serve_dir / L"own" / L"serve");
    fs::create_directories(serve_dir / L"tools");
    fs::create_directories(root / L"tools");
    fs::create_directories(ext_m5 / L"tokenizer");

    write_text(bin_dir / L"architec.exe", "MZ");
    write_text(bin_dir / L"architec-m5.exe", "MZ");
    write_text(serve_dir / L"own" / L"serve" / L"server.py", "# serve\n");
    write_text(serve_dir / L"tools" / L"calibrate_cvec.py", "# serve-v1140 calibrate\n");
    write_text(root / L"tools" / L"calibrate_cvec.py", "# root calibrate\n");
    write_text(ext_m5 / L"NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf", "GGUF");
    write_text(ext_m5 / L"m5_v3_fastload.pack", "ARCHIM5P");
    write_text(ext_m5 / L"m5_expert_profile.json", "{\"layers\":{\"3\":[1,2]}}\n");
    write_minimal_cvec_gguf(ext_m5 / L"m5_cvec_rank2.gguf", 3072u, 4u, 35u);
    write_minimal_cvec_gguf(ext_m5 / L"wrong_2560d.gguf", 2560u, 4u, 44u);

    M5DefaultAssetPaths m5_defs;
    m5_defs.model_dir = ext_m5;

    // 1. discover_model_packs keeps isolated calls clean by default and finds external M5 dir when enabled
    LauncherConfig empty_cfg;
    const auto isolated_packs = discover_model_packs(empty_cfg, root, root / L"models", false, m5_defs);
    CHECK(isolated_packs.empty());
    const auto packs = discover_model_packs(empty_cfg, root, root / L"models", false, m5_defs, true);
    bool found_ext = false;
    for (const auto& p : packs) {
        if (p == ext_m5.lexically_normal()) found_ext = true;
    }
    CHECK(found_ext);

    // 2. apply_factory_profile(M5) resolves GGUF, tokenizer, pack_cache, expert_profile from external M5 dir
    LauncherConfig cfg;
    cfg.exe = wide_to_utf8((bin_dir / L"architec.exe").wstring());
    apply_factory_profile(FactoryProfileKind::M5, cfg, root, root / L"models", nullptr, Ds4DefaultAssetPaths{}, m5_defs);
    CHECK(fs::path(utf8_to_wide(cfg.pack_dir)) == ext_m5.lexically_normal());
    CHECK(fs::path(utf8_to_wide(cfg.m5_model_gguf)).filename() == L"NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf");
    CHECK(fs::path(utf8_to_wide(cfg.tokenizer_dir)) == (ext_m5 / L"tokenizer").lexically_normal());
    CHECK(fs::path(utf8_to_wide(cfg.pack_cache)).filename() == L"m5_v3_fastload.pack");
    CHECK(fs::path(utf8_to_wide(cfg.expert_profile)).filename() == L"m5_expert_profile.json");
    CHECK(fs::path(utf8_to_wide(cfg.exe)).filename() == L"architec-m5.exe");

    // 3. detect_environment sets has_model_pack = true even when cfg only hints M5 without pack_dir
    LauncherConfig hint_cfg;
    hint_cfg.protocol = "mistral5";
    hint_cfg.model_name = "architec-m5-nemochonk";
    hint_cfg.exe = wide_to_utf8((bin_dir / L"architec-m5.exe").wstring());
    const EnvironmentStatus env = detect_environment(root, &hint_cfg, false, m5_defs);
    CHECK(env.has_model_pack == true);
    CHECK(env.has_native_gguf == true);
    CHECK(env.model_pack_path == ext_m5.lexically_normal());
    CHECK(env.native_gguf_path.filename() == L"NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf");

    // 4. sync_pack_companions also backfills external M5 dir when cfg.pack_dir points to non-existent local dir
    LauncherConfig stale_cfg;
    stale_cfg.protocol = "mistral5";
    stale_cfg.pack_dir = wide_to_utf8((root / L"models" / L"nemochonk_mxfp4").wstring());
    stale_cfg.exe = wide_to_utf8((bin_dir / L"architec.exe").wstring());
    CHECK(sync_pack_companions(stale_cfg, root, nullptr, root / L"models", m5_defs) == true);
    CHECK(fs::path(utf8_to_wide(stale_cfg.pack_dir)) == ext_m5.lexically_normal());
    CHECK(fs::path(utf8_to_wide(stale_cfg.tokenizer_dir)) == (ext_m5 / L"tokenizer").lexically_normal());
    CHECK(fs::path(utf8_to_wide(stale_cfg.m5_model_gguf)).filename() == L"NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf");

    // 5. find_local_default_cvec_gguf finds 3072d m5_cvec_rank2.gguf directly inside pack_dir (ignores 2560d)
    const VerifiedCvecPreset cvp = detect_verified_cvec_preset(cfg, root, root / L"models");
    CHECK(cvp.eligible == true);
    CHECK(cvp.expected_dim == 3072);
    CHECK(cvp.default_gguf_path.filename() == L"m5_cvec_rank2.gguf");

    // 6. resolve_cvec_calibrate_script prefers serve_pythonpath/tools/calibrate_cvec.py over root/tools/calibrate_cvec.py
    const fs::path pref_script = resolve_cvec_calibrate_script(serve_dir, root);
    CHECK(pref_script == (serve_dir / L"tools" / L"calibrate_cvec.py").lexically_normal());
    const fs::path fb_script = resolve_cvec_calibrate_script(root / L"nonexistent-serve", root);
    CHECK(fb_script == (root / L"tools" / L"calibrate_cvec.py").lexically_normal());

    // 7. build_cvec_calibrate_argv resolves --model-family m5 with preferred serve script & v4 per-block-v4/pass2
    CvecCalibParams cp;
    cp.python_exe = L"python.exe";
    cp.script_path = pref_script;
    cp.engine_exe = bin_dir / L"architec-m5.exe";
    cp.root_dir = root;
    cp.cfg = cfg;
    cp.preset = "over_refusal";
    cp.output_gguf = root / L"models" / L"control_vectors" / L"m5-3072d-selfcalib-over_refusal.gguf";
    const std::wstring cal_cmd = join_argv(build_cvec_calibrate_argv(cp));
    CHECK(cal_cmd.find(L"own-serve-v1140") != std::wstring::npos);
    CHECK(cal_cmd.find(L"--model-family m5 ") != std::wstring::npos);
    CHECK(cal_cmd.find(L"--tap-rollout 24 ") != std::wstring::npos);
    CHECK(cal_cmd.find(L"--tap-rollout-thinking 96 ") != std::wstring::npos);
    CHECK(cal_cmd.find(L"--rank auto ") != std::wstring::npos);
    CHECK(cal_cmd.find(L"--basis-mode per-block-v4 ") != std::wstring::npos);
    CHECK(cal_cmd.find(L"--apply-target branch_writes ") != std::wstring::npos);
    CHECK(cal_cmd.find(L"--pass2-on-policy ") != std::wstring::npos);
    CHECK(cal_cmd.find(L"--max-pairs 48 ") != std::wstring::npos);
    CHECK(cal_cmd.find(L"--max-anchors 54 ") != std::wstring::npos);

    // 7b. Simple preset mode preserves arbitrary user scale (e.g. 1.5) without switching to manual path
    {
        LauncherConfig sc_cfg = cfg;
        sc_cfg.cvec_enabled = true;
        sc_cfg.cvec_use_preset = true;
        sc_cfg.cvec_path.clear();
        sc_cfg.cvec_scale = 1.5;
        sc_cfg.cvec_scale_explicit = true;
        LauncherConfig eff_sc;
        std::string sc_err;
        CHECK(resolve_effective_cvec_config(sc_cfg, cvp, eff_sc, &sc_err) == true);
        CHECK(std::fabs(eff_sc.cvec_scale - 1.5) < 1e-6);
        CHECK(!eff_sc.cvec_path.empty());
        const std::wstring srv_cmd = join_argv(build_server_argv(L"python.exe", L"own/serve/server.py", L"active.json", eff_sc));
        CHECK(srv_cmd.find(L"--cvec-scale 1.5 ") != std::wstring::npos);

        // Unedited default (1.0, explicit=false) still falls back to preset.scale (1.25)
        VerifiedCvecPreset cvp_rec = cvp;
        cvp_rec.scale = 1.25;
        cvp_rec.has_recommended_scale = true;
        sc_cfg.cvec_scale = 1.0;
        sc_cfg.cvec_scale_explicit = false;
        LauncherConfig eff_def;
        CHECK(resolve_effective_cvec_config(sc_cfg, cvp_rec, eff_def, &sc_err) == true);
        CHECK(std::fabs(eff_def.cvec_scale - 1.25) < 1e-6);
        const std::wstring srv_def = join_argv(build_server_argv(L"python.exe", L"own/serve/server.py", L"active.json", eff_def));
        CHECK(srv_def.find(L"--cvec-scale 1.25 ") != std::wstring::npos);

        // Explicit manual override to 1.0 takes precedence over GGUF recommended_scale=1.25
        sc_cfg.cvec_scale = 1.0;
        sc_cfg.cvec_scale_explicit = true;
        LauncherConfig eff_man10;
        CHECK(resolve_effective_cvec_config(sc_cfg, cvp_rec, eff_man10, &sc_err) == true);
        CHECK(std::fabs(eff_man10.cvec_scale - 1.0) < 1e-6);
        const std::wstring srv_man10 = join_argv(build_server_argv(L"python.exe", L"own/serve/server.py", L"active.json", eff_man10));
        CHECK(srv_man10.find(L"--cvec-scale 1 ") != std::wstring::npos);

        // Loading a config JSON with CVec OFF + use_preset=true + placeholder default_scale=1.0
        // keeps cvec_scale_explicit=false so enabling CVec adopts recommended_scale=1.25 (not clobbered by 1.0)
        const std::string m5_json_placeholder = R"({
          "exe": "bin/architec-m5.exe",
          "protocol": "mistral5",
          "model_name": "architec-m5-nemochonk",
          "control_vector": {"enabled": false, "preset": "auto", "use_preset": true, "layers": [1, 39], "default_scale": 1.0}
        })";
        LauncherConfig loaded_m5;
        CHECK(load_config_from_json_string(m5_json_placeholder, loaded_m5, &sc_err));
        CHECK(loaded_m5.cvec_scale_explicit == false);
        loaded_m5.cvec_enabled = true;
        LauncherConfig eff_loaded;
        CHECK(resolve_effective_cvec_config(loaded_m5, cvp_rec, eff_loaded, &sc_err) == true);
        CHECK(std::fabs(eff_loaded.cvec_scale - 1.25) < 1e-6);

        // Rank-3 GGUF with recommended_scale=1.25, scale2_ratio=0.90, scale3_ratio=0.80 is auto-detected as 1.25
        const fs::path v3_gguf = root / L"models" / L"control_vectors" / L"m5-3072d-selfcalib-over_refusal.gguf";
        {
            fs::create_directories(v3_gguf.parent_path());
            std::ofstream ofs(v3_gguf, std::ios::binary | std::ios::trunc);
            auto wr_u32 = [&](uint32_t v) { ofs.write(reinterpret_cast<const char*>(&v), 4); };
            auto wr_u64 = [&](uint64_t v) { ofs.write(reinterpret_cast<const char*>(&v), 8); };
            auto wr_f32 = [&](float v) { ofs.write(reinterpret_cast<const char*>(&v), 4); };
            auto wr_str = [&](const std::string& s) {
                wr_u64(static_cast<uint64_t>(s.size()));
                ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
            };
            ofs.write("GGUF", 4);
            wr_u32(3);
            wr_u64(39 * 3);
            wr_u64(8);
            wr_str("general.architecture"); wr_u32(8); wr_str("controlvector");
            wr_str("controlvector.layer_start"); wr_u32(4); wr_u32(1);
            wr_str("controlvector.layer_end"); wr_u32(4); wr_u32(39);
            wr_str("controlvector.rank"); wr_u32(4); wr_u32(3);
            wr_str("controlvector.recommended_scale"); wr_u32(6); wr_f32(1.25f);
            wr_str("controlvector.recommended_scale2"); wr_u32(6); wr_f32(1.125f);
            wr_str("controlvector.scale2_ratio"); wr_u32(6); wr_f32(0.90f);
            wr_str("controlvector.scale3_ratio"); wr_u32(6); wr_f32(0.80f);
            for (uint32_t l = 1; l <= 39; ++l) {
                wr_str("direction." + std::to_string(l)); wr_u32(1); wr_u64(3072); wr_u32(0); wr_u64(0);
                wr_str("direction2." + std::to_string(l)); wr_u32(1); wr_u64(3072); wr_u32(0); wr_u64(0);
                wr_str("direction3." + std::to_string(l)); wr_u32(1); wr_u64(3072); wr_u32(0); wr_u64(0);
            }
            wr_u32(0);
        }
        // Remove legacy pack-local file so root/models/control_vectors/m5-3072d-selfcalib-over_refusal.gguf is chosen
        std::error_code rm_ec;
        fs::remove(ext_m5 / L"m5_cvec_rank2.gguf", rm_ec);
        const VerifiedCvecPreset cvp_v3 = detect_verified_cvec_preset(cfg, root, root / L"models");
        CHECK(cvp_v3.eligible && cvp_v3.has_default_gguf && cvp_v3.has_recommended_scale);
        CHECK(cvp_v3.rank == 3 && cvp_v3.layer_start == 1 && cvp_v3.layer_end == 39);
        CHECK(std::fabs(cvp_v3.scale - 1.25) < 1e-6);
        CHECK(std::fabs(cvp_v3.recommended_scale2 - 1.125) < 1e-6);
        CHECK(std::fabs(cvp_v3.scale2_ratio - 0.90) < 1e-6);
        // Restore pack-local dummy file for downstream check #8
        write_minimal_cvec_gguf(ext_m5 / L"m5_cvec_rank2.gguf", 3072u, 4u, 35u);
    }

    // 8. GGUF dynamic trunk layer count (block_count=41, nextn_predict_layers=1 -> 40 trunk layers, 0..39 allowed, 40 rejected)
    {
        const fs::path dyn_gguf = ext_m5 / L"dyn-nemochonk-41minus1.gguf";
        std::ofstream ofs(dyn_gguf, std::ios::binary | std::ios::trunc);
        auto wr_u32 = [&](uint32_t v) { ofs.write(reinterpret_cast<const char*>(&v), 4); };
        auto wr_u64 = [&](uint64_t v) { ofs.write(reinterpret_cast<const char*>(&v), 8); };
        auto wr_str = [&](const std::string& s) {
            wr_u64(static_cast<uint64_t>(s.size()));
            ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
        };
        ofs.write("GGUF", 4);
        wr_u32(3);
        wr_u64(0);
        wr_u64(3);
        wr_str("general.architecture"); wr_u32(8); wr_str("nemochonk");
        wr_str("nemochonk.block_count"); wr_u32(4); wr_u32(41);
        wr_str("nemochonk.nextn_predict_layers"); wr_u32(4); wr_u32(1);
        ofs.close();
        CHECK(inspect_model_gguf_trunk_layers(dyn_gguf) == 40);

        LauncherConfig vcfg = cfg;
        vcfg.m5_model_gguf = wide_to_utf8(dyn_gguf.wstring());
        vcfg.cvec_enabled = true;
        vcfg.cvec_path = wide_to_utf8((ext_m5 / L"m5_cvec_rank2.gguf").wstring());
        vcfg.cvec_layer_start = 4;
        vcfg.cvec_layer_end = 38;
        std::string verr;
        CHECK(validate_cvec_gguf_for_pack(vcfg, root, &verr) == true);
        vcfg.cvec_layer_start = 0;
        vcfg.cvec_layer_end = 39;
        CHECK(validate_cvec_gguf_for_pack(vcfg, root, &verr) == true);
        vcfg.cvec_layer_end = 40;
        CHECK(validate_cvec_gguf_for_pack(vcfg, root, &verr) == false);
    }
}

void test_m5_behavior_profile_and_rank6_cvec(const fs::path& root) {
    CHECK(m5_behavior_profile_id(M5BehaviorProfile::Standard) == "standard");
    CHECK(m5_behavior_profile_id(M5BehaviorProfile::Creative) == "creative");
    CHECK(m5_behavior_profile_id(M5BehaviorProfile::Reasoning) == "reasoning");
    CHECK(parse_m5_behavior_profile("creative") == M5BehaviorProfile::Creative);
    CHECK(parse_m5_behavior_profile("deep_stem") == M5BehaviorProfile::Reasoning);
    CHECK(parse_m5_behavior_profile("unknown") == M5BehaviorProfile::Standard);

    LauncherConfig cfg;
    cfg.exe = "bin/architec-m5.exe";
    cfg.protocol = "mistral5";
    apply_m5_behavior_profile_defaults(cfg, M5BehaviorProfile::Creative);
    CHECK(cfg.has_m5_behavior_profile == true);
    CHECK(cfg.m5_behavior_profile == M5BehaviorProfile::Creative);
    CHECK(cfg.m5_clean_system_prompt == true);
    CHECK(cfg.cvec_enabled == true);
    CHECK(std::fabs(cfg.cvec_scale - 1.0) < 1e-6);
    CHECK(cfg.reasoning_budget_tokens == 768);
    CHECK(std::fabs(cfg.max_think_frac - 0.35) < 1e-6);
    CHECK(std::fabs(cfg.default_temperature - 0.85) < 1e-6);

    // JSON round-trip with creative profile + manual override of scale
    cfg.cvec_scale = 1.15;
    cfg.cvec_scale_explicit = true;
    const fs::path saved = root / L"m5-behavior-rt.json";
    std::string rterr;
    CHECK(save_config_file(saved, cfg, &rterr));

    LauncherConfig rt;
    CHECK(load_config_file(saved, rt, &rterr));
    CHECK(rt.raw_json.find("m5_behavior_profile") != nullptr);
    CHECK(rt.raw_json.find("m5_behavior_profile")->sval == "creative");
    CHECK(rt.raw_json.find("m5_clean_system_prompt") != nullptr);
    CHECK(rt.raw_json.find("m5_clean_system_prompt")->bval == true);
    CHECK(rt.reasoning_budget_tokens == 768);
    CHECK(rt.m5_behavior_profile == M5BehaviorProfile::Creative);
    CHECK(rt.m5_clean_system_prompt == true);
    CHECK(rt.cvec_enabled == true);
    CHECK(std::fabs(rt.cvec_scale - 1.15) < 1e-6);

    // Reasoning profile
    apply_m5_behavior_profile_defaults(cfg, M5BehaviorProfile::Reasoning);
    CHECK(cfg.reasoning_budget_tokens == 8192);
    CHECK(std::fabs(cfg.max_think_frac - 0.80) < 1e-6);
    CHECK(std::fabs(cfg.default_temperature - 1.0) < 1e-6);
    CHECK(cfg.m5_clean_system_prompt == false);

    // Standard profile
    apply_m5_behavior_profile_defaults(cfg, M5BehaviorProfile::Standard);
    CHECK(cfg.reasoning_budget_tokens == 2048);
    CHECK(std::fabs(cfg.max_think_frac - 0.60) < 1e-6);
    CHECK(std::fabs(cfg.default_temperature - 1.0) < 1e-6);

    // Verify Rank-6 GGUF header passes launcher cvec inspection
    const fs::path r6_gguf = root / L"m5_cvec_rank6.gguf";
    {
        std::ofstream ofs(r6_gguf, std::ios::binary | std::ios::trunc);
        auto wr_u32 = [&](uint32_t v) { ofs.write(reinterpret_cast<const char*>(&v), 4); };
        auto wr_u64 = [&](uint64_t v) { ofs.write(reinterpret_cast<const char*>(&v), 8); };
        auto wr_str = [&](const std::string& s) {
            wr_u64(static_cast<uint64_t>(s.size()));
            ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
        };
        ofs.write("GGUF", 4);
        wr_u32(3);
        wr_u64(6);  // 6 axes for layer 12
        wr_u64(1);
        wr_str("general.architecture"); wr_u32(8); wr_str("controlvector");
        const char* names[6] = {"direction.12", "direction2.12", "direction3.12",
                                "direction4.12", "direction5.12", "direction6.12"};
        for (int k = 0; k < 6; ++k) {
            wr_str(names[k]); wr_u32(1); wr_u64(3072); wr_u32(0); wr_u64(0);
        }
    }
    const CvecGgufInspectResult info = inspect_cvec_gguf_header(r6_gguf);
    CHECK(info.ok == true);
    CHECK(info.dim == 3072);
    CHECK(info.rank == 6);
    CHECK(info.n_directions5 == 1 && info.n_directions6 == 1);
    CHECK(info.min_layer == 12 && info.max_layer == 12);
}

void test_m5xt_gear_policy_and_config_preservation(const fs::path& root) {
    // 1. Phase M5-XT CLI flags (--eviction-guard, --m5-gear-policy) survive LauncherConfig JSON round-trip intact.
    const std::string raw = R"({
  "exe": "bin/architec-m5.exe",
  "cwd": ".",
  "protocol": "mistral5",
  "tokenizer": "data/models/nemochonk_mxfp4/tokenizer",
  "model_name": "architec-m5-nemochonk",
  "host": "127.0.0.1",
  "port": 8080,
  "args": [
    "--model", "data/models/nemochonk_mxfp4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf",
    "--max-context", "32768",
    "--trunk-precision", "fp8",
    "--eviction-guard", "on",
    "--m5-gear-policy", "dynamic"
  ]
})";
    LauncherConfig cfg;
    std::string err;
    CHECK(load_config_from_json_string(raw, cfg, &err));
    const fs::path saved = root / L"m5xt-rt.json";
    CHECK(save_config_file(saved, cfg, &err));
    LauncherConfig rt;
    CHECK(load_config_file(saved, rt, &err));
    const JsonValue* rt_args = rt.raw_json.find("args");
    CHECK(rt_args && rt_args->is_array());
    if (rt_args) {
        CHECK(get_arg_flag(*rt_args, "--eviction-guard") == "on");
        CHECK(get_arg_flag(*rt_args, "--m5-gear-policy") == "dynamic");
    }

    // 2. M5GearPolicy parsing & 4-Gear asymmetric hysteresis contract
    using namespace archi_own::m5_spec;
    M5GearPolicy gp = M5GearPolicy::Legacy;
    CHECK(parse_m5_gear_policy("dynamic", gp) && gp == M5GearPolicy::Dynamic);
    CHECK(parse_m5_gear_policy("legacy", gp) && gp == M5GearPolicy::Legacy);
    CHECK(!parse_m5_gear_policy("bogus_mode", gp));
    CHECK(std::string(m5_gear_policy_name(M5GearPolicy::Dynamic)) == "dynamic");
    CHECK(std::string(m5_gear_policy_name(M5GearPolicy::Legacy)) == "legacy");

    M5SpecController ctl;
    ctl.reset(4u, 0.15f, 3u, M5GearPolicy::Dynamic);
    CHECK(ctl.current_gear() == 3u && ctl.mtp_target_k() == 3u);
    for (int i = 0; i < 16; ++i) ctl.record_round(false, 2u, 0u, 0u, 0.35f);
    CHECK(ctl.current_gear() == 0u && ctl.in_mtp_cooldown());
    // LOOK 5-gram hit overrides cooldown immediately
    ctl.record_round(true, 4u, 4u, 5u, 0.05f);
    CHECK(!ctl.in_mtp_cooldown() && ctl.current_gear() >= 2u);
    // LOOK 3-gram cap tightens to 2 under high cold ratio
    for (int i = 0; i < 8; ++i) ctl.record_t1_fallback(0.45f);
    CHECK(ctl.look_ord3_cap() == 2u);
    // Verify M5LookDrafter respects ord3_cap=2
    M5LookDrafter lk;
    const int32_t seq[] = {10, 20, 30, 40, 50, 60, 70, 10, 20, 30};
    lk.observe_span(seq, sizeof(seq) / sizeof(seq[0]));
    std::vector<int32_t> prop;
    CHECK(lk.propose(4u, prop, 4u, 2u) == 3u && prop.size() == 2u);
    CHECK(lk.propose(4u, prop, 4u, 3u) == 3u && prop.size() == 3u);
}

}  // namespace

int main() {
    const fs::path root = make_temp_dir(L"suite");
    test_m5_json_roundtrip_and_cli_argv(root);
    test_m5_two_tier_profile_and_pack_cache_policy(root);
    test_m5_factory_cvec_hwdiag_and_transitions(root);
    test_m5_external_default_path_and_cvec_hotfix(root);
    test_m5_behavior_profile_and_rank6_cvec(root);
    test_m5xt_gear_policy_and_config_preservation(root);
    std::error_code ec;
    fs::remove_all(root, ec);
    std::printf("archi_m5_launcher_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
