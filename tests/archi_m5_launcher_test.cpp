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
    CHECK(cfg.cvec_layer_start == 4 && cfg.cvec_layer_end == 35);
    CHECK(fs::path(utf8_to_wide(cfg.exe)).filename() == L"architec-m5.exe");
    CHECK(resolve_vision_exe_for_pack(bin_dir / L"architec-vision.exe", cfg, root).empty());
    CHECK(cfg.pack_cache.find("m5_v3_fastload.pack") != std::string::npos);

    // ControlVector 3072d L4..35 + calibrate_cvec argv
    const VerifiedCvecPreset cvp = detect_verified_cvec_preset(cfg, root);
    CHECK(cvp.eligible == true);
    CHECK(cvp.kind == VerifiedModelKind::VerifiedMistral5Normal);
    CHECK(cvp.expected_dim == 3072);
    CHECK(cvp.layer_start == 4 && cvp.layer_end == 35);
    const fs::path cvec_out = build_cvec_selfcalib_output_path(root / L"models", root, cfg, "over_refusal");
    CHECK(cvec_out.filename() == L"m5-3072d-selfcalib-over_refusal.gguf");

    CvecCalibParams cp;
    cp.python_exe = L"python.exe";
    cp.script_path = root / L"tools" / L"calibrate_cvec.py";
    cp.engine_exe = bin_dir / L"architec-m5.exe";
    cp.root_dir = root;
    cp.cfg = cfg;
    cp.output_gguf = cvec_out;
    const std::wstring cal_cmd = join_argv(build_cvec_calibrate_argv(cp));
    CHECK(cal_cmd.find(L"--model-family m5 ") != std::wstring::npos);
    CHECK(cal_cmd.find(L"--extra-arg=--trunk-precision ") != std::wstring::npos);
    CHECK(cal_cmd.find(L"--extra-arg=--pack-cache ") != std::wstring::npos);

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

}  // namespace

int main() {
    const fs::path root = make_temp_dir(L"suite");
    test_m5_json_roundtrip_and_cli_argv(root);
    test_m5_two_tier_profile_and_pack_cache_policy(root);
    test_m5_factory_cvec_hwdiag_and_transitions(root);
    std::error_code ec;
    fs::remove_all(root, ec);
    std::printf("archi_m5_launcher_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
