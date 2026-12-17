// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Standalone pure-MIT unit tests for ArcHitecture-X (DeepSeek-V4.1-Flash-1214 748B)
// launcher integration without modifying engine/app/launcher_main.cpp.
// Covers:
//  (1) prod-architec-x.json round-trip (--pack-dir, --mirror-experts, --engram-gguf, --dspark-gguf,
//      --max-context/--max-ctx, keepwarm=0, protocol=deepseek41, vision.exe=architec-ds4-vision.exe)
//  (2) ModelPackKind::DeepSeek41_748B detection via pack_manifest.json / model_config.json / name hints
//  (3) resolve_engine_exe_for_pack -> architec-ds4.exe & resolve_vision_exe_for_pack -> architec-ds4-vision.exe
//  (4) Control Vector & Adaptive Loop ineligibility (eligible=false, flags omitted, keepwarm=0 preserved)
//  (5) sync_pack_companions transitions (H -> X -> H and F -> X -> F)
//  (6) inspect_ds4_pack_assets Dual-NVMe mirror / Engram / DSpark / mmproj verification
//  (7) 100% non-regression for all 5 existing profiles (H x2, L, F, F-loop, S)

#include <cstdio>
#include <cstdlib>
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
    fs::path tmp = fs::temp_directory_path(ec) / (std::wstring(L"archi_ds4_launcher_test_") + tag);
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    return tmp;
}

void test_prod_architec_x_json_roundtrip(const fs::path& root) {
    const std::string raw = R"({
  "exe": "bin/architec-ds4.exe",
  "cwd": ".",
  "host": "127.0.0.1",
  "port": 8080,
  "model_name": "architec-x-deepseek41",
  "protocol": "deepseek41",
  "tokenizer": "C:/ArcHitecture-ds4/pack/tokenizer",
  "keepwarm": 0,
  "log": "logs/architec-x.log",
  "args": [
    "--pack-dir", "C:/ArcHitecture-ds4/pack",
    "--mirror-experts", "X:/ArcHitecture-ds4/experts.bin",
    "--engram-gguf", "X:/ArcHitecture-ds4/engram_q5_k.gguf",
    "--dspark-gguf", "C:/ArcHitecture-ds4/pack/dspark/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf",
    "--expert-profile", "C:/ArcHitecture-ds4/pack/expert-profile-learned.bin",
    "--l2-gb", "42.5",
    "--vram-reserve-gb", "1.2",
    "--max-context", "262144"
  ],
  "vision": {
    "exe": "bin/architec-ds4-vision.exe",
    "mmproj": "C:/ArcHitecture-ds4/pack/mmproj-Q8_0.gguf",
    "model": "C:/ArcHitecture-ds4/pack/header_shard1.gguf",
    "threads": 12,
    "max_tokens": 1024
  },
  "lang_guard": {
    "enabled": true,
    "mode": "auto"
  },
  "control_vector": {
    "enabled": true,
    "preset": "auto",
    "path": "models/control_vectors/fake.gguf"
  }
})";

    LauncherConfig cfg;
    std::string err;
    CHECK(load_config_from_json_string(raw, cfg, &err));
    CHECK(cfg.exe == "bin/architec-ds4.exe");
    CHECK(cfg.vision_exe == "bin/architec-ds4-vision.exe");
    CHECK(cfg.model_name == "architec-x-deepseek41");
    CHECK(cfg.protocol == "deepseek41");
    CHECK(cfg.pack_dir == "C:/ArcHitecture-ds4/pack");
    CHECK(cfg.pack_flag_uses_pack_dir == true);
    CHECK(cfg.mirror_experts == "X:/ArcHitecture-ds4/experts.bin");
    CHECK(cfg.engram_gguf == "X:/ArcHitecture-ds4/engram_q5_k.gguf");
    CHECK(cfg.dspark_gguf == "C:/ArcHitecture-ds4/pack/dspark/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf");
    CHECK(cfg.max_context == 262144);
    CHECK(cfg.keepwarm_s == 0.0);

    // Attempt to enable Qwen4 loop adapter; apply_config_to_json must strip it and force CVec OFF.
    cfg.loop_adapter = "models/loop_adapter/loop_sidecar.safetensors";
    cfg.loop_mode = "auto";
    cfg.cvec_enabled = true;
    cfg.cvec_use_preset = true;
    cfg.max_context = 512000;

    const fs::path saved = root / L"prod-architec-x-rt.json";
    CHECK(save_config_file(saved, cfg, &err));

    LauncherConfig rt;
    CHECK(load_config_file(saved, rt, &err));
    CHECK(rt.exe == "bin/architec-ds4.exe");
    CHECK(rt.vision_exe == "bin/architec-ds4-vision.exe");
    CHECK(rt.model_name == "architec-x-deepseek41");
    CHECK(rt.protocol == "deepseek41");
    CHECK(rt.pack_dir == "C:/ArcHitecture-ds4/pack");
    CHECK(rt.mirror_experts == "X:/ArcHitecture-ds4/experts.bin");
    CHECK(rt.engram_gguf == "X:/ArcHitecture-ds4/engram_q5_k.gguf");
    CHECK(rt.dspark_gguf == "C:/ArcHitecture-ds4/pack/dspark/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf");
    CHECK(rt.max_context == 512000);
    CHECK(rt.keepwarm_s == 0.0);
    CHECK(rt.cvec_enabled == false);
    CHECK(rt.cvec_use_preset == false);
    CHECK(rt.cvec_path.empty());
    CHECK(rt.loop_adapter.empty());
    CHECK(rt.loop_mode == "off");
    // Unknown numeric args (--l2-gb, --vram-reserve-gb) must survive untouched.
    const JsonValue* rt_args = rt.raw_json.find("args");
    CHECK(rt_args && rt_args->is_array());
    if (rt_args) {
        CHECK(get_arg_flag(*rt_args, "--pack-dir") == "C:/ArcHitecture-ds4/pack");
        CHECK(get_arg_flag(*rt_args, "--pack").empty());
        CHECK(get_arg_flag(*rt_args, "--l2-gb") == "42.5");
        CHECK(get_arg_flag(*rt_args, "--vram-reserve-gb") == "1.2");
        CHECK(get_arg_flag(*rt_args, "--max-context") == "512000");
        CHECK(get_arg_flag(*rt_args, "--loop-adapter").empty());
    }

    // build_server_argv must emit --keepwarm-s 0 and --cvec-enabled off without --cvec-path / --cvec-preset.
    const auto argv = build_server_argv(L"python.exe", L"own/serve/server.py", saved.wstring(), cfg);
    std::wstring joined;
    for (const auto& a : argv) joined += a + L" ";
    CHECK(joined.find(L"--keepwarm-s 0 ") != std::wstring::npos);
    CHECK(joined.find(L"--cvec-enabled off ") != std::wstring::npos);
    CHECK(joined.find(L"--cvec-path") == std::wstring::npos);
    CHECK(joined.find(L"--cvec-preset") == std::wstring::npos);
}

void test_pack_classification_and_binary_resolution(const fs::path& root) {
    const fs::path bin_dir = root / L"bin";
    write_text(bin_dir / L"architec.exe", "MZ");
    write_text(bin_dir / L"architec-q4.exe", "MZ");
    write_text(bin_dir / L"architec-ds4.exe", "MZ");
    write_text(bin_dir / L"architec-vision.exe", "MZ");
    write_text(bin_dir / L"architec-ds4-vision.exe", "MZ");

    // 1. Detection via pack_manifest.json ("deepseek41")
    const fs::path ds4_m1 = root / L"models" / L"packs" / L"custom_slot_1";
    write_dummy_pack(ds4_m1);
    write_text(ds4_m1 / L"pack_manifest.json", "{\"architecture\":\"deepseek41\",\"hidden_size\":5120}\n");
    const ModelPackInfo info1 = classify_model_pack(ds4_m1);
    CHECK(info1.kind == ModelPackKind::DeepSeek41_748B);
    CHECK(info1.display_name.find("ArcHitecture-X") != std::string::npos);

    // 2. Detection via pack_manifest.json ("architec-ds4")
    const fs::path ds4_m2 = root / L"models" / L"packs" / L"custom_slot_2";
    write_dummy_pack(ds4_m2);
    write_text(ds4_m2 / L"pack_manifest.json", "{\"engine\":\"architec-ds4\"}\n");
    CHECK(classify_model_pack(ds4_m2).kind == ModelPackKind::DeepSeek41_748B);

    // 3. Detection via model_config.json (real C:\ArcHitecture-ds4\pack layout)
    const fs::path ds4_real = root / L"ArcHitecture-ds4" / L"pack";
    write_dummy_pack(ds4_real, "DeepSeek-V4.1-Flash-1214-IQ1_S-00001-of-00006.gguf", "deepseek41");
    write_text(ds4_real / L"model_config.json", "{\"general.architecture\":\"deepseek41\"}\n");
    CHECK(classify_model_pack(ds4_real).kind == ModelPackKind::DeepSeek41_748B);

    // 4. Engine & Vision executable resolution for ArcHitecture-X
    LauncherConfig xcfg;
    xcfg.pack_dir = wide_to_utf8(ds4_real.wstring());
    xcfg.exe = wide_to_utf8((bin_dir / L"architec.exe").wstring());
    xcfg.vision_exe = wide_to_utf8((bin_dir / L"architec-vision.exe").wstring());
    const fs::path eng_x = resolve_engine_exe_for_pack(bin_dir / L"architec.exe", xcfg, root);
    const fs::path vis_x = resolve_vision_exe_for_pack(bin_dir / L"architec-vision.exe", xcfg, root);
    CHECK(eng_x.filename() == L"architec-ds4.exe");
    CHECK(vis_x.filename() == L"architec-ds4-vision.exe");

    // Sibling path resolution even when binary is not present on disk
    const fs::path phantom = root / L"phantom_bin" / L"architec.exe";
    const fs::path phantom_vis = root / L"phantom_bin" / L"architec-vision.exe";
    LauncherConfig xcfg_nodisk;
    xcfg_nodisk.pack_dir = wide_to_utf8(ds4_real.wstring());
    CHECK(resolve_engine_exe_for_pack(phantom, xcfg_nodisk, root / L"empty").filename() == L"architec-ds4.exe");
    CHECK(resolve_vision_exe_for_pack(phantom_vis, xcfg_nodisk, root / L"empty").filename() == L"architec-ds4-vision.exe");

    // 5. Control Vector ineligibility for ArcHitecture-X
    const VerifiedCvecPreset cvp = detect_verified_cvec_preset(xcfg, root);
    CHECK(cvp.kind == VerifiedModelKind::UnsupportedDeepSeek41);
    CHECK(cvp.eligible == false);
    CHECK(cvp.expected_dim == 5120);
}

void test_sync_companions_and_ds4_assets(const fs::path& root) {
    const fs::path bin_dir = root / L"bin";
    write_text(bin_dir / L"architec.exe", "MZ");
    write_text(bin_dir / L"architec-q4.exe", "MZ");
    write_text(bin_dir / L"architec-ds4.exe", "MZ");
    write_text(bin_dir / L"architec-vision.exe", "MZ");
    write_text(bin_dir / L"architec-ds4-vision.exe", "MZ");

    const fs::path p_h = root / L"models" / L"packs" / L"ud_iq4_xs";
    write_dummy_pack(p_h, "Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf");
    const fs::path p_f = root / L"models" / L"packs" / L"qwen4_35b_a3b_ud_q4_k_xl";
    write_dummy_pack(p_f, "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf");
    const fs::path p_x = root / L"ds4_root" / L"pack";
    write_dummy_pack(p_x, "DeepSeek-V4.1-Flash-1214-IQ1_S-00001-of-00006.gguf", "deepseek41");
    write_text(p_x / L"mmproj-Q8_0.gguf", "GGUF");
    write_text(p_x / L"header_shard1.gguf", "GGUF");
    write_text(p_x / L"expert-profile-learned.bin", "STRP");
    write_text(p_x / L"dspark" / L"dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf", "GGUF");

    const fs::path mirror_x = root / L"x_drive" / L"experts.bin";
    const fs::path engram_x = root / L"x_drive" / L"engram_q5_k.gguf";
    write_text(mirror_x, "MIRROR");
    write_text(engram_x, "ENGRAM");

    // H -> X transition
    LauncherConfig cfg;
    cfg.exe = wide_to_utf8((bin_dir / L"architec.exe").wstring());
    cfg.vision_exe = wide_to_utf8((bin_dir / L"architec-vision.exe").wstring());
    cfg.model_name = "architec-ud-iq4-xs";
    cfg.pack_dir = wide_to_utf8(p_x.wstring());
    cfg.keepwarm_s = 25.0;
    cfg.cvec_enabled = true;
    cfg.cvec_use_preset = true;
    cfg.loop_adapter = "loop_sidecar.safetensors";
    cfg.loop_mode = "auto";
    cfg.mirror_experts = wide_to_utf8(mirror_x.wstring());
    cfg.engram_gguf = wide_to_utf8(engram_x.wstring());

    std::vector<std::string> notes;
    CHECK(sync_pack_companions(cfg, root, &notes));
    CHECK(fs::path(utf8_to_wide(cfg.exe)).filename() == L"architec-ds4.exe");
    CHECK(fs::path(utf8_to_wide(cfg.vision_exe)).filename() == L"architec-ds4-vision.exe");
    CHECK(cfg.model_name == "architec-x-deepseek41");
    CHECK(cfg.protocol == "deepseek41");
    CHECK(cfg.keepwarm_s == 0.0);
    CHECK(cfg.cvec_enabled == false);
    CHECK(cfg.cvec_use_preset == false);
    CHECK(cfg.loop_mode == "off");
    CHECK(cfg.loop_adapter.empty());
    CHECK(fs::path(utf8_to_wide(cfg.vision_mmproj)).filename() == L"mmproj-Q8_0.gguf");
    {
        std::error_code ec_dsp;
        const bool has_compact_iq2xxs = fs::is_regular_file(
            fs::path(L"E:\\models_pack\\dspark_compact\\dspark-DeepSeek-V4.1-Flash-1214-IQ2_XXS.gguf"), ec_dsp);
        const std::wstring exp_dsp = has_compact_iq2xxs
                                         ? L"dspark-DeepSeek-V4.1-Flash-1214-IQ2_XXS.gguf"
                                         : L"dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf";
        CHECK(fs::path(utf8_to_wide(cfg.dspark_gguf)).filename() == exp_dsp);
    }

    // Asset readiness check (complete vs missing mirror)
    const Ds4AssetStatus st_ok = inspect_ds4_pack_assets(&cfg, root, 64.0);
    CHECK(st_ok.ready());
    CHECK(st_ok.ram_ok_64gb == true);

    LauncherConfig cfg_missing = cfg;
    cfg_missing.mirror_experts = wide_to_utf8((root / L"x_drive" / L"missing_experts.bin").wstring());
    const Ds4AssetStatus st_bad = inspect_ds4_pack_assets(&cfg_missing, root, 32.0);
    CHECK(!st_bad.ready());
    CHECK(st_bad.has_mirror_experts == false);
    CHECK(st_bad.ram_ok_64gb == false);

    // X -> H restore transition
    cfg.pack_dir = wide_to_utf8(p_h.wstring());
    notes.clear();
    CHECK(sync_pack_companions(cfg, root, &notes));
    CHECK(fs::path(utf8_to_wide(cfg.exe)).filename() == L"architec.exe");
    CHECK(fs::path(utf8_to_wide(cfg.vision_exe)).filename() == L"architec-vision.exe");
    CHECK(cfg.model_name == "architec-ud-iq4-xs");
    CHECK(cfg.protocol.empty());
    CHECK(cfg.keepwarm_s == 25.0);

    // H -> X -> F restore transition
    cfg.pack_dir = wide_to_utf8(p_x.wstring());
    CHECK(sync_pack_companions(cfg, root, &notes));
    CHECK(fs::path(utf8_to_wide(cfg.exe)).filename() == L"architec-ds4.exe");
    cfg.pack_dir = wide_to_utf8(p_f.wstring());
    CHECK(sync_pack_companions(cfg, root, &notes));
    CHECK(fs::path(utf8_to_wide(cfg.exe)).filename() == L"architec-q4.exe");
    CHECK(fs::path(utf8_to_wide(cfg.vision_exe)).filename() == L"architec-vision.exe");
    CHECK(cfg.model_name == "architec-qwen4-35b-a3b");
    CHECK(cfg.keepwarm_s == 25.0);
}

void test_existing_five_profiles_non_regression(const fs::path& root) {
    const fs::path bin_dir = root / L"bin";
    write_text(bin_dir / L"architec.exe", "MZ");
    write_text(bin_dir / L"architec-q4.exe", "MZ");
    write_text(bin_dir / L"architec-ds4.exe", "MZ");
    write_text(bin_dir / L"architec-vision.exe", "MZ");
    write_text(bin_dir / L"architec-ds4-vision.exe", "MZ");

    struct Case {
        const wchar_t* folder;
        const char* shard0;
        ModelPackKind kind;
        VerifiedModelKind vkind;
        const wchar_t* exp_eng;
        const wchar_t* exp_vis;
        uint64_t exp_dim;
    };
    const Case cases[] = {
        {L"ud_iq4_xs", "Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf",
         ModelPackKind::UDIQ4XS, VerifiedModelKind::VerifiedUDIQ4XSNormal, L"architec.exe", L"architec-vision.exe", 2560},
        {L"gsq_rco_iq3_s", "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
         ModelPackKind::GSQRCOIQ3S, VerifiedModelKind::VerifiedIQ3SNormal, L"architec.exe", L"architec-vision.exe", 2560},
        {L"gyro_m_tq2_0", "Qwen3.8-Flash-Next-Gyro-M-TQ2_0.gguf",
         ModelPackKind::GyroMTQ20, VerifiedModelKind::VerifiedGyroMNormal, L"architec.exe", L"architec-vision.exe", 2560},
        {L"qwen4_35b_a3b_ud_q4_k_xl", "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
         ModelPackKind::Qwen4_35B, VerifiedModelKind::VerifiedQwen4_35BNormal, L"architec-q4.exe", L"architec-vision.exe", 2048},
        {L"qwen4_35b_a3b_ud_iq4_xs", "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
         ModelPackKind::Qwen4_35B, VerifiedModelKind::VerifiedQwen4_35BNormal, L"architec-q4.exe", L"architec-vision.exe", 2048},
    };
    for (const auto& c : cases) {
        const fs::path p = root / L"nonreg" / c.folder;
        write_dummy_pack(p, c.shard0);
        const ModelPackInfo mi = classify_model_pack(p);
        CHECK(mi.kind == c.kind);
        LauncherConfig cfg;
        cfg.pack_dir = wide_to_utf8(p.wstring());
        cfg.exe = wide_to_utf8((bin_dir / L"architec-ds4.exe").wstring());
        cfg.vision_exe = wide_to_utf8((bin_dir / L"architec-ds4-vision.exe").wstring());
        CHECK(resolve_engine_exe_for_pack(bin_dir / L"architec-ds4.exe", cfg, root).filename() == c.exp_eng);
        CHECK(resolve_vision_exe_for_pack(bin_dir / L"architec-ds4-vision.exe", cfg, root).filename() == c.exp_vis);
        const VerifiedCvecPreset cvp = detect_verified_cvec_preset(cfg, root);
        CHECK(cvp.eligible == true);
        CHECK(cvp.kind == c.vkind);
        CHECK(cvp.expected_dim == c.exp_dim);
    }
}

void test_xt6_p320_priority_and_strp_init_fix(const fs::path& root) {
    const fs::path bin_dir = root / L"bin_xt6";
    write_text(bin_dir / L"architec.exe", "MZ");
    write_text(bin_dir / L"architec-ds4.exe", "MZ");
    write_text(bin_dir / L"architec-vision.exe", "MZ");
    write_text(bin_dir / L"architec-ds4-vision.exe", "MZ");

    // Create BOTH p320 and legacy packs under temp test root
    const fs::path p320 = root / L"ds4_defs" / L"pack_iq1s_p320";
    const fs::path pleg = root / L"ds4_defs" / L"pack";
    const fs::path pnop = root / L"ds4_defs" / L"pack_no_strp";
    write_dummy_pack(p320, "DeepSeek-V4.1-Flash-1214-IQ1_S-00001-of-00006.gguf", "deepseek41");
    write_dummy_pack(pleg, "DeepSeek-V4.1-Flash-1214-IQ1_S-00001-of-00006.gguf", "deepseek41");
    write_dummy_pack(pnop, "DeepSeek-V4.1-Flash-1214-IQ1_S-00001-of-00006.gguf", "deepseek41");

    write_text(p320 / L"mmproj-Q8_0.gguf", "GGUF");
    write_text(p320 / L"expert-profile-init.bin", "STRP_INIT_320");
    write_text(pleg / L"mmproj-Q8_0.gguf", "GGUF");
    write_text(pleg / L"expert-profile-learned.bin", "STRP_LEARNED_384");
    write_text(pleg / L"dspark" / L"dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf", "GGUF");

    const fs::path mir320 = root / L"x_defs" / L"mirror_iq1s_p320" / L"experts.bin";
    const fs::path mirleg = root / L"x_defs" / L"experts.bin";
    const fs::path eng_mx = root / L"x_defs" / L"engram_mxfp8.bin";
    const fs::path eng_q5 = root / L"x_defs" / L"engram_q5_k.gguf";
    const fs::path dsp_c = root / L"e_defs" / L"dspark_compact" / L"dspark-DeepSeek-V4.1-Flash-1214-IQ2_XXS.gguf";
    write_text(mir320, "M320");
    write_text(mirleg, "M384");
    write_text(eng_mx, "MXFP8");
    write_text(eng_q5, "Q5K");
    write_text(dsp_c, "IQ2XXS");

    Ds4DefaultAssetPaths defs{};
    defs.pack_p320 = p320;
    defs.pack_legacy = pleg;
    defs.mirror_p320 = mir320;
    defs.mirror_legacy = mirleg;
    defs.engram_mxfp8 = eng_mx;
    defs.engram_legacy = eng_q5;
    defs.dspark_compact = dsp_c;

    // 1. When all XT-6 preferred assets exist, inspect_ds4_pack_assets prioritizes p320 + mirror_p320 + mxfp8 + IQ2_XXS
    const Ds4AssetStatus st_pref = inspect_ds4_pack_assets(nullptr, root, 64.0, defs);
    CHECK(st_pref.ready());
    CHECK(st_pref.pack_dir == p320);
    CHECK(st_pref.mirror_experts == mir320);
    CHECK(st_pref.engram_gguf == eng_mx);
    CHECK(st_pref.dspark_gguf == dsp_c);

    // 2. When preferred p320 / mxfp8 / IQ2_XXS are absent, cleanly falls back to legacy pack + mirror + Q5_K + Q8_0
    Ds4DefaultAssetPaths defs_fb = defs;
    defs_fb.pack_p320 = root / L"nonexistent_p320";
    defs_fb.engram_mxfp8 = root / L"nonexistent_mxfp8.bin";
    defs_fb.dspark_compact = root / L"nonexistent_iq2xxs.gguf";
    const Ds4AssetStatus st_fb = inspect_ds4_pack_assets(nullptr, root, 64.0, defs_fb);
    CHECK(st_fb.ready());
    CHECK(st_fb.pack_dir == pleg);
    CHECK(st_fb.mirror_experts == mirleg);
    CHECK(st_fb.engram_gguf == eng_q5);
    CHECK(st_fb.dspark_gguf.filename() == L"dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf");

    // 3. Pack switch bugfix: switching legacy (learned.bin) -> p320 (init.bin only) -> pack_no_strp (none)
    LauncherConfig cfg;
    cfg.exe = wide_to_utf8((bin_dir / L"architec-ds4.exe").wstring());
    cfg.vision_exe = wide_to_utf8((bin_dir / L"architec-ds4-vision.exe").wstring());
    cfg.pack_dir = wide_to_utf8(pleg.wstring());
    std::vector<std::string> notes;
    CHECK(sync_pack_companions(cfg, root, &notes));
    CHECK(fs::path(utf8_to_wide(cfg.expert_profile)).filename() == L"expert-profile-learned.bin");

    cfg.pack_dir = wide_to_utf8(p320.wstring());
    notes.clear();
    CHECK(sync_pack_companions(cfg, root, &notes));
    CHECK(fs::path(utf8_to_wide(cfg.expert_profile)) == (p320 / L"expert-profile-init.bin").lexically_normal());

    cfg.pack_dir = wide_to_utf8(pnop.wstring());
    notes.clear();
    CHECK(sync_pack_companions(cfg, root, &notes));
    CHECK(cfg.expert_profile.empty());
    CHECK(cfg.expert_profile_cleared == true);
}

}  // namespace

int main() {
    const fs::path tmp = make_temp_dir(L"ds5");
    test_prod_architec_x_json_roundtrip(tmp);
    test_pack_classification_and_binary_resolution(tmp);
    test_sync_companions_and_ds4_assets(tmp);
    test_existing_five_profiles_non_regression(tmp);
    test_xt6_p320_priority_and_strp_init_fix(tmp);
    std::error_code ec;
    fs::remove_all(tmp, ec);
    std::printf("[archi_ds4_launcher_test] PASS=%d FAIL=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
