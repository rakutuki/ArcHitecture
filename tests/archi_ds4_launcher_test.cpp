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

    // Attempt to enable Qwen4 loop adapter; apply_config_to_json must strip loop_adapter while preserving valid DS4 CVec config.
    cfg.loop_adapter = "models/loop_adapter/loop_sidecar.safetensors";
    cfg.loop_mode = "auto";
    cfg.cvec_enabled = false;
    cfg.cvec_use_preset = false;
    cfg.cvec_path.clear();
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

    // build_server_argv emits --keepwarm-s 0 and --cvec-enabled off when CVec is OFF (default).
    const auto argv = build_server_argv(L"python.exe", L"own/serve/server.py", saved.wstring(), cfg);
    std::wstring joined;
    for (const auto& a : argv) joined += a + L" ";
    CHECK(joined.find(L"--keepwarm-s 0 ") != std::wstring::npos);
    CHECK(joined.find(L"--cvec-enabled off ") != std::wstring::npos);
    CHECK(joined.find(L"--cvec-path") == std::wstring::npos);
    CHECK(joined.find(L"--cvec-preset") == std::wstring::npos);

    // When user explicitly enables 5120d CVec on ArcHitecture-X, build_server_argv emits --cvec-enabled on & --cvec-path.
    LauncherConfig cv_on_cfg = cfg;
    cv_on_cfg.cvec_enabled = true;
    cv_on_cfg.cvec_use_preset = false;
    cv_on_cfg.cvec_path = "models/control_vectors/ds41-selfcalib-over_refusal.gguf";
    cv_on_cfg.cvec_layer_start = 4;
    cv_on_cfg.cvec_layer_end = 36;
    const auto argv_on = build_server_argv(L"python.exe", L"own/serve/server.py", saved.wstring(), cv_on_cfg);
    std::wstring joined_on;
    for (const auto& a : argv_on) joined_on += a + L" ";
    CHECK(joined_on.find(L"--cvec-enabled on ") != std::wstring::npos);
    CHECK(joined_on.find(L"--cvec-path") != std::wstring::npos);
    CHECK(joined_on.find(L"ds41-selfcalib-over_refusal.gguf") != std::wstring::npos);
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

    // 5. v1.13.0 Control Vector 5120d support for ArcHitecture-X (default OFF, eligible=true)
    const VerifiedCvecPreset cvp = detect_verified_cvec_preset(xcfg, root);
    CHECK(cvp.kind == VerifiedModelKind::VerifiedDeepSeek41Normal);
    CHECK(cvp.eligible == true);
    CHECK(cvp.expected_dim == 5120);
    CHECK(cvp.layer_start == 4);
    CHECK(cvp.layer_end == 36);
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
    // Switching from Qwen3.8 to DeepSeek-V4.1 resets cvec_enabled to default OFF so stale 2560d vectors are never loaded on 5120d.
    CHECK(cfg.cvec_enabled == false);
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

void write_minimal_cvec_gguf(const fs::path& out_path, uint64_t dim, int layer_lo, int layer_hi) {
    std::error_code ec;
    if (out_path.has_parent_path()) fs::create_directories(out_path.parent_path(), ec);
    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    auto w32 = [&](uint32_t v) { ofs.write(reinterpret_cast<const char*>(&v), 4); };
    auto w64 = [&](uint64_t v) { ofs.write(reinterpret_cast<const char*>(&v), 8); };
    auto wstr = [&](const std::string& s) {
        w64(s.size());
        ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
    };
    const uint64_t n_tensors = static_cast<uint64_t>(layer_hi - layer_lo + 1);
    ofs.write("GGUF", 4);
    w32(3);          // version
    w64(n_tensors);  // tensor_count
    w64(0);          // kv_count
    uint64_t offset = 0;
    for (int l = layer_lo; l <= layer_hi; ++l) {
        wstr("direction." + std::to_string(l));
        w32(1);      // n_dims
        w64(dim);    // ne[0]
        w32(0);      // GGML_TYPE_F32
        w64(offset);
        offset += dim * 4;
    }
    const std::streampos pos = ofs.tellp();
    const size_t pad = (32 - (static_cast<size_t>(pos) % 32)) % 32;
    std::vector<char> zeros(pad, 0);
    if (!zeros.empty()) ofs.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
    std::vector<float> vec(static_cast<size_t>(dim), 0.0f);
    vec[0] = 1.0f;
    for (int l = layer_lo; l <= layer_hi; ++l) {
        ofs.write(reinterpret_cast<const char*>(vec.data()), static_cast<std::streamsize>(vec.size() * sizeof(float)));
    }
}

void test_v1130_factory_and_personal_profiles(const fs::path& root) {
    const fs::path work = root / L"v1130_profiles";
    const fs::path bin_dir = work / L"bin";
    write_text(bin_dir / L"architec.exe", "MZ");
    write_text(bin_dir / L"architec-q4.exe", "MZ");
    write_text(bin_dir / L"architec-ds4.exe", "MZ");
    write_text(bin_dir / L"architec-vision.exe", "MZ");
    write_text(bin_dir / L"architec-ds4-vision.exe", "MZ");

    // 1. Expand all 5 read-only factory profiles (X/H/N/L/S)
    LauncherConfig cfg;
    apply_factory_profile(FactoryProfileKind::H, cfg, work);
    CHECK(cfg.factory_profile == FactoryProfileKind::H);
    CHECK(cfg.model_name == "architec-ud-iq4-xs");
    CHECK(cfg.max_context == 262144);
    CHECK(cfg.cvec_layer_start == 4 && cfg.cvec_layer_end == 44);

    apply_factory_profile(FactoryProfileKind::N, cfg, work);
    CHECK(cfg.factory_profile == FactoryProfileKind::N);
    CHECK(cfg.model_name == "architec-iq3-s");
    CHECK(cfg.max_context == 262144);

    apply_factory_profile(FactoryProfileKind::L, cfg, work);
    CHECK(cfg.factory_profile == FactoryProfileKind::L);
    CHECK(cfg.max_context == 131072);

    apply_factory_profile(FactoryProfileKind::S, cfg, work);
    CHECK(cfg.factory_profile == FactoryProfileKind::S);
    CHECK(cfg.max_context == 65536);

    apply_factory_profile(FactoryProfileKind::X, cfg, work);
    CHECK(cfg.factory_profile == FactoryProfileKind::X);
    CHECK(cfg.protocol == "deepseek41");
    CHECK(cfg.keepwarm_s == 0.0);
    CHECK(cfg.ds4_speed_mode == Ds4SpeedMode::Lossless);

    // 2. Personal profile save / overwrite / delete + factory & prod protection
    std::string err;
    fs::path saved_p;
    CHECK(!save_personal_profile(work, "X", cfg, true, &saved_p, &err));
    CHECK(!save_personal_profile(work, "H", cfg, true, &saved_p, &err));
    CHECK(!save_personal_profile(work, "prod-architec-v1120", cfg, true, &saved_p, &err));
    CHECK(!save_personal_profile(work, "../escape", cfg, true, &saved_p, &err));

    CHECK(save_personal_profile(work, "my_daily_x", cfg, false, &saved_p, &err));
    CHECK(fs::is_regular_file(saved_p));
    CHECK(is_personal_profile_path(work, saved_p));
    // Duplicate rejected when allow_overwrite=false
    CHECK(!save_personal_profile(work, "my_daily_x", cfg, false, nullptr, &err));
    // Overwrite personal profile succeeds
    cfg.max_context = 131072;
    CHECK(overwrite_personal_profile(work, saved_p, cfg, &err));
    LauncherConfig loaded;
    CHECK(load_config_file(saved_p, loaded, &err));
    CHECK(loaded.max_context == 131072);

    // Overwrite & delete of protected prod profile must fail
    const fs::path prod_p = work / L"config" / L"prod-architec-v1120.json";
    write_text(prod_p, "{}\n");
    CHECK(is_protected_factory_or_prod_path(prod_p));
    CHECK(!overwrite_personal_profile(work, prod_p, cfg, &err));
    CHECK(!delete_personal_profile(work, prod_p, &err));
    CHECK(fs::is_regular_file(prod_p));

    // Delete personal profile succeeds
    const auto list_before = discover_personal_profiles(work);
    CHECK(list_before.size() == 1);
    CHECK(delete_personal_profile(work, saved_p, &err));
    CHECK(!fs::exists(saved_p));
}

void test_v1130_speed_modes_temp_and_reasoning(const fs::path& root) {
    const fs::path work = root / L"v1130_speed_temp";
    LauncherConfig cfg;
    cfg.exe = "bin/architec-ds4.exe";
    cfg.protocol = "deepseek41";
    cfg.pack_dir = "C:/models/pack_iq1s_p320";
    cfg.pack_flag_uses_pack_dir = true;
    cfg.keepwarm_s = 0.0;
    cfg.has_ds4_speed_mode = true;

    struct SpeedCase {
        Ds4SpeedMode mode;
        const char* exp_used;
        const char* exp_dyn;
        const char* exp_cm;
    };
    const SpeedCase scases[] = {
        {Ds4SpeedMode::Lossless, "6", "0", "1.0"},
        {Ds4SpeedMode::SmartHybrid, "6", "1", "0.85"},
        {Ds4SpeedMode::Turbo20Plus, "5", "1", ""},
        {Ds4SpeedMode::MaxSpeed, "4", "1", ""},
    };
    for (const auto& sc : scases) {
        cfg.ds4_speed_mode = sc.mode;
        JsonValue j = apply_config_to_json(cfg);
        const JsonValue* args = j.find("args");
        CHECK(args && args->is_array());
        if (args) {
            CHECK(get_arg_flag(*args, "--expert-used") == sc.exp_used);
            CHECK(get_arg_flag(*args, "--l1-dynamic-promote") == sc.exp_dyn);
            if (sc.exp_cm[0] != '\0') CHECK(get_arg_flag(*args, "--expert-cum-mass") == sc.exp_cm);
            bool has_flags = false;
            CHECK(infer_ds4_speed_mode_from_args(*args, has_flags) == sc.mode);
            CHECK(has_flags);
        }
    }

    // Temperature + Reasoning budget + Thinking OFF JSON round-trip & argv
    cfg.has_default_temperature = true;
    cfg.default_temperature = 0.6;
    cfg.reasoning_budget_tokens = 4096;
    cfg.default_enable_thinking_off = false;
    const fs::path p1 = work / L"temp_budget.json";
    std::string err;
    CHECK(save_config_file(p1, cfg, &err));
    LauncherConfig rt1;
    CHECK(load_config_file(p1, rt1, &err));
    CHECK(rt1.has_default_temperature == true);
    CHECK(rt1.default_temperature > 0.59 && rt1.default_temperature < 0.61);
    CHECK(rt1.reasoning_budget_tokens == 4096);
    CHECK(rt1.default_enable_thinking_off == false);

    auto argv1 = build_server_argv(L"python.exe", L"own/serve/server.py", p1.wstring(), rt1);
    std::wstring j1;
    for (const auto& a : argv1) j1 += a + L" ";
    CHECK(j1.find(L"--default-temperature 0.6 ") != std::wstring::npos);
    CHECK(j1.find(L"--reasoning-budget-tokens 4096 ") != std::wstring::npos);

    // Thinking OFF mode
    cfg.has_default_temperature = false;
    cfg.reasoning_budget_tokens = 0;
    cfg.default_enable_thinking_off = true;
    const fs::path p2 = work / L"think_off.json";
    CHECK(save_config_file(p2, cfg, &err));
    LauncherConfig rt2;
    CHECK(load_config_file(p2, rt2, &err));
    CHECK(rt2.has_default_temperature == false);
    CHECK(rt2.default_enable_thinking_off == true);
    auto argv2 = build_server_argv(L"python.exe", L"own/serve/server.py", p2.wstring(), rt2);
    std::wstring j2;
    for (const auto& a : argv2) j2 += a + L" ";
    CHECK(j2.find(L"--default-enable-thinking off ") != std::wstring::npos);
    CHECK(j2.find(L"--default-temperature") == std::wstring::npos);

    // Out-of-range temperature rejected by validate_launcher_config
    LauncherConfig bad_t = cfg;
    bad_t.has_default_temperature = true;
    bad_t.default_temperature = 3.5;
    CHECK(!validate_launcher_config(bad_t, false).empty());
}

void test_v1130_hw_diagnosis_and_ds4_guide(const fs::path& root) {
    const fs::path work = root / L"v1130_hw";
    LauncherConfig xcfg;
    xcfg.protocol = "deepseek41";
    xcfg.pack_dir = "C:/models/pack_iq1s_p320";
    xcfg.mirror_experts = "D:/models/experts.bin";
    xcfg.max_context = 262144;

    auto make_drive = [](const char* root_p, double free_g, double tot_g, int dev_no, const char* bus, bool nvme, bool slow) {
        StorageDriveInfo s{};
        s.root_path = root_p;
        s.free_gib = free_g;
        s.total_gib = tot_g;
        s.device_number = dev_no;
        s.bus_type = bus;
        s.is_nvme = nvme;
        s.is_sata_or_usb = slow;
        s.valid = true;
        return s;
    };

    // 1. 32 GB RAM host selecting X -> critical warning + recommends L
    HardwareSnapshot hw32{};
    hw32.cpu_isa = "AVX2";
    hw32.ram = RamStatus{32ull * kGiB, 48ull * kGiB, 20ull * kGiB};
    hw32.gpu.detected_via_dxgi = true;
    hw32.gpu.adapter_name = "Intel(R) Arc(TM) Pro B70 Graphics";
    hw32.gpu.dedicated_vram_gib = 32.0;
    hw32.gpu.is_igpu_uma = false;
    hw32.primary_drive = make_drive("C:\\", 400.0, 2000.0, 0, "NVMe", true, false);
    hw32.mirror_drive = make_drive("D:\\", 400.0, 2000.0, 0, "NVMe", true, false);  // SAME physical disk #0!
    const HardwareDiagnosis d32 = evaluate_hardware_diagnosis(hw32, xcfg, FactoryProfileKind::X);
    CHECK(d32.severity == "critical");
    CHECK(d32.recommended_profile == FactoryProfileKind::L);
    CHECK(d32.same_physical_disk_for_mirror == true);
    CHECK(!d32.warnings.empty());

    // 2. SATA drive warning on X (even with 64GB RAM & 32GB VRAM)
    HardwareSnapshot hw_sata{};
    hw_sata.cpu_isa = "AVX-512";
    hw_sata.ram = RamStatus{64ull * kGiB, 112ull * kGiB, 48ull * kGiB};
    hw_sata.gpu.detected_via_dxgi = true;
    hw_sata.gpu.adapter_name = "Intel(R) Arc(TM) Pro B70 Graphics";
    hw_sata.gpu.dedicated_vram_gib = 32.0;
    hw_sata.primary_drive = make_drive("C:\\", 500.0, 2000.0, 0, "NVMe", true, false);
    hw_sata.mirror_drive = make_drive("E:\\", 500.0, 2000.0, 1, "SATA", false, true);
    const HardwareDiagnosis dsata = evaluate_hardware_diagnosis(hw_sata, xcfg, FactoryProfileKind::X);
    CHECK(dsata.severity == "warning" || dsata.severity == "critical");
    CHECK(dsata.same_physical_disk_for_mirror == false);

    // 3. Ideal Dual-NVMe 64GB + 32GB B70 -> ok
    HardwareSnapshot hw_ok = hw_sata;
    hw_ok.mirror_drive = make_drive("X:\\", 600.0, 2000.0, 1, "NVMe", true, false);
    const HardwareDiagnosis dok = evaluate_hardware_diagnosis(hw_ok, xcfg, FactoryProfileKind::X);
    CHECK(dok.severity == "ok");
    CHECK(dok.recommended_profile == FactoryProfileKind::X);
    const fs::path diag_json = work / L"hardware-diagnosis.json";
    CHECK(write_hardware_diagnosis_json(diag_json, dok));
    CHECK(fs::is_regular_file(diag_json));

    // 4. iGPU UMA selecting H -> critical + recommends S
    HardwareSnapshot hw_uma{};
    hw_uma.cpu_isa = "AVX2";
    hw_uma.ram = RamStatus{32ull * kGiB, 64ull * kGiB, 20ull * kGiB};
    hw_uma.gpu.detected_via_dxgi = true;
    hw_uma.gpu.adapter_name = "Intel(R) Arc(TM) 140V GPU";
    hw_uma.gpu.dedicated_vram_gib = 0.5;
    hw_uma.gpu.is_igpu_uma = true;
    LauncherConfig hcfg;
    hcfg.model_name = "architec-ud-iq4-xs";
    hcfg.max_context = 262144;
    const HardwareDiagnosis duma = evaluate_hardware_diagnosis(hw_uma, hcfg, FactoryProfileKind::H);
    CHECK(duma.severity == "critical");
    CHECK(duma.recommended_profile == FactoryProfileKind::S);

    // 5. 4-step ArcHitecture-X Setup Guide traffic-light verification (Green when all assets & byte parity match)
    const fs::path p320 = work / L"pack_iq1s_p320";
    write_dummy_pack(p320, "DeepSeek-V4.1-Flash-1214-IQ1_S-00001-of-00006.gguf", "deepseek41");
    write_text(p320 / L"experts.bin", "EXPERTS_SAME_SIZE");
    write_text(p320 / L"tokenizer" / L"tokenizer.json", "{}");
    write_text(p320 / L"mmproj-Q8_0.gguf", "GGUF");
    const fs::path mir = work / L"mirror" / L"experts.bin";
    const fs::path eng = work / L"mirror" / L"engram_mxfp8.bin";
    const fs::path dsp = work / L"dspark" / L"dspark-DeepSeek-V4.1-Flash-1214-IQ2_XXS.gguf";
    write_text(mir, "EXPERTS_SAME_SIZE");
    write_text(eng, "ENGRAM");
    write_text(dsp, "DSPARK");
    const fs::path vis_bin = work / L"bin" / L"architec-ds4-vision.exe";
    write_text(vis_bin, "MZ");
    LauncherConfig gcfg = xcfg;
    gcfg.pack_dir = wide_to_utf8(p320.wstring());
    gcfg.mirror_experts = wide_to_utf8(mir.wstring());
    gcfg.engram_gguf = wide_to_utf8(eng.wstring());
    gcfg.dspark_gguf = wide_to_utf8(dsp.wstring());
    gcfg.vision_mmproj = wide_to_utf8((p320 / L"mmproj-Q8_0.gguf").wstring());
    gcfg.vision_exe = wide_to_utf8(vis_bin.wstring());
    const Ds4SetupGuideReport rep_green = evaluate_ds4_setup_guide(gcfg, work, hw_ok);
    CHECK(rep_green.overall == TrafficLight::Green);
    CHECK(rep_green.steps[0].light == TrafficLight::Green);
    CHECK(rep_green.steps[1].light == TrafficLight::Green);
    CHECK(rep_green.steps[2].light == TrafficLight::Green);
    CHECK(rep_green.steps[3].light == TrafficLight::Green);

    // Mirror byte mismatch -> Step 2 Red
    write_text(mir, "DIFF_SIZE");
    const Ds4SetupGuideReport rep_bad_mir = evaluate_ds4_setup_guide(gcfg, work, hw_ok);
    CHECK(rep_bad_mir.steps[1].light == TrafficLight::Red);
    CHECK(rep_bad_mir.overall == TrafficLight::Red);
}

void test_v1130_ds4_5120d_cvec_validation_and_calib_argv(const fs::path& root) {
    const fs::path work = root / L"v1130_cvec5120";
    const fs::path p320 = work / L"pack_iq1s_p320";
    write_dummy_pack(p320, "DeepSeek-V4.1-Flash-1214-IQ1_S-00001-of-00006.gguf", "deepseek41");

    const fs::path good_5120 = work / L"cvec_5120.gguf";
    const fs::path bad_2560 = work / L"cvec_2560.gguf";
    write_minimal_cvec_gguf(good_5120, 5120, 4, 36);
    write_minimal_cvec_gguf(bad_2560, 2560, 4, 36);

    LauncherConfig xcfg;
    xcfg.pack_dir = wide_to_utf8(p320.wstring());
    xcfg.protocol = "deepseek41";
    xcfg.cvec_enabled = true;
    xcfg.cvec_use_preset = false;
    xcfg.cvec_layer_start = 4;
    xcfg.cvec_layer_end = 36;
    xcfg.cvec_path = wide_to_utf8(good_5120.wstring());
    std::string verr;
    CHECK(validate_cvec_gguf_for_pack(xcfg, work, &verr));

    xcfg.cvec_path = wide_to_utf8(bad_2560.wstring());
    CHECK(!validate_cvec_gguf_for_pack(xcfg, work, &verr));

    CvecCalibParams cp;
    cp.python_exe = L"python.exe";
    cp.script_path = work / L"tools" / L"calibrate_cvec.py";
    cp.engine_exe = work / L"bin" / L"architec-ds4.exe";
    cp.root_dir = work;
    cp.cfg = xcfg;
    cp.preset = "over_refusal";
    cp.output_gguf = work / L"models" / L"control_vectors" / L"deepseek41-5120d-selfcalib-over_refusal.gguf";
    const auto argv = build_cvec_calibrate_argv(cp);
    std::wstring joined;
    for (const auto& a : argv) joined += a + L" ";
    CHECK(joined.find(L"--preset over_refusal ") != std::wstring::npos);
    CHECK(joined.find(L"architec-ds4.exe ") != std::wstring::npos);
    // Non-M5 DS4 argv must stay byte-identical to v1.14.4 (zero M5/v4 flag leakage)
    CHECK(joined.find(L"--probe-tokens 2 ") != std::wstring::npos);
    CHECK(joined.find(L"--max-pairs 12 ") != std::wstring::npos);
    CHECK(joined.find(L"--max-anchors 12 ") != std::wstring::npos);
    CHECK(joined.find(L"--smoke-max-new 24 ") != std::wstring::npos);
    CHECK(joined.find(L"--extra-arg=--no-dspark ") != std::wstring::npos);
    CHECK(joined.find(L"--extra-arg=--vram-reserve-gb ") != std::wstring::npos);
    CHECK(joined.find(L"--extra-arg=1.2 ") != std::wstring::npos);
    CHECK(joined.find(L"--extra-arg=--l2-gb ") != std::wstring::npos);
    CHECK(joined.find(L"--extra-arg=12.0 ") != std::wstring::npos);
    CHECK(joined.find(L"--extra-arg=--engram-lru-mb ") != std::wstring::npos);
    CHECK(joined.find(L"--extra-arg=256 ") != std::wstring::npos);
    CHECK(joined.find(L"--extra-arg=--no-l1-dynamic-promote ") != std::wstring::npos);
    CHECK(joined.find(L"--model-family ds4 ") != std::wstring::npos);
    CHECK(joined.find(L"--basis-mode") == std::wstring::npos);
    CHECK(joined.find(L"--pass2-on-policy") == std::wstring::npos);
    CHECK(joined.find(L"--no-pass2-on-policy") == std::wstring::npos);
    CHECK(joined.find(L"--tap-rollout") == std::wstring::npos);
    CHECK(joined.find(L"--rank") == std::wstring::npos);
}

void write_dummy_expert_profile(const fs::path& path, uint32_t n_layers, uint32_t n_experts) {
    std::error_code ec;
    if (path.has_parent_path()) fs::create_directories(path.parent_path(), ec);
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    const char magic[4] = {'S', 'T', 'R', 'P'};
    const uint32_t ver = 1u;
    ofs.write(magic, 4);
    ofs.write(reinterpret_cast<const char*>(&ver), sizeof(ver));
    ofs.write(reinterpret_cast<const char*>(&n_layers), sizeof(n_layers));
    ofs.write(reinterpret_cast<const char*>(&n_experts), sizeof(n_experts));
    std::vector<uint32_t> counts(static_cast<size_t>(n_layers) * n_experts, 1u);
    ofs.write(reinterpret_cast<const char*>(counts.data()), static_cast<std::streamsize>(counts.size() * sizeof(uint32_t)));
}

void test_xt9_ds4_cvec_isolation_and_asset_autofill(const fs::path& root) {
    const fs::path work = root / L"xt9_cvec_iso";
    const fs::path p320 = work / L"pack_iq1s_p320";
    write_dummy_pack(p320, "DeepSeek-V4.1-Flash-1214-IQ1_S-00001-of-00006.gguf", "deepseek41");
    const fs::path def_mir = work / L"mirror_iq1s_p320" / L"experts.bin";
    const fs::path def_eng = work / L"engram_mxfp8.bin";
    write_text(def_mir, "EXPERTS");
    write_text(def_eng, "ENGRAM");

    const fs::path bad_h_prof = work / L"data" / L"expert-profile-ud-iq4-xs-learned.bin";
    write_dummy_expert_profile(bad_h_prof, 48u, 512u);
    const fs::path good_ds4_init = p320 / L"expert-profile-init.bin";
    write_dummy_expert_profile(good_ds4_init, 40u, 320u);

    // 1. Simulate H -> X switch with leftover H/Q4/M5 flags in raw_json & struct fields.
    const std::string dirty_h_json = R"({
  "exe": "bin/architec-ds4.exe",
  "cwd": ".",
  "host": "127.0.0.1",
  "port": 8080,
  "model_name": "architec-x-deepseek41",
  "protocol": "deepseek41",
  "conversation_save": "data/conv.bin",
  "args": [
    "--pack", "data/packs/ud-iq4-xs",
    "--native", "data/native.gguf",
    "--ple-gguf", "data/ple.gguf",
    "--kv", "int8",
    "--mtp", "blk.40",
    "--spec-min-p", "0.05",
    "--conversation-cache-mib", "1024",
    "--prompt-cache-tail", "128",
    "--l2-gb", "42.5"
  ]
})";
    LauncherConfig cfg;
    std::string err;
    CHECK(load_config_from_json_string(dirty_h_json, cfg, &err));
    cfg.pack_dir = wide_to_utf8(p320.wstring());
    cfg.native_gguf = wide_to_utf8((work / L"leftover_native.gguf").wstring());
    cfg.ple_gguf = wide_to_utf8((work / L"leftover_ple.gguf").wstring());
    cfg.expert_profile = wide_to_utf8(bad_h_prof.wstring());
    cfg.conversation_save = "data/conv.bin";
    cfg.mtp_spec = "blk.40";
    cfg.mirror_experts.clear();
    cfg.engram_gguf.clear();

    // save_launcher_config must strip all non-DS4 flags, conversation_save, and mismatched (48, 512) expert profile.
    const fs::path saved = work / L"saved-ds4.json";
    CHECK(save_config_file(saved, cfg, &err));
    LauncherConfig rt;
    CHECK(load_config_file(saved, rt, &err));
    const JsonValue* rt_args = rt.raw_json.find("args");
    CHECK(rt_args && rt_args->is_array());
    if (rt_args) {
        CHECK(get_arg_flag(*rt_args, "--pack-dir") == wide_to_utf8(p320.wstring()));
        CHECK(get_arg_flag(*rt_args, "--pack").empty());
        CHECK(get_arg_flag(*rt_args, "--native").empty());
        CHECK(get_arg_flag(*rt_args, "--ple-gguf").empty());
        CHECK(get_arg_flag(*rt_args, "--kv").empty());
        CHECK(get_arg_flag(*rt_args, "--mtp").empty());
        CHECK(get_arg_flag(*rt_args, "--spec-min-p").empty());
        CHECK(get_arg_flag(*rt_args, "--conversation-cache-mib").empty());
        CHECK(get_arg_flag(*rt_args, "--prompt-cache-tail").empty());
        CHECK(get_arg_flag(*rt_args, "--expert-profile").empty());
        CHECK(get_arg_flag(*rt_args, "--l2-gb") == "42.5");
    }
    CHECK(rt.raw_json.find("conversation_save") == nullptr);

    // 2. build_cvec_calibrate_argv after H -> X switch with missing mirror/engram and leftover native/ple/H-profile.
    CvecCalibParams cp;
    cp.python_exe = L"python.exe";
    cp.script_path = work / L"tools" / L"calibrate_cvec.py";
    cp.engine_exe = work / L"bin" / L"architec-ds4.exe";
    cp.root_dir = work;
    cp.cfg = cfg;
    cp.preset = "ja_natural";
    cp.output_gguf = work / L"models" / L"control_vectors" / L"ds4-ja_natural.gguf";
    cp.ds4_defaults.pack_p320 = p320;
    cp.ds4_defaults.mirror_p320 = def_mir;
    cp.ds4_defaults.engram_mxfp8 = def_eng;

    const auto argv = build_cvec_calibrate_argv(cp);
    std::wstring joined;
    for (const auto& a : argv) joined += a + L" ";
    CHECK(joined.find(L"--model-family ds4 ") != std::wstring::npos);
    CHECK(joined.find(L"--native") == std::wstring::npos);
    CHECK(joined.find(L"--ple-gguf") == std::wstring::npos);
    CHECK(joined.find(L"--extra-arg=--mirror-experts ") != std::wstring::npos);
    CHECK(joined.find(L"--extra-arg=" + def_mir.wstring() + L" ") != std::wstring::npos);
    CHECK(joined.find(L"--extra-arg=--engram-gguf ") != std::wstring::npos);
    CHECK(joined.find(L"--extra-arg=" + def_eng.wstring() + L" ") != std::wstring::npos);
    CHECK(joined.find(L"--extra-arg=--l2-gb ") != std::wstring::npos);
    CHECK(joined.find(L"--extra-arg=12.0 ") != std::wstring::npos);
    CHECK(joined.find(L"--extra-arg=--engram-lru-mb ") != std::wstring::npos);
    CHECK(joined.find(L"--extra-arg=256 ") != std::wstring::npos);
    CHECK(joined.find(L"--extra-arg=--no-l1-dynamic-promote ") != std::wstring::npos);
    CHECK(joined.find(L"--extra-arg=--no-dspark ") != std::wstring::npos);
    // Bad (48, 512) H profile rejected; fallback to valid (40, 320) pack_dir/expert-profile-init.bin
    CHECK(joined.find(bad_h_prof.wstring()) == std::wstring::npos);
    CHECK(joined.find(L"--extra-arg=--expert-profile ") != std::wstring::npos);
    CHECK(joined.find(L"--extra-arg=" + good_ds4_init.wstring() + L" ") != std::wstring::npos);

    // 3. Explicit extra_engine_args override prevents duplicate --l2-gb / --engram-lru-mb injection.
    cp.extra_engine_args = {"--l2-gb", "16.0", "--engram-lru-mb", "512"};
    const auto argv_ov = build_cvec_calibrate_argv(cp);
    std::wstring joined_ov;
    for (const auto& a : argv_ov) joined_ov += a + L" ";
    CHECK(joined_ov.find(L"--extra-arg=12.0 ") == std::wstring::npos);
    CHECK(joined_ov.find(L"--extra-arg=16.0 ") != std::wstring::npos);
    CHECK(joined_ov.find(L"--extra-arg=256 ") == std::wstring::npos);
    CHECK(joined_ov.find(L"--extra-arg=512 ") != std::wstring::npos);
}

void test_h_to_x_and_m5_switch_strips_all_conv_cache_flags_and_restores_ds4_defaults(const fs::path& root) {
    const fs::path work = root / L"h_to_x_switch_clean";
    const fs::path bin_dir = work / L"bin";
    write_text(bin_dir / L"architec.exe", "MZ");
    write_text(bin_dir / L"architec-ds4.exe", "MZ");
    write_text(bin_dir / L"architec-m5.exe", "MZ");
    write_text(bin_dir / L"architec-vision.exe", "MZ");
    write_text(bin_dir / L"architec-ds4-vision.exe", "MZ");

    const fs::path p320 = work / L"ds4_pack" / L"pack_iq1s_p320";
    write_dummy_pack(p320, "DeepSeek-V4.1-Flash-1214-IQ1_S-00001-of-00006.gguf", "deepseek41");
    write_text(p320 / L"dense.bin", "DENSE");
    write_text(p320 / L"experts.bin", "EXP");
    write_text(p320 / L"mmproj-Q8_0.gguf", "GGUF");
    write_text(p320 / L"header_shard1.gguf", "GGUF");
    {
        std::ofstream ofs(p320 / L"expert-profile-init.bin", std::ios::binary);
        const uint32_t hdr[6] = {0x50525453u, 1u, 40u, 320u, 100u, 0u};
        ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    }
    const fs::path def_mir = work / L"mirror" / L"experts.bin";
    const fs::path def_eng = work / L"mirror" / L"engram_mxfp8.bin";
    const fs::path def_dsp = work / L"dspark" / L"dspark-DeepSeek-V4.1-Flash-1214-IQ2_XXS.gguf";
    write_text(def_mir, "MIR");
    write_text(def_eng, "ENG");
    write_text(def_dsp, "DSP");

    auto jesc = [](const std::string& s) {
        std::string out;
        out.reserve(s.size() + 16);
        for (char c : s) {
            if (c == '\\') out += "\\\\";
            else if (c == '"') out += "\\\"";
            else out.push_back(c);
        }
        return out;
    };

    // Exact H prod-architec-v1170.json structure including standalone switches --prompt-cache-tail / --prompt-cache-spread
    // and value-taking --conversation-cache-* flags + H-only expert_profile_save / env.
    const std::string h_prod_json =
        "{"
        "\"exe\":\"" + jesc(wide_to_utf8((bin_dir / L"architec.exe").wstring())) + "\","
        "\"args\":["
        "\"--pack\",\"models/packs/ud_iq4_xs\","
        "\"--native\",\"models/gguf/ud_iq4_xs/Qwen3.8-00001.gguf\","
        "\"--ple-gguf\",\"models/gguf/ud_iq4_xs/Qwen3.8-00004.gguf\","
        "\"--expert-profile\",\"data/expert-profile.bin\","
        "\"--expert-cache\",\"auto\","
        "\"--pcie-frac\",\"0.00\","
        "\"--prefill\",\"auto\","
        "\"--spec\",\"4\","
        "\"--mtp\",\"models/mtp/rt\","
        "\"--max-context\",\"262144\","
        "\"--kv\",\"int8\","
        "\"--spec-min-p\",\"0.70\","
        "\"--conversation-cache-mib\",\"3072\","
        "\"--conversation-cache-min-free-mib\",\"512\","
        "\"--prompt-cache-tail\","
        "\"--conversation-cache-park-gain\",\"2048\","
        "\"--prompt-cache-spread\","
        "\"--conversation-cache-min-tokens\",\"8192\""
        "],"
        "\"cwd\":\"" + jesc(wide_to_utf8(work.wstring())) + "\","
        "\"model_name\":\"architec-ud-iq4-xs\","
        "\"env\":{\"ZES_ENABLE_SYSMAN\":\"1\",\"ARCHI_ROUTE_PRIOR\":\"1.5\",\"ARCHI_KVA\":\"1\",\"ARCHI_POLICY_OWN\":\"2\"},"
        "\"conversation_save\":\"data/conv-sessions-ud-iq4-xs\","
        "\"conversation_save_compress\":true,"
        "\"expert_profile_save\":\"data/expert-profile-ud-iq4-xs-learned.bin\","
        "\"keepwarm\":25,"
        "\"vision\":{\"exe\":\"" + jesc(wide_to_utf8((bin_dir / L"architec-vision.exe").wstring())) + "\"}"
        "}";

    LauncherConfig cfg;
    CHECK(load_config_from_json_string(h_prod_json, cfg));
    Ds4DefaultAssetPaths ddefs;
    ddefs.pack_p320 = p320;
    ddefs.mirror_p320 = def_mir;
    ddefs.engram_mxfp8 = def_eng;
    ddefs.dspark_compact = def_dsp;
    apply_factory_profile(FactoryProfileKind::X, cfg, work, work / L"models", nullptr, ddefs);

    const fs::path out_x = work / L"launcher-active-x.json";
    CHECK(save_config_file(out_x, cfg));
    LauncherConfig rt;
    CHECK(load_config_file(out_x, rt));
    const JsonValue* rt_args = rt.raw_json.find("args");
    CHECK(rt_args != nullptr && rt_args->is_array());
    if (rt_args && rt_args->is_array()) {
        // Zero leftover H flags or orphan numeric tokens (like "2048" from --prompt-cache-tail bug).
        for (const auto& item : rt_args->aval) {
            CHECK(item.is_string());
            CHECK(item.sval != "2048");
            CHECK(item.sval != "--conversation-cache-mib");
            CHECK(item.sval != "--conversation-cache-min-free-mib");
            CHECK(item.sval != "--prompt-cache-tail");
            CHECK(item.sval != "--conversation-cache-park-gain");
            CHECK(item.sval != "--prompt-cache-spread");
            CHECK(item.sval != "--conversation-cache-min-tokens");
            CHECK(item.sval != "--native");
            CHECK(item.sval != "--ple-gguf");
            CHECK(item.sval != "--kv");
            CHECK(item.sval != "--mtp");
            CHECK(item.sval != "--spec");
        }
        // DS4 safe production defaults auto-populated.
        CHECK(get_arg_flag(*rt_args, "--pack-dir") == wide_to_utf8(p320.wstring()));
        CHECK(get_arg_flag(*rt_args, "--mirror-experts") == wide_to_utf8(def_mir.wstring()));
        CHECK(get_arg_flag(*rt_args, "--engram-gguf") == wide_to_utf8(def_eng.wstring()));
        CHECK(get_arg_flag(*rt_args, "--dspark-gguf") == wide_to_utf8(def_dsp.wstring()));
        CHECK(get_arg_flag(*rt_args, "--l2-gb") == "42.5");
        CHECK(get_arg_flag(*rt_args, "--vram-reserve-gb") == "1.2");
        CHECK(get_arg_flag(*rt_args, "--threads") == "16");
        CHECK(get_arg_flag(*rt_args, "--pcie-split") == "1");
        CHECK(get_arg_flag(*rt_args, "--l2-gpu-split") == "1.0");
        CHECK(get_arg_flag(*rt_args, "--engram-lru-mb") == "1024");
        CHECK(get_arg_flag(*rt_args, "--dspark-draft-max") == "5");
        CHECK(get_arg_flag(*rt_args, "--dspark-p-min") == "0.45");
    }
    // Top-level H artifacts stripped.
    CHECK(rt.raw_json.find("conversation_save") == nullptr);
    CHECK(rt.raw_json.find("conversation_save_compress") == nullptr);
    CHECK(rt.raw_json.find("expert_profile_save") == nullptr);
    const JsonValue* env_obj = rt.raw_json.find("env");
    CHECK(env_obj != nullptr && env_obj->is_object());
    if (env_obj && env_obj->is_object()) {
        CHECK(env_obj->find("ARCHI_ROUTE_PRIOR") == nullptr);
        CHECK(env_obj->find("ARCHI_KVA") == nullptr);
        CHECK(env_obj->find("ARCHI_POLICY_OWN") == nullptr);
        CHECK(env_obj->find("ZES_ENABLE_SYSMAN") != nullptr);
        CHECK(env_obj->find("SYCL_CACHE_PERSISTENT") != nullptr);
    }

    // Also verify H -> M5 strips all conversation/prompt-cache flags without leaving orphan "2048".
    LauncherConfig cfg_m5;
    CHECK(load_config_from_json_string(h_prod_json, cfg_m5));
    cfg_m5.exe = wide_to_utf8((bin_dir / L"architec-m5.exe").wstring());
    cfg_m5.protocol = "mistral5";
    cfg_m5.m5_model_gguf = "X:\\models\\nemochonk\\model.gguf";
    const fs::path out_m5 = work / L"launcher-active-m5.json";
    CHECK(save_config_file(out_m5, cfg_m5));
    LauncherConfig rt_m5;
    CHECK(load_config_file(out_m5, rt_m5));
    const JsonValue* m5_args = rt_m5.raw_json.find("args");
    CHECK(m5_args != nullptr && m5_args->is_array());
    if (m5_args && m5_args->is_array()) {
        for (const auto& item : m5_args->aval) {
            CHECK(item.sval != "2048");
            CHECK(item.sval != "--conversation-cache-min-free-mib");
            CHECK(item.sval != "--prompt-cache-tail");
            CHECK(item.sval != "--conversation-cache-park-gain");
            CHECK(item.sval != "--prompt-cache-spread");
            CHECK(item.sval != "--conversation-cache-min-tokens");
        }
    }
    CHECK(rt_m5.raw_json.find("conversation_save_compress") == nullptr);
}

}  // namespace

int main() {
    const fs::path tmp = make_temp_dir(L"ds5");
    test_prod_architec_x_json_roundtrip(tmp);
    test_pack_classification_and_binary_resolution(tmp);
    test_sync_companions_and_ds4_assets(tmp);
    test_existing_five_profiles_non_regression(tmp);
    test_xt6_p320_priority_and_strp_init_fix(tmp);
    test_v1130_factory_and_personal_profiles(tmp);
    test_v1130_speed_modes_temp_and_reasoning(tmp);
    test_v1130_hw_diagnosis_and_ds4_guide(tmp);
    test_v1130_ds4_5120d_cvec_validation_and_calib_argv(tmp);
    test_xt9_ds4_cvec_isolation_and_asset_autofill(tmp);
    test_h_to_x_and_m5_switch_strips_all_conv_cache_flags_and_restores_ds4_defaults(tmp);
    std::error_code ec;
    fs::remove_all(tmp, ec);
    std::printf("[archi_ds4_launcher_test] PASS=%d FAIL=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
