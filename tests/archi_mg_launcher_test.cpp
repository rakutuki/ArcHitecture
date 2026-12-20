// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// tests/archi_mg_launcher_test.cpp - Unit tests for ArcHitecture-MG Win32 GUI launcher integration:
//   (1) FactoryProfileKind::MG parsing, label, expansion, and inference
//   (2) 4-stage MgBehaviorProfile (strict_guard / standard / coding_agent / creative) defaults
//   (3) JSON round-trip (config/prod-architec-mg-v1150.json compatibility)
//   (4) Hardware diagnosis for MG (32 GB B70 OK vs 16 GB critical warning)
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>

#include "launcher/env_detector.hpp"
#include "launcher/launcher_config.hpp"

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fail;
    }
}

} // namespace

int main() {
    using namespace archi::launcher;

    // 1. FactoryProfileKind::MG parsing & labels
    check(parse_factory_profile_id("MG") == FactoryProfileKind::MG, "parse MG");
    check(parse_factory_profile_id("architec-mg") == FactoryProfileKind::MG, "parse architec-mg");
    check(parse_factory_profile_id("muse-glimmer") == FactoryProfileKind::MG, "parse muse-glimmer");
    check(factory_profile_id(FactoryProfileKind::MG) == "MG", "id == MG");
    check(std::string(factory_profile_label_ja(FactoryProfileKind::MG)).find("Muse Glimmer") != std::string::npos,
          "label contains Muse Glimmer");

    // 2. Factory profile expansion
    LauncherConfig cfg{};
    apply_factory_profile(FactoryProfileKind::MG, cfg, std::filesystem::path{});
    check(cfg.factory_profile == FactoryProfileKind::MG, "factory_profile == MG");
    check(cfg.protocol == "muse_glimmer", "protocol == muse_glimmer");
    check(cfg.model_name == "architec-mg-30b", "model_name == architec-mg-30b");
    check(cfg.max_context == 32768, "default max_context == 32768");
    check(cfg.mg_image_max_tokens == 4096, "image_max_tokens == 4096");
    check(cfg.default_reasoning_effort == "medium", "default reasoning_effort == medium");
    check(std::fabs(cfg.default_temperature - 1.0) < 1e-6, "default temp == 1.0");
    check(!cfg.lang_guard_enabled && cfg.lang_guard_mode == "off", "lang_guard off for MG");
    check(is_mg_config_hint(cfg), "is_mg_config_hint true");
    check(!is_m5_config_hint(cfg), "is_m5_config_hint false");
    check(infer_factory_profile_from_config(cfg) == FactoryProfileKind::MG, "infer == MG");

    // 3. 4-stage MgBehaviorProfile switching
    apply_mg_behavior_profile_defaults(cfg, MgBehaviorProfile::StrictGuard);
    check(mg_behavior_profile_id(cfg.mg_behavior_profile) == "strict_guard", "strict_guard id");
    check(cfg.cvec_enabled && cfg.cvec_layer_start == 20 && cfg.cvec_layer_end == 42, "strict_guard L20..42");
    check(std::fabs(cfg.cvec_scale - 0.35) < 1e-6, "strict_guard default scale 0.35");

    apply_mg_behavior_profile_defaults(cfg, MgBehaviorProfile::CodingAgent);
    check(mg_behavior_profile_id(cfg.mg_behavior_profile) == "coding_agent", "coding_agent id");
    check(cfg.default_reasoning_effort == "high" && !cfg.cvec_enabled, "coding_agent high + cvec off");

    apply_mg_behavior_profile_defaults(cfg, MgBehaviorProfile::Creative);
    check(mg_behavior_profile_id(cfg.mg_behavior_profile) == "creative", "creative id");
    check(cfg.cvec_enabled && cfg.cvec_layer_start == 8 && cfg.cvec_layer_end == 46, "creative L08..46");
    check(std::fabs(cfg.cvec_scale - 1.0) < 1e-6, "creative scale 1.0");

    // 4. JSON round-trip
    const JsonValue j = apply_config_to_json(cfg);
    LauncherConfig rt{};
    std::string jerr;
    check(load_config_from_json_string(dump_json(j, 2), rt, &jerr), "load_config_from_json_string OK");
    check(is_mg_config_hint(rt), "round-trip is_mg_config_hint");
    check(rt.mg_behavior_profile == MgBehaviorProfile::Creative, "round-trip mg_profile");
    check(rt.mg_image_max_tokens == 4096, "round-trip image_max_tokens");
    check(rt.mg_model_gguf.find("Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf") != std::string::npos, "round-trip model");
    check(rt.mg_mmproj_gguf.find("mmproj-Muse-Glimmer-1.5-30B-BF16.gguf") != std::string::npos, "round-trip mmproj");
    check(rt.mg_dflash_gguf.find("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf") != std::string::npos, "round-trip dflash");
    check(rt.mg_draft_gear == "auto", "round-trip draft_gear == auto");

    // 4b. Custom draft_gear round-trip
    cfg.mg_draft_gear = "k7";
    const JsonValue j_k7 = apply_config_to_json(cfg);
    LauncherConfig rt_k7{};
    check(load_config_from_json_string(dump_json(j_k7, 2), rt_k7, &jerr), "load k7 JSON OK");
    check(rt_k7.mg_draft_gear == "k7", "round-trip draft_gear == k7");

    // 5. Hardware diagnosis (B70 32 GB OK vs 16 GB critical)
    constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;
    HardwareSnapshot hw_ok{};
    hw_ok.ram = {64ull * kGiB, 96ull * kGiB, 48ull * kGiB};
    hw_ok.gpu = {"Intel(R) Arc(TM) Pro B70", 32ull * kGiB, 32ull * kGiB, 32.0, 32.0, 0x8086, 0, false, true};
    hw_ok.primary_drive = {"X:\\", 250ull * kGiB, 1000ull * kGiB, 250.0, 1000.0, 1, 1, "NVMe", true, false, true};
    const auto d_ok = evaluate_hardware_diagnosis(hw_ok, cfg, FactoryProfileKind::MG);
    check(d_ok.severity == "ok", "B70 32GB severity == ok");

    HardwareSnapshot hw_low = hw_ok;
    hw_low.gpu.dedicated_vram_gib = 16.0;
    const auto d_low = evaluate_hardware_diagnosis(hw_low, cfg, FactoryProfileKind::MG);
    check(d_low.severity == "critical", "16GB VRAM severity == critical for MG");

    // 6. External MG model discovery, classification (must NOT misclassify UD-Q4_K_XL as Qwen4),
    //    H -> MG -> H profile switching, engine-v1150mg sibling exe resolution, and clean JSON args.
    {
        namespace fs = std::filesystem;
        std::error_code ec;
        const fs::path tmp = fs::temp_directory_path(ec) / L"archi_mg_launcher_test_sandbox";
        fs::remove_all(tmp, ec);
        const fs::path root = tmp / L"prod";
        const fs::path eng_dir = root / L"engine-v1150mg-484ad4a0";
        const fs::path vis_dir = root / L"vision-v1150mg-2c04c3f7";
        const fs::path h_pack = root / L"models" / L"packs" / L"ud_iq4_xs";
        const fs::path mg_dir = tmp / L"ext_models" / L"muse-glimmer-1.5";
        fs::create_directories(eng_dir, ec);
        fs::create_directories(vis_dir, ec);
        fs::create_directories(h_pack / L"tokenizer", ec);
        fs::create_directories(mg_dir, ec);

        auto touch = [](const fs::path& p, const char* content = "stub") {
            std::ofstream ofs(p, std::ios::binary);
            ofs << content;
        };
        touch(eng_dir / L"architec.exe", "MZ");
        touch(eng_dir / L"architec-mg.exe", "MZ");
        touch(vis_dir / L"architec-vision.exe", "MZ");
        touch(h_pack / L"dense.bin", "d");
        touch(h_pack / L"experts.bin", "e");
        touch(mg_dir / L"Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", "GGUF");
        touch(mg_dir / L"mmproj-Muse-Glimmer-1.5-30B-BF16.gguf", "GGUF");
        touch(mg_dir / L"dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", "GGUF");
        touch(mg_dir / L"mg_strict_guard_additive_rms.gguf", "GGUF");
        touch(mg_dir / L"mg_creative_project_orth_be.gguf", "GGUF");

        // Classification must recognize MG (not Qwen4 despite "UD-Q4_K_XL" in filename)
        const ModelPackInfo mi = classify_model_pack(mg_dir);
        check(mi.kind == ModelPackKind::MuseGlimmer_30B, "classify_model_pack -> MuseGlimmer_30B");
        check(mi.display_name.find("Muse Glimmer 1.5") != std::string::npos, "MG display name");
        check(is_valid_mg_model_path(mg_dir), "is_valid_mg_model_path true");

        // Discovery with include_external_defaults=true must find both H and MG
        LauncherConfig sw{};
        sw.exe = wide_to_utf8((eng_dir / L"architec.exe").wstring());
        sw.vision_exe = wide_to_utf8((vis_dir / L"architec-vision.exe").wstring());
        sw.pack_dir = wide_to_utf8(h_pack.wstring());
        sw.native_gguf = wide_to_utf8((root / L"models" / L"gguf" / L"ud_iq4_xs" / L"Qwen3.8.gguf").wstring());
        sw.tokenizer_dir = wide_to_utf8((h_pack / L"tokenizer").wstring());
        sw.model_name = "architec-ud-iq4-xs";

        MgDefaultAssetPaths mg_defs{mg_dir};
        M5DefaultAssetPaths m5_defs{tmp / L"nonexistent_m5"};
        const auto packs_iso = discover_model_packs(sw, root, {}, false, m5_defs, false, mg_defs);
        check(packs_iso.size() == 1, "isolated discover_model_packs does not leak external MG dir");
        const auto packs_ext = discover_model_packs(sw, root, {}, false, m5_defs, true, mg_defs);
        check(packs_ext.size() == 2, "external discover_model_packs includes H and MG");
        bool saw_mg = false;
        for (const auto& p : packs_ext) {
            if (classify_model_pack(p).kind == ModelPackKind::MuseGlimmer_30B) saw_mg = true;
        }
        check(saw_mg, "discovered packs contain MuseGlimmer_30B");

        // Switch H -> MG via apply_factory_profile: pack_dir, exe, companions, JSON must all switch cleanly
        apply_factory_profile(FactoryProfileKind::MG, sw, root, {}, nullptr, Ds4DefaultAssetPaths{}, m5_defs, mg_defs);
        check(classify_model_pack(fs::path(utf8_to_wide(sw.pack_dir))).kind == ModelPackKind::MuseGlimmer_30B,
              "H->MG switches pack_dir to MG dir");
        check(sw.exe.find("architec-mg.exe") != std::string::npos &&
                  sw.exe.find("engine-v1150mg-484ad4a0") != std::string::npos,
              "H->MG resolves sibling engine-v1150mg-484ad4a0/architec-mg.exe");
        check(sw.mg_model_gguf.find("Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf") != std::string::npos, "H->MG model");
        check(sw.mg_mmproj_gguf.find("mmproj-Muse-Glimmer-1.5-30B-BF16.gguf") != std::string::npos, "H->MG mmproj");
        check(sw.mg_dflash_gguf.find("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf") != std::string::npos, "H->MG dflash");

        const JsonValue j_mg = apply_config_to_json(sw);
        const JsonValue* j_args = j_mg.find("args");
        check(j_args && j_args->is_array() && j_args->aval.empty(), "MG JSON has empty args (no H --pack leak)");
        check(j_mg.find("tokenizer") == nullptr, "MG JSON omits H tokenizer");
        check(j_mg.find("vision") == nullptr, "MG JSON omits external H vision object");
        check(j_mg.find("cvec_files") != nullptr && j_mg.find("cvec_files")->is_object(), "MG JSON populates cvec_files");

        // detect_environment recognizes MG model pack & engine exe
        const EnvironmentStatus env_mg = detect_environment(root, &sw, false, m5_defs);
        check(env_mg.has_engine_exe, "detect_environment MG has_engine_exe");
        check(env_mg.has_model_pack, "detect_environment MG has_model_pack");
        check(env_mg.has_native_gguf, "detect_environment MG has_native_gguf");

        // Switch MG -> H back: restores architec.exe & clears muse_glimmer protocol
        apply_factory_profile(FactoryProfileKind::H, sw, root, {}, nullptr, Ds4DefaultAssetPaths{}, m5_defs, mg_defs);
        check(sw.protocol.empty(), "MG->H clears muse_glimmer protocol");
        check(sw.exe.find("architec.exe") != std::string::npos && sw.exe.find("architec-mg") == std::string::npos,
              "MG->H restores architec.exe");
        check(classify_model_pack(fs::path(utf8_to_wide(sw.pack_dir))).kind == ModelPackKind::UDIQ4XS,
              "MG->H restores UDIQ4XS pack_dir");

        fs::remove_all(tmp, ec);
    }

    if (g_fail == 0) {
        std::printf("[PASS] archi_mg_launcher_test: ALL CHECKS PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] archi_mg_launcher_test: %d failures\n", g_fail);
    return 1;
}
