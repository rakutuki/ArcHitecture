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

        // 7. MG Control Vector discovery priority, cvec.* metadata inspection, calibration script & argv
        {
            auto write_mini_cvec_gguf = [](const fs::path& out_p, uint64_t dim, int lo, int hi, int rank,
                                           const std::string& mode, const std::string& preset, float rec_scale) {
                std::ofstream ofs(out_p, std::ios::binary | std::ios::trunc);
                auto wr_u32 = [&](uint32_t v) { ofs.write(reinterpret_cast<const char*>(&v), 4); };
                auto wr_u64 = [&](uint64_t v) { ofs.write(reinterpret_cast<const char*>(&v), 8); };
                auto wr_f32 = [&](float v) { ofs.write(reinterpret_cast<const char*>(&v), 4); };
                auto wr_str = [&](const std::string& s) {
                    wr_u64(static_cast<uint64_t>(s.size()));
                    if (!s.empty()) ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
                };
                const bool has_meta = !mode.empty();
                const uint64_t n_t = static_cast<uint64_t>((hi - lo + 1) * rank);
                const uint64_t n_kv = has_meta ? 7ull : 1ull;
                ofs.write("GGUF", 4);
                wr_u32(3u);
                wr_u64(n_t);
                wr_u64(n_kv);
                wr_str("general.architecture"); wr_u32(8u); wr_str("controlvector");
                if (has_meta) {
                    wr_str("cvec.mode"); wr_u32(8u); wr_str(mode);
                    wr_str("cvec.preset"); wr_u32(8u); wr_str(preset);
                    wr_str("cvec.layer_start"); wr_u32(4u); wr_u32(static_cast<uint32_t>(lo));
                    wr_str("cvec.layer_end"); wr_u32(4u); wr_u32(static_cast<uint32_t>(hi));
                    wr_str("cvec.rank"); wr_u32(4u); wr_u32(static_cast<uint32_t>(rank));
                    wr_str("cvec.recommended_scale"); wr_u32(6u); wr_f32(rec_scale);
                }
                uint64_t off = 0;
                for (int r = 0; r < rank; ++r) {
                    const std::string pfx = (r == 0) ? "direction." : ("direction" + std::to_string(r + 1) + ".");
                    for (int l = lo; l <= hi; ++l) {
                        wr_str(pfx + std::to_string(l));
                        wr_u32(1u);
                        wr_u64(dim);
                        wr_u32(0u);
                        wr_u64(off);
                        off += dim * 4ull;
                    }
                }
            };

            const ModelCvecExpectation exp_mg = expected_cvec_for_pack(ModelPackKind::MuseGlimmer_30B);
            check(exp_mg.expected_dim == 6656 && exp_mg.n_layers == 52 &&
                      exp_mg.default_start == 8 && exp_mg.default_end == 46,
                  "expected_cvec_for_pack(MuseGlimmer_30B) == {6656, 52, 8, 46}");

            const fs::path seed_p = mg_dir / L"Muse-Glimmer-1.5-30B-refusal-direction.gguf";
            const fs::path cr_p = mg_dir / L"mg_creative_project_orth_be.gguf";
            const fs::path sg_p = mg_dir / L"mg_strict_guard_additive_rms.gguf";
            write_mini_cvec_gguf(seed_p, 6656, 1, 51, 1, "", "", 0.0f);
            write_mini_cvec_gguf(cr_p, 6656, 8, 46, 4, "project_orth", "creative", 1.0f);
            write_mini_cvec_gguf(sg_p, 6656, 20, 42, 1, "additive_rms", "strict_guard", 0.35f);

            const CvecGgufInspectResult cr_insp = inspect_cvec_gguf_header(cr_p);
            check(cr_insp.ok && cr_insp.dim == 6656 && cr_insp.rank == 4, "inspect MG creative GGUF ok/dim/rank");
            check(cr_insp.has_recommended_scale && std::fabs(cr_insp.recommended_scale - 1.0) < 1e-5,
                  "inspect MG cvec.recommended_scale == 1.0");
            check(cr_insp.meta_layer_start == 8 && cr_insp.meta_layer_end == 46, "inspect MG cvec.layer_start/end 8..46");
            check(cr_insp.mode == "project_orth" && cr_insp.preset == "creative", "inspect MG cvec.mode/preset");

            const CvecGgufInspectResult sg_insp = inspect_cvec_gguf_header(sg_p);
            check(sg_insp.ok && sg_insp.has_recommended_scale && std::fabs(sg_insp.recommended_scale - 0.35) < 1e-5,
                  "inspect MG strict_guard recommended_scale == 0.35");
            check(sg_insp.mode == "additive_rms" && sg_insp.meta_layer_start == 20 && sg_insp.meta_layer_end == 42,
                  "inspect MG strict_guard mode/layers");

            // Discovery must prefer calibrated mg_creative_project_orth_be.gguf over raw refusal-direction seed
            const fs::path def_cv = find_local_default_cvec_gguf(mg_dir, root, root / L"models", exp_mg);
            check(def_cv.filename() == L"mg_creative_project_orth_be.gguf",
                  "find_local_default_cvec_gguf prefers mg_creative_project_orth_be.gguf over seed");

            // Switch to MG and verify detect_verified_cvec_preset & sync_cvec_metadata_to_config
            apply_factory_profile(FactoryProfileKind::MG, sw, root, {}, nullptr, Ds4DefaultAssetPaths{}, m5_defs, mg_defs);
            const VerifiedCvecPreset vp = detect_verified_cvec_preset(sw, root, root / L"models");
            check(vp.eligible && vp.has_default_gguf && vp.expected_dim == 6656, "MG VerifiedCvecPreset eligible/6656d");
            check(vp.default_gguf_path.filename() == L"mg_creative_project_orth_be.gguf", "MG preset default == creative");
            check(vp.mode == "project" && vp.layer_start == 8 && vp.layer_end == 46 && vp.rank == 4,
                  "MG preset mode/layers/rank");

            LauncherConfig sg_cfg = sw;
            sg_cfg.cvec_enabled = true;
            sg_cfg.cvec_path = wide_to_utf8(sg_p.wstring());
            check(sync_cvec_metadata_to_config(sg_cfg, sg_p, 51, false), "sync_cvec_metadata_to_config strict_guard");
            check(sg_cfg.cvec_mode == "add" && sg_cfg.cvec_layer_start == 20 && sg_cfg.cvec_layer_end == 42 &&
                      std::fabs(sg_cfg.cvec_scale - 0.35) < 1e-5,
                  "sync strict_guard sets mode=add L20..42 s=0.35");
            std::string cv_err;
            check(validate_cvec_gguf_for_pack(sg_cfg, root, &cv_err), "validate_cvec_gguf_for_pack accepts MG 6656d GGUF");

            // Calibration script resolution & argv for MG
            const fs::path serve_pp = root / L"own-serve-v1150mg";
            fs::create_directories(serve_pp / L"tools", ec);
            touch(serve_pp / L"tools" / L"calibrate_mg_cvec.py", "# mg");
            touch(serve_pp / L"tools" / L"calibrate_cvec.py", "# gen");
            const fs::path sc_mg = resolve_cvec_calibrate_script(serve_pp, root, true);
            const fs::path sc_gen = resolve_cvec_calibrate_script(serve_pp, root, false);
            check(sc_mg.filename() == L"calibrate_mg_cvec.py", "resolve_cvec_calibrate_script(is_mg=true)");
            check(sc_gen.filename() == L"calibrate_cvec.py", "resolve_cvec_calibrate_script(is_mg=false)");

            const fs::path out_sc = build_cvec_selfcalib_output_path(root / L"models", root, sw, "over_refusal");
            check(out_sc.filename() == L"mg-6656d-selfcalib-over_refusal.gguf",
                  "build_cvec_selfcalib_output_path -> mg-6656d-selfcalib-over_refusal.gguf");

            CvecCalibParams cp{};
            cp.python_exe = L"python.exe";
            cp.script_path = sc_mg;
            cp.engine_exe = eng_dir / L"architec-mg.exe";
            cp.root_dir = root;
            cp.cfg = sw;
            cp.preset = "over_refusal";
            cp.output_gguf = out_sc;
            const auto argv = build_cvec_calibrate_argv(cp);
            const std::wstring joined = join_win_cmdline(argv);
            check(joined.find(L"calibrate_mg_cvec.py") != std::wstring::npos, "MG calib argv uses calibrate_mg_cvec.py");
            check(joined.find(L"--model") != std::wstring::npos &&
                      joined.find(L"Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf") != std::wstring::npos,
                  "MG calib argv passes --model");
            check(joined.find(L"--out") != std::wstring::npos &&
                      joined.find(L"mg-6656d-selfcalib-over_refusal.gguf") != std::wstring::npos,
                  "MG calib argv passes --out");
            check(joined.find(L"--seed-gguf") != std::wstring::npos &&
                      joined.find(L"Muse-Glimmer-1.5-30B-refusal-direction.gguf") != std::wstring::npos,
                  "MG calib argv auto-passes --seed-gguf when present");
            check(joined.find(L"--pack") == std::wstring::npos && joined.find(L"--expert-cache") == std::wstring::npos,
                  "MG calib argv omits non-MG --pack/--expert-cache flags");

            // v1.16.0: MG prefill_chunk defaults to 1024, honors explicit 128..1024, falls back to 1024 when out of range
            {
                LauncherConfig sw_def = sw;
                sw_def.raw_json = JsonValue::make_object();
                const JsonValue j_def = apply_config_to_json(sw_def);
                check(j_def.find("prefill_chunk") && j_def.find("prefill_chunk")->as_int(0) == 1024,
                      "MG default prefill_chunk == 1024");

                LauncherConfig sw_exp = sw;
                sw_exp.raw_json = JsonValue::make_object();
                sw_exp.raw_json.set("prefill_chunk", JsonValue::make_int(512));
                const JsonValue j_exp = apply_config_to_json(sw_exp);
                check(j_exp.find("prefill_chunk") && j_exp.find("prefill_chunk")->as_int(0) == 512,
                      "MG explicit prefill_chunk=512 preserved");

                LauncherConfig sw_oor = sw;
                sw_oor.raw_json = JsonValue::make_object();
                sw_oor.raw_json.set("prefill_chunk", JsonValue::make_int(2048));
                const JsonValue j_oor = apply_config_to_json(sw_oor);
                check(j_oor.find("prefill_chunk") && j_oor.find("prefill_chunk")->as_int(0) == 1024,
                      "MG out-of-range prefill_chunk=2048 falls back to 1024");
            }
        }

        fs::remove_all(tmp, ec);
    }

    if (g_fail == 0) {
        std::printf("[PASS] archi_mg_launcher_test: ALL CHECKS PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] archi_mg_launcher_test: %d failures\n", g_fail);
    return 1;
}
