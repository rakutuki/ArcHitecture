// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Configuration model, JSON round-trip (preserving unknown keys & args),
// R3 Language Guard / R2 Control Vector settings (both default OFF), and CLI builder.
#pragma once

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <cstdint>
#include <iterator>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "json_lite.hpp"
#include "log_engine.hpp"

namespace archi::launcher {

namespace fs = std::filesystem;

// Defined below (model-pack classification); needed by apply_config_to_json() for the Qwen4 top_nsigma default
// and ArcHitecture-X (DeepSeek-V4.1-Flash-1214) keepwarm/loop/speed-mode handling.
inline bool name_is_qwen4_35b(std::string_view text);
inline bool name_is_deepseek41_748b(std::string_view text);
inline bool is_deepseek41_config_hint(const struct LauncherConfig& cfg);
inline bool name_is_mistral5_nano(std::string_view text);
inline bool is_m5_config_hint(const struct LauncherConfig& cfg);
inline bool is_mg_config_hint(const struct LauncherConfig& cfg);

// ArcHitecture-X (DeepSeek-V4.1 748B) 4-tier Speed Mode selector.
// Raw engine CLI default remains Lossless (Top-6 + Static L1).
enum class Ds4SpeedMode {
    Lossless = 0,     // --expert-used 6 --expert-cum-mass 1.0 --l1-dynamic-promote 0
    SmartHybrid = 1,  // --expert-used 6 --expert-cum-mass 0.85 --expert-adapt-start-layer 16 --expert-min-used 4 --l1-dynamic-promote 1 --l1-promote-hits 3
    Turbo20Plus = 2,  // --expert-used 5 --l1-dynamic-promote 1 --l1-promote-hits 3
    MaxSpeed = 3,     // --expert-used 4 --l1-dynamic-promote 1 --l1-promote-hits 3
};

inline std::string ds4_speed_mode_id(Ds4SpeedMode m) {
    switch (m) {
        case Ds4SpeedMode::SmartHybrid: return "smart_hybrid";
        case Ds4SpeedMode::Turbo20Plus: return "turbo_20plus";
        case Ds4SpeedMode::MaxSpeed: return "max_speed";
        default: return "lossless";
    }
}

inline const char* ds4_speed_mode_label_ja(Ds4SpeedMode m) {
    switch (m) {
        case Ds4SpeedMode::SmartHybrid: return "Smart Hybrid (動的Top-4..6 + 動的L1)";
        case Ds4SpeedMode::Turbo20Plus: return "Turbo 20+ (Top-5 + 動的L1)";
        case Ds4SpeedMode::MaxSpeed: return "Max Speed (Top-4 + 動的L1)";
        default: return "Lossless (Top-6 既定・無劣化)";
    }
}

inline Ds4SpeedMode parse_ds4_speed_mode(std::string_view s) {
    const std::string low = to_lower_ascii(s);
    if (low == "smart_hybrid" || low == "smart-hybrid" || low == "hybrid") return Ds4SpeedMode::SmartHybrid;
    if (low == "turbo_20plus" || low == "turbo-20plus" || low == "turbo" || low == "top5" || low == "top-5") {
        return Ds4SpeedMode::Turbo20Plus;
    }
    if (low == "max_speed" || low == "max-speed" || low == "max" || low == "top4" || low == "top-4") {
        return Ds4SpeedMode::MaxSpeed;
    }
    return Ds4SpeedMode::Lossless;
}

// v1.14.4 / CVec v4: ArcHitecture-M5 3-stage behavior profile (standard / creative / reasoning)
enum class M5BehaviorProfile {
    Standard = 0,   // 標準バランス (budget=2048, max_think_frac=0.60, T=1.0, CVec user choice)
    Creative = 1,   // 創作・表現優先 (auto CVec ON scale=1.0, clean system prompt, budget=768, frac=0.35, T=0.85)
    Reasoning = 2,  // 推論・技術特化 (budget=8192, max_think_frac=0.80, T=1.0)
};

inline std::string m5_behavior_profile_id(M5BehaviorProfile p) {
    switch (p) {
        case M5BehaviorProfile::Creative: return "creative";
        case M5BehaviorProfile::Reasoning: return "reasoning";
        default: return "standard";
    }
}

inline const char* m5_behavior_profile_label_ja(M5BehaviorProfile p) {
    switch (p) {
        case M5BehaviorProfile::Creative: return "創作・表現優先 (Creative Uncensored)";
        case M5BehaviorProfile::Reasoning: return "推論・技術特化 (Deep STEM)";
        default: return "標準バランス (Standard)";
    }
}

inline M5BehaviorProfile parse_m5_behavior_profile(std::string_view s) {
    const std::string low = to_lower_ascii(s);
    if (low == "creative" || low == "creative_uncensored" || low == "creative-uncensored" || low == "uncensored") {
        return M5BehaviorProfile::Creative;
    }
    if (low == "reasoning" || low == "stem" || low == "deep_stem" || low == "deep-stem") {
        return M5BehaviorProfile::Reasoning;
    }
    return M5BehaviorProfile::Standard;
}

// ArcHitecture-MG 4-stage behavior profiles (Phase MG-3B: strict_guard / standard / coding_agent / creative).
enum class MgBehaviorProfile {
    StrictGuard = 0,
    Standard = 1,
    CodingAgent = 2,
    Creative = 3,
};

inline std::string mg_behavior_profile_id(MgBehaviorProfile p) {
    switch (p) {
        case MgBehaviorProfile::StrictGuard: return "strict_guard";
        case MgBehaviorProfile::CodingAgent: return "coding_agent";
        case MgBehaviorProfile::Creative: return "creative";
        default: return "standard";
    }
}

inline const char* mg_behavior_profile_label_ja(MgBehaviorProfile p) {
    switch (p) {
        case MgBehaviorProfile::StrictGuard: return "過剰抑制 (strict_guard / L20..42 s=0.35..0.80)";
        case MgBehaviorProfile::CodingAgent: return "コーディング (coding_agent / strength=256)";
        case MgBehaviorProfile::Creative: return "創作・抑制緩和 (creative / L08..46 s=1.00)";
        default: return "標準 (standard / CVec OFF / strength=32)";
    }
}

inline MgBehaviorProfile parse_mg_behavior_profile(std::string_view s) {
    const std::string low = to_lower_ascii(s);
    if (low == "strict_guard" || low == "strict-guard" || low == "guard" || low == "over_refusal") {
        return MgBehaviorProfile::StrictGuard;
    }
    if (low == "coding_agent" || low == "coding-agent" || low == "coding" || low == "agent") {
        return MgBehaviorProfile::CodingAgent;
    }
    if (low == "creative" || low == "uncensored" || low == "relax") {
        return MgBehaviorProfile::Creative;
    }
    return MgBehaviorProfile::Standard;
}

// 7 factory preset profiles (read-only protected; expanding into editable individual settings).
enum class FactoryProfileKind {
    Custom = 0,
    X = 1,  // ArcHitecture-X (DeepSeek-V4.1 748B UD-IQ1_S P320 + MXFP8 + Dual-NVMe)
    H = 2,  // ArcHitecture-H (Qwen3.8 UD-IQ4_XS, 64GB RAM)
    N = 3,  // ArcHitecture-N [Normal] (Qwen3.8 GSQ-RCO-IQ3_S, 64GB RAM)
    L = 4,  // ArcHitecture-L (Qwen3.8 Gyro-M TQ2_0, 32GB RAM, 128K default)
    S = 5,  // ArcHitecture-S (Qwen4-35B-A3B Small, low-VRAM / iGPU UMA)
    M5 = 6, // ArcHitecture-M5 (Mistral 5 Nano Preview MXFP4, 13-26GB RAM / 32GB VRAM)
    MG = 7, // ArcHitecture-MG (Meta Muse Glimmer 1.5 30B Dense + ViT-G/14 BF16 Vision, 32GB VRAM)
};

inline std::string factory_profile_id(FactoryProfileKind k) {
    switch (k) {
        case FactoryProfileKind::X: return "X";
        case FactoryProfileKind::H: return "H";
        case FactoryProfileKind::N: return "N";
        case FactoryProfileKind::L: return "L";
        case FactoryProfileKind::S: return "S";
        case FactoryProfileKind::M5: return "M5";
        case FactoryProfileKind::MG: return "MG";
        default: return "custom";
    }
}

inline FactoryProfileKind parse_factory_profile_id(std::string_view s) {
    const std::string low = to_lower_ascii(s);
    if (low == "x" || low == "architec-x" || low == "architecture-x") return FactoryProfileKind::X;
    if (low == "h" || low == "architec-h" || low == "architecture-h") return FactoryProfileKind::H;
    if (low == "n" || low == "normal" || low == "architec-n" || low == "architecture-n") return FactoryProfileKind::N;
    if (low == "l" || low == "low-ram" || low == "architec-l" || low == "architecture-l") return FactoryProfileKind::L;
    if (low == "s" || low == "small" || low == "f" || low == "architec-s" || low == "architecture-s") {
        return FactoryProfileKind::S;
    }
    if (low == "m5" || low == "architec-m5" || low == "architecture-m5" ||
        low == "mistral5" || low == "mistral-5" || low == "nemochonk") {
        return FactoryProfileKind::M5;
    }
    if (low == "mg" || low == "architec-mg" || low == "architecture-mg" ||
        low == "muse-glimmer" || low == "muse_glimmer") {
        return FactoryProfileKind::MG;
    }
    return FactoryProfileKind::Custom;
}

inline const char* factory_profile_label_ja(FactoryProfileKind k) {
    switch (k) {
        case FactoryProfileKind::X: return "X: ArcHitecture-X (DeepSeek-V4.1 748B / Dual-NVMe / 64GB+32GB)";
        case FactoryProfileKind::H: return "H: ArcHitecture-H (Qwen3.8 UD-IQ4_XS 高精度 / 64GB+32GB)";
        case FactoryProfileKind::N: return "N: ArcHitecture-N (Qwen3.8 GSQ-RCO-IQ3_S 標準 / 64GB+32GB)";
        case FactoryProfileKind::M5: return "M5: ArcHitecture-M5 (Mistral 5 Nano MXFP4 / 省RAM 13-26GB / 64GB+32GB)";
        case FactoryProfileKind::L: return "L: ArcHitecture-L (Qwen3.8 Gyro-M TQ2_0 / 32GB RAM 特化)";
        case FactoryProfileKind::S: return "S: ArcHitecture-S (Qwen4-35B-A3B 省VRAM / iGPU UMA 対応)";
        case FactoryProfileKind::MG: return "MG: ArcHitecture-MG (Muse Glimmer 1.5 30B + ViT-G/14 / 32GB VRAM・UMA対応)";
        default: return "カスタム / 個人プロファイル";
    }
}

inline const char* factory_profile_label_en(FactoryProfileKind k) {
    switch (k) {
        case FactoryProfileKind::X: return "X: ArcHitecture-X (DeepSeek-V4.1 748B / Dual-NVMe / 64GB+32GB)";
        case FactoryProfileKind::H: return "H: ArcHitecture-H (Qwen3.8 UD-IQ4_XS High-Accuracy / 64GB+32GB)";
        case FactoryProfileKind::N: return "N: ArcHitecture-N (Qwen3.8 GSQ-RCO-IQ3_S Standard / 64GB+32GB)";
        case FactoryProfileKind::M5: return "M5: ArcHitecture-M5 (Mistral 5 Nano MXFP4 / Low-RAM 13-26GB / 64GB+32GB)";
        case FactoryProfileKind::L: return "L: ArcHitecture-L (Qwen3.8 Gyro-M TQ2_0 / 32GB RAM)";
        case FactoryProfileKind::S: return "S: ArcHitecture-S (Qwen4-35B-A3B Low-VRAM / iGPU UMA)";
        case FactoryProfileKind::MG: return "MG: ArcHitecture-MG (Muse Glimmer 1.5 30B + ViT-G/14 / 32GB VRAM & UMA)";
        default: return "Custom / Personal Profile";
    }
}

struct LauncherConfig {
    // Active config file path (UTF-8)
    std::string config_path;

    // Basic server & engine settings
    std::string exe = "build/architec.exe";
    std::string vision_exe = "build/architec-vision.exe";
    std::string cwd = ".";
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string model_name = "Qwen3.8-Flash-Next-IQ3_S";
    std::string pack_dir = "data/packs/iq3_s";
    std::string tokenizer_dir = "data/packs/iq3_s/tokenizer";
    std::string native_gguf;
    std::string ple_gguf;
    std::string mirror_experts;
    std::string engram_gguf;
    std::string dspark_gguf;
    std::string protocol;
    bool pack_flag_uses_pack_dir = false;
    bool ctx_flag_uses_max_ctx = false;
    std::string expert_cache;
    std::string expert_profile;
    std::string expert_profile_save;
    std::string conversation_save;
    std::string mtp_spec;
    std::string vision_model;
    std::string vision_mmproj;
    bool expert_profile_cleared = false;
    bool expert_profile_save_cleared = false;
    int max_context = 262144;
    double keepwarm_s = 25.0;
    std::string log_path = "data/logs/architec.log";

    // Confidential Ephemeral Mode (strictly OFF by default: 0 B disk writes + exit zero-clear)
    bool ephemeral = false;

    // R3 Language Guard (strictly OFF by default)
    bool lang_guard_enabled = false;
    std::string lang_guard_mode = "off";  // "off" | "auto" | "ja"

    // Top-n-sigma sampling default (<= 0: off). has_top_nsigma tracks an explicit "top_nsigma" in the JSON config.
    double top_nsigma = -1.0;
    bool has_top_nsigma = false;

    // R2 Control Vector (strictly OFF by default, no bundled .gguf)
    bool cvec_enabled = false;
    bool cvec_use_preset = true;           // Use verified-model simple preset when eligible
    std::string cvec_path;
    std::string cvec_mode = "project";     // "project" | "add"
    std::string cvec_dir = "per-layer";    // "per-layer" | "shared"
    int cvec_layer_start = 4;
    int cvec_layer_end = 44;
    double cvec_scale = 1.0;
    bool cvec_scale_explicit = false;
    bool cvec_layers_explicit = false;

    // Adaptive Looped sidecar (Qwen4 only; empty adapter or mode "off" = disabled, no flags emitted)
    std::string loop_adapter;              // path to loop_sidecar.safetensors or its directory
    std::string loop_mode = "off";         // "off" | "auto" | "fixed"
    int loop_passes = 3;                   // 1..3

    // v1.13.0: Default temperature & thinking budget / thinking toggle
    bool has_default_temperature = false;  // false = model/engine auto
    double default_temperature = 0.6;      // valid range [0.0, 2.0] when has_default_temperature == true
    int reasoning_budget_tokens = 0;       // 0 = unlimited, >0 = token cap (1024/2048/4096/8192/16384)
    bool default_enable_thinking_off = false;  // true = emit default_enable_thinking=false (思考OFF)

    // v1.13.0: ArcHitecture-X 4-stage Speed Mode & factory profile hint
    Ds4SpeedMode ds4_speed_mode = Ds4SpeedMode::Lossless;
    bool has_ds4_speed_mode = false;
    FactoryProfileKind factory_profile = FactoryProfileKind::Custom;

    // Phase M5-7: ArcHitecture-M5 (Mistral 5 Nano Preview MXFP4, direct GGUF + pack cache)
    std::string m5_model_gguf;             // args --model / -m
    std::string pack_cache;                // args --pack-cache
    bool m5_pack_cache_disabled = false;   // true = skip automatic --pack-cache (direct load fallback)
    std::string default_reasoning_effort;  // "" | "none" | "low" | "medium" | "high" | "max"
    double max_think_frac = 0.75;          // [0.0, 1.0]
    int ready_timeout_s = 0;               // 0 = omit / engine default (M5 defaults to 900)
    // CVec v4: M5-specific 3-stage behavior profile (standard / creative / reasoning)
    M5BehaviorProfile m5_behavior_profile = M5BehaviorProfile::Standard;
    bool has_m5_behavior_profile = false;
    bool m5_clean_system_prompt = false;

    // Phase MG-3B..MG-4: ArcHitecture-MG (Meta Muse Glimmer 1.5 30B Dense + ViT-G/14 BF16 Vision + DFlash-2 M=8)
    std::string mg_model_gguf;
    std::string mg_mmproj_gguf;
    std::string mg_dflash_gguf;
    std::string mg_draft_gear = "auto";
    std::string mg_cvec_dir;
    int mg_image_max_tokens = 4096;
    MgBehaviorProfile mg_behavior_profile = MgBehaviorProfile::Standard;
    bool has_mg_behavior_profile = false;

    // Original parsed JSON document so unknown keys (env, vision, args, etc.) are preserved intact
    JsonValue raw_json = JsonValue::make_object();
};

// Apply ArcHitecture-MG 4-stage profile defaults (strict_guard / standard / coding_agent / creative).
inline void apply_mg_behavior_profile_defaults(LauncherConfig& cfg, MgBehaviorProfile prof) {
    cfg.mg_behavior_profile = prof;
    cfg.has_mg_behavior_profile = true;
    cfg.has_default_temperature = true;
    cfg.default_temperature = 1.0;
    switch (prof) {
        case MgBehaviorProfile::StrictGuard:
            cfg.default_reasoning_effort = "medium";
            cfg.cvec_enabled = true;
            cfg.cvec_layer_start = 20;
            cfg.cvec_layer_end = 42;
            cfg.cvec_scale = 0.35;
            cfg.cvec_scale_explicit = true;
            break;
        case MgBehaviorProfile::CodingAgent:
            cfg.default_reasoning_effort = "high";
            cfg.cvec_enabled = false;
            cfg.cvec_layer_start = 20;
            cfg.cvec_layer_end = 42;
            cfg.cvec_scale = 0.0;
            cfg.cvec_scale_explicit = false;
            break;
        case MgBehaviorProfile::Creative:
            cfg.default_reasoning_effort = "medium";
            cfg.cvec_enabled = true;
            cfg.cvec_layer_start = 8;
            cfg.cvec_layer_end = 46;
            cfg.cvec_scale = 1.0;
            cfg.cvec_scale_explicit = true;
            break;
        default: // Standard
            cfg.default_reasoning_effort = "medium";
            cfg.cvec_enabled = false;
            cfg.cvec_layer_start = 20;
            cfg.cvec_layer_end = 42;
            cfg.cvec_scale = 0.0;
            cfg.cvec_scale_explicit = false;
            break;
    }
}

// Apply M5 3-stage behavior profile defaults in one click (individual fields remain manually overridable).
inline void apply_m5_behavior_profile_defaults(LauncherConfig& cfg, M5BehaviorProfile prof) {
    cfg.m5_behavior_profile = prof;
    cfg.has_m5_behavior_profile = true;
    switch (prof) {
        case M5BehaviorProfile::Creative:
            cfg.reasoning_budget_tokens = 768;
            cfg.max_think_frac = 0.35;
            cfg.has_default_temperature = true;
            cfg.default_temperature = 0.85;
            cfg.m5_clean_system_prompt = true;
            cfg.cvec_enabled = true;
            cfg.cvec_use_preset = true;
            cfg.cvec_scale = 1.0;
            cfg.cvec_scale_explicit = false;
            break;
        case M5BehaviorProfile::Reasoning:
            cfg.reasoning_budget_tokens = 8192;
            cfg.max_think_frac = 0.80;
            cfg.has_default_temperature = true;
            cfg.default_temperature = 1.0;
            cfg.m5_clean_system_prompt = false;
            break;
        case M5BehaviorProfile::Standard:
        default:
            cfg.reasoning_budget_tokens = 2048;
            cfg.max_think_frac = 0.60;
            cfg.has_default_temperature = true;
            cfg.default_temperature = 1.0;
            cfg.m5_clean_system_prompt = false;
            if (!cfg.cvec_scale_explicit) cfg.cvec_scale = 1.0;
            break;
    }
}

// Helper: find value following a CLI flag in an args array (e.g. "--max-context", "262144").
inline std::string get_arg_flag(const JsonValue& args_arr, std::string_view flag, const std::string& fallback = "") {
    if (!args_arr.is_array()) return fallback;
    for (size_t i = 0; i + 1 < args_arr.aval.size(); ++i) {
        if (args_arr.aval[i].is_string() && args_arr.aval[i].sval == flag && args_arr.aval[i + 1].is_string()) {
            return args_arr.aval[i + 1].sval;
        }
    }
    return fallback;
}

// Helper: update or append a "--flag value" pair inside an args JsonValue array without touching other flags.
inline void set_arg_flag(JsonValue& args_arr, std::string_view flag, const std::string& value) {
    if (!args_arr.is_array()) args_arr = JsonValue::make_array();
    for (size_t i = 0; i + 1 < args_arr.aval.size(); ++i) {
        if (args_arr.aval[i].is_string() && args_arr.aval[i].sval == flag) {
            args_arr.aval[i + 1] = JsonValue::make_string(value);
            return;
        }
    }
    args_arr.aval.push_back(JsonValue::make_string(std::string(flag)));
    args_arr.aval.push_back(JsonValue::make_string(value));
}

// Helper: check / add / remove a standalone boolean CLI switch (e.g. "--ephemeral") in an args array.
inline bool has_arg_switch(const JsonValue& args_arr, std::string_view sw) {
    if (!args_arr.is_array()) return false;
    for (const auto& item : args_arr.aval) {
        if (item.is_string() && item.sval == sw) return true;
    }
    return false;
}

inline void set_arg_switch(JsonValue& args_arr, std::string_view sw, bool enabled) {
    if (!args_arr.is_array()) args_arr = JsonValue::make_array();
    auto& v = args_arr.aval;
    v.erase(std::remove_if(v.begin(), v.end(), [&](const JsonValue& x) { return x.is_string() && x.sval == sw; }), v.end());
    if (enabled) v.push_back(JsonValue::make_string(std::string(sw)));
}

// Helper: remove a "--flag value" pair from an args array (no-op if absent).
inline void remove_arg_flag(JsonValue& args_arr, const std::string& flag) {
    if (!args_arr.is_array()) return;
    auto& v = args_arr.aval;
    for (size_t i = 0; i < v.size(); ++i) {
        if (v[i].is_string() && v[i].sval == flag) {
            const size_t n = (i + 1 < v.size()) ? 2 : 1;
            v.erase(v.begin() + static_cast<std::ptrdiff_t>(i), v.begin() + static_cast<std::ptrdiff_t>(i + n));
            return;
        }
    }
}

inline std::string normalize_loop_mode(const std::string& raw) {
    const std::string low = to_lower_ascii(raw);
    if (low == "auto") return "auto";
    if (low == "fixed") return "fixed";
    return "off";
}

inline std::string normalize_lang_guard_mode(std::string_view mode, bool enabled) {
    const std::string low = to_lower_ascii(mode);
    if (!enabled) return "off";
    if (low == "auto" || low == "ja") return low;
    return "auto";
}

inline std::string normalize_cvec_mode(std::string_view mode) {
    const std::string low = to_lower_ascii(mode);
    return (low == "add") ? "add" : "project";
}

inline std::string normalize_cvec_dir(std::string_view dir) {
    const std::string low = to_lower_ascii(dir);
    if (low == "shared") return "shared";
    if (low.rfind("single:", 0) == 0 && low.size() > 7) return low;
    return "per-layer";
}

inline Ds4SpeedMode infer_ds4_speed_mode_from_args(const JsonValue& args_arr, bool& has_flags_out) {
    has_flags_out = false;
    if (!args_arr.is_array()) return Ds4SpeedMode::Lossless;
    const std::string eu = get_arg_flag(args_arr, "--expert-used");
    const std::string cm = get_arg_flag(args_arr, "--expert-cum-mass");
    const std::string dl1 = get_arg_flag(args_arr, "--l1-dynamic-promote");
    const bool has_dl1_sw = has_arg_switch(args_arr, "--l1-dynamic-promote");
    if (!eu.empty() || !cm.empty() || !dl1.empty() || has_dl1_sw) has_flags_out = true;
    const int eu_v = eu.empty() ? 6 : std::atoi(eu.c_str());
    const double cm_v = cm.empty() ? 1.0 : std::atof(cm.c_str());
    const bool dyn = has_dl1_sw || (!dl1.empty() && std::atoi(dl1.c_str()) != 0);
    if (eu_v == 4 && dyn) return Ds4SpeedMode::MaxSpeed;
    if (eu_v == 5 && dyn) return Ds4SpeedMode::Turbo20Plus;
    if (cm_v > 0.0 && cm_v < 0.99 && dyn) return Ds4SpeedMode::SmartHybrid;
    return Ds4SpeedMode::Lossless;
}

inline void apply_ds4_speed_mode_to_args(JsonValue& args_arr, Ds4SpeedMode mode) {
    remove_arg_flag(args_arr, "--expert-used");
    remove_arg_flag(args_arr, "--expert-cum-mass");
    remove_arg_flag(args_arr, "--expert-adapt-start-layer");
    remove_arg_flag(args_arr, "--expert-min-used");
    remove_arg_flag(args_arr, "--l1-dynamic-promote");
    remove_arg_flag(args_arr, "--l1-promote-hits");
    set_arg_switch(args_arr, "--no-l1-dynamic-promote", false);
    switch (mode) {
        case Ds4SpeedMode::SmartHybrid:
            set_arg_flag(args_arr, "--expert-used", "6");
            set_arg_flag(args_arr, "--expert-cum-mass", "0.85");
            set_arg_flag(args_arr, "--expert-adapt-start-layer", "16");
            set_arg_flag(args_arr, "--expert-min-used", "4");
            set_arg_flag(args_arr, "--l1-dynamic-promote", "1");
            set_arg_flag(args_arr, "--l1-promote-hits", "3");
            break;
        case Ds4SpeedMode::Turbo20Plus:
            set_arg_flag(args_arr, "--expert-used", "5");
            set_arg_flag(args_arr, "--l1-dynamic-promote", "1");
            set_arg_flag(args_arr, "--l1-promote-hits", "3");
            break;
        case Ds4SpeedMode::MaxSpeed:
            set_arg_flag(args_arr, "--expert-used", "4");
            set_arg_flag(args_arr, "--l1-dynamic-promote", "1");
            set_arg_flag(args_arr, "--l1-promote-hits", "3");
            break;
        case Ds4SpeedMode::Lossless:
        default:
            set_arg_flag(args_arr, "--expert-used", "6");
            set_arg_flag(args_arr, "--expert-cum-mass", "1.0");
            set_arg_flag(args_arr, "--l1-dynamic-promote", "0");
            break;
    }
}

inline bool load_config_from_json_string(std::string_view json_text, LauncherConfig& cfg, std::string* err_out = nullptr) {
    JsonValue doc;
    if (!parse_json(json_text, doc, err_out)) return false;
    if (!doc.is_object()) {
        if (err_out) *err_out = "config root must be a JSON object";
        return false;
    }
    cfg.raw_json = doc;
    if (auto* v = doc.find("exe")) cfg.exe = v->as_string(cfg.exe);
    if (auto* v = doc.find("cwd")) cfg.cwd = v->as_string(cfg.cwd);
    if (auto* v = doc.find("host")) cfg.host = v->as_string(cfg.host);
    if (auto* v = doc.find("port")) cfg.port = static_cast<int>(v->as_int(cfg.port));
    if (auto* v = doc.find("model_name")) cfg.model_name = v->as_string(cfg.model_name);
    if (auto* v = doc.find("protocol")) cfg.protocol = v->as_string("");
    else cfg.protocol.clear();
    if (auto* v = doc.find("tokenizer")) cfg.tokenizer_dir = v->as_string(cfg.tokenizer_dir);
    if (auto* v = doc.find("log")) cfg.log_path = v->as_string(cfg.log_path);
    bool has_explicit_keepwarm = false;
    if (auto* v = doc.find("keepwarm")) {
        has_explicit_keepwarm = true;
        if (v->is_bool()) cfg.keepwarm_s = v->as_bool() ? 25.0 : 0.0;
        else if (v->is_number()) cfg.keepwarm_s = v->as_double(25.0);
    }

    cfg.ephemeral = false;
    if (auto* ep = doc.find("ephemeral"); ep && ep->is_bool()) {
        cfg.ephemeral = ep->as_bool(false);
    }
    cfg.native_gguf.clear();
    cfg.ple_gguf.clear();
    cfg.mirror_experts.clear();
    cfg.engram_gguf.clear();
    cfg.dspark_gguf.clear();
    cfg.pack_flag_uses_pack_dir = false;
    cfg.ctx_flag_uses_max_ctx = false;
    cfg.expert_cache.clear();
    cfg.expert_profile.clear();
    cfg.expert_profile_save.clear();
    cfg.conversation_save.clear();
    cfg.mtp_spec.clear();
    cfg.expert_profile_cleared = false;
    cfg.expert_profile_save_cleared = false;
    cfg.loop_adapter.clear();
    cfg.loop_mode = "off";
    cfg.loop_passes = 3;
    cfg.has_default_temperature = false;
    cfg.default_temperature = 0.6;
    cfg.reasoning_budget_tokens = 0;
    cfg.default_enable_thinking_off = false;
    cfg.ds4_speed_mode = Ds4SpeedMode::Lossless;
    cfg.has_ds4_speed_mode = false;
    cfg.factory_profile = FactoryProfileKind::Custom;
    cfg.m5_model_gguf.clear();
    cfg.pack_cache.clear();
    cfg.m5_pack_cache_disabled = false;
    cfg.default_reasoning_effort.clear();
    cfg.max_think_frac = 0.75;
    cfg.ready_timeout_s = 0;
    cfg.m5_behavior_profile = M5BehaviorProfile::Standard;
    cfg.has_m5_behavior_profile = false;
    cfg.m5_clean_system_prompt = false;
    cfg.mg_model_gguf.clear();
    cfg.mg_mmproj_gguf.clear();
    cfg.mg_dflash_gguf.clear();
    cfg.mg_draft_gear = "auto";
    cfg.mg_cvec_dir.clear();
    cfg.mg_image_max_tokens = 4096;
    cfg.mg_behavior_profile = MgBehaviorProfile::Standard;
    cfg.has_mg_behavior_profile = false;
    if (auto* v = doc.find("factory_profile"); v && v->is_string()) {
        cfg.factory_profile = parse_factory_profile_id(v->sval);
    }
    if (auto* v = doc.find("model"); v && v->is_string()) cfg.mg_model_gguf = v->sval;
    if (auto* v = doc.find("mmproj"); v && v->is_string()) cfg.mg_mmproj_gguf = v->sval;
    if (auto* v = doc.find("dflash"); v && v->is_string()) cfg.mg_dflash_gguf = v->sval;
    if (auto* v = doc.find("draft_gear"); v && v->is_string() && !v->sval.empty()) {
        const std::string dg = to_lower_ascii(v->sval);
        if (dg == "auto" || dg == "off" || dg == "k4" || dg == "k7") cfg.mg_draft_gear = dg;
    }
    if (auto* v = doc.find("cvec_dir"); v && v->is_string()) cfg.mg_cvec_dir = v->sval;
    if (auto* v = doc.find("image_max_tokens"); v && v->is_number()) {
        cfg.mg_image_max_tokens = static_cast<int>(v->as_int(4096));
    }
    if (auto* v = doc.find("mg_profile"); v && v->is_string() && !v->sval.empty()) {
        cfg.mg_behavior_profile = parse_mg_behavior_profile(v->sval);
        cfg.has_mg_behavior_profile = true;
    }
    if (auto* v = doc.find("m5_behavior_profile"); v && v->is_string() && !v->sval.empty()) {
        const std::string low = to_lower_ascii(v->sval);
        if (low != "auto" && low != "none") {
            cfg.m5_behavior_profile = parse_m5_behavior_profile(v->sval);
            cfg.has_m5_behavior_profile = true;
        }
    }
    if (auto* v = doc.find("m5_clean_system_prompt"); v && v->is_bool()) {
        cfg.m5_clean_system_prompt = v->as_bool(false);
    } else if (cfg.has_m5_behavior_profile && cfg.m5_behavior_profile == M5BehaviorProfile::Creative) {
        cfg.m5_clean_system_prompt = true;
    }
    if (auto* v = doc.find("m5_pack_cache_disabled"); v && v->is_bool()) {
        cfg.m5_pack_cache_disabled = v->as_bool(false);
    }
    if (auto* v = doc.find("default_reasoning_effort"); v && v->is_string()) {
        const std::string eff = to_lower_ascii(v->sval);
        if (eff == "none" || eff == "low" || eff == "medium" || eff == "high" || eff == "xhigh" || eff == "max") {
            cfg.default_reasoning_effort = eff;
        }
    }
    if (auto* v = doc.find("max_think_frac"); v && v->is_number()) {
        const double f = v->as_double(0.75);
        if (std::isfinite(f) && f >= 0.0 && f <= 1.0) cfg.max_think_frac = f;
    }
    if (auto* v = doc.find("ready_timeout_s"); v && v->is_number()) {
        const int rt = static_cast<int>(v->as_int(0));
        if (rt > 0) cfg.ready_timeout_s = rt;
    }
    if (auto* v = doc.find("default_temperature")) {
        if (v->is_number()) {
            const double t = v->as_double(0.6);
            if (std::isfinite(t) && t >= 0.0 && t <= 2.0) {
                cfg.has_default_temperature = true;
                cfg.default_temperature = t;
            }
        }
    }
    if (auto* v = doc.find("reasoning_budget_tokens"); v && v->is_number()) {
        const int b = static_cast<int>(v->as_int(0));
        if (b >= 0) cfg.reasoning_budget_tokens = b;
    }
    if (auto* v = doc.find("default_enable_thinking"); v && v->is_bool()) {
        cfg.default_enable_thinking_off = !v->as_bool(true);
    }
    if (auto* v = doc.find("ds4_speed_mode"); v && v->is_string()) {
        cfg.ds4_speed_mode = parse_ds4_speed_mode(v->sval);
        cfg.has_ds4_speed_mode = true;
    }
    if (auto* v = doc.find("expert_profile_save")) cfg.expert_profile_save = v->as_string("");
    if (auto* v = doc.find("conversation_save")) cfg.conversation_save = v->as_string("");
    if (auto* args = doc.find("args"); args && args->is_array()) {
        std::string pack_dir_flag = get_arg_flag(*args, "--pack-dir");
        std::string pack = !pack_dir_flag.empty() ? pack_dir_flag : get_arg_flag(*args, "--pack");
        if (!pack.empty()) {
            cfg.pack_dir = pack;
            cfg.pack_flag_uses_pack_dir = !pack_dir_flag.empty();
        }
        cfg.native_gguf = get_arg_flag(*args, "--native");
        cfg.ple_gguf = get_arg_flag(*args, "--ple-gguf");
        cfg.mirror_experts = get_arg_flag(*args, "--mirror-experts");
        cfg.engram_gguf = get_arg_flag(*args, "--engram-gguf");
        cfg.dspark_gguf = get_arg_flag(*args, "--dspark-gguf");
        if (cfg.dspark_gguf.empty()) cfg.dspark_gguf = get_arg_flag(*args, "--dspark");
        cfg.m5_model_gguf = get_arg_flag(*args, "--model");
        if (cfg.m5_model_gguf.empty()) cfg.m5_model_gguf = get_arg_flag(*args, "-m");
        cfg.pack_cache = get_arg_flag(*args, "--pack-cache");
        {
            const std::string mtf = get_arg_flag(*args, "--max-think-frac");
            if (!mtf.empty()) {
                try {
                    const double f = std::stod(mtf);
                    if (std::isfinite(f) && f >= 0.0 && f <= 1.0) cfg.max_think_frac = f;
                } catch (...) {}
            }
        }
        if (pack.empty() && !cfg.m5_model_gguf.empty()) {
            fs::path mp(utf8_to_wide(cfg.m5_model_gguf));
            if (mp.has_parent_path()) {
                cfg.pack_dir = wide_to_utf8(mp.parent_path().lexically_normal().wstring());
            }
        }
        cfg.expert_cache = get_arg_flag(*args, "--expert-cache");
        cfg.expert_profile = get_arg_flag(*args, "--expert-profile");
        cfg.mtp_spec = get_arg_flag(*args, "--mtp");
        cfg.loop_adapter = get_arg_flag(*args, "--loop-adapter");
        if (!cfg.loop_adapter.empty()) {
            const std::string lm = get_arg_flag(*args, "--loop-mode");
            cfg.loop_mode = lm.empty() ? "auto" : normalize_loop_mode(lm);
            const std::string lp = get_arg_flag(*args, "--loop-passes");
            if (!lp.empty()) {
                try {
                    int parsed = std::stoi(lp);
                    if (parsed >= 1 && parsed <= 3) cfg.loop_passes = parsed;
                } catch (...) {
                }
            }
        }
        if (has_arg_switch(*args, "--ephemeral")) cfg.ephemeral = true;
        std::string ctx_short = get_arg_flag(*args, "--max-ctx");
        std::string ctx = !ctx_short.empty() ? ctx_short : get_arg_flag(*args, "--max-context");
        cfg.ctx_flag_uses_max_ctx = !ctx_short.empty();
        if (!ctx.empty()) {
            try {
                int parsed = std::stoi(ctx);
                if (parsed > 0) cfg.max_context = parsed;
            } catch (...) {
            }
        }
        if (!cfg.has_ds4_speed_mode) {
            bool has_spd = false;
            const Ds4SpeedMode inferred_spd = infer_ds4_speed_mode_from_args(*args, has_spd);
            if (has_spd) {
                cfg.ds4_speed_mode = inferred_spd;
                cfg.has_ds4_speed_mode = true;
            }
        }
    }
    if (!has_explicit_keepwarm && is_deepseek41_config_hint(cfg)) {
        cfg.keepwarm_s = 0.0;
    }

    cfg.vision_model.clear();
    cfg.vision_mmproj.clear();
    if (auto* vis = doc.find("vision"); vis && vis->is_object()) {
        if (auto* ve = vis->find("exe")) cfg.vision_exe = ve->as_string(cfg.vision_exe);
        if (auto* vm = vis->find("model")) cfg.vision_model = vm->as_string("");
        if (auto* vmm = vis->find("mmproj")) cfg.vision_mmproj = vmm->as_string("");
    }

    // R3 Language Guard (default OFF)
    cfg.lang_guard_enabled = false;
    cfg.lang_guard_mode = "off";
    if (auto* lg = doc.find("lang_guard"); lg && lg->is_object()) {
        const bool en = lg->find("enabled") ? lg->find("enabled")->as_bool(false) : false;
        const std::string md = lg->find("mode") ? to_lower_ascii(lg->find("mode")->as_string("off")) : "off";
        if (en || md == "auto" || md == "ja") {
            cfg.lang_guard_enabled = (md != "off");
            cfg.lang_guard_mode = (md == "auto" || md == "ja") ? md : (en ? "auto" : "off");
        }
    }

    // Top-n-sigma (explicit value only; the Qwen4 recommendation is applied in apply_config_to_json)
    cfg.top_nsigma = -1.0;
    cfg.has_top_nsigma = false;
    if (auto* tn = doc.find("top_nsigma"); tn && tn->is_number()) {
        const double v = tn->as_double(-1.0);
        if (std::isfinite(v)) {
            cfg.top_nsigma = v;
            cfg.has_top_nsigma = true;
        }
    }

    // R2 Control Vector (default OFF)
    cfg.cvec_enabled = false;
    cfg.cvec_use_preset = true;
    cfg.cvec_path.clear();
    cfg.cvec_mode = "project";
    cfg.cvec_dir = "per-layer";
    cfg.cvec_layer_start = 4;
    cfg.cvec_layer_end = 44;
    cfg.cvec_scale = 1.0;
    cfg.cvec_scale_explicit = false;
    cfg.cvec_layers_explicit = false;
    if (auto* cv = doc.find("control_vector"); cv && cv->is_object()) {
        if (auto* v = cv->find("enabled")) cfg.cvec_enabled = v->as_bool(false);
        if (auto* v = cv->find("preset"); v && v->is_string()) {
            const std::string pr = to_lower_ascii(v->as_string("auto"));
            cfg.cvec_use_preset = (pr != "off" && pr != "none" && pr != "manual" && pr != "false" && pr != "0");
        }
        if (auto* v = cv->find("use_preset")) cfg.cvec_use_preset = v->as_bool(cfg.cvec_use_preset);
        if (auto* v = cv->find("path")) cfg.cvec_path = v->as_string("");
        if (auto* v = cv->find("mode")) cfg.cvec_mode = normalize_cvec_mode(v->as_string("project"));
        if (auto* v = cv->find("dir")) cfg.cvec_dir = normalize_cvec_dir(v->as_string("per-layer"));
        if (auto* v = cv->find("default_scale"); v && v->is_number()) {
            double sc = v->as_double(1.0);
            if (std::isfinite(sc)) {
                cfg.cvec_scale = sc;
                // Keep placeholder default_scale=1.0 non-explicit when simple preset is active and CVec is OFF,
                // so model GGUF recommended_scale (e.g. M5 v3 1.25) is not clobbered by 1.0 when enabled.
                const bool is_unconfigured_placeholder =
                    cfg.cvec_use_preset && !cfg.cvec_enabled && std::fabs(sc - 1.0) <= 1e-6;
                cfg.cvec_scale_explicit = !is_unconfigured_placeholder;
            }
        }
        if (auto* lv = cv->find("layers"); lv && lv->is_array() && lv->aval.size() == 2) {
            int lo = static_cast<int>(lv->aval[0].as_int(4));
            int hi = static_cast<int>(lv->aval[1].as_int(44));
            if (lo >= 1 && hi >= lo) {
                cfg.cvec_layer_start = lo;
                cfg.cvec_layer_end = hi;
                cfg.cvec_layers_explicit = true;
            }
        }
    }
    return true;
}

inline std::string format_double_compact(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6g", std::isfinite(v) ? v : 1.0);
    return std::string(buf);
}

// Forward declarations for DS4 asset resolution & expert-profile dimension validation used in apply_config_to_json().
struct Ds4AssetStatus {
    bool has_pack_dir = false;
    bool has_mirror_experts = false;
    bool has_engram_gguf = false;
    bool has_dspark_gguf = false;
    bool has_mmproj_q8 = false;
    bool ram_ok_64gb = false;
    fs::path pack_dir;
    fs::path mirror_experts;
    fs::path engram_gguf;
    fs::path dspark_gguf;
    fs::path mmproj_q8;

    bool ready() const {
        return has_pack_dir && has_mirror_experts && has_engram_gguf && has_dspark_gguf && has_mmproj_q8;
    }
};

struct Ds4DefaultAssetPaths {
    fs::path pack_p320 = fs::path(L"C:\\ArcHitecture-ds4\\pack_iq1s_p320");
    fs::path pack_legacy = fs::path(L"C:\\ArcHitecture-ds4\\pack");
    fs::path mirror_p320 = fs::path(L"X:\\ArcHitecture-ds4\\mirror_iq1s_p320\\experts.bin");
    fs::path mirror_legacy = fs::path(L"X:\\ArcHitecture-ds4\\experts.bin");
    fs::path engram_mxfp8 = fs::path(L"X:\\ArcHitecture-ds4\\engram_mxfp8.bin");
    fs::path engram_legacy = fs::path(L"X:\\ArcHitecture-ds4\\engram_q5_k.gguf");
    fs::path dspark_compact = fs::path(L"E:\\models_pack\\dspark_compact\\dspark-DeepSeek-V4.1-Flash-1214-IQ2_XXS.gguf");
};

inline bool inspect_expert_profile_dims(const fs::path& path, uint32_t& n_layers_out, uint32_t& n_expert_out);
inline Ds4AssetStatus inspect_ds4_pack_assets(const LauncherConfig* cfg,
                                              const fs::path& root,
                                              double total_phys_gib = 64.0,
                                              const Ds4DefaultAssetPaths& defs = Ds4DefaultAssetPaths{});

inline JsonValue apply_config_to_json(const LauncherConfig& cfg) {
    JsonValue doc = cfg.raw_json.is_object() ? cfg.raw_json : JsonValue::make_object();
    doc.set("exe", JsonValue::make_string(cfg.exe));
    if (!cfg.cwd.empty()) doc.set("cwd", JsonValue::make_string(cfg.cwd));
    doc.set("host", JsonValue::make_string(cfg.host.empty() ? "127.0.0.1" : cfg.host));
    doc.set("port", JsonValue::make_int(cfg.port > 0 && cfg.port <= 65535 ? cfg.port : 8080));
    if (!cfg.model_name.empty()) doc.set("model_name", JsonValue::make_string(cfg.model_name));
    if (!cfg.protocol.empty()) doc.set("protocol", JsonValue::make_string(cfg.protocol));
    if (!cfg.tokenizer_dir.empty()) doc.set("tokenizer", JsonValue::make_string(cfg.tokenizer_dir));
    if (!cfg.log_path.empty()) doc.set("log", JsonValue::make_string(cfg.log_path));
    const bool is_ds4_cfg = is_deepseek41_config_hint(cfg);
    const bool is_m5_cfg = is_m5_config_hint(cfg);
    const bool is_mg_cfg = !is_m5_cfg && is_mg_config_hint(cfg);
    if (cfg.keepwarm_s == static_cast<double>(static_cast<int64_t>(cfg.keepwarm_s))) {
        doc.set("keepwarm", JsonValue::make_int(static_cast<int64_t>(cfg.keepwarm_s)));
    } else {
        doc.set("keepwarm", JsonValue::make_double(cfg.keepwarm_s));
    }

    // Preserve all existing engine args; update --pack/--pack-dir, --native, --ple-gguf, DS4/M5 paths, and --max-context/--max-ctx
    JsonValue* args = doc.find_mut("args");
    if (!args || !args->is_array()) {
        args = &doc.set("args", JsonValue::make_array());
    }
    if (is_m5_cfg) {
        // Strip non-M5 flags so architec-m5.exe only receives supported options.
        for (const char* non_m5 : {
                 "--pack", "--pack-dir", "--native", "--ple-gguf", "--ple-io", "--mirror-experts",
                 "--engram-gguf", "--dspark-gguf", "--dspark", "--expert-cache", "--mtp",
                 "--loop-adapter", "--loop-mode", "--loop-passes", "--spec", "--spec-min-p",
                 "--spec-window", "--suffix-draft", "--adapt-every", "--kv",
                 "--pcie-frac", "--prefill", "--draft-vocab", "--batch",
                 "--expert-used", "--expert-cum-mass", "--expert-adapt-start-layer",
                 "--expert-min-used", "--l1-dynamic-promote", "--l1-promote-hits",
                 "--conversation-cache-mib", "--conversation-cache-min-free-mib",
                 "--conversation-cache-park-gain", "--conversation-cache-min-tokens",
                 "--conversation-save", "--conversation-save-checkpoints",
                 "--conversation-save-mib", "--conversation-save-hours",
                 "--expert-profile-save", "--expert-profile-save-every"}) {
            remove_arg_flag(*args, non_m5);
        }
        set_arg_switch(*args, "--vision", false);
        set_arg_switch(*args, "--no-l1-dynamic-promote", false);
        set_arg_switch(*args, "--prompt-cache-tail", false);
        set_arg_switch(*args, "--prompt-cache-spread", false);
        set_arg_switch(*args, "--conversation-save-compress", false);
        if (!cfg.m5_model_gguf.empty()) {
            set_arg_flag(*args, "--model", cfg.m5_model_gguf);
        }
        if (get_arg_flag(*args, "--trunk-precision").empty()) {
            set_arg_flag(*args, "--trunk-precision", "fp8");
        }
        if (get_arg_flag(*args, "--vram-min-free-mib").empty()) {
            set_arg_flag(*args, "--vram-min-free-mib", "1250");
        }
        if (get_arg_flag(*args, "--prefill-chunk").empty()) {
            set_arg_flag(*args, "--prefill-chunk", "512");
        }
        const double mtf = (std::isfinite(cfg.max_think_frac) && cfg.max_think_frac >= 0.0 && cfg.max_think_frac <= 1.0)
                               ? cfg.max_think_frac
                               : 0.75;
        set_arg_flag(*args, "--max-think-frac", format_double_compact(mtf));
        doc.set("max_think_frac", JsonValue::make_double(mtf));
        if (!cfg.expert_profile.empty()) {
            set_arg_flag(*args, "--expert-profile", cfg.expert_profile);
        } else if (cfg.expert_profile_cleared) {
            remove_arg_flag(*args, "--expert-profile");
        }
        if (!cfg.pack_cache.empty() && !cfg.m5_pack_cache_disabled) {
            set_arg_flag(*args, "--pack-cache", cfg.pack_cache);
        } else {
            remove_arg_flag(*args, "--pack-cache");
        }
        if (cfg.m5_pack_cache_disabled || doc.find("m5_pack_cache_disabled") != nullptr) {
            doc.set("m5_pack_cache_disabled", JsonValue::make_bool(cfg.m5_pack_cache_disabled));
        }
        if (cfg.max_context > 0) {
            set_arg_flag(*args, "--max-context", std::to_string(cfg.max_context));
        } else {
            set_arg_flag(*args, "--max-context", "32768");
        }
        doc.set("ready_timeout_s", JsonValue::make_int(cfg.ready_timeout_s >= 360 ? cfg.ready_timeout_s : 900));
        doc.erase("vision");
        doc.erase("ds4_speed_mode");
        doc.erase("expert_profile_save");
        doc.erase("conversation_save");
        doc.erase("conversation_save_compress");
    } else if (is_mg_cfg) {
        // ArcHitecture-MG reads top-level model/mmproj/dflash/draft_gear/max_context/prefill_chunk keys
        // in own/serve/server.py (_build_mg_service); strip all non-MG CLI args so H/Q4/DS4/M5 flags never leak.
        args->aval.clear();
        doc.set("max_context", JsonValue::make_int(cfg.max_context > 0 ? cfg.max_context : 32768));
        int64_t mg_pf_chunk = 1024;
        if (auto* v = doc.find("prefill_chunk"); v && v->is_number()) {
            const int64_t cur = v->as_int(1024);
            if (cur >= 128 && cur <= 1024) mg_pf_chunk = cur;
        }
        doc.set("prefill_chunk", JsonValue::make_int(mg_pf_chunk));
        doc.erase("tokenizer");
        doc.erase("vision");
        doc.erase("ds4_speed_mode");
        doc.erase("expert_profile_save");
        doc.erase("conversation_save");
        doc.erase("conversation_save_compress");
        doc.erase("m5_pack_cache_disabled");
    } else if (is_ds4_cfg) {
        // Phase XT-9 / v1.17.1: Strip all H / Q4 / M5 / MG-only flags so architec-ds4.exe never receives unsupported options.
        // Value-taking flags use remove_arg_flag(); standalone boolean switches MUST use set_arg_switch(..., false)
        // so they never consume the following flag token.
        for (const char* non_ds4 : {
                 "--model", "--pack-cache", "--trunk-precision", "--vram-min-free-mib",
                 "--max-think-frac", "--pack", "--native", "--ple-gguf", "--ple-io",
                 "--kv", "--mtp", "--spec", "--spec-min-p", "--spec-window",
                 "--suffix-draft", "--adapt-every", "--draft-vocab", "--pcie-frac",
                 "--prefill", "--batch", "--expert-cache",
                 "--loop-adapter", "--loop-mode", "--loop-passes",
                 "--conversation-cache-mib", "--conversation-cache-min-free-mib",
                 "--conversation-cache-park-gain", "--conversation-cache-min-tokens",
                 "--conversation-save", "--conversation-save-checkpoints",
                 "--conversation-save-mib", "--conversation-save-hours",
                 "--expert-profile-save", "--expert-profile-save-every"}) {
            remove_arg_flag(*args, non_ds4);
        }
        for (const char* non_ds4_sw : {
                 "--prompt-cache-tail", "--prompt-cache-spread", "--conversation-save-compress"}) {
            set_arg_switch(*args, non_ds4_sw, false);
        }
        std::error_code ds4_ec;
        fs::path ds4_base;
        if (!cfg.cwd.empty() && cfg.cwd != ".") {
            ds4_base = fs::path(utf8_to_wide(cfg.cwd));
        } else if (!cfg.config_path.empty()) {
            ds4_base = fs::path(utf8_to_wide(cfg.config_path)).parent_path();
        }
        auto ds4_resolve = [&](const std::string& raw) -> fs::path {
            if (raw.empty()) return {};
            fs::path fp(utf8_to_wide(raw));
            if (fp.is_absolute() || ds4_base.empty()) return fp.lexically_normal();
            return (ds4_base / fp).lexically_normal();
        };
        const Ds4AssetStatus ds4_st = inspect_ds4_pack_assets(&cfg, ds4_base);
        const std::string eff_pack = !cfg.pack_dir.empty()
                                         ? cfg.pack_dir
                                         : (ds4_st.has_pack_dir ? wide_to_utf8(ds4_st.pack_dir.wstring()) : std::string());
        const std::string eff_mirror = !cfg.mirror_experts.empty()
                                           ? cfg.mirror_experts
                                           : (ds4_st.has_mirror_experts ? wide_to_utf8(ds4_st.mirror_experts.wstring()) : std::string());
        const std::string eff_engram = !cfg.engram_gguf.empty()
                                           ? cfg.engram_gguf
                                           : (ds4_st.has_engram_gguf ? wide_to_utf8(ds4_st.engram_gguf.wstring()) : std::string());
        const std::string eff_dspark = !cfg.dspark_gguf.empty()
                                           ? cfg.dspark_gguf
                                           : (ds4_st.has_dspark_gguf ? wide_to_utf8(ds4_st.dspark_gguf.wstring()) : std::string());
        if (!eff_pack.empty()) {
            set_arg_flag(*args, "--pack-dir", eff_pack);
        }
        if (!eff_mirror.empty()) {
            set_arg_flag(*args, "--mirror-experts", eff_mirror);
        }
        if (!eff_engram.empty()) {
            set_arg_flag(*args, "--engram-gguf", eff_engram);
        }
        if (!eff_dspark.empty()) {
            set_arg_flag(*args, "--dspark-gguf", eff_dspark);
        }
        if (!cfg.expert_profile.empty()) {
            const fs::path prof_p = ds4_resolve(cfg.expert_profile);
            bool allow_prof = true;
            if (fs::is_regular_file(prof_p, ds4_ec)) {
                uint32_t nl = 0, ne = 0;
                if (!inspect_expert_profile_dims(prof_p, nl, ne) || nl != 40u || ne != 320u) {
                    allow_prof = false;
                }
            }
            if (allow_prof) {
                set_arg_flag(*args, "--expert-profile", cfg.expert_profile);
            } else {
                remove_arg_flag(*args, "--expert-profile");
            }
        } else if (cfg.expert_profile_cleared) {
            remove_arg_flag(*args, "--expert-profile");
        }
        // Supply safe DS4 production defaults when switching from H/Q4/M5/MG without DS4-specific runtime flags.
        if (get_arg_flag(*args, "--threads").empty()) {
            set_arg_flag(*args, "--threads", "16");
        }
        if (get_arg_flag(*args, "--pcie-split").empty() && !has_arg_switch(*args, "--no-pcie-split")) {
            set_arg_flag(*args, "--pcie-split", "1");
        }
        if (get_arg_flag(*args, "--l2-gpu-split").empty() && get_arg_flag(*args, "--l2-gpu-ratio").empty()) {
            set_arg_flag(*args, "--l2-gpu-split", "1.0");
        }
        if (get_arg_flag(*args, "--l2-gb").empty()) {
            set_arg_flag(*args, "--l2-gb", "42.5");
        }
        if (get_arg_flag(*args, "--vram-reserve-gb").empty() && get_arg_flag(*args, "--vram-reserve-mib").empty()) {
            set_arg_flag(*args, "--vram-reserve-gb", "1.2");
        }
        if (get_arg_flag(*args, "--engram-lru-mb").empty()) {
            set_arg_flag(*args, "--engram-lru-mb", "1024");
        }
        if (!eff_dspark.empty() && !has_arg_switch(*args, "--no-dspark")) {
            if (get_arg_flag(*args, "--dspark-draft-max").empty()) {
                set_arg_flag(*args, "--dspark-draft-max", "5");
            }
            if (get_arg_flag(*args, "--dspark-p-min").empty()) {
                set_arg_flag(*args, "--dspark-p-min", "0.45");
            }
        }
        if (cfg.max_context > 0) {
            set_arg_flag(*args, cfg.ctx_flag_uses_max_ctx ? "--max-ctx" : "--max-context", std::to_string(cfg.max_context));
        }
        doc.erase("m5_pack_cache_disabled");
        doc.erase("conversation_save");
        doc.erase("conversation_save_compress");
        doc.erase("conversation_save_checkpoints");
        doc.erase("conversation_save_mib");
        doc.erase("conversation_save_hours");
        if (cfg.ready_timeout_s > 0) {
            doc.set("ready_timeout_s", JsonValue::make_int(cfg.ready_timeout_s));
        }
        if (!cfg.expert_profile_save.empty()) {
            const std::string low_save = to_lower_ascii(cfg.expert_profile_save);
            bool allow_save = (low_save.find("ud-iq4-xs") == std::string::npos &&
                               low_save.find("ud_iq4_xs") == std::string::npos &&
                               low_save.find("iq3") == std::string::npos &&
                               low_save.find("qwen") == std::string::npos &&
                               low_save.find("gyro") == std::string::npos);
            const fs::path save_p = ds4_resolve(cfg.expert_profile_save);
            if (allow_save && fs::is_regular_file(save_p, ds4_ec)) {
                uint32_t nl = 0, ne = 0;
                if (!inspect_expert_profile_dims(save_p, nl, ne) || nl != 40u || ne != 320u) {
                    allow_save = false;
                }
            }
            if (allow_save) {
                doc.set("expert_profile_save", JsonValue::make_string(cfg.expert_profile_save));
            } else {
                doc.erase("expert_profile_save");
            }
        } else if (cfg.expert_profile_save_cleared) {
            doc.erase("expert_profile_save");
        }
        if (auto* env_obj = doc.find_mut("env"); env_obj && env_obj->is_object()) {
            for (const char* non_ds4_env : {
                     "ARCHI_ARENA_LOW_RAM", "ARCHI_ARENA_LARGE_PAGES", "ARCHI_ROUTE_PRIOR",
                     "ARCHI_KVA", "ARCHI_SERVE_SKIP_CAPTURE", "ARCHI_DRAFT_COST_LOG",
                     "ARCHI_DRAFT_COST_ROBUST", "ARCHI_ATTN_MERGE_ACTIVE", "ARCHI_GR_UP_V2",
                     "ARCHI_GR_UP_OWN", "ARCHI_HC_DOWN_OWN", "ARCHI_ROUTER_OWN",
                     "ARCHI_POLICY_OWN", "ARCHI_EXPERT_OWN", "ARCHI_ROUTE_TOP10_SKIP"}) {
                env_obj->erase(non_ds4_env);
            }
            if (!env_obj->find("ZES_ENABLE_SYSMAN")) {
                env_obj->set("ZES_ENABLE_SYSMAN", JsonValue::make_string("1"));
            }
            if (!env_obj->find("SYCL_CACHE_PERSISTENT")) {
                env_obj->set("SYCL_CACHE_PERSISTENT", JsonValue::make_string("0"));
            }
        }
        args = doc.find_mut("args");
    } else {
        remove_arg_flag(*args, "--model");
        remove_arg_flag(*args, "--pack-cache");
        remove_arg_flag(*args, "--trunk-precision");
        remove_arg_flag(*args, "--vram-min-free-mib");
        remove_arg_flag(*args, "--prefill-chunk");
        remove_arg_flag(*args, "--max-think-frac");
        doc.erase("m5_pack_cache_disabled");
        if (cfg.ready_timeout_s > 0) {
            doc.set("ready_timeout_s", JsonValue::make_int(cfg.ready_timeout_s));
        }
        if (!cfg.pack_dir.empty()) {
            if (cfg.pack_flag_uses_pack_dir || is_ds4_cfg) {
                set_arg_flag(*args, "--pack-dir", cfg.pack_dir);
                remove_arg_flag(*args, "--pack");
            } else {
                set_arg_flag(*args, "--pack", cfg.pack_dir);
            }
        }
        if (!cfg.native_gguf.empty()) {
            set_arg_flag(*args, "--native", cfg.native_gguf);
        }
        if (!cfg.ple_gguf.empty()) {
            set_arg_flag(*args, "--ple-gguf", cfg.ple_gguf);
        }
        if (!cfg.mirror_experts.empty()) {
            set_arg_flag(*args, "--mirror-experts", cfg.mirror_experts);
        }
        if (!cfg.engram_gguf.empty()) {
            set_arg_flag(*args, "--engram-gguf", cfg.engram_gguf);
        }
        if (!cfg.dspark_gguf.empty()) {
            set_arg_flag(*args, "--dspark-gguf", cfg.dspark_gguf);
        }
        if (!cfg.expert_cache.empty()) {
            set_arg_flag(*args, "--expert-cache", cfg.expert_cache);
        }
        if (!cfg.expert_profile.empty()) {
            set_arg_flag(*args, "--expert-profile", cfg.expert_profile);
        } else if (cfg.expert_profile_cleared) {
            remove_arg_flag(*args, "--expert-profile");
        }
        if (!cfg.mtp_spec.empty()) {
            set_arg_flag(*args, "--mtp", cfg.mtp_spec);
        }
        if (!cfg.expert_profile_save.empty()) {
            doc.set("expert_profile_save", JsonValue::make_string(cfg.expert_profile_save));
        } else if (cfg.expert_profile_save_cleared) {
            doc.erase("expert_profile_save");
        }
        if (!cfg.conversation_save.empty()) {
            doc.set("conversation_save", JsonValue::make_string(cfg.conversation_save));
        }
        if (cfg.max_context > 0) {
            set_arg_flag(*args, cfg.ctx_flag_uses_max_ctx ? "--max-ctx" : "--max-context", std::to_string(cfg.max_context));
        }
    }
    set_arg_switch(*args, "--ephemeral", cfg.ephemeral);
    if (cfg.ephemeral || doc.find("ephemeral") != nullptr) {
        doc.set("ephemeral", JsonValue::make_bool(cfg.ephemeral));
    }
    if (!is_ds4_cfg && !is_m5_cfg && !is_mg_cfg && !cfg.loop_adapter.empty() && normalize_loop_mode(cfg.loop_mode) != "off") {
        set_arg_flag(*args, "--loop-adapter", cfg.loop_adapter);
        set_arg_flag(*args, "--loop-mode", normalize_loop_mode(cfg.loop_mode));
        const int lp = (cfg.loop_passes >= 1 && cfg.loop_passes <= 3) ? cfg.loop_passes : 3;
        if (lp != 3) {
            set_arg_flag(*args, "--loop-passes", std::to_string(lp));
        } else {
            remove_arg_flag(*args, "--loop-passes");
        }
    } else {
        remove_arg_flag(*args, "--loop-adapter");
        remove_arg_flag(*args, "--loop-mode");
        remove_arg_flag(*args, "--loop-passes");
    }

    // v1.13.0: ArcHitecture-X 4-stage Speed Mode CLI sync (when active)
    if (is_ds4_cfg && cfg.has_ds4_speed_mode) {
        apply_ds4_speed_mode_to_args(*args, cfg.ds4_speed_mode);
        doc.set("ds4_speed_mode", JsonValue::make_string(ds4_speed_mode_id(cfg.ds4_speed_mode)));
    } else if (!is_ds4_cfg) {
        doc.erase("ds4_speed_mode");
    }

    // CVec v4: ArcHitecture-M5 3-stage behavior profile sync (when active)
    if (is_m5_cfg && cfg.has_m5_behavior_profile) {
        doc.set("m5_behavior_profile", JsonValue::make_string(m5_behavior_profile_id(cfg.m5_behavior_profile)));
        doc.set("m5_clean_system_prompt", JsonValue::make_bool(cfg.m5_clean_system_prompt));
    } else if (!is_m5_cfg) {
        doc.erase("m5_behavior_profile");
        doc.erase("m5_clean_system_prompt");
    }
    // Phase MG-3B..MG-4: ArcHitecture-MG config sync (when active)
    if (is_mg_cfg) {
        if (!cfg.mg_model_gguf.empty()) doc.set("model", JsonValue::make_string(cfg.mg_model_gguf));
        if (!cfg.mg_mmproj_gguf.empty()) doc.set("mmproj", JsonValue::make_string(cfg.mg_mmproj_gguf));
        if (!cfg.mg_dflash_gguf.empty()) doc.set("dflash", JsonValue::make_string(cfg.mg_dflash_gguf));
        doc.set("draft_gear", JsonValue::make_string(cfg.mg_draft_gear.empty() ? std::string("auto") : cfg.mg_draft_gear));
        if (!cfg.mg_cvec_dir.empty()) {
            doc.set("cvec_dir", JsonValue::make_string(cfg.mg_cvec_dir));
            std::error_code cv_ec;
            const fs::path cvd(utf8_to_wide(cfg.mg_cvec_dir));
            const fs::path sg = (cvd / L"mg_strict_guard_additive_rms.gguf").lexically_normal();
            const fs::path cr = (cvd / L"mg_creative_project_orth_be.gguf").lexically_normal();
            if (fs::is_regular_file(sg, cv_ec) || fs::is_regular_file(cr, cv_ec)) {
                JsonValue& cvf = doc.ensure_object("cvec_files");
                if (fs::is_regular_file(sg, cv_ec)) cvf.set("strict_guard", JsonValue::make_string(wide_to_utf8(sg.wstring())));
                if (fs::is_regular_file(cr, cv_ec)) cvf.set("creative", JsonValue::make_string(wide_to_utf8(cr.wstring())));
            }
        }
        doc.set("image_max_tokens", JsonValue::make_int(cfg.mg_image_max_tokens > 0 ? cfg.mg_image_max_tokens : 4096));
        doc.set("mg_profile", JsonValue::make_string(mg_behavior_profile_id(cfg.mg_behavior_profile)));
        doc.set("default_top_p", JsonValue::make_double(0.95));
        doc.set("default_top_k", JsonValue::make_int(64));
    } else {
        doc.erase("mg_profile");
        doc.erase("dflash");
        doc.erase("draft_gear");
        doc.erase("cvec_files");
    }

    // v1.13.0: Default temperature & thinking budget / thinking toggle / reasoning effort
    if (cfg.has_default_temperature && std::isfinite(cfg.default_temperature) &&
        cfg.default_temperature >= 0.0 && cfg.default_temperature <= 2.0) {
        doc.set("default_temperature", JsonValue::make_double(cfg.default_temperature));
    } else {
        doc.erase("default_temperature");
    }
    if (cfg.reasoning_budget_tokens > 0) {
        doc.set("reasoning_budget_tokens", JsonValue::make_int(cfg.reasoning_budget_tokens));
    } else if (doc.find("reasoning_budget_tokens") != nullptr) {
        doc.set("reasoning_budget_tokens", JsonValue::make_int(0));
    }
    if (cfg.default_enable_thinking_off) {
        doc.set("default_enable_thinking", JsonValue::make_bool(false));
    } else {
        doc.erase("default_enable_thinking");
    }
    if (!cfg.default_reasoning_effort.empty()) {
        doc.set("default_reasoning_effort", JsonValue::make_string(cfg.default_reasoning_effort));
    } else {
        doc.erase("default_reasoning_effort");
    }

    // Preserve existing vision fields if present (non-M5, non-MG only; MG uses built-in mmproj)
    if (!is_m5_cfg && !is_mg_cfg) {
        if (auto* vis = doc.find_mut("vision"); vis && vis->is_object()) {
            if (!cfg.vision_exe.empty()) vis->set("exe", JsonValue::make_string(cfg.vision_exe));
            if (!cfg.vision_model.empty()) vis->set("model", JsonValue::make_string(cfg.vision_model));
            if (!cfg.vision_mmproj.empty()) vis->set("mmproj", JsonValue::make_string(cfg.vision_mmproj));
        }
    }

    // R3 Language Guard (preserve penalty / exemption keys if already present; forced OFF on M5)
    JsonValue& lg = doc.ensure_object("lang_guard");
    const std::string lg_mode = is_m5_cfg ? std::string("off") : normalize_lang_guard_mode(cfg.lang_guard_mode, cfg.lang_guard_enabled);
    lg.set("enabled", JsonValue::make_bool(lg_mode != "off"));
    lg.set("mode", JsonValue::make_string(lg_mode));
    if (!is_m5_cfg) {
        if (!lg.find("penalty_non_jis")) lg.set("penalty_non_jis", JsonValue::make_double(-4.5));
        if (!lg.find("penalty_hangul")) lg.set("penalty_hangul", JsonValue::make_double(-4.5));
        if (!lg.find("penalty_zh_func")) lg.set("penalty_zh_func", JsonValue::make_double(-3.5));
        if (!lg.find("exempt_thinking")) lg.set("exempt_thinking", JsonValue::make_bool(true));
        if (!lg.find("exempt_code_block")) lg.set("exempt_code_block", JsonValue::make_bool(true));
        if (!lg.find("whitelist_conversation_chars")) lg.set("whitelist_conversation_chars", JsonValue::make_bool(true));
        if (!lg.find("relax_consecutive_hits")) lg.set("relax_consecutive_hits", JsonValue::make_int(0));
    }

    // Top-n-sigma: explicit value is written back as-is; Qwen4 + Language Guard ON gets the recommended 1.2 (never overrides JSON).
    if (cfg.has_top_nsigma) {
        doc.set("top_nsigma", JsonValue::make_double(cfg.top_nsigma));
    } else if (lg_mode != "off" && !doc.find("top_nsigma") &&
               name_is_qwen4_35b(cfg.exe + " " + cfg.model_name + " " + cfg.pack_dir)) {
        doc.set("top_nsigma", JsonValue::make_double(1.2));
    }

    // R2 Control Vector (strictly OFF by default; supported across 2560d H/N/L, 2048d S/F, 3072d M5, and 5120d X)
    JsonValue& cv = doc.ensure_object("control_vector");
    cv.set("enabled", JsonValue::make_bool(cfg.cvec_enabled));
    cv.set("preset", JsonValue::make_string(cfg.cvec_use_preset ? "auto" : "off"));
    cv.set("use_preset", JsonValue::make_bool(cfg.cvec_use_preset));
    cv.set("path", JsonValue::make_string(cfg.cvec_path));
    cv.set("mode", JsonValue::make_string(normalize_cvec_mode(cfg.cvec_mode)));
    cv.set("dir", JsonValue::make_string(normalize_cvec_dir(cfg.cvec_dir)));
    JsonValue layers = JsonValue::make_array();
    const int def_start = is_m5_cfg ? 1 : (is_mg_cfg ? 8 : 4);
    const int def_end = is_m5_cfg ? 39 : (is_mg_cfg ? 46 : (is_ds4_cfg ? 36 : 44));
    layers.aval.push_back(JsonValue::make_int(cfg.cvec_layer_start >= 0 ? cfg.cvec_layer_start : def_start));
    layers.aval.push_back(JsonValue::make_int(cfg.cvec_layer_end >= cfg.cvec_layer_start ? cfg.cvec_layer_end : def_end));
    cv.set("layers", std::move(layers));
    cv.set("default_scale", JsonValue::make_double(std::isfinite(cfg.cvec_scale) ? cfg.cvec_scale : 1.0));

    return doc;
}

inline bool load_config_file(const fs::path& path, LauncherConfig& cfg, std::string* err_out = nullptr) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        if (err_out) *err_out = "cannot open config file: " + wide_to_utf8(path.wstring());
        return false;
    }
    std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    cfg.config_path = wide_to_utf8(path.wstring());
    return load_config_from_json_string(content, cfg, err_out);
}

inline bool save_config_file(const fs::path& path, const LauncherConfig& cfg, std::string* err_out = nullptr) {
    const JsonValue doc = apply_config_to_json(cfg);
    const std::string text = dump_json(doc, 2);
    std::error_code ec;
    if (path.has_parent_path()) fs::create_directories(path.parent_path(), ec);
    // Atomic write via sibling temp file
    fs::path tmp = path;
    tmp += L".tmp";
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            if (err_out) *err_out = "cannot write temp config file: " + wide_to_utf8(tmp.wstring());
            return false;
        }
        ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
        ofs.flush();
        if (!ofs) {
            if (err_out) *err_out = "failed flushing temp config file";
            return false;
        }
    }
    fs::rename(tmp, path, ec);
    if (ec) {
        // Windows rename fails if destination exists; fall back to overwrite copy + remove
        fs::copy_file(tmp, path, fs::copy_options::overwrite_existing, ec);
        std::error_code ec2;
        fs::remove(tmp, ec2);
        if (ec) {
            if (err_out) *err_out = "failed replacing config file: " + ec.message();
            return false;
        }
    }
    return true;
}

// Quote a single Windows CommandLineToArgvW argument safely.
inline std::wstring quote_win_arg(std::wstring_view arg) {
    if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring_view::npos) {
        return std::wstring(arg);
    }
    std::wstring out;
    out.push_back(L'"');
    for (auto it = arg.begin(); ; ++it) {
        size_t bs = 0;
        while (it != arg.end() && *it == L'\\') {
            ++it;
            ++bs;
        }
        if (it == arg.end()) {
            out.append(bs * 2, L'\\');
            break;
        }
        if (*it == L'"') {
            out.append(bs * 2 + 1, L'\\');
            out.push_back(L'"');
        } else {
            out.append(bs, L'\\');
            out.push_back(*it);
        }
    }
    out.push_back(L'"');
    return out;
}

inline std::wstring join_win_cmdline(const std::vector<std::wstring>& argv) {
    std::wstring cmd;
    for (size_t i = 0; i < argv.size(); ++i) {
        if (i > 0) cmd.push_back(L' ');
        cmd.append(quote_win_arg(argv[i]));
    }
    return cmd;
}

// Build argv for launching `own/serve/server.py` matching the exact Phase 26/27 CLI contract.
inline std::vector<std::wstring> build_server_argv(
    const std::wstring& python_exe,
    const std::wstring& server_py,
    const std::wstring& config_json_path,
    const LauncherConfig& cfg,
    const std::wstring& engine_kind = L"architec") {
    std::vector<std::wstring> argv;
    argv.push_back(python_exe);
    argv.push_back(L"-u");  // unbuffered stdout/stderr for real-time pipe streaming
    argv.push_back(server_py);
    argv.push_back(L"--engine");
    argv.push_back(engine_kind);
    if (!config_json_path.empty()) {
        argv.push_back(L"--config");
        argv.push_back(config_json_path);
    }
    argv.push_back(L"--host");
    argv.push_back(utf8_to_wide(cfg.host.empty() ? "127.0.0.1" : cfg.host));
    argv.push_back(L"--port");
    argv.push_back(std::to_wstring(cfg.port > 0 && cfg.port <= 65535 ? cfg.port : 8080));

    // Keepwarm interval (ArcHitecture-X uses built-in ServeEvictionGuard, so 0 is preserved)
    const bool is_ds4_cfg = is_deepseek41_config_hint(cfg);
    const double eff_kw = (cfg.keepwarm_s >= 0.0) ? cfg.keepwarm_s : (is_ds4_cfg ? 0.0 : 25.0);
    argv.push_back(L"--keepwarm-s");
    argv.push_back(utf8_to_wide(format_double_compact(eff_kw)));

    // R3 Language Guard explicit CLI pass-through (default OFF; forced OFF on M5)
    const bool is_m5_cfg = is_m5_config_hint(cfg);
    const std::string lg_mode = is_m5_cfg ? std::string("off") : normalize_lang_guard_mode(cfg.lang_guard_mode, cfg.lang_guard_enabled);
    argv.push_back(L"--lang-guard");
    argv.push_back(utf8_to_wide(lg_mode));

    // R2 Control Vector explicit CLI pass-through (strictly OFF by default; supported on 5120d X / 2560d / 2048d)
    argv.push_back(L"--cvec-enabled");
    argv.push_back(cfg.cvec_enabled ? L"on" : L"off");
    if (!cfg.cvec_path.empty()) {
        argv.push_back(L"--cvec-path");
        argv.push_back(utf8_to_wide(cfg.cvec_path));
        argv.push_back(L"--cvec-scale");
        argv.push_back(utf8_to_wide(format_double_compact(cfg.cvec_scale)));
        argv.push_back(L"--cvec-mode");
        argv.push_back(utf8_to_wide(normalize_cvec_mode(cfg.cvec_mode)));
        argv.push_back(L"--cvec-dir");
        argv.push_back(utf8_to_wide(normalize_cvec_dir(cfg.cvec_dir)));
        argv.push_back(L"--cvec-layers");
        argv.push_back(std::to_wstring(cfg.cvec_layer_start) + L"," + std::to_wstring(cfg.cvec_layer_end));
    } else if (cfg.cvec_enabled && cfg.cvec_use_preset) {
        argv.push_back(L"--cvec-preset");
        argv.push_back(L"auto");
        if (cfg.cvec_scale_explicit || (std::isfinite(cfg.cvec_scale) && std::fabs(cfg.cvec_scale - 1.0) > 1e-6)) {
            argv.push_back(L"--cvec-scale");
            argv.push_back(utf8_to_wide(format_double_compact(cfg.cvec_scale)));
        }
    }
    if (cfg.has_default_temperature && std::isfinite(cfg.default_temperature) &&
        cfg.default_temperature >= 0.0 && cfg.default_temperature <= 2.0) {
        argv.push_back(L"--default-temperature");
        argv.push_back(utf8_to_wide(format_double_compact(cfg.default_temperature)));
    }
    if (cfg.reasoning_budget_tokens > 0) {
        argv.push_back(L"--reasoning-budget-tokens");
        argv.push_back(std::to_wstring(cfg.reasoning_budget_tokens));
    }
    if (cfg.default_enable_thinking_off) {
        argv.push_back(L"--default-enable-thinking");
        argv.push_back(L"off");
    }
    if (!cfg.default_reasoning_effort.empty()) {
        argv.push_back(L"--default-reasoning-effort");
        argv.push_back(utf8_to_wide(cfg.default_reasoning_effort));
    }
    if (is_m5_cfg && std::isfinite(cfg.max_think_frac) && cfg.max_think_frac >= 0.0 && cfg.max_think_frac <= 1.0) {
        argv.push_back(L"--max-think-frac");
        argv.push_back(utf8_to_wide(format_double_compact(cfg.max_think_frac)));
    }
    if (cfg.ephemeral) {
        argv.push_back(L"--ephemeral");
        if (cfg.max_context > 0) {
            argv.push_back(L"--max-context");
            argv.push_back(std::to_wstring(cfg.max_context));
        }
    }
    return argv;
}

// Validate basic fields before launching. Returns empty string on OK, or human-readable error.
inline std::string validate_launcher_config(const LauncherConfig& cfg,
                                            bool allow_empty_cvec_for_preset = false) {
    if (cfg.host.empty()) return "Bind IP (host) cannot be empty";
    if (cfg.port < 1 || cfg.port > 65535) return "Port must be between 1 and 65535";
    if (cfg.max_context < 1024 || cfg.max_context > 1048576) {
        return "Context length must be between 1024 and 1048576";
    }
    if (!std::isfinite(cfg.cvec_scale) || cfg.cvec_scale < -10.0 || cfg.cvec_scale > 10.0) {
        return "Control Vector scale must be a finite number in [-10.0, 10.0]";
    }
    if (cfg.has_default_temperature &&
        (!std::isfinite(cfg.default_temperature) || cfg.default_temperature < 0.0 || cfg.default_temperature > 2.0)) {
        return "Default temperature must be a finite number in [0.0, 2.0]";
    }
    if (cfg.reasoning_budget_tokens < 0 || cfg.reasoning_budget_tokens > 1048576) {
        return "Reasoning budget tokens must be between 0 and 1048576";
    }
    if (cfg.cvec_enabled && cfg.cvec_path.empty() && !(allow_empty_cvec_for_preset && cfg.cvec_use_preset)) {
        return "Control Vector is enabled, but no .gguf file path is selected";
    }
    return {};
}

// Launcher-side preferences persisted separately in config/launcher-prefs.json
// so immutable production configs are never altered.
// v1.4.0 memory profile (ArcHitecture-L 32 GB low-DRAM mode). Default Auto keeps 64 GB machines
// bit-identical to v1.3.0 behaviour (no extra environment variables are exported).
enum class MemoryProfile { Auto, Standard, LowRam };

inline std::string memory_profile_id(MemoryProfile p) {
    switch (p) {
        case MemoryProfile::Standard: return "standard";
        case MemoryProfile::LowRam: return "low-ram";
        default: return "auto";
    }
}

inline MemoryProfile parse_memory_profile(std::string_view s) {
    const std::string low = to_lower_ascii(s);
    if (low == "standard" || low == "std" || low == "64" || low == "64gb") return MemoryProfile::Standard;
    if (low == "low-ram" || low == "low_ram" || low == "lowram" || low == "low" || low == "l" ||
        low == "32" || low == "32gb" || low == "architec-l") {
        return MemoryProfile::LowRam;
    }
    return MemoryProfile::Auto;
}

inline const char* memory_profile_label_ja(MemoryProfile p) {
    switch (p) {
        case MemoryProfile::Standard: return "標準 (64 GB)";
        case MemoryProfile::LowRam: return "ArcHitecture-L (32 GB)";
        default: return "自動 (RAM 容量で判定)";
    }
}

// Injectable snapshot of GlobalMemoryStatusEx() (unit-testable without Win32).
struct RamStatus {
    std::uint64_t total_phys = 0;       // ullTotalPhys (bytes)
    std::uint64_t total_page_file = 0;  // ullTotalPageFile (= commit limit: RAM + pagefile, bytes)
    std::uint64_t avail_phys = 0;       // ullAvailPhys (bytes)
};

inline constexpr std::uint64_t kGiB = 1024ull * 1024ull * 1024ull;
inline constexpr std::uint64_t kLowRamThresholdBytes = 40ull * kGiB;   // total_phys <= 40 GiB -> ArcHitecture-L
inline constexpr std::uint64_t kCommitWarnBytes = 56ull * kGiB;        // commit limit < 56 GiB -> warn
inline constexpr int kLowRamDefaultContext = 131072;                   // 128K
inline constexpr const char* kLowRamDefaultConvCacheMib = "512";

struct RamDiagnosis {
    bool valid = false;
    double phys_gib = 0.0;
    double commit_gib = 0.0;
    MemoryProfile recommended = MemoryProfile::Standard;  // never Auto
    bool commit_warning = false;
    std::string recommended_label_ja;
    std::string summary_ja;  // one line
    std::string warning_ja;  // empty when no warning
};

inline RamDiagnosis classify_ram(const RamStatus& ram) {
    RamDiagnosis d;
    d.valid = ram.total_phys > 0;
    d.phys_gib = static_cast<double>(ram.total_phys) / static_cast<double>(kGiB);
    d.commit_gib = static_cast<double>(ram.total_page_file) / static_cast<double>(kGiB);
    d.recommended = (d.valid && ram.total_phys <= kLowRamThresholdBytes) ? MemoryProfile::LowRam : MemoryProfile::Standard;
    d.recommended_label_ja = (d.recommended == MemoryProfile::LowRam) ? "ArcHitecture-L 省 DRAM (32 GB)"
                                                                       : "ArcHitecture 標準 (64 GB+)";
    if (!d.valid) {
        d.summary_ja = "メモリ情報を取得できませんでした (推奨: " + d.recommended_label_ja + ")";
        return d;
    }
    d.commit_warning = (ram.total_page_file < kCommitWarnBytes);
    char buf[512];
    std::snprintf(buf, sizeof(buf), "物理 RAM: %.1f GiB | コミット上限: %.1f GiB | 推奨: ", d.phys_gib, d.commit_gib);
    d.summary_ja = std::string(buf) + d.recommended_label_ja;
    if (d.commit_warning) {
        std::snprintf(buf, sizeof(buf),
                      "警告: コミット上限 %.1f GiB が 56 GiB 未満です。Windows のページファイルを 32 GB 以上に設定してください"
                      " (システムのプロパティ > 詳細設定 > パフォーマンス > 仮想メモリ)。",
                      d.commit_gib);
        d.warning_ja = buf;
    }
    return d;
}

// Resolve requested profile to a concrete one (Standard or LowRam). Auto follows total physical RAM.
inline MemoryProfile resolve_memory_profile(MemoryProfile requested, const RamStatus& ram) {
    if (requested == MemoryProfile::Standard || requested == MemoryProfile::LowRam) return requested;
    return classify_ram(ram).recommended;
}

// Child-process environment: Auto resolved to Standard exports nothing (identical to v1.3.0);
// explicit Standard exports ARCHI_LOW_RAM_PROFILE=0; LowRam (explicit or auto) exports =1.
inline void apply_memory_profile_env(std::map<std::wstring, std::wstring>& env_ov,
                                     MemoryProfile requested,
                                     const RamStatus& ram) {
    const MemoryProfile resolved = resolve_memory_profile(requested, ram);
    if (resolved == MemoryProfile::LowRam) {
        env_ov[L"ARCHI_LOW_RAM_PROFILE"] = L"1";
    } else if (requested == MemoryProfile::Standard) {
        env_ov[L"ARCHI_LOW_RAM_PROFILE"] = L"0";
    }
}

// ArcHitecture-L serve defaults: context 128K and --conversation-cache-mib 512.
// force=true (GUI profile switch): overwrite. force=false (headless/auto): only cap an over-large
// context and fill a missing cache flag, so explicit user choices (64K via config) survive.
inline void apply_low_ram_serve_defaults(LauncherConfig& cfg, bool force, std::vector<std::string>* notes_out = nullptr) {
    if (force ? (cfg.max_context != kLowRamDefaultContext) : (cfg.max_context > kLowRamDefaultContext)) {
        cfg.max_context = kLowRamDefaultContext;
        if (notes_out) notes_out->push_back("--max-context -> 131072");
    }
    JsonValue* args = cfg.raw_json.find_mut("args");
    if (!args || !args->is_array()) {
        args = &cfg.raw_json.set("args", JsonValue::make_array());
    }
    const std::string cur = get_arg_flag(*args, "--conversation-cache-mib");
    if ((force || cur.empty()) && cur != kLowRamDefaultConvCacheMib) {
        set_arg_flag(*args, "--conversation-cache-mib", kLowRamDefaultConvCacheMib);
        if (notes_out) notes_out->push_back("--conversation-cache-mib -> 512");
    }
}

struct LauncherPrefs {
    std::string models_root;  // Default: <AppRoot>/models when empty
    MemoryProfile memory_profile = MemoryProfile::Auto;
};

inline fs::path launcher_prefs_path(const fs::path& root) {
    return (root / L"config" / L"launcher-prefs.json").lexically_normal();
}

inline fs::path resolve_models_root(const LauncherPrefs& prefs, const fs::path& root) {
    if (!prefs.models_root.empty()) {
        fs::path p(utf8_to_wide(prefs.models_root));
        if (p.is_absolute()) return p.lexically_normal();
        return (root / p).lexically_normal();
    }
    return (root / L"models").lexically_normal();
}

inline bool load_launcher_prefs(const fs::path& root, LauncherPrefs& prefs) {
    prefs = LauncherPrefs{};
    std::ifstream ifs(launcher_prefs_path(root), std::ios::binary);
    if (!ifs) return false;
    std::string body((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonValue doc;
    if (!parse_json(body, doc) || !doc.is_object()) return false;
    if (auto* v = doc.find("models_root")) prefs.models_root = v->as_string("");
    if (auto* v = doc.find("memory_profile")) prefs.memory_profile = parse_memory_profile(v->as_string("auto"));
    return true;
}

inline bool save_launcher_prefs(const fs::path& root, const LauncherPrefs& prefs, std::string* err_out = nullptr) {
    JsonValue doc = JsonValue::make_object();
    doc.set("models_root", JsonValue::make_string(prefs.models_root));
    doc.set("memory_profile", JsonValue::make_string(memory_profile_id(prefs.memory_profile)));
    const std::string text = dump_json(doc, 2);
    fs::path p = launcher_prefs_path(root);
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        if (err_out) *err_out = "cannot save launcher-prefs.json";
        return false;
    }
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
    return static_cast<bool>(ofs);
}

// Protect immutable production rollback configs (prod-architec-*.json / prod-abl*.json) from accidental overwrite.
inline bool is_protected_prod_profile(const fs::path& path) {
    std::wstring n = path.filename().wstring();
    for (auto& c : n) c = static_cast<wchar_t>(::towlower(c));
    return (n.rfind(L"prod-architec-", 0) == 0 || n.rfind(L"prod-abl", 0) == 0 || n == L"prod-architec.json");
}

inline fs::path default_user_config_path(const fs::path& root) {
    return (root / L"config" / L"architec-user.json").lexically_normal();
}

struct StartBatTargets {
    std::string config_filename;  // e.g. "prod-architec-v180.json"
    std::string serve_dir_name;   // e.g. "own-serve-v180"
};

// Inspect the highest-numbered START-HERE<N>.bat under root (when present) so the GUI launcher
// prioritizes the exact active production config and own-serve-* directory over legacy temporary tags.
inline StartBatTargets detect_latest_start_bat_targets(const fs::path& root) {
    StartBatTargets out;
    std::error_code ec;
    if (!fs::is_directory(root, ec)) return out;
    long long best_num = -1;
    fs::path best_bat;
    for (const auto& entry : fs::directory_iterator(root, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const std::string low = to_lower_ascii(wide_to_utf8(entry.path().filename().wstring()));
        if (low.rfind("start-here", 0) != 0 || low.size() < 15 || low.substr(low.size() - 4) != ".bat") continue;
        const std::string mid = low.substr(10, low.size() - 14);
        if (mid.empty()) continue;
        bool all_digits = true;
        long long num = 0;
        for (char c : mid) {
            if (c < '0' || c > '9') { all_digits = false; break; }
            num = num * 10 + (c - '0');
            if (num > 1000000000LL) num = 1000000000LL;
        }
        if (all_digits && num > best_num) {
            best_num = num;
            best_bat = entry.path();
        }
    }
    if (best_bat.empty()) return out;
    std::ifstream ifs(best_bat, std::ios::binary);
    if (!ifs) return out;
    const std::string body((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    const std::string low = to_lower_ascii(body);

    // Extract config\<name>.json referenced after --config (fallback: first config\prod-architec-*.json)
    auto extract_cfg = [&](size_t from) -> std::string {
        const size_t cpos = low.find("config\\", from);
        if (cpos == std::string::npos) return {};
        const size_t nstart = cpos + 7;
        const size_t jpos = low.find(".json", nstart);
        if (jpos == std::string::npos || jpos - nstart > 128) return {};
        const std::string cand = body.substr(nstart, (jpos + 5) - nstart);
        if (cand.find_first_of("\\/\"' \t\r\n") != std::string::npos) return {};
        return cand;
    };
    const size_t flag_pos = low.find("--config");
    if (flag_pos != std::string::npos) out.config_filename = extract_cfg(flag_pos);
    if (out.config_filename.empty()) out.config_filename = extract_cfg(0);

    // Extract own-serve-<tag> referenced before \own\serve\server.py
    const size_t spos = low.find("own-serve-");
    if (spos != std::string::npos) {
        size_t end = spos;
        while (end < body.size()) {
            const char ch = body[end];
            if ((ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') ||
                ch == '-' || ch == '_' || ch == '.') {
                ++end;
            } else {
                break;
            }
        }
        if (end > spos + 10) out.serve_dir_name = body.substr(spos, end - spos);
    }
    return out;
}

// Inspect a STRP v1 expert profile header (magic="STRP", version=1, n_layers, n_expert).
inline bool inspect_expert_profile_dims(const fs::path& path, uint32_t& n_layers_out, uint32_t& n_expert_out) {
    n_layers_out = 0;
    n_expert_out = 0;
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) return false;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    unsigned char hdr[16] = {};
    if (!ifs.read(reinterpret_cast<char*>(hdr), 16)) return false;
    if (hdr[0] != 'S' || hdr[1] != 'T' || hdr[2] != 'R' || hdr[3] != 'P') return false;
    auto u32 = [&](size_t off) -> uint32_t {
        return static_cast<uint32_t>(hdr[off]) |
               (static_cast<uint32_t>(hdr[off + 1]) << 8) |
               (static_cast<uint32_t>(hdr[off + 2]) << 16) |
               (static_cast<uint32_t>(hdr[off + 3]) << 24);
    };
    const uint32_t ver = u32(4);
    const uint32_t nl = u32(8);
    const uint32_t ne = u32(12);
    if (ver == 0 || ver > 16 || nl == 0 || nl > 1024 || ne == 0 || ne > 65536) return false;
    n_layers_out = nl;
    n_expert_out = ne;
    return true;
}

// Enumerate candidate JSON config profiles under root/config/.
inline std::vector<fs::path> discover_config_profiles(const fs::path& root) {
    std::vector<fs::path> out;
    const fs::path cfg_dir = root / L"config";
    std::error_code ec;
    if (!fs::is_directory(cfg_dir, ec)) return out;
    for (const auto& entry : fs::directory_iterator(cfg_dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        std::wstring fname = entry.path().filename().wstring();
        std::wstring low = fname;
        for (auto& ch : low) ch = static_cast<wchar_t>(::towlower(ch));
        if (low == L"launcher-prefs.json") continue;
        auto ext = entry.path().extension().wstring();
        for (auto& ch : ext) ch = static_cast<wchar_t>(::towlower(ch));
        if (ext == L".json") {
            out.push_back(entry.path());
        }
    }
    const std::wstring active_bat_cfg_low = [&]() -> std::wstring {
        const auto bt = detect_latest_start_bat_targets(root);
        return utf8_to_wide(to_lower_ascii(bt.config_filename));
    }();
    std::sort(out.begin(), out.end(), [&](const fs::path& a, const fs::path& b) {
        static const std::wstring kM = L"prod-architec-m";
        static const std::wstring kV = L"prod-architec-v";
        auto lower = [](const fs::path& p) {
            std::wstring n = p.filename().wstring();
            for (auto& c : n) c = static_cast<wchar_t>(::towlower(c));
            return n;
        };
        auto mnum = [&](const std::wstring& n) -> long long {
            if (n.compare(0, kM.size(), kM) != 0) return -1;
            size_t i = kM.size();
            long long v = -1;
            while (i < n.size() && n[i] >= L'0' && n[i] <= L'9') {
                v = (v < 0 ? 0 : v) * 10 + (n[i] - L'0');
                if (v > 1000000000LL) v = 1000000000LL;
                ++i;
            }
            return v;
        };
        struct VKey {
            bool valid = false;
            long long major = 0;
            long long minor = 0;
            long long patch = 0;
            bool ge_111() const {
                if (!valid) return false;
                if (major != 1) return major > 1;
                if (minor != 1) return minor > 1;
                return patch >= 1;
            }
            bool operator==(const VKey& o) const {
                return valid == o.valid && major == o.major && minor == o.minor && patch == o.patch;
            }
            bool operator>(const VKey& o) const {
                if (major != o.major) return major > o.major;
                if (minor != o.minor) return minor > o.minor;
                return patch > o.patch;
            }
        };
        auto parse_v = [&](const std::wstring& n) -> VKey {
            VKey out_v;
            if (n.compare(0, kV.size(), kV) != 0) return out_v;
            size_t i = kV.size();
            auto read_num = [&]() -> long long {
                long long v = -1;
                while (i < n.size() && n[i] >= L'0' && n[i] <= L'9') {
                    v = (v < 0 ? 0 : v) * 10 + (n[i] - L'0');
                    if (v > 1000000000LL) v = 1000000000LL;
                    ++i;
                }
                return v;
            };
            const long long first = read_num();
            if (first < 0) return out_v;
            if (i < n.size() && n[i] == L'.' && (i + 1 < n.size() && n[i + 1] >= L'0' && n[i + 1] <= L'9')) {
                ++i;
                const long long second = read_num();
                if (second < 0) return out_v;
                long long third = 0;
                if (i < n.size() && n[i] == L'.' && (i + 1 < n.size() && n[i + 1] >= L'0' && n[i + 1] <= L'9')) {
                    ++i;
                    const long long p = read_num();
                    if (p >= 0) third = p;
                }
                out_v.valid = true;
                out_v.major = first;
                out_v.minor = second;
                out_v.patch = third;
                return out_v;
            }
            out_v.valid = true;
            if (first >= 100) {
                out_v.major = first / 100;
                out_v.minor = (first / 10) % 10;
                out_v.patch = first % 10;
            } else {
                out_v.major = 0;
                out_v.minor = 0;
                out_v.patch = first;
            }
            return out_v;
        };
        auto rank = [&](const std::wstring& n) -> int {
            if (n == L"architec-user.json") return 0;
            if (!active_bat_cfg_low.empty() && n == active_bat_cfg_low) return 1;
            const VKey vk = parse_v(n);
            if (vk.valid) {
                // v1.1.1+ (e.g. prod-architec-v111.json) ranks above m33..m69; legacy v110 stays below m33a.
                return vk.ge_111() ? 2 : 4;
            }
            const long long num = mnum(n);
            if (num >= 33 && num <= 69) return 3;
            if (num >= 10 && num <= 32) return 5;
            if (num >= 0) return 6;
            if (n.compare(0, 14, L"prod-architec-") == 0) return 6;
            if (n == L"prod-architec.json") return 7;
            if (n == L"architec.json") return 8;
            if (n.size() >= 13 && n.compare(n.size() - 13, 13, L".example.json") == 0) return 10;
            return 9;
        };
        const std::wstring la = lower(a), lb = lower(b);
        const int ra = rank(la), rb = rank(lb);
        if (ra != rb) return ra < rb;
        if (ra == 2 || ra == 4) {
            const VKey va = parse_v(la), vb = parse_v(lb);
            if (!(va == vb)) return va > vb;
        }
        if (ra == 3 || ra == 5) {
            const long long na = mnum(la), nb = mnum(lb);
            if (na != nb) return na > nb;
        }
        return la > lb;
    });
    return out;
}

// Check whether a pack directory contains required pack payload files (dense.bin & experts.bin).
inline bool is_valid_model_pack_dir(const fs::path& pack_dir) {
    std::error_code ec;
    if (!fs::is_directory(pack_dir, ec)) return false;
    return fs::is_regular_file(pack_dir / L"dense.bin", ec) &&
           fs::is_regular_file(pack_dir / L"experts.bin", ec);
}

// Read shards[0].name from <pack>/experts.bin.src.json when available.
inline std::string read_pack_shard0_name(const fs::path& pdir) {
    if (pdir.empty()) return {};
    std::error_code ec;
    fs::path src_json = pdir / L"experts.bin.src.json";
    if (!fs::is_regular_file(src_json, ec)) return {};
    std::ifstream ifs(src_json, std::ios::binary);
    if (!ifs) return {};
    std::string body((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonValue doc;
    if (!parse_json(body, doc) || !doc.is_object()) return {};
    if (auto* shards = doc.find("shards"); shards && shards->is_array() && !shards->aval.empty()) {
        if (auto* n0 = shards->aval[0].find("name"); n0 && n0->is_string()) {
            return n0->sval;
        }
    }
    return {};
}

// True if a pack/shard name refers to an abliterated variant (excluded from UI selector).
inline bool name_is_abliterated(std::string_view text) {
    const std::string low = to_lower_ascii(text);
    return low == "abl" ||
           low.find("abliterat") != std::string::npos ||
           low.find("_abl") != std::string::npos ||
           low.find("-abl") != std::string::npos;
}

inline bool is_abliterated_pack_dir(const fs::path& pdir) {
    if (pdir.empty()) return false;
    if (name_is_abliterated(wide_to_utf8(pdir.filename().wstring()))) return true;
    const std::string shard0 = read_pack_shard0_name(pdir);
    return !shard0.empty() && name_is_abliterated(shard0);
}

// ---- v1.1.0: Gyro-M single-file GGUF pack (embedded 51B Engram PLE Q8_0) ----
inline bool name_is_gyro_m(std::string_view name) {
    const std::string low = to_lower_ascii(name);
    return low.find("gyro_m") != std::string::npos || low.find("gyro-m") != std::string::npos ||
           low.find("gyrom") != std::string::npos;
}

struct GyroMPackInfo {
    bool is_gyro_m = false;
    bool name_match = false;
    bool has_v5 = false;        // native_experts.txt declares format v5
    bool has_hadamard = false;  // hadamard.txt present
};

inline GyroMPackInfo detect_gyro_m_pack(const fs::path& pdir) {
    GyroMPackInfo info;
    if (pdir.empty()) return info;
    std::error_code ec;
    info.name_match = name_is_gyro_m(wide_to_utf8(pdir.filename().wstring()));
    info.has_hadamard = fs::is_regular_file(pdir / L"hadamard.txt", ec);
    if (fs::is_regular_file(pdir / L"native_experts.txt", ec)) {
        std::ifstream ifs(pdir / L"native_experts.txt", std::ios::binary);
        if (ifs) {
            std::string body((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            const std::string low = to_lower_ascii(body);
            for (const char* k : {"v5", "version 5", "version=5", "version: 5", "version:5", "version5"}) {
                if (low.find(k) != std::string::npos) {
                    info.has_v5 = true;
                    break;
                }
            }
        }
    }
    info.is_gyro_m = info.name_match || (info.has_v5 && info.has_hadamard);
    return info;
}

enum class ModelPackKind { Unknown, UDIQ4XS, GSQRCOIQ3S, GyroMTQ20, Qwen4_35B, DeepSeek41_748B, Mistral5_Nano, MuseGlimmer_30B };

inline bool name_is_mistral5_nano(std::string_view text) {
    const std::string low = to_lower_ascii(text);
    return low.find("nemochonk") != std::string::npos ||
           low.find("mistral5") != std::string::npos ||
           low.find("mistral-5") != std::string::npos ||
           low.find("mistral_5") != std::string::npos ||
           low.find("m5-nano") != std::string::npos ||
           low.find("m5_nano") != std::string::npos ||
           low.find("architec-m5") != std::string::npos ||
           low.find("architec_m5") != std::string::npos ||
           low.find("architecture-m5") != std::string::npos;
}

inline bool name_is_muse_glimmer(std::string_view text) {
    const std::string low = to_lower_ascii(text);
    return low.find("muse-glimmer") != std::string::npos ||
           low.find("muse_glimmer") != std::string::npos ||
           low.find("architec-mg") != std::string::npos ||
           low.find("architec_mg") != std::string::npos ||
           low.find("architecture-mg") != std::string::npos;
}

inline bool is_mg_config_hint(const LauncherConfig& cfg) {
    const std::string proto = to_lower_ascii(cfg.protocol);
    if (proto == "muse_glimmer" || proto == "muse-glimmer" || proto == "mg" ||
        proto == "architec-mg" || proto == "architec_mg") {
        return true;
    }
    return name_is_muse_glimmer(cfg.exe) ||
           name_is_muse_glimmer(cfg.model_name) ||
           name_is_muse_glimmer(cfg.pack_dir) ||
           name_is_muse_glimmer(cfg.mg_model_gguf);
}

inline bool is_m5_config_hint(const LauncherConfig& cfg) {
    const std::string proto = to_lower_ascii(cfg.protocol);
    if (proto == "m5" || proto == "mistral5" || proto == "mistral-5" || proto == "mistral_5" ||
        proto == "nemochonk" || proto == "tekken-v15" || proto == "tekken_v15") {
        return true;
    }
    return name_is_mistral5_nano(cfg.exe) ||
           name_is_mistral5_nano(cfg.model_name) ||
           name_is_mistral5_nano(cfg.pack_dir) ||
           name_is_mistral5_nano(cfg.m5_model_gguf);
}

// Find a Mistral 5 Nano (NemoChonk) GGUF file in `dir`, excluding ControlVector/mmproj files.
inline fs::path find_m5_gguf_in_dir(const fs::path& dir) {
    if (dir.empty()) return {};
    std::error_code ec;
    auto is_m5_gguf_file = [&](const fs::path& p) -> bool {
        if (!fs::is_regular_file(p, ec)) return false;
        const std::string fn = to_lower_ascii(wide_to_utf8(p.filename().wstring()));
        if (fn.size() < 6 || fn.substr(fn.size() - 5) != ".gguf") return false;
        if (fn.find("control_vector") != std::string::npos || fn.find("cvec") != std::string::npos ||
            fn.find("selfcalib") != std::string::npos || fn.find("mmproj") != std::string::npos ||
            fn.find("direction") != std::string::npos) {
            return false;
        }
        return name_is_mistral5_nano(fn);
    };
    if (fs::is_regular_file(dir, ec)) {
        return is_m5_gguf_file(dir) ? dir.lexically_normal() : fs::path{};
    }
    if (!fs::is_directory(dir, ec)) return {};
    std::vector<fs::path> matches;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        if (is_m5_gguf_file(e.path())) matches.push_back(e.path().lexically_normal());
    }
    if (matches.empty()) return {};
    std::sort(matches.begin(), matches.end());
    // Prefer MXFP4 shard 1 if multiple shards exist
    for (const auto& m : matches) {
        const std::string fn = to_lower_ascii(wide_to_utf8(m.filename().wstring()));
        if (fn.find("mxfp4") != std::string::npos &&
            (fn.find("00001") != std::string::npos || fn.find("-of-") == std::string::npos)) {
            return m;
        }
    }
    return matches.front();
}

inline bool is_valid_m5_model_path(const fs::path& p) {
    return !find_m5_gguf_in_dir(p).empty();
}

/// Phase Q-GUI3: Decide whether compact UMA Muse Glimmer quantization (`GSQ-RCO-IQ3_XXS`, 9.24 GiB) should
/// take priority over `UD-Q4_K_XL` (14.7 GiB). True on UMA iGPU hosts with <= 36 GiB physical RAM (e.g. 258V 32 GB).
inline bool prefer_uma_compact_mg(bool is_igpu_uma, double phys_ram_gib) {
    return is_igpu_uma && (phys_ram_gib <= 0.0 || phys_ram_gib <= 36.0);
}

// Find a Meta Muse Glimmer 1.5 30B (ArcHitecture-MG) main GGUF file in `dir`, excluding mmproj/dflash/cvec files.
// Phase Q-GUI3:
//   - When `prefer_uma_compact == true` (UMA <= 36 GiB): GSQ-RCO-IQ3_XXS > GSQ-RCO-IQ2_S/IQ3_S > UD-Q4_K_XL.
//   - When `prefer_uma_compact == false` (dGPU >= 24 GiB): UD-Q4_K_XL > GSQ-RCO-IQ3_S/IQ3_XXS > first match.
inline fs::path find_mg_gguf_in_dir(const fs::path& dir, bool prefer_uma_compact = false) {
    if (dir.empty()) return {};
    std::error_code ec;
    auto is_mg_main_gguf = [&](const fs::path& p) -> bool {
        if (!fs::is_regular_file(p, ec)) return false;
        const std::string fn = to_lower_ascii(wide_to_utf8(p.filename().wstring()));
        if (fn.size() < 6 || fn.substr(fn.size() - 5) != ".gguf") return false;
        if (fn.find("mmproj") != std::string::npos || fn.find("dflash") != std::string::npos ||
            fn.find("control_vector") != std::string::npos || fn.find("cvec") != std::string::npos ||
            fn.find("selfcalib") != std::string::npos || fn.find("direction") != std::string::npos ||
            fn.find("refusal") != std::string::npos || fn.find("strict_guard") != std::string::npos ||
            fn.find("creative") != std::string::npos) {
            return false;
        }
        return name_is_muse_glimmer(fn);
    };
    if (fs::is_regular_file(dir, ec)) {
        return is_mg_main_gguf(dir) ? dir.lexically_normal() : fs::path{};
    }
    if (!fs::is_directory(dir, ec)) return {};
    std::vector<fs::path> matches;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        if (is_mg_main_gguf(e.path())) matches.push_back(e.path().lexically_normal());
    }
    if (matches.empty()) return {};
    std::sort(matches.begin(), matches.end());
    auto find_any = [&](std::initializer_list<const char*> keys) -> fs::path {
        for (const auto& m : matches) {
            const std::string fn = to_lower_ascii(wide_to_utf8(m.filename().wstring()));
            for (const char* k : keys) {
                if (fn.find(k) != std::string::npos) return m;
            }
        }
        return {};
    };
    if (prefer_uma_compact) {
        if (auto hit = find_any({"gsq-rco-iq3_xxs", "gsq_rco_iq3_xxs", "iq3_xxs", "iq3-xxs"}); !hit.empty()) return hit;
        if (auto hit = find_any({"gsq-rco-iq2_s", "gsq_rco_iq2_s", "iq2_s", "iq2-s",
                                 "gsq-rco-iq3_s", "gsq_rco_iq3_s", "iq3_s", "iq3-s"}); !hit.empty()) return hit;
        if (auto hit = find_any({"ud-q4_k_xl", "ud_q4_k_xl"}); !hit.empty()) return hit;
    } else {
        if (auto hit = find_any({"ud-q4_k_xl", "ud_q4_k_xl"}); !hit.empty()) return hit;
        if (auto hit = find_any({"gsq-rco-iq3_s", "gsq_rco_iq3_s", "iq3_s", "iq3-s",
                                 "gsq-rco-iq3_xxs", "gsq_rco_iq3_xxs", "iq3_xxs", "iq3-xxs"}); !hit.empty()) return hit;
    }
    return matches.front();
}

inline fs::path find_mg_companion_gguf_in_dir(const fs::path& dir, std::string_view prefix_low) {
    if (dir.empty() || prefix_low.empty()) return {};
    std::error_code ec;
    const fs::path base = fs::is_regular_file(dir, ec) ? dir.parent_path() : dir;
    if (!fs::is_directory(base, ec)) return {};
    std::vector<fs::path> matches;
    for (const auto& e : fs::directory_iterator(base, ec)) {
        if (!fs::is_regular_file(e.path(), ec)) continue;
        const std::string fn = to_lower_ascii(wide_to_utf8(e.path().filename().wstring()));
        if (fn.size() < 6 || fn.substr(fn.size() - 5) != ".gguf") continue;
        if (fn.rfind(prefix_low, 0) == 0 || fn.find(prefix_low) != std::string::npos) {
            matches.push_back(e.path().lexically_normal());
        }
    }
    if (matches.empty()) return {};
    std::sort(matches.begin(), matches.end());
    return matches.front();
}

inline bool is_valid_mg_model_path(const fs::path& p) {
    return !find_mg_gguf_in_dir(p).empty();
}

struct MgDefaultAssetPaths {
    fs::path model_dir = L"X:\\models\\muse-glimmer-1.5";
};

inline fs::path resolve_mg_default_model_dir(const MgDefaultAssetPaths& defs = MgDefaultAssetPaths{}) {
    if (!defs.model_dir.empty() && is_valid_mg_model_path(defs.model_dir)) {
        return defs.model_dir.lexically_normal();
    }
    return {};
}

// Validate a lightweight M5 expert activation frequency JSON (< 4 MiB, contains "layers").
inline bool inspect_m5_expert_profile_json(const fs::path& path) {
    if (path.empty()) return false;
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) return false;
    const std::string ext = to_lower_ascii(wide_to_utf8(path.extension().wstring()));
    if (ext != ".json") return false;
    const uintmax_t sz = fs::file_size(path, ec);
    if (ec || sz < 16u || sz > 4ull * 1024ull * 1024ull) return false;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    std::string body((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    return body.find("\"layers\"") != std::string::npos;
}

struct M5ExpertProfileResolution {
    fs::path path;
    bool is_personal = false;
};

// 2-tier M5 expert profile lookup: Personal overrides Factory (assets/m5-expert-profile-factory.json).
inline M5ExpertProfileResolution resolve_m5_expert_profile(const LauncherConfig& cfg,
                                                           const fs::path& model_dir,
                                                           const fs::path& root) {
    M5ExpertProfileResolution res;
    auto try_path = [&](const fs::path& p, bool personal) -> bool {
        if (inspect_m5_expert_profile_json(p)) {
            res.path = p.lexically_normal();
            res.is_personal = personal;
            return true;
        }
        return false;
    };
    fs::path base = root;
    if (!cfg.cwd.empty()) {
        fs::path b(utf8_to_wide(cfg.cwd));
        base = b.is_absolute() ? b : (root / b).lexically_normal();
    }
    if (!cfg.expert_profile.empty()) {
        fs::path ep(utf8_to_wide(cfg.expert_profile));
        if (!ep.is_absolute()) ep = (base / ep).lexically_normal();
        const std::string fn = to_lower_ascii(wide_to_utf8(ep.filename().wstring()));
        const bool is_fac = (fn == "m5-expert-profile-factory.json");
        if (try_path(ep, !is_fac)) return res;
    }
    if (!model_dir.empty() && try_path(model_dir / L"m5_expert_profile.json", true)) return res;
    if (!root.empty() && try_path(root / L"data" / L"m5_expert_profile_personal.json", true)) return res;
    if (!base.empty() && try_path(base / L"data" / L"m5_expert_profile_personal.json", true)) return res;
    if (!root.empty() && try_path(root / L"assets" / L"m5-expert-profile-factory.json", false)) return res;
    if (!base.empty() && try_path(base / L"assets" / L"m5-expert-profile-factory.json", false)) return res;
    return res;
}

struct M5PackCacheDecision {
    bool use_pack_cache = false;
    bool existing_cache = false;
    fs::path cache_path;
    std::string reason_ja;
};

// Pure safety policy for M5 `--pack-cache`:
//   - Existing cache -> always reuse (0 GiB extra disk, ~15-16 s boot).
//   - New cache (~46 GiB) -> require non-SATA/USB SSD and >= 110 GiB free (leaves >= 60+ GiB headroom).
//   - Insufficient space / SATA / USB / disabled -> direct-load fallback (no --pack-cache).
inline M5PackCacheDecision evaluate_m5_pack_cache_policy(const fs::path& model_dir,
                                                         bool disabled_by_user,
                                                         bool cache_file_exists,
                                                         bool drive_valid,
                                                         bool is_sata_or_usb,
                                                         double free_gib) {
    M5PackCacheDecision d;
    if (!model_dir.empty()) {
        d.cache_path = (model_dir / L"m5_v3_fastload.pack").lexically_normal();
    }
    if (disabled_by_user) {
        d.reason_ja = "ユーザー設定により高速パックキャッシュ無効（ダイレクトロード）";
        return d;
    }
    if (d.cache_path.empty()) {
        d.reason_ja = "モデルディレクトリ未解決のためダイレクトロード";
        return d;
    }
    if (cache_file_exists) {
        d.use_pack_cache = true;
        d.existing_cache = true;
        d.reason_ja = "既存高速パックキャッシュを検出（約15〜16秒起動）";
        return d;
    }
    if (!drive_valid) {
        d.reason_ja = "空き容量を確認できないためダイレクトロードへフォールバック";
        return d;
    }
    if (is_sata_or_usb) {
        d.reason_ja = "非NVMe/SSD接続のため高速パック新規生成を抑止（ダイレクトロード）";
        return d;
    }
    constexpr double kMinFreeForM5PackCreateGib = 110.0;  // ~46 GiB pack + >= 64 GiB headroom
    if (free_gib < kMinFreeForM5PackCreateGib) {
        char buf[192];
        std::snprintf(buf, sizeof(buf),
                      "空き容量不足 (%.1f GiB < 110.0 GiB 推奨) のためダイレクトロードへフォールバック", free_gib);
        d.reason_ja = buf;
        return d;
    }
    d.use_pack_cache = true;
    d.existing_cache = false;
    d.reason_ja = "初回高速パックキャッシュ生成予定（約150秒・2回目以降約15〜16秒起動）";
    return d;
}

inline bool name_is_qwen4_35b(std::string_view text) {
    const std::string low = to_lower_ascii(text);
    return low.find("qwen4") != std::string::npos ||
           low.find("q4_35b") != std::string::npos ||
           low.find("q4-35b") != std::string::npos ||
           low.find("ud-q4_k_xl") != std::string::npos ||
           low.find("ud_q4_k_xl") != std::string::npos ||
           low.find("ud-q4-k-xl") != std::string::npos;
}

inline bool name_is_deepseek41_748b(std::string_view text) {
    const std::string low = to_lower_ascii(text);
    return low.find("deepseek41") != std::string::npos ||
           low.find("deepseek-v4.1") != std::string::npos ||
           low.find("deepseek_v4.1") != std::string::npos ||
           low.find("deepseek-v4") != std::string::npos ||
           low.find("architec-ds4") != std::string::npos ||
           low.find("architec_ds4") != std::string::npos ||
           low.find("architecture-ds4") != std::string::npos ||
           low.find("architec-x") != std::string::npos ||
           low.find("architec_x") != std::string::npos ||
           low.find("architecture-x") != std::string::npos;
}

// Detect DeepSeek-V4.1-Flash-1214 (ArcHitecture-X) from pack metadata files (pack_manifest.json / model_config.json / experts.bin.src.json).
inline bool pack_dir_is_deepseek41_manifest(const fs::path& pdir) {
    if (pdir.empty()) return false;
    std::error_code ec;
    auto check_file = [&](const fs::path& f) -> bool {
        if (!fs::is_regular_file(f, ec)) return false;
        std::ifstream ifs(f, std::ios::binary);
        if (!ifs) return false;
        // Read up to 64 KiB (manifest/config headers are small)
        std::string head(65536, '\0');
        ifs.read(head.data(), static_cast<std::streamsize>(head.size()));
        head.resize(static_cast<size_t>(ifs.gcount()));
        const std::string low = to_lower_ascii(head);
        return low.find("deepseek41") != std::string::npos ||
               low.find("architec-ds4") != std::string::npos ||
               low.find("deepseek-v4.1") != std::string::npos;
    };
    if (check_file(pdir / L"pack_manifest.json")) return true;
    if (check_file(pdir / L"model_config.json")) return true;
    if (check_file(pdir / L"experts.bin.src.json")) return true;
    return false;
}

inline bool is_deepseek41_config_hint(const LauncherConfig& cfg) {
    if (name_is_deepseek41_748b(cfg.protocol) ||
        name_is_deepseek41_748b(cfg.exe) ||
        name_is_deepseek41_748b(cfg.model_name) ||
        name_is_deepseek41_748b(cfg.pack_dir)) {
        return true;
    }
    if (!cfg.pack_dir.empty()) {
        fs::path pdir(utf8_to_wide(cfg.pack_dir));
        if (pack_dir_is_deepseek41_manifest(pdir)) return true;
    }
    return false;
}

struct ModelPackInfo {
    fs::path path;
    std::string folder_name;
    ModelPackKind kind = ModelPackKind::Unknown;
    bool is_abliterated = false;
    bool is_canonical_dir = false;
    std::string display_name;
    std::string canonical_dir_name;
};

// Classify a model pack and separate its UI display name ("Quant (Author)") from its physical directory.
inline ModelPackInfo classify_model_pack(const fs::path& pdir, std::string_view native_gguf_hint = "") {
    ModelPackInfo info;
    info.path = pdir;
    info.folder_name = wide_to_utf8(pdir.filename().wstring());
    const std::string low_folder = to_lower_ascii(info.folder_name);
    const std::string shard0 = read_pack_shard0_name(pdir);
    const std::string native_fname =
        native_gguf_hint.empty()
            ? std::string{}
            : wide_to_utf8(fs::path(utf8_to_wide(native_gguf_hint)).filename().wstring());
    const std::string combined =
        low_folder + " " + to_lower_ascii(wide_to_utf8(pdir.wstring())) + " " +
        to_lower_ascii(native_fname) + " " + to_lower_ascii(shard0);

    info.is_abliterated = name_is_abliterated(combined);
    auto has = [&](const char* s) { return combined.find(s) != std::string::npos; };

    if (is_valid_m5_model_path(pdir) || name_is_mistral5_nano(combined)) {
        info.kind = ModelPackKind::Mistral5_Nano;
        info.canonical_dir_name = "nemochonk_mxfp4";
        info.is_canonical_dir = (low_folder == "nemochonk_mxfp4" || low_folder == "nemochonk");
        info.display_name = "Mistral 5 Nano Preview [ArcHitecture-M5]";
        return info;
    }
    if (is_valid_mg_model_path(pdir) || name_is_muse_glimmer(combined)) {
        info.kind = ModelPackKind::MuseGlimmer_30B;
        info.canonical_dir_name = "muse-glimmer-1.5";
        info.is_canonical_dir = (low_folder == "muse-glimmer-1.5" || low_folder == "muse_glimmer_15");
        info.display_name = "Muse Glimmer 1.5 30B Dense [ArcHitecture-MG]";
        return info;
    }
    if (pack_dir_is_deepseek41_manifest(pdir) || name_is_deepseek41_748b(combined)) {
        info.kind = ModelPackKind::DeepSeek41_748B;
        info.canonical_dir_name = "architec_x_deepseek41";
        info.is_canonical_dir = (low_folder == "pack" || low_folder == "architec_x_deepseek41");
        info.display_name = "DeepSeek-V4.1-Flash-1214 [ArcHitecture-X]";
        return info;
    }

    if (name_is_gyro_m(combined) || detect_gyro_m_pack(pdir).is_gyro_m) {
        info.kind = ModelPackKind::GyroMTQ20;
        info.canonical_dir_name = "gyro_m_tq2_0";
        info.is_canonical_dir = (low_folder == "gyro_m_tq2_0" || low_folder == "gyro_m");
        info.display_name = "Gyro-M-TQ2_0（agentionai）";
        return info;
    }
    if (name_is_qwen4_35b(combined)) {
        info.kind = ModelPackKind::Qwen4_35B;
        if (has("ud-iq4_xs") || has("ud_iq4_xs") || has("ud-iq4-xs") || has("iq4_xs") || has("iq4-xs")) {
            info.canonical_dir_name = "qwen4_35b_a3b_ud_iq4_xs";
            info.is_canonical_dir = (low_folder == "qwen4_35b_a3b_ud_iq4_xs");
            info.display_name = "Qwen4-35B-A3B UD-IQ4_XS（unsloth）";
        } else {
            info.canonical_dir_name = "qwen4_35b_a3b_ud_q4_k_xl";
            info.is_canonical_dir = (low_folder == "qwen4_35b_a3b_ud_q4_k_xl" || low_folder == "ud_q4_k_xl");
            info.display_name = "Qwen4-35B-A3B UD-Q4_K_XL（unsloth）";
        }
        return info;
    }
    if (has("ud-iq4_xs") || has("ud_iq4_xs") || has("ud-iq4-xs") || has("iq4_xs") || has("iq4-xs")) {
        info.kind = ModelPackKind::UDIQ4XS;
        info.canonical_dir_name = "ud_iq4_xs";
        info.is_canonical_dir = (low_folder == "ud_iq4_xs");
        info.display_name = "UD-IQ4_XS（unsloth）";
        return info;
    }
    const bool is_xxs = (has("iq3_xxs") || has("iq3-xxs"));
    if (!is_xxs && (has("gsq_rco_iq3_s") || has("gsq-rco-iq3_s") || has("gsq-rco-iq3-s") ||
                    has("iq3_s") || has("iq3-s"))) {
        info.kind = ModelPackKind::GSQRCOIQ3S;
        info.canonical_dir_name = "gsq_rco_iq3_s";
        info.is_canonical_dir = (low_folder == "gsq_rco_iq3_s");
        info.display_name = "GSQ-RCO-IQ3_S（ISTA-DASLab）";
        return info;
    }
    info.kind = ModelPackKind::Unknown;
    info.display_name = info.folder_name.empty() ? wide_to_utf8(pdir.wstring()) : info.folder_name;
    return info;
}

inline std::string format_pack_display_label(const fs::path& pdir, std::string_view native_gguf_hint = "") {
    return classify_model_pack(pdir, native_gguf_hint).display_name;
}

// Build UI combo-box labels: pure "Quant (Author)" when unique, appending "[folder]" only when duplicates exist.
inline std::vector<std::string> build_pack_combo_labels(const std::vector<fs::path>& packs) {
    std::vector<ModelPackInfo> infos;
    infos.reserve(packs.size());
    std::map<std::string, int> counts;
    for (const auto& p : packs) {
        ModelPackInfo mi = classify_model_pack(p);
        ++counts[mi.display_name];
        infos.push_back(std::move(mi));
    }
    std::vector<std::string> labels;
    labels.reserve(infos.size());
    for (const auto& mi : infos) {
        if (counts[mi.display_name] > 1 && !mi.folder_name.empty()) {
            labels.push_back(mi.display_name + " [" + mi.folder_name + "]");
        } else {
            labels.push_back(mi.display_name);
        }
    }
    return labels;
}

// Default external directory candidates for ArcHitecture-M5 (Mistral 5 Nano Preview MXFP4)
// when no M5 pack is installed under <AppRoot>\models.
struct M5DefaultAssetPaths {
    fs::path model_dir = fs::path(L"X:\\models\\nemochonk");
};

inline fs::path resolve_m5_default_model_dir(const M5DefaultAssetPaths& defs = M5DefaultAssetPaths{}) {
    if (!defs.model_dir.empty() && is_valid_m5_model_path(defs.model_dir)) {
        return defs.model_dir.lexically_normal();
    }
    return {};
}

// Discover valid sibling model packs around configured models_root (default: <AppRoot>/models),
// current pack path, and legacy root/data/packs. Excludes abliterated variants by default for UI selection.
inline std::vector<fs::path> discover_model_packs(const LauncherConfig& cfg,
                                                  const fs::path& root,
                                                  const fs::path& models_root = {},
                                                  bool include_abliterated = false,
                                                  const M5DefaultAssetPaths& m5_defs = M5DefaultAssetPaths{},
                                                  bool include_external_defaults = false,
                                                  const MgDefaultAssetPaths& mg_defs = MgDefaultAssetPaths{}) {
    std::vector<fs::path> dirs_to_scan;
    const fs::path mroot = models_root.empty() ? (root / L"models") : models_root;
    dirs_to_scan.push_back(mroot);
    dirs_to_scan.push_back(mroot / L"packs");
    dirs_to_scan.push_back(root / L"models");
    dirs_to_scan.push_back(root / L"models" / L"packs");
    if (!cfg.pack_dir.empty()) {
        fs::path cur(utf8_to_wide(cfg.pack_dir));
        if (!cur.is_absolute()) {
            fs::path base = cfg.cwd.empty() ? root : fs::path(utf8_to_wide(cfg.cwd));
            if (!base.is_absolute()) base = root / base;
            cur = (base / cur).lexically_normal();
        }
        if (cur.has_parent_path()) dirs_to_scan.push_back(cur.parent_path());
    }
    if (!cfg.m5_model_gguf.empty()) {
        fs::path mp(utf8_to_wide(cfg.m5_model_gguf));
        if (!mp.is_absolute()) {
            fs::path base = cfg.cwd.empty() ? root : fs::path(utf8_to_wide(cfg.cwd));
            if (!base.is_absolute()) base = root / base;
            mp = (base / mp).lexically_normal();
        }
        if (mp.has_parent_path()) dirs_to_scan.push_back(mp.parent_path());
    }
    if (!cfg.mg_model_gguf.empty()) {
        fs::path mgp(utf8_to_wide(cfg.mg_model_gguf));
        if (!mgp.is_absolute()) {
            fs::path base = cfg.cwd.empty() ? root : fs::path(utf8_to_wide(cfg.cwd));
            if (!base.is_absolute()) base = root / base;
            mgp = (base / mgp).lexically_normal();
        }
        if (mgp.has_parent_path()) dirs_to_scan.push_back(mgp.parent_path());
    }
    dirs_to_scan.push_back(root / L"data" / L"packs");
    dirs_to_scan.push_back(root / L"data" / L"models");
    if (include_external_defaults && !m5_defs.model_dir.empty()) {
        dirs_to_scan.push_back(m5_defs.model_dir);
    }
    if (include_external_defaults && !mg_defs.model_dir.empty()) {
        dirs_to_scan.push_back(mg_defs.model_dir);
    }

    std::vector<fs::path> out;
    std::error_code ec;
    auto push_unique = [&](const fs::path& p) {
        fs::path norm = p.lexically_normal();
        if (!include_abliterated && is_abliterated_pack_dir(norm)) return;
        for (const auto& ex : out) {
            if (_wcsicmp(ex.wstring().c_str(), norm.wstring().c_str()) == 0) return;
        }
        out.push_back(norm);
    };

    for (const auto& parent : dirs_to_scan) {
        if (!fs::is_directory(parent, ec)) continue;
        if (is_valid_model_pack_dir(parent) || is_valid_m5_model_path(parent) || is_valid_mg_model_path(parent)) {
            push_unique(parent);
        }
        for (const auto& entry : fs::directory_iterator(parent, ec)) {
            if (entry.is_directory(ec) &&
                (is_valid_model_pack_dir(entry.path()) || is_valid_m5_model_path(entry.path()) ||
                 is_valid_mg_model_path(entry.path()))) {
                push_unique(entry.path());
            }
        }
    }
    std::sort(out.begin(), out.end(), [](const fs::path& a, const fs::path& b) {
        const ModelPackInfo ia = classify_model_pack(a);
        const ModelPackInfo ib = classify_model_pack(b);
        auto kind_rank = [](ModelPackKind k) -> int {
            switch (k) {
                case ModelPackKind::UDIQ4XS: return 0;
                case ModelPackKind::GSQRCOIQ3S: return 1;
                case ModelPackKind::GyroMTQ20: return 2;
                case ModelPackKind::Qwen4_35B: return 3;
                case ModelPackKind::DeepSeek41_748B: return 4;
                case ModelPackKind::Mistral5_Nano: return 5;
                case ModelPackKind::MuseGlimmer_30B: return 6;
                default: return 7;
            }
        };
        const int ka = kind_rank(ia.kind), kb = kind_rank(ib.kind);
        if (ka != kb) return ka < kb;
        if (ia.is_canonical_dir != ib.is_canonical_dir) return ia.is_canonical_dir;
        const std::string la = to_lower_ascii(ia.folder_name);
        const std::string lb = to_lower_ascii(ib.folder_name);
        if (ia.kind == ModelPackKind::GyroMTQ20 && la != lb) {
            if (la == "gyro_m_tq2_0") return true;
            if (lb == "gyro_m_tq2_0") return false;
        }
        if (ia.kind == ModelPackKind::Qwen4_35B && ia.canonical_dir_name != ib.canonical_dir_name) {
            if (ia.canonical_dir_name == "qwen4_35b_a3b_ud_q4_k_xl") return true;
            if (ib.canonical_dir_name == "qwen4_35b_a3b_ud_q4_k_xl") return false;
        }
        return la < lb;
    });
    return out;
}

// Search candidate models roots (up to depth 2) for a GGUF shard filename recorded in experts.bin.src.json.
inline fs::path find_shard_gguf(const std::string& shard_name,
                                const fs::path& pack_dir,
                                const LauncherConfig& cfg,
                                const fs::path& root,
                                const fs::path& models_root = {}) {
    if (shard_name.empty()) return {};
    const std::wstring wname = utf8_to_wide(shard_name);
    std::vector<fs::path> search_roots;
    if (!models_root.empty()) {
        search_roots.push_back(models_root);
        if (models_root.has_parent_path()) search_roots.push_back(models_root.parent_path() / L"models");
    }
    search_roots.push_back(root / L"models");
    if (!cfg.native_gguf.empty()) {
        fs::path np(utf8_to_wide(cfg.native_gguf));
        if (np.has_parent_path()) {
            search_roots.push_back(np.parent_path());
            if (np.parent_path().has_parent_path()) search_roots.push_back(np.parent_path().parent_path());
        }
    }
    if (pack_dir.has_parent_path()) {
        search_roots.push_back(pack_dir.parent_path());
        if (pack_dir.parent_path().has_parent_path()) {
            search_roots.push_back(pack_dir.parent_path().parent_path());
            search_roots.push_back(pack_dir.parent_path().parent_path() / L"models");
        }
    }
    search_roots.push_back(root / L"data" / L"models");

    std::error_code ec;
    for (const auto& sr : search_roots) {
        if (!fs::is_directory(sr, ec)) continue;
        fs::path direct = sr / wname;
        if (fs::is_regular_file(direct, ec)) return direct.lexically_normal();
        for (const auto& sub : fs::directory_iterator(sr, ec)) {
            if (!sub.is_directory(ec)) continue;
            fs::path cand = sub.path() / wname;
            if (fs::is_regular_file(cand, ec)) return cand.lexically_normal();
        }
    }
    return {};
}

// Expected Control Vector geometry per recognized model family.
struct ModelCvecExpectation {
    uint64_t expected_dim = 0;  // 0 = unknown model (skip dimension match)
    int n_layers = 0;           // 0 = unknown model (skip layer upper bound)
    int default_start = 4;
    int default_end = 44;
};

inline ModelCvecExpectation expected_cvec_for_pack(ModelPackKind kind) {
    switch (kind) {
        case ModelPackKind::MuseGlimmer_30B:
            return {6656, 52, 8, 46};
        case ModelPackKind::Mistral5_Nano:
            return {3072, 40, 1, 39};
        case ModelPackKind::DeepSeek41_748B:
            return {5120, 40, 4, 36};
        case ModelPackKind::Qwen4_35B:
            return {2048, 40, 4, 36};
        case ModelPackKind::UDIQ4XS:
        case ModelPackKind::GSQRCOIQ3S:
        case ModelPackKind::GyroMTQ20:
            return {2560, 48, 4, 44};
        default:
            return {0, 0, 4, 44};
    }
}

// Lightweight GGUF v2/v3 header reader to extract actual trunk block count (`block_count - nextn_predict_layers`).
// Returns 0 if the file cannot be read or does not expose `<arch>.block_count`.
inline int inspect_model_gguf_trunk_layers(const fs::path& path) {
    if (path.empty()) return 0;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return 0;
    auto rd_bytes = [&](void* dst, size_t n) -> bool {
        return static_cast<bool>(ifs.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n)));
    };
    auto rd_u32 = [&](uint32_t& out) -> bool {
        uint8_t b[4];
        if (!rd_bytes(b, 4)) return false;
        out = static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8) |
              (static_cast<uint32_t>(b[2]) << 16) | (static_cast<uint32_t>(b[3]) << 24);
        return true;
    };
    auto rd_u64 = [&](uint64_t& out) -> bool {
        uint8_t b[8];
        if (!rd_bytes(b, 8)) return false;
        out = 0;
        for (int i = 0; i < 8; ++i) out |= (static_cast<uint64_t>(b[i]) << (i * 8));
        return true;
    };
    auto rd_str = [&](std::string& out) -> bool {
        uint64_t len = 0;
        if (!rd_u64(len) || len > (64ull * 1024ull * 1024ull)) return false;
        out.resize(static_cast<size_t>(len));
        return len == 0 || rd_bytes(out.data(), static_cast<size_t>(len));
    };
    auto skip_bytes = [&](uint64_t n) -> bool {
        if (n == 0) return true;
        ifs.seekg(static_cast<std::streamoff>(n), std::ios::cur);
        return static_cast<bool>(ifs);
    };
    auto skip_val = [&](auto&& self, uint32_t vtype, int depth) -> bool {
        if (depth > 4) return false;
        switch (vtype) {
            case 0: case 1: case 7: return skip_bytes(1);
            case 2: case 3: return skip_bytes(2);
            case 4: case 5: case 6: return skip_bytes(4);
            case 10: case 11: case 12: return skip_bytes(8);
            case 8: {
                uint64_t len = 0;
                return rd_u64(len) && len <= (64ull * 1024ull * 1024ull) && skip_bytes(len);
            }
            case 9: {
                uint32_t et = 0;
                uint64_t cnt = 0;
                if (!rd_u32(et) || !rd_u64(cnt) || cnt > 2000000ull) return false;
                if (et == 0 || et == 1 || et == 7) return skip_bytes(cnt);
                if (et == 2 || et == 3) return skip_bytes(cnt * 2ull);
                if (et == 4 || et == 5 || et == 6) return skip_bytes(cnt * 4ull);
                if (et == 10 || et == 11 || et == 12) return skip_bytes(cnt * 8ull);
                for (uint64_t i = 0; i < cnt; ++i) {
                    if (!self(self, et, depth + 1)) return false;
                }
                return true;
            }
            default: return false;
        }
    };
    char magic[4] = {};
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd_bytes(magic, 4) || std::string_view(magic, 4) != "GGUF") return 0;
    if (!rd_u32(version) || (version != 2 && version != 3)) return 0;
    if (!rd_u64(n_tensors) || !rd_u64(n_kv) || n_kv > 65536ull) return 0;

    std::string arch;
    uint32_t block_count = 0;
    uint32_t nextn = 0;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vt = 0;
        if (!rd_str(key) || !rd_u32(vt)) return 0;
        if (key == "general.architecture" && vt == 8) {
            if (!rd_str(arch)) return 0;
        } else if ((key.size() > 12 && key.compare(key.size() - 12, 12, ".block_count") == 0) &&
                   (vt == 4 || vt == 5 || vt == 10 || vt == 11)) {
            if (vt == 4 || vt == 5) {
                uint32_t v = 0;
                if (!rd_u32(v)) return 0;
                block_count = v;
            } else {
                uint64_t v = 0;
                if (!rd_u64(v)) return 0;
                if (v <= 10000ull) block_count = static_cast<uint32_t>(v);
            }
        } else if ((key.size() > 21 && key.compare(key.size() - 21, 21, ".nextn_predict_layers") == 0) &&
                   (vt == 4 || vt == 5 || vt == 10 || vt == 11)) {
            if (vt == 4 || vt == 5) {
                uint32_t v = 0;
                if (!rd_u32(v)) return 0;
                nextn = v;
            } else {
                uint64_t v = 0;
                if (!rd_u64(v)) return 0;
                if (v <= 10000ull) nextn = static_cast<uint32_t>(v);
            }
        } else {
            if (!skip_val(skip_val, vt, 0)) return 0;
        }
    }
    if (block_count == 0) return 0;
    const uint32_t trunk = (nextn > 0 && block_count > nextn) ? (block_count - nextn) : block_count;
    return (trunk > 0 && trunk <= 10000u) ? static_cast<int>(trunk) : 0;
}

struct CvecGgufInspectResult {
    bool ok = false;
    std::string error;
    std::string architecture;
    int n_directions = 0;
    int min_layer = -1;
    int max_layer = -1;
    uint64_t dim = 0;
    bool has_recommended_scale = false;
    double recommended_scale = 1.0;
    int meta_layer_start = -1;
    int meta_layer_end = -1;
    std::string preset;
    std::string method;
    // Rank-2..6 (dual-mode / multi-axis subspace) extension. Rank-1 files keep the defaults below.
    int n_directions2 = 0;
    int n_directions3 = 0;
    int n_directions4 = 0;
    int n_directions5 = 0;
    int n_directions6 = 0;
    int rank = 1;
    int meta_rank = 1;
    bool has_recommended_scale2 = false;
    double recommended_scale2 = 0.0;
    bool has_scale2_ratio = false;
    double scale2_ratio = 1.0;
    bool has_scale3_ratio = false;
    double scale3_ratio = 1.0;
    bool has_scale4_ratio = false;
    double scale4_ratio = 1.0;
    bool has_scale5_ratio = false;
    double scale5_ratio = 1.0;
    bool has_scale6_ratio = false;
    double scale6_ratio = 1.0;
    std::string basis_type;
    std::string apply_target;
    std::string mode;
};

// Lightweight, zero-dependency GGUF v2/v3 header validator for Control Vector files.
// Verifies magic, general.architecture (when present), strict decimal direction.<l> and
// direction2.<l> names, strict 1D tensor shape [dim], and optional self-calibration metadata
// (controlvector.recommended_scale, layer_start/end, preset, method, rank, recommended_scale2,
// scale2_ratio, basis_type) before launching the engine.
inline CvecGgufInspectResult inspect_cvec_gguf_header(const fs::path& path) {
    CvecGgufInspectResult res;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        res.error = "Control Vector ファイルを開けません: " + wide_to_utf8(path.wstring());
        return res;
    }
    auto rd_bytes = [&](void* dst, size_t n) -> bool {
        return static_cast<bool>(ifs.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n)));
    };
    auto rd_u32 = [&](uint32_t& out) -> bool {
        uint8_t b[4];
        if (!rd_bytes(b, 4)) return false;
        out = static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8) |
              (static_cast<uint32_t>(b[2]) << 16) | (static_cast<uint32_t>(b[3]) << 24);
        return true;
    };
    auto rd_u64 = [&](uint64_t& out) -> bool {
        uint8_t b[8];
        if (!rd_bytes(b, 8)) return false;
        out = 0;
        for (int i = 0; i < 8; ++i) out |= (static_cast<uint64_t>(b[i]) << (i * 8));
        return true;
    };
    auto rd_f32 = [&](double& out) -> bool {
        uint32_t bits = 0;
        if (!rd_u32(bits)) return false;
        float fv = 0.0f;
        std::memcpy(&fv, &bits, sizeof(fv));
        out = static_cast<double>(fv);
        return true;
    };
    auto rd_f64 = [&](double& out) -> bool {
        uint64_t bits = 0;
        if (!rd_u64(bits)) return false;
        double dv = 0.0;
        std::memcpy(&dv, &bits, sizeof(dv));
        out = dv;
        return true;
    };
    auto rd_int_meta = [&](uint32_t vtype, int& out) -> bool {
        if (vtype == 4) {
            uint32_t v = 0;
            if (!rd_u32(v)) return false;
            if (v > 10000u) return true;
            out = static_cast<int>(v);
            return true;
        }
        if (vtype == 5) {
            uint32_t u = 0;
            if (!rd_u32(u)) return false;
            int32_t v = static_cast<int32_t>(u);
            if (v >= 0 && v <= 10000) out = static_cast<int>(v);
            return true;
        }
        if (vtype == 10) {
            uint64_t v = 0;
            if (!rd_u64(v)) return false;
            if (v <= 10000ull) out = static_cast<int>(v);
            return true;
        }
        if (vtype == 11) {
            uint64_t u = 0;
            if (!rd_u64(u)) return false;
            int64_t v = static_cast<int64_t>(u);
            if (v >= 0 && v <= 10000) out = static_cast<int>(v);
            return true;
        }
        return false;
    };
    auto rd_str = [&](std::string& out) -> bool {
        uint64_t len = 0;
        if (!rd_u64(len) || len > (64ull * 1024ull * 1024ull)) return false;
        out.resize(static_cast<size_t>(len));
        return len == 0 || rd_bytes(out.data(), static_cast<size_t>(len));
    };
    auto skip_bytes = [&](uint64_t n) -> bool {
        if (n == 0) return true;
        ifs.seekg(static_cast<std::streamoff>(n), std::ios::cur);
        return static_cast<bool>(ifs);
    };
    auto skip_val = [&](auto&& self, uint32_t vtype, int depth) -> bool {
        if (depth > 4) return false;
        switch (vtype) {
            case 0: case 1: case 7: return skip_bytes(1);
            case 2: case 3: return skip_bytes(2);
            case 4: case 5: case 6: return skip_bytes(4);
            case 10: case 11: case 12: return skip_bytes(8);
            case 8: {
                uint64_t len = 0;
                return rd_u64(len) && len <= (64ull * 1024ull * 1024ull) && skip_bytes(len);
            }
            case 9: {
                uint32_t et = 0;
                uint64_t cnt = 0;
                if (!rd_u32(et) || !rd_u64(cnt) || cnt > 1000000ull) return false;
                for (uint64_t i = 0; i < cnt; ++i) {
                    if (!self(self, et, depth + 1)) return false;
                }
                return true;
            }
            default: return false;
        }
    };

    char magic[4] = {};
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd_bytes(magic, 4) || std::string_view(magic, 4) != "GGUF") {
        res.error = "Control Vector ファイルが有効な GGUF 形式ではありません";
        return res;
    }
    if (!rd_u32(version) || (version != 2 && version != 3)) {
        res.error = "未対応の GGUF バージョンです (v" + std::to_string(version) + ")";
        return res;
    }
    if (!rd_u64(n_tensors) || !rd_u64(n_kv) || n_tensors > 16384ull || n_kv > 16384ull) {
        res.error = "Control Vector GGUF ヘッダのカウント値が不正です";
        return res;
    }

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!rd_str(key) || !rd_u32(vtype)) {
            res.error = "Control Vector GGUF のメタデータ読取に失敗しました";
            return res;
        }
        if (key == "general.architecture" && vtype == 8) {
            if (!rd_str(res.architecture)) {
                res.error = "general.architecture の読取に失敗しました";
                return res;
            }
        } else if ((key == "controlvector.recommended_scale" || key == "cvec.recommended_scale") && (vtype == 6 || vtype == 12)) {
            double sc = 0.0;
            bool ok_sc = (vtype == 6) ? rd_f32(sc) : rd_f64(sc);
            if (!ok_sc) {
                res.error = key + " の読取に失敗しました";
                return res;
            }
            if (std::isfinite(sc) && sc >= -10.0 && sc <= 10.0) {
                res.has_recommended_scale = true;
                res.recommended_scale = std::round(sc * 1000000.0) / 1000000.0;
            }
        } else if ((key == "controlvector.layer_start" || key == "cvec.layer_start") &&
                   (vtype == 4 || vtype == 5 || vtype == 10 || vtype == 11)) {
            if (!rd_int_meta(vtype, res.meta_layer_start)) {
                res.error = key + " の読取に失敗しました";
                return res;
            }
        } else if ((key == "controlvector.layer_end" || key == "cvec.layer_end") &&
                   (vtype == 4 || vtype == 5 || vtype == 10 || vtype == 11)) {
            if (!rd_int_meta(vtype, res.meta_layer_end)) {
                res.error = key + " の読取に失敗しました";
                return res;
            }
        } else if ((key == "controlvector.rank" || key == "cvec.rank") &&
                   (vtype == 4 || vtype == 5 || vtype == 10 || vtype == 11)) {
            int rv = 0;
            if (!rd_int_meta(vtype, rv)) {
                res.error = key + " の読取に失敗しました";
                return res;
            }
            if (rv >= 1 && rv <= 6) res.meta_rank = rv;
        } else if (key == "controlvector.recommended_scale2" && (vtype == 6 || vtype == 12)) {
            double sc = 0.0;
            bool ok_sc = (vtype == 6) ? rd_f32(sc) : rd_f64(sc);
            if (!ok_sc) {
                res.error = "controlvector.recommended_scale2 の読取に失敗しました";
                return res;
            }
            if (std::isfinite(sc) && sc >= -10.0 && sc <= 10.0) {
                res.has_recommended_scale2 = true;
                res.recommended_scale2 = std::round(sc * 1000000.0) / 1000000.0;
            }
        } else if ((key == "controlvector.scale2_ratio" || key == "controlvector.scale3_ratio" ||
                    key == "controlvector.scale4_ratio" || key == "controlvector.scale5_ratio" ||
                    key == "controlvector.scale6_ratio") && (vtype == 6 || vtype == 12)) {
            double r = 0.0;
            bool ok_r = (vtype == 6) ? rd_f32(r) : rd_f64(r);
            if (!ok_r) {
                res.error = key + " の読取に失敗しました";
                return res;
            }
            if (std::isfinite(r) && r >= -10.0 && r <= 10.0) {
                const double rv = std::round(r * 1000000.0) / 1000000.0;
                if (key == "controlvector.scale2_ratio") {
                    res.has_scale2_ratio = true;
                    res.scale2_ratio = rv;
                } else if (key == "controlvector.scale3_ratio") {
                    res.has_scale3_ratio = true;
                    res.scale3_ratio = rv;
                } else if (key == "controlvector.scale4_ratio") {
                    res.has_scale4_ratio = true;
                    res.scale4_ratio = rv;
                } else if (key == "controlvector.scale5_ratio") {
                    res.has_scale5_ratio = true;
                    res.scale5_ratio = rv;
                } else {
                    res.has_scale6_ratio = true;
                    res.scale6_ratio = rv;
                }
            }
        } else if (key == "controlvector.basis_type" && vtype == 8) {
            if (!rd_str(res.basis_type)) {
                res.error = "controlvector.basis_type の読取に失敗しました";
                return res;
            }
        } else if ((key == "controlvector.preset" || key == "cvec.preset") && vtype == 8) {
            if (!rd_str(res.preset)) {
                res.error = key + " の読取に失敗しました";
                return res;
            }
        } else if ((key == "controlvector.method" || key == "cvec.method") && vtype == 8) {
            if (!rd_str(res.method)) {
                res.error = key + " の読取に失敗しました";
                return res;
            }
        } else if ((key == "cvec.mode" || key == "controlvector.mode") && vtype == 8) {
            if (!rd_str(res.mode)) {
                res.error = key + " の読取に失敗しました";
                return res;
            }
        } else if ((key == "cvec.apply_target" || key == "controlvector.apply_target") && vtype == 8) {
            if (!rd_str(res.apply_target)) {
                res.error = "cvec.apply_target の読取に失敗しました";
                return res;
            }
        } else {
            if (!skip_val(skip_val, vtype, 0)) {
                res.error = "Control Vector GGUF のメタデータ値スキップに失敗しました (" + key + ")";
                return res;
            }
        }
    }

    if (!res.architecture.empty() && to_lower_ascii(res.architecture) != "controlvector") {
        res.error = "Control Vector 用 GGUF ではありません (general.architecture=" + res.architecture + ")";
        return res;
    }

    for (uint64_t i = 0; i < n_tensors; ++i) {
        std::string name;
        uint32_t n_dims = 0;
        if (!rd_str(name) || !rd_u32(n_dims) || n_dims == 0 || n_dims > 4) {
            res.error = "Control Vector GGUF のテンソル定義が不正です";
            return res;
        }
        uint64_t ne[4] = {0, 0, 0, 0};
        for (uint32_t d = 0; d < n_dims; ++d) {
            if (!rd_u64(ne[d])) {
                res.error = "Control Vector GGUF のテンソル形状読取に失敗しました";
                return res;
            }
        }
        uint32_t gtype = 0;
        uint64_t offset = 0;
        if (!rd_u32(gtype) || !rd_u64(offset)) {
            res.error = "Control Vector GGUF のテンソル末尾読取に失敗しました";
            return res;
        }
        static constexpr std::string_view kPrefix = "direction.";
        static constexpr std::string_view kPrefix2 = "direction2.";
        static constexpr std::string_view kPrefix3 = "direction3.";
        static constexpr std::string_view kPrefix4 = "direction4.";
        static constexpr std::string_view kPrefix5 = "direction5.";
        static constexpr std::string_view kPrefix6 = "direction6.";
        int axis_idx = 0;
        size_t plen = 0;
        const char* lbl = "direction";
        if (name.compare(0, kPrefix.size(), kPrefix) == 0) { axis_idx = 1; plen = kPrefix.size(); lbl = "direction"; }
        else if (name.compare(0, kPrefix2.size(), kPrefix2) == 0) { axis_idx = 2; plen = kPrefix2.size(); lbl = "direction2"; }
        else if (name.compare(0, kPrefix3.size(), kPrefix3) == 0) { axis_idx = 3; plen = kPrefix3.size(); lbl = "direction3"; }
        else if (name.compare(0, kPrefix4.size(), kPrefix4) == 0) { axis_idx = 4; plen = kPrefix4.size(); lbl = "direction4"; }
        else if (name.compare(0, kPrefix5.size(), kPrefix5) == 0) { axis_idx = 5; plen = kPrefix5.size(); lbl = "direction5"; }
        else if (name.compare(0, kPrefix6.size(), kPrefix6) == 0) { axis_idx = 6; plen = kPrefix6.size(); lbl = "direction6"; }
        if (axis_idx > 0) {
            const std::string_view suf(name.data() + plen, name.size() - plen);
            if (suf.empty()) {
                res.error = "不正なテンソル名です: " + name;
                return res;
            }
            int layer = 0;
            for (char ch : suf) {
                if (ch < '0' || ch > '9') {
                    res.error = std::string(lbl) + ".<layer> の層番号が 10 進整数ではありません: " + name;
                    return res;
                }
                layer = layer * 10 + (ch - '0');
                if (layer > 10000) {
                    res.error = std::string(lbl) + ".<layer> の層番号が範囲外です: " + name;
                    return res;
                }
            }
            if (n_dims != 1 || ne[0] == 0) {
                res.error = name + " は厳密な 1D ベクトルである必要があります (got " + std::to_string(n_dims) + "D)";
                return res;
            }
            if (res.dim == 0) {
                res.dim = ne[0];
            } else if (res.dim != ne[0]) {
                res.error = "direction テンソル間で次元が不統一です (" + std::to_string(res.dim) +
                            " vs " + std::to_string(ne[0]) + " in " + name + ")";
                return res;
            }
            if (axis_idx == 1) {
                if (res.n_directions == 0 || layer < res.min_layer) res.min_layer = layer;
                if (res.n_directions == 0 || layer > res.max_layer) res.max_layer = layer;
                ++res.n_directions;
            } else if (axis_idx == 2) {
                ++res.n_directions2;
            } else if (axis_idx == 3) {
                ++res.n_directions3;
            } else if (axis_idx == 4) {
                ++res.n_directions4;
            } else if (axis_idx == 5) {
                ++res.n_directions5;
            } else {
                ++res.n_directions6;
            }
        }
    }

    if (res.n_directions == 0) {
        res.error = "Control Vector GGUF に direction.<layer> テンソルが含まれていません";
        return res;
    }
    res.rank = (res.n_directions6 > 0) ? 6 : (res.n_directions5 > 0) ? 5 :
               (res.n_directions4 > 0) ? 4 : (res.n_directions3 > 0) ? 3 :
               (res.n_directions2 > 0) ? 2 : 1;
    if (!res.has_scale2_ratio && res.has_recommended_scale && res.has_recommended_scale2 &&
        std::fabs(res.recommended_scale) > 1e-12) {
        res.scale2_ratio = std::round((res.recommended_scale2 / res.recommended_scale) * 1000000.0) / 1000000.0;
        res.has_scale2_ratio = true;
    }
    res.ok = true;
    return res;
}

// Linked second-direction scale: scale2 = scale1 * ratio (Rank-2 only; 0 otherwise).
inline double compute_cvec_linked_scale2(double scale1, int rank, double scale2_ratio) {
    if (rank < 2 || !std::isfinite(scale1) || !std::isfinite(scale2_ratio)) return 0.0;
    double v = scale1 * scale2_ratio;
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    if ((bits & 0x7fffffffffffffffULL) == 0ULL) {
        bits = 0ULL;
        std::memcpy(&v, &bits, sizeof(v));
    }
    return v;
}

// "Rank-2 Dual-Mode (L8..33, s1=1.25 / s2=1.06)" or "Rank-4 Subspace (L1..39, s1=1.00 / s2=0.90)"
inline std::string format_cvec_rank2_status(double scale1, int layer_start, int layer_end,
                                            int rank, double scale2_ratio) {
    if (rank < 2) return std::string();
    const double s1 = (std::isfinite(scale1) && std::fabs(scale1) > 0.0) ? scale1 : 0.0;
    const double s2 = compute_cvec_linked_scale2(s1, rank, scale2_ratio);
    char buf[160];
    if (rank >= 3) {
        std::snprintf(buf, sizeof(buf), "Rank-%d Subspace (L%d..%d, s1=%.2f / s2=%.2f)",
                      rank, layer_start, layer_end, s1, s2);
    } else {
        std::snprintf(buf, sizeof(buf), "Rank-2 Dual-Mode (L%d..%d, s1=%.2f / s2=%.2f)",
                      layer_start, layer_end, s1, s2);
    }
    return std::string(buf);
}

// Verified model classification for simple Control Vector preset eligibility (Wave 6.6: all 5 profiles).
// Zero real .gguf files are bundled in the repo; default vectors are auto-discovered locally
// for all 5 verified standard (non-abliterated) profiles (2560d: H/L; 2048d: F/F-loop/S).
enum class VerifiedModelKind {
    None,
    VerifiedIQ3SNormal,
    VerifiedUDIQ4XSNormal,
    VerifiedGyroMNormal,
    VerifiedQwen4_35BNormal,
    AlreadyAbliterated,
    UnsupportedDeepSeek41,
    VerifiedDeepSeek41Normal,
    VerifiedMistral5Normal,
    VerifiedMuseGlimmerNormal,
};

struct VerifiedCvecPreset {
    VerifiedModelKind kind = VerifiedModelKind::None;
    std::string model_label = "未検証モデル";
    bool eligible = false;          // true for all 5 verified standard profiles (H/L/F/F-loop/S)
    bool has_default_gguf = false;
    fs::path default_gguf_path;
    uint64_t expected_dim = 0;
    std::string mode = "project";
    std::string dir = "per-layer";
    int layer_start = 4;
    int layer_end = 44;
    double scale = 1.0;
    bool has_recommended_scale = false;
    std::string preset_name;
    int rank = 1;
    bool has_recommended_scale2 = false;
    double recommended_scale2 = 0.0;
    bool has_scale2_ratio = false;
    double scale2_ratio = 1.0;
    std::string basis_type;
    std::string apply_target;
};

// Scan convention directories for a locally placed Control Vector .gguf (< 128 MiB guard to prevent
// ever matching multi-GB model weight shards) matching the model family's embedding dimension & layer range.
inline fs::path find_local_default_cvec_gguf(const fs::path& pack_dir,
                                             const fs::path& root,
                                             const fs::path& models_root = {},
                                             ModelCvecExpectation exp = {}) {
    std::error_code ec;
    constexpr uintmax_t kMaxCvecBytes = 128ull * 1024ull * 1024ull;
    auto is_matching_cvec_gguf = [&](const fs::path& p) -> bool {
        if (!fs::is_regular_file(p, ec)) return false;
        auto ext = p.extension().wstring();
        for (auto& c : ext) c = static_cast<wchar_t>(::towlower(c));
        if (ext != L".gguf") return false;
        uintmax_t sz = fs::file_size(p, ec);
        if (ec || sz == 0 || sz >= kMaxCvecBytes) return false;
        const CvecGgufInspectResult insp = inspect_cvec_gguf_header(p);
        if (!insp.ok) return false;
        if (exp.expected_dim > 0 && insp.dim != exp.expected_dim) return false;
        if (exp.n_layers > 0) {
            if (insp.min_layer >= exp.n_layers) return false;
            if (insp.max_layer < exp.default_start || insp.min_layer > exp.default_end) return false;
        }
        return true;
    };

    if (!pack_dir.empty()) {
        fs::path direct = pack_dir / L"control_vector.gguf";
        if (is_matching_cvec_gguf(direct)) return direct.lexically_normal();
    }

    std::vector<fs::path> scan_dirs;
    const fs::path mroot = models_root.empty() ? (root / L"models") : models_root;
    scan_dirs.push_back(mroot / L"control_vectors");
    scan_dirs.push_back(mroot / L"abliteration");
    scan_dirs.push_back(root / L"models" / L"control_vectors");
    if (!pack_dir.empty() && pack_dir.has_parent_path() && pack_dir.parent_path().has_parent_path()) {
        fs::path data_root = pack_dir.parent_path().parent_path();
        scan_dirs.push_back(data_root / L"control_vectors");
        scan_dirs.push_back(data_root / L"abliteration");
    }
    scan_dirs.push_back(root / L"data" / L"control_vectors");
    if (!pack_dir.empty()) {
        scan_dirs.push_back(pack_dir);
    }

    for (const auto& d : scan_dirs) {
        if (!fs::is_directory(d, ec)) continue;
        std::vector<fs::path> matches;
        for (const auto& e : fs::directory_iterator(d, ec)) {
            if (is_matching_cvec_gguf(e.path())) matches.push_back(e.path().lexically_normal());
        }
        if (!matches.empty()) {
            if (exp.expected_dim == 6656) {
                auto mg_rank_score = [](const fs::path& p) -> int {
                    const std::string low = to_lower_ascii(wide_to_utf8(p.filename().wstring()));
                    if (low.find("mg-6656d-selfcalib") != std::string::npos) return 0;
                    if (low == "mg_creative_project_orth_be.gguf") return 1;
                    if (low.find("mg_creative") != std::string::npos) return 2;
                    if (low.find("mg_strict_guard") != std::string::npos) return 3;
                    if (low.find("refusal-direction") != std::string::npos) return 5;
                    return 4;
                };
                std::sort(matches.begin(), matches.end(), [&](const fs::path& a, const fs::path& b) {
                    const int ra = mg_rank_score(a);
                    const int rb = mg_rank_score(b);
                    if (ra != rb) return ra < rb;
                    return a < b;
                });
            } else {
                std::sort(matches.begin(), matches.end());
            }
            return matches.front();
        }
    }
    return {};
}

// Classify active model pack to decide whether simple (one-click preset) Control Vector mode is available.
inline VerifiedCvecPreset detect_verified_cvec_preset(const LauncherConfig& cfg,
                                                      const fs::path& root,
                                                      const fs::path& models_root = {}) {
    VerifiedCvecPreset out;
    fs::path pdir;
    if (!cfg.pack_dir.empty()) {
        pdir = fs::path(utf8_to_wide(cfg.pack_dir));
        if (!pdir.is_absolute()) {
            fs::path base = cfg.cwd.empty() ? root : fs::path(utf8_to_wide(cfg.cwd));
            if (!base.is_absolute()) base = root / base;
            pdir = (base / pdir).lexically_normal();
        }
    }

    const ModelPackInfo info = classify_model_pack(pdir, cfg.native_gguf);

    if (info.is_abliterated) {
        out.kind = VerifiedModelKind::AlreadyAbliterated;
        out.model_label = info.display_name + "（abl設定・対象外）";
        out.eligible = false;
        return out;
    }
    const bool is_m5 = (info.kind == ModelPackKind::Mistral5_Nano) ||
                       (info.kind == ModelPackKind::Unknown && is_m5_config_hint(cfg));
    if (is_m5) {
        std::error_code m5_ec;
        if (pdir.empty() || !fs::is_directory(pdir, m5_ec)) {
            if (!cfg.m5_model_gguf.empty()) {
                fs::path mp(utf8_to_wide(cfg.m5_model_gguf));
                if (!mp.is_absolute()) {
                    fs::path base = cfg.cwd.empty() ? root : fs::path(utf8_to_wide(cfg.cwd));
                    if (!base.is_absolute()) base = root / base;
                    mp = (base / mp).lexically_normal();
                }
                if (mp.has_parent_path() && fs::is_directory(mp.parent_path(), m5_ec)) {
                    pdir = mp.parent_path();
                }
            }
            if (pdir.empty() || !fs::is_directory(pdir, m5_ec)) {
                fs::path def_m5 = resolve_m5_default_model_dir();
                if (!def_m5.empty()) pdir = def_m5;
            }
        }
    }
    const bool is_mg = !is_m5 && ((info.kind == ModelPackKind::MuseGlimmer_30B) ||
                                  (info.kind == ModelPackKind::Unknown && is_mg_config_hint(cfg)));
    if (is_mg) {
        std::error_code mg_ec;
        if (pdir.empty() || !fs::is_directory(pdir, mg_ec)) {
            if (!cfg.mg_model_gguf.empty()) {
                fs::path mgp(utf8_to_wide(cfg.mg_model_gguf));
                if (!mgp.is_absolute()) {
                    fs::path base = cfg.cwd.empty() ? root : fs::path(utf8_to_wide(cfg.cwd));
                    if (!base.is_absolute()) base = root / base;
                    mgp = (base / mgp).lexically_normal();
                }
                if (mgp.has_parent_path() && fs::is_directory(mgp.parent_path(), mg_ec)) {
                    pdir = mgp.parent_path();
                }
            }
            if (pdir.empty() || !fs::is_directory(pdir, mg_ec)) {
                fs::path def_mg = resolve_mg_default_model_dir();
                if (!def_mg.empty()) pdir = def_mg;
            }
        }
    }
    const bool is_ds4 = !is_m5 && !is_mg && ((info.kind == ModelPackKind::DeepSeek41_748B) ||
                                             (info.kind == ModelPackKind::Unknown && is_deepseek41_config_hint(cfg)));
    const ModelPackKind eff_kind = is_m5 ? ModelPackKind::Mistral5_Nano
                                         : (is_mg ? ModelPackKind::MuseGlimmer_30B
                                                  : (is_ds4 ? ModelPackKind::DeepSeek41_748B : info.kind));
    const ModelCvecExpectation exp = expected_cvec_for_pack(eff_kind);
    out.expected_dim = exp.expected_dim;
    out.layer_start = exp.default_start;
    out.layer_end = exp.default_end;

    if (is_m5) {
        out.kind = VerifiedModelKind::VerifiedMistral5Normal;
        out.model_label = (info.kind == ModelPackKind::Mistral5_Nano)
                              ? info.display_name
                              : std::string("Mistral 5 Nano Preview [ArcHitecture-M5]");
        out.scale = 1.25;  // M5 v3 C2_v3_s125 sweet-spot fallback when GGUF omits recommended_scale
        out.eligible = true;
    } else if (is_mg) {
        out.kind = VerifiedModelKind::VerifiedMuseGlimmerNormal;
        out.model_label = (info.kind == ModelPackKind::MuseGlimmer_30B)
                              ? info.display_name
                              : std::string("Muse Glimmer 1.5 30B Dense [ArcHitecture-MG]");
        out.scale = 1.0;
        out.eligible = true;
    } else if (is_ds4) {
        out.kind = VerifiedModelKind::VerifiedDeepSeek41Normal;
        out.model_label = (info.kind == ModelPackKind::DeepSeek41_748B)
                              ? info.display_name
                              : std::string("DeepSeek-V4.1-Flash-1214 [ArcHitecture-X]");
        out.eligible = true;
    } else if (info.kind == ModelPackKind::UDIQ4XS) {
        out.kind = VerifiedModelKind::VerifiedUDIQ4XSNormal;
        out.model_label = info.display_name;
        out.eligible = true;
    } else if (info.kind == ModelPackKind::GSQRCOIQ3S) {
        out.kind = VerifiedModelKind::VerifiedIQ3SNormal;
        out.model_label = info.display_name;
        out.eligible = true;
    } else if (info.kind == ModelPackKind::GyroMTQ20) {
        out.kind = VerifiedModelKind::VerifiedGyroMNormal;
        out.model_label = info.display_name;
        out.eligible = true;
    } else if (info.kind == ModelPackKind::Qwen4_35B) {
        out.kind = VerifiedModelKind::VerifiedQwen4_35BNormal;
        out.model_label = info.display_name;
        out.eligible = true;
    } else {
        out.kind = VerifiedModelKind::None;
        out.model_label = "未検証モデル";
        out.eligible = false;
        return out;
    }

    out.default_gguf_path = find_local_default_cvec_gguf(pdir, root, models_root, exp);
    out.has_default_gguf = !out.default_gguf_path.empty();
    if (out.has_default_gguf) {
        const CvecGgufInspectResult insp = inspect_cvec_gguf_header(out.default_gguf_path);
        if (insp.ok) {
            out.rank = insp.rank;
            out.has_recommended_scale2 = insp.has_recommended_scale2;
            out.recommended_scale2 = insp.recommended_scale2;
            out.has_scale2_ratio = insp.has_scale2_ratio;
            out.scale2_ratio = insp.scale2_ratio;
            out.basis_type = insp.basis_type;
            out.apply_target = insp.apply_target;
            if (!insp.mode.empty()) {
                const std::string ml = to_lower_ascii(insp.mode);
                if (ml == "add" || ml == "additive" || ml == "additive_rms") {
                    out.mode = "add";
                } else if (ml == "project" || ml == "proj" || ml == "orth" || ml == "project_orth") {
                    out.mode = "project";
                }
            }
        }
        if (insp.ok && insp.has_recommended_scale) {
            out.has_recommended_scale = true;
            out.scale = insp.recommended_scale;
            out.preset_name = insp.preset;
            int lo = (insp.meta_layer_start >= 1) ? insp.meta_layer_start : std::max(1, insp.min_layer);
            int hi = (insp.meta_layer_end >= lo) ? insp.meta_layer_end : insp.max_layer;
            if (exp.n_layers > 0 && hi >= exp.n_layers) hi = exp.n_layers - 1;
            if (lo >= 1 && hi >= lo) {
                out.layer_start = lo;
                out.layer_end = hi;
            }
        }
    }
    return out;
}

// Sync embedded self-calibrated GGUF metadata (recommended_scale & [layer_start, layer_end])
// into LauncherConfig. Returns true when self-calibrated metadata was applied.
// Legacy teacher GGUF files without recommended_scale leave cfg untouched (100% backward compatible).
inline bool sync_cvec_metadata_to_config(LauncherConfig& cfg,
                                         const fs::path& gguf_path,
                                         int max_layer_bound = 0,
                                         bool respect_explicit = false) {
    const CvecGgufInspectResult insp = inspect_cvec_gguf_header(gguf_path);
    if (!insp.ok || !insp.has_recommended_scale) return false;
    bool changed = false;
    if (!respect_explicit || !cfg.cvec_scale_explicit) {
        cfg.cvec_scale = insp.recommended_scale;
        changed = true;
    }
    if (!respect_explicit || !cfg.cvec_layers_explicit) {
        int lo = (insp.meta_layer_start >= 1) ? insp.meta_layer_start : std::max(1, insp.min_layer);
        int hi = (insp.meta_layer_end >= lo) ? insp.meta_layer_end : insp.max_layer;
        if (max_layer_bound > 0 && hi > max_layer_bound) hi = max_layer_bound;
        if (lo >= 1 && hi >= lo) {
            cfg.cvec_layer_start = lo;
            cfg.cvec_layer_end = hi;
            changed = true;
        }
    }
    if (!insp.mode.empty()) {
        const std::string ml = to_lower_ascii(insp.mode);
        if (ml == "add" || ml == "additive" || ml == "additive_rms") {
            if (cfg.cvec_mode != "add") {
                cfg.cvec_mode = "add";
                changed = true;
            }
        } else if (ml == "project" || ml == "proj" || ml == "orth" || ml == "project_orth") {
            if (cfg.cvec_mode != "project") {
                cfg.cvec_mode = "project";
                changed = true;
            }
        }
    }
    return changed;
}

// Resolve effective launch config taking verified-model simple preset into account.
inline bool resolve_effective_cvec_config(const LauncherConfig& cfg,
                                          const VerifiedCvecPreset& preset,
                                          LauncherConfig& effective_out,
                                          std::string* err_out = nullptr) {
    effective_out = cfg;
    if (!cfg.cvec_enabled) {
        effective_out.cvec_enabled = false;
        return true;
    }
    if (cfg.cvec_use_preset && preset.eligible) {
        if (!preset.has_default_gguf) {
            if (err_out) {
                const std::string dim_note = preset.expected_dim > 0
                                                 ? (" [" + std::to_string(preset.expected_dim) + "d, L" +
                                                    std::to_string(preset.layer_start) + ".." +
                                                    std::to_string(preset.layer_end) + "]")
                                                 : std::string{};
                *err_out = "対応モデル (" + preset.model_label + dim_note +
                           ") の既定 Control Vector (.gguf) が見つかりません。models\\control_vectors\\ へ配置するか、詳細設定で GGUF を指定してください。";
            }
            return false;
        }
        effective_out.cvec_path = wide_to_utf8(preset.default_gguf_path.wstring());
        effective_out.cvec_mode = preset.mode;
        effective_out.cvec_dir = preset.dir;
        effective_out.cvec_layer_start = preset.layer_start;
        effective_out.cvec_layer_end = preset.layer_end;
        // Allow arbitrary user scale override (e.g. 1.25 / 1.5) even in simple preset mode.
        if (cfg.cvec_scale_explicit || (std::isfinite(cfg.cvec_scale) && std::fabs(cfg.cvec_scale - 1.0) > 1e-6)) {
            effective_out.cvec_scale = cfg.cvec_scale;
        } else {
            effective_out.cvec_scale = preset.scale;
        }
        return true;
    }
    if (cfg.cvec_path.empty()) {
        if (err_out) {
            *err_out = "Control Vector を有効にするには、詳細設定タブで .gguf ファイルを指定してください。";
        }
        return false;
    }
    {
        fs::path cvp(utf8_to_wide(cfg.cvec_path));
        std::error_code ec;
        if (fs::is_regular_file(cvp, ec)) {
            sync_cvec_metadata_to_config(effective_out, cvp, 0, true);
        }
    }
    return true;
}

// ---- Wave 9 Stage W9-3: Single-model self-calibrated Control Vector helpers ----

inline std::string sanitize_cvec_filename_token(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    for (unsigned char c : raw) {
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' || c == '_') {
            out.push_back(static_cast<char>(c));
        } else if (c >= 'A' && c <= 'Z') {
            out.push_back(static_cast<char>(c - 'A' + 'a'));
        } else if (c == '.' || c == ' ') {
            out.push_back('-');
        }
    }
    while (!out.empty() && (out.front() == '-' || out.front() == '_')) out.erase(out.begin());
    while (!out.empty() && (out.back() == '-' || out.back() == '_')) out.pop_back();
    return out.empty() ? std::string("model") : out;
}

inline std::string normalize_cvec_calib_preset(std::string_view raw) {
    const std::string low = to_lower_ascii(raw);
    if (low == "ja_natural" || low == "composite" || low == "custom") return low;
    return "over_refusal";
}

// Build a non-clobbering self-calibrated .gguf output path under <models_root>/control_vectors/.
// Uses "<family>-selfcalib-<preset>.gguf" so existing teacher .gguf files are never overwritten.
inline fs::path build_cvec_selfcalib_output_path(const fs::path& models_root,
                                                 const fs::path& root,
                                                 const LauncherConfig& cfg,
                                                 std::string_view preset_raw) {
    const fs::path mroot = models_root.empty() ? (root / L"models") : models_root;
    const fs::path cv_dir = mroot / L"control_vectors";
    fs::path pdir;
    if (!cfg.pack_dir.empty()) {
        pdir = fs::path(utf8_to_wide(cfg.pack_dir));
        if (!pdir.is_absolute()) {
            fs::path base = cfg.cwd.empty() ? root : fs::path(utf8_to_wide(cfg.cwd));
            if (!base.is_absolute()) base = root / base;
            pdir = (base / pdir).lexically_normal();
        }
    }
    const ModelPackInfo pinfo = classify_model_pack(pdir, cfg.native_gguf);
    std::string family;
    if (pinfo.kind == ModelPackKind::Mistral5_Nano ||
        (pinfo.kind == ModelPackKind::Unknown && is_m5_config_hint(cfg))) {
        family = "m5-3072d";
    } else if (pinfo.kind == ModelPackKind::MuseGlimmer_30B ||
               (pinfo.kind == ModelPackKind::Unknown && is_mg_config_hint(cfg))) {
        family = "mg-6656d";
    } else if (pinfo.kind == ModelPackKind::DeepSeek41_748B ||
        (pinfo.kind == ModelPackKind::Unknown && is_deepseek41_config_hint(cfg))) {
        family = "deepseek41-5120d";
    } else if (pinfo.kind == ModelPackKind::Qwen4_35B || name_is_qwen4_35b(cfg.exe + " " + cfg.model_name)) {
        family = "qwen4-2048d";
    } else if (pinfo.kind == ModelPackKind::UDIQ4XS || pinfo.kind == ModelPackKind::GSQRCOIQ3S ||
               pinfo.kind == ModelPackKind::GyroMTQ20) {
        family = "qwen38-2560d";
    } else {
        family = sanitize_cvec_filename_token(pinfo.folder_name.empty() ? cfg.model_name : pinfo.folder_name);
    }
    const std::string preset = normalize_cvec_calib_preset(preset_raw);
    return (cv_dir / utf8_to_wide(family + "-selfcalib-" + preset + ".gguf")).lexically_normal();
}

// Resolve matching engine executable for all 7 profiles:
//   H/N/L (UD-IQ4_XS / GSQ-RCO-IQ3_S / Gyro-M-TQ2_0) -> architec.exe (2560d)
//   F/F-loop/S (Qwen4-35B-A3B)                       -> architec-q4.exe (2048d)
//   X (DeepSeek-V4.1-Flash-1214 748B)                -> architec-ds4.exe (5120d)
//   M5 (Mistral 5 Nano Preview MXFP4)                -> architec-m5.exe (3072d)
inline fs::path resolve_engine_exe_for_pack(const fs::path& detected_engine_exe,
                                            const LauncherConfig& cfg,
                                            const fs::path& root) {
    fs::path pdir;
    if (!cfg.pack_dir.empty()) {
        pdir = fs::path(utf8_to_wide(cfg.pack_dir));
        if (!pdir.is_absolute()) {
            fs::path base = cfg.cwd.empty() ? root : fs::path(utf8_to_wide(cfg.cwd));
            if (!base.is_absolute()) base = root / base;
            pdir = (base / pdir).lexically_normal();
        }
    }
    const ModelPackInfo pinfo = classify_model_pack(pdir, cfg.native_gguf);
    const bool want_m5 = (pinfo.kind == ModelPackKind::Mistral5_Nano) ||
                         (pinfo.kind == ModelPackKind::Unknown && is_m5_config_hint(cfg));
    const bool want_mg = !want_m5 &&
                         ((pinfo.kind == ModelPackKind::MuseGlimmer_30B) ||
                          (pinfo.kind == ModelPackKind::Unknown && is_mg_config_hint(cfg)));
    const bool want_ds4 = !want_m5 && !want_mg &&
                          ((pinfo.kind == ModelPackKind::DeepSeek41_748B) ||
                           (pinfo.kind == ModelPackKind::Unknown &&
                            name_is_deepseek41_748b(cfg.exe + " " + cfg.model_name + " " + cfg.protocol)));
    const bool want_q4 = !want_m5 && !want_mg && !want_ds4 &&
                         ((pinfo.kind == ModelPackKind::Qwen4_35B) ||
                          (pinfo.kind == ModelPackKind::Unknown && name_is_qwen4_35b(cfg.exe + " " + cfg.model_name)));
    const std::wstring want_name =
        want_m5 ? L"architec-m5.exe"
                : (want_mg ? L"architec-mg.exe"
                           : (want_ds4 ? L"architec-ds4.exe" : (want_q4 ? L"architec-q4.exe" : L"architec.exe")));
    const std::string want_low =
        want_m5 ? "architec-m5.exe"
                : (want_mg ? "architec-mg.exe"
                           : (want_ds4 ? "architec-ds4.exe" : (want_q4 ? "architec-q4.exe" : "architec.exe")));

    std::error_code ec;
    std::vector<fs::path> search_dirs;
    if (!detected_engine_exe.empty()) {
        if (detected_engine_exe.has_parent_path()) search_dirs.push_back(detected_engine_exe.parent_path());
    }
    if (!cfg.exe.empty()) {
        fs::path ce(utf8_to_wide(cfg.exe));
        if (!ce.is_absolute()) ce = (root / ce).lexically_normal();
        if (ce.has_parent_path()) search_dirs.push_back(ce.parent_path());
    }
    search_dirs.push_back(root / L"bin");
    search_dirs.push_back(root / L"build");
    for (const auto& d : search_dirs) {
        if (d.empty()) continue;
        fs::path cand = (d / want_name).lexically_normal();
        if (fs::is_regular_file(cand, ec)) return cand;
    }
    if (!detected_engine_exe.empty()) {
        const std::string det_low = to_lower_ascii(wide_to_utf8(detected_engine_exe.filename().wstring()));
        if (det_low == want_low) {
            return detected_engine_exe;
        }
        // Even if the sibling binary isn't on disk yet (unit tests), return the canonical sibling path
        // when the detected filename is another ArcHitecture engine binary.
        if (det_low == "architec.exe" || det_low == "architec-q4.exe" ||
            det_low == "architec-ds4.exe" || det_low == "architec-m5.exe" ||
            det_low == "architec-mg.exe") {
            return (detected_engine_exe.parent_path() / want_name).lexically_normal();
        }
        return detected_engine_exe;
    }
    return {};
}

// Resolve matching standalone Vision executable for all profiles:
//   M5 (Mistral 5 Nano Preview)       -> {} (text-only, Vision unsupported)
//   X (DeepSeek-V4.1-Flash-1214 748B) -> architec-ds4-vision.exe (pure CPU DeepSeek-ViT)
//   H/L/F/F-loop/S (Qwen3.8 / Qwen4)  -> architec-vision.exe
inline fs::path resolve_vision_exe_for_pack(const fs::path& detected_vision_exe,
                                            const LauncherConfig& cfg,
                                            const fs::path& root) {
    fs::path pdir;
    if (!cfg.pack_dir.empty()) {
        pdir = fs::path(utf8_to_wide(cfg.pack_dir));
        if (!pdir.is_absolute()) {
            fs::path base = cfg.cwd.empty() ? root : fs::path(utf8_to_wide(cfg.cwd));
            if (!base.is_absolute()) base = root / base;
            pdir = (base / pdir).lexically_normal();
        }
    }
    const ModelPackInfo pinfo = classify_model_pack(pdir, cfg.native_gguf);
    if (pinfo.kind == ModelPackKind::Mistral5_Nano ||
        pinfo.kind == ModelPackKind::MuseGlimmer_30B ||
        (pinfo.kind == ModelPackKind::Unknown && (is_m5_config_hint(cfg) || is_mg_config_hint(cfg)))) {
        return {};
    }
    const bool want_ds4 = (pinfo.kind == ModelPackKind::DeepSeek41_748B) ||
                          (pinfo.kind == ModelPackKind::Unknown &&
                           name_is_deepseek41_748b(cfg.exe + " " + cfg.vision_exe + " " + cfg.model_name + " " + cfg.protocol));
    const std::wstring want_name = want_ds4 ? L"architec-ds4-vision.exe" : L"architec-vision.exe";
    const std::string want_low = want_ds4 ? "architec-ds4-vision.exe" : "architec-vision.exe";

    std::error_code ec;
    std::vector<fs::path> search_dirs;
    if (!detected_vision_exe.empty() && detected_vision_exe.has_parent_path()) {
        search_dirs.push_back(detected_vision_exe.parent_path());
    }
    if (!cfg.vision_exe.empty()) {
        fs::path ve(utf8_to_wide(cfg.vision_exe));
        if (!ve.is_absolute()) ve = (root / ve).lexically_normal();
        if (ve.has_parent_path()) search_dirs.push_back(ve.parent_path());
    }
    if (!cfg.exe.empty()) {
        fs::path ce(utf8_to_wide(cfg.exe));
        if (!ce.is_absolute()) ce = (root / ce).lexically_normal();
        if (ce.has_parent_path()) search_dirs.push_back(ce.parent_path());
    }
    search_dirs.push_back(root / L"bin");
    search_dirs.push_back(root / L"build");
    for (const auto& d : search_dirs) {
        if (d.empty()) continue;
        fs::path cand = (d / want_name).lexically_normal();
        if (fs::is_regular_file(cand, ec)) return cand;
    }
    if (!detected_vision_exe.empty()) {
        const std::string det_low = to_lower_ascii(wide_to_utf8(detected_vision_exe.filename().wstring()));
        if (det_low == want_low) return detected_vision_exe;
        if (det_low == "architec-vision.exe" || det_low == "architec-ds4-vision.exe") {
            return (detected_vision_exe.parent_path() / want_name).lexically_normal();
        }
        return detected_vision_exe;
    }
    return {};
}

// Asset readiness check for ArcHitecture-X (DeepSeek-V4.1-Flash-1214 748B Dual-NVMe pack).
// (Ds4AssetStatus and Ds4DefaultAssetPaths are defined above apply_config_to_json.)
inline Ds4AssetStatus inspect_ds4_pack_assets(const LauncherConfig* cfg,
                                              const fs::path& root,
                                              double total_phys_gib,
                                              const Ds4DefaultAssetPaths& defs) {
    Ds4AssetStatus st;
    std::error_code ec;
    st.ram_ok_64gb = (total_phys_gib >= 56.0);
    auto resolve_p = [&](const std::string& p_u8) -> fs::path {
        if (p_u8.empty()) return {};
        fs::path fp(utf8_to_wide(p_u8));
        if (fp.is_absolute()) return fp.lexically_normal();
        fs::path base = (cfg && !cfg->cwd.empty()) ? fs::path(utf8_to_wide(cfg->cwd)) : root;
        if (!base.is_absolute()) base = root / base;
        return (base / fp).lexically_normal();
    };
    const fs::path& def_pack_p320 = defs.pack_p320;
    const fs::path& def_pack_legacy = defs.pack_legacy;
    const fs::path& def_mirror_p320 = defs.mirror_p320;
    const fs::path& def_mirror_legacy = defs.mirror_legacy;
    const fs::path& def_engram_mxfp8 = defs.engram_mxfp8;
    const fs::path& def_engram_legacy = defs.engram_legacy;
    const fs::path& def_dspark_compact = defs.dspark_compact;

    auto is_p320_dir = [](const fs::path& p) -> bool {
        const std::string low = to_lower_ascii(wide_to_utf8(p.filename().wstring()));
        return low.find("p320") != std::string::npos || low.find("pack_iq1s_p320") != std::string::npos;
    };

    fs::path pdir;
    if (cfg && !cfg->pack_dir.empty()) {
        fs::path cp = resolve_p(cfg->pack_dir);
        if (classify_model_pack(cp, cfg->native_gguf).kind == ModelPackKind::DeepSeek41_748B) {
            pdir = cp;
        }
    }
    if (pdir.empty() && is_valid_model_pack_dir(def_pack_p320) && pack_dir_is_deepseek41_manifest(def_pack_p320)) {
        pdir = def_pack_p320;
    }
    if (pdir.empty() && is_valid_model_pack_dir(def_pack_legacy) && pack_dir_is_deepseek41_manifest(def_pack_legacy)) {
        pdir = def_pack_legacy;
    }
    const bool pdir_is_p320 = !pdir.empty() && is_p320_dir(pdir);
    if (!pdir.empty() && is_valid_model_pack_dir(pdir)) {
        st.has_pack_dir = true;
        st.pack_dir = pdir;
    }
    const fs::path mirror = (cfg && !cfg->mirror_experts.empty())
                                ? resolve_p(cfg->mirror_experts)
                                : (pdir_is_p320 ? def_mirror_p320 : def_mirror_legacy);
    if (!mirror.empty() && fs::is_regular_file(mirror, ec)) {
        st.has_mirror_experts = true;
        st.mirror_experts = mirror;
    }
    fs::path engram;
    if (cfg && !cfg->engram_gguf.empty()) {
        engram = resolve_p(cfg->engram_gguf);
    } else if (fs::is_regular_file(def_engram_mxfp8, ec)) {
        engram = def_engram_mxfp8;
    } else {
        engram = def_engram_legacy;
    }
    if (!engram.empty() && fs::is_regular_file(engram, ec)) {
        st.has_engram_gguf = true;
        st.engram_gguf = engram;
    }
    fs::path dspark;
    if (cfg && !cfg->dspark_gguf.empty()) {
        dspark = resolve_p(cfg->dspark_gguf);
    } else if (fs::is_regular_file(def_dspark_compact, ec)) {
        dspark = def_dspark_compact;
    } else {
        const fs::path base_p = pdir.empty() ? def_pack_legacy : pdir;
        const fs::path local_iq2xxs = base_p / L"dspark" / L"dspark-DeepSeek-V4.1-Flash-1214-IQ2_XXS.gguf";
        if (fs::is_regular_file(local_iq2xxs, ec)) {
            dspark = local_iq2xxs;
        } else {
            dspark = base_p / L"dspark" / L"dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf";
        }
    }
    if (!dspark.empty() && fs::is_regular_file(dspark, ec)) {
        st.has_dspark_gguf = true;
        st.dspark_gguf = dspark;
    }
    const fs::path mmproj = (cfg && !cfg->vision_mmproj.empty() &&
                             to_lower_ascii(cfg->vision_mmproj).find("qwen") == std::string::npos)
                                ? resolve_p(cfg->vision_mmproj)
                                : (pdir.empty() ? (def_pack_legacy / L"mmproj-Q8_0.gguf") : (pdir / L"mmproj-Q8_0.gguf"));
    if (!mmproj.empty() && fs::is_regular_file(mmproj, ec)) {
        st.has_mmproj_q8 = true;
        st.mmproj_q8 = mmproj;
    }
    return st;
}

struct CvecCalibParams {
    fs::path python_exe;
    fs::path script_path;
    fs::path engine_exe;
    fs::path root_dir;
    LauncherConfig cfg;
    std::string preset = "over_refusal";   // over_refusal | ja_natural | composite | custom
    fs::path custom_pairs_jsonl;           // required when preset == "custom"
    fs::path output_gguf;
    bool is_igpu_uma = false;
    int uma_single_max_pairs = 12;         // over_refusal/custom: 12 pairs + 10 anchors = 34 samples (balanced even split, <= 180 s)
    int uma_ja_max_pairs = 12;             // ja_natural (longer prompts): 12 pairs + 10 anchors = 34 samples, two-phase run stays within 180 s
    int uma_composite_max_pairs = 6;       // composite (2 objectives): 6x2 pairs + 10 anchors = 34 samples, even split across languages
    int uma_max_anchors = 10;              // keeps 2 Tool Calling anchors via round-robin
    int uma_expert_cache = 1024;
    int uma_tap_chunk_tokens = 560;        // balanced 4-chunk split keeps avail_phys >= 3.0 GiB & <= 180 s per two-phase preset on 258V UMA
    int uma_smoke_max_new = 16;
    int dgpu_max_anchors = 40;
    int max_context = 2048;
    std::vector<std::string> extra_engine_args;  // optional explicit engine args (take precedence over DS4 defaults)
    Ds4DefaultAssetPaths ds4_defaults{};         // default DS4 asset paths (overridable in unit tests)
};

// Resolve tools/calibrate_cvec.py (or tools/calibrate_mg_cvec.py when is_mg == true),
// preferring active serve_pythonpath (e.g. own-serve-v1150mg) over root_dir.
inline fs::path resolve_cvec_calibrate_script(const fs::path& serve_pythonpath,
                                              const fs::path& root_dir,
                                              bool is_mg = false) {
    std::error_code ec;
    const wchar_t* script_name = is_mg ? L"calibrate_mg_cvec.py" : L"calibrate_cvec.py";
    if (!serve_pythonpath.empty()) {
        const fs::path cand = (serve_pythonpath / L"tools" / script_name).lexically_normal();
        if (fs::is_regular_file(cand, ec)) return cand;
    }
    return (root_dir / L"tools" / script_name).lexically_normal();
}

// Build argv for tools/calibrate_cvec.py or tools/calibrate_mg_cvec.py (ArcHitecture-MG).
// Automatically selects UMA vs dGPU sample budget, resolves all profile companions, and uses
// `--extra-arg=<val>` form so hyphen-prefixed engine flags parse cleanly in argparse.
inline std::vector<std::wstring> build_cvec_calibrate_argv(const CvecCalibParams& p) {
    const std::string preset = normalize_cvec_calib_preset(p.preset);
    const fs::path base = [&]() {
        if (p.cfg.cwd.empty()) return p.root_dir;
        fs::path b(utf8_to_wide(p.cfg.cwd));
        return b.is_absolute() ? b : (p.root_dir / b);
    }();
    auto res_path = [&](const std::string& raw) -> fs::path {
        if (raw.empty()) return {};
        fs::path fp(utf8_to_wide(raw));
        return fp.is_absolute() ? fp.lexically_normal() : (base / fp).lexically_normal();
    };

    const fs::path pack_dir = res_path(p.cfg.pack_dir);
    const fs::path tok_dir = res_path(p.cfg.tokenizer_dir);
    const fs::path native_p = res_path(p.cfg.native_gguf);
    const fs::path ple_p = res_path(p.cfg.ple_gguf);
    const fs::path prof_p = res_path(p.cfg.expert_profile);
    const fs::path m5_gguf_p = res_path(p.cfg.m5_model_gguf);
    const fs::path eng_exe = resolve_engine_exe_for_pack(p.engine_exe, p.cfg, p.root_dir);
    const ModelPackInfo pinfo = classify_model_pack(pack_dir, p.cfg.native_gguf);
    const bool is_m5 = (pinfo.kind == ModelPackKind::Mistral5_Nano) ||
                       (pinfo.kind == ModelPackKind::Unknown && is_m5_config_hint(p.cfg));
    const bool is_mg = !is_m5 && ((pinfo.kind == ModelPackKind::MuseGlimmer_30B) ||
                                  (pinfo.kind == ModelPackKind::Unknown && is_mg_config_hint(p.cfg)));
    if (is_mg) {
        std::error_code mg_ec;
        fs::path mg_model_p = res_path(p.cfg.mg_model_gguf);
        if (mg_model_p.empty() || !fs::is_regular_file(mg_model_p, mg_ec)) {
            if (!pack_dir.empty()) {
                fs::path found = find_mg_gguf_in_dir(pack_dir, p.is_igpu_uma);
                if (!found.empty()) mg_model_p = found;
            }
            if (mg_model_p.empty() || !fs::is_regular_file(mg_model_p, mg_ec)) {
                fs::path def_dir = resolve_mg_default_model_dir();
                if (!def_dir.empty()) {
                    fs::path found = find_mg_gguf_in_dir(def_dir, p.is_igpu_uma);
                    if (!found.empty()) mg_model_p = found;
                }
            }
        }
        std::vector<std::wstring> argv;
        argv.push_back(p.python_exe.wstring());
        argv.push_back(L"-X");
        argv.push_back(L"utf8");
        argv.push_back(L"-u");
        argv.push_back(p.script_path.wstring());
        argv.push_back(L"--engine");
        argv.push_back(eng_exe.wstring());
        argv.push_back(L"--model");
        argv.push_back(mg_model_p.wstring());
        argv.push_back(L"--out");
        argv.push_back(p.output_gguf.wstring());
        argv.push_back(L"--preset");
        argv.push_back(utf8_to_wide(preset));
        if (preset == "custom" && !p.custom_pairs_jsonl.empty()) {
            argv.push_back(L"--pairs");
            argv.push_back(p.custom_pairs_jsonl.wstring());
        }
        argv.push_back(L"--max-rank");
        argv.push_back(L"4");
        argv.push_back(L"--ctx");
        argv.push_back(std::to_wstring(p.max_context > 0 ? p.max_context : 2048));
        if (!mg_model_p.empty() && mg_model_p.has_parent_path()) {
            const fs::path seed_p = (mg_model_p.parent_path() / L"Muse-Glimmer-1.5-30B-refusal-direction.gguf").lexically_normal();
            if (fs::is_regular_file(seed_p, mg_ec)) {
                argv.push_back(L"--seed-gguf");
                argv.push_back(seed_p.wstring());
            }
        }
        return argv;
    }
    const bool is_ds4 = !is_m5 && ((pinfo.kind == ModelPackKind::DeepSeek41_748B) ||
                                   (pinfo.kind == ModelPackKind::Unknown && is_deepseek41_config_hint(p.cfg)));
    const bool is_q4 = !is_m5 && !is_ds4 && ((pinfo.kind == ModelPackKind::Qwen4_35B) ||
                                             (pinfo.kind == ModelPackKind::Unknown && name_is_qwen4_35b(p.cfg.exe + " " + p.cfg.model_name)));

    // Phase XT-9: Resolve missing DS4 pack/mirror/engram paths via inspect_ds4_pack_assets()
    // so GUI folder selection without an explicit prod-architec-x JSON still receives valid companions.
    Ds4AssetStatus ds4_st{};
    fs::path ds4_eff_pack = pack_dir;
    fs::path ds4_eff_mirror = res_path(p.cfg.mirror_experts);
    fs::path ds4_eff_engram = res_path(p.cfg.engram_gguf);
    if (is_ds4) {
        LauncherConfig ds4_cfg = p.cfg;
        ds4_st = inspect_ds4_pack_assets(&ds4_cfg, p.root_dir, 64.0, p.ds4_defaults);
        std::error_code ds4_ec;
        if ((ds4_eff_pack.empty() || !fs::is_directory(ds4_eff_pack, ds4_ec)) && ds4_st.has_pack_dir) {
            ds4_eff_pack = ds4_st.pack_dir;
        }
        if ((ds4_eff_mirror.empty() || !fs::is_regular_file(ds4_eff_mirror, ds4_ec)) && ds4_st.has_mirror_experts) {
            ds4_eff_mirror = ds4_st.mirror_experts;
        }
        if ((ds4_eff_engram.empty() || !fs::is_regular_file(ds4_eff_engram, ds4_ec)) && ds4_st.has_engram_gguf) {
            ds4_eff_engram = ds4_st.engram_gguf;
        }
    }

    const fs::path target_pack_arg = (is_m5 && !m5_gguf_p.empty())
                                         ? m5_gguf_p
                                         : (is_ds4 ? ds4_eff_pack : pack_dir);

    std::vector<std::wstring> argv;
    argv.push_back(p.python_exe.wstring());
    argv.push_back(L"-X");
    argv.push_back(L"utf8");
    argv.push_back(L"-u");
    argv.push_back(p.script_path.wstring());
    argv.push_back(L"--engine");
    argv.push_back(eng_exe.wstring());
    argv.push_back(L"--pack");
    argv.push_back(target_pack_arg.wstring());
    if (!tok_dir.empty()) {
        argv.push_back(L"--tokenizer");
        argv.push_back(tok_dir.wstring());
    }
    if (is_m5) {
        argv.push_back(L"--model-family");
        argv.push_back(L"m5");
    } else if (is_ds4) {
        argv.push_back(L"--model-family");
        argv.push_back(L"ds4");
    }
    argv.push_back(L"--preset");
    argv.push_back(utf8_to_wide(preset));
    if (preset == "custom" && !p.custom_pairs_jsonl.empty()) {
        argv.push_back(L"--pairs");
        argv.push_back(p.custom_pairs_jsonl.wstring());
    }
    argv.push_back(L"--output");
    argv.push_back(p.output_gguf.wstring());
    argv.push_back(L"--max-context");
    argv.push_back(std::to_wstring(p.max_context > 0 ? p.max_context : 2048));

    if (is_m5) {
        const bool is_refusal_or_comp = (preset == "over_refusal" || preset == "composite");
        if (!p.is_igpu_uma) {
            if (is_refusal_or_comp) {
                argv.push_back(L"--tap-rollout");
                argv.push_back(L"24");
                argv.push_back(L"--tap-rollout-thinking");
                argv.push_back(L"96");
                argv.push_back(L"--tap-skip-thinking");
                argv.push_back(L"20");
                argv.push_back(L"--tap-post-think");
                argv.push_back(L"6");
                argv.push_back(L"--rank");
                argv.push_back(L"auto");
                argv.push_back(L"--basis-mode");
                argv.push_back(L"per-block-v4");
                argv.push_back(L"--apply-target");
                argv.push_back(L"branch_writes");
                argv.push_back(L"--pass2-on-policy");
                argv.push_back(L"--max-pairs");
                argv.push_back(std::to_wstring(preset == "composite" ? 24 : 48));
                argv.push_back(L"--max-anchors");
                argv.push_back(L"54");
                argv.push_back(L"--smoke-max-new");
                argv.push_back(L"96");
            } else {
                argv.push_back(L"--probe-tokens");
                argv.push_back(L"4");
                argv.push_back(L"--max-pairs");
                argv.push_back(L"32");
                argv.push_back(L"--max-anchors");
                argv.push_back(L"24");
                argv.push_back(L"--smoke-max-new");
                argv.push_back(L"32");
            }
        } else {
            argv.push_back(L"--probe-tokens");
            argv.push_back(is_refusal_or_comp ? L"12" : L"2");
            if (is_refusal_or_comp) {
                argv.push_back(L"--tap-rollout");
                argv.push_back(L"12");
                argv.push_back(L"--apply-target");
                argv.push_back(L"branch_writes");
                argv.push_back(L"--no-pass2-on-policy");
            }
            argv.push_back(L"--max-pairs");
            argv.push_back(std::to_wstring(preset == "composite" ? 12 : 16));
            argv.push_back(L"--max-anchors");
            argv.push_back(L"16");
            argv.push_back(L"--smoke-max-new");
            argv.push_back(L"48");
        }
        argv.push_back(L"--extra-arg=--trunk-precision");
        argv.push_back(L"--extra-arg=fp8");
        argv.push_back(L"--extra-arg=--vram-min-free-mib");
        argv.push_back(L"--extra-arg=1250");
        std::error_code m5_ec;
        const fs::path pc_p = res_path(p.cfg.pack_cache);
        if (!pc_p.empty() && !p.cfg.m5_pack_cache_disabled && fs::is_regular_file(pc_p, m5_ec)) {
            argv.push_back(L"--extra-arg=--pack-cache");
            argv.push_back(L"--extra-arg=" + pc_p.wstring());
        }
    } else if (is_ds4) {
        auto has_user_extra = [&](std::string_view flag) -> bool {
            for (const auto& a : p.extra_engine_args) {
                if (a == flag) return true;
                if (a.size() > flag.size() && a.compare(0, flag.size(), flag) == 0 && a[flag.size()] == '=') {
                    return true;
                }
            }
            return false;
        };
        argv.push_back(L"--probe-tokens");
        argv.push_back(L"2");
        argv.push_back(L"--max-pairs");
        argv.push_back(std::to_wstring(preset == "composite" ? 8 : 12));
        argv.push_back(L"--max-anchors");
        argv.push_back(L"12");
        argv.push_back(L"--smoke-max-new");
        argv.push_back(L"24");
        if (!ds4_eff_mirror.empty() && !has_user_extra("--mirror-experts")) {
            argv.push_back(L"--extra-arg=--mirror-experts");
            argv.push_back(L"--extra-arg=" + ds4_eff_mirror.wstring());
        }
        if (!ds4_eff_engram.empty() && !has_user_extra("--engram-gguf") && !has_user_extra("--engram")) {
            argv.push_back(L"--extra-arg=--engram-gguf");
            argv.push_back(L"--extra-arg=" + ds4_eff_engram.wstring());
        }
        if (!has_user_extra("--l2-gb")) {
            argv.push_back(L"--extra-arg=--l2-gb");
            argv.push_back(L"--extra-arg=12.0");
        }
        if (!has_user_extra("--engram-lru-mb")) {
            argv.push_back(L"--extra-arg=--engram-lru-mb");
            argv.push_back(L"--extra-arg=256");
        }
        if (!has_user_extra("--no-l1-dynamic-promote") && !has_user_extra("--l1-dynamic-promote")) {
            argv.push_back(L"--extra-arg=--no-l1-dynamic-promote");
        }
        if (!has_user_extra("--no-dspark") && !has_user_extra("--dspark") && !has_user_extra("--dspark-gguf")) {
            argv.push_back(L"--extra-arg=--no-dspark");
        }
        if (!has_user_extra("--vram-reserve-gb") && !has_user_extra("--vram-reserve-mib")) {
            argv.push_back(L"--extra-arg=--vram-reserve-gb");
            argv.push_back(L"--extra-arg=1.2");
        }
        for (const auto& ea : p.extra_engine_args) {
            if (!ea.empty()) {
                argv.push_back(L"--extra-arg=" + utf8_to_wide(ea));
            }
        }
    } else if (p.is_igpu_uma) {
        int mp = p.uma_single_max_pairs;
        if (preset == "composite") mp = p.uma_composite_max_pairs;
        else if (preset == "ja_natural") mp = p.uma_ja_max_pairs;
        mp = std::max(4, mp);
        argv.push_back(L"--probe-tokens");
        argv.push_back(L"1");
        argv.push_back(L"--max-pairs");
        argv.push_back(std::to_wstring(mp));
        argv.push_back(L"--max-anchors");
        argv.push_back(std::to_wstring(std::max(2, p.uma_max_anchors)));
        if (p.uma_tap_chunk_tokens > 0) {
            argv.push_back(L"--tap-chunk-tokens");
            argv.push_back(std::to_wstring(p.uma_tap_chunk_tokens));
        }
        if (p.uma_smoke_max_new > 0) {
            argv.push_back(L"--smoke-max-new");
            argv.push_back(std::to_wstring(p.uma_smoke_max_new));
        }
        argv.push_back(L"--extra-arg=--expert-cache");
        argv.push_back(L"--extra-arg=" + std::to_wstring(std::max(256, p.uma_expert_cache)));
        argv.push_back(L"--extra-arg=--pcie-frac");
        argv.push_back(L"--extra-arg=1.00");
        if (is_q4) {
            argv.push_back(L"--extra-arg=--kv");
            argv.push_back(L"--extra-arg=int8");
        }
    } else {
        argv.push_back(L"--probe-tokens");
        argv.push_back(L"4");
        argv.push_back(L"--max-anchors");
        argv.push_back(std::to_wstring(std::max(2, p.dgpu_max_anchors)));
        argv.push_back(L"--extra-arg=--expert-cache");
        argv.push_back(L"--extra-arg=auto");
        argv.push_back(L"--extra-arg=--pcie-frac");
        argv.push_back(L"--extra-arg=0.00");
    }

    if (!is_m5 && !is_ds4 && !is_mg && !native_p.empty()) {
        argv.push_back(L"--extra-arg=--native");
        argv.push_back(L"--extra-arg=" + native_p.wstring());
    }
    if (!is_m5 && !is_ds4 && !is_mg && !ple_p.empty()) {
        argv.push_back(L"--extra-arg=--ple-gguf");
        argv.push_back(L"--extra-arg=" + ple_p.wstring());
    }
    if (is_q4) {
        argv.push_back(L"--extra-arg=--ple-io");
        argv.push_back(L"--extra-arg=direct");
    }
    std::error_code ec;
    if (is_ds4) {
        fs::path chosen_prof;
        if (!prof_p.empty() && fs::is_regular_file(prof_p, ec)) {
            uint32_t nl = 0, ne = 0;
            if (inspect_expert_profile_dims(prof_p, nl, ne) && nl == 40u && ne == 320u) {
                chosen_prof = prof_p;
            }
        }
        if (chosen_prof.empty() && !ds4_eff_pack.empty()) {
            const fs::path init_prof = (ds4_eff_pack / L"expert-profile-init.bin").lexically_normal();
            uint32_t nl = 0, ne = 0;
            if (fs::is_regular_file(init_prof, ec) &&
                inspect_expert_profile_dims(init_prof, nl, ne) && nl == 40u && ne == 320u) {
                chosen_prof = init_prof;
            }
        }
        if (!chosen_prof.empty()) {
            argv.push_back(L"--extra-arg=--expert-profile");
            argv.push_back(L"--extra-arg=" + chosen_prof.wstring());
        }
    } else if (!prof_p.empty() && fs::is_regular_file(prof_p, ec)) {
        argv.push_back(L"--extra-arg=--expert-profile");
        argv.push_back(L"--extra-arg=" + prof_p.wstring());
    }
    return argv;
}

// Delete "<output>.gguf.part" left behind by an interrupted or failed calibration run.
inline bool cleanup_cvec_part_file(const fs::path& output_gguf) {
    if (output_gguf.empty()) return false;
    const fs::path part(output_gguf.wstring() + L".part");
    std::error_code ec;
    if (fs::exists(part, ec)) {
        return fs::remove(part, ec);
    }
    return false;
}

// Validate Control Vector GGUF dimension & layer bounds against the active model pack before launch.
inline bool validate_cvec_gguf_for_pack(const LauncherConfig& cfg,
                                        const fs::path& root,
                                        std::string* err_out = nullptr) {
    if (!cfg.cvec_enabled || cfg.cvec_path.empty()) return true;

    fs::path pdir;
    if (!cfg.pack_dir.empty()) {
        pdir = fs::path(utf8_to_wide(cfg.pack_dir));
        if (!pdir.is_absolute()) {
            fs::path base = cfg.cwd.empty() ? root : fs::path(utf8_to_wide(cfg.cwd));
            if (!base.is_absolute()) base = root / base;
            pdir = (base / pdir).lexically_normal();
        }
    }
    const ModelPackInfo pinfo = classify_model_pack(pdir, cfg.native_gguf);
    ModelCvecExpectation exp = expected_cvec_for_pack(pinfo.kind);
    if (exp.expected_dim == 0 && is_m5_config_hint(cfg)) {
        exp = expected_cvec_for_pack(ModelPackKind::Mistral5_Nano);
    } else if (exp.expected_dim == 0 && is_mg_config_hint(cfg)) {
        exp = expected_cvec_for_pack(ModelPackKind::MuseGlimmer_30B);
    } else if (exp.expected_dim == 0 && is_deepseek41_config_hint(cfg)) {
        exp = expected_cvec_for_pack(ModelPackKind::DeepSeek41_748B);
    } else if (exp.expected_dim == 0 && name_is_qwen4_35b(cfg.exe + " " + cfg.model_name)) {
        exp = expected_cvec_for_pack(ModelPackKind::Qwen4_35B);
    }
    if (pinfo.kind == ModelPackKind::Mistral5_Nano || is_m5_config_hint(cfg)) {
        fs::path m5_gg;
        if (!cfg.m5_model_gguf.empty()) {
            fs::path cand(utf8_to_wide(cfg.m5_model_gguf));
            if (!cand.is_absolute()) {
                fs::path base = cfg.cwd.empty() ? root : fs::path(utf8_to_wide(cfg.cwd));
                if (!base.is_absolute()) base = root / base;
                cand = (base / cand).lexically_normal();
            }
            m5_gg = cand;
        } else if (!pdir.empty()) {
            m5_gg = find_m5_gguf_in_dir(pdir);
        }
        const int gg_layers = inspect_model_gguf_trunk_layers(m5_gg);
        if (gg_layers > 0) {
            exp.n_layers = gg_layers;
            exp.default_end = std::max(exp.default_start, gg_layers - 2);
        }
    }

    if (cfg.cvec_layer_start < 0 || cfg.cvec_layer_end < cfg.cvec_layer_start) {
        if (err_out) {
            *err_out = "Control Vector の適用層範囲が不正です (" +
                       std::to_string(cfg.cvec_layer_start) + ".." + std::to_string(cfg.cvec_layer_end) + ")";
        }
        return false;
    }
    if (exp.n_layers > 0 && (cfg.cvec_layer_start >= exp.n_layers || cfg.cvec_layer_end >= exp.n_layers)) {
        if (err_out) {
            *err_out = "Control Vector の適用層範囲 (" + std::to_string(cfg.cvec_layer_start) + ".." +
                       std::to_string(cfg.cvec_layer_end) +
                       ") が対象モデルの層範囲 (0.." + std::to_string(exp.n_layers - 1) +
                       ", 推奨 " + std::to_string(exp.default_start) + ".." + std::to_string(exp.default_end) +
                       ") を超えています";
        }
        return false;
    }

    fs::path cvp(utf8_to_wide(cfg.cvec_path));
    if (!cvp.is_absolute()) {
        fs::path base = cfg.cwd.empty() ? root : fs::path(utf8_to_wide(cfg.cwd));
        if (!base.is_absolute()) base = root / base;
        cvp = (base / cvp).lexically_normal();
    }
    std::error_code ec;
    if (!fs::is_regular_file(cvp, ec)) {
        if (err_out) *err_out = "Control Vector ファイルが見つかりません: " + cfg.cvec_path;
        return false;
    }
    const CvecGgufInspectResult insp = inspect_cvec_gguf_header(cvp);
    if (!insp.ok) {
        if (err_out) *err_out = insp.error;
        return false;
    }
    if (exp.expected_dim > 0 && insp.dim != exp.expected_dim) {
        if (err_out) {
            *err_out = "Control Vector の埋め込み次元がモデルと一致しません (モデル期待値: 1D [" +
                       std::to_string(exp.expected_dim) + "], GGUF 実測: 1D [" +
                       std::to_string(insp.dim) + "])";
        }
        return false;
    }
    return true;
}

// True if model_name is empty or one of the launcher's own auto-generated names (safe to overwrite).
inline bool is_auto_managed_model_name(std::string_view name) {
    if (name.empty()) return true;
    const std::string low = to_lower_ascii(std::string(name));
    // "xe-strata-" is the pre-1.2.0 auto name: still recognized so old configs upgrade to "architec-*" on pack switch.
    for (const char* pre : {"architec-", "xe-strata-", "qwen3.8-flash-next", "qwen4-35b-a3b", "deepseek-v4.1", "mistral-5", "nemochonk"}) {
        if (low.rfind(pre, 0) == 0) return true;
    }
    return low == "ud-iq4-xs" || low == "iq3-s" || low == "iq3-s43" || low == "gsq-rco-iq3-s" ||
           low == "gyro-m" || low == "gyro-m-tq2-0" || low == "qwen4" || low == "qwen4-35b-a3b" || low == "default";
}

// Locate the single Gyro-M .gguf (the only .gguf in its model directory) under candidate model roots.
inline fs::path find_gyro_m_single_gguf(const fs::path& pack_dir,
                                        const LauncherConfig& cfg,
                                        const fs::path& root,
                                        const fs::path& models_root = {}) {
    std::vector<fs::path> search_roots;
    if (!models_root.empty()) {
        search_roots.push_back(models_root);
        if (models_root.has_parent_path()) search_roots.push_back(models_root.parent_path() / L"models");
    }
    search_roots.push_back(root / L"models");
    if (!cfg.native_gguf.empty()) {
        fs::path np(utf8_to_wide(cfg.native_gguf));
        if (np.has_parent_path()) {
            search_roots.push_back(np.parent_path());
            if (np.parent_path().has_parent_path()) search_roots.push_back(np.parent_path().parent_path());
        }
    }
    if (pack_dir.has_parent_path()) {
        search_roots.push_back(pack_dir.parent_path());
        if (pack_dir.parent_path().has_parent_path()) {
            search_roots.push_back(pack_dir.parent_path().parent_path());
            search_roots.push_back(pack_dir.parent_path().parent_path() / L"models");
        }
    }
    search_roots.push_back(root / L"data" / L"models");

    std::error_code ec;
    auto single_gyro_in = [&](const fs::path& dir) -> fs::path {
        std::vector<fs::path> matches;
        const bool dir_gyro = name_is_gyro_m(wide_to_utf8(dir.filename().wstring()));
        size_t total = 0;
        for (const auto& e : fs::directory_iterator(dir, ec)) {
            if (!e.is_regular_file(ec)) continue;
            std::wstring ext = e.path().extension().wstring();
            for (auto& c : ext) c = static_cast<wchar_t>(::towlower(c));
            if (ext != L".gguf") continue;
            ++total;
            if (name_is_gyro_m(wide_to_utf8(e.path().filename().wstring())) || dir_gyro) {
                matches.push_back(e.path().lexically_normal());
            }
        }
        if (matches.size() == 1 && (!dir_gyro || total == 1)) return matches.front();
        return {};
    };
    for (const auto& sr : search_roots) {
        if (!fs::is_directory(sr, ec)) continue;
        if (auto f = single_gyro_in(sr); !f.empty()) return f;
        for (const auto& sub : fs::directory_iterator(sr, ec)) {
            if (!sub.is_directory(ec)) continue;
            if (auto f = single_gyro_in(sub.path()); !f.empty()) return f;
        }
    }
    return {};
}

// Validate the Adaptive Looped sidecar selection. Disabled config always passes.
// Relative paths resolve against cfg.cwd (then `root` if given).
inline bool validate_loop_adapter_for_pack(const LauncherConfig& cfg, std::string& err,
                                           const fs::path& root = {}) {
    if (cfg.loop_adapter.empty() || normalize_loop_mode(cfg.loop_mode) == "off") return true;
    if (classify_model_pack(fs::path(utf8_to_wide(cfg.pack_dir)), cfg.native_gguf).kind !=
        ModelPackKind::Qwen4_35B) {
        err = "Adaptive Loop is only supported for Qwen4-35B-A3B packs";
        return false;
    }
    fs::path ap(utf8_to_wide(cfg.loop_adapter));
    if (!ap.is_absolute()) {
        fs::path base = cfg.cwd.empty() ? root : fs::path(utf8_to_wide(cfg.cwd));
        if (!base.is_absolute() && !root.empty()) base = root / base;
        ap = (base / ap).lexically_normal();
    }
    std::error_code ec;
    if (fs::is_directory(ap, ec)) ap /= L"loop_sidecar.safetensors";
    if (!fs::is_regular_file(ap, ec)) {
        err = "loop adapter not found: " + wide_to_utf8(ap.wstring());
        return false;
    }
    return true;
}

// Infer served model name from pack identity. Empty string = leave unchanged.
inline std::string infer_model_name_for_pack(const fs::path& pdir,
                                             const std::string& native_gguf,
                                             const std::string& shard0_name) {
    const std::string combined = to_lower_ascii(
        wide_to_utf8(pdir.filename().wstring()) + " " +
        wide_to_utf8(pdir.wstring()) + " " +
        wide_to_utf8(fs::path(utf8_to_wide(native_gguf)).filename().wstring()) + " " + shard0_name);
    auto has = [&](const char* s) { return combined.find(s) != std::string::npos; };
    if (is_valid_m5_model_path(pdir) || name_is_mistral5_nano(combined)) return "architec-m5-nemochonk";
    if (is_valid_mg_model_path(pdir) || name_is_muse_glimmer(combined)) return "architec-mg-30b";
    if (pack_dir_is_deepseek41_manifest(pdir) || name_is_deepseek41_748b(combined)) return "architec-x-deepseek41";
    if (name_is_gyro_m(combined)) return "architec-gyro-m";
    if (name_is_qwen4_35b(combined)) {
        if (has("ud-iq4_xs") || has("ud_iq4_xs") || has("ud-iq4-xs") || has("iq4_xs") || has("iq4-xs")) {
            return "architec-qwen4-35b-a3b-small";
        }
        return "architec-qwen4-35b-a3b";
    }
    if (has("ud-iq4_xs") || has("ud_iq4_xs") || has("ud-iq4-xs") || has("iq4_xs") || has("iq4-xs")) {
        if (name_is_abliterated(combined)) return "architec-ud-iq4-xs-abl";
        return "architec-ud-iq4-xs";
    }
    if (!has("iq3_xxs") && !has("iq3-xxs") &&
        (has("gsq_rco_iq3_s") || has("gsq-rco-iq3_s") || has("gsq-rco-iq3-s") || has("iq3_s") || has("iq3-s"))) {
        return "architec-iq3-s";
    }
    return "";
}

// When the user switches model pack (e.g. iq3_s_abl -> iq3_s43), automatically synchronize:
//  - tokenizer (<pack>/tokenizer if present)
//  - --native, --ple-gguf, and vision.model (resolved via <pack>/experts.bin.src.json shards[0..1])
// Returns true if any companion field was updated.
inline bool sync_pack_companions(LauncherConfig& cfg,
                                 const fs::path& root,
                                 std::vector<std::string>* notes_out = nullptr,
                                 const fs::path& models_root = {},
                                 const M5DefaultAssetPaths& m5_defs = M5DefaultAssetPaths{},
                                 const MgDefaultAssetPaths& mg_defs = MgDefaultAssetPaths{},
                                 bool prefer_uma_compact = false) {
    if (cfg.pack_dir.empty()) {
        if (is_m5_config_hint(cfg)) {
            const fs::path def_m5 = resolve_m5_default_model_dir(m5_defs);
            if (!def_m5.empty()) {
                cfg.pack_dir = wide_to_utf8(def_m5.wstring());
            } else {
                return false;
            }
        } else if (is_mg_config_hint(cfg)) {
            const fs::path def_mg = resolve_mg_default_model_dir(mg_defs);
            if (!def_mg.empty()) {
                cfg.pack_dir = wide_to_utf8(def_mg.wstring());
            } else {
                return false;
            }
        } else {
            return false;
        }
    }
    fs::path pdir(utf8_to_wide(cfg.pack_dir));
    if (!pdir.is_absolute()) {
        fs::path base = cfg.cwd.empty() ? root : fs::path(utf8_to_wide(cfg.cwd));
        if (!base.is_absolute()) base = root / base;
        pdir = (base / pdir).lexically_normal();
    }
    std::error_code ec;
    bool changed = false;
    std::string shard0_name;
    fs::path g0_found;
    size_t shard_count = 0;

    fs::path tok_dir = pdir / L"tokenizer";
    if (fs::is_directory(tok_dir, ec)) {
        std::string tok_u8 = wide_to_utf8(tok_dir.wstring());
        if (cfg.tokenizer_dir != tok_u8) {
            cfg.tokenizer_dir = tok_u8;
            changed = true;
            if (notes_out) notes_out->push_back("tokenizer -> " + tok_u8);
        }
    }

    fs::path src_json = pdir / L"experts.bin.src.json";
    if (fs::is_regular_file(src_json, ec)) {
        std::ifstream ifs(src_json, std::ios::binary);
        if (ifs) {
            std::string body((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            JsonValue doc;
            if (parse_json(body, doc) && doc.is_object()) {
                if (auto* shards = doc.find("shards"); shards && shards->is_array() && !shards->aval.empty()) {
                    if (auto* n0 = shards->aval[0].find("name"); n0 && n0->is_string()) {
                        shard0_name = n0->sval;
                        shard_count = shards->aval.size();
                        fs::path g0 = find_shard_gguf(n0->sval, pdir, cfg, root, models_root);
                        g0_found = g0;
                        if (!g0.empty()) {
                            std::string g0_u8 = wide_to_utf8(g0.wstring());
                            if (cfg.native_gguf != g0_u8) {
                                cfg.native_gguf = g0_u8;
                                changed = true;
                                if (notes_out) notes_out->push_back("--native -> " + g0_u8);
                            }
                            if (!cfg.vision_model.empty() && cfg.vision_model != g0_u8) {
                                cfg.vision_model = g0_u8;
                                changed = true;
                                if (notes_out) notes_out->push_back("vision.model -> " + g0_u8);
                            }
                        }
                    }
                    if (shards->aval.size() >= 2) {
                        if (auto* nlast = shards->aval.back().find("name"); nlast && nlast->is_string()) {
                            fs::path g1 = find_shard_gguf(nlast->sval, pdir, cfg, root, models_root);
                            if (!g1.empty()) {
                                std::string g1_u8 = wide_to_utf8(g1.wstring());
                                if (cfg.ple_gguf != g1_u8) {
                                    cfg.ple_gguf = g1_u8;
                                    changed = true;
                                    if (notes_out) notes_out->push_back("--ple-gguf -> " + g1_u8);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // v1.4.0 Gyro-M: single .gguf carries both experts and embedded 51B Engram PLE -> sync --native AND --ple-gguf.
    const bool gyro_pack = detect_gyro_m_pack(pdir).is_gyro_m;
    if (gyro_pack) {
        fs::path gg;
        if (!g0_found.empty() && shard_count == 1) {
            gg = g0_found;
        } else if (!cfg.native_gguf.empty()) {
            fs::path np(utf8_to_wide(cfg.native_gguf));
            if (name_is_gyro_m(wide_to_utf8(np.filename().wstring())) && fs::is_regular_file(np, ec)) gg = np;
        }
        if (gg.empty()) gg = find_gyro_m_single_gguf(pdir, cfg, root, models_root);
        if (!gg.empty()) {
            const std::string gg_u8 = wide_to_utf8(gg.wstring());
            if (cfg.native_gguf != gg_u8) {
                cfg.native_gguf = gg_u8;
                changed = true;
                if (notes_out) notes_out->push_back("--native -> " + gg_u8);
            }
            if (cfg.ple_gguf != gg_u8) {
                cfg.ple_gguf = gg_u8;
                changed = true;
                if (notes_out) notes_out->push_back("--ple-gguf -> " + gg_u8);
            }
            if (!cfg.vision_model.empty() && cfg.vision_model != gg_u8) {
                cfg.vision_model = gg_u8;
                changed = true;
                if (notes_out) notes_out->push_back("vision.model -> " + gg_u8);
            }
        }
    }

    if (classify_model_pack(pdir, cfg.native_gguf).kind != ModelPackKind::Qwen4_35B &&
        normalize_loop_mode(cfg.loop_mode) != "off") {
        cfg.loop_mode = "off";
        changed = true;
        if (notes_out) notes_out->push_back("loop_mode -> off (non-Qwen4 pack)");
    }

    {
        const std::string inferred = infer_model_name_for_pack(pdir, cfg.native_gguf, shard0_name);
        if (!inferred.empty() && is_auto_managed_model_name(cfg.model_name) && cfg.model_name != inferred) {
            cfg.model_name = inferred;
            changed = true;
            if (notes_out) notes_out->push_back("model_name -> " + inferred);
        }
        if (inferred == "architec-gyro-m" && to_lower_ascii(cfg.expert_cache) != "auto") {
            cfg.expert_cache = "auto";
            changed = true;
            if (notes_out) notes_out->push_back("--expert-cache -> auto");
        }
        if (inferred.rfind("architec-ud-iq4-xs", 0) == 0 && !cfg.expert_cache.empty() &&
            to_lower_ascii(cfg.expert_cache) != "auto") {
            cfg.expert_cache = "auto";
            changed = true;
            if (notes_out) notes_out->push_back("--expert-cache -> auto");
        }
        const ModelPackKind pk_kind = classify_model_pack(pdir, cfg.native_gguf).kind;
        const bool is_m5_pack =
            (pk_kind == ModelPackKind::Mistral5_Nano) || (inferred == "architec-m5-nemochonk");
        const bool is_mg_pack =
            !is_m5_pack &&
            ((pk_kind == ModelPackKind::MuseGlimmer_30B) || (inferred == "architec-mg-30b"));
        const bool is_ds4_pack =
            !is_m5_pack && !is_mg_pack &&
            ((pk_kind == ModelPackKind::DeepSeek41_748B) || (inferred == "architec-x-deepseek41"));
        const bool is_q4_pack =
            !is_m5_pack && !is_mg_pack && !is_ds4_pack &&
            ((pk_kind == ModelPackKind::Qwen4_35B) ||
             (inferred.rfind("architec-qwen4-35b-a3b", 0) == 0));
        const fs::path base_dir = [&]() {
            if (cfg.cwd.empty()) return root;
            fs::path b(utf8_to_wide(cfg.cwd));
            return b.is_absolute() ? b : (root / b);
        }();
        auto resolve_cfg_path = [&](const std::string& p_u8) -> fs::path {
            if (p_u8.empty()) return {};
            fs::path fp(utf8_to_wide(p_u8));
            return fp.is_absolute() ? fp : (base_dir / fp).lexically_normal();
        };
        auto find_mmproj = [&](bool want_q4) -> fs::path {
            std::vector<fs::path> vdirs;
            if (!cfg.vision_mmproj.empty()) {
                fs::path cur = resolve_cfg_path(cfg.vision_mmproj);
                if (cur.has_parent_path()) vdirs.push_back(cur.parent_path());
            }
            if (!models_root.empty()) vdirs.push_back(models_root / L"vision");
            vdirs.push_back(base_dir / L"models" / L"vision");
            vdirs.push_back(root / L"models" / L"vision");
            fs::path fallback;
            for (const auto& vd : vdirs) {
                if (!fs::is_directory(vd, ec)) continue;
                for (const auto& e : fs::directory_iterator(vd, ec)) {
                    if (!e.is_regular_file(ec)) continue;
                    const std::string fn = to_lower_ascii(wide_to_utf8(e.path().filename().wstring()));
                    if (fn.rfind("mmproj", 0) != 0 || fn.size() < 6 || fn.substr(fn.size() - 5) != ".gguf") continue;
                    const bool has_q4 = (fn.find("qwen4") != std::string::npos);
                    if (want_q4 != has_q4) continue;
                    if (fn.find("q8_0") != std::string::npos) return e.path().lexically_normal();
                    if (fallback.empty()) fallback = e.path().lexically_normal();
                }
            }
            return fallback;
        };
        auto find_expert_profile = [&](uint32_t want_layers, uint32_t want_experts,
                                       const std::vector<std::wstring>& names) -> fs::path {
            std::vector<fs::path> ddirs;
            if (!cfg.expert_profile.empty()) {
                fs::path cur = resolve_cfg_path(cfg.expert_profile);
                if (cur.has_parent_path()) ddirs.push_back(cur.parent_path());
            }
            if (!cfg.expert_profile_save.empty()) {
                fs::path cur = resolve_cfg_path(cfg.expert_profile_save);
                if (cur.has_parent_path()) ddirs.push_back(cur.parent_path());
            }
            ddirs.push_back(base_dir / L"data");
            ddirs.push_back(root / L"data");
            for (const auto& dd : ddirs) {
                if (!fs::is_directory(dd, ec)) continue;
                for (const auto& nm : names) {
                    fs::path cand = (dd / nm).lexically_normal();
                    uint32_t nl = 0, ne = 0;
                    if (inspect_expert_profile_dims(cand, nl, ne) && nl == want_layers && ne == want_experts) {
                        return cand;
                    }
                }
            }
            return {};
        };

        if (is_m5_pack) {
            // ArcHitecture-M5 (Mistral 5 Nano Preview MXFP4):
            //  - Direct 2-shard/single-file GGUF (--model) + optional fast-load --pack-cache
            //  - Text-only (Vision unsupported), Language Guard unsupported (forced OFF)
            //  - 3072d 3-stream Rank-2 Control Vector supported (40L: 0..39, default L4..38), default OFF
            //  - 2-tier Personal -> Factory (assets/m5-expert-profile-factory.json) expert profile
            if (cfg.protocol != "mistral5") {
                cfg.protocol = "mistral5";
                if (cfg.cvec_enabled) {
                    cfg.cvec_enabled = false;
                    cfg.cvec_use_preset = false;
                    if (notes_out) notes_out->push_back("control_vector -> off (reset on switch to 3072d)");
                }
                changed = true;
                if (notes_out) notes_out->push_back("protocol -> mistral5");
            }
            if (cfg.keepwarm_s == 0.0) {
                cfg.keepwarm_s = 25.0;
                changed = true;
            }
            cfg.pack_flag_uses_pack_dir = false;
            if (cfg.lang_guard_enabled || cfg.lang_guard_mode != "off") {
                cfg.lang_guard_enabled = false;
                cfg.lang_guard_mode = "off";
                changed = true;
                if (notes_out) notes_out->push_back("lang_guard -> off (M5 native)");
            }
            if (normalize_loop_mode(cfg.loop_mode) != "off" || !cfg.loop_adapter.empty()) {
                cfg.loop_mode = "off";
                cfg.loop_adapter.clear();
                changed = true;
                if (notes_out) notes_out->push_back("loop_mode -> off (ArcHitecture-M5 ineligible)");
            }
            int m5_trunk_layers = 40;
            {
                fs::path m5_gg;
                if (!cfg.m5_model_gguf.empty()) {
                    m5_gg = fs::path(utf8_to_wide(cfg.m5_model_gguf));
                    if (!m5_gg.is_absolute()) {
                        fs::path cbase = cfg.cwd.empty() ? root : fs::path(utf8_to_wide(cfg.cwd));
                        if (!cbase.is_absolute()) cbase = root / cbase;
                        m5_gg = (cbase / m5_gg).lexically_normal();
                    }
                } else if (!pdir.empty()) {
                    m5_gg = find_m5_gguf_in_dir(pdir);
                }
                const int gl = inspect_model_gguf_trunk_layers(m5_gg);
                if (gl > 0) m5_trunk_layers = gl;
            }
            const int m5_def_end = std::max(1, m5_trunk_layers - 1);
            if (cfg.cvec_layer_end >= m5_trunk_layers) {
                cfg.cvec_layer_end = m5_def_end;
                changed = true;
                if (notes_out) {
                    notes_out->push_back("cvec_layers -> 1.." + std::to_string(m5_def_end) +
                                         " (Mistral 5 Nano " + std::to_string(m5_trunk_layers) + "L)");
                }
            }
            if (!cfg.vision_exe.empty() || !cfg.vision_model.empty() || !cfg.vision_mmproj.empty()) {
                cfg.vision_model.clear();
                cfg.vision_mmproj.clear();
                changed = true;
                if (notes_out) notes_out->push_back("vision -> disabled (M5 text-only)");
            }
            if (!cfg.exe.empty()) {
                fs::path exep(utf8_to_wide(cfg.exe));
                const std::string fn = to_lower_ascii(wide_to_utf8(exep.filename().wstring()));
                if (fn == "architec.exe" || fn == "architec-q4.exe" || fn == "architec-ds4.exe" || fn == "architec-mg.exe") {
                    fs::path sib = exep.parent_path() / L"architec-m5.exe";
                    fs::path probe = sib.is_absolute() ? sib : (root / sib);
                    if (fs::is_regular_file(probe, ec)) {
                        cfg.exe = wide_to_utf8(sib.wstring());
                        changed = true;
                        if (notes_out) notes_out->push_back("exe -> " + cfg.exe);
                    }
                }
            }
            fs::path m5_gguf = find_m5_gguf_in_dir(pdir);
            if (m5_gguf.empty()) {
                const fs::path def_m5 = resolve_m5_default_model_dir(m5_defs);
                if (!def_m5.empty()) {
                    pdir = def_m5;
                    const std::string pdir_u8 = wide_to_utf8(pdir.wstring());
                    if (cfg.pack_dir != pdir_u8) {
                        cfg.pack_dir = pdir_u8;
                        changed = true;
                        if (notes_out) notes_out->push_back("pack_dir -> " + pdir_u8);
                    }
                    m5_gguf = find_m5_gguf_in_dir(pdir);
                }
            }
            if (!m5_gguf.empty()) {
                const std::string mg_u8 = wide_to_utf8(m5_gguf.wstring());
                if (cfg.m5_model_gguf != mg_u8) {
                    cfg.m5_model_gguf = mg_u8;
                    changed = true;
                    if (notes_out) notes_out->push_back("--model -> " + mg_u8);
                }
            }
            const fs::path m5_dir = (!m5_gguf.empty() && m5_gguf.has_parent_path()) ? m5_gguf.parent_path() : pdir;
            if (!m5_dir.empty()) {
                const fs::path m5_tok = (m5_dir / L"tokenizer").lexically_normal();
                if (fs::is_directory(m5_tok, ec)) {
                    const std::string tok_u8 = wide_to_utf8(m5_tok.wstring());
                    if (cfg.tokenizer_dir != tok_u8) {
                        cfg.tokenizer_dir = tok_u8;
                        changed = true;
                        if (notes_out) notes_out->push_back("tokenizer -> " + tok_u8);
                    }
                }
            }
            const M5ExpertProfileResolution ep_res = resolve_m5_expert_profile(cfg, m5_dir, root);
            if (!ep_res.path.empty()) {
                const std::string ep_u8 = wide_to_utf8(ep_res.path.wstring());
                if (cfg.expert_profile != ep_u8) {
                    cfg.expert_profile = ep_u8;
                    cfg.expert_profile_cleared = false;
                    changed = true;
                    if (notes_out) {
                        notes_out->push_back(std::string("--expert-profile -> ") + ep_u8 +
                                             (ep_res.is_personal ? " [Personal]" : " [Factory]"));
                    }
                }
            } else if (!cfg.expert_profile.empty() && !inspect_m5_expert_profile_json(resolve_cfg_path(cfg.expert_profile))) {
                cfg.expert_profile.clear();
                cfg.expert_profile_cleared = true;
                changed = true;
                if (notes_out) notes_out->push_back("--expert-profile -> cleared (non-M5 profile)");
            }
            if (!cfg.m5_pack_cache_disabled && !m5_dir.empty()) {
                const fs::path cand_pc = (m5_dir / L"m5_v3_fastload.pack").lexically_normal();
                const bool exists_pc = fs::is_regular_file(cand_pc, ec);
                double free_gib = 0.0;
                bool drv_ok = false;
                if (!exists_pc) {
                    std::error_code sp_ec;
                    fs::path probe = m5_dir;
                    while (!probe.empty() && !fs::is_directory(probe, sp_ec)) {
                        fs::path par = probe.parent_path();
                        if (par == probe) break;
                        probe = par;
                    }
                    if (!probe.empty()) {
                        const auto si = fs::space(probe, sp_ec);
                        if (!sp_ec) {
                            free_gib = static_cast<double>(si.available) / static_cast<double>(kGiB);
                            drv_ok = true;
                        }
                    }
                }
                const M5PackCacheDecision pc_dec =
                    evaluate_m5_pack_cache_policy(m5_dir, cfg.m5_pack_cache_disabled, exists_pc, drv_ok, false, free_gib);
                if (pc_dec.use_pack_cache) {
                    const std::string pc_u8 = wide_to_utf8(pc_dec.cache_path.wstring());
                    if (cfg.pack_cache != pc_u8) {
                        cfg.pack_cache = pc_u8;
                        changed = true;
                        if (notes_out) notes_out->push_back("--pack-cache -> " + pc_u8);
                    }
                } else if (!cfg.pack_cache.empty()) {
                    cfg.pack_cache.clear();
                    changed = true;
                    if (notes_out) notes_out->push_back("--pack-cache -> disabled (" + pc_dec.reason_ja + ")");
                }
            } else if (cfg.m5_pack_cache_disabled && !cfg.pack_cache.empty()) {
                cfg.pack_cache.clear();
                changed = true;
                if (notes_out) notes_out->push_back("--pack-cache -> cleared (user disabled)");
            }
            if (cfg.max_context > 32768 || cfg.max_context <= 0) {
                cfg.max_context = 32768;
                changed = true;
                if (notes_out) notes_out->push_back("--max-context -> 32768 (M5 default)");
            }
            if (!cfg.has_default_temperature) {
                cfg.has_default_temperature = true;
                cfg.default_temperature = 1.0;
                changed = true;
                if (notes_out) notes_out->push_back("default_temperature -> 1.0 (M5 default)");
            }
            if (cfg.ready_timeout_s < 360) {
                cfg.ready_timeout_s = 900;
                changed = true;
            }
        } else if (is_mg_pack) {
            // ArcHitecture-MG (Meta Muse Glimmer 1.5 30B Dense + BF16 ViT-G/14 Vision + DFlash-2 M=8 + 6656d Dual-Mode CVec)
            if (cfg.protocol != "muse_glimmer") {
                cfg.protocol = "muse_glimmer";
                changed = true;
                if (notes_out) notes_out->push_back("protocol -> muse_glimmer");
            }
            if (cfg.keepwarm_s == 0.0) {
                cfg.keepwarm_s = 25.0;
                changed = true;
            }
            cfg.pack_flag_uses_pack_dir = false;
            cfg.has_ds4_speed_mode = false;
            cfg.has_m5_behavior_profile = false;
            if (cfg.lang_guard_enabled || cfg.lang_guard_mode != "off") {
                cfg.lang_guard_enabled = false;
                cfg.lang_guard_mode = "off";
                changed = true;
                if (notes_out) notes_out->push_back("lang_guard -> off (MG native)");
            }
            if (normalize_loop_mode(cfg.loop_mode) != "off" || !cfg.loop_adapter.empty()) {
                cfg.loop_mode = "off";
                cfg.loop_adapter.clear();
                changed = true;
            }
            if (!cfg.vision_exe.empty() || !cfg.vision_model.empty() || !cfg.vision_mmproj.empty()) {
                cfg.vision_exe.clear();
                cfg.vision_model.clear();
                cfg.vision_mmproj.clear();
                changed = true;
                if (notes_out) notes_out->push_back("vision -> in-engine mmproj (MG)");
            }
            if (!cfg.tokenizer_dir.empty()) {
                cfg.tokenizer_dir.clear();
                changed = true;
            }
            if (!cfg.exe.empty()) {
                fs::path exep(utf8_to_wide(cfg.exe));
                const std::string fn = to_lower_ascii(wide_to_utf8(exep.filename().wstring()));
                if (fn == "architec.exe" || fn == "architec-q4.exe" || fn == "architec-ds4.exe" || fn == "architec-m5.exe") {
                    fs::path sib = exep.parent_path() / L"architec-mg.exe";
                    fs::path probe = sib.is_absolute() ? sib : (root / sib);
                    if (fs::is_regular_file(probe, ec)) {
                        cfg.exe = wide_to_utf8(sib.wstring());
                        changed = true;
                        if (notes_out) notes_out->push_back("exe -> " + cfg.exe);
                    }
                }
            }
            fs::path mg_gguf = find_mg_gguf_in_dir(pdir, prefer_uma_compact);
            if (mg_gguf.empty()) {
                const fs::path def_mg = resolve_mg_default_model_dir(mg_defs);
                if (!def_mg.empty()) {
                    pdir = def_mg;
                    const std::string pdir_u8 = wide_to_utf8(pdir.wstring());
                    if (cfg.pack_dir != pdir_u8) {
                        cfg.pack_dir = pdir_u8;
                        changed = true;
                    }
                    mg_gguf = find_mg_gguf_in_dir(pdir, prefer_uma_compact);
                }
            }
            if (!mg_gguf.empty()) {
                const std::string mg_u8 = wide_to_utf8(mg_gguf.wstring());
                if (cfg.mg_model_gguf != mg_u8) {
                    cfg.mg_model_gguf = mg_u8;
                    changed = true;
                    if (notes_out) notes_out->push_back("model -> " + mg_u8);
                }
            }
            const fs::path mg_dir = (!mg_gguf.empty() && mg_gguf.has_parent_path()) ? mg_gguf.parent_path() : pdir;
            if (!mg_dir.empty()) {
                const std::string mgd_u8 = wide_to_utf8(mg_dir.wstring());
                if (cfg.mg_cvec_dir != mgd_u8) {
                    cfg.mg_cvec_dir = mgd_u8;
                    changed = true;
                }
                const fs::path mm = find_mg_companion_gguf_in_dir(mg_dir, "mmproj");
                if (!mm.empty()) {
                    const std::string mm_u8 = wide_to_utf8(mm.wstring());
                    if (cfg.mg_mmproj_gguf != mm_u8) {
                        cfg.mg_mmproj_gguf = mm_u8;
                        changed = true;
                        if (notes_out) notes_out->push_back("mmproj -> " + mm_u8);
                    }
                }
                const fs::path df = find_mg_companion_gguf_in_dir(mg_dir, "dflash");
                if (!df.empty()) {
                    const std::string df_u8 = wide_to_utf8(df.wstring());
                    if (cfg.mg_dflash_gguf != df_u8) {
                        cfg.mg_dflash_gguf = df_u8;
                        changed = true;
                        if (notes_out) notes_out->push_back("dflash -> " + df_u8);
                    }
                }
            }
            if (cfg.mg_draft_gear.empty()) {
                cfg.mg_draft_gear = "auto";
                changed = true;
            }
            if (cfg.mg_image_max_tokens <= 0) {
                cfg.mg_image_max_tokens = 4096;
                changed = true;
            }
            if (cfg.max_context > 32768 || cfg.max_context <= 0) {
                cfg.max_context = 32768;
                changed = true;
                if (notes_out) notes_out->push_back("max_context -> 32768 (MG default)");
            }
            if (!cfg.has_default_temperature) {
                cfg.has_default_temperature = true;
                cfg.default_temperature = 1.0;
                changed = true;
            }
        } else if (is_ds4_pack) {
            // ArcHitecture-X (DeepSeek-V4.1-Flash-1214 748B):
            //  - Built-in ServeEvictionGuard -> keepwarm_s = 0 (never wake NVMe with 40-layer dummy decode)
            //  - 5120d Control Vector is supported (40L -> clamp layer_end to 36); default stays OFF
            //  - Adaptive Loop (Qwen4-only) forced OFF
            //  - Resolve architec-ds4.exe & architec-ds4-vision.exe
            if (cfg.keepwarm_s != 0.0) {
                cfg.keepwarm_s = 0.0;
                changed = true;
                if (notes_out) notes_out->push_back("keepwarm -> 0 (ArcHitecture-X ServeEvictionGuard)");
            }
            if (cfg.cvec_layer_end > 39) {
                cfg.cvec_layer_end = 36;
                changed = true;
                if (notes_out) notes_out->push_back("cvec_layers -> 4..36 (DeepSeek-V4.1 40L)");
            }
            if (normalize_loop_mode(cfg.loop_mode) != "off" || !cfg.loop_adapter.empty()) {
                cfg.loop_mode = "off";
                cfg.loop_adapter.clear();
                changed = true;
                if (notes_out) notes_out->push_back("loop_mode -> off (ArcHitecture-X ineligible)");
            }
            if (cfg.protocol != "deepseek41") {
                cfg.protocol = "deepseek41";
                if (cfg.cvec_enabled) {
                    cfg.cvec_enabled = false;
                    cfg.cvec_use_preset = false;
                    if (notes_out) notes_out->push_back("control_vector -> off (reset on switch to 5120d)");
                }
                changed = true;
                if (notes_out) notes_out->push_back("protocol -> deepseek41");
            }
            cfg.pack_flag_uses_pack_dir = true;
            if (!cfg.exe.empty()) {
                fs::path exep(utf8_to_wide(cfg.exe));
                const std::string fn = to_lower_ascii(wide_to_utf8(exep.filename().wstring()));
                if (fn == "architec.exe" || fn == "architec-q4.exe" || fn == "architec-m5.exe" || fn == "architec-mg.exe") {
                    fs::path sib = exep.parent_path() / L"architec-ds4.exe";
                    fs::path probe = sib.is_absolute() ? sib : (root / sib);
                    if (fs::is_regular_file(probe, ec)) {
                        cfg.exe = wide_to_utf8(sib.wstring());
                        changed = true;
                        if (notes_out) notes_out->push_back("exe -> " + cfg.exe);
                    }
                }
            }
            if (!cfg.vision_exe.empty()) {
                fs::path vep(utf8_to_wide(cfg.vision_exe));
                const std::string fn = to_lower_ascii(wide_to_utf8(vep.filename().wstring()));
                if (fn == "architec-vision.exe") {
                    fs::path sib = vep.parent_path() / L"architec-ds4-vision.exe";
                    fs::path probe = sib.is_absolute() ? sib : (root / sib);
                    if (fs::is_regular_file(probe, ec)) {
                        cfg.vision_exe = wide_to_utf8(sib.wstring());
                        changed = true;
                        if (notes_out) notes_out->push_back("vision.exe -> " + cfg.vision_exe);
                    }
                }
            }
            const fs::path ds4_mm = pdir / L"mmproj-Q8_0.gguf";
            if (fs::is_regular_file(ds4_mm, ec)) {
                const std::string mm_u8 = wide_to_utf8(ds4_mm.lexically_normal().wstring());
                if (cfg.vision_mmproj != mm_u8) {
                    cfg.vision_mmproj = mm_u8;
                    changed = true;
                    if (notes_out) notes_out->push_back("vision.mmproj -> " + mm_u8);
                }
            }
            const fs::path ds4_hdr = pdir / L"header_shard1.gguf";
            if (fs::is_regular_file(ds4_hdr, ec)) {
                const std::string hdr_u8 = wide_to_utf8(ds4_hdr.lexically_normal().wstring());
                if (cfg.vision_model != hdr_u8) {
                    cfg.vision_model = hdr_u8;
                    changed = true;
                    if (notes_out) notes_out->push_back("vision.model -> " + hdr_u8);
                }
            }
            // Phase XT-6 Guard 2: Resolve pack-local STRP profile (`expert-profile-learned.bin` -> `expert-profile-init.bin`)
            // and never leave a stale cross-pack profile behind when switching between DS4 packs (e.g. pack -> pack_iq1s_p320).
            const fs::path ds4_ep_learned = pdir / L"expert-profile-learned.bin";
            const fs::path ds4_ep_init = pdir / L"expert-profile-init.bin";
            fs::path ds4_ep;
            if (fs::is_regular_file(ds4_ep_learned, ec)) {
                ds4_ep = ds4_ep_learned;
            } else if (fs::is_regular_file(ds4_ep_init, ec)) {
                ds4_ep = ds4_ep_init;
            }
            if (!ds4_ep.empty()) {
                const std::string ep_u8 = wide_to_utf8(ds4_ep.lexically_normal().wstring());
                if (cfg.expert_profile != ep_u8) {
                    cfg.expert_profile = ep_u8;
                    cfg.expert_profile_cleared = false;
                    changed = true;
                    if (notes_out) notes_out->push_back("--expert-profile -> " + ep_u8);
                }
            } else if (!cfg.expert_profile.empty()) {
                // Avoid carrying an incompatible STRP from another pack directory.
                const fs::path cur_ep(utf8_to_wide(cfg.expert_profile));
                if (cur_ep.parent_path().lexically_normal() != pdir.lexically_normal()) {
                    cfg.expert_profile.clear();
                    cfg.expert_profile_cleared = true;
                    changed = true;
                    if (notes_out) notes_out->push_back("--expert-profile -> cleared (pack switched)");
                }
            }

            // Phase XT-6 Guard 2: Auto-resolve compact DSpark / MXFP8 Engram / matching p320 mirror if unset.
            if (cfg.dspark_gguf.empty()) {
                const fs::path compact_iq2xxs(L"E:\\models_pack\\dspark_compact\\dspark-DeepSeek-V4.1-Flash-1214-IQ2_XXS.gguf");
                const fs::path local_iq2xxs = pdir / L"dspark" / L"dspark-DeepSeek-V4.1-Flash-1214-IQ2_XXS.gguf";
                const fs::path local_q8 = pdir / L"dspark" / L"dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf";
                fs::path ds4_dsp;
                if (fs::is_regular_file(compact_iq2xxs, ec)) ds4_dsp = compact_iq2xxs;
                else if (fs::is_regular_file(local_iq2xxs, ec)) ds4_dsp = local_iq2xxs;
                else if (fs::is_regular_file(local_q8, ec)) ds4_dsp = local_q8;
                if (!ds4_dsp.empty()) {
                    cfg.dspark_gguf = wide_to_utf8(ds4_dsp.lexically_normal().wstring());
                    changed = true;
                    if (notes_out) notes_out->push_back("--dspark-gguf -> " + cfg.dspark_gguf);
                }
            }
            if (cfg.engram_gguf.empty()) {
                const fs::path eng_mxfp8(L"X:\\ArcHitecture-ds4\\engram_mxfp8.bin");
                const fs::path eng_q5k(L"X:\\ArcHitecture-ds4\\engram_q5_k.gguf");
                const fs::path local_mxfp8 = pdir / L"engram_mxfp8.bin";
                fs::path eng_sel;
                if (fs::is_regular_file(local_mxfp8, ec)) eng_sel = local_mxfp8;
                else if (fs::is_regular_file(eng_mxfp8, ec)) eng_sel = eng_mxfp8;
                else if (fs::is_regular_file(eng_q5k, ec)) eng_sel = eng_q5k;
                if (!eng_sel.empty()) {
                    cfg.engram_gguf = wide_to_utf8(eng_sel.lexically_normal().wstring());
                    changed = true;
                    if (notes_out) notes_out->push_back("--engram-gguf -> " + cfg.engram_gguf);
                }
            }
            {
                const std::string pdir_low = to_lower_ascii(wide_to_utf8(pdir.filename().wstring()));
                const bool pdir_is_p320 =
                    (pdir_low.find("p320") != std::string::npos || pdir_low.find("pack_iq1s_p320") != std::string::npos);
                if (cfg.mirror_experts.empty()) {
                    const fs::path mir_p320(L"X:\\ArcHitecture-ds4\\mirror_iq1s_p320\\experts.bin");
                    const fs::path mir_leg(L"X:\\ArcHitecture-ds4\\experts.bin");
                    const fs::path mir_sel = pdir_is_p320 ? mir_p320 : mir_leg;
                    if (fs::is_regular_file(mir_sel, ec)) {
                        cfg.mirror_experts = wide_to_utf8(mir_sel.lexically_normal().wstring());
                        changed = true;
                        if (notes_out) notes_out->push_back("--mirror-experts -> " + cfg.mirror_experts);
                    }
                }
            }
        } else if (is_q4_pack) {
            if (cfg.protocol == "deepseek41" || cfg.protocol == "mistral5" || cfg.protocol == "muse_glimmer") {
                cfg.protocol.clear();
                changed = true;
            }
            if (cfg.keepwarm_s == 0.0) {
                cfg.keepwarm_s = 25.0;
                changed = true;
            }
            cfg.pack_flag_uses_pack_dir = false;
            if (!cfg.vision_exe.empty()) {
                fs::path vep(utf8_to_wide(cfg.vision_exe));
                if (to_lower_ascii(wide_to_utf8(vep.filename().wstring())) == "architec-ds4-vision.exe") {
                    fs::path sib = vep.parent_path() / L"architec-vision.exe";
                    fs::path probe = sib.is_absolute() ? sib : (root / sib);
                    if (fs::is_regular_file(probe, ec)) {
                        cfg.vision_exe = wide_to_utf8(sib.wstring());
                        changed = true;
                        if (notes_out) notes_out->push_back("vision.exe -> " + cfg.vision_exe);
                    }
                }
            }
            if (cfg.cvec_layer_end > 39) {
                cfg.cvec_layer_end = 36;
                changed = true;
                if (notes_out) notes_out->push_back("cvec_layers -> 4..36 (Qwen4 40L)");
            }
            if (!cfg.exe.empty()) {
                fs::path exep(utf8_to_wide(cfg.exe));
                const std::string fn = to_lower_ascii(wide_to_utf8(exep.filename().wstring()));
                if (fn == "architec.exe" || fn == "architec-ds4.exe" || fn == "architec-m5.exe" || fn == "architec-mg.exe") {
                    fs::path sib = exep.parent_path() / L"architec-q4.exe";
                    fs::path probe = sib.is_absolute() ? sib : (root / sib);
                    if (fs::is_regular_file(probe, ec)) {
                        cfg.exe = wide_to_utf8(sib.wstring());
                        changed = true;
                        if (notes_out) notes_out->push_back("exe -> " + cfg.exe);
                    }
                }
            }
            // Synchronize --expert-profile (40x256) so Qwen3.8 (48x512) profiles never crash architec-q4.exe
            if (!cfg.expert_profile.empty()) {
                const fs::path cur_ep = resolve_cfg_path(cfg.expert_profile);
                uint32_t nl = 0, ne = 0;
                const bool has_hdr = inspect_expert_profile_dims(cur_ep, nl, ne);
                const std::string ep_low = to_lower_ascii(cfg.expert_profile);
                const bool ep_mismatch = has_hdr ? (nl != 40 || ne != 256)
                                                 : (ep_low.find("qwen4") == std::string::npos);
                if (ep_mismatch) {
                    fs::path q4_ep = find_expert_profile(40, 256, {
                        L"expert-profile-qwen4-35b-a3b-learned.bin",
                        L"expert-profile-qwen4-35b-a3b.bin",
                        L"expert-profile-qwen4-35b-a3b-w7-calibrated.bin",
                    });
                    if (!q4_ep.empty()) {
                        cfg.expert_profile = wide_to_utf8(q4_ep.wstring());
                        cfg.expert_profile_cleared = false;
                        changed = true;
                        if (notes_out) notes_out->push_back("--expert-profile -> " + cfg.expert_profile);
                    } else {
                        cfg.expert_profile.clear();
                        cfg.expert_profile_cleared = true;
                        changed = true;
                        if (notes_out) notes_out->push_back("--expert-profile -> (cleared for Qwen4)");
                    }
                }
            }
            // Isolate expert_profile_save (server.py prefers existing expert_profile_save over --expert-profile!)
            if (!cfg.expert_profile_save.empty()) {
                const fs::path cur_eps = resolve_cfg_path(cfg.expert_profile_save);
                uint32_t nl = 0, ne = 0;
                const bool has_hdr = inspect_expert_profile_dims(cur_eps, nl, ne);
                const std::string eps_low = to_lower_ascii(cfg.expert_profile_save);
                const bool eps_mismatch = has_hdr ? (nl != 40 || ne != 256)
                                                  : (eps_low.find("qwen4") == std::string::npos);
                if (eps_mismatch) {
                    fs::path parent = cur_eps.has_parent_path() ? cur_eps.parent_path() : (base_dir / L"data");
                    cfg.expert_profile_save = wide_to_utf8((parent / L"expert-profile-qwen4-35b-a3b-learned.bin").lexically_normal().wstring());
                    cfg.expert_profile_save_cleared = false;
                    changed = true;
                    if (notes_out) notes_out->push_back("expert_profile_save -> " + cfg.expert_profile_save);
                }
            }
            // Isolate conversation_save for Qwen4
            if (!cfg.conversation_save.empty() && to_lower_ascii(cfg.conversation_save).find("qwen4") == std::string::npos) {
                fs::path cur_cs = resolve_cfg_path(cfg.conversation_save);
                fs::path parent = cur_cs.has_parent_path() ? cur_cs.parent_path() : (base_dir / L"data");
                cfg.conversation_save = wide_to_utf8((parent / L"conv-sessions-qwen4-35b-a3b").lexically_normal().wstring());
                changed = true;
                if (notes_out) notes_out->push_back("conversation_save -> " + cfg.conversation_save);
            }
            // Qwen4 uses embedded blk.40 MTP (--mtp auto), not Qwen3.8 external models/mtp/rt directory
            if (!cfg.mtp_spec.empty()) {
                const std::string ml = to_lower_ascii(cfg.mtp_spec);
                if (ml != "auto" && ml != "off" && ml != "none" && ml != "0") {
                    cfg.mtp_spec = "auto";
                    changed = true;
                    if (notes_out) notes_out->push_back("--mtp -> auto (Qwen4 embedded MTP)");
                }
            }
            // Synchronize vision.mmproj to Qwen4 2048d mmproj when available
            if (!cfg.vision_mmproj.empty() && to_lower_ascii(cfg.vision_mmproj).find("qwen4") == std::string::npos) {
                fs::path q4_mm = find_mmproj(true);
                if (!q4_mm.empty()) {
                    cfg.vision_mmproj = wide_to_utf8(q4_mm.wstring());
                    changed = true;
                    if (notes_out) notes_out->push_back("vision.mmproj -> " + cfg.vision_mmproj);
                }
            }
        } else if (!inferred.empty()) {
            if (cfg.protocol == "deepseek41" || cfg.protocol == "mistral5" || cfg.protocol == "muse_glimmer") {
                cfg.protocol.clear();
                changed = true;
            }
            if (cfg.keepwarm_s == 0.0) {
                cfg.keepwarm_s = 25.0;
                changed = true;
            }
            cfg.pack_flag_uses_pack_dir = false;
            if (!cfg.vision_exe.empty()) {
                fs::path vep(utf8_to_wide(cfg.vision_exe));
                if (to_lower_ascii(wide_to_utf8(vep.filename().wstring())) == "architec-ds4-vision.exe") {
                    fs::path sib = vep.parent_path() / L"architec-vision.exe";
                    fs::path probe = sib.is_absolute() ? sib : (root / sib);
                    if (fs::is_regular_file(probe, ec)) {
                        cfg.vision_exe = wide_to_utf8(sib.wstring());
                        changed = true;
                        if (notes_out) notes_out->push_back("vision.exe -> " + cfg.vision_exe);
                    }
                }
            }
            if (cfg.cvec_layer_start == 4 && cfg.cvec_layer_end == 36) {
                cfg.cvec_layer_end = 44;
                changed = true;
                if (notes_out) notes_out->push_back("cvec_layers -> 4..44 (Qwen3.8 48L)");
            }
            if (!cfg.exe.empty()) {
                fs::path exep(utf8_to_wide(cfg.exe));
                const std::string fn = to_lower_ascii(wide_to_utf8(exep.filename().wstring()));
                if (fn == "architec-q4.exe" || fn == "architec-ds4.exe" || fn == "architec-m5.exe" || fn == "architec-mg.exe") {
                    fs::path sib = exep.parent_path() / L"architec.exe";
                    fs::path probe = sib.is_absolute() ? sib : (root / sib);
                    if (fs::is_regular_file(probe, ec)) {
                        cfg.exe = wide_to_utf8(sib.wstring());
                        changed = true;
                        if (notes_out) notes_out->push_back("exe -> " + cfg.exe);
                    }
                }
            }
            // Restore Qwen3.8 (48x512) companion fields when switching back from a Qwen4 config
            const bool is_ud4 = (inferred.rfind("architec-ud-iq4-xs", 0) == 0);
            if (!cfg.expert_profile.empty()) {
                const fs::path cur_ep = resolve_cfg_path(cfg.expert_profile);
                uint32_t nl = 0, ne = 0;
                const bool has_hdr = inspect_expert_profile_dims(cur_ep, nl, ne);
                const bool ep_mismatch = has_hdr ? (nl != 48 || ne != 512)
                                                 : (to_lower_ascii(cfg.expert_profile).find("qwen4") != std::string::npos);
                if (ep_mismatch) {
                    fs::path q3_ep = find_expert_profile(48, 512, is_ud4
                        ? std::vector<std::wstring>{L"expert-profile-ud-iq4-xs-learned.bin", L"expert-profile.bin"}
                        : std::vector<std::wstring>{L"expert-profile.bin", L"expert-profile-ud-iq4-xs-learned.bin"});
                    if (!q3_ep.empty()) {
                        cfg.expert_profile = wide_to_utf8(q3_ep.wstring());
                        cfg.expert_profile_cleared = false;
                        changed = true;
                        if (notes_out) notes_out->push_back("--expert-profile -> " + cfg.expert_profile);
                    } else {
                        cfg.expert_profile.clear();
                        cfg.expert_profile_cleared = true;
                        changed = true;
                        if (notes_out) notes_out->push_back("--expert-profile -> (cleared for Qwen3.8)");
                    }
                }
            }
            if (!cfg.expert_profile_save.empty() && to_lower_ascii(cfg.expert_profile_save).find("qwen4") != std::string::npos) {
                fs::path cur_eps = resolve_cfg_path(cfg.expert_profile_save);
                fs::path parent = cur_eps.has_parent_path() ? cur_eps.parent_path() : (base_dir / L"data");
                const std::wstring fn = is_ud4 ? L"expert-profile-ud-iq4-xs-learned.bin" : L"expert-profile-learned.bin";
                cfg.expert_profile_save = wide_to_utf8((parent / fn).lexically_normal().wstring());
                cfg.expert_profile_save_cleared = false;
                changed = true;
                if (notes_out) notes_out->push_back("expert_profile_save -> " + cfg.expert_profile_save);
            }
            if (!cfg.conversation_save.empty() && to_lower_ascii(cfg.conversation_save).find("qwen4") != std::string::npos) {
                fs::path cur_cs = resolve_cfg_path(cfg.conversation_save);
                fs::path parent = cur_cs.has_parent_path() ? cur_cs.parent_path() : (base_dir / L"data");
                const std::wstring dn = is_ud4 ? L"conv-sessions-ud-iq4-xs" : L"conv-sessions";
                cfg.conversation_save = wide_to_utf8((parent / dn).lexically_normal().wstring());
                changed = true;
                if (notes_out) notes_out->push_back("conversation_save -> " + cfg.conversation_save);
            }
            if (to_lower_ascii(cfg.mtp_spec) == "auto") {
                for (const fs::path& cand : {
                         models_root.empty() ? fs::path() : (models_root / L"mtp" / L"rt"),
                         base_dir / L"models" / L"mtp" / L"rt",
                         root / L"models" / L"mtp" / L"rt"}) {
                    if (!cand.empty() && fs::is_directory(cand, ec)) {
                        cfg.mtp_spec = wide_to_utf8(cand.lexically_normal().wstring());
                        changed = true;
                        if (notes_out) notes_out->push_back("--mtp -> " + cfg.mtp_spec);
                        break;
                    }
                }
            }
            if (!cfg.vision_mmproj.empty() && to_lower_ascii(cfg.vision_mmproj).find("qwen4") != std::string::npos) {
                fs::path q3_mm = find_mmproj(false);
                if (!q3_mm.empty()) {
                    cfg.vision_mmproj = wide_to_utf8(q3_mm.wstring());
                    changed = true;
                    if (notes_out) notes_out->push_back("vision.mmproj -> " + cfg.vision_mmproj);
                }
            }
        }
    }
    return changed;
}

// ---- v1.13.0: 2-tier Profile Management (5 Factory Presets X/H/N/L/S + Personal Profiles config/profiles/) ----

inline fs::path personal_profiles_dir(const fs::path& root) {
    return (root / L"config" / L"profiles").lexically_normal();
}

/// Sanitize a user-provided personal profile name (prevents path traversal, reserved Windows names, and factory collisions).
inline std::string sanitize_personal_profile_name(std::string_view raw) {
    // Strictly reject path traversal / drive / separator characters instead of silently rewriting them.
    if (raw.find("..") != std::string_view::npos || raw.find('/') != std::string_view::npos ||
        raw.find('\\') != std::string_view::npos || raw.find(':') != std::string_view::npos) {
        return {};
    }
    std::string out;
    out.reserve(raw.size());
    for (unsigned char c : raw) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
            c == '-' || c == '_') {
            out.push_back(static_cast<char>(c));
        } else if (c == ' ' || c == '.') {
            if (!out.empty() && out.back() != '-') out.push_back('-');
        }
    }
    while (!out.empty() && (out.front() == '-' || out.front() == '_')) out.erase(out.begin());
    while (!out.empty() && (out.back() == '-' || out.back() == '_')) out.pop_back();
    if (out.size() > 64) out.resize(64);
    const std::string low = to_lower_ascii(out);
    // Reject factory preset IDs and protected production prefixes
    if (low.empty() || low == "x" || low == "h" || low == "n" || low == "l" || low == "s" || low == "m5" ||
        low == "con" || low == "prn" || low == "aux" || low == "nul" ||
        low.rfind("prod-architec", 0) == 0 || low.rfind("prod-abl", 0) == 0 ||
        low.rfind("factory-", 0) == 0) {
        return {};
    }
    return out;
}

inline bool is_protected_factory_or_prod_path(const fs::path& path) {
    if (path.empty()) return true;
    if (is_protected_prod_profile(path)) return true;
    const std::string low = to_lower_ascii(wide_to_utf8(path.filename().wstring()));
    return low.rfind("factory-", 0) == 0 || low == "x.json" || low == "h.json" ||
           low == "n.json" || low == "l.json" || low == "s.json" || low == "m5.json";
}

inline bool is_personal_profile_path(const fs::path& root, const fs::path& path) {
    if (path.empty() || is_protected_factory_or_prod_path(path)) return false;
    std::error_code ec;
    const fs::path pdir = fs::weakly_canonical(personal_profiles_dir(root), ec);
    const fs::path cand = fs::weakly_canonical(path, ec);
    if (ec) return false;
    if (cand.parent_path() != pdir) return false;
    const std::string ext = to_lower_ascii(wide_to_utf8(cand.extension().wstring()));
    return ext == ".json";
}

inline std::vector<fs::path> discover_personal_profiles(const fs::path& root) {
    std::vector<fs::path> out;
    const fs::path pdir = personal_profiles_dir(root);
    std::error_code ec;
    if (!fs::is_directory(pdir, ec)) return out;
    for (const auto& entry : fs::directory_iterator(pdir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const std::string ext = to_lower_ascii(wide_to_utf8(entry.path().extension().wstring()));
        if (ext == ".json" && !is_protected_factory_or_prod_path(entry.path())) {
            out.push_back(entry.path().lexically_normal());
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

inline bool save_personal_profile(const fs::path& root,
                                  std::string_view raw_name,
                                  const LauncherConfig& cfg,
                                  bool allow_overwrite,
                                  fs::path* saved_path_out = nullptr,
                                  std::string* err_out = nullptr) {
    const std::string safe = sanitize_personal_profile_name(raw_name);
    if (safe.empty()) {
        if (err_out) {
            *err_out = "プロファイル名が無効または保護対象名です（英数字・ハイフン・アンダースコアを使用してください）";
        }
        return false;
    }
    const fs::path dest = (personal_profiles_dir(root) / utf8_to_wide(safe + ".json")).lexically_normal();
    if (is_protected_factory_or_prod_path(dest)) {
        if (err_out) *err_out = "初期プロファイルまたは本番設定は上書き保護されています";
        return false;
    }
    std::error_code ec;
    if (!allow_overwrite && fs::exists(dest, ec)) {
        if (err_out) *err_out = "同名の個人プロファイルが既に存在します: " + safe;
        return false;
    }
    if (!save_config_file(dest, cfg, err_out)) return false;
    if (saved_path_out) *saved_path_out = dest;
    return true;
}

inline bool overwrite_personal_profile(const fs::path& root,
                                       const fs::path& target_path,
                                       const LauncherConfig& cfg,
                                       std::string* err_out = nullptr) {
    if (is_protected_factory_or_prod_path(target_path) || !is_personal_profile_path(root, target_path)) {
        if (err_out) {
            *err_out = "初期プロファイル 5種および本番設定 (prod-architec-*.json) は上書き保護されています。「新規プロファイル保存」を使用してください。";
        }
        return false;
    }
    return save_config_file(target_path, cfg, err_out);
}

inline bool delete_personal_profile(const fs::path& root,
                                    const fs::path& target_path,
                                    std::string* err_out = nullptr) {
    if (is_protected_factory_or_prod_path(target_path) || !is_personal_profile_path(root, target_path)) {
        if (err_out) {
            *err_out = "初期プロファイル 5種および本番設定は削除できません（config/profiles/ 配下の個人プロファイルのみ削除可能）。";
        }
        return false;
    }
    std::error_code ec;
    if (!fs::is_regular_file(target_path, ec)) {
        if (err_out) *err_out = "削除対象の個人プロファイルが見つかりません";
        return false;
    }
    if (!fs::remove(target_path, ec)) {
        if (err_out) *err_out = "個人プロファイルの削除に失敗しました: " + ec.message();
        return false;
    }
    return true;
}

/// Infer which of the 6 factory profiles (X/H/N/M5/L/S) best matches a LauncherConfig.
inline FactoryProfileKind infer_factory_profile_from_config(const LauncherConfig& cfg, const fs::path& root = {}) {
    if (is_mg_config_hint(cfg)) return FactoryProfileKind::MG;
    if (is_m5_config_hint(cfg)) return FactoryProfileKind::M5;
    if (is_deepseek41_config_hint(cfg)) return FactoryProfileKind::X;
    fs::path pdir;
    if (!cfg.pack_dir.empty()) {
        pdir = fs::path(utf8_to_wide(cfg.pack_dir));
        if (!pdir.is_absolute() && !root.empty()) pdir = (root / pdir).lexically_normal();
    }
    const ModelPackInfo mi = classify_model_pack(pdir, cfg.native_gguf);
    switch (mi.kind) {
        case ModelPackKind::Mistral5_Nano: return FactoryProfileKind::M5;
        case ModelPackKind::DeepSeek41_748B: return FactoryProfileKind::X;
        case ModelPackKind::UDIQ4XS: return FactoryProfileKind::H;
        case ModelPackKind::GSQRCOIQ3S: return FactoryProfileKind::N;
        case ModelPackKind::GyroMTQ20: return FactoryProfileKind::L;
        case ModelPackKind::Qwen4_35B: return FactoryProfileKind::S;
        default: break;
    }
    if (name_is_qwen4_35b(cfg.exe + " " + cfg.model_name + " " + cfg.pack_dir)) return FactoryProfileKind::S;
    if (name_is_gyro_m(cfg.model_name + " " + cfg.pack_dir)) return FactoryProfileKind::L;
    return cfg.factory_profile;
}

/// Expand one of the 7 read-only factory profiles (X/H/N/M5/L/S/MG) into `cfg` with recommended defaults.
inline void apply_factory_profile(FactoryProfileKind kind,
                                  LauncherConfig& cfg,
                                  const fs::path& root,
                                  const fs::path& models_root = {},
                                  std::vector<std::string>* notes_out = nullptr,
                                  const Ds4DefaultAssetPaths& ds4_defs = Ds4DefaultAssetPaths{},
                                  const M5DefaultAssetPaths& m5_defs = M5DefaultAssetPaths{},
                                  const MgDefaultAssetPaths& mg_defs = MgDefaultAssetPaths{},
                                  bool prefer_uma_compact = false,
                                  double shared_gpu_mem_gib = 0.0) {
    cfg.factory_profile = kind;
    if (kind == FactoryProfileKind::Custom) return;
    cfg.cvec_scale = 1.0;
    cfg.cvec_scale_explicit = false;
    if (kind != FactoryProfileKind::MG) {
        cfg.mg_model_gguf.clear();
        cfg.mg_mmproj_gguf.clear();
        cfg.mg_dflash_gguf.clear();
        cfg.has_mg_behavior_profile = false;
    }

    const auto discovered = discover_model_packs(cfg, root, models_root, false, m5_defs, true, mg_defs);
    auto find_pack = [&](ModelPackKind want, const std::string& pref_substr = "") -> fs::path {
        fs::path fallback;
        for (const auto& p : discovered) {
            const ModelPackInfo mi = classify_model_pack(p);
            if (mi.kind != want) continue;
            if (!pref_substr.empty() && to_lower_ascii(mi.folder_name).find(pref_substr) != std::string::npos) {
                return p;
            }
            if (fallback.empty()) fallback = p;
        }
        return fallback;
    };

    switch (kind) {
        case FactoryProfileKind::X: {
            const Ds4AssetStatus st = inspect_ds4_pack_assets(nullptr, root, 64.0, ds4_defs);
            fs::path p = st.has_pack_dir ? st.pack_dir : find_pack(ModelPackKind::DeepSeek41_748B, "p320");
            if (p.empty()) p = ds4_defs.pack_p320;
            cfg.pack_dir = wide_to_utf8(p.wstring());
            cfg.pack_flag_uses_pack_dir = true;
            cfg.protocol = "deepseek41";
            cfg.model_name = "architec-x-deepseek41";
            cfg.keepwarm_s = 0.0;
            cfg.max_context = 262144;
            cfg.ds4_speed_mode = Ds4SpeedMode::Lossless;
            cfg.has_ds4_speed_mode = true;
            cfg.cvec_layer_start = 4;
            cfg.cvec_layer_end = 36;
            cfg.native_gguf.clear();
            cfg.ple_gguf.clear();
            cfg.mtp_spec.clear();
            cfg.expert_cache.clear();
            cfg.conversation_save.clear();
            cfg.expert_profile_save.clear();
            cfg.expert_profile_save_cleared = true;
            if (st.has_mirror_experts) cfg.mirror_experts = wide_to_utf8(st.mirror_experts.wstring());
            if (st.has_engram_gguf) cfg.engram_gguf = wide_to_utf8(st.engram_gguf.wstring());
            if (st.has_dspark_gguf) cfg.dspark_gguf = wide_to_utf8(st.dspark_gguf.wstring());
            if (st.has_mmproj_q8) cfg.vision_mmproj = wide_to_utf8(st.mmproj_q8.wstring());
            const fs::path eng = resolve_engine_exe_for_pack(fs::path(utf8_to_wide(cfg.exe)), cfg, root);
            if (!eng.empty()) cfg.exe = wide_to_utf8(eng.wstring());
            const fs::path vis = resolve_vision_exe_for_pack(fs::path(utf8_to_wide(cfg.vision_exe)), cfg, root);
            if (!vis.empty()) cfg.vision_exe = wide_to_utf8(vis.wstring());
            sync_pack_companions(cfg, root, notes_out, models_root);
            break;
        }
        case FactoryProfileKind::H: {
            fs::path p = find_pack(ModelPackKind::UDIQ4XS);
            if (p.empty()) p = (models_root.empty() ? (root / L"models") : models_root) / L"packs" / L"ud_iq4_xs";
            cfg.pack_dir = wide_to_utf8(p.wstring());
            cfg.pack_flag_uses_pack_dir = false;
            cfg.protocol.clear();
            cfg.model_name = "architec-ud-iq4-xs";
            cfg.keepwarm_s = 25.0;
            cfg.max_context = 262144;
            cfg.expert_cache = "auto";
            cfg.has_ds4_speed_mode = false;
            cfg.cvec_layer_start = 4;
            cfg.cvec_layer_end = 44;
            const fs::path eng = resolve_engine_exe_for_pack(fs::path(utf8_to_wide(cfg.exe)), cfg, root);
            if (!eng.empty()) cfg.exe = wide_to_utf8(eng.wstring());
            const fs::path vis = resolve_vision_exe_for_pack(fs::path(utf8_to_wide(cfg.vision_exe)), cfg, root);
            if (!vis.empty()) cfg.vision_exe = wide_to_utf8(vis.wstring());
            sync_pack_companions(cfg, root, notes_out, models_root);
            break;
        }
        case FactoryProfileKind::N: {
            fs::path p = find_pack(ModelPackKind::GSQRCOIQ3S);
            if (p.empty()) p = (models_root.empty() ? (root / L"models") : models_root) / L"packs" / L"gsq_rco_iq3_s";
            cfg.pack_dir = wide_to_utf8(p.wstring());
            cfg.pack_flag_uses_pack_dir = false;
            cfg.protocol.clear();
            cfg.model_name = "architec-iq3-s";
            cfg.keepwarm_s = 25.0;
            cfg.max_context = 262144;
            cfg.expert_cache = "auto";
            cfg.has_ds4_speed_mode = false;
            cfg.cvec_layer_start = 4;
            cfg.cvec_layer_end = 44;
            const fs::path eng = resolve_engine_exe_for_pack(fs::path(utf8_to_wide(cfg.exe)), cfg, root);
            if (!eng.empty()) cfg.exe = wide_to_utf8(eng.wstring());
            const fs::path vis = resolve_vision_exe_for_pack(fs::path(utf8_to_wide(cfg.vision_exe)), cfg, root);
            if (!vis.empty()) cfg.vision_exe = wide_to_utf8(vis.wstring());
            sync_pack_companions(cfg, root, notes_out, models_root);
            break;
        }
        case FactoryProfileKind::L: {
            fs::path p = find_pack(ModelPackKind::GyroMTQ20);
            if (p.empty()) p = (models_root.empty() ? (root / L"models") : models_root) / L"packs" / L"gyro_m_tq2_0";
            cfg.pack_dir = wide_to_utf8(p.wstring());
            cfg.pack_flag_uses_pack_dir = false;
            cfg.protocol.clear();
            cfg.model_name = "architec-gyro-m";
            cfg.keepwarm_s = 25.0;
            cfg.max_context = kLowRamDefaultContext;
            cfg.expert_cache = "auto";
            cfg.has_ds4_speed_mode = false;
            cfg.cvec_layer_start = 4;
            cfg.cvec_layer_end = 44;
            apply_low_ram_serve_defaults(cfg, true, notes_out);
            const fs::path eng = resolve_engine_exe_for_pack(fs::path(utf8_to_wide(cfg.exe)), cfg, root);
            if (!eng.empty()) cfg.exe = wide_to_utf8(eng.wstring());
            const fs::path vis = resolve_vision_exe_for_pack(fs::path(utf8_to_wide(cfg.vision_exe)), cfg, root);
            if (!vis.empty()) cfg.vision_exe = wide_to_utf8(vis.wstring());
            sync_pack_companions(cfg, root, notes_out, models_root);
            break;
        }
        case FactoryProfileKind::M5: {
            fs::path p = find_pack(ModelPackKind::Mistral5_Nano);
            if (p.empty()) p = resolve_m5_default_model_dir(m5_defs);
            if (p.empty()) {
                const fs::path mroot = models_root.empty() ? (root / L"models") : models_root;
                p = mroot / L"nemochonk_mxfp4";
            }
            cfg.pack_dir = wide_to_utf8(p.wstring());
            cfg.pack_flag_uses_pack_dir = false;
            cfg.protocol = "mistral5";
            cfg.model_name = "architec-m5-nemochonk";
            cfg.keepwarm_s = 25.0;
            // Phase FLEET-1: On 32 GB UMA with < 22.0 GiB shared cap (18 GB default), cap default context to 16384;
            // on 24 GB expanded UMA (>= 22.0 GiB) or dGPU, default to 32768.
            cfg.max_context = (prefer_uma_compact && shared_gpu_mem_gib < 22.0) ? 16384 : 32768;
            cfg.has_default_temperature = true;
            cfg.default_temperature = 1.0;
            cfg.max_think_frac = 0.75;
            cfg.ready_timeout_s = 900;
            cfg.lang_guard_enabled = false;
            cfg.lang_guard_mode = "off";
            cfg.has_ds4_speed_mode = false;
            cfg.cvec_layer_start = 1;
            cfg.cvec_layer_end = 39;
            cfg.cvec_scale = 1.25;
            cfg.cvec_scale_explicit = false;
            cfg.vision_model.clear();
            cfg.vision_mmproj.clear();
            fs::path gg = find_m5_gguf_in_dir(p);
            if (!gg.empty()) cfg.m5_model_gguf = wide_to_utf8(gg.wstring());
            {
                std::error_code tok_ec;
                const fs::path m5_tok = (p / L"tokenizer").lexically_normal();
                if (fs::is_directory(m5_tok, tok_ec)) {
                    cfg.tokenizer_dir = wide_to_utf8(m5_tok.wstring());
                }
            }
            const fs::path eng = resolve_engine_exe_for_pack(fs::path(utf8_to_wide(cfg.exe)), cfg, root);
            if (!eng.empty()) cfg.exe = wide_to_utf8(eng.wstring());
            sync_pack_companions(cfg, root, notes_out, models_root, m5_defs);
            break;
        }
        case FactoryProfileKind::MG: {
            fs::path p = find_pack(ModelPackKind::MuseGlimmer_30B);
            if (p.empty()) p = resolve_mg_default_model_dir(mg_defs);
            if (p.empty()) {
                p = !mg_defs.model_dir.empty()
                        ? mg_defs.model_dir
                        : ((models_root.empty() ? (root / L"models") : models_root) / L"muse-glimmer-1.5");
            }
            cfg.pack_dir = wide_to_utf8(p.wstring());
            cfg.pack_flag_uses_pack_dir = false;
            cfg.protocol = "muse_glimmer";
            cfg.model_name = "architec-mg-30b";
            cfg.keepwarm_s = 25.0;
            // Phase FLEET-1: On 32 GB UMA with < 22.0 GiB shared cap (18 GB default), cap default context to 16384;
            // on 24 GB expanded UMA (>= 22.0 GiB) or dGPU, default to 32768.
            cfg.max_context = (prefer_uma_compact && shared_gpu_mem_gib < 22.0) ? 16384 : 32768;
            cfg.lang_guard_enabled = false;
            cfg.lang_guard_mode = "off";
            cfg.has_ds4_speed_mode = false;
            cfg.has_m5_behavior_profile = false;
            cfg.mg_image_max_tokens = 4096;
            cfg.vision_exe.clear();
            cfg.vision_model.clear();
            cfg.vision_mmproj.clear();
            cfg.tokenizer_dir.clear();
            apply_mg_behavior_profile_defaults(cfg, MgBehaviorProfile::Standard);
            {
                const fs::path gg = find_mg_gguf_in_dir(p, prefer_uma_compact);
                if (!gg.empty()) {
                    cfg.mg_model_gguf = wide_to_utf8(gg.wstring());
                } else if (cfg.mg_model_gguf.empty()) {
                    cfg.mg_model_gguf = wide_to_utf8(
                        (p / (prefer_uma_compact ? L"Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"
                                                 : L"Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"))
                            .wstring());
                }
                const fs::path mm = find_mg_companion_gguf_in_dir(p, "mmproj");
                if (!mm.empty()) {
                    cfg.mg_mmproj_gguf = wide_to_utf8(mm.wstring());
                } else if (cfg.mg_mmproj_gguf.empty()) {
                    cfg.mg_mmproj_gguf = wide_to_utf8((p / L"mmproj-Muse-Glimmer-1.5-30B-BF16.gguf").wstring());
                }
                const fs::path df = find_mg_companion_gguf_in_dir(p, "dflash");
                if (!df.empty()) {
                    cfg.mg_dflash_gguf = wide_to_utf8(df.wstring());
                } else if (cfg.mg_dflash_gguf.empty()) {
                    cfg.mg_dflash_gguf = wide_to_utf8((p / L"dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf").wstring());
                }
                if (cfg.mg_draft_gear.empty()) cfg.mg_draft_gear = "auto";
                cfg.mg_cvec_dir = wide_to_utf8(p.wstring());
            }
            const fs::path eng = resolve_engine_exe_for_pack(fs::path(utf8_to_wide(cfg.exe)), cfg, root);
            if (!eng.empty()) {
                cfg.exe = wide_to_utf8(eng.wstring());
            } else {
                cfg.exe = "build/architec-mg.exe";
                if (!root.empty()) {
                    std::error_code ec;
                    for (const fs::path& cand : {root / L"bin" / L"architec-mg.exe", root / L"build" / L"architec-mg.exe", root / L"architec-mg.exe"}) {
                        if (fs::is_regular_file(cand, ec)) {
                            cfg.exe = wide_to_utf8(cand.wstring());
                            break;
                        }
                    }
                }
            }
            sync_pack_companions(cfg, root, notes_out, models_root, m5_defs, mg_defs, prefer_uma_compact);
            break;
        }
        case FactoryProfileKind::S: {
            fs::path p = find_pack(ModelPackKind::Qwen4_35B, "iq4_xs");
            if (p.empty()) p = find_pack(ModelPackKind::Qwen4_35B);
            if (p.empty()) {
                p = (models_root.empty() ? (root / L"models") : models_root) / L"packs" / L"qwen4_35b_a3b_ud_iq4_xs";
            }
            cfg.pack_dir = wide_to_utf8(p.wstring());
            cfg.pack_flag_uses_pack_dir = false;
            cfg.protocol.clear();
            cfg.model_name = "architec-qwen4-35b-a3b-small";
            cfg.keepwarm_s = 25.0;
            cfg.max_context = 65536;
            cfg.expert_cache = "auto";
            cfg.has_ds4_speed_mode = false;
            cfg.cvec_layer_start = 4;
            cfg.cvec_layer_end = 36;
            const fs::path eng = resolve_engine_exe_for_pack(fs::path(utf8_to_wide(cfg.exe)), cfg, root);
            if (!eng.empty()) cfg.exe = wide_to_utf8(eng.wstring());
            const fs::path vis = resolve_vision_exe_for_pack(fs::path(utf8_to_wide(cfg.vision_exe)), cfg, root);
            if (!vis.empty()) cfg.vision_exe = wide_to_utf8(vis.wstring());
            sync_pack_companions(cfg, root, notes_out, models_root);
            break;
        }
        default:
            break;
    }
}

}  // namespace archi::launcher
