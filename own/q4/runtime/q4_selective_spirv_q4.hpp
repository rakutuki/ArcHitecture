// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/q4/runtime/q4_selective_spirv_q4.hpp - Wave 6.5 Step D (AD-486):
// Quantization-format & active-feature linked selective SPIR-V kernel_bundle preloading for architec-q4.exe.
// Pure MIT, header-only C++20, zero SYCL header dependency (100% host unit-testable).
//
// Embedded 96 SPIR-V device images (13,413,756 B / 2,477 entries / ContractionOff 13/275) stay 100% invariant
// inside the single executable; any skipped kernel remains available for SYCL on-demand JIT fallback if ever requested.
//
// Kill-switch:
//   ARCHI_Q4_SELECTIVE_SPIRV=0 (or "off" / "false") restores full eager preloading of all 2,477 kernel IDs.
#pragma once

#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>

#include "../../runtime/env_b70.hpp"

namespace archi_own::q4_selective_spirv {

inline constexpr const char* kSelectiveSpirvEnv = "ARCHI_Q4_SELECTIVE_SPIRV";

// Internal synthetic type codes used in SYCL template instantiations (GroupedKernel / dequant_kernel).
inline constexpr int64_t kTypeCodeQ6KRows = 1481834497LL;
inline constexpr int64_t kTypeCodeQ8_0Rows = 1481834498LL;
inline constexpr int64_t kTypeCodeTq1_0 = 144LL;
inline constexpr int64_t kTypeCodeTq2_0 = 145LL;
inline constexpr int64_t kTypeCodeQ2_0Ext = 146LL;
inline constexpr int64_t kTypeCodeQ2_0Canon = 42LL;

namespace detail {

inline bool ci_eq(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        char ca = a[i];
        char cb = b[i];
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb - 'A' + 'a');
        if (ca != cb) return false;
    }
    return true;
}

/// Parse Itanium ABI integer literal template parameter right after `marker`, e.g. `GroupedKernelILi23E` -> 23.
inline bool extract_template_int_after(std::string_view s, std::string_view marker, int64_t& out) {
    const size_t pos = s.find(marker);
    if (pos == std::string_view::npos) return false;
    const size_t start = pos + marker.size();
    size_t end = start;
    if (end < s.size() && s[end] == 'n') ++end;
    while (end < s.size() && s[end] >= '0' && s[end] <= '9') ++end;
    if (end == start || end >= s.size()) return false;
    int64_t val = 0;
    const auto [ptr, ec] = std::from_chars(s.data() + start, s.data() + end, val);
    if (ec != std::errc{} || ptr != s.data() + end) return false;
    out = val;
    return true;
}

}  // namespace detail

/// True unless ARCHI_Q4_SELECTIVE_SPIRV is explicitly "0", "off", or "false".
inline bool selective_spirv_enabled(const char* raw_env = archi::env::get(kSelectiveSpirvEnv)) {
    if (raw_env == nullptr || raw_env[0] == '\0') return true;
    const std::string_view sv(raw_env);
    if (sv == "0" || detail::ci_eq(sv, "off") || detail::ci_eq(sv, "false") || detail::ci_eq(sv, "no")) {
        return false;
    }
    return true;
}

struct SelectiveSpirvConfig {
    bool configured = false;
    bool native_pack = true;
    bool loop_active = false;
    bool cvec_active = false;
    bool kv_q4 = false;
    bool kv_int8 = true;
    bool hadamard_active = false;
    bool uma_xe2_lnl = false;

    uint64_t ggml_type_mask = 0;   ///< bitmask for ggml_type in [0, 63]
    uint64_t exp_gu_mask = 0;      ///< bitmask for expert gate/up types in [0, 63]
    uint64_t exp_down_mask = 0;    ///< bitmask for expert down types in [0, 63]

    bool use_q6k_rows = false;
    bool use_q8_0_rows = false;
    bool use_mmvq_extra_q6k = false;
    bool use_mmvq_extra_q8_0 = false;
    bool has_matrix_iq4_nl = false;
    bool has_tq1_0 = false;
    bool has_tq2_0 = false;
    bool has_tqk7_146 = false;
    bool has_q2_0 = false;
    bool exp_gu_tq1_0 = false;
    bool exp_gu_tq2_0 = false;
    bool exp_gu_tqk7_146 = false;
    bool exp_gu_q2_0 = false;
    bool exp_down_tq1_0 = false;
    bool exp_down_tq2_0 = false;
    bool exp_down_tqk7_146 = false;
    bool exp_down_q2_0 = false;

    void add_type_code(int64_t t) {
        if (t >= 0 && t < 64) ggml_type_mask |= (1ULL << static_cast<uint32_t>(t));
        if (t == 34 || t == kTypeCodeTq1_0) has_tq1_0 = true;
        if (t == 35 || t == kTypeCodeTq2_0) has_tq2_0 = true;
        if (t == kTypeCodeQ2_0Ext) has_tqk7_146 = true;
        if (t == kTypeCodeQ2_0Canon) has_q2_0 = true;
        if (t == kTypeCodeQ6KRows) use_q6k_rows = true;
        if (t == kTypeCodeQ8_0Rows) use_q8_0_rows = true;
    }

    void record_gguf_tensor(std::string_view name, uint32_t type, int64_t ne0, int n_dims) {
        if (native_pack && name.find("_exps.") != std::string_view::npos) {
            return;  // Expert types come authoritatively from ExpertLayout::fmt per layer
        }
        const bool is_ple_table = (name.find("per_layer_token_embd") != std::string_view::npos);
        add_type_code(static_cast<int64_t>(type));
        if (is_ple_table) return;

        const bool is_matrix = (n_dims >= 2);
        if (type == 14) {  // Q6_K
            if (is_matrix && ne0 > 0 && (ne0 % 256) == 0) {
                use_q6k_rows = true;
            } else if (is_matrix) {
                use_mmvq_extra_q6k = true;
            }
        } else if (type == 8) {  // Q8_0
            if (is_matrix && ne0 > 0 && (ne0 % 256) == 0) {
                use_q8_0_rows = true;
            } else if (is_matrix) {
                use_mmvq_extra_q8_0 = true;
            }
        } else if (type == 20 && is_matrix) {  // IQ4_NL matrix (not PLE lookup table)
            has_matrix_iq4_nl = true;
        }
    }

    void record_expert_fmt(int gu_type, int d_type, int up_type = -1, int had_block = 0) {
        auto add_gu = [&](int t) {
            if (t < 0) return;
            add_type_code(t);
            if (t < 64) exp_gu_mask |= (1ULL << static_cast<uint32_t>(t));
            if (t == 34 || t == kTypeCodeTq1_0) exp_gu_tq1_0 = true;
            if (t == 35 || t == kTypeCodeTq2_0) exp_gu_tq2_0 = true;
            if (t == kTypeCodeQ2_0Ext) exp_gu_tqk7_146 = true;
            if (t == kTypeCodeQ2_0Canon) exp_gu_q2_0 = true;
        };
        auto add_dn = [&](int t) {
            if (t < 0) return;
            add_type_code(t);
            if (t < 64) exp_down_mask |= (1ULL << static_cast<uint32_t>(t));
            if (t == 34 || t == kTypeCodeTq1_0) exp_down_tq1_0 = true;
            if (t == 35 || t == kTypeCodeTq2_0) exp_down_tq2_0 = true;
            if (t == kTypeCodeQ2_0Ext) exp_down_tqk7_146 = true;
            if (t == kTypeCodeQ2_0Canon) exp_down_q2_0 = true;
        };
        add_gu(gu_type);
        if (up_type >= 0) add_gu(up_type);
        add_dn(d_type);
        if (had_block > 0) hadamard_active = true;
    }

    bool has_type(int64_t t) const {
        if (t == kTypeCodeQ6KRows) return use_q6k_rows || has_type(14);
        if (t == kTypeCodeQ8_0Rows) return use_q8_0_rows || has_type(8);
        if (t == kTypeCodeTq1_0 || t == 34) return has_tq1_0 || ((ggml_type_mask & (1ULL << 34)) != 0);
        if (t == kTypeCodeTq2_0 || t == 35) return has_tq2_0 || ((ggml_type_mask & (1ULL << 35)) != 0);
        if (t == kTypeCodeQ2_0Ext) return has_tqk7_146;
        if (t == kTypeCodeQ2_0Canon) return !native_pack || has_q2_0 || ((ggml_type_mask & (1ULL << 42)) != 0);
        if (t == 20) return has_matrix_iq4_nl || has_exp_gu(20) || has_exp_down(20);
        if (t >= 0 && t < 64) return (ggml_type_mask & (1ULL << static_cast<uint32_t>(t))) != 0;
        return true;  // unknown synthetic code -> conservative keep
    }

    bool has_exp_gu(int64_t t) const {
        if (t == kTypeCodeTq1_0 || t == 34) return exp_gu_tq1_0;
        if (t == kTypeCodeTq2_0 || t == 35) return exp_gu_tq2_0;
        if (t == kTypeCodeQ2_0Ext) return exp_gu_tqk7_146;
        if (t == kTypeCodeQ2_0Canon) return !native_pack || exp_gu_q2_0;
        if (t >= 0 && t < 64) return (exp_gu_mask & (1ULL << static_cast<uint32_t>(t))) != 0;
        return true;
    }

    bool has_exp_down(int64_t t) const {
        if (t == kTypeCodeTq1_0 || t == 34) return exp_down_tq1_0;
        if (t == kTypeCodeTq2_0 || t == 35) return exp_down_tq2_0;
        if (t == kTypeCodeQ2_0Ext) return exp_down_tqk7_146;
        if (t == kTypeCodeQ2_0Canon) return !native_pack || exp_down_q2_0;
        if (t >= 0 && t < 64) return (exp_down_mask & (1ULL << static_cast<uint32_t>(t))) != 0;
        return true;
    }
};

/// Decide whether a SYCL kernel (given its Itanium-mangled entry point name) should be eagerly preloaded.
/// Unknown / common kernels ALWAYS return true so core Attention / GDN / RoPE / Sampler / Verify kernels stay warm.
inline bool should_preload_kernel(std::string_view name, const SelectiveSpirvConfig& cfg) {
    if (!cfg.configured) return true;

    // 1. Optional runtime features
    if (name.find("loop_bridge_b70") != std::string_view::npos) return cfg.loop_active;
    if (name.find("cvec_b70") != std::string_view::npos) return cfg.cvec_active;

    // 2. Canonical Q2_0 non-native pack kernels
    if (name.find("s_gemv_b70") != std::string_view::npos ||
        name.find("s2_expert_b70") != std::string_view::npos) {
        return !cfg.native_pack;
    }

    // 3. Hadamard rotation & flat dequant (Image [78])
    if (name.find("hadamard_b70") != std::string_view::npos ||
        name.find("launch_dequant_flat") != std::string_view::npos) {
        return cfg.hadamard_active || !cfg.native_pack;
    }

    // 4. KV gather format specialization (Image [73])
    if (name.find("kv_gather_q4_step_b70") != std::string_view::npos) return cfg.kv_q4;
    if (name.find("kv_gather_q8_step_b70") != std::string_view::npos) return cfg.kv_int8;

    // 5. XMX layout probe kernel (Image [76]) - skipped when Xe2 LNL / B70 policy skips probe
    if (name.find("iq_mmq_probe_b70") != std::string_view::npos) return !cfg.uma_xe2_lnl;

    // 6. mmvq_extra_b70 (Image [61]: 1.07 MiB, 256 entries for Q2_K / Q3_K / Q2_0 / SmallTraits)
    if (name.find("mmvq_extra_b70") != std::string_view::npos) {
        if (name.find("Q3KTraits") != std::string_view::npos) return cfg.has_type(11);
        if (name.find("Q2KTraits") != std::string_view::npos) return cfg.has_type(10);
        if (name.find("Q20Traits") != std::string_view::npos) return !cfg.native_pack || cfg.has_q2_0;
        if (name.find("Q6KTraits") != std::string_view::npos) return cfg.use_mmvq_extra_q6k;
        if (name.find("Q40Block") != std::string_view::npos) return cfg.has_type(2);
        if (name.find("Q41Block") != std::string_view::npos) return cfg.has_type(3);
        if (name.find("Q50Block") != std::string_view::npos) return cfg.has_type(6);
        if (name.find("Q51Block") != std::string_view::npos) return cfg.has_type(7);
        if (name.find("Q80Block") != std::string_view::npos) return cfg.use_mmvq_extra_q8_0;
        if (name.find("IQ4NLBlock") != std::string_view::npos) return cfg.has_matrix_iq4_nl;
        return true;
    }

    // 7. mmvq_b70 (Image [63]: 3.49 MiB, 992 entries across FmtQ4K/FmtQ5K/FmtQ6/FmtQ8/FmtIQ4XS/FmtIQ4NL & pairs)
    //    Use Itanium length-prefixed "8mmvq_b70" so "11iq_mmvq_b70" does not match here.
    if (name.find("8mmvq_b70") != std::string_view::npos) {
        if (name.find("FmtIQ4NL") != std::string_view::npos && !cfg.has_type(20)) return false;
        if (name.find("FmtIQ4XS") != std::string_view::npos && !cfg.has_type(23)) return false;
        if (name.find("FmtQ4K") != std::string_view::npos && !cfg.has_type(12)) return false;
        if (name.find("FmtQ5K") != std::string_view::npos && !cfg.has_type(13)) return false;
        if (name.find("FmtQ6") != std::string_view::npos && !(cfg.use_q6k_rows || cfg.has_type(14))) return false;
        if (name.find("FmtQ8") != std::string_view::npos && !(cfg.use_q8_0_rows || cfg.has_type(8))) return false;
        return true;
    }

    // 8. expert_q81 prefill specialized kernels (Image [87]: 820.1 KiB, 123 entries for Q2_0 / IQ4_NL down pairs)
    if (name.find("N3own2pf6detail") != std::string_view::npos) {
        const bool down_q20 = (name.find("3Q20") != std::string_view::npos);
        const bool down_iq4nl = (name.find("5IQ4NL") != std::string_view::npos);
        if (down_q20 && !cfg.has_exp_down(kTypeCodeQ2_0Canon)) return false;
        if (down_iq4nl && !cfg.has_exp_down(20)) return false;
        if (name.find("5IQ4XS") != std::string_view::npos && !cfg.has_exp_gu(23)) return false;
        if (name.find("4IQ3S") != std::string_view::npos && !cfg.has_exp_gu(21)) return false;
        if (name.find("6IQ3XXS") != std::string_view::npos && !cfg.has_exp_gu(18)) return false;
        if (name.find("4IQ2S") != std::string_view::npos && !cfg.has_exp_gu(22)) return false;
        return true;
    }
    if (name.find("exd_b70") != std::string_view::npos) {
        int64_t t = -1;
        if (detail::extract_template_int_after(name, "down_launchILi", t)) return cfg.has_exp_down(t);
        return true;
    }
    if (name.find("N9archi_own3exq") != std::string_view::npos) {
        const bool has_q81_down = cfg.has_exp_down(20) || cfg.has_exp_down(kTypeCodeQ2_0Canon);
        if (!has_q81_down) return false;
        int64_t t = -1;
        if (detail::extract_template_int_after(name, "gate_up_launchILi", t)) return cfg.has_exp_gu(t);
        return true;
    }

    // 9. iq_mmq_b70 GroupedKernel<TypeId, ...> (Image [74]: 1.77 MiB, 190 entries)
    if (name.find("iq_mmq_b70") != std::string_view::npos) {
        int64_t t = -1;
        if (detail::extract_template_int_after(name, "GroupedKernelILi", t)) return cfg.has_type(t);
        return true;  // QuantKernel stays preloaded
    }

    // 10. iq_mmvq_b70 & iq_expert_default_b70 (Image [77]: 1.01 MiB, 204 entries)
    if (name.find("iq_mmvq_b70") != std::string_view::npos) {
        int64_t t = -1;
        if (detail::extract_template_int_after(name, "launch_mmvq_nILi", t)) return cfg.has_type(t);
        return true;
    }
    if (name.find("iq_expert_default_b70") != std::string_view::npos) {
        int64_t t = -1;
        if (detail::extract_template_int_after(name, "launch_native_guILi", t)) return cfg.has_exp_gu(t);
        if (detail::extract_template_int_after(name, "launch_native_downILi", t)) return cfg.has_exp_down(t);
        return true;  // launch_quantize_q8_1_canon / launch_swiglu_q8_1_onepass / grouped_bf16
    }

    // 11. iq_gemm_f16_b70 Kernel<TypeId, ...> (Image [81]: 352.6 KiB, 13 entries)
    if (name.find("iq_gemm_f16_b70") != std::string_view::npos) {
        int64_t t = -1;
        if (detail::extract_template_int_after(name, "KernelILi", t)) return cfg.has_exp_gu(t) || cfg.has_exp_down(t);
        return true;
    }

    // 12. dequant_dense_b70 dequant_kernel<TypeId, ...> (Image [90]: 270.3 KiB, 45 entries)
    if (name.find("dequant_dense_b70") != std::string_view::npos) {
        int64_t t = -1;
        if (detail::extract_template_int_after(name, "dequant_kernelILi", t)) return cfg.has_type(t);
        return true;  // q8_rows_to_bf16_b70 in Image [89]
    }

    return true;
}

inline std::mutex& config_mutex() {
    static std::mutex m;
    return m;
}

inline SelectiveSpirvConfig& config_slot() {
    static SelectiveSpirvConfig slot;
    return slot;
}

inline void set_active_config(const SelectiveSpirvConfig& cfg) {
    std::lock_guard<std::mutex> lock(config_mutex());
    config_slot() = cfg;
}

inline SelectiveSpirvConfig active_config() {
    std::lock_guard<std::mutex> lock(config_mutex());
    return config_slot();
}

inline std::string format_qtypes_summary(const SelectiveSpirvConfig& cfg) {
    struct Entry { int id; const char* label; };
    static constexpr Entry kKnown[] = {
        {0, "F32"}, {1, "F16"}, {2, "Q4_0"}, {3, "Q4_1"}, {6, "Q5_0"}, {7, "Q5_1"},
        {8, "Q8_0"}, {10, "Q2_K"}, {11, "Q3_K"}, {12, "Q4_K"}, {13, "Q5_K"}, {14, "Q6_K"},
        {16, "IQ2_XXS"}, {17, "IQ2_XS"}, {18, "IQ3_XXS"}, {19, "IQ1_S"}, {20, "IQ4_NL"},
        {21, "IQ3_S"}, {22, "IQ2_S"}, {23, "IQ4_XS"}, {29, "IQ1_M"}, {30, "BF16"},
    };
    std::string out;
    auto push = [&](const char* s) {
        if (!out.empty()) out += ',';
        out += s;
    };
    for (const auto& e : kKnown) {
        if ((cfg.ggml_type_mask & (1ULL << static_cast<uint32_t>(e.id))) != 0) push(e.label);
    }
    if (cfg.use_q6k_rows) push("Q6_K_ROWS");
    if (cfg.use_q8_0_rows) push("Q8_0_ROWS");
    if (cfg.has_tq1_0) push("TQ1_0");
    if (cfg.has_tq2_0) push("TQ2_0");
    if (cfg.has_q2_0) push("Q2_0");
    return out;
}

}  // namespace archi_own::q4_selective_spirv
