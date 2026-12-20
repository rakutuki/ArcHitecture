// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// tests/mg_config_test.cpp - Phase MG-0 pure-MIT unit tests for MgModelConfig,
// 39:13 hybrid SWA/Global layer mapping, KV cache budget formulas, bf16(1+w) grid contract,
// output logit scaling + softcap, and MG-2/MG-4 extension hooks.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "architec_mg/mg_config.hpp"

namespace {

int g_pass = 0;
int g_fail = 0;

#define MG_CHECK(cond, msg)                                                      \
    do {                                                                         \
        if (cond) {                                                              \
            ++g_pass;                                                            \
        } else {                                                                 \
            ++g_fail;                                                            \
            std::fprintf(stderr, "[mg_config_test] FAIL (%s:%d): %s\n",          \
                         __FILE__, __LINE__, msg);                               \
        }                                                                        \
    } while (0)

void test_canonical_30b_constants() {
    using namespace archi_mg;
    auto cfg = MgModelConfig::make_default_30b();
    std::string err;
    MG_CHECK(cfg.validate(err, true), "default 30B config passes strict validation");
    MG_CHECK(is_mg_architecture("muse-glimmer"), "accepts muse-glimmer");
    MG_CHECK(is_mg_architecture("muse_glimmer"), "accepts muse_glimmer");
    MG_CHECK(!is_mg_architecture("qwen3"), "rejects non-mg arch");

    cfg.architecture = "muse_glimmer";
    MG_CHECK(cfg.validate(err, true), "underscore architecture alias passes strict validation");

    MG_CHECK(cfg.num_hidden_layers == 52u, "52 layers");
    MG_CHECK(cfg.hidden_size == 6656u, "hidden_size 6656");
    MG_CHECK(cfg.intermediate_size == 19968u, "intermediate_size 19968");
    MG_CHECK(cfg.num_attention_heads == 32u, "32 attention heads");
    MG_CHECK(cfg.num_key_value_heads == 2u, "2 KV heads");
    MG_CHECK(cfg.head_dim == 128u, "head_dim 128");
    MG_CHECK(cfg.gqa_group_size() == 16u, "16:1 GQA ratio");
    MG_CHECK(cfg.q_dim() == 4096u, "q_dim 4096");
    MG_CHECK(cfg.kv_dim() == 256u, "kv_dim 256");
    MG_CHECK(cfg.sliding_window == 2048u, "sliding_window 2048");
    MG_CHECK(cfg.vocab_size == 202048u, "vocab_size 202048");
    MG_CHECK(!cfg.tie_word_embeddings, "tie_word_embeddings false");
    MG_CHECK(!cfg.attention_bias, "attention_bias false");
    MG_CHECK(std::fabs(cfg.qk_scale_factor - 3.87f) < 1e-6f, "qk_scale_factor 3.87");
    MG_CHECK(std::fabs(cfg.rms_norm_eps - 1e-5f) < 1e-9f, "rms_norm_eps 1e-5");
    MG_CHECK(std::fabs(cfg.post_norm_eps - 1e-8f) < 1e-12f, "post_norm_eps 1e-8");
    MG_CHECK(std::fabs(cfg.final_logit_softcapping - 20.0f) < 1e-6f, "final_logit_softcapping 20.0");
    MG_CHECK(std::fabs(cfg.rope_theta - 500000.0f) < 1e-3f, "rope_theta 500000.0");
    MG_CHECK(cfg.max_position_embeddings == 1048576u, "max_position_embeddings 1M");
    MG_CHECK(cfg.bos_token_id == 200000, "bos 200000");
    MG_CHECK(cfg.is_eos_token(200001) && cfg.is_eos_token(200008), "eos {200001, 200008}");
    MG_CHECK(!cfg.is_eos_token(200018) && cfg.pad_token_id == 200018, "pad 200018");
}

void test_39_13_hybrid_swa_and_rope_map() {
    using namespace archi_mg;
    auto cfg = MgModelConfig::make_default_30b();
    MG_CHECK(cfg.local_swa_layer_count() == 39u, "39 Local SWA layers");
    MG_CHECK(cfg.global_full_layer_count() == 13u, "13 Global Full layers");

    for (uint32_t l = 0u; l < 52u; ++l) {
        const bool expect_global = (l % 4u) == 3u;
        MG_CHECK(cfg.is_global_layer(l) == expect_global, "layer global flag matches (l % 4) == 3");
        MG_CHECK(cfg.is_local_swa_layer(l) == !expect_global, "layer local flag matches");
        MG_CHECK(cfg.layer_has_rope(l) == !expect_global, "Local=RoPE, Global=NoPE");
    }
    MG_CHECK(cfg.is_global_layer(3u) && cfg.is_global_layer(7u) && cfg.is_global_layer(51u), "L3, L7, L51 Global");
    MG_CHECK(cfg.is_local_swa_layer(0u) && cfg.is_local_swa_layer(1u) && cfg.is_local_swa_layer(2u), "L0..L2 Local");
}

void test_kv_budget_formulas() {
    using namespace archi_mg;
    auto cfg = MgModelConfig::make_default_30b();

    // 39 * 2048 * 2(kv_heads) * 128(hd) * 2(K,V) * 2B = 81,788,928 B = 78.0 MiB exact
    const auto b32 = cfg.compute_kv_budget(32768u, MgKvFormat::Fp16);
    MG_CHECK(b32.local_swa_bytes == 81788928ull, "39-layer SWA ring fixed = 81,788,928 B (78.0 MiB)");
    MG_CHECK(std::fabs(b32.local_swa_mib() - 78.0) < 1e-9, "SWA fixed = 78.0 MiB");
    // 13 * 2 * 128 * 2 * 2B = 13,312 B = 13.0 KiB / token
    MG_CHECK(b32.global_bytes_per_token == 13312ull, "13-layer Global FP16 = 13,312 B/tok (13.0 KiB/tok)");
    MG_CHECK(b32.global_bytes_total == 13312ull * 32768ull, "32K Global bytes exact");

    const auto b128 = cfg.compute_kv_budget(131072u, MgKvFormat::Fp16);
    MG_CHECK(b128.local_swa_bytes == 81788928ull, "128K SWA ring still 78.0 MiB fixed");
    // 78 MiB + 1664 MiB = 1742 MiB = 1.701171875 GiB (~1.70 GiB)
    MG_CHECK(b128.total_kv_bytes == 81788928ull + 13312ull * 131072ull, "128K total FP16 KV exact");
    MG_CHECK(b128.total_kv_gib() > 1.69 && b128.total_kv_gib() < 1.71, "128K FP16 KV ~= 1.70 GiB");

    // INT4 Global KV extension check (1M context)
    const auto b1m_int4 = cfg.compute_kv_budget(1048576u, MgKvFormat::Int4);
    MG_CHECK(b1m_int4.global_bytes_per_token < b32.global_bytes_per_token / 3u, "INT4 Global KV < 1/3 FP16");
}

void test_bf16_and_softcap_and_hooks() {
    using namespace archi_mg;
    const float q = quantize_bf16_one_plus_w(0.1234567f);
    MG_CHECK(is_exact_bf16_grid_f32(q), "bf16(1+w) stays exactly on BF16 grid");
    MG_CHECK(!is_exact_bf16_grid_f32(1.1234567f), "arbitrary FP32 value detected as off BF16 grid");

    // Logit scaling + softcap
    const float y0 = apply_mg_logit_postop(0.0f, kMgDefaultLogitScale, kMgDefaultFinalLogitSoftcapping);
    MG_CHECK(std::fabs(y0) < 1e-7f, "softcap(0) == 0");
    const float y_hi = apply_mg_logit_postop(10000.0f, kMgDefaultLogitScale, kMgDefaultFinalLogitSoftcapping);
    MG_CHECK(std::fabs(y_hi - 20.0f) < 1e-5f, "softcap saturates at +20.0");
    const float y_lo = apply_mg_logit_postop(-10000.0f, kMgDefaultLogitScale, kMgDefaultFinalLogitSoftcapping);
    MG_CHECK(std::fabs(y_lo + 20.0f) < 1e-5f, "softcap saturates at -20.0");

    // Reserved MG-2 CVec hook default disabled
    MgCvecHookConfig cvec{};
    MG_CHECK(!cvec.enabled && cvec.mode == MgCvecMode::Off && cvec.hidden_size == 6656u, "MG-2 CVec hook disabled by default");

    // Reserved MG-4 DFlash-2 tap hook default disabled & exact target layers {1, 13, 25, 37, 49}
    MgDFlashTapHook tap{};
    uint32_t slot = 99u;
    MG_CHECK(!tap.enabled && !tap.is_tap_layer(1u, slot), "DFlash-2 tap disabled by default (zero overhead)");
    tap.enabled = true;
    MG_CHECK(tap.is_tap_layer(1u, slot) && slot == 0u, "DFlash-2 tap slot 0 = L1");
    MG_CHECK(tap.is_tap_layer(13u, slot) && slot == 1u, "DFlash-2 tap slot 1 = L13");
    MG_CHECK(tap.is_tap_layer(25u, slot) && slot == 2u, "DFlash-2 tap slot 2 = L25");
    MG_CHECK(tap.is_tap_layer(37u, slot) && slot == 3u, "DFlash-2 tap slot 3 = L37");
    MG_CHECK(tap.is_tap_layer(49u, slot) && slot == 4u, "DFlash-2 tap slot 4 = L49");
    MG_CHECK(!tap.is_tap_layer(3u, slot), "non-tap layer returns false");
}

void test_negative_validation() {
    using namespace archi_mg;
    std::string err;

    auto bad_arch = MgModelConfig::make_default_30b();
    bad_arch.architecture = "llama";
    MG_CHECK(!bad_arch.validate(err, false), "invalid arch rejected");

    auto bad_gqa = MgModelConfig::make_default_30b();
    bad_gqa.num_key_value_heads = 3u;
    MG_CHECK(!bad_gqa.validate(err, false), "non-divisible GQA rejected");

    auto bad_bias = MgModelConfig::make_default_30b();
    bad_bias.attention_bias = true;
    MG_CHECK(!bad_bias.validate(err, false), "attention_bias=true rejected");

    auto bad_pat = MgModelConfig::make_default_30b();
    bad_pat.apply_swa_pattern(std::vector<bool>(52u, true));
    MG_CHECK(!bad_pat.validate(err, true), "all-SWA pattern rejected by strict 30B");
}

} // namespace

int main() {
    test_canonical_30b_constants();
    test_39_13_hybrid_swa_and_rope_map();
    test_kv_budget_formulas();
    test_bf16_and_softcap_and_hooks();
    test_negative_validation();

    std::printf("[mg_config_test] PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
