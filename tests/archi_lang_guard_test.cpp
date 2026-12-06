// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
//
// tests/archi_lang_guard_test.cpp - Phase 26 (R3/R2): unit + B70 GPU parity test for
// runtime_control_b70.hpp, lang_guard_b70.hpp, serve_protocol_b70.hpp extensions,
// SamplerParams::bias_scale, sample_greedy_prob_map_biased (including sub_to_id),
// and coupled_draft_sample bias propagation.

#include "archi/core/gpu.hpp"
#include "archi/core/runtime.hpp"
#include "archi/kernels/sampler.hpp"
#include "runtime/lang_guard_b70.hpp"
#include "runtime/runtime_control_b70.hpp"
#include "runtime/serve_protocol_b70.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

namespace rc = archi_own::rt_ctl;
namespace lg = archi_own::lang_guard;
namespace sp = archi_own::serve_proto;
namespace ks = archi::kernels;

namespace {

int g_cases = 0;
int g_fail = 0;

void check(bool ok, const char* expr, int line) {
    ++g_cases;
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL archi_lang_guard_test.cpp:%d: %s\n", line, expr);
    }
}
#define CHECK(cond) check((cond), #cond, __LINE__)

void test_runtime_control_contract() {
    rc::RuntimeControlState st{};
    CHECK(sizeof(st) == 64);
    CHECK(alignof(rc::RuntimeControlState) == 64);
    CHECK(st.bias_scale == 0.0f && st.cvec_scale == 0.0f && st.flags == 0u && st.generation == 0u);

    rc::set_bias_scale(&st, 1.0f);
    CHECK(st.bias_scale == 1.0f);
    CHECK((st.flags & rc::kFlagBiasActive) != 0u);
    CHECK(st.generation == 1u);

    rc::set_bias_scale(&st, 0.0f);
    CHECK(st.bias_scale == 0.0f);
    CHECK((st.flags & rc::kFlagBiasActive) == 0u);
    CHECK(st.generation == 2u);

    rc::set_cvec_scale(&st, 0.75f, true);
    CHECK(st.cvec_scale == 0.75f);
    CHECK((st.flags & rc::kFlagCvecActive) != 0u);
    CHECK((st.flags & rc::kFlagCvecModeAdd) != 0u);
    CHECK(st.generation == 3u);

    rc::set_cvec_scale(&st, 0.0f, false);
    CHECK(st.cvec_scale == 0.0f);
    CHECK((st.flags & rc::kFlagCvecActive) == 0u);
    CHECK((st.flags & rc::kFlagCvecModeAdd) == 0u);

    // Kill-switch helpers
    CHECK(!rc::lang_guard_kill_switched_str(nullptr));
    CHECK(!rc::lang_guard_kill_switched_str(""));
    CHECK(!rc::lang_guard_kill_switched_str("1"));
    CHECK(!rc::lang_guard_kill_switched_str("true"));
    CHECK(rc::lang_guard_kill_switched_str("0"));
    CHECK(rc::lang_guard_kill_switched_str(" 0 "));
    CHECK(rc::lang_guard_kill_switched_str("false"));
    CHECK(rc::lang_guard_kill_switched_str("OFF"));
    CHECK(rc::lang_guard_kill_switched_str("No"));
    CHECK(rc::cvec_kill_switched_str("0", nullptr));
    CHECK(rc::cvec_kill_switched_str(nullptr, "off"));
    CHECK(!rc::cvec_kill_switched_str("1", "1"));
}

void test_ranges_and_registry() {
    std::vector<int32_t> ids;
    std::string err;

    CHECK(lg::parse_id_ranges("-", 100, ids, err) && ids.empty());
    CHECK(lg::parse_id_ranges("", 100, ids, err) && ids.empty());
    CHECK(lg::parse_id_ranges("5,2-4,4,9-10", 100, ids, err));
    CHECK(ids.size() == 6 && ids[0] == 2 && ids[1] == 3 && ids[2] == 4 && ids[3] == 5 && ids[4] == 9 && ids[5] == 10);
    CHECK(!lg::parse_id_ranges("10-5", 100, ids, err));
    CHECK(!lg::parse_id_ranges("100", 100, ids, err));
    CHECK(!lg::parse_id_ranges("-1", 100, ids, err));
    CHECK(!lg::parse_id_ranges("abc", 100, ids, err));

    lg::BiasGroupRegistry reg;
    std::string gname;
    size_t cnt = 0;
    CHECK(reg.define_group("ja_zh -4.5 10-12,20", 64, gname, cnt, err));
    CHECK(gname == "ja_zh" && cnt == 4);
    CHECK(reg.define_group("ja_ko -4.5 30-31", 64, gname, cnt, err));
    CHECK(gname == "ja_ko" && cnt == 2);
    CHECK(reg.define_group("ja_zh_func -3.5 12,40", 64, gname, cnt, err));
    CHECK(gname == "ja_zh_func" && cnt == 2);
    CHECK(!reg.define_group("bad!name -1.0 1", 64, gname, cnt, err));
    CHECK(!reg.define_group("ja_zh -150.0 1", 64, gname, cnt, err));

    CHECK(reg.define_meta("think_end=3 fence=50,51 bt1=52 bt2=53", 64, err));
    CHECK(reg.meta().think_end_id == 3);
    CHECK(reg.meta().fence_ids.size() == 2 && reg.meta().bt1_ids.size() == 1 && reg.meta().bt2_ids.size() == 1);

    // OFF (empty groups_spec): pass-through manual_bias untouched
    std::vector<float> manual(64, 0.0f);
    manual[10] = 2.0f;
    manual[5] = -1.5f;
    std::vector<float> out;
    bool has_guard = true;
    CHECK(reg.compose_request_bias("", "", manual, 64, out, has_guard, err));
    CHECK(!has_guard && out == manual);

    // ON with allow-list + manual override + overlap resolution (id 12 in ja_zh=-4.5 and ja_zh_func=-3.5 -> -4.5 wins)
    CHECK(reg.compose_request_bias("ja_zh,ja_ko,ja_zh_func", "11,30", manual, 64, out, has_guard, err));
    CHECK(has_guard && out.size() == 64);
    CHECK(out[10] == 2.0f);   // manual override beats guard
    CHECK(out[5] == -1.5f);   // manual preserved
    CHECK(out[11] == 0.0f);   // allow-listed
    CHECK(out[12] == -4.5f);  // stronger |penalty| wins overlap
    CHECK(out[20] == -4.5f);
    CHECK(out[30] == 0.0f);   // allow-listed
    CHECK(out[31] == -4.5f);
    CHECK(out[40] == -3.5f);

    // All exempted -> collapses to empty vector (zero overhead)
    std::vector<float> empty_manual;
    CHECK(reg.compose_request_bias("ja_ko", "30-31", empty_manual, 64, out, has_guard, err));
    CHECK(!has_guard && out.empty());

    // Unknown group -> error
    CHECK(!reg.compose_request_bias("nonexistent", "", empty_manual, 64, out, has_guard, err));

    reg.clear();
    CHECK(reg.empty() && reg.meta().think_end_id == -1);
}

void test_phase_tracker() {
    lg::BiasMeta meta;
    meta.think_end_id = 3;
    meta.fence_ids = {50};
    meta.bt1_ids = {51};
    meta.bt2_ids = {52};

    std::vector<float> bias(64, 0.0f);
    bias[20] = -4.5f;
    bias[21] = -4.5f;

    lg::LangGuardPhaseTracker tr;
    tr.reset(meta, lg::BiasPhase::AfterThink, /*code_exempt=*/true, /*relax_run=*/3, &bias);
    CHECK(tr.in_think() && tr.active_scale() == 0.0f);

    // Tokens during <think> do not activate bias or trigger code-fence / relax
    tr.on_token(50);
    tr.on_token(20);
    tr.on_token(20);
    tr.on_token(20);
    CHECK(tr.in_think() && !tr.in_code_block() && !tr.auto_relaxed() && tr.active_scale() == 0.0f);

    // </think> transitions to active body
    tr.on_token(3);
    CHECK(!tr.in_think() && tr.active_scale() == 1.0f);

    // Single fence token enters code block -> exempts bias
    tr.on_token(50);
    CHECK(tr.in_code_block() && tr.active_scale() == 0.0f);
    // Guarded tokens inside code block do NOT accumulate relax hits
    tr.on_token(20);
    tr.on_token(20);
    tr.on_token(20);
    CHECK(!tr.auto_relaxed() && tr.guard_hit_run() == 0);
    // Split backticks (bt1 + bt2 = 3) close code block
    tr.on_token(51);
    CHECK(tr.in_code_block());
    tr.on_token(52);
    CHECK(!tr.in_code_block() && tr.active_scale() == 1.0f);

    // Consecutive hits outside code block trigger auto-relax at 3
    tr.on_token(20);
    CHECK(!tr.auto_relaxed() && tr.guard_hit_run() == 1);
    tr.on_token(10);  // normal token resets run
    CHECK(tr.guard_hit_run() == 0);
    tr.on_token(20);
    tr.on_token(21);
    CHECK(!tr.auto_relaxed() && tr.active_scale() == 1.0f);
    tr.on_token(20);
    CHECK(tr.auto_relaxed() && tr.active_scale() == 0.0f);
}

void test_serve_protocol_extensions() {
    using K = sp::CommandKind;
    {
        const auto c = sp::parse_serve_command("BIAS_DEF ja_zh -4.5 10-20,30");
        CHECK(c.kind == K::BiasDef && c.text == "ja_zh -4.5 10-20,30");
    }
    {
        const auto c = sp::parse_serve_command("BIAS_META think_end=3 fence=50 bt1=51 bt2=52");
        CHECK(c.kind == K::BiasMeta && c.text == "think_end=3 fence=50 bt1=51 bt2=52");
    }
    {
        const auto c = sp::parse_serve_command("BIAS_CLEAR");
        CHECK(c.kind == K::BiasClear);
    }
    {
        sp::SamplingSpec spec;
        const std::string line =
            "GEN 64 temperature=0.6 bias_groups=ja_zh,ja_ko bias_allow=10-12 bias_phase=after_think "
            "bias_code_exempt=1 bias_relax_run=3 cvec_scale=0.5 1,2,3";
        const auto hdr = sp::parse_gen_header(line, false, spec);
        CHECK(hdr.max_new == 64);
        CHECK(spec.bias_groups == "ja_zh,ja_ko");
        CHECK(spec.bias_allow == "10-12");
        CHECK(spec.bias_phase == "after_think");
        CHECK(spec.bias_code_exempt == 1);
        CHECK(spec.bias_relax_run == 3);
        CHECK(spec.cvec_scale_set && std::fabs(spec.cvec_scale - 0.5f) < 1e-6f);
        CHECK(std::string(hdr.ids_begin) == "1,2,3");
    }
    {
        sp::InfoFields f;
        f.context = 262144; f.kv = "int8"; f.cvec = "none"; f.spec_window = "auto";
        f.experts_ram = "arena"; f.igc_workaround = "none"; f.engine = "architec-core-1.0.0";
        f.rt_ctl = 1; f.bias_def = 1; f.cvec_loaded = 0;
        const std::string info = sp::format_info(f);
        CHECK(info.find(" rt_ctl=1 bias_def=1 cvec_loaded=0 ") != std::string::npos);
        CHECK(info.rfind("igc_workaround=none engine=architec-core-1.0.0\n") == info.size() - 47);
    }
}

void test_gpu_sampler_and_mtp_bias_parity() {
    if (archi::core::Runtime::count() <= 0) {
        std::printf("INFO: no GPU available, skipping B70 sampler/MTP parity section\n");
        return;
    }

    constexpr int kFullVocab = 512;
    constexpr int kSubVocab = 128;

    // Sub-vocab map: sub index i -> full vocab id (i * 3 + 7)
    std::vector<int32_t> h_sub_to_id(kSubVocab);
    for (int i = 0; i < kSubVocab; ++i) h_sub_to_id[i] = i * 3 + 7;

    // Logits for 1 row over sub-vocab: winner at sub=10 (logit=5.0 -> full_id=37), runner-up at sub=25 (logit=4.2 -> full_id=82)
    std::vector<float> h_logits_sub(kSubVocab, -2.0f);
    h_logits_sub[10] = 5.0f;
    h_logits_sub[25] = 4.2f;
    h_logits_sub[40] = 1.5f;

    // Full-vocab logits for sample_tokens test: winner at id=37 (5.0), runner-up at id=82 (4.2)
    std::vector<float> h_logits_full(kFullVocab, -2.0f);
    h_logits_full[37] = 5.0f;
    h_logits_full[82] = 4.2f;

    // Bias on full vocab: penalize full_id=37 by -4.5 (5.0 - 4.5 = 0.5 < 4.2 -> id=82 must win)
    std::vector<float> h_bias(kFullVocab, 0.0f);
    h_bias[37] = -4.5f;

    float* d_logits_sub = nullptr;
    float* d_logits_full = nullptr;
    float* d_bias = nullptr;
    int32_t* d_sub_to_id = nullptr;
    int32_t* d_ids_ref = nullptr;
    int32_t* d_ids_b = nullptr;
    float* d_probs_ref = nullptr;
    float* d_probs_b = nullptr;
    int32_t* d_tok_out = nullptr;
    rc::RuntimeControlState* h_ctl = nullptr;
    void* m_ctl_raw = nullptr;

    CHECK(archi::gpu::alloc_device(&d_logits_sub, kSubVocab * sizeof(float)));
    CHECK(archi::gpu::alloc_device(&d_logits_full, kFullVocab * sizeof(float)));
    CHECK(archi::gpu::alloc_device(&d_bias, kFullVocab * sizeof(float)));
    CHECK(archi::gpu::alloc_device(&d_sub_to_id, kSubVocab * sizeof(int32_t)));
    CHECK(archi::gpu::alloc_device(&d_ids_ref, sizeof(int32_t)));
    CHECK(archi::gpu::alloc_device(&d_ids_b, sizeof(int32_t)));
    CHECK(archi::gpu::alloc_device(&d_probs_ref, sizeof(float)));
    CHECK(archi::gpu::alloc_device(&d_probs_b, sizeof(float)));
    CHECK(archi::gpu::alloc_device(&d_tok_out, sizeof(int32_t)));
    CHECK(archi::gpu::alloc_host(&h_ctl, sizeof(rc::RuntimeControlState)));
    CHECK(archi::gpu::device_pointer(&m_ctl_raw, h_ctl));
    auto* m_ctl = static_cast<rc::RuntimeControlState*>(m_ctl_raw);
    *h_ctl = rc::RuntimeControlState{};

    CHECK(archi::gpu::copy(d_logits_sub, h_logits_sub.data(), kSubVocab * sizeof(float)));
    CHECK(archi::gpu::copy(d_logits_full, h_logits_full.data(), kFullVocab * sizeof(float)));
    CHECK(archi::gpu::copy(d_bias, h_bias.data(), kFullVocab * sizeof(float)));
    CHECK(archi::gpu::copy(d_sub_to_id, h_sub_to_id.data(), kSubVocab * sizeof(int32_t)));

    // 1) sample_tokens greedy: bias_scale=0.0 -> 37 (0-ULP neutral), bias_scale=1.0 -> 82
    ks::SamplerParams p;
    p.greedy = true;
    p.temperature = 0.0f;
    p.logit_bias = d_bias;
    p.bias_scale = 0.0f;
    ks::sample_tokens(d_logits_full, 1, kFullVocab, nullptr, 0, p, d_tok_out, nullptr);
    int32_t got = -1;
    CHECK(archi::gpu::copy(&got, d_tok_out, sizeof(int32_t)));
    CHECK(got == 37);

    p.bias_scale = 1.0f;
    ks::sample_tokens(d_logits_full, 1, kFullVocab, nullptr, 0, p, d_tok_out, nullptr);
    CHECK(archi::gpu::copy(&got, d_tok_out, sizeof(int32_t)));
    CHECK(got == 82);

    // 2) sample_tokens sampled (split path, top_k=8): bias_scale=0.0 vs nullptr exact match, bias_scale=1.0 suppresses 37
    ks::SamplerParams ps;
    ps.greedy = false;
    ps.temperature = 0.2f;
    ps.top_k = 8;
    ps.top_p = 1.0f;
    ps.seed = 12345;
    ps.counter = 7;
    ps.logit_bias = nullptr;
    ps.bias_scale = 1.0f;
    ks::sample_tokens(d_logits_full, 1, kFullVocab, nullptr, 0, ps, d_tok_out, nullptr);
    int32_t s_ref = -1;
    CHECK(archi::gpu::copy(&s_ref, d_tok_out, sizeof(int32_t)));

    ps.logit_bias = d_bias;
    ps.bias_scale = 0.0f;
    ks::sample_tokens(d_logits_full, 1, kFullVocab, nullptr, 0, ps, d_tok_out, nullptr);
    int32_t s_zero = -1;
    CHECK(archi::gpu::copy(&s_zero, d_tok_out, sizeof(int32_t)));
    CHECK(s_zero == s_ref);

    // 3) sample_greedy_prob_map_biased with sub_to_id + mapped 4 B scale toggling (0 -> 1 -> 0)
    ks::sample_greedy_prob_map(d_logits_sub, 1, kSubVocab, d_sub_to_id, d_ids_ref, d_probs_ref, nullptr);
    int32_t id_ref = -1;
    float prob_ref = 0.0f;
    CHECK(archi::gpu::copy(&id_ref, d_ids_ref, sizeof(int32_t)));
    CHECK(archi::gpu::copy(&prob_ref, d_probs_ref, sizeof(float)));
    CHECK(id_ref == 37);

    // scale = 0.0f -> bit-exact match with sample_greedy_prob_map
    rc::set_bias_scale(h_ctl, 0.0f);
    ks::sample_greedy_prob_map_biased(d_logits_sub, 1, kSubVocab, d_sub_to_id, d_bias, &m_ctl->bias_scale, d_ids_b, d_probs_b, nullptr);
    int32_t id_b = -1;
    float prob_b = 0.0f;
    CHECK(archi::gpu::copy(&id_b, d_ids_b, sizeof(int32_t)));
    CHECK(archi::gpu::copy(&prob_b, d_probs_b, sizeof(float)));
    CHECK(id_b == id_ref);
    CHECK(std::memcmp(&prob_b, &prob_ref, sizeof(float)) == 0);

    // scale = 1.0f (host 4 B update, same pointers) -> id=82 wins with exact FP64 reference prob
    rc::set_bias_scale(h_ctl, 1.0f);
    ks::sample_greedy_prob_map_biased(d_logits_sub, 1, kSubVocab, d_sub_to_id, d_bias, &m_ctl->bias_scale, d_ids_b, d_probs_b, nullptr);
    CHECK(archi::gpu::copy(&id_b, d_ids_b, sizeof(int32_t)));
    CHECK(archi::gpu::copy(&prob_b, d_probs_b, sizeof(float)));
    CHECK(id_b == 82);
    double ref_sum = 0.0;
    const double m_val = 4.2;
    for (int i = 0; i < kSubVocab; ++i) {
        const double sc = (double) h_logits_sub[i] + (double) h_bias[h_sub_to_id[i]];
        ref_sum += std::exp(sc - m_val);
    }
    const double expected_prob = 1.0 / ref_sum;
    CHECK(std::fabs((double) prob_b - expected_prob) <= 1e-5 * expected_prob);

    // scale back to 0.0f -> restores id=37 bit-identically
    rc::set_bias_scale(h_ctl, 0.0f);
    ks::sample_greedy_prob_map_biased(d_logits_sub, 1, kSubVocab, d_sub_to_id, d_bias, &m_ctl->bias_scale, d_ids_b, d_probs_b, nullptr);
    CHECK(archi::gpu::copy(&id_b, d_ids_b, sizeof(int32_t)));
    CHECK(archi::gpu::copy(&prob_b, d_probs_b, sizeof(float)));
    CHECK(id_b == id_ref && std::memcmp(&prob_b, &prob_ref, sizeof(float)) == 0);

    // 4) coupled_draft_sample with sub_to_id + bias_scale toggle
    const size_t sc_bytes = ks::coupled_draft_scratch_bytes(kSubVocab);
    void* d_scratch = nullptr;
    ks::SamplerParams* d_cp = nullptr;
    int32_t* d_ring = nullptr;
    int32_t* d_step = nullptr;
    float* d_logits_mut = nullptr;
    CHECK(archi::gpu::alloc_device(&d_scratch, sc_bytes));
    CHECK(archi::gpu::alloc_device(&d_cp, sizeof(ks::SamplerParams)));
    CHECK(archi::gpu::alloc_device(&d_ring, 64 * sizeof(int32_t)));
    CHECK(archi::gpu::alloc_device(&d_step, 4 * sizeof(int32_t)));
    CHECK(archi::gpu::alloc_device(&d_logits_mut, kSubVocab * sizeof(float)));

    std::vector<int32_t> h_ring(64, -1);
    int32_t h_step[4] = {0, 0, 10, 0};
    CHECK(archi::gpu::copy(d_ring, h_ring.data(), h_ring.size() * sizeof(int32_t)));
    CHECK(archi::gpu::copy(d_step, h_step, sizeof(h_step)));

    ks::SamplerParams cp_host;
    cp_host.greedy = false;
    cp_host.temperature = 0.01f;  // near-greedy deterministic pick
    cp_host.top_k = 8;
    cp_host.top_p = 1.0f;
    cp_host.seed = 42;
    cp_host.logit_bias = d_bias;
    cp_host.bias_scale = 1.0f;
    CHECK(archi::gpu::copy(d_cp, &cp_host, sizeof(ks::SamplerParams)));
    CHECK(archi::gpu::copy(d_logits_mut, h_logits_sub.data(), kSubVocab * sizeof(float)));
    ks::coupled_draft_sample(d_logits_mut, kSubVocab, d_sub_to_id, nullptr, kFullVocab,
                             d_cp, d_ring, 32, 0, d_step, d_scratch, d_ids_b, d_probs_b, nullptr);
    CHECK(archi::gpu::copy(&id_b, d_ids_b, sizeof(int32_t)));
    CHECK(id_b == 82);

    cp_host.bias_scale = 0.0f;
    CHECK(archi::gpu::copy(d_cp, &cp_host, sizeof(ks::SamplerParams)));
    CHECK(archi::gpu::copy(d_logits_mut, h_logits_sub.data(), kSubVocab * sizeof(float)));
    ks::coupled_draft_sample(d_logits_mut, kSubVocab, d_sub_to_id, nullptr, kFullVocab,
                             d_cp, d_ring, 32, 0, d_step, d_scratch, d_ids_b, d_probs_b, nullptr);
    CHECK(archi::gpu::copy(&id_b, d_ids_b, sizeof(int32_t)));
    CHECK(id_b == 37);

    archi::gpu::free(d_logits_mut);
    archi::gpu::free(d_step);
    archi::gpu::free(d_ring);
    archi::gpu::free(d_cp);
    archi::gpu::free(d_scratch);
    archi::gpu::free(h_ctl);
    archi::gpu::free(d_tok_out);
    archi::gpu::free(d_probs_b);
    archi::gpu::free(d_probs_ref);
    archi::gpu::free(d_ids_b);
    archi::gpu::free(d_ids_ref);
    archi::gpu::free(d_sub_to_id);
    archi::gpu::free(d_bias);
    archi::gpu::free(d_logits_full);
    archi::gpu::free(d_logits_sub);
}

}  // namespace

int main() {
    try {
        test_runtime_control_contract();
        test_ranges_and_registry();
        test_phase_tracker();
        test_serve_protocol_extensions();
        test_gpu_sampler_and_mtp_bias_parity();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        return 2;
    }
    std::printf("archi_lang_guard_test: %d/%d PASS\n", g_cases - g_fail, g_cases);
    return g_fail == 0 ? 0 : 1;
}
