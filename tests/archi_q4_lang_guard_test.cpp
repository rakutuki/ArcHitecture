// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
//
// tests/archi_q4_lang_guard_test.cpp - Wave 3b-2: unit + optional GPU parity test for the Q4 overlays
// (own/q4/runtime/{runtime_control,lang_guard,serve_protocol}_b70.hpp, own/q4/kernels/sampler_b70.hpp,
// include_q4/archi/kernels/sampler.hpp): context-aware TOK_BARE_LOWER_ASCII soft penalty
// (prev_ended_with_ja && !in_think && !in_code_block && !auto_relaxed) and the Wave 4a MTP window hooks.
// CPU sections run everywhere; the sampler parity section is skipped when no GPU is present.

#include "archi/core/gpu.hpp"
#include "archi/core/runtime.hpp"
#include "archi/kernels/sampler.hpp"
#include "kernels/sampler_b70.hpp"
#include "runtime/lang_guard_b70.hpp"
#include "runtime/runtime_control_b70.hpp"
#include "runtime/serve_protocol_b70.hpp"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

namespace rc = archi_own::rt_ctl;
namespace lg = archi_own::lang_guard;
namespace sp = archi_own::serve_proto;
namespace ks = archi::kernels;
namespace os = own::sampler_b70;

// ---- layout twin: SamplerParams (engine side) vs own::sampler_b70::Params (device side) ----
using OP = os::Params;
static_assert(sizeof(OP) == sizeof(ks::SamplerParams), "Q4 Params / SamplerParams size drift");
static_assert(offsetof(OP, top_k) == offsetof(ks::SamplerParams, top_k), "top_k");
static_assert(offsetof(OP, top_p) == offsetof(ks::SamplerParams, top_p), "top_p");
static_assert(offsetof(OP, temperature) == offsetof(ks::SamplerParams, temperature), "temperature");
static_assert(offsetof(OP, penalty_last_n) == offsetof(ks::SamplerParams, penalty_last_n), "penalty_last_n");
static_assert(offsetof(OP, seed) == offsetof(ks::SamplerParams, seed), "seed");
static_assert(offsetof(OP, counter) == offsetof(ks::SamplerParams, counter), "counter");
static_assert(offsetof(OP, greedy) == offsetof(ks::SamplerParams, greedy), "greedy");
static_assert(offsetof(OP, logit_bias) == offsetof(ks::SamplerParams, logit_bias), "logit_bias");
static_assert(offsetof(OP, gumbel) == offsetof(ks::SamplerParams, gumbel), "gumbel");
static_assert(offsetof(OP, bias_scale) == offsetof(ks::SamplerParams, bias_scale), "bias_scale");
static_assert(offsetof(OP, ctx_bias_mask) == offsetof(ks::SamplerParams, ctx_bias_mask), "ctx_bias_mask");
static_assert(offsetof(OP, ctx_bias_scale) == offsetof(ks::SamplerParams, ctx_bias_scale), "ctx_bias_scale");
static_assert(offsetof(OP, ctx_prev_ja_mask) == offsetof(ks::SamplerParams, ctx_prev_ja_mask), "ctx_prev_ja_mask");
static_assert(offsetof(OP, ctx_bias_mask) > offsetof(OP, bias_scale), "ctx fields are appended at the end");

namespace {

int g_cases = 0;
int g_fail = 0;

void check(bool ok, const char* expr, int line) {
    ++g_cases;
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL archi_q4_lang_guard_test.cpp:%d: %s\n", line, expr);
    }
}
#define CHECK(cond) check((cond), #cond, __LINE__)

void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value != nullptr ? value : "");
#else
    if (value != nullptr) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

bool bit(const std::vector<uint32_t>& w, int id) { return ((w[(size_t) id >> 5] >> (id & 31)) & 1u) != 0u; }

void test_runtime_control_q4() {
    rc::RuntimeControlState st{};
    CHECK(sizeof(st) == 64);
    CHECK(alignof(rc::RuntimeControlState) == 64);
    CHECK(offsetof(rc::RuntimeControlState, bias_scale) == 0);
    CHECK(offsetof(rc::RuntimeControlState, cvec_scale) == 4);
    CHECK(offsetof(rc::RuntimeControlState, flags) == 8);
    CHECK(offsetof(rc::RuntimeControlState, generation) == 12);
    CHECK(offsetof(rc::RuntimeControlState, ctx_bias_scale) == 16);
    CHECK(st.ctx_bias_scale == 0.0f && st.flags == 0u);

    rc::set_ctx_bias_scale(&st, -3.0f);
    CHECK(st.ctx_bias_scale == -3.0f);
    CHECK((st.flags & rc::kFlagCtxBiasActive) != 0u);
    CHECK(rc::kFlagCtxBiasActive == (1u << 3));
    CHECK(st.generation == 1u);
    CHECK(st.bias_scale == 0.0f && st.cvec_scale == 0.0f);
    rc::set_bias_scale(&st, 1.0f);
    CHECK((st.flags & rc::kFlagCtxBiasActive) != 0u && (st.flags & rc::kFlagBiasActive) != 0u);
    rc::set_ctx_bias_scale(&st, 0.0f);
    CHECK(st.ctx_bias_scale == 0.0f && (st.flags & rc::kFlagCtxBiasActive) == 0u);
    CHECK((st.flags & rc::kFlagBiasActive) != 0u && st.generation == 3u);
    rc::set_ctx_bias_scale(nullptr, 1.0f);   // no crash

    // ARCH_LANG_GUARD is a fallback only while ARCHI_LANG_GUARD (and its legacy twin) is unset.
    set_env("ARCHI_LANG_GUARD", nullptr);
    set_env("STRATA_LANG_GUARD", nullptr);
    set_env("ARCH_LANG_GUARD", nullptr);
    CHECK(!rc::lang_guard_kill_switched());
    set_env("ARCH_LANG_GUARD", "0");
    CHECK(rc::lang_guard_kill_switched());
    set_env("ARCHI_LANG_GUARD", "1");   // canonical name wins
    CHECK(!rc::lang_guard_kill_switched());
    set_env("ARCHI_LANG_GUARD", "off");
    set_env("ARCH_LANG_GUARD", "1");
    CHECK(rc::lang_guard_kill_switched());
    set_env("ARCHI_LANG_GUARD", nullptr);
    set_env("ARCH_LANG_GUARD", nullptr);
    CHECK(!rc::lang_guard_kill_switched());
    // legacy string helpers unchanged
    CHECK(rc::lang_guard_kill_switched_str("0") && !rc::lang_guard_kill_switched_str("1"));
}

void test_registry_ctx() {
    constexpr int64_t kV = 512;
    std::string err;
    lg::BiasGroupRegistry reg;

    CHECK(reg.define_meta("think_end=3 think_start=2 fence=50 bt1=51 bt2=52 ends_ja=100-103,200", kV, err));
    CHECK(reg.meta().think_end_id == 3 && reg.meta().think_start_id == 2);
    CHECK(reg.meta().ends_ja_ids.size() == 5 && reg.meta().ends_ja_ids.front() == 100 && reg.meta().ends_ja_ids.back() == 200);
    CHECK(reg.define_meta("ends_ja=-", kV, err) && reg.meta().ends_ja_ids.empty() && reg.meta().think_start_id == 2);
    CHECK(reg.define_meta("ends_ja=100-103,200", kV, err));
    CHECK(!reg.define_meta("think_start=512", kV, err));
    CHECK(!reg.define_meta("ends_ja=600", kV, err));
    CHECK(reg.meta().think_start_id == 2);   // a failed update leaves the meta untouched

    // before BIAS_CTX: everything collapses
    std::vector<uint32_t> words;
    float pen = 1.0f;
    bool has = true;
    CHECK(reg.compose_request_ctx_mask("default", "", kV, words, pen, has, err));
    CHECK(!has && words.empty() && pen == 0.0f);

    size_t cnt = 0;
    CHECK(!reg.define_ctx_mask("-3.0", kV, cnt, err));
    CHECK(!reg.define_ctx_mask("-300 10-12", kV, cnt, err));
    CHECK(!reg.define_ctx_mask("-3.0 10-600", kV, cnt, err));
    CHECK(!reg.define_ctx_mask("nan 10", kV, cnt, err));
    CHECK(reg.define_ctx_mask("-3.0 20,10-12,11", kV, cnt, err));
    CHECK(cnt == 4 && reg.ctx_count() == 4 && reg.ctx_default_penalty() == -3.0f);

    // default penalty, whole set
    CHECK(reg.compose_request_ctx_mask("default", "", kV, words, pen, has, err));
    CHECK(has && pen == -3.0f && words.size() == (size_t) ((kV + 31) / 32));
    CHECK(bit(words, 10) && bit(words, 11) && bit(words, 12) && bit(words, 20));
    CHECK(!bit(words, 9) && !bit(words, 13) && !bit(words, 19) && !bit(words, 21) && !bit(words, 511));

    // explicit penalty + allow-list clears bits
    CHECK(reg.compose_request_ctx_mask("-4.5", "11,20", kV, words, pen, has, err));
    CHECK(has && pen == -4.5f && bit(words, 10) && !bit(words, 11) && bit(words, 12) && !bit(words, 20));

    // everything allowed -> collapse
    CHECK(reg.compose_request_ctx_mask("default", "10-12,20", kV, words, pen, has, err));
    CHECK(!has && words.empty() && pen == 0.0f);

    // off / 0 / empty
    for (const char* spec : {"", "off", "0"}) {
        has = true;
        pen = 9.0f;
        words.assign(4, 1u);
        CHECK(reg.compose_request_ctx_mask(spec, "", kV, words, pen, has, err));
        CHECK(!has && words.empty() && pen == 0.0f);
    }
    // 0.0 spelled differently collapses too
    CHECK(reg.compose_request_ctx_mask("0.0", "", kV, words, pen, has, err));
    CHECK(!has && words.empty() && pen == 0.0f);

    // errors
    CHECK(!reg.compose_request_ctx_mask("abc", "", kV, words, pen, has, err) && !has);
    CHECK(!reg.compose_request_ctx_mask("500", "", kV, words, pen, has, err));
    CHECK(!reg.compose_request_ctx_mask("-3", "9999", kV, words, pen, has, err));

    // BIAS_CTX with an empty id set: stored, inert
    CHECK(reg.define_ctx_mask("-2 -", kV, cnt, err) && cnt == 0);
    CHECK(reg.compose_request_ctx_mask("default", "", kV, words, pen, has, err) && !has && words.empty());

    CHECK(reg.define_ctx_mask("-3.0 10-12", kV, cnt, err));
    reg.clear();
    CHECK(reg.ctx_count() == 0 && reg.ctx_default_penalty() == 0.0f && reg.meta().ends_ja_ids.empty() &&
          reg.meta().think_start_id == -1);
    CHECK(reg.compose_request_ctx_mask("default", "", kV, words, pen, has, err) && !has);
}

void test_tracker_ctx() {
    lg::BiasMeta meta;
    meta.think_end_id = 3;
    meta.think_start_id = 2;
    meta.fence_ids = {50};
    meta.bt1_ids = {51};
    meta.bt2_ids = {52};
    meta.ends_ja_ids = {100, 101, 102, 103, 200};

    // ctx-only request, <think> first
    lg::LangGuardPhaseTracker tr;
    tr.reset(meta, lg::BiasPhase::AfterThink, true, 3, nullptr, true, -3.0f);
    CHECK(tr.active_request() && tr.in_think());
    CHECK(!tr.ctx_active() && tr.active_ctx_scale() == 0.0f);
    tr.on_token(100);   // inside think: nothing changes
    CHECK(tr.in_think() && tr.active_ctx_scale() == 0.0f);
    tr.on_token(3);
    CHECK(!tr.in_think() && tr.ctx_active() && tr.active_ctx_scale() == -3.0f);

    // code fence suspends, a second fence resumes
    tr.on_token(50);
    CHECK(tr.in_code_block() && tr.active_ctx_scale() == 0.0f);
    tr.on_token(50);
    CHECK(!tr.in_code_block() && tr.active_ctx_scale() == -3.0f);
    // split backticks 1 + 2
    tr.on_token(51);
    tr.on_token(52);
    CHECK(tr.in_code_block() && tr.active_ctx_scale() == 0.0f);
    tr.on_token(51);
    tr.on_token(52);
    CHECK(!tr.in_code_block() && tr.active_ctx_scale() == -3.0f);

    // <think> re-entry (AfterThink mode only)
    tr.on_token(2);
    CHECK(tr.in_think() && tr.active_ctx_scale() == 0.0f);
    tr.on_token(3);
    CHECK(!tr.in_think() && tr.active_ctx_scale() == -3.0f);

    // ctx-only never auto-relaxes
    for (int i = 0; i < 10; ++i) tr.on_token(100);
    CHECK(!tr.auto_relaxed() && tr.active_ctx_scale() == -3.0f);

    // Always mode: <think> start is ignored
    lg::LangGuardPhaseTracker al;
    al.reset(meta, lg::BiasPhase::Always, true, 3, nullptr, true, -4.5f);
    CHECK(!al.in_think() && al.active_ctx_scale() == -4.5f);
    al.on_token(2);
    CHECK(!al.in_think() && al.active_ctx_scale() == -4.5f);

    // combined with a guard bias: relax_run hits switch both scales off
    std::vector<float> bias(64, 0.0f);
    bias[20] = -4.5f;
    lg::LangGuardPhaseTracker both;
    both.reset(meta, lg::BiasPhase::Always, true, 3, &bias, true, -3.0f);
    CHECK(both.active_scale() == 1.0f && both.active_ctx_scale() == -3.0f);
    both.on_token(20);
    both.on_token(20);
    CHECK(!both.auto_relaxed() && both.active_ctx_scale() == -3.0f);
    both.on_token(20);
    CHECK(both.auto_relaxed() && both.active_scale() == 0.0f && both.active_ctx_scale() == 0.0f);

    // guard bias only (old 5-argument reset): ctx stays off
    lg::LangGuardPhaseTracker legacy;
    legacy.reset(meta, lg::BiasPhase::Always, true, 3, &bias);
    CHECK(legacy.active_scale() == 1.0f && !legacy.ctx_active() && legacy.active_ctx_scale() == 0.0f);

    // ctx enabled but zero penalty: inactive request
    lg::LangGuardPhaseTracker zero;
    zero.reset(meta, lg::BiasPhase::Always, true, 3, nullptr, true, 0.0f);
    CHECK(!zero.active_request() && !zero.ctx_active());
    zero.reset_inactive();
    CHECK(!zero.active_request() && zero.active_ctx_scale() == 0.0f);

    // AQ-1c: ThinkLite - half-strength lexical bias inside <think>, ctx bias off, full after </think>
    CHECK(lg::parse_bias_phase("think_lite") == lg::BiasPhase::ThinkLite);
    CHECK(lg::parse_bias_phase(" think_lite ") == lg::BiasPhase::ThinkLite);
    CHECK(lg::parse_bias_phase("after_think") == lg::BiasPhase::AfterThink);
    CHECK(lg::parse_bias_phase("bogus") == lg::BiasPhase::Always);
    {
        lg::LangGuardPhaseTracker tl;
        tl.reset(meta, lg::BiasPhase::ThinkLite, true, 0, &bias, true, -3.0f);
        CHECK(tl.in_think() && tl.active_scale() == 0.5f && !tl.ctx_active() && tl.active_ctx_scale() == 0.0f);
        tl.on_token(100);   // inside <think>: unchanged
        CHECK(tl.in_think() && tl.active_scale() == 0.5f && tl.active_ctx_scale() == 0.0f);
        tl.on_token(3);     // </think>
        CHECK(!tl.in_think() && tl.active_scale() == 1.0f && tl.ctx_active() && tl.active_ctx_scale() == -3.0f);
        tl.on_token(2);     // <think> re-entry
        CHECK(tl.in_think() && tl.active_scale() == 0.5f && !tl.ctx_active() && tl.active_ctx_scale() == 0.0f);
        tl.on_token(3);
        CHECK(!tl.in_think() && tl.active_scale() == 1.0f);
        tl.on_token(50);    // code fence opens
        CHECK(tl.in_code_block() && tl.active_scale() == 0.0f && tl.active_ctx_scale() == 0.0f);
        tl.on_token(50);
        CHECK(!tl.in_code_block() && tl.active_scale() == 1.0f);

        // guard-bias-only request (no ctx) behaves the same for the lexical scale
        lg::LangGuardPhaseTracker tl2;
        tl2.reset(meta, lg::BiasPhase::ThinkLite, true, 0, &bias);
        CHECK(tl2.in_think() && tl2.active_scale() == 0.5f && !tl2.ctx_active());
        // no think_end_id in the vocabulary: ThinkLite degrades to full-strength from the start
        lg::BiasMeta nometa = meta;
        nometa.think_end_id = -1;
        lg::LangGuardPhaseTracker tl3;
        tl3.reset(nometa, lg::BiasPhase::ThinkLite, true, 0, &bias);
        CHECK(!tl3.in_think() && tl3.active_scale() == 1.0f);
    }

    // prev-JA mask over MTP-style windows
    lg::LangGuardPhaseTracker m;
    m.reset(meta, lg::BiasPhase::Always, true, 3, nullptr, true, -3.0f);
    const int32_t w4[4] = {100, 7, 200, 9};
    CHECK(m.compute_prev_ja_mask(w4, 4) == 0b0101u);
    CHECK(m.compute_prev_ja_mask(w4, 2) == 0b0001u);
    CHECK(m.compute_prev_ja_mask(w4, 0) == 0u);
    CHECK(m.compute_prev_ja_mask(nullptr, 4) == 0u);
    const int32_t w4b[4] = {7, 103, 8, 101};
    CHECK(m.compute_prev_ja_mask(w4b, 4) == 0b1010u);
    CHECK(m.token_ends_ja(102) && !m.token_ends_ja(104));
    std::vector<int32_t> big(40, 5);
    big[31] = 100;
    big[35] = 100;
    CHECK(m.compute_prev_ja_mask(big.data(), 40) == (1u << 31));
    lg::LangGuardPhaseTracker none;   // never reset: no meta
    CHECK(none.compute_prev_ja_mask(w4, 4) == 0u && !none.token_ends_ja(100));
}

void test_protocol_q4() {
    using K = sp::CommandKind;
    {
        const auto c = sp::parse_serve_command("BIAS_CTX -3.0 10-20,30");
        CHECK(c.kind == K::BiasCtx && c.text == "-3.0 10-20,30");
        CHECK(sp::parse_serve_command("BIAS_DEF a -1 1").kind == K::BiasDef);
        CHECK(sp::parse_serve_command("BIAS_CLEAR").kind == K::BiasClear);
    }
    {
        sp::SamplingSpec spec;
        const auto hdr = sp::parse_gen_header("GEN 16 bias_ctx_pen=-3 bias_groups=ja_zh bias_allow=5 1,2,3", false, spec);
        CHECK(hdr.max_new == 16 && spec.bias_ctx_pen == "-3" && spec.bias_groups == "ja_zh" && spec.bias_allow == "5");
        CHECK(std::string(hdr.ids_begin) == "1,2,3");
        sp::SamplingSpec s2;
        CHECK(sp::parse_gen_header("GEN 4 bias_ctx_pen=default 9", false, s2).max_new == 4 && s2.bias_ctx_pen == "default");
        sp::SamplingSpec s3;
        sp::parse_gen_header("GEN 4 9", false, s3);
        CHECK(s3.bias_ctx_pen.empty());
    }
    {
        sp::InfoFields f;
        f.context = 262144; f.kv = "int8"; f.cvec = "none"; f.spec_window = "auto";
        f.experts_ram = "arena"; f.igc_workaround = "none"; f.engine = "architec-q4-test";
        CHECK(f.bias_ctx == 1 && f.bias_think_lite == 1);
        const std::string info = sp::format_info(f);
        CHECK(info.find(" rt_ctl=1 bias_def=1 bias_ctx=1 bias_think_lite=1 cvec_loaded=0 ") != std::string::npos);
        f.bias_ctx = 0;
        CHECK(sp::format_info(f).find(" bias_def=1 bias_ctx=0 ") != std::string::npos);
    }
}

void test_ctx_bias_for_row_cpu() {
    std::vector<uint32_t> mask(16, 0u);
    mask[1] = 1u << 5;   // id 37
    os::Params p;
    CHECK(os::ctx_bias_for_row(p, 0, 37) == 0.0f);   // no mask
    p.ctx_bias_mask = mask.data();
    CHECK(os::ctx_bias_for_row(p, 0, 37) == 0.0f);   // scale 0
    p.ctx_bias_scale = -3.0f;
    CHECK(os::ctx_bias_for_row(p, 0, 37) == 0.0f);   // no row bit
    p.ctx_prev_ja_mask = 0b0101u;
    CHECK(os::ctx_bias_for_row(p, 0, 37) == -3.0f);
    CHECK(os::ctx_bias_for_row(p, 1, 37) == 0.0f);
    CHECK(os::ctx_bias_for_row(p, 2, 37) == -3.0f);
    CHECK(os::ctx_bias_for_row(p, 3, 37) == 0.0f);
    CHECK(os::ctx_bias_for_row(p, 0, 36) == 0.0f && os::ctx_bias_for_row(p, 0, 38) == 0.0f);
    CHECK(os::ctx_bias_for_row(p, -1, 37) == 0.0f && os::ctx_bias_for_row(p, 32, 37) == 0.0f);
    p.ctx_prev_ja_mask = 0x80000000u;
    CHECK(os::ctx_bias_for_row(p, 31, 37) == -3.0f);
}

void test_gpu_ctx_sampler_parity() {
    if (archi::core::Runtime::count() <= 0) {
        std::printf("INFO: no GPU available, skipping Q4 ctx-bias sampler parity section\n");
        return;
    }
    constexpr int kV = 512;
    constexpr int kRows = 4;
    std::vector<float> h_logits((size_t) kRows * kV, -2.0f);
    for (int r = 0; r < kRows; ++r) {
        h_logits[(size_t) r * kV + 37] = 5.0f;   // untouched winner
        h_logits[(size_t) r * kV + 82] = 4.2f;   // runner-up once 37 is penalized by -3 (5 - 3 = 2 < 4.2)
    }
    std::vector<uint32_t> h_mask_src((size_t) (kV + 31) / 32, 0u);
    h_mask_src[37 >> 5] |= 1u << (37 & 31);

    float* d_logits = nullptr;
    int32_t* d_out = nullptr;
    uint32_t* h_mask = nullptr;
    void* m_mask_raw = nullptr;
    CHECK(archi::gpu::alloc_device(&d_logits, h_logits.size() * sizeof(float)));
    CHECK(archi::gpu::alloc_device(&d_out, kRows * sizeof(int32_t)));
    CHECK(archi::gpu::alloc_host(&h_mask, h_mask_src.size() * sizeof(uint32_t)));
    CHECK(archi::gpu::device_pointer(&m_mask_raw, h_mask));
    std::memcpy(h_mask, h_mask_src.data(), h_mask_src.size() * sizeof(uint32_t));
    std::atomic_thread_fence(std::memory_order_seq_cst);
    CHECK(archi::gpu::copy(d_logits, h_logits.data(), h_logits.size() * sizeof(float)));
    const auto* m_mask = static_cast<const uint32_t*>(m_mask_raw);

    auto run = [&](ks::SamplerParams p, int32_t (&got)[kRows]) {
        ks::sample_tokens(d_logits, kRows, kV, nullptr, 0, p, d_out, nullptr);
        CHECK(archi::gpu::copy(got, d_out, kRows * sizeof(int32_t)));
    };

    int32_t got[kRows] = {-1, -1, -1, -1};

    // greedy: rows 0,2 penalized -> 82; rows 1,3 untouched -> 37
    ks::SamplerParams g;
    g.greedy = true;
    g.temperature = 0.0f;
    run(g, got);
    CHECK(got[0] == 37 && got[1] == 37 && got[2] == 37 && got[3] == 37);   // no ctx fields: baseline
    g.ctx_bias_mask = m_mask;
    g.ctx_bias_scale = -3.0f;
    g.ctx_prev_ja_mask = 0b0101u;
    run(g, got);
    CHECK(got[0] == 82 && got[1] == 37 && got[2] == 82 && got[3] == 37);
    g.ctx_bias_scale = 0.0f;   // scale off: bit-identical baseline
    run(g, got);
    CHECK(got[0] == 37 && got[1] == 37 && got[2] == 37 && got[3] == 37);
    g.ctx_bias_scale = -3.0f;
    g.ctx_prev_ja_mask = 0u;   // no JA row
    run(g, got);
    CHECK(got[0] == 37 && got[1] == 37 && got[2] == 37 && got[3] == 37);
    g.ctx_prev_ja_mask = 0b1010u;
    run(g, got);
    CHECK(got[0] == 37 && got[1] == 82 && got[2] == 37 && got[3] == 82);

    // sampled (split path, near-greedy temperature): same row pattern
    ks::SamplerParams s;
    s.greedy = false;
    s.temperature = 0.01f;
    s.top_k = 8;
    s.top_p = 1.0f;
    s.seed = 4242;
    s.counter = 3;
    run(s, got);
    CHECK(got[0] == 37 && got[1] == 37 && got[2] == 37 && got[3] == 37);
    s.ctx_bias_mask = m_mask;
    s.ctx_bias_scale = -3.0f;
    s.ctx_prev_ja_mask = 0b0101u;
    run(s, got);
    CHECK(got[0] == 82 && got[1] == 37 && got[2] == 82 && got[3] == 37);
    s.ctx_bias_scale = 0.0f;
    run(s, got);
    CHECK(got[0] == 37 && got[1] == 37 && got[2] == 37 && got[3] == 37);

    archi::gpu::free(h_mask);
    archi::gpu::free(d_out);
    archi::gpu::free(d_logits);
}

}  // namespace

int main() {
    try {
        test_runtime_control_q4();
        test_registry_ctx();
        test_tracker_ctx();
        test_protocol_q4();
        test_ctx_bias_for_row_cpu();
        test_gpu_ctx_sampler_parity();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        return 2;
    }
    std::printf("archi_q4_lang_guard_test: %d/%d PASS\n", g_cases - g_fail, g_cases);
    return g_fail == 0 ? 0 : 1;
}
