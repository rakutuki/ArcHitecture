// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
//
// tests/archi_q4_batch_test.cpp - Wave 3c (Track A): CPU-only unit tests of the Q4 limited-parallelism logic, no GPU and no engine
// library (header-only code under test):
//   * q4_vram::plan_batch_admission / estimate_slot_mtp_vram_bytes   (own/q4/runtime/q4_vram_budget.hpp)
//   * batch_sched_q4::plan_slot_draft_budget / select_rows_q4 / decide_keep_multi   (own/q4/runtime/batch_scheduler_q4.hpp)
//   * four concurrent LangGuardPhaseTracker instances (per-slot Language Guard isolation)   (own/q4/runtime/lang_guard_b70.hpp)
//   * the --batch 0|auto|N / ARCHI_BATCH / ARCHI_BATCH_DISABLE command line   (own/q4/runtime/cli_options_b70.hpp)
//   * StateSlotKey / LayerSlotLayout unchanged   (own/q4/runtime/state_slot_key_q4.hpp)

#include "runtime/batch_scheduler_q4.hpp"
#include "runtime/cli_options_b70.hpp"
#include "runtime/lang_guard_b70.hpp"
#include "runtime/q4_vram_budget.hpp"
#include "runtime/state_slot_key_q4.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

namespace qv = archi_own::q4_vram;
namespace bq = archi_own::batch_sched_q4;
namespace lg = archi_own::lang_guard;
namespace ss = archi_own::state_slot_q4;

namespace {

int g_cases = 0, g_fail = 0;
void check(bool ok, const char* expr, int line) {
    ++g_cases;
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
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

constexpr uint64_t MiB = 1ull << 20;

void clear_batch_env() {
    set_env("ARCHI_BATCH_DISABLE", nullptr);
    set_env("STRATA_BATCH_DISABLE", nullptr);
    set_env("ARCHI_BATCH", nullptr);
    set_env("STRATA_BATCH", nullptr);
    set_env("ARCHI_Q4_BATCH_MULTI_DRAFT", nullptr);
    set_env("STRATA_Q4_BATCH_MULTI_DRAFT", nullptr);
}

// ---- 1. VRAM batch admission ----

// B70 32 GB, AD-472 shape: 19.922 GiB of experts (20400 MiB), a 867 MiB slot session, a 105 MiB slot drafter, the main drafter
// binding about 606 MiB.
qv::BatchAdmissionPlan b70(int64_t budget_mib, int requested, bool autob, bool mtp = true, uint64_t start_free_mib = 31800,
                           uint64_t cur_free_mib = 28500) {
    return qv::plan_batch_admission(budget_mib, start_free_mib * MiB, cur_free_mib * MiB, 20400 * MiB, 867 * MiB, 105 * MiB,
                                    606 * MiB, requested, autob, mtp);
}

void test_admission_32gb() {
    clear_batch_env();
    const auto a = b70(0, 0, true);
    CHECK(a.admitted_slots == 4);
    CHECK(a.max_fit_slots >= 4);
    CHECK(a.surplus_bytes > 4 * a.per_slot_bytes);
    CHECK(a.per_slot_bytes == (867 + 105 + 4) * MiB);
    CHECK(std::strcmp(a.reason, "ok") == 0);
    // explicit counts on 32 GB: exactly what was asked
    for (int n = 2; n <= 4; ++n) {
        const auto e = b70(0, n, false);
        CHECK(e.admitted_slots == n);
        CHECK(std::strcmp(e.reason, "ok") == 0);
    }
    // --batch 8: clamped to what fits, never beyond the surplus
    const auto big = b70(0, 8, false);
    CHECK(big.admitted_slots >= 2 && big.admitted_slots <= 8);
    CHECK(big.admitted_slots == big.max_fit_slots);
    CHECK((uint64_t) big.admitted_slots * big.per_slot_bytes <= big.surplus_bytes);
    CHECK(std::strcmp(big.reason, "clamped_by_vram_budget") == 0);
    // --batch 16 is bounded by the window (verify_max_t = 8) as well
    const auto huge = qv::plan_batch_admission(0, 80000 * MiB, 80000 * MiB, 20400 * MiB, 867 * MiB, 105 * MiB, 606 * MiB, 16, false, true);
    CHECK(huge.admitted_slots == 8);
    // auto on a card with room for more than the auto cap still stops at kDefaultAutoMaxBatch
    const auto cap = qv::plan_batch_admission(0, 80000 * MiB, 80000 * MiB, 20400 * MiB, 867 * MiB, 105 * MiB, 606 * MiB, 0, true, true);
    CHECK(cap.admitted_slots == qv::kDefaultAutoMaxBatch && qv::kDefaultAutoMaxBatch == 4);
    // without a slot drafter a slot is cheaper
    const auto nm = b70(0, 0, true, false);
    CHECK(nm.per_slot_bytes == (867 + 4) * MiB && nm.admitted_slots == 4);
    // off: neither auto nor a count of two
    CHECK(b70(0, 0, false).admitted_slots == 0 && std::strcmp(b70(0, 0, false).reason, "disabled") == 0);
    CHECK(b70(0, 1, false).admitted_slots == 0);
    // constants of the contract
    CHECK(qv::kBatchGraphAndWddmReserveBytes == 1280 * MiB);
    CHECK(qv::kSlotLangGuardReserveBytes == 4 * MiB);
    CHECK(qv::kDefaultSlotMtpBytes == 112 * MiB);
}

void test_admission_small_cards() {
    clear_batch_env();
    // 10 GB B570 (budget 9728 MiB), 12 GB B580, 16 GB Pro B50, a 5 GB floor: no slot for auto AND for an explicit 4, and the
    // reason says the full expert set is what could not be kept
    for (int64_t budget : {int64_t(9728), int64_t(12288), int64_t(16384), int64_t(5120)}) {
        for (int pass = 0; pass < 2; ++pass) {
            const auto p = pass == 0 ? b70(budget, 0, true) : b70(budget, 4, false);
            CHECK(p.admitted_slots == 0);
            CHECK(std::strcmp(p.reason, "insufficient_vram_for_full_experts_and_batch") == 0);
            CHECK(p.max_fit_slots < 2);
        }
    }
    // a budget that is generous but a card that really is small (24 GB free, budget unlimited): 20400 + reserves leave < 2 slots
    const auto small_card = qv::plan_batch_admission(0, 24000 * MiB, 22000 * MiB, 20400 * MiB, 867 * MiB, 105 * MiB, 606 * MiB, 4, false, true);
    CHECK(small_card.admitted_slots == 0);
    // the surplus is what is left beside the FULL expert set: shrinking the experts (UD-IQ4_XS, 16.25 GiB) makes room again
    const auto iq4 = qv::plan_batch_admission(0, 24000 * MiB, 22000 * MiB, 16640 * MiB, 867 * MiB, 105 * MiB, 606 * MiB, 4, false, true);
    CHECK(iq4.admitted_slots >= 2);
}

void test_admission_kill_switch() {
    clear_batch_env();
    set_env("ARCHI_BATCH_DISABLE", "1");
    CHECK(qv::batch_kill_switched());
    const auto a = b70(0, 0, true);
    CHECK(a.admitted_slots == 0 && std::strcmp(a.reason, "kill_switch") == 0);
    const auto n = b70(0, 4, false);
    CHECK(n.admitted_slots == 0 && std::strcmp(n.reason, "kill_switch") == 0);
    set_env("ARCHI_BATCH_DISABLE", "0");
    CHECK(!qv::batch_kill_switched());
    CHECK(b70(0, 0, true).admitted_slots == 4);
    set_env("ARCHI_BATCH_DISABLE", "");
    CHECK(!qv::batch_kill_switched());
    clear_batch_env();
    CHECK(!qv::batch_kill_switched());
}

void test_slot_mtp_estimate() {
    // 32K INT8: 32768 x 1056 B + 5 x 248320 x 4 B + 48 MiB
    CHECK(qv::estimate_slot_mtp_vram_bytes(32768, true, 5) == 32768ull * 1056 + 5ull * 248320 * 4 + 48 * MiB);
    CHECK(qv::estimate_slot_mtp_vram_bytes(0, true, 5) == qv::estimate_slot_mtp_vram_bytes(32768, true, 5));   // 0 = 32K window
    CHECK(qv::estimate_slot_mtp_vram_bytes(32768, false, 5) == 32768ull * 2048 + 5ull * 248320 * 4 + 48 * MiB);
    CHECK(qv::estimate_slot_mtp_vram_bytes(32768, true, 3) < qv::estimate_slot_mtp_vram_bytes(32768, true, 5));
    // within the conservative default the batch plan uses
    CHECK(qv::estimate_slot_mtp_vram_bytes(32768, true, 5) <= qv::kDefaultSlotMtpBytes);
}

// ---- 2. dynamic draft budget ----

void test_draft_budget() {
    clear_batch_env();
    CHECK(bq::plan_slot_draft_budget(1, 5, 8, true) == 4);
    CHECK(bq::plan_slot_draft_budget(2, 5, 8, true) == 3);
    CHECK(bq::plan_slot_draft_budget(3, 5, 8, true) == 1);
    CHECK(bq::plan_slot_draft_budget(4, 5, 8, true) == 1);
    CHECK(bq::plan_slot_draft_budget(8, 5, 8, true) == 1);
    for (int a = 1; a <= 4; ++a) CHECK(bq::plan_slot_draft_budget(a, 5, 8, false) == 1);   // kill switch: one proposal
    CHECK(bq::plan_slot_draft_budget(0, 5, 8, true) == 1);
    CHECK(bq::plan_slot_draft_budget(1, 1, 8, true) == 1);     // max_spec < 2: nothing to draft
    CHECK(bq::plan_slot_draft_budget(1, 3, 8, true) == 2);     // bounded by --spec - 1
    CHECK(bq::plan_slot_draft_budget(2, 3, 8, true) == 2);
    CHECK(bq::plan_slot_draft_budget(1, 8, 8, true) == 4);     // and by 4
    CHECK(bq::plan_slot_draft_budget(1, 5, 4, true) == 3);     // a 4-row window: three proposals at most
    // rows never exceed the window: A slots x (1 + k) <= verify_max_t whenever A fits at all
    for (int a = 1; a <= 4; ++a) CHECK(a * (1 + bq::plan_slot_draft_budget(a, 5, 8, true)) <= 8);
    set_env("ARCHI_Q4_BATCH_MULTI_DRAFT", "0");
    CHECK(!bq::multi_draft_enabled());
    set_env("ARCHI_Q4_BATCH_MULTI_DRAFT", "1");
    CHECK(bq::multi_draft_enabled());
    clear_batch_env();
    CHECK(bq::multi_draft_enabled());
}

// ---- 3. row selection and the acceptance chain ----

struct TSlot {
    bool active = false;
    int32_t x = 0;
    int64_t p = 0;
    bool draft_ready = false;
    int32_t draft_count = 0;
    std::array<int32_t, 8> draft{};
};

std::vector<TSlot> make_slots(int n_slots, const std::vector<int>& active_ids, int draft_count) {
    std::vector<TSlot> v((size_t) n_slots);
    for (int b : active_ids) {
        TSlot& s = v[(size_t) b];
        s.active = true;
        s.x = 1000 + b;
        s.p = 100 * (b + 1);
        s.draft_ready = true;
        s.draft_count = draft_count;
        for (int j = 0; j < 8; ++j) s.draft[(size_t) j] = 2000 + 10 * b + j;
    }
    return v;
}

struct Sel {
    bq::MultiRowSelect r;
    int rows[8] = {}, first[8] = {}, span[8] = {}, active[8] = {};
    int32_t tok[8] = {};
    int64_t pos[8] = {};
};

Sel select(const std::vector<TSlot>& bs, bool mtp, int spec, bool multi, size_t& cursor) {
    Sel s;
    s.r = bq::select_rows_q4(bs, mtp, spec, 8, multi, cursor, s.rows, s.tok, s.pos, s.first, s.span, s.active);
    return s;
}

void test_select_rows() {
    clear_batch_env();
    size_t cur = 0;
    {   // 1 active slot (slot 2): its token + 4 proposals = 5 rows
        const auto bs = make_slots(4, {2}, 4);
        const Sel s = select(bs, true, 5, true, cur);
        CHECK(s.r.ok && s.r.A == 1 && s.r.S == 5);
        CHECK(s.active[0] == 2 && s.first[0] == 0 && s.span[0] == 5);
        CHECK(s.tok[0] == 1002 && s.pos[0] == 300);
        for (int j = 0; j < 4; ++j) CHECK(s.tok[1 + j] == 2020 + j && s.pos[1 + j] == 301 + j && s.rows[1 + j] == 2);
        CHECK(s.rows[0] == 2);
    }
    {   // a slot that offers fewer proposals than the budget takes fewer rows
        const auto bs = make_slots(4, {1}, 1);
        const Sel s = select(bs, true, 5, true, cur);
        CHECK(s.r.S == 2 && s.span[0] == 2);
    }
    {   // 2 active slots: 4 rows each = the whole window
        const auto bs = make_slots(4, {0, 3}, 3);
        const Sel s = select(bs, true, 5, true, cur);
        CHECK(s.r.ok && s.r.A == 2 && s.r.S == 8);
        CHECK(s.active[0] == 0 && s.active[1] == 3 && s.span[0] == 4 && s.span[1] == 4);
        CHECK(s.first[0] == 0 && s.first[1] == 4);
        CHECK(s.tok[4] == 1003 && s.pos[4] == 400 && s.tok[7] == 2032 && s.pos[7] == 403);
        for (int t = 0; t < 4; ++t) CHECK(s.rows[t] == 0 && s.rows[4 + t] == 3);   // a slot's rows are contiguous
    }
    {   // 3 active: 1 proposal each = 6 rows
        const auto bs = make_slots(4, {0, 1, 3}, 4);
        const Sel s = select(bs, true, 5, true, cur);
        CHECK(s.r.A == 3 && s.r.S == 6);
        for (int a = 0; a < 3; ++a) CHECK(s.span[a] == 2 && s.first[a] == 2 * a);
    }
    {   // 4 active: 1 proposal each = 8 rows
        const auto bs = make_slots(4, {0, 1, 2, 3}, 4);
        const Sel s = select(bs, true, 5, true, cur);
        CHECK(s.r.A == 4 && s.r.S == 8);
        for (int a = 0; a < 4; ++a) CHECK(s.span[a] == 2 && s.active[a] == a);
    }
    {   // multi-draft off: one proposal even for a lone slot
        const auto bs = make_slots(4, {1}, 4);
        const Sel s = select(bs, true, 5, false, cur);
        CHECK(s.r.S == 2 && s.span[0] == 2);
    }
    {   // --spec 3: at most 2 proposals
        const auto bs = make_slots(4, {1}, 4);
        const Sel s = select(bs, true, 3, true, cur);
        CHECK(s.r.S == 3 && s.span[0] == 3);
    }
    {   // a live slot without a draft (draft_count > 0) is still an error, not a silent skip
        auto bs = make_slots(4, {0, 1}, 2);
        bs[1].draft_ready = false;
        const Sel s = select(bs, true, 5, true, cur);
        CHECK(!s.r.ok);
    }
    {   // Wave 5a (P0-3): explicit per-slot non-MTP degradation (draft_count == 0 && !draft_ready) keeps slot alive
        // at span=1 while peer slots keep full MTP drafting
        auto bs = make_slots(4, {0, 1, 2}, 2);
        bs[1].draft_ready = false;
        bs[1].draft_count = 0;
        size_t c_deg = 0;
        const Sel s = select(bs, true, 5, true, c_deg);
        CHECK(s.r.ok && s.r.A == 3 && s.r.S == 5);
        CHECK(s.active[0] == 0 && s.span[0] == 2);
        CHECK(s.active[1] == 1 && s.span[1] == 1);
        CHECK(s.active[2] == 2 && s.span[2] == 2);
    }
    {   // nothing active
        const auto bs = make_slots(4, {}, 2);
        const Sel s = select(bs, true, 5, true, cur);
        CHECK(s.r.ok && s.r.S == 0 && s.r.A == 0);
    }
    {   // without --batch-mtp: one row a slot, span 1, no rotation up to the window
        const auto bs = make_slots(8, {0, 2, 4, 6, 7}, 0);
        size_t c2 = 0;
        const Sel s = select(bs, false, 5, true, c2);
        CHECK(s.r.A == 5 && s.r.S == 5 && c2 == 0);
        for (int a = 0; a < 5; ++a) CHECK(s.span[a] == 1 && s.first[a] == a && s.rows[a] == s.active[a]);
        CHECK(s.tok[1] == 1002 && s.pos[1] == 300);
    }
    {   // 6 active slots with --batch-mtp: 4 fit a window (2 rows each), the rest rotate in through the cursor
        const auto bs = make_slots(8, {0, 1, 2, 3, 4, 5}, 4);
        size_t c = 0;
        const Sel w1 = select(bs, true, 5, true, c);
        CHECK(w1.r.A == 4 && w1.r.S == 8 && w1.active[0] == 0 && w1.active[3] == 3 && c == 4);
        const Sel w2 = select(bs, true, 5, true, c);
        CHECK(w2.r.A == 4 && w2.active[0] == 4 && w2.active[1] == 5 && w2.active[2] == 0 && w2.active[3] == 1 && c == 2);
        const Sel w3 = select(bs, true, 5, true, c);
        CHECK(w3.active[0] == 2 && w3.active[3] == 5 && c == 6);
    }
}

void test_decide_keep() {
    clear_batch_env();
    const std::vector<int64_t> eos = {151645, 151643};
    // a 5-row slot starting at row 3 of the window: tok = x, d0..d3
    int32_t tok[16] = {}, outb[16] = {};
    const int first = 3, span = 5;
    for (int j = 0; j < span; ++j) tok[first + j] = 500 + j;   // x = 500, proposals 501..504
    auto picks = [&](int a, int b, int c, int d, int e) {
        outb[first + 0] = a; outb[first + 1] = b; outb[first + 2] = c; outb[first + 3] = d; outb[first + 4] = e;
    };
    auto keep = [&](bool mtp, bool stop, int64_t produced, int64_t max_new, int64_t p, int64_t max_ctx, int sp = span) {
        return bq::decide_keep_multi(mtp, outb, tok, first, sp, eos, stop, produced, max_new, p, max_ctx);
    };
    // every proposal rejected
    picks(9, 9, 9, 9, 9);
    CHECK(keep(true, false, 1, 1000, 100, 65536) == 1);
    // the first matches, the second does not: 2 rows kept
    picks(501, 9, 9, 9, 9);
    CHECK(keep(true, false, 1, 1000, 100, 65536) == 2);
    // two proposals confirmed, the third not: 3
    picks(501, 502, 9, 9, 9);
    CHECK(keep(true, false, 1, 1000, 100, 65536) == 3);
    // all four confirmed: the whole span
    picks(501, 502, 503, 504, 9);
    CHECK(keep(true, false, 1, 1000, 100, 65536) == 5);
    // a proposal later in the chain matching after a reject does NOT count (the chain is a prefix)
    picks(9, 502, 503, 504, 9);
    CHECK(keep(true, false, 1, 1000, 100, 65536) == 1);
    // a shorter span (2 rows): at most 2
    picks(501, 502, 503, 504, 9);
    CHECK(keep(true, false, 1, 1000, 100, 65536, 2) == 2);
    // no --batch-mtp, or a span of 1: always exactly 1
    CHECK(keep(false, false, 1, 1000, 100, 65536) == 1);
    CHECK(keep(true, false, 1, 1000, 100, 65536, 1) == 1);
    // EOS: the pick after row 1 is an end-of-sequence token (it matches the proposal, but nothing may follow it)
    picks(501, 151645, 503, 504, 9);
    tok[first + 2] = 151645;
    CHECK(keep(true, false, 1, 1000, 100, 65536) == 2);
    tok[first + 2] = 502;
    // the very first pick is EOS: row 0 only
    picks(151643, 501, 502, 503, 9);
    tok[first + 1] = 151643;
    CHECK(keep(true, false, 1, 1000, 100, 65536) == 1);
    tok[first + 1] = 501;
    // max_new: 2 already produced of 5 -> the window may emit 3 tokens at most
    picks(501, 502, 503, 504, 9);
    CHECK(keep(true, false, 2, 5, 100, 65536) == 3);
    CHECK(keep(true, false, 4, 5, 100, 65536) == 1);   // one token left
    CHECK(keep(true, false, 3, 5, 100, 65536) == 2);
    CHECK(keep(true, false, 0, 5, 100, 65536) == 5);   // room for all five
    // max_context: p = 10, window of 13 cells -> rows at p, p+1, p+2 only
    CHECK(keep(true, false, 1, 1000, 10, 13) == 3);
    CHECK(keep(true, false, 1, 1000, 12, 13) == 1);
    CHECK(keep(true, false, 1, 1000, 8, 13) == 5);
    // stop requested: nothing but row 0
    CHECK(keep(true, true, 1, 1000, 100, 65536) == 1);
    // the result is always in [1, span]
    for (int sp = 1; sp <= 5; ++sp) {
        const int k = keep(true, false, 0, 1000, 0, 65536, sp);
        CHECK(k >= 1 && k <= sp);
    }
}

// ---- 4. per-slot Language Guard isolation ----

struct GuardCase {
    lg::LangGuardPhaseTracker live;   // advanced in the interleaved run
    lg::LangGuardPhaseTracker ref;    // advanced with only its own stream
    std::vector<int32_t> stream;
};

bool same_state(const lg::LangGuardPhaseTracker& a, const lg::LangGuardPhaseTracker& b) {
    return a.active_scale() == b.active_scale() && a.active_ctx_scale() == b.active_ctx_scale() && a.in_think() == b.in_think() &&
           a.in_code_block() == b.in_code_block() && a.auto_relaxed() == b.auto_relaxed() &&
           a.guard_hit_run() == b.guard_hit_run() && a.active_request() == b.active_request();
}

void test_lang_guard_isolation() {
    lg::BiasMeta meta;
    meta.think_start_id = 99;
    meta.think_end_id = 100;
    meta.fence_ids = {200};
    meta.bt1_ids = {300};
    meta.bt2_ids = {301};
    meta.ends_ja_ids = {1, 2, 3};
    std::vector<float> bias(512, 0.0f);
    for (int id : {5, 6, 7}) bias[(size_t) id] = -4.0f;   // the guard's penalized ids

    // slot A: Japanese, auto guard after </think>; slot B: Japanese, always, code-exempt; slot C: English, guard off;
    // slot D: JSON, auto-relax after 3 consecutive penalized ids
    GuardCase A, B, C, D;
    for (auto* t : {&A.live, &A.ref}) t->reset(meta, lg::BiasPhase::AfterThink, true, 0, &bias, true, -3.0f);
    for (auto* t : {&B.live, &B.ref}) t->reset(meta, lg::BiasPhase::Always, true, 0, &bias, true, -4.5f);
    for (auto* t : {&C.live, &C.ref}) t->reset_inactive();
    for (auto* t : {&D.live, &D.ref}) t->reset(meta, lg::BiasPhase::Always, false, 3, &bias, false, 0.0f);

    // initial states
    CHECK(A.live.in_think() && A.live.active_scale() == 0.0f && A.live.active_ctx_scale() == 0.0f);   // inside <think>
    CHECK(B.live.active_scale() == 1.0f && B.live.active_ctx_scale() == -4.5f);
    CHECK(!C.live.active_request() && C.live.active_scale() == 0.0f && C.live.active_ctx_scale() == 0.0f);
    CHECK(D.live.active_scale() == 1.0f && D.live.active_ctx_scale() == 0.0f);

    A.stream = {10, 11, 100, 12, 13, 14, 15, 200, 16};          // </think> at index 2; its fences (code_exempt) toggle code
    B.stream = {10, 200, 11, 12, 200, 13, 300, 300, 300, 14};   // a fence in, out; three single backticks in
    C.stream = {5, 6, 7, 5, 6, 7, 200, 100, 99, 5};             // nothing may ever change
    D.stream = {1, 5, 6, 7, 8, 9, 10, 11, 12, 13};              // three penalized ids in a row: auto-relaxed at index 3
    std::array<GuardCase*, 4> all = {&A, &B, &C, &D};
    for (size_t i = 0; i < 10; ++i) {
        for (GuardCase* c : all) {   // the interleaved run: one token of every slot per step
            if (i < c->stream.size()) {
                c->live.on_token(c->stream[i]);
                c->ref.on_token(c->stream[i]);
            }
            // ... and the reference only ever sees its own stream: it is what an isolated run gives
            CHECK(same_state(c->live, c->ref));
        }
        if (i == 2) {   // slot A has just seen </think>: its guard is on; the others stand where their own tokens put them
            CHECK(!A.live.in_think() && A.live.active_scale() == 1.0f && A.live.active_ctx_scale() == -3.0f);
            CHECK(B.live.in_code_block() && B.live.active_scale() == 0.0f && B.live.active_ctx_scale() == 0.0f);   // inside its fence
            CHECK(C.live.active_scale() == 0.0f && D.live.active_scale() == 1.0f && D.live.active_ctx_scale() == 0.0f);
        }
    }
    // after the full streams:
    CHECK(A.live.in_code_block() && A.live.active_scale() == 0.0f);    // A's fence at index 7 opened a code block; 16 inside it
    CHECK(B.live.in_code_block() && B.live.active_scale() == 0.0f);     // B: fence in, out, then three backticks in again
    CHECK(C.live.active_scale() == 0.0f && C.live.active_ctx_scale() == 0.0f && !C.live.in_code_block() && !C.live.in_think());
    CHECK(D.live.auto_relaxed() && D.live.active_scale() == 0.0f);     // D relaxed; nobody else did
    CHECK(!A.live.auto_relaxed() && !B.live.auto_relaxed() && !C.live.auto_relaxed());

    // a slot leaving its code block does not touch the others: close B's block with a fence, A's stays as it was
    B.live.on_token(200);
    CHECK(!B.live.in_code_block() && B.live.active_scale() == 1.0f && B.live.active_ctx_scale() == -4.5f);
    CHECK(A.live.in_code_block() && A.live.active_scale() == 0.0f && D.live.auto_relaxed());

    // ---- the slot keeps a COPY of the request's tracker beyond the request: the copy reads the slot's own bias vector ----
    lg::LangGuardPhaseTracker req;
    {
        std::vector<float> req_bias = bias;   // the request's vector, gone when the request ends
        req.reset(meta, lg::BiasPhase::Always, false, 3, &req_bias, false, 0.0f);
        req.on_token(5);
        req.on_token(6);
        CHECK(req.guard_hit_run() == 2 && !req.auto_relaxed());
        std::vector<float> slot_bias = req_bias;
        lg::LangGuardPhaseTracker slot_copy = req;
        slot_copy.rebind_bias(&slot_bias);
        req_bias.assign(req_bias.size(), 0.0f);   // the request's vector changes / dies
        req_bias.clear();
        slot_copy.on_token(7);                    // the third penalized id (read from the slot's own vector)
        CHECK(slot_copy.auto_relaxed() && slot_copy.active_scale() == 0.0f);
        CHECK(!req.auto_relaxed());               // the request's own tracker was not touched by the copy
    }
    // a slot with no bias at all (rebind to null) never auto-relaxes and never faults
    lg::LangGuardPhaseTracker nb;
    nb.reset(meta, lg::BiasPhase::Always, false, 3, &bias, false, 0.0f);
    nb.rebind_bias(nullptr);
    for (int i = 0; i < 10; ++i) nb.on_token(5);
    CHECK(!nb.auto_relaxed());
    // releasing a slot: reset_inactive leaves it fully off (no state for the next request)
    lg::LangGuardPhaseTracker rel = B.live;
    rel.reset_inactive();
    CHECK(!rel.active_request() && rel.active_scale() == 0.0f && rel.active_ctx_scale() == 0.0f && !rel.in_code_block() &&
          !rel.in_think() && !rel.auto_relaxed());
}

// ---- 5. --batch 0|auto|N and the environment ----

archi_own::cli::Options parse(std::vector<std::string> args, bool* ok = nullptr) {
    std::vector<const char*> argv = {"architec-q4"};
    for (const std::string& a : args) argv.push_back(a.c_str());
    archi_own::cli::Options o;
    bool have_tokens = false, have_logits_stride = false;
    const auto r = archi_own::cli::parse_cli_args((int) argv.size(), argv.data(), o, have_tokens, have_logits_stride);
    if (ok != nullptr) *ok = r.status == archi_own::cli::ParseResult::Status::ok;
    return o;
}

void test_cli_batch() {
    clear_batch_env();
    bool ok = false;
    {
        const auto o = parse({"--serve"}, &ok);
        CHECK(ok && o.batch == 0 && !o.batch_auto);
    }
    {
        const auto o = parse({"--serve", "--batch", "auto"}, &ok);
        CHECK(ok && o.batch == 0 && o.batch_auto);
    }
    {
        const auto o = parse({"--serve", "--slots", "auto"}, &ok);
        CHECK(ok && o.batch == 0 && o.batch_auto);
    }
    {
        const auto o = parse({"--serve", "--batch", "3"}, &ok);
        CHECK(ok && o.batch == 3 && !o.batch_auto);
    }
    {
        const auto o = parse({"--serve", "--slots", "4"}, &ok);
        CHECK(ok && o.batch == 4 && !o.batch_auto);
    }
    {   // the last of --batch auto / --batch N wins
        const auto o = parse({"--serve", "--batch", "auto", "--batch", "2"}, &ok);
        CHECK(ok && o.batch == 2 && !o.batch_auto);
        const auto p = parse({"--serve", "--batch", "2", "--batch", "auto"}, &ok);
        CHECK(ok && p.batch == 0 && p.batch_auto);
    }
    {
        const auto o = parse({"--serve", "--batch", "0"}, &ok);
        CHECK(ok && o.batch == 0 && !o.batch_auto);
    }
    // ARCHI_BATCH applies only when the flag is absent
    set_env("ARCHI_BATCH", "auto");
    {
        const auto o = parse({"--serve"}, &ok);
        CHECK(ok && o.batch_auto && o.batch == 0);
        const auto p = parse({"--serve", "--batch", "3"}, &ok);
        CHECK(ok && !p.batch_auto && p.batch == 3);          // the flag wins
        const auto z = parse({"--serve", "--batch", "0"}, &ok);
        CHECK(ok && !z.batch_auto && z.batch == 0);           // an explicit 0 wins too
    }
    set_env("ARCHI_BATCH", "4");
    {
        const auto o = parse({"--serve"}, &ok);
        CHECK(ok && !o.batch_auto && o.batch == 4);
    }
    set_env("ARCHI_BATCH", "0");
    {
        const auto o = parse({"--serve"}, &ok);
        CHECK(ok && !o.batch_auto && o.batch == 0);
    }
    set_env("ARCHI_BATCH", "1");   // below 2 is not a count: ignored
    {
        const auto o = parse({"--serve"}, &ok);
        CHECK(ok && !o.batch_auto && o.batch == 0);
    }
    set_env("ARCHI_BATCH", "bogus");
    {
        const auto o = parse({"--serve"}, &ok);
        CHECK(ok && !o.batch_auto && o.batch == 0);
    }
    // the kill switch beats the flag AND the environment
    set_env("ARCHI_BATCH_DISABLE", "1");
    set_env("ARCHI_BATCH", "auto");
    {
        const auto o = parse({"--serve"}, &ok);
        CHECK(ok && !o.batch_auto && o.batch == 0);
        const auto p = parse({"--serve", "--batch", "4"}, &ok);
        CHECK(ok && !p.batch_auto && p.batch == 0);
        const auto q = parse({"--serve", "--slots", "auto"}, &ok);
        CHECK(ok && !q.batch_auto && q.batch == 0);
    }
    clear_batch_env();
}

// ---- 6. the (layer, pass_slot) contract is untouched ----

void test_state_slot_key() {
    static_assert(sizeof(ss::StateSlotKey) == 8 && sizeof(ss::LayerSlotLayout) == 12, "StateSlotKey / LayerSlotLayout shape");
    const auto L = ss::LayerSlotLayout::q4_default(40, 1);
    CHECK(L.n_layers == 40 && L.qsa_interval == 4 && L.n_pass_slots == 1 && L.is_single_pass());
    CHECK(L.gdn_layers_per_pass() == 30 && L.qsa_layers_per_pass() == 10);
    CHECK(L.total_gdn_slots() == 30 && L.total_qsa_slots() == 10);
    CHECK(L.gdn_slot_index({0, 0}) == 0 && L.gdn_slot_index({4, 0}) == 3 && L.gdn_slot_index({38, 0}) == 29);
    CHECK(L.qsa_slot_index({3, 0}) == 0 && L.qsa_slot_index({39, 0}) == 9 && L.qsa_slot_index({4, 0}) == -1);
    CHECK(L.gdn_slot_index({3, 0}) == -1 && L.gdn_slot_index({4, 1}) == -1);   // one pass: no pass_slot 1
    CHECK(L.gdn_state_offset_floats({4, 0}, 1000) == 3000 && L.gdn_state_offset_floats({3, 0}, 1000) == 0);
    CHECK(L.verify_qsa_snap_offset({7, 0}, 64) == 64);
    const auto T = ss::LayerSlotLayout::q4_default(40, 3);   // Looped T = 3: slot_id x (layer, pass_slot) stays orthogonal
    CHECK(T.total_gdn_slots() == 90 && T.total_qsa_slots() == 30);
    CHECK(T.gdn_slot_index({4, 2}) == 2 * 30 + 3 && T.qsa_slot_index({39, 1}) == 10 + 9);
    CHECK((ss::StateSlotKey{4, 1} == ss::StateSlotKey{4, 1}) && !(ss::StateSlotKey{4, 1} == ss::StateSlotKey{4, 0}));
}

}  // namespace

int main() {
    try {
        test_admission_32gb();
        test_admission_small_cards();
        test_admission_kill_switch();
        test_slot_mtp_estimate();
        test_draft_budget();
        test_select_rows();
        test_decide_keep();
        test_lang_guard_isolation();
        test_cli_batch();
        test_state_slot_key();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        return 2;
    }
    std::printf("archi_q4_batch_test: %d/%d PASS\n", g_cases - g_fail, g_cases);
    return g_fail == 0 ? 0 : 1;
}
