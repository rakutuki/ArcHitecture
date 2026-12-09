// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

// CPU-only unit tests for the public archi:: surface (dequant, split paths, logit bias, session reclaim, exchange
// storage, conversation cache, program rules, prefill share rules, spec controller / window set / suffix drafter,
// aux-cpu spec parsing).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "archi/artifact/dequant.hpp"
#include "archi/artifact/gguf_split.hpp"
#include "archi/core/conversation_cache.hpp"
#include "archi/core/exchange_storage.hpp"
#include "archi/core/logit_bias.hpp"
#include "archi/core/session_save_reclaim.hpp"
#include "archi/platform/aux_cpus.hpp"
#include "archi/prefill/share_rules.hpp"
#include "archi/program/batch_groups.hpp"
#include "archi/program/conv_cache.hpp"
#include "archi/program/draft_kv_plan.hpp"
#include "archi/program/logits_selection.hpp"
#include "archi/program/message_boundary.hpp"
#include "archi/program/split_rules.hpp"
#include "archi/spec/controller.hpp"
#include "archi/spec/suffix_drafter.hpp"
#include "archi/spec/window_set.hpp"
#include "runtime/env_b70.hpp"
#include "weights/gguf_reader_b70.hpp"

namespace {

int g_pass = 0, g_fail = 0;

void check(bool ok, const char* expr, int line) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::printf("FAIL line %d: %s\n", line, expr);
    }
}

#define CHECK(x) check(static_cast<bool>(x), #x, __LINE__)

bool approx(double a, double b, double eps = 1e-5) { return std::fabs(a - b) <= eps; }

// ---------------------------------------------------------------------------------------------------------------
void test_dequant() {
    // Q8_0: d = 1.0 (fp16 0x3C00), qs[j] = j - 16.
    uint8_t q8[34] = {0x00, 0x3C};
    for (int j = 0; j < 32; ++j) q8[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(j - 16));
    float out[32];
    archi::dequantize_q8_0(q8, out);
    bool ok = true;
    for (int j = 0; j < 32; ++j) ok = ok && approx(out[j], (float) (j - 16));
    CHECK(ok);

    // Q8_0 scale 2.0 (0x4000).
    q8[0] = 0x00; q8[1] = 0x40;
    archi::dequantize_q8_0(q8, out);
    CHECK(approx(out[0], -32.0f));
    CHECK(approx(out[31], 30.0f));

    // Q4_0: d = 2.0, low nibble = j, high nibble = 15 - j.
    uint8_t q4[18] = {0x00, 0x40};
    for (int j = 0; j < 16; ++j) q4[2 + j] = static_cast<uint8_t>((j & 0x0F) | ((15 - j) << 4));
    archi::dequantize_q4_0(q4, out);
    ok = true;
    for (int j = 0; j < 16; ++j) {
        ok = ok && approx(out[j], (float) (j - 8) * 2.0f);
        ok = ok && approx(out[j + 16], (float) ((15 - j) - 8) * 2.0f);
    }
    CHECK(ok);

    // Q4_0 zero scale gives zeros.
    std::memset(q4, 0, sizeof q4);
    archi::dequantize_q4_0(q4, out);
    ok = true;
    for (int j = 0; j < 32; ++j) ok = ok && out[j] == 0.0f;
    CHECK(ok);

    // Q5_1: d = 1.0, m = 0.5, qh = 0, qs = 0x21 -> low 1 -> 1.5, high 2 -> 2.5.
    uint8_t q51[24] = {0x00, 0x3C, 0x00, 0x38, 0, 0, 0, 0};
    for (int j = 0; j < 16; ++j) q51[8 + j] = 0x21;
    archi::dequantize_q5_1(q51, out);
    ok = true;
    for (int j = 0; j < 16; ++j) ok = ok && approx(out[j], 1.5f) && approx(out[j + 16], 2.5f);
    CHECK(ok);

    // Q5_1 fifth bit: qh bit 0 and bit 16 set adds 16 to elements 0 and 16.
    q51[4] = 0x01;
    q51[6] = 0x01;
    archi::dequantize_q5_1(q51, out);
    CHECK(approx(out[0], 17.5f));
    CHECK(approx(out[16], 18.5f));
    CHECK(approx(out[1], 1.5f));
    CHECK(approx(out[17], 2.5f));

    // Q5_1 with d = 0: every element equals m.
    q51[0] = 0; q51[1] = 0;
    archi::dequantize_q5_1(q51, out);
    ok = true;
    for (int j = 0; j < 32; ++j) ok = ok && approx(out[j], 0.5f);
    CHECK(ok);

    // fp16 helper through the archi:: re-export.
    CHECK(approx(archi::fp16_to_fp32(0x3C00), 1.0f));
    CHECK(approx(archi::fp16_to_fp32(0xC000), -2.0f));
    CHECK(archi::fp16_to_fp32(0x0000) == 0.0f);
}

// ---------------------------------------------------------------------------------------------------------------
void test_gguf_split() {
    namespace fs = std::filesystem;
    CHECK(archi::gguf_split_paths("model.gguf") == std::vector<std::string>{"model.gguf"});
    CHECK(archi::gguf_split_paths("m-00001-of-0000X.gguf").size() == 1);
    CHECK(archi::gguf_split_paths("m-00000-of-00003.gguf").size() == 1);
    CHECK(archi::gguf_split_paths("m-00004-of-00003.gguf").size() == 1);
    CHECK(archi::gguf_split_paths("m-00001-of-00003.bin").size() == 1);

    const fs::path dir = fs::temp_directory_path() / "archi_core_test_split";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    auto name = [&](int i) { char b[64]; std::snprintf(b, sizeof b, "m-%05d-of-00003.gguf", i); return (dir / b).string(); };
    for (int i = 1; i <= 3; ++i) std::ofstream(name(i), std::ios::binary) << "x";

    const auto from2 = archi::gguf_split_paths(name(2));
    CHECK(from2.size() == 3);
    CHECK(from2.size() == 3 && from2[0] == name(1));
    CHECK(from2.size() == 3 && from2[2] == name(3));
    CHECK(archi::gguf_split_paths(name(1)) == from2);

    fs::remove(name(2));
    bool threw = false;
    try { archi::gguf_split_paths(name(1)); } catch (const std::exception&) { threw = true; }
    CHECK(threw);
    fs::remove_all(dir, ec);
}

// ---------------------------------------------------------------------------------------------------------------
void test_logit_bias() {
    using archi::core::parse_logit_bias;
    std::vector<float> out;
    std::string err;
    CHECK(parse_logit_bias("1:2.5,3:-1", 8, out, err));
    CHECK(out.size() == 8);
    CHECK(out.size() == 8 && approx(out[1], 2.5f) && approx(out[3], -1.0f) && out[0] == 0.0f);

    CHECK(parse_logit_bias("2:-100", 4, out, err));
    CHECK(out.size() == 4 && std::isinf(out[2]) && out[2] < 0);

    CHECK(parse_logit_bias("0:100", 4, out, err));
    CHECK(out.size() == 4 && approx(out[0], 100.0f));

    CHECK(!parse_logit_bias("", 4, out, err));
    CHECK(out.empty() && !err.empty());
    CHECK(!parse_logit_bias("1:1", 0, out, err));
    CHECK(!parse_logit_bias("4:1", 4, out, err));         // id out of vocabulary
    CHECK(!parse_logit_bias("1:1,1:2", 4, out, err));     // duplicate
    CHECK(!parse_logit_bias("1", 4, out, err));           // missing ':'
    CHECK(!parse_logit_bias("a:1", 4, out, err));         // not an id
    CHECK(!parse_logit_bias("1:101", 4, out, err));       // above range
    CHECK(!parse_logit_bias("1:-101", 4, out, err));      // below range
    CHECK(!parse_logit_bias("1:x", 4, out, err));         // not a number
    CHECK(!parse_logit_bias("1:1,", 4, out, err));        // trailing comma
    CHECK(!parse_logit_bias("1:nan", 4, out, err));       // non-finite
    CHECK(!parse_logit_bias("0:-100,1:-100", 2, out, err));  // bans the whole vocabulary
    CHECK(parse_logit_bias("0:-100", 2, out, err));       // one token left
}

// ---------------------------------------------------------------------------------------------------------------
archi::core::SavedConversation make_saved(size_t tokens, int32_t base = 1) {
    archi::core::SavedConversation s;
    s.live.ids.resize(tokens);
    for (size_t i = 0; i < tokens; ++i) s.live.ids[i] = base + (int32_t) i;
    return s;
}

archi::core::ConversationCheckpoint make_ckpt(size_t tokens, bool pinned = false) {
    archi::core::ConversationCheckpoint c;
    c.ids.assign(tokens, 7);
    c.pinned = pinned;
    return c;
}

void test_conversation_cache() {
    using archi::core::ConversationCache;
    ConversationCache off(0, 0);
    CHECK(!off.enabled());
    CHECK(!off.put(make_saved(10)));

    ConversationCache c(1u << 20, 2, 100);
    CHECK(c.enabled());
    CHECK(c.wants(100));
    CHECK(!c.wants(99));
    CHECK(c.slots() == 2);
    CHECK(c.size() == 0 && c.bytes() == 0);

    CHECK(c.put(make_saved(50, 1000)));
    CHECK(c.size() == 1);
    CHECK(c.bytes() > 0);
    CHECK(c.longest_tokens() == 50);

    CHECK(c.put(make_saved(80, 5000)));
    CHECK(c.size() == 2);
    CHECK(c.longest_tokens() == 80);

    // A third entry pushes the oldest out (2 slots).
    CHECK(c.put(make_saved(30, 9000)));
    CHECK(c.size() == 2);
    CHECK(c.evictions() == 1);
    CHECK(c.longest_tokens() == 80);

    // best(): a prompt that starts with the second entry's tokens finds a live match.
    std::vector<int32_t> prompt(80);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = 5000 + (int32_t) i;
    prompt.push_back(424242);
    const auto m = c.best(prompt, {}, true);
    CHECK(m.tokens > 0);
    CHECK(m.live);
    CHECK(c.index_of(m.serial) == m.index);
    CHECK(c.find(m.serial) != nullptr);
    CHECK(c.index_of(~0ull) == SIZE_MAX);
    CHECK(c.find(~0ull) == nullptr);

    // A prompt with no shared prefix finds nothing.
    std::vector<int32_t> other(10, -5);
    CHECK(c.best(other, {}, true).tokens == 0);

    // The cvec flag must match.
    CHECK(c.best(prompt, {}, false).tokens == 0);

    // take() removes the entry and its bytes.
    const size_t before = c.bytes();
    auto taken = c.take(m.index);
    CHECK(taken.live.ids.size() == 80);
    CHECK(c.size() == 1);
    CHECK(c.bytes() < before);

    CHECK(c.evict_oldest());
    CHECK(c.size() == 0);
    CHECK(!c.evict_oldest());

    CHECK(c.put(make_saved(10, 1)));
    CHECK(c.clear() == 1);
    CHECK(c.size() == 0);

    // Over-budget image is refused.
    ConversationCache tiny(64, 4);
    CHECK(!tiny.put(make_saved(1000)));
    CHECK(tiny.can_fit(10));
    CHECK(!tiny.can_fit(1000));

    // A pinned shared prefix is never evicted by evict_oldest.
    ConversationCache pin(1u << 20, 4);
    archi::core::SavedConversation p = make_saved(20, 100);
    p.checkpoints.push_back(make_ckpt(10, true));
    CHECK(p.pinned());
    CHECK(pin.put(std::move(p)));
    CHECK(!pin.evict_oldest());
    CHECK(pin.size() == 1);
}

// ---------------------------------------------------------------------------------------------------------------
void test_session_save_reclaim() {
    using namespace archi::core;
    const uint64_t kHuge = 1ull << 40;

    // Plenty of room: nothing is reclaimed.
    {
        std::vector<ConversationCheckpoint> chain{make_ckpt(10), make_ckpt(30)};
        ConversationCache cache(1u << 20, 4);
        CHECK(cache.put(make_saved(10, 1)));
        SessionSaveLive live;
        auto r = session_save_reclaim(chain, cache, live, 0, [&] { return std::optional<uint64_t>(kHuge); });
        CHECK(r.checkpoints == 0 && r.parked == 0 && r.bytes == 0);
        CHECK(chain.size() == 2);
        CHECK(cache.size() == 1);
    }
    // Unknown memory: nothing is touched.
    {
        std::vector<ConversationCheckpoint> chain{make_ckpt(10), make_ckpt(30)};
        ConversationCache cache(1u << 20, 4);
        SessionSaveLive live;
        auto r = session_save_reclaim(chain, cache, live, 0, [&] { return std::optional<uint64_t>(); });
        CHECK(r.checkpoints == 0 && r.parked == 0);
        CHECK(chain.size() == 2);
    }
    // An unrepresentable need (saturated) stops immediately.
    {
        std::vector<ConversationCheckpoint> chain{make_ckpt(10), make_ckpt(30)};
        ConversationCache cache(1u << 20, 4);
        SessionSaveLive live;
        live.state_bytes = UINT64_MAX;
        auto r = session_save_reclaim(chain, cache, live, 0, [&] { return std::optional<uint64_t>(0); });
        CHECK(r.checkpoints == 0 && r.parked == 0);
        CHECK(chain.size() == 2);
    }
    // Short of memory until parked entries are evicted and all but the deepest checkpoint are dropped.
    {
        std::vector<ConversationCheckpoint> chain{make_ckpt(10), make_ckpt(20), make_ckpt(30)};
        ConversationCache cache(1u << 20, 4);
        CHECK(cache.put(make_saved(10, 1)));
        CHECK(cache.put(make_saved(10, 100)));
        SessionSaveLive live;
        auto avail = [&] { return std::optional<uint64_t>(cache.size() > 0 || chain.size() > 1 ? 0 : kHuge); };
        auto r = session_save_reclaim(chain, cache, live, 0, avail);
        CHECK(r.parked == 2);
        CHECK(r.checkpoints == 2);
        CHECK(r.bytes > 0);
        CHECK(cache.size() == 0);
        CHECK(chain.size() == 1);
        CHECK(chain.size() == 1 && chain[0].ids.size() == 30);
    }
    // A pinned checkpoint is kept as the one to save; the others go.
    {
        std::vector<ConversationCheckpoint> chain{make_ckpt(10, true), make_ckpt(20), make_ckpt(30)};
        ConversationCache cache(1u << 20, 4);
        SessionSaveLive live;
        auto avail = [&] { return std::optional<uint64_t>(chain.size() > 1 ? 0 : kHuge); };
        auto r = session_save_reclaim(chain, cache, live, 0, avail);
        CHECK(r.checkpoints == 2);
        CHECK(chain.size() == 1);
        CHECK(chain.size() == 1 && chain[0].pinned && chain[0].ids.size() == 10);
    }
    // Stops as soon as enough room appears.
    {
        std::vector<ConversationCheckpoint> chain{make_ckpt(10), make_ckpt(20), make_ckpt(30)};
        ConversationCache cache(1u << 20, 4);
        SessionSaveLive live;
        auto avail = [&] { return std::optional<uint64_t>(chain.size() > 2 ? 0 : kHuge); };
        auto r = session_save_reclaim(chain, cache, live, 0, avail);
        CHECK(r.checkpoints == 1);
        CHECK(chain.size() == 2);
    }
}

// ---------------------------------------------------------------------------------------------------------------
void test_exchange_storage() {
    using archi::core::detail::ExchangeStorage;
    std::vector<uint8_t> res(64), exch(32);
    std::string err;
    ExchangeStorage s;
    CHECK(!s.active());
    CHECK(s.resident(0).host == nullptr);
    CHECK(s.spare(0).host == nullptr);

    // Four resident slots of 16 bytes hold experts 0..3; expert 4 is absent.
    const std::vector<uint64_t> offsets{0, 16, 32, 48, ~uint64_t{0}};
    CHECK(s.initialize(offsets, res.data(), res.data(), 64, exch.data(), exch.data(), 2, 16, err));
    CHECK(s.active());
    CHECK(s.resident(0).host == res.data());
    CHECK(s.resident(3).host == res.data() + 48);
    CHECK(s.resident(4).host == nullptr);
    CHECK(s.resident(99).host == nullptr);
    CHECK(s.spare(0).host == exch.data());
    CHECK(s.spare(1).host == exch.data() + 16);
    CHECK(s.spare(2).host == nullptr);
    CHECK(s.block_sizes() == 1);

    // Second initialize is refused.
    CHECK(!s.initialize(offsets, res.data(), res.data(), 64, exch.data(), exch.data(), 2, 16, err));
    CHECK(!err.empty());

    // Commit: expert 0 leaves, expert 4 arrives in spare 0.
    const uint8_t* staged = s.spare(0).host;
    CHECK(s.commit(0, 4, 0, staged, 16));
    CHECK(s.resident(4).host == exch.data());
    CHECK(s.resident(0).host == nullptr);
    CHECK(s.spare(0).host == res.data());
    CHECK(s.exchanges() == 1);
    CHECK(s.avoided_bytes() == 16);

    // Refused commits: expert 0 is now absent; wrong staged pointer; wrong size; bad index.
    CHECK(!s.commit(0, 0, 1, s.spare(1).host, 16));
    CHECK(!s.commit(1, 0, 1, res.data() + 1000, 16));
    CHECK(!s.commit(1, 0, 1, s.spare(1).host, 8));
    CHECK(!s.commit(99, 0, 1, s.spare(1).host, 16));
    CHECK(s.exchanges() == 1);

    s.clear();
    CHECK(!s.active());
    CHECK(s.exchanges() == 0);

    // Invalid geometry.
    ExchangeStorage bad;
    CHECK(!bad.initialize({0}, res.data(), res.data(), 20, exch.data(), exch.data(), 2, 16, err));  // 20 % 16 != 0
    CHECK(!err.empty());
    CHECK(!bad.initialize({0, 0}, res.data(), res.data(), 32, exch.data(), exch.data(), 2, 16, err));  // duplicate slot
    CHECK(!bad.initialize({0}, res.data(), res.data(), 32, exch.data(), exch.data(), 2, 16, err));  // slot 1 unassigned
    CHECK(!bad.initialize({0, 16}, nullptr, res.data(), 32, exch.data(), exch.data(), 2, 16, err));
    CHECK(!bad.active());

    // Mixed block sizes.
    CHECK(ExchangeStorage::exchange_bytes_needed({16, 16, 32}, 2, 0) == 96);
    CHECK(ExchangeStorage::exchange_bytes_needed({16, 16, 32}, 2, 1) == 80);
    CHECK(ExchangeStorage::exchange_bytes_needed({}, 2, 0) == 0);
    CHECK(ExchangeStorage::exchange_bytes_needed({16}, 0, 0) == 0);
    CHECK(ExchangeStorage::exchange_bytes_needed({16}, 2, 3) == 0);

    std::vector<uint8_t> res2(48), exch2(96);
    ExchangeStorage mixed;
    CHECK(mixed.initialize_sized({0, 16}, {16, 32}, res2.data(), res2.data(), 48, exch2.data(), exch2.data(), 96, 2, 0, err));
    CHECK(mixed.block_sizes() == 2);
    CHECK(mixed.spare(0, 16).host == exch2.data());
    CHECK(mixed.spare(0, 32).host == exch2.data() + 32);
    CHECK(mixed.spare(0, 24).host == nullptr);
}

// ---------------------------------------------------------------------------------------------------------------
void test_split_rules() {
    namespace sr = archi::program::split_rules;
    CHECK(sr::restriction_possible(12, 4));
    CHECK(!sr::restriction_possible(11, 4));
    CHECK(!sr::restriction_possible(100, 1));
    CHECK(sr::restriction_possible(6, 2));

    CHECK(sr::smallest_stage({10, 20}, 30) == 10);
    CHECK(sr::smallest_stage({2, 20}, 30) == 2);
    CHECK(sr::smallest_stage({10, 28}, 30) == 2);
    CHECK(sr::smallest_stage({}, 30) == 30);
    CHECK(!sr::has_tiny_stage({10, 20}, 30));
    CHECK(sr::has_tiny_stage({2, 20}, 30));
    CHECK(!sr::has_tiny_stage({3}, 6));

    CHECK((sr::share_floors({1, 1}, 12) == std::vector<int64_t>{6, 6}));
    CHECK((sr::share_floors({0, 0}, 12) == std::vector<int64_t>{3, 3}));
    CHECK((sr::share_floors({3, 1}, 12) == std::vector<int64_t>{9, 3}));
    CHECK((sr::share_floors({1, 1, 1, 1}, 8) == std::vector<int64_t>{3, 3, 3, 3}));

    CHECK(!sr::below_floors({6}, 12, {6, 6}));
    CHECK(sr::below_floors({5}, 12, {6, 6}));
    CHECK(sr::below_floors({7}, 12, {6, 6}));
    CHECK(!sr::floors_exceed_minimum({3, 3}));
    CHECK(sr::floors_exceed_minimum({3, 4}));

    std::vector<sr::Placement> p(3);
    p[0].ms = 10.0; p[0].min_spare = 1;
    p[1].ms = 10.4; p[1].min_spare = 5;
    p[2].ms = 20.0; p[2].min_spare = 9;
    CHECK(sr::fastest(p) == 0);
    CHECK(sr::pick_with_headroom(p, 0.05) == 1);
    CHECK(sr::pick_with_headroom(p, 0.0) == 0);
    CHECK(sr::pick_with_headroom(p, -1.0) == 0);
    CHECK(sr::pick_with_headroom(p, 2.0) == 2);
    CHECK(sr::pick_with_headroom({}, 0.05) == 0);

    auto s1 = sr::link_miss_scale({10, 10, 2});
    CHECK(s1.size() == 3 && approx(s1[0], 1.0) && approx(s1[1], 1.0) && approx(s1[2], 5.0));
    auto s2 = sr::link_miss_scale({10, 0.1});
    CHECK(s2.size() == 2 && approx(s2[1], 64.0));
    auto s3 = sr::link_miss_scale({0, 0});
    CHECK(s3.size() == 2 && approx(s3[0], 1.0) && approx(s3[1], 1.0));
    auto s4 = sr::link_miss_scale({10, 5});
    CHECK(s4.size() == 2 && approx(s4[1], 1.0));

    std::vector<int64_t> need_prefix(9);
    for (int i = 0; i < 9; ++i) need_prefix[(size_t) i] = i;
    auto one = [](int64_t, int64_t) { return int64_t{1}; };
    CHECK(sr::min_spare({4}, 8, {10, 10}, need_prefix, one) == 5);
    CHECK(sr::min_spare({4}, 8, {10, 6}, need_prefix, one) == 1);
    CHECK(sr::min_spare({}, 8, {10}, need_prefix, one) == 1);
}

// ---------------------------------------------------------------------------------------------------------------
void test_batch_groups() {
    namespace bg = archi::program::batch_groups;
    CHECK(bg::auto_groups(3, 12) == 4);
    CHECK(bg::auto_groups(0, 12) == 1);
    CHECK(bg::auto_groups(2, 7) == 1);
    CHECK(bg::auto_groups(1, 4) == 2);
    CHECK(bg::auto_groups(5, 6) == 6);

    bg::Input in;
    auto r = bg::resolve(in);
    CHECK(r.groups == 1 && !r.from_auto && r.serial == bg::Serial::None);

    in = {};
    in.set = true; in.auto_given = true; in.later_stages = 3; in.batch = 12;
    r = bg::resolve(in);
    CHECK(r.from_auto && r.groups == 4 && r.would_be == 4 && r.serial == bg::Serial::None);

    in = {};
    in.later_stages = 1; in.batch = 4;
    r = bg::resolve(in);
    CHECK(r.from_auto && r.groups == 2 && r.serial == bg::Serial::None && !r.mtp_dropped);

    in.batch_mtp = true; in.mtp_serial = true;
    r = bg::resolve(in);
    CHECK(r.serial == bg::Serial::BatchMtp && r.groups == 1 && r.would_be == 2);

    in = {};
    in.later_stages = 1; in.batch = 4; in.nv_serial_faster = true;
    r = bg::resolve(in);
    CHECK(r.serial == bg::Serial::TwoCardsSerialFaster && r.groups == 1);

    in = {};
    in.later_stages = 1; in.batch = 4; in.adapt_async = true;
    r = bg::resolve(in);
    CHECK(r.serial == bg::Serial::AdaptAsync && r.groups == 1);

    in = {};
    in.later_stages = 1; in.batch = 4; in.batch_mtp = true;
    r = bg::resolve(in);
    CHECK(r.serial == bg::Serial::None && r.mtp_dropped && r.groups == 2);

    in = {};
    in.given = 3; in.batch = 4;
    r = bg::resolve(in);
    CHECK(r.groups == 3 && !r.from_auto);

    CHECK(std::strcmp(bg::serial_what(bg::Serial::None), "") == 0);
    CHECK(std::strcmp(bg::serial_what(bg::Serial::BatchMtp), "--batch-mtp") == 0);
    CHECK(std::strcmp(bg::serial_what(bg::Serial::AdaptAsync), "--adapt-async 1") == 0);
    CHECK(std::strstr(bg::serial_what(bg::Serial::TwoCardsSerialFaster), "serial windows") != nullptr);
}

void test_draft_kv_plan() {
    namespace dk = archi::program::draft_kv;
    CHECK(dk::split_env_on(nullptr));
    CHECK(dk::split_env_on(""));
    CHECK(dk::split_env_on("1"));
    CHECK(dk::split_env_on("abc"));
    CHECK(!dk::split_env_on("0"));

    auto a = dk::plan(true, false, false, false);
    CHECK(a.try_batched && a.why == nullptr);
    auto b = dk::plan(true, true, true, true);
    CHECK(b.try_batched && b.why == nullptr);
    auto c = dk::plan(true, true, true, false);
    CHECK(!c.try_batched && c.why != nullptr);
    auto d = dk::plan(true, true, false, true);
    CHECK(!d.try_batched && d.why == nullptr);
    auto e = dk::plan(false, false, true, true);
    CHECK(!e.try_batched && e.why == nullptr);
}

void test_conv_cache_rules() {
    namespace cc = archi::program::conv_cache;
    const uint64_t stamps[4] = {5, 3, 9, 1};
    CHECK(cc::eviction_victim(stamps, 4, 4) == 3);
    CHECK(cc::eviction_victim(stamps, 4, 1) == 0);
    CHECK(cc::eviction_victim(stamps, 1, 4) == 0);
    const uint64_t s2[2] = {1, 2};
    CHECK(cc::eviction_victim(s2, 2, 4) == 1);

    const bool tail_newest[4] = {false, false, true, false};
    CHECK(cc::eviction_victim(stamps, 4, 4, tail_newest) == 3);   // the newest tail entry is spared
    const bool tail_mid[4] = {false, true, false, false};
    CHECK(cc::eviction_victim(stamps, 4, 4, tail_mid) == 1);
    CHECK(cc::eviction_victim(stamps, 4, 4, static_cast<const bool*>(nullptr)) == 3);

    const bool pin_last[4] = {false, false, false, true};
    CHECK(cc::eviction_victim(stamps, 4, 4, static_cast<const bool*>(nullptr), pin_last) == 1);
    const bool pin_all[4] = {false, true, true, true};
    CHECK(cc::eviction_victim(stamps, 4, 4, static_cast<const bool*>(nullptr), pin_all) == 3);
    const bool pin_one[4] = {false, true, false, false};
    CHECK(cc::eviction_victim(stamps, 4, 4, static_cast<const bool*>(nullptr), pin_one) == 3);
    CHECK(cc::eviction_victim(stamps, 4, 4, tail_mid, static_cast<const bool*>(nullptr)) == 1);
    CHECK(cc::eviction_victim(stamps, 4, 4, tail_mid, pin_one) == 3);   // tail one is pinned: oldest unpinned

    const int64_t lens[5] = {0, 100, 200, 300, 400};
    const uint64_t st5[5] = {1, 2, 3, 4, 5};
    CHECK(cc::spread_victim(lens, st5, 5, 4, nullptr, nullptr) == 1);
    const bool pin1[5] = {false, true, false, false, false};
    CHECK(cc::spread_victim(lens, st5, 5, 4, nullptr, pin1) == 2);
    const bool tail2[5] = {false, false, true, false, false};
    CHECK(cc::spread_victim(lens, st5, 5, 4, tail2, nullptr) == 2);
    CHECK(cc::spread_victim(lens, st5, 2, 4, nullptr, nullptr) == 1);
}

void test_message_boundary() {
    using archi::program::message_checkpoint_boundary;
    std::vector<int64_t> ids(20000, 1);
    ids[10000] = 99;
    ids[10500] = 99;
    CHECK(message_checkpoint_boundary(ids, 0, 10500, 99) == 10000);
    CHECK(message_checkpoint_boundary(ids, 0, 10500, 98) == -1);          // token at turn_at differs
    CHECK(message_checkpoint_boundary(ids, -1, 10500, 99) == -1);
    CHECK(message_checkpoint_boundary(ids, 10500, 10500, 99) == -1);      // turn_at <= resume
    CHECK(message_checkpoint_boundary(ids, 0, 20000, 99) == -1);          // beyond the ids
    CHECK(message_checkpoint_boundary(ids, 10000, 10500, 99) == -1);      // earlier marker not past resume
    CHECK(message_checkpoint_boundary(ids, 0, 10500, 99, 20000) == -1);   // prefix too short
    CHECK(message_checkpoint_boundary(ids, 0, 10500, 99, 8192, 100) == -1);  // tail too long
    ids[12000] = 99;
    CHECK(message_checkpoint_boundary(ids, 0, 12000, 99) == -1);          // 2000 > max_tail 1024
    ids[100] = 99;
    ids[10000] = 1;
    ids[10500] = 1;
    ids[600] = 99;
    CHECK(message_checkpoint_boundary(ids, 0, 600 + 500, 99) == -1);      // ids[1100] is not the turn token
    std::vector<int64_t> small(50, 1);
    small[10] = 7; small[40] = 7;
    CHECK(message_checkpoint_boundary(small, 0, 40, 7, 0, 100) == 10);
    CHECK(message_checkpoint_boundary(small, 0, 40, 7, 11, 100) == -1);
}

void test_logits_selection() {
    namespace ls = archi::program::logits_selection;
    int64_t v = 0;
    CHECK(ls::parse_stride("4", v) && v == 4);
    CHECK(ls::parse_stride("12", v) && v == 12);
    CHECK(!ls::parse_stride("0", v));
    CHECK(!ls::parse_stride("", v));
    CHECK(!ls::parse_stride("-1", v));
    CHECK(!ls::parse_stride("4x", v));
    CHECK(!ls::parse_stride(" 4", v));

    CHECK(ls::selected(0, 10, 4));
    CHECK(ls::selected(4, 10, 4));
    CHECK(!ls::selected(5, 10, 4));
    CHECK(ls::selected(9, 10, 4));
    CHECK(!ls::selected(10, 10, 4));
    CHECK(!ls::selected(-1, 10, 4));
    CHECK(!ls::selected(0, 0, 4));
    CHECK(!ls::selected(0, 10, 0));

    CHECK(ls::row_count(10, 4) == 4);
    CHECK(ls::row_count(9, 4) == 3);
    CHECK(ls::row_count(1, 4) == 1);
    CHECK(ls::row_count(0, 4) == 0);
    CHECK(ls::row_count(5, 0) == 0);
    CHECK(ls::row_count(5, 1) == 5);

    // row_count agrees with counting selected() positions.
    bool ok = true;
    for (int64_t total = 1; total <= 40; ++total)
        for (int64_t stride = 1; stride <= 9; ++stride) {
            int64_t n = 0;
            for (int64_t i = 0; i < total; ++i) n += ls::selected(i, total, stride) ? 1 : 0;
            ok = ok && n == ls::row_count(total, stride);
        }
    CHECK(ok);
}

// ---------------------------------------------------------------------------------------------------------------
void test_share_rules() {
    namespace sh = archi::prefill::share_rules;
    CHECK(sh::default_share_has_work(0, 0));
    CHECK(sh::default_share_has_work(5, 10));
    CHECK(!sh::default_share_has_work(10, 10));
    CHECK(!sh::default_share_has_work(11, 10));
    CHECK(sh::kShareRamMargin == (3ull << 30));

    const uint64_t gib = 1ull << 30;
    sh::ShareMemory m;
    auto v = sh::default_share_memory_verdict(m);
    CHECK(v.arm && v.why.empty());

    m.avail_ram = 1 * gib; m.buffer_bytes = 2 * gib;
    v = sh::default_share_memory_verdict(m);
    CHECK(!v.arm && !v.why.empty());

    m.avail_ram = 10 * gib; m.buffer_bytes = 1 * gib; m.inplace_bytes = 8 * gib;
    v = sh::default_share_memory_verdict(m);
    CHECK(!v.arm && !v.why.empty());

    m.avail_ram = 20 * gib; m.buffer_bytes = 2 * gib; m.inplace_bytes = 5 * gib;
    v = sh::default_share_memory_verdict(m);
    CHECK(v.arm && v.why.empty());
}

// ---------------------------------------------------------------------------------------------------------------
void test_window_set() {
    using archi::spec::WindowSet;
    std::string err;
    WindowSet off;
    CHECK(!off.on());
    CHECK(off.str() == "off");
    CHECK(off.up(5) == 5 && off.down(5) == 5);
    CHECK(off.has(3));
    CHECK(off.next(3) == 4);
    CHECK(off.fit(5, 2) == 5);

    CHECK(!WindowSet::parse(nullptr, err).on() && err.empty());
    CHECK(!WindowSet::parse("", err).on() && err.empty());

    WindowSet w = WindowSet::parse("1,2,4,6", err);
    CHECK(w.on() && err.empty());
    CHECK(w.str() == "1,2,4,6");
    CHECK(w.has(4) && !w.has(3) && !w.has(5) && w.has(1));
    CHECK(w.up(3) == 4);
    CHECK(w.up(7) == 6);
    CHECK(w.up(4) == 4);
    CHECK(w.down(5) == 4);
    CHECK(w.down(0) == 1);
    CHECK(w.down(8) == 6);
    CHECK(w.next(2) == 4);
    CHECK(w.next(6) == 0);
    CHECK(w.fit(3, 10) == 4);
    CHECK(w.fit(5, 3) == 2);
    CHECK(w.fit(5, 6) == 6);
    CHECK(w.prompt_window(8, 100) == 6);
    CHECK(w.prompt_window(8, 3) == 2);

    WindowSet l = w.limited(2);
    CHECK(l.on() && l.str() == "1,2");
    CHECK(!w.limited(1).on());
    CHECK(w.limited(100).str() == "1,2,4,6");

    WindowSet t = WindowSet::parse("2", err);
    CHECK(t.on() && t.str() == "1,2");

    WindowSet bad = WindowSet::parse("9", err);
    CHECK(!bad.on() && !err.empty());
    bad = WindowSet::parse("a", err);
    CHECK(!bad.on() && !err.empty());
    bad = WindowSet::parse("1", err);
    CHECK(!bad.on() && !err.empty());
    bad = WindowSet::parse("0,2", err);
    CHECK(!bad.on() && !err.empty());
    bad = WindowSet::parse("2,,4", err);
    CHECK(!bad.on() && !err.empty());
}

void test_controller() {
    using namespace archi::spec;
    CostModel cost;
    CHECK(approx(cost.dense_ms, 11.0));
    CHECK(cost.step_ms(0, false) > 0.0);
    CHECK(cost.step_ms(4, false) > cost.step_ms(0, false));
    CHECK(cost.step_ms(8, false) > cost.step_ms(4, false));
    CHECK(cost.step_ms(4, true) > cost.step_ms(4, false));
    CHECK(approx(cost.step_ms(0, true), cost.step_ms(0, false)));

    Controller ctl;
    CHECK(approx(ctl.cost().dense_ms, 11.0));
    auto none = ctl.choose(0, 0, false);
    CHECK(none.source == Source::None && none.k == 0 && approx(none.expected_tokens, 1.0));
    CHECK(none.tokens_per_ms > 0.0);

    auto pick = ctl.choose(8, 20, true);
    CHECK(pick.k >= 0 && pick.k <= K_MAX);
    CHECK(pick.source != Source::None || pick.k == 0);
    CHECK(pick.source == Source::None || pick.expected_tokens > 1.0);

    // With an unreachable gain threshold nothing is ever chosen.
    Controller strict(CostModel{}, 1e9, 0.05);
    CHECK(strict.choose(8, 20, true).source == Source::None);

    // observe(): rejections lower the MTP acceptance at position 0, full accepts raise (or keep) it.
    Choice mtp;
    mtp.source = Source::Mtp; mtp.k = 4; mtp.expected_tokens = 2.0; mtp.tokens_per_ms = 0.1;
    const double p0 = ctl.mtp_accept(0);
    ctl.observe(mtp, 0, 0);
    const double p1 = ctl.mtp_accept(0);
    CHECK(p1 < p0);
    for (int i = 0; i < 50; ++i) ctl.observe(mtp, 0, 0);
    CHECK(ctl.mtp_accept(0) < p1);
    CHECK(ctl.mtp_accept(0) >= 0.0);
    const double before = ctl.mtp_accept(0);
    for (int i = 0; i < 50; ++i) ctl.observe(mtp, 4, 0);
    CHECK(ctl.mtp_accept(0) > before);
    CHECK(ctl.mtp_accept(0) <= 1.0);

    // observe(): lookup bucket (match >= 16 is bucket 3) moves, a different bucket does not.
    Choice lk;
    lk.source = Source::Lookup; lk.k = 3; lk.expected_tokens = 2.0; lk.tokens_per_ms = 0.1;
    const double lq_hi = ctl.lookup_accept(20), lq_lo = ctl.lookup_accept(0);
    ctl.observe(lk, 0, 20);
    CHECK(ctl.lookup_accept(20) < lq_hi);
    CHECK(approx(ctl.lookup_accept(0), lq_lo));

    // A None choice changes nothing.
    const double stable = ctl.mtp_accept(1);
    ctl.observe(Choice{}, 0, 0);
    CHECK(approx(ctl.mtp_accept(1), stable));
}

void test_suffix_drafter() {
    using archi::spec::SuffixDrafter;
    CHECK(SuffixDrafter::WAYS == 4);

    SuffixDrafter d(3, 32, 1u << 10);
    CHECK(d.size() == 0);
    int32_t out[8] = {};
    CHECK(d.propose(4, out) == 0);

    std::vector<int32_t> seq;
    for (int32_t i = 1; i <= 10; ++i) seq.push_back(i);
    d.append(seq.data(), seq.size());
    CHECK(d.size() == 10);
    CHECK(d.history() == seq);
    CHECK(d.propose(4, out) == 0);          // 8,9,10 never seen before
    CHECK(d.last_match() == 0);

    // propose_after: the extra tokens form a temporary suffix 1,2,3 and the history is left unchanged.
    const int32_t extra[3] = {1, 2, 3};
    int k = d.propose_after(extra, 3, 4, out);
    CHECK(k == 4);
    CHECK(k == 4 && out[0] == 4 && out[1] == 5 && out[2] == 6 && out[3] == 7);
    CHECK(d.last_match() == 3);
    CHECK(d.size() == 10);
    CHECK(d.propose_after(extra, 0, 4, out) == 0);

    // Appending the same tokens for real.
    d.append(extra, 3);
    CHECK(d.size() == 13);
    k = d.propose(4, out);
    CHECK(k == 4);
    CHECK(k == 4 && out[0] == 4 && out[3] == 7);
    CHECK(d.last_match() == 3);
    CHECK(d.propose(0, out) == 0);
    CHECK(d.propose(2, out) == 2);

    // Single-token append overload.
    const size_t n = d.size();
    d.append(77);
    CHECK(d.size() == n + 1);
    CHECK(d.history().back() == 77);

    d.reset();
    CHECK(d.size() == 0 && d.last_match() == 0);
    CHECK(d.propose(4, out) == 0);

    // A longer minimum match refuses a 3-token match.
    SuffixDrafter strict(5, 32, 1u << 10);
    strict.append(seq.data(), seq.size());
    strict.append(extra, 3);
    CHECK(strict.propose(4, out) == 0);

    // A 5-token repeat meets that minimum.
    SuffixDrafter five(5, 32, 1u << 10);
    five.append(seq.data(), seq.size());
    const int32_t rep[5] = {1, 2, 3, 4, 5};
    five.append(rep, 5);
    k = five.propose(3, out);
    CHECK(k == 3);
    CHECK(k == 3 && out[0] == 6 && out[1] == 7 && out[2] == 8);
    CHECK(five.last_match() == 5);
}

// ---------------------------------------------------------------------------------------------------------------
void test_aux_cpus() {
    namespace ac = archi::aux_cpus;
    std::vector<int> list;
    CHECK(ac::parse_cpu_list("24,26,30-31", list));
    CHECK((list == std::vector<int>{24, 26, 30, 31}));
    CHECK(ac::parse_cpu_list("5", list) && list == std::vector<int>{5});
    CHECK(ac::parse_cpu_list("0-3", list) && list == std::vector<int>({0, 1, 2, 3}));
    CHECK(!ac::parse_cpu_list("", list));
    CHECK(!ac::parse_cpu_list("a", list));
    CHECK(!ac::parse_cpu_list("1,,2", list));
    CHECK(!ac::parse_cpu_list("1,", list));

    ac::Config cfg;
    std::string err;
    CHECK(ac::parse_spec("", cfg, err) && !cfg.on);
    CHECK(ac::parse_spec("off", cfg, err) && !cfg.on);
    CHECK(ac::parse_spec("auto", cfg, err) && cfg.on && !cfg.use_list);
    CHECK(ac::parse_spec("2,4-5", cfg, err) && cfg.on && cfg.use_list);
    CHECK((cfg.list == std::vector<int>{2, 4, 5}));
    err.clear();
    CHECK(!ac::parse_spec("xyz", cfg, err));
    CHECK(!err.empty());
    CHECK(!cfg.on);

    std::vector<ac::LogicalCpu> allowed;
    for (int i = 0; i < 4; ++i) {
        ac::LogicalCpu c;
        c.cpu = i; c.pkg = 0; c.core = i;
        allowed.push_back(c);
    }
    // Host 2 and worker 3 are excluded; 9 is not an allowed CPU.
    CHECK((ac::restrict_list({1, 2, 3, 9}, allowed, 2, {3}) == std::vector<int>{1}));
    CHECK((ac::restrict_list({0, 1}, allowed, -1, {}) == std::vector<int>{0, 1}));
    CHECK(ac::restrict_list({}, allowed, 0, {}).empty());
    CHECK(ac::derive({}, 0, {}).empty());
}

void write_synth_gguf(const std::filesystem::path& p,
                      const std::vector<std::pair<std::string, std::string>>& str_kv,
                      const std::vector<std::string>& tensor_names) {
    std::vector<uint8_t> buf;
    auto put_u32 = [&](uint32_t v) {
        for (int i = 0; i < 4; ++i) buf.push_back((uint8_t)((v >> (8 * i)) & 0xFF));
    };
    auto put_u64 = [&](uint64_t v) {
        for (int i = 0; i < 8; ++i) buf.push_back((uint8_t)((v >> (8 * i)) & 0xFF));
    };
    auto put_str = [&](const std::string& s) {
        put_u64(s.size());
        buf.insert(buf.end(), s.begin(), s.end());
    };
    // Header: GGUF v3
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    put_u32(3);
    put_u64(tensor_names.size());
    put_u64(str_kv.size());
    for (const auto& [k, v] : str_kv) {
        put_str(k);
        put_u32(8);  // GGUF_TYPE_STRING
        put_str(v);
    }
    uint64_t offset = 0;
    for (const auto& name : tensor_names) {
        put_str(name);
        put_u32(1);   // n_dims = 1
        put_u64(4);   // ne[0] = 4 (F32 -> 16 bytes)
        put_u32(0);   // GGML_TYPE_F32
        put_u64(offset);
        offset += 32;
    }
    // Align to 32 bytes for data section
    while (buf.size() % 32 != 0) buf.push_back(0);
    // Append payload bytes covering all tensors
    if (!tensor_names.empty()) {
        buf.resize(buf.size() + (size_t)offset, 0);
    }
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)buf.size());
}

void test_ple_only_gguf_detection() {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path dir = fs::temp_directory_path(ec) / "archi_core_ple_only_test";
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);

    // 1) Explicit general.architecture == "strata-ple" -> true
    const fs::path p_arch = dir / "explicit_strata_ple.gguf";
    write_synth_gguf(p_arch, {{"general.architecture", "strata-ple"}}, {"per_layer_token_embd.weight"});
    CHECK(archi::weights::is_ple_only_gguf(archi::weights::GgufFile(p_arch.string())));

    // 1b) Canonical v1.2.0 general.architecture == "architec-ple" -> true
    const fs::path p_architec = dir / "explicit_architec_ple.gguf";
    write_synth_gguf(p_architec, {{"general.architecture", "architec-ple"}}, {"per_layer_token_embd.weight"});
    CHECK(archi::weights::is_ple_only_gguf(archi::weights::GgufFile(p_architec.string())));
    // 1c) "architec-ple" tag wins even with more than one tensor (explicit architecture, not the single-tensor rule)
    const fs::path p_architec_multi = dir / "explicit_architec_ple_multi.gguf";
    write_synth_gguf(p_architec_multi, {{"general.architecture", "architec-ple"}},
                     {"per_layer_token_embd.weight", "blk.0.attn_norm.weight"});
    CHECK(archi::weights::is_ple_only_gguf(archi::weights::GgufFile(p_architec_multi.string())));

    // 2) Standalone PLE GGUF without general.architecture (AD-461 / v1.1.1 case: n_tensors==1 & per_layer_token_embd.weight) -> true
    const fs::path p_standalone = dir / "standalone_ple_q5_1.gguf_file";
    write_synth_gguf(p_standalone, {}, {"per_layer_token_embd.weight"});
    CHECK(archi::weights::is_ple_only_gguf(archi::weights::GgufFile(p_standalone.string())));

    // 3) Mixed shard holding PLE + dense weight (like IQ3_S shard 2 / Gyro-M single GGUF) -> false
    const fs::path p_mixed = dir / "mixed_shard.gguf";
    write_synth_gguf(p_mixed, {{"general.architecture", "qwen3_5_moe"}},
                     {"per_layer_token_embd.weight", "blk.0.attn_norm.weight"});
    CHECK(!archi::weights::is_ple_only_gguf(archi::weights::GgufFile(p_mixed.string())));

    // 4) Single-tensor GGUF with a different tensor name -> false
    const fs::path p_other = dir / "other_single.gguf";
    write_synth_gguf(p_other, {}, {"blk.0.attn_norm.weight"});
    CHECK(!archi::weights::is_ple_only_gguf(archi::weights::GgufFile(p_other.string())));

    // 5) Empty GGUF (0 tensors, no strata-ple arch) -> false
    const fs::path p_empty = dir / "empty.gguf";
    write_synth_gguf(p_empty, {}, {});
    CHECK(!archi::weights::is_ple_only_gguf(archi::weights::GgufFile(p_empty.string())));

    // 6) Simulate startup_init_driver_b70 native_dense_gguf preservation for 4-shard UD-IQ4_XS vs standalone PLE override
    {
        std::vector<std::string> native_shards = {"s1.gguf", "s2.gguf", "s3.gguf", p_standalone.string()};
        std::vector<std::string> native_dense = native_shards;
        const bool ple_only = archi::weights::is_ple_only_gguf(archi::weights::GgufFile(p_standalone.string()));
        if (!ple_only && std::find(native_dense.begin(), native_dense.end(), p_standalone.string()) == native_dense.end()) {
            native_dense.push_back(p_standalone.string());
        }
        CHECK(native_dense == native_shards);  // 4-shard UD-IQ4_XS list unchanged

        // External standalone PLE passed alongside 3 model shards: must NOT be appended to native_dense
        std::vector<std::string> three_shards = {"s1.gguf", "s2.gguf", "s3.gguf"};
        std::vector<std::string> dense_ext = three_shards;
        if (!ple_only && std::find(dense_ext.begin(), dense_ext.end(), p_standalone.string()) == dense_ext.end()) {
            dense_ext.push_back(p_standalone.string());
        }
        CHECK(dense_ext == three_shards);
    }

    fs::remove_all(dir, ec);
}

// v1.2.0: canonical ARCHI_* lookup with hidden legacy STRATA_* fallback (own/runtime/env_b70.hpp)
void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value != nullptr ? value : "");  // an empty value removes the variable on Windows
#else
    if (value != nullptr) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

void test_env_precedence() {
    const char* kA = "ARCHI_ENVTEST_PROBE";
    const char* kS = "STRATA_ENVTEST_PROBE";
    set_env_var(kA, nullptr);
    set_env_var(kS, nullptr);
    CHECK(archi::env::get(kA) == nullptr);
    CHECK(!archi::env::has(kA));
    CHECK(!archi::env::is_on(kA));
    CHECK(!archi::env::is_disabled(kA));

    // (a) canonical alone
    set_env_var(kA, "1");
    CHECK(archi::env::get(kA) != nullptr && std::strcmp(archi::env::get(kA), "1") == 0);
    CHECK(archi::env::is_on(kA));
    CHECK(archi::env::get(kS) != nullptr && std::strcmp(archi::env::get(kS), "1") == 0);  // either spelling resolves
    set_env_var(kA, nullptr);

    // (b) hidden legacy fallback
    set_env_var(kS, "1");
    CHECK(archi::env::get(kA) != nullptr && std::strcmp(archi::env::get(kA), "1") == 0);
    CHECK(archi::env::has(kA) && archi::env::is_on(kA));
    set_env_var(kS, "off");
    CHECK(archi::env::is_disabled(kA));

    // (c) canonical wins, including "0" and "" over STRATA_*="1"
    set_env_var(kS, "1");
    set_env_var(kA, "0");
    CHECK(std::strcmp(archi::env::get(kA), "0") == 0);
    CHECK(!archi::env::is_on(kA) && archi::env::is_disabled(kA));
    CHECK(std::strcmp(archi::env::get(kS), "0") == 0);  // STRATA_ name resolves ARCHI_ first too
#if !defined(_WIN32)
    set_env_var(kA, "");  // an empty value is "set" on POSIX only (Windows _putenv removes it)
    CHECK(archi::env::get(kA) != nullptr && archi::env::get(kA)[0] == '\0');
    CHECK(!archi::env::is_on(kA));
#endif
    set_env_var(kA, "1");
    set_env_var(kS, "0");
    CHECK(archi::env::is_on(kA) && !archi::env::is_disabled(kA));
    set_env_var(kA, nullptr);
    set_env_var(kS, nullptr);

    // get_copy
    std::string out = "x";
    CHECK(!archi::env::get_copy(kA, out) && out.empty());
    set_env_var(kS, "abc");
    CHECK(archi::env::get_copy(kA, out) && out == "abc");
    set_env_var(kS, nullptr);

    // non-prefixed names pass straight through
    set_env_var("ARCHI_ENVTEST_OTHER_PLAIN", nullptr);
    CHECK(archi::env::get("PATH_NOT_A_ARCHI_NAME_XYZ") == nullptr);

    // get_with: injectable lookup
    std::map<std::string, std::string> m;
    auto look = [&m](const char* k) -> const char* {
        auto it = m.find(k);
        return it == m.end() ? nullptr : it->second.c_str();
    };
    CHECK(archi::env::get_with(look, "ARCHI_FOO") == nullptr);
    m["ARCHI_FOO"] = "canon";
    CHECK(std::strcmp(archi::env::get_with(look, "ARCHI_FOO"), "canon") == 0);
    m.clear();
    m["STRATA_FOO"] = "legacy";
    CHECK(std::strcmp(archi::env::get_with(look, "ARCHI_FOO"), "legacy") == 0);
    CHECK(std::strcmp(archi::env::get_with(look, "STRATA_FOO"), "legacy") == 0);
    m["ARCHI_FOO"] = "";
    CHECK(std::strcmp(archi::env::get_with(look, "ARCHI_FOO"), "") == 0);  // "" overrides legacy
    CHECK(std::strcmp(archi::env::get_with(look, "STRATA_FOO"), "") == 0);
    m["ARCHI_FOO"] = "0";
    CHECK(std::strcmp(archi::env::get_with(look, "ARCHI_FOO"), "0") == 0);
    CHECK(archi::env::get_with(look, nullptr) == nullptr);
    CHECK(archi::env::get_with(look, "UNRELATED") == nullptr);
}

}  // namespace

int main() {
    test_dequant();
    test_gguf_split();
    test_logit_bias();
    test_conversation_cache();
    test_session_save_reclaim();
    test_exchange_storage();
    test_split_rules();
    test_batch_groups();
    test_draft_kv_plan();
    test_conv_cache_rules();
    test_message_boundary();
    test_logits_selection();
    test_share_rules();
    test_window_set();
    test_controller();
    test_suffix_drafter();
    test_aux_cpus();
    test_ple_only_gguf_detection();
    test_env_precedence();

    std::printf("archi_core_test: %d passed, %d failed\n", g_pass, g_fail);
    if (g_fail == 0) {
        std::printf("ALL PASS\n");
        return 0;
    }
    return 1;
}
