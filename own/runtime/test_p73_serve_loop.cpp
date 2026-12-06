// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/test_p73_serve_loop.cpp - ArcHitecture M7-3 (Track C): CPU-only checks of own/runtime/serve_protocol_b70.hpp
// (command parser, reply lines) and own/runtime/serve_loop_b70.hpp (stdin queue with a scripted reader, ShortReadCost,
// victim choice, JobThread, ServeLoopDriver with mock ops).  No GPU, no strata/ header, never touches descriptor 0.
//
// Build (CMakeLists.txt is the owner's): add_executable(p73_serve_loop_test own/runtime/test_p73_serve_loop.cpp)
//   target_include_directories(... PRIVATE own)  target_link_libraries(... strata_warnings Threads::Threads)
#include "runtime/serve_loop_b70.hpp"
#include "runtime/serve_protocol_b70.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace sp = archi_own::serve_proto;
namespace sl = archi_own::serve_loop_b70;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)
#define CHECK_EQ(a, b) do { const std::string x_ = (a), y_ = (b); if (x_ != y_) { std::fprintf(stderr, "FAIL %s:%d: [%s] != [%s]\n", __FILE__, __LINE__, x_.c_str(), y_.c_str()); ++g_fail; } } while (0)

// ---- a scripted reader: hands out `chunks` one read at a time, then EOF --------------------------------------------------
struct Script {
    std::vector<std::string> chunks;
    size_t next = 0;
};
static std::ptrdiff_t script_read(void* c, char* buf, std::size_t n) {
    auto* s = static_cast<Script*>(c);
    if (s->next >= s->chunks.size()) return 0;
    const std::string& ch = s->chunks[s->next++];
    const std::size_t k = std::min(n, ch.size());
    std::memcpy(buf, ch.data(), k);
    return (std::ptrdiff_t) k;
}

static void test_parser() {
    using K = sp::CommandKind;
    CHECK(sp::parse_serve_command("").kind == K::Empty);
    CHECK(sp::parse_serve_command("QUIT").kind == K::Quit);
    CHECK(sp::parse_serve_command("QUIT\r").kind == K::Quit);
    CHECK(sp::parse_serve_command("STOP").kind == K::Stop);
    CHECK(sp::parse_serve_command("QUITX").kind == K::Unknown);
    { const auto c = sp::parse_serve_command("BSTOP 3"); CHECK(c.kind == K::BStop && c.slot == 3); }
    CHECK(sp::parse_serve_command("BSTOP").kind == K::Unknown);   // no space: not a BSTOP
    CHECK(sp::parse_serve_command("BYIELD 2").kind == K::BYield);
    CHECK(sp::parse_serve_command("BYIELD").kind == K::BYield);
    { const auto c = sp::parse_serve_command("VRAM"); CHECK(c.kind == K::Vram); }
    CHECK(sp::parse_serve_command("VRAMX").kind == K::Vram);       // the original matched the bare prefix
    { const auto c = sp::parse_serve_command("SAVE /tmp/a b.sess"); CHECK(c.kind == K::Save && c.text == "/tmp/a b.sess"); }
    { const auto c = sp::parse_serve_command("RESTORE x"); CHECK(c.kind == K::Restore && c.text == "x"); }
    CHECK(sp::parse_serve_command("GEN 8 1,2,3").kind == K::Gen);
    CHECK(sp::parse_serve_command("GENI 8 f 1,2,3").kind == K::GenI);
    CHECK(sp::parse_serve_command("GEN8").kind == K::Unknown);
    {
        const std::string line = "BGEN 2 16 temperature=0.7 5,6,7";
        const auto c = sp::parse_serve_command(line);
        CHECK(c.kind == K::BGen && c.slot == 2 && c.max_new == 16 && c.syntax_ok);
        CHECK_EQ(sp::bgen_to_gen_line(false, line, c.rest_pos), "GEN 1 temperature=0.7 5,6,7");
        const std::string li = "BGENI 0 4 f.bin 9";
        const auto ci = sp::parse_serve_command(li);
        CHECK(ci.kind == K::BGenI && ci.slot == 0 && ci.max_new == 4);
        CHECK_EQ(sp::bgen_to_gen_line(true, li, ci.rest_pos), "GENI 1 f.bin 9");
    }
    { const auto c = sp::parse_serve_command("BGEN 1 x"); CHECK(c.kind == K::BGen && !c.syntax_ok); }
    // VRAM arguments
    long long r = 0;
    std::string e;
    CHECK(sp::parse_vram_args("VRAM", 700, r, e) && r == 700);
    CHECK(sp::parse_vram_args("VRAM   ", 700, r, e) && r == 700);
    CHECK(sp::parse_vram_args("VRAM 1024", 700, r, e) && r == 1024);
    CHECK(!sp::parse_vram_args("VRAM abc", 700, r, e) && e == "expected: VRAM [reserve_mib]");
    CHECK(!sp::parse_vram_args("VRAM -5", 700, r, e));
    // GEN header
    {
        sp::SamplingSpec spec;
        const std::string line = "GEN 12 temperature=0.5 seed=9 bogus=1 10,11,12";
        const auto h = sp::parse_gen_header(line, false, spec);
        CHECK(h.max_new == 12 && spec.seed == 9 && spec.temperature == 0.5f);
        CHECK_EQ(h.ids_begin, "10,11,12");
        sp::SamplingSpec s2;
        const std::string li = "GENI 3 top_k=5 /tmp/emb.bin 1,2";
        const auto hi = sp::parse_gen_header(li, true, s2);
        CHECK(hi.max_new == 3 && s2.top_k == 5 && hi.emb_path == "/tmp/emb.bin");
        CHECK_EQ(hi.ids_begin, " 1,2");   // the ids start after the gap, as before (the id parser skips blanks)
        const auto hn = sp::parse_gen_header("GENI 3 1,2", true, s2);   // no gap: no file
        CHECK(hn.emb_path.empty());
    }
}

static void test_formats() {
    CHECK_EQ(sp::format_vram(512, 100, 200, 3, 6, 700, 2048),
             "VRAM reserve_mib=512 expert_slots=100 expert_slots_full=200 expert_cache_mib=3 expert_cache_full_mib=6 "
             "vram_free_mib=700 prompt_chunk=2048\n");
    CHECK_EQ(sp::format_swait("capture", 30), "SWAIT capture 30\n");
    CHECK_EQ(sp::format_session(5, 9), "SESSION 5 9\n");
    CHECK_EQ(sp::format_saved(10, 4096, 12.34), "SAVED 10 4096 12.3\n");
    CHECK_EQ(sp::format_restored(10, 4096, 0.05), "RESTORED 10 4096 0.1\n");
    CHECK_EQ(sp::format_serr("io", true, "a\nb\r"), "SERR io 1 a b \n");
    CHECK_EQ(sp::format_serr("invalid", false, "x"), "SERR invalid 0 x\n");
    CHECK_EQ(sp::format_fatal("boom"), "FATAL boom\n");
    CHECK_EQ(sp::format_fatal_restore("why"), "FATAL restoring the session file failed after the device state was changed: why\n");
    CHECK_EQ(sp::format_token(42), "T 42\n");
    CHECK_EQ(sp::format_logprob_nan(), "LP nan\n");
    const int32_t ids[2] = {7, 9};
    const double lps[2] = {-0.5, -1.25};
    CHECK_EQ(sp::format_logprob(-0.1, ids, lps, 2), "LP -0.100000 7:-0.500000 9:-1.250000\n");
    CHECK_EQ(sp::format_logprob(-0.1, ids, lps, 0), "LP -0.100000\n");
    CHECK_EQ(sp::format_reused(33), "REUSED 33\n");
    CHECK_EQ(sp::format_err("nope"), "ERR nope\n");
    CHECK_EQ(sp::format_badm(2, true), "BADM 2 1\n");
    CHECK_EQ(sp::format_badm(2, false), "BADM 2 0\n");
    CHECK_EQ(sp::format_bt(1, 77), "BT 1 77\n");
    CHECK_EQ(sp::format_bdone(1, 5, "length", 12.0), "BDONE 1 5 length 12.0\n");
    CHECK_EQ(sp::format_bdone(1, 5, "nonfinite", 12.04), "BDONE 1 5 nonfinite 12.0\n");
    CHECK_EQ(sp::format_yielded(3, 4096), "YIELDED 3 4096\n");
    sp::InfoFields f;
    f.context = 1000; f.kv = "q8"; f.spec = 4; f.cvec = "none"; f.pcie_frac = 0.5; f.spec_min_p = 0.25;
    f.spec_window = "auto"; f.experts_ram = "arena"; f.igc_workaround = "none"; f.engine = "xe-test";
    const std::string info = sp::format_info(f);
    CHECK(info.rfind("INFO logit_bias=1 context=1000 kv=q8 kv_resident=0 ", 0) == 0);
    CHECK(info.find(" pcie_frac=0.50 spec_min_p=0.25 spec_window=auto ") != std::string::npos);
    CHECK(info.size() > 400);   // longer than detail::fmt's first buffer: the second pass
    CHECK(info.substr(info.size() - 21) == "igc_workaround=none e" || info.find("igc_workaround=none engine=xe-test\n") == info.size() - 35);
}

static void test_queue() {
    // CRLF, a STOP between lines, a line split across reads, an unterminated last line
    Script s;
    s.chunks = {"GEN 1 5\r\nST", "OP\r\nBSTOP 2\nBYIELD 1\r\nVRAM\n", "QU", "IT"};
    sl::StdinCommandQueue q;
    sl::StdinCommandQueue::Config cfg;
    cfg.read_fn = &script_read;
    cfg.read_ctx = &s;
    q.start(cfg);
    std::string line;
    CHECK(q.next_line(line) && line == "GEN 1 5");
    // BSTOP / BYIELD look-ahead: they leave the queue, VRAM stays
    // (wait until the reader has queued everything)
    for (int i = 0; i < 200 && q.pending() < 4; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    CHECK(q.stop_requested());
    q.clear_stop();
    CHECK(!q.stop_requested());
    struct Seen { std::vector<int> stop, yield; } seen;
    q.drain_prompt_controls([](void* c, int b) { static_cast<Seen*>(c)->stop.push_back(b); },
                            [](void* c, int b) { static_cast<Seen*>(c)->yield.push_back(b); }, &seen);
    CHECK(seen.stop.size() == 1 && seen.stop[0] == 2);
    CHECK(seen.yield.size() == 1 && seen.yield[0] == 1);
    CHECK(q.try_pop(line) && line == "VRAM");
    CHECK(q.next_line(line) && line == "QUIT");   // the unterminated last line is delivered at EOF
    CHECK(!q.next_line(line));                    // EOF
    CHECK(!q.try_pop(line));
}

static void test_queue_outlives_owner() {
    // the reader may still be reading after the queue object is gone: it owns its state
    static Script s;
    s.chunks = {"A\n", "B\n"};
    s.next = 0;
    {
        sl::StdinCommandQueue q;
        sl::StdinCommandQueue::Config cfg;
        cfg.read_fn = &script_read;
        cfg.read_ctx = &s;
        q.start(cfg);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    CHECK(true);   // no crash, no sanitizer report
}

static void test_short_read() {
    sl::ShortReadCost c;
    CHECK(c.windows(10, 20, false, 100));       // nothing measured: the limit decides
    CHECK(!c.windows(30, 20, false, 100));
    for (int i = 0; i < 5; ++i) c.add_windows(10, 100.0, 100);   // first one is dropped; 4 reads of 10 ms a token
    CHECK(c.window_ms(100) == 10.0);
    CHECK(c.window_ms(100000) < 0);             // too far to say
    for (int i = 0; i < 5; ++i) c.add_batched(10 + i, 150.0 + 4.0 * (10 + i), 100);
    CHECK(c.batched_near(100) == 4);
    CHECK(c.limit_now(100) >= 0);
    CHECK(sl::ShortReadCost::close_pos(100, 200) && !sl::ShortReadCost::close_pos(100, 201));
}

static size_t spread_stub(const int64_t*, const uint64_t*, size_t, int64_t, const bool*, const bool*) { return 99; }
static size_t lru_stub(const uint64_t* stamps, size_t n, int64_t, const bool* tail, const bool* pinned) {
    size_t v = 0;
    bool have = false;
    for (size_t i = 0; i < n; ++i) {
        if (pinned != nullptr && pinned[i]) continue;
        if (tail != nullptr && tail[i]) return i;   // the tail leaves first
        if (!have || stamps[i] < stamps[v]) { v = i; have = true; }
    }
    return v;
}

static void test_planner() {
    using P = sl::PromptCutPlanner;
    CHECK(P::periodic_due(1000, 2000, 2000) && !P::periodic_due(1000, 1999, 2000) && !P::periodic_due(0, 5, 0));
    CHECK(P::tail_due(true, 3, 1000, false, false, 5000, 4900, 8, 200));
    CHECK(!P::tail_due(true, 3, 1000, true, false, 5000, 4900, 8, 200));     // multi GPU
    CHECK(!P::tail_due(true, 3, 1000, false, true, 5000, 4900, 8, 200));     // already saved
    CHECK(!P::tail_due(true, 3, 1000, false, false, 5000, 4900, 8, 50));     // not the last chunk
    CHECK(!P::tail_due(true, 3, 1000, false, false, 5000, 4995, 8, 200));    // within a short read of the end
    CHECK(P::prefix_len_ok(5, 6) && !P::prefix_len_ok(6, 6) && !P::prefix_len_ok(0, 6));
    const std::vector<int32_t> pre = {1, 2, 3};
    const std::vector<int64_t> ids = {1, 2, 3, 4};
    CHECK(P::prefix_equal(pre, ids, 3));
    const std::vector<int64_t> ids2 = {1, 9, 3, 4};
    CHECK(!P::prefix_equal(pre, ids2, 3));
    sl::VictimRules rules;
    rules.spread = &spread_stub;
    rules.lru = &lru_stub;
    const sl::CheckpointMeta m[3] = {{100, 5, true}, {200, 3, false}, {300, 9, false}};
    CHECK(P::pick_victim(m, 3, 3, -1, true, rules) == 99);
    CHECK(P::pick_victim(m, 3, 3, -1, false, rules) == 1);    // the pinned root is skipped, 3 < 9
    CHECK(P::pick_victim(m, 3, 3, 300, false, rules) == 2);   // the tail leaves first
}

static void test_job_thread() {
    struct Init { int cpu = -2; bool given = true; } init;
    int ran = 0;
    {
        sl::JobThread jt([](void* c, int cpu, bool given) { auto* i = static_cast<Init*>(c); i->cpu = cpu; i->given = given; }, &init);
        auto job = [&] { ++ran; };
        CHECK(jt.idle());
        jt.post(job);
        jt.wait();
        jt.post(job);
        jt.wait();
        jt.post([](void* c) { ++*static_cast<int*>(c); }, &ran);
        jt.wait();
    }
    CHECK(ran == 3);
    CHECK(init.cpu == -1 || init.cpu >= 0);   // STRATA_ADAPT_JOB_CPU unset in the test environment: -1, not given
    CHECK(sl::adapt_round_due(false, 10, 5, 4) && !sl::adapt_round_due(false, 8, 5, 4) && !sl::adapt_round_due(true, 99, 0, 4));
    CHECK(sl::adapt_lag() >= 1);
}

// ---- the driver ---------------------------------------------------------------------------------------------------------
struct Mock {
    bool pending = false;
    int pumps = 0;
    std::vector<int> bstops;
    int drains = 0;
    bool drain_ok = true;
    long free_slot = 1;
    int admitted = -1;
    long long admitted_max = 0;
    int maint = 0;
    bool maint_quit = false;
    bool batch_decoding = false;
    std::string vram_line;
    std::string vram_err;
};
static sl::ServeLoopOps mock_ops(Mock& m) {
    sl::ServeLoopOps o;
    o.ctx = &m;
    o.work_pending = [](void* c) { return static_cast<Mock*>(c)->pending; };
    o.pump = [](void* c) { ++static_cast<Mock*>(c)->pumps; return true; };
    o.bstop = [](void* c, int b) { static_cast<Mock*>(c)->bstops.push_back(b); };
    o.adapt_drain = [](void* c) { return static_cast<Mock*>(c)->drain_ok; };
    o.admit_reset = [](void* c) { static_cast<Mock*>(c)->admitted = -1; };
    o.slot_free = [](void* c, long s) { return s == static_cast<Mock*>(c)->free_slot; };
    o.admit = [](void* c, int s, long long mn) { static_cast<Mock*>(c)->admitted = s; static_cast<Mock*>(c)->admitted_max = mn; };
    o.batch_option = [](void*) { return 4; };
    o.maintenance = [](void* c, bool q) { ++static_cast<Mock*>(c)->maint; static_cast<Mock*>(c)->maint_quit = q; };
    o.batch_decoding = [](void* c) { return static_cast<Mock*>(c)->batch_decoding; };
    o.vram = [](void* c, const std::string& l, std::string& e) { static_cast<Mock*>(c)->vram_line = l; e = static_cast<Mock*>(c)->vram_err; };
    return o;
}

static void test_driver() {
    using sp::CommandKind;
    Script s;
    s.chunks = {"BSTOP 3\nBYIELD 1\nBGEN 1 8 5,6\nBGEN 0 8 5\nVRAM 600\nVRAM\nGEN 4 1,2\nSAVE /x\nQUIT\n"};
    sl::StdinCommandQueue q;
    sl::StdinCommandQueue::Config cfg;
    cfg.read_fn = &script_read;
    cfg.read_ctx = &s;
    q.start(cfg);
    Mock m;
    sl::ServeLoopDriver d(q, mock_ops(m));
    std::string line;
    sp::ServeCommand cmd;
    CHECK(d.step(line, cmd) == sl::LoopStep::Continue);                   // BSTOP 3
    CHECK(m.bstops.size() == 1 && m.bstops[0] == 3);
    CHECK(d.step(line, cmd) == sl::LoopStep::Continue);                   // BYIELD
    CHECK(d.step(line, cmd) == sl::LoopStep::Dispatch);                   // BGEN 1 8 -> GEN 1 5,6
    CHECK(m.admitted == 1 && m.admitted_max == 8 && line == "GEN 1 5,6" && cmd.kind == CommandKind::Gen);
    CHECK(d.step(line, cmd) == sl::LoopStep::Continue);                   // BGEN 0: no such free slot (stdout)
    CHECK(d.step(line, cmd) == sl::LoopStep::Continue);                   // VRAM 600
    CHECK(m.vram_line == "VRAM 600");
    m.batch_decoding = true;
    CHECK(d.step(line, cmd) == sl::LoopStep::Continue);                   // VRAM while decoding: ERR
    m.batch_decoding = false;
    CHECK(d.step(line, cmd) == sl::LoopStep::Dispatch && cmd.kind == CommandKind::Gen);
    CHECK(d.step(line, cmd) == sl::LoopStep::Dispatch && cmd.kind == CommandKind::Save && cmd.text == "/x");
    CHECK(d.step(line, cmd) == sl::LoopStep::Quit && m.maint_quit);
    CHECK(d.step(line, cmd) == sl::LoopStep::Quit);                       // EOF
    // pending work: no line -> pump
    m.pending = true;
    CHECK(d.step(line, cmd) == sl::LoopStep::Continue && m.pumps == 1);
    std::fflush(stdout);
}

int main() {
    test_parser();
    test_formats();
    test_queue();
    test_queue_outlives_owner();
    test_short_read();
    test_planner();
    test_job_thread();
    test_driver();
    if (g_fail == 0) std::printf("p73_serve_loop_test: all checks passed\n");
    return g_fail == 0 ? 0 : 1;
}
