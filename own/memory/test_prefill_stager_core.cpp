// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/memory/test_prefill_stager_core.cpp - ArcHitecture M7-4 (B4): CPU-only test of the host layers in
// own/memory/prefill_stager_b70.hpp (HostVec, PinnedUpload, StagerCore).  A mock "device": events are a fixed array.
#include "prefill_stager_b70.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace sb = archi_own::prefill_stager_b70;

static int g_cases = 0, g_fail = 0;
static void check(bool ok, const char* what, long a = 0, long b = 0) {
    ++g_cases;
    if (!ok) { ++g_fail; std::fprintf(stderr, "FAIL: %s (%ld vs %ld)\n", what, a, b); }
}

struct Mock {
    std::atomic<int> live_pinned{0}, allocs{0};
    bool fail_alloc = false;
    // events: slot -> recorded count (a fixed array)
    bool created[512] = {};
    std::atomic<int> recorded[512] = {};
    std::atomic<int> copies{0};
    std::vector<uint8_t> last_copy;
};
static bool m_alloc(void* c, void** out, size_t bytes) {
    Mock* m = static_cast<Mock*>(c);
    if (m->fail_alloc) return false;
    *out = std::malloc(bytes);
    if (*out) { ++m->live_pinned; ++m->allocs; }
    return *out != nullptr;
}
static void m_free(void* c, void* p) { static_cast<Mock*>(c)->live_pinned--; std::free(p); }
static bool m_ev_create(void* c, uint32_t s) { static_cast<Mock*>(c)->created[s] = true; return true; }
static void m_ev_destroy(void* c, uint32_t s) { static_cast<Mock*>(c)->created[s] = false; }
static bool m_ev_sync(void*, uint32_t) { return true; }
static bool m_ev_record(void* c, uint32_t s, void*) { static_cast<Mock*>(c)->recorded[s]++; return true; }
static bool m_copy(void* c, void* dst, const void* src, size_t bytes, void*) {
    Mock* m = static_cast<Mock*>(c);
    std::memcpy(dst, src, bytes);
    ++m->copies;
    return true;
}
static bool m_ssync(void*, void*) { return true; }

static sb::HostAllocOps host_ops(Mock* m, bool pageable = false) {
    sb::HostAllocOps h;
    h.ctx = m; h.alloc_host = m_alloc; h.free_host = m_free; h.force_pageable = pageable;
    return h;
}
static sb::CopyEventOps ev_ops(Mock* m) {
    sb::CopyEventOps e;
    e.ctx = m; e.event_create = m_ev_create; e.event_destroy = m_ev_destroy; e.event_sync = m_ev_sync;
    e.event_record = m_ev_record; e.copy_h2d_async = m_copy; e.stream_sync = m_ssync;
    return e;
}

// StagerCore's copy callback: the blob of job j is `bytes` bytes of a pattern (src[i] = j + i)
static bool copy_job(void* ctx, const sb::StagerCore::Job& jb, uint8_t* dst) {
    (void) ctx;
    for (size_t i = 0; i < jb.bytes; ++i) dst[i] = (uint8_t) (jb.src[i]);
    return jb.from == nullptr;   // a `from` job "fails"
}

static void test_hostvec() {
    Mock m;
    {
        sb::HostVec<int32_t> v(host_ops(&m));
        v.resize(100);
        check(v.pinned() && v.size() == 100 && m.live_pinned == 1, "hostvec pinned");
        v.resize(50);   // smaller: keeps the buffer
        check(v.pinned() && v.size() == 50 && m.allocs == 1, "hostvec shrink keeps");
        v.resize(200);
        check(v.pinned() && m.allocs == 2 && m.live_pinned == 1, "hostvec grow reallocs, frees old");
        v[199] = 7;
        check(v[199] == 7, "hostvec index");
    }
    check(m.live_pinned == 0, "hostvec frees");
    Mock m2;
    sb::HostVec<int32_t> p(host_ops(&m2, /*pageable=*/true));
    p.resize(10);
    check(!p.pinned() && m2.allocs == 0, "hostvec force_pageable");
    p[3] = 5;
    check(p[3] == 5, "hostvec pageable index");
    Mock m3;
    m3.fail_alloc = true;
    sb::HostVec<int32_t> q(host_ops(&m3));
    q.resize(10);
    check(!q.pinned(), "hostvec alloc failure falls back");
}

static void test_upload() {
    Mock m;
    {
        sb::PinnedUpload u;
        u.bind(host_ops(&m), ev_ops(&m), 3);
        u.init(16);
        check(m.created[3] && m.live_pinned == 1, "upload init creates event slot 3");
        std::vector<int32_t> src(16), dst(16, 0);
        for (int i = 0; i < 16; ++i) src[(size_t) i] = i * 3;
        check(u.upload(dst.data(), src.data(), 16, nullptr), "upload ok");
        check(dst == src && m.recorded[3] == 1, "upload content + event recorded");
        // larger than the buffer: direct copy + stream sync, no record
        std::vector<int32_t> big(64, 9), bdst(64, 0);
        check(u.upload(bdst.data(), big.data(), 64, nullptr) && bdst == big && m.recorded[3] == 1, "upload oversize direct");
        int32_t* b = u.begin(8);
        check(b != nullptr, "begin pinned");
        check(u.end(nullptr) && m.recorded[3] == 2, "end records");
        check(u.begin(100) == nullptr, "begin too large -> null");
        u.init(32);   // grows: old buffer released, event recreated
        check(m.live_pinned == 1 && m.created[3], "upload regrow");
    }
    check(m.live_pinned == 0 && !m.created[3], "upload release frees buffer and event");
    Mock mp;
    sb::PinnedUpload up;
    up.bind(host_ops(&mp, true), ev_ops(&mp), 0);
    up.init(8);
    std::vector<int32_t> s(8, 4), d(8, 0);
    check(up.upload(d.data(), s.data(), 8, nullptr) && d == s && mp.allocs == 0 && !mp.created[0], "upload pageable path");
}

static void test_claim() {
    // 16-bit generation / 24-bit count CAS claim, in a stager with no work threads
    sb::StagerCore st;
    Mock m;
    sb::StagerCore::Ops ops;
    ops.host = host_ops(&m); ops.ev = ev_ops(&m); ops.copy_job = copy_job;
    st.kRing = 4;
    check(st.init(ops, 64, 0), "stager init (0 threads)");
    check(m.created[0] && m.created[3] && !m.created[4], "ring events slots 0..3");
    std::vector<uint8_t> blob(64, 1);
    std::vector<sb::StagerCore::Job> js(5, sb::StagerCore::Job{blob.data(), 64, nullptr, 0, 0});
    st.start(std::move(js));
    // generation 1 (gen_ starts 0, ++ -> 1)
    check(st.claim(1) == 0 && st.claim(1) == 1, "claim sequence");
    check(st.claim(2) == -1, "claim other generation -> -1");
    check(st.claim(1 + 0x10000) == 2, "claim: generation compared modulo 16 bits");
    check(st.claim(1) == 3 && st.claim(1) == 4 && st.claim(1) == -1, "claim exhausts");
    st.finish();
    check(st.claim(1) == -1, "finish: nothing more to claim");
}

static void test_threads() {
    Mock m;
    sb::StagerCore::Ops ops;
    ops.host = host_ops(&m); ops.ev = ev_ops(&m); ops.copy_job = copy_job; ops.sleep_wait = true;
    {
        sb::StagerCore st;
        st.kRing = 8;
        check(st.init(ops, 4096, 6), "stager init (6 threads)");
        const int n = 5000;   // > kRing: the issued_one handshake gates the ring's reuse
        std::vector<std::vector<uint8_t>> src((size_t) n, std::vector<uint8_t>(4096));
        std::vector<sb::StagerCore::Job> js;
        for (int j = 0; j < n; ++j) {
            for (size_t i = 0; i < 4096; ++i) src[(size_t) j][i] = (uint8_t) (j * 31 + i);
            js.push_back({src[(size_t) j].data(), 4096, nullptr, 0, j});
        }
        st.start(std::move(js));
        bool all_ok = true;
        for (int j = 0; j < n; ++j) {
            const uint8_t* hb = st.wait(j);
            // the copy of job j is in buffer j % kRing, intact until issued_one(j)
            for (size_t i = 0; i < 4096 && all_ok; i += 511) all_ok = hb[i] == (uint8_t) (j * 31 + i);
            st.issued_one(j, nullptr);
        }
        st.finish();
        check(all_ok, "5000 jobs through an 8-deep ring, every blob intact");
        check(!st.failed.load(), "no job failed");
        check(m.recorded[0] + m.recorded[1] + m.recorded[2] + m.recorded[3] + m.recorded[4] + m.recorded[5] + m.recorded[6] +
                  m.recorded[7] == n, "issued_one recorded one event per job", (long) n);
        // a second generation after finish()
        std::vector<sb::StagerCore::Job> j2;
        std::vector<uint8_t> one(4096, 0x5A);
        j2.push_back({one.data(), 4096, nullptr, 0, 0});
        st.start(std::move(j2));
        check(st.wait(0)[100] == 0x5A, "second generation");
        st.issued_one(0, nullptr);
        st.finish();
        // a failing job
        std::vector<sb::StagerCore::Job> j3;
        j3.push_back({one.data(), 4096, &m, 0, 0});   // `from` set: the mock copy fails
        st.start(std::move(j3));
        (void) st.wait(0);
        check(st.failed.exchange(false), "failed flag set by a failing copy_job");
        st.finish();
    }
    check(m.live_pinned == 0, "stager frees its pinned ring");
    check(!m.created[0] && !m.created[7], "stager destroys its events");
}

static void test_misc() {
    int64_t r0, nr;
    int64_t cov = 0;
    for (int i = 0; i < 8; ++i) { sb::handoff_piece_b70(1000, 8, i, r0, nr); check(r0 == cov, "piece contiguous", r0, cov); cov += nr; }
    check(cov == 1000, "pieces cover T", cov);
    sb::handoff_piece_b70(5, 8, 7, r0, nr);
    check(nr == 0 && r0 == 5, "empty tail piece");
    check(sb::handoff_pipe_pieces_b70(nullptr, 8, 16) == 8, "pipe default 8");
    check(sb::handoff_pipe_pieces_b70("1", 8, 16) == 0, "pipe 1 -> 0");
    check(sb::handoff_pipe_pieces_b70("0", 8, 16) == 0, "pipe 0 -> 0");
    check(sb::handoff_pipe_pieces_b70("99", 8, 16) == 16, "pipe clamp 16");
}

int main() {
    test_hostvec();
    test_upload();
    test_claim();
    test_threads();
    test_misc();
    std::printf("prefill_stager_core test: %d cases, %d failures\n", g_cases, g_fail);
    return g_fail == 0 ? 0 : 1;
}
