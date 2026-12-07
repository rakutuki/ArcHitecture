// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/watchdog_b70.hpp - ArcHitecture M7-5 (B1): process memory sampling, stall diagnostics, fatal signal and
// uncaught-exception reporting, stall-hook re-entrancy guard, and POSIX disk-wait / rotational probes.  Header only,
// C++20, zero strata/ dependency.
#pragma once

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <thread>
#include <utility>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef NOGDI
#    define NOGDI
#  endif
#  pragma push_macro("near")
#  pragma push_macro("far")
#  pragma push_macro("ERROR")
#  include <windows.h>
#  include <psapi.h>
#  include <io.h>
#  ifdef near
#    undef near
#  endif
#  ifdef far
#    undef far
#  endif
#  ifdef ERROR
#    undef ERROR
#  endif
#  pragma pop_macro("ERROR")
#  pragma pop_macro("far")
#  pragma pop_macro("near")
#else
#  include <sys/stat.h>
#  if defined(__linux__)
#    include <sys/sysmacros.h>
#  endif
#  include <unistd.h>
#endif

namespace archi_own::watchdog_b70 {

struct MemSample {
    unsigned long long faults = 0;
    unsigned long long rss_mib = 0;
    unsigned long long avail_mib = 0;
    unsigned long long commit_mib = 0;
};

inline MemSample sample_process_memory() {
    MemSample m;
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc{};
    if (::K32GetProcessMemoryInfo(::GetCurrentProcess(), &pmc, sizeof pmc)) {
        m.faults = pmc.PageFaultCount;
        m.rss_mib = pmc.WorkingSetSize >> 20;
        m.commit_mib = pmc.PagefileUsage >> 20;
    }
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (::GlobalMemoryStatusEx(&ms)) m.avail_mib = ms.ullAvailPhys >> 20;
#else
    if (std::FILE* f = std::fopen("/proc/self/stat", "r")) {
        char buf[4096];
        const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
        buf[n] = 0;
        std::fclose(f);
        const char* s = std::strrchr(buf, ')');
        for (int field = 2; s && field < 12; ++field) s = std::strchr(s + 1, ' ');
        if (s) m.faults = std::strtoull(s + 1, nullptr, 10);
    }
    auto kb = [](const char* path, const char* key) -> unsigned long long {
        unsigned long long v = 0;
        if (std::FILE* f = std::fopen(path, "r")) {
            char line[256];
            const size_t kl = std::strlen(key);
            while (std::fgets(line, sizeof line, f)) {
                if (std::strncmp(line, key, kl) == 0) {
                    v = std::strtoull(line + kl, nullptr, 10);
                    break;
                }
            }
            std::fclose(f);
        }
        return v;
    };
    m.rss_mib = kb("/proc/self/status", "VmRSS:") >> 10;
    m.commit_mib = kb("/proc/self/status", "VmSwap:") >> 10;
    m.avail_mib = kb("/proc/meminfo", "MemAvailable:") >> 10;
#endif
    return m;
}

inline uint64_t file_tier_activity() {
#if defined(__linux__)
    uint64_t total = 0;
    if (std::FILE* f = std::fopen("/proc/self/stat", "r")) {
        char buf[1024] = {};
        const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
        std::fclose(f);
        const char* p = std::strrchr(buf, ')');
        if (p != nullptr && n > 0) {
            const char* q = p + 1;
            for (int field = 0; field < 9 && q != nullptr; ++field) q = std::strchr(q + 1, ' ');
            char* end = nullptr;
            const unsigned long long majflt = q != nullptr ? std::strtoull(q, &end, 10) : 0;
            if (q != nullptr && end != q) total += majflt;
        }
    }
    if (std::FILE* f = std::fopen("/proc/self/io", "r")) {
        char line[256];
        while (std::fgets(line, sizeof(line), f) != nullptr) {
            static constexpr char kKey[] = "read_bytes:";
            if (std::strncmp(line, kKey, sizeof(kKey) - 1) != 0) continue;
            char* end = nullptr;
            const unsigned long long v = std::strtoull(line + sizeof(kKey) - 1, &end, 10);
            if (end != line + sizeof(kKey) - 1) total += v >> 20;
        }
        std::fclose(f);
    }
    return total;
#else
    return 0;
#endif
}

inline std::string format_stage_text(const char* where, int64_t detail, int64_t chunk) {
    std::string s = std::string(where != nullptr ? where : "?") + " " + std::to_string((long long) detail);
    if (chunk >= 0) s += " of the prompt chunk from token " + std::to_string((long long) chunk);
    return s;
}

inline void format_pipeline_bits(int b, char out[16]) {
    std::snprintf(out, 16, "%c%c%c%c%c%c",
                  (b & 1) ? 'R' : '-', (b & 2) ? 'L' : '-', (b & 4) ? 'F' : '-',
                  (b & 8) ? 'C' : '-', (b & 16) ? 'S' : '-', (b & 32) ? 'V' : '-');
}

struct PipelineDiagSnapshot {
    long long iters = 0;
    int a_seq = 0;
    int a_bits = 0;
    int b_bits = 0;
    int d_bits = 0;
    int chain_kind = 0;
    int chain_live = 0;
    int doomed = 0;
    int ending = 0;
};

inline void print_pipeline_diag_header(std::FILE* f, const PipelineDiagSnapshot& s) {
    if (f == nullptr) return;
    char ba[16], bb[16], bd[16];
    format_pipeline_bits(s.a_bits, ba);
    format_pipeline_bits(s.b_bits, bb);
    format_pipeline_bits(s.d_bits, bd);
    std::fprintf(f,
                 "  pipelined loop: %lld iterations; A seq %d [%s] B [%s] D [%s] (Ready Launched Finished Committed "
                 "S1-launched S1-done); chain kind %d live %d; doomed %d ending %d\n",
                 s.iters, s.a_seq, ba, bb, bd, s.chain_kind, s.chain_live, s.doomed, s.ending);
}

#if !defined(_WIN32)
inline int on_rotational_disk(const std::string& path, std::string& dev) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) return -1;
    char sys[64];
    std::snprintf(sys, sizeof sys, "/sys/dev/block/%u:%u", (unsigned) major(st.st_dev), (unsigned) minor(st.st_dev));
    std::error_code ec;
    std::filesystem::path p = std::filesystem::canonical(sys, ec);
    for (int up = 0; !ec && up < 2; ++up, p = p.parent_path()) {
        std::ifstream q(p / "queue" / "rotational");
        int r = -1;
        if (q >> r) {
            dev = p.filename().string();
            return r;
        }
    }
    return -1;
}

inline void print_disk_wait_threads(std::FILE* f) {
    if (f == nullptr) return;
    std::map<std::string, int> where;
    int waiting = 0, threads = 0;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator("/proc/self/task", ec)) {
        ++threads;
        std::ifstream st(e.path() / "stat");
        std::string line;
        std::getline(st, line);
        const size_t rp = line.rfind(')');
        if (rp == std::string::npos || rp + 2 >= line.size() || line[rp + 2] != 'D') continue;
        ++waiting;
        std::ifstream w(e.path() / "wchan");
        std::string wc;
        std::getline(w, wc);
        ++where[wc.empty() || wc == "0" ? "?" : wc];
    }
    if (threads == 0) return;
    std::string list;
    for (const auto& [name, n] : where) list += (list.empty() ? " (" : ", ") + name + " x" + std::to_string(n);
    if (!list.empty()) list += ")";
    std::fprintf(f, "  threads waiting on the disk (state D): %d of %d%s%s\n", waiting, threads, list.c_str(),
                 waiting > 0 ? " - the engine is waiting for the drive: a rotational or failing disk with --ple-io "
                               "direct (#605: --ple-io ram), or a drive too slow for the reads asked of it" : "");
}
#endif

struct StallReportOps {
    const char* version = "";
    const char* where = "";
    int64_t detail = 0;
    int64_t chunk = -1;
    int64_t elapsed_s = 0;
    int64_t req_vram_free_mib = -1;
    uint64_t layers_during = 0;
    int sleep_between_passes_ms = 2000;
    void (*diag_pool)(std::FILE*, void*) = nullptr;
    void (*diag_verify)(std::FILE*, void*) = nullptr;
    void (*diag_pipeline)(std::FILE*, void*) = nullptr;
    MemSample (*sample_mem)(void*) = nullptr;
    void* ctx = nullptr;
};

inline void emit_stall_report(std::FILE* f, const StallReportOps& ops) {
    if (f == nullptr) return;
    const std::string st = format_stage_text(ops.where, ops.detail, ops.chunk);
    std::fprintf(f, "architec serve: stall report (engine %s): stage \"%s\" for %lld s; %llu layers served since the "
                    "last finished step (0 = stopped, more = slow)\n",
                 ops.version != nullptr ? ops.version : "?", st.c_str(), (long long) ops.elapsed_s,
                 (unsigned long long) ops.layers_during);
    if (ops.req_vram_free_mib >= 0) {
        std::fprintf(f, "  VRAM free when this request began: %lld MiB (a card the driver must move memory off of is "
                        "a cause of a window that never finishes: a larger --vram-reserve-mib leaves room)\n",
                     (long long) ops.req_vram_free_mib);
    }
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
            if (ops.sleep_between_passes_ms > 0)
                std::this_thread::sleep_for(std::chrono::milliseconds(ops.sleep_between_passes_ms));
            std::fprintf(f, "  2 s later:\n");
        }
        if (ops.diag_pool != nullptr) ops.diag_pool(f, ops.ctx);
        if (ops.diag_verify != nullptr) ops.diag_verify(f, ops.ctx);
#if !defined(_WIN32)
        print_disk_wait_threads(f);
#endif
        if (ops.diag_pipeline != nullptr) ops.diag_pipeline(f, ops.ctx);
        const MemSample m = ops.sample_mem != nullptr ? ops.sample_mem(ops.ctx) : sample_process_memory();
        std::fprintf(f, "  memory: %llu MiB resident, %llu MiB %s, %llu MiB RAM available; %llu %s\n",
                     m.rss_mib, m.commit_mib, "in swap", m.avail_mib, m.faults, "major page faults so far");
        std::fflush(f);
    }
}

inline const char* fatal_signal_name(int sig) {
    switch (sig) {
        case SIGSEGV: return "SIGSEGV (a bad memory access)";
#ifdef SIGBUS
        case SIGBUS: return "SIGBUS (a bad memory access)";
#endif
        case SIGILL: return "SIGILL (an instruction this CPU does not have)";
        case SIGFPE: return "SIGFPE (an arithmetic fault)";
        case SIGABRT: return "SIGABRT (an abort)";
        default: return "a fatal signal";
    }
}

inline void write_fd_raw(int fd, const char* s) {
    if (s == nullptr) return;
    const size_t n = std::strlen(s);
#if defined(_WIN32)
    (void) !::_write(fd, s, (unsigned) n);
#else
    (void) !::write(fd, s, n);
#endif
}

inline void handle_fatal_signal(int sig, const char* where) {
    const char* name = fatal_signal_name(sig);
    const char* w = where != nullptr ? where : "?";
    write_fd_raw(2, "architec generate: FATAL signal ");
    write_fd_raw(2, name);
    write_fd_raw(2, " while ");
    write_fd_raw(2, w);
    write_fd_raw(2, "\n");
    write_fd_raw(1, "ERR the engine crashed on ");
    write_fd_raw(1, name);
    write_fd_raw(1, " while ");
    write_fd_raw(1, w);
    write_fd_raw(1, "\n");
    std::signal(sig, SIG_DFL);
    std::raise(sig);
}

inline void install_fatal_signal_handler(void (*handler)(int)) {
#if defined(_WIN32)
    for (const int sig : {SIGSEGV, SIGILL, SIGFPE, SIGABRT}) (void) std::signal(sig, handler);
#else
    static char alt[64 * 1024];
    stack_t st{};
    st.ss_sp = alt;
    st.ss_size = sizeof alt;
    (void) sigaltstack(&st, nullptr);
    struct sigaction sa{};
    sa.sa_handler = handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_ONSTACK | SA_RESETHAND;
    for (const int sig : {SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGABRT}) (void) sigaction(sig, &sa, nullptr);
#endif
}

inline void emit_fatal_exception_lines(std::FILE* err_stream, std::FILE* out_stream,
                                       const char* where, int64_t detail, int64_t chunk,
                                       const std::string& report) {
    const char* w = where != nullptr ? where : "?";
    if (err_stream != nullptr) {
        std::fprintf(err_stream, "architec generate: FATAL while %s (detail %lld, prompt chunk at %lld): %s\n",
                     w, (long long) detail, (long long) chunk, report.c_str());
        std::fflush(err_stream);
    }
    if (out_stream != nullptr) {
        std::fprintf(out_stream, "ERR the engine stopped while %s (detail %lld, prompt chunk at %lld): %s\n",
                     w, (long long) detail, (long long) chunk, report.c_str());
        std::fflush(out_stream);
    }
}

// ---------------------------------------------------------------- best-effort stall hook (atomic re-entrancy guard)
inline std::function<void()>& stall_hook_fn() {
    static std::function<void()> g_hook;
    return g_hook;
}

inline std::atomic_flag& stall_hook_running() {
    static std::atomic_flag g_running = ATOMIC_FLAG_INIT;
    return g_running;
}

inline void register_stall_hook(std::function<void()> fn) {
    stall_hook_fn() = std::move(fn);
}

inline void run_stall_hook() {
    auto& hook = stall_hook_fn();
    if (!hook || stall_hook_running().test_and_set()) return;
    try {
        hook();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "architec: stall save failed: %s\n", e.what());
    } catch (...) {
        std::fprintf(stderr, "architec: stall save failed (unknown exception)\n");
    }
    std::fflush(stderr);
}

}  // namespace archi_own::watchdog_b70
