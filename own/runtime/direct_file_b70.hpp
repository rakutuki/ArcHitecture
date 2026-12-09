// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/direct_file_b70.hpp - ArcHitecture M7-4 (B1): unbuffered asynchronous file reads, header-only.
//
// Windows: FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED reads completed through an I/O completion port, issued by a
// small pool of threads (`submit` only queues).  POSIX: O_DIRECT preads on a pool of threads (thread count = queue
// depth).  Contract of every read: offset, length and buffer address are multiples of 4096; reads past the end of
// the file return the bytes that exist.  The engine's strata::platform::DirectFile holds one of these and forwards.
//
//  * `Comp` is the completion record type {uint64_t tag; uint32_t bytes; bool ok;} (an aggregate); the engine passes
//    its own public type so no conversion copies are made.
//  * The POSIX pool threads call `pin_thread_fn` (if set) first thing: the engine hands in its CPU-pinning function by
//    value, so this header includes nothing of the engine.
//  * Windows handles live in WinHandle, which normalizes CreateFileW's INVALID_HANDLE_VALUE failure to nullptr.
#pragma once

#include <algorithm>
#include "runtime/env_b70.hpp"
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#pragma push_macro("WIN32_LEAN_AND_MEAN")
#pragma push_macro("NOMINMAX")
#pragma push_macro("near")
#pragma push_macro("far")
#pragma push_macro("ERROR")
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#pragma pop_macro("ERROR")
#pragma pop_macro("far")
#pragma pop_macro("near")
#pragma pop_macro("NOMINMAX")
#pragma pop_macro("WIN32_LEAN_AND_MEAN")
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace archi_own::direct_file_b70 {

/// Monotonic time in microseconds, for latency accounting.
inline double now_us() {
    using namespace std::chrono;
    return (double) duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count() / 1000.0;
}

/// The number of issuing threads: ARCHI_IO_THREADS, else `dflt`, clamped to 1..64.
inline int io_threads(int dflt) {
    const char* v = archi::env::get("ARCHI_IO_THREADS");
    const int n = v ? std::atoi(v) : dflt;
    return std::clamp(n, 1, 64);
}

#if !defined(_WIN32)
/// POSIX default: four a hardware thread, 16 to 64 (each thread does one blocking pread, so the thread count is the
/// queue depth, and a read costs the kernel ~12 us of CPU).
inline int io_threads_linux() { return io_threads(std::clamp(4 * (int) std::thread::hardware_concurrency(), 16, 64)); }
#endif

/// A queued read: `submit` only queues it; the pool's threads issue it.
struct PendingRead {
    uint64_t offset;
    void* buffer;
    uint32_t length;
    uint64_t tag;
};

#if defined(_WIN32)
/// Owns a Win32 HANDLE.  A failed CreateFileW (INVALID_HANDLE_VALUE) is stored as nullptr, so "no handle" has one
/// spelling for files and completion ports alike.
class WinHandle {
public:
    WinHandle() = default;
    explicit WinHandle(HANDLE h) : h_(h == INVALID_HANDLE_VALUE ? nullptr : h) {}
    WinHandle(const WinHandle&) = delete;
    WinHandle& operator=(const WinHandle&) = delete;
    WinHandle(WinHandle&& o) noexcept : h_(o.h_) { o.h_ = nullptr; }
    WinHandle& operator=(WinHandle&& o) noexcept {
        if (this != &o) { reset(o.h_); o.h_ = nullptr; }
        return *this;
    }
    ~WinHandle() { reset(); }
    void reset(HANDLE h = nullptr) {
        if (h_ != nullptr) CloseHandle(h_);
        h_ = h == INVALID_HANDLE_VALUE ? nullptr : h;
    }
    HANDLE get() const { return h_; }
    explicit operator bool() const { return h_ != nullptr; }

private:
    HANDLE h_ = nullptr;
};
#endif

template <class Comp>
class DirectFileCoreT {
public:
    using PinFn = void (*)();
    static constexpr uint32_t alignment() { return 4096; }
    static constexpr uint64_t kWakeTag = ~0ull;

    explicit DirectFileCoreT(PinFn pin_thread_fn = nullptr) : pin_(pin_thread_fn) {}
    DirectFileCoreT(const DirectFileCoreT&) = delete;
    DirectFileCoreT& operator=(const DirectFileCoreT&) = delete;
    ~DirectFileCoreT() {
        close();
#if defined(_WIN32)
        for (Req* r : all_reqs_) delete r;
#endif
    }

    static void* alloc_aligned(size_t bytes) {
#if defined(_WIN32)
        return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
        void* p = nullptr;
        return posix_memalign(&p, alignment(), bytes) == 0 ? p : nullptr;
#endif
    }

    static void free_aligned(void* p) {
        if (p == nullptr) return;
#if defined(_WIN32)
        VirtualFree(p, 0, MEM_RELEASE);
#else
        std::free(p);
#endif
    }

    uint64_t size() const { return size_; }

    bool submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err) {
#if defined(_WIN32)
        if (!is_open()) { err = "DirectFile: not open"; return false; }
#endif
        if (offset % alignment() || length % alignment() || ((uintptr_t) buffer) % alignment() || length == 0) {
            err = "DirectFile: unaligned request";
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            queue_.push_back(PendingRead{offset, buffer, length, tag});
        }
        cv_work_.notify_one();
        return true;
    }

#if defined(_WIN32)
    // -------------------------------------------------------------------------------------------- Windows
    bool is_open() const { return static_cast<bool>(file_); }

    bool open(const std::string& path, std::string& err) {
        close();
        const int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        std::wstring wpath((size_t) (wlen > 0 ? wlen : 1), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen);
        // NO_BUFFERING: the cache manager never holds these pages, so the table cannot grow into RAM.
        // RANDOM_ACCESS: no read-ahead. OVERLAPPED: many reads in flight, completed through the port below.
        file_ = WinHandle(CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                      FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr));
        if (!file_) {
            err = "DirectFile: cannot open " + path + " (error " + std::to_string(GetLastError()) + ")";
            return false;
        }
        LARGE_INTEGER sz;
        if (!GetFileSizeEx(file_.get(), &sz)) {
            err = "DirectFile: cannot size " + path;
            close();
            return false;
        }
        size_ = (uint64_t) sz.QuadPart;
        port_ = WinHandle(CreateIoCompletionPort(file_.get(), nullptr, 0, 1));
        if (!port_) {
            err = "DirectFile: CreateIoCompletionPort failed (error " + std::to_string(GetLastError()) + ")";
            close();
            return false;
        }
        // Completions of reads that finish synchronously are still queued to the port, so every issued read
        // produces exactly one packet; `wait` is the only completion path.
        const int n = io_threads(4);
        for (int i = 0; i < n; ++i) pool_.emplace_back([this] { worker(); });
        return true;
    }

    void close() {
        stop_pool();
        port_.reset();
        file_.reset();
        size_ = 0;
        immediate_.clear();
        queue_.clear();
    }

    int wait(Comp* out, int max, int timeout_ms) {
        int n = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            while (n < max && !immediate_.empty()) {
                out[n++] = immediate_.front();
                immediate_.pop_front();
            }
        }
        if (n == max || !is_open()) return n;
        OVERLAPPED_ENTRY entries[64];
        const ULONG want = (ULONG) (max - n < 64 ? max - n : 64);
        ULONG got = 0;
        const DWORD t = timeout_ms < 0 ? INFINITE : (DWORD) timeout_ms;
        if (!GetQueuedCompletionStatusEx(port_.get(), entries, want, &got, n > 0 ? 0 : t, FALSE)) return n;
        std::lock_guard<std::mutex> lk(mu_);
        for (ULONG i = 0; i < got; ++i) {
            if (entries[i].lpOverlapped == nullptr) {   // a wake() packet (or an immediate completion's nudge)
                while (n < max && !immediate_.empty()) {
                    out[n++] = immediate_.front();
                    immediate_.pop_front();
                }
                if (n < max) out[n++] = Comp{kWakeTag, 0, true};
                continue;
            }
            Req* r = (Req*) entries[i].lpOverlapped;
            const uint32_t status = (uint32_t) r->ov.Internal;   // an NTSTATUS
            Comp c{};
            c.tag = r->tag;
            c.bytes = entries[i].dwNumberOfBytesTransferred;
            // STATUS_END_OF_FILE (0xC0000011) is a legal short read at the table's last page.
            c.ok = status == 0 || status == 0xC0000011u;
            out[n++] = c;
            free_reqs_.push_back(r);
        }
        return n;
    }

    void wake() {
        if (port_) PostQueuedCompletionStatus(port_.get(), 0, 0, nullptr);
    }

private:
    /// One in-flight request. The OVERLAPPED must be the first member so a completion packet's OVERLAPPED*
    /// converts back to the request.
    struct Req {
        OVERLAPPED ov;
        uint64_t tag;
    };

    Req* take() {   // mu_ held
        if (free_reqs_.empty()) {
            Req* r = new Req();
            all_reqs_.push_back(r);
            return r;
        }
        Req* r = free_reqs_.front();
        free_reqs_.pop_front();
        return r;
    }

    void issue(const PendingRead& p) {
        Req* r;
        {
            std::lock_guard<std::mutex> lk(mu_);
            r = take();
        }
        std::memset(&r->ov, 0, sizeof r->ov);
        r->ov.Offset = (DWORD) (p.offset & 0xFFFFFFFFull);
        r->ov.OffsetHigh = (DWORD) (p.offset >> 32);
        r->tag = p.tag;
        if (!ReadFile(file_.get(), p.buffer, p.length, nullptr, &r->ov)) {
            const DWORD e = GetLastError();
            if (e != ERROR_IO_PENDING) {
                std::lock_guard<std::mutex> lk(mu_);
                free_reqs_.push_back(r);
                // at or past end of file: a zero-byte completion; anything else: a failed one
                immediate_.push_back(Comp{p.tag, 0, e == ERROR_HANDLE_EOF});
                PostQueuedCompletionStatus(port_.get(), 0, 0, nullptr);   // wake a waiter to collect it
            }
        }
    }

    void worker() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_work_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (stop_ && queue_.empty()) return;
            const PendingRead p = queue_.front();
            queue_.pop_front();
            lk.unlock();
            issue(p);
            lk.lock();
        }
    }

    WinHandle file_;
    WinHandle port_;
    std::deque<Req*> free_reqs_;
    std::vector<Req*> all_reqs_;
    std::deque<Comp> immediate_;   // requests that completed without a port packet (EOF) or failed
#else
    // -------------------------------------------------------------------------------------------- POSIX
    bool is_open() const { return fd_ >= 0; }

    bool open(const std::string& path, std::string& err) {
        close();
        fd_ = ::open(path.c_str(), O_RDONLY | O_DIRECT);
        if (fd_ < 0) { err = "DirectFile: cannot open " + path; return false; }
        struct stat st;
        if (fstat(fd_, &st) != 0) { err = "DirectFile: cannot size " + path; close(); return false; }
        size_ = (uint64_t) st.st_size;
        const int n = io_threads_linux();
        const PinFn pin = pin_;   // by value: the thread must not read the member of a core that may be closed
        for (int i = 0; i < n; ++i)
            pool_.emplace_back([this, pin] {
                if (pin != nullptr) pin();
                worker();
            });
        return true;
    }

    void close() {
        stop_pool();
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
        size_ = 0;
        done_.clear();
        queue_.clear();
    }

    void wake() {
        std::lock_guard<std::mutex> lk(mu_);
        done_.push_back(Comp{kWakeTag, 0, true});
        cv_done_.notify_all();
    }

    int wait(Comp* out, int max, int timeout_ms) {
        std::unique_lock<std::mutex> lk(mu_);
        if (done_.empty() && timeout_ms != 0) {
            auto ready = [&] { return !done_.empty(); };
            if (timeout_ms < 0) cv_done_.wait(lk, ready);
            else cv_done_.wait_for(lk, std::chrono::milliseconds(timeout_ms), ready);
        }
        int n = 0;
        while (n < max && !done_.empty()) {
            out[n++] = done_.front();
            done_.pop_front();
        }
        return n;
    }

private:
    void worker() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_work_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (stop_ && queue_.empty()) return;
            const PendingRead p = queue_.front();
            queue_.pop_front();
            lk.unlock();
            const ssize_t got = pread(fd_, p.buffer, p.length, (off_t) p.offset);
            lk.lock();
            done_.push_back(Comp{p.tag, got < 0 ? 0u : (uint32_t) got, got >= 0});
            cv_done_.notify_all();
        }
    }

    int fd_ = -1;
    std::deque<Comp> done_;
#endif

    void stop_pool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_work_.notify_all();
        for (std::thread& t : pool_) t.join();
        pool_.clear();
        stop_ = false;
    }

    [[maybe_unused]] PinFn pin_ = nullptr;   // POSIX pool threads only
    uint64_t size_ = 0;
    std::mutex mu_;   // everything below, and the queues above
    std::condition_variable cv_work_, cv_done_;
    std::deque<PendingRead> queue_;   // submitted, not yet issued
    bool stop_ = false;
    std::vector<std::thread> pool_;
};

}  // namespace archi_own::direct_file_b70
