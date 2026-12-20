// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/ds4/memory/ds4_fast_loader.hpp - Phase XT-8B-3:
// Win32 `FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN` unbuffered reader + 4 KiB-aligned
// double-buffered pinned host USM H2D streaming loader for DS4 `dense.bin` (6.61 GiB) and DSpark (3.97 GiB).
//
// Design goals:
//   * 0 B Windows Standby / System File Cache pollution (~10.5 GiB physical RAM freed for L2 Direct Pinned USM).
//   * Overlaps NVMe ReadFile (Buffer A) with asynchronous SYCL H2D DMA `q.memcpy` (Buffer B).
//   * Handles arbitrary unaligned offsets and non-sector tail sizes with automatic fallback to buffered Win32 I/O
//     so output is strictly 100% byte-identical (SHA-256 exact) on every filesystem.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#endif

#if defined(SYCL_LANGUAGE_VERSION)
#  include <sycl/sycl.hpp>
#endif

namespace archi_own::ds4_io {

class Ds4FastFileReader {
public:
    static constexpr uint64_t kSectorBytes = 4096ull;
    static constexpr size_t kDefaultChunkBytes = 16ull << 20;  // 16 MiB per buffer (2 x 16 MiB double-buffer)

    Ds4FastFileReader() = default;
    ~Ds4FastFileReader() { close(); }
    Ds4FastFileReader(const Ds4FastFileReader&) = delete;
    Ds4FastFileReader& operator=(const Ds4FastFileReader&) = delete;

    bool open(const std::string& path, bool prefer_no_buffering, std::string& err,
              size_t chunk_bytes = kDefaultChunkBytes) {
        close();
        path_ = path;
        chunk_bytes_ = (std::max<size_t>)(kSectorBytes, ((chunk_bytes + kSectorBytes - 1u) / kSectorBytes) * kSectorBytes);
#if defined(_WIN32)
        const int wlen = ::MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        if (wlen <= 0) {
            err = "Ds4FastFileReader: UTF-8 path conversion failed: " + path;
            return false;
        }
        std::wstring wp((size_t) wlen, L'\0');
        ::MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wp.data(), wlen);
        if (!wp.empty() && wp.back() == L'\0') wp.pop_back();

        if (prefer_no_buffering) {
            h_direct_ = ::CreateFileW(
                wp.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                nullptr, OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
            if (h_direct_ != INVALID_HANDLE_VALUE) {
                direct_active_ = true;
            }
        }
        // Always open a fallback handle for unaligned tail edge cases or non-NO_BUFFERING filesystems.
        h_buffered_ = ::CreateFileW(
            wp.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr, OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h_direct_ == INVALID_HANDLE_VALUE && h_buffered_ == INVALID_HANDLE_VALUE) {
            err = "Ds4FastFileReader: CreateFileW failed for " + path + " (win32=" + std::to_string(::GetLastError()) + ")";
            return false;
        }
        LARGE_INTEGER sz{};
        HANDLE hq = (h_direct_ != INVALID_HANDLE_VALUE) ? h_direct_ : h_buffered_;
        if (!::GetFileSizeEx(hq, &sz)) {
            close();
            err = "Ds4FastFileReader: GetFileSizeEx failed for " + path;
            return false;
        }
        file_size_ = (uint64_t) sz.QuadPart;

        // Allocate 4 KiB-aligned staging buffer for read_exact_range().
        aligned_buf_ = static_cast<uint8_t*>(::VirtualAlloc(nullptr, chunk_bytes_ + kSectorBytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
        if (!aligned_buf_) {
            close();
            err = "Ds4FastFileReader: VirtualAlloc failed";
            return false;
        }
        aligned_buf_cap_ = chunk_bytes_ + kSectorBytes;
        return true;
#else
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) {
            err = "Ds4FastFileReader: failed to open " + path;
            return false;
        }
        file_size_ = (uint64_t) f.tellg();
        direct_active_ = false;
        return true;
#endif
    }

    void close() noexcept {
#if defined(_WIN32)
        if (aligned_buf_) {
            ::VirtualFree(aligned_buf_, 0, MEM_RELEASE);
            aligned_buf_ = nullptr;
            aligned_buf_cap_ = 0u;
        }
        if (h_direct_ != INVALID_HANDLE_VALUE) {
            ::CloseHandle(h_direct_);
            h_direct_ = INVALID_HANDLE_VALUE;
        }
        if (h_buffered_ != INVALID_HANDLE_VALUE) {
            ::CloseHandle(h_buffered_);
            h_buffered_ = INVALID_HANDLE_VALUE;
        }
#endif
        direct_active_ = false;
        file_size_ = 0ull;
    }

    bool is_open() const noexcept {
#if defined(_WIN32)
        return (h_direct_ != INVALID_HANDLE_VALUE) || (h_buffered_ != INVALID_HANDLE_VALUE);
#else
        return !path_.empty();
#endif
    }

    bool direct_active() const noexcept { return direct_active_; }
    uint64_t file_size() const noexcept { return file_size_; }

    /// Read exact byte range `[offset, offset + nbytes)` into arbitrary host pointer `dst` (handles unaligned
    /// offsets and non-sector-multiple tails cleanly with 0 B OS page-cache pollution when `direct_active()` is true).
    bool read_exact_range(uint64_t offset, uint64_t nbytes, uint8_t* dst, std::string& err) {
        if (nbytes == 0ull) return true;
        if (offset + nbytes > file_size_) {
            err = "Ds4FastFileReader: read out of bounds (off=" + std::to_string(offset) +
                  ", len=" + std::to_string(nbytes) + ", size=" + std::to_string(file_size_) + ")";
            return false;
        }
#if defined(_WIN32)
        if (direct_active_ && h_direct_ != INVALID_HANDLE_VALUE && aligned_buf_ != nullptr) {
            uint64_t cur_off = offset;
            uint64_t rem = nbytes;
            uint8_t* out = dst;
            bool ok_direct = true;
            while (rem > 0ull) {
                const uint64_t aligned_off = cur_off & ~(kSectorBytes - 1ull);
                const uint64_t head_skip = cur_off - aligned_off;
                const uint64_t max_payload = (aligned_buf_cap_ > kSectorBytes) ? (aligned_buf_cap_ - kSectorBytes) : kSectorBytes;
                const uint64_t take = (std::min)(rem, max_payload);
                const uint64_t req_raw = head_skip + take;
                const uint64_t aligned_req = ((req_raw + kSectorBytes - 1ull) / kSectorBytes) * kSectorBytes;

                LARGE_INTEGER li{};
                li.QuadPart = (LONGLONG) aligned_off;
                if (!::SetFilePointerEx(h_direct_, li, nullptr, FILE_BEGIN)) {
                    ok_direct = false;
                    break;
                }
                uint64_t got_total = 0ull;
                const uint64_t expected_min = head_skip + take;
                while (got_total < expected_min) {
                    const DWORD to_read = (DWORD) (std::min<uint64_t>)(aligned_req - got_total, 0x40000000ull);
                    DWORD got = 0;
                    if (!::ReadFile(h_direct_, aligned_buf_ + got_total, to_read, &got, nullptr) || got == 0) {
                        ok_direct = false;
                        break;
                    }
                    got_total += (uint64_t) got;
                }
                if (!ok_direct) break;
                std::memcpy(out, aligned_buf_ + head_skip, (size_t) take);
                out += take;
                cur_off += take;
                rem -= take;
            }
            if (ok_direct) return true;
        }
        // Fallback: buffered Win32 handle (guarantees 100% byte-exact read on all filesystems / edge sizes).
        if (h_buffered_ != INVALID_HANDLE_VALUE) {
            LARGE_INTEGER li{};
            li.QuadPart = (LONGLONG) offset;
            if (!::SetFilePointerEx(h_buffered_, li, nullptr, FILE_BEGIN)) {
                err = "Ds4FastFileReader: SetFilePointerEx fallback failed";
                return false;
            }
            uint64_t rem = nbytes;
            uint8_t* out = dst;
            while (rem > 0ull) {
                const DWORD to_read = (DWORD) (std::min<uint64_t>)(rem, 0x40000000ull);
                DWORD got = 0;
                if (!::ReadFile(h_buffered_, out, to_read, &got, nullptr) || got == 0) {
                    err = "Ds4FastFileReader: ReadFile fallback failed (win32=" + std::to_string(::GetLastError()) + ")";
                    return false;
                }
                out += got;
                rem -= (uint64_t) got;
            }
            return true;
        }
        err = "Ds4FastFileReader: no valid Win32 handle";
        return false;
#else
        std::ifstream f(path_, std::ios::binary);
        if (!f) { err = "Ds4FastFileReader: reopen failed"; return false; }
        f.seekg((std::streamoff) offset, std::ios::beg);
        if (!f.read(reinterpret_cast<char*>(dst), (std::streamsize) nbytes)) {
            err = "Ds4FastFileReader: short read";
            return false;
        }
        return true;
#endif
    }

#if defined(SYCL_LANGUAGE_VERSION)
    /// Double-buffered pinned host USM pool that overlaps NVMe NO_BUFFERING reads with async SYCL H2D copies.
    struct DoubleBufH2D {
        sycl::queue* q = nullptr;
        uint8_t* bufs[2] = {nullptr, nullptr};
        sycl::event evs[2]{};
        bool ev_valid[2] = {false, false};
        size_t cap = 0u;
        size_t payload_cap = 0u;
        int cur = 0;

        bool alloc(sycl::queue* queue, size_t chunk_bytes = kDefaultChunkBytes) {
            free();
            q = queue;
            const size_t aligned_chunk = ((chunk_bytes + kSectorBytes - 1u) / kSectorBytes) * kSectorBytes;
            cap = aligned_chunk + kSectorBytes;  // extra 4 KiB headroom for unaligned offset head_skip
            payload_cap = aligned_chunk;
            for (int i = 0; i < 2; ++i) {
                try {
                    bufs[i] = static_cast<uint8_t*>(sycl::aligned_alloc_host(kSectorBytes, cap, *q));
                } catch (...) {
                    bufs[i] = nullptr;
                }
                if (!bufs[i]) {
                    free();
                    return false;
                }
            }
            cur = 0;
            return true;
        }

        void flush() {
            for (int i = 0; i < 2; ++i) {
                if (ev_valid[i]) {
                    evs[i].wait();
                    ev_valid[i] = false;
                }
            }
        }

        void free() noexcept {
            flush();
            if (q) {
                for (int i = 0; i < 2; ++i) {
                    if (bufs[i]) {
                        try { sycl::free(bufs[i], *q); } catch (...) {}
                        bufs[i] = nullptr;
                    }
                }
            }
            q = nullptr;
            cap = 0u;
            payload_cap = 0u;
        }

        ~DoubleBufH2D() { free(); }
    };

    /// Stream `[offset, offset + nbytes)` from NVMe directly into GPU `dev_dst` using pinned double-buffering.
    /// Does NOT force a trailing wait so consecutive tensors pipeline seamlessly; call `db.flush()` when done.
    bool stream_range_to_device(DoubleBufH2D& db, uint64_t offset, uint64_t nbytes, uint8_t* dev_dst,
                                std::string& err) {
        if (nbytes == 0ull) return true;
        if (offset + nbytes > file_size_) {
            err = "Ds4FastFileReader: stream out of bounds";
            return false;
        }
        uint64_t cur_off = offset;
        uint64_t rem = nbytes;
        uint8_t* dst = dev_dst;
        while (rem > 0ull) {
            const int b = db.cur;
            if (db.ev_valid[b]) {
                db.evs[b].wait();
                db.ev_valid[b] = false;
            }
            const uint64_t aligned_off = cur_off & ~(kSectorBytes - 1ull);
            const uint64_t head_skip = cur_off - aligned_off;
            const uint64_t take = (std::min<uint64_t>)(rem, db.payload_cap);

            bool read_done = false;
#if defined(_WIN32)
            if (direct_active_ && h_direct_ != INVALID_HANDLE_VALUE) {
                const uint64_t req_raw = head_skip + take;
                const uint64_t aligned_req = ((req_raw + kSectorBytes - 1ull) / kSectorBytes) * kSectorBytes;
                LARGE_INTEGER li{};
                li.QuadPart = (LONGLONG) aligned_off;
                if (::SetFilePointerEx(h_direct_, li, nullptr, FILE_BEGIN)) {
                    uint64_t got_total = 0ull;
                    bool ok_r = true;
                    while (got_total < req_raw) {
                        const DWORD to_read = (DWORD) (std::min<uint64_t>)(aligned_req - got_total, 0x40000000ull);
                        DWORD got = 0;
                        if (!::ReadFile(h_direct_, db.bufs[b] + got_total, to_read, &got, nullptr) || got == 0) {
                            ok_r = false;
                            break;
                        }
                        got_total += (uint64_t) got;
                    }
                    if (ok_r) {
                        db.evs[b] = db.q->memcpy(dst, db.bufs[b] + head_skip, (size_t) take);
                        db.ev_valid[b] = true;
                        read_done = true;
                    }
                }
            }
#endif
            if (!read_done) {
                if (!read_exact_range(cur_off, take, db.bufs[b], err)) return false;
                db.evs[b] = db.q->memcpy(dst, db.bufs[b], (size_t) take);
                db.ev_valid[b] = true;
            }
            db.cur = 1 - b;
            dst += take;
            cur_off += take;
            rem -= take;
        }
        return true;
    }
#endif

private:
    std::string path_;
    size_t chunk_bytes_ = kDefaultChunkBytes;
    uint64_t file_size_ = 0ull;
    bool direct_active_ = false;
#if defined(_WIN32)
    HANDLE h_direct_ = INVALID_HANDLE_VALUE;
    HANDLE h_buffered_ = INVALID_HANDLE_VALUE;
    uint8_t* aligned_buf_ = nullptr;
    size_t aligned_buf_cap_ = 0u;
#endif
};

}  // namespace archi_own::ds4_io
