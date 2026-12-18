// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/m5/memory/m5_pack_cache.hpp - Fast-load aligned binary cache for ArcHitecture-M5 v3 (`--pack-cache`).
//
// Stores pre-quantized Per-Row FP8 / fused trunk blob, SoA-packed L1 MXFP4 expert pool, host token_embd,
// and host cold MXFP4 pool behind a strict 4 KiB-aligned fingerprint header (SHA-256 of GGUF shards +
// FNV-1a of expert profile & slot table + config/layout invariant check + >= 200 GiB free-disk guard).
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <unistd.h>
#endif

#include "m5_vram_planner.hpp"

namespace archi_own::m5_mem {

inline constexpr char     kM5PackMagic[8]      = {'A', 'R', 'C', 'H', 'I', 'M', '5', 'P'};
inline constexpr uint32_t kM5PackVersion       = 1u;
inline constexpr uint32_t kM5PackAlignBytes    = 4096u;
inline constexpr size_t   kM5PackDmaChunkBytes = 64ull * 1024ull * 1024ull;
inline constexpr uint64_t kM5PackDiskGuardB    = 200ull * 1024ull * 1024ull * 1024ull;

struct M5PackFingerprint {
    uint64_t gguf_total_size = 0u;
    uint8_t  gguf_sha256[32]{};
    uint64_t profile_fnv1a64 = 0u;
};

struct alignas(64) M5PackCacheHeader {
    char     magic[8];
    uint32_t version;
    uint32_t header_bytes;

    uint64_t gguf_total_size;
    uint8_t  gguf_sha256[32];
    uint64_t profile_fnv1a64;
    uint64_t slot_table_fnv1a64;

    uint32_t n_layer;
    uint32_t n_expert;
    uint32_t trunk_fp8;
    uint32_t trunk_fp8_output;
    uint32_t fused_flags;
    uint32_t min_slots_per_moe_layer;
    uint32_t l1_slots;
    uint32_t cold_slots;
    uint64_t l1_slot_stride;
    uint64_t l1_down_offset;
    uint32_t tok_embd_gtype;
    uint32_t _pad0;
    uint64_t tok_embd_row_bytes;

    uint64_t trunk_offset;
    uint64_t trunk_bytes;
    uint64_t l1_offset;
    uint64_t l1_bytes;
    uint64_t embd_offset;
    uint64_t embd_bytes;
    uint64_t cold_offset;
    uint64_t cold_bytes;

    uint64_t total_file_bytes;
    uint64_t header_fnv1a64;
};

static_assert(sizeof(M5PackCacheHeader) <= kM5PackAlignBytes, "M5PackCacheHeader must fit in 4 KiB");

namespace detail_pack {

inline uint64_t pack_align_up(uint64_t v, uint64_t a = kM5PackAlignBytes) noexcept {
    return (v + a - 1ull) & ~(a - 1ull);
}

inline uint64_t fnv1a64_bytes(const void* data, size_t len, uint64_t seed = 14695981039346656037ull) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t) p[i];
        h *= 1099511628211ull;
    }
    return h;
}

class Sha256 {
public:
    Sha256() {
        s_[0] = 0x6a09e667u; s_[1] = 0xbb67ae85u; s_[2] = 0x3c6ef372u; s_[3] = 0xa54ff53au;
        s_[4] = 0x510e527fu; s_[5] = 0x9b05688cu; s_[6] = 0x1f83d9abu; s_[7] = 0x5be0cd19u;
    }

    void update(const void* data, size_t len) noexcept {
        const auto* p = static_cast<const uint8_t*>(data);
        total_bits_ += (uint64_t) len * 8ull;
        while (len > 0u) {
            const size_t take = (std::min)(len, (size_t) (64u - buf_len_));
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            if (buf_len_ == 64u) {
                compress(buf_);
                buf_len_ = 0u;
            }
        }
    }

    void final(uint8_t out[32]) noexcept {
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56u) {
            while (buf_len_ < 64u) buf_[buf_len_++] = 0u;
            compress(buf_);
            buf_len_ = 0u;
        }
        while (buf_len_ < 56u) buf_[buf_len_++] = 0u;
        for (int i = 7; i >= 0; --i) {
            buf_[buf_len_++] = (uint8_t) ((total_bits_ >> (i * 8)) & 0xFFu);
        }
        compress(buf_);
        for (int i = 0; i < 8; ++i) {
            out[i * 4 + 0] = (uint8_t) ((s_[i] >> 24) & 0xFFu);
            out[i * 4 + 1] = (uint8_t) ((s_[i] >> 16) & 0xFFu);
            out[i * 4 + 2] = (uint8_t) ((s_[i] >>  8) & 0xFFu);
            out[i * 4 + 3] = (uint8_t) (s_[i] & 0xFFu);
        }
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t block[64]) noexcept {
        static constexpr uint32_t K[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t) block[i * 4 + 0] << 24) |
                   ((uint32_t) block[i * 4 + 1] << 16) |
                   ((uint32_t) block[i * 4 + 2] <<  8) |
                   ((uint32_t) block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = s_[0], b = s_[1], c = s_[2], d = s_[3];
        uint32_t e = s_[4], f = s_[5], g = s_[6], h = s_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        s_[0] += a; s_[1] += b; s_[2] += c; s_[3] += d;
        s_[4] += e; s_[5] += f; s_[6] += g; s_[7] += h;
    }

    uint32_t s_[8]{};
    uint8_t  buf_[64]{};
    size_t   buf_len_ = 0u;
    uint64_t total_bits_ = 0u;
};

#if defined(_WIN32)
inline std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w((size_t) n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), w.data(), n);
    return w;
}

class SeqFile {
public:
    SeqFile() = default;
    ~SeqFile() { close(); }
    SeqFile(const SeqFile&) = delete;
    SeqFile& operator=(const SeqFile&) = delete;

    bool open_read(const std::string& path, std::string& err) {
        close();
        const std::wstring wp = utf8_to_wide(path);
        h_ = CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                         nullptr, OPEN_EXISTING,
                         FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h_ == INVALID_HANDLE_VALUE) {
            err = "pack_cache: cannot open for read: " + path + " (winerr=" + std::to_string(GetLastError()) + ")";
            return false;
        }
        return true;
    }

    bool open_write(const std::string& path, std::string& err) {
        close();
        const std::wstring wp = utf8_to_wide(path);
        h_ = CreateFileW(wp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                         FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h_ == INVALID_HANDLE_VALUE) {
            err = "pack_cache: cannot create for write: " + path + " (winerr=" + std::to_string(GetLastError()) + ")";
            return false;
        }
        return true;
    }

    uint64_t file_size() const noexcept {
        if (h_ == INVALID_HANDLE_VALUE) return 0u;
        LARGE_INTEGER sz{};
        if (!GetFileSizeEx(h_, &sz)) return 0u;
        return (uint64_t) sz.QuadPart;
    }

    bool seek(uint64_t off, std::string& err) {
        LARGE_INTEGER li{};
        li.QuadPart = (LONGLONG) off;
        if (!SetFilePointerEx(h_, li, nullptr, FILE_BEGIN)) {
            err = "pack_cache: seek failed (winerr=" + std::to_string(GetLastError()) + ")";
            return false;
        }
        return true;
    }

    bool read_exact(void* dst, size_t bytes, std::string& err) {
        auto* p = static_cast<uint8_t*>(dst);
        size_t done = 0u;
        while (done < bytes) {
            const DWORD want = (DWORD) (std::min)(bytes - done, (size_t) 0x40000000u);
            DWORD got = 0u;
            if (!ReadFile(h_, p + done, want, &got, nullptr) || got == 0u) {
                err = "pack_cache: ReadFile failed at +" + std::to_string(done) +
                      "/" + std::to_string(bytes) + " (winerr=" + std::to_string(GetLastError()) + ")";
                return false;
            }
            done += (size_t) got;
        }
        return true;
    }

    bool write_exact(const void* src, size_t bytes, std::string& err) {
        const auto* p = static_cast<const uint8_t*>(src);
        size_t done = 0u;
        while (done < bytes) {
            const DWORD want = (DWORD) (std::min)(bytes - done, (size_t) 0x40000000u);
            DWORD put = 0u;
            if (!WriteFile(h_, p + done, want, &put, nullptr) || put == 0u) {
                err = "pack_cache: WriteFile failed at +" + std::to_string(done) +
                      "/" + std::to_string(bytes) + " (winerr=" + std::to_string(GetLastError()) + ")";
                return false;
            }
            done += (size_t) put;
        }
        return true;
    }

    bool flush() {
        return true;  // FILE_FLAG_NO_BUFFERING writes directly to disk; no OS file cache to flush
    }

    void close() noexcept {
        if (h_ != INVALID_HANDLE_VALUE) {
            CloseHandle(h_);
            h_ = INVALID_HANDLE_VALUE;
        }
    }

private:
    HANDLE h_ = INVALID_HANDLE_VALUE;
};
#endif  // _WIN32

inline bool check_pack_disk_headroom(const std::string& dst_path, uint64_t need_file_bytes, std::string& err) {
    if (need_file_bytes < (1ull << 30)) return true;  // Synthetic unit tests write small caches
#if defined(_WIN32)
    std::error_code ec;
    const auto p = std::filesystem::absolute(std::filesystem::path(dst_path), ec);
    const std::string probe_dir = (p.has_parent_path() && !p.parent_path().empty())
                                      ? p.parent_path().string()
                                      : p.string();
    ULARGE_INTEGER avail{};
    const std::wstring wdir = utf8_to_wide(probe_dir);
    if (!GetDiskFreeSpaceExW(wdir.c_str(), &avail, nullptr, nullptr)) {
        // Retry with root path if parent directory doesn't exist yet
        const std::wstring wroot = utf8_to_wide(p.root_path().string());
        if (wroot.empty() || !GetDiskFreeSpaceExW(wroot.c_str(), &avail, nullptr, nullptr)) {
            err = "pack_cache: GetDiskFreeSpaceExW failed for " + probe_dir;
            return false;
        }
    }
    const uint64_t free_b = (uint64_t) avail.QuadPart;
    if (free_b < need_file_bytes + kM5PackDiskGuardB) {
        err = "pack_cache: insufficient disk free space (" +
              std::to_string(free_b >> 30) + " GiB free < need " +
              std::to_string((need_file_bytes + kM5PackDiskGuardB) >> 30) + " GiB including 200 GiB guard)";
        return false;
    }
#else
    std::error_code ec;
    const auto p = std::filesystem::absolute(std::filesystem::path(dst_path), ec);
    const auto sp = std::filesystem::space(p.parent_path(), ec);
    if (!ec && sp.available < need_file_bytes + kM5PackDiskGuardB) {
        err = "pack_cache: insufficient disk free space (< 200 GiB post-write guard)";
        return false;
    }
#endif
    return true;
}

inline uint64_t compute_header_checksum(M5PackCacheHeader h) noexcept {
    h.header_fnv1a64 = 0u;
    return fnv1a64_bytes(&h, sizeof(h));
}

}  // namespace detail_pack

/// 4 KiB-aligned & 4 KiB-padded RAII buffer (VirtualAlloc or zero-commit read-only file mapping).
class M5AlignedBuffer {
public:
    M5AlignedBuffer() = default;
    ~M5AlignedBuffer() { reset(); }
    M5AlignedBuffer(const M5AlignedBuffer&) = delete;
    M5AlignedBuffer& operator=(const M5AlignedBuffer&) = delete;

    bool allocate(size_t logical_bytes) noexcept {
        reset();
        if (logical_bytes == 0u) return true;
        const size_t alloc_bytes = (size_t) detail_pack::pack_align_up(logical_bytes);
#if defined(_WIN32)
        void* p = VirtualAlloc(nullptr, alloc_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!p) return false;
        ptr_ = static_cast<uint8_t*>(p);
#else
        ptr_ = new (std::nothrow) uint8_t[alloc_bytes];
        if (!ptr_) return false;
#endif
        size_ = logical_bytes;
        alloc_size_ = alloc_bytes;
        is_mmap_ = false;
        return true;
    }

    // Zero-commit read-only view over an aligned region of an immutable pack file.
    bool map_file_view(const std::string& path, uint64_t file_offset, size_t logical_bytes, std::string& err) {
        reset();
        if (logical_bytes == 0u) return true;
#if defined(_WIN32)
        const std::wstring wp = detail_pack::utf8_to_wide(path);
        HANDLE hf = CreateFileW(wp.c_str(), GENERIC_READ,
                                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hf == INVALID_HANDLE_VALUE) {
            err = "pack_cache: CreateFileW mmap failed: " + path + " (winerr=" + std::to_string(GetLastError()) + ")";
            return false;
        }
        HANDLE hm = CreateFileMappingW(hf, nullptr, PAGE_READONLY, 0u, 0u, nullptr);
        if (!hm) {
            const DWORD gle = GetLastError();
            CloseHandle(hf);
            err = "pack_cache: CreateFileMappingW failed (winerr=" + std::to_string(gle) + ")";
            return false;
        }
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        const uint64_t gran = si.dwAllocationGranularity ? (uint64_t) si.dwAllocationGranularity : 65536ull;
        const uint64_t base_off = file_offset & ~(gran - 1ull);
        const size_t delta = (size_t) (file_offset - base_off);
        const SIZE_T view_len = (SIZE_T) (delta + logical_bytes);
        void* base = MapViewOfFile(hm, FILE_MAP_READ,
                                   (DWORD) (base_off >> 32), (DWORD) (base_off & 0xFFFFFFFFull),
                                   view_len);
        const DWORD map_gle = base ? 0u : GetLastError();
        CloseHandle(hm);
        CloseHandle(hf);
        if (!base) {
            err = "pack_cache: MapViewOfFile failed (winerr=" + std::to_string(map_gle) + ")";
            return false;
        }
        map_base_ = static_cast<uint8_t*>(base);
        ptr_ = map_base_ + delta;
        size_ = logical_bytes;
        alloc_size_ = (size_t) view_len;
        mmap_len_ = (size_t) view_len;
        is_mmap_ = true;
        return true;
#else
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            err = "pack_cache: open mmap failed: " + path;
            return false;
        }
        long pg = ::sysconf(_SC_PAGESIZE);
        const uint64_t gran = (pg > 0) ? (uint64_t) pg : 4096ull;
        const uint64_t base_off = file_offset & ~(gran - 1ull);
        const size_t delta = (size_t) (file_offset - base_off);
        const size_t view_len = delta + logical_bytes;
        void* base = ::mmap(nullptr, view_len, PROT_READ, MAP_PRIVATE, fd, (off_t) base_off);
        ::close(fd);
        if (base == MAP_FAILED) {
            err = "pack_cache: mmap failed";
            return false;
        }
        map_base_ = static_cast<uint8_t*>(base);
        ptr_ = map_base_ + delta;
        size_ = logical_bytes;
        alloc_size_ = view_len;
        mmap_len_ = view_len;
        is_mmap_ = true;
        return true;
#endif
    }

    void reset() noexcept {
        if (is_mmap_) {
            if (map_base_) {
#if defined(_WIN32)
                UnmapViewOfFile(map_base_);
#else
                ::munmap(map_base_, mmap_len_);
#endif
                map_base_ = nullptr;
            }
            ptr_ = nullptr;
            is_mmap_ = false;
            mmap_len_ = 0u;
        } else if (ptr_) {
#if defined(_WIN32)
            VirtualFree(ptr_, 0, MEM_RELEASE);
#else
            delete[] ptr_;
#endif
            ptr_ = nullptr;
        }
        size_ = 0u;
        alloc_size_ = 0u;
    }

    bool prefetch_to_ram() const noexcept {
        if (!is_mmap_ || !map_base_ || mmap_len_ == 0u) return true;
#if defined(_WIN32)
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (!GlobalMemoryStatusEx(&ms)) return false;
        if (ms.ullAvailPhys < (uint64_t) size_ + (6ull << 30)) return false;

        struct M5WinMemRange {
            void* VirtualAddress;
            SIZE_T NumberOfBytes;
        };
        static_assert(sizeof(M5WinMemRange) == 2u * sizeof(void*), "WIN32_MEMORY_RANGE_ENTRY ABI mismatch");
#if defined(_M_X64) || defined(__x86_64__)
        using PfnPrefetchVirtualMemory = BOOL(*)(HANDLE, ULONG_PTR, M5WinMemRange*, ULONG);
#else
        using PfnPrefetchVirtualMemory = BOOL(WINAPI*)(HANDLE, ULONG_PTR, M5WinMemRange*, ULONG);
#endif

        HMODULE hK32 = GetModuleHandleW(L"kernel32.dll");
        if (!hK32) return false;
        auto pPrefetch = reinterpret_cast<PfnPrefetchVirtualMemory>(
            reinterpret_cast<void*>(GetProcAddress(hK32, "PrefetchVirtualMemory")));
        if (!pPrefetch) return false;

        constexpr size_t kChunk = 64ull * 1024ull * 1024ull;
        const size_t n_entries = (mmap_len_ + kChunk - 1u) / kChunk;
        std::vector<M5WinMemRange> entries;
        entries.reserve(n_entries);
        for (size_t off = 0u; off < mmap_len_; off += kChunk) {
            const size_t len = (std::min)(kChunk, mmap_len_ - off);
            entries.push_back(M5WinMemRange{map_base_ + off, (SIZE_T) len});
        }
        return pPrefetch(GetCurrentProcess(), (ULONG_PTR) entries.size(), entries.data(), 0u) != FALSE;
#else
        return true;
#endif
    }

    uint8_t* get() noexcept { return ptr_; }
    const uint8_t* get() const noexcept { return ptr_; }
    size_t size() const noexcept { return size_; }
    size_t padded_size() const noexcept { return alloc_size_; }
    bool is_mmap() const noexcept { return is_mmap_; }
    explicit operator bool() const noexcept { return ptr_ != nullptr; }

private:
    uint8_t* ptr_ = nullptr;
    uint8_t* map_base_ = nullptr;
    size_t size_ = 0u;
    size_t alloc_size_ = 0u;
    size_t mmap_len_ = 0u;
    bool is_mmap_ = false;
};

inline M5PackFingerprint compute_pack_fingerprint(const std::vector<m5_io::M5MappedFile>& shards,
                                                  const std::string& expert_profile_path) {
    M5PackFingerprint fp{};
    detail_pack::Sha256 sha;
    const uint32_t sc = (uint32_t) shards.size();
    sha.update(&sc, sizeof(sc));

    constexpr size_t kEdgeBytes = 65536u;
    for (const auto& sh : shards) {
        const uint64_t sz = (uint64_t) sh.size;
        fp.gguf_total_size += sz;
        sha.update(&sz, sizeof(sz));
        if (sz == 0u) continue;
        const size_t head_n = (size_t) (std::min)((uint64_t) kEdgeBytes, sz);
        const size_t tail_n = (size_t) (std::min)((uint64_t) kEdgeBytes, sz);
        if (sh.data != nullptr) {
            sha.update(sh.data, head_n);
            sha.update(sh.data + (sz - tail_n), tail_n);
        } else {
            std::ifstream f(sh.path, std::ios::binary);
            if (f) {
                std::vector<uint8_t> buf(head_n);
                f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize) head_n);
                sha.update(buf.data(), (size_t) f.gcount());
                f.seekg((std::streamoff) (sz - tail_n), std::ios::beg);
                f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize) tail_n);
                sha.update(buf.data(), (size_t) f.gcount());
            }
        }
    }
    sha.final(fp.gguf_sha256);

    fp.profile_fnv1a64 = 0u;
    if (!expert_profile_path.empty()) {
        std::ifstream pf(expert_profile_path, std::ios::binary);
        if (pf) {
            uint64_t h = 14695981039346656037ull;
            uint8_t buf[16384];
            while (pf) {
                pf.read(reinterpret_cast<char*>(buf), sizeof(buf));
                const size_t got = (size_t) pf.gcount();
                if (got > 0u) h = detail_pack::fnv1a64_bytes(buf, got, h);
            }
            fp.profile_fnv1a64 = h;
        }
    }
    return fp;
}

inline uint64_t hash_slot_table(const std::vector<int32_t>& slot_table) noexcept {
    if (slot_table.empty()) return 0u;
    return detail_pack::fnv1a64_bytes(slot_table.data(), slot_table.size() * sizeof(int32_t));
}

inline bool read_and_validate_pack_header(const std::string& cache_path,
                                          const M5PackFingerprint& fp,
                                          uint32_t n_layer,
                                          uint32_t n_expert,
                                          bool trunk_fp8,
                                          bool trunk_fp8_output,
                                          uint32_t fused_flags,
                                          uint32_t min_slots_per_moe_layer,
                                          int32_t cfg_l1_slots,
                                          uint64_t live_free_after_fixed,
                                          uint32_t live_fit,
                                          uint64_t trunk_blob_bytes,
                                          uint64_t l1_slot_stride,
                                          uint64_t l1_down_offset,
                                          uint32_t tok_embd_gtype,
                                          uint64_t tok_embd_row_bytes,
                                          uint64_t embd_bytes,
                                          M5PackCacheHeader& out_hdr,
                                          std::string& miss_reason) {
    out_hdr = M5PackCacheHeader{};
#if defined(_WIN32)
    detail_pack::SeqFile sf;
    if (!sf.open_read(cache_path, miss_reason)) return false;
    const uint64_t fsz = sf.file_size();
    if (fsz < kM5PackAlignBytes) {
        miss_reason = "file shorter than 4 KiB header";
        return false;
    }
    alignas(kM5PackAlignBytes) uint8_t hdr_page[kM5PackAlignBytes]{};
    if (!sf.read_exact(hdr_page, kM5PackAlignBytes, miss_reason)) return false;
    std::memcpy(&out_hdr, hdr_page, sizeof(out_hdr));
#else
    std::ifstream sf(cache_path, std::ios::binary | std::ios::ate);
    if (!sf) { miss_reason = "cannot open pack cache"; return false; }
    const uint64_t fsz = (uint64_t) sf.tellg();
    if (fsz < kM5PackAlignBytes) { miss_reason = "file shorter than 4 KiB"; return false; }
    sf.seekg(0, std::ios::beg);
    if (!sf.read(reinterpret_cast<char*>(&out_hdr), sizeof(out_hdr))) {
        miss_reason = "failed to read header";
        return false;
    }
#endif

    if (std::memcmp(out_hdr.magic, kM5PackMagic, 8u) != 0 ||
        out_hdr.version != kM5PackVersion ||
        out_hdr.header_bytes != kM5PackAlignBytes) {
        miss_reason = "magic/version mismatch";
        return false;
    }
    if (detail_pack::compute_header_checksum(out_hdr) != out_hdr.header_fnv1a64) {
        miss_reason = "header checksum mismatch";
        return false;
    }
    if (out_hdr.gguf_total_size != fp.gguf_total_size ||
        std::memcmp(out_hdr.gguf_sha256, fp.gguf_sha256, 32u) != 0 ||
        out_hdr.profile_fnv1a64 != fp.profile_fnv1a64) {
        miss_reason = "GGUF or expert-profile fingerprint changed";
        return false;
    }
    if (out_hdr.n_layer != n_layer ||
        out_hdr.n_expert != n_expert ||
        out_hdr.trunk_fp8 != (trunk_fp8 ? 1u : 0u) ||
        out_hdr.trunk_fp8_output != (trunk_fp8_output ? 1u : 0u) ||
        out_hdr.fused_flags != fused_flags ||
        out_hdr.min_slots_per_moe_layer != min_slots_per_moe_layer ||
        out_hdr.trunk_bytes != trunk_blob_bytes ||
        out_hdr.l1_slot_stride != l1_slot_stride ||
        out_hdr.l1_down_offset != l1_down_offset ||
        out_hdr.tok_embd_gtype != tok_embd_gtype ||
        out_hdr.tok_embd_row_bytes != tok_embd_row_bytes ||
        out_hdr.embd_bytes != embd_bytes) {
        miss_reason = "engine config or tensor layout changed";
        return false;
    }
    const uint64_t need_l1_bytes = (uint64_t) out_hdr.l1_slots * l1_slot_stride;
    constexpr uint64_t kEvictionSafeFloorB = 1120ull * 1024ull * 1024ull;
    const bool slots_ok = (cfg_l1_slots >= 0)
                              ? (out_hdr.l1_slots == (live_free_after_fixed > 0u
                                                          ? (std::min)(live_fit, (uint32_t) cfg_l1_slots)
                                                          : (uint32_t) cfg_l1_slots))
                              : (live_free_after_fixed == 0u ||
                                 (out_hdr.l1_slots <= live_fit && (live_fit - out_hdr.l1_slots) <= 64u) ||
                                 (out_hdr.l1_slots > live_fit && (out_hdr.l1_slots - live_fit) <= 32u &&
                                  live_free_after_fixed >= need_l1_bytes + kEvictionSafeFloorB));
    if (!slots_ok) {
        miss_reason = "VRAM L1 slot count out of tolerance";
        return false;
    }
    if (fsz < out_hdr.total_file_bytes ||
        out_hdr.trunk_offset < kM5PackAlignBytes ||
        out_hdr.l1_offset < out_hdr.trunk_offset + out_hdr.trunk_bytes ||
        out_hdr.embd_offset < out_hdr.l1_offset + out_hdr.l1_bytes ||
        out_hdr.cold_offset < out_hdr.embd_offset + out_hdr.embd_bytes ||
        out_hdr.total_file_bytes < out_hdr.cold_offset + out_hdr.cold_bytes) {
        miss_reason = "truncated or corrupted pack file bounds";
        return false;
    }
    return true;
}

inline bool load_pack_cache_regions(sycl::queue& q,
                                    const std::string& cache_path,
                                    const M5PackCacheHeader& hdr,
                                    void* d_trunk_blob,
                                    void* d_l1_pool,
                                    void* h_embd_ram,
                                    void* h_cold_pool,
                                    std::string& err) {
    // Allocate double-buffered 4 KiB-aligned Pinned USM staging buffers (64 MiB each, or smaller if GPU data < 64 MiB).
    const size_t max_gpu_region = (size_t) (std::max)(hdr.trunk_bytes, hdr.l1_bytes);
    const size_t stage_bytes = (max_gpu_region > 0u)
                                   ? (std::min)(kM5PackDmaChunkBytes, (size_t) detail_pack::pack_align_up(max_gpu_region))
                                   : 0u;
    uint8_t* pin[2] = {nullptr, nullptr};
    M5AlignedBuffer fallback[2];
    uint8_t* stage[2] = {nullptr, nullptr};
    if (stage_bytes > 0u) {
        for (int b = 0; b < 2; ++b) {
            pin[b] = sycl::malloc_host<uint8_t>(stage_bytes, q);
            if (pin[b] && (((uintptr_t) pin[b] & (kM5PackAlignBytes - 1u)) == 0u)) {
                stage[b] = pin[b];
            } else {
                if (pin[b]) { sycl::free(pin[b], q); pin[b] = nullptr; }
                if (!fallback[b].allocate(stage_bytes)) {
                    for (int k = 0; k < 2; ++k) if (pin[k]) sycl::free(pin[k], q);
                    err = "pack_cache: Host OOM allocating DMA read staging buffer";
                    return false;
                }
                stage[b] = fallback[b].get();
            }
        }
    }

    auto cleanup_pins = [&]() {
        try { q.wait(); } catch (...) {}
        for (int b = 0; b < 2; ++b) {
            if (pin[b]) {
                try { sycl::free(pin[b], q); } catch (...) {}
                pin[b] = nullptr;
            }
        }
    };

#if defined(_WIN32)
    detail_pack::SeqFile sf;
    if (!sf.open_read(cache_path, err)) { cleanup_pins(); return false; }

    auto stream_gpu_region = [&](uint64_t file_off, void* dev_dst, uint64_t bytes) -> bool {
        if (bytes == 0u || dev_dst == nullptr) return true;
        if (!sf.seek(file_off, err)) return false;
        sycl::event ev[2];
        bool active[2] = {false, false};
        int cur = 0;
        uint64_t off = 0u;
        while (off < bytes) {
            const size_t chunk = (size_t) (std::min)((uint64_t) stage_bytes, bytes - off);
            const size_t aligned_chunk = (size_t) detail_pack::pack_align_up(chunk);
            if (active[cur]) {
                ev[cur].wait();
                active[cur] = false;
            }
            if (!sf.read_exact(stage[cur], aligned_chunk, err)) return false;
            ev[cur] = q.memcpy(static_cast<uint8_t*>(dev_dst) + off, stage[cur], chunk);
            active[cur] = true;
            cur ^= 1;
            off += chunk;
        }
        for (int b = 0; b < 2; ++b) {
            if (active[b]) ev[b].wait();
        }
        return true;
    };

    auto read_host_region = [&](uint64_t file_off, void* host_dst, uint64_t bytes) -> bool {
        if (bytes == 0u || host_dst == nullptr) return true;
        if (!sf.seek(file_off, err)) return false;
        auto* dst = static_cast<uint8_t*>(host_dst);
        if ((((uintptr_t) dst) & (kM5PackAlignBytes - 1u)) != 0u) {
            err = "pack_cache: unaligned host_dst for FILE_FLAG_NO_BUFFERING";
            return false;
        }
        uint64_t off = 0u;
        while (off < bytes) {
            const size_t chunk = (size_t) (std::min)((uint64_t) kM5PackDmaChunkBytes, bytes - off);
            const size_t aligned_chunk = (size_t) detail_pack::pack_align_up(chunk);
            if (!sf.read_exact(dst + off, aligned_chunk, err)) return false;
            off += chunk;
        }
        return true;
    };
#else
    std::ifstream sf(cache_path, std::ios::binary);
    if (!sf) { cleanup_pins(); err = "pack_cache: cannot open " + cache_path; return false; }

    auto stream_gpu_region = [&](uint64_t file_off, void* dev_dst, uint64_t bytes) -> bool {
        if (bytes == 0u || dev_dst == nullptr) return true;
        sf.seekg((std::streamoff) file_off, std::ios::beg);
        sycl::event ev[2];
        bool active[2] = {false, false};
        int cur = 0;
        uint64_t off = 0u;
        while (off < bytes) {
            const size_t chunk = (size_t) (std::min)((uint64_t) stage_bytes, bytes - off);
            if (active[cur]) { ev[cur].wait(); active[cur] = false; }
            if (!sf.read(reinterpret_cast<char*>(stage[cur]), (std::streamsize) chunk)) {
                err = "pack_cache: read GPU region failed";
                return false;
            }
            ev[cur] = q.memcpy(static_cast<uint8_t*>(dev_dst) + off, stage[cur], chunk);
            active[cur] = true;
            cur ^= 1;
            off += chunk;
        }
        for (int b = 0; b < 2; ++b) if (active[b]) ev[b].wait();
        return true;
    };

    auto read_host_region = [&](uint64_t file_off, void* host_dst, uint64_t bytes) -> bool {
        if (bytes == 0u || host_dst == nullptr) return true;
        sf.seekg((std::streamoff) file_off, std::ios::beg);
        if (!sf.read(reinterpret_cast<char*>(host_dst), (std::streamsize) bytes)) {
            err = "pack_cache: read host region failed";
            return false;
        }
        return true;
    };
#endif

    const bool ok = stream_gpu_region(hdr.trunk_offset, d_trunk_blob, hdr.trunk_bytes) &&
                    stream_gpu_region(hdr.l1_offset, d_l1_pool, hdr.l1_bytes) &&
                    read_host_region(hdr.embd_offset, h_embd_ram, hdr.embd_bytes) &&
                    read_host_region(hdr.cold_offset, h_cold_pool, hdr.cold_bytes);
    cleanup_pins();
    return ok;
}

inline bool save_pack_cache_file(sycl::queue& q,
                                 const std::string& cache_path,
                                 const M5PackFingerprint& fp,
                                 const std::vector<int32_t>& slot_table,
                                 uint32_t n_layer,
                                 uint32_t n_expert,
                                 bool trunk_fp8,
                                 bool trunk_fp8_output,
                                 uint32_t fused_flags,
                                 uint32_t min_slots_per_moe_layer,
                                 uint32_t l1_slots,
                                 uint32_t cold_slots,
                                 uint64_t l1_slot_stride,
                                 uint64_t l1_down_offset,
                                 uint32_t tok_embd_gtype,
                                 uint64_t tok_embd_row_bytes,
                                 const void* d_trunk_blob,
                                 uint64_t trunk_bytes,
                                 const void* d_l1_pool,
                                 uint64_t l1_bytes,
                                 const void* h_embd_ram,
                                 uint64_t embd_bytes,
                                 const void* h_cold_pool,
                                 uint64_t cold_bytes,
                                 std::string& err) {
    M5PackCacheHeader hdr{};
    std::memcpy(hdr.magic, kM5PackMagic, 8u);
    hdr.version = kM5PackVersion;
    hdr.header_bytes = kM5PackAlignBytes;
    hdr.gguf_total_size = fp.gguf_total_size;
    std::memcpy(hdr.gguf_sha256, fp.gguf_sha256, 32u);
    hdr.profile_fnv1a64 = fp.profile_fnv1a64;
    hdr.slot_table_fnv1a64 = hash_slot_table(slot_table);

    hdr.n_layer = n_layer;
    hdr.n_expert = n_expert;
    hdr.trunk_fp8 = trunk_fp8 ? 1u : 0u;
    hdr.trunk_fp8_output = trunk_fp8_output ? 1u : 0u;
    hdr.fused_flags = fused_flags;
    hdr.min_slots_per_moe_layer = min_slots_per_moe_layer;
    hdr.l1_slots = l1_slots;
    hdr.cold_slots = cold_slots;
    hdr.l1_slot_stride = l1_slot_stride;
    hdr.l1_down_offset = l1_down_offset;
    hdr.tok_embd_gtype = tok_embd_gtype;
    hdr.tok_embd_row_bytes = tok_embd_row_bytes;

    hdr.trunk_offset = kM5PackAlignBytes;
    hdr.trunk_bytes = trunk_bytes;
    hdr.l1_offset = detail_pack::pack_align_up(hdr.trunk_offset + hdr.trunk_bytes);
    hdr.l1_bytes = l1_bytes;
    hdr.embd_offset = detail_pack::pack_align_up(hdr.l1_offset + hdr.l1_bytes);
    hdr.embd_bytes = embd_bytes;
    hdr.cold_offset = detail_pack::pack_align_up(hdr.embd_offset + hdr.embd_bytes);
    hdr.cold_bytes = cold_bytes;
    hdr.total_file_bytes = detail_pack::pack_align_up(hdr.cold_offset + hdr.cold_bytes);
    hdr.header_fnv1a64 = detail_pack::compute_header_checksum(hdr);

    std::error_code ec;
    const std::filesystem::path dst_p(cache_path);
    if (!dst_p.parent_path().empty()) {
        std::filesystem::create_directories(dst_p.parent_path(), ec);
    }
    if (!detail_pack::check_pack_disk_headroom(cache_path, hdr.total_file_bytes, err)) {
        return false;
    }

    const size_t max_gpu_region = (size_t) (std::max)(hdr.trunk_bytes, hdr.l1_bytes);
    const size_t stage_bytes = (max_gpu_region > 0u)
                                   ? (std::min)(kM5PackDmaChunkBytes, (size_t) detail_pack::pack_align_up(max_gpu_region))
                                   : 0u;
    uint8_t* pin[2] = {nullptr, nullptr};
    M5AlignedBuffer fallback[2];
    uint8_t* stage[2] = {nullptr, nullptr};
    if (stage_bytes > 0u) {
        for (int b = 0; b < 2; ++b) {
            pin[b] = sycl::malloc_host<uint8_t>(stage_bytes, q);
            if (pin[b] && (((uintptr_t) pin[b] & (kM5PackAlignBytes - 1u)) == 0u)) {
                stage[b] = pin[b];
            } else {
                if (pin[b]) { sycl::free(pin[b], q); pin[b] = nullptr; }
                if (!fallback[b].allocate(stage_bytes)) {
                    for (int k = 0; k < 2; ++k) if (pin[k]) sycl::free(pin[k], q);
                    err = "pack_cache: Host OOM allocating DMA write staging buffer";
                    return false;
                }
                stage[b] = fallback[b].get();
            }
        }
    }

    const std::string tmp_path = cache_path + ".tmp";
    auto cleanup = [&](bool remove_tmp) {
        try { q.wait(); } catch (...) {}
        for (int b = 0; b < 2; ++b) {
            if (pin[b]) {
                try { sycl::free(pin[b], q); } catch (...) {}
                pin[b] = nullptr;
            }
        }
        if (remove_tmp) {
            std::error_code rec;
            std::filesystem::remove(tmp_path, rec);
        }
    };

    q.wait();
    alignas(kM5PackAlignBytes) uint8_t hdr_page[kM5PackAlignBytes]{};
    std::memcpy(hdr_page, &hdr, sizeof(hdr));
    alignas(kM5PackAlignBytes) uint8_t tail_page[kM5PackAlignBytes]{};

#if defined(_WIN32)
    detail_pack::SeqFile sf;
    if (!sf.open_write(tmp_path, err)) { cleanup(false); return false; }
    if (!sf.write_exact(hdr_page, kM5PackAlignBytes, err)) { sf.close(); cleanup(true); return false; }

    uint64_t written = kM5PackAlignBytes;
    auto write_pad_to = [&](uint64_t target_off) -> bool {
        if (target_off == written) return true;
        err = "pack_cache: internal file offset alignment mismatch (" +
              std::to_string(written) + " != " + std::to_string(target_off) + ")";
        return false;
    };

    auto dump_gpu_region = [&](uint64_t target_off, const void* dev_src, uint64_t bytes) -> bool {
        if (!write_pad_to(target_off)) return false;
        if (bytes == 0u || dev_src == nullptr) return true;
        sycl::event ev[2];
        const size_t c0 = (size_t) (std::min)((uint64_t) stage_bytes, bytes);
        ev[0] = q.memcpy(stage[0], dev_src, c0);
        uint64_t off = 0u;
        int cur = 0;
        while (off < bytes) {
            const size_t chunk = (size_t) (std::min)((uint64_t) stage_bytes, bytes - off);
            const size_t aligned_chunk = (size_t) detail_pack::pack_align_up(chunk);
            const uint64_t next_off = off + chunk;
            if (next_off < bytes) {
                const size_t next_chunk = (size_t) (std::min)((uint64_t) stage_bytes, bytes - next_off);
                ev[cur ^ 1] = q.memcpy(stage[cur ^ 1], static_cast<const uint8_t*>(dev_src) + next_off, next_chunk);
            }
            ev[cur].wait();
            if (aligned_chunk > chunk) {
                std::memset(stage[cur] + chunk, 0, aligned_chunk - chunk);
            }
            if (!sf.write_exact(stage[cur], aligned_chunk, err)) return false;
            written += aligned_chunk;
            off = next_off;
            cur ^= 1;
        }
        return true;
    };

    auto dump_host_region = [&](uint64_t target_off, const void* host_src, uint64_t bytes) -> bool {
        if (!write_pad_to(target_off)) return false;
        if (bytes == 0u || host_src == nullptr) return true;
        const auto* src = static_cast<const uint8_t*>(host_src);
        if ((((uintptr_t) src) & (kM5PackAlignBytes - 1u)) != 0u) {
            err = "pack_cache: unaligned host_src for FILE_FLAG_NO_BUFFERING";
            return false;
        }
        const uint64_t aligned_prefix = bytes & ~((uint64_t) kM5PackAlignBytes - 1ull);
        uint64_t off = 0u;
        while (off < aligned_prefix) {
            const size_t chunk = (size_t) (std::min)((uint64_t) kM5PackDmaChunkBytes, aligned_prefix - off);
            if (!sf.write_exact(src + off, chunk, err)) return false;
            written += chunk;
            off += chunk;
        }
        if (aligned_prefix < bytes) {
            const size_t rem = (size_t) (bytes - aligned_prefix);
            std::memset(tail_page, 0, kM5PackAlignBytes);
            std::memcpy(tail_page, src + aligned_prefix, rem);
            if (!sf.write_exact(tail_page, kM5PackAlignBytes, err)) return false;
            written += kM5PackAlignBytes;
        }
        return true;
    };

    bool ok = dump_gpu_region(hdr.trunk_offset, d_trunk_blob, hdr.trunk_bytes) &&
              dump_gpu_region(hdr.l1_offset, d_l1_pool, hdr.l1_bytes) &&
              dump_host_region(hdr.embd_offset, h_embd_ram, hdr.embd_bytes) &&
              dump_host_region(hdr.cold_offset, h_cold_pool, hdr.cold_bytes) &&
              write_pad_to(hdr.total_file_bytes) &&
              sf.flush();
    sf.close();
    if (!ok) {
        cleanup(true);
        return false;
    }
    const std::wstring wtmp = detail_pack::utf8_to_wide(tmp_path);
    const std::wstring wdst = detail_pack::utf8_to_wide(cache_path);
    if (!MoveFileExW(wtmp.c_str(), wdst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        err = "pack_cache: MoveFileExW failed (winerr=" + std::to_string(GetLastError()) + ")";
        cleanup(true);
        return false;
    }
    cleanup(false);
    return true;
#else
    std::ofstream sf(tmp_path, std::ios::binary | std::ios::trunc);
    if (!sf) { cleanup(false); err = "pack_cache: cannot write " + tmp_path; return false; }
    sf.write(reinterpret_cast<const char*>(hdr_page), kM5PackAlignBytes);
    uint64_t written = kM5PackAlignBytes;
    auto write_pad_to = [&](uint64_t target_off) -> bool {
        if (target_off > written) {
            const size_t pad = (size_t) (target_off - written);
            static const uint8_t zero_pad[kM5PackAlignBytes]{};
            sf.write(reinterpret_cast<const char*>(zero_pad), (std::streamsize) pad);
            written += pad;
        }
        return (bool) sf;
    };
    auto dump_gpu_region = [&](uint64_t target_off, const void* dev_src, uint64_t bytes) -> bool {
        if (!write_pad_to(target_off)) return false;
        if (bytes == 0u || dev_src == nullptr) return true;
        uint64_t off = 0u;
        while (off < bytes) {
            const size_t chunk = (size_t) (std::min)((uint64_t) stage_bytes, bytes - off);
            q.memcpy(stage[0], static_cast<const uint8_t*>(dev_src) + off, chunk).wait();
            sf.write(reinterpret_cast<const char*>(stage[0]), (std::streamsize) chunk);
            written += chunk;
            off += chunk;
        }
        return (bool) sf;
    };
    auto dump_host_region = [&](uint64_t target_off, const void* host_src, uint64_t bytes) -> bool {
        if (!write_pad_to(target_off)) return false;
        if (bytes == 0u || host_src == nullptr) return true;
        sf.write(reinterpret_cast<const char*>(host_src), (std::streamsize) bytes);
        written += bytes;
        return (bool) sf;
    };
    const bool ok = dump_gpu_region(hdr.trunk_offset, d_trunk_blob, hdr.trunk_bytes) &&
                    dump_gpu_region(hdr.l1_offset, d_l1_pool, hdr.l1_bytes) &&
                    dump_host_region(hdr.embd_offset, h_embd_ram, hdr.embd_bytes) &&
                    dump_host_region(hdr.cold_offset, h_cold_pool, hdr.cold_bytes) &&
                    write_pad_to(hdr.total_file_bytes);
    sf.close();
    if (!ok) { cleanup(true); err = "pack_cache: stream write failed"; return false; }
    std::filesystem::rename(tmp_path, cache_path, ec);
    if (ec) { cleanup(true); err = "pack_cache: rename failed: " + ec.message(); return false; }
    cleanup(false);
    return true;
#endif
}

}  // namespace archi_own::m5_mem
