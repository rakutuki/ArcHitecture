// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/ds4/memory/ds4_io_common.hpp - Phase DS-1 common pure-MIT utilities (zero external dependencies):
//   * FIPS 180-4 SHA-256 (self-contained, no bcrypt.dll import)
//   * Minimal JSON field extractors for experts.bin.src.json and model_config.json
//   * Windows UTF-8 path conversion, 4096 B alignment helpers, process memory / pagefile sampling
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOGDI
#    define NOGDI
#  endif
#  ifndef PSAPI_VERSION
#    define PSAPI_VERSION 2
#  endif
#  pragma push_macro("near")
#  pragma push_macro("far")
#  pragma push_macro("ERROR")
#  include <windows.h>
#  include <psapi.h>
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
#endif

namespace archi_own::ds4_io {

inline constexpr uint32_t kSectorBytes = 4096u;
inline constexpr uint64_t kEdgeHashBytes = 1048576ull;   // 1 MiB head/tail integrity window

inline double now_us() noexcept {
    using namespace std::chrono;
    return (double) duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count() / 1000.0;
}

inline uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept { return (v + a - 1ull) & ~(a - 1ull); }
inline uint64_t align_down_u64(uint64_t v, uint64_t a) noexcept { return v & ~(a - 1ull); }
inline size_t align_up_sz(size_t v, size_t a) noexcept { return (v + a - 1u) & ~(a - 1u); }
inline bool is_aligned_ptr(const void* p, size_t a) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & (a - 1u)) == 0;
}

inline double percentile_vec(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    const size_t k = (std::min)(v.size() - 1, (size_t) (q * (double) (v.size() - 1) + 0.5));
    std::nth_element(v.begin(), v.begin() + (ptrdiff_t) k, v.end());
    return v[k];
}

// ---- Pure C++20 SHA-256 (FIPS 180-4) ------------------------------------------------------------------------------
class Sha256 {
public:
    Sha256() { reset(); }

    void reset() noexcept {
        h_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
              0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        total_bytes_ = 0;
        buf_len_ = 0;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        if (data == nullptr || len == 0) return;
        total_bytes_ += (uint64_t) len;
        size_t i = 0;
        if (buf_len_ > 0) {
            const size_t take = (std::min)(64u - buf_len_, len);
            std::memcpy(buf_ + buf_len_, data, take);
            buf_len_ += take;
            i += take;
            if (buf_len_ == 64u) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
        while (i + 64u <= len) {
            compress(data + i);
            i += 64u;
        }
        if (i < len) {
            buf_len_ = len - i;
            std::memcpy(buf_, data + i, buf_len_);
        }
    }

    std::array<uint8_t, 32> digest() const noexcept {
        Sha256 tmp = *this;
        const uint64_t total_bits = tmp.total_bytes_ * 8ull;
        uint8_t pad = 0x80u;
        tmp.update(&pad, 1);
        uint8_t zero[64]{};
        if (tmp.buf_len_ > 56u) {
            tmp.update(zero, 64u - tmp.buf_len_);
        }
        if (tmp.buf_len_ < 56u) {
            tmp.update(zero, 56u - tmp.buf_len_);
        }
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) len_be[i] = (uint8_t) ((total_bits >> (56 - i * 8)) & 0xFFu);
        tmp.update(len_be, 8);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[(size_t) i * 4 + 0] = (uint8_t) ((tmp.h_[(size_t) i] >> 24) & 0xFFu);
            out[(size_t) i * 4 + 1] = (uint8_t) ((tmp.h_[(size_t) i] >> 16) & 0xFFu);
            out[(size_t) i * 4 + 2] = (uint8_t) ((tmp.h_[(size_t) i] >> 8) & 0xFFu);
            out[(size_t) i * 4 + 3] = (uint8_t) (tmp.h_[(size_t) i] & 0xFFu);
        }
        return out;
    }

    std::string hexdigest() const {
        const auto d = digest();
        static constexpr char kHex[] = "0123456789abcdef";
        std::string s(64, '0');
        for (size_t i = 0; i < 32; ++i) {
            s[i * 2 + 0] = kHex[(d[i] >> 4) & 0xFu];
            s[i * 2 + 1] = kHex[d[i] & 0xFu];
        }
        return s;
    }

    static std::string hash_bytes(const uint8_t* data, size_t len) {
        Sha256 h;
        h.update(data, len);
        return h.hexdigest();
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t block[64]) noexcept {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t) block[i * 4 + 0] << 24) | ((uint32_t) block[i * 4 + 1] << 16) |
                   ((uint32_t) block[i * 4 + 2] << 8) | ((uint32_t) block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }

    std::array<uint32_t, 8> h_{};
    uint64_t total_bytes_ = 0;
    uint8_t buf_[64]{};
    size_t buf_len_ = 0;
};

// ---- Windows helpers ----------------------------------------------------------------------------------------------
#if defined(_WIN32)
inline std::wstring widen_utf8(const std::string& utf8) {
    if (utf8.empty() || utf8.size() > (size_t) 0x7fffffff) return {};
    const int n = ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(), (int) utf8.size(), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w((size_t) n, L'\0');
    if (::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(), (int) utf8.size(), w.data(), n) != n)
        return {};
    return w;
}

inline void* alloc_aligned_slab(size_t bytes) noexcept {
    if (bytes == 0) return nullptr;
    const size_t sz = align_up_sz(bytes, kSectorBytes);
    return ::VirtualAlloc(nullptr, sz, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
}

inline void free_aligned_slab(void* ptr) noexcept {
    if (ptr != nullptr) ::VirtualFree(ptr, 0, MEM_RELEASE);
}

struct ProcessMemMetrics {
    uint64_t working_set_bytes = 0;
    uint64_t peak_working_set_bytes = 0;
    uint64_t private_bytes = 0;       // PagefileUsage (private commit)
    uint64_t avail_phys_bytes = 0;
    uint64_t avail_pagefile_bytes = 0;
    uint64_t total_pagefile_bytes = 0;
    uint64_t sys_commit_bytes = 0;    // total_pagefile - avail_pagefile
    bool ok = false;
};

inline ProcessMemMetrics sample_process_mem() noexcept {
    ProcessMemMetrics m{};
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = sizeof(pmc);
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (K32GetProcessMemoryInfo(::GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc)) &&
        ::GlobalMemoryStatusEx(&ms)) {
        m.working_set_bytes = (uint64_t) pmc.WorkingSetSize;
        m.peak_working_set_bytes = (uint64_t) pmc.PeakWorkingSetSize;
        m.private_bytes = (uint64_t) pmc.PrivateUsage;
        m.avail_phys_bytes = (uint64_t) ms.ullAvailPhys;
        m.avail_pagefile_bytes = (uint64_t) ms.ullAvailPageFile;
        m.total_pagefile_bytes = (uint64_t) ms.ullTotalPageFile;
        m.sys_commit_bytes = m.total_pagefile_bytes >= m.avail_pagefile_bytes
                                 ? (m.total_pagefile_bytes - m.avail_pagefile_bytes)
                                 : 0ull;
        m.ok = true;
    }
    return m;
}
#else
inline void* alloc_aligned_slab(size_t bytes) noexcept {
    if (bytes == 0) return nullptr;
    void* p = nullptr;
    const size_t sz = align_up_sz(bytes, kSectorBytes);
    return posix_memalign(&p, kSectorBytes, sz) == 0 ? p : nullptr;
}
inline void free_aligned_slab(void* ptr) noexcept { std::free(ptr); }
struct ProcessMemMetrics {
    uint64_t working_set_bytes = 0;
    uint64_t peak_working_set_bytes = 0;
    uint64_t private_bytes = 0;
    uint64_t avail_phys_bytes = 0;
    uint64_t avail_pagefile_bytes = 0;
    uint64_t total_pagefile_bytes = 0;
    uint64_t sys_commit_bytes = 0;
    bool ok = false;
};
inline ProcessMemMetrics sample_process_mem() noexcept { return {}; }
#endif

// ---- File edge SHA-256 (exact match with build_pack.py _StreamHasher) ---------------------------------------------
struct FileEdgeDigest {
    uint64_t bytes = 0;
    std::string head_sha256;
    std::string tail_sha256;
    bool ok = false;
};

inline bool compute_file_edge_digest(const std::string& path, FileEdgeDigest& out, std::string& err,
                                     uint64_t edge_bytes = kEdgeHashBytes) {
    out = FileEdgeDigest{};
#if defined(_WIN32)
    const std::wstring wp = widen_utf8(path);
    if (wp.empty()) { err = "compute_file_edge_digest: invalid UTF-8 path"; return false; }
    // Use unbuffered read when possible or normal read only for 2 MiB edges (avoid polluting OS cache with 146 GiB).
    HANDLE h = ::CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                             nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        err = "compute_file_edge_digest: cannot open " + path + " (win32=" + std::to_string(::GetLastError()) + ")";
        return false;
    }
    LARGE_INTEGER fsz{};
    if (!::GetFileSizeEx(h, &fsz) || fsz.QuadPart < 0) {
        ::CloseHandle(h);
        err = "compute_file_edge_digest: GetFileSizeEx failed for " + path;
        return false;
    }
    const uint64_t total = (uint64_t) fsz.QuadPart;
    const size_t want = (size_t) (std::min)(total, edge_bytes);
    std::vector<uint8_t> buf(want);

    auto read_exact = [&](uint64_t off, size_t n) -> bool {
        LARGE_INTEGER pos{};
        pos.QuadPart = (LONGLONG) off;
        if (!::SetFilePointerEx(h, pos, nullptr, FILE_BEGIN)) return false;
        size_t done = 0;
        while (done < n) {
            DWORD got = 0;
            const DWORD chunk = (DWORD) (std::min<size_t>)(n - done, 1u << 20);
            if (!::ReadFile(h, buf.data() + done, chunk, &got, nullptr) || got == 0) return false;
            done += (size_t) got;
        }
        return true;
    };

    if (want > 0 && !read_exact(0, want)) {
        ::CloseHandle(h);
        err = "compute_file_edge_digest: failed reading head of " + path;
        return false;
    }
    out.head_sha256 = Sha256::hash_bytes(buf.data(), want);
    if (total <= edge_bytes) {
        out.tail_sha256 = out.head_sha256;
    } else {
        if (!read_exact(total - want, want)) {
            ::CloseHandle(h);
            err = "compute_file_edge_digest: failed reading tail of " + path;
            return false;
        }
        out.tail_sha256 = Sha256::hash_bytes(buf.data(), want);
    }
    ::CloseHandle(h);
    out.bytes = total;
    out.ok = true;
    return true;
#else
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) { err = "compute_file_edge_digest: cannot open " + path; return false; }
    const uint64_t total = (uint64_t) in.tellg();
    const size_t want = (size_t) (std::min)(total, edge_bytes);
    std::vector<uint8_t> buf(want);
    in.seekg(0, std::ios::beg);
    if (want > 0 && !in.read(reinterpret_cast<char*>(buf.data()), (std::streamsize) want)) {
        err = "compute_file_edge_digest: failed reading head";
        return false;
    }
    out.head_sha256 = Sha256::hash_bytes(buf.data(), want);
    if (total <= edge_bytes) {
        out.tail_sha256 = out.head_sha256;
    } else {
        in.seekg((std::streamoff) (total - want), std::ios::beg);
        if (!in.read(reinterpret_cast<char*>(buf.data()), (std::streamsize) want)) {
            err = "compute_file_edge_digest: failed reading tail";
            return false;
        }
        out.tail_sha256 = Sha256::hash_bytes(buf.data(), want);
    }
    out.bytes = total;
    out.ok = true;
    return true;
#endif
}

// ---- Minimal zero-dependency JSON field extractors ----------------------------------------------------------------
namespace json_mini {

inline bool read_file_text(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

/// Finds the value start position for a top-level or nested JSON key `"key": <val>`.
/// When `top_level_only` is true, only matches at brace depth 1 (avoiding nested `"dense": { "bytes": ... }`).
inline size_t find_key_value_pos(const std::string& json, const std::string& key, bool top_level_only = true) {
    const size_t n = json.size();
    int depth = 0;
    bool in_str = false;
    size_t i = 0;
    while (i < n) {
        const char c = json[i];
        if (in_str) {
            if (c == '\\' && i + 1 < n) { i += 2; continue; }
            if (c == '"') in_str = false;
            ++i;
            continue;
        }
        if (c == '{' || c == '[') { ++depth; ++i; continue; }
        if (c == '}' || c == ']') { --depth; ++i; continue; }
        if (c == '"') {
            const size_t start = i + 1;
            ++i;
            std::string cur;
            while (i < n) {
                if (json[i] == '\\' && i + 1 < n) { cur.push_back(json[i + 1]); i += 2; continue; }
                if (json[i] == '"') break;
                cur.push_back(json[i]);
                ++i;
            }
            if (i >= n) break;
            ++i;  // past closing quote
            if ((!top_level_only || depth == 1) && cur == key) {
                size_t j = i;
                while (j < n && std::isspace((unsigned char) json[j])) ++j;
                if (j < n && json[j] == ':') {
                    ++j;
                    while (j < n && std::isspace((unsigned char) json[j])) ++j;
                    return j;
                }
            }
            (void) start;
            continue;
        }
        ++i;
    }
    return std::string::npos;
}

inline bool extract_u64(const std::string& json, const std::string& key, uint64_t& out, bool top_level_only = true) {
    size_t pos = find_key_value_pos(json, key, top_level_only);
    if (pos == std::string::npos || pos >= json.size()) return false;
    if (!std::isdigit((unsigned char) json[pos])) return false;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(json.c_str() + pos, &end, 10);
    if (end == json.c_str() + pos) return false;
    out = (uint64_t) v;
    return true;
}

inline bool extract_i64(const std::string& json, const std::string& key, int64_t& out, bool top_level_only = true) {
    size_t pos = find_key_value_pos(json, key, top_level_only);
    if (pos == std::string::npos || pos >= json.size()) return false;
    if (json[pos] != '-' && !std::isdigit((unsigned char) json[pos])) return false;
    char* end = nullptr;
    const long long v = std::strtoll(json.c_str() + pos, &end, 10);
    if (end == json.c_str() + pos) return false;
    out = (int64_t) v;
    return true;
}

inline bool extract_f64(const std::string& json, const std::string& key, double& out, bool top_level_only = true) {
    size_t pos = find_key_value_pos(json, key, top_level_only);
    if (pos == std::string::npos || pos >= json.size()) return false;
    if (json[pos] != '-' && json[pos] != '+' && json[pos] != '.' && !std::isdigit((unsigned char) json[pos])) return false;
    char* end = nullptr;
    const double v = std::strtod(json.c_str() + pos, &end);
    if (end == json.c_str() + pos) return false;
    out = v;
    return true;
}

inline bool extract_string(const std::string& json, const std::string& key, std::string& out,
                           bool top_level_only = true) {
    size_t pos = find_key_value_pos(json, key, top_level_only);
    if (pos == std::string::npos || pos >= json.size() || json[pos] != '"') return false;
    ++pos;
    std::string res;
    while (pos < json.size()) {
        const char c = json[pos];
        if (c == '\\' && pos + 1 < json.size()) {
            const char nx = json[pos + 1];
            if (nx == 'n') res.push_back('\n');
            else if (nx == 'r') res.push_back('\r');
            else if (nx == 't') res.push_back('\t');
            else res.push_back(nx);
            pos += 2;
            continue;
        }
        if (c == '"') { out = std::move(res); return true; }
        res.push_back(c);
        ++pos;
    }
    return false;
}

inline bool extract_u64_array(const std::string& json, const std::string& key, std::vector<uint64_t>& out,
                              bool top_level_only = true) {
    size_t pos = find_key_value_pos(json, key, top_level_only);
    if (pos == std::string::npos || pos >= json.size() || json[pos] != '[') return false;
    ++pos;
    out.clear();
    while (pos < json.size()) {
        while (pos < json.size() && (std::isspace((unsigned char) json[pos]) || json[pos] == ',')) ++pos;
        if (pos >= json.size()) return false;
        if (json[pos] == ']') return true;
        if (!std::isdigit((unsigned char) json[pos])) return false;
        char* end = nullptr;
        const unsigned long long v = std::strtoull(json.c_str() + pos, &end, 10);
        if (end == json.c_str() + pos) return false;
        out.push_back((uint64_t) v);
        pos = (size_t) (end - json.c_str());
    }
    return false;
}

inline std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = (char) (c - 'A' + 'a');
    }
    return s;
}

}  // namespace json_mini

}  // namespace archi_own::ds4_io
