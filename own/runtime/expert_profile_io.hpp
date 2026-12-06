// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/expert_profile_io.hpp - ArcHitecture M7-1 (B3): the learned expert profile ("STRP" v1) file I/O and the
// ranking of what a run learned.  Header only, C++20, host only.
//
// File layout (little endian):  "STRP" | u32 version(=1) | u32 n_layers | u32 n_expert | u32 slots | u32 n_ranked
//                               | n_ranked x (u16 layer, u16 expert) | n_layers*n_expert x i32 (rank, or -1)
// The error strings are a contract (tests and operators match on them): they keep the "read_expert_profile:" /
// "write_expert_profile:" prefixes of the engine's public functions that wrap these.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace archi_own::expert_profile {

using Ranked = std::vector<std::pair<int32_t, int32_t>>;

namespace detail {
struct File {
    std::FILE* f = nullptr;
    explicit File(std::FILE* p) : f(p) {}
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    ~File() { if (f != nullptr) std::fclose(f); }
    int close() { std::FILE* p = f; f = nullptr; return p != nullptr ? std::fclose(p) : 0; }
};
}  // namespace detail

/// Reads a profile.  On success `ranked` holds the pairs in rank order and `slots` the file's slot count.
inline bool read(const std::string& path, int64_t n_layers, int64_t n_expert, Ranked& ranked, int64_t& slots,
                 std::string& err) {
    detail::File file(std::fopen(path.c_str(), "rb"));
    if (file.f == nullptr) {
        err = "read_expert_profile: cannot open " + path;
        return false;
    }
    char magic[4] = {0, 0, 0, 0};
    uint32_t hdr[5] = {0, 0, 0, 0, 0};
    if (std::fread(magic, 1, 4, file.f) != 4 || std::fread(hdr, 4, 5, file.f) != 5) {
        err = "read_expert_profile: " + path + " is too short to hold a header";
        return false;
    }
    if (std::memcmp(magic, "STRP", 4) != 0) {
        err = "read_expert_profile: " + path + " does not start with STRP";
        return false;
    }
    const uint32_t version = hdr[0], nl = hdr[1], ne = hdr[2], want = hdr[3], n_ranked = hdr[4];
    // the version comes first: the fields after it are only known to be these in a version 1 file, so a later
    // format is refused by its number rather than read as if it were this one
    if (version != 1) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "read_expert_profile: %s is a version %u profile but this engine reads version 1 - it was "
                      "written by a different release's tools/make_profile.py or --expert-profile-save",
                      path.c_str(), version);
        err = buf;
        return false;
    }
    if ((int64_t) nl != n_layers || (int64_t) ne != n_expert) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "read_expert_profile: %s is %ux%u but this model is %lldx%lld - it is a profile for a "
                      "different artifact", path.c_str(), nl, ne, (long long) n_layers, (long long) n_expert);
        err = buf;
        return false;
    }
    if (n_ranked > want) {
        err = "read_expert_profile: the header claims more ranked pairs than slots";
        return false;
    }
    ranked.assign(n_ranked, {0, 0});
    std::vector<uint16_t> raw((size_t) n_ranked * 2);
    if (n_ranked > 0 && std::fread(raw.data(), 2, (size_t) n_ranked * 2, file.f) != (size_t) n_ranked * 2) {
        err = "read_expert_profile: the ranked list is truncated";
        return false;
    }
    file.close();
    for (uint32_t i = 0; i < n_ranked; ++i) {
        const int32_t l = (int32_t) raw[(size_t) i * 2], e = (int32_t) raw[(size_t) i * 2 + 1];
        if (l < 0 || l >= n_layers || e < 0 || e >= n_expert) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "read_expert_profile: pair %u is (layer %d, expert %d), out of range",
                          i, l, e);
            err = buf;
            return false;
        }
        ranked[(size_t) i] = {l, e};
    }
    slots = (int64_t) want;
    return true;
}

/// Every (layer, expert) once, in the order: resident first, then hotter, then earlier in `prior`, then by index.
/// `resident` / `heat` may be shorter than layers*experts (the missing entries count as 0).
inline Ranked rank_learned(int64_t n_layers, int64_t n_expert, const std::vector<uint8_t>& resident,
                           const std::vector<double>& heat, const Ranked& prior) {
    const size_t n = (size_t) (n_layers * n_expert);
    constexpr int64_t kNone = INT64_MAX;
    std::vector<int64_t> prior_rank(n, kNone);
    for (size_t r = 0; r < prior.size(); ++r) {
        const auto [l, e] = prior[r];
        if (l >= 0 && l < n_layers && e >= 0 && e < n_expert) {
            int64_t& pr = prior_rank[(size_t) (l * n_expert + e)];
            if (pr == kNone) pr = (int64_t) r;   // the first listing wins
        }
    }
    std::vector<int64_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = (int64_t) i;
    auto res = [&](int64_t i) { return (size_t) i < resident.size() && resident[(size_t) i] != 0; };
    auto ht = [&](int64_t i) { return (size_t) i < heat.size() ? heat[(size_t) i] : 0.0; };
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        if (res(a) != res(b)) return res(a);
        if (ht(a) != ht(b)) return ht(a) > ht(b);
        if (prior_rank[(size_t) a] != prior_rank[(size_t) b]) return prior_rank[(size_t) a] < prior_rank[(size_t) b];
        return a < b;
    });
    Ranked ranked(n);
    for (size_t r = 0; r < n; ++r)
        ranked[r] = {(int32_t) (order[r] / n_expert), (int32_t) (order[r] % n_expert)};
    return ranked;
}

/// Writes a profile through `<path>.tmp` and a rename, so a reader never sees a half-written file.
inline bool write(const std::string& path, int64_t n_layers, int64_t n_expert, const Ranked& ranked,
                  std::string& err) {
    if (n_layers <= 0 || n_expert <= 0 || n_layers > 65535 || n_expert > 65535) {
        err = "write_expert_profile: the model's layout does not fit the format";
        return false;
    }
    std::vector<int32_t> table((size_t) (n_layers * n_expert), -1);
    std::vector<uint16_t> pairs;
    pairs.reserve(ranked.size() * 2);
    for (size_t r = 0; r < ranked.size(); ++r) {
        const auto [l, e] = ranked[r];
        if (l < 0 || l >= n_layers || e < 0 || e >= n_expert) {
            err = "write_expert_profile: a ranked pair is out of range";
            return false;
        }
        table[(size_t) (l * n_expert + e)] = (int32_t) r;
        pairs.push_back((uint16_t) l);
        pairs.push_back((uint16_t) e);
    }
    const uint32_t hdr[5] = {1u, (uint32_t) n_layers, (uint32_t) n_expert, (uint32_t) ranked.size(),
                             (uint32_t) ranked.size()};
    const std::string tmp = path + ".tmp";
    detail::File file(std::fopen(tmp.c_str(), "wb"));
    if (file.f == nullptr) {
        err = "write_expert_profile: cannot create " + tmp;
        return false;
    }
    // the format is little-endian (make_profile.py's "<"): so is every machine this engine runs on
    bool ok = std::fwrite("STRP", 1, 4, file.f) == 4 && std::fwrite(hdr, 4, 5, file.f) == 5 &&
              (pairs.empty() || std::fwrite(pairs.data(), 2, pairs.size(), file.f) == pairs.size()) &&
              std::fwrite(table.data(), 4, table.size(), file.f) == table.size();
    ok = (file.close() == 0) && ok;
    std::error_code ec;
    if (ok) std::filesystem::rename(tmp, path, ec);   // replaces an existing file (MoveFileEx / rename(2))
    if (!ok || ec) {
        std::filesystem::remove(tmp, ec);
        err = "write_expert_profile: cannot write " + path;
        return false;
    }
    return true;
}

}  // namespace archi_own::expert_profile
