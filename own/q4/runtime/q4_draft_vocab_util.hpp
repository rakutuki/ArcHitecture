// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/q4/runtime/q4_draft_vocab_util.hpp - Pure C++20 draft_vocab path resolution and host-side O(N)
// validation for architec-q4.exe (Wave 6 Stage S1 / P1-3). Header-only, zero SYCL dependency.
#pragma once

#include "../../runtime/env_b70.hpp"
#include "mtp_adaptive_q4.hpp"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace archi_own::mtp_exec_b70 {

/// Process-wide CLI override for `--draft-vocab PATH|off` (set once at startup before mtp.bind()).
inline std::string& cli_draft_vocab_override() {
    static std::string v;
    return v;
}

/// Resolve the draft head's token subset path and whether the caller explicitly requested it
/// (via `--draft-vocab PATH` or `ARCHI_MTP_DRAFT_VOCAB=PATH`, excluding `off`/`none`/`0`).
inline std::string resolve_draft_vocab_path(const std::string& rt_dir, bool& explicit_request) {
    namespace ma = archi_own::mtp_adaptive_q4;
    explicit_request = false;
    const std::string& cli_v = cli_draft_vocab_override();
    if (!cli_v.empty()) {
        const std::string low = ma::detail::lower(cli_v);
        if (low == "off" || low == "none" || low == "0") return std::string();
        explicit_request = true;
        return cli_v;
    }
    const char* e = archi::env::get("ARCHI_MTP_DRAFT_VOCAB");
    if (e != nullptr && *e != '\0') {
        const std::string low = ma::detail::lower(e);
        if (low == "off" || low == "none" || low == "0") return std::string();
        explicit_request = true;
        return e;
    }
    if (ma::is_gguf_path(rt_dir)) return std::string();
    return rt_dir + "/draft_vocab.bin";
}

inline std::string draft_vocab_path(const std::string& rt_dir) {
    bool unused_explicit = false;
    return resolve_draft_vocab_path(rt_dir, unused_explicit);
}

/// Host-side O(N) validation for raw int32_t draft_vocab token IDs before any GPU alloc/gather_rows.
/// Rejects empty/unaligned byte lengths, count > n_vocab, out-of-range IDs (<0 or >=n_vocab), and duplicates.
inline bool validate_draft_vocab_raw(const std::vector<uint8_t>& raw, int64_t n_vocab,
                                     std::vector<int32_t>& ids_out, std::string& err) {
    ids_out.clear();
    if (n_vocab <= 0) {
        err = "mtp: invalid model vocabulary size for draft_vocab validation";
        return false;
    }
    if (raw.empty() || (raw.size() % sizeof(int32_t)) != 0) {
        err = "mtp: invalid draft_vocab file size (" + std::to_string(raw.size()) +
              " bytes; must be a non-empty multiple of 4)";
        return false;
    }
    const int64_t n_dvocab = (int64_t) (raw.size() / sizeof(int32_t));
    if (n_dvocab <= 0 || n_dvocab > n_vocab) {
        err = "mtp: draft_vocab token count " + std::to_string(n_dvocab) +
              " out of range (expected 1.." + std::to_string(n_vocab) + ")";
        return false;
    }
    ids_out.resize((size_t) n_dvocab);
    std::memcpy(ids_out.data(), raw.data(), raw.size());
    std::vector<uint8_t> seen((size_t) n_vocab, 0);
    for (int64_t i = 0; i < n_dvocab; ++i) {
        const int32_t id = ids_out[(size_t) i];
        if (id < 0 || (int64_t) id >= n_vocab) {
            ids_out.clear();
            err = "mtp: draft_vocab entry[" + std::to_string(i) + "] token id " +
                  std::to_string(id) + " out of range [0, " + std::to_string(n_vocab) + ")";
            return false;
        }
        if (seen[(size_t) id] != 0) {
            ids_out.clear();
            err = "mtp: draft_vocab contains duplicate token id " + std::to_string(id) +
                  " at entry[" + std::to_string(i) + "]";
            return false;
        }
        seen[(size_t) id] = 1;
    }
    return true;
}

}  // namespace archi_own::mtp_exec_b70
