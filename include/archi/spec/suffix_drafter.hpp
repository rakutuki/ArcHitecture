// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "spec/suffix_drafter_b70.hpp"

namespace archi::spec {

class SuffixDrafter {
public:
    static constexpr int WAYS = archi_own::spec_b70::SuffixDrafterCore::WAYS;

    explicit SuffixDrafter(int min_match = 3, int max_match = 32, size_t capacity_tokens = 1u << 19);

    void reset();

    void append(const int32_t* tokens, size_t n);
    void append(int32_t token) { append(&token, 1); }

    int propose(int max_k, int32_t* out);

    int propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out);

    int last_match() const { return core_.last_match(); }
    size_t size() const { return core_.size(); }
    const std::vector<int32_t>& history() const { return core_.history(); }

private:
    archi_own::spec_b70::SuffixDrafterCore core_;
};

}
