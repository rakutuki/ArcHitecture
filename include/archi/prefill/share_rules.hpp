// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <cstdio>
#include <string>

#include "runtime/host_iface_helpers_b70.hpp"

namespace archi::prefill::share_rules {

constexpr bool default_share_has_work(int64_t resident_slots, int64_t total_pairs) {
    return total_pairs <= 0 || resident_slots < total_pairs;
}

constexpr uint64_t kShareRamMargin = 3ull << 30;
constexpr uint64_t kUnknown = ~uint64_t{0};

struct ShareMemory {
    uint64_t avail_ram = kUnknown;
    uint64_t buffer_bytes = 0;
    uint64_t inplace_bytes = 0;
};

struct ShareVerdict {
    bool arm = true;
    std::string why;
};

inline ShareVerdict default_share_memory_verdict(const ShareMemory& m) {
    ShareVerdict v;
    std::string why;
    v.arm = archi::runtime::share_memory_arm(m.avail_ram, m.buffer_bytes, m.inplace_bytes, why);
    v.why = std::move(why);
    return v;
}

}
