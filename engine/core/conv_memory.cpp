// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/core/conversation_memory.hpp"

#include "runtime/conversation_memory_win.hpp"
#include "runtime/conv_misc_m20_b70.hpp"

namespace archi::core {
namespace {
namespace cm = archi_own::conv_mem;
namespace mm = archi_own::conv_misc_m20_b70;

std::optional<HostMemoryReading> to_reading(const std::optional<cm::Reading>& r) {
    return mm::map_optional<HostMemoryReading>(r, [](const cm::Reading& x) { return mm::reading_to<HostMemoryReading, MemorySource>(x); });
}
static_assert(static_cast<int>(MemorySource::meminfo) == static_cast<int>(cm::Source::meminfo) && static_cast<int>(MemorySource::cgroup) == static_cast<int>(cm::Source::cgroup) &&
                  static_cast<int>(MemorySource::flag) == static_cast<int>(cm::Source::flag),
              "MemorySource must stay in step with archi_own::conv_mem::Source");
}

const char* memory_source_name(MemorySource source) { return cm::source_name(static_cast<cm::Source>(static_cast<int>(source))); }
std::optional<uint64_t> conversation_mem_available(std::istream& meminfo) { return cm::parse_mem_available(meminfo); }
void set_memory_limit_bytes(uint64_t bytes) { cm::set_limit_bytes(bytes); }
uint64_t memory_limit_bytes() { return cm::limit_bytes(); }

std::optional<HostMemoryReading> sample_host_memory(const MemoryProbePaths& paths, uint64_t explicit_limit) {
    cm::ProbePaths p;
    p.meminfo = paths.meminfo; p.self_cgroup = paths.self_cgroup; p.cgroup_root = paths.cgroup_root;
    return to_reading(cm::sample_from_files(p, explicit_limit));
}

std::optional<HostMemoryReading> sample_host_memory() { return to_reading(cm::sample_live(memory_limit_bytes())); }
std::optional<uint64_t> available_host_bytes() { return mm::available_of(sample_host_memory()); }

}
