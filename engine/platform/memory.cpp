// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/platform/memory.hpp"

#include "pinned_copy_avx512.hpp"

#include "runtime/conv_misc_m20_b70.hpp"
#include "runtime/platform_memory_b70.hpp"

namespace archi::platform {
namespace pm = archi_own::platform_mem_b70;

// ArcHitecture-H: reference the AVX-512 NT copy TU so the linker cannot drop it, and register it at start-up.  It is
// only ever called after a CPUID/XCR0 check (prefill_stager_b70::have_avx512_runtime()).
[[maybe_unused]] static const bool g_pinned_copy_avx512_registered =
    (archi_own::prefill_stager_b70::ensure_avx512_nt_registered(), true);

LockResult lock_resident(void* p, uint64_t bytes) { return archi_own::conv_misc_m20_b70::lock_result<LockResult>(pm::lock_resident(p, bytes)); }
void unlock_resident(void* p, uint64_t bytes) { pm::unlock_resident(p, bytes); }
bool gpu_shared_memory_budget(const void* luid, uint64_t& budget, uint64_t& usage, std::string& why) { return pm::gpu_shared_memory_budget(luid, budget, usage, why); }
uint64_t total_physical_memory() { return pm::total_physical_memory(); }
bool read_ahead_enabled() { static const bool on = pm::read_ahead_probe(); return on; }
void advise_willneed(const void* p, uint64_t bytes) { pm::advise_willneed(p, bytes, read_ahead_enabled()); }
void advise_willneed(int fd, uint64_t offset, uint64_t bytes) { pm::advise_willneed(fd, offset, bytes, read_ahead_enabled()); }
void drop_file_cache(const std::string& path) { pm::drop_file_cache(path); }
bool free_and_cached(uint64_t& free, uint64_t& cached) { return pm::free_and_cached(free, cached); }
void make_free_ram(uint64_t bytes) { pm::make_free_ram(bytes); }
bool under_wsl() { static const bool wsl = pm::under_wsl_probe(); return wsl; }

}
