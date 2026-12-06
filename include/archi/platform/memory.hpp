// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <string>

namespace archi::platform {

struct LockResult {
    bool ok = false;
    uint64_t locked_bytes = 0;
    std::string note;
};

LockResult lock_resident(void* p, uint64_t bytes);

void unlock_resident(void* p, uint64_t bytes);

bool gpu_shared_memory_budget(const void* luid, uint64_t& budget, uint64_t& usage, std::string& why);

uint64_t total_physical_memory();

bool under_wsl();

bool read_ahead_enabled();

void advise_willneed(const void* p, uint64_t bytes);

void advise_willneed(int fd, uint64_t offset, uint64_t bytes);

void drop_file_cache(const std::string& path);

bool free_and_cached(uint64_t& free, uint64_t& cached);

void make_free_ram(uint64_t bytes);

}
