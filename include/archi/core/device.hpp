// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace archi::core {

struct DeviceInfo {
    int ordinal = -1;
    std::string name, driver_version, platform_version;
    std::string backend;
    std::string pci;
    std::string arch;
    uint32_t vendor_id = 0, device_id = 0;
    uint64_t total_bytes = 0, free_bytes = 0;
    bool free_bytes_known = false;
    uint32_t compute_units = 0;
    bool integrated = false;
    std::vector<size_t> subgroup_sizes;
    bool fp64 = false, host_usm = false, device_usm = false;
};

DeviceInfo device_info(int ordinal = 0);

uint64_t vram_limit_bytes();
uint64_t max_alloc_limit_bytes();

void apply_vram_limit(uint64_t& free, uint64_t& total, uint64_t held = 0);

void apply_uma_limit(uint64_t& free);

uint64_t max_alloc_bytes();

class Runtime;

class DeviceError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class DeviceArena {
public:
    explicit DeviceArena(uint64_t bytes, int ordinal = 0, bool poison = false);
    ~DeviceArena();
    DeviceArena(const DeviceArena&) = delete;
    DeviceArena& operator=(const DeviceArena&) = delete;

    void* alloc(uint64_t bytes, uint64_t align = 256);
    uint64_t capacity() const { return capacity_; }
    uint64_t used() const { return used_; }
    uint64_t peak() const { return used_; }
    int ordinal() const { return ordinal_; }
    void* base() const { return base_; }

private:
    void* raw_ = nullptr;
    void* base_ = nullptr;
    uint64_t capacity_ = 0, used_ = 0;
    int ordinal_ = 0;
    Runtime* runtime_ = nullptr;
};

}
