// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once
#include "runtime/host_iface_helpers_b70.hpp"

namespace archi::core {

int current_device();

void set_current_device(int device);

void restore_current_device(int device) noexcept;

struct OnDevice {
    explicit OnDevice(int device) : previous_(current_device()) {
        archi::runtime::apply_if_device(device, [](int d) { set_current_device(d); });
    }
    ~OnDevice() { restore_current_device(previous_); }
    OnDevice(const OnDevice&) = delete;
    OnDevice& operator=(const OnDevice&) = delete;

private:
    int previous_;
};

}
