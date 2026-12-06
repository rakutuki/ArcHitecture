// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// own/runtime/device_host_b70.hpp - ArcHitecture Phase 17 Wave 2 (Track H1): the host-side text and policy that stayed in
// src/core/device.cpp after the Windows 11 / Arc Pro B70-only slimming (zero strata/, zero SYCL).
#pragma once

#include <string>

namespace archi_own::device_host_b70 {

// Level Zero's zeDeviceGetStatus lives behind the Linux loader, which the Windows build never links: the device status
// is always this word, and so is the answer of a backend that has none.
inline const char* device_status_unknown() { return "unknown"; }

// The line the runtime prints to stderr right before `_Exit(1)` (watchdog, free-after-finish failures).
inline std::string format_fatal_message(const char* message) {
    return std::string("Xe runtime: ") + (message != nullptr ? message : "(no message)") +
           "; terminating without releasing in-flight allocations\n";
}

}  // namespace archi_own::device_host_b70
