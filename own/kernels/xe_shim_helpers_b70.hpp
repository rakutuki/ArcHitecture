// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/xe_shim_helpers_b70.hpp - ArcHitecture Phase 18 X1: the small host-side helpers the engine's thin Xe shims need
// (an error type, a device check, "wait unless a stream was given", a value cached per device), free of any engine header.
// Pure MIT, header only (SYCL 2020).
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace own::xe_shim {

/// A device-side failure (a missing capability, a kernel that cannot run on this device).
class DeviceError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// Throws DeviceError("<what>: <why>") unless `ok`.
inline void require_dev(bool ok, const char* what, const char* why = "the device lacks what this path needs") {
    if (!ok) throw DeviceError(std::string(what) + ": " + why);
}

/// Waits for `e` when the call was made without a stream (stream == nullptr: the synchronous form); a call on a stream is
/// left to the stream's own ordering.
inline void finish_if_sync(void* stream, const sycl::event& e) {
    if (stream == nullptr) {
        sycl::event ev = e;
        ev.wait_and_throw();
    }
}

/// Waits for `e` when `sync` (the call was made without a stream); `what` names the call in the failure text.
template <class Wait>
inline void wait_if_sync(bool sync, const sycl::event& e, Wait&& wait, const char* what) {
    if (!sync) return;
    try {
        wait(e);
    } catch (const sycl::exception& ex) {
        throw DeviceError(std::string(what) + ": " + ex.what());
    }
}

/// A value worked out once per device (a kernel's choice from what the device reports, or a buffer of its own).
template <class T>
class DeviceCache {
public:
    /// The value for `device`, made by `make()` the first time it is asked for.
    template <class F>
    const T& get(const sycl::device& device, F&& make) {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto& kv : entries_)
            if (kv.first == device) return kv.second;
        entries_.emplace_back(device, make());
        return entries_.back().second;
    }

private:
    std::mutex mutex_;
    std::deque<std::pair<sycl::device, T>> entries_;   // few devices: a linear scan; a deque keeps returned references valid
};

}  // namespace own::xe_shim

/// Runs the statements and rethrows an own::xe_shim::DeviceError as `ErrType(what)` (the engine's error class), in place of each
/// shim's own copy of this try/catch.
#define ARCHI_XE_TRY(ErrType, ...)                                        try {                                                                     __VA_ARGS__                                                       } catch (const ::own::xe_shim::DeviceError& xe_err) {                     throw ErrType(xe_err.what());                                     }
