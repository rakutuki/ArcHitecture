// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/core/device.hpp"
#include "archi/core/runtime.hpp"
#include "archi/kernels/cpu/expert.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

namespace {

std::string json_escape(const std::string& s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') out += '\\';
        if (c < 0x20) continue;
        out += static_cast<char>(c);
    }
    out += '"';
    return out;
}

int run_selftest() {
    const int n = archi::core::Runtime::count();
    if (n <= 0) {
        std::fprintf(stderr, "architec-device: no SYCL GPU device found\n");
        return 1;
    }
    const auto info = archi::core::device_info(0);
    auto& rt = archi::core::Runtime::get();
    constexpr uint64_t kBytes = 65536;
    archi::core::DeviceArena arena(kBytes, 0, false);
    void* dev_buf = arena.alloc(4096, 256);
    if (!dev_buf) {
        std::fprintf(stderr, "architec-device: DeviceArena::alloc failed\n");
        return 1;
    }
    std::vector<uint8_t> h_in(4096), h_out(4096, 0);
    for (size_t i = 0; i < h_in.size(); ++i) {
        h_in[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
    }
    rt.compute().memcpy(dev_buf, h_in.data(), h_in.size()).wait();
    rt.compute().memcpy(h_out.data(), dev_buf, h_out.size()).wait();
    rt.finish();
    if (std::memcmp(h_in.data(), h_out.data(), h_in.size()) != 0) {
        std::fprintf(stderr, "architec-device: H2D/D2H roundtrip mismatch\n");
        return 1;
    }
    const auto cf = archi::kernels::cpu::cpu_features();
    std::printf("architec-device selftest OK: %s (total=%.0f MiB, free=%.0f MiB, avx512=%d)\n",
                info.name.c_str(),
                static_cast<double>(info.total_bytes) / (1024.0 * 1024.0),
                static_cast<double>(info.free_bytes) / (1024.0 * 1024.0),
                cf.usable() ? 1 : 0);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        bool want_json = false;
        bool want_selftest = false;
        bool want_cpu = false;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--json") == 0) want_json = true;
            else if (std::strcmp(argv[i], "--selftest") == 0) want_selftest = true;
            else if (std::strcmp(argv[i], "--cpu") == 0) want_cpu = true;
        }
        if (want_cpu) {
            const auto cf = archi::kernels::cpu::cpu_features();
            std::printf("cpu: avx512=%d (%s)\n", cf.usable() ? 1 : 0, cf.reason() ? cf.reason() : "ok");
            return 0;
        }
        if (want_selftest) {
            return run_selftest();
        }
        const int n = archi::core::Runtime::count();
        if (want_json) {
            std::printf("{\"count\": %d, \"devices\": [", n);
            for (int i = 0; i < n; ++i) {
                const auto info = archi::core::device_info(i);
                if (i) std::printf(", ");
                std::printf("{\"ordinal\": %d, \"name\": %s, \"total_bytes\": %llu, \"free_bytes\": %llu}",
                            info.ordinal, json_escape(info.name).c_str(),
                            static_cast<unsigned long long>(info.total_bytes),
                            static_cast<unsigned long long>(info.free_bytes));
            }
            std::printf("]}\n");
            return 0;
        }
        for (int i = 0; i < n; ++i) {
            const auto info = archi::core::device_info(i);
            std::printf("[%d] %s (total=%.0f MiB, free=%.0f MiB)\n",
                        info.ordinal, info.name.c_str(),
                        static_cast<double>(info.total_bytes) / (1024.0 * 1024.0),
                        static_cast<double>(info.free_bytes) / (1024.0 * 1024.0));
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "architec-device error: %s\n", e.what());
        return 1;
    }
}
