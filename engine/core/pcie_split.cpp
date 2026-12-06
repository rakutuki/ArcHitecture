// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/core/expert_source.hpp"
#include "runtime/pcie_split_b70.hpp"
#include "archi/core/gpu.hpp"
#include "archi/core/runtime.hpp"
#include "archi/kernels/cpu/expert_layout.hpp"
#include "archi/kernels/cpu/pool.hpp"
#include "archi/kernels/iq_kernels.hpp"
#include "archi/kernels/verify_kernels.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace archi::core {
namespace {

double g_memory_rate_before = 0.0;

struct SplitOps {
    using Stream = archi::gpu::Stream;
    const ExpertDispatch& d;
    ExpertDispatch* d_mut = nullptr;
    std::optional<archi::kernels::NativeExpertLayout> gpu_layout;

    bool ready() const { return d.src != nullptr && d.host_res != nullptr; }
    void wait_preload() const { Runtime::get().wait_preload(); }
    int64_t n_expert() const { return d.n_expert; }
    bool is_resident(int64_t layer, int64_t e) const {
        return d.host_res[static_cast<size_t>(layer) * static_cast<size_t>(d.n_expert) + static_cast<size_t>(e)] >= 0;
    }
    bool is_pinned(int64_t layer, int64_t e) const { return d.src->pinned(layer, e); }
    const uint8_t* device_alias(int64_t layer, int64_t e) const { return d.src->device_alias(layer, e); }
    const uint8_t* blob(int64_t layer, int64_t e) const { return d.src->blob(layer, e); }
    int64_t blob_bytes(int64_t layer) const {
        return static_cast<int64_t>(archi::kernels::cpu::expert_layout().blob_bytes(layer));
    }
    int pool_workers() const { return d.pool != nullptr ? d.pool->workers() : 1; }
    std::vector<int> physical_cores() const { return archi::kernels::cpu::physical_cores(true); }
    bool alloc_host(uint8_t** p, size_t n) const { return archi::gpu::alloc_host(p, n); }
    bool alloc_device(uint8_t** p, size_t n) const { return archi::gpu::alloc_device(p, n); }
    void free_gpu(uint8_t* p) const { archi::gpu::free(p); }
    bool copy(void* dst, const void* src, size_t n) const { return archi::gpu::copy(dst, src, n); }
    bool zero_device(uint8_t* p, size_t n) const {
        return archi::gpu::memset_async(p, 0, n, nullptr) && archi::gpu::stream_sync(nullptr);
    }
    Stream stream_create() const { return archi::gpu::stream_create(); }
    void stream_destroy(Stream s) const { archi::gpu::stream_destroy(s); }
    bool stream_sync(Stream s) const { return archi::gpu::stream_sync(s); }
    auto last_error() const { return archi::gpu::last_error(); }
    void fetch_blobs(unsigned long long* src, int32_t* n, uint8_t* dst, int64_t bytes, int max_n, Stream s) const {
        archi::kernels::fetch_blobs(src, n, dst, bytes, max_n, s);
    }
    archi_own::pcie_split_b70::GpuLayerGeom prepare_gpu_layer(int64_t layer, int cap) {
        const auto& lay = archi::kernels::cpu::expert_layout();
        const auto& f = lay.fmt[static_cast<size_t>(layer)];
        gpu_layout.emplace(archi::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff, f.up_type));
        return {f.n_embd, static_cast<int64_t>(lay.blob_bytes(layer)),
                archi::kernels::native_expert_scratch_bytes(cap, f.n_ff)};
    }
    void launch_gpu_experts(unsigned long long* ptr, int32_t* start, int32_t* cnt, int32_t* dst, int32_t* tok,
                            int cap, int max_entries, uint8_t* x, uint8_t* scr, float* out, Stream s) const {
        archi::kernels::native_expert_grouped(*gpu_layout, ptr, start, cnt, dst, tok, cap, max_entries, x, scr, out,
                                               s);
    }
    bool measure_cpu_expert_ms(int64_t n_layers, double& c0, double& c, int64_t& layer, std::string& why) const {
        return archi::core::measure_cpu_expert_ms(*d_mut, n_layers, c0, c, layer, why);
    }
};

}

void read_memory_rate_before(const ExpertDispatch& d, int64_t n_layers) {
    SplitOps ops{d};
    archi_own::pcie_split_b70::read_memory_rate_before(ops, n_layers, g_memory_rate_before);
}

bool measure_pcie_split(ExpertDispatch& d, int64_t n_layers, PcieSplitTimes& t, std::string& why) {
    SplitOps ops{d, &d};
    return archi_own::pcie_split_b70::measure_pcie_split(ops, n_layers, g_memory_rate_before, t, why);
}

}
