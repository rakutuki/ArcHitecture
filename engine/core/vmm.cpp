// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/core/vmm.hpp"
#include "archi/core/gpu.hpp"

#include "memory/vmm_range_b70.hpp"
#include "runtime/generate_m17_b70.hpp"
#include "runtime/conv_misc_m20_b70.hpp"

namespace archi::core {
namespace {
namespace vmm = archi_own::vmm_range_b70;
struct GpuApi {
    ARCHI_FWD_EACH(, gpu, vmem_supported, vmem_granularity, vmem_reserve, vmem_free, vmem_new, vmem_attach, vmem_detach, vmem_delete)
};
using VmmOps = archi_own::conv_misc_m20_b70::VmmOpsT<GpuApi, VmmChunk, archi::gpu::VmemSegment>;
}

bool vmm_available() { return vmm::available<VmmOps>(); }
uint64_t vmm_granularity() { return vmm::granularity<VmmOps>(); }
bool vmm_large_pages() { return vmm::large_pages<VmmOps>(); }
VmmChunk vmm_chunk_new() { return vmm::chunk_new<VmmOps>(); }
void vmm_chunk_free(VmmChunk h) { vmm::chunk_free<VmmOps>(h); }

bool VmmRange::reserve(uint64_t bytes) { return vmm::range_reserve<VmmOps>(base_, h_, bytes); }
void VmmRange::release() { vmm::range_release<VmmOps>(base_, h_); }
int64_t VmmRange::mapped_count() const { return vmm::range_mapped_count(h_); }
bool VmmRange::map_one(int64_t i, VmmChunk h) { return vmm::range_map_one<VmmOps>(base_, h_, i, h); }
bool VmmRange::set_access(int64_t, int64_t) { return true; }
bool VmmRange::commit_run(int64_t lo, int64_t hi) {
    return vmm::range_commit_run<VmmOps>(base_, h_, lo, hi, [this](int64_t a, int64_t b) { return set_access(a, b); });
}
VmmChunk VmmRange::unmap(int64_t i) { return vmm::range_unmap<VmmOps>(base_, h_, i); }

}
