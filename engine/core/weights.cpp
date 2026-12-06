// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/core/weights.hpp"
#include "archi/core/gpu.hpp"
#include "archi/platform/memory.hpp"
#include "memory/startup_staging_pool_b70.hpp"
#include "memory/weight_table_b70.hpp"
#include "runtime/core_adapters_m19_b70.hpp"
#include "runtime/core_adapters_m20_b70.hpp"
#include "runtime/generate_m17_b70.hpp"

namespace archi::core {
namespace {

namespace wt = archi_own::weight_table_b70;
namespace ca19 = archi_own::core_adapters_m19_b70;

ARCHI_DEFINE_GPU_XFER_API(GpuApi, archi::gpu);

struct AdviseApi {
    static void advise(int fd, uint64_t off, uint64_t bytes) {
#if !defined(_WIN32)
        archi::platform::advise_willneed(fd, off, bytes);
#else
        (void) fd; (void) off; (void) bytes;
#endif
    }
};

wt::WeightMemOps weight_ops() { return ca19::make_weight_mem_ops<wt::WeightMemOps, archi::gpu::Event, GpuApi, AdviseApi>(); }

}

bool WeightTable::pool_bytes(const std::string& pack_dir, uint64_t& out, std::string& err, const std::set<std::string>* skip) {
    return wt::pool_bytes(pack_dir, out, err, skip);
}

bool WeightTable::index_code_bits(const std::string& pack_dir, const std::string& name, int& code_bits, std::string& err) {
    return wt::index_code_bits(pack_dir, name, code_bits, err);
}

bool WeightTable::load(const std::string& pack_dir, void* arena_base, uint64_t arena_bytes, std::string& err,
                       const std::set<std::string>* skip,
                       const archi_own::startup_staging_pool_b70::BorrowedStagingView* staging,
                       bool skip_final_device_sync) {
    std::vector<wt::TableEntry> entries;
    wt::LoadStats st;
    const bool ok = (staging != nullptr || skip_final_device_sync)
                        ? wt::load(pack_dir, arena_base, arena_bytes, err, skip, weight_ops(), entries, st,
                                   ca19::build_weight_load_options<wt::LoadOptions>(staging, skip_final_device_sync))
                        : wt::load(pack_dir, arena_base, arena_bytes, err, skip, weight_ops(), entries, st);
    ca19::apply_weight_load_result<WeightRef, WeightKind>(
        st, entries, arena_base, table_, report_,
        [](const wt::TableEntry& e, const uint8_t* base) { return wt::make_weight_ref<WeightRef, WeightKind>(e, base); });
    return ok;
}

const WeightRef* WeightTable::find(const std::string& name) const { return ca19::find_weight_ref(table_, name); }

}
