// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
// own/memory/expert_source_m20_b70.hpp - ArcHitecture Phase 20 Batch 1A: umbrella + definition helpers for
// src/core/expert_source.cpp.  Pure MIT, zero strata/.
//   FileTier / ft_ref / cx_ref     the opaque FileExpertSource tier / complement-exchange handles, typed
//   ARCHI_DEF_FWD                  defines a free function that only forwards to an own/ function
//   ARCHI_FES_BIND / ARCHI_ARENA_REFS
//                                  member-function prologues that bind a FileExpertSource / ArenaExpertSource's
//                                  fields to the own/ driver's reference bundles (expanded inside the member)
#pragma once

#include "arena_source_driver_b70.hpp"
#include "expert_source_m19_b70.hpp"
#include "host_arena_pager.hpp"
#include "../runtime/ctrl_glue_m20_b70.hpp"
#include "../runtime/generate_m17_b70.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace archi_own::expert_source_m20_b70 {

namespace cg = archi_own::ctrl_glue_m20_b70;

using FileTier = expert_source_ext_b70::FileTierState<file_expert_source_b70::IoStats, file_expert_source_b70::DecodeGate,
                                                      file_expert_source_b70::StageRing, expert_dispatch_b70::IoPrefetchQueue>;
inline FileTier& ft_ref(void* p) { return *static_cast<FileTier*>(p); }
inline expert_source_b70::ComplementExchangeCore& cx_ref(void* p) { return *static_cast<expert_source_b70::ComplementExchangeCore*>(p); }
inline const expert_source_b70::ComplementExchangeCore& cx_ref(const void* p) {
    return *static_cast<const expert_source_b70::ComplementExchangeCore*>(p);
}

} // namespace archi_own::expert_source_m20_b70

// ret name params { return target args; }   (params / args are parenthesised lists)
#define ARCHI_DEF_FWD(ret, name, params, args, target) ret name params { return target args; }

// Declares R (the TierRefs bundle) and O (the FesOps) over the FileExpertSource `SELF`.  PLAT / LAYOUT are the
// caller's platform-op and layout-source types; `Fill` and `Map` are FileExpertSource's own member types.
#define ARCHI_FES_BIND(R, O, SELF, PLAT, LAYOUT) \
    FileExpertSource& R##_self = (SELF); \
    const auto R##_rd = [&](const Fill* f, size_t n) { return R##_self.read_direct(f, n); }; \
    [[maybe_unused]] const archi_own::expert_source_m19_b70::FesOpsT<Fill, decltype(R##_rd), PLAT, LAYOUT> O{R##_rd}; \
    archi_own::expert_source_driver_b70::TierRefs<archi_own::expert_source_b70::ComplementExchangeCore, \
                                                  archi_own::expert_dispatch_b70::IoPrefetchQueue, Map> R{ \
        archi_own::expert_source_m20_b70::cx_ref(R##_self.cx_), archi_own::expert_source_m20_b70::ft_ref(R##_self.ft_).io, \
        archi_own::expert_source_m20_b70::ft_ref(R##_self.ft_).gate, archi_own::expert_source_m20_b70::ft_ref(R##_self.ft_).ring, \
        archi_own::expert_source_m20_b70::ft_ref(R##_self.ft_).queue, R##_self.paths_, R##_self.direct_, R##_self.role_file_, \
        R##_self.maps_, R##_self.role_ptr_, R##_self.role_bytes_, R##_self.zc_keys_, R##_self.zc_count_, R##_self.io_pf_, \
        R##_self.io_fill_, R##_self.io_ahead_, R##_self.io_stats_, R##_self.io_threads_, R##_self.io_workers_, \
        R##_self.pf_mark_, R##_self.io_fds_, R##_self.bin_path_, R##_self.fetch_threads_, R##_self.file_blob_bytes_, \
        R##_self.file_us_, R##_self.file_read_bytes_, R##_self.warm_stamp_, R##_self.warm_hits_, \
        R##_self.warm_count_, R##_self.ram_reads_, R##_self.file_reads_, R##_self.reads_, R##_self.blobs_, \
        R##_self.fd_, R##_self.base_, R##_self.n_layers_, R##_self.n_expert_, R##_self.mapped_bytes_, \
        R##_self.layer_offsets_, R##_self.layer_blob_bytes_}

// Declares R (the ArenaRefs bundle) over the ArenaExpertSource `SELF`.
#define ARCHI_ARENA_REFS(R, SELF) \
    ArenaExpertSource& R##_s = (SELF); \
    archi_own::expert_source_adapter_b70::ArenaRefs R{R##_s.map_, R##_s.map_bytes_, R##_s.own_pager_, R##_s.arena_, \
                                                      R##_s.base_, R##_s.blobs_, R##_s.n_expert_, R##_s.reads_, \
                                                      R##_s.pinned_bytes_, R##_s.dev_slice_, R##_s.slice_bytes_}
