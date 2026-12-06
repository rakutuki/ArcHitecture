// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
#pragma once

#include "conv_state_m17_b70.hpp"

#include <utility>
#include <vector>

namespace archi_own::conv_state_m19 {

namespace cm = archi_own::conv_state_m17;

template <class GpuOpsT, class GetDevFn, class SetDevFn, class RestoreDevFn>
inline GpuOpsT make_split_ops(GpuOpsT ops, GetDevFn&& get_dev, SetDevFn&& set_dev, RestoreDevFn&& restore_dev) {
    ops.enter_device = [get_dev = std::forward<GetDevFn>(get_dev),
                        set_dev = std::forward<SetDevFn>(set_dev)](int device) {
        const int previous = get_dev();
        if (device >= 0) set_dev(device);
        return previous;
    };
    ops.leave_device = [restore_dev = std::forward<RestoreDevFn>(restore_dev)](int previous) {
        restore_dev(previous);
    };
    return ops;
}

template <class DstT, class SrcT>
inline DstT copy_state_sizes(const SrcT& s) {
    return DstT{s.gdn, s.ple, s.tail, s.dead, s.block_pos};
}

template <class LimitsT, class DescT>
inline void apply_read_limits(LimitsT& limits, DescT&& d) {
    limits.max_tokens = d.max_tokens;
    limits.max_checkpoints = d.max_checkpoints;
    limits.max_kv_layers = d.max_kv_layers;
    limits.geometry = d.geometry;
    limits.layer_range = d.layer_range;
    limits.max_state_bytes = d.max_state_bytes;
    limits.max_kv_bytes = std::move(d.max_kv_bytes);
}

template <class SourceT, class DescT, class RunFn>
inline bool collect_snapshot_sources(std::vector<SourceT>& sources, RunFn&& run_sources) {
    std::vector<DescT> made;
    if (!run_sources(made)) return false;
    sources = cm::make_sources<SourceT>(made);
    return true;
}

template <class RunFn, class SyncFn>
inline bool restore_bool_and_sync(RunFn&& run_restore, SyncFn&& sync_fn) {
    const bool ok = run_restore();
    if (ok) sync_fn();
    return ok;
}

template <class RestoreT, class RunFn, class SyncFn>
inline RestoreT restore_and_sync(RunFn&& run_restore, RestoreT restored_val, SyncFn&& sync_fn) {
    const RestoreT r = run_restore();
    if (r == restored_val) sync_fn();
    return r;
}

template <class RestoreT, class StageT, class OpsT, class RunFn, class SyncStageFn>
inline RestoreT split_restore_and_sync(RunFn&& run_restore, RestoreT restored_val,
                                       const std::vector<StageT>& stages, const OpsT& ops,
                                       SyncStageFn&& sync_stage_fn) {
    const RestoreT r = run_restore();
    if (r == restored_val) {
        for (const auto& stage : stages) {
            if (!stage.session) continue;
            const int previous = ops.enter_device(stage.device);
            sync_stage_fn(*stage.session);
            ops.leave_device(previous);
        }
    }
    return r;
}

} // namespace archi_own::conv_state_m19
