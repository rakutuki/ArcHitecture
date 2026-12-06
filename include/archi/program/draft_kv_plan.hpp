// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdlib>

#include "runtime/host_iface_helpers_b70.hpp"

namespace archi::program::draft_kv {

inline bool split_env_on(const char* value) { return archi::runtime::draft_kv_split_env_on(value); }

using Plan = archi::runtime::DraftKvPlan;

inline Plan plan(bool use_mtp, bool multi_gpu, bool split_env, bool has_native_embed) {
    return archi::runtime::draft_kv_plan(use_mtp, multi_gpu, split_env, has_native_embed);
}

}
