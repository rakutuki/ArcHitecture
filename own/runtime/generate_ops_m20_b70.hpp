// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
// own/runtime/generate_ops_m20_b70.hpp - ArcHitecture Phase 20 Batch 1A: the strata-free vocabulary of the
// `generate` driver's Ops structs (src/program/generate.cpp).  Pure MIT, zero strata/.
// Namespace shorthands + the own-type aliases that every Ops/Api/Bind struct of the driver names; the engine-typed
// bindings (strata::...) stay in generate.cpp and are composed on top of this vocabulary.
#pragma once

#include "cli_bench_diag_b70.hpp"
#include "cli_options_b70.hpp"
#include "generate_ext_b70.hpp"
#include "generate_helpers_b70.hpp"
#include "generate_m19_b70.hpp"
#include "watchdog_b70.hpp"

namespace gh = archi_own::generate_helpers_b70;
namespace ge = archi_own::generate_ext_b70;
namespace wd = archi_own::watchdog_b70;
namespace cbd = archi_own::cli_bench_diag_b70;
namespace g19 = archi_own::generate_m19_b70;

using DumpFile = ge::DumpFile;
using Clock = ge::Clock;
using Options = archi_own::cli::Options;
using MemSample = wd::MemSample;
