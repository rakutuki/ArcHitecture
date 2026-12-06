// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "runtime/aux_cpus_b70.hpp"

namespace archi::aux_cpus {
using archi::runtime::aux_cpus::LogicalCpu;
using archi::runtime::aux_cpus::parse_cpu_list;
using archi::runtime::aux_cpus::derive;
using archi::runtime::aux_cpus::restrict_list;
using archi::runtime::aux_cpus::Config;
using archi::runtime::aux_cpus::parse_spec;
using archi::runtime::aux_cpus::configure;
using archi::runtime::aux_cpus::note_owned_thread;
using archi::runtime::aux_cpus::sweep;
using archi::runtime::aux_cpus::pin_current_thread;
using archi::runtime::aux_cpus::restore;
using archi::runtime::aux_cpus::set_enabled;
using archi::runtime::aux_cpus::enabled;
using archi::runtime::aux_cpus::plan;
#ifdef __linux__
using archi::runtime::aux_cpus::read_topology;
#endif
using archi::runtime::aux_cpus::set_topology;
}
