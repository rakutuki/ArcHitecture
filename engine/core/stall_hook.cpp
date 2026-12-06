// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/core/stall_hook.hpp"

#include "runtime/watchdog_b70.hpp"

#include <utility>

namespace archi::core {
void register_stall_hook(std::function<void()> fn) { archi_own::watchdog_b70::register_stall_hook(std::move(fn)); }
void run_stall_hook() { archi_own::watchdog_b70::run_stall_hook(); }
}
