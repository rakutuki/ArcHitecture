// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <functional>

namespace archi::core {

void register_stall_hook(std::function<void()> fn);
void run_stall_hook();

}
