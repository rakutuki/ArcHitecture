// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

namespace archi::core {

enum class HitPhase { Launch, Combine };

using HitFn = void (*)(void* user, void* stream, HitPhase phase, const int32_t* ids, int64_t k);

}
