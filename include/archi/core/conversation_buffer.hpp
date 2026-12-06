// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "archi/core/progress.hpp"
#include "runtime/conversation_buffer_b70.hpp"

namespace archi::core {
using archi::runtime::ConversationBuffer;

inline const bool conversation_buffer_beat_installed = archi::runtime::conversation_buffer_set_beat(&progress_beat);
}
