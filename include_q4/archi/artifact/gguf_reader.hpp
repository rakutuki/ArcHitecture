// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
//
// include_q4/archi/artifact/gguf_reader.hpp - Wave 3b: Q4 (Qwen4-35B-A3B) GGUF reader & architecture guard overlay.
#pragma once

#include "archi/artifact/gguf_split.hpp"
#include "weights/gguf_reader_q4.hpp"

namespace archi {
using archi::weights::ggml_type_name;
using archi::weights::block_geometry;
using archi::weights::TensorInfo;
using archi::weights::Cursor;
using archi::weights::MetaType;
using archi::weights::MetaValue;
using archi::weights::read_value;
using archi::weights::GgufFile;
using Qwen4ExpGuard = archi::weights::Qwen4ExpGuardQ4;
inline std::string check_architecture(const GgufFile& g, const Qwen4ExpGuard& want = {}) {
    return archi::weights::check_architecture_q4(g, want);
}
using archi::weights::tensor_payload_bytes;
using archi::weights::GgufModel;
}  // namespace archi
