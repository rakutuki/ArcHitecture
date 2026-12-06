// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#define STRATA_GGUF_MAIN_DISABLED 1
#include "archi/artifact/gguf_reader.hpp"
#include "weights/dequant_b70.hpp"

namespace archi {
using archi::weights::fp16_to_fp32;
using archi::weights::bf16_to_fp32;
using archi::weights::read_u16;
using archi::weights::kvalues_iq4nl;
using archi::weights::get_scale_min_k4;
using archi::weights::dequantize_q2_0;
using archi::weights::dequantize_q8_0;
using archi::weights::dequantize_q4_0;
using archi::weights::dequantize_q5_0;
using archi::weights::dequantize_q5_1;
using archi::weights::dequantize_iq4_nl;
using archi::weights::dequantize_q6_K;
using archi::weights::dequantize_q4_K;
using archi::weights::dequantize_q5_K;
using archi::weights::dequantize_q3_K;
using archi::weights::dequantize_iq4_xs;
using archi::weights::dequantize_f32;
using archi::weights::dequantize_f16;
using archi::weights::dequantize_bf16;

}
