// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// include_q4/archi/ngram/ngram.hpp - Wave 3b (Package B3): the path the task names for the Q4 n-gram / PLE override.
//
// The original header lives at include/archi/kernels/ngram.hpp (include/archi/ngram/ holds only ple_reader.hpp), so the override that
// the engine's `#include "archi/kernels/ngram.hpp"` actually reaches is include_q4/archi/kernels/ngram.hpp.  This file forwards to it:
// `archi::kernels::{PleConsts, PleTable (with set_consts), PleTableCore, ple_consts_from_gguf, ngram_rows, ...}` over the
// `archi::kernels::q4` symbols of own/q4/kernels/ngram_ple_q4.hpp.
#pragma once

#include "../kernels/ngram.hpp"
