// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// engine/vision/vision_kernels_avxvnni.cpp - ArcHitecture-H: the avxvnni tier of the vision kernels. Compiled with x86-64-v3 + -mavxvnni; no AVX-512.
#define ARCHI_VISION_ISA_NS isa_avxvnni
#include "vision/vision_kernels_simd_impl.hpp"

namespace archi::vision {

namespace {
const VisionIsaKernels kKernels = {"avxvnni", isa_avxvnni::kVecWidth, &isa_avxvnni::linear_forward_impl, &isa_avxvnni::mhsa_scratch_floats_impl,
                                    &isa_avxvnni::mhsa_full_forward_impl};
}

const VisionIsaKernels* vision_isa_kernels_avxvnni() { return &kKernels; }

}  // namespace archi::vision
