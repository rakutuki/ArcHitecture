// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// engine/vision/vision_kernels_avx2.cpp - ArcHitecture-H: the avx2 tier of the vision kernels. Compiled with x86-64-v3 only; no AVX-VNNI / AVX-512 instruction can appear.
#define ARCHI_VISION_FORCE_AVX2_ONLY 1
#define ARCHI_VISION_ISA_NS isa_avx2
#include "vision/vision_kernels_simd_impl.hpp"

namespace archi::vision {

namespace {
const VisionIsaKernels kKernels = {"avx2", isa_avx2::kVecWidth, &isa_avx2::linear_forward_impl, &isa_avx2::mhsa_scratch_floats_impl,
                                    &isa_avx2::mhsa_full_forward_impl};
}

const VisionIsaKernels* vision_isa_kernels_avx2() { return &kKernels; }

}  // namespace archi::vision
