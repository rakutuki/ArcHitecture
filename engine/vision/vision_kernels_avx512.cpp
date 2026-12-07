// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// engine/vision/vision_kernels_avx512.cpp - ArcHitecture-H: the avx512 tier of the vision kernels. Compiled with the AVX-512 flag set; only called after a CPUID/XCR0 check.
#define ARCHI_VISION_ISA_NS isa_avx512
#include "vision/vision_kernels_simd_impl.hpp"

namespace archi::vision {

namespace {
const VisionIsaKernels kKernels = {"avx512", isa_avx512::kVecWidth, &isa_avx512::linear_forward_impl, &isa_avx512::mhsa_scratch_floats_impl,
                                    &isa_avx512::mhsa_full_forward_impl};
}

const VisionIsaKernels* vision_isa_kernels_avx512() { return &kKernels; }

}  // namespace archi::vision
