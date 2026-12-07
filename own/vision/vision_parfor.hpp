// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/vision/vision_parfor.hpp - ArcHitecture-H: a type-erased parallel_for handle.  The per-ISA vision kernel TUs
// (AVX2 / AVX-VNNI / AVX-512) receive the thread pool only through this plain struct, so they never instantiate the
// pool's inline members (a COMDAT copy built with AVX-512 flags could otherwise be picked by the linker for a CPU
// without AVX-512).
#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace archi::vision {

struct ParForRef {
    void* ctx = nullptr;
    void (*run)(void* ctx, int64_t begin, int64_t end, void (*body)(void*, int64_t), void* body_ctx) = nullptr;

    // fn(int64_t index) for every index in [begin, end).
    template <class Fn> void operator()(int64_t begin, int64_t end, Fn&& fn) const {
        using F = std::remove_reference_t<Fn>;
        run(ctx, begin, end, [](void* c, int64_t i) { (*static_cast<F*>(c))(i); },
            const_cast<void*>(static_cast<const void*>(&fn)));
    }
};

// ---- the interface between the dispatcher and the per-ISA kernel TUs (plain function pointers) ---------------------
// Y = X W^T + bias tiled over rows.  xq / xrow: the quantised activations (type 8 only).
using LinearKernelFn = void (*)(const ParForRef& pf, const void* W, int type, int64_t in_dim, int64_t out_dim, const float* X,
                                int64_t n_tokens, const float* bias, float* Y, const uint8_t* xq, int64_t xrow, size_t row_bytes);
// Float count of the attention scratch (depends on the vector width of the ISA).
using MhsaScratchFn = size_t (*)(int64_t n_pos, int n_head, int d_head);
using MhsaKernelFn = void (*)(const ParForRef& pf, const float* qkv, int64_t n_pos, int n_head, int d_head, const float* rope_cos,
                              const float* rope_sin, float* attn_out, float* scratch);

/// The kernels of one ISA (function pointers into that ISA's TU).
struct VisionIsaKernels {
    const char* name;
    int vec_width;
    LinearKernelFn linear;
    MhsaScratchFn mhsa_scratch;
    MhsaKernelFn mhsa;
};

// Defined by the per-ISA TUs.  The AVX-VNNI one only when the compiler supports it (ARCHI_VISION_HAVE_AVXVNNI).
const VisionIsaKernels* vision_isa_kernels_avx2();
const VisionIsaKernels* vision_isa_kernels_avxvnni();   // nullptr when not built
const VisionIsaKernels* vision_isa_kernels_avx512();

}  // namespace archi::vision
