// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
#pragma once
// CPU kernels of the vision tower: resident thread pool, F32/F16/Q8_0 linear layers (AVX-512 / AVX-VNNI / AVX2 / scalar),
// LayerNorm, GELU(tanh), 2D vision RoPE and an online-softmax tiled full self-attention.  Header-only API.
//
// ArcHitecture-H: when ARCHI_VISION_DISPATCH_LINKED is defined (the build links archi_vision_kernels) linear_forward and
// mhsa_full_forward select the ISA tier at run time (engine/vision/vision_dispatch.*).  Otherwise the SIMD core
// (vision_kernels_simd_impl.hpp) is compiled inline for the compile-time ISA of the including TU, exactly as before.

#include "vision_kernels_common.hpp"

// The SIMD core for the compile-time ISA of this TU (in dispatch builds only the SIMD helper names below are used).
#define ARCHI_VISION_ISA_NS native
#include "vision_kernels_simd_impl.hpp"
#undef ARCHI_VISION_ISA_NS

#if defined(ARCHI_VISION_DISPATCH_LINKED)
#include "vision/vision_dispatch.hpp"
#endif

namespace archi::vision {

namespace detail {
// The SIMD helpers of the compile-time ISA (tests and the non-dispatch build use them directly).
using native::isa_detail::kVW;
using native::isa_detail::vf;
using native::isa_detail::vzero;
using native::isa_detail::vset1;
using native::isa_detail::vload;
using native::isa_detail::vstore;
using native::isa_detail::vmul;
using native::isa_detail::vfma;
using native::isa_detail::vhsum;
using native::isa_detail::vload_f16;
using native::isa_detail::vsub;
using native::isa_detail::vmax;
using native::isa_detail::vhmax;
using native::isa_detail::vexp_f32;
} // namespace detail

// Y[t, o] = sum_i W[o, i] * X[t, i] + bias[o].  W is GGUF [in_dim, out_dim] (row o holds in_dim contiguous
// elements).  type: 0 = F32, 1 = F16, 8 = Q8_0 (activations are quantised to Q8_0 on the fly, see dot_q8q).
// Returns false for an unsupported type / geometry.
inline bool linear_forward(ThreadPool& pool, const void* W, int type, int64_t in_dim, int64_t out_dim, const float* X,
                           int64_t n_tokens, const float* bias, float* Y) {
#if defined(ARCHI_VISION_DISPATCH_LINKED)
    return linear_forward_dispatch(pool, W, type, in_dim, out_dim, X, n_tokens, bias, Y);
#else
    return linear_forward_driver(&native::linear_forward_impl, pool, W, type, in_dim, out_dim, X, n_tokens, bias, Y);
#endif
}

// qkv [n_pos, 3 * n_embd] = per token [Q | K | V]; attn_out [n_pos, n_embd]; rope may be nullptr.
// scratch holds head-major Q (pre-scaled by 1/sqrt(d_head)), K transposed in 64-key tiles, and zero padded V; it is
// resized as needed and can be reused between calls.
inline bool mhsa_full_forward(ThreadPool& pool, const float* qkv, int64_t n_pos, int n_head, int d_head,
                              const VisionRopeCache* rope, float* attn_out, std::vector<float>& scratch) {
#if defined(ARCHI_VISION_DISPATCH_LINKED)
    return mhsa_full_forward_dispatch(pool, qkv, n_pos, n_head, d_head, rope, attn_out, scratch);
#else
    return mhsa_full_forward_driver(&native::mhsa_scratch_floats_impl, &native::mhsa_full_forward_impl, pool, qkv, n_pos,
                                    n_head, d_head, rope, attn_out, scratch);
#endif
}

} // namespace archi::vision
