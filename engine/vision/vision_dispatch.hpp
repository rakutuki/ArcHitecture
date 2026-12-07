// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// engine/vision/vision_dispatch.hpp - ArcHitecture-H: run-time ISA selection of the vision tower's CPU kernels.
//   Tier 1 avx512  : AVX-512 F + BW + VL + VNNI (Zen 4/5, Xeon)            vision_kernels_avx512.cpp
//   Tier 2 avxvnni : AVX2 + AVX-VNNI, no AVX-512 (Core Ultra 258V etc.)     vision_kernels_avxvnni.cpp
//   Tier 3 avx2    : generic x86-64-v3 (AVX2 + FMA + F16C)                  vision_kernels_avx2.cpp
// Each tier is its own TU with exactly its own ISA flags.  STRATA_FORCE_AVX2=1 / ARCHI_FORCE_AVX2=1 select avx2,
// STRATA_NO_AVXVNNI=1 / ARCHI_NO_AVXVNNI=1 remove the avxvnni tier.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "vision/vision_kernels_common.hpp"

namespace archi::vision {

enum class VisionIsa { Avx2, AvxVnni, Avx512 };

/// The tier the CPU/OS/environment select.  Cached after the first call.
VisionIsa active_vision_isa();
/// "avx512" | "avxvnni" | "avx2".
const char* active_vision_isa_name();
const char* vision_isa_name(VisionIsa isa);
/// The tier is built into this binary AND the CPU/OS can run it (environment overrides ignored).
bool vision_isa_available(VisionIsa isa);
/// Forget the cached selection (the next active_vision_isa() re-reads the environment).  For tests.
void vision_isa_reset_for_test();

bool linear_forward_dispatch(ThreadPool& pool, const void* W, int type, int64_t in_dim, int64_t out_dim, const float* X,
                             int64_t n_tokens, const float* bias, float* Y);
bool mhsa_full_forward_dispatch(ThreadPool& pool, const float* qkv, int64_t n_pos, int n_head, int d_head,
                                const VisionRopeCache* rope, float* attn_out, std::vector<float>& scratch);

// A given tier, directly.  false for an unavailable tier (not built / CPU cannot run it) or unsupported geometry.
bool linear_forward_isa(VisionIsa isa, ThreadPool& pool, const void* W, int type, int64_t in_dim, int64_t out_dim,
                        const float* X, int64_t n_tokens, const float* bias, float* Y);
bool mhsa_full_forward_isa(VisionIsa isa, ThreadPool& pool, const float* qkv, int64_t n_pos, int n_head, int d_head,
                           const VisionRopeCache* rope, float* attn_out, std::vector<float>& scratch);

bool linear_forward_avx2(ThreadPool& pool, const void* W, int type, int64_t in_dim, int64_t out_dim, const float* X,
                         int64_t n_tokens, const float* bias, float* Y);
bool mhsa_full_forward_avx2(ThreadPool& pool, const float* qkv, int64_t n_pos, int n_head, int d_head,
                            const VisionRopeCache* rope, float* attn_out, std::vector<float>& scratch);
bool linear_forward_avxvnni(ThreadPool& pool, const void* W, int type, int64_t in_dim, int64_t out_dim, const float* X,
                            int64_t n_tokens, const float* bias, float* Y);
bool mhsa_full_forward_avxvnni(ThreadPool& pool, const float* qkv, int64_t n_pos, int n_head, int d_head,
                               const VisionRopeCache* rope, float* attn_out, std::vector<float>& scratch);
bool linear_forward_avx512(ThreadPool& pool, const void* W, int type, int64_t in_dim, int64_t out_dim, const float* X,
                           int64_t n_tokens, const float* bias, float* Y);
bool mhsa_full_forward_avx512(ThreadPool& pool, const float* qkv, int64_t n_pos, int n_head, int d_head,
                              const VisionRopeCache* rope, float* attn_out, std::vector<float>& scratch);

}  // namespace archi::vision
