// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once
#include <cstdint>

namespace archi::kernels {

void native_router_set_enabled(bool enabled);
bool native_router_enabled();

int router_own_mode();
void router_own_override(int mode);

void native_router_top10(const float* logits, int32_t* ids, float* weights, void* stream);

void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream);

void native_router_top10_publish(const float* logits, int32_t* ids, float* weights, int n_tok, const float* x,
                                 int64_t n_x, float* x_out, int32_t* ids_out, float* weights_out, uint32_t* d_seq,
                                 void* stream);

void route_prior_top10(const float* logits, const int32_t* res_layer, float lambda, int32_t* ids, float* weights,
                       int n_tok, void* stream);

void native_router_top10_prior_publish(const float* logits, const int32_t* res_layer, float lambda, int32_t* ids,
                                       float* weights, int n_tok, const float* x, int64_t n_x, float* x_out,
                                       int32_t* ids_out, float* weights_out, uint32_t* d_seq, void* stream);

void native_router_top10_prior_publish2(const float* logits, const int32_t* res_layer, float lambda, int32_t* ids,
                                        float* weights, int n_tok, const float* x, int64_t n_x, float* x_out,
                                        int32_t* ids_out, float* weights_out, uint32_t* d_seq, uint32_t* d_ctr, void* stream);
void native_route_resident(const float* logits, int32_t* ids, float* weights, const int32_t* res_layer, int n_tok,
                           float margin, int rank_lo, int rank_hi, unsigned long long* stats, void* stream);
}
