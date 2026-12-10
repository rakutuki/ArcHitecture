// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "kernels/kernel_iface_helpers_b70.hpp"

namespace archi::kernels {

struct SamplerParams {
    int top_k = 20;
    float top_p = 0.95f;
    float min_p = 0.0f;
    float temperature = 1.0f;
    int min_keep = 1;
    int penalty_last_n = 0;
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
    uint64_t seed = 0;
    uint64_t counter = 0;
    bool greedy = false;
    const float* logit_bias = nullptr;
    bool gumbel = false;
    float bias_scale = 1.0f;
    const uint32_t* ctx_bias_mask = nullptr;
    float           ctx_bias_scale = 0.0f;
    uint32_t        ctx_prev_ja_mask = 0u;
    float           top_nsigma = -1.0f;   // Top-n-sigma cut on the raw-logit std (<= 0: off, bit-identical to the old path)
};

void sample_tokens(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                   const SamplerParams& p, int* out, void* stream);

void sample_greedy_prob_map(const float* logits, int n_rows, int n_vocab, const int32_t* sub_to_id, int32_t* ids_out,
                            float* probs_out, void* stream);

void sample_greedy_prob_map_biased(const float* logits, int n_rows, int n_vocab, const int32_t* sub_to_id,
                                   const float* logit_bias, const float* bias_scale_ptr,
                                   int32_t* ids_out, float* probs_out, void* stream);

size_t coupled_draft_scratch_bytes(int nv);

void coupled_draft_stage(const SamplerParams* mapped_params, const int32_t* mapped_hist, SamplerParams* params,
                         int32_t* ring, int cap, void* stream);

void coupled_draft_sample(float* logits, int nv, const int32_t* sub_to_id, const int32_t* id_to_sub, int id_vocab,
                          const SamplerParams* params, int32_t* ring, int cap, int j, const int32_t* step_rec,
                          void* scratch, int32_t* out_id, float* out_prob, void* stream);


// Wave 4a (MTP x Language Guard): the draft samplers with a run-time "previous token is JA-ending" decision.
// `ends_ja_mask`: host-mapped USM bitset [ceil(id_vocab/32)] of JA-ending ids; `prev_tok_dev[*prev_row_idx_dev]` (index 0 when
// prev_row_idx_dev is null) is the token before the drafted one.  `*ctx_bias_scale_ptr` is read at run time.
void sample_greedy_prob_map_biased_ctx(const float* logits, int n_rows, int n_vocab, const int32_t* sub_to_id,
                                       const float* logit_bias, const float* bias_scale_ptr, const uint32_t* ctx_bias_mask,
                                       const float* ctx_bias_scale_ptr, const uint32_t* ends_ja_mask, const int32_t* prev_tok_dev,
                                       const int32_t* prev_row_idx_dev, int id_vocab, int32_t* ids_out, float* probs_out,
                                       void* stream);

void coupled_draft_sample_ctx(float* logits, int nv, const int32_t* sub_to_id, const int32_t* id_to_sub, int id_vocab,
                              const SamplerParams* params, int32_t* ring, int cap, int j, const int32_t* step_rec, void* scratch,
                              const uint32_t* ends_ja_mask, const int32_t* prev_tok_dev, const int32_t* prev_row_idx_dev,
                              int32_t* out_id, float* out_prob, void* stream);


}
