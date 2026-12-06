// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/sampler.hpp"
#include "archi/core/runtime.hpp"
#include "archi/core/coupled_draft.hpp"
#include "kernels/xe_orch_sampler_b70.hpp"
namespace archi::kernels {
namespace ox = ::own::xe_orch::sampler;
using OP = ::own::sampler_b70::Params;
static_assert(sizeof(OP) == sizeof(SamplerParams) && offsetof(OP, top_k) == offsetof(SamplerParams, top_k) &&
              offsetof(OP, temperature) == offsetof(SamplerParams, temperature) && offsetof(OP, seed) == offsetof(SamplerParams, seed) &&
              offsetof(OP, counter) == offsetof(SamplerParams, counter) && offsetof(OP, logit_bias) == offsetof(SamplerParams, logit_bias) &&
              offsetof(OP, gumbel) == offsetof(SamplerParams, gumbel) &&
              offsetof(OP, bias_scale) == offsetof(SamplerParams, bias_scale), "sampler_b70::Params layout drifted from SamplerParams");
namespace { sycl::queue& Q(void* s) { return core::Runtime::get().stream(s); } }
void sample_tokens(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len, const SamplerParams& p_in, int* out, void* stream) {
    ox::sample_tokens(Q(stream), stream, logits, n_tokens, n_vocab, history, history_len, p_in, out);
}
void sample_greedy_prob_map(const float* logits, int n_rows, int n_vocab, const int32_t* sub_to_id, int32_t* ids_out, float* probs_out, void* stream) {
    ox::sample_greedy_prob_map(Q(stream), stream, logits, n_rows, n_vocab, sub_to_id, ids_out, probs_out);
}
void sample_greedy_prob_map_biased(const float* logits, int n_rows, int n_vocab, const int32_t* sub_to_id,
                                   const float* logit_bias, const float* bias_scale_ptr,
                                   int32_t* ids_out, float* probs_out, void* stream) {
    ox::sample_greedy_prob_map_biased(Q(stream), stream, logits, n_rows, n_vocab, sub_to_id, logit_bias, bias_scale_ptr, ids_out, probs_out);
}
size_t coupled_draft_scratch_bytes(int nv) { return ox::coupled_draft_scratch_bytes(nv); }
void coupled_draft_stage(const SamplerParams* mapped_params, const int32_t* mapped_hist, SamplerParams* params, int32_t* ring, int cap, void* stream) {
    ox::coupled_draft_stage(Q(stream), mapped_params, mapped_hist, params, ring, cap);
}
void coupled_draft_sample(float* logits, int nv, const int32_t* sub_to_id, const int32_t* id_to_sub, int id_vocab, const SamplerParams* params,
                          int32_t* ring, int cap, int j, const int32_t* step_rec, void* scratch, int32_t* out_id, float* out_prob, void* stream) {
    ox::coupled_draft_sample(Q(stream), logits, nv, sub_to_id, id_to_sub, id_vocab, params, ring, cap, j, step_rec, scratch, out_id, out_prob);
}
}
