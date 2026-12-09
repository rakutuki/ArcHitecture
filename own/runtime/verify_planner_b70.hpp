// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
#pragma once

#include <algorithm>
#include "runtime/env_b70.hpp"
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace archi_own::verify_planner_b70 {

inline constexpr int kVerifyProfPer = 36;
inline constexpr uint64_t kInvalidArenaOffset = UINT64_MAX;

// -----------------------------------------------------------------------------
// 1. Bump allocator & VerifyGeometry
// -----------------------------------------------------------------------------

struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;

    template <typename T>
    T* take(uint64_t n) {
        T* p = base ? reinterpret_cast<T*>(base + used) : nullptr;
        used += (n * sizeof(T) + 255ull) & ~255ull;
        return p;
    }

    uint64_t take_offset(uint64_t elem_size, uint64_t n) {
        const uint64_t off = used;
        used += (n * elem_size + 255ull) & ~255ull;
        return off;
    }
};

struct VerifyGeometry {
    int64_t n_embd = 0;
    int64_t hc = 0;
    int64_t hc_lr = 0;
    int64_t ssm_conv_channels = 0;
    int64_t ssm_value_dim = 0;
    int64_t ssm_v_heads = 0;
    int64_t n_head = 0;
    int64_t head_dim = 0;
    int64_t n_head_kv = 0;
    int64_t idx_q_heads = 0;
    int64_t idx_key_dim = 0;
    int64_t n_gdn_layers = 0;
    int64_t n_qsa_layers = 0;
    int64_t n_layers = 0;
    int64_t n_expert = 0;
    int64_t n_ff = 0;
    int64_t n_vocab = 0;
};

// -----------------------------------------------------------------------------
// 2. VerifyArenaLayout & compute_verify_arena_layout (L350-450 & init_slots)
// -----------------------------------------------------------------------------

struct VerifyArenaOps {
    int64_t (*qsa_selection_width)(int64_t topk_max_cells, const VerifyGeometry& g, int64_t idx_block, void* ctx) = nullptr;
    int64_t (*qsa_decode_attn_scratch_floats)(int64_t cap, const VerifyGeometry& g, int64_t idx_block, void* ctx) = nullptr;
    uint64_t (*native_q8_1_bytes)(int max_in, int T, void* ctx) = nullptr;
    uint64_t (*moe_hit_grouped_scratch_bytes)(int64_t tk, int64_t n_embd, int64_t n_ff, void* ctx) = nullptr;
    uint64_t (*native_expert_scratch_bytes)(int64_t tk, int64_t n_ff, void* ctx) = nullptr;
    void* ctx = nullptr;
};

struct VerifyArenaParams {
    int64_t k = 0;
    int64_t n_vocab = 0;
    int64_t qsa_max_cells = 0;
    int64_t idx_block = 0;
    int64_t cap = 0;
    int64_t max_blocks = 0;
    int64_t attn_scratch_floats = -1;
    uint64_t xq_bytes = 0;
    uint64_t moe_hit_scratch_bytes = 0;
    uint64_t nat_expert_scratch_bytes = 0;
    uint64_t max_blob = 0;
    bool had_gu_any = false;
    int64_t k_step_count = 0;
    int64_t verify_max_t = 0;
    int64_t nonfinite_blocks = 0;
    int64_t ng_hist = 0;
    int64_t ng_hc_dim = 0;
    int64_t staging_blobs = 0;
    int64_t topk_max_cells = 0;
    int n_slots = 1;
    int n_prof_per = kVerifyProfPer;
};

struct VerifyArenaLayout {
    // Configuration / derived QSA metrics
    int max_t = 0;
    bool has_native_head = false;
    bool has_ple = false;
    bool had_gu_any = false;
    int64_t cap = 0;
    int64_t max_blocks = 0;
    int64_t attn_scratch_floats = 0;
    int max_in = 0;

    // Mapped staging buffer byte sizes (L361-377)
    size_t tok_bytes = 0;
    size_t step_bytes = 0;
    size_t pos_bytes = 0;
    size_t commit_bytes = 0;
    size_t ple_bytes = 0;
    size_t out_bytes = 0;
    size_t nf_bytes = 0;
    size_t x_bytes = 0;
    size_t ids_bytes = 0;
    size_t route_bytes = 0;
    size_t w_bytes = 0;
    size_t seq_bytes = 0;
    size_t flag_bytes = 0;
    size_t flagA_bytes = 0;
    size_t flagB_bytes = 0;
    size_t ymiss_bytes = 0;

    // Mapped GPU plan layout (L380-400)
    int64_t plan_cap = 0;
    int64_t plan_i32_before_pad = 0;
    int64_t plan_ptr_off_i32 = 0;
    int64_t plan_i32 = 0;
    size_t plan_bytes = 0;

    // init_slots mapped batch commit layout (L2095-2120, L2326-2334, L2435-2448)
    int n_slots = 1;
    int64_t commitb_stride_i32 = 0;
    int64_t commitb_i32 = 0;
    size_t commitb_bytes = 0;
    size_t commitb_bytes_padded16 = 0;

    // Profiling buffer sizing (L463)
    size_t prof_elems = 0;
    size_t prof_bytes = 0;

    // Device arena byte offsets in exact carve(b) order (L410-446)
    uint64_t off_tok = 0;
    uint64_t off_step = 0;
    uint64_t off_pos = 0;
    uint64_t off_commit = 0;
    uint64_t off_ple = 0;
    uint64_t off_emb = 0;
    uint64_t off_R = 0;
    uint64_t off_mixed = 0;
    uint64_t off_bo = 0;
    uint64_t off_inj = 0;
    uint64_t off_inj2 = 0;
    uint64_t off_lo = 0;
    uint64_t off_rs = 0;
    uint64_t off_xn = 0;
    uint64_t off_xq = 0;
    uint64_t off_qkv_L = 0;
    uint64_t off_h_L = 0;
    uint64_t off_gate_L = 0;
    uint64_t off_beta_L = 0;
    uint64_t off_z = 0;
    uint64_t off_y = 0;
    uint64_t off_y_dummy = 0;
    uint64_t off_qfull = 0;
    uint64_t off_qcur = 0;
    uint64_t off_kcur = 0;
    uint64_t off_vcur = 0;
    uint64_t off_idx_raw_L = 0;
    uint64_t off_qidx = 0;
    uint64_t off_scores = 0;
    uint64_t off_sel = 0;
    uint64_t off_attn = 0;
    uint64_t off_attn32 = 0;
    uint64_t off_attn_scratch = 0;
    uint64_t off_tail_snap = 0;
    uint64_t off_logits = 0;
    uint64_t off_w = 0;
    uint64_t off_ids = 0;
    uint64_t off_shared = 0;
    uint64_t off_parts = 0;
    uint64_t off_hit_out = 0;
    uint64_t off_hit_slot = 0;
    uint64_t off_hit_dst = 0;
    uint64_t off_hit_count = 0;
    uint64_t off_plan = 0;
    uint64_t off_staging = 0;
    uint64_t off_hit_xq = 0;
    uint64_t off_hit_xs = 0;
    uint64_t off_nat_xq = 0;
    uint64_t off_nat_xr = kInvalidArenaOffset;
    uint64_t off_hit_scratch = 0;
    uint64_t off_head_mixed = 0;
    uint64_t off_head_inj = 0;
    uint64_t off_sh_bf16 = 0;
    uint64_t off_sh_gate = 0;
    uint64_t off_sh_up = 0;
    uint64_t off_sh_g = 0;
    uint64_t off_head_logits = 0;
    uint64_t off_one = 0;
    uint64_t off_hist_snap = 0;
    uint64_t off_ple_key = 0;
    uint64_t off_ple_val = 0;

    uint64_t arena_bytes = 0;

    size_t slot_commit_byte_offset(int slot) const {
        return static_cast<size_t>(slot) * static_cast<size_t>(commitb_stride_i32) * sizeof(int32_t);
    }
};

struct VerifyArenaPtrs {
    int32_t* tok = nullptr;
    int32_t* step = nullptr;
    int32_t* pos = nullptr;
    int32_t* commit = nullptr;
    float* ple = nullptr;
    float* emb = nullptr;
    float* R = nullptr;
    float* mixed = nullptr;
    float* bo = nullptr;
    float* inj = nullptr;
    float* inj2 = nullptr;
    float* lo = nullptr;
    float* rs = nullptr;
    float* xn = nullptr;
    uint8_t* xq = nullptr;
    float* qkv_L = nullptr;
    float* h_L = nullptr;
    float* gate_L = nullptr;
    float* beta_L = nullptr;
    float* z = nullptr;
    float* y = nullptr;
    float* y_dummy = nullptr;
    float* qfull = nullptr;
    float* qcur = nullptr;
    float* kcur = nullptr;
    float* vcur = nullptr;
    float* idx_raw_L = nullptr;
    float* qidx = nullptr;
    float* scores = nullptr;
    int32_t* sel = nullptr;
    float* attn = nullptr;
    float* attn32 = nullptr;
    float* attn_scratch = nullptr;
    float* tail_snap = nullptr;
    float* logits = nullptr;
    float* w = nullptr;
    int32_t* ids = nullptr;
    float* shared = nullptr;
    float* parts = nullptr;
    float* hit_out = nullptr;
    int32_t* hit_slot = nullptr;
    int32_t* hit_dst = nullptr;
    int32_t* hit_count = nullptr;
    int32_t* plan = nullptr;
    uint8_t* staging = nullptr;
    uint8_t* hit_xq = nullptr;
    float* hit_xs = nullptr;
    uint8_t* nat_xq = nullptr;
    float* nat_xr = nullptr;
    uint8_t* hit_scratch = nullptr;
    float* head_mixed = nullptr;
    float* head_inj = nullptr;
    uint16_t* sh_bf16 = nullptr;
    float* sh_gate = nullptr;
    float* sh_up = nullptr;
    float* sh_g = nullptr;
    float* head_logits = nullptr;
    int32_t* one = nullptr;
    float* hist_snap = nullptr;
    float* ple_key = nullptr;
    float* ple_val = nullptr;
};

inline VerifyArenaLayout compute_verify_arena_layout(const VerifyGeometry& g, int max_t, bool has_native_head,
                                                     bool has_ple, const VerifyArenaParams& p,
                                                     VerifyArenaOps ops = {}) {
    VerifyArenaLayout lay;
    lay.max_t = max_t;
    lay.has_native_head = has_native_head;
    lay.has_ple = has_ple;
    lay.had_gu_any = p.had_gu_any;

    lay.cap = p.cap > 0
                  ? p.cap
                  : (ops.qsa_selection_width ? ops.qsa_selection_width(p.topk_max_cells, g, p.idx_block, ops.ctx) : 0);
    lay.max_blocks = p.max_blocks > 0 ? p.max_blocks : (p.idx_block > 0 ? p.qsa_max_cells / p.idx_block + 2 : 0);
    lay.attn_scratch_floats =
        p.attn_scratch_floats >= 0
            ? p.attn_scratch_floats
            : (ops.qsa_decode_attn_scratch_floats
                   ? ops.qsa_decode_attn_scratch_floats(lay.cap, g, p.idx_block, ops.ctx)
                   : 0);

    const uint64_t T = static_cast<uint64_t>(max_t);
    const uint64_t N = static_cast<uint64_t>(g.n_embd);
    const uint64_t HC = static_cast<uint64_t>(g.hc);
    const uint64_t K = static_cast<uint64_t>(p.k);
    const uint64_t C = static_cast<uint64_t>(g.ssm_conv_channels);
    const uint64_t ZV = static_cast<uint64_t>(g.ssm_value_dim);
    const uint64_t HV = static_cast<uint64_t>(g.ssm_v_heads);
    const uint64_t NH = static_cast<uint64_t>(g.n_head);
    const uint64_t HD = static_cast<uint64_t>(g.head_dim);
    const uint64_t NKV = static_cast<uint64_t>(g.n_head_kv);
    const uint64_t IQ = static_cast<uint64_t>(g.idx_q_heads);
    const uint64_t ID = static_cast<uint64_t>(g.idx_key_dim);
    const uint64_t nG = static_cast<uint64_t>(g.n_gdn_layers);
    const uint64_t nQ = static_cast<uint64_t>(g.n_qsa_layers);
    const uint64_t HS = static_cast<uint64_t>(p.ng_hist) * static_cast<uint64_t>(p.ng_hc_dim);
    const uint64_t TS = p.idx_block > 0 ? static_cast<uint64_t>(p.idx_block - 1) * ID : 0ull;
    const int max_in = static_cast<int>(std::max<uint64_t>(std::max<uint64_t>(N, ZV), NH * HD));
    lay.max_in = max_in;

    // ---- mapped staging (L361-377)
    lay.tok_bytes = static_cast<size_t>(T * 4ull);
    lay.step_bytes = static_cast<size_t>(T * static_cast<uint64_t>(p.k_step_count) * 4ull);
    lay.pos_bytes = static_cast<size_t>(T * (NH + NKV + IQ) * 4ull);
    lay.commit_bytes = static_cast<size_t>((2ull + T) * 4ull + 16ull);
    lay.ple_bytes = static_cast<size_t>(T * N * 4ull);
    lay.out_bytes = static_cast<size_t>(T * 4ull + 16ull);
    lay.nf_bytes = static_cast<size_t>(p.verify_max_t) * static_cast<size_t>(p.nonfinite_blocks) * 4u;
    lay.x_bytes = static_cast<size_t>(T * N * 4ull);
    lay.ids_bytes = static_cast<size_t>(T * K * 4ull);
    lay.route_bytes = static_cast<size_t>(g.n_layers) * static_cast<size_t>(T) * static_cast<size_t>(K) * 4u;
    lay.w_bytes = static_cast<size_t>(T * K * 4ull);
    lay.seq_bytes = 64u;
    lay.flag_bytes = 64u;
    lay.flagA_bytes = 64u;
    lay.flagB_bytes = 64u;
    lay.ymiss_bytes = static_cast<size_t>(T * K * N * 4ull);

    // ---- mapped GPU plan (L380-400)
    lay.plan_cap = static_cast<int64_t>(T * K);
    lay.plan_i32_before_pad = 4 + (lay.plan_cap + 1) + lay.plan_cap + lay.plan_cap;
    lay.plan_ptr_off_i32 = (lay.plan_i32_before_pad + 1) & ~1ll;
    lay.plan_i32 = lay.plan_ptr_off_i32 + 4 * lay.plan_cap + (lay.plan_cap + 1) + 1;
    lay.plan_bytes = static_cast<size_t>(lay.plan_i32) * 4u * 2u + 64u;

    // ---- init_slots commit buffer layout (L2095-2120, L2326, L2435)
    lay.n_slots = p.n_slots > 0 ? p.n_slots : 1;
    lay.commitb_stride_i32 = 2 + static_cast<int64_t>(max_t);
    lay.commitb_i32 = static_cast<int64_t>(lay.n_slots) * lay.commitb_stride_i32;
    lay.commitb_bytes = static_cast<size_t>(lay.commitb_i32) * sizeof(int32_t);
    lay.commitb_bytes_padded16 = lay.commitb_bytes + 16u;

    // ---- profile array size (L463)
    lay.prof_elems = static_cast<size_t>(g.n_layers) * static_cast<size_t>(p.n_prof_per) + 4u;
    lay.prof_bytes = lay.prof_elems * 8u;

    // ---- device arena offsets (L410-446)
    const uint64_t xq_bytes =
        p.xq_bytes > 0 ? p.xq_bytes : (ops.native_q8_1_bytes ? ops.native_q8_1_bytes(max_in, max_t, ops.ctx) : 0ull);
    const uint64_t moe_hit_bytes =
        p.moe_hit_scratch_bytes > 0
            ? p.moe_hit_scratch_bytes
            : (ops.moe_hit_grouped_scratch_bytes
                   ? ops.moe_hit_grouped_scratch_bytes(static_cast<int64_t>(T * K), g.n_embd, g.n_ff, ops.ctx)
                   : 0ull);
    const uint64_t nat_expert_bytes =
        p.nat_expert_scratch_bytes > 0
            ? p.nat_expert_scratch_bytes
            : (ops.native_expert_scratch_bytes
                   ? ops.native_expert_scratch_bytes(static_cast<int64_t>(T * K), g.n_ff, ops.ctx)
                   : 0ull);
    const uint64_t n_vocab = static_cast<uint64_t>(p.n_vocab > 0 ? p.n_vocab : g.n_vocab);

    Bump b;
    lay.off_tok = b.take_offset(sizeof(int32_t), T);
    lay.off_step = b.take_offset(sizeof(int32_t), T * static_cast<uint64_t>(p.k_step_count));
    lay.off_pos = b.take_offset(sizeof(int32_t), T * (NH + NKV + IQ));
    lay.off_commit = b.take_offset(sizeof(int32_t), 2ull + T);
    lay.off_ple = b.take_offset(sizeof(float), T * N);
    lay.off_emb = b.take_offset(sizeof(float), T * N);
    lay.off_R = b.take_offset(sizeof(float), T * HC * N);
    lay.off_mixed = b.take_offset(sizeof(float), T * N);
    lay.off_bo = b.take_offset(sizeof(float), T * N);
    lay.off_inj = b.take_offset(sizeof(float), T * HC);
    lay.off_inj2 = b.take_offset(sizeof(float), T * HC);
    lay.off_lo = b.take_offset(sizeof(float), T * static_cast<uint64_t>(g.hc_lr));
    lay.off_rs = b.take_offset(sizeof(float), T * HC);
    lay.off_xn = b.take_offset(sizeof(float), T * HC * N);
    lay.off_xq = b.take_offset(sizeof(uint8_t), xq_bytes);
    lay.off_qkv_L = b.take_offset(sizeof(float), nG * T * C);
    lay.off_h_L = b.take_offset(sizeof(float), nG * T * C);
    lay.off_gate_L = b.take_offset(sizeof(float), nG * T * HV);
    lay.off_beta_L = b.take_offset(sizeof(float), nG * T * HV);
    lay.off_z = b.take_offset(sizeof(float), T * ZV);
    lay.off_y = b.take_offset(sizeof(float), T * ZV);
    lay.off_y_dummy = b.take_offset(sizeof(float), T * ZV);
    lay.off_qfull = b.take_offset(sizeof(float), T * NH * 2ull * HD);
    lay.off_qcur = b.take_offset(sizeof(float), T * NH * HD);
    lay.off_kcur = b.take_offset(sizeof(float), T * NKV * HD);
    lay.off_vcur = b.take_offset(sizeof(float), T * NKV * HD);
    lay.off_idx_raw_L = b.take_offset(sizeof(float), nQ * T * ID);
    lay.off_qidx = b.take_offset(sizeof(float), T * IQ * ID);
    lay.off_scores = b.take_offset(sizeof(float), T * static_cast<uint64_t>(lay.max_blocks));
    lay.off_sel = b.take_offset(sizeof(int32_t), T * static_cast<uint64_t>(lay.cap));
    lay.off_attn = b.take_offset(sizeof(float), T * NH * HD);
    lay.off_attn32 = b.take_offset(sizeof(float), T * NH * HD);
    lay.off_attn_scratch = b.take_offset(sizeof(float), T * static_cast<uint64_t>(lay.attn_scratch_floats));
    lay.off_tail_snap = b.take_offset(sizeof(float), nQ * TS);
    lay.off_logits = b.take_offset(sizeof(float), T * static_cast<uint64_t>(g.n_expert));
    lay.off_w = b.take_offset(sizeof(float), T * K);
    lay.off_ids = b.take_offset(sizeof(int32_t), T * K);
    lay.off_shared = b.take_offset(sizeof(float), T * N);
    lay.off_parts = b.take_offset(sizeof(float), T * K * N);
    lay.off_hit_out = b.take_offset(sizeof(float), T * K * N);
    lay.off_hit_slot = b.take_offset(sizeof(int32_t), T * K);
    lay.off_hit_dst = b.take_offset(sizeof(int32_t), T * K);
    lay.off_hit_count = b.take_offset(sizeof(int32_t), 4ull);
    lay.off_plan = b.take_offset(sizeof(int32_t), 2ull * (static_cast<uint64_t>(lay.plan_i32) + 16ull));
    lay.off_staging = b.take_offset(sizeof(uint8_t), static_cast<uint64_t>(p.staging_blobs) * p.max_blob);
    lay.off_hit_xq = b.take_offset(sizeof(uint8_t), T * (N / 32ull) * 34ull);
    lay.off_hit_xs = b.take_offset(sizeof(float), T * (N / 32ull));
    lay.off_nat_xq = b.take_offset(sizeof(uint8_t), T * (N / 32ull) * 36ull);
    lay.off_nat_xr = p.had_gu_any ? b.take_offset(sizeof(float), T * N) : kInvalidArenaOffset;
    lay.off_hit_scratch = b.take_offset(sizeof(uint8_t), std::max<uint64_t>(moe_hit_bytes, nat_expert_bytes));
    lay.off_head_mixed = b.take_offset(sizeof(float), T * N);
    lay.off_head_inj = b.take_offset(sizeof(float), HC);
    lay.off_sh_bf16 = b.take_offset(sizeof(uint16_t), T * N);
    lay.off_sh_gate = b.take_offset(sizeof(float), T * static_cast<uint64_t>(g.n_ff));
    lay.off_sh_up = b.take_offset(sizeof(float), T * static_cast<uint64_t>(g.n_ff));
    lay.off_sh_g = b.take_offset(sizeof(float), T + 4ull);
    lay.off_head_logits = b.take_offset(sizeof(float), T * n_vocab);
    lay.off_one = b.take_offset(sizeof(int32_t), 4ull);
    lay.off_hist_snap = b.take_offset(sizeof(float), T * HS);
    lay.off_ple_key = b.take_offset(sizeof(float), T * static_cast<uint64_t>(p.ng_hc_dim));
    lay.off_ple_val = b.take_offset(sizeof(float), T * N);
    lay.arena_bytes = b.used;
    return lay;
}

inline void bind_verify_arena_ptrs(void* arena_base, const VerifyArenaLayout& lay, VerifyArenaPtrs& out) {
    uint8_t* const base = static_cast<uint8_t*>(arena_base);
    auto ptr = [base](uint64_t off) -> void* {
        return (base != nullptr && off != kInvalidArenaOffset) ? static_cast<void*>(base + off) : nullptr;
    };
    out.tok = static_cast<int32_t*>(ptr(lay.off_tok));
    out.step = static_cast<int32_t*>(ptr(lay.off_step));
    out.pos = static_cast<int32_t*>(ptr(lay.off_pos));
    out.commit = static_cast<int32_t*>(ptr(lay.off_commit));
    out.ple = static_cast<float*>(ptr(lay.off_ple));
    out.emb = static_cast<float*>(ptr(lay.off_emb));
    out.R = static_cast<float*>(ptr(lay.off_R));
    out.mixed = static_cast<float*>(ptr(lay.off_mixed));
    out.bo = static_cast<float*>(ptr(lay.off_bo));
    out.inj = static_cast<float*>(ptr(lay.off_inj));
    out.inj2 = static_cast<float*>(ptr(lay.off_inj2));
    out.lo = static_cast<float*>(ptr(lay.off_lo));
    out.rs = static_cast<float*>(ptr(lay.off_rs));
    out.xn = static_cast<float*>(ptr(lay.off_xn));
    out.xq = static_cast<uint8_t*>(ptr(lay.off_xq));
    out.qkv_L = static_cast<float*>(ptr(lay.off_qkv_L));
    out.h_L = static_cast<float*>(ptr(lay.off_h_L));
    out.gate_L = static_cast<float*>(ptr(lay.off_gate_L));
    out.beta_L = static_cast<float*>(ptr(lay.off_beta_L));
    out.z = static_cast<float*>(ptr(lay.off_z));
    out.y = static_cast<float*>(ptr(lay.off_y));
    out.y_dummy = static_cast<float*>(ptr(lay.off_y_dummy));
    out.qfull = static_cast<float*>(ptr(lay.off_qfull));
    out.qcur = static_cast<float*>(ptr(lay.off_qcur));
    out.kcur = static_cast<float*>(ptr(lay.off_kcur));
    out.vcur = static_cast<float*>(ptr(lay.off_vcur));
    out.idx_raw_L = static_cast<float*>(ptr(lay.off_idx_raw_L));
    out.qidx = static_cast<float*>(ptr(lay.off_qidx));
    out.scores = static_cast<float*>(ptr(lay.off_scores));
    out.sel = static_cast<int32_t*>(ptr(lay.off_sel));
    out.attn = static_cast<float*>(ptr(lay.off_attn));
    out.attn32 = static_cast<float*>(ptr(lay.off_attn32));
    out.attn_scratch = static_cast<float*>(ptr(lay.off_attn_scratch));
    out.tail_snap = static_cast<float*>(ptr(lay.off_tail_snap));
    out.logits = static_cast<float*>(ptr(lay.off_logits));
    out.w = static_cast<float*>(ptr(lay.off_w));
    out.ids = static_cast<int32_t*>(ptr(lay.off_ids));
    out.shared = static_cast<float*>(ptr(lay.off_shared));
    out.parts = static_cast<float*>(ptr(lay.off_parts));
    out.hit_out = static_cast<float*>(ptr(lay.off_hit_out));
    out.hit_slot = static_cast<int32_t*>(ptr(lay.off_hit_slot));
    out.hit_dst = static_cast<int32_t*>(ptr(lay.off_hit_dst));
    out.hit_count = static_cast<int32_t*>(ptr(lay.off_hit_count));
    out.plan = static_cast<int32_t*>(ptr(lay.off_plan));
    out.staging = static_cast<uint8_t*>(ptr(lay.off_staging));
    out.hit_xq = static_cast<uint8_t*>(ptr(lay.off_hit_xq));
    out.hit_xs = static_cast<float*>(ptr(lay.off_hit_xs));
    out.nat_xq = static_cast<uint8_t*>(ptr(lay.off_nat_xq));
    out.nat_xr = static_cast<float*>(ptr(lay.off_nat_xr));
    out.hit_scratch = static_cast<uint8_t*>(ptr(lay.off_hit_scratch));
    out.head_mixed = static_cast<float*>(ptr(lay.off_head_mixed));
    out.head_inj = static_cast<float*>(ptr(lay.off_head_inj));
    out.sh_bf16 = static_cast<uint16_t*>(ptr(lay.off_sh_bf16));
    out.sh_gate = static_cast<float*>(ptr(lay.off_sh_gate));
    out.sh_up = static_cast<float*>(ptr(lay.off_sh_up));
    out.sh_g = static_cast<float*>(ptr(lay.off_sh_g));
    out.head_logits = static_cast<float*>(ptr(lay.off_head_logits));
    out.one = static_cast<int32_t*>(ptr(lay.off_one));
    out.hist_snap = static_cast<float*>(ptr(lay.off_hist_snap));
    out.ple_key = static_cast<float*>(ptr(lay.off_ple_key));
    out.ple_val = static_cast<float*>(ptr(lay.off_ple_val));
}

// -----------------------------------------------------------------------------
// 3. RouteResidentConfig & env parsing helpers (L65-169, L2590, L2659)
// -----------------------------------------------------------------------------

struct RouteResidentConfig {
    float margin = 0.0f;
    int lo = 6;
    int hi = 9;
};

inline RouteResidentConfig parse_route_resident_env(const char* resident_env, const char* ranks_env) {
    RouteResidentConfig c;
    if (resident_env != nullptr) c.margin = static_cast<float>(std::strtod(resident_env, nullptr));
    if (ranks_env != nullptr) {   // lo-hi
        char* end = nullptr;
        const long lo = std::strtol(ranks_env, &end, 10);
        if (end != ranks_env && *end == '-') {
            const char* h = end + 1;
            const long hi = std::strtol(h, &end, 10);
            if (end != h) {
                c.lo = static_cast<int>(lo);
                c.hi = static_cast<int>(hi);
            }
        }
    }
    return c;
}

inline RouteResidentConfig parse_route_resident_env() {
    return parse_route_resident_env(archi::env::get("ARCHI_ROUTE_RESIDENT"),
                                    archi::env::get("ARCHI_ROUTE_RESIDENT_RANKS"));
}

inline std::string format_route_resident_alloc_failed(int dev) {
    char buf[160];
    std::snprintf(buf, sizeof buf,
                  "route-resident: the counters could not be allocated on GPU %d; it runs without them\n", dev);
    return std::string(buf);
}

inline std::string format_route_resident_stats(const RouteResidentConfig& c, int dev, size_t n_blocks,
                                               const unsigned long long h[8]) {
    char who[32] = "";
    if (n_blocks > 1) std::snprintf(who, sizeof who, " (GPU %d)", dev);
    char line1[256];
    char line2[256];
    std::snprintf(line1, sizeof line1,
                  "route-resident%s: margin=%g ranks=%d-%d windows T>8 (prompt reads): tail_nonres=%llu "
                  "swaps=%llu (%.1f%%) nonres_entries before=%llu after=%llu\n",
                  who, c.margin, c.lo, c.hi, h[0], h[1], h[0] ? 100.0 * static_cast<double>(h[1]) / static_cast<double>(h[0]) : 0.0,
                  h[2], h[3]);
    std::snprintf(line2, sizeof line2,
                  "route-resident%s: margin=%g ranks=%d-%d windows T<=8 (decode): tail_nonres=%llu "
                  "swaps=%llu (%.1f%%) nonres_entries before=%llu after=%llu\n",
                  who, c.margin, c.lo, c.hi, h[4], h[5], h[4] ? 100.0 * static_cast<double>(h[5]) / static_cast<double>(h[4]) : 0.0,
                  h[6], h[7]);
    return std::string(line1) + std::string(line2);
}

inline bool parse_skip_empty_pcie_env(const char* v) { return v == nullptr || std::atoi(v) != 0; }
inline int parse_m6_wait_fuse_env(const char* v) { return v != nullptr ? static_cast<int>(std::strtol(v, nullptr, 10)) : 3; }
inline bool parse_one_token_self_commit_env(const char* v) { return v == nullptr || std::strtol(v, nullptr, 10) != 0; }
inline bool parse_head_mix_multi_env(const char* v) { return v == nullptr || std::strtol(v, nullptr, 10) != 0; }
inline bool parse_no_batch_kv_env(const char* v) { return v != nullptr && std::strtol(v, nullptr, 10) != 0; }
inline bool parse_nan_guard_env(const char* v) { return v == nullptr || std::strtol(v, nullptr, 10) != 0; }
inline int parse_logpos_topk_env(const char* v) {
    return v != nullptr ? static_cast<int>(std::clamp(std::strtol(v, nullptr, 10), 0L, 256L)) : 0;
}

// -----------------------------------------------------------------------------
// 4. Plan slot, staging, commit, and pipelined stage builders
// -----------------------------------------------------------------------------

struct PlanSlotView {
    int32_t* counts = nullptr;
    int32_t* start = nullptr;
    int32_t* dst = nullptr;
    int32_t* tok = nullptr;
    unsigned long long* ptr = nullptr;
    unsigned long long* ptr2 = nullptr;
    int32_t* start2 = nullptr;
    unsigned long long staging = 0;
    int64_t cap = 0;
    int64_t staging_cap = 0;
};

inline void init_plan_slot_view(PlanSlotView& sink, int32_t* h_plan, int64_t cap) {
    const int64_t i32 = 4 + (cap + 1) + cap + cap;
    const int64_t ptr_off = (i32 + 1) & ~1ll;
    sink.counts = h_plan;
    sink.start = h_plan + 4;
    sink.dst = sink.start + cap + 1;
    sink.tok = sink.dst + cap;
    sink.ptr = reinterpret_cast<unsigned long long*>(h_plan + ptr_off);
    sink.ptr2 = sink.ptr + cap;
    sink.start2 = h_plan + ptr_off + 4 * cap;
    sink.cap = cap;
}

// Mirrors Verifier::set_plan_slot (L2019-2035)
inline void set_plan_slot_entry(PlanSlotView& sink, int32_t* h_plan, int64_t plan_i32, uint64_t staging_dev_addr,
                                int64_t staging_blobs, uint64_t max_blob, int grp, int groups_for_t, bool last_batch) {
    const int64_t cap = sink.cap;
    int32_t* const base = h_plan + static_cast<size_t>(grp) * static_cast<size_t>(plan_i32);
    const int64_t i32 = 4 + (cap + 1) + cap + cap;
    const int64_t ptr_off = (i32 + 1) & ~1ll;
    sink.counts = base;
    sink.start = base + 4;
    sink.dst = sink.start + cap + 1;
    sink.tok = sink.dst + cap;
    sink.ptr = reinterpret_cast<unsigned long long*>(base + ptr_off);
    sink.ptr2 = sink.ptr + cap;
    sink.start2 = base + ptr_off + 4 * cap;
    const int G = last_batch ? 1 : (groups_for_t > 0 ? groups_for_t : 1);
    const int64_t per = G == 2 ? staging_blobs / 2 : staging_blobs;
    sink.staging = static_cast<unsigned long long>(staging_dev_addr + static_cast<uint64_t>(grp * per) * max_blob);
    sink.staging_cap = per;
}

struct StageKernelOps {
    void (*qsa_step_fill)(int32_t* dst, int64_t pos, void* ctx) = nullptr;
    void (*ngram_rows)(const int32_t* tokens, const int32_t* prev2, int n, uint32_t* out_rows, void* ctx) = nullptr;
    bool (*ple_gather_batch)(const uint32_t* rows, size_t n_rows, float* dst, std::string& err, void* ctx) = nullptr;
    // optional: a slot's (ple_prev[0], ple_prev[1]) read in place (preferred over StageBatchParams::slot_ple_prev)
    void (*slot_ple_prev)(int slot, int32_t out[2], void* ctx) = nullptr;
    void* ctx = nullptr;
};

// One window row's host staging (token, QSA step words, the position of every head): run(), stage_batch and pl_stage
// wrote this loop body three times.  `pos` is the row's absolute position.
inline void pack_window_row(const VerifyGeometry& g, int max_t, int64_t k_step_count, int t, int64_t pos,
                            int32_t token, int32_t* h_tok, int32_t* h_step, int32_t* h_pos, const StageKernelOps& ops) {
    h_tok[t] = token;
    if (ops.qsa_step_fill != nullptr)
        ops.qsa_step_fill(h_step + static_cast<size_t>(t) * static_cast<size_t>(k_step_count), pos, ops.ctx);
    for (int64_t h = 0; h < g.n_head; ++h) h_pos[t * g.n_head + h] = static_cast<int32_t>(pos);
    int32_t* const pk = h_pos + static_cast<size_t>(max_t) * static_cast<size_t>(g.n_head);
    int32_t* const pi = pk + static_cast<size_t>(max_t) * static_cast<size_t>(g.n_head_kv);
    for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = static_cast<int32_t>(pos);
    for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = static_cast<int32_t>(pos);
}

struct StageBatchValidation {
    int max_t = 0;
    int verify_max_t = 0;
    bool is_split_stage = false;
    int n_slots = 0;
    const int64_t* slot_max_cells = nullptr;
    int64_t (*slot_max_cells_fn)(int slot, void* ctx) = nullptr;   // optional: read in place (preferred)
    void* ctx = nullptr;
};

// Mirrors Verifier::stage_batch validation (L2246-2269)
inline bool validate_stage_batch(const StageBatchValidation& v, const int* rows, int S, int hbase,
                                 const int64_t* pos, std::string& err) {
    if (S < 1 || S > v.max_t || hbase < 0 || (v.is_split_stage && hbase + S > v.verify_max_t)) {
        err = "verify: batch rows out of range (init_slots)";
        return false;
    }
    for (int t = 0; t < S; ++t) {
        if (rows[t] < 0 || rows[t] >= v.n_slots) {
            err = "verify: a batch row's slot is out of range";
            return false;
        }
        for (int u = 0; u < t - 1; ++u) {
            if (rows[u] == rows[t] && rows[t - 1] != rows[t]) {
                err = "verify: a slot's proposed rows must be contiguous";
                return false;
            }
        }
        if (t > 0 && rows[t] == rows[t - 1] && pos[t] != pos[t - 1] + 1) {
            err = "verify: proposed rows must have consecutive positions";
            return false;
        }
        const int64_t cells = v.slot_max_cells_fn != nullptr ? v.slot_max_cells_fn(rows[t], v.ctx) : v.slot_max_cells[rows[t]];
        if (pos[t] < 0 || pos[t] + 1 > cells) {
            err = "verify: slot " + std::to_string(rows[t]) + " runs past its context";
            return false;
        }
    }
    return true;
}

struct StageBatchBuffers {
    int32_t* h_tok = nullptr;
    int32_t* h_step = nullptr;
    int32_t* h_pos = nullptr;
    float* h_ple = nullptr;
    int32_t* h_commitb = nullptr;
    uint32_t* h_seq = nullptr;
    uint32_t* h_flag = nullptr;
    uint32_t* h_flagA = nullptr;
    uint32_t* h_flagB = nullptr;
    int32_t* last_tokens = nullptr;
    int64_t* last_pos_b = nullptr;
    int* last_rows = nullptr;
};

struct StageBatchParams {
    int max_t = 0;
    int64_t k_step_count = 0;
    bool ple_active = false;
    int64_t ple_n_heads = 0;
    const int32_t* slot_ple_prev = nullptr;   // flat [n_slots * 2]
};

// Mirrors Verifier::stage_batch host staging & commitb building (L2302-2343)
inline bool stage_batch_entries(const VerifyGeometry& g, const StageBatchParams& p, const int* rows, int S,
                                const int32_t* tokens, const int64_t* pos, StageBatchBuffers& buf,
                                StageKernelOps ops, std::string& err) {
    for (int t = 0; t < S; ++t)
        pack_window_row(g, p.max_t, p.k_step_count, t, pos[t], tokens[t], buf.h_tok, buf.h_step, buf.h_pos, ops);
    if (p.ple_active) {
        constexpr size_t kStackCap = 1024;
        uint32_t stack_rows[kStackCap];
        std::vector<uint32_t> heap_rows;
        const size_t need = static_cast<size_t>(S) * static_cast<size_t>(p.ple_n_heads);
        uint32_t* ple_rows = stack_rows;
        if (need > kStackCap) {
            heap_rows.resize(need);
            ple_rows = heap_rows.data();
        }
        for (int t = 0; t < S; ++t) {
            const int slot = rows[t];
            int32_t own[2];
            if (ops.slot_ple_prev != nullptr) {
                ops.slot_ple_prev(slot, own, ops.ctx);
            } else {
                own[0] = p.slot_ple_prev[static_cast<size_t>(slot) * 2u + 0u];
                own[1] = p.slot_ple_prev[static_cast<size_t>(slot) * 2u + 1u];
            }
            int32_t prev[2] = {own[0], own[1]};
            if (t > 0 && rows[t] == rows[t - 1]) {
                prev[0] = (t > 1 && rows[t - 2] == rows[t]) ? tokens[t - 2] : own[1];
                prev[1] = tokens[t - 1];
            }
            if (ops.ngram_rows != nullptr) {
                ops.ngram_rows(&tokens[t], prev, 1,
                               ple_rows + static_cast<size_t>(t) * static_cast<size_t>(p.ple_n_heads), ops.ctx);
            }
        }
        if (ops.ple_gather_batch != nullptr &&
            !ops.ple_gather_batch(ple_rows, static_cast<size_t>(S), buf.h_ple, err, ops.ctx)) {
            return false;
        }
    }
    const int64_t CB = 2 + static_cast<int64_t>(p.max_t);
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && rows[t] == rows[first]) ++t;
        int32_t* const c = buf.h_commitb + static_cast<size_t>(rows[first]) * static_cast<size_t>(CB);
        c[0] = t - first;
        c[1] = t - first - 1;
        for (int64_t j = 0; j < p.max_t; ++j) c[2 + j] = j < t - first ? static_cast<int32_t>(pos[first + j]) : -1;
    }
    if (buf.h_seq != nullptr) *static_cast<volatile uint32_t*>(buf.h_seq) = 0;
    if (buf.h_flag != nullptr) *static_cast<volatile uint32_t*>(buf.h_flag) = 0;
    if (buf.h_flagA != nullptr) *static_cast<volatile uint32_t*>(buf.h_flagA) = 0;
    if (buf.h_flagB != nullptr) *static_cast<volatile uint32_t*>(buf.h_flagB) = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (buf.last_tokens != nullptr && buf.last_pos_b != nullptr && buf.last_rows != nullptr) {
        for (int t = 0; t < S; ++t) {
            buf.last_tokens[t] = tokens[t];
            buf.last_pos_b[t] = pos[t];
            buf.last_rows[t] = rows[t];
        }
    }
    return true;
}

// Mirrors Verifier::commit_slot_prefixes entry building (L2430-2449)
inline bool build_commit_entries(const int* keep, const int* last_rows, const int64_t* last_pos_b, int S, int max_t,
                                 bool last_batch, int32_t* h_commitb, std::string& err) {
    if (!last_batch || S < 1) {
        err = "verify: commit_slots without a batch window";
        return false;
    }
    const int64_t CB = 2 + static_cast<int64_t>(max_t);
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && last_rows[t] == last_rows[first]) ++t;
        const int n = keep[last_rows[first]];
        if (n < 1 || n > t - first) {
            err = "verify: an accepted prefix outside its slot group";
            return false;
        }
        int32_t* const c = h_commitb + static_cast<size_t>(last_rows[first]) * static_cast<size_t>(CB);
        c[0] = n;
        c[1] = n - 1;
        for (int j = 0; j < max_t; ++j) c[2 + j] = j < n ? static_cast<int32_t>(last_pos_b[first + j]) : -1;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return true;
}

inline void advance_slot_ple_prev(const int* keep, const int* last_rows, const int32_t* last_tokens, int S,
                                  int32_t* slot_ple_prev) {
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && last_rows[t] == last_rows[first]) ++t;
        int32_t* const prev = slot_ple_prev + static_cast<size_t>(last_rows[first]) * 2u;
        for (int u = first; u < first + keep[last_rows[first]]; ++u) {
            prev[0] = prev[1];
            prev[1] = last_tokens[u];
        }
    }
}

// Mirrors Verifier::commit entry building (L2702-2719)
inline bool build_commit_entries(int n_keep, int last_t, int64_t last_pos0, int max_t, bool last_batch,
                                 bool always_publish, bool one_token_self_commit, int32_t* h_commit,
                                 bool& out_skip_commit_graph, std::string& err) {
    if (n_keep < 1 || n_keep > last_t) {
        err = "verify: commit count out of range";
        return false;
    }
    h_commit[0] = n_keep;
    h_commit[1] = n_keep - 1;
    for (int t = 0; t < max_t; ++t) h_commit[2 + t] = t < n_keep ? static_cast<int32_t>(last_pos0 + t) : -1;
    out_skip_commit_graph = (last_t == 1 && !last_batch && !always_publish && one_token_self_commit);
    if (!out_skip_commit_graph) std::atomic_thread_fence(std::memory_order_seq_cst);
    return true;
}

inline void advance_ple_prev(int32_t ple_prev[2], const int32_t* last_tokens, int n_keep) {
    for (int t = 0; t < n_keep; ++t) {
        ple_prev[0] = ple_prev[1];
        ple_prev[1] = last_tokens[t];
    }
}

struct PlStageBuffers {
    int32_t* h_tok = nullptr;
    int32_t* h_step = nullptr;
    int32_t* h_pos = nullptr;
    float* h_ple = nullptr;
    int32_t* last_tokens = nullptr;
};

struct PlStageParams {
    int max_t = 0;
    int64_t k_step_count = 0;
    bool ple_active = false;
    int64_t ple_n_heads = 0;
};

// Mirrors Verifier::pl_stage (L2783-2813)
inline bool build_pl_stage_entries(const VerifyGeometry& g, const PlStageParams& p, int T, const int32_t* tokens,
                                   int64_t pos0, const int32_t ple_prev[2], PlStageBuffers& buf, StageKernelOps ops,
                                   int32_t out_pl_prev[2], std::string& err) {
    for (int t = 0; t < T; ++t)
        pack_window_row(g, p.max_t, p.k_step_count, t, pos0 + t, tokens[t], buf.h_tok, buf.h_step, buf.h_pos, ops);
    if (p.ple_active) {
        constexpr size_t kStackCap = 1024;
        uint32_t stack_rows[kStackCap];
        std::vector<uint32_t> heap_rows;
        const size_t need = static_cast<size_t>(T) * static_cast<size_t>(p.ple_n_heads);
        uint32_t* rows = stack_rows;
        if (need > kStackCap) {
            heap_rows.resize(need);
            rows = heap_rows.data();
        }
        int32_t prev[2] = {ple_prev[0], ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            if (ops.ngram_rows != nullptr) {
                ops.ngram_rows(&tokens[t], prev, 1,
                               rows + static_cast<size_t>(t) * static_cast<size_t>(p.ple_n_heads), ops.ctx);
            }
            prev[0] = prev[1];
            prev[1] = tokens[t];
        }
        if (ops.ple_gather_batch != nullptr &&
            !ops.ple_gather_batch(rows, static_cast<size_t>(T), buf.h_ple, err, ops.ctx)) {
            return false;
        }
    }
    if (buf.last_tokens != nullptr) {
        for (int t = 0; t < T; ++t) buf.last_tokens[t] = tokens[t];
    }
    if (out_pl_prev != nullptr) {
        out_pl_prev[0] = ple_prev[0];
        out_pl_prev[1] = ple_prev[1];
    }
    return true;
}

// -----------------------------------------------------------------------------
// 5. Telemetry, NaN guard/inject, routing counts, and window logprobs
// -----------------------------------------------------------------------------

struct VerifyProfileAcc {
    double prof_sum[2][kVerifyProfPer] = {};
    int64_t prof_windows = 0;
    double ms_wait = 0.0;
    double ms_pool = 0.0;
    double ms_host = 0.0;
    double ms_commit = 0.0;
    int64_t windows = 0;

    void accumulate_profile(const unsigned long long* stamps, int64_t n_layers, int64_t lb, int64_t le,
                            bool (*is_qsa_layer)(int64_t l, void* ctx), void* ctx = nullptr) {
        auto at = [&](int64_t l, int i) { return stamps[static_cast<size_t>(l * kVerifyProfPer + i)]; };
        const auto gap = [](unsigned long long to, unsigned long long from) {
            return (from != 0 && to != 0 && to >= from) ? static_cast<double>(to - from) : 0.0;
        };
        for (int64_t l = lb; l < le; ++l) {
            const int kind = (is_qsa_layer != nullptr && is_qsa_layer(l, ctx)) ? 1 : 0;
            unsigned long long prev = at(l, 0);
            for (int i = 1; i <= 24; ++i) {
                const unsigned long long x = at(l, i);
                if (x == 0 || x < prev) continue;
                prof_sum[kind][i] += static_cast<double>(x - prev);
                prev = x;
            }
            if (l + 1 < le) prof_sum[kind][25] += gap(at(l + 1, 0), at(l, 24));
            const double dn = gap(at(l, 27), at(l, 0));
            const double dd = gap(at(l, 28), at(l, 27));
            const double du = gap(at(l, 1), at(l, 28));
            if (dn > 0 && dd > 0 && du > 0) {
                prof_sum[kind][27] += dn;
                prof_sum[kind][28] += dd;
                prof_sum[kind][29] += du;
                prof_sum[kind][1] -= gap(at(l, 1), at(l, 0));
            }
            {
                const double d1 = gap(at(l, 30), at(l, 16));
                const double u1 = gap(at(l, 32), at(l, 31));
                const double r1 = gap(at(l, 17), at(l, 32));
                if (d1 > 0 && u1 > 0 && r1 > 0) {
                    prof_sum[kind][30] += d1;
                    prof_sum[kind][31] += u1;
                    prof_sum[kind][32] += r1;
                    const double g1 = gap(at(l, 33), at(l, 32));
                    const double t1 = gap(at(l, 34), at(l, 33));
                    const double e1 = gap(at(l, 17), at(l, 34));
                    if (g1 > 0 && t1 > 0 && e1 > 0) {
                        prof_sum[kind][33] += g1;
                        prof_sum[kind][34] += t1;
                        prof_sum[kind][35] += e1;
                    }
                }
            }
        }
        if (le == n_layers) prof_sum[0][26] += gap(at(n_layers, 1), at(n_layers, 0));
        ++prof_windows;
    }

    std::string format_profile_report(bool prof_on = true, bool reset = true) {
        if (!prof_on || prof_windows == 0) return std::string();
        static constexpr const char* names[kVerifyProfPer] = {
            "-", "hc-read0", "q8+qkv/q-idx gemv", "conv", "ab", "z", "rec", "q8+kv-idx",
            "k/v+norm-rope", "kv+idx append", "q+q-idx", "scores+topk", "kv-resolve",
            "attention", "gate", "", "out-proj", "hc-read1+router", "shared+quant",
            "waitA", "VRAM hits", "waitB", "PCIe grp", "waitCPU", "copy+combine",
            "(gap)", "head", "  hc0 norm", "  hc0 down", "  hc0 up", "  hc1 down", "  hc1 up", "  router+top10",
            "  router gemv", "  top10(+pub)", "  route rest"};
        std::string out;
        char b[80];
        double total = 0;
        for (int k = 0; k < 2; ++k) {
            out += k == 0 ? " GDN layers:" : " | QSA layers:";
            for (int i = 0; i < kVerifyProfPer; ++i) {
                if (prof_sum[k][i] <= 0) continue;
                if (i < 30) total += prof_sum[k][i];
                std::snprintf(b, sizeof b, " %s %.2f", names[i],
                              prof_sum[k][i] / 1e6 / static_cast<double>(prof_windows));
                out += b;
            }
        }
        std::snprintf(b, sizeof b, " | total %.2f M ticks/window over %lld windows",
                      total / 1e6 / static_cast<double>(prof_windows), static_cast<long long>(prof_windows));
        out += b;
        if (reset) {
            for (auto& r : prof_sum)
                for (double& d : r) d = 0;
            prof_windows = 0;
        }
        return out;
    }

    void absorb_stats(VerifyProfileAcc& o) {
        ms_wait += o.ms_wait;
        ms_pool += o.ms_pool;
        ms_host += o.ms_host;
        ms_commit += o.ms_commit;
        windows += o.windows;
        o.ms_wait = o.ms_pool = o.ms_host = o.ms_commit = 0;
        o.windows = 0;
        for (int k = 0; k < 2; ++k)
            for (int i = 0; i < kVerifyProfPer; ++i) {
                prof_sum[k][i] += o.prof_sum[k][i];
                o.prof_sum[k][i] = 0;
            }
        prof_windows += o.prof_windows;
        o.prof_windows = 0;
    }
};

inline void accumulate_profile(VerifyProfileAcc& acc, const unsigned long long* stamps, int64_t n_layers, int64_t lb,
                               int64_t le, bool (*is_qsa_layer)(int64_t l, void* ctx), void* ctx = nullptr) {
    acc.accumulate_profile(stamps, n_layers, lb, le, is_qsa_layer, ctx);
}

inline std::string format_profile_report(VerifyProfileAcc& acc, bool prof_on = true, bool reset = true) {
    return acc.format_profile_report(prof_on, reset);
}

inline void absorb_stats(VerifyProfileAcc& dst, VerifyProfileAcc& src) { dst.absorb_stats(src); }

struct NanInjectConfig {
    std::vector<long long> windows;
};

inline NanInjectConfig parse_nan_inject_list(const char* e) {
    NanInjectConfig cfg;
    if (e != nullptr) {
        for (const char* q = e; *q != 0;) {
            char* end = nullptr;
            const long long n = std::strtoll(q, &end, 10);
            if (end == q) break;
            if (n > 0) cfg.windows.push_back(n);
            q = *end == ',' ? end + 1 : end;
        }
    }
    return cfg;
}

inline NanInjectConfig parse_nan_inject_list() { return parse_nan_inject_list(archi::env::get("ARCHI_NAN_INJECT")); }

inline bool should_inject_nan(const NanInjectConfig& cfg, long long window_1based) {
    return !cfg.windows.empty() &&
           std::find(cfg.windows.begin(), cfg.windows.end(), window_1based) != cfg.windows.end();
}

inline std::string format_nonfinite_note(long long window_1based) {
    char buf[128];
    std::snprintf(buf, sizeof buf, "architec verify: ARCHI_NAN_INJECT: window %lld reported as non-finite\n",
                  window_1based);
    return std::string(buf);
}

struct NonfiniteEvalResult {
    int nf_row = -1;
    int64_t nf_pos = -1;
    uint32_t nf_mask = 0;
    bool injected = false;
    long long injected_window = 0;
};

inline NonfiniteEvalResult evaluate_nonfinite(const volatile uint32_t* h_nf, int T, int verify_max_t,
                                              int nonfinite_blocks, bool nan_guard_on, bool last_stage,
                                              const int64_t* pos_b, int64_t last_pos0,
                                              const NanInjectConfig& inject_cfg,
                                              std::atomic<long long>& window_counter) {
    NonfiniteEvalResult res;
    if (!nan_guard_on || h_nf == nullptr || !last_stage) return res;
    for (int t = 0; t < T && t < verify_max_t; ++t) {
        for (int b = 0; b < nonfinite_blocks; ++b) {
            if (h_nf[t * nonfinite_blocks + b] != 0) {
                res.nf_mask |= 1u << t;
                break;
            }
        }
    }
    if (!inject_cfg.windows.empty()) {
        const long long k = window_counter.fetch_add(1) + 1;
        if (res.nf_mask == 0 && should_inject_nan(inject_cfg, k)) {
            res.nf_mask = 1u;
            res.injected = true;
            res.injected_window = k;
        }
    }
    for (int t = 0; t < T && res.nf_row < 0; ++t) {
        if ((res.nf_mask >> t) & 1u) res.nf_row = t;
    }
    if (res.nf_row >= 0) res.nf_pos = pos_b != nullptr ? pos_b[res.nf_row] : last_pos0 + res.nf_row;
    return res;
}

inline std::string format_nonfinite_note(const NonfiniteEvalResult& r) {
    return r.injected ? format_nonfinite_note(r.injected_window) : std::string();
}

// Mirrors Verifier::add_routing (L1956-1968)
inline void add_routing_counts(const volatile int32_t* h_route, bool route_rec, int64_t lb, int64_t le, int max_t,
                               int64_t k, int last_t, float* usage, int64_t n_expert, int rows) {
    if (h_route == nullptr || !route_rec || usage == nullptr) return;
    rows = std::min(rows, last_t);
    for (int64_t l = lb; l < le; ++l) {
        for (int t = 0; t < rows; ++t) {
            const volatile int32_t* ids =
                h_route + (static_cast<size_t>(l) * static_cast<size_t>(max_t) + static_cast<size_t>(t)) *
                              static_cast<size_t>(k);
            for (int64_t j = 0; j < k; ++j) {
                const int32_t e = ids[j];
                if (e >= 0 && e < n_expert) {
                    usage[static_cast<size_t>(l) * static_cast<size_t>(n_expert) + static_cast<size_t>(e)] += 1.0f;
                }
            }
        }
    }
}

// Mirrors Verifier::window_logprobs computation + TSV formatting (L2659-2695)
inline std::string compute_window_logprobs(const float* h_logits, int64_t n_vocab, const int32_t* targets, int T,
                                           int64_t pos0, int32_t extra_id, int topk) {
    std::string out;
    if (h_logits == nullptr || n_vocab <= 0 || T <= 0 || targets == nullptr) return out;
    const int topk_clamped = std::clamp(topk, 0, static_cast<int>(std::min<int64_t>(256, n_vocab)));
    std::vector<int32_t> order;
    if (topk_clamped > 0) order.resize(static_cast<size_t>(n_vocab));
    char buf[256];
    for (int t = 0; t < T; ++t) {
        const float* const row = h_logits + static_cast<size_t>(t) * static_cast<size_t>(n_vocab);
        const int32_t tgt = targets[t];
        if (tgt < 0 || static_cast<int64_t>(tgt) >= n_vocab) continue;
        int64_t top = 0;
        for (int64_t v = 1; v < n_vocab; ++v) {
            if (row[v] > row[top]) top = v;
        }
        const double maxv = row[top];
        const bool has_extra = extra_id >= 0 && static_cast<int64_t>(extra_id) < n_vocab;
        double sum = 0.0;
        double sum_without = 0.0;
        for (int64_t v = 0; v < n_vocab; ++v) {
            const double e = std::exp(static_cast<double>(row[v]) - maxv);
            sum += e;
            if (v != static_cast<int64_t>(extra_id)) sum_without += e;
        }
        const double lse = maxv + std::log(std::max(sum, 1.0));
        const double extra = has_extra ? static_cast<double>(row[extra_id]) - lse : static_cast<double>(NAN);
        const double without = (has_extra && tgt != extra_id && sum_without > 0.0)
                                   ? static_cast<double>(row[tgt]) - (maxv + std::log(sum_without))
                                   : static_cast<double>(NAN);
        std::snprintf(buf, sizeof buf, "%lld\t%d\t%.9f\t%lld\t%.9f\t%d\t%.9f\t%.9f",
                      static_cast<long long>(pos0) + t, static_cast<int>(tgt), static_cast<double>(row[tgt]) - lse,
                      static_cast<long long>(top), maxv - lse, static_cast<int>(top == static_cast<int64_t>(tgt)),
                      extra, without);
        out += buf;
        if (topk_clamped > 0) {
            for (int64_t v = 0; v < n_vocab; ++v) order[static_cast<size_t>(v)] = static_cast<int32_t>(v);
            std::partial_sort(order.begin(), order.begin() + topk_clamped, order.end(),
                              [&](int32_t a, int32_t b) { return row[a] > row[b]; });
            for (int j = 0; j < topk_clamped; ++j) {
                std::snprintf(buf, sizeof buf, "\t%d:%.6f", order[static_cast<size_t>(j)],
                              static_cast<double>(row[order[static_cast<size_t>(j)]]) - lse);
                out += buf;
            }
        }
        out += '\n';
    }
    return out;
}

inline bool compute_window_logprobs(const float* h_logits, int64_t n_vocab, const int32_t* targets, int T,
                                    int64_t pos0, int32_t extra_id, int topk, std::FILE* out) {
    if (out == nullptr || h_logits == nullptr || n_vocab <= 0 || T <= 0 || targets == nullptr) return false;
    const std::string tsv = compute_window_logprobs(h_logits, n_vocab, targets, T, pos0, extra_id, topk);
    if (!tsv.empty()) std::fwrite(tsv.data(), 1, tsv.size(), out);
    std::fflush(out);
    return true;
}

}  // namespace archi_own::verify_planner_b70
