// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
//
// include_q4/archi/kernels/loop_bridge_q4.hpp - Wave 5b P1: public API of the Adaptive Looped bridge kernels of
// architec-q4 (Qwen4-35B-A3B).  Implemented by engine_q4/kernels/xe/loop_bridge_q4.cpp (static library archi_q4_loop_xe) on top of
// own/q4/kernels/loop_bridge_b70.hpp.  All pointers are device pointers; `stream` is the engine's opaque stream handle
// (nullptr = the compute queue).  Row layout everywhere: [T][8192] FP32 = [T][4 streams][2048].
//
// Disabled path: a LoopSidecarWeights with n_extra_passes == 0 uploads 0 B and a scratch of max_t <= 0 allocates 0 B.
#pragma once

#include "weights/loop_sidecar_q4.hpp"

#include <cstdint>
#include <string>

namespace archi::kernels {

/// Device image of a pre-folded LoopSidecarWeights: one arena holding the BF16 matrices and the FP32 norm / gate vectors.
struct LoopBridgeDeviceWeights {
    static constexpr int kMaxExtraPasses = 2;
    static constexpr int kMaxMixers = 4;

    // shared entry weights
    const float* entry_norm_s = nullptr;       ///< [8192] 1 + w
    const float* entry_norm_a = nullptr;       ///< [8192] 1 + w
    const uint16_t* entry_a = nullptr;         ///< BF16 [entry_rank, 16384]
    const uint16_t* entry_b = nullptr;         ///< BF16 [8192, entry_rank]
    const float* entry_gs_tanh[kMaxExtraPasses] = {nullptr, nullptr};   ///< [8192] per extra pass
    const float* entry_gm_eff[kMaxExtraPasses] = {nullptr, nullptr};    ///< [8192] per extra pass
    // mixers
    const float* mixer_norm[kMaxMixers] = {nullptr, nullptr, nullptr, nullptr};       ///< [8192] 1 + w
    const uint16_t* mixer_a[kMaxMixers] = {nullptr, nullptr, nullptr, nullptr};       ///< BF16 [mixer_rank, 8192]
    const uint16_t* mixer_b[kMaxMixers] = {nullptr, nullptr, nullptr, nullptr};       ///< BF16 [8192, mixer_rank]
    const float* mixer_g_eff[kMaxMixers][kMaxExtraPasses] = {};    ///< [8192]
    const float* mixer_dk_eff[kMaxMixers][kMaxExtraPasses] = {};   ///< [8192]

    int n_extra_passes = 0;
    int entry_rank = 0;
    int mixer_rank = 0;
    int n_mixers = 0;
    int mixer_layers[4] = {-1, -1, -1, -1};
    bool delta_rms_match = true;
    bool s_hat_mul_ref_rms = false;
    void* arena = nullptr;        ///< the one device allocation (nullptr while nothing is loaded)
    uint64_t arena_bytes = 0;

    bool loaded() const { return arena != nullptr && n_extra_passes > 0; }
    int find_mixer(int layer_idx) const {
        for (int s = 0; s < n_mixers; ++s)
            if (mixer_layers[s] == layer_idx) return s;
        return -1;
    }
};

/// Fixed-size scratch of the bridge matmuls, sized for `max_t` tokens (independent of the context length).
struct LoopBridgeScratch {
    float* ns = nullptr;      ///< [max_t, 8192]  normed s_prev / u_flat
    float* na = nullptr;      ///< [max_t, 8192]  normed anchor
    float* mid = nullptr;     ///< [max_t, max_rank]
    float* delta = nullptr;   ///< [max_t, 8192]
    void* arena = nullptr;
    uint64_t arena_bytes = 0;
    int max_t = 0;
    int max_rank = 0;
};

/// Test hook: -1 (default) = ARCHITEC_DISABLE_LOOP_FUSION decides, 0 = force the unfused reference kernels, 1 = force the fused ones.
void loop_bridge_set_fusion(int mode);

/// Uploads the folded weights.  Returns true with 0 B when host.n_extra_passes == 0.
bool loop_bridge_upload(const archi_own::q4_loop::LoopSidecarWeights& host, LoopBridgeDeviceWeights& dev, std::string& err);
void loop_bridge_free(LoopBridgeDeviceWeights& dev);

/// Allocates the scratch (0 B when max_t <= 0).  max_rank is the larger of entry_rank and mixer_rank.
bool loop_bridge_scratch_alloc(int max_t, int max_rank, LoopBridgeScratch& sc, std::string& err);
void loop_bridge_scratch_free(LoopBridgeScratch& sc);

/// out = PreFoldedFourStreamEntry(anchor = S_prelude, s_prev = S_core_exit_prev) for extra pass pass_idx (0 = pass 1).
/// out must not alias anchor / s_prev.
void loop_entry_q4(const float* anchor, const float* s_prev, const LoopBridgeDeviceWeights& w, int pass_idx, float* out,
                   const LoopBridgeScratch& sc, int T, void* stream);

/// out = PreFoldedGroupedCrossPassMixer of mixer slot `mixer_slot` for extra pass pass_idx.  x = R before the layer,
/// m_prev = S_core_exit_prev.  out must not alias m_prev.  out == x (in place) IS safe, fused and unfused: x is read only by the
/// work-item that later writes the same element (the whole-row RMS reductions finish before any write; the unfused blend is
/// elementwise and rms_match_rows only reads x as its reference), so there is no cross-thread read-after-write hazard.
void loop_mixer_q4(const float* x, const float* m_prev, const LoopBridgeDeviceWeights& w, int mixer_slot, int pass_idx, float* out,
                   const LoopBridgeScratch& sc, int T, void* stream);

/// out_syn[t] = 4 - 0.25 |sum_a s[t][a] / (|s[t][a]| + 1e-8)|^2.
void loop_hc_syndrome_l27_q4(const float* s_l27, float* out_syn, int T, void* stream);

/// Adaptive blend of the Core exits.  pass_stage 1: rows with !(syn1 <= tau1) && (syn2 <= tau2) take `cand` (the pass-1 exit);
/// pass_stage 2: rows with !(syn1 <= tau1) && !(syn2 <= tau2) take `cand` (the pass-2 exit).  `out_adapt` starts as S_0.
/// syn1 / syn2 are the buffers written by loop_hc_syndrome_l27_q4 (device or device-visible host memory); <= is the done test.
void loop_select_adapt_rows_q4(float* out_adapt, const float* cand, const float* syn1, const float* syn2, float tau1, float tau2,
                               int pass_stage, int T, void* stream);

/// LoopCD-Hidden in place on coda_in (identity for omega == 0).
void loop_cd_hidden_q4(float* coda_in, const float* ref_s, float omega, bool rms_match, bool per_stream, int T, void* stream);

/// MTP verify-window anchor conv (Spec 4.3): for token t of the window, the three prior taps come from
/// [history(3) | qkv_anchor[0..t-1]] (pass-0 anchor) and the current tap is qkv_pass[t].  history is not modified.
void loop_gdn_conv_l2_anchor_q4(const float* history, const float* qkv_anchor, const float* qkv_pass, const float* conv_w, float* h_out,
                                int channels, int qk_heads, float eps, int n_tok, void* stream);

/// MTP verify-window anchor recurrence (Spec 4.3): state_in (the anchor state before token 0) is read only, never written.
/// For t = 0 .. n_tok-1: y[t] from one delta-rule step of the pass-p inputs (h_pass, gate_pass, beta_pass) on the current
/// anchor state, then (t + 1 < n_tok) the anchor state advances with the pass-0 inputs (h_anchor, gate_anchor, beta_anchor).
/// The output norm + gate (silu per gdn_silu_gate()) uses z_pass and gamma; y_q8_1 (optional, 36-byte blocks) is the q8_1 image.
void loop_gdn_step_norm_anchor_q4(const float* state_in, const float* h_anchor, const float* gate_anchor, const float* beta_anchor,
                                  const float* h_pass, const float* gate_pass, const float* beta_pass, const float* z_pass,
                                  const float* gamma, float eps, float* y_out, int h_k, int h_v, int C, int n_tok, uint8_t* y_q8_1,
                                  void* stream);

/// QSA indexer snapshot (Spec 4.3): live -> snap for the rows from b0 = (*step_pos_ptr) / idx_block, n_blocks of them (<= kMaxSnapBlocks
/// for an n_tok <= 8 window of idx_block 4), plus idx_tail ((idx_block-1)*idx_dim floats) and idx_block_pos[0].  The BF16 mirror is
/// copied when both bf16 pointers are non-null.  step_pos_ptr is DEVICE memory (read when the kernel runs): graph-capturable.
constexpr int kLoopMaxSnapBlocks = 3;
void loop_qsa_idx_snap_q4(const float* idx_tail, const int32_t* idx_block_pos, const float* idx_pooled, const uint16_t* idx_pooled_bf16,
                          const int32_t* step_pos_ptr, int n_blocks, int idx_dim, int idx_block, int max_pooled_rows, float* snap_tail,
                          int32_t* snap_bpos, float* snap_pooled, uint16_t* snap_pooled_bf16, void* stream);
/// The exact inverse of loop_qsa_idx_snap_q4 (snap -> live) at the same b0.
void loop_qsa_idx_restore_q4(float* idx_tail, int32_t* idx_block_pos, float* idx_pooled, uint16_t* idx_pooled_bf16, const int32_t* step_pos_ptr,
                             int n_blocks, int idx_dim, int idx_block, int max_pooled_rows, const float* snap_tail, const int32_t* snap_bpos,
                             const float* snap_pooled, const uint16_t* snap_pooled_bf16, void* stream);

// ---------------------------------------------------------------------------------------------------------------------
// Global loop runtime registry (the cvec() pattern: one process-wide object, filled once at startup).  Disabled = 0 B.
// ---------------------------------------------------------------------------------------------------------------------

struct LoopRuntimeStats {
    uint64_t tokens = 0;       ///< rows that went through the loop
    uint64_t p1 = 0;           ///< rows that exited after 1 pass
    uint64_t p2 = 0;           ///< rows that exited after 2 passes
    uint64_t p3 = 0;           ///< rows that ran 3 passes
    uint64_t passes_sum = 0;   ///< sum of the passes of all rows
    uint64_t windows = 0;      ///< windows recorded
};

/// !cfg.is_active(): inactive, 0 B, true.  Else loads + pre-folds the sidecar (t_fold = 3 in Auto, else effective_passes), uploads it and
/// stores the resolved config (cd_rms_match / cd_per_stream from the sidecar json).  False + err on a missing / corrupt adapter.
bool loop_runtime_init(const archi_own::q4_loop::LoopConfig& cfg, std::string& err);
void loop_runtime_free();
bool loop_runtime_active();
const archi_own::q4_loop::LoopConfig& loop_runtime_config();
const LoopBridgeDeviceWeights& loop_runtime_weights();
/// One window: n_p1 / n_p2 / n_p3 rows that took 1 / 2 / 3 passes.
void loop_runtime_record_stats(int n_p1, int n_p2, int n_p3);
LoopRuntimeStats loop_runtime_stats();
void loop_runtime_reset_stats();

}  // namespace archi::kernels
