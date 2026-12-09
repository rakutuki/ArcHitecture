// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/m52_m53_flags_b70.hpp - ArcHitecture X1: the environment switches of the own/ decode kernels (M5-2, M5-3).
// Pure MIT, header only, free of SYCL and of any engine header.  Default on.
//
// M5-2 (decode_gdn_b70.hpp, decode_ops_b70.hpp): ARCHI_M52_OWN=0 is the master switch (every M5-2 kernel off);
// ARCHI_DECODE_GDN_OWN=0 / ARCHI_DECODE_OPS_OWN=0 switch a group off; ARCHI_DECODE_GDN_MASK (default 15) and
// ARCHI_DECODE_OPS_MASK (default 63) pick kernels:
//   GDN  1 gdn_ab_multi, 2 gdn_step_norm_multi, 4 gdn_state_commit (and the batched commit), 8 gdn_conv_l2_multi + conv commit
//   ops  1 native q8_1 quantizer + swiglu, 2 quantize_q8_1_rows, 4 moe combine, 8 row scales + f32_to_bf16, 16 resident_plan,
//        32 doorbell + copies from mapped memory
// M5-3 (qsa_ops_b70.hpp, bf16_gemv_b70.hpp, head_embed_ple_b70.hpp): ARCHI_M53_OWN=0 master; ARCHI_QSA_OPS_OWN=0 /
// ARCHI_BF16_GEMV_OWN=0 / ARCHI_HEAD_EMBED_OWN=0 group off; ARCHI_QSA_OPS_MASK (255), ARCHI_BF16_GEMV_MASK (15) and
// ARCHI_HEAD_EMBED_MASK (251) pick kernels:
//   qsa   1 prefill_rope, 2 prefill_kv_append, 4 qsa_rms_norm_rope, 8 kv_append_q8_steps, 16 qsa_indexer_append_*,
//         32 qsa_gate_apply, 64 kv_append_q4 / _steps, 128 fwht256
//   bf16  1 mmvf multi, 2 mmvf single / aux, 4 fused_gr_read BF16 (norm + up), 8 its down kernel with the token tile (off: tile 1)
//   head  1 sample_greedy, 2 logits_nonfinite_rows, 4 sample + nonfinite fused (verify.cpp), 8 iq_embed_rows,
//         16 broadcast_streams / gr_broadcast, 32 ple_postops_batch* + to_bf16 / to_f16, 64 gr_write_multi,
//         128 copy_from_mapped / copy_indexed
// Each mask is read once (the first call): a decode window is recorded once.
#pragma once

#include <atomic>
#include "runtime/env_b70.hpp"
#include <cstdio>
#include <cstdlib>

namespace own::flags {

/// true unless `var` is set and starts with '0'
inline bool master_on(const char* var) {
    const char* v = archi::env::get(var);
    return !(v != nullptr && v[0] == '0');
}

/// the kernel mask of one group: 0 if the master or the group variable says off, else the mask variable or `def`
inline int group_mask(bool master, const char* group_var, const char* mask_var, int def) {
    if (!master) return 0;
    const char* g = archi::env::get(group_var);
    if (g != nullptr && g[0] != 0 && std::atoi(g) == 0) return 0;
    const char* m = archi::env::get(mask_var);
    return (m != nullptr && m[0] != 0) ? std::atoi(m) : def;
}

inline bool m52_master_on() { static const bool on = master_on("ARCHI_M52_OWN"); return on; }
inline bool m53_master_on() { static const bool on = master_on("ARCHI_M53_OWN"); return on; }
inline int m52_mask(const char* g, const char* m, int def) { return group_mask(m52_master_on(), g, m, def); }
inline int m53_mask(const char* g, const char* m, int def) { return group_mask(m53_master_on(), g, m, def); }

inline bool decode_gdn_own_on(int bit) {
    static const int mask = m52_mask("ARCHI_DECODE_GDN_OWN", "ARCHI_DECODE_GDN_MASK", 15);
    const bool on = (mask & bit) != 0;
    if (on) {
        static std::atomic<bool> said{false};
        if (!said.exchange(true)) std::fprintf(stderr, "architec: decode GDN (own) on\n");
    }
    return on;
}
inline bool decode_ops_own_on(int bit) {
    static const int mask = m52_mask("ARCHI_DECODE_OPS_OWN", "ARCHI_DECODE_OPS_MASK", 63);
    return (mask & bit) != 0;
}
inline bool qsa_ops_own_on(int bit) {
    static const int mask = m53_mask("ARCHI_QSA_OPS_OWN", "ARCHI_QSA_OPS_MASK", 255);
    return (mask & bit) != 0;
}
inline bool bf16_gemv_own_on(int bit) {
    static const int mask = m53_mask("ARCHI_BF16_GEMV_OWN", "ARCHI_BF16_GEMV_MASK", 15);
    return (mask & bit) != 0;
}
inline bool head_embed_own_on(int bit) {
    // default 251 = 255 without bit 4 (sample + nonfinite fused): B70 measured the two separate kernels 6.7 us faster.
    static const int mask = m53_mask("ARCHI_HEAD_EMBED_OWN", "ARCHI_HEAD_EMBED_MASK", 251);
    return (mask & bit) != 0;
}

}  // namespace own::flags
