// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
//
// engine_q4/kernels/xe/loop_bridge_q4.cpp - Wave 5b P1: host side of the Adaptive Looped bridge kernels (archi/kernels/loop_bridge_q4.hpp).
// Built into its own static library archi_q4_loop_xe with -fno-fast-math ONLY (no -ffp-contract=off): the SPIR-V of
// architec-q4.exe must keep its ContractionOff count, and none of these kernels needs bit-exact contraction control.
#include "archi/kernels/loop_bridge_q4.hpp"

#include "archi/core/device.hpp"
#include "archi/core/gpu.hpp"
#include "archi/core/runtime.hpp"
#include "archi/kernels/gdn.hpp"
#include "kernels/loop_bridge_b70.hpp"

#include <atomic>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

namespace archi::kernels {
namespace {
namespace lb = ::own::loop_bridge_b70;
using ::archi_own::q4_loop::LoopConfig;
using ::archi_own::q4_loop::LoopSidecarWeights;

constexpr int kS = LoopSidecarWeights::kStreamDim;
std::atomic<int> g_fusion_override{-1};   // -1 = ARCHITEC_DISABLE_LOOP_FUSION decides, 0 = unfused, 1 = fused

sycl::queue& queue_of(void* stream) { return core::Runtime::get().stream(stream); }
bool fused_now() {
    const int o = g_fusion_override.load(std::memory_order_relaxed);
    return o < 0 ? !LoopConfig::fusion_disabled() : o != 0;
}
[[noreturn]] void bad(const char* what) { throw core::DeviceError(std::string("loop bridge: ") + what); }

uint64_t align256(uint64_t v) { return (v + 255u) & ~uint64_t(255); }

/// Host staging of the one device arena: each blob lands on a 256-byte boundary.
struct Packer {
    std::vector<uint8_t> buf;
    uint64_t add(const void* p, size_t bytes) {
        const uint64_t off = align256(buf.size());
        buf.resize((size_t) off + bytes);
        if (bytes > 0) std::memcpy(buf.data() + off, p, bytes);
        return off;
    }
    uint64_t add_f(const std::vector<float>& v) { return add(v.data(), v.size() * sizeof(float)); }
    uint64_t add_h(const std::vector<uint16_t>& v) { return add(v.data(), v.size() * sizeof(uint16_t)); }
};
}  // namespace

void loop_bridge_set_fusion(int mode) { g_fusion_override.store(mode < 0 ? -1 : (mode ? 1 : 0)); }

bool loop_bridge_upload(const LoopSidecarWeights& host, LoopBridgeDeviceWeights& dev, std::string& err) {
    loop_bridge_free(dev);
    if (host.n_extra_passes == 0) return true;   // disabled: 0 B
    const int np = host.n_extra_passes;
    if (np < 0 || np > LoopSidecarWeights::kMaxExtraPasses) { err = "loop bridge: bad n_extra_passes"; return false; }
    if (host.n_mixers < 1 || host.n_mixers > LoopSidecarWeights::kMaxMixers) { err = "loop bridge: bad n_mixers"; return false; }
    if (host.entry_rank <= 0 || host.mixer_rank <= 0) { err = "loop bridge: bad rank"; return false; }
    const size_t er = (size_t) host.entry_rank, mr = (size_t) host.mixer_rank;
    auto ok_f = [&](const std::vector<float>& v) { return v.size() == (size_t) kS; };
    bool ok = ok_f(host.entry_norm_s_1pw) && ok_f(host.entry_norm_a_1pw) && host.entry_a_bf16.size() == er * 2 * kS &&
              host.entry_b_bf16.size() == (size_t) kS * er;
    for (int p = 0; p < np && ok; ++p) ok = ok_f(host.entry_pass[p].gs_tanh) && ok_f(host.entry_pass[p].gm_eff);
    for (int m = 0; m < host.n_mixers && ok; ++m) {
        const auto& mx = host.mixers[m];
        ok = ok_f(mx.norm_1pw) && mx.mix_a_bf16.size() == mr * kS && mx.mix_b_bf16.size() == (size_t) kS * mr;
        for (int p = 0; p < np && ok; ++p) ok = ok_f(mx.pass[p].g_eff) && ok_f(mx.pass[p].dk_eff);
    }
    if (!ok) { err = "loop bridge: host weights have inconsistent sizes"; return false; }

    Packer pk;
    struct Off {
        uint64_t ns, na, ea, eb;
        uint64_t gs[2], gm[2];
        uint64_t mn[4], ma[4], mb[4], mg[4][2], mk[4][2];
    } off{};
    off.ns = pk.add_f(host.entry_norm_s_1pw);
    off.na = pk.add_f(host.entry_norm_a_1pw);
    off.ea = pk.add_h(host.entry_a_bf16);
    off.eb = pk.add_h(host.entry_b_bf16);
    for (int p = 0; p < np; ++p) { off.gs[p] = pk.add_f(host.entry_pass[p].gs_tanh); off.gm[p] = pk.add_f(host.entry_pass[p].gm_eff); }
    for (int m = 0; m < host.n_mixers; ++m) {
        const auto& mx = host.mixers[m];
        off.mn[m] = pk.add_f(mx.norm_1pw);
        off.ma[m] = pk.add_h(mx.mix_a_bf16);
        off.mb[m] = pk.add_h(mx.mix_b_bf16);
        for (int p = 0; p < np; ++p) { off.mg[m][p] = pk.add_f(mx.pass[p].g_eff); off.mk[m][p] = pk.add_f(mx.pass[p].dk_eff); }
    }
    const uint64_t total = align256(pk.buf.size());
    pk.buf.resize((size_t) total);
    void* arena = gpu::alloc_device((size_t) total);
    if (arena == nullptr) { err = "loop bridge: device allocation of " + std::to_string(total) + " bytes failed"; return false; }
    if (!gpu::copy(arena, pk.buf.data(), (size_t) total)) {
        gpu::free(arena);
        err = "loop bridge: upload failed";
        return false;
    }
    const auto* b = static_cast<const uint8_t*>(arena);
    auto F = [&](uint64_t o) { return reinterpret_cast<const float*>(b + o); };
    auto H = [&](uint64_t o) { return reinterpret_cast<const uint16_t*>(b + o); };
    LoopBridgeDeviceWeights d;
    d.entry_norm_s = F(off.ns);
    d.entry_norm_a = F(off.na);
    d.entry_a = H(off.ea);
    d.entry_b = H(off.eb);
    for (int p = 0; p < np; ++p) { d.entry_gs_tanh[p] = F(off.gs[p]); d.entry_gm_eff[p] = F(off.gm[p]); }
    for (int m = 0; m < host.n_mixers; ++m) {
        d.mixer_norm[m] = F(off.mn[m]);
        d.mixer_a[m] = H(off.ma[m]);
        d.mixer_b[m] = H(off.mb[m]);
        d.mixer_layers[m] = host.mixers[m].layer_idx;
        for (int p = 0; p < np; ++p) { d.mixer_g_eff[m][p] = F(off.mg[m][p]); d.mixer_dk_eff[m][p] = F(off.mk[m][p]); }
    }
    d.n_extra_passes = np;
    d.entry_rank = host.entry_rank;
    d.mixer_rank = host.mixer_rank;
    d.n_mixers = host.n_mixers;
    d.delta_rms_match = host.delta_rms_match;
    d.s_hat_mul_ref_rms = host.s_hat_mul_ref_rms;
    d.arena = arena;
    d.arena_bytes = total;
    dev = d;
    return true;
}

void loop_bridge_free(LoopBridgeDeviceWeights& dev) {
    if (dev.arena != nullptr) gpu::free(dev.arena);
    dev = LoopBridgeDeviceWeights{};
}

bool loop_bridge_scratch_alloc(int max_t, int max_rank, LoopBridgeScratch& sc, std::string& err) {
    loop_bridge_scratch_free(sc);
    if (max_t <= 0) return true;   // disabled: 0 B
    if (max_rank <= 0 || max_rank > 8192) { err = "loop bridge: bad scratch rank"; return false; }
    const uint64_t row = (uint64_t) max_t * kS * sizeof(float);
    const uint64_t mid = align256((uint64_t) max_t * (uint64_t) max_rank * sizeof(float));
    const uint64_t total = 3 * row + mid;   // row is a multiple of 256: kS * 4 = 32 KiB
    void* arena = gpu::alloc_device((size_t) total);
    if (arena == nullptr) { err = "loop bridge: scratch allocation of " + std::to_string(total) + " bytes failed"; return false; }
    auto* b = static_cast<uint8_t*>(arena);
    sc.ns = reinterpret_cast<float*>(b);
    sc.na = reinterpret_cast<float*>(b + row);
    sc.delta = reinterpret_cast<float*>(b + 2 * row);
    sc.mid = reinterpret_cast<float*>(b + 3 * row);
    sc.arena = arena;
    sc.arena_bytes = total;
    sc.max_t = max_t;
    sc.max_rank = max_rank;
    return true;
}

void loop_bridge_scratch_free(LoopBridgeScratch& sc) {
    if (sc.arena != nullptr) gpu::free(sc.arena);
    sc = LoopBridgeScratch{};
}

void loop_entry_q4(const float* anchor, const float* s_prev, const LoopBridgeDeviceWeights& w, int pass_idx, float* out, const LoopBridgeScratch& sc,
                   int T, void* stream) {
    if (!w.loaded()) bad("entry: no weights loaded");
    if (pass_idx < 0 || pass_idx >= w.n_extra_passes) bad("entry: bad pass index");
    if (T < 1 || T > sc.max_t || sc.arena == nullptr || sc.max_rank < w.entry_rank) bad("entry: bad T or scratch");
    lb::entry(queue_of(stream), fused_now(), anchor, s_prev, w.entry_norm_s, w.entry_norm_a, w.entry_a, w.entry_b, w.entry_rank,
              w.entry_gs_tanh[pass_idx], w.entry_gm_eff[pass_idx], w.delta_rms_match, w.s_hat_mul_ref_rms, sc.ns, sc.na, sc.mid, sc.delta, out, T);
}

void loop_mixer_q4(const float* x, const float* m_prev, const LoopBridgeDeviceWeights& w, int mixer_slot, int pass_idx, float* out,
                   const LoopBridgeScratch& sc, int T, void* stream) {
    if (!w.loaded()) bad("mixer: no weights loaded");
    if (mixer_slot < 0 || mixer_slot >= w.n_mixers) bad("mixer: bad mixer slot");
    if (pass_idx < 0 || pass_idx >= w.n_extra_passes) bad("mixer: bad pass index");
    if (T < 1 || T > sc.max_t || sc.arena == nullptr || sc.max_rank < w.mixer_rank) bad("mixer: bad T or scratch");
    lb::mixer(queue_of(stream), fused_now(), x, m_prev, w.mixer_norm[mixer_slot], w.mixer_a[mixer_slot], w.mixer_b[mixer_slot], w.mixer_rank,
              w.mixer_g_eff[mixer_slot][pass_idx], w.mixer_dk_eff[mixer_slot][pass_idx], w.delta_rms_match, sc.ns, sc.mid, sc.delta, out, T);
}

void loop_hc_syndrome_l27_q4(const float* s_l27, float* out_syn, int T, void* stream) {
    if (T < 1) bad("syndrome: bad T");
    lb::hc_syndrome_l27(queue_of(stream), s_l27, out_syn, T);
}

void loop_select_adapt_rows_q4(float* out_adapt, const float* cand, const float* syn1, const float* syn2, float tau1, float tau2, int pass_stage,
                               int T, void* stream) {
    if (T < 1 || (pass_stage != 1 && pass_stage != 2)) bad("select: bad T or pass_stage");
    lb::select_adapt_rows(queue_of(stream), out_adapt, cand, syn1, syn2, tau1, tau2, pass_stage, T);
}

void loop_cd_hidden_q4(float* coda_in, const float* ref_s, float omega, bool rms_match, bool per_stream, int T, void* stream) {
    if (T < 1) bad("cd_hidden: bad T");
    if (omega == 0.0f) return;   // disabled: exact identity, no launch
    lb::cd_hidden(queue_of(stream), coda_in, ref_s, omega, rms_match, per_stream, T);
}

void loop_gdn_conv_l2_anchor_q4(const float* history, const float* qkv_anchor, const float* qkv_pass, const float* conv_w, float* h_out, int channels,
                                int qk_heads, float eps, int n_tok, void* stream) {
    if (channels <= 0 || channels % lb::kS != 0 || qk_heads < 0 || n_tok < 1 || n_tok > lb::kMaxT) bad("gdn conv anchor: bad arguments");
    lb::gdn_conv_l2_anchor(queue_of(stream), history, qkv_anchor, qkv_pass, conv_w, h_out, channels, qk_heads, eps, n_tok);
}

void loop_gdn_step_norm_anchor_q4(const float* state_in, const float* h_anchor, const float* gate_anchor, const float* beta_anchor, const float* h_pass,
                                  const float* gate_pass, const float* beta_pass, const float* z_pass, const float* gamma, float eps, float* y_out,
                                  int h_k, int h_v, int C, int n_tok, uint8_t* y_q8_1, void* stream) {
    if (h_k <= 0 || h_v <= 0 || h_v % h_k != 0 || C % lb::kS != 0 || C != (2 * h_k + h_v) * lb::kS || n_tok < 1 || n_tok > lb::kMaxT)
        bad("gdn step anchor: bad arguments");
    if (y_q8_1 != nullptr && (lb::kS * h_v) % 32 != 0) bad("gdn step anchor: q8_1 blocks need 32 | value_dim");
    lb::gdn_step_norm_anchor(queue_of(stream), gdn_silu_gate(), state_in, h_anchor, gate_anchor, beta_anchor, h_pass, gate_pass, beta_pass, z_pass,
                             gamma, eps, y_out, h_k, h_v, C, n_tok, y_q8_1);
}

void loop_qsa_idx_snap_q4(const float* idx_tail, const int32_t* idx_block_pos, const float* idx_pooled, const uint16_t* idx_pooled_bf16,
                          const int32_t* step_pos_ptr, int n_blocks, int idx_dim, int idx_block, int max_pooled_rows, float* snap_tail,
                          int32_t* snap_bpos, float* snap_pooled, uint16_t* snap_pooled_bf16, void* stream) {
    if (n_blocks < 1 || n_blocks > kLoopMaxSnapBlocks || idx_dim <= 0 || idx_block < 2 || max_pooled_rows < 1 || step_pos_ptr == nullptr)
        bad("qsa idx snap: bad arguments");
    lb::qsa_idx_move<true>(queue_of(stream), const_cast<float*>(idx_tail), const_cast<int32_t*>(idx_block_pos), const_cast<float*>(idx_pooled),
                           const_cast<uint16_t*>(idx_pooled_bf16), step_pos_ptr, n_blocks, idx_dim, idx_block, max_pooled_rows, snap_tail,
                           snap_bpos, snap_pooled, snap_pooled_bf16);
}

void loop_qsa_idx_restore_q4(float* idx_tail, int32_t* idx_block_pos, float* idx_pooled, uint16_t* idx_pooled_bf16, const int32_t* step_pos_ptr,
                             int n_blocks, int idx_dim, int idx_block, int max_pooled_rows, const float* snap_tail, const int32_t* snap_bpos,
                             const float* snap_pooled, const uint16_t* snap_pooled_bf16, void* stream) {
    if (n_blocks < 1 || n_blocks > kLoopMaxSnapBlocks || idx_dim <= 0 || idx_block < 2 || max_pooled_rows < 1 || step_pos_ptr == nullptr)
        bad("qsa idx restore: bad arguments");
    lb::qsa_idx_move<false>(queue_of(stream), idx_tail, idx_block_pos, idx_pooled, idx_pooled_bf16, step_pos_ptr, n_blocks, idx_dim, idx_block,
                            max_pooled_rows, const_cast<float*>(snap_tail), const_cast<int32_t*>(snap_bpos), const_cast<float*>(snap_pooled),
                            const_cast<uint16_t*>(snap_pooled_bf16));
}

// ---------------------------------------------------------------------------------------------------------------------
// Runtime registry (the cvec() pattern: a process-wide object behind accessor functions)
// ---------------------------------------------------------------------------------------------------------------------
namespace {
struct LoopRuntime {
    bool active = false;
    LoopConfig cfg;
    LoopBridgeDeviceWeights w;
    std::atomic<uint64_t> tokens{0}, p1{0}, p2{0}, p3{0}, passes_sum{0}, windows{0};
};
LoopRuntime& rt() {
    static LoopRuntime r;
    return r;
}
}  // namespace

bool loop_runtime_init(const LoopConfig& cfg, std::string& err) {
    LoopRuntime& r = rt();
    loop_runtime_free();
    if (!cfg.is_active()) return true;   // disabled: inactive, 0 B
    LoopConfig resolved = cfg;
    const auto mode = cfg.effective_mode();
    const int t_fold = (mode == ::archi_own::q4_loop::LoopMode::Auto) ? 3 : cfg.effective_passes();
    // LoopCD-Hidden's rms options come from the sidecar json (the CLI carries only omega and the reference pass)
    {
        std::string st_path, js_path;
        if (!::archi_own::q4_loop::resolve_loop_adapter_paths(cfg.adapter_path, st_path, js_path, err)) return false;
        if (!js_path.empty()) {
            std::ifstream in(js_path, std::ios::binary);
            if (!in) { err = "loop sidecar: cannot open " + js_path; return false; }
            const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            ::archi_own::q4_loop::LoopSidecarMeta meta;
            if (!::archi_own::q4_loop::parse_loop_sidecar_json(text, meta, err)) return false;
            resolved.cd_rms_match = meta.loop_cd_rms_match;
            resolved.cd_per_stream = meta.loop_cd_rms_mode != "global";
        }
    }
    LoopSidecarWeights host;
    if (!::archi_own::q4_loop::load_and_prefold_loop_sidecar(cfg.adapter_path, t_fold, host, err)) return false;
    LoopBridgeDeviceWeights dev;
    if (!loop_bridge_upload(host, dev, err)) return false;
    r.cfg = resolved;
    r.w = dev;
    r.active = dev.loaded();
    loop_runtime_reset_stats();
    return true;
}

void loop_runtime_free() {
    LoopRuntime& r = rt();
    loop_bridge_free(r.w);
    r.active = false;
    r.cfg = LoopConfig{};
}
bool loop_runtime_active() { return rt().active; }
const LoopConfig& loop_runtime_config() { return rt().cfg; }
const LoopBridgeDeviceWeights& loop_runtime_weights() { return rt().w; }

void loop_runtime_record_stats(int n_p1, int n_p2, int n_p3) {
    LoopRuntime& r = rt();
    n_p1 = n_p1 < 0 ? 0 : n_p1; n_p2 = n_p2 < 0 ? 0 : n_p2; n_p3 = n_p3 < 0 ? 0 : n_p3;
    r.p1 += (uint64_t) n_p1; r.p2 += (uint64_t) n_p2; r.p3 += (uint64_t) n_p3;
    r.tokens += (uint64_t) (n_p1 + n_p2 + n_p3);
    r.passes_sum += (uint64_t) (n_p1 + 2 * n_p2 + 3 * n_p3);
    r.windows += 1;
}
LoopRuntimeStats loop_runtime_stats() {
    LoopRuntime& r = rt();
    LoopRuntimeStats s;
    s.tokens = r.tokens; s.p1 = r.p1; s.p2 = r.p2; s.p3 = r.p3; s.passes_sum = r.passes_sum; s.windows = r.windows;
    return s;
}
void loop_runtime_reset_stats() {
    LoopRuntime& r = rt();
    r.tokens = 0; r.p1 = 0; r.p2 = 0; r.p3 = 0; r.passes_sum = 0; r.windows = 0;
}

}  // namespace archi::kernels
