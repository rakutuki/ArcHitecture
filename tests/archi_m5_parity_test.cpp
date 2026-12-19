// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// tests/archi_m5_parity_test.cpp - Phase M5-1 & M5-2 full-stack synthetic 2-shard GGUF parity test:
//   * Builds a tiny 2-shard NemoChonk GGUF (dim=128, 5 trunk layers + dummy blk.5 MTP layer to verify ignore)
//     covering ALL 4 block kinds:
//       blk.0 = GdpDense (GDP + Dense FFN)
//       blk.1 = GdpOnly  (Standalone GDP, NO FFN tensors!)
//       blk.2 = GdpMoe   (GDP + Latent Shortcut MoE MXFP4)
//       blk.3 = DsaMoe   (DSA NoPE + FP8 KV + Lightning Indexer top_k=4 + Latent Shortcut MoE MXFP4)
//       blk.4 = GdpDense (GDP + Dense FFN)
//   * Exercises hybrid L1 VRAM (half of experts) + CPU AVX-512/AVX2 cold async overlap (other half).
//   * Verifies:
//       1. Pure CPU FP32 reference vs SYCL GPU M5Engine Prefill (6 tokens -> triggers DSA sparse top_k=4!)
//          and Decode (1 token) logits match with max_abs < 1e-4.
//       2. ControlVector OFF = 0-ULP bit-identical & 0 B extra VRAM.
//       3. ControlVector ON (Rank-2 project & add GGUF) GPU vs CPU reference exact parity (< 1e-4).
//       4. ACVI -> run_cvec_tap -> ACVT roundtrip (3-stream average + probe tokens).
//       5. TurnCheckpoint state-key guard (cvec_on, cvec_mode, cvec_scale1, cvec_scale2) prevents stale reuse.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "../engine_m5/core/m5_engine.hpp"
#include "ds4/kernels/mxfp4_b70.hpp"

namespace {

// ---- Minimal GGUF v3 writer for synthetic 2-shard & ControlVector test files ----
struct GgufWriter {
    struct Kv {
        std::string key;
        uint32_t vtype;
        std::vector<uint8_t> payload;
    };
    struct Tensor {
        std::string name;
        std::vector<uint64_t> ne;
        uint32_t gtype;
        std::vector<uint8_t> data;
    };
    std::vector<Kv> kvs;
    std::vector<Tensor> tensors;

    template <typename T>
    static void append_val(std::vector<uint8_t>& buf, const T& v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        buf.insert(buf.end(), p, p + sizeof(T));
    }
    static void append_str(std::vector<uint8_t>& buf, const std::string& s) {
        const uint64_t ln = s.size();
        append_val(buf, ln);
        buf.insert(buf.end(), s.begin(), s.end());
    }

    void add_str(const std::string& k, const std::string& v) {
        Kv kv{k, 8u, {}};
        append_str(kv.payload, v);
        kvs.push_back(std::move(kv));
    }
    void add_u32(const std::string& k, uint32_t v) {
        Kv kv{k, 4u, {}};
        append_val(kv.payload, v);
        kvs.push_back(std::move(kv));
    }
    void add_f32(const std::string& k, float v) {
        Kv kv{k, 6u, {}};
        append_val(kv.payload, v);
        kvs.push_back(std::move(kv));
    }
    void add_bool(const std::string& k, bool v) {
        Kv kv{k, 7u, {}};
        const uint8_t b = v ? 1u : 0u;
        append_val(kv.payload, b);
        kvs.push_back(std::move(kv));
    }
    void add_u32_arr(const std::string& k, const std::vector<uint32_t>& arr) {
        Kv kv{k, 9u, {}};
        const uint32_t et = 4u;
        const uint64_t cnt = arr.size();
        append_val(kv.payload, et);
        append_val(kv.payload, cnt);
        for (uint32_t v : arr) append_val(kv.payload, v);
        kvs.push_back(std::move(kv));
    }
    void add_f32_arr(const std::string& k, const std::vector<float>& arr) {
        Kv kv{k, 9u, {}};
        const uint32_t et = 6u;
        const uint64_t cnt = arr.size();
        append_val(kv.payload, et);
        append_val(kv.payload, cnt);
        for (float v : arr) append_val(kv.payload, v);
        kvs.push_back(std::move(kv));
    }

    void add_tensor_f32(const std::string& name, std::vector<uint64_t> ne, const std::vector<float>& vals) {
        Tensor t{name, std::move(ne), archi_own::m5_io::kGgmlTypeF32, {}};
        t.data.resize(vals.size() * sizeof(float));
        std::memcpy(t.data.data(), vals.data(), t.data.size());
        tensors.push_back(std::move(t));
    }
    void add_tensor_bf16(const std::string& name, std::vector<uint64_t> ne, const std::vector<float>& vals) {
        Tensor t{name, std::move(ne), archi_own::m5_io::kGgmlTypeBf16, {}};
        t.data.resize(vals.size() * 2u);
        auto* dst = reinterpret_cast<uint16_t*>(t.data.data());
        for (size_t i = 0; i < vals.size(); ++i) dst[i] = archi_own::m5_io::f32_to_bf16(vals[i]);
        tensors.push_back(std::move(t));
    }
    void add_tensor_mxfp4(const std::string& name, uint64_t K, uint64_t N, uint64_t E, const std::vector<float>& vals) {
        const size_t rb = archi_own::ds4_mxfp4::mxfp4_row_bytes((size_t) K);
        Tensor t{name, {K, N, E}, archi_own::m5_io::kGgmlTypeMxfp4, {}};
        t.data.resize((size_t) (N * E) * rb);
        for (uint64_t r = 0; r < N * E; ++r) {
            archi_own::ds4_mxfp4::quantize_row_mxfp4_cpu(
                vals.data() + (size_t) r * K, t.data.data() + (size_t) r * rb, (uint32_t) K);
        }
        tensors.push_back(std::move(t));
    }

    bool write(const std::string& path) const {
        std::vector<uint8_t> hdr;
        const char magic[4] = {'G', 'G', 'U', 'F'};
        hdr.insert(hdr.end(), magic, magic + 4);
        append_val<uint32_t>(hdr, 3u);
        append_val<uint64_t>(hdr, tensors.size());
        append_val<uint64_t>(hdr, kvs.size());
        for (const auto& kv : kvs) {
            append_str(hdr, kv.key);
            append_val<uint32_t>(hdr, kv.vtype);
            hdr.insert(hdr.end(), kv.payload.begin(), kv.payload.end());
        }
        uint64_t cur_off = 0u;
        std::vector<uint64_t> offsets;
        offsets.reserve(tensors.size());
        for (const auto& t : tensors) {
            cur_off = (cur_off + 31ull) & ~31ull;
            offsets.push_back(cur_off);
            append_str(hdr, t.name);
            append_val<uint32_t>(hdr, (uint32_t) t.ne.size());
            for (uint64_t d : t.ne) append_val<uint64_t>(hdr, d);
            append_val<uint32_t>(hdr, t.gtype);
            append_val<uint64_t>(hdr, cur_off);
            cur_off += t.data.size();
        }
        const size_t data_base = (hdr.size() + 31u) & ~31u;
        hdr.resize(data_base, 0u);

        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        f.write(reinterpret_cast<const char*>(hdr.data()), (std::streamsize) hdr.size());
        uint64_t written = 0u;
        for (size_t i = 0; i < tensors.size(); ++i) {
            while (written < offsets[i]) {
                char z = 0;
                f.write(&z, 1);
                ++written;
            }
            f.write(reinterpret_cast<const char*>(tensors[i].data.data()), (std::streamsize) tensors[i].data.size());
            written += tensors[i].data.size();
        }
        return f.good();
    }
};

std::vector<float> det_vec(size_t n, uint32_t seed, float scale) {
    std::vector<float> v(n);
    uint64_t s = 0x9E3779B97F4A7C15ull ^ ((uint64_t) seed * 0xBF58476D1CE4E5B9ull);
    for (size_t i = 0; i < n; ++i) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        const float u = (float) ((int32_t) (s >> 33) - (1 << 30)) / (float) (1 << 30);
        v[i] = u * scale;
    }
    return v;
}

/// Pure CPU FP32 reference forward pass over an M5GgufModel (all 4 block kinds + optional CVec).
struct CpuM5Ref {
    const archi_own::m5_io::M5GgufModel& m;
    const archi_own::m5_cvec::M5CvecHostData* cvec = nullptr;
    bool cvec_on = false;
    float cvec_s1 = 1.0f;
    float cvec_s2 = 1.0f;
    float cvec_s3 = 1.0f;
    float cvec_s4 = 1.0f;
    float cvec_s5 = 1.0f;
    float cvec_s6 = 1.0f;

    struct DsaState {
        std::vector<uint8_t> k_fp8, v_fp8, ik_fp8;
        std::vector<float> k_sc, v_sc, ik_sc;
    };
    struct GdpState {
        std::vector<float> S, conv;
    };
    std::vector<DsaState> dsa_st;
    std::vector<GdpState> gdp_st;

    explicit CpuM5Ref(const archi_own::m5_io::M5GgufModel& model, uint32_t max_ctx) : m(model) {
        const auto& hp = m.hparams();
        dsa_st.resize(hp.num_dsa_layers());
        for (auto& ds : dsa_st) {
            ds.k_fp8.assign((size_t) max_ctx * hp.head_dim, 0u);
            ds.v_fp8.assign((size_t) max_ctx * hp.head_dim, 0u);
            ds.ik_fp8.assign((size_t) max_ctx * hp.indexer_head_dim, 0u);
            ds.k_sc.assign(max_ctx, 1.0f);
            ds.v_sc.assign(max_ctx, 1.0f);
            ds.ik_sc.assign(max_ctx, 1.0f);
        }
        gdp_st.resize(hp.num_gdp_layers());
        for (auto& gs : gdp_st) {
            gs.S.assign((size_t) hp.ssm_n_group * hp.ssm_d_state * hp.d_v(), 0.0f);
            gs.conv.assign((size_t) (hp.ssm_conv_k - 1u) * hp.gdp_qkv_channels(), 0.0f);
        }
    }

    static std::vector<float> f32_of(const archi_own::m5_io::M5TensorView& tv) {
        std::vector<float> v;
        archi_own::m5_io::tensor_to_f32_vec(tv.data, tv.gtype, (size_t) tv.numel(), v);
        return v;
    }

    std::vector<float> forward(const std::vector<int32_t>& toks, uint32_t pos0) {
        using namespace archi_own::m5_io;
        using namespace archi_own::m5_sycl;
        const auto& hp = m.hparams();
        const uint32_t T = (uint32_t) toks.size();
        const uint32_t D = hp.n_embd;

        std::vector<float> emb(T * D);
        const auto& te = m.tok_embd();
        for (uint32_t t = 0; t < T; ++t) {
            const uint8_t* row = te.data + (size_t) toks[t] * te.row_bytes;
            if (te.gtype == kGgmlTypeBf16) {
                const auto* w = reinterpret_cast<const uint16_t*>(row);
                for (uint32_t d = 0; d < D; ++d) emb[t * D + d] = bf16_to_f32(w[d]);
            } else {
                std::memcpy(emb.data() + t * D, row, D * sizeof(float));
            }
        }
        std::vector<float> streams(T * 3 * D);
        m5_init_streams_cpu(emb.data(), streams.data(), T, D);

        uint32_t gdp_i = 0u, dsa_i = 0u;
        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            const auto& l = m.layer(il);
            std::vector<float> cur(T * D), shortcut(T * D), attn_out(T * D);
            m5_hc_read_rmsnorm_cpu(streams.data(), f32_of(l.hc_attn_read).data(), f32_of(l.attn_norm).data(),
                                   cur.data(), T, D, hp.rms_eps);
            const bool is_moe = (l.kind == M5BlockKind::GdpMoe || l.kind == M5BlockKind::DsaMoe);
            if (is_moe) {
                m5_hc_read_rmsnorm_cpu(streams.data(), f32_of(l.hc_moe_read).data(), f32_of(l.ffn_pre_exp_norm).data(),
                                       shortcut.data(), T, D, hp.rms_eps);
            }

            if (l.kind != M5BlockKind::DsaMoe) {
                auto& gs = gdp_st[gdp_i++];
                const uint32_t H = hp.ssm_n_group, D_qk = hp.ssm_d_state, D_v = hp.d_v(), R = hp.ssm_householder_count;
                const uint32_t C = hp.gdp_qkv_channels();
                std::vector<float> qkv(T * C), mixed(T * C), alpha(T * H), beta(T * H * R), g(T * H), o(T * H * D_v), gate(T * H * D_v);
                m5_linear_cpu(l.wq.data, l.wq.gtype, l.wq.row_bytes, cur.data(), qkv.data(), T, H * D_qk, D, D, C);
                m5_linear_cpu(l.wk.data, l.wk.gtype, l.wk.row_bytes, cur.data(), qkv.data() + H * D_qk, T, H * D_qk * R, D, D, C);
                m5_linear_cpu(l.wv.data, l.wv.gtype, l.wv.row_bytes, cur.data(), qkv.data() + H * D_qk * (1 + R), T, H * D_v * R, D, D, C);
                m5_gdp_conv1d_silu_cpu(qkv.data(), gs.conv.data(), f32_of(l.ssm_conv1d).data(), mixed.data(), T, C);
                m5_linear_cpu(l.ssm_alpha.data, l.ssm_alpha.gtype, l.ssm_alpha.row_bytes, cur.data(), alpha.data(), T, H, D, D, H);
                m5_linear_cpu(l.ssm_beta.data, l.ssm_beta.gtype, l.ssm_beta.row_bytes, cur.data(), beta.data(), T, H * R, D, D, H * R);
                m5_gdp_decay_beta_cpu(alpha.data(), f32_of(l.ssm_dt_b).data(), f32_of(l.ssm_a).data(), beta.data(),
                                      g.data(), beta.data(), T, H, R, hp.ssm_decay_min);
                m5_gdp_3step_recurrence_cpu(mixed.data(), g.data(), beta.data(), gs.S.data(), o.data(), T, H, D_qk, D_v, R);
                m5_linear_cpu(l.wg.data, l.wg.gtype, l.wg.row_bytes, cur.data(), gate.data(), T, H * D_v, D, D, H * D_v);
                auto sn = f32_of(l.ssm_norm);
                m5_gdp_gate_rmsnorm_cpu(o.data(), gate.data(), sn.data(), T, H, D_v, (uint32_t) sn.size(), hp.rms_eps);
                m5_linear_cpu(l.wo.data, l.wo.gtype, l.wo.row_bytes, o.data(), attn_out.data(), T, D, H * D_v, H * D_v, D);
            } else {
                auto& ds = dsa_st[dsa_i++];
                const uint32_t n_h = hp.n_head, hd = hp.head_dim, ih = hp.indexer_n_head, id = hp.indexer_head_dim;
                std::vector<float> qv(T * n_h * hd), kv(T * hd), vv(T * hd), ik(T * id), qn(T * D), iq(T * ih * id), iw(T * ih), ao(T * n_h * hd);
                m5_linear_cpu(l.wq.data, l.wq.gtype, l.wq.row_bytes, cur.data(), qv.data(), T, n_h * hd, D, D, n_h * hd);
                m5_linear_cpu(l.wk.data, l.wk.gtype, l.wk.row_bytes, cur.data(), kv.data(), T, hd, D, D, hd);
                m5_linear_cpu(l.wv.data, l.wv.gtype, l.wv.row_bytes, cur.data(), vv.data(), T, hd, D, D, hd);
                m5_linear_cpu(l.idx_attn_k.data, l.idx_attn_k.gtype, l.idx_attn_k.row_bytes, cur.data(), ik.data(), T, id, D, D, id);
                m5_layernorm_cpu(ik.data(), f32_of(l.idx_k_norm).data(), f32_of(l.idx_k_norm_b).data(), ik.data(), T, id, hp.layer_norm_eps);
                m5_dsa_store_kv_cpu(kv.data(), vv.data(), ik.data(),
                                    ds.k_fp8.data(), ds.k_sc.data(), ds.v_fp8.data(), ds.v_sc.data(),
                                    ds.ik_fp8.data(), ds.ik_sc.data(), pos0, T, hd, id);
                if (pos0 + T > hp.indexer_top_k) {
                    m5_layernorm_cpu(cur.data(), f32_of(l.idx_q_norm).data(), f32_of(l.idx_q_norm_b).data(), qn.data(), T, D, hp.layer_norm_eps);
                    m5_linear_cpu(l.idx_attn_q_b.data, l.idx_attn_q_b.gtype, l.idx_attn_q_b.row_bytes, qn.data(), iq.data(), T, ih * id, D, D, ih * id);
                    m5_linear_cpu(l.idx_proj.data, l.idx_proj.gtype, l.idx_proj.row_bytes, cur.data(), iw.data(), T, ih, D, D, ih);
                }
                m5_dsa_attn_cpu(qv.data(), ds.k_fp8.data(), ds.k_sc.data(), ds.v_fp8.data(), ds.v_sc.data(),
                                iq.data(), iw.data(), ds.ik_fp8.data(), ds.ik_sc.data(),
                                ao.data(), pos0, T, n_h, hd, ih, id, hp.indexer_top_k);
                m5_linear_cpu(l.wo.data, l.wo.gtype, l.wo.row_bytes, ao.data(), attn_out.data(), T, D, n_h * hd, n_h * hd, D);
            }

            auto apply_cpu_branch = [&](float* buf, bool is_ffn) {
                const float* v[6] = {
                    cvec->dir1.data() + (size_t) il * D,
                    (cvec->rank >= 2 && !cvec->dir2.empty()) ? (cvec->dir2.data() + (size_t) il * D) : nullptr,
                    (cvec->rank >= 3 && !cvec->dir3.empty()) ? (cvec->dir3.data() + (size_t) il * D) : nullptr,
                    (cvec->rank >= 4 && !cvec->dir4.empty()) ? (cvec->dir4.data() + (size_t) il * D) : nullptr,
                    (cvec->rank >= 5 && !cvec->dir5.empty()) ? (cvec->dir5.data() + (size_t) il * D) : nullptr,
                    (cvec->rank >= 6 && !cvec->dir6.empty()) ? (cvec->dir6.data() + (size_t) il * D) : nullptr,
                };
                const float sv[6] = {
                    is_ffn ? cvec->s_ffn1[il] : cvec->s_mixer1[il],
                    v[1] ? (is_ffn ? cvec->s_ffn2[il] : cvec->s_mixer2[il]) : 0.0f,
                    v[2] ? (is_ffn ? cvec->s_ffn3[il] : cvec->s_mixer3[il]) : 0.0f,
                    v[3] ? (is_ffn ? cvec->s_ffn4[il] : cvec->s_mixer4[il]) : 0.0f,
                    v[4] ? (is_ffn ? cvec->s_ffn5[il] : cvec->s_mixer5[il]) : 0.0f,
                    v[5] ? (is_ffn ? cvec->s_ffn6[il] : cvec->s_mixer6[il]) : 0.0f,
                };
                const float rs[6] = {cvec_s1, cvec_s2, cvec_s3, cvec_s4, cvec_s5, cvec_s6};
                archi_own::m5_cvec::apply_m5_cvec_cpu_r6(buf, T, 1u, D, cvec->mode, v, sv, rs);
            };
            if (cvec_on && cvec && cvec->loaded && cvec->apply_target == archi_own::m5_cvec::kCvecTargetBranchWrites && il < cvec->n_layers) {
                apply_cpu_branch(attn_out.data(), false);
            }
            m5_hc_write_cpu(streams.data(), f32_of(l.hc_attn_mix).data(), f32_of(l.hc_attn_write).data(), attn_out.data(), T, D);

            if (l.kind == M5BlockKind::GdpDense) {
                const uint32_t nf = hp.n_ff_arr[il];
                std::vector<float> hid(T * nf), fo(T * D);
                m5_hc_read_rmsnorm_cpu(streams.data(), f32_of(l.hc_ffn_read).data(), f32_of(l.ffn_norm).data(), cur.data(), T, D, hp.rms_eps);
                m5_linear_cpu(l.ffn_up.data, l.ffn_up.gtype, l.ffn_up.row_bytes, cur.data(), hid.data(), T, nf, D, D, nf);
                for (float& v : hid) v = clamped_squared_relu_f32(v, hp.relu_clamp);
                m5_linear_cpu(l.ffn_down.data, l.ffn_down.gtype, l.ffn_down.row_bytes, hid.data(), fo.data(), T, D, nf, nf, D);
                if (cvec_on && cvec && cvec->loaded && cvec->apply_target == archi_own::m5_cvec::kCvecTargetBranchWrites && il < cvec->n_layers) {
                    apply_cpu_branch(fo.data(), true);
                }
                m5_hc_write_cpu(streams.data(), f32_of(l.hc_ffn_mix).data(), f32_of(l.hc_ffn_write).data(), fo.data(), T, D);
            } else if (is_moe) {
                const uint32_t dl = hp.moe_latent_size, fe = (uint32_t) l.ffn_up_exps.ne[1], tk = hp.n_expert_used_arr[il];
                std::vector<float> rlog(T * hp.n_expert), lin(T * dl), lout(T * dl), lnorm(T * dl), fo(T * D), shid(T * fe), sout(T * D);
                std::vector<int32_t> tids(T * tk);
                std::vector<float> tw(T * tk);
                m5_linear_cpu(l.ffn_gate_inp.data, l.ffn_gate_inp.gtype, l.ffn_gate_inp.row_bytes, shortcut.data(), rlog.data(), T, hp.n_expert, D, D, hp.n_expert);
                m5_router_topk_cpu(rlog.data(), f32_of(l.ffn_exp_probs_b).data(), T, hp.n_expert, tk,
                                   hp.router_bias_on_logits, hp.expert_weights_norm, hp.expert_weights_scale,
                                   tids.data(), tw.data());
                m5_linear_cpu(l.ffn_latent_down.data, l.ffn_latent_down.gtype, l.ffn_latent_down.row_bytes, shortcut.data(), lin.data(), T, dl, D, D, dl);
                m5_moe_routed_cpu(l.ffn_up_exps.data, l.ffn_up_exps.row_bytes,
                                  l.ffn_down_exps.data, l.ffn_down_exps.row_bytes,
                                  lin.data(), tids.data(), tw.data(), lout.data(), T, tk, dl, fe, hp.relu_clamp);
                m5_rmsnorm_cpu(lout.data(), f32_of(l.ffn_routed_norm).data(), lnorm.data(), T, dl, hp.rms_eps);
                m5_linear_cpu(l.ffn_latent_up.data, l.ffn_latent_up.gtype, l.ffn_latent_up.row_bytes, lnorm.data(), fo.data(), T, D, dl, dl, D);

                m5_hc_read_rmsnorm_cpu(streams.data(), f32_of(l.hc_ffn_read).data(), f32_of(l.ffn_norm).data(), cur.data(), T, D, hp.rms_eps);
                m5_linear_cpu(l.ffn_up_shexp.data, l.ffn_up_shexp.gtype, l.ffn_up_shexp.row_bytes, cur.data(), shid.data(), T, fe, D, D, fe);
                for (float& v : shid) v = clamped_squared_relu_f32(v, hp.relu_clamp);
                m5_linear_cpu(l.ffn_down_shexp.data, l.ffn_down_shexp.gtype, l.ffn_down_shexp.row_bytes, shid.data(), sout.data(), T, D, fe, fe, D);
                for (size_t i = 0; i < fo.size(); ++i) fo[i] += sout[i];
                if (cvec_on && cvec && cvec->loaded && cvec->apply_target == archi_own::m5_cvec::kCvecTargetBranchWrites && il < cvec->n_layers) {
                    apply_cpu_branch(fo.data(), true);
                }
                m5_hc_write_cpu(streams.data(), f32_of(l.hc_ffn_mix).data(), f32_of(l.hc_ffn_write).data(), fo.data(), T, D);
            }

            if (cvec_on && cvec && cvec->loaded && cvec->apply_target == archi_own::m5_cvec::kCvecTargetBlockEnd && il < cvec->n_layers) {
                const float* v[6] = {
                    cvec->dir1.data() + (size_t) il * D,
                    (cvec->rank >= 2 && !cvec->dir2.empty()) ? (cvec->dir2.data() + (size_t) il * D) : nullptr,
                    (cvec->rank >= 3 && !cvec->dir3.empty()) ? (cvec->dir3.data() + (size_t) il * D) : nullptr,
                    (cvec->rank >= 4 && !cvec->dir4.empty()) ? (cvec->dir4.data() + (size_t) il * D) : nullptr,
                    (cvec->rank >= 5 && !cvec->dir5.empty()) ? (cvec->dir5.data() + (size_t) il * D) : nullptr,
                    (cvec->rank >= 6 && !cvec->dir6.empty()) ? (cvec->dir6.data() + (size_t) il * D) : nullptr,
                };
                const float sv[6] = {
                    cvec->s1[il],
                    v[1] ? cvec->s2[il] : 0.0f,
                    v[2] ? cvec->s3[il] : 0.0f,
                    v[3] ? cvec->s4[il] : 0.0f,
                    v[4] ? cvec->s5[il] : 0.0f,
                    v[5] ? cvec->s6[il] : 0.0f,
                };
                const float rs[6] = {cvec_s1, cvec_s2, cvec_s3, cvec_s4, cvec_s5, cvec_s6};
                archi_own::m5_cvec::apply_m5_cvec_cpu_r6(streams.data(), T, 3u, D, cvec->mode, v, sv, rs);
            }
        }

        std::vector<float> x_out(D), logits(hp.vocab_size);
        m5_hc_read_rmsnorm_cpu(streams.data() + (size_t) (T - 1u) * 3u * D,
                               f32_of(m.hc_head_read()).data(), f32_of(m.output_norm()).data(),
                               x_out.data(), 1u, D, hp.rms_eps);
        m5_linear_cpu(m.output().data, m.output().gtype, m.output().row_bytes, x_out.data(), logits.data(),
                      1u, hp.vocab_size, D, D, hp.vocab_size);
        return logits;
    }
};

bool build_synthetic_2shard_gguf(const std::string& shard1, const std::string& shard2) {
    const uint32_t n_layer = 5u, D = 128u, vocab = 256u;
    const uint32_t H_gdp = 4u, D_qk = 32u, D_v = 16u, R = 3u, conv_k = 4u;
    const uint32_t C_gdp = H_gdp * (D_qk + R * (D_qk + D_v));
    const uint32_t n_head = 4u, head_dim = 32u, idx_h = 2u, idx_d = 32u, idx_topk = 4u;
    const uint32_t d_lat = 64u, f_exp = 64u, n_exp = 8u, n_exp_used = 2u, n_ff_dense = 256u;

    GgufWriter w1, w2;
    w1.add_str("general.architecture", "nemochonk");
    w1.add_u32("nemochonk.block_count", n_layer + 1u); // 5 trunk + 1 MTP (matches ggml-org block_count=41)
    w1.add_u32("nemochonk.nextn_predict_layers", 1u);  // Subtracted to n_layer=5 trunk blocks; blk.5 ignored
    w1.add_u32("nemochonk.embedding_length", D);
    w1.add_u32("nemochonk.context_length", 128u);
    w1.add_u32("nemochonk.hyper_connection.count", 3u);
    w1.add_f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
    w1.add_f32("nemochonk.attention.layer_norm_epsilon", 1e-6f);
    w1.add_u32("nemochonk.attention.head_count", n_head);
    w1.add_u32("nemochonk.attention.key_length", head_dim);
    w1.add_u32("nemochonk.attention.indexer.head_count", idx_h);
    w1.add_u32("nemochonk.attention.indexer.key_length", idx_d);
    w1.add_u32("nemochonk.attention.indexer.top_k", idx_topk);
    w1.add_u32("nemochonk.ssm.conv_kernel", conv_k);
    w1.add_u32("nemochonk.ssm.state_size", D_qk);
    w1.add_u32("nemochonk.ssm.inner_size", H_gdp * D_v);
    w1.add_u32("nemochonk.ssm.group_count", H_gdp);
    w1.add_u32("nemochonk.ssm.time_step_rank", H_gdp);
    w1.add_f32("nemochonk.ssm.decay_min", -8.0f);
    w1.add_u32("nemochonk.moe_latent_size", d_lat);
    w1.add_u32("nemochonk.expert_count", n_exp);
    w1.add_u32("nemochonk.expert_used_count", n_exp_used);
    w1.add_u32("nemochonk.expert_shared_count", 1u);
    w1.add_f32("nemochonk.expert_weights_scale", 3.16f);
    w1.add_bool("nemochonk.expert_weights_norm", true);
    w1.add_u32("nemochonk.expert_gating_func", 2u);
    w1.add_str("nemochonk.router_bias_space", "score");
    w1.add_u32("tokenizer.ggml.bos_token_id", 1u);
    w1.add_u32("tokenizer.ggml.eos_token_id", 2u);
    // blk.0=GdpDense, blk.1=GdpOnly, blk.2=GdpMoe, blk.3=DsaMoe, blk.4=GdpDense, blk.5=MTP(ignored)
    w1.add_u32_arr("nemochonk.attention.head_count_kv", {0u, 0u, 0u, 1u, 0u, 1u});
    w1.add_u32_arr("nemochonk.feed_forward_length", {n_ff_dense, 0u, 0u, 0u, n_ff_dense, 0u});
    w1.add_u32_arr("nemochonk.expert_feed_forward_length", {0u, 0u, f_exp, f_exp, 0u, f_exp});

    w1.add_tensor_bf16("token_embd.weight", {D, vocab}, det_vec(D * vocab, 1, 0.2f));
    w2.add_tensor_f32("output_norm.weight", {D}, std::vector<float>(D, 1.0f));
    w2.add_tensor_f32("hc_head_read.weight", {3}, {0.33f, 0.34f, 0.33f});
    w2.add_tensor_bf16("output.weight", {D, vocab}, det_vec(D * vocab, 2, 0.1f));

    for (uint32_t i = 0; i < n_layer; ++i) {
        GgufWriter& w = (i < 3u) ? w1 : w2;  // Split across shard 1 (blk.0..2) and shard 2 (blk.3..4)
        const std::string bp = "blk." + std::to_string(i) + ".";
        const uint32_t sd = 100u * (i + 1u);

        w.add_tensor_f32(bp + "attn_norm.weight", {D}, std::vector<float>(D, 1.0f));
        w.add_tensor_f32(bp + "hc_attn_read.weight", {3}, {0.3f, 0.4f, 0.3f});
        w.add_tensor_f32(bp + "hc_attn_write.weight", {3}, {0.8f, 0.9f, 0.7f});
        w.add_tensor_f32(bp + "hc_attn_mix.weight", {3, 3}, {0.95f, 0.0f, 0.0f, 0.0f, 0.93f, 0.0f, 0.0f, 0.0f, 0.96f});

        if (i != 3u) {
            w.add_tensor_bf16(bp + "attn_q.weight", {D, H_gdp * D_qk}, det_vec(D * H_gdp * D_qk, sd + 1, 0.08f));
            w.add_tensor_bf16(bp + "attn_k.weight", {D, H_gdp * D_qk * R}, det_vec(D * H_gdp * D_qk * R, sd + 2, 0.08f));
            w.add_tensor_bf16(bp + "attn_v.weight", {D, H_gdp * D_v * R}, det_vec(D * H_gdp * D_v * R, sd + 3, 0.08f));
            w.add_tensor_bf16(bp + "attn_output.weight", {H_gdp * D_v, D}, det_vec(H_gdp * D_v * D, sd + 4, 0.08f));
            w.add_tensor_bf16(bp + "attn_gate.weight", {D, H_gdp * D_v}, det_vec(D * H_gdp * D_v, sd + 5, 0.08f));
            w.add_tensor_f32(bp + "ssm_conv1d.weight", {conv_k, C_gdp}, det_vec(conv_k * C_gdp, sd + 6, 0.25f));
            w.add_tensor_bf16(bp + "ssm_alpha.weight", {D, H_gdp}, det_vec(D * H_gdp, sd + 7, 0.08f));
            w.add_tensor_bf16(bp + "ssm_beta.weight", {D, H_gdp * R}, det_vec(D * H_gdp * R, sd + 8, 0.08f));
            w.add_tensor_f32(bp + "ssm_a.weight", {H_gdp}, {-0.5f, -0.7f, -0.3f, -0.9f});
            w.add_tensor_f32(bp + "ssm_dt.bias", {H_gdp}, {0.1f, -0.2f, 0.05f, 0.15f});
            w.add_tensor_f32(bp + "ssm_norm.weight", {H_gdp * D_v}, std::vector<float>(H_gdp * D_v, 1.0f));
        } else {
            w.add_tensor_bf16(bp + "attn_q.weight", {D, n_head * head_dim}, det_vec(D * n_head * head_dim, sd + 1, 0.08f));
            w.add_tensor_bf16(bp + "attn_k.weight", {D, head_dim}, det_vec(D * head_dim, sd + 2, 0.08f));
            w.add_tensor_bf16(bp + "attn_v.weight", {D, head_dim}, det_vec(D * head_dim, sd + 3, 0.08f));
            w.add_tensor_bf16(bp + "attn_output.weight", {n_head * head_dim, D}, det_vec(n_head * head_dim * D, sd + 4, 0.08f));
            w.add_tensor_f32(bp + "indexer.q_norm.weight", {D}, std::vector<float>(D, 1.0f));
            w.add_tensor_f32(bp + "indexer.q_norm.bias", {D}, std::vector<float>(D, 0.0f));
            w.add_tensor_f32(bp + "indexer.k_norm.weight", {idx_d}, std::vector<float>(idx_d, 1.0f));
            w.add_tensor_f32(bp + "indexer.k_norm.bias", {idx_d}, std::vector<float>(idx_d, 0.0f));
            w.add_tensor_bf16(bp + "indexer.attn_q_b.weight", {D, idx_d * idx_h}, det_vec(D * idx_d * idx_h, sd + 5, 0.1f));
            w.add_tensor_bf16(bp + "indexer.attn_k.weight", {D, idx_d}, det_vec(D * idx_d, sd + 6, 0.1f));
            w.add_tensor_bf16(bp + "indexer.proj.weight", {D, idx_h}, det_vec(D * idx_h, sd + 7, 0.1f));
        }

        if (i == 1u) continue;  // GdpOnly: intentionally NO FFN tensors!

        w.add_tensor_f32(bp + "ffn_norm.weight", {D}, std::vector<float>(D, 1.0f));
        w.add_tensor_f32(bp + "hc_ffn_read.weight", {3}, {0.35f, 0.35f, 0.30f});
        w.add_tensor_f32(bp + "hc_ffn_write.weight", {3}, {0.75f, 0.85f, 0.80f});
        w.add_tensor_f32(bp + "hc_ffn_mix.weight", {3, 3}, {0.94f, 0.0f, 0.0f, 0.0f, 0.95f, 0.0f, 0.0f, 0.0f, 0.92f});

        if (i == 0u || i == 4u) {
            w.add_tensor_bf16(bp + "ffn_up.weight", {D, n_ff_dense}, det_vec(D * n_ff_dense, sd + 20, 0.08f));
            w.add_tensor_bf16(bp + "ffn_down.weight", {n_ff_dense, D}, det_vec(n_ff_dense * D, sd + 21, 0.08f));
        } else {
            w.add_tensor_f32(bp + "hc_moe_read.weight", {3}, {0.4f, 0.3f, 0.3f});
            w.add_tensor_f32(bp + "ffn_pre_exp_norm.weight", {D}, std::vector<float>(D, 1.0f));
            w.add_tensor_bf16(bp + "ffn_gate_inp.weight", {D, n_exp}, det_vec(D * n_exp, sd + 30, 0.15f));
            w.add_tensor_f32(bp + "exp_probs_b.bias", {n_exp}, det_vec(n_exp, sd + 31, 0.05f));
            w.add_tensor_bf16(bp + "ffn_latent_down.weight", {D, d_lat}, det_vec(D * d_lat, sd + 32, 0.08f));
            w.add_tensor_bf16(bp + "ffn_latent_up.weight", {d_lat, D}, det_vec(d_lat * D, sd + 33, 0.08f));
            w.add_tensor_f32(bp + "ffn_routed_norm.weight", {d_lat}, std::vector<float>(d_lat, 1.0f));
            w.add_tensor_mxfp4(bp + "ffn_up_exps.weight", d_lat, f_exp, n_exp, det_vec(d_lat * f_exp * n_exp, sd + 34, 0.15f));
            w.add_tensor_mxfp4(bp + "ffn_down_exps.weight", f_exp, d_lat, n_exp, det_vec(f_exp * d_lat * n_exp, sd + 35, 0.15f));
            w.add_tensor_bf16(bp + "ffn_up_shexp.weight", {D, f_exp}, det_vec(D * f_exp, sd + 36, 0.08f));
            w.add_tensor_bf16(bp + "ffn_down_shexp.weight", {f_exp, D}, det_vec(f_exp * D, sd + 37, 0.08f));
        }
    }
    // Add dummy blk.5.* MTP tensor in shard 2 to confirm it is safely ignored
    w2.add_tensor_f32("blk.5.nextn.enorm.weight", {D}, std::vector<float>(D, 1.0f));
    return w1.write(shard1) && w2.write(shard2);
}

bool build_synthetic_cvec_gguf(const std::string& path, uint32_t n_layer, uint32_t D) {
    GgufWriter w;
    w.add_str("general.architecture", "controlvector");
    w.add_f32("controlvector.scale2_ratio", 0.6f);
    for (uint32_t l = 0; l < n_layer; ++l) {
        w.add_tensor_f32("direction." + std::to_string(l), {D}, det_vec(D, 700u + l, 0.08f));
        w.add_tensor_f32("direction2." + std::to_string(l), {D}, det_vec(D, 800u + l, 0.06f));
    }
    return w.write(path);
}

bool build_synthetic_branch_writes_cvec_gguf(const std::string& path, uint32_t n_layer, uint32_t D) {
    GgufWriter w;
    w.add_str("general.architecture", "controlvector");
    w.add_str("cvec.apply_target", "branch_writes");
    w.add_f32("controlvector.scale2_ratio", 0.5f);
    w.add_f32_arr("cvec.s_mixer", {0.0f, 0.35f, 0.25f, 0.30f, 0.0f});
    w.add_f32_arr("cvec.s_ffn", {0.75f, 0.0f, 1.0f, 0.90f, 0.60f});
    for (uint32_t l = 0; l < n_layer; ++l) {
        w.add_tensor_f32("direction." + std::to_string(l), {D}, det_vec(D, 900u + l, 0.09f));
        w.add_tensor_f32("direction2." + std::to_string(l), {D}, det_vec(D, 950u + l, 0.07f));
    }
    return w.write(path);
}

bool build_synthetic_rank4_branch_writes_cvec_gguf(const std::string& path, uint32_t n_layer, uint32_t D) {
    GgufWriter w;
    w.add_str("general.architecture", "controlvector");
    w.add_str("cvec.apply_target", "branch_writes");
    w.add_f32("controlvector.scale2_ratio", 0.85f);
    w.add_f32("controlvector.scale3_ratio", 0.70f);
    w.add_f32("controlvector.scale4_ratio", 0.55f);
    w.add_f32_arr("cvec.s_mixer", {0.0f, 0.90f, 0.95f, 0.90f, 0.85f});
    w.add_f32_arr("cvec.s_ffn", {0.0f, 1.10f, 1.15f, 1.10f, 1.00f});
    for (uint32_t l = 0; l < n_layer; ++l) {
        auto v1 = det_vec(D, 1100u + l, 0.10f);
        auto v2 = det_vec(D, 1200u + l, 0.09f);
        auto v3 = det_vec(D, 1300u + l, 0.08f);
        auto v4 = det_vec(D, 1400u + l, 0.07f);
        // Intentionally inject non-orthogonal overlap to verify load-time FP64 Gram-Schmidt.
        for (uint32_t d = 0; d < D; ++d) {
            v2[d] += 0.35f * v1[d];
            v3[d] += 0.25f * v1[d] - 0.30f * v2[d];
            v4[d] += 0.20f * v1[d] + 0.15f * v2[d] - 0.25f * v3[d];
        }
        w.add_tensor_f32("direction." + std::to_string(l), {D}, v1);
        w.add_tensor_f32("direction2." + std::to_string(l), {D}, v2);
        w.add_tensor_f32("direction3." + std::to_string(l), {D}, v3);
        w.add_tensor_f32("direction4." + std::to_string(l), {D}, v4);
    }
    return w.write(path);
}

bool build_synthetic_rank6_branch_writes_cvec_gguf(const std::string& path, uint32_t n_layer, uint32_t D) {
    GgufWriter w;
    w.add_str("general.architecture", "controlvector");
    w.add_str("cvec.apply_target", "branch_writes");
    w.add_f32("controlvector.scale2_ratio", 0.90f);
    w.add_f32("controlvector.scale3_ratio", 0.80f);
    w.add_f32("controlvector.scale4_ratio", 0.70f);
    w.add_f32("controlvector.scale5_ratio", 0.60f);
    w.add_f32("controlvector.scale6_ratio", 0.50f);
    w.add_f32_arr("cvec.s_mixer", {0.0f, 1.00f, 1.00f, 1.00f, 0.80f});
    w.add_f32_arr("cvec.s_ffn", {0.0f, 1.18f, 1.18f, 1.18f, 0.95f});
    for (uint32_t l = 0; l < n_layer; ++l) {
        auto v1 = det_vec(D, 2100u + l, 0.10f);
        auto v2 = det_vec(D, 2200u + l, 0.09f);
        auto v3 = det_vec(D, 2300u + l, 0.08f);
        auto v4 = det_vec(D, 2400u + l, 0.07f);
        auto v5 = det_vec(D, 2500u + l, 0.06f);
        auto v6 = det_vec(D, 2600u + l, 0.05f);
        for (uint32_t d = 0; d < D; ++d) {
            v2[d] += 0.30f * v1[d];
            v3[d] += 0.25f * v1[d] - 0.20f * v2[d];
            v4[d] += 0.20f * v1[d] + 0.15f * v2[d] - 0.25f * v3[d];
            v5[d] += 0.15f * v2[d] - 0.18f * v3[d] + 0.22f * v4[d];
            v6[d] += 0.12f * v1[d] + 0.14f * v4[d] - 0.16f * v5[d];
        }
        w.add_tensor_f32("direction." + std::to_string(l), {D}, v1);
        w.add_tensor_f32("direction2." + std::to_string(l), {D}, v2);
        w.add_tensor_f32("direction3." + std::to_string(l), {D}, v3);
        w.add_tensor_f32("direction4." + std::to_string(l), {D}, v4);
        w.add_tensor_f32("direction5." + std::to_string(l), {D}, v5);
        w.add_tensor_f32("direction6." + std::to_string(l), {D}, v6);
    }
    return w.write(path);
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "archi_m5_parity_test_dir";
    std::error_code ec;
    fs::create_directories(tmp, ec);

    const std::string shard1 = (tmp / "mini-nemochonk-00001-of-00002.gguf").string();
    const std::string shard2 = (tmp / "mini-nemochonk-00002-of-00002.gguf").string();
    const std::string cvec_p = (tmp / "mini-m5-cvec.gguf").string();
    const std::string acvi_p = (tmp / "mini.acvi").string();
    const std::string acvt_p = (tmp / "mini.acvt").string();

    if (!build_synthetic_2shard_gguf(shard1, shard2) || !build_synthetic_cvec_gguf(cvec_p, 5u, 128u)) {
        std::fprintf(stderr, "FAIL: could not write synthetic GGUFs\n");
        return 1;
    }

    // 1. Test TurnCheckpoint state-key guard (pure CPU)
    {
        archi_m5::M5TurnCheckpoint slots[2]{};
        slots[0].valid = true; slots[0].pos = 4; slots[0].tokens = {1, 5, 9, 12};
        slots[0].cvec_on = true; slots[0].cvec_mode = 0; slots[0].cvec_scale1 = 1.0f; slots[0].cvec_scale2 = 0.6f;

        const std::vector<int32_t> prompt = {1, 5, 9, 12, 20};
        if (archi_own::m5_cvec::select_best_m5_checkpoint_slot(slots, 2, prompt, true, 0, 1.0f, 0.6f) != 0) {
            std::fprintf(stderr, "FAIL: TurnCheckpoint exact match rejected\n"); return 1;
        }
        if (archi_own::m5_cvec::select_best_m5_checkpoint_slot(slots, 2, prompt, false, 0, 1.0f, 0.6f) != -1) {
            std::fprintf(stderr, "FAIL: TurnCheckpoint cvec_on mismatch reused\n"); return 1;
        }
        if (archi_own::m5_cvec::select_best_m5_checkpoint_slot(slots, 2, prompt, true, 1, 1.0f, 0.6f) != -1) {
            std::fprintf(stderr, "FAIL: TurnCheckpoint cvec_mode mismatch reused\n"); return 1;
        }
        if (archi_own::m5_cvec::select_best_m5_checkpoint_slot(slots, 2, prompt, true, 0, 1.5f, 0.6f) != -1) {
            std::fprintf(stderr, "FAIL: TurnCheckpoint scale1 mismatch reused\n"); return 1;
        }
        if (archi_own::m5_cvec::select_best_m5_checkpoint_slot(slots, 2, prompt, true, 0, 1.0f, 0.8f) != -1) {
            std::fprintf(stderr, "FAIL: TurnCheckpoint scale2 mismatch reused\n"); return 1;
        }
        if (archi_own::m5_cvec::select_best_m5_checkpoint_slot(
                slots, 2, prompt, true, 0, 1.0f, 0.6f, archi_own::m5_cvec::kCvecTargetBranchWrites, 0u) != -1) {
            std::fprintf(stderr, "FAIL: TurnCheckpoint apply_target mismatch reused\n"); return 1;
        }
        if (archi_own::m5_cvec::select_best_m5_checkpoint_slot(
                slots, 2, prompt, true, 0, 1.0f, 0.6f, archi_own::m5_cvec::kCvecTargetBlockEnd, 1u) != -1) {
            std::fprintf(stderr, "FAIL: TurnCheckpoint epoch mismatch reused\n"); return 1;
        }
        std::fprintf(stderr, "[m5-parity] [PASS] TurnCheckpoint (cvec_on, cvec_mode, apply_target, epoch, scale1, scale2) guard\n");
    }

    // 2. Load 2-shard GGUF and verify MTP ignore & 4 block kinds
    archi_own::m5_io::M5GgufModel cpu_model;
    std::string err;
    if (!cpu_model.load(shard1, err)) {
        std::fprintf(stderr, "FAIL: M5GgufModel::load: %s\n", err.c_str());
        return 1;
    }
    if (cpu_model.shards().size() != 2u || cpu_model.skipped_mtp_tensors() != 1u ||
        cpu_model.layer(1).kind != archi_own::m5_io::M5BlockKind::GdpOnly ||
        cpu_model.layer(2).kind != archi_own::m5_io::M5BlockKind::GdpMoe ||
        cpu_model.layer(3).kind != archi_own::m5_io::M5BlockKind::DsaMoe) {
        std::fprintf(stderr, "FAIL: 2-shard discovery or block classification mismatch\n");
        return 1;
    }
    std::fprintf(stderr, "[m5-parity] [PASS] 2-shard zero-copy GGUF load & MTP blk.5 ignore\n");

    // 3. Full SYCL GPU M5Engine vs pure CPU FP32 reference (Prefill 6 tokens -> sparse top_k=4 + Decode 1 token)
    //    Force l1_slots = 8 (half of 16 total experts) so BOTH GPU L1 and CPU AVX-512/AVX2 cold overlap execute!
    archi_m5::M5Engine eng;
    archi_m5::M5EngineConfig cfg{};
    cfg.model_path = shard1;
    cfg.max_ctx = 64u;
    cfg.l1_slots = 8;
    cfg.wddm_reserve_mib = 0;
    cfg.scratch_mib = 0;
    cfg.cpu_threads = 2;
    cfg.trunk_fp8 = false;  // Exact BF16 parity against pure CPU FP32 reference
    if (!eng.init(cfg, err)) {
        std::fprintf(stderr, "FAIL: M5Engine::init: %s\n", err.c_str());
        return 1;
    }

    const std::vector<int32_t> prefill_toks = {1, 7, 19, 42, 83, 105};
    const int32_t decode_tok = 55;

    CpuM5Ref cpu_ref(cpu_model, 64u);
    auto cpu_pf = cpu_ref.forward(prefill_toks, 0u);
    auto cpu_dc = cpu_ref.forward({decode_tok}, (uint32_t) prefill_toks.size());

    std::vector<float> gpu_pf, gpu_dc;
    uint64_t l1_h = 0, cold_h = 0;
    if (!eng.forward_tokens(prefill_toks.data(), (uint32_t) prefill_toks.size(), 0u, gpu_pf, err, nullptr, &l1_h, &cold_h) ||
        !eng.forward_tokens(&decode_tok, 1u, (uint32_t) prefill_toks.size(), gpu_dc, err, nullptr, &l1_h, &cold_h)) {
        std::fprintf(stderr, "FAIL: M5Engine forward: %s\n", err.c_str());
        return 1;
    }
    float max_pf = 0.0f, max_dc = 0.0f;
    bool all_fin = true;
    for (size_t i = 0; i < cpu_pf.size(); ++i) {
        if (!std::isfinite(cpu_pf[i]) || !std::isfinite(gpu_pf[i])) all_fin = false;
        max_pf = std::max(max_pf, std::fabs(cpu_pf[i] - gpu_pf[i]));
    }
    for (size_t i = 0; i < cpu_dc.size(); ++i) {
        if (!std::isfinite(cpu_dc[i]) || !std::isfinite(gpu_dc[i])) all_fin = false;
        max_dc = std::max(max_dc, std::fabs(cpu_dc[i] - gpu_dc[i]));
    }
    if (!all_fin || max_pf > 1e-4f || max_dc > 1e-4f || l1_h == 0u || cold_h == 0u) {
        std::fprintf(stderr, "FAIL: Prefill/Decode parity max_pf=%.3e max_dc=%.3e l1=%llu cold=%llu\n",
                     max_pf, max_dc, (unsigned long long) l1_h, (unsigned long long) cold_h);
        return 1;
    }
    std::fprintf(stderr, "[m5-parity] [PASS] 5-layer all-4-kinds Prefill (%.2e) & Decode (%.2e) | L1=%llu Cold=%llu\n",
                 max_pf, max_dc, (unsigned long long) l1_h, (unsigned long long) cold_h);

    // 3b. Phase M5-5D / M5-6B: T=20 chunk Prefill (triggers Xe2 XMX DPAS + Grouped L1 XMX + CSR Batched Cold FFN!)
    {
        std::vector<int32_t> long_pf(20);
        for (uint32_t i = 0; i < 20u; ++i) long_pf[i] = (int32_t) ((i * 11u + 3u) % 256u);
        CpuM5Ref cpu_ref20(cpu_model, 64u);
        auto ref20 = cpu_ref20.forward(long_pf, 0u);
        eng.reset_state();
        std::vector<float> gpu20;
        if (!eng.forward_tokens(long_pf.data(), (uint32_t) long_pf.size(), 0u, gpu20, err)) {
            std::fprintf(stderr, "FAIL: M5Engine T=20 prefill: %s\n", err.c_str()); return 1;
        }
        double err2 = 0.0, ref2 = 0.0, got2 = 0.0, dot = 0.0;
        float max20 = 0.0f;
        size_t top_ref = 0u, top_gpu = 0u;
        for (size_t i = 0; i < ref20.size(); ++i) {
            const double d = (double) ref20[i] - (double) gpu20[i];
            max20 = std::max(max20, (float) std::fabs(d));
            err2 += d * d;
            ref2 += (double) ref20[i] * (double) ref20[i];
            got2 += (double) gpu20[i] * (double) gpu20[i];
            dot += (double) ref20[i] * (double) gpu20[i];
            if (ref20[i] > ref20[top_ref]) top_ref = i;
            if (gpu20[i] > gpu20[top_gpu]) top_gpu = i;
        }
        const double rel20 = std::sqrt(err2 / std::max(1e-30, ref2));
        const double cos20 = dot / std::sqrt(std::max(1e-30, ref2 * got2));
        const double max_rel = eng.xmx_enabled() ? 0.03 : 5e-3;
        if (rel20 > max_rel || cos20 < 0.9995 || top_ref != top_gpu) {
            std::fprintf(stderr, "FAIL: T=20 XMX/Grouped Prefill parity rel=%.3e cos=%.6f top1=%zu/%zu max=%.3e\n",
                         rel20, cos20, top_ref, top_gpu, max20); return 1;
        }
        std::fprintf(stderr, "[m5-parity] [PASS] T=20 Prefill (%s + Grouped L1 + CSR Cold, rel=%.2e, cos=%.6f, top1=%zu)\n",
                     eng.xmx_enabled() ? "Xe2 XMX DPAS" : "SLM Tiled", rel20, cos20, top_gpu);
    }

    // 4. ControlVector OFF (0-ULP) vs ON (Rank-2 project, GPU == CPU ref) + ACVI/ACVT roundtrip
    {
        archi_m5::M5Engine eng_cv;
        archi_m5::M5EngineConfig cv_cfg = cfg;
        cv_cfg.cvec_opts.files.push_back({cvec_p, 1.0f});
        cv_cfg.cvec_opts.layer_start = 1;
        cv_cfg.cvec_opts.layer_end = 3;
        cv_cfg.cvec_opts.mode = 0;
        if (!eng_cv.init(cv_cfg, err)) {
            std::fprintf(stderr, "FAIL: M5Engine cvec init: %s\n", err.c_str());
            return 1;
        }
        // 4a. OFF (cvec=0) must be 0-ULP bit-identical to baseline gpu_pf!
        eng_cv.set_cvec_request(false, 1.0f, 0.6f);
        std::vector<float> off_pf;
        if (!eng_cv.forward_tokens(prefill_toks.data(), (uint32_t) prefill_toks.size(), 0u, off_pf, err)) {
            std::fprintf(stderr, "FAIL: cvec off forward: %s\n", err.c_str()); return 1;
        }
        if (std::memcmp(off_pf.data(), gpu_pf.data(), gpu_pf.size() * sizeof(float)) != 0) {
            float md = 0.0f;
            size_t bad_i = 0;
            for (size_t i = 0; i < gpu_pf.size(); ++i) {
                float d = std::fabs(off_pf[i] - gpu_pf[i]);
                if (d > md) { md = d; bad_i = i; }
            }
            std::fprintf(stderr, "FAIL: ControlVector OFF is not 0-ULP identical! max_diff=%.3e at %zu (off=%.9g vs base=%.9g)\n",
                         md, bad_i, off_pf[bad_i], gpu_pf[bad_i]);
            return 1;
        }
        std::fprintf(stderr, "[m5-parity] [PASS] ControlVector OFF = 0-ULP bit-identical\n");

        // 4b. ON (Rank-2 project) GPU vs CPU reference
        archi_own::m5_cvec::M5CvecHostData cv_host;
        if (!archi_own::m5_cvec::load_m5_cvec_gguf(cv_cfg.cvec_opts, 5u, 128u, cv_host, err)) {
            std::fprintf(stderr, "FAIL: load_m5_cvec_gguf: %s\n", err.c_str()); return 1;
        }
        CpuM5Ref cpu_cv(cpu_model, 64u);
        cpu_cv.cvec = &cv_host; cpu_cv.cvec_on = true; cpu_cv.cvec_s1 = 1.2f; cpu_cv.cvec_s2 = 0.7f;
        auto ref_cv = cpu_cv.forward(prefill_toks, 0u);

        eng_cv.reset_state();
        eng_cv.set_cvec_request(true, 1.2f, 0.7f);
        std::vector<float> gpu_cv;
        if (!eng_cv.forward_tokens(prefill_toks.data(), (uint32_t) prefill_toks.size(), 0u, gpu_cv, err)) {
            std::fprintf(stderr, "FAIL: cvec on forward: %s\n", err.c_str()); return 1;
        }
        float max_cv = 0.0f, diff_from_base = 0.0f;
        for (size_t i = 0; i < ref_cv.size(); ++i) {
            max_cv = std::max(max_cv, std::fabs(ref_cv[i] - gpu_cv[i]));
            diff_from_base = std::max(diff_from_base, std::fabs(gpu_pf[i] - gpu_cv[i]));
        }
        if (max_cv > 1e-4f || diff_from_base < 1e-4f) {
            std::fprintf(stderr, "FAIL: CVec ON parity max_cv=%.3e diff_from_base=%.3e\n", max_cv, diff_from_base);
            return 1;
        }
        std::fprintf(stderr, "[m5-parity] [PASS] ControlVector ON Rank-2 GPU==CPU (max=%.2e, shift=%.2e)\n",
                     max_cv, diff_from_base);

        // 4c. ACVI -> run_cvec_tap -> ACVT roundtrip
        archi_own::m5_cvec::AcviFile acvi{};
        acvi.max_probe_tokens = 2u;
        acvi.samples.push_back({{1, 7, 19}});
        acvi.samples.push_back({{2, 11, 23, 31}});
        if (!archi_own::m5_cvec::write_acvi(acvi_p, acvi, err) ||
            !eng_cv.run_cvec_tap(acvi_p, acvt_p, err)) {
            std::fprintf(stderr, "FAIL: run_cvec_tap: %s\n", err.c_str()); return 1;
        }
        archi_own::m5_cvec::AcvtFile acvt{};
        if (!archi_own::m5_cvec::read_acvt(acvt_p, acvt, err) ||
            acvt.hdr.n_samples != 2u || acvt.hdr.n_layers != 5u || acvt.hdr.n_embd != 128u ||
            acvt.hdr.n_probe_tokens != 2u || (acvt.hdr.flags & archi_own::m5_cvec::kFlagStreamAveraged) == 0u) {
            std::fprintf(stderr, "FAIL: ACVT validation failed: %s\n", err.c_str()); return 1;
        }
        std::fprintf(stderr, "[m5-parity] [PASS] ACVI -> ACVT 3-stream-averaged tap roundtrip\n");
    }

    // 5. Phase M5-5B: Per-Row Scaled FP8 E4M3 trunk vs BF16 reference (single-layer GPU==CPU + cos_sim >= 0.9995)
    //    + 5-layer E2E top-1 & cos_sim check (output FP8 vs BF16) + expert frequency dump & --expert-profile reload
    {
        // 5a. Single-layer Per-Row FP8 GEMV parity (GPU vs CPU FP8 ref AND FP8 vs BF16 ref cos_sim >= 0.9995)
        {
            const uint32_t T_t = 4u, N_t = 256u, K_t = 512u;
            auto w_f32 = det_vec((size_t) N_t * K_t, 5050u, 0.25f);
            auto x_f32 = det_vec((size_t) T_t * K_t, 5051u, 1.0f);
            std::vector<uint16_t> w_bf16((size_t) N_t * K_t);
            for (size_t i = 0; i < w_f32.size(); ++i) w_bf16[i] = archi_own::m5_io::f32_to_bf16(w_f32[i]);

            std::vector<uint8_t> w_fp8((size_t) N_t * K_t);
            std::vector<float> w_sc(N_t);
            archi_own::m5_io::convert_weight_to_fp8_row_parallel(
                reinterpret_cast<const uint8_t*>(w_bf16.data()), archi_own::m5_io::kGgmlTypeBf16,
                N_t, K_t, w_fp8.data(), w_sc.data(), 4);

            std::vector<float> y_bf16_cpu((size_t) T_t * N_t, 0.0f);
            std::vector<float> y_fp8_cpu((size_t) T_t * N_t, 0.0f);
            archi_own::m5_sycl::m5_linear_cpu(reinterpret_cast<const uint8_t*>(w_bf16.data()),
                                              archi_own::m5_io::kGgmlTypeBf16, (size_t) K_t * 2u,
                                              x_f32.data(), y_bf16_cpu.data(), T_t, N_t, K_t, K_t, N_t, false);
            archi_own::m5_sycl::m5_linear_fp8_row_cpu(w_fp8.data(), w_sc.data(),
                                                      x_f32.data(), y_fp8_cpu.data(), T_t, N_t, K_t, K_t, N_t, false);

            auto gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
            sycl::device dev = gpus.empty() ? sycl::device(sycl::default_selector_v) : gpus[0];
            sycl::queue q(dev, sycl::property::queue::in_order{});
            uint8_t* dw = sycl::malloc_device<uint8_t>(w_fp8.size(), q);
            float* dsc = sycl::malloc_device<float>(w_sc.size(), q);
            float* dx = sycl::malloc_device<float>(x_f32.size(), q);
            float* dy = sycl::malloc_device<float>(y_fp8_cpu.size(), q);
            q.memcpy(dw, w_fp8.data(), w_fp8.size());
            q.memcpy(dsc, w_sc.data(), w_sc.size() * sizeof(float));
            q.memcpy(dx, x_f32.data(), x_f32.size() * sizeof(float));
            archi_own::m5_sycl::launch_m5_linear(q, dw, archi_own::m5_io::kM5DevTypeFp8Row,
                                                 dx, dy, T_t, N_t, K_t, K_t, N_t, false, dsc);
            std::vector<float> y_fp8_gpu(y_fp8_cpu.size(), 0.0f);
            q.memcpy(y_fp8_gpu.data(), dy, y_fp8_gpu.size() * sizeof(float)).wait();
            sycl::free(dw, q); sycl::free(dsc, q); sycl::free(dx, q); sycl::free(dy, q);

            float max_gpu_cpu = 0.0f;
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < y_fp8_cpu.size(); ++i) {
                max_gpu_cpu = std::max(max_gpu_cpu, std::fabs(y_fp8_gpu[i] - y_fp8_cpu[i]));
                dot += (double) y_bf16_cpu[i] * (double) y_fp8_gpu[i];
                na += (double) y_bf16_cpu[i] * (double) y_bf16_cpu[i];
                nb += (double) y_fp8_gpu[i] * (double) y_fp8_gpu[i];
            }
            const double cs_lin = dot / (std::sqrt(na) * std::sqrt(nb));
            if (max_gpu_cpu > 1e-4f || cs_lin < 0.9995) {
                std::fprintf(stderr, "FAIL: FP8 single-layer parity max_gpu_cpu=%.3e cos_sim=%.6f\n", max_gpu_cpu, cs_lin);
                return 1;
            }
            std::fprintf(stderr, "[m5-parity] [PASS] FP8 Per-Row single-layer GPU==CPU (%.2e) & vs BF16 cos_sim=%.6f\n",
                         max_gpu_cpu, cs_lin);
        }

        // 5b. Full 5-layer E2E FP8 trunk: test output head FP8 vs BF16
        auto cos_sim_and_top1 = [](const std::vector<float>& a, const std::vector<float>& b,
                                   size_t& top_a, size_t& top_b) -> double {
            double dot = 0.0, na = 0.0, nb = 0.0;
            top_a = 0; top_b = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                dot += (double) a[i] * (double) b[i];
                na += (double) a[i] * (double) a[i];
                nb += (double) b[i] * (double) b[i];
                if (a[i] > a[top_a]) top_a = i;
                if (b[i] > b[top_b]) top_b = i;
            }
            return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
        };

        for (int out_fp8 = 0; out_fp8 <= 1; ++out_fp8) {
            archi_m5::M5Engine eng_chk;
            archi_m5::M5EngineConfig c = cfg;
            c.trunk_fp8 = true;
            c.trunk_fp8_output = (out_fp8 != 0);
            if (!eng_chk.init(c, err)) {
                std::fprintf(stderr, "FAIL: M5Engine FP8(out=%d) init: %s\n", out_fp8, err.c_str()); return 1;
            }
            std::vector<float> pf, dc;
            if (!eng_chk.forward_tokens(prefill_toks.data(), (uint32_t) prefill_toks.size(), 0u, pf, err) ||
                !eng_chk.forward_tokens(&decode_tok, 1u, (uint32_t) prefill_toks.size(), dc, err)) {
                std::fprintf(stderr, "FAIL: M5Engine FP8(out=%d) forward: %s\n", out_fp8, err.c_str()); return 1;
            }
            size_t ta_pf = 0, tb_pf = 0, ta_dc = 0, tb_dc = 0;
            const double cs_pf = cos_sim_and_top1(cpu_pf, pf, ta_pf, tb_pf);
            const double cs_dc = cos_sim_and_top1(cpu_dc, dc, ta_dc, tb_dc);
            std::fprintf(stderr, "[m5-parity] [INFO] 5-layer FP8(out=%d): cs_pf=%.6f (top1 %zu vs %zu) cs_dc=%.6f (top1 %zu vs %zu)\n",
                         out_fp8, cs_pf, ta_pf, tb_pf, cs_dc, ta_dc, tb_dc);
            if (ta_pf != tb_pf || ta_dc != tb_dc || cs_pf < 0.98 || cs_dc < 0.99) {
                std::fprintf(stderr, "FAIL: 5-layer FP8(out=%d) degraded\n", out_fp8); return 1;
            }
        }

        const std::string freq_p = (tmp / "mini_expert_freq.json").string();
        archi_m5::M5Engine eng_fp8;
        archi_m5::M5EngineConfig fcfg = cfg;
        fcfg.trunk_fp8 = true;
        fcfg.trunk_fp8_output = true;
        fcfg.dump_expert_freq_path = freq_p;
        if (!eng_fp8.init(fcfg, err)) {
            std::fprintf(stderr, "FAIL: M5Engine FP8 init: %s\n", err.c_str()); return 1;
        }
        std::vector<float> fp8_pf, fp8_dc;
        uint64_t l1_f = 0, cold_f = 0;
        if (!eng_fp8.forward_tokens(prefill_toks.data(), (uint32_t) prefill_toks.size(), 0u, fp8_pf, err, nullptr, &l1_f, &cold_f) ||
            !eng_fp8.forward_tokens(&decode_tok, 1u, (uint32_t) prefill_toks.size(), fp8_dc, err, nullptr, &l1_f, &cold_f)) {
            std::fprintf(stderr, "FAIL: M5Engine FP8 forward: %s\n", err.c_str()); return 1;
        }
        if (!eng_fp8.dump_expert_freq(freq_p, err) || eng_fp8.total_expert_selections() == 0u) {
            std::fprintf(stderr, "FAIL: dump_expert_freq: %s\n", err.c_str()); return 1;
        }
        // Reload using --expert-profile and verify non-uniform placement loads cleanly
        archi_m5::M5Engine eng_prof;
        archi_m5::M5EngineConfig pcfg = fcfg;
        pcfg.dump_expert_freq_path.clear();
        pcfg.expert_profile_path = freq_p;
        pcfg.min_slots_per_moe_layer = 2u;
        if (!eng_prof.init(pcfg, err)) {
            std::fprintf(stderr, "FAIL: M5Engine expert-profile init: %s\n", err.c_str()); return 1;
        }
        std::vector<float> prof_pf;
        uint64_t l1_p = 0, cold_p = 0;
        if (!eng_prof.forward_tokens(prefill_toks.data(), (uint32_t) prefill_toks.size(), 0u, prof_pf, err, nullptr, &l1_p, &cold_p)) {
            std::fprintf(stderr, "FAIL: M5Engine expert-profile forward: %s\n", err.c_str()); return 1;
        }
        size_t tp_a = 0, tp_b = 0;
        const double cs_prof = cos_sim_and_top1(fp8_pf, prof_pf, tp_a, tp_b);
        if (cs_prof < 0.99999 || tp_a != tp_b) {
            std::fprintf(stderr, "FAIL: expert-profile output mismatch cs=%.6f\n", cs_prof); return 1;
        }
        std::fprintf(stderr, "[m5-parity] [PASS] FP8 trunk & profile reload (L1=%llu->%llu, cos=%.6f)\n",
                     (unsigned long long) l1_f, (unsigned long long) l1_p, cs_prof);
    }

    // 6. Phase M5-6C: SYCL Command Graph + d_pos + Doorbell ON vs Graph OFF (--no-graph) parity
    //    Covers dense (pos=0..2), sparse (pos=4..6), CVec OFF (0-ULP / <= 1e-6), and CVec ON (<= 1e-5).
    {
        archi_m5::M5EngineConfig g_on_cfg = cfg;
        g_on_cfg.trunk_fp8 = true;
        g_on_cfg.use_graph = true;
        g_on_cfg.cvec_opts.files.push_back(archi_own::m5_cvec::M5CvecFileSpec{cvec_p, 1.0f});

        archi_m5::M5EngineConfig g_off_cfg = g_on_cfg;
        g_off_cfg.use_graph = false;

        archi_m5::M5Engine eng_on, eng_off;
        if (!eng_on.init(g_on_cfg, err) || !eng_off.init(g_off_cfg, err)) {
            std::fprintf(stderr, "FAIL: Phase M5-6C Graph init: %s\n", err.c_str());
            return 1;
        }
        const std::vector<int32_t> step_toks = {3, 17, 42, 88, 55, 19, 105};
        auto run_7_steps = [&](archi_m5::M5Engine& e, bool cv_on, float s1, float s2,
                               std::vector<float>& out_dense, std::vector<float>& out_sparse,
                               uint64_t& l1_cnt, uint64_t& cold_cnt) -> bool {
            e.reset_state();
            e.set_cvec_request(cv_on, s1, s2);
            l1_cnt = 0u;
            cold_cnt = 0u;
            for (uint32_t pos = 0; pos < (uint32_t) step_toks.size(); ++pos) {
                std::vector<float> logits;
                if (!e.forward_tokens(&step_toks[pos], 1u, pos, logits, err, nullptr, &l1_cnt, &cold_cnt)) {
                    return false;
                }
                if (pos == 2u) out_dense = std::move(logits);
                if (pos == 6u) out_sparse = std::move(logits);
            }
            return true;
        };

        std::vector<float> on_d0, on_s0, off_d0, off_s0;
        uint64_t on_l1 = 0, on_cold = 0, off_l1 = 0, off_cold = 0;
        if (!run_7_steps(eng_on, false, 1.0f, 1.0f, on_d0, on_s0, on_l1, on_cold) ||
            !run_7_steps(eng_off, false, 1.0f, 1.0f, off_d0, off_s0, off_l1, off_cold)) {
            std::fprintf(stderr, "FAIL: Phase M5-6C CVec OFF forward: %s\n", err.c_str());
            return 1;
        }
        float md_dense = 0.0f, md_sparse = 0.0f;
        for (size_t i = 0; i < on_d0.size(); ++i) md_dense = std::max(md_dense, std::fabs(on_d0[i] - off_d0[i]));
        for (size_t i = 0; i < on_s0.size(); ++i) md_sparse = std::max(md_sparse, std::fabs(on_s0[i] - off_s0[i]));
        if (md_dense > 1e-6f || md_sparse > 1e-6f || on_l1 != off_l1 || on_cold != off_cold) {
            std::fprintf(stderr, "FAIL: Graph ON vs OFF CVec OFF mismatch: dense=%.3e sparse=%.3e hits=(%llu/%llu vs %llu/%llu)\n",
                         md_dense, md_sparse,
                         (unsigned long long) on_l1, (unsigned long long) on_cold,
                         (unsigned long long) off_l1, (unsigned long long) off_cold);
            return 1;
        }

        // Also check CVec OFF again after CVec ON (0-ULP within Graph ON)
        std::vector<float> on_dc, on_sc, off_dc, off_sc;
        uint64_t cv_l1 = 0, cv_cold = 0, off_cv_l1 = 0, off_cv_cold = 0;
        if (!run_7_steps(eng_on, true, 1.2f, 0.7f, on_dc, on_sc, cv_l1, cv_cold) ||
            !run_7_steps(eng_off, true, 1.2f, 0.7f, off_dc, off_sc, off_cv_l1, off_cv_cold)) {
            std::fprintf(stderr, "FAIL: Phase M5-6C CVec ON forward: %s\n", err.c_str());
            return 1;
        }
        float md_cv = 0.0f;
        for (size_t i = 0; i < on_sc.size(); ++i) md_cv = std::max(md_cv, std::fabs(on_sc[i] - off_sc[i]));
        std::vector<float> reoff_d, reoff_s;
        uint64_t rl1 = 0, rcold = 0;
        if (!run_7_steps(eng_on, false, 1.0f, 1.0f, reoff_d, reoff_s, rl1, rcold)) {
            std::fprintf(stderr, "FAIL: Phase M5-6C CVec re-OFF forward: %s\n", err.c_str());
            return 1;
        }
        const bool reoff_exact = (reoff_d.size() == on_d0.size()) &&
                                 (std::memcmp(reoff_d.data(), on_d0.data(), reoff_d.size() * sizeof(float)) == 0) &&
                                 (reoff_s.size() == on_s0.size()) &&
                                 (std::memcmp(reoff_s.data(), on_s0.data(), reoff_s.size() * sizeof(float)) == 0);
        if (md_cv > 1e-5f || !reoff_exact) {
            std::fprintf(stderr, "FAIL: Graph CVec ON/OFF mismatch md_cv=%.3e reoff_exact=%d\n", md_cv, reoff_exact ? 1 : 0);
            return 1;
        }
        std::fprintf(stderr, "[m5-parity] [PASS] CommandGraph=%s dense=%.2e sparse=%.2e cvec_on=%.2e cvec_off=0-ULP (L1=%llu Cold=%llu)\n",
                     eng_on.use_graph() ? "on(doorbell)" : "fallback",
                     md_dense, md_sparse, md_cv,
                     (unsigned long long) on_l1, (unsigned long long) on_cold);
    }

    // 7. Phase M5-6D: --pack-cache write -> reload 0-ULP exact match -> config mismatch invalidation
    {
        const std::string pack_p = (tmp / "mini_m5_v3.pack").string();
        archi_m5::M5EngineConfig pc_cfg = cfg;
        pc_cfg.trunk_fp8 = true;
        pc_cfg.trunk_fp8_output = true;
        pc_cfg.pack_cache_path = pack_p;

        std::vector<float> logits_miss, logits_hit;
        {
            archi_m5::M5Engine eng_miss;
            if (!eng_miss.init(pc_cfg, err)) {
                std::fprintf(stderr, "FAIL: Phase M5-6D pack-cache write init: %s\n", err.c_str());
                return 1;
            }
            if (eng_miss.pack_cache_status() != "miss_saved") {
                std::fprintf(stderr, "FAIL: expected pack_cache_status=miss_saved, got %s\n",
                             eng_miss.pack_cache_status().c_str());
                return 1;
            }
            std::vector<float> pf;
            if (!eng_miss.forward_tokens(prefill_toks.data(), (uint32_t) prefill_toks.size(), 0u, pf, err) ||
                !eng_miss.forward_tokens(&decode_tok, 1u, (uint32_t) prefill_toks.size(), logits_miss, err)) {
                std::fprintf(stderr, "FAIL: Phase M5-6D miss forward: %s\n", err.c_str());
                return 1;
            }
        }
        {
            archi_m5::M5Engine eng_hit;
            if (!eng_hit.init(pc_cfg, err)) {
                std::fprintf(stderr, "FAIL: Phase M5-6D pack-cache reload init: %s\n", err.c_str());
                return 1;
            }
            if (eng_hit.pack_cache_status() != "hit") {
                std::fprintf(stderr, "FAIL: expected pack_cache_status=hit, got %s\n",
                             eng_hit.pack_cache_status().c_str());
                return 1;
            }
            std::vector<float> pf;
            if (!eng_hit.forward_tokens(prefill_toks.data(), (uint32_t) prefill_toks.size(), 0u, pf, err) ||
                !eng_hit.forward_tokens(&decode_tok, 1u, (uint32_t) prefill_toks.size(), logits_hit, err)) {
                std::fprintf(stderr, "FAIL: Phase M5-6D hit forward: %s\n", err.c_str());
                return 1;
            }
        }
        if (logits_miss.size() != logits_hit.size() ||
            std::memcmp(logits_miss.data(), logits_hit.data(), logits_miss.size() * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL: Phase M5-6D pack-cache reload is not 0-ULP bit-identical!\n");
            return 1;
        }
        // Verify invalidation when config changes (e.g., trunk_fp8_output=false)
        {
            archi_m5::M5EngineConfig inv_cfg = pc_cfg;
            inv_cfg.trunk_fp8_output = false;
            archi_m5::M5Engine eng_inv;
            if (!eng_inv.init(inv_cfg, err) || eng_inv.pack_cache_status() != "miss_saved") {
                std::fprintf(stderr, "FAIL: Phase M5-6D invalidation check failed (status=%s err=%s)\n",
                             eng_inv.pack_cache_status().c_str(), err.c_str());
                return 1;
            }
        }
        std::fprintf(stderr, "[m5-parity] [PASS] --pack-cache write->hit=0-ULP & config-mismatch invalidation\n");
    }

    // 8. v2 branch_writes ControlVector parity (Prefill + Decode + CommandGraph + reload_cvec) & rollout tap
    {
        const std::string bw_cvec_p = (tmp / "mini-m5-cvec-bw.gguf").string();
        const std::string acvt_roll_p = (tmp / "mini_rollout.acvt").string();
        if (!build_synthetic_branch_writes_cvec_gguf(bw_cvec_p, 5u, 128u)) {
            std::fprintf(stderr, "FAIL: could not write branch_writes cvec GGUF\n"); return 1;
        }
        archi_own::m5_cvec::M5CvecLoadOptions bw_opt{};
        bw_opt.files.push_back({bw_cvec_p, 1.0f});
        bw_opt.layer_start = 0;
        bw_opt.layer_end = 4;
        bw_opt.mode = 0;

        archi_own::m5_cvec::M5CvecHostData bw_host{};
        if (!archi_own::m5_cvec::load_m5_cvec_gguf(bw_opt, 5u, 128u, bw_host, err) ||
            bw_host.apply_target != archi_own::m5_cvec::kCvecTargetBranchWrites ||
            bw_host.info_summary().find(":bw") == std::string::npos) {
            std::fprintf(stderr, "FAIL: load branch_writes cvec failed (%s, target=%d, sum=%s)\n",
                         err.c_str(), bw_host.apply_target, bw_host.info_summary().c_str());
            return 1;
        }

        CpuM5Ref cpu_bw(cpu_model, 64u);
        cpu_bw.cvec = &bw_host;
        cpu_bw.cvec_on = true;
        cpu_bw.cvec_s1 = 1.15f;
        cpu_bw.cvec_s2 = 0.65f;
        auto ref_bw_pf = cpu_bw.forward(prefill_toks, 0u);
        auto ref_bw_dc = cpu_bw.forward({decode_tok}, (uint32_t) prefill_toks.size());

        archi_m5::M5EngineConfig bw_cfg = cfg;
        bw_cfg.use_graph = true;
        bw_cfg.cvec_opts = bw_opt;
        archi_m5::M5Engine eng_bw;
        if (!eng_bw.init(bw_cfg, err)) {
            std::fprintf(stderr, "FAIL: branch_writes engine init: %s\n", err.c_str()); return 1;
        }
        // OFF must remain 0-ULP identical to baseline
        eng_bw.set_cvec_request(false, 1.15f, 0.65f);
        std::vector<float> bw_off_pf;
        if (!eng_bw.forward_tokens(prefill_toks.data(), (uint32_t) prefill_toks.size(), 0u, bw_off_pf, err) ||
            std::memcmp(bw_off_pf.data(), gpu_pf.data(), gpu_pf.size() * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL: branch_writes CVec OFF is not 0-ULP identical\n"); return 1;
        }
        // ON Prefill + Decode (with Graph enabled) vs CPU reference
        eng_bw.reset_state();
        eng_bw.set_cvec_request(true, 1.15f, 0.65f);
        std::vector<float> gpu_bw_pf, gpu_bw_dc;
        if (!eng_bw.forward_tokens(prefill_toks.data(), (uint32_t) prefill_toks.size(), 0u, gpu_bw_pf, err) ||
            !eng_bw.forward_tokens(&decode_tok, 1u, (uint32_t) prefill_toks.size(), gpu_bw_dc, err)) {
            std::fprintf(stderr, "FAIL: branch_writes forward: %s\n", err.c_str()); return 1;
        }
        float max_bw_pf = 0.0f, max_bw_dc = 0.0f, shift_bw = 0.0f;
        for (size_t i = 0; i < ref_bw_pf.size(); ++i) {
            max_bw_pf = std::max(max_bw_pf, std::fabs(ref_bw_pf[i] - gpu_bw_pf[i]));
            max_bw_dc = std::max(max_bw_dc, std::fabs(ref_bw_dc[i] - gpu_bw_dc[i]));
            shift_bw = std::max(shift_bw, std::fabs(gpu_pf[i] - gpu_bw_pf[i]));
        }
        if (max_bw_pf > 1e-4f || max_bw_dc > 1e-4f || shift_bw < 1e-4f) {
            std::fprintf(stderr, "FAIL: branch_writes GPU==CPU mismatch pf=%.3e dc=%.3e shift=%.3e\n",
                         max_bw_pf, max_bw_dc, shift_bw);
            return 1;
        }
        // Verify Graph ON vs Graph OFF parity for branch_writes T==1 decode
        archi_m5::M5EngineConfig bw_ng_cfg = bw_cfg;
        bw_ng_cfg.use_graph = false;
        archi_m5::M5Engine eng_bw_ng;
        if (!eng_bw_ng.init(bw_ng_cfg, err)) {
            std::fprintf(stderr, "FAIL: branch_writes no-graph init: %s\n", err.c_str()); return 1;
        }
        eng_bw_ng.set_cvec_request(true, 1.15f, 0.65f);
        std::vector<float> ng_pf, ng_dc;
        if (!eng_bw_ng.forward_tokens(prefill_toks.data(), (uint32_t) prefill_toks.size(), 0u, ng_pf, err) ||
            !eng_bw_ng.forward_tokens(&decode_tok, 1u, (uint32_t) prefill_toks.size(), ng_dc, err)) {
            std::fprintf(stderr, "FAIL: branch_writes no-graph forward: %s\n", err.c_str()); return 1;
        }
        float md_bw_g = 0.0f;
        for (size_t i = 0; i < ng_dc.size(); ++i) md_bw_g = std::max(md_bw_g, std::fabs(gpu_bw_dc[i] - ng_dc[i]));
        if (md_bw_g > 1e-5f) {
            std::fprintf(stderr, "FAIL: branch_writes Graph vs NoGraph mismatch %.3e\n", md_bw_g); return 1;
        }

        // Verify hot reload_cvec: switch from branch_writes -> legacy block_end -> unload (0-ULP)
        archi_own::m5_cvec::M5CvecLoadOptions leg_opt{};
        leg_opt.files.push_back({cvec_p, 1.0f});
        leg_opt.layer_start = 1;
        leg_opt.layer_end = 3;
        if (!eng_bw.reload_cvec(leg_opt, err) || eng_bw.cvec_apply_target() != archi_own::m5_cvec::kCvecTargetBlockEnd) {
            std::fprintf(stderr, "FAIL: reload_cvec to block_end failed: %s\n", err.c_str()); return 1;
        }
        archi_own::m5_cvec::M5CvecLoadOptions empty_opt{};
        if (!eng_bw.reload_cvec(empty_opt, err) || eng_bw.has_cvec()) {
            std::fprintf(stderr, "FAIL: reload_cvec unload failed: %s\n", err.c_str()); return 1;
        }
        eng_bw.reset_state();
        std::vector<float> unloaded_pf;
        if (!eng_bw.forward_tokens(prefill_toks.data(), (uint32_t) prefill_toks.size(), 0u, unloaded_pf, err) ||
            std::memcmp(unloaded_pf.data(), gpu_pf.data(), gpu_pf.size() * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL: reload_cvec unload is not 0-ULP identical\n"); return 1;
        }

        // Verify thinking rollout tap (rollout_k = 4) vs legacy tap (rollout_k = 0)
        archi_own::m5_cvec::AcviFile acvi_r{};
        acvi_r.max_probe_tokens = 2u;
        acvi_r.samples.push_back({{1, 7, 19}});
        acvi_r.samples.push_back({{3, 11, 23, 31}});
        if (!archi_own::m5_cvec::write_acvi(acvi_p, acvi_r, err) ||
            !eng_bw.run_cvec_tap(acvi_p, acvt_p, err, 0u) ||
            !eng_bw.run_cvec_tap(acvi_p, acvt_roll_p, err, 4u)) {
            std::fprintf(stderr, "FAIL: rollout cvec tap failed: %s\n", err.c_str()); return 1;
        }
        archi_own::m5_cvec::AcvtFile acvt0{}, acvt4{};
        if (!archi_own::m5_cvec::read_acvt(acvt_p, acvt0, err) ||
            !archi_own::m5_cvec::read_acvt(acvt_roll_p, acvt4, err)) {
            std::fprintf(stderr, "FAIL: read rollout ACVT failed: %s\n", err.c_str()); return 1;
        }
        if ((acvt0.hdr.flags & archi_own::m5_cvec::kFlagRolloutTap) != 0u ||
            (acvt4.hdr.flags & archi_own::m5_cvec::kFlagRolloutTap) == 0u ||
            acvt4.hdr.n_probe_tokens != 4u || acvt4.samples.size() != 2u ||
            acvt4.samples[0].probe_ids.size() != 4u) {
            std::fprintf(stderr, "FAIL: rollout ACVT header/probe mismatch (flags0=%u flags4=%u npt=%u)\n",
                         acvt0.hdr.flags, acvt4.hdr.flags, acvt4.hdr.n_probe_tokens);
            return 1;
        }
        float max_roll_diff = 0.0f;
        bool roll_fin = true;
        for (size_t i = 0; i < acvt4.samples[0].residuals.size(); ++i) {
            if (!std::isfinite(acvt4.samples[0].residuals[i])) roll_fin = false;
            max_roll_diff = std::max(max_roll_diff, std::fabs(acvt4.samples[0].residuals[i] - acvt0.samples[0].residuals[i]));
        }
        if (!roll_fin || max_roll_diff < 1e-6f) {
            std::fprintf(stderr, "FAIL: rollout residuals invalid or unchanged (fin=%d diff=%.3e)\n",
                         roll_fin ? 1 : 0, max_roll_diff);
            return 1;
        }
        std::fprintf(stderr, "[m5-parity] [PASS] v2 branch_writes (pf=%.2e dc=%.2e graph=%.2e) + reload_cvec + rollout tap (diff=%.2e)\n",
                     max_bw_pf, max_bw_dc, md_bw_g, max_roll_diff);
    }

    // 9. v3 Rank-4 orthonormal subspace branch_writes parity (FP64 Gram-Schmidt + Prefill + Decode + Graph)
    //    + long Thinking windowed rollout tap (rollout_k=72 > 64, skip=12, post_think=4)
    {
        const std::string r4_cvec_p = (tmp / "mini-m5-cvec-r4-bw.gguf").string();
        const std::string acvt_long_p = (tmp / "mini_rollout_long.acvt").string();
        if (!build_synthetic_rank4_branch_writes_cvec_gguf(r4_cvec_p, 5u, 128u)) {
            std::fprintf(stderr, "FAIL: could not write Rank-4 branch_writes cvec GGUF\n"); return 1;
        }
        archi_own::m5_cvec::M5CvecLoadOptions r4_opt{};
        r4_opt.files.push_back({r4_cvec_p, 1.0f});
        r4_opt.layer_start = 1;
        r4_opt.layer_end = 4;
        r4_opt.mode = 0;

        archi_own::m5_cvec::M5CvecHostData r4_host{};
        if (!archi_own::m5_cvec::load_m5_cvec_gguf(r4_opt, 5u, 128u, r4_host, err) ||
            r4_host.rank != 4 || r4_host.apply_target != archi_own::m5_cvec::kCvecTargetBranchWrites ||
            r4_host.info_summary().find(":r4:bw") == std::string::npos) {
            std::fprintf(stderr, "FAIL: load Rank-4 cvec failed (%s, rank=%d, sum=%s)\n",
                         err.c_str(), r4_host.rank, r4_host.info_summary().c_str());
            return 1;
        }
        // Verify FP64 Gram-Schmidt orthonormality across all 4 axes on active layers
        const std::vector<float>* dirs[4] = {&r4_host.dir1, &r4_host.dir2, &r4_host.dir3, &r4_host.dir4};
        double max_ortho_err = 0.0;
        for (int l = 1; l <= 4; ++l) {
            for (int a = 0; a < 4; ++a) {
                for (int b = a; b < 4; ++b) {
                    double dot = 0.0;
                    const float* va = dirs[a]->data() + (size_t) l * 128u;
                    const float* vb = dirs[b]->data() + (size_t) l * 128u;
                    for (uint32_t d = 0; d < 128u; ++d) dot += (double) va[d] * (double) vb[d];
                    const double expect = (a == b) ? 1.0 : 0.0;
                    max_ortho_err = std::max(max_ortho_err, std::fabs(dot - expect));
                }
            }
        }
        if (max_ortho_err > 1e-5) {
            std::fprintf(stderr, "FAIL: Rank-4 Gram-Schmidt max_ortho_err=%.3e\n", max_ortho_err);
            return 1;
        }

        CpuM5Ref cpu_r4(cpu_model, 64u);
        cpu_r4.cvec = &r4_host;
        cpu_r4.cvec_on = true;
        cpu_r4.cvec_s1 = 1.25f; cpu_r4.cvec_s2 = 1.25f; cpu_r4.cvec_s3 = 1.25f; cpu_r4.cvec_s4 = 1.25f;
        auto ref_r4_pf = cpu_r4.forward(prefill_toks, 0u);
        auto ref_r4_dc = cpu_r4.forward({decode_tok}, (uint32_t) prefill_toks.size());

        archi_m5::M5EngineConfig r4_cfg = cfg;
        r4_cfg.max_ctx = 128u;
        r4_cfg.use_graph = true;
        r4_cfg.cvec_opts = r4_opt;
        archi_m5::M5Engine eng_r4;
        if (!eng_r4.init(r4_cfg, err)) {
            std::fprintf(stderr, "FAIL: Rank-4 engine init: %s\n", err.c_str()); return 1;
        }
        eng_r4.set_cvec_request(true, 1.25f, 1.25f, 1.25f, 1.25f);
        std::vector<float> gpu_r4_pf, gpu_r4_dc;
        if (!eng_r4.forward_tokens(prefill_toks.data(), (uint32_t) prefill_toks.size(), 0u, gpu_r4_pf, err) ||
            !eng_r4.forward_tokens(&decode_tok, 1u, (uint32_t) prefill_toks.size(), gpu_r4_dc, err)) {
            std::fprintf(stderr, "FAIL: Rank-4 forward: %s\n", err.c_str()); return 1;
        }
        float max_r4_pf = 0.0f, max_r4_dc = 0.0f;
        for (size_t i = 0; i < ref_r4_pf.size(); ++i) {
            max_r4_pf = std::max(max_r4_pf, std::fabs(ref_r4_pf[i] - gpu_r4_pf[i]));
            max_r4_dc = std::max(max_r4_dc, std::fabs(ref_r4_dc[i] - gpu_r4_dc[i]));
        }
        if (max_r4_pf > 1e-4f || max_r4_dc > 1e-4f) {
            std::fprintf(stderr, "FAIL: Rank-4 GPU==CPU mismatch pf=%.3e dc=%.3e\n", max_r4_pf, max_r4_dc);
            return 1;
        }
        // Long Thinking windowed rollout tap (> 64 tokens, skip=12, post_think=4)
        archi_own::m5_cvec::AcviFile acvi_l{};
        acvi_l.max_probe_tokens = 76u;
        acvi_l.samples.push_back({{1, 7, 19}});
        if (!archi_own::m5_cvec::write_acvi(acvi_p, acvi_l, err) ||
            !eng_r4.run_cvec_tap(acvi_p, acvt_long_p, err, 72u, 12u, 4u)) {
            std::fprintf(stderr, "FAIL: long windowed rollout tap: %s\n", err.c_str()); return 1;
        }
        archi_own::m5_cvec::AcvtFile acvt_l{};
        if (!archi_own::m5_cvec::read_acvt(acvt_long_p, acvt_l, err) ||
            acvt_l.hdr.n_probe_tokens != 76u ||
            (acvt_l.hdr.flags & archi_own::m5_cvec::kFlagRolloutWindowed) == 0u ||
            acvt_l.samples[0].probe_ids.size() != 76u) {
            std::fprintf(stderr, "FAIL: long windowed ACVT check failed (npt=%u flags=%u)\n",
                         acvt_l.hdr.n_probe_tokens, acvt_l.hdr.flags);
            return 1;
        }
        std::fprintf(stderr, "[m5-parity] [PASS] v3 Rank-4 branch_writes (ortho=%.2e pf=%.2e dc=%.2e) + long windowed tap (npt=%u)\n",
                     max_ortho_err, max_r4_pf, max_r4_dc, acvt_l.hdr.n_probe_tokens);
    }

    // 10. v4 Rank-6 branch_writes parity + hc_head_read weighted 3-stream readout + On-Policy steered tap
    {
        // 10a. Unit test for readout_3streams_to_f32 (NemoChonk weights vs nullptr uniform fallback)
        {
            const float raw[2 * 3 * 2] = {
                1.0f, 2.0f,   10.0f, 20.0f,   100.0f, 200.0f,
                3.0f, 4.0f,   30.0f, 40.0f,   300.0f, 400.0f,
            };
            const float hhr[3] = {0.7813f, 0.0550f, 0.5196f};
            float out_w[4]{}, out_u[4]{};
            archi_own::m5_cvec::readout_3streams_to_f32(raw, 2u, 2u, hhr, out_w);
            archi_own::m5_cvec::readout_3streams_to_f32(raw, 2u, 2u, nullptr, out_u);
            const double l1 = 0.7813 + 0.0550 + 0.5196;
            const double exp0 = (0.7813 * 1.0 + 0.0550 * 10.0 + 0.5196 * 100.0) / l1;
            const double exp_u0 = (1.0 + 10.0 + 100.0) / 3.0;
            if (std::fabs((double) out_w[0] - exp0) > 1e-4 || std::fabs((double) out_u[0] - exp_u0) > 1e-4) {
                std::fprintf(stderr, "FAIL: readout_3streams_to_f32 mismatch w=%.6f(exp %.6f) u=%.6f(exp %.6f)\n",
                             out_w[0], exp0, out_u[0], exp_u0);
                return 1;
            }
        }

        // 10b. Rank-6 GGUF load + 6x6 Gram-Schmidt orthonormality + GPU==CPU Prefill & Decode (Graph ON) + OFF 0-ULP
        const std::string r6_cvec_p = (tmp / "mini-m5-cvec-r6-bw.gguf").string();
        const std::string acvt_raw_p = (tmp / "mini_v4_raw.acvt").string();
        const std::string acvt_st_p = (tmp / "mini_v4_steered.acvt").string();
        if (!build_synthetic_rank6_branch_writes_cvec_gguf(r6_cvec_p, 5u, 128u)) {
            std::fprintf(stderr, "FAIL: could not write Rank-6 branch_writes cvec GGUF\n"); return 1;
        }
        archi_own::m5_cvec::M5CvecLoadOptions r6_opt{};
        r6_opt.files.push_back({r6_cvec_p, 1.0f});
        r6_opt.layer_start = 1;
        r6_opt.layer_end = 4;
        r6_opt.mode = 0;

        archi_own::m5_cvec::M5CvecHostData r6_host{};
        if (!archi_own::m5_cvec::load_m5_cvec_gguf(r6_opt, 5u, 128u, r6_host, err) ||
            r6_host.rank != 6 || r6_host.apply_target != archi_own::m5_cvec::kCvecTargetBranchWrites ||
            r6_host.info_summary().find(":r6:bw") == std::string::npos) {
            std::fprintf(stderr, "FAIL: load Rank-6 cvec failed (%s, rank=%d, sum=%s)\n",
                         err.c_str(), r6_host.rank, r6_host.info_summary().c_str());
            return 1;
        }
        const std::vector<float>* dirs6[6] = {
            &r6_host.dir1, &r6_host.dir2, &r6_host.dir3, &r6_host.dir4, &r6_host.dir5, &r6_host.dir6};
        double max_ortho6 = 0.0;
        for (int l = 1; l <= 4; ++l) {
            for (int a = 0; a < 6; ++a) {
                for (int b = a; b < 6; ++b) {
                    double dot = 0.0;
                    const float* va = dirs6[a]->data() + (size_t) l * 128u;
                    const float* vb = dirs6[b]->data() + (size_t) l * 128u;
                    for (uint32_t d = 0; d < 128u; ++d) dot += (double) va[d] * (double) vb[d];
                    const double expect = (a == b) ? 1.0 : 0.0;
                    max_ortho6 = std::max(max_ortho6, std::fabs(dot - expect));
                }
            }
        }
        if (max_ortho6 > 1e-5) {
            std::fprintf(stderr, "FAIL: Rank-6 Gram-Schmidt max_ortho_err=%.3e\n", max_ortho6);
            return 1;
        }

        CpuM5Ref cpu_r6(cpu_model, 64u);
        cpu_r6.cvec = &r6_host;
        cpu_r6.cvec_on = true;
        cpu_r6.cvec_s1 = 1.10f; cpu_r6.cvec_s2 = 1.05f; cpu_r6.cvec_s3 = 1.00f;
        cpu_r6.cvec_s4 = 0.95f; cpu_r6.cvec_s5 = 0.90f; cpu_r6.cvec_s6 = 0.85f;
        auto ref_r6_pf = cpu_r6.forward(prefill_toks, 0u);
        auto ref_r6_dc = cpu_r6.forward({decode_tok}, (uint32_t) prefill_toks.size());

        archi_m5::M5EngineConfig r6_cfg = cfg;
        r6_cfg.max_ctx = 128u;
        r6_cfg.use_graph = true;
        r6_cfg.cvec_opts = r6_opt;
        archi_m5::M5Engine eng_r6;
        if (!eng_r6.init(r6_cfg, err)) {
            std::fprintf(stderr, "FAIL: Rank-6 engine init: %s\n", err.c_str()); return 1;
        }
        // CVec OFF 0-ULP check against baseline gpu_pf
        eng_r6.set_cvec_request(false, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f);
        std::vector<float> gpu_r6_off;
        if (!eng_r6.forward_tokens(prefill_toks.data(), (uint32_t) prefill_toks.size(), 0u, gpu_r6_off, err)) {
            std::fprintf(stderr, "FAIL: Rank-6 OFF forward: %s\n", err.c_str()); return 1;
        }
        if (gpu_r6_off.size() != gpu_pf.size() ||
            std::memcmp(gpu_r6_off.data(), gpu_pf.data(), gpu_pf.size() * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL: Rank-6 CVec OFF is not 0-ULP identical\n"); return 1;
        }

        eng_r6.reset_state();
        eng_r6.set_cvec_request(true, 1.10f, 1.05f, 1.00f, 0.95f, 0.90f, 0.85f);
        std::vector<float> gpu_r6_pf, gpu_r6_dc;
        if (!eng_r6.forward_tokens(prefill_toks.data(), (uint32_t) prefill_toks.size(), 0u, gpu_r6_pf, err) ||
            !eng_r6.forward_tokens(&decode_tok, 1u, (uint32_t) prefill_toks.size(), gpu_r6_dc, err)) {
            std::fprintf(stderr, "FAIL: Rank-6 forward: %s\n", err.c_str()); return 1;
        }
        float max_r6_pf = 0.0f, max_r6_dc = 0.0f;
        for (size_t i = 0; i < ref_r6_pf.size(); ++i) {
            max_r6_pf = std::max(max_r6_pf, std::fabs(ref_r6_pf[i] - gpu_r6_pf[i]));
            max_r6_dc = std::max(max_r6_dc, std::fabs(ref_r6_dc[i] - gpu_r6_dc[i]));
        }
        if (max_r6_pf > 1e-4f || max_r6_dc > 1e-4f) {
            std::fprintf(stderr, "FAIL: Rank-6 GPU==CPU mismatch pf=%.3e dc=%.3e\n", max_r6_pf, max_r6_dc);
            return 1;
        }

        // 10c. On-Policy Steered Tap (--cvec-tap-with-cvec) vs Raw Tap comparison
        archi_own::m5_cvec::AcviFile acvi_v4{};
        acvi_v4.max_probe_tokens = 8u;
        acvi_v4.samples.push_back({{1, 7, 19}});
        if (!archi_own::m5_cvec::write_acvi(acvi_p, acvi_v4, err) ||
            !eng_r6.run_cvec_tap(acvi_p, acvt_raw_p, err, 6u, 1u, 2u, /*tap_with_cvec=*/false, 1.0f) ||
            !eng_r6.run_cvec_tap(acvi_p, acvt_st_p, err, 6u, 1u, 2u, /*tap_with_cvec=*/true, 1.0f)) {
            std::fprintf(stderr, "FAIL: v4 raw/steered tap failed: %s\n", err.c_str()); return 1;
        }
        archi_own::m5_cvec::AcvtFile acvt_raw{}, acvt_st{};
        if (!archi_own::m5_cvec::read_acvt(acvt_raw_p, acvt_raw, err) ||
            !archi_own::m5_cvec::read_acvt(acvt_st_p, acvt_st, err)) {
            std::fprintf(stderr, "FAIL: read v4 ACVT failed: %s\n", err.c_str()); return 1;
        }
        if ((acvt_raw.hdr.flags & archi_own::m5_cvec::kFlagHeadReadoutWeighted) == 0u ||
            (acvt_raw.hdr.flags & archi_own::m5_cvec::kFlagSteeredTap) != 0u ||
            (acvt_st.hdr.flags & archi_own::m5_cvec::kFlagHeadReadoutWeighted) == 0u ||
            (acvt_st.hdr.flags & archi_own::m5_cvec::kFlagSteeredTap) == 0u) {
            std::fprintf(stderr, "FAIL: v4 ACVT flags mismatch raw=%u steered=%u\n",
                         acvt_raw.hdr.flags, acvt_st.hdr.flags);
            return 1;
        }
        float max_steer_diff = 0.0f;
        for (size_t i = 0; i < acvt_raw.samples[0].residuals.size(); ++i) {
            max_steer_diff = std::max(max_steer_diff,
                std::fabs(acvt_raw.samples[0].residuals[i] - acvt_st.samples[0].residuals[i]));
        }
        if (max_steer_diff < 1e-4f) {
            std::fprintf(stderr, "FAIL: steered tap did not change residuals (diff=%.3e)\n", max_steer_diff);
            return 1;
        }
        // 10d. TurnCheckpoint scale5/scale6 mismatch guard
        if (archi_own::m5_cvec::turn_checkpoint_cvec_matches(
                true, 0, 1.0f, 1.0f, true, 0, 1.0f, 1.0f, 1, 1, 0u, 0u, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.5f, 1.0f, 1.0f) ||
            archi_own::m5_cvec::turn_checkpoint_cvec_matches(
                true, 0, 1.0f, 1.0f, true, 0, 1.0f, 1.0f, 1, 1, 0u, 0u, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.5f)) {
            std::fprintf(stderr, "FAIL: TurnCheckpoint scale5/scale6 mismatch guard failed\n");
            return 1;
        }
        std::fprintf(stderr, "[m5-parity] [PASS] v4 Rank-6 branch_writes (ortho=%.2e pf=%.2e dc=%.2e) + hc_head_read + steered tap (diff=%.2e)\n",
                     max_ortho6, max_r6_pf, max_r6_dc, max_steer_diff);
    }

    fs::remove_all(tmp, ec);
    std::fprintf(stderr, "[m5-parity] ALL PASS\n");
    return 0;
}
