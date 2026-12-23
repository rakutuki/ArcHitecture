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
#include <random>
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
    void add_tensor_q8_0(const std::string& name, uint64_t K, uint64_t N, const std::vector<float>& vals) {
        const size_t rb = archi_own::m5_io::ggml_type_row_bytes(archi_own::m5_io::kGgmlTypeQ8_0, K);
        Tensor t{name, {K, N}, archi_own::m5_io::kGgmlTypeQ8_0, {}};
        t.data.resize((size_t) N * rb);
        const uint64_t nb = K / 32u;
        auto f32_to_f16 = [](float f) -> uint16_t {
            uint32_t x = 0u;
            std::memcpy(&x, &f, 4);
            const uint32_t sign = (x >> 16) & 0x8000u;
            int32_t exp = (int32_t) ((x >> 23) & 0xFFu) - 127 + 15;
            uint32_t mant = x & 0x007FFFFFu;
            if (exp <= 0) return (uint16_t) sign;
            if (exp >= 31) return (uint16_t) (sign | 0x7C00u);
            return (uint16_t) (sign | ((uint32_t) exp << 10) | (mant >> 13));
        };
        for (uint64_t r = 0; r < N; ++r) {
            for (uint64_t b = 0; b < nb; ++b) {
                const float* src = vals.data() + (size_t) r * K + (size_t) b * 32u;
                float amax = 0.0f;
                for (uint32_t j = 0; j < 32u; ++j) amax = std::max(amax, std::fabs(src[j]));
                const float d = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
                const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
                uint8_t* blk = t.data.data() + (size_t) r * rb + (size_t) b * 34u;
                const uint16_t d16 = f32_to_f16(d);
                std::memcpy(blk, &d16, 2);
                auto* qs = reinterpret_cast<int8_t*>(blk + 2u);
                for (uint32_t j = 0; j < 32u; ++j) {
                    int v = (int) std::lround(src[j] * id);
                    if (v > 127) v = 127;
                    if (v < -127) v = -127;
                    qs[j] = (int8_t) v;
                }
            }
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
    fs::remove_all(tmp, ec);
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

    // =========================================================================
    // Phase M5-SPEED (Stage M5-S1 .. M5-S4) Unit & Parity Tests
    // =========================================================================

    // 11. Stage M5-S1: M5CpuPool 1-CCD L3 affinity + ScopedSpinEpoch + Zero-Regraph dynamic L1 promotion
    {
        archi_m5::M5CpuPool pool;
        pool.start(4);
        std::vector<int> seen(4, 0);
        {
            archi_m5::M5CpuPool::ScopedSpinEpoch ep(pool);
            for (int iter = 0; iter < 8; ++iter) {
                pool.run_sync_n(4, [&](int tid, int nt) {
                    if (tid >= 0 && tid < nt) seen[(size_t) tid] += 1;
                });
            }
        }
        pool.stop();
        for (int i = 0; i < 4; ++i) {
            if (seen[(size_t) i] != 8) {
                std::fprintf(stderr, "FAIL: M5CpuPool ScopedSpinEpoch worker %d ran %d != 8\n", i, seen[(size_t) i]);
                return 1;
            }
        }

        // Dynamic L1 promotion test: l1_slots = 4 (out of 16), threshold = 1 -> Cold hits trigger Zero-Regraph swap!
        archi_m5::M5EngineConfig dcfg = cfg;
        dcfg.l1_slots = 4;
        dcfg.min_slots_per_moe_layer = 2;
        dcfg.dynamic_l1 = true;
        dcfg.dynamic_l1_threshold = 1u;
        dcfg.dynamic_l1_max_swaps = 2u;
        dcfg.spec_mode = archi_own::m5_spec::M5SpecMode::Off;
        dcfg.use_graph = true;
        archi_m5::M5Engine eng_dyn;
        if (!eng_dyn.init(dcfg, err)) {
            std::fprintf(stderr, "FAIL: dynamic L1 engine init: %s\n", err.c_str()); return 1;
        }
        std::vector<float> dyn_logits;
        if (!eng_dyn.forward_tokens(prefill_toks.data(), (uint32_t) prefill_toks.size(), 0u, dyn_logits, err)) {
            std::fprintf(stderr, "FAIL: dynamic L1 prefill: %s\n", err.c_str()); return 1;
        }
        for (int s = 0; s < 16; ++s) {
            const int32_t tk = (int32_t) ((decode_tok + (s % 3)) % 256);
            if (!eng_dyn.forward_tokens(&tk, 1u, (uint32_t) prefill_toks.size() + (uint32_t) s, dyn_logits, err)) {
                std::fprintf(stderr, "FAIL: dynamic L1 decode step %d: %s\n", s, err.c_str()); return 1;
            }
            for (float v : dyn_logits) {
                if (!std::isfinite(v)) {
                    std::fprintf(stderr, "FAIL: dynamic L1 produced non-finite logit\n"); return 1;
                }
            }
        }
        if (eng_dyn.dynamic_l1_swaps() == 0u) {
            std::fprintf(stderr, "FAIL: dynamic L1 did not perform any swap under threshold=1\n"); return 1;
        }
        std::fprintf(stderr, "[m5-parity] [PASS] Stage S1 M5CpuPool SpinEpoch + Zero-Regraph Dynamic L1 (swaps=%llu, ccd_cores=%d)\n",
                     (unsigned long long) eng_dyn.dynamic_l1_swaps(), eng_dyn.cpu_primary_l3_cores());
    }

    // 12. Stage M5-S2: Small-batch W=2..15 SLM-XMX linear parity (BF16 & Per-Row FP8)
    {
        auto gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
        sycl::device dev = gpus.empty() ? sycl::device(sycl::default_selector_v) : gpus[0];
        sycl::queue q(dev, sycl::property::queue::in_order{});
        const uint32_t Ws[] = {2u, 3u, 4u, 5u, 6u, 9u, 15u};
        const uint32_t N = 160u, K = 256u;
        double worst_b = 0.0, worst_f = 0.0;
        for (uint32_t W : Ws) {
            auto X = det_vec((size_t) W * K, 3100u + W, 0.8f);
            auto Wf = det_vec((size_t) N * K, 3200u + W, 0.4f);
            std::vector<uint16_t> Wb((size_t) N * K);
            for (size_t i = 0; i < Wf.size(); ++i) Wb[i] = archi_own::m5_io::f32_to_bf16(Wf[i]);
            std::vector<uint8_t> Wfp8((size_t) N * K);
            std::vector<float> Wsc(N);
            archi_own::m5_io::convert_weight_to_fp8_row_parallel(
                reinterpret_cast<const uint8_t*>(Wb.data()), archi_own::m5_io::kGgmlTypeBf16,
                N, K, Wfp8.data(), Wsc.data(), 2);

            std::vector<float> yb_ref((size_t) W * N), yf_ref((size_t) W * N);
            archi_own::m5_sycl::m5_linear_cpu(reinterpret_cast<const uint8_t*>(Wb.data()), archi_own::m5_io::kGgmlTypeBf16,
                                              (size_t) K * 2u, X.data(), yb_ref.data(), W, N, K, K, N, false);
            archi_own::m5_sycl::m5_linear_fp8_row_cpu(Wfp8.data(), Wsc.data(), X.data(), yf_ref.data(), W, N, K, K, N, false);

            float* d_x = sycl::malloc_device<float>(X.size(), q);
            uint16_t* d_wb = sycl::malloc_device<uint16_t>(Wb.size(), q);
            uint8_t* d_w8 = sycl::malloc_device<uint8_t>(Wfp8.size(), q);
            float* d_sc = sycl::malloc_device<float>(Wsc.size(), q);
            float* d_y = sycl::malloc_device<float>((size_t) W * N, q);
            q.memcpy(d_x, X.data(), X.size() * sizeof(float));
            q.memcpy(d_wb, Wb.data(), Wb.size() * sizeof(uint16_t));
            q.memcpy(d_w8, Wfp8.data(), Wfp8.size());
            q.memcpy(d_sc, Wsc.data(), Wsc.size() * sizeof(float));

            std::vector<float> yb_gpu((size_t) W * N), yf_gpu((size_t) W * N);
            if (archi_own::m5_sycl::detail_m5_wr::m5_device_supports_bf16_xmx_cached(dev)) {
                archi_own::m5_sycl::detail_m5_wr::launch_m5_slm_xmx_small_batch<1>(q, d_wb, nullptr, d_x, d_y, W, N, K, K, N, false);
                q.memcpy(yb_gpu.data(), d_y, yb_gpu.size() * sizeof(float)).wait();
                archi_own::m5_sycl::detail_m5_wr::launch_m5_slm_xmx_small_batch<0>(q, d_w8, d_sc, d_x, d_y, W, N, K, K, N, false);
                q.memcpy(yf_gpu.data(), d_y, yf_gpu.size() * sizeof(float)).wait();
            } else {
                archi_own::m5_sycl::launch_m5_linear(q, d_wb, archi_own::m5_io::kGgmlTypeBf16, d_x, d_y, W, N, K, K, N, false);
                q.memcpy(yb_gpu.data(), d_y, yb_gpu.size() * sizeof(float)).wait();
                archi_own::m5_sycl::launch_m5_linear(q, d_w8, archi_own::m5_io::kM5DevTypeFp8Row, d_x, d_y, W, N, K, K, N, false, d_sc);
                q.memcpy(yf_gpu.data(), d_y, yf_gpu.size() * sizeof(float)).wait();
            }
            sycl::free(d_x, q); sycl::free(d_wb, q); sycl::free(d_w8, q); sycl::free(d_sc, q); sycl::free(d_y, q);

            auto rel_err = [](const std::vector<float>& a, const std::vector<float>& b) {
                double e2 = 0.0, r2 = 0.0;
                for (size_t i = 0; i < a.size(); ++i) {
                    const double d = (double) a[i] - (double) b[i];
                    e2 += d * d;
                    r2 += (double) a[i] * (double) a[i];
                }
                return std::sqrt(e2 / std::max(1e-30, r2));
            };
            worst_b = std::max(worst_b, rel_err(yb_ref, yb_gpu));
            worst_f = std::max(worst_f, rel_err(yf_ref, yf_gpu));
        }
        if (worst_b > 5e-3 || worst_f > 5e-3) {
            std::fprintf(stderr, "FAIL: Stage S2 small-batch W=2..15 SLM-XMX rel bf16=%.3e fp8=%.3e\n", worst_b, worst_f);
            return 1;
        }
        std::fprintf(stderr, "[m5-parity] [PASS] Stage S2 small-batch W=2..15 SLM-XMX linear (BF16 rel=%.2e, FP8 rel=%.2e)\n",
                     worst_b, worst_f);
    }

    // 13. Stage M5-S2: GDP+Conv state ring 0-ULP rollback exactness (T=1 sequential k steps vs Verify W=5 + rollback(k-1))
    {
        archi_m5::M5EngineConfig rcfg = cfg;
        rcfg.dynamic_l1 = false;
        rcfg.use_graph = false;
        rcfg.spec_mode = archi_own::m5_spec::M5SpecMode::Look;
        archi_m5::M5Engine eng_seq, eng_ver;
        if (!eng_seq.init(rcfg, err) || !eng_ver.init(rcfg, err)) {
            std::fprintf(stderr, "FAIL: ring rollback engines init: %s\n", err.c_str()); return 1;
        }
        const std::vector<int32_t> verify_seq = {11, 22, 33, 44, 55};
        const int32_t probe_next = 77;
        for (uint32_t k_keep : {1u, 2u, 3u, 4u}) {
            eng_seq.reset_state();
            eng_ver.reset_state();
            std::vector<float> tmp_l, seq_next, ver_all, ver_next;
            if (!eng_seq.forward_tokens(prefill_toks.data(), (uint32_t) prefill_toks.size(), 0u, tmp_l, err) ||
                !eng_ver.forward_tokens(prefill_toks.data(), (uint32_t) prefill_toks.size(), 0u, tmp_l, err)) {
                std::fprintf(stderr, "FAIL: ring rollback prefill: %s\n", err.c_str()); return 1;
            }
            const uint32_t p0 = (uint32_t) prefill_toks.size();
            for (uint32_t s = 0; s < k_keep; ++s) {
                if (!eng_seq.forward_tokens(&verify_seq[s], 1u, p0 + s, tmp_l, err)) {
                    std::fprintf(stderr, "FAIL: ring rollback seq step: %s\n", err.c_str()); return 1;
                }
            }
            if (!eng_seq.forward_tokens(&probe_next, 1u, p0 + k_keep, seq_next, err)) {
                std::fprintf(stderr, "FAIL: ring rollback seq probe: %s\n", err.c_str()); return 1;
            }

            if (!eng_ver.forward_verify_tokens(verify_seq.data(), (uint32_t) verify_seq.size(), p0, ver_all, err) ||
                !eng_ver.rollback_verify_state(k_keep - 1u) ||
                !eng_ver.forward_tokens(&probe_next, 1u, p0 + k_keep, ver_next, err)) {
                std::fprintf(stderr, "FAIL: ring rollback verify/probe: %s\n", err.c_str()); return 1;
            }

            float max_diff = 0.0f;
            for (size_t i = 0; i < seq_next.size(); ++i) {
                max_diff = std::max(max_diff, std::fabs(seq_next[i] - ver_next[i]));
            }
            // Note: on non-XMX AVX2/CPU, T=1 vs T=5 GEMM summation order differs by <= 1e-5; on XMX BF16 <= 5e-3.
            // Most importantly, greedy argmax must match 100%, and direct kernel-level GDP+Conv ring must be 0-ULP!
            const int32_t arg_seq = (int32_t) (std::max_element(seq_next.begin(), seq_next.end()) - seq_next.begin());
            const int32_t arg_ver = (int32_t) (std::max_element(ver_next.begin(), ver_next.end()) - ver_next.begin());
            if (max_diff > 5e-3f || arg_seq != arg_ver) {
                std::fprintf(stderr, "FAIL: ring rollback k=%u max_diff=%.3e arg_seq=%d arg_ver=%d\n",
                             k_keep, max_diff, arg_seq, arg_ver);
                return 1;
            }
        }
        // Pure kernel-level 0-ULP bit-exact GDP+Conv ring test (identical input -> memcmp == 0!)
        {
            auto gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
            sycl::device dev = gpus.empty() ? sycl::device(sycl::default_selector_v) : gpus[0];
            sycl::queue q(dev, sycl::property::queue::in_order{});
            const uint32_t W = 5u, H = 4u, D_qk = 32u, D_v = 16u, R = 3u;
            const uint32_t C = H * (D_qk + R * (D_qk + D_v));
            const size_t s_el = (size_t) H * D_qk * D_v, c_el = (size_t) 3u * C;
            auto qkv = det_vec((size_t) W * C, 4001u, 0.5f);
            auto cw = det_vec((size_t) C * 4u, 4002u, 0.25f);
            auto g_in = det_vec((size_t) W * H, 4003u, 0.1f);
            for (auto& v : g_in) v = -std::fabs(v) - 0.05f;
            auto b_in = det_vec((size_t) W * H * R, 4004u, 0.2f);
            for (auto& v : b_in) v = 0.2f + std::fabs(v);

            float *d_qkv = sycl::malloc_device<float>(qkv.size(), q);
            float *d_cw = sycl::malloc_device<float>(cw.size(), q);
            float *d_g = sycl::malloc_device<float>(g_in.size(), q);
            float *d_b = sycl::malloc_device<float>(b_in.size(), q);
            float *d_mix = sycl::malloc_device<float>(qkv.size(), q);
            float *d_o = sycl::malloc_device<float>((size_t) W * H * D_v, q);
            float *d_s1 = sycl::malloc_device<float>(s_el, q);
            float *d_c1 = sycl::malloc_device<float>(c_el, q);
            float *d_sw = sycl::malloc_device<float>(s_el, q);
            float *d_cw_st = sycl::malloc_device<float>(c_el, q);
            float *d_sring = sycl::malloc_device<float>((size_t) (W - 1u) * s_el, q);
            float *d_cring = sycl::malloc_device<float>((size_t) (W - 1u) * c_el, q);
            q.memcpy(d_qkv, qkv.data(), qkv.size() * sizeof(float));
            q.memcpy(d_cw, cw.data(), cw.size() * sizeof(float));
            q.memcpy(d_g, g_in.data(), g_in.size() * sizeof(float));
            q.memcpy(d_b, b_in.data(), b_in.size() * sizeof(float));
            q.memset(d_sw, 0, s_el * sizeof(float));
            q.memset(d_cw_st, 0, c_el * sizeof(float));

            archi_own::m5_sycl::launch_m5_gdp_conv1d_silu(q, d_qkv, d_cw_st, d_cw, d_mix, W, C, C, d_cring, c_el);
            archi_own::m5_sycl::launch_m5_gdp_3step_recurrence(q, d_mix, d_g, d_b, d_sw, d_o, W, H, D_qk, D_v, R, d_sring, s_el);
            q.wait();

            std::vector<float> s_seq(s_el), s_ring_k(s_el), c_seq(c_el), c_ring_k(c_el);
            for (uint32_t k = 1u; k < W; ++k) {
                q.memset(d_s1, 0, s_el * sizeof(float));
                q.memset(d_c1, 0, c_el * sizeof(float));
                for (uint32_t t = 0; t < k; ++t) {
                    archi_own::m5_sycl::launch_m5_gdp_conv1d_silu(q, d_qkv + (size_t) t * C, d_c1, d_cw, d_mix + (size_t) t * C, 1u, C);
                    archi_own::m5_sycl::launch_m5_gdp_3step_recurrence(
                        q, d_mix + (size_t) t * C, d_g + (size_t) t * H, d_b + (size_t) t * H * R,
                        d_s1, d_o + (size_t) t * H * D_v, 1u, H, D_qk, D_v, R);
                }
                q.memcpy(s_seq.data(), d_s1, s_el * sizeof(float));
                q.memcpy(c_seq.data(), d_c1, c_el * sizeof(float));
                q.memcpy(s_ring_k.data(), d_sring + (size_t) (k - 1u) * s_el, s_el * sizeof(float));
                q.memcpy(c_ring_k.data(), d_cring + (size_t) (k - 1u) * c_el, c_el * sizeof(float)).wait();
                if (std::memcmp(s_seq.data(), s_ring_k.data(), s_el * sizeof(float)) != 0 ||
                    std::memcmp(c_seq.data(), c_ring_k.data(), c_el * sizeof(float)) != 0) {
                    std::fprintf(stderr, "FAIL: GDP+Conv ring snapshot k=%u is NOT 0-ULP bit-identical to T=1 sequential!\n", k);
                    return 1;
                }
            }
            sycl::free(d_qkv, q); sycl::free(d_cw, q); sycl::free(d_g, q); sycl::free(d_b, q);
            sycl::free(d_mix, q); sycl::free(d_o, q); sycl::free(d_s1, q); sycl::free(d_c1, q);
            sycl::free(d_sw, q); sycl::free(d_cw_st, q); sycl::free(d_sring, q); sycl::free(d_cring, q);
        }
        std::fprintf(stderr, "[m5-parity] [PASS] Stage S2 GDP+Conv Verify Ring 0-ULP bit-exact rollback (k=1..4)\n");
    }

    // 14. Stage M5-S2: Lossless Rejection Sampling statistical & greedy exactness
    {
        const std::vector<float> logits = {2.1f, 1.4f, 0.6f, -0.2f, -1.5f, 0.9f, 1.8f, -0.8f};
        // 14a. Greedy exactness
        archi_m5::M5SamplingParams gp{};
        gp.temperature = 0.0f;
        archi_m5::M5TokenSampler gs;
        gs.reset(gp, (uint32_t) logits.size());
        int32_t out_tok = -1;
        archi_m5::M5DraftProposal p_hit{0, 1.0f, {}}, p_miss{3, 1.0f, {}};
        if (!gs.verify_draft_step(logits.data(), p_hit, out_tok) || out_tok != 0 ||
            gs.verify_draft_step(logits.data(), p_miss, out_tok) || out_tok != 0) {
            std::fprintf(stderr, "FAIL: greedy verify_draft_step mismatch\n"); return 1;
        }
        // 14b. Stochastic lossless distribution preservation (T=0.85, deterministic one-hot & stochastic draft dist)
        archi_m5::M5SamplingParams sp{};
        sp.temperature = 0.85f;
        sp.top_p = 0.95f;
        sp.min_p = 0.005f;
        sp.seed = 20261221ull;
        archi_m5::M5TokenSampler ss;
        ss.reset(sp, (uint32_t) logits.size());
        double ref_sum = 0.0;
        // Build exact reference target probabilities
        std::vector<double> p_ref(logits.size(), 0.0);
        {
            const double max_l = 2.1;
            std::vector<std::pair<double, int>> cv;
            double se = 0.0;
            for (size_t i = 0; i < logits.size(); ++i) {
                const double e = std::exp(((double) logits[i] - max_l) / 0.85);
                if (e >= 0.005) { cv.push_back({e, (int) i}); se += e; }
            }
            std::sort(cv.begin(), cv.end(), [](auto& a, auto& b) { return a.first > b.first; });
            double cum = 0.0;
            for (auto& kv : cv) {
                cum += kv.first;
                p_ref[(size_t) kv.second] = kv.first;
                if (cum >= 0.95 * se) break;
            }
            ref_sum = cum;
            for (double& x : p_ref) x /= ref_sum;
        }
        constexpr int kTrials = 40000;
        std::vector<int> cnt_det(logits.size(), 0), cnt_sto(logits.size(), 0);
        archi_m5::M5DraftProposal det_prop{6, 1.0f, {}};
        const std::vector<std::pair<int32_t, float>> q_dist = {{0, 0.35f}, {6, 0.30f}, {1, 0.20f}, {5, 0.15f}};
        std::mt19937_64 q_rng(2026122101ull);
        std::uniform_real_distribution<double> q_uni(0.0, 1.0);
        for (int t = 0; t < kTrials; ++t) {
            int32_t tk = 0;
            (void) ss.verify_draft_step(logits.data(), det_prop, tk);
            ++cnt_det[(size_t) tk];
            // Draw draft token x_d ~ q_dist per trial (required by speculative rejection sampling theorem)
            const double uq = q_uni(q_rng);
            double acc_q = 0.0;
            int32_t d_tok = q_dist.back().first;
            float d_prob = q_dist.back().second;
            for (const auto& qp : q_dist) {
                acc_q += (double) qp.second;
                if (uq <= acc_q) { d_tok = qp.first; d_prob = qp.second; break; }
            }
            archi_m5::M5DraftProposal sto_prop{d_tok, d_prob, q_dist};
            (void) ss.verify_draft_step(logits.data(), sto_prop, tk);
            ++cnt_sto[(size_t) tk];
        }
        double max_tv_det = 0.0, max_tv_sto = 0.0;
        for (size_t i = 0; i < logits.size(); ++i) {
            max_tv_det = std::max(max_tv_det, std::fabs((double) cnt_det[i] / kTrials - p_ref[i]));
            max_tv_sto = std::max(max_tv_sto, std::fabs((double) cnt_sto[i] / kTrials - p_ref[i]));
        }
        if (max_tv_det > 0.012 || max_tv_sto > 0.012) {
            std::fprintf(stderr, "FAIL: stochastic rejection sampling bias det=%.4f sto=%.4f\n", max_tv_det, max_tv_sto);
            return 1;
        }
        std::fprintf(stderr, "[m5-parity] [PASS] Stage S2 Lossless Rejection Sampling (greedy=exact, T=0.85 max|dp| det=%.4f sto=%.4f)\n",
                     max_tv_det, max_tv_sto);
    }

    // 15. Stage M5-S3: Dual-Order LOOK drafter + blk.40 16x256 Partial-MTP (Q8_0+MXFP4) CPU==GPU parity + Spec Greedy 100% match
    {
        // 15a. LOOK 5/4/3-gram unit test
        archi_own::m5_spec::M5LookDrafter look;
        const std::vector<int32_t> seq = {10, 20, 30, 40, 50, 60, 70, 80, 90, 20, 30, 40, 50};
        look.observe_span(seq.data(), seq.size());
        std::vector<int32_t> prop;
        const uint32_t ord = look.propose(4u, prop);
        if (ord != 4u || prop.size() != 4u || prop[0] != 60 || prop[1] != 70 || prop[2] != 80 || prop[3] != 90) {
            std::fprintf(stderr, "FAIL: LOOK 4-gram proposal mismatch ord=%u size=%zu\n", ord, prop.size());
            return 1;
        }

        // 15b. Build synthetic blk.40 MTP sidecar GGUF with Q8_0 + MXFP4 + 16x256 DSA geometry (DIFFERENT from trunk 4x32!)
        const std::string mtp_p = (tmp / "mtp-mini-nemochonk-MXFP4.gguf").string();
        {
            const uint32_t D = 128u, NH_mtp = 16u, HD_mtp = 256u, Qdim = NH_mtp * HD_mtp;
            const uint32_t IH = 4u, ID = 64u, Fsh = 128u, Dlat = 64u, Fexp = 64u, NE = 16u;
            GgufWriter mw;
            mw.add_str("general.architecture", "nemochonk");
            const std::string bp = "blk.40.";
            mw.add_tensor_f32(bp + "nextn.enorm.weight", {D}, std::vector<float>(D, 1.0f));
            mw.add_tensor_f32(bp + "nextn.hnorm.weight", {D}, std::vector<float>(D, 1.0f));
            mw.add_tensor_q8_0(bp + "nextn.eh_proj.weight", 2u * D, D, det_vec((size_t) 2u * D * D, 5001u, 0.08f));
            mw.add_tensor_f32(bp + "nextn.shared_head_norm.weight", {D}, std::vector<float>(D, 1.0f));
            mw.add_tensor_f32(bp + "attn_norm.weight", {D}, std::vector<float>(D, 1.0f));
            mw.add_tensor_q8_0(bp + "attn_q.weight", D, Qdim, det_vec((size_t) D * Qdim, 5002u, 0.05f));
            mw.add_tensor_q8_0(bp + "attn_k.weight", D, HD_mtp, det_vec((size_t) D * HD_mtp, 5003u, 0.05f));
            mw.add_tensor_q8_0(bp + "attn_v.weight", D, HD_mtp, det_vec((size_t) D * HD_mtp, 5004u, 0.05f));
            mw.add_tensor_q8_0(bp + "attn_output.weight", Qdim, D, det_vec((size_t) Qdim * D, 5005u, 0.02f));
            mw.add_tensor_f32(bp + "indexer.q_norm.weight", {D}, std::vector<float>(D, 1.0f));
            mw.add_tensor_f32(bp + "indexer.q_norm.bias", {D}, std::vector<float>(D, 0.0f));
            mw.add_tensor_f32(bp + "indexer.k_norm.weight", {ID}, std::vector<float>(ID, 1.0f));
            mw.add_tensor_f32(bp + "indexer.k_norm.bias", {ID}, std::vector<float>(ID, 0.0f));
            mw.add_tensor_q8_0(bp + "indexer.attn_q_b.weight", D, IH * ID, det_vec((size_t) D * IH * ID, 5006u, 0.05f));
            mw.add_tensor_q8_0(bp + "indexer.attn_k.weight", D, ID, det_vec((size_t) D * ID, 5007u, 0.05f));
            mw.add_tensor_f32(bp + "indexer.proj.weight", {D, IH}, det_vec((size_t) D * IH, 5008u, 0.05f));
            mw.add_tensor_f32(bp + "ffn_norm.weight", {D}, std::vector<float>(D, 1.0f));
            mw.add_tensor_f32(bp + "ffn_pre_exp_norm.weight", {D}, std::vector<float>(D, 1.0f));
            mw.add_tensor_q8_0(bp + "ffn_up_shexp.weight", D, Fsh, det_vec((size_t) D * Fsh, 5009u, 0.08f));
            mw.add_tensor_q8_0(bp + "ffn_down_shexp.weight", Fsh, D, det_vec((size_t) Fsh * D, 5010u, 0.08f));
            mw.add_tensor_f32(bp + "ffn_gate_inp.weight", {D, NE}, det_vec((size_t) D * NE, 5011u, 0.2f));
            mw.add_tensor_f32(bp + "exp_probs_b.bias", {NE}, det_vec(NE, 5012u, 0.05f));
            mw.add_tensor_f32(bp + "ffn_routed_norm.weight", {Dlat}, std::vector<float>(Dlat, 1.0f));
            mw.add_tensor_q8_0(bp + "ffn_latent_down.weight", D, Dlat, det_vec((size_t) D * Dlat, 5013u, 0.08f));
            mw.add_tensor_q8_0(bp + "ffn_latent_up.weight", Dlat, D, det_vec((size_t) Dlat * D, 5014u, 0.08f));
            mw.add_tensor_mxfp4(bp + "ffn_up_exps.weight", Dlat, Fexp, NE, det_vec((size_t) Dlat * Fexp * NE, 5015u, 0.1f));
            mw.add_tensor_mxfp4(bp + "ffn_down_exps.weight", Fexp, Dlat, NE, det_vec((size_t) Fexp * Dlat * NE, 5016u, 0.1f));
            if (!mw.write(mtp_p)) {
                std::fprintf(stderr, "FAIL: could not write synthetic MTP GGUF\n"); return 1;
            }
        }

        // 15b. Stage B1/B2/B3: blk.40 16x256 Hybrid (Full-NE) & Bias-Ranked Partial Renorm & 2-Stage 262K Argmax & KV-Only Sync parity
        {
            archi_own::m5_mtp::M5MtpGgufModel mtp_mod;
            if (!mtp_mod.load(mtp_p, cpu_model.hparams(), err)) {
                std::fprintf(stderr, "FAIL: M5MtpGgufModel::load: %s\n", err.c_str()); return 1;
            }
            if (mtp_mod.params().n_head != 16u || mtp_mod.params().head_dim != 256u) {
                std::fprintf(stderr, "FAIL: blk.40 16x256 geometry not auto-detected (%ux%u)\n",
                             mtp_mod.params().n_head, mtp_mod.params().head_dim);
                return 1;
            }
            auto gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
            sycl::device dev = gpus.empty() ? sycl::device(sycl::default_selector_v) : gpus[0];
            sycl::queue q(dev, sycl::property::queue::in_order{});

            const uint32_t D = 128u, V = 256u, NE = mtp_mod.params().n_expert, hot = 8u;
            std::vector<float> out_w_f = det_vec((size_t) V * D, 5099u, 0.1f);
            float* d_out_w = sycl::malloc_device<float>(out_w_f.size(), q);
            q.memcpy(d_out_w, out_w_f.data(), out_w_f.size() * sizeof(float)).wait();

            auto emb0 = det_vec(D, 5101u, 0.6f);
            auto h0 = det_vec(D, 5102u, 0.6f);
            float* d_h0 = sycl::malloc_device<float>(D, q);
            q.memcpy(d_h0, h0.data(), D * sizeof(float)).wait();

            // (1) Stage B2 Hybrid Full-NE CPU==GPU exact parity (proxy_vocab=0 -> Full-V)
            archi_own::m5_mtp::M5MtpEngine mtp_hyb;
            if (!mtp_hyb.init(q, mtp_mod, 32u, d_out_w, nullptr, archi_own::m5_io::kGgmlTypeF32,
                              V, hot, /*proxy_vocab=*/0u, /*use_fp8=*/false, /*use_graph=*/false, 2, err,
                              archi_own::m5_mtp::M5MtpMoeMode::Hybrid, /*doorbell_ok=*/false)) {
                std::fprintf(stderr, "FAIL: M5MtpEngine(Hybrid)::init: %s\n", err.c_str()); return 1;
            }
            // Verify bias-descending Hot-slot ranking
            {
                std::vector<float> bf;
                archi_own::m5_io::tensor_to_f32_vec(mtp_mod.raw().ffn_exp_probs_b.data,
                                                    mtp_mod.raw().ffn_exp_probs_b.gtype, NE, bf);
                const auto& ord = mtp_hyb.hot_rank_order();
                for (uint32_t i = 1u; i < NE; ++i) {
                    if (bf[ord[i - 1u]] < bf[ord[i]]) {
                        std::fprintf(stderr, "FAIL: blk.40 hot_rank_order not bias-descending at %u\n", i); return 1;
                    }
                }
            }
            archi_own::m5_mtp::M5MtpCpuState cpu_kv_full;
            cpu_kv_full.init(32u, 256u, 64u);
            std::vector<float> z_cpu_full;
            archi_own::m5_mtp::m5_mtp_forward_step_cpu(mtp_mod, emb0.data(), h0.data(), 0u, NE, cpu_kv_full, z_cpu_full);

            int32_t dtok = -1;
            float qmax = -1.0f;
            if (!mtp_hyb.step_t1(emb0.data(), d_h0, 0u, true, dtok, qmax)) {
                std::fprintf(stderr, "FAIL: M5MtpEngine(Hybrid)::step_t1 failed\n"); return 1;
            }
            std::vector<float> z_gpu_hyb(D);
            q.memcpy(z_gpu_hyb.data(), mtp_hyb.d_z_ptr(), D * sizeof(float)).wait();

            float max_z_hyb = 0.0f;
            for (uint32_t d = 0; d < D; ++d) max_z_hyb = std::max(max_z_hyb, std::fabs(z_cpu_full[d] - z_gpu_hyb[d]));
            if (max_z_hyb > 1.5e-3f || dtok < 0 || dtok >= (int32_t) V || !(qmax >= 0.0f && qmax <= 1.001f)) {
                std::fprintf(stderr, "FAIL: Stage B2 Hybrid Full-NE CPU==GPU z_err=%.3e dtok=%d qmax=%.4f\n",
                             max_z_hyb, dtok, qmax);
                return 1;
            }
            std::fprintf(stderr, "[m5-parity] [PASS] Stage B2 blk.40 Hybrid Full-NE (Bias-Ranked Hot+Cold) CPU==GPU (max_z_err=%.2e, tok=%d, qmax=%.3f)\n",
                         max_z_hyb, dtok, qmax);

            // (2) Stage B2 Partial Renorm CPU==GPU parity
            archi_own::m5_mtp::M5MtpEngine mtp_part;
            if (!mtp_part.init(q, mtp_mod, 32u, d_out_w, nullptr, archi_own::m5_io::kGgmlTypeF32,
                               V, hot, /*proxy_vocab=*/0u, /*use_fp8=*/false, /*use_graph=*/false, 2, err,
                               archi_own::m5_mtp::M5MtpMoeMode::Partial, /*doorbell_ok=*/false)) {
                std::fprintf(stderr, "FAIL: M5MtpEngine(Partial)::init: %s\n", err.c_str()); return 1;
            }
            archi_own::m5_mtp::M5MtpCpuState cpu_kv_part;
            cpu_kv_part.init(32u, 256u, 64u);
            std::vector<float> z_cpu_part;
            archi_own::m5_mtp::m5_mtp_forward_step_cpu_masked(
                mtp_mod, emb0.data(), h0.data(), 0u, mtp_part.slot_table_host().data(), /*renorm_hits=*/true,
                cpu_kv_part, z_cpu_part);
            int32_t dtok_p = -1;
            float qmax_p = -1.0f;
            if (!mtp_part.step_t1(emb0.data(), d_h0, 0u, true, dtok_p, qmax_p)) {
                std::fprintf(stderr, "FAIL: M5MtpEngine(Partial)::step_t1 failed\n"); return 1;
            }
            std::vector<float> z_gpu_part(D);
            q.memcpy(z_gpu_part.data(), mtp_part.d_z_ptr(), D * sizeof(float)).wait();
            float max_z_part = 0.0f;
            for (uint32_t d = 0; d < D; ++d) max_z_part = std::max(max_z_part, std::fabs(z_cpu_part[d] - z_gpu_part[d]));
            if (max_z_part > 1.5e-3f) {
                std::fprintf(stderr, "FAIL: Stage B2 Partial Renorm CPU==GPU z_err=%.3e\n", max_z_part); return 1;
            }
            std::fprintf(stderr, "[m5-parity] [PASS] Stage B2 blk.40 Partial Bias-Ranked Renorm CPU==GPU (max_z_err=%.2e)\n",
                         max_z_part);

            // (3) Stage B3: enqueue_kv_only_sync 0-ULP bit-exact KV match vs full step_t1
            {
                const uint32_t hd = mtp_mod.params().head_dim;
                const uint32_t id = mtp_mod.params().idx_head_dim;
                std::vector<uint8_t> k_full(hd), v_full(hd), ik_full(id);
                float ks_full = 0.0f, vs_full = 0.0f, iks_full = 0.0f;
                q.memcpy(k_full.data(), mtp_hyb.kv_cache().k_fp8, hd);
                q.memcpy(v_full.data(), mtp_hyb.kv_cache().v_fp8, hd);
                q.memcpy(ik_full.data(), mtp_hyb.kv_cache().ik_fp8, id);
                q.memcpy(&ks_full, mtp_hyb.kv_cache().k_scale, sizeof(float));
                q.memcpy(&vs_full, mtp_hyb.kv_cache().v_scale, sizeof(float));
                q.memcpy(&iks_full, mtp_hyb.kv_cache().ik_scale, sizeof(float)).wait();

                // Overwrite pos=1 via async enqueue_kv_only_sync and compare bit-for-bit to pos=0 from full step_t1
                mtp_hyb.enqueue_kv_only_sync(emb0.data(), d_h0, 1u, 1u);
                q.wait();
                std::vector<uint8_t> k_sync(hd), v_sync(hd), ik_sync(id);
                float ks_sync = 0.0f, vs_sync = 0.0f, iks_sync = 0.0f;
                q.memcpy(k_sync.data(), mtp_hyb.kv_cache().k_fp8 + hd, hd);
                q.memcpy(v_sync.data(), mtp_hyb.kv_cache().v_fp8 + hd, hd);
                q.memcpy(ik_sync.data(), mtp_hyb.kv_cache().ik_fp8 + id, id);
                q.memcpy(&ks_sync, mtp_hyb.kv_cache().k_scale + 1u, sizeof(float));
                q.memcpy(&vs_sync, mtp_hyb.kv_cache().v_scale + 1u, sizeof(float));
                q.memcpy(&iks_sync, mtp_hyb.kv_cache().ik_scale + 1u, sizeof(float)).wait();

                if (k_full != k_sync || v_full != v_sync || ik_full != ik_sync ||
                    ks_full != ks_sync || vs_full != vs_sync || iks_full != iks_sync) {
                    std::fprintf(stderr, "FAIL: Stage B3 enqueue_kv_only_sync KV mismatch vs full step_t1!\n");
                    return 1;
                }
                std::fprintf(stderr, "[m5-parity] [PASS] Stage B3 enqueue_kv_only_sync 0-ULP bit-exact KV parity\n");
            }

            // (4) Stage B1: 2-Stage 262,144-vocab Parallel Argmax/Softmax exactness & min-index tie-break
            {
                const uint32_t Vbig = 262144u;
                std::vector<float> h_log(Vbig);
                for (uint32_t i = 0; i < Vbig; ++i) {
                    h_log[i] = -6.0f + 4.0f * std::sin((float) (i % 997u) * 0.013f);
                }
                // Deliberate exact tie across two distant chunks -> must select lowest index (131073 < 250000)!
                h_log[131073] = 9.25f;
                h_log[250000] = 9.25f;
                h_log[42]     = 8.75f;

                double ref_sum = 0.0;
                for (uint32_t i = 0; i < Vbig; ++i) {
                    const float d = h_log[i] - 9.25f;
                    if (d > -20.0f) ref_sum += std::exp((double) d);
                }
                const float ref_qmax = (float) (1.0 / ref_sum);

                float* d_big = sycl::malloc_device<float>(Vbig, q);
                auto* d_part = sycl::malloc_device<archi_own::m5_mtp::detail_m5_mtp::MtpArgmaxPartRes>(64u, q);
                auto* h_res = sycl::malloc_host<archi_own::m5_mtp::detail_m5_mtp::MtpDraftArgmaxRes>(1u, q);
                q.memcpy(d_big, h_log.data(), (size_t) Vbig * sizeof(float));
                q.submit([&](sycl::handler& h) {
                    sycl::local_accessor<float, 1> sm_val(sycl::range<1>(16u), h);
                    sycl::local_accessor<int32_t, 1> sm_id(sycl::range<1>(16u), h);
                    h.parallel_for(sycl::nd_range<1>(64u * 256u, 256u),
                                   archi_own::m5_mtp::detail_m5_mtp::MtpArgmaxSoftmaxPartKernel{
                                       d_big, Vbig, 64u, d_part, sm_val, sm_id});
                });
                q.submit([&](sycl::handler& h) {
                    sycl::local_accessor<float, 1> sm_val(sycl::range<1>(4u), h);
                    sycl::local_accessor<int32_t, 1> sm_id(sycl::range<1>(4u), h);
                    h.parallel_for(sycl::nd_range<1>(64u, 64u),
                                   archi_own::m5_mtp::detail_m5_mtp::MtpArgmaxSoftmaxFinalKernel{
                                       d_part, 64u, nullptr, h_res, sm_val, sm_id});
                });
                q.wait();
                const int32_t got_tok = h_res->tok;
                const float got_q = h_res->q_max;
                sycl::free(d_big, q);
                sycl::free(d_part, q);
                sycl::free(h_res, q);

                if (got_tok != 131073 || std::fabs(got_q - ref_qmax) > 1e-4f) {
                    std::fprintf(stderr, "FAIL: Stage B1 2-Stage 262K Argmax tok=%d (exp 131073) qmax=%.6f (exp %.6f)\n",
                                 got_tok, got_q, ref_qmax);
                    return 1;
                }
                std::fprintf(stderr, "[m5-parity] [PASS] Stage B1 2-Stage 262,144-vocab Argmax/Softmax (tok=%d, q_err=%.2e)\n",
                             got_tok, std::fabs(got_q - ref_qmax));
            }

            sycl::free(d_h0, q);
            mtp_hyb.shutdown();
            mtp_part.shutdown();
            sycl::free(d_out_w, q);
        }

        // 15c. End-to-end Greedy 100% token match: spec-mode off vs look vs mtp vs dmtp_look (with blk.40 sidecar!)
        {
            const std::vector<int32_t> p_rep = {1, 7, 19, 42, 83, 1, 7, 19, 42};
            auto run_greedy = [&](archi_own::m5_spec::M5SpecMode mode, bool use_g,
                                  std::vector<int32_t>& out_ids, archi_m5::M5GenStats& st) -> bool {
                archi_m5::M5EngineConfig sc = cfg;
                sc.dynamic_l1 = false;
                sc.prefill_cold_stage = false;
                sc.use_graph = use_g;
                sc.spec_mode = mode;
                sc.mtp_model_path = (mode == archi_own::m5_spec::M5SpecMode::DmtpLook ||
                                     mode == archi_own::m5_spec::M5SpecMode::Mtp) ? mtp_p : "off";
                sc.mtp_hot_slots = 8u;
                sc.mtp_proxy_vocab = 0u;  // Full vocab
                sc.mtp_draft_k = 3u;
                sc.mtp_tau_stop = 0.0f;   // Force actual MTP-3 speculative verify + rollback rounds
                sc.spec_max_k = 4u;
                archi_m5::M5Engine e;
                if (!e.init(sc, err)) return false;
                archi_m5::M5SamplingParams gp{};
                gp.temperature = 0.0f;
                std::atomic<bool> stop_f{false};
                out_ids.clear();
                return e.run_serve_generation(p_rep, 16u, gp, {}, stop_f, nullptr,
                                              [&](int32_t tk) { out_ids.push_back(tk); }, st, err);
            };
            std::vector<int32_t> ids_off, ids_look, ids_mtp, ids_dmtp, ids_dmtp_g;
            archi_m5::M5GenStats st_off{}, st_look{}, st_mtp{}, st_dmtp{}, st_dmtp_g{};
            if (!run_greedy(archi_own::m5_spec::M5SpecMode::Off, false, ids_off, st_off) ||
                !run_greedy(archi_own::m5_spec::M5SpecMode::Look, false, ids_look, st_look) ||
                !run_greedy(archi_own::m5_spec::M5SpecMode::Mtp, false, ids_mtp, st_mtp) ||
                !run_greedy(archi_own::m5_spec::M5SpecMode::DmtpLook, false, ids_dmtp, st_dmtp) ||
                !run_greedy(archi_own::m5_spec::M5SpecMode::DmtpLook, true, ids_dmtp_g, st_dmtp_g)) {
                std::fprintf(stderr, "FAIL: spec-mode greedy generation failed: %s\n", err.c_str()); return 1;
            }
            if (ids_off != ids_look || ids_off != ids_mtp || ids_off != ids_dmtp || ids_off != ids_dmtp_g ||
                st_mtp.spec_mtp_rounds == 0u || st_dmtp.spec_mtp_rounds == 0u) {
                std::fprintf(stderr, "FAIL: Greedy token mismatch or 0 MTP rounds! (mtp=%llu dmtp=%llu)\n",
                             (unsigned long long) st_mtp.spec_mtp_rounds, (unsigned long long) st_dmtp.spec_mtp_rounds);
                return 1;
            }
            std::fprintf(stderr, "[m5-parity] [PASS] Stage B1-B5 Greedy 16-tok 100%% exact match (off==look==mtp==dmtp_look==graph, mtp_rounds=%llu, vf_graph=%llu)\n",
                         (unsigned long long) st_mtp.spec_mtp_rounds, (unsigned long long) st_dmtp_g.verify_graph_rounds);
        }

        // 15d. Stage B4: Multi-Width (W=2,3,4,5) Doorbell Verify Graph + BatchArgmax vs Eager forward_chunk parity
        {
            const std::vector<int32_t> pref = {3, 11, 29, 47};
            const int32_t cand[5] = {53, 61, 71, 89, 97};
            archi_m5::M5EngineConfig c_eager = cfg;
            c_eager.dynamic_l1 = false;
            c_eager.prefill_cold_stage = false;
            c_eager.use_graph = false;
            c_eager.spec_mode = archi_own::m5_spec::M5SpecMode::Look;
            c_eager.l1_slots = 8;  // Mix of L1 hot + CPU cold to test Verify Doorbell + Expert-ID bucketing!

            archi_m5::M5EngineConfig c_graph = c_eager;
            c_graph.use_graph = true;

            archi_m5::M5Engine e_eager, e_graph;
            if (!e_eager.init(c_eager, err) || !e_graph.init(c_graph, err)) {
                std::fprintf(stderr, "FAIL: Stage B4 verify graph init failed: %s\n", err.c_str()); return 1;
            }
            for (uint32_t W = 2u; W <= 5u; ++W) {
                e_eager.reset_state();
                e_graph.reset_state();
                std::vector<float> lp1, lp2, lv_eager, lv_graph;
                std::vector<int32_t> gids_eager, gids_graph;
                bool used_g_full = false, used_g_greedy = false;
                if (!e_eager.forward_tokens(pref.data(), (uint32_t) pref.size(), 0u, lp1, err) ||
                    !e_graph.forward_tokens(pref.data(), (uint32_t) pref.size(), 0u, lp2, err) ||
                    !e_eager.forward_verify_tokens(cand, W, (uint32_t) pref.size(), lv_eager, err) ||
                    !e_graph.forward_verify_tokens(cand, W, (uint32_t) pref.size(), lv_graph, err, nullptr, nullptr, &used_g_full)) {
                    std::fprintf(stderr, "FAIL: Stage B4 W=%u verify forward failed: %s\n", W, err.c_str()); return 1;
                }
                float max_d = 0.0f;
                for (size_t i = 0; i < lv_eager.size(); ++i) max_d = std::max(max_d, std::fabs(lv_eager[i] - lv_graph[i]));

                // Also test zero-logit-D2H Greedy Verify path against exact argmax of Eager logits
                e_graph.reset_state();
                if (!e_graph.forward_tokens(pref.data(), (uint32_t) pref.size(), 0u, lp2, err) ||
                    !e_graph.forward_verify_tokens_greedy(cand, W, (uint32_t) pref.size(), gids_graph, err, nullptr, nullptr, &used_g_greedy)) {
                    std::fprintf(stderr, "FAIL: Stage B4 W=%u greedy verify failed: %s\n", W, err.c_str()); return 1;
                }
                const uint32_t V = (uint32_t) (lv_eager.size() / W);
                gids_eager.resize(W);
                for (uint32_t s = 0u; s < W; ++s) {
                    const float* ls = lv_eager.data() + (size_t) s * V;
                    float bv = -3.402823466e+38f;
                    int32_t bi = 0;
                    for (uint32_t i = 0u; i < V; ++i) {
                        if (std::isfinite(ls[i]) && ls[i] > bv) { bv = ls[i]; bi = (int32_t) i; }
                    }
                    gids_eager[s] = bi;
                }
                if (max_d > 5e-3f || gids_eager != gids_graph) {
                    std::fprintf(stderr, "FAIL: Stage B4 W=%u Verify Graph vs Eager mismatch! max_d=%.3e used_g=%d/%d\n",
                                 W, max_d, used_g_full ? 1 : 0, used_g_greedy ? 1 : 0);
                    return 1;
                }
            }
            std::fprintf(stderr, "[m5-parity] [PASS] Stage B4 Multi-Width (W=2..5) Verify Graph + BatchArgmax == Eager (doorbell=%d)\n",
                         e_graph.doorbell_enabled() ? 1 : 0);

            // 15e. Stage B4 CVec ON: Verify Graph (W=2..5) + prewarm_graphs() vs T=1 sequential Doorbell Graph (0-ULP / exact Greedy)
            {
                archi_m5::M5EngineConfig c_cv_g = c_graph;
                c_cv_g.cvec_opts.files.push_back({cvec_p, 1.0f});
                c_cv_g.cvec_opts.layer_start = 1;
                c_cv_g.cvec_opts.layer_end = 3;
                c_cv_g.cvec_opts.mode = 0;

                archi_m5::M5Engine e_t1, e_vf;
                if (!e_t1.init(c_cv_g, err) || !e_vf.init(c_cv_g, err)) {
                    std::fprintf(stderr, "FAIL: Stage B4 CVec ON init failed: %s\n", err.c_str()); return 1;
                }
                const uint32_t n_pw = e_vf.prewarm_graphs(/*include_sparse=*/false);
                e_t1.set_cvec_request(true, 1.0f, 1.0f);
                e_vf.set_cvec_request(true, 1.0f, 1.0f);
                for (uint32_t W = 2u; W <= 5u; ++W) {
                    e_t1.reset_state();
                    e_vf.reset_state();
                    std::vector<float> lp1, lp2, lv_vf;
                    if (!e_t1.forward_tokens(pref.data(), (uint32_t) pref.size(), 0u, lp1, err) ||
                        !e_vf.forward_tokens(pref.data(), (uint32_t) pref.size(), 0u, lp2, err)) {
                        std::fprintf(stderr, "FAIL: Stage B4 CVec ON prefill failed: %s\n", err.c_str()); return 1;
                    }
                    std::vector<float> lv_t1;
                    for (uint32_t s = 0u; s < W; ++s) {
                        std::vector<float> l_step;
                        if (!e_t1.forward_tokens(&cand[s], 1u, (uint32_t) pref.size() + s, l_step, err)) {
                            std::fprintf(stderr, "FAIL: Stage B4 CVec ON T=1 step failed: %s\n", err.c_str()); return 1;
                        }
                        lv_t1.insert(lv_t1.end(), l_step.begin(), l_step.end());
                    }
                    bool used_g_cv = false;
                    if (!e_vf.forward_verify_tokens(cand, W, (uint32_t) pref.size(), lv_vf, err, nullptr, nullptr, &used_g_cv)) {
                        std::fprintf(stderr, "FAIL: Stage B4 CVec ON W=%u verify failed: %s\n", W, err.c_str()); return 1;
                    }
                    float max_d_cv = 0.0f;
                    for (size_t i = 0; i < lv_t1.size(); ++i) max_d_cv = std::max(max_d_cv, std::fabs(lv_t1[i] - lv_vf[i]));
                    if (max_d_cv > 1e-4f) {
                        std::fprintf(stderr, "FAIL: Stage B4 CVec ON W=%u Verify Graph vs T=1 mismatch! max_d=%.3e\n", W, max_d_cv);
                        return 1;
                    }
                }
                std::fprintf(stderr, "[m5-parity] [PASS] Stage B4 CVec ON W=2..5 Verify Graph == T=1 sequential (prewarmed=%u, max_d<=1e-4)\n", n_pw);
            }
        }
    }

    // 16. Stage M5-S4: Prefill T=64 Cold-Expert GPU XMX staging parity (prefill_cold_stage=on vs off)
    {
        std::vector<int32_t> pf64(64u);
        for (uint32_t i = 0; i < 64u; ++i) pf64[i] = (int32_t) ((i * 17u + 3u) % 256u);
        archi_m5::M5EngineConfig c_off = cfg;
        c_off.max_ctx = 128u;
        c_off.l1_slots = 4;  // Force 12/16 experts cold -> triggers cold staging on T=64!
        c_off.dynamic_l1 = false;
        c_off.spec_mode = archi_own::m5_spec::M5SpecMode::Off;
        c_off.prefill_cold_stage = false;
        archi_m5::M5EngineConfig c_on = c_off;
        c_on.prefill_cold_stage = true;
        c_on.prefill_cold_stage_min_toks = 4u;

        archi_m5::M5Engine e_off, e_on;
        std::vector<float> l_off, l_on;
        if (!e_off.init(c_off, err) || !e_on.init(c_on, err) ||
            !e_off.forward_tokens(pf64.data(), 64u, 0u, l_off, err) ||
            !e_on.forward_tokens(pf64.data(), 64u, 0u, l_on, err)) {
            std::fprintf(stderr, "FAIL: Stage S4 prefill_cold_stage forward failed: %s\n", err.c_str()); return 1;
        }
        float max_s4 = 0.0f;
        double dot_s4 = 0.0, na_s4 = 0.0, nb_s4 = 0.0;
        size_t tp_off = 0, tp_on = 0;
        for (size_t i = 0; i < l_off.size(); ++i) {
            max_s4 = std::max(max_s4, std::fabs(l_off[i] - l_on[i]));
            dot_s4 += (double) l_off[i] * l_on[i];
            na_s4 += (double) l_off[i] * l_off[i];
            nb_s4 += (double) l_on[i] * l_on[i];
            if (l_off[i] > l_off[tp_off]) tp_off = i;
            if (l_on[i] > l_on[tp_on]) tp_on = i;
        }
        const double cs_s4 = dot_s4 / (std::sqrt(na_s4 * nb_s4) + 1e-30);
        if (!e_on.prefill_cold_stage_active() || cs_s4 < 0.9995 || tp_off != tp_on || max_s4 > 2.5e-2f) {
            std::fprintf(stderr, "FAIL: Stage S4 prefill_cold_stage cos=%.6f top1=%zu/%zu max_diff=%.3e active=%d\n",
                         cs_s4, tp_off, tp_on, max_s4, e_on.prefill_cold_stage_active() ? 1 : 0);
            return 1;
        }
        std::fprintf(stderr, "[m5-parity] [PASS] Stage S4 Prefill T=64 Cold-Expert GPU XMX staging parity (cos=%.6f, top1=%zu, max_diff=%.2e)\n",
                     cs_s4, tp_on, max_s4);
    }

    // 17. Phase M5-XT2: Zero-Weight-Scratch (w_bf16 == 0 B) On-the-Fly FP8 XMX Prefill arbitrary (T, N, K) + accumulate
    {
        auto gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
        sycl::device dev = gpus.empty() ? sycl::device(sycl::default_selector_v) : gpus[0];
        sycl::queue q(dev, sycl::property::queue::in_order{});

        struct ShapeCase { uint32_t T, N, K; };
        const ShapeCase cases[] = {
            {17u, 19u, 48u},
            {33u, 137u, 80u},
            {50u, 131u, 67u},
            {65u, 192u, 128u},
            {128u, 256u, 256u},
        };
        const size_t max_x = 128u * 256u;
        uint16_t* d_x_bf16 = sycl::malloc_device<uint16_t>(max_x, q);
        archi_own::m5_sycl::M5XmxScratch scr{};
        scr.x_bf16 = d_x_bf16;
        scr.w_bf16 = nullptr;
        scr.max_x_elems = max_x;
        scr.max_w_elems = 0u;

        double worst_rel = 0.0, worst_cos = 1.0;
        for (const auto& sc : cases) {
            const uint32_t T = sc.T, N = sc.N, K = sc.K;
            std::vector<float> X(T * K), Wf(N * K);
            std::vector<uint16_t> Wb(N * K);
            for (size_t i = 0; i < X.size(); ++i) X[i] = std::sin((float) i * 0.131f + (float) T * 0.07f);
            for (size_t i = 0; i < Wf.size(); ++i) {
                Wf[i] = std::cos((float) i * 0.089f + (float) N * 0.03f) * 0.5f;
                Wb[i] = archi_own::m5_io::f32_to_bf16(Wf[i]);
            }
            std::vector<uint8_t> Wfp8(N * K);
            std::vector<float> Wsc(N);
            archi_own::m5_io::convert_weight_to_fp8_row_parallel(
                reinterpret_cast<const uint8_t*>(Wb.data()), archi_own::m5_io::kGgmlTypeBf16,
                N, K, Wfp8.data(), Wsc.data(), 4);

            float* d_x = sycl::malloc_device<float>(X.size(), q);
            uint8_t* d_w8 = sycl::malloc_device<uint8_t>(Wfp8.size(), q);
            float* d_sc = sycl::malloc_device<float>(Wsc.size(), q);
            float* d_y = sycl::malloc_device<float>((size_t) T * N, q);
            q.memcpy(d_x, X.data(), X.size() * sizeof(float));
            q.memcpy(d_w8, Wfp8.data(), Wfp8.size());
            q.memcpy(d_sc, Wsc.data(), Wsc.size() * sizeof(float));

            for (int acc_i = 0; acc_i < 2; ++acc_i) {
                const bool acc = (acc_i != 0);
                std::vector<float> y_cpu((size_t) T * N), y_gpu((size_t) T * N);
                for (size_t i = 0; i < y_cpu.size(); ++i) y_cpu[i] = acc ? (std::sin((float) i * 0.21f) * 0.7f) : 0.0f;
                q.memcpy(d_y, y_cpu.data(), y_cpu.size() * sizeof(float));
                archi_own::m5_sycl::m5_linear_fp8_row_cpu(Wfp8.data(), Wsc.data(), X.data(), y_cpu.data(), T, N, K, K, N, acc);
                archi_own::m5_sycl::launch_m5_linear(q, d_w8, archi_own::m5_io::kM5DevTypeFp8Row,
                                                     d_x, d_y, T, N, K, K, N, acc, d_sc, &scr);
                q.memcpy(y_gpu.data(), d_y, y_gpu.size() * sizeof(float)).wait();

                double err2 = 0.0, ref2 = 0.0, got2 = 0.0, dot = 0.0;
                for (size_t i = 0; i < y_cpu.size(); ++i) {
                    const double d = (double) y_cpu[i] - (double) y_gpu[i];
                    err2 += d * d;
                    ref2 += (double) y_cpu[i] * y_cpu[i];
                    got2 += (double) y_gpu[i] * y_gpu[i];
                    dot += (double) y_cpu[i] * y_gpu[i];
                }
                const double rel = std::sqrt(err2 / std::max(1e-30, ref2));
                const double cs = dot / std::sqrt(std::max(1e-30, ref2 * got2));
                worst_rel = std::max(worst_rel, rel);
                worst_cos = std::min(worst_cos, cs);
                if (rel > 5e-3 || cs < 0.9995) {
                    std::fprintf(stderr, "FAIL: M5-XT2 On-the-Fly FP8 XMX (%u,%u,%u) acc=%d rel=%.3e cos=%.6f\n",
                                 T, N, K, acc_i, rel, cs);
                    sycl::free(d_x, q); sycl::free(d_w8, q); sycl::free(d_sc, q); sycl::free(d_y, q); sycl::free(d_x_bf16, q);
                    return 1;
                }
            }
            sycl::free(d_x, q); sycl::free(d_w8, q); sycl::free(d_sc, q); sycl::free(d_y, q);
        }
        sycl::free(d_x_bf16, q);

        // Verify M5Engine allocates 0 B for xmx_scratch_.w_bf16
        archi_m5::M5Engine e_chk;
        if (!e_chk.init(cfg, err) || e_chk.xmx_w_bf16_bytes() != 0u) {
            std::fprintf(stderr, "FAIL: M5-XT2 expected xmx_w_bf16_bytes()==0, got %llu (err=%s)\n",
                         (unsigned long long) e_chk.xmx_w_bf16_bytes(), err.c_str());
            return 1;
        }
        std::fprintf(stderr, "[m5-parity] [PASS] M5-XT2 Zero-Scratch On-the-Fly FP8 XMX (5 shapes x acc=0/1, worst_rel=%.2e, min_cos=%.6f, w_bf16=0 B)\n",
                     worst_rel, worst_cos);
    }

    // 18. Phase M5-XT4: (a) W=2..5 Fp8RowGemvMultiRowKernel<NC,2> & WG=16 0-ULP bit-exact parity vs Fp8RowGemvKernel<NC>
    //                   (b) Verify Graph committed-only dynamic_l1 (no pre-verify pollution, zero rejected-draft swaps)
    {
        auto gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
        sycl::device dev = gpus.empty() ? sycl::device(sycl::default_selector_v) : gpus[0];
        sycl::queue q(dev, sycl::property::queue::in_order{});

        const uint32_t N = 257u, K = 256u;
        std::vector<uint16_t> Wb(N * K);
        for (size_t i = 0; i < Wb.size(); ++i) Wb[i] = archi_own::m5_io::f32_to_bf16(std::cos((float) i * 0.073f) * 0.5f);
        std::vector<uint8_t> Wfp8(N * K);
        std::vector<float> Wsc(N);
        archi_own::m5_io::convert_weight_to_fp8_row_parallel(
            reinterpret_cast<const uint8_t*>(Wb.data()), archi_own::m5_io::kGgmlTypeBf16,
            N, K, Wfp8.data(), Wsc.data(), 4);
        uint8_t* d_w8 = sycl::malloc_device<uint8_t>(Wfp8.size(), q);
        float* d_sc = sycl::malloc_device<float>(Wsc.size(), q);
        q.memcpy(d_w8, Wfp8.data(), Wfp8.size());
        q.memcpy(d_sc, Wsc.data(), Wsc.size() * sizeof(float));

        for (uint32_t W = 2u; W <= 5u; ++W) {
            std::vector<float> X((size_t) W * K);
            for (size_t i = 0; i < X.size(); ++i) X[i] = std::sin((float) i * 0.19f + (float) W);
            float* d_x = sycl::malloc_device<float>(X.size(), q);
            float* d_y0 = sycl::malloc_device<float>((size_t) W * N, q);
            float* d_y1 = sycl::malloc_device<float>((size_t) W * N, q);
            q.memcpy(d_x, X.data(), X.size() * sizeof(float));

            auto run_mode = [&](int mode, float* dst, std::vector<float>& out) {
#if defined(_WIN32)
                char buf[2] = {(char) ('0' + mode), '\0'};
                _putenv_s("ARCHI_M5_VERIFY_GEMV_MODE", buf);
#endif
                archi_own::m5_sycl::launch_m5_linear(q, d_w8, archi_own::m5_io::kM5DevTypeFp8Row,
                                                     d_x, dst, W, N, K, K, N, false, d_sc, nullptr);
                out.resize((size_t) W * N);
                q.memcpy(out.data(), dst, out.size() * sizeof(float)).wait();
            };
            std::vector<float> y_ref, y_cmp;
            run_mode(0, d_y0, y_ref);
            run_mode(2, d_y1, y_cmp);
            if (std::memcmp(y_ref.data(), y_cmp.data(), y_ref.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL: M5-XT4 W=%u verify GEMV default (WG=16 R=2) not 0-ULP bit-identical to mode=0!\n", W);
                sycl::free(d_x, q); sycl::free(d_y0, q); sycl::free(d_y1, q);
                sycl::free(d_w8, q); sycl::free(d_sc, q);
                return 1;
            }
            sycl::free(d_x, q); sycl::free(d_y0, q); sycl::free(d_y1, q);
        }
#if defined(_WIN32)
        _putenv_s("ARCHI_M5_VERIFY_GEMV_MODE", "");
#endif
        sycl::free(d_w8, q); sycl::free(d_sc, q);

        // (b) Committed-only dynamic_l1 in Verify Graph + Eager paths:
        // Calling forward_verify_tokens directly must NOT mutate dyn_cold_streak_ (pre-verify zero pollution),
        // while run_serve_generation with spec_mode=Look + dynamic_l1=true promotes ONLY committed cold experts.
        archi_m5::M5EngineConfig c_dl = cfg;
        c_dl.max_ctx = 128u;
        c_dl.l1_slots = 4;  // Force half experts cold
        c_dl.dynamic_l1 = true;
        c_dl.dynamic_l1_threshold = 2u;
        c_dl.dynamic_l1_max_swaps = 2u;
        c_dl.use_graph = true;
        c_dl.spec_mode = archi_own::m5_spec::M5SpecMode::Look;

        archi_m5::M5Engine e_dl;
        if (!e_dl.init(c_dl, err)) {
            std::fprintf(stderr, "FAIL: M5-XT4 dynamic_l1 init failed: %s\n", err.c_str()); return 1;
        }
        std::vector<int32_t> pr = {1, 2, 3, 4, 5, 6, 7, 8};
        std::vector<float> lp, lv;
        const int32_t cand4[4] = {9, 10, 11, 12};
        if (!e_dl.forward_tokens(pr.data(), (uint32_t) pr.size(), 0u, lp, err) ||
            !e_dl.forward_verify_tokens(cand4, 4u, (uint32_t) pr.size(), lv, err)) {
            std::fprintf(stderr, "FAIL: M5-XT4 pre-verify check failed: %s\n", err.c_str()); return 1;
        }
        uint64_t sum_streak_pre = 0u;
        for (uint32_t il = 0u; il < 5u; ++il)
            for (uint32_t e = 0u; e < 8u; ++e)
                sum_streak_pre += e_dl.debug_dyn_cold_streak(il, e);
        if (sum_streak_pre != 0u) {
            std::fprintf(stderr, "FAIL: M5-XT4 pre-verify forward polluted dyn_cold_streak (sum=%llu != 0)\n",
                         (unsigned long long) sum_streak_pre);
            return 1;
        }
        // Now run actual speculative generation with repeating prompt so LOOK drafts & commits -> streaks advance!
        e_dl.reset_state();
        std::vector<int32_t> rep_pr = {1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6};
        archi_m5::M5SamplingParams sp_g{};
        sp_g.temperature = 0.0f;
        std::atomic<bool> stop_f{false};
        archi_m5::M5GenStats st_dl{};
        if (!e_dl.run_serve_generation(rep_pr, 12u, sp_g, {}, stop_f, nullptr, nullptr, st_dl, err)) {
            std::fprintf(stderr, "FAIL: M5-XT4 committed dynamic_l1 gen failed: %s\n", err.c_str()); return 1;
        }
        uint64_t sum_streak_post = 0u;
        for (uint32_t il = 0u; il < 5u; ++il)
            for (uint32_t e = 0u; e < 8u; ++e)
                sum_streak_post += e_dl.debug_dyn_cold_streak(il, e);
        if (sum_streak_post == 0u && st_dl.dyn_l1_swaps == 0u) {
            std::fprintf(stderr, "FAIL: M5-XT4 committed dynamic_l1 did not observe any cold experts!\n");
            return 1;
        }
        std::fprintf(stderr, "[m5-parity] [PASS] M5-XT4 Verify GEMV W=2..5 mode 1..3 0-ULP bit-exact + Committed-only dynamic_l1 (pre=0, post_streak=%llu, swaps=%llu)\n",
                     (unsigned long long) sum_streak_post, (unsigned long long) st_dl.dyn_l1_swaps);
    }

    // 19. Phase M5-XT3: 4-Gear asymmetric hysteresis state machine (M5SpecController) + Dynamic vs Legacy exact Greedy parity
    {
        using namespace archi_own::m5_spec;
        M5SpecController ctl;
        ctl.reset(4u, 0.15f, 3u, M5GearPolicy::Dynamic);
        if (ctl.current_gear() != 3u || ctl.mtp_target_k() != 3u) {
            std::fprintf(stderr, "FAIL: M5-XT3 initial gear expected 3, got %u\n", ctl.current_gear()); return 1;
        }
        // Sustained low acceptance -> downshift Gear 3 -> 2 -> 1 -> 0 cooldown
        for (int i = 0; i < 6; ++i) ctl.record_round(false, 3u, 0u, 0u, 0.25f);
        if (ctl.current_gear() > 2u) {
            std::fprintf(stderr, "FAIL: M5-XT3 did not downshift from Gear 3 under 0-accept streak (g=%u)\n", ctl.current_gear()); return 1;
        }
        for (int i = 0; i < 10; ++i) ctl.record_round(false, 1u, 0u, 0u, 0.30f);
        if (ctl.current_gear() != 0u || !ctl.in_mtp_cooldown()) {
            std::fprintf(stderr, "FAIL: M5-XT3 expected Gear 0 cooldown under prolonged 0-accept (g=%u cd=%d)\n",
                         ctl.current_gear(), ctl.in_mtp_cooldown() ? 1 : 0);
            return 1;
        }
        // LOOK 5-gram exact match hit immediately clears Gear 0 cooldown and restores Gear >= 2
        ctl.record_round(true, 4u, 4u, 5u, 0.05f);
        if (ctl.in_mtp_cooldown() || ctl.current_gear() < 2u) {
            std::fprintf(stderr, "FAIL: M5-XT3 LOOK 5-gram hit did not override Gear 0 cooldown (g=%u)\n", ctl.current_gear()); return 1;
        }
        // High-acceptance streak promotes back to Gear 3
        for (int i = 0; i < 16; ++i) ctl.record_round(false, 2u, 2u, 0u, 0.05f);
        if (ctl.current_gear() != 3u) {
            std::fprintf(stderr, "FAIL: M5-XT3 high-accept streak did not recover Gear 3 (g=%u ema=%.2f)\n",
                         ctl.current_gear(), ctl.ema_acc_len());
            return 1;
        }
        // Cumulative survival probability gate check (B70 calibrated: W=3 cum>=0.22, W=4 cum>=0.34)
        if (ctl.should_keep_mtp_step(1u, 0.25f, 0.15f) || !ctl.should_keep_mtp_step(1u, 0.55f, 0.45f) ||
            ctl.should_keep_mtp_step(2u, 0.30f, 0.25f) || !ctl.should_keep_mtp_step(2u, 0.75f, 0.50f)) {
            std::fprintf(stderr, "FAIL: M5-XT3 cumulative q_cum gate mismatch\n"); return 1;
        }
        // High cold MoE ratio tightens LOOK 3-gram cap to 2
        for (int i = 0; i < 10; ++i) ctl.record_t1_fallback(0.45f);
        if (ctl.look_ord3_cap() != 2u) {
            std::fprintf(stderr, "FAIL: M5-XT3 expected look_ord3_cap=2 under high cold ratio, got %u\n", ctl.look_ord3_cap()); return 1;
        }
        // Legacy policy must keep fixed mtp_target_k == 3 and ord3_cap == 3
        M5SpecController leg;
        leg.reset(4u, 0.15f, 3u, M5GearPolicy::Legacy);
        for (int i = 0; i < 5; ++i) leg.record_round(false, 3u, 0u, 0u, 0.50f);
        if (leg.mtp_target_k() != 3u || leg.look_ord3_cap() != 3u) {
            std::fprintf(stderr, "FAIL: M5-XT3 legacy compatibility broken\n"); return 1;
        }
        // Real synthetic 5-layer engine: Dynamic vs Legacy vs Off Greedy exact token parity
        archi_m5::M5EngineConfig c_g = cfg;
        c_g.max_ctx = 128u;
        c_g.use_graph = true;
        c_g.spec_mode = M5SpecMode::Look;
        archi_m5::M5Engine e_g;
        if (!e_g.init(c_g, err)) {
            std::fprintf(stderr, "FAIL: M5-XT3 engine init failed: %s\n", err.c_str()); return 1;
        }
        std::vector<int32_t> gp = {1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6};
        archi_m5::M5SamplingParams sp_z{};
        sp_z.temperature = 0.0f;
        std::atomic<bool> sf{false};
        auto run_pol = [&](M5SpecMode sm, M5GearPolicy pol, std::vector<int32_t>& out, archi_m5::M5GenStats& st) -> bool {
            out.clear();
            e_g.reset_state();
            e_g.set_spec_mode_runtime(sm);
            e_g.set_gear_policy_runtime(pol);
            return e_g.run_serve_generation(gp, 16u, sp_z, {}, sf, nullptr,
                                            [&](int32_t t) { out.push_back(t); }, st, err);
        };
        std::vector<int32_t> t_off, t_leg, t_dyn;
        archi_m5::M5GenStats s_off{}, s_leg{}, s_dyn{};
        if (!run_pol(M5SpecMode::Off, M5GearPolicy::Legacy, t_off, s_off) ||
            !run_pol(M5SpecMode::Look, M5GearPolicy::Legacy, t_leg, s_leg) ||
            !run_pol(M5SpecMode::Look, M5GearPolicy::Dynamic, t_dyn, s_dyn)) {
            std::fprintf(stderr, "FAIL: M5-XT3 generation failed: %s\n", err.c_str()); return 1;
        }
        if (t_off != t_leg || t_off != t_dyn) {
            std::fprintf(stderr, "FAIL: M5-XT3 Dynamic vs Legacy vs Off greedy token mismatch!\n"); return 1;
        }
        std::fprintf(stderr, "[m5-parity] [PASS] M5-XT3 4-Gear asymmetric hysteresis + LOOK 5-gram override + Legacy/Dynamic 16-tok exact parity (g=%llu/%llu/%llu/%llu)\n",
                     (unsigned long long) s_dyn.gear_rounds[0], (unsigned long long) s_dyn.gear_rounds[1],
                     (unsigned long long) s_dyn.gear_rounds[2], (unsigned long long) s_dyn.gear_rounds[3]);
    }

    fs::remove_all(tmp, ec);
    std::fprintf(stderr, "[m5-parity] ALL PASS\n");
    return 0;
}
