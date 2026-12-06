// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
#pragma once
// Qwen3-VL style vision tower (mmproj GGUF, projector "qwen3vl_merger") executed on the CPU.
// Weights are bound zero-copy from the mmapped GGUF.  Header-only.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <memory>
#include <string>
#include <vector>

#include "vision/image_codec_b70.hpp"
#include "vision/vision_kernels_zen5.hpp"
#include "weights/gguf_reader_b70.hpp"

namespace archi::vision {

struct VisionEncodeResult {
    int n_tokens = 0;
    int nx = 0;
    int ny = 0;
    int n_embd = 0; // projection dim (output embedding width)
    std::vector<float> embeddings; // [n_tokens, n_embd]
};

// Bilinear (align_corners) resample of an N x N position table [N*N, n_embd] onto a gw x gh grid.
// out is [gh * gw, n_embd], row index y * gw + x.
inline void interpolate_position_embd(const float* pe, int N, int n_embd, int gw, int gh, std::vector<float>& out) {
    out.resize((size_t)gw * (size_t)gh * (size_t)n_embd);
    if (gw == N && gh == N) {
        std::copy(pe, pe + out.size(), out.begin());
        return;
    }
    for (int y = 0; y < gh; ++y) {
        const double v = (gh > 1 && N > 1) ? (double)y * (double)(N - 1) / (double)(gh - 1) : 0.0;
        const int y0 = std::min((int)std::floor(v), N - 1), y1 = std::min(y0 + 1, N - 1);
        const double fy = v - (double)y0;
        for (int x = 0; x < gw; ++x) {
            const double u = (gw > 1 && N > 1) ? (double)x * (double)(N - 1) / (double)(gw - 1) : 0.0;
            const int x0 = std::min((int)std::floor(u), N - 1), x1 = std::min(x0 + 1, N - 1);
            const double fx = u - (double)x0;
            const float* p00 = pe + ((size_t)y0 * (size_t)N + (size_t)x0) * (size_t)n_embd;
            const float* p01 = pe + ((size_t)y0 * (size_t)N + (size_t)x1) * (size_t)n_embd;
            const float* p10 = pe + ((size_t)y1 * (size_t)N + (size_t)x0) * (size_t)n_embd;
            const float* p11 = pe + ((size_t)y1 * (size_t)N + (size_t)x1) * (size_t)n_embd;
            float* o = &out[((size_t)y * (size_t)gw + (size_t)x) * (size_t)n_embd];
            for (int d = 0; d < n_embd; ++d)
                o[d] = (float)((1.0 - fy) * ((1.0 - fx) * (double)p00[d] + fx * (double)p01[d]) +
                               fy * ((1.0 - fx) * (double)p10[d] + fx * (double)p11[d]));
        }
    }
}

// Header-only check of a text model: when "<arch>.embedding_length" exists it must equal expected_embd.
inline bool verify_text_model_embd(const std::string& model_path, int expected_embd, std::string& err) {
    try {
        archi::weights::GgufFile g(model_path);
        const archi::weights::MetaValue* a = g.get("general.architecture");
        if (!a || a->s.empty()) return true;
        const archi::weights::MetaValue* e = g.get(a->s + ".embedding_length");
        if (!e || !e->is_num()) return true;
        if ((int64_t)e->u != (int64_t)expected_embd) {
            err = "text model embedding_length " + std::to_string((long long)e->u) + " != mmproj projection_dim " +
                  std::to_string(expected_embd);
            return false;
        }
        return true;
    } catch (const std::exception& ex) {
        err = std::string("cannot read model header: ") + ex.what();
        return false;
    }
}

inline bool write_sve_file(const std::string& path, const VisionEncodeResult& res, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        err = "cannot open '" + path + "' for writing";
        return false;
    }
    const int32_t hdr[5] = {0x31455653, res.n_tokens, res.nx, res.ny, res.n_embd};
    const size_t n = res.embeddings.size();
    bool ok = std::fwrite(hdr, sizeof(int32_t), 5, f) == 5;
    if (ok && n) ok = std::fwrite(res.embeddings.data(), sizeof(float), n, f) == n;
    if (std::fflush(f) != 0) ok = false;
    if (std::fclose(f) != 0) ok = false;
    if (!ok) err = "write failed for '" + path + "'";
    return ok;
}

class Qwen3VlEncoder {
public:
    explicit Qwen3VlEncoder(int n_threads = 1) : pool_(n_threads) {}

    int n_embd() const { return n_embd_; }
    int projection_dim() const { return proj_dim_; }
    int n_layers() const { return n_layer_; }

    bool load(const std::string& path, std::string& err) {
        try {
            return load_impl(path, err);
        } catch (const std::exception& ex) {
            err = std::string("mmproj: ") + ex.what();
            return false;
        }
    }

    bool encode_rgb(const RgbImage& img, int min_tokens, int max_tokens, VisionEncodeResult& out, std::string& err) {
        try {
            return encode_impl(img, min_tokens, max_tokens, out, err);
        } catch (const std::exception& ex) {
            err = std::string("encode: ") + ex.what();
            return false;
        }
    }

private:
    struct Lin {
        const uint8_t* w = nullptr;
        int type = 0;
        int64_t in = 0, out = 0;
        const float* bias = nullptr;
    };
    struct Norm {
        const float* w = nullptr;
        const float* b = nullptr;
    };
    struct Layer {
        Norm ln1, ln2;
        Lin qkv, attn_out, up, down;
    };

    static bool num_key(const archi::weights::GgufFile& g, const char* k, double& v) {
        const archi::weights::MetaValue* m = g.get(k);
        if (!m || !m->is_num()) return false;
        v = m->num();
        return true;
    }

    // Raw tensor payload with bounds checking.
    const uint8_t* payload(const archi::weights::TensorInfo& t, std::string& err) const {
        const uint64_t bytes = archi::weights::tensor_payload_bytes(t);
        if (!bytes || g_->data_start() + t.offset > g_->file_size() ||
            bytes > g_->file_size() - g_->data_start() - t.offset) {
            err = "tensor '" + t.name + "' is truncated or has an unsupported layout";
            return nullptr;
        }
        return g_->tensor_data(t);
    }

    // Tensor -> float vector (F32 / F16 sources).
    bool to_float(const archi::weights::TensorInfo& t, std::vector<float>& dst, std::string& err) const {
        const uint8_t* p = payload(t, err);
        if (!p) return false;
        const uint64_t n = t.elements();
        dst.resize((size_t)n);
        if (t.type == 0) {
            std::memcpy(dst.data(), p, (size_t)n * 4);
        } else if (t.type == 1) {
            const uint16_t* h = (const uint16_t*)p;
            for (uint64_t i = 0; i < n; ++i) dst[(size_t)i] = fp16_to_fp32(h[i]);
        } else {
            err = "tensor '" + t.name + "' must be F32 or F16";
            return false;
        }
        return true;
    }

    const float* bind_f32(const std::string& name, uint64_t expect_elems, std::string& err) {
        const archi::weights::TensorInfo* t = g_->find(name);
        if (!t) {
            err = "missing tensor '" + name + "'";
            return nullptr;
        }
        if (t->elements() != expect_elems) {
            err = "tensor '" + name + "' has unexpected size";
            return nullptr;
        }
        if (t->type == 0) {
            const uint8_t* p = payload(*t, err);
            return p ? (const float*)p : nullptr;
        }
        owned_.emplace_back();
        if (!to_float(*t, owned_.back(), err)) return nullptr;
        return owned_.back().data();
    }

    bool bind_norm(const std::string& base, int64_t dim, Norm& n, std::string& err) {
        n.w = bind_f32(base + ".weight", (uint64_t)dim, err);
        if (!n.w) return false;
        n.b = bind_f32(base + ".bias", (uint64_t)dim, err);
        return n.b != nullptr;
    }

    bool bind_lin(const std::string& base, int64_t in, int64_t out, Lin& l, std::string& err) {
        const archi::weights::TensorInfo* t = g_->find(base + ".weight");
        if (!t) {
            err = "missing tensor '" + base + ".weight'";
            return false;
        }
        if (t->shape.size() != 2 || (int64_t)t->shape[0] != in || (int64_t)t->shape[1] != out) {
            err = "tensor '" + t->name + "' has unexpected shape";
            return false;
        }
        if (t->type != 0 && t->type != 1 && t->type != 8) {
            err = "tensor '" + t->name + "' has unsupported type " + std::to_string(t->type) + " (need F32/F16/Q8_0)";
            return false;
        }
        if (t->type == 8 && in % 32 != 0) {
            err = "tensor '" + t->name + "': Q8_0 needs in_dim % 32 == 0";
            return false;
        }
        l.w = payload(*t, err);
        if (!l.w) return false;
        l.type = (int)t->type;
        l.in = in;
        l.out = out;
        l.bias = bind_f32(base + ".bias", (uint64_t)out, err);
        return l.bias != nullptr;
    }

    bool load_impl(const std::string& path, std::string& err) {
        g_.reset();
        owned_.clear();
        layers_.clear();
        auto g = std::make_unique<archi::weights::GgufFile>(path);
        g_ = std::move(g);
        const auto& G = *g_;

        const archi::weights::MetaValue* arch = G.get("general.architecture");
        if (!arch || arch->s != "clip") {
            err = "mmproj: general.architecture must be 'clip'";
            return false;
        }
        const archi::weights::MetaValue* proj = G.get("clip.projector_type");
        if (!proj || proj->s != "qwen3vl_merger") {
            err = "mmproj: clip.projector_type must be 'qwen3vl_merger'";
            return false;
        }
        double v = 0;
        auto need = [&](const char* k, int& dst) {
            if (!num_key(G, k, v) || v < 1 || v > 1e7) {
                err = std::string("mmproj: missing or invalid key ") + k;
                return false;
            }
            dst = (int)v;
            return true;
        };
        if (!need("clip.vision.patch_size", patch_) || !need("clip.vision.embedding_length", n_embd_) ||
            !need("clip.vision.feed_forward_length", ffn_) || !need("clip.vision.block_count", n_layer_) ||
            !need("clip.vision.attention.head_count", n_head_) || !need("clip.vision.projection_dim", proj_dim_))
            return false;
        merge_ = 2;
        if (num_key(G, "clip.vision.spatial_merge_size", v)) merge_ = (int)v;
        if (merge_ < 1) {
            err = "mmproj: invalid spatial_merge_size";
            return false;
        }
        eps_ = 1e-6f;
        if (num_key(G, "clip.vision.attention.layer_norm_epsilon", v)) eps_ = (float)v;
        for (int c = 0; c < 3; ++c) mean_[c] = 0.5f, std_[c] = 0.5f;
        auto get3 = [&](const char* k, float* dst) {
            const archi::weights::MetaValue* a = G.get(k);
            if (a && a->type == archi::weights::MetaType::ARRAY && a->items.size() >= 3)
                for (int c = 0; c < 3; ++c) dst[c] = (float)a->items[(size_t)c].num();
        };
        get3("clip.vision.image_mean", mean_);
        get3("clip.vision.image_std", std_);
        for (int c = 0; c < 3; ++c)
            if (std_[c] == 0.0f) {
                err = "mmproj: image_std contains 0";
                return false;
            }
        if (const archi::weights::MetaValue* gl = G.get("clip.use_gelu"))
            if (gl->is_num() && gl->u == 0) {
                err = "mmproj: only GELU activation is supported";
                return false;
            }
        if (const archi::weights::MetaValue* ds = G.get("clip.vision.is_deepstack_layers")) {
            if (ds->type == archi::weights::MetaType::ARRAY)
                for (const auto& it : ds->items)
                    if (it.is_num() && it.u != 0) {
                        err = "mmproj: deepstack layers are not supported by architec-vision";
                        return false;
                    }
        }
        if (n_embd_ % n_head_ != 0 || (n_embd_ / n_head_) % 4 != 0 || n_embd_ / n_head_ > 128) {
            err = "mmproj: unsupported head geometry";
            return false;
        }
        d_head_ = n_embd_ / n_head_;
        const int64_t E = n_embd_, P = patch_;

        // patch embedding: sum of the two temporal slices, merged into one [E][3*P*P] F32 matrix
        {
            const archi::weights::TensorInfo* t0 = G.find("v.patch_embd.weight");
            if (!t0) {
                err = "missing tensor 'v.patch_embd.weight'";
                return false;
            }
            if (t0->elements() != (uint64_t)(E * 3 * P * P)) {
                err = "tensor 'v.patch_embd.weight' has unexpected size";
                return false;
            }
            if (!to_float(*t0, patch_w_, err)) return false;
            if (const archi::weights::TensorInfo* t1 = G.find("v.patch_embd.weight.1")) {
                if (t1->elements() != t0->elements()) {
                    err = "tensor 'v.patch_embd.weight.1' has unexpected size";
                    return false;
                }
                std::vector<float> w1;
                if (!to_float(*t1, w1, err)) return false;
                for (size_t i = 0; i < patch_w_.size(); ++i) patch_w_[i] += w1[i];
            }
            patch_b_ = bind_f32("v.patch_embd.bias", (uint64_t)E, err);
            if (!patch_b_) return false;
        }
        {
            const archi::weights::TensorInfo* tp = G.find("v.position_embd.weight");
            if (!tp) {
                err = "missing tensor 'v.position_embd.weight'";
                return false;
            }
            if (tp->shape.size() < 2 || (int64_t)tp->shape[0] != E) {
                err = "tensor 'v.position_embd.weight' has unexpected shape";
                return false;
            }
            const int64_t cnt = (int64_t)tp->shape[1];
            pos_N_ = (int)std::llround(std::sqrt((double)cnt));
            if ((int64_t)pos_N_ * pos_N_ != cnt || pos_N_ < 1) {
                err = "position_embd table is not square";
                return false;
            }
            pos_w_ = bind_f32("v.position_embd.weight", (uint64_t)(E * cnt), err);
            if (!pos_w_) return false;
        }
        layers_.resize((size_t)n_layer_);
        for (int il = 0; il < n_layer_; ++il) {
            const std::string b = "v.blk." + std::to_string(il) + ".";
            Layer& L = layers_[(size_t)il];
            if (!bind_norm(b + "ln1", E, L.ln1, err) || !bind_lin(b + "attn_qkv", E, 3 * E, L.qkv, err) ||
                !bind_lin(b + "attn_out", E, E, L.attn_out, err) || !bind_norm(b + "ln2", E, L.ln2, err) ||
                !bind_lin(b + "ffn_up", E, ffn_, L.up, err) || !bind_lin(b + "ffn_down", ffn_, E, L.down, err))
                return false;
        }
        if (!bind_norm("v.post_ln", E, post_ln_, err) || !bind_lin("mm.0", E * merge_ * merge_, E * merge_ * merge_, mm0_, err) ||
            !bind_lin("mm.2", E * merge_ * merge_, proj_dim_, mm2_, err))
            return false;
        return true;
    }

    bool encode_impl(const RgbImage& img, int min_tokens, int max_tokens, VisionEncodeResult& out, std::string& err) {
        if (!g_) {
            err = "encoder not loaded";
            return false;
        }
        if (img.width <= 0 || img.height <= 0 || img.rgb.size() != (size_t)img.width * (size_t)img.height * 3) {
            err = "invalid input image";
            return false;
        }
        const int align = patch_ * merge_, patch_area = align * align;
        const int64_t min_px = (int64_t)(min_tokens > 0 ? min_tokens : 8) * patch_area;
        const int64_t max_px = (int64_t)(max_tokens > 0 ? max_tokens : 4096) * patch_area;
        if (min_px > max_px || max_px > (int64_t)INT32_MAX) {
            err = "invalid min/max token range";
            return false;
        }
        const auto [W, H] = calc_smart_resize(img.width, img.height, align, (int)min_px, (int)max_px);
        const RgbImage rs = resize_bicubic_pad_ceil(img, W, H);
        const std::vector<float> plane = normalize_rgb_planar(rs, mean_, std_);

        const int gw = W / patch_, gh = H / patch_;
        const int64_t n_pos = (int64_t)gw * gh;
        const int nx = gw / merge_, ny = gh / merge_;
        const int n_tokens = nx * ny;
        if (n_tokens <= 0 || gw % merge_ || gh % merge_) {
            err = "resized image does not align with the patch merge grid";
            return false;
        }
        const int64_t E = n_embd_, P = patch_, PP = P * P;

        // macroblock-ordered patch extraction (+ positions)
        patches_.resize((size_t)(n_pos * 3 * PP));
        std::vector<int32_t> pos_y((size_t)n_pos), pos_x((size_t)n_pos);
        {
            const int mg = merge_;
            pool_.parallel_for(0, n_pos, [&](int64_t ptr) {
                const int64_t blk = ptr / ((int64_t)mg * mg), in_blk = ptr % ((int64_t)mg * mg);
                const int by = (int)(blk / nx) * mg, bx = (int)(blk % nx) * mg;
                const int py = by + (int)(in_blk / mg), px = bx + (int)(in_blk % mg);
                pos_y[(size_t)ptr] = py;
                pos_x[(size_t)ptr] = px;
                float* dst = &patches_[(size_t)(ptr * 3 * PP)];
                for (int64_t c = 0; c < 3; ++c)
                    for (int64_t ky = 0; ky < P; ++ky) {
                        const float* srow = &plane[(size_t)((c * H + (int64_t)py * P + ky) * W + (int64_t)px * P)];
                        std::copy(srow, srow + P, dst + (c * P + ky) * P);
                    }
            });
        }
        hidden_.resize((size_t)(n_pos * E));
        if (!linear_forward(pool_, patch_w_.data(), 0, 3 * PP, E, patches_.data(), n_pos, patch_b_, hidden_.data())) {
            err = "patch embedding failed";
            return false;
        }
        // position embedding (macroblock order)
        interpolate_position_embd(pos_w_, pos_N_, n_embd_, gw, gh, posbuf_);
        pool_.parallel_for(0, n_pos, [&](int64_t ptr) {
            const float* pe = &posbuf_[((size_t)pos_y[(size_t)ptr] * (size_t)gw + (size_t)pos_x[(size_t)ptr]) * (size_t)E];
            float* h = &hidden_[(size_t)(ptr * E)];
            for (int64_t d = 0; d < E; ++d) h[d] += pe[d];
        });
        VisionRopeCache rope;
        if (!build_vision_rope_cache(pos_y.data(), pos_x.data(), (int)n_pos, d_head_, rope)) {
            err = "rope cache failed";
            return false;
        }
        norm_.resize((size_t)(n_pos * E));
        qkv_.resize((size_t)(n_pos * 3 * E));
        attn_.resize((size_t)(n_pos * E));
        proj_.resize((size_t)(n_pos * E));
        ffn_buf_.resize((size_t)(n_pos * ffn_));
        for (int il = 0; il < n_layer_; ++il) {
            const Layer& L = layers_[(size_t)il];
            layer_norm_rows(pool_, hidden_.data(), L.ln1.w, L.ln1.b, norm_.data(), n_pos, E, eps_);
            if (!linear_forward(pool_, L.qkv.w, L.qkv.type, E, 3 * E, norm_.data(), n_pos, L.qkv.bias, qkv_.data()) ||
                !mhsa_full_forward(pool_, qkv_.data(), n_pos, n_head_, d_head_, &rope, attn_.data(), attn_scratch_) ||
                !linear_forward(pool_, L.attn_out.w, L.attn_out.type, E, E, attn_.data(), n_pos, L.attn_out.bias, proj_.data())) {
                err = "attention block failed at layer " + std::to_string(il);
                return false;
            }
            add_inplace(pool_, hidden_.data(), proj_.data(), n_pos * E);
            layer_norm_rows(pool_, hidden_.data(), L.ln2.w, L.ln2.b, norm_.data(), n_pos, E, eps_);
            if (!linear_forward(pool_, L.up.w, L.up.type, E, ffn_, norm_.data(), n_pos, L.up.bias, ffn_buf_.data())) {
                err = "ffn_up failed at layer " + std::to_string(il);
                return false;
            }
            gelu_tanh_inplace(pool_, ffn_buf_.data(), n_pos * ffn_);
            if (!linear_forward(pool_, L.down.w, L.down.type, ffn_, E, ffn_buf_.data(), n_pos, L.down.bias, proj_.data())) {
                err = "ffn_down failed at layer " + std::to_string(il);
                return false;
            }
            add_inplace(pool_, hidden_.data(), proj_.data(), n_pos * E);
        }
        layer_norm_rows(pool_, hidden_.data(), post_ln_.w, post_ln_.b, hidden_.data(), n_pos, E, eps_);
        // merger: consecutive merge^2 rows are one token
        const int64_t E4 = E * merge_ * merge_;
        merge_buf_.resize((size_t)((int64_t)n_tokens * E4));
        if (!linear_forward(pool_, mm0_.w, mm0_.type, E4, E4, hidden_.data(), n_tokens, mm0_.bias, merge_buf_.data())) {
            err = "mm.0 failed";
            return false;
        }
        gelu_tanh_inplace(pool_, merge_buf_.data(), (int64_t)n_tokens * E4);
        out.embeddings.assign((size_t)((int64_t)n_tokens * proj_dim_), 0.0f);
        if (!linear_forward(pool_, mm2_.w, mm2_.type, E4, proj_dim_, merge_buf_.data(), n_tokens, mm2_.bias, out.embeddings.data())) {
            err = "mm.2 failed";
            return false;
        }
        for (float f : out.embeddings)
            if (!std::isfinite(f)) {
                err = "non-finite value in embeddings";
                return false;
            }
        out.n_tokens = n_tokens;
        out.nx = nx;
        out.ny = ny;
        out.n_embd = proj_dim_;
        return true;
    }

    ThreadPool pool_;
    std::unique_ptr<archi::weights::GgufFile> g_;
    std::deque<std::vector<float>> owned_;
    std::vector<Layer> layers_;
    int patch_ = 0, merge_ = 2, n_embd_ = 0, ffn_ = 0, n_layer_ = 0, n_head_ = 0, d_head_ = 0, proj_dim_ = 0, pos_N_ = 0;
    float eps_ = 1e-6f, mean_[3] = {0.5f, 0.5f, 0.5f}, std_[3] = {0.5f, 0.5f, 0.5f};
    std::vector<float> patch_w_;
    const float* patch_b_ = nullptr;
    const float* pos_w_ = nullptr;
    Norm post_ln_;
    Lin mm0_, mm2_;
    // workspaces
    std::vector<float> patches_, hidden_, posbuf_, norm_, qkv_, attn_, proj_, ffn_buf_, merge_buf_, attn_scratch_;
};

} // namespace archi::vision
