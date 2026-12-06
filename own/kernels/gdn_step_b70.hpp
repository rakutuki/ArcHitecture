// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace own::m13_gdn {

inline bool own_on() {
    static const bool on = []() {
#if defined(_WIN32)
        char* buf = nullptr;
        std::size_t len = 0;
        if (_dupenv_s(&buf, &len, "STRATA_M13_GDN_OWN") != 0 || !buf) return true;
        const bool enabled = buf[0] != '0';
        std::free(buf);
        return enabled;
#else
        const char* v = std::getenv("STRATA_M13_GDN_OWN");
        return !(v && v[0] == '0');
#endif
    }();
    return on;
}

}  // namespace own::m13_gdn

namespace own::gdn_step_b70 {

inline constexpr int kMaxSnaps = 8;

struct Snaps {
    float* p[kMaxSnaps];
};

namespace detail {

inline constexpr int kWarp = 32;
inline constexpr int kNormThreads = 256;

inline float sigmoid_f(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }

template <typename D>
inline D warp_sum(const sycl::sub_group& sg, D v) {
    for (int off = 16; off > 0; off >>= 1) v += sycl::permute_group_by_xor(sg, v, off);
    return v;
}

inline float norm_sum(const sycl::nd_item<1>& it, float value, float* sums) {
    const sycl::sub_group sg = it.get_sub_group();
    const int tid = (int) it.get_local_id(0);
    const int lane = tid % kWarp;
    value = warp_sum(sg, value);
    if (lane == 0) sums[tid / kWarp] = value;
    sycl::group_barrier(it.get_group());
    value = lane < kNormThreads / kWarp ? sums[lane] : 0.0f;
    return warp_sum(sg, value);
}

template <typename D>
inline sycl::event gdn_l2_norm_t(sycl::queue& q, float* x, std::int64_t rows, int ncols, float eps) {
    return q.parallel_for(sycl::nd_range<1>((std::size_t) rows * kWarp, kWarp),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const sycl::sub_group sg = it.get_sub_group();
        float* p = x + it.get_group(0) * (std::size_t) ncols;
        const int t = (int) it.get_local_id(0);
        D acc = 0;
        for (int i = t; i < ncols; i += kWarp) acc += (D) p[i] * (D) p[i];
        const D ssum = sycl::group_broadcast(sg, warp_sum(sg, acc), 0);
        const float inv = (float) ((D) 1 / sycl::sqrt(ssum + (D) eps));
        for (int i = t; i < ncols; i += kWarp) p[i] *= inv;
    });
}

template <typename D>
inline sycl::event gdn_out_norm_t(sycl::queue& q, const float* o, const float* z, const float* ssm_norm, float* y,
                                  std::int64_t h_v, int Si, float eps, bool silu) {
    return q.parallel_for(sycl::nd_range<1>((std::size_t) h_v * kWarp, kWarp),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const std::size_t h = it.get_group(0);
        const float* po = o + h * Si;
        const float* pz = z + h * Si;
        float* py = y + h * Si;
        const int t = (int) it.get_local_id(0);
        D acc = 0;
        for (int i = t; i < Si; i += kWarp) acc += (D) po[i] * (D) po[i];
        const D ssum = sycl::group_broadcast(sg, warp_sum(sg, acc), 0);
        const float inv = (float) ((D) 1 / sycl::sqrt(ssum / (D) Si + (D) eps));
        for (int i = t; i < Si; i += kWarp) {
            const float gz = sigmoid_f(pz[i]);
            py[i] = po[i] * inv * ssm_norm[i] * (silu ? pz[i] * gz : gz);
        }
    });
}

}  // namespace detail

// --- Core GDN kernels ---

inline sycl::event gdn_step(sycl::queue& q, float* state, const float* query, const float* k, const float* v,
                            const float* gate, const float* beta, float* o, std::int64_t S_in,
                            std::int64_t h_k_in, std::int64_t h_v_in) {
    constexpr int JTHREADS = 32;
    constexpr int MAX_H = 1;
    const int S = (int) S_in, h_k = (int) h_k_in, h_v = (int) h_v_in;
    const std::size_t gx = (std::size_t) ((S + JTHREADS - 1) / JTHREADS);
    const std::size_t gy = (std::size_t) ((h_v + MAX_H - 1) / MAX_H);
    return q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> ks(sycl::range<1>(MAX_H * 128), hd);
        sycl::local_accessor<float, 1> qs(sycl::range<1>(MAX_H * 128), hd);
        sycl::local_accessor<float, 1> dec_s(sycl::range<1>(MAX_H), hd);
        sycl::local_accessor<float, 1> beta_s(sycl::range<1>(MAX_H), hd);
        hd.parallel_for(sycl::nd_range<2>({gy, gx * JTHREADS}, {1, JTHREADS}), [=](sycl::nd_item<2> it) {
            const int tx = (int) it.get_local_id(1);
            const int h0 = (int) it.get_group(0) * MAX_H;
            const int nh = sycl::min(MAX_H, h_v - h0);
            const int j = (int) it.get_group(1) * JTHREADS + tx;
            for (int hi = 0; hi < nh; ++hi) {
                const int h = h0 + hi;
                const int src = h % h_k;
                for (int i = tx; i < S; i += JTHREADS) {
                    ks[hi * 128 + i] = k[src * S + i];
                    qs[hi * 128 + i] = query[src * S + i];
                }
                if (tx == 0) {
                    dec_s[hi] = sycl::exp(gate[h]);
                    beta_s[hi] = beta[h];
                }
            }
            sycl::group_barrier(it.get_group());
            if (j >= S) return;
            for (int hi = 0; hi < nh; ++hi) {
                const int h = h0 + hi;
                const float dec = dec_s[hi], b = beta_s[hi];
                float* col = state + (std::size_t) h * S + j;
                const std::size_t stride = (std::size_t) h_v * S;
                float sk = 0.0f;
                for (int i = 0; i < S; ++i) {
                    const float sv = col[(std::size_t) i * stride] * dec;
                    col[(std::size_t) i * stride] = sv;
                    sk += sv * ks[hi * 128 + i];
                }
                const float d = (v[(std::size_t) h * S + j] - sk) * b;
                float dot = 0.0f;
                for (int i = 0; i < S; ++i) {
                    const float sv = col[(std::size_t) i * stride] + ks[hi * 128 + i] * d;
                    col[(std::size_t) i * stride] = sv;
                    dot += sv * qs[hi * 128 + i];
                }
                o[(std::size_t) h * S + j] = dot;
            }
        });
    });
}

inline sycl::event gdn_conv_step(sycl::queue& q, float* conv_state, const float* x, const float* kW, float* out,
                                 std::int64_t channels, std::int64_t d_conv) {
    const int C = (int) channels, dc = (int) d_conv;
    return q.parallel_for(sycl::range<1>((std::size_t) C), [=](sycl::id<1> id) {
        const int c = (int) id[0];
        float* st = conv_state + (std::size_t) c * (dc - 1);
        const float* w = kW + (std::size_t) c * dc;
        float acc = 0.0f;
        for (int i = 0; i < dc - 1; ++i) acc += st[i] * w[i];
        acc += x[c] * w[dc - 1];
        out[c] = acc;
        for (int i = 0; i < dc - 2; ++i) st[i] = st[i + 1];
        st[dc - 2] = x[c];
    });
}

inline sycl::event gdn_l2_norm(sycl::queue& q, float* x, std::int64_t rows, std::int64_t cols, float eps,
                               bool has_fp64) {
    const int ncols = (int) cols;
    return has_fp64 ? detail::gdn_l2_norm_t<double>(q, x, rows, ncols, eps)
                    : detail::gdn_l2_norm_t<float>(q, x, rows, ncols, eps);
}

inline sycl::event gdn_beta_gate(sycl::queue& q, float* beta, std::int64_t h_v) {
    return q.parallel_for(sycl::range<1>((std::size_t) h_v), [=](sycl::id<1> i) {
        beta[i] = detail::sigmoid_f(beta[i]);
    });
}

inline sycl::event gdn_out_norm(sycl::queue& q, const float* o, const float* z, const float* ssm_norm, float* y,
                                std::int64_t h_v, std::int64_t S, float eps, bool silu, bool has_fp64) {
    const int Si = (int) S;
    return has_fp64 ? detail::gdn_out_norm_t<double>(q, o, z, ssm_norm, y, h_v, Si, eps, silu)
                    : detail::gdn_out_norm_t<float>(q, o, z, ssm_norm, y, h_v, Si, eps, silu);
}

// --- Fused GDN kernels ---

inline sycl::event fused_gdn_conv_l2(sycl::queue& q, float* history, const float* qkv, const float* conv_w, float* h,
                                     int channels, int qk_heads, float eps) {
    constexpr int S = 128;
    constexpr int WARP = 32;
    return q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> part(sycl::range<1>(S / WARP), hd);
        hd.parallel_for(sycl::nd_range<1>((std::size_t) channels, S),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int tid = (int) it.get_local_id(0);
            const int c = (int) it.get_global_id(0);
            const float v0 = history[c * 3], v1 = history[c * 3 + 1], v2 = history[c * 3 + 2], x = qkv[c];
            const float sum = v0 * conv_w[c * 4] + v1 * conv_w[c * 4 + 1] + v2 * conv_w[c * 4 + 2] + x * conv_w[c * 4 + 3];
            history[c * 3] = v1;
            history[c * 3 + 1] = v2;
            history[c * 3 + 2] = x;
            float y = sum / (1.0f + sycl::exp(-sum));
            if ((int) it.get_group(0) < qk_heads) {
                const float sq = detail::warp_sum(sg, y * y);
                if ((tid & 31) == 0) part[tid >> 5] = sq;
                sycl::group_barrier(it.get_group());
                const float ss = part[0] + part[1] + part[2] + part[3];
                y *= sycl::rsqrt(ss + eps);
            }
            h[c] = y;
        });
    });
}

inline sycl::event fused_gdn_ab(sycl::queue& q, const float* x, const std::uint16_t* w_alpha,
                                const std::uint16_t* w_beta, const float* dt, const float* ssm_a,
                                float* gate, float* beta, int n_embd, int h_v) {
    const int n = n_embd;
    const std::size_t groups = (std::size_t) ((2 * h_v + 7) / 8);
    return q.parallel_for(sycl::nd_range<1>(groups * 256, 256),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int row = (int) it.get_group(0) * 8 + (int) sg.get_group_linear_id();
        const int lane = (int) sg.get_local_linear_id();
        if (row >= 2 * h_v) return;
        const bool is_beta = row >= h_v;
        const int r = is_beta ? row - h_v : row;
        const std::uint32_t* w = reinterpret_cast<const std::uint32_t*>((is_beta ? w_beta : w_alpha) + (std::size_t) r * n);
        auto lo = [](std::uint32_t u) { return sycl::bit_cast<float>(u << 16); };
        auto hi = [](std::uint32_t u) { return sycl::bit_cast<float>(u & 0xffff0000u); };
        float acc = 0.0f;
        for (int j = lane; j < n / 8; j += 32) {
            const std::uint32_t w0 = w[j * 4], w1 = w[j * 4 + 1], w2 = w[j * 4 + 2], w3 = w[j * 4 + 3];
            const float* xa = x + j * 8;
            acc = sycl::fma(lo(w0), xa[0], acc); acc = sycl::fma(hi(w0), xa[1], acc);
            acc = sycl::fma(lo(w1), xa[2], acc); acc = sycl::fma(hi(w1), xa[3], acc);
            acc = sycl::fma(lo(w2), xa[4], acc); acc = sycl::fma(hi(w2), xa[5], acc);
            acc = sycl::fma(lo(w3), xa[6], acc); acc = sycl::fma(hi(w3), xa[7], acc);
        }
        acc = detail::warp_sum(sg, acc);
        if (lane != 0) return;
        if (is_beta) {
            beta[r] = 1.0f / (1.0f + sycl::exp(-acc));
        } else {
            const float v = acc + dt[r];
            const float sp = v > 20.0f ? v : sycl::log1p(sycl::exp(v));
            gate[r] = sp * ssm_a[r];
        }
    });
}

inline sycl::event fused_gdn_step_norm(sycl::queue& q, float* state, const float* query, const float* k, const float* v,
                                       const float* gate, const float* beta, const float* z, const float* gamma,
                                       float eps, float* y, int h_k, int h_v, bool silu) {
    constexpr int S = 128;
    constexpr int RG = 4;
    constexpr int RPG = S / RG;
    constexpr int WARP = 32;
    return q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> sk(sycl::range<1>(S), hd);
        sycl::local_accessor<float, 1> sq(sycl::range<1>(S), hd);
        sycl::local_accessor<float, 1> red(sycl::range<1>(RG * S), hd);
        sycl::local_accessor<float, 1> wsum(sycl::range<1>(S * RG / WARP), hd);
        hd.parallel_for(sycl::nd_range<1>((std::size_t) h_v * S * RG, S * RG),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int head = (int) it.get_group(0);
            const int tid = (int) it.get_local_id(0);
            const int col = tid % S, rg = tid / S;
            const int qh = head % h_k;
            if (tid < S) { sk[tid] = k[qh * S + tid]; sq[tid] = query[qh * S + tid]; }
            float s[RPG];
            float* base = state + ((std::size_t) (rg * RPG) * h_v + head) * S + col;
            const std::size_t row_stride = (std::size_t) h_v * S;
            for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
            sycl::group_barrier(it.get_group());
            const float g = sycl::exp(gate[head]);
            float kv = 0.0f;
            for (int r = 0; r < RPG; ++r) kv = sycl::fma(s[r], sk[rg * RPG + r], kv);
            red[rg * S + col] = kv;
            sycl::group_barrier(it.get_group());
            const float kv_col = red[col] + red[S + col] + red[2 * S + col] + red[3 * S + col];
            const float delta = (v[head * S + col] - g * kv_col) * beta[head];
            float o = 0.0f;
            for (int r = 0; r < RPG; ++r) {
                s[r] = sycl::fma(g, s[r], sk[rg * RPG + r] * delta);
                o = sycl::fma(s[r], sq[rg * RPG + r], o);
                base[r * row_stride] = s[r];
            }
            sycl::group_barrier(it.get_group());
            red[rg * S + col] = o;
            sycl::group_barrier(it.get_group());
            float oc = 0.0f, sq_part = 0.0f;
            if (rg == 0) {
                oc = (red[col] + red[S + col] + red[2 * S + col] + red[3 * S + col]) * sycl::rsqrt((float) S);
                sq_part = oc * oc;
            }
            sq_part = detail::warp_sum(sg, sq_part);
            if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
            sycl::group_barrier(it.get_group());
            if (rg == 0) {
                const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
                const float scale = sycl::rsqrt(ss / (float) S + eps);
                const float zz = z[head * S + col];
                const float gz = 1.0f / (1.0f + sycl::exp(-zz));
                y[head * S + col] = oc * scale * gamma[col] * (silu ? zz * gz : gz);
            }
        });
    });
}

// --- Native GDN step kernels ---

inline sycl::event native_gdn_step(sycl::queue& q, float* state, const float* query, const float* k, const float* v,
                                   const float* gate, const float* beta, float* output,
                                   std::int64_t h_k_in, std::int64_t h_v_in) {
    constexpr int S = 128;
    constexpr int WARP = 32;
    constexpr int COLS = 4;
    const float scale = 1.0f / sycl::sqrt(float(S));
    const int h_k = int(h_k_in), h_v = int(h_v_in);
    return q.parallel_for(sycl::nd_range<2>({std::size_t(h_v), std::size_t(S) * WARP}, {1, std::size_t(COLS) * WARP}),
                          [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int head = int(it.get_group(0));
        const int lane = int(sg.get_local_linear_id());
        const int col = int(it.get_group(1)) * COLS + int(sg.get_group_linear_id());
        const int q_head = head % h_k;
        float s_shard[4], k_reg[4], q_reg[4];
        for (int r = 0; r < 4; ++r) {
            const int i = r * 32 + lane;
            s_shard[r] = state[(std::size_t(i) * h_v + head) * S + col];
            k_reg[r] = k[q_head * S + i];
            q_reg[r] = query[q_head * S + i];
        }
        const float g_val = sycl::exp(gate[head]);
        float kv_shard = 0.0f;
        for (int r = 0; r < 4; ++r) kv_shard += s_shard[r] * k_reg[r];
        const float kv_col = detail::warp_sum(sg, kv_shard);
        const float delta_col = (v[head * S + col] - g_val * kv_col) * beta[head];
        float attn_partial = 0.0f;
        for (int r = 0; r < 4; ++r) {
            s_shard[r] = g_val * s_shard[r] + k_reg[r] * delta_col;
            attn_partial += s_shard[r] * q_reg[r];
        }
        const float attn_col = detail::warp_sum(sg, attn_partial);
        if (lane == 0) output[head * S + col] = attn_col * scale;
        for (int r = 0; r < 4; ++r) {
            const int i = r * 32 + lane;
            state[(std::size_t(i) * h_v + head) * S + col] = s_shard[r];
        }
    });
}

inline sycl::event native_gdn_step_rows(sycl::queue& q, float* state, const float* h, std::int64_t h_stride,
                                        const float* gate, const float* beta, float* output, std::int64_t out_stride,
                                        int T, float* const* snaps, int n_snaps,
                                        std::int64_t h_k_in, std::int64_t h_v_in) {
    constexpr int S = 128;
    constexpr int WARP = 32;
    constexpr int RG = 4;
    constexpr int R = S / RG;
    Snaps sn{};
    for (int i = 0; i < n_snaps; ++i) sn.p[i] = snaps[i];
    const float scale = 1.0f / sycl::sqrt(float(S));
    const int h_k = int(h_k_in), h_v = int(h_v_in);
    return q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> part(sycl::range<1>(std::size_t(RG) * WARP), cgh);
        cgh.parallel_for(sycl::nd_range<2>({std::size_t(h_v), std::size_t(S / WARP) * RG * WARP},
                                           {1, std::size_t(RG) * WARP}),
                         [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
            const int head = int(it.get_group(0));
            const int lane = int(it.get_local_id(1)) % WARP, rg = int(it.get_local_id(1)) / WARP;
            const int col = int(it.get_group(1)) * WARP + lane;
            const int q_head = head % h_k;
            const std::size_t row0 = std::size_t(rg) * R;
            auto at = [&](int i) { return ((row0 + std::size_t(i)) * h_v + head) * S + col; };
            float s[R];
#pragma unroll
            for (int i = 0; i < R; ++i) s[i] = state[at(i)];
            for (int t = 0; t < T; ++t) {
                const float* ht = h + t * h_stride;
                const float* q_ptr = ht + std::int64_t(q_head) * S + row0;
                const float* k_ptr = ht + std::int64_t(h_k + q_head) * S + row0;
                const float v = ht[std::int64_t(2 * h_k + head) * S + col];
                const float g_val = sycl::exp(gate[std::int64_t(t) * h_v + head]);
                float kv = 0.0f;
#pragma unroll
                for (int i = 0; i < R; ++i) kv += s[i] * k_ptr[i];
                part[rg * WARP + lane] = kv;
                sycl::group_barrier(it.get_group());
                kv = 0.0f;
                for (int r = 0; r < RG; ++r) kv += part[r * WARP + lane];
                const float delta = (v - g_val * kv) * beta[std::int64_t(t) * h_v + head];
                float attn = 0.0f;
#pragma unroll
                for (int i = 0; i < R; ++i) {
                    s[i] = g_val * s[i] + k_ptr[i] * delta;
                    attn += s[i] * q_ptr[i];
                }
                sycl::group_barrier(it.get_group());
                part[rg * WARP + lane] = attn;
                sycl::group_barrier(it.get_group());
                if (rg == 0) {
                    attn = 0.0f;
                    for (int r = 0; r < RG; ++r) attn += part[r * WARP + lane];
                    output[t * out_stride + std::int64_t(head) * S + col] = attn * scale;
                }
                sycl::group_barrier(it.get_group());
                if (t < n_snaps) {
                    float* d = sn.p[t];
#pragma unroll
                    for (int i = 0; i < R; ++i) d[at(i)] = s[i];
                }
            }
#pragma unroll
            for (int i = 0; i < R; ++i) state[at(i)] = s[i];
        });
    });
}

// --- Native GDN preprocessing & epilogue kernels ---

inline sycl::event native_gdn_conv_silu(sycl::queue& q, float* history, const float* input, const float* weights,
                                        float* raw_output, float* silu_output, std::int64_t channels) {
    return q.parallel_for(sycl::range<1>(std::size_t(channels)), [=](sycl::id<1> id) {
        const int c = int(id[0]);
        const float values[4] = {history[c * 3], history[c * 3 + 1], history[c * 3 + 2], input[c]};
        float sum = 0.0f;
        for (int tap = 0; tap < 4; ++tap) sum += values[tap] * weights[c * 4 + tap];
        sum = sum + 0.0f;
        raw_output[c] = sum;
        silu_output[c] = sum / (1.0f + sycl::exp(-sum));
        for (int tap = 0; tap < 3; ++tap) history[c * 3 + tap] = values[tap + 1];
    });
}

inline sycl::event native_gdn_l2_norm(sycl::queue& q, float* input, std::int64_t rows, float epsilon) {
    constexpr int S = 128;
    constexpr int WARP = detail::kWarp;
    constexpr int NORM_THREADS = detail::kNormThreads;
    const float eps = epsilon / S, scale_after = 1.0f / sycl::sqrt(float(S));
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sums(sycl::range<1>(WARP), h);
        h.parallel_for(sycl::nd_range<1>(std::size_t(rows) * NORM_THREADS, NORM_THREADS),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int col = int(it.get_local_id(0));
            float* row = input + it.get_group(0) * S;
            const float value = col < S ? row[col] : 0.0f;
            float partial = 0.0f;
            if (col < S) partial += value * value;
            partial = detail::norm_sum(it, partial, &sums[0]);
            const float scale = sycl::rsqrt(partial / S + eps);
            if (col < S) {
                const float normalized = scale * value;
                row[col] = sycl::fma(normalized, scale_after, 0.0f);
            }
        });
    });
}

inline sycl::event native_gdn_beta_gate(sycl::queue& q, float* beta, std::int64_t heads) {
    return q.parallel_for(sycl::range<1>(std::size_t(heads)), [=](sycl::id<1> i) {
        beta[i] = detail::sigmoid_f(beta[i]);
    });
}

inline sycl::event native_gdn_gate(sycl::queue& q, const float* alpha, const float* dt, const float* ssm_a,
                                   float* gate, std::int64_t heads) {
    return q.parallel_for(sycl::range<1>(std::size_t(heads)), [=](sycl::id<1> i) {
        const float value = alpha[i] + dt[i];
        const float softplus = value > 20.0f ? value : sycl::log1p(sycl::exp(value));
        gate[i] = softplus * ssm_a[i];
    });
}

inline sycl::event native_gdn_out_norm(sycl::queue& q, const float* output, const float* z, const float* gamma,
                                       float* destination, std::int64_t heads, float epsilon, bool silu) {
    constexpr int S = 128;
    constexpr int WARP = detail::kWarp;
    constexpr int NORM_THREADS = detail::kNormThreads;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sums(sycl::range<1>(WARP), h);
        h.parallel_for(sycl::nd_range<1>(std::size_t(heads) * NORM_THREADS, NORM_THREADS),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int col = int(it.get_local_id(0));
            const std::size_t offset = it.get_group(0) * S;
            const float value = col < S ? output[offset + col] : 0.0f;
            float partial = 0.0f;
            if (col < S) partial += value * value;
            partial = detail::norm_sum(it, partial, &sums[0]);
            const float scale = sycl::rsqrt(partial / S + epsilon);
            if (col < S) {
                const float weighted = (scale * value) * gamma[col];
                const float zv = z[offset + col], gz = detail::sigmoid_f(zv);
                destination[offset + col] = weighted * (silu ? zv * gz : gz);
            }
        });
    });
}

}  // namespace own::gdn_step_b70
