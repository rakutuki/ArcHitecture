// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/qsa_core_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
#pragma once

#include <sycl/sycl.hpp>
#include "../../runtime/env_b70.hpp"

#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace own::m13_qsa {

inline bool own_on() {
    static const bool enabled = []() {
        const char* env = archi::env::get("ARCHI_M13_QSA_OWN");
        return !env || env[0] != '0';
    }();
    return enabled;
}

}  // namespace own::m13_qsa

namespace own::qsa_core_b70 {

inline constexpr int kStepPos = 0;
inline constexpr int kStepNKv = 1;
inline constexpr int kStepNBid = 2;
inline constexpr int kStepWidth = 3;
inline constexpr int kStepCount = 4;

inline constexpr int32_t kNativeFlashAttnSuccess = 0;
inline constexpr int32_t kNativeFlashAttnUnsupportedStep = 1;

struct Shapes {
    int64_t n_head = 0;
    int64_t n_head_kv = 0;
    int64_t head_dim = 0;
    int64_t n_rot = 0;
    int64_t idx_n_head = 0;
    int64_t idx_dim = 0;
    int64_t idx_block = 0;
    int64_t idx_top_k = 0;
    int64_t page_size = 0;
};

struct HostKvPools {
    uint16_t* k_pool = nullptr;
    uint16_t* v_pool = nullptr;
};

struct IndexerBuffers {
    float* tail = nullptr;
    float* dead = nullptr;
    float* pooled = nullptr;
    int32_t* block_pos = nullptr;
};

inline uint16_t f16_from_f32(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t rawexp = (x >> 23) & 0xFFu;
    int exp = (int) rawexp - 127 + 15;
    uint32_t man = x & 0x7FFFFFu;
    if (rawexp == 0xFFu) return (uint16_t) (sign | 0x7C00u | (man ? 0x200u : 0u));
    if (exp >= 31) return (uint16_t) (sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        man |= 0x800000u;
        const uint32_t sh = (uint32_t) (14 - exp);
        uint32_t h = (man >> sh) & 0x3FFu;
        const uint32_t rem = man & ((1u << sh) - 1u);
        if (rem > (1u << (sh - 1)) || (rem == (1u << (sh - 1)) && (h & 1u))) ++h;
        return (uint16_t) (sign | h);
    }
    uint16_t h = (uint16_t) (sign | ((uint32_t) exp << 10) | (man >> 13));
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return h;
}

inline float f32_from_f16(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t ex = (h >> 10) & 0x1Fu, man = h & 0x3FFu;
    uint32_t out;
    if (ex == 0) {
        if (man == 0) {
            out = sign;
        } else {
            uint32_t m = man;
            int s = 0;
            while ((m & 0x400u) == 0) { m <<= 1; ++s; }
            out = sign | ((uint32_t) (113 - s) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (ex == 31) {
        out = sign | 0x7F800000u | (man << 13);
    } else {
        out = sign | ((ex - 15 + 127) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

inline int mrope_pos(const int32_t* tab, int pos, int pair) {
    return tab ? (int) tab[(size_t) pos * 3 + pair % 3] : pos;
}

inline void rope_neox_pair(float a, float b, float c, float s, float& oa, float& ob) {
    oa = a * c - b * s;
    ob = a * s + b * c;
}

inline uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    uint32_t b;
    std::memcpy(&b, &v, 4);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

namespace detail {

inline constexpr int kThreads = 128;
inline constexpr int kWarp = 32;
inline constexpr int kTopkThreads = 256;

inline size_t grid_for(long long n, int threads) {
    return (size_t) ((n + threads - 1) / threads) * threads;
}

template <int Width>
inline float warp_sum(const sycl::sub_group& sg, float x) {
    for (int offset = Width / 2; offset; offset >>= 1) x += sycl::permute_group_by_xor(sg, x, offset);
    return x;
}

inline float warp_max(const sycl::sub_group& sg, float x) {
    for (int offset = 16; offset; offset >>= 1) x = sycl::fmax(x, sycl::permute_group_by_xor(sg, x, offset));
    return x;
}

}  // namespace detail

inline sycl::event kv_append_step(
    sycl::queue& q,
    uint16_t* k_pool, uint16_t* v_pool,
    const int32_t* page_table, const int32_t* step,
    const float* kcur, const float* vcur,
    const Shapes& s, HostKvPools hp = {}) {
    const long long n = s.n_head_kv * s.head_dim;
    const int kv_heads = (int) s.n_head_kv, head_dim = (int) s.head_dim, page_size = (int) s.page_size;
    const int32_t* table = page_table;
    return q.parallel_for(sycl::nd_range<1>(detail::grid_for(n, detail::kThreads), detail::kThreads),
                          [=](sycl::nd_item<1> it) {
        const long long pos = (long long) step[kStepPos];
        const int i = (int) it.get_global_id(0);
        if (i >= kv_heads * head_dim) return;
        const int h = i / head_dim, d = i - h * head_dim;
        const long long page = (long long) table[pos / page_size];
        if (page >= 0) {
            const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
            k_pool[row * head_dim + d] = f16_from_f32(kcur[i]);
            v_pool[row * head_dim + d] = f16_from_f32(vcur[i]);
        }
        if (hp.k_pool != nullptr) {
            const long long row = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
            hp.k_pool[row * head_dim + d] = f16_from_f32(kcur[i]);
            hp.v_pool[row * head_dim + d] = f16_from_f32(vcur[i]);
        }
    });
}

inline sycl::event kv_append_steps(
    sycl::queue& q,
    uint16_t* k_pool, uint16_t* v_pool,
    const int32_t* page_table, const int32_t* step, int step_stride,
    const float* kcur, const float* vcur, int cur_stride, int n_tok,
    const Shapes& s) {
    if (n_tok <= 0) return sycl::event{};
    const long long per = s.n_head_kv * s.head_dim, n = per * n_tok;
    const int head_dim = (int) s.head_dim, kv_heads = (int) s.n_head_kv, page_size = (int) s.page_size;
    const int32_t* table = page_table;
    return q.parallel_for(sycl::nd_range<1>(detail::grid_for(n, detail::kThreads), detail::kThreads),
                          [=](sycl::nd_item<1> it) {
        const long long g = (long long) it.get_global_id(0);
        if (g >= n) return;
        const int t = (int) (g / per), i = (int) (g - (long long) t * per);
        const long long pos = (long long) step[(long long) t * step_stride + kStepPos];
        const int h = i / head_dim, d = i - h * head_dim;
        const long long page = (long long) table[pos / page_size];
        if (page >= 0) {
            const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
            k_pool[row * head_dim + d] = f16_from_f32(kcur[(long long) t * cur_stride + i]);
            v_pool[row * head_dim + d] = f16_from_f32(vcur[(long long) t * cur_stride + i]);
        }
    });
}

inline sycl::event qsa_index_step(
    sycl::queue& q, bool has_fp64,
    const float* pooled, const float* q_idx, const float* bias,
    const Shapes& s, const int32_t* step, int64_t max_blocks,
    float* cell_scores) {
    const int threads = detail::kWarp * (int) s.idx_n_head;
    const int idx_n_head = (int) s.idx_n_head, idx_dim = (int) s.idx_dim;
    const long long r = s.idx_block;
    auto launch = [&](auto zero) {
        using D = decltype(zero);
        return q.submit([&](sycl::handler& hd) {
            sycl::local_accessor<D, 1> s_dot(sycl::range<1>(32), hd);
            hd.parallel_for(sycl::nd_range<1>((size_t) max_blocks * threads, threads),
                            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const long long n_bid = (long long) step[kStepNBid];
                const long long n_kv = (long long) step[kStepNKv];
                const long long b = (long long) it.get_group(0);
                if (b > n_bid) return;
                const sycl::sub_group sg = it.get_sub_group();
                const int wid = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
                if (wid == 0) s_dot[lane] = (D) 0;
                sycl::group_barrier(it.get_group());
                D acc = (D) 0;
                for (int d = lane; d < idx_dim; d += detail::kWarp)
                    acc = acc + (D) pooled[(size_t) b * idx_dim + d] * (D) q_idx[(size_t) wid * idx_dim + d];
                for (int o = 16; o > 0; o >>= 1) acc = acc + sycl::permute_group_by_xor(sg, acc, o);
                if (lane == 0) s_dot[wid] = acc;
                sycl::group_barrier(it.get_group());
                if (it.get_local_id(0) != 0) return;
                D score = (D) 0;
                for (int h = 0; h < idx_n_head; ++h) score += (s_dot[h] > (D) 0) ? s_dot[h] : (D) 0;
                if (bias != nullptr) score += (D) bias[b];
                long long lo = b * r, hi = lo + r;
                if (b == n_bid) hi = n_kv;
                if (hi > n_kv) hi = n_kv;
                float sc = (float) score;
                if (b == n_bid && n_kv % r != 0) sc += 1e9f;
                for (long long j = lo; j < hi; ++j) cell_scores[j] = sc;
            });
        });
    };
    return has_fp64 ? launch(0.0) : launch(0.0f);
}

inline sycl::event topk_512_step(
    sycl::queue& q,
    const float* cell_scores, const int32_t* step, int32_t* ids) {
    const float* scores = cell_scores;
    int32_t* out_ids = ids;
    return q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<int, 1> s_a(sycl::range<1>(detail::kTopkThreads), hd);
        sycl::local_accessor<int, 1> s_b(sycl::range<1>(detail::kTopkThreads), hd);
        sycl::local_accessor<long long, 1> s_cgt(sycl::range<1>(1), hd);
        hd.parallel_for(sycl::nd_range<1>(detail::kTopkThreads, detail::kTopkThreads), [=](sycl::nd_item<1> it) {
            const auto g = it.get_group();
            const long long n_kv = (long long) step[kStepNKv];
            const long long width = (long long) step[kStepWidth];
            const int t = (int) it.get_local_id(0);
            const long long chunk = (n_kv + detail::kTopkThreads - 1) / detail::kTopkThreads;
            const long long lo = (long long) t * chunk;
            long long hi = lo + chunk;
            if (hi > n_kv) hi = n_kv;

            uint32_t v = 0u;
            for (int bit = 31; bit >= 0; --bit) {
                const uint32_t cand = v | (1u << bit);
                int c = 0;
                for (long long j = lo; j < hi; ++j) if (order_key(scores[j]) >= cand) ++c;
                s_a[t] = c;
                sycl::group_barrier(g);
                for (int sh = detail::kTopkThreads / 2; sh > 0; sh >>= 1) {
                    if (t < sh) s_a[t] += s_a[t + sh];
                    sycl::group_barrier(g);
                }
                const int tot = s_a[0];
                sycl::group_barrier(g);
                if (tot >= (int) width) v = cand;
            }
            const uint32_t thr = v;

            int gt = 0, eq = 0;
            for (long long j = lo; j < hi; ++j) {
                const uint32_t k = order_key(scores[j]);
                if (k > thr) ++gt;
                else if (k == thr) ++eq;
            }
            s_a[t] = gt;
            s_b[t] = eq;
            sycl::group_barrier(g);
            if (t == 0) {
                long long ag = 0, ae = 0;
                for (int i = 0; i < detail::kTopkThreads; ++i) {
                    const int gg = s_a[i], ee = s_b[i];
                    s_a[i] = (int) ag;
                    s_b[i] = (int) ae;
                    ag += gg;
                    ae += ee;
                }
                s_cgt[0] = ag;
            }
            sycl::group_barrier(g);
            const long long off_eq = s_b[t];
            const long long eq_budget = width - s_cgt[0];

            int sel = 0;
            {
                long long ee = off_eq;
                for (long long j = lo; j < hi; ++j) {
                    const uint32_t k = order_key(scores[j]);
                    if (k > thr) ++sel;
                    else if (k == thr && ee < eq_budget) { ++sel; ++ee; }
                }
            }
            s_a[t] = sel;
            sycl::group_barrier(g);
            if (t == 0) {
                long long a = 0;
                for (int i = 0; i < detail::kTopkThreads; ++i) {
                    const int c = s_a[i];
                    s_a[i] = (int) a;
                    a += c;
                }
            }
            sycl::group_barrier(g);

            long long w = s_a[t];
            long long ee = off_eq;
            for (long long j = lo; j < hi; ++j) {
                const uint32_t k = order_key(scores[j]);
                if (k > thr) out_ids[w++] = (int) j;
                else if (k == thr && ee < eq_budget) { ++ee; out_ids[w++] = (int) j; }
            }
        });
    });
}

inline sycl::event kv_gather_step(
    sycl::queue& q,
    const uint16_t* k_pool, const uint16_t* v_pool,
    const int32_t* page_table, const int32_t* ids,
    const int32_t* step, int64_t max_ids, const Shapes& s,
    uint16_t* k_scratch, uint16_t* v_scratch) {
    if (max_ids <= 0) return sycl::event{};
    const long long cap_total = max_ids * s.n_head_kv * (s.head_dim / 4);
    const int kv_heads = (int) s.n_head_kv, head_dim = (int) s.head_dim, page_size = (int) s.page_size;
    const int32_t* table = page_table;
    const auto* kp = reinterpret_cast<const uint64_t*>(k_pool);
    const auto* vp = reinterpret_cast<const uint64_t*>(v_pool);
    auto* ks = reinterpret_cast<uint64_t*>(k_scratch);
    auto* vs = reinterpret_cast<uint64_t*>(v_scratch);
    return q.parallel_for(sycl::nd_range<1>(detail::grid_for(cap_total, 256), 256), [=](sycl::nd_item<1> it) {
        const long long n_ids = (long long) step[kStepWidth];
        const int per = head_dim / 4;
        const long long total = n_ids * kv_heads * per;
        const long long i = (long long) it.get_global_id(0);
        if (i >= total) return;
        const long long id = i / (kv_heads * (long long) per);
        const int rem = (int) (i % (kv_heads * (long long) per));
        const int h = rem / per, w = rem - h * per;
        const int cell = ids[id];
        const long long page = (long long) table[cell / page_size];
        const long long src = ((page * kv_heads + h) * page_size + (cell % page_size)) * (long long) per + w;
        const long long dst = (id * kv_heads + h) * (long long) per + w;
        ks[dst] = kp[src];
        vs[dst] = vp[src];
    });
}

inline sycl::event qsa_attend_step(
    sycl::queue& q,
    const float* qv, const uint16_t* k_scratch, const uint16_t* v_scratch,
    const int32_t* step, int64_t max_ids, const Shapes& s,
    float* attn, float* weights) {
    const int n_head = (int) s.n_head, n_head_kv = (int) s.n_head_kv, head_dim = (int) s.head_dim;
    return q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> s_w(sycl::range<1>((size_t) max_ids + 32), hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) n_head * head_dim, head_dim),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const auto g = it.get_group();
            const sycl::sub_group sg = it.get_sub_group();
            const long long n_ids = (long long) step[kStepWidth];
            const int h = (int) it.get_group(0);
            const int d = (int) it.get_local_id(0);
            const int bdim = head_dim;
            if (n_ids == 0) {
                for (int i = d; i < head_dim; i += bdim) attn[(size_t) h * head_dim + i] = 0.0f;
                return;
            }
            const int kv = h / (n_head / n_head_kv);
            const float scale = 1.0f / sycl::sqrt((float) head_dim);
            const int lane = (int) sg.get_local_linear_id(), wid = (int) sg.get_group_linear_id();
            const int nwarp = (bdim + detail::kWarp - 1) / detail::kWarp;
            auto red = [&](int i) -> float& { return s_w[i]; };
            auto w = [&](long long j) -> float& { return s_w[32 + j]; };

            for (long long j = d; j < n_ids; j += bdim) {
                const uint16_t* krow = k_scratch + (j * n_head_kv + kv) * head_dim;
                float acc = 0.0f;
                for (int i = 0; i < head_dim; ++i) acc += f32_from_f16(krow[i]) * qv[(size_t) h * head_dim + i];
                w(j) = acc * scale;
            }
            sycl::group_barrier(g);

            float mx = -FLT_MAX;
            for (long long j = d; j < n_ids; j += bdim) mx = sycl::fmax(mx, w(j));
            for (int o = 16; o > 0; o >>= 1) mx = sycl::fmax(mx, sycl::permute_group_by_xor(sg, mx, o));
            if (lane == 0) red(wid) = mx;
            sycl::group_barrier(g);
            if (wid == 0) {
                mx = (lane < nwarp) ? red(lane) : -FLT_MAX;
                for (int o = 16; o > 0; o >>= 1) mx = sycl::fmax(mx, sycl::permute_group_by_xor(sg, mx, o));
                if (lane == 0) red(0) = mx;
            }
            sycl::group_barrier(g);
            mx = red(0);
            sycl::group_barrier(g);

            float sum = 0.0f;
            for (long long j = d; j < n_ids; j += bdim) {
                const float ex = sycl::exp(w(j) - mx);
                w(j) = ex;
                sum += ex;
            }
            for (int o = 16; o > 0; o >>= 1) sum += sycl::permute_group_by_xor(sg, sum, o);
            if (lane == 0) red(wid) = sum;
            sycl::group_barrier(g);
            if (wid == 0) {
                sum = (lane < nwarp) ? red(lane) : 0.0f;
                for (int o = 16; o > 0; o >>= 1) sum += sycl::permute_group_by_xor(sg, sum, o);
                if (lane == 0) red(0) = 1.0f / sum;
            }
            sycl::group_barrier(g);
            const float inv = red(0);
            sycl::group_barrier(g);

            float acc = 0.0f;
            for (long long j = 0; j < n_ids; ++j)
                acc += (w(j) * inv) * f32_from_f16(v_scratch[(j * n_head_kv + kv) * head_dim + d]);
            attn[(size_t) h * head_dim + d] = acc;
            if (weights != nullptr)
                for (long long j = d; j < n_ids; j += bdim) weights[(size_t) h * n_ids + j] = w(j) * inv;
        });
    });
}

inline sycl::event indexer_key_append(
    sycl::queue& q, bool has_fp64,
    const float* raw, const int32_t* pos_dev, int32_t pos_base,
    const float* w_k_norm, float eps,
    const IndexerBuffers& b, const Shapes& s,
    const float* cos_tab, const float* sin_tab, const int32_t* mtab) {
    const int idx_dim = (int) s.idx_dim, r = (int) s.idx_block, n_rot = (int) s.n_rot;
    float* tail = b.tail;
    float* dead = b.dead;
    float* pooled = b.pooled;
    int32_t* block_pos = b.block_pos;
    auto launch = [&](auto zero) {
        using D = decltype(zero);
        return q.submit([&](sycl::handler& hd) {
            sycl::local_accessor<D, 1> s_mean(sycl::range<1>((size_t) idx_dim), hd);
            hd.parallel_for(sycl::nd_range<1>((size_t) idx_dim, (size_t) idx_dim), [=](sycl::nd_item<1> it) {
                const auto g = it.get_group();
                const int d = (int) it.get_local_id(0);
                const int pos = (int) pos_dev[0];
                const int slot = pos % r;

                if (slot < r - 1) tail[(size_t) slot * idx_dim + d] = raw[d];

                if (pos == 0) {
                    const D p = (D) raw[d];
                    D ss = (D) 0;
                    for (int i = 0; i < idx_dim; ++i) {
                        const D v = (D) raw[i];
                        ss = ss + v * v;
                    }
                    const D inv = (D) 1 / sycl::sqrt(ss / (D) idx_dim + (D) eps);
                    dead[d] = (float) (p * inv * (D) w_k_norm[d]);
                    if (d < n_rot) dead[d] *= cos_tab[d % (n_rot / 2)];
                    pooled[d] = dead[d];
                }

                if (slot != r - 1) return;
                sycl::group_barrier(g);

                D m = (D) 0;
                for (int j = 0; j < r - 1; ++j) m = m + (D) tail[(size_t) j * idx_dim + d];
                m = m + (D) raw[d];
                m = m / (D) r;
                s_mean[d] = m;
                sycl::group_barrier(g);

                D ss = (D) 0;
                for (int i = 0; i < idx_dim; ++i) ss = ss + s_mean[i] * s_mean[i];
                const D inv = (D) 1 / sycl::sqrt(ss / (D) idx_dim + (D) eps);

                const int bl = pos / r;
                pooled[(size_t) bl * idx_dim + d] = (float) (m * inv * (D) w_k_norm[d]);
                pooled[(size_t) (bl + 1) * idx_dim + d] = dead[d];
                if (d == 0) *block_pos = (int32_t) (pos_base + bl * r);
                sycl::group_barrier(g);

                const int half = n_rot / 2;
                if (d < half) {
                    float* row = pooled + (size_t) bl * idx_dim;
                    const size_t toff = (size_t) mrope_pos(mtab, pos_base + bl * r, d) * half;
                    rope_neox_pair(row[d], row[half + d], cos_tab[toff + d], sin_tab[toff + d], row[d], row[half + d]);
                }
            });
        });
    };
    return has_fp64 ? launch(0.0) : launch(0.0f);
}

inline sycl::event qsa_gate_apply_f32(
    sycl::queue& q, bool has_fp64,
    const float* attn, const float* q_full,
    const Shapes& s, float* out) {
    const long long n = s.n_head * s.head_dim;
    const int head_dim = (int) s.head_dim;
    auto launch = [&](auto zero) {
        using D = decltype(zero);
        return q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
            const long long i = (long long) id[0];
            const int h = (int) (i / head_dim), d = (int) (i % head_dim);
            const D gv = (D) q_full[((size_t) h * 2 * head_dim) + head_dim + d];
            const D sig = (D) 1 / ((D) 1 + sycl::exp(-gv));
            out[i] = (float) ((D) attn[i] * sig);
        });
    };
    return has_fp64 ? launch(0.0) : launch(0.0f);
}

inline sycl::event qsa_gate_apply(
    sycl::queue& q, bool has_fp64,
    const float* attn, const float* q_full,
    const Shapes& s, uint16_t* out) {
    const long long n = s.n_head * s.head_dim;
    const int head_dim = (int) s.head_dim;
    auto launch = [&](auto zero) {
        using D = decltype(zero);
        return q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
            const long long i = (long long) id[0];
            const int h = (int) (i / head_dim), d = (int) (i % head_dim);
            const D gv = (D) q_full[((size_t) h * 2 * head_dim) + head_dim + d];
            const D sig = (D) 1 / ((D) 1 + sycl::exp(-gv));
            out[i] = f16_from_f32((float) ((D) attn[i] * sig));
        });
    };
    return has_fp64 ? launch(0.0) : launch(0.0f);
}

inline sycl::event native_flash_attn_short_step(
    sycl::queue& q,
    const float* qv, const uint16_t* k, const uint16_t* v,
    const int32_t* step, int max_context,
    float* out, int32_t* status, const uint16_t* mask) {
    constexpr int padded_length = 256;
    constexpr float scale = 0.0625f;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> tile(sycl::range<1>(4 * 4 * 256), h);
        sycl::local_accessor<float, 1> max_shared(sycl::range<1>(32), h);
        sycl::local_accessor<float, 1> sum_shared(sycl::range<1>(32), h);
        h.parallel_for(sycl::nd_range<1>(16 * 128, 128),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int tid = int(it.get_local_id(0)), lane = tid % 32, warp = tid / 32;
            const int head = int(it.get_group(0)), kv = head / 8;   // 16 query heads over 2 KV heads: 8 a KV head
            const int width = step[kStepWidth], nkv = step[kStepNKv];
            const bool valid = width >= 1 && width <= max_context && nkv == width &&
                               step[kStepPos] == width - 1 && step[kStepNBid] == width / 4;
            if (head == 0 && tid == 0) *status = valid ? kNativeFlashAttnSuccess : kNativeFlashAttnUnsupportedStep;
            if (!valid) {
                out[head * 256 + tid] = std::numeric_limits<float>::quiet_NaN();
                out[head * 256 + tid + 128] = std::numeric_limits<float>::quiet_NaN();
                return;
            }
            float qx[16], qy[16], vx[16] = {}, vy[16] = {};
            float maximum = -FLT_MAX / 2.0f, sum = 0.0f;
            for (int i0 = 0; i0 < 128; i0 += 32) {
                const int i = i0 + (lane % 8) * 4;
                for (int j = 0; j < 4; ++j) {
                    const int d = 2 * (i + j);
                    qx[i0 / 8 + j] = qv[head * 256 + d] * scale;
                    qy[i0 / 8 + j] = qv[head * 256 + d + 1] * scale;
                }
            }
            for (int base = 0; base < padded_length; base += 128) {
                float score = 0.0f, next_max = maximum;
                for (int row = 0; row < 8; ++row) {
                    const int cell = base + warp * 32 + (lane & ~7) + row;
                    float dot = 0.0f;
                    for (int i0 = 0; i0 < 128; i0 += 32) {
                        const int i = i0 + (lane % 8) * 4;
                        for (int j = 0; j < 4; ++j) {
                            const int d = 2 * (i + j);
                            const float a = cell < width ? f32_from_f16(k[(cell * 2 + kv) * 256 + d]) : 0.0f;
                            const float b = cell < width ? f32_from_f16(k[(cell * 2 + kv) * 256 + d + 1]) : 0.0f;
                            dot += a * qx[i0 / 8 + j];
                            dot += b * qy[i0 / 8 + j];
                        }
                    }
                    dot = detail::warp_sum<8>(sg, dot);
                    dot += cell < width ? (mask ? f32_from_f16(mask[cell]) : 0.0f) : -std::numeric_limits<float>::infinity();
                    next_max = sycl::fmax(next_max, dot + (3.0f * 0.6931f));
                    if (lane % 8 == row) score = dot;
                }
                for (int offset = 8; offset < 32; offset <<= 1)
                    next_max = sycl::fmax(next_max, sycl::permute_group_by_xor(sg, next_max, offset));
                const float rescale = sycl::exp(maximum - next_max);
                maximum = next_max;
                score = sycl::exp(score - maximum);
                sum = sum * rescale + score;
                tile[tid] = score;
                sycl::group_barrier(sg);
                for (int k0 = 0; k0 < 32; k0 += 4) {
                    const int local = warp * 32 + k0 + lane / 8, cell = base + local;
                    const float weight = tile[local];
                    for (int i0 = 0; i0 < 128; i0 += 32) {
                        const int i = i0 + (lane % 8) * 4;
                        for (int j = 0; j < 4; ++j) {
                            const int d = 2 * (i + j);
                            const float a = cell < width ? f32_from_f16(v[(cell * 2 + kv) * 256 + d]) : 0.0f;
                            const float b = cell < width ? f32_from_f16(v[(cell * 2 + kv) * 256 + d + 1]) : 0.0f;
                            if (k0 == 0) {
                                vx[i0 / 8 + j] = sycl::fma(rescale, vx[i0 / 8 + j], a * weight);
                                vy[i0 / 8 + j] = sycl::fma(rescale, vy[i0 / 8 + j], b * weight);
                            } else {
                                vx[i0 / 8 + j] = sycl::fma(a, weight, vx[i0 / 8 + j]);
                                vy[i0 / 8 + j] = sycl::fma(b, weight, vy[i0 / 8 + j]);
                            }
                        }
                    }
                }
                sycl::group_barrier(sg);
            }
            if (warp == 0) { max_shared[lane] = -FLT_MAX / 2.0f; sum_shared[lane] = 0.0f; }
            sycl::group_barrier(it.get_group());
            if (lane == 0) max_shared[warp] = maximum;
            sycl::group_barrier(it.get_group());
            const float global_max = detail::warp_max(sg, max_shared[lane]);
            const float rescale = sycl::exp(maximum - global_max);
            for (int i = 0; i < 16; ++i) {
                vx[i] = vx[i] * rescale;
                vy[i] = vy[i] * rescale;
            }
            for (int i0 = 0; i0 < 128; i0 += 32) {
                const int start = warp * 4 * 256 + (lane / 8) * 256 + 2 * (i0 + (lane % 8) * 4);
                for (int j = 0; j < 4; ++j) {
                    tile[start + 2 * j] = vx[i0 / 8 + j];
                    tile[start + 2 * j + 1] = vy[i0 / 8 + j];
                }
            }
            sum *= rescale;
            sum = detail::warp_sum<32>(sg, sum);
            if (lane == 0) sum_shared[warp] = sum;
            sycl::group_barrier(it.get_group());
            sum = detail::warp_sum<32>(sg, sum_shared[lane]);
            for (int i0 = 0; i0 < 256; i0 += 128) {
                float result = 0.0f;
                for (int w = 0; w < 4; ++w)
                    for (int group = 0; group < 4; ++group) result += tile[w * 4 * 256 + group * 256 + i0 + tid];
                out[head * 256 + i0 + tid] = result / sum;
            }
        });
    });
}

}  // namespace own::qsa_core_b70
