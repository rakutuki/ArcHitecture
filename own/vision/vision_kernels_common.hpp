// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/vision/vision_kernels_common.hpp - ArcHitecture-H: the non-SIMD part of the vision tower's CPU kernels: resident
// thread pool, FP16 conversion, Q8_0 activation quantiser, LayerNorm / GELU / 2D RoPE, and the two "drivers"
// (linear_forward_driver / mhsa_full_forward_driver) that validate arguments, prepare buffers and call a per-ISA
// kernel through a function pointer.  Header-only.  Never compiled with AVX-512 flags except in a build that is
// AVX-512 as a whole (zen5-b70-native).
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

#include "vision_parfor.hpp"

#if defined(__AVX512F__) || defined(__AVX2__) || defined(__F16C__)
#include <immintrin.h>
#endif

namespace archi::vision {

// ---- thread pool -------------------------------------------------------------------------------------------
class ThreadPool {
public:
    explicit ThreadPool(int n_threads) : n_(std::max(1, n_threads)) {
        for (int i = 1; i < n_; ++i) workers_.emplace_back([this] { worker_loop(); });
    }
    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : workers_) t.join();
    }
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int size() const { return n_; }

    // fn(int64_t index) for every index in [begin, end).  The first exception thrown by fn is rethrown here.
    template <class Fn> void parallel_for(int64_t begin, int64_t end, Fn&& fn) {
        if (end <= begin) return;
        if (n_ <= 1 || in_job_() || end - begin == 1) {
            for (int64_t i = begin; i < end; ++i) fn(i);
            return;
        }
        std::lock_guard<std::mutex> call_lock(call_m_);
        std::function<void(int64_t)> f = [&fn](int64_t i) { fn(i); };
        {
            std::lock_guard<std::mutex> lk(m_);
            job_ = &f;
            end_ = end;
            grain_ = std::max<int64_t>(1, (end - begin) / ((int64_t)n_ * 8));
            next_.store(begin);
            err_ = nullptr;
            active_ = n_ - 1;
            ++gen_;
        }
        cv_.notify_all();
        run_chunks();
        std::unique_lock<std::mutex> lk(m_);
        done_cv_.wait(lk, [this] { return active_ == 0; });
        job_ = nullptr;
        if (err_) {
            std::exception_ptr e = err_;
            err_ = nullptr;
            std::rethrow_exception(e);
        }
    }

private:
    static bool& in_job_() {
        static thread_local bool v = false;
        return v;
    }
    void run_chunks() {
        in_job_() = true;
        try {
            for (;;) {
                const int64_t b = next_.fetch_add(grain_);
                if (b >= end_) break;
                const int64_t e = std::min(end_, b + grain_);
                for (int64_t i = b; i < e; ++i) (*job_)(i);
            }
        } catch (...) {
            std::lock_guard<std::mutex> lk(m_);
            if (!err_) err_ = std::current_exception();
            next_.store(end_); // stop handing out work
        }
        in_job_() = false;
    }
    void worker_loop() {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [&] { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
            }
            run_chunks();
            {
                std::lock_guard<std::mutex> lk(m_);
                --active_;
            }
            done_cv_.notify_all();
        }
    }

    int n_;
    std::vector<std::thread> workers_;
    std::mutex m_, call_m_;
    std::condition_variable cv_, done_cv_;
    uint64_t gen_ = 0;
    bool stop_ = false;
    const std::function<void(int64_t)>* job_ = nullptr;
    int64_t end_ = 0, grain_ = 1;
    std::atomic<int64_t> next_{0};
    int active_ = 0;
    std::exception_ptr err_;
};

// The pool as a type-erased handle for the per-ISA kernels.
inline ParForRef make_parfor(ThreadPool& pool) {
    ParForRef r;
    r.ctx = &pool;
    r.run = [](void* ctx, int64_t b, int64_t e, void (*body)(void*, int64_t), void* bctx) {
        static_cast<ThreadPool*>(ctx)->parallel_for(b, e, [&](int64_t i) { body(bctx, i); });
    };
    return r;
}

// ---- FP16 ----------------------------------------------------------------------------------------------------
inline float fp16_to_fp32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, bits;
    if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {
            int32_t ee = 1;
            while (!(m & 0x400u)) {
                m <<= 1;
                --ee;
            }
            m &= 0x3FFu;
            bits = s | ((uint32_t)(ee + 112) << 23) | (m << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
#endif
}

namespace detail {
// Activations are quantised on the fly like the reference engine does: per 32-element block
//   d = amax / 127, qs = round_half_away(x * 127 / amax) in [-127, 127]  (stored biased as qu = qs + 128).
// Block layout of the activation workspace: { float d; uint8 qu[32] } = 36 bytes.  Weights: { fp16 d; int8 qs[32] }.
// Every tier computes the exact integer dot  sum(qs_x * qs_w)  per block and then  acc += isum * (d_x * d_w).
constexpr int kQ8xBlockBytes = 36;

inline int round_half_away(float v) { // |v| <= 127.0001; identical to std::lround for such values
    v = std::min(127.0f, std::max(-127.0f, v));
    int r = (int)v;
    const float f = v - (float)r;
    if (f >= 0.5f) ++r;
    else if (f <= -0.5f) --r;
    return r;
}

inline void quantize_row_q8x(const float* x, int64_t n_blocks, uint8_t* dst) {
    for (int64_t b = 0; b < n_blocks; ++b) {
        const float* xb = x + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(xb[j]));
        const float d = amax / 127.0f, id = amax > 0.0f ? 127.0f / amax : 0.0f;
        uint8_t* o = dst + (size_t)b * kQ8xBlockBytes;
        std::memcpy(o, &d, 4);
        for (int j = 0; j < 32; ++j) o[4 + j] = (uint8_t)(round_half_away(xb[j] * id) + 128);
    }
}

inline bool linear_row_bytes(int type, int64_t in_dim, size_t& bytes) {
    switch (type) {
    case 0: bytes = (size_t)in_dim * 4; return true;
    case 1: bytes = (size_t)in_dim * 2; return true;
    case 8:
        if (in_dim % 32 != 0) return false;
        bytes = (size_t)(in_dim / 32) * 34;
        return true;
    default: return false;
    }
}
} // namespace detail

// ---- LayerNorm / GELU ----------------------------------------------------------------------------------------
// y may alias x.
inline void layer_norm_rows(ThreadPool& pool, const float* x, const float* w, const float* b, float* y, int64_t n_rows,
                            int64_t dim, float eps) {
    pool.parallel_for(0, n_rows, [&](int64_t r) {
        const float* xr = x + r * dim;
        float* yr = y + r * dim;
        double s = 0.0, s2 = 0.0;
        for (int64_t d = 0; d < dim; ++d) s += xr[d];
        const double mean = s / (double)dim;
        for (int64_t d = 0; d < dim; ++d) {
            const double v = (double)xr[d] - mean;
            s2 += v * v;
        }
        const double inv = 1.0 / std::sqrt(s2 / (double)dim + (double)eps);
        for (int64_t d = 0; d < dim; ++d) yr[d] = (float)(((double)xr[d] - mean) * inv * (double)w[d] + (double)b[d]);
    });
}

inline void gelu_tanh_inplace(ThreadPool& pool, float* x, int64_t n) {
    constexpr int64_t kChunk = 4096;
    pool.parallel_for(0, (n + kChunk - 1) / kChunk, [&](int64_t c) {
        const int64_t e = std::min(n, (c + 1) * kChunk);
        for (int64_t i = c * kChunk; i < e; ++i) {
            const float v = x[i];
            x[i] = 0.5f * v * (1.0f + std::tanh(0.7978845608028654f * v * (1.0f + 0.044715f * v * v)));
        }
    });
}

// y += x, parallel
inline void add_inplace(ThreadPool& pool, float* y, const float* x, int64_t n) {
    constexpr int64_t kChunk = 8192;
    pool.parallel_for(0, (n + kChunk - 1) / kChunk, [&](int64_t c) {
        const int64_t e = std::min(n, (c + 1) * kChunk);
        for (int64_t i = c * kChunk; i < e; ++i) y[i] += x[i];
    });
}

// ---- 2D vision RoPE --------------------------------------------------------------------------------------------
struct VisionRopeCache {
    int n_pos = 0;
    int n_dims = 0; // pairs per position (d_head / 2)
    std::vector<float> cos, sin; // [n_pos, n_dims]
};

inline bool build_vision_rope_cache(const int32_t* pos_y, const int32_t* pos_x, int n_pos, int d_head, VisionRopeCache& out) {
    if (d_head <= 0 || d_head % 4 != 0 || n_pos < 0) return false;
    const int n_dims = d_head / 2, sec = d_head / 4;
    out.n_pos = n_pos;
    out.n_dims = n_dims;
    out.cos.assign((size_t)n_pos * (size_t)n_dims, 0.0f);
    out.sin.assign((size_t)n_pos * (size_t)n_dims, 0.0f);
    std::vector<double> freq((size_t)sec);
    for (int i = 0; i < sec; ++i) freq[(size_t)i] = std::pow(10000.0, -(double)i / (double)sec);
    for (int p = 0; p < n_pos; ++p) {
        for (int ic = 0; ic < n_dims; ++ic) {
            const double angle = ic < sec ? (double)pos_y[p] * freq[(size_t)ic] : (double)pos_x[p] * freq[(size_t)(ic - sec)];
            out.cos[(size_t)p * (size_t)n_dims + (size_t)ic] = (float)std::cos(angle);
            out.sin[(size_t)p * (size_t)n_dims + (size_t)ic] = (float)std::sin(angle);
        }
    }
    return true;
}

// NEOX half-split rotation of one head vector v[d_head] with the cache row of its position.
inline void apply_vision_rope_inplace(float* v, int d_head, const float* cos_row, const float* sin_row) {
    const int n_dims = d_head / 2;
    for (int ic = 0; ic < n_dims; ++ic) {
        const float x0 = v[ic], x1 = v[ic + n_dims], c = cos_row[ic], s = sin_row[ic];
        v[ic] = x0 * c - x1 * s;
        v[ic + n_dims] = x0 * s + x1 * c;
    }
}

// Y[t, o] = sum_i W[o, i] * X[t, i] + bias[o].  W is GGUF [in_dim, out_dim] (row o holds in_dim contiguous
// elements).  type: 0 = F32, 1 = F16, 8 = Q8_0 (activations are quantised to Q8_0 on the fly, see dot_q8q).
// Returns false for an unsupported type / geometry.
inline bool linear_forward_driver(LinearKernelFn kernel, ThreadPool& pool, const void* W, int type, int64_t in_dim,
                                  int64_t out_dim, const float* X, int64_t n_tokens, const float* bias, float* Y) {
    size_t row_bytes = 0;
    if (!W || in_dim <= 0 || out_dim <= 0 || n_tokens < 0 || !detail::linear_row_bytes(type, in_dim, row_bytes)) return false;
    if (n_tokens == 0) return true;
    const uint8_t* xq = nullptr;
    int64_t xrow = 0;
    if (type == 8) {
        static thread_local std::vector<uint8_t> xq_buf; // reused between calls (<= n_tokens * in_dim * 9/8 bytes)
        const int64_t nb = in_dim / 32;
        xrow = nb * detail::kQ8xBlockBytes;
        const size_t need = (size_t)n_tokens * (size_t)xrow;
        if (xq_buf.size() < need) xq_buf.resize(need);
        uint8_t* dst = xq_buf.data();
        pool.parallel_for(0, n_tokens, [&](int64_t t) { detail::quantize_row_q8x(X + t * in_dim, nb, dst + (size_t)(t * xrow)); });
        xq = dst;
    }
    kernel(make_parfor(pool), W, type, in_dim, out_dim, X, n_tokens, bias, Y, xq, xrow, row_bytes);
    return true;
}

constexpr int kMhsaMaxDHead = 128;

// qkv [n_pos, 3 * n_embd] = per token [Q | K | V]; attn_out [n_pos, n_embd]; rope may be nullptr.
// scratch holds head-major Q (pre-scaled by 1/sqrt(d_head)), K transposed in 64-key tiles, and zero padded V; it is
// resized as needed and can be reused between calls.
inline bool mhsa_full_forward_driver(MhsaScratchFn scratch_fn, MhsaKernelFn kernel, ThreadPool& pool, const float* qkv,
                                     int64_t n_pos, int n_head, int d_head, const VisionRopeCache* rope, float* attn_out,
                                     std::vector<float>& scratch) {
    if (n_pos <= 0 || n_head <= 0 || d_head <= 0 || d_head > kMhsaMaxDHead) return false;
    if (rope && (rope->n_pos < n_pos || rope->n_dims != d_head / 2 || d_head % 2)) return false;
    scratch.resize(scratch_fn(n_pos, n_head, d_head));
    kernel(make_parfor(pool), qkv, n_pos, n_head, d_head, rope ? rope->cos.data() : nullptr, rope ? rope->sin.data() : nullptr,
           attn_out, scratch.data());
    return true;
}

} // namespace archi::vision
