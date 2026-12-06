// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
#pragma once
// CPU kernels of the vision tower: resident thread pool, F32/F16/Q8_0 linear layers (AVX-512 / AVX2 / scalar),
// LayerNorm, GELU(tanh), 2D vision RoPE and an online-softmax tiled full self-attention.  Header-only.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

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

// ---- SIMD abstraction (3 tiers) -----------------------------------------------------------------------------
namespace detail {
#if defined(__AVX512F__)
constexpr int kVW = 16;
using vf = __m512;
inline vf vzero() { return _mm512_setzero_ps(); }
inline vf vset1(float x) { return _mm512_set1_ps(x); }
inline vf vload(const float* p) { return _mm512_loadu_ps(p); }
inline void vstore(float* p, vf a) { _mm512_storeu_ps(p, a); }
inline vf vmul(vf a, vf b) { return _mm512_mul_ps(a, b); }
inline vf vfma(vf a, vf b, vf c) { return _mm512_fmadd_ps(a, b, c); }
inline float vhsum(vf a) { return _mm512_reduce_add_ps(a); }
inline vf vload_f16(const uint16_t* p) { return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)p)); }
inline vf vsub(vf a, vf b) { return _mm512_sub_ps(a, b); }
inline vf vmax(vf a, vf b) { return _mm512_max_ps(a, b); }
inline float vhmax(vf a) { return _mm512_reduce_max_ps(a); }
// exp(x) for x <= 0 (rel. error ~1e-7); x < -88 returns 0 (also -inf).  Cephes-style range reduction + degree-6 poly.
inline vf vexp_f32(vf x) {
    const __mmask16 under = _mm512_cmp_ps_mask(x, _mm512_set1_ps(-88.0f), _CMP_LT_OQ);
    x = _mm512_max_ps(x, _mm512_set1_ps(-88.0f));
    const __m512 kf = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)),
                                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(0.693359375f), x);
    r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(-2.12194440e-4f), r);
    __m512 y = _mm512_set1_ps(1.9875691500e-4f);
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.3981999507e-3f));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(8.3334519073e-3f));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(4.1665795894e-2f));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.6666665459e-1f));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(5.0000001201e-1f));
    const __m512 z = _mm512_add_ps(_mm512_fmadd_ps(y, _mm512_mul_ps(r, r), r), _mm512_set1_ps(1.0f));
    // 2^k in two steps so that results down to the denormal range (x >= -88) stay correct
    const __m512i ki = _mm512_cvtps_epi32(kf), k1 = _mm512_srai_epi32(ki, 1), k2 = _mm512_sub_epi32(ki, k1);
    const __m512i bias = _mm512_set1_epi32(127);
    const __m512 s1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(k1, bias), 23));
    const __m512 s2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(k2, bias), 23));
    const __m512 res = _mm512_mul_ps(_mm512_mul_ps(z, s1), s2);
    return _mm512_mask_blend_ps(under, res, _mm512_setzero_ps());
}
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
constexpr int kVW = 8;
using vf = __m256;
inline vf vzero() { return _mm256_setzero_ps(); }
inline vf vset1(float x) { return _mm256_set1_ps(x); }
inline vf vload(const float* p) { return _mm256_loadu_ps(p); }
inline void vstore(float* p, vf a) { _mm256_storeu_ps(p, a); }
inline vf vmul(vf a, vf b) { return _mm256_mul_ps(a, b); }
inline vf vfma(vf a, vf b, vf c) { return _mm256_fmadd_ps(a, b, c); }
inline float vhsum(vf a) {
    __m128 lo = _mm256_castps256_ps128(a), hi = _mm256_extractf128_ps(a, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}
inline vf vload_f16(const uint16_t* p) { return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)p)); }
inline vf vsub(vf a, vf b) { return _mm256_sub_ps(a, b); }
inline vf vmax(vf a, vf b) { return _mm256_max_ps(a, b); }
inline float vhmax(vf a) {
    __m128 lo = _mm256_castps256_ps128(a), hi = _mm256_extractf128_ps(a, 1);
    lo = _mm_max_ps(lo, hi);
    lo = _mm_max_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_max_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}
// AVX2 twin of the AVX-512 vexp_f32 (same constants / same steps).
inline vf vexp_f32(vf x) {
    const __m256 under = _mm256_cmp_ps(x, _mm256_set1_ps(-88.0f), _CMP_LT_OQ);
    x = _mm256_max_ps(x, _mm256_set1_ps(-88.0f));
    const __m256 kf = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(5.0000001201e-1f));
    const __m256 z = _mm256_add_ps(_mm256_fmadd_ps(y, _mm256_mul_ps(r, r), r), _mm256_set1_ps(1.0f));
    const __m256i ki = _mm256_cvtps_epi32(kf), k1 = _mm256_srai_epi32(ki, 1), k2 = _mm256_sub_epi32(ki, k1);
    const __m256i bias = _mm256_set1_epi32(127);
    const __m256 s1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(k1, bias), 23));
    const __m256 s2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(k2, bias), 23));
    const __m256 res = _mm256_mul_ps(_mm256_mul_ps(z, s1), s2);
    return _mm256_andnot_ps(under, res);
}
#else
constexpr int kVW = 1;
using vf = float;
inline vf vzero() { return 0.0f; }
inline vf vset1(float x) { return x; }
inline vf vload(const float* p) { return *p; }
inline void vstore(float* p, vf a) { *p = a; }
inline vf vmul(vf a, vf b) { return a * b; }
inline vf vfma(vf a, vf b, vf c) { return a * b + c; }
inline float vhsum(vf a) { return a; }
inline vf vload_f16(const uint16_t* p) { return fp16_to_fp32(*p); }
inline vf vsub(vf a, vf b) { return a - b; }
inline vf vmax(vf a, vf b) { return a < b ? b : a; }
inline float vhmax(vf a) { return a; }
inline vf vexp_f32(vf x) { return x < -88.0f ? 0.0f : std::exp(x); }
#endif

template <int NT> inline void dot_f32(const float* w, const float* const* x, int64_t n, float* out) {
    vf acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = vzero();
    int64_t i = 0;
    for (; i + kVW <= n; i += kVW) {
        const vf wv = vload(w + i);
        for (int t = 0; t < NT; ++t) acc[t] = vfma(wv, vload(x[t] + i), acc[t]);
    }
    for (int t = 0; t < NT; ++t) {
        float s = vhsum(acc[t]);
        for (int64_t j = i; j < n; ++j) s += w[j] * x[t][j];
        out[t] = s;
    }
}

template <int NT> inline void dot_f16(const uint16_t* w, const float* const* x, int64_t n, float* out) {
    vf acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = vzero();
    int64_t i = 0;
    for (; i + kVW <= n; i += kVW) {
        const vf wv = vload_f16(w + i);
        for (int t = 0; t < NT; ++t) acc[t] = vfma(wv, vload(x[t] + i), acc[t]);
    }
    for (int t = 0; t < NT; ++t) {
        float s = vhsum(acc[t]);
        for (int64_t j = i; j < n; ++j) s += fp16_to_fp32(w[j]) * x[t][j];
        out[t] = s;
    }
}

// ---- Q8_0 x Q8_0 ---------------------------------------------------------------------------------------------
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

#if (defined(__AVX512VNNI__) && defined(__AVX512VL__)) || defined(__AVXVNNI__)
#define ARCHI_Q8_VNNI 1
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
#define ARCHI_DPBUSD256(src, a, b) _mm256_dpbusd_epi32((src), (a), (b))
#else
#define ARCHI_DPBUSD256(src, a, b) _mm256_dpbusd_avx_epi32((src), (a), (b))
#endif
#endif

// Row of n_blocks weight blocks (34 bytes each) against NT quantised activation rows.
template <int NT> inline void dot_q8q(const uint8_t* w, const uint8_t* const* xq, int64_t n_blocks, float* out) {
#if defined(ARCHI_Q8_VNNI) || (defined(__AVX2__) && defined(__FMA__))
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
#if defined(ARCHI_Q8_VNNI)
    const __m256i c128 = _mm256_set1_epi8((char)0x80); // unsigned 128
#else
    const __m256i x80 = _mm256_set1_epi8((char)0x80), ones = _mm256_set1_epi16(1);
#endif
    for (int64_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = w + (size_t)b * 34;
        uint16_t dh;
        std::memcpy(&dh, blk, 2);
        const __m256 dw = _mm256_set1_ps(fp16_to_fp32(dh));
        const __m256i wq = _mm256_loadu_si256((const __m256i*)(blk + 2));
#if defined(ARCHI_Q8_VNNI)
        // sum(qs*w) = sum(qu*w) - 128*sum(w); the bias term is folded into the dpbusd accumulator once per weight block
        const __m256i nbw = _mm256_sub_epi32(_mm256_setzero_si256(), ARCHI_DPBUSD256(_mm256_setzero_si256(), c128, wq));
#else
        const __m256i aw = _mm256_sign_epi8(wq, wq); // |w| as unsigned (-128 -> 128)
#endif
        for (int t = 0; t < NT; ++t) {
            const uint8_t* xb = xq[t] + (size_t)b * kQ8xBlockBytes;
            float dx;
            std::memcpy(&dx, xb, 4);
            const __m256i xu = _mm256_loadu_si256((const __m256i*)(xb + 4));
#if defined(ARCHI_Q8_VNNI)
            const __m256i isum = ARCHI_DPBUSD256(nbw, xu, wq);
#else
            const __m256i sx = _mm256_sign_epi8(_mm256_xor_si256(xu, x80), wq); // qs * sign(w)
            const __m256i isum = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones); // |w| * qs*sign(w), no saturation
#endif
            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(_mm256_set1_ps(dx), dw), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        __m128 lo = _mm_add_ps(_mm256_castps256_ps128(acc[t]), _mm256_extractf128_ps(acc[t], 1));
        lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
        lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
        out[t] = _mm_cvtss_f32(lo);
    }
#else
    float acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int64_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = w + (size_t)b * 34;
        uint16_t dh;
        std::memcpy(&dh, blk, 2);
        const float dw = fp16_to_fp32(dh);
        const int8_t* qs = (const int8_t*)(blk + 2);
        for (int t = 0; t < NT; ++t) {
            const uint8_t* xb = xq[t] + (size_t)b * kQ8xBlockBytes;
            float dx;
            std::memcpy(&dx, xb, 4);
            int isum = 0;
            for (int j = 0; j < 32; ++j) isum += ((int)xb[4 + j] - 128) * (int)qs[j];
            acc[t] += (float)isum * (dx * dw);
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = acc[t];
#endif
}

template <int NT> inline void dot_any(int type, const uint8_t* wrow, const float* const* x, int64_t n, float* out) {
    if (type == 0) dot_f32<NT>((const float*)wrow, x, n, out);
    else dot_f16<NT>((const uint16_t*)wrow, x, n, out);
}

// One group of NT tokens against one weight row.  xq: quantised activations (type 8 only), row stride xrow bytes.
template <int NT>
inline void linear_group(int type, const uint8_t* wrow, const float* X, const uint8_t* xq, int64_t in_dim, int64_t xrow, int64_t t,
                         float* r) {
    if (type == 8) {
        const uint8_t* xs[NT];
        for (int k = 0; k < NT; ++k) xs[k] = xq + (size_t)(t + k) * (size_t)xrow;
        dot_q8q<NT>(wrow, xs, in_dim / 32, r);
    } else {
        const float* xs[NT];
        for (int k = 0; k < NT; ++k) xs[k] = X + (t + k) * in_dim;
        dot_any<NT>(type, wrow, xs, in_dim, r);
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

// Y[t, o] = sum_i W[o, i] * X[t, i] + bias[o].  W is GGUF [in_dim, out_dim] (row o holds in_dim contiguous
// elements).  type: 0 = F32, 1 = F16, 8 = Q8_0 (activations are quantised to Q8_0 on the fly, see dot_q8q).
// Returns false for an unsupported type / geometry.
inline bool linear_forward(ThreadPool& pool, const void* W, int type, int64_t in_dim, int64_t out_dim, const float* X,
                           int64_t n_tokens, const float* bias, float* Y) {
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
    constexpr int64_t TT = 64, OT = 16;
    const int64_t n_tt = (n_tokens + TT - 1) / TT, n_ot = (out_dim + OT - 1) / OT;
    const uint8_t* wb = (const uint8_t*)W;
    pool.parallel_for(0, n_tt * n_ot, [&](int64_t task) {
        const int64_t tt = task / n_ot, ot = task % n_ot;
        const int64_t t_beg = tt * TT, t_end = std::min(n_tokens, t_beg + TT);
        const int64_t o_beg = ot * OT, o_end = std::min(out_dim, o_beg + OT);
        for (int64_t o = o_beg; o < o_end; ++o) {
            const uint8_t* wrow = wb + (size_t)o * row_bytes;
            const float b = bias ? bias[o] : 0.0f;
            int64_t t = t_beg;
            for (; t + 8 <= t_end; t += 8) {
                float r[8];
                detail::linear_group<8>(type, wrow, X, xq, in_dim, xrow, t, r);
                for (int k = 0; k < 8; ++k) Y[(t + k) * out_dim + o] = r[k] + b;
            }
            for (; t + 4 <= t_end; t += 4) {
                float r[4];
                detail::linear_group<4>(type, wrow, X, xq, in_dim, xrow, t, r);
                for (int k = 0; k < 4; ++k) Y[(t + k) * out_dim + o] = r[k] + b;
            }
            for (; t < t_end; ++t) {
                float r[1];
                detail::linear_group<1>(type, wrow, X, xq, in_dim, xrow, t, r);
                Y[t * out_dim + o] = r[0] + b;
            }
        }
    });
    return true;
}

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

// ---- tiled online-softmax full self-attention ----------------------------------------------------------------
// Per (head, 16-query block) task, key tiles of 64:
//   S[16][64] = Q K^T   register-blocked: K is stored transposed per tile ([d][64]) so a score vector is
//                        sum_d broadcast(q[d]) * Kt[d][0..VW) -> no horizontal reductions
//   P = exp(S - m)      with the vector exp (vexp_f32), online max / sum, accumulator rescale folded into the PV step
//   acc += P V          V rows zero padded to a multiple of the vector width, QG queries share every V row load
namespace detail {
constexpr int kAttnBQ = 16, kAttnBK = 64, kAttnMaxD = 128;
constexpr int kAttnQG = (kVW >= 16) ? 4 : 2;       // queries per register group
constexpr int kAttnNV = 4;                         // key vectors per register group
constexpr int kAttnMaxND = (kVW >= 16) ? 5 : 4;    // output vectors per PV register group
static_assert(kAttnBQ % kAttnQG == 0 && kAttnBK % (kAttnNV * kVW) == 0 && kAttnMaxD % kVW == 0, "attention tiling");

// s[qq * kAttnBK + j] = sum_d q[qq][d] * kt[d * kAttnBK + j]   for the kAttnQG queries of a group
inline void qk_group(const float* const* q, const float* kt, int d_head, float* s) {
    constexpr int QG = kAttnQG, NV = kAttnNV, CW = kAttnNV * kVW;
    for (int c = 0; c < kAttnBK; c += CW) {
        vf acc[QG][NV];
        for (int qq = 0; qq < QG; ++qq)
            for (int v = 0; v < NV; ++v) acc[qq][v] = vzero();
        const float* kp = kt + c;
        for (int d = 0; d < d_head; ++d, kp += kAttnBK) {
            vf kv[NV];
            for (int v = 0; v < NV; ++v) kv[v] = vload(kp + v * kVW);
            for (int qq = 0; qq < QG; ++qq) {
                const vf qb = vset1(q[qq][d]);
                for (int v = 0; v < NV; ++v) acc[qq][v] = vfma(qb, kv[v], acc[qq][v]);
            }
        }
        for (int qq = 0; qq < QG; ++qq)
            for (int v = 0; v < NV; ++v) vstore(s + qq * kAttnBK + c + v * kVW, acc[qq][v]);
    }
}

// acc[qq][0 .. ND*VW) = acc * corr[qq] + sum_j p[qq][j] * v[j][0 .. ND*VW)     (acc row stride kAttnMaxD, v row stride vstride)
template <int ND> inline void pv_chunk(const float* p, int nk, const float* v, int64_t vstride, float* acc, const float* corr) {
    constexpr int QG = kAttnQG;
    vf a[QG][ND];
    for (int qq = 0; qq < QG; ++qq) {
        const vf cv = vset1(corr[qq]);
        for (int u = 0; u < ND; ++u) a[qq][u] = vmul(vload(acc + qq * kAttnMaxD + u * kVW), cv);
    }
    for (int j = 0; j < nk; ++j, v += vstride) {
        vf vv[ND];
        for (int u = 0; u < ND; ++u) vv[u] = vload(v + u * kVW);
        for (int qq = 0; qq < QG; ++qq) {
            const vf pb = vset1(p[qq * kAttnBK + j]);
            for (int u = 0; u < ND; ++u) a[qq][u] = vfma(pb, vv[u], a[qq][u]);
        }
    }
    for (int qq = 0; qq < QG; ++qq)
        for (int u = 0; u < ND; ++u) vstore(acc + qq * kAttnMaxD + u * kVW, a[qq][u]);
}

inline void pv_group(const float* p, int nk, const float* v, int64_t vstride, float* acc, const float* corr, int n_vec) {
    int d0 = 0;
    while (n_vec > 0) {
        const int nd = std::min(n_vec, kAttnMaxND);
        switch (nd) {
        case 1: pv_chunk<1>(p, nk, v + d0, vstride, acc + d0, corr); break;
        case 2: pv_chunk<2>(p, nk, v + d0, vstride, acc + d0, corr); break;
        case 3: pv_chunk<3>(p, nk, v + d0, vstride, acc + d0, corr); break;
        case 4: pv_chunk<4>(p, nk, v + d0, vstride, acc + d0, corr); break;
        default: pv_chunk<kAttnMaxND>(p, nk, v + d0, vstride, acc + d0, corr); break;
        }
        d0 += nd * kVW;
        n_vec -= nd;
    }
}
} // namespace detail

// qkv [n_pos, 3 * n_embd] = per token [Q | K | V]; attn_out [n_pos, n_embd]; rope may be nullptr.
// scratch holds head-major Q (pre-scaled by 1/sqrt(d_head)), K transposed in 64-key tiles, and zero padded V; it is
// resized as needed and can be reused between calls.
inline bool mhsa_full_forward(ThreadPool& pool, const float* qkv, int64_t n_pos, int n_head, int d_head,
                              const VisionRopeCache* rope, float* attn_out, std::vector<float>& scratch) {
    constexpr int kBQ = detail::kAttnBQ, kBK = detail::kAttnBK, kMaxDHead = detail::kAttnMaxD, QG = detail::kAttnQG;
    if (n_pos <= 0 || n_head <= 0 || d_head <= 0 || d_head > kMaxDHead) return false;
    if (rope && (rope->n_pos < n_pos || rope->n_dims != d_head / 2 || d_head % 2)) return false;
    const int64_t n_embd = (int64_t)n_head * d_head;
    const int n_vec = (d_head + detail::kVW - 1) / detail::kVW;
    const int64_t dpad = (int64_t)n_vec * detail::kVW;
    const int64_t n_tile = (n_pos + kBK - 1) / kBK;
    const size_t q_sz = (size_t)n_head * (size_t)n_pos * (size_t)d_head;
    const size_t v_sz = (size_t)n_head * (size_t)n_pos * (size_t)dpad;
    const size_t k_sz = (size_t)n_head * (size_t)n_tile * (size_t)d_head * kBK;
    scratch.resize(q_sz + v_sz + k_sz);
    float* Q = scratch.data();
    float* V = Q + q_sz;
    float* Kt = V + v_sz;
    const float scale = 1.0f / std::sqrt((float)d_head);
    // zero the padding keys of the last tile (their scores are masked later, this only keeps the data finite)
    {
        const int64_t valid = n_pos - (n_tile - 1) * kBK;
        for (int h = 0; h < n_head; ++h) {
            float* kt = Kt + ((int64_t)h * n_tile + (n_tile - 1)) * d_head * kBK;
            for (int d = 0; d < d_head; ++d)
                for (int64_t j = valid; j < kBK; ++j) kt[(int64_t)d * kBK + j] = 0.0f;
        }
    }
    // head-major layout + RoPE on Q / K + scaling of Q
    pool.parallel_for(0, n_pos, [&](int64_t p) {
        const float* src = qkv + p * 3 * n_embd;
        float qv[kMaxDHead], kv[kMaxDHead];
        const int64_t tile = p / kBK, j = p % kBK;
        for (int h = 0; h < n_head; ++h) {
            std::memcpy(qv, src + (int64_t)h * d_head, sizeof(float) * (size_t)d_head);
            std::memcpy(kv, src + n_embd + (int64_t)h * d_head, sizeof(float) * (size_t)d_head);
            if (rope) {
                apply_vision_rope_inplace(qv, d_head, &rope->cos[(size_t)p * (size_t)rope->n_dims], &rope->sin[(size_t)p * (size_t)rope->n_dims]);
                apply_vision_rope_inplace(kv, d_head, &rope->cos[(size_t)p * (size_t)rope->n_dims], &rope->sin[(size_t)p * (size_t)rope->n_dims]);
            }
            float* q = Q + ((int64_t)h * n_pos + p) * d_head;
            for (int d = 0; d < d_head; ++d) q[d] = qv[d] * scale;
            float* kt = Kt + ((int64_t)h * n_tile + tile) * d_head * kBK + j;
            for (int d = 0; d < d_head; ++d) kt[(int64_t)d * kBK] = kv[d];
            float* v = V + ((int64_t)h * n_pos + p) * dpad;
            std::memcpy(v, src + 2 * n_embd + (int64_t)h * d_head, sizeof(float) * (size_t)d_head);
            for (int64_t d = d_head; d < dpad; ++d) v[d] = 0.0f;
        }
    });
    const int64_t n_qb = (n_pos + kBQ - 1) / kBQ;
    pool.parallel_for(0, (int64_t)n_head * n_qb, [&](int64_t task) {
        const int h = (int)(task / n_qb);
        const int64_t q0 = (task % n_qb) * kBQ, q1 = std::min(n_pos, q0 + kBQ);
        const int nq = (int)(q1 - q0);
        const int n_grp = (nq + QG - 1) / QG, nq_pad = n_grp * QG;
        const float* Qh = Q + (int64_t)h * n_pos * d_head;
        const float* Vh = V + (int64_t)h * n_pos * dpad;
        const float* qrow[kBQ];
        for (int i = 0; i < kBQ; ++i) qrow[i] = Qh + (q0 + std::min(i, nq - 1)) * d_head; // clamped: rows >= nq are dummies
        float m[kBQ], l[kBQ], corr[kBQ];
        float acc[kBQ * kMaxDHead];
        float S[kBQ * kBK];
        for (int i = 0; i < kBQ; ++i) {
            m[i] = -std::numeric_limits<float>::infinity();
            l[i] = 0.0f;
            corr[i] = 1.0f;
        }
        std::fill(acc, acc + kBQ * kMaxDHead, 0.0f);
        for (int64_t tile = 0; tile < n_tile; ++tile) {
            const int64_t k0 = tile * kBK;
            const int nk = (int)std::min<int64_t>(kBK, n_pos - k0);
            const float* kt = Kt + ((int64_t)h * n_tile + tile) * d_head * kBK;
            for (int g = 0; g < n_grp; ++g) detail::qk_group(qrow + g * QG, kt, d_head, S + g * QG * kBK);
            for (int i = 0; i < nq; ++i) {
                float* s = S + i * kBK;
                for (int j = nk; j < kBK; ++j) s[j] = -std::numeric_limits<float>::infinity();
                detail::vf tm = detail::vload(s);
                for (int j = detail::kVW; j < kBK; j += detail::kVW) tm = detail::vmax(tm, detail::vload(s + j));
                const float m_new = std::max(m[i], detail::vhmax(tm));
                corr[i] = std::exp(m[i] - m_new);
                const detail::vf mv = detail::vset1(m_new);
                detail::vf ps = detail::vzero();
                for (int j = 0; j < kBK; j += detail::kVW) {
                    const detail::vf pv = detail::vexp_f32(detail::vsub(detail::vload(s + j), mv));
                    detail::vstore(s + j, pv);
                    ps = detail::vfma(pv, detail::vset1(1.0f), ps);
                }
                l[i] = l[i] * corr[i] + detail::vhsum(ps);
                m[i] = m_new;
            }
            for (int i = nq; i < nq_pad; ++i) std::fill(S + i * kBK, S + (i + 1) * kBK, 0.0f);
            for (int g = 0; g < n_grp; ++g)
                detail::pv_group(S + g * QG * kBK, nk, Vh + k0 * dpad, dpad, acc + g * QG * kMaxDHead, corr + g * QG, n_vec);
        }
        for (int i = 0; i < nq; ++i) {
            float* o = attn_out + (q0 + i) * n_embd + (int64_t)h * d_head;
            const float inv = 1.0f / l[i];
            const float* a = acc + (size_t)i * kMaxDHead;
            for (int d = 0; d < d_head; ++d) o[d] = a[d] * inv;
        }
    });
    return true;
}

} // namespace archi::vision
