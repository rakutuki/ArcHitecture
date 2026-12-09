// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/ple_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/ple_b70.hpp - ArcHitecture Phase 12 Track C: the PLE block's GPU half (`build_ple`: key / query / value, gate,
// grouped norms, conv + SiLU, residual) for the Arc Pro B70 (Xe2).  Header only (SYCL 2020), free of the engine's headers.
// The arithmetic follows the captured CPU ggml graph, as the engine's kernels do (m12_xe_legacy.cpp keeps the old body):
// `rms_norm` accumulates (double)(x*x) with the product rounded in f32 first, `silu` is x / (1 + exp(-x)) in f32, the gate's sqrt
// and sigmoid are f32; the double block sum's shuffle-down tree is an xor butterfly whose lane 0 adds in the same order.
// D is double where the device has FP64, float elsewhere.
//
// The kernels of other modules that `block` calls (BF16 MMVF, the native Q8_1 quantize + MMVQ, the Q8_0 quantize + S2 GEMV,
// the native PLE post-ops) are injected as `Ops`, so this header stays free of them:
//   void bf16_gemv(const float* emb, const uint16_t* w, float* y, int k, int m, void* st)        BF16 MMVF, one row
//   void native_quantize_q8_1(const float* emb, void* q8_1, int k, int rows, void* st)
//   void native_mmvq(int type, const void* w, const void* q8_1, float* y, int k, int m, int rows, void* st)
//   void quantize_q8_0(const float* x, uint8_t* blocks, int64_t n, void* st)
//   void s2_gemv_q8(const uint8_t* act, const uint8_t* codes, const float* scales, float* y, int k, int m, int tiles, void* st)
//   void native_postops(const float* key, const float* hidden, const float* value, const float* hist_rows,
//                       const Bufs& b, void* st)                   (b: the 7 buffers of the post-op kernel)
//   size_t native_q8_1_bytes(int k);   size_t native_mmvq_weight_bytes(int type, int k, int m);
//   bool native_type_supported(int type);
// `st` is `&queue` (the engine's stream handle).  Not used here: a contraction pragma, an event-dependency call.
#pragma once

#include "ngram_ple_q4.hpp"   // B1: the Q4 PLE / n-gram geometry (own/q4/kernels/ngram_ple_q4.hpp)

#include <sycl/sycl.hpp>
#include "../../runtime/env_b70.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#ifndef OWN_M12_XE_OWN_SWITCH
#define OWN_M12_XE_OWN_SWITCH
namespace own::m12_xe {
// ARCHI_M12_XE_OWN (default 1 = the own/ kernels, 0 = the legacy bodies where the build carries them).  Read once.
inline bool own_on() {
    static const bool on = [] {
        const char* v = archi::env::get("ARCHI_M12_XE_OWN");
        return !(v != nullptr && v[0] == '0');
    }();
    return on;
}
}  // namespace own::m12_xe
#endif

namespace own::ple_b70 {

inline constexpr int kThreads = 256;
inline constexpr int kWarp = 32;
// The model's PLE geometry (ngram.hpp): n_embd 2048, hc 4, a 9-row history, a 4-tap conv with dilation 3.
inline constexpr int kNEmbd = 2048;
inline constexpr int kHc = 4;
inline constexpr int kHcDim = kHc * kNEmbd;     // 8192
inline constexpr int kNgramSize = 3;
inline constexpr int kConvKernel = 4;
inline constexpr int kHist = (kConvKernel - 1) * kNgramSize;   // 9
inline constexpr float kRmsEps = 1e-6f;

// The engine's PleWeights / PleOut: same fields.
struct Weights {
    const uint8_t* key_codes = nullptr;
    const float* key_scales = nullptr;
    const uint16_t* value_bf16 = nullptr;
    const float* norm_key = nullptr;
    const float* norm_query = nullptr;
    const float* norm_conv = nullptr;
    const uint16_t* conv1d_f16 = nullptr;
    const void* key_native_data = nullptr;
    int key_native_type = -1;
    void* key_native_q8_1 = nullptr;
    const uint16_t* key_bf16 = nullptr;
    const float* pre_key = nullptr;
    const float* pre_value = nullptr;
};
struct Out {
    float* key = nullptr;
    float* value = nullptr;
    float* gate = nullptr;
    float* gated = nullptr;
    float* normalized = nullptr;
    float* conv = nullptr;
    float* result = nullptr;
};
// The seven buffers native_ple_postops takes (NativePlePostopsBuffers, in its order).
struct Bufs {
    float *key, *query, *gate, *gated, *normalized, *conv, *result;
};

namespace detail {

inline bool overlap(const void* a, size_t a_bytes, const void* b, size_t b_bytes) {
    if (a == nullptr || b == nullptr || a_bytes == 0 || b_bytes == 0) return false;
    const uintptr_t aa = reinterpret_cast<uintptr_t>(a), bb = reinterpret_cast<uintptr_t>(b);
    return aa < bb ? bb - aa < a_bytes : aa - bb < b_bytes;
}

inline uint16_t bf16_bits(float f) {
    uint32_t i = sycl::bit_cast<uint32_t>(f);
    i = (i + ((i >> 16) & 1u) + 0x7FFFu) & 0xFFFF0000u;
    return (uint16_t) (i >> 16);
}
inline float bf16_float(uint16_t h) { return sycl::bit_cast<float>((uint32_t) h << 16); }
inline float silu_f(float x) {
    return x / (1.0f + sycl::exp(-x));
}

// Exact fp16 bits -> f32 (the engine's f32_from_f16).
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

template <typename D>
inline D warp_sum_d(const sycl::sub_group& sg, D v) {
    for (int off = 16; off > 0; off >>= 1) v += sycl::permute_group_by_xor(sg, v, off);
    return v;
}
template <typename D>
inline D block_sum(const sycl::nd_item<1>& it, D v, D* scratch) {
    const sycl::sub_group sg = it.get_sub_group();
    sycl::group_barrier(it.get_group());
    const int tid = (int) it.get_local_id(0), lane = tid & 31, warp = tid >> 5;
    v = warp_sum_d(sg, v);
    if (lane == 0) scratch[warp] = v;
    sycl::group_barrier(it.get_group());
    const int nw = (kThreads + 31) >> 5;
    v = (tid < nw) ? scratch[tid] : (D) 0;
    if (warp == 0) v = warp_sum_d(sg, v);
    if (tid == 0) scratch[0] = v;
    sycl::group_barrier(it.get_group());
    return scratch[0];
}

template <typename D>
inline void gnorm_t(sycl::queue& q, const float* x, const float* w, float* y, int n_embd, float eps, int hc) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<D, 1> scratch(sycl::range<1>(8), h);
        h.parallel_for(sycl::nd_range<1>((size_t) hc * kThreads, kThreads), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
            const int c = (int) it.get_group(0), tid = (int) it.get_local_id(0);
            const float* xc = x + (size_t) c * n_embd;
            const float* wc = w + (size_t) c * n_embd;
            float* yc = y + (size_t) c * n_embd;
            D acc = 0;
            for (int d = tid; d < n_embd; d += kThreads) {
                const float sq = xc[d] * xc[d];   // the product rounded in f32 before it is widened
                acc += (D) sq;
            }
            const float mean = (float) (block_sum(it, acc, &scratch[0]) / (D) n_embd);
            const float scale = 1.0f / sycl::sqrt(mean + eps);
            for (int d = tid; d < n_embd; d += kThreads) yc[d] = xc[d] * scale * wc[d];
        });
    });
}

// the value projection over BF16 operands, summed in D
template <typename D>
inline void value_t(sycl::queue& q, const uint16_t* emb16, const uint16_t* wv, float* value, int n_embd) {
    q.parallel_for(sycl::range<1>(n_embd), [=](sycl::id<1> id) {
        const int o = (int) id[0];
        const uint16_t* row = wv + (size_t) o * n_embd;
        D acc = 0;
        for (int i = 0; i < n_embd; ++i) acc += (D) bf16_float(emb16[i]) * (D) bf16_float(row[i]);
        value[o] = (float) acc;
    });
}

// the gate per stream: sigmoid of the signed square root of key . query / sqrt(n), the dot summed in D
template <typename D>
inline void gate_t(sycl::queue& q, const float* key, const float* query, float* gate, int n_embd, int hc) {
    const float inv_sqrt_n = 1.0f / std::sqrt((float) n_embd);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<D, 1> scr(sycl::range<1>(8), h);
        h.parallel_for(sycl::nd_range<1>((size_t) hc * kThreads, kThreads), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
            const int c = (int) it.get_group(0), tid = (int) it.get_local_id(0);
            const float* kc = key + (size_t) c * n_embd;
            const float* qc = query + (size_t) c * n_embd;
            D acc = 0;
            for (int d = tid; d < n_embd; d += kThreads) acc += (D) (kc[d] * qc[d]);
            const float s = (float) (block_sum(it, acc, &scr[0]) / (D) 1) * inv_sqrt_n;
            const float mag = sycl::sqrt(sycl::fmax(sycl::fabs(s), 1e-6f));
            const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
            if (tid == 0) gate[c] = 1.0f / (1.0f + sycl::exp(-(sgn * mag)));
        });
    });
}

}  // namespace detail

inline bool has_fp64(const sycl::queue& q) { return q.get_device().has(sycl::aspect::fp64); }

/// y = grouped RMS norm of x (hc streams of n_embd) times the [n_embd, hc] gamma w.
inline void gnorm(sycl::queue& q, const float* x, const float* w, float* y, int n_embd, float eps, int hc) {
    if (has_fp64(q)) detail::gnorm_t<double>(q, x, w, y, n_embd, eps, hc);
    else detail::gnorm_t<float>(q, x, w, y, n_embd, eps, hc);
}

/// value = wv @ emb16 over BF16 operands (emb16 is emb rounded to BF16).
inline void value(sycl::queue& q, const uint16_t* emb16, const uint16_t* wv, float* out, int n_embd) {
    if (has_fp64(q)) detail::value_t<double>(q, emb16, wv, out, n_embd);
    else detail::value_t<float>(q, emb16, wv, out, n_embd);
}

/// The gate per stream.
inline void gate(sycl::queue& q, const float* key, const float* query, float* out, int n_embd, int hc) {
    if (has_fp64(q)) detail::gate_t<double>(q, key, query, out, n_embd, hc);
    else detail::gate_t<float>(q, key, query, out, n_embd, hc);
}

/// hist[r,c] = old_hist[r+1,c], then append normalized[c] at row kHist-1: one work-item a channel.  Returns the event.
inline sycl::event history_advance(sycl::queue& q, float* hist, const float* normalized) {
    if (hist == nullptr || normalized == nullptr)
        throw std::invalid_argument("ple_history_advance: null history or normalized input");
    if (detail::overlap(hist, (size_t) kHist * kHcDim * sizeof(float), normalized, (size_t) kHcDim * sizeof(float)))
        throw std::invalid_argument("ple_history_advance: history and normalized input overlap");
    return q.parallel_for(sycl::range<1>(kHcDim), [=](sycl::id<1> id) {
        const int channel = (int) id[0];
        float* column = hist + (size_t) channel * kHist;
        for (int row = 0; row + 1 < kHist; ++row) column[row] = column[row + 1];
        column[kHist - 1] = normalized[channel];
    });
}

/// Bytes of the caller's workspace: five hc_dim floats + n_embd + hc, the Q8 activation image, the BF16 embedding copy.
inline uint64_t scratch_bytes() {
    const size_t f = (size_t) (5 * kHcDim + kNEmbd + kHc) * sizeof(float);
    const size_t q = (size_t) (kNEmbd / 32) * 34;
    const size_t e = (size_t) kNEmbd * sizeof(uint16_t);
    return ((f + 15) & ~(size_t) 15) + ((q + 15) & ~(size_t) 15) + e + 256;
}

/// One token.  `q` is the stream's queue (`has_stream`: the caller passed a stream, not null), `w` the weights, `out` what to
/// export; `scratch` the caller's workspace (scratch_bytes()).  Nothing here synchronizes (it is captured).
template <class Ops>
inline void block(Ops& ops, sycl::queue& q, bool has_stream, const float* emb, const float* hidden, const float* hist_rows,
                  const Weights& w, Out& out, void* scratch, bool native_bf16, bool native_postops) {
    const bool native_key = w.key_native_data != nullptr && w.key_bf16 == nullptr;
    if (native_key && (!emb || !hidden || !hist_rows || !out.result || !scratch || !has_stream ||
                       !w.key_native_q8_1 || !ops.native_type_supported(w.key_native_type)))
        throw std::invalid_argument("ple_block: native key requires supported native weights, input/output, private scratch and explicit stream");
    if (emb == nullptr || hidden == nullptr || hist_rows == nullptr || out.result == nullptr) return;
    const int n_embd = kNEmbd, hc = kHc, hc_dim = kHcDim;
    const size_t float_bytes = (size_t) (5 * hc_dim + n_embd + hc) * sizeof(float);
    void* st = &q;

    // the workspace is carved from the caller's (a caller-owned workspace, no token-path allocation)
    const size_t q8_bytes = (size_t) (n_embd / 32) * 34;
    if (scratch == nullptr) throw std::runtime_error("ple_block: scratch is null; the caller owns it (see ple_block_scratch_bytes)");
    const struct Export { const float* pointer; size_t count; const char* name; } exports[] = {
        {out.key, (size_t) hc_dim, "key"}, {out.value, (size_t) n_embd, "value"},
        {out.gate, (size_t) hc, "gate"}, {out.gated, (size_t) hc_dim, "gated"},
        {out.normalized, (size_t) hc_dim, "normalized"}, {out.conv, (size_t) hc_dim, "conv"},
        {out.result, (size_t) hc_dim, "result"}
    };
    for (const auto& item : exports) {
        if (detail::overlap(item.pointer, item.count * sizeof(float), scratch, (size_t) scratch_bytes()))
            throw std::invalid_argument(std::string("ple_block: output ") + item.name + " overlaps scratch");
    }
    if (native_key) {
        const size_t native_bytes = ops.native_q8_1_bytes(n_embd);
        const size_t weight_bytes = ops.native_mmvq_weight_bytes(w.key_native_type, n_embd, hc_dim);
        if ((reinterpret_cast<uintptr_t>(w.key_native_data) & 3u) ||
            (reinterpret_cast<uintptr_t>(w.key_native_q8_1) & 3u))
            throw std::invalid_argument("ple_block: native key buffers require four-byte alignment");
        const struct Region { const void* pointer; size_t bytes; } regions[] = {
            {scratch, (size_t) scratch_bytes()}, {emb, (size_t) n_embd * 4},
            {hidden, (size_t) hc_dim * 4}, {hist_rows, (size_t) kHist * hc_dim * 4},
            {w.key_native_data, weight_bytes}, {w.value_bf16, (size_t) n_embd * n_embd * 2},
            {w.norm_key, (size_t) hc_dim * 4}, {w.norm_query, (size_t) hc_dim * 4},
            {w.norm_conv, (size_t) hc_dim * 4}, {w.conv1d_f16, (size_t) kConvKernel * hc_dim * 2}
        };
        for (const auto& region : regions)
            if (detail::overlap(w.key_native_q8_1, native_bytes, region.pointer, region.bytes))
                throw std::invalid_argument("ple_block: native key scratch overlaps workspace, input or weight");
        for (const auto& item : exports)
            if (detail::overlap(w.key_native_q8_1, native_bytes, item.pointer, item.count * sizeof(float)))
                throw std::invalid_argument(std::string("ple_block: native key scratch overlaps output ") + item.name);
    }
    uint8_t* base = (uint8_t*) scratch;
    float* d_scratch = (float*) base;
    uint8_t* d_act = base + ((float_bytes + 15) & ~(size_t) 15);
    uint16_t* d_emb16 = (uint16_t*) (d_act + ((q8_bytes + 15) & ~(size_t) 15));
    float* d_key = d_scratch;
    float* d_query = d_key + hc_dim;
    float* d_norm = d_query + hc_dim;
    float* d_gated = d_norm + hc_dim;
    float* d_conv = d_gated + hc_dim;
    float* d_value = d_conv + hc_dim;
    float* d_gate = d_value + n_embd;

    // ---- key = grouped_norm(ple_key @ emb): the optional native projection follows pinned CUDA Q8_1 MMVQ; the
    // default keeps its canonical Q8_0 path
    if (w.pre_key != nullptr) {
        q.memcpy(d_key, w.pre_key, (size_t) hc_dim * sizeof(float));
    } else if (w.key_bf16 != nullptr) {
        ops.bf16_gemv(emb, w.key_bf16, d_key, n_embd, hc_dim, st);
    } else if (native_key) {
        ops.native_quantize_q8_1(emb, w.key_native_q8_1, n_embd, 1, st);
        ops.native_mmvq(w.key_native_type, w.key_native_data, w.key_native_q8_1, d_key, n_embd, hc_dim, 1, st);
    } else {
        ops.quantize_q8_0(emb, d_act, n_embd, st);
        ops.s2_gemv_q8(d_act, w.key_codes, w.key_scales, d_key, n_embd, hc_dim, 8, st);
    }
    if (!native_postops) {
        gnorm(q, d_key, w.norm_key, d_key, n_embd, kRmsEps, hc);
        gnorm(q, hidden, w.norm_query, d_query, n_embd, kRmsEps, hc);
    }

    // the value projection's independent option leaves the nonlinear PLE operations unchanged
    if (w.pre_value != nullptr) {
        q.memcpy(d_value, w.pre_value, (size_t) n_embd * sizeof(float));
    } else if (native_bf16) {
        ops.bf16_gemv(emb, w.value_bf16, d_value, n_embd, n_embd, st);
    } else {
        q.parallel_for(sycl::range<1>(n_embd), [=](sycl::id<1> i) { d_emb16[i] = detail::bf16_bits(emb[i]); });
        value(q, d_emb16, w.value_bf16, d_value, n_embd);
    }

    const float* normalized_key = d_key;
    if (native_postops) {
        // the key norm has a distinct destination; the query storage is reused for the normalized gated values
        // after the gate consumes it
        const Bufs buffers{d_query, d_norm, d_gate, d_gated, d_norm, d_conv, out.result};
        ops.native_postops(d_key, hidden, d_value, hist_rows, buffers, st);
        normalized_key = d_query;
    } else {
        gate(q, d_key, d_query, d_gate, n_embd, hc);
        q.parallel_for(sycl::range<1>(hc_dim), [=](sycl::id<1> id) {
            const int i = (int) id[0];
            d_gated[i] = d_value[i % n_embd] * d_gate[i / n_embd];
        });
        gnorm(q, d_gated, w.norm_conv, d_norm, n_embd, kRmsEps, hc);
        const uint16_t* kW = w.conv1d_f16;
        const int kern = kConvKernel, dil = kNgramSize, nhist = kHist;
        q.parallel_for(sycl::range<1>(hc_dim), [=](sycl::id<1> id) {
            const int c = (int) id[0];
            float acc = 0.0f;
            for (int k = 0; k < kern; ++k) {
                const int row = nhist - (kern - 1 - k) * dil;   // tap 0 reads the FURTHEST back
                // row-fastest: hist[row + nhist*c] (ggml_reshape_3d(state, d_conv-1, conv_channels, n_seqs))
                const float v = (row == nhist) ? d_norm[c] : hist_rows[(size_t) row + (size_t) nhist * c];
                acc += detail::f32_from_f16(kW[k + kern * c]) * v;
            }
            d_conv[c] = detail::silu_f(acc);
        });
        float* result = out.result;
        q.parallel_for(sycl::range<1>(hc_dim), [=](sycl::id<1> i) { result[i] = hidden[i] + d_gated[i] + d_conv[i]; });
    }

    // the intermediates the oracle comparison needs: `key` is the NORMALISED key, `value` the projection before the gate
    if (out.key) q.memcpy(out.key, normalized_key, hc_dim * sizeof(float));
    if (out.value) q.memcpy(out.value, d_value, n_embd * sizeof(float));
    if (out.gate) q.memcpy(out.gate, d_gate, hc * sizeof(float));
    if (out.gated) q.memcpy(out.gated, d_gated, hc_dim * sizeof(float));
    if (out.normalized) q.memcpy(out.normalized, d_norm, hc_dim * sizeof(float));
    if (out.conv) q.memcpy(out.conv, d_conv, hc_dim * sizeof(float));
    // no synchronisation here: inside a capture it is an error, and the engine's caller does not want it
}

}  // namespace own::ple_b70
