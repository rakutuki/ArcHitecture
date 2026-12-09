// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
// Q4 derivative of own/kernels/s2_expert_grouped_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the geometry (and the fixes noted inline) differs from the original.
//
// own/q4/kernels/s2_expert_grouped_b70.hpp - ArcHitecture Phase 15 Track 3: the S2 (Q2_0 blob) GPU expert tier in MIT
// form: per-hit gate/up + SwiGLU(+Q8_0) + down, hit selection, grouping by expert for a verify window, and the hit
// combine.  Work shapes, summation orders (sub-group XOR 16->8->4->2->1) and every rounding are the former
// s2_expert_grouped.cpp's, bit for bit (0-ULP).  No strata/* includes; the bridge owns validation,
// queue lookup, host waits, and the Q8_0 quantizer for the x_scales == nullptr path (passed in as a callable).
// No FP-contract pragmas, no explicit event dependencies (the production queue is in-order), no host waits, zero resident VRAM.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "../../kernels/m15_common_b70.hpp"

namespace own::s2_expert_b70 {

inline constexpr int kH = 2048;
inline constexpr int kFF = 512;
static_assert(kFF % 32 == 0, "swiglu_q8_launch works in whole 32-value blocks");
inline constexpr int kQK = 64;                         // Q2_0's group: one fp16 scale per 64 weights
inline constexpr int kRowGU = kH / 4;                  // 512 B of codes per gate/up row (2 bits per element)
inline constexpr int kRowD = kFF / 4;                  // 128 B per down row
inline constexpr int kScGU = kH / kQK;                 // 32 fp16 scales per gate/up row
inline constexpr int kScD = kFF / kQK;                 // 8 per down row
static_assert(kH == 2048 && kFF == 512 && kRowGU == 512 && kRowD == 128 && kScGU == 32 && kScD == 8, "Qwen4-35B-A3B expert blob geometry");
inline constexpr std::size_t kODCodes = (std::size_t) 2 * kFF * kRowGU;
inline constexpr std::size_t kOGUScales = kODCodes + (std::size_t) kH * kRowD;
inline constexpr std::size_t kODScales = kOGUScales + (std::size_t) 2 * kFF * kScGU * 2;
inline constexpr int kThreads = 256;
inline constexpr int kWarp = 32;
inline constexpr int kGuChunks = (kH / 32 + 31) / 32;  // 2 chunks of a gate/up row per lane
inline constexpr int kGmax = 8;                        // entries per group (tokens routed to one expert in a window)
inline constexpr int kGuRows = 32;                     // gate/up rows per work-group: 4 per sub-group
inline constexpr int kDRows = 64;                      // down rows per work-group: 8 per sub-group

namespace detail {

inline float f16_at(const std::uint8_t* p) {
    return ::own::m15::f32_from_f16_bits((std::uint16_t) (p[0] | (p[1] << 8)));
}

inline int code_word(unsigned cbyte) {
    return (int) ((cbyte & 3u) | (((cbyte >> 2) & 3u) << 8) | (((cbyte >> 4) & 3u) << 16) | (((cbyte >> 6) & 3u) << 24));
}

inline float row_dot_s2_q8(const std::uint8_t* codes, const std::uint8_t* scales, const std::uint8_t* x_q8_0,
                           int n_chunks, int lane, const float* x_scales) {
    float acc = 0.0f;
    for (int c = lane; c < n_chunks; c += 32) {
        const std::uint8_t* cb = codes + (std::size_t) c * 8;     // 8 code bytes = 32 elements
        const std::uint8_t* xb = x_q8_0 + (std::size_t) c * 34;   // one block_q8_0
        const float dx = x_scales ? x_scales[c] : f16_at(xb);
        const std::int8_t* xq = (const std::int8_t*) (xb + 2);
        int s = 0;      // sum of code * x
        int hx = 0;     // sum of x, the weight-independent term, as ones * x
        const int ones = 0x01010101;
        for (int j = 0; j < 8; ++j) {
            const int cw = code_word(cb[j]);
            int xw;
            std::memcpy(&xw, xq + 4 * j, 4);   // a block_q8_0's data is never 4-byte aligned
            s = ::own::m15::dp4a(cw, xw, s);
            hx = ::own::m15::dp4a(ones, xw, hx);
        }
        const float dw = f16_at(scales + (std::size_t) (c >> 1) * 2);   // one weight scale per two chunks
        acc += dw * dx * (float) (s - hx);
    }
    return acc;
}

inline float chunk_dot(const std::uint8_t* cbytes, const int* xw, float dw, float dx) {
    int s = 0, hx = 0;
    const int ones = 0x01010101;
    for (int j = 0; j < 8; ++j) {
        const int cw = code_word(cbytes[j]);
        s = ::own::m15::dp4a(cw, xw[j], s);
        hx = ::own::m15::dp4a(ones, xw[j], hx);
    }
    return dw * dx * (float) (s - hx);
}

}  // namespace detail

// Bytes of caller-owned scratch for n_hits experts (pure host arithmetic).
inline std::uint64_t scratch_bytes(std::int64_t n_hits, std::int64_t n_embd, std::int64_t n_ff) {
    if (n_hits <= 0) return 0;
    const std::uint64_t gu = (std::uint64_t) n_hits * (std::uint64_t) (2 * n_ff) * 4;
    const std::uint64_t q8 = (std::uint64_t) n_hits * (std::uint64_t) (n_ff / 32) * 34;
    const std::uint64_t hs = (std::uint64_t) n_hits * (std::uint64_t) (n_ff / 32) * 4;
    const std::uint64_t xh = (std::uint64_t) (n_embd / 32) * 4;
    return ((gu + 15) & ~15ull) + ((q8 + 15) & ~15ull) + 2 * ((hs + 15) & ~15ull) + ((xh + 15) & ~15ull);
}

// gate/up rows, one sub-group per row; the output is gate-major (every hit's gate rows first, then every hit's up rows)
inline sycl::event gu_launch(sycl::queue& q, const std::uint8_t* blob_base, const std::int32_t* slot_index,
                             long long blob_bytes, const std::uint8_t* x_q8_0, const float* x_scales, float* gate_up,
                             int n_hits, const std::int32_t* d_count = nullptr, const std::int32_t* dst_index = nullptr,
                             int tok_div = 0) {
    const long long total = (long long) n_hits * 2LL * kFF;
    const int warps = kThreads / kWarp;
    const std::size_t groups = (std::size_t) ((total + warps - 1) / warps);
    return q.parallel_for(sycl::nd_range<1>(groups * kThreads, kThreads),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const long long slot = (long long) it.get_group(0) * warps + (long long) sg.get_group_linear_id();
        if (slot >= total) return;   // uniform over the sub-group
        const long long rows_per_hit = 2LL * kFF;
        const int h = (int) (slot / rows_per_hit);
        if (d_count != nullptr && h >= *d_count) return;   // token graph: capacity layout, device count
        const int i = (int) (slot % rows_per_hit);
        const int lane = (int) sg.get_local_linear_id();
        const std::uint8_t* blob = blob_base + (std::size_t) slot_index[h] * (std::size_t) blob_bytes;
        const std::uint8_t* xq = x_q8_0;
        const float* xs = x_scales;
        if (tok_div > 0) {   // a verify window: each hit reads its own token's activation
            const int tok = dst_index[h] / tok_div;
            xq += (std::size_t) tok * (std::size_t) (kH / 32) * 34;
            if (xs != nullptr) xs += (std::size_t) tok * (std::size_t) (kH / 32);
        }
        const float acc = detail::row_dot_s2_q8(blob + (std::size_t) i * kRowGU,
                                                blob + kOGUScales + (std::size_t) i * kScGU * 2, xq, kH / 32, lane, xs);
        const float s = ::own::m15::warp_sum32(sg, acc);
        if (lane != 0) return;
        const int r = i >> 1;
        const std::size_t base = (i & 1) ? ((std::size_t) n_hits * kFF + (std::size_t) h * kFF) : ((std::size_t) h * kFF);
        gate_up[base + (std::size_t) r] = s;
    });
}

inline sycl::event swiglu_launch(sycl::queue& q, float* gate_up, long long n_pairs) {
    return q.parallel_for(sycl::range<1>((std::size_t) n_pairs), [=](sycl::id<1> id) {
        const long long i = (long long) id[0];
        const float g = gate_up[i];
        const float u = gate_up[n_pairs + i];
        gate_up[i] = (g / (1.0f + sycl::exp(-g))) * u;   // non-clamped SwiGLU
    });
}

// swiglu + scaled Q8_0 quantization in one kernel: one sub-group a 32-value block
inline sycl::event swiglu_q8_launch(sycl::queue& q, float* gate_up, long long n_pairs, std::uint8_t* blocks,
                                    float* scales) {
    const long long n_blocks = n_pairs / 32;
    const std::size_t groups = (std::size_t) ((n_blocks + 7) / 8);
    return q.parallel_for(sycl::nd_range<1>(groups * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const long long b = (long long) it.get_group(0) * 8 + (long long) sg.get_group_linear_id();
        if (b >= n_blocks) return;   // uniform over the sub-group
        const int lane = (int) sg.get_local_linear_id();
        const long long i = b * 32 + lane;
        const float g = gate_up[i];
        const float u = gate_up[n_pairs + i];
        const float xv = (g / (1.0f + sycl::exp(-g))) * u;
        gate_up[i] = xv;
        std::uint8_t* out = blocks + b * 34;
        float amax = sycl::fabs(xv);
        for (int o = 16; o > 0; o >>= 1) amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, o));
        const float sc = amax > 0.f ? amax / 127.f : 0.f;
        const float inv = sc > 0.f ? 1.f / sc : 0.f;
        if (lane == 0) {
            scales[b] = sc;
            const std::uint16_t d16bits = ::own::m15::f16_from_f32_bits(sc);
            out[0] = (std::uint8_t) (d16bits & 0xFF);
            out[1] = (std::uint8_t) (d16bits >> 8);
        }
        const float t = xv * inv;
        const float r = t + (t >= 0.f ? 0.5f : -0.5f);
        int v = (int) r;
        v = v < -127 ? -127 : (v > 127 ? 127 : v);
        out[2 + lane] = (std::uint8_t) (std::int8_t) v;
    });
}

inline sycl::event down_launch(sycl::queue& q, const std::uint8_t* blob_base, const std::int32_t* slot_index,
                               const std::int32_t* dst_index, long long blob_bytes, const std::uint8_t* h_q8_0,
                               const float* h_scales, float* out, int n_hits, const std::int32_t* d_count = nullptr) {
    const long long total = (long long) n_hits * kH;
    const int warps = kThreads / kWarp;
    const std::size_t groups = (std::size_t) ((total + warps - 1) / warps);
    return q.parallel_for(sycl::nd_range<1>(groups * kThreads, kThreads),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const long long row = (long long) it.get_group(0) * warps + (long long) sg.get_group_linear_id();
        if (row >= total) return;
        const int h = (int) (row / kH);
        if (d_count != nullptr && h >= *d_count) return;
        const int r = (int) (row % kH);
        const int lane = (int) sg.get_local_linear_id();
        const std::uint8_t* blob = blob_base + (std::size_t) slot_index[h] * (std::size_t) blob_bytes;
        const std::uint8_t* xb = h_q8_0 + (std::size_t) h * (std::size_t) (kFF / 32) * 34;
        const float acc = detail::row_dot_s2_q8(blob + kODCodes + (std::size_t) r * kRowD,
                                                blob + kODScales + (std::size_t) r * kScD * 2, xb, kFF / 32, lane,
                                                h_scales ? h_scales + (std::size_t) h * (std::size_t) (kFF / 32) : nullptr);
        const float s = ::own::m15::warp_sum32(sg, acc);
        if (lane == 0) out[(std::size_t) dst_index[h] * kH + r] = s;
    });
}

// gu -> swiglu(+quantize) -> down, in order on the in-order queue; returns the last event.  quant(q, x, blocks, n) is the
// Q8_0 quantizer used only when x_scales == nullptr (the bridge supplies the production quantize_q8_0).
template <typename QuantFn>
inline sycl::event hit_pipeline(sycl::queue& q, const std::uint8_t* blob_base, const std::int32_t* slot_index,
                                const std::int32_t* dst_index, const std::int32_t* d_count, std::int64_t n,
                                std::int64_t blob_bytes, const std::uint8_t* x_q8_0, void* scratch, float* out,
                                const float* x_scales, int tok_div, QuantFn&& quant) {
    const std::uint64_t gu_bytes = ((std::uint64_t) n * (std::uint64_t) (2 * kFF) * 4 + 15) & ~15ull;
    const std::uint64_t q8_bytes = ((std::uint64_t) n * (std::uint64_t) (kFF / 32) * 34 + 15) & ~15ull;
    float* gate_up = (float*) scratch;
    std::uint8_t* h_q8_0 = (std::uint8_t*) scratch + gu_bytes;
    float* h_scales = (float*) ((std::uint8_t*) scratch + gu_bytes + q8_bytes);
    gu_launch(q, blob_base, slot_index, blob_bytes, x_q8_0, x_scales, gate_up, (int) n, d_count, dst_index, tok_div);
    if (x_scales != nullptr) {
        swiglu_q8_launch(q, gate_up, n * (long long) kFF, h_q8_0, h_scales);
    } else {
        swiglu_launch(q, gate_up, n * (long long) kFF);
        quant(q, (const float*) gate_up, h_q8_0, n * (std::int64_t) kFF);
    }
    return down_launch(q, blob_base, slot_index, dst_index, blob_bytes, h_q8_0, x_scales != nullptr ? h_scales : nullptr,
                       out, (int) n, d_count);
}

// one sub-group of 32 lanes: scan the routed ids against the residency row (k in 1..32, validated by the bridge)
inline sycl::event launch_hit_select(sycl::queue& q, const std::int32_t* ids, const std::int32_t* res_row, int k,
                                     int n_expert, std::int32_t* slot, std::int32_t* dst, std::int32_t* count) {
    return q.parallel_for(sycl::nd_range<1>(32, 32), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = (int) sg.get_local_linear_id();
        int s = -1;
        if (lane < k) {
            const int ex = ids[lane];
            if (ex >= 0 && ex < n_expert) s = res_row[ex];
        }
        const int flag = s >= 0 ? 1 : 0;
        const int at = sycl::exclusive_scan_over_group(sg, flag, sycl::plus<int>());
        const int total = sycl::reduce_over_group(sg, flag, sycl::plus<int>());
        if (s >= 0) { slot[at] = s; dst[at] = lane; }
        if (lane == 0) *count = total;
    });
}

// the same over n <= 128 routed entries (a verify window)
inline sycl::event launch_hit_select_multi(sycl::queue& q, const std::int32_t* ids, const std::int32_t* res_row, int n,
                                           int n_expert, std::int32_t* slot, std::int32_t* dst, std::int32_t* count) {
    return q.parallel_for(sycl::nd_range<1>(128, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
        const int i = (int) it.get_local_id(0);
        int s = -1;
        if (i < n) {
            const int ex = ids[i];
            if (ex >= 0 && ex < n_expert) s = res_row[ex];
        }
        const int flag = s >= 0 ? 1 : 0;
        const int at = sycl::exclusive_scan_over_group(it.get_group(), flag, sycl::plus<int>());
        const int total = sycl::reduce_over_group(it.get_group(), flag, sycl::plus<int>());
        if (s >= 0) { slot[at] = s; dst[at] = i; }
        if (i == 0) *count = total;
    });
}

// the groups for launch_grouped_s2 when every expert id is resident at base + id * blob (n in 1..128, validated)
inline sycl::event launch_group_resident(sycl::queue& q, const std::int32_t* ids, int n, int k_per_tok,
                                         const std::uint8_t* base, std::int64_t blob, unsigned long long* grp_ptr,
                                         std::int32_t* grp_start, std::int32_t* counts, std::int32_t* ent_dst,
                                         std::int32_t* ent_tok) {
    const long long blob_ll = (long long) blob;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int, 1> e_s(128, h), first_s(128, h), size_s(128, h), gidx_s(128, h), gstart_s(129, h);
        h.parallel_for(sycl::nd_range<1>(128, 128), [=](sycl::nd_item<1> it) {
            const int i = (int) it.get_local_id(0);
            const int ex = i < n ? ids[i] : -1;
            e_s[i] = ex;
            sycl::group_barrier(it.get_group());
            int first = i, rank = 0, size = 0;
            if (i < n) {
                for (int j = 0; j < i; ++j)
                    if (e_s[j] == ex) { if (first == i) first = j; ++rank; }
                if (first == i)
                    for (int j = i; j < n; ++j) size += e_s[j] == ex;
            }
            first_s[i] = first;
            size_s[i] = (i < n && first == i) ? size : 0;
            sycl::group_barrier(it.get_group());
            if (i == 0) {
                int gi = 0, acc = 0;
                for (int j = 0; j < n; ++j)
                    if (first_s[j] == j) {
                        gidx_s[j] = gi;
                        gstart_s[gi] = acc;
                        grp_ptr[gi] = (unsigned long long) (base + (std::size_t) e_s[j] * (std::size_t) blob_ll);
                        grp_start[gi] = acc;
                        acc += size_s[j];
                        ++gi;
                    }
                grp_start[gi] = acc;
                counts[0] = gi;
                counts[1] = acc;
            }
            sycl::group_barrier(it.get_group());
            if (i < n) {
                const int at = gstart_s[gidx_s[first]] + rank;
                ent_dst[at] = i;
                ent_tok[at] = i / k_per_tok;
            }
        });
    });
}

// experts grouped by expert for a verify window: each blob row is read once for all of its entries.  Returns the
// down kernel's event.  quant is only used when x_scales == nullptr (see hit_pipeline).
template <typename QuantFn>
inline sycl::event launch_grouped_s2(sycl::queue& q, const unsigned long long* grp_ptr, const std::int32_t* grp_start,
                                     const std::int32_t* n_groups, const std::int32_t* ent_dst,
                                     const std::int32_t* ent_tok, std::int64_t cap_groups, std::int64_t cap_entries,
                                     const std::uint8_t* x_q8_0, const float* x_scales, void* scratch, float* out,
                                     QuantFn&& quant) {
    const std::uint64_t gu_bytes = ((std::uint64_t) cap_entries * (std::uint64_t) (2 * kFF) * 4 + 15) & ~15ull;
    const std::uint64_t q8_bytes = ((std::uint64_t) cap_entries * (std::uint64_t) (kFF / 32) * 34 + 15) & ~15ull;
    float* gate_up = (float*) scratch;
    std::uint8_t* h_q8_0 = (std::uint8_t*) scratch + gu_bytes;
    float* h_scales = (float*) ((std::uint8_t*) scratch + gu_bytes + q8_bytes);
    const int cap_e = (int) cap_entries;
    q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<int, 1> xs_q(sycl::range<1>(kGmax * (kH / 4)), hd);   // the entries' int8 activations as words
        sycl::local_accessor<float, 1> xs_d(sycl::range<1>(kGmax * (kH / 32)), hd);
        hd.parallel_for(sycl::nd_range<2>({(std::size_t) cap_groups, (std::size_t) (2 * kFF / kGuRows) * 256}, {1, 256}),
                        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kWarp)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int g = (int) it.get_group(0);
            if (g >= *n_groups) return;   // uniform
            const int e0 = grp_start[g], ne = sycl::min(grp_start[g + 1] - e0, kGmax);
            const int t = (int) it.get_local_id(1), lane = t & 31, warp = t >> 5;
            for (int i = t; i < ne * (kH / 32); i += 256) {
                const int k = i / (kH / 32), c = i - k * (kH / 32);
                const std::uint8_t* xb = x_q8_0 + (std::size_t) ent_tok[e0 + k] * (std::size_t) (kH / 32) * 34 + (std::size_t) c * 34;
                xs_d[k * (kH / 32) + c] = x_scales ? x_scales[(std::size_t) ent_tok[e0 + k] * (kH / 32) + c] : detail::f16_at(xb);
                const std::int8_t* qq = (const std::int8_t*) (xb + 2);
                for (int w = 0; w < 8; ++w) {
                    int v;
                    std::memcpy(&v, qq + 4 * w, 4);
                    xs_q[k * (kH / 4) + c * 8 + w] = v;
                }
            }
            sycl::group_barrier(it.get_group());
            const std::uint8_t* blob = (const std::uint8_t*) grp_ptr[g];
            const int row0 = (int) it.get_group(1) * kGuRows;
            for (int rr = warp; rr < kGuRows; rr += 8) {
                const int i = row0 + rr;
                const std::uint8_t* codes = blob + (std::size_t) i * kRowGU;
                const std::uint8_t* scales = blob + kOGUScales + (std::size_t) i * kScGU * 2;
                std::uint8_t cb[kGuChunks][8];
                float dw[kGuChunks];
                for (int qc = 0; qc < kGuChunks; ++qc) {
                    const int c = lane + 32 * qc;
                    if (c < kH / 32) {
                        std::memcpy(cb[qc], codes + (std::size_t) c * 8, 8);
                        dw[qc] = detail::f16_at(scales + (std::size_t) (c >> 1) * 2);
                    }
                }
                for (int k = 0; k < ne; ++k) {
                    float acc = 0.0f;
                    for (int qc = 0; qc < kGuChunks; ++qc) {
                        const int c = lane + 32 * qc;
                        if (c >= kH / 32) break;
                        int xw[8];
                        for (int j = 0; j < 8; ++j) xw[j] = xs_q[k * (kH / 4) + c * 8 + j];
                        acc += detail::chunk_dot(cb[qc], xw, dw[qc], xs_d[k * (kH / 32) + c]);
                    }
                    const float sum = ::own::m15::warp_sum32(sg, acc);
                    if (lane == 0) {
                        const int en = e0 + k, r = i >> 1;
                        const std::size_t b = (i & 1) ? ((std::size_t) cap_e * kFF + (std::size_t) en * kFF) : ((std::size_t) en * kFF);
                        gate_up[b + (std::size_t) r] = sum;
                    }
                }
            }
        });
    });
    if (x_scales != nullptr) {
        swiglu_q8_launch(q, gate_up, cap_entries * (long long) kFF, h_q8_0, h_scales);
    } else {
        swiglu_launch(q, gate_up, cap_entries * (long long) kFF);
        quant(q, (const float*) gate_up, h_q8_0, cap_entries * (std::int64_t) kFF);
    }
    const float* hs = x_scales != nullptr ? h_scales : nullptr;
    return q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<int, 1> hs_q(sycl::range<1>(kGmax * (kFF / 4)), hd);
        sycl::local_accessor<float, 1> hs_d(sycl::range<1>(kGmax * (kFF / 32)), hd);
        hd.parallel_for(sycl::nd_range<2>({(std::size_t) cap_groups, (std::size_t) (kH / kDRows) * 256}, {1, 256}),
                        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kWarp)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int g = (int) it.get_group(0);
            if (g >= *n_groups) return;
            const int e0 = grp_start[g], ne = sycl::min(grp_start[g + 1] - e0, kGmax);
            const int t = (int) it.get_local_id(1), lane = t & 31, warp = t >> 5;
            for (int i = t; i < ne * (kFF / 32); i += 256) {
                const int k = i / (kFF / 32), c = i - k * (kFF / 32);
                const std::uint8_t* xb = h_q8_0 + (std::size_t) (e0 + k) * (std::size_t) (kFF / 32) * 34 + (std::size_t) c * 34;
                hs_d[k * (kFF / 32) + c] = hs ? hs[(std::size_t) (e0 + k) * (kFF / 32) + c] : detail::f16_at(xb);
                const std::int8_t* qq = (const std::int8_t*) (xb + 2);
                for (int w = 0; w < 8; ++w) {
                    int v;
                    std::memcpy(&v, qq + 4 * w, 4);
                    hs_q[k * (kFF / 4) + c * 8 + w] = v;
                }
            }
            sycl::group_barrier(it.get_group());
            const std::uint8_t* blob = (const std::uint8_t*) grp_ptr[g];
            const int row0 = (int) it.get_group(1) * kDRows;
            for (int rr = warp; rr < kDRows; rr += 8) {
                const int r = row0 + rr;
                const std::uint8_t* codes = blob + kODCodes + (std::size_t) r * kRowD;
                const std::uint8_t* scales = blob + kODScales + (std::size_t) r * kScD * 2;
                const int c = lane;
                std::uint8_t cb[8] = {};
                float dw = 0.0f;
                if (c < kFF / 32) {
                    std::memcpy(cb, codes + (std::size_t) c * 8, 8);
                    dw = detail::f16_at(scales + (std::size_t) (c >> 1) * 2);
                }
                for (int k = 0; k < ne; ++k) {
                    float acc = 0.0f;
                    if (c < kFF / 32) {
                        int xw[8];
                        for (int j = 0; j < 8; ++j) xw[j] = hs_q[k * (kFF / 4) + c * 8 + j];
                        acc += detail::chunk_dot(cb, xw, dw, hs_d[k * (kFF / 32) + c]);
                    }
                    const float sum = ::own::m15::warp_sum32(sg, acc);
                    if (lane == 0) out[(std::size_t) ent_dst[e0 + k] * kH + r] = sum;
                }
            }
        });
    });
}

// parts[dst[h]] += hit_out[dst[h]] for h < *count (cap > 0, validated by the bridge)
inline sycl::event launch_hit_add(sycl::queue& q, float* parts, const float* hit_out, const std::int32_t* dst,
                                  const std::int32_t* count, std::int64_t cap, std::int64_t n_embd) {
    const int ne = (int) n_embd;
    const std::size_t gx = (std::size_t) ((n_embd + 255) / 256 < 8 ? (n_embd + 255) / 256 : 8);
    return q.parallel_for(sycl::nd_range<2>({(std::size_t) cap, gx * 256}, {1, 256}), [=](sycl::nd_item<2> it) {
        const int h = (int) it.get_group(0);
        if (h >= *count) return;
        const std::size_t row = (std::size_t) dst[h] * (std::size_t) ne;
        for (int i = (int) it.get_global_id(1); i < ne; i += (int) it.get_global_range(1)) parts[row + i] += hit_out[row + i];
    });
}

}  // namespace own::s2_expert_b70
