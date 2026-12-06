// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/verify_ops_b70.hpp - ArcHitecture Phase 16 Track K1: the remaining SYCL device kernels of
// src/kernels/xe/verify_kernels.cpp (host-flag waits, mapped copies, gathers, selections, the draft head's row_top_prob in
// its one-group and split forms, the stage stamp, the PCIe fetch).  Header only (SYCL 2020).
// Every kernel is the engine's, line for line: the same expressions in the same order, the same work-group and sub-group
// geometry, the same atomics and fences, so OWN=1 and the verbatim m16_legacy bodies (m16_xe_legacy_verify_kernels.cpp)
// give the same bits (0-ULP).  The engine builds the bridge with -ffp-contract=off; this header carries no pragma.
// Host-side allocation, timing loops and waits stay in the bridge (verify_kernels.cpp): every function here only submits
// and returns its event (no h.depends_on, no wait).
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>

// sycl_ext_oneapi_clock is newer than some DPC++ releases (intel/llvm 6.2 lacks it): without it there is no stamp
#if __has_include(<sycl/ext/oneapi/experimental/clock.hpp>)
#include <sycl/ext/oneapi/experimental/clock.hpp>
#endif

namespace own::verify_ops_b70 {

namespace detail {

constexpr int WARP = 32;

inline float warp_sum(const sycl::sub_group& sg, float v) {
    for (int o = 16; o > 0; o >>= 1) v += sycl::permute_group_by_xor(sg, v, o);
    return v;
}

inline uint32_t read_host(const uint32_t* p) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(p);
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
    return v;
}

template <int WG>
inline sycl::event row_top_prob_launch(sycl::queue& q, const float* logits, int n_rows, int n_vocab, const int32_t* ids,
                                       float* probs) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> part(sycl::range<1>(WG / 32), h);
        h.parallel_for(sycl::nd_range<1>((size_t) n_rows * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int t = (int) it.get_group(0), tid = (int) it.get_local_id(0);
            const float* l = logits + (size_t) t * n_vocab;
            const float m = l[ids[t]];
            float s = 0.0f;
            for (int i = tid; i < n_vocab; i += WG) s += sycl::exp(l[i] - m);
            s = warp_sum(sg, s);
            if ((tid & 31) == 0) part[tid >> 5] = s;
            sycl::group_barrier(it.get_group());
            if (tid == 0) {
                float tot = 0.0f;
                for (int w = 0; w < WG / 32; ++w) tot += part[w];
                probs[t] = 1.0f / tot;
            }
        });
    });
}

// row_top_prob over SPLIT work-groups a row.  Group b holds the one-group kernel's work-items [b * WG / SPLIT,
// (b + 1) * WG / SPLIT) with their stride WG, so each sub-group's sum is the one-group kernel's; they go to the row's
// slots in a device scratch, and the row's last group (a counter it resets) adds the WG / 32 sums in the same order.
constexpr int TOP_SPLIT = 8;
template <int WG>
inline sycl::event row_top_prob_split(sycl::queue& q, const float* logits, int n_rows, int n_vocab, const int32_t* ids,
                                      float* probs, float* sc_part, uint32_t* sc_count) {
    constexpr int LW = WG / TOP_SPLIT;
    static_assert(LW % 32 == 0, "whole sub-groups a group");
    return q.parallel_for(sycl::nd_range<1>((size_t) n_rows * TOP_SPLIT * LW, LW), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int grp = (int) it.get_group(0), t = grp / TOP_SPLIT, b = grp % TOP_SPLIT;
        const int tid = b * LW + (int) it.get_local_id(0);   // the one-group kernel's work-item
        const float* l = logits + (size_t) t * n_vocab;
        const float m = l[ids[t]];
        float s = 0.0f;
        for (int i = tid; i < n_vocab; i += WG) s += sycl::exp(l[i] - m);
        s = warp_sum(sg, s);
        if ((tid & 31) == 0) sc_part[t * 32 + (tid >> 5)] = s;
        // the last of the row's groups to finish adds the sums
        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
        sycl::group_barrier(it.get_group());
        if (it.get_local_id(0) != 0) return;
        // relaxed, ordered by the release fence above and the acquire fence below
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space> cnt(sc_count[t]);
        if (cnt.fetch_add(1u) != TOP_SPLIT - 1) return;
        sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
        float tot = 0.0f;
        for (int w = 0; w < WG / 32; ++w) tot += sc_part[t * 32 + w];
        probs[t] = 1.0f / tot;
        cnt.store(0u);
    });
}

// The stage stamps: %globaltimer (nanoseconds) where the kernel is compiled for NVPTX; elsewhere the device-scope clock,
// which counts device ticks.
struct StampKernel {
    unsigned long long* buf;
    int i;
    void operator()() const {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
        unsigned long long t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        buf[i] = t;
#elif defined(__SYCL_DEVICE_ONLY__) && !defined(__AMDGCN__)
        // the clock's SPIR-V itself, not sycl_ext_oneapi_clock's clock<>() (which marks the kernel as needing the clock aspect)
        buf[i] = (unsigned long long) __spirv_ReadClockKHR(
            static_cast<int>(sycl::ext::oneapi::experimental::clock_scope::device));
#else
        buf[i] = 0;
#endif
    }
};

}  // namespace detail

// ---- single_task kernels ----

// STRATA_DBG_GDN=1: the window count a commit-only launch reads from device memory is checked by a one-work-item kernel
inline sycl::event gdn_dbg_keep_b70(sycl::queue& q, const int32_t* n_keep, int n_max, int32_t* keep, int32_t* bad) {
    return q.single_task([=] {
        const int n = *n_keep;
        if (n > n_max) { bad[1] = n_max; bad[0] = n; }
        *keep = n > n_max ? 0 : n;
    });
}

inline sycl::event wait_flag_ge_b70(sycl::queue& q, const uint32_t* flag, uint32_t value) {
    return q.single_task([=] {
        while (detail::read_host(flag) < value) {
        }
    });
}

// doorbell_visible's probe kernel: the ring as doorbell_ring stores it (volatile, not atomic), then up to 2^21 flag reads
inline sycl::event doorbell_probe_b70(sycl::queue& q, uint32_t* ring, uint32_t* flag, uint32_t* seen) {
    return q.single_task([=] {
        *reinterpret_cast<volatile uint32_t*>(ring) = 1u;
        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
        for (uint32_t i = 0; i < (1u << 21); ++i)
            if (detail::read_host(flag) == 1u) { *seen = 1u; break; }
    });
}

inline sycl::event wait_flag_ge_or_b70(sycl::queue& q, const uint32_t* flag, uint32_t value, const uint32_t* skip) {
    return q.single_task([=] {
        if (detail::read_host(skip) == value) return;
        while (detail::read_host(flag) < value) {
        }
    });
}

inline sycl::event force_token_b70(sycl::queue& q, int32_t* tok, const int32_t* force, int j) {
    return q.single_task([=] {
        const int32_t f = reinterpret_cast<const volatile int32_t*>(force)[j];
        if (f >= 0) *tok = f;
    });
}

inline sycl::event gpu_stamp_b70(sycl::queue& q, unsigned long long* buf, int i) {
    return q.single_task(detail::StampKernel{buf, i});
}

// The stamp kernel is built once for a device whose aspect list lacks the clock: true where the build goes through.
// (Host-side bundle build only; no wait.)
inline bool stamp_kernel_buildable_b70(const sycl::context& ctx, const sycl::device& d) {
    (void) sycl::get_kernel_bundle<sycl::bundle_state::executable>(ctx, {d}, {sycl::get_kernel_id<detail::StampKernel>()});
    return true;
}

// ---- parallel_for kernels ----

// a kernel of a small projection's size (16 work-groups, a few microseconds); graph_branch_pays records it
inline sycl::event graph_small_b70(sycl::queue& on, float* p) {
    return on.parallel_for(sycl::nd_range<1>((size_t) 16 * 256, 256), [=](sycl::nd_item<1> it) {
        float v = (float) it.get_global_id(0);
        for (int i = 0; i < 256; ++i) v = sycl::fma(v, 0.999f, 0.5f);
        p[it.get_global_id(0)] = v;
    });
}

// copy_i32_from_mapped_unless: a work-group of 128, `skip` read per work-item
inline sycl::event copy_i32_from_mapped_unless_b70(sycl::queue& q, int32_t* dst, const int32_t* src, int ni,
                                                   const uint32_t* skip, uint32_t value) {
    return q.parallel_for(sycl::nd_range<1>(128, 128), [=](sycl::nd_item<1> it) {
        if (*reinterpret_cast<const volatile uint32_t*>(skip) == value) return;
        for (int i = (int) it.get_local_id(0); i < ni; i += 128) dst[i] = reinterpret_cast<const volatile int32_t*>(src)[i];
    });
}

// copy_or_zero_from_mapped's general form: 16-byte reads, `skip` read once a group (n a multiple of 4)
inline sycl::event copy_or_zero_f32x4_b70(sycl::queue& q, float* dst, const float* src, long long n, const uint32_t* skip,
                                          uint32_t value) {
    using f32x4 = float __attribute__((ext_vector_type(4)));
    const long long n4 = n / 4;   // the CUDA kernel moved whole float4s: n is a multiple of 4
    const size_t groups = (size_t) std::min<long long>((n4 + 255) / 256, 64);
    return q.parallel_for(sycl::nd_range<1>(groups * 256, 256), [=](sycl::nd_item<1> it) {
        uint32_t flag = 0;
        if (it.get_local_id(0) == 0) flag = *reinterpret_cast<const volatile uint32_t*>(skip);
        const bool zero = sycl::group_broadcast(it.get_group(), flag) == value;
        const long long step = (long long) it.get_global_range(0);
        for (long long i = (long long) it.get_global_id(0); i < n4; i += step)
            reinterpret_cast<f32x4*>(dst)[i] = zero ? f32x4(0.0f) : reinterpret_cast<const volatile f32x4*>(src)[i];
    });
}

inline sycl::event embedding_gather_dev_b70(sycl::queue& q, const uint8_t* codes, const float* scales, const float* offsets,
                                            const int32_t* tokens, int n_tok, int64_t n, int code_bits, int code_bias,
                                            int group_elems, uint64_t row_codes, uint64_t row_groups, float* out) {
    return q.parallel_for(sycl::range<2>((size_t) n_tok, (size_t) n), [=](sycl::id<2> id) {
        const int t = (int) id[0];
        const int64_t i = (int64_t) id[1];
        const uint64_t token = (uint64_t) tokens[t];
        const uint8_t* c = codes + token * row_codes;
        const float* sc = scales + token * row_groups;
        const float* of = offsets ? offsets + token * row_groups : nullptr;
        const int per_byte = 8 / code_bits;
        const unsigned mask = (1u << code_bits) - 1u;
        const int code = (c[i / per_byte] >> ((i % per_byte) * code_bits)) & mask;
        const int64_t group = i / group_elems;
        const float product = (float) (code + code_bias) * sc[group];
        out[(size_t) t * n + i] = product + (of ? of[group] : 0.0f);
    });
}

// fetch_blobs' work-groups (of 256): 16-byte clang-vector loads across the link
inline sycl::event fetch_blobs_b70(sycl::queue& q, const unsigned long long* src, const int32_t* n, uint8_t* dst,
                                   long long per, size_t groups) {
    using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
    auto* d = reinterpret_cast<u32x4*>(dst);
    const size_t items = groups * 256;
    return q.parallel_for(sycl::nd_range<1>(items, 256), [=](sycl::nd_item<1> it) {
        const long long total = (long long) *n * per;
        for (long long i = (long long) it.get_global_id(0); i < total; i += (long long) items) {
            const long long k = i / per, off = i - k * per;
            d[i] = reinterpret_cast<const u32x4*>(src[k])[off];
        }
    });
}

inline sycl::event rebase_ptrs_b70(sycl::queue& q, unsigned long long* ptr, const int32_t* n, unsigned long long b,
                                   long long bytes) {
    return q.parallel_for(sycl::range<1>(128), [=](sycl::id<1> id) {
        const int k = (int) id[0];
        if (k < *n) ptr[k] = b + (unsigned long long) k * (unsigned long long) bytes;
    });
}

inline sycl::event add_streams_broadcast_b70(sycl::queue& q, const float* h, const float* ex, float* R, int64_t n_embd,
                                             int hc, int n_tok) {
    return q.parallel_for(sycl::range<2>((size_t) n_tok, (size_t) (n_embd * hc)), [=](sycl::id<2> id) {
        const int t = (int) id[0];
        const int64_t i = (int64_t) id[1];
        R[(size_t) t * n_embd * hc + i] = h[(size_t) t * n_embd * hc + i] + ex[(size_t) t * n_embd + i % n_embd];
    });
}

inline sycl::event mtp_select_b70(sycl::queue& q, const float* R_src, int64_t R_stride, const int32_t* ids,
                                  const int32_t* row_dev, float* R_dst, int32_t* tok_dst, int32_t* out, int j,
                                  const float* probs, float* out_p) {
    const size_t items = 16 * 256;
    return q.parallel_for(sycl::range<1>(items), [=](sycl::id<1> id) {
        const int row = *row_dev;
        for (int64_t i = (int64_t) id[0]; i < R_stride; i += (int64_t) items) R_dst[i] = R_src[(size_t) row * R_stride + i];
        if (id[0] == 0) {
            const int32_t tok = ids[row];
            *tok_dst = tok;
            // the token last: the drafter reads the probability once the token is there (MtpDrafter::draft)
            if (probs != nullptr && out_p != nullptr) reinterpret_cast<volatile float*>(out_p)[j] = probs[row];
            sycl::atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::system);
            if (out != nullptr) reinterpret_cast<volatile int32_t*>(out)[j] = tok;
        }
    });
}

inline sycl::event copy_row_to_first_b70(sycl::queue& q, const int32_t* row_dev, float* a, int64_t a_n, float* b,
                                         int64_t b_n, float* c, int64_t c_n) {
    const size_t items = (size_t) 16 * 256;
    return q.parallel_for(sycl::range<1>(items), [=](sycl::id<1> id) {
        const int64_t row = *row_dev;
        if (row == 0) return;   // already there
        for (int64_t i = (int64_t) id[0]; i < a_n + b_n + c_n; i += (int64_t) items) {
            if (i < a_n) a[i] = a[row * a_n + i];
            else if (i < a_n + b_n) b[i - a_n] = b[row * b_n + (i - a_n)];
            else c[i - a_n - b_n] = c[row * c_n + (i - a_n - b_n)];
        }
    });
}

// the widest element the row size divides into (16, 4 or 1 bytes); n > 0
inline sycl::event gather_rows_b70(sycl::queue& q, const uint8_t* src, int64_t row_bytes, const int32_t* ids, int64_t n,
                                   uint8_t* dst) {
    auto launch = [&](auto elem) {
        using E = decltype(elem);
        const long long row_e = (long long) row_bytes / (long long) sizeof(E);
        const E* s = reinterpret_cast<const E*>(src);
        E* d = reinterpret_cast<E*>(dst);
        const long long total = (long long) n * row_e;
        return q.parallel_for(sycl::range<1>((size_t) total), [=](sycl::id<1> id) {
            const long long i = (long long) id[0], r = i / row_e, o = i - r * row_e;
            d[i] = s[(long long) ids[r] * row_e + o];
        });
    };
    if (row_bytes % 16 == 0) return launch(sycl::uint4{});
    if (row_bytes % 4 == 0) return launch(uint32_t{});
    return launch(uint8_t{});
}

inline sycl::event map_ids_b70(sycl::queue& q, int32_t* ids, const int32_t* table, int n) {
    return q.parallel_for(sycl::range<1>(64), [=](sycl::id<1> id) {
        const int i = (int) id[0];
        if (i < n) ids[i] = table[ids[i]];
    });
}

// one work-group a row (wg: 256, 512 or 1024)
inline sycl::event row_top_prob_b70(sycl::queue& q, int wg, const float* logits, int n_rows, int n_vocab,
                                    const int32_t* ids, float* probs) {
    return wg == 1024 ? detail::row_top_prob_launch<1024>(q, logits, n_rows, n_vocab, ids, probs)
           : wg == 512 ? detail::row_top_prob_launch<512>(q, logits, n_rows, n_vocab, ids, probs)
                       : detail::row_top_prob_launch<256>(q, logits, n_rows, n_vocab, ids, probs);
}

// SPLIT work-groups a row, with the device scratch (part: rows * 32 floats, count: rows counters)
inline sycl::event row_top_prob_split_b70(sycl::queue& q, int wg, const float* logits, int n_rows, int n_vocab,
                                          const int32_t* ids, float* probs, float* sc_part, uint32_t* sc_count) {
    return wg == 1024 ? detail::row_top_prob_split<1024>(q, logits, n_rows, n_vocab, ids, probs, sc_part, sc_count)
           : wg == 512 ? detail::row_top_prob_split<512>(q, logits, n_rows, n_vocab, ids, probs, sc_part, sc_count)
                       : detail::row_top_prob_split<256>(q, logits, n_rows, n_vocab, ids, probs, sc_part, sc_count);
}

inline sycl::event window_ids_b70(sycl::queue& q, int32_t* steps, int n, int window, int32_t* ids, long long stride) {
    return q.parallel_for(sycl::nd_range<2>({(size_t) n, 8 * 256}, {1, 256}), [=](sycl::nd_item<2> it) {
        const int qq = (int) it.get_group(0);
        int32_t* st = steps + qq * 4;
        const int n_kv = st[1];
        const int start = n_kv > window ? n_kv - window : 0;
        const int width = n_kv - start;
        for (int jj = (int) it.get_global_id(1); jj < width; jj += (int) it.get_global_range(1))
            ids[qq * stride + jj] = start + jj;
        sycl::group_barrier(it.get_group());
        if (it.get_group(1) == 0 && it.get_local_id(1) == 0) st[3] = width;
    });
}

}  // namespace own::verify_ops_b70
