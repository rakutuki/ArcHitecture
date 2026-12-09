// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/kernels/hc_compare_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
#pragma once

#include "hc_mix_silu.hpp"

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace archi_own::hc_compare_b70 {

constexpr int kHcfMaxLayers = 128;

inline void hcf_compare(sycl::queue& q, const float* R, const float* rs, const float* w, const float* g,
                        const float* out_mean, const uint16_t* out_bf, const uint16_t* out_half, int64_t T,
                        uint32_t* ctr) {
    const size_t n = (size_t) T * (size_t) archi_own::kHcN;
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        constexpr size_t NN = archi_own::kHcN, DD = archi_own::kHcD, HCc = archi_own::kHcStreams;
        const size_t i = id[0];
        const size_t t = i / NN;
        const size_t d = i - t * NN;
        float s = 0.0f;
        for (size_t c = 0; c < HCc; ++c) {
            const float x = (R[t * DD + c * NN + d] * rs[t * HCc + c]) * w[c * NN + d];
            const float sg = 1.0f / (1.0f + sycl::exp(-g[t * DD + c * NN + d]));
            s = sycl::fma(x, sg, s);
        }
        s = s / 4.0f;
        if (out_mean != nullptr && sycl::bit_cast<uint32_t>(out_mean[i]) != sycl::bit_cast<uint32_t>(s))
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(ctr[0]).fetch_add(1u);
        if (out_bf != nullptr && out_bf[i] != archi_own::detail::hcms_bf16_rne(s))
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(ctr[1]).fetch_add(1u);
        if (out_half != nullptr && out_half[i] != archi_own::detail::hcms_f16_rne(s))
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(ctr[2]).fetch_add(1u);
    });
}

template <class E>
inline void hcw_compare(sycl::queue& q, const E* a, const E* b, size_t n, uint32_t* ctr) {
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        const size_t i = id[0];
        using U = std::conditional_t<sizeof(E) == 4, uint32_t, uint16_t>;
        if (sycl::bit_cast<U>(a[i]) != sycl::bit_cast<U>(b[i]))
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(*ctr).fetch_add(1u);
    });
}

}  // namespace archi_own::hc_compare_b70
