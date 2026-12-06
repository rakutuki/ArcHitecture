// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/kernels/iq_mmq_probe_b70.hpp - ArcHitecture Phase 16 Track K3: pure SYCL launch of the Intel XMX
// accumulator layout probe (IntelLayoutCheck). Zero strata/*, zero src/*, zero pragma, zero wait/malloc.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

namespace own::iq_mmq_probe_b70 {

namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace syclex = sycl::ext::oneapi::experimental;

template <int IS, bool IntelOn, int SubGroup>
struct IntelLayoutCheck {
    static constexpr int N = IS == 1 ? 16 : 8;
    sycl::local_accessor<int32_t, 1> pi;
    int* out;
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (IntelOn) {
            const auto sg = it.get_sub_group();
            const int lid = (int) it.get_local_id(0);
            for (int i = lid; i < 8 * N; i += N) pi[i] = i;
            sycl::group_barrier(it.get_group());
            mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, 8, N> a;
            mx::joint_matrix_load(sg, a, pi.template get_multi_ptr<sycl::access::decorated::no>(), N,
                                  mx::layout::row_major);
            int bad = 0, i = 0;
            mx::joint_matrix_apply(sg, a, [&](int32_t& v) { bad |= v != i * N + lid; ++i; });
            bad |= i != 8;
            bad = sycl::reduce_over_group(sg, bad, sycl::bit_or<int>());
            if (lid == 0) *out = bad ? 0 : 1;
        } else {
            (void) it;
        }
    }
    auto get(syclex::properties_tag) const { return syclex::properties{syclex::sub_group_size<SubGroup>}; }
};

template <int IS, bool IntelOn, int SubGroup>
inline void launch_intel_layout_check_b70(sycl::queue& q, int* d_out) {
    using Check = IntelLayoutCheck<IS, IntelOn, SubGroup>;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int32_t, 1> pi(sycl::range<1>((size_t) 8 * Check::N), h);
        h.parallel_for(sycl::nd_range<1>(Check::N, Check::N), Check{pi, d_out});
    });
}

}  // namespace own::iq_mmq_probe_b70
