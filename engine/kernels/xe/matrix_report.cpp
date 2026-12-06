// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/matrix_report.hpp"
#include "kernels/xe_device_helpers_b70.hpp"
#include "kernels/xe_host_meta_b70.hpp"
namespace archi::kernels {
bool no_bf16_mma() { return own::xe_host_meta::no_bf16_mma_env(); }
std::vector<sycl::ext::oneapi::experimental::matrix::combination> matrix_combinations(const sycl::device& d) {
    return own::xe_dev::matrix_combinations_filtered(d, own::xe_host_meta::no_bf16_mma_env(), own::xe_host_meta::no_int8_mma_env());
}
}
