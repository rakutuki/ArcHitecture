// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <sycl/sycl.hpp>

#include <vector>

namespace archi::kernels {

std::vector<sycl::ext::oneapi::experimental::matrix::combination> matrix_combinations(const sycl::device& d);

bool no_bf16_mma();

}
