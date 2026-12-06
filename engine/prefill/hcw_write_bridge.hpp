// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once
#include "runtime/hcw_sycl_b70.hpp"
#include "runtime/prefill_shim_m20_b70.hpp"
#include "archi/core/runtime.hpp"
#include "archi/prefill/kernels.hpp"

namespace archi::prefill::hcw {

namespace hs = archi_own::hcw_sycl_b70;
constexpr int kHcwMaxLayers = hs::kHcwMaxLayers;
constexpr int64_t kHcwBand = hs::kHcwBand;
constexpr int kHcwOuts = hs::kHcwOuts;
using archi_own::hc_compare_b70::hcw_compare;
inline void hcw_engine_note(const char* what) { archi_own::prefill_ext_b70::hcw_engine_note(what); }
using HcwInjectFn = hs::HcwInjectFn;
inline HcwInjectFn& hcw_inject_hook() { static HcwInjectFn f = nullptr; return f; }
struct HcwScratch : hs::HcwScratchSycl {};

inline bool hcw_write(HcwScratch& sc, bool check, void* cs, int layer, int half, bool norm, float* R, const float* bo,
                      const float* inj, int64_t inj_ld, const float* w, float eps, float* rs, uint16_t* xb, int64_t T,
                      uint16_t* xbl) {
    return hs::hcw_write_sycl(
        sc, check, core::Runtime::get().stream(cs), layer, half, norm, R, bo, inj, inj_ld, w, eps, rs, xb, T, xbl,
        [cs](bool nm, float* r, const float* b, const float* a, int64_t ld, const float* ww, float ep,
             float* rso, uint16_t* x, int64_t n, uint16_t* xl) {
            archi_own::prefill_shim_m20_b70::hcw_step(
                nm, [&] { gr_write_norm_rs(r, b, a, ld, ww, ep, rso, x, n, cs, xl); }, [&] { gr_write(r, b, a, ld, n, cs); });
        },
        [](sycl::queue& sq, float* r_band, int64_t band_idx, int64_t n) {
            archi_own::prefill_shim_m20_b70::hcw_inject(hcw_inject_hook(), sq, r_band, band_idx, n);
        });
}

}
