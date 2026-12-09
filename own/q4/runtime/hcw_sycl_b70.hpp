// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/runtime/hcw_sycl_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
#pragma once

#include "../../runtime/hcw_driver_b70.hpp"
#include "../../runtime/prefill_ext_b70.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>

#if __has_include(<sycl/sycl.hpp>)
#include "../kernels/hc_compare_b70.hpp"
#include "../kernels/hc_write_norm.hpp"
#include <sycl/sycl.hpp>
#define ARCHI_OWN_HAS_SYCL_HCW 1
#else
#define ARCHI_OWN_HAS_SYCL_HCW 0
#endif

namespace archi_own::hcw_sycl_b70 {

namespace hd = archi_own::hcw_driver_b70;

inline constexpr int kHcwMaxLayers = hd::kHcwMaxLayers;
inline constexpr int64_t kHcwBand = hd::kHcwBand;
inline constexpr int kHcwOuts = hd::kHcwOuts;

template <class QueuePtrT>
inline void sync_scratch_fields(const hd::HcwScratchState& st, QueuePtrT& q, uint32_t*& ctr, bool& failed) noexcept {
    q = static_cast<QueuePtrT>(st.q);
    ctr = st.ctr;
    failed = st.failed;
}

#if ARCHI_OWN_HAS_SYCL_HCW

using HcwInjectFn = void (*)(sycl::queue&, float* R_band, int64_t band_index, int64_t n);

struct SyclAllocOps {
    float* alloc_f32(void* qq, size_t n) const { return sycl::malloc_device<float>(n, *static_cast<sycl::queue*>(qq)); }
    uint16_t* alloc_u16(void* qq, size_t n) const { return sycl::malloc_device<uint16_t>(n, *static_cast<sycl::queue*>(qq)); }
    uint32_t* alloc_u32(void* qq, size_t n) const { return sycl::malloc_device<uint32_t>(n, *static_cast<sycl::queue*>(qq)); }
    void zero_u32(void* qq, uint32_t* p, size_t n) const {
        static_cast<sycl::queue*>(qq)->memset(p, 0, n * sizeof(uint32_t)).wait();
    }
    void log_alloc_failed() const {
        std::fprintf(stderr, "architec: HCW_OWN_CHECK: scratch allocation failed (the check is off)\n");
    }
    void wait(void* qq) const {
        if (qq) static_cast<sycl::queue*>(qq)->wait();
    }
    void free_ptr(void* qq, void* p) const {
        if (qq && p) sycl::free(p, *static_cast<sycl::queue*>(qq));
    }
};

struct HcwScratchSycl {
    hd::HcwScratchState st;
    sycl::queue* q = nullptr;
    uint32_t* ctr = nullptr;
    bool failed = false;

    HcwScratchSycl() = default;
    HcwScratchSycl(const HcwScratchSycl&) = delete;
    HcwScratchSycl& operator=(const HcwScratchSycl&) = delete;

    using AllocOps = SyclAllocOps;

    void sync_fields() { sync_scratch_fields(st, q, ctr, failed); }

    bool ensure(sycl::queue& queue, bool lo) {
        const bool ok = hd::hcw_scratch_ensure(st, &queue, lo, archi_own::kHcD, archi_own::kHcStreams, AllocOps{});
        sync_fields();
        return ok;
    }

    ~HcwScratchSycl() {
        try {
            hd::hcw_scratch_release(st, AllocOps{});
        } catch (...) {
        }
        sync_fields();
    }
};

template <class EngineWriteFn, class InjectFn>
inline bool hcw_write_sycl(HcwScratchSycl& sc, bool check, sycl::queue& q, int layer, int half, bool norm,
                           float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w, float eps,
                           float* rs, uint16_t* xb, int64_t T, uint16_t* xbl,
                           EngineWriteFn&& engine_write_fn, InjectFn&& inject_fn) {
    struct RunOps : SyclAllocOps {
        EngineWriteFn& eng;
        InjectFn& inj_hook;
        bool own_write(void* qq, bool nm, float* r, const float* b, const float* a, int64_t ld,
                       const float* ww, float ep, float* rso, uint16_t* x, int64_t n, uint16_t* xl) const {
            auto& sq = *static_cast<sycl::queue*>(qq);
            return nm ? archi_own::hc_write_norm(sq, r, b, a, ld, ww, ep, rso, x, n, xl)
                      : archi_own::hc_write(sq, r, b, a, ld, n);
        }
        void engine_write(void*, bool nm, float* r, const float* b, const float* a, int64_t ld,
                          const float* ww, float ep, float* rso, uint16_t* x, int64_t n, uint16_t* xl) const {
            eng(nm, r, b, a, ld, ww, ep, rso, x, n, xl);
        }
        void memcpy_f32(void* qq, float* dst, const float* src, size_t n) const {
            static_cast<sycl::queue*>(qq)->memcpy(dst, src, n * sizeof(float));
        }
        void compare_f32(void* qq, const float* a, const float* b, size_t n, uint32_t* c) const {
            archi_own::hc_compare_b70::hcw_compare<float>(*static_cast<sycl::queue*>(qq), a, b, n, c);
        }
        void compare_u16(void* qq, const uint16_t* a, const uint16_t* b, size_t n, uint32_t* c) const {
            archi_own::hc_compare_b70::hcw_compare<uint16_t>(*static_cast<sycl::queue*>(qq), a, b, n, c);
        }
        void note_engine_fallback(const char* reason) const {
            archi_own::prefill_ext_b70::hcw_engine_note(reason);
        }
        void inject_band(void* qq, float* r_band, int64_t band_idx, int64_t n) const {
            inj_hook(*static_cast<sycl::queue*>(qq), r_band, band_idx, n);
        }
    };
    const bool ran = hd::hcw_write_run(
        sc.st, check, &q, layer, half, norm, R, bo, inj, inj_ld, w, eps, rs, xb, T, xbl,
        archi_own::kHcN, archi_own::kHcD, archi_own::kHcStreams, RunOps{{}, engine_write_fn, inject_fn});
    sc.sync_fields();
    return ran;
}

#endif // ARCHI_OWN_HAS_SYCL_HCW

} // namespace archi_own::hcw_sycl_b70
