// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/prefill/gemm.hpp"
#include "archi/prefill/kernels.hpp"
#include "archi/kernels/dequant_bf16.hpp"
#include "archi/kernels/xmx_gemm.hpp"
#include "archi/core/gpu.hpp"
#include "runtime/prefill_gemm_driver_b70.hpp"

namespace archi::prefill {

namespace pd = archi_own::prefill_dispatch_b70;
namespace pgd = archi_own::prefill_gemm_driver_b70;
using archi::kernels::XmxType;

void Gemm::prepare() {}
void Gemm::settle() {}

const char* Gemm::path() { return pgd::format_path_tls(archi::kernels::gemm_path(XmxType::f16)); }

Gemm::~Gemm() {
    pgd::destroy_buffers(external_, scratch_, tc_w_, tc_x_, [](void* p) { archi::gpu::free(p); });
}

void Gemm::init_external(void* stream, uint16_t* scratch, int64_t scratch_elems) {
    stream_ = stream;
    external_ = true;
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
}

void Gemm::rebind(uint16_t* scratch, int64_t scratch_elems) {
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
}

bool Gemm::init(void* stream, int64_t scratch_elems, std::string& err) {
    return pgd::init_scratch(stream_, stream, scratch_, scratch_elems_, scratch_elems, err,
                             [](uint16_t** p, size_t b) { return archi::gpu::alloc_device(p, b); });
}

bool Gemm::bf16_through_f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K,
                            int64_t ldy) {
    static const bool off = pd::bf16_tc_disabled_env();
    struct Ops {
        Gemm* self;
        void stream_sync() const { archi::gpu::stream_sync(self->stream_); }
        void free_device(void* p) const { archi::gpu::free(p); }
        uint16_t* alloc_device_u16(int64_t want) const {
            return static_cast<uint16_t*>(archi::gpu::alloc_device(pd::gemm_scratch_bytes(want)));
        }
        void bf16_to_f16(const uint16_t* src, uint16_t* dst, int64_t n) const {
            archi::prefill::bf16_to_f16(src, dst, n, self->stream_);
        }
        void f16_gemm(const uint16_t* x, const uint16_t* w, float* y, int64_t t, int64_t n, int64_t k, int64_t l) const {
            self->f16(x, w, y, t, n, k, l);
        }
    };
    return pgd::run_bf16_through_f16(off, archi::kernels::f16_only_matrix_engines(),
                                     tc_w_, tc_w_elems_, tc_x_, tc_x_elems_, X, W, Y, T, N, K, ldy, Ops{this});
}

void Gemm::bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                bool accumulate) {
    pgd::run_bf16(
        X, W, Y, T, N, K, ldy, accumulate,
        [this](const uint16_t* x, const uint16_t* w, float* y, int64_t t, int64_t n, int64_t k, int64_t l) {
            return bf16_through_f16(x, w, y, t, n, k, l);
        },
        [](const uint16_t* x, const uint16_t* w, float* y, int64_t n, int64_t k, int64_t l) {
            return archi::kernels::xmx_gemm_ok(x, w, y, n, k, l);
        },
        [this](const uint16_t* x, const uint16_t* w, float* y, int64_t t, int64_t n, int64_t k, int64_t l, bool acc) {
            archi::kernels::xmx_gemm(XmxType::bf16, x, w, y, t, n, k, l, stream_, acc);
        },
        [this](const uint16_t* x, const uint16_t* w, float* y, int64_t t, int64_t n, int64_t k, int64_t l, bool acc) {
            archi::kernels::gemm_rows(XmxType::bf16, x, w, y, t, n, k, l, stream_, acc);
        });
}

void Gemm::f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy) {
    pgd::run_f16(
        X, W, Y, T, N, K, ldy,
        [](const uint16_t* x, const uint16_t* w, float* y, int64_t n, int64_t k, int64_t l) {
            return archi::kernels::xmx_gemm_ok(x, w, y, n, k, l);
        },
        [this](const uint16_t* x, const uint16_t* w, float* y, int64_t t, int64_t n, int64_t k, int64_t l) {
            archi::kernels::xmx_gemm(XmxType::f16, x, w, y, t, n, k, l, stream_);
        },
        [this](const uint16_t* x, const uint16_t* w, float* y, int64_t t, int64_t n, int64_t k, int64_t l) {
            archi::kernels::gemm_rows(XmxType::f16, x, w, y, t, n, k, l, stream_);
        });
}

bool Gemm::i8_usable(void*) { return false; }
void Gemm::i8(const int8_t*, const int8_t*, int32_t*, int64_t, int64_t, int64_t, int64_t, void*) {}
bool Gemm::f16_groups(const uint16_t*, const uint16_t*, int64_t, float*, const int32_t*, int, int64_t, int64_t, void*) {
    return false;
}

void Gemm::native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                  int64_t ldy) {
    struct Ops {
        Gemm* self;
        void dequant_f16(int ty, const void* wb, int64_t r0, int64_t n, int64_t k, uint16_t* sc) const {
            archi::kernels::dequant_f16(ty, wb, r0, n, k, sc, self->stream_);
        }
        void f16_gemm(const uint16_t* x, const uint16_t* w, float* y, int64_t t, int64_t n, int64_t k, int64_t l) const {
            self->f16(x, w, y, t, n, k, l);
        }
        void on_scratch_too_small(int64_t k) const { pgd::abort_scratch_too_small(k); }
    };
    pgd::run_native(X, ggml_type, W_blocks, Y, T, N, K, ldy, scratch_, scratch_elems_, Ops{this});
}

}
