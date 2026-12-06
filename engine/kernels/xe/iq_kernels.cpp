// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/iq_kernels.hpp"
#include "archi/kernels/swiglu_clamp.hpp"
#include "archi/core/on_device.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_iq_b70.hpp"

#include <utility>

namespace archi::kernels::archi_ex {
int own_mode();
sycl::queue* prof_queue();
void prof_note(const sycl::event& gu, const sycl::event& down);
bool force_default();
bool gu_own(sycl::queue& q, const NativeExpertLayout& L, size_t cap_groups, const unsigned long long* grp_ptr,
            const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok, const void* x_q81, void* h_q81,
            sycl::event& ev, float* gate_dbg, float* up_dbg);
int down_own_mode();
bool down_own(sycl::queue& q, const NativeExpertLayout& L, size_t cap_groups, const unsigned long long* grp_ptr,
              const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const void* h_q81, float* out,
              sycl::event& ev);
}

namespace archi::kernels {
namespace {
namespace oi = ::own::xe_orch::iq;
sycl::queue& queue_for(void* stream) { return core::Runtime::get().stream(stream); }
struct ExHooks {
    const NativeExpertLayout& L;
    sycl::queue* prof_queue() const { return archi_ex::prof_queue(); }
    bool force_default() const { return archi_ex::force_default(); }
    int own_mode() const { return archi_ex::own_mode(); }
    int down_own_mode() const { return archi_ex::down_own_mode(); }
    void prof_note(const sycl::event& gu, const sycl::event& down) const { archi_ex::prof_note(gu, down); }
    template <class... A> bool gu_own(sycl::queue& q, size_t cg, A&&... a) const { return archi_ex::gu_own(q, L, cg, std::forward<A>(a)...); }
    template <class... A> bool down_own(sycl::queue& q, size_t cg, A&&... a) const { return archi_ex::down_own(q, L, cg, std::forward<A>(a)...); }
};
}

bool embed_type_supported(int t) noexcept { return oi::embed_type_supported(t); }
size_t iq_row_bytes(int t, int64_t n) noexcept { return oi::xh::iq_row_bytes(t, n); }
bool native_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, int up_type) noexcept {
    return oi::xh::native_expert_supported(gu_type, d_type, n_embd, n_ff, up_type);
}
NativeExpertLayout native_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, int up_type) {
    return oi::native_expert_layout<NativeExpertLayout>(gu_type, d_type, n_embd, n_ff, up_type);
}
size_t native_expert_scratch_bytes(int64_t cap, int64_t n_ff) { return oi::xh::native_expert_scratch_bytes(cap, n_ff); }

void quantize_q8_1_rows(const float* x, int64_t n_rows, int64_t n_cols, void* y, void* stream) {
    oi::quantize_q8_1_rows(queue_for(stream), stream, x, n_rows, n_cols, y);
}
void hadamard_rows(const float* x, float* y, int64_t rows, int64_t width, int block, const float* signs, void* stream) {
    oi::hadamard_rows(queue_for(stream), stream, x, y, rows, width, block, signs);
}
void hadamard_rows_f16(uint16_t* x, int64_t rows, int64_t width, int block, const float* signs, void* stream) {
    oi::hadamard_rows_f16(queue_for(stream), stream, x, rows, width, block, signs);
}
const float* hadamard_device_signs(const float* host, int width) {
    return oi::hadamard_device_signs_lazy([] () -> sycl::queue& { return core::Runtime::get().compute(); },
                                          [] () { return core::current_device(); }, host, width);
}
void iq_mmvq(int t, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    oi::iq_mmvq(queue_for(stream), stream, t, w, x_q8_1, y, n_in, n_out, ncols);
}
void iq_dequant_f16(int t, const void* src, int64_t n, uint16_t* dst, void* stream) {
    oi::iq_dequant_f16(queue_for(stream), stream, t, src, n, dst);
}
void iq_dequant_f32(int t, const void* src, int64_t n, float* dst, void* stream) {
    oi::iq_dequant_f32(queue_for(stream), stream, t, src, n, dst);
}
void iq_embed_rows(int t, const void* table, size_t row_bytes, const int32_t* tokens, int64_t n_tok, int64_t n_embd,
                   float* out, void* stream) {
    oi::iq_embed_rows(queue_for(stream), stream, t, table, row_bytes, tokens, n_tok, n_embd, out);
}
void iq_dequant_gu_f16(int t, const void* gate, const void* up, int64_t n_ff, int64_t n_embd, uint16_t* dst, void* stream) {
    oi::iq_dequant_gu_f16(queue_for(stream), stream, t, gate, up, n_ff, n_embd, dst);
}
void iq_dequant_expert_f16(int t, const void* gate, const void* up, int64_t n_ff, int64_t n_embd, uint16_t* gu_dst,
                           int dt, const void* down, uint16_t* d_dst, void* stream) {
    oi::iq_dequant_expert_f16(queue_for(stream), stream, t, gate, up, n_ff, n_embd, gu_dst, dt, down, d_dst);
}
void native_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                           const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                           int64_t cap_entries, const void* x_q8_1, void* scratch, float* out, void* stream,
                           int64_t grid_groups) {
    oi::native_expert_grouped_lazy([&]() -> sycl::queue& { return queue_for(stream); }, stream, L, grp_ptr, grp_start, n_groups,
                                   ent_dst, ent_tok, cap_groups, cap_entries, x_q8_1, scratch, out, grid_groups,
                                   expert_swiglu_limit(), ExHooks{L});
}
void native_expert_grouped_bf16(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                                const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                                int64_t cap_entries, const float* x, void* scratch, float* out, void* stream,
                                int64_t grid_groups) {
    oi::native_expert_grouped_bf16(queue_for(stream), stream, L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups,
                                   cap_entries, x, scratch, out, grid_groups, expert_swiglu_limit());
}

}
