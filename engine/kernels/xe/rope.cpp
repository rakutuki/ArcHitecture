// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/kernels/rope.hpp"
#include "archi/kernels/native_rope.hpp"
#include "archi/kernels/mrope.hpp"
#include "kernels/xe_rope_table_b70.hpp"
#include "kernels/xe_orch_rope_b70.hpp"
#include "kernels/xe_shim_tail_m20_b70.hpp"
#include "archi/core/on_device.hpp"
#include "archi/core/runtime.hpp"
#include <array>
#include <atomic>
namespace archi::kernels {
namespace {
namespace orch = ::own::xe_orch::rope;
using RT = ::own::xe_orch::tail::Rt<core::Runtime>;

constexpr int kMaxDevices = 16;
std::array<std::atomic<const int32_t*>, kMaxDevices> mrope_tab{};
std::array<RopeTab, kMaxDevices> g_rope_tab;
std::array<RopeScaling, kMaxDevices> g_rope_tab_scaling;
RopeScaling g_rope_scaling;
std::atomic<bool> native_enabled{false};
int device_slot() { return orch::device_slot(core::current_device(), kMaxDevices); }
bool same_scaling(const RopeScaling& a, const RopeScaling& b) {
    return a.type == b.type && a.freq_base == b.freq_base && a.factor == b.factor && a.freq_scale_in == b.freq_scale_in && a.orig_ctx == b.orig_ctx &&
           a.ext_factor == b.ext_factor && a.attn_factor == b.attn_factor && a.beta_fast == b.beta_fast && a.beta_slow == b.beta_slow;
}
}
void rope_scaling_set(const RopeScaling& scaling) { g_rope_scaling = scaling; }
const RopeScaling& rope_scaling() { return g_rope_scaling; }
void rope_table_set(const float* cos_tab, const float* sin_tab, int max_pos, const RopeScaling& scaling) {
    const int d = device_slot();
    g_rope_tab[(size_t) d] = RopeTab{cos_tab, sin_tab, max_pos};
    g_rope_tab_scaling[(size_t) d] = scaling;
}
void rope_table_release(const float* cos_tab) { orch::table_release(g_rope_tab, cos_tab); }
RopeTab rope_table_for(const RopeScaling& scaling) { return orch::table_for(g_rope_tab, g_rope_tab_scaling, scaling, device_slot, same_scaling); }
void mrope_table_set(const int32_t* device_table) { mrope_tab[(size_t) device_slot()].store(device_table, std::memory_order_relaxed); }
const int32_t* mrope_table() { return mrope_tab[(size_t) device_slot()].load(std::memory_order_relaxed); }
void build_rope_table(int n_rot, double theta, int max_pos, float* cos_tab, float* sin_tab) {
    ::own::rope_table::build(n_rot, theta, max_pos, cos_tab, sin_tab);
}
void build_rope_table(int n_rot, const RopeScaling& sc, int max_pos, float* cos_tab, float* sin_tab) {
    orch::build_table(n_rot, sc, sc.type == RopeScalingType::None, max_pos, cos_tab, sin_tab,
                      [](float lo, float hi, int i) { return rope_yarn_ramp(lo, hi, i); });
}
void rope_neox_apply(const float* x, float* out, int64_t rows, int head_dim, int n_rot, const float* cos_tab, const float* sin_tab,
                     const int* pos, void* stream) {
    orch::neox_apply<RT>(stream, x, out, rows, head_dim, n_rot, cos_tab, sin_tab, pos, mrope_table);
}
void native_rope_set_enabled(bool value) { native_enabled.store(value, std::memory_order_relaxed); }
bool native_rope_enabled() { return native_enabled.load(std::memory_order_relaxed); }
void native_rope_apply(const float* x, float* out, int rows, int head_dim, int n_rot, const RopeScaling& scaling, const int* positions,
                       void* stream) {
    orch::check_native(x, out, positions, rows, head_dim, n_rot, stream != nullptr, rope_scaling_invalid(scaling) != nullptr);

    const int32_t* mtab = n_rot == 64 ? mrope_table() : nullptr;
    const RopeTab tab = n_rot == 64 ? rope_table_for(scaling) : RopeTab{};
    orch::native_apply(RT::q(stream), x, out, rows, head_dim, n_rot, (float) scaling.freq_base, positions, mtab,
                       scaling.type != RopeScalingType::None, scaling.kernel_args(n_rot), tab);
}
bool native_norm_rope_usable(int head_dim, int n_rot) { return orch::norm_rope_usable(head_dim, n_rot); }
void native_qsa_rms_norm_rope(const float* x, int in_stride, const float* gamma, float* out, int rows, int head_dim, int n_rot,
                              float epsilon, const RopeScaling& scaling, const int* positions, void* stream) {
    orch::check_norm_rope(x, in_stride, gamma, out, rows, head_dim, n_rot, epsilon, positions, stream != nullptr,
                          rope_scaling_invalid(scaling) != nullptr);
    orch::norm_rope(RT::q(stream), x, in_stride, gamma, out, rows, head_dim, n_rot, epsilon, scaling, positions);
}
}

namespace archi::kernels {
const int32_t* b70_mrope_table() { return archi::kernels::mrope_table(); }
RopeTab b70_rope_table_for(const RopeScaling& scaling) { return archi::kernels::rope_table_for(scaling); }
}
