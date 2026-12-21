// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
//
// engine_q4/kernels/xe/cvec.cpp - Q4 overlay of engine/kernels/xe/cvec.cpp adding cvec_apply_rows for per-slot batch isolation.

#include "archi/kernels/cvec.hpp"
#include "archi/core/on_device.hpp"
#include "archi/core/runtime.hpp"
#include "kernels/xe_orch_cvec_b70.hpp"
namespace archi::kernels {
namespace {
namespace ox = ::own::xe_orch::cvec;

struct XeOps {
    int current_device() const { return core::current_device(); }
    sycl::queue& queue(int d) const { return core::Runtime::at(d).compute(); }
    void free(int d, void* p) const { core::Runtime::at(d).free(p); }
    void finish(int d) const { core::Runtime::at(d).finish(); }
    void finish_queue(int d, sycl::queue& q) const { core::Runtime::at(d).finish(q); }
    void wait(int d, sycl::event e, const char* what) const { core::Runtime::at(d).wait(e, what); }
    sycl::queue& stream(void* s) const { return core::Runtime::get().stream(s); }
};
Cvec g_cvec;
}
const Cvec& cvec() { return g_cvec; }
CvecTables cvec_tables() {
    XeOps ops;
    const auto t = ox::tables(ops);
    CvecTables out{t.dir, t.s, t.on, t.req_scale, t.dir2, t.s2, t.req_scale2};
    for (size_t ax = 0; ax < 4; ++ax) {
        out.dir_extra[ax] = t.dir_extra[ax];
        out.s_extra[ax] = t.s_extra[ax];
    }
    out.apply_target = t.apply_target;
    return out;
}
bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s, int mode, int first, int last, int64_t n_embd, int64_t hc, std::string& err) {
    XeOps ops;
    return ox::upload(ops, g_cvec, dir, s, mode, first, last, n_embd, hc, err);
}
bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s,
                 const std::vector<float>& dir2, const std::vector<float>& s2,
                 int mode, int first, int last, int64_t n_embd, int64_t hc, std::string& err) {
    XeOps ops;
    return ox::upload(ops, g_cvec, dir, s, dir2, s2, mode, first, last, n_embd, hc, err);
}
bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s,
                 const std::vector<float>& dir2, const std::vector<float>& s2,
                 const std::array<std::vector<float>, 4>& extra_dirs,
                 const std::array<std::vector<float>, 4>& extra_scales,
                 int apply_target,
                 int mode, int first, int last, int64_t n_embd, int64_t hc, std::string& err) {
    XeOps ops;
    return ox::upload(ops, g_cvec, dir, s, dir2, s2, extra_dirs, extra_scales, apply_target, mode, first, last, n_embd, hc, err);
}
bool cvec_replicate(std::string& err) { XeOps ops; return ox::replicate(ops, err); }
void cvec_set_enabled(bool on) { XeOps ops; ox::set_enabled(ops, on); }
bool cvec_enabled() { return ox::enabled(); }
void cvec_set_scale(float scale) { XeOps ops; ox::set_scale(ops, scale); }
float cvec_scale() { return ox::scale(); }
void cvec_set_scale2(float scale2) { XeOps ops; ox::set_scale2(ops, scale2); }
float cvec_scale2() { return ox::scale2(); }
void cvec_bind_scale_ptr(float* dev_scale_ptr) { XeOps ops; ox::bind_scale_ptr(ops, dev_scale_ptr); ox::fill_view(g_cvec); }
void cvec_bind_scale2_ptr(float* dev_scale2_ptr) { XeOps ops; ox::bind_scale2_ptr(ops, dev_scale2_ptr); ox::fill_view(g_cvec); }
void cvec_apply(float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj, int64_t inj_ld, bool write, void* stream) {
    XeOps ops;
    ox::apply(ops, R, layer, T, r_ld, bo, bo_ld, inj, inj_ld, write, stream);
}
void cvec_apply_rows(float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj, int64_t inj_ld, bool write, const float* row_scales, void* stream) {
    XeOps ops;
    ox::apply_rows(ops, R, layer, T, r_ld, bo, bo_ld, inj, inj_ld, write, row_scales, stream);
}
void cvec_apply_branch(float* X, int64_t layer, int64_t T, int64_t x_ld, const float* row_scales, void* stream) {
    XeOps ops;
    ox::apply_branch(ops, X, layer, T, x_ld, row_scales, stream);
}
}
