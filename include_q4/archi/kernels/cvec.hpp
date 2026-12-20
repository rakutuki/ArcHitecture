// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
//
// include_q4/archi/kernels/cvec.hpp - Q4 overlay of include/archi/kernels/cvec.hpp adding per-row batch scale support
// (cvec_apply_rows) for Wave 3c parallel slots while keeping include/archi/kernels/cvec.hpp untouched.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace archi::kernels {

struct Cvec {
    const float* dir = nullptr;
    const float* s = nullptr;
    const int* on = nullptr;
    const float* req_scale = nullptr;
    const float* dir2 = nullptr;
    const float* s2 = nullptr;
    const float* req_scale2 = nullptr;
    std::array<const float*, 4> dir_extra{};
    std::array<const float*, 4> s_extra{};
    int apply_target = 0;   // 0 = block_end, 1 = branch_writes
    int mode = 0;
    int first = 0, last = -1;
    int64_t n_embd = 0, hc = 0;
    int rank = 1;
    bool loaded() const { return dir != nullptr; }

    bool covers(int64_t l) const { return loaded() && l >= first && l <= last && l < (int64_t) steered.size() && steered[(size_t) l]; }
    std::vector<bool> steered;
};

const Cvec& cvec();

struct CvecTables {
    const float* dir = nullptr;
    const float* s = nullptr;
    const int* on = nullptr;
    const float* req_scale = nullptr;
    const float* dir2 = nullptr;
    const float* s2 = nullptr;
    const float* req_scale2 = nullptr;
    std::array<const float*, 4> dir_extra{};
    std::array<const float*, 4> s_extra{};
    int apply_target = 0;
};
CvecTables cvec_tables();

bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s, int mode, int first, int last,
                 int64_t n_embd, int64_t hc, std::string& err);
bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s,
                 const std::vector<float>& dir2, const std::vector<float>& s2,
                 int mode, int first, int last, int64_t n_embd, int64_t hc, std::string& err);
bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s,
                 const std::vector<float>& dir2, const std::vector<float>& s2,
                 const std::array<std::vector<float>, 4>& extra_dirs,
                 const std::array<std::vector<float>, 4>& extra_scales,
                 int apply_target,
                 int mode, int first, int last, int64_t n_embd, int64_t hc, std::string& err);

bool cvec_replicate(std::string& err);

void cvec_set_enabled(bool on);
bool cvec_enabled();
void cvec_set_scale(float scale);
float cvec_scale();
void cvec_set_scale2(float scale2);
float cvec_scale2();
void cvec_bind_scale_ptr(float* dev_scale_ptr);
void cvec_bind_scale2_ptr(float* dev_scale2_ptr);

void cvec_apply(float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj,
                int64_t inj_ld, bool write, void* stream);

// Q4 Wave 3c: batch-isolated variant reading per-row scales from host-mapped USM `row_scales[0..T-1]`.
void cvec_apply_rows(float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj,
                     int64_t inj_ld, bool write, const float* row_scales, void* stream);
void cvec_apply_branch(float* X, int64_t layer, int64_t T, int64_t x_ld, const float* row_scales, void* stream);

}  // namespace archi::kernels
