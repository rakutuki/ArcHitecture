// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace archi_own::startup_staging_pool_b70 {
struct BorrowedStagingView;
}

namespace archi::core {

enum class WeightKind : int {
    Verbatim = 0,
    Bf16InF32 = 1,
    F32 = 2,
    F16InF32 = 3,
};

struct WeightRef {
    const void* data = nullptr;
    uint64_t bytes = 0;
    int64_t ne0 = 0;
    int64_t ne1 = 0;
    int64_t elements = 0;
    WeightKind kind = WeightKind::Verbatim;

    int code_bits = 0;
    int code_bias = 0;
    int group_elems = 0;
    bool codebook_iq4nl = false;
    bool has_offset = false;

    uint64_t codes_bytes = 0;
    uint64_t scales_bytes = 0;
    uint64_t offset_bytes = 0;

    uint64_t src_off = 0;
    uint64_t src_bytes = 0;
    int file_id = 0;
    bool scales_fp16 = false;

    int act_kind = 0;
    bool wants_q8k() const { return act_kind == 1; }

    bool quantized() const { return code_bits != 0; }

    const void* native_data = nullptr;
    void* native_q8_1 = nullptr;
    int native_type = -1;

    const void* hc_q8 = nullptr;

    bool resident = true;
};

struct LoadReport {
    size_t tensors = 0;
    uint64_t arena_bytes = 0;
    size_t re_rounded = 0;
    uint64_t bytes_saved = 0;
    double read_ms = 0.0;
    double upload_ms = 0.0;
};

class WeightTable {
public:

    static bool pool_bytes(const std::string& pack_dir, uint64_t& out, std::string& err,
                           const std::set<std::string>* skip = nullptr);

    static bool index_code_bits(const std::string& pack_dir, const std::string& name, int& code_bits,
                                std::string& err);

    bool load(const std::string& pack_dir, void* arena_base, uint64_t arena_bytes, std::string& err,
              const std::set<std::string>* skip = nullptr,
              const archi_own::startup_staging_pool_b70::BorrowedStagingView* staging = nullptr,
              bool skip_final_device_sync = false);

    const WeightRef* find(const std::string& name) const;
    const std::map<std::string, WeightRef>& all() const { return table_; }
    const LoadReport& report() const { return report_; }

private:
    friend class NativeDense;
    std::map<std::string, WeightRef> table_;
    LoadReport report_;
};

}
