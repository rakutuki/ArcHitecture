// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "archi/core/expert_cache.hpp"
#include "archi/core/expert_source.hpp"
#include "archi/core/layer.hpp"
#include "archi/core/session.hpp"
#include "archi/core/weights.hpp"

#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <vector>

namespace archi::kernels::cpu { class ExpertPool; }
namespace archi::gpu { struct Event; }

namespace archi::prefill {

struct PrefillStats {
    int64_t tokens = 0;
    int64_t chunks = 0;
    double ms_total = 0;
    double ms_experts_host = 0;
    int64_t experts_streamed = 0;
    int64_t experts_dma = 0;
    int64_t experts_resident = 0;
    int64_t experts_cpu = 0;
    int64_t experts_helper = 0;
    double cpu_share = 0;
    double ms_ple = 0;

    std::vector<int64_t> routed;
    int64_t routed_k = 0;
};

void set_cpu_share(double share);

double cpu_share_setting();

}
namespace archi::core { class MtpDrafter; class RemoteExperts; }
namespace archi::prefill {

class Prefill;

class PrefillLink {
public:
    virtual ~PrefillLink() = default;

    virtual bool chunk(const float* rows, const int64_t* tokens, int64_t T, int64_t p0, std::string& err) = 0;

    virtual bool wait(std::string& err) = 0;

    virtual bool chunk_pieces(const float* rows, gpu::Event* const* landed, int pieces, const int64_t* tokens,
                              int64_t T, int64_t p0, std::string& err);
};

void handoff_piece(int64_t T, int P, int i, int64_t& r0, int64_t& nr);

class InProcessPrefill final : public PrefillLink {
public:
    InProcessPrefill();
    ~InProcessPrefill() override;
    InProcessPrefill(const InProcessPrefill&) = delete;
    InProcessPrefill& operator=(const InProcessPrefill&) = delete;
    void bind(Prefill* next) { next_ = next; }
    bool chunk(const float* rows, const int64_t* tokens, int64_t T, int64_t p0, std::string& err) override;
    bool wait(std::string& err) override;
    bool chunk_pieces(const float* rows, gpu::Event* const* landed, int pieces, const int64_t* tokens, int64_t T,
                      int64_t p0, std::string& err) override;

private:
    bool start(const int64_t* tokens, int64_t T, int64_t p0);
    Prefill* next_ = nullptr;
    std::future<bool> run_;
    std::string err_;
    struct Worker;
    std::unique_ptr<Worker> worker_;
};

class Prefill {
public:

    void set_cpu_pool(kernels::cpu::ExpertPool* pool) { cpu_pool_ = pool; }

    bool set_helper(core::RemoteExperts* helper, int64_t max_rows, std::string& err);

private:
    kernels::cpu::ExpertPool* cpu_pool_ = nullptr;
    struct HelperShare;
    std::unique_ptr<HelperShare> helper_;

public:

    bool draft_kv(core::MtpDrafter& mtp, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0,
                  std::string& err, const char** why = nullptr);
    Prefill();
    ~Prefill();
    Prefill(const Prefill&) = delete;
    Prefill& operator=(const Prefill&) = delete;

    void reset();

    bool init(const core::WeightTable& wt, const core::ModelGeometry& g, core::SessionState& ss,
              core::ExpertSource* src, const core::ExpertCache* cache, const int32_t* host_res, int64_t chunk,
              void* stream, std::string& err, void* borrow = nullptr, uint64_t borrow_bytes = 0);

    bool relayout(int64_t chunk, void* borrow, uint64_t borrow_bytes, std::string& err);
    int64_t chunk() const;

    static void set_pinned_share(double share);
    static double pinned_share();

    static void set_group_cap(bool on);
    static bool group_cap();

    static void set_ring_override(int slots);

    static void set_expert_group(int g);
    static int expert_group();

    static uint64_t bytes_needed(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk);

    bool run(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err);

    const PrefillStats& stats() const { return stats_; }

    std::function<bool(const float* R_rows, int64_t T, int64_t pos0, std::string& err)> on_chunk;

    std::function<bool(int64_t done, std::string& err)> on_stage_chunk;

    std::function<bool()> should_stop;

    const float* const* embd_rows = nullptr;

    void set_stage(int64_t layer_begin, int64_t layer_end, Prefill* next) {
        stage_lb_ = layer_begin; stage_le_ = layer_end;
        local_next_.bind(next);
        next_ = next != nullptr ? &local_next_ : nullptr;
    }

    void accept_rows(const float* rows, gpu::Event* const* landed = nullptr, int pieces = 0) {
        hand_in_ = rows;
        hand_ev_ = landed;
        hand_pieces_ = pieces;
    }

private:
    int64_t stage_lb_ = 0, stage_le_ = -1;
    PrefillLink* next_ = nullptr;
    InProcessPrefill local_next_;
    const float* hand_in_ = nullptr;
    gpu::Event* const* hand_ev_ = nullptr;
    int hand_pieces_ = 0;
    bool carve(std::size_t T, void* alloc);
    void release();
    struct Impl;
    std::unique_ptr<Impl> impl_;
    PrefillStats stats_;
};

std::string experts_path();

}
