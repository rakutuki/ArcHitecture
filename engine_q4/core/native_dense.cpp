// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
//
// engine_q4/core/native_dense.cpp - Wave 3b: Q4 (Qwen4-35B-A3B) native dense loader facade
// with zero-copy blk.L.attn_qkv_gate.weight -> (attn_qkv, attn_gate) split and blk.40 exclusion.

#include "archi/core/native_dense.hpp"
#include "archi/core/weights.hpp"
#include "archi/artifact/gguf_reader.hpp"
#include "archi/kernels/fused_gr.hpp"
#include "archi/kernels/native_mmvq.hpp"
#include "archi/platform/memory.hpp"
#include "archi/core/gpu.hpp"
#include "archi/core/runtime.hpp"
#include "archi/core/on_device.hpp"
#include "memory/native_weights_driver_q4.hpp"
#include "runtime/core_adapters_m19_b70.hpp"
#include "runtime/core_adapters_m20_b70.hpp"
#include "runtime/generate_m17_b70.hpp"
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace archi::core {
namespace {
namespace nw = archi_own::native_weights_b70;
namespace nwq4 = archi_own::native_weights_q4;
namespace dl = archi_own::dense_loader_b70;
namespace dlq4 = archi_own::dense_loader_q4;
namespace ndp = archi_own::native_dense_plan_b70;
namespace ca19 = archi_own::core_adapters_m19_b70;

int g_layer_lb = -1, g_layer_le = -1;
void* g_hc_scratch[4] = {nullptr, nullptr, nullptr, nullptr};

ARCHI_DEFINE_GPU_XFER_API(GpuApi, archi::gpu);

struct Ops : ca19::GpuTransferMixin<GpuApi, archi::gpu::Event> {
    using GgufFile = archi::GgufFile;
    using FusedGrArgs = archi::kernels::FusedGrArgs;
    static constexpr int kQ6KRows = archi::kernels::kNativeQ6KRows, kQ8Rows = archi::kernels::kNativeQ8Rows;

    const WeightTable& table;
    std::vector<std::unique_ptr<archi::GgufFile>> files;

    static void advise_willneed(const void* p, uint64_t n) { archi::platform::advise_willneed(p, n); }
    static bool mmvq_supported(int t) { return archi::kernels::native_mmvq_supported(t); }
    static size_t mmvq_weight_bytes(int t, int n0, int n1) { return archi::kernels::native_mmvq_weight_bytes(t, n0, n1); }
    static bool q6k_rows_ok(int n) { return archi::kernels::native_q6_k_rows_ok(n); }
    static bool q8_rows_ok(int n) { return archi::kernels::native_q8_0_rows_ok(n); }
    static size_t q8_1_bytes(int n) { return archi::kernels::native_q8_1_bytes(n); }
    static bool block_geometry(uint32_t tp, int& be, int& bb) { return archi::block_geometry(tp, be, bb); }
    static bool index_code_bits(const std::string& d, const std::string& n, int& bits, std::string& err) {
        return WeightTable::index_code_bits(d, n, bits, err);
    }
    static bool in_range(const std::string& name) { return dlq4::in_layer_range(name, g_layer_lb, g_layer_le); }
    static void* compute_stream() { return &Runtime::get().compute(); }
    static void compute_wait() { Runtime::get().compute().wait(); }
    static void run_post(void* dev, int ne0, int ne1, uint8_t post) {
        ca19::dispatch_native_post_op(
            dev, ne0, ne1, post, ndp::kPostQ6KRows, ndp::kPostQ8Rows,
            [](void* d, int n0, int n1) { archi::kernels::native_q6_k_to_rows(d, n0, n1, compute_stream()); },
            [](void* d, int n0, int n1) { archi::kernels::native_q8_0_to_rows(d, n0, n1, compute_stream()); });
    }
    static void hc_quantize(const uint16_t* src, uint8_t* dst, int64_t nb) {
        archi::kernels::fused_gr_quantize_q8_0(src, dst, nb, compute_stream());
    }
    static decltype(auto) device_name() { return archi::gpu::device_name(archi::core::current_device()); }
    static void set_q8_fuse(bool on) { archi::kernels::fused_gr_set_q8_fuse(on); }
    static void time_q8(const FusedGrArgs& w, int n_tok, int reps, void* stream, double& b, double& q, double& f) {
        archi::kernels::fused_gr_time_q8(w, n_tok, reps, stream, b, q, f);
    }
    const WeightRef* find(const std::string& name) const { return table.find(name); }
    template <class T> static std::string check_architecture(const T& t) { return archi::check_architecture(t); }
    const archi::GgufFile& open_shard(const std::string& path) {
        files.push_back(std::make_unique<archi::GgufFile>(path));
        return *files.back();
    }
    size_t shard_count() const { return files.size(); }
    dl::ShardFile shard_file(size_t i) const { return ca19::build_shard_file<dl::ShardFile>(*files[i]); }
};
}  // namespace

bool NativeDense::served_names(const std::vector<std::string>& shards, bool include_ple_key,
                               std::set<std::string>& out, std::string& err) {
    return nwq4::served_names_q4<Ops>(shards, include_ple_key, out, err);
}
void NativeDense::set_layer_range(int lb, int le) { g_layer_lb = lb; g_layer_le = le; }
bool NativeDense::layer_bytes(const std::vector<std::string>& shards, bool include_ple_key, int64_t n_layers,
                              std::vector<uint64_t>& per_layer, uint64_t& shared, std::string& err) {
    return nwq4::layer_bytes_q4<Ops>(shards, include_ple_key, n_layers, per_layer, shared, err);
}
bool NativeDense::keep_unquantized_ple_key(const std::string& pack_dir, std::set<std::string>& skip, std::string& err) {
    return nw::keep_unquantized_ple_key<Ops>(pack_dir, skip, err);
}

NativeDense::~NativeDense() {
    ca19::destroy_native_dense(scratch_, dense_arena_, hc_q8_arena_, loose_, hc_side_, g_hc_scratch,
                               [](void* p) { archi::gpu::free(p); });
}

bool NativeDense::hc_q8_wanted() { return nw::hc_q8_requested(); }
bool NativeDense::hc_side_names(const std::string& pack_dir, std::set<std::string>& hc, std::set<std::string>& others, std::string& err) {
    return nw::hc_side_names(pack_dir, hc, others, err);
}
void NativeDense::adopt(WeightTable& main, const WeightTable& side) { ndp::adopt_side_table(main.table_, side.table_); }
bool NativeDense::drop_hc_bf16(WeightTable& table, std::string& err) { return nw::drop_hc_bf16<Ops>(table.table_, g_hc_scratch, err); }

const uint16_t* hc_bf16_view(const WeightRef* w, int slot, void* stream) {
    return ca19::resolve_hc_bf16_view(w, slot, stream, g_hc_scratch,
                                      [](const uint8_t* src, uint16_t* dst, int64_t n0, int64_t n1, void* st) {
                                          archi::kernels::fused_gr_q8_rows_to_bf16(src, dst, n0, n1, st);
                                      });
}

bool NativeDense::load(const std::vector<std::string>& shards, WeightTable& table, std::string& err, bool include_ple_key) {
    struct ClearStaging { NativeDense* self; ~ClearStaging() { self->set_staging_view(nullptr, 0, nullptr, 0); } } clear_staging{this};
    Ops ops{{}, table, {}};
    nw::DenseMembers mem{scratch_, dense_arena_, hc_q8_arena_, loose_, weights_, hc_q8_, bytes_, hc_side_,
                         staging_slab_, staging_slab_bytes_, staging_events_, staging_event_count_};
    return nwq4::load_dense_q4(ops, mem, table.table_, shards, err, include_ple_key);
}

}  // namespace archi::core
