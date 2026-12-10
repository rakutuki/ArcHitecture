// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
//
// engine_q4/core/native_head_q4.cpp - Wave 5a: dedicated Q4 (Qwen4-35B-A3B) native head & embedding facade.
// Decoupled from engine/core/native_head.cpp (0-line modified for mainline invariance) and routed through the unified
// Q4 GGUF/PLE loader policy (own/q4/weights/q4_loader_policy_q4.hpp).

#include "archi/core/native_head.hpp"
#include "archi/core/on_device.hpp"
#include "archi/core/runtime.hpp"
#include "archi/artifact/gguf_reader.hpp"
#include "archi/kernels/iq_kernels.hpp"
#include "archi/kernels/native_mmvq.hpp"
#include "archi/platform/memory.hpp"
#include "archi/core/gpu.hpp"
#include "memory/native_weights_driver_b70.hpp"
#include "runtime/core_adapters_m19_b70.hpp"
#include "runtime/core_adapters_m20_b70.hpp"
#include "runtime/generate_m17_b70.hpp"
#include "weights/q4_loader_policy_q4.hpp"
#include <string>
#include <vector>

namespace archi::core {
namespace {
namespace nw = archi_own::native_weights_b70;
namespace ca19 = archi_own::core_adapters_m19_b70;
const NativeEmbed* g_embed = nullptr;

ARCHI_DEFINE_GPU_XFER_API(GpuApi, archi::gpu);

struct Ops : ca19::GpuTransferMixin<GpuApi, archi::gpu::Event> {
    using GgufModel = archi::GgufModel;
    using OnDevice = archi::core::OnDevice;
    static constexpr int kQ6KRows = archi::kernels::kNativeQ6KRows, kQ8Rows = archi::kernels::kNativeQ8Rows;

    static void compute_wait() { archi::core::Runtime::get().compute().wait(); }
    static void advise_willneed(const void* p, uint64_t n) { archi::platform::advise_willneed(p, n); }
    template <class T> static std::string check_architecture(const T& t) { return archi::check_architecture(t); }
    static uint64_t tensor_payload_bytes(const archi::TensorInfo& t) { return archi::tensor_payload_bytes(t); }
    static bool mmvq_supported(int t) { return archi::kernels::native_mmvq_supported(t); }
    static size_t mmvq_weight_bytes(int t, int n0, int n1) { return archi::kernels::native_mmvq_weight_bytes(t, n0, n1); }
    static size_t q8_1_bytes_rows(int n, int cols) { return archi::kernels::native_q8_1_bytes(n, cols); }
    static bool q6k_rows_ok(int n) { return archi::kernels::native_q6_k_rows_ok(n); }
    static bool q8_rows_ok(int n) { return archi::kernels::native_q8_0_rows_ok(n); }
    static void q6k_to_rows(void* w, int n_in, int n_out) {
        archi::kernels::native_q6_k_to_rows(w, n_in, n_out, &archi::core::Runtime::get().compute());
    }
    static void q8_to_rows(void* w, int n_in, int n_out) {
        archi::kernels::native_q8_0_to_rows(w, n_in, n_out, &archi::core::Runtime::get().compute());
    }
    ARCHI_FWD(q5_k_f32, archi::kernels::native_q5_k_f32)
    ARCHI_FWD(quantize_q8_1, archi::kernels::native_quantize_q8_1)
    ARCHI_FWD(mmvq, archi::kernels::native_mmvq)
    ARCHI_FWD_EACH(, archi::kernels, embed_type_supported, iq_embed_rows, iq_dequant_f32)
    static int64_t iq_row_bytes(int t, int64_t n) { return static_cast<int64_t>(archi::kernels::iq_row_bytes(t, n)); }
    static const Runtime* owner(const void* p) { return Runtime::owner(p); }
    static const Runtime* owner_of_stream(const void* s) { return Runtime::owner_of_stream(s); }
    static const Runtime* current_runtime() { return &Runtime::get(); }
};
}

NativeHead::~NativeHead() {
    ca19::destroy_native_head(scratch_, weights_, [](void* p) { archi::gpu::free(p); });
}

bool NativeHead::load(const std::string& path, int64_t n_in, int64_t n_out, std::string& err) {
    static_assert(archi::q4_loader::kQ4NEmbd == 2048);
    struct ClearStaging { NativeHead* self; ~ClearStaging() { self->set_staging_view(nullptr, 0, nullptr, 0); } } clear_staging{this};
    nw::HeadMembers m{weights_, scratch_, bytes_, n_in_, n_out_, type_, staging_slab_, staging_slab_bytes_,
                      staging_events_, staging_event_count_};
    return nw::load_head<Ops>(m, path, n_in, n_out, err);
}

bool NativeHead::run(const float* mixed, float* logits, void* stream, std::string& err) const {
    return nw::run_head<Ops>(loaded(), type_, weights_, scratch_, n_in_, n_out_, mixed, logits, stream, err);
}

void set_native_embed(const NativeEmbed* e) { g_embed = e; }
const NativeEmbed* native_embed() { return g_embed; }

NativeEmbed::~NativeEmbed() {
    ca19::destroy_native_embed(copy_thread_, copies_, host_, [](void* p) { archi::gpu::free(p); });
}

void NativeEmbed::ensure_ready() const {
    nw::embed_ensure_ready(copy_pending_, copy_ok_, copy_err_,
                           [this](std::string& e) { return const_cast<NativeEmbed*>(this)->wait_ready(e); });
}

bool NativeEmbed::wait_ready(std::string& err) {
    nw::EmbedMembers m{host_, copy_pending_, ready_mutex_, copy_thread_, copy_ok_, copy_err_, dev_, bytes_, row_, n_embd_,
                       n_vocab_, type_};
    return nw::embed_wait_ready(m, err);
}

const void* NativeEmbed::table_for(void* stream) const {
    ensure_ready();
    return nw::embed_table_for<Ops>(host_, dev_, bytes_, copies_mutex_, copies_, stream);
}

bool NativeEmbed::load(const std::string& path, int64_t n_embd, int64_t n_vocab, std::string& err) {
    nw::EmbedMembers m{host_, copy_pending_, ready_mutex_, copy_thread_, copy_ok_, copy_err_, dev_, bytes_, row_, n_embd_,
                       n_vocab_, type_};
    return nw::embed_load<Ops>(m, path, n_embd, n_vocab, err);
}

bool NativeEmbed::load_async(const std::string& path, int64_t n_embd, int64_t n_vocab, std::string& err) {
    nw::EmbedMembers m{host_, copy_pending_, ready_mutex_, copy_thread_, copy_ok_, copy_err_, dev_, bytes_, row_, n_embd_,
                       n_vocab_, type_};
    return nw::embed_load_async<Ops>(m, path, n_embd, n_vocab, err);
}

void NativeEmbed::gather_dev(const int32_t* tokens, int64_t n_tok, float* out, void* stream) const {
    nw::embed_gather_dev<Ops>(type_, table_for(stream), row_, tokens, n_tok, n_embd_, out, stream);
}

void NativeEmbed::gather_one(int64_t token, float* out, void* stream) const {
    nw::embed_gather_one<Ops>(type_, table_for(stream), row_, token, n_embd_, out, stream);
}

}
