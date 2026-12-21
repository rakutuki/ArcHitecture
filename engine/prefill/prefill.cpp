// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/prefill/prefill.hpp"
#include "archi/core/mtp.hpp"
#include "archi/core/progress.hpp"
#include "archi/core/device.hpp"
#include "archi/core/native_dense.hpp"
#include "archi/core/on_device.hpp"
#include "archi/platform/aux_cpus.hpp"
#include "archi/core/per_device.hpp"
#include "archi/core/runtime.hpp"
#include "archi/core/remote_experts.hpp"
#include "archi/platform/direct_file.hpp"
#include "archi/core/layout.hpp"
#include "archi/kernels/cpu/expert.hpp"
#include "archi/kernels/native_qsa.hpp"
#include "archi/kernels/native_qsa_indexer.hpp"
#include "archi/kernels/ngram.hpp"
#include "archi/kernels/ple.hpp"
#include "archi/kernels/native_ple_postops.hpp"
#include "archi/kernels/iq_kernels.hpp"
#include "archi/kernels/cpu/expert_layout.hpp"
#include "archi/kernels/cpu/native_expert.hpp"
#include "archi/kernels/cpu/pool.hpp"
#include "archi/kernels/qsa.hpp"
#include "archi/kernels/kv_stream.hpp"
#include "archi/kernels/cvec.hpp"
#include "archi/kernels/elementwise.hpp"
#include "archi/kernels/kv_q4.hpp"
#include "archi/core/layer.hpp"
#include "archi/core/native_head.hpp"
#include "archi/kernels/verify_kernels.hpp"
#include "archi/kernels/qsa_decode_attn.hpp"
#include "archi/kernels/qsa_prompt_attn.hpp"
#include "archi/kernels/qsa_select.hpp"
#include "archi/kernels/xmx_gemm.hpp"
#include "archi/prefill/gemm.hpp"
#include "runtime/prefill_m20_b70.hpp"
#include "hcw_write_bridge.hpp"
#include "archi/kernels/iq_mmq.hpp"
#include "archi/prefill/moe_mmq.hpp"
#include "archi/prefill/kernels.hpp"
#include "archi/prefill/kva.hpp"
#include "archi/core/gpu.hpp"

namespace archi::prefill {
using namespace hcw;
namespace p20 = archi_own::prefill_m20_b70;
namespace psb = p20::psb;
namespace ppl = p20::ppl;
namespace drv = p20::drv;
namespace pex = p20::pex;
namespace pm = archi_own::prefill_m17_b70;
namespace p8 = p20::p8;
namespace p19 = p20::p19;
using archi_own::hc_compare_b70::hcf_compare;
using archi_own::hc_compare_b70::kHcfMaxLayers;
static_assert(hcw::kHcwMaxLayers == kHcfMaxLayers, "hcw_seen / counters are sized with kHcfMaxLayers");

namespace {
using Clock = pex::Clock;
using pex::ms_since;
using PG = p20::PG;
inline int64_t MAXBLOB() { return static_cast<int64_t>(archi::kernels::cpu::expert_layout().max_blob); }
inline size_t MMQ_SLOT() { return p19::align_mmq_slot(MAXBLOB()); }
using drv::force_pageable;
using drv::stager_sleep;
using drv::bf16x2;
using drv::cross_chunk_on;
using drv::gpu_group_own_on;
using drv::mmq_tab_on;

using p20::cfg;
using p20::cpu_share_env;
using p20::cpu_share_on;
using p20::group_cap_on;
using p20::mmq_group_rows_cap;
using p20::handoff_pipe_pieces;
using p20::handoff_pipe_worker;
using p20::hcf_counters;
inline int ring_slots(size_t T) {
    return p19::compute_ring_slots(T, MAXBLOB(), [] {
        static archi::core::PerDevice<uint64_t> per_device;
        const int dev = archi::core::current_device();
        return per_device.get(archi::core::Runtime::at(dev).device(),
                              [dev] { return archi::core::device_info(dev).total_bytes; });
    });
}

struct GpuApi {
    ARCHI_FWD_EACH(, archi::gpu, alloc_host, free, copy_async, stream_sync, stream_destroy, device_sync, host_unregister_on)
};
struct KernelApi { ARCHI_FWD(copy_i32_from_mapped, archi::kernels::copy_i32_from_mapped) };
struct AuxApi { ARCHI_FWD_EACH(, archi::aux_cpus, note_owned_thread, pin_current_thread) };
struct PlatformApi { ARCHI_FWD(free_aligned, archi::platform::DirectFile::free_aligned) };

inline psb::HostAllocOps host_ops() { return p19::make_host_alloc_ops<GpuApi>(force_pageable()); }
using HostCopyOps = p19::HostCopyOpsT<archi::gpu::Stream, GpuApi, KernelApi>;
template <class T> using HostVec = pex::HostVecAdapter<T, psb::HostVec<T>, archi::gpu::Stream, HostCopyOps>;

struct GpuEvOps {
    using Event = archi::gpu::Event;
    using Stream = archi::gpu::Stream;
    ARCHI_FWD_EACH(, archi::gpu, event_create, event_destroy, event_sync, event_record, event_elapsed_ms, copy_async, stream_sync)
};
using PfTimer = drv::PfTimerT<GpuEvOps>;
using MmqPlan = ppl::MmqPlan;
const MmqPlan& mmq_plan();

inline archi::kernels::QsaAttnPools pools_of(const archi::kernels::KvHostPools& h, const int32_t* table) {
    return pex::fill_attn_pools<archi::kernels::QsaAttnPools>(h, table);
}
}

void set_cpu_share(double share) { cfg().cpu_share_fixed = pm::clamp_cpu_share(share); }
double cpu_share_setting() { return cpu_share_env(); }

using Stager = psb::StagerCore;
using PinnedUpload = psb::PinnedUpload;
struct StagerHost : pex::StagerHostBase<archi::gpu::Event, GpuEvOps> {};
struct UploadEv : pex::EventSlotPool<archi::gpu::Event, 4, GpuEvOps> {};
using StagerAdapterOps = p19::StagerAdapterOpsT<archi::core::OnDevice, core::ExpertSource, AuxApi>;
inline Stager::Ops stager_ops(StagerHost* h) {
    return pex::make_stager_ops<Stager::Ops, Stager::Job, StagerHost, StagerAdapterOps>(h, host_ops(), stager_sleep());
}
using p20::to_stager_jobs;

struct SeqCtx : p19::SeqCtxT<core::ExpertSource, archi::kernels::cpu::ExpertLayout> {};
inline ppl::SeqOps seq_ops_of(SeqCtx* s) { return pex::make_seq_ops<ppl::SeqOps>(s); }

struct ImplTypes {
    using WeightTable = core::WeightTable; using ModelGeometry = core::ModelGeometry; using SessionState = core::SessionState;
    using ExpertSource = core::ExpertSource; using ExpertCache = core::ExpertCache; using PrefillStats = archi::prefill::PrefillStats;
    using Gemm = archi::prefill::Gemm; using MmqContext = mmq::Context; using KvHostPools = archi::kernels::KvHostPools;
    using NativeAct = archi::kernels::cpu::NativeAct; using ExpertJobMulti = archi::kernels::cpu::ExpertJobMulti;
    using Stream = archi::gpu::Stream; using Event = archi::gpu::Event; using StagerHost = archi::prefill::StagerHost;
    using UploadEv = archi::prefill::UploadEv; using GpuEvOps = archi::prefill::GpuEvOps;
    template <class T> using HostVec = archi::prefill::HostVec<T>;
    static psb::HostAllocOps host_ops() { return ::archi::prefill::host_ops(); }
};
struct Prefill::Impl : p20::PrefillImplBase<ImplTypes> {};

using HelperShareOps = p19::HelperShareOpsT<core::OnDevice, GpuApi, PlatformApi>;
struct Prefill::HelperShare : pex::HelperShareBase<core::RemoteExperts, archi::gpu::Stream, mmq::Context, HelperShareOps> {};

Prefill::Prefill() : impl_(new Impl) {}
Prefill::~Prefill() { release(); }
void Prefill::reset() { release(); impl_ = std::make_unique<Impl>(); stats_ = {}; }
std::string experts_path() { return pex::format_experts_path(mmq_plan(), mmq::path()); }

namespace {
struct PfdOps : pm::PfIndexConstants, PG {
    using Clock = archi::prefill::Clock; using Gemm = archi::prefill::Gemm; using HcwScratch = archi::prefill::HcwScratch;
    using KvaConfig = archi::prefill::KvaConfig; using KvaEngine = archi::prefill::KvaEngine; using PfTimer = archi::prefill::PfTimer;
    using PrefillLink = archi::prefill::PrefillLink; using SeqCtx = archi::prefill::SeqCtx; using Stager = archi::prefill::Stager;
    using StagerHost = archi::prefill::StagerHost; using core_ExpertCache = core::ExpertCache; using core_ExpertSource = core::ExpertSource;
    using core_LayerView = core::LayerView; using core_ModelGeometry = core::ModelGeometry; using core_NativeEmbed = core::NativeEmbed;
    using core_OnDevice = core::OnDevice; using core_QsaState = core::QsaState; using core_SessionState = core::SessionState;
    using core_WeightKind = core::WeightKind; using core_WeightRef = core::WeightRef; using core_WeightTable = core::WeightTable;
    using gpu_Event = archi::gpu::Event; using gpu_Stream = archi::gpu::Stream; using k_KvHostPools = archi::kernels::KvHostPools;
    using k_PleOut = archi::kernels::PleOut; using k_PleWeights = archi::kernels::PleWeights; using k_QsaAttnPools = archi::kernels::QsaAttnPools;
    using k_QsaIndexerBuffers = archi::kernels::QsaIndexerBuffers; using k_QsaShapes = archi::kernels::QsaShapes;
    using k_XmxType = archi::kernels::XmxType; using kcpu_ExpertJobMulti = archi::kernels::cpu::ExpertJobMulti;
    using kcpu_ExpertLayout = archi::kernels::cpu::ExpertLayout; using kcpu_NativeFmt = archi::kernels::cpu::NativeFmt;
    using mmq_Context = mmq::Context; using mmq_GatherGroup = mmq::GatherGroup; using mmq_Product = mmq::Product;
    using F16Dbg = p8::F16Dbg;

    static constexpr auto MAXBLOB = archi::prefill::MAXBLOB; static constexpr auto MMQ_SLOT = archi::prefill::MMQ_SLOT;
    static inline auto& g_expert_group = archi::prefill::cfg().expert_group;
    static constexpr auto kHcfMaxLayers = archi::prefill::kHcfMaxLayers; static constexpr auto kHcwOuts = archi::prefill::kHcwOuts;
    static constexpr auto kKvaShapeReason = archi::prefill::kKvaShapeReason;
    static constexpr auto k_NG_HC_DIM = archi::kernels::NG_HC_DIM; static constexpr auto k_NG_HIST = archi::kernels::NG_HIST;
    static constexpr auto k_PLE_N_HEADS = archi::kernels::PLE_N_HEADS; static constexpr auto k_kIqGemmGroup = archi::kernels::kIqGemmGroup;
    static constexpr auto k_kIqGemmTileRows = archi::kernels::kIqGemmTileRows; static constexpr auto k_kStepCount = archi::kernels::kStepCount;
    static constexpr auto k_kStepNBid = archi::kernels::kStepNBid; static constexpr auto k_kStepPos = archi::kernels::kStepPos;
    static constexpr auto k_kStepWidth = archi::kernels::kStepWidth; static constexpr auto k_kTopkMaxCells = archi::kernels::kTopkMaxCells;
    static constexpr auto kcpu_MAXT = archi::kernels::cpu::MAXT; static constexpr auto own_kHcD = archi_own::kHcD;
    static constexpr auto own_kHcLR = archi_own::kHcLR; static constexpr auto own_kHcN = archi_own::kHcN;
    static constexpr auto own_kHcStreams = archi_own::kHcStreams;
    static constexpr int64_t kPrefillGroupExperts = own::prefill_group_b70::kExperts;
    static constexpr size_t kPrefillGroupScratchBytes = own::prefill_group_b70::kScratchBytes;
    static constexpr size_t kPrefillGroupBlkOffElems = own::prefill_group_b70::kBlkOffElems;

    ARCHI_FWD_EACH(aux_, archi::aux_cpus, pin_current_thread)
    ARCHI_FWD_EACH(, archi::prefill, bf16x2, blob_dequant_f16, cpu_share_env, cpu_share_on, cross_chunk_on, gate_attn,
                   gather_rows, gather_rows16, gdn_conv, gdn_gates, gdn_recurrence, gr_broadcast)
    ARCHI_FWD_EACH(, archi::prefill, gr_mix_r, gr_norm_rs, gr_silu, gr_write, gr_write_cvec_norm_rs, gr_write_norm_rs,
                   group_cap_on, handoff_piece, handoff_pipe_pieces, hcf_compare, hcf_counters, kv_append)
    ARCHI_FWD_EACH(, archi::prefill, kva_config, kva_engine, moe_combine, ms_since, pools_of, ring_slots, rms_rows,
                   rope, round_f16, route, split_q, stager_ops)
    ARCHI_FWD_EACH(, archi::prefill, swiglu_interleaved, swiglu_pair, to_bf16, to_f16, to_stager_jobs)
    ARCHI_FWD_EACH(core_, archi::core, current_device)
    ARCHI_FWD_EACH(core_, core, embed_row, hc_bf16_view, is_qsa_layer, native_embed, progress_at, progress_beat, qsa_attn_pools, qsa_kv_format)
    ARCHI_FWD_EACH(direct_, archi::platform::DirectFile, alloc_aligned)
    ARCHI_FWD_EACH(gpu_, archi::gpu, alloc_device, alloc_host, copy, copy_async, copy_async_after, device_name,
                   event_create, event_destroy, event_elapsed_ms, event_record, event_sync, free)
    ARCHI_FWD_EACH(gpu_, archi::gpu, host_register_on, last_error, mem_info, memset_async, stream_create,
                   stream_create_copy, stream_destroy, stream_sync, stream_wait_event)
    ARCHI_FWD_EACH(k_, archi::kernels, add_streams_broadcast, cvec, cvec_apply, embedding_gather_dev,
                   fwht256_inplace_cuda, hadamard_device_signs, hadamard_rows_f16, iq_dequant_expert_f16,
                   iq_dequant_expert_f16_own, iq_dequant_experts_f16_group_own, iq_dequant_f16, iq_dequant_gu_f16)
    ARCHI_FWD_EACH(k_, archi::kernels, iq_gemm_grouped_f16, iq_gemm_grouped_ok, iq_mmq_type_dup, kv_append_q4,
                   kv_hybrid_k_half, kv_hybrid_v_half, kv_q4_bytes_per_head, kv_stage_from_host, native_ple_postops_batch,
                   native_qsa_indexer_append, native_qsa_indexer_append_batch, native_qsa_rms_norm_grouped)
    ARCHI_FWD_EACH(k_, archi::kernels, ngram_rows, ple_block, ple_history_advance, ple_native_postops_enabled,
                   qsa_block_scores, qsa_block_scores_tc, qsa_block_topk, qsa_decode_attn_batch, qsa_decode_attn_scratch_floats,
                   qsa_prompt_attn_batch, qsa_real_shapes, qsa_selection_width)
    ARCHI_FWD_EACH(k_, archi::kernels, qsa_step_fill, rope_scaling, xmx_available, xmx_gemm_grouped, xmx_gemm_ok)
    ARCHI_FWD_EACH(kcpu_, archi::kernels::cpu, expert_layout, native_mixed_gu, native_quant_act)
    ARCHI_FWD_EACH(mmq_, mmq, built_dp4a, chosen, gather_native, gather_native_group, iota, matrix_bytes, q8_bytes,
                   quantize, quantize_scatter, supported, swiglu)
    ARCHI_FWD_EACH(own_, archi_own, hc_expand_mix, hc_mix, hc_silu)
    ARCHI_FWD_EACH(u_, archi::prefill, gpu_group_own_on, mmq_group_rows_cap, mmq_plan, mmq_tab_on)

    // Stage 5B hotfix (Fix 3): transparent dispatch between main (5-arg) and Q4 overlay (6-arg with row_scales=nullptr).
    static void k_cvec_apply_branch(float* X, int64_t layer, int64_t T, int64_t x_ld, void* stream) {
        auto call = [](auto fn, float* x, int64_t l, int64_t t, int64_t ld, void* s) {
            if constexpr (std::is_invocable_v<decltype(fn), float*, int64_t, int64_t, int64_t, const float*, void*>) {
                fn(x, l, t, ld, nullptr, s);
            } else {
                fn(x, l, t, ld, s);
            }
        };
        call(&archi::kernels::cvec_apply_branch, X, layer, T, x_ld, stream);
    }
    template <class... A> static bool bf16_proj(A&&... a) { return drv::bf16_proj<PfdOps>(std::forward<A>(a)...); }
    template <class... A> static bool native_proj(A&&... a) { return drv::native_proj<PfdOps>(std::forward<A>(a)...); }
    template <class... A> static auto need(A&&... a) { return drv::need<PfdOps>(std::forward<A>(a)...); }
    static bool hcf_env_flag(const char* n, bool d) { return drv::hcf_env_flag(n, d); }
    static bool hcf_static_ok(bool hc_own, std::string& why) { return drv::hcf_static_ok<PfdOps>(hc_own, why); }
    static std::atomic<bool>& once_flag(int i) { static std::atomic<bool> f[8]; return f[i]; }
    static std::string& hcf_why() { static std::string s; return s; }
    static F16Dbg& f16_dbg() { return p8::f16_dbg(); }
    static core::Runtime& core_runtime() { return core::Runtime::get(); }
    template <class... A> static void prefill_group_hist_and_scan(void* cs, A&&... a) {
        own::prefill_group_b70::hist_and_scan_512_b70(core::Runtime::get().stream(cs), std::forward<A>(a)...);
    }
    template <class... A> static void prefill_group_scatter_slots(void* cs, A&&... a) {
        own::prefill_group_b70::scatter_slots_512_b70(core::Runtime::get().stream(cs), std::forward<A>(a)...);
    }
};

const MmqPlan& mmq_plan() {
    static core::PerDevice<MmqPlan> plans;
    return plans.get(core::Runtime::get().device(), [] { return drv::make_mmq_plan<PfdOps>(); });
}
}

void Prefill::release() { p20::cg::with_set(impl_, [](auto& i) { drv::release<PfdOps>(i); }); }
bool Prefill::set_helper(core::RemoteExperts* helper, int64_t max_rows, std::string& err) { return drv::set_helper<PfdOps>(helper_, helper, max_rows, err); }
bool Prefill::init(const core::WeightTable& wt, const core::ModelGeometry& g, core::SessionState& ss,
                   core::ExpertSource* src, const core::ExpertCache* cache, const int32_t* host_res, int64_t chunk,
                   void* stream, std::string& err, void* borrow, uint64_t borrow_bytes) {
    return drv::init<PfdOps>(*impl_, &stats_, stage_lb_, stage_le_, next_, wt, g, ss, src, cache, host_res, chunk, stream, err, borrow, borrow_bytes);
}
bool Prefill::carve(size_t T, void* alloc) { return drv::carve<PfdOps>(*impl_, T, *static_cast<drv::Alloc<PfdOps>*>(alloc)); }
bool Prefill::relayout(int64_t chunk, void* borrow, uint64_t borrow_bytes, std::string& err) { return drv::relayout<PfdOps>(*impl_, chunk, borrow, borrow_bytes, err); }
bool Prefill::draft_kv(core::MtpDrafter& mtp, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err, const char** why) {
    return drv::draft_kv<PfdOps>(*impl_, mtp, R_rows, next_tokens, n, cell0, err, why);
}
uint64_t Prefill::bytes_needed(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk) { return drv::bytes_needed<PfdOps>(g, ss, chunk); }
int64_t Prefill::chunk() const { return impl_->T; }
void Prefill::set_ring_override(int slots) { cfg().ring_override = pm::clamp_ring_override(slots, PG::RING_MAX); }
void Prefill::set_pinned_share(double share) { cfg().pinned_share = share; }
void Prefill::set_group_cap(bool on) { cfg().group_cap = on; }
bool Prefill::group_cap() { return cfg().group_cap; }
void Prefill::set_expert_group(int g) { cfg().expert_group = pm::clamp_expert_group(g); }
int Prefill::expert_group() { return cfg().expert_group; }
double Prefill::pinned_share() { return cfg().pinned_share; }

bool Prefill::run(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    struct {
        using HelperShare = Prefill::HelperShare; Impl& impl; PrefillStats& stats_; std::unique_ptr<HelperShare>& helper_;
        const float* const*& embd_rows; std::function<bool()>& should_stop; decltype(Prefill::on_chunk)& on_chunk;
        decltype(Prefill::on_stage_chunk)& on_stage_chunk; int64_t& stage_lb_; int64_t& stage_le_; PrefillLink*& next_;
        const float*& hand_in_; gpu::Event* const*& hand_ev_; int& hand_pieces_; kernels::cpu::ExpertPool*& cpu_pool_;
    } b{*impl_, stats_, helper_, embd_rows, should_stop, on_chunk, on_stage_chunk, stage_lb_, stage_le_, next_,
        hand_in_, hand_ev_, hand_pieces_, cpu_pool_};
    return drv::run<PfdOps>(b, tokens, n, pos0, err);
}

void handoff_piece(int64_t T, int P, int i, int64_t& r0, int64_t& nr) { psb::handoff_piece_b70(T, P, i, r0, nr); }

bool PrefillLink::chunk_pieces(const float* rows, gpu::Event* const* landed, int pieces, const int64_t* tokens,
                               int64_t T, int64_t p0, std::string& err) {
    return p20::cg::then_ret(pex::sync_handoff_pieces(landed, pieces, archi::gpu::event_sync, archi::gpu::last_error, err),
                             [&] { return chunk(rows, tokens, T, p0, err); });
}

struct InProcessPrefill::Worker : ppl::PrefillWorkerQueue {
    Worker() : ppl::PrefillWorkerQueue([] { archi::aux_cpus::pin_current_thread(); }) {}
};
InProcessPrefill::InProcessPrefill() = default;
InProcessPrefill::~InProcessPrefill() { pex::in_process_drain(run_); }
bool InProcessPrefill::start(const int64_t* tokens, int64_t T, int64_t p0) {
    return pex::in_process_start(handoff_pipe_worker(), worker_, run_, [this, tokens, T, p0] { return next_->run(tokens, T, p0, err_); });
}
bool InProcessPrefill::chunk(const float* rows, const int64_t* tokens, int64_t T, int64_t p0, std::string&) {
    next_->accept_rows(rows);
    return start(tokens, T, p0);
}
bool InProcessPrefill::chunk_pieces(const float* rows, gpu::Event* const* landed, int pieces, const int64_t* tokens,
                                    int64_t T, int64_t p0, std::string&) {
    next_->accept_rows(rows, landed, pieces);
    return start(tokens, T, p0);
}
bool InProcessPrefill::wait(std::string& err) { return pex::in_process_wait(run_, err_, err); }

}
