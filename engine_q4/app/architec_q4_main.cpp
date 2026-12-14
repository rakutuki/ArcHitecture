// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT

#include "archi/core/runtime.hpp"
#include "archi/core/device.hpp"
#include "archi/core/expert_cache.hpp"
#include "archi/core/conversation_snapshot.hpp"
#include "archi/core/conversation_disk.hpp"
#include "archi/core/conversation_file.hpp"
#include "archi/core/logit_bias.hpp"
#include "archi/core/session_save_reclaim.hpp"
#include "archi/core/conversation_memory.hpp"
#include "archi/core/stall_hook.hpp"
#include "archi/core/expert_source.hpp"
#include "archi/core/pinned.hpp"
#include "archi/core/remote_experts.hpp"
#include "archi/core/on_device.hpp"
#include "archi/core/layer.hpp"
#include "archi/core/layout.hpp"
#include "archi/core/session.hpp"
#include "archi/core/weights.hpp"
#include "archi/kernels/cpu/expert.hpp"
#include "archi/kernels/cpu/pool.hpp"
#include "archi/platform/aux_cpus.hpp"
#include "archi/platform/thread_name.hpp"
#include "archi/kernels/cpu/expert_layout.hpp"
#include "archi/kernels/cpu/canon_expert.hpp"
#include "archi/kernels/ngram.hpp"
#include "archi/kernels/native_mmvq.hpp"
#include "archi/kernels/s2_expert_grouped.hpp"
#include "archi/kernels/sampler.hpp"
#include "archi/kernels/verify_kernels.hpp"
#include "archi/kernels/shared_expert.hpp"
#include "archi/kernels/native_moe.hpp"
#include "archi/kernels/native_gdn.hpp"
#include "archi/kernels/native_router.hpp"
#include "archi/kernels/native_qsa.hpp"
#include "archi/kernels/native_qsa_indexer.hpp"
#include "archi/kernels/native_rope.hpp"
#include "archi/kernels/rope_scaling.hpp"
#include "archi/kernels/mrope.hpp"
#include "archi/kernels/kv_q4.hpp"
#include "archi/kernels/qsa.hpp"
#include "archi/core/native_head.hpp"
#include "archi/core/verify.hpp"
#include "archi/core/mtp.hpp"
#include "archi/core/coupled_draft.hpp"
#include "archi/prefill/prefill.hpp"
#include "archi/prefill/share_rules.hpp"
#include "archi/core/native_dense.hpp"
#include "archi/program/logits_selection.hpp"
#include "archi/program/conv_cache.hpp"
#include "archi/program/draft_kv_plan.hpp"
#include "archi/program/batch_groups.hpp"
#include "archi/program/split_rules.hpp"
#include "archi/program/message_boundary.hpp"
#include "archi/spec/draft_policy.hpp"
#include "archi/spec/draft_source.hpp"
#include "archi/spec/suffix_drafter.hpp"
#include "archi/spec/spec_start.hpp"
#include "archi/kernels/cvec.hpp"
#include "archi/prefill/gemm.hpp"
#include "archi/prefill/moe_mmq.hpp"
#include "archi/kernels/iq_kernels.hpp"
#include "archi/core/wintrace.hpp"
#include "archi/core/progress.hpp"
#include "archi/artifact/gguf_reader.hpp"
#include "archi/artifact/model_spec.hpp"
#include "archi/platform/direct_file.hpp"
#include "archi/platform/memory.hpp"
#include "archi/core/gpu.hpp"

#include "runtime/generate_umbrella_b70.hpp"
#include "runtime/generate_ops_m20_b70.hpp"

// ---- Wave 3b (ArcHitecture-F): compile-time Q4 geometry guards ----
static_assert(archi::core::ModelGeometry{}.n_embd == 2048, "architec-q4 requires n_embd == 2048");
static_assert(archi::core::ModelGeometry{}.n_layers == 40, "architec-q4 requires n_layers == 40");
static_assert(archi::core::ModelGeometry{}.n_expert == 256, "architec-q4 requires n_expert == 256");
static_assert(archi::core::ModelGeometry{}.n_ff == 512, "architec-q4 requires n_ff == 512");
static_assert(archi::core::ModelGeometry{}.n_head == 16, "architec-q4 requires n_head == 16");
static_assert(archi::core::ModelGeometry{}.ssm_v_heads == 32, "architec-q4 requires ssm_v_heads == 32");
static_assert(archi::kernels::NG_N_EMBD == 2048, "architec-q4 requires NG_N_EMBD == 2048");
static_assert(archi::kernels::PLE_HEAD_DIM == 128, "architec-q4 requires PLE_HEAD_DIM == 128");
static_assert(archi::kernels::cpu::H == 2048 && archi::kernels::cpu::FF == 512 && archi::kernels::cpu::NE == 256,
              "architec-q4 requires CPU expert 2048/512/256");

static long long g_archi_skipped_rounds = 0;

struct GpuCommonOps {
    ARCHI_FWD_EACH(gpu_, archi::gpu, alloc_device, alloc_host, copy, copy_async, device_name, device_sync)
    ARCHI_FWD_EACH(gpu_, archi::gpu, event_create, event_destroy, event_record, event_sync, free, last_error)
    ARCHI_FWD_EACH(gpu_, archi::gpu, mem_info, memset, stream_create, stream_destroy, stream_sync)
    static const char* engine_version() { return "architec-q4-1.10.0"; }
};

namespace {

struct ProgressSrc { static const archi::core::Progress& get() { return archi::core::progress(); } };
struct LayoutSrc { static const auto& get() { return archi::kernels::cpu::expert_layout(); } };
struct GpuRawApi {
    ARCHI_FWD_EACH(, archi::gpu, copy_async, stream_sync, device_sync, last_error, mem_info)
};

using ImgKey = archi::core::ConversationImageKey;
using ConvCheckpoint = archi::core::ConversationCheckpoint;
using ConvStateSizes = archi::core::ConversationStateSizes;

std::string vram_free_note() { return ge::vram_free_note([](size_t* f, size_t* t) { return archi::gpu::mem_info(f, t); }); }
bool helper_holds(const archi::core::ExpertDispatch& d, int64_t layer, int32_t expert) { return gh::helper_holds(d, layer, expert); }

using SwapHome = gh::SwapHomeT<archi::core::ExpertCache, archi::gpu::Stream>;
using SwapOps = g19::SwapOpsT<SwapHome, archi::gpu::Stream, archi::core::OnDevice, GpuRawApi, LayoutSrc>;

template <class Swap, class Locate>
bool resident_stage_swaps(archi::core::FileExpertSource& src, const std::vector<int32_t>& host_res, int64_t n_expert,
                          std::vector<Swap>& swaps, Locate locate) {
    return gh::resident_stage_swaps<SwapOps>(src, host_res, n_expert, swaps, locate);
}

const uint8_t* blob_to_copy(archi::core::ExpertSource* src, int64_t layer, int64_t expert, std::vector<uint8_t>& tmp) {
    return ge::blob_to_copy(src, layer, expert, tmp, [] { return archi::kernels::cpu::expert_layout().max_blob; });
}

void extra_sources_reset() { ge::extra_sources_reset(archi::spec::extra_draft_sources()); }
void extra_sources_append(const int32_t* t, size_t n) { ge::extra_sources_append(archi::spec::extra_draft_sources(), t, n); }

using Drive = gh::DriveT<archi::core::ExpertDispatch>;
struct DriveOps {
    ARCHI_FWD(dispatch, archi::core::expert_pool_dispatch)
    ARCHI_FWD(dispatch_multi, archi::core::expert_pool_dispatch_multi)
};
void drive_pool(void* user, const float* x_f, const int32_t* ids, const float* weights, int64_t n_embd, int64_t k, float* out) {
    gh::drive_pool<Drive, DriveOps>(user, x_f, ids, weights, n_embd, k, out);
}
void drive_pool_multi(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out, int64_t layer) {
    gh::drive_pool_multi<Drive, DriveOps>(user, x_f, ids, n_tok, k, out, layer);
}

using SplitDrive = gh::SplitDriveT<Drive, archi::core::GpuPlanSink>;
struct SplitOps { ARCHI_FWD(drive_multi, drive_pool_multi) };
void drive_pool_split(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out, int64_t layer) {
    gh::drive_pool_split<SplitDrive, SplitOps>(user, x_f, ids, n_tok, k, out, layer);
}

struct StageTypes {
    using WeightTable = archi::core::WeightTable; using NativeDense = archi::core::NativeDense;
    using NativeHead = archi::core::NativeHead; using SessionState = archi::core::SessionState;
    using Stream = archi::gpu::Stream; using ExpertCache = archi::core::ExpertCache;
    using Verifier = archi::core::Verifier; using Prefill = archi::prefill::Prefill; using Event = archi::gpu::Event;
};
using GpuStage = gh::GpuStageT<StageTypes>;

std::string ram_note(const std::optional<archi::core::HostMemoryReading>& mem) {
    return ge::ram_note(mem, [](auto s) { return archi::core::memory_source_name(s); });
}
std::string stage_text() { return ge::stage_text(archi::core::progress()); }

ge::PlDiagT<archi::core::Verifier> g_pl_diag;
void pl_diag_print(std::FILE* f) { ge::pl_diag_print(f, g_pl_diag); }

std::atomic<int64_t> g_req_vram_free_mib{-1};
struct StallApi {
    static const char* version() { return ARCHI_CORE_VERSION; }
    ARCHI_FWD_EACH(, archi::core, progress_now_ms, diag_pool_fn, diag_verify_fn, diag_pipeline_fn)
};
using StallOps = g19::StallOpsT<ProgressSrc, StallApi>;
void stall_report(std::FILE* f, uint64_t layers_during) { gh::stall_report<StallOps>(f, layers_during, g_req_vram_free_mib); }

struct ThreadApi {
    ARCHI_FWD(pin_current_thread, archi::kernels::cpu::pin_current_thread)
    ARCHI_FWD(note_owned_thread, archi::aux_cpus::note_owned_thread)
    ARCHI_FWD(aux_pin_current_thread, archi::aux_cpus::pin_current_thread)
};
using JobThread = ge::JobThreadT<g19::JobThreadOpsT<ThreadApi>>;

inline bool adapt_cuts_windows() {
    return ge::adapt_cuts_windows(
        []() -> const auto& { return archi::kernels::cpu::expert_layout(); },
        [](const auto& f) { return archi::kernels::cpu::canon_layer(f); });
}

void mem_mark(const char* where) { gh::mem_mark<g19::TraceOpsT<GpuRawApi>>(where); }

ConvStateSizes conv_state_sizes(const archi::core::ModelGeometry& g) {
    return ge::conv_state_sizes<ConvStateSizes>(g, [](const auto& gm, auto& z, auto& e) {
        archi::core::conversation_state_sizes(gm, z, e);
    });
}
bool checkpoint_save(ConvCheckpoint& c, const archi::core::SessionState& ss, const archi::core::ModelGeometry& g) {
    return ge::checkpoint_io("save", c, ss, g, [](auto& ck, const auto& s, const auto& gm, auto& e) {
        return archi::core::conversation_checkpoint_save(ck, s, gm, e);
    });
}
bool checkpoint_restore(const ConvCheckpoint& c, archi::core::SessionState& ss, const archi::core::ModelGeometry& g) {
    return ge::checkpoint_io("restore", c, ss, g, [](auto& ck, auto& s, const auto& gm, auto& e) {
        return archi::core::conversation_checkpoint_restore(ck, s, gm, e);
    });
}

struct CvecUploadApi { ARCHI_FWD(upload, archi::kernels::cvec_upload) };
using CvecOps = g19::CvecOpsT<archi::core::SessionIdentityBuilder, archi::GgufFile, CvecUploadApi>;
bool load_control_vectors(const Options& o, const archi::core::ModelGeometry& g, std::string& summary,
                          uint64_t& digest, std::string& err) {
    return gh::load_control_vectors<CvecOps>(o, g, summary, digest, err);
}

struct HwBenchBind : GpuCommonOps {
    using Event = archi::gpu::Event;
    using OnDevice = archi::core::OnDevice;
    ARCHI_FWD_EACH(, archi::platform::DirectFile, alloc_aligned, free_aligned)
    ARCHI_FWD(gpu_event_elapsed_ms, archi::gpu::event_elapsed_ms)
    ARCHI_FWD(pin_thread, archi::kernels::cpu::pin_current_thread)
    ARCHI_FWD(physical_cores, archi::kernels::cpu::physical_cores)
    ARCHI_FWD(total_physical_memory, archi::platform::total_physical_memory)
    ARCHI_FWD(gpu_count, archi::core::Runtime::count)
    ARCHI_FWD(current_device, archi::core::current_device)
    ARCHI_FWD(set_device, archi::core::set_current_device)
    ARCHI_FWD_EACH(gpu_, archi::gpu, host_register, host_unregister, peer_access)
};
cbd::HwBenchOps make_hw_bench_ops() { return ge::make_hw_bench_ops<HwBenchBind>(); }
double probe_pcie_h2d_gbps(std::string* bursts_out = nullptr) { return cbd::probe_pcie_h2d_gbps(make_hw_bench_ops(), bursts_out); }
double probe_copy_latency_ms(size_t bytes = 64 << 10) { return cbd::probe_copy_latency_ms(make_hw_bench_ops(), bytes); }
int hw_bench(const std::string& ple_gguf, const std::string& pack) { return cbd::run_hw_bench(make_hw_bench_ops(), ple_gguf, pack); }
template <class F> double bench_us(void* stream, F&& run) { return cbd::bench_us(make_hw_bench_ops(), stream, std::forward<F>(run)); }

struct DeviceCurApi { ARCHI_FWD(current_device, archi::core::current_device) };
using HelperOps = g19::HelperOpsT<LayoutSrc, DeviceCurApi, archi::kernels::cpu::H>;
void attach_prompt_helper(archi::prefill::Prefill& sp, archi::core::RemoteExperts& helper, const char* who) {
    gh::attach_prompt_helper<HelperOps>(sp, helper, who, ge::link_readings());
}

struct KbOps {
    using Gemm = archi::prefill::Gemm;
    using MmqContext = archi::prefill::mmq::Context;
    using MmqProduct = archi::prefill::mmq::Product;
    ARCHI_FWD(hidden, cbd::bench_hidden)
    ARCHI_FWD(expert_type, cbd::bench_expert_type)
    ARCHI_FWD_EACH(, archi::gpu, stream_create, stream_destroy, alloc_device, memset, copy, free)
    ARCHI_FWD_EACH(mmq_, archi::prefill::mmq, built, supported)
    ARCHI_FWD_EACH(, archi::prefill::mmq, matrix_bytes, q8_bytes, quantize)
    template <class F> static double bench_us(void* stream, F&& run) { return ::bench_us(stream, std::forward<F>(run)); }
};
int kernel_bench(const std::string& pack) { return gh::kernel_bench<KbOps>(pack); }

struct PcieApi {
    ARCHI_FWD(measure, measure_pcie_split)
    ARCHI_FWD(split_m, archi::core::pcie_split_m)
    ARCHI_FWD(prior_tokens, archi::spec::DraftPolicy::prior_tokens)
};
using PcieOps = g19::PcieOpsT<archi::core::ExpertDispatch, archi::core::PcieSplitTimes, PcieApi>;
void setup_pcie_split(archi::core::ExpertDispatch& d, int64_t n_layers, const Options& o, bool pcie_given,
                      bool layer_split, bool overlap, archi::core::PcieSplitTimes& t) {
    gh::setup_pcie_split<PcieOps>(d, n_layers, o, pcie_given, layer_split, overlap, t);
}
bool pcie_move_if_pays(archi::core::ExpertDispatch& d, bool overlap, const archi::prefill::PrefillStats& ps,
                       const std::vector<int32_t>& host_res, int spec) {
    return gh::pcie_move_if_pays<PcieOps>(d, overlap, ps, host_res, spec);
}

int64_t auto_adapt_period(const archi::core::Verifier& v, int64_t period, bool from_files, const char* who) {
    return archi_own::adapt_tier_b70::auto_adapt_period(v.ms_wait, v.ms_pool, v.ms_host, v.ms_commit, period, from_files, who);
}

struct ShareApi {
    ARCHI_FWD_EACH(, archi::prefill::share_rules, default_share_has_work, default_share_memory_verdict)
    ARCHI_FWD(available_host_bytes, archi::core::available_host_bytes)
    static auto layer_blob_bytes(int64_t l) { return archi::kernels::cpu::expert_layout().blob_bytes(l); }
};
using ShareOps = g19::ShareOpsT<ShareApi, archi::prefill::share_rules::ShareMemory>;
bool cpu_share_default_ok(const archi::core::ModelGeometry& g, const archi::core::ExpertCache& xcache,
                          const archi::core::FileExpertSource* src) {
    return gh::cpu_share_default_ok<ShareOps>(g, xcache, src);
}

struct EndApi {
    ARCHI_FWD(failure_report, archi::gpu::failure_report)
    ARCHI_FWD(release_gpu_waits, archi::core::release_gpu_waits)
};
struct StopApi { ARCHI_FWD(finish_all, archi::core::Runtime::finish_all) };
using EndOps = g19::EndOpsT<ProgressSrc, EndApi>;
using StopOps = g19::StopOpsT<StopApi>;

}

[[noreturn]] void report_and_end() { gh::report_and_end<EndOps>(); }
void fatal_signal(int sig) { wd::handle_fatal_signal(sig, archi::core::progress().where.load(std::memory_order_relaxed)); }
void install_fatal_signals() { wd::install_fatal_signal_handler(fatal_signal); }
void route_stop_signals() { gh::route_stop_signals<StopOps>(); }

struct GenDriverOps : GpuCommonOps {
    using ConvDiskMatch = archi::core::ConversationDisk::Match; using ConvStateSizes = archi::core::ConversationStateSizes;
    using ConvView = archi::core::ConversationView; using DraftPickT = archi::spec::DraftPolicy::Pick;
    using DraftPolicyT = archi::spec::DraftPolicy; using ExpertCacheT = archi::core::ExpertCache;
    using ExpertDispatchT = archi::core::ExpertDispatch; using FileIoCounters = archi::core::FileExpertSource::IoCounters;
    using GpuEventT = archi::gpu::Event; using GpuStreamT = archi::gpu::Stream;
    using KvStreamCountersT = archi::kernels::KvStreamCounters; using MtpMore = archi::core::MtpDrafter::More;
    using OnDeviceT = archi::core::OnDevice; using PcieSplitTimesT = archi::core::PcieSplitTimes;
    using PrefillStatsT = archi::prefill::PrefillStats; using PrefillT = archi::prefill::Prefill;
    using ProgressT = archi::core::Progress; using PromptLookupSourceT = archi::spec::PromptLookupSource;
    using QsaShapesT = archi::kernels::QsaShapes; using QsaStateT = archi::core::QsaState;
    using SamplerParamsT = archi::kernels::SamplerParams; using SavedConvT = archi::core::SavedConversation;
    using SessionErrorT = archi::core::SessionError; using SessionFileIdentityT = archi::core::SessionFileIdentity;
    using SessionGraphsT = archi::core::SessionGraphs; using SessionKvSourceT = archi::core::SessionKvSource;
    using SessionReadLimitsT = archi::core::SessionReadLimits; using SessionSaveLiveT = archi::core::SessionSaveLive;
    using SessionStatusT = archi::core::SessionStatus; using SessionWriteOptionsT = archi::core::SessionWriteOptions;
    using SuffixDrafterT = archi::spec::SuffixDrafter; using VerifierT = archi::core::Verifier;
    using VerifyHitsT = archi::core::VerifyHits; using ImgKey = ::ImgKey; using ConvCheckpoint = ::ConvCheckpoint;
    using SwapHome = ::SwapHome; using GpuStage = ::GpuStage; using MemSample = ::MemSample;
    using ArenaExpertSourceT = archi::core::ArenaExpertSource; using ConversationCacheT = archi::core::ConversationCache;
    using ConversationCheckpointT = archi::core::ConversationCheckpoint; using ConversationDiskT = archi::core::ConversationDisk;
    using ConversationDiskOptionsT = archi::core::ConversationDiskOptions; using ConversationKvT = archi::core::ConversationKv;
    using ConversationStageT = archi::core::ConversationStage; using ExpertSourceT = archi::core::ExpertSource;
    using FileExpertSourceT = archi::core::FileExpertSource; using HostMemoryReadingT = archi::core::HostMemoryReading;
    using PoolMultiFnT = archi::core::PoolMultiFn; using RemoteExpertsT = archi::core::RemoteExperts;
    using RemotePrefillSourceT = archi::core::RemotePrefillSource; using SessionConfigT = archi::core::SessionConfig;
    using SessionInputsT = archi::core::SessionInputs; using SessionModelFileT = archi::core::SessionModelFile;
    using SessionStateT = archi::core::SessionState; using DraftKvPlanT = archi::program::draft_kv::Plan;
    using WindowSetT = archi::spec::WindowSet; using OptionsT = ::Options; using DriveT = ::Drive; using SplitDriveT = ::SplitDrive;

    static constexpr auto kConvRestored = archi::core::ConversationRestore::restored;
    static constexpr auto kDraftMaxT = archi::spec::DraftPolicy::kMaxT;
    static constexpr auto kNotResident = archi::core::kNotResident;
    static constexpr auto kSessErrInvalid = archi::core::SessionError::invalid;
    static constexpr auto kSessErrIo = archi::core::SessionError::io;
    static constexpr auto kSessErrMemory = archi::core::SessionError::memory;
    static constexpr auto kSpecNotStarted = archi::spec::kSpecNotStarted;
    static constexpr auto kStepCount = archi::kernels::kStepCount;
    static constexpr auto kVerifyMaxT = archi::kernels::kVerifyMaxT;
    static constexpr auto* call_drive_pool_multi = &drive_pool_multi;
    static constexpr auto* call_drive_pool_split = &drive_pool_split;
    static constexpr auto* call_pl_diag_print = &pl_diag_print;

    static std::optional<uint64_t> available_host_bytes() { return archi::core::available_host_bytes(); }
    static auto& wt_mtp_caps() { return archi::core::wintrace::g_mtp_caps; }
    static auto& wt_ver_caps() { return archi::core::wintrace::g_ver_caps; }
    static auto& get_archi_skipped_rounds() { return g_archi_skipped_rounds; }
    static auto& get_pl_diag() { return g_pl_diag; }
    static auto& get_req_vram_free_mib() { return g_req_vram_free_mib; }
    static decltype(archi_own::conv_ckpt_b70::ConvCkptConfig::rules) conv_ckpt_rules() {
        return {&archi::program::conv_cache::spread_victim, &archi::program::conv_cache::eviction_victim};
    }

    ARCHI_FWD_EACH(aux_cpus_, archi::aux_cpus, enabled, pin_current_thread, set_enabled)
    ARCHI_FWD_EACH(, archi::core, conversation_kv_verify, conversation_memory_admit, conversation_session_read_limits, conversation_session_sizes, conversation_snapshot_restore, conversation_snapshot_restore_prefix)
    ARCHI_FWD_EACH(, archi::core, conversation_snapshot_sources, conversation_snapshot_validate, conversation_split_restore, diag_pipeline_fn, doorbell_free, doorbell_reset)
    ARCHI_FWD_EACH(, archi::core, ple_finish_token, ple_issue_token, progress, progress_allow, progress_at, progress_beat, release_gpu_waits, sample_host_memory)
    ARCHI_FWD_EACH(, archi::core, session_error_name, session_file_read, session_file_write, session_graphs_free, session_loop, session_phase_limit_s)
    ARCHI_FWD_EACH(, archi::core, session_release, session_run_token, session_save_checkpoints, session_save_reclaim, session_token, session_zero, stage_timing_report)
    ARCHI_FWD_EACH(, archi::core, compiler_workaround, conversation_checkpoint_restore, conversation_checkpoint_save, conversation_checkpoint_stage, conversation_checkpoint_unstage, conversation_file_identity)
    ARCHI_FWD_EACH(, archi::core, conversation_kv_restore, conversation_kv_save, conversation_snapshot_bytes, conversation_snapshot_capture_bytes, conversation_snapshot_save, conversation_split_bytes)
    ARCHI_FWD_EACH(, archi::core, conversation_split_save, conversation_split_validate, device_info, native_embed, progress_now_ms, rank_learned_profile)
    ARCHI_FWD_EACH(, archi::core, register_stall_hook, run_stall_hook, session_config_fingerprint, session_model_fingerprint, session_model_inputs, set_tail_skip_rank)
    ARCHI_FWD_EACH(, archi::core, tail_skip_rank, write_expert_profile, parse_logit_bias)
    ARCHI_FWD_EACH(gpu_, archi::gpu, device_pointer, event_query, stream_wait_event, kernels_read_host, kernels_read_registered, pin_reserve_release)
    ARCHI_FWD_EACH(, archi::kernels, cvec, cvec_set_enabled, cvec_set_scale, cvec_set_scale2, cvec_bind_scale_ptr, cvec_bind_scale2_ptr, kv_q4_bytes_per_head, kv_stream_counters, penalty_rows, qsa_real_shapes, sample_tokens)
    ARCHI_FWD_EACH(kernels_, archi::kernels, loop_runtime_active, loop_runtime_config)   // Wave 5b: INFO reports the loop mode
    ARCHI_FWD(cpu_share_setting, archi::prefill::cpu_share_setting)
    ARCHI_FWD(expert_layout, archi::kernels::cpu::expert_layout)
    ARCHI_FWD(logits_selected, archi::program::logits_selection::selected)
    ARCHI_FWD(message_checkpoint_boundary, archi::program::message_checkpoint_boundary)
    ARCHI_FWD(mtp_top2_env, archi::core::MtpDrafter::top2_env)
    ARCHI_FWD(name_this_thread, archi::platform::name_this_thread)
    ARCHI_FWD(prefill_group_cap, archi::prefill::Prefill::group_cap)
    ARCHI_FWD(propose_from_sources, archi::spec::propose_from_sources)
    ARCHI_FWD(runtime_finish_all, archi::core::Runtime::finish_all)
    ARCHI_FWD(gguf_split_paths, archi::gguf_split_paths)
    ARCHI_FWD_EACH(wt_, archi::core::wintrace, free_mib, limit, on)
    ARCHI_FWD_EACH(conv_cache_, archi::program::conv_cache, eviction_victim, spread_victim)
    ARCHI_FWD_EACH(draft_kv_, archi::program::draft_kv, plan, split_env_on)
    ARCHI_FWD(call_parse_i64_list, archi_own::cli::parse_i64_list)
    ARCHI_FWD(call_mem_sample, wd::sample_process_memory)
    ARCHI_FWD_EACH(call_, ge, refill_blocking, pipe_dbg_env, chain_tail, fnv1a, seed_usage_from_prompt)
    ARCHI_FWD_EACH(call_, archi_own::serve_loop_b70, adapt_nowait, adapt_lag, adapt_device_table_lags)
    ARCHI_FWD(call_ram_note, ram_note) ARCHI_FWD(call_stage_text, stage_text) ARCHI_FWD(call_vram_free_note, vram_free_note)
    ARCHI_FWD(call_helper_holds, helper_holds) ARCHI_FWD(call_resident_stage_swaps, resident_stage_swaps) ARCHI_FWD(call_blob_to_copy, blob_to_copy)
    ARCHI_FWD(call_extra_sources_reset, extra_sources_reset) ARCHI_FWD(call_extra_sources_append, extra_sources_append)
    ARCHI_FWD(call_stall_report, stall_report) ARCHI_FWD(call_adapt_cuts_windows, adapt_cuts_windows) ARCHI_FWD(call_mem_mark, mem_mark)
    ARCHI_FWD(call_conv_state_sizes, conv_state_sizes) ARCHI_FWD(call_checkpoint_restore, checkpoint_restore) ARCHI_FWD(call_attach_prompt_helper, attach_prompt_helper)
    ARCHI_FWD(call_setup_pcie_split, setup_pcie_split) ARCHI_FWD(call_pcie_move_if_pays, pcie_move_if_pays) ARCHI_FWD(call_auto_adapt_period, auto_adapt_period)
    ARCHI_FWD(call_cpu_share_default_ok, cpu_share_default_ok) ARCHI_FWD(call_checkpoint_save, checkpoint_save) ARCHI_FWD(call_route_stop_signals, route_stop_signals)
};

struct InitTailCommonOps : GpuCommonOps {
    using core_Doorbell = archi::core::Doorbell; using core_ExpertCache = archi::core::ExpertCache;
    using core_ExpertSource = archi::core::ExpertSource; using core_ModelGeometry = archi::core::ModelGeometry;
    using core_OnDevice = archi::core::OnDevice; using core_SessionGraphs = archi::core::SessionGraphs;
    using core_SessionState = archi::core::SessionState; using core_detail_HostMemory = archi::core::detail::HostMemory;
    using Clock = ::Clock; using DumpFile = ::DumpFile;
    static constexpr auto core_kNotResident = archi::core::kNotResident;
    ARCHI_FWD(core_detail_host_available_memory, archi::core::detail::host_available_memory)
    ARCHI_FWD(core_device_info, archi::core::device_info)
    ARCHI_FWD(core_session_zero, archi::core::session_zero)
    ARCHI_FWD(kernels_cpu_expert_layout, archi::kernels::cpu::expert_layout)
    ARCHI_FWD(mem_mark, ::mem_mark)
};

struct InitOps : InitTailCommonOps {
    using GgufFile = archi::GgufFile; using GgufModel = archi::GgufModel; using MetaValue = archi::MetaValue;
    using ModelSpec = archi::ModelSpec; using TensorInfo = archi::TensorInfo; using aux_cpus_Config = archi::aux_cpus::Config;
    using core_ArenaExpertSource = archi::core::ArenaExpertSource; using core_DeviceInfo = archi::core::DeviceInfo;
    using core_FileExpertSource = archi::core::FileExpertSource; using core_HitFn = archi::core::HitFn;
    using core_MtpDrafter = archi::core::MtpDrafter; using core_NativeDense = archi::core::NativeDense;
    using core_NativeEmbed = archi::core::NativeEmbed; using core_NativeHead = archi::core::NativeHead;
    using core_PoolFn = archi::core::PoolFn; using core_QsaState = archi::core::QsaState;
    using core_RemoteExperts = archi::core::RemoteExperts; using core_RouterLookahead = archi::core::RouterLookahead;
    using core_Runtime = archi::core::Runtime; using core_Verifier = archi::core::Verifier;
    using core_WeightKind = archi::core::WeightKind; using core_WeightRef = archi::core::WeightRef;
    using core_WeightTable = archi::core::WeightTable; using gpu_Event = archi::gpu::Event; using gpu_Stream = archi::gpu::Stream;
    using kernels_PleIo = archi::kernels::PleIo; using kernels_PleIoOptions = archi::kernels::PleIoOptions;
    using kernels_PleTable = archi::kernels::PleTable; using kernels_RopeScaling = archi::kernels::RopeScaling;
    using kernels_RopeScalingType = archi::kernels::RopeScalingType; using kernels_cpu_ExpertPool = archi::kernels::cpu::ExpertPool;
    using prefill_Gemm = archi::prefill::Gemm; using prefill_Prefill = archi::prefill::Prefill;
    using program_batch_groups_Input = archi::program::batch_groups::Input;
    using program_batch_groups_Serial = archi::program::batch_groups::Serial;
    using Drive = ::Drive; using GpuStage = ::GpuStage; using Options = ::Options; using SplitDrive = ::SplitDrive;

    static constexpr auto kernels_NG_N_EMBD = archi::kernels::NG_N_EMBD;
    static constexpr auto kernels_cpu_FF = archi::kernels::cpu::FF;
    static constexpr auto kernels_kNativeQ8Rows = archi::kernels::kNativeQ8Rows;
    static constexpr auto kernels_kVerifyMaxT = archi::kernels::kVerifyMaxT;
    static constexpr auto core_expert_hit_run = &archi::core::expert_hit_run;
    static constexpr auto drive_pool = &::drive_pool;
    static constexpr auto report_and_end = &::report_and_end;
    static void usage() { archi_own::cli::print_usage(stderr); }

    ARCHI_FWD_EACH(aux_cpus_, archi::aux_cpus, configure, parse_spec, set_topology)
    ARCHI_FWD_EACH(core_, archi::core, arena_copy_devices, conversation_checkpoint_staged_bytes, conversation_disk_can_compress, current_device)
    ARCHI_FWD(core_detail_resident_pin_fits, archi::core::detail::resident_pin_fits)
    ARCHI_FWD_EACH(core_, archi::core, doorbell_init, geometry_from_spec, layer_set_fast_attn, layer_set_fast_select, layer_set_fused_gdn)
    ARCHI_FWD_EACH(core_, archi::core, layer_set_fused_gr, layer_set_native_bf16, layer_set_native_flash_attn_short, layer_set_publish_kernel, layer_set_shared_early, memory_source_name)
    ARCHI_FWD_EACH(core_, archi::core, ple_run_scratch_bytes, progress_at, qsa_kv_host_bytes, qsa_set_kv_elastic, qsa_set_kv_hybrid, qsa_set_kv_int8)
    ARCHI_FWD_EACH(core_, archi::core, qsa_set_kv_int8_rotate, qsa_set_kv_q4, qsa_set_kv_resident, read_expert_profile, sample_host_memory, session_bytes)
    ARCHI_FWD_EACH(core_, archi::core, session_capture, session_init, set_coupled_draft, set_memory_limit_bytes, set_native_embed, stage_timing_enable)
    ARCHI_FWD_EACH(core_, archi::core, stage_timing_name, vmm_available, vmm_large_pages)
    ARCHI_FWD_EACH(, archi, ggml_type_name, gguf_split_paths, read_model_spec, tensor_payload_bytes)
    ARCHI_FWD_EACH(gpu_, archi::gpu, copy_async_after, stream_create_copy, pin_reserve_release_soft, pin_reserve_take, vmem_supported)
    ARCHI_FWD_EACH(kernels_cpu_, archi::kernels::cpu, cpu_avx512_ok, cpu_features, cpu_require_expert_support, expert_layout_load, expert_set_oracle_q8_0, native_mixed_gu)
    ARCHI_FWD_EACH(kernels_cpu_, archi::kernels::cpu, parse_pool_cores, physical_cores, set_pool_cores)
    ARCHI_FWD_EACH(kernels_, archi::kernels, cvec_replicate, gr_set_fp32_activations, gr_set_native_mmvf, moe_hit_grouped_scratch_bytes, mrope_table_set, native_expert_supported)
    ARCHI_FWD_EACH(kernels_, archi::kernels, native_gdn_set_enabled, native_moe_combine_set_enabled, native_qsa_indexer_set_enabled, native_qsa_set_enabled, native_rope_set_enabled, native_router_set_enabled)
    ARCHI_FWD_EACH(kernels_, archi::kernels, ple_artifact_consts, ple_set_native_bf16, ple_set_native_postops, rope_scaling_invalid, rope_scaling_set, shared_expert_set_native_bf16)
    ARCHI_FWD_EACH(kernels_, archi::kernels, loop_runtime_init, loop_runtime_active, loop_runtime_config, loop_runtime_weights)   // Wave 5b: the Adaptive Looped Core registry
    ARCHI_FWD_EACH(platform_, archi::platform, make_free_ram, under_wsl)
    ARCHI_FWD_EACH(prefill_, archi::prefill, experts_path, set_cpu_share)
    ARCHI_FWD_EACH(program_batch_groups_, archi::program::batch_groups, resolve, serial_what)
    ARCHI_FWD(program_split_rules_link_miss_scale, archi::program::split_rules::link_miss_scale)
    ARCHI_FWD(blob_to_copy, ::blob_to_copy) ARCHI_FWD(hw_bench, ::hw_bench) ARCHI_FWD(install_fatal_signals, ::install_fatal_signals)
    ARCHI_FWD(kernel_bench, ::kernel_bench) ARCHI_FWD(link_readings, ge::link_readings) ARCHI_FWD(load_control_vectors, ::load_control_vectors)
    ARCHI_FWD(pcie_frac_for_gbps, cbd::pcie_frac_for_gbps) ARCHI_FWD(ple_direct_rows_per_s, gh::ple_direct_rows_per_s)
    ARCHI_FWD(probe_copy_latency_ms, ::probe_copy_latency_ms) ARCHI_FWD(probe_pcie_h2d_gbps, ::probe_pcie_h2d_gbps)
    ARCHI_FWD(route_stop_signals, ::route_stop_signals) ARCHI_FWD(vram_free_note, ::vram_free_note)
};

struct TailOps : InitTailCommonOps {
    using core_FileExpertSource_Pin = archi::core::FileExpertSource::Pin;
    using core_SessionLoopScratch = archi::core::SessionLoopScratch;
    using core_TokenGraph = archi::core::TokenGraph;
    using core_TokenHits = archi::core::TokenHits;
    using core_VmmChunk = archi::core::VmmChunk;
    using kernels_SamplerParams = archi::kernels::SamplerParams;
    static constexpr auto core_FileExpertSource_kResidentWhatFits = archi::core::FileExpertSource::kResidentWhatFits;

    ARCHI_FWD_EACH(core_, archi::core, doorbell_reset, embed_row, is_qsa_layer, lm_head, lm_head_mix, qsa_kv_elastic)
    ARCHI_FWD_EACH(core_, archi::core, qsa_kv_elastic_cells, qsa_kv_elastic_full_bytes, qsa_kv_elastic_grow, qsa_kv_elastic_mapped_bytes, qsa_kv_elastic_need, qsa_kv_elastic_shrink)
    ARCHI_FWD_EACH(core_, archi::core, session_capture_token, session_replay, session_replay_full, session_replay_stage_prefixes, session_replay_stage_sweep, session_replay_stages)
    ARCHI_FWD_EACH(core_, archi::core, session_replay_stages_per_layer, token_graph_free, vmm_chunk_free, vmm_granularity)
    ARCHI_FWD_EACH(prefill_Prefill_, archi::prefill::Prefill, bytes_needed, pinned_share, set_expert_group, set_group_cap, set_pinned_share, set_ring_override)
    ARCHI_FWD(program_logits_selection_row_count, archi::program::logits_selection::row_count)
};

#undef ARCHI_FWD

int main(int argc, char** argv) {
    struct InitBind { int argc; char** argv; } init_bind{argc, argv};
    return archi_own::startup_init_driver_b70::run_startup_init<InitOps>(init_bind, [&](auto&& tail_vars_) -> int {
        return archi_own::generate_tail_driver_b70::run_generate_tail<TailOps, GenDriverOps>(tail_vars_);
    });
}
