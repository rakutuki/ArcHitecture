// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Q4 derivative of own/runtime/mtp_exec_driver_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/mtp_exec_driver_b70.hpp - ArcHitecture Phase 12 (A1): the host core of the MTP drafter
// (src/core/mtp.cpp) as MIT code.  Header only, C++20, no strata/ and no sycl/ include.  Everything that touches the GPU
// (streams, graphs, events, kernels), the engine's tensors or its session arrives through an `Ops` type the engine file
// defines: static forwarders over strata::gpu / strata::kernels / strata::core, and the engine's types as nested aliases.
// The drafter's state is passed in as `Self`, a struct of references to the engine object's members (src/core/mtp.cpp
// builds it over `*this`), so the functions here are the engine's member functions, one for one, as free templates:
//
//   1. env switches, the stage profile, mapped staging, the two parallel-load helpers (own/memory loader ops)
//   2. load: the files, the VRAM, the K/V state, the buffers (the 2-pass arena carve), the streams
//   3. bind / bind_bytes / setup_coupled / record_top2: the main model's head, the draft head subset, coupled sampling
//   4. record_forward: the draft layer's kernel sequence for T rows, stage by stage
//   5. the graph captures (prefill, round, step), kv_restore, idle, prepare_prefill, prefill
//   6. draft, draft_first and the pipelined chain (prepare_chain, chain_launch, chain_poll, chain_outputs_ready)
//
// Behaviour is the engine file's, line for line: allocation order, VRAM layout, kernel launch order, graph capture order,
// event / stream synchronization, stderr text and the STRATA_* switches are unchanged.
#pragma once

#include "mtp_driver_b70.hpp"
#include "../../runtime/env_b70.hpp"
#include "../../runtime/mtp_planner_b70.hpp"
#include "../memory/native_dense_loader_q4.hpp"
#include "../memory/native_weights_driver_q4.hpp"
#include "../weights/mtp_gguf_q4.hpp"        // Wave 4a: the body GGUF's own blk.40 (Q5_K) as the draft layer
#include "mtp_adaptive_q4.hpp"               // Wave 4a: --mtp source resolution (is_gguf_path), D-2 adaptive chain
#include "q4_draft_vocab_util.hpp"           // Wave 6 Stage S1: --draft-vocab path resolution + host O(N) validation
#include "state_slot_key_q4.hpp"             // Wave 4a: (layer, pass_slot) key, for the later looped pass

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <iterator>
#include <utility>
#include <string>
#include <vector>

namespace archi_own::mtp_exec_b70 {

namespace md = archi_own::mtp_driver_b70;   // the host orchestration of the draft chain and the prefill groups
namespace dl = archi_own::dense_loader_b70;
namespace mp = archi_own::mtp_planner_b70;
namespace nw = archi_own::native_weights_b70;
namespace mg = archi_own::mtp_gguf_q4;
namespace ma = archi_own::mtp_adaptive_q4;
namespace ss4 = archi_own::state_slot_q4;

inline constexpr float EPS = 1e-6f;
inline constexpr int GGML_Q8_0 = 8;
inline constexpr int GGML_Q5_K = 13;

// Wave 4a, looped-pass readiness: the draft layer's recurrent / K/V state is addressed by a (layer, pass_slot) key.  The draft
// layer is one attention layer (blk.<n_layers>), run once per call, so pass_slot is always kPassSlot = 0 and there is exactly
// one slot: no extra VRAM, no change of any offset (a later looped pass would give it n_pass_slots > 1).
inline constexpr int32_t kPassSlot = 0;
constexpr ss4::StateSlotKey mtp_state_key(int32_t n_layers) { return ss4::StateSlotKey{n_layers, kPassSlot}; }
static_assert(mtp_state_key(40).pass_slot == 0 && mtp_state_key(40) == ss4::StateSlotKey{40, 0});
using Clock = md::Clock;
using Bump = md::Bump;
inline constexpr int kDpN = md::kDpN;
inline double ms_since(Clock::time_point t) { return md::ms_since(t); }

/// Everything the drafter owns, by reference: the engine builds one per call over its members (an X-macro in
/// src/core/mtp.cpp, designated by field name), so the driver functions below are free functions with no access to
/// the engine class.  `Tensors` is the engine's dense tensor table (name, kind, rows, cols, off, bytes, q8_rows).
template <class Ops, class Tensors>
struct Self {
    double& ms_draft;
    double& ms_prefill;
    int64_t& rounds;
    int& device;
    const typename Ops::ModelGeometry*& g;
    typename Ops::SessionState*& ss;
    const typename Ops::WeightTable*& wt;
    const typename Ops::NativeHead*& head;
    const float*& window_R;
    int& max_t;
    int& max_drafts;
    bool& hnorm_stream;
    std::vector<int32_t>& top2;
    std::vector<int32_t>& dvocab_host;
    std::vector<float>& lg_host;
    int64_t& n_vocab;
    uint64_t& vram;
    typename Ops::Stream& cs;
    typename Ops::Stream& side;
    typename Ops::Graph* (&prefill_exec)[9];
    typename Ops::Graph* (&prefill_dev_exec)[9];
    typename Ops::Graph* (&step_exec)[9];
    typename Ops::Graph* (&round_exec)[9];
    typename Ops::Graph* (&round_exec_c)[9];
    typename Ops::Graph* (&step_exec_c)[9];
    typename Ops::Graph* (&round_exec_b)[9];
    typename Ops::Graph* (&step_exec_b)[9];
    const float*& bias_dev;
    const float*& bias_dev_captured;
    const float*& h_bias_scale;
    const float*& m_bias_scale;
    bool& bias_rec;
    bool& coupled_ok;
    bool& coupled_active;
    bool& coupled_rec;
    int& coupled_j;
    typename Ops::SamplerParams*& h_cparams;
    typename Ops::SamplerParams*& m_cparams;
    typename Ops::SamplerParams*& cparams;
    int32_t*& h_chist;
    int32_t*& m_chist;
    int32_t*& cring;
    int32_t*& dinv;
    void*& cscratch;
    bool& force_on;
    bool& chain_live;
    const float*& src_R;
    int32_t*& h_force;
    int32_t*& m_force;
    typename Ops::Event*& ev_chain;
    typename Ops::Event* (&ev_step)[8];
    int& steps_seen;
    int& chain_n;
    int& chain_early;
    int32_t (&chain_tok)[8];
    float (&chain_prob)[8];
    int32_t*& pf_dev;
    int64_t& pf_cap;
    int32_t*& pf_host;
    int64_t& pf_host_cap;
    typename Ops::Event*& pf_ev;
    Tensors& tensors;
    uint8_t*& dense;
    bool& owns_weights;
    void*& staging_slab;
    size_t& staging_slab_bytes;
    const uint64_t*& staging_events;
    size_t& staging_event_count;
    bool& owns_draft_head;
    uint8_t*& experts;
    void*& state_arena;
    typename Ops::QsaState& st;
    void*& arena;
    int32_t*& h_tok;
    int32_t*& m_tok;
    int32_t*& h_step;
    int32_t*& m_step;
    int32_t*& h_pos;
    int32_t*& m_pos;
    int32_t*& h_row;
    int32_t*& m_row;
    int32_t*& h_out;
    int32_t*& m_out;
    float*& h_prob;
    float*& m_prob;
    uint8_t*& dhead;
    int32_t*& dvocab;
    int64_t& n_dvocab;
    std::string& rt_dir;
    int64_t& window;
    int64_t& prompt_len;
    float*& probs;
    int32_t*& tok;
    int32_t*& step;
    int32_t*& pos;
    int32_t*& row;
    int32_t*& ident;
    float*& Rin;
    float*& R;
    float*& emb;
    float*& en;
    float*& e2;
    float*& hn;
    float*& h2;
    float*& mixed;
    float*& inj;
    float*& inj2;
    float*& lo;
    float*& rs;
    float*& bo;
    float*& xn;
    uint8_t*& xq;
    float*& qfull;
    float*& qcur;
    float*& kcur;
    float*& vcur;
    float*& attn;
    float*& attn32;
    float*& attn_scratch;
    float*& logits;
    float*& w;
    float*& shared;
    float*& parts;
    float*& y;
    float*& sample;
    typename Ops::GrWorkspace& own_gr;
    int32_t*& ids;
    int32_t*& hit_slot;
    int32_t*& hit_dst;
    int32_t*& hit_count;
    int32_t*& out_ids;
    uint8_t*& hit_xq;
    unsigned long long*& grp_ptr;
    int32_t*& grp_start;
    int32_t*& grp_counts;
    float*& hit_xs;
    void*& hit_scratch;
    float*& sh_scratch;
    uint16_t*& x_bf16;
    float*& head_logits;
    float*& dummy_inj;
    int64_t& cap;
    int64_t& attn_scratch_floats;
    // Wave 4a (Package B): embedded blk.40 + MTP x Language Guard
    bool& embedded_gguf;
    bool& native_experts;
    typename Ops::NativeExpertLayout& native_layout;
    uint8_t*& nat_xq;
    void*& nat_scratch;
    const uint32_t*& ctx_mask_dev;
    const uint32_t*& ctx_mask_captured;
    const float*& h_ctx_scale;
    const float*& m_ctx_scale;
    const uint32_t*& ends_ja_mask_dev;
    const uint32_t*& ends_ja_captured;
    bool& ctx_row_is_step0;
};

/// What a slot drafter borrows from the main one (--batch-mtp): plain values, the main drafter being const.
template <class Ops, class Tensors>
struct Shared {
    int device;
    const typename Ops::ModelGeometry* g;
    uint8_t* dense;
    uint8_t* experts;
    const Tensors* tensors;
    const std::string* rt_dir;
    const typename Ops::NativeHead* head;
    int64_t n_vocab;
    uint8_t* dhead;
    int32_t* dvocab;
    const std::vector<int32_t>* dvocab_host;
    int64_t n_dvocab;
    bool embedded_gguf = false;
    bool native_experts = false;
    typename Ops::NativeExpertLayout native_layout{};
};

// ---- 1. env switches, the stage profile, mapped staging, the parallel-load helpers ----

// ARCHI_MTP_CATCHUP_ALL=1 catches the drafter's K/V up for the whole verified window, rejected rows included
// The shared expert's side branch (upstream 4a5713fb).  Phase 14 D1 (ARCHI_M14_MTP_OPT, default on): the fork/join costs
// ~20 us a call on B70, so the default is the one queue (the same kernels in the same order: bit-exact); an explicit
// ARCHI_MTP_SHARED_BRANCH still decides.
inline bool mtp_shared_branch_on() {
    static const bool on = archi::env::get("ARCHI_MTP_SHARED_BRANCH") != nullptr
                               ? md::env_not_zero("ARCHI_MTP_SHARED_BRANCH")
                               : !md::m14_mtp_opt();
    return on;
}
inline bool mtp_catchup_all() { static const bool on = md::env_nonzero("ARCHI_MTP_CATCHUP_ALL"); return on; }
// P3-1 (ArcH): ARCHI_DRAFT_STEP_TIMING=1 splits the draft call's host time (default off)
inline bool draft_step_timing_env() { static const bool on = md::env_set_not_zero("ARCHI_DRAFT_STEP_TIMING"); return on; }
// ARCHI_MTP_FULL_HEAD=1 (a diagnostic): draft over the whole vocabulary (the main head itself) instead of
// rt/draft_vocab.bin's subset - the reference head, to measure what the subset costs in acceptance
inline bool full_head_env() { static const bool on = md::env_first_is("ARCHI_MTP_FULL_HEAD", '1'); return on; }
inline bool top2_env() { static const bool on = md::env_first_is("ARCHI_MTP_TOP2", '1'); return on; }
inline md::DraftStepStats g_dss;

// P3-2 (ArcH): ARCHI_DRAFT_PROFILE=1 records device-clock stamps on the drafter's stream inside the round and step graphs
// (kDpN slots a graph: round at 0, step j at (1 + j) * kDpN); off, no graph changes.  Read back at the end of draft().
inline unsigned long long* g_dp_buf = nullptr;   // device stamps, 10 graphs
inline int g_dp_base = -1;                       // the graph being recorded (-1: none, no stamps)
inline md::DpSum g_dp[2];                        // [round, step]
template <class Ops>
bool draft_profile_env() {
    static const bool on = [] {
        if (archi::env::get("ARCHI_DRAFT_PROFILE") == nullptr) return false;
        if (!Ops::gpu_stamp_available()) {
            std::fprintf(stderr, "architec draft: ARCHI_DRAFT_PROFILE needs a device-scope clock; the stage profile is off\n");
            return false;
        }
        return true;
    }();
    return on;
}
// before begin_capture (no allocation inside a capture): the stamp buffer, once; the graph's base slot or -1
template <class Ops>
void dp_prepare(int base) {
    g_dp_base = -1;
    if (!draft_profile_env<Ops>()) return;
    if (g_dp_buf == nullptr) {
        if (!Ops::alloc_device((void**) &g_dp_buf, md::kDpGraphs * kDpN * 8)) { g_dp_buf = nullptr; return; }
        Ops::memset(g_dp_buf, 0, md::kDpGraphs * kDpN * 8);
    }
    g_dp_base = base;
}
template <class Ops>
void dp_stamp(int i, typename Ops::Stream cs) { if (g_dp_base >= 0) Ops::gpu_stamp(g_dp_buf, g_dp_base + i, cs); }

template <class Ops>
bool mapped(size_t bytes, void** h, void** d) {
    if (!Ops::alloc_host(h, bytes)) return false;
    std::memset(*h, 0, bytes);
    return Ops::device_pointer(d, *h);
}

template <class Ops>
md::State to_state(typename Ops::Status s) {
    return s == Ops::Status::Failed ? md::State::Failed : s == Ops::Status::Done ? md::State::Done : md::State::Pending;
}

#ifdef _WIN32
// M7-7: dense.bin (111 MiB) and experts.bin (675 MiB) in ONE parallel load (2 shard files, 2 jobs).  dense.bin's row
// rewrite (job 0's post-op, on the in-order compute queue) is queued right after its last chunk, overlapping experts.bin's
// host ReadFile while serializing safely on the GPU queue.  `post_dense` runs on the loading thread.  False (disabled, any
// error): the caller redoes both serially.
template <class Ops>
bool upload_both_parallel(const std::string& dense_path, void* dense_dev, uint64_t dense_bytes,
                          const std::string& experts_path, void* experts_dev, uint64_t experts_bytes,
                          const std::function<void()>& post_dense, void* borrowed_slab, size_t borrowed_slab_bytes,
                          const uint64_t* borrowed_events, size_t borrowed_event_count) {
    const char* on = archi::env::get("ARCHI_OWN_DENSE_LOADER");
    if (on != nullptr && *on != 0 && std::strtol(on, nullptr, 10) == 0) return false;
    if (dense_bytes == 0 || dense_dev == nullptr || experts_bytes == 0 || experts_dev == nullptr) return false;
    try {
        std::vector<dl::ShardFile> shards;
        shards.push_back({dense_path, nullptr, (size_t) dense_bytes});
        shards.push_back({experts_path, nullptr, (size_t) experts_bytes});
        std::vector<dl::DenseLoadJob> jobs;
        jobs.push_back({0, 0, 0, dense_bytes, dense_dev, 1});
        jobs.push_back({1, 1, 0, experts_bytes, experts_dev, 0});
        dl::DenseLoaderConfig cfg;
        cfg.unbuffered = false;   // cached ReadFile matches native_dense (fastest on both warm and cold B70 NVMe)
        cfg.num_workers = 16;
        cfg.ring_slots = 32;
        cfg.chunk_bytes = 4ull << 20;
        cfg.contiguous_slab = true;
        cfg.max_inflight = 12;   // M7-8: F + B + W = 12 + 2 + 16 = 30 <= S = 32: no worker stall; 32 x 4 MiB = 128 MiB <= 132 MiB pool
        cfg.sync_batch = 2;
        cfg.borrowed_slab = borrowed_slab;
        cfg.borrowed_slab_bytes = borrowed_slab_bytes;
        cfg.borrowed_events = borrowed_events;
        cfg.borrowed_event_count = borrowed_event_count;
        dl::apply_env(cfg);
        dl::DenseLoaderOps ops;
        nw::fill_loader_ops<typename Ops::LoaderGpu>(ops);
        ops.ctx = const_cast<std::function<void()>*>(&post_dense);
        ops.enqueue_post_op = [](void* ctx, uint32_t job_index) {
            if (job_index == 0) (*static_cast<std::function<void()>*>(ctx))();   // dense.bin: the row repack
            return true;
        };
        dl::DenseLoadStats stats;
        std::string why;
        if (dl::run_parallel_load(shards, jobs, cfg, ops, stats, &why) != dl::DenseLoadStatus::Ok) return false;
        // M7-8: run_parallel_load already drained the compute queue (ops.wait_queue = stream_sync(nullptr))
        if (!dl::skip_redundant_wait(stats)) Ops::compute_wait();
        return true;
    } catch (const std::exception&) {
        return false;
    }
}
#endif

// ArcHitecture M7-4 (A5c): a file into device memory through two pinned staging slots.  The fread of chunk i+1 runs while
// the DMA of chunk i is in flight (copy_async + an event per slot); a slot is read into again only after its previous
// copy's event.  The destructor (every exit path) syncs BOTH slots' events and the stream before the pinned memory is
// freed.  Without pinned memory (or events) it reads through a heap chunk and the synchronous copy, as the loader did.
template <class Ops>
class FileToDevice {
public:
    explicit FileToDevice(size_t slot_bytes) : impl_(slot_bytes, make_ops()) {}
    bool upload(FILE* f, uint8_t* dst, uint64_t bytes, bool& truncated) { return impl_.upload(f, dst, bytes, truncated); }
    bool drain() { return impl_.drain(); }
private:
    static mp::UploadOps make_ops() {
        using Event = typename Ops::Event;
        mp::UploadOps o;
        o.alloc_host = [](void*, void** out, size_t n) { return Ops::alloc_host(out, n); };
        o.free_host = [](void*, void* p) { Ops::free(p); };
        o.event_create = [](void*, void** out) {
            Event* e = nullptr;
            if (!Ops::event_create(&e)) return false;
            *out = e;
            return true;
        };
        o.event_destroy = [](void*, void* e) { Ops::event_destroy(static_cast<Event*>(e)); };
        o.event_record = [](void*, void* e) { return Ops::event_record(static_cast<Event*>(e), nullptr); };
        o.event_sync = [](void*, void* e) { return Ops::event_sync(static_cast<const Event*>(e)); };
        o.copy_async = [](void*, void* d, const void* s, size_t n) { return Ops::copy_async(d, s, n, nullptr); };
        o.copy_sync = [](void*, void* d, const void* s, size_t n) { return Ops::copy(d, s, n); };
        o.stream_sync = [](void*) { return Ops::stream_sync(nullptr); };
        return o;
    }
    mp::FileToDeviceB70 impl_;
};

template <class Ops>
bool read_file(const std::string& path, std::vector<uint8_t>& out) {
#if defined(_WIN32)
    return md::read_file(path, out);
#else
    return md::read_file(path, out, [](int fd, uint64_t n) { Ops::advise_willneed(fd, 0, n); });
#endif
}

// ---- the dense tensor accessors ----
template <class Tensors>
const float* tensor_f32(const Tensors& tensors, const uint8_t* dense, const char* name) {
    const auto* t = md::find_tensor(tensors, name, "f32");
    return t ? (const float*) (dense + t->off) : nullptr;
}
template <class Tensors>
const uint16_t* tensor_bf16(const Tensors& tensors, const uint8_t* dense, const char* name) {
    const auto* t = md::find_tensor(tensors, name, "bf16");
    return t ? (const uint16_t*) (dense + t->off) : nullptr;
}
// The dense quantized matrices are Q8_0 (the external dense.bin) or Q5_K (the body GGUF's blk.40): both go to native_mmvq /
// the prefill GEMM under the type this returns, so the whole record_forward reads either unchanged.
template <class Tensors>
const typename Tensors::value_type* find_quant(const Tensors& tensors, const char* name) {
    const auto* t = md::find_tensor(tensors, name, "q8_0");
    return t ? t : md::find_tensor(tensors, name, "q5_k");
}
template <class Ops, class Tensors>
int tensor_q8_type(const Tensors& tensors, const char* name) {
    if (md::find_tensor(tensors, name, "q5_k") != nullptr) return GGML_Q5_K;
    const auto* t = md::find_tensor(tensors, name, "q8_0");
    return t && t->q8_rows ? (int) Ops::kNativeQ8Rows : GGML_Q8_0;
}
template <class Tensors>
const void* tensor_q8(const Tensors& tensors, const uint8_t* dense, const char* name) {
    const auto* t = find_quant(tensors, name);
    return t ? dense + t->off : nullptr;
}
template <class Ops, class Tensors> const float* f32(Self<Ops, Tensors>& self, const char* name) { return tensor_f32(self.tensors, self.dense, name); }
template <class Ops, class Tensors> const uint16_t* bf16(Self<Ops, Tensors>& self, const char* name) { return tensor_bf16(self.tensors, self.dense, name); }
template <class Ops, class Tensors> int q8_type(Self<Ops, Tensors>& self, const char* name) { return tensor_q8_type<Ops>(self.tensors, name); }
template <class Ops, class Tensors> const void* q8(Self<Ops, Tensors>& self, const char* name) { return tensor_q8(self.tensors, self.dense, name); }
template <class Ops, class Tensors> int64_t first_needed(Self<Ops, Tensors>& self) {
    return (self.window > 0 && self.prompt_len > 0) ? self.prompt_len - self.window - 64 : 0;
}

// ---- Wave 4a: the draft layer from the body GGUF's own blk.40 ----

/// The upload of the 256 experts in the native [gate|up|down] layout.
/// Fast path (Windows, ARCHI_Q4_BUFFERED_IO!=1): 2x16 MiB 4 KiB-aligned pinned USM double-buffer reading the three
/// stacked tensors (gate, up, down) in ascending file-offset order with FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN
/// and zero host memcpy, overlapping each 16 MiB ReadFile with async H2D DMAs straight into experts_dev[e].{gate,up,down}.
/// Fallback: legacy stream_embedded_mtp_experts + 8-slot pinned ring.
template <class Ops>
bool upload_embedded_experts(const std::string& gguf, const mg::EmbeddedMtpPlan& plan, uint8_t* experts_dev, std::string& err) {
    using Event = typename Ops::Event;
    const auto& x = plan.experts;
    const uint64_t blob = x.blob_bytes;

#ifdef _WIN32
    if (mg::direct_io_enabled() && x.n_expert > 0 && blob > 0 && x.gate_bytes > 0 && x.blob_bytes > x.down_off) {
        const uint64_t gb = x.gate_bytes;
        const uint64_t db = x.blob_bytes - x.down_off;
        const size_t kChunkCap = 16ull << 20;
        const size_t kSector = mg::detail::kDirectSector;
        const size_t max_part = (size_t) std::max<uint64_t>(gb, db);
        const size_t slot_payload = std::max<size_t>(kChunkCap, max_part);
        const size_t slot_alloc = slot_payload + 3 * kSector;

        mg::detail::DirectWinFile df;
        if (df.open(gguf)) {
            void* raw[2] = {};
            uint8_t* buf[2] = {};
            Event* ev[2] = {};
            bool ok_alloc = true;
            for (int k = 0; k < 2 && ok_alloc; ++k) {
                ok_alloc = Ops::alloc_host(&raw[k], slot_alloc) && Ops::event_create(&ev[k]);
                if (ok_alloc) {
                    const uintptr_t a = (reinterpret_cast<uintptr_t>(raw[k]) + (kSector - 1)) & ~uintptr_t{kSector - 1};
                    buf[k] = reinterpret_cast<uint8_t*>(a);
                }
            }
            bool rec[2] = {};
            auto cleanup_fast = [&] {
                Ops::stream_sync(nullptr);
                for (int k = 0; k < 2; ++k) {
                    if (ev[k]) Ops::event_destroy(ev[k]);
                    if (raw[k]) Ops::free(raw[k]);
                    ev[k] = nullptr;
                    raw[k] = nullptr;
                }
            };
            if (ok_alloc) {
                struct TensorSpan { uint64_t file_off; uint64_t field_off; uint64_t stride; };
                TensorSpan spans[3] = {
                    {x.gate_file_off, 0, gb},
                    {x.up_file_off, x.up_off, gb},
                    {x.down_file_off, x.down_off, db},
                };
                std::sort(spans, spans + 3, [](const TensorSpan& a, const TensorSpan& b) {
                    return a.file_off < b.file_off;
                });

                int cur = 0;
                bool io_ok = true;
                bool dma_ok = true;
                bool any_dma = false;
                for (const auto& sp : spans) {
                    const int64_t per_chunk = std::max<int64_t>(1, (int64_t) (slot_payload / (size_t) sp.stride));
                    for (int64_t e0 = 0; e0 < x.n_expert; e0 += per_chunk) {
                        const int64_t n = std::min<int64_t>(per_chunk, x.n_expert - e0);
                        if (rec[cur] && !Ops::event_sync(ev[cur])) { dma_ok = false; break; }
                        size_t head = 0;
                        if (!df.read_aligned(sp.file_off + (uint64_t) e0 * sp.stride, buf[cur], (size_t) (sp.stride * (uint64_t) n), head)) {
                            io_ok = false;
                            break;
                        }
                        const uint8_t* src_base = buf[cur] + head;
                        for (int64_t i = 0; i < n; ++i) {
                            uint8_t* dst = experts_dev + (size_t) (e0 + i) * (size_t) blob + (size_t) sp.field_off;
                            if (!Ops::copy_async(dst, src_base + (size_t) (i * (int64_t) sp.stride), (size_t) sp.stride, nullptr)) {
                                dma_ok = false;
                                break;
                            }
                            any_dma = true;
                        }
                        if (!dma_ok || !Ops::event_record(ev[cur], nullptr)) { dma_ok = false; break; }
                        rec[cur] = true;
                        cur ^= 1;
                    }
                    if (!io_ok || !dma_ok) break;
                }
                cleanup_fast();
                if (io_ok && dma_ok) return true;
                if (any_dma && !dma_ok) {
                    err = std::string("mtp: embedded experts direct double-buffer DMA failed: ") + Ops::last_error();
                    return false;
                }
                // If direct I/O failed before/mid stream without DMA error, fall through to legacy path cleanly.
            } else {
                cleanup_fast();
            }
        }
    }
#endif

    constexpr int kSlots = 8;
    void* slot[kSlots] = {};
    Event* ev[kSlots] = {};
    bool pinned = true;
    for (int i = 0; i < kSlots && pinned; ++i)
        pinned = Ops::alloc_host(&slot[i], (size_t) blob) && Ops::event_create(&ev[i]);
    bool recorded[kSlots] = {};
    auto cleanup = [&] {
        Ops::stream_sync(nullptr);   // every copy is read out of a slot: drained before the pinned memory goes
        for (int i = 0; i < kSlots; ++i) {
            if (ev[i]) Ops::event_destroy(ev[i]);
            if (slot[i]) Ops::free(slot[i]);
            ev[i] = nullptr;
            slot[i] = nullptr;
        }
    };
    bool failed = false;
    std::string why;
    const bool read_ok = mg::stream_embedded_mtp_experts(
        gguf, plan,
        [&](int64_t idx, const uint8_t* b, size_t n) {
            uint8_t* dst = experts_dev + (size_t) idx * (size_t) blob;
            if (!pinned) {
                if (!Ops::copy(dst, b, n)) { failed = true; return false; }
                return true;
            }
            const int k = (int) (idx % kSlots);
            if (recorded[k] && !Ops::event_sync(ev[k])) { failed = true; return false; }
            std::memcpy(slot[k], b, n);
            if (!Ops::copy_async(dst, slot[k], n, nullptr) || !Ops::event_record(ev[k], nullptr)) { failed = true; return false; }
            recorded[k] = true;
            return true;
        },
        why);
    cleanup();
    if (!read_ok || failed) {
        err = "mtp: embedded experts upload failed: " + (why.empty() ? std::string(Ops::last_error()) : why);
        return false;
    }
    return true;
}

/// load()'s embedded branch (shared == nullptr): probe blk.<L>, upload the dense part and the experts, build the native expert
/// layout.  Fills tensors, dense, experts, native_layout, embedded_gguf, native_experts and vram; the figures for the log go out.
template <class Ops, class Tensors>
bool load_embedded_gguf(Self<Ops, Tensors>& self, const std::string& gguf, const typename Ops::ModelGeometry& g,
                        double& dense_mib, double& experts_mib, double& moved_mib, std::string& err) {
    mg::EmbeddedMtpPlan plan;
    std::string perr;
    if (!mg::probe_embedded_mtp_gguf(gguf, &plan, &perr)) { err = "mtp: " + perr; return false; }
    const auto& x = plan.experts;
    if (x.n_expert != (int64_t) g.n_expert || x.n_embd != (int64_t) g.n_embd || x.n_ff != (int64_t) g.n_ff) {
        err = "mtp: the embedded experts [" + std::to_string(x.n_expert) + " x " + std::to_string(x.n_embd) + " x " +
              std::to_string(x.n_ff) + "] do not match the model geometry";
        return false;
    }
    if (!Ops::native_expert_supported(x.gu_type, x.d_type, x.n_embd, x.n_ff, x.gu_type)) {
        err = "mtp: the embedded experts' types (" + std::to_string(x.gu_type) + " / " + std::to_string(x.d_type) +
              ") are not supported by the native expert kernels";
        return false;
    }
    // the layout the kernels read, from the engine's own factory (gu_row, d_row, up_row, up_off, down_off, bytes); its blob must be
    // the one stream_embedded_mtp_experts writes.  No Hadamard fold: the blk.40 experts are stored plain (had_block 0).
    typename Ops::NativeExpertLayout L = Ops::native_expert_layout(x.gu_type, x.d_type, x.n_embd, x.n_ff, x.gu_type);
    if ((uint64_t) L.bytes != x.blob_bytes || (uint64_t) L.up_off != x.up_off || (uint64_t) L.down_off != x.down_off || L.had_block != 0) {
        err = "mtp: the native expert layout (" + std::to_string((unsigned long long) L.bytes) + " B) disagrees with the GGUF blob (" +
              std::to_string((unsigned long long) x.blob_bytes) + " B)";
        return false;
    }
    for (const auto& d : plan.tensors) {
        typename Tensors::value_type t;
        t.name = d.name; t.kind = d.kind; t.rows = d.rows; t.cols = d.cols; t.off = d.off; t.bytes = d.bytes;
        if constexpr (requires { t.ggml_type; }) t.ggml_type = d.ggml_type;
        self.tensors.push_back(std::move(t));
    }
    std::vector<uint8_t> dense_host;
    const bool eh_swap = md::env_nonzero("ARCHI_MTP_EH_SWAP");
    if (!mg::load_embedded_mtp_dense_host(gguf, plan, dense_host, eh_swap, err)) { err = "mtp: " + err; return false; }
    if (!Ops::alloc_device((void**) &self.dense, plan.dense_bytes)) { err = "mtp: dense weights allocation failed"; return false; }
    if (!Ops::copy(self.dense, dense_host.data(), (size_t) plan.dense_bytes)) { err = "mtp: dense weights upload failed"; return false; }
    bool has_q8 = false;
    for (const auto& t : self.tensors) has_q8 = has_q8 || t.kind == "q8_0";
    if (has_q8) {   // a Q8_0 blk.40: the projections go into the rows layout, as dense.bin's do (Q5_K stays as stored)
        void* const cs0 = Ops::compute_ptr();
        md::rewrite_rows_tensors(
            self.tensors, [](int cols) { return Ops::native_q8_0_rows_ok(cols); },
            [&](const auto& t) { Ops::native_q8_0_to_rows(self.dense + t.off, (int) t.cols, (int) t.rows, cs0); });
        Ops::compute_finish();
    }
    if (!Ops::alloc_device((void**) &self.experts, (size_t) x.total_bytes)) { err = "mtp: the 256 embedded experts do not fit in VRAM"; return false; }
    if (!upload_embedded_experts<Ops>(gguf, plan, self.experts, err)) return false;
    Ops::stream_sync(nullptr);
    self.native_layout = L;
    self.embedded_gguf = true;
    self.native_experts = true;
    self.vram += plan.dense_bytes + x.total_bytes;
    dense_mib = (double) plan.dense_bytes / 1048576.0;
    experts_mib = (double) x.total_bytes / 1048576.0;
    moved_mib = dense_mib + experts_mib;
    return true;
}

// (draft_vocab path resolution & host-side O(N) validation live in q4_draft_vocab_util.hpp)

// ---- load: the files, the VRAM, the K/V state, the buffers ----
template <class Ops, class Tensors>
bool load(Self<Ops, Tensors>& self, const std::string& rt_dir, const typename Ops::ModelGeometry& g,
          typename Ops::SessionState& ss, int max_t, std::string& err, int64_t window,
          const Shared<Ops, Tensors>* shared) {
    self.device = Ops::current_device();   // with a layer split, the last stage's GPU (OnDevice)
    self.g = &g;
    self.ss = &ss;
    self.max_t = max_t;
    self.rt_dir = rt_dir;
    if (max_t < 1 || max_t > Ops::kVerifyMaxT) { err = "mtp: max_t out of range"; return false; }
    if (shared != nullptr) {   // --batch-mtp: a slot's drafter on the main one's weights
        if (shared->device != self.device || shared->g != &g || shared->dense == nullptr || shared->experts == nullptr ||
            *shared->rt_dir != rt_dir) {
            err = "mtp: incompatible shared weights";
            return false;
        }
        self.dense = shared->dense;
        self.experts = shared->experts;
        self.tensors = *shared->tensors;
        self.owns_weights = false;
        self.owns_draft_head = false;
        self.embedded_gguf = shared->embedded_gguf;
        self.native_experts = shared->native_experts;
        self.native_layout = shared->native_layout;
    }
    double log_dense_mib = 0, log_experts_mib = (double) g.n_expert * Ops::kBlob / 1048576.0, log_moved_mib = 0;
    // Loader fix (0.1.15+loaderfix.2): the two reads below are the whole "drafter files" cost; reporting
    // them apart from the rest of the stage is what makes the next regression visible.
    const auto t_files = std::chrono::steady_clock::now();
    // ---- the index and the dense weights
    if (shared == nullptr && ma::is_gguf_path(rt_dir)) {
        // Wave 4a: the body GGUF's blk.40 (Q5_K), no dense.txt / dense.bin / experts.bin
        if (!load_embedded_gguf(self, rt_dir, g, log_dense_mib, log_experts_mib, log_moved_mib, err)) return false;
    } else if (shared == nullptr) {
        std::vector<archi_own::mtp_planner_b70::MtpTensorDesc> parsed;
        if (!archi_own::mtp_planner_b70::parse_dense_txt(rt_dir + "/dense.txt", parsed, err)) return false;
        for (const auto& d : parsed) {
            typename Tensors::value_type t;
            t.name = d.name; t.kind = d.kind; t.rows = d.rows; t.cols = d.cols; t.off = d.off; t.bytes = d.bytes;
            self.tensors.push_back(std::move(t));
        }
        uint64_t dense_bytes = 0;
        FILE* df = std::fopen((rt_dir + "/dense.bin").c_str(), "rb");
        if (df == nullptr) { err = "mtp: cannot read dense.bin"; return false; }
        const md::FileGuard dense_closer{df};
        std::setvbuf(df, nullptr, _IONBF, 0);   // big freads straight from the file, no stdio copy
        if (!md::file_size64(df, dense_bytes)) { err = "mtp: cannot read dense.bin"; return false; }
        if (!Ops::alloc_device((void**) &self.dense, dense_bytes)) {
            size_t free_bytes = 0, total_bytes = 0;
            const bool info = Ops::mem_info(&free_bytes, &total_bytes);
            err = "mtp: dense weights allocation failed (" + std::string(Ops::last_error()) +
                  "), requested " + std::to_string(dense_bytes >> 20) + " MiB, device free " +
                  (info ? std::to_string(free_bytes >> 20) + " MiB" : "unknown");
            return false;
        }
#if !defined(_WIN32)
        Ops::advise_willneed(fileno(df), 0, dense_bytes);
#endif
        // M7-7: experts.bin is opened and its VRAM allocated (dense_ first, then experts_: the order as before) BEFORE any
        // byte moves, so on Windows ONE parallel load carries both files.
        const uint64_t bytes = (uint64_t) g.n_expert * Ops::kBlob;
        FILE* f = std::fopen((rt_dir + "/experts.bin").c_str(), "rb");
        if (f == nullptr) { err = "mtp: cannot open experts.bin"; return false; }
        const md::FileGuard closer{f};
        if (!Ops::alloc_device((void**) &self.experts, bytes)) { err = "mtp: the 256 experts do not fit in VRAM"; return false; }
        std::setvbuf(f, nullptr, _IONBF, 0);   // big freads straight from the file, no stdio copy
        if (md::file_seek64(f, 0, SEEK_SET) != 0) { err = "mtp: cannot read experts.bin"; return false; }
#if !defined(_WIN32)
        Ops::advise_willneed(fileno(f), 0, bytes);
#endif
        // The projections native_mmvq reads go into kNativeQ8Rows' layout (each row's values, then its scales: every
        // load 32-bit aligned), as the main layers' Q8_0 matrices do at load: the Q8_0 blocks' 2-byte alignment read
        // 2560 x 10240 at 176 us a call against 34 in the rows layout (B70, 2026-10-24).  The same values reach the
        // same dot in the same order, so the drafts are the same.  The prompt path's MTP pass reads four of them too,
        // with the type tensor_q8_type gives (its dequantization knows the layout).  The shared expert's matrices
        // too: its kernel reads them through native_mmvq.
        auto rewrite_dense = [&]() {
            void* const cs0 = Ops::compute_ptr();
            md::rewrite_rows_tensors(
                self.tensors, [](int cols) { return Ops::native_q8_0_rows_ok(cols); },
                [&](const auto& t) { Ops::native_q8_0_to_rows(self.dense + t.off, (int) t.cols, (int) t.rows, cs0); });
        };
        bool both_loaded = false;
#ifdef _WIN32
        both_loaded = upload_both_parallel<Ops>(rt_dir + "/dense.bin", self.dense, dense_bytes, rt_dir + "/experts.bin", self.experts,
                                               bytes, rewrite_dense, self.staging_slab, self.staging_slab_bytes, self.staging_events,
                                               self.staging_event_count);
        if (!both_loaded) Ops::compute_wait();   // a repack queued before a failure ends first
#endif
        if (both_loaded) {
            // run_parallel_load already drained the compute queue via ops.wait_queue (stream_sync(nullptr))
        } else {
            {
                // both slots' copies and the stream are drained before the staging memory goes and before the row rewrite
                FileToDevice<Ops> up((size_t) 32 << 20);
                bool truncated = false;
                if (!up.upload(df, reinterpret_cast<uint8_t*>(self.dense), dense_bytes, truncated) || !up.drain()) {
                    err = "mtp: cannot read dense.bin";
                    return false;
                }
            }
            rewrite_dense();
            Ops::compute_finish();
            FileToDevice<Ops> up((size_t) 32 << 20);   // two pinned slots: fread of chunk i+1 overlaps the DMA of chunk i
            bool truncated = false;
            if (!up.upload(f, reinterpret_cast<uint8_t*>(self.experts), bytes, truncated) || !up.drain()) {
                err = truncated ? "mtp: experts.bin is truncated" : "mtp: experts.bin upload failed";
                return false;
            }
        }
        self.vram += dense_bytes;
        self.vram += bytes;
        log_dense_mib = (double) self.tensors.back().off / 1048576.0;
        log_moved_mib = (double) g.n_expert * Ops::kBlob / 1048576.0 + log_dense_mib;
    }
    if (shared != nullptr && !self.tensors.empty()) log_dense_mib = (double) self.tensors.back().off / 1048576.0;
    for (const char* n : md::kRequiredQ8) if (!q8(self, n)) { err = std::string("mtp: ") + n + " is missing (q8_0)"; return false; }

    // ---- the layer's own K/V (dense attention: no indexer state is read)
    const typename Ops::QsaShapes s = Ops::shapes_of(g);
    const int64_t max_cells = ss.qsa_states[ss.qsa_primary()].max_cells;
    // KV streaming: the drafter only reads its last `window` cells, so with streaming on its K/V is a ring of the
    // window (plus the cells a round writes ahead of its queries) over a host copy, refilled on a resume. The host copy
    // is pinned after the expert arena has pinned what it could: if it does not fit, the K/V stays whole in VRAM.
    // Without a window shorter than the context there is no ring, and the K/V stays whole in VRAM: ring 0 would
    // plan the main layers' streamed map, whose blocks only kv_stream_resolve makes resident, and the drafter
    // never resolves.
    const md::Windowing wp = md::plan_windowing(window, max_cells, max_t);
    int64_t ring = wp.ring;
    // K8V4 never applies to the drafter (its attention paths take whole formats only): under --kv k8v4 its state is
    // plain INT8, whatever ring shape it takes (upstream 2aa8f72)
    const bool kv_hybrid_was = Ops::qsa_kv_hybrid(), kv_int8_was = Ops::qsa_kv_int8();
    Ops::qsa_set_kv_hybrid(false);
    if (kv_hybrid_was) Ops::qsa_set_kv_int8(true);
    struct Restore {
        bool h, i;
        ~Restore() { Ops::qsa_set_kv_int8(i); Ops::qsa_set_kv_hybrid(h); }
    } restore{kv_hybrid_was, kv_int8_was};
    uint64_t sb = Ops::qsa_state_bytes(g, max_cells, false, ring);
    if (!Ops::alloc_device(&self.state_arena, sb)) { err = "mtp: the K/V state does not fit"; return false; }
    if (Ops::qsa_state_init(g, max_cells, self.state_arena, self.st, &ss.qsa_states[ss.qsa_primary()], ring) == 0) {
        if (self.st.kv_mode == 0) { err = "mtp: state init failed"; return false; }
        std::fprintf(stderr, "architec mtp: no pinned RAM left for the draft layer's K/V copy; keeping it in VRAM\n");
        Ops::free(self.state_arena);
        self.st = typename Ops::QsaState{};
        ring = -1;   // fully resident
        sb = Ops::qsa_state_bytes(g, max_cells, false, ring);
        if (!Ops::alloc_device(&self.state_arena, sb)) { err = "mtp: the K/V state does not fit"; return false; }
        if (Ops::qsa_state_init(g, max_cells, self.state_arena, self.st, &ss.qsa_states[ss.qsa_primary()], ring) == 0) {
            err = "mtp: state init failed";
            return false;
        }
    }
    Ops::qsa_set_kv_int8(kv_int8_was);
    Ops::qsa_set_kv_hybrid(kv_hybrid_was);
    Ops::qsa_state_zero(self.st, g, nullptr);
    Ops::stream_sync(nullptr);   // M7-7: the same in-order default compute queue as qsa_state_zero's
    self.vram += sb;

    // ---- buffers
    self.window = wp.window;
    self.cap = wp.cap;
    self.attn_scratch_floats = (int64_t) Ops::qsa_decode_attn_scratch_floats(self.cap, s);
    const uint64_t T = (uint64_t) max_t, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc, K = (uint64_t) ss.k;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
    const uint64_t R2 = 2 * T;   // step/pos rows: T catch-up rows + up to T-2 chain steps
    bool ok = mapped<Ops>(T * 4 + 64, (void**) &self.h_tok, (void**) &self.m_tok) &&
              mapped<Ops>(R2 * 4 * 4 + 64, (void**) &self.h_step, (void**) &self.m_step) &&
              mapped<Ops>(R2 * NH * 4 + 64, (void**) &self.h_pos, (void**) &self.m_pos) &&
              mapped<Ops>(64, (void**) &self.h_row, (void**) &self.m_row) &&
              mapped<Ops>(T * 4 + 64, (void**) &self.h_out, (void**) &self.m_out) &&
              mapped<Ops>(T * 4 + 64, (void**) &self.h_prob, (void**) &self.m_prob) &&
              (!self.force_on || mapped<Ops>(64, (void**) &self.h_force, (void**) &self.m_force));
    if (!ok) { err = "mtp: mapped staging failed"; return false; }
    if (self.h_force != nullptr) for (int j = 0; j < 16; ++j) self.h_force[j] = -1;
    auto carve = [&](Bump& b) {
        self.tok = b.take<int32_t>(T); self.step = b.take<int32_t>(R2 * 4); self.pos = b.take<int32_t>(R2 * NH); self.row = b.take<int32_t>(4);
        self.ident = b.take<int32_t>(T * (uint64_t) self.cap);
        self.Rin = b.take<float>(T * HC * N); self.R = b.take<float>(T * HC * N);
        self.emb = b.take<float>(T * N); self.en = b.take<float>(T * N); self.e2 = b.take<float>(T * N);
        self.hn = b.take<float>(T * HC * N); self.h2 = b.take<float>(T * HC * N);
        self.mixed = b.take<float>(T * N); self.inj = b.take<float>(T * HC); self.inj2 = b.take<float>(T * HC);
        self.lo = b.take<float>(T * (uint64_t) g.hc_lr); self.rs = b.take<float>(T * HC); self.bo = b.take<float>(T * N);
        self.xn = b.take<float>(T * HC * N);
        self.xq = b.take<uint8_t>(Ops::native_q8_1_bytes((int) (NH * HD), 8));
        self.qfull = b.take<float>(T * NH * 2 * HD); self.qcur = b.take<float>(T * NH * HD);
        self.kcur = b.take<float>(T * NKV * HD); self.vcur = b.take<float>(T * NKV * HD);
        self.attn = b.take<float>(T * NH * HD); self.attn32 = b.take<float>(T * NH * HD);
        self.attn_scratch = b.take<float>((uint64_t) self.attn_scratch_floats);   // the full layer runs one row at a time
        self.logits = b.take<float>(T * (uint64_t) g.n_expert); self.w = b.take<float>(T * K); self.ids = b.take<int32_t>(T * K);
        self.shared = b.take<float>(T * N); self.parts = b.take<float>(T * K * N); self.y = b.take<float>(T * N);
        self.sample = b.take<float>(T * N);
        {
            const typename Ops::GrShapes gsh{g.n_embd, g.hc, g.hc_lr};
            uint8_t* gr_mem = b.take<uint8_t>(Ops::gr_workspace_bytes(gsh));
            if (gr_mem != nullptr) Ops::gr_workspace_init(gsh, gr_mem, self.own_gr);
        }
        self.hit_slot = b.take<int32_t>(T * K); self.hit_dst = b.take<int32_t>(T * K); self.hit_count = b.take<int32_t>(4);
        self.grp_ptr = b.take<unsigned long long>(T * K); self.grp_start = b.take<int32_t>(T * K + 1);
        self.grp_counts = b.take<int32_t>(4);
        self.hit_xq = b.take<uint8_t>(T * (N / 32) * 34); self.hit_xs = b.take<float>(T * (N / 32));
        self.hit_scratch = b.take<uint8_t>(Ops::moe_hit_grouped_scratch_bytes((int64_t) (T * K), g.n_embd, g.n_ff));
        self.sh_scratch = (float*) b.take<uint8_t>(Ops::shared_expert_scratch_bytes(g.n_ff));
        self.x_bf16 = b.take<uint16_t>(N);
        self.out_ids = b.take<int32_t>(T + 4);
        self.probs = b.take<float>(T + 4);
        self.dummy_inj = b.take<float>(HC);
        if (self.native_experts) {   // Wave 4a: the native expert kernels' q8_1 input image and scratch
            self.nat_xq = b.take<uint8_t>(T * (N / 32) * 36);
            self.nat_scratch = b.take<uint8_t>(Ops::native_expert_scratch_bytes((int64_t) (T * K), g.n_ff));
        }
    };
    Bump count;
    carve(count);
    if (!Ops::alloc_device(&self.arena, count.used)) { err = "mtp: buffers do not fit"; return false; }
    Ops::memset(self.arena, 0, count.used);
    Bump real;
    real.base = (uint8_t*) self.arena;
    carve(real);
    self.vram += count.used;
    {
        const std::vector<int32_t> id = md::identity_table(T, self.cap);
        Ops::copy(self.ident, id.data(), id.size() * 4);
    }
    // ARCHI_MTP_PRIO=1: the drafter's stream at high priority, so its round is not queued behind the verifier's copies
    // and the next window (upstream 1d21b9cd6, 655145426: on HIP, R9700)
    static const bool prio = md::env_nonzero("ARCHI_MTP_PRIO");
    self.cs = Ops::stream_create(prio);
    self.side = self.cs ? Ops::stream_create() : nullptr;
    if (!self.cs || !self.side) {
        err = "mtp: stream";
        return false;
    }
    const double files_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_files).count();
    if (shared != nullptr)
        std::fprintf(stderr, "architec mtp: shared draft weights, %.0f MiB of private state and buffers\n",
                     (double) self.vram / 1048576.0);
    else if (self.embedded_gguf)
        std::fprintf(stderr, "architec mtp: embedded draft layer (blk.40, Q5_K native) loaded, %.0f MiB of VRAM (experts %.0f, dense %.0f), "
                             "read in %.2f s (%.0f MiB/s)\n",
                     (double) self.vram / 1048576.0, log_experts_mib, log_dense_mib, files_s,
                     files_s > 0 ? log_moved_mib / files_s : 0.0);
    else
        std::fprintf(stderr, "architec mtp: draft layer loaded, %.0f MiB of VRAM (experts %.0f, dense %.0f), files read in "
                             "%.2f s (%.0f MiB/s)\n",
                     (double) self.vram / 1048576.0, log_experts_mib, log_dense_mib, files_s,
                     files_s > 0 ? log_moved_mib / files_s : 0.0);
    return true;
}

// ARCHI_MTP_TOP2=1 (a diagnostic for tree drafts): draft j's runner-up under the draft layer, from the head logits
// the step just wrote (row 0), on the host.  Slow; only for measuring what a second branch would have caught.
template <class Ops, class Tensors>
void record_top2(Self<Ops, Tensors>& self, int j) {
    const int64_t nv = self.dhead != nullptr ? self.n_dvocab : self.n_vocab;
    if ((int64_t) self.lg_host.size() < nv) self.lg_host.resize((size_t) nv);
    if ((int) self.top2.size() < self.max_t) self.top2.assign((size_t) self.max_t, -1);
    if (j < 0 || j >= self.max_t) return;
    if (!Ops::copy(self.lg_host.data(), self.head_logits, (size_t) nv * sizeof(float))) {
        self.top2[(size_t) j] = -1;
        return;
    }
    const int64_t b2 = md::runner_up(self.lg_host.data(), nv);
    self.top2[(size_t) j] = b2 < 0 ? -1 : self.dhead != nullptr ? self.dvocab_host[(size_t) b2] : (int32_t) b2;
}

template <class Ops>
uint64_t bind_bytes(const std::string& rt_dir, int max_t, bool has_head_logits, bool has_dhead, bool owns_draft_head,
                    bool has_cparams, uint64_t head_row_bytes, int64_t n_vocab) {
    uint64_t bytes = has_head_logits ? 0 : (uint64_t) max_t * (uint64_t) n_vocab * sizeof(float);
    if (!has_dhead && owns_draft_head && !full_head_env()) {
        const std::string dv = draft_vocab_path(rt_dir);   // none for an embedded-GGUF drafter: it shares the main head as is
        if (!dv.empty()) bytes += md::draft_vocab_bytes(dv, head_row_bytes);
    }
    // coupled draft sampling (ARCHI_SPEC_COUPLED=1 only): an upper bound - the id -> subset map, the penalty ring,
    // the split scratch (64 lists of 64 entries at most) and the parameters
    if (Ops::coupled_draft_env() && !has_cparams)
        bytes += (uint64_t) n_vocab * 4 + (uint64_t) (Ops::kCoupledHistCap + max_t) * 4 + Ops::coupled_draft_scratch_bytes((int) n_vocab) + 4096;
    return bytes;
}

template <class Ops, class Tensors>
bool setup_coupled(Self<Ops, Tensors>& self, std::string& err) {
    const int64_t nv = self.dhead != nullptr ? self.n_dvocab : self.n_vocab;
    const size_t scratch = Ops::coupled_draft_scratch_bytes((int) nv);
    if (scratch == 0) {
        std::fprintf(stderr, "architec mtp: ARCHI_SPEC_COUPLED: %lld draft logits are too wide for the coupled sampler; "
                             "argmax drafts\n", (long long) nv);
        return true;
    }
    const size_t ring = (size_t) (Ops::kCoupledHistCap + self.max_t) * sizeof(int32_t);
    if (Ops::alloc_device((void**) &self.cparams, sizeof(typename Ops::SamplerParams)) != true ||
        Ops::alloc_device((void**) &self.cring, ring) != true || Ops::alloc_device(&self.cscratch, scratch) != true ||
        !mapped<Ops>(sizeof(typename Ops::SamplerParams), (void**) &self.h_cparams, (void**) &self.m_cparams) ||
        !mapped<Ops>((size_t) Ops::kCoupledHistCap * sizeof(int32_t), (void**) &self.h_chist, (void**) &self.m_chist)) {
        err = "mtp: the coupled draft sampler's buffers do not fit";
        return false;
    }
    Ops::memset(self.cring, 0xff, ring);   // -1: no token
    std::fill(self.h_chist, self.h_chist + Ops::kCoupledHistCap, -1);
    self.vram += sizeof(typename Ops::SamplerParams) + ring + scratch;
    if (self.dhead != nullptr) {   // token id -> subset index (-1: not in the draft head), for the penalties
        std::vector<int32_t> sub((size_t) self.n_dvocab);
        Ops::copy(sub.data(), self.dvocab, sub.size() * sizeof(int32_t));
        const std::vector<int32_t> inv = md::build_inverse_map(sub, self.n_vocab);
        if (Ops::alloc_device((void**) &self.dinv, inv.size() * sizeof(int32_t)) != true) {
            err = "mtp: the coupled draft sampler's token map does not fit";
            return false;
        }
        Ops::copy(self.dinv, inv.data(), inv.size() * sizeof(int32_t));
        self.vram += inv.size() * sizeof(int32_t);
    }
    if (Ops::device_sync() != true) {
        err = std::string("mtp: coupled setup: ") + Ops::last_error();
        return false;
    }
    self.coupled_ok = true;
    std::fprintf(stderr, "architec mtp: coupled draft sampling on (ARCHI_SPEC_COUPLED): sampled requests draft with the "
                         "target's chain and Philox draw over %lld tokens\n", (long long) nv);
    return true;
}

// #474 (upstream f2aaba1): what to change when the draft head's token subset does not fit the VRAM left - a smaller
// subset that setup ships (data/draft_vocab_*.bin; their token counts below), and how to pick it.  Text only, after
// the failure: nothing changes for a start that fits.
template <class Ops>
void draft_head_hint(int64_t n_tokens, int64_t row_bytes) {
    size_t free_b = 0, total_b = 0;
    const bool have_free = Ops::mem_info(&free_b, &total_b);
    const std::string msg = mp::format_draft_head_hint(n_tokens, row_bytes, have_free, free_b);
    std::fputs(msg.c_str(), stderr);
}

template <class Ops, class Tensors>
bool bind(Self<Ops, Tensors>& self, const typename Ops::WeightTable& wt, const typename Ops::NativeHead* head,
          const float* window_R, std::string& err, const Shared<Ops, Tensors>* shared) {
    const typename Ops::OnDevice on_device(self.device);
    self.wt = &wt;
    self.head = head;
    self.window_R = window_R;
    const auto* wo = wt.find("output.weight");
    if (!wo) { err = "mtp: output.weight is missing"; return false; }
    self.n_vocab = wo->ne1;
    if (head == nullptr || !head->loaded()) { err = "mtp: the draft layer needs the native head (--native)"; return false; }
    if (self.head_logits == nullptr &&
        !Ops::alloc_device((void**) &self.head_logits, (size_t) self.max_t * (size_t) self.n_vocab * sizeof(float))) {
        err = "mtp: the draft logits do not fit";
        return false;
    }
    if (shared != nullptr) {   // --batch-mtp: the main drafter's draft head
        if (shared->head != head || shared->device != self.device || shared->n_vocab != self.n_vocab) {
            err = "mtp: incompatible shared draft head";
            return false;
        }
        self.dhead = shared->dhead;
        self.dvocab = shared->dvocab;
        self.dvocab_host = *shared->dvocab_host;
        self.n_dvocab = shared->n_dvocab;
        self.owns_draft_head = false;
    }
    // the draft head's token subset, when tools/make_draft_vocab.py wrote one
    if (self.dhead == nullptr && shared == nullptr && !full_head_env()) {
        std::vector<uint8_t> raw;
        bool explicit_dv = false;
        const std::string dv_path = resolve_draft_vocab_path(self.rt_dir, explicit_dv);
        if (!dv_path.empty()) {
            const bool read_ok = read_file<Ops>(dv_path, raw);
            if (!read_ok) {
                if (explicit_dv) {
                    err = "mtp: failed to read --draft-vocab file: " + dv_path;
                    return false;
                }
            } else {
                std::vector<int32_t> validated_ids;
                std::string dv_err;
                if (!validate_draft_vocab_raw(raw, self.n_vocab, validated_ids, dv_err)) {
                    err = dv_err + " (" + dv_path + ")";
                    return false;
                }
                self.n_dvocab = (int64_t) validated_ids.size();
                const int64_t row_bytes = (int64_t) head->row_bytes();   // a vocabulary row of the native head
                if (!Ops::alloc_device((void**) &self.dvocab, raw.size()) ||
                    !Ops::alloc_device((void**) &self.dhead, (size_t) (self.n_dvocab * row_bytes))) {
                    err = "mtp: the draft head does not fit";
                    draft_head_hint<Ops>(self.n_dvocab, row_bytes);
                    return false;
                }
                Ops::copy(self.dvocab, validated_ids.data(), raw.size());
                self.dvocab_host = std::move(validated_ids);
                Ops::gather_rows((const uint8_t*) head->weights(), row_bytes, self.dvocab, self.n_dvocab, self.dhead, nullptr);
                Ops::device_sync();
                self.vram += (uint64_t) (self.n_dvocab * row_bytes) + raw.size();
                std::fprintf(stderr, "architec mtp: draft head over %lld tokens (%.1f MiB)\n", (long long) self.n_dvocab,
                             (double) (self.n_dvocab * row_bytes) / 1048576.0);
            }
        }
    }
    if (Ops::coupled_draft_env() && self.cparams == nullptr && !setup_coupled(self, err)) return false;
    return true;
}

// The layer for T rows.  full = false stops after the K/V append (the prompt only needs the cache).
template <class Ops, class Tensors>
bool record_forward(Self<Ops, Tensors>& self, int T, int step_row0, typename Ops::Stream cs, std::string& err,
                    bool rest_only = false) {
    const typename Ops::ModelGeometry& g = *self.g;
    typename Ops::SessionState& ss = *self.ss;
    // step_row0 >= 0: the full layer on step rows [step_row0, +T); step_row0 < 0: K/V only on rows [-1 - step_row0, +T).
    // rest_only: the layer from the q projection on, for row 0 at step row step_row0, on the front's R_, inj_ and
    // mixed_ (its q8_1 in xq_) left in row 0 (upstream ca833116: the round graph runs the front once)
    const bool full = step_row0 >= 0;
    const int row0 = full ? step_row0 : -1 - step_row0;
    if (full && T != 1) { err = "mtp: the full layer runs one row at a time (its attention scratch is sized for one)"; return false; }
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const typename Ops::QsaShapes s = Ops::shapes_of(g);
    const typename Ops::GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    const int32_t* step = self.step + (int64_t) row0 * 4;
    const int32_t* pos = self.pos + (int64_t) row0 * NH;
    const bool fused_nr = Ops::native_rope_enabled() && Ops::native_norm_rope_usable((int) HD, (int) s.n_rot);
    auto norm_rope = [&](float* data, const float* gamma, int rows, int cols, const int32_t* p) {
        if (fused_nr && cols == (int) HD) {
            Ops::native_qsa_rms_norm_rope(data, cols, gamma, data, rows, cols, (int) s.n_rot, EPS, Ops::rope_scaling(), p, cs);
            return;
        }
        Ops::native_qsa_rms_norm_weighted(data, gamma, data, cols, rows, EPS, cs);
        if (Ops::native_rope_enabled()) Ops::native_rope_apply(data, data, rows, cols, (int) s.n_rot, Ops::rope_scaling(), p, cs);
        else Ops::rope_neox_apply(data, data, rows, cols, (int) s.n_rot, self.st.cos_tab, self.st.sin_tab, p, cs);
    };
    try {
      if (!rest_only) {
        // ---- the two input branches
        const auto* we = self.wt->find("token_embd.weight");
        if (!we) { err = "mtp: token_embd.weight is missing"; return false; }
        if (const auto* ne = Ops::native_embed()) {   // plan v0.3 P6: the GGUF-form table
            ne->gather_dev(self.tok, T, self.emb, cs);
        } else {
            const auto* codes = (const uint8_t*) we->data;
            const auto* scales = (const float*) (codes + we->codes_bytes);
            const auto* offsets = we->has_offset ? (const float*) (codes + we->codes_bytes + we->scales_bytes) : nullptr;
            Ops::embedding_gather_dev(codes, scales, offsets, self.tok, T, we->ne0, we->code_bits, we->code_bias, we->group_elems,
                                 (uint64_t) (we->ne0 / (8 / we->code_bits)), (uint64_t) (we->ne0 / we->group_elems), self.emb, cs);
        }
        Ops::native_qsa_rms_norm_weighted(self.emb, f32(self, "pre_fc_norm_embedding.weight"), self.en, (int) N, T, EPS, cs);
        Ops::native_quantize_q8_1(self.en, self.xq, (int) N, T, cs);
        Ops::native_mmvq(q8_type(self, "fc_embedding.weight"), q8(self, "fc_embedding.weight"), self.xq, self.e2, (int) N, (int) N, T, cs);
        if (self.hnorm_stream)   // --mtp-hnorm stream: one RMS per stream, each scaled by its slice of the weight
            Ops::native_qsa_rms_norm_grouped(self.Rin, f32(self, "pre_fc_norm_hidden.weight"), self.hn, (int) N, (int) HC, (int) (T * HC), EPS, cs);
        else
            Ops::native_qsa_rms_norm_weighted(self.Rin, f32(self, "pre_fc_norm_hidden.weight"), self.hn, (int) (HC * N), T, EPS, cs);
        for (int c0 = 0; c0 < T * HC; c0 += 8) {
            const int nc = (int) std::min<int64_t>(8, T * HC - c0);
            Ops::native_quantize_q8_1(self.hn + (size_t) c0 * N, self.xq, (int) N, nc, cs);
            Ops::native_mmvq(q8_type(self, "fc_hidden.weight"), q8(self, "fc_hidden.weight"), self.xq, self.h2 + (size_t) c0 * N, (int) N, (int) N, nc, cs);
        }
        Ops::add_streams_broadcast(self.h2, self.e2, self.R, N, (int) HC, T, cs);
        // ---- the attention hyper-connection
        {
            typename Ops::FusedGrArgs fa[Ops::kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = self.R + (size_t) t * HC * N; fa[t].R_out = self.R + (size_t) t * HC * N; fa[t].apply = false;
                fa[t].w_norm = f32(self, "attn_hyper_connection.hc_norm.weight");
                fa[t].w_down = bf16(self, "attn_hyper_connection.input_mix_weight_down.weight");
                fa[t].w_up = bf16(self, "attn_hyper_connection.input_mix_weight_up.weight");
                fa[t].w_inject = bf16(self, "attn_hyper_connection.block_inject_weight.weight");
                fa[t].eps = EPS; fa[t].lo = self.lo + t * g.hc_lr; fa[t].rs = self.rs + t * HC;
                fa[t].inject_out = self.inj + t * HC; fa[t].mixed = self.mixed + t * N;
            }
            Ops::fused_gr_read_multi(fa, T, self.xn, cs);
        }
        // ---- attention: K/V into the layer's own cache, then (full) dense attention over every cell
        Ops::native_quantize_q8_1(self.mixed, self.xq, (int) N, T, cs);
        // Phase 14 D1 (ARCHI_M14_MTP_OPT): k_proj + v_proj in one launch (native_mmvq_pair2: every output the two calls' bits;
        // false = nothing launched, the two separate calls below)
        if (!(md::m14_mtp_opt() &&
              Ops::native_mmvq_pair2(q8_type(self, "self_attn.k_proj.weight"), q8(self, "self_attn.k_proj.weight"), (int) (NKV * HD),
                                     q8_type(self, "self_attn.v_proj.weight"), q8(self, "self_attn.v_proj.weight"), (int) (NKV * HD),
                                     self.xq, self.kcur, self.vcur, (int) N, T, cs))) {
            Ops::native_mmvq(q8_type(self, "self_attn.k_proj.weight"), q8(self, "self_attn.k_proj.weight"), self.xq, self.kcur, (int) N, (int) (NKV * HD), T, cs);
            Ops::native_mmvq(q8_type(self, "self_attn.v_proj.weight"), q8(self, "self_attn.v_proj.weight"), self.xq, self.vcur, (int) N, (int) (NKV * HD), T, cs);
        }
        // the T tokens' K norm, rotation and K/V append each run once over all T rows (the rope keeps each token's
        // positions); ARCHI_NO_BATCH_KV_STEP=1 appends per token
        static const bool no_batch_kv = md::env_nonzero("ARCHI_NO_BATCH_KV_STEP");
        Ops::native_qsa_rms_norm_weighted(self.kcur, f32(self, "self_attn.k_norm.weight"), self.kcur, (int) HD, (int) (T * NKV), EPS, cs);
        for (int t = 0; t < T; ++t) {
            float* kc = self.kcur + t * NKV * HD;
            if (Ops::native_rope_enabled()) Ops::native_rope_apply(kc, kc, (int) NKV, (int) HD, (int) s.n_rot, Ops::rope_scaling(), pos + t * NH, cs);
            else Ops::rope_neox_apply(kc, kc, (int) NKV, (int) HD, (int) s.n_rot, self.st.cos_tab, self.st.sin_tab, pos + t * NH, cs);
        }
        if (self.st.kv_rot) {   // rotated K and V (kv_q4.hpp)
            Ops::fwht256_inplace_cuda(self.kcur, (int64_t) T * NKV, cs);
            Ops::fwht256_inplace_cuda(self.vcur, (int64_t) T * NKV, cs);
        }
        if (!no_batch_kv && self.st.kv_q4)
            Ops::kv_append_q4_steps(self.st.k_q4, self.st.v_q4, self.st.page_table, step, 4, T, self.kcur, self.vcur, s, cs, &self.st.host);
        else if (!no_batch_kv && self.st.kv_int8)
            Ops::kv_append_q8_steps(self.st.k_q, self.st.v_q, self.st.k_scale, self.st.v_scale, self.st.page_table, step, 4, self.kcur, self.vcur,
                               (int) (NKV * HD), T, s, cs, &self.st.host);
        else
        for (int t = 0; t < T; ++t) {
            if (self.st.kv_q4) {
                Ops::kv_append_q4_step(self.st.k_q4, self.st.v_q4, self.st.page_table, step + (int64_t) t * 4, self.kcur + (int64_t) t * NKV * HD,
                                  self.vcur + (int64_t) t * NKV * HD, s, cs, &self.st.host);
            } else if (self.st.kv_int8)
                Ops::kv_append_q8_step(self.st.k_q, self.st.v_q, self.st.k_scale, self.st.v_scale, self.st.page_table, step + (int64_t) t * 4,
                                  self.kcur + (int64_t) t * NKV * HD, self.vcur + (int64_t) t * NKV * HD, s, cs, &self.st.host);
            else
                Ops::kv_append_step(self.st.k_pool, self.st.v_pool, self.st.page_table, step + (int64_t) t * 4, self.kcur + (int64_t) t * NKV * HD,
                               self.vcur + (int64_t) t * NKV * HD, s, cs, &self.st.host);
        }
        dp_stamp<Ops>(2, cs);
      }
        if (!full) return true;
        Ops::native_mmvq(q8_type(self, "self_attn.q_proj.weight"), q8(self, "self_attn.q_proj.weight"), self.xq, self.qfull, (int) N, (int) (NH * 2 * HD), T, cs);
        if (fused_nr) {   // every token's q at once, read out of its q|gate rows (row-independent)
            Ops::native_qsa_rms_norm_rope(self.qfull, (int) (2 * HD), f32(self, "self_attn.q_norm.weight"), self.qcur, (int) (T * NH), (int) HD,
                                     (int) s.n_rot, EPS, Ops::rope_scaling(), pos, cs);
            if (self.st.kv_rot) Ops::fwht256_inplace_cuda(self.qcur, (int64_t) T * NH, cs);
        } else
        for (int t = 0; t < T; ++t) {
            float* qc = self.qcur + t * NH * HD;
            if (!Ops::copy2d_async(qc, (size_t) HD * 4, self.qfull + t * NH * 2 * HD, (size_t) HD * 2 * 4, (size_t) HD * 4, (size_t) NH, cs)) {
                err = "mtp: q split failed";
                return false;
            }
            norm_rope(qc, f32(self, "self_attn.q_norm.weight"), (int) NH, (int) HD, pos + t * NH);
            if (self.st.kv_rot) Ops::fwht256_inplace_cuda(qc, NH, cs);
        }
        dp_stamp<Ops>(3, cs);
        const typename Ops::QsaAttnPools pools = Ops::qsa_attn_pools(self.st);
        if (self.window > 0) Ops::window_ids(const_cast<int32_t*>(step), T, (int) self.window, self.ident, self.cap, cs);
        Ops::qsa_decode_attn_batch(self.qcur, pools, self.ident, step, self.cap, s, self.attn_scratch, self.attn, T, cs);
        if (self.st.kv_rot) Ops::fwht256_inplace_cuda(self.attn, (int64_t) T * NH, cs);
        dp_stamp<Ops>(4, cs);
        for (int t = 0; t < T; ++t)
            Ops::native_qsa_gate_apply(self.attn + t * NH * HD, self.qfull + t * NH * 2 * HD, self.attn32 + t * NH * HD, (int) NH, (int) HD, cs);
        Ops::native_quantize_q8_1(self.attn32, self.xq, (int) (NH * HD), T, cs);
        Ops::native_mmvq(q8_type(self, "self_attn.o_proj.weight"), q8(self, "self_attn.o_proj.weight"), self.xq, self.bo, (int) (NH * HD), (int) N, T, cs);
        dp_stamp<Ops>(5, cs);
        // ---- the MLP hyper-connection (the attention write folded in)
        {
            typename Ops::FusedGrArgs fa[Ops::kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = self.R + (size_t) t * HC * N; fa[t].R_out = self.R + (size_t) t * HC * N; fa[t].apply = true;
                fa[t].bo_prev = self.bo + t * N; fa[t].inj_prev = self.inj + t * HC;
                fa[t].w_norm = f32(self, "mlp_hyper_connection.hc_norm.weight");
                fa[t].w_down = bf16(self, "mlp_hyper_connection.input_mix_weight_down.weight");
                fa[t].w_up = bf16(self, "mlp_hyper_connection.input_mix_weight_up.weight");
                fa[t].w_inject = bf16(self, "mlp_hyper_connection.block_inject_weight.weight");
                fa[t].eps = EPS; fa[t].lo = self.lo + t * g.hc_lr; fa[t].rs = self.rs + t * HC;
                fa[t].inject_out = self.inj2 + t * HC; fa[t].mixed = self.mixed + t * N;
            }
            Ops::fused_gr_read_multi(fa, T, self.xn, cs);
        }
        dp_stamp<Ops>(6, cs);   // before the shared expert's fork
        // ---- MoE: router, the 512 resident experts, the shared expert, the combine, the write.  A window of more than
        // one token routes in two launches (one router GEMV, one top-10 over all rows; each row bitwise the single
        // call) and combines in one (upstream 868f2ef0)
        const bool multi = T > 1 && Ops::native_router_enabled() && Ops::native_moe_combine_enabled() && g.n_expert == 256 &&
                           K == 8;
        // The shared expert reads mixed_ (and xq_, x_bf16_, its scratch) and writes shared_ only: a branch beside the
        // router and the routed experts, joined before the combine (upstream 4a5713fb).  ARCHI_MTP_SHARED_BRANCH=0:
        // one queue.
        const bool branch_on = mtp_shared_branch_on();
        const bool branch = branch_on && self.side != nullptr;
        if (branch && !Ops::stream_fork(cs, self.side)) {
            err = std::string("mtp: the shared expert's branch: ") + Ops::last_error();
            return false;
        }
        typename Ops::Stream sh_cs = branch ? self.side : cs;
        typename Ops::NativeSharedWeights nsw;
        nsw.gate_type = q8_type(self, "mlp.shared_expert.gate_proj.weight"); nsw.gate_data = q8(self, "mlp.shared_expert.gate_proj.weight");
        nsw.up_type = q8_type(self, "mlp.shared_expert.up_proj.weight"); nsw.up_data = q8(self, "mlp.shared_expert.up_proj.weight");
        nsw.down_type = q8_type(self, "mlp.shared_expert.down_proj.weight"); nsw.down_data = q8(self, "mlp.shared_expert.down_proj.weight");
        nsw.q8_1 = self.xq;
        const typename Ops::SForm none{};
        // Phase 14 D1 (ARCHI_M14_MTP_OPT): T == 1 with the native BF16 gate - the single-token shared expert is shared_expert_multi on
        // one row (bitwise the same: quantize, gate+up pair, SwiGLU+q8_1, down, raw gate, sigmoid scale = 6 launches, not 9; the unused
        // f32 -> bf16 copy is gone).  The scratch is shared_expert's own carve (gate | up | ... | g).
        bool shared_done = false;
        if (md::m14_mtp_opt() && T == 1 && Ops::shared_expert_native_bf16() && Ops::native_mmvq_supported(nsw.gate_type) &&
            Ops::native_mmvq_supported(nsw.up_type) && Ops::native_mmvq_supported(nsw.down_type)) {
            const uint64_t a16 = (((uint64_t) g.n_ff * 4) + 15) / 16 * 16;
            const uint64_t q0 = (((uint64_t) (g.n_ff / 32) * 34) + 15) / 16 * 16;
            const uint64_t qk = (((uint64_t) (g.n_ff / 256) * 292) + 15) / 16 * 16;
            uint8_t* sp8 = reinterpret_cast<uint8_t*>(self.sh_scratch);
            shared_done = true;
            Ops::shared_expert_multi(1, self.mixed, nullptr, nsw, bf16(self, "mlp.shared_expert_gate.weight"), (float*) sp8,
                                     (float*) (sp8 + a16), (float*) (sp8 + a16 * 2 + q0 + qk), self.shared, N, g.n_ff, sh_cs);
        }
        for (int t = 0; t < T && !shared_done; ++t) {
            Ops::f32_to_bf16_bulk(self.mixed + t * N, self.x_bf16, N, sh_cs);
            Ops::shared_expert(nullptr, nullptr, self.x_bf16, none, nullptr, nullptr, nullptr, none, nullptr, nullptr, nullptr, none,
                          nullptr, nullptr, nullptr, bf16(self, "mlp.shared_expert_gate.weight"), self.sh_scratch, self.shared + t * N,
                          N, g.n_ff, 32, sh_cs, self.mixed + t * N, &nsw);
        }
        if (multi) {
            Ops::bf16_gemv_fp32_mmvf_multi(self.mixed, N, bf16(self, "mlp.gate.weight"), self.logits, g.n_expert, (int) N,
                                      (int) g.n_expert, T, cs);
            Ops::native_router_top10_multi(self.logits, self.ids, self.w, T, cs);
        } else
        for (int t = 0; t < T; ++t) {
            Ops::bf16_gemv_fp32_mmvf(self.mixed + t * N, bf16(self, "mlp.gate.weight"), self.logits + t * g.n_expert, (int) N, (int) g.n_expert, cs);
            if (Ops::native_router_enabled() && g.n_expert == 256 && K == 8)
                Ops::native_router_top10(self.logits + t * g.n_expert, self.ids + t * K, self.w + t * K, cs);
            else Ops::router_top10(self.logits + t * g.n_expert, 1, (int) g.n_expert, (int) K, self.ids + t * K, self.w + t * K, cs);
        }
        dp_stamp<Ops>(7, cs);   // the router (with the branch off, the shared expert too)
        if (self.native_experts) {
            // Wave 4a: the embedded blk.40's Q5_K experts, in the native [gate|up|down] blobs.  The same group table (hit_dst =
            // the entry t*K+k, hit_slot = its token) the S2 kernel takes goes to native_expert_grouped as ent_dst / ent_tok, as the
            // verify window's call does; the activations are the experts' canonical q8_1 (one scale a 256 where whole).
            Ops::moe_group_resident(self.ids, (int) (T * K), (int) K, self.experts, (int64_t) self.native_layout.bytes, self.grp_ptr,
                               self.grp_start, self.grp_counts, self.hit_dst, self.hit_slot, cs);
            Ops::quantize_q8_1_rows(self.mixed, (int64_t) T, (int64_t) N, self.nat_xq, cs);
            Ops::native_expert_grouped(self.native_layout, self.grp_ptr, self.grp_start, self.grp_counts, self.hit_dst, self.hit_slot,
                                  (int64_t) (T * K), (int64_t) (T * K), self.nat_xq, self.nat_scratch, self.parts, cs);
        } else {
        Ops::moe_group_resident(self.ids, (int) (T * K), (int) K, self.experts, (int64_t) Ops::kBlob, self.grp_ptr,
                           self.grp_start, self.grp_counts, self.hit_dst, self.hit_slot, cs);
        Ops::quantize_q8_0_scaled(self.mixed, self.hit_xq, self.hit_xs, (int64_t) T * N, cs);
        Ops::moe_grouped_s2(self.grp_ptr, self.grp_start, self.grp_counts, self.hit_dst, self.hit_slot, (int64_t) T * K, (int64_t) T * K, self.hit_xq,
                       self.hit_xs, self.hit_scratch, self.parts, cs);
        }
        dp_stamp<Ops>(8, cs);   // before the join
        if (branch && !Ops::stream_join(cs, self.side)) {
            err = std::string("mtp: the shared expert's branch: ") + Ops::last_error();
            return false;
        }
        for (int t = 0; t < T && !multi; ++t) {
            if (Ops::native_moe_combine_enabled())
                Ops::native_moe_combine(self.parts + (size_t) t * K * N, self.w + t * K, self.shared + t * N, self.y + t * N, N, K, cs);
            else
                Ops::moe_combine(self.parts + (size_t) t * K * N, self.w + t * K, self.shared + t * N, self.y + t * N, N, K, cs);
        }
        if (multi) Ops::native_moe_combine_multi(self.parts, self.w, self.shared, self.y, N, K, T, cs);
        Ops::gr_write_multi(self.R, self.y, self.inj2, gs, self.R, T, cs);   // the T residual writes in one launch
        dp_stamp<Ops>(9, cs);
        // ---- the final mixer and the main model's head: the rows in one fused read (upstream edc592b1; the layers'
        // read without an injection weight); ARCHI_HEAD_MIX_MULTI=0: gr_read per row
        static const bool head_mix_multi_on = md::env_not_zero("ARCHI_HEAD_MIX_MULTI");
        if (head_mix_multi_on && Ops::fused_gr_supported(N, HC, g.hc_lr)) {
            typename Ops::FusedGrArgs fa[Ops::kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = self.R + (size_t) t * HC * N; fa[t].R_out = self.R + (size_t) t * HC * N; fa[t].apply = false;
                fa[t].w_norm = f32(self, "hyper_connection_mixer.hc_norm.weight");
                fa[t].w_down = bf16(self, "hyper_connection_mixer.input_mix_weight_down.weight");
                fa[t].w_up = bf16(self, "hyper_connection_mixer.input_mix_weight_up.weight");
                fa[t].eps = EPS; fa[t].lo = self.lo + t * g.hc_lr; fa[t].rs = self.rs + t * HC; fa[t].mixed = self.sample + t * N;
            }
            Ops::fused_gr_read_multi(fa, T, self.xn, cs);
        } else
        for (int t = 0; t < T; ++t)
            Ops::gr_read(self.R + (size_t) t * HC * N, f32(self, "hyper_connection_mixer.hc_norm.weight"),
                    bf16(self, "hyper_connection_mixer.input_mix_weight_down.weight"),
                    bf16(self, "hyper_connection_mixer.input_mix_weight_up.weight"), nullptr, EPS, gs, self.own_gr,
                    self.sample + t * N, self.dummy_inj, cs);
        dp_stamp<Ops>(10, cs);
        Ops::native_quantize_q8_1(self.sample, self.xq, (int) N, T, cs);
        const bool sub = self.dhead != nullptr;
        const int64_t nv = sub ? self.n_dvocab : self.n_vocab;
        Ops::native_mmvq(self.head->type(), sub ? self.dhead : self.head->weights(), self.xq, self.head_logits, (int) N, (int) nv, T, cs);
        dp_stamp<Ops>(11, cs);
        if (self.coupled_rec) {
            // coupled draft sampling: the target's chain and Philox draw for the row that will verify this draft
            // (counter = this cell + 1, from its step record), penalties over the ring; T == 1 (full layer)
            // Wave 4a MTP x Language Guard: the token before this draft is tok[row[0]] (the round graph) or tok[0] (a chain step), and
            // "ends in Japanese" is looked up on the device (ends_ja_mask_dev; null: the static per-row mask of the parameters)
            const int32_t* prev_row = self.ctx_row_is_step0 ? self.row : nullptr;
            Ops::coupled_draft_sample_ctx(self.head_logits, (int) nv, sub ? self.dvocab : nullptr, sub ? self.dinv : nullptr, (int) self.n_vocab,
                                 self.cparams, self.cring, Ops::kCoupledHistCap, self.coupled_j, step, self.cscratch,
                                 self.ends_ja_mask_dev, self.tok, prev_row, self.out_ids, self.probs, cs);
            dp_stamp<Ops>(12, cs);
            dp_stamp<Ops>(13, cs);
            return true;
        }
        if (self.bias_rec && (self.bias_dev != nullptr || self.ctx_mask_dev != nullptr)) {
            // Phase 26 (R3): biased greedy draft graph reading mapped 4 B bias_scale at run time; Wave 4a: plus the context bias
            // (its own mapped scale), added when the token before the draft ends in Japanese
            const int32_t* prev_row = self.ctx_row_is_step0 ? self.row : nullptr;
            Ops::sample_greedy_prob_map_biased_ctx(self.head_logits, T, (int) nv, sub ? self.dvocab : nullptr,
                                                   self.bias_dev, self.m_bias_scale, self.ctx_mask_dev, self.m_ctx_scale,
                                                   self.ends_ja_mask_dev, self.tok, prev_row, (int) self.n_vocab, self.out_ids,
                                                   self.probs, cs);
            dp_stamp<Ops>(12, cs);
            dp_stamp<Ops>(13, cs);
            return true;
        }
        if (md::m14_mtp_opt() && !top2_env()) {
            // Phase 14 D1: sample_tokens + row_top_prob + map_ids in one launch (the same ids and probability bits)
            Ops::sample_greedy_prob_map(self.head_logits, T, (int) nv, sub ? self.dvocab : nullptr, self.out_ids, self.probs, cs);
            dp_stamp<Ops>(12, cs);
            dp_stamp<Ops>(13, cs);
            return true;
        }
        typename Ops::SamplerParams sp;
        sp.greedy = true;
        sp.temperature = 0.0f;
        Ops::sample_tokens(self.head_logits, T, (int) nv, nullptr, 0, sp, self.out_ids, cs);
        dp_stamp<Ops>(12, cs);
        Ops::row_top_prob(self.head_logits, T, (int) nv, self.out_ids, self.probs, cs);
        if (sub) Ops::map_ids(self.out_ids, self.dvocab, T, cs);
        dp_stamp<Ops>(13, cs);
    } catch (const std::exception& e) {
        err = std::string("mtp: ") + e.what();
        return false;
    }
    return true;
}

template <class Ops>
bool finish_capture(typename Ops::Stream cs, bool ok, typename Ops::Graph*& exec, const char* what, std::string& err) {
    if (!ok) {
        Ops::abandon_capture(cs);
        return false;
    }
    if (!Ops::end_capture(cs, &exec)) {
        err = std::string("mtp: ") + what + " capture: " + Ops::last_error();
        return false;
    }
    Ops::stream_sync(cs);
    return true;
}

template <class Ops, class Tensors>
bool capture_prefill(Self<Ops, Tensors>& self, int T, std::string& err) {
    if (T < 1 || T >= (int) std::size(self.prefill_exec)) { err = "mtp: no prefill graph for " + std::to_string(T) + " rows"; return false; }
    if (self.prefill_exec[T]) return true;
    typename Ops::GraphScope wt_scope("mtp_prefill", T, 0, Ops::mtp_caps());   // P6-2
    if (!Ops::begin_capture(self.cs)) { err = "mtp: begin capture"; return wt_scope.done(false); }
    Ops::copy_i32_from_mapped(self.tok, self.m_tok, T, self.cs);
    Ops::copy_i32_from_mapped(self.step, self.m_step, (int64_t) T * 4, self.cs);
    Ops::copy_i32_from_mapped(self.pos, self.m_pos, (int64_t) T * self.g->n_head, self.cs);
    const bool ok = record_forward(self, T, -1, self.cs, err);   // K/V only, rows [0, T)
    return wt_scope.done(finish_capture<Ops>(self.cs, ok, self.prefill_exec[T], "prefill", err));
}

template <class Ops, class Tensors>
bool capture_prefill_dev(Self<Ops, Tensors>& self, int T, std::string& err) {
    if (T < 1 || T >= (int) std::size(self.prefill_dev_exec)) { err = "mtp: no prefill graph for " + std::to_string(T) + " rows"; return false; }
    if (self.prefill_dev_exec[T]) return true;
    typename Ops::GraphScope wt_scope("mtp_prefill_dev", T, 0, Ops::mtp_caps());   // P6-2
    if (!Ops::begin_capture(self.cs)) { err = "mtp: begin capture"; return wt_scope.done(false); }
    const bool ok = record_forward(self, T, -1, self.cs, err);   // K/V only, rows [0, T); tok_/step_/pos_ filled before launch
    return wt_scope.done(finish_capture<Ops>(self.cs, ok, self.prefill_dev_exec[T], "prefill (device inputs)", err));
}

// ---- Wave 4a: the graphs bake the context-bias pointers (the mask, the JA-ending bitset), so a change recaptures them ----

/// After a biased or coupled graph was captured: the pointers it was captured with.
template <class Ops, class Tensors>
void note_ctx_captured(Self<Ops, Tensors>& self) {
    self.ctx_mask_captured = self.ctx_mask_dev;
    self.ends_ja_captured = self.ends_ja_mask_dev;
}

/// Destroy the biased graphs (and the coupled ones, which read the JA-ending bitset too) captured with other pointers than the
/// current ones; the next draft() recaptures.  Nothing exists to destroy: no work, no stream sync.
template <class Ops, class Tensors>
void drop_stale_ctx_graphs(Self<Ops, Tensors>& self) {
    const bool ends_stale = self.ends_ja_mask_dev != self.ends_ja_captured;
    const bool b_stale = ends_stale || self.bias_dev != self.bias_dev_captured || self.ctx_mask_dev != self.ctx_mask_captured;
    auto any = [](auto& arr) { for (auto* e : arr) if (e) return true; return false; };
    const bool have_b = any(self.round_exec_b) || any(self.step_exec_b), have_c = any(self.round_exec_c) || any(self.step_exec_c);
    if (!((b_stale && have_b) || (ends_stale && have_c))) return;
    if (self.cs) Ops::stream_sync(self.cs);
    if (b_stale) {
        for (auto& e : self.round_exec_b) { if (e) { Ops::graph_destroy(e); e = nullptr; } }
        for (auto& e : self.step_exec_b)  { if (e) { Ops::graph_destroy(e); e = nullptr; } }
    }
    if (ends_stale) {
        for (auto& e : self.round_exec_c) { if (e) { Ops::graph_destroy(e); e = nullptr; } }
        for (auto& e : self.step_exec_c)  { if (e) { Ops::graph_destroy(e); e = nullptr; } }
    }
    self.bias_dev_captured = self.bias_dev;
    self.ctx_mask_captured = self.ctx_mask_dev;
    self.ends_ja_captured = self.ends_ja_mask_dev;
}

/// MtpDrafter::set_draft_ctx_bias.  `h_scale` is what the host reads, `m_scale` what the graphs read (mapped); all null: off.
template <class Ops, class Tensors>
void set_draft_ctx_bias(Self<Ops, Tensors>& self, const uint32_t* d_ctx_mask, const float* h_scale, const float* m_scale,
                        const uint32_t* d_ends_ja_mask) {
    self.ctx_mask_dev = d_ctx_mask;
    self.h_ctx_scale = h_scale;
    self.m_ctx_scale = m_scale;
    self.ends_ja_mask_dev = d_ends_ja_mask;
    drop_stale_ctx_graphs(self);
    if (self.coupled_active && self.h_cparams != nullptr) {
        const float cbs = (d_ctx_mask != nullptr && h_scale != nullptr) ? *h_scale : 0.0f;
        self.h_cparams->ctx_bias_mask = (cbs != 0.0f) ? d_ctx_mask : nullptr;
        self.h_cparams->ctx_bias_scale = cbs;
    }
}

template <class Ops, class Tensors>
bool capture_round(Self<Ops, Tensors>& self, int T, bool coupled, std::string& err, bool biased = false) {
    const bool use_b = !coupled && biased;
    typename Ops::Graph*& exec = coupled ? self.round_exec_c[T] : (use_b ? self.round_exec_b[T] : self.round_exec[T]);
    if (exec) return true;
    typename Ops::GraphScope wt_scope("mtp_round", T, coupled ? 1 : (use_b ? 2 : 0), Ops::mtp_caps());   // P6-2
    const int64_t HCN = self.g->hc * self.g->n_embd;
    dp_prepare<Ops>(0);
    if (!Ops::begin_capture(self.cs)) { err = "mtp: begin capture"; return wt_scope.done(false); }
    dp_stamp<Ops>(0, self.cs);
    bool ok = true;
    // coupled: the request's chain and the penalty history's base, for this round's drafts
    if (coupled) Ops::coupled_draft_stage(self.m_cparams, self.m_chist, self.cparams, self.cring, Ops::kCoupledHistCap, self.cs);
    const int ra = 2 * self.max_t - 1;
    const int64_t NH = self.g->n_head;
    // the round's small inputs in one launch (upstream 4a5713fb), row a's cell (step row ra) among them; the window's
    // residuals keep a launch of their own, a work-item a word (in the one launch they took twice as long on CUDA)
    const int64_t sa = (int64_t) ra * 4, pa = ra * NH;
    const typename Ops::MappedCopy in[6] = {{self.tok, self.m_tok, T}, {self.step, self.m_step, (int64_t) 2 * T * 4}, {self.pos, self.m_pos, NH * 2 * T},
                              {self.row, self.m_row, 2}, {self.step + sa, self.m_step + sa, 4}, {self.pos + pa, self.m_pos + pa, NH}};
    Ops::copy_from_mapped_multi(in, 6, self.cs);
    Ops::copy_from_mapped(self.Rin, self.window_R, T * HCN, self.cs);
    dp_stamp<Ops>(1, self.cs);
    // the catch-up: the layer's front for the window's T cells (their K/V), then its rest for row a only, on row
    // a's intermediates copied to row 0, at the cell the host staged in step row 2*max_t - 1 (upstream ca833116: the
    // full layer for row a ran its front again); the draft chain is one graph per step (`capture_step`) so the host
    // can stop it when a draft is unlikely
    ok = record_forward(self, T, -1, self.cs, err);
    if (ok && T > 1) {
        Ops::copy_row_to_first(self.row, self.R, HCN, self.inj, self.g->hc, self.mixed, self.g->n_embd, self.cs);
        Ops::native_quantize_q8_1(self.mixed, self.xq, (int) self.g->n_embd, 1, self.cs);
    }
    if (ok) {
        self.coupled_rec = coupled;
        self.bias_rec = use_b;
        self.coupled_j = 0;
        self.ctx_row_is_step0 = true;   // the round's draft follows tok[row[0]] (the accepted row)
        ok = record_forward(self, 1, ra, self.cs, err, /*rest_only=*/true);
        self.ctx_row_is_step0 = false;
        self.coupled_rec = false;
        self.bias_rec = false;
    }
    if (ok) Ops::mtp_select(self.R, HCN, self.out_ids, self.row + 1, self.Rin, self.tok, self.m_out, 0, self.cs, self.probs, self.m_prob);
    if (ok && self.force_on && !coupled) Ops::force_token(self.tok, self.m_force, 0, self.cs);   // chain_launch: step 1's input
    if (ok) dp_stamp<Ops>(14, self.cs);
    g_dp_base = -1;
    const bool done = finish_capture<Ops>(self.cs, ok, exec, coupled ? "round (coupled)" : (use_b ? "round (biased)" : "round"), err);
    if (done && use_b) self.bias_dev_captured = self.bias_dev;
    if (done && (use_b || coupled)) note_ctx_captured(self);
    return wt_scope.done(done);
}

// Chain step j (1..max_t-2): one row at the cell staged in step row `max_t + j - 1`, from the previous step's
// residual and token (left in Rin_[0] / tok_[0] by mtp_select); draft j and its probability to the mapped outputs.
template <class Ops, class Tensors>
bool capture_step(Self<Ops, Tensors>& self, int j, bool coupled, std::string& err, bool biased = false) {
    const bool use_b = !coupled && biased;
    typename Ops::Graph*& exec = coupled ? self.step_exec_c[j] : (use_b ? self.step_exec_b[j] : self.step_exec[j]);
    if (exec) return true;
    typename Ops::GraphScope wt_scope("mtp_step", j, coupled ? 1 : (use_b ? 2 : 0), Ops::mtp_caps());   // P6-2
    const int64_t HCN = self.g->hc * self.g->n_embd;
    const int row = self.max_t + j - 1;
    dp_prepare<Ops>((1 + j) * kDpN);
    if (!Ops::begin_capture(self.cs)) { err = "mtp: begin capture"; return wt_scope.done(false); }
    dp_stamp<Ops>(0, self.cs);
    const int64_t sr = (int64_t) row * 4, pr = (int64_t) row * self.g->n_head;
    const typename Ops::MappedCopy in[2] = {{self.step + sr, self.m_step + sr, 4}, {self.pos + pr, self.m_pos + pr, self.g->n_head}};
    Ops::copy_from_mapped_multi(in, 2, self.cs);
    dp_stamp<Ops>(1, self.cs);
    self.coupled_rec = coupled;
    self.bias_rec = use_b;
    self.coupled_j = j;
    self.ctx_row_is_step0 = false;   // a chain step's draft follows tok[0] (the previous step's token, left by mtp_select)
    bool ok = record_forward(self, 1, row, self.cs, err);
    self.coupled_rec = false;
    self.bias_rec = false;
    if (ok) Ops::mtp_select(self.R, HCN, self.out_ids, self.row + 1, self.Rin, self.tok, self.m_out, j, self.cs, self.probs, self.m_prob);
    if (ok && self.force_on && !coupled) Ops::force_token(self.tok, self.m_force, j, self.cs);   // chain_launch: step j+1's input
    if (ok) dp_stamp<Ops>(14, self.cs);
    g_dp_base = -1;
    const bool done = finish_capture<Ops>(self.cs, ok, exec, coupled ? "step (coupled)" : (use_b ? "step (biased)" : "step"), err);
    if (done && use_b) self.bias_dev_captured = self.bias_dev;
    if (done && (use_b || coupled)) note_ctx_captured(self);
    return wt_scope.done(done);
}

template <class Ops, class Tensors>
void kv_restore(Self<Ops, Tensors>& self, int64_t upto) {
    const typename Ops::OnDevice on_device(self.device);
    if (self.st.kv_mode != 2 || upto <= 0) return;
    // the ring's blocks below `upto`, from the host copy: a checkpoint resume may have left later cells in them
    const typename Ops::QsaShapes s = Ops::shapes_of(*self.g);
    const int64_t b1 = (upto + s.page_size - 1) / s.page_size, b0 = std::max<int64_t>(0, b1 - self.st.n_slots);
    Ops::kv_ring_restore(Ops::qsa_attn_pools(self.st), self.st.host, Ops::qsa_kv_format(self.st), b0, b1, self.st.n_slots, s, self.cs);
    Ops::stream_sync(self.cs);
}

template <class Ops, class Tensors>
bool idle(Self<Ops, Tensors>& self, std::string& err) {
    const typename Ops::OnDevice on_device(self.device);
    if (self.cs && !Ops::stream_sync(self.cs)) {
        err = std::string("mtp: its stream failed: ") + Ops::last_error();
        return false;
    }
    return true;
}

template <class Ops, class Tensors>
bool prepare_prefill(Self<Ops, Tensors>& self, std::string& err) {
    const typename Ops::OnDevice on_device(self.device);
    const int64_t per_row = 1 + 4 + self.g->n_head;
    if (self.pf_cap < (int64_t) self.max_t * per_row) {
        if (self.pf_dev) Ops::free(self.pf_dev);
        self.pf_dev = nullptr;
        self.pf_cap = 0;
        if (!Ops::alloc_device((void**) &self.pf_dev, (size_t) (self.max_t * per_row) * sizeof(int32_t))) {
            err = "mtp prefill: the input records do not fit";
            return false;
        }
        self.pf_cap = self.max_t * per_row;
    }
    for (int T = 1; T <= self.max_t; ++T)
        if (!capture_prefill_dev(self, T, err)) return false;
    return true;
}

/// Wave 5a (P0-3): Warm up all MTP SYCL kernels eagerly BEFORE any graph finalization, and pause the background
/// kernel-preload thread so IGC / Level Zero module builds never contend with `graph.finalize()` on cold JIT
/// (`SYCL_CACHE_PERSISTENT=0`).  Restores the drafter KV state to clean zeros afterwards.
template <class Ops, class Tensors>
bool warmup_cold_jit(Self<Ops, Tensors>& self, std::string& err) {
    static const bool enabled = md::env_not_zero("ARCHI_Q4_MTP_COLD_JIT_WARMUP");
    if (!enabled || self.g == nullptr || self.cs == nullptr) return true;
    const typename Ops::OnDevice on_device(self.device);
    // Stop background kernel preload so it cannot race with IGC during MTP compilation / graph finalization.
    Ops::stop_preload();
    const int64_t NHp = self.g->n_head;
    const int64_t HCN = self.g->hc * self.g->n_embd;
    const int64_t need = md::prefill_record_ints(1, NHp);
    std::vector<int32_t> rec((size_t) need, 0);
    const int32_t dummy_tok = 0;
    md::build_prefill_records(rec.data(), 1, NHp, 0, &dummy_tok);
    const bool ok_stage =
        Ops::copy_async(self.tok, rec.data(), sizeof(int32_t), self.cs) &&
        Ops::copy_async(self.step, rec.data() + 1, 4 * sizeof(int32_t), self.cs) &&
        Ops::copy_async(self.pos, rec.data() + 5, (size_t) NHp * sizeof(int32_t), self.cs) &&
        Ops::memset(self.Rin, 0, (size_t) HCN * sizeof(float));
    if (!ok_stage) {
        err = "mtp warmup: staging zero inputs failed";
        return false;
    }
    // 1. Eager front pass (attention + KV append) and eager rest pass (MoE + shared + head + greedy sample) so
    // every MTP kernel bundle is JIT-compiled outside SYCL Graph finalization.
    std::string e;
    bool ok = record_forward(self, 1, -1, self.cs, e);
    if (ok) ok = record_forward(self, 1, 0, self.cs, e, /*rest_only=*/true);
    (void) Ops::stream_sync(self.cs);
    // Reset KV cache written at cell 0 by the dummy warmup so prompt state is bit-identical to cold start.
    Ops::qsa_state_zero(self.st, *self.g, self.cs);
    (void) Ops::stream_sync(self.cs);
    if (!ok) {
        err = e.empty() ? "mtp warmup: eager forward failed" : e;
        return false;
    }
    // 2. Optional pre-capture of common prefill graphs (opt-in via ARCHI_Q4_MTP_WARMUP_CAPTURE=1).
    // Step 1 already JIT-compiled all MTP SYCL kernels outside graph finalization and stopped preload_kernels();
    // deferring prefill_dev_exec capture avoids ~171 MiB startup graph VRAM overhead and ~1.5 s boot latency.
    static const bool precapture = [] {
        const char* e = archi::env::get("ARCHI_Q4_MTP_WARMUP_CAPTURE");
        return e != nullptr && std::strtol(e, nullptr, 10) != 0;
    }();
    if (precapture) {
        for (int T : {1, self.max_t}) {
            if (T < 1 || T >= (int) std::size(self.prefill_dev_exec) || self.prefill_dev_exec[T]) continue;
            std::string cap_err;
            if (!capture_prefill_dev(self, T, cap_err)) {
                std::fprintf(stderr, "architec mtp: warmup prefill_dev capture T=%d deferred (%s)\n", T, cap_err.c_str());
            }
        }
    }
    return true;
}

template <class Ops, class Tensors>
bool prefill(Self<Ops, Tensors>& self, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0,
             std::string& err, bool sync) {
    const typename Ops::OnDevice on_device(self.device);
    const Clock::time_point t0 = Clock::now();
    const int64_t HCN = self.g->hc * self.g->n_embd;
    // cells the window can never reach again need no K/V
    const int64_t skip_below = first_needed(self);
    // E-4: every group's token / step / position records uploaded at once; each group is then device copies and a
    // graph on the one stream, with a single sync at the end (a group of <= max_t rows used to be staged in mapped
    // memory and synced before the next: ~5,500 host round trips on a 32K prompt).  The same work in the same
    // order.  ARCHI_MTP_PREFILL_SYNC=1 keeps the old loop, =0 forces E-4.
    // HIP defaults to the old loop: on gfx1201 / ROCm 7.2.4 the E-4 queue (a graph launch and four device copies per
    // group, no sync) sometimes never completes - R9700, full IQ3_XXS, --kv-resident 32768: E-4 hung in the first round
    // on 2 of 2 tries, the old loop ran 30 of 30 rounds clean, prompt speed unchanged.
#if defined(ARCHI_USE_HIP)
    constexpr bool kSyncDefault = true;
#else
    constexpr bool kSyncDefault = false;
#endif
    static const bool per_group_sync = md::env_flag_or("ARCHI_MTP_PREFILL_SYNC", kSyncDefault);
    const int64_t NHp = self.g->n_head;
    if (!per_group_sync && n > 0) {
        const int64_t need = md::prefill_record_ints(n, NHp);
        if (self.pf_cap < need) {
            if (self.pf_dev) Ops::free(self.pf_dev);
            self.pf_dev = nullptr;
            self.pf_cap = 0;
            if (!Ops::alloc_device((void**) &self.pf_dev, (size_t) need * sizeof(int32_t))) {
                err = "mtp prefill: the input records do not fit";
                return false;
            }
            self.pf_cap = need;
        }
        // the records go up from pinned memory (upstream #1996): with !sync this returns before the copy has read
        // them, and a pageable vector would be gone by then.  Without pinned memory, the copy is waited for.
        if (self.pf_host != nullptr && self.pf_ev != nullptr && !Ops::event_sync(self.pf_ev)) {   // the last copy read it
            err = std::string("mtp prefill: ") + Ops::last_error();
            return false;
        }
        if (self.pf_host_cap < need) {
            if (self.pf_host) Ops::free(self.pf_host);
            self.pf_host = nullptr;
            self.pf_host_cap = 0;
            if (Ops::alloc_host(&self.pf_host, (size_t) need * sizeof(int32_t))) self.pf_host_cap = need;
            else self.pf_host = nullptr;
        }
        if (self.pf_host != nullptr && self.pf_ev == nullptr && !Ops::event_create(&self.pf_ev)) self.pf_ev = nullptr;
        const bool pinned = self.pf_host != nullptr && self.pf_ev != nullptr;
        std::vector<int32_t> rec(pinned ? 0 : (size_t) need);
        int32_t* tk = pinned ? self.pf_host : rec.data();
        md::build_prefill_records(tk, n, NHp, cell0, next_tokens);
        if (!Ops::copy_async(self.pf_dev, tk, (size_t) need * sizeof(int32_t), self.cs) ||
            !(pinned ? Ops::event_record(self.pf_ev, self.cs) : Ops::stream_sync(self.cs))) {
            err = "mtp prefill: the input records upload failed";
            return false;
        }
        static const bool eager_fallback_on = md::env_not_zero("ARCHI_Q4_MTP_EAGER_FALLBACK");
        struct Drv {
            Self<Ops, Tensors>& m;
            const float* R_rows;
            int64_t HCN, NHp, n;
            bool allow_eager;
            bool eager_warned = false;
            std::string eager_err;
            bool capture_dev(int T, std::string& e) {
                if (capture_prefill_dev(m, T, e)) return true;
                if (!allow_eager) return false;
                if (!eager_warned) {
                    eager_warned = true;
                    std::fprintf(stderr, "architec mtp: prefill capture T=%d failed (%s); falling back to eager execution\n",
                                 T, e.c_str());
                }
                e.clear();
                return true;   // launch_dev runs eager record_forward when prefill_dev_exec[T] is null
            }
            bool launch_dev(int64_t c, int T) {
                const int32_t* d_tk = m.pf_dev;
                const int32_t* d_stp = d_tk + n;
                const int32_t* d_ps = d_stp + 4 * n;
                if (!(Ops::copy_async(m.tok, d_tk + c, (size_t) T * 4, m.cs) &&
                      Ops::copy_async(m.step, d_stp + c * 4, (size_t) T * 16, m.cs) &&
                      Ops::copy_async(m.pos, d_ps + c * NHp, (size_t) (T * NHp) * 4, m.cs) &&
                      Ops::copy_async(m.Rin, R_rows + (size_t) c * HCN, (size_t) T * HCN * sizeof(float), m.cs)))
                    return false;
                if (m.prefill_dev_exec[T] != nullptr)
                    return Ops::graph_launch(m.prefill_dev_exec[T], m.cs);
                return record_forward(m, T, -1, m.cs, eager_err);
            }
            const char* last_error() { return !eager_err.empty() ? eager_err.c_str() : Ops::last_error(); }
        } ops{self, R_rows, HCN, NHp, n, eager_fallback_on};
        if (!md::prefill_groups_dev(ops, n, cell0, self.max_t, skip_below, err)) return false;
        // !sync: the caller orders on stream(); the records are staged
        if (sync && !Ops::stream_sync(self.cs)) {
            err = std::string("mtp prefill: ") + Ops::last_error();
            return false;
        }
        self.ms_prefill += ms_since(t0);
        return true;
    }
    struct Drv {
        Self<Ops, Tensors>& m;
        const float* R_rows;
        int64_t HCN;
        bool capture(int T, std::string& e) { return capture_prefill(m, T, e); }
        bool launch_sync(int64_t c, int T) {
            return Ops::copy_async(m.Rin, R_rows + (size_t) c * HCN, (size_t) T * HCN * sizeof(float), m.cs) &&
                   Ops::graph_launch(m.prefill_exec[T], m.cs) && Ops::stream_sync(m.cs);
        }
        const char* last_error() { return Ops::last_error(); }
    } ops{self, R_rows, HCN};
    if (!md::prefill_groups_staged(ops, self.h_tok, self.h_step, self.h_pos, NHp, next_tokens, n, cell0, self.max_t, skip_below, err))
        return false;
    self.ms_prefill += ms_since(t0);
    return true;
}

template <class Ops, class Tensors>
bool stage_source_R(Self<Ops, Tensors>& self, int T, std::string& err) {
    if (self.src_R == nullptr || self.src_R == self.window_R) return true;
    if (!Ops::copy_async((void*) self.window_R, self.src_R, (size_t) T * (size_t) (self.g->hc * self.g->n_embd) * sizeof(float),
                                 self.cs)) {
        err = "mtp: staging the window's residual rows failed";
        return false;
    }
    return true;
}

template <class Ops, class Tensors>
bool draft(Self<Ops, Tensors>& self, int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err,
           float* probs, const std::function<bool(int, const float*)>& more, int* n_drafts) {
    const typename Ops::OnDevice on_device(self.device);
    if (T < 1 || T > self.max_t || a < 0 || a >= T) { err = "mtp: draft arguments out of range"; return false; }
    if (self.chain_live) { err = "mtp: a pipelined chain is still in flight"; return false; }
    // the round runs for the cells up to the accepted row a (T = a + 1): the K/V of the rejected rows is not caught
    // up - no later read reaches a cell past the one being drafted and the next round writes it first
    if (!mtp_catchup_all()) T = a + 1;
    const bool cp = self.coupled_active;   // coupled draft sampling for this request: its own graphs
    const float cur_bs = (self.bias_dev != nullptr) ? (self.h_bias_scale != nullptr ? *self.h_bias_scale : 1.0f) : 0.0f;
    // Wave 4a MTP x Language Guard: the context bias (0 = off) as the host sees it now
    const float cur_cbs = (self.ctx_mask_dev != nullptr && self.h_ctx_scale != nullptr) ? *self.h_ctx_scale : 0.0f;
    if (cp && self.h_cparams != nullptr) {
        self.h_cparams->logit_bias = (cur_bs != 0.0f) ? self.bias_dev : nullptr;
        self.h_cparams->bias_scale = cur_bs;
        self.h_cparams->ctx_bias_mask = (cur_cbs != 0.0f) ? self.ctx_mask_dev : nullptr;
        self.h_cparams->ctx_bias_scale = cur_cbs;
    }
    const bool use_b = !cp && ((self.bias_dev != nullptr && self.m_bias_scale != nullptr && cur_bs != 0.0f) ||
                               (self.ctx_mask_dev != nullptr && self.m_ctx_scale != nullptr && self.ends_ja_mask_dev != nullptr &&
                                cur_cbs != 0.0f));
    drop_stale_ctx_graphs(self);   // graphs captured with other bias / mask pointers are recaptured below
    if (!capture_round(self, T, cp, err, use_b)) return false;
    // Draft j writes its K/V at cell p + a + j, and the K/V ends at max_cells (its page table has no page past it):
    // near the context's end the round drafts only the cells that exist
    const int max_steps = (int) std::min<int64_t>(std::min(self.max_t - 1, self.max_drafts), self.st.max_cells - (p + a));
    for (int j = 1; j < max_steps; ++j)
        if (!capture_step(self, j, cp, err, use_b)) return false;
    const Clock::time_point t0 = Clock::now();
    md::stage_round_rows(self.h_tok, self.h_step, self.h_pos, self.g->n_head, tokens, T, max_steps, self.max_t,
                         [&](int j) { return Ops::coupled_draft_cell(p, a, j); }, p);
    for (int j = 0; j < self.max_t - 1; ++j) ((volatile int32_t*) self.h_out)[j] = -1;   // mtp_select writes each token last
    self.h_row[0] = a;
    self.h_row[1] = 0;
    if (self.h_force != nullptr) for (int j = 0; j < 16; ++j) self.h_force[j] = -1;   // the forcing kernels: no-ops here
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!stage_source_R(self, T, err)) return false;
    // The next verify window's PLE rows are read while the GPU drafts (upstream a36be1db): its first token is tokens[a],
    // the drafts follow; the window's gather_batch takes them when they are its rows.
    struct Drv {
        Self<Ops, Tensors>& m;
        int T;
        bool cp, use_b, do_ple;
        int32_t ple_prev[2];
        bool launch_round() { return Ops::graph_launch(cp ? m.round_exec_c[T] : (use_b ? m.round_exec_b[T] : m.round_exec[T]), m.cs); }
        bool launch_step(int j) { return Ops::graph_launch(cp ? m.step_exec_c[j] : (use_b ? m.step_exec_b[j] : m.step_exec[j]), m.cs); }
        void idle() { (void) Ops::stream_idle(m.cs); }
        md::State stream_state() { return to_state<Ops>(Ops::stream_status(m.cs)); }
        bool sync() { return Ops::stream_sync(m.cs); }
        void prefetch(int32_t tok) {
            if (!do_ple || tok < 0) return;
            uint32_t rows16[Ops::PLE_N_HEADS];
            Ops::ngram_rows(&tok, ple_prev, 1, m.ss->ple.consts, rows16);
            ple_prev[0] = ple_prev[1];
            ple_prev[1] = tok;
            m.ss->ple.table->prefetch_rows(rows16);
        }
        void progress() { Ops::progress_at("mtp draft: waiting for the GPU"); }   // upstream #2065: a stall here read as the verify window before it
        void record_top2(int j) { archi_own::mtp_exec_b70::record_top2(m, j); }
        void after_sync(int n) {   // the round's and steps' stamps (diagnostic: a host copy after the sync)
            if (!draft_profile_env<Ops>() || g_dp_buf == nullptr) return;
            unsigned long long h[md::kDpGraphs * kDpN];
            Ops::copy(h, g_dp_buf, sizeof h);
            md::dp_record_round(h, n, g_dp);
        }
        const char* last_error() { return Ops::last_error(); }
    };
    const bool do_ple = self.ss != nullptr && self.ss->ple.ready() && self.ss->ple.table != nullptr;
    Drv ops{self, T, cp, use_b, do_ple, {do_ple ? self.ss->ple_prev[0] : 0, do_ple ? self.ss->ple_prev[1] : 0}};
    float pl[Ops::kVerifyMaxT];   // the drafts' probabilities for `more`, where the caller keeps none
    md::DraftRun run;
    run.h_out = (volatile int32_t*) self.h_out;
    run.h_prob = (volatile float*) self.h_prob;
    run.tokens = tokens;
    run.max_steps = max_steps;
    run.max_t = self.max_t;
    run.a = a;
    run.drafts = drafts;
    run.probs = probs;
    run.pr = probs != nullptr ? probs : pl;
    run.timing = draft_step_timing_env();
    run.top2 = top2_env();
    // Phase 14 D1: the last graph's final kernel is mtp_select (h_out last) on the in-order m.cs; skip the closing sync only
    // when no other kernel follows it or runs beside it: no side branch, no force_token (reads mapped h_force the next
    // draft rewrites), no coupled graph (mapped params), no stage profile (host copy after the sync)
    // Wave 4a D1-1: a biased graph (bias scale read from mapped memory inside the graph) closes like the plain one: its last kernel
    // is still mtp_select, in order on m.cs
    run.skip_final_sync = md::m14_mtp_opt() && !(mtp_shared_branch_on() && self.side != nullptr) && !self.force_on && !cp &&
                          !draft_profile_env<Ops>();
    int n = 0;
    if (!md::run_draft_chain(ops, run, more, g_dss, t0, err, n)) return false;
    if (n >= 0 && n < 8) {
        static std::atomic<int64_t> s_evict_k_hist[8]{};
        s_evict_k_hist[n].fetch_add(1, std::memory_order_relaxed);
    }
    if (n_drafts) *n_drafts = n;
    self.ms_draft += ms_since(t0);
    ++self.rounds;
    return true;
}

template <class Ops, class Tensors>
bool prepare_chain(Self<Ops, Tensors>& self, std::string& err) {
    const typename Ops::OnDevice on_device(self.device);
    if (!self.force_on || self.h_force == nullptr) { err = "mtp: chains need set_force_capture before load"; return false; }
    for (int T = 1; T <= self.max_t; ++T)
        if (!capture_round(self, T, false, err)) return false;
    for (int j = 1; j <= self.max_t - 2; ++j)
        if (!capture_step(self, j, false, err)) return false;
    if (self.ev_chain == nullptr && !Ops::event_create(&self.ev_chain)) {
        err = "mtp: event creation failed";
        return false;
    }
    for (typename Ops::Event*& e : self.ev_step)
        if (e == nullptr && !Ops::event_create(&e)) {
            err = "mtp: event creation failed";
            return false;
        }
    return true;
}

template <class Ops, class Tensors>
bool chain_launch(Self<Ops, Tensors>& self, int T, const int32_t* tokens, int64_t p, int a, const int32_t* force,
                  int n_force, int n_out, int n_early, std::string& err) {
    const typename Ops::OnDevice on_device(self.device);
    if (self.chain_live) { err = "mtp: a chain is already in flight"; return false; }
    if (!self.force_on || self.ev_chain == nullptr) { err = "mtp: chains need prepare_chain"; return false; }
    if (!md::chain_args_ok(T, a, n_out, n_force, self.max_t)) { err = "mtp: chain arguments out of range"; return false; }
    if (!mtp_catchup_all()) T = a + 1;   // as draft(): the catch-up up to the accepted row
    if (self.round_exec[T] == nullptr) { err = "mtp: chain graphs not prepared"; return false; }
    for (int j = 1; j < n_out; ++j)
        if (self.step_exec[j] == nullptr) { err = "mtp: chain graphs not prepared"; return false; }
    const Clock::time_point t0 = Clock::now();
    // every step's cell, staged at once
    md::stage_round_rows(self.h_tok, self.h_step, self.h_pos, self.g->n_head, tokens, T, n_out, self.max_t, [&](int j) { return p + a + j; }, p);
    md::stage_forced(self.h_force, force, n_force);
    self.h_row[0] = a;
    self.h_row[1] = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!stage_source_R(self, T, err)) return false;
    struct Drv {
        Self<Ops, Tensors>& m;
        bool launch_round(int T) { return Ops::graph_launch(m.round_exec[T], m.cs); }
        bool launch_step(int j) { return Ops::graph_launch(m.step_exec[j], m.cs); }
        bool record_step_event(int j) { return Ops::event_record(m.ev_step[j], m.cs); }
        bool record_chain_event() { return Ops::event_record(m.ev_chain, m.cs); }
        const char* last_error() { return Ops::last_error(); }
    } ops{self};
    if (!md::launch_chain(ops, T, n_out, n_early, self.chain_early, err)) return false;
    self.steps_seen = 0;
    self.chain_live = true;
    self.chain_n = n_out;
    self.ms_draft += ms_since(t0);
    ++self.rounds;
    return true;
}

template <class Ops, class Tensors>
int chain_outputs_ready(Self<Ops, Tensors>& self, std::string& err) {
    if (!self.chain_live) return self.chain_n;
    const typename Ops::OnDevice on_device(self.device);
    struct Drv {
        Self<Ops, Tensors>& m;
        md::State step_state(int j) { return to_state<Ops>(Ops::event_status(m.ev_step[j])); }
        const char* last_error() { return Ops::last_error(); }
    } ops{self};
    return md::chain_outputs_ready(md::ChainRefs{self.chain_live, self.chain_n, self.chain_early, self.steps_seen, self.chain_tok, self.chain_prob}, ops,
                                   (volatile int32_t*) self.h_out, (volatile float*) self.h_prob, err);
}

template <class Ops, class Tensors>
int chain_poll(Self<Ops, Tensors>& self, std::string& err) {
    if (!self.chain_live) return 1;
    const typename Ops::OnDevice on_device(self.device);
    struct Drv {
        Self<Ops, Tensors>& m;
        md::State chain_state() { return to_state<Ops>(Ops::event_status(m.ev_chain)); }
        const char* last_error() { return Ops::last_error(); }
    } ops{self};
    return md::chain_poll(md::ChainRefs{self.chain_live, self.chain_n, self.chain_early, self.steps_seen, self.chain_tok, self.chain_prob}, ops,
                          (volatile int32_t*) self.h_out, (volatile float*) self.h_prob, err);
}

template <class Ops, class Tensors>
bool draft_first(Self<Ops, Tensors>& self, int T, const float* R_row, int32_t token, int64_t cell, int32_t* drafts,
                 std::string& err, float* probs, const std::function<bool(int, const float*)>& more, int* n_drafts) {
    const typename Ops::OnDevice on_device(self.device);
    // row 0 is the real pair; rows 1.. repeat it and only write cells the next round overwrites
    const int64_t HCN = self.g->hc * self.g->n_embd;
    for (int t = 0; t < T; ++t)
        if (!Ops::copy((void*) (self.window_R + (size_t) t * HCN), R_row, (size_t) HCN * sizeof(float))) {
            err = "mtp: staging the first residual failed";
            return false;
        }
    std::vector<int32_t> toks((size_t) T, token);
    return draft(self, T, toks.data(), cell, 0, drafts, err, probs, more, n_drafts);
}

}  // namespace archi_own::mtp_exec_b70
