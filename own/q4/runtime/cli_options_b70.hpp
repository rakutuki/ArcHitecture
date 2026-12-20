// Origin: own (ArcHitecture)
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-License-Identifier: MIT
// Q4 derivative of own/runtime/cli_options_b70.hpp for Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr 256, 256 experts / top-8, 40 layers = 30 GDN + 10 QSA,
// 16 query heads / 2 KV heads x 256, GDN 16/32 x 128).  Only the includes, the geometry and the Q4 wiring differ; see own/q4/tools/derive_b3.py.
// Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
//
// own/runtime/cli_options_b70.hpp - ArcHitecture M7-2 (Track B4): the command line of `strata generate`, split out of
// src/program/generate.cpp.  Header only, C++20, standard library plus runtime/serve_protocol_b70.hpp; no GPU, no strata/
// header, no exit(): every function is a pure function of its arguments (apart from the two optional ParseHooks, which
// stand in for the two calls into engine code the original option loop made, and the std::getenv of the coupled-draft
// default).
//
//   * Options          the option struct, field for field and default for default the one generate.cpp had.  Its layout
//                      does not depend on any build macro (ARCHI_BUILD_PLAIN_MODELS, ARCHI_MULTI_GPU, ...).
//   * print_usage      the help text, byte for byte (default stream: stderr, where usage() always wrote it).
//   * scan_early_args  the --version / --gpu / --hw-bench / --kernel-bench scan that must run before any GPU is touched;
//                      the caller performs the actions (print the version, set ARCHI_GPU_PCI, run the bench).
//   * parse_cli_args   the option loop: same options, same order of evaluation, last one wins, same messages, same exit
//                      codes (0 for --help, 2 for every error); returns a ParseResult instead of exiting.
#pragma once

#include "serve_protocol_b70.hpp"
#include "../../runtime/env_b70.hpp"
#include "q4_ephemeral_q4.hpp"
#include "../weights/loop_sidecar_q4.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace archi_own::cli {

/// strata::kernels::cpu::ExpertPool::kMaxTasks (pool.hpp): the largest --pool-tasks
inline constexpr int kMaxPoolTasks = 4096;

/// strata::core::coupled_draft_env()'s start value: ARCHI_SPEC_COUPLED set, non-empty and not "0"
inline bool coupled_draft_env_default() {
    return archi::env::is_on("ARCHI_SPEC_COUPLED");
}

struct Options {
    std::string pack = "pack/full";
    std::vector<int64_t> tokens;      // the prompt, PRE-TOKENIZED
    int64_t max_new = 16;
    int64_t max_context = 4096;
    /// The context extension (rope scaling, rope_scaling.hpp; upstream #84): one process configuration, set once before
    /// session_init builds the rope table and captures the kernels (K sits in the cache after RoPE, so one run takes one
    /// scaling).  An explicit flag wins over the model file's rope keys over the defaults; `none` and `1` are explicit.
    std::string rope_scaling;           ///< --rope-scaling none|linear|yarn; empty = the flag is absent
    double rope_scale = 0;              ///< --rope-scale F; 0 = absent (the model file's, else 1 = off)
    double rope_freq_base = 0;          ///< --rope-freq-base N; 0 = the model's (1e7)
    double rope_freq_scale = 0;         ///< --rope-freq-scale F; 0 = 1/--rope-scale
    double yarn_orig_ctx = 0;           ///< --yarn-orig-ctx N; 0 = the model's, else 262144
    double yarn_ext_factor = -1.0;      ///< --yarn-ext-factor F; < 0 = auto (1 for yarn, 0 otherwise)
    double yarn_attn_factor = 1.0;      ///< --yarn-attn-factor F
    double yarn_beta_fast = 32.0;       ///< --yarn-beta-fast F
    double yarn_beta_slow = 1.0;        ///< --yarn-beta-slow F
    bool greedy = true;
    uint64_t seed = 0;
    int top_k = 20;
    float top_p = 0.95f;
    float top_nsigma = -1.0f;         ///< --top-nsigma N / ARCHI_TOP_NSIGMA: Top-n-sigma cut (<= 0: off)
    float temperature = 1.0f;
    std::string dump_logits;          // one line of logits per generated position
    int64_t logits_stride = 1;        // storage selection; all prompt tokens remain conditioned
    /// **THE RESIDUAL, SO THE HEAD CAN BE CHECKED WITHOUT THE LAYERS.**
    ///
    /// C1 fails (LEDGER L116) and the pipeline is `embed -> 48 layers -> head`.  Dumping `R` splits it in half:
    /// the head is one norm, two bf16 projections and one 794 MB GEMV, all of which can be recomputed in Python
    /// from the manifest.  If Python agrees with the engine on the same `R`, the head is right and the layers
    /// are wrong; if it disagrees, the head is wrong.  Nothing else in the engine can be split that cheaply.
    std::string ple_gguf;              // the ORIGINAL second GGUF shard: the PLE table is not in the pack
    bool no_ple = false;              // explicit diagnostic ablation; never a normal inference default
    bool stream_token = false;        // R2.6 experiment: ordered work on the session stream
    bool check_logits = false;        // optional full-vocabulary finite scan
    bool gr_fp32_activations = false;  // pinned CUDA single-token BF16 activation contract
    bool gr_native_mmvf = false;       // pinned projection reduction tree as well as FP32 inputs
    bool native_bf16 = false;          // SSM gates, router and indexer projections only
    bool native_bf16_extra = false;    // PLE value and shared expert scalar gate
    bool native_ple_key = false;       // unchanged Q2_0 key and CUDA Q8_1 activations
    bool native_moe_combine = false;   // pinned fused CUDA weighted reduction
    bool native_gdn = false;          // pinned CUDA recurrence and preprocessing
    bool native_flash_attn_short = false; // diagnostic pinned attention, context <=256
    bool native_qsa_indexer = false;  // pinned F16 key cache and F32 pooling
    bool native_qsa = false;          // pinned F32 QSA norms and gate
    bool native_rope = false;         // pinned text-only CUDA rotary arithmetic
    bool native_ple_postops = false;  // pinned PLE postprojection arithmetic
    bool native_router = false;       // pinned fused 512-expert top-10 router
    bool cpu_oracle_q8_0 = false;      // pinned x86 activation scales/codes at both expert stages
    std::string native_head_gguf;      // native output.weight experiment; same model shard as the pack
    std::vector<std::string> native_dense_gguf; // repeat for native GDN/QSA projection shards
    /// Plan v0.3 P1: the whole native arithmetic set as ONE switch (model shard 1). It enables exactly the
    /// combination recorded in bench/results/2026-09-23-attention-ple plus the native indexer, and never the
    /// <=256-token attention adapter. It becomes the default once P0 shows it is not slower.
    std::string native_preset;
    /// Plan v0.3 P2: how the n-gram table is read. Direct (default) = unbuffered SSD reads, table never in RAM.
    std::string ple_io = "direct";
    bool ple_io_explicit = false;      ///< --ple-io was given: the engine only warns when direct measures slow
    /// The token embedding from this GGUF instead of --native's (tools/embd_bf16_pack.py: BF16 as shipped)
    std::string embd_gguf;
    int64_t ple_row_cache = 1 << 20;   ///< bounded row cache (rows of 90 B); 0 disables
    int ple_inflight = 256;   // slots for the reads queued to DirectFile's threads: more than they are (io_threads)
    double ple_delay_us = 0;           ///< fault injection: every row read completes no earlier than this
    bool ple_sync_submit = false;      ///< A/B arm: submit reads on the token thread, no I/O worker
    std::string kv = "fp16";           ///< plan v0.3 P7: KV storage, fp16 (default) or int8 (half the VRAM)
    int64_t kv_resident = 0;           ///< KV streaming: resident cells per QSA layer (0: all in VRAM)
    int kv_grow = -1;                  ///< the elastic K/V (--kv-grow 1, --no-kv-grow 0, ARCHI_KV_GROW; -1: by the device)
    std::string dump_residual;
    /// The head input, `bb.mixed`.  It exists so the head can be SPLIT: steps 1-4 (the per-stream norm, the two
    /// bf16 projections and the stream mean) recompute cheaply in Python, and only the 794 MB GEMV does not.
    std::string dump_mixed;
    /// One residual snapshot per layer per position: `n_layers * hc * n_embd` floats per position, appended in
    /// position order.  This is the C1 BISECTION LADDER - it is what `llama-debug --tensor-filter l_last` prints
    /// for the reference, so the first layer whose `sum` diverges is the layer that holds the bug.  It needs the
    /// captured path (the expert pool only exists there), so it is refused with `--no-capture`.
    std::string dump_layers;
    /// `2 * n_embd + 2 * hc` floats per layer per position: the attention half's block output, the MoE half's,
    /// and the two injection vectors.  It separates `linear_attn_out-<l>` from `ffn_out-<l>`, which the residual
    /// ladder cannot.  **CAPTURED INTO THE LAYER GRAPHS**, so it must be armed before `session_capture`.
    std::string dump_halves;
    /// P0.S8's routing trace, and a prerequisite the Phase 3 plan names explicitly.  One record per layer per
    /// position: `int32 layer, int32 k, k int32 ids, k float weights`.  It is what a hit-rate curve for a
    /// candidate VRAM expert cache is computed from, and it needs no new kernels - the doorbell already
    /// publishes exactly this much to pinned memory.
    std::string dump_routing;
    bool no_capture = false;          // run the layers directly instead of replaying graphs
    bool no_pool = false;             // skip the CPU expert pool: the GPU-only floor
    bool sync_every_layer = false;
    /// Per-stage CUDA-event timings inside the layer halves.  `--no-capture` only: an event recorded inside a
    /// stream capture is silently dropped, so the captured path cannot carry this.
    bool stage_timing = false;
    /// Launch the 48 captured `pre` graphs back to back with no host work between them and report the pure GPU
    /// time per token.  This is the only measurement that separates host-bound from GPU-bound, because the
    /// stage events include every gap where the GPU waited for the host.
    bool graph_only = false;
    bool gpu_only_full = false;   ///< R0.3: pre + post + head, the true per-token GPU floor
    int pool_workers = 0;         ///< R2.2: 0 = "all physical cores minus the host's"; >0 overrides
    bool pool_workers_given = false;   ///< Wave 6: --pool-workers was explicitly passed
    std::string pool_cores;       ///< --pool-cores / ARCHI_POOL_CORES (experimental): the workers' logical processors
    /// --aux-cpus off|auto|LIST (ARCHI_AUX_CPUS): where the non-pool, non-host threads run (strata/platform/aux_cpus.hpp)
    std::string aux_cpus;
    int pool_tasks = 0;           ///< Batched CPU expert tasks per phase; 0 keeps the existing policy
    /// R2.2's first half, as an A/B arm.  **ON by default**, because the measurement that justifies it is the
    /// pool's own drain: 33.7 GB/s against 5/6 x 44.14 = 36.8 for five workers, on a machine whose sixth core
    /// is reserved for a host thread that has nothing to do while the drain runs.
    bool no_host_worker = false;
    bool mmap_experts = false;    ///< R2.1: opt OUT of the resident arena, back to MapViewOfFile
    /// The low-RAM mode's resident copy: GiB of RAM for the experts the GPU cache does not hold (0 = none; < 0 =
    /// --resident-experts: as much as the free RAM allows)
    double resident_gib = 0;
    bool resident_cpu_experts = false;
    /// the RAM tier page-locked and mapped, so the prompt path copies its experts by DMA (--resident-experts and
    /// --resident-budget-gib, as upstream: pageable, the RTX 4070 read UD-Q4_K_XL's 32K prompt with every expert
    /// staged by the CPU), when the RAM beside it holds what is still read from the files (#11);
    /// ARCHI_RESIDENT_PIN=0 keeps it pageable, 1 locks it whatever the RAM
    bool resident_pin = false;
    std::string shared_expert_arena;
    bool coupled_draft = coupled_draft_env_default();
    /// R4: slots of VRAM-resident experts.  **0 = off, and off is the default.**
    /// **THE COMMENT THAT USED TO BE HERE WAS FALSE AND ROUND 328 MEASURED IT.**  It said "the cache has no
    /// consumer yet - `moe_hit_grouped_s2` does not exist - so switching it on costs the fill traffic and
    /// saves nothing".  The kernel exists (`Strata's src/kernels/cuda/s2_expert_grouped.cu`), it is wired at line ~660
    /// via `expert_hit_run`, and switching the cache on **does** move work off the CPU pool: the drain fell
    /// **19.076 -> 10.312 ms/token** at 4096 per-layer slots, for **-2.7 ms/token** end to end.  What was
    /// true is that the ADMISSION POLICY gave every slot to the first position, which is why the earlier
    /// measurement found nothing - see `expert_cache_per_layer`.
    int expert_cache = 0;
    std::array<int, 3> expert_cache_remote{}; ///< CUDA1..3 slots; CUDA0 keeps dense/state/MTP
    std::string expert_cache_remote_placement = "stripe"; ///< stripe experts or assign complete layers to CUDA1..3
    bool expert_cache_cpu_order = false;
    /// **R4.2g.  ROUND 328 MEASURED THAT THE GLOBAL ADMISSION POLICY CANNOT WORK, AND THIS IS THE FIX.**
    /// The default policy hands out slots in arrival order from one counter shared by all 48 layers, so the
    /// first `n_slots` distinct pairs - about 26 LAYERS OF POSITION 0 - take every slot and hits are confined
    /// to them.  Measured at 256 slots: **1781 of 60000 = 2.97%**, against **21.4%** for 8 slots per layer and
    /// **70.4%** for 64, from `Memory/cache_allocation.py` on the same run's routing.  Off by default.
    bool expert_cache_per_layer = false;
    /// R4.2e: a `profile.bin` from `tools/make_profile.py`.  **When given, it decides residency instead of the
    /// compulsory-miss policy**, which is the whole point: a profile ranked by routing frequency over a whole
    /// trace is what the plan's `h = 0.6447` refers to, and compulsory-miss measured 0.4864 because it fills
    /// with whatever the prompt touched FIRST.  Empty means no profile.
    std::string expert_profile;
    /// #477 (--serve, opt-in): where to save what the adaptive tier learned, as a profile `--expert-profile` reads
    /// (the resident experts first, then the routing counted since the start); on QUIT and every
    /// `expert_profile_save_min` minutes between requests.  Empty (the default): nothing is counted or written.
    std::string expert_profile_save;
    double expert_profile_save_min = 10.0;
    /// R4.2d: **ON by default**, because the measurement is unambiguous and the alternative is known-broken.
    /// Without it, 17 of 10,562 layers had the hit work done when the pool returned; with it, 9,190.  The
    /// A/B arm is `--no-hit-poke`.
    bool no_hit_poke = false;
    /// R0.9: capture each layer as THREE graphs and time them from outside the capture, which is the only
    /// valid way to get a per-stage table on the real graph.  Prints and exits; it is a measurement, not a run.
    bool gpu_stages = false;
    bool stats = false;
    bool shared_late = false;          ///< plan v0.3 P3 A/B: shared expert inside post[l] (old order)
    bool keep_canonical = false;       ///< plan v0.3 P1 A/B: load canonical copies of natively served tensors
    bool no_token_graph = false;       ///< plan v0.3 P3 A/B: two graphs per layer instead of one per token
    bool no_fused_gr = false;          ///< plan v0.3 P3 A/B: the six-kernel native gr_read + separate gr_write
    bool no_fast_attn = false;         ///< plan v0.3 P3 A/B: gather + one-block-per-head QSA attention
    bool no_publish_kernel = false;    ///< plan v0.3 P3 A/B: memcpy nodes for the doorbell and QSA step
    bool no_fused_gdn = false;         ///< plan v0.3 P3 A/B: llama.cpp-layout GDN step + separate out norm
    bool no_fast_select = false;       ///< plan v0.3 P7 A/B: FP64 row scores + bit-serial cell top-k
    /// Plan v0.3 P4: `--expert-cache auto` sizes the VRAM tier from what is free after the weights, the session
    /// and the KV state, minus this reserve for the graphs, the hit scratch and the head.
    int vram_reserve_mib = 700;
    /// --vram-free-mib: the free VRAM at the start the auto expert cache counts at most (setup writes what its warm-up
    /// saw, less a margin; -1: what is free)
    int64_t vram_free_mib = -1;
    /// Wave 3b (Q4) `--vram-budget-mib N`: the continuous VRAM budget.  The expert cache auto-allocation and the pin plan see
    /// at most N MiB for (the fixed footprint + the cache): one build serves every 10 / 12 / 16 / 24 / 32 GB card, and a big
    /// card can simulate a small one.  0 = not given (then ARCHI_VRAM_BUDGET_MIB, then unlimited); see q4_vram_budget.hpp.
    int64_t vram_budget_mib = 0;
    bool vram_reserve_given = false;   ///< --vram-reserve-mib on the command line (#496: no smaller automatic reserve)
    /// #533 (opt-in): the expert cache in physical segments (virtual memory), so the serve loop's `VRAM <reserve_mib>`
    /// command can give part of it back to other programs and take it again.  Off: one allocation.
    bool vram_elastic = false;
    int64_t vram_segment_mib = 512;
    /// `--vram-reserve-later-mib N`: the reserve on a layer split's later cards (default: the same as the first).
    /// A card that drives no display needs less than the one the monitors are on.
    int vram_reserve_later_mib = -1;
    /// Plan v0.3 P5: batched prompt processing in chunks of this many tokens (0 = the token path).
    int64_t prefill_chunk = 0;
    /// `--prefill auto`: the largest chunk (up to 32768, not past --max-context) whose buffers the expert cache can
    /// lend.  Every expert a chunk routes to is streamed once per chunk, so a bigger chunk streams fewer bytes per
    /// token (the "ubatch" effect).
    bool prefill_auto = false;
    bool no_split_rows = false;        ///< plan v0.3 P4 A/B: one whole expert per pool thread
    /// Plan v0.3 P5: the prompt path borrows the top expert-cache slots for its buffers and refills them after
    /// the prompt (default); `--no-prefill-borrow` reserves the buffers' VRAM for the whole session instead.
    bool no_prefill_borrow = false;
    /// Plan v0.3 P5 validation: batch only positions [0, P) and run the rest of the prompt through the token path
    /// (teacher-forced), so the logits of positions >= P - which depend on the batched state - can be scored
    /// against the oracle at many positions.  0 = the whole prompt but the last position.
    int64_t prefill_until = 0;
    int prefill_experts = 16;          // --prefill-experts: experts a grouped product of the prompt path takes
    /// Plan v0.3 P6: after every processed position, append the residual after the last layer (hc x n_embd
    /// floats, the MTP draft head's input) to this file.  Token path only.
    std::string dump_final_r;
    /// Plan v0.3 P6: speculative decoding with a verify window of this many tokens (the last accepted token and
    /// spec-1 drafts); 0 = plain decode.  `spec_oracle` drafts from a token file (the expected continuation, for
    /// the exactness test); `spec_corrupt` N > 0 replaces every Nth draft with a wrong token.
    int spec = 0;
    int spec_raw = 0;                  ///< Wave 6: --spec value before suffix_draft / lookup_chain expansion
    bool spec_given = false;           ///< Wave 6: --spec was explicitly passed
    /// --serve runs up to this many sequences at once, one token each per batch window (0 = off; upstream PR #559,
    /// #465).  A request sent as `BGEN <slot> <max_new> ...` reads its prompt and its first token through the usual
    /// path, then continues in slot <slot> of the batch windows (`BT <slot> <id>` lines, then `BDONE <slot> ...`).
    int batch = 0;
    /// Wave 3c: --batch auto (--slots auto, ARCHI_BATCH=auto): the startup decides the slot count from the VRAM the
    /// full Expert Cache leaves over (q4_vram::plan_batch_admission, at most kDefaultAutoMaxBatch); `batch` is 0 until then.
    bool batch_auto = false;
    /// With a layer split: the --batch slots in this many groups pipelined through the stages (stage k runs one group
    /// while stage k+1 runs another; upstream PR #559).  1 = every slot in one window, stage after stage.
    int batch_groups = 1;
    bool batch_groups_set = false;    ///< --batch-groups was given (a number or auto): no default then
    bool batch_groups_auto = false;   ///< --batch-groups auto: one group per stage of a layer split (dividing --batch)
    int batch_mtp = -1;          ///< one MTP proposal per batch slot: --batch-mtp 1, --no-batch-mtp 0, -1 = with --mtp
    /// EXPERIMENTAL, off by default: with --batch-groups over two GPUs, the CPU expert workers in two pools on separate
    /// cores (N0 for the first stage, N1 for the second), each stage's windows served by a host thread of its own, so
    /// the stages' CPU experts run at once.  On the B70 + RTX 4070 PC (DDR, i7-14700) it was slower: the two stages
    /// share the RAM bandwidth the CPU experts are bound by (69 -> 62 tok/s); kept for PCs with more of it.
    int batch_cpu_split[2] = {0, 0};
    std::string spec_oracle;
    int spec_corrupt = 0;
    /// Benchmarks and A/B checks (eddoursul's fork, F19): the run emits this continuation (token ids) instead of
    /// the window's argmax, and a draft is accepted when it matches it, so runs with different speculation
    /// settings process the same text.
    std::string spec_follow;
    /// Per verify window: a line with its size, a hash of its final residual rows and its argmaxes.
    std::string window_hashes;
    /// Plan v0.3 P6: the MTP draft layer's runtime directory (tools/mtp_rt.py); drafts come from it.
    /// Wave 4a: `auto` (the default when --spec >= 2: use the body GGUF's own blk.40 when it has one), `embedded` (the same, an error
    /// when it has none), `off`, a `.gguf` file (its blk.40), or a runtime directory.  ARCHI_MTP_DISABLE=1 switches MTP off.
    std::string mtp;
    int64_t mtp_window = 32768;   ///< the draft layer attends to the last N cells (0 = every cell)
    /// Plan v0.3 P6: the share (0..1) of each layer's distinct missed experts the GPU reads over PCIe from the
    /// pinned arena while the CPU computes the rest (verify windows).
    double pcie_frac = -1.0;   ///< < 0: the model's default (0.2 direct for the Q2_0 pack, 0.55 DMA for native packs)
    std::string pcie_mode = "auto";   ///< auto | dma | kernel | direct
    /// Plan v0.3 P6: every `adapt_every` rounds, swap up to `adapt_swaps` of the most-routed missing experts into
    /// the VRAM tier in place of the least-routed resident ones (decayed counts).  0 = static residency.
    int adapt_every = 4;
    bool adapt_every_given = false;   ///< --adapt-every was given: its period stays, none is chosen (auto_adapt_period)
    float adapt_decay = 0.7f;   ///< the usage counts are multiplied by this after each adaptation (--adapt-decay)
    /// an expert is swapped into the VRAM tier only when its decayed routing count beats the one it replaces by more
    /// than this (--adapt-min-gain, upstream 495dc436; both tiers)
    float adapt_min_gain = 1.5f;
    /// --adapt-async (--serve with the resident RAM mode): the adaptive tier's rounds advance between verify windows on
    /// a helper thread instead of one window waiting for a whole round (see the tier in the --serve block).  Not
    /// bit-exact run to run.  -1 (default): on where it applies; 1: asked (said when it cannot run); 0: the blocking tier.
    int adapt_async = -1;
    /// --spec-window min-p (plan v0.3 P6): a draft enters the verify window only while every draft before it (and
    /// itself) has at least this probability under the draft layer; 0 = always --spec-1 drafts.
    double spec_min_p = 0.0;
    /// How the MTP's window is sized each round: "auto" keeps each draft while the tokens it is expected to add, at
    /// its calibrated probability, raise the window's expected tokens per ms at the measured window costs
    /// (DraftPolicy::mtp_window); "min-p" is the floor on the drafts' probabilities, --spec-min-p.  A request's own
    /// spec_min_p (setup's calibration) takes the min-p rule for that request.
    std::string spec_window = "auto";
    bool spec_window_given = false;   ///< --spec-window was given (else the file tier takes min-p, below)
    /// Stop when the model emits an end-of-turn token (<|endoftext|> 248044, <|im_end|> 248046, or --eos-ids).
    bool stop_eos = false;
    std::vector<int64_t> eos_ids = {248044, 248046};
    bool spec_split = false;   ///< opt-in split verify window (the overlap study: exact, ~7% slower)
    /// --serve, multi-GPU layer split: "K" or "K1,K2,.." (the first layer of each later stage) or "auto" (placed
    /// from each GPU's free VRAM); empty = one GPU
    std::string layer_split;
    /// the later stages' devices "D1,D2,.." (default: the next visible GPUs; "0" with one K: both stages on this
    /// GPU, sharing everything - the bit-exact A/B of the hand-off)
    std::string split_device;
    bool split_order_given = false;   ///< --split-order as-given: the auto layer split keeps the GPUs' order
    /// Plan v0.3 P8: stay resident and take requests on stdin (see the --serve block in main).
    bool serve = false;
    /// The vision path: keep a per-cell (t, h, w) rotary position table so --serve can take GENI requests.
    bool vision = false;
    int adapt_swaps = 96;
    /// --serve: how many conversation checkpoints to keep between requests (0 = every request reads its whole
    /// prompt again, the v0.1.2 behaviour).  One is the GDN recurrence of the 36 layers, the QSA indexer tails and
    /// the PLE history (~118 MB of host RAM); the KV cache itself is positional and stays where it is.
    int prompt_cache = 6;
    /// --serve: parked conversations (upstream ccc660b): a host-RAM budget for whole sessions put aside when another
    /// conversation takes the session, at most `slots` of them, and the RAM that must stay free when one is parked
    int64_t conversation_cache_mib = 0;
    int conversation_cache_slots = 4;
    int64_t conversation_cache_min_free_mib = 2560;
    /// --serve: park only conversations of at least this many tokens.  Every parked conversation costs one of
    /// conversation_cache_slots whatever its length, so without it a client that interleaves short side requests
    /// with one long conversation evicts the long one (oldest first).  0 = park every conversation.
    int64_t conversation_cache_min_tokens = 0;
    /// --serve: write parked conversations to this folder (when the RAM cache pushes one out, and at QUIT) and
    /// read them back after a restart; empty = off.  Checkpoints per conversation (the deepest, the chain's root,
    /// then the most recently used), the folder's budget, and the age after its last use at which a file goes.
    std::string conversation_save;
    int conversation_save_checkpoints = 2;
    int64_t conversation_save_mib = 16384;
    int64_t conversation_save_hours = 48;
    bool conversation_save_compress = false;   // the floating-point parts through the built-in ACZ1 codec (byte shuffle + LZ4, in parallel)
    bool ephemeral = false;                    ///< --ephemeral / ARCHI_EPHEMERAL=1: 0 B disk writes + volatile zero-clear on exit
    /// --serve: park only after the conversation has advanced this many tokens past the copy it would supersede.
    /// A conversation that moved a few hundred tokens writes a full snapshot again, and the turn after that drops it
    /// (drop_superseded) after writing the same bytes once more, so on a long single conversation every turn pays a
    /// whole-snapshot copy for nothing.  0 = park every turn, as before.
    int64_t conversation_cache_park_gain = 0;
    /// --memory-limit-mib N / ARCHI_MEMORY_LIMIT_MIB: the total RAM this engine's container or cgroup may use, for a
    /// container that cannot see its real limit (0 or unset = none; the flag wins over the variable)
    int64_t memory_limit_mib = -1;
    /// --serve SAVE: disk space a session file must leave free where it is written (MiB; 0 = no check)
    int64_t session_min_free_mib = 4096;
    bool session_save_reclaim = false;
    /// --serve: also keep a checkpoint every N freshly read prompt tokens (0 = only at the last turn boundary)
    int64_t prompt_cache_every = 16384;
    bool prompt_cache_tail = false;   // optional extra checkpoint at an existing near-tail chunk boundary
    bool prompt_cache_spread = false;   ///< --prompt-cache-spread: keep checkpoints spread back from the end, not the latest
    /// --serve: a prompt read from token 0 is also checkpointed at its first turn boundary - the end of the system
    /// prompt, which every chat of the same client shares - when that is at least N tokens (0 = never)
    int64_t prompt_cache_root = 2048;
    /// --serve: the token that opens a chat turn (<|im_start|>).  The last one in a prompt is where the chat's
    /// history ends and the new assistant turn begins, which is the checkpoint the next request can reuse.
    int64_t turn_token = 248045;
    /// --serve (#458, opt-in): the role token of a short turn the server puts right before the new assistant turn
    /// (the "system" of a trailing reasoning-effort turn).  When the turn before the last <|im_start|> opens with it,
    /// the checkpoint goes in front of that turn instead, so it holds the conversation and not the effort text.
    /// -1 = off (the checkpoint at the last <|im_start|>, as before).
    int64_t tail_role_token = -1;
    /// --serve: a text part of the prompt of at most N tokens (a chat message, the assistant header, a short tool
    /// result) goes through the verify windows, S tokens at a time, instead of the batched prompt path (0 = always
    /// the batched path).  Unset: the limit follows what the two paths cost on this machine (ShortReadCost), from 64.
    int64_t short_read = 64;
    bool short_read_given = false;
    /// --pipeline-windows N (--serve, a layer split on two or more GPUs, 1 on two only; opt-in; upstream bfa532e9,
    /// 553b0b78): 1 = a prompt's
    /// short reads through the verify windows run with the stages overlapped (stage 0 reads window K+1 while stage 1
    /// reads window K); 2 = the decode windows too: stage 0 runs window K+1 speculatively while stage 1 verifies
    /// window K (rolled back when K is not accepted as guessed).  0 = off (the stages take turns).
    int pipeline_windows = 0;
    /// The suffix drafter (prompt lookup): when the text being written repeats an earlier stretch of the context (code
    /// edits, quoted input, tool-call JSON) by at least this many tokens, the window may be filled with what followed
    /// it there instead of the MTP's drafts, where the MTP's own first guess agrees and the draft policy expects it to
    /// pay (strata/spec/draft_policy.hpp).  On by default; 0 = MTP only.
    int suffix_draft = 3;
    bool suffix_draft_given = false;   ///< Wave 6: --suffix-draft was explicitly passed
    /// The MTP's own window cap (0 = --spec): with --spec 6 --mtp-max-t 4 the long windows come from suffix matches.
    int mtp_max_t = 0;
    /// --lookup-chain K (opt-in, 0 = off): prompt lookup CHAINED after the MTP's proposal.  The suffix drafter matches
    /// the context followed by the MTP's drafts and appends up to K of the tokens that followed that match to the same
    /// verify window (the window grows to at most 8).  Greedy verification keeps the output; its own counts are kept.
    int lookup_chain = 0;
    bool lookup_chain_given = false;   ///< Wave 6: --lookup-chain was explicitly passed
    int lookup_chain_min = 3;   ///< --lookup-chain-min M: the shortest match (in tokens, drafts included) it extends on
    /// --mtp-hnorm stream (opt-in): the draft layer's pre_fc_norm_hidden normalizes each hyper-connection stream on
    /// its own (llama.cpp's qwen4exp MTP graph) instead of one RMS over all four (the default, tools/mtp_probe.py).
    bool mtp_hnorm_stream = false;
    /// --draft-vocab PATH|off (opt-in, Wave 6 Stage S1-3): path to a frequency-calibrated int32 token-id subset
    /// binary for the MTP draft lm_head (overrides ARCHI_MTP_DRAFT_VOCAB). Empty = default (env / full head, 0-ULP).
    std::string draft_vocab;
    /// --mtp-adaptive-window auto|on|off (Wave 6.5 Step C, AD-486): EVICT-style cumulative-confidence adaptive
    /// Verify window control (`W in {2, 3, 4}`). `auto` (default) enables on UMA iGPU; `off` forces legacy window rule.
    std::string mtp_adaptive_window = "auto";
    /// A control vector on the residual stream (strata/kernels/cvec.hpp), with llama.cpp's flags: the
    /// `experimental-speed-projection` profile passes `--control-vector-scaled FILE:1.0 --control-vector-layer-range
    /// 4 44 --cvec-mode project --cvec-dir per-layer`.  None by default; --serve switches a loaded one per request.
    std::vector<std::pair<std::string, float>> cvec_files;
    int cvec_first = -1, cvec_last = -1;   ///< llama.cpp's defaults: 1 .. the last layer
    int cvec_mode = 1;                     ///< 0 = project, 1 = add (llama.cpp's default)
    int cvec_single = -1;                  ///< --cvec-dir single:L (project mode): layer L's direction everywhere
    float cvec_scale2 = 0.0f;              ///< Wave 10: --cvec-scale2 <f32> (Rank-2 2nd axis scale override)
    bool cvec_scale2_set = false;          ///< true when --cvec-scale2 was explicitly passed on CLI
    /// Wave 9 Stage W9-1a: self-calibrated control-vector prefill residual tap batch mode (ACVI in -> ACVT out).
    std::string cvec_tap_in;               ///< --cvec-tap-in PATH (ACVI tokenized prompt batch)
    std::string cvec_tap_out;              ///< --cvec-tap-out PATH (ACVT layer residual + probe output)
    /// Wave 5b: Adaptive Looped execution of the Core segment (L12..27).  Disabled (0 B, 0-ULP stock path) while
    /// loop_adapter is empty; see own/q4/weights/loop_sidecar_q4.hpp for the semantics and the kill-switches.
    std::string loop_adapter;               ///< --loop-adapter PATH (loop_sidecar.safetensors or its directory)
    std::string loop_mode = "auto";         ///< --loop-mode off|auto|fixed (effective off while loop_adapter is empty)
    int loop_passes = 3;                    ///< --loop-passes 1|2|3
    float loop_tau_p1 = 2.536153f;          ///< --loop-tau-p1
    float loop_tau_p2 = 2.607781f;          ///< --loop-tau-p2
    std::string loop_cache_mode = "commit_p1";   ///< --loop-cache-mode commit_p1|isolated
    std::string loop_prefill = "same";      ///< --loop-prefill same|off
    float loopcd_omega = 0.0f;              ///< --loopcd-omega (0 = LoopCD-Hidden disabled)
    std::string loopcd_ref = "first";       ///< --loopcd-ref first|prev
};

inline void print_usage(std::FILE* out = stderr) {
    std::fprintf(out,
                 "architec generate --pack DIR --tokens \"1,2,3\" [options]\n"
                 "\n"
                 "  --pack DIR           the pack directory (default pack/full)\n"
                 "  --tokens LIST        the prompt as comma-separated token IDS (required)\n"
                 "  --tokens-file PATH   pretokenized prompt, commas or whitespace (alternative to --tokens)\n"
                 "  --ple-gguf PATH      the PLE table (with --native: default the shard of --native's model that holds it)\n"
                 "  --no-ple             explicit diagnostic ablation of the PLE layer\n"
                 "  --ple-io direct|mmap|ram  n-gram table reads (plan v0.3 P2). direct (default): unbuffered SSD\n"
                 "                       reads, the table never enters RAM or the file cache; mmap: A/B arm;\n"
                 "                       ram: mmap with the whole table locked in RAM at start\n"
                 "  --embd-gguf PATH     the token embedding from this GGUF instead of --native's (tools/embd_bf16_pack.py:\n"
                 "                       BF16 as the checkpoint ships it; mapped host memory, no VRAM)\n"
                 "  --ple-row-cache N    bounded cache of fetched rows, 90 B each (default 1048576; 0 = off)\n"
                 "  --ple-inflight N     outstanding SSD reads (default 256)\n"
                 "  --ple-delay-us U     fault injection: each row read completes no earlier than U us\n"
                 "  --ple-sync-submit    A/B arm: submit table reads on the token thread (default: an I/O thread)\n"
                 "  --kv fp16|int8       KV storage (plan v0.3 P7): int8 codes + fp16 scale per 64 values, half the\n"
                 "                       VRAM; default fp16 until gate G-C accepts int8\n"
                 "  --kv q4_0            4-bit K/V after a Hadamard rotation (PR #21): half of int8's memory,\n"
                 "                       slightly lower precision\n"
                 "  --kv k8v4            hybrid: INT8 K (exact attention scores) + rotated Q4_0 V, 816 B/cell\n"
                 "                       (vs int8's 1,056); streams with --kv-resident too\n"
                 "  --kv-resident N      KV streaming: keep N cells of each QSA layer in VRAM (min 20480) and the\n"
                 "                       whole K/V in pinned RAM; the freed VRAM goes to expert slots. 0 (default):\n"
                 "                       all of it in VRAM. A context of N cells or fewer is not streamed\n"
                 "  --kv-grow            the K/V takes VRAM only for the cells the requests reach and the expert\n"
                 "                       cache holds the rest, giving slots back as the context grows (one GPU, with\n"
                 "                       --expert-profile; ARCHI_KV_GROW=1/0 also). --no-kv-grow: the whole\n"
                 "                       --max-context allocated at start. Default: on where the device maps virtual\n"
                 "                       memory in pages of 2 MiB or more and the setup allows it\n"
                 "  --stream-token       enqueue token work on the session stream (experimental)\n"
                 "  --check-logits       copy and check all logits in the stream-token path\n"
                 "  --gr-fp32-activations  experimental CUDA-oracle GR activation precision\n"
                 "  --gr-native-mmvf      experimental pinned GR norm/projections; implies FP32 activations\n"
                 "  --native-bf16         experimental CUDA-oracle SSM/router/indexer BF16 projections\n"
                 "  --native-bf16-extra   experimental CUDA-oracle PLE/shared gate BF16 projections\n"
                 "  --native-ple-key      experimental native PLE key; requires --native-dense-gguf\n"
                 "  --native-moe-combine  experimental pinned CUDA routed/shared combination\n"
                 "  --native-gdn          experimental pinned CUDA GDN norms/gates/recurrence\n"
                 "  --native-flash-attn-short  diagnostic pinned vector attention; --max-context <=256\n"
                 "  --native-qsa-indexer  experimental pinned indexer key cache and pooling\n"
                 "  --native-qsa          experimental pinned QSA normalization and output gate\n"
                 "  --native-rope         experimental pinned text-only CUDA rotary arithmetic\n"
                 "  --native-ple-postops  experimental pinned PLE postprojection arithmetic\n"
                 "  --native-router       experimental pinned CUDA 512-expert top-10 routing\n"
                 "  --cpu-oracle-q8-0     experimental pinned CPU expert quantization and dot reduction\n"
                 "  --native SHARD1      every full-context native path at once (plan v0.3 P1): stream-token,\n"
                 "                       GR MMVF, BF16, head, dense + PLE key, MoE combine, GDN, router, QSA,\n"
                 "                       indexer, RoPE, PLE postops, and the CPU q8_0 contract unless the\n"
                 "                       expert cache is on. Individual --native-* flags stay for A/B.\n"
                 "  --native-head-gguf PATH  native Q5_K head from model shard 1; requires --stream-token\n"
                 "  --native-dense-gguf PATH native GDN/QSA/shared projections; repeat for each source model shard\n"
                 "  --expert-cache-cpu-order  experimental GPU expert reduction matching CPU order\n"
                 "  --max-new N          tokens to generate (default 16)\n"
                 "  --max-context N      KV/state capacity (default 4096)\n"
                 "  --rope-scaling T     extend the context past the trained one: none, linear (position\n"
                 "                       interpolation) or yarn - llama.cpp's types.  Default: the model file's\n"
                 "                       rope keys, else none.  Fixed at startup (K in the cache is post-RoPE)\n"
                 "  --rope-scale F       the extension factor for linear/yarn (default: the model file's, else 1)\n"
                 "  --rope-freq-base N   the frequency base (0 = the model's 1e7) and the angle shrink\n"
                 "  --rope-freq-scale F  (0 = 1/--rope-scale)\n"
                 "  --yarn-orig-ctx N    the trained context the correction targets (0 = 262144)\n"
                 "  --yarn-ext-factor F --yarn-attn-factor F --yarn-beta-fast F --yarn-beta-slow F\n"
                 "                       YaRN's knobs; defaults -1 (auto: 1 for yarn), 1, 32, 1\n"
                 "  --greedy             argmax (the default)\n"
                 "  --seed S             enable sampling with this Philox seed\n"
                 "  --top-k N --top-p F --temperature F\n"
                 "  --top-nsigma N       Top-n-sigma: keep logits >= max - N * sigma(raw logits); <= 0 = off (default -1;\n"
                 "                       env ARCHI_TOP_NSIGMA)\n"
                 "  --dump-logits PATH   write one line of raw logits per position (a native pack: from the\n"
                 "                       last prompt token on; its prompt is read batched)\n"
                 "  --logits-stride N    store every Nth row plus final input (default 1); N>1 requires --max-new 1\n"
                 "  --dump-residual PATH write the final R (hc x n_embd, f32) for head bisection\n"
                 "  --dump-layers PATH   write R after EVERY layer, per position: the C1 bisection ladder\n"
                 "  --dump-halves PATH   write both halves' block_out and inject per layer: the half bisection\n"
                 "  --dump-routing PATH  write the routed expert ids and weights per layer per position (P0.S8)\n"
                 "  --no-capture         run the layers directly instead of replaying graphs\n"
                 "  --shared-late        A/B: shared expert after the CPU pool (default: overlapped with it)\n"
                 "  --keep-canonical     A/B: also load canonical copies of natively served tensors (more VRAM)\n"
                 "  --vision             --serve takes images too (GENI requests; embeddings from architec-vision)\n"
                 "  --prompt-cache N     --serve: keep N conversation checkpoints between requests (default 6, ~118 MB\n"
                 "                       of RAM each; 0 = read every prompt from the start)\n"
                 "  --conversation-cache-mib N  --serve: RAM budget for parked conversations (default 0 = off)\n"
                 "  --conversation-cache-slots N  --serve: at most N parked conversations (default 4)\n"
                 "  --conversation-cache-min-free-mib N  --serve: RAM floor (under MemAvailable, the cgroup limits and\n"
                 "                       --memory-limit-mib) when parking, saving or restoring a session (default 2560)\n"
                 "  --memory-limit-mib N  --serve: the total RAM (MiB) this engine's container or cgroup may use, when\n"
                 "                       the container cannot see its real limit (also ARCHI_MEMORY_LIMIT_MIB; the flag\n"
                 "                       wins; 0 = none). Parking and session save/restore keep their floor under it\n"
                 "  --conversation-cache-min-tokens N  --serve: park only conversations of at least N tokens, so\n"
                 "                       short side requests do not take the slots a long one needs (default 0 = park any)\n"
                 "  --conversation-cache-park-gain N  --serve: park only after the conversation advanced N tokens past\n"
                 "                       the copy it would supersede, so a turn that grew by a few hundred tokens does not\n"
                 "                       write a whole snapshot that the next turn drops (default 0 = park every turn)\n"
                 "  --session-min-free-mib N  --serve: disk space a SAVE must leave free (default 4096; 0 = no check)\n"
                 "  --conversation-save DIR  --serve: also keep parked conversations in DIR across restarts (default off;\n"
                 "                       needs --conversation-cache-mib)\n"
                 "  --conversation-save-checkpoints N  --serve: checkpoints written per conversation (default 2)\n"
                 "  --conversation-save-mib N  --serve: at most N MiB of files in DIR, oldest deleted first (default 16384)\n"
                 "  --conversation-save-hours N  --serve: delete a file N hours after its last use (default 48)\n"
                 "  --conversation-save-compress  --serve: compress the files' floating-point parts (built-in ACZ1: byte\n"
                 "                       shuffle + LZ4 over parallel 256 KiB sub-blocks)\n"
                 "  --session-save-reclaim  --serve: reclaim unpinned host caches if SAVE needs RAM (opt-in)\n"
                 "  --prompt-cache-every N  --serve: also checkpoint every N fresh prompt tokens (default 16384, 0 = off)\n"
                 "  --prompt-cache-tail  --serve, single GPU: one extra checkpoint near the prompt's end, at an existing\n"
                 "                       chunk boundary (default off; requires --prompt-cache and --prompt-cache-every > 0)\n"
                 "  --prompt-cache-spread  --serve: keep the checkpoints spread back from the conversation's end (dense\n"
                 "                       near it, thinner further back) instead of the most recently used: a client that\n"
                 "                       rewrites its history N tokens back reads about N again, not the whole conversation\n"
                 "  --turn-token ID      --serve: the token that opens a chat turn (default 248045, <|im_start|>)\n"
                 "  --tail-role-token ID --serve: a turn of this role right before the last turn is left out of\n"
                 "                       the conversation checkpoint (a trailing effort turn; default -1 = off)\n"
                 "  --short-read N       --serve: read at most N fresh text tokens through the decode windows instead\n"
                 "                       of the batched prompt path (0 = off; default: by what the two cost here)\n"
                 "  --suffix-draft N     prompt lookup: draft from an earlier repeat of the last N+ tokens of context\n"
                 "                       when it pays (default 3; 0 = MTP only)\n"
                 "  --mtp auto|embedded|off|<gguf-or-dir>  the MTP draft layer: the body GGUF's own blk.40 (auto / embedded),\n"
                 "                       none (off), another GGUF's blk.40, or a runtime directory (default: auto with --spec >= 2)\n"
                 "  --mtp-max-t M        cap the MTP's windows at M tokens (0 = --spec; longer ones come from suffixes)\n"
                 "  --spec N             the MTP drafter's verify window: how many tokens it proposes per check (setup\n"
                 "                       writes 4; --suffix-draft lets it grow by 2, up to 8, where a repeat is likely)\n"
                 "  --spec-window R      auto (default): each round keeps a draft while the tokens it is expected to\n"
                 "                       add raise the window's tokens per ms, at the measured window costs; min-p:\n"
                 "                       the floor below\n"
                 "  --spec-min-p P       --spec-window min-p: how sure the draft layer must be to extend a verify window\n"
                 "                       by another guess (setup writes 0.5; --calibrate measures it on this PC, see\n"
                 "                       docs/DETAILS.md)\n"
                 "  --lookup-chain K     opt-in: after the MTP's drafts, add up to K prompt-lookup drafts that continue\n"
                 "                       them (the window grows to at most 8; default 0 = off)\n"
                 "  --lookup-chain-min M  the shortest context match --lookup-chain extends on (default 3)\n"
                 "  --mtp-hnorm pooled|stream  the draft layer's hidden-input norm: one RMS over all four streams\n"
                 "                       (default) or one per stream (llama.cpp's MTP graph)\n"
                 "  --draft-vocab PATH|off  opt-in subset token-id binary (int32[]) for the MTP draft head\n"
                 "                       (generated by tools/make_draft_vocab.py; overrides ARCHI_MTP_DRAFT_VOCAB;\n"
                 "                       off = force full head, 0-ULP)\n"
                 "  --mtp-adaptive-window auto|on|off  EVICT adaptive Verify window W in {2,3,4} (default auto: on for UMA iGPU;\n"
                 "                       off or ARCHI_MTP_ADAPTIVE_WINDOW=0 restores legacy window selection)\n"
                 "  --control-vector-scaled FILE:SCALE[,...]  a control vector GGUF on the residual stream (llama.cpp's\n"
                 "                       format; --control-vector FILE = scale 1).  --serve: requests switch it (cvec=0|1)\n"
                 "  --control-vector-layer-range A B  the layers it follows (inclusive; default 1 .. the last)\n"
                 "  --cvec-mode add|project  h += s v (default) or h -= s (h.v) v with v unit\n"
                 "  --cvec-dir per-layer|shared|single:L  per-layer directions (default), shared first layer, or layer L\n"
                 "  --cvec-scale2 S      Wave 10: Rank-2 2nd-axis scale (default: scale * scale2_ratio for project, 0 for add)\n"
                 "  --cvec-tap-in FILE   Wave 9: batch residual tap mode input (ACVI tokenized prompts; requires --cvec-tap-out)\n"
                 "  --cvec-tap-out FILE  Wave 9: batch residual tap mode output (ACVT per-layer last-token residuals + probe)\n"
                 "  --loop-adapter PATH  Adaptive Looped Core (L12..27): loop_sidecar.safetensors or its directory\n"
                 "                       (sibling loop_sidecar.json is read; default: disabled, 0 B, stock path)\n"
                 "  --loop-mode off|auto|fixed  off = T=1 bypass, auto = adaptive early exit (default once an adapter\n"
                 "                       is given), fixed = always --loop-passes\n"
                 "  --loop-passes N      the most passes, 1..3 (default 3)\n"
                 "  --loop-tau-p1 F      auto: pass-1 early-exit threshold (default 2.536153)\n"
                 "  --loop-tau-p2 F      auto: pass-2 early-exit threshold (default 2.607781)\n"
                 "  --loop-cache-mode commit_p1|isolated  commit_p1 (default) keeps the pass-0 state: 1x cache\n"
                 "  --loop-prefill same|off  loop during the prompt prefill too (same, default) or not (off)\n"
                 "  --loopcd-omega F     LoopCD-Hidden weight at the Core exit (default 0 = off)\n"
                 "  --loopcd-ref first|prev  LoopCD reference pass (default first)\n"
                 "                       env: ARCHITEC_DISABLE_LOOP=1, ARCHITEC_DISABLE_LOOP_FUSION=1,\n"
                 "                       ARCHITEC_DISABLE_LOOP_ADAPTIVE=1\n"
                 "  --no-token-graph     A/B: two graphs per layer (the host launches each) instead of one per token\n"
                 "  --no-fused-gr        A/B: the six-kernel hyper-connection read and a separate write (native)\n"
                 "  --prefill CHUNK      batched prompt processing in chunks of CHUNK tokens (needs --native); auto =\n"
                 "                       the largest chunk up to 32768 whose buffers the expert cache can lend\n"
                 "  --prefill-cpu-share S  the CPU pool's share of a short chunk's streamed experts where the default\n"
                 "                       uses the pool (0-1; auto = measured each layer, the default; setup writes\n"
                 "                       the share it measured, so a prompt reads the same way every run)\n"
                 "  --prefill-experts G  experts the prompt path dequantizes before one grouped product (1-64,\n"
                 "                       default 16; 9.4 MiB of VRAM each, taken from the lent cache slots)\n"
                 "  --no-pool            skip the CPU expert pool (the GPU-only floor)\n"
                 "  --sync-every-layer   debug: synchronise after every layer\n"
                 "  --ple-gguf PATH      the n-gram/PLE shard.  WITHOUT IT LAYER 1's PLE IS SILENTLY SKIPPED,\n"
                 "                       which changes every number downstream - pass it for any real run\n"
                 "  --dump-mixed PATH    write the post-attention residual (n_embd, f32)\n"
                 "  --stage-timing       per-stage KERNEL-COUNT shares.  NOT a time profile: an uncaptured\n"
                 "                       event interval includes host gaps, so run with --gpu-only-full first\n"
                 "  --graph-only         MEASURE: replay the 40 `pre` graphs only.  OMITS the 40 `post` graphs\n"
                 "                       and the LM head, so it is NOT the GPU floor (R0.3, Memory/ERRORS.md A4)\n"
                 "  --gpu-only-full      MEASURE: replay pre+post for all 40 layers plus the LM head, no pool.\n"
                 "                       THE TRUE PER-TOKEN GPU FLOOR.  Quote this one, not --graph-only.\n"
                 "  --stats              print the per-stage breakdown\n"
                 "  --hw-bench           MEASURE (setup's --bench): the RAM, PCIe and SSD bandwidths (with --pack or\n"
                 "                       --native: the SSD under it), `HW key value` lines; nothing else runs\n"
                 "  --kernel-bench       MEASURE (setup's --bench): the prompt path's products on synthetic data of\n"
                 "                       --pack's shapes, `KB kernel path shape us` lines; nothing else runs\n"
                 "  --spec-follow PATH   benchmarks: emit this continuation (token ids) instead of the argmax and\n"
                 "                       accept the drafts that match it, so speculation settings compare on the\n"
                 "                       same text (with --spec; not --serve)\n"
                 "  --window-hashes PATH per verify window, a line with its index, position, size, a 64-bit hash of\n"
                 "                       its final residual rows and its argmaxes: two builds that do the same\n"
                 "                       arithmetic write the same file (use with --spec-follow, --adapt-every 0)\n"
                 "  --gpu-stages         R0.9: capture the layer as three graphs (mixer / ffn+router / post)\n"
                 "                       and time them from OUTSIDE the capture.  The per-stage table on the\n"
                 "                       real graph that --stage-timing cannot give.  Prints and exits.\n"
                 "  --expert-profile P   R4.2e: pre-load the VRAM tier from a `profile.bin` (see\n"
                 "                       tools/make_profile.py) instead of admitting on first use.\n"
                 "  --expert-profile-save P  --serve, #477: save what the adaptive tier learned (the experts in\n"
                 "                       VRAM, then the routing counted since the start) as a profile at P, on\n"
                 "                       QUIT and every --expert-profile-save-every MIN minutes (default 10;\n"
                 "                       0 = on QUIT only) between requests; start from it with --expert-profile P\n"
                 "  --no-hit-poke        R4.2d's A/B arm.  The hit path pokes the driver once right after its\n"
                 "                       launch so the GPU starts while the CPU pool runs; without it the work\n"
                 "                       waits for the next driver entry and does not overlap at all.\n"
                 "  --expert-cache N     R4: keep N expert blobs resident in VRAM and compute their rows on the\n"
                 "                       GPU via `moe_hit_grouped_s2`.  DEFAULT 0.  Measured at 4096 slots\n"
                 "                       with --expert-cache-per-layer: 54.4%% hits, CPU pool drain 19.1 -> 10.3\n"
                 "                       ms/token, -2.7 ms/token end to end.\n"
                 "  --vram-free-mib N    size the auto expert cache as if at most N MiB of VRAM were free at the\n"
                 "                       start (setup writes what its warm-up saw, less 32: the free VRAM moves a\n"
                 "                       few MiB between starts, the cache's slots with it, and the answers' bits)\n"
                 "  --vram-budget-mib N  the VRAM budget in MiB for the fixed footprint plus the expert cache (10240 simulates a\n"
                 "                       10 GB card on a bigger one; up to 12288 the safety reserve is 512 MiB unless\n"
                 "                       --vram-reserve-mib is given).  Environment: ARCHI_VRAM_BUDGET_MIB.  0 = unlimited\n"
                 "  --expert-cache-device1 N  pre-fill N experts on CUDA1 (experimental)\n"
                 "  --expert-cache-device2 N  pre-fill N more experts on CUDA2\n"
                 "  --expert-cache-device3 N  pre-fill N more experts on CUDA3\n"
                 "  --expert-cache-remote-placement stripe|layer  distribute expert ranks or whole\n"
                 "                       layers across CUDA1..3 (default: stripe)\n"
                 "  --batch-mtp / --no-batch-mtp  --batch with --mtp: each slot also verifies one MTP proposal a\n"
                 "                       window (default on where it applies; ARCHI_BATCH_MTP=1/0 too); ~50 MiB a\n"
                 "                       slot; on a layer split the slot drafters sit on the last GPU (not with\n"
                 "                       --batch-groups)\n"
                 "  --batch 0|auto|N, --slots 0|auto|N  --serve: up to N conversations decoded together, one token\n"
                 "                       each per batch window (2..8; 0 = off; auto = as many as fit beside the FULL\n"
                 "                       Expert Cache, at most 4; a count that cannot run is a warning and fewer slots\n"
                 "                       or none).  Environment: ARCHI_BATCH (when the flag is absent), and\n"
                 "                       ARCHI_BATCH_DISABLE=1 forces 0 (kill switch)\n"
                 "  --layer-split K[,K2..]|auto  --serve: the next GPU runs layers from K on (docs/MULTIGPU.md);\n"
                 "                       auto chooses K from what this PC measures, before loading\n"
                 "  --gpu ADDR           the GPU by PCI address (domain:bus:device.function), as ARCHI_GPU_PCI\n"
                 "  --split-device D[,D2..]  the GPU for each split point, by engine number or PCI address\n"
                 "  --split-order auto|as-given  auto (default): --layer-split auto also chooses which of the later\n"
                 "                       GPUs runs which stage; as-given keeps the order of --split-device\n"
                 "                       (default: the other discrete GPUs)\n"
                 "  --batch-groups G|auto  with a layer split: the --batch slots in G groups pipelined through the\n"
                 "                       GPUs (each GPU on another group at once; G divides N; 1 = one window, GPU\n"
                 "                       after GPU); auto, the default with a layer split: one group per GPU\n"
                 "  --pipeline-windows N --serve with a layer split on 2+ GPUs (opt-in): one conversation's windows\n"
                 "                       with the GPUs overlapped - 1 = the prompt's short reads, 2 = decode as well\n"
                 "                       (stage 0 runs the next window while stage 1 verifies this one); docs/MULTIGPU.md\n"
                 "  --batch-cpu-split N0,N1  EXPERIMENTAL, with --batch-groups over two GPUs: the CPU expert workers\n"
                 "                       in two pools (N0 + N1) so both stages' CPU experts run at once (slower where\n"
                 "                       the RAM bandwidth is the limit, as on a DDR PC; for PCs with more of it)\n"
                 "  --vram-elastic       --serve (#533, opt-in): the expert cache in segments (--vram-segment-mib,\n"
                 "                       default 512), so the command `VRAM <reserve_mib>` (the server's POST /v1/vram) can\n"
                 "                       give VRAM back to other programs between requests and take it back later\n"
                 "  --expert-cache-per-layer  R4.2g: give each layer its OWN slots instead of letting the first\n"
                 "                       position take all of them.  The default policy fills in arrival order\n"
                 "                       from one shared counter, so 256 slots went to ~26 layers of position 0\n"
                 "                       and measured **2.97%%**.  Per-layer, the same routing gives 21.4%% at 8\n"
                 "                       slots/layer and 70.4%% at 64.  On a native pack, N is still the budget of N\n"
                 "                       largest blobs; each layer's slots are that layer's own blob.\n"
                 "  --no-host-worker     R2.2: the A/B arm.  By default the HOST THREAD joins the drain, so the\n"
                 "                       pool is six threads on six cores instead of five plus an idle core;\n"
                 "                       this flag restores the five-worker form for comparison on `pool phases`.\n"
                 "  --pool-workers N     R2.2: CPU expert pool worker count.  Default 0 = every physical core\n"
                 "                       except the one the host loop spins on.  A sweep is how the pool's\n"
                 "                       deviation from `cpu_s2` is attributed.\n"
                 "  --pool-cores LIST    (experimental) Pin the CPU expert workers to exactly these logical processors,\n"
                 "                       in this order (0,2,4,6 or 2-14:2; also ARCHI_POOL_CORES).  The worker count is\n"
                 "                       the list's length unless --pool-workers says otherwise.  Default: one worker\n"
                 "                       per physical core.\n"
                 "  --aux-cpus SET       Where the threads that are neither pool workers nor the host thread run (the\n"
                 "                       adaptive tier's job thread, the prefill helpers, the GPU runtime's threads, ...):\n"
                 "                       off (the default: wherever they were created), auto (the SMT siblings of the host's\n"
                 "                       core, then physical cores with no worker; never a CPU that shares a core with a\n"
                 "                       worker; nothing is done when none is spare) or a CPU list such as 24,26 (Linux; the\n"
                 "                       host's and the workers' CPUs are dropped from it).  Moves threads only, never a\n"
                 "                       result.  ARCHI_AUX_CPUS sets it too.\n"
                 "  --pool-tasks N       Batched CPU expert tasks per GU/Down phase (0..4096). Default 0 =\n"
                 "                       3 per participating thread; positive counts are capped by row count.\n"
                 "  --mmap-experts       the low-RAM mode: the experts from the files through the OS page cache\n"
                 "                       (experts.bin, or a native pack's GGUF files in place) instead of a\n"
                 "                       copy of them all in RAM; the GPU cache holds the most used\n"
                 "  --resident-budget-gib N  with it: the experts the GPU cache does not hold copied into RAM\n"
                 "                       in the profile's order while they fit N GiB (at most the free RAM\n"
                 "                       less 8 GiB); the rest are read from the files\n"
                 "  --resident-experts   the same with as much RAM as is free (less 8 GiB)\n"
                 "  --resident-cpu-experts  cache the static GPU cache's misses in ordinary RAM (with --mmap-experts)\n"
                 "  --shared-expert-arena FILE  share completed expert weights between Linux processes\n"
                 "  --coupled-draft / --no-coupled-draft  sample MTP drafts with the target's chain (default: off)\n"
                 "  --adapt-min-gain F   the adaptive tier swaps an expert in only when its decayed routing count\n"
                 "                       beats the one it replaces by more than F (default 1.5; higher = fewer swaps)\n"
                 "  --adapt-async 0|1    --serve with the resident RAM mode: the adaptive tier's swaps advance\n"
                 "                       between verify windows instead of a window waiting for a whole round (on\n"
                 "                       by default where it applies; not bit-exact run to run). 0 = the blocking tier.\n");
}


enum class EarlyAction { none, version, hw_bench, kernel_bench };

struct EarlyScanResult {
    EarlyAction action = EarlyAction::none;
    std::string gpu_pci;        ///< the value after the first --gpu (when has_gpu_pci)
    bool has_gpu_pci = false;   ///< a --gpu with a value after it was given
    std::string bench_pack;     ///< the last --pack value (for hw_bench / kernel_bench)
    std::string bench_native;   ///< the last --native value (for hw_bench)
};

/// What main() had to do before the option loop, without doing it: `--version` / `-V` among the first two arguments
/// (the action is then `version` and nothing else is looked at, as before: it returned before --gpu was applied);
/// the first `--gpu ADDR`; and the first `--hw-bench` / `--kernel-bench` with the last --pack / --native values.
inline EarlyScanResult scan_early_args(int argc, const char* const* argv) {
    EarlyScanResult r;
    for (int i = 1; i < argc && i < 3; ++i) {
        if (std::strcmp(argv[i], "--version") == 0 || std::strcmp(argv[i], "-V") == 0) {
            r.action = EarlyAction::version;
            return r;
        }
    }
    for (int i = 1; i + 1 < argc; ++i)
        if (std::string(argv[i]) == "--gpu") {
            r.gpu_pci = argv[i + 1];
            r.has_gpu_pci = true;
            break;
        }
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a != "--hw-bench" && a != "--kernel-bench") continue;
        for (int j = 1; j + 1 < argc; ++j) {
            if (std::string(argv[j]) == "--pack") r.bench_pack = argv[j + 1];
            if (std::string(argv[j]) == "--native") r.bench_native = argv[j + 1];
        }
        r.action = a == "--hw-bench" ? EarlyAction::hw_bench : EarlyAction::kernel_bench;
        return r;
    }
    return r;
}

inline EarlyScanResult scan_early_args(int argc, char** argv) {
    return scan_early_args(argc, static_cast<const char* const*>(argv));
}

struct ParseResult {
    enum class Status { ok, help, error };
    Status status = Status::ok;
    int exit_code = 0;
    std::string error_message;          ///< without the trailing newline; the caller prints it to stderr
    bool print_usage_on_error = false;  ///< the caller prints the usage after the message
};

/// Hooks for the two checks that need engine code the MIT header must not include.  Both are optional; they run at the
/// same point of the argument order as the original inline calls did.
struct ParseHooks {
    /// --aux-cpus: true when the spec parses (strata::aux_cpus::parse_spec); on false `err` is the message
    bool (*validate_aux_cpus)(const std::string& spec, std::string& err) = nullptr;
    /// --prefill-cpu-share: called with the share (-1 = auto) as strata::prefill::set_cpu_share
    void (*set_prefill_cpu_share)(double share) = nullptr;
};

namespace detail {

/// A positive decimal int64, with no sign, whitespace, suffix or overflow (strata::program::logits_selection::parse_stride).
inline bool parse_stride(std::string_view text, int64_t& result) {
    if (text.empty() || text.front() < '0' || text.front() > '9') return false;
    int64_t value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || value <= 0) return false;
    result = value;
    return true;
}

}  // namespace detail

/// `--tokens` / `--eos-ids` list: comma or white-space separated non-negative ids (serve_proto::parse_token_ids).
inline bool parse_i64_list(const char* s, std::vector<int64_t>& out, std::string& err) {
    return archi_own::serve_proto::parse_token_ids(std::string_view(s), out, err);
}

/// The option loop of `strata generate`, without exit(): the first error stops it and comes back in the result.
/// `have_tokens` / `have_logits_stride` are in-out so the caller can see what was supplied.
inline ParseResult parse_cli_args(int argc, const char* const* argv, Options& o, bool& have_tokens,
                                  bool& have_logits_stride, const ParseHooks& hooks = {}) {
    ParseResult res;
    auto fail = [&](std::string msg, bool with_usage = false) -> ParseResult {
        res.status = ParseResult::Status::error;
        res.exit_code = 2;
        res.error_message = std::move(msg);
        res.print_usage_on_error = with_usage;
        return res;
    };
    // Top-n-sigma: ARCHI_TOP_NSIGMA (compat ARCH_TOP_NSIGMA) seeds the default; --top-nsigma overrides it below.
    {
        const char* tn = archi::env::get("ARCHI_TOP_NSIGMA");
        if (tn == nullptr || *tn == '\0') tn = archi::env::get("ARCH_TOP_NSIGMA");
        if (tn != nullptr && *tn != '\0') {
            char* end = nullptr;
            const float v = std::strtof(tn, &end);
            if (end != tn && std::isfinite(v)) o.top_nsigma = v;
        }
    }
    bool batch_cli_set = false;
    bool ephemeral_cli_set = false;   // --batch / --slots given: ARCHI_BATCH does not override it
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        bool missing = false;
        const char* missing_what = nullptr;
        // the original exited inside next(); here a missing value is noted, "" is returned, and the branch's own checks
        // that could report another error first are guarded by `missing`; every branch ends at the check below
        auto next = [&](const char* what) -> const char* {
            if (i + 1 >= argc) { missing = true; missing_what = what; return ""; }
            return argv[++i];
        };
        auto missing_error = [&]() { return fail(std::string(missing_what) + " needs a value"); };
        if (a == "--help" || a == "-h") { res.status = ParseResult::Status::help; res.exit_code = 0; return res; }
        else if (a == "--pack") o.pack = next("--pack");
        else if (a == "--tokens") {
            if (have_tokens) return fail("supply one token input only");
            const char* v = next("--tokens");
            if (missing) return missing_error();
            std::string e;
            if (!parse_i64_list(v, o.tokens, e)) return fail(e);
            have_tokens = true;
        }
        else if (a == "--tokens-file") {
            if (have_tokens) return fail("supply one token input only");
            const char* v = next("--tokens-file");
            if (missing) return missing_error();
            std::ifstream input(v);
            if (!input) return fail("cannot open token file");
            std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
            if (input.bad()) return fail("cannot read token file");
            std::string error;
            if (text.find('\0') != std::string::npos || !parse_i64_list(text.c_str(), o.tokens, error))
                return fail("malformed token file: " + error);
            have_tokens = true;
        }
        else if (a == "--max-new") o.max_new = std::strtoll(next("--max-new"), nullptr, 10);
        else if (a == "--max-context") o.max_context = std::strtoll(next("--max-context"), nullptr, 10);
        else if (a == "--rope-scaling") o.rope_scaling = next("--rope-scaling");
        else if (a == "--rope-scale") o.rope_scale = std::strtod(next("--rope-scale"), nullptr);
        else if (a == "--rope-freq-base") o.rope_freq_base = std::strtod(next("--rope-freq-base"), nullptr);
        else if (a == "--rope-freq-scale") o.rope_freq_scale = std::strtod(next("--rope-freq-scale"), nullptr);
        else if (a == "--yarn-orig-ctx") o.yarn_orig_ctx = std::strtod(next("--yarn-orig-ctx"), nullptr);
        else if (a == "--yarn-ext-factor") o.yarn_ext_factor = std::strtod(next("--yarn-ext-factor"), nullptr);
        else if (a == "--yarn-attn-factor") o.yarn_attn_factor = std::strtod(next("--yarn-attn-factor"), nullptr);
        else if (a == "--yarn-beta-fast") o.yarn_beta_fast = std::strtod(next("--yarn-beta-fast"), nullptr);
        else if (a == "--yarn-beta-slow") o.yarn_beta_slow = std::strtod(next("--yarn-beta-slow"), nullptr);
        else if (a == "--greedy") o.greedy = true;
        else if (a == "--seed") { o.seed = (uint64_t) std::strtoll(next("--seed"), nullptr, 10); o.greedy = false; }
        else if (a == "--top-k") o.top_k = (int) std::strtol(next("--top-k"), nullptr, 10);
        else if (a == "--top-p") o.top_p = (float) std::strtod(next("--top-p"), nullptr);
        else if (a == "--top-nsigma") o.top_nsigma = (float) std::strtod(next("--top-nsigma"), nullptr);
        else if (a == "--temperature") o.temperature = (float) std::strtod(next("--temperature"), nullptr);
        else if (a == "--dump-logits") o.dump_logits = next("--dump-logits");
        else if (a == "--logits-stride") {
            if (have_logits_stride) return fail("--logits-stride must be supplied only once");
            const char* v = next("--logits-stride");
            if (missing) return missing_error();
            if (!detail::parse_stride(v, o.logits_stride)) return fail("--logits-stride requires a positive decimal int64");
            have_logits_stride = true;
        }
        else if (a == "--dump-residual") o.dump_residual = next("--dump-residual");
        else if (a == "--dump-mixed") o.dump_mixed = next("--dump-mixed");
        else if (a == "--dump-layers") o.dump_layers = next("--dump-layers");
        else if (a == "--dump-halves") o.dump_halves = next("--dump-halves");
        else if (a == "--dump-routing") o.dump_routing = next("--dump-routing");
        else if (a == "--ple-gguf") o.ple_gguf = next("--ple-gguf");
        else if (a == "--no-ple") o.no_ple = true;
        else if (a == "--ple-io") { o.ple_io = next("--ple-io"); o.ple_io_explicit = true; }
        else if (a == "--embd-gguf") o.embd_gguf = next("--embd-gguf");
        else if (a == "--ple-row-cache") o.ple_row_cache = std::strtoll(next("--ple-row-cache"), nullptr, 10);
        else if (a == "--ple-inflight") o.ple_inflight = (int) std::strtol(next("--ple-inflight"), nullptr, 10);
        else if (a == "--ple-delay-us") o.ple_delay_us = std::strtod(next("--ple-delay-us"), nullptr);
        else if (a == "--ple-sync-submit") o.ple_sync_submit = true;
        else if (a == "--kv") o.kv = next("--kv");
        else if (a == "--kv-resident") o.kv_resident = std::strtoll(next("--kv-resident"), nullptr, 10);
        else if (a == "--kv-grow") o.kv_grow = 1;
        else if (a == "--no-kv-grow") o.kv_grow = 0;
        else if (a == "--stream-token") o.stream_token = true;
        else if (a == "--check-logits") o.check_logits = true;
        else if (a == "--gr-fp32-activations") o.gr_fp32_activations = true;
        else if (a == "--gr-native-mmvf") o.gr_native_mmvf = true;
        else if (a == "--native-bf16") o.native_bf16 = true;
        else if (a == "--native-bf16-extra") o.native_bf16_extra = true;
        else if (a == "--native-ple-key") o.native_ple_key = true;
        else if (a == "--native-moe-combine") o.native_moe_combine = true;
        else if (a == "--native-gdn") o.native_gdn = true;
        else if (a == "--native-flash-attn-short") o.native_flash_attn_short = true;
        else if (a == "--native-qsa-indexer") o.native_qsa_indexer = true;
        else if (a == "--native-qsa") o.native_qsa = true;
        else if (a == "--native-rope") o.native_rope = true;
        else if (a == "--native-ple-postops") o.native_ple_postops = true;
        else if (a == "--native-router") o.native_router = true;
        else if (a == "--cpu-oracle-q8-0") o.cpu_oracle_q8_0 = true;
        else if (a == "--native") o.native_preset = next("--native");
        else if (a == "--native-head-gguf") o.native_head_gguf = next("--native-head-gguf");
        else if (a == "--native-dense-gguf") o.native_dense_gguf.push_back(next("--native-dense-gguf"));
        else if (a == "--no-capture") o.no_capture = true;
        else if (a == "--no-pool") o.no_pool = true;
        else if (a == "--sync-every-layer") o.sync_every_layer = true;
        else if (a == "--stage-timing") o.stage_timing = true;
        else if (a == "--graph-only") o.graph_only = true;
        else if (a == "--gpu-only-full") o.gpu_only_full = true;
        else if (a == "--pool-workers") {
            o.pool_workers = (int) std::strtol(next("--pool-workers"), nullptr, 10);
            o.pool_workers_given = true;
        }
        else if (a == "--pool-cores") o.pool_cores = next("--pool-cores");
        else if (a == "--aux-cpus") {
            o.aux_cpus = next("--aux-cpus");
            if (missing) return missing_error();
            std::string aerr;
            if (hooks.validate_aux_cpus != nullptr && !hooks.validate_aux_cpus(o.aux_cpus, aerr))
                return fail("architec generate: " + aerr);
        }
        else if (a == "--pool-tasks") {
            const char* v = next("--pool-tasks");
            if (missing) return missing_error();
            char* end = nullptr;
            const long tasks = std::strtol(v, &end, 10);
            if (end == v || *end != '\0' || tasks < 0 || tasks > kMaxPoolTasks)
                return fail("architec generate: --pool-tasks expects an integer in 0..4096 (0 = automatic)");
            o.pool_tasks = (int) tasks;
        }
        else if (a == "--no-host-worker") o.no_host_worker = true;
        else if (a == "--expert-cache") {
            const std::string v = next("--expert-cache");
            o.expert_cache = (v == "auto") ? -1 : (int) std::strtol(v.c_str(), nullptr, 10);
        }
        else if (a == "--expert-cache-device1") o.expert_cache_remote[0] = (int) std::strtol(next("--expert-cache-device1"), nullptr, 10);
        else if (a == "--expert-cache-device2") o.expert_cache_remote[1] = (int) std::strtol(next("--expert-cache-device2"), nullptr, 10);
        else if (a == "--expert-cache-device3") o.expert_cache_remote[2] = (int) std::strtol(next("--expert-cache-device3"), nullptr, 10);
        else if (a == "--expert-cache-remote-placement")
            o.expert_cache_remote_placement = next("--expert-cache-remote-placement");
        else if (a == "--vram-elastic") o.vram_elastic = true;
        else if (a == "--vram-segment-mib") o.vram_segment_mib = std::strtoll(next("--vram-segment-mib"), nullptr, 10);
        else if (a == "--vram-free-mib") o.vram_free_mib = std::max<int64_t>(0, std::strtoll(next("--vram-free-mib"), nullptr, 10));
        else if (a == "--vram-budget-mib") o.vram_budget_mib = std::max<int64_t>(0, std::strtoll(next("--vram-budget-mib"), nullptr, 10));
        else if (a == "--vram-reserve-mib") {
            o.vram_reserve_mib = (int) std::strtol(next("--vram-reserve-mib"), nullptr, 10);
            o.vram_reserve_given = true;
        }
        else if (a == "--vram-reserve-later-mib")
            o.vram_reserve_later_mib = (int) std::strtol(next("--vram-reserve-later-mib"), nullptr, 10);
        else if (a == "--prefill") {
            const std::string v = next("--prefill");
            o.prefill_auto = v == "auto";
            o.prefill_chunk = o.prefill_auto ? 8192 : std::strtoll(v.c_str(), nullptr, 10);
        }
        else if (a == "--no-split-rows") o.no_split_rows = true;
        else if (a == "--no-prefill-borrow") o.no_prefill_borrow = true;
        else if (a == "--prefill-until") o.prefill_until = std::strtoll(next("--prefill-until"), nullptr, 10);
        else if (a == "--prefill-experts") o.prefill_experts = (int) std::strtol(next("--prefill-experts"), nullptr, 10);
        else if (a == "--prefill-cpu-share") {
            const std::string v = next("--prefill-cpu-share");
            if (missing) return missing_error();
            if (hooks.set_prefill_cpu_share != nullptr)
                hooks.set_prefill_cpu_share(v == "auto" ? -1.0 : std::max(0.0, std::strtod(v.c_str(), nullptr)));
        }
        else if (a == "--dump-final-r") o.dump_final_r = next("--dump-final-r");
        else if (a == "--spec") {
            o.spec = (int) std::strtol(next("--spec"), nullptr, 10);
            o.spec_raw = o.spec;
            o.spec_given = true;
        }
        else if (a == "--batch" || a == "--slots") {
            const char* bv = next(a.c_str());
            batch_cli_set = true;
            if (std::strcmp(bv, "auto") == 0) { o.batch_auto = true; o.batch = 0; }
            else { o.batch_auto = false; o.batch = (int) std::strtol(bv, nullptr, 10); }
        }
        else if (a == "--batch-groups") {
            const char* bgv = next(a.c_str());
            if (missing) return missing_error();
            o.batch_groups_set = true;
            if (std::strcmp(bgv, "auto") == 0) o.batch_groups_auto = true;
            else o.batch_groups = (int) std::strtol(bgv, nullptr, 10);
        }
        else if (a == "--batch-mtp") o.batch_mtp = 1;
        else if (a == "--no-batch-mtp") o.batch_mtp = 0;
        else if (a == "--batch-cpu-split") {
            const char* v = next(a.c_str());
            if (missing) return missing_error();
            char* e = nullptr;
            o.batch_cpu_split[0] = (int) std::strtol(v, &e, 10);
            o.batch_cpu_split[1] = e != v && *e == ',' ? (int) std::strtol(e + 1, nullptr, 10) : 0;
            if (o.batch_cpu_split[0] < 1 || o.batch_cpu_split[1] < 1)
                return fail("architec generate: --batch-cpu-split takes N0,N1 (CPU workers for each stage)");
        }
        else if (a == "--spec-oracle") o.spec_oracle = next("--spec-oracle");
        else if (a == "--spec-corrupt") o.spec_corrupt = (int) std::strtol(next("--spec-corrupt"), nullptr, 10);
        else if (a == "--spec-follow") o.spec_follow = next("--spec-follow");
        else if (a == "--window-hashes") o.window_hashes = next("--window-hashes");
        else if (a == "--mtp") o.mtp = next("--mtp");
        else if (a == "--mtp-window") o.mtp_window = std::strtoll(next("--mtp-window"), nullptr, 10);
        else if (a == "--pcie-frac") o.pcie_frac = std::strtod(next("--pcie-frac"), nullptr);
        else if (a == "--adapt-every") {
            o.adapt_every = (int) std::strtol(next("--adapt-every"), nullptr, 10);
            o.adapt_every_given = true;
        }
        else if (a == "--adapt-decay") o.adapt_decay = std::strtof(next("--adapt-decay"), nullptr);
        else if (a == "--adapt-min-gain") o.adapt_min_gain = std::strtof(next("--adapt-min-gain"), nullptr);
        else if (a == "--adapt-async") o.adapt_async = std::strtol(next("--adapt-async"), nullptr, 10) != 0 ? 1 : 0;
        else if (a == "--spec-min-p") o.spec_min_p = std::strtod(next("--spec-min-p"), nullptr);
        else if (a == "--spec-window") {
            o.spec_window = next("--spec-window");
            if (missing) return missing_error();
            o.spec_window_given = true;
            if (o.spec_window != "auto" && o.spec_window != "min-p")
                return fail("architec generate: --spec-window takes auto or min-p, not " + o.spec_window);
        }
        else if (a == "--stop-eos") o.stop_eos = true;
        else if (a == "--spec-split") o.spec_split = true;
        else if (a == "--layer-split") o.layer_split = next("--layer-split");
        else if (a == "--gpu") (void) next("--gpu");   // applied at startup, before the runtime
        else if (a == "--split-device") o.split_device = next("--split-device");
        else if (a == "--split-order") o.split_order_given = std::strcmp(next("--split-order"), "as-given") == 0;
        else if (a == "--pcie-mode") o.pcie_mode = next("--pcie-mode");
        else if (a == "--serve") o.serve = true;
        else if (a == "--vision") o.vision = true;
        else if (a == "--session-save-reclaim") o.session_save_reclaim = true;
        else if (a == "--prompt-cache") o.prompt_cache = std::max(0, (int) std::strtol(next("--prompt-cache"), nullptr, 10));
        else if (a == "--conversation-cache-mib" || a == "--conversation-cache-slots" ||
                 a == "--conversation-cache-min-free-mib" || a == "--conversation-cache-min-tokens" ||
                 a == "--conversation-save-checkpoints" ||
                 a == "--conversation-save-mib" || a == "--conversation-save-hours" || a == "--session-min-free-mib" ||
                 a == "--conversation-cache-park-gain" || a == "--memory-limit-mib") {
            const std::string value = next(a.c_str());
            if (missing) return missing_error();
            int64_t parsed = 0;
            const auto result = std::from_chars(value.data(), value.data() + value.size(), parsed);
            const int64_t limit = a == "--conversation-cache-slots" || a == "--conversation-save-checkpoints" ||
                                          a == "--conversation-cache-min-tokens" || a == "--conversation-cache-park-gain"
                                      ? INT32_MAX
                                  : a == "--conversation-save-hours" ? INT64_MAX / 3600
                                                                     : INT64_MAX / (int64_t{1024} * 1024);
            if (result.ec != std::errc{} || result.ptr != value.data() + value.size() || parsed < 0 || parsed > limit)
                return fail(a + " needs a nonnegative integer within range");
            if (a == "--conversation-cache-mib") o.conversation_cache_mib = parsed;
            else if (a == "--conversation-cache-min-free-mib") o.conversation_cache_min_free_mib = parsed;
            else if (a == "--conversation-cache-min-tokens") o.conversation_cache_min_tokens = parsed;
            else if (a == "--conversation-cache-park-gain") o.conversation_cache_park_gain = parsed;
            else if (a == "--conversation-save-checkpoints") o.conversation_save_checkpoints = (int) parsed;
            else if (a == "--conversation-save-mib") o.conversation_save_mib = parsed;
            else if (a == "--conversation-save-hours") o.conversation_save_hours = parsed;
            else if (a == "--session-min-free-mib") o.session_min_free_mib = parsed;
            else if (a == "--memory-limit-mib") o.memory_limit_mib = parsed;
            else o.conversation_cache_slots = (int) parsed;
        }
        else if (a == "--conversation-save") o.conversation_save = next("--conversation-save");
        else if (a == "--conversation-save-compress") o.conversation_save_compress = true;
        else if (a == "--prompt-cache-tail") o.prompt_cache_tail = true;
        else if (a == "--prompt-cache-spread") o.prompt_cache_spread = true;
        else if (a == "--prompt-cache-every") o.prompt_cache_every = std::max<int64_t>(0, std::strtoll(next("--prompt-cache-every"), nullptr, 10));
        else if (a == "--prompt-cache-root") o.prompt_cache_root = std::max<int64_t>(0, std::strtoll(next("--prompt-cache-root"), nullptr, 10));
        else if (a == "--turn-token") o.turn_token = std::strtoll(next("--turn-token"), nullptr, 10);
        else if (a == "--tail-role-token") o.tail_role_token = std::strtoll(next("--tail-role-token"), nullptr, 10);
        else if (a == "--short-read") {
            o.short_read = std::max<int64_t>(0, std::strtoll(next("--short-read"), nullptr, 10));
            o.short_read_given = true;
        }
        else if (a == "--pipeline-windows") o.pipeline_windows = std::max(0, std::min(2, (int) std::strtol(next("--pipeline-windows"), nullptr, 10)));
        else if (a == "--suffix-draft") {
            o.suffix_draft = std::max(0, (int) std::strtol(next("--suffix-draft"), nullptr, 10));
            o.suffix_draft_given = true;
        }
        else if (a == "--mtp-max-t") o.mtp_max_t = std::max(0, (int) std::strtol(next("--mtp-max-t"), nullptr, 10));
        else if (a == "--lookup-chain") {
            o.lookup_chain = std::clamp((int) std::strtol(next("--lookup-chain"), nullptr, 10), 0, 7);
            o.lookup_chain_given = true;
        }
        else if (a == "--lookup-chain-min") o.lookup_chain_min = std::max(3, (int) std::strtol(next("--lookup-chain-min"), nullptr, 10));
        else if (a == "--mtp-hnorm") {
            const std::string v = next("--mtp-hnorm");
            if (missing) return missing_error();
            if (v != "pooled" && v != "stream") return fail("architec generate: --mtp-hnorm takes pooled or stream");
            o.mtp_hnorm_stream = v == "stream";
        } else if (a == "--draft-vocab") {
            const std::string v = next("--draft-vocab");
            if (missing) return missing_error();
            o.draft_vocab = v;
        } else if (a == "--mtp-adaptive-window") {
            std::string v = next("--mtp-adaptive-window");
            if (missing) return missing_error();
            for (char& c : v) c = (char) std::tolower((unsigned char) c);
            if (v == "auto") o.mtp_adaptive_window = "auto";
            else if (v == "on" || v == "1" || v == "true" || v == "yes") o.mtp_adaptive_window = "on";
            else if (v == "off" || v == "0" || v == "false" || v == "no" || v == "none") o.mtp_adaptive_window = "off";
            else if (v == "b70") o.mtp_adaptive_window = "b70";
            else return fail("architec generate: --mtp-adaptive-window takes auto, on, off, or b70");
        }
        else if (a == "--cvec-tap-in") o.cvec_tap_in = next("--cvec-tap-in");
        else if (a == "--cvec-tap-out") o.cvec_tap_out = next("--cvec-tap-out");
        else if (a == "--control-vector") o.cvec_files.push_back({next("--control-vector"), 1.0f});
        else if (a == "--control-vector-scaled") {
            // FILE:SCALE, comma-separated; the last colon separates the scale from the path
            const char* v = next("--control-vector-scaled");
            if (missing) return missing_error();
            std::stringstream list(v);
            std::string item;
            while (std::getline(list, item, ',')) {
                const size_t colon = item.rfind(':');
                char* end = nullptr;
                const float sc = colon == std::string::npos ? 0.0f : std::strtof(item.c_str() + colon + 1, &end);
                if (colon == std::string::npos || colon == 0 || end == item.c_str() + colon + 1 || *end != '\0')
                    return fail("--control-vector-scaled: expected FILE:SCALE, got '" + item + "'");
                o.cvec_files.push_back({item.substr(0, colon), sc});
            }
        }
        else if (a == "--control-vector-layer-range") {
            o.cvec_first = (int) std::strtol(next("--control-vector-layer-range"), nullptr, 10);
            if (missing) return missing_error();
            o.cvec_last = (int) std::strtol(next("--control-vector-layer-range"), nullptr, 10);
        }
        else if (a == "--cvec-mode") {
            const std::string m = next("--cvec-mode");
            if (missing) return missing_error();
            if (m == "project") o.cvec_mode = 0;
            else if (m == "add") o.cvec_mode = 1;
            else return fail("--cvec-mode: add or project, got '" + m + "'");
        }
        else if (a == "--cvec-dir") {
            const std::string d = next("--cvec-dir");
            if (missing) return missing_error();
            if (d == "per-layer") o.cvec_single = -1;
            else if (d == "shared") o.cvec_single = -2;
            else if (d.rfind("single:", 0) == 0) o.cvec_single = (int) std::strtol(d.c_str() + 7, nullptr, 10);
            else return fail("--cvec-dir: per-layer, shared, or single:L, got '" + d + "'");
        }
        else if (a == "--cvec-scale2") {
            const std::string s = next("--cvec-scale2");
            if (missing) return missing_error();
            char* end = nullptr;
            const float v = std::strtof(s.c_str(), &end);
            if (end == s.c_str() || *end != '\0' || !std::isfinite(v))
                return fail("--cvec-scale2: finite float expected, got '" + s + "'");
            o.cvec_scale2 = v;
            o.cvec_scale2_set = true;
        }
        else if (a == "--loop-adapter") {
            o.loop_adapter = next("--loop-adapter");
            if (missing) return missing_error();
            if (o.loop_adapter.empty()) return fail("--loop-adapter: a path is required");
        }
        else if (a == "--loop-mode") {
            const std::string m = next("--loop-mode");
            if (missing) return missing_error();
            archi_own::q4_loop::LoopMode lm;
            if (!archi_own::q4_loop::parse_loop_mode(m, lm)) return fail("--loop-mode: off, auto or fixed, got '" + m + "'");
            o.loop_mode = m;
        }
        else if (a == "--loop-passes") {
            const char* v = next("--loop-passes");
            if (missing) return missing_error();
            char* end = nullptr;
            const long n = std::strtol(v, &end, 10);
            if (end == v || *end != '\0' || n < 1 || n > 3) return fail(std::string("--loop-passes: 1, 2 or 3, got '") + v + "'");
            o.loop_passes = (int) n;
        }
        else if (a == "--loop-tau-p1" || a == "--loop-tau-p2" || a == "--loopcd-omega") {
            const char* v = next(a == "--loop-tau-p1" ? "--loop-tau-p1" : a == "--loop-tau-p2" ? "--loop-tau-p2" : "--loopcd-omega");
            if (missing) return missing_error();
            char* end = nullptr;
            const float f = std::strtof(v, &end);
            if (end == v || *end != '\0' || !std::isfinite(f)) return fail(a + ": a finite number, got '" + v + "'");
            if (a != "--loopcd-omega" && (f < 0.0f || f > 4.0f)) return fail(a + ": a threshold in [0, 4], got '" + v + "'");
            if (a == "--loop-tau-p1") o.loop_tau_p1 = f;
            else if (a == "--loop-tau-p2") o.loop_tau_p2 = f;
            else o.loopcd_omega = f;
        }
        else if (a == "--loop-cache-mode") {
            const std::string m = next("--loop-cache-mode");
            if (missing) return missing_error();
            archi_own::q4_loop::LoopCacheMode cm;
            if (!archi_own::q4_loop::parse_loop_cache_mode(m, cm)) return fail("--loop-cache-mode: commit_p1 or isolated, got '" + m + "'");
            o.loop_cache_mode = m;
        }
        else if (a == "--loop-prefill") {
            const std::string m = next("--loop-prefill");
            if (missing) return missing_error();
            archi_own::q4_loop::LoopPrefillMode pm;
            if (!archi_own::q4_loop::parse_loop_prefill_mode(m, pm)) return fail("--loop-prefill: same or off, got '" + m + "'");
            o.loop_prefill = m;
        }
        else if (a == "--loopcd-ref") {
            const std::string m = next("--loopcd-ref");
            if (missing) return missing_error();
            archi_own::q4_loop::LoopCdRef rf;
            if (!archi_own::q4_loop::parse_loop_cd_ref(m, rf)) return fail("--loopcd-ref: first or prev, got '" + m + "'");
            o.loopcd_ref = m;
        }
        else if (a == "--no-spec-split") o.spec_split = false;
        else if (a == "--eos-ids") {
            const char* v = next("--eos-ids");
            if (missing) return missing_error();
            std::string e;
            if (!parse_i64_list(v, o.eos_ids, e)) return fail("--eos-ids: " + e);
            o.stop_eos = true;
        }
        else if (a == "--adapt-swaps") o.adapt_swaps = (int) std::strtol(next("--adapt-swaps"), nullptr, 10);
        else if (a == "--expert-cache-cpu-order") o.expert_cache_cpu_order = true;
        else if (a == "--expert-cache-per-layer") o.expert_cache_per_layer = true;
        else if (a == "--no-hit-poke") o.no_hit_poke = true;
        else if (a == "--expert-profile") o.expert_profile = next("--expert-profile");
        else if (a == "--expert-profile-save") o.expert_profile_save = next("--expert-profile-save");
        else if (a == "--expert-profile-save-every")
            o.expert_profile_save_min = std::strtod(next("--expert-profile-save-every"), nullptr);
        else if (a == "--gpu-stages") o.gpu_stages = true;
        else if (a == "--coupled-draft") o.coupled_draft = true;
        else if (a == "--no-coupled-draft") o.coupled_draft = false;
        else if (a == "--shared-expert-arena") o.shared_expert_arena = next("--shared-expert-arena");
        else if (a == "--resident-cpu-experts") { o.mmap_experts = o.resident_cpu_experts = true; o.resident_gib = -1; }
        else if (a == "--mmap-experts") o.mmap_experts = true;
        else if (a == "--resident-experts") { o.mmap_experts = o.resident_pin = true; o.resident_gib = -1; }
        else if (a == "--resident-budget-gib") {
            o.mmap_experts = o.resident_pin = true;
            o.resident_gib = std::strtod(next("--resident-budget-gib"), nullptr);
            if (missing) return missing_error();
            if (!(o.resident_gib > 0)) return fail("architec generate: --resident-budget-gib takes a positive number of GiB");
        }
        else if (a == "--stats") o.stats = true;
        else if (a == "--shared-late") o.shared_late = true;
        else if (a == "--keep-canonical") o.keep_canonical = true;
        else if (a == "--no-token-graph") o.no_token_graph = true;
        else if (a == "--no-fused-gr") o.no_fused_gr = true;
        else if (a == "--no-fast-attn") o.no_fast_attn = true;
        else if (a == "--no-publish-kernel") o.no_publish_kernel = true;
        else if (a == "--no-fused-gdn") o.no_fused_gdn = true;
        else if (a == "--no-fast-select") o.no_fast_select = true;
        else if (a == "--ephemeral") { o.ephemeral = true; ephemeral_cli_set = true; }
        else if (a == "--no-ephemeral") { o.ephemeral = false; ephemeral_cli_set = true; }
        else {
            // An unknown flag is an ERROR and not a warning: a typo'd `--max-neww` that silently generated 16
            // tokens would look like a working run.
            if (a == "--stream-experts")   // upstream's sycl/ engine's flag, in configs carried over from it
                return fail("unknown argument: " + a + " (an option of upstream's SYCL port; the nearest here is "
                            "--mmap-experts, the experts read from the files through the OS page cache)");
            return fail("unknown argument: " + a, true);
        }
        if (missing) return missing_error();   // the value of the option just handled was absent
    }
    // Wave 3c: ARCHI_BATCH (0 | auto | N >= 2) when the flag was not given; ARCHI_BATCH_DISABLE=1 beats both.
    if (!batch_cli_set) {
        if (const char* ev = archi::env::get("ARCHI_BATCH"); ev != nullptr && *ev != '\0') {
            if (std::strcmp(ev, "auto") == 0) { o.batch_auto = true; o.batch = 0; }
            else {
                char* ee = nullptr;
                const long n = std::strtol(ev, &ee, 10);
                if (ee != ev && *ee == '\0') {
                    if (n == 0) { o.batch_auto = false; o.batch = 0; }
                    else if (n >= 2) { o.batch_auto = false; o.batch = (int) n; }
                }
            }
        }
    }
    if (const char* kv = archi::env::get("ARCHI_BATCH_DISABLE"); kv != nullptr && *kv != '\0' && std::strcmp(kv, "0") != 0) {
        o.batch = 0;
        o.batch_auto = false;
    }
    if (!ephemeral_cli_set && archi_own::q4_ephemeral::parse_ephemeral_env()) {
        o.ephemeral = true;
    }
    if (o.ephemeral) {
        archi_own::q4_ephemeral::apply_ephemeral_lockdown(o);
    } else {
        archi_own::q4_ephemeral::set_runtime_ephemeral_active(false);
    }
    return res;
}

/// `char**` from main() converts to `const char* const*` implicitly; this overload only makes that call explicit.
inline ParseResult parse_cli_args(int argc, char** argv, Options& o, bool& have_tokens, bool& have_logits_stride,
                                  const ParseHooks& hooks = {}) {
    return parse_cli_args(argc, static_cast<const char* const*>(argv), o, have_tokens, have_logits_stride, hooks);
}

}  // namespace archi_own::cli
