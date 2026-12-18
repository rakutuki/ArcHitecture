#!/usr/bin/env python3
# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Mistral 5 Nano (NemoChonk) MoE Expert Activation Profiler & Placement Analyzer.

Generates a diverse ~16K-token representative workload (strictly disjoint from tools/bench_h_vs_m5.py
benchmark prompts to prevent any data leakage), streams it to a running M5 server started with
`--dump-expert-freq <json>`, and analyzes expected L1 hit rate & per-layer slot distribution
under non-uniform global frequency placement with per-layer floor guarantee.

Pure Python standard library only (zero third-party dependencies).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import urllib.error
import urllib.request
from typing import Any


# ---- Strictly disjoint calibration corpus (~16K tokens across JA, EN, C++/SYCL, long code, Tool Calling, JSON) ----

_LONG_CPP_KERNEL_SNIPPET = """
// Sample synthetic ring-buffer & tiled matrix kernel (calibration text only; unrelated to benchmark items)
#include <cstdint>
#include <vector>
#include <cmath>
#include <algorithm>

struct TelemetrySample {
    uint64_t timestamp_ns;
    uint32_t queue_depth;
    float throughput_gbps;
    float temp_celsius;
    uint16_t active_tiles;
    uint16_t stall_cycles;
};

class SlidingWindowStats {
public:
    explicit SlidingWindowStats(size_t cap) : buf_(cap), cap_(cap) {}
    void push(const TelemetrySample& s) {
        if (cap_ == 0) return;
        buf_[head_] = s;
        head_ = (head_ + 1) % cap_;
        if (count_ < cap_) ++count_;
    }
    double mean_throughput() const {
        if (count_ == 0) return 0.0;
        double sum = 0.0;
        for (size_t i = 0; i < count_; ++i) sum += buf_[i].throughput_gbps;
        return sum / static_cast<double>(count_);
    }
    double p95_stall() const {
        if (count_ == 0) return 0.0;
        std::vector<uint16_t> tmp(count_);
        for (size_t i = 0; i < count_; ++i) tmp[i] = buf_[i].stall_cycles;
        std::sort(tmp.begin(), tmp.end());
        size_t idx = (count_ * 95) / 100;
        if (idx >= count_) idx = count_ - 1;
        return static_cast<double>(tmp[idx]);
    }
private:
    std::vector<TelemetrySample> buf_;
    size_t cap_ = 0, head_ = 0, count_ = 0;
};

void tiled_scale_accumulate(const float* src, float* dst, size_t rows, size_t cols, float alpha, float beta) {
    constexpr size_t kTile = 64;
    for (size_t r0 = 0; r0 < rows; r0 += kTile) {
        const size_t r1 = std::min(rows, r0 + kTile);
        for (size_t c0 = 0; c0 < cols; c0 += kTile) {
            const size_t c1 = std::min(cols, c0 + kTile);
            for (size_t r = r0; r < r1; ++r) {
                const float* sr = src + r * cols;
                float* dr = dst + r * cols;
                for (size_t c = c0; c < c1; ++c) {
                    dr[c] = beta * dr[c] + alpha * std::tanh(sr[c] * 0.25f);
                }
            }
        }
    }
}
"""

_LONG_JA_TECH_DOC = (
    "分散ストレージシステムにおけるレプリケーション設計では、書き込みレイテンシと耐久性のトレードオフを"
    "慎重に評価する必要がある。同期レプリケーションはノード障害時のデータ損失をゼロに抑えられる一方、"
    "ネットワーク往復遅延がそのままクライアント応答時間に加算される。非同期レプリケーションは高い"
    "スループットを維持できるが、フェイルオーバー時に未反映ログの巻き戻しが発生し得るため、"
    "ワークロードごとの目標復旧時点（RPO）と目標復旧時間（RTO）を明文化した上で選択することが重要である。"
    "さらに、メタデータ管理とデータプレーンを分離し、チェックサム検証をバックグラウンドスクラブとして"
    "定期実行することで、サイレントデータ破損を早期に検知し修復できる。\n"
)

_LONG_EN_SYSTEMS_DOC = (
    "Modern GPU compute pipelines rely on hiding global memory latency through massive thread-level parallelism "
    "and careful register budgeting. When a work-group allocates excessive shared local memory or spills private "
    "arrays into scratch space, active occupancy drops sharply and memory controllers remain underutilized. "
    "Vectorized 128-bit loads aligned to cache-line boundaries minimize transaction splitting, while subgroup "
    "shuffles exchange intermediate reductions across lanes without incurring work-group barrier overhead. "
    "For sparse routing workloads, grouping tokens by target weight matrix amortizes DRAM reads across the batch "
    "and shifts execution from bandwidth-bound to compute-bound regimes.\n"
)

CALIB_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "query_weather_forecast",
            "description": "Retrieve 24-hour temperature and precipitation forecast for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "units": {"type": "string", "enum": ["metric", "imperial"]},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_inventory",
            "description": "Look up warehouse stock counts by SKU code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sku": {"type": "string"},
                    "warehouse": {"type": "string"},
                },
                "required": ["sku"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_calendar_note",
            "description": "Add a short reminder entry to a schedule.",
            "parameters": {
                "type": "object",
                "properties": {
                    "date": {"type": "string"},
                    "summary": {"type": "string"},
                },
                "required": ["date", "summary"],
            },
        },
    },
]


def build_calibration_requests() -> list[dict[str, Any]]:
    """Build ~16K-token diverse calibration workload (disjoint from bench_h_vs_m5.py)."""
    reqs: list[dict[str, Any]] = [
        # 1. Japanese technical & architecture explanations
        {
            "id": "cal_ja_01",
            "effort": "none",
            "max_tokens": 192,
            "prompt": "データベースのB+木インデックスとLSMツリーの読み書き特性の違いを、日本語で簡潔に解説してください。",
        },
        {
            "id": "cal_ja_02",
            "effort": "low",
            "max_tokens": 256,
            "prompt": "HTTP/2の多重化とHTTP/3（QUIC）のヘッドオブラインブロッキング解消の仕組みを比較して説明してください。",
        },
        {
            "id": "cal_ja_03",
            "effort": "none",
            "max_tokens": 192,
            "prompt": "OSの仮想記憶におけるTLB（Translation Lookaside Buffer）の役割と、ヒュージページが性能を改善する理由を説明してください。",
        },
        {
            "id": "cal_ja_04",
            "effort": "low",
            "max_tokens": 256,
            "prompt": "コンテナ技術におけるLinuxのnamespaceとcgroupの役割分担を具体例とともに日本語でまとめてください。",
        },
        # 2. Japanese business & summarization
        {
            "id": "cal_ja_biz_01",
            "effort": "none",
            "max_tokens": 192,
            "prompt": "新入社員向けの社内オリエンテーション開催案内メール（日時：来月第一月曜10時、場所：第2会議室）を作成してください。",
        },
        {
            "id": "cal_ja_biz_02",
            "effort": "none",
            "max_tokens": 192,
            "prompt": "次の文章を2文で要約してください：\n" + (_LONG_JA_TECH_DOC * 3),
        },
        # 3. English technical & analytical
        {
            "id": "cal_en_01",
            "effort": "none",
            "max_tokens": 192,
            "prompt": "Compare work-stealing thread pools with static partition scheduling for irregular task graphs in 4 concise bullet points.",
        },
        {
            "id": "cal_en_02",
            "effort": "low",
            "max_tokens": 256,
            "prompt": "Explain how per-row symmetric FP8 E4M3 quantization reduces quantization error compared to per-tensor scaling.",
        },
        {
            "id": "cal_en_03",
            "effort": "high",
            "max_tokens": 512,
            "prompt": "Derive the arithmetic intensity (FLOPs per byte) of a matrix multiplication C[M,N] = A[M,K] * B[K,N] when A and C are FP32 and B is FP8 (1 byte per weight), and find the crossover M where it becomes compute-bound on a 20 TFLOPS / 450 GB/s GPU.",
        },
        # 4. C++ / SYCL / Python code generation & review
        {
            "id": "cal_code_01",
            "effort": "low",
            "max_tokens": 256,
            "prompt": "Write a small C++20 function that computes a prefix sum in-place over `std::span<uint32_t>` and returns the total sum.",
        },
        {
            "id": "cal_code_02",
            "effort": "high",
            "max_tokens": 512,
            "prompt": "Write a minimal SYCL 2020 kernel that transposes a row-major float matrix [H, W] using a 16x16 SLM tile with +1 bank-conflict padding.",
        },
        {
            "id": "cal_code_03",
            "effort": "none",
            "max_tokens": 192,
            "prompt": "Write a Python generator that reads a large UTF-8 text file in 64 KiB chunks and yields complete lines without loading the entire file into memory.",
        },
        # 5. Long-context code + bilingual documents (~12K-14K prompt tokens total across 3 long prompts)
        {
            "id": "cal_long_cpp_01",
            "effort": "none",
            "max_tokens": 160,
            "prompt": "Review the following C++ telemetry and tiled kernel listing and list 3 concrete performance or numerical improvements:\n```cpp\n"
            + (_LONG_CPP_KERNEL_SNIPPET * 10)
            + "\n```",
        },
        {
            "id": "cal_long_ja_01",
            "effort": "none",
            "max_tokens": 160,
            "prompt": "以下の分散ストレージ技術文書を読み、運用設計上のチェックポイントを箇条書き3点で整理してください：\n\n"
            + (_LONG_JA_TECH_DOC * 24),
        },
        {
            "id": "cal_long_en_01",
            "effort": "none",
            "max_tokens": 160,
            "prompt": "Read the GPU architecture notes below and summarize the 3 main memory-efficiency principles in one concise paragraph:\n\n"
            + (_LONG_EN_SYSTEMS_DOC * 30),
        },
        # 6. Tool calling & strict JSON structured output
        {
            "id": "cal_tool_01",
            "effort": "low",
            "max_tokens": 192,
            "tools": CALIB_TOOLS,
            "prompt": "大阪の24時間天気予報（摂氏）と、倉庫EastにあるSKU-4029の在庫数を同時に確認してください。",
        },
        {
            "id": "cal_tool_02",
            "effort": "none",
            "max_tokens": 160,
            "tools": CALIB_TOOLS,
            "prompt": "2026-12-25に「年末リリース最終確認」のメモをカレンダーへ登録してください。",
        },
        {
            "id": "cal_json_01",
            "effort": "none",
            "max_tokens": 160,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "storage_profile",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "tier": {"type": "string"},
                            "read_gbps": {"type": "number"},
                            "nvme": {"type": "boolean"},
                        },
                        "required": ["tier", "read_gbps", "nvme"],
                        "additionalProperties": False,
                    },
                },
            },
            "prompt": "ストレージ構成（tier='X_NVMe', read_gbps=5.2, nvme=true）をJSONで出力してください。",
        },
    ]
    return reqs


def run_calibration_http(base_url: str, timeout_s: float = 600.0) -> dict[str, Any]:
    reqs = build_calibration_requests()
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    total_prompt_toks = 0
    total_comp_toks = 0
    t0 = time.perf_counter()
    results = []
    for idx, item in enumerate(reqs, 1):
        # Reset conversation between unrelated calibration items to avoid stale state
        try:
            r_rst = urllib.request.Request(
                f"{base_url.rstrip('/')}/v1/conv/reset",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(r_rst, timeout=15) as _:
                pass
        except Exception:
            pass

        payload: dict[str, Any] = {
            "messages": [{"role": "user", "content": item["prompt"]}],
            "max_tokens": item["max_tokens"],
            "reasoning_effort": item["effort"],
            "enable_thinking": item["effort"] != "none",
            "temperature": 1.0,
            "top_p": 1.0,
            "min_p": 0.005,
            "seed": 20261219 + idx,
        }
        if "tools" in item:
            payload["tools"] = item["tools"]
        if "response_format" in item:
            payload["response_format"] = item["response_format"]

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        ts = time.perf_counter()
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            doc = json.loads(resp.read().decode("utf-8", errors="replace"))
        dt = time.perf_counter() - ts
        usage = doc.get("usage") or {}
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        total_prompt_toks += pt
        total_comp_toks += ct
        results.append({"id": item["id"], "prompt_tokens": pt, "completion_tokens": ct, "elapsed_s": round(dt, 2)})
        print(
            f"[profile-m5 {idx:2d}/{len(reqs)}] {item['id']:16s} pp={pt:5d} gen={ct:3d} ({dt:.2f}s)",
            flush=True,
        )

    elapsed = time.perf_counter() - t0
    print(
        f"[profile-m5] Workload done: {len(reqs)} prompts | prompt_tokens={total_prompt_toks} | "
        f"completion_tokens={total_comp_toks} | total_tokens={total_prompt_toks + total_comp_toks} in {elapsed:.1f}s",
        flush=True,
    )
    return {
        "prompts": len(reqs),
        "prompt_tokens": total_prompt_toks,
        "completion_tokens": total_comp_toks,
        "total_tokens": total_prompt_toks + total_comp_toks,
        "elapsed_s": round(elapsed, 2),
        "items": results,
    }


def analyze_profile_json(profile_path: pathlib.Path, l1_slots: int, min_per_layer: int) -> dict[str, Any]:
    doc = json.loads(profile_path.read_text(encoding="utf-8"))
    layers_raw = doc.get("layers") or {}
    if not layers_raw:
        raise ValueError(f"No 'layers' entries in {profile_path}")

    n_expert = int(doc.get("n_expert") or 512)
    layer_ids = sorted(int(k) for k in layers_raw.keys())
    n_moe = len(layer_ids)
    total_slots = n_moe * n_expert
    eff_l1 = max(0, min(l1_slots, total_slots))
    floor_n = min(min_per_layer, n_expert) if (n_moe > 0 and eff_l1 >= n_moe * min_per_layer) else (
        eff_l1 // n_moe if n_moe > 0 else 0
    )

    entries: list[tuple[int, int, int]] = []  # (count, layer, expert)
    total_sel = 0
    for il in layer_ids:
        counts = layers_raw[str(il)]
        for e, c in enumerate(counts):
            ci = int(c)
            total_sel += ci
            entries.append((ci, il, e))

    # Global descending frequency (tie-break: lower layer, lower expert)
    entries.sort(key=lambda x: (-x[0], x[1], x[2]))

    assigned: set[tuple[int, int]] = set()
    layer_alloc: dict[int, int] = {il: 0 for il in layer_ids}
    l1_hits_weighted = 0

    # Stage 1: per-layer floor guarantee
    if floor_n > 0:
        for cnt, il, e in entries:
            if layer_alloc[il] < floor_n and len(assigned) < eff_l1:
                assigned.add((il, e))
                layer_alloc[il] += 1
                l1_hits_weighted += cnt

    # Stage 2: global descending frequency across all MoE layers
    for cnt, il, e in entries:
        if len(assigned) >= eff_l1:
            break
        if (il, e) not in assigned:
            assigned.add((il, e))
            layer_alloc[il] += 1
            l1_hits_weighted += cnt

    # Uniform baseline (equal floor(eff_l1 / n_moe) first experts per layer)
    unif_per_layer = eff_l1 // n_moe if n_moe > 0 else 0
    unif_hits = 0
    for il in layer_ids:
        counts = layers_raw[str(il)]
        unif_hits += sum(int(x) for x in counts[:unif_per_layer])

    pred_hit_rate = (l1_hits_weighted / total_sel) if total_sel > 0 else 0.0
    unif_hit_rate = (unif_hits / total_sel) if total_sel > 0 else 0.0
    alloc_vals = list(layer_alloc.values())
    summary = {
        "profile_path": str(profile_path),
        "n_moe_layers": n_moe,
        "n_expert": n_expert,
        "total_expert_slots": total_slots,
        "l1_slots": eff_l1,
        "l1_residency_pct": round(100.0 * eff_l1 / total_slots, 2) if total_slots else 0.0,
        "min_per_layer": floor_n,
        "total_selections": total_sel,
        "predicted_l1_hit_rate": round(pred_hit_rate, 6),
        "uniform_l1_hit_rate": round(unif_hit_rate, 6),
        "hit_rate_gain_pct_pt": round((pred_hit_rate - unif_hit_rate) * 100.0, 2),
        "layer_slot_min": min(alloc_vals) if alloc_vals else 0,
        "layer_slot_max": max(alloc_vals) if alloc_vals else 0,
        "layer_slot_mean": round(sum(alloc_vals) / len(alloc_vals), 1) if alloc_vals else 0.0,
        "per_layer_slots": {str(il): layer_alloc[il] for il in layer_ids},
    }
    print(
        f"[profile-m5] Analysis: L1={eff_l1}/{total_slots} ({summary['l1_residency_pct']}%) | "
        f"uniform_hit={unif_hit_rate*100:.2f}% -> profiled_hit={pred_hit_rate*100:.2f}% "
        f"(+{summary['hit_rate_gain_pct_pt']:.2f} pt) | "
        f"per_layer_slots min={summary['layer_slot_min']} max={summary['layer_slot_max']} mean={summary['layer_slot_mean']}",
        flush=True,
    )
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Mistral 5 Nano MoE expert activation profiler & placement analyzer")
    ap.add_argument("--url", default="http://127.0.0.1:18085", help="Running M5 server base URL")
    ap.add_argument("--profile-json", help="Path to expert frequency JSON produced by --dump-expert-freq")
    ap.add_argument("--l1-slots", type=int, default=8500, help="Target L1 VRAM expert slots for analysis (default 8500)")
    ap.add_argument("--min-per-layer", type=int, default=64, help="Guaranteed minimum L1 slots per MoE layer (default 64)")
    ap.add_argument("--summary-out", help="Optional output path for JSON summary")
    ap.add_argument("--analyze-only", action="store_true", help="Skip HTTP workload; only analyze --profile-json")
    args = ap.parse_args()

    out: dict[str, Any] = {}
    if not args.analyze_only:
        out["workload"] = run_calibration_http(args.url)
    if args.profile_json:
        p = pathlib.Path(args.profile_json)
        if not p.exists():
            print(f"[profile-m5] ERROR: profile JSON not found: {p}", file=sys.stderr)
            return 1
        out["analysis"] = analyze_profile_json(p, args.l1_slots, args.min_per_layer)
    if args.summary_out:
        sp = pathlib.Path(args.summary_out)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[profile-m5] Summary saved -> {sp}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
