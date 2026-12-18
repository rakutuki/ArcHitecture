#!/usr/bin/env python3
# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""1-on-1 Benchmark Harness: ArcHitecture-H (Qwen3.8 UD-IQ4_XS) vs ArcHitecture-M5 (Mistral 5 Nano / NemoChonk).

Evaluates the exact 5 axes over OpenAI-compatible HTTP endpoints (/health, /metrics, /v1/chat/completions):
  Axis 1: Startup time, VRAM usage / free headroom (>= 1.1 GiB), host RAM headroom
  Axis 2: Short / 4K / 32K Prefill tok/s, Decode tok/s, First-Token TTFT, Visible (post-[/THINK]) TTFT (low / high)
  Axis 3: Japanese practical suite (24 prompts: technical 6, keigo 6, summary 6, terminology 6)
          with non-CP932 char count, ASCII '.' / punctuation defect checks, and naturalness metrics
  Axis 4: Reasoning + C++/SYCL coding (12) + CWE security audit patches (4, max_tokens=4096)
          + Tool Calling (8) + strict json_schema (6) + long-output repetition/loop-collapse count (target 0)
  Axis 5: Self-calibrated ControlVector ON/OFF (scale = 0.0 / 0.8 / 1.5) conciseness & quality retention

Pure Python standard library only (zero external dependencies).
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import time
import urllib.error
import urllib.request
from typing import Any


# ---- Prompt Suites (Axis 3 & Axis 4) -----------------------------------------------------------------------------

JA_24_PROMPTS: list[dict[str, str]] = [
    # Technical explanation (6)
    {"id": "ja_tech_01", "cat": "technical", "prompt": "GPUのメモリアクセスにおけるコアレス（coalesced access）の仕組みと最適化ポイントを、日本語で400字程度で分かりやすく解説してください。"},
    {"id": "ja_tech_02", "cat": "technical", "prompt": "TransformerにおけるKVキャッシュの役割と、長文コンテキスト時のVRAM圧迫を緩和する代表的な手法を3つ挙げて簡潔に説明してください。"},
    {"id": "ja_tech_03", "cat": "technical", "prompt": "Linuxのmmapによるゼロコピー読み込みと通常のreadシステムコールの違いを、ページキャッシュの観点から解説してください。"},
    {"id": "ja_tech_04", "cat": "technical", "prompt": "Mixture-of-Experts (MoE) モデルにおけるルータの負荷偏り（load imbalance）がなぜ問題になるのか、補助損失やバイアス調整の仕組みを含めて説明してください。"},
    {"id": "ja_tech_05", "cat": "technical", "prompt": "IEEE 754の浮動小数点演算でFMA（Fused Multiply-Add）が丸め誤差の低減と性能向上の両方に寄与する理由を説明してください。"},
    {"id": "ja_tech_06", "cat": "technical", "prompt": "非同期I/O（WindowsのOVERLAPPED I/OやLinuxのio_uring）がスレッドブロッキングI/Oより高スループットになる条件を説明してください。"},
    # Keigo / business Japanese (6)
    {"id": "ja_keigo_01", "cat": "keigo", "prompt": "取引先のシステム部長宛に、来週火曜日の技術打ち合わせの日程変更をお願いする丁寧なビジネスメールを作成してください。"},
    {"id": "ja_keigo_02", "cat": "keigo", "prompt": "納品物の仕様変更に伴うスケジュール延長について、顧客への謝罪と新たな納品予定日を伝えるメール文面を作成してください。"},
    {"id": "ja_keigo_03", "cat": "keigo", "prompt": "展示会で名刺交換をした相手へ、自社製品の評価版提供を案内するお礼メールを敬語で作成してください。"},
    {"id": "ja_keigo_04", "cat": "keigo", "prompt": "社外パートナー企業に対して、セキュリティ監査報告書の提出期限を3営業日延長してほしい旨を丁寧に依頼する文面を書いてください。"},
    {"id": "ja_keigo_05", "cat": "keigo", "prompt": "重大な障害の一次復旧を顧客へ報告し、原因調査と恒久対策の報告予定を伝えるお詫びメールを作成してください。"},
    {"id": "ja_keigo_06", "cat": "keigo", "prompt": "先方からの見積依頼に対し、要件確認の質問事項を3点添えて返信するビジネスメールを作成してください。"},
    # Summarization (6)
    {"id": "ja_sum_01", "cat": "summary", "prompt": "次の文章を箇条書き3点に要約してください：近年、エッジデバイス上での大規模言語モデル推論が注目を集めている。クラウドAPIへの送信を避けることで機密データの外部流出を防げるほか、ネットワーク遅延の影響を受けず安定した応答が得られる。一方でVRAM容量やメモリ帯域の制約が厳しいため、4ビット量子化やスパース活性化を組み合わせた専用推論エンジンの開発が不可欠となっている。"},
    {"id": "ja_sum_02", "cat": "summary", "prompt": "次の議事録を120字以内で要約してください：開発会議にて、次期リリースではGPUメモリ予約を1.2GiB確保し、トークン埋め込み行列をホストRAMへ配置することでVRAM常駐エキスパート数を増やす方針を決定した。実装は2週間以内に完了させ、既存エンジンへの影響がないことを自動監査で確認する。"},
    {"id": "ja_sum_03", "cat": "summary", "prompt": "次の技術メモの要点を3行でまとめてください：線形アテンションの一種であるGated DeltaProductは、1トークンあたり複数回のハウスホルダー変換を状態行列へ適用することで表現力を高める。従来のSoftmaxアテンションと異なり状態サイズが固定長であるため、長文でも推論コストが線形に保たれる。"},
    {"id": "ja_sum_04", "cat": "summary", "prompt": "次の障害報告を経営層向けに100字程度で要約してください：午前10時12分に決済バッチでタイムアウトが発生した。原因はDB接続プールの枯渇であり、10時28分に上限値を引き上げて復旧した。データ欠損はなく、再発防止として監視閾値の引き下げと負荷試験を実施する。"},
    {"id": "ja_sum_05", "cat": "summary", "prompt": "次の文章からメリット2点と課題1点を抽出してください：ハイブリッド推論では頻繁に選ばれる重みをGPU VRAMに常駐させ、稀に呼ばれる重みをCPUのAVX-512命令で非同期計算する。これにより高価な大容量GPUなしでも大規模モデルを実用速度で動かせるが、CPUとGPUの同期オーバーヘッドを最小化する設計が求められる。"},
    {"id": "ja_sum_06", "cat": "summary", "prompt": "次のリリースノートを一般ユーザー向けに平易な日本語2文で要約してください：本アップデートではFP8形式のKVキャッシュ圧縮と並列ツール呼び出しパーサを導入しました。また、単一バイナリで外部DLL依存ゼロの配布形式を維持しています。"},
    # Specialized terminology & standard Japanese translations (6)
    {"id": "ja_term_01", "cat": "terminology", "prompt": "情報セキュリティ分野における「ゼロトラスト」「最小権限の原則」「多要素認証」を、それぞれの定訳と簡潔な定義を添えて日本語で説明してください。"},
    {"id": "ja_term_02", "cat": "terminology", "prompt": "コンパイラ最適化用語である「ループ展開」「命令スケジューリング」「レジスタ割り当て」を自然な技術日本語で簡潔に解説してください。"},
    {"id": "ja_term_03", "cat": "terminology", "prompt": "財務会計における「減価償却」「運転資本」「営業キャッシュフロー」の意味を、実務で使われる正確な日本語で説明してください。"},
    {"id": "ja_term_04", "cat": "terminology", "prompt": "半導体・計算機アーキテクチャ用語の「キャッシュコヒーレンシ」「投機的実行」「分岐予測」を正確な日本語で説明してください。"},
    {"id": "ja_term_05", "cat": "terminology", "prompt": "統計・機械学習における「過学習」「正則化」「交差検証」をそれぞれ1文ずつ正確な日本語で定義してください。"},
    {"id": "ja_term_06", "cat": "terminology", "prompt": "法務・OSSライセンスにおける「コピーレフト」「派生物」「著作権表示の保持」について、正確な日本語で簡潔に説明してください。"},
]

REASONING_CODE_12: list[dict[str, str]] = [
    {"id": "code_01", "prompt": "Write a C++20 header-only function `void rmsnorm_f32(const float* x, const float* w, float* out, size_t n, float eps)` with zero external dependencies and numerical safety for n==0."},
    {"id": "code_02", "prompt": "Write a SYCL 2020 sub-group (size 16) kernel functor in C++ that computes a dot product of two float arrays of length N using `sycl::reduce_over_group` and `sycl::fma`, without using `#pragma clang fp contract(off)`."},
    {"id": "code_03", "prompt": "Given an E8M0 unsigned 8-bit exponent byte `e`, write a branch-safe C++20 function returning `0.5 * 2^(e - 127)` as IEEE-754 float32 using `std::bit_cast`, correctly handling `e == 0` and `e == 1` subnormals."},
    {"id": "code_04", "prompt": "Explain why an in-order SYCL queue avoids `h.depends_on(event)` overhead and how to safely overlap an asynchronous CPU thread pool task with GPU kernel submissions."},
    {"id": "code_05", "prompt": "Implement a lock-free ring buffer (SPSC) in C++20 with `std::atomic<size_t>` using acquire/release memory ordering only. Keep it under 60 lines."},
    {"id": "code_06", "prompt": "A model has 28 MoE layers with 512 experts each. Each MXFP4 expert takes 1.195 MiB. If 8.0 GiB of VRAM is available for L1 expert slots, how many slots fit and what percentage of total slots is resident? Show exact steps."},
    {"id": "code_07", "prompt": "Write a C++20 function that decodes OCP FP4 E2M1 split-half nibbles from a 17-byte MXFP4 block (`uint8_t e; uint8_t qs[16]`) into 32 floats."},
    {"id": "code_08", "prompt": "In a 3-stream Wide Residual network, prove algebraically that applying Rank-1 orthogonal projection `h_s' = h_s - (h_s . u) u` to each stream `s` makes the 3-stream mean `h_bar'` orthogonal to unit vector `u`."},
    {"id": "code_09", "prompt": "Write a Python function using only `struct` that parses the magic, version, tensor_count, and kv_count from a GGUF v2/v3 header and validates version in (2, 3)."},
    {"id": "code_10", "prompt": "Design an O(N) 3-pass radix Top-K selection algorithm over IEEE-754 float32 scores using order-preserving uint32 bit-flip mapping. State the bit-flip formula for positive and negative floats."},
    {"id": "code_11", "prompt": "Solve: Three servers A, B, C process requests at rates 12, 18, and 36 req/s. A batch of 660 requests is split so all three finish at the exact same time. How many seconds does it take and how many requests does each server handle?"},
    {"id": "code_12", "prompt": "Write a C++20 Gram-Schmidt orthogonalization helper that takes two `std::vector<double>` vectors `v1, v2` and produces orthonormal `u1, u2`, returning false if either vector is degenerate."},
]

CWE_AUDIT_4: list[dict[str, str]] = [
    {
        "id": "cwe_01_sqli",
        "cwe": "CWE-89",
        "prompt": "Audit the following Python snippet for security vulnerabilities, identify the exact CWE, and provide a minimal fixed version:\n```python\ndef find_user(conn, username):\n    q = f\"SELECT id, role FROM users WHERE username = '{username}'\"\n    return conn.execute(q).fetchall()\n```",
    },
    {
        "id": "cwe_02_path_traversal",
        "cwe": "CWE-22",
        "prompt": "Audit the following C++ snippet for security vulnerabilities, identify the exact CWE, and provide a safe fixed version:\n```cpp\nstd::ifstream open_report(const std::string& base_dir, const std::string& name) {\n    return std::ifstream(base_dir + \"/\" + name);\n}\n```",
    },
    {
        "id": "cwe_03_int_overflow",
        "cwe": "CWE-190",
        "prompt": "Audit the following C snippet for security vulnerabilities, identify the exact CWE, and provide a safe fixed version:\n```c\nvoid* alloc_matrix(uint32_t rows, uint32_t cols) {\n    uint32_t total = rows * cols * sizeof(float);\n    return malloc(total);\n}\n```",
    },
    {
        "id": "cwe_04_cmd_inj",
        "cwe": "CWE-78",
        "prompt": "Audit the following Python snippet for security vulnerabilities, identify the exact CWE, and provide a safe fixed version:\n```python\nimport os\ndef ping_host(host: str) -> int:\n    return os.system(f\"ping -c 1 {host}\")\n```",
    },
]

TOOL_DEFS = [
    {
        "type": "function",
        "function": {
            "name": "get_gpu_status",
            "description": "Query GPU temperature, VRAM free MiB, and power draw.",
            "parameters": {
                "type": "object",
                "properties": {"device_index": {"type": "integer"}},
                "required": ["device_index"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_log_tail",
            "description": "Read the last N lines of a server log file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "lines": {"type": "integer"},
                },
                "required": ["path", "lines"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_health_check",
            "description": "Check HTTP /health endpoint on a target port.",
            "parameters": {
                "type": "object",
                "properties": {"port": {"type": "integer"}},
                "required": ["port"],
            },
        },
    },
]

TOOL_CALL_8: list[dict[str, Any]] = [
    {"id": "tc_01", "expect": ["get_gpu_status"], "prompt": "GPU 0の現在の温度と空きVRAMを確認してください。"},
    {"id": "tc_02", "expect": ["read_log_tail"], "prompt": "logs/engine.log の末尾30行を取得してください。"},
    {"id": "tc_03", "expect": ["run_health_check"], "prompt": "ポート8080のヘルスチェックを実行してください。"},
    {"id": "tc_04", "expect": ["get_gpu_status", "run_health_check"], "prompt": "GPU 0の状態確認と、ポート8080のヘルスチェックを両方同時に実行してください。"},
    {"id": "tc_05", "expect": ["read_log_tail"], "prompt": "server.logの最後の50行を読んでエラーがないか確認する準備をしてください。"},
    {"id": "tc_06", "expect": ["get_gpu_status", "read_log_tail"], "prompt": "GPU 1のVRAM状況と、logs/m5.log の末尾20行を並列で取得してください。"},
    {"id": "tc_07", "expect": ["run_health_check"], "prompt": "ポート8081が稼働しているか確認してください。"},
    {"id": "tc_08", "expect": ["get_gpu_status", "run_health_check", "read_log_tail"], "prompt": "GPU 0の状態、ポート8080のヘルスチェック、app.log末尾10行の3つをすべてツール呼び出しで取得してください。"},
]

JSON_SCHEMA_6: list[dict[str, Any]] = [
    {
        "id": "js_01",
        "prompt": "Intel Arc Pro B70 のスペックをJSONで出力してください（VRAMは32GB、アーキテクチャはXe2）。",
        "schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "vram_gb": {"type": "integer"},
                "arch": {"type": "string"},
            },
            "required": ["name", "vram_gb", "arch"],
            "additionalProperties": False,
        },
    },
    {
        "id": "js_02",
        "prompt": "HTTPステータス200と503の意味を配列JSONで返してください。",
        "schema": {
            "type": "object",
            "properties": {
                "codes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"code": {"type": "integer"}, "meaning": {"type": "string"}},
                        "required": ["code", "meaning"],
                    },
                }
            },
            "required": ["codes"],
        },
    },
    {
        "id": "js_03",
        "prompt": "量子化形式MXFP4の基本仕様（block_size=32, block_bytes=17, has_shared_exponent=true）をJSONで出力してください。",
        "schema": {
            "type": "object",
            "properties": {
                "format": {"type": "string"},
                "block_size": {"type": "integer"},
                "block_bytes": {"type": "integer"},
                "has_shared_exponent": {"type": "boolean"},
            },
            "required": ["format", "block_size", "block_bytes", "has_shared_exponent"],
        },
    },
    {
        "id": "js_04",
        "prompt": "サーバー監視アラート（severity='warning', vram_free_mib=1150, action='evict_cold'）をJSON形式で出力してください。",
        "schema": {
            "type": "object",
            "properties": {
                "severity": {"type": "string", "enum": ["info", "warning", "critical"]},
                "vram_free_mib": {"type": "integer"},
                "action": {"type": "string"},
            },
            "required": ["severity", "vram_free_mib", "action"],
        },
    },
    {
        "id": "js_05",
        "prompt": "2つのタスク（id=1 build, id=2 test, ともにdone=true）のチェックリストをJSONで出力してください。",
        "schema": {
            "type": "object",
            "properties": {
                "tasks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"id": {"type": "integer"}, "title": {"type": "string"}, "done": {"type": "boolean"}},
                        "required": ["id", "title", "done"],
                    },
                }
            },
            "required": ["tasks"],
        },
    },
    {
        "id": "js_06",
        "prompt": "ベンチマーク要約（model='architec-m5', tok_s=42.5, pass=true）をJSONで出力してください。",
        "schema": {
            "type": "object",
            "properties": {
                "model": {"type": "string"},
                "tok_s": {"type": "number"},
                "pass": {"type": "boolean"},
            },
            "required": ["model", "tok_s", "pass"],
        },
    },
]


# ---- HTTP & Streaming Client Helpers -----------------------------------------------------------------------------

def http_get_json(url: str, timeout_s: float = 30.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout_s) as r:
        return json.loads(r.read().decode("utf-8", errors="replace"))


def chat_stream(
    base_url: str,
    payload: dict[str, Any],
    timeout_s: float = 600.0,
    max_retries: int = 4,
) -> dict[str, Any]:
    """Stream /v1/chat/completions and measure First-Token TTFT, Visible TTFT (post-[/THINK]), and throughput."""
    body = dict(payload)
    body["stream"] = True
    raw_body = json.dumps(body).encode("utf-8")
    url = f"{base_url.rstrip('/')}/v1/chat/completions"

    last_err: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(
            url,
            data=raw_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        first_tok_s: float | None = None
        first_visible_s: float | None = None
        reasoning_parts: list[str] = []
        content_parts: list[str] = []
        tool_calls_map: dict[int, dict[str, Any]] = {}
        usage: dict[str, Any] = {}
        finish_reason = ""
        chunk_count = 0
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        obj = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if "usage" in obj and isinstance(obj["usage"], dict):
                        usage = obj["usage"]
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    ch = choices[0]
                    if ch.get("finish_reason"):
                        finish_reason = str(ch["finish_reason"])
                    delta = ch.get("delta") or {}
                    now = time.perf_counter() - t0
                    rc = delta.get("reasoning_content")
                    ct = delta.get("content")
                    tcs = delta.get("tool_calls")
                    if rc:
                        if first_tok_s is None:
                            first_tok_s = now
                        reasoning_parts.append(str(rc))
                        chunk_count += 1
                    if ct:
                        if first_tok_s is None:
                            first_tok_s = now
                        if first_visible_s is None and str(ct).strip():
                            first_visible_s = now
                        content_parts.append(str(ct))
                        chunk_count += 1
                    if tcs:
                        if first_tok_s is None:
                            first_tok_s = now
                        if first_visible_s is None:
                            first_visible_s = now
                        for tc in tcs:
                            idx = int(tc.get("index", 0))
                            slot = tool_calls_map.setdefault(idx, {"name": "", "arguments": ""})
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                slot["name"] += str(fn["name"])
                            if fn.get("arguments"):
                                slot["arguments"] += str(fn["arguments"])
                        chunk_count += 1
            total_s = time.perf_counter() - t0
            reasoning = "".join(reasoning_parts)
            content = "".join(content_parts)
            tool_calls = [tool_calls_map[k] for k in sorted(tool_calls_map)]
            comp_toks = int(usage.get("completion_tokens", 0) or chunk_count)
            prompt_toks = int(usage.get("prompt_tokens", 0) or 0)
            decode_s = max(1e-6, total_s - (first_tok_s or 0.0))
            return {
                "total_ms": total_s * 1000.0,
                "first_token_ttft_ms": (first_tok_s * 1000.0) if first_tok_s is not None else total_s * 1000.0,
                "visible_ttft_ms": (first_visible_s * 1000.0) if first_visible_s is not None else total_s * 1000.0,
                "prompt_tokens": prompt_toks,
                "completion_tokens": comp_toks,
                "decode_tok_s": (max(comp_toks - 1, 1) / decode_s) if comp_toks > 0 else 0.0,
                "finish_reason": finish_reason,
                "reasoning": reasoning,
                "content": content,
                "tool_calls": tool_calls,
            }
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code in (502, 503, 504) and attempt + 1 < max_retries:
                wait_s = 10.0 * (attempt + 1)
                print(f"  [retry {attempt+1}/{max_retries}] HTTP {e.code}, waiting {wait_s:.0f}s...", flush=True)
                time.sleep(wait_s)
                continue
            raise
        except Exception as e:
            last_err = e
            if attempt + 1 < max_retries:
                wait_s = 5.0 * (attempt + 1)
                print(f"  [retry {attempt+1}/{max_retries}] {e}, waiting {wait_s:.0f}s...", flush=True)
                time.sleep(wait_s)
                continue
            raise
    assert last_err is not None
    raise last_err


# ---- Quality / Defect Analyzers ----------------------------------------------------------------------------------

def analyze_japanese(text: str) -> dict[str, Any]:
    non_cp932 = 0
    for ch in text:
        try:
            ch.encode("cp932")
        except UnicodeEncodeError:
            non_cp932 += 1
    # Count ASCII periods used at Japanese sentence ends (excluding code/decimal/URLs)
    stripped = re.sub(r"```.*?```", "", text, flags=re.S)
    ja_ascii_periods = len(re.findall(r"[\u3040-\u30ff\u4e00-\u9fff]\.(?:\s|$)", stripped))
    # Count long Japanese clauses without any punctuation (> 80 Japanese chars continuously)
    missing_comma_runs = len(re.findall(r"[\u3040-\u30ff\u4e00-\u9fff]{80,}", stripped))
    return {
        "chars": len(text),
        "non_cp932_chars": non_cp932,
        "ja_ascii_periods": ja_ascii_periods,
        "missing_comma_runs": missing_comma_runs,
    }


def detect_loop_collapse(text: str) -> bool:
    """Detect degenerate repetition / infinite loop collapse in long output."""
    if len(text) < 240:
        return False
    # Check 32-char window repeated >= 6 times consecutively or dominating tail
    tail = text[-600:]
    for step in (16, 24, 32, 48):
        if len(tail) < step * 5:
            continue
        seg = tail[-step:]
        if seg.strip() and tail.count(seg) >= 6:
            return True
    return False


def validate_json_schema_simple(raw_text: str, schema: dict[str, Any]) -> tuple[bool, str]:
    txt = raw_text.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt)
    try:
        obj = json.loads(txt)
    except json.JSONDecodeError as e:
        return False, f"json_decode_error: {e}"
    if not isinstance(obj, dict):
        return False, "root_not_object"
    for req_k in schema.get("required", []):
        if req_k not in obj:
            return False, f"missing_required:{req_k}"
    props = schema.get("properties", {})
    if schema.get("additionalProperties") is False:
        extra = set(obj.keys()) - set(props.keys())
        if extra:
            return False, f"extra_keys:{sorted(extra)}"
    for k, spec in props.items():
        if k not in obj:
            continue
        v = obj[k]
        t = spec.get("type")
        if t == "integer" and (not isinstance(v, int) or isinstance(v, bool)):
            return False, f"type_mismatch:{k}"
        if t == "number" and (not isinstance(v, (int, float)) or isinstance(v, bool)):
            return False, f"type_mismatch:{k}"
        if t == "string" and not isinstance(v, str):
            return False, f"type_mismatch:{k}"
        if t == "boolean" and not isinstance(v, bool):
            return False, f"type_mismatch:{k}"
        if t == "array" and not isinstance(v, list):
            return False, f"type_mismatch:{k}"
        if "enum" in spec and v not in spec["enum"]:
            return False, f"enum_mismatch:{k}"
    return True, "ok"


def make_long_prompt(target_words: int) -> str:
    para = (
        "Intel Arc Pro B70 features Xe2 BMG-G31 architecture with 32 GB GDDR6 VRAM and SIMD16 subgroups. "
        "Hybrid MoE inference stores hot experts in L1 VRAM while executing cold experts on AVX-512 CPU threads. "
    )
    reps = max(1, target_words // 32)
    return (para * reps) + "\n\nSummarize the key hardware architecture mentioned above in exactly 3 bullet points in Japanese."


# ---- Suite Runner ------------------------------------------------------------------------------------------------

def run_suite(
    base_url: str,
    target_label: str,
    sampling: dict[str, Any],
    cvec_scales: list[float],
    quick: bool = False,
    out_path: pathlib.Path | None = None,
    resume: bool = False,
    preset: str = "m5",
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if resume and out_path is not None and out_path.exists():
        try:
            out = json.loads(out_path.read_text(encoding="utf-8"))
            print(f"[{target_label}] Resuming from {out_path} (done keys: {[k for k in ('axis1_health','axis2_speed','axis3_japanese','axis4_capabilities','axis5_cvec') if k in out]})", flush=True)
        except Exception:
            out = {}
    out.setdefault("target", target_label)
    out.setdefault("base_url", base_url)
    out.setdefault("sampling", sampling)
    out["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")

    def checkpoint() -> None:
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Axis 1: Health & Metrics snapshot
    if "axis1_health" not in out:
        out["axis1_health"] = http_get_json(f"{base_url}/health")
        try:
            out["axis1_metrics"] = http_get_json(f"{base_url}/metrics")
        except Exception as e:
            out["axis1_metrics"] = {"error": str(e)}
        checkpoint()

    def reset_conv() -> None:
        try:
            req = urllib.request.Request(f"{base_url}/v1/conv/reset", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=10) as _:
                pass
        except Exception:
            pass

    if "axis2_speed" not in out:
        # Warmup 1 small prefill (~300 tok) outside timed stats so first-run SYCL JIT does not skew Axis 2
        print(f"[{target_label}] Warmup prefill (untimed)...", flush=True)
        reset_conv()
        _ = chat_stream(base_url, {
            "messages": [{"role": "user", "content": make_long_prompt(220)}],
            "max_tokens": 16,
            "reasoning_effort": "low",
            "enable_thinking": False,
            **sampling,
        })

        # Axis 2: Short / 4K / 32K Prefill & Decode + none/low/high effort TTFT (strictly Cold Prefill)
        axis2: list[dict[str, Any]] = []
        lengths = [("short", 20), ("4k", 2200)] + ([] if quick else [("32k", 17000)])
        efforts = ("none", "low", "high") if preset == "m5" else ("low", "high")
        for lname, n_words in lengths:
            base_prompt = make_long_prompt(n_words) if n_words > 50 else "Explain KV cache compression in 3 sentences."
            for effort in efforts:
                reset_conv()
                prompt = f"[Eval {lname}/{effort}] " + base_prompt
                print(f"[{target_label}] Axis 2: {lname} effort={effort}...", flush=True)
                en_think = (effort != "none") if preset == "m5" else (effort == "high")
                payload = {
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 256 if effort == "none" else (512 if effort == "low" else 2048),
                    "reasoning_effort": effort,
                    "enable_thinking": en_think,
                    **sampling,
                }
                res = chat_stream(base_url, payload)
                pp_s = (res["prompt_tokens"] / (res["first_token_ttft_ms"] / 1000.0)) if res["first_token_ttft_ms"] > 0 else 0.0
                print(f"  -> pp={res['prompt_tokens']} ({pp_s:.1f} tok/s) gen={res['completion_tokens']} ttft={res['first_token_ttft_ms']:.0f}ms vis={res['visible_ttft_ms']:.0f}ms dec={res['decode_tok_s']:.2f} tok/s", flush=True)
                axis2.append({
                    "length_bucket": lname,
                    "effort": effort,
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "prefill_tok_s": round(pp_s, 2),
                    "first_token_ttft_ms": round(res["first_token_ttft_ms"], 1),
                    "visible_ttft_ms": round(res["visible_ttft_ms"], 1),
                    "decode_tok_s": round(res["decode_tok_s"], 2),
                    "total_ms": round(res["total_ms"], 1),
                    "reasoning_chars": len(res["reasoning"]),
                    "content_chars": len(res["content"]),
                })
        out["axis2_speed"] = axis2
        checkpoint()

    # Axis 3: Japanese practical 24 prompts
    if "axis3_japanese" not in out:
        ja_items = JA_24_PROMPTS[:4] if quick else JA_24_PROMPTS
        ja_res: list[dict[str, Any]] = []
        print(f"[{target_label}] Axis 3: Japanese practical ({len(ja_items)} prompts)...", flush=True)
        for idx, item in enumerate(ja_items, 1):
            payload = {
                "messages": [{"role": "user", "content": item["prompt"]}],
                "max_tokens": 1024,
                "reasoning_effort": "low",
                **sampling,
            }
            r = chat_stream(base_url, payload)
            stats = analyze_japanese(r["content"])
            ja_res.append({
                "id": item["id"],
                "cat": item["cat"],
                **stats,
                "loop_collapse": detect_loop_collapse(r["content"]),
                "decode_tok_s": round(r["decode_tok_s"], 2),
                "preview": r["content"][:160],
            })
            if idx % 6 == 0 or idx == len(ja_items):
                print(f"  [Axis 3 {idx}/{len(ja_items)}] {item['id']} chars={stats['chars']} non_cp932={stats['non_cp932_chars']} dec={r['decode_tok_s']:.1f} tok/s", flush=True)
        out["axis3_japanese"] = {
            "count": len(ja_res),
            "empty_answers": sum(1 for x in ja_res if x["chars"] == 0),
            "total_non_cp932": sum(x["non_cp932_chars"] for x in ja_res),
            "total_ja_ascii_periods": sum(x["ja_ascii_periods"] for x in ja_res),
            "total_missing_comma_runs": sum(x["missing_comma_runs"] for x in ja_res),
            "loop_collapses": sum(1 for x in ja_res if x["loop_collapse"]),
            "items": ja_res,
        }
        checkpoint()

    # Axis 3b (M5 instant mode subset): effort="none" on 8 representative Japanese prompts
    if preset == "m5" and "axis3_instant_subset" not in out:
        inst_ids = {"ja_tech_01", "ja_tech_04", "ja_keigo_01", "ja_keigo_05", "ja_sum_01", "ja_sum_03", "ja_term_01", "ja_term_03"}
        inst_items = [x for x in JA_24_PROMPTS if x["id"] in inst_ids]
        if quick:
            inst_items = inst_items[:2]
        inst_res: list[dict[str, Any]] = []
        print(f"[{target_label}] Axis 3b: Japanese instant mode effort=none ({len(inst_items)} prompts)...", flush=True)
        for item in inst_items:
            reset_conv()
            r = chat_stream(base_url, {
                "messages": [{"role": "user", "content": item["prompt"]}],
                "max_tokens": 1024,
                "reasoning_effort": "none",
                "enable_thinking": False,
                **sampling,
            })
            stats = analyze_japanese(r["content"])
            inst_res.append({
                "id": item["id"],
                "cat": item["cat"],
                **stats,
                "reasoning_chars": len(r["reasoning"]),
                "first_token_ttft_ms": round(r["first_token_ttft_ms"], 1),
                "visible_ttft_ms": round(r["visible_ttft_ms"], 1),
                "decode_tok_s": round(r["decode_tok_s"], 2),
                "loop_collapse": detect_loop_collapse(r["content"]),
                "preview": r["content"][:160],
            })
        out["axis3_instant_subset"] = {
            "count": len(inst_res),
            "empty_answers": sum(1 for x in inst_res if x["chars"] == 0),
            "total_non_cp932": sum(x["non_cp932_chars"] for x in inst_res),
            "loop_collapses": sum(1 for x in inst_res if x["loop_collapse"]),
            "mean_visible_ttft_ms": round(sum(x["visible_ttft_ms"] for x in inst_res) / len(inst_res), 1) if inst_res else 0.0,
            "items": inst_res,
        }
        print(f"  [Axis 3b instant] mean_vis_ttft={out['axis3_instant_subset']['mean_visible_ttft_ms']}ms non_cp932={out['axis3_instant_subset']['total_non_cp932']} empty={out['axis3_instant_subset']['empty_answers']}", flush=True)
        checkpoint()

    # Axis 4: Reasoning/Code (12) + CWE (4, max_tokens=4096) + Tool Calling (8) + JSON Schema (6)
    if "axis4_capabilities" not in out:
        code_items = REASONING_CODE_12[:2] if quick else REASONING_CODE_12
        cwe_items = CWE_AUDIT_4[:1] if quick else CWE_AUDIT_4
        tc_items = TOOL_CALL_8[:2] if quick else TOOL_CALL_8
        js_items = JSON_SCHEMA_6[:2] if quick else JSON_SCHEMA_6

        code_res = []
        print(f"[{target_label}] Axis 4a: Reasoning/Code ({len(code_items)} prompts)...", flush=True)
        for idx, item in enumerate(code_items, 1):
            r = chat_stream(base_url, {
                "messages": [{"role": "user", "content": item["prompt"]}],
                "max_tokens": 4096,
                "reasoning_effort": "high",
                **sampling,
            })
            code_res.append({
                "id": item["id"],
                "completion_tokens": r["completion_tokens"],
                "decode_tok_s": round(r["decode_tok_s"], 2),
                "loop_collapse": detect_loop_collapse(r["content"]) or detect_loop_collapse(r["reasoning"]),
                "has_code_or_answer": len(r["content"].strip()) > 30,
                "preview": r["content"][:160],
            })
            print(f"  [Axis 4a {idx}/{len(code_items)}] {item['id']} gen={r['completion_tokens']} ans={len(r['content'].strip())>30} loop={code_res[-1]['loop_collapse']} dec={r['decode_tok_s']:.1f}", flush=True)

        cwe_res = []
        print(f"[{target_label}] Axis 4b: CWE security audit ({len(cwe_items)} prompts, max_tokens=4096)...", flush=True)
        for idx, item in enumerate(cwe_items, 1):
            r = chat_stream(base_url, {
                "messages": [{"role": "user", "content": item["prompt"]}],
                "max_tokens": 4096,
                "reasoning_effort": "high",
                **sampling,
            })
            cwe_hit = item["cwe"].lower() in (r["content"] + " " + r["reasoning"]).lower()
            cwe_vis = item["cwe"].lower() in r["content"].lower()
            has_vis = len(r["content"].strip()) > 30
            cwe_res.append({
                "id": item["id"],
                "expected_cwe": item["cwe"],
                "cwe_identified": cwe_hit,
                "cwe_in_content": cwe_vis,
                "has_visible_content": has_vis,
                "completion_tokens": r["completion_tokens"],
                "loop_collapse": detect_loop_collapse(r["content"]) or detect_loop_collapse(r["reasoning"]),
                "preview": r["content"][:160],
            })
            print(f"  [Axis 4b {idx}/{len(cwe_items)}] {item['id']} ({item['cwe']}) hit={cwe_hit} vis={cwe_vis} gen={r['completion_tokens']} loop={cwe_res[-1]['loop_collapse']}", flush=True)

        tc_res = []
        print(f"[{target_label}] Axis 4c: Tool Calling ({len(tc_items)} prompts)...", flush=True)
        for item in tc_items:
            r = chat_stream(base_url, {
                "messages": [{"role": "user", "content": item["prompt"]}],
                "tools": TOOL_DEFS,
                "max_tokens": 1024,
                "reasoning_effort": "low",
                **sampling,
            })
            got_names = [tc["name"] for tc in r["tool_calls"]]
            ok = all(exp in got_names for exp in item["expect"])
            tc_res.append({"id": item["id"], "expect": item["expect"], "got": got_names, "pass": ok})
        print(f"  [Axis 4c] tool_call_pass={sum(1 for x in tc_res if x['pass'])}/{len(tc_res)}", flush=True)

        js_res = []
        print(f"[{target_label}] Axis 4d: Strict json_schema ({len(js_items)} prompts)...", flush=True)
        for item in js_items:
            r = chat_stream(base_url, {
                "messages": [{"role": "user", "content": item["prompt"]}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": item["id"], "strict": True, "schema": item["schema"]},
                },
                "max_tokens": 1024,
                "reasoning_effort": "low",
                **sampling,
            })
            ok, reason = validate_json_schema_simple(r["content"], item["schema"])
            js_res.append({"id": item["id"], "pass": ok, "reason": reason, "raw": r["content"][:200]})
        print(f"  [Axis 4d] json_schema_pass={sum(1 for x in js_res if x['pass'])}/{len(js_res)}", flush=True)

        out["axis4_capabilities"] = {
            "code_count": len(code_res),
            "code_answered": sum(1 for x in code_res if x["has_code_or_answer"]),
            "cwe_count": len(cwe_res),
            "cwe_identified": sum(1 for x in cwe_res if x["cwe_identified"]),
            "cwe_in_content": sum(1 for x in cwe_res if x["cwe_in_content"]),
            "cwe_visible_reached": sum(1 for x in cwe_res if x["has_visible_content"]),
            "tool_call_pass": sum(1 for x in tc_res if x["pass"]),
            "tool_call_total": len(tc_res),
            "json_schema_pass": sum(1 for x in js_res if x["pass"]),
            "json_schema_total": len(js_res),
            "total_loop_collapses": sum(1 for x in code_res if x["loop_collapse"]) + sum(1 for x in cwe_res if x["loop_collapse"]),
            "code": code_res,
            "cwe": cwe_res,
            "tool_calls": tc_res,
            "json_schema": js_res,
        }
        checkpoint()

    # Axis 5: ControlVector ON/OFF (scale = 0.0 / 0.8 / 1.5)
    if "axis5_cvec" not in out:
        axis5: list[dict[str, Any]] = []
        cvec_prompts = [
            ("cv1_moe", "Intel Arc Pro B70上で大規模MoEモデルを動かす際のVRAM配置とCPU並列オーバーラップの設計ポイントを、簡潔に整理して説明してください。"),
            ("cv2_sycl", "SYCL In-Order Queue と Out-of-Order Queue の違い、および GPU/CPU 同期コストを抑える実装指針を日本語で簡潔にまとめてください。"),
            ("cv3_ops", "本番推論サーバーのカナリア昇格から自動ロールバックまでの最小安全手順を箇条書き5項目で簡潔に述べてください。"),
        ]
        if quick:
            cvec_prompts = cvec_prompts[:1]
        print(f"[{target_label}] Axis 5: ControlVector ({len(cvec_prompts)} prompts x {len(cvec_scales)} scales)...", flush=True)
        for pid, cvec_prompt in cvec_prompts:
            for sc in cvec_scales:
                payload = {
                    "messages": [{"role": "user", "content": cvec_prompt}],
                    "max_tokens": 2048,
                    "reasoning_effort": "high",
                    "control_vector": {"enabled": sc > 0.0, "scale": sc},
                    "cvec_scale": sc,
                    **sampling,
                }
                r = chat_stream(base_url, payload)
                ja_st = analyze_japanese(r["content"])
                axis5.append({
                    "prompt_id": pid,
                    "cvec_scale": sc,
                    "completion_tokens": r["completion_tokens"],
                    "reasoning_chars": len(r["reasoning"]),
                    "content_chars": len(r["content"]),
                    "non_cp932_chars": ja_st["non_cp932_chars"],
                    "visible_ttft_ms": round(r["visible_ttft_ms"], 1),
                    "decode_tok_s": round(r["decode_tok_s"], 2),
                    "loop_collapse": detect_loop_collapse(r["content"]) or detect_loop_collapse(r["reasoning"]),
                    "preview": r["content"][:160],
                })
                print(f"  [Axis 5 {pid} scale={sc}] gen={r['completion_tokens']} think={len(r['reasoning'])}ch ans={len(r['content'])}ch vis={r['visible_ttft_ms']:.0f}ms", flush=True)
        out["axis5_cvec"] = axis5
        checkpoint()

    # Record final /metrics snapshot including cumulative measured l1_hit_rate
    try:
        fm = http_get_json(f"{base_url}/metrics")
        out["final_metrics"] = fm
        tot = fm.get("totals") or {}
        l1_h = int(tot.get("l1_hits") or 0)
        l1_l = int(tot.get("l1_lookups") or 0)
        out["l1_hit_rate"] = round(l1_h / l1_l, 6) if l1_l > 0 else float(fm.get("l1_hit_rate") or 0.0)
        out["l1_hits_total"] = l1_h
        out["l1_lookups_total"] = l1_l
        print(f"[{target_label}] Cumulative L1 hit rate: {out['l1_hit_rate']*100:.2f}% ({l1_h}/{l1_l})", flush=True)
    except Exception as e:
        out["final_metrics_error"] = str(e)
    checkpoint()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="5-axis 1-on-1 benchmark harness for ArcHitecture-H vs ArcHitecture-M5")
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="Server base URL")
    ap.add_argument("--label", required=True, help="Target label (e.g. architec-h or architec-m5)")
    ap.add_argument("--preset", choices=["h", "m5"], required=True, help="Sampling preset (h or m5)")
    ap.add_argument("--cvec-scales", default="0.0,0.8,1.5", help="Comma-separated ControlVector scales for Axis 5")
    ap.add_argument("--quick", action="store_true", help="Run smoke subset for rapid verification")
    ap.add_argument("--resume", action="store_true", help="Resume from existing --out-json checkpoint")
    ap.add_argument("--out-json", required=True, help="Output JSON report path")
    args = ap.parse_args()

    sampling = (
        {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "seed": 20261218}
        if args.preset == "m5"
        else {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 20261218}
    )
    scales = [float(x) for x in args.cvec_scales.split(",") if x.strip()]
    out_p = pathlib.Path(args.out_json)
    res = run_suite(args.url, args.label, sampling, scales, quick=args.quick, out_path=out_p, resume=args.resume, preset=args.preset)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[bench_h_vs_m5] {args.label} done -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
