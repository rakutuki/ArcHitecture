#!/usr/bin/env python3
# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
"""
tools/bench_m5_speed.py - Phase M5-SPEED (Stage M5-S1..S4) 4-condition Desktop B70
lossless parity & throughput benchmark + official blk.40 MTP sidecar fetcher.

Uses `--bench-multi` single-load batching on the new `architec-m5.exe` so:
  - All 24 lossless Greedy parity runs (4 prompts x CVec OFF/ON x off/look/dmtp_look)
    execute in ONE model load with 100% IDENTICAL L1 slot layout (~3 min total!).
  - C2 (Stage S1 Plain), C3 (LOOK), C4 (DMTP+LOOK) each execute in ONE clean load (~3 min each!).
  - C1 (Baseline v1.15.1) executes via standard `--bench-decode` (~10 min total).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

MTP_HF_URL = (
    "https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/"
    "resolve/main/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
)
MTP_FILENAME = "mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
MIN_FREE_DISK_BYTES = 200 * 1024 * 1024 * 1024


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(8 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def fetch_mtp_sidecar(mtp_dir: Path, url: str = MTP_HF_URL) -> dict[str, Any]:
    mtp_dir.mkdir(parents=True, exist_ok=True)
    target = mtp_dir / MTP_FILENAME
    usage = shutil.disk_usage(str(mtp_dir))
    free_gib = usage.free / (1024 ** 3)
    if target.exists() and target.stat().st_size > 1_000_000_000:
        digest = sha256_file(target)
        return {
            "status": "already_present",
            "path": str(target),
            "size_bytes": target.stat().st_size,
            "sha256": digest,
            "free_gib": round(free_gib, 2),
        }
    if usage.free < MIN_FREE_DISK_BYTES:
        raise RuntimeError(
            f"Refusing MTP download: free disk {free_gib:.2f} GiB < 200 GiB guard at {mtp_dir}"
        )

    tmp_path = target.with_suffix(".gguf.part")
    t0 = time.monotonic()
    req = urllib.request.Request(url, headers={"User-Agent": "ArcHitecture-M5-Speed/1.0"})
    h = hashlib.sha256()
    total = 0
    with urllib.request.urlopen(req, timeout=180) as resp, tmp_path.open("wb") as out:
        while True:
            chunk = resp.read(4 * 1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            h.update(chunk)
            total += len(chunk)
    elapsed = time.monotonic() - t0
    if total < 1_000_000_000:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded MTP file unexpectedly small: {total} bytes")
    tmp_path.replace(target)
    return {
        "status": "downloaded",
        "path": str(target),
        "size_bytes": total,
        "sha256": h.hexdigest(),
        "elapsed_s": round(elapsed, 2),
        "free_gib_after": round(shutil.disk_usage(str(mtp_dir)).free / (1024 ** 3), 2),
    }


def make_prompt_tokens(
    out_dir: Path,
    tokenizer_dir: Path | None = None,
    core_dir: Path | None = None,
) -> tuple[dict[str, Path], str]:
    prompts_dir = out_dir / "prompts"
    prompts_dir.mkdir(parents=True, exist_ok=True)

    texts = {
        "ja_prose": (
            "<s>[INST] あなたは日本語の小説家です。冬の夜明け前、雪の降る静かな港町を歩く"
            "老船長の視点から、波音と灯台の光、そして若い頃の航海への記憶を丁寧に描写した"
            "短い散文を書いてください。 [/INST]"
        ),
        "py_code": (
            "<s>[INST] Write a clean, self-contained Python 3.11 module implementing an LRU cache "
            "with TTL expiration, thread-safety via threading.RLock, type annotations, and a "
            "comprehensive unit test suite using unittest. Output code only. [/INST]"
        ),
        "tool_json": (
            "<s>[INST] You are an API planner. Given the user request 'Schedule a 45-minute architecture "
            "review with Alice and Bob next Tuesday at 14:00 JST, attach design_v3.pdf, and notify #eng-core', "
            "emit a strict JSON array of tool calls with keys tool_name, arguments, and idempotency_key. [/INST]"
        ),
        "long_qa": (
            "<s>[INST] The following technical specification defines a hybrid linear-attention and sparse-attention "
            "inference architecture running on discrete GPUs with 32 GB VRAM and 64 GB host DDR5 RAM. "
            + (
                "Section: Wide Residual 3-stream hyper-connections mix attention and FFN branch writes "
                "across three parallel residual streams while maintaining per-layer RMSNorm invariants. "
                "The 32 Gated DeltaProduct layers apply three Householder reflections per token with decay "
                "applied strictly on substep zero, whereas the 8 DeepSeek Sparse Attention layers compress "
                "keys and values into per-vector FP8 E4M3FN caches indexed by a 4-head Lightning Indexer. "
            )
            * 18
            + " Question: Summarize the exact memory layout, state rollback mechanism, and why dynamic L1 "
            "expert promotion requires zero SYCL Command Graph recaptures. [/INST]"
        ),
    }

    encoded: dict[str, list[int]] = {}
    tok_source = "fallback_deterministic"

    if tokenizer_dir and tokenizer_dir.is_dir():
        serve_dir = (core_dir / "own" / "serve") if core_dir else (Path(__file__).resolve().parent.parent / "own" / "serve")
        if serve_dir.is_dir():
            sys.path.insert(0, str(serve_dir))
            try:
                from bpe_tokenizer import BpeTokenizer  # type: ignore
                tok = BpeTokenizer.from_dir(str(tokenizer_dir))
                for k, txt in texts.items():
                    ids = [int(x) for x in tok.encode(txt, parse_special=True)]
                    if ids:
                        encoded[k] = ids
                if len(encoded) == len(texts):
                    tok_source = f"own_bpe_tokenizer({tokenizer_dir})"
                else:
                    encoded = {}
            except Exception as e:
                print(f"[warn] own/serve/bpe_tokenizer failed: {e}", file=sys.stderr, flush=True)
                encoded = {}

    if not encoded:
        def det_seq(seed: int, n: int, period: int = 0) -> list[int]:
            x = seed & 0xFFFFFFFF
            out = [1]
            for i in range(n - 1):
                if period > 0 and i >= period:
                    out.append(out[1 + (i % period)])
                else:
                    x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
                    out.append(1024 + (x % 24000))
            return out

        encoded = {
            "ja_prose": det_seq(101, 192),
            "py_code": det_seq(202, 256, period=48),
            "tool_json": det_seq(303, 224, period=32),
            "long_qa": det_seq(404, 1536, period=96),
        }

    base = encoded["long_qa"]
    body = base[1:] if len(base) > 1 else base
    pf4k = [base[0]] + (body * ((4096 // len(body)) + 1))[:4095]
    pf32k = [base[0]] + (body * ((31744 // len(body)) + 1))[:31743]
    encoded["prefill_4k"] = pf4k
    encoded["prefill_32k"] = pf32k

    paths: dict[str, Path] = {}
    for k, ids in encoded.items():
        p = prompts_dir / f"{k}.tok"
        p.write_text(" ".join(str(x) for x in ids) + "\n", encoding="utf-8")
        paths[k] = p
    return paths, tok_source


def run_bench_one(
    exe: Path,
    model: Path,
    tok_file: Path,
    steps: int,
    out_json: Path,
    extra_args: list[str],
    timeout_s: int = 900,
) -> dict[str, Any]:
    cmd = [
        str(exe),
        "--model", str(model),
        "--bench-decode", str(tok_file),
        "--bench-steps", str(steps),
        "--out-json", str(out_json),
    ] + extra_args
    env = os.environ.copy()
    env.setdefault("ZES_ENABLE_SYSMAN", "1")
    t0 = time.monotonic()
    cp = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=timeout_s)
    wall_s = time.monotonic() - t0
    if cp.returncode != 0:
        raise RuntimeError(f"Command failed (rc={cp.returncode}): {' '.join(cmd)}\nSTDERR:\n{cp.stderr[-2500:]}")
    data = json.loads(out_json.read_text(encoding="utf-8"))
    data["wall_s"] = round(wall_s, 3)
    return data


def run_bench_multi(
    exe: Path,
    model: Path,
    manifest_path: Path,
    rows: list[list[str]],
    extra_args: list[str],
    extra_env: dict[str, str] | None = None,
    timeout_s: int = 2400,
) -> list[str]:
    lines = ["# name\ttok_file\tsteps\tspec_mode\tdyn_l1\tpf_stage\tcvec_on\ttemp\ttop_p\tmin_p\tseed\tout_json\tdump_tok\tmtp_moe_mode\tmtp_draft_k\tmtp_conf_min"]
    for r in rows:
        lines.append("\t".join(r))
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cmd = [str(exe), "--model", str(model), "--bench-multi", str(manifest_path)] + extra_args
    env = os.environ.copy()
    env.setdefault("ZES_ENABLE_SYSMAN", "1")
    if extra_env:
        env.update(extra_env)
    t0 = time.monotonic()
    cp = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=timeout_s)
    elapsed = time.monotonic() - t0
    for ln in cp.stderr.splitlines():
        if "[architec-m5" in ln or "ERROR" in ln or "warning" in ln:
            print("  ", ln, flush=True)
    if cp.returncode != 0:
        raise RuntimeError(f"bench-multi failed (rc={cp.returncode}, {elapsed:.1f}s): {' '.join(cmd)}\nSTDERR:\n{cp.stderr[-2500:]}")
    print(f"  [bench-multi] completed {len(rows)} tasks in {elapsed:.1f}s ({manifest_path.name})", flush=True)
    return cp.stderr.splitlines()


def run_plan_b_suite(
    args: argparse.Namespace,
    prompt_files: dict[str, Path],
    tok_source: str,
    common_args: list[str],
    cvec_cli: list[str],
    active_env: dict[str, str],
) -> int:
    """Phase M5-SPEED-B comprehensive single-load Desktop B70 verification matrix."""
    cvec_variants = [("cvec_off", "0")]
    if cvec_cli:
        cvec_variants.append(("cvec_on", "1"))

    prompts_4 = ("ja_prose", "py_code", "tool_json", "long_qa")
    modes_4 = ("off", "look", "mtp", "dmtp_look")
    conf_str = f"{args.mtp_conf_min:.3f}"
    dk_str = str(args.mtp_draft_k)

    rows: list[list[str]] = []
    # 0. Brief 16-tok SYCL Command Graph warmup (eliminates 1st-run ~1.2s graph capture JIT from steady-state measurements!)
    for cv_tag, cv_flag in cvec_variants:
        for smode, moe_m in (("off", "hybrid"), ("look", "hybrid"), ("mtp", "hybrid"), ("dmtp_look", "partial")):
            wname = f"warmup_{cv_tag}_{smode}_{moe_m}"
            rows.append([
                wname, str(prompt_files["ja_prose"]), "16",
                smode, "0", "0", cv_flag,
                "0.0", "1.0", "0.005", "42",
                str(args.out_dir / f"{wname}.json"), "-", moe_m, dk_str, conf_str,
            ])

    # 1. Lossless Greedy Parity & Speed Matrix (4 prompts x CVec OFF/ON x 4 modes, Hybrid Full-512)
    for cv_tag, cv_flag in cvec_variants:
        for pname in prompts_4:
            for smode in modes_4:
                name = f"m_{cv_tag}_{pname}_{smode}_hybrid"
                jpath = args.out_dir / f"{name}.json"
                tpath = args.out_dir / f"{name}.tok"
                rows.append([
                    name, str(prompt_files[pname]), str(args.steps),
                    smode, "0", "0", cv_flag,
                    "0.0", "1.0", "0.005", "42",
                    str(jpath), str(tpath), "hybrid", dk_str, conf_str,
                ])

    # 2. Hybrid vs Partial Ablation (4 prompts x CVec OFF/ON x mtp/dmtp_look, Partial Bias-Ranked Hot-144 Renorm)
    for cv_tag, cv_flag in cvec_variants:
        for pname in prompts_4:
            for smode in ("mtp", "dmtp_look"):
                name = f"m_{cv_tag}_{pname}_{smode}_partial"
                jpath = args.out_dir / f"{name}.json"
                tpath = args.out_dir / f"{name}.tok"
                rows.append([
                    name, str(prompt_files[pname]), str(args.steps),
                    smode, "0", "0", cv_flag,
                    "0.0", "1.0", "0.005", "42",
                    str(jpath), str(tpath), "partial", dk_str, conf_str,
                ])

    # 3. 256-tok extended generation (ja_prose & py_code, CVec OFF: off vs dmtp_look hybrid/partial)
    for pname in ("ja_prose", "py_code"):
        for smode, moe_m in (("off", "hybrid"), ("dmtp_look", "hybrid"), ("dmtp_look", "partial")):
            name = f"len256_{pname}_{smode}_{moe_m}"
            jpath = args.out_dir / f"{name}.json"
            tpath = args.out_dir / f"{name}.tok"
            rows.append([
                name, str(prompt_files[pname]), "256",
                smode, "0", "0", "0",
                "0.0", "1.0", "0.005", "42",
                str(jpath), str(tpath), moe_m, dk_str, conf_str,
            ])

    # 4. Long-context 4K / 32K Prefill & Decode (64 tok decode: off vs dmtp_look hybrid)
    for pname in ("prefill_4k", "prefill_32k"):
        for smode in ("off", "dmtp_look"):
            name = f"longctx_{pname}_{smode}"
            jpath = args.out_dir / f"{name}.json"
            rows.append([
                name, str(prompt_files[pname]), "64",
                smode, "0", "0", "0",
                "0.0", "1.0", "0.005", "42",
                str(jpath), "-", "hybrid", dk_str, conf_str,
            ])

    # 5. Creative Sampling (T=0.85, top_p=0.95, min_p=0.005, CVec v4 ON, 128 tok)
    cv_cr = "1" if cvec_cli else "0"
    for smode, moe_m in (("off", "hybrid"), ("look", "hybrid"), ("mtp", "hybrid"),
                         ("dmtp_look", "hybrid"), ("dmtp_look", "partial")):
        name = f"creative_t085_{smode}_{moe_m}"
        jpath = args.out_dir / f"{name}.json"
        rows.append([
            name, str(prompt_files["ja_prose"]), str(args.steps),
            smode, "0", "0", cv_cr,
            "0.85", "0.95", "0.005", "42",
            str(jpath), "-", moe_m, dk_str, conf_str,
        ])

    # 6. conf_min calibration check (0.05 & 0.15 on ja_prose & py_code, mtp hybrid)
    for cval in ("0.050", "0.150"):
        for pname in ("ja_prose", "py_code"):
            name = f"cal_conf{cval}_{pname}_mtp_hybrid"
            jpath = args.out_dir / f"{name}.json"
            rows.append([
                name, str(prompt_files[pname]), str(args.steps),
                "mtp", "0", "0", "0",
                "0.0", "1.0", "0.005", "42",
                str(jpath), "-", "hybrid", dk_str, cval,
            ])

    init_args = common_args + cvec_cli + [
        "--spec-mode", "dmtp_look",
        "--dynamic-l1", "off",
        "--prefill-cold-stage", "off",
        "--mtp-hot-slots", str(args.mtp_hot_slots),
        "--mtp-proxy-vocab", str(args.mtp_proxy_vocab),
        "--mtp-draft-k", dk_str,
        "--mtp-conf-min", conf_str,
        "--mtp-moe-mode", "hybrid",
    ]

    print(f"[plan_b] Running {len(rows)} tasks in ONE single model load (--bench-multi) ...", flush=True)
    run_bench_multi(
        args.new_exe, args.model,
        args.out_dir / "manifest_plan_b.tsv",
        rows, init_args, active_env,
    )

    def load_j(name: str) -> dict[str, Any]:
        return json.loads((args.out_dir / f"{name}.json").read_text(encoding="utf-8"))

    def load_toks(name: str) -> list[int]:
        return [int(x) for x in (args.out_dir / f"{name}.tok").read_text(encoding="utf-8").split()]

    summary: dict[str, Any] = {
        "suite": "plan_b",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "tokenizer_source": tok_source,
        "init_args": init_args,
        "effective_env": active_env,
        "matrix_hybrid": {},
        "ablation_partial": {},
        "len256": {},
        "longctx": {},
        "creative_t085": {},
        "conf_min_cal": {},
        "gates": {},
    }

    all_exact = True
    min_vram_free = 999999.0
    mtp_acc_lens_hybrid: list[float] = []
    mtp_acc_lens_partial: list[float] = []
    dmtp_toks_hybrid: list[float] = []
    dmtp_toks_partial: list[float] = []
    vf_ms_list: list[float] = []
    regressions_hybrid = 0
    max_tok_s = 0.0

    for cv_tag, _ in cvec_variants:
        summary["matrix_hybrid"][cv_tag] = {}
        summary["ablation_partial"][cv_tag] = {}
        for pname in prompts_4:
            ref_name = f"m_{cv_tag}_{pname}_off_hybrid"
            ref_toks = load_toks(ref_name)
            ref_d = load_j(ref_name)
            min_vram_free = min(min_vram_free, float(ref_d.get("vram_free_mib", 0.0)))

            row_h: dict[str, Any] = {"n_tokens": len(ref_toks), "modes": {"off": ref_d}, "mismatches": {}}
            for smode in ("look", "mtp", "dmtp_look"):
                nm = f"m_{cv_tag}_{pname}_{smode}_hybrid"
                d = load_j(nm)
                t = load_toks(nm)
                mism = sum(1 for a, b in zip(ref_toks, t) if a != b) + abs(len(ref_toks) - len(t))
                if mism != 0 or len(ref_toks) != args.steps:
                    all_exact = False
                row_h["modes"][smode] = d
                row_h["mismatches"][smode] = mism
                min_vram_free = min(min_vram_free, float(d.get("vram_free_mib", 0.0)))
                max_tok_s = max(max_tok_s, float(d.get("decode_tok_s", 0.0)))
                if smode == "mtp":
                    mtp_acc_lens_hybrid.append(float(d.get("mean_accepted_len", 1.0)))
                if smode == "dmtp_look":
                    dmtp_toks_hybrid.append(float(d.get("decode_tok_s", 0.0)))
                if float(d.get("verify_graph_avg_ms", 0.0)) > 0.0:
                    vf_ms_list.append(float(d["verify_graph_avg_ms"]))
            if float(row_h["modes"]["mtp"].get("decode_tok_s", 0.0)) < float(ref_d.get("decode_tok_s", 0.0)):
                regressions_hybrid += 1
            if float(row_h["modes"]["dmtp_look"].get("decode_tok_s", 0.0)) < float(ref_d.get("decode_tok_s", 0.0)):
                regressions_hybrid += 1
            row_h["exact_100pct"] = all(v == 0 for v in row_h["mismatches"].values())
            summary["matrix_hybrid"][cv_tag][pname] = row_h

            row_p: dict[str, Any] = {"modes": {}, "mismatches": {}}
            for smode in ("mtp", "dmtp_look"):
                nm = f"m_{cv_tag}_{pname}_{smode}_partial"
                d = load_j(nm)
                t = load_toks(nm)
                mism = sum(1 for a, b in zip(ref_toks, t) if a != b) + abs(len(ref_toks) - len(t))
                if mism != 0:
                    all_exact = False
                row_p["modes"][smode] = d
                row_p["mismatches"][smode] = mism
                min_vram_free = min(min_vram_free, float(d.get("vram_free_mib", 0.0)))
                max_tok_s = max(max_tok_s, float(d.get("decode_tok_s", 0.0)))
                if smode == "mtp":
                    mtp_acc_lens_partial.append(float(d.get("mean_accepted_len", 1.0)))
                if smode == "dmtp_look":
                    dmtp_toks_partial.append(float(d.get("decode_tok_s", 0.0)))
            row_p["exact_100pct"] = all(v == 0 for v in row_p["mismatches"].values())
            summary["ablation_partial"][cv_tag][pname] = row_p

            print(
                f"  [plan_b] {cv_tag}/{pname}: exact={row_h['exact_100pct'] and row_p['exact_100pct']} "
                f"off={ref_d['decode_tok_s']:.2f} look={row_h['modes']['look']['decode_tok_s']:.2f} "
                f"mtp(H/P)={row_h['modes']['mtp']['decode_tok_s']:.2f}/{row_p['modes']['mtp']['decode_tok_s']:.2f} "
                f"dmtp(H/P)={row_h['modes']['dmtp_look']['decode_tok_s']:.2f}/{row_p['modes']['dmtp_look']['decode_tok_s']:.2f} "
                f"mtp_acc(H/P)={row_h['modes']['mtp']['mean_accepted_len']:.2f}/{row_p['modes']['mtp']['mean_accepted_len']:.2f} "
                f"vf={row_h['modes']['mtp'].get('verify_graph_avg_ms', 0):.2f}ms vram={ref_d['vram_free_mib']:.0f}MiB",
                flush=True,
            )

    for pname in ("ja_prose", "py_code"):
        ref_t = load_toks(f"len256_{pname}_off_hybrid")
        summary["len256"][pname] = {"off": load_j(f"len256_{pname}_off_hybrid")}
        for moe_m in ("hybrid", "partial"):
            nm = f"len256_{pname}_dmtp_look_{moe_m}"
            d = load_j(nm)
            t = load_toks(nm)
            mism = sum(1 for a, b in zip(ref_t, t) if a != b) + abs(len(ref_t) - len(t))
            if mism != 0:
                all_exact = False
            d["mismatches"] = mism
            summary["len256"][pname][f"dmtp_look_{moe_m}"] = d
            max_tok_s = max(max_tok_s, float(d.get("decode_tok_s", 0.0)))
            min_vram_free = min(min_vram_free, float(d.get("vram_free_mib", 0.0)))

    for pname in ("prefill_4k", "prefill_32k"):
        summary["longctx"][pname] = {}
        for smode in ("off", "dmtp_look"):
            d = load_j(f"longctx_{pname}_{smode}")
            summary["longctx"][pname][smode] = d
            min_vram_free = min(min_vram_free, float(d.get("vram_free_mib", 0.0)))

    for smode, moe_m in (("off", "hybrid"), ("look", "hybrid"), ("mtp", "hybrid"),
                         ("dmtp_look", "hybrid"), ("dmtp_look", "partial")):
        d = load_j(f"creative_t085_{smode}_{moe_m}")
        summary["creative_t085"][f"{smode}_{moe_m}"] = d
        min_vram_free = min(min_vram_free, float(d.get("vram_free_mib", 0.0)))

    for cval in ("0.050", "0.150"):
        summary["conf_min_cal"][cval] = {}
        for pname in ("ja_prose", "py_code"):
            summary["conf_min_cal"][cval][pname] = load_j(f"cal_conf{cval}_{pname}_mtp_hybrid")

    avg_acc_h = sum(mtp_acc_lens_hybrid) / max(1, len(mtp_acc_lens_hybrid))
    avg_acc_p = sum(mtp_acc_lens_partial) / max(1, len(mtp_acc_lens_partial))
    avg_dmtp_h = sum(dmtp_toks_hybrid) / max(1, len(dmtp_toks_hybrid))
    avg_dmtp_p = sum(dmtp_toks_partial) / max(1, len(dmtp_toks_partial))
    avg_vf_ms = sum(vf_ms_list) / max(1, len(vf_ms_list))

    summary["gates"] = {
        "gate1_parity_all_exact": all_exact,
        "gate2_mtp_mean_acc_len_hybrid": round(avg_acc_h, 4),
        "gate2_mtp_mean_acc_len_partial": round(avg_acc_p, 4),
        "gate3_verify_graph_avg_ms": round(avg_vf_ms, 3),
        "gate3_regressions_hybrid": regressions_hybrid,
        "gate4_max_decode_tok_s": round(max_tok_s, 2),
        "gate4_mean_dmtp_tok_s_hybrid": round(avg_dmtp_h, 2),
        "gate4_mean_dmtp_tok_s_partial": round(avg_dmtp_p, 2),
        "gate4_faster_moe_mode": "hybrid" if avg_dmtp_h >= avg_dmtp_p else "partial",
        "gate4_min_vram_free_mib": round(min_vram_free, 1),
    }

    out_summary = args.out_dir / "m5_speed_v2_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[plan_b] Summary written -> {out_summary}", flush=True)
    print(f"[plan_b] GATES: {json.dumps(summary['gates'])}", flush=True)
    return 0 if all_exact else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="ArcHitecture-M5 Phase M5-SPEED benchmark & MTP fetcher")
    ap.add_argument("--fetch-mtp", action="store_true", help="Download official blk.40 MTP GGUF sidecar")
    ap.add_argument("--mtp-dir", type=Path, default=Path(r"X:\models\nemochonk"))
    ap.add_argument("--run-suite", action="store_true", help="Run full 4-condition parity + speed suite")
    ap.add_argument("--baseline-exe", type=Path, default=None)
    ap.add_argument("--new-exe", type=Path, default=None)
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--expert-profile", type=Path, default=None)
    ap.add_argument("--pack-cache", type=Path, default=None)
    ap.add_argument("--trunk-precision", default="fp8")
    ap.add_argument("--vram-min-free-mib", type=int, default=1250)
    ap.add_argument("--prefill-chunk", type=int, default=512)
    ap.add_argument("--cvec-args", nargs="*", default=[])
    ap.add_argument("--cvec-file", type=Path, default=None)
    ap.add_argument("--cvec-mode", default="project")
    ap.add_argument("--cvec-dir", default="per-layer")
    ap.add_argument("--tokenizer-dir", type=Path, default=None)
    ap.add_argument("--core-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("m5_speed_out"))
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--small-xmx", choices=["auto", "on", "off"], default="off")
    ap.add_argument("--suite", choices=["v1", "plan_b"], default="v1")
    ap.add_argument("--mtp-hot-slots", type=int, default=144)
    ap.add_argument("--mtp-proxy-vocab", type=int, default=0)
    ap.add_argument("--mtp-draft-k", type=int, default=3)
    ap.add_argument("--mtp-conf-min", type=float, default=0.10)
    args = ap.parse_args()

    if args.fetch_mtp:
        info = fetch_mtp_sidecar(args.mtp_dir)
        print(json.dumps(info, indent=2), flush=True)
        if not args.run_suite:
            return 0

    if not args.run_suite:
        ap.print_help()
        return 0

    if not args.new_exe or not args.model:
        print("ERROR: --new-exe and --model are required for --run-suite", file=sys.stderr)
        return 2

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prompt_files, tok_source = make_prompt_tokens(args.out_dir, args.tokenizer_dir, args.core_dir)
    print(f"[bench_m5_speed] tokenizer={tok_source} prompts={list(prompt_files.keys())}", flush=True)

    common_args: list[str] = [
        "--max-context", "32768",
        "--trunk-precision", str(args.trunk_precision),
        "--vram-min-free-mib", str(args.vram_min_free_mib),
        "--prefill-chunk", str(args.prefill_chunk),
    ]
    if args.expert_profile and args.expert_profile.exists():
        common_args += ["--expert-profile", str(args.expert_profile)]
    if args.pack_cache and args.pack_cache.exists():
        common_args += ["--pack-cache", str(args.pack_cache)]

    cvec_cli: list[str] = list(args.cvec_args)
    if args.cvec_file and args.cvec_file.exists():
        cvec_cli += ["--control-vector", str(args.cvec_file), "--cvec-mode", str(args.cvec_mode), "--cvec-dir", str(args.cvec_dir)]

    active_env: dict[str, str] = {}
    if args.small_xmx == "off":
        active_env["ARCHI_M5_SMALL_XMX"] = "0"
    elif args.small_xmx == "on":
        active_env["ARCHI_M5_SMALL_XMX"] = "1"

    if args.suite == "plan_b":
        return run_plan_b_suite(args, prompt_files, tok_source, common_args, cvec_cli, active_env)

    summary: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "tokenizer_source": tok_source,
        "common_args": common_args,
        "effective_env": active_env,
        "parity": {},
        "speed": {},
    }

    # 1. Lossless Greedy Parity (128 tok x 4 prompts x CVec OFF/ON x off/look/dmtp_look)
    #    Single load with --spec-mode dmtp_look so ALL 24 runs share 100% IDENTICAL L1 slot layout!
    cvec_variants = [("cvec_off", "0")]
    if cvec_cli:
        cvec_variants.append(("cvec_on", "1"))

    parity_rows: list[list[str]] = []
    for cv_tag, cv_flag in cvec_variants:
        for pname in ("ja_prose", "py_code", "tool_json", "long_qa"):
            for smode in ("off", "look", "dmtp_look"):
                jpath = args.out_dir / f"parity_{cv_tag}_{pname}_{smode}.json"
                tpath = args.out_dir / f"parity_{cv_tag}_{pname}_{smode}.tok"
                parity_rows.append([
                    f"parity_{cv_tag}_{pname}_{smode}",
                    str(prompt_files[pname]),
                    str(args.steps),
                    smode,
                    "0",  # dyn_l1=off for pure speculative exactness
                    "0",  # pf_stage=off
                    cv_flag,
                    "0.0", "1.0", "0.005", "42",
                    str(jpath), str(tpath),
                ])

    print(f"[stage 1/2] Running {len(parity_rows)} lossless Greedy parity tasks in 1 single model load ...", flush=True)
    run_bench_multi(
        args.new_exe, args.model,
        args.out_dir / "manifest_parity.tsv",
        parity_rows,
        common_args + cvec_cli + ["--spec-mode", "dmtp_look", "--dynamic-l1", "off"],
        active_env,
    )

    parity_all_exact = True
    for cv_tag, _ in cvec_variants:
        summary["parity"][cv_tag] = {}
        for pname in ("ja_prose", "py_code", "tool_json", "long_qa"):
            toks_by_mode: dict[str, list[int]] = {}
            metrics_by_mode: dict[str, Any] = {}
            for smode in ("off", "look", "dmtp_look"):
                jpath = args.out_dir / f"parity_{cv_tag}_{pname}_{smode}.json"
                tpath = args.out_dir / f"parity_{cv_tag}_{pname}_{smode}.tok"
                d = json.loads(jpath.read_text(encoding="utf-8"))
                toks_by_mode[smode] = [int(x) for x in tpath.read_text(encoding="utf-8").split()]
                metrics_by_mode[smode] = {
                    "decode_tok_s": d.get("decode_tok_s"),
                    "l1_slots": d.get("l1_slots"),
                    "l1_hit_rate": d.get("l1_hit_rate"),
                    "mean_accepted_len": d.get("mean_accepted_len"),
                    "spec_rounds": d.get("spec_rounds"),
                    "spec_look_accepted": d.get("spec_look_accepted"),
                    "spec_look_rounds": d.get("spec_look_rounds"),
                    "spec_mtp_accepted": d.get("spec_mtp_accepted"),
                    "spec_mtp_rounds": d.get("spec_mtp_rounds"),
                    "spec_geardown_steps": d.get("spec_geardown_steps"),
                    "vram_free_mib": d.get("vram_free_mib"),
                    "mtp_status": d.get("mtp_status"),
                }
            ref = toks_by_mode["off"]
            mism_look = sum(1 for a, b in zip(ref, toks_by_mode["look"]) if a != b) + abs(len(ref) - len(toks_by_mode["look"]))
            mism_dmtp = sum(1 for a, b in zip(ref, toks_by_mode["dmtp_look"]) if a != b) + abs(len(ref) - len(toks_by_mode["dmtp_look"]))
            ok_exact = (mism_look == 0 and mism_dmtp == 0 and len(ref) == args.steps)
            if not ok_exact:
                parity_all_exact = False
            summary["parity"][cv_tag][pname] = {
                "n_tokens": len(ref),
                "look_mismatches": mism_look,
                "dmtp_look_mismatches": mism_dmtp,
                "exact_100pct": ok_exact,
                "metrics": metrics_by_mode,
            }
            print(
                f"  [parity] {cv_tag}/{pname}: exact={ok_exact} mism=(look:{mism_look}, dmtp:{mism_dmtp}) "
                f"l1={metrics_by_mode['off']['l1_slots']} vram={metrics_by_mode['dmtp_look']['vram_free_mib']:.0f}MiB "
                f"tok/s=(off:{metrics_by_mode['off']['decode_tok_s']:.2f}, look:{metrics_by_mode['look']['decode_tok_s']:.2f}, "
                f"dmtp:{metrics_by_mode['dmtp_look']['decode_tok_s']:.2f}) "
                f"acc=(look:{metrics_by_mode['look']['mean_accepted_len']:.2f}, dmtp:{metrics_by_mode['dmtp_look']['mean_accepted_len']:.2f})",
                flush=True,
            )
    summary["parity_all_exact"] = parity_all_exact

    # 2. 4-Condition Speed Comparison (C1 Baseline vs C2 S1 Plain vs C3 LOOK vs C4 DMTP+LOOK)
    print("[stage 2/2] Running 4-condition speed benchmarks ...", flush=True)

    # C1 Baseline (v1.15.1 exe: standard --bench-decode)
    if args.baseline_exe and args.baseline_exe.exists():
        summary["speed"]["C1_baseline"] = {}
        for pname, stp in (("ja_prose", args.steps), ("py_code", args.steps), ("tool_json", args.steps),
                           ("prefill_4k", 8), ("prefill_32k", 8)):
            jpath = args.out_dir / f"speed_C1_baseline_{pname}.json"
            print(f"  [speed] C1_baseline/{pname} (steps={stp}) ...", flush=True)
            res = run_bench_one(args.baseline_exe, args.model, prompt_files[pname], stp, jpath, common_args)
            summary["speed"]["C1_baseline"][pname] = res
            print(
                f"    -> pf={res.get('prefill_tok_s', 0):.1f} tok/s, dec={res.get('decode_tok_s', 0):.2f} tok/s, "
                f"l1_hr={res.get('l1_hit_rate', 0):.4f}, vram={res.get('vram_free_mib', 0):.0f}MiB",
                flush=True,
            )
        if cvec_cli:
            jpath = args.out_dir / "speed_C1_baseline_cvec_on.json"
            print("  [speed] C1_baseline/cvec_on ...", flush=True)
            res = run_bench_one(args.baseline_exe, args.model, prompt_files["ja_prose"], args.steps, jpath, common_args + cvec_cli)
            summary["speed"]["C1_baseline"]["cvec_on"] = res

    # C2, C3, C4: Each condition gets 1 clean single-load --bench-multi (no cross-condition Dynamic L1 carryover)
    new_conds = [
        ("C2_stage_s1_plain", "off", "1", "0"),
        ("C3_stage_s1_s2_s3_look", "look", "1", "1"),
        ("C4_stage_s1_s4_full", "dmtp_look", "1", "1"),
    ]
    for cname, smode, dyn_f, pf_f in new_conds:
        rows: list[list[str]] = []
        task_keys: list[tuple[str, Path]] = []
        for pname, stp in (("ja_prose", args.steps), ("py_code", args.steps), ("tool_json", args.steps),
                           ("prefill_4k", 8), ("prefill_32k", 8)):
            jpath = args.out_dir / f"speed_{cname}_{pname}.json"
            rows.append([
                f"{cname}_{pname}", str(prompt_files[pname]), str(stp),
                smode, dyn_f, pf_f, "0",
                "0.0", "1.0", "0.005", "42", str(jpath), "-",
            ])
            task_keys.append((pname, jpath))
        # Creative T=0.85 with CVec v4 ON
        jpath_cr = args.out_dir / f"speed_{cname}_creative_t085.json"
        rows.append([
            f"{cname}_creative_t085", str(prompt_files["ja_prose"]), str(args.steps),
            smode, dyn_f, pf_f, "1" if cvec_cli else "0",
            "0.85", "0.95", "0.005", "42", str(jpath_cr), "-",
        ])
        task_keys.append(("creative_t085", jpath_cr))

        print(f"  [speed] {cname} ({len(rows)} tasks in 1 clean load) ...", flush=True)
        init_extra = common_args + cvec_cli + [
            "--spec-mode", smode,
            "--dynamic-l1", "on" if dyn_f == "1" else "off",
            "--prefill-cold-stage", "on" if pf_f == "1" else "off",
        ]
        run_bench_multi(
            args.new_exe, args.model,
            args.out_dir / f"manifest_{cname}.tsv",
            rows, init_extra, active_env,
        )
        summary["speed"][cname] = {}
        for k, jp in task_keys:
            summary["speed"][cname][k] = json.loads(jp.read_text(encoding="utf-8"))

    out_summary = args.out_dir / "m5_speed_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote summary -> {out_summary} (parity_all_exact={parity_all_exact})", flush=True)
    return 0 if parity_all_exact else 1


if __name__ == "__main__":
    raise SystemExit(main())
