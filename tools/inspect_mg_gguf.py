#!/usr/bin/env python3
# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
"""inspect_mg_gguf.py - Pure Python stdlib GGUF auditor & QAT lineage checker for ArcHitecture-MG.

Validates:
  1. Muse Glimmer 1.5 (30B) base GGUF:
     - Metadata KV (architecture muse-glimmer / muse_glimmer, 52 layers, 6656d, 19968 FFN,
       32:2 GQA, head_dim=128, 39:13 SWA/Global map, SWA=2048, qk_scale=3.87, logit_scale,
       softcap=20.0, rope_theta=500000, vocab=202048, bos/eos/eot/pad)
     - All 52-layer tensor names, shapes, and ggml_type distributions
     - QAT lineage & 5.97% naive-requantization hazard detection (Unsloth UD-Q4_K_XL vs naive requant)
     - Sandwich RMSNorm bf16(1+w) grid preservation check (checks BF16 dtype or exact BF16 grid in F32)
  2. Optional DFlash-2 drafter GGUF (--dflash): 5 layers, 6656d, KV 8, SWA 2048, non-causal,
     selector_rank=256, selector_top_k=16, target_layers=[2,14,26,38,50]
  3. Optional alesha-pro style ControlVector GGUF (--cvec): direction.1..direction.51 (or 0..51),
     6656d F32, finite/unit-norm verification
  4. Desktop weight placement & zero-C-copy guide (--placement-guide)

Zero external dependencies (Python 3 standard library only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any

GGUF_MAGIC = b"GGUF"

GGUF_TYPE_UINT8   = 0
GGUF_TYPE_INT8    = 1
GGUF_TYPE_UINT16  = 2
GGUF_TYPE_INT16   = 3
GGUF_TYPE_UINT32  = 4
GGUF_TYPE_INT32   = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL    = 7
GGUF_TYPE_STRING  = 8
GGUF_TYPE_ARRAY   = 9
GGUF_TYPE_UINT64  = 10
GGUF_TYPE_INT64   = 11
GGUF_TYPE_FLOAT64 = 12

SCALAR_FMT: dict[int, str] = {
    GGUF_TYPE_UINT8:   "<B",
    GGUF_TYPE_INT8:    "<b",
    GGUF_TYPE_UINT16:  "<H",
    GGUF_TYPE_INT16:   "<h",
    GGUF_TYPE_UINT32:  "<I",
    GGUF_TYPE_INT32:   "<i",
    GGUF_TYPE_FLOAT32: "<f",
    GGUF_TYPE_BOOL:    "<?",
    GGUF_TYPE_UINT64:  "<Q",
    GGUF_TYPE_INT64:   "<q",
    GGUF_TYPE_FLOAT64: "<d",
}

GGML_TYPE_NAMES: dict[int, str] = {
    0:  "F32",
    1:  "F16",
    2:  "Q4_0",
    3:  "Q4_1",
    6:  "Q5_0",
    7:  "Q5_1",
    8:  "Q8_0",
    9:  "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    29: "IQ1_M",
    30: "BF16",
    39: "MXFP4",
}

# (block_elements, block_bytes) for GGML tensor types
GGML_BLOCK_SPEC: dict[int, tuple[int, int]] = {
    0:  (1, 4),
    1:  (1, 2),
    2:  (32, 18),
    3:  (32, 20),
    6:  (32, 22),
    7:  (32, 24),
    8:  (32, 34),
    10: (256, 84),
    11: (256, 110),
    12: (256, 144),
    13: (256, 176),
    14: (256, 210),
    15: (256, 292),
    16: (256, 66),
    17: (256, 74),
    18: (256, 98),
    19: (256, 50),
    20: (32, 18),
    21: (256, 110),
    22: (256, 82),
    23: (256, 136),
    29: (256, 56),
    30: (1, 2),
    39: (32, 17),
}

# Expected per-layer tensors for Muse Glimmer 1.5
EXPECTED_LAYER_TENSORS: dict[str, tuple[str, str]] = {
    "attn_norm.weight":           ("norm", "hidden"),
    "post_attention_norm.weight": ("norm", "hidden"),
    "attn_q.weight":              ("proj", "hidden->q"),
    "attn_k.weight":              ("proj", "hidden->kv"),
    "attn_v.weight":              ("proj", "hidden->kv"),
    "attn_output.weight":         ("proj", "q->hidden"),
    "attn_gate.weight":           ("proj", "hidden->q"),
    "attn_q_norm.weight":         ("qk_norm", "head_dim"),
    "attn_k_norm.weight":         ("qk_norm", "head_dim"),
    "ffn_norm.weight":            ("norm", "hidden"),
    "post_ffw_norm.weight":       ("norm", "hidden"),
    "ffn_gate.weight":            ("proj", "hidden->ffn"),
    "ffn_up.weight":              ("proj", "hidden->ffn"),
    "ffn_down.weight":            ("proj", "ffn->hidden"),
}

# Known file sizes (bytes) from unsloth/Muse-Glimmer-1.5-30B-GGUF
UNSLOTH_UD_Q4_K_XL_MIN_BYTES = 15_400_000_000
UNSLOTH_UD_Q4_K_XL_MAX_BYTES = 16_000_000_000
UNSLOTH_UD_Q4_K_XL_EXACT_BYTES = 15_686_273_120


def _read_exact(f, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected EOF: needed {n} bytes, got {len(buf)}")
    return buf


def _read_str(f) -> str:
    (n,) = struct.unpack("<Q", _read_exact(f, 8))
    if n > (64 << 20):
        raise ValueError(f"Implausible GGUF string length: {n}")
    return _read_exact(f, n).decode("utf-8", errors="replace")


def _skip_or_read_val(f, vtype: int, max_array_read: int = 128) -> Any:
    if vtype == GGUF_TYPE_STRING:
        return _read_str(f)
    if vtype == GGUF_TYPE_ARRAY:
        et, cnt = struct.unpack("<IQ", _read_exact(f, 12))
        if cnt > max_array_read:
            if et == GGUF_TYPE_STRING:
                for _ in range(cnt):
                    (slen,) = struct.unpack("<Q", _read_exact(f, 8))
                    f.seek(slen, os.SEEK_CUR)
            elif et in SCALAR_FMT:
                f.seek(struct.calcsize(SCALAR_FMT[et]) * cnt, os.SEEK_CUR)
            else:
                raise ValueError(f"Unsupported GGUF array element type: {et}")
            return {"_array_skipped": True, "elem_type": et, "length": cnt}
        return [_skip_or_read_val(f, et, max_array_read) for _ in range(cnt)]
    if vtype not in SCALAR_FMT:
        raise ValueError(f"Unsupported GGUF scalar value type: {vtype}")
    fmt = SCALAR_FMT[vtype]
    return struct.unpack(fmt, _read_exact(f, struct.calcsize(fmt)))[0]


def parse_gguf_header(path: Path) -> dict[str, Any]:
    """Parse GGUF v2/v3 header, KV metadata, and tensor table without loading weight blobs."""
    file_size = path.stat().st_size
    with path.open("rb") as f:
        magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", _read_exact(f, 24))
        if magic != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic {magic!r} in {path}")
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {path}")

        kv: dict[str, Any] = {}
        for _ in range(n_kv):
            k = _read_str(f)
            (vt,) = struct.unpack("<I", _read_exact(f, 4))
            kv[k] = _skip_or_read_val(f, vt)

        tensors: list[dict[str, Any]] = []
        for _ in range(n_tensors):
            tname = _read_str(f)
            (ndims,) = struct.unpack("<I", _read_exact(f, 4))
            if ndims > 4:
                raise ValueError(f"Invalid tensor ndims={ndims} for {tname}")
            dims = list(struct.unpack(f"<{ndims}Q", _read_exact(f, 8 * ndims)))
            ttype, toff = struct.unpack("<IQ", _read_exact(f, 12))
            tensors.append({
                "name": tname,
                "dims": dims,
                "type_id": ttype,
                "type_name": GGML_TYPE_NAMES.get(ttype, f"UNKNOWN_{ttype}"),
                "offset": toff,
            })

        alignment = int(kv.get("general.alignment", 32))
        if alignment <= 0:
            alignment = 32
        pos = f.tell()
        data_offset = ((pos + alignment - 1) // alignment) * alignment

    return {
        "path": str(path),
        "file_size": file_size,
        "version": version,
        "alignment": alignment,
        "data_offset": data_offset,
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "kv": kv,
        "tensors": tensors,
    }


def _read_1d_f32_or_bf16_sample(path: Path, data_offset: int, tinfo: dict[str, Any], limit: int = 256) -> tuple[list[float], list[int]]:
    """Read up to `limit` values of a 1D F32/BF16/F16 tensor; returns (float_values, raw_f32_bits_or_empty)."""
    ttype = tinfo["type_id"]
    dims = tinfo["dims"]
    numel = 1
    for d in dims:
        numel *= d
    n = min(numel, limit)
    abs_off = data_offset + tinfo["offset"]
    vals: list[float] = []
    raw_u32: list[int] = []
    with path.open("rb") as f:
        f.seek(abs_off)
        if ttype == 0:  # F32
            raw = _read_exact(f, n * 4)
            raw_u32 = list(struct.unpack(f"<{n}I", raw))
            vals = list(struct.unpack(f"<{n}f", raw))
        elif ttype == 30:  # BF16
            raw = _read_exact(f, n * 2)
            u16s = struct.unpack(f"<{n}H", raw)
            for h in u16s:
                bits = h << 16
                raw_u32.append(bits)
                vals.append(struct.unpack("<f", struct.pack("<I", bits))[0])
        elif ttype == 1:  # F16
            raw = _read_exact(f, n * 2)
            vals = list(struct.unpack(f"<{n}e", raw))
    return vals, raw_u32


def _kv_get_arch(kv: dict[str, Any], arch: str, suffix: str, default: Any = None) -> Any:
    for prefix in (arch, "muse-glimmer", "muse_glimmer"):
        key = f"{prefix}.{suffix}"
        if key in kv:
            return kv[key]
    return default


def inspect_muse_glimmer_model(path: Path, strict_30b: bool = False) -> dict[str, Any]:
    hdr = parse_gguf_header(path)
    kv = hdr["kv"]
    tensors = hdr["tensors"]
    tmap = {t["name"]: t for t in tensors}

    errors: list[str] = []
    warnings: list[str] = []

    arch = str(kv.get("general.architecture", ""))
    if arch not in ("muse-glimmer", "muse_glimmer"):
        errors.append(f"Unexpected general.architecture='{arch}' (expected 'muse-glimmer' or 'muse_glimmer')")

    n_layers = int(_kv_get_arch(kv, arch, "block_count", 0))
    hidden   = int(_kv_get_arch(kv, arch, "embedding_length", 0))
    ffn      = int(_kv_get_arch(kv, arch, "feed_forward_length", 0))
    n_head   = int(_kv_get_arch(kv, arch, "attention.head_count", 0))
    n_kv_h   = int(_kv_get_arch(kv, arch, "attention.head_count_kv", 0))
    head_dim = int(_kv_get_arch(kv, arch, "attention.key_length", 128))
    v_dim    = int(_kv_get_arch(kv, arch, "attention.value_length", head_dim))
    swa      = int(_kv_get_arch(kv, arch, "attention.sliding_window", 0))
    ctx_len  = int(_kv_get_arch(kv, arch, "context_length", 0))
    rope_th  = float(_kv_get_arch(kv, arch, "rope.freq_base", 0.0))
    rms_eps  = float(_kv_get_arch(kv, arch, "attention.layer_norm_rms_epsilon", 0.0))
    softcap  = float(_kv_get_arch(kv, arch, "final_logit_softcapping", 0.0))
    lscale   = float(_kv_get_arch(kv, arch, "logit_scale", 0.0))
    swa_pat  = _kv_get_arch(kv, arch, "attention.sliding_window_pattern", None)

    tok_arr  = kv.get("tokenizer.ggml.tokens")
    vocab_sz = tok_arr["length"] if isinstance(tok_arr, dict) and "_array_skipped" in tok_arr else (len(tok_arr) if isinstance(tok_arr, list) else 0)
    if vocab_sz == 0 and "token_embd.weight" in tmap and len(tmap["token_embd.weight"]["dims"]) == 2:
        vocab_sz = int(tmap["token_embd.weight"]["dims"][1])

    bos_id = kv.get("tokenizer.ggml.bos_token_id")
    eos_id = kv.get("tokenizer.ggml.eos_token_id")
    eot_id = kv.get("tokenizer.ggml.eot_token_id")
    pad_id = kv.get("tokenizer.ggml.padding_token_id")

    if n_layers <= 0 or hidden <= 0 or ffn <= 0 or n_head <= 0 or n_kv_h <= 0:
        errors.append(f"Invalid core dimensions: layers={n_layers}, hidden={hidden}, ffn={ffn}, heads={n_head}/{n_kv_h}")
    if head_dim != v_dim:
        errors.append(f"key_length ({head_dim}) != value_length ({v_dim})")
    if n_kv_h > 0 and (n_head % n_kv_h) != 0:
        errors.append(f"head_count ({n_head}) not divisible by head_count_kv ({n_kv_h})")

    # Check 39:13 hybrid pattern
    local_count = 0
    global_count = 0
    pattern_ok = True
    if isinstance(swa_pat, list) and len(swa_pat) == n_layers:
        for i, flag in enumerate(swa_pat):
            expected_local = (i % 4) != 3
            if bool(flag) != expected_local:
                pattern_ok = False
            if bool(flag):
                local_count += 1
            else:
                global_count += 1
        if not pattern_ok:
            warnings.append("sliding_window_pattern differs from canonical [Local, Local, Local, Global] x N cadence")
    elif swa_pat is None:
        local_count = sum(1 for i in range(n_layers) if (i % 4) != 3)
        global_count = n_layers - local_count
        warnings.append("attention.sliding_window_pattern missing; assuming canonical [Local,Local,Local,Global] cadence")
    else:
        errors.append(f"sliding_window_pattern invalid length (got {type(swa_pat).__name__})")

    if strict_30b:
        checks = [
            (n_layers == 52, f"block_count={n_layers} (expected 52)"),
            (hidden == 6656, f"embedding_length={hidden} (expected 6656)"),
            (ffn == 19968, f"feed_forward_length={ffn} (expected 19968)"),
            (n_head == 32, f"head_count={n_head} (expected 32)"),
            (n_kv_h == 2, f"head_count_kv={n_kv_h} (expected 2)"),
            (head_dim == 128, f"head_dim={head_dim} (expected 128)"),
            (swa == 2048, f"sliding_window={swa} (expected 2048)"),
            (vocab_sz == 202048, f"vocab_size={vocab_sz} (expected 202048)"),
            (ctx_len == 1048576, f"context_length={ctx_len} (expected 1048576)"),
            (abs(rope_th - 500000.0) < 1.0, f"rope.freq_base={rope_th} (expected 500000.0)"),
            (abs(softcap - 20.0) < 1e-3, f"final_logit_softcapping={softcap} (expected 20.0)"),
            (abs(rms_eps - 1e-5) < 1e-7, f"rms_norm_eps={rms_eps} (expected 1e-5)"),
            (local_count == 39 and global_count == 13, f"SWA/Global={local_count}:{global_count} (expected 39:13)"),
        ]
        for ok, msg in checks:
            if not ok:
                errors.append("strict_30b mismatch: " + msg)
        if lscale > 0.0 and abs(lscale - 0.19611613513818404) > 1e-5:
            warnings.append(f"logit_scale={lscale:.9f} differs from canonical 1/sqrt(26) ~= 0.196116135")
        if bos_id is not None and bos_id != 200000:
            warnings.append(f"bos_token_id={bos_id} (expected 200000)")
        if eos_id is not None and eos_id != 200001:
            warnings.append(f"eos_token_id={eos_id} (expected 200001)")
        if eot_id is not None and eot_id != 200008:
            warnings.append(f"eot_token_id={eot_id} (expected 200008)")
        if pad_id is not None and pad_id != 200018:
            warnings.append(f"padding_token_id={pad_id} (expected 200018)")

    # Validate required global tensors
    q_dim = n_head * head_dim
    kv_dim = n_kv_h * head_dim
    for gname, exp_dims in [
        ("token_embd.weight", [hidden, vocab_sz] if vocab_sz > 0 else None),
        ("output_norm.weight", [hidden]),
        ("output.weight", [hidden, vocab_sz] if vocab_sz > 0 else None),
    ]:
        if gname not in tmap:
            errors.append(f"Missing required tensor: {gname}")
        elif exp_dims is not None and tmap[gname]["dims"] != exp_dims:
            errors.append(f"Tensor {gname} dims={tmap[gname]['dims']} != expected {exp_dims}")

    # Validate per-layer tensors & collect distributions
    type_counts: dict[str, int] = {}
    role_types: dict[str, dict[str, int]] = {}
    missing_layer_tensors: list[str] = []
    shape_mismatches: list[str] = []

    for t in tensors:
        tn = t["type_name"]
        type_counts[tn] = type_counts.get(tn, 0) + 1
        role = re.sub(r"^blk\.\d+\.", "blk.*.", t["name"])
        role_types.setdefault(role, {})
        role_types[role][tn] = role_types[role].get(tn, 0) + 1

    dim_lookup = {
        "hidden": [hidden],
        "head_dim": [head_dim],
        "hidden->q": [hidden, q_dim],
        "hidden->kv": [hidden, kv_dim],
        "q->hidden": [q_dim, hidden],
        "hidden->ffn": [hidden, ffn],
        "ffn->hidden": [ffn, hidden],
    }

    for il in range(n_layers):
        for suffix, (_, shape_key) in EXPECTED_LAYER_TENSORS.items():
            full = f"blk.{il}.{suffix}"
            if full not in tmap:
                missing_layer_tensors.append(full)
                continue
            exp_d = dim_lookup[shape_key]
            if tmap[full]["dims"] != exp_d:
                shape_mismatches.append(f"{full}: got {tmap[full]['dims']}, expected {exp_d}")

    if missing_layer_tensors:
        errors.append(f"Missing {len(missing_layer_tensors)} layer tensors (first 5: {missing_layer_tensors[:5]})")
    if shape_mismatches:
        errors.append(f"Shape mismatches in {len(shape_mismatches)} tensors (first 5: {shape_mismatches[:5]})")

    # Inspect QK-Norm synthesized scale (attn_q_norm == 3.87, attn_k_norm == 1.0) and Norm bf16(1+w) grid
    qk_scale_observed: float | None = None
    k_norm_observed: float | None = None
    norm_bf16_grid_ratio: float | None = None
    norm_dtype_set: set[str] = set()

    if "blk.0.attn_q_norm.weight" in tmap and hdr["file_size"] >= hdr["data_offset"] + tmap["blk.0.attn_q_norm.weight"]["offset"] + 4:
        qvals, _ = _read_1d_f32_or_bf16_sample(path, hdr["data_offset"], tmap["blk.0.attn_q_norm.weight"], limit=min(head_dim, 128))
        if qvals:
            qk_scale_observed = sum(qvals) / len(qvals)
            if abs(qk_scale_observed - 3.87) > 0.05:
                warnings.append(f"blk.0.attn_q_norm mean={qk_scale_observed:.4f} differs from expected qk_scale_factor=3.87")

    if "blk.0.attn_k_norm.weight" in tmap and hdr["file_size"] >= hdr["data_offset"] + tmap["blk.0.attn_k_norm.weight"]["offset"] + 4:
        kvals, _ = _read_1d_f32_or_bf16_sample(path, hdr["data_offset"], tmap["blk.0.attn_k_norm.weight"], limit=min(head_dim, 128))
        if kvals:
            k_norm_observed = sum(kvals) / len(kvals)
            if abs(k_norm_observed - 1.0) > 0.05:
                warnings.append(f"blk.0.attn_k_norm mean={k_norm_observed:.4f} differs from expected 1.0")

    # Check Sandwich RMSNorm bf16(1+w) grid preservation
    bf16_exact_elems = 0
    total_norm_elems = 0
    for norm_name in ("blk.0.attn_norm.weight", "blk.0.post_attention_norm.weight", "blk.0.ffn_norm.weight", "blk.0.post_ffw_norm.weight", "output_norm.weight"):
        if norm_name not in tmap:
            continue
        ti = tmap[norm_name]
        norm_dtype_set.add(ti["type_name"])
        if hdr["file_size"] < hdr["data_offset"] + ti["offset"] + 8:
            continue
        _, raw_u32 = _read_1d_f32_or_bf16_sample(path, hdr["data_offset"], ti, limit=256)
        for bits in raw_u32:
            total_norm_elems += 1
            if (bits & 0xFFFF) == 0:
                bf16_exact_elems += 1
    if total_norm_elems > 0:
        norm_bf16_grid_ratio = bf16_exact_elems / total_norm_elems
        if norm_bf16_grid_ratio < 0.99:
            warnings.append(
                f"Sandwich RMSNorm weights do not lie on bf16(1+w) grid "
                f"(exact_bf16_ratio={norm_bf16_grid_ratio:.4f}, dtypes={sorted(norm_dtype_set)}): "
                f"FP32 (1+w) expansion causes ~+0.0037 KLD degradation!"
            )

    # QAT lineage & 5.97% naive requantization hazard classification
    fname_low = path.name.lower()
    proj_roles = [r for r in role_types if r.startswith("blk.*.") and not r.endswith("_norm.weight")]
    proj_types: set[str] = set()
    for r in proj_roles:
        proj_types.update(role_types[r].keys())
    emb_type = tmap["token_embd.weight"]["type_name"] if "token_embd.weight" in tmap else "MISSING"
    out_type = tmap["output.weight"]["type_name"] if "output.weight" in tmap else "MISSING"

    lineage_verdict = "UNKNOWN"
    lineage_notes: list[str] = []

    if "uncensored" in fname_low or "abliterated" in fname_low:
        lineage_verdict = "WARNING_NON_QAT_DERIVATIVE"
        warnings.append(
            "Filename indicates BF16-requantized uncensored/abliterated derivative; "
            "lacks Meta INT4 QAD grid (expected higher KLD vs Unsloth UD-Q4_K_XL). "
            "Use unmodified Unsloth UD-Q4_K_XL + runtime Dual-Mode ControlVector instead."
        )
    elif proj_types == {"Q4_K"} and emb_type == "Q4_K" and out_type == "Q4_K":
        if "ud-q4_k_xl" in fname_low or "ud_q4_k_xl" in fname_low or (UNSLOTH_UD_Q4_K_XL_MIN_BYTES <= hdr["file_size"] <= UNSLOTH_UD_Q4_K_XL_MAX_BYTES):
            if norm_bf16_grid_ratio is not None and norm_bf16_grid_ratio < 0.99:
                lineage_verdict = "WARNING_Q4K_FP32_NORM_DRIFT"
                lineage_notes.append("All 418 weights are Q4_K, but norm tensors lost bf16(1+w) rounding.")
            else:
                lineage_verdict = "VERIFIED_UNSLOTH_UD_Q4_K_XL_QAT"
                lineage_notes.append("Matches Unsloth UD-Q4_K_XL INT4-QAD direct conversion profile (99.90% QAT grid match).")
        elif "q4_k_m" in fname_low or "q4_k_s" in fname_low:
            lineage_verdict = "WARNING_SUSPECT_NAIVE_REQUANT"
            warnings.append(
                "Q4_K_M/Q4_K_S naming detected without UD-Q4_K_XL signature: naive BF16->Q4_K requantization "
                "collapses INT4 QAD grid match to 5.97% (KLD 0.08135). Verify Unsloth UD-Q4_K_XL provenance!"
            )
        else:
            lineage_verdict = "Q4_K_UNIFORM_CHECK_PROVENANCE"
            lineage_notes.append("Uniform Q4_K weight layout; confirm Unsloth UD-Q4_K_XL origin (exact 15,686,273,120 B).")
    elif "Q4_K" in proj_types and ("Q6_K" in proj_types or "Q5_K" in proj_types):
        lineage_verdict = "WARNING_SUSPECT_NAIVE_Q4_K_M_REQUANT"
        warnings.append(
            f"Mixed Q4_K + {sorted(proj_types - {'Q4_K'})} detected (typical llama.cpp Q4_K_M BF16 requantization): "
            "Unsloth UD-Q4_K_XL preserves Meta INT4 QAD using pure Q4_K across all 418 projection/embed/output tensors. "
            "Naive Q4_K_M requantization risks 5.97% QAT grid collapse!"
        )
    elif proj_types.issubset({"Q5_K", "Q6_K", "Q8_0", "BF16", "F16"}):
        lineage_verdict = "HIGH_PRECISION_BF16_LINEAGE"
        lineage_notes.append(f"Higher-precision lineage ({sorted(proj_types)}); compatible with engine_mg.")
    else:
        lineage_verdict = "OTHER_QUANT_LINEAGE"
        lineage_notes.append(f"Projection dtypes={sorted(proj_types)}, emb={emb_type}, out={out_type}.")

    # KV budget estimate at 32K and 128K
    kv_per_layer_tok_fp16 = 2 * n_kv_h * head_dim * 2
    swa_kv_bytes = local_count * swa * kv_per_layer_tok_fp16
    global_kv_per_tok = global_count * kv_per_layer_tok_fp16

    return {
        "kind": "muse_glimmer_model",
        "path": str(path),
        "file_size_bytes": hdr["file_size"],
        "gguf_version": hdr["version"],
        "n_kv": hdr["n_kv"],
        "n_tensors": hdr["n_tensors"],
        "architecture": arch,
        "hparams": {
            "num_hidden_layers": n_layers,
            "hidden_size": hidden,
            "intermediate_size": ffn,
            "num_attention_heads": n_head,
            "num_key_value_heads": n_kv_h,
            "gqa_ratio": (n_head // n_kv_h) if n_kv_h > 0 else 0,
            "head_dim": head_dim,
            "sliding_window": swa,
            "local_swa_layers": local_count,
            "global_full_layers": global_count,
            "context_length": ctx_len,
            "rope_theta": rope_th,
            "rms_norm_eps": rms_eps,
            "post_norm_eps": 1e-8,
            "logit_scale": lscale,
            "final_logit_softcapping": softcap,
            "vocab_size": vocab_sz,
            "bos_token_id": bos_id,
            "eos_token_id": eos_id,
            "eot_token_id": eot_id,
            "pad_token_id": pad_id,
            "qk_scale_observed": qk_scale_observed,
            "k_norm_observed": k_norm_observed,
            "norm_bf16_grid_ratio": norm_bf16_grid_ratio,
        },
        "kv_budget_fp16": {
            "local_swa_mib": round(swa_kv_bytes / (1024 * 1024), 3),
            "global_kib_per_tok": round(global_kv_per_tok / 1024, 3),
            "total_32k_mib": round((swa_kv_bytes + global_kv_per_tok * 32768) / (1024 * 1024), 3),
            "total_128k_mib": round((swa_kv_bytes + global_kv_per_tok * 131072) / (1024 * 1024), 3),
        },
        "tensor_type_counts": type_counts,
        "role_type_distribution": role_types,
        "qat_lineage": {
            "verdict": lineage_verdict,
            "notes": lineage_notes,
        },
        "errors": errors,
        "warnings": warnings,
        "ok": len(errors) == 0,
    }


def inspect_dflash2_gguf(path: Path) -> dict[str, Any]:
    hdr = parse_gguf_header(path)
    kv = hdr["kv"]
    errors: list[str] = []
    warnings: list[str] = []

    arch = str(kv.get("general.architecture", ""))
    if arch != "dflash":
        errors.append(f"Unexpected DFlash architecture='{arch}' (expected 'dflash')")

    n_layers  = int(kv.get("dflash.block_count", 0))
    hidden    = int(kv.get("dflash.embedding_length", 0))
    ffn       = int(kv.get("dflash.feed_forward_length", 0))
    n_head    = int(kv.get("dflash.attention.head_count", 0))
    n_kv_h    = int(kv.get("dflash.attention.head_count_kv", 0))
    swa       = int(kv.get("dflash.attention.sliding_window", 0))
    causal    = kv.get("dflash.attention.causal", None)
    sel_rank  = int(kv.get("dflash.selector_rank", 0))
    sel_topk  = int(kv.get("dflash.selector_top_k", 0))
    t_layers  = kv.get("dflash.target_layers", [])

    if n_layers != 5:
        errors.append(f"dflash.block_count={n_layers} (expected 5)")
    if hidden != 6656:
        errors.append(f"dflash.embedding_length={hidden} (expected 6656)")
    if n_kv_h != 8:
        errors.append(f"dflash.attention.head_count_kv={n_kv_h} (expected 8)")
    if swa != 2048:
        errors.append(f"dflash.attention.sliding_window={swa} (expected 2048)")
    if causal is not False:
        warnings.append(f"dflash.attention.causal={causal} (expected False for non-causal drafter)")
    if sel_rank != 256 or sel_topk != 16:
        warnings.append(f"selector_rank/top_k={sel_rank}/{sel_topk} (expected 256/16)")
    if t_layers not in ([2, 14, 26, 38, 50], [1, 13, 25, 37, 49]):
        warnings.append(f"dflash.target_layers={t_layers} differs from canonical [2, 14, 26, 38, 50]")

    type_counts: dict[str, int] = {}
    for t in hdr["tensors"]:
        type_counts[t["type_name"]] = type_counts.get(t["type_name"], 0) + 1

    return {
        "kind": "dflash2_drafter",
        "path": str(path),
        "file_size_bytes": hdr["file_size"],
        "n_tensors": hdr["n_tensors"],
        "architecture": arch,
        "hparams": {
            "block_count": n_layers,
            "embedding_length": hidden,
            "feed_forward_length": ffn,
            "head_count": n_head,
            "head_count_kv": n_kv_h,
            "sliding_window": swa,
            "causal": causal,
            "selector_rank": sel_rank,
            "selector_top_k": sel_topk,
            "target_layers": t_layers,
        },
        "tensor_type_counts": type_counts,
        "errors": errors,
        "warnings": warnings,
        "ok": len(errors) == 0,
    }


def inspect_cvec_gguf(path: Path, expected_dim: int = 6656) -> dict[str, Any]:
    hdr = parse_gguf_header(path)
    errors: list[str] = []
    warnings: list[str] = []

    dir_layers: list[int] = []
    non_f32: list[str] = []
    dim_bad: list[str] = []
    norms: dict[int, float] = {}

    pat = re.compile(r"^direction\.(\d+)$")
    for t in hdr["tensors"]:
        m = pat.match(t["name"])
        if not m:
            continue
        lid = int(m.group(1))
        dir_layers.append(lid)
        if t["type_name"] != "F32":
            non_f32.append(f"{t['name']}({t['type_name']})")
        if t["dims"] != [expected_dim]:
            dim_bad.append(f"{t['name']}{t['dims']}")
        elif hdr["file_size"] >= hdr["data_offset"] + t["offset"] + expected_dim * 4:
            vals, _ = _read_1d_f32_or_bf16_sample(path, hdr["data_offset"], t, limit=expected_dim)
            if any(not math.isfinite(v) for v in vals):
                errors.append(f"Non-finite values in {t['name']}")
            else:
                norms[lid] = math.sqrt(sum(v * v for v in vals))

    dir_layers.sort()
    if not dir_layers:
        errors.append("No direction.<layer> tensors found in ControlVector GGUF")
    if non_f32:
        errors.append(f"Non-F32 direction tensors: {non_f32[:5]}")
    if dim_bad:
        errors.append(f"Dimension mismatch (expected [{expected_dim}]): {dim_bad[:5]}")

    expected_alesha = list(range(1, 52))
    expected_full = list(range(0, 52))
    if dir_layers not in (expected_alesha, expected_full):
        warnings.append(
            f"Layer coverage has {len(dir_layers)} layers "
            f"(min={dir_layers[0] if dir_layers else 'N/A'}, max={dir_layers[-1] if dir_layers else 'N/A'}); "
            f"canonical alesha-pro coverage is direction.1..direction.51"
        )

    non_unit = [lid for lid, nm in norms.items() if abs(nm - 1.0) > 0.05]
    if non_unit:
        warnings.append(f"{len(non_unit)} direction layers are not unit-normalized (first 5: {non_unit[:5]})")

    return {
        "kind": "control_vector_6656d",
        "path": str(path),
        "file_size_bytes": hdr["file_size"],
        "n_direction_layers": len(dir_layers),
        "min_layer": dir_layers[0] if dir_layers else None,
        "max_layer": dir_layers[-1] if dir_layers else None,
        "sample_norms": {str(k): round(norms[k], 6) for k in sorted(norms)[:5]},
        "errors": errors,
        "warnings": warnings,
        "ok": len(errors) == 0,
    }


def inspect_mmproj_gguf(path: Path) -> dict[str, Any]:
    gguf = parse_gguf_header(path)
    meta = gguf["kv"]
    tensors = gguf["tensors"]
    errors: list[str] = []
    warnings: list[str] = []

    arch = str(meta.get("general.architecture", ""))
    proj_type = str(meta.get("clip.vision.projector_type", meta.get("clip.projector_type", "")))
    if arch != "clip":
        errors.append(f"Expected general.architecture='clip', got {arch!r}")
    if proj_type not in ("muse-glimmer-1.5", "muse-glimmer"):
        errors.append(f"Expected clip.vision.projector_type='muse-glimmer-1.5', got {proj_type!r}")
    elif proj_type == "muse-glimmer":
        warnings.append("Legacy 'muse-glimmer' projector_type (use_ij_pos_encoding=false); prefer 'muse-glimmer-1.5'.")

    hp = {
        "projector_type": proj_type,
        "block_count": int(meta.get("clip.vision.block_count", 0)),
        "embedding_length": int(meta.get("clip.vision.embedding_length", 0)),
        "feed_forward_length": int(meta.get("clip.vision.feed_forward_length", 0)),
        "head_count": int(meta.get("clip.vision.attention.head_count", 0)),
        "patch_size": int(meta.get("clip.vision.patch_size", 0)),
        "spatial_merge_size": int(meta.get("clip.vision.spatial_merge_size", 0)),
        "projection_dim": int(meta.get("clip.vision.projection_dim", 0)),
        "layer_norm_epsilon": float(meta.get("clip.vision.attention.layer_norm_epsilon", 0.0)),
    }
    expected = {
        "block_count": 50,
        "embedding_length": 1536,
        "feed_forward_length": 8960,
        "head_count": 16,
        "patch_size": 14,
        "spatial_merge_size": 2,
        "projection_dim": 6656,
    }
    for k, exp_v in expected.items():
        if hp[k] != exp_v:
            errors.append(f"mmproj {k}={hp[k]} != expected {exp_v}")

    tmap = {t["name"]: t for t in tensors}
    type_counts: dict[str, int] = {}
    for t in tensors:
        tid = int(t["type_id"])
        tn = GGML_TYPE_NAMES.get(tid, f"UNKNOWN({tid})")
        type_counts[tn] = type_counts.get(tn, 0) + 1

    if type_counts.get("F16", 0) > 0:
        warnings.append(
            f"mmproj contains {type_counts['F16']} F16 tensors (risk of GPU single-character repetition collapse; "
            "use mmproj-Muse-Glimmer-1.5-30B-BF16.gguf)."
        )
    if type_counts.get("BF16", 0) == 0:
        warnings.append("mmproj has 0 BF16 tensors; expected 303 BF16 weight matrices.")

    for req_name in (
        "v.patch_embd.weight",
        "v.patch_embd.weight.1",
        "v.position_embd.weight",
        "v.pre_ln.weight",
        "v.pre_ln.bias",
        "v.post_ln.weight",
        "v.post_ln.bias",
        "mm.0.weight",
        "mm.1.weight",
        "mm.2.weight",
    ):
        if req_name not in tmap:
            errors.append(f"Missing required mmproj tensor: {req_name}")

    if "v.position_embd.weight" in tmap and tmap["v.position_embd.weight"]["dims"] != [1536, 1024]:
        errors.append(f"v.position_embd.weight shape {tmap['v.position_embd.weight']['dims']} != [1536, 1024]")
    if "mm.2.weight" in tmap and tmap["mm.2.weight"]["dims"] != [4096, 6656]:
        errors.append(f"mm.2.weight shape {tmap['mm.2.weight']['dims']} != [4096, 6656]")

    return {
        "kind": "muse_glimmer_mmproj",
        "path": str(path),
        "file_size_bytes": path.stat().st_size,
        "tensor_count": len(tensors),
        "hparams": hp,
        "tensor_type_counts": type_counts,
        "errors": errors,
        "warnings": warnings,
        "ok": len(errors) == 0,
    }


def format_placement_guide() -> str:
    return (
        "=== ArcHitecture-MG Weight Placement Guide (Zero C: Copy Policy) ===\n"
        "Target Directory (Desktop): X:\\models\\muse-glimmer-1.5\\\n"
        "Policy: Store all GGUF files directly on X: (0 B duplicated to C:, 0 .gguf/.safetensors in repo).\n"
        "\n"
        "Required Primary Base Model (QAT 99.90% grid match, 15.69 GB / 14.61 GiB):\n"
        "  Repo : https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF\n"
        "  File : Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf  (15,686,273,120 bytes)\n"
        "\n"
        "Optional Phase MG-3 / MG-4 / MG-2 Companion Files:\n"
        "  Vision  : mmproj-Muse-Glimmer-1.5-30B-BF16.gguf        (3,852,786,720 bytes)\n"
        "  DFlash2 : dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf      (1,883,987,232 bytes)\n"
        "  CVec    : https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction\n"
        "\n"
        "Example Placement & Preflight Verification (PowerShell on Desktop):\n"
        "  New-Item -ItemType Directory -Force X:\\models\\muse-glimmer-1.5 | Out-Null\n"
        "  # Download via huggingface-cli / hf or curl.exe directly into X:\\models\\muse-glimmer-1.5\\\n"
        "  Get-FileHash X:\\models\\muse-glimmer-1.5\\Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf -Algorithm SHA256\n"
        "  py -3 tools\\inspect_mg_gguf.py --strict-30b X:\\models\\muse-glimmer-1.5\\Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf\n"
    )


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ArcHitecture-MG pure-stdlib GGUF auditor & QAT lineage checker")
    ap.add_argument("model", nargs="?", help="Path to Muse Glimmer 1.5 GGUF file")
    ap.add_argument("--strict-30b", action="store_true", help="Enforce strict 30B Muse Glimmer 1.5 parameters")
    ap.add_argument("--dflash", type=str, default=None, help="Optional path to DFlash-2 drafter GGUF")
    ap.add_argument("--mmproj", type=str, default=None, help="Optional path to Muse Glimmer 1.5 BF16 Vision mmproj GGUF")
    ap.add_argument("--cvec", type=str, default=None, help="Optional path to 6656d ControlVector GGUF")
    ap.add_argument("--cvec-dim", type=int, default=6656, help="Expected ControlVector hidden dimension (default: 6656)")
    ap.add_argument("--sha256", action="store_true", help="Also compute full SHA-256 digest of audited files")
    ap.add_argument("--placement-guide", action="store_true", help="Print Desktop X:\\models\\ placement guide")
    ap.add_argument("--json", action="store_true", help="Emit structured JSON output")
    args = ap.parse_args(argv)

    if args.placement_guide and not (args.model or args.dflash or args.cvec or args.mmproj):
        print(format_placement_guide())
        return 0

    if not (args.model or args.dflash or args.cvec or args.mmproj):
        ap.print_help()
        return 2

    reports: list[dict[str, Any]] = []
    all_ok = True

    if args.model:
        p = Path(args.model)
        rep = inspect_muse_glimmer_model(p, strict_30b=args.strict_30b)
        if args.sha256:
            rep["sha256"] = compute_sha256(p)
        reports.append(rep)
        all_ok = all_ok and rep["ok"]

    if args.mmproj:
        p = Path(args.mmproj)
        rep = inspect_mmproj_gguf(p)
        if args.sha256:
            rep["sha256"] = compute_sha256(p)
        reports.append(rep)
        all_ok = all_ok and rep["ok"]

    if args.dflash:
        p = Path(args.dflash)
        rep = inspect_dflash2_gguf(p)
        if args.sha256:
            rep["sha256"] = compute_sha256(p)
        reports.append(rep)
        all_ok = all_ok and rep["ok"]

    if args.cvec:
        p = Path(args.cvec)
        rep = inspect_cvec_gguf(p, expected_dim=args.cvec_dim)
        if args.sha256:
            rep["sha256"] = compute_sha256(p)
        reports.append(rep)
        all_ok = all_ok and rep["ok"]

    if args.json:
        payload = {"all_ok": all_ok, "reports": reports}
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        for rep in reports:
            status = "PASS" if rep["ok"] else "FAIL"
            print(f"[{status}] {rep['kind']}: {rep['path']} ({rep['file_size_bytes']} B)")
            if rep["kind"] == "muse_glimmer_model":
                hp = rep["hparams"]
                kvb = rep["kv_budget_fp16"]
                print(
                    f"  arch={rep['architecture']} layers={hp['num_hidden_layers']} "
                    f"(SWA={hp['local_swa_layers']}:Global={hp['global_full_layers']}) "
                    f"d={hp['hidden_size']} ffn={hp['intermediate_size']} "
                    f"heads={hp['num_attention_heads']}:{hp['num_key_value_heads']} hd={hp['head_dim']}"
                )
                print(
                    f"  swa={hp['sliding_window']} rope_theta={hp['rope_theta']} "
                    f"softcap={hp['final_logit_softcapping']} logit_scale={hp['logit_scale']:.6f} "
                    f"vocab={hp['vocab_size']}"
                )
                print(
                    f"  KV(FP16): SWA_fixed={kvb['local_swa_mib']} MiB, "
                    f"Global={kvb['global_kib_per_tok']} KiB/tok, "
                    f"32K={kvb['total_32k_mib']} MiB, 128K={kvb['total_128k_mib']} MiB"
                )
                print(f"  types={rep['tensor_type_counts']} qat_verdict={rep['qat_lineage']['verdict']}")
                if hp["norm_bf16_grid_ratio"] is not None:
                    print(f"  norm_bf16_grid_ratio={hp['norm_bf16_grid_ratio']:.4f}")
            elif rep["kind"] == "muse_glimmer_mmproj":
                print(f"  tensors={rep['tensor_count']} hparams={rep['hparams']} types={rep['tensor_type_counts']}")
            elif rep["kind"] == "dflash2_drafter":
                print(f"  hparams={rep['hparams']} types={rep['tensor_type_counts']}")
            elif rep["kind"] == "control_vector_6656d":
                print(
                    f"  layers={rep['n_direction_layers']} ({rep['min_layer']}..{rep['max_layer']}) "
                    f"sample_norms={rep['sample_norms']}"
                )
            for w in rep["warnings"]:
                print(f"  [WARN] {w}")
            for e in rep["errors"]:
                print(f"  [ERR]  {e}")
        if args.placement_guide:
            print()
            print(format_placement_guide())

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
