#!/usr/bin/env python3
# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
"""Deterministic unit tests for tools/inspect_mg_gguf.py using synthetic minimal GGUF binaries."""
from __future__ import annotations

import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import inspect_mg_gguf as mg  # noqa: E402


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv(key: str, vtype: int, val) -> bytes:
    out = _pack_str(key) + struct.pack("<I", vtype)
    if vtype == mg.GGUF_TYPE_STRING:
        out += _pack_str(val)
    elif vtype == mg.GGUF_TYPE_ARRAY:
        et, items = val
        out += struct.pack("<IQ", et, len(items))
        for it in items:
            if et == mg.GGUF_TYPE_STRING:
                out += _pack_str(it)
            else:
                out += struct.pack(mg.SCALAR_FMT[et], it)
    else:
        out += struct.pack(mg.SCALAR_FMT[vtype], val)
    return out


def _f32_bf16_rounded(v: float) -> float:
    bits = struct.unpack("<I", struct.pack("<f", v))[0]
    bits &= 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def write_synthetic_gguf(path: Path, kvs: list[tuple[str, int, object]], tensors: list[tuple[str, list[int], int, bytes]]) -> None:
    alignment = 32
    buf = bytearray()
    buf += struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kvs))
    for k, vt, v in kvs:
        buf += _pack_kv(k, vt, v)

    offsets: list[int] = []
    cur_off = 0
    for _, _, _, raw in tensors:
        offsets.append(cur_off)
        cur_off += ((len(raw) + alignment - 1) // alignment) * alignment

    for (name, dims, ttype, _), off in zip(tensors, offsets):
        buf += _pack_str(name)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", ttype, off)

    pad = (alignment - (len(buf) % alignment)) % alignment
    buf += b"\x00" * pad

    for (_, _, _, raw), off in zip(tensors, offsets):
        buf += raw
        tpad = (alignment - (len(raw) % alignment)) % alignment
        buf += b"\x00" * tpad

    path.write_bytes(bytes(buf))


def build_synthetic_mg_gguf(
    path: Path,
    arch: str = "muse-glimmer",
    n_layers: int = 52,
    hidden: int = 6656,
    ffn: int = 19968,
    n_head: int = 32,
    n_kv: int = 2,
    hd: int = 128,
    vocab: int = 202048,
    proj_type: int = 12,
    mixed_ffn_down_type: int | None = None,
    bf16_norm_grid: bool = True,
    qk_scale: float = 3.87,
) -> None:
    swa_pat = [(i % 4) != 3 for i in range(n_layers)]
    kvs = [
        ("general.architecture", mg.GGUF_TYPE_STRING, arch),
        ("general.alignment", mg.GGUF_TYPE_UINT32, 32),
        (f"{arch}.block_count", mg.GGUF_TYPE_UINT32, n_layers),
        (f"{arch}.context_length", mg.GGUF_TYPE_UINT32, 1048576),
        (f"{arch}.embedding_length", mg.GGUF_TYPE_UINT32, hidden),
        (f"{arch}.feed_forward_length", mg.GGUF_TYPE_UINT32, ffn),
        (f"{arch}.attention.head_count", mg.GGUF_TYPE_UINT32, n_head),
        (f"{arch}.attention.head_count_kv", mg.GGUF_TYPE_UINT32, n_kv),
        (f"{arch}.attention.key_length", mg.GGUF_TYPE_UINT32, hd),
        (f"{arch}.attention.value_length", mg.GGUF_TYPE_UINT32, hd),
        (f"{arch}.attention.sliding_window", mg.GGUF_TYPE_UINT32, 2048),
        (f"{arch}.attention.sliding_window_pattern", mg.GGUF_TYPE_ARRAY, (mg.GGUF_TYPE_BOOL, swa_pat)),
        (f"{arch}.attention.layer_norm_rms_epsilon", mg.GGUF_TYPE_FLOAT32, 1e-5),
        (f"{arch}.rope.freq_base", mg.GGUF_TYPE_FLOAT32, 500000.0),
        (f"{arch}.logit_scale", mg.GGUF_TYPE_FLOAT32, 0.19611613513818404),
        (f"{arch}.final_logit_softcapping", mg.GGUF_TYPE_FLOAT32, 20.0),
        ("tokenizer.ggml.bos_token_id", mg.GGUF_TYPE_UINT32, 200000),
        ("tokenizer.ggml.eos_token_id", mg.GGUF_TYPE_UINT32, 200001),
        ("tokenizer.ggml.eot_token_id", mg.GGUF_TYPE_UINT32, 200008),
        ("tokenizer.ggml.padding_token_id", mg.GGUF_TYPE_UINT32, 200018),
    ]

    norm_val = _f32_bf16_rounded(1.125) if bf16_norm_grid else 1.1234567
    norm_sample = struct.pack("<256f", *([norm_val] * 256))
    qnorm_raw = struct.pack(f"<{hd}f", *([qk_scale] * hd))
    knorm_raw = struct.pack(f"<{hd}f", *([1.0] * hd))

    tensors: list[tuple[str, list[int], int, bytes]] = [
        ("token_embd.weight", [hidden, vocab], proj_type, b"\x00" * 16),
        ("output_norm.weight", [hidden], 0, norm_sample),
        ("output.weight", [hidden, vocab], proj_type, b"\x00" * 16),
    ]
    q_dim = n_head * hd
    kv_dim = n_kv * hd
    for il in range(n_layers):
        fdown_t = mixed_ffn_down_type if (mixed_ffn_down_type is not None and il == 0) else proj_type
        n_blob = norm_sample if il == 0 else b"\x00" * 16
        qn_blob = qnorm_raw if il == 0 else b"\x00" * 16
        kn_blob = knorm_raw if il == 0 else b"\x00" * 16
        tensors.extend([
            (f"blk.{il}.attn_norm.weight", [hidden], 0, n_blob),
            (f"blk.{il}.post_attention_norm.weight", [hidden], 0, n_blob),
            (f"blk.{il}.attn_q.weight", [hidden, q_dim], proj_type, b"\x00" * 16),
            (f"blk.{il}.attn_k.weight", [hidden, kv_dim], proj_type, b"\x00" * 16),
            (f"blk.{il}.attn_v.weight", [hidden, kv_dim], proj_type, b"\x00" * 16),
            (f"blk.{il}.attn_output.weight", [q_dim, hidden], proj_type, b"\x00" * 16),
            (f"blk.{il}.attn_gate.weight", [hidden, q_dim], proj_type, b"\x00" * 16),
            (f"blk.{il}.attn_q_norm.weight", [hd], 0, qn_blob),
            (f"blk.{il}.attn_k_norm.weight", [hd], 0, kn_blob),
            (f"blk.{il}.ffn_norm.weight", [hidden], 0, n_blob),
            (f"blk.{il}.post_ffw_norm.weight", [hidden], 0, n_blob),
            (f"blk.{il}.ffn_gate.weight", [hidden, ffn], proj_type, b"\x00" * 16),
            (f"blk.{il}.ffn_up.weight", [hidden, ffn], proj_type, b"\x00" * 16),
            (f"blk.{il}.ffn_down.weight", [ffn, hidden], fdown_t, b"\x00" * 16),
        ])
    write_synthetic_gguf(path, kvs, tensors)


class TestInspectMgGguf(unittest.TestCase):
    def test_valid_unsloth_ud_q4_k_xl_strict_30b(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
            build_synthetic_mg_gguf(p, arch="muse-glimmer", bf16_norm_grid=True)
            rep = mg.inspect_muse_glimmer_model(p, strict_30b=True)
            self.assertTrue(rep["ok"], rep["errors"])
            self.assertEqual(rep["n_tensors"], 731)
            self.assertEqual(rep["hparams"]["local_swa_layers"], 39)
            self.assertEqual(rep["hparams"]["global_full_layers"], 13)
            self.assertAlmostEqual(rep["kv_budget_fp16"]["local_swa_mib"], 78.0, places=3)
            self.assertAlmostEqual(rep["kv_budget_fp16"]["global_kib_per_tok"], 13.0, places=3)
            self.assertEqual(rep["qat_lineage"]["verdict"], "VERIFIED_UNSLOTH_UD_Q4_K_XL_QAT")
            self.assertEqual(rep["warnings"], [])

    def test_underscore_architecture_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
            build_synthetic_mg_gguf(p, arch="muse_glimmer", bf16_norm_grid=True)
            rep = mg.inspect_muse_glimmer_model(p, strict_30b=True)
            self.assertTrue(rep["ok"], rep["errors"])

    def test_detects_naive_requant_and_fp32_norm_drift(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
            build_synthetic_mg_gguf(p, mixed_ffn_down_type=14, bf16_norm_grid=False)
            rep = mg.inspect_muse_glimmer_model(p, strict_30b=True)
            self.assertTrue(rep["ok"])
            self.assertEqual(rep["qat_lineage"]["verdict"], "WARNING_SUSPECT_NAIVE_Q4_K_M_REQUANT")
            joined = "\n".join(rep["warnings"])
            self.assertIn("bf16(1+w)", joined)
            self.assertIn("5.97%", joined)

    def test_rejects_wrong_architecture(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.gguf"
            build_synthetic_mg_gguf(p, arch="llama", n_layers=4, hidden=256, ffn=512, n_head=4, n_kv=2, hd=64, vocab=100)
            rep = mg.inspect_muse_glimmer_model(p, strict_30b=False)
            self.assertFalse(rep["ok"])
            self.assertTrue(any("general.architecture" in e for e in rep["errors"]))

    def test_dflash2_auditor(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
            kvs = [
                ("general.architecture", mg.GGUF_TYPE_STRING, "dflash"),
                ("dflash.block_count", mg.GGUF_TYPE_UINT32, 5),
                ("dflash.embedding_length", mg.GGUF_TYPE_UINT32, 6656),
                ("dflash.feed_forward_length", mg.GGUF_TYPE_UINT32, 19968),
                ("dflash.attention.head_count", mg.GGUF_TYPE_UINT32, 32),
                ("dflash.attention.head_count_kv", mg.GGUF_TYPE_UINT32, 8),
                ("dflash.attention.sliding_window", mg.GGUF_TYPE_UINT32, 2048),
                ("dflash.attention.causal", mg.GGUF_TYPE_BOOL, False),
                ("dflash.selector_rank", mg.GGUF_TYPE_UINT32, 256),
                ("dflash.selector_top_k", mg.GGUF_TYPE_UINT32, 16),
                ("dflash.target_layers", mg.GGUF_TYPE_ARRAY, (mg.GGUF_TYPE_UINT32, [2, 14, 26, 38, 50])),
            ]
            write_synthetic_gguf(p, kvs, [("blk.0.attn_q.weight", [6656, 4096], 12, b"\x00" * 16)])
            rep = mg.inspect_dflash2_gguf(p)
            self.assertTrue(rep["ok"], rep["errors"])
            self.assertEqual(rep["warnings"], [])

    def test_alesha_cvec_auditor(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "refusal_direction.gguf"
            dim = 6656
            u = [1.0 / math.sqrt(dim)] * dim
            raw = struct.pack(f"<{dim}f", *u)
            tensors = [(f"direction.{l}", [dim], 0, raw) for l in range(1, 52)]
            write_synthetic_gguf(p, [("general.architecture", mg.GGUF_TYPE_STRING, "controlvector")], tensors)
            rep = mg.inspect_cvec_gguf(p, expected_dim=dim)
            self.assertTrue(rep["ok"], rep["errors"])
            self.assertEqual(rep["n_direction_layers"], 51)
            self.assertEqual(rep["warnings"], [])

    def test_cli_json_and_placement_guide(self) -> None:
        self.assertEqual(mg.main(["--placement-guide"]), 0)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
            build_synthetic_mg_gguf(p)
            rc = mg.main(["--strict-30b", "--json", str(p)])
            self.assertEqual(rc, 0)
            guide = mg.format_placement_guide()
            self.assertIn("X:\\models\\muse-glimmer-1.5", guide)
            self.assertNotIn("C:\\" + "Users\\", guide)


if __name__ == "__main__":
    unittest.main()
