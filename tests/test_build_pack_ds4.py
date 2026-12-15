# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Phase DS-0b unit tests for deepseek41 (pack v-DS4) support in tools/build_pack.py.

Synthetic GGUF files only (no model download, zero touch on real model paths).
Verifies:
  - 4096 B alignment of dense.bin (index.txt v4) and per-expert 4096 B alignment of experts.bin (native_experts.txt v6)
  - 1-pass Tee-Write primary + mirror bit-exact & head/tail/full SHA-256 parity
  - header_shard1.gguf verbatim copy, full model_config.json small-array retention, engram_token_map.bin, STRP v1
  - Companion atomic .part copy + verification for dspark (including MXFP4 geometry), mmproj, and engram_q5_k
  - Preflight disk-space guard refusal (writes 0 bytes on insufficient free space)
  - SHA-256 mismatch protection (never promotes corrupt .part to final path)
  - CLI end-to-end execution with --manifest-json and zero leftover .part files
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import struct
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import build_pack as bp  # noqa: E402


def _s(x: str) -> bytes:
    b = x.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _kv_u32(k: str, v: int) -> bytes:
    return _s(k) + struct.pack("<II", 4, v)


def _kv_f32(k: str, v: float) -> bytes:
    return _s(k) + struct.pack("<If", 6, v)


def _kv_bool(k: str, v: bool) -> bytes:
    return _s(k) + struct.pack("<I?", 7, v)


def _kv_str(k: str, v: str) -> bytes:
    return _s(k) + struct.pack("<I", 8) + _s(v)


def _kv_arr(k: str, etype: int, fmt: str, vals) -> bytes:
    return _s(k) + struct.pack("<IIQ", 9, etype, len(vals)) + struct.pack("<%d%s" % (len(vals), fmt), *vals)


def _kv_str_arr(k: str, vals) -> bytes:
    return _s(k) + struct.pack("<IIQ", 9, 8, len(vals)) + b"".join(_s(v) for v in vals)


def _write_gguf(path, kvs, tensors):
    infos, off, blobs = b"", 0, []
    for name, dims, tid, data in tensors:
        be, bb = bp.block_geometry(tid)
        ne = 1
        for d in dims:
            ne *= d
        assert len(data) == ne // be * bb, (name, len(data), ne // be * bb)
        infos += _s(name) + struct.pack("<I", len(dims)) + struct.pack("<%dQ" % len(dims), *dims)
        infos += struct.pack("<IQ", tid, off)
        pad = (-len(data)) % 32
        blobs.append(data + b"\0" * pad)
        off += len(data) + pad
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(kvs) + infos
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head)
        for b in blobs:
            f.write(b)
    return str(path)


def _rand_tensor_bytes(seed: int, dims, tid: int) -> bytes:
    be, bb = bp.block_geometry(tid)
    ne = 1
    for d in dims:
        ne *= d
    return random.Random(seed).randbytes(ne // be * bb)


def _make_synthetic_ds4_suite(tmp_path):
    """Create minimal synthetic deepseek41 shards + engram + dspark (MXFP4) + mmproj."""
    src_dir = tmp_path / "src_h"
    src_dir.mkdir()
    n_embd, n_ff, n_exp = 256, 256, 4

    head_offsets = [i * 100 for i in range(48)]
    head_vocab = [100 + i for i in range(48)]
    layer_mults = [1000003 + i * 17 for i in range(8)]
    compress_ratios = [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0]
    token_map = [i % 97 for i in range(128)]

    kvs_s1 = [
        _kv_str("general.architecture", "deepseek41"),
        _kv_u32("deepseek41.block_count", 2),
        _kv_u32("deepseek41.embedding_length", n_embd),
        _kv_u32("deepseek41.expert_count", n_exp),
        _kv_u32("deepseek41.expert_used_count", 2),
        _kv_f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-20),
        _kv_bool("deepseek41.expert_weights_norm", True),
        _kv_arr("deepseek41.attention.compress_ratios", 4, "I", compress_ratios),
        _kv_arr("deepseek41.attention.kv_source_layers", 4, "I", [2, 8, 14, 20]),
        _kv_arr("deepseek41.ple.head_offsets", 10, "Q", head_offsets),
        _kv_arr("deepseek41.ple.head_vocab_sizes", 10, "Q", head_vocab),
        _kv_arr("deepseek41.ple.layer_multipliers", 10, "Q", layer_mults),
        _kv_arr("deepseek41.swiglu_clamp_exp", 6, "f", [10.0, 10.0]),
        _kv_arr("deepseek41.swiglu_clamp_shexp", 6, "f", [10.0, 10.0]),
        _kv_arr("deepseek41.engram.token_map", 5, "i", token_map),
        _kv_str("tokenizer.ggml.model", "gpt2"),
        _kv_str("tokenizer.ggml.pre", "joyai-llm"),
        _kv_str_arr("tokenizer.ggml.tokens", ["<bos>", "<eos>", "hello", "world"]),
        _kv_str_arr("tokenizer.ggml.merges", ["h e", "l o"]),
        _kv_arr("tokenizer.ggml.token_type", 5, "i", [3, 3, 1, 1]),
        _kv_u32("tokenizer.ggml.bos_token_id", 0),
        _kv_u32("tokenizer.ggml.eos_token_id", 1),
        _kv_str("tokenizer.chat_template", "{%- set DSML = 'DSML' -%}{{ messages }}"),
    ]
    s1 = _write_gguf(src_dir / "ds41-00001-of-00006.gguf", kvs_s1, [])

    # Shard 2: dense tensors (Q8_0, Q6_K, Q5_K, BF16, F32) + Layer 0 routed experts (IQ1_S / Q2_K)
    s2_tensors = [
        ("token_embd.weight", [n_embd, 4], bp.T_Q8_0, _rand_tensor_bytes(1, [n_embd, 4], bp.T_Q8_0)),
        ("output.weight", [n_embd, 4], bp.T_Q6_K, _rand_tensor_bytes(2, [n_embd, 4], bp.T_Q6_K)),
        ("output_norm.weight", [n_embd], bp.T_F32, _rand_tensor_bytes(3, [n_embd], bp.T_F32)),
        ("blk.0.attn_q_a.weight", [n_embd, 64], bp.T_Q8_0, _rand_tensor_bytes(4, [n_embd, 64], bp.T_Q8_0)),
        ("blk.0.ffn_gate_shexp.weight", [n_embd, n_ff], bp.T_Q5_K, _rand_tensor_bytes(5, [n_embd, n_ff], bp.T_Q5_K)),
        ("blk.0.indexer.attn_k.weight", [64, 32], bp.T_BF16, _rand_tensor_bytes(6, [64, 32], bp.T_BF16)),
        ("blk.0.ffn_gate_exps.weight", [n_embd, n_ff, n_exp], 19, _rand_tensor_bytes(10, [n_embd, n_ff, n_exp], 19)),  # IQ1_S
        ("blk.0.ffn_up_exps.weight", [n_embd, n_ff, n_exp], 19, _rand_tensor_bytes(11, [n_embd, n_ff, n_exp], 19)),    # IQ1_S
        ("blk.0.ffn_down_exps.weight", [n_ff, n_embd, n_exp], 10, _rand_tensor_bytes(12, [n_ff, n_embd, n_exp], 10)),  # Q2_K
    ]
    s2 = _write_gguf(src_dir / "ds41-00002-of-00006.gguf", [_kv_u32("split.no", 1)], s2_tensors)

    # Shard 3: Layer 1 routed experts (IQ2_XXS / IQ3_XXS) + extra dense
    s3_tensors = [
        ("blk.1.attn_norm.weight", [n_embd], bp.T_F32, _rand_tensor_bytes(20, [n_embd], bp.T_F32)),
        ("blk.1.engram_kv.weight", [256, 64], bp.T_Q6_K, _rand_tensor_bytes(21, [256, 64], bp.T_Q6_K)),
        ("blk.1.ffn_gate_exps.weight", [n_embd, n_ff, n_exp], 16, _rand_tensor_bytes(22, [n_embd, n_ff, n_exp], 16)),  # IQ2_XXS
        ("blk.1.ffn_up_exps.weight", [n_embd, n_ff, n_exp], 16, _rand_tensor_bytes(23, [n_embd, n_ff, n_exp], 16)),    # IQ2_XXS
        ("blk.1.ffn_down_exps.weight", [n_ff, n_embd, n_exp], 18, _rand_tensor_bytes(24, [n_ff, n_embd, n_exp], 18)),  # IQ3_XXS
    ]
    s3 = _write_gguf(src_dir / "ds41-00003-of-00006.gguf", [_kv_u32("split.no", 2)], s3_tensors)

    # Companion files: Engram Q5_K, DSpark (with MXFP4 type 39), mmproj BF16
    engram = _write_gguf(
        src_dir / "ds41-00006-of-00006.gguf",
        [_kv_u32("split.no", 5)],
        [("per_layer_token_embd.weight", [256, 16], bp.T_Q5_K, _rand_tensor_bytes(30, [256, 16], bp.T_Q5_K))],
    )
    dspark = _write_gguf(
        src_dir / "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf",
        [_kv_str("general.architecture", "dflash")],
        [("blk.0.ffn_gate_exps.weight", [128, 64, 2], 39, _rand_tensor_bytes(40, [128, 64, 2], 39))],  # MXFP4
    )
    mmproj = _write_gguf(
        src_dir / "mmproj-BF16.gguf",
        [_kv_str("clip.projector_type", "deepseek41v")],
        [("mm.1.weight", [64, 32], bp.T_BF16, _rand_tensor_bytes(50, [64, 32], bp.T_BF16))],
    )
    return {
        "shards": [s1, s2, s3],
        "s2_tensors": dict((n, d) for n, _, _, d in s2_tensors),
        "s3_tensors": dict((n, d) for n, _, _, d in s3_tensors),
        "engram": engram,
        "dspark": dspark,
        "mmproj": mmproj,
        "head_offsets": head_offsets,
        "head_vocab": head_vocab,
        "layer_mults": layer_mults,
        "compress_ratios": compress_ratios,
        "token_map": token_map,
    }


def test_mxfp4_geometry():
    assert bp.block_geometry(39) == (32, 17)


def test_build_pack_ds4_full_alignment_tee_and_metadata(tmp_path):
    suite = _make_synthetic_ds4_suite(tmp_path)
    out_dir = tmp_path / "c_ds4" / "pack"
    mmproj_dst = tmp_path / "c_ds4" / "mmproj" / "mmproj-BF16.gguf"
    mirror_dir = tmp_path / "x_ds4"
    engram_dst = mirror_dir / "engram_q5_k.gguf"

    res = bp.build_pack(
        suite["shards"],
        out_dir=str(out_dir),
        mirror_dir=str(mirror_dir),
        engram_src=suite["engram"],
        engram_dst=str(engram_dst),
        dspark_src=suite["dspark"],
        mmproj_src=suite["mmproj"],
        mmproj_dst=str(mmproj_dst),
        min_free_out_gib=0.0,
        min_free_mirror_gib=0.0,
        verify_readback=True,
    )

    assert res["pack_format"] == "v-DS4"
    assert res["architecture"] == "deepseek41"
    assert res["align_bytes"] == 4096
    assert res["native_experts_version"] == 6
    assert res["mirror_verified"] is True
    assert res["n_layers"] == 2
    assert res["n_expert"] == 4

    # Zero leftover .part files anywhere
    leftover_parts = list((tmp_path / "c_ds4").rglob("*.part")) + list(mirror_dir.rglob("*.part"))
    assert leftover_parts == []

    # 1. dense.bin: 4096 B aligned and bit-exact for all dense tensors (including Q8_0/Q6_K/Q5_K/BF16/F32)
    idx_lines = (out_dir / "index.txt").read_text(encoding="utf-8").splitlines()
    assert idx_lines[0].startswith("# architec pack index v4")
    assert "# align 4096 " in idx_lines[1]
    dense_raw = (out_dir / "dense.bin").read_bytes()
    assert len(dense_raw) % 4096 == 0
    all_src_dense = {**suite["s2_tensors"], **suite["s3_tensors"]}
    parsed_dense = 0
    for line in idx_lines[2:]:
        parts = line.split()
        name, _tid, off, nb = parts[0], int(parts[1]), int(parts[2]), int(parts[3])
        assert off % 4096 == 0, f"{name} offset {off} not 4096-aligned"
        assert dense_raw[off:off + nb] == all_src_dense[name]
        parsed_dense += 1
    assert parsed_dense == 8

    # 2. experts.bin: primary == mirror bit-exact, every expert 4096 B aligned with zero tail padding
    prim_exp = (out_dir / "experts.bin").read_bytes()
    mirr_exp = (mirror_dir / "experts.bin").read_bytes()
    assert prim_exp == mirr_exp
    assert len(prim_exp) % 4096 == 0
    assert hashlib.sha256(prim_exp).hexdigest() == res["experts_sha256"]

    nf_lines = (out_dir / "native_experts.txt").read_text(encoding="utf-8").splitlines()
    assert nf_lines[0].startswith("# architec native experts v6:")
    for line in nf_lines[1:]:
        cols = line.split()
        layer, off, blob, stride = int(cols[0]), int(cols[3]), int(cols[4]), int(cols[5])
        assert off % 4096 == 0
        assert stride % 4096 == 0
        assert stride >= blob and (stride - blob) < 4096
        src_map = suite["s2_tensors"] if layer == 0 else suite["s3_tensors"]
        g_all = src_map[f"blk.{layer}.ffn_gate_exps.weight"]
        u_all = src_map[f"blk.{layer}.ffn_up_exps.weight"]
        d_all = src_map[f"blk.{layer}.ffn_down_exps.weight"]
        gp, up, dp = len(g_all) // 4, len(u_all) // 4, len(d_all) // 4
        for e in range(4):
            eo = off + e * stride
            expected_blob = g_all[e * gp:(e + 1) * gp] + u_all[e * up:(e + 1) * up] + d_all[e * dp:(e + 1) * dp]
            assert prim_exp[eo:eo + blob] == expected_blob
            assert prim_exp[eo + blob:eo + stride] == b"\0" * (stride - blob)

    # 3. header_shard1.gguf, model_config.json (all small arrays intact), engram_token_map.bin, STRP v1
    assert (out_dir / "header_shard1.gguf").read_bytes() == open(suite["shards"][0], "rb").read()
    cfg = json.loads((out_dir / "model_config.json").read_text(encoding="utf-8"))
    assert cfg["general.architecture"] == "deepseek41"
    assert cfg["deepseek41.ple.head_offsets"] == suite["head_offsets"]
    assert cfg["deepseek41.ple.head_vocab_sizes"] == suite["head_vocab"]
    assert cfg["deepseek41.ple.layer_multipliers"] == suite["layer_mults"]
    assert cfg["deepseek41.attention.compress_ratios"] == suite["compress_ratios"]
    assert cfg["deepseek41.swiglu_clamp_exp"] == [10.0, 10.0]

    tmap_raw = (out_dir / "engram_token_map.bin").read_bytes()
    assert list(struct.unpack("<128i", tmap_raw)) == suite["token_map"]

    strp_raw = (out_dir / "expert-profile-init.bin").read_bytes()
    assert strp_raw[:4] == b"STRP"
    ver, nl, ne, slots, n_ranked = struct.unpack_from("<5I", strp_raw, 4)
    assert (ver, nl, ne, slots, n_ranked) == (1, 2, 4, 8, 8)

    # 4. Companions verified
    assert (out_dir / "dspark" / "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf").read_bytes() == open(suite["dspark"], "rb").read()
    assert mmproj_dst.read_bytes() == open(suite["mmproj"], "rb").read()
    assert engram_dst.read_bytes() == open(suite["engram"], "rb").read()

    # 5. Re-running companion copy reuses verified files cleanly
    res2 = bp._atomic_copy_verified(
        suite["mmproj"], str(mmproj_dst),
        expected_sha256=res["companions"]["mmproj"]["sha256"],
        verify_readback=True,
    )
    assert res2["status"] == "reused_verified"


def test_build_pack_ds4_preflight_refuses_without_writing(tmp_path):
    suite = _make_synthetic_ds4_suite(tmp_path)
    out_dir = tmp_path / "never_created"
    with pytest.raises(RuntimeError, match="Insufficient disk space"):
        bp.build_pack(
            suite["shards"],
            out_dir=str(out_dir),
            min_free_out_gib=1e9,
            min_free_mirror_gib=0.0,
        )
    assert not out_dir.exists()


def test_atomic_copy_rejects_bad_sha256_without_promoting(tmp_path):
    src = tmp_path / "src.bin"
    dst = tmp_path / "dst.bin"
    src.write_bytes(b"hello-ds4-world" * 100)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        bp._atomic_copy_verified(str(src), str(dst), expected_sha256="0" * 64)
    assert not dst.exists()


def test_build_pack_ds4_cli_with_manifest(tmp_path, capsys):
    suite = _make_synthetic_ds4_suite(tmp_path)
    manifest = {
        "files": [
            {"path": os.path.basename(p), "sha256": bp.hash_file_full_and_edges(p)["sha256"]}
            for p in (suite["shards"][0], suite["engram"], suite["dspark"], suite["mmproj"])
        ]
    }
    mf_path = tmp_path / "manifest.json"
    mf_path.write_text(json.dumps(manifest), encoding="utf-8")

    out_dir = tmp_path / "cli_c" / "pack"
    mmproj_dst = tmp_path / "cli_c" / "mmproj" / "mmproj-BF16.gguf"
    mirror_dir = tmp_path / "cli_x"
    engram_dst = mirror_dir / "engram_q5_k.gguf"

    rc = bp.main([
        "pack", *suite["shards"], str(out_dir),
        "--mirror-dir", str(mirror_dir),
        "--engram-src", suite["engram"],
        "--engram-dst", str(engram_dst),
        "--dspark-src", suite["dspark"],
        "--mmproj-src", suite["mmproj"],
        "--mmproj-dst", str(mmproj_dst),
        "--manifest-json", str(mf_path),
        "--min-free-out-gib", "0",
        "--min-free-mirror-gib", "0",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["pack_format"] == "v-DS4"
    assert payload["mirror_verified"] is True
    assert list((tmp_path / "cli_c").rglob("*.part")) == []
    assert list(mirror_dir.rglob("*.part")) == []
