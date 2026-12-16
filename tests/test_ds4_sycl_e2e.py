# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""End-to-end Xe2 SYCL parity test: architec-ds4.exe vs architec-ds4-oracle.exe on a synthetic 6-layer DS4 pack.

Covers ALL 6 layer patterns (L00 r=0, L01 r=0, L02 r=2 KV+Indexer Full, L03 r=2 Reuse, L04 r=1 Coarse+Pin,
L05 r=1 Reindex + Terminal Collapse + Output), odd-length (T=17) chunked prefill (chunk=7 -> tests 2:1 odd staging!),
L1 VRAM + L2 DDR5 (pcie_split IQ1_S AVX-512/AVX2) + L3 Dual-NVMe, Mode 1 pinned, Mode 2 free-running,
XMX FP16 prefill, and Prefill vs sequential 1-token Decode parity.
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import random
import struct
import subprocess
import tempfile

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent


def _run_env() -> dict[str, str]:
    env = dict(os.environ)
    extra = []
    for base in (env.get("ONEAPI_ROOT"), r"C:\Program Files (x86)\Intel\oneAPI"):
        if base:
            b = pathlib.Path(base) / "compiler" / "latest" / "bin"
            if b.is_dir():
                extra.append(str(b))
    if extra:
        env["PATH"] = os.pathsep.join(extra + [env.get("PATH", "")])
    return env


def _find_bin(name: str) -> pathlib.Path | None:
    for d in (REPO / "build", REPO / "build-e12-verify"):
        for sfx in (".exe", ""):
            p = d / (name + sfx)
            if p.is_file():
                return p
    return None


def _pack_f32(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def _rand_f32(rng: random.Random, n: int, std: float) -> list[float]:
    return [rng.gauss(0.0, std) for _ in range(n)]


def _f32_to_f16_bits(v: float) -> int:
    return struct.unpack("<H", struct.pack("<e", max(-65504.0, min(65504.0, v))))[0]


def _quant_q8_0(vals: list[float]) -> bytes:
    assert len(vals) % 32 == 0
    out = bytearray()
    for i in range(0, len(vals), 32):
        blk = vals[i : i + 32]
        amax = max(abs(x) for x in blk)
        d = amax / 127.0 if amax > 0.0 else 0.0
        inv = (1.0 / d) if d > 0.0 else 0.0
        out += struct.pack("<H", _f32_to_f16_bits(d))
        for x in blk:
            q = int(round(x * inv))
            q = max(-127, min(127, q))
            out.append(q & 0xFF)
    return bytes(out)


def _rand_iq1_s_bytes(rng: random.Random, rows: int, cols: int) -> bytes:
    assert cols % 256 == 0
    nb = cols // 256
    out = bytearray()
    for _ in range(rows * nb):
        # block_iq1_s = 2B f16 d + 32B qs + 16B qh = 50 B
        d_bits = _f32_to_f16_bits(rng.uniform(0.005, 0.015))
        out += struct.pack("<H", d_bits)
        out += bytes(rng.getrandbits(8) for _ in range(32))
        # keep ls small (0..2) so output variance stays well-behaved
        for _ib in range(8):
            h = (rng.getrandbits(12)) | ((rng.randint(0, 1) & 7) << 12) | (rng.randint(0, 1) << 15)
            out += struct.pack("<H", h)
    return bytes(out)


def _build_synthetic_pack(pack_dir: pathlib.Path, mirror_path: pathlib.Path) -> list[int]:
    rng = random.Random(20261216)
    n_layers = 6
    D = 256
    HC = 4
    D_hc = HC * D
    n_head = 16
    d_kv = 512
    q_lora = 256
    out_groups = 8
    out_rank = 128
    q_full = n_head * d_kv        # 8192
    group_in = q_full // out_groups  # 1024
    oa_dim = out_groups * out_rank   # 1024
    idx_h = 32
    idx_k = 128
    d_ff = 256
    n_expert = 16
    k_used = 4
    vocab = 128

    dense_entries = []
    dense_buf = bytearray()

    def add_dense(name: str, ggml_type: int, raw: bytes, dims: list[int]):
        # Align each tensor to 256 bytes
        pad = (-len(dense_buf)) & 255
        if pad:
            dense_buf.extend(b"\x00" * pad)
        off = len(dense_buf)
        dense_buf.extend(raw)
        dense_entries.append((name, ggml_type, off, len(raw), dims))

    def add_f32(name: str, vals: list[float], dims: list[int]):
        add_dense(name, 0, _pack_f32(vals), dims)

    def add_q8(name: str, rows: int, cols: int, std: float, dims: list[int]):
        add_dense(name, 8, _quant_q8_0(_rand_f32(rng, rows * cols, std)), dims)

    add_f32("token_embd.weight", _rand_f32(rng, vocab * D, 0.2), [D, vocab])

    compress_ratios = [0, 0, 2, 2, 1, 1]
    kv_sources = {2, 4}
    idx_sources = {2, 4, 5}

    for L in range(n_layers):
        p = f"blk.{L}."
        for sub in ("attn", "ffn"):
            add_f32(p + f"hc_{sub}_fn.weight", _rand_f32(rng, 24 * D_hc, 0.03), [D_hc, 24])
            add_f32(p + f"hc_{sub}_base.weight", [0.0] * 24, [24])
            add_f32(p + f"hc_{sub}_scale.weight", [0.2, 0.2, 0.2], [3])

        add_f32(p + "attn_norm.weight", [1.0] * D, [D])
        add_q8(p + "attn_q_a.weight", q_lora, D, 0.08, [D, q_lora])
        add_f32(p + "attn_q_a_norm.weight", [1.0] * q_lora, [q_lora])
        add_q8(p + "attn_q_b.weight", q_full, q_lora, 0.05, [q_lora, q_full])
        add_q8(p + "attn_kv.weight", d_kv, D, 0.08, [D, d_kv])
        add_f32(p + "attn_kv_a_norm.weight", [1.0] * d_kv, [d_kv])
        add_f32(p + "attn_sinks.weight", [0.0] * n_head, [n_head])
        add_q8(p + "attn_output_a.weight", out_groups * out_rank, group_in, 0.04, [group_in, out_rank, out_groups])
        add_q8(p + "attn_output_b.weight", D, oa_dim, 0.04, [oa_dim, D])

        if L in kv_sources:
            add_q8(p + "attn_compressor_kv.weight", d_kv, D, 0.08, [D, d_kv])
            if compress_ratios[L] == 2:
                add_q8(p + "attn_compressor_gate.weight", d_kv, D, 0.08, [D, d_kv])
            add_f32(p + "attn_compressor_norm.weight", [1.0] * d_kv, [d_kv])
            add_q8(p + "indexer.attn_k.weight", idx_k, d_kv, 0.08, [d_kv, idx_k])
            add_f32(p + "indexer.k_norm.weight", [1.0] * idx_k, [idx_k])

        if L in idx_sources:
            add_q8(p + "indexer.attn_q_b.weight", idx_h * idx_k, q_lora, 0.05, [q_lora, idx_h * idx_k])
            add_f32(p + "indexer.proj.weight", _rand_f32(rng, idx_h * D, 0.08), [D, idx_h])

        add_f32(p + "ffn_norm.weight", [1.0] * D, [D])
        add_q8(p + "ffn_gate_shexp.weight", d_ff, D, 0.06, [D, d_ff])
        add_q8(p + "ffn_up_shexp.weight", d_ff, D, 0.06, [D, d_ff])
        add_q8(p + "ffn_down_shexp.weight", D, d_ff, 0.06, [d_ff, D])
        add_f32(p + "ffn_gate_inp.weight", _rand_f32(rng, n_expert * D, 0.12), [D, n_expert])
        add_f32(p + "exp_probs_b.bias", _rand_f32(rng, n_expert, 0.05), [n_expert])
        add_f32(p + "exp_probs_b_vl.bias", [0.0] * n_expert, [n_expert])

    add_f32("output_norm.weight", [1.0] * D, [D])
    add_q8("output.weight", vocab, D, 0.08, [D, vocab])

    (pack_dir / "dense.bin").write_bytes(dense_buf)
    idx_lines = [f"# pack index v4 pool {len(dense_buf)}"]
    for name, ty, off, nb, dims in dense_entries:
        idx_lines.append(f"{name} {ty} {off} {nb} {len(dims)} " + " ".join(str(x) for x in dims))
    (pack_dir / "index.txt").write_text("\n".join(idx_lines) + "\n", encoding="utf-8")

    # Build experts.bin (4096 B aligned): L0/L1 use IQ1_S (19), L2..5 use Q8_0 (8) to test BOTH paths!
    exp_buf = bytearray()
    nex_lines = []
    for L in range(n_layers):
        layer_off = len(exp_buf)
        if L < 2:
            gu_ty = d_ty = 19  # IQ1_S: 50 B per 256 elems -> 50 B/row!
            gu_bytes = d_ff * (D // 256) * 50
            d_bytes = D * (d_ff // 256) * 50
        else:
            gu_ty = d_ty = 8   # Q8_0
            gu_bytes = d_ff * (D // 32) * 34
            d_bytes = D * (d_ff // 32) * 34
        blob_bytes = 2 * gu_bytes + d_bytes
        stride_bytes = ((blob_bytes + 4095) // 4096) * 4096
        for _e in range(n_expert):
            if L < 2:
                blob = (_rand_iq1_s_bytes(rng, d_ff, D) + _rand_iq1_s_bytes(rng, d_ff, D) +
                        _rand_iq1_s_bytes(rng, D, d_ff))
            else:
                blob = (_quant_q8_0(_rand_f32(rng, d_ff * D, 0.05)) +
                        _quant_q8_0(_rand_f32(rng, d_ff * D, 0.05)) +
                        _quant_q8_0(_rand_f32(rng, D * d_ff, 0.05)))
            assert len(blob) == blob_bytes
            exp_buf.extend(blob)
            exp_buf.extend(b"\x00" * (stride_bytes - blob_bytes))
        nex_lines.append(f"{L} {gu_ty} {d_ty} {layer_off} {blob_bytes} {stride_bytes}")

    (pack_dir / "experts.bin").write_bytes(exp_buf)
    mirror_path.write_bytes(exp_buf)
    header = f"# native experts v6 n_expert {n_expert} total {len(exp_buf)}\n"
    (pack_dir / "native_experts.txt").write_text(header + "\n".join(nex_lines) + "\n", encoding="utf-8")

    mc = {
        "deepseek41.embedding_length": D,
        "deepseek41.hyper_connection.count": HC,
        "deepseek41.attention.head_count": n_head,
        "deepseek41.attention.key_length": d_kv,
        "deepseek41.attention.q_lora_rank": q_lora,
        "deepseek41.attention.output_group_count": out_groups,
        "deepseek41.attention.output_lora_rank": out_rank,
        "deepseek41.attention.sliding_window": 4,
        "deepseek41.rope.dimension_count": 64,
        "deepseek41.attention.indexer.head_count": idx_h,
        "deepseek41.attention.indexer.key_length": idx_k,
        "deepseek41.attention.indexer.top_k": 4,
        "deepseek41.attention.indexer.candidate_source_layer": 4,
        "deepseek41.attention.indexer.candidate_top_k_blocks": 3,
        "deepseek41.attention.indexer.candidate_block_size": 2,
        "deepseek41.expert_used_count": k_used,
        "deepseek41.expert_feed_forward_length": d_ff,
        "deepseek41.rope.freq_base": 10000.0,
        "deepseek41.attention.compress_rope_freq_base": 160000.0,
        "deepseek41.rope.scaling.factor": 16.0,
        "deepseek41.rope.scaling.original_context_length": 64.0,
        "deepseek41.rope.scaling.yarn_beta_fast": 32.0,
        "deepseek41.rope.scaling.yarn_beta_slow": 1.0,
        "deepseek41.attention.layer_norm_rms_epsilon": 1e-20,
        "deepseek41.hyper_connection.epsilon": 1e-6,
        "deepseek41.hyper_connection.sinkhorn_iterations": 20,
        "deepseek41.expert_weights_scale": 1.5,
        "deepseek41.attention.compress_ratios": compress_ratios,
        "deepseek41.attention.kv_source_layers": [2, 4],
        "deepseek41.attention.indexer.source_layers": [2, 4, 5],
        "deepseek41.ple.layers": [],
    }
    (pack_dir / "model_config.json").write_text(json.dumps(mc, indent=2), encoding="utf-8")
    # T=75 > 64 ensures multi-micro-chunk SWA-ring commit (t0=0, 64) is exercised in local E2E tests!
    return [((i * 19 + 7) % vocab) for i in range(75)]


def test_ds4_sycl_e2e_parity_mode1_mode2_and_prefill_vs_decode():
    oracle_bin = _find_bin("architec-ds4-oracle")
    sycl_bin = _find_bin("architec-ds4")
    if oracle_bin is None or sycl_bin is None:
        pytest.skip("architec-ds4-oracle / architec-ds4 binary not built")

    env = _run_env()
    with tempfile.TemporaryDirectory(prefix="ds4_sycl_e2e_") as td:
        td_p = pathlib.Path(td)
        pack_dir = td_p / "pack"
        pack_dir.mkdir()
        mirror = td_p / "mirror_experts.bin"
        tokens = _build_synthetic_pack(pack_dir, mirror)

        tok_file = td_p / "tokens.txt"
        tok_file.write_text(" ".join(str(t) for t in tokens) + "\n", encoding="utf-8")
        gold_file = td_p / "synth.ds4gold"

        # 1. Run CPU Streaming Oracle -> .ds4gold
        r0 = subprocess.run(
            [str(oracle_bin), "--pack-dir", str(pack_dir), "--mirror-experts", str(mirror),
             "--tokens-file", str(tok_file), "--out-gold", str(gold_file), "--probe-id", "Synth17", "--threads", "4"],
            capture_output=True, text=True, env=env, timeout=120,
        )
        assert r0.returncode == 0, f"oracle failed:\n{r0.stdout}\n{r0.stderr}"

        # 2. Run SYCL architec-ds4 Mode 1 (pinned, odd chunk=7 -> exercises 2:1 odd staging + L1/L2/L3 + XMX OFF/ON)
        m1_json = td_p / "m1.json"
        r1 = subprocess.run(
            [str(sycl_bin), "--pack-dir", str(pack_dir), "--mirror-experts", str(mirror),
             "--l1-slots", "32", "--l2-gb", "0.01", "--prefill-chunk", "7",
             "--parity-check", str(gold_file), "--parity-pin-discrete", "--out-json", str(m1_json)],
            capture_output=True, text=True, env=env, timeout=180,
        )
        assert r1.returncode == 0, f"sycl mode1 failed:\n{r1.stdout}\n{r1.stderr}"
        m1 = json.loads(m1_json.read_text(encoding="utf-8"))
        assert m1["mean_kl16"] <= 1e-4, f"Mode 1 mean_kl16 too high: {m1}"
        assert m1["top1_match_rate"] >= 0.999, f"Mode 1 top1 mismatch: {m1}"
        for tap in m1["taps"]:
            if tap["valid"]:
                assert tap["cos"] >= 0.99999, f"Mode 1 Tap-{tap['tap_id']} cos low: {tap}"
                assert tap["rel_l2"] <= 5e-4, f"Mode 1 Tap-{tap['tap_id']} rel_l2 high: {tap}"

        # 3a. Run SYCL architec-ds4 Mode 2 (free-running, chunk=75 > 64, FP32 GEMV -> strictly tests multi-micro-chunk SWA + Radix Top-K!)
        m2_fp32_json = td_p / "m2_fp32.json"
        r2a = subprocess.run(
            [str(sycl_bin), "--pack-dir", str(pack_dir), "--mirror-experts", str(mirror),
             "--l1-slots", "32", "--l2-gb", "0.01", "--prefill-chunk", "75", "--xmx-prefill", "0",
             "--parity-check", str(gold_file), "--out-json", str(m2_fp32_json)],
            capture_output=True, text=True, env=env, timeout=180,
        )
        assert r2a.returncode == 0, f"sycl mode2 fp32 failed:\n{r2a.stdout}\n{r2a.stderr}"
        m2a = json.loads(m2_fp32_json.read_text(encoding="utf-8"))
        assert m2a["mean_kl16"] <= 1e-4, f"Mode 2 FP32 mean_kl16 too high: {m2a}"
        assert m2a["top1_match_rate"] >= 0.999, f"Mode 2 FP32 top1 mismatch: {m2a}"
        assert m2a["top512_overlap_min"] >= 0.999, f"Mode 2 FP32 indexer overlap mismatch: {m2a}"
        for tap in m2a["taps"]:
            if tap["valid"]:
                assert tap["rel_l2"] <= 1e-4, f"Mode 2 FP32 Tap-{tap['tap_id']} rel_l2 high: {tap}"

        # 3b. Run SYCL architec-ds4 Mode 1 with XMX FP16 prefill ON (chunk=75 > 64 -> verifies XMX FP16 kernel path!)
        m1_xmx_json = td_p / "m1_xmx.json"
        r2b = subprocess.run(
            [str(sycl_bin), "--pack-dir", str(pack_dir), "--mirror-experts", str(mirror),
             "--l1-slots", "32", "--l2-gb", "0.01", "--prefill-chunk", "75", "--xmx-prefill", "1",
             "--parity-check", str(gold_file), "--parity-pin-discrete", "--out-json", str(m1_xmx_json)],
            capture_output=True, text=True, env=env, timeout=180,
        )
        assert r2b.returncode == 0, f"sycl mode1 xmx failed:\n{r2b.stdout}\n{r2b.stderr}"
        m1x = json.loads(m1_xmx_json.read_text(encoding="utf-8"))
        assert m1x["mean_kl16"] <= 5e-3, f"Mode 1 XMX mean_kl16 too high: {m1x}"
        assert abs(m1x["delta_nll"]) <= 0.02, f"Mode 1 XMX delta_nll too high: {m1x}"

        # 4. Prefill vs sequential 1-token Decode (exercises pcie_split IQ1_S + 2:1 odd staging + SWA ring!)
        pvd_json = td_p / "pvd.json"
        r3 = subprocess.run(
            [str(sycl_bin), "--pack-dir", str(pack_dir), "--mirror-experts", str(mirror),
             "--l1-slots", "32", "--l2-gb", "0.01", "--prefill-chunk", "7", "--pcie-split", "1",
             "--check-prefill-vs-decode", str(tok_file), "--tail-tokens", "6", "--out-json", str(pvd_json)],
            capture_output=True, text=True, env=env, timeout=180,
        )
        assert r3.returncode == 0, f"prefill-vs-decode failed:\n{r3.stdout}\n{r3.stderr}"
        pvd = json.loads(pvd_json.read_text(encoding="utf-8"))
        assert pvd["mean_kl16"] <= 5e-4, f"Prefill vs Decode mean_kl16 too high: {pvd}"
        assert pvd["top1_match_rate"] >= 0.999, f"Prefill vs Decode top1 mismatch: {pvd}"


def _build_synthetic_dspark_gguf(gguf_path: pathlib.Path) -> None:
    """Build a synthetic 3-layer MXFP4+BF16+F32 DSpark GGUF matching _build_synthetic_pack (D=256, vocab=128)."""
    import test_ds4_dspark_math as dm

    rng = random.Random(20261217)

    def rvec(n: int, scale: float = 0.08, bias: float = 0.0) -> list[float]:
        return [bias + rng.gauss(0.0, scale) for _ in range(n)]

    def rmat(rows: int, cols: int, scale: float = 0.08) -> list[list[float]]:
        return [rvec(cols, scale) for _ in range(rows)]

    def flat2(m: list[list[float]]) -> list[float]:
        return [v for r in m for v in r]

    n_layers = 3
    block_size = 5
    D = 256
    HC = 4
    n_head = 16
    d_kv = 512
    q_lora = 256
    o_groups = 8
    o_lora = 128
    g_in = (n_head // o_groups) * d_kv
    d_ff = 256
    n_expert = 8
    expert_used = 3
    markov_rank = 32
    vocab = 128
    mask_token_id = 127

    kvs = [
        ("general.architecture", 8, struct.pack("<Q", 6) + b"dflash"),
        ("dflash.backbone", 8, struct.pack("<Q", 10) + b"deepseek41"),
        ("dflash.block_count", 4, struct.pack("<I", n_layers)),
        ("dflash.block_size", 4, struct.pack("<I", block_size)),
        ("dflash.embedding_length", 4, struct.pack("<I", D)),
        ("dflash.hyper_connection.count", 4, struct.pack("<I", HC)),
        ("dflash.attention.head_count", 4, struct.pack("<I", n_head)),
        ("dflash.attention.key_length", 4, struct.pack("<I", d_kv)),
        ("dflash.attention.q_lora_rank", 4, struct.pack("<I", q_lora)),
        ("dflash.attention.output_group_count", 4, struct.pack("<I", o_groups)),
        ("dflash.attention.output_lora_rank", 4, struct.pack("<I", o_lora)),
        ("dflash.attention.sliding_window", 4, struct.pack("<I", 4)),
        ("dflash.rope.dimension_count", 4, struct.pack("<I", 64)),
        ("dflash.rope.freq_base", 6, struct.pack("<f", 10000.0)),
        ("dflash.expert_feed_forward_length", 4, struct.pack("<I", d_ff)),
        ("dflash.expert_count", 4, struct.pack("<I", n_expert)),
        ("dflash.expert_used_count", 4, struct.pack("<I", expert_used)),
        ("dflash.expert_weights_scale", 6, struct.pack("<f", 1.5)),
        ("tokenizer.ggml.mask_token_id", 4, struct.pack("<I", mask_token_id)),
        ("dflash.sample_from_anchor", 7, struct.pack("<B", 1)),
        ("dflash.markov_head", 7, struct.pack("<B", 1)),
        ("dflash.markov_rank", 4, struct.pack("<I", markov_rank)),
        ("dflash.has_confidence_head", 7, struct.pack("<B", 1)),
        ("dflash.target_layers", 9, struct.pack("<IQ3I", 4, 3, 3, 4, 5)),
    ]

    mw1_raw, _ = dm.to_bf16_rows(rmat(vocab, markov_rank, 0.2))
    mw2_raw, _ = dm.to_bf16_rows(rmat(vocab, markov_rank, 0.2))
    tensors = [
        ("fc.weight", [3 * D, D], 0, _pack_f32(flat2(rmat(D, 3 * D, 0.05)))),
        ("enc.output_norm.weight", [D], 0, _pack_f32([1.0] * D)),
        ("output_norm.weight", [D], 0, _pack_f32([1.0] * D)),
        ("markov_w1.weight", [markov_rank, vocab], 30, mw1_raw),
        ("markov_w2.weight", [markov_rank, vocab], 30, mw2_raw),
        ("conf_proj.weight", [D + markov_rank, 1], 0, _pack_f32(rvec(D + markov_rank, 0.05))),
    ]

    for il in range(n_layers):
        p = f"blk.{il}."
        g_raw = bytearray()
        u_raw = bytearray()
        d_raw = bytearray()
        for _ in range(n_expert):
            gr, _ = dm.quantize_mxfp4_rows(rmat(d_ff, D, 0.06))
            ur, _ = dm.quantize_mxfp4_rows(rmat(d_ff, D, 0.06))
            dr, _ = dm.quantize_mxfp4_rows(rmat(D, d_ff, 0.06))
            g_raw += gr
            u_raw += ur
            d_raw += dr
        tensors.extend([
            (p + "attn_norm.weight", [D], 0, _pack_f32([1.0] * D)),
            (p + "attn_sinks.weight", [n_head], 0, _pack_f32([0.0] * n_head)),
            (p + "attn_q_a.weight", [D, q_lora], 0, _pack_f32(flat2(rmat(q_lora, D, 0.06)))),
            (p + "attn_q_a_norm.weight", [q_lora], 0, _pack_f32([1.0] * q_lora)),
            (p + "attn_q_b.weight", [q_lora, n_head * d_kv], 0, _pack_f32(flat2(rmat(n_head * d_kv, q_lora, 0.04)))),
            (p + "attn_kv.weight", [D, d_kv], 0, _pack_f32(flat2(rmat(d_kv, D, 0.06)))),
            (p + "attn_kv_a_norm.weight", [d_kv], 0, _pack_f32([1.0] * d_kv)),
            (p + "attn_output_a.weight", [g_in, o_groups * o_lora], 0, _pack_f32(flat2(rmat(o_groups * o_lora, g_in, 0.03)))),
            (p + "attn_output_b.weight", [o_groups * o_lora, D], 0, _pack_f32(flat2(rmat(D, o_groups * o_lora, 0.03)))),
            (p + "hc_attn_fn.weight", [HC * D, 24], 0, _pack_f32(flat2(rmat(24, HC * D, 0.02)))),
            (p + "hc_attn_base.weight", [24], 0, _pack_f32([0.0] * 24)),
            (p + "hc_attn_scale.weight", [3], 0, _pack_f32([0.2, 0.2, 0.2])),
            (p + "hc_ffn_fn.weight", [HC * D, 24], 0, _pack_f32(flat2(rmat(24, HC * D, 0.02)))),
            (p + "hc_ffn_base.weight", [24], 0, _pack_f32([0.0] * 24)),
            (p + "hc_ffn_scale.weight", [3], 0, _pack_f32([0.2, 0.2, 0.2])),
            (p + "ffn_norm.weight", [D], 0, _pack_f32([1.0] * D)),
            (p + "ffn_gate_inp.weight", [D, n_expert], 0, _pack_f32(flat2(rmat(n_expert, D, 0.08)))),
            (p + "exp_probs_b.bias", [n_expert], 0, _pack_f32([0.0] * n_expert)),
            (p + "ffn_gate_shexp.weight", [D, d_ff], 0, _pack_f32(flat2(rmat(d_ff, D, 0.05)))),
            (p + "ffn_up_shexp.weight", [D, d_ff], 0, _pack_f32(flat2(rmat(d_ff, D, 0.05)))),
            (p + "ffn_down_shexp.weight", [d_ff, D], 0, _pack_f32(flat2(rmat(D, d_ff, 0.05)))),
            (p + "ffn_gate_exps.weight", [D, d_ff, n_expert], 39, bytes(g_raw)),
            (p + "ffn_up_exps.weight", [D, d_ff, n_expert], 39, bytes(u_raw)),
            (p + "ffn_down_exps.weight", [d_ff, D, n_expert], 39, bytes(d_raw)),
        ])

    dm.write_gguf_v3(gguf_path, kvs, tensors)


def test_ds4_ds3_dspark_lossless_strp_and_ced_prune():
    """Phase DS-3 E2E: STRP v1 calibration round-trip, DSpark OFF vs ON 100% lossless greedy match
    across odd & even prompt lengths (exercising ratio==2 odd-token rollback!), and CED L21..39 tail pruning."""
    sycl_bin = _find_bin("architec-ds4")
    if sycl_bin is None:
        pytest.skip("architec-ds4 binary not built")

    env = _run_env()
    with tempfile.TemporaryDirectory(prefix="ds4_ds3_e2e_") as td:
        td_p = pathlib.Path(td)
        pack_dir = td_p / "pack"
        pack_dir.mkdir()
        mirror = td_p / "mirror_experts.bin"
        tokens = _build_synthetic_pack(pack_dir, mirror)
        dspark_gguf = td_p / "dspark_synth.gguf"
        _build_synthetic_dspark_gguf(dspark_gguf)

        tok_odd = td_p / "tok_odd17.txt"
        tok_even = td_p / "tok_even18.txt"
        tok_full = td_p / "tok_full75.txt"
        tok_short = td_p / "tok_short4.txt"
        tok_odd.write_text(" ".join(str(t) for t in tokens[:17]) + "\n", encoding="utf-8")
        tok_even.write_text(" ".join(str(t) for t in tokens[:18]) + "\n", encoding="utf-8")
        tok_full.write_text(" ".join(str(t) for t in tokens) + "\n", encoding="utf-8")
        tok_short.write_text(" ".join(str(t) for t in tokens[:4]) + "\n", encoding="utf-8")

        # 1. STRP v1 calibration & save round-trip
        learned_strp = td_p / "expert-profile-learned.bin"
        r_tr = subprocess.run(
            [str(sycl_bin), "--pack-dir", str(pack_dir), "--mirror-experts", str(mirror),
             "--l1-slots", "20", "--l2-gb", "0.01", "--prefill-chunk", "16",
             "--train-profile", f"{tok_odd},{tok_even}", "--decode-steps", "4",
             "--expert-profile-save", str(learned_strp)],
            capture_output=True, text=True, env=env, timeout=180,
        )
        assert r_tr.returncode == 0, f"train-profile failed:\n{r_tr.stdout}\n{r_tr.stderr}"
        assert learned_strp.is_file() and learned_strp.read_bytes()[:4] == b"STRP"

        # 2a. Odd start length (T=17 -> has_staged=true at prompt end!) with draft_max=4 (W<=5) + learned STRP
        ver_odd = td_p / "ver_odd.json"
        r_odd = subprocess.run(
            [str(sycl_bin), "--pack-dir", str(pack_dir), "--mirror-experts", str(mirror),
             "--expert-profile", str(learned_strp), "--dspark-gguf", str(dspark_gguf),
             "--dspark-draft-max", "4", "--l1-slots", "20", "--l2-gb", "0.01", "--prefill-chunk", "16",
             "--pcie-split", "1", "--verify-dspark-lossless", str(tok_odd), "--decode-steps", "20",
             "--out-json", str(ver_odd)],
            capture_output=True, text=True, env=env, timeout=180,
        )
        assert r_odd.returncode == 0, f"odd lossless verify failed:\n{r_odd.stdout}\n{r_odd.stderr}"
        jo = json.loads(ver_odd.read_text(encoding="utf-8"))
        assert jo["exact_match"] is True and jo["first_mismatch"] == -1, f"odd mismatch: {jo}"
        assert len(jo["off"]["generated_tokens"]) == 20 and jo["off"]["generated_tokens"] == jo["on"]["generated_tokens"]
        assert jo["on"]["dspark_drafted"] > 0

        # 2b. Even start length (T=18 -> has_staged=false at prompt end!) with draft_max=5 (W<=6)
        ver_even = td_p / "ver_even.json"
        r_even = subprocess.run(
            [str(sycl_bin), "--pack-dir", str(pack_dir), "--mirror-experts", str(mirror),
             "--expert-profile", str(learned_strp), "--dspark-gguf", str(dspark_gguf),
             "--dspark-draft-max", "5", "--l1-slots", "20", "--l2-gb", "0.01", "--prefill-chunk", "16",
             "--pcie-split", "1", "--verify-dspark-lossless", str(tok_even), "--decode-steps", "20",
             "--out-json", str(ver_even)],
            capture_output=True, text=True, env=env, timeout=180,
        )
        assert r_even.returncode == 0, f"even lossless verify failed:\n{r_even.stdout}\n{r_even.stderr}"
        je = json.loads(ver_even.read_text(encoding="utf-8"))
        assert je["exact_match"] is True and je["first_mismatch"] == -1, f"even mismatch: {je}"
        assert len(je["off"]["generated_tokens"]) == 20 and je["off"]["generated_tokens"] == je["on"]["generated_tokens"]

        # 3. CED L21..39 tail pruning: short prompt (T=4 <= swa=4) exact match + long prompt (T=75) pruned prefill
        pf_short_on = td_p / "pf_s_on.json"
        pf_short_off = td_p / "pf_s_off.json"
        pf_long = td_p / "pf_long.json"
        for tok_p, extra, out_p in [
            (tok_short, ["--ced-prune", "1"], pf_short_on),
            (tok_short, ["--no-ced-prune"], pf_short_off),
            (tok_full, ["--ced-prune", "1"], pf_long),
        ]:
            rp = subprocess.run(
                [str(sycl_bin), "--pack-dir", str(pack_dir), "--mirror-experts", str(mirror),
                 "--expert-profile", str(learned_strp), "--l1-slots", "20", "--l2-gb", "0.01",
                 "--prefill-chunk", "16", "--bench-prefill", str(tok_p), "--out-json", str(out_p)] + extra,
                capture_output=True, text=True, env=env, timeout=180,
            )
            assert rp.returncode == 0, f"bench-prefill failed:\n{rp.stdout}\n{rp.stderr}"
        js_on = json.loads(pf_short_on.read_text(encoding="utf-8"))
        js_off = json.loads(pf_short_off.read_text(encoding="utf-8"))
        jl = json.loads(pf_long.read_text(encoding="utf-8"))
        assert js_on["first_tok"] == js_off["first_tok"]
        assert jl["ced_prune"] is True and jl["prefill_tok_s"] > 0.0
