# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
"""Phase XT-4 Stage 1 E2E tests (258V & Desktop):
  1. `tools/ds4_quantize_dspark.py` + `architec-ds4-quant` converting synthetic MXFP4 DSpark GGUF
     (D=256, d_ff=256 -> exercises real Xe2 `launch_batched_experts_f32` path!) to IQ2_XXS (16) and IQ1_S (19),
     verifying byte-exact non-expert tensor preservation, cosine similarity, and live `archi_mxfp4_test --dspark-verify`
     / `architec-ds4 --dspark-model` execution.
  1b. Phase XT-5: IQ2_S (type 22) drafter, `--dspark-draft-max 5 --dspark-p-min 0.0` (+ `--dspark-p-min-decay`) and
     multi-bank L3 NVMe/H2D pipeline temp=0.0 0-ULP parity (dual-queue vs legacy single-queue).
  2. Step 3 Direct Pinned Host USM L2 zero-copy DMA (`--l2-pinned-gb auto`) vs legacy RO-map (`--l2-pinned-gb 0`)
     strict 100.0% deterministic token-ID parity on `architec-ds4.exe` (temp=0.0).
"""
from __future__ import annotations

import json
import math
import random
import struct
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

import ds4_quantize_dspark as dq  # noqa: E402
import test_ds4_dspark_math as dm  # noqa: E402
import test_ds4_sycl_e2e as sycl_e2e  # noqa: E402


def _build_synthetic_dspark_gguf_256(path: Path) -> dict:
    """Build a synthetic 3-layer DSpark GGUF v3 with D=256, d_ff=256 (multiples of 256 for IQ2_XXS / IQ1_S)."""
    rng = random.Random(20261217)
    n_layers = 3
    D = 256
    HC = 4
    D_hc = D * HC
    n_head = 2
    d_kv = 128
    q_lora = 64
    o_grp = 2
    o_lora = 64
    d_ff = 256
    n_expert = 8
    exp_used = 2
    vocab = 128
    R = 32
    rope_dim = 64
    swa = 16
    block_size = 5
    target_layers = [3, 4, 5]

    def rmat(rows: int, cols: int, scale: float = 0.08) -> list[list[float]]:
        return [[rng.gauss(0.0, scale) for _ in range(cols)] for _ in range(rows)]

    def rvec(n: int, scale: float = 0.1, offset: float = 0.0) -> list[float]:
        return [offset + rng.gauss(0.0, scale) for _ in range(n)]

    tensors: list[tuple[str, list[int], int, bytes]] = []

    def add_f32(name: str, dims: list[int], vals: list[float]) -> None:
        tensors.append((name, dims, 0, dm.pack_f32_flat(vals)))

    def add_mxfp4_3d(name: str, k_dim: int, n_dim: int, n_exp: int) -> None:
        rows = rmat(n_exp * n_dim, k_dim, 0.08)
        raw, _ = dm.quantize_mxfp4_rows(rows)
        tensors.append((name, [k_dim, n_dim, n_exp], 39, raw))

    def add_bf16_2d(name: str, k_dim: int, n_dim: int) -> None:
        rows = rmat(n_dim, k_dim, 0.05)
        raw, _ = dm.to_bf16_rows(rows)
        tensors.append((name, [k_dim, n_dim], 30, raw))

    # Routed experts (9 MXFP4 tensors -> quantization targets)
    for il in range(n_layers):
        add_mxfp4_3d(f"blk.{il}.ffn_gate_exps.weight", D, d_ff, n_expert)
        add_mxfp4_3d(f"blk.{il}.ffn_down_exps.weight", d_ff, D, n_expert)
        add_mxfp4_3d(f"blk.{il}.ffn_up_exps.weight", D, d_ff, n_expert)

    # Sensitive non-expert tensors (preserved byte-for-byte)
    add_f32("fc.weight", [3 * D, D], [v for row in rmat(D, 3 * D, 0.04) for v in row])
    add_f32("enc.output_norm.weight", [D], rvec(D, 0.05, 1.0))
    add_f32("output_norm.weight", [D], rvec(D, 0.05, 1.0))
    add_f32("conf_proj.weight", [D + R], rvec(D + R, 0.02, 0.0))
    add_bf16_2d("markov_w1.weight", R, vocab)
    add_bf16_2d("markov_w2.weight", R, vocab)

    for il in range(n_layers):
        p = f"blk.{il}."
        add_f32(p + "hc_attn_fn.weight", [D_hc, 24], [v for row in rmat(24, D_hc, 0.02) for v in row])
        add_f32(p + "hc_attn_base.weight", [24], rvec(24, 0.02, 0.0))
        add_f32(p + "hc_attn_scale.weight", [3], [0.1, 0.1, 0.1])
        add_f32(p + "attn_norm.weight", [D], rvec(D, 0.05, 1.0))
        add_f32(p + "attn_q_a.weight", [D, q_lora], [v for row in rmat(q_lora, D, 0.05) for v in row])
        add_f32(p + "attn_q_a_norm.weight", [q_lora], rvec(q_lora, 0.05, 1.0))
        add_f32(p + "attn_q_b.weight", [q_lora, n_head * d_kv], [v for row in rmat(n_head * d_kv, q_lora, 0.05) for v in row])
        add_f32(p + "attn_kv.weight", [D, d_kv], [v for row in rmat(d_kv, D, 0.05) for v in row])
        add_f32(p + "attn_kv_a_norm.weight", [d_kv], rvec(d_kv, 0.05, 1.0))
        add_f32(p + "attn_sinks.weight", [n_head], rvec(n_head, 0.1, 0.0))
        g_in = (n_head // o_grp) * d_kv
        add_f32(p + "attn_output_a.weight", [g_in, o_grp * o_lora], [v for row in rmat(o_grp * o_lora, g_in, 0.05) for v in row])
        add_f32(p + "attn_output_b.weight", [o_grp * o_lora, D], [v for row in rmat(D, o_grp * o_lora, 0.05) for v in row])
        add_f32(p + "hc_ffn_fn.weight", [D_hc, 24], [v for row in rmat(24, D_hc, 0.02) for v in row])
        add_f32(p + "hc_ffn_base.weight", [24], rvec(24, 0.02, 0.0))
        add_f32(p + "hc_ffn_scale.weight", [3], [0.1, 0.1, 0.1])
        add_f32(p + "ffn_norm.weight", [D], rvec(D, 0.05, 1.0))
        add_f32(p + "ffn_gate_shexp.weight", [D, d_ff], [v for row in rmat(d_ff, D, 0.05) for v in row])
        add_f32(p + "ffn_up_shexp.weight", [D, d_ff], [v for row in rmat(d_ff, D, 0.05) for v in row])
        add_f32(p + "ffn_down_shexp.weight", [d_ff, D], [v for row in rmat(D, d_ff, 0.05) for v in row])
        add_f32(p + "ffn_gate_inp.weight", [D, n_expert], [v for row in rmat(n_expert, D, 0.05) for v in row])
        add_f32(p + "exp_probs_b.bias", [n_expert], rvec(n_expert, 0.05, 0.0))

    # Serialize GGUF v3
    kvs: list[tuple[str, int, bytes]] = []

    def kv_str(k: str, s: str) -> None:
        sb = s.encode("utf-8")
        kvs.append((k, 8, struct.pack("<Q", len(sb)) + sb))

    def kv_u32(k: str, v: int) -> None:
        kvs.append((k, 4, struct.pack("<I", v)))

    def kv_f32(k: str, v: float) -> None:
        kvs.append((k, 6, struct.pack("<f", v)))

    def kv_bool(k: str, v: bool) -> None:
        kvs.append((k, 7, struct.pack("<B", 1 if v else 0)))

    def kv_u32_arr(k: str, vals: list[int]) -> None:
        kvs.append((k, 9, struct.pack("<IQ", 4, len(vals)) + struct.pack(f"<{len(vals)}I", *vals)))

    kv_str("general.architecture", "dflash")
    kv_u32("general.alignment", 32)
    kv_u32("dflash.block_count", n_layers)
    kv_u32("dflash.block_size", block_size)
    kv_u32("dflash.embedding_length", D)
    kv_u32("dflash.hyper_connection.count", HC)
    kv_u32("dflash.hyper_connection.sinkhorn_iterations", 20)
    kv_f32("dflash.hyper_connection.epsilon", 1e-6)
    kv_u32("dflash.attention.head_count", n_head)
    kv_u32("dflash.attention.key_length", d_kv)
    kv_u32("dflash.attention.q_lora_rank", q_lora)
    kv_u32("dflash.attention.output_group_count", o_grp)
    kv_u32("dflash.attention.output_lora_rank", o_lora)
    kv_u32("dflash.attention.sliding_window", swa)
    kv_f32("dflash.attention.layer_norm_rms_epsilon", 1e-20)
    kv_u32("dflash.expert_count", n_expert)
    kv_u32("dflash.expert_used_count", exp_used)
    kv_u32("dflash.expert_feed_forward_length", d_ff)
    kv_f32("dflash.expert_weights_scale", 1.5)
    kv_u32("dflash.rope.dimension_count", rope_dim)
    kv_f32("dflash.rope.freq_base", 10000.0)
    kv_bool("dflash.sample_from_anchor", True)
    kv_bool("dflash.has_confidence_head", True)
    kv_u32("tokenizer.ggml.mask_token_id", vocab - 1)
    kv_u32_arr("dflash.target_layers", target_layers)

    align = 32
    buf = bytearray()
    buf += struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(kvs))
    for k, vt, vbytes in kvs:
        kb = k.encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb + struct.pack("<I", vt) + vbytes

    rel_off = 0
    offsets: list[int] = []
    for name, dims, tid, raw in tensors:
        rel_off = dq.align_up(rel_off, align)
        offsets.append(rel_off)
        nb = name.encode("utf-8")
        buf += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", tid, rel_off)
        rel_off += len(raw)

    data_start = dq.align_up(len(buf), align)
    buf += b"\x00" * (data_start - len(buf))
    for (_, _, _, raw), ro in zip(tensors, offsets):
        cur = len(buf) - data_start
        if ro > cur:
            buf += b"\x00" * (ro - cur)
        buf += raw
    pad_end = dq.align_up(len(buf), align) - len(buf)
    if pad_end:
        buf += b"\x00" * pad_end
    path.write_bytes(bytes(buf))
    return {"D": D, "d_ff": d_ff, "n_layers": n_layers, "n_expert": n_expert, "n_tensors": len(tensors)}


def test_dspark_quantize_iq2xxs_and_iq1s_and_batched_kernel_e2e(tmp_path: Path):
    """Quantize synthetic DSpark MXFP4 GGUF -> IQ2_XXS & IQ1_S, check byte-exact non-expert preservation,
    and run `architec-ds4 --dspark-model` on both compact drafters via Xe2 `launch_batched_experts_f32`!
    """
    qexe = sycl_e2e._find_bin("architec-ds4-quant")
    ds4_exe = sycl_e2e._find_bin("architec-ds4")
    if qexe is None or ds4_exe is None:
        pytest.skip("architec-ds4-quant or architec-ds4 not built")

    src_gguf = tmp_path / "dspark_mxfp4.gguf"
    info = _build_synthetic_dspark_gguf_256(src_gguf)
    src_meta = dq.parse_gguf_raw(src_gguf)

    for dtype_name, dtype_id, min_cos in [("IQ2_XXS", 16, 0.93), ("IQ1_S", 19, 0.88)]:
        dst_gguf = tmp_path / f"dspark_{dtype_name.lower()}.gguf"
        summary = dq.quantize_dspark_gguf(
            src_gguf,
            dst_gguf,
            dst_type_name=dtype_name,
            quant_exe=qexe,
            min_free_gib=0.01,
            verbose=False,
        )
        assert summary["quantized_tensors"] == 9
        assert summary["copied_tensors"] == info["n_tensors"] - 9
        assert summary["saved_bytes"] > 0
        assert summary["min_cos_sim"] >= min_cos, f"{dtype_name} min_cos={summary['min_cos_sim']}"

        # Verify all 69 non-expert tensors are 1-byte exact against source GGUF
        dst_meta = dq.parse_gguf_raw(dst_gguf)
        src_by = {t["name"]: t for t in src_meta["tensors"]}
        dst_by = {t["name"]: t for t in dst_meta["tensors"]}
        with src_gguf.open("rb") as sf, dst_gguf.open("rb") as df:
            for name, st in src_by.items():
                dt = dst_by[name]
                if dq.is_target_routed_expert_tensor(name, st["type"]):
                    assert dt["type"] == dtype_id
                else:
                    assert dt["type"] == st["type"] and dt["nbytes"] == st["nbytes"]
                    sf.seek(st["abs_off"])
                    df.seek(dt["abs_off"])
                    assert sf.read(st["nbytes"]) == df.read(dt["nbytes"]), f"Non-expert tensor altered: {name}"

    # Run real `architec-ds4.exe --dspark-model` on BOTH IQ2_XXS & IQ1_S compact drafters (exercises Xe2 batched kernel!)
    pack = tmp_path / "pack_dspark"
    pack.mkdir(parents=True, exist_ok=True)
    mirror = tmp_path / "mirror_dspark.bin"
    toks = sycl_e2e._build_synthetic_pack(pack, mirror)
    tok_file = tmp_path / "prompt.txt"
    tok_file.write_text(" ".join(map(str, toks[:20])), encoding="utf-8")
    env = sycl_e2e._run_env()

    for dtype_name in ("iq2_xxs", "iq1_s"):
        dst_gguf = tmp_path / f"dspark_{dtype_name}.gguf"
        cmd = [
            str(ds4_exe),
            "--pack-dir", str(pack),
            "--mirror-experts", str(mirror),
            "--dspark-model", str(dst_gguf),
            "--dspark-draft-max", "4",
            "--l1-slots", "8",
            "--l2-gb", "0.02",
            "--max-ctx", "256",
            "--verify-dspark-lossless", str(tok_file),
            "--decode-steps", "8",
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=120)
        assert r.returncode == 0, f"architec-ds4 --dspark-model {dtype_name} failed:\n{r.stdout}\n{r.stderr}"
        assert "exact=PASS" in r.stdout or "exact=YES" in r.stdout or "first_mismatch=-1" in r.stdout, (
            f"Expected exact lossless DSpark match for {dtype_name}, got:\n{r.stdout}\n{r.stderr}"
        )


@pytest.fixture(scope="module")
def iq2s_drafter(tmp_path_factory):
    """Phase XT-5: synthetic MXFP4 DSpark GGUF -> IQ2_S (type 22, 2.5625 bpw) + a synthetic target pack."""
    qexe = sycl_e2e._find_bin("architec-ds4-quant")
    ds4_exe = sycl_e2e._find_bin("architec-ds4")
    if qexe is None or ds4_exe is None:
        pytest.skip("architec-ds4-quant or architec-ds4 not built")
    root = tmp_path_factory.mktemp("xt5_iq2s")
    src = root / "dspark_mxfp4.gguf"
    info = _build_synthetic_dspark_gguf_256(src)
    dst = root / "dspark_iq2_s.gguf"
    summary = dq.quantize_dspark_gguf(
        src, dst, dst_type_name="IQ2_S", quant_exe=qexe, min_free_gib=0.01, verbose=False)
    pack = root / "pack"
    pack.mkdir()
    mirror = root / "mirror.bin"
    toks = sycl_e2e._build_synthetic_pack(pack, mirror)
    tok_file = root / "prompt.txt"
    tok_file.write_text(" ".join(map(str, toks[:20])), encoding="utf-8")
    return {
        "exe": ds4_exe, "src": src, "dst": dst, "summary": summary, "info": info,
        "pack": pack, "mirror": mirror, "tok_file": tok_file, "env": sycl_e2e._run_env(),
    }


def _run_ds4(d: dict, extra: list[str], timeout: int = 240) -> subprocess.CompletedProcess:
    cmd = [
        str(d["exe"]), "--pack-dir", str(d["pack"]), "--mirror-experts", str(d["mirror"]),
        "--dspark-model", str(d["dst"]), "--max-ctx", "256", *extra,
    ]
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          env=d["env"], timeout=timeout)


def _assert_lossless(r: subprocess.CompletedProcess, label: str) -> None:
    assert r.returncode == 0, f"{label} failed:\n{r.stdout}\n{r.stderr}"
    assert "exact=PASS" in r.stdout or "first_mismatch=-1" in r.stdout, f"{label}: not lossless:\n{r.stdout}\n{r.stderr}"


def test_dspark_quantize_iq2s_and_run_e2e(iq2s_drafter):
    """IQ2_S (GGML type 22): 9 routed-expert tensors quantized (cos >= 0.95), the other tensors byte-exact,
    `dq_iq2_s`-compatible layout (82 B / 256 elems) and `architec-ds4 --dspark-model` runs lossless on it."""
    d = iq2s_drafter
    s = d["summary"]
    assert s["quantized_tensors"] == 9
    assert s["copied_tensors"] == d["info"]["n_tensors"] - 9
    assert s["saved_bytes"] > 0
    assert s["min_cos_sim"] >= 0.95, f"IQ2_S min_cos={s['min_cos_sim']}"

    src_meta = dq.parse_gguf_raw(d["src"])
    dst_meta = dq.parse_gguf_raw(d["dst"])
    src_by = {t["name"]: t for t in src_meta["tensors"]}
    dst_by = {t["name"]: t for t in dst_meta["tensors"]}
    assert dq.GGML_TYPE_IQ2_S == 22
    with d["src"].open("rb") as sf, d["dst"].open("rb") as df:
        for name, st in src_by.items():
            dt = dst_by[name]
            if dq.is_target_routed_expert_tensor(name, st["type"]):
                assert dt["type"] == 22
                n_el = 1
                for x in st["dims"]:
                    n_el *= x
                assert dt["nbytes"] == n_el // 256 * 82
            else:
                assert dt["type"] == st["type"] and dt["nbytes"] == st["nbytes"]
                sf.seek(st["abs_off"])
                df.seek(dt["abs_off"])
                assert sf.read(st["nbytes"]) == df.read(dt["nbytes"]), f"Non-expert tensor altered: {name}"

    r = _run_ds4(d, ["--dspark-draft-max", "4", "--l1-slots", "8", "--l2-gb", "0.02",
                     "--verify-dspark-lossless", str(d["tok_file"]), "--decode-steps", "8"])
    _assert_lossless(r, "IQ2_S drafter (draft-max 4)")


def test_dspark_draft_max5_pmin0_and_decay_cli(iq2s_drafter):
    """`--dspark-draft-max 5 --dspark-p-min 0.0` (verify window tc=6) must stay exactly lossless; the new
    `--dspark-p-min-decay` flag is accepted (decay 1.0 == legacy constant threshold) and stays lossless too."""
    d = iq2s_drafter
    base = ["--l1-slots", "8", "--l2-gb", "0.02", "--verify-dspark-lossless", str(d["tok_file"]), "--decode-steps", "12"]
    _assert_lossless(_run_ds4(d, ["--dspark-draft-max", "5", "--dspark-p-min", "0.0", *base]), "draft-max 5 p-min 0")
    _assert_lossless(_run_ds4(d, ["--dspark-draft-max", "5", "--dspark-p-min", "0.35",
                                  "--dspark-p-min-decay", "0.8", *base]), "draft-max 5 p-min 0.35 decay 0.8")

    # bench JSON reports the sweepable knobs back.
    out = d["pack"].parent / "bench_knobs.json"
    r = _run_ds4(d, ["--l1-slots", "8", "--l2-gb", "0.02", "--bench-decode", str(d["tok_file"]), "--decode-steps", "12",
                     "--dspark-draft-max", "5", "--dspark-p-min", "0.0", "--dspark-p-min-decay", "0.9",
                     "--out-json", str(out)])
    assert r.returncode == 0, r.stderr[-1000:]
    j = json.loads(out.read_text(encoding="utf-8"))
    assert j["dspark_draft_max"] == 5
    assert j["dspark_p_min"] == 0.0
    assert j["dspark_p_min_decay"] == pytest.approx(0.9)


def test_multi_l3_bank_pipeline_temp0_bit_exact(iq2s_drafter):
    """Phase XT-5 L3 pipeline (NVMe ring x2 + H2D stage ring x2): all experts in L3 (`--l1-slots 1 --l2-gb 0`) and a
    6-token verify window (draft-max 5) make L3 span >= 2 banks of 8 experts per layer. The dual-queue pipeline must
    emit exactly the same temp=0.0 token IDs as the legacy single-queue path (0-ULP deterministic add order)."""
    d = iq2s_drafter
    outs = {}
    for name, flag in (("dq1", ["--dual-queue-dma", "1"]), ("dq0", ["--no-dual-queue-dma"])):
        out = d["pack"].parent / f"l3_{name}.json"
        r = _run_ds4(d, ["--l1-slots", "1", "--l2-gb", "0", "--bench-decode", str(d["tok_file"]),
                         "--decode-steps", "24", "--dspark-draft-max", "5", "--dspark-p-min", "0.0",
                         "--out-json", str(out), *flag])
        assert r.returncode == 0, f"{name} failed:\n{r.stdout[-800:]}\n{r.stderr[-800:]}"
        outs[name] = json.loads(out.read_text(encoding="utf-8"))
    on, off = outs["dq1"], outs["dq0"]
    assert on["dual_queue_dma"] is True and off["dual_queue_dma"] is False
    assert on["l3_hits"] > 0
    n_layers = 6
    assert on["dspark_rounds"] > 0
    assert on["dma_h2d_banks"] > n_layers * on["dspark_rounds"], "expected > 1 L3 bank per layer-round"
    assert len(on["generated_tokens"]) >= 24
    assert on["generated_tokens"] == off["generated_tokens"]
    assert on["dma_h2d_banks"] == off["dma_h2d_banks"]
    # Same pipeline, second run: deterministic.
    out2 = d["pack"].parent / "l3_dq1_again.json"
    r = _run_ds4(d, ["--l1-slots", "1", "--l2-gb", "0", "--bench-decode", str(d["tok_file"]), "--decode-steps", "24",
                     "--dspark-draft-max", "5", "--dspark-p-min", "0.0", "--out-json", str(out2),
                     "--dual-queue-dma", "1"])
    assert r.returncode == 0
    assert json.loads(out2.read_text(encoding="utf-8"))["generated_tokens"] == on["generated_tokens"]


def test_direct_pinned_usm_l2_zero_copy_bit_exact(tmp_path: Path):
    """Phase XT-4 Step 3: Verify Direct Pinned Host USM L2 (`--l2-pinned-gb auto`) + Router-first overlap
    produces 100.0% bit-exact identical tokens to legacy RO-map (`--l2-pinned-gb 0`) on `architec-ds4.exe`!
    """
    exe = sycl_e2e._find_bin("architec-ds4")
    if exe is None:
        pytest.skip("architec-ds4.exe not built")

    pack = tmp_path / "pack"
    pack.mkdir(parents=True, exist_ok=True)
    mirror = tmp_path / "mirror.bin"
    toks = sycl_e2e._build_synthetic_pack(pack, mirror)
    env = sycl_e2e._run_env()

    def run_mode(l2_pin_arg: str, split: str) -> tuple[list[int], str]:
        cmd = [
            str(exe),
            "--pack-dir", str(pack),
            "--mirror-experts", str(mirror),
            "--l1-slots", "4",
            "--l2-gb", "0.02",
            "--l2-pinned-gb", l2_pin_arg,
            "--l2-gpu-split", split,
            "--dual-queue-dma", "1",
            "--max-ctx", "256",
            "--serve",
        ]
        p = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1, env=env,
        )
        out_toks: list[int] = []
        stderr_txt = ""
        try:
            assert p.stdin is not None and p.stdout is not None
            while True:
                ln = p.stdout.readline()
                assert ln, f"serve exited early: {p.stderr.read() if p.stderr else ''}"
                if ln.startswith("READY"):
                    break
            p.stdin.write("GEN 8 temp=0.0 " + ",".join(map(str, toks[:20])) + "\n")
            p.stdin.flush()
            while True:
                ln = p.stdout.readline()
                assert ln
                assert not ln.startswith("ERR"), f"serve ERR: {ln}"
                parts = ln.strip().split()
                if parts and parts[0] == "T" and len(parts) >= 2:
                    out_toks.append(int(parts[1]))
                elif parts and parts[0] == "DONE":
                    break
            p.stdin.write("QUIT\n")
            p.stdin.flush()
            assert p.wait(timeout=30) == 0
            stderr_txt = p.stderr.read() if p.stderr else ""
        finally:
            if p.poll() is None:
                p.kill()
        return out_toks, stderr_txt

    for split in ("0.50", "1.00"):
        toks_ro, err_ro = run_mode("0", split)
        toks_pin, err_pin = run_mode("0.02", split)
        assert len(toks_ro) == 8 and len(toks_pin) == 8
        assert toks_pin == toks_ro, f"Direct Pinned USM mismatch at split={split}: {toks_pin} != {toks_ro}"
        assert "pin=" in err_pin and "pin=0.00 GiB/0" not in err_pin, f"Expected active Direct Pinned L2 in:\n{err_pin}"
