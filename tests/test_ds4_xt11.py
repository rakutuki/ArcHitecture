# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
"""Phase XT-11 unit & integration tests (XT-11A/B/C/D)."""

from __future__ import annotations

import json
import math
import os
import random
import struct
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import calibrate_ds4_dspark_ja_head as dspark_calib  # noqa: E402
from tools import ds4_quantize_dense_trunk as dense_q  # noqa: E402
from tools import package_release as pr  # noqa: E402


def _find_quant_exe() -> Path | None:
    for sub in ("_build_xt11", "build_258v", "build", "build-release", "."):
        for nm in ("architec-ds4-quant.exe", "architec-ds4-quant"):
            p = REPO_ROOT / sub / nm
            if p.is_file():
                return p
    return None


def _make_synthetic_gguf(path: Path, D: int, R: int, V: int) -> dict[str, bytes]:
    """Create a minimal valid GGUF v3 containing conf_proj.weight (F32), markov_w1.weight (BF16),
    markov_w2.weight (BF16), and one untouched sentinel tensor (F32)."""
    rng = random.Random(20261225)
    conf_vals = [rng.uniform(-0.1, 0.1) for _ in range(D + R)]
    conf_bytes = struct.pack(f"<{D + R}f", *conf_vals)

    def make_bf16_mat(rows: int, cols: int) -> bytes:
        arr = [dspark_calib._f32_to_bf16(rng.uniform(-0.2, 0.2)) for _ in range(rows * cols)]
        return struct.pack(f"<{rows * cols}H", *arr)

    w1_bytes = make_bf16_mat(V, R)
    w2_bytes = make_bf16_mat(V, R)
    sentinel_bytes = struct.pack("<16f", *[float(i) * 0.25 for i in range(16)])

    tensors = [
        ("sentinel.weight", 0, [16], sentinel_bytes),
        ("conf_proj.weight", 0, [D + R, 1], conf_bytes),
        ("markov_w1.weight", 30, [R, V], w1_bytes),
        ("markov_w2.weight", 30, [R, V], w2_bytes),
    ]
    align = 32
    hdr = bytearray()
    hdr += struct.pack("<IIQQ", dspark_calib.GGUF_MAGIC, 3, len(tensors), 0)
    cur_off = 0
    for name, tid, dims, payload in tensors:
        cur_off = dspark_calib.align_up(cur_off, align)
        nb = name.encode("utf-8")
        hdr += struct.pack("<Q", len(nb)) + nb
        hdr += struct.pack("<I", len(dims))
        for d in dims:
            hdr += struct.pack("<Q", d)
        hdr += struct.pack("<IQ", tid, cur_off)
        cur_off += len(payload)
    data_start = dspark_calib.align_up(len(hdr), align)
    hdr += b"\x00" * (data_start - len(hdr))
    body = bytearray(dspark_calib.align_up(cur_off, align))
    cur_off = 0
    for _name, _tid, _dims, payload in tensors:
        cur_off = dspark_calib.align_up(cur_off, align)
        body[cur_off : cur_off + len(payload)] = payload
        cur_off += len(payload)
    path.write_bytes(bytes(hdr) + bytes(body))
    return {name: payload for name, _, _, payload in tensors}


def _make_synthetic_trace(path: Path, D: int, V: int, n_records: int = 48) -> None:
    """Write a valid DS4C v1 trace with a clean learnable pattern for prev_tok -> teacher_tok and conf_inp."""
    rng = random.Random(11011)
    buf = bytearray()
    buf += b"DS4C" + struct.pack("<3I", 1, D, 32)
    for i in range(n_records):
        prev_t = i % 4
        teacher_t = 4 + prev_t
        draft_t = (teacher_t + 1) if (i % 3 != 0) else teacher_t
        accepted = 1 if draft_t == teacher_t else 0
        signal = 1.0 if accepted else -1.0
        conf_bf16 = [dspark_calib._f32_to_bf16(signal * 0.5 + rng.uniform(-0.05, 0.05)) for _ in range(D)]
        ids = list(range(32))
        logits = [0.0 for _ in range(32)]
        logits[teacher_t] = 0.2
        logits[(teacher_t + 1) % 32] = 0.5  # Competitor beats teacher before Markov update
        buf += struct.pack("<iiiBBHf", prev_t, draft_t, teacher_t, accepted, 0, 0, 0.5)
        buf += struct.pack(f"<{D}H", *conf_bf16)
        buf += struct.pack("<32i", *ids)
        buf += struct.pack("<32f", *logits)
    path.write_bytes(bytes(buf))


def test_xt11a_example_config_has_draft_temp_scale_auto():
    cfg = json.loads((REPO_ROOT / "config" / "architec-x.example.json").read_text(encoding="utf-8"))
    args = cfg["args"]
    idx = args.index("--dspark-draft-temp-scale")
    assert args[idx + 1] == "auto"


def test_xt11_bundle_files_registered():
    assert "tools/calibrate_ds4_dspark_ja_head.py" in pr.BUNDLE_FILES
    assert "tools/ds4_quantize_dense_trunk.py" in pr.BUNDLE_FILES


def test_xt11b_corpus_disjoint_and_dry_run():
    prompts = dspark_calib.DSPARK_CALIB_PROMPTS
    assert len(prompts) == 40
    ids = [p[0] for p in prompts]
    assert len(set(ids)) == 40
    # Ensure zero overlap with benchmark topics (CAP theorem, Dijkstra, LRU cache, etc.)
    forbidden = ("CAP定理", "Dijkstra", "LRUキャッシュ", "高橋は監査ログではない")
    for pid, txt in prompts:
        for bad in forbidden:
            assert bad not in txt, f"Prompt {pid} overlaps benchmark keyword {bad!r}"
    r = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / "calibrate_ds4_dspark_ja_head.py"), "--dry-run"],
        capture_output=True, text=True, encoding="utf-8", check=True,
    )
    data = json.loads(r.stdout)
    assert data["prompt_count"] == 40


def test_xt11b_pure_python_fit_and_non_destructive_gguf_patch(tmp_path: Path):
    D, R, V = 16, 8, 40
    src = tmp_path / "dspark_src.gguf"
    dst = tmp_path / "dspark_ja_v1.gguf"
    trace = tmp_path / "trace.bin"
    orig_tensors = _make_synthetic_gguf(src, D, R, V)
    src_orig_bytes = src.read_bytes()
    _make_synthetic_trace(trace, D, V, n_records=48)

    meta = dspark_calib.parse_gguf_raw(src)
    patches, metrics = dspark_calib.fit_dspark_head_pure_python(
        trace, src, meta, mode="both", epochs_markov=15, epochs_conf=25, lr_markov=0.3, lr_conf=0.2
    )
    assert metrics["val_top1_after"] >= metrics["val_top1_before"]
    assert metrics["val_conf_bce_after"] <= metrics["val_conf_bce_before"] + 1e-6
    # Unobserved rows (rows 32..39 in markov_w2, rows 4..39 in markov_w1) must remain 100% bit-exact!
    assert patches["markov_w1.weight"][4 * R * 2 :] == orig_tensors["markov_w1.weight"][4 * R * 2 :]
    assert patches["markov_w2.weight"][32 * R * 2 :] == orig_tensors["markov_w2.weight"][32 * R * 2 :]

    # Non-destructive guard: writing to src itself must fail
    with pytest.raises(ValueError):
        dspark_calib.write_patched_gguf(src, src, meta, patches)

    dspark_calib.write_patched_gguf(src, dst, meta, patches)
    assert src.read_bytes() == src_orig_bytes  # Source GGUF untouched
    dst_meta = dspark_calib.parse_gguf_raw(dst)
    dst_tmap = {t["name"]: t for t in dst_meta["tensors"]}
    with dst.open("rb") as f:
        f.seek(dst_tmap["sentinel.weight"]["abs_off"])
        assert f.read(dst_tmap["sentinel.weight"]["nbytes"]) == orig_tensors["sentinel.weight"]


def test_xt11b_cpp_solver_if_built(tmp_path: Path):
    qexe = _find_quant_exe()
    if qexe is None:
        pytest.skip("architec-ds4-quant not built yet")
    D, R, V = 32, 16, 48
    src = tmp_path / "dspark_src.gguf"
    dst = tmp_path / "dspark_ja_cpp.gguf"
    trace = tmp_path / "trace.bin"
    orig_tensors = _make_synthetic_gguf(src, D, R, V)
    _make_synthetic_trace(trace, D, V, n_records=64)

    meta = dspark_calib.parse_gguf_raw(src)
    patches, metrics = dspark_calib.fit_dspark_head_cpp(
        qexe, trace, src, meta, mode="both", epochs_markov=20, epochs_conf=40, threads=2
    )
    assert metrics["solver"] == "cpp20_mt"
    assert metrics["val_top1_after"] >= metrics["val_top1_before"]
    assert patches["markov_w1.weight"][4 * R * 2 :] == orig_tensors["markov_w1.weight"][4 * R * 2 :]
    assert patches["markov_w2.weight"][32 * R * 2 :] == orig_tensors["markov_w2.weight"][32 * R * 2 :]
    dspark_calib.write_patched_gguf(src, dst, meta, patches)
    assert dst.stat().st_size == src.stat().st_size


def test_xt11d_hard_protected_tensors_and_preset_selection():
    protected = [
        "output.weight",
        "token_embd.weight",
        "output_norm.weight",
        "blk.0.ffn_gate_inp.weight",
        "blk.0.attn_q_a.weight",
        "blk.0.attn_kv.weight",
        "blk.1.engram_kv.weight",
        "blk.1.engram_gate.weight",
        "blk.0.indexer.attn_q_b.weight",
        "blk.0.indexer.proj.weight",
        "blk.0.attn_compressor_kv.weight",
        "blk.0.hc_attn_fn.weight",
        "blk.0.hc_ffn_base.weight",
        "blk.0.attn_norm.weight",
        "blk.0.ffn_norm.weight",
        "blk.0.exp_probs_b.bias",
        "blk.0.attn_sinks.weight",
    ]
    for nm in protected:
        assert dense_q.is_hard_protected_tensor(nm), f"{nm} must be hard-protected"
        assert not dense_q.should_quantize_tensor(nm, 14, [5120, 2304], "tier2_shexp_mla", ["output_b", "output_a", "q_b"])

    # Tier 1 selects ONLY shexp
    assert dense_q.should_quantize_tensor("blk.0.ffn_gate_shexp.weight", 14, [5120, 2304], "tier1_shexp", [])
    assert dense_q.should_quantize_tensor("blk.0.ffn_down_shexp.weight", 8, [2304, 5120], "tier1_shexp", [])
    assert not dense_q.should_quantize_tensor("blk.0.attn_output_b.weight", 14, [8192, 5120], "tier1_shexp", [])

    # Tier 2 respects --mla-roles subset
    assert dense_q.should_quantize_tensor("blk.0.attn_output_b.weight", 13, [8192, 5120], "tier2_shexp_mla", ["output_b"])
    assert not dense_q.should_quantize_tensor("blk.0.attn_q_b.weight", 14, [1280, 32768], "tier2_shexp_mla", ["output_b"])
    assert dense_q.should_quantize_tensor("blk.0.attn_q_b.weight", 14, [1280, 32768], "tier2_shexp_mla", ["output_b", "q_b"])


def test_xt11d_dense_trunk_converter_e2e_if_built(tmp_path: Path):
    qexe = _find_quant_exe()
    if qexe is None:
        pytest.skip("architec-ds4-quant not built yet")
    pack_dir = tmp_path / "pack"
    out_dir = tmp_path / "staging"
    pack_dir.mkdir()

    # Build tiny synthetic pack (F32 weights so we can verify exact Q4_K quantization & protected byte-exact copy)
    rng = random.Random(777)
    rows, cols = 16, 256
    f32_nb = rows * cols * 4
    t_shexp = struct.pack(f"<{rows * cols}f", *[rng.gauss(0.0, 0.1) for _ in range(rows * cols)])
    t_mla = struct.pack(f"<{rows * cols}f", *[rng.gauss(0.0, 0.1) for _ in range(rows * cols)])
    t_prot = struct.pack(f"<{rows * cols}f", *[rng.gauss(0.0, 0.1) for _ in range(rows * cols)])

    entries = [
        ("output.weight", 0, [cols, rows], t_prot),
        ("blk.0.ffn_gate_shexp.weight", 0, [cols, rows], t_shexp),
        ("blk.0.attn_output_b.weight", 0, [cols, rows], t_mla),
    ]
    pool = bytearray()
    idx_lines = ["# architec pack index v4 -- synthetic test", ""]
    for nm, ty, dims, data in entries:
        off = dense_q.align_up(len(pool), 4096)
        pool.extend(b"\x00" * (off - len(pool)))
        pool.extend(data)
        idx_lines.append(f"{nm} {ty} {off} {len(data)} 2 {dims[0]} {dims[1]}")
    total_pool = dense_q.align_up(len(pool), 4096)
    pool.extend(b"\x00" * (total_pool - len(pool)))
    idx_lines[1] = f"# align 4096 pool {total_pool} tensors {len(entries)} sha256 {'0' * 64}"
    (pack_dir / "dense.bin").write_bytes(bytes(pool))
    (pack_dir / "index.txt").write_text("\n".join(idx_lines) + "\n", encoding="utf-8")

    summary = dense_q.convert_dense_trunk(
        pack_dir, out_dir, preset="tier2_shexp_mla", mla_roles=["output_b"],
        quant_exe=qexe, threads=2, min_free_gib=0.1, verbose=False,
    )
    assert summary["quantized_tensors"] == 2
    assert summary["copied_tensors"] == 1
    assert summary["min_cos_sim"] >= 0.990
    assert summary["dst_dense_bytes"] < summary["src_dense_bytes"]

    # Verify protected output.weight is byte-exact and all offsets are 4096-byte aligned
    _, out_entries = dense_q.parse_index_v4(Path(summary["dst_index_txt"]))
    emap = {e["name"]: e for e in out_entries}
    for e in out_entries:
        assert e["offset"] % 4096 == 0
    assert emap["output.weight"]["type"] == 0
    assert emap["blk.0.ffn_gate_shexp.weight"]["type"] == 12
    assert emap["blk.0.attn_output_b.weight"]["type"] == 12
    with Path(summary["dst_dense_bin"]).open("rb") as f:
        f.seek(emap["output.weight"]["offset"])
        assert f.read(emap["output.weight"]["nbytes"]) == t_prot
