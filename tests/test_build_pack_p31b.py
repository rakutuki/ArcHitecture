# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Phase 31b: build_pack.py APR Trellis geometry, prism.hadamard.* -> hadamard.txt + native_experts v5, v4 backward compatibility."""
from __future__ import annotations

import os
import re
import struct
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import build_pack as bp  # noqa: E402

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
def _s(x):
    b = x.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv_u32(k, v):
    return _s(k) + struct.pack("<II", 4, v)


def kv_str(k, v):
    return _s(k) + struct.pack("<I", 8) + _s(v)


def kv_arr(k, et, vals):
    fmt = {1: "b", 5: "i"}
    body = struct.pack("<IQ", et, len(vals))
    body += b"".join(_s(v) for v in vals) if et == 8 else struct.pack("<%d%s" % (len(vals), fmt[et]), *vals)
    return _s(k) + struct.pack("<I", 9) + body


def write_gguf(path, kvs, tensors):
    """tensors: [(name, dims, type, data)] 32 B """
    infos, off, blobs = b"", 0, []
    for name, dims, tid, data in tensors:
        be, bb = bp.block_geometry(tid)
        n = 1
        for dd in dims:
            n *= dd
        assert len(data) == n // be * bb, name
        infos += _s(name) + struct.pack("<I", len(dims)) + struct.pack("<%dQ" % len(dims), *dims)
        infos += struct.pack("<IQ", tid, off)
        pad = (-len(data)) % 32
        blobs.append(data + b"\0" * pad)
        off += len(data) + pad
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(kvs) + infos
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head)
        for b_ in blobs:
            f.write(b_)
    return str(path)


def pattern(n, seed):
    return bytes((i * 7 + seed) % 251 for i in range(n))


def nbytes(tid, n_elems):
    be, bb = bp.block_geometry(tid)
    return n_elems // be * bb


def tok_kvs():
    return [kv_arr("tokenizer.ggml.tokens", 8, ["a", "b", "c"]), kv_str("tokenizer.ggml.model", "gpt2")]


def expert_tensors(n_layers, n_embd, n_ff, n_exp, gate, down, fill=True):
    ts = []
    for L in range(n_layers):
        for role, dims, tid in (("gate", [n_embd, n_ff, n_exp], gate), ("up", [n_embd, n_ff, n_exp], gate),
                                ("down", [n_ff, n_embd, n_exp], down)):
            n = dims[0] * dims[1] * dims[2]
            ts.append(("blk.%d.ffn_%s_exps.weight" % (L, role), dims, tid,
                       pattern(nbytes(tid, n), L * 10 + len(role))))
    return ts


def parse_index(out):
    rows = {}
    for line in open(os.path.join(out, "index.txt"), encoding="utf-8"):
        if line.startswith("#"):
            continue
        f = line.split()
        rows[f[0]] = {"kind": int(f[2]), "off": int(f[5]), "bytes": int(f[6]), "ne0": int(f[7]), "ne1": int(f[8])}
    return rows


def parse_hadamard_cpp(path, n_layers):
    """hadamard_cpu_b70.hpp parse()  AssertionError."""
    block, signs, roles, seen, versioned = 0, {}, [0] * n_layers, set(), False
    for line in open(path, encoding="utf-8").read().split("\n"):
        if not line:
            continue
        if line[0] == "#":
            if line.startswith("# architec hadamard v"):
                assert int(re.match(r"\d+", line[len("# architec hadamard v"):]).group()) == 1
                versioned = True
            continue
        t = line.split()
        if t[0] == "block":
            b = int(t[1])
            assert 2 <= b <= 4096 and b & (b - 1) == 0 and not block and len(t) == 2
            block = b
        elif t[0] == "signs":
            w = int(t[1])
            assert 0 < w <= 1 << 20 and w not in signs and len(t) == 2 + w
            assert all(x in ("1", "-1") for x in t[2:])
            signs[w] = [int(x) for x in t[2:]]
        elif t[0] == "layer":
            l, g, u, d = map(int, t[1:5])
            assert len(t) == 5 and 0 <= l < n_layers and l not in seen and {g, u, d} <= {0, 1} and g == u
            seen.add(l)
            roles[l] = g | (u << 1) | (d << 2)
        else:
            raise AssertionError("unknown line " + line)
    assert versioned and block
    assert all(w % block == 0 for w in signs)
    return block, signs, roles


def had_kvs(block=128, widths=(640, 2560), mode="explicit", names=None, values=None, transform=None,
            inverse=None, n_layers=2):
    widths = list(widths)
    if values is None:
        values = [1 if (i * 5 + 3) % 7 < 4 else -1 for i in range(sum(widths))]
    if names is None:
        names = ["blk.%d.ffn_%s_exps.weight" % (L, r) for L in range(n_layers) for r in ("gate", "up", "down")]
    kv = [kv_u32("prism.hadamard.version", 1), kv_u32("prism.hadamard.block_size", block),
          kv_str("prism.hadamard.transform", transform or "normalized-sylvester-walsh-hadamard"),
          kv_str("prism.hadamard.axis", "input-last-dimension"), kv_str("prism.hadamard.sign_mode", mode),
          kv_arr("prism.hadamard.weight_names", 8, names)]
    if mode == "explicit":
        kv += [kv_arr("prism.hadamard.sign_widths", 5, widths), kv_arr("prism.hadamard.sign_values", 1, values)]
    if inverse:
        kv.append(kv_arr("prism.hadamard.inverse_weight_names", 8, inverse))
    return kv, values, widths


# ---------------------------------------------------------------------------
  # (see spec)
# ---------------------------------------------------------------------------
N_EMBD, N_FF, N_EXP, N_LAYERS = 2560, 640, 2, 2


def gyro_tensors(gate=144, down=144):
    ts = [("token_embd.weight", [256, 4], 8, pattern(nbytes(8, 1024), 1)),
          ("blk.0.attn_norm.weight", [256], 0, struct.pack("<256f", *[1.0] * 256)),
          ("per_layer_token_embd.weight", [256, 4], 8, pattern(nbytes(8, 1024), 2))]
    return ts + expert_tensors(N_LAYERS, N_EMBD, N_FF, N_EXP, gate, down)


def build_gyro(tmp_path, kvs, tensors=None, name="gyro"):
    src = write_gguf(tmp_path / (name + ".gguf"), [kv_str("general.architecture", "arch")] + kvs + tok_kvs(),
                     tensors if tensors is not None else gyro_tensors())
    out = tmp_path / ("pack_" + name)
    return out, lambda: bp.build_pack([src], out_dir=str(out))


def test_gyro_m_pack_hadamard_v5(tmp_path):
    kvs, values, widths = had_kvs()
    out, run = build_gyro(tmp_path, kvs)
    summ = run()
    per_expert = 3 * nbytes(144, N_EMBD * N_FF)                        # gate+up+down of 1 expert
    assert summ["experts_bytes"] == N_LAYERS * N_EXP * per_expert == os.path.getsize(out / "experts.bin")
    assert summ["native_experts_version"] == 5 and summ["hadamard_written"] is True
    ne = open(out / "native_experts.txt", encoding="utf-8").read().split("\n")
    assert ne[0].startswith("# architec native experts v5: ") and "(n_expert 2, total %d)" % summ["experts_bytes"] in ne[0]
    cols = ne[1].split()
    assert cols[:5] == ["0", "144", "144", "0", str(per_expert)]
    assert ne[2].split()[3] == str(per_expert * N_EXP)
    hl = open(out / "hadamard.txt", encoding="utf-8", newline="").read()
    assert "\r" not in hl and hl.endswith("\n")
    lines = hl.split("\n")
    assert lines[0] == ("# architec hadamard v1: prism.hadamard (normalized-sylvester-walsh-hadamard, "
                        "input-last-dimension, sign_mode explicit)")
    assert lines[1] == "block 128"
    assert lines[2].startswith("signs 640 ") and lines[3].startswith("signs 2560 ")
    assert lines[4:6] == ["layer 0 1 1 1", "layer 1 1 1 1"] and lines[6] == ""
    assert lines[2] == "signs 640 " + " ".join(str(v) for v in values[:640])
    assert lines[3] == "signs 2560 " + " ".join(str(v) for v in values[640:])
    block, signs, roles = parse_hadamard_cpp(str(out / "hadamard.txt"), N_LAYERS)
    assert block == 128 and sorted(signs) == [640, 2560] and roles == [7, 7]
  # (see spec)
    eb = open(out / "experts.bin", "rb").read(per_expert)
    gate_e0 = pattern(nbytes(144, N_EMBD * N_FF * N_EXP), 0 * 10 + len("gate"))[:per_expert // 3]
    assert eb[:per_expert // 3] == gate_e0
  # (see spec)
    idx = parse_index(str(out))
    assert idx["token_embd.weight"]["kind"] == 0 and idx["blk.0.attn_norm.weight"]["kind"] == 2


def test_gyro_m_identity_mode_and_partial_down(tmp_path):
    names = ["blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight",
             "blk.1.ffn_gate_exps.weight", "blk.1.ffn_up_exps.weight", "blk.1.ffn_down_exps.weight"]
    kvs, _, _ = had_kvs(mode="identity", names=names)
    out, run = build_gyro(tmp_path, kvs)
    assert run()["native_experts_version"] == 5
    hl = open(out / "hadamard.txt", encoding="utf-8").read().split("\n")
    assert not any(l.startswith("signs") for l in hl)
    assert hl[-3:] == ["layer 0 1 1 0", "layer 1 1 1 1", ""]
    block, signs, roles = parse_hadamard_cpp(str(out / "hadamard.txt"), N_LAYERS)
    assert signs == {} and roles == [3, 7]


@pytest.mark.parametrize("case", ["q2_0", "gate_only", "bad_transform", "bad_block", "no_names", "inverse",
                                  "bad_sign_len", "bad_sign_val", "indivisible", "foreign_tensor", "dup", "version"])
def test_invalid_hadamard_rejected(tmp_path, case):
    tensors = None
    kw = {}
    if case == "q2_0":
        tensors = gyro_tensors(gate=42, down=42)
    elif case == "gate_only":
        kw["names"] = ["blk.0.ffn_gate_exps.weight", "blk.1.ffn_gate_exps.weight", "blk.1.ffn_up_exps.weight",
                       "blk.0.ffn_down_exps.weight"]
    elif case == "bad_transform":
        kw["transform"] = "hadamard-ish"
    elif case == "bad_block":
        kw["block"] = 96
    elif case == "no_names":
        kw["names"] = []
    elif case == "inverse":
        kw["inverse"] = ["token_embd.weight"]
    elif case == "bad_sign_len":
        kw["values"] = [1] * 3000
    elif case == "bad_sign_val":
        kw["values"] = [1] * 3199 + [0]
    elif case == "indivisible":
        kw["widths"] = (640, 2560)
        kw["block"] = 512                      # 640 % 512 != 0
    elif case == "foreign_tensor":
        kw["names"] = ["blk.0.attn_q.weight"]
    elif case == "dup":
        kw["names"] = ["blk.0.ffn_gate_exps.weight", "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight"]
    kvs, _, _ = had_kvs(**kw)
    if case == "version":
        kvs = [k for k in kvs if not k.startswith(_s("prism.hadamard.version"))] + [kv_u32("prism.hadamard.version", 2)]
    out, run = build_gyro(tmp_path, kvs, tensors, name=case)
    with pytest.raises(ValueError):
        run()
    assert not (out / "experts.bin").exists() and not (out / "hadamard.txt").exists()


def test_hadamard_spec_unit():
    meta = {"prism.hadamard.version": 1, "prism.hadamard.block_size": 2,
            "prism.hadamard.transform": "normalized-sylvester-walsh-hadamard",
            "prism.hadamard.axis": "input-last-dimension", "prism.hadamard.sign_mode": "identity",
            "prism.hadamard.weight_names": ["blk.0.ffn_down_exps.weight"]}
    layers = [(18, 18, 20)]
    assert bp.hadamard_spec({}, layers, 256, 256) is None
    txt = bp.hadamard_spec(meta, layers, 256, 256)
    assert txt.split("\n")[1:] == ["block 2", "layer 0 0 0 1", ""]
    assert bp.hadamard_spec(meta, [(42, 42, 20)], 256, 256) is not None  # only down rotated: gate/up Q2_0 is irrelevant
    with pytest.raises(ValueError):
        bp.hadamard_spec(meta, [(18, 18, 42)], 256, 256)  # (see spec)
    with pytest.raises(ValueError):
        bp.hadamard_spec({**meta, "prism.hadamard.axis": "output"}, layers, 256, 256)
    with pytest.raises(ValueError):
        bp.hadamard_spec({**meta, "prism.hadamard.sign_mode": "random"}, layers, 256, 256)
    with pytest.raises(ValueError):
        bp.hadamard_spec({**meta, "prism.hadamard.block_size": 8192}, layers, 256, 256)
    with pytest.raises(ValueError):
        bp.hadamard_spec({**meta, "prism.hadamard.weight_names": ["blk.5.ffn_down_exps.weight"]}, layers, 256, 256)


# ---------------------------------------------------------------------------
  # (see spec)
# ---------------------------------------------------------------------------
def test_geom_has_apr_trellis_types():
    for t, geom in ((143, (128, 28)), (144, (128, 34)), (145, (128, 26)), (146, (128, 30))):
        assert bp.block_geometry(t) == geom


@pytest.mark.parametrize("tid", [144, 145, 146])
def test_tq_family_expert_pack_without_hadamard_is_v4(tmp_path, tid):
    out, run = build_gyro(tmp_path, [], gyro_tensors(gate=tid, down=tid), name="tq%d" % tid)
    summ = run()
    per_expert = 3 * nbytes(tid, N_EMBD * N_FF)
    assert summ["experts_bytes"] == N_LAYERS * N_EXP * per_expert == os.path.getsize(out / "experts.bin")
    assert summ["native_experts_version"] == 4 and summ["hadamard_written"] is False
    assert not (out / "hadamard.txt").exists()
    first = open(out / "native_experts.txt", encoding="utf-8").read().split("\n")
    assert first[0].startswith("# architec native experts v4: ")
    assert first[1].split()[:3] == ["0", str(tid), str(tid)]


def test_mixed_tq_types_gate_down(tmp_path):
    out, run = build_gyro(tmp_path, [], gyro_tensors(gate=144, down=146), name="mixed")
    summ = run()
    per_expert = 2 * nbytes(144, N_EMBD * N_FF) + nbytes(146, N_EMBD * N_FF)
    assert summ["experts_bytes"] == N_LAYERS * N_EXP * per_expert
    assert open(out / "native_experts.txt", encoding="utf-8").read().split("\n")[1].split()[:3] == ["0", "144", "146"]


def test_single_gguf_ple_q8_0_stays_out_of_dense_index(tmp_path):
    kvs, _, _ = had_kvs()
    out, run = build_gyro(tmp_path, kvs, name="ple")
    summ = run()
    assert summ["n_shards"] == 1 and summ["native_experts_version"] == 5
    idx = parse_index(str(out))
    assert "per_layer_token_embd.weight" not in idx            # PLE (Q8_0) is served natively, not via dense.bin
    assert idx["token_embd.weight"]["kind"] == 0
    assert (out / "tokenizer" / "vocab.json").exists()


def test_v4_backward_compat_two_shard_iq3s(tmp_path):
    # existing non-Hadamard pack (IQ3_S gate/up + IQ4_NL down): v4 header, no hadamard.txt, 8 columns per layer
    src = write_gguf(tmp_path / "iq3.gguf", [kv_str("general.architecture", "arch")] + tok_kvs(),
                     expert_tensors(2, 256, 256, 2, 21, 20))
    out = tmp_path / "pack_iq3"
    summ = bp.build_pack([src], out_dir=str(out))
    assert summ["native_experts_version"] == 4 and summ["hadamard_written"] is False
    assert not (out / "hadamard.txt").exists()
    ne = open(out / "native_experts.txt", encoding="utf-8").read().split("\n")
    assert ne[0].startswith("# architec native experts v4: ") and len(ne[1].split()) == 8
