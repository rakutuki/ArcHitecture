# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Wave 3b (Package A): Qwen4-35B-A3B (ArcHitecture-F) support in tools/build_pack.py and tools/prepare_model.py.

Q6_K/Q5_K dequantization, MTP-layer exclusion, offline fused-tensor expansion, mmproj BF16 -> Q8_0, profile size and
the qwen4-35b-a3b onboarding config.  Synthetic GGUF files only (no model download).
"""
from __future__ import annotations

import json
import os
import random
import struct
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import build_pack as bp  # noqa: E402
import prepare_model as pm  # noqa: E402

Q4 = "qwen4-35b-a3b"
T_Q8, T_Q5K, T_Q6K, T_BF16, T_F32 = bp.T_Q8_0, bp.T_Q5_K, bp.T_Q6_K, bp.T_BF16, bp.T_F32


# ---------------------------------------------------------------- GGUF writer
def _s(x):
    b = x.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv_u32(k, v):
    return _s(k) + struct.pack("<II", 4, v)


def kv_str(k, v):
    return _s(k) + struct.pack("<I", 8) + _s(v)


def kv_str_arr(k, vals):
    return _s(k) + struct.pack("<I", 9) + struct.pack("<IQ", 8, len(vals)) + b"".join(_s(v) for v in vals)


def write_gguf(path, kvs, tensors):
    infos, off, blobs = b"", 0, []
    for name, dims, tid, data in tensors:
        be, bb = bp.block_geometry(tid)
        n = 1
        for d in dims:
            n *= d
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
        for b in blobs:
            f.write(b)
    return str(path)


def rnd_bytes(seed, n):
    return random.Random(seed).randbytes(n)


def rnd_blocks(seed, n_blocks, bsz, d_off, d_val=0.0123):
    """Random quant blocks whose fp16 scale field(s) are set to sane values (random fp16 could be NaN/Inf)."""
    rng = random.Random(seed)
    out = bytearray()
    for _ in range(n_blocks):
        blk = bytearray(rng.randbytes(bsz))
        blk[d_off:d_off + 2] = struct.pack("<e", d_val * rng.uniform(0.5, 2.0))
        out += blk
    return bytes(out)


def q8_blocks(seed, n_elems):
    rng = random.Random(seed)
    out = bytearray()
    for _ in range(n_elems // 32):
        out += struct.pack("<e", rng.uniform(0.001, 0.05)) + struct.pack("<32b", *[rng.randint(-127, 127) for _ in range(32)])
    return bytes(out)


def q5k_blocks(seed, n_elems):
    out = bytearray()
    rng = random.Random(seed)
    for _ in range(n_elems // 256):
        blk = bytearray(rng.randbytes(176))
        blk[0:2] = struct.pack("<e", rng.uniform(0.001, 0.02))
        blk[2:4] = struct.pack("<e", rng.uniform(0.001, 0.02))
        out += blk
    return bytes(out)


# ---------------------------------------------------------------- independent references (flat index formulas)
def f32_bits(v):
    return struct.unpack("<I", struct.pack("<f", v))[0]


def f32r(v):
    return struct.unpack("<f", struct.pack("<f", v))[0]


def ref_q6k_block(blk):
    ql, qh, sc = blk[0:128], blk[128:192], struct.unpack_from("<16b", blk, 192)
    d = struct.unpack_from("<e", blk, 208)[0]
    out = []
    for i in range(256):
        half, r = divmod(i, 128)
        g, l = divmod(r, 32)
        byte = ql[half * 64 + l + (32 if g in (1, 3) else 0)]
        low = (byte & 15) if g < 2 else (byte >> 4)
        hi = (qh[half * 32 + l] >> (2 * g)) & 3
        q = (low | (hi << 4)) - 32
        out.append(f32r(f32r(d * sc[half * 8 + l // 16 + 2 * g]) * q))
    return out


def ref_q5k_block(blk):
    d, dmin = struct.unpack_from("<2e", blk, 0)
    s, qh, qs = blk[4:16], blk[16:48], blk[48:176]

    def sm(j):
        if j < 4:
            return s[j] & 63, s[j + 4] & 63
        return (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4), (s[j + 4] >> 4) | ((s[j] >> 6) << 4)

    out = []
    for i in range(256):
        c, r = divmod(i, 64)
        half, l = divmod(r, 32)
        sc, m = sm(2 * c + half)
        byte = qs[c * 32 + l]
        nib = (byte & 15) if half == 0 else (byte >> 4)
        bit = (qh[l] >> (2 * c + half)) & 1
        out.append(f32r(f32r(f32r(d * sc) * (nib + 16 * bit)) - f32r(dmin * m)))
    return out


def ref_bf16(values):
    out = bytearray()
    for v in values:
        u = f32_bits(v)
        out += struct.pack("<H", (u + 0x7FFF + ((u >> 16) & 1)) >> 16 & 0xFFFF)
    return bytes(out)


def ref_q8_values(raw):
    vals = []
    for b in range(len(raw) // 34):
        d = struct.unpack_from("<e", raw, b * 34)[0]
        vals += [f32r(d * q) for q in struct.unpack_from("<32b", raw, b * 34 + 2)]
    return vals


# ================================================================ 1. Q6_K / Q5_K dequantization
def test_q6k_handmade_block():
    blk = bytearray(210)
    blk[192:208] = bytes([1] * 16)
    blk[208:210] = struct.pack("<e", 1.0)
    blk[0] = 0x5A      # ql[0]: low nibble 0xA, high nibble 0x5
    blk[128] = 0xE4    # qh[0] = 0b11_10_01_00 -> 2-bit fields 0, 1, 2, 3
    got = struct.unpack("<256f", bp._dequantize_q6_k_py(bytes(blk), 256))
    want = [-32.0] * 256
    want[0] = 10 - 32          # ql[0] low  | qh[0] bits 0-1 (0) << 4
    want[32] = 0 + 16 - 32     # ql[32] low | qh[0] bits 2-3 (1) << 4
    want[64] = 5 + 32 - 32     # ql[0] high | qh[0] bits 4-5 (2) << 4
    want[96] = 0 + 48 - 32     # ql[32] high| qh[0] bits 6-7 (3) << 4
    assert list(got) == want


def test_q6k_scales_and_d_applied():
    blk = bytearray(210)
    blk[0:128] = bytes([0x11] * 128)  # low = high = 1, qh = 0 -> q = 1 - 32 = -31
    for i in range(16):
        blk[192 + i] = struct.pack("<b", i - 8)[0]
    blk[208:210] = struct.pack("<e", 0.5)
    got = struct.unpack("<256f", bp._dequantize_q6_k_py(bytes(blk), 256))
    assert list(got) == ref_q6k_block(bytes(blk))
    assert got[0] == 0.5 * -8 * -31 and got[16] == 0.5 * -7 * -31 and got[32] == 0.5 * -6 * -31
    assert got[128] == 0.5 * 0 * -31 and got[128 + 96 + 16] == 0.5 * 7 * -31


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_q6k_matches_reference(seed):
    raw = rnd_blocks(seed, 4, 210, 208)
    got = struct.unpack("<1024f", bp._dequantize_q6_k_py(raw, 1024))
    want = []
    for b in range(4):
        want += ref_q6k_block(raw[b * 210:(b + 1) * 210])
    assert list(got) == want


@pytest.mark.parametrize("seed", [4, 5])
def test_q5k_matches_reference(seed):
    raw = q5k_blocks(seed, 1024)
    got = struct.unpack("<1024f", bp._dequantize_q5_k_py(raw, 1024))
    want = []
    for b in range(4):
        want += ref_q5k_block(raw[b * 176:(b + 1) * 176])
    assert list(got) == want


def test_q6k_q5k_numpy_equals_pure():
    pytest.importorskip("numpy")
    raw6 = rnd_blocks(11, 16, 210, 208)
    assert bp._dequantize_q6_k_np(raw6, 16 * 256) == bp._dequantize_q6_k_py(raw6, 16 * 256)
    raw5 = q5k_blocks(12, 16 * 256)
    assert bp._dequantize_q5_k_np(raw5, 16 * 256) == bp._dequantize_q5_k_py(raw5, 16 * 256)


def test_dequant_to_bf16_and_target_type():
    raw = rnd_blocks(21, 2, 210, 208)
    want = ref_bf16(ref_q6k_block(raw[:210]) + ref_q6k_block(raw[210:]))
    assert bp._to_bf16_bytes(raw, 512, T_Q6K) == want
    raw5 = q5k_blocks(22, 512)
    assert bp._to_bf16_bytes(raw5, 512, T_Q5K) == ref_bf16(ref_q5k_block(raw5[:176]) + ref_q5k_block(raw5[176:]))
    assert bp._dense_target_type("blk.3.hc_attn_up.weight", T_Q6K) == (T_BF16, "q6_k_to_bf16")
    assert bp._dense_target_type("blk.3.hc_ffn_up.weight", T_Q5K) == (T_BF16, "q5_k_to_bf16")
    assert bp._dense_target_type("blk.3.hc_ffn_up.weight", T_Q8) == (T_BF16, "q8_0_to_bf16")
    assert bp._dense_target_type("blk.3.attn_q.weight", T_Q6K) == (None, "native")  # other Q6_K stays native
    with pytest.raises(ValueError):
        bp._dequantize_q6_k_py(b"\0" * 210, 100)


# ================================================================ 2. build_pack E2E on a synthetic Qwen4 GGUF
HC, HC_LR, HC_DIM = 4, 16, 512        # real model: 4 / 256 / 8192
N_EMBD, N_V, VALUE_DIM, CONV_DIM = 256, 4, 4, 8  # real model: 2048 / 32 / 4096 / 8192
N_EXP = 4


def qwen4_kvs(block_count, nextn=1, with_inner=True):
    kvs = [kv_str("general.architecture", "qwen4exp"), kv_u32("qwen4exp.block_count", block_count),
           kv_u32("qwen4exp.hyper_connection.count", HC),
           kv_str_arr("tokenizer.ggml.tokens", ["a", "b", "c"])]
    if nextn is not None:
        kvs.append(kv_u32("qwen4exp.nextn_predict_layers", nextn))
    if with_inner:
        kvs.append(kv_u32("qwen4exp.ssm.inner_size", VALUE_DIM))
    else:
        kvs += [kv_u32("qwen4exp.ssm.state_size", 2), kv_u32("qwen4exp.ssm.time_step_rank", VALUE_DIM // 2)]
    return kvs


def layer_tensors(l, hc_dim=HC_DIM, hc_lr=HC_LR, n_embd=N_EMBD, n_v=N_V, value_dim=VALUE_DIM, conv_dim=CONV_DIM):
    ne1_di = hc_lr + HC
    ttl = []

    def add(name, dims, tid, data):
        ttl.append(("blk.%d.%s" % (l, name), dims, tid, data))

    add("hc_attn_down_inject.weight", [hc_dim, ne1_di], T_Q8, q8_blocks(100 + l, hc_dim * ne1_di))
    add("hc_ffn_down_inject.weight", [hc_dim, ne1_di], T_Q8, q8_blocks(200 + l, hc_dim * ne1_di))
    add("hc_attn_up.weight", [256, hc_dim], T_Q6K, rnd_blocks(300 + l, 256 * hc_dim // 256, 210, 208))
    add("hc_ffn_up.weight", [256, hc_dim], T_Q6K, rnd_blocks(400 + l, 256 * hc_dim // 256, 210, 208))
    add("ssm_beta_alpha.weight", [n_embd, 2 * n_v], T_Q8, q8_blocks(500 + l, n_embd * 2 * n_v))
    add("attn_qkv_gate.weight", [n_embd, conv_dim + value_dim], T_Q5K,
        q5k_blocks(600 + l, n_embd * (conv_dim + value_dim)))
    add("attn_norm.weight", [n_embd], T_F32, struct.pack("<%df" % n_embd, *([1.0] * n_embd)))
    for role in ("gate", "up", "down"):
        add("ffn_%s_exps.weight" % role, [32, 32, N_EXP], T_Q8, rnd_bytes(700 + l + len(role), 32 * 32 * N_EXP // 32 * 34))
    return ttl


@pytest.fixture(scope="module")
def q4_pack(tmp_path_factory):
    d = tmp_path_factory.mktemp("q4pack")
    tensors = [("token_embd.weight", [N_EMBD, 8], T_F32, struct.pack("<%df" % (N_EMBD * 8), *([0.5] * (N_EMBD * 8))))]
    for l in range(3):  # blk.0, blk.1 = body, blk.2 = MTP layer (block_count 3, nextn_predict_layers 1)
        tensors += layer_tensors(l)
    g = write_gguf(d / "q4.gguf", qwen4_kvs(3), tensors)
    out = d / "pack"
    summary = bp.build_pack(g, out_dir=str(out))
    return {"dir": out, "summary": summary, "gguf": bp.Gguf(g), "tensors": {t[0]: t for t in tensors}}


def read_index(pack):
    rows = {}
    for line in (pack / "index.txt").read_text().splitlines():
        if line.startswith("#"):
            continue
        c = line.split()
        rows[c[0]] = {"kind": int(c[2]), "so": int(c[3]), "sb": int(c[4]), "do": int(c[5]), "db": int(c[6]),
                      "ne0": int(c[7]), "ne1": int(c[8])}
    return rows


def dense_bytes(pack, row):
    return (pack / "dense.bin").read_bytes()[row["do"]:row["do"] + row["db"]]


def test_body_layer_limit_and_mtp_excluded(q4_pack):
    pack = q4_pack["dir"]
    assert bp.body_layer_limit([q4_pack["gguf"]]) == 2
    rows = read_index(pack)
    assert rows and not [n for n in rows if n.startswith("blk.2.")]
    assert [n for n in rows if n.startswith("blk.0.")] and [n for n in rows if n.startswith("blk.1.")]
    assert "blk.2." not in (pack / "conversions.json").read_text()
    lines = [l for l in (pack / "native_experts.txt").read_text().splitlines() if not l.startswith("#")]
    assert [l.split()[0] for l in lines] == ["0", "1"]
    src = json.loads((pack / "experts.bin.src.json").read_text())
    assert src["n_layers"] == 2 and q4_pack["summary"]["n_layers"] == 2 and src["n_expert"] == N_EXP
    per_layer = 3 * 32 * 32 * N_EXP // 32 * 34
    assert os.path.getsize(pack / "experts.bin") == 2 * per_layer == src["bytes"]
    assert "(n_expert %d, total %d)" % (N_EXP, 2 * per_layer) in (pack / "native_experts.txt").read_text().splitlines()[0]


@pytest.mark.parametrize("l", [0, 1])
def test_fused_hc_down_inject_split(q4_pack, l):
    pack, rows, T = q4_pack["dir"], read_index(q4_pack["dir"]), q4_pack["tensors"]
    for kind, down, inject in (("attn", "hc_attn_down", "hc_attn_inject"), ("ffn", "hc_ffn_down", "hc_ffn_inject")):
        fused = "blk.%d.hc_%s_down_inject.weight" % (l, kind)
        assert fused not in rows
        raw = T[fused][3]
        bf = ref_bf16(ref_q8_values(raw))
        rd, ri = rows["blk.%d.%s.weight" % (l, down)], rows["blk.%d.%s.weight" % (l, inject)]
        assert (rd["ne0"], rd["ne1"], rd["kind"]) == (HC_DIM, HC_LR, 4)
        assert (ri["ne0"], ri["ne1"], ri["kind"]) == (HC_DIM, HC, 4)
        assert dense_bytes(pack, rd) == bf[:HC_DIM * HC_LR * 2]       # leading hc_lr rows = down
        assert dense_bytes(pack, ri) == bf[HC_DIM * HC_LR * 2:]       # trailing hc rows = inject
        assert rd["db"] == HC_DIM * HC_LR * 2 and ri["db"] == HC_DIM * HC * 2


@pytest.mark.parametrize("l", [0, 1])
def test_fused_ssm_beta_alpha_split(q4_pack, l):
    pack, rows = q4_pack["dir"], read_index(q4_pack["dir"])
    raw = q4_pack["tensors"]["blk.%d.ssm_beta_alpha.weight" % l][3]
    assert "blk.%d.ssm_beta_alpha.weight" % l not in rows
    bf = ref_bf16(ref_q8_values(raw))
    half = N_EMBD * N_V * 2
    rb, ra = rows["blk.%d.ssm_beta.weight" % l], rows["blk.%d.ssm_alpha.weight" % l]
    assert (rb["ne0"], rb["ne1"], rb["kind"]) == (N_EMBD, N_V, 4) and (ra["ne0"], ra["ne1"], ra["kind"]) == (N_EMBD, N_V, 4)
    assert dense_bytes(pack, rb) == bf[:half]       # beta first
    assert dense_bytes(pack, ra) == bf[half:]       # alpha second
    assert dense_bytes(pack, rb) != dense_bytes(pack, ra)


def test_fused_attn_qkv_gate_native_slices(q4_pack):
    pack, rows = q4_pack["dir"], read_index(q4_pack["dir"])
    assert "blk.0.attn_qkv_gate.weight" not in rows
    rq, rg = rows["blk.0.attn_qkv.weight"], rows["blk.0.attn_gate.weight"]
    assert (rq["kind"], rq["ne0"], rq["ne1"], rq["db"]) == (0, N_EMBD, CONV_DIM, 0)
    assert (rg["kind"], rg["ne0"], rg["ne1"], rg["db"]) == (0, N_EMBD, VALUE_DIM, 0)
    conv = {c["tensor"]: c for c in json.loads((pack / "conversions.json").read_text())["tensors"]}
    row_bytes = N_EMBD // 256 * 176
    cq, cg = conv["blk.0.attn_qkv.weight"], conv["blk.0.attn_gate.weight"]
    assert cq["action"] == cg["action"] == "native_split" and cq["source_tensor"] == "blk.0.attn_qkv_gate.weight"
    assert (cq["source_byte_offset"], cq["source_bytes"]) == (0, CONV_DIM * row_bytes)
    assert (cg["source_byte_offset"], cg["source_bytes"]) == (CONV_DIM * row_bytes, VALUE_DIM * row_bytes)


def test_q6k_hc_up_and_plain_tensors(q4_pack):
    pack, rows, T = q4_pack["dir"], read_index(q4_pack["dir"]), q4_pack["tensors"]
    raw = T["blk.1.hc_attn_up.weight"][3]
    want = []
    for b in range(len(raw) // 210):
        want += ref_q6k_block(raw[b * 210:(b + 1) * 210])
    r = rows["blk.1.hc_attn_up.weight"]
    assert (r["kind"], r["ne0"], r["ne1"]) == (4, 256, HC_DIM)
    assert dense_bytes(pack, r) == ref_bf16(want)
    assert rows["blk.0.attn_norm.weight"]["kind"] == 2 and rows["token_embd.weight"]["kind"] == 2


def test_value_dim_fallback_and_no_nextn(tmp_path):
    """inner_size absent -> state_size * time_step_rank; no nextn_predict_layers -> every layer is packed."""
    g = write_gguf(tmp_path / "m.gguf", qwen4_kvs(2, nextn=None, with_inner=False), layer_tensors(0) + layer_tensors(1))
    assert bp.body_layer_limit([bp.Gguf(g)]) is None
    out = tmp_path / "pack"
    assert bp.build_pack(g, out_dir=str(out))["n_layers"] == 2
    rows = read_index(out)
    assert rows["blk.1.attn_gate.weight"]["ne1"] == VALUE_DIM and rows["blk.1.attn_qkv.weight"]["ne1"] == CONV_DIM


def test_real_shapes_single_layer(tmp_path):
    """Real Qwen4-35B-A3B fused shapes (hc_dim 8192 / hc_lr 256, n_embd 2048 / 32 v-heads, qkv_gate 12288) end to end."""
    ten = layer_tensors(0, hc_dim=8192, hc_lr=256, n_embd=2048, n_v=32, value_dim=4096, conv_dim=8192)
    ten = [t for t in ten if "exps" not in t[0]]
    for role in ("gate", "up", "down"):
        ten.append(("blk.0.ffn_%s_exps.weight" % role, [32, 32, 2], T_Q8, rnd_bytes(9, 32 * 32 * 2 // 32 * 34)))
    ten.append(("blk.1.hc_attn_up.weight", [256, 8192], T_Q6K, b"\0" * 0)) if False else None
    kvs = qwen4_kvs(2)
    kvs[2] = kv_u32("qwen4exp.hyper_connection.count", 4)
    kvs[-1] = kv_u32("qwen4exp.ssm.inner_size", 4096)
    g = write_gguf(tmp_path / "real.gguf", kvs, ten)
    out = tmp_path / "pack"
    bp.build_pack(g, out_dir=str(out))
    rows = read_index(out)
    assert (rows["blk.0.hc_attn_down.weight"]["ne0"], rows["blk.0.hc_attn_down.weight"]["ne1"]) == (8192, 256)
    assert (rows["blk.0.hc_ffn_inject.weight"]["ne0"], rows["blk.0.hc_ffn_inject.weight"]["ne1"]) == (8192, 4)
    assert (rows["blk.0.ssm_beta.weight"]["ne0"], rows["blk.0.ssm_beta.weight"]["ne1"]) == (2048, 32)
    assert (rows["blk.0.ssm_alpha.weight"]["ne0"], rows["blk.0.ssm_alpha.weight"]["ne1"]) == (2048, 32)
    assert (rows["blk.0.attn_qkv.weight"]["ne1"], rows["blk.0.attn_gate.weight"]["ne1"]) == (8192, 4096)
    assert (rows["blk.0.hc_attn_up.weight"]["ne0"], rows["blk.0.hc_attn_up.weight"]["ne1"]) == (256, 8192)


def test_profile_40_layers_256_experts(tmp_path):
    p = tmp_path / "prof.bin"
    assert bp.write_initial_expert_profile(str(p), n_layers=40, n_expert=256) == 40 * 256 == 10240
    raw = p.read_bytes()
    assert raw[:4] == b"STRP" and struct.unpack_from("<5I", raw, 4) == (1, 40, 256, 10240, 10240)
    assert len(raw) == 4 + 20 + 10240 * 4 + 10240 * 4
    pairs = set(struct.unpack_from("<%dH" % (2 * 10240), raw, 24)[i:i + 2] for i in range(0, 2 * 10240, 2))
    assert len(pairs) == 10240 and max(a for a, _ in pairs) == 39 and max(b for _, b in pairs) == 255


# ================================================================ 3. mmproj BF16 -> Q8_0
def bf16_bytes(seed, n):
    rng = random.Random(seed)
    return ref_bf16([rng.uniform(-2, 2) for _ in range(n)])


def test_mmproj_qwen4_bf16(tmp_path):
    kvs = [kv_str("general.architecture", "clip"), kv_u32("clip.vision.projection_dim", 2048)]
    mm2 = bf16_bytes(1, 256 * 128)  # real: mm.2.weight [4608, 2048]
    tensors = [
        ("mm.2.weight", [256, 128], T_BF16, mm2),
        ("mm.0.bias", [128], T_BF16, bf16_bytes(2, 128)),
        ("v.patch_embd.weight", [64, 4], T_F32, struct.pack("<256f", *range(256))),
        ("v.blk.0.ln1.weight", [64], T_F32, struct.pack("<64f", *([1.0] * 64))),
        ("v.blk.0.attn_q.weight", [64, 8], T_BF16, bf16_bytes(3, 512)),
    ]
    src = write_gguf(tmp_path / "mmproj-BF16.gguf", kvs, tensors)
    dst = tmp_path / "mmproj-Q8_0.gguf"
    stats = bp.convert_mmproj_to_q8_0(src, str(dst))
    assert stats == {"q8_0": 2, "f32": 1, "kept": 2}
    g = bp.Gguf(str(dst))
    assert g.kv["clip.vision.projection_dim"] == 2048
    by = {t.name: t for t in g.tensors}
    assert by["mm.2.weight"].type == T_Q8 and by["mm.2.weight"].dims == [256, 128]
    assert by["mm.0.bias"].type == T_F32 and by["v.patch_embd.weight"].type == T_F32
    assert by["v.blk.0.attn_q.weight"].type == T_Q8
    data = open(dst, "rb").read()
    t = by["mm.2.weight"]
    blob = data[t.abs_off:t.abs_off + t.nbytes]
    orig = [struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in struct.unpack("<%dH" % (256 * 128), mm2)]
    for b in range(0, len(orig) // 32, 97):
        d = struct.unpack_from("<e", blob, b * 34)[0]
        qs = struct.unpack_from("<32b", blob, b * 34 + 2)
        for i in range(32):
            assert abs(d * qs[i] - orig[b * 32 + i]) <= d / 2 + 1e-6
    bias = by["mm.0.bias"]
    assert data[bias.abs_off:bias.abs_off + bias.nbytes] == bp._bf16_to_f32_bytes(tensors[1][3], 128)


# ================================================================ 4. prepare_model: qwen4-35b-a3b full onboarding
def test_catalog_n_layers_n_expert():
    assert (pm.MODEL_CATALOG[Q4]["n_layers"], pm.MODEL_CATALOG[Q4]["n_expert"]) == (40, 256)
    assert not pm.MODEL_CATALOG[Q4].get("download_only_preview")
    for k, v in pm.MODEL_CATALOG.items():
        if k in (Q4, "qwen4-35b-a3b-iq4-xs"):
            assert (v["n_layers"], v["n_expert"]) == (40, 256)
        elif k == "m5-nano":
            assert (v["n_layers"], v["n_expert"]) == (40, 512)
        else:
            assert (v["n_layers"], v["n_expert"]) == (48, 512)


def test_qwen4_config(tmp_path):
    cfg = pm.make_config(str(tmp_path), True, Q4)
    assert cfg["exe"] == "build/architec-q4.exe" and cfg["model_name"] == "architec-qwen4-35b-a3b"
    a = cfg["args"]
    assert a[a.index("--max-context") + 1] == "65536" and "--vram-budget-mib" not in a
    assert a[a.index("--expert-profile") + 1] == "data/expert-profile-qwen4-35b-a3b.bin"
    assert a[a.index("--pack") + 1] == "data/packs/qwen4_35b_a3b_ud_q4_k_xl"
    assert cfg["vision"]["mmproj"].endswith("mmproj-Qwen4-35B-A3B-Q8_0.gguf")
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "architec-q4.exe").write_bytes(b"")
    assert pm.make_config(str(tmp_path), True, Q4)["exe"] == "bin/architec-q4.exe"
    # other models: no vram budget flag, original engine
    assert pm.make_config(str(tmp_path), True, "iq3-s")["exe"] == "build/architec.exe"


def test_vram_budget_option(tmp_path):
    assert pm.main(["--root", str(tmp_path), "--write-config-only", "--model", Q4, "--vram-budget-mib", "8192"]) == 0
    a = json.loads((tmp_path / "config" / "architec.json").read_text())["args"]
    assert a[-2:] == ["--vram-budget-mib", "8192"]
    assert pm.main(["--root", str(tmp_path), "--write-config-only", "--model", "gyro-m"]) == 0
    assert "--vram-budget-mib" not in json.loads((tmp_path / "config" / "architec.json").read_text())["args"]
